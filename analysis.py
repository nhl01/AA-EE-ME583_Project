"""Post-processing: sanity checks and performance metrics."""
import numpy as np

from params_config import E3


def constraint_drift(X):
    """How far q leaves the unit sphere and R leaves SO(3) during integration."""
    q = X[:, 6:9]
    R = X[:, 12:21].reshape(-1, 3, 3)
    q_err = np.abs(np.linalg.norm(q, axis=1) - 1.0)
    R_err = np.linalg.norm(np.einsum("nji,njk->nik", R, R) - np.eye(3), axis=(1, 2))
    return {"q_norm_err_max": q_err.max(), "R_orth_err_max": R_err.max()}


def summarize(res, name=""):
    drift = constraint_drift(res["X"])
    print(f"--- {name} ---")
    print("solver success:      ", res["success"])
    print("min cable tension:   ", f"{res['TL'].min():.4f} N (must be > 0)")
    print("max | |q| - 1 |:     ", f"{drift['q_norm_err_max']:.2e}")
    print("max ||R^T R - I||:   ", f"{drift['R_orth_err_max']:.2e}")


# ======================================================================
# Convergence and Lyapunov analysis for the backstepping controller
# (report Sec. VI-A / VI-B)
#
# Recomputes the backstepping error states along a finished run using the
# controller's own methods, so they match exactly what the controller saw:
#     z_p = pL - pLd        z_v = vL - pLd'
#     z_q = q - qd          z_w = S(q)(w - w_d)        z_r = r3 - r3d
# and the Lyapunov function V = 1/2 z^T P z,
#     P = blkdiag([[kp I, beta I], [beta I, I]], hq I, hw I, hr I).
#
# Usage:
#     from analysis import convergence_report
#     rep = convergence_report(res, ctl)   # res from sim.run_sim, ctl a BacksteppingController
# ======================================================================


def backstepping_errors(res, ctl):
    """Return dict of (N, 3) arrays zp, zv, zq, zw, zr plus (N,) ||Fq|| and Td."""
    t, X = res["t"], res["X"]
    out = {k: np.zeros((len(t), 3)) for k in ("zp", "zv", "zq", "zw", "zr")}
    out["Fq_norm"] = np.zeros(len(t))
    out["Td"] = np.zeros(len(t))
    for i, (ti, xi) in enumerate(zip(t, X)):
        pL, vL, q, w = xi[0:3], xi[3:6], xi[6:9], xi[9:12]
        R = xi[12:21].reshape(3, 3)
        zp, zv, Fq, qd = ctl.positionControl(ti, pL, vL)
        wd = ctl.omega_d(ti, q, zv, Fq, qd)
        Fd = ctl.Fd(ti, q, w, zv, Fq, qd)
        Td, r3d, _ = ctl.thrust(Fd, R @ E3)
        out["zp"][i], out["zv"][i] = zp, zv
        out["zq"][i] = q - qd
        out["zw"][i] = ctl.z_omega(q, w, wd)
        out["zr"][i] = R @ E3 - r3d
        out["Fq_norm"][i] = np.linalg.norm(Fq)
        out["Td"][i] = Td
    return out


def lyapunov_P(ctl):
    """15x15 weight matrix P with V = 1/2 z^T P z, z = [zp, zv, zq, zw, zr]."""
    I = np.eye(3)
    P = np.zeros((15, 15))
    P[0:6, 0:6] = np.block([[ctl.kp * I, ctl.beta * I], [ctl.beta * I, I]])
    P[6:9, 6:9] = ctl.hq * I
    P[9:12, 9:12] = ctl.hw * I
    P[12:15, 12:15] = ctl.hr * I
    return P


def lyapunov(errs, ctl):
    """V(t) and ||z(t)|| along the run."""
    z = np.hstack([errs[k] for k in ("zp", "zv", "zq", "zw", "zr")])
    P = lyapunov_P(ctl)
    V = 0.5 * np.einsum("ni,ij,nj->n", z, P, z)
    return V, np.linalg.norm(z, axis=1)


def settling_time(t, signal, tol):
    """First time after which `signal` stays below `tol` for the rest of the run.
    Returns np.nan if it never settles."""
    above = np.nonzero(signal >= tol)[0]
    if len(above) == 0:
        return t[0]
    if above[-1] == len(t) - 1:
        return np.nan
    return t[above[-1] + 1]


def gain_conditions(ctl, Fq_max, Td_max, V0):
    """Gain conditions as transcribed in the report (Eqs. 16-18) + IC restriction.
    Each entry: (lhs, rhs, passed)."""
    kp, kv, kq, kw, kr = ctl.kp, ctl.kv, ctl.kq, ctl.kw, ctl.kr
    hq, hw, hr, b = ctl.hq, ctl.hw, ctl.hr, ctl.beta
    M, mQ, l = ctl.M, ctl.mQ, ctl.l
    c16 = 4 * kp * kv / (4 * kp + kv ** 2)
    c17 = (kp - b ** 2) * Fq_max ** 2 / (M ** 2 * (4 * kp * kv - b * kv ** 2 - 4 * b * kp))
    c18 = hw ** 2 * Td_max ** 2 / (4 * mQ ** 2 * l ** 2)
    cIC = 2 * min(hr, hq)
    return {
        "(16) beta < 4kp kv/(4kp+kv^2)": (b, c16, b < c16),
        "     beta < sqrt(kp)":          (b, np.sqrt(kp), b < np.sqrt(kp)),
        "(17) kq > ...":                 (kq, c17, kq > c17),
        "(18) kr kw > ...":              (kr * kw, c18, kr * kw > c18),
        "IC   V(z0) < 2 min(hr, hq)":    (V0, cIC, V0 < cIC),
    }


def convergence_report(res, ctl, tol=0.05, ss_window=5.0, verbose=True):
    """All Sec. VI-A / VI-B numbers in one dict.

    tol:       settling threshold on ||z_p|| [m]
    ss_window: steady-state metrics use the last `ss_window` seconds of the run
    """
    t = res["t"]
    errs = backstepping_errors(res, ctl)
    V, z_norm = lyapunov(errs, ctl)
    Vdot = np.gradient(V, t)
    zp_norm = np.linalg.norm(errs["zp"], axis=1)

    lam_min = np.linalg.eigvalsh(lyapunov_P(ctl)).min()
    z_max = np.sqrt(2 * V[0] / lam_min)
    ss = t >= t[-1] - ss_window

    rep = {
        "t": t, "errs": errs, "V": V, "Vdot": Vdot, "z_norm": z_norm, "zp_norm": zp_norm,
        "settling_time": settling_time(t, zp_norm, tol),
        "tol": tol,
        "ss_window": (t[ss][0], t[-1]),
        "ss_zp_mean": zp_norm[ss].mean(),
        "ss_zp_max": zp_norm[ss].max(),
        "V0": V[0], "lambda_min_P": lam_min, "z_max": z_max,
        "z_norm_max": z_norm.max(),
        "bound_holds": z_norm.max() <= z_max,
        "V_increase_max": Vdot.max(),           # > 0 means V rose somewhere
        "V_monotone": np.all(np.diff(V) <= 1e-9 * max(1.0, V[0])),
        "Fq_max": errs["Fq_norm"].max(),
        "Td_max": errs["Td"].max(),
    }
    rep["conditions"] = gain_conditions(ctl, rep["Fq_max"], rep["Td_max"], rep["V0"])

    if verbose:
        print(f"settling time (||zp|| < {tol} m): {rep['settling_time']:.3f} s   (paper ~5 s)")
        print(f"steady-state ||zp|| over t in [{rep['ss_window'][0]:.1f}, {t[-1]:.1f}] s: "
              f"mean {rep['ss_zp_mean']:.2e} m, max {rep['ss_zp_max']:.2e} m")
        print(f"V(z0) = {rep['V0']:.4f}   (paper 3.2455)")
        print(f"lambda_min(P) = {lam_min:.4f}, z_max = {z_max:.4f}   (paper 2.6578)")
        print(f"max ||z(t)|| = {rep['z_norm_max']:.4f}  -> bound "
              f"{'holds' if rep['bound_holds'] else 'VIOLATED'}")
        print(f"V non-increasing: {rep['V_monotone']}   (max dV/dt = {rep['V_increase_max']:.2e})")
        print(f"||Fq||_max = {rep['Fq_max']:.3f} N, Td_max = {rep['Td_max']:.3f} N")
        print("gain conditions (lhs vs rhs):")
        for name, (lhs, rhs, ok) in rep["conditions"].items():
            print(f"  {name:32s} {lhs:9.4f} vs {rhs:9.4f}  {'PASS' if ok else 'FAIL'}")
    return rep


# ---------------------------------------------------------------- V_dot sign check
def vdot_at_state(ctl, t, x, p, h=1e-6):
    """dV/dt at one state, by central difference along the closed-loop flow.
    Independent of Q, so it also works when Q is not positive definite."""
    from plant import dynamics

    def u(ti, xi):
        return ctl.control(ti, xi[0:3], xi[3:6], xi[6:9], xi[9:12], xi[12:21].reshape(3, 3))

    def V(ti, xi):
        e = backstepping_errors({"t": np.array([ti]), "X": xi[None, :]}, ctl)
        return lyapunov(e, ctl)[0][0]

    f = dynamics(x, u(t, x), p)
    return (V(t + h, x + h * f) - V(t - h, x - h * f)) / (2 * h)


def sample_vdot(ctl, p, ref_fn, n=300, scale=0.02, seed=0):
    """Evaluate V and dV/dt at n random states near the reference.

    Each state: load position/velocity perturbed from the reference, cable direction
    tilted from q_d, random cable rate perpendicular to q, random small attitude.
    `scale` sets the perturbation size. Returns arrays V, Vdot.
    """
    from scipy.spatial.transform import Rotation as Rot
    rng = np.random.default_rng(seed)
    V, Vd = [], []
    while len(V) < n:
        t = rng.uniform(0, 2 * np.pi)
        r = ref_fn(t)
        x = np.zeros(21)
        x[0:3] = r[0] + 0.5 * scale * rng.normal(size=3)
        x[3:6] = r[1] + 0.5 * scale * rng.normal(size=3)
        _, _, _, qd = ctl.positionControl(t, x[0:3], x[3:6])
        q = Rot.from_rotvec(0.5 * scale * rng.normal(size=3)).apply(qd)
        w = scale * rng.normal(size=3)
        x[6:9], x[9:12] = q, w - q * (q @ w)
        x[12:21] = Rot.from_rotvec(0.5 * scale * rng.normal(size=3)).as_matrix().ravel()
        try:
            e = backstepping_errors({"t": np.array([t]), "X": x[None, :]}, ctl)
            V.append(lyapunov(e, ctl)[0][0])
            Vd.append(vdot_at_state(ctl, t, x, p))
        except ValueError:      # ||Fq|| or ||Fd|| ~ 0
            continue
    return np.array(V), np.array(Vd)
