from __future__ import annotations
from dataclasses import dataclass
import numpy as np

E3 = np.array([0.0, 0.0, 1.0])
I3 = np.eye(3)

def skew(a: np.ndarray) -> np.ndarray:
    x, y, z = a
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
@dataclass
class BaselineGains:
    """[14] Table I gains (default). Fig. 6 gains of the 2019 paper are not published."""
    pmax: float = 1.0    # saturation level of sigma(x) = pmax * tanh(k1 x / pmax)
    k1: float = 0.7      # slope of sigma at 0
    k2: float = 0.9      # velocity-error gain of the double integrator law
    k3: float = 1.7      # thrust-direction error gain
    ka: float = 0.03     # weight of the direction term in V (V += (1/ka)(1 - r3.r3d))
    kb: float = 5.0      # disturbance-estimator gain
    ky: float = 0.0      # yaw gain: Omega_3 = -ky (psi - psi_d); 0 -> Omega_3 = 0
class BaselineController:
    N_INTERNAL = 6
    def __init__(self, mass: float, gains: BaselineGains | None = None, g: float = 9.81,
                 use_disturbance_comp: bool = True):
        self.m = mass                      # nominal mass used by the controller
        self.k = gains or BaselineGains()
        self.g = g
        self.use_dist = use_disturbance_comp

    def initial_internal_state(self) -> np.ndarray:
        return np.zeros(self.N_INTERNAL)

    # ---------- saturation function sigma and its derivatives ----------
    def _sigma(self, x):
        k = self.k
        h = np.tanh(k.k1 * x / k.pmax)
        s = k.pmax * h                               # sigma
        ds = k.k1 * (1 - h * h)                      # sigma'
        dds = -2 * k.k1 ** 2 / k.pmax * h * (1 - h * h)  # sigma''
        return s, ds, dds

    def _radial_term(self, z0):
        """c = sigma(|z0|) z0/|z0| and its Jacobian dc/dz0."""
        k = self.k
        r = np.linalg.norm(z0)
        if r < 1e-6:                                 # Taylor expansion near 0
            a = k.k1 - k.k1 ** 3 * r * r / (3 * k.pmax ** 2)
            return a * z0, a * I3 - 2 * k.k1 ** 3 / (3 * k.pmax ** 2) * np.outer(z0, z0)
        s, ds, _ = self._sigma(r)
        n = z0 / r
        return s * n, (s / r) * I3 + (ds - s / r) * np.outer(n, n)

    # ---------- main control law ----------
    def compute(self, t, pQ, vQ, R, xi, ref):
        k, m, g = self.k, self.m, self.g
        pd, vd, ad, jd = (np.asarray(x, float) for x in ref)
        z0, bhat = xi[0:3], xi[3:6]
        if not self.use_dist:
            z0, bhat = np.zeros(3), np.zeros(3)

        # Errors ([14] eqs. 8-9); vQ is the inertial velocity (= R v in [14])
        z1 = pQ - pd
        z2 = vQ - vd
        r3 = R @ E3

        # Saturated double-integrator law ([14] eq. 12)
        s, ds, dds = self._sigma(z1)
        eta = z2 + s
        u = -k.k2 * eta - s - ds * z2
        U1 = np.diag(-(k.k2 + 1) * ds - dds * z2)   # du/dz1
        U2 = -k.k2 * I3 - np.diag(ds)               # du/dz2

        # Virtual force, desired thrust and direction ([14] eqs. 15-16)
        c, C0 = self._radial_term(z0) if self.use_dist else (np.zeros(3), np.zeros((3, 3)))
        Fd = m * (-u + g * E3 - ad + c)
        Td = np.linalg.norm(Fd)
        r3d = Fd / Td
        T = Td * (r3d @ r3)

        # Estimated derivative of r3d (chain rule, b replaced by b_hat)
        N = (I3 - np.outer(r3d, r3d)) / Td
        J2 = N @ (-m * U2)                           # d r3d / d z2
        dz0 = eta
        dz2_hat = -T / m * r3 + g * E3 - ad + bhat
        dFd_hat = m * (-U1 @ z2 - U2 @ dz2_hat - jd + C0 @ dz0)
        dr3d_hat = N @ dFd_hat

        # Angular velocity law ([14] eq. 22)
        Se3 = skew(E3)
        Omega = (-Se3 @ Se3 @ R.T @ skew(r3d) @ dr3d_hat
                 + k.ka * Se3 @ R.T @ (Td / m * eta + k.k3 * r3d))
        psi = np.arctan2(R[1, 0], R[0, 0])
        Omega[2] = -k.ky * psi

        # Disturbance estimator ([14] Lemma 1)
        dbhat = -k.kb / k.ka * J2.T @ skew(r3d) @ R @ Se3 @ R.T @ r3d
        xi_dot = np.concatenate([dz0, dbhat]) if self.use_dist else np.zeros(6)
        info = dict(z1=z1, z2=z2, z3=r3 - r3d, Td=Td, r3d=r3d, bhat=bhat)
        return T, Omega, xi_dot, info

def slung_load_reference(t, l=0.6):
    c, s = np.cos(t), np.sin(t)
    pLd = np.array([c, s, -1.0 - 0.2 * c])
    return (pLd - l * E3,
            np.array([-s, c, 0.2 * s]),
            np.array([-c, -s, 0.2 * c]),
            np.array([s, -c, -0.2 * s]))