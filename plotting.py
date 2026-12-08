"""Plotting only: takes results dicts, never runs simulations."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

from params_config import NOMINAL, REF, E3, reference


def plot_states(res, title=""):
    t, X = res["t"], res["X"]
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t, X[:, 0:3]); ax[0].set_ylabel("load position pL [m]")
    ax[0].legend(["x", "y", "z"])
    ax[1].plot(t, X[:, 6:9]); ax[1].set_ylabel("cable direction q")
    ax[1].legend(["qx", "qy", "qz"])
    ax[2].plot(t, res["TL"]); ax[2].set_ylabel("cable tension [N]")
    ax[2].set_xlabel("time [s]")
    for a in ax:
        a.grid(True)
    fig.suptitle(title)
    fig.tight_layout()
    return fig

def plot_compare(results, idx=2, ylabel="load z [m]"):
    """Overlay one state component across controllers. results: {name: res}."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, res in results.items():
        ax.plot(res["t"], res["X"][:, idx], label=name)
    ax.set_xlabel("time [s]"); ax.set_ylabel(ylabel)
    ax.legend(); ax.grid(True)
    fig.tight_layout()
    return fig


def plot_load_tracking(res, p=NOMINAL, ref_params=REF, title=""):
    """Plot actual load position against the desired load trajectory."""
    t = np.asarray(res["t"])
    X = np.asarray(res["X"])
    pL = X[:, 0:3]
    pL_ref = np.array([reference(float(ti), ref_params)[0] for ti in t])

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:3]
    fig, ax = plt.subplots(figsize=(8, 4))

    for i, name in enumerate("xyz"):
        ax.plot(t, pL[:, i], "-", color=colors[i])
        ax.plot(t, pL_ref[:, i], "--", color=colors[i])

    axis_legend = ax.legend(
        handles=[Line2D([], [], color=c, label=n)
                 for c, n in zip(colors, "xyz")],
        loc="upper right",
    )
    ax.add_artist(axis_legend)
    ax.legend(
        handles=[
            Line2D([], [], color="k", ls="-", label="actual load position"),
            Line2D([], [], color="k", ls="--", label="reference (desired)"),
        ],
        loc="lower right",
    )

    ax.set_xlabel("time [s]")
    ax.set_ylabel("load position [m]")
    ax.grid(True)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def animate_system(res, p=NOMINAL, ref_params=REF, title="",
                   frame_skip=5, interval=30):
    """Create a 3D animation of the load, quadrotor, and cable."""
    t = np.asarray(res["t"])
    X = np.asarray(res["X"])
    pL = X[:, 0:3]
    q = X[:, 6:9]
    pQ = pL - p.l * q

    pL_ref = np.array([reference(float(ti), ref_params)[0] for ti in t])
    pQ_ref = np.array([reference(float(ti), ref_params)[0] - p.l * E3
                       for ti in t])

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    ax.plot(*pL_ref.T, "k--", lw=1, label="load reference")
    ax.plot(*pQ_ref.T, "g--", lw=1, label="quad reference")

    trail_L, = ax.plot([], [], [], "b-", lw=1, label="load actual")
    trail_Q, = ax.plot([], [], [], "r-", lw=1, label="quad actual")
    cable, = ax.plot([], [], [], "gray", lw=2)
    drone, = ax.plot([], [], [], "ro", ms=9)
    load, = ax.plot([], [], [], "bo", ms=6)

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_zlim(-2.2, -0.4)
    ax.invert_zaxis()
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend(loc="upper left")
    animation_title = ax.set_title(title)

    def update(k):
        trail_L.set_data_3d(*pL[:k + 1].T)
        trail_Q.set_data_3d(*pQ[:k + 1].T)
        cable.set_data_3d(*np.array([pQ[k], pL[k]]).T)
        drone.set_data_3d(*pQ[k:k + 1].T)
        load.set_data_3d(*pL[k:k + 1].T)
        animation_title.set_text(
            f"{title} - t = {t[k]:.2f} s".strip(" -")
        )
        return trail_L, trail_Q, cable, drone, load

    frames = range(0, len(t), frame_skip)
    anim = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=interval,
        blit=False,
    )
    anim._plotting_fig = fig
    return anim

def plot_convergence(rep, title=""):
    """Sec. VI-A / VI-B figures from convergence.convergence_report().

    Returns (fig_errors, fig_lyapunov).
    fig_errors:   norms of z_p, z_v, z_q, z_w, z_r vs time (log scale), compare with Fig. 4 of [1]
    fig_lyapunov: V(t), dV/dt, and ||z(t)|| against the bound z_max
    """
    t, e = rep["t"], rep["errs"]
    labels = {"zp": r"$\|z_p\|$", "zv": r"$\|z_v\|$", "zq": r"$\|z_q\|$",
              "zw": r"$\|z_\omega\|$", "zr": r"$\|z_r\|$"}

    fig1, ax = plt.subplots(figsize=(7, 4))
    for k, lab in labels.items():
        ax.semilogy(t, np.linalg.norm(e[k], axis=1), label=lab)
    ax.axhline(rep["tol"], color="k", ls=":", lw=1)
    ax.axvline(rep["settling_time"], color="k", ls="--", lw=1,
               label=f"$t_s$ = {rep['settling_time']:.2f} s")
    ax.set_xlabel("time [s]"); ax.set_ylabel("error norm")
    ax.set_ylim(bottom=1e-8)
    ax.legend(ncol=3, fontsize=9); ax.grid(True, which="both", alpha=0.3)
    ax.set_title(title)
    fig1.tight_layout()

    fig2, ax = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    # Below ~1e-15 relative to V(0), V is at floating-point round-off and dV/dt is
    # noise of either sign, so V and dV/dt are only drawn above that floor.
    ok = rep["V"] > 1e-15 * rep["V"][0]
    ax[0].semilogy(t[ok], rep["V"][ok]); ax[0].set_ylabel(r"$V(t)$")
    # dV/dt < 0 everywhere above the floor, so -dV/dt can go on a log axis
    ax[1].semilogy(t[ok], -rep["Vdot"][ok]); ax[1].set_ylabel(r"$-\dot V(t)$")
    ax[2].plot(t, rep["z_norm"], label=r"$\|z(t)\|$")
    ax[2].axhline(rep["z_max"], color="r", ls="--",
                  label=rf"$z_{{max}}$ = {rep['z_max']:.3f}")
    ax[2].set_ylabel(r"$\|z\|$"); ax[2].set_xlabel("time [s]"); ax[2].legend()
    for a in ax:
        a.grid(True, alpha=0.3)
    fig2.suptitle(title)
    fig2.tight_layout()
    return fig1, fig2


def plot_vdot_samples(samples, title=""):
    """Scatter of dV/dt vs V at sampled states. samples: {label: (V, Vdot)}.
    Uses a symlog y axis so both signs are visible; points above 0 violate V_dot <= 0."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, (V, Vd) in samples.items():
        npos = int(np.sum(Vd > 0))
        ax.scatter(V, Vd, s=8, alpha=0.6, label=f"{label}: {npos}/{len(V)} with $\\dot V>0$")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel(r"$V$"); ax.set_ylabel(r"$\dot V$")
    ax.legend(fontsize=9); ax.grid(True, which="both", alpha=0.3)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_load_tracking_3d(res, ref_params=REF, title=""):
    """3D path of the load against the reference trajectory (report Fig. 2).

    Inertial z points down, so the z axis is inverted to make "up" appear up.
    The z axis is stretched relative to x/y so the 0.2 m incline is visible.
    """
    t = np.asarray(res["t"])
    pL = np.asarray(res["X"])[:, 0:3]
    pL_ref = np.array([reference(float(ti), ref_params)[0] for ti in t])

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot(*pL.T, "C0-", lw=2.5, alpha=0.8, label="actual load")
    ax.plot(*pL_ref.T, "--", color="C1", lw=1.5, label="reference")   # drawn on top
    ax.scatter(*pL[0], color="C3", s=40, label="start", depthshade=False)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.invert_zaxis()                     # z down -> show up as up
    ax.set_box_aspect((1, 1, 0.5))
    ax.zaxis.set_major_locator(plt.MaxNLocator(4))
    ax.view_init(elev=20, azim=-60)
    ax.legend(loc="upper left")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig