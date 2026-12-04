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