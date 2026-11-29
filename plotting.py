"""Plotting only: takes results dicts, never runs simulations."""
import matplotlib.pyplot as plt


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