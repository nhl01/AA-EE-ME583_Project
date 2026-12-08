"""Plot the wind profile. From the project root:  python -m experiments.plot_wind"""
import numpy as np
import matplotlib.pyplot as plt

from .wind_config import wind_velocity


def plot_wind_profile(wind, t_end=20.0, n=4001, title="Wind profile", ax_list=None):
    """Plot air velocity components and speed vs time."""
    t = np.linspace(0.0, t_end, n)
    V = np.array([wind_velocity(ti, wind) for ti in t])    # (n, 3)
    speed = np.linalg.norm(V, axis=1)

    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axs[0].plot(t, V[:, 0], label="$w_x$")
    axs[0].plot(t, V[:, 1], label="$w_y$")
    axs[0].set_ylabel("wind velocity [m/s]")
    axs[0].legend(loc="upper right")
    axs[0].grid(True, alpha=0.3)
    axs[0].set_title(title)

    axs[1].plot(t, speed, "k", label="wind")
    axs[1].axhline(wind.steady_speed, color="gray", ls="--", label="steady level")
    axs[1].set_ylabel("wind speed [m/s]")
    axs[1].set_xlabel("time [s]")
    axs[1].legend(loc="upper right")
    axs[1].grid(True, alpha=0.3)

    # shade each gust window
    if wind.gust_enabled:
        t0 = wind.gust_t_first
        while t0 < t_end:
            for ax in axs:
                ax.axvspan(t0, min(t0 + wind.gust_duration, t_end),
                           color="orange", alpha=0.2)
            t0 += wind.gust_period
    fig.tight_layout()
    return fig