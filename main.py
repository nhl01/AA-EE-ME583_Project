"""Entry point: choose controllers, run them under identical conditions, report."""
import matplotlib.pyplot as plt
from dataclasses import replace

from params_config import NOMINAL, SimConfig, default_x0
from sim import run_sim
from analysis import summarize
from plotting import (
    animate_system,
    plot_compare,
    plot_load_tracking,
    plot_states,
)
import controllers as ctl


def main():
    cfg = replace(SimConfig(), t_end=20.0, n_log=2001, rtol=1e-8, atol=1e-10)
    x0 = default_x0()
    p = NOMINAL

    # Add ctl.baseline and ctl.backstepping here once they're implemented.
    to_run = {
        "baseline": ctl.baseline,
        "backstepping": ctl.backstepping
    }

    results = {}
    animations = {}
    for name, controller in to_run.items():
        res = run_sim(controller, x0, p, cfg)
        summarize(res, name)
        plot_states(res, title=name)
        plot_load_tracking(res, p=p, title=name)
        animations[name] = animate_system(res, p=p, title=name)
        results[name] = res

    if len(results) > 1:
        plot_compare(results)

    plt.show()


if __name__ == "__main__":
    main()
