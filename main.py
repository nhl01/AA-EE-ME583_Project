"""Entry point: choose controllers, run them under identical conditions, report."""
import matplotlib.pyplot as plt

from params_config import NOMINAL, SimConfig, default_x0
from sim import run_sim
from analysis import summarize
from plotting import plot_states, plot_compare
import controllers as ctl


def main():
    cfg = SimConfig()
    x0 = default_x0()
    p = NOMINAL

    # Add ctl.baseline and ctl.backstepping here once they're implemented.
    to_run = {
        "open-loop kick": ctl.hover_kick,
        "baseline": ctl.baseline,
    }

    results = {}
    for name, controller in to_run.items():
        res = run_sim(controller, x0, p, cfg)
        summarize(res, name)
        plot_states(res, title=name)
        results[name] = res

    if len(results) > 1:
        plot_compare(results)

    plt.show()


if __name__ == "__main__":
    main()
