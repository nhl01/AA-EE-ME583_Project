"""Entry point: choose controllers, run them under identical conditions, report."""
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from params_config import NOMINAL, SimConfig, default_x0, E3
from sim import run_sim
from analysis import summarize, convergence_report
from plotting import (
    animate_system,
    plot_compare,
    plot_load_tracking,
    plot_load_tracking_3d,
    plot_states,
    plot_convergence,
)

from render3d import render
import controllers as ctl
from controllers.backstepping import _ctl as backstepping_ctl
from controllers import baseline_controller as bc


def main():
    cfg = replace(SimConfig(), t_end=20.0, n_log=2001, rtol=1e-8, atol=1e-10)
    x0 = default_x0()
    p = NOMINAL

    to_run = {
        "baseline": ctl.baseline,
        "backstepping": ctl.backstepping
    }

    results = {}
    animations = {}
    for name, controller in to_run.items():
        res = run_sim(controller, x0, p, cfg)
        summarize(res, name)
        plot_states(res, title="")
        plot_load_tracking(res, p=p, title="")
        plot_load_tracking_3d(res, title="")
        animations[name] = animate_system(res, p=p, title=name)
        results[name] = res
        if name == "backstepping":
            rep = convergence_report(res, backstepping_ctl)   # Sec. VI-A / VI-B numbers
            plot_convergence(rep, title="")

    if len(results) > 1:
        plot_compare(results)

    plt.show()

    # 3D render       
    for name, res in results.items():                             
        t = res["t"]                                               
        pL_ref = np.array([bc.slung_load_reference(ti, p.l)[0] + p.l * E3 for ti in t])
        render(t, res["X"].T, pL_ref, p.l, save=f"demo_{name}.mp4")


if __name__ == "__main__":
    main()