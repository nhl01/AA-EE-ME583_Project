"""Entry point: choose controllers, run them under identical conditions, report."""
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from params_config import NOMINAL, SimConfig, default_x0, E3
from sim import run_sim
from analysis import summarize
from plotting import (
    animate_system,
    plot_compare,
    plot_load_tracking,
    plot_states,
)

from render3d import render                           
import controllers as ctl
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
        plot_states(res, title=name)
        plot_load_tracking(res, p=p, title=name)
        animations[name] = animate_system(res, p=p, title=name)
        results[name] = res

    if len(results) > 1:
        plot_compare(results)

    plt.show() 

    # 3D render, after the matplotlib windows are closed
    for name, res in results.items():                              
        t = res["t"]                                               
        pL_ref = np.array([bc.slung_load_reference(ti, p.l)[0] + p.l * E3 for ti in t])
        render(t, res["X"].T, pL_ref, p.l, save=f"demo_{name}.mp4") 


if __name__ == "__main__":
    main()