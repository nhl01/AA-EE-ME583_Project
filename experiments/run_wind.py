"""Run controllers under wind. From the project root:  python -m experiments.run_wind"""
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace
from scipy.integrate import solve_ivp

from params_config import NOMINAL, SimConfig, default_x0
from analysis import summarize
from plotting import plot_states, plot_load_tracking, plot_compare, animate_system
import controllers as ctl

from .wind_config import WindConfig
from .plant_wind import dynamics_wind, cable_tension_wind
from .plot_wind import plot_wind_profile


def run_sim_wind(controller, x0, p, cfg, wind):
    n_c = getattr(controller, "n_states", 0)
    x0 = np.concatenate([x0, np.zeros(n_c)])

    def rhs(t, x):
        if n_c:
            u, xc_dot = controller.step(t, x, p)
            return np.concatenate([dynamics_wind(x, u, p, t, wind), xc_dot])
        return dynamics_wind(x, controller(t, x, p), p, t, wind)

    t_log = np.linspace(0.0, cfg.t_end, cfg.n_log)
    sol = solve_ivp(rhs, (0.0, cfg.t_end), x0, method=cfg.method,
                    t_eval=t_log, rtol=cfg.rtol, atol=cfg.atol,
                    max_step=cfg.max_step)
    X, t = sol.y.T, sol.t
    U = np.array([controller(ti, xi, p) for ti, xi in zip(t, X)])
    TL = np.array([cable_tension_wind(xi, ui, p, ti, wind)
                   for ti, xi, ui in zip(t, X, U)])
    return {"t": t, "X": X, "U": U, "TL": TL,
            "success": sol.success, "message": sol.message}


def main():
    cfg = replace(SimConfig(), t_end=20.0, n_log=2001, rtol=1e-8, atol=1e-10)
    x0, p = default_x0(), NOMINAL

    cases = {
        "gusts":        WindConfig(gust_enabled=True),
        "steady":       WindConfig(gust_enabled=False)
    }
    controllers = {"backstepping": ctl.backstepping}

    results = {}
    animations = {}
    
    for case, wind in cases.items():
        if wind is not None: 
            plot_wind_profile(wind, t_end=cfg.t_end,
                              title=f"Wind profile: {case}")
        for name, c in controllers.items():
            res = run_sim_wind(c, x0, p, cfg, wind)
            label = f"{name} [{case}]"
            summarize(res, label)
            plot_states(res, title=label)
            plot_load_tracking(res, p=p, title=label)
            results[label] = res
            animations[name] = animate_system(res, p=p, title=name)
        
        if len(results) > 1:
                plot_compare(results)
    plt.show()


if __name__ == "__main__":
    main()