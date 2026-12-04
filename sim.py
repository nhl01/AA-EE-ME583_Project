"""Simulation wrapper: identical integration for every controller."""
import numpy as np
from scipy.integrate import solve_ivp
from plant import dynamics, cable_tension

def run_sim(controller, x0, p, cfg):
    n_c = getattr(controller, "n_states", 0)
    x0 = np.concatenate([x0, np.zeros(n_c)])
    def rhs(t, x):
        if n_c:
            u, xc_dot = controller.step(t, x, p)
            return np.concatenate([dynamics(x, u, p), xc_dot])
        return dynamics(x, controller(t, x, p), p)
    t_log = np.linspace(0.0, cfg.t_end, cfg.n_log)
    sol = solve_ivp(rhs, (0.0, cfg.t_end), x0, method=cfg.method,
                    t_eval=t_log, rtol=cfg.rtol, atol=cfg.atol,
                    max_step=cfg.max_step)
    X = sol.y.T
    t = sol.t
    U = np.array([controller(ti, xi, p) for ti, xi in zip(t, X)])
    TL = np.array([cable_tension(xi, ui, p) for xi, ui in zip(X, U)])
    return {"t": t, "X": X, "U": U, "TL": TL,
            "success": sol.success, "message": sol.message}