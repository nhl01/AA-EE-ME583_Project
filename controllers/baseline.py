import numpy as np
from plant import S
from .baseline_controller import BaselineController, slung_load_reference

class Baseline:
    n_states = 6                       # internal states: z0 (3) + b_hat (3)
    def step(self, t, x, p):
        """Return the input u (4) and the internal-state derivative xi_dot (6)."""
        pL, vL, q, w = x[0:3], x[3:6], x[6:9], x[9:12]
        R = x[12:21].reshape(3, 3)
        xi = x[21:27]
        pQ = pL - p.l * q
        vQ = vL - p.l * (-S(q) @ w)
        ctrl = BaselineController(mass=p.M, g=p.g)   # total mass, see README note
        T, Omega, xi_dot, _ = ctrl.compute(t, pQ, vQ, R, xi, slung_load_reference(t, p.l))
        return np.concatenate([[T], Omega]), xi_dot
    def __call__(self, t, x, p):
        return self.step(t, x, p)[0]
baseline = Baseline()
