import numpy as np
from plant import S
from params_config import reference, REF, E3
from .baseline_controller import BaselineController

class Baseline:
    n_states = 6
    def step(self, t, x, p):
        pL, vL, q, w = x[0:3], x[3:6], x[6:9], x[9:12]
        R = x[12:21].reshape(3, 3)
        xi = x[21:27]
        pQ = pL - p.l * q
        vQ = vL - p.l * (-S(q) @ w)
        r = reference(t, REF)
        ref_Q = (r[0] - p.l * E3, r[1], r[2], r[3])
        ctrl = BaselineController(mass=p.M, g=p.g)
        T, Omega, xi_dot, _ = ctrl.compute(t, pQ, vQ, R, xi, ref_Q)
        return np.concatenate([[T], Omega]), xi_dot
    def __call__(self, t, x, p):
        return self.step(t, x, p)[0]
baseline = Baseline()
