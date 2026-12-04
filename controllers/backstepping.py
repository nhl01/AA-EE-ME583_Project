import numpy as np
from .backstepping_controller import BacksteppingController

class Backstepping:
    n_states = 6
    def step(self, t, x, p):
        pL, vL, q, w = x[0:3], x[3:6], x[6:9], x[9:12]
        R = x[12:21].reshape(3, 3)
        ctl = BacksteppingController()
        u = ctl.control(t, pL, vL, q, w, R)
        return u

backstepping = Backstepping()