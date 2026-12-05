"""Backstepping controller in the common interface: u = backstepping(t, x, p).

*Fix: stateless, previously had n_states=6*
"""
from .backstepping_controller import BacksteppingController

_ctl = BacksteppingController()   # built once; gains are checked here


def backstepping(t, x, p):
    pL, vL, q, w = x[0:3], x[3:6], x[6:9], x[9:12]
    R = x[12:21].reshape(3, 3)
    return _ctl.control(t, pL, vL, q, w, R)