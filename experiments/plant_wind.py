"""Plant with wind: original dynamics + wind-induced increments."""
import numpy as np
from plant import dynamics, S, unpack_state
from params_config import E3
from .wind_config import wind_velocity, drag


def wind_forces(x, t, p, wind):
    """Return (F_wL, F_wQ): wind drag on the load and on the quadrotor."""
    pL, vL, q, w, R = unpack_state(x)
    v_air = wind_velocity(t, wind)
    vQ = vL + p.l * (S(q) @ w)             
    F_wL = drag(v_air, vL, wind.CdA_load, wind.rho)
    F_wQ = drag(v_air, vQ, wind.CdA_quad, wind.rho)
    return F_wL, F_wQ


def dynamics_wind(x, u, p, t, wind):
    xdot = dynamics(x, u, p)                    # untouched nominal model (uses x[0:21] only)
    if wind is None:
        return xdot

    q = x[6:9]
    F_wL, F_wQ = wind_forces(x, t, p, wind)
    Pq = lambda f: q * (q @ f)

    xdot = xdot.copy()
    xdot[3:6]  += Pq(F_wQ + F_wL) / p.M + (F_wL - Pq(F_wL)) / p.mL
    xdot[9:12] += -S(q) @ (F_wQ / p.mQ - F_wL / p.mL) / p.l
    return xdot


def cable_tension_wind(x, u, p, t, wind):
    q = x[6:9]
    vL_dot = dynamics_wind(x, u, p, t, wind)[3:6]
    F_wL = np.zeros(3) if wind is None else wind_forces(x, t, p, wind)[0]
    return q @ (p.mL * (p.g * E3 - vL_dot) + F_wL)