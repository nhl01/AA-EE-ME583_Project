"""Quadrotor with cable-suspended load: dynamics and derived quantities.

State x (21):
    x[0:3]   pL    load position
    x[3:6]   vL    load velocity
    x[6:9]   q     cable direction (unit vector)
    x[9:12]  w     cable angular velocity
    x[12:21] R     quadrotor rotation matrix (row-major, 9 numbers)
Input u (4):
    u[0]     T     total thrust
    u[1:4]   Omega body angular velocity
"""
import numpy as np
from params_config import E3


def S(x):
    """Skew-symmetric (hat) matrix: S(a) @ b == cross(a, b)."""
    return np.array([[0.0, -x[2], x[1]],
                     [x[2], 0.0, -x[0]],
                     [-x[1], x[0], 0.0]])


def unpack_state(x):
    return x[0:3], x[3:6], x[6:9], x[9:12], x[12:21].reshape(3, 3)


def dynamics(x, u, p):
    pL, vL, q, w, R = unpack_state(x)
    T, Omega = u[0], u[1:4]

    F = -T * R @ E3            # thrust force in the inertial frame
    PqF = q * (q @ F)          # projection of F along the cable

    pL_dot = vL
    vL_dot = PqF / p.M - (p.mQ * p.l / p.M) * (w @ w) * q + p.g * E3
    q_dot = -S(q) @ w
    w_dot = -S(q) @ F / (p.mQ * p.l)
    R_dot = R @ S(Omega)

    return np.concatenate([pL_dot, vL_dot, q_dot, w_dot, R_dot.ravel()])


def cable_tension(x, u, p):
    """Cable tension (eq. 4). Must stay > 0 or the cable goes slack."""
    q = x[6:9]
    vL_dot = dynamics(x, u, p)[3:6]
    return q @ (p.mL * (p.g * E3 - vL_dot))