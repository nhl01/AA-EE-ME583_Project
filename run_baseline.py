import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace
from scipy.integrate import solve_ivp

from params_config import NOMINAL, SimConfig, E3
from plant_model import dynamics, initial_state, S
from baseline_controller import BaselineController, slung_load_reference
from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation


cfg = replace(SimConfig(), t_end=20.0, n_log=2001, rtol=1e-8, atol=1e-10)
ctrl = BaselineController(mass=NOMINAL.M, g=NOMINAL.g)   # total mass (quad + load)
N = 21                                       # plant state size


def rhs(t, X):
    x, xi = X[:N], X[N:]
    pL, vL, q, w = x[0:3], x[3:6], x[6:9], x[9:12]
    R = x[12:21].reshape(3, 3)

    pQ = pL - NOMINAL.l * q                        # quad position
    vQ = vL + NOMINAL.l * S(q) @ w                 # quad velocity

    T, Omega, xi_dot, _ = ctrl.compute(t, pQ, vQ, R, xi, slung_load_reference(t, NOMINAL.l))
    u = np.concatenate([[T], Omega])
    return np.concatenate([dynamics(x, u, NOMINAL), xi_dot])


X0 = np.concatenate([initial_state(), ctrl.initial_internal_state()])
t = np.linspace(0, cfg.t_end, cfg.n_log)
sol = solve_ivp(rhs, (0, cfg.t_end), X0, t_eval=t, method="DOP853",
                rtol=cfg.rtol, atol=cfg.atol, max_step=cfg.max_step)

pL = sol.y[0:3].T
pL_ref = np.array([slung_load_reference(ti, NOMINAL.l)[0] + NOMINAL.l * E3 for ti in t])

q = sol.y[6:9].T
pQ = pL - NOMINAL.l * q                                           # actual quad position
pQ_ref = np.array([slung_load_reference(ti, NOMINAL.l)[0] for ti in t])

fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(projection="3d")
ax.plot(*pL_ref.T, "k--", lw=1, label="load reference")
ax.plot(*pQ_ref.T, "g--", lw=1, label="quad reference")

trail_L, = ax.plot([], [], [], "b-", lw=1, label="load actual")
trail_Q, = ax.plot([], [], [], "r-", lw=1, label="quad actual")
cable,   = ax.plot([], [], [], "gray", lw=2)
drone,   = ax.plot([], [], [], "ro", ms=9)
load,    = ax.plot([], [], [], "bo", ms=6)

ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_zlim(-2.2, -0.4)
ax.invert_zaxis()                    # z is down in this frame, so flip to show up as up
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
ax.legend(loc="upper left")
title = ax.set_title("")

def update(k):
    trail_L.set_data_3d(*pL[:k + 1].T)
    trail_Q.set_data_3d(*pQ[:k + 1].T)
    cable.set_data_3d(*np.array([pQ[k], pL[k]]).T)
    drone.set_data_3d(*pQ[k:k + 1].T)
    load.set_data_3d(*pL[k:k + 1].T)
    title.set_text("t = %.2f s" % t[k])
    return trail_L, trail_Q, cable, drone, load

anim = FuncAnimation(fig, update, frames=range(0, len(t), 5), interval=30, blit=False)
plt.show()

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:3]
fig, ax = plt.subplots()

for i, name in enumerate(["x", "y", "z"]):
    ax.plot(t, pL[:, i], "-", color=colors[i])       # actual
    ax.plot(t, pL_ref[:, i], "--", color=colors[i])  # reference

axis_legend = ax.legend(handles=[Line2D([], [], color=c, label=n)
                                 for c, n in zip(colors, "xyz")],
                        loc="upper right")
ax.add_artist(axis_legend)
ax.legend(handles=[Line2D([], [], color="k", ls="-", label="actual load position"),
                   Line2D([], [], color="k", ls="--", label="reference (desired)")],
          loc="lower right")

ax.set_xlabel("time [s]")
ax.set_ylabel("load position [m]")
ax.grid(True)
plt.show()