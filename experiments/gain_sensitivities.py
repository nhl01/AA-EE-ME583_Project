import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from plotting import plot_compare
from controllers.backstepping_controller import BacksteppingController
from params_config import NOMINAL, reference, REF, SimConfig, default_x0
from sim import run_sim

gain_pairs = [(4.0, 1.0), (4.0, 2.0), (4.0, 4.0), (2.0, 4.0), (8.0, 4.0)]
results = {}

cfg = replace(SimConfig(), t_end=20.0, n_log=2001, rtol=1e-8, atol=1e-10)
x0 = default_x0()
p = NOMINAL

for kp, kv in gain_pairs:
    ctrl = BacksteppingController(kp=kp, kv=kv)
    run_controller = lambda t, x, p, c=ctrl: c.control(
        t, x[0:3], x[3:6], x[6:9], x[9:12], x[12:21].reshape(3, 3)
    )
    name = f"kp={kp}, kv={kv}"
    results[name] = run_sim(run_controller, x0, p, cfg)
    res = results[name]
    print(f"{name}: success={res['success']}, min cable tension={res['TL'].min():.3f} N")

# 1) x, y, z response for every gain pair, with the reference
t = next(iter(results.values()))["t"]
fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
for idx, (axis, ax) in enumerate(zip("xyz", axes)):
    for name, res in results.items():
        ax.plot(res["t"], res["X"][:, idx], label=name)
    ref = np.array([reference(float(ti), REF)[0, idx] for ti in t])
    ax.plot(t, ref, "k--", label="reference")
    ax.set_ylabel(f"load {axis} [m]")
    ax.grid(True)

axes[0].legend()
axes[-1].set_xlabel("time [s]")
fig.tight_layout()
fig.savefig("experiments/figures/load_response.png", dpi=300, bbox_inches="tight")

# 2) tracking error: distance between the load and the reference over time
fig, ax = plt.subplots(figsize=(8, 4))
for name, res in results.items():
    ref = np.array([reference(float(ti), REF)[0] for ti in res["t"]])
    err = np.linalg.norm(res["X"][:, 0:3] - ref, axis=1)
    ax.plot(res["t"], err, label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("load position error [m]")
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("experiments/figures/load_position_error.png", dpi=300, bbox_inches="tight")

plt.show()