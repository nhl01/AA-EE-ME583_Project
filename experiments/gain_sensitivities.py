import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from plotting import plot_compare
from controllers.backstepping_controller import BacksteppingController
from params_config import NOMINAL, reference, REF, SimConfig, default_x0
from sim import run_sim

gain_pairs = [(4.0, 1.0), (4.0, 2.0), (4.0, 4.0),(2.0, 4.0),(8.0, 4.0)]
results = {}

cfg = replace(SimConfig(), t_end=20.0, n_log=2001, rtol=1e-8, atol=1e-10)
x0 = default_x0()
p = NOMINAL

for kp, kv in gain_pairs:
    ctrl = BacksteppingController(kp=kp, kv=kv)
    run_controller = lambda t, x, p, c=ctrl: c.control(
        t, x[0:3], x[3:6], x[6:9], x[9:12], x[12:21].reshape(3, 3)
    )
    results[f"kp={kp}, kv={kv}"] = run_sim(run_controller, x0, p, cfg)

fig = plot_compare(results, idx=2, ylabel="load z [m]")
t = next(iter(results.values()))["t"]
z_ref = np.array([reference(float(ti), REF)[0, 2] for ti in t])
fig.axes[0].plot(t, z_ref, "k--", label="reference")
fig.axes[0].legend()
plt.show()