from dataclasses import dataclass, replace
import numpy as np

@dataclass(frozen=True)
class PlantParams:
    mQ: float = 0.21   # quadrotor mass [kg]
    mL: float = 0.06   # load mass [kg]
    l: float = 0.6     # cable length [m]
    g: float = 9.81    # gravity [m/s^2]

    @property
    def M(self):       # derived, so it stays consistent if mL or mQ changes
        return self.mQ + self.mL

@dataclass(frozen=True)
class SimConfig:
    t_end: float = 10.0
    n_log: int = 5001
    rtol: float = 1e-9
    atol: float = 1e-12
    max_step: float = 0.01

E3 = np.array([0.0, 0.0, 1.0])   # frame convention (z down), not a tunable parameter

NOMINAL = PlantParams()
