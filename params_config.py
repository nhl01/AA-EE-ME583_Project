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
    method: str = "DOP853"
    
E3 = np.array([0.0, 0.0, 1.0])   # frame convention (z down), not a tunable parameter

@dataclass(frozen=True)
class RefParams:
    """Reference load trajectory (paper Eq. 43): circle on an inclined plane.

        pLd(t) = [ r cos(wt),  r sin(wt),  z0 - a cos(wt) ]

    Defaults reproduce the paper exactly (r=1, z0=-1, a=0.2, w=1).
    """
    radius: float = 1.0    # circle radius [m]
    z0: float = -1.0       # center height [m] (z down, so -1 means 1 m up)
    tilt: float = 0.2      # z amplitude giving the incline [m]
    omega: float = 1.0     # angular rate around the circle [rad/s]


def reference(t, rp):
    """Desired load position and its 1st-4th time derivatives.

    Returns a (5, 3) array: rows are pLd, pLd', pLd'', pLd''', pLd''''.
    """
    w = rp.omega
    rows = []
    for n in range(5):
        # d^n/dt^n of cos(wt) and sin(wt): shift the phase by n*pi/2, scale by w^n
        c = w**n * np.cos(w * t + n * np.pi / 2)
        s = w**n * np.sin(w * t + n * np.pi / 2)
        z = (rp.z0 if n == 0 else 0.0) - rp.tilt * c
        rows.append([rp.radius * c, rp.radius * s, z])
    return np.array(rows)


def default_x0():
    """Load 1 m above the origin, cable straight down, quad level, at rest."""
    x0 = np.zeros(21)
    x0[0:3] = [0.0, 0.0, -1.0]        # pL (z down, so -1 means 1 m up)
    x0[6:9] = [0.0, 0.0, 1.0]         # q
    x0[12:21] = np.eye(3).ravel()     # R
    return x0
    
NOMINAL = PlantParams()
REF = RefParams()
