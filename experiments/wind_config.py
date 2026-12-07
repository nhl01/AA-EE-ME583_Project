"""Wind model: steady horizontal wind + periodic gusts."""
import numpy as np
from dataclasses import dataclass


@dataclass
class WindConfig:
    steady_speed: float = 2.0       # m/s
    steady_dir_deg: float = 0.0     # 0 = +x, 90 = +y
    gust_enabled: bool = True
    gust_speed: float = 4.0         # peak extra speed, m/s
    gust_dir_deg: float = 0.0
    gust_period: float = 5.0        # s between gust starts
    gust_duration: float = 1.0      # s per gust
    gust_t_first: float = 3.0       # s of first gust
    rho: float = 1.225
    CdA_load: float = 0.02          # m^2
    CdA_quad: float = 0.002          # m^2


def _dir(deg):
    a = np.deg2rad(deg)
    return np.array([np.cos(a), np.sin(a), 0.0])


def wind_velocity(t, wc):
    v = wc.steady_speed * _dir(wc.steady_dir_deg)
    if wc.gust_enabled and t >= wc.gust_t_first:
        tau = (t - wc.gust_t_first) % wc.gust_period
        if tau < wc.gust_duration:
            s = 0.5 * (1.0 - np.cos(2.0 * np.pi * tau / wc.gust_duration))
            v = v + wc.gust_speed * s * _dir(wc.gust_dir_deg)
    return v


def drag(v_air, v_body, CdA, rho):
    v_rel = v_air - v_body
    return 0.5 * rho * CdA * np.linalg.norm(v_rel) * v_rel