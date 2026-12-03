"""Every controller has the same signature:  u = controller(t, x, p)

p is the parameter set the CONTROLLER assumes (may differ from the true plant).
"""
from .open_loop import hover_kick
from .baseline import baseline
from .backstepping import backstepping