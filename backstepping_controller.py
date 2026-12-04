"""
Backstepping controller for a quadrotor-slung load.

Yu, Cabecinhas, Cunha, Silvestre, "Nonlinear Backstepping Control of a
Quadrotor-Slung Load System", IEEE/ASME Trans. Mechatronics, 24(5), 2019.

Conventions (paper): inertial z axis points DOWN, q points from quadrotor to load,
thrust force F = -T R e3. Equation numbers in docstrings refer to the paper.

Interface
---------
    ctrl = BacksteppingController(ref=my_ref, kp=..., ...)
    u = ctrl.control(t, pL, vL, q, w, R)      # np.array([T, Omega_x, Omega_y, Omega_z])

or, for plant_model.py, the module-level `control(t, pL, vL, q, w, R)` which uses
the default parameters and the Eq. 43 reference.

A reference is any callable ref(t) -> array of shape (5, 3) holding
[p_Ld, p_Ld', p_Ld'', p_Ld''', p_Ld''''] at time t (the paper requires C^5).
"""
import numpy as np


def S(x):
    """Skew-symmetric matrix, S(x) y = x cross y (Section II)."""
    return np.array([[0.0, -x[2], x[1]],
                     [x[2], 0.0, -x[0]],
                     [-x[1], x[0], 0.0]])


def circle_ref(t):
    """Eq. 43 (circle on an inclined plane) and its first four derivatives. Shape (5, 3)."""
    c, s = np.cos(t), np.sin(t)
    return np.array([
        [c, s, -1 - 0.2 * c],
        [-s, c, 0.2 * s],
        [-c, -s, 0.2 * c],
        [s, -c, -0.2 * s],
        [c, s, -0.2 * c],
    ])


class BacksteppingController:
    e3 = np.array([0.0, 0.0, 1.0])

    def __init__(self, ref=circle_ref,
                 mQ=0.21, mL=0.06, l=0.6, g=9.81,
                 kp=4.0, kv=4.0, kq=2.0, kw=1.5, kr=2.5,
                 hq=1.0, hw=1.0, hr=1.0, beta=0.5,
                 fd_step=1e-6, eps=1e-9):
        """
        ref:      reference callable, see module docstring
        kp, kv:   load position / velocity gains (determine the closed-loop response)
        kq, kw, kr: cable-direction, cable-rate and thrust-direction gains
        hq, hw, hr, beta: Lyapunov weights
        fd_step:  step (s) for the central difference in Fd_dot
        eps:      ||Fq|| and ||Fd|| below this raise ValueError (r3d / qd undefined)
        """
        self.ref = ref
        self.mQ, self.mL, self.l, self.g = mQ, mL, l, g
        self.M = mQ + mL
        self.kp, self.kv, self.kq, self.kw, self.kr = kp, kv, kq, kw, kr
        self.hq, self.hw, self.hr, self.beta = hq, hw, hr, beta
        self.fd_step, self.eps = fd_step, eps
        # Lyapunov / Q1 positive-definiteness conditions that do not depend on initial conditions
        if not 0 < beta < np.sqrt(kp):                                  # Eq. 15
            raise ValueError("need 0 < beta < sqrt(kp)  (Eq. 15)")
        if not beta < 4 * kp * kv / (4 * kp + kv ** 2):                 # Eq. 39
            raise ValueError("need beta < 4 kp kv / (4 kp + kv^2)  (Eq. 39)")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def Pq(q, y):
        """Projection of y along q: q (q^T y)  (Section II)."""
        return q * (q @ y)

    @staticmethod
    def q_dot(q, w):
        """Eq. 10: q' = -S(q) w  (= w x q)."""
        return -S(q) @ w

    # ------------------------------------------------------- backstep 1: load position
    def positionControl(self, t, pL, vL):
        """Eqs. 13, 14, 17, 18. Returns zp, zv, Fq, qd."""
        r = self.ref(t)
        zp = pL - r[0]
        zv = vL - r[1]
        u = -self.kp * zp - self.kv * zv                              # u*
        Fq = self.M * (-u + self.g * self.e3 - r[2])                  # Eq. 17
        n = np.linalg.norm(Fq)
        if n < self.eps:
            raise ValueError("||Fq|| ~ 0: desired cable direction undefined")
        qd = Fq / n
        return zp, zv, Fq, qd                                   # Eq. 18

    def F_q_dot(self, t, q, zv, Fq):
        """Eq. 23: dFq/dt along the F = Fd flow."""
        r = self.ref(t)
        return self.M * (self.kp * zv
                         - self.kv * (self.Pq(q, Fq) / self.M - self.g * self.e3 + r[2])
                         - r[3])

    # ------------------------------------------------------- backstep 2: cable direction
    def omega_d(self, t, q, zv, Fq, qd):
        """Eq. 24: desired cable angular velocity."""
        return ((self.kq / self.hq) * (S(q) @ qd)
                + (S(qd) @ self.F_q_dot(t, q, zv, Fq)) / np.linalg.norm(Fq))

    @staticmethod
    def z_omega(q, w, wd):
        """Eq. 25: S(q)(w - wd), perpendicular to q."""
        return S(q) @ (w - wd)

    def F_q_ddot(self, t, q, w, zv, Fq):
        """Derivative of Eq. 23 along the F = Fd flow."""
        r = self.ref(t)
        qdot = self.q_dot(q, w)
        Fqdot = self.F_q_dot(t, q, zv, Fq)
        zv_dot = -self.Pq(q, Fq) / self.M + self.g * self.e3 - r[2]
        dPq = qdot * (q @ Fq) + q * (qdot @ Fq) + q * (q @ Fqdot)
        return self.M * (self.kp * zv_dot - self.kv * (dPq / self.M + r[3]) - r[4])

    @staticmethod
    def qd_dot(Fq, Fqdot):
        """d/dt of qd = Fq/||Fq|| at F = Fd."""
        n = np.linalg.norm(Fq)
        qd = Fq / n
        return (Fqdot - qd * (qd @ Fqdot)) / n

    def omega_d_dot(self, t, q, w, zv, Fq, qd):
        """d/dt of Eq. 24 at F = Fd (the omega_d_dot|F=Fd term of Eq. 27)."""
        Fn = np.linalg.norm(Fq)
        qdot = self.q_dot(q, w)
        Fqd = self.F_q_dot(t, q, zv, Fq)
        Fqdd = self.F_q_ddot(t, q, w, zv, Fq)
        qdd = self.qd_dot(Fq, Fqd)
        term1 = (self.kq / self.hq) * (S(qdot) @ qd + S(q) @ qdd)
        term2 = (S(qdd) @ Fqd / Fn + S(qd) @ Fqdd / Fn
                 - S(qd) @ Fqd * (qd @ Fqd) / Fn ** 2)
        return term1 + term2

    def b_vec(self, t, pL, vL, q, w):
        """
        b = d(omega_d_dot)/dc, where Pq(F) = c q  (the dOmega_d_dot/dPq(F) q q^T term of Eq. 32).
        Analytic: omega_d depends on Pq(F) only through zv' = Pq(F)/M + ..., and
        dFq/dc = M kv q / M, d(Fq')/dc = (kp - kv^2) q.
        """
        _, zv, Fq, qd = self.positionControl(t, pL, vL)
        Fqd = self.F_q_dot(t, q, zv, Fq)
        n = np.linalg.norm(Fq)
        dqd = (self.kv / n) * (q - qd * (qd @ q))        # d qd / dc
        dFqd = (self.kp - self.kv ** 2) * q              # d Fq' / dc
        dn = self.kv * (qd @ q)                          # d ||Fq|| / dc
        return ((self.kq / self.hq) * (S(q) @ dqd)
                + (S(dqd) @ Fqd + S(qd) @ dFqd) / n
                - S(qd) @ Fqd * dn / n ** 2)

    # ------------------------------------------------------- backstep 3: virtual force
    def Fd(self, t, q, w, zv, Fq, qd):
        """Eqs. 19, 27, 28: virtual force Fd = Pq(Fd) + Pi_q(Fd)."""
        mQ, l = self.mQ, self.l
        Pq_Fd = -self.Pq(q, Fq) + mQ * l * (w @ w) * q                       # Eq. 19
        wd = self.omega_d(t, q, zv, Fq, qd)
        inner = (-S(q) @ self.omega_d_dot(t, q, w, zv, Fq, qd)
                 + S(self.q_dot(q, w)) @ (w - wd)
                 + (self.hq / self.hw) * qd
                 + (self.kw / self.hw) * self.z_omega(q, w, wd))
        Pi_Fd = mQ * l * S(q) @ S(q) @ inner                                  # Eq. 27
        return Pq_Fd + Pi_Fd

    def Fd_of_state(self, t, pL, vL, q, w):
        """Fd as a function of (t, pL, vL, q, w) only (independent of R)."""
        _, zv, Fq, qd = self.positionControl(t, pL, vL)
        return self.Fd(t, q, w, zv, Fq, qd)

    # ------------------------------------------------------- backstep 4: thrust / attitude
    def thrust(self, Fd_vec, r3):
        """Eq. 29. Returns Td, r3d, T."""
        Td = np.linalg.norm(Fd_vec)
        if Td < self.eps:
            raise ValueError("||Fd|| ~ 0: desired thrust direction undefined")
        r3d = -Fd_vec / Td
        return Td, r3d, Td * (r3d @ r3)

    def flow(self, vL, q, w, F):
        """Eqs. 8-11 for an actual force F. Returns pL', vL', q', w'."""
        vL_dot = (self.Pq(q, F) / self.M
                  - (self.mQ * self.l / self.M) * (w @ w) * q
                  + self.g * self.e3)
        return vL, vL_dot, self.q_dot(q, w), -S(q) @ F / (self.mQ * self.l)

    def Fd_dot(self, t, pL, vL, q, w, F, ds=None):
        """
        dFd/dt along the true dynamics (central difference). F is the ACTUAL force
        -T r3, not Fd: the (F - Fd) terms in Eq. 33 come from this.
        The reference is evaluated exactly at t +/- ds.
        """
        ds = self.fd_step if ds is None else ds
        pLd, vLd, qd_, wd_ = self.flow(vL, q, w, F)
        plus = self.Fd_of_state(t + ds, pL + pLd * ds, vL + vLd * ds, q + qd_ * ds, w + wd_ * ds)
        minus = self.Fd_of_state(t - ds, pL - pLd * ds, vL - vLd * ds, q - qd_ * ds, w - wd_ * ds)
        return (plus - minus) / (2 * ds)

    @staticmethod
    def r3d_dot(Fd_vec, Fd_dot_vec):
        """d/dt of r3d = -Fd/||Fd||."""
        Td = np.linalg.norm(Fd_vec)
        r3d = -Fd_vec / Td
        return -(Fd_dot_vec - r3d * (r3d @ Fd_dot_vec)) / Td

    # ------------------------------------------------------- full control law
    def control(self, t, pL, vL, q, w, R, Omega3=0.0):
        """
        Eqs. 29 and 32. R maps body -> inertial; Omega is the body-frame rate command.
        Omega3 (yaw rate) is free, Remark 1; default 0.
        Returns np.array([T, Omega_x, Omega_y, Omega_z]).
        """
        e3, M = self.e3, self.M
        zp, zv, Fq, qd = self.positionControl(t, pL, vL)
        Fd_vec = self.Fd(t, q, w, zv, Fq, qd)
        r3 = R @ e3
        Td, r3d, T = self.thrust(Fd_vec, r3)
        F = -T * r3
        r3d_dot = self.r3d_dot(Fd_vec, self.Fd_dot(t, pL, vL, q, w, F))
        zw = self.z_omega(q, w, self.omega_d(t, q, zv, Fq, qd))
        b = self.b_vec(t, pL, vL, q, w)
        # the bracket in Eq. 32 collapses to s * q
        s = ((self.beta * zp + zv) @ q / M
             - self.kv * self.hq * (1 - (qd @ q) ** 2) / np.linalg.norm(Fq)
             - self.hw * (zw @ S(q) @ b))
        inner = (R.T @ S(r3d) @ r3d_dot
                 + (self.kr / self.hr) * (S(e3) @ R.T @ r3d)
                 + (Td / self.hr) * s * (S(e3) @ R.T @ q))
        Omega = -S(e3) @ S(e3) @ inner + Omega3 * e3
        return np.concatenate([[T], Omega])


_default = BacksteppingController()


def control(t, pL, vL, q, w, R):
    """Module-level entry point used by plant_model.control_input."""
    return _default.control(t, pL, vL, q, w, R)
