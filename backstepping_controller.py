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
    """Skew-symmetric matrix, S(x) y = x cross y."""
    return np.array([[0.0, -x[2], x[1]],
                     [x[2], 0.0, -x[0]],
                     [-x[1], x[0], 0.0]])


def circle_ref(t):
    """
    Reference Trajectory
    Currently we are using the paper example.
    """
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
        """
        Finds the Parallel component of a vector
        """
        return q * (q @ y)

    @staticmethod
    def q_dot(q, w):
        """
        cable direction derivative (velocity of cable unit vector)
        """
        return -S(q) @ w

    # ------------------------------------------------------- backstep 1: load position
    def positionControl(self, t, pL, vL):
        """
        Eqs. 13, 14, 17, 18. Determine desired cable direction.

        We define the position error for both load and drone,
        then we find a desired acceleration using gains kv & kp,
        and virtual force with system mass.

        After that we implement a check for near zero force values,
        then we use magnitude and Virtual Force Vector to find the unit vector of desired cable direction.

        Returns zp, zv, Fq, qd.
        """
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
        """
        Eq. 23:  Calculate nominal force derivative.

        Since the target position is moving, the desired force vector is constantly changing,
        we need to find the rate of change of the force vector to account for that movement.
        """
        r = self.ref(t)
        return self.M * (self.kp * zv
                         - self.kv * (self.Pq(q, Fq) / self.M - self.g * self.e3 + r[2])
                         - r[3])

    # ------------------------------------------------------- backstep 2: cable direction
    def omega_d(self, t, q, zv, Fq, qd):
        """
        Eq. 24: desired cable angular velocity.

        since cable has to rotate to match desired its position,
        there is a certain ddesired anugular velocity we want for the cable.
        """
        return ((self.kq / self.hq) * (S(q) @ qd)
                + (S(qd) @ self.F_q_dot(t, q, zv, Fq)) / np.linalg.norm(Fq))

    @staticmethod
    def z_omega(q, w, wd):
        """
        Eq. 25: Calculate projected angular velocity error
        S(q)(w - wd), perpendicular to q.
        """
        return S(q) @ (w - wd)

    def F_q_ddot(self, t, q, w, zv, Fq):
        """
        Derivative of Eq. 23 along the F = Fd flow.
        need this second derivative to find derivative of omega_d later
        """
        r = self.ref(t)
        qdot = self.q_dot(q, w)
        Fqdot = self.F_q_dot(t, q, zv, Fq)
        zv_dot = -self.Pq(q, Fq) / self.M + self.g * self.e3 - r[2]
        dPq = qdot * (q @ Fq) + q * (qdot @ Fq) + q * (q @ Fqdot)
        return self.M * (self.kp * zv_dot - self.kv * (dPq / self.M + r[3]) - r[4])

    @staticmethod
    def qd_dot(Fq, Fqdot):
        """
        d/dt of qd = Fq/||Fq|| at F = Fd.
        used later to find derivative of omega_d
        """
        n = np.linalg.norm(Fq)
        qd = Fq / n
        return (Fqdot - qd * (qd @ Fqdot)) / n

    def omega_d_dot(self, t, q, w, zv, Fq, qd):
        """
        Differentiate desired cable angular velocity.
        d/dt of omega_d at F = Fd
        which is the omega_d_dot|F=Fd term (the first term) of Eq. 27).
        """
        Fn = np.linalg.norm(Fq)
        qdot = self.q_dot(q, w)
        Fqd = self.F_q_dot(t, q, zv, Fq)
        Fqdd = self.F_q_ddot(t, q, w, zv, Fq)
        qdd = self.qd_dot(Fq, Fqd)
        term1 = (self.kq / self.hq) * (S(qdot) @ qd + S(q) @ qdd)
        term2 = (S(qdd) @ Fqd / Fn + S(qd) @ Fqdd / Fn
                 - S(qd) @ Fqd * (qd @ Fqd) / Fn ** 2)
        return term1 + term2

    def omega_d_dotSensitivity(self, t, pL, vL, q, w):
        """
        b = d(omega_d_dot)/dc, where Pq(F) = c q
        (the dOmega_d_dot/dPq(F) q q^T term of Eq. 32).

        Computes Force-to-angular-acceleration sensitivity.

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
        """
        Virtual force the quadcopter should apply (Equation 28) in N. Shape (3,)
        Fd = Pq(Fd) + Pi_q(Fd): along-cable part (Equation 19) plus across-cable part (Equation 27).
        The actual thrust F = -T*r3 can only approximate Fd; the gap is handled in thrust() and control().
        Parameters:
            t: current simulation time (s)
            q: actual cable direction, unit vector. Shape (3,)
            w: actual cable angular velocity, q.w = 0. Shape (3,)
            zv: load velocity error in m/s. Shape (3,)
            Fq: force needed to impose u* on the load, equal to Pq(F) only when q = qd, in Newtons
            qd: desired cable direction Fq/||Fq||. Shape (3,)
        """
        mQ, l = self.mQ, self.l
        # Along the cable (eq. 19): cancel Fq's cable component and the centripetal term in (Equation 9)
        Pq_Fd = -self.Pq(q, Fq) + mQ * l * (w @ w) * q                       # Eq. 19
        wd = self.omega_d(t, q, zv, Fq, qd) # desired cable angular velocity (equation 24)
        # Across the cable (equation 27): S(q)@S(q) = -Pi_q, so this part is perpendicular to q.
        # The bracket cancels the F-independent terms of z_w' and adds feedback:
        #   -S(q) omega_d_dot : omega_d_dot term of z_w' (evaluated at F = Fd; the
        #       F != Fd correction uses the sensitivity b in Eq. 32)
        #   S(q') (w - wd)    : q' term of z_w'
        #   (hq/hw) qd : cancels the hq qd^T z_w cross term in V2' (Eq. 26)
        #   (kw/hw) z_w : damping, gives -kw |z_w|^2 in V3' (W3)
        inner = (-S(q) @ self.omega_d_dot(t, q, w, zv, Fq, qd)
                 + S(self.q_dot(q, w)) @ (w - wd)
                 + (self.hq / self.hw) * qd
                 + (self.kw / self.hw) * self.z_omega(q, w, wd))
        Pi_Fd = mQ * l * S(q) @ S(q) @ inner                                  # Eq. 27
        Fd = Pq_Fd + Pi_Fd
        return Fd

    def Fd_of_state(self, t, pL, vL, q, w):
        """
        Fd as a function of the raw state (t, pL, vL, q, w) only in N. Shape (3,).
        It does not depend on R. This lets Fd_dot differentiate Fd along the flow
        by finite differences, since each perturbed state goes straight through positionControl and Fd."""
        _, zv, Fq, qd = self.positionControl(t, pL, vL)
        return self.Fd(t, q, w, zv, Fq, qd)

    # ------------------------------------------------------- backstep 4: thrust / attitude
    def thrust(self, Fd_vec, r3):
        """
        Equation 29. Thrust magnitude and desired thrust direction.
        Parameters:
            Fd_vec: virtual force from Fd() [N]. Shape (3,)
            r3: actual body z axis R @ e3, unit vector. Shape (3,)
        """
        Td = np.linalg.norm(Fd_vec)
        if Td < self.eps:
            raise ValueError("||Fd|| is near 0: desired thrust direction undefined")
        # Thrust acts along -r3 (F = -T R e3), so the desired r3 is opposite to Fd
        r3d = -Fd_vec / Td
        # T is chosen so that F = -T*r3 = Pr3(Fd), the best the quadrotor can do along r3.
        # The leftover Fd - F = Pi_r3(Fd) is removed by rotating r3 toward r3d (Omega in control()).
        # T = Td when r3 = r3d. Nothing prevents T < 0 if r3 is >90 degrees off r3d.
        T = Td * (r3d @ r3)
        return Td, r3d, T

    def load_cable_dynamics(self, vL, q, w, F):
        """
        Right-hand side of the load and cable dynamics (Equations 8-11) for a given actual force F.

        Parameters:
            vL: load velocity in m/s. Shape (3,)
            q:  cable direction, unit vector. Shape (3,)
            w:  cable angular velocity, q.w = 0 in rad/s. Shape (3,)
            F:  force applied by the quadrotor in N. Shape (3,)"""
        # Equation 9: only the cable-direction part of F moves the load;
        # the -(mQ l / M)|w|^2 q term is the centripetal term (it cancels when F = Fd)
        vL_dot = (self.Pq(q, F) / self.M
                  - (self.mQ * self.l / self.M) * (w @ w) * q
                  + self.g * self.e3)
        qdot = self.q_dot(q, w)
        # Equation 11: S(q) F = S(q) Pi_q(F), so only the across-cable part of F spins the cable
        wdot = -S(q) @ F / (self.mQ * self.l)
        return vL, vL_dot, qdot, wdot

    def Fd_dot(self, t, pL, vL, q, w, F, ds=None):
        """
        Time derivative of Fd along the actual closed-loop dynamics in N/s. Shape (3,).
        Central finite difference: step t and every state variable by its own derivative.
        Needed for r3d_dot (the paper's analytic derivative of Equation 28 is long).

        Parameters:
            t:  current simulation time (s)
            pL, vL: load position in m and velocity in m/s. Shape (3,)
            q, w:   cable direction (unit) and angular velocity (q.w = 0). Shape (3,)
            F:  actual thrust force -T*r3 in N, Shape (3,). This is not Fd: the state moves with F,
                and using Fd here would drop the (F - Fd) terms that (Equation 33) relies on.
            ds: finite-difference step (s)
        """
        ds = self.fd_step if ds is None else ds
        pLd, vLd, qd_, wd_ = self.load_cable_dynamics(vL, q, w, F)
        plus = self.Fd_of_state(t + ds, pL + pLd * ds, vL + vLd * ds, q + qd_ * ds, w + wd_ * ds)
        minus = self.Fd_of_state(t - ds, pL - pLd * ds, vL - vLd * ds, q - qd_ * ds, w - wd_ * ds)
        return (plus - minus) / (2 * ds)

    @staticmethod
    def r3d_dot(Fd_vec, Fd_dot_vec):
        """
        Time derivative of the desired thrust direction r3d = -Fd/||Fd|| in 1/s. Shape (3,).
        Same normalized-vector derivative as qd_dot, with the sign of r3d (after Equation 31).
        Parameters:
            Fd_vec: virtual force from Fd() in N. Shape (3,)
            Fd_dot_vec: its true derivative from Fd_dot() in N/s. Shape (3,)"""
        Td = np.linalg.norm(Fd_vec)
        r3d = -Fd_vec / Td
        return -(Fd_dot_vec - r3d * (r3d @ Fd_dot_vec)) / Td

    # ------------------------------------------------------- full control law
    def control(self, t, pL, vL, q, w, R, Omega3=0.0):
        """
        Backstepping thrust and angular-velocity command (Equations 29 and 32).
        R maps body -> inertial; Omega is the body-frame rate command.
        Omega3 (yaw rate) is free, Remark 1 from paper; default 0.
        Parameters:
            t:  current time (s)
            pL, vL: load position in m and velocity in m/s. Shape (3,), inertial frame
            q, w:   cable direction (unit) and angular velocity (q.w = 0). Shape (3,)
            R:  quadrotor rotation matrix (body to inertial). Shape (3, 3)
        Returns np.array([T, Omega_x, Omega_y, Omega_z]).
        """
        e3, M = self.e3, self.M
        # positionControl and virtual force Fd (Equations 13-28)
        zp, zv, Fq, qd = self.positionControl(t, pL, vL)
        Fd_vec = self.Fd(t, q, w, zv, Fq, qd)
        # Thrust (Equation 29): r3 = R*e3 is the actual thrust axis; T makes F = Pr3(Fd)
        r3 = R @ e3
        Td, r3d, T = self.thrust(Fd_vec, r3)
        # Actual force. Must exist before Fd_dot because the state moves with F not Fd.
        F = -T * r3
        r3d_dot = self.r3d_dot(Fd_vec, self.Fd_dot(t, pL, vL, q, w, F))
        zw = self.z_omega(q, w, self.omega_d(t, q, zv, Fq, qd))
        b = self.omega_d_dotSensitivity(t, pL, vL, q, w)
        # Scalar s: the whole third bracket in (Equation 32) is s*q (the q*q^T projects onto q)
        s = ((self.beta * zp + zv) @ q / M
             - self.kv * self.hq * (1 - (qd @ q) ** 2) / np.linalg.norm(Fq)
             - self.hw * (zw @ S(q) @ b))
        # Bracket of (Equation 32), in the body frame (R.T maps inertial to body)
        # First term is feedforward: follow moving r3d; 2nd term is feedback: rotating r3 toward r3d; last term cancels cross terms from F != Fd
        inner = (R.T @ S(r3d) @ r3d_dot
                 + (self.kr / self.hr) * (S(e3) @ R.T @ r3d)
                 + (Td / self.hr) * s * (S(e3) @ R.T @ q))
        # -S(e3)^2 = diag(1,1,0): drops the z component, so Omega_3 = 0 (Remark 1)
        Omega = -S(e3) @ S(e3) @ inner + Omega3 * e3
        return np.concatenate([[T], Omega])


_default = BacksteppingController()


def control(t, pL, vL, q, w, R):
    """Module-level entry point used by plant"""
    return _default.control(t, pL, vL, q, w, R)
