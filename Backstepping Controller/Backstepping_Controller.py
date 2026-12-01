import numpy as np

class BacksteppingController:
    def __init__(
        self,
        mQ=0.21,
        mL=0.06,
        l=0.6,
        g=9.81,
        kp=4.0,
        kv=4.0,
        kq=2.0,
        kw=1.5,
        kr=2.5,
        hq=1.0,
        hw=1.0,
        hr=1.0,
        beta=0.5,
    ):
        # Physical parameters
        self.mQ = mQ          # Quadrotor mass [kg]
        self.mL = mL          # Payload mass [kg]
        self.l = l            # Cable length [m]
        self.g = g            # Gravity [m/s²]

        # Control gains
        self.kp = kp          # Payload position correction
        self.kv = kv          # Payload velocity damping
        self.kq = kq          # Cable direction correction
        self.kw = kw          # Cable angular-velocity damping
        self.kr = kr          # Drone thrust-direction correction

        # Lyapunov weights
        self.hq = hq          # Cable direction error weight
        self.hw = hw          # Cable angular-velocity error weight
        self.hr = hr          # Thrust-direction error weight
        self.beta = beta      # Position–velocity cross-term weight

        # Coordinate convention
        self.e3 = np.array([0.0, 0.0, 1.0])  # Positive z points down

    # Helper Functions
    def getParallel(self, q,a):
        return q * (q @ a)

    def getPerpendicular(self, q,a):
        return a - self.getParallel(q, a)


    # Backstepping, position errors and virtual force definition, backstep 1
    def positionControl(self, pL, vL, pd, vd, ad):
        """
        Eqs. (13), (14), (17), (18): Determine desired cable direction.

        We define the position error for both load and drone, 
        then we find a desired acceleration using gains kv & kp, 
        and virtual force with system mass. 

        After that we implement a check for extreme force values,
        then we use magnitude and Virtual Force Vector to find the unit vector of desired cable direction.
        """
        zp = pL - pd
        zv = vL - vd

        u_star = -self.kp * zp - self.kv * zv 

        Fq = (self.mQ + self.mL) * (
            -u_star + self.g * self.e3 - ad
        )

        magnitude = np.linalg.norm(Fq)

        if magnitude < 1e-15:
            raise ValueError("Fq is near zero; desired cable direction is undefined.")

        qd = Fq / magnitude

        return zp, zv, Fq, qd

    def parallelForce(self, q, omega, Fq):
        """ 
        Eq. (19): Calculate parallel desired force.

        Use Desired cable force to calculate the 
        Force component along the current cable direction.
        """
        F_parallel = (
            -self.getParallel(q, Fq)
            + self.mQ * self.l * (omega @ omega) * q
        )

        return F_parallel

    def nominalForceDerivative(self, zv, q, Fq, ad, jerk):
        """
        Eq. (23): Calculate nominal force derivative.
        
        Since the target position is moving, the desired force vector is constantly changing,
        we need to find the rate of change of the force vector to account for that movement. 

        anom is acceleration of the payload along the nominal vector.
        then is put into (23) shown as Fq_dot_nom.
        """
        mass = self.mQ + self.mL

        a_nom = (
            -self.getParallel(q, Fq) / mass
            + self.g * self.e3
        )

        Fq_dot_nom = mass * (
            self.kp * zv
            + self.kv * (a_nom - ad)
            - jerk
        )

        return Fq_dot_nom

    # cable angular velocities, angular error, backstep 2
    def desiredCableVelocity(self, q, qd, Fq, Fq_dot_nom):
        """
        Eq. (24): Calculate desired cable angular velocity.

        since cable has to rotate to match desired its position, 
        this angular velocity is found using eq. (24) as omega_d
        """
        magnitude = np.linalg.norm(Fq)

        omega_d = (
            (self.kq / self.hq) * np.cross(q, qd)
            + np.cross(qd, Fq_dot_nom) / magnitude
        )

        return omega_d

    def cableVelocityError(self, q, omega, omega_d):
        """
        Eq. (25): Calculate projected angular velocity error.

        Define the error
        """
        z_omega = np.cross(q, omega - omega_d)

        return z_omega

    def cableVelocityDerivatives(self, q, omega, qd, Fq, Fq_dot_nom, ad, jerk, snap):
        """
        After Eq. (24): Differentiate desired cable angular velocity.
        
        This is based off of the eqn below (24), 
        with Dq being the partial of omega_d_dot over parallel force component,
        and the omega_d_dot_norm being the first term in that equation. 

        a_nom and a_dot_nom is used to find Fq_ddot_nom, 
        which is needed for omega_d_dot_nom.
        """
        mass = self.mQ + self.mL
        magnitude = np.linalg.norm(Fq)

        q_dot = np.cross(omega, q)

        a_nom = (
            -self.getParallel(q, Fq) / mass
            + self.g * self.e3
        )

        a_dot_nom = -(
            q_dot * (q @ Fq)
            + q * (q_dot @ Fq + q @ Fq_dot_nom)
        ) / mass

        Fq_ddot_nom = mass * (
            self.kp * (a_nom - ad)
            + self.kv * (a_dot_nom - jerk)
            - snap
        )

        magnitude_dot_nom = qd @ Fq_dot_nom

        qd_dot_nom = (
            self.getPerpendicular(qd, Fq_dot_nom) / magnitude
        )

        omega_d_dot_nom = (
            (self.kq / self.hq) * (
                np.cross(q_dot, qd)
                + np.cross(q, qd_dot_nom)
            )
            + np.cross(qd_dot_nom, Fq_dot_nom) / magnitude
            + np.cross(qd, Fq_ddot_nom) / magnitude
            - np.cross(qd, Fq_dot_nom)
            * magnitude_dot_nom / magnitude**2
        )

        qd_sensitivity = (
            self.kv / magnitude
        ) * self.getPerpendicular(qd, q)

        G_sensitivity = (self.kp - self.kv**2) * q

        magnitude_sensitivity = self.kv * (qd @ q)

        Dq = (
            (self.kq / self.hq) * np.cross(q, qd_sensitivity)
            + (np.cross(qd_sensitivity, Fq_dot_nom) 
            + np.cross(qd, G_sensitivity)) / magnitude
            - np.cross(qd, Fq_dot_nom)
            * magnitude_sensitivity / magnitude**2
        )

        return omega_d_dot_nom, Dq

    # From Angular motion to forces, Backstepping 3
    def desiredForce(self, q, omega, qd, omega_d, z_omega, omega_d_dot_nom, F_parallel):
        """
        Eqs. (27)(28): Calculate complete desired force.

        After knowing the omega_d_dot_nom, 
        we have everything for the perpendicular component of Force, 
        and the add the parrallel component to find the complete force vector

        correction is for everything inside the bracket.
        """
        q_dot = np.cross(omega, q)

        correction = (
            -np.cross(q, omega_d_dot_nom)
            + np.cross(q_dot, omega - omega_d)
            + (self.hq / self.hw) * qd
            + (self.kw / self.hw) * z_omega
        )

        F_perpendicular = (
            -self.mQ * self.l * self.getPerpendicular(q, correction)
        )

        Fd = F_parallel + F_perpendicular

        return Fd

    def thrustCommand(self, R, Fd):
        """
        Eq. (29): Calculate actual thrust command.

        With the desired force Fd known, 
        we use the r3 and Td to get the correct thrust input along the current quadrotor attitude.
        r3d is the desired quadrotor attitude, F is the actual lift that's provided.
        """
    
        r3 = R @ self.e3
        Td = np.linalg.norm(Fd)

        if Td < 1e-15:
            raise ValueError("Fd is near zero; desired thrust direction is undefined.")

        r3d = -Fd / Td

        T = Td * (r3d @ r3)
        F = -T * r3

        return T, F, Td, r3, r3d

    def forceFromState(self, pL, vL, q, omega, pd, vd, ad, jerk, snap):
        """
        Eqs. (13)–(28): Evaluate desired force.
        
        This package all the force functions into one function, 
        which is used in the next step for Fd_dot and r3d_dot
        """
        zp, zv, Fq, qd = self.positionControl(pL, vL, pd, vd, ad)

        F_parallel = self.parallelForce(q, omega, Fq)

        Fq_dot_nom = self.nominalForceDerivative(
            zv, q, Fq, ad, jerk
        )

        omega_d = self.desiredCableVelocity(
            q, qd, Fq, Fq_dot_nom
        )

        z_omega = self.cableVelocityError(q, omega, omega_d)

        omega_d_dot_nom, D = self.cableVelocityDerivatives(
            q, omega, qd, Fq, Fq_dot_nom, ad, jerk, snap
        )

        Fd = self.desiredForce(
            q, omega, qd, omega_d, z_omega,
            omega_d_dot_nom, F_parallel
        )

        return Fd

    def thrustDirectionDerivative(self, pL, vL, q, omega, F, Td, r3d,
        pd, vd, ad, jerk, snap, fifth, h=1e-5):
        """
        We want to find r3d_dot for attitude control.
        To find it, we use two near steps (1e-5) to find two Fd, 
        then use the difference to get the derivative, and use Td to find r3d_dot
        vL_dot is the payload acceleration a_nom, but with the actual Force we just found.
        """
        mass = self.mQ + self.mL

        vL_dot = (
            self.getParallel(q, F) / mass
            - self.mQ * self.l * (omega @ omega) * q / mass
            + self.g * self.e3
        )

        q_dot = np.cross(omega, q)
        omega_dot = -np.cross(q, F) / (self.mQ * self.l)

        Fd_plus = self.forceFromState(
            pL + h * vL,
            vL + h * vL_dot,
            q + h * q_dot,
            omega + h * omega_dot,
            pd + h * vd,
            vd + h * ad,
            ad + h * jerk,
            jerk + h * snap,
            snap + h * fifth
        )

        Fd_minus = self.forceFromState(
            pL - h * vL,
            vL - h * vL_dot,
            q - h * q_dot,
            omega - h * omega_dot,
            pd - h * vd,
            vd - h * ad,
            ad - h * jerk,
            jerk - h * snap,
            snap - h * fifth
        )
        Fd_dot = (Fd_plus - Fd_minus) / (2.0 * h)
        r3d_dot = -self.getPerpendicular(r3d, Fd_dot) / Td
        return r3d_dot
    
    def bodyRateCommand(
        self, R, q, zp, zv, qd, Fq, z_omega, Dq,
        Td, r3d, r3d_dot, Omega3=0.0):
        """
        Eq. (32): Calculate body angular velocity command.

        This recreates eqn(32) to minimize the drone attitude error.
        c_parallel is the qqT() term, and the correction is everything within the largest()
        """
        mass = self.mQ + self.mL
        magnitude = np.linalg.norm(Fq)

        c_parallel = q * (
            ((self.beta * zp + zv) @ q) / mass
            - self.kv * self.hq / magnitude * (1 - (qd @ q)**2)
            - self.hw * (Dq @ np.cross(z_omega, q))
        )

        correction = (
            R.T @ np.cross(r3d, r3d_dot)
            + self.kr / self.hr * np.cross(self.e3, R.T @ r3d)
            + Td / self.hr * np.cross(self.e3, R.T @ c_parallel)
        )

        return (
            self.getPerpendicular(self.e3, correction)
            + Omega3 * self.e3)

    def run(self, pL, vL, q, omega, R,
        pd, vd, ad, jerk, snap, fifth):
        """
        Full run commands, entire process.
        """
        zp, zv, Fq, qd = self.positionControl(
            pL, vL, pd, vd, ad
        )

        F_parallel = self.parallelForce(q, omega, Fq)

        Fq_dot_nom = self.nominalForceDerivative(
            zv, q, Fq, ad, jerk
        )

        omega_d = self.desiredCableVelocity(
            q, qd, Fq, Fq_dot_nom
        )

        z_omega = self.cableVelocityError(q, omega, omega_d)

        omega_d_dot_nom, Dq = self.cableVelocityDerivatives(
            q, omega, qd, Fq, Fq_dot_nom, ad, jerk, snap
        )

        Fd = self.desiredForce(
            q, omega, qd, omega_d, z_omega,
            omega_d_dot_nom, F_parallel
        )

        T, F, Td, _, r3d = self.thrustCommand(R, Fd)

        r3d_dot = self.thrustDirectionDerivative(
            pL, vL, q, omega, F, Td, r3d,
            pd, vd, ad, jerk, snap, fifth
        )

        Omega = self.bodyRateCommand(
            R, q, zp, zv, qd, Fq, z_omega, Dq,
            Td, r3d, r3d_dot
        )

        return T, Omega