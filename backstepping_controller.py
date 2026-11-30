import numpy as np

mQ = 0.21    # quadrotor mass [kg]
mL = 0.06    # load mass [kg]
l = 0.6      # cable length [m]
g = 9.81     # gravity [m/s^2]
M = mQ + mL  # total mass
e3 = np.array([0., 0., 1.]) #Z axis unit vector

# Controller gains
# Determinant gains (systems behaves like 2nd order dynamical system)
kp = 4 # Closed-loop feedback response
kv = 4 # Damping of response
# Maintains system stability through the backstepping chain
kq = 2
kw = 1.5
kr = 2.5

# System parameters
hq = 1
hw = 1
hr = 1
beta = 0.5

def S(x):
    """
    Skew-symmetric matrix from a 3D vector for cross products

    From Section 2 of the paper
    """
    return np.array([[0.0, -x[2], x[1]],[x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]])

def ref(t):
    """
    Reference trajectory from Equation 43 in the paper (circle on an inclined plane)

    Parameters:
        t:time

    Returns:
        Numpy array representing the desired load position including its first through fourth derivatives
    """
    c,s=np.cos(t),np.sin(t)
    return np.array([
        [c, s, -1-0.2*c],
        [-s, c, 0.2*s],
        [-c, -s, 0.2*c],
        [s, -c, -0.2*s],
        [c, s, -0.2*c]
    ])

def q_dot(q, w):
    """
    Parameters:
        q: unit vector representing cable direction Shape (3,)
        w: angular velocity of load in circular motion in rad/s, expressed in inertial frame {I} and perpendicular to q. Shape (3,)

    Returns:
        Time derivative of the cable's direction q. Result is perpendicular to q, keeping ||q|| = 1
    """
    return -S(q) @ w # Equation 10

def layer1(t, pL, vL):
    """
    The first backstepping layer. Calculates load tracking errors, desired cable direction qd, and force needed to impose u* on the load (N). Becomes Pq(F) only when q = qd.
    Parameters:
        t: Current simulation time
        pL: Position of the load. Shape (3,)
        vL: Velocity of the load. Shape (3,)

    Returns:
        zp: Load position error state in meters
        zv: Load velocity error in m/s
        Fq: force needed to impose u* on the load, equal to Pq(F) only when q = qd, in Newtons
        qd: Desired cable direction. unit vector, requires ||Fq|| not equal to 0 (Appendix)
    """
    r=ref(t) # Reference trajectory and derivatives at time t
    zp = pL - r[0] # Equation 13
    zv = vL - r[1] # Equation 14
    u = -kp * zp -kv * zv # u*, stabilizing double-integrator acceleration in m/s^2, used in Equation 16
    Fq = (mQ + mL) * (-u + g * e3 - r[2]) #Equation 17. r[2] is 2nd derivative, p_Ld double dot
    qd = Fq / np.linalg.norm(Fq) # Equation 18
    return zp, zv, Fq, qd

def Pq(q, y):
    """
    Projection operator that projects y along q (Section 2). q must have unit norm. This is the actual cable direction from the state
    Parameters:
        q: unit vector. Shape (3,)
        y: input vector. Shape (3,)
    
    Returns:
        Projection of y along q: q (q^T y): scalar q.y times q
    """
    return q * (q @ y)

def F_q_dot(t,q,zv,Fq):
    """
    Time derivative of Fq (equation 23), evaluated as if the quadrotor produced exactly
    the virtual force Fd (F = Fd). The true derivative is this plus
    kv * (Pq(F) - Pq(Fd)); that extra term is handled later (via b_vec / s)

    Parameters:
        t: Current simulation time
        q: Actual cable direction, unit vector. Shape (3,)
        zv: Load velocity error in m/s. Shape (3,)
        Fq: force needed to impose u* on the load, equal to Pq(F) only when q = qd, in Newtons

    Returns:
        dFq/dt at F = Fd in N/s. Shape (3,)
    """
    r = ref(t) # r[2] is p_Ld'' and r[3] is p_Ld''' (reference acceleration and jerk)
    # Differentiate Fq = M(kp*zp + kv*zv + g*e3 - p_Ld''):  zp' = zv, and at F = Fd
    # zv' = -Pq(Fq)/M + g*e3 - p_Ld'' (the mQ*l*|w|^2 terms cancel via (19), so no w).
    # Substituting zv' into the kv*zv' term gives the minus-bracket below.
    return M * (kp*zv - kv*(Pq(q, Fq) / M - g*e3 + r[2]) - r[3])

def omega_d(t, q, zv, Fq, qd):
    """
    Desired load angular velocity (Equation 24). 
    Used as the backstepping target for the cable angular velocity w, so that
    q -> qd. Evaluated at F = Fd (uses F_q_dot, assuming F = Fd).

    Parameters:
        t: Current simulation time
        q: Actual cable direction, unit vector. Shape (3,)
        zv: Load velocity error in m/s. Shape (3,)
        Fq: force needed to impose u* on the load, equal to Pq(F) only when q = qd, in Newtons
        qd: Desired cable direction. unit vector, requires ||Fq|| not equal to 0 (Appendix)
    """
    Fq_norm = np.linalg.norm(Fq) # Must be nonzero
    # q x qd is perpendicular to q, rotates q to qd. First term from -kq*||Pi_q*zq||^2, vanishes when q=qd. This is used for Vdot2
    # qd x Fq_dot/||Fq|| is the angular velocity of qd itself, S(w_ff) qd = qd_dot, so q does not lag a moving qd.
    return (kq/hq) * (S(q) @ qd) + (S(qd) @ F_q_dot(t, q, zv, Fq)) / Fq_norm

def z_omega(q, w, wd):
    """
    Angular velocity error (Equation 25)

    Parameters:
        q: actual cable direction, unit vector. Shape (3,)
        w: actual cable angular velocity, q.w = 0. Shape (3,)
        wd: desired cable angular velocity from omega_d (eq. 24). Shape (3,)
    """
    # w is perpendicular to q, but wd generally is not. The component of (w - wd)
    # along q cannot be matched by w and does not move q (S(q)*q = 0), so S(q)
    # removes it: z_w is perpendicular to q.
    # z_w = 0 gives w = Pi_q(wd), not w = wd.
    return S(q) @ (w - wd)

def F_q_ddot(t, q, w, zv, Fq):
    """
    Time derivative of F_q_dot (derivative of eq. 23), along the F = Fd flow (in N/s^2),
    shape (3,). Needed because omega_d contains Fq_dot, so omega_d_dot needs Fq_ddot.
    This isn't the true derivative of Fqdot along the real flow since F is not equal to Fd most of the time

    Parameters:
        t: Current simulation time
        q: Actual cable direction, unit vector. Shape (3,)
        w: actual cable angular velocity, q.w = 0. Shape (3,)
        zv: Load velocity error in m/s. Shape (3,)
        Fq: force needed to impose u* on the load, equal to Pq(F) only when q = qd, in Newtons

    """
    r = ref(t) # r[3] = p_Ld''' (jerk), r[4] = p_Ld'''' (snap)
    qdot = q_dot(q, w)
    Fqdot = F_q_dot(t, q, zv, Fq)
    zv_dot = -Pq(q,Fq)/M + g*e3 - r[2] # zv' at F = Fd; the mQ*l*|w|^2 terms cancel via (19)
    # d/dt[Pq(Fq)] = d/dt[q (q.Fq)]: three terms from the product rule
    dPq = qdot*(q@Fq) + q*(qdot@Fq) + q*(q@Fqdot) # three-term product rule, using qdot, Fq, Fqdot
    # d/dt of (23): kp*zv -> kp*zv'; the kv bracket's Pq(Fq)/M -> dPq/M, p_Ld'' -> p_Ld''', -g*e3 -> 0;
    # the outer p_Ld''' -> p_Ld''''
    return M * (kp*zv_dot - kv*(dPq/M + r[3]) - r[4])

def qd_dot(Fq, Fqdot):
    """
    Time derivative of the desired cable direction qd = Fq/||Fq|| in 1/s. Shape (3,).
    Evaluated at F = Fd, because Fqdot comes from F_q_dot.
    This is the F = Fd part of q_dot_d in Section IV-D; the kv*(Pq(F) - Pq(Fd)) part is not here.
    Parameters:
        Fq: force needed to impose u* on the load, equal to Pq(F) only when q = qd, in Newtons
        Fqdot: dFq/dt at F = Fd from F_q_dot (Equation 23) in N/s. Shape (3,)
    """
    # Pi_qd = I - qd qd^T removes the part of Fqdot along qd (it only changes the
    # length of Fq, not its direction). Dividing by ||Fq|| gives the rotation rate.
    # The result is perpendicular to qd, so qd stays a unit vector.
    qd = Fq / np.linalg.norm(Fq)
    return (np.eye(len(qd)) - np.outer(qd, qd)) @ Fqdot / np.linalg.norm(Fq)

def omega_d_dot(t, q, w, zv, Fq, qd):
    """
    Time derivative of omega_d (derivative of Equation 24), along the F = Fd flow in rad/s^2. Shape (3,).
    Needed in z_w_dot (derivative of Equation 25) and in Pi_q(Fd) (Equation 27).
    This is the F = Fd value. The true derivative adds
    (d omega_d_dot / d Pq(F)) (Pq(F) - Pq(Fd)); that part is handled via b_vec / s in control.

    Parameters:
        t: current simulation time (s)
        q: actual cable direction, unit vector. Shape (3,)
        w: actual cable angular velocity, q.w = 0. Shape (3,)
        zv: load velocity error in m/s. Shape (3,)
        Fq: force needed to impose u* on the load, equal to Pq(F) only when q = qd, in Newtons
        qd: desired cable direction Fq/||Fq||. Shape (3,)
    """
    Fn    = np.linalg.norm(Fq)
    qdot  = q_dot(q, w)
    Fq_dot   = F_q_dot(t, q, zv, Fq) # Fq' (first derivative of Fq, not Fq desired)
    Fqdd  = F_q_ddot(t, q, w, zv, Fq) # Fq'' (second derivative)
    qd_dot_v = qd_dot(Fq, Fq_dot) # qd' (first derivative of qd, NOT a second derivative)
    term1 = (kq/hq) * (S(qdot) @ qd + S(q) @ qd_dot_v)
    # d/dt of the feedforward term S(qd) Fq'/||Fq||: product rule on three factors
    #   S(qd') Fq'/||Fq||  +  S(qd) Fq''/||Fq||  -  S(qd) Fq' (qd.Fq')/||Fq||^2
    # (the last piece comes from d||Fq||/dt = qd.Fq' in 1/||Fq||)
    term2 = S(qd_dot_v) @ Fq_dot / Fn + S(qd) @ Fqdd /Fn - S(qd) @ Fq_dot * (qd @ Fq_dot) / Fn**2
    return term1 + term2

def Fd(t, q, w, zv, Fq, qd):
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
    # Along the cable (eq. 19): cancel Fq's cable component and the centripetal term in (Equation 9)
    Pq_of_Fd = -Pq(q, Fq) + mQ*l*(w@w)*q 
    wd = omega_d(t, q, zv, Fq, qd) # desired cable angular velocity (equation 24)
    # Across the cable (equation 27): S(q)@S(q) = -Pi_q, so this part is perpendicular to q.
    #   -S(q) wd' : cancels the wd' term in z_w' (needs omega_d_dot)
    #   S(q') (w - wd) : cancels the matching term in z_w'
    #   (hq/hw) qd : cancels the hq qd.z_w cross term left over from (26)
    #   (kw/hw) z_w : damping, makes z_w shrink
    Pi_of_Fd = mQ*l*S(q) @ S(q) @ (-S(q)@omega_d_dot(t,q,w,zv,Fq,qd) + S(q_dot(q, w))@(w-wd) + (hq/hw)*qd + (kw/hw)*z_omega(q, w, wd))
    return Pq_of_Fd + Pi_of_Fd

def thrust(Fd_vec, r3):
    """
    Equation 29. Thrust magnitude and desired thrust direction.
    Parameters:
        Fd_vec: virtual force from Fd() [N]. Shape (3,)
        r3: actual body z axis R @ e3, unit vector. Shape (3,)

    Returns:
        Td: ||Fd||, desired thrust magnitude in N
        r3d: desired body z axis, -Fd/||Fd||, unit vector. Shape (3,)
        T: actual thrust command Td (r3d.r3) in N
    """
    Td = np.linalg.norm(Fd_vec)
    # Thrust acts along -r3 (F = -T R e3), so the desired r3 is opposite to Fd
    r3d = -Fd_vec/Td
    # T is chosen so that F = -T*r3 = Pr3(Fd), the best the quadrotor can do along r3.
    # The leftover Fd - F = Pi_r3(Fd) is removed by rotating r3 toward r3d (Omega in control()).
    # T = Td when r3 = r3d. Nothing prevents T < 0 if r3 is >90 degrees off r3d.
    return Td, r3d, Td*(r3d @ r3)

def Fd_of_state(t, pL, vL, q, w):
    """
    Fd as a function of the raw state (t, pL, vL, q, w) only in N. Shape (3,).
    It does not depend on R. This lets Fd_dot differentiate Fd along the flow
    by finite differences, since each perturbed state goes straight through layer1 and Fd.
    """
    _, zv, Fq, qd = layer1(t, pL, vL)
    return Fd(t, q, w, zv, Fq, qd)

def flow(vL, q, w, F):
    """
    Right-hand side of the load and cable dynamics (Equations 8-11) for a given actual force F.

    Parameters:
        vL: load velocity in m/s. Shape (3,)
        q:  cable direction, unit vector. Shape (3,)
        w:  cable angular velocity, q.w = 0 in rad/s. Shape (3,)
        F:  force applied by the quadrotor in N. Shape (3,)
    """
    pL_dot = vL
    # Equation 9: only the cable-direction part of F moves the load;
    # the -(mQ l / M)|w|^2 q term is the centripetal term (it cancels when F = Fd)
    vL_dot = Pq(q,F)/M - (mQ*l/M)*(w@w)*q + g*e3
    qdot = q_dot(q,w)
    # Equation 11: S(q) F = S(q) Pi_q(F), so only the across-cable part of F spins the cable
    wdot = -S(q)@F / (mQ*l)
    return pL_dot, vL_dot, qdot, wdot

def Fd_dot(t, pL, vL, q, w, F, ds=1e-6):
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
    # State derivatives under the actual F: only Pq(F) moves vL, only Pi_q(F) moves w
    pLdot, vLdot, qdot, wdot = flow(vL, q, w, F)
    Fd_plus = Fd_of_state(t+ds, pL+pLdot*ds, vL+vLdot*ds, q+qdot*ds, w+wdot*ds)
    Fd_minus = Fd_of_state(t-ds, pL-pLdot*ds, vL-vLdot*ds, q-qdot*ds, w-wdot*ds)
    # (a-b)/(2*ds): error ~ ds^2 truncation plus ~eps/ds roundoff; ds = 1e-6 balances them
    return (Fd_plus-Fd_minus)/(2*ds)

def wd_dot_c(t, pL, vL, q, w, c, ds=1e-6):
    """
    w_d_dot in rad/s^2, shape (3,) along the flow where the cable-direction force
    is Pq(F) = c*q, with c a scalar force N. Central finite difference.
    omega_d_dot is affine in c, which is what b_vec uses.
    Parameters:
        t, pL, vL, q, w: current state (shapes as in Fd_dot)
        c: scalar, Pq(F) = c*q in N
        ds: finite-difference step (s)
    """
    # Equation 9 with Pq(F) = c*q; F only reaches omega_d through vL_dot (q_dot does not depend on F)
    vL_dot = c*q/M - (mQ*l/M)*(w @ w)*q + g*e3
    qdot = q_dot(q,w)
    pLdot = vL
    _, zv_p, Fq_p, qd_p = layer1(t+ds, pL+pLdot*ds, vL+vL_dot*ds)
    wd_plus = omega_d(t+ds, q+qdot*ds, zv_p, Fq_p, qd_p)
    _, zv_m, Fq_m, qd_m = layer1(t-ds, pL-pLdot*ds, vL-vL_dot*ds)
    wd_minus = omega_d(t-ds, q-qdot*ds, zv_m, Fq_m, qd_m)
    return (wd_plus - wd_minus)/(2*ds)

def b_vec(t, pL, vL, q, w):
    """
    b = d(omega_d_dot)/dc in (rad/s^2)/N, Shape (3,): sensitivity of omega_d_dot to the
    cable-direction force Pq(F) = c*q. This is exact because omega_d_dot is affine in c.
    Used in control(), where d(omega_d_dot)/dPq(F) q*q^T becomes b*q^T.

    Parameters:
        t: Current simulation time
        pL: Position of the load. Shape (3,)
        vL: Velocity of the load. Shape (3,)
        q: cable direction (unit vector). Shape (3,)
        w: angular velocity of load in circular motion in rad/s, expressed in inertial frame {I} and perpendicular to q. Shape (3,)
    """
    return wd_dot_c(t, pL, vL, q, w, 1.0) - wd_dot_c(t, pL, vL, q, w, 0.0)
    
def r3d_dot(Fd_vec, Fd_dot_vec):
    """
    Time derivative of the desired thrust direction r3d = -Fd/||Fd|| in 1/s. Shape (3,).
    Same normalized-vector derivative as qd_dot, with the sign of r3d (after Equation 31).

    Parameters:
        Fd_vec: virtual force from Fd() in N. Shape (3,)
        Fd_dot_vec: its true derivative from Fd_dot() in N/s. Shape (3,)
    """
    Td = np.linalg.norm(Fd_vec)
    r3d = -Fd_vec/Td
    # Pi_r3d removes the part of Fd_dot along r3d (it only changes ||Fd||, not the direction)
    return -(np.eye(3) - np.outer(r3d, r3d)) @ Fd_dot_vec / Td

def control(t, pL, vL, q, w, R):
    """
    Backstepping thrust and angular-velocity command (Equations 29 and 32).

    Parameters:
        t:  current time (s)
        pL, vL: load position in m and velocity in m/s. Shape (3,), inertial frame
        q, w:   cable direction (unit) and angular velocity (q.w = 0). Shape (3,)
        R:  quadrotor rotation matrix (body to inertial). Shape (3, 3)

    Returns:
        np.array([T, Omega_x, Omega_y, Omega_z]). Shape (4,):
        T (in N) thrust, Omega in rad/s body-frame angular velocity, with Omega_z = 0 (Remark 1).
    """
    # Layer 1 and virtual force Fd (Equations 13-28)
    zp, zv, Fq, qd = layer1(t, pL, vL)
    Fd_vec = Fd(t, q, w, zv, Fq, qd)
    # Thrust (Equation 29): r3 = R*e3 is the actual thrust axis; T makes F = Pr3(Fd)
    r3 = R @ e3
    Td, r3d, T = thrust(Fd_vec, r3)
    # Actual force. Must exist before Fd_dot because the state moves with F not Fd.
    F = -T*r3
    r3d_dot_vec = r3d_dot(Fd_vec, Fd_dot(t, pL, vL, q, w, F))
    wd = omega_d(t, q, zv, Fq, qd)
    zw = z_omega(q, w, wd)
    # b = d(omega_d_dot)/dPq(F); d(omega_d_dot)/dPq(F) q*q^T = b*q^T
    b = b_vec(t, pL, vL, q, w)
    # Scalar s: the whole third bracket in (Equation 32) is s*q (the q*q^T projects onto q)
    s = (beta*zp + zv)@q/M - kv*hq*(1 - (qd@q)**2)/np.linalg.norm(Fq) - hw*(zw@S(q)@b)
    # Bracket of (Equation 32), in the body frame (R.T maps inertial to body)
    # First term is feedforward: follow moving r3d; 2nd term is feedback: rotating r3 toward r3d; last term cancels cross terms from F != Fd
    inner = R.T@S(r3d)@r3d_dot_vec + (kr/hr)*(S(e3)@R.T@r3d) + (Td/hr)*s*(S(e3)@R.T@q)
    # -S(e3)^2 = diag(1,1,0): drops the z component, so Omega_3 = 0 (Remark 1)
    omega = -S(e3)@S(e3)@inner
    return np.concatenate([[T], omega])
