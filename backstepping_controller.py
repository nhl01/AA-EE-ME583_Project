import numpy as np

mQ = 0.21    # quadrotor mass [kg]
mL = 0.06    # load mass [kg]
l = 0.6      # cable length [m]
g = 9.81     # gravity [m/s^2]
M = mQ + mL  # total mass
e3 = np.array([0., 0., 1.]) #Z axis unit vector

kp = 4
kv = 4
kq = 2
kw = 1.5
kr = 2.5
hq = 1
hw = 1
hr = 1
beta = 0.5

def S(x):
    return np.array([[0.0, -x[2], x[1]],[x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]])

def ref(t):
    c,s=np.cos(t),np.sin(t)
    return np.array([
        [c, s, -1-0.2*c],
        [-s, c, 0.2*s],
        [-c, -s, 0.2*c],
        [s, -c, -0.2*s],
        [c, s, -0.2*c]
    ])

def q_dot(q, w):
    return -S(q) @ w # Equation 10

def layer1(t, pL, vL):
    r=ref(t) # Reference trajectory and derivatives at time t
    zp = pL - r[0] # Equation 13
    zv = vL - r[1] # Equation 14
    u = -kp * zp -kv * zv # u*, stabilizing double-integrator acceleration in m/s^2, used in Equation 16
    Fq = (mQ + mL) * (-u + g * e3 - r[2]) #Equation 17. r[2] is 2nd derivative, p_Ld double dot
    qd = Fq / np.linalg.norm(Fq) # Equation 18
    return zp, zv, Fq, qd

def Pq(q,y):
    return q * (q @ y)

def F_q_dot(t,q,zv,Fq):
    r = ref(t)
    return M * (kp*zv - kv*(Pq(q, Fq) / M - g*e3 + r[2]) - r[3])

def omega_d(t, q, zv, Fq, qd):
    Fq_norm = np.linalg.norm(Fq)
    return (kq/hq) * (S(q) @ qd) + (S(qd) @ F_q_dot(t, q, zv, Fq)) / Fq_norm

def z_omega(q, w, wd):
    return S(q) @ (w - wd)

def F_q_ddot(t, q, w, zv, Fq):
    r = ref(t)
    qdot = q_dot(q, w)
    Fqdot = F_q_dot(t, q, zv, Fq)
    zv_dot = -Pq(q,Fq)/M + g*e3 - r[2]        # F = Fd value of z_v dot
    dPq = qdot*(q@Fq) + q*(qdot@Fq) + q*(q@Fqdot)           # three-term product rule, using qdot, Fq, Fqdot
    return M * (kp*zv_dot - kv*(dPq/M + r[3]) - r[4])

def qd_dot(Fq, Fqdot):
    qd = Fq / np.linalg.norm(Fq)
    return (np.eye(len(qd)) - np.outer(qd, qd)) @ Fqdot / np.linalg.norm(Fq)

def omega_d_dot(t, q, w, zv, Fq, qd):
    Fn    = np.linalg.norm(Fq)
    qdot  = q_dot(q, w)
    Fqd   = F_q_dot(t, q, zv, Fq)
    Fqdd  = F_q_ddot(t, q, w, zv, Fq)
    qddot = qd_dot(Fq, Fqd)
    term1 = (kq/hq) * (S(qdot) @ qd + S(q) @ qddot)
    term2 = S(qddot) @ Fqd / Fn + S(qd) @ Fqdd /Fn - S(qd) @ Fqd * (qd @ Fqd) / Fn**2
    return term1 + term2

def Fd(t, q, w, zv, Fq, qd):
    Pq_of_Fd = -Pq(q, Fq) + mQ*l*(w@w)*q
    wd = omega_d(t, q, zv, Fq, qd)
    Pi_of_Fd = mQ*l*S(q) @ S(q) @ (-S(q)@omega_d_dot(t,q,w,zv,Fq,qd) + S(q_dot(q, w))@(w-wd) + (hq/hw)*qd + (kw/hw)*z_omega(q, w, wd))
    return Pq_of_Fd + Pi_of_Fd

def thrust(Fd_vec, r3):
    Td = np.linalg.norm(Fd_vec)
    r3d = -Fd_vec/Td
    return Td, r3d, Td*(r3d @ r3)

def Fd_of_state(t, pL, vL, q, w):
    zp, zv, Fq, qd = layer1(t, pL, vL)
    return Fd(t, q, w, zv, Fq, qd)

def flow(vL, q, w, F):
    pL_dot = vL
    vL_dot = Pq(q,F)/M - (mQ*l/M)*(w@w)*q + g*e3
    qdot = q_dot(q,w)
    wdot = -S(q)@F / (mQ*l)
    return pL_dot, vL_dot, qdot, wdot

def Fd_dot(t, pL, vL, q, w, F, ds=1e-6):
    pLdot, vLdot, qdot, wdot = flow(vL, q, w, F)
    Fd_plus = Fd_of_state(t+ds, pL+pLdot*ds, vL+vLdot*ds, q+qdot*ds, w+wdot*ds)
    Fd_minus = Fd_of_state(t-ds, pL-pLdot*ds, vL-vLdot*ds, q-qdot*ds, w-wdot*ds)
    return (Fd_plus-Fd_minus)/(2*ds)

def wd_dot_c(t, pL, vL, q, w, c, ds=1e-6):
    vL_dot = c*q/M - (mQ*l/M)*(w @ w)*q + g*e3     # eq. (9) with Pq(F) = c*q
    qdot = q_dot(q,w)
    pLdot = vL
    _, zv_p, Fq_p, qd_p = layer1(t+ds, pL+pLdot*ds, vL+vL_dot*ds)
    wd_plus = omega_d(t+ds, q+qdot*ds, zv_p, Fq_p, qd_p)
    _, zv_m, Fq_m, qd_m = layer1(t-ds, pL-pLdot*ds, vL-vL_dot*ds)
    wd_minus = omega_d(t-ds, q-qdot*ds, zv_m, Fq_m, qd_m)
    return (wd_plus - wd_minus)/(2*ds)

def b_vec(t, pL, vL, q, w):
    return wd_dot_c(t, pL, vL, q, w, 1.0) - wd_dot_c(t, pL, vL, q, w, 0.0)
    
def r3d_dot(Fd_vec, Fd_dot_vec):
    Td = np.linalg.norm(Fd_vec)
    r3d = -Fd_vec/Td
    return -(np.eye(3) - np.outer(r3d, r3d)) @ Fd_dot_vec / Td

def control(t, pL, vL, q, w, R):
    zp, zv, Fq, qd = layer1(t, pL, vL)
    Fd_vec = Fd(t, q, w, zv, Fq, qd)
    r3 = R @ e3
    Td, r3d, T = thrust(Fd_vec, r3)
    F = -T*r3
    r3d_dot_vec = r3d_dot(Fd_vec, Fd_dot(t, pL, vL, q, w, F))
    wd = omega_d(t, q, zv, Fq, qd)
    zw = z_omega(q, w, wd)
    b = b_vec(t, pL, vL, q, w)
    s = (beta*zp + zv)@q/M - kv*hq*(1 - (qd@q)**2)/np.linalg.norm(Fq) - hw*(zw@S(q)@b)
    inner = R.T@S(r3d)@r3d_dot_vec + (kr/hr)*(S(e3)@R.T@r3d) + (Td/hr)*s*(S(e3)@R.T@q)
    omega = -S(e3)@S(e3)@inner
    return np.concatenate([[T], omega])
