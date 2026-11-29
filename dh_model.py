"""
Phase II - Kinematic solver for the ROBOT-M1 6-DOF manipulator (PUMA-style).

Standard Denavit-Hartenberg convention (the matrix on slide 2):

    i-1_T_i = Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i)

Contents
    DH            : the DH table (a, alpha, d); theta_i is the joint variable
    fk_all(q)     : list of the 7 frames T0..T6
    fk(q)         : base -> tool-centre-point (TCP) transform
    jacobian(Ts)  : 6x6 geometric Jacobian
    ik(T, q0)     : numerical inverse kinematics (damped least squares)
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

# ------------------------------------------------------------------ DH table
#            a [m]   alpha [rad]   d [m]
DH = np.array([
    [0.00,  np.pi / 2, 0.30],   # 1  shoulder yaw
    [0.40,  0.0,       0.00],   # 2  shoulder pitch  (upper arm 0.40 m)
    [0.00,  np.pi / 2, 0.00],   # 3  elbow
    [0.00, -np.pi / 2, 0.35],   # 4  wrist roll      (forearm 0.35 m)
    [0.00,  np.pi / 2, 0.00],   # 5  wrist pitch
    [0.00,  0.0,       0.15],   # 6  wrist roll + gripper (0.15 m to the TCP)
])
N = len(DH)
Q_LIM = np.deg2rad(np.array([175.0] * N))     # symmetric +/- limits [rad]


def dh_T(a, alpha, d, theta):
    """Standard DH transform (slide 2)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca,  st * sa, a * ct],
                     [st,  ct * ca, -ct * sa, a * st],
                     [0.0,      sa,       ca,      d],
                     [0.0,     0.0,      0.0,    1.0]])


def fk_all(q):
    Ts = [np.eye(4)]
    for i in range(N):
        Ts.append(Ts[-1] @ dh_T(DH[i, 0], DH[i, 1], DH[i, 2], q[i]))
    return Ts


def fk(q):
    return fk_all(q)[-1]


def jacobian(Ts):
    """Geometric Jacobian [Jv; Jw] (all joints revolute)."""
    pe = Ts[-1][:3, 3]
    J = np.zeros((6, N))
    for i in range(N):
        z = Ts[i][:3, 2]
        p = Ts[i][:3, 3]
        J[:3, i] = np.cross(z, pe - p)
        J[3:, i] = z
    return J


def pose_error(T_des, T_cur):
    e_p = T_des[:3, 3] - T_cur[:3, 3]
    R_err = T_des[:3, :3] @ T_cur[:3, :3].T
    return e_p, rotvec(R_err)


def rotvec(R):
    """Axis * angle of a rotation matrix (fast, no SciPy overhead)."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if ang < 1e-8:
        return 0.5 * v
    if np.pi - ang < 1e-5:                       # near 180 deg: use the symmetric part
        B = (R + np.eye(3)) / 2.0
        k = np.argmax(np.diag(B))
        axis = B[:, k] / np.sqrt(B[k, k])
        if np.dot(axis, v) < 0:
            axis = -axis
        return ang * axis
    return ang / (2.0 * np.sin(ang)) * v


def _wrap(q):
    return (q + np.pi) % (2 * np.pi) - np.pi


def ik(T_des, q0, tol_p=1e-9, tol_o=1e-9, max_iter=150, lam=0.05):
    """Damped-least-squares IK. Returns (q, converged, iterations)."""
    q = np.array(q0, dtype=float)
    for it in range(max_iter):
        Ts = fk_all(q)
        e_p, e_o = pose_error(T_des, Ts[-1])
        if np.linalg.norm(e_p) < tol_p and np.linalg.norm(e_o) < tol_o:
            return q, True, it
        e = np.hstack([e_p, e_o])
        J = jacobian(Ts)
        dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), e)
        # step limiting keeps the iteration stable far from the target
        m = np.max(np.abs(dq))
        if m > 0.5:
            dq *= 0.5 / m
        q = _wrap(q + dq)
    return q, False, max_iter


def ik_robust(T_des, q_seed, n_restarts=12, rng=None):
    """IK with the given seed first, then random restarts. Respects joint limits."""
    rng = rng or np.random.default_rng(0)
    seeds = [np.asarray(q_seed, float)] + [rng.uniform(-Q_LIM, Q_LIM) for _ in range(n_restarts)]
    for s in seeds:
        q, ok, it = ik(T_des, s)
        if ok and np.all(np.abs(q) <= Q_LIM):
            return q, True, it
    return q, False, it


def unwrap_to(q, q_ref):
    """Shift each joint by multiples of 2*pi so q is the closest to q_ref."""
    return q - 2 * np.pi * np.round((q - q_ref) / (2 * np.pi))


def tool_down_pose(p):
    """Tool z-axis pointing straight down, tool x-axis pointing radially outward."""
    phi = np.arctan2(p[1], p[0])
    R = Rot.from_euler("z", phi).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T
