"""
Phase III - Autonomous task planning: Tower-of-Hanoi pick-and-place.

Pipeline (fully autonomous, no manual input):
  1. hanoi(n)            -> list of disc moves (recursive solver = the "brain")
  2. cart_path()         -> Cartesian via-points  grasp -> lift -> arc -> lift -> place
  3. IK on every via-point (seeded with the previous solution => continuous branch)
  4. clamped CUBIC SPLINE through the joint-space via-points (zero start/end velocity)
  5. sample at 50 Hz -> q, qd, qdd, gripper state, disc positions
"""
import numpy as np
from scipy.interpolate import CubicSpline
from dh_model import fk, ik_robust, tool_down_pose, unwrap_to, Q_LIM, N

# ------------------------------------------------------------------ workspace
PEG_RADIUS_FROM_BASE = 0.50                      # [m]
PEG_ANGLES_DEG = {"A": -35.0, "B": 0.0, "C": 35.0}
PEG_HEIGHT = 0.12
DISC_THICK = 0.03
DISC_RADII = [0.05, 0.075, 0.10]                 # disc 0 = SMALLEST (top of the stack)
Z_CLEAR = 0.30                                   # TCP height while carrying [m]
HOME_P = np.array([0.40, 0.0, 0.42])             # hover position (home)


def peg_xy(name):
    a = np.deg2rad(PEG_ANGLES_DEG[name])
    return PEG_RADIUS_FROM_BASE * np.array([np.cos(a), np.sin(a)])


def disc_z(level):                               # disc centre height at stack level
    return DISC_THICK * (level + 0.5)


def hanoi(n, src="A", aux="B", dst="C"):
    if n == 0:
        return []
    return hanoi(n - 1, src, dst, aux) + [(n - 1, src, dst)] + hanoi(n - 1, aux, src, dst)


# ------------------------------------------------------------------ geometry
def cart_path(p0, p1, n_mid=3):
    """grasp/place point -> straight up -> straight line at Z_CLEAR -> straight down."""
    up0 = np.array([p0[0], p0[1], Z_CLEAR])
    up1 = np.array([p1[0], p1[1], Z_CLEAR])
    mids = [up0 + (up1 - up0) * (k / (n_mid + 1)) for k in range(1, n_mid + 1)]
    pts = [p0, up0] + mids + [up1, p1]
    return [np.asarray(p, float) for p in pts]


def solve_path(points, q_seed):
    qs, prev = [], np.asarray(q_seed, float)
    for p in points:
        q, ok, _ = ik_robust(tool_down_pose(p), prev)
        if not ok:
            raise RuntimeError(f"IK failed at {p}")
        q = unwrap_to(q, prev)
        qs.append(q)
        prev = q
    return np.array(qs)


class Seg:
    """One motion segment; spline lives on u in [0,1], real time t = u * dur."""

    def __init__(self, name, q_way, weights, dur, move, holding, grip):
        self.name, self.dur, self.move, self.holding, self.grip = name, dur, move, holding, grip
        self.q_way = q_way
        if len(q_way) == 1:                      # dwell: hold still
            q_way = np.vstack([q_way[0], q_way[0]])
            u = np.array([0.0, 1.0])
        else:                                    # chord-length (Cartesian) time law
            u = np.cumsum(np.r_[0.0, weights]);  u = u / u[-1]
        self.spl = CubicSpline(u, q_way, bc_type="clamped")   # zero end velocities

    def at(self, t):
        u = min(max(t / self.dur, 0.0), 1.0)
        return (self.spl(u), self.spl(u, 1) / self.dur, self.spl(u, 2) / self.dur ** 2)


def build_segments(n_discs=3, total_time=60.0, dt=0.02):
    # ---- initial state: all discs on peg A, big at the bottom
    stacks = {"A": list(range(n_discs - 1, -1, -1)), "B": [], "C": []}   # bottom -> top
    # ---- home configuration (tool-down hover)
    q_home, ok, _ = ik_robust(tool_down_pose(HOME_P), np.zeros(N))
    assert ok
    segs, cur_q, cur_p = [], q_home, HOME_P.copy()
    moves = hanoi(n_discs)
    W = dict(approach=3.0, grip=0.4, carry=4.4, home=3.0)

    for m_idx, (disc, src, dst) in enumerate(moves):
        # --- positions of grasp and place (TCP at the disc centre)
        lvl_src = len(stacks[src]) - 1
        p_src = np.r_[peg_xy(src), disc_z(lvl_src)]
        lvl_dst = len(stacks[dst])
        p_dst = np.r_[peg_xy(dst), disc_z(lvl_dst)]

        # 1) approach: current pose -> grasp pose (empty gripper)
        if m_idx == 0:
            pts = [cur_p, np.r_[p_src[:2], Z_CLEAR], p_src]
        else:
            pts = cart_path(cur_p, p_src)
        q = solve_path(pts, cur_q)
        w = np.linalg.norm(np.diff(pts, axis=0), axis=1) + 1e-9
        segs.append(Seg("approach", q, w, W["approach"], m_idx, None, 0.0))
        cur_q, cur_p = q[-1], p_src

        # 2) close gripper
        segs.append(Seg("grasp", q[-1:], None, W["grip"], m_idx, None, 1.0))
        segs[-1].target = p_src.copy()

        # 3) carry: grasp -> lift -> arc -> lift -> place (disc travels with the TCP)
        pts = cart_path(p_src, p_dst)
        q = solve_path(pts, cur_q)
        w = np.linalg.norm(np.diff(pts, axis=0), axis=1) + 1e-9
        segs.append(Seg("carry", q, w, W["carry"], m_idx, disc, 1.0))
        cur_q, cur_p = q[-1], p_dst

        # 4) open gripper
        segs.append(Seg("release", q[-1:], None, W["grip"], m_idx, None, 0.0))
        segs[-1].target = p_dst.copy()
        stacks[src].pop()
        stacks[dst].append(disc)
        segs[-1].disc_final = (disc, p_dst.copy())

    # 5) return home
    up = np.r_[cur_p[:2], Z_CLEAR]
    pts = [cur_p, up, 0.5 * (up + HOME_P), HOME_P]
    q = solve_path(pts, cur_q)
    w = np.linalg.norm(np.diff(pts, axis=0), axis=1) + 1e-9
    segs.append(Seg("home", q, w, W["home"], len(moves), None, 0.0))

    # ---- scale all durations so the whole demo lasts exactly total_time, on the dt grid
    s = total_time / sum(sg.dur for sg in segs)
    for sg in segs:
        sg.dur = max(dt, round(sg.dur * s / dt) * dt)
    return segs, moves, q_home


def initial_disc_positions(n_discs):
    pA = peg_xy("A")
    return {k: np.r_[pA, disc_z(n_discs - 1 - k)] for k in range(n_discs)}


def simulate(n_discs=3, total_time=60.0, dt=0.02):
    segs, moves, q_home = build_segments(n_discs, total_time, dt)
    disc_pos = initial_disc_positions(n_discs)
    rec = {k: [] for k in ["t", "q", "qd", "qdd", "tcp", "grip", "seg", "move", "discs"]}
    t_glob = 0.0
    for sg in segs:
        n = int(round(sg.dur / dt))
        for k in range(n):
            q, qd, qdd = sg.at(k * dt)
            tcp = fk(q)[:3, 3]
            if sg.holding is not None:
                disc_pos[sg.holding] = tcp.copy()          # disc rides with the gripper
            rec["t"].append(t_glob + k * dt)
            rec["q"].append(q); rec["qd"].append(qd); rec["qdd"].append(qdd)
            rec["tcp"].append(tcp); rec["grip"].append(sg.grip)
            rec["seg"].append(sg.name); rec["move"].append(sg.move)
            rec["discs"].append(np.array([disc_pos[i] for i in range(n_discs)]))
        t_glob += n * dt
        if hasattr(sg, "disc_final"):
            d, p = sg.disc_final
            disc_pos[d] = p.copy()
    out = {k: (np.array(v) if k != "seg" else np.array(v)) for k, v in rec.items()}
    out["moves"], out["segs"], out["dt"] = moves, segs, dt
    return out
