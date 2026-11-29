"""
Run everything for ROBOT-M1 (except the video):  python run_all.py
  - writes robot_m1.urdf              (Phase I)
  - verifies FK/IK accuracy           (Phase II  -> output/ik_verification.png, metrics.json)
  - simulates autonomous Hanoi task   (Phase III -> output/trajectory.csv, trajectory plots)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dh_model import fk, ik_robust, pose_error, Q_LIM, DH, N
from make_urdf import write_urdf, check_urdf
from motion import simulate, peg_xy, PEG_HEIGHT, DISC_RADII, DISC_THICK

OUT = "output"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
JC = plt.cm.tab10(np.arange(6))
metrics = {}

# ============================================================ Phase I : URDF
urdf = write_urdf("robot_m1.urdf")
metrics["urdf_vs_dh_fk_max_discrepancy_m"] = check_urdf(urdf)
print("URDF written; max FK discrepancy vs DH:", metrics["urdf_vs_dh_fk_max_discrepancy_m"])

# ============================================================ Phase II : IK verification
rng = np.random.default_rng(42)
N_TEST = 1000
pos_err, ori_err, iters, fails = [], [], [], 0
for _ in range(N_TEST):
    q_true = rng.uniform(-0.9 * Q_LIM, 0.9 * Q_LIM)           # random reachable pose
    T = fk(q_true)
    q_sol, ok, it = ik_robust(T, rng.uniform(-Q_LIM, Q_LIM), n_restarts=25, rng=rng)
    if not ok:
        fails += 1
        continue
    ep, eo = pose_error(T, fk(q_sol))
    pos_err.append(np.linalg.norm(ep) * 1e3)                   # mm
    ori_err.append(np.linalg.norm(eo) * 1e3)                   # mrad
    iters.append(it)
pos_err, ori_err = np.array(pos_err), np.array(ori_err)
metrics["ik_random_pose_test"] = {
    "poses": N_TEST, "converged": int(N_TEST - fails),
    "convergence_rate_pct": round(100 * (N_TEST - fails) / N_TEST, 1),
    "pos_error_mm_max": float(pos_err.max()), "pos_error_mm_mean": float(pos_err.mean()),
    "ori_error_mrad_max": float(ori_err.max()), "mean_iterations": float(np.mean(iters))}
print("IK random-pose test:", metrics["ik_random_pose_test"])

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(np.log10(pos_err + 1e-15), bins=30, color="#1ba3c6")
ax[0].axvline(0, color="r", ls="--", label="1 mm requirement")
ax[0].set(xlabel="log10(end-effector position error [mm])", ylabel="# poses",
          title=f"IK accuracy, {N_TEST - fails}/{N_TEST} random 6-D poses")
ax[0].legend()
ax[1].hist(iters, bins=25, color="#f08c1a")
ax[1].set(xlabel="iterations to converge", title="DLS-IK convergence speed")
plt.tight_layout(); plt.savefig(f"{OUT}/ik_verification.png", dpi=150); plt.close()

# ============================================================ Phase III : task simulation
sim = simulate(n_discs=3, total_time=59.9, dt=0.02)
t, q, qd, qdd, tcp = (sim[k] for k in ("t", "q", "qd", "qdd", "tcp"))
seg, moves = sim["seg"], sim["moves"]
dt = sim["dt"]
metrics["task"] = {"discs": 3, "moves": len(moves), "duration_s": float(t[-1] + dt),
                   "move_list": [f"disc{d}:{s}->{e}" for d, s, e in moves]}

# --- end-effector error at every grasp / place target (FK of the *planned joint angles*)
tgt_err = [np.linalg.norm(fk(sg.q_way[-1])[:3, 3] - sg.target) * 1e3
           for sg in sim["segs"] if sg.name in ("grasp", "release")]
metrics["task"]["target_error_mm_max"] = float(max(tgt_err))
metrics["task"]["n_targets_checked"] = len(tgt_err)
print("max end-effector error at pick/place targets [mm]:", metrics["task"]["target_error_mm_max"])

# --- smoothness
dq_step = np.abs(np.diff(qd, axis=0)).max()                    # biggest velocity jump between samples
jerk = np.abs(np.diff(qdd, axis=0) / dt)
metrics["task"]["max_joint_speed_rad_s"] = float(np.abs(qd).max())
metrics["task"]["max_velocity_jump_between_samples_rad_s"] = float(dq_step)
metrics["task"]["max_joint_accel_rad_s2"] = float(np.abs(qdd).max())
metrics["task"]["joint_range_deg"] = {f"q{i+1}": [float(np.rad2deg(q[:, i].min())), float(np.rad2deg(q[:, i].max()))]
                                      for i in range(N)}
tcp_v = np.linalg.norm(np.gradient(tcp, dt, axis=0), axis=1)
metrics["task"]["max_tcp_speed_m_s"] = float(tcp_v.max())
print("smoothness:", {k: metrics["task"][k] for k in ("max_joint_speed_rad_s", "max_velocity_jump_between_samples_rad_s")})

json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2)

# --- CSV for MATLAB (t, q1..q6, grip, tcp xyz, disc0..2 xyz)
disc = sim["discs"]
cols = (["t"] + [f"q{i+1}" for i in range(6)] + ["grip", "tcp_x", "tcp_y", "tcp_z"] +
        [f"d{k}{c}" for k in range(3) for c in "xyz"])
data = np.column_stack([t, q, np.array(sim["grip"]), tcp, disc.reshape(len(t), -1)])
np.savetxt(f"{OUT}/trajectory.csv", data, delimiter=",", header=",".join(cols), comments="", fmt="%.8f")

# --- plots
bounds = np.cumsum([0] + [int(round(s.dur / dt)) for s in sim["segs"]]) * dt
def shade(ax):
    for s, b0, b1 in zip(sim["segs"], bounds[:-1], bounds[1:]):
        if s.name == "carry":
            ax.axvspan(b0, b1, color="#1ba3c6", alpha=0.07, lw=0)

fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
for i in range(6):
    ax[0].plot(t, np.rad2deg(q[:, i]), color=JC[i], label=f"q{i+1}")
    ax[1].plot(t, qd[:, i], color=JC[i])
    ax[2].plot(t, qdd[:, i], color=JC[i])
ax[3].plot(t, tcp_v, color="k")
ax[0].set_ylabel("joint angle [deg]"); ax[1].set_ylabel("velocity [rad/s]")
ax[2].set_ylabel("accel [rad/s²]"); ax[3].set_ylabel("TCP speed [m/s]"); ax[3].set_xlabel("time [s]")
ax[0].legend(ncol=6, loc="upper right"); ax[0].set_title("Cubic-spline trajectories (shaded = carrying a disc)")
for a in ax: shade(a)
plt.tight_layout(); plt.savefig(f"{OUT}/trajectory_profiles.png", dpi=150); plt.close()

fig = plt.figure(figsize=(8, 6))
a3 = fig.add_subplot(111, projection="3d")
a3.plot(tcp[:, 0], tcp[:, 1], tcp[:, 2], lw=1.2, color="#1ba3c6", label="TCP path")
for k in "ABC":
    x, y = peg_xy(k); a3.plot([x, x], [y, y], [0, PEG_HEIGHT], lw=4, color="k"); a3.text(x, y, PEG_HEIGHT + .02, k)
a3.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", title="End-effector path (3 discs, 7 moves)")
a3.set_box_aspect((1, 1, 0.6)); a3.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/tcp_path_3d.png", dpi=150); plt.close()

print("done ->", OUT)
