"""
Render the 60 s demo video (Python/matplotlib, 25 fps):  python render_video.py
Left: 3-D scene.  Right: live joint-velocity plot (shows the smooth, jitter-free profile).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from dh_model import fk_all
from motion import simulate, peg_xy, PEG_HEIGHT, DISC_RADII, DISC_THICK, Z_CLEAR

FPS = 25
OUTFILE = sys.argv[1] if len(sys.argv) > 1 else "output/demo_python.mp4"
LIMIT_FRAMES = int(sys.argv[2]) if len(sys.argv) > 2 else None

sim = simulate(3, 59.9, 0.02)
t, q, qd, grip, discs, seg, move = (sim[k] for k in ("t", "q", "qd", "grip", "discs", "seg", "move"))
n_moves = len(sim["moves"])
step = int(round(1 / (FPS * sim["dt"])))                       # 50 Hz -> 25 fps
idx = np.arange(0, len(t), step)
if LIMIT_FRAMES:
    idx = idx[:LIMIT_FRAMES]

BG, FG = "#0e1624", "#e6edf5"
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
ax = fig.add_axes([0.0, 0.0, 0.62, 1.0], projection="3d", facecolor=BG)
axv = fig.add_axes([0.68, 0.40, 0.30, 0.45], facecolor="#131d2e")
axt = fig.add_axes([0.68, 0.05, 0.30, 0.28], facecolor=BG); axt.axis("off")

# ---------------- static scene
ax.set_xlim(-0.05, 0.75); ax.set_ylim(-0.4, 0.4); ax.set_zlim(0, 0.6)
ax.set_box_aspect((0.8, 0.8, 0.6)); ax.view_init(elev=24, azim=-58)
ax.set_axis_off()
for gx in np.arange(-0.0, 0.76, 0.1):                          # floor grid (lines avoid 3-D depth-sort glitches)
    ax.plot([gx, gx], [-0.4, 0.4], [0, 0], lw=0.8, color="#2c3e5c")
for gy in np.arange(-0.4, 0.41, 0.1):
    ax.plot([0.0, 0.75], [gy, gy], [0, 0], lw=0.8, color="#2c3e5c")
for k in "ABC":                                               # pegs
    x, y = peg_xy(k)
    ax.plot([x, x], [y, y], [0, PEG_HEIGHT], lw=5, color="#8aa0b8")
    ax.text(x, y, PEG_HEIGHT + 0.04, k, color=FG, fontsize=13, ha="center")
th = np.linspace(0, 2 * np.pi, 28)
def cyl(cx, cy, cz, r, h):
    top = [(cx + r * np.cos(a), cy + r * np.sin(a), cz + h / 2) for a in th]
    bot = [(cx + r * np.cos(a), cy + r * np.sin(a), cz - h / 2) for a in th]
    polys = [top, bot]
    for i in range(len(th) - 1):
        polys.append([top[i], top[i + 1], bot[i + 1], bot[i]])
    return polys
disc_cols = ["#ffb347", "#5ad1c7", "#e8607a"]                 # small -> large
disc_coll = []
for k in range(3):
    c = Poly3DCollection(cyl(*discs[0][k], DISC_RADII[k], DISC_THICK), facecolor=disc_cols[k],
                         edgecolor="#0e1624", linewidth=0.4, alpha=1.0)
    ax.add_collection3d(c); disc_coll.append(c)
# base pedestal
base = Poly3DCollection(cyl(0, 0, 0.03, 0.12, 0.06), facecolor="#2b3a55", edgecolor="#0e1624", lw=0.4)
ax.add_collection3d(base)
arm, = ax.plot([], [], [], "-", lw=7, color="#d7dee8", solid_capstyle="round")
joints = ax.scatter([], [], [], s=70, color="#1fb6d6", depthshade=False)
f1, = ax.plot([], [], [], lw=3, color="#ff8c1a"); f2, = ax.plot([], [], [], lw=3, color="#ff8c1a")
shadow, = ax.plot([], [], [], lw=3, color="black", alpha=0.35)

# ---------------- velocity panel
JC = plt.cm.tab10(np.arange(6))
for i in range(6):
    axv.plot(t, qd[:, i], lw=1.1, color=JC[i], label=f"q{i+1}")
axv.set_xlim(0, t[-1]); axv.tick_params(colors=FG, labelsize=8)
axv.set_title("joint velocities [rad/s]", color=FG, fontsize=10)
for s in axv.spines.values(): s.set_color("#44546a")
axv.legend(ncol=6, fontsize=7, loc="upper right", labelcolor=FG, facecolor="#131d2e", edgecolor="none")
cursor = axv.axvline(0, color="#ff8c1a", lw=1.5)

fig.text(0.68, 0.93, "ROBOT-M1  ·  6-DOF manipulator", color="#1fb6d6", fontsize=15, weight="bold")
fig.text(0.68, 0.895, "Autonomous Tower of Hanoi  ·  DH kinematics + cubic-spline planning",
         color="#9db0c6", fontsize=8.5)
txt = axt.text(0, 1, "", color=FG, fontsize=11, va="top", family="monospace")

LABEL = {"approach": "moving to disc", "grasp": "closing gripper", "carry": "carrying disc",
         "release": "opening gripper", "home": "returning home"}
writer = FFMpegWriter(fps=FPS, bitrate=4500, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
with writer.saving(fig, OUTFILE, dpi=100):
    for n, i in enumerate(idx):
        Ts = fk_all(q[i])
        P = np.array([T[:3, 3] for T in Ts])
        arm.set_data_3d(P[:, 0], P[:, 1], P[:, 2])
        joints._offsets3d = (P[:, 0], P[:, 1], P[:, 2])
        tip, R = Ts[-1][:3, 3], Ts[-1][:3, :3]
        w = 0.065 if grip[i] < 0.5 else 0.045                   # finger half-gap (open / closed)
        for fl, sgn in ((f1, 1), (f2, -1)):
            lo = tip + R[:, 1] * w * sgn
            hi = lo - R[:, 2] * 0.07                              # tool z points down -> fingers go up
            fl.set_data_3d([lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]])
        shadow.set_data_3d(P[:, 0], P[:, 1], np.zeros(len(P)) + 0.001)
        for k in range(3):
            disc_coll[k].set_verts(cyl(*discs[i][k], DISC_RADII[k], DISC_THICK))
        cursor.set_xdata([t[i], t[i]])
        mv = min(move[i] + 1, n_moves)
        d, s_, e_ = sim["moves"][min(move[i], n_moves - 1)]
        txt.set_text(f"t = {t[i]:5.1f} s\n"
                     f"move {mv}/{n_moves}: disc {['S','M','L'][d]} {s_}->{e_}\n"
                     f"state: {LABEL[seg[i]]}\n"
                     f"gripper: {'CLOSED' if grip[i] > 0.5 else 'open'}\n"
                     f"TCP z: {Ts[-1][2, 3]*1000:5.0f} mm")
        writer.grab_frame()
        if n % 100 == 0:
            print(f"frame {n}/{len(idx)}", flush=True)
print("saved", OUTFILE)
