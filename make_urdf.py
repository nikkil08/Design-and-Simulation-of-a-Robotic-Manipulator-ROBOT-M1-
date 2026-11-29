"""
Phase I - Virtual modelling: generate a URDF directly from the DH table.

Standard DH:  T_i = Rz(q_i) [Tz(d_i) Tx(a_i) Rx(alpha_i)]
URDF joint i rotates about its own z-axis, then the *next* joint origin is the fixed
transform  Tz(d_i) Tx(a_i) Rx(alpha_i).  So

    joint_1 origin   = identity
    joint_(i+1) origin = xyz (a_i, 0, d_i), rpy (alpha_i, 0, 0)
    tool0 (fixed)    = xyz (a_6, 0, d_6), rpy (alpha_6, 0, 0)

Because the URDF is *generated* from the same table the solver uses, the two can never
disagree. `check_urdf()` proves it by composing the URDF transforms independently.
"""
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot
from dh_model import DH, N, Q_LIM, fk

COLORS = {"base": "0.15 0.17 0.22 1", "joint": "0.10 0.65 0.80 1",
          "link": "0.85 0.87 0.90 1", "tool": "0.95 0.55 0.10 1"}


def _cyl(radius, length, xyz, rpy, color, tag):
    return (f'    <{tag}>\n      <origin xyz="{xyz[0]:.4f} {xyz[1]:.4f} {xyz[2]:.4f}" '
            f'rpy="{rpy[0]:.4f} {rpy[1]:.4f} {rpy[2]:.4f}"/>\n'
            f'      <geometry><cylinder radius="{radius}" length="{abs(length):.4f}"/></geometry>\n'
            + (f'      <material name="{color}"/>\n' if tag == "visual" else "") + f'    </{tag}>\n')


def _box(size, xyz, color, tag):
    return (f'    <{tag}>\n      <origin xyz="{xyz[0]:.4f} {xyz[1]:.4f} {xyz[2]:.4f}" rpy="0 0 0"/>\n'
            f'      <geometry><box size="{size[0]} {size[1]} {size[2]}"/></geometry>\n'
            + (f'      <material name="{color}"/>\n' if tag == "visual" else "") + f'    </{tag}>\n')


def _both(fn, *args):
    """Same geometry for <visual> and <collision> (collision mesh accuracy)."""
    return fn(*args, tag="visual") + fn(*args, tag="collision")


def _link_geometry(i):
    """Geometry in the frame of link i (i = 1..6): a joint housing + the DH link offsets."""
    a, alpha, d = DH[i - 1]
    g = ""
    # joint housing around the joint axis (z)
    g += _both(_cyl, 0.055, 0.10, (0, 0, 0), (0, 0, 0), "joint")
    # d-offset along z
    if abs(d) > 1e-9:
        g += _both(_cyl, 0.035, d, (0, 0, d / 2), (0, 0, 0), "link")
    # a-offset along x (at height d)
    if abs(a) > 1e-9:
        g += _both(_cyl, 0.035, a, (a / 2, 0, d), (0, np.pi / 2, 0), "link")
        g += _both(_cyl, 0.050, 0.09, (a, 0, d), (0, 0, 0), "joint")
    return g


def build_urdf(name="robot_m1"):
    r = ['<?xml version="1.0"?>', f'<robot name="{name}">']
    for k, c in COLORS.items():
        r.append(f'  <material name="{k}"><color rgba="{c}"/></material>')
    # base
    r.append('  <link name="base_link">\n' +
             _both(_cyl, 0.12, 0.06, (0, 0, 0.03), (0, 0, 0), "base") +
             "  </link>")
    parent = "base_link"
    for i in range(1, N + 1):
        if i == 1:
            xyz, rpy = (0, 0, 0), (0, 0, 0)
        else:
            a, alpha, d = DH[i - 2]
            xyz, rpy = (a, 0, d), (alpha, 0, 0)
        lim = Q_LIM[i - 1]
        r.append(f'  <link name="link_{i}">\n{_link_geometry(i)}  </link>')
        r.append(f'  <joint name="joint_{i}" type="revolute">\n'
                 f'    <parent link="{parent}"/>\n    <child link="link_{i}"/>\n'
                 f'    <origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="{rpy[0]:.12f} {rpy[1]} {rpy[2]}"/>\n'
                 f'    <axis xyz="0 0 1"/>\n'
                 f'    <limit lower="{-lim:.5f}" upper="{lim:.5f}" effort="100" velocity="3.14"/>\n  </joint>')
        parent = f"link_{i}"
    a, alpha, d = DH[N - 1]
    # gripper (two fingers) on the tool frame
    grip = ""
    for s in (-1, 1):
        grip += _both(_box, (0.012, 0.012, 0.05), (0, s * 0.035, -0.025), "tool")
    grip += _both(_box, (0.012, 0.09, 0.012), (0, 0, -0.05), "tool")
    r.append(f'  <link name="tool0">\n{grip}  </link>')
    r.append(f'  <joint name="tool0_joint" type="fixed">\n    <parent link="link_{N}"/>\n'
             f'    <child link="tool0"/>\n    <origin xyz="{a} 0 {d}" rpy="{alpha:.12f} 0 0"/>\n  </joint>')
    r.append("</robot>")
    return "\n".join(r)


def write_urdf(path):
    with open(path, "w") as f:
        f.write(build_urdf())
    return path


def check_urdf(path, n_tests=500, seed=0):
    """Independent FK from the URDF joint origins (no DH code used) vs DH forward kinematics."""
    root = ET.parse(path).getroot()
    joints = []
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(v) for v in o.get("xyz").split()])
        rpy = np.array([float(v) for v in o.get("rpy").split()])
        T = np.eye(4)
        T[:3, :3] = Rot.from_euler("xyz", rpy).as_matrix()   # URDF rpy == extrinsic xyz
        T[:3, 3] = xyz
        joints.append((j.get("type"), T))
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_tests):
        q = rng.uniform(-Q_LIM, Q_LIM)
        T = np.eye(4)
        qi = 0
        for typ, To in joints:
            T = T @ To
            if typ == "revolute":
                Rz = np.eye(4)
                Rz[:3, :3] = Rot.from_euler("z", q[qi]).as_matrix()
                T = T @ Rz
                qi += 1
        worst = max(worst, np.linalg.norm(T[:3, 3] - fk(q)[:3, 3]),
                    np.linalg.norm(T[:3, :3] - fk(q)[:3, :3]))
    return worst


if __name__ == "__main__":
    p = write_urdf("robot_m1.urdf")
    print("wrote", p, "| max URDF-vs-DH FK discrepancy:", check_urdf(p))
