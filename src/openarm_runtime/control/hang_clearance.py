"""Free-body left-post trials and right open-jaw approach geometry."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .hang import OFFSET, PALM
from .hang_sim import check_wrist, station
from .openarm_model import PoseSE3
from .refined_twin import pads
from .tabletop_runner import HANG, HZ, grip, progress


def approach(orientation, direction):
    twin = station(HANG, 0.85)
    m, d = twin.model, twin.data
    # Evaluate the rigid tool sweep independently of arm reachability.
    tcp = d.body("xarm_right_hand_tcp")
    kin = twin.kinematics
    twin.set_bimanual_state(kin.ready_rad["left"], kin.ready_rad["right"], 1.0, 1.0)
    tool = [*pads(m, "right"), m.geom("right_hand_body").id]
    mug = np.flatnonzero(m.geom_bodyid == d.body("amber").id)
    # Move the free mug in the tool frame instead of changing arm joints.
    R = tcp.xmat.reshape(3, 3) @ orientation.T
    start = m.jnt_qposadr[m.body("amber").jntadr[0]]
    d.qpos[start + 3 : start + 7] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
    result = []
    for group in (mug[:-3], mug[-3:]):
        clearance = 0.15
        for u in np.linspace(0.12, 0, 121):
            d.qpos[start : start + 3] = tcp.xpos - R @ (OFFSET + u * direction)
            mj.mj_forward(m, d)
            for a in tool:
                for b in group:
                    clearance = min(clearance, mj.mj_geomDistance(m, d, a, b, clearance, None))
        result.append(clearance * 1000)
    return result


def post_trial(z, yaw, pitch):
    """Left arm from Ready, pinch, try to lift 12 mm, then translate/turn."""
    t = station(HANG, 0.85)
    m, d = t.model, t.data
    kin = t.kinematics
    q = kin.ready_rad["left"]
    g = kin.ready_gripper_open_frac
    tree = d.body("tree")
    fingers = pads(m, "left")
    base = HANG["tree"].xyz
    pos = np.add(base, [0, 0, z])
    rot = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ grip(pitch, 0)
    current = None
    tick = 0
    peak = 0.0
    for label, target, angle, opening, seconds in (
        ("approach", pos - 0.085 * rot[:, 2], 0, 1.0, 1.5),
        ("enter", pos, 0, 1.0, 1.0),
        ("close", pos, 0, 0.10, 0.65),
        ("lift", np.add(pos, [0, 0, 0.012]), 0, 0.10, 0.55),
        ("move", np.add(pos, [0.015, 0, 0.012]), 5, 0.10, 0.75),
        ("place", np.add(pos, [0.015, 0, 0.0035]), 5, 0.10, 0.6),
        ("open", np.add(pos, [0.015, 0, 0.0035]), 5, 1.0, 0.6),
        ("back", np.add(pos, [0.015, 0, 0.0035]) - 0.085 * rot[:, 2], 5, 1.0, 1.0),
    ):
        points = [q]
        for u in [1.0] if current is None else np.linspace(0, 1, 21)[1:]:
            loc = target if current is None else current + (target - current) * u
            R = (
                Rotation.from_euler(
                    "z", 5 if label in ("place", "open", "back") else angle * u, degrees=True
                ).as_matrix()
                @ rot
            )
            r = kin.solve_ik_dls(
                "left",
                PoseSE3(loc, R),
                q_init=points[-1],
                nullspace_gain=0,
                restarts=0,
                pos_tol_m=1e-5,
                rot_tol_rad=1e-4,
            )
            if not r.success:
                return label, "IK", peak
            points.append(r.q_rad)
        path = CubicSpline(np.linspace(0, 1, len(points)), points)
        x, v = progress(np.linspace(0, 1, 100))
        n = int(np.ceil(max(seconds, np.max(abs(path(x, 1) * v[:, None])) / 1.05) * HZ))
        x, v = progress(np.arange(1, n + 1) / n)
        try:
            check_wrist(path(x))
        except ValueError:
            return label, "planned J7", peak
        for a, b, w in zip(
            path(x), path(x, 1) * v[:, None] * HZ / n, g + (opening - g) * x, strict=True
        ):
            t.command_side("left", a, w, dq_rad_s=b)
            for _ in range((tick + 1) * 1000 // HZ - tick * 1000 // HZ):
                mj.mj_step(m, d)
                peak = max(peak, abs(np.degrees(d.qpos[t._qpos_idx["left"][6]])))
                if peak >= 50:
                    return label, "J7", peak
                jaws = set()
                for i, j in d.contact.geom:
                    if m.geom_bodyid[i] == tree.id:
                        i, j = j, i
                    if m.geom(i).name == "desk_top" and m.geom(j).name == "base":
                        continue
                    if (
                        i in fingers
                        and m.geom(j).name == "post"
                        and label in ("close", "lift", "move", "place", "open")
                    ):
                        jaws.add(fingers[i])
                    elif (
                        m.geom_bodyid[j] == tree.id
                        or m.geom(i).name.startswith("left_")
                        or m.geom(j).name.startswith("left_")
                    ):
                        return label, m.geom(i).name + "/" + m.geom(j).name, peak
                if tree.xmat[8] < np.cos(np.radians(1)):
                    return label, "tip", peak
            tick += 1
        if label in ("close", "lift", "move") and len(jaws) < 2:
            return label, "lost post", peak
        if label in ("lift", "move") and tree.xpos[2] - base[2] < 0.005:
            return label, "no lift", (tree.xpos - base) * 1000, peak
        q, g, current = points[-1], opening, target
    return (
        "move",
        (tree.xpos - base) * 1000,
        np.degrees(np.arctan2(tree.xmat[3], tree.xmat[0])),
        peak,
    )


if __name__ == "__main__":
    for direction in ([0, 0, 1], [-1, 0, 0]):
        print(direction, approach(PALM, np.array(direction)))
    print("top down at 52 mm", approach(grip(90, 0), np.array([0, 0, 1])))
    for z in [0.07, 0.087, 0.152, 0.236]:
        for yaw, pitch in [(-45, 30), (-35, 15), (-25, 20)]:
            print(z, yaw, pitch, post_trial(z, yaw, pitch))
