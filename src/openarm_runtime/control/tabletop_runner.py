"""Independent offline 150 Hz trials. No policy socket or hardware backend."""

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .depth_scene import DESK, Pose, Scene, Tube
from .openarm_model import OpenArmKinematics, PoseSE3
from .refined_twin import blend, pads
from .tabletop import PEGS, tabletop

POUR = {"source": Pose(0.320, 0.250), "target": Pose(0.470, 0.150)}
HANG = {"amber": Pose(0.300, -0.240), "tree": Pose(0.410, -0.060)}
HANG_LEFT = {"amber": Pose(0.300, 0.240), "tree": Pose(0.430, 0.060)}
HZ = 150


def insertion_scene():
    rack = Pose(0.300, -0.060, yaw=np.pi / 2)
    tubes = (
        Tube(Pose(0.300, -0.250), "red"),
        Tube(Pose(0.300, -0.060, DESK + 0.006), "yellow", 2),
        Tube(Pose(0.300, 0, DESK + 0.006), "white", 3),
    )
    return Scene(rack, (0.058, 0.120, 0.120), tubes)


def grip(pitch, roll):
    return Rotation.from_euler("XY", [roll, pitch], degrees=True).as_matrix() @ np.array(
        [[0, 0, 1], [0, -1, 0], [1, 0, 0]]
    )


def progress(u):
    """Cruise between cubic velocity ramps, with zero acceleration at joins."""
    a = 0.26
    x = np.minimum(u, 1 - u)
    p = np.minimum(1, x / a)
    z = (a * (p**3 - 0.5 * p**4) + np.maximum(0, x - a)) / (1 - a)
    return np.where(u > 0.5, 1 - z, z), p**2 * (3 - 2 * p) / (1 - a)


def plan(poses, side, *, refined=False, flow=False):
    kin = OpenArmKinematics()
    lo, hi = kin.joint_limits(side)
    # Keep the ready and contact poses fixed. A cross-body reach may need
    # another redundant elbow solution to preserve the joint reserve.
    seeds = (0,) if "source" in poses else (0, 10, -10)
    for elbow in seeds:
        samples, ends = _plan(kin, poses, side, refined, flow, elbow)
        if "source" in poses:
            return samples, ends
        q = np.stack([s[0] for s in samples])
        if np.minimum(q - lo, hi - q).min() > np.radians(5) and abs(q[:, 6]).max() < np.radians(50):
            return samples, ends
    raise ValueError("Insufficient joint reserve on hanging trajectory")


def _plan(kin, poses, side, refined, flow, elbow):
    pour = "source" in poses
    sign = 1 if side == "left" else -1
    ready = kin.ready_rad[side]
    q, g, current = ready, kin.ready_gripper_open_frac, None
    pitch = 16 if pour else 12
    yaw = Rotation.from_euler("z", 0 if pour else -sign * 12, degrees=True).as_matrix()
    samples = []
    ends = {}

    def move(label, dest=None, opening=None, secs=0.3):
        nonlocal q, g, current
        if opening is None:
            opening = g
        knots = [q]
        if dest is None:
            knots.append(ready)
        elif np.array_equal(current, dest):
            knots.append(q)
        else:
            for point in [dest] if current is None else np.linspace(current, dest, 21)[1:]:
                rot = yaw @ grip(pitch, point[3])
                if flow and not pour:
                    rot = Rotation.from_euler("z", point[4]).as_matrix() @ rot
                pose = PoseSE3(point[:3], rot)
                seed = knots[-1].copy()
                if current is None:
                    seed[2] += np.radians(elbow)
                r = kin.solve_ik_dls(
                    side,
                    pose,
                    q_init=seed,
                    nullspace_gain=0,
                    pos_tol_m=1e-6,
                    rot_tol_rad=1e-5,
                    restarts=0,
                )
                if not r.success:
                    raise ValueError(f"{label}: {r.message}")
                knots.append(r.q_rad)
        current = dest
        curve = CubicSpline(np.linspace(0, 1, len(knots)), knots)
        x, dx = progress(np.linspace(0, 1, 100))
        vel = abs(curve(x, 1) * dx[:, None]).max()
        n = int(np.ceil(max(secs, vel / 1.12) * HZ))
        x, dx = progress(np.arange(1, n + 1) / n)
        samples.extend(
            zip(curve(x), curve(x, 1) * dx[:, None] * HZ / n, g + (opening - g) * x, strict=True)
        )
        ends[label] = len(samples) - 1
        g, q = opening, knots[-1]

    source = poses["source" if pour else "amber"]
    pick = np.r_[np.add(source.xyz, [-0.004 if pour else -0.010, 0, 0.052]), 0.0]
    if not pour:
        if flow:
            pick[:3] = source.xyz + source.rotation @ [-0.010, 0, 0.052]
        pick = np.r_[pick, source.yaw if flow else 0.0]
    start = pick.copy()
    start[2] += 0.112
    move("approach", start, 1.0, 0.95)
    move("down", pick, secs=0.9)
    move("close", pick, 0.47 if pour else 0.65, secs=0.4 if flow and not pour else 0.3)
    move("lift", start, secs=0.85)
    if pour:
        above = np.r_[np.add(poses["target"].xyz, [0, sign * 0.061, 0.179]), 0.0]
        tilted = np.add(above, [0, 0, 0, sign * 116])
        move("carry", above, secs=0.8)
        move("pour", tilted, secs=1.55)
        move("wait", tilted, secs=0.45)
        move("untilt", above, secs=1.55)
        move("return", start, secs=0.8)
        move("place", pick, secs=0.9)
        move("release", pick, 1.0)
        move("retreat", start, secs=0.85)
    else:
        tip = PEGS[4 if sign == 1 else 1][2]
        # Approach the same peg in the stand frame; yaw changes during transport.
        tree = poses["tree"]
        turn = tree.rotation if flow else np.eye(3)
        enter = np.r_[tree.xyz + turn @ [-0.060, sign * 0.106, tip], 0.0, tree.yaw if flow else 0.0]
        advance = 0.052 if refined or flow else 0.060
        on = enter.copy()
        on[:3] += turn @ [0, -0.050 if side == "left" else advance, -0.014]
        low = on.copy()
        low[2] -= 0.020
        move("carry", enter, secs=0.8)
        move("thread", on, secs=0.75)
        move("lower", low, secs=0.5)
        move("release", low, 1.0)
        retreat = low.copy()
        retreat[:3] += turn @ [-0.069, sign * 0.014, 0]
        move("retreat", retreat, secs=0.8)
    move("ready", None, kin.ready_gripper_open_frac, 0.85)
    samples.extend([(q, np.zeros(7), g)] * (60 if pour else 300))
    return samples, ends


def tabletop_motion(poses, side, *, refined=False, flow=False):
    refined = refined or flow
    pour = "source" in poses
    samples, ends = plan(poses, side, refined=refined, flow=flow)
    if refined:
        q, v, g = zip(*samples, strict=True)
        joins = [
            "approach",
            "lift",
            "retreat",
            *(["carry", "untilt", "return"] if pour else ["carry", "thread"]),
        ]
        q, v = blend(q, v, ends, joins, flow=flow)
        samples = list(zip(q, v, g, strict=True))
    return samples, ends


def rollout(poses, side, *, refined=False, visual=None, flow=False, motion=None, observe=None):
    pour = "source" in poses
    obj, base = ("source", "target") if pour else ("amber", "tree")
    samples, ends = (
        motion if motion is not None else tabletop_motion(poses, side, refined=refined, flow=flow)
    )
    t = tabletop(
        {obj: poses[obj], base: poses[base]}, beads=pour, refined=refined or flow, visual=visual
    )
    m, d = t.model, t.data
    body, stand = d.body(obj), d.body(base)
    fingers = pads(m, side)
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    peg = "peg5" if side == "left" else "peg2"
    allowed = {
        frozenset(pair)
        for pair in [
            (obj, "desk_top"),
            ("target" if pour else "base", "desk_top"),
            *((obj, names[f]) for f in fingers),
        ]
    }
    if pour:
        allowed.update(
            frozenset((f"bead{i}", other))
            for i in range(4)
            for other in ["source", "target", *[f"bead{j}" for j in range(4)]]
        )
    else:
        allowed.update([frozenset((obj, peg)), frozenset((obj, "post"))])
    lo, hi = t.kinematics.joint_limits(side)
    margin = np.inf
    max_speed = tilt = shift = slip = 0.0
    frames = []
    errors = {}
    last_peg = -1
    if not pour:
        rod = m.geom(peg)
    # Surface distance for the active tool versus stand or pouring target.
    tool = [m.geom(f"{side}_hand_body").id, *fingers]
    obstacles = np.flatnonzero((m.geom_bodyid == stand.id) & (m.geom_contype != 0))
    clearance = 0.5
    tcp = d.body("xarm_" + side + "_hand_tcp")
    for i, (q, v, g) in enumerate(samples):
        if observe is not None:
            observe(t, side, q, v, g)
        t.command_side(side, q, g, dq_rad_s=v)
        for _ in range((i + 1) * 1000 // HZ - i * 1000 // HZ):
            mj.mj_step(m, d)
            actual = d.qpos[t._qpos_idx[side]]
            margin = min(
                margin, np.min(np.minimum(np.minimum(q, actual) - lo, hi - np.maximum(q, actual)))
            )
            max_speed = max(max_speed, np.max(abs(v)), np.max(abs(d.qvel[t._qvel_idx[side]])))
            tilt = max(tilt, np.arccos(np.clip(stand.xmat[8], -1, 1)))
            shift = max(shift, np.linalg.norm(stand.xpos[:2] - poses[base].xyz[:2]))
            grip_ids = set()
            for a, b in d.contact.geom:
                pair = frozenset((names[a], names[b]))
                if pair not in allowed:
                    errors.setdefault(tuple(sorted(pair)), i)
                if obj in pair:
                    grip_ids.update((a, b))
                    if peg in pair:
                        last_peg = i
                    if (
                        "desk_top" in pair
                        and ends["lift"] <= i <= ends["return" if pour else "ready"]
                    ):
                        errors.setdefault("dropped", i)
            if ends["close"] < i <= ends["place" if pour else "lower"] and {
                fingers[g] for g in grip_ids if g in fingers
            } != {"f1", "f2"}:
                errors.setdefault("grasp lost", i)
        if not pour and i >= ends["release"]:
            # Intersect the finite peg axis with the handle plane in mug coordinates.
            R = body.xmat.reshape(3, 3)
            p = (d.geom_xpos[rod.id] - body.xpos) @ R
            axis = d.geom_xmat[rod.id].reshape(3, 3)[:, 2] @ R
            offset = -p[1] / axis[1]
            x, _, z = p + offset * axis
            if not (abs(offset) < rod.size[1] and 0.0385 < x < 0.061 and 0.024 < z < 0.084):
                errors.setdefault("unthreaded", i)
        for a in tool:
            for b in obstacles:
                clearance = min(clearance, mj.mj_geomDistance(m, d, a, b, clearance, None))
        if i % 5 == 0:
            frames.append(d.qpos.copy())
        if ends["close"] <= i <= ends["place" if pour else "lower"]:
            relative = (body.xpos - tcp.xpos) @ tcp.xmat.reshape(3, 3)
            if i == ends["close"]:
                initial = relative
            slip = max(slip, np.linalg.norm(relative - initial))
        if i == ends["lift"]:
            lift = body.xpos[2] - DESK

    stats = {
        "tool_clearance_mm": clearance * 1000,
        "seconds": len(samples) / HZ,
        "release_s": ends["release"] / HZ,
        "margin_deg": np.degrees(margin),
        "speed": max_speed,
        "tilt_deg": np.degrees(tilt),
        "shift_mm": shift * 1000,
        "lift_mm": lift * 1000,
        "slip_mm": slip * 1000,
    }
    if pour:
        balls = np.array(
            [d.body(f"bead{i}").xpos - stand.xpos for i in range(4)]
        ) @ stand.xmat.reshape(3, 3)
        stats["transferred"] = int(
            np.sum(
                (np.linalg.norm(balls[:, :2], axis=1) < 0.029)
                & (balls[:, 2] > 0.009)
                & (balls[:, 2] < 0.085)
            )
        )
        stats["return_mm"] = np.linalg.norm(body.xpos - poses[obj].xyz) * 1000
        if stats["transferred"] != 4 or stats["return_mm"] > 3 or body.xmat[8] < 0.999:
            errors["pour"] = True
    else:
        stats["after_retract_s"] = (len(samples) - ends["retreat"] - 1) / HZ
        stats["last_contact_s"] = (len(samples) - 1 - last_peg) / HZ
        stats["swing_m_s"] = np.linalg.norm(body.cvel[3:])
        stats["height_mm"] = (body.xpos[2] - DESK) * 1000
        if stats["last_contact_s"] > 0.02 or stats["height_mm"] < 30:
            errors["hook"] = True
    if (
        errors
        or margin <= 0
        or max_speed > 1.2
        or shift > 0.002
        or tilt > 0.02
        or slip > 0.004
        or lift < 0.100
    ):
        raise ValueError(f"{errors} {stats}")
    return t, frames, stats
