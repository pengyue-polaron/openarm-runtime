"""Upright right-hand transfers. All Cartesian arguments are base-frame mm."""

from dataclasses import replace

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

from . import dry_pour as dp
from .refined_twin import pads
from .tabletop import tabletop

YAW = 30.0
PITCH = 18.0
HEIGHT = 48.0
LIFT = 52.0
CLAMP = 0.54


def segment_distance(point, a, b):
    ab = np.subtract(b, a)
    t = np.clip(np.dot(np.subtract(point, a), ab) / max(ab @ ab, 1e-9), 0, 1)
    return float(np.linalg.norm(np.subtract(point, a) - t * ab))


def check_joints(samples):
    for side in ("left", "right"):
        q = np.stack([getattr(s, "q_" + side) for s in samples])
        low, high = dp.KIN.joint_limits(side)
        if not (
            np.isfinite(q).all()
            and np.max(abs(q[:, 6])) < np.radians(50)
            and np.minimum(q - low, high - q).min() >= np.radians(4)
        ):
            raise ValueError(f"{side} joint margin")
    return dp.check_path(samples)


def plan(white, start, end, clamp=CLAMP):
    for pt in white, start, end:
        if np.shape(pt) != (2,) or not np.isfinite(pt).all() or pt[0] < 260:
            raise ValueError("Invalid cup location")
    if segment_distance(white, start, end) < 120 or np.linalg.norm(np.subtract(white, end)) < 135:
        raise ValueError("Unsafe cup spacing")
    if not 0.50 <= clamp <= 0.56:
        raise ValueError("Invalid clamp")
    q = dp.READY
    samples = [
        dp.TrajectorySample(0, dp.KIN.ready_rad["left"], np.zeros(7), q, np.zeros(7), 0.5, 1.0)
    ]
    ends = {}

    def point(xy, z, back=0):
        return np.r_[xy + (1.0 - back) * dp.rot(YAW)[:2, 0], z, YAW, 0.0, 0.0]

    def stroke(name, seconds, points=(), opening=None):
        s = samples[-1]
        waypoints = [s.q_right, *(dp.joint(pt, pitch=PITCH) for pt in points)]
        if name == "ready":
            waypoints.append(q)
        if len(waypoints) == 1:
            waypoints.append(s.q_right)
        spline = CubicSpline(np.linspace(0, 1, len(waypoints)), waypoints)
        u, v = dp.progress(np.linspace(0, 1, 301))
        n = int(np.ceil(max(seconds, np.max(abs(spline(u, 1) * v[:, None])) / 1.1) * dp.HZ))
        u, v = dp.progress(np.arange(1, n + 1) / n)
        g = s.gripper_right
        width = g + u * ((opening if opening is not None else g) - g)
        if opening is not None:
            width[-1] = opening
        offset = len(samples) - 1
        samples.extend(
            replace(s, t_s=(offset + i) / dp.HZ, q_right=a, dq_right=b, gripper_right=float(c))
            for i, (a, b, c) in enumerate(
                zip(spline(u), spline(u, 1) * v[:, None] * dp.HZ / n, width, strict=True), 1
            )
        )
        ends[name] = len(samples) - 1

    def move(name, a, b, sec):
        stroke(name, sec, np.linspace(a, b, 31)[1:])

    high = point(start, 160, 78)
    entry = point(start, HEIGHT, 78)
    down = point(start, HEIGHT)
    test = point(start, HEIGHT + 25)
    lift = point(start, HEIGHT + LIFT)
    carry = point(end, HEIGHT + LIFT)
    place = point(end, HEIGHT + 1)
    back = point(end, HEIGHT + 1, 78)
    stroke("approach", 1.15, [high])
    move("entry", high, entry, 0.85)
    move("down", entry, down, 0.8)
    stroke("close", 0.65, opening=clamp)
    move("test", down, test, 0.7)
    move("lift", test, lift, 0.72)
    move("carry", lift, carry, max(0.85, np.linalg.norm(np.subtract(end, start)) / 0.095 / 1000))
    move("place", carry, place, 0.86)
    stroke("release", 0.65, opening=1.0)
    move("back", place, back, 0.8)
    move("clear", back, point(end, 160, 78), 0.85)
    stroke("ready", 1.15)
    check_joints(samples)
    return dp.Motion(samples, ends, "right")


def verify(motion, white, start, end):
    """Replay both free cups with compliant pads and four loose balls in yellow."""

    def scene(root):
        dp.calibrated(root)
        for i in range(4):
            bead = root.find(f".//body[@name='bead{i}']")
            pos = (
                np.fromstring(bead.get("pos"), sep=" ")
                + np.r_[np.subtract(start, white), 3] * 0.001
            )
            bead.set("pos", " ".join(map(str, pos)))

    t = tabletop(
        {
            "source": dp.Pose(*np.multiply(white, 0.001)),
            "target": dp.Pose(*np.multiply(start, 0.001)),
        },
        beads=True,
        refined=True,
        visual=scene,
    )
    t.set_bimanual_state(dp.KIN.ready_rad["left"], dp.READY + dp.BIAS, 0.5, 1.0)
    m, d = t.model, t.data
    finger = pads(m, "right")
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    allowed = {
        frozenset(p)
        for p in [
            ("target", "desk_top"),
            ("source", "desk_top"),
            *(("target", names[f]) for f in finger),
        ]
    }
    cup = d.body("target")
    src = d.body("source")
    e = motion.ends
    checker = dp.SceneCollisionChecker(dp.KIN)
    errors = {}
    peak = shift = tilt = 0.0
    distance = low = contact_z = 1e6
    widths = []
    j7 = []
    balls = [m.body(f"bead{i}").id for i in range(4)]
    for i, s in enumerate(motion.samples):
        report = checker.check_state(s.q_left, s.q_right)
        if report.collision:
            errors.setdefault("collision", (i, report.detail))
        t.command_side("right", s.q_right + dp.BIAS, s.gripper_right, dq_rad_s=s.dq_right)
        for _ in range((i + 1) * 1000 // dp.HZ - i * 1000 // dp.HZ):
            mj.mj_step(m, d)
            j7.append(d.qpos[t._qpos_idx["right"][6]] - dp.BIAS[6])
            height = cup.xpos[2] * 1000 - 248
            peak = max(peak, height)
            distance = min(distance, np.linalg.norm((cup.xpos - src.xpos)[:2]) * 1000)
            shift = max(shift, np.linalg.norm(src.xpos[:2] * 1000 - white))
            tilt = max(tilt, np.degrees(np.arccos(np.clip(cup.xmat[8], -1, 1))))
            retained = (d.xpos[balls] - cup.xpos) @ cup.xmat.reshape(3, 3) * 1000
            if np.any(np.linalg.norm(retained[:, :2], axis=1) > 34) or np.any(
                abs(retained[:, 2] - 45) > 45
            ):
                errors.setdefault("spill", i)
            if e["lift"] <= i <= e["carry"]:
                low = min(low, height)
            contacts = set()
            for k, (a, b) in enumerate(d.contact.geom):
                pair = frozenset([names[a], names[b]])
                if any(n.startswith("bead") for n in pair) and all(
                    n == "target" or n.startswith("bead") for n in pair
                ):
                    continue
                if pair not in allowed:
                    errors.setdefault(str(sorted(pair)), i)
                if "target" in pair and (a in finger or b in finger):
                    contacts.add(finger[a if a in finger else b])
                    contact_z = min(contact_z, (d.contact.pos[k, 2] - cup.xpos[2]) * 1000)
            if e["close"] < i < e["place"]:
                if len(contacts) != 2:
                    errors.setdefault("grip", i)
                # Inner distance between compressed pad planes at contact.
                centers = [d.geom(g).xpos for g in finger if names[g].endswith("_1")]
                widths.append(np.linalg.norm(centers[0] - centers[1]) * 1000 - 10)
    j = np.degrees(j7)
    result = {
        "clamp": motion.samples[e["close"]].gripper_right,
        "j7_sim": [j.min(), j.max()],
        "max_tilt_deg": tilt,
        "white_shift_mm": shift,
        "min_dist_mm": distance,
        "min_contact_z_mm": contact_z,
        "grip_mm": np.percentile(widths, [0, 50, 100]).tolist(),
        "lift_mm": peak,
        "carry_min_mm": low,
        "place_error_mm": np.linalg.norm(cup.xpos[:2] * 1000 - end),
        "errors": errors,
        "seconds": len(motion.samples) / dp.HZ,
    }
    if errors or not (
        distance >= 120
        and tilt < 3
        and shift < 1
        and low >= 45
        and peak <= 60
        and contact_z >= 21
        and max(abs(j)) < 50
        and result["place_error_mm"] < 5
        and 72 < result["grip_mm"][1] < 76
        and abs(height) < 1
        and cup.xmat[8] > 0.999
    ):
        raise ValueError(f"Yellow replay rejected {result}")
    return result
