"""Bimanual station dry pours. Cartesian geometry in base mm above the desk, angles in degrees."""

from dataclasses import dataclass
from functools import partial

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .collision import SceneCollisionChecker
from .depth_scene import DESK, Pose
from .openarm_model import OpenArmKinematics, PoseSE3
from .planner import TrajectorySample
from .refined_twin import STL, blend, finray_mesh, pads
from .residual import Grasp, compose
from .steep_transfer import checked, elbow_ik
from .tabletop import tabletop
from .tabletop_runner import grip, progress

HZ = 150
KIN = OpenArmKinematics(prefer_mink=False)
READY = KIN.ready_rad["right"]
SPOTS = np.array([[383.35, -176.05], [332, -195], [307, -146], [358, -159], [369, -219]])
YELLOW = np.array([388.63, -27.82])
PITCH = 14
ANGLE = 98
HEIGHT = 41
OFFSET = 16
# Local registration from five camera fits of the empty right hand across the
# workspace. This changes only task-space prediction, never encoder limits.
BIAS = np.radians([-0.27, 1.06, -0.03, -4.74, -1.45, 0.21, 0.10])
BASE = np.array([10.84, 5.46, -9.83])
TOOL = np.array([1.0, -3.0, 4.25])


LEFT_SPOTS = np.array([[392.0, 102.0], [350, 145], [320, 108], [325, 185], [376, 162]])
LEFT_TARGET = np.array([391.0, -27.5])
MIRROR = np.diag([1, -1, 1])
SIGNS = np.array([-1, -1, -1, 1, -1, -1, -1])
# Initial left estimate from Ready finger silhouettes. Refit before contact.
LEFT_BASE = np.array([5.0, 1.0, -7.0])
LEFT_TOOL = np.zeros(3)
LEFT_BIAS = BIAS * SIGNS
LEFT_PITCH = 18
DROOP = 25.0


def calibrated(root, side="right"):
    base, tool = (LEFT_BASE, LEFT_TOOL) if side == "left" else (BASE, TOOL)
    root.find(".//body[@name='xarm_body_link0']").set("pos", " ".join(map(str, base * 0.001)))
    for j, sign in enumerate((-1, 1), 1):
        finger = root.find(f".//joint[@name='xarm_{side}_finger_joint{j}']/..")
        xyz = np.add(tool, [0, sign * 13, 15])
        finger.set("pos", " ".join(map(str, xyz * 0.001)))
    # Hand CAD bounds in meshes_prepared/xarm_right_hand_col_0.stl plus 2 mm.
    root.find(f".//geom[@name='{side}_hand_body']").attrib.update(
        size=".0305 .0861 .010", pos=" ".join(map(str, (np.add(tool, [0, 0, 2.5])) * 0.001))
    )


def rot(a, axis="z"):
    return Rotation.from_euler(axis, a, degrees=True).as_matrix()


def pose(x, y, z, yaw, tilt=0, skew=0, *, pitch=PITCH):
    r = rot(yaw + skew) @ rot(-tilt, "x") @ rot(-skew)
    return PoseSE3(
        (np.array([x, y, z + DESK * 1000]) + r[:, 0] * OFFSET) * 0.001, r @ grip(pitch, 0)
    )


def joint(pt, *, pitch=PITCH):
    goal = pose(*pt, pitch=pitch)
    goal = PoseSE3(goal.position - (BASE + goal.rotation @ TOOL) * 0.001, goal.rotation)
    q = elbow_ik(goal, np.array([-140.0]))[0]
    fk = KIN.forward_kinematics("right", q)
    if not np.allclose(goal.position, fk.position, atol=1e-7) or not np.allclose(
        goal.rotation, fk.rotation, atol=1e-7
    ):
        raise ValueError("FK mismatch")
    return q - BIAS


def left_joint(pt):
    # Solve the elbow circle in the reflected frame and verify the physical side.
    x, y, z, yaw, angle, skew = pt
    r = rot(yaw + skew) @ rot(-angle, "x") @ rot(-skew)
    xyz = MIRROR @ (np.array([x, y, z + DESK * 1000]) + r[:, 0] * OFFSET)
    hand = MIRROR @ r @ grip(LEFT_PITCH, 0) @ MIRROR
    pos = (xyz - LEFT_BASE - hand @ LEFT_TOOL) * 0.001
    q = SIGNS * elbow_ik(PoseSE3(MIRROR @ pos, MIRROR @ hand @ MIRROR), [-140])[0]
    fk = KIN.forward_kinematics("left", q)
    if not np.allclose(pos, fk.position, atol=1e-7) or not np.allclose(
        hand, fk.rotation, atol=1e-7
    ):
        raise ValueError("Left FK mismatch")
    return q - LEFT_BIAS


def lip_arc(target, angle, correction_xy=(0.0, 0.0)):
    """In the reflected frame, roll about the pour axis and keep the low lip over target."""
    az = 40.0
    dx, dy, _ = rot(az) @ rot(-angle, "x") @ [0, 32, 88 - HEIGHT]
    # 220 mm at entry, 210 mm at peak. Worst base-edge sweep is hypot(41,32).
    weight = np.sin(np.pi / 2 * angle / ANGLE) ** 2
    # Optional measured lip correction is expressed in base XY, not mirrored XY.
    target = target + weight * np.multiply(correction_xy, [1.0, -1.0])
    z = 220 - 10 * weight
    return np.array([target[0] - dx, target[1] - dy, z, az, angle, 0.0])


@dataclass(frozen=True)
class BeadArc:
    """Left-hand pour in the reflected frame. Lengths in mm, angles in degrees."""

    angle: float = 110.0
    dwell: float = 0.8
    setback: float = 34.0
    skew: float = -34.0
    z_offset: float = 0.0
    xy: tuple[float, float] = (0.0, 0.0)

    def point(self, target, angle):
        u = angle / self.angle
        w = np.sin(np.pi * u / 2) ** 2
        # The cup's axis stays in the pour plane as the hand rotates around
        # that axis. This lifts the lower corner of the wide gripper housing.
        az = 40.0
        dx, dy, _ = rot(az) @ rot(-angle, "x") @ [0, 32, 88 - HEIGHT]
        shift = w * (-self.setback * rot(az)[:2, 1] + np.multiply(self.xy, [1, -1]))
        z = 220 - 60 * w - 12 * np.sin(np.pi * u) ** 2 + self.z_offset
        return np.array(
            [
                target[0] - dx + shift[0],
                target[1] - dy + shift[1],
                z,
                az - self.skew * w,
                angle,
                self.skew * w,
            ]
        )


@dataclass(frozen=True)
class ReturnArc:
    """Roll Yellow about the low lip, compensating for forward bead velocity."""

    angle: float = 114.0
    dwell: float = 1.0
    setback: float = 32.0
    z_offset: float = 0.0
    ramp: float = 3.2
    height: float = 46.0

    def point(self, target, angle):
        u = angle / self.angle
        w = np.sin(np.pi * u / 2) ** 2
        az = 52.0
        skew = -34.0 * w
        lip = rot(az) @ rot(-angle, "x") @ [0, 37, 90 - self.height]
        center = target - self.setback * w * rot(az)[:2, 1] - lip[:2]
        z = 220 - 61 * w - 12 * np.sin(np.pi * u) ** 2 + self.z_offset
        return np.r_[center, z, az - skew, angle, skew]


def check_path(samples):
    lo, hi = KIN.joint_limits("left")
    q = np.stack([s.q_left for s in samples])
    if (
        not np.isfinite(q).all()
        or np.min(np.minimum(q - lo, hi - q)) < np.radians(4)
        or np.max(abs(q[:, 6])) >= np.radians(48)
        or np.max(abs(np.diff(q, axis=0))) > 0.012
    ):
        raise ValueError("Unsafe left path")
    return checked(samples)


@dataclass
class Motion:
    samples: list
    ends: dict
    side: str = "right"

    def part(self, a, b):
        from dataclasses import replace

        return check_path(
            [
                replace(s, t_s=i / HZ)
                for i, s in enumerate(self.samples[self.ends.get(a, 0) : self.ends[b] + 1])
            ]
        )


def calibrated_fk(side, q):
    left = side == "left"
    bias, base, tool = (LEFT_BIAS, LEFT_BASE, LEFT_TOOL) if left else (BIAS, BASE, TOOL)
    wrist = KIN.forward_kinematics(side, q + bias)
    return PoseSE3(wrist.position + 0.001 * (base + wrist.rotation @ tool), wrist.rotation)


def corrected_arc(motion, episode, nominal_object):
    """Retarget only the unexecuted lift-to-return interval, in the physical base frame."""
    from dataclasses import replace

    side = motion.side
    left = side == "left"
    e = motion.ends
    lo, hi = e["test"], e["return"]
    _bias, base, tool = (LEFT_BIAS, LEFT_BASE, LEFT_TOOL) if left else (BIAS, BASE, TOOL)
    qname = "q_" + side
    q = np.stack([getattr(s, qname) for s in motion.samples])
    original = Grasp.measure(calibrated_fk(side, q[lo]), nominal_object)
    ids = np.unique(np.r_[np.arange(lo, hi, 5), hi, e["lift"], e["raise"]])

    def solve(target):
        pos = target.position - 0.001 * (base + target.rotation @ tool)
        goal = (
            PoseSE3(MIRROR @ pos, MIRROR @ target.rotation @ MIRROR)
            if left
            else PoseSE3(pos, target.rotation)
        )
        return elbow_ik(goal, [-140])[0] * (SIGNS if left else 1)

    corrections = []
    for i in ids:
        wrist = calibrated_fk(side, q[i])
        obj = compose(wrist, original.object_in_hand)
        target = episode.target(obj, q[i], "carry" if i <= e["wait"] else "return")
        if np.linalg.norm(target.position - wrist.position) > 0.022:
            raise ValueError("Cup correction out of bounds")
        # Preserve the nominal spline's elbow branch, including between knots.
        corrections.append(solve(target) - solve(wrist))
    t = np.arange(lo, hi + 1)
    u = np.minimum((t - lo) / (e["lift"] - lo), (hi - t) / (hi - e["raise"]))
    weight = progress(np.minimum(u, 1))[0]
    delta = CubicSpline(ids, corrections)(t) * weight[:, None]
    dq = CubicSpline(t / HZ, delta, bc_type="clamped")(t / HZ, 1)
    samples = motion.samples.copy()
    checker = SceneCollisionChecker(KIN)
    for j, i in enumerate(t[1:-1], 1):
        s = samples[i]
        v = getattr(s, "dq_" + side) + dq[j]
        s = replace(s, **{qname: q[i] + delta[j], "dq_" + side: v})
        if abs(v).max() > 1.3 or checker.check_state(s.q_left, s.q_right).collision:
            raise ValueError("Corrected cup speed or collision")
        samples[i] = s
    from .cup_transfer import check_joints

    check_joints(samples)
    return Motion(samples, e, side)


def plan(
    source,
    target,
    dest,
    clamp=0.36,
    lip=124,
    place=42,
    probe=True,
    *,
    side="right",
    correction_xy=(0.0, 0.0),
    bead_arc: BeadArc | None = None,
    return_arc: ReturnArc | None = None,
):
    if return_arc is not None and (side != "right" or np.any(correction_xy)):
        raise ValueError("Specify only the right return arc")
    if bead_arc is not None and (side != "left" or np.any(correction_xy)):
        raise ValueError("Specify only the left bead arc")
    if side not in ("left", "right"):
        raise ValueError("Unknown arm")
    if not np.isfinite(correction_xy).all() or np.linalg.norm(correction_xy) > 10:
        raise ValueError("Invalid lip correction")
    left = side == "left"
    ik = left_joint if left else joint
    height = HEIGHT
    backoff = 65
    travel = 225 if left else 203
    if return_arc:
        ik = partial(joint, pitch=18)
        height, backoff, travel = return_arc.height, 78, 220
    if left:
        source, target, dest = [np.multiply(p, [1, -1]) for p in (source, target, dest)]
        if max(source[1], dest[1]) >= 0:
            raise ValueError("Expected +Y spots")
    for p in [source, dest]:
        if p[0] < 250 or np.linalg.norm(np.subtract(p, target)) < 120:
            raise ValueError("Unsafe cup spacing")
    ends = {}
    ready = KIN.ready_rad[side]
    q = [ready]
    v = [np.zeros(7)]
    g = [1.0]

    def stroke(label, points, sec, opening=None):
        path = [q[-1], *points]
        curve = CubicSpline(np.linspace(0, 1, len(path)), path)
        x, dx = progress(np.linspace(0, 1, 201))
        speed = abs(curve(x, 1) * dx[:, None]).max()
        n = int(np.ceil(max(sec, speed / 1.15) * HZ))
        x, dx = progress(np.arange(1, n + 1) / n)
        q.extend(curve(x))
        v.extend(curve(x, 1) * dx[:, None] * HZ / n)
        g.extend(g[-1] + x * ((g[-1] if opening is None else opening) - g[-1]))
        ends[label] = len(q) - 1

    def move(label, a, b, sec):
        stroke(label, [ik(pt) for pt in np.linspace(a, b, 31)[1:]], sec)

    def desk(xy, z, back=0):
        yaw = 10.0 if left else (30.0 if return_arc else 15.0)
        # Near the centerline a steeper entry keeps left J6 inside its margin.
        if bead_arc and abs(xy[1]) < 85:
            yaw = 16.0
        return np.r_[xy - back * rot(yaw)[:2, 0], z, yaw, 0.0, 0.0]

    approach = desk(source, 155, backoff)
    entry = desk(source, height, backoff)
    down = desk(source, height)
    high = desk(source, travel)
    out = desk(dest, travel)
    low = desk(dest, place)
    end = desk(dest, place, backoff)
    clear = desk(dest, 155, backoff)
    above = np.r_[np.add(target, [23, -53]), 203.0, 34.0, 0.0, 0.0]
    near = above.copy()
    near[2] = 177.0
    final = np.r_[target, lip] - rot(40) @ rot(-ANGLE, "x") @ [0, 32, 88 - HEIGHT]

    def roll(u):
        c = near[:3] * (1 - u) + final * u
        c[2] += 11 * np.sin(np.pi * u)
        return joint([*c, 34 + 36 * u, ANGLE * u, -30 * u])

    profile = return_arc or bead_arc
    if left or profile:

        def point(angle):
            if profile:
                return profile.point(target, angle)
            return lip_arc(target, angle, correction_xy)

        near = point(0)
        above = near.copy()
        above[2] = 226
        arc = [ik(point(t)) for t in np.linspace(0, profile.angle if profile else ANGLE, 51)]
    else:
        arc = [roll(u) for u in np.linspace(0, 1, 51)]
    stroke("approach", [ik(approach)], 1.05, 1)
    move("entry", approach, entry, 0.73)
    move("down", entry, down, 0.62)
    stroke("close", [q[-1]], 0.5, clamp)
    if probe:
        start = desk(source, height + (25 if return_arc else 28))
        move("test", down, start, 0.65 if return_arc else 0.45)
        move("lift", start, high, 1.05)
    else:
        move("lift", down, high, 1.22)
    move("carry", high, above, 0.97)
    move("lower", above, near, 0.34)
    stroke("pour", arc[1:], return_arc.ramp if return_arc else 1.9)
    stroke("wait", [q[-1]], profile.dwell if profile else 0.52)
    stroke("untilt", arc[-2::-1], 1.9)
    move("raise", near, above, 0.34)
    move("return", above, out, 0.97)
    move("place", out, low, 1.45)
    stroke("release", [q[-1]], 0.55, 1)
    move("back", low, end, 0.65)
    move("clear", end, clear, 0.75)
    stroke("ready", [ready], 1.05, 1.0)
    q, v = blend(
        q, v, ends, ["entry", "lift", "carry", "lower", "untilt", "raise", "return", "back"]
    )
    if (
        np.any(~np.isfinite(q))
        or np.max(abs(q[:, 6])) >= np.radians(50)
        or np.min(np.minimum(q - KIN.joint_limits(side)[0], KIN.joint_limits(side)[1] - q))
        < np.radians(4)
    ):
        raise ValueError("Insufficient joint margin")
    samples = [
        TrajectorySample(i / HZ, a, b, READY, np.zeros(7), c, 0.5)
        if left
        else TrajectorySample(i / HZ, KIN.ready_rad["left"], np.zeros(7), a, b, 0.5, c)
        for i, (a, b, c) in enumerate(zip(q, v, g, strict=True))
    ]
    check_path(samples)
    return Motion(samples, ends, side)


def verify(motion, source, target, dest, *, bead_arc=None, beads=False, trace=None):
    e = motion.ends
    side = motion.side
    left = side == "left"
    bias = LEFT_BIAS if left else BIAS
    droop = 0.0 if bead_arc else DROOP
    gaps = []
    rigid = []
    t = tabletop(
        {
            name: Pose(*np.multiply(xy, 0.001))
            for name, xy in [("source", source), ("target", target)]
        },
        beads=beads,
        bead_count=24,
        refined=True,
        visual=lambda root: calibrated(root, side),
    )
    m, d = t.model, t.data
    if left:
        t.set_bimanual_state(KIN.ready_rad["left"] + bias, READY, 1.0, 0.5)
    else:
        t.set_bimanual_state(KIN.ready_rad["left"], READY + BIAS, 0.5, 1.0)
    cup, base = d.body("source"), d.body("target")
    fingers = pads(m, side)
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    allowed = {
        frozenset(pair)
        for pair in [
            ("source", "desk_top"),
            ("target", "desk_top"),
            *(("source", names[f]) for f in fingers),
        ]
    }
    checker = SceneCollisionChecker(KIN)
    error = {}
    shift = 0.0
    j7 = []
    min_gap = 1e6
    min_z = 1e6
    min_carry = 1e6
    jaws = [
        (d.body(f"xarm_{side}_" + name + "_finger"), finray_mesh(STL, sign)[0] * 1000)
        for name, sign in [("right", -1), ("left", 1)]
    ]
    if beads:
        indices = [m.body(f"bead{k}").id for k in range(24)]
        particle_geoms = {int(m.body(b).geomadr[0]) for b in indices}
        history = []
    contact_count = 0
    for i, s in enumerate(motion.samples):
        if left or i % 3 == 0:
            report = checker.check_state(s.q_left, s.q_right)
            if report.collision:
                error.setdefault("collision", (i, report.detail))
        q, dq, g = (
            (s.q_left, s.dq_left, s.gripper_left)
            if left
            else (s.q_right, s.dq_right, s.gripper_right)
        )
        t.command_side(side, q + bias, g, dq_rad_s=dq)
        travel = e["lift"] <= i <= e["return"]
        if left and travel:
            fk = KIN.forward_kinematics(side, q + bias)
            r = fk.rotation @ grip(LEFT_PITCH, 0).T
            bottom = (
                fk.position * 1000 + LEFT_BASE + fk.rotation @ LEFT_TOOL - r @ [OFFSET, 0, HEIGHT]
            )
            rigid.append(
                bottom[2] - 338 - droop + min(0, 88 * r[2, 2]) - 32 * np.linalg.norm(r[2, :2])
            )
        for _ in range((i + 1) * 1000 // HZ - i * 1000 // HZ):
            mj.mj_step(m, d)
            j7.append(d.qpos[t._qpos_idx[side][6]] - bias[6])
            if travel:
                u = cup.xmat.reshape(3, 3)[:, 2]
                gaps.append(
                    (cup.xpos[2] - base.xpos[2]) * 1000
                    - 90
                    - droop
                    + min(0, 88 * u[2])
                    - 32 * np.linalg.norm(u[:2])
                )
            shift = max(shift, np.linalg.norm(base.xpos[:2] * 1000 - target))
            contact = set()
            for a, b in d.contact.geom:
                if beads and (a in particle_geoms or b in particle_geoms):
                    continue
                pair = frozenset((names[a], names[b]))
                if "target" in pair and "desk_top" not in pair:
                    contact_count += 1
                if pair not in allowed:
                    error.setdefault(str(sorted(pair)), i)
                if "source" in pair:
                    contact.update(fingers[g] for g in [a, b] if g in fingers)
                    if "desk_top" in pair and e["lift"] <= i <= e["return"]:
                        error.setdefault("drop", i)
            if e["close"] < i < e["place"] and len(contact) != 2:
                error.setdefault("grasp", i)
        if beads:
            history.append(
                np.concatenate(
                    ([d.time], cup.xpos, cup.xquat, base.xpos, base.xquat, d.xpos[indices].ravel())
                )
            )
        for body, verts in jaws:
            pts = verts @ body.xmat.reshape(3, 3).T + (body.xpos - base.xpos) * 1000
            min_z = min(min_z, pts[:, 2].min())
            if e["lift"] <= i <= e["return"]:
                min_gap = min(min_gap, pts[:, 2].min() - 90)
        z = cup.xpos[2] * 1000 - 248
        if e["lift"] <= i <= e["carry"] or e["raise"] <= i <= e["return"]:
            min_carry = min(min_carry, z - 90)
        if i == e["wait"]:
            axis = cup.xmat.reshape(3, 3)[:, 2]
            slope = axis * axis[2] - [0, 0, 1]
            lip = (cup.xpos - base.xpos) * 1000 + axis * 88 + 32 * slope / np.linalg.norm(slope)
            tilt = np.degrees(np.arccos(axis[2]))
    j = np.degrees([(s.q_left if left else s.q_right)[6] for s in motion.samples])
    stats = {
        "seconds": len(j) / HZ,
        "j7_cmd": [j.min(), j.max()],
        "j7_sim": np.degrees([min(j7), max(j7)]).tolist(),
        "drooped_min_sim": min(gaps),
        "drooped_min_fk": min(rigid) if left else None,
        "shift": shift,
        "tilt": tilt,
        "lip": lip.tolist(),
        "jaw_rim_z": min_gap,
        "jaw_desk": min_z,
        "carry": min_carry,
        "place": (cup.xpos[:2] * 1000 - dest).tolist(),
        "upright": np.degrees(np.arccos(np.clip(cup.xmat[8], -1, 1))),
        "errors": error,
    }
    stats["rim_contacts"] = contact_count
    if beads:
        h = np.array(history)
        if trace is not None:
            np.save(trace, h)

        def inside(obj, radius, height):
            p = (d.xpos[indices] - obj.xpos) @ obj.xmat.reshape(3, 3) * 1000
            return (np.linalg.norm(p[:, :2], axis=1) < radius) & (p[:, 2] > 0) & (p[:, 2] < height)

        caught = inside(base, 34, 90)
        retained = inside(cup, 29.2, 88)
        rel = (h[:, 15:].reshape(len(h), 24, 3) - h[:, None, 8:11]) * 1000
        a, b = np.where((rel[:-1, :, 2] >= 90) & (rel[1:, :, 2] < 90))
        _, first = np.unique(b, return_index=True)
        a, b = a[first], b[first]
        r = rel[a, b]
        dr = rel[a + 1, b] - r
        hits = (r + dr * ((90 - r[:, 2]) / dr[:, 2])[:, None])[:, :2]
        stats.update(
            caught=int(caught.sum()),
            stuck=int(retained.sum()),
            spilled=int((~(caught | retained)).sum()),
            mean_xy=hits.mean(0).tolist() if len(hits) else None,
            crossings=len(hits),
            max_radius=float(np.linalg.norm(hits, axis=1).max()) if len(hits) else None,
        )
    if bead_arc:
        stats["peak_gap"] = float(lip[2] - 90)
        reject = (
            not left
            or min(gaps) < 7
            or min(rigid) < 7
            or min_gap < 5
            or not 108 <= tilt <= 115
            or np.linalg.norm(lip[:2]) > 43
            or not 7 <= stats["peak_gap"] <= 40
            or max(abs(j)) >= 48
            or contact_count
            or (
                beads
                and (
                    stats["caught"] != 24 or stats["crossings"] != 24 or stats["max_radius"] >= 28.5
                )
            )
        )
        print(stats, flush=True)
        if (
            reject
            or error
            or max(abs(np.degrees(j7))) >= 48
            or shift >= 2
            or min_z < 15
            or min_carry < 45
            or np.linalg.norm(stats["place"]) > 8
            or stats["upright"] > 3
        ):
            raise ValueError("Bead pour replay rejected")
        return stats
    print(stats, flush=True)
    if (
        error
        or (
            left
            and (
                min(gaps) < 30
                or min(rigid) < 30
                or min_gap < droop + 15
                or not 95 <= tilt <= 100
                or np.linalg.norm(lip[:2]) > 10
            )
        )
        or max(abs(np.degrees(j7))) >= (48 if left else 50)
        or shift >= 3
        or not 90 <= tilt <= 110
        or np.linalg.norm(lip[:2]) > 15
        or lip[2] < 110
        or min_gap < 20
        or min_z < 15
        or min_carry < 45
        or np.linalg.norm(stats["place"]) > 8
        or stats["upright"] > 3
    ):
        raise ValueError("Dry pour replay rejected")
    return stats


def survey(src, target):
    """Check open-hand calibration poses without touching either cup."""
    entry = np.r_[src * [1, -1] - 80 * rot(10)[:2, 0], 65.0, 10.0, 0.0, 0.0]
    high = entry.copy()
    high[2] = 160.0
    lift = np.r_[src * [1, -1], 225.0, 10.0, 0.0, 0.0]
    arc = [left_joint(lip_arc(target * [1, -1], t)) for t in np.linspace(0, ANGLE, 51)]
    q = KIN.ready_rad["left"]
    paths = []
    for name, via in [
        ("high", [left_joint(high)]),
        ("entry", [left_joint(entry)]),
        ("up", [left_joint(high)]),
        ("lift", [left_joint(lift)]),
        ("near", [arc[0]]),
        ("tilt", arc[1:]),
        ("reverse", arc[-2::-1]),
        ("away", [left_joint(lift)]),
        ("back", [left_joint(high)]),
        ("ready", [KIN.ready_rad["left"]]),
    ]:
        curve = CubicSpline(np.linspace(0, 1, len(via) + 1), [q, *via])
        u, du = progress(np.linspace(0, 1, 201))
        n = int(np.ceil(max(0.9, np.max(abs(curve(u, 1) * du[:, None])) / 0.95) * HZ))
        u, du = progress(np.arange(n + 1) / n)
        path = check_path(
            [
                TrajectorySample(i / HZ, a, b, READY, np.zeros(7), 1.0, 0.5)
                for i, (a, b) in enumerate(
                    zip(curve(u), curve(u, 1) * du[:, None] * HZ / n, strict=True)
                )
            ]
        )
        paths.append((name, path))
        q = via[-1]
    t = tabletop(
        {"source": Pose(*(src * 0.001)), "target": Pose(*(target * 0.001))},
        refined=True,
        visual=lambda r: calibrated(r, "left"),
    )
    t.set_bimanual_state(KIN.ready_rad["left"] + LEFT_BIAS, READY, 1.0, 0.5)
    m, d = t.model, t.data
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    checker = SceneCollisionChecker(KIN)
    for name, path in paths:
        for i, s in enumerate(path.samples):
            report = checker.check_state(s.q_left, s.q_right)
            if report.collision:
                raise ValueError((name, i, report.detail))
            t.command_side("left", s.q_left + LEFT_BIAS, 1.0, dq_rad_s=s.dq_left)
            for _ in range((i + 1) * 1000 // HZ - i * 1000 // HZ):
                mj.mj_step(m, d)
                for a, b in d.contact.geom:
                    if {names[a], names[b]} not in ({"desk_top", "target"}, {"desk_top", "source"}):
                        raise ValueError((name, i, names[a], names[b]))
                if abs(d.qpos[t._qpos_idx["left"][6]] - LEFT_BIAS[6]) >= np.radians(48):
                    raise ValueError("Survey J7")
    print("Empty hand survey verified", flush=True)
    return paths
