"""Task 1 steep grasp with a continuous elbow branch and front-to-back release."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from . import depth_scene as d
from . import real2sim_runner as run
from .openarm_model import OpenArmKinematics, PoseSE3
from .planner import PlannedTrajectory

KIN = OpenArmKinematics()
LOW, HIGH = KIN.joint_limits("right")
LOW, HIGH = LOW.copy(), HIGH.copy()
LOW[6], HIGH[6] = np.deg2rad([-55, 55])
HOLES = {"red": 1, "yellow": 2}
SPOTS = ((0.260, -0.118), (0.277, -0.125), (0.252, -0.112), (0.272, -0.116), (0.255, -0.128))


def orientation(azimuth):
    return Rotation.from_euler("ZYX", [azimuth, -35, 180], degrees=True).as_matrix()


def elbow_ik(pose, swivels):
    """URDF elbow circle. Paired link offsets cancel along their joint axes."""
    wrist = pose.position - 0.1801 * pose.rotation[:, 2] - [0, -0.1535, 0.698]
    length = np.linalg.norm(wrist)
    if not 0.004 < length < 0.436:
        raise ValueError("Unreachable wrist centre")
    n = wrist / length
    u = np.cross([0, 0, 1], n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    p = np.radians(swivels)[:, None]
    c = (length**2 + 0.220**2 - 0.216**2) / (0.440 * length)
    upper = c * n + np.sqrt(1 - c * c) * (np.cos(p) * u + np.sin(p) * v)
    fore = (wrist - 0.220 * upper) / 0.216
    y = np.cross(upper, fore)
    y /= np.linalg.norm(y, axis=1)[:, None]
    x = np.cross(y, upper)
    j1 = np.arctan2(upper[:, 0], -upper[:, 2])
    j2 = np.arcsin(-upper[:, 1])
    x2 = np.column_stack([np.cos(j1), np.zeros_like(j1), np.sin(j1)])
    j3 = np.arctan2(-np.sum(x2 * y, 1), np.sum(x2 * x, 1))
    j4 = np.full(len(p), np.arccos((length**2 - 0.220**2 - 0.216**2) / (2 * 0.220 * 0.216)))
    w = np.stack([np.cross(y, fore), y, fore], axis=1) @ pose.rotation
    j5 = np.arctan2(-w[:, 0, 1], w[:, 1, 1])
    j6 = np.arcsin(w[:, 2, 1])
    j7 = np.arctan2(-w[:, 2, 0], w[:, 2, 2])
    return np.column_stack([j1, j2, j3, j4, j5, j6, j7])


def swivel(pose):
    grid = np.arange(-240, -40, 0.25)
    q = elbow_ik(pose, grid)
    m = np.minimum(q - LOW, HIGH - q).min(1)
    if not np.isfinite(m).all() or m.max() < 0:
        raise ValueError(f"No safe elbow at {pose.position}, margin {np.degrees(m.max()):.2f}")
    return grid[m.argmax()]


def swivel_of(pose, q):
    # Both representations lie on the same circle. Resolve the actual held branch.
    from scipy.optimize import minimize_scalar

    def residual(angle):
        return np.linalg.norm(elbow_ik(pose, [angle])[0] - q)

    grid = np.arange(-240, -40, 1.0)
    guess = grid[np.linalg.norm(elbow_ik(pose, grid) - q, axis=1).argmin()]
    sol = minimize_scalar(residual, bounds=(guess - 1, guess + 1), method="bounded")
    if sol.fun > 1e-5:
        raise ValueError("Held joints outside steep branch")
    return sol.x


def checked(samples):
    q = np.stack([s.q_right for s in samples])
    if not np.all((q >= LOW) & (q <= HIGH)):
        raise ValueError("Steep motion exceeds joint or cable limit")
    if np.max(abs(np.diff(q, axis=0))) > 0.012:
        raise ValueError("Steep trajectory discontinuity")
    return PlannedTrajectory(True, "OK", "steep", samples, duration_s=samples[-1].t_s)


def knots(origin, dest, start, end):
    delta = Rotation.from_matrix(dest.rotation @ origin.rotation.T).as_rotvec()
    out = []
    for u in np.linspace(0, 1, 25):
        pose = PoseSE3(
            origin.position + (dest.position - origin.position) * u,
            Rotation.from_rotvec(u * delta).as_matrix() @ origin.rotation,
        )
        q = elbow_ik(pose, [start + (end - start) * u])[0]
        out.append(q)
    if np.max(abs(np.diff(out, axis=0))) > 0.25:
        raise ValueError("Jump between elbow solutions")
    return out


def stroke(start, target, opening, speed, phase):
    """Both client and skill server generate the same path from held joint targets."""
    if not 0 < speed <= 1 or not 0 <= opening <= 1:
        raise ValueError("Invalid steep stroke")
    origin = KIN.forward_kinematics("right", start.q_right)
    delta = target.position - origin.position
    phi = swivel_of(origin, start.q_right)
    if phase == "entry":
        if not (np.linalg.norm(delta[:2]) < 1e-6 and -0.017 <= delta[2] < -0.009):
            raise ValueError("Invalid chamfer entry")
        minimum = 1.8
    elif phase == "seat":
        if not (np.linalg.norm(delta[:2]) < 1e-6 and -0.048 < delta[2] < -0.036):
            raise ValueError("Invalid bore stroke")
        minimum = 1.65
    elif phase == "adjust":
        minimum = max(0.44, 1.875 * np.linalg.norm(delta) / 0.043)
    elif phase == "clamp":
        minimum = 1.05
    elif phase == "lift":
        minimum = 1.18
    elif phase == "carry":
        minimum = 1.6
    elif phase == "release":
        minimum = 0.65
    elif phase == "retract":
        minimum = 1.35
    else:
        raise ValueError("Unknown phase")
    end = phi if phase in ("release", "clamp") else swivel(target)
    # A small trim should not cause a large unnecessary elbow motion.
    if phase == "adjust" and np.linalg.norm(delta) < 0.012:
        q = elbow_ik(target, [phi])[0]
        if np.all(np.minimum(q - LOW, HIGH - q) > np.deg2rad(2)):
            end = phi
    path = knots(origin, target, phi, end)
    path[0] = start.q_right
    samples = []
    run._stroke(
        samples,
        path,
        start.q_left,
        start.gripper_left,
        start.gripper_right,
        opening,
        speed,
        minimum,
    )
    return checked(samples)


def finish_path(start, pose, remaining, extract=False):
    """Remaining distance comes from the observed tube base, never the nominal grasp."""
    if extract:
        if not 0.002 < remaining < 0.055:
            raise ValueError("Desk height inconsistent with grasp")
        steps = [("adjust", remaining, 0.45)]
    else:
        if not 0.055 <= remaining <= 0.059:
            raise ValueError("Not at low hover")
        steps = [("entry", remaining - 0.042, 0.35), ("seat", 0.042, 0.45)]
    g = start.gripper_right
    steps.extend([("release", 0.0, 0.5), ("retract", -0.119 if not extract else -0.120, 0.65)])
    for phase, dz, speed in steps:
        if phase == "release":
            g = 0.90
        pose = PoseSE3(pose.position - [0, 0, dz], pose.rotation)
        motion = stroke(start, pose, g, speed, phase)
        yield phase, pose, speed, motion
        start = motion.samples[-1]


def pickup_path(start, pick, above, hover, clamp, *, at_depth=False):
    """Split at physical checkpoints. No lateral travel until lift is confirmed."""
    phases = [
        ("adjust", pick, 0.90, 0.48),
        ("clamp", pick, clamp, 0.5),
        ("lift", PoseSE3(pick.position + np.array([0, 0, 0.025]), pick.rotation), clamp, 0.40),
        ("lift", PoseSE3(pick.position + np.array([0, 0, 0.125]), pick.rotation), clamp, 0.48),
        ("carry", above, clamp, 0.72),
        ("adjust", hover, clamp, 0.50),
    ]
    for phase, pose, g, speed in phases[int(at_depth) :]:
        motion = stroke(start, pose, g, speed, phase)
        yield phase, pose, speed, motion
        start = motion.samples[-1]


def plan(source, target, azimuth_deg, grasp_z_m, clamp_frac, extract):
    if not (
        10 <= azimuth_deg <= 90
        and 0.085 <= grasp_z_m <= (0.115 if extract else 0.114)
        and clamp_frac in (0.03, 0.05)
    ):
        raise ValueError("Bad steep profile")
    offset = np.array([0.0, 0.0, grasp_z_m])
    pick, place = source.xyz + offset, target.xyz + offset
    lift = pick + np.array([0, 0, 0.125])
    above = np.array([*place[:2], lift[2]])
    hover = place + np.array([0, 0, 0.030 if extract else 0.082])
    a, b = (90, azimuth_deg) if extract else (azimuth_deg, 90)
    poses = [
        PoseSE3(p, orientation(az))
        for p, az in zip([pick, lift, above, hover], [a, a, b, b], strict=True)
    ]
    phis = list(map(swivel, poses))

    ready = KIN.ready_rad["right"]
    samples = []
    ends = {}
    g = KIN.ready_gripper_open_frac

    def leg(name, path, opening, speed, minimum=0, wait=0):
        nonlocal g
        run._stroke(
            samples,
            path,
            KIN.ready_rad["left"],
            KIN.ready_gripper_open_frac,
            g,
            opening,
            speed,
            minimum,
        )
        g = opening
        for _ in range(wait):
            samples.append(replace(samples[-1], t_s=len(samples) / 150))
        ends[name] = len(samples) - 1

    up = knots(poses[0], poses[1], phis[0], phis[1])
    leg("approach", [ready, up[-1]], 0.90, 0.85)
    pre = PoseSE3(pick + np.array([0, 0, 0.012]), poses[0].rotation)
    leg("pregrasp", knots(poses[1], pre, phis[1], swivel(pre)), 0.9, 0.5, wait=30)

    def append(segment):
        for s in segment.samples[1:]:
            samples.append(replace(s, t_s=len(samples) / 150))

    parts = pickup_path(samples[-1], poses[0], poses[2], poses[3], clamp_frac)
    for name, (_, _, _, part) in zip(
        ("grasp", "clamp", "check_lift", "lift", "transfer", "hover"), parts, strict=True
    ):
        append(part)
        for _ in range(30 if name in ("grasp", "clamp", "check_lift", "hover") else 0):
            samples.append(replace(samples[-1], t_s=len(samples) / 150))
        ends[name] = len(samples) - 1
    g = clamp_frac
    if not extract:
        low = PoseSE3(place + np.array([0, 0, 0.057]), poses[-1].rotation)
        append(stroke(samples[-1], low, g, 0.45, "adjust"))
        poses[-1] = low
    for phase, _pose, _, segment in finish_path(
        samples[-1], poses[-1], 0.030 if extract else 0.057, extract
    ):
        append(segment)
        ends[phase] = len(samples) - 1
    g = 0.90
    leg("ready", [samples[-1].q_right, ready], KIN.ready_gripper_open_frac, 0.85)
    return checked(samples), ends


def verify(
    scene, index, hole, extract, azimuth_deg, grasp_z_m, clamp_frac, drop_xy=None, *, centered=False
):
    tube = scene.tubes[index]
    if (
        HOLES.get(tube.color) != hole
        or len(scene.tubes) != 3
        or {(t.color, t.hole) for t in scene.tubes if t != tube}
        != {pair for pair in [("red", 1), ("yellow", 2), ("white", 3)] if pair[1] != hole}
    ):
        raise ValueError("Unexpected tube or neighbours")
    if extract:
        from .precision_hover import desk_safe

        # Bound both the TCP and the expected loaded landing, then run the
        # same full dynamic contact check as for the calibrated examples.
        if (
            tube.hole != hole
            or not all(scene.occupancy)
            or np.shape(drop_xy) != (2,)
            or not np.isfinite(drop_xy).all()
            or not desk_safe(np.asarray(drop_xy) * 1000 - [0, 35], scene.rack, landing=True)
        ):
            raise ValueError("Unexpected extraction")
        target = d.Pose(*drop_xy)
    else:
        if tube.hole is not None or scene.occupancy != tuple(i != hole for i in (1, 2, 3)):
            raise ValueError("Expected empty target")
        target = d.Pose(*scene.holes[hole - 1, :2], d.DESK + 0.006)
    motion = plan(tube.pose, target, azimuth_deg, grasp_z_m, clamp_frac, extract)

    def contacts(twin, *args):
        for pair in twin.data.contact.geom:
            names = [twin.model.body(twin.model.geom_bodyid[j]).name for j in pair]
            if any(n.startswith(("xarm_right", "right_f")) for n in names) and (
                f"tube{index}" not in names or not any(n.startswith("right_f") for n in names)
            ):
                raise ValueError(f"Unplanned contact {names}")

    result = run.verify(scene, index, target, motion=motion, refined=True, observe=contacts)
    if centered:
        result.hover_end = motion[1]["pregrasp"]
    return result
