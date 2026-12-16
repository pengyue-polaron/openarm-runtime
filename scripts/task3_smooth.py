"""Time-parameterized Task 3 strokes shared by live control and contact replay."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import convolve1d
from task3_feedback import aligned, chart
from task3_grasp import ranked_offsets
from task3_motion import YAW, Plan, Route, check_clearance, dp, h, require, trajectory
from task3_preflight import Pose

from openarm_runtime.control.residual import Episode

SPOTS = ((315, -126), (297, -115), (308, -102))


def desk(spot, yaw=-6):
    x, y = spot
    return Pose(x * 0.001, y * 0.001, yaw=np.radians(yaw))


def blend(paths, times, radius=22):
    """Resample the IK curves at cruise through interior knots, round corners
    with a compact symmetric kernel and return position and velocity at 150 Hz.
    Preserve the endpoint ramps, with no wait samples at the interior joins.
    """
    rows = []
    for i, (path, sec) in enumerate(zip(paths, times, strict=True)):
        ss = path.samples
        q = np.array([s.q_right for s in ss])
        require(
            all(abs(s.gripper_right - ss[0].gripper_right) < 1.0e-6 for s in ss), "jaw in blend"
        )
        if i:
            require(np.max(abs(q[0] - rows[-1][-1])) < 1.0e-7, "join mismatch")
        x = h.progress(np.linspace(0, 1, len(ss)))[0]
        curve = CubicSpline(x, q)
        # Ramp only at the outer ends. Cruise through internal knots.
        ramp_in = 0.24 if not i else 0.0
        r = 0.24 if i == len(paths) - 1 else 0.0
        n = int(
            np.ceil(
                150
                * max(
                    sec,
                    np.max(abs(curve(np.linspace(0, 1, 100), 1)))
                    / (0.99 * (1 - (ramp_in + r) / 2)),
                )
            )
        )
        u = np.arange(n + 1) / n

        def ramp(t, a):
            if not a:
                return t
            z = np.minimum(t / a, 1.0)
            return a * (z**3 - 0.5 * z**4) + np.maximum(0, t - a)

        w = (ramp(u, ramp_in) + 1.0 - r / 2 - ramp(1 - u, r) - u) / (1 - (ramp_in + r) / 2)
        # ramp(u,ramp_in) + (1-r/2-ramp(1-u,r)) - u
        rows.append(curve(w)[int(i > 0) :])
    raw = np.vstack(rows)
    kernel = np.hanning(2 * radius + 1) ** 2
    q = convolve1d(raw, kernel / kernel.sum(), axis=0, mode="nearest")
    for a, b in ((q, raw), (q[::-1], raw[::-1])):
        z = np.linspace(0, 1, radius + 1)[:, None]
        a[: radius + 1] = b[: radius + 1] + (a[: radius + 1] - b[: radius + 1]) * z**3 * (
            10 - 15 * z + 6 * z * z
        )
    t = np.arange(len(q)) / 150
    spline = CubicSpline(t, q, bc_type="clamped")
    return trajectory(q + dp.BIAS, spline(t, 1), np.full(len(q), ss[0].gripper_right))


def join(paths, names, times, **kw):
    return blend([paths[k] for k in names.split()], times, **kw)


def jaw(path, sec):
    a, b = path.samples[0], path.samples[-1]
    g = a.gripper_right + h.progress(np.linspace(0, 1, round(sec * 150) + 1))[0] * (
        b.gripper_right - a.gripper_right
    )
    return trajectory(np.tile(b.q_right + dp.BIAS, (len(g), 1)), np.zeros((len(g), 7)), g)


def pickup(scene, *, split=False, delta_grasp_yaw=YAW):
    """Pass None to search offsets offline. Contact replay precedes live use."""
    if delta_grasp_yaw is None:
        for _, delta in ranked_offsets(scene):
            try:
                route, paths = pickup(scene, split=split, delta_grasp_yaw=delta)
                tree = route.tree()
                gap = preview(route, h.aperture(tree, -0.042), tree)[-1]
                if min(gap, clearance(paths)) >= 30:
                    return route, paths
            except (ValueError, RuntimeError):
                continue
        raise ValueError("No common level grasp for desk, hover and peg insertion")
    h.validate(scene["teal"], scene["tree"])
    route = Route(Plan(), scene, 0.36, delta_grasp_yaw=delta_grasp_yaw)
    if scene["teal"].x < 0.3 and scene["teal"].y < -0.12:
        route.entry_yaw = delta_grasp_yaw - 15
    if np.degrees(scene["teal"].yaw) < -11:
        # Keep the standoff away from the torso on clockwise landings.
        route.entry_yaw = delta_grasp_yaw - 1
    paths = route.pickup()
    # The unobserved route is nominal. Corrections are installed only after
    # an independent proof observation and a swept-path check.
    paths["rise"] = paths.pop("proof lift")
    route.parts = paths
    result = {
        "approach": join(paths, "approach standoff slide", [1.0, 1.22, 1.05]),
        "close": jaw(paths["close"], 0.72),
        "carry": join(paths, "rise lift carry", [0.40, 0.95, 1.12]),
    }
    if split:
        result["proof"] = paths["rise"]
        result["carry"] = join(paths, "lift carry", [0.95, 1.12])
    return route, result


def corrected_carry(route, session, observed, actual_q, evidence):
    proof = route.parts["rise"].samples[-1].q_right + dp.BIAS
    ep = Episode(session.arm("right", "mug"), 1.0)
    commanded = dp.calibrated_fk("right", proof - dp.BIAS)
    wrist = dp.calibrated_fk("right", np.asarray(actual_q))
    require(ep.observe(proof, commanded, wrist, observed, "proof", evidence), "untrusted proof")
    goal = h.aperture(route.tree(), -0.042)
    dest = ep.target(goal, route.q, "approach")
    raw = h.shift(dest, -0.001 * (dp.BASE + dest.rotation @ dp.TOOL))
    require(np.linalg.norm(raw.position - route.pose.position) < 0.035, "excessive correction")
    # Rewind the planner only to the final lift knot. Route.move removes
    # the calibrated base/tool offsets exactly once for a carry command.
    lift = route.parts["lift"].samples[-1]
    route.p.q = route.q = lift.q_right + dp.BIAS
    route.pose = dp.KIN.forward_kinematics("right", route.q)
    route.phi = h.ik.swivel_of(route.pose, route.q)
    route.p.paths.pop()
    route.move("carry", dest, 1.3)
    route.parts["carry"] = route.p.paths[-1][1]
    result = join(route.parts, "lift carry", [0.95, 1.12])
    clearance({"carry": result})
    return result


def finish(paths):
    return {
        "insert": join(paths, "thread level advance lower", [2.03, 0.86, 0.50, 0.80], radius=16),
        "release": jaw(paths["release"], 0.32),
        "ready": join(paths, "retract exit ready", [0.88, 0.71, 1.65]),
    }


def validate(paths):
    for path in paths.values():
        check_clearance(np.array([s.q_right for s in path.samples]) + dp.BIAS)


def reset(scene, mug, yaw=45, pitch=45, z=64, depth=-3, elbow=6):
    class Reset(h.HangAgent):
        def swivel(self, label, dest):
            return super().swivel(label, dest) - (
                elbow if label in ("pregrasp", "regrasp", "unseat", "withdraw") else 0
            )

    r = Reset(Plan(), 41)
    r.ready_q = r.q = r.p.q
    r.g = 1.0
    src = scene["teal"]
    tree = scene["tree"]
    axis = tree.rotation @ h.AXIS

    def target(m):
        offset = dp.rot(yaw) @ [depth, 0, z] * 0.001
        a = m.rotation @ dp.rot(yaw) @ dp.grip(pitch, 0)
        return h.PoseSE3(h.apply(m, offset) - 0.001 * (dp.BASE + a @ dp.TOOL), a)

    t = target(mug)
    dest = target(h.PoseSE3(src.xyz, src.rotation))
    r.move("pregrasp", h.shift(t, -0.096 * t.rotation[:, 2]), 1.65)
    r.move("regrasp", t, 1.72)
    r.move("clamp", opening=0.36, sec=0.78)
    r.loaded = True
    r.move("unseat", h.shift(t, [-0.012, -0.006, 0.020]), 0.78)
    r.move("withdraw", h.shift(r.pose, -0.094 * axis), 2.65)
    r.move("transport", h.shift(dest, h.Z * 0.065), 2.05)
    r.move("place", dest, 1.05)
    r.move("open", opening=1.0, sec=0.53)
    r.loaded = False
    r.move("clear", h.shift(dest, -0.085 * dest.rotation[:, 2]), 1.1)
    r.move("ready", ready=True, sec=1.5)
    return dict(r.p.paths)


def reset_strokes(scene, mug):
    errors = []
    approaches = [(45, 6), (50, 10), (56, 4), (60, 2), (50, 16), (43, 10), (40, 16)]
    # On the upper resting pose the shallow approach can touch the mug
    # before closing. Use the outward approach verified in contact replay.
    if mug.position[2] - scene["tree"].z > 0.055:
        approaches.insert(0, approaches.pop(2))
    for pitch in (46, 43, 40, 49):
        for yaw, elbow in approaches:
            rot = mug.rotation @ dp.rot(yaw) @ dp.grip(pitch, 0)
            if not 0.03 < -rot[2, 2] < 0.215:
                continue
            try:
                p = _strokes(scene, mug, pitch=pitch, yaw=yaw, elbow=elbow)
                gap = clearance(p)
                if gap >= 28:
                    print("reset solution", yaw, pitch, elbow, gap, flush=True)
                    return p
            except (RuntimeError, ValueError) as e:
                errors.append(str(e))
    raise ValueError("no clear reset " + str(errors))


def _strokes(scene, mug, **kwargs):
    paths = reset(scene, mug, **kwargs)
    # End the unseat ramp before axial withdrawal. Blending the corner
    # moves laterally while the handle still surrounds the peg.
    samples = paths["unseat"].samples + paths["withdraw"].samples[1:]
    remove = trajectory(
        np.stack([s.q_right for s in samples]) + dp.BIAS,
        np.stack([s.dq_right for s in samples]),
        np.array([s.gripper_right for s in samples]),
    )
    return {
        "approach": join(paths, "pregrasp regrasp", [1.7, 1.8]),
        "close": paths["clamp"],
        "remove": remove,
        "setdown": join(paths, "transport place", [2.3, 1.28]),
        "release": paths["open"],
        "ready": join(paths, "clear ready", [1.4, 1.64]),
    }


def clearance(paths):
    """Broad phase on every sample with exact FK. Fall back to the scalar
    checker wherever capsule AABBs cannot certify separation.
    """
    from scipy.spatial.transform import Rotation
    from task3_motion import LEFT

    from openarm_runtime.control.collision import _ARM_CAPSULES

    q = np.stack([s.q_right for path in paths.values() for s in path.samples])
    checker = dp.SceneCollisionChecker(dp.KIN)
    st = checker.station
    left = checker._extract_capsules("left", dp.KIN.forward_kinematics_all("left", LEFT))
    initial = checker.check_state(LEFT, q[0])
    require(not initial.collision, initial.detail)
    pos = np.zeros((len(q), 3))
    rot = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    xyz = {}
    j = 0
    for link in dp.KIN._chains["right"]:
        pos = pos + rot @ link.pos
        rot = rot @ link.rot
        if link.axis is not None:
            rot = rot @ Rotation.from_rotvec(q[:, j, None] * link.axis).as_matrix()
            j += 1
        key = link.name.removeprefix("xarm_right_")
        xyz[key] = pos
        if key == "hand":
            for side in [-1, 1]:
                for end in [0.018, 0.072]:
                    xyz[side, end] = pos + rot @ [0.0, side * 0.045, end]
    caps = [(xyz[a], xyz[b], rad) for a, b, rad in _ARM_CAPSULES]
    caps += [(xyz[s, 0.018], xyz[s, 0.072], 0.014) for s in [-1, 1]]
    exact = np.zeros(len(q), bool)
    for i, (a, b, rad) in enumerate(caps):
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        margin = rad + st.safety_margin_m
        exact |= np.all((lo < st.desk_box_max + margin) & (hi > st.desk_box_min - margin), axis=1)
        if i:
            d = b[:, :2] - a[:, :2]
            u = np.clip(-(a[:, :2] * d).sum(1) / np.maximum((d * d).sum(1), 1e-20), 0, 1)
            gap = np.linalg.norm(a[:, :2] + d * u[:, None], axis=1) - rad - st.torso_radius_m
            exact |= gap < st.safety_margin_m
            if _ARM_CAPSULES[3][:2] == ("link5", "link6") and i == 3:
                reserve = float(gap.min() * 1000)
                require(reserve >= 25, f"forearm reserve {reserve:.2f}")
        for left_index, (_, c, e, radius) in enumerate(left):
            if not i and not left_index:
                continue
            exact |= np.all(
                (lo < np.maximum(c, e) + margin + radius)
                & (hi > np.minimum(c, e) - margin - radius),
                axis=1,
            )
    if exact.any():
        check_clearance(q[exact] + dp.BIAS)
    return reserve


def preview(route, obj, tree):
    from copy import copy

    errors = []
    ok = aligned(chart(obj, tree))
    choices = (
        [(None, route.elbow_out), (None, 10), (None, 16)]
        if ok
        else [(4, 10), (6, 14), (6, 8), (5, 18)]
    )
    # When proof compensation pitches the wrist, the descending pullback
    # can run out of J7 travel. Recheck the complete exit with an upward bias.
    for retreat, yaw, elbow in (
        (retreat, yaw, elbow)
        for retreat in (route.retreat, tree.rotation @ [-0.073, -0.054, 0.012])
        for yaw, elbow in choices
    ):
        a = copy(route)
        a.retreat = retreat
        a.p = copy(route.p)
        a.p.paths = []
        a.elbow_out = elbow
        try:
            trim = None
            if yaw is not None:
                a.correction(obj, tree, yaw)
                trim = blend([a.p.paths[-1][1]], [0.64])
            b = copy(a)
            b.p = copy(a.p)
            b.p.paths = []
            delta = h.apply(tree, h.TIP - 0.042 * h.AXIS) - h.apply(obj, h.CENTER) if ok else None
            ft = finish(b.finish(delta))
            gap = clearance(ft if trim is None else dict(ft, trim=trim))
            return a, trim, ft, gap
        except (ValueError, RuntimeError) as exc:
            errors.append(str(exc))
    raise ValueError("no verified exit " + str(errors))
