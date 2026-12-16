"""Reconstruct Task 1 in the station twin and replay one 150 Hz command stream."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .depth_scene import (
    DESK,
    DIAMETER,
    RACK,
    Pose,
    Scene,
    Tube,
    capture_rs_scene,
    fuse,
    overlay,
    reconstruct,
    silhouette_yaw,
)
from .openarm_model import OpenArmKinematics, PoseSE3
from .planner import PlannedTrajectory, TrajectorySample, _min_jerk
from .refined_twin import blend, compliant, pads
from .sim_twin import DEFAULT_STATION_MJCF, MuJoCoSimTwin

PINCH = [-0.11629, 0.8234, 0.18254, 0.52456]

DESK_DROP = Pose(0.30, -0.21)
OPEN, CLAMP = 0.55, 0.05
PICK_OPEN = 0.90
INSERT_RELEASE = 0.32  # Keep the inner finger clear of the adjacent tube until retracted.
PICK_SETTLE_S = 0.30
PINCH_TILT_DEG = 65.0
INSERT_GRASP_M = 0.102
ROUND_TRIP_DROP = Pose(0.28, -0.14)
# Keep bore 1 outboard of the left finger in the wrist view on pickup and lift.
SMOOTH_DROP = Pose(0.255, -0.145)
HOVER_M = 0.020


def station():
    root = ET.parse(DEFAULT_STATION_MJCF)
    root.find("option").attrib.update(timestep="0.001", cone="elliptic", impratio="50")
    world = root.find("worldbody")
    world.find("body[@name='operation_desk']").set("pos", f".5385 -.126 {DESK - 0.013}")
    # Gravity compensation as on the follower; high-friction fingertip pads.
    for body in world.iter("body"):
        if body.find("inertial") is not None:
            body.set("gravcomp", "1")
    for name in ("left_f1", "left_f2", "right_f1", "right_f2"):
        world.find(f".//geom[@name='{name}']").attrib.update(
            priority="1", friction="1.4 .009 .001", condim="6", solref=".003 1"
        )
    for actuator in root.find("actuator"):
        if "finger" in actuator.get("joint"):
            actuator.attrib.update(kp="800", kv="10")

    return root


def scene_xml(scene: Scene, *, free_rack=False):
    root = station()
    world = root.find("worldbody")

    def prop(name, pose, path, color, free):
        body = ET.SubElement(
            world, "body", name=name, pos=" ".join(map(str, pose.xyz)), euler=f"0 0 {pose.yaw}"
        )
        if free:
            ET.SubElement(body, "freejoint")
        ET.SubElement(root.find("asset"), "mesh", name=name, file=str(path), scale=".001 .001 .001")
        ET.SubElement(
            body, "geom", type="mesh", mesh=name, rgba=color, contype="0", conaffinity="0", mass="0"
        )
        return body

    def solid(body, pos, size, kind="box", yaw=0):
        ET.SubElement(
            body,
            "geom",
            type=kind,
            pos=pos,
            size=size,
            euler=f"0 0 {yaw}",
            rgba="0 0 0 0",
            density="550",
            solref=".003 1",
        )

    # MuJoCo convexifies STL contacts. Tangent wall segments preserve open 35 mm bores.
    rack = prop("rack", scene.rack, RACK, ".48 .54 .63 1", free_rack)
    solid(rack, "0 0 .003", ".087 .032 .003")
    for dx in [-0.06, 0, 0.06]:
        for angle in np.arange(24) * np.pi / 12:
            solid(
                rack,
                f"{dx + 0.0205 * np.cos(angle)} {0.0205 * np.sin(angle)} .032",
                ".003 .0031 .026",
                yaw=angle,
            )
    for dx in [-0.03, 0.03]:
        solid(rack, f"{dx} 0 .032", ".008 .012 .026")
    colors = {"red": ".85 .025 .04 1", "yellow": "1 .68 .02 1", "white": ".97 .97 .97 1"}
    for i, t in enumerate(scene.tubes):
        body = prop(f"tube{i}", t.pose, t.mesh, colors[t.color], True)
        solid(body, "0 0 .028", f"{DIAMETER[t.color] / 2000} .028", "cylinder")
        solid(body, "0 0 .085", ".014 .014 .029")
    return ET.tostring(root.getroot(), encoding="unicode")


def _stroke(samples, knots, left, ready, g, grip, speed, minimum=0):
    # One time law over the entire Cartesian stroke, including all IK knots.
    curve = CubicSpline(np.linspace(0, 1, len(knots)), knots)
    delta = np.max(abs(curve(np.linspace(0, 1, 50), 1)))
    duration = max(0.35, 1.875 * delta / (1.4 * speed), np.sqrt(5.774 * delta / (3.5 * speed)))
    duration = max(duration, minimum)
    count = int(np.ceil(duration * 150))
    s, ds = _min_jerk(np.linspace(0, 1, count + 1)[int(bool(samples)) :])
    for pos, vel, opening in zip(
        curve(s), curve(s, 1) * (ds * 150 / count)[:, None], g + (grip - g) * s, strict=True
    ):
        samples.append(
            TrajectorySample(len(samples) / 150, left, np.zeros(7), pos, vel, ready, opening)
        )


def insertion_stroke(kin, start, target, opening, speed, *, lead_in=False, minimum=0):
    """Continue a stationary right-arm command with one smooth Cartesian stroke."""
    if not 0 < speed <= 1 or not 0 <= opening <= 1:
        raise ValueError("Invalid insertion speed or opening")
    origin = kin.forward_kinematics("right", start.q_right)
    delta = Rotation.from_matrix(target.rotation @ origin.rotation.T).as_rotvec()
    knots = [start.q_right]
    step = target.position - origin.position
    if lead_in and not (
        -0.09 <= step[2] <= -0.06
        and np.linalg.norm(step[:2]) <= 0.0036
        and np.linalg.norm(delta) < 1e-4
    ):
        raise ValueError("Unexpected bore lead-in geometry")
    for u in np.linspace(0, 1, 65 if lead_in else 17)[1:]:
        point = origin.position + u * step
        if lead_in:
            # Complete the measured XY trim in the first 10 mm, above the rim.
            fraction = _min_jerk(min(1.0, -step[2] * u / 0.010))[0]
            point[:2] = origin.position[:2] + fraction * step[:2]
        rotation = Rotation.from_rotvec(delta * u).as_matrix() @ origin.rotation
        ik = kin.solve_ik_dls(
            "right",
            PoseSE3(point, rotation),
            q_init=knots[-1],
            nullspace_gain=0,
            pos_tol_m=1e-6,
            rot_tol_rad=1e-5,
            restarts=0,
        )
        if not ik.success or np.max(abs(ik.q_rad - knots[-1])) > 0.35:
            raise ValueError("Unreachable insertion stroke")
        knots.append(ik.q_rad)
    samples = []
    _stroke(
        samples,
        knots,
        start.q_left,
        start.gripper_left,
        start.gripper_right,
        opening,
        speed,
        max(minimum, 0.6 * abs(opening - start.gripper_right)),
    )
    q = np.stack([p.q_right for p in samples])
    lo, hi = kin.joint_limits("right")
    if not (np.all((q >= lo) & (q <= hi)) and np.max(abs(q[:, 6])) < np.deg2rad(55)):
        raise ValueError("Insertion joint limit")
    return PlannedTrajectory(True, "OK", "insertion", samples, duration_s=samples[-1].t_s)


def plan(
    source: Pose,
    target: Pose,
    *,
    refined=False,
    align_pick=False,
    desk_pick=False,
    hover=False,
    extract=False,
    pinch_tilt_deg=PINCH_TILT_DEG,
    grasp_z_m=INSERT_GRASP_M,
    smooth=False,
    azimuth_deg=25.0,
    clamp_frac=CLAMP,
):
    kin = OpenArmKinematics()
    left, q = kin.ready_rad["left"], kin.ready_rad["right"]
    g = ready = kin.ready_gripper_open_frac
    samples = []
    ends = {}
    if extract and (not hover or desk_pick):
        raise ValueError("Extraction requires a rack pick and desk hover")
    if not np.isfinite(pinch_tilt_deg) or not 0.062 <= grasp_z_m <= 0.113:
        raise ValueError("Invalid wrist angle or grasp height")
    offset = np.array([0, 0, grasp_z_m if hover else (0.095 if refined else 0.106)])
    if smooth and (not hover or not 0.02 <= clamp_frac <= CLAMP):
        raise ValueError("Invalid smooth grip")
    clamp = clamp_frac if smooth else (0.20 if refined else CLAMP)
    pinch = PINCH
    wrist = Rotation.from_quat(np.roll(PINCH, -1))
    if pinch_tilt_deg != PINCH_TILT_DEG:
        wrist = wrist * Rotation.from_euler("y", pinch_tilt_deg - PINCH_TILT_DEG, degrees=True)
        pinch = np.roll(wrist.as_quat(), 1)
    if smooth and azimuth_deg != 25:
        wrist = Rotation.from_euler("z", azimuth_deg - 25, degrees=True) * wrist
        pinch = np.roll(wrist.as_quat(), 1)
    if align_pick:
        # Pitch down about the closing axis to clear the pedestal. The square
        # handle has four equivalent faces; take the shortest turn from carry.
        wrist = wrist * Rotation.from_euler("y", -12, degrees=True)
        pinch = np.roll(wrist.as_quat(), 1)
        yaw_delta = (source.yaw - np.deg2rad(25) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    if refined:
        # Close normal to the square handle faces, retaining the wrist pitch.
        aligned = Rotation.from_euler("z", source.yaw - np.deg2rad(25)) * wrist
        pinch = np.roll(aligned.as_quat(), 1)
    pick, place = source.xyz + offset, target.xyz + offset
    lift = pick + np.array([0, 0, 0.125])
    above = lift.copy()
    above[:2] = place[:2]

    def segment(name, dest, grip, speed, linear=False):
        nonlocal q, g
        knots = [q]
        if dest is None:
            knots.append(kin.ready_rad["right"])
        else:
            start = kin.fk_and_jacobian("right", q)[0].position
            orientation = pinch
            for xyz in np.linspace(start, dest, 17 if linear else 2)[1:]:
                if align_pick and name in ("grasp", "clamp", "lift"):
                    # Match the square flats at contact. Unwind in free space so
                    # the elbow clears the column on the way to the rack.
                    u = np.clip((xyz[2] - pick[2] - 0.02) / 0.10, 0, 1)
                    yaw = yaw_delta * (1 - _min_jerk(u)[0])
                    orientation = np.roll((Rotation.from_euler("z", yaw) * wrist).as_quat(), 1)
                seed = knots[-1]
                if align_pick and name == "approach":
                    # Bias the redundant elbow away from the torso, not the actual start.
                    seed = seed + np.array([0, 0.28, 0, 0, 0, -0.17, 0])
                r = kin.solve_ik_dls(
                    "right",
                    PoseSE3.from_pos_quat(xyz, orientation),
                    q_init=seed,
                    nullspace_gain=0,
                    pos_tol_m=1e-6,
                    rot_tol_rad=1e-5,
                    restarts=0,
                )
                if not r.success:
                    raise ValueError(f"{name}: {r.message}")
                knots.append(r.q_rad)
        minimum = 0
        if (desk_pick or extract) and name == "clamp":
            minimum = max(0.82 if hover else 0, (53 / 150) * (g - grip) / (OPEN - CLAMP))
        if smooth and name == "lift":
            # Stretch the existing quintic S-curve, reducing initial jerk as 1/T^3.
            minimum = 1.65
        _stroke(samples, knots, left, ready, g, grip, speed, minimum)
        ends[name] = len(samples) - 1
        q, g = knots[-1], grip

    # Widen only over the standalone tube. Keep the narrower release near the rack.
    opening = INSERT_RELEASE if extract else (PICK_OPEN if desk_pick else OPEN)
    segment("approach", lift, opening, 0.85)
    segment("grasp", pick, opening, 0.50, True)
    if desk_pick or extract:
        for _ in range(round((0.25 if hover else PICK_SETTLE_S) * 150)):
            samples.append(replace(samples[-1], t_s=len(samples) / 150))
        ends["settle"] = len(samples) - 1
    segment("clamp", pick, clamp, 0.50)
    if hover:
        # Let the fingers finish loading before the desk stops supporting the base.
        for _ in range(30):
            samples.append(replace(samples[-1], t_s=len(samples) / 150))
    segment("lift", lift, clamp, 0.48 if smooth else (0.55 if hover else 0.85), True)
    segment("transfer", above, clamp, 0.85, True)
    if hover:
        segment(
            "hover",
            place + np.array([0, 0, 0.030 if extract else 0.052 + (0.030 if smooth else HOVER_M)]),
            clamp,
            0.5,
            True,
        )
        if smooth:
            # Round only the carry joins. Leave the initial vertical extraction,
            # visual feedback endpoint and all contact strokes untouched.
            qpath, vpath = blend(
                [s.q_right for s in samples],
                [s.dq_right for s in samples],
                ends,
                ["lift", "transfer"],
            )
            samples[:] = [
                replace(s, q_right=qpath[i], dq_right=vpath[i]) for i, s in enumerate(samples)
            ]
        for _ in range(15 if smooth else 45):
            samples.append(replace(samples[-1], t_s=len(samples) / 150))
        ends["hover"] = len(samples) - 1
    segment("place", place, clamp, 0.50, True)
    release = PICK_OPEN if extract else (INSERT_RELEASE if hover else OPEN)
    segment("release", place, release, 0.50)
    segment("retract", above, release, 0.85, True)
    if hover and not extract:
        segment("clear", above, PICK_OPEN, 0.50)
    segment("ready", None, ready, 0.85)
    return PlannedTrajectory(True, "OK", "real2sim", samples, duration_s=samples[-1].t_s), ends


@dataclass
class Verification:
    trajectory: PlannedTrajectory
    final: Pose
    rack: Pose
    lift_m: float
    error_m: float
    peak_rack_xy_m: float = 0.0
    peak_rack_tilt_deg: float = 0.0
    hover_end: int | None = None


def _pose(body):
    return Pose(*body.xpos, np.arctan2(body.xmat[3], body.xmat[0]))


def render_frames(twin, states, center, path):
    import mujoco

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = center
    camera.distance = 0.53
    camera.azimuth = 160
    camera.elevation = -24
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    sheet = Image.new("RGB", (1152, 768))
    draw = ImageDraw.Draw(sheet)
    data = mujoco.MjData(twin.model)
    with mujoco.Renderer(twin.model, height=384, width=576) as renderer:
        for i, (name, qpos) in enumerate(states.items()):
            data.qpos[:] = qpos
            mujoco.mj_forward(twin.model, data)
            renderer.update_scene(data, camera=camera, scene_option=opt)
            x, y = 576 * (i % 2), 384 * (i // 2)
            sheet.paste(Image.fromarray(renderer.render()), (x, y))
            draw.text(
                (x + 18, y + 16),
                name,
                fill="white",
                stroke_width=2,
                stroke_fill="#24292d",
                font_size=23,
            )
    sheet.save(path)


def transfer_motion(source, target, *, refined=False, flow=False, legacy_grasp=False):
    trajectory, ends = plan(
        source,
        target,
        refined=(refined or flow) and not legacy_grasp,
        align_pick=flow and legacy_grasp and source.z == DESK,
        desk_pick=legacy_grasp and source.z == DESK,
    )
    if refined or flow:
        samples = trajectory.samples
        q, v = blend(
            [s.q_right for s in samples],
            [s.dq_right for s in samples],
            ends,
            ["approach", "lift", "transfer", "retract"],
            flow=flow,
        )
        trajectory = replace(
            trajectory,
            samples=[replace(s, q_right=q[i], dq_right=v[i]) for i, s in enumerate(samples)],
        )
    return trajectory, ends


_models = ContextVar("tube_session_models", default=None)


@contextmanager
def tube_session():
    """Scope mutable MuJoCo data to the synchronous campaign planner."""
    token = _models.set({})
    try:
        yield
    finally:
        _models.reset(token)


def verification_twin(scene, refined):
    models = _models.get()
    key = (refined, tuple((t.color, str(t.mesh)) for t in scene.tubes))
    if models is None or key not in models:
        xml = scene_xml(scene, free_rack=True)
        if refined:
            xml = ET.tostring(compliant(ET.fromstring(xml)), encoding="unicode")
        twin = MuJoCoSimTwin(scene_xml=xml)
        if models is not None:
            models[key] = (twin, twin.data.qpos.copy(), twin.data.ctrl.copy())
        return twin
    twin, q, ctrl = models[key]
    m, d = twin.model, twin.data
    twin._mj.mj_resetData(m, d)
    twin._dt_accum = 0.0
    d.qpos[:] = q
    d.ctrl[:] = ctrl
    for name, pose in [
        ("rack", scene.rack),
        *((f"tube{i}", t.pose) for i, t in enumerate(scene.tubes)),
    ]:
        j = m.jnt_qposadr[m.body(name).jntadr[0]]
        d.qpos[j : j + 7] = np.r_[pose.xyz, np.cos(pose.yaw / 2), 0, 0, np.sin(pose.yaw / 2)]
    twin._mj.mj_forward(m, d)
    return twin


def verify(
    scene,
    index,
    target,
    *,
    render=None,
    video_frames=None,
    refined=False,
    flow=False,
    motion=None,
    observe=None,
):
    tube = scene.tubes[index]
    trajectory, ends = (
        motion
        if motion is not None
        else transfer_motion(tube.pose, target, refined=refined, flow=flow)
    )
    twin = verification_twin(scene, refined or flow)
    d, m = twin.data, twin.model
    obj = d.body(f"tube{index}")
    rack = d.body("rack")
    fingers = pads(m, "right")
    frames = {"Initial": d.qpos.copy()}
    peak_xy, min_up = 0.0, 1.0
    for i, s in enumerate(trajectory.samples):
        if observe is not None:
            observe(twin, "right", s.q_right, s.dq_right, s.gripper_right)
        twin.command_side("right", s.q_right, s.gripper_right, dq_rad_s=s.dq_right)
        twin.step()
        peak_xy = max(peak_xy, np.linalg.norm(rack.xpos[:2] - scene.rack.xyz[:2]))
        min_up = min(min_up, rack.xmat[8])
        if video_frames is not None and i % 5 == 0:
            video_frames.append(d.qpos.copy())
        if rack.xmat[8] < 0.999 or np.linalg.norm(rack.xpos - scene.rack.xyz) > 0.002:
            raise ValueError("Rack tipped or moved")
        if ends["clamp"] <= i <= ends.get("hover", ends["transfer"]):
            touched = {
                int(g) for pair in d.contact.geom if obj.id in m.geom_bodyid[pair] for g in pair
            }
            if {fingers[g] for g in touched if g in fingers} != {"f1", "f2"}:
                raise ValueError("No bilateral grip")
        if i == ends["lift"]:
            lift = obj.xpos[2] - tube.pose.z
            frames["Lifted"] = d.qpos.copy()
        if i == ends["transfer"]:
            if min(lift, obj.xpos[2] - tube.pose.z) < 0.115:
                raise ValueError("Lost tube during lift or transfer")
            offset = np.linalg.norm(obj.xpos[:2] - target.xyz[:2])
            if offset > 0.005:
                raise ValueError(f"Transfer off center by {offset * 1000:.1f} mm")
            frames["Above target"] = d.qpos.copy()
    final = _pose(obj)
    insert = target.z > DESK
    expected = target.xyz
    if insert:
        local = scene.rack.rotation.T @ (expected - scene.rack.xyz)
        expected = rack.xpos + rack.xmat.reshape(3, 3) @ local
    error = np.linalg.norm(final.xyz[:2] - expected[:2])
    clearance = (35 - DIAMETER[tube.color]) / 2000 if insert else 0.005
    if not (error < clearance and abs(final.z - expected[2]) < 0.001 and obj.xmat[8] > 0.999):
        raise ValueError(f"Tube not seated upright at {expected}: {final}")
    if render:
        frames["Seated" if insert else "Placed"] = d.qpos.copy()
        center = (tube.pose.xyz + target.xyz) / 2 + [0, 0.04, 0.112]
        render_frames(twin, frames, center, render)
    return Verification(
        trajectory,
        final,
        _pose(rack),
        lift,
        error,
        peak_xy,
        np.degrees(np.arccos(min_up)),
        ends.get("hover"),
    )


def verify_request(
    scene,
    index,
    hole,
    *,
    render=None,
    flow=False,
    hover=False,
    extract=False,
    pinch_tilt_deg=PINCH_TILT_DEG,
    grasp_z_m=INSERT_GRASP_M,
    smooth=False,
    azimuth_deg=25.0,
    clamp_frac=CLAMP,
    steep=False,
    hybrid=False,
    centered=False,
    drop_xy=None,
):
    """Run on the motor owner's host so the verified plan never needs resampling."""
    tubes = tuple(Tube(Pose(**t["pose"]), t["color"], t["hole"]) for t in scene["tubes"])
    model = Scene(Pose(**scene["rack"]), tuple(scene["heights"]), tubes)
    if hybrid:
        from . import side_transfer

        if (
            not hover
            or flow
            or smooth
            or steep
            or extract
            or pinch_tilt_deg != 80
            or grasp_z_m != side_transfer.HEIGHT
            or clamp_frac != CLAMP
        ):
            raise ValueError("Expected guarded side insertion")
        return side_transfer.verify(model, index, hole, azimuth_deg)
    if steep:
        from .steep_transfer import verify as verify_steep

        if not hover or flow or smooth or pinch_tilt_deg != 35:
            raise ValueError("Expected steep transfer with visual hover")
        return verify_steep(
            model,
            index,
            hole,
            extract,
            azimuth_deg,
            grasp_z_m,
            clamp_frac,
            drop_xy,
            centered=centered,
        )
    if not hover and (
        smooth or extract or pinch_tilt_deg != PINCH_TILT_DEG or grasp_z_m != INSERT_GRASP_M
    ):
        raise ValueError("Custom transfer geometry requires hover")
    if extract:
        if tubes[index].hole != 1 or model.occupancy != (True, True, True):
            raise ValueError("Extraction requires a full rack and hole 1")
        target = SMOOTH_DROP if smooth else ROUND_TRIP_DROP
    elif tubes[index].hole is None:
        if model.occupancy[hole - 1] is not False:
            raise ValueError(f"Hole {hole} is not empty")
        target = Pose(*model.holes[hole - 1, :2], DESK + 0.006)
    else:
        target = DESK_DROP
    # Keep the physical grasp used on the station. The lower yaw-aligned grasp
    # in the synthetic benchmark can disturb neighbouring tubes in a full rack.
    if hover:
        if (
            flow
            or hole != 1
            or (not extract and tubes[index].hole is not None)
            or tubes[index].color != "red"
        ):
            raise ValueError("Hover requires an unblended red desk pick to bore 1")
        motion = plan(
            tubes[index].pose,
            target,
            desk_pick=not extract,
            hover=True,
            extract=extract,
            pinch_tilt_deg=pinch_tilt_deg,
            grasp_z_m=grasp_z_m,
            smooth=smooth,
            azimuth_deg=azimuth_deg,
            clamp_frac=clamp_frac,
        )
    else:
        motion = transfer_motion(tubes[index].pose, target, flow=flow, legacy_grasp=True)
    return verify(model, index, target, render=render, flow=flow, motion=motion)


def check_recording(config, experiment):
    from ..collection.live import RawCameraBridgeClient
    from ..collection.raw_recording import recordings_root
    from ..contracts import FEATURE_NAMES

    if config is None or not config.collection_ready or config.feature_names != FEATURE_NAMES:
        raise ValueError("Recording requires a ready bimanual collection profile")
    name = config.dataset_root_for(experiment).name
    root = recordings_root(config.dataset_root.parent) / name
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=root) as probe:
        probe.write(b"recording preflight")
        probe.flush()
    with RawCameraBridgeClient(config.system) as camera:
        frames = camera.capture(timeout_s=config.max_sample_age_s)
        stamps = [frames[r].metadata.monotonic_ns for r in config.record_camera_roles]
        now = time.monotonic_ns()
        if max(stamps) > now or now - min(stamps) > config.max_sample_age_s * 1e9:
            raise TimeoutError("Stale camera frames")
        if max(stamps) - min(stamps) > config.max_robot_camera_skew_s * 1e9:
            raise TimeoutError("Unsynchronized cameras")
        print(
            f"Recording preflight: {len(stamps)} views, skew {(max(stamps) - min(stamps)) / 1e6:.1f} ms"
        )


def execute_transfer(
    client, request, *, config=None, experiment=None, task="", defer_export=False, alignment=None
):
    """Reject scene and recorder errors before READY. Never retry a dispatched take."""
    if bool(request.get("hover")) != (alignment is not None):
        raise ValueError("Hover requires an alignment controller")
    if client.state()["backend"] != "real":
        raise ValueError("Transfer requires the real backend")
    recording = nullcontext()
    if experiment is not None:
        from ..collection.autonomous import CommandSource, record_episode

        check_recording(config, experiment)
        recording = record_episode(client, config, experiment, task, defer_export=defer_export)

    plan = client.call("prepare_real2sim", **request)
    client.state()
    ready = client.call("run_prepared", plan_id=plan["plan_id"], stage="ready")
    print("Reusing READY" if ready.get("reused_ready") else "Entered READY", flush=True)
    if experiment is not None:
        CommandSource(client).receive_closest(
            target_monotonic_ns=time.monotonic_ns(), timeout_s=config.max_state_action_skew_s
        )
    with recording as take:
        client.state()
        result = client.call("run_prepared", plan_id=plan["plan_id"], stage="transfer")
        if alignment is not None:
            result = getattr(alignment, "protected_finish", alignment.finish)(client)
        print("Transfer completed", take or "(unrecorded)", flush=True)
    return result, take


def capture_with_handoff(config, calibration):
    """Borrow the cameras for SDK depth only when the operator explicitly opts in."""
    from embodied_ops import collection_export_lock

    from ..camera_service import CameraServiceController

    if not calibration.is_file():
        raise FileNotFoundError(calibration)
    controller = CameraServiceController(config.system)
    with collection_export_lock(config.dataset_root.parent, wait_s=0.0):
        if not controller.status().healthy:
            raise RuntimeError("Expected a healthy managed camera bridge before SDK handoff")
        try:
            stopped = controller.stop()
            print("SDK handoff:", stopped, flush=True)
            return capture_rs_scene(calibration=calibration)
        finally:
            restored = controller.start()
            print("RGB restored:", restored, flush=True)
            if not restored.healthy:
                raise RuntimeError("Camera bridge did not recover after SDK capture")


def save_scan(path, calibration, frames):
    """Persist the exact aligned arrays and intrinsics used for verification."""
    path.mkdir(parents=True, exist_ok=False)
    meta = json.loads(calibration.read_text())
    for role, (depth, rgb, intrinsics) in frames.items():
        serial = meta[role]["rs_serial"]
        meta[role]["color_intrinsics"].update(intrinsics)
        np.save(path / f"{serial}_depth_m.npy", depth)
        np.save(path / f"{serial}_rgb.npy", rgb)
        Image.fromarray(rgb).save(path / f"{role}.png")
    (path / "role_factory_calibration.json").write_text(json.dumps(meta, indent=2))


@dataclass
class ParkedScan:
    """One verified in-memory request, consumable only within the capture session."""

    directory: Path
    options: tuple
    request: dict | None
    alignment: object | None = None

    def consume(self, directory, options):
        if self.directory != directory or self.options != options or self.request is None:
            raise ValueError("Mismatched or consumed parked scan")
        request, self.request = self.request, None
        return request


def main(argv=None, *, parked: ParkedScan | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--directory", type=Path, help="Saved rs_factory directory")
    source.add_argument(
        "--live-calibration", type=Path, help="Role calibration JSON for SDK capture"
    )
    parser.add_argument(
        "--mode", choices=["pick-and-place", "pick-and-insert"], default="pick-and-place"
    )
    parser.add_argument("--hole", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--desk-index", type=int, default=0, help="Standalone tube index in increasing Y order"
    )
    parser.add_argument(
        "--align-hover",
        action="store_true",
        help="Fresh parked red pick with five-view bore 1 alignment",
    )
    parser.add_argument("--execute-real", action="store_true")
    parser.add_argument(
        "--flow", action="store_true", help="Blend the station grasp and verify with compliant pads"
    )
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--record")
    recording.add_argument("--no-record", action="store_true")
    parser.add_argument("--check-recording", action="store_true")
    parser.add_argument("--save-scan", type=Path, help="New directory for the live RGB-D scan")
    parser.add_argument(
        "--handoff-cameras",
        action="store_true",
        help="Temporarily pause the managed RGB bridge for live SDK depth",
    )
    parser.add_argument("--defer-export", action="store_true")
    parser.add_argument(
        "--collection-config", type=Path, default=Path("configs/collection/real2sim_5cam.toml")
    )
    args = parser.parse_args(argv)
    if args.align_hover and (
        args.flow
        or args.mode != "pick-and-insert"
        or args.hole != 1
        or (args.execute_real and not (args.directory and args.record and args.defer_export))
        or (
            not args.execute_real
            and not (args.save_scan and args.check_recording and args.handoff_cameras)
        )
    ):
        parser.error("Alignment requires parked handoff then recorded deferred insertion to hole 1")
    if args.save_scan and not args.live_calibration:
        parser.error("--save-scan requires --live-calibration")
    if args.execute_real and args.directory and parked is None:
        parser.error("Real execution requires fresh capture via --live-calibration")
    if args.execute_real != bool(args.record or args.no_record):
        parser.error("--execute-real requires --record NAME or --no-record, and vice versa")
    if args.check_recording and args.execute_real:
        parser.error("--check-recording is a non-motion option")
    if args.defer_export and not args.record:
        parser.error("--defer-export requires --record")
    if args.desk_index < 0:
        parser.error("--desk-index must be nonnegative")
    if args.handoff_cameras and not args.live_calibration:
        parser.error("--handoff-cameras requires --live-calibration")
    from ..collection.configuration import load_collection_config
    from .skill_client import SkillClient

    config = (
        load_collection_config(args.collection_config)
        if args.record or args.check_recording or args.handoff_cameras
        else None
    )
    if args.execute_real:
        client = SkillClient()
        if client.state()["backend"] != "real":
            parser.error("Real execution requires a live real backend")
    options = (args.mode, args.hole, args.desk_index, args.flow, args.collection_config)
    alignment = None
    if args.align_hover:
        options += ("hover",)
    if args.execute_real and args.directory:
        alignment = parked.alignment
        request = parked.consume(args.directory, options)
    else:
        request, median = scan_request(args, config, parser)
    if not args.execute_real:
        if args.align_hover:
            from .hover_insertion import HoverInsertion

            alignment = HoverInsertion.parked(request, config, args.save_scan)
            request["hover"] = True
        render = args.save_scan / "verify.png" if args.save_scan else "/tmp/real2sim_verify.png"
        result = verify_request(**request, render=render)
        samples = result.trajectory.samples
        q = np.array([s.q_right for s in samples])
        print(
            f"Verified {result.trajectory.duration_s:.3f}s, {len(samples)} samples, "
            f"XY error {result.error_m * 1000:.3f} mm, lift {result.lift_m * 1000:.3f} mm, "
            f"peak rack XY {result.peak_rack_xy_m * 1000:.4f} mm, "
            f"peak tilt {result.peak_rack_tilt_deg:.4f} deg, "
            f"right J7 {np.degrees(q[:, 6].min()):.3f} to {np.degrees(q[:, 6].max()):.3f} deg",
            "final",
            result.final,
        )
        if args.save_scan and args.check_recording and args.handoff_cameras:
            from .collision import SceneCollisionChecker

            checker = SceneCollisionChecker()
            lo, hi = checker.kinematics.joint_limits("right")
            if not (median < 4 and np.all((q >= lo) & (q <= hi))):
                raise ValueError("CAD residual or joint limits failed")
            for sample in samples:
                report = checker.check_state(sample.q_left, sample.q_right)
                if report.collision:
                    raise ValueError(report.detail)
            print("Collision and joint checks passed", flush=True)
            if alignment is not None:
                alignment.prepare(result)
            return ParkedScan(args.save_scan, options, request, alignment)
        return
    result, take = execute_transfer(
        client,
        request,
        config=config,
        defer_export=args.defer_export,
        experiment=args.record,
        task=args.mode,
        alignment=alignment,
    )
    print(result["phases"])
    return result, take


def scan_request(args, config, parser):
    frames = (
        capture_with_handoff(config, args.live_calibration)
        if args.handoff_cameras
        else capture_rs_scene(args.directory, calibration=args.live_calibration)
    )
    if args.save_scan:
        save_scan(args.save_scan, args.live_calibration, frames)
    if args.check_recording:
        check_recording(config, "preflight")
    views = {}
    cloud = fuse(frames, views=views)
    scene = reconstruct(cloud)
    print("Rack", scene.rack.xyz, "yaw (deg)", np.degrees(scene.rack.yaw))
    for i, center in enumerate(scene.holes):
        print(f"Hole {i + 1}: {center}, occupied={scene.occupancy[i]}, p95={scene.heights[i]:.4f}")
    fit = args.save_scan / "fit.png" if args.save_scan else "/tmp/depth_cad_fit.png"
    stats = overlay(scene, cloud, fit)
    print("Median/p95 CAD residual (mm)", stats)
    for tube in scene.tubes:
        print(tube)
    insert = args.mode == "pick-and-insert"
    candidates = sorted(
        (t.pose.y, i)
        for i, t in enumerate(scene.tubes)
        if t.hole == (None if insert else args.hole)
    )
    try:
        _, index = candidates[args.desk_index if insert else 0]
    except IndexError:
        parser.error("No tube at requested source")
    if insert and args.flow and scene.tubes[index].color == "red":
        tubes = list(scene.tubes)
        tube = tubes[index]
        yaw = silhouette_yaw(views, tube.pose)
        print(f"Red handle yaw: {np.degrees(yaw):.1f} deg")
        tubes[index] = replace(tube, pose=replace(tube.pose, yaw=yaw))
        scene = replace(scene, tubes=tuple(tubes))
    request = {"scene": asdict(scene), "index": index, "hole": args.hole, "flow": args.flow}
    return request, stats[0]


if __name__ == "__main__":
    main()
