"""Task 1 round trips using measured extraction landings and wire-decoded targets."""

import json
import time
from dataclasses import replace

import mujoco as mj
import numpy as np

from ..teleoperation.openarm_bimanual_policy import encode_oap1_packet
from . import depth_scene as depth
from . import real2sim_runner as runner
from . import route_a as a
from . import route_a_sim as sim
from .backends import RealOap1Backend
from .factory_sim import vector
from .layouts import Frame
from .route_a_vision import FastTubeFitter
from .route_stream import RouteStream
from .sim_twin import decode_wire_packet
from .skill_server import OpenArmSkillService


class Loopback:
    """Only the OAP1 codec crosses the boundary. No socket creation or listener."""

    def __init__(self, twin, step):
        self.twin = twin
        self.step = step
        self.packets = []
        self.stamps = []

    def feedback(self, backend):
        t = self.twin
        backend._ql, backend._qr = [t.data.qpos[t._qpos_idx[s]] for s in ("left", "right")]
        backend._gl, backend._gr = [
            float(t.data.qpos[t._finger_qpos[s][0]] / 0.044) for s in ("left", "right")
        ]
        for side, g in (("left", backend._gl), ("right", backend._gr)):
            backend._measured_j8[side] = t.kinematics.gripper_open_frac_to_j8_rad(side, g)
        backend._last_rx = dict.fromkeys(("left", "right"), time.monotonic())

    def send_bimanual(self, left, right, *, left_dq_rad_s, right_dq_rad_s):
        pair = []
        seq = len(self.packets) + 1
        for side, q, v in (("left", left, left_dq_rad_s), ("right", right, right_dq_rad_s)):
            p = decode_wire_packet(encode_oap1_packet(side, seq, q, v), b"OAP1")
            if not p or p[:2] != (side, seq) or p[3] != tuple(q) or p[4] != tuple(v):
                raise ValueError("Wire mismatch")
            pair.append(p)
        self.packets.append(pair)
        self.stamps.append(pair[1][2])

    def advance(self, backend, i, stream):
        _, _, _, q, v = self.packets[i][1]
        g = backend.kinematics.j8_rad_to_gripper_open_frac("right", q[7])
        self.step(i, np.array(q[:7]), np.array(v[:7]), g, stream)
        self.feedback(backend)

    def close(self):
        pass


def insert(scene, case, seed, folder):
    index = case.index
    tube = scene.tubes[index]
    hole = scene.holes[index] * 1000
    twin = sim.model_for(scene, index)
    twin.set_bimanual_state(a.st.KIN.ready_rad["left"], a.READY, 0.5, 0.5)
    m, d = twin.model, twin.data
    contacts = sim.Contacts(m, index)
    # Separate model, too: the plant changes weld data and contact masks at grasp.
    shadow = sim.model_for(scene, index)
    sweep = sim.Sweep(shadow, scene, index, sim.Contacts(shadow.model, index))
    plan = a.RollingInsertion(tube.pose.xyz * 1000, hole, tube.color, sweep)
    fitter = FastTubeFitter(json.loads(sim.CAL.read_text()), hole, None, color=tube.color)
    rng = np.random.default_rng(seed)
    obj, rack = d.body(f"tube{index}"), d.body("rack")
    pads = [m.geom(f"right_f{i}").id for i in (1, 2)]
    qids = twin._qvel_idx["right"]
    jac = np.empty((6, m.nv))
    hits = np.zeros(5, dtype=int)
    shift = max_j7 = 0.0
    frames, commands = [], []
    next_frame = pending = None

    def step(tick, q, vel, grip, stream):
        nonlocal shift, max_j7, next_frame, pending
        ctrl = stream.buffer.plan
        if tick == a.LIFT:
            touched = {g for pair in d.contact.geom if obj.id in m.geom_bodyid[pair] for g in pair}
            if not set(pads) <= touched:
                raise ValueError("no bilateral grasp")
            m.geom_conaffinity[pads] = 1
            d.eq_active[0] = 1
        if tick == a.SEAT + 55:
            d.eq_active[0] = 0
            m.geom_conaffinity[pads] = 5
        if d.eq_active[0]:
            sim.grip_transform(case, tick, m)
        if next_frame is None and tick > a.LIFT and obj.xpos[2] >= depth.DESK + 0.025:
            next_frame = tick
        if tick == next_frame and ctrl.status == "tracking":
            if ctrl.last is None:
                guess = np.r_[ctrl.path[tick, :3] - a.LEVER - hole, 0, 0, case.yaw]
            else:
                pred = ctrl.predict(tick)
                guess = np.r_[pred.bottom, pred.tilt, pred.yaw]
            world = fitter.vertices @ obj.xmat.reshape(3, 3).T + obj.xpos * 1000
            pending = tick + int(rng.integers(6, 10)), (fitter, world, guess, tick, rng)
            next_frame += case.period if tick < 1200 else 15 if tick < 1450 else 10
            if tick < a.GATE - 40:
                next_frame = min(next_frame, a.GATE - 40)
        if pending and tick == pending[0]:
            stream.submit(pending[1][3], sim.observe, *pending[1])
            pending = None
        weight = a.smooth((tick - a.LIFT - 95) / 180) * (1 - 2 * a.smooth((tick - 1180) / 315))
        weight *= 1 - a.smooth((tick - a.RELEASE) / 210)
        bias = np.zeros(7)
        if weight:
            mj.mj_jacSite(m, d, jac[:3], jac[3:], m.site("right_tcp").id)
            bias = np.linalg.lstsq(
                jac[:, qids], np.r_[weight * np.array(case.bias) / 1000, 0, 0, 0], rcond=None
            )[0]
        twin.command_side("right", q + bias, grip, dq_rad_s=vel)
        d.qfrc_applied[twin._finger_qpos["right"]] = (
            max(0, 0.008 - 0.044 * grip) * 800 if d.eq_active[0] else 0
        )
        for _ in range(6):
            mj.mj_step(m, d)
            hits[:] += np.bincount(contacts.flags(d), minlength=5)
            shift = max(shift, np.linalg.norm(rack.xpos[:2] - scene.rack.xyz[:2]) * 1000)
            max_j7 = max(max_j7, abs(np.degrees(d.qpos[twin._qpos_idx["right"][-1]])))
        if tick % 5 == 0:
            frames.append(d.qpos.copy())
            commands.append(vector(a.st.KIN.ready_rad["left"], 0.5, q, grip))

    link = Loopback(twin, step)
    service = OpenArmSkillService(RealOap1Backend(loopback=link))
    stream = RouteStream(plan)
    import gc

    enabled = gc.isenabled()
    gc.disable()
    try:
        result = service.stream_route_a(stream)
    finally:
        if enabled:
            gc.enable()
        stream.close()
        service.close()
    timings = np.column_stack(
        (np.arange(len(link.stamps)), stream.timings, np.r_[0, np.diff(link.stamps) / 1e6])
    )
    np.savetxt(
        folder / f"ticks_{seed}.csv",
        timings,
        fmt=["%d", "%.6f", "%.6f", "%.6f"],
        delimiter=",",
        header="tick,dispatch_ms,wake_late_ms,pair_interval_ms",
        comments="",
    )
    p = stream.buffer.plan
    if not result["ok"]:
        raise ValueError(
            f"{result}, joins={len(stream.joins)} last={p.last}, costs={stream.costs[-4:]}"
        )
    target = rack.xpos + rack.xmat.reshape(3, 3) @ np.array([0.06 * (index - 1), 0, 0.006])
    error = (obj.xpos - target) * 1000
    radial = np.linalg.norm(error[:2])
    holds = int((np.max(abs(np.diff(p.q[a.LIFT : a.SEAT + 1], axis=0)), axis=1) < 1e-12).sum())
    if not (
        radial < a.LIMITS[tube.color][-1]
        and abs(error[2]) < 1
        and obj.xmat[8] > 0.999
        and shift < 2
        and not hits[[1, 2, 4]].any()
        and max_j7 <= 55
        and not holds
        and not d.warning.number.any()
    ):
        raise ValueError(f"Seat verification failed {error}, {shift}, {hits}, {holds}")
    return (
        frames,
        commands,
        dict(
            seat_xy_mm=radial,
            seat_dz_mm=error[2],
            insert_rack_mm=shift,
            joins=len(stream.joins),
            holds=holds,
            planner_max_ms=max(stream.costs),
            late=stream.late,
            join_errors=np.max(np.array(stream.joins)[:, 1:], axis=0).tolist(),
            max_j7_deg=max_j7,
            **sim.splice_jumps(p.q, p.splices),
        ),
    )


def desk_target(rack, rng):
    from .precision_hover import desk_safe

    frame = Frame(rack.xyz[:2], rack.yaw)
    for _ in range(64):
        point = frame.world(rng.uniform([-0.181, -0.008], [-0.142, 0.022]))
        if desk_safe(point * 1000, rack, landing=True):
            return depth.Pose(*point)
    raise ValueError("No safe rack-relative landing")


def occupied(scene):
    ordered = sorted(scene.tubes, key=lambda t: t.hole or 0)
    if (
        scene.occupancy != (True, True, True)
        or [t.hole for t in ordered] != [1, 2, 3]
        or len({t.color for t in ordered}) != 3
        or any(
            np.linalg.norm(t.pose.xyz[:2] - scene.holes[j, :2]) > 0.004
            for j, t in enumerate(ordered)
        )
    ):
        raise ValueError("Unconfirmed rack occupancy")
    return tuple(ordered)


def task1(args, folder, measured=None):
    seed = 2600 if args.seed is None else args.seed
    rng = np.random.default_rng(seed)
    if measured is None and getattr(args, "scan", None):
        measured = depth.reconstruct(depth.fuse(depth.capture_rs_scene(args.scan)))
    if measured is None:
        # Offline synthetic fixture only.
        rack = sim.CASES[0].scene().rack
        tubes = tuple(
            depth.Tube(depth.Pose(*xyz[:2], depth.DESK + 0.006, np.radians(yaw)), color, j + 1)
            for j, (xyz, color, yaw) in enumerate(
                zip(depth.hole_centers(rack), depth.DIAMETER, (22, 42, 30), strict=True)
            )
        )
    else:
        rack, tubes = measured.rack, occupied(measured)
    for i in range(args.goal):
        index = {"red": 0, "yellow": 1, "both": i % 2}[args.tube or "both"]
        tube = tubes[index]
        scene = depth.Scene(rack, (0.12,) * 3, tubes)
        for _ in range(32):
            target = desk_target(rack, rng)
            try:
                motion = a.st.plan(tube.pose, target, 75, 0.115, 0.05, True)
                break
            except ValueError:
                continue
        else:
            raise ValueError("Resample rack pose")
        frames = []
        v = runner.verify(scene, index, target, motion=motion, refined=True, video_frames=frames)
        if v.final.x < 0.25 or v.peak_rack_xy_m >= 0.002:
            raise ValueError("Extraction outside bounds")
        # Project compliant pad coordinates to rigid jaw slides for shared replay.
        frames = np.array(frames)[:, np.r_[:8, 11, 15:23, 26, 30:58]]
        commands = [
            vector(s.q_left, s.gripper_left, s.q_right, s.gripper_right)
            for s in motion[0].samples[::5]
        ]
        case = replace(
            sim.CASES[5 * index],
            period=19,
            x=v.final.x * 1000,
            y=v.final.y * 1000,
            yaw=np.degrees(v.final.yaw),
        )
        placed = list(tubes)
        placed[index] = depth.Tube(v.final, tube.color)
        desk = depth.Scene(
            v.rack, tuple(0.058 if j == index else 0.12 for j in range(3)), tuple(placed)
        )
        fi, ci, metrics = insert(desk, case, seed + i, folder)
        total_shift = v.peak_rack_xy_m * 1000 + metrics["insert_rack_mm"]
        if total_shift >= 2:
            raise ValueError("Combined rack displacement")
        rack = v.rack
        tubes = tuple(
            replace(t, pose=replace(t.pose, x=xyz[0], y=xyz[1]))
            for t, xyz in zip(tubes, depth.hole_centers(rack), strict=True)
        )
        labels = ["extract"] * len(frames) + ["insert"] * len(fi)
        yield (
            np.vstack([frames, fi]),
            commands + ci,
            labels,
            dict(
                seed=seed + i,
                color=tube.color,
                x_mm=case.x,
                y_mm=case.y,
                rack_bound_mm=total_shift,
                extract_frames=len(frames),
                **metrics,
            ),
        )
