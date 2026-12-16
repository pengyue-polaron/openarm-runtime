"""Visual feedback for side insertion, with fresh grip checks between strokes."""

import time
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from ..camera_ipc import RawCameraBridgeClient
from . import depth_scene as d
from . import real2sim_runner as run
from . import side_transfer as side
from . import steep_transfer as steep
from . import wrist_center as wrist
from .openarm_model import PoseSE3
from .precision_hover import AlignmentMiss, PrecisionHover, axis_error, snapshot
from .residual import Episode, Evidence
from .side_clearance import Neighbors


def aligned(color, obs):
    xy, tilt = {"red": (0.5, 0.6), "yellow": (0.35, 0.45)}[color]
    return (
        5 <= obs.bottom[2] <= 8
        and np.linalg.norm(obs.bottom[:2]) <= xy
        and np.linalg.norm(obs.tilt) <= tilt
        and axis_error(obs) < (35 - d.DIAMETER[color]) / 2
    )


def trim(pose, obs, hole):
    # Earlier side-grip takes measured 0.535-0.595 of rigid tip motion.
    # Tilt response at the TPU jaws was about 0.82 of commanded rotation.
    fine = np.linalg.norm(obs.tilt) < 2
    gain = 0.88 if fine else 1.08
    rot = Rotation.from_rotvec([*(-gain * obs.tilt), 0], degrees=True).as_matrix()
    lever = hole + obs.bottom - pose.position * 1000
    delta = 0.57 * (lever - rot @ lever) - obs.bottom + np.array([0, 0, 6.5])
    if fine:
        # TPU settling after a large rotation can reverse small XY corrections.
        delta[:2] *= 0.8
        if 5.6 <= obs.bottom[2] <= 7.5:
            delta[2] = 0
    if np.linalg.norm(delta[:2]) > 20 or abs(delta[2]) > 28 or np.linalg.norm(obs.tilt) > 20:
        raise AlignmentMiss("Implausible correction")
    return PoseSE3(pose.position + delta * 0.001, rot @ pose.rotation)


class Insertion(PrecisionHover):
    def segment(self, target, phase="adjust", speed=0.5, opening=0.05):
        name = ("middle_" if self.middle else "") + phase
        motion = side.stroke(self.start, target, opening, speed, name)
        self.check_path(motion)
        return name, target, speed, motion

    def dispatch(self, client, phase, target, speed, motion):
        self.guard()
        state = client.state()
        if max(abs(state[k]["q_deg"][6]) for k in ("right", "left")) >= 55:
            raise RuntimeError("J7 out of range")
        print(
            phase,
            "TCP mm",
            np.round(1000 * target.position, 3),
            "duration",
            motion.duration_s,
            "open",
            motion.samples[-1].gripper_right,
            flush=True,
        )
        if phase.endswith("clamp"):
            self.loaded = True
        client.call(
            "move_eef",
            side="right",
            linear=True,
            position=target.position.tolist(),
            quat_wxyz=target.quat_wxyz.tolist(),
            speed_scale=speed,
            side_phase=phase,
            insertion_open_frac=float(motion.samples[-1].gripper_right),
        )
        self.start, self.pose = motion.samples[-1], target
        self.phase = phase.removeprefix("middle_")
        if self.phase == "release":
            self.verify_open(client)

    def confirm(self, camera, stage):
        images = self.pick_views(camera, stage)
        if not wrist.held(images["wrist_right"], self.color, self.closed_wrist):
            raise RuntimeError(f"Lost {self.color} grip at {stage}")
        return images

    def pickup(self, client, camera):
        self.pick_pose = self.pose
        parts = list(side.pickup(self.start, self.pose, self.target, self.middle))
        for *_, motion in parts:
            self.check_path(motion)
        before = self.pick_views(camera, "open")
        seed = [*(self.source.xyz * 1000 - self.fitter.hole), 0, 0, np.degrees(self.source.yaw)]

        def displacement(views):
            vis = self.fitter.visible_desk_edges(views, seed)
            fit = self.fitter.fit(views, seed, standing=True, visible=vis)
            return fit.bottom[:2] - seed[:2]

        shift = displacement(before)
        print("Open descent measured XY change mm", shift, flush=True)
        if not wrist.held(before["wrist_right"], self.color) or np.linalg.norm(shift) > 3:
            raise ValueError("Unreliable open descent")
        self.dispatch(client, *parts[0])
        closed = self.pick_views(camera, "closed")
        self.closed_wrist = closed["wrist_right"]
        if not wrist.held(self.closed_wrist, self.color, before["wrist_right"]):
            raise RuntimeError("Lost grasp during clamp")
        print("Clamp measured XY change mm", displacement(closed) - shift, flush=True)
        self.dispatch(client, *parts[1])
        after = self.confirm(camera, "lift25")
        wrist.check_lift(self.fitter, self.source, closed, after)
        for j in range(len(parts) - 2):
            self.dispatch(client, *parts[j + 2])
            stamp = time.monotonic()
            frames = self.confirm(camera, ("lift125", "carry", "approach", "hover")[j])
            if j == 1 and not self.middle and hasattr(self, "residuals"):
                # Re-solve the unexecuted approach from its own exposure.
                q = np.array(client.state()["right"]["q_rad"])
                actual = side.KIN.forward_kinematics("right", q)
                obs = self.fitter.fit(frames, [0, 0, 67, 0, 0, 25], split_handle=True)
                rot = Rotation.from_rotvec([*obs.tilt, 0], degrees=True).as_matrix()
                obj = PoseSE3((self.fitter.hole + obs.bottom) * 0.001, rot)
                episode = Episode(self.residuals.arm("right", self.color), 1.0)
                evidence = Evidence(
                    stamp,
                    time.monotonic(),
                    len(frames.keys() & set(d.ROLES)),
                    obs.residual * 1.5,
                    ambiguous=obs.residual > 1.5 or np.linalg.norm(obs.tilt) > 15,
                )
                if episode.observe(self.start.q_right, self.pose, actual, obj, "carry", evidence):
                    goal = PoseSE3(np.add(self.fitter.hole, [0, 0, 20]) * 0.001, np.eye(3))
                    target = episode.target(goal, self.start.q_right, "approach")
                    if np.linalg.norm(target.position - parts[-1][1].position) > 0.03:
                        raise AlignmentMiss("Excessive early carry correction")
                    parts[-1] = self.segment(target)

    def align_low(self, client, camera):
        gap, yaw = 15, side.YAW
        best = np.inf
        while True:
            obs = self.observe(camera, gap, yaw)
            if not wrist.held(
                snapshot(camera, self.config)["wrist_right"], self.color, self.closed_wrist
            ):
                raise RuntimeError("Lost tube at hover")
            if not 2 < obs.bottom[2] < 40 or obs.residual > 2.5:
                raise AlignmentMiss("Unreliable rim observation")
            if aligned(self.color, obs):
                return obs
            error = max(axis_error(obs), np.linalg.norm(obs.tilt), abs(obs.bottom[2] - 6.5))
            # A small height rebound is recoverable above the rim. Abort on
            # gross divergence while keeping the independent bore gates tight.
            if error > max(3.0, best + 1.5):
                raise AlignmentMiss("Correction diverged")
            best = min(best, error)
            target = trim(self.pose, obs, self.fitter.hole)
            try:
                part = self.segment(target)
            except ValueError as exc:
                raise AlignmentMiss(str(exc)) from exc
            self.dispatch(client, *part)
            gap, yaw = 6.5, obs.yaw

    def exit_parts(self, obs):
        parts = list(side.finish(self.start, self.pose, obs.bottom[2] * 0.001, self.middle))
        for phase, _, _, motion in parts:
            self.check_path(motion)
            self.cad.check(motion.samples, phase, phase.endswith(("entry", "seat")))
        return parts

    def return_to_desk(self, client, camera):
        self.confirm(camera, "recovery")
        top = self.target.xyz + np.array([0, 0, side.HEIGHT + 0.119])
        path = []
        if self.middle:
            path.append((PoseSE3(top - [0, 0, 0.044], side.orientation(27)), "adjust"))
        path.extend(
            [
                (PoseSE3(top, side.orientation(32 if self.middle else side.YAW)), "retract"),
                (
                    PoseSE3(
                        self.pick_pose.position + np.array([0, 0, 0.125]), self.pick_pose.rotation
                    ),
                    "carry",
                ),
                (
                    PoseSE3(
                        self.pick_pose.position + np.array([0, 0, 0.030]), self.pick_pose.rotation
                    ),
                    "adjust",
                ),
            ]
        )
        for j, (pose, phase) in enumerate(path):
            self.dispatch(client, *self.segment(pose, phase))
            self.confirm(camera, f"return{j}")
        self.fitter.hole = self.source.xyz * 1000
        self.label = "return"
        obs = self.desk_align(client, camera)
        return self.set_down(client, camera, obs)

    def set_down(self, client, camera, obs):
        low = PoseSE3(self.pose.position - [0, 0, (obs.bottom[2] - 2) * 0.001], self.pose.rotation)
        self.dispatch(client, *self.segment(low))
        self.confirm(camera, "returned")
        self.dispatch(client, *self.segment(low, "release", opening=0.90))
        high = PoseSE3(low.position + np.array([0, 0, 0.120]), low.rotation)
        self.dispatch(client, *self.segment(high, "retract", opening=0.90))
        return client.call("go_ready", speed_scale=0.85)

    def move(self, client, target, phase="adjust", speed=0.5):
        self.dispatch(client, *self.segment(target, phase, speed))
        self.confirm(self.camera, "desk_adjust")

    def recover(self, client, camera):
        self.guard()
        client.state()
        self.recovering = True
        if self.phase == "release":
            self.verify_open(client)
            return
        if self.phase == "seat":
            # The seated tube is supported. Release narrowly in place.
            for part in self.exit_motion[2:]:
                self.dispatch(client, *part)
            return client.call("go_ready", speed_scale=0.85)
        if self.phase in ("open", "clamp", "lift"):
            if self.phase == "lift":
                target = PoseSE3(
                    self.pick_pose.position + np.array([0, 0, 0.002]), self.pick_pose.rotation
                )
                self.dispatch(client, *self.segment(target, speed=0.35))
            self.dispatch(client, *self.segment(self.pose, "release", opening=0.90))
            top = PoseSE3(self.pose.position + np.array([0, 0, 0.120]), self.pose.rotation)
            self.dispatch(client, *self.segment(top, "retract", opening=0.90))
            return client.call("go_ready", speed_scale=0.85)
        if self.phase == "entry":
            self.confirm(camera, "in_bore")
            part = self.segment(self.pre_entry, "retract", 0.35)
            self.cad.check(part[-1].samples, "withdraw")
            self.dispatch(client, *part)
        if self.label == "return":
            return self.set_down(client, camera, self.desk_align(client, camera))
        return self.return_to_desk(client, camera)

    def finish(self, client):
        with RawCameraBridgeClient(self.config.system) as camera:
            self.camera = camera
            self.pickup(client, camera)
            try:
                obs = self.align_low(client, camera)
                parts = self.exit_parts(obs)
            except ValueError as exc:
                print("No bore entry", exc, flush=True)
                return self.return_to_desk(client, camera)
            print("Measured travel mm", obs.bottom[2] + 52, flush=True)
            self.exit_motion = parts
            self.pre_entry = self.pose
            self.confirm(camera, "pre_entry")
            for phase, target, speed, motion in parts:
                self.dispatch(client, phase, target, speed, motion)
                if phase.endswith(("entry", "seat")):
                    time.sleep(0.12)
                    actual = client.state()["right"]["tcp"]["position"]
                    error = (actual - target.position) * 1000
                    print("Settled TCP error mm", error, flush=True)
                    if np.linalg.norm(error) > 4:
                        if phase.endswith("entry") or np.linalg.norm(error) > 5:
                            raise RuntimeError("Blocked bore")
                        # Final stroke has ended. Never push further. Keep the
                        # recorder running through the same narrow unload.
                        print("Seat tracking residual: release and verify", flush=True)
                    self.confirm(camera, phase)
            result = client.call("go_ready", speed_scale=0.85)
            self.success = True
            return result


def prepare(scene, color, fitter, cfg, directory, guard, *, yaw=side.YAW):
    index = next(i for i, t in enumerate(scene.tubes) if t.color == color)
    hole = steep.HOLES[color]
    req = {
        "scene": asdict(scene),
        "index": index,
        "hole": hole,
        "hover": True,
        "hybrid": True,
        "pinch_tilt_deg": 80.0,
        "azimuth_deg": yaw,
        "grasp_z_m": side.HEIGHT,
        "clamp_frac": 0.05,
    }
    v = run.verify_request(**req)
    ctrl = Insertion(
        scene,
        index,
        fitter,
        cfg,
        directory,
        extract=False,
        grasp_z_m=side.HEIGHT,
        clamp_frac=0.05,
        guard=guard,
    )
    ctrl.middle = hole == 2
    ctrl.azimuth = yaw
    ctrl.target = d.Pose(*scene.holes[hole - 1, :2], d.DESK + 0.006)
    ctrl.prepare(v)
    samples = v.trajectory.samples
    for s in samples:
        report = ctrl.checker.check_state(s.q_left, s.q_right)
        if report.collision:
            raise ValueError(report.detail)
    ctrl.cad = Neighbors(scene, index)
    _, ends = side.plan(ctrl.source, ctrl.target, ctrl.middle, yaw)
    ctrl.cad.visibility(samples[ends["low"]], fitter)
    for a, b in zip(
        ("low", "entry", "seat", "release"), ("entry", "seat", "release", "retract"), strict=True
    ):
        ctrl.cad.check(samples[ends[a] : ends[b] + 1], b, b in ("entry", "seat"))
    q = np.degrees([s.q_right[6] for s in samples])
    print(
        "Verified side",
        color,
        "bilateral lift / XY / rack mm",
        1000 * np.array([v.lift_m, v.error_m, v.peak_rack_xy_m]),
        "J7",
        q.min(),
        q.max(),
        flush=True,
    )
    return req, ctrl
