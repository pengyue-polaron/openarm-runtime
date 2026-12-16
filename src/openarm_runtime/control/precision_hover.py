"""Live five-view measurement and guarded contact strokes for the steep grasp."""

import time
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from openarm_runtime.collection import diagnostics

from ..camera_ipc import RawCameraBridgeClient
from . import depth_scene as d
from . import real2sim_runner as run
from . import steep_transfer as steep
from . import wrist_center as wrist
from .collision import SceneCollisionChecker
from .hover_insertion import HoverInsertion, PropCollision
from .openarm_model import PoseSE3
from .tube_alignment import Observation

LIMITS = {"red": (0.50, 0.60), "yellow": (0.35, 0.40)}


def axis_error(obs):
    """Maximum radial offset anywhere between the bottom and bore entrance."""
    axis = Rotation.from_rotvec([*obs.tilt, 0], degrees=True).apply([0, 0, 1])
    if axis[2] <= 0:
        return np.inf
    return max(
        np.linalg.norm(obs.bottom[:2]), np.linalg.norm(obs.bottom[:2] + 52 * axis[:2] / axis[2])
    )


def aligned(color, obs):
    radial, tilt = LIMITS[color]
    return bool(
        4 <= obs.bottom[2] <= 6
        and np.linalg.norm(obs.bottom[:2]) <= radial
        and np.linalg.norm(obs.tilt) <= tilt
        and axis_error(obs) < (35 - d.DIAMETER[color]) / 2
    )


def adjust(pose, obs, reference, gap):
    """Straighten about the observed tip, centre the axis and close the vertical gap."""
    tilt = obs.tilt if np.linalg.norm(obs.tilt) > 0.22 else np.zeros(2)
    rot = Rotation.from_rotvec([*-tilt, 0], degrees=True).as_matrix()
    lever = reference + obs.bottom - pose.position * 1000
    shift = lever - rot @ lever - obs.bottom + [0, 0, gap]
    distance = np.linalg.norm(shift[:2])
    if distance > 20:
        # Do not descend during a large trim. Interpolate rotation and translation
        # together, then measure again before computing the rest of the move.
        scale = 18 / distance
        rot = Rotation.from_rotvec([*(-tilt * scale), 0], degrees=True).as_matrix()
        shift[:2] *= scale
        shift[2] = max(0.0, shift[2])
    if abs(shift[2]) > 40:
        raise ValueError("Implausible measured transfer displacement")
    return PoseSE3(pose.position + shift * 0.001, rot @ pose.rotation)


def snapshot(camera, cfg):
    after = time.monotonic_ns()
    while time.monotonic_ns() - after < cfg.max_sample_age_s * 1e9:
        frames = camera.capture(timeout_s=cfg.max_sample_age_s)
        stamps = [frames[k].metadata.monotonic_ns for k in (*d.ROLES, "wrist_right")]
        if (
            min(stamps) > after
            and max(stamps) <= time.monotonic_ns()
            and max(stamps) - min(stamps) < cfg.max_robot_camera_skew_s * 1e9
        ):
            return {k: v.image.copy() for k, v in frames.items()}
    raise TimeoutError("No fresh synchronized views")


def desk_safe(xy_mm, rack, *, landing=False):
    x, y = xy_mm
    local = rack.rotation[:2, :2].T @ (np.asarray(xy_mm) - rack.xyz[:2] * 1000)
    clearance = np.linalg.norm(np.maximum(abs(local) - [87, 32], 0))
    # The rear cloth edge projects near X=212 mm. Reserve space for
    # the base radius and drift before unloading, even inside the pickup box.
    return (250 if landing else 210) <= x <= 305 and -205 <= y <= -95 and clearance >= 55


def desk_tilt(pose, obs, first, extract):
    """Rotate at the TCP. The steep soft grip takes up slack before the tube rotates."""
    angle = np.linalg.norm(obs.tilt)
    if angle <= 4.5:
        return pose
    if extract:
        gain = np.array([2.45, 1.9]) if first else np.array([1.45, 1.38])
        rv = -obs.tilt * gain
        rv *= min(1.0, (29 if first else 13) / np.linalg.norm(rv))
        # Keep the lower edge aloft as the long soft jaws pivot down.
        dz = 0.00055 * np.linalg.norm(rv)
    else:
        rv = -obs.tilt
        dz = 0.0
    rot = Rotation.from_rotvec([*rv, 0], degrees=True).as_matrix()
    return PoseSE3(pose.position + np.array([0, 0, dz]), rot @ pose.rotation)


class AlignmentMiss(ValueError):
    """A held upright tube failed convergence above the bore."""


class PrecisionHover(HoverInsertion):
    def __init__(
        self, scene, index, fitter, config, directory, *, extract, grasp_z_m, clamp_frac, guard
    ):
        super().__init__(
            scene,
            index,
            fitter,
            config,
            directory,
            extract=extract,
            grasp_z_m=grasp_z_m,
            clamp_frac=clamp_frac,
        )
        self.color = scene.tubes[index].color
        self.source = scene.tubes[index].pose
        self.guard = guard
        self.steps = []
        self.checker = SceneCollisionChecker()
        self.label = "drop" if extract else "hover"
        self.success = False
        self.loaded = False
        self.phase = "open"
        self.recovering = False
        self.landing_xy = None

    def observe(self, camera, gap, seed_yaw):
        time.sleep(0.18)
        views = [snapshot(camera, self.config) for _ in range(3)]
        prefix = f"{self.label}_{gap if self.label == 'return' else len(self.steps)}"
        for role, rgb in views[1].items():
            diagnostics.rgb(self.directory / f"{prefix}_{role}.png", rgb)
        try:
            fits = [
                self.fitter.fit(v, [0, 0, gap, 0, 0, seed_yaw], split_handle=True) for v in views
            ]
        except ValueError as exc:
            raise AlignmentMiss("Unreliable silhouette at hover") from exc
        obs = Observation(
            np.median([v.bottom for v in fits], 0),
            np.median([v.tilt for v in fits], 0),
            np.median([v.yaw for v in fits]),
            np.median([v.residual for v in fits]),
        )
        if self.label != "return":
            self.steps.append(obs)
        print(
            prefix,
            "bottom mm",
            obs.bottom.round(3),
            "tilt deg",
            round(np.linalg.norm(obs.tilt), 3),
            "roll pitch",
            obs.tilt.round(3),
            "axis mm",
            round(axis_error(obs), 3),
            "px",
            round(obs.residual, 3),
            flush=True,
        )
        if (
            not np.all(np.isfinite([*obs.bottom, *obs.tilt, obs.residual]))
            or np.linalg.norm(obs.tilt) > 25
            or obs.residual > 4
        ):
            raise AlignmentMiss("Unreliable or lost grasp")
        return obs

    def check_path(self, motion):
        self.check_props(motion.samples)
        for s in motion.samples:
            report = self.checker.check_state(s.q_left, s.q_right)
            if report.collision:
                raise ValueError(report.detail)

    def dispatch(self, client, phase, target, speed, motion):
        self.guard()
        client.state()
        print(
            phase,
            "TCP mm",
            np.round(target.position * 1000, 3),
            "duration",
            motion.duration_s,
            flush=True,
        )
        if phase == "clamp":
            self.loaded = True
        result = client.call(
            "move_eef",
            side="right",
            linear=True,
            position=target.position.tolist(),
            quat_wxyz=target.quat_wxyz.tolist(),
            speed_scale=speed,
            steep_phase=phase,
            insertion_open_frac=float(motion.samples[-1].gripper_right),
        )
        self.start, self.pose = motion.samples[-1], target
        self.phase = phase
        if phase == "release":
            self.verify_open(client)
        if (
            hasattr(self, "camera")
            and hasattr(self, "closed_wrist")
            and self.start.gripper_right == self.clamp
        ):
            fresh = snapshot(self.camera, self.config)
            if not wrist.held(fresh["wrist_right"], self.color, self.closed_wrist):
                raise RuntimeError(f"Lost {self.color} grip after {phase}")
        return result

    def verify_open(self, client):
        state = client.state()["right"]
        print("Release feedback", state["gripper_open_frac"], flush=True)
        if state["gripper_open_frac"] < self.start.gripper_right - 0.14:
            raise RuntimeError("Release not confirmed")
        self.loaded = False

    def move(self, client, target, phase="adjust", speed=0.50):
        motion = steep.stroke(self.start, target, self.start.gripper_right, speed, phase)
        self.check_path(motion)
        self.dispatch(client, phase, target, speed, motion)

    def pick_views(self, camera, stage):
        time.sleep(0.18)
        self.guard()
        views = snapshot(camera, self.config)
        name = "extract" if self.extract else "pick"
        for role, rgb in views.items():
            if role in (*d.ROLES, "wrist_right"):
                diagnostics.rgb(self.directory / f"{name}_{stage}_{role}.png", rgb)
        return views

    def center(self, client, camera):
        for i in range(3):
            views = self.pick_views(camera, f"center{i}")
            m = wrist.measure(views["wrist_right"], self.color)
            print("Center", i, m, "error px/mm", m.offset_px, m.offset_mm, flush=True)
            if (abs(m.offset_mm) <= 1.25 and abs(m.forward_mm) < 3) or i == 2:
                if abs(m.offset_mm) > 3 or abs(m.forward_mm) > 7:
                    raise ValueError("Wrist centering did not converge")
                return
            shift = m.shift(self.pose.rotation)
            self.move(client, PoseSE3(self.pose.position + shift, self.pose.rotation))

    def leave_source(self, client):
        release = steep.stroke(self.start, self.pose, 0.90, 0.5, "release")
        self.check_path(release)
        self.dispatch(client, "release", self.pose, 0.5, release)
        top = self.pose.position.copy()
        top[2] = self.source.z + self.grasp_z_m + 0.125
        self.move(client, PoseSE3(top, self.pose.rotation), "retract")
        client.call("go_ready", speed_scale=0.85)

    def tip_height(self, views):
        z = wrist.fingertip_z_mm(
            self.fitter, views, self.source.xyz[:2] * 1000, self.pose.rotation[:, 1]
        )
        print("Visible finger Z mm", z, "above rim mm", z - 306, flush=True)
        return z

    def open_pick(self, client, camera):
        self.center(client, camera)
        pre = self.pick_views(camera, "clearance")
        nominal = self.source.z + self.grasp_z_m
        target_z = nominal + 0.001 * wrist.clearance_trim_mm(
            self.tip_height(pre) - 12, self.extract
        )
        for i in range(3):
            if target_z > nominal + 0.018:
                raise ValueError("Cannot clear rim within handle grasp")
            xyz = self.pose.position.copy()
            xyz[2] = target_z
            if abs(self.pose.position[2] - target_z) > 0.0001:
                self.move(client, PoseSE3(xyz, self.pose.rotation), "adjust", 0.48)
            views = self.pick_views(camera, "depth" if not i else f"height{i}")
            z = self.tip_height(views)
            trim = wrist.clearance_trim_mm(z, self.extract)
            m = wrist.measure(views["wrist_right"], self.color)
            print("At grasp depth error mm", m.offset_mm, "raise mm", trim, flush=True)
            if not trim and abs(m.offset_mm) <= 3:
                return self.pose
            if abs(m.offset_mm) > 3:
                shift = self.pose.rotation[:, 1] * np.clip(0.85 * m.offset_mm, -18.0, 18.0) * 0.001
                self.move(client, PoseSE3(self.pose.position + shift, self.pose.rotation))
            target_z += trim * 0.001
        raise ValueError("Could not verify gripper clearance and centering")

    def checked_pickup(self, pick):
        height = pick.position[2] - self.source.z
        dest = steep.orientation(self.azimuth if self.extract else 90)
        above = PoseSE3(np.array([*self.target.xyz[:2], pick.position[2] + 0.125]), dest)
        hover = PoseSE3(
            self.target.xyz + np.array([0, 0, height + (0.030 if self.extract else 0.082)]), dest
        )
        parts = list(steep.pickup_path(self.start, pick, above, hover, self.clamp, at_depth=True))
        for *_, motion in parts:
            self.check_path(motion)
        return parts

    def pickup(self, client, camera):
        try:
            pick = self.open_pick(client, camera)
            try:
                parts = self.checked_pickup(pick)
            except PropCollision as exc:
                # In the full rack a +Y wrist trim can put the rear edge of a
                # finger in the next handle's envelope during closing.
                if not self.extract or "tube" not in str(exc):
                    raise
                target = PoseSE3(pick.position - np.array([0, 0.003, 0]), pick.rotation)
                retreat = steep.stroke(self.start, target, 0.90, 0.48, "adjust")
                self.check_path(retreat)
                self.dispatch(client, "adjust", target, 0.48, retreat)
                views = self.pick_views(camera, "clear_neighbor")
                m = wrist.measure(views["wrist_right"], self.color)
                print("After 3 mm neighbor trim", m, "error mm", m.offset_mm, flush=True)
                if (
                    abs(m.offset_mm) > 3
                    or abs(m.forward_mm) > 7
                    or wrist.clearance_trim_mm(self.tip_height(views), True)
                ):
                    raise ValueError("Unsafe corrected extraction") from exc
                pick = self.pose
                parts = self.checked_pickup(pick)
            self.grasp_z_m = pick.position[2] - self.source.z
        except (ValueError, TimeoutError):
            self.move(
                client,
                PoseSE3(self.pose.position + np.array([0, 0, 0.113]), self.pose.rotation),
                "retract",
            )
            client.call("go_ready", speed_scale=0.85)
            raise
        self.pick_pose = pick
        self.dispatch(client, *parts[0])
        try:
            closed = self.pick_views(camera, "closed")
            self.closed_wrist = closed["wrist_right"]
            if not wrist.held(closed["wrist_right"], self.color):
                raise ValueError("Lost tube during closing")
        except (ValueError, TimeoutError):
            self.leave_source(client)
            raise
        self.dispatch(client, *parts[1])
        try:
            after = self.pick_views(camera, "lift25")
            neighbor = None
            if self.extract:
                other = "yellow" if self.color == "red" else "red"
                neighbor = next(t for t in self.scene.tubes if t.color == other)
            wrist.check_lift(self.fitter, self.source, closed, after, neighbor)
        except (ValueError, TimeoutError) as exc:
            if isinstance(exc, (ValueError, TimeoutError)):
                # No lateral travel. Set the supported rack back along the same
                # vertical segment before opening, subject to all motion guards.
                self.move(client, pick)
            self.leave_source(client)
            raise
        self.dispatch(client, *parts[2])
        high = self.pick_views(camera, "lift125")
        if not wrist.held(high["wrist_right"], self.color, closed["wrist_right"]):
            raise ValueError("Lost tube on vertical lift")
        for part in parts[3:]:
            self.dispatch(client, *part)

    def place(self, client, obs, desk):
        gap = 2 if self.recovering else 1
        remaining = (obs.bottom[2] + (-gap if desk else 52)) * 0.001
        print("Measured remaining mm", remaining * 1000, flush=True)
        parts = list(steep.finish_path(self.start, self.pose, remaining, desk))
        for *_, motion in parts:
            self.check_path(motion)
        for part in parts:
            self.dispatch(client, *part)
            if desk:
                self.pick_views(self.camera, "desk_" + part[0])
            if part[0] in ("entry", "seat"):
                # No right FT transducer. Do not push on with a blocked arm.
                time.sleep(0.10)
                actual = np.array(client.state()["right"]["tcp"]["position"])
                print("Settled TCP error mm", np.round((actual - self.pose.position) * 1000, 3))
                if np.linalg.norm(actual - self.pose.position) > 0.004:
                    raise RuntimeError("Unexpected tracking error on entry")
        return client.call("go_ready", speed_scale=0.85)

    def align_low(self, client, camera):
        obs = self.observe(camera, 30, 0)
        travel = 0.0
        best = np.inf
        stalls = 0
        while not aligned(self.color, obs):
            error = max(axis_error(obs), np.linalg.norm(obs.tilt), abs(obs.bottom[2] - 5))
            if error < best - 0.05:
                best, stalls = error, 0
            else:
                stalls += 1
            if stalls >= 3 or obs.bottom[2] < 2 or travel >= 60:
                raise AlignmentMiss("Low hover outside bore tolerance")
            gap = 5 if np.linalg.norm(obs.tilt) < 6 and np.linalg.norm(obs.bottom[:2]) < 10 else 15
            try:
                target = adjust(self.pose, obs, self.fitter.hole, gap)
            except ValueError as exc:
                raise AlignmentMiss(str(exc)) from exc
            if np.linalg.norm(obs.bottom[:2]) > 20:
                gap = obs.bottom[2]
            travel += np.linalg.norm(target.position[:2] - self.pose.position[:2]) * 1000
            if travel > 60:
                raise AlignmentMiss("Correction travel exceeded")
            try:
                motion = steep.stroke(self.start, target, self.clamp, 0.5, "adjust")
                self.check_path(motion)
            except ValueError as exc:
                raise AlignmentMiss(str(exc)) from exc
            self.dispatch(client, "adjust", target, 0.5, motion)
            obs = self.observe(camera, gap, obs.yaw)
        return obs

    def desk_align(self, client, camera):
        obs = self.observe(camera, 30, self.azimuth)
        first = True
        moved = False
        while True:
            xy = self.fitter.hole[:2] + obs.bottom[:2]
            print("Desk base XY mm", xy, "tilt", np.linalg.norm(obs.tilt), flush=True)
            if not desk_safe(xy, self.scene.rack, landing=True):
                if moved:
                    raise AlignmentMiss("Outside clear landing zone after coarse adjustment")
                delta = np.array([268, -160]) - xy
                if np.linalg.norm(delta) > 90:
                    raise AlignmentMiss("Inconsistent desk observation")
                target = PoseSE3(
                    self.pose.position + np.array([*delta, 0]) * 0.001, self.pose.rotation
                )
                moved = True
            elif np.linalg.norm(obs.tilt) <= 4.5:
                self.landing_xy = xy * 0.001
                return obs
            else:
                target = desk_tilt(self.pose, obs, first, self.extract)
                if self.extract:
                    # Reserve a feasible vertical set-down and withdrawal before rotating.
                    for scale in (1.0, 0.8, 0.55, 0.3):
                        rot = Rotation.from_matrix(target.rotation @ self.pose.rotation.T)
                        candidate = PoseSE3(
                            self.pose.position + scale * (target.position - self.pose.position),
                            Rotation.from_rotvec(scale * rot.as_rotvec()).as_matrix()
                            @ self.pose.rotation,
                        )
                        try:
                            part = steep.stroke(self.start, candidate, self.clamp, 0.42, "adjust")
                            exit_path = list(
                                steep.finish_path(
                                    part.samples[-1],
                                    candidate,
                                    np.clip(obs.bottom[2] * 0.001, 0.005, 0.054),
                                    True,
                                )
                            )
                            if max(
                                abs(s.q_right[6])
                                for *_, motion in exit_path
                                for s in motion.samples
                            ) < np.deg2rad(53.5):
                                target = candidate
                                break
                        except ValueError:
                            continue
                    else:
                        # Use the supported recovery height if another rotation
                        # would consume the wrist margin for the straight exit.
                        if np.linalg.norm(obs.tilt) <= 7.0:
                            print("J7 margin: controlled 2 mm recovery", flush=True)
                            self.landing_xy = xy * 0.001
                            self.recovering = True
                            return obs
                        raise AlignmentMiss("Tilt correction lacks J7 margin for vertical exit")
                first = False
            self.move(client, target, speed=0.42)
            obs = self.observe(camera, obs.bottom[2], obs.yaw)

    def recover(self, client, camera):
        """Reacquire a held extraction after a planning or measurement exception."""
        self.guard()
        client.state()
        self.recovering = True
        if self.phase == "release":
            self.verify_open(client)
            return
        if (
            self.phase in ("open", "clamp", "lift")
            and self.pose.position[2] - self.pick_pose.position[2] < 0.06
        ):
            # Still supported by the rack. Do not drive down through a solid rack.
            if self.phase == "lift":
                self.move(client, self.pick_pose)
            return self.leave_source(client)
        views = snapshot(camera, self.config)
        if not wrist.held(views["wrist_right"], self.color, self.closed_wrist):
            raise RuntimeError("Cannot carry without a confirmed grip")
        if self.phase == "lift":
            top = PoseSE3(
                np.array([*self.drop_xy, self.pose.position[2]]), steep.orientation(self.azimuth)
            )
            self.move(client, top, "carry", 0.55)
        if self.phase == "carry":
            high = PoseSE3(
                np.array([*self.drop_xy, d.DESK + self.grasp_z_m + 0.030]), self.pose.rotation
            )
            self.move(client, high)
        self.fitter.hole = np.array([*self.drop_xy, d.DESK]) * 1000
        self.label = "recovery"
        obs = self.desk_align(client, camera)
        return self.place(client, obs, True)

    def wait_for_recovery(self, client):
        """Never replay an uncertain command. Require independent scene review."""
        path = self.directory / "recovery"
        print("Stationary hold for recovery review", path, flush=True)
        while self.loaded:
            self.guard()
            client.state()
            if path.exists():
                action = path.read_text().strip()
                path.unlink()
                if action == "EMPTY":
                    # Only after visual confirmation of a physical drop. No carry.
                    self.loaded = False
                    return
                if action == "REMEASURE":
                    return
            time.sleep(0.5)

    def protected_finish(self, client):
        """Keep a software exception from propagating to station parking with a load."""
        try:
            return self.finish(client)
        except BaseException as error:
            if not self.loaded:
                raise
            print("Loaded recovery", self.phase, repr(error), flush=True)
            while self.loaded:
                try:
                    with RawCameraBridgeClient(self.config.system) as camera:
                        self.camera = camera
                        self.recover(client, camera)
                except Exception as exc:
                    print("Recovery held", self.phase, repr(exc), flush=True)
                    if not self.loaded:
                        raise
                    # No repeated motion commands on transport failures. Hardware
                    # protection and external emergency stop remain authoritative.
                    self.guard()
                    client.state()
                    if not isinstance(exc, TimeoutError):
                        self.wait_for_recovery(client)
                    time.sleep(0.3)
            raise

    def return_to_source(self, client, camera):
        # No contact yet. Unwind the verified carry above the bore, not through it.
        high = self.source.z + self.grasp_z_m + 0.125
        over = self.fitter.hole * 0.001
        over[2] = high
        self.move(client, PoseSE3(over, steep.orientation(90)), "retract")
        top = np.array([*self.pick_pose.position[:2], high])
        self.move(client, PoseSE3(top, steep.orientation(self.azimuth)), "retract", 0.55)
        self.move(client, PoseSE3(top - [0, 0, 0.095], steep.orientation(self.azimuth)))
        self.fitter.hole = self.source.xyz * 1000
        self.fitter.offset[:] = 0
        self.label = "return"
        return self.place(client, self.desk_align(client, camera), True)

    def finish(self, client):
        with RawCameraBridgeClient(self.config.system) as camera:
            self.camera = camera
            self.pickup(client, camera)
            if self.extract:
                self.fitter.hole = np.array([*self.drop_xy, d.DESK]) * 1000
                obs = self.desk_align(client, camera)
            else:
                try:
                    obs = self.align_low(client, camera)
                except AlignmentMiss as exc:
                    self.guard()
                    views = self.pick_views(camera, "abort")
                    if not wrist.held(views["wrist_right"], self.color, self.closed_wrist):
                        raise ValueError("Cannot confirm tube for recovery") from exc
                    print("No entry, returning held tube to desk", exc, flush=True)
                    return self.return_to_source(client, camera)
            result = self.place(client, obs, self.extract)
            self.success = True
            return result


def prepare(
    scene, color, fitter, cfg, directory, guard, *, azimuth, drop=None, height=0.108, clamp=0.05
):
    index = next(i for i, t in enumerate(scene.tubes) if t.color == color)
    request = {
        "scene": asdict(scene),
        "index": index,
        "hole": steep.HOLES[color],
        "hover": True,
        "steep": True,
        "centered": True,
        "extract": drop is not None,
        "azimuth_deg": float(azimuth),
        "grasp_z_m": height,
        "clamp_frac": clamp,
        "pinch_tilt_deg": 35.0,
    }
    if drop is not None:
        request["drop_xy"] = list(drop)
    print("Verifying", request, flush=True)
    v = run.verify_request(**request)
    ctrl = PrecisionHover(
        scene,
        index,
        fitter,
        cfg,
        directory,
        extract=drop is not None,
        grasp_z_m=height,
        clamp_frac=clamp,
        guard=guard,
    )
    ctrl.azimuth = azimuth
    ctrl.target = (
        d.Pose(*drop)
        if drop is not None
        else d.Pose(*scene.holes[steep.HOLES[color] - 1, :2], d.DESK + 0.006)
    )
    ctrl.drop_xy = drop
    ctrl.prepare(v)
    for s in v.trajectory.samples:
        report = ctrl.checker.check_state(s.q_left, s.q_right)
        if report.collision:
            raise ValueError(report.detail)
    q = np.rad2deg([s.q_right[6] for s in v.trajectory.samples])
    print(
        "Verified",
        len(q),
        "bilateral lift / XY / peak rack mm",
        np.round([v.lift_m, v.error_m, v.peak_rack_xy_m], 6) * 1000,
        "J7",
        q.min(),
        q.max(),
        flush=True,
    )
    return request, ctrl
