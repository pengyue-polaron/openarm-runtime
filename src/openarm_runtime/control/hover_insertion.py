"""One parked reference and up to three measured corrections inside the same episode."""

import json
import time
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from openarm_runtime.collection import diagnostics

from ..camera_ipc import RawCameraBridgeClient
from . import depth_scene as depth
from . import real2sim_runner as run
from .openarm_model import OpenArmKinematics, PoseSE3
from .tube_alignment import TubeFitter


def correction(pose, observation, hole_mm, travel_mm, *, smooth=False):
    """Rotate about the physical bottom, then apply the damped bottom displacement."""
    tilt = observation.tilt
    if np.linalg.norm(tilt) < 2.5:
        tilt = np.zeros(2)
    rotation = Rotation.from_rotvec([-tilt[0], -tilt[1], 0], degrees=True).as_matrix()
    lever = hole_mm + observation.bottom - 1000 * pose.position
    shift = lever - rotation @ lever
    if smooth:
        # Effective rotation-to-tip response after subtracting commanded translation:
        # Take 3, Take 4, Tier 1 measured 0.535, 0.560, 0.595 of rigid FK.
        shift[:2] = 0.57 * shift[:2] - observation.bottom[:2]
        shift[2] -= np.clip(observation.bottom[2] - 19, 0, 7)
    else:
        shift[:2] -= 0.85 * observation.bottom[:2]
    limit = max(0, min(20, 35 - travel_mm))
    shift[:2] *= min(1, limit / max(np.linalg.norm(shift[:2]), 1e-12))
    return PoseSE3(pose.position + shift * 0.001, rotation @ pose.rotation)


def capture(camera, config, after=0):
    deadline = time.monotonic() + config.max_sample_age_s
    while time.monotonic() < deadline:
        frames = camera.capture(timeout_s=config.max_sample_age_s)
        stamps = [frames[r].metadata.monotonic_ns for r in depth.ROLES]
        now = time.monotonic_ns()
        if (
            min(stamps) > after
            and max(stamps) <= now
            and now - min(stamps) < config.max_sample_age_s * 1e9
            and max(stamps) - min(stamps) < config.max_robot_camera_skew_s * 1e9
        ):
            return {role: frames[role].image for role in depth.ROLES}
    raise TimeoutError("No fresh synchronized five-view frame")


def center_pick(fitter, references, source):
    seed = [*(source.xyz * 1000 - fitter.hole), 0, 0, 25]
    fits = [fitter.fit(images, seed, standing=True) for images in references]
    xyz = (np.median([f.bottom for f in fits], axis=0) + fitter.hole) * 0.001
    if np.linalg.norm(xyz - source.xyz) > depth.DIAMETER["red"] * 0.0005:
        raise ValueError("Red silhouette outside scanned tube")
    # Keep the depth registration yaw. Silhouette yaw can switch square symmetries.
    return replace(source, x=xyz[0], y=xyz[1])


class HoverInsertion:
    def __init__(
        self,
        scene,
        index,
        fitter,
        config,
        directory,
        *,
        grasp_z_m=run.INSERT_GRASP_M,
        extract=False,
        smooth=False,
        clamp_frac=run.CLAMP,
    ):
        self.smooth = smooth
        self.clamp = clamp_frac
        self.trim = None
        self.grasp_z_m = grasp_z_m
        self.extract = extract
        self.scene, self.fitter, self.config, self.directory = scene, fitter, config, directory
        self.kin = OpenArmKinematics()
        # Only fixed props here. Full free-body physics is checked by verify_request.
        fixed = replace(scene, tubes=scene.tubes[:index] + scene.tubes[index + 1 :])
        self.twin = run.MuJoCoSimTwin(scene_xml=run.scene_xml(fixed))
        self.frames = []

    @classmethod
    def parked(cls, request, config, scan):
        data = request["scene"]
        rack = depth.Pose(**data["rack"])
        index = request["index"]
        tubes = tuple(
            depth.Tube(depth.Pose(**t["pose"]), t["color"], t["hole"]) for t in data["tubes"]
        )
        scene = depth.Scene(rack, data["heights"], tubes)
        source = tubes[index]
        if (
            source.color != "red"
            or source.hole is not None
            or scene.occupancy != (False, True, True)
            or {(t.hole, t.color) for t in tubes if t.hole} != {(2, "yellow"), (3, "white")}
        ):
            raise ValueError("Unexpected Task 1 layout")
        with RawCameraBridgeClient(config.system) as camera:
            refs = [capture(camera, config) for _ in range(4)]
        calibration = json.loads((scan / "role_factory_calibration.json").read_text())
        fit = TubeFitter(calibration, scene.holes[0] * 1000, refs)
        pose = center_pick(fit, refs, source.pose)
        # Use the same measured centre for physics, preflight and server dispatch.
        print(
            "Standing red correction mm",
            (pose.xyz - source.pose.xyz) * 1000,
            "rim offsets px",
            fit.offset,
        )
        data["tubes"][index]["pose"].update(x=pose.x, y=pose.y)
        for role, img in refs[0].items():
            diagnostics.rgb(scan / f"rim_{role}.png", img)
        return cls(scene, index, fit, config, scan.parent)

    def prepare(self, verification):
        samples = verification.trajectory.samples
        if verification.hover_end is None or min(p.q_right[6] for p in samples) < np.deg2rad(-55):
            raise ValueError("Missing hover or unsafe wrist")
        self.start = samples[verification.hover_end]
        self.pose = self.kin.forward_kinematics("right", self.start.q_right)
        self.check_props(samples)

    def check_props(self, samples):
        model = self.twin.model
        for s in samples:
            self.twin.set_bimanual_state(s.q_left, s.q_right, s.gripper_left, s.gripper_right)
            for pair in self.twin.data.contact.geom:
                names = [model.body(model.geom_bodyid[g]).name for g in pair]
                if any(n.startswith("xarm_right") for n in names) and any(
                    n == "rack" or n.startswith("tube") for n in names
                ):
                    raise PropCollision(f"Finger path intersects {names}")

    def stroke(self, start, target, opening, speed, *, lead_in=False):
        motion = run.insertion_stroke(self.kin, start, target, opening, speed, lead_in=lead_in)
        self.check_props(motion.samples)
        return motion

    def exit_path(self, start, pose):
        place = pose.position.copy()
        place[2] = depth.DESK + (0 if self.extract else 0.006) + self.grasp_z_m
        if self.trim is not None:
            place[:2] += self.trim
        top = place.copy()
        top[2] = depth.DESK + self.grasp_z_m + (0.131 if self.extract else 0.125)
        low, high = PoseSE3(place, pose.rotation), PoseSE3(top, pose.rotation)
        descent = self.stroke(start, low, self.clamp, 0.50, lead_in=self.trim is not None)
        if self.extract:
            release = self.stroke(descent.samples[-1], low, run.PICK_OPEN, 0.50)
            retract = self.stroke(release.samples[-1], high, run.PICK_OPEN, 0.85)
            return [(low, 0.50, descent), (low, 0.50, release), (high, 0.85, retract)]
        release = self.stroke(descent.samples[-1], low, run.INSERT_RELEASE, 0.50)
        retract = self.stroke(release.samples[-1], high, run.INSERT_RELEASE, 0.85)
        clear = self.stroke(retract.samples[-1], high, run.PICK_OPEN, 0.50)
        return [
            (low, 0.50, descent),
            (low, 0.50, release),
            (high, 0.85, retract),
            (high, 0.50, clear),
        ]

    def send(self, client, target, speed, motion):
        client.state()
        last = motion.samples[-1]
        quat = np.roll(Rotation.from_matrix(target.rotation).as_quat(), 1)
        print(
            "move_eef mm",
            target.position * 1000,
            "quat",
            quat,
            "open",
            last.gripper_right,
            "min J7 deg",
            np.degrees(min(p.q_right[6] for p in motion.samples)),
            flush=True,
        )
        client.call(
            "move_eef",
            side="right",
            linear=True,
            position=target.position.tolist(),
            quat_wxyz=quat.tolist(),
            speed_scale=speed,
            insertion_open_frac=float(last.gripper_right),
            insertion_lead_in=self.trim is not None
            and bool(target.position[2] < self.pose.position[2] - 0.06),
        )
        self.start, self.pose = last, target

    smooth = False
    clamp = run.CLAMP

    def align(self, client, observe):
        travel = 0.0
        for i in range(4):
            obs = observe(i)
            print(
                f"iter={i} bottom_mm={obs.bottom.round(3)} tilt_deg={np.linalg.norm(obs.tilt):.3f} "
                f"roll_pitch_deg={obs.tilt.round(3)} residual_px={obs.residual:.3f}",
                flush=True,
            )
            if obs.aligned or i == 3:
                return obs
            smooth = self.smooth and not self.extract
            if (
                smooth
                and i
                and np.linalg.norm(obs.tilt) < 2.5
                and np.linalg.norm(obs.bottom[:2]) <= 3.5
                and obs.bottom[2] >= 16
            ):
                self.trim = -obs.bottom[:2] * 0.001
                print("Continuous approach trim mm", self.trim * 1000, flush=True)
                return obs
            target = correction(self.pose, obs, self.fitter.hole, travel, smooth=smooth)
            motion = self.stroke(self.start, target, self.clamp, 0.75)
            travel += np.linalg.norm(target.position[:2] - self.pose.position[:2]) * 1000
            self.send(client, target, 0.75, motion)
        raise AssertionError

    def finish(self, client):
        with RawCameraBridgeClient(self.config.system) as camera:
            if self.extract:
                # The bore first becomes visible after extraction. Use it to register
                # the views, then express feedback relative to the desk landing point.
                refs = [capture(camera, self.config) for _ in range(4)]
                calibration = json.loads(
                    (self.directory / "parked/role_factory_calibration.json").read_text()
                )
                self.fitter = TubeFitter(calibration, self.scene.holes[0] * 1000, refs)
                self.fitter.hole = (
                    run.SMOOTH_DROP if self.smooth else run.ROUND_TRIP_DROP
                ).xyz * 1000

            def observe(i):
                after = time.monotonic_ns()
                images = capture(camera, self.config, after)
                self.frames.append(images)
                if self.extract:
                    return self.fitter.fit(images, [0, 0, 30, 0, 0, 25])
                if self.smooth:
                    return self.fitter.fit(images, [0, 0, 30 if i == 0 else 20, 0, 0, 25])
                return self.fitter.fit(images)

            self.align(client, observe)
        for part in self.exit_path(self.start, self.pose):
            self.send(client, *part)
        return client.call("go_ready", speed_scale=0.85)

    def save_images(self):
        prefix = "desk_hover" if self.extract else "hover"
        for i, images in enumerate(self.frames):
            for role, img in images.items():
                diagnostics.rgb(self.directory / f"{prefix}_{i}_{role}.png", img)


class PropCollision(ValueError):
    pass
