"""Task 1 rack extraction, measured desk handoff, then a single aligned insertion."""

import json
from dataclasses import asdict, dataclass, replace

import numpy as np
from PIL import Image

from openarm_runtime.collection import diagnostics

from ..camera_ipc import RawCameraBridgeClient
from . import depth_scene as d
from . import real2sim_runner as run
from .collision import SceneCollisionChecker
from .hover_insertion import HoverInsertion, capture, center_pick
from .tube_alignment import TubeFitter


def smooth_insertion_angles():
    return {
        "smooth": True,
        "pinch_tilt_deg": 80.0,
        "azimuth_deg": 25.0,
        "grasp_z_m": 0.092,
        "clamp_frac": 0.03,
    }


def on_desk(scene, index, pose):
    tubes = list(scene.tubes)
    tubes[index] = d.Tube(pose, "red")
    return replace(scene, tubes=tuple(tubes), heights=(0.058, *scene.heights[1:]))


def desk_pose(fitter, images, drop=run.ROUND_TRIP_DROP, *, mask_arm=False):
    # Fit the full axis BEFORE imposing the table plane for precise XY.
    seed = [*(drop.xyz * 1000 - fitter.hole), 0, 0, 25]
    if mask_arm or drop == run.SMOOTH_DROP:
        edges = [fitter.visible_desk_edges(im, seed) for im in images]
        print("Visible desk supports by view", np.sum(edges, axis=2))
        fits = [fitter.fit(im, seed, visible=keep) for im, keep in zip(images, edges, strict=True)]
    else:
        fits = [fitter.fit(im, seed) for im in images]
    angles = np.array([np.linalg.norm(f.tilt) for f in fits])
    bottoms = np.array([f.bottom + fitter.hole for f in fits])
    print("Unconstrained desk XYZ mm", bottoms, "tilts deg", angles, flush=True)
    if not (np.median(angles) <= 12.0 and abs(np.median(bottoms[:, 2]) - 1000 * d.DESK) <= 8.0):
        raise ValueError("Tube not verified upright on desk")
    pose = center_pick(fitter, images, drop)
    return replace(pose, yaw=np.deg2rad(np.median([o.yaw for o in fits])))


@dataclass
class Transfer:
    request: dict
    controller: HoverInsertion
    final: d.Pose

    @classmethod
    def checked(cls, scene, index, config, directory, angles, *, extract=False, fitter=None):
        request = dict(
            scene=asdict(scene), index=index, hole=1, hover=True, extract=extract, **angles
        )
        print("Verifying", json.dumps(request), flush=True)
        result = run.verify_request(**request)
        ctrl = HoverInsertion(
            scene,
            index,
            fitter,
            config,
            directory,
            grasp_z_m=angles["grasp_z_m"],
            extract=extract,
            smooth=angles.get("smooth", False),
            clamp_frac=angles.get("clamp_frac", run.CLAMP),
        )
        ctrl.prepare(result)
        ctrl.exit_path(ctrl.start, ctrl.pose)
        checker = SceneCollisionChecker()
        samples = result.trajectory.samples
        q = np.array([p.q_right for p in samples])
        lo, hi = checker.kinematics.joint_limits("right")
        if not np.all((q >= lo) & (q <= hi)):
            raise ValueError("Joint limit")
        for p in samples:
            rep = checker.check_state(p.q_left, p.q_right)
            if rep.collision:
                raise ValueError(rep.detail)
        print(
            f"Verified bilateral grip and collision checks, {len(q)} samples, "
            f"lift {1000 * result.lift_m:.3f} mm, final XY {1000 * result.error_m:.4f} mm, "
            f"peak rack {1000 * result.peak_rack_xy_m:.4f} mm / {result.peak_rack_tilt_deg:.4f} deg, "
            f"J7 {np.degrees(q[:, 6].min()):.3f} to {np.degrees(q[:, 6].max()):.3f} deg",
            result.final,
            flush=True,
        )
        return cls(request, ctrl, result.final)


@dataclass
class RoundTrip:
    first: Transfer | None
    config: object
    directory: object
    angles: dict
    second: Transfer | None = None

    @classmethod
    def preflight(
        cls, config, directory, calibration, tilt, grasp, *, smooth=False, insert_only=False
    ):
        scan = directory / "parked"
        frames = run.capture_with_handoff(config, calibration)
        run.save_scan(scan, calibration, frames)
        run.check_recording(config, "preflight")
        cloud = d.fuse(frames)
        scene = d.reconstruct(cloud)
        errors = d.overlay(scene, cloud, scan / "fit.png")
        local = (cloud[:, :3] - scene.rack.xyz) @ scene.rack.rotation
        rack = local[
            (abs(local[:, 0]) < 0.095) & (abs(local[:, 1]) < 0.040) & (local[:, 2] < 0.063)
        ]
        rack_errors = np.percentile(d.surface(d.RACK).query(rack)[0] * 1000, [50, 95])
        print(
            "Full scene",
            scene,
            "occupancy",
            scene.occupancy,
            "CAD median/p95 mm",
            errors,
            "rack only",
            rack_errors,
            flush=True,
        )
        if not (errors[0] < 4 and rack_errors[0] < 4):
            raise ValueError("Unexpected rack fit")
        if insert_only:
            if (
                not smooth
                or scene.occupancy != (False, True, True)
                or sorted((t.color, t.hole) for t in scene.tubes)
                != [("red", None), ("white", 3), ("yellow", 2)]
            ):
                raise ValueError("Expected empty bore 1 and red tube on desk")
            index = next(i for i, t in enumerate(scene.tubes) if t.color == "red")
            with RawCameraBridgeClient(config.system) as camera:
                refs = [capture(camera, config) for _ in range(4)]
            fit = TubeFitter(
                json.loads((scan / "role_factory_calibration.json").read_text()),
                scene.holes[0] * 1000,
                refs,
            )
            pick = desk_pose(fit, refs, scene.tubes[index].pose, mask_arm=True)
            if np.linalg.norm(scene.tubes[index].pose.xyz - pick.xyz) > d.DIAMETER["red"] * 0.0005:
                raise ValueError("RGB and depth disagree on desk tube")
            for role, image in refs[0].items():
                diagnostics.rgb(scan / f"rim_{role}.png", image)
            angles = smooth_insertion_angles()
            second = Transfer.checked(
                on_desk(scene, index, pick), index, config, directory, angles, fitter=fit
            )
            print("Verified request", json.dumps(second.request), flush=True)
            return cls(None, config, directory, angles, second)
        if not (
            scene.occupancy == (True, True, True)
            and sorted((t.color, t.hole) for t in scene.tubes)
            == [("red", 1), ("white", 3), ("yellow", 2)]
        ):
            raise ValueError("Unexpected rack fit or contents")
        # Check the actual drop area for unmodelled tabletop objects.
        drop = run.SMOOTH_DROP if smooth else run.ROUND_TRIP_DROP
        near = cloud[np.linalg.norm(cloud[:, :2] - drop.xyz[:2], axis=1) < 0.04]
        if np.count_nonzero(near[:, 2] > d.DESK + 0.015) > 10:
            raise ValueError("Desk landing area occupied")
        index = next(i for i, t in enumerate(scene.tubes) if t.hole == 1)
        if smooth:
            fit = TubeFitter(
                json.loads((scan / "role_factory_calibration.json").read_text()),
                scene.holes[0] * 1000,
                None,
            )
            with RawCameraBridgeClient(config.system) as camera:
                xy, yaw = fit.seated_handle(capture(camera, config))
            tubes = list(scene.tubes)
            red = tubes[index]
            pose = replace(
                red.pose,
                x=red.pose.x + xy[0] * 0.001,
                y=red.pose.y + xy[1] * 0.001,
                yaw=np.deg2rad(yaw),
            )
            tubes[index] = replace(red, pose=pose)
            scene = replace(scene, tubes=tuple(tubes))
            # The lowest azimuth is limited by the pedestal. Keep extraction
            # gentle and use the slightly firmer grip only on the free tube.
            common = {"smooth": True, "pinch_tilt_deg": 80.0}
            first_angles = {
                **common,
                "azimuth_deg": float(np.clip(yaw, 22, 25)),
                "grasp_z_m": 0.094,
                "clamp_frac": run.CLAMP,
            }
            first = Transfer.checked(scene, index, config, directory, first_angles, extract=True)
            angles = smooth_insertion_angles()
            Transfer.checked(on_desk(scene, index, first.final), index, config, directory, angles)
            return cls(first, config, directory, angles)
        choices = [(tilt, grasp)]
        if (tilt, grasp) == (80, 0.096):
            choices.extend([(65, 0.096), (80, 0.102)])
        for angle, height in choices:
            angles = {"pinch_tilt_deg": angle, "grasp_z_m": height}
            try:
                first = Transfer.checked(scene, index, config, directory, angles, extract=True)
                Transfer.checked(
                    on_desk(scene, index, first.final), index, config, directory, angles
                )
            except ValueError as exc:
                print("Rejected in preflight", angles, exc, flush=True)
                continue
            return cls(first, config, directory, angles)
        raise ValueError("No verified round trip")

    def measure(self):
        with RawCameraBridgeClient(self.config.system) as camera:
            refs = [capture(camera, self.config) for _ in range(4)]
        scan = self.directory / "parked"
        for role, image in refs[0].items():
            diagnostics.rgb(scan / f"rim_{role}.png", image)
        scene = self.first.controller.scene
        index = self.first.request["index"]
        calibration = json.loads((scan / "role_factory_calibration.json").read_text())
        fit = TubeFitter(calibration, scene.holes[0] * 1000, refs)
        smooth = self.angles.get("smooth", False)
        if smooth:
            before = {
                role: np.asarray(Image.open(self.directory / f"pre_{role}.png")) for role in d.ROLES
            }
            shift = fit.rack_shift(scene.rack, before, refs[0])
            print("Extraction rack shift XY / norm mm", shift, np.linalg.norm(shift), flush=True)
            # Register the new empty rim from these same views. Keep the optical
            # reference consistent with any translation of the model.
            if np.linalg.norm(shift) > 1.5:

                def translated(p):
                    return replace(p, x=p.x + shift[0] * 0.001, y=p.y + shift[1] * 0.001)

                scene = replace(
                    scene,
                    rack=translated(scene.rack),
                    tubes=tuple(replace(t, pose=translated(t.pose)) for t in scene.tubes),
                )
                fit = TubeFitter(calibration, scene.holes[0] * 1000, refs)
        pick = desk_pose(fit, refs, run.SMOOTH_DROP if smooth else run.ROUND_TRIP_DROP)
        print("Standing red", pick, "rim offsets px", fit.offset, flush=True)
        self.second = Transfer.checked(
            on_desk(scene, index, pick), index, self.config, self.directory, self.angles, fitter=fit
        )
        print("Verified request", json.dumps(self.second.request), flush=True)
        return self.second

    def save_images(self):
        if self.first:
            self.first.controller.save_images()
        if self.second:
            self.second.controller.save_images()
