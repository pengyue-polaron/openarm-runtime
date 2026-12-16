"""Thor-side hybrid campaign. Review each seated result before advancing."""

import argparse
import csv
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import task1_take3 as station
from PIL import Image
from task1_take3 import require

from openarm_runtime.camera_ipc import RawCameraBridgeClient
from openarm_runtime.collection import diagnostics
from openarm_runtime.control import depth_scene as d
from openarm_runtime.control import hybrid
from openarm_runtime.control import real2sim_runner as run
from openarm_runtime.control.precision_hover import desk_safe, prepare, snapshot
from openarm_runtime.control.steep_transfer import HOLES, SPOTS
from openarm_runtime.control.tube_alignment import TubeFitter
from openarm_runtime.control.tube_roundtrip import desk_pose


def photos(cfg, path, prefix):
    with RawCameraBridgeClient(cfg.system) as cam:
        refs = [snapshot(cam, cfg) for _ in range(3)]
    for role, im in refs[1].items():
        diagnostics.rgb(path / f"{prefix}_{role}.png", im)
    return refs


def reviewed(path, guard=None):
    # Decisions are external to the motor owner. Negative decisions always park.
    print("Review", path, flush=True)
    while not path.is_file():
        if guard:
            guard()
        time.sleep(1)
    return path.read_text().strip() == "PASS"


def update(scene, index, tube, shift):
    def move(p):
        return replace(p, x=p.x + shift[0] * 0.001, y=p.y + shift[1] * 0.001)

    tubes = list(scene.tubes)
    heights = list(scene.heights)
    hole = HOLES[tube.color]
    heights[hole - 1] = 0.120 if tube.hole else 0.058
    tubes[index] = tube
    return d.Scene(
        move(scene.rack),
        tuple(heights),
        tuple(replace(t, pose=move(t.pose)) if t.hole else t for t in tubes),
    )


def save_alignment(path, steps):
    if steps:
        np.savetxt(
            path,
            [
                [i, *o.bottom, *o.tilt, np.linalg.norm(o.tilt), o.residual]
                for i, o in enumerate(steps)
            ],
            delimiter=",",
            header="iter,x_mm,y_mm,z_mm,roll_deg,pitch_deg,tilt_deg,residual_px",
            comments="",
        )


class Campaign:
    def __init__(self, cfg, folder):
        self.cfg, self.root = cfg, folder
        self.guard = None
        self.last = None
        self.score = folder / "cycles.csv"

    def preflight(self):
        cfg = self.cfg
        station.check_idle(cfg)
        scanner = Path.home() / "scans/table_20261215/role_factory_calibration.json"
        scan = self.root / "parked"
        if scan.exists():
            require(not (self.root / "policy.log").exists(), "Already dispatched")
            frames = d.capture_rs_scene(scan)
        else:
            frames = run.capture_with_handoff(cfg, scanner)
            run.save_scan(scan, scanner, frames)
        run.check_recording(cfg, "preflight")
        self.cal = json.loads((scan / "role_factory_calibration.json").read_text())
        self.cloud = d.fuse(frames)
        self.scene = scene = d.reconstruct(self.cloud)
        errors = d.overlay(scene, self.cloud, scan / "fit.png")
        local = (self.cloud[:, :3] - scene.rack.xyz) @ scene.rack.rotation
        rack = local[(abs(local[:, 0]) < 0.095) & (abs(local[:, 1]) < 0.04) & (local[:, 2] < 0.063)]
        err = np.median(d.surface(d.RACK).query(rack)[0]) * 1000
        print("Scan", scene, scene.occupancy, "CAD mm", errors, "rack", err)
        self.desk_start = scene.occupancy == (False, True, True)
        require(
            errors[0] < 4
            and err < 4
            and (self.desk_start or scene.occupancy == (True, True, True))
            and {(t.color, t.hole) for t in scene.tubes}
            == {("red", None if self.desk_start else 1), ("yellow", 2), ("white", 3)},
            "Unexpected tabletop",
        )
        have_reference = (self.root / "pre_agent.png").exists()
        refs = photos(cfg, self.root, "recheck" if have_reference else "pre")
        self.references = refs[1].copy()
        for role in d.ROLES:
            old = self.root / f"pre_{role}.png"
            if have_reference:
                self.references[role] = np.asarray(Image.open(old))
        yellow = TubeFitter(self.cal, scene.holes[1] * 1000, None, color="yellow")
        yellow.seated_handle(refs[1])
        if self.desk_start:
            self.first = self.inbound("red", 1, refs)
            self.original = scene.tubes[self.first[0]["index"]].pose.xyz[:2]
            print("PARKED PREFLIGHT PASS", flush=True)
            return
        self.first = self.plan_outbound("red", 1, SPOTS[0], refs[1])
        req, ctrl = self.first
        predicted = update(
            ctrl.scene,
            req["index"],
            d.Tube(d.Pose(*SPOTS[0], yaw=np.deg2rad(75)), "red"),
            np.zeros(2),
        )
        hybrid.prepare(predicted, "red", ctrl.fitter, cfg, ctrl.directory, None)
        print("PARKED PREFLIGHT PASS", flush=True)

    def inbound(self, color, number, refs):
        path = self.root / f"{color}{number}"
        path.mkdir(exist_ok=True)
        index = next(i for i, t in enumerate(self.scene.tubes) if t.color == color)
        tube = self.scene.tubes[index]
        fit = TubeFitter(self.cal, self.scene.holes[HOLES[color] - 1] * 1000, refs, color=color)
        pick = desk_pose(fit, refs, tube.pose, mask_arm=True)
        require(desk_safe(pick.xyz[:2] * 1000, self.scene.rack), "Outside open desk zone")
        self.scene = update(self.scene, index, replace(tube, pose=pick), np.zeros(2))
        yaw = np.rad2deg(pick.yaw) % 90
        print("Measured desk pose", pick, "yaw deg", yaw, "offsets", fit.offset)
        for k, v in refs[1].items():
            diagnostics.rgb(path / f"pre_{k}.png", v)
        return self.side_plan(color, fit, path)

    def side_plan(self, color, fit, path):
        for yaw in (25.0,) if color == "yellow" else (25.0, 23.0, 27.0, 30.0):
            try:
                return hybrid.prepare(self.scene, color, fit, self.cfg, path, self.guard, yaw=yaw)
            except ValueError as exc:
                print("Rejected side simulation", yaw, exc, flush=True)
        raise ValueError("No verified side insertion")

    def plan_outbound(self, color, number, drop, before):
        path = self.root / f"{color}{number}"
        path.mkdir(exist_ok=True)
        scene = self.scene
        hole = HOLES[color]
        index = next(i for i, t in enumerate(scene.tubes) if t.color == color)
        fit = TubeFitter(self.cal, scene.holes[hole - 1] * 1000, None, color=color)
        offset, yaw = fit.seated_handle(before)
        tube = scene.tubes[index]
        p = replace(
            tube.pose,
            x=tube.pose.x + offset[0] * 0.001,
            y=tube.pose.y + offset[1] * 0.001,
            yaw=np.radians(yaw),
        )
        scene = update(scene, index, replace(tube, pose=p), np.zeros(2))
        # The steep grip suspends the base 30-50 mm outboard of the TCP.
        # Check the open landing area, including the observed displacement.
        landing = np.array(drop) - [0, 0.035]
        require(
            desk_safe(landing * 1000, scene.rack, landing=True), "Planned base outside clear desk"
        )
        near = self.cloud[np.linalg.norm(self.cloud[:, :2] - landing, axis=1) < 0.04]
        obstacles = near[near[:, 2] > d.DESK + 0.015]
        if self.desk_start:
            obstacles = obstacles[np.linalg.norm(obstacles[:, :2] - self.original, axis=1) > 0.031]
        require(len(obstacles) < 10, "Occupied landing area")
        height = 0.115
        req, ctrl = prepare(
            scene, color, fit, self.cfg, path, self.guard, azimuth=75, drop=drop, height=height
        )
        return req, ctrl

    def outbound(self, client, color, number, drop, ready):
        require(ready(), "Not ready for extraction")
        path = self.root / f"{color}{number}"
        path.mkdir(exist_ok=True)
        before = photos(self.cfg, path, "full")[1]
        if not self.desk_start and color == "red" and number == 1:
            req, ctrl = self.first
        else:
            req, ctrl = self.plan_outbound(color, number, drop, before)
        ctrl.guard = self.guard
        fit, scene, index = ctrl.fitter, ctrl.scene, req["index"]

        self.guard()
        try:
            run.execute_transfer(client, req, alignment=ctrl)
        finally:
            save_alignment(path / "extraction.csv", ctrl.steps)
        require(ready(), "Not ready after extraction")
        self.guard()
        refs = photos(self.cfg, path, "desk")
        shift = fit.rack_shift(scene.rack, before, refs[1])
        self.extraction_shift = np.linalg.norm(shift)
        print("Extraction rack shift mm", shift, np.linalg.norm(shift))
        self.scene = update(scene, index, d.Tube(d.Pose(*ctrl.landing_xy), color), shift)
        return self.inbound(color, number, refs)

    def insert(self, client, color, number, transfer, ready):
        # A corner grasp can rotate the square handle flat against the jaws
        # without raising it. Confirm the upright tube anew after unloading.
        try:
            return self.record_insertion(client, color, number, transfer, ready)
        except ValueError as exc:
            ctrl = transfer[1]
            if str(exc) != "Unconfirmed grasp at 25 mm" or ctrl.loaded or not ready():
                raise
            self.guard()
            print("Reacquiring after supported grip miss", color, number, flush=True)
            folder = ctrl.directory / "grip_miss"
            folder.mkdir()
            for item in ctrl.directory.glob("pick_*.png"):
                item.rename(folder / item.name)
            refs = photos(self.cfg, folder, "returned")
            new = self.inbound(color, number, refs)
            return self.record_insertion(client, color, number, new, ready, suffix="_retry")

    def record_insertion(self, client, color, number, transfer, ready, suffix=""):
        req, ctrl = transfer
        ctrl.guard = self.guard
        require(ready(), "Not ready for insertion")
        self.guard()
        name = f"{self.root.name}_{color}{number}{suffix}"
        path = ctrl.directory
        before = photos(self.cfg, path, "start")[1]
        print("Verified request", json.dumps(req))
        try:
            _, self.last = run.execute_transfer(
                client,
                req,
                config=self.cfg,
                experiment=name,
                task=f"insert {color} tube into hole {HOLES[color]}",
                defer_export=True,
                alignment=ctrl,
            )
        finally:
            save_alignment(path / "alignment.csv", ctrl.steps)
        require(ready(), "Return to READY failed")
        self.guard()
        after = photos(self.cfg, path, "post")[1]
        fit = ctrl.fitter
        shift = fit.rack_shift(self.scene.rack, before, after)
        dist = np.linalg.norm(shift)
        print("Insertion rack shift mm", shift, dist, "raw", self.last)
        if not ctrl.success:
            raise ValueError("Returned to desk before entry")
        offset, yaw = fit.seated_handle(after)
        print("Visible handle offset", offset)
        seated = reviewed(path / "outcome", self.guard)
        (path / "experiment").write_text(name)
        station.NAME = name
        synced = True
        try:
            station.validate_episode(self.cfg, self.last)
        except RuntimeError as exc:
            print("Recording rejected", exc)
            synced = False
        ok = seated and dist < 2 and synced
        first, last = ctrl.steps[0], ctrl.steps[-1]
        with self.score.open("a") as f:
            csv.writer(f).writerow(
                [
                    number,
                    color,
                    *np.round(ctrl.source.xyz[:2] * 1000, 2),
                    np.linalg.norm(first.tilt),
                    len(ctrl.steps) - 1,
                    np.linalg.norm(last.bottom[:2]),
                    np.linalg.norm(last.tilt),
                    dist,
                    int(ok),
                    self.extraction_shift,
                ]
            )
        if seated:
            hole = HOLES[color]
            pose = d.Pose(*self.scene.holes[hole - 1, :2], 0.254, np.radians(yaw))
            self.scene = update(self.scene, req["index"], d.Tube(pose, color, hole), shift)
        self.seated = seated
        return ok

    def run(self, client, ready, guard):
        self.guard = guard
        self.score.write_text(
            "cycle,tube,desk_x_mm,desk_y_mm,init_tilt_deg,align_iters,final_err_mm,final_tilt_deg,rack_shift_mm,outcome,extraction_shift_mm\n"
        )
        if self.desk_start:
            self.extraction_shift = None
            if not self.insert(client, "red", 1, self.first, ready):
                return self.last
        reds = []
        for color, spots in (("red", SPOTS), ("yellow", SPOTS[:3])):
            if color == "yellow":
                if not (sum(reds) >= 4 or any(all(reds[j : j + 3]) for j in range(len(reds) - 2))):
                    print("Red threshold not met")
                    break
                # Re-evaluate the current neighbors before touching Yellow.
                index = next(i for i, t in enumerate(self.scene.tubes) if t.color == color)
                predicted = update(
                    self.scene,
                    index,
                    d.Tube(d.Pose(*spots[0], yaw=np.radians(25)), color),
                    np.zeros(2),
                )
                fit = TubeFitter(self.cal, predicted.holes[1] * 1000, None, color=color)
                hybrid.prepare(predicted, color, fit, self.cfg, self.root, self.guard)

            for number, drop in enumerate(spots, 2 if color == "red" and self.desk_start else 1):
                self.extraction_shift = None
                try:
                    transfer = self.outbound(client, color, number, drop, ready)
                    ok = self.insert(client, color, number, transfer, ready)
                    if color == "red":
                        reds.append(ok)
                    if not self.seated:
                        return self.last
                except Exception:
                    with self.score.open("a") as f:
                        csv.writer(f).writerow(
                            [number, color, "", "", "", "", "", "", "", 0, self.extraction_shift]
                        )
                    raise
        return self.last


def export_successes(cfg):
    """Only reviewed, synchronized, seated insertions qualify for a per-take dataset."""
    root = station.ROOT
    with (root / "cycles.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["outcome"] != "1":
            continue
        color = row["tube"]
        require(color in HOLES and int(row["cycle"]) > 0, "Unexpected cycle")
        ident = f"{color}{int(row['cycle'])}"
        folder = root / ident
        require(
            (folder / "outcome").read_text().strip() == "PASS" and float(row["rack_shift_mm"]) < 2,
            "Unverified insertion",
        )
        station.NAME = (folder / "experiment").read_text().strip()
        station.export_reviewed(cfg, render_prefix=folder / station.NAME)


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="task1_hybrid2")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute-real", action="store_true")
    action.add_argument("--export-reviewed-success", action="store_true")
    args = parser.parse_args()
    if args.execute_real:
        require(os.environ.get("OPENARM_NO_SUDO") == "1", "No-sudo environment required")
    require(args.name.isidentifier(), "Invalid experiment name")
    station.ROOT = Path.home() / "scans" / args.name
    station.NAME = args.name + "_red1"
    cfg = station.load_collection_config(station.PROFILE)
    if args.export_reviewed_success:
        export_successes(cfg)
        return
    require(not (station.ROOT / "go").exists(), "Previous decision already present")
    campaign = Campaign(cfg, station.ROOT)
    campaign.preflight()
    if args.execute_real and reviewed(station.ROOT / "go"):
        fresh = photos(cfg, station.ROOT, "start")[1]
        for role in d.ROLES:
            delta = np.abs(fresh[role].astype(float) - campaign.references[role]).mean(2)[
                220:370, 175:460
            ]
            require(delta.mean() < 7 and np.mean(delta > 40) < 0.01, "Table changed after scan")
        station.live(cfg, None, campaign=campaign.run)


if __name__ == "__main__":
    main()
