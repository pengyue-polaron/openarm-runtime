"""Thor peg 2 reset and three-cycle verification using the smooth controller."""

import argparse
import time

import cv2
import numpy as np
import task3_live as live
from task3_feedback import base, desk_fit, reviewed_hang
from task3_smooth import clearance, desk, pickup, reset_strokes

from openarm_runtime.collection.campaign import Ledger

NAME = "task3_r2s2r_live_v1"
ROOT = live.ROOT.parent / NAME
TARGETS = [(310, -110, 0), (326, -94, -12), (311, -110, -4)]


def xyh(obj):
    return [*base(obj)[:2], np.degrees(np.arctan2(*obj.rotation[1::-1, 0]))]


def update_tree(scene, tree):
    scene["tree"] = desk(xyh(tree)[:2], xyh(tree)[2])


def reset(trial, scene, spot):
    mug, _ = trial.observe_hang("start")
    update_tree(scene, trial.tracker.stand(trial.images[f"{trial.index}_start"]))
    trial.row["target"] = spot
    scene["teal"] = desk(spot[:2], spot[2])
    paths = reset_strokes(scene, mug)
    trial.row["reset_gap_mm"] = clearance(paths)
    trial.remove(paths)
    time.sleep(0.55)
    for label in ("desk", "desk_stable"):
        xy = desk_fit(trial.tracker, trial.snap(label), np.asarray(spot, dtype=float))
        if label == "desk":
            first = xy
            time.sleep(0.45)
    trial.row["placed"] = xy.tolist()
    live.require(np.linalg.norm(xy[:2] - first[:2]) < 4, "desk movement")


def needs_turn(scene):
    from task3_grasp import ranked_offsets

    try:
        pickup(scene, split=True)
        return False
    except (ValueError, RuntimeError):
        return not ranked_offsets(scene)


def turn(trial, scene, cfg):
    from task3_reorient import plan_stage

    tr = trial.tracker
    rows = trial.result.setdefault("reorientation", [])
    for first in [True, False] if np.degrees(scene["teal"].yaw) > 24 else [False]:
        trial.a.ready()
        trial.index = "turn" + str(len(rows) + 1)
        src = scene["teal"]
        f = trial.snap("start")
        tree, _ = trial.tree(f)
        update_tree(scene, tree)
        xy = desk_fit(tr, f, src.xyz[:2] * 1000)
        scene["teal"] = desk(xy[:2], xy[2])
        paths, row = plan_stage(scene, first)
        trial.row = row
        row["before"] = xy.tolist()
        rows.append(row)
        print("turn", row, flush=True)
        take = live.Take(
            trial.a.client, cfg, NAME + "_turn", task="Reorient the upright teal mug on the desk."
        )
        with take.record():
            g = trial.close(paths)
            row["grip"] = g
            trial.step("proof", paths["proof"], g)
            origin = scene["teal"]
            tr.origin = live.h.PoseSE3(origin.xyz, origin.rotation)
            obj, tilt = tr.lift(trial.snap("proof"), row["delta"])
            row.update(lift_tilt_deg=float(tilt), lift_mm=float(base(obj)[2]))
            live.require(
                10 < base(obj)[2] < 36 and tilt < 10 and live.held(live.grip(trial.a), g),
                "turn proof",
            )
            trial.step("transfer", paths["transfer"], g)
            trial.snap("above")
            trial.step("lower", paths["lower"], g)
            time.sleep(0.2)
            trial.snap("down")
            trial.release(paths)
        row.update(take.admit({}))
        time.sleep(0.45)
        before = desk_fit(tr, trial.snap("desk"), row["target"])
        time.sleep(0.4)
        xy = desk_fit(tr, trial.snap("stable"), before)
        live.require(np.linalg.norm(xy[:2] - before[:2]) < 4, "unstable placement")
        row["after"] = xy.tolist()
        scene["teal"] = desk(xy[:2], xy[2])
        print("turned", xy, flush=True)
        if first and abs(xy[2] + 6) < 4:
            break


def series(trial, scene, cfg, ledger):
    from task3_smooth import preview

    for n, spot in enumerate(TARGETS, 1):
        trial.index = n
        trial.a.ready()
        trial.row = row = {"cycle": n, "hang": False}
        trial.result["cycles"].append(row)
        f = trial.snap("pick")
        start = time.monotonic()
        tree, _ = trial.tree(f)
        mid = time.monotonic()
        xy = desk_fit(trial.tracker, f, np.asarray(spot, dtype=float))
        row.update(
            tree=xyh(tree),
            desk=xy.tolist(),
            tree_ms=(mid - start) * 1000,
            desk_ms=(time.monotonic() - mid) * 1000,
        )
        update_tree(scene, tree)
        scene["teal"] = desk(xy[:2], xy[2])
        route, paths = pickup(scene, split=True)
        row["pickup_gap_mm"] = clearance(paths)
        preview(route, live.h.aperture(tree, -0.042), tree)
        take = live.Take(trial.a.client, cfg, NAME, task=live.TASK)
        with take.record():
            trial.hang(route, paths)
        time.sleep(1)
        first, _ = trial.observe_hang("post")
        time.sleep(0.65)
        mug, _ = trial.observe_hang("stable")
        live.require(np.linalg.norm(base(first) - base(mug)) < 10, "unsettled mug")
        end_tree, _ = trial.tree(trial.images[f"{n}_stable"])
        row.update(hang=True, shift_mm=float(np.linalg.norm(base(end_tree) - base(tree))))
        row.update(take.admit(row))
        ledger.append(row)
        print("completed", row, flush=True)
        trial.row = {}
        row["reset"] = trial.row
        reset(trial, scene, TARGETS[n % len(TARGETS)])
        trial.a.ready()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["reset", "series"])
    p.add_argument("--live", action="store_true")
    p.add_argument("--session", default="1")
    args = p.parse_args()
    live.idle()
    out = live.OUT = ROOT / (args.mode + args.session)
    out.mkdir(parents=True, exist_ok=True)
    live.require(not (out / "policy.log").exists(), "existing session")
    cfg = live.load_collection_config(live.PROFILE)
    src = live.ROOT / "task3_live_run10"
    scene = live.poses(src)
    tr = live.Tracker(live.RUN / "retry2")
    tr.tree = live.h.PoseSE3(scene["tree"].xyz, scene["tree"].rotation)

    def images(folder, label):
        return {
            k: cv2.imread(str(folder / f"{label}_{k}.jpg"))[:, :, ::-1].copy() for k in tr.views
        }

    tr.set_parked_reference(images(src, "start"))
    live.dp.KIN.ready_rad["left"] = live.LEFT.copy()
    ledger = Ledger(out)
    with live.Scene(cfg, live.plans.REFERENCE, allow_idle_can3_rx_one=True) as sc:
        a = live.Agent(sc, out)
        trial = live.SmoothSeries(a, tr)
        trial.index = 0
        trial.reference = []
        for n, xyz, angles in [
            (2, [375, 48, 44], [-12, -46, 27]),
            (3, [382, 55, 42], [-10, -47, 26]),
        ]:
            folder = ROOT.parent / "task3_smooth_series" / "from_desk" / f"session_{n}"
            for label in ("parked", f"{n}_post"):
                trial.reference.append((xyz, angles, images(folder, label)))
        f = sc.capture()
        tree, _ = trial.tree(f)
        print("tree", xyh(tree), sc.health())
        update_tree(scene, tree)
        if args.mode == "reset":
            mug = reviewed_hang(tr, f, tree, trial.reference)
            for spot in TARGETS:
                scene["teal"] = desk(spot[:2], spot[2])
                print(spot, clearance(reset_strokes(scene, mug)), clearance(pickup(scene)[1]))
        else:
            xy = desk_fit(tr, f, np.asarray(TARGETS[0], dtype=float))
            scene["teal"] = desk(xy[:2], xy[2])
            rotate = needs_turn(scene)
            if rotate:
                from task3_reorient import plan_stage

                prediction = scene.copy()
                for first in [True, False] if xy[2] > 24 else [False]:
                    _, row = plan_stage(prediction, first)
                    x, y, landing_yaw = row["simulation"]["landed"]
                    prediction["teal"] = desk((x, y), landing_yaw)
                print("predicted pickup", clearance(pickup(prediction, split=True)[1]))
            else:
                print("pickup", clearance(pickup(scene, split=True)[1]))
            live.check_recording(cfg, NAME)
        if not args.live:
            return
        policy = live.jaw_config(out)
        trial.jaw.worker.start()
        try:
            a.launch(policy_config=policy)
            live.require("[J8] right jaw PD limit" in a.log.read_text(), "J8 limit inactive")
            a.prepare("right")
            live.require(a.calibrated["right"] >= 92, "jaw opening")
            try:
                if args.mode == "reset":
                    trial.result["reset"] = trial.row
                    reset(trial, scene, TARGETS[0])
                else:
                    if rotate:
                        turn(trial, scene, cfg)
                    series(trial, scene, cfg, ledger)
            except Exception:
                try:
                    trial.snap("interrupted")
                except Exception as camera_error:
                    print("interrupted snapshot failed", camera_error)
                raise
            finally:
                if trial.history:
                    trial.unwind()
        except Exception as exc:
            trial.result["stop"] = str(exc)
            raise
        finally:
            trial.jaw.stage = "park"
            try:
                live.finish_session(a, trial, sc)
            finally:
                trial.jaw.done.set()
                trial.jaw.worker.join()
                trial.save()
    if ledger.clean:
        ledger.export(cfg, NAME, task=live.TASK)


if __name__ == "__main__":
    main()
