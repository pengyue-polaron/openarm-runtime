"""Offline replay of the Run 6 measurements. No controller or camera service."""

import argparse
import ast
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from task3_feedback import Tracker, aligned, chart, pose
from task3_motion import LEFT, READY, Plan, Route, actual, check_clearance, dp, h, poses, sim
from task3_preflight import Pose

RUN = Path("../g3vla-workspace/real_robot/scans/task3_live/task3_live_run6")
OUT = Path("outputs/task3_run6_fix")
CHECKER = dp.SceneCollisionChecker(dp.KIN)


def recorded(scene):
    """The JPEGs are lossy. Prefer the scored online poses over refitting their edges."""
    tracker = Tracker(RUN.parent / "task3_live_run4/retry2")
    route = Route(Plan(), scene, 0.36)
    route.elbow_out = 0
    route.pickup()
    tracker.tree = route.tree()

    def frames(label):
        return {
            k: cv2.imread(str(RUN / f"{label}_{k}.jpg"))[:, :, ::-1].copy() for k in tracker.views
        }

    tracker.ref = frames("start")
    log = (RUN / "session.log").read_text().splitlines()
    rows = [
        ast.literal_eval(line.split("deg] ")[1].split(" edge px")[0])[0]
        for line in log
        if line.startswith("hover five-view")
    ]
    for i, (_, xyz, angles) in enumerate(rows):
        tree = tracker.stand(frames(f"hover{i}"))
        obj = pose(xyz, Rotation.from_euler("xyz", angles, degrees=True).as_matrix())
        if i == 0:
            route.move("align", h.correct(route.pose, obj, h.aperture(tree, -0.042)), 1)
    metrics = json.loads((RUN / "result.json").read_text())["alignment"]
    np.testing.assert_allclose(chart(obj, tree), metrics, atol=0.25)
    # Reconstruct the logged aperture coordinates using the observed radial direction.
    axis = tree.rotation @ h.AXIS
    d = h.apply(obj, h.CENTER) - h.apply(tree, h.TIP)
    perp = d - axis * (axis @ d)
    n = obj.rotation[:, 1]
    R = (
        Rotation.from_rotvec(
            np.cross(axis, n)
            / np.linalg.norm(np.cross(axis, n))
            * np.radians(metrics[2] - chart(obj, tree)[2])
        ).as_matrix()
        @ obj.rotation
    )
    center = h.apply(tree, h.TIP) + 0.001 * (
        axis * metrics[0] + perp / np.linalg.norm(perp) * metrics[1]
    )
    obj = h.PoseSE3(center - R @ h.CENTER, R)
    np.testing.assert_allclose(chart(obj, tree), metrics, atol=1e-8)
    # Infer the effective loaded TCP error from the stopped hand and mug poses.
    wrist = obj.rotation @ route.palm
    delta = (h.apply(obj, route.offset) - route.pose.position) * 1000 - dp.BASE - wrist @ dp.TOOL
    rv = np.degrees(Rotation.from_matrix(wrist @ route.pose.rotation.T).as_rotvec())
    stress = sim.Stress(
        -delta[2],
        *delta[:2],
        np.linalg.norm(rv[:2]),
        np.degrees(np.arctan2(rv[1], rv[0])),
        0.85,
        45,
        yaw_deg=rv[2],
    )
    return route, tree, obj, stress


def gap(q):
    return min(CHECKER.forearm_torso_gap("right", j) for j in q) * 1000


def original(route):
    r = deepcopy(route)
    tree = r.tree()
    r.move("thread", h.shift(r.pose, tree.rotation @ h.AXIS * 0.048))
    r.move(
        "level", h.correct(r.pose, h.aperture(tree, 0.006), h.aperture(tree, 0.006, np.eye(3))), 0.9
    )
    r.move("advance", h.shift(r.pose, tree.rotation @ h.AXIS * 0.014))
    r.move("lower", h.shift(r.pose, -h.Z * 0.0235), 0.8)
    r.move("release", opening=1.0)
    r.loaded = False
    r.move("retract", h.shift(r.pose, r.retreat))
    r.move("ready", sec=1.8, ready=True, level=0.0)
    return {k: gap([s.q_right for s in t.samples]) for k, t in r.p.paths[-7:]}


def case(i):
    scene = poses(RUN)
    if i > 0:
        rng = np.random.default_rng(61216 + i)
        for name, src in scene.items():
            x, y, a = rng.uniform(-1, 1, 3)
            scene[name] = Pose(
                src.x + 0.004 * x, src.y + 0.004 * y, yaw=src.yaw + np.radians(a * 1.5)
            )
    stress = sim.Stress(
        [15, 20, 25][(i - 1) % 3] if i else 20, 0, 0, 15 * (-1) ** i if i else 0, 90, 0.85, 45
    )
    return scene, stress


def run(i, video=False):
    scene, stress = case(i)
    stats = {"case": i, "gap": {}}
    if i == -1:
        r, tree, obj, stress = recorded(scene)
        stats["original"] = original(r)
        stats["recorded"] = chart(obj, tree).tolist()
    else:
        r = Route(Plan(), scene, 0.36)
        r.pickup()
        tree = r.tree()
    p = sim.Plant(scene, stress, visual=actual, replay=video)
    p.t.set_bimanual_state(LEFT, READY, 0.5, 1)
    p.recording = True

    def measurement():
        return h.PoseSE3(p.mug.xpos.copy(), p.mug.xmat.reshape(3, 3).copy())

    def play(k, path):
        ss = path.samples[1:]
        q = np.array([s.q_right for s in ss])
        stats["gap"][k] = min(stats["gap"].get(k, 1e3), gap(q))
        if k in ("approach", "standoff", "slide", "close", "proof lift", "lift", "carry"):
            check_clearance(q + dp.BIAS)
        p.execute(
            k,
            q + dp.BIAS,
            np.array([s.dq_right for s in ss]),
            np.array([s.gripper_right for s in ss]),
            int(
                k
                in (
                    "lift",
                    "carry",
                    "align",
                    "thread",
                    "level",
                    "advance",
                    "lower",
                    "release",
                    "retract",
                    "exit",
                )
            ),
            require_grip=k
            in ("proof lift", "lift", "carry", "align", "thread", "level", "advance", "lower"),
        )
        if k == "release":
            stats["released"] = p.released
            stats["pads_after_open"] = len(p.grasp)
        if k == "lift":
            stats["lift_deg"] = np.degrees(np.arccos(p.mug.xmat[8]))
        if k == "lower":
            assert p.on_peg, "missing seat"
            assert p.threaded()
            assert not p.stats["post_hits"]
            axis = tree.rotation @ h.AXIS
            m = measurement()
            tip = h.apply(tree, h.TIP)
            along = (m.position - tip) @ m.rotation[:, 1] / (axis @ m.rotation[:, 1])
            x, _, z = (tip + along * axis - m.position) @ m.rotation * 1000
            stats["seat"] = [x, z, along * 1000]
            assert 46 < x < 54
            assert 75 <= z <= 81
            assert 0.012 < along < 0.033

    try:
        for k, path in r.p.paths:
            play(k, path)
        stats["hover"] = chart(measurement(), tree).tolist()
        for step in range(3):
            if i != -1 or step:
                obj = measurement()
            metric = chart(obj, tree)
            stats["align"] = metric.tolist()
            r, finish = r.preview(obj, tree, aligned=aligned(metric) and abs(metric[0] + 42) <= 3)
            if finish is not None:
                break
            assert step < 2, "alignment"
            play(*r.p.paths[-1])
        stats["yaw"] = r.entry_bias
        for k, path in finish.items():
            play(k, path)
        assert p.supported(), "lost support"
        p.recording = False
        joints = np.array([a[p.t._qpos_idx["right"]] for _, _, a in p.take])
        stats["feedback_gap"] = gap(joints - dp.BIAS)
        stats["model_gap"] = gap(joints)
        j7 = np.degrees([a[6] - dp.BIAS[6] for a, _, _ in p.take])
        stats["command_j7"] = [j7.min(), j7.max()]
        assert stats["feedback_gap"] >= 25
        assert stats["released"]
        p.stats["hang"] = True
        if video:
            p.execute("verify", np.tile(READY, (300, 1)), np.zeros((300, 7)), np.ones(300), 0)
            assert p.supported()
            from render_run6 import render

            render(p, scene, OUT)
        if i == 0:
            r.q, r.pose, r.phi, r.loaded, r.g = READY, None, None, False, 1.0
            r.p = p
            original_execute = p.execute

            def monitored(label, q, *args, **kwargs):
                check_clearance(q)
                stats["gap"]["unhang"] = min(stats["gap"].get("unhang", 1e3), gap(q - dp.BIAS))
                original_execute(label, q, *args, **kwargs)

            p.execute = monitored
            r.move("rest", sec=4)
            r.reset(scene["teal"])
        assert min(stats["gap"].values()) >= 25
    except (ValueError, RuntimeError, AssertionError) as e:
        stats["error"] = str(e) or repr(e)
    stats.update(p.stats)
    return stats


def trial(i):
    try:
        return run(i)
    except Exception as exc:
        return {"case": i, "error": repr(exc)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--cases", nargs="+", type=int, default=list(range(-1, 13)))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.video:
        print(json.dumps(run(-1, True), default=float))
    else:
        with ProcessPoolExecutor(5) as pool:
            for row in pool.map(trial, args.cases):
                print(json.dumps(row, default=float), flush=True)
