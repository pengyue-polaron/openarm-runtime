"""Single Thor trial. The policy owns both arms and all motion goes through Agent."""

import argparse
import json
import os
import socket
import struct
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from task3_feedback import Tracker, aligned, base, chart
from task3_motion import CLAMPS, LEFT, YAW, Plan, Route, check_clearance, dp, h, poses, reverse

from openarm_runtime.collection import diagnostics
from openarm_runtime.control.autofactory import (
    PROFILE,
    Agent,
    Scene,
    Take,
    check_recording,
    idle,
    load_collection_config,
    plans,
    require,
    write_json,
)
from openarm_runtime.control.cup_vision import held

ROOT = Path.home() / "scans/task3_live"
RUN = ROOT / "task3_live_run4"
SCAN = RUN
OUT = RUN
NAME = "task3_hang_live_v1"
TASK = (
    "Grasp the upright ribbed teal mug and hang it by its handle on peg 2 of the wooden mug tree."
)


def capture(sc, label):
    images = sc.capture()
    for k, im in images.items():
        diagnostics.image(str(OUT / f"{label}_{k}.jpg"), im[:, :, ::-1], [1, 96])
    return images


def grip(a):
    return a.feedback()["right"]["gripper_open_frac"]


class JawFeedback:
    """Listen to right J8 replies only. All motor writes stay in the C++ controller."""

    def __init__(self):
        self.samples = deque(maxlen=128)
        self.done = threading.Event()
        self.fault = None
        self.stage = "home"
        self.worker = threading.Thread(target=self.read, daemon=True)

    def read(self):
        try:
            with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as fb:
                fb.setsockopt(
                    socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II", 24, 0x7FF)
                )
                fb.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
                fb.settimeout(0.1)
                fb.bind(("can2",))
                with (OUT / "right_j8.csv").open("x") as f:
                    print("monotonic,q_deg,torque_nm,mos_c,rotor_c,stage", file=f)
                    while not self.done.is_set():
                        try:
                            frame = fb.recv(72)
                        except TimeoutError:
                            continue
                        d = frame[8:16]
                        if frame[4] != 8 or d[0] != 0x18:
                            continue
                        q = np.degrees(int.from_bytes(d[1:3], "big") * 25 / 65535 - 12.5)
                        tau = (((d[4] & 15) << 8) | d[5]) * 20 / 4095 - 10
                        row = (time.monotonic(), q, tau, d[6], d[7])
                        self.samples.append(row)
                        print(*row, self.stage, sep=",", file=f)
                        if abs(tau) >= 2.40 or max(d[6:8]) >= 55:
                            self.fault = f"J8 margin {row}"
        except Exception as exc:
            self.fault = str(exc)

    def check(self):
        require(self.fault is None, str(self.fault))
        d = np.asarray(list(self.samples)[-20:])
        require(
            len(d) == 20
            and time.monotonic() - d[-1, 0] < 0.04
            and np.max(np.diff(d[:, 0])) < 0.035,
            "stale J8",
        )
        return d

    def effort(self, a, label):
        g = grip(a)
        d = self.check()
        torque = float(np.median(d[:, 2]))
        print(label, "J8", g, "median Nm", torque, "temps", d[:, 3:].max(0), flush=True)
        require(abs(d[-1, 1] - (9.5 - 74 * g)) < 0.7 and 0 < torque < 2.4, "J8 effort")
        return g, torque


def clear(traj):
    check_clearance(np.array([s.q_right for s in traj.samples]) + dp.BIAS)


class Trial:
    def __init__(self, a, tracker, scene):
        self.a = a
        self.jaw = JawFeedback()
        self.tracker = tracker
        self.sc = a.scene
        self.paths = []
        self.routes = []
        self.history = []
        self.result = {"hang": False, "attempts": []}
        for c in CLAMPS:
            route = Route(Plan(), scene, c)
            self.routes.append(route)
            self.paths.append(route.pickup())
            for tr in self.paths[-1].values():
                clear(tr)

    def step(self, label, path, baseline=None):
        a = self.a
        require(not a.stop_requested, "stop requested")
        self.jaw.check()
        self.jaw.stage = label
        a.last_execution = None
        try:
            g = a.dispatch(path, label, "right", baseline)
        except RuntimeError:
            res = a.last_execution or {}
            if res.get("reason") == "CARRY_PAUSED":
                n = res["executed_samples"]
                if n > 1:
                    self.history.append((label, reverse(path, n)))
                a.stage = "paused"
            raise
        self.history.append((label, reverse(path)))
        self.jaw.check()
        self.sc.health()
        return g

    def unwind(self):
        a = self.a
        require(a.stage != "moving", "unfinished segment, hold")
        while self.history:
            label, back = self.history[-1]
            print("return along", label, flush=True)
            self.jaw.stage = "return " + label
            if label == "close":
                require(a.loaded, "unexpected open")
                # A clamp may be reversed only after the entire lift has been undone.
                time.sleep(0.32)
            g = a.dispatch(back, "ready" if label == "approach" else "undo " + label, "right")
            if label == "close":
                require(g > 0.85, "release not confirmed")
                a.loaded = False
                time.sleep(0.22)
            self.history.pop()
        a.ready()

    def test(self, i):
        a = self.a
        r = self.result["attempts"][-1]
        paths = self.paths[i]
        self.step("approach", paths["approach"])
        self.step("standoff", paths["standoff"])
        capture(self.sc, "standoff")
        require(grip(a) > 0.94, "jaws not open at standoff")
        self.step("slide", paths["slide"])
        time.sleep(0.20)
        # Inspect both outside walls while the mug is supported and jaws are open.
        decision = OUT / f"outside{i}.txt"
        require(not decision.exists(), "stale jaw review")
        views = capture(self.sc, f"open{i}")
        rows = [
            np.hstack([views[k] for k in keys])
            for keys in (("agent_5", "agent_4", "agent_2"), ("agent", "agent_3", "wrist_right"))
        ]
        diagnostics.image(str(OUT / "outside.jpg"), np.vstack(rows)[:, :, ::-1], [1, 96])
        print("Review open jaws", decision, flush=True)
        while not decision.exists():
            self.jaw.check()
            require(grip(a) > 0.94 and not a.stop_requested, "open hold")
            self.sc.health()
            time.sleep(0.2)
        require(decision.read_text().strip() == "outside", "outside grasp not verified")
        self.sc.health()
        require(grip(a) > 0.94, "open grip changed")
        capture(self.sc, "before_close")
        self.jaw.check()
        a.loaded = True
        self.step("close", paths["close"])
        self.jaw.stage = "settled"
        time.sleep(0.63)
        self.closed = capture(self.sc, f"closed{i}")
        g0, r["settled_Nm"] = self.jaw.effort(a, "desk")
        r["settled"] = g0
        print("supported closure", CLAMPS[i], g0, flush=True)
        require(g0 > CLAMPS[i] + 0.016 and g0 < 0.86, "no confirmed desk grip")
        self.step("proof lift", paths["proof lift"], g0)
        self.jaw.stage = "lift hold"
        time.sleep(0.25)
        frames = capture(self.sc, f"lift{i}_0")
        g, r["lift_Nm"] = self.jaw.effort(a, "lift")
        r.update(g0=g0, g1=g)
        require(0.37 <= g0 <= 0.55 and 0.37 <= g <= 0.55 and abs(g - g0) <= 0.020, "test lift slip")
        try:
            obj, tilt = self.tracker.lift(frames, YAW)
            r.update(xyz=base(obj).tolist(), tilt=float(tilt))
            print("lift", base(obj), tilt, self.tracker.wrist(self.closed, frames), flush=True)
        except (ValueError, RuntimeError, cv2.error) as exc:
            print("lift diagnostic", exc, flush=True)
        self.closed = frames
        return g0

    def stand(self, images):
        tree = self.tracker.stand(images)
        shift = np.linalg.norm(base(tree) - base(self.tracker.tree))
        print("tree shift mm", shift, flush=True)
        require(shift < 5, "tree moved")
        return tree

    def align(self, route, g):
        for step in range(6):
            time.sleep(0.2)
            frames = capture(self.sc, f"hover{step}")
            tree = self.stand(frames)
            target = h.aperture(tree, -0.042)
            z = [-20, -10, -28, 0] if not step else [0, -6, 6]
            obj, _, _, _ = self.tracker.measure(frames, target, z, label="hover")
            metric = chart(obj, tree)
            wrist = frames["wrist_right"].std()
            print("prethread axial mm, radial mm, deg", metric, "wrist", wrist, flush=True)
            self.result["alignment"] = metric.tolist()
            diagnostics.defer(
                self.tracker.overlay,
                frames,
                obj,
                tree,
                OUT / "pre_thread.jpg",
                f"Hover {step}  /  radial {metric[1]:.2f} mm  /  {metric[2]:.2f} deg",
            )
            require(
                held(grip(self.a), g),
                "aperture / grip unconfirmed",
            )
            ready = aligned(metric)
            require(np.linalg.norm(base(obj) - base(target)) < 45, "outside correction range")
            route, finish = route.preview(obj, tree, aligned=ready)
            if finish is not None:
                return tree, finish
            require(step < 5, "outside handle clearance")
            self.step("align", route.p.paths[-1][1], g)
        raise RuntimeError("no verified alignment")

    def place(self, i, g):
        paths = self.paths[i]
        route = self.routes[i]
        self.step("lift", paths["lift"], g)
        capture(self.sc, "raised")
        require(
            held(grip(self.a), g),
            "raised retention",
        )
        self.step("carry", paths["carry"], g)
        _, finish = self.align(route, g)
        require(held(grip(self.a), g), "grip before thread")
        for label in ["thread", "level", "advance", "lower"]:
            self.step(label, finish[label], g)
            frames = capture(self.sc, label)
            self.stand(frames)
            require(held(grip(self.a), g), "grip during insertion")
        # Save the seated views. Evaluate stability after opening and retreat.
        capture(self.sc, "seated")
        self.a.stage = "release pending"
        self.jaw.check()
        self.jaw.stage = "release"
        self.history.clear()
        opened = self.a.dispatch(finish["release"], "released", "right")
        require(opened > 0.85, "release not confirmed")
        self.a.loaded = False
        self.jaw.stage = "retract"
        self.a.dispatch(finish["retract"], "retracted", "right")
        self.a.dispatch(finish["exit"], "exit", "right")
        self.a.dispatch(finish["ready"], "ready", "right")
        self.a.ready()
        self.result["released"] = True
        self.result["hang"] = None  # Pending post-retract review
        time.sleep(4)
        for key in ["hanging", "post_hang"]:
            images = capture(self.sc, key)
            shift = np.linalg.norm(base(self.tracker.stand(images)) - base(self.tracker.tree))
            self.result[key + "_tree_shift_mm"] = float(shift)
            print(key, "tree shift mm", shift, flush=True)
            time.sleep(0.8)

    def execute(self, firmer=False):
        for i in range(int(firmer), len(CLAMPS)):
            c = CLAMPS[i]
            capture(self.sc, f"ready{i}")
            attempt = {"clamp": c}
            self.result["attempts"].append(attempt)
            try:
                g = self.test(i)
            except (ValueError, RuntimeError) as exc:
                attempt["stop"] = str(exc)
                print("test stopped", exc, flush=True)
                self.unwind()
                time.sleep(0.35)
                capture(self.sc, f"reset{i}")
                if i or str(exc) != "excessive tilt":
                    return
                continue
            try:
                self.place(i, g)
            except Exception as exc:
                attempt["stop"] = str(exc)
                traceback.print_exc()
                if self.history:
                    self.unwind()
                else:
                    raise
            return


class SmoothSeries(Trial):
    """Keep the same policy and camera owner through all resets and hangs."""

    def __init__(self, a, tracker):
        self.a, self.sc, self.tracker = a, a.scene, tracker
        self.jaw = JawFeedback()
        self.history = []
        from openarm_runtime.control.residual import Session

        self.residuals = Session()
        self.images = {}
        self.reference = None
        self.result = {"cycles": []}
        self.row = {}

    def snap(self, label):
        frames = self.sc.capture()
        self.images[f"{self.index}_{label}"] = frames
        return frames

    def tree(self, frames):
        t = self.tracker.stand(frames)
        shift = float(np.linalg.norm(base(t) - base(self.tracker.tree)))
        print("tree displacement mm", shift, flush=True)
        require(shift < 8, "tree moved")
        return t, shift

    def close(self, paths):
        self.step("approach", paths["approach"])
        require(grip(self.a) > 0.92, "jaw obstruction")
        self.a.loaded = True
        self.step("close", paths["close"])
        time.sleep(0.29)
        g, _ = self.jaw.effort(self.a, "clamped")
        require(0.37 <= g <= 0.55, "unexpected closure")
        return g

    def release(self, paths):
        self.jaw.check()
        self.history.clear()
        self.jaw.stage = "release"
        opened = self.a.dispatch(paths["release"], "released", "right")
        require(opened > 0.85, "release not confirmed")
        self.a.loaded = False
        self.jaw.stage = "retreat"
        self.a.dispatch(paths["ready"], "ready", "right")
        self.a.ready()
        self.sc.health()

    def remove(self, paths):
        g = self.close(paths)
        self.row["reset_grip"] = g
        self.step("unseat and withdraw", paths["remove"], g)
        _, self.row["unhang_tree_mm"] = self.tree(self.snap("withdrawn"))
        require(held(grip(self.a), g), "unhang retention")
        self.step("setdown", paths["setdown"], g)
        self.snap("setdown")
        self.release(paths)

    def hang(self, route, paths):
        from task3_smooth import preview

        g = self.close(paths)
        self.row["grip"] = g
        from task3_smooth import corrected_carry

        from openarm_runtime.control.residual import Evidence

        self.step("proof", paths["proof"], g)
        stamp = time.monotonic()
        proof = self.snap("proof")
        feedback = self.a.feedback()["right"]
        self.tracker.origin = h.PoseSE3(route.scene["teal"].xyz, route.scene["teal"].rotation)
        obj, tilt = self.tracker.lift(proof, route.delta_grasp_yaw)
        require(
            held(feedback["gripper_open_frac"], g) and 10 < base(obj)[2] < 36 and tilt < 21,
            "proof retention",
        )
        evidence = Evidence(
            stamp,
            time.monotonic(),
            self.tracker.inliers,
            self.tracker.fit_error_mm,
            ambiguous=self.tracker.ambiguous,
        )
        self.row.update(
            lift_tilt_deg=float(tilt),
            proof_ms=(evidence.now - stamp) * 1000,
            views=evidence.views,
            rms_mm=evidence.rms_mm,
            ambiguous=bool(evidence.ambiguous),
            residual="frozen",
        )
        if evidence.clean():
            paths["carry"] = corrected_carry(
                route, self.residuals, obj, feedback["q_rad"], evidence
            )
            self.row["residual"] = "L1+L2 updated"
        print("proof", self.row, flush=True)
        self.step("carry", paths["carry"], g)
        for i in range(5):
            # dispatch already holds the terminal setpoint for nine ticks.
            time.sleep(0.095)
            frames = self.snap(f"hover{i}")
            fit_start = time.monotonic()
            tree, _ = self.tree(frames)
            mug_start = time.monotonic()
            target = h.aperture(tree, -0.042)
            obj = self.tracker.measure(
                frames, target, [0, -7, 6] if not i else [0, -5], label="hover"
            )[0]
            fit_end = time.monotonic()
            metric = chart(obj, tree)
            if i == 0:
                self.row.update(
                    hover0=metric.tolist(),
                    hover_ms=(fit_end - fit_start) * 1000,
                    held_ms=(fit_end - mug_start) * 1000,
                    held_xy_yaw=[*base(obj)[:2], np.degrees(np.arctan2(*obj.rotation[1::-1, 0]))],
                )
            print("alignment", metric, flush=True)
            self.row.update(alignment=metric.tolist(), trims=i)
            require(np.linalg.norm(base(obj) - base(target)) < 38, "outside correction range")
            route, trim, ft, gap = preview(route, obj, tree)
            require(held(grip(self.a), g), "hover retention")
            if trim is None:
                self.row["insert_gap_mm"] = gap
                break
            require(i < 4, "outside handle clearance")
            self.step("trim", trim, g)
        self.step("insertion", ft["insert"], g)
        self.tree(self.snap("seated"))
        self.release(ft)
        self.snap("hanging")

    def observe_hang(self, label):
        from task3_feedback import reviewed_hang

        for attempt in range(3):
            frames = self.snap(label)
            tree, shift = self.tree(frames)
            try:
                return reviewed_hang(self.tracker, frames, tree, self.reference), shift
            except RuntimeError:
                if attempt == 2:
                    raise
                time.sleep(0.4)

    def run(self, cfg, scene, ledger, name, from_desk=False):
        from task3_feedback import desk_fit
        from task3_smooth import SPOTS, clearance, desk, pickup, reset_strokes

        from openarm_runtime.collection.campaign import audit

        # Compensate for the offset measured on the first suspended reset.
        targets = ((315, -126), (323, -110), (315, -91)) if from_desk else SPOTS
        first = len(ledger.rows) + 1
        if self.reference is not None:
            targets = ((323, -110), (315, -91))[first - 3 :]
            require(targets, "series complete")
        for self.index, spot in enumerate(targets, first):
            self.a.ready()
            self.row = row = {"cycle": self.index, "spot": spot, "hang": False}
            self.result["cycles"].append(row)
            print("CYCLE", self.index, spot, flush=True)
            try:
                if self.index != first or not from_desk:
                    mug, _ = self.observe_hang("start")
                    scene["teal"] = desk(spot)
                    paths = reset_strokes(scene, mug)
                    row["reset_gap_mm"] = clearance(paths)
                    self.remove(paths)
                else:
                    row["reset_session"] = "parent" if first == 1 else "desk_restart"
                time.sleep(0.26)
                start_time = time.monotonic()
                f = self.snap("desk")
                xy = desk_fit(self.tracker, f, spot)
                row.update(desk_fit_s=time.monotonic() - start_time, desk=xy.tolist())
                tree, _ = self.tree(f)
                scene["tree"] = type(scene["tree"])(
                    *tree.position[:2], yaw=np.arctan2(tree.rotation[1, 0], tree.rotation[0, 0])
                )
                scene["teal"] = desk(xy[:2], xy[2])
                route, pick = pickup(scene, split=True)
                row["pickup_gap_mm"] = clearance(pick)
                print("desk", row, flush=True)
                take = Take(self.a.client, cfg, name, task=TASK)
                with take.record():
                    self.hang(route, pick)
                row["raw"] = str(take.path)
                count, health, issues = audit(take.path, cfg.record_camera_roles)
                row.update(frames=count, health=health, issues=take.issues + issues)
                time.sleep(1.0)
                for label in ("post", "stable"):
                    obj, row["shift_mm"] = self.observe_hang(label)
                    if label == "post":
                        previous = base(obj)
                        time.sleep(0.6)
                row["swing_mm"] = float(np.linalg.norm(base(obj) - previous))
                if row["swing_mm"] >= 10:
                    time.sleep(1)
                    later, row["shift_mm"] = self.observe_hang("settled")
                    row["swing_mm"] = float(np.linalg.norm(base(later) - base(obj)))
                require(row["swing_mm"] < 10, "hang still moving")
                row["hang"] = True
                row["status"] = "clean" if not row["issues"] else "reject"
                ledger.append(row)
                print("completed", row, flush=True)
            finally:
                if self.history:
                    self.unwind()

    def save(self):
        for label, frames in self.images.items():
            for k, im in frames.items():
                diagnostics.image(str(OUT / f"{label}_{k}.jpg"), im[:, :, ::-1], [1, 96])


def jaw_config(folder):
    dp.KIN.ready_rad["left"] = LEFT.copy()
    params = json.loads(Path("configs/openarm/calibrated_openarm_params.json").read_text())
    params["poses"]["ready_deg"]["left"] = np.degrees(LEFT).round(5).tolist()
    policy_config = folder / "session_config.json"
    write_json(policy_config, params)
    binary = Path("cpp/build/task3_jaw/openarm_unified_150hz").resolve()
    require(binary.is_file() and b"right jaw PD limit 2.12" in binary.read_bytes(), "J8 controller")
    os.environ.update(OPENARM_BIN=str(binary), OPENARM_LIMIT_RIGHT_JAW="1")
    return policy_config


def smooth_series(live, from_desk=False, resume=False):
    from task3_feedback import desk_fit

    global OUT
    from task3_feedback import reviewed_hang
    from task3_smooth import SPOTS, clearance, desk, pickup, reset_strokes

    from openarm_runtime.collection.campaign import Ledger

    idle()
    name = "task3_smooth_v1"
    OUT = ROOT.parent / "task3_smooth_series"
    if from_desk or resume:
        previous = json.loads((OUT / "result.json").read_text())
        require(
            previous.get("stop") == "desk fit"
            and not previous["cycles"][0]["hang"]
            and "[PARK OK]" in (OUT / "policy.log").read_text()
            and "verified_8axis_disabled=ALL_OK" in (OUT / "policy.log").read_text(),
            "unverified preceding reset",
        )
        OUT = OUT / "from_desk"
    ledger_dir = OUT
    if resume:
        last = OUT
        n = 2
        while (OUT / f"session_{n}" / "policy.log").exists():
            last = OUT / f"session_{n}"
            n += 1
        log = (last / "policy.log").read_text()
        require(
            "[PARK OK]" in log and "verified_8axis_disabled=ALL_OK" in log and "FAULT" not in log,
            "check preceding shutdown",
        )
        OUT = OUT / f"session_{n}"
    OUT.mkdir(exist_ok=True)
    cfg = load_collection_config(PROFILE)
    src = ROOT / "task3_live_run10"
    scene = poses(src)
    tr = Tracker(RUN / "retry2")
    tr.tree = h.PoseSE3(scene["tree"].xyz, scene["tree"].rotation)
    tr.set_parked_reference(
        {k: cv2.imread(str(src / f"start_{k}.jpg"))[:, :, ::-1].copy() for k in tr.views}
    )
    dp.KIN.ready_rad["left"] = LEFT.copy()
    ledger = Ledger(ledger_dir)
    require(not (OUT / "policy.log").exists(), "existing session")
    if resume:
        require(
            ledger.clean and all(row.get("hang") for row in ledger.clean), "no clean hang to extend"
        )
        require(
            all(Path(row["raw"]).parent.name == name for row in ledger.clean), "dataset mismatch"
        )
    else:
        require(not ledger.rows and not cfg.dataset_root_for(name).exists(), "existing series")
    with Scene(cfg, plans.REFERENCE, allow_idle_can3_rx_one=True) as sc:
        a = Agent(sc, OUT)
        trial = SmoothSeries(a, tr)
        if resume and not from_desk:
            trial.reference = []
            for session, xyz, angles in [
                ("session_2", [375, 48, 44], [-12, -46, 27]),
                ("session_3", [382, 55, 42], [-10, -47, 26]),
            ]:
                reviewed = ledger_dir / session
                if not (reviewed / "result.json").exists():
                    continue
                prior = json.loads((reviewed / "result.json").read_text())["cycles"][0]
                if prior["hang"] and prior.get("verification"):
                    for label in ("parked", f"{prior['cycle']}_post"):
                        frames = {
                            k: cv2.imread(str(reviewed / f"{label}_{k}.jpg"))[:, :, ::-1].copy()
                            for k in tr.views
                        }
                        trial.reference.append((xyz, angles, frames))
            require(trial.reference, "need reviewed hang")
        frames = sc.capture()
        tree, _ = trial.tree(frames)
        print("health before", sc.health(), flush=True)
        if from_desk:
            xy = desk_fit(tr, frames, SPOTS[0])
            scene["teal"] = desk(xy[:2], xy[2])
            print("pickup gap", clearance(pickup(scene)[1]), flush=True)
        else:
            mug = reviewed_hang(tr, frames, tree, trial.reference)
            for spot in ((323, -110), (315, -91)) if resume else SPOTS:
                scene["teal"] = desk(spot)
                print(
                    spot,
                    clearance(reset_strokes(scene, mug)),
                    clearance(pickup(scene)[1]),
                    flush=True,
                )
        check_recording(cfg, name)
        if not live:
            return
        policy_config = jaw_config(OUT)
        trial.jaw.worker.start()
        try:
            a.launch(policy_config=policy_config)
            require("[J8] right jaw PD limit" in a.log.read_text(), "J8 limit inactive")
            a.prepare("right")
            require(a.calibrated["right"] >= 92, "jaw opening")
            trial.run(cfg, scene, ledger, name, from_desk)
        except Exception as exc:
            trial.result["stop"] = str(exc)
            traceback.print_exc()
        finally:
            trial.jaw.stage = "park"
            try:
                finish_session(a, trial, sc)
            finally:
                trial.jaw.done.set()
                trial.jaw.worker.join()
                trial.save()
        if ledger.clean:
            ledger.export(cfg, name, task=TASK)


def finish_session(a, trial, sc):
    """Release the reader and preserve the run even on a post-park CAN error."""
    try:
        if a.policy and a.policy.poll() is None:
            if a.stage == "ready" and not a.loaded:
                a.safe_setdown_and_park()
            else:
                print("HOLD for reviewed recovery", a.stage, a.loaded, flush=True)
                while a.policy.poll() is None:
                    time.sleep(0.5)
    finally:
        if not a.policy or a.policy.poll() is not None:
            if a.service:
                a.service.close()
            write_json(OUT / "result.json", trial.result)
            status = {"j7": a.extrema, "openings": a.calibrated}
            try:
                status["health"] = sc.health()
            except Exception as exc:
                status["health_error"] = str(exc)
                raise
            finally:
                write_json(OUT / "shutdown.json", status)
                if a.log.exists() and "[PARK OK]" in a.log.read_text():
                    capture(sc, "parked")


def main(live, firmer=False):
    idle()
    cv2.setNumThreads(1)
    cfg = load_collection_config(PROFILE)
    tracker = Tracker(SCAN)
    scene = poses(
        OUT
        if OUT.name
        in (
            "task3_live_run6",
            "task3_live_run7",
            "task3_live_run8",
            "task3_live_run9",
            "task3_live_run10",
        )
        else SCAN
    )
    if OUT.name in (
        "task3_live_run6",
        "task3_live_run7",
        "task3_live_run8",
        "task3_live_run9",
        "task3_live_run10",
    ):
        tracker.origin = h.PoseSE3(scene["teal"].xyz, scene["teal"].rotation)
        tracker.tree = h.PoseSE3(scene["tree"].xyz, scene["tree"].rotation)
        tracker.set_parked_reference(
            {k: cv2.imread(str(OUT / f"start_{k}.jpg"))[:, :, ::-1].copy() for k in tracker.views}
        )
    params = json.loads(Path("configs/openarm/calibrated_openarm_params.json").read_text())
    params["poses"]["ready_deg"]["left"] = np.degrees(LEFT).round(5).tolist()
    policy_config = OUT / "session_config.json"
    dp.KIN.ready_rad["left"] = LEFT.copy()
    require(
        not (OUT / "policy.log").exists() and not cfg.dataset_root_for(NAME).exists(),
        "run already exists",
    )
    with Scene(cfg, plans.REFERENCE, allow_idle_can3_rx_one=True) as sc:
        a = Agent(sc, OUT)
        trial = Trial(a, tracker, scene)
        tracker.match(sc.capture())
        route = trial.routes[-1]
        tree = route.tree()
        nominal = h.aperture(tree, -0.042)
        probe, _ = route.preview(h.shift(nominal, -0.018 * h.Z), tree)
        _, finish = probe.preview(nominal, tree, aligned=True)
        require(finish is not None, "incomplete nominal route")
        for label, path in [*route.p.paths, *probe.p.paths, *finish.items()]:
            print(label, "J7 peak", max(abs(np.degrees(s.q_right[6])) for s in path.samples))
        print("hardware", sc.health(), flush=True)
        if not live:
            return
        check_recording(cfg, NAME)
        OUT.mkdir(exist_ok=True)
        write_json(policy_config, params)
        binary = Path("cpp/build/task3_jaw/openarm_unified_150hz").resolve()
        require(
            binary.is_file() and b"right jaw PD limit 2.12" in binary.read_bytes(), "J8 controller"
        )
        os.environ.update(OPENARM_BIN=str(binary), OPENARM_LIMIT_RIGHT_JAW="1")
        trial.jaw.worker.start()
        try:
            a.launch(policy_config=policy_config)
            require("[J8] right jaw PD limit" in a.log.read_text(), "J8 limit inactive")
            a.prepare("right")
            require(a.calibrated["right"] >= 92, "jaw opening")
            take = Take(a.client, cfg, NAME, task=TASK)
            with take.record():
                try:
                    trial.execute(firmer)
                except Exception as exc:
                    trial.result["stop"] = str(exc)
                    raise
                finally:
                    if trial.history:
                        trial.unwind()
            trial.result.update(raw=str(take.path), issues=take.issues)
            print(trial.result, flush=True)
        finally:
            trial.jaw.stage = "park"
            try:
                finish_session(a, trial, sc)
            finally:
                trial.jaw.done.set()
                trial.jaw.worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--run5", action="store_true", help="Use the verified Run 4 C route")
    parser.add_argument("--retry", type=int, help="Separate logs for a reviewed software retry")
    parser.add_argument("--firmer", action="store_true", help="Only after verified excess tilt")
    parser.add_argument("--run6", action="store_true")
    parser.add_argument("--run7", action="store_true")
    parser.add_argument("--run8", action="store_true")
    parser.add_argument("--run9", action="store_true")
    parser.add_argument("--run10", action="store_true")
    parser.add_argument("--smooth-series", action="store_true")
    parser.add_argument("--from-desk", action="store_true")
    parser.add_argument(
        "--resume-series",
        action="store_true",
        help="Continue from a reset upright mug and append clean hangs",
    )
    args = parser.parse_args()
    require(not args.resume_series or args.smooth_series, "resume requires series")
    require(not args.from_desk or args.smooth_series, "from desk requires series")
    if args.smooth_series:
        require(
            not any(
                v
                for k, v in vars(args).items()
                if k not in {"live", "smooth_series", "from_desk", "resume_series"}
            ),
            "separate modes",
        )
        smooth_series(args.live, args.from_desk, args.resume_series)
        raise SystemExit
    if args.run10:
        require(
            not any(
                (args.run5, args.run6, args.run7, args.run8, args.run9, args.retry, args.firmer)
            ),
            "separate runs",
        )
        SCAN = RUN / "retry2"
        OUT = ROOT / "task3_live_run10"
    if args.run8 or args.run9:
        require(not (args.run8 and args.run9), "separate runs")
        require(
            not (args.run5 or args.run6 or args.run7 or args.retry or args.firmer),
            "separate run modes",
        )
        SCAN = RUN / "retry2"
        OUT = ROOT / ("task3_live_run9" if args.run9 else "task3_live_run8")
    if args.run7:
        require(not (args.run5 or args.run6 or args.retry or args.firmer), "separate run modes")
        SCAN = RUN / "retry2"
        previous = ROOT / "task3_live_run6"
        OUT = ROOT / "task3_live_run7"
        OUT.mkdir(exist_ok=True)
        require(not (OUT / "policy.log").exists(), "run already exists")
        # Run 6 parked five-camera desk fit. Validate against fresh parked
        # views before homing. Never use raised-arm views as the reference.
        write_json(
            OUT / "scene.json",
            {
                "mug_xy_mm_yaw_deg": [312, -125, -6],
                "tree_xy_mm_yaw_deg": [341.7, 98.7, 6.6],
                "upside": False,
            },
        )
        for name in previous.glob("parked_agent*.jpg"):
            (OUT / name.name.replace("parked_", "start_")).write_bytes(name.read_bytes())
    if args.run6:
        SCAN = RUN / "retry2"
        OUT = ROOT / "task3_live_run6"
    if args.run5:
        require(not args.retry, "separate run and retry modes")
        SCAN = RUN / "retry2"
        require("health" in json.loads((SCAN / "shutdown.json").read_text()), "prior shutdown")
        OUT = ROOT / "task3_live_run5" / "trial"
    if args.firmer:
        require(args.retry and args.retry > 0, "expected a reviewed prior lift")
    if args.retry:
        require(args.retry > 0 and (OUT / "shutdown.json").exists(), "no prior shutdown")
        require("health" in json.loads((OUT / "shutdown.json").read_text()), "review CAN health")
        OUT = OUT / f"retry{args.retry}"
        SCAN = OUT
    main(
        args.live,
        args.firmer or args.run5 or args.run6 or args.run7 or args.run8 or args.run9 or args.run10,
    )
