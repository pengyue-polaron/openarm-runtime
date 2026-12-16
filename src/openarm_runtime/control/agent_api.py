"""In-process agent interface. One gate, one policy, no motion retries."""

import json
import os
import subprocess as sp
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from openarm_runtime.collection import diagnostics

from ..camera_ipc import RawCameraBridgeClient
from . import cup_layouts as layouts
from . import cup_transfer as transfer
from . import dry_pour as dp
from .cup_scene import require
from .cup_vision import held, left_wrist_rim
from .residual import Episode, Evidence, Session
from .skill_client import SkillClient
from .skill_server import build_skill_service

SOCK = Path("/run/openarm/openarm-policy.sock")
SIDES = ("left", "right")
VIEWS = ("agent_5", "agent_4", "agent_2", "wrist_left")


class UnsupportedPick(RuntimeError):
    """At a reversible pickup boundary, before horizontal travel."""


def idle():
    require(
        not any(
            path.exists()
            for path in (
                SOCK,
                SOCK.with_name("teleop-state.sock"),
                SOCK.with_name("runtime_alert.json"),
            )
        ),
        "Busy controller or outstanding alert",
    )
    require(
        sp.run(["pgrep", "-f", r"^([^ ]*/)?openarm_unified_150hz( |$)"]).returncode == 1,
        "Existing motor owner",
    )


def positions(scene):
    for label in ("white", "yellow"):
        require(scene[label]["upright"], f"Unconfirmed {label}: {scene[label]}")
    return np.array([scene[k]["xy_mm"] for k in ("white", "yellow")])


class Agent:
    def __init__(self, scene, root):
        self.scene = scene
        self.root = root
        self.log = root / "policy.log"
        self.policy = self.service = None
        self.loaded = False
        self.stage = "ready"
        self.motion = None
        self.red_balls = False
        self.calibrated = {}
        self.residuals = Session()
        self.twins = {}
        self.stop_requested = False
        self.extrema = {side: [90.0, -90.0] for side in SIDES}

    def observe_scene(self, *args, **kwargs):
        view = self.scene.observe_scene(*args, **kwargs)
        if self.policy and self.policy.poll() is None:
            state = self.ready()
            view["hardware"]["j7_deg"] = {k: state[k]["q_deg"][6] for k in SIDES}
        return view

    def launch(self, *, policy_config=None):
        idle()
        self.scene.health()
        require(os.environ.get("OPENARM_NO_SUDO") == "1", "Use no-sudo mode")
        self.service = build_skill_service("real")
        self.client = SkillClient(self.service)
        require(not self.service.backend.get_state().live, "Unexpected motor feedback")
        self.prior_logs = set(Path("logs/teleop").glob("teleop-*.jsonl"))
        with self.log.open("x") as f:
            self.policy = sp.Popen(
                [
                    "taskset",
                    "-c",
                    "13",
                    "stdbuf",
                    "-oL",
                    "-eL",
                    "just",
                    *(["--set", "openarm_config", str(policy_config)] if policy_config else []),
                    "policy-bimanual",
                ],
                stdin=sp.DEVNULL,
                stdout=f,
                stderr=sp.STDOUT,
                start_new_session=True,
            )
        while self.policy.poll() is None:
            if (
                SOCK.is_socket()
                and self.service.backend.get_state().live
                and "[LIVE]" in self.log.read_text()
            ):
                break
            time.sleep(0.1)
        log = self.log.read_text()
        require(log.count("8/8 MIT+DISABLED") == 2 and "[HOME OK]" in log, "Home failed")
        self.ready()

    def feedback(self):
        require(
            self.policy.poll() is None
            and not any(x in self.log.read_text() for x in ("FAULT", "[HOLD]", "[PARK]")),
            "Inactive policy",
        )
        state = self.client.state()
        for side in SIDES:
            require(abs(state[side]["q_rad"][6]) < np.radians(50), "J7 feedback")
        return state

    def ready(self):
        state = self.feedback()
        require(
            not self.loaded
            and self.stage == "ready"
            and all(
                np.max(abs(np.array(state[k]["q_rad"]) - dp.KIN.ready_rad[k])) < 0.035
                for k in SIDES
            ),
            "Expected empty Ready",
        )
        return state

    def prepare(self, side):
        state = self.ready()
        # Ease both empty grippers to the simulated start, even after a side switch.
        start = [state[k]["gripper_open_frac"] for k in SIDES]
        end = [1.0 if k == side else 0.5 for k in SIDES]
        steps = dp.progress(np.linspace(0, 1, 100))[0]
        samples = [
            dp.TrajectorySample(
                i / dp.HZ, dp.KIN.ready_rad["left"], np.zeros(7), dp.READY, np.zeros(7), *g
            )
            for i, g in enumerate(np.array(start) + steps[:, None] * np.subtract(end, start))
        ]
        self.dispatch(transfer.check_joints(samples), "ready", side)
        time.sleep(0.25)
        st = self.ready()[side]
        require(st["gripper_open_frac"] > 0.9, "Open failed")
        if side not in self.calibrated:
            offset = (0, 15, -38) if side == "left" else (5, -4, -37)
            # A backlit finger can be missing from a single segmentation.
            # Retry only image fitting while stationary with both hands empty.
            for attempt in range(5):
                st = self.ready()[side]
                frames = self.scene.capture()
                try:
                    gap = self.scene.vision.gap(
                        frames, dp.KIN.forward_kinematics(side, st["q_rad"]), offset=offset
                    )
                    break
                except ValueError:
                    if attempt == 4:
                        raise
            require(gap >= (84 if side == "left" else 90), "Jaw margin")
            self.calibrated[side] = gap

    def dispatch(self, traj, label, side, grip=None):
        transfer.check_joints(traj.samples)
        state = self.feedback()
        for k in SIDES:
            require(
                np.max(abs(np.array(state[k]["q_rad"]) - getattr(traj.samples[0], "q_" + k)))
                < 0.055,
                f"{k} start mismatch",
            )
        done = threading.Event()
        pause = threading.Event() if grip is not None else None
        faults = []

        def monitor():
            try:
                next_view = 0.0
                while not done.wait(0.009):
                    st = self.service.backend.get_state()
                    require(st.live, "Feedback lost")
                    for k in SIDES:
                        j = float(np.degrees(getattr(st, "q_" + k)[6]))
                        require(abs(j) < 50, "J7 margin")
                        lo, hi = self.extrema[k]
                        self.extrema[k] = [min(lo, j), max(hi, j)]
                    if grip is not None:
                        if not held(getattr(st, "gripper_" + side), grip):
                            faults.append("Grip changed")
                            pause.set()
                            return
                        if side == "left" and time.monotonic() > next_view:
                            try:
                                require(
                                    left_wrist_rim(
                                        self.scene.capture()["wrist_left"], red_balls=self.red_balls
                                    ),
                                    "Wrist rim lost",
                                )
                            except Exception as exc:
                                faults.append(str(exc))
                                pause.set()
                                return
                            next_view = time.monotonic() + 0.045
            except Exception as exc:
                faults.append(str(exc))
                self.service.stop(str(exc))

        def execute(name, tok):
            require(
                self.service.gate.snapshot()["stop_generation"] == self.client.generation
                and not tok.is_cancelled,
                "Stopped",
            )
            return self.service.backend.execute_trajectory(
                traj, tok.event, carry_pause=pause
            ).to_dict()

        self.last_execution = None
        self.stage = "moving"
        worker = threading.Thread(target=monitor)
        worker.start()
        try:
            result = self.service._run_exclusive("task2_" + side, execute)
            self.last_execution = result
        finally:
            done.set()
            worker.join()
        require(result["ok"] and not faults, f"{label}: {result} {faults}")
        self.stage = label
        g = self.feedback()[side]["gripper_open_frac"]
        print(side, label, g, self.extrema, flush=True)
        return g

    def move(self, label, grip=None):
        start = None if self.stage == "ready" else self.stage
        return self.dispatch(self.motion.part(start, label), label, self.motion.side, grip)

    def reverse(self, a, b):
        samples = [
            replace(s, t_s=i / dp.HZ, dq_left=-s.dq_left, dq_right=-s.dq_right)
            for i, s in enumerate(reversed(self.motion.part(a, b).samples))
        ]
        self.dispatch(transfer.check_joints(samples), a or "ready", self.motion.side)

    def release(self):
        require(self.loaded and self.stage == "place", "Unsupported release")
        require(self.move("release") > 0.85, "Release unconfirmed")
        self.loaded = False
        self.move("ready")
        self.ready()

    def pick(self, m, xy, out, replan=None):
        self.motion = m
        self.loaded = True
        self.move("close")
        time.sleep(0.72)
        side = m.side
        # The right encoder settled at -30.4 degrees (0.539) on the supported
        # 74 mm wall. Require positive deflection at the commanded clamp.
        clamp = m.samples[m.ends["close"]].gripper_right
        # A 0.024 deflection slipped during lift. Require greater compression.
        # The right grip resolution is ~0.00030 per encoder count. Allow two
        # counts around the measured 0.030 deflection, then check both lifts.
        low, high = (0.39, 0.77) if side == "left" else (clamp + 0.0294, 0.59)
        settled = self.feedback()[side]["gripper_open_frac"]
        if not low < settled < high:
            raise UnsupportedPick(f"No supported grip: {side} {settled}")
        self.move("test")
        time.sleep(0.38)
        stamp = time.monotonic()
        frames = self.scene.capture()
        state = self.feedback()[side]
        g = state["gripper_open_frac"]
        try:
            result = self.scene.lift(frames, xy, side)
        except ValueError as exc:
            raise UnsupportedPick(f"Lift unconfirmed: {exc}") from exc
        result.update(grip=g, settled=settled)
        print("Lift", result, flush=True)
        (out / "lift.json").write_text(json.dumps(result))
        if not (
            low < g < high
            and held(g, settled)
            and (16 if side == "left" else 19) < result["rise_mm"] < 38
            and result["tilt_deg"] < 6
            and np.median(result["edge_px"]) < 2
            and np.linalg.norm(result["xy_mm"] - xy) < 10
            and (side == "right" or left_wrist_rim(frames["wrist_left"], red_balls=self.red_balls))
        ):
            raise UnsupportedPick(f"Lift unconfirmed {result}")
        if side == "right" and "pour" in m.ends:
            # Confirm the low test lift is stable over time before leaving the pickup.
            time.sleep(0.32)
            stamp = time.monotonic()
            frames = self.scene.capture()
            state = self.feedback()[side]
            again = self.scene.lift(frames, xy, side)
            again["grip"] = self.feedback()[side]["gripper_open_frac"]
            print("Retention", again, flush=True)
            (out / "retention.json").write_text(json.dumps(again))
            for role, image in frames.items():
                diagnostics.image(str(out / f"test_{role}.jpg"), image[:, :, ::-1])
            if not (
                low < again["grip"] < high
                and held(again["grip"], settled)
                and held(again["grip"], g)
                and 21 < again["rise_mm"] < 32
                and abs(again["rise_mm"] - result["rise_mm"]) < 2
                and again["tilt_deg"] < 5
                and np.median(again["edge_px"]) < 2
                and np.linalg.norm(again["xy_mm"] - xy) < 8
            ):
                raise UnsupportedPick(f"Yellow unstable on test lift {again}")
            result = again
        if replan is not None and "rotation" in result:
            q = getattr(m.samples[m.ends["test"]], "q_" + side)
            q_actual = np.asarray(state["q_rad"])
            obj = dp.PoseSE3(
                np.r_[result["xy_mm"], 248 + result["rise_mm"]] * 0.001,
                np.array(result["rotation"]),
            )
            ep = Episode(self.residuals.arm(side, "white" if side == "left" else "yellow"), 1.0)
            nominal = dp.calibrated_fk(side, q)
            actual = dp.calibrated_fk(side, q_actual)
            evidence = Evidence(
                stamp,
                time.monotonic(),
                sum(v < 2.5 for v in result["edge_px"]),
                float(np.median(result["edge_px"])) * 1.5,
            )
            if ep.observe(q, nominal, actual, obj, "proof", evidence):
                replan(ep)
        return g

    def reposition_cup(self, arm, color, target_xy, *, white, yellow, out):
        require((arm, color) == ("right", "yellow"), "Expected right/yellow")
        target = np.asarray(target_xy)
        m = transfer.plan(white, yellow, target)
        stats = transfer.verify(m, white, yellow, target)
        self.prepare(arm)
        live = positions(self.observe_scene(white, yellow))
        require(np.max(np.linalg.norm(live - [white, yellow], axis=1)) < 2, "Moved before transfer")
        require(not self.stop_requested, "Stop requested")
        out.mkdir(exist_ok=True)
        (out / "simulation.json").write_text(json.dumps(stats))
        with Preview(self.scene.cfg, out / "right.avi"):
            g = self.pick(m, yellow, out)
            raised = self.move("lift", g)
            carry = self.scene.lift(self.scene.capture(), yellow, arm, rise=transfer.LIFT)
            (out / "carry.json").write_text(json.dumps(carry))
            require(
                held(raised, g)
                and 43 < carry["rise_mm"] < 60
                and carry["tilt_deg"] < 6
                and np.median(carry["edge_px"]) < 2,
                f"Carry height or retention: {carry}",
            )
            final = self.move("place", g)
            require(held(final, g), "Yellow retention")
            self.release()
        time.sleep(0.2)
        after = positions(self.observe_scene(white, target, save=out / "post"))
        require(
            np.linalg.norm(after[0] - white) < 2
            and np.linalg.norm(after[1] - target) < 10
            and np.linalg.norm(after[1] - after[0]) >= 135,
            "Transfer displacement",
        )
        return after

    def pour_cup(self, arm, source_xy, target_xy, next_source_xy, *, out, record, bead_mm=None):
        require(arm == "left", "Expected left pour")
        self.red_balls = bead_mm == 18
        src, target, dest = np.array([source_xy, target_xy, next_source_xy])
        if bead_mm is None:
            m = layouts.pour_plan(src, target, dest)
            stats = layouts.pour_verify(m, src, target, dest)
        else:
            from .reciprocal import verify_half

            m, stats = verify_half(arm, src, target, dest, bead_mm, cache=self.twins)
        self.prepare(arm)
        live = positions(self.observe_scene(src, target))
        require(np.max(np.linalg.norm(live - [src, target], axis=1)) < 2, "Moved before pour")
        require(not self.stop_requested, "Stop requested")
        (out / "simulation.json").write_text(json.dumps(stats))

        def replan(ep):
            origin = dp.PoseSE3(np.r_[src, 276] * 0.001, np.eye(3))
            if bead_mm is None:
                candidate = dp.corrected_arc(m, ep, origin)
                layouts.pour_verify(candidate, src, target, dest)
            else:
                candidate, _ = verify_half(
                    arm,
                    src,
                    target,
                    dest,
                    bead_mm,
                    episode=ep,
                    nominal_object=origin,
                    cache=self.twins,
                )
            self.motion = candidate

        with record():
            g = self.pick(m, src, out, replan)
            at_peak = self.move("wait", g)
            frames = self.scene.capture()
            require(
                held(at_peak, g) and left_wrist_rim(frames["wrist_left"], red_balls=self.red_balls),
                "Unconfirmed at peak",
            )
            final = self.move("place", at_peak)
            require(
                held(final, at_peak)
                and final >= g - 0.020
                and left_wrist_rim(self.scene.capture()["wrist_left"], red_balls=self.red_balls),
                "White retention",
            )
            self.release()
            time.sleep(0.1)
        for role, image in frames.items():
            diagnostics.image(str(out / f"peak_{role}.jpg"), image[:, :, ::-1])
        peak = self.scene.peak(frames, target)
        after = positions(self.observe_scene(dest, target))
        shift = float(np.linalg.norm(after[1] - target))
        return {
            "white": src.tolist(),
            "yellow": target.tolist(),
            "post": after.tolist(),
            "shift_mm": shift,
            "peak": peak,
            "j7_deg": {k: list(v) for k, v in self.extrema.items()},
        }

    def return_beads(self, white, yellow, dest, *, bead_mm, out, record=nullcontext, clamp=0.50):
        """Right reset with optional independent seven-camera recording."""
        from .reciprocal import verify_half

        m, stats = verify_half("right", white, yellow, dest, bead_mm, clamp=clamp, cache=self.twins)

        def replan(ep):
            origin = dp.PoseSE3(np.r_[yellow, 273] * 0.001, np.eye(3))
            self.motion, _ = verify_half(
                "right",
                white,
                yellow,
                dest,
                bead_mm,
                clamp=clamp,
                episode=ep,
                nominal_object=origin,
                cache=self.twins,
            )

        self.prepare("right")
        live = positions(self.observe_scene(white, yellow))
        require(np.max(np.linalg.norm(live - [white, yellow], axis=1)) < 2, "Moved before reset")
        require(not self.stop_requested, "Stop requested")
        out.mkdir()
        (out / "simulation.json").write_text(json.dumps(stats, allow_nan=False))
        with record():
            g = self.pick(m, yellow, out, replan)
            peak = self.move("wait", g)
            require(held(peak, g), "Yellow grip at peak")
            frames = self.scene.capture()
            final = self.move("place", peak)
            require(held(final, peak) and held(final, g), "Yellow retention")
            self.release()
        for role, image in frames.items():
            diagnostics.image(str(out / f"peak_{role}.jpg"), image[:, :, ::-1])
        fit = self.scene.return_peak(frames, white)
        after = positions(self.observe_scene(white, dest, save=out / "post"))
        require(
            np.linalg.norm(after[0] - white) < 3
            and np.linalg.norm(after[1] - dest) < 12
            and np.min(after[:, 0]) >= 260
            and np.linalg.norm(after[0] - after[1]) >= 135
            and 105 <= fit["tilt_deg"] <= 125
            and 7 <= fit["clearance_mm"] <= 35
            and np.median(fit["edge_px"]) <= 2,
            f"Unconfirmed reset {fit}",
        )
        return after, fit

    def safe_setdown(self):
        if self.loaded:
            self.feedback()
            if self.stage == "lift" and self.motion.side == "right":
                self.reverse("test", "lift")
            if self.stage == "test":
                self.reverse("close", "test")
            if self.stage == "close":
                self.reverse("down", "close")
                require(
                    self.feedback()[self.motion.side]["gripper_open_frac"] > 0.85, "Reset release"
                )
                self.loaded = False
                self.reverse(None, "down")
            elif self.stage == "place":
                self.release()
        self.ready()

    def safe_setdown_and_park(self):
        self.safe_setdown()
        require(not self.loaded, "Park inhibited")
        sp.run(["just", "stop"], check=True)
        self.policy.wait(timeout=30)
        log = self.log.read_text()
        require(
            "[PARK OK]" in log
            and "verified_8axis_disabled=ALL_OK" in log
            and "FAULT" not in log
            and not SOCK.exists(),
            "Unverified shutdown",
        )
        self.scene.health()
        print(log, flush=True)


class Preview:
    """Sidecar only. Keep motion and training data independent of video encoding."""

    def __init__(self, cfg, path):
        self.cfg, self.path = cfg, path
        self.done = threading.Event()

    def __enter__(self):
        self.writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (800, 600)
        )
        require(self.writer.isOpened(), "Preview writer")
        self.thread = threading.Thread(target=self.capture)
        self.thread.start()
        return self

    def capture(self):
        with RawCameraBridgeClient(self.cfg.system) as camera:
            due = time.monotonic()
            while not self.done.is_set():
                frames = camera.capture(timeout_s=0.25)
                if time.monotonic() >= due:
                    images = [
                        cv2.resize(frames[k].image, (400, 300), interpolation=cv2.INTER_AREA)
                        for k in VIEWS
                    ]
                    self.writer.write(
                        np.vstack([np.hstack(images[:2]), np.hstack(images[2:])])[:, :, ::-1]
                    )
                    due += 1 / 15

    def __exit__(self, *args):
        self.done.set()
        self.thread.join()
        self.writer.release()
