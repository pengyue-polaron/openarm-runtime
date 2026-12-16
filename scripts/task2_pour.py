"""Single policy owner for the five dry pours. Review commands are read from the scan directory."""

import json
import os
import threading
import time
import traceback
from itertools import pairwise
from pathlib import Path

import numpy as np
import task1_take3 as station
import task2_episode as take

from openarm_runtime.camera_service import CameraServiceController
from openarm_runtime.control import dry_pour as dp
from openarm_runtime.control.cup_vision import Cups, held
from openarm_runtime.control.skill_client import SkillClient
from openarm_runtime.control.skill_server import build_skill_service

REFERENCE = Path.home() / "scans/task2_pour_v4"
ROOT = REFERENCE / os.getenv("OPENARM_POUR_RUN", "")
if ROOT != REFERENCE and ROOT.resolve().parent != REFERENCE.resolve():
    raise ValueError("Expected a single run directory name")
station.ROOT = ROOT
station.NAME = "task2_pour_v4_ep5"
require = station.require


def can_pair():
    return [station.can_status(bus) for bus in ("can2", "can3")]


class Session:
    def __init__(self):
        self.cfg = station.load_collection_config(station.PROFILE)
        station.check_idle(self.cfg)
        self.before = can_pair()
        require(
            all(row[:3] == ["UP", "ERROR-ACTIVE", {"tx": 0, "rx": 0}] for row in self.before)
            and not any(self.before[1][3].values())
            and not any(self.before[1][4:]),
            "CAN2/CAN3 not healthy",
        )
        self.svc = CameraServiceController(self.cfg.system)
        self.pid = self.svc.status().pid
        self.vision = Cups(REFERENCE, take.START_XY, dp.LEFT_TARGET)
        ROOT.mkdir(exist_ok=True)
        self.log = ROOT / "policy.log"
        require(
            not self.log.exists()
            and not (ROOT / "command").exists()
            and not (ROOT / "begin").exists(),
            "Use a fresh session directory",
        )
        self.loaded = False
        self.at_ready = True
        self.cycle = 1
        self.policy = None
        self.motion = None
        self.grip_reference = None
        current = self.snap("current")
        if ROOT != REFERENCE:
            # Use the calibrated reference images for camera offsets and the
            # post-incident position only as an initial seed for a fresh fit.
            self.vision.target = np.array([386.91, -28.48])
        self.src, self.target = self.vision.desk(
            current, np.array([405.0, 90.0]) if ROOT != REFERENCE else take.START_XY
        )
        for i in range(5):
            name = f"task2_pour_v4_ep{i + 1}"
            existing = list((self.cfg.dataset_root.parent / "recordings" / name).glob("*"))
            require(
                not (self.cfg.dataset_root / name).exists()
                and all(
                    json.loads((item / "episode.json").read_text())["status"] == "incomplete"
                    for item in existing
                ),
                "Take exists",
            )
        station.runner.check_recording(self.cfg, "task2_pour_v4_ep1")

    def snap(self, label):
        return {k: f.image for k, f in station.snapshot(self.cfg, label).items()}

    def guard(self):
        status = self.svc.status()
        require(
            self.policy.poll() is None
            and can_pair() == self.before
            and status.healthy
            and self.pid == status.pid,
            "Station health changed",
        )
        require(
            not any(key in self.log.read_text() for key in ("[PARK]", "FAULT", "[HOLD]")),
            "Policy inactive",
        )
        state = self.client.state()
        require(abs(state["left"]["q_deg"][6]) < 50, "J7 feedback")
        return state

    def ready(self):
        state = self.guard()
        require(
            self.at_ready
            and not self.loaded
            and all(
                np.max(abs(np.array(state[k]["q_rad"]) - dp.KIN.ready_rad[k])) < 0.035
                for k in ("right", "left")
            ),
            "Expected empty Ready",
        )

    def dispatch(self, traj, label, *, carry_pause=None):
        state = self.client.state()
        require(abs(state["left"]["q_deg"][6]) < 50, "J7 feedback")
        require(
            np.max(abs(np.array(state["left"]["q_rad"]) - traj.samples[0].q_left)) < 0.055,
            "Start mismatch",
        )
        print("Move", label, time.monotonic_ns(), flush=True)

        def execute(name, tok):
            require(
                self.service.gate.snapshot()["stop_generation"] == self.client.generation, "Stopped"
            )
            if carry_pause is not None:
                require(self.loaded and self.grip_reference is not None, "No supported carry")
                require(not tok.is_cancelled, "Cancelled")
                result = self.service.backend.execute_trajectory(
                    traj, tok.event, carry_pause=carry_pause
                )
                return {"ok": result.ok, "phase": label, **result.to_dict()}
            return self.service._execute_phases_locked(name, [(label, traj, None)], tok)

        done = threading.Event()

        def monitor():
            while not done.wait(0.01):
                st = self.service.backend.get_state()
                if not st.live or not abs(st.q_left[6]) < np.radians(50):
                    self.service.stop("unavailable feedback or J7 margin")
                    return
                if self.grip_reference is not None and not held(
                    st.gripper_left, self.grip_reference
                ):
                    if carry_pause is None:
                        self.service.stop("grip changed during transport")
                    else:
                        carry_pause.set()
                    return

        worker = threading.Thread(target=monitor)
        worker.start()
        try:
            result = self.service._run_exclusive("dry_pour", execute)
        finally:
            done.set()
            worker.join()
        require(result["ok"], str(result))
        st = self.client.state()["left"]
        print(
            "Reached", label, time.monotonic_ns(), st["q_deg"], st["gripper_open_frac"], flush=True
        )
        return st

    def launch(self):
        require(not self.log.exists(), "Policy already used")
        take.register_left(REFERENCE)
        for (src, dest), advance in zip(
            pairwise(take.loop_spots(self.src)), take.INSERTIONS, strict=True
        ):
            take.checked_pour(src, self.target, dest, insertion_mm=advance)
        print("Five corrected paths verified", flush=True)
        self.vision.desk(self.snap("pre_home"), self.src)
        while not (ROOT / "begin").exists():
            time.sleep(0.15)
        (ROOT / "begin").unlink()
        self.vision.desk(self.snap("immediate"), self.src)
        require(can_pair() == self.before, "CAN changed")
        station.check_idle(self.cfg)
        self.service = build_skill_service("real")
        self.client = SkillClient(self.service)
        require(not self.service.backend.get_state().live, "Unexpected motor owner")
        self.policy = station.start(
            ["taskset", "-c", "13", "stdbuf", "-oL", "-eL", "just", "policy-bimanual"], self.log
        )
        station.wait_for(
            self.policy,
            lambda: (
                station.SOCK.is_socket()
                and self.service.backend.get_state().live
                and "[LIVE]" in self.log.read_text()
            ),
        )
        text = self.log.read_text()
        print(text)
        require(text.count("8/8 MIT+DISABLED") == 2 and "[HOME OK]" in text, "Home failed")
        self.ready()
        self.client.call("set_gripper", side="left", open_frac=1.0, duration_s=0.65)
        time.sleep(0.3)
        st = self.guard()["left"]
        print("OPEN", st)
        v = self.snap("open")
        self.gap = self.vision.gap(
            v, dp.KIN.forward_kinematics("left", st["q_rad"]), offset=(0, 15, -38)
        )
        require(self.gap >= 84, "Insufficient jaw margin")
        self.vision.desk(v, self.src)

    def run(self):
        try:
            self.launch()
        except Exception:
            traceback.print_exc()
            if self.policy and self.policy.poll() is None:
                station.shutdown(None, self.policy, self.log)
            if hasattr(self, "service"):
                self.service.close()
            raise
        command = ROOT / "command"
        while self.policy.poll() is None:
            if not command.exists():
                time.sleep(0.1)
                continue
            line = command.read_text().strip()
            command.unlink()
            print(time.strftime("%F %T %z"), line)
            try:
                if line == "finish":
                    self.ready()
                    station.shutdown(None, self.policy, self.log)
                    break
                if line == "snapshot":
                    self.snap("check")
                else:
                    take.run(self, line)
            except Exception:
                traceback.print_exc()
            print("At Ready", self.at_ready, "possibly loaded", self.loaded, flush=True)
        self.service.close()
        print("CAN unchanged", self.before == can_pair(), self.svc.status())
        self.snap("parked_after")


if __name__ == "__main__":
    Session().run()
