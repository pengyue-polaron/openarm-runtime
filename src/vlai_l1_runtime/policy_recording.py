"""Per-policy video through shared camera IPC; encoding never runs in motor control."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROLES = ("agent", "wrist_right")


class PolicyRecording:
    def __init__(self, config, output):
        self.config, self.output = config, Path(output)
        self.process = None
        self.path = None
        self.children = []
        self.active = False
        self.started = 0.0
        self.last_check = 0.0

    def start(self):
        self.stop()
        self.path = self.output / "videos" / f"policy-{time.time_ns()}"
        self.path.mkdir(parents=True, exist_ok=False)
        with (self.path / "recorder.log").open("w") as log:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "vlai_l1_runtime.policy_recording",
                    "--config",
                    str(self.config.path),
                    "--output",
                    str(self.path),
                    "--parent",
                    str(os.getpid()),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.children.append(self.process)
        self.active = True
        self.started = time.monotonic()

    def check(self):
        if not self.active:
            return
        if self.process.poll() is not None:
            raise RuntimeError(f"policy video recorder exited; see {self.path}")
        now = time.monotonic()
        if now - self.last_check < 0.2:
            return
        self.last_check = now
        status = self.path / "recording.json"
        if status.exists():
            value = json.loads(status.read_text())
            if value["status"] == "failed":
                raise RuntimeError(f"policy video: {value.get('error')}")
            if now * 1e9 - value["heartbeat_ns"] > 5e9:
                raise RuntimeError("policy video heartbeat expired")
        elif now - self.started > 15:
            raise TimeoutError("policy video startup timed out")

    def wait_ready(self):
        deadline = time.monotonic() + 15
        while self.active:
            self.check()
            if (self.path / "ready").exists():
                return
            if time.monotonic() > deadline:
                raise TimeoutError("policy video first frame timed out")
            time.sleep(0.02)
        raise RuntimeError("policy ended before recording was ready")

    def stop(self):
        self.active = False
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def close(self):
        self.stop()
        for child in self.children:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=3)
        self.children.clear()


def record(config, output, stopped, *, parent=None, source_factory=None, segment_frames=900):
    import cv2

    from .camera_ipc import RawCameraBridgeClient

    output = Path(output)
    source_factory = source_factory or RawCameraBridgeClient
    writers = {}
    handles = {}
    rows = {}
    counts = dict.fromkeys(ROLES, 0)
    previous = {}
    started = time.monotonic_ns()
    state = {
        "status": "starting",
        "started_monotonic_ns": started,
        "started_unix_ns": time.time_ns(),
        "fps": 30,
        "segment_frames": segment_frames,
        "timing": "Use frames.csv source monotonic timestamps; AVI playback is nominal 30fps.",
    }

    def status(kind, error=None):
        state.update(
            status=kind, heartbeat_ns=time.monotonic_ns(), frames=dict(counts), error=error
        )
        temp = output / "recording.tmp"
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(output / "recording.json")

    status("starting")
    try:
        for role in ROLES:
            handles[role] = (output / f"{role}_frames.csv").open("x", newline="")
            rows[role] = csv.writer(handles[role])
            rows[role].writerow(
                [
                    "frame",
                    "segment",
                    "segment_frame",
                    "source_monotonic_ns",
                    "source_sequence",
                    "stream_epoch",
                    "received_monotonic_ns",
                ]
            )
        with source_factory(config) as source:
            while not stopped():
                if parent is not None and os.getppid() != parent:
                    raise RuntimeError("controller exited before recorder shutdown")
                if shutil.disk_usage(output).free < 1024**3:
                    raise RuntimeError("less than 1 GiB free for recording")
                images = source.capture(timeout_s=2.0)
                now = time.monotonic_ns()
                for role in ROLES:
                    sample = images[role]
                    meta = sample.metadata
                    if role in previous and (
                        meta.stream_epoch != previous[role][0]
                        or meta.monotonic_ns <= previous[role][1]
                    ):
                        raise RuntimeError(f"{role} camera epoch/timestamp changed")
                    previous[role] = (meta.stream_epoch, meta.monotonic_ns)
                    if counts[role] % segment_frames == 0:
                        if role in writers:
                            writers[role].release()
                        h, w = sample.image.shape[:2]
                        writers[role] = cv2.VideoWriter(
                            str(output / f"{role}-{counts[role] // segment_frames:04d}.avi"),
                            cv2.VideoWriter_fourcc(*"MJPG"),
                            30,
                            (w, h),
                        )
                        if not writers[role].isOpened():
                            raise RuntimeError(f"{role} video encoder failed")
                    writers[role].write(cv2.cvtColor(sample.image, cv2.COLOR_RGB2BGR))
                    rows[role].writerow(
                        [
                            counts[role],
                            counts[role] // segment_frames,
                            counts[role] % segment_frames,
                            meta.monotonic_ns,
                            meta.source_sequence,
                            meta.stream_epoch,
                            now,
                        ]
                    )
                    counts[role] += 1
                    handles[role].flush()
                status("recording")
                (output / "ready").touch(exist_ok=True)
        status("completed")
    except BaseException as exc:
        status("failed", str(exc))
        raise
    finally:
        for writer in writers.values():
            writer.release()
        for handle in handles.values():
            handle.close()


def main():
    from .configuration import load_system_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=int, required=True)
    args = parser.parse_args()
    stop = False

    def terminate(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    record(load_system_config(args.config), args.output, lambda: stop, parent=args.parent)


if __name__ == "__main__":
    main()
