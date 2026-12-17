"""Shared bounded JPEG pipeline. Only its single worker touches the raw streams."""

import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

from embodied_ops import atomic_write_json

from .raw_index import append_event


class CaptureWriter:
    def __init__(self, sink, *, max_pending=6):
        if max_pending < 1:
            raise ValueError("Invalid pending limit")
        self.sink = sink
        self.limit = max_pending
        self.pending = deque()
        self.previous = {}
        self.previous_sides = {}
        self.n = 0
        self.started = time.monotonic()
        self.last_good = self.started
        self.paused_s = 0.0
        self.last_progress = 0
        self.pointer = sink.data_root / ".active_recording.json"
        self.published = False
        self.failed = None
        self.writes = deque(maxlen=4096)
        self.spreads = deque(maxlen=4096)
        self.skews = deque(maxlen=4096)
        self.health = {
            "camera_sequence_gaps": dict.fromkeys(sink.config.record_camera_roles, 0),
            "vl1s_packet_gaps": {},
            "max_state_action_skew_ns": 0,
            "max_robot_camera_skew_ns": 0,
            "max_camera_age_ns": 0,
            "cam_skew_max_ms": 0,
            "discontinuities": 0,
            "rejected_frames": 0,
            "peak_queue_depth": 0,
        }

    def __enter__(self):
        with suppress(ModuleNotFoundError):
            import cv2

            cv2.setNumThreads(1)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="raw-jpeg")
        return self

    def _write(self, sample, now, timing):
        if self.failed:
            raise self.failed
        start = time.monotonic_ns()
        try:
            self.sink.add_sample(sample, monotonic_ns=now, timing=timing)
        except BaseException as error:
            self.failed = error
            raise
        self.writes.append((time.monotonic_ns() - start) / 1e6)

    def event(self, **detail):
        self.health["discontinuities"] += 1
        append_event(self.sink.recording_dir, dict(kind="discontinuity", frame=self.n, **detail))

    def reject(self, error):
        self.health["rejected_frames"] += 1
        self.event(reason=str(error))
        if time.monotonic() - self.last_good >= self.sink.config.system.cameras.startup_timeout_s:
            raise RuntimeError("Persistent acquisition failure") from error

    def resume_after_reset(self, started):
        # VL1S pairing restarts at sequence one. Ignore deliberate camera
        # omissions here. The reset event remains a hard slicing boundary.
        self.previous.clear()
        self.previous_sides.clear()
        self.last_good = time.monotonic()
        self.paused_s += self.last_good - started
        self.health["reset_count"] = self.health.get("reset_count", 0) + 1
        self.health["reset_seconds"] = round(self.paused_s, 3)

    def submit(self, sample, validated, now):
        while self.pending and (self.pending[0].done() or len(self.pending) >= self.limit):
            self.pending.popleft().result()
        obs = sample.observation.metadata
        state = obs.monotonic_ns
        action = sample.action.metadata.monotonic_ns
        stamps = {r: c.metadata.monotonic_ns for r, c in sample.cameras.items()}
        seq = {r: c.metadata.source_sequence for r, c in sample.cameras.items()}
        h = self.health
        gaps = {}
        for role in seq.keys() & self.previous.keys():
            missing = seq[role] - self.previous[role] - 1
            if missing > 0:
                h["camera_sequence_gaps"][role] += missing
                gaps[role] = missing
        self.previous = seq
        sides = {}
        packet_gaps = {}
        for side, num, ts, missing in obs.side_packets:
            sides[side] = {"sequence": num, "monotonic_ns": ts, "missing": missing}
            before = self.previous_sides.get(side)
            if before is not None:
                diff = missing - before["missing"]
                if diff > 0 or num <= before["sequence"]:
                    packet_gaps[side] = diff
                h["vl1s_packet_gaps"][side] = h["vl1s_packet_gaps"].get(side, 0) + diff
        self.previous_sides = sides
        if gaps or packet_gaps:
            self.event(camera_gaps=gaps, vl1s_gaps=packet_gaps)
        spread = (max(stamps.values()) - min(stamps.values())) / 1e6
        skew = max(
            abs(t - ts)
            for t in stamps.values()
            for ts in ([v["monotonic_ns"] for v in sides.values()] or [state])
        )
        self.spreads.append(spread)
        self.skews.append(skew / 1e6)
        for key, value in {
            "max_state_action_skew_ns": abs(state - action),
            "max_robot_camera_skew_ns": skew,
            "max_camera_age_ns": now - min(stamps.values()),
            "cam_skew_max_ms": spread,
        }.items():
            h[key] = max(h[key], value)
        timing = {
            "state_ns": state,
            "action_ns": action,
            "camera_ns": stamps,
            "camera_sequence": seq,
            "vl1s": sides,
        }
        self.pending.append(self.pool.submit(self._write, validated, now, timing))
        h["peak_queue_depth"] = max(h["peak_queue_depth"], len(self.pending))
        self.n += 1
        self.last_good = time.monotonic()

    def progress(self):
        now = time.monotonic()
        if now - self.last_progress < 0.5:
            return None
        self.last_progress = now
        elapsed = now - self.started - self.paused_s
        info = {
            "bag_id": self.sink.bag_id,
            "experiment": self.sink.experiment,
            "updated_ns": time.time_ns(),
            "elapsed_s": round(elapsed, 2),
            "fps": round(self.n / max(elapsed, 0.001), 2),
            "acquired": self.n,
            "written": self.sink.written_frames,
            "durable": self.sink.durable_frames,
            "queue": sum(not f.done() for f in self.pending),
            "free_gb": round(shutil.disk_usage(self.sink.data_root).free / 1e9, 1),
            "gaps": self.health["camera_sequence_gaps"],
            "rejected": self.health["rejected_frames"],
        }
        if self.sink.long_take:
            atomic_write_json(self.pointer, info)
            self.published = True
        return info

    def drain(self):
        while self.pending:
            self.pending.popleft().result()

    def __exit__(self, typ, exc, tb):
        try:
            self.pool.shutdown(wait=True)
            self.drain()
        finally:
            if self.published:
                self.pointer.unlink(missing_ok=True)
            for key, values in (
                ("jpeg", self.writes),
                ("cam_skew", self.spreads),
                ("robot_cam_skew", self.skews),
            ):
                ordered = sorted(values)
                if ordered:
                    for p in (50, 95, 99):
                        self.health[f"{key}_p{p}_ms"] = round(
                            ordered[round((len(ordered) - 1) * p / 100)], 3
                        )
            self.health.update(
                sampled_frames=self.n,
                stored_frames=self.sink.written_frames,
                robot_cam_skew_max_ms=self.health["max_robot_camera_skew_ns"] / 1e6,
            )
            self.sink.set_episode_health(self.health)
