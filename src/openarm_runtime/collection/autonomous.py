"""Record a policy-exec take without binding VL1S or taking motor ownership."""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from embodied_ops import collection_export_lock

from ..contracts import FEATURE_NAMES, NamedJointVector, SampleMetadata
from .configuration import CollectionConfig
from .export_queue import run_job
from .live import LiveCollectionSource
from .raw_recording import RawEpisodeRecorder
from .schema import SampleAssembler

if TYPE_CHECKING:
    from ..control.skill_client import SkillClient


class CommandSource:
    """Read the motor owner's timestamped, left-then-right radians at camera time."""

    def __init__(self, client: SkillClient):
        self.client = client
        self._after: dict[str, int] = {}

    def __enter__(self) -> CommandSource:
        return self

    def __exit__(self, *args) -> None:
        pass

    def receive_closest(
        self, *, target_monotonic_ns: int, timeout_s: float
    ) -> tuple[NamedJointVector, NamedJointVector]:
        pair = self.client.call("command_sample", target_ns=target_monotonic_ns, **self._after)

        def vector(key: str, timestamp: int) -> NamedJointVector:
            if abs(timestamp - target_monotonic_ns) > timeout_s * 1e9:
                raise TimeoutError("Stale OAP1 sample")
            return NamedJointVector(
                dict(zip(FEATURE_NAMES, map(math.degrees, pair[key]), strict=True)),
                SampleMetadata(timestamp, timestamp),
            )

        state = vector("state_rad", pair["state_ns"])
        action = vector("action_rad", pair["monotonic_ns"])
        self._after = {"after_state_ns": pair["state_ns"], "after_action_ns": pair["monotonic_ns"]}
        return state, action


@contextmanager
def record_episode(
    client: SkillClient,
    config: CollectionConfig,
    experiment: str,
    task: str,
    *,
    defer_export: bool = False,
) -> Iterator[Path]:
    """Record an already active command stream. The yielded take is saved on clean exit."""
    if config.feature_names != FEATURE_NAMES:
        raise ValueError("Autonomous recording requires the bimanual collection profile")
    stop = threading.Event()
    assembler = SampleAssembler(config)
    with (
        collection_export_lock(config.dataset_root.parent, wait_s=30.0),
        LiveCollectionSource(config, state_source=CommandSource(client)) as source,
        RawEpisodeRecorder(
            config=config,
            experiment=experiment,
            task=task,
            preserve_on_error=True,
            automatic_export=not defer_export,
        ) as sink,
    ):
        samples = source.samples(
            camera_paced=all(s.fps == config.fps for s in config.recording_camera_streams)
        )
        previous = {}
        health = {
            "max_state_action_skew_ns": 0,
            "max_robot_camera_skew_ns": 0,
            "max_camera_age_ns": 0,
            "camera_sequence_gaps": dict.fromkeys(config.record_camera_roles, 0),
        }

        def capture():
            sample, now = next(samples)
            validated = assembler.validate(sample, now_ns=now)
            state_ns = sample.observation.metadata.monotonic_ns
            health["max_state_action_skew_ns"] = max(
                health["max_state_action_skew_ns"],
                abs(state_ns - sample.action.metadata.monotonic_ns),
            )
            timestamps = [cam.metadata.monotonic_ns for cam in sample.cameras.values()]
            for role, cam in sample.cameras.items():
                seq = cam.metadata.source_sequence
                if role in previous:
                    health["camera_sequence_gaps"][role] += max(0, seq - previous[role] - 1)
                previous[role] = seq
            health["max_camera_age_ns"] = max(health["max_camera_age_ns"], now - min(timestamps))
            health["max_robot_camera_skew_ns"] = max(
                health["max_robot_camera_skew_ns"],
                *(abs(state_ns - stamp) for stamp in timestamps),
            )
            return validated, now, {
                "state_ns": state_ns,
                "action_ns": sample.action.metadata.monotonic_ns,
                "camera_ns": {r: c.metadata.monotonic_ns for r, c in sample.cameras.items()},
                "camera_sequence": previous.copy(),
            }

        def write(item):
            validated, now, timing = item
            sink.add_sample(validated, monotonic_ns=now, timing=timing)

        def loop() -> None:
            # The bridge returns owned images. Keep JPEG and disk work off
            # the camera clock, with one ordered writer and bounded memory.
            pending = deque()
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="raw-jpeg") as writer:
                while not stop.is_set():
                    while pending and (pending[0].done() or len(pending) >= 6):
                        pending.popleft().result()
                    pending.append(writer.submit(write, capture()))
                for job in pending:
                    job.result()

        write(capture())  # Confirm command, camera and sink before picking.
        with ThreadPoolExecutor(max_workers=1) as worker:
            recording = worker.submit(loop)
            try:
                yield sink.recording_dir
            finally:
                stop.set()
        recording.result()
        sink.set_episode_health(health)
        take = sink.commit()
    if defer_export:
        return
    result = run_job(config, take)
    if result is None:
        logging.getLogger(__name__).warning("Raw take saved; export not confirmed: %s", take)
    elif result["state"] != "exported":
        raise RuntimeError(
            f"Raw take saved at {take}; export {result['state']}: {result.get('detail', '')}"
        )
