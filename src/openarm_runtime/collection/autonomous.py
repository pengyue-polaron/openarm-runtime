"""Record a policy-exec take without binding VL1S or taking motor ownership."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from embodied_ops import collection_export_lock

from ..contracts import FEATURE_NAMES, NamedJointVector, SampleMetadata
from .capture import CaptureWriter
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
        with CaptureWriter(sink) as writer:

            def capture():
                sample, now = next(samples)
                writer.submit(sample, assembler.validate(sample, now_ns=now), now)

            def loop():
                while not stop.is_set():
                    capture()

            capture()
            writer.drain()  # Confirm source and sink before yielding.
            with ThreadPoolExecutor(max_workers=1) as worker:
                recording = worker.submit(loop)
                try:
                    yield sink.recording_dir
                finally:
                    stop.set()
            recording.result()
        take = sink.commit()
    if defer_export or sink.long_take:
        return
    result = run_job(config, take)
    if result is None:
        logging.getLogger(__name__).warning("Raw take saved; export not confirmed: %s", take)
    elif result["state"] != "exported":
        raise RuntimeError(
            f"Raw take saved at {take}; export {result['state']}: {result.get('detail', '')}"
        )
