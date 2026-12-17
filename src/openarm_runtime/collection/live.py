"""Live OpenArm sample source composed from commissioned Runtime adapters."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import ExitStack
from typing import Protocol

from ..camera_ipc import RawCameraBridgeClient
from ..contracts import NamedJointVector
from ..teleoperation import TeleopStateReceiver
from .configuration import CollectionConfig
from .ft import FTSample, HKVLCollectionSource
from .scale import ScaleCollectionSource, ScaleSample
from .schema import CameraSample, CollectionSample


class StateSource(Protocol):
    def __enter__(self) -> StateSource: ...

    def receive_closest(
        self,
        *,
        target_monotonic_ns: int,
        timeout_s: float,
    ) -> tuple[NamedJointVector, NamedJointVector] | None: ...

    def __exit__(self, exc_type, exc, traceback) -> None: ...


class CameraSource(Protocol):
    def __enter__(self) -> CameraSource: ...

    def capture(self, *, timeout_s: float) -> dict[str, CameraSample]: ...

    def __exit__(self, exc_type, exc, traceback) -> None: ...


class FTSource(Protocol):
    def __enter__(self) -> FTSource: ...

    def wait_first(self, *, timeout_s: float, max_age_s: float) -> None: ...

    def closest(self, *, target_monotonic_ns: int, timeout_s: float) -> FTSample: ...

    def __exit__(self, exc_type, exc, traceback) -> None: ...


class ScaleSource(Protocol):
    def __enter__(self) -> ScaleSource: ...

    def wait_first(self, *, timeout_s: float, max_age_s: float) -> None: ...

    def latest_before(self, *, target_monotonic_ns: int) -> ScaleSample: ...

    def __exit__(self, exc_type, exc, traceback) -> None: ...


class LiveCollectionSource:
    """Consume persistent cameras, teleop VL1S state, and optional FT/scale sensors."""

    def __init__(
        self,
        config: CollectionConfig,
        *,
        state_source: StateSource | None = None,
        camera_source: CameraSource | None = None,
        ft_source: FTSource | None = None,
        scale_source: ScaleSource | None = None,
    ) -> None:
        if not isinstance(config, CollectionConfig):
            raise TypeError("LiveCollectionSource requires CollectionConfig")
        if not config.collection_ready:
            raise ValueError(
                f"live collection is unavailable: {', '.join(config.collection_blockers)}"
            )
        self._config = config
        self._state_source = state_source or TeleopStateReceiver(config.system)
        self._camera_source = camera_source or RawCameraBridgeClient(config.system)
        self._ft_source = (
            (ft_source or HKVLCollectionSource(config.system.ft_sensor))
            if config.record_ft
            else None
        )
        self._scale_source = (
            (scale_source or ScaleCollectionSource(config.system.scale))
            if config.record_scale
            else None
        )
        self._stack: ExitStack | None = None
        self._resume_ns = 0

    def resume_after_home(self):
        """Discard ring history predating the fresh post-home VL1S handoff."""
        self._resume_ns = time.monotonic_ns()
        if isinstance(self.camera_source, RawCameraBridgeClient):
            self.camera_source.rephase()

    def __enter__(self) -> LiveCollectionSource:
        if self._stack is not None:
            raise RuntimeError("live collection source is already open")
        stack = ExitStack()
        try:
            stack.enter_context(self._state_source)
            stack.enter_context(self._camera_source)
            if self._ft_source is not None:
                stack.enter_context(self._ft_source)
                self._ft_source.wait_first(
                    timeout_s=self._config.system.ft_sensor.startup_timeout_s,
                    max_age_s=self._config.max_sample_age_s,
                )
            if self._scale_source is not None:
                stack.enter_context(self._scale_source)
                self._scale_source.wait_first(
                    timeout_s=self._config.system.scale.startup_timeout_s,
                    max_age_s=self._config.max_scale_age_s,
                )
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        return self

    @property
    def camera_source(self) -> CameraSource:
        if self._stack is None:
            raise RuntimeError("live collection source is not open")
        return self._camera_source

    def samples(
        self, *, camera_paced: bool = False, on_camera_timeout=None
    ) -> Iterator[tuple[CollectionSample, int]]:
        if self._stack is None:
            raise RuntimeError("live collection source is not open")
        timeout_s = self._config.max_sample_age_s
        period_ns = round(1_000_000_000 / self._config.fps)
        next_tick = time.monotonic_ns()
        while True:
            try:
                available = self._camera_source.capture(timeout_s=timeout_s)
            except TimeoutError as error:
                # Only retry a complete IPC exchange. A partial socket read loses framing.
                if on_camera_timeout is None or "no synchronized frame set" not in str(error):
                    raise
                on_camera_timeout(error)
                continue
            try:
                cameras = {role: available[role] for role in self._config.record_camera_roles}
            except KeyError as exc:
                raise RuntimeError(f"recording camera is missing: {exc.args[0]}") from exc
            camera_timestamps = [sample.metadata.monotonic_ns for sample in cameras.values()]
            if min(camera_timestamps) < self._resume_ns:
                if time.monotonic_ns() - self._resume_ns > timeout_s * 1e9:
                    raise TimeoutError("Camera timestamps failed to advance after homing")
                continue
            target_monotonic_ns = (min(camera_timestamps) + max(camera_timestamps)) // 2
            robot = self._state_source.receive_closest(
                target_monotonic_ns=target_monotonic_ns,
                timeout_s=timeout_s,
            )
            if robot is None:
                raise TimeoutError("timed out waiting for selected teleop VL1S state")
            observation, action = robot
            ft = (
                self._ft_source.closest(
                    target_monotonic_ns=observation.metadata.monotonic_ns,
                    timeout_s=timeout_s,
                )
                if self._ft_source is not None
                else None
            )
            scale = (
                self._scale_source.latest_before(
                    target_monotonic_ns=observation.metadata.monotonic_ns,
                )
                if self._scale_source is not None
                else None
            )
            now_ns = time.monotonic_ns()
            yield CollectionSample(observation, action, cameras, ft, scale), now_ns
            now_loop = time.monotonic_ns()
            # At native rate the bridge already blocks for new frames. Allow
            # modest catch-up after a slow lookup without bursting requests.
            next_tick += period_ns * 4 // 5 if camera_paced else period_ns
            if now_loop > next_tick:
                # Reset without sleeping when already behind to prevent burst catch-up
                # storms without needlessly dropping effective capture FPS.
                next_tick = now_loop
            remaining_ns = next_tick - now_loop
            if remaining_ns > 0:
                time.sleep(remaining_ns / 1_000_000_000)

    def __exit__(self, exc_type, exc, traceback) -> None:
        stack, self._stack = self._stack, None
        if stack is not None:
            stack.__exit__(exc_type, exc, traceback)
