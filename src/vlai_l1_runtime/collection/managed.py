"""Managed collection session that owns teleoperation, cameras, and cleanup."""

from __future__ import annotations

import os
import re
import select
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, TextIO

from embodied_ops import (
    EpisodeCaptureReport,
    EpisodeDecision,
    LeadingStillnessConfig,
    LeadingStillnessTrimmer,
    announce_collection_session,
    announce_collection_summary,
    announce_episode_capture,
    announce_episode_outcome,
    normalize_collection_start,
    normalize_episode_decision,
)
from embodied_ops.operator_panel import announce_input, announce_progress

from .. import console
from ..camera_service import CameraServiceController
from ..cameras import CameraSetValidator
from ..teleoperation import (
    XAirStateReceiver,
    describe_xair_side,
    remove_orphaned_xair_control_socket,
    request_xair_adjust_position,
    verify_xair_dependency,
)
from ..teleoperation.lifecycle import _read_link_is_up, validate_feedback_log_options
from ..teleoperation.openarm_oss import ManagedOpenArmRuntime
from .can_diagnostic import CollectionCanDiagnostic
from .configuration import CollectionConfig
from .dataset import (
    DirectLeRobotEpisode,
    LeRobotBackendFactory,
    identity_from_config,
    inspect_direct_dataset,
    provenance_from_config,
)
from .interaction import L1_COLLECTION_INTERACTION
from .orchestration import EpisodeResult, complete_episode
from .schema import CameraSample, CollectionSample, SampleAssembler, normalize_task

_LEVEL = re.compile(r"^(INFO|STEP|PASS|WARN|FAIL)\s+(.*)$")


class RuntimeSession(Protocol):
    def __enter__(self) -> RuntimeSession: ...

    def wait_until_ready(self, receiver: XAirStateReceiver) -> None: ...

    def require_running(self) -> None: ...

    def adjust_position(self, receiver: XAirStateReceiver) -> None: ...

    def __exit__(self, exc_type, exc, traceback) -> None: ...


class CameraCaptureSource(Protocol):
    def capture(self, *, timeout_s: float) -> dict[str, CameraSample]: ...


@dataclass
class _RuntimeProcess:
    side: str
    process: subprocess.Popen[str]
    output: deque[str]
    pump: threading.Thread
    preflight_ready: threading.Event


class ManagedXAirRuntimes:
    """Start exactly the selected sidecars and disable only their owned CAN links."""

    def __init__(
        self,
        config: CollectionConfig,
        *,
        feedback_log: Path | None = None,
        feedback_max_frames: int | None = None,
        feedback_retention: str = "full",
    ) -> None:
        self._config = config
        self._sides = config.teleoperation_sides
        self._runtimes: list[_RuntimeProcess] = []
        self._sudo = () if os.geteuid() == 0 else ("sudo", "-n")
        self._feedback_arguments: tuple[str, ...] = ()
        if (
            feedback_log is not None
            or feedback_max_frames is not None
            or feedback_retention != "full"
        ):
            if len(self._sides) != 1:
                raise ValueError("passive feedback logging requires one isolated side")
            arguments = validate_feedback_log_options(
                config.system, self._sides[0], feedback_log, feedback_max_frames, feedback_retention
            )
            # Response IDs come from System config in the child, never user overrides.
            self._feedback_arguments = arguments[:4] + arguments[6:]

    @staticmethod
    def authorize() -> None:
        if os.geteuid() != 0:
            try:
                subprocess.run(
                    ("sudo", "-n", "true"),
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    "managed robot lifecycle requires working passwordless sudo"
                ) from exc

    def __enter__(self) -> ManagedXAirRuntimes:
        if self._runtimes:
            raise RuntimeError("managed x_air runtimes are already active")
        system = self._config.system
        bimanual = self._sides == ("left", "right")
        try:
            verify_xair_dependency(system)
            for side in self._sides:
                console.step(f"Starting {side} teleoperation runtime")
                command = (
                    *self._sudo,
                    sys.executable,
                    "-m",
                    "vlai_l1_runtime.cli",
                    "run-xair",
                    "--config",
                    str(system.path),
                    "--side",
                    side,
                    *(("--managed-startup-gate",) if bimanual else ("--isolated-side",)),
                    *self._feedback_arguments,
                )
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE if bimanual else subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
                if process.stdout is None or (bimanual and process.stdin is None):
                    process.kill()
                    process.wait()
                    raise RuntimeError(
                        f"{side} teleoperation runtime has no required process stream"
                    )
                output: deque[str] = deque(maxlen=40)
                preflight_ready = threading.Event()
                pump = threading.Thread(
                    target=_pump_runtime_output,
                    args=(side, process.stdout, output, preflight_ready),
                    name=f"vlai-{side}-runtime-output",
                    daemon=True,
                )
                runtime = _RuntimeProcess(side, process, output, pump, preflight_ready)
                self._runtimes.append(runtime)
                pump.start()
            if bimanual:
                _release_bimanual_startup(
                    self._runtimes,
                    timeout_s=system.teleoperation.startup_timeout_s,
                )
        except BaseException:
            self._stop_all()
            raise
        return self

    def wait_until_ready(self, receiver: XAirStateReceiver) -> None:
        timeout_s = self._config.system.teleoperation.startup_timeout_s
        deadline = time.monotonic() + timeout_s
        status = console.LiveStatusLine()
        try:
            while True:
                self._raise_if_runtime_exited()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"selected teleoperation did not become ready within {timeout_s:.1f}s"
                    )
                status.update(
                    f"Waiting for selected robot state · {timeout_s - remaining:4.1f}s",
                )
                sample = receiver.receive(timeout_s=min(0.25, remaining))
                if sample is not None:
                    status.close()
                    sides = ", ".join(self._sides)
                    console.success(f"Teleoperation runtime state is fresh · sides={sides}")
                    return
        finally:
            status.close()

    def adjust_position(self, receiver: XAirStateReceiver) -> None:
        """Run SDK alignment on the selected sides and require fresh state."""

        if tuple(runtime.side for runtime in self._runtimes) != self._sides:
            raise RuntimeError("all selected x_air runtimes must be active before AdjustPosition")
        self._raise_if_runtime_exited()
        console.step(
            "Resetting selected teleoperation sides with x_air AdjustPosition · "
            + ",".join(self._sides)
        )
        system = self._config.system
        with ThreadPoolExecutor(
            max_workers=len(self._sides),
            thread_name_prefix="vlai-adjust-position",
        ) as pool:
            requests = {
                side: pool.submit(request_xair_adjust_position, system, side)
                for side in self._sides
            }
            for side in self._sides:
                try:
                    requests[side].result()
                except BaseException as exc:
                    raise RuntimeError(f"{side} AdjustPosition failed: {exc}") from exc
        self._raise_if_runtime_exited()
        receiver.reset_pairing()
        timeout_s = system.teleoperation.startup_timeout_s
        deadline = time.monotonic() + timeout_s
        while True:
            self._raise_if_runtime_exited()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    "fresh selected robot state did not resume after AdjustPosition "
                    f"within {timeout_s:.1f}s"
                )
            if receiver.receive(timeout_s=min(0.25, remaining)) is not None:
                console.success("AdjustPosition complete; fresh selected state resumed")
                return

    def require_running(self) -> None:
        self._raise_if_runtime_exited()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop_all()

    def _raise_if_runtime_exited(self) -> None:
        for runtime in self._runtimes:
            status = runtime.process.poll()
            if status is not None:
                detail = runtime.output[-1] if runtime.output else "no runtime output"
                raise RuntimeError(
                    f"{runtime.side} teleoperation exited unexpectedly "
                    f"with status {status}: {detail}"
                )

    def _stop_all(self) -> None:
        if not self._runtimes:
            return
        console.step("Stopping teleoperation runtimes")
        system = self._config.system
        timeout_s = system.teleoperation.shutdown_timeout_s
        cleanup_failures = []
        for runtime in self._runtimes:
            if runtime.process.stdin is not None and not runtime.process.stdin.closed:
                runtime.process.stdin.close()
            _signal_runtime(self._sudo, runtime.process.pid, signal_name="INT")
        deadline = time.monotonic() + timeout_s
        for runtime in self._runtimes:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                runtime.process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                console.warning(f"{runtime.side} runtime exceeded graceful shutdown timeout")
                cleanup_failures.append(f"{runtime.side}: graceful shutdown timed out")
                _signal_runtime(self._sudo, runtime.process.pid, signal_name="KILL")
                try:
                    runtime.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    runtime.process.kill()
                    runtime.process.wait()
        for runtime in self._runtimes:
            if runtime.pump.ident is not None:
                runtime.pump.join(timeout=1)
            if runtime.process.returncode != 0:
                cleanup_failures.append(
                    f"{runtime.side}: lifecycle exited with status {runtime.process.returncode}; "
                    + " | ".join(runtime.output)
                )
            # The lifecycle owns motor disable and link teardown. The parent
            # verifies completion without opening a second motor handle.
            side = runtime.side
            launch = describe_xair_side(system, side)
            for role in ("leader_can", "follower_can"):
                interface = str(launch[role])
                try:
                    if _read_link_is_up(interface):
                        cleanup_failures.append(f"{side}: {interface} remains UP after shutdown")
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    cleanup_failures.append(f"{side}: cannot verify {interface} DOWN: {exc}")
            try:
                remove_orphaned_xair_control_socket(system, side)
            except (OSError, RuntimeError) as exc:
                cleanup_failures.append(f"{side}: {exc}")
        self._runtimes.clear()
        if cleanup_failures:
            raise RuntimeError(
                "teleoperation shutdown could not be verified: " + "; ".join(cleanup_failures)
            )
        console.success("Teleoperation stopped; selected CAN links are disabled and down")


def default_runtime_factory() -> type[RuntimeSession]:
    """Use OpenArm OSS unified 150 Hz runtime by default (override via VLAI_TELEOP_BACKEND=xair)."""
    if os.environ.get("VLAI_TELEOP_BACKEND", "openarm_oss").strip().lower() == "xair":
        return ManagedXAirRuntimes
    return ManagedOpenArmRuntime


def collect_managed_session(
    config: CollectionConfig,
    *,
    experiment: str,
    task: str,
    runtime_factory: type[RuntimeSession] | None = None,
) -> tuple[EpisodeResult, ...]:
    """Collect operator-bounded episodes in one persistent teleoperation session."""

    if runtime_factory is None:
        runtime_factory = default_runtime_factory()
    task = normalize_task(task)
    identity = identity_from_config(config, experiment)
    provenance = provenance_from_config(config)
    console.step("Validating the atomic dataset destination")
    existing = inspect_direct_dataset(
        identity,
        expected_task=task,
        expected_provenance=provenance,
    )
    episode_index = existing.total_episodes
    announce_collection_session(
        experiment=experiment,
        task=task,
        repo_id=identity.repo_id,
        dataset_root=str(identity.target_root),
        next_episode=episode_index,
        configuration=(
            f"sides={','.join(config.teleoperation_sides)} "
            f"· cameras={','.join(config.record_camera_roles)}"
        ),
    )
    backend_factory = LeRobotBackendFactory(config.image_writer_threads)
    backend_factory.verify_dependency()
    console.step("Starting or verifying persistent camera service")
    camera_status = CameraServiceController(config.system).start()
    console.success(
        f"Camera service ready · preview port "
        f"{config.system.camera_preview.port} · pid {camera_status.pid}"
    )
    console.step("Authorizing realtime lifecycle")
    if hasattr(runtime_factory, "authorize"):
        runtime_factory.authorize()
    else:
        ManagedXAirRuntimes.authorize()
    receiver = XAirStateReceiver(config.system, sides=config.teleoperation_sides)
    from .live import LiveCollectionSource

    source = LiveCollectionSource(
        config,
        state_source=receiver,
    )
    results: list[EpisodeResult] = []

    diagnostic = nullcontext()
    if runtime_factory is ManagedXAirRuntimes and config.teleoperation_sides == ("right",):
        interface = str(describe_xair_side(config.system, "right")["follower_can"])
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            + f"-{time.time_ns() % 1_000_000_000:09d}"
        )
        diagnostic = CollectionCanDiagnostic(
            config.system,
            interface,
            config.repo_root / "data" / "collection-diagnostics" / experiment / run_id,
        )
    console.step("Preflighting state socket and recorded cameras")
    with source, diagnostic:
        _preflight_cameras(source.camera_source, config)
        console.success("Recorded cameras are fresh, synchronized, and ready")
        with runtime_factory(config) as runtimes:
            runtimes.wait_until_ready(receiver)
            if config.reset_policy.before_collection:
                runtimes.adjust_position(receiver)
                console.success("Pre-collection Reset complete")
            while True:
                if not _wait_for_episode_start(
                    lambda: runtimes.adjust_position(receiver),
                    runtimes.require_running,
                    episode_index=episode_index,
                ):
                    break
                console.step("Rechecking cameras after operator confirmation")
                _preflight_cameras(source.camera_source, config)
                console.success("Recorded cameras are fresh, synchronized, and ready to record")
                sink = DirectLeRobotEpisode(
                    identity=identity,
                    task=task,
                    provenance=provenance,
                    backend_factory=backend_factory,
                )
                console.step("Preparing atomic episode transaction")
                with sink:
                    capture = _record_interactive_episode(
                        samples=source.samples(),
                        assembler=SampleAssembler(config),
                        sink=sink,
                        task=task,
                        episode_index=episode_index,
                        target_fps=config.fps,
                        minimum_fps=config.minimum_capture_fps,
                        leading_stillness=config.leading_stillness,
                    )
                    decision = capture.decision
                    if config.reset_policy.required_after(decision):
                        runtimes.adjust_position(receiver)
                        console.success("Robot is at Reset position; finalizing the episode")
                    result = _complete_interactive_episode(
                        sink,
                        captured_frames=capture.stored_frames,
                        decision=decision,
                    )
                _report_episode_result(result, episode_index=episode_index)
                if result.decision is EpisodeDecision.QUIT:
                    break
                results.append(result)
                if result.decision is EpisodeDecision.SAVE:
                    episode_index += 1

    announce_collection_summary(
        saved=sum(item.decision is EpisodeDecision.SAVE for item in results),
        discarded=sum(item.decision is EpisodeDecision.DISCARD for item in results),
        saved_frames=sum(
            item.frame_count for item in results if item.decision is EpisodeDecision.SAVE
        ),
    )
    return tuple(results)


def _complete_interactive_episode(
    sink: DirectLeRobotEpisode,
    *,
    captured_frames: int,
    decision: EpisodeDecision,
) -> EpisodeResult:
    if captured_frames == 0:
        sink.discard()
        if decision is EpisodeDecision.SAVE:
            console.warning("Empty episode discarded instead of publishing")
            decision = EpisodeDecision.DISCARD
        return EpisodeResult(decision, 0, None)
    action = "Saving episode and encoding videos"
    if decision is not EpisodeDecision.SAVE:
        action = f"Discarding {captured_frames} captured frames"
    console.step(action)
    return complete_episode(
        sink=sink,
        frame_count=captured_frames,
        decision=decision,
    )


def _report_episode_result(result: EpisodeResult, *, episode_index: int) -> None:
    announce_episode_outcome(
        episode_index=episode_index,
        decision=result.decision,
        frame_count=result.frame_count,
        dataset_root=str(result.dataset_root) if result.dataset_root is not None else None,
    )


def _wait_for_episode_start(
    reset_position: Callable[[], None],
    require_runtime: Callable[[], None],
    read_command: Callable[[], str | None] | None = None,
    *,
    episode_index: int = 0,
) -> bool:
    """Wait until the operator confirms the teleoperated episode start pose."""

    if (
        not callable(reset_position)
        or not callable(require_runtime)
        or (read_command is not None and not callable(read_command))
    ):
        raise TypeError("episode-start callbacks must be callable")
    if read_command is None:
        read_command = _poll_stdin_line
    console.step(L1_COLLECTION_INTERACTION.start_notice(episode_index))
    while True:
        announce_input(L1_COLLECTION_INTERACTION.start_action_ids)
        require_runtime()
        command = read_command()
        if command is None:
            time.sleep(0.05)
            continue
        command = command.strip().lower()
        if command in {"r", "reset"}:
            reset_position()
            console.step(L1_COLLECTION_INTERACTION.start_notice(episode_index))
            continue
        try:
            decision = normalize_collection_start(command)
        except ValueError:
            console.warning("Press Enter to start, enter r to reset, or enter q to quit")
            continue
        if decision is EpisodeDecision.QUIT:
            return False
        console.success("Operator confirmed the episode start pose")
        return True


def reset_managed_teleoperation(config: CollectionConfig) -> None:
    """Run startup alignment for the selected sides, then shut them down."""

    factory = default_runtime_factory()
    if factory is ManagedXAirRuntimes and config.system.teleoperation.blockers:
        blockers = ", ".join(config.system.teleoperation.blockers)
        raise RuntimeError(f"teleoperation reset is unavailable: {blockers}")
    factory.authorize()
    receiver = XAirStateReceiver(config.system, sides=config.teleoperation_sides)
    with receiver, factory(config) as runtimes:
        runtimes.wait_until_ready(receiver)
    console.success("Standalone teleoperation reset complete; startup alignment succeeded")


def _record_interactive_episode(
    *,
    samples: Iterable[tuple[CollectionSample, int]],
    assembler: SampleAssembler,
    sink: DirectLeRobotEpisode,
    task: str,
    episode_index: int = 0,
    target_fps: int,
    minimum_fps: float,
    leading_stillness: LeadingStillnessConfig,
) -> EpisodeCaptureReport:
    """Record until the operator explicitly saves, discards, or quits."""

    console.warning(L1_COLLECTION_INTERACTION.recording_notice(episode_index))
    announce_input(L1_COLLECTION_INTERACTION.recording_action_ids)
    status = console.LiveStatusLine()
    started = time.monotonic()
    captured = 0
    sampled = 0
    decision: EpisodeDecision | None = None
    trimmer = LeadingStillnessTrimmer[dict[str, object]](leading_stillness)
    announce_progress(
        "collection",
        "Recording episode",
        0,
        None,
        phase="capture",
        detail=f"minimum {minimum_fps:.2f} FPS",
        force=True,
    )
    try:
        for sample, now_ns in samples:
            command = _poll_stdin_line()
            if command is not None:
                try:
                    decision = normalize_episode_decision(command)
                except ValueError:
                    console.warning("Press Enter to save, enter d to discard, or enter q to quit")
                    announce_input(L1_COLLECTION_INTERACTION.recording_action_ids)
                else:
                    break
            validated = assembler.validate(sample, now_ns=now_ns)
            sampled += 1
            frame = validated.lerobot_frame(task=task)
            for ready in trimmer.push(frame, validated.action):
                sink.add_frame(ready)
                captured += 1
            phase = "recording" if trimmer.result.started else "waiting for motion"
            status.update(f"{phase.title()} · stored {captured} · sampled {sampled}")
            announce_progress(
                "collection",
                "Recording episode",
                captured,
                None,
                phase="capture",
                detail=f"stored {captured} · sampled {sampled}",
            )
    finally:
        status.close()
    elapsed_s = time.monotonic() - started
    effective_fps = sampled / elapsed_s if elapsed_s > 0 else 0.0
    if decision is None:
        raise RuntimeError("live sample stream ended before an operator decision")
    announce_progress(
        "collection",
        "Recording episode",
        captured,
        None,
        phase="complete" if decision is EpisodeDecision.SAVE else decision.value,
        detail=(f"{effective_fps:.2f} FPS · trimmed {trimmer.result.trimmed_frames}"),
        force=True,
    )
    report = EpisodeCaptureReport(
        episode_index=episode_index,
        sampled_frames=sampled,
        stored_frames=captured,
        trimmed_frames=trimmer.result.trimmed_frames,
        elapsed_s=elapsed_s,
        effective_fps=effective_fps,
        decision=decision,
    )
    announce_episode_capture(report)
    if sampled > 0 and effective_fps < minimum_fps:
        raise RuntimeError(
            f"capture rate {effective_fps:.2f} FPS is below the tracked "
            f"minimum {minimum_fps:.2f} FPS"
        )
    return report


def _poll_stdin_line() -> str | None:
    try:
        readable, _, _ = select.select([sys.stdin], [], [], 0)
    except (OSError, ValueError):
        return None
    if not readable:
        return None
    line = sys.stdin.readline()
    if line == "":
        return "q"
    return line.strip().lower()


def _preflight_cameras(cameras: CameraCaptureSource, config: CollectionConfig) -> None:
    validator = CameraSetValidator(
        config.system.cameras,
        roles=config.record_camera_roles,
    )
    for _ in range(3):
        available = cameras.capture(timeout_s=config.max_sample_age_s)
        try:
            samples = {role: available[role] for role in config.record_camera_roles}
        except KeyError as exc:
            raise RuntimeError(f"recording camera is missing: {exc.args[0]}") from exc
        validator.validate(
            {role: sample.metadata for role, sample in samples.items()},
            now_ns=time.monotonic_ns(),
        )


def _release_bimanual_startup(
    runtimes: list[_RuntimeProcess],
    *,
    timeout_s: float,
) -> None:
    if tuple(runtime.side for runtime in runtimes) != ("left", "right"):
        raise RuntimeError("bimanual startup requires exactly left and right runtimes")
    deadline = time.monotonic() + timeout_s
    status = console.LiveStatusLine()
    try:
        while not all(runtime.preflight_ready.is_set() for runtime in runtimes):
            for runtime in runtimes:
                returncode = runtime.process.poll()
                if returncode is not None:
                    detail = runtime.output[-1] if runtime.output else "no runtime output"
                    raise RuntimeError(
                        f"{runtime.side} teleoperation exited during motion-free preflight "
                        f"with status {returncode}: {detail}"
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                waiting = ", ".join(
                    runtime.side for runtime in runtimes if not runtime.preflight_ready.is_set()
                )
                raise TimeoutError(
                    f"motion-free bimanual preflight did not complete within {timeout_s:.1f}s; "
                    f"waiting for {waiting}"
                )
            status.update(
                f"Waiting for both motion-free arm preflights · {timeout_s - remaining:4.1f}s"
            )
            time.sleep(min(0.05, remaining))

        for runtime in runtimes:
            if runtime.process.poll() is not None:
                raise RuntimeError(
                    f"{runtime.side} teleoperation exited before bimanual startup release"
                )
            if runtime.process.stdin is None or runtime.process.stdin.closed:
                raise RuntimeError(f"{runtime.side} teleoperation startup gate is unavailable")
        for runtime in runtimes:
            try:
                runtime.process.stdin.write("START\n")
                runtime.process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(
                    f"cannot release {runtime.side} teleoperation startup gate"
                ) from exc
        for runtime in runtimes:
            runtime.process.stdin.close()
    finally:
        status.close()
    console.success("Both motion-free arm preflights passed; releasing bimanual startup")


def _pump_runtime_output(
    side: str,
    stream: TextIO,
    output: deque[str],
    preflight_ready: threading.Event | None = None,
) -> None:
    for raw in stream:
        line = raw.strip()
        if not line:
            continue
        output.append(line)
        if preflight_ready is not None and line == f"PASS x_air {side} motion-free preflight ready":
            preflight_ready.set()
        match = _LEVEL.fullmatch(line)
        if match is not None:
            console.emit(match.group(1), f"{side.upper():>5} · {match.group(2)}")


def _signal_runtime(sudo: tuple[str, ...], process_group: int, *, signal_name: str) -> None:
    subprocess.run(
        (
            *sudo,
            "kill",
            f"-{signal_name}",
            "--",
            f"-{process_group}",
        ),
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
