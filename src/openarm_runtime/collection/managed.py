"""Managed OpenArm OSS teleoperation and camera orchestration for episode collection."""

from __future__ import annotations

import select
import signal
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Protocol

from embodied_ops import (
    EpisodeCaptureReport,
    EpisodeDecision,
    LeadingStillnessConfig,
    LeadingStillnessTrimmer,
    announce_collection_session,
    announce_collection_summary,
    announce_episode_capture,
    announce_episode_outcome,
    collection_export_lock,
    normalize_collection_start,
    normalize_episode_decision,
)
from embodied_ops.export_queue import load_recording_manifest
from embodied_ops.operator_panel import announce_input, announce_progress

from .. import console
from ..camera_service import CameraServiceController
from ..cameras import CameraContractError, CameraSetValidator
from ..teleoperation import ManagedOpenArmRuntime, TeleopStateReceiver
from .capture import CaptureWriter
from .configuration import CollectionConfig
from .dataset import (
    identity_from_config,
    inspect_direct_dataset,
    provenance_from_config,
)
from .export_queue import pending_exports, run_job
from .interaction import L1_COLLECTION_INTERACTION, LONG_TAKE_ACTIONS
from .orchestration import EpisodeResult
from .raw_index import append_event
from .raw_recording import RawEpisodeRecorder
from .schema import (
    CameraSample,
    CollectionContractError,
    SampleAssembler,
    normalize_task,
)


class RuntimeSession(Protocol):
    def __init__(self, config: CollectionConfig) -> None: ...

    def __enter__(self) -> RuntimeSession: ...

    def __exit__(self, exc_type, exc, traceback) -> None: ...

    def wait_until_ready(self, receiver: TeleopStateReceiver) -> None: ...

    def require_running(self) -> None: ...

    def adjust_position(self, receiver: TeleopStateReceiver) -> None: ...


class CameraCaptureSource(Protocol):
    def latest(self) -> dict[str, CameraSample]: ...


def default_runtime_factory() -> type[RuntimeSession]:
    """Return the unified OpenArm OSS 150 Hz runtime."""
    return ManagedOpenArmRuntime


def collect_managed_session(
    config: CollectionConfig,
    *,
    experiment: str,
    task: str,
    runtime_factory: type[RuntimeSession] | None = None,
) -> tuple[EpisodeResult, ...]:
    """Collect operator-bounded raw episodes queued for idle LeRobot export."""

    with collection_export_lock(config.dataset_root.parent, wait_s=30.0):
        results = _collect_managed_session_locked(
            config,
            experiment=experiment,
            task=task,
            runtime_factory=runtime_factory,
        )
    saved_takes = [
        item.dataset_root
        for item in results
        if item.decision is EpisodeDecision.SAVE and item.dataset_root is not None
    ]
    if config.recording_mode == "episode" and saved_takes and sys.stdin.isatty():
        console.step(f"Exporting {len(saved_takes)} saved raw take(s) to LeRobot v3")
        for take in saved_takes:
            run_job(config, take)
    return results


@contextmanager
def _finish_on_signal(enabled):
    """Let the capture loop stop between samples. Do not interrupt fsync or parking."""
    requested = False

    def request_stop(signum, frame):
        nonlocal requested
        requested = True

    previous = {}
    try:
        if enabled and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, request_stop)
        yield lambda: requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _collect_managed_session_locked(
    config: CollectionConfig,
    *,
    experiment: str,
    task: str,
    runtime_factory: type[RuntimeSession] | None = None,
) -> tuple[EpisodeResult, ...]:
    if runtime_factory is None:
        runtime_factory = default_runtime_factory()
    task = normalize_task(task)
    identity = identity_from_config(config, experiment)
    provenance = provenance_from_config(config)
    long_take = config.recording_mode == "long_take"
    if long_take:
        # A previous export failure must not prevent acquisition.
        episode_index = 0
    else:
        episode_index = _next_episode(config, experiment, task, identity, provenance)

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
    console.step("Starting or verifying persistent camera service")
    camera_status = CameraServiceController(config.system).start()
    console.success(
        f"Camera service ready · preview port "
        f"{config.system.camera_preview.port} · pid {camera_status.pid}"
    )
    console.step("Authorizing realtime lifecycle")
    if hasattr(runtime_factory, "authorize"):
        runtime_factory.authorize()
    receiver = TeleopStateReceiver(config.system, sides=config.teleoperation_sides)
    from .live import LiveCollectionSource

    source = LiveCollectionSource(
        config,
        state_source=receiver,
    )
    results: list[EpisodeResult] = []

    console.step("Preflighting state socket and recorded cameras")
    with source:
        _preflight_cameras(source.camera_source, config)
        console.success("Recorded cameras are fresh, synchronized, and ready")
        with _finish_on_signal(long_take) as stopping, runtime_factory(config) as runtimes:
            if long_take and isinstance(runtimes, ManagedOpenArmRuntime):
                runtimes.wait_until_ready(receiver, stopping=stopping)
            else:
                runtimes.wait_until_ready(receiver)
            if stopping():
                return ()
            if long_take:
                source.resume_after_home()
            elif config.reset_policy.before_collection:
                runtimes.adjust_position(receiver)
                console.success("Pre-collection Reset complete")
            while not stopping():
                if not long_take:
                    if not _wait_for_episode_start(
                        lambda: runtimes.adjust_position(receiver),
                        runtimes.require_running,
                        episode_index=episode_index,
                    ):
                        break
                    console.step("Rechecking cameras after operator confirmation")
                    _preflight_cameras(source.camera_source, config)
                    console.success("Recorded cameras are fresh, synchronized, and ready to record")
                sink = RawEpisodeRecorder(
                    config=config,
                    experiment=experiment,
                    task=task,
                    preserve_on_error=True,
                    automatic_export=not long_take,
                )
                console.step("Preparing raw episode recording")
                with sink:
                    capture = _record_interactive_episode(
                        samples=source,
                        stopping=stopping,
                        reset_position=lambda: runtimes.adjust_position(receiver),
                        require_running=runtimes.require_running,
                        assembler=SampleAssembler(config),
                        sink=sink,
                        task=task,
                        episode_index=episode_index,
                        target_fps=config.fps,
                        minimum_fps=config.minimum_capture_fps,
                        leading_stillness=config.leading_stillness,
                    )
                    decision = capture.decision
                    result = _complete_interactive_episode(
                        sink,
                        captured_frames=capture.sampled_frames,
                        decision=decision,
                    )
                if not long_take and config.reset_policy.required_after(result.decision):
                    runtimes.adjust_position(receiver)
                _report_episode_result(result, episode_index=episode_index)
                if result.decision is EpisodeDecision.SAVE:
                    announce_progress(
                        "raw-saved",
                        "Raw recording saved",
                        result.frame_count,
                        None,
                        phase="saved",
                        detail=(
                            f"Saved raw take ({result.frame_count} frames) · "
                            + (
                                "ready for offline slicing"
                                if long_take
                                else "queued for background LeRobot export"
                            )
                        ),
                        force=True,
                    )
                if result.decision is EpisodeDecision.QUIT:
                    break
                results.append(result)
                if long_take:
                    break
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
    sink: RawEpisodeRecorder,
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
    if decision is EpisodeDecision.SAVE:
        console.step(f"Finalizing raw take ({captured_frames} frames)")
        return EpisodeResult(decision, captured_frames, sink.commit())
    if sink.long_take:
        sink.interrupt()
        console.warning(f"Interrupted take retained for review at {sink.recording_dir}")
        return EpisodeResult(decision, captured_frames, sink.recording_dir)
    console.step(f"Discarding {captured_frames} captured frames")
    sink.discard()
    return EpisodeResult(decision, captured_frames, None)


def _report_episode_result(result: EpisodeResult, *, episode_index: int) -> None:
    if result.dataset_root is not None and result.decision is not EpisodeDecision.SAVE:
        return  # The shared discard message assumes the staging directory was removed.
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
    announce_input(L1_COLLECTION_INTERACTION.start_action_ids, phase="ready")
    while True:
        require_runtime()
        command = read_command()
        if command is None:
            time.sleep(0.05)
            continue
        command = command.strip().lower()
        if command in {"r", "reset"}:
            reset_position()
            announce_input(L1_COLLECTION_INTERACTION.start_action_ids, phase="ready")
            console.step(L1_COLLECTION_INTERACTION.start_notice(episode_index))
            continue
        try:
            decision = normalize_collection_start(command)
        except ValueError:
            announce_input(L1_COLLECTION_INTERACTION.start_action_ids, phase="ready")
            console.warning("Press Enter to start, enter r to reset, or enter q to quit")
            continue
        if decision is EpisodeDecision.QUIT:
            return False
        announce_input((), phase="preparing")
        console.success("Operator confirmed the episode start pose")
        return True


def reset_managed_teleoperation(config: CollectionConfig) -> None:
    """Run startup alignment for the selected sides, then shut them down."""

    factory = default_runtime_factory()
    factory.authorize()
    receiver = TeleopStateReceiver(config.system, sides=config.teleoperation_sides)
    with receiver, factory(config) as runtimes:
        runtimes.wait_until_ready(receiver)
    console.success("Standalone teleoperation reset complete; startup alignment succeeded")


def _record_interactive_episode(
    *,
    samples,
    stopping: Callable[[], bool] = lambda: False,
    reset_position: Callable[[], None] | None = None,
    read_command: Callable[[], str | None] | None = None,
    require_running: Callable[[], None] | None = None,
    assembler: SampleAssembler,
    sink: RawEpisodeRecorder,
    task: str,
    episode_index: int = 0,
    target_fps: int,
    minimum_fps: float,
    leading_stillness: LeadingStillnessConfig,
) -> EpisodeCaptureReport:
    """Record raw samples until the operator explicitly saves, discards, or quits."""

    from .live import LiveCollectionSource

    del task
    console.warning(
        "Recording long take · r returns to Ready · Enter or q saves and stops"
        if sink.long_take
        else L1_COLLECTION_INTERACTION.recording_notice(episode_index)
    )
    actions = L1_COLLECTION_INTERACTION.recording_action_ids
    if sink.long_take:
        actions = LONG_TAKE_ACTIONS if reset_position else ("save",)
    announce_input(actions, phase="recording")
    trimmer = LeadingStillnessTrimmer[None](leading_stillness)
    announce_progress("collection", "Recording", episode_index, None, phase="recording", force=True)
    status = console.LiveStatusLine()
    decision = None
    try:
        with CaptureWriter(sink) as writer:

            def timeout(error):
                if require_running:
                    require_running()
                writer.reject(error)

            live = samples if isinstance(samples, LiveCollectionSource) else None
            if live is not None:
                samples = samples.samples(
                    camera_paced=all(
                        s.fps == target_fps for s in sink.config.recording_camera_streams
                    ),
                    on_camera_timeout=timeout if sink.long_take else None,
                )
            stream = iter(samples)
            while not stopping():
                try:
                    sample, now_ns = next(stream)
                except StopIteration:
                    break
                except TimeoutError:
                    if stopping():
                        break
                    raise
                if require_running:
                    require_running()
                command = "save" if stopping() else (read_command or _poll_stdin_line)()
                if sink.long_take and command in ("r", "reset") and reset_position:
                    announce_input((), phase="preparing", detail="Returning to Ready")
                    writer.drain()
                    sink.checkpoint()
                    if stopping():
                        break
                    started = time.monotonic()
                    boundary = {"frame": writer.n}
                    append_event(sink.recording_dir, {"kind": "reset_start", **boundary}, sync=True)
                    reset_position()
                    if live is not None:
                        live.resume_after_home()
                    assembler = SampleAssembler(sink.config)
                    writer.resume_after_reset(started)
                    append_event(sink.recording_dir, {"kind": "reset_end", **boundary}, sync=True)
                    if stopping():
                        decision = EpisodeDecision.SAVE
                        break
                    announce_input(actions, phase="recording")
                    continue
                if command is not None:
                    try:
                        decision = normalize_episode_decision(command)
                    except ValueError:
                        announce_input(actions, phase="recording")
                    else:
                        if sink.long_take and decision is EpisodeDecision.QUIT:
                            decision = EpisodeDecision.SAVE
                        announce_input((), phase="saving")
                        break
                try:
                    validated = assembler.validate(sample, now_ns=now_ns)
                except (CameraContractError, CollectionContractError, RuntimeError) as error:
                    if not sink.long_take or not any(
                        s in str(error)
                        for s in (
                            "stale",
                            "skew",
                            "not synchronized",
                            "did not increase",
                            "in the future",
                        )
                    ):
                        raise
                    writer.reject(error)
                    continue
                writer.submit(sample, validated, now_ns)
                trimmer.push(None, validated.action)
                info = writer.progress()
                if info:
                    detail = (
                        f"{info['fps']:.1f} fps · {writer.n} acquired · {info['durable']} durable · "
                        f"queue {info['queue']} · {info['free_gb']} GB free · "
                        + " ".join(f"{r}={n}" for r, n in info["gaps"].items())
                    )
                    status.update(detail)
                    announce_progress(
                        "capture",
                        "Elapsed",
                        int(info["elapsed_s"]),
                        None,
                        phase="recording",
                        detail=detail,
                    )
            if stopping() and decision is None:
                decision = EpisodeDecision.SAVE
                announce_input((), phase="saving")
            elapsed = time.monotonic() - writer.started - writer.paused_s
            fps = writer.n / elapsed if elapsed else 0.0
            writer.health.update(effective_fps=round(fps, 3), low_fps=fps < minimum_fps)
    finally:
        status.close()
    if decision is None:
        raise RuntimeError("live sample stream ended before an operator decision")
    report = EpisodeCaptureReport(
        episode_index,
        writer.n,
        trimmer.result.emitted_frames,
        trimmer.result.trimmed_frames,
        elapsed,
        fps,
        decision,
    )
    announce_episode_capture(report)
    if writer.n and fps < minimum_fps and not sink.long_take:
        raise RuntimeError(f"capture rate {fps:.2f} FPS is below {minimum_fps:.2f} FPS")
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


def _next_episode(config, experiment, task, identity, provenance):
    existing = inspect_direct_dataset(
        identity,
        expected_task=task,
        expected_provenance=provenance,
    )
    queued_for_experiment = 0
    for path in pending_exports(config):
        if path.parent.name != experiment:
            continue
        manifest = load_recording_manifest(path)
        if manifest is not None and manifest.get("task") not in (None, task):
            raise ValueError(
                f"experiment '{experiment}' already has pending raw takes for task "
                f"{manifest.get('task')!r} (requested {task!r}); use a new experiment name"
            )
        queued_for_experiment += 1
    return existing.total_episodes + queued_for_experiment
