"""Managed OpenArm OSS teleoperation and camera orchestration for episode collection."""

from __future__ import annotations

import select
import sys
import time
from collections.abc import Callable, Iterable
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
from embodied_ops.operator_panel import announce_input, announce_progress

from .. import console
from ..camera_service import CameraServiceController
from ..cameras import CameraSetValidator
from ..teleoperation import ManagedOpenArmRuntime, TeleopStateReceiver
from .configuration import CollectionConfig
from .dataset import (
    identity_from_config,
    inspect_direct_dataset,
    provenance_from_config,
)
from .export_queue import pending_exports, run_job
from .interaction import L1_COLLECTION_INTERACTION
from .orchestration import EpisodeResult
from .raw_recording import RawEpisodeRecorder
from .schema import CameraSample, CollectionSample, SampleAssembler, normalize_task
from embodied_ops.export_queue import load_recording_manifest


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
    if saved_takes and sys.stdin.isatty():
        console.step(f"Exporting {len(saved_takes)} saved raw take(s) to LeRobot v3")
        for take in saved_takes:
            run_job(config, take)
    return results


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
    console.step("Validating the atomic dataset destination")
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
    episode_index = existing.total_episodes + queued_for_experiment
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
                sink = RawEpisodeRecorder(
                    config=config,
                    experiment=experiment,
                    task=task,
                )
                console.step("Preparing raw episode recording")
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
                        console.success("Robot is at Reset position; finalizing the raw take")
                    result = _complete_interactive_episode(
                        sink,
                        captured_frames=capture.sampled_frames,
                        decision=decision,
                    )
                _report_episode_result(result, episode_index=episode_index)
                if result.decision is EpisodeDecision.SAVE:
                    announce_progress(
                        "raw-saved",
                        "Raw recording saved",
                        None,
                        None,
                        phase="saved",
                        detail=(
                            f"Saved raw take ({result.frame_count} frames) · "
                            "queued for background LeRobot export"
                        ),
                        force=True,
                    )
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
        console.step(f"Finalizing raw take ({captured_frames} frames) and queueing LeRobot export")
        return EpisodeResult(decision, captured_frames, sink.commit())
    console.step(f"Discarding {captured_frames} captured frames")
    sink.discard()
    return EpisodeResult(decision, captured_frames, None)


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
    factory.authorize()
    receiver = TeleopStateReceiver(config.system, sides=config.teleoperation_sides)
    with receiver, factory(config) as runtimes:
        runtimes.wait_until_ready(receiver)
    console.success("Standalone teleoperation reset complete; startup alignment succeeded")


def _record_interactive_episode(
    *,
    samples: Iterable[tuple[CollectionSample, int]],
    assembler: SampleAssembler,
    sink: RawEpisodeRecorder,
    task: str,
    episode_index: int = 0,
    target_fps: int,
    minimum_fps: float,
    leading_stillness: LeadingStillnessConfig,
) -> EpisodeCaptureReport:
    """Record raw samples until the operator explicitly saves, discards, or quits."""

    del task, target_fps
    console.warning(L1_COLLECTION_INTERACTION.recording_notice(episode_index))
    announce_input(L1_COLLECTION_INTERACTION.recording_action_ids, phase="recording")
    status = console.LiveStatusLine()
    started = time.monotonic()
    motion_frames = 0
    sampled = 0
    cam_skews_ms: list[float] = []
    robot_cam_skews_ms: list[float] = []
    decision: EpisodeDecision | None = None
    trimmer = LeadingStillnessTrimmer[None](leading_stillness)
    announce_progress(
        "collection",
        "Recording episode",
        episode_index,
        None,
        phase="recording",
        detail=f"minimum {minimum_fps:.2f} FPS",
        force=True,
    )
    announce_progress("capture", "Elapsed", 0, None, phase="recording", force=True)
    try:
        for sample, now_ns in samples:
            command = _poll_stdin_line()
            if command is not None:
                try:
                    decision = normalize_episode_decision(command)
                except ValueError:
                    console.warning("Press Enter to save, enter d to discard, or enter q to quit")
                    announce_input(L1_COLLECTION_INTERACTION.recording_action_ids, phase="recording")
                else:
                    break
            validated = assembler.validate(sample, now_ns=now_ns)
            sampled += 1
            cam_ts = [cam.metadata.monotonic_ns for cam in sample.cameras.values()]
            if cam_ts:
                cam_skews_ms.append((max(cam_ts) - min(cam_ts)) / 1_000_000.0)
                obs_ns = sample.observation.metadata.monotonic_ns
                robot_cam_skews_ms.append(max(abs(ts - obs_ns) for ts in cam_ts) / 1_000_000.0)
            sink.add_sample(validated, monotonic_ns=now_ns)
            motion_frames += len(trimmer.push(None, validated.action))
            elapsed_now = int(time.monotonic() - started)
            phase = "recording" if trimmer.result.started else "waiting for motion"
            status.update(f"{phase.title()} · raw {sampled} · active {motion_frames}")
            announce_progress(
                "capture",
                "Elapsed",
                elapsed_now,
                None,
                phase="recording",
                detail=f"{sampled} raw frames",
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
        episode_index,
        None,
        phase="complete" if decision is EpisodeDecision.SAVE else decision.value,
        detail=f"{effective_fps:.2f} FPS · {sampled} raw frames",
        force=True,
    )
    report = EpisodeCaptureReport(
        episode_index=episode_index,
        sampled_frames=sampled,
        stored_frames=motion_frames,
        trimmed_frames=trimmer.result.trimmed_frames,
        elapsed_s=elapsed_s,
        effective_fps=effective_fps,
        decision=decision,
    )
    if cam_skews_ms:
        sorted_cam = sorted(cam_skews_ms)
        sorted_rc = sorted(robot_cam_skews_ms)
        p50_cam = sorted_cam[len(sorted_cam) // 2]
        p95_cam = sorted_cam[min(len(sorted_cam) - 1, round(0.95 * (len(sorted_cam) - 1)))]
        max_cam = sorted_cam[-1]
        p95_rc = sorted_rc[min(len(sorted_rc) - 1, round(0.95 * (len(sorted_rc) - 1)))]
        max_rc = sorted_rc[-1]
        console.step(
            f"Sync health · cam skew p50={p50_cam:.2f}ms p95={p95_cam:.2f}ms max={max_cam:.2f}ms "
            f"· robot-cam p95={p95_rc:.2f}ms max={max_rc:.2f}ms"
        )
        set_health = getattr(sink, "set_episode_health", None)
        if callable(set_health):
            set_health(
                {
                    "sampled_frames": sampled,
                    "stored_frames": motion_frames,
                    "effective_fps": round(effective_fps, 2),
                    "cam_skew_p50_ms": round(p50_cam, 3),
                    "cam_skew_p95_ms": round(p95_cam, 3),
                    "cam_skew_max_ms": round(max_cam, 3),
                    "robot_cam_skew_p95_ms": round(p95_rc, 3),
                    "robot_cam_skew_max_ms": round(max_rc, 3),
                }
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
