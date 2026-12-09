"""Resident right-Follower task orchestration; never opens CAN or owns motors.

The original automatic owner handles the real-time loop. This module schedules
bounded targets, consumes its feedback and uses the existing prediction client.
Normal completion returns to the saved task pose and keeps that owner alive.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Lock

from .contracts import NamedJointVector, SampleMetadata, feature_names_for_sides
from .pi0_inference import (
    ObservationAlignmentError,
    Pi0ObservationBuilder,
    Pi0PredictionClient,
    Pi0Spec,
)

FEATURES = feature_names_for_sides(("right",))
ALIGNMENT_RETRY_S = 0.1
RECORD_POLICY_VIDEO = False
SAVE_TASK_LOGS = False


def persist_task_session(task) -> bool:
    return SAVE_TASK_LOGS or getattr(task, "id", None) in {
        "push-spring",
        "wipe-board",
        "wipe-board-unified",
    }


def record_task_video(task) -> bool:
    return RECORD_POLICY_VIDEO or getattr(task, "id", None) in {
        "push-spring",
        "wipe-board",
        "wipe-board-unified",
    }


def volatile_task_session(output: Path) -> Path:
    """Use a RAM-backed session for control files when task logs are disabled."""
    key = hashlib.sha256(str(output.resolve()).encode()).hexdigest()
    return Path("/run/vlai-l1/task-sessions") / key / "session"


def wipe_board_run(session: Path, *, next_run: bool = False) -> Path:
    """Resolve the latest run or allocate a new child of one wipe-board session."""
    if session.is_symlink() or (session.exists() and not session.is_dir()):
        raise ValueError("wipe-board session must be a real directory")
    runs = session / "runs"
    children = (
        sorted(path for path in runs.glob("run-[0-9][0-9][0-9][0-9]") if path.is_dir())
        if runs.is_dir() and not runs.is_symlink()
        else []
    )
    if runs.is_symlink():
        raise ValueError("wipe-board runs directory must not be a symlink")
    current = children[-1] if children else session
    if not next_run:
        return current
    if not session.exists():
        return session
    status_path = current / "task-status.json"
    if not status_path.is_file():
        raise ValueError(f"existing wipe-board run has no terminal status: {current}")
    status = json.loads(status_path.read_text())
    if status.get("phase") != "stopped" or status.get("disabled_verified") is not True:
        raise ValueError("previous wipe-board owner has not stopped with verified disable")
    next_index = int(children[-1].name[4:]) + 1 if children else 1
    if next_index > 9999:
        raise ValueError("wipe-board run index exhausted")
    runs.mkdir(exist_ok=True)
    return runs / f"run-{next_index:04d}"


def check_target(config, target):
    """Check the actual motor/joint contract; no diagnostic excursion gate."""
    if len(target) != 8:
        raise ValueError("eight joint targets required")
    bounds = config.teleoperation.joint_safety.for_side("right")
    for i, q in enumerate(target):
        lo, hi = (
            (bounds.min_deg[i], bounds.max_deg[i])
            if i < 7
            else (
                -math.degrees(config.follower_feedback.right[i].position_max_rad),
                math.degrees(config.follower_feedback.right[i].position_max_rad),
            )
        )
        if not math.isfinite(q) or not lo <= q <= hi:
            raise ValueError(f"task target outside bounds: {FEATURES[i]}")


def transit_duration(config, policy, origin, target):
    """Use the needed original smooth-move duration, not a fixed 240-second wait."""
    check_target(config, target)
    delta = max(abs(a - b) for a, b in zip(origin, target, strict=True))
    seconds = max(
        1 / config.teleoperation.publish_hz,
        1.875 * delta / policy["maximum_reference_speed_deg_s"],
        math.sqrt(
            (10 * math.sqrt(3) / 3) * delta / policy["maximum_reference_acceleration_deg_s2"]
        ),
    )
    # Round upward to a control tick, keeping native derivative checks identical.
    return (
        math.ceil(seconds * config.teleoperation.publish_hz) + 1
    ) / config.teleoperation.publish_hz


def render_task_spec(config, policy, task):
    from .teleoperation.automatic import render_native_spec

    # Retain motor identities, PD gains and physical feedback protection.
    # Diagnostic waypoint/excursion fields do not constrain the policy stream.
    base = dict(policy)
    base.pop("tracking_error_action", None)  # Older task policies still load.
    torque_action = base.pop("torque_limit_action", "stop")
    if torque_action not in ("stop", "warn"):
        raise ValueError("torque_limit_action must be stop or warn")
    can_receive_action = base.pop("can_receive_error_action", "stop")
    if can_receive_action not in ("stop", "warn_one_rx"):
        raise ValueError("can_receive_error_action must be stop or warn_one_rx")
    torque_grace = base.pop("torque_grace_seconds", 0)
    torque_ratio = base.pop("torque_hard_limit_ratio", 1.0)
    if torque_grace and (
        torque_action != "stop" or not 0 < torque_grace <= 0.5 or not 1 < torque_ratio <= 1.2
    ):
        raise ValueError("invalid task torque grace")
    position_gains = base.pop("position_gains", None)
    base.pop("waypoints_deg", None)
    base["kind"] = "isolated_right_follower_diagnostic_v1"
    base["active_motor"] = "joint_4"
    text = render_native_spec(config, base, position_gains=position_gains, task=True)
    lines = text.splitlines()
    lines[0] = "VLAI_RIGHT_FOLLOWER_TASK_V6"
    s = task.settings
    lines.append(
        " ".join(
            map(
                str,
                (
                    round(config.teleoperation.state_timeout_s * 1e9),
                    round(s["observation_max_age_s"] * 1e9),
                    round(s["producer_timeout_s"] * 1e9),
                ),
            )
        )
    )
    lines[-1] += f" {torque_action} {can_receive_action}"
    if torque_grace:
        lines[0] = "VLAI_RIGHT_FOLLOWER_TASK_V7"
        lines[-1] += f" {round(torque_grace * 1e9)} {torque_ratio}"
    return "\n".join(lines) + "\n"


class LivePredictor:
    """One worker owns model/camera IPC; it cannot write any motor command."""

    def __init__(self, config, task, history, *, output=None):
        self.config, self.task, self.history = config, task, history
        self.output = Path(output) if output is not None else None
        self.predictions_path = None
        self.recording = None
        if record_task_video(task) and self.output is not None:
            from .policy_recording import PolicyRecording

            self.recording = PolicyRecording(config, self.output)
        self.kind = task.expected_checkpoint["kind"]
        spec = Pi0Spec.load(task.inference_spec, kind=self.kind)
        policy_age = task.settings.get(
            "policy_observation_max_age_s", task.settings["observation_max_age_s"]
        )
        self.spec = replace(
            spec,
            response_timeout_s=(
                spec.response_timeout_s
                if policy_age is None
                else min(spec.response_timeout_s, policy_age)
            ),
        )
        self.client = None
        self.cameras = None
        self.unified = None
        self._new_episode = True
        self._episode_active = True
        self.builder = Pi0ObservationBuilder(
            config,
            spec,
            task=task.prompt,
            distance_cm=task.distance_cm,
            target_mass_g=task.target_mass_g,
            target_force_n=getattr(task, "target_force_n", None),
            allow_language_only=True,
        )

    def begin_episode(self):
        if self.recording is not None:
            self.recording.start()
            if persist_task_session(self.task):
                self.predictions_path = self.recording.path / "predictions.jsonl"
        elif persist_task_session(self.task) and self.output is not None:
            self.predictions_path = self.output / f"predictions-{time.time_ns()}.jsonl"
        # Serial I/O and history reset happen in the predictor worker.
        self._new_episode = True
        self._episode_active = True

    def check_recording(self):
        if self.recording is not None:
            self.recording.check()

    def end_episode(self):
        if self.recording is not None:
            self.recording.stop()
        self._episode_active = False
        if self.unified is not None:
            self.unified.stop()

    def __call__(self):
        try:
            return self._predict_once()
        except Exception:
            # No automatic retry. A later explicit policy request may open a
            # fresh session instead of getting stuck on a closed connection.
            self.close()
            raise

    def _predict_once(self):
        from .camera_ipc import RawCameraBridgeClient

        if self.recording is not None:
            self.recording.wait_ready()

        if self.client is None:
            self.client = (
                Pi0PredictionClient(self.spec)
                if self.kind == "pi0"
                else Pi0PredictionClient(self.spec, expected_kind=self.kind)
            ).__enter__()
            expected = self.task.expected_checkpoint
            actual = self.client.server_metadata.get("checkpoint", {})
            if actual != expected:
                self.client.close()
                self.client = None
                raise ValueError("prediction server checkpoint does not match this task")
            if (
                self.kind == "unified"
                and self.client.server_metadata.get("history_delivery") != "full_causal_prefix"
            ):
                raise ValueError("Unified server must accept a full causal history prefix")
            if self.kind == "unified":
                settings = json.loads((self.task.features_directory / "features.json").read_text())
                if self.client.server_metadata.get("history_capacity") != settings["capacity"]:
                    raise ValueError("Unified server/client history capacity mismatch")
                features = getattr(self.task, "unified_features", None)
                if features is not None:
                    metadata = self.client.server_metadata
                    expected_hash = hashlib.sha256(features.read_bytes()).hexdigest()
                    if metadata.get("features_sha256") != expected_hash:
                        raise ValueError("Unified server/client feature identity mismatch")
                    if self.task.target_mass_g is not None and metadata.get("task") != "pour_sand":
                        raise ValueError("pouring requires a mass-input prediction server")
                    if (
                        getattr(self.task, "target_force_n", None) is not None
                        and metadata.get("task") != "contact_force"
                    ):
                        raise ValueError("contact force requires a force-input prediction server")
                    if (
                        self.task.id == "wipe-board-unified"
                        and metadata.get("task") != "wipe_board"
                    ):
                        raise ValueError(
                            "Unified whiteboard requires the whiteboard prediction server"
                        )
            self.cameras = RawCameraBridgeClient(self.config).__enter__()
        if self.kind == "unified" and self._new_episode:
            from .unified_inference import UnifiedHistory

            if self.unified is not None:
                self.unified.close()
            self.unified = UnifiedHistory(
                self.config,
                self.history,
                features_directory=self.task.features_directory,
                force_log_path=(
                    self.output / f"force-{time.time_ns()}.csv"
                    if self.task.id in {"push-spring", "wipe-board-unified"}
                    and self.output is not None
                    else None
                ),
            ).start()
            if not self._episode_active:
                raise RuntimeError("Unified episode ended during history startup")
            self._new_episode = False
        observation, state = self._capture_observation()
        if not self._episode_active:
            raise RuntimeError("policy episode ended before prediction")
        prediction_started_ns = time.monotonic_ns()
        actions, _raw = self.client.predict(observation)
        if self.predictions_path is not None:
            with self.predictions_path.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "prediction_started_ns": prediction_started_ns,
                            "prediction_finished_ns": time.monotonic_ns(),
                            "observation_ns": observation.oldest_source_ns,
                            "alignment_retries": self.alignment_retries,
                            "alignment_retry_elapsed_s": self.alignment_retry_elapsed_s,
                            "last_alignment_error": self.last_alignment_error,
                            "measured_joint_deg": dict(state.values),
                            "checkpoint": self.task.expected_checkpoint,
                            "prompt": self.task.prompt,
                            **self.task.target_metadata,
                            "actions_deg": actions.tolist(),
                        }
                    )
                    + "\n"
                )
        return actions.tolist(), observation.oldest_source_ns

    def _capture_observation(self):
        """Retry only temporal matching, in the prediction worker, on new frames."""
        self.alignment_retries = 0
        self.alignment_retry_elapsed_s = 0.0
        self.last_alignment_error = None
        started = None
        images = self.cameras.capture(timeout_s=self.config.cameras.startup_timeout_s)
        while True:
            if not self._episode_active:
                raise RuntimeError("policy episode ended during observation alignment")
            try:
                result = self._build_observation(images)
            except ObservationAlignmentError as error:
                if self.unified is None:
                    raise
                if started is None:
                    started = time.monotonic()
                deadline = started + ALIGNMENT_RETRY_S
                stamps = {role: frame.metadata.monotonic_ns for role, frame in images.items()}
                detail = f"Unified alignment retry exhausted: cameras_ns={stamps}; {error}"
                self.last_alignment_error = str(error)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ObservationAlignmentError(detail) from error
                self.alignment_retries += 1
                try:
                    # capture() advances both camera sequences; no stale frame replay.
                    images = self.cameras.capture(timeout_s=remaining)
                except TimeoutError as timeout:
                    raise ObservationAlignmentError(detail) from timeout
                if time.monotonic() >= deadline:
                    raise ObservationAlignmentError(detail) from error
            else:
                if started is not None:
                    self.alignment_retry_elapsed_s = time.monotonic() - started
                    if self.alignment_retry_elapsed_s >= ALIGNMENT_RETRY_S:
                        raise ObservationAlignmentError("Unified alignment retry budget expired")
                return result

    def _build_observation(self, images):
        if self.unified is not None:
            self.builder.validate_camera_timestamps(images, now_ns=time.monotonic_ns())
        stamps = [images[r].metadata.monotonic_ns for r in ("agent", "wrist_right")]
        if self.unified is not None:
            # Use the latest camera as the causal cutoff. Using the earliest
            # adds camera-pair skew to the history's sampling lag unnecessarily.
            # The builder still enforces the same total image/joint skew bound.
            state, extra, force_source = self.unified.snapshot(max(stamps))
        else:
            state = self.history((min(stamps) + max(stamps)) // 2)
        try:
            observation = self.builder.build(state, images, now_ns=time.monotonic_ns())
        except ObservationAlignmentError as error:
            if self.unified is not None:
                raise ObservationAlignmentError(f"{error}; force_ns={force_source}") from error
            raise
        if self.unified is not None:
            task = getattr(self, "task", None)
            if (
                getattr(task, "id", None) == "wipe-board-unified"
                or getattr(task, "target_force_n", None) is not None
            ):
                import numpy as np

                count = int(extra["interaction_mask"].sum())
                extra["force_history_mask"] = np.arange(10) >= max(0, 10 - count)
            observation.payload.update(extra)
            observation = replace(
                observation, oldest_source_ns=min(observation.oldest_source_ns, force_source)
            )
        return observation, state

    def close(self):
        if self.recording is not None:
            self.recording.close()
        if self.unified is not None:
            self.unified.close()
            self.unified = None
        self._new_episode = True
        client, cameras = self.client, self.cameras
        self.client = self.cameras = None
        try:
            if client is not None:
                client.close()
        finally:
            if cameras is not None:
                cameras.__exit__(None, None, None)


class TaskController:
    """Single supervisor thread drives stages; model work runs separately.

    A rejected prediction clears only pending targets and holds after the current
    already-validated segment. Hardware faults still use the native disable path.
    No normal task state, action budget or finish request exits the motor owner.
    """

    def __init__(self, config, task, policy, output: Path, *, predictor=None):
        self.config, self.task, self.policy, self.output = config, task, policy, output
        self.phase = "starting"
        self.error = None
        self.state = None
        self.initial = None
        self.destination = None
        self.sequence = 0
        self.last_source = 0
        self.last_send = 0
        self.last_motion = 0
        self.awaiting_accept = 0
        self.start_sequence = None
        self.return_sequence = None
        self.parking_target = None
        self.arrival = None
        self._arrival_wait_started_ns = None
        self._settle_since_ns = None
        self._settle_last_ns = None
        self._settle_lo = self._settle_hi = None
        self.hold_needed = False
        self.finish_requested = False
        self.shutdown_requested = False
        self.actions_remaining = 0
        self.actions_sent = 0
        self.chunks_received = 0
        self.targets = deque()
        self._history = deque(maxlen=512)
        self._lock = Lock()
        self._future = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="task-prediction")
        self.predictor = predictor or LivePredictor(config, task, self.closest_state, output=output)

    def closest_state(self, stamp):
        """None selects the latest feedback after acquiring the cache lock."""
        with self._lock:
            if not self._history:
                raise RuntimeError("no Follower state available")
            if stamp is None:
                return self._history[-1]
            history = tuple(self._history)
        return min(history, key=lambda s: abs(s.metadata.monotonic_ns - stamp))

    def on_state(self, event):
        if event.get("state") != "task_state":
            return
        if self.state is not None and (
            event["owner_pid"] != self.state["owner_pid"]
            or event["monotonic_ns"] <= self.state["monotonic_ns"]
        ):
            raise ValueError("task owner changed or state timestamp regressed")
        q = event["q_deg"]
        if len(q) != 8 or any(not math.isfinite(v) for v in q):
            raise ValueError("malformed task feedback")
        torque_warnings = event.get("torque_warnings", [False] * 8)
        previous_torque_warnings = (self.state or {}).get("torque_warnings", [False] * 8)
        for i, active in enumerate(torque_warnings):
            if active and not previous_torque_warnings[i]:
                torque = event["torque_nm"][i]
                limit = self.policy["maximum_motor_torque_nm"][i]
                print(
                    f"WARN motor torque: {FEATURES[i]} abs({torque:.3f}) Nm exceeded "
                    f"{limit:.3f} Nm; continuing without disable",
                    flush=True,
                )
        self.state = event
        sample = NamedJointVector(
            dict(zip(FEATURES, q, strict=True)),
            SampleMetadata(event["monotonic_ns"], event["earliest_motor_response_ns"]),
            FEATURES,
        )
        with self._lock:
            if (
                not self._history
                or sample.metadata.monotonic_ns > self._history[-1].metadata.monotonic_ns
            ):
                self._history.append(sample)
        if self.initial is None:
            self.initial = list(q)
            self.destination = list(event["reference_deg"])
        if self.task.settings.get("arrival_mode") == "settled":
            self._update_settled_arrival(event)
        elif self.phase in ("going_to_start", "returning", "parking"):
            expected = (
                self.start_sequence if self.phase == "going_to_start" else self.return_sequence
            )
            if event["completed_sequence"] >= expected and event["phase"] == "holding":
                target = (
                    dict(zip(FEATURES, self.parking_target, strict=True))
                    if self.phase == "parking"
                    else self.task.pose["follower_deg"]
                )
                errors = {name: q[i] - target[name] for i, name in enumerate(FEATURES)}
                tolerances = {
                    name: self.task.settings.get(
                        "gripper_arrival_tolerance_deg" if i == 7 else "arrival_tolerance_deg",
                        self.task.settings.get(
                            "arrival_tolerance_deg", self.policy["maximum_tracking_error_deg"][i]
                        ),
                    )
                    for i, name in enumerate(FEATURES)
                }
                blocked = [name for name in FEATURES if abs(errors[name]) > tolerances[name]]
                if self._arrival_wait_started_ns is None:
                    self._arrival_wait_started_ns = event["monotonic_ns"]
                waited_s = (event["monotonic_ns"] - self._arrival_wait_started_ns) / 1e9
                timeout = self.task.settings.get("arrival_timeout_s")
                self.arrival = {
                    "stage": self.phase,
                    "target_deg": dict(target),
                    "error_deg": errors,
                    "tolerance_deg": tolerances,
                    "blocking_joints": blocked,
                    "settling_elapsed_s": waited_s,
                    "timeout_s": timeout,
                    "arrived": not blocked,
                }
                if not blocked:
                    self.phase = {
                        "going_to_start": "ready",
                        "returning": "returned_hold",
                        "parking": "parked_hold",
                    }[self.phase]
                    self._arrival_wait_started_ns = None
                elif timeout is not None and waited_s >= timeout:
                    detail = ", ".join(
                        f"{name}: error={errors[name]:.3f}deg, limit={tolerances[name]:g}deg"
                        for name in blocked
                    )
                    self.error = f"arrival timeout after {timeout:g}s ({self.phase}); {detail}"
                    # The native owner is already holding the requested endpoint.
                    # Keep its torque/heartbeats and guards; do not move or retry.
                    self.phase = "arrival_failed_hold"

    def _update_settled_arrival(self, event):
        transitions = {
            "going_to_start": "ready",
            "returning": "returned_hold",
            "parking": "parked_hold",
        }
        if self.phase not in (*transitions, *transitions.values(), "arrival_failed_hold"):
            return
        stage = self.phase if self.phase in transitions else (self.arrival or {}).get("stage")
        if stage not in transitions:
            return
        settings = self.task.settings
        expected = self.start_sequence if stage == "going_to_start" else self.return_sequence
        target = (
            dict(zip(FEATURES, self.parking_target, strict=True))
            if stage == "parking"
            else self.task.pose["follower_deg"]
        )
        q = event["q_deg"]
        now, stamp = event["monotonic_ns"], event["earliest_motor_response_ns"]
        timeout_ns = round(self.config.teleoperation.state_timeout_s * 1e9)
        fresh = 0 <= now - stamp <= timeout_ns
        motion_complete = (
            expected is not None
            and event["completed_sequence"] >= expected
            and event["phase"] == "holding"
            and event["pending_sequence"] == 0
            and all(
                abs(event["reference_deg"][i] - target[name]) <= 0.001
                for i, name in enumerate(FEATURES)
            )
        )
        velocity = event.get("velocity_deg_s", [])
        slow = (
            len(velocity) == 8
            and all(math.isfinite(v) for v in velocity)
            and max(map(abs, velocity)) <= settings.get("arrival_settle_speed_deg_s", 3.0)
        )
        continuous = self._settle_last_ns is None or 0 <= stamp - self._settle_last_ns <= timeout_ns
        self._settle_last_ns = stamp
        if not (fresh and motion_complete and slow and continuous):
            self._settle_since_ns = None
        else:
            if self._settle_since_ns is None:
                self._settle_since_ns = stamp
                self._settle_lo, self._settle_hi = list(q), list(q)
            self._settle_lo = [min(a, b) for a, b in zip(self._settle_lo, q, strict=True)]
            self._settle_hi = [max(a, b) for a, b in zip(self._settle_hi, q, strict=True)]
            if any(
                hi - lo > settings.get("arrival_settle_span_deg", 0.3)
                for lo, hi in zip(self._settle_lo, self._settle_hi, strict=True)
            ):
                self._settle_since_ns = stamp
                self._settle_lo, self._settle_hi = list(q), list(q)
        stable_s = 0 if self._settle_since_ns is None else (stamp - self._settle_since_ns) / 1e9
        arrived = self._settle_since_ns is not None and stable_s >= settings.get(
            "arrival_settle_seconds", 0.5
        )
        errors = {name: q[i] - target[name] for i, name in enumerate(FEATURES)}
        tolerances = {
            name: settings.get(
                "gripper_arrival_tolerance_deg" if i == 7 else "arrival_tolerance_deg",
                settings.get("arrival_tolerance_deg", self.policy["maximum_tracking_error_deg"][i]),
            )
            for i, name in enumerate(FEATURES)
        }
        warnings = [name for name in FEATURES if abs(errors[name]) > tolerances[name]]
        previous_warnings = (self.arrival or {}).get("warning_joints", [])
        if motion_complete:
            for name in warnings:
                if name not in previous_warnings:
                    print(
                        f"WARN start/park position: {name} error={errors[name]:.3f} deg; "
                        "position offset does not block settled arrival",
                        flush=True,
                    )
            if self._arrival_wait_started_ns is None:
                self._arrival_wait_started_ns = now
        else:
            self._arrival_wait_started_ns = None
        waited_s = (
            0
            if self._arrival_wait_started_ns is None
            else (now - self._arrival_wait_started_ns) / 1e9
        )
        self.arrival = {
            "mode": "settled",
            "stage": stage,
            "target_deg": dict(target),
            "error_deg": errors,
            "tolerance_deg": tolerances,
            "warning_joints": warnings if motion_complete else [],
            "blocking_joints": [],
            "motion_complete": motion_complete,
            "feedback_fresh": fresh,
            "velocity_within_limit": slow,
            "settled_for_s": stable_s,
            "settling_elapsed_s": waited_s,
            "timeout_s": settings.get("arrival_timeout_s"),
            "arrived": arrived,
        }
        if self.phase in transitions:
            if arrived:
                self.phase = transitions[stage]
                self.error = None
            elif (
                motion_complete
                and settings.get("arrival_timeout_s") is not None
                and waited_s >= settings["arrival_timeout_s"]
            ):
                self.error = f"settling timeout ({stage}); reference complete but fresh stationary feedback not confirmed"
                self.phase = "arrival_failed_hold"

    def request(self, operation, *, actions=None):
        if operation == "shutdown":
            self.shutdown_requested = True
        elif operation == "policy":
            if self.task.settings.get("arrival_mode") == "settled":
                arrival = self.arrival or {}
                eligible = self.phase in ("ready", "returned_hold", "arrival_failed_hold")
                fresh = self.state is not None and 0 <= time.monotonic_ns() - self.state[
                    "earliest_motor_response_ns"
                ] <= round(self.config.teleoperation.state_timeout_s * 1e9)
                if not (
                    eligible
                    and fresh
                    and arrival.get("arrived")
                    and arrival.get("stage") in ("going_to_start", "returning")
                ):
                    raise ValueError(
                        "policy requires completed preparation motion and fresh stationary feedback"
                    )
                if self.phase == "arrival_failed_hold":
                    self.phase = (
                        "ready" if arrival["stage"] == "going_to_start" else "returned_hold"
                    )
                    self.error = None
            if self.phase not in ("ready", "returned_hold"):
                detail = f": {self.error}" if self.phase == "arrival_failed_hold" else ""
                raise ValueError("policy requires arrival at the task start" + detail)
            if actions is not None and (type(actions) is not int or actions < 1):
                raise ValueError("invalid requested policy action count")
            if self._future is not None:
                raise ValueError("previous prediction is still finishing")
            begin = getattr(self.predictor, "begin_episode", None)
            if begin is not None:
                begin()
            self.actions_remaining, self.actions_sent = actions, 0
            self.finish_requested, self.error = False, None
            self.phase = "policy"
        elif operation in ("finish", "park"):
            if self.start_sequence is None:
                raise ValueError("no saved start has been accepted by this owner")
            if self.phase not in (
                "policy",
                "policy_rejected_hold",
                "ready",
                "returned_hold",
                "parked_hold",
                "arrival_failed_hold",
            ):
                raise ValueError(f"{operation} unavailable in current task stage")
            if operation == "park":
                from .parking_pose import load_parking_pose

                parking_path = getattr(self.task, "parking_pose", None)
                pose = (
                    load_parking_pose(self.config, parking_path, task_id=self.task.id)
                    if parking_path is not None
                    else load_parking_pose(self.config)
                )
                self.parking_target = [pose["follower_deg"][name] for name in FEATURES]
                check_target(self.config, self.parking_target)
            self.targets.clear()
            self._end_episode()
            self.finish_requested = True
            self.hold_needed = True
            self.phase = "preparing_park" if operation == "park" else "finishing"
        else:
            raise ValueError("operation must be policy, finish, park or shutdown")

    def reject(self, reason):
        self.error = str(reason)
        self.targets.clear()
        self._end_episode()
        self.hold_needed = True
        self.phase = "policy_rejected_hold"

    def _end_episode(self):
        end = getattr(self.predictor, "end_episode", None)
        if end is not None:
            end()

    def _command(self, op, now_ns, *, duration=0.0, target=None, observation_ns=None):
        self.sequence += 1
        source = max(now_ns, self.last_source + 1)
        self.last_source, self.last_send = source, now_ns
        q = target if target is not None else [0.0] * 8
        observation_ns = observation_ns or self.state["earliest_motor_response_ns"]
        return (
            " ".join(
                map(str, ("VLAI_TASK_V1", self.sequence, source, observation_ns, op, duration, *q))
            )
            + "\n"
        )

    def _motion(self, op, target, duration, now_ns, observation_ns=None):
        check_target(self.config, target)
        line = self._command(
            op,
            now_ns,
            duration=duration,
            target=None if op == "return" else target,
            observation_ns=observation_ns,
        )
        self.last_motion = self.awaiting_accept = self.sequence
        self.destination = list(target)
        if op in ("start", "return", "park"):
            self.arrival = None
            self._arrival_wait_started_ns = None
            self._settle_since_ns = self._settle_last_ns = None
            self._settle_lo = self._settle_hi = None
            self.error = None
        return line

    def tick(self, now_ns):
        """Return at most one bounded command; never block on model/camera IPC."""
        if self.state is None:
            return None
        if now_ns - self.state["earliest_motor_response_ns"] > round(
            self.config.teleoperation.state_timeout_s * 1e9
        ):
            raise TimeoutError("task feedback stale")
        if self.phase == "policy":
            try:
                check = getattr(self.predictor, "check_recording", None)
                if check is not None:
                    check()
            except Exception as exc:
                self.reject(exc)
        if self._future is not None and self._future.done():
            future, self._future = self._future, None
            try:
                chunk, stamp = future.result()
                if self.phase == "policy":
                    if len(chunk) != 32 or any(len(row) != 8 for row in chunk):
                        raise ValueError("policy response must contain 32x8 native joint degrees")
                    policy_age = self.task.settings.get(
                        "policy_observation_max_age_s", self.task.settings["observation_max_age_s"]
                    )
                    if stamp > now_ns or (
                        policy_age is not None and now_ns - stamp > round(policy_age * 1e9)
                    ):
                        raise ValueError("model observation expired")
                    needed = (
                        len(chunk)
                        if self.actions_remaining is None
                        else max(0, self.actions_remaining - len(self.targets))
                    )
                    horizon = self.task.settings.get("policy_execution_horizon", len(chunk))
                    selected = chunk[: min(needed, horizon)]
                    for row in selected:
                        check_target(self.config, row)
                    self.targets.extend((list(row), stamp) for row in selected)
                    self.chunks_received += 1
            except Exception as exc:
                if self.phase == "policy":
                    self.reject(exc)
        if self.phase == "starting":
            target = [self.task.pose["follower_deg"][name] for name in FEATURES]
            try:
                command = self._motion(
                    "start",
                    target,
                    transit_duration(self.config, self.policy, self.destination, target),
                    now_ns,
                )
                self.start_sequence = self.sequence
                self.phase = "going_to_start"
                return command
            except ValueError as exc:
                self.reject(exc)
        if self.hold_needed:
            self.hold_needed = False
            return self._command("hold", now_ns)
        accepted = self.state["accepted_sequence"] >= self.awaiting_accept
        can_queue = accepted and self.state["pending_sequence"] == 0
        if self.phase == "policy":
            if (
                (self.actions_remaining is None or self.actions_remaining > 0)
                and not self.targets
                and can_queue
                and self.state["phase"] == "holding"
                and self.state["completed_sequence"] >= self.last_motion
                and self._future is None
            ):
                # Serial chunks: wait for native execution, not just Python queue
                # exhaustion. Keep heartbeats/holding effort while prediction runs.
                self._future = self._executor.submit(self.predictor)
            if can_queue and self.targets:
                row, stamp = self.targets.popleft()
                # Later points are its future plan, not newly captured inputs.
                command = self._motion("target", row, 1 / 30, now_ns, stamp)
                if self.actions_remaining is not None:
                    self.actions_remaining -= 1
                self.actions_sent += 1
                return command
            if (
                self.actions_remaining == 0
                and can_queue
                and self.state["phase"] == "holding"
                and self.state["completed_sequence"] >= self.last_motion
            ):
                self._end_episode()
                self.finish_requested = True
                self.phase = "finishing"
        if (
            self.phase in ("finishing", "preparing_park")
            and accepted
            and self.state["pending_sequence"] == 0
            and self.state["phase"] == "holding"
        ):
            # Return uses the latest known endpoint, never the stale teleop reference.
            self.destination = list(self.state.get("desired_deg", self.state["reference_deg"]))
            parking = self.phase == "preparing_park"
            target = (
                self.parking_target
                if parking
                else [self.task.pose["follower_deg"][name] for name in FEATURES]
            )
            try:
                command = self._motion(
                    "park" if parking else "return",
                    target,
                    transit_duration(self.config, self.policy, self.destination, target),
                    now_ns,
                )
                self.return_sequence = self.sequence
                self.phase = "parking" if parking else "returning"
                return command
            except ValueError as exc:
                self.reject(exc)
        if now_ns - self.last_send >= min(
            50_000_000, round(self.task.settings["producer_timeout_s"] * 1e9 / 4)
        ):
            return self._command("heartbeat", now_ns)
        return None

    def service_request(self):
        path = self.output / "request.json"
        if not path.exists() and not path.is_symlink():
            return
        request = None
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024:
                raise ValueError("invalid task request file")
            request = json.loads(path.read_text())
            if type(request) is not dict or set(request) - {"operation", "actions"}:
                raise ValueError("invalid task request fields")
            self.request(request["operation"], actions=request.get("actions"))
            result = {"accepted": True, "request": request}
        except (ValueError, KeyError, OSError) as exc:
            result = {"accepted": False, "error": str(exc), "request": request}
        finally:
            if path.is_file() or path.is_symlink():
                path.unlink(missing_ok=True)
        (self.output / "request-result.json").write_text(json.dumps(result) + "\n")

    def status(self):
        return {
            "task": self.task.id,
            "phase": self.phase,
            "error": self.error,
            "owner_pid": None if self.state is None else self.state["owner_pid"],
            "actions_sent": self.actions_sent,
            "actions_remaining": self.actions_remaining,
            "chunks_received": self.chunks_received,
            "start_pose": str(self.task.start_pose),
            "checkpoint": self.task.expected_checkpoint,
            "prompt": self.task.prompt,
            **self.task.target_metadata,
            "arrival": self.arrival,
            "position_gains": self.policy.get("position_gains"),
            "torque_limit_action": self.policy.get("torque_limit_action", "stop"),
            "native": self.state,
        }

    def close(self):
        self._executor.shutdown(wait=False, cancel_futures=True)
        close = getattr(self.predictor, "close", None)
        if close:
            close()
