"""Guarded Agent Skill Service & lightweight HTTP JSON server for OpenArm.

Exposes atomic, collision-verified robot skills (`get_state`, `observe_scene`,
`plan_move_eef`, `move_eef`, `grasp_health`, `grasp_infer`, `plan_grasp`, `execute_grasp`, `place`,
`set_gripper`, `go_ready`, `go_park`, `obstacles`, `stop`) over a zero-dep
stdlib HTTP server so VLM/LLM Agents, GraspGen pipelines, and MCP bridges can
plan and execute manipulation safely across Sim and Real backends.
"""

from __future__ import annotations

import base64
import json
import math
import multiprocessing
import os
import secrets
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from embodied_ops.inference import GraspGenHttpClient, GraspGenHttpError
from embodied_ops.runtime import CameraReader
from embodied_ops.skills import (
    CancellationToken,
    SkillCancelledError,
    SkillContext,
    SkillExecutionGate,
    SkillHttpServer,
    SkillRegistry,
    run_skill_http_server,
)

from .agent_rgbd import capture_agent_rgbd, dryrun_rgbd
from .backends import DryRunBackend, MuJoCoSimBackend, RealOap1Backend, RobotBackend, _rgb_to_jpeg
from .calibration import HandEyeCalibration
from .collision import Obstacle, SceneCollisionChecker
from .grasp import plan_place
from .grasp_pipeline import (
    BBox,
    GraspObservation,
    PendingGrasp,
    plan_best_grasp,
    prepare_openarm_grasp_candidates,
)
from .openarm_model import OpenArmKinematics, PoseSE3, Side
from .planner import OpenArmMotionPlanner, PlannedTrajectory, parameterize_bimanual_waypoints
from .skills_registry import build_openarm_skill_registry, openarm_http_routes

DEFAULT_SKILL_HOST = "127.0.0.1"
DEFAULT_SKILL_PORT = 8780
_MAX_BODY_BYTES = 2 * 1024 * 1024


def _verify_transfer(params):
    from .real2sim_runner import verify_request

    verification = verify_request(
        scene=params["scene"],
        index=params["index"],
        hole=params["hole"],
        flow=params.get("flow", False),
        hover=params.get("hover", False),
        **{
            name: params[name]
            for name in (
                "extract",
                "pinch_tilt_deg",
                "grasp_z_m",
                "smooth",
                "azimuth_deg",
                "clamp_frac",
                "hybrid",
                "steep",
                "centered",
                "drop_xy",
            )
            if name in params
        },
    )
    trajectory = verification.trajectory
    if params.get("hover") and verification.hover_end is not None:
        samples = trajectory.samples[: verification.hover_end + 1]
        return replace(trajectory, samples=samples, duration_s=samples[-1].t_s)
    return trajectory


def _isolated_transfer(params):
    # Keep MuJoCo imports, scene compilation and IK off the OAP1 interpreter.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as worker:
        return worker.submit(_verify_transfer, params).result()


@dataclass
class PreparedTransfer:
    key: str
    generation: int
    expires: float
    trajectory: PlannedTrajectory
    ready: bool = False


class OpenArmSkillService:
    """Thread-safe guarded manipulation skill executor shared by HTTP and MCP."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        kinematics: OpenArmKinematics | None = None,
        calibration: HandEyeCalibration | None = None,
        camera_reader: CameraReader | None = None,
    ) -> None:
        self.backend = backend
        self.kinematics = kinematics or OpenArmKinematics()
        self.checker = SceneCollisionChecker(kinematics=self.kinematics)
        self.planner = OpenArmMotionPlanner(kinematics=self.kinematics, checker=self.checker)
        self.calibration = calibration or HandEyeCalibration.load()
        self.camera_reader: CameraReader = camera_reader if camera_reader is not None else backend
        self.gate = SkillExecutionGate()
        self._station_lock = threading.Lock()
        self.graspgen = GraspGenHttpClient(
            os.getenv("OPENARM_GRASPGEN_URL", "http://127.0.0.1:8816")
        )
        self._grasp_lock = threading.Lock()
        self._observation: GraspObservation | None = None
        self._last_action: dict[str, Any] = {"action": "idle", "ok": True}
        self._registry: SkillRegistry | None = None
        self._prepared: PreparedTransfer | None = None
        if os.getenv("OPENARM_PRELOAD_REAL2SIM") == "1":
            from . import real2sim_runner  # noqa: F401

    @property
    def _busy(self) -> bool:
        return self.gate.is_busy

    def close(self) -> None:
        self.gate.begin_close("service_close")
        self.gate.wait_until_idle()
        self.backend.close()

    def stop(self, reason: str = "stop_requested") -> dict[str, Any]:
        outcome = self.gate.cancel_active(reason)
        return {
            "ok": True,
            "reason": "STOP_SIGNALLED",
            "busy": outcome.was_active,
            **outcome.to_dict(),
        }

    def get_state(self) -> dict[str, Any]:
        st = self.backend.get_state()
        tcp_l = self.kinematics.forward_kinematics("left", st.q_left)
        tcp_r = self.kinematics.forward_kinematics("right", st.q_right)
        col = self.checker.check_state(st.q_left, st.q_right)
        return {
            "ok": True,
            "backend": st.backend,
            "ik_backend": self.kinematics.ik_backend,
            "live": st.live,
            "busy": self._busy,
            "stop_generation": self.gate.snapshot()["stop_generation"],
            "timestamp_s": round(st.timestamp_s, 3),
            "left": {
                "q_rad": [round(float(v), 5) for v in st.q_left],
                "q_deg": [round(float(math.degrees(v)), 2) for v in st.q_left],
                "gripper_open_frac": round(float(st.gripper_left), 4),
                "gripper_width_m": round(self.kinematics.open_frac_to_width_m(st.gripper_left), 4),
                "tcp": tcp_l.to_dict(),
            },
            "right": {
                "q_rad": [round(float(v), 5) for v in st.q_right],
                "q_deg": [round(float(math.degrees(v)), 2) for v in st.q_right],
                "gripper_open_frac": round(float(st.gripper_right), 4),
                "gripper_width_m": round(self.kinematics.open_frac_to_width_m(st.gripper_right), 4),
                "tcp": tcp_r.to_dict(),
            },
            "clearance": col.to_dict(),
            "contacts": st.contacts,
            "ft_wrench_n": None
            if st.ft_wrench_n is None
            else [round(v, 3) for v in st.ft_wrench_n],
            "station": self.checker.station.to_dict(),
            "obstacle_count": len(self.checker.obstacles),
            "last_action": self._last_action,
        }

    def observe_scene(
        self,
        *,
        camera: str = "agent",
        include_image_b64: bool = False,
        for_grasp: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(for_grasp, bool):
            raise ValueError("for_grasp must be a boolean")
        if for_grasp:
            if camera != "agent":
                raise ValueError("Grasp observations require the agent camera")
            with self._grasp_lock:
                generation = self.gate.stop_generation
                if self.backend.name == "dryrun":
                    rgbd = dryrun_rgbd()
                elif isinstance(self.backend, MuJoCoSimBackend):
                    rgbd = self.backend.twin.render_agent_rgbd()
                elif self.backend.name == "real":
                    rgbd = capture_agent_rgbd(self.calibration.cameras["agent"])
                else:
                    raise ValueError("Backend has no agent RGB-D source")
                observation = GraspObservation(rgbd, generation)
                jpg = _rgb_to_jpeg(rgbd.rgb)
                if not jpg:
                    raise RuntimeError("Failed to encode agent RGB-D image")
                self._observation = observation
            return {
                "ok": True,
                "camera": camera,
                "backend": self.backend.name,
                "frame_id": observation.frame_id,
                "width": rgbd.intrinsics.width,
                "height": rgbd.intrinsics.height,
                "image_jpeg_b64": base64.b64encode(jpg).decode("ascii"),
            }
        st = self.get_state()
        frame = self.camera_reader.latest_jpeg(camera)
        jpg = None if frame is None else frame.jpeg_bytes
        payload: dict[str, Any] = {
            "ok": True,
            "camera": camera,
            "image_available": jpg is not None,
            "image_bytes": 0 if jpg is None else len(jpg),
            "image_seq": None if frame is None else frame.seq,
            "station": self.checker.station.to_dict(),
            "obstacles": self.checker.list_obstacles(),
            "calibration": self.calibration.to_dict(),
            "robot_state": st,
        }
        if include_image_b64 and jpg is not None:
            payload["image_jpeg_b64"] = base64.b64encode(jpg).decode("ascii")
        return payload

    def add_obstacle(self, spec: dict[str, Any]) -> dict[str, Any]:
        obs = Obstacle.from_dict(spec)
        self.checker.add_obstacle(obs)
        return {"ok": True, "obstacle": obs.to_dict(), "obstacles": self.checker.list_obstacles()}

    def remove_obstacle(self, obstacle_id: str) -> dict[str, Any]:
        removed = self.checker.remove_obstacle(obstacle_id)
        return {
            "ok": removed,
            "removed_id": obstacle_id,
            "obstacles": self.checker.list_obstacles(),
        }

    def clear_obstacles(self) -> dict[str, Any]:
        self.checker.clear_obstacles()
        return {"ok": True, "obstacles": []}

    def get_station(self) -> dict[str, Any]:
        return {"ok": True, "station": self.checker.station.to_dict()}

    def update_station(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Atomically update physical station bounds (e.g., measured tabletop/tray `desk_top_z`)."""
        updates: dict[str, float] = {}
        if "desk_top_z" in spec and spec["desk_top_z"] is not None:
            z_val = float(spec["desk_top_z"])
            if not (math.isfinite(z_val) and 0.0 <= z_val <= 0.45):
                raise ValueError(f"desk_top_z out of safe range [0.0, 0.45]: {z_val}")
            updates["desk_top_z"] = z_val
        if "safety_margin_m" in spec and spec["safety_margin_m"] is not None:
            m_val = float(spec["safety_margin_m"])
            if not (math.isfinite(m_val) and 0.005 <= m_val <= 0.08):
                raise ValueError(f"safety_margin_m out of safe range [0.005, 0.08]: {m_val}")
            updates["safety_margin_m"] = m_val
        for key in ("desk_x_min", "desk_x_max", "desk_y_min", "desk_y_max", "desk_thickness"):
            if key in spec and spec[key] is not None:
                val = float(spec[key])
                if not math.isfinite(val):
                    raise ValueError(f"{key} must be finite, got {val}")
                updates[key] = val
        if updates:
            candidate = replace(self.checker.station, **updates)
            if (
                candidate.desk_x_min >= candidate.desk_x_max
                or candidate.desk_y_min >= candidate.desk_y_max
            ):
                raise ValueError("Invalid desk bounds: min must be strictly less than max")
            if candidate.desk_thickness <= 0.0:
                raise ValueError(f"desk_thickness must be positive, got {candidate.desk_thickness}")
            with self._station_lock:
                self.checker.station = candidate
        return {"ok": True, "station": self.checker.station.to_dict()}

    def _parse_side(self, side: str) -> Side:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        return side  # type: ignore[return-value]

    def _build_target_pose(
        self,
        side: Side,
        position: list[float],
        *,
        quat_wxyz: list[float] | None = None,
        yaw_rad: float = 0.0,
        pitch_tilt_rad: float = 0.25,
        frame: str = "base",
        q_left: np.ndarray,
        q_right: np.ndarray,
    ) -> PoseSE3:
        if frame != "base":
            cam = self.calibration.cameras.get(frame)
            if cam is None:
                raise ValueError(f"Unknown camera frame {frame!r}")
            if self.backend.name == "real" and not cam.calibrated:
                raise ValueError(
                    f"Camera {frame!r} hand-eye extrinsics are uncalibrated; "
                    "calibrate configs/calibration/hand_eye.json before real camera-frame motion."
                )
        if quat_wxyz is not None:
            pose = PoseSE3.from_pos_quat(position, quat_wxyz)
            if frame != "base":
                pose = self.calibration.camera_pose_to_base(
                    frame, pose, kinematics=self.kinematics, q_left=q_left, q_right=q_right
                )
            return pose
        # No explicit orientation: convert target XYZ into base frame first, then build top-down pose
        pos_base = (
            self.calibration.camera_points_to_base(
                frame,
                np.asarray(position, dtype=np.float64),
                kinematics=self.kinematics,
                q_left=q_left,
                q_right=q_right,
            )
            if frame != "base"
            else np.asarray(position, dtype=np.float64)
        )
        return self.kinematics.make_topdown_pose(
            side, pos_base, yaw_rad=float(yaw_rad), pitch_tilt_rad=float(pitch_tilt_rad)
        )

    def _execute_phases_locked(
        self,
        action_name: str,
        phases: list[tuple[str, PlannedTrajectory, float | None]],
        token: CancellationToken,
    ) -> dict[str, Any]:
        """Run guarded phases using the invocation's dedicated CancellationToken."""
        self._prepared = None
        phase_results = []
        for name, traj, force_lim in phases:
            if token.is_cancelled:
                out = {
                    "ok": False,
                    "action": action_name,
                    "reason": "ABORTED",
                    "detail": f"Phase {name!r} cancelled before start ({token.reason})",
                    "phases": phase_results,
                    "state": self.get_state(),
                }
                self._last_action = {"action": action_name, "ok": False, "reason": "ABORTED"}
                return out
            res = self.backend.execute_trajectory(traj, token.event, stop_on_contact_n=force_lim)
            phase_results.append({"phase": name, **res.to_dict()})
            if not res.ok:
                out = {
                    "ok": False,
                    "action": action_name,
                    "reason": res.reason,
                    "detail": f"Phase {name!r} halted: {res.detail}",
                    "phases": phase_results,
                    "state": self.get_state(),
                }
                self._last_action = {"action": action_name, "ok": False, "reason": res.reason}
                return out
        out = {
            "ok": True,
            "action": action_name,
            "reason": "OK",
            "phases": phase_results,
            "state": self.get_state(),
        }
        self._last_action = {"action": action_name, "ok": True, "reason": "OK"}
        return out

    def _run_exclusive(
        self,
        action_name: str,
        plan_and_exec: Any,
        *,
        token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Admit through ``SkillExecutionGate`` (or reuse caller's admitted token)."""
        return self.gate.run_exclusive(
            action_name,
            lambda tok: plan_and_exec(action_name, tok),
            token=token,
        )

    def stream_route_a(self, stream, *, token=None):
        """Only admit local, checked plans. Never accept raw joint buffers over HTTP."""

        def execute(name, tok):
            tok.raise_if_cancelled()
            self._prepared = None
            result = self.backend.execute_route_a(stream, tok.event)
            self._last_action = {"action": name, **result}
            return self._last_action

        return self._run_exclusive("stream_route_a", execute, token=token)

    def plan_move_eef(self, params: dict[str, Any]) -> tuple[PlannedTrajectory, dict[str, Any]]:
        side = self._parse_side(str(params["side"]))
        st = self.backend.get_state()
        target = self._build_target_pose(
            side,
            params["position"],
            quat_wxyz=params.get("quat_wxyz"),
            yaw_rad=float(params.get("yaw_rad", 0.0)),
            pitch_tilt_rad=float(params.get("pitch_tilt_rad", 0.25)),
            frame=str(params.get("frame", "base")),
            q_left=st.q_left,
            q_right=st.q_right,
        )
        if "insertion_open_frac" in params:
            from .real2sim_runner import insertion_stroke

            if side != "right" or not params.get("linear") or not st.live:
                raise ValueError("Insertion requires a live right-arm Cartesian stroke")
            if isinstance(self.backend, RealOap1Backend):
                st = self.backend.held_state()
            if "side_phase" in params:
                from .side_transfer import stroke

                plan = stroke(
                    st,
                    target,
                    float(params["insertion_open_frac"]),
                    float(params.get("speed_scale", 0.5)),
                    params["side_phase"],
                )
            elif "steep_phase" in params:
                from .steep_transfer import stroke

                plan = stroke(
                    st,
                    target,
                    float(params["insertion_open_frac"]),
                    float(params.get("speed_scale", 0.5)),
                    params["steep_phase"],
                )
            else:
                plan = insertion_stroke(
                    self.kinematics,
                    st,
                    target,
                    float(params["insertion_open_frac"]),
                    float(params.get("speed_scale", 0.5)),
                    lead_in=params.get("insertion_lead_in", False),
                )
            for sample in plan.samples:
                report = self.checker.check_state(sample.q_left, sample.q_right)
                if report.collision:
                    raise ValueError(report.detail)
            return plan, {
                "ok": True,
                "target_pose_base": target.to_dict(),
                "plan": plan.to_summary_dict(),
            }
        plan = self.planner.plan_move_eef(
            side,
            st.q_left,
            st.q_right,
            target,
            gripper_left=st.gripper_left,
            gripper_right=st.gripper_right,
            linear=bool(params.get("linear", False)),
            position_only=bool(params.get("position_only", False)),
            speed_scale=float(params.get("speed_scale", 0.85)),
        )
        return plan, {
            "ok": plan.success,
            "target_pose_base": target.to_dict(),
            "plan": plan.to_summary_dict(),
        }

    def move_eef(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            plan, summary = self.plan_move_eef(params)
            if not plan.success:
                return {**summary, "executed": False, "reason": plan.reason}
            force_lim = params.get("stop_on_contact_n")
            exec_res = self._execute_phases_locked(
                name, [("move_eef", plan, None if force_lim is None else float(force_lim))], tok
            )
            return {
                **exec_res,
                "target_pose_base": summary["target_pose_base"],
                "plan": summary["plan"],
            }

        return self._run_exclusive("move_eef", _do, token=token)

    def move_bimanual_eef(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            st = self.backend.get_state()
            left_spec = params["left"]
            right_spec = params["right"]
            frame = str(params.get("frame", "base"))
            left_pose = self._build_target_pose(
                "left",
                left_spec["position"],
                quat_wxyz=left_spec.get("quat_wxyz"),
                yaw_rad=float(left_spec.get("yaw_rad", 0.0)),
                pitch_tilt_rad=float(left_spec.get("pitch_tilt_rad", 0.25)),
                frame=str(left_spec.get("frame", frame)),
                q_left=st.q_left,
                q_right=st.q_right,
            )
            right_pose = self._build_target_pose(
                "right",
                right_spec["position"],
                quat_wxyz=right_spec.get("quat_wxyz"),
                yaw_rad=float(right_spec.get("yaw_rad", 0.0)),
                pitch_tilt_rad=float(right_spec.get("pitch_tilt_rad", 0.25)),
                frame=str(right_spec.get("frame", frame)),
                q_left=st.q_left,
                q_right=st.q_right,
            )
            plan = self.planner.plan_bimanual_move_eef(
                st.q_left,
                st.q_right,
                left_pose,
                right_pose,
                gripper_left=st.gripper_left,
                gripper_right=st.gripper_right,
                position_only=bool(params.get("position_only", False)),
                speed_scale=float(params.get("speed_scale", 0.80)),
            )
            if not plan.success:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": plan.reason,
                    "plan": plan.to_summary_dict(),
                }
            exec_res = self._execute_phases_locked(name, [("move_bimanual_eef", plan, None)], tok)
            return {
                **exec_res,
                "left_pose_base": left_pose.to_dict(),
                "right_pose_base": right_pose.to_dict(),
                "plan": plan.to_summary_dict(),
            }

        return self._run_exclusive("move_bimanual_eef", _do, token=token)

    def move_joints(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        side = self._parse_side(str(params["side"]))
        if "q_deg" in params:
            q_goal = np.deg2rad(params["q_deg"])
        elif "q_rad" in params:
            q_goal = np.asarray(params["q_rad"], dtype=np.float64)
        else:
            raise ValueError("move_joints requires 'q_deg' or 'q_rad'")

        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            st = self.backend.get_state()
            plan = self.planner.plan_joint_move(
                side,
                st.q_left,
                st.q_right,
                q_goal,
                gripper_left=st.gripper_left,
                gripper_right=st.gripper_right,
                speed_scale=float(params.get("speed_scale", 0.85)),
            )
            if not plan.success:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": plan.reason,
                    "plan": plan.to_summary_dict(),
                }
            return self._execute_phases_locked(name, [("move_joints", plan, None)], tok)

        return self._run_exclusive("move_joints", _do, token=token)

    def grasp_health(self) -> dict[str, Any]:
        try:
            health = self.graspgen.health()
        except GraspGenHttpError:
            health = {"ok": False}
        return {
            "ok": health["ok"],
            "ready": health.get("ready", health["ok"]),
            "model": health.get("model"),
            "gripper": health.get("gripper"),
            "backend": self.backend.name,
        }

    def _grasp_observation(self, frame_id: str) -> GraspObservation:
        observation = self._observation
        if observation is None or observation.frame_id != frame_id:
            raise ValueError("Unknown frame_id")
        if observation.stop_generation != self.gate.stop_generation:
            raise SkillCancelledError("STOP invalidated this frame, capture a new observation")
        observation.check_fresh()
        return observation

    def grasp_infer(self, frame_id: str, bbox_xyxy: BBox, topk: int = 24) -> dict[str, Any]:
        observation = self._grasp_observation(frame_id)
        candidates, infer_ms = observation.infer(self.graspgen, bbox_xyxy, topk)
        return {
            "ok": True,
            "frame_id": frame_id,
            "candidates": [c.to_dict() for c in candidates],
            "candidate_count": len(candidates),
            "infer_ms": infer_ms,
        }

    def plan_grasp(self, frame_id: str, bbox_xyxy: BBox, side: str = "auto") -> dict[str, Any]:
        observation = self._grasp_observation(frame_id)
        raw, _ = observation.infer(self.graspgen, bbox_xyxy)
        candidates = prepare_openarm_grasp_candidates(observation.frame, bbox_xyxy, raw)
        sides = ("right", "left") if side == "auto" else (self._parse_side(side),)
        state = self.backend.get_state()
        if not state.live:
            return {"ok": False, "reason": "NOT_LIVE"}
        # Use one immutable geometry snapshot for both arms and check it again on dispatch.
        scene = replace(self.checker, obstacles=self.checker.obstacles.copy())
        planner = OpenArmMotionPlanner(self.kinematics, scene, rate_hz=self.planner.rate_hz)
        plan = plan_best_grasp(planner, state, candidates, sides)
        if not plan.success:
            return {"ok": False, "reason": plan.reason, "detail": plan.detail}
        pending = PendingGrasp(plan, scene)
        with self._grasp_lock:
            self._grasp_observation(frame_id)
            observation.pending = pending
        return {
            "ok": True,
            "plan_id": pending.plan_id,
            "selected_candidate": plan.selected_candidate.to_dict(),
            "selected_side": plan.side,
            "phases": [p.name for p in plan.phases],
            "duration_s": round(plan.total_duration_s, 4),
        }

    def execute_grasp(
        self, plan_id: str, *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            with self._grasp_lock:
                observation = self._observation
                if (
                    observation is None
                    or observation.pending is None
                    or observation.pending.plan_id != plan_id
                ):
                    raise ValueError("Unknown or consumed plan_id")
                pending = observation.pending
                # Dispatch consumes the preview and the scene it was based on.
                self._observation = None
                observation.check_fresh()
            if observation.stop_generation != self.gate.stop_generation:
                return {"ok": False, "reason": "CANCELLED"}
            if (
                pending.scene.station != self.checker.station
                or pending.scene.obstacles != self.checker.obstacles
            ):
                return {"ok": False, "reason": "SCENE_CHANGED"}
            phases = pending.plan.phases
            start = phases[0].trajectory.samples[0]
            state = self.backend.get_state()
            if not state.live:
                return {"ok": False, "reason": "NOT_LIVE"}
            if not (
                np.allclose(state.q_left, start.q_left, atol=0.10)
                and np.allclose(state.q_right, start.q_right, atol=0.10)
                and abs(state.gripper_left - start.gripper_left) <= 0.10
                and abs(state.gripper_right - start.gripper_right) <= 0.10
            ):
                return {"ok": False, "reason": "START_MISMATCH"}
            return self._execute_phases_locked(
                name, [(p.name, p.trajectory, p.stop_on_contact_n) for p in phases], tok
            )

        result = self._run_exclusive("execute_grasp", _do, token=token)
        return {
            "ok": result["ok"],
            "executed": result["ok"],
            "backend": self.backend.name,
            "phases": result.get("phases", []),
            "grasp_held": None,
            **({} if result["ok"] else {"reason": result["reason"]}),
        }

    def place(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        side = self._parse_side(str(params["side"]))

        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            st = self.backend.get_state()
            target = self._build_target_pose(
                side,
                params["position"],
                quat_wxyz=params.get("quat_wxyz"),
                yaw_rad=float(params.get("yaw_rad", 0.0)),
                pitch_tilt_rad=float(params.get("pitch_tilt_rad", 0.25)),
                frame=str(params.get("frame", "base")),
                q_left=st.q_left,
                q_right=st.q_right,
            )
            force_lim = params.get("contact_force_limit_n")
            pplan = plan_place(
                self.planner,
                side,
                st.q_left,
                st.q_right,
                target,
                gripper_left=st.gripper_left,
                gripper_right=st.gripper_right,
                preplace_height_m=float(params.get("preplace_height_m", 0.10)),
                release_open_frac=float(params.get("release_open_frac", 0.85)),
                speed_scale=float(params.get("speed_scale", 0.80)),
                contact_force_limit_n=None if force_lim is None else float(force_lim),
            )
            if not pplan.success:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": pplan.reason,
                    "plan": pplan.to_summary_dict(),
                }
            exec_res = self._execute_phases_locked(
                name, [(p.name, p.trajectory, p.stop_on_contact_n) for p in pplan.phases], tok
            )
            return {**exec_res, "plan": pplan.to_summary_dict()}

        return self._run_exclusive("place", _do, token=token)

    def set_gripper(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        side = self._parse_side(str(params["side"]))
        if "width_m" in params and params["width_m"] is not None:
            frac = self.kinematics.width_m_to_open_frac(float(params["width_m"]))
        elif "open_frac" in params and params["open_frac"] is not None:
            frac = max(0.0, min(1.0, float(params["open_frac"])))
        else:
            raise ValueError("set_gripper requires 'open_frac' (0..1) or 'width_m'")

        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            st = self.backend.get_state()
            gl_end = frac if side == "left" else st.gripper_left
            gr_end = frac if side == "right" else st.gripper_right
            samples, dur = parameterize_bimanual_waypoints(
                [st.q_left, st.q_left],
                [st.q_right, st.q_right],
                [st.gripper_left, gl_end],
                [st.gripper_right, gr_end],
                rate_hz=self.planner.rate_hz,
                min_segment_s=float(params.get("duration_s", 0.45)),
            )
            traj = PlannedTrajectory(True, "OK", "gripper", samples=samples, duration_s=dur)
            return self._execute_phases_locked(name, [("set_gripper", traj, None)], tok)

        return self._run_exclusive("set_gripper", _do, token=token)

    def _check_transfer(self, trajectory, tok):
        for sample in trajectory.samples[::3]:
            tok.raise_if_cancelled()
            report = self.checker.check_state(sample.q_left, sample.q_right)
            if report.collision:
                raise ValueError(report.detail)

    def real2sim_transfer(self, params: dict[str, Any], *, token: CancellationToken, prepare=False):
        def run(name, tok):
            self._prepared = None
            generation = self.gate.snapshot()["stop_generation"]
            verify = _isolated_transfer if self.backend.name == "real" else _verify_transfer
            trajectory = verify(params)
            self._check_transfer(trajectory, tok)
            if prepare:
                plan = PreparedTransfer(
                    secrets.token_hex(16), generation, time.monotonic() + 60, trajectory
                )
                self._prepared = plan
                return {"ok": True, "plan_id": plan.key, "duration_s": trajectory.duration_s}
            return self._execute_phases_locked(name, [("transfer", trajectory, None)], tok)

        action = "prepare_real2sim" if prepare else "real2sim_transfer"
        return self._run_exclusive(action, run, token=token)

    def run_prepared(self, params, *, token):
        def run(name, tok):
            plan = self._prepared
            if plan is None or params["plan_id"] != plan.key:
                raise ValueError("Unknown or consumed transfer")
            self._prepared = None  # Never replay, even after a partial failure.
            if (
                time.monotonic() >= plan.expires
                or self.gate.snapshot()["stop_generation"] != plan.generation
            ):
                raise ValueError("Expired or stopped transfer")
            tok.raise_if_cancelled()
            if params["stage"] == "ready" and not plan.ready:
                if isinstance(self.backend, RealOap1Backend) and self.backend.holding_start(
                    plan.trajectory
                ):
                    result = {"ok": True, "reused_ready": True}
                else:
                    result = self.go_ready(speed_scale=0.85, token=tok)
                if result["ok"]:
                    plan.ready = True
                    self._prepared = plan
                return result
            if params["stage"] != "transfer" or not plan.ready:
                raise ValueError("Unexpected transfer stage")
            self._check_transfer(plan.trajectory, tok)
            return self._execute_phases_locked(name, [("transfer", plan.trajectory, None)], tok)

        return self._run_exclusive("run_prepared", run, token=token)

    def go_ready(
        self, *, speed_scale: float = 0.8, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            st = self.backend.get_state()
            traj = self.planner.plan_calibrated_homing(
                st.q_left,
                st.q_right,
                to_park=False,
                gripper_left=st.gripper_left,
                gripper_right=st.gripper_right,
                speed_scale=speed_scale,
            )
            if not traj.success:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": traj.reason,
                    "plan": traj.to_summary_dict(),
                }
            return self._execute_phases_locked(name, [("go_ready", traj, None)], tok)

        return self._run_exclusive("go_ready", _do, token=token)

    def go_park(
        self, *, speed_scale: float = 0.8, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            st = self.backend.get_state()
            traj = self.planner.plan_calibrated_homing(
                st.q_left,
                st.q_right,
                to_park=True,
                gripper_left=st.gripper_left,
                gripper_right=st.gripper_right,
                speed_scale=speed_scale,
            )
            if not traj.success:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": traj.reason,
                    "plan": traj.to_summary_dict(),
                }
            return self._execute_phases_locked(name, [("go_park", traj, None)], tok)

        return self._run_exclusive("go_park", _do, token=token)

    def build_registry(self) -> SkillRegistry:
        """Build (and cache) the single-source ``embodied_ops.skills.SkillRegistry``."""
        if self._registry is None:
            self._registry = build_openarm_skill_registry(self)
        return self._registry

    def _handle_manage_obstacles(self, args: dict[str, Any], _ctx: SkillContext) -> dict[str, Any]:
        action = str(args.get("action", "list")).lower()
        if action == "list":
            return {"ok": True, "obstacles": self.checker.list_obstacles()}
        if action == "add":
            obs_spec = args.get("obstacle") or args
            return self.add_obstacle(obs_spec)
        if action == "remove":
            return self.remove_obstacle(str(args["obstacle_id"]))
        if action == "clear":
            return self.clear_obstacles()
        raise ValueError(f"Unsupported manage_obstacles action: {action!r}")


def build_skill_service(
    backend_name: str = "sim",
    *,
    mjcf_path: Path | None = None,
    realtime_sim: bool = False,
    policy_socket: Path = Path("/run/openarm/openarm-policy.sock"),
    vl1s_socket: Path = Path("/run/openarm/teleop-state.sock"),
    calibration_path: Path | None = None,
    enable_real_mirror: bool = False,
) -> OpenArmSkillService:
    """Factory creating `OpenArmSkillService` for `dryrun`, `sim`, or `real`."""
    kin = OpenArmKinematics(mjcf_path=mjcf_path)
    cal = HandEyeCalibration.load(calibration_path)
    if backend_name == "dryrun":
        backend: RobotBackend = DryRunBackend(kin)
    elif backend_name == "sim":
        backend = MuJoCoSimBackend(kin, mjcf_path=mjcf_path, realtime=realtime_sim)
    elif backend_name == "real":
        mirror = None
        if enable_real_mirror:
            from .sim_twin import MuJoCoSimTwin

            mirror = MuJoCoSimTwin(mjcf_path=mjcf_path, kinematics=kin, start_ready=True)
        backend = RealOap1Backend(
            kin,
            policy_socket=policy_socket,
            vl1s_socket=vl1s_socket,
            mirror_twin=mirror,
        )
    else:
        raise ValueError(f"Unknown backend {backend_name!r}; expected 'dryrun', 'sim', or 'real'")
    return OpenArmSkillService(backend, kinematics=kin, calibration=cal)


def create_skill_http_server(
    service: OpenArmSkillService,
    *,
    host: str = DEFAULT_SKILL_HOST,
    port: int = DEFAULT_SKILL_PORT,
) -> SkillHttpServer:
    """Create unified ``embodied_ops.skills.SkillHttpServer`` for OpenArm."""
    registry = service.build_registry()

    def _custom_delete(path: str, _qs: dict[str, list[str]], _body: bytes | None):
        if path.startswith("/api/obstacles/"):
            obs_id = path[len("/api/obstacles/") :]
            res = registry.invoke(
                "manage_obstacles", {"action": "remove", "obstacle_id": obs_id}, caller="http"
            )
            return (
                res.status_code,
                "application/json; charset=utf-8",
                json.dumps(res.to_dict()).encode("utf-8"),
            )
        return None

    def _health() -> dict[str, Any]:
        st = service.backend.get_state()
        return {
            "ok": True,
            "robot_id": "openarm",
            "backend": st.backend,
            "live": st.live,
            "gate": service.gate.snapshot(),
        }

    return SkillHttpServer(
        registry,
        host=host,
        port=port,
        routes=openarm_http_routes(),
        custom_delete_handler=_custom_delete,
        health_provider=_health,
        camera_reader=lambda: service.camera_reader,
        max_body_bytes=_MAX_BODY_BYTES,
    )


def serve_skill_server(
    *,
    backend: str = "sim",
    host: str = DEFAULT_SKILL_HOST,
    port: int = DEFAULT_SKILL_PORT,
    mjcf_path: Path | None = None,
    realtime_sim: bool = False,
    policy_socket: Path = Path("/run/openarm/openarm-policy.sock"),
    vl1s_socket: Path = Path("/run/openarm/teleop-state.sock"),
    calibration_path: Path | None = None,
    enable_real_mirror: bool = False,
) -> int:
    service = build_skill_service(
        backend,
        mjcf_path=mjcf_path,
        realtime_sim=realtime_sim,
        policy_socket=policy_socket,
        vl1s_socket=vl1s_socket,
        calibration_path=calibration_path,
        enable_real_mirror=enable_real_mirror,
    )
    return run_skill_http_server(
        lambda: create_skill_http_server(service, host=host, port=port),
        on_stop=service.stop,
        on_close=service.close,
        ready_message=f"[PASS] OpenArm Agent Skill Server ready (backend={backend}) -> http://{host}:{port}",
    )
