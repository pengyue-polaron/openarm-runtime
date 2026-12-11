"""Guarded Agent Skill Service & lightweight HTTP JSON server for OpenArm.

Exposes atomic, collision-verified robot skills (`get_state`, `observe_scene`,
`plan_move_eef`, `move_eef`, `plan_grasp`, `execute_grasp`, `place`,
`set_gripper`, `go_ready`, `go_park`, `obstacles`, `stop`) over a zero-dep
stdlib HTTP server so VLM/LLM Agents, GraspGen pipelines, and MCP bridges can
plan and execute manipulation safely across Sim and Real backends.
"""

from __future__ import annotations

import base64
import math
import signal
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from embodied_ops.runtime import CameraFrame, CameraReader
from embodied_ops.skills import (
    CancellationToken,
    RouteBinding,
    SkillContext,
    SkillExecutionGate,
    SkillHttpServer,
    SkillRegistry,
    SkillSpec,
)

from .backends import DryRunBackend, MuJoCoSimBackend, RealOap1Backend, RobotBackend
from .calibration import HandEyeCalibration
from .collision import Obstacle, SceneCollisionChecker
from .grasp import GraspCandidate, MultiStagePlan, plan_grasp_candidates, plan_place
from .openarm_model import OpenArmKinematics, PoseSE3, Side
from .planner import OpenArmMotionPlanner, PlannedTrajectory, parameterize_bimanual_waypoints

DEFAULT_SKILL_HOST = "127.0.0.1"
DEFAULT_SKILL_PORT = 8780
_MAX_BODY_BYTES = 2 * 1024 * 1024


class _LegacyBackendCameraAdapter:
    """Adapts a legacy backend implementing only ``capture_camera_jpeg()`` to ``CameraReader``."""

    def __init__(self, backend: RobotBackend) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._seq: dict[str, int] = {}

    def camera_roles(self) -> tuple[str, ...]:
        return ("agent", "wrist_left", "wrist_right", "overview", "topdown")

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        jpg = self._backend.capture_camera_jpeg(role)
        if not jpg:
            return None
        with self._lock:
            seq = self._seq.get(role, 0) + 1
            self._seq[role] = seq
        return CameraFrame(role=role, jpeg_bytes=jpg, seq=seq, monotonic_s=time.monotonic())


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
        if camera_reader is not None:
            self.camera_reader: CameraReader = camera_reader
        elif isinstance(backend, CameraReader):
            self.camera_reader = backend
        else:
            self.camera_reader = _LegacyBackendCameraAdapter(backend)
        self.gate = SkillExecutionGate()
        self._station_lock = threading.Lock()
        self._last_action: dict[str, Any] = {"action": "idle", "ok": True}
        self._registry: SkillRegistry | None = None

    @property
    def _busy(self) -> bool:
        return self.gate.is_busy

    def close(self) -> None:
        self.gate.begin_close("service_close")
        self.gate.wait_until_idle(timeout_s=5.0)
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
    ) -> dict[str, Any]:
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

    def plan_grasp(self, params: dict[str, Any]) -> tuple[MultiStagePlan, dict[str, Any]]:
        side = self._parse_side(str(params["side"]))
        st = self.backend.get_state()
        raw_cands = params.get("candidates")
        if raw_cands is None and "position" in params:
            # Convenience single-pose grasp shorthand
            pose = self._build_target_pose(
                side,
                params["position"],
                quat_wxyz=params.get("quat_wxyz"),
                yaw_rad=float(params.get("yaw_rad", 0.0)),
                pitch_tilt_rad=float(params.get("pitch_tilt_rad", 0.25)),
                frame=str(params.get("frame", "base")),
                q_left=st.q_left,
                q_right=st.q_right,
            )
            cands = [
                GraspCandidate(
                    position=tuple(float(v) for v in pose.position),  # type: ignore[arg-type]
                    quat_wxyz=tuple(float(v) for v in pose.quat_wxyz),  # type: ignore[arg-type]
                    width_m=float(params.get("width_m", 0.06)),
                    score=1.0,
                    candidate_id="single_grasp",
                )
            ]
        else:
            cands = []
            for idx, item in enumerate(raw_cands or []):
                c = GraspCandidate.from_dict(item, index=idx)
                if c.frame != "base":
                    pose_b = self.calibration.camera_pose_to_base(
                        c.frame,
                        c.to_pose(),
                        kinematics=self.kinematics,
                        q_left=st.q_left,
                        q_right=st.q_right,
                    )
                    c = GraspCandidate(
                        position=tuple(float(v) for v in pose_b.position),  # type: ignore[arg-type]
                        quat_wxyz=tuple(float(v) for v in pose_b.quat_wxyz),  # type: ignore[arg-type]
                        width_m=c.width_m,
                        score=c.score,
                        candidate_id=c.candidate_id,
                        frame="base",
                    )
                cands.append(c)

        force_lim = params.get("contact_force_limit_n")
        gplan = plan_grasp_candidates(
            self.planner,
            side,
            st.q_left,
            st.q_right,
            cands,
            gripper_left=st.gripper_left,
            gripper_right=st.gripper_right,
            pregrasp_offset_m=float(params.get("pregrasp_offset_m", 0.08)),
            lift_height_m=float(params.get("lift_height_m", 0.10)),
            close_open_frac=float(params.get("close_open_frac", 0.0)),
            target_obstacle_id=params.get("target_obstacle_id"),
            speed_scale=float(params.get("speed_scale", 0.80)),
            contact_force_limit_n=None if force_lim is None else float(force_lim),
        )
        return gplan, {"ok": gplan.success, "plan": gplan.to_summary_dict()}

    def execute_grasp(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            gplan, summary = self.plan_grasp(params)
            if not gplan.success:
                return {**summary, "executed": False, "reason": gplan.reason}
            exec_res = self._execute_phases_locked(
                name, [(p.name, p.trajectory, p.stop_on_contact_n) for p in gplan.phases], tok
            )
            return {**exec_res, "plan": summary["plan"]}

        return self._run_exclusive("execute_grasp", _do, token=token)

    def _prepare_openarm_grasp_candidates(
        self,
        raw_candidates: list[dict[str, Any]],
        *,
        q_left: np.ndarray,
        q_right: np.ndarray,
        tip_backoff_m: float = 0.020,
        min_approach_neg_z: float = 0.35,
        target_center_base: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Convert camera-frame GraspGen-X proposals into OpenArm-ranked base-frame candidates.

        Applies physical fingertip-to-hand_tcp backoff, OpenArm forward-down approach-cone
        scoring, and 180-degree parallel-jaw Z-symmetry expansion for higher Mink IK feasibility.
        """
        from .openarm_model import matrix_to_quat_wxyz

        if not (math.isfinite(tip_backoff_m) and 0.0 <= tip_backoff_m <= 0.06):
            raise ValueError(f"tip_backoff_m out of safe range [0.0, 0.06]: {tip_backoff_m}")

        ideal_az = np.array([0.35, 0.0, -0.937], dtype=np.float64)
        ideal_az /= float(np.linalg.norm(ideal_az))
        z_flip = np.diag([-1.0, -1.0, 1.0])

        scored: list[tuple[bool, float, dict[str, Any]]] = []
        for idx, item in enumerate(raw_candidates):
            cand = GraspCandidate.from_dict(item, index=idx)
            pose_b = (
                self.calibration.camera_pose_to_base(
                    cand.frame,
                    cand.to_pose(),
                    kinematics=self.kinematics,
                    q_left=q_left,
                    q_right=q_right,
                )
                if cand.frame != "base"
                else cand.to_pose()
            )
            pos_pinch = pose_b.position
            rot = pose_b.rotation
            az = rot[:, 2]
            pos_tcp = pos_pinch - float(tip_backoff_m) * az
            align = float(np.dot(az, ideal_az))
            d_xy = (
                float(np.linalg.norm(pos_pinch[:2] - target_center_base[:2]))
                if target_center_base is not None
                else 0.0
            )
            passes_gate = bool(
                az[2] <= -min_approach_neg_z and (target_center_base is None or d_xy <= 0.09)
            )
            base_score = float(cand.score) + 0.55 * align - 4.0 * max(0.0, d_xy - 0.015)

            for flip in (0, 1):
                rf = rot if flip == 0 else rot @ z_flip
                entry = {
                    "candidate_id": f"{cand.candidate_id}_f{flip}",
                    "frame": "base",
                    "position": pos_tcp.tolist(),
                    "quat_wxyz": matrix_to_quat_wxyz(rf).tolist(),
                    "width_m": float(cand.width_m),
                    "score": base_score,
                }
                scored.append((passes_gate, base_score, entry))

        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [entry for _, _, entry in scored]

    def _estimate_bbox_center_base(
        self,
        frame: Any,
        depth_bbox: list[int],
        *,
        q_left: np.ndarray,
        q_right: np.ndarray,
    ) -> np.ndarray | None:
        """Estimate 3D median target centroid in base frame from a cropped depth bbox."""
        x1, y1, x2, y2 = depth_bbox
        patch = frame.depth_mm[y1:y2, x1:x2].astype(np.float64) * 1e-3
        ys, xs = np.nonzero((patch > 0.25) & (patch < 1.25))
        if len(xs) < 20:
            return None
        z = patch[ys, xs]
        x = (xs + x1 - float(frame.cx)) * z / float(frame.fx)
        y = (ys + y1 - float(frame.cy)) * z / float(frame.fy)
        pt_cam = np.array(
            [float(np.median(x)), float(np.median(y)), float(np.median(z))], dtype=np.float64
        )
        return self.calibration.camera_points_to_base(
            "agent", pt_cam, kinematics=self.kinematics, q_left=q_left, q_right=q_right
        )

    def perceive_and_grasp(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        """Capture agent-only D455 RGB-D -> 4090 GraspGen-X -> IK/collision plan (and optional execute)."""
        execute = bool(params.get("execute", False))
        if execute and token is None:
            return self._run_exclusive(
                "perceive_grasp",
                lambda _name, tok: self._perceive_and_grasp_impl(params, tok),
            )
        return self._perceive_and_grasp_impl(params, token)

    def _perceive_and_grasp_impl(
        self, params: dict[str, Any], token: CancellationToken | None
    ) -> dict[str, Any]:
        from .agent_rgbd import (
            DEFAULT_RGB_TO_DEPTH_SHIFT_UV,
            capture_agent_rgbd,
            rgb_bbox_to_depth_bbox,
        )
        from .graspgen_client import GraspGenClient

        if token is not None:
            token.raise_if_cancelled()

        serial = str(params.get("serial", "251643060089"))
        graspgen_url = str(params.get("graspgen_url", "http://127.0.0.1:8816"))
        bbox_xyxy = params.get("bbox_xyxy")
        bbox_in_depth = bool(params.get("bbox_in_depth_frame", False))
        num_grasps = int(params.get("num_grasps", 200))
        topk = int(params.get("topk", 60))
        tip_backoff_m = float(params.get("tip_backoff_m", 0.020))
        desk_top_z = params.get("desk_top_z")
        execute = bool(params.get("execute", False))
        side_req = str(params.get("side", "auto")).lower()
        debug_img = params.get("debug_image_path")
        default_col_filter = bbox_xyxy is None
        collision_filter = bool(params.get("collision_filter", default_col_filter))

        intr_dict = None
        if (
            "agent" in self.calibration.cameras
            and self.calibration.cameras["agent"].intrinsics is not None
        ):
            ci = self.calibration.cameras["agent"].intrinsics
            intr_dict = {"fx": ci.fx, "fy": ci.fy, "cx": ci.cx, "cy": ci.cy}

        frame = capture_agent_rgbd(serial=serial, with_rgb=bool(debug_img), intrinsics=intr_dict)
        if token is not None:
            token.raise_if_cancelled()
        h, w = frame.depth_mm.shape
        if bbox_xyxy is None:
            depth_bbox = None
        elif bbox_in_depth:
            depth_bbox = rgb_bbox_to_depth_bbox(bbox_xyxy, w, h, shift_uv=(0, 0))
        else:
            depth_bbox = rgb_bbox_to_depth_bbox(bbox_xyxy, w, h, DEFAULT_RGB_TO_DEPTH_SHIFT_UV)

        client = GraspGenClient(base_url=graspgen_url)
        infer = client.infer_from_rgbd(
            frame,
            bbox_xyxy=depth_bbox,
            num_grasps=num_grasps,
            topk=topk,
            collision_filter=collision_filter,
            camera_role="agent",
        )
        if token is not None:
            token.raise_if_cancelled()
        raw_candidates = infer.get("candidates") or []
        if debug_img and frame.rgb is not None and raw_candidates:
            self._save_grasp_debug_overlay(frame, raw_candidates[:5], Path(str(debug_img)))

        if not raw_candidates:
            return {
                "ok": False,
                "executed": False,
                "reason": "NO_GRASP_CANDIDATES",
                "inference": infer,
            }

        sides_to_try: list[Side] = (
            ["right", "left"] if side_req == "auto" else [self._parse_side(side_req)]
        )
        infer_meta = {k: v for k, v in infer.items() if k != "candidates"}

        def _plan_best(
            st_cur: Any,
        ) -> tuple[
            Side | None, MultiStagePlan | None, dict[str, Any] | None, dict[str, Any] | None, int
        ]:
            target_center = (
                self._estimate_bbox_center_base(
                    frame, depth_bbox, q_left=st_cur.q_left, q_right=st_cur.q_right
                )
                if depth_bbox is not None
                else None
            )
            cands = self._prepare_openarm_grasp_candidates(
                raw_candidates,
                q_left=st_cur.q_left,
                q_right=st_cur.q_right,
                tip_backoff_m=tip_backoff_m,
                target_center_base=target_center,
            )
            best_s: Side | None = None
            best_p: MultiStagePlan | None = None
            best_sum: dict[str, Any] | None = None
            last_sum: dict[str, Any] | None = None
            for s_try in sides_to_try:
                plan_params = dict(params)
                plan_params["side"] = s_try
                plan_params["candidates"] = cands[:48]
                gplan, summary = self.plan_grasp(plan_params)
                last_sum = summary
                if gplan.success and (
                    best_p is None or gplan.selected_score > best_p.selected_score
                ):
                    best_s, best_p, best_sum = s_try, gplan, summary
            return best_s, best_p, best_sum, last_sum, len(cands)

        if not execute:
            # Plan-only: use invocation-scoped station copy without mutating shared collision state.
            with self._station_lock:
                prev_station = self.checker.station
            try:
                if desk_top_z is not None:
                    self.update_station({"desk_top_z": desk_top_z})
                best_side, best_plan, best_summary, last_summary, cand_n = _plan_best(
                    self.backend.get_state()
                )
            finally:
                if desk_top_z is not None:
                    with self._station_lock:
                        self.checker.station = prev_station
            if best_plan is None or best_summary is None or best_side is None:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": (last_summary or {})
                    .get("plan", {})
                    .get("reason", "NO_FEASIBLE_GRASP"),
                    "inference": infer_meta,
                    "candidate_count": cand_n,
                    "top_candidate_cam": raw_candidates[0],
                    "plan": (last_summary or {}).get("plan"),
                }
            return {
                "ok": True,
                "executed": False,
                "selected_side": best_side,
                "inference": infer_meta,
                "candidate_count": cand_n,
                "plan": best_summary["plan"],
            }

        def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            if desk_top_z is not None:
                self.update_station({"desk_top_z": desk_top_z})
            best_side, best_plan, best_summary, last_summary, cand_n = _plan_best(
                self.backend.get_state()
            )
            if best_plan is None or best_summary is None or best_side is None:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": (last_summary or {})
                    .get("plan", {})
                    .get("reason", "NO_FEASIBLE_GRASP"),
                    "inference": infer_meta,
                    "candidate_count": cand_n,
                    "top_candidate_cam": raw_candidates[0],
                    "plan": (last_summary or {}).get("plan"),
                }
            exec_res = self._execute_phases_locked(
                name, [(p.name, p.trajectory, p.stop_on_contact_n) for p in best_plan.phases], tok
            )
            st_after = self.backend.get_state()
            grip_frac = st_after.gripper_left if best_side == "left" else st_after.gripper_right
            grip_w_m = self.kinematics.open_frac_to_width_m(grip_frac)
            exec_res["selected_side"] = best_side
            exec_res["gripper_width_m"] = round(float(grip_w_m), 4)
            exec_res["grasp_held"] = bool(exec_res.get("ok") and grip_w_m > 0.004)
            exec_res["plan"] = best_summary["plan"]
            exec_res["inference"] = infer_meta
            return exec_res

        return self._run_exclusive("perceive_grasp", _do, token=token)

    @staticmethod
    def _save_grasp_debug_overlay(
        frame: Any, candidates: list[dict[str, Any]], out_path: Path
    ) -> None:
        import cv2

        from .agent_rgbd import DEFAULT_RGB_TO_DEPTH_SHIFT_UV
        from .openarm_model import quat_wxyz_to_matrix

        img = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        fx, fy, cx, cy = frame.fx, frame.fy, frame.cx, frame.cy
        du, dv = DEFAULT_RGB_TO_DEPTH_SHIFT_UV

        def proj(pt: np.ndarray) -> tuple[int, int] | None:
            if pt[2] <= 0.05:
                return None
            return (
                round(float(pt[0] * fx / pt[2] + cx)) - du,
                round(float(pt[1] * fy / pt[2] + cy)) - dv,
            )

        for rank, c in enumerate(candidates):
            p = np.asarray(c["position"], dtype=np.float64)
            R = quat_wxyz_to_matrix(c["quat_wxyz"])
            p_pre = p - R[:, 2] * 0.07
            p_l = p + R[:, 1] * 0.04
            p_r = p - R[:, 1] * 0.04
            uv = proj(p)
            uv_pre = proj(p_pre)
            uv_l = proj(p_l)
            uv_r = proj(p_r)
            color = (0, 230, 120) if rank == 0 else (255, 190, 40)
            if uv and uv_pre:
                cv2.arrowedLine(img, uv_pre, uv, color, 2, tipLength=0.28)
            if uv_l and uv_r:
                cv2.line(img, uv_l, uv_r, (80, 180, 255), 2)
            if uv:
                cv2.circle(img, uv, 4, color, -1)
                cv2.putText(
                    img,
                    f"#{rank} {c.get('score', 0):.2f}",
                    (uv[0] + 6, uv[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)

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
        if self._registry is not None:
            return self._registry
        reg = SkillRegistry(robot_id="openarm", gate=self.gate)
        side_schema = {"type": "string", "enum": ["left", "right"]}
        pos_schema = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
        quat_schema = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}

        reg.register(
            SkillSpec(
                name="get_state",
                description="Read bimanual OpenArm joint angles, TCP poses, gripper widths, desk/self/obstacle clearances, and active contacts.",
                access="read",
            ),
            lambda _a, _c: self.get_state(),
        )
        reg.register(
            SkillSpec(
                name="observe_scene",
                description="Observe the station layout, active obstacles, camera extrinsics, and optionally capture a camera snapshot.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "camera": {"type": "string", "default": "agent"},
                        "include_image_b64": {"type": "boolean", "default": False},
                    },
                },
                access="read",
            ),
            lambda a, _c: self.observe_scene(
                camera=str(a.get("camera", "agent")),
                include_image_b64=bool(a.get("include_image_b64", False)),
            ),
        )
        reg.register(
            SkillSpec(
                name="plan_move_eef",
                description="Dry-run 7-DOF IK and collision-free motion planning to a target end-effector pose without moving the robot.",
                input_schema={
                    "type": "object",
                    "required": ["side", "position"],
                    "properties": {
                        "side": side_schema,
                        "position": pos_schema,
                        "quat_wxyz": quat_schema,
                        "yaw_rad": {"type": "number", "default": 0.0},
                        "pitch_tilt_rad": {"type": "number", "default": 0.25},
                        "linear": {"type": "boolean", "default": False},
                        "position_only": {"type": "boolean", "default": False},
                        "frame": {"type": "string", "default": "base"},
                    },
                },
                access="read",
            ),
            lambda a, _c: self.plan_move_eef(a)[1],
        )
        reg.register(
            SkillSpec(
                name="move_eef",
                description="Plan, collision-verify, and execute a guarded end-effector motion for the left or right OpenArm.",
                input_schema={
                    "type": "object",
                    "required": ["side", "position"],
                    "properties": {
                        "side": side_schema,
                        "position": pos_schema,
                        "quat_wxyz": quat_schema,
                        "yaw_rad": {"type": "number", "default": 0.0},
                        "pitch_tilt_rad": {"type": "number", "default": 0.25},
                        "linear": {"type": "boolean", "default": False},
                        "speed_scale": {"type": "number", "default": 0.85},
                        "frame": {"type": "string", "default": "base"},
                        "stop_on_contact_n": {"type": "number"},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.move_eef(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="move_bimanual_eef",
                description="Simultaneously move both OpenArm end-effectors via coupled 14-DOF IK with live desk and self-collision avoidance.",
                input_schema={
                    "type": "object",
                    "required": ["left", "right"],
                    "properties": {
                        "left": {"type": "object", "required": ["position"]},
                        "right": {"type": "object", "required": ["position"]},
                        "position_only": {"type": "boolean", "default": False},
                        "speed_scale": {"type": "number", "default": 0.80},
                        "frame": {"type": "string", "default": "base"},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.move_bimanual_eef(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="move_joints",
                description="Plan and execute a collision-verified 7-DOF joint-space move for left or right arm.",
                input_schema={
                    "type": "object",
                    "required": ["side"],
                    "properties": {
                        "side": side_schema,
                        "q_rad": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 7,
                            "maxItems": 7,
                        },
                        "q_deg": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 7,
                            "maxItems": 7,
                        },
                        "speed_scale": {"type": "number", "default": 0.85},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.move_joints(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="plan_grasp",
                description="Rank and collision-verify GraspGen 6-DoF grasp candidates without moving the robot.",
                input_schema={
                    "type": "object",
                    "required": ["side"],
                    "properties": {
                        "side": side_schema,
                        "candidates": {"type": "array", "items": {"type": "object"}},
                        "position": pos_schema,
                        "quat_wxyz": quat_schema,
                        "width_m": {"type": "number", "default": 0.06},
                        "pregrasp_offset_m": {"type": "number", "default": 0.08},
                        "lift_height_m": {"type": "number", "default": 0.10},
                        "target_obstacle_id": {"type": "string"},
                    },
                },
                access="read",
            ),
            lambda a, _c: self.plan_grasp(a)[1],
        )
        reg.register(
            SkillSpec(
                name="execute_grasp",
                description="Rank GraspGen candidates and execute the top collision-free multi-stage grasp.",
                input_schema={
                    "type": "object",
                    "required": ["side"],
                    "properties": {
                        "side": side_schema,
                        "candidates": {"type": "array", "items": {"type": "object"}},
                        "position": pos_schema,
                        "quat_wxyz": quat_schema,
                        "width_m": {"type": "number", "default": 0.06},
                        "pregrasp_offset_m": {"type": "number", "default": 0.08},
                        "lift_height_m": {"type": "number", "default": 0.10},
                        "close_open_frac": {"type": "number", "default": 0.0},
                        "speed_scale": {"type": "number", "default": 0.80},
                        "contact_force_limit_n": {"type": "number"},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.execute_grasp(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="perceive_grasp",
                description="Capture agent RGB-D, query GraspGen-X, and plan (or execute) a collision-free grasp.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "side": {
                            "type": "string",
                            "enum": ["auto", "left", "right"],
                            "default": "auto",
                        },
                        "bbox_xyxy": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "execute": {"type": "boolean", "default": False},
                        "desk_top_z": {"type": "number"},
                        "speed_scale": {"type": "number", "default": 0.70},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.perceive_and_grasp(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="place",
                description="Execute a guarded multi-stage place sequence (preplace -> descend -> release -> retract).",
                input_schema={
                    "type": "object",
                    "required": ["side", "position"],
                    "properties": {
                        "side": side_schema,
                        "position": pos_schema,
                        "quat_wxyz": quat_schema,
                        "preplace_height_m": {"type": "number", "default": 0.10},
                        "release_open_frac": {"type": "number", "default": 0.85},
                        "speed_scale": {"type": "number", "default": 0.80},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.place(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="set_gripper",
                description="Open or close the left or right gripper via open_frac (0..1) or width_m.",
                input_schema={
                    "type": "object",
                    "required": ["side"],
                    "properties": {
                        "side": side_schema,
                        "open_frac": {"type": "number"},
                        "width_m": {"type": "number"},
                        "duration_s": {"type": "number", "default": 0.45},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.set_gripper(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="go_ready",
                description="Move both OpenArm arms through the calibrated desk-safe homing trajectory to READY.",
                input_schema={
                    "type": "object",
                    "properties": {"speed_scale": {"type": "number", "default": 0.8}},
                },
                access="mutate",
            ),
            lambda a, c: self.go_ready(speed_scale=float(a.get("speed_scale", 0.8)), token=c.token),
        )
        reg.register(
            SkillSpec(
                name="go_park",
                description="Return both OpenArm arms through the calibrated reverse desk-safe trajectory to PARK.",
                input_schema={
                    "type": "object",
                    "properties": {"speed_scale": {"type": "number", "default": 0.8}},
                },
                access="mutate",
            ),
            lambda a, c: self.go_park(speed_scale=float(a.get("speed_scale", 0.8)), token=c.token),
        )
        reg.register(
            SkillSpec(
                name="get_obstacles",
                description="List dynamic collision obstacles in the OpenArm station.",
                access="read",
            ),
            lambda _a, _c: {"ok": True, "obstacles": self.checker.list_obstacles()},
        )
        reg.register(
            SkillSpec(
                name="manage_obstacles",
                description="Add, remove, list, or clear dynamic collision obstacles in the OpenArm station.",
                input_schema={
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "add", "remove", "clear"]},
                        "obstacle": {"type": "object"},
                        "obstacle_id": {"type": "string"},
                    },
                },
                access="mutate",
            ),
            self._handle_manage_obstacles,
        )
        reg.register(
            SkillSpec(
                name="get_station",
                description="Read physical station bounds (desk_top_z, safety_margin_m).",
                access="read",
            ),
            lambda _a, _c: self.get_station(),
        )
        reg.register(
            SkillSpec(
                name="set_station",
                description="Atomically update physical station bounds (e.g., desk_top_z, safety_margin_m).",
                input_schema={"type": "object", "properties": {"desk_top_z": {"type": "number"}}},
                access="mutate",
                mcp_name="robot_set_station",
            ),
            lambda a, _c: self.update_station(a) if a else self.get_station(),
        )
        reg.register(
            SkillSpec(
                name="calibration",
                description="Read hand-eye camera extrinsics and intrinsics.",
                access="read",
            ),
            lambda _a, _c: {"ok": True, "cameras": self.calibration.to_dict()},
        )
        reg.register(
            SkillSpec(
                name="stop",
                description="Immediately signal cancellation of any executing or preparing skill.",
                access="control",
            ),
            lambda a, _c: self.stop(str(a.get("reason", "stop_requested"))),
        )
        self._registry = reg
        return reg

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
    """Create unified ``embodied_ops.skills.SkillHttpServer`` preserving all OpenArm routes."""
    import json

    registry = service.build_registry()

    routes = (
        RouteBinding("GET", "/api/state", "get_state"),
        RouteBinding(
            "GET",
            "/api/scene",
            "observe_scene",
            arg_builder=lambda _b, qs: {
                "camera": qs.get("camera", ["agent"])[0],
                "include_image_b64": qs.get("include_image", ["0"])[0] in ("1", "true", "yes"),
            },
        ),
        RouteBinding("GET", "/api/obstacles", "get_obstacles"),
        RouteBinding("GET", "/api/calibration", "calibration"),
        RouteBinding("GET", "/api/station", "get_station"),
        RouteBinding("POST", "/api/plan/move_eef", "plan_move_eef"),
        RouteBinding("POST", "/api/skill/move_eef", "move_eef"),
        RouteBinding("POST", "/api/skill/move_bimanual_eef", "move_bimanual_eef"),
        RouteBinding("POST", "/api/skill/move_joints", "move_joints"),
        RouteBinding("POST", "/api/plan/grasp", "plan_grasp"),
        RouteBinding("POST", "/api/skill/grasp", "execute_grasp"),
        RouteBinding("POST", "/api/skill/perceive_grasp", "perceive_grasp"),
        RouteBinding("POST", "/api/skill/place", "place"),
        RouteBinding("POST", "/api/skill/gripper", "set_gripper"),
        RouteBinding("POST", "/api/skill/ready", "go_ready"),
        RouteBinding("POST", "/api/skill/park", "go_park"),
        RouteBinding("POST", "/api/skill/stop", "stop"),
        RouteBinding(
            "POST",
            "/api/obstacles",
            "manage_obstacles",
            arg_builder=lambda b, _q: {"action": "add", "obstacle": b},
        ),
        RouteBinding(
            "POST",
            "/api/obstacles/clear",
            "manage_obstacles",
            arg_builder=lambda _b, _q: {"action": "clear"},
        ),
        RouteBinding("POST", "/api/station", "set_station"),
    )

    def _custom_delete(path: str, _qs: dict[str, list[str]], _body: bytes | None):
        if path.startswith("/api/obstacles/"):
            obs_id = path[len("/api/obstacles/") :]
            res = registry.invoke(
                "manage_obstacles", {"action": "remove", "obstacle_id": obs_id}, caller="http"
            )
            # Preserve legacy HTTP 200 status for DELETE /api/obstacles/<id> (even when ok=False).
            http_status = (
                200
                if res.status_code in (200, 409) and res.payload.get("removed_id") == obs_id
                else res.status_code
            )
            return (
                http_status,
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
        routes=routes,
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
    server = create_skill_http_server(service, host=host, port=port)
    print(
        f"[PASS] OpenArm Agent Skill Server ready (backend={backend}) -> http://{host}:{port}",
        flush=True,
    )

    def _on_term(_signum: int, _frame: Any) -> None:
        service.stop("sigterm")
        server.request_stop()

    prev_term = signal.getsignal(signal.SIGTERM)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _on_term)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, prev_term)
        server.close(timeout_s=5.0)
        service.close()
    return 0
