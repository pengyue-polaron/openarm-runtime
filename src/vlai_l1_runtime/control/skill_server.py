"""Guarded Agent Skill Service & lightweight HTTP JSON server for OpenArm.

Exposes atomic, collision-verified robot skills (`get_state`, `observe_scene`,
`plan_move_eef`, `move_eef`, `plan_grasp`, `execute_grasp`, `place`,
`set_gripper`, `go_ready`, `go_park`, `obstacles`, `stop`) over a zero-dep
stdlib HTTP server so VLM/LLM Agents, GraspGen pipelines, and MCP bridges can
plan and execute manipulation safely across Sim and Real backends.
"""

from __future__ import annotations

import base64
import json
import math
import signal
import threading
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .backends import DryRunBackend, MuJoCoSimBackend, RealOap1Backend, RobotBackend
from .calibration import HandEyeCalibration
from .collision import Obstacle, SceneCollisionChecker
from .grasp import GraspCandidate, MultiStagePlan, plan_grasp_candidates, plan_place
from .openarm_model import OpenArmKinematics, PoseSE3, Side
from .planner import OpenArmMotionPlanner, PlannedTrajectory, parameterize_bimanual_waypoints

DEFAULT_SKILL_HOST = "127.0.0.1"
DEFAULT_SKILL_PORT = 8780
_MAX_BODY_BYTES = 2 * 1024 * 1024


class OpenArmSkillService:
    """Thread-safe guarded manipulation skill executor shared by HTTP and MCP."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        kinematics: OpenArmKinematics | None = None,
        calibration: HandEyeCalibration | None = None,
    ) -> None:
        self.backend = backend
        self.kinematics = kinematics or OpenArmKinematics()
        self.checker = SceneCollisionChecker(kinematics=self.kinematics)
        self.planner = OpenArmMotionPlanner(kinematics=self.kinematics, checker=self.checker)
        self.calibration = calibration or HandEyeCalibration.load()
        self._exec_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._busy = False
        self._last_action: dict[str, Any] = {"action": "idle", "ok": True}

    def close(self) -> None:
        self._stop_event.set()
        with self._exec_lock:
            self.backend.close()

    def stop(self) -> dict[str, Any]:
        with self._state_lock:
            self._stop_event.set()
            was_busy = self._busy
        return {"ok": True, "reason": "STOP_SIGNALLED", "busy": was_busy}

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
        jpg = self.backend.capture_camera_jpeg(camera)
        payload: dict[str, Any] = {
            "ok": True,
            "camera": camera,
            "image_available": jpg is not None,
            "image_bytes": 0 if jpg is None else len(jpg),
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
            with self._exec_lock:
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
    ) -> dict[str, Any]:
        """Run guarded phases; caller MUST hold `self._exec_lock`."""
        phase_results = []
        for name, traj, force_lim in phases:
            res = self.backend.execute_trajectory(
                traj, self._stop_event, stop_on_contact_n=force_lim
            )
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
    ) -> dict[str, Any]:
        """Serialize state read -> plan -> execute under `_exec_lock` to avoid stale-start races."""
        if not self._exec_lock.acquire(blocking=False):
            return {"ok": False, "reason": "BUSY", "detail": "Another robot action is executing"}
        with self._state_lock:
            self._stop_event.clear()
            self._busy = True
        try:
            return plan_and_exec(action_name)
        finally:
            with self._state_lock:
                self._busy = False
            self._exec_lock.release()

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

    def move_eef(self, params: dict[str, Any]) -> dict[str, Any]:
        def _do(name: str) -> dict[str, Any]:
            plan, summary = self.plan_move_eef(params)
            if not plan.success:
                return {**summary, "executed": False, "reason": plan.reason}
            force_lim = params.get("stop_on_contact_n")
            exec_res = self._execute_phases_locked(
                name, [("move_eef", plan, None if force_lim is None else float(force_lim))]
            )
            return {
                **exec_res,
                "target_pose_base": summary["target_pose_base"],
                "plan": summary["plan"],
            }

        return self._run_exclusive("move_eef", _do)

    def move_bimanual_eef(self, params: dict[str, Any]) -> dict[str, Any]:
        def _do(name: str) -> dict[str, Any]:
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
            exec_res = self._execute_phases_locked(name, [("move_bimanual_eef", plan, None)])
            return {
                **exec_res,
                "left_pose_base": left_pose.to_dict(),
                "right_pose_base": right_pose.to_dict(),
                "plan": plan.to_summary_dict(),
            }

        return self._run_exclusive("move_bimanual_eef", _do)

    def move_joints(self, params: dict[str, Any]) -> dict[str, Any]:
        side = self._parse_side(str(params["side"]))
        if "q_deg" in params:
            q_goal = np.deg2rad(params["q_deg"])
        elif "q_rad" in params:
            q_goal = np.asarray(params["q_rad"], dtype=np.float64)
        else:
            raise ValueError("move_joints requires 'q_deg' or 'q_rad'")

        def _do(name: str) -> dict[str, Any]:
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
            return self._execute_phases_locked(name, [("move_joints", plan, None)])

        return self._run_exclusive("move_joints", _do)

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

    def execute_grasp(self, params: dict[str, Any]) -> dict[str, Any]:
        def _do(name: str) -> dict[str, Any]:
            gplan, summary = self.plan_grasp(params)
            if not gplan.success:
                return {**summary, "executed": False, "reason": gplan.reason}
            exec_res = self._execute_phases_locked(
                name, [(p.name, p.trajectory, p.stop_on_contact_n) for p in gplan.phases]
            )
            return {**exec_res, "plan": summary["plan"]}

        return self._run_exclusive("execute_grasp", _do)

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

    def perceive_and_grasp(self, params: dict[str, Any]) -> dict[str, Any]:
        """Capture agent-only D455 RGB-D -> 4090 GraspGen-X -> IK/collision plan (and optional execute)."""
        from .agent_rgbd import (
            DEFAULT_RGB_TO_DEPTH_SHIFT_UV,
            capture_agent_rgbd,
            rgb_bbox_to_depth_bbox,
        )
        from .graspgen_client import GraspGenClient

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
        if "agent" in self.calibration.cameras and self.calibration.cameras["agent"].intrinsics is not None:
            ci = self.calibration.cameras["agent"].intrinsics
            intr_dict = {"fx": ci.fx, "fy": ci.fy, "cx": ci.cx, "cy": ci.cy}

        frame = capture_agent_rgbd(serial=serial, with_rgb=bool(debug_img), intrinsics=intr_dict)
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
        ) -> tuple[Side | None, MultiStagePlan | None, dict[str, Any] | None, dict[str, Any] | None, int]:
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
                if gplan.success and (best_p is None or gplan.selected_score > best_p.selected_score):
                    best_s, best_p, best_sum = s_try, gplan, summary
            return best_s, best_p, best_sum, last_sum, len(cands)

        if not execute:
            prev_station = self.checker.station
            try:
                if desk_top_z is not None:
                    self.update_station({"desk_top_z": desk_top_z})
                best_side, best_plan, best_summary, last_summary, cand_n = _plan_best(
                    self.backend.get_state()
                )
            finally:
                if desk_top_z is not None:
                    with self._exec_lock:
                        self.checker.station = prev_station
            if best_plan is None or best_summary is None or best_side is None:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": (last_summary or {}).get("plan", {}).get("reason", "NO_FEASIBLE_GRASP"),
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

        if desk_top_z is not None:
            self.update_station({"desk_top_z": desk_top_z})

        def _do(name: str) -> dict[str, Any]:
            best_side, best_plan, best_summary, last_summary, cand_n = _plan_best(
                self.backend.get_state()
            )
            if best_plan is None or best_summary is None or best_side is None:
                return {
                    "ok": False,
                    "executed": False,
                    "reason": (last_summary or {}).get("plan", {}).get("reason", "NO_FEASIBLE_GRASP"),
                    "inference": infer_meta,
                    "candidate_count": cand_n,
                    "top_candidate_cam": raw_candidates[0],
                    "plan": (last_summary or {}).get("plan"),
                }
            exec_res = self._execute_phases_locked(
                name, [(p.name, p.trajectory, p.stop_on_contact_n) for p in best_plan.phases]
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

        return self._run_exclusive("perceive_grasp", _do)

    @staticmethod
    def _save_grasp_debug_overlay(frame: Any, candidates: list[dict[str, Any]], out_path: Path) -> None:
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

    def place(self, params: dict[str, Any]) -> dict[str, Any]:
        side = self._parse_side(str(params["side"]))

        def _do(name: str) -> dict[str, Any]:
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
                name, [(p.name, p.trajectory, p.stop_on_contact_n) for p in pplan.phases]
            )
            return {**exec_res, "plan": pplan.to_summary_dict()}

        return self._run_exclusive("place", _do)

    def set_gripper(self, params: dict[str, Any]) -> dict[str, Any]:
        side = self._parse_side(str(params["side"]))
        if "width_m" in params and params["width_m"] is not None:
            frac = self.kinematics.width_m_to_open_frac(float(params["width_m"]))
        elif "open_frac" in params and params["open_frac"] is not None:
            frac = max(0.0, min(1.0, float(params["open_frac"])))
        else:
            raise ValueError("set_gripper requires 'open_frac' (0..1) or 'width_m'")

        def _do(name: str) -> dict[str, Any]:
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
            return self._execute_phases_locked(name, [("set_gripper", traj, None)])

        return self._run_exclusive("set_gripper", _do)

    def go_ready(self, *, speed_scale: float = 0.8) -> dict[str, Any]:
        def _do(name: str) -> dict[str, Any]:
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
            return self._execute_phases_locked(name, [("go_ready", traj, None)])

        return self._run_exclusive("go_ready", _do)

    def go_park(self, *, speed_scale: float = 0.8) -> dict[str, Any]:
        def _do(name: str) -> dict[str, Any]:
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
            return self._execute_phases_locked(name, [("go_park", traj, None)])

        return self._run_exclusive("go_park", _do)


def build_skill_service(
    backend_name: str = "sim",
    *,
    mjcf_path: Path | None = None,
    realtime_sim: bool = False,
    policy_socket: Path = Path("/run/vlai-l1/openarm-policy.sock"),
    vl1s_socket: Path = Path("/run/vlai-l1/teleop-state.sock"),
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
) -> ThreadingHTTPServer:
    """Create lightweight HTTP JSON server wrapping `OpenArmSkillService`."""

    class SkillHandler(BaseHTTPRequestHandler):
        server_version = "OpenArmSkillServer/1"

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            if length > _MAX_BODY_BYTES:
                raise ValueError("Request body exceeds 2 MB limit")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path in ("/health", "/healthz"):
                    st = service.backend.get_state()
                    self._send_json(
                        HTTPStatus.OK, {"ok": True, "backend": st.backend, "live": st.live}
                    )
                elif path == "/api/state":
                    self._send_json(HTTPStatus.OK, service.get_state())
                elif path == "/api/scene":
                    cam = qs.get("camera", ["agent"])[0]
                    inc = qs.get("include_image", ["0"])[0] in ("1", "true", "yes")
                    self._send_json(
                        HTTPStatus.OK, service.observe_scene(camera=cam, include_image_b64=inc)
                    )
                elif path == "/api/obstacles":
                    self._send_json(
                        HTTPStatus.OK, {"ok": True, "obstacles": service.checker.list_obstacles()}
                    )
                elif path == "/api/calibration":
                    self._send_json(
                        HTTPStatus.OK, {"ok": True, "cameras": service.calibration.to_dict()}
                    )
                elif path == "/api/station":
                    self._send_json(HTTPStatus.OK, service.get_station())
                elif path.startswith("/api/camera/") and path.endswith(".jpg"):
                    role = path[len("/api/camera/") : -len(".jpg")]
                    jpg = service.backend.capture_camera_jpeg(role)
                    if jpg is None:
                        self._send_json(
                            HTTPStatus.NOT_FOUND, {"ok": False, "error": f"No frame for {role}"}
                        )
                        return
                    self.send_response(int(HTTPStatus.OK))
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                else:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"}
                    )
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            try:
                body = self._read_json()
                if path == "/api/plan/move_eef":
                    _, res = service.plan_move_eef(body)
                elif path == "/api/skill/move_eef":
                    res = service.move_eef(body)
                elif path == "/api/skill/move_bimanual_eef":
                    res = service.move_bimanual_eef(body)
                elif path == "/api/skill/move_joints":
                    res = service.move_joints(body)
                elif path == "/api/plan/grasp":
                    _, res = service.plan_grasp(body)
                elif path == "/api/skill/grasp":
                    res = service.execute_grasp(body)
                elif path == "/api/skill/perceive_grasp":
                    res = service.perceive_and_grasp(body)
                elif path == "/api/skill/place":
                    res = service.place(body)
                elif path == "/api/skill/gripper":
                    res = service.set_gripper(body)
                elif path == "/api/skill/ready":
                    res = service.go_ready(speed_scale=float(body.get("speed_scale", 0.8)))
                elif path == "/api/skill/park":
                    res = service.go_park(speed_scale=float(body.get("speed_scale", 0.8)))
                elif path == "/api/skill/stop":
                    res = service.stop()
                elif path == "/api/obstacles":
                    res = service.add_obstacle(body)
                elif path == "/api/obstacles/clear":
                    res = service.clear_obstacles()
                elif path == "/api/station":
                    res = service.update_station(body)
                else:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"}
                    )
                    return
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

        def do_DELETE(self) -> None:
            path = urlsplit(self.path).path
            if path.startswith("/api/obstacles/"):
                obs_id = path[len("/api/obstacles/") :]
                self._send_json(HTTPStatus.OK, service.remove_obstacle(obs_id))
            else:
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"}
                )

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), SkillHandler)
    server.daemon_threads = True
    return server


def serve_skill_server(
    *,
    backend: str = "sim",
    host: str = DEFAULT_SKILL_HOST,
    port: int = DEFAULT_SKILL_PORT,
    mjcf_path: Path | None = None,
    realtime_sim: bool = False,
    policy_socket: Path = Path("/run/vlai-l1/openarm-policy.sock"),
    vl1s_socket: Path = Path("/run/vlai-l1/teleop-state.sock"),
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
        service.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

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
        server.server_close()
        service.close()
    return 0
