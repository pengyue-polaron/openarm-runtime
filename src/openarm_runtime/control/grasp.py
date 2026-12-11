"""GraspGen / pick-and-place multi-stage planning pipeline for OpenArm.

Accepts single 6-DoF grasp poses or a scored batch of GraspGen candidates (in
base frame or camera frame via HandEyeCalibration), filters them through 7-DOF
IK + full station/obstacle collision checks, ranks feasible grasps, and produces
an executable multi-stage plan:
    approach (to pregrasp) -> open gripper -> linear descend -> close -> linear lift
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .openarm_model import PoseSE3, Side
from .planner import OpenArmMotionPlanner, PlannedTrajectory, parameterize_bimanual_waypoints


@dataclass(frozen=True)
class GraspCandidate:
    """One 6-DoF grasp proposal (GraspGen / Contact-GraspNet / Agent format)."""

    position: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    width_m: float = 0.06
    score: float = 1.0
    candidate_id: str = "grasp_0"
    frame: str = "base"  # "base" or camera role (e.g. "agent", "wrist_right")

    def to_pose(self) -> PoseSE3:
        return PoseSE3.from_pos_quat(self.position, self.quat_wxyz)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], index: int = 0) -> GraspCandidate:
        pos = tuple(float(v) for v in raw["position"])
        quat = tuple(float(v) for v in raw["quat_wxyz"])
        if len(pos) != 3 or len(quat) != 4:
            raise ValueError("GraspCandidate requires 3D position and 4D quat_wxyz")
        return cls(
            position=(pos[0], pos[1], pos[2]),
            quat_wxyz=(quat[0], quat[1], quat[2], quat[3]),
            width_m=float(raw.get("width_m", 0.06)),
            score=float(raw.get("score", 1.0)),
            candidate_id=str(raw.get("candidate_id", f"grasp_{index}")),
            frame=str(raw.get("frame", "base")),
        )


@dataclass
class ActionPhase:
    """One executable phase inside a multi-stage pick or place plan."""

    name: str
    trajectory: PlannedTrajectory
    stop_on_contact_n: float | None = None


@dataclass
class MultiStagePlan:
    """Validated multi-stage manipulation plan (grasp or place)."""

    success: bool
    reason: str
    side: Side
    selected_candidate_id: str | None = None
    selected_score: float = 0.0
    evaluated_count: int = 0
    feasible_count: int = 0
    rejection_counts: dict[str, int] = field(default_factory=dict)
    phases: list[ActionPhase] = field(default_factory=list)
    detail: str = ""

    @property
    def total_duration_s(self) -> float:
        return sum(p.trajectory.duration_s for p in self.phases)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "reason": self.reason,
            "side": self.side,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_score": round(float(self.selected_score), 4),
            "evaluated_count": self.evaluated_count,
            "feasible_count": self.feasible_count,
            "rejection_counts": dict(self.rejection_counts),
            "total_duration_s": round(float(self.total_duration_s), 4),
            "phases": [
                {
                    "name": p.name,
                    "stop_on_contact_n": p.stop_on_contact_n,
                    **p.trajectory.to_summary_dict(),
                }
                for p in self.phases
            ],
            "detail": self.detail,
        }


def _gripper_phase(
    q_left: np.ndarray,
    q_right: np.ndarray,
    g_left_start: float,
    g_right_start: float,
    g_left_end: float,
    g_right_end: float,
    *,
    rate_hz: float = 150.0,
    duration_s: float = 0.45,
) -> PlannedTrajectory:
    samples, dur = parameterize_bimanual_waypoints(
        [q_left.copy(), q_left.copy()],
        [q_right.copy(), q_right.copy()],
        [g_left_start, g_left_end],
        [g_right_start, g_right_end],
        rate_hz=rate_hz,
        min_segment_s=duration_s,
    )
    return PlannedTrajectory(
        success=True,
        reason="OK",
        planner_used="gripper",
        samples=samples,
        waypoints_q=[q_left.copy()],
        duration_s=dur,
        detail=f"gripper -> L={g_left_end:.2f}, R={g_right_end:.2f}",
    )


def plan_grasp_candidates(
    planner: OpenArmMotionPlanner,
    side: Side,
    q_start_left: Sequence[float],
    q_start_right: Sequence[float],
    candidates: Sequence[GraspCandidate],
    *,
    gripper_left: float = 0.5,
    gripper_right: float = 0.5,
    pregrasp_offset_m: float = 0.08,
    lift_height_m: float = 0.10,
    close_open_frac: float = 0.0,
    target_obstacle_id: str | None = None,
    speed_scale: float = 0.85,
    max_candidates_eval: int = 24,
    contact_force_limit_n: float | None = None,
) -> MultiStagePlan:
    """Rank scored GraspGen candidates and build a collision-free pick plan."""
    if not candidates:
        return MultiStagePlan(
            success=False,
            reason="NO_CANDIDATES",
            side=side,
            detail="No grasp candidates provided",
        )

    kin = planner.kinematics
    ql0 = kin.clamp_joints("left", q_start_left)
    qr0 = kin.clamp_joints("right", q_start_right)
    q_start_active = ql0 if side == "left" else qr0
    q_other = qr0 if side == "left" else ql0
    ignored = {target_obstacle_id} if target_obstacle_id else None

    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)[:max_candidates_eval]
    rejections: dict[str, int] = {}
    feasible: list[tuple[float, GraspCandidate, np.ndarray, np.ndarray, np.ndarray]] = []

    for cand in ordered:
        grasp_pose = cand.to_pose()
        # Back off along TCP -Z approach axis for pre-grasp
        approach_dir = grasp_pose.rotation[:, 2]
        pregrasp_pose = PoseSE3(
            position=grasp_pose.position - pregrasp_offset_m * approach_dir,
            rotation=grasp_pose.rotation,
        )
        lift_pose = PoseSE3(
            position=grasp_pose.position + np.array([0.0, 0.0, lift_height_m], dtype=np.float64),
            rotation=grasp_pose.rotation,
        )

        # 1. Pre-grasp IK + collision check (must be completely clear of obstacles & desk)
        ik_pre = kin.solve_ik(
            side, pregrasp_pose, q_init=q_start_active, q_other=q_other, restarts=3
        )
        if not ik_pre.success:
            rejections["PREGRASP_IK_UNREACHABLE"] = rejections.get("PREGRASP_IK_UNREACHABLE", 0) + 1
            continue
        rep_pre = planner._check_single_side(side, ik_pre.q_rad, q_other)
        if rep_pre.collision:
            rejections[f"PREGRASP_{rep_pre.reason}"] = (
                rejections.get(f"PREGRASP_{rep_pre.reason}", 0) + 1
            )
            continue

        # 2. Grasp IK (warm-started from pre-grasp; allow fingertips close to desk/target)
        ik_grasp = kin.solve_ik(
            side,
            grasp_pose,
            q_init=ik_pre.q_rad,
            q_other=q_other,
            q_nominal=ik_pre.q_rad,
            avoid_collisions=False,
            restarts=1,
        )
        if not ik_grasp.success:
            rejections["GRASP_IK_UNREACHABLE"] = rejections.get("GRASP_IK_UNREACHABLE", 0) + 1
            continue
        rep_grasp = planner._check_single_side(
            side,
            ik_grasp.q_rad,
            q_other,
            allow_tcp_near_desk_m=0.042,
            ignore_obstacles=ignored,
        )
        if rep_grasp.collision:
            rejections[f"GRASP_{rep_grasp.reason}"] = (
                rejections.get(f"GRASP_{rep_grasp.reason}", 0) + 1
            )
            continue

        # 3. Lift IK (warm-started from grasp)
        ik_lift = kin.solve_ik(
            side,
            lift_pose,
            q_init=ik_grasp.q_rad,
            q_other=q_other,
            q_nominal=ik_pre.q_rad,
            restarts=1,
        )
        if not ik_lift.success:
            rejections["LIFT_IK_UNREACHABLE"] = rejections.get("LIFT_IK_UNREACHABLE", 0) + 1
            continue
        rep_lift = planner._check_single_side(
            side, ik_lift.q_rad, q_other, ignore_obstacles=ignored
        )
        if rep_lift.collision:
            rejections[f"LIFT_{rep_lift.reason}"] = rejections.get(f"LIFT_{rep_lift.reason}", 0) + 1
            continue

        travel_cost = float(np.linalg.norm(ik_pre.q_rad - q_start_active))
        rank_score = float(cand.score) - 0.12 * travel_cost
        feasible.append((rank_score, cand, ik_pre.q_rad, ik_grasp.q_rad, ik_lift.q_rad))

    if not feasible:
        return MultiStagePlan(
            success=False,
            reason="NO_FEASIBLE_GRASP",
            side=side,
            evaluated_count=len(ordered),
            feasible_count=0,
            rejection_counts=rejections,
            detail=f"0/{len(ordered)} grasp candidates feasible: {rejections}",
        )

    feasible.sort(key=lambda item: item[0], reverse=True)

    # Plan full motion for top ranked feasible candidates until one succeeds
    for _, cand, q_pre, q_grasp, q_lift in feasible[:5]:
        open_frac = min(1.0, max(0.35, kin.width_m_to_open_frac(cand.width_m + 0.025)))
        gl_open = open_frac if side == "left" else gripper_left
        gr_open = open_frac if side == "right" else gripper_right
        gl_close = close_open_frac if side == "left" else gripper_left
        gr_close = close_open_frac if side == "right" else gripper_right

        p_open_pre = _gripper_phase(
            ql0,
            qr0,
            gripper_left,
            gripper_right,
            gl_open,
            gr_open,
            rate_hz=planner.rate_hz,
            duration_s=0.35,
        )

        p_approach = planner.plan_joint_move(
            side,
            ql0,
            qr0,
            q_pre,
            gripper_left=gl_open,
            gripper_right=gr_open,
            speed_scale=speed_scale,
        )
        if not p_approach.success:
            rejections[f"APPROACH_{p_approach.reason}"] = (
                rejections.get(f"APPROACH_{p_approach.reason}", 0) + 1
            )
            continue

        ql_pre, qr_pre = (q_pre, qr0) if side == "left" else (ql0, q_pre)
        p_descend = planner.plan_joint_move(
            side,
            ql_pre,
            qr_pre,
            q_grasp,
            gripper_left=gl_open,
            gripper_right=gr_open,
            speed_scale=min(0.55, speed_scale),
            allow_tcp_near_desk_m=0.042,
            ignore_obstacles=ignored,
            use_rrt=False,
        )
        if not p_descend.success:
            rejections[f"DESCEND_{p_descend.reason}"] = (
                rejections.get(f"DESCEND_{p_descend.reason}", 0) + 1
            )
            continue

        ql_grasp, qr_grasp = (q_grasp, qr0) if side == "left" else (ql0, q_grasp)
        p_close = _gripper_phase(
            ql_grasp,
            qr_grasp,
            gl_open,
            gr_open,
            gl_close,
            gr_close,
            rate_hz=planner.rate_hz,
            duration_s=0.45,
        )

        p_lift = planner.plan_joint_move(
            side,
            ql_grasp,
            qr_grasp,
            q_lift,
            gripper_left=gl_close,
            gripper_right=gr_close,
            speed_scale=min(0.65, speed_scale),
            allow_tcp_near_desk_m=0.042,
            ignore_obstacles=ignored,
            use_rrt=False,
        )
        if not p_lift.success:
            rejections[f"LIFT_PATH_{p_lift.reason}"] = (
                rejections.get(f"LIFT_PATH_{p_lift.reason}", 0) + 1
            )
            continue

        phases = []
        if abs(gl_open - gripper_left) > 0.02 or abs(gr_open - gripper_right) > 0.02:
            phases.append(ActionPhase("open_pregrasp", p_open_pre))
        phases.extend(
            [
                ActionPhase("approach_pregrasp", p_approach),
                ActionPhase("descend_to_grasp", p_descend, stop_on_contact_n=contact_force_limit_n),
                ActionPhase("close_gripper", p_close),
                ActionPhase("lift_object", p_lift),
            ]
        )

        return MultiStagePlan(
            success=True,
            reason="OK",
            side=side,
            selected_candidate_id=cand.candidate_id,
            selected_score=cand.score,
            evaluated_count=len(ordered),
            feasible_count=len(feasible),
            rejection_counts=rejections,
            phases=phases,
            detail=f"Selected {cand.candidate_id} (score={cand.score:.3f})",
        )

    return MultiStagePlan(
        success=False,
        reason="PATH_BLOCKED",
        side=side,
        evaluated_count=len(ordered),
        feasible_count=len(feasible),
        rejection_counts=rejections,
        detail=f"Feasible IK candidates found ({len(feasible)}), but approach/descend paths blocked: {rejections}",
    )


def plan_place(
    planner: OpenArmMotionPlanner,
    side: Side,
    q_start_left: Sequence[float],
    q_start_right: Sequence[float],
    place_pose: PoseSE3,
    *,
    gripper_left: float = 0.0,
    gripper_right: float = 0.0,
    preplace_height_m: float = 0.10,
    release_open_frac: float = 0.85,
    speed_scale: float = 0.8,
    contact_force_limit_n: float | None = None,
) -> MultiStagePlan:
    """Plan collision-free preplace -> descend -> open gripper -> retreat."""
    kin = planner.kinematics
    ql0 = kin.clamp_joints("left", q_start_left)
    qr0 = kin.clamp_joints("right", q_start_right)
    q_start_active = ql0 if side == "left" else qr0

    preplace_pose = PoseSE3(
        position=place_pose.position + np.array([0.0, 0.0, preplace_height_m], dtype=np.float64),
        rotation=place_pose.rotation,
    )

    p_approach = planner.plan_move_eef(
        side,
        ql0,
        qr0,
        preplace_pose,
        gripper_left=gripper_left,
        gripper_right=gripper_right,
        speed_scale=speed_scale,
    )
    if not p_approach.success or p_approach.target_q_rad is None:
        return MultiStagePlan(
            success=False,
            reason=p_approach.reason,
            side=side,
            detail=f"Pre-place failed: {p_approach.detail}",
        )

    q_pre = p_approach.target_q_rad
    ql_pre, qr_pre = (q_pre, qr0) if side == "left" else (ql0, q_pre)

    ik_place = kin.solve_ik(
        side,
        place_pose,
        q_init=q_pre,
        q_other=(qr0 if side == "left" else ql0),
        q_nominal=q_pre,
        avoid_collisions=False,
        restarts=2,
    )
    if not ik_place.success:
        return MultiStagePlan(
            success=False,
            reason="IK_UNREACHABLE",
            side=side,
            detail=f"Place pose IK failed (pos_err={ik_place.pos_error_m * 1000:.1f}mm)",
        )
    p_descend = planner.plan_joint_move(
        side,
        ql_pre,
        qr_pre,
        ik_place.q_rad,
        gripper_left=gripper_left,
        gripper_right=gripper_right,
        speed_scale=min(0.55, speed_scale),
        allow_tcp_near_desk_m=0.042,
        use_rrt=False,
    )
    if not p_descend.success:
        return MultiStagePlan(
            success=False,
            reason=p_descend.reason,
            side=side,
            detail=f"Place descent failed: {p_descend.detail}",
        )

    ql_pl, qr_pl = (ik_place.q_rad, qr0) if side == "left" else (ql0, ik_place.q_rad)
    gl_open = release_open_frac if side == "left" else gripper_left
    gr_open = release_open_frac if side == "right" else gripper_right
    p_open = _gripper_phase(
        ql_pl,
        qr_pl,
        gripper_left,
        gripper_right,
        gl_open,
        gr_open,
        rate_hz=planner.rate_hz,
        duration_s=0.45,
    )

    p_retreat = planner.plan_joint_move(
        side,
        ql_pl,
        qr_pl,
        q_pre,
        gripper_left=gl_open,
        gripper_right=gr_open,
        speed_scale=min(0.75, speed_scale),
        allow_tcp_near_desk_m=0.042,
        use_rrt=False,
    )
    if not p_retreat.success:
        return MultiStagePlan(
            success=False,
            reason=p_retreat.reason,
            side=side,
            detail=f"Place retreat failed: {p_retreat.detail}",
        )
    _ = q_start_active
    return MultiStagePlan(
        success=True,
        reason="OK",
        side=side,
        evaluated_count=1,
        feasible_count=1,
        phases=[
            ActionPhase("approach_preplace", p_approach),
            ActionPhase("descend_to_place", p_descend, stop_on_contact_n=contact_force_limit_n),
            ActionPhase("open_gripper", p_open),
            ActionPhase("retreat_up", p_retreat),
        ],
        detail="Place plan ready",
    )
