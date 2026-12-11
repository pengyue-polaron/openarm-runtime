"""OpenArm RGB-D perception, GraspGen-X candidate ranking, and debug overlay helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from embodied_ops.skills import CancellationToken

from .grasp import GraspCandidate, MultiStagePlan
from .openarm_model import Side, matrix_to_quat_wxyz, quat_wxyz_to_matrix

if TYPE_CHECKING:
    from .skill_server import OpenArmSkillService


def prepare_openarm_grasp_candidates(
    service: OpenArmSkillService,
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
    if not (math.isfinite(tip_backoff_m) and 0.0 <= tip_backoff_m <= 0.06):
        raise ValueError(f"tip_backoff_m out of safe range [0.0, 0.06]: {tip_backoff_m}")

    ideal_az = np.array([0.35, 0.0, -0.937], dtype=np.float64)
    ideal_az /= float(np.linalg.norm(ideal_az))
    z_flip = np.diag([-1.0, -1.0, 1.0])

    scored: list[tuple[bool, float, dict[str, Any]]] = []
    for idx, item in enumerate(raw_candidates):
        cand = GraspCandidate.from_dict(item, index=idx)
        pose_b = (
            service.calibration.camera_pose_to_base(
                cand.frame,
                cand.to_pose(),
                kinematics=service.kinematics,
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


def estimate_bbox_center_base(
    service: OpenArmSkillService,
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
    return service.calibration.camera_points_to_base(
        "agent", pt_cam, kinematics=service.kinematics, q_left=q_left, q_right=q_right
    )


def save_grasp_debug_overlay(frame: Any, candidates: list[dict[str, Any]], out_path: Path) -> None:
    """Render top GraspGen-X candidate poses onto the agent RGB frame."""
    import cv2

    from .agent_rgbd import DEFAULT_RGB_TO_DEPTH_SHIFT_UV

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
        rot = quat_wxyz_to_matrix(c["quat_wxyz"])
        p_pre = p - rot[:, 2] * 0.07
        p_l = p + rot[:, 1] * 0.04
        p_r = p - rot[:, 1] * 0.04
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


def run_perceive_and_grasp(
    service: OpenArmSkillService,
    params: dict[str, Any],
    token: CancellationToken | None,
) -> dict[str, Any]:
    """Capture agent-only D455 RGB-D -> 4090 GraspGen-X -> IK/collision plan (and optional execute)."""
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
        "agent" in service.calibration.cameras
        and service.calibration.cameras["agent"].intrinsics is not None
    ):
        ci = service.calibration.cameras["agent"].intrinsics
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
        save_grasp_debug_overlay(frame, raw_candidates[:5], Path(str(debug_img)))

    if not raw_candidates:
        return {
            "ok": False,
            "executed": False,
            "reason": "NO_GRASP_CANDIDATES",
            "inference": infer,
        }

    sides_to_try: list[Side] = (
        ["right", "left"] if side_req == "auto" else [service._parse_side(side_req)]
    )
    infer_meta = {k: v for k, v in infer.items() if k != "candidates"}

    def _plan_best(
        st_cur: Any,
    ) -> tuple[
        Side | None, MultiStagePlan | None, dict[str, Any] | None, dict[str, Any] | None, int
    ]:
        target_center = (
            estimate_bbox_center_base(
                service, frame, depth_bbox, q_left=st_cur.q_left, q_right=st_cur.q_right
            )
            if depth_bbox is not None
            else None
        )
        cands = prepare_openarm_grasp_candidates(
            service,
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
            gplan, summary = service.plan_grasp(plan_params)
            last_sum = summary
            if gplan.success and (best_p is None or gplan.selected_score > best_p.selected_score):
                best_s, best_p, best_sum = s_try, gplan, summary
        return best_s, best_p, best_sum, last_sum, len(cands)

    if not execute:
        with service._station_lock:
            prev_station = service.checker.station
        try:
            if desk_top_z is not None:
                service.update_station({"desk_top_z": desk_top_z})
            best_side, best_plan, best_summary, last_summary, cand_n = _plan_best(
                service.backend.get_state()
            )
        finally:
            if desk_top_z is not None:
                with service._station_lock:
                    service.checker.station = prev_station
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

    def _do(name: str, tok: CancellationToken) -> dict[str, Any]:
        tok.raise_if_cancelled()
        if desk_top_z is not None:
            service.update_station({"desk_top_z": desk_top_z})
        best_side, best_plan, best_summary, last_summary, cand_n = _plan_best(
            service.backend.get_state()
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
        exec_res = service._execute_phases_locked(
            name, [(p.name, p.trajectory, p.stop_on_contact_n) for p in best_plan.phases], tok
        )
        st_after = service.backend.get_state()
        grip_frac = st_after.gripper_left if best_side == "left" else st_after.gripper_right
        grip_w_m = service.kinematics.open_frac_to_width_m(grip_frac)
        exec_res["selected_side"] = best_side
        exec_res["gripper_width_m"] = round(float(grip_w_m), 4)
        exec_res["grasp_held"] = bool(exec_res.get("ok") and grip_w_m > 0.004)
        exec_res["plan"] = best_summary["plan"]
        exec_res["inference"] = infer_meta
        return exec_res

    return service._run_exclusive("perceive_grasp", _do, token=token)
