"""GraspGen-X inference and read-only OpenArm grasp planning."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from uuid import uuid4

import numpy as np
from embodied_ops.inference import GraspCandidate, GraspGenHttpClient

from .agent_rgbd import AgentRgbdFrame
from .backends import RobotStateSnapshot
from .collision import SceneCollisionChecker
from .grasp import MultiStagePlan, plan_grasp_candidates
from .openarm_model import Side, matrix_to_quat_wxyz, quat_wxyz_to_matrix
from .planner import OpenArmMotionPlanner

BBox = tuple[int, int, int, int]
FRAME_MAX_AGE_S = 30.0


@dataclass
class GraspObservation:
    frame: AgentRgbdFrame
    stop_generation: int
    frame_id: str = field(default_factory=lambda: uuid4().hex)
    captured_at: float = field(default_factory=time.monotonic)
    pending: PendingGrasp | None = None
    last_inference: tuple[BBox, int, list[GraspCandidate], float] | None = None

    def check_fresh(self) -> None:
        if time.monotonic() - self.captured_at > FRAME_MAX_AGE_S:
            raise ValueError("Expired frame_id, capture a new grasp observation")

    def infer(
        self, client: GraspGenHttpClient, bbox: BBox, topk: int = 24
    ) -> tuple[list[GraspCandidate], float]:
        cached = self.last_inference
        if cached and cached[:2] == (bbox, topk):
            return cached[2], cached[3]
        intr = self.frame.intrinsics
        x0, y0, x1, y1 = bbox
        if not (0 <= x0 < x1 <= intr.width and 0 <= y0 < y1 <= intr.height):
            raise ValueError("bbox_xyxy outside the observed image")
        result = client.infer_from_depth_b64(
            depth_mm_b64=self.frame.depth_b64(),
            width=intr.width,
            height=intr.height,
            fx=intr.fx,
            fy=intr.fy,
            cx=intr.cx,
            cy=intr.cy,
            bbox_xyxy=bbox,
            topk=topk,
            camera_role="agent",
        )
        if not result["ok"]:
            raise RuntimeError(result.get("reason", "GraspGen-X inference failed"))
        candidates = [
            GraspCandidate.from_dict(item, default_frame="agent") for item in result["candidates"]
        ]
        self.check_fresh()
        self.last_inference = bbox, topk, candidates, result["infer_ms"]
        return candidates, result["infer_ms"]


def _target_center(frame: AgentRgbdFrame, bbox: BBox) -> np.ndarray | None:
    """Deproject the median target location for ranking nearby grasps."""
    x0, y0, x1, y1 = bbox
    patch = frame.depth_mm[y0:y1, x0:x1] * 0.001
    ys, xs = np.nonzero((patch > 0.25) & (patch < 1.25))
    if len(xs) < 20:
        return None
    intr = frame.intrinsics
    z = patch[ys, xs]
    x = (xs + x0 - intr.cx) * z / intr.fx
    y = (ys + y0 - intr.cy) * z / intr.fy
    return (frame.t_base_camera @ [np.median(x), np.median(y), np.median(z), 1])[:3]


def prepare_openarm_grasp_candidates(
    frame: AgentRgbdFrame, bbox: BBox, candidates: list[GraspCandidate]
) -> list[GraspCandidate]:
    """The server already returns TCP poses. Only change frame and expand jaw symmetry."""
    center = _target_center(frame, bbox)
    ranked = []
    for cand in candidates:
        if cand.frame == "base":
            base = cand
        elif cand.frame in ("agent", "camera"):
            base = cand.transformed(frame.t_base_camera)
        else:
            raise ValueError(f"Unexpected grasp frame {cand.frame!r}")
        rot = quat_wxyz_to_matrix(base.quat_wxyz)
        approach = rot[:, 2]
        distance = (
            0.0 if center is None else float(np.linalg.norm(base.position_m[:2] - center[:2]))
        )
        alignment = float(approach @ [0.35, 0.0, -0.937])
        score = base.score + 0.55 * alignment - 4.0 * max(0.0, distance - 0.015)
        preferred = approach[2] <= -0.35 and distance <= 0.09
        ranked.append((preferred, replace(base, score=score)))
        flipped = matrix_to_quat_wxyz(rot @ np.diag([-1.0, -1.0, 1.0]))
        ranked.append((preferred, replace(base, score=score, quat_wxyz=tuple(flipped.tolist()))))
    ranked.sort(key=lambda pair: (pair[0], pair[1].score), reverse=True)
    return [candidate for _, candidate in ranked[:24]]


@dataclass
class PendingGrasp:
    plan: MultiStagePlan
    scene: SceneCollisionChecker
    plan_id: str = field(default_factory=lambda: uuid4().hex)


def plan_best_grasp(
    planner: OpenArmMotionPlanner,
    state: RobotStateSnapshot,
    candidates: list[GraspCandidate],
    sides: tuple[Side, ...],
) -> MultiStagePlan:
    plans = (
        plan_grasp_candidates(
            planner,
            side,
            state.q_left,
            state.q_right,
            candidates,
            gripper_left=state.gripper_left,
            gripper_right=state.gripper_right,
            speed_scale=0.80,
        )
        for side in sides
    )
    return max(plans, key=lambda p: (p.success, p.selected_score))
