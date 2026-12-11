"""Thin OpenArm adapter over ``embodied_ops.inference.GraspGenHttpClient``."""

from __future__ import annotations

from typing import Any

import numpy as np
from embodied_ops.inference import GraspGenHttpClient, GraspGenHttpError

from .agent_rgbd import AgentRgbdFrame

__all__ = ["GraspGenClient", "GraspGenHttpError"]


class GraspGenClient:
    """Talks to ``serve_graspgenx.py`` on localhost:8816 (SSH-tunneled to RTX 4090)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8816", timeout_s: float = 30.0) -> None:
        self._http = GraspGenHttpClient(base_url=base_url, timeout_s=timeout_s)
        self.base_url = self._http.base_url
        self.timeout_s = self._http.timeout_s

    def health(self) -> dict[str, Any]:
        return self._http.health()

    def infer_from_rgbd(
        self,
        frame: AgentRgbdFrame,
        *,
        bbox_xyxy: list[int] | None = None,
        num_grasps: int = 128,
        topk: int = 24,
        collision_filter: bool = True,
        camera_role: str = "agent",
    ) -> dict[str, Any]:
        h, w = frame.depth_mm.shape
        return self._http.infer_from_depth_b64(
            depth_mm_b64=frame.depth_b64(),
            height=int(h),
            width=int(w),
            fx=float(frame.fx),
            fy=float(frame.fy),
            cx=float(frame.cx),
            cy=float(frame.cy),
            bbox_xyxy=bbox_xyxy,
            num_grasps=num_grasps,
            topk=topk,
            collision_filter=collision_filter,
            camera_role=camera_role,
        )

    def infer_from_pointcloud(
        self,
        object_pc: np.ndarray,
        scene_pc: np.ndarray | None = None,
        *,
        num_grasps: int = 128,
        topk: int = 24,
        collision_filter: bool = True,
        camera_role: str = "agent",
    ) -> dict[str, Any]:
        pts = np.asarray(object_pc, dtype=np.float32).tolist()
        scene_pts = (
            np.asarray(scene_pc, dtype=np.float32).tolist()
            if scene_pc is not None and len(scene_pc) > 0
            else None
        )
        return self._http.infer_from_pointcloud(
            pts,
            scene_pts,
            num_grasps=num_grasps,
            topk=topk,
            collision_filter=collision_filter,
            camera_role=camera_role,
        )
