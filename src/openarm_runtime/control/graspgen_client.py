"""Zero-dependency HTTP client for the remote RTX 4090 GraspGen-X service."""
from __future__ import annotations

import json
import urllib.request
from typing import Any

import numpy as np

from .agent_rgbd import AgentRgbdFrame


class GraspGenClient:
    """Talks to `serve_graspgenx.py` on localhost:8816 (SSH-tunneled to RTX 4090)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8816", timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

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
        return self._post(
            "/infer",
            {
                "depth_mm_b64": frame.depth_b64(),
                "height": int(h),
                "width": int(w),
                "fx": float(frame.fx),
                "fy": float(frame.fy),
                "cx": float(frame.cx),
                "cy": float(frame.cy),
                "bbox_xyxy": bbox_xyxy,
                "frame": camera_role,
                "num_grasps": int(num_grasps),
                "topk": int(topk),
                "collision_filter": bool(collision_filter),
            },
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
        pts = np.asarray(object_pc, dtype=np.float32)
        payload: dict[str, Any] = {
            "object_pc": pts.tolist(),
            "frame": camera_role,
            "num_grasps": int(num_grasps),
            "topk": int(topk),
            "collision_filter": bool(collision_filter),
        }
        if scene_pc is not None and len(scene_pc) > 0:
            payload["scene_pc"] = np.asarray(scene_pc, dtype=np.float32).tolist()
        return self._post("/infer", payload)
