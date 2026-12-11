#!/usr/bin/env python3
"""FastAPI HTTP inference server wrapping NVIDIA GraspGen-X (cross-embodiment foundation model).

Default gripper: `franka_panda` (80 mm parallel jaw, matching OpenArm V10 88 mm stroke).
Converts GraspGen-X output poses into OpenArm V10 TCP GraspCandidate JSON dicts ready for
Jetson Skill Server mink IK + collision filtering.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import time
from typing import Any

import numpy as np
import torch
import trimesh
import uvicorn
from fastapi import FastAPI, HTTPException
from graspgenx import get_checkpoints_version_dir, get_gripper_descriptions_assets
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.samplers import run_planner_on_object
from graspgenx.utils.checkpoint_io import load_model_cfg
from graspgenx.utils.collision_filter import filter_colliding_grasps
from pydantic import BaseModel, Field


def _mat_to_quat_wxyz(R: np.ndarray) -> list[float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return [round(float(v), 6) for v in q]


def _grasp_root_to_openarm_tcp(t_cam_grasp: np.ndarray, fingertip_xyz: list[float]) -> np.ndarray:
    """Convert GraspGen-X Franka frame (+Z approach, +-X finger opening, root at flange)
    to OpenArm V10 TCP frame (+Z approach, +-Y finger opening, origin at fingertip midpoint)."""
    t_offset = np.array(
        [
            [0.0, -1.0, 0.0, float(fingertip_xyz[0])],
            [1.0, 0.0, 0.0, float(fingertip_xyz[1])],
            [0.0, 0.0, 1.0, float(fingertip_xyz[2])],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return np.asarray(t_cam_grasp, dtype=np.float64) @ t_offset


class InferRequest(BaseModel):
    object_pc: list[list[float]] | None = None
    scene_pc: list[list[float]] | None = None
    depth_mm_b64: str | None = None
    height: int = 480
    width: int = 640
    fx: float = 385.0
    fy: float = 385.0
    cx: float = 320.0
    cy: float = 240.0
    bbox_xyxy: list[int] | None = None
    frame: str = "agent"
    num_grasps: int = Field(default=128, ge=8, le=512)
    topk: int = Field(default=24, ge=1, le=200)
    grasp_threshold: float = -1.0
    collision_filter: bool = True
    seed: int = 42


def _segment_tabletop_object_from_depth(
    depth_mm: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    bbox_xyxy: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deproject D455 uint16 depth (mm) into (object_pc, scene_pc) in camera optical frame."""
    h, w = depth_mm.shape
    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    z = depth_mm.astype(np.float32) * 0.001
    valid = (z > 0.22) & (z < 1.80)
    x = (uu - cx) * z / fx
    y = (vv - cy) * z / fy
    pts_all = np.stack([x[valid], y[valid], z[valid]], axis=-1)

    if bbox_xyxy is not None and len(bbox_xyxy) == 4:
        x0, y0, x1, y1 = [int(c) for c in bbox_xyxy]
        in_box = valid.copy()
        in_box[: max(0, y0), :] = False
        in_box[min(h, y1) :, :] = False
        in_box[:, : max(0, x0)] = False
        in_box[:, min(w, x1) :] = False
        obj_pts = np.stack([x[in_box], y[in_box], z[in_box]], axis=-1)
        scene_pts = np.stack([x[valid & (~in_box)], y[valid & (~in_box)], z[valid & (~in_box)]], axis=-1)
        return obj_pts, scene_pts

    if len(pts_all) < 300:
        return pts_all, np.empty((0, 3), dtype=np.float32)

    rng = np.random.default_rng(42)
    sub = pts_all[rng.choice(len(pts_all), min(len(pts_all), 6000), replace=False)]
    best_inliers = 0
    best_plane = None
    for _ in range(80):
        tri = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n /= norm
        d = -float(np.dot(n, tri[0]))
        if d < 0:
            n, d = -n, -d
        cnt = int(np.sum(np.abs(sub @ n + d) < 0.015))
        if cnt > best_inliers:
            best_inliers = cnt
            best_plane = (n, d)

    if best_plane is None:
        return pts_all, np.empty((0, 3), dtype=np.float32)

    n, d = best_plane
    dist_all = pts_all @ n + d
    obj_mask = (dist_all > 0.015) & (dist_all < 0.35) & (pts_all[:, 2] < 1.35)
    obj_pts = pts_all[obj_mask]
    scene_pts = pts_all[~obj_mask]
    if len(obj_pts) < 120:
        cx_mask = (np.abs(pts_all[:, 0]) < 0.25) & (np.abs(pts_all[:, 1]) < 0.25) & (pts_all[:, 2] < 1.2)
        obj_pts = pts_all[cx_mask] if np.sum(cx_mask) >= 120 else pts_all
    return obj_pts, scene_pts


def create_app(gripper_name: str, planner_name: str) -> FastAPI:
    assets = str(get_gripper_descriptions_assets()).rstrip("/")
    if os.path.basename(assets) == "x_grippers":
        assets = os.path.dirname(assets)
    ckpt = str(get_checkpoints_version_dir())
    gen_dir = os.path.join(ckpt, "gen")
    dis_dir = os.path.join(ckpt, "dis")
    model_cfg = load_model_cfg(gen_dir, dis_dir)
    sampler = GraspGenXSampler(model_cfg, gripper_name, assets_dir=assets)

    gripper_dir = os.path.join(assets, "x_grippers", gripper_name)
    with open(os.path.join(gripper_dir, "config.json"), encoding="utf-8") as f:
        desc = json.load(f)
    fingertip_xyz = [float(v) for v in desc.get("fingertip", [0.0, 0.0, 0.1034])]
    surf_pts = None
    for mesh_name in ("coll_mesh.obj", "mesh.obj", "gripper.obj"):
        mp = os.path.join(gripper_dir, mesh_name)
        if os.path.exists(mp):
            m = trimesh.load(mp, force="mesh")
            if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0:
                surf_pts, _ = trimesh.sample.sample_surface(m, 1024)
                surf_pts = np.asarray(surf_pts, dtype=np.float32)
                break
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    app = FastAPI(title="VLAI GraspGen-X Service", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "model": "GraspGen-X",
            "gripper": gripper_name,
            "planner": planner_name,
            "fingertip_xyz_m": fingertip_xyz,
            "gpu": gpu_name,
        }

    @app.post("/infer")
    def infer(req: InferRequest) -> dict[str, Any]:
        t0 = time.monotonic()
        if req.object_pc is not None:
            obj_pc = np.asarray(req.object_pc, dtype=np.float32)
            scene_pc = (
                np.asarray(req.scene_pc, dtype=np.float32)
                if req.scene_pc is not None and len(req.scene_pc) > 0
                else np.empty((0, 3), dtype=np.float32)
            )
        elif req.depth_mm_b64 is not None:
            raw = base64.b64decode(req.depth_mm_b64)
            depth_mm = np.frombuffer(raw, dtype=np.uint16).reshape(req.height, req.width)
            obj_pc, scene_pc = _segment_tabletop_object_from_depth(
                depth_mm, req.fx, req.fy, req.cx, req.cy, req.bbox_xyxy
            )
        else:
            raise HTTPException(status_code=400, detail="Provide either object_pc or depth_mm_b64")

        if obj_pc.ndim != 2 or obj_pc.shape[1] != 3 or len(obj_pc) < 32:
            raise HTTPException(
                status_code=422, detail=f"Object point cloud too small: shape={obj_pc.shape}"
            )

        # Keep clean compact cluster around object median (removes stray depth spikes)
        med = np.median(obj_pc, axis=0)
        inliers = np.linalg.norm(obj_pc - med, axis=1) < 0.35
        if np.sum(inliers) >= 48:
            obj_pc = obj_pc[inliers]
        rng = np.random.default_rng(req.seed)
        if len(obj_pc) > 4096:
            obj_pc = obj_pc[rng.choice(len(obj_pc), 4096, replace=False)]

        np.random.seed(req.seed)
        torch.manual_seed(req.seed)
        grasps, conf, _, _ = run_planner_on_object(
            obj_pc.astype(np.float32),
            sampler,
            planner=planner_name,
            grasp_threshold=req.grasp_threshold,
            num_grasps=req.num_grasps,
            topk_num_grasps=-1,
        )
        grasps_np = np.asarray(grasps, dtype=np.float64)
        conf_np = np.asarray(conf, dtype=np.float64)
        num_raw = len(grasps_np)
        if num_raw == 0:
            return {
                "ok": True,
                "model": "GraspGen-X",
                "gripper": gripper_name,
                "candidates": [],
                "num_raw": 0,
                "num_collision_free": 0,
                "object_points": len(obj_pc),
                "infer_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        if req.collision_filter and surf_pts is not None and len(scene_pc) >= 64:
            if len(scene_pc) > 8192:
                scene_pc = scene_pc[rng.choice(len(scene_pc), 8192, replace=False)]
            free_mask = filter_colliding_grasps(
                scene_pc=scene_pc.astype(np.float32),
                grasp_poses=grasps_np.astype(np.float32),
                gripper_surface_points=surf_pts,
                collision_threshold=0.012,
                batch_size=32,
            )
            if np.any(free_mask):
                grasps_np = grasps_np[free_mask]
                conf_np = conf_np[free_mask]

        order = np.argsort(-conf_np)[: req.topk]
        candidates: list[dict[str, Any]] = []
        for rank, idx in enumerate(order):
            t_tcp = _grasp_root_to_openarm_tcp(grasps_np[idx], fingertip_xyz)
            candidates.append(
                {
                    "candidate_id": f"graspgenx_{rank}",
                    "frame": req.frame,
                    "position": [round(float(v), 5) for v in t_tcp[:3, 3]],
                    "quat_wxyz": _mat_to_quat_wxyz(t_tcp[:3, :3]),
                    "width_m": 0.08,
                    "score": round(float(conf_np[idx]), 4),
                }
            )

        return {
            "ok": True,
            "model": "GraspGen-X",
            "gripper": gripper_name,
            "object_points": len(obj_pc),
            "object_centroid_cam": [round(float(v), 4) for v in np.mean(obj_pc, axis=0)],
            "num_raw": int(num_raw),
            "num_collision_free": len(grasps_np),
            "candidates": candidates,
            "infer_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="VLAI GraspGen-X HTTP Inference Server")
    parser.add_argument("--gripper", default="franka_panda")
    parser.add_argument("--planner", default="graspgenx")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8816)
    args = parser.parse_args()
    app = create_app(args.gripper, args.planner)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
