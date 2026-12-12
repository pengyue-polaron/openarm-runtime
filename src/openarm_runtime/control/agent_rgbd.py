"""Paired agent RGB-D observations in the depth camera pixel grid."""

from __future__ import annotations

import base64
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..configuration import load_system_config
from ..v4l2_native import NativeV4L2Stream, discover_realsense_streams
from .calibration import CameraExtrinsics, CameraIntrinsics

# RealSense D455 640x480 nominal factory intrinsics (refined when hand-eye calibration has intrinsics)
DEFAULT_D455_INTRINSICS = {"fx": 385.0, "fy": 385.0, "cx": 320.0, "cy": 240.0}
# Empirically calibrated D455 V4L2 Z16 depth <-> YUYV RGB pixel offset:
# warp RGB by (+du, +dv) to align RGB onto depth pixels; shift depth-projected (u, v) by (-du, -dv) for RGB overlay.
DEFAULT_RGB_TO_DEPTH_SHIFT_UV: tuple[int, int] = (40, -8)


@dataclass
class AgentRgbdFrame:
    depth_mm: np.ndarray
    rgb: np.ndarray
    intrinsics: CameraIntrinsics
    t_base_camera: np.ndarray

    def depth_b64(self) -> str:
        return base64.b64encode(self.depth_mm.tobytes()).decode("ascii")


def dryrun_rgbd() -> AgentRgbdFrame:
    """Fixed overhead view of a block on the dryrun desk."""
    rgb = np.full((480, 640, 3), 190, dtype=np.uint8)
    depth = np.full((480, 640), 754, dtype=np.uint16)
    rgb[220:260, 300:340] = (210, 75, 20)
    depth[220:260, 300:340] = 650
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[:3, 3] = (0.4, -0.23, 1.0)
    return AgentRgbdFrame(
        depth, rgb, CameraIntrinsics(640, 480, **DEFAULT_D455_INTRINSICS), transform
    )


def capture_d455_pair(serial: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return synchronized RGB and depth on the depth pixel grid for calibration and grasping."""
    path = Path(__file__).resolve().parents[3] / "configs/system/openarm.toml"
    cameras = load_system_config(path).cameras
    agent = next(s for s in cameras.streams if s.role == "agent")
    serial = serial or agent.device_id
    if not serial:
        raise ValueError("Agent camera is disabled")
    devices = {s.kind: s for s in discover_realsense_streams(only_serial=serial)}
    if not {"depth", "rgb"} <= devices.keys():
        raise RuntimeError("Agent D455 requires both Z16 and YUYV devices")

    with ExitStack() as stack:
        streams = {}
        for kind, device in devices.items():
            stream = NativeV4L2Stream(
                role=f"agent_{kind}",
                device_resolver=lambda d=device: d.device,
                width=agent.width,
                height=agent.height,
                fps=agent.fps,
                pixel_format=device.pixel_format,
                exposure_mode=agent.exposure_mode if kind == "rgb" else "device",
                exposure_absolute=agent.exposure_absolute if kind == "rgb" else None,
                auto_start=False,
                max_reconnects=0,
            )
            stack.callback(stream.close)
            streams[kind] = stream
        for stream in streams.values():
            stream.start()
        streams["rgb"].wait_next(after_sequence=5, timeout_s=cameras.startup_timeout_s)
        depth = streams["depth"].wait_next(after_sequence=5, timeout_s=cameras.startup_timeout_s)
        rgb = streams["rgb"].closest(
            depth.monotonic_ns, max_skew_ns=int(cameras.max_pair_skew_s * 1e9)
        )
        if (
            rgb is None
            or time.monotonic_ns() - min(depth.monotonic_ns, rgb.monotonic_ns)
            > cameras.max_age_s * 1e9
        ):
            raise RuntimeError("No fresh, synchronized agent RGB-D pair")
        aligned = Image.new("RGB", (agent.width, agent.height))
        aligned.paste(Image.fromarray(rgb.image), DEFAULT_RGB_TO_DEPTH_SHIFT_UV)
        return np.asarray(aligned), depth.image


def capture_agent_rgbd(camera: CameraExtrinsics) -> AgentRgbdFrame:
    """Attach calibrated intrinsics and extrinsics to the aligned D455 pair."""
    if camera.parent_frame != "base" or not camera.calibrated:
        raise ValueError("Real grasping requires calibrated agent-to-base extrinsics")
    rgb, depth = capture_d455_pair()
    intr = camera.intrinsics
    if intr is None or depth.shape != (intr.height, intr.width):
        raise ValueError("Agent D455 requires matching camera intrinsics")
    return AgentRgbdFrame(depth, rgb, intr, camera.as_matrix())
