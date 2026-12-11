"""Agent-view-only RealSense D455 RGB-D capture over pure Linux V4L2.

Strictly resolves and opens ONLY the configured `agent` camera serial (default
251643060089) without touching `wrist_left` or `wrist_right`. Uses zero-dependency
stdlib V4L2 Z16 ioctl/mmap for 16-bit millimeter depth plus OpenCV V4L2 YUYV RGB.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import mmap
import os
import select
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VIDIOC_ENUM_FMT = 0xC0405602
VIDIOC_S_FMT = 0xC0D05605
VIDIOC_REQBUFS = 0xC0145608
VIDIOC_QUERYBUF = 0xC0585609
VIDIOC_QBUF = 0xC058560F
VIDIOC_DQBUF = 0xC0585611
VIDIOC_STREAMON = 0x40045612
VIDIOC_STREAMOFF = 0x40045613

# RealSense D455 640x480 nominal factory intrinsics (refined when hand-eye calibration has intrinsics)
DEFAULT_D455_INTRINSICS = {"fx": 385.0, "fy": 385.0, "cx": 320.0, "cy": 240.0}
# Empirically calibrated D455 V4L2 Z16 depth <-> YUYV RGB pixel offset:
# warp RGB by (+du, +dv) to align RGB onto depth pixels; shift depth-projected (u, v) by (-du, -dv) for RGB overlay.
DEFAULT_RGB_TO_DEPTH_SHIFT_UV: tuple[int, int] = (40, -8)


@dataclass
class AgentRgbdFrame:
    depth_mm: np.ndarray  # (H, W) uint16
    rgb: np.ndarray | None  # (H, W, 3) uint8 RGB
    fx: float
    fy: float
    cx: float
    cy: float
    serial: str
    depth_device: str
    color_device: str | None

    def depth_b64(self) -> str:
        return base64.b64encode(
            np.ascontiguousarray(self.depth_mm, dtype=np.uint16).tobytes()
        ).decode("ascii")

    def aligned_rgb(
        self, shift_uv: tuple[int, int] = DEFAULT_RGB_TO_DEPTH_SHIFT_UV
    ) -> np.ndarray | None:
        """Return RGB warped into the Z16 depth pixel grid."""
        if self.rgb is None:
            return None
        return align_rgb_to_depth(self.rgb, shift_uv=shift_uv)


def align_rgb_to_depth(
    rgb: np.ndarray,
    shift_uv: tuple[int, int] = DEFAULT_RGB_TO_DEPTH_SHIFT_UV,
) -> np.ndarray:
    """Warp V4L2 RGB frame onto the D455 Z16 depth pixel coordinate grid."""
    import cv2

    du, dv = shift_uv
    h, w = rgb.shape[:2]
    mat = np.float32([[1.0, 0.0, float(du)], [0.0, 1.0, float(dv)]])
    return cv2.warpAffine(rgb, mat, (w, h))


def rgb_bbox_to_depth_bbox(
    bbox_xyxy: list[int] | tuple[int, int, int, int],
    width: int,
    height: int,
    shift_uv: tuple[int, int] = DEFAULT_RGB_TO_DEPTH_SHIFT_UV,
) -> list[int]:
    """Convert an RGB-pixel [x1, y1, x2, y2] bbox into the D455 depth pixel grid."""
    if len(bbox_xyxy) != 4:
        raise ValueError(f"bbox_xyxy must have 4 elements, got {len(bbox_xyxy)}")
    du, dv = shift_uv
    x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid empty/inverted bbox_xyxy: {bbox_xyxy}")
    dx1 = max(0, x1 + du)
    dy1 = max(0, y1 + dv)
    dx2 = min(width, x2 + du)
    dy2 = min(height, y2 + dv)
    if dx2 <= dx1 or dy2 <= dy1:
        raise ValueError(
            f"bbox_xyxy {bbox_xyxy} falls outside {width}x{height} depth FOV after shift {shift_uv}"
        )
    return [dx1, dy1, dx2, dy2]


def _enum_fourccs(dev_path: str) -> list[str]:
    out: list[str] = []
    try:
        fd = os.open(dev_path, os.O_RDWR)
    except OSError:
        return out
    try:
        for idx in range(12):
            buf = bytearray(64)
            struct.pack_into("II", buf, 0, idx, 1)
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FMT, buf)
                out.append(buf[44:48].decode("ascii", errors="ignore"))
            except OSError:
                break
    finally:
        os.close(fd)
    return out


def resolve_agent_v4l2_devices(serial: str = "251643060089") -> tuple[str, str | None]:
    """Find (z16_depth_dev, yuyv_color_dev) strictly matching `serial` (never touches wrist cams)."""
    depth_dev: str | None = None
    color_dev: str | None = None
    for p in sorted(
        Path("/dev").glob("video*"),
        key=lambda x: int(x.name.replace("video", "")) if x.name[5:].isdigit() else 999,
    ):
        dev = str(p)
        try:
            res = subprocess.run(
                ["udevadm", "info", "--query=property", f"--name={dev}"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except OSError:
            continue
        if f"ID_SERIAL_SHORT={serial}" not in res.stdout:
            continue
        fmts = _enum_fourccs(dev)
        if depth_dev is None and any(f.startswith("Z16") for f in fmts):
            depth_dev = dev
        if color_dev is None and any(f.startswith("YUYV") for f in fmts):
            color_dev = dev
    if depth_dev is None:
        raise RuntimeError(
            f"Agent D455 (serial={serial}) Z16 depth device not found under /dev/video*"
        )
    return depth_dev, color_dev


def capture_v4l2_z16(
    dev_path: str, width: int = 640, height: int = 480, warmup: int = 6
) -> np.ndarray:
    """Capture one 16-bit millimeter depth frame over pure V4L2 mmap."""
    fd = os.open(dev_path, os.O_RDWR)
    bufs: list[tuple[bytearray, mmap.mmap]] = []
    streaming = False
    try:
        fmt = bytearray(208)
        struct.pack_into("I", fmt, 0, 1)
        struct.pack_into("IIII", fmt, 8, width, height, int.from_bytes(b"Z16 ", "little"), 1)
        fcntl.ioctl(fd, VIDIOC_S_FMT, fmt)
        w, h = struct.unpack_from("II", fmt, 8)

        req = bytearray(20)
        struct.pack_into("III", req, 0, 4, 1, 1)
        fcntl.ioctl(fd, VIDIOC_REQBUFS, req)
        cnt = struct.unpack_from("I", req, 0)[0]
        if cnt < 1:
            raise RuntimeError(f"V4L2 REQBUFS returned 0 buffers for {dev_path}")

        for i in range(cnt):
            b = bytearray(88)
            struct.pack_into("II", b, 0, i, 1)
            fcntl.ioctl(fd, VIDIOC_QUERYBUF, b)
            length = struct.unpack_from("I", b, 72)[0]
            off = struct.unpack_from("I", b, 64)[0]
            mm = mmap.mmap(
                fd, length, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off
            )
            bufs.append((b, mm))
            fcntl.ioctl(fd, VIDIOC_QBUF, b)

        fcntl.ioctl(fd, VIDIOC_STREAMON, struct.pack("I", 1))
        streaming = True
        frame: np.ndarray | None = None
        for _ in range(max(1, warmup)):
            r, _, _ = select.select([fd], [], [], 2.5)
            if not r:
                raise TimeoutError(f"Timed out waiting for Z16 depth frame from {dev_path}")
            dq = bytearray(88)
            struct.pack_into("II", dq, 0, 0, 1)
            struct.pack_into("I", dq, 60, 1)
            fcntl.ioctl(fd, VIDIOC_DQBUF, dq)
            idx = struct.unpack_from("I", dq, 0)[0]
            mm = bufs[idx][1]
            frame = np.frombuffer(mm[: w * h * 2], dtype=np.uint16).reshape(h, w).copy()
            fcntl.ioctl(fd, VIDIOC_QBUF, dq)
        if frame is None:
            raise RuntimeError(f"No depth frame captured from {dev_path}")
        return frame
    finally:
        if streaming:
            with contextlib.suppress(OSError):
                fcntl.ioctl(fd, VIDIOC_STREAMOFF, struct.pack("I", 1))
        for _, mm in bufs:
            mm.close()
        os.close(fd)


def capture_agent_rgbd(
    serial: str = "251643060089",
    *,
    width: int = 640,
    height: int = 480,
    with_rgb: bool = True,
    intrinsics: dict[str, float] | None = None,
) -> AgentRgbdFrame:
    """Capture one on-demand RGB-D snapshot strictly from `agent` D455."""
    depth_dev, color_dev = resolve_agent_v4l2_devices(serial)
    depth_mm = capture_v4l2_z16(depth_dev, width=width, height=height, warmup=8)

    rgb: np.ndarray | None = None
    if with_rgb and color_dev is not None:
        import cv2

        cap = cv2.VideoCapture(color_dev, cv2.CAP_V4L2)
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            bgr = None
            for _ in range(6):
                ok, f = cap.read()
                if ok and f is not None:
                    bgr = f
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    intr = dict(DEFAULT_D455_INTRINSICS)
    if intrinsics:
        intr.update({k: float(v) for k, v in intrinsics.items() if k in intr})
    return AgentRgbdFrame(
        depth_mm=depth_mm,
        rgb=rgb,
        fx=intr["fx"],
        fy=intr["fy"],
        cx=intr["cx"],
        cy=intr["cy"],
        serial=serial,
        depth_device=depth_dev,
        color_device=color_dev,
    )
