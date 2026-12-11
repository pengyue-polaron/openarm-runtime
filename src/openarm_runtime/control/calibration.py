"""Hand-eye extrinsics (`T_base_cam`, `T_hand_cam`) and camera->base transforms.

Standardizes the geometric contract needed by GraspGen, point-cloud obstacle
builders, and VLM Agents:
  - Camera optical frame follows standard OpenCV convention (+X right, +Y down, +Z forward).
  - Static cameras (`agent`, external rig cams) store `parent_frame = "base"` (`T_base_cam`).
  - Wrist cameras (`wrist_left`, `wrist_right`) store `parent_frame = "xarm_{side}_hand"`
    (`T_hand_cam`) and are composed dynamically with forward kinematics.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .openarm_model import (
    OpenArmKinematics,
    PoseSE3,
    matrix_to_quat_wxyz,
    quat_wxyz_to_matrix,
)

DEFAULT_HAND_EYE_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "calibration" / "hand_eye.json"
)


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": round(float(self.fx), 4),
            "fy": round(float(self.fy), 4),
            "cx": round(float(self.cx), 4),
            "cy": round(float(self.cy), 4),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CameraIntrinsics:
        return cls(
            width=int(raw["width"]),
            height=int(raw["height"]),
            fx=float(raw["fx"]),
            fy=float(raw["fy"]),
            cx=float(raw["cx"]),
            cy=float(raw["cy"]),
        )


@dataclass(frozen=True)
class CameraExtrinsics:
    """Rigid transform from camera optical frame into parent_frame (`T_parent_cam`)."""

    role: str
    parent_frame: str  # "base" | "xarm_left_hand" | "xarm_right_hand"
    position: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    calibrated: bool = False
    intrinsics: CameraIntrinsics | None = None
    note: str = ""

    def as_matrix(self) -> np.ndarray:
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = quat_wxyz_to_matrix(self.quat_wxyz)
        out[:3, 3] = np.asarray(self.position, dtype=np.float64)
        return out

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": self.role,
            "parent_frame": self.parent_frame,
            "position": [round(float(v), 6) for v in self.position],
            "quat_wxyz": [round(float(v), 6) for v in self.quat_wxyz],
            "calibrated": self.calibrated,
            "note": self.note,
        }
        if self.intrinsics is not None:
            payload["intrinsics"] = self.intrinsics.to_dict()
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CameraExtrinsics:
        pos = tuple(float(v) for v in raw["position"])
        quat = tuple(float(v) for v in raw["quat_wxyz"])
        intr = (
            CameraIntrinsics.from_dict(raw["intrinsics"])
            if isinstance(raw.get("intrinsics"), dict)
            else None
        )
        return cls(
            role=str(raw["role"]),
            parent_frame=str(raw["parent_frame"]),
            position=(pos[0], pos[1], pos[2]),
            quat_wxyz=(quat[0], quat[1], quat[2], quat[3]),
            calibrated=bool(raw.get("calibrated", False)),
            intrinsics=intr,
            note=str(raw.get("note", "")),
        )


def default_station_calibration() -> HandEyeCalibration:
    """Nominal CAD extrinsics from `real_desk_rig_spec.json` (until live ChArUco calibration)."""
    # Agent D455 nominal pose at far desk edge looking back across bimanual workspace
    r_agent = np.array(
        [
            [0.0, 0.38075, -0.92468],
            [1.0, 0.0, 0.0],
            [0.0, -0.92468, -0.38075],
        ],
        dtype=np.float64,
    )
    q_agent = tuple(float(v) for v in matrix_to_quat_wxyz(r_agent))
    # Wrist D405 nominal mount on hand link looking forward along TCP +Z
    r_wrist = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    q_wrist = tuple(float(v) for v in matrix_to_quat_wxyz(r_wrist))
    return HandEyeCalibration(
        cameras={
            "agent": CameraExtrinsics(
                role="agent",
                parent_frame="base",
                position=(0.942, 0.0, 0.616),
                quat_wxyz=(q_agent[0], q_agent[1], q_agent[2], q_agent[3]),
                calibrated=False,
                intrinsics=CameraIntrinsics(640, 480, 385.0, 385.0, 320.0, 240.0),
                note="Nominal desk-far-edge D455 pose; refine with ChArUco hand-eye calibration.",
            ),
            "wrist_left": CameraExtrinsics(
                role="wrist_left",
                parent_frame="xarm_left_hand",
                position=(0.045, 0.0, 0.035),
                quat_wxyz=(q_wrist[0], q_wrist[1], q_wrist[2], q_wrist[3]),
                calibrated=False,
                intrinsics=CameraIntrinsics(640, 480, 425.0, 425.0, 320.0, 240.0),
                note="Nominal left wrist D405 mount.",
            ),
            "wrist_right": CameraExtrinsics(
                role="wrist_right",
                parent_frame="xarm_right_hand",
                position=(0.045, 0.0, 0.035),
                quat_wxyz=(q_wrist[0], q_wrist[1], q_wrist[2], q_wrist[3]),
                calibrated=False,
                intrinsics=CameraIntrinsics(640, 480, 425.0, 425.0, 320.0, 240.0),
                note="Nominal right wrist D405 mount.",
            ),
        }
    )


@dataclass
class HandEyeCalibration:
    """Registry of calibrated camera extrinsics and frame transforms."""

    cameras: dict[str, CameraExtrinsics] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> HandEyeCalibration:
        resolved = DEFAULT_HAND_EYE_PATH if path is None else Path(path)
        if not resolved.is_file():
            return default_station_calibration()
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        cams = {
            role: CameraExtrinsics.from_dict(entry)
            for role, entry in raw.get("cameras", {}).items()
        }
        return cls(cameras=cams)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "vlai-openarm-hand-eye-v1",
            "frame_convention": "opencv_optical_to_openarm_base",
            "cameras": {role: cam.to_dict() for role, cam in self.cameras.items()},
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def to_dict(self) -> dict[str, Any]:
        return {role: cam.to_dict() for role, cam in self.cameras.items()}

    def t_base_camera(
        self,
        role: str,
        *,
        kinematics: OpenArmKinematics | None = None,
        q_left: Sequence[float] | None = None,
        q_right: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Return 4x4 transform `T_base_cam` for static or wrist-mounted camera."""
        if role not in self.cameras:
            raise KeyError(f"Unknown camera role in hand-eye calibration: {role!r}")
        cam = self.cameras[role]
        t_parent_cam = cam.as_matrix()
        if cam.parent_frame == "base":
            return t_parent_cam
        kin = kinematics or OpenArmKinematics()
        if cam.parent_frame == "xarm_left_hand":
            if q_left is None:
                raise ValueError("q_left is required to resolve wrist_left camera pose")
            t_base_hand = kin.forward_kinematics_all("left", q_left)["xarm_left_hand"].as_matrix()
            return t_base_hand @ t_parent_cam
        if cam.parent_frame == "xarm_right_hand":
            if q_right is None:
                raise ValueError("q_right is required to resolve wrist_right camera pose")
            t_base_hand = kin.forward_kinematics_all("right", q_right)[
                "xarm_right_hand"
            ].as_matrix()
            return t_base_hand @ t_parent_cam
        raise ValueError(f"Unsupported parent_frame {cam.parent_frame!r}")

    def camera_points_to_base(
        self,
        role: str,
        points_cam: np.ndarray,
        *,
        kinematics: OpenArmKinematics | None = None,
        q_left: Sequence[float] | None = None,
        q_right: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Transform (N, 3) points from camera optical frame into OpenArm base frame."""
        pts = np.asarray(points_cam, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 3)
        t_bc = self.t_base_camera(role, kinematics=kinematics, q_left=q_left, q_right=q_right)
        out = pts @ t_bc[:3, :3].T + t_bc[:3, 3][None, :]
        return out[0] if single else out

    def camera_pose_to_base(
        self,
        role: str,
        pose_cam: PoseSE3,
        *,
        kinematics: OpenArmKinematics | None = None,
        q_left: Sequence[float] | None = None,
        q_right: Sequence[float] | None = None,
    ) -> PoseSE3:
        """Transform a 6-DoF pose (e.g., GraspGen proposal) from camera frame to base frame."""
        t_bc = self.t_base_camera(role, kinematics=kinematics, q_left=q_left, q_right=q_right)
        return PoseSE3.from_matrix(t_bc @ pose_cam.as_matrix())

    def pixel_depth_to_base(
        self,
        role: str,
        u_px: float,
        v_px: float,
        depth_m: float,
        *,
        kinematics: OpenArmKinematics | None = None,
        q_left: Sequence[float] | None = None,
        q_right: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Deproject one aligned RGB-D pixel `(u, v, depth_m)` into OpenArm base XYZ."""
        cam = self.cameras[role]
        if cam.intrinsics is None:
            raise ValueError(f"Camera {role!r} has no intrinsics configured")
        intr = cam.intrinsics
        x_c = (float(u_px) - intr.cx) * float(depth_m) / intr.fx
        y_c = (float(v_px) - intr.cy) * float(depth_m) / intr.fy
        z_c = float(depth_m)
        return self.camera_points_to_base(
            role,
            np.array([x_c, y_c, z_c], dtype=np.float64),
            kinematics=kinematics,
            q_left=q_left,
            q_right=q_right,
        )


def solve_eye_to_hand(
    t_base_ee_list: Sequence[np.ndarray],
    t_cam_target_list: Sequence[np.ndarray],
) -> PoseSE3:
    """Solve static `T_base_cam` from paired `(T_base_ee, T_cam_target)` samples via OpenCV."""
    if len(t_base_ee_list) != len(t_cam_target_list) or len(t_base_ee_list) < 4:
        raise ValueError("Need at least 4 paired (T_base_ee, T_cam_target) calibration samples")
    import cv2  # optional runtime dependency (installed on jetson-nx via [camera])

    # Eye-to-hand formulation: pass T_ee_base = inv(T_base_ee) and T_cam_target
    r_g2b = []
    t_g2b = []
    r_t2c = []
    t_t2c = []
    for t_be, t_ct in zip(t_base_ee_list, t_cam_target_list, strict=True):
        t_eb = np.linalg.inv(np.asarray(t_be, dtype=np.float64))
        t_ct_arr = np.asarray(t_ct, dtype=np.float64)
        r_g2b.append(t_eb[:3, :3])
        t_g2b.append(t_eb[:3, 3:4])
        r_t2c.append(t_ct_arr[:3, :3])
        t_t2c.append(t_ct_arr[:3, 3:4])

    r_cam_to_base, t_cam_to_base = cv2.calibrateHandEye(
        r_g2b,
        t_g2b,
        r_t2c,
        t_t2c,
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    t_bc = np.eye(4, dtype=np.float64)
    t_bc[:3, :3] = r_cam_to_base
    t_bc[:3, 3] = t_cam_to_base.reshape(3)
    return PoseSE3.from_matrix(t_bc)
