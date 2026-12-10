"""Exact OpenArm bimanual 7-DOF kinematics, analytical Jacobian, and damped-LS IK.

Kinematic chain matches `v10_follower.urdf` and `openarm_base.xml` to <1e-6 m,
using pure NumPy so it runs natively on Jetson NX without external C++ solvers.

Frame conventions:
  - World / base frame: `xarm_body_link0` (origin at bottom center of OpenArm
    base mounted on pedestal; +X forward toward desk, +Y left, +Z up).
  - Left & right 7-DOF joint coordinates `q` are in radians matching the real
    `openarm_unified_150hz` OAP1/VL1S convention (`ready_deg`, `park_deg`, etc.).
  - Gripper `open_frac` in [0.0, 1.0] maps linearly between calibrated closed/open
    J8 motor angles and [0.0, 0.088] m jaw width.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

Side = Literal["left", "right"]

DEFAULT_OPENARM_PARAMS_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "openarm" / "calibrated_openarm_params.json"
)

# Exact link transforms from v10_follower.urdf / openarm_base.xml
# Each tuple: (name, pos_xyz_m, rpy_rad, joint_axis_or_None)
_LEFT_CHAIN: tuple[
    tuple[
        str,
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float] | None,
    ],
    ...,
] = (
    ("xarm_left_link0", (0.0, 0.031, 0.698), (-math.pi / 2.0, 0.0, 0.0), None),
    ("xarm_left_link1", (0.0, 0.0, 0.0625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("xarm_left_link2", (-0.0301, 0.0, 0.060), (-math.pi / 2.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
    ("xarm_left_link3", (0.0301, 0.0, 0.06625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("xarm_left_link4", (0.0, 0.0315, 0.15375), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("xarm_left_link5", (0.0, -0.0315, 0.0955), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("xarm_left_link6", (0.0375, 0.0, 0.1205), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    ("xarm_left_link7", (-0.0375, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    ("xarm_left_hand", (0.0, 0.0, 0.1001), (0.0, 0.0, 0.0), None),
    ("xarm_left_hand_tcp", (0.0, 0.0, 0.080), (0.0, 0.0, 0.0), None),
)

_RIGHT_CHAIN: tuple[
    tuple[
        str,
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float] | None,
    ],
    ...,
] = (
    ("xarm_right_link0", (0.0, -0.031, 0.698), (math.pi / 2.0, 0.0, 0.0), None),
    ("xarm_right_link1", (0.0, 0.0, 0.0625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("xarm_right_link2", (-0.0301, 0.0, 0.060), (math.pi / 2.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
    ("xarm_right_link3", (0.0301, 0.0, 0.06625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("xarm_right_link4", (0.0, 0.0315, 0.15375), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("xarm_right_link5", (0.0, -0.0315, 0.0955), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("xarm_right_link6", (0.0375, 0.0, 0.1205), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    ("xarm_right_link7", (-0.0375, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("xarm_right_hand", (0.0, 0.0, 0.1001), (0.0, 0.0, 0.0), None),
    ("xarm_right_hand_tcp", (0.0, 0.0, 0.080), (0.0, 0.0, 0.0), None),
)

# Conservative hardware-safe joint limits (intersection of v10_follower.urdf & openarm_base.xml)
LEFT_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-2.094395, 1.396263),
    (-1.570796, 0.174533),
    (-1.570796, 1.570796),
    (0.0, 2.443461),
    (-1.570796, 1.570796),
    (-0.785398, 0.785398),
    (-1.570796, 1.570796),
)

RIGHT_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-1.396263, 2.094395),
    (-0.174533, 1.570796),
    (-1.570796, 1.570796),
    (0.0, 2.443461),
    (-1.570796, 1.570796),
    (-0.785398, 0.785398),
    (-1.570796, 1.570796),
)

# Default calibrated ready / park / desk-safe waypoints (radians)
DEFAULT_READY_RAD: dict[Side, np.ndarray] = {
    "left": np.deg2rad([0.0, -18.0, 0.0, 86.0, 0.0, 0.0, 0.0]),
    "right": np.deg2rad([0.0, 18.0, 0.0, 86.0, 0.0, 0.0, 0.0]),
}
DEFAULT_PARK_RAD: dict[Side, np.ndarray] = {
    "left": np.deg2rad([0.0, -4.0, 0.0, 5.0, 0.0, 0.0, 0.0]),
    "right": np.deg2rad([0.0, 4.0, 0.0, 5.0, 0.0, 0.0, 0.0]),
}
DEFAULT_ROLL_OUT_RAD: dict[Side, np.ndarray] = {
    "left": np.deg2rad([58.0, -12.0, 0.0, 65.0, 0.0, 0.0, 0.0]),
    "right": np.deg2rad([-58.0, 12.0, 0.0, 65.0, 0.0, 0.0, 0.0]),
}
DEFAULT_FOLD_HIGH_RAD: dict[Side, np.ndarray] = {
    "left": np.deg2rad([58.0, -12.0, 0.0, 130.0, 0.0, 0.0, 0.0]),
    "right": np.deg2rad([-58.0, 12.0, 0.0, 130.0, 0.0, 0.0, 0.0]),
}

MAX_GRIPPER_WIDTH_M = 0.088

# Calibrated J8 follower motor angles (rad)
DEFAULT_GRIPPER_MAP: dict[Side, tuple[float, float]] = {
    "left": (math.radians(2.0), math.radians(-67.0)),  # (closed_rad, open_rad)
    "right": (math.radians(6.8), math.radians(-64.5)),
}


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Intrinsic ZYX (roll-pitch-yaw, URDF convention) to 3x3 rotation matrix."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def quat_wxyz_to_matrix(quat: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    q = np.asarray(quat, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z] with w >= 0."""
    m = np.asarray(rot, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q) + 1e-15
    if q[0] < 0.0:
        q = -q
    return q


def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues formula for a unit axis and rotation angle in radians."""
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    ux, uy, uz = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
        ],
        dtype=np.float64,
    )


def rotation_error_world(target_rot: np.ndarray, current_rot: np.ndarray) -> np.ndarray:
    """Return 3D world-frame orientation error vector (axis * angle) from current to target."""
    r_err = target_rot @ current_rot.T
    trace = float(np.clip(np.trace(r_err), -1.0, 3.0))
    cos_theta = 0.5 * (trace - 1.0)
    if cos_theta > 1.0 - 1e-9:
        return 0.5 * np.array(
            [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
            dtype=np.float64,
        )
    theta = math.acos(max(-1.0, min(1.0, cos_theta)))
    if theta > math.pi - 1e-5:
        # Near 180 deg: extract axis from symmetric part (r_err + I) / 2 and preserve sign
        sym = 0.5 * (r_err + np.eye(3))
        col = int(np.argmax(np.diag(sym)))
        axis = sym[:, col]
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
        skew = np.array(
            [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
            dtype=np.float64,
        )
        if float(np.linalg.norm(skew)) > 1e-12 and float(np.dot(axis, skew)) < 0.0:
            axis = -axis
        return axis * theta
    sin_theta = math.sin(theta)
    return (theta / (2.0 * sin_theta)) * np.array(
        [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class PoseSE3:
    """Rigid pose in world/base coordinates."""

    position: np.ndarray  # shape (3,)
    rotation: np.ndarray  # shape (3, 3)

    @classmethod
    def from_pos_quat(
        cls,
        pos: Sequence[float],
        quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> PoseSE3:
        return cls(
            position=np.asarray(pos, dtype=np.float64).reshape(3),
            rotation=quat_wxyz_to_matrix(quat_wxyz),
        )

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> PoseSE3:
        m = np.asarray(mat, dtype=np.float64).reshape(4, 4)
        return cls(position=m[:3, 3].copy(), rotation=m[:3, :3].copy())

    @property
    def quat_wxyz(self) -> np.ndarray:
        return matrix_to_quat_wxyz(self.rotation)

    def as_matrix(self) -> np.ndarray:
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = self.rotation
        out[:3, 3] = self.position
        return out

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "position": [round(float(v), 6) for v in self.position],
            "quat_wxyz": [round(float(v), 6) for v in self.quat_wxyz],
        }


@dataclass(frozen=True)
class IKResult:
    """Result of one 7-DOF inverse kinematics solve."""

    success: bool
    q_rad: np.ndarray
    pos_error_m: float
    rot_error_rad: float
    iterations: int
    seed_index: int
    solver: str = "numpy_dls"
    message: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "success": self.success,
            "q_rad": [round(float(v), 6) for v in self.q_rad],
            "q_deg": [round(float(math.degrees(v)), 3) for v in self.q_rad],
            "pos_error_m": round(float(self.pos_error_m), 6),
            "rot_error_rad": round(float(self.rot_error_rad), 6),
            "iterations": self.iterations,
            "seed_index": self.seed_index,
            "solver": self.solver,
            "message": self.message,
        }


@dataclass(frozen=True)
class _LinkDef:
    name: str
    pos: np.ndarray
    rot: np.ndarray
    axis: np.ndarray | None


def _compile_chain(
    raw: Sequence[
        tuple[
            str,
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float] | None,
        ]
    ],
) -> tuple[_LinkDef, ...]:
    out = []
    for name, pos, rpy, axis in raw:
        ax = None if axis is None else np.asarray(axis, dtype=np.float64)
        if ax is not None:
            ax = ax / np.linalg.norm(ax)
        out.append(
            _LinkDef(
                name=name,
                pos=np.asarray(pos, dtype=np.float64),
                rot=rpy_to_matrix(rpy),
                axis=ax,
            )
        )
    return tuple(out)


class OpenArmKinematics:
    """Bimanual OpenArm kinematics with `mink` QP-IK primary solver & pure-NumPy DLS fallback."""

    def __init__(
        self,
        params_path: Path | None = None,
        *,
        mjcf_path: Path | None = None,
        prefer_mink: bool = True,
    ) -> None:
        self._chains: dict[Side, tuple[_LinkDef, ...]] = {
            "left": _compile_chain(_LEFT_CHAIN),
            "right": _compile_chain(_RIGHT_CHAIN),
        }
        self._limits: dict[Side, tuple[np.ndarray, np.ndarray]] = {
            "left": (
                np.array([lo for lo, _ in LEFT_JOINT_LIMITS], dtype=np.float64),
                np.array([hi for _, hi in LEFT_JOINT_LIMITS], dtype=np.float64),
            ),
            "right": (
                np.array([lo for lo, _ in RIGHT_JOINT_LIMITS], dtype=np.float64),
                np.array([hi for _, hi in RIGHT_JOINT_LIMITS], dtype=np.float64),
            ),
        }
        self.ready_rad: dict[Side, np.ndarray] = {
            "left": DEFAULT_READY_RAD["left"].copy(),
            "right": DEFAULT_READY_RAD["right"].copy(),
        }
        self.park_rad: dict[Side, np.ndarray] = {
            "left": DEFAULT_PARK_RAD["left"].copy(),
            "right": DEFAULT_PARK_RAD["right"].copy(),
        }
        self.roll_out_rad: dict[Side, np.ndarray] = {
            "left": DEFAULT_ROLL_OUT_RAD["left"].copy(),
            "right": DEFAULT_ROLL_OUT_RAD["right"].copy(),
        }
        self.fold_high_rad: dict[Side, np.ndarray] = {
            "left": DEFAULT_FOLD_HIGH_RAD["left"].copy(),
            "right": DEFAULT_FOLD_HIGH_RAD["right"].copy(),
        }
        self.gripper_map_rad: dict[Side, tuple[float, float]] = dict(DEFAULT_GRIPPER_MAP)
        self.ready_gripper_open_frac: float = 0.5
        self.park_gripper_open_frac: float = 0.25

        resolved = params_path if params_path is not None else DEFAULT_OPENARM_PARAMS_PATH
        if resolved is not None and resolved.is_file():
            self._load_calibrated_params(resolved)

        self._mink_ik: object | None = None
        if prefer_mink:
            try:
                from .mink_ik import MinkOpenArmIK

                self._mink_ik = MinkOpenArmIK(mjcf_path=mjcf_path)
            except Exception:
                self._mink_ik = None

    @property
    def ik_backend(self) -> str:
        """Active IK backend name (`mink_qp` or `numpy_dls`)."""
        return "mink_qp" if self._mink_ik is not None else "numpy_dls"

    def _load_calibrated_params(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        poses = data.get("poses", {})
        for key, target in (
            ("ready_deg", self.ready_rad),
            ("park_deg", self.park_rad),
            ("roll_out_deg", self.roll_out_rad),
            ("fold_high_deg", self.fold_high_rad),
        ):
            mapping = poses.get(key)
            if isinstance(mapping, dict):
                for side in ("left", "right"):
                    if side in mapping and len(mapping[side]) == 7:
                        target[side] = np.deg2rad(mapping[side])
        if "ready_gripper_open_frac" in poses:
            self.ready_gripper_open_frac = float(poses["ready_gripper_open_frac"])
        if "park_gripper_open_frac" in poses:
            self.park_gripper_open_frac = float(poses["park_gripper_open_frac"])
        arms = data.get("arms", {})
        for side in ("left", "right"):
            arm_cfg = arms.get(f"{side}_follower", {})
            gmap = arm_cfg.get("gripper_map", {})
            if gmap.get("enabled") and "closed_deg" in gmap and "open_deg" in gmap:
                self.gripper_map_rad[side] = (
                    math.radians(float(gmap["closed_deg"])),
                    math.radians(float(gmap["open_deg"])),
                )

    def joint_limits(self, side: Side) -> tuple[np.ndarray, np.ndarray]:
        return self._limits[side]

    def clamp_joints(self, side: Side, q_rad: Sequence[float]) -> np.ndarray:
        lo, hi = self._limits[side]
        return np.clip(np.asarray(q_rad, dtype=np.float64).reshape(7), lo, hi)

    def gripper_open_frac_to_j8_rad(self, side: Side, open_frac: float) -> float:
        frac = max(0.0, min(1.0, float(open_frac)))
        closed_rad, open_rad = self.gripper_map_rad[side]
        return closed_rad + frac * (open_rad - closed_rad)

    def j8_rad_to_gripper_open_frac(self, side: Side, j8_rad: float) -> float:
        closed_rad, open_rad = self.gripper_map_rad[side]
        span = open_rad - closed_rad
        if abs(span) < 1e-6:
            return 0.0
        return max(0.0, min(1.0, (float(j8_rad) - closed_rad) / span))

    def width_m_to_open_frac(self, width_m: float) -> float:
        return max(0.0, min(1.0, float(width_m) / MAX_GRIPPER_WIDTH_M))

    def open_frac_to_width_m(self, open_frac: float) -> float:
        return max(0.0, min(1.0, float(open_frac))) * MAX_GRIPPER_WIDTH_M

    def forward_kinematics_all(
        self,
        side: Side,
        q_rad: Sequence[float],
    ) -> dict[str, PoseSE3]:
        """Compute world poses of every link from link0 through hand_tcp."""
        q = np.asarray(q_rad, dtype=np.float64).reshape(7)
        chain = self._chains[side]
        pos = np.zeros(3, dtype=np.float64)
        rot = np.eye(3, dtype=np.float64)
        poses: dict[str, PoseSE3] = {}
        j_idx = 0
        for link in chain:
            pos = pos + rot @ link.pos
            rot = rot @ link.rot
            if link.axis is not None:
                rot = rot @ axis_angle_to_matrix(link.axis, float(q[j_idx]))
                j_idx += 1
            poses[link.name] = PoseSE3(position=pos.copy(), rotation=rot.copy())
        return poses

    def forward_kinematics(self, side: Side, q_rad: Sequence[float]) -> PoseSE3:
        """Compute world-frame pose of the arm TCP (`xarm_{side}_hand_tcp`)."""
        q = np.asarray(q_rad, dtype=np.float64).reshape(7)
        pos = np.zeros(3, dtype=np.float64)
        rot = np.eye(3, dtype=np.float64)
        j_idx = 0
        for link in self._chains[side]:
            pos = pos + rot @ link.pos
            rot = rot @ link.rot
            if link.axis is not None:
                rot = rot @ axis_angle_to_matrix(link.axis, float(q[j_idx]))
                j_idx += 1
        return PoseSE3(position=pos, rotation=rot)

    def fk_and_jacobian(
        self,
        side: Side,
        q_rad: Sequence[float],
    ) -> tuple[PoseSE3, np.ndarray]:
        """Compute TCP pose and exact 6x7 world-frame geometric Jacobian [Jv; Jw]."""
        q = np.asarray(q_rad, dtype=np.float64).reshape(7)
        pos = np.zeros(3, dtype=np.float64)
        rot = np.eye(3, dtype=np.float64)
        joint_origins = np.zeros((7, 3), dtype=np.float64)
        joint_axes = np.zeros((7, 3), dtype=np.float64)
        j_idx = 0
        for link in self._chains[side]:
            pos = pos + rot @ link.pos
            rot = rot @ link.rot
            if link.axis is not None:
                world_axis = rot @ link.axis
                joint_origins[j_idx] = pos
                joint_axes[j_idx] = world_axis
                rot = rot @ axis_angle_to_matrix(link.axis, float(q[j_idx]))
                j_idx += 1
        jac = np.zeros((6, 7), dtype=np.float64)
        for i in range(7):
            jac[:3, i] = np.cross(joint_axes[i], pos - joint_origins[i])
            jac[3:, i] = joint_axes[i]
        return PoseSE3(position=pos, rotation=rot), jac

    def solve_ik(
        self,
        side: Side,
        target: PoseSE3,
        *,
        q_init: Sequence[float] | None = None,
        q_other: Sequence[float] | None = None,
        q_nominal: Sequence[float] | None = None,
        position_only: bool = False,
        avoid_collisions: bool = True,
        pos_tol_m: float = 1.5e-3,
        rot_tol_rad: float = 1.5e-2,
        max_iters: int = 80,
        damping: float = 1e-2,
        nullspace_gain: float = 0.12,
        restarts: int = 4,
    ) -> IKResult:
        """Solve 7-DOF IK (uses `mink` QP-IK with collision/joint limits when available)."""
        if self._mink_ik is not None:
            from .mink_ik import MinkOpenArmIK

            assert isinstance(self._mink_ik, MinkOpenArmIK)
            return self._mink_ik.solve_ik(
                side,
                target,
                q_init=q_init,
                q_other=q_other,
                q_nominal=q_nominal,
                position_only=position_only,
                avoid_collisions=avoid_collisions,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
                max_iters=min(max_iters, 65),
                restarts=restarts,
            )
        return self.solve_ik_dls(
            side,
            target,
            q_init=q_init,
            q_nominal=q_nominal,
            position_only=position_only,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            max_iters=max_iters,
            damping=damping,
            nullspace_gain=nullspace_gain,
            restarts=restarts,
        )

    def solve_bimanual_ik(
        self,
        left_target: PoseSE3,
        right_target: PoseSE3,
        *,
        q_init_left: Sequence[float] | None = None,
        q_init_right: Sequence[float] | None = None,
        position_only: bool = False,
        avoid_collisions: bool = True,
        pos_tol_m: float = 2.0e-3,
        rot_tol_rad: float = 2.0e-2,
    ):
        """Coupled 14-DOF bimanual QP-IK (simultaneous left/right + self-collision avoidance)."""
        if self._mink_ik is not None:
            from .mink_ik import MinkOpenArmIK

            assert isinstance(self._mink_ik, MinkOpenArmIK)
            return self._mink_ik.solve_bimanual_ik(
                left_target,
                right_target,
                q_init_left=q_init_left,
                q_init_right=q_init_right,
                position_only=position_only,
                avoid_collisions=avoid_collisions,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )
        from .mink_ik import BimanualIKResult

        rl = self.solve_ik_dls(
            "left",
            left_target,
            q_init=q_init_left,
            position_only=position_only,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
        )
        rr = self.solve_ik_dls(
            "right",
            right_target,
            q_init=q_init_right,
            position_only=position_only,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
        )
        return BimanualIKResult(
            success=rl.success and rr.success,
            q_left_rad=rl.q_rad,
            q_right_rad=rr.q_rad,
            left_pos_error_m=rl.pos_error_m,
            left_rot_error_rad=rl.rot_error_rad,
            right_pos_error_m=rr.pos_error_m,
            right_rot_error_rad=rr.rot_error_rad,
            iterations=rl.iterations + rr.iterations,
            solver="numpy_dls",
            message="converged" if (rl.success and rr.success) else "failed",
        )

    def solve_ik_dls(
        self,
        side: Side,
        target: PoseSE3,
        *,
        q_init: Sequence[float] | None = None,
        q_nominal: Sequence[float] | None = None,
        position_only: bool = False,
        pos_tol_m: float = 1.5e-3,
        rot_tol_rad: float = 1.5e-2,
        max_iters: int = 80,
        damping: float = 1e-2,
        nullspace_gain: float = 0.12,
        restarts: int = 4,
    ) -> IKResult:
        """Pure-NumPy damped-least-squares 7-DOF IK fallback (zero external dependencies)."""
        lo, hi = self._limits[side]
        nominal = (
            self.ready_rad[side].copy() if q_nominal is None else self.clamp_joints(side, q_nominal)
        )
        seeds: list[np.ndarray] = []
        if q_init is not None:
            seeds.append(self.clamp_joints(side, q_init))
        seeds.append(nominal.copy())

        # Deterministic structured seeds spanning forward, tabletop-grasp, and elbow-out postures
        if restarts > 0:
            sign = 1.0 if side == "left" else -1.0
            preset_seeds = [
                np.deg2rad([0.0, -25.0 * sign, 0.0, 95.0, 0.0, 0.0, 75.0 * sign]),
                np.deg2rad(
                    [20.0 * sign, -35.0 * sign, -25.0 * sign, 110.0, 45.0 * sign, 20.0, 75.0 * sign]
                ),
                np.deg2rad(
                    [
                        -15.0 * sign,
                        -40.0 * sign,
                        30.0 * sign,
                        85.0,
                        -60.0 * sign,
                        -20.0,
                        65.0 * sign,
                    ]
                ),
                np.deg2rad(
                    [10.0 * sign, -15.0 * sign, 35.0 * sign, 115.0, -25.0 * sign, 0.0, 25.0 * sign]
                ),
                np.deg2rad(
                    [35.0 * sign, -50.0 * sign, -40.0 * sign, 90.0, 80.0 * sign, 0.0, -45.0 * sign]
                ),
                0.5 * (lo + hi),
            ]
            for s in preset_seeds[:restarts]:
                seeds.append(np.clip(s, lo, hi))

        best: IKResult | None = None
        rot_weight = 0.0 if position_only else 0.45

        for seed_idx, q_seed in enumerate(seeds):
            q = q_seed.copy()
            lam = damping
            for it in range(1, max_iters + 1):
                pose, jac = self.fk_and_jacobian(side, q)
                e_pos = target.position - pose.position
                pos_err = float(np.linalg.norm(e_pos))
                if position_only:
                    e_rot = np.zeros(3, dtype=np.float64)
                    rot_err = 0.0
                else:
                    e_rot = rotation_error_world(target.rotation, pose.rotation)
                    rot_err = float(np.linalg.norm(e_rot))

                if pos_err <= pos_tol_m and (position_only or rot_err <= rot_tol_rad):
                    return IKResult(
                        success=True,
                        q_rad=q,
                        pos_error_m=pos_err,
                        rot_error_rad=rot_err,
                        iterations=it,
                        seed_index=seed_idx,
                        message="converged",
                    )

                if position_only:
                    J = jac[:3, :]
                    err = e_pos
                    jjt = J @ J.T + (lam * lam) * np.eye(3)
                    J_pinv = J.T @ np.linalg.solve(jjt, np.eye(3))
                else:
                    W = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])
                    J = jac * W[:, None]
                    err = np.concatenate([e_pos, rot_weight * e_rot])
                    jjt = J @ J.T + (lam * lam) * np.eye(6)
                    J_pinv = J.T @ np.linalg.solve(jjt, np.eye(6))

                dq_task = J_pinv @ err
                # Nullspace posture bias toward nominal configuration (keeps elbows natural)
                null_proj = np.eye(7) - J_pinv @ J
                dq_null = nullspace_gain * (null_proj @ (nominal - q))
                dq = dq_task + dq_null

                step_norm = float(np.max(np.abs(dq)))
                if step_norm > 0.45:
                    dq *= 0.45 / step_norm

                q_next = np.clip(q + dq, lo, hi)
                step_moved = float(np.linalg.norm(q_next - q))
                if step_moved < 1e-6:
                    break
                # Adaptive damping: tighten near convergence, increase if hitting limits
                next_pose = self.forward_kinematics(side, q_next)
                next_pos_err = float(np.linalg.norm(target.position - next_pose.position))
                next_rot_err = (
                    0.0
                    if position_only
                    else float(
                        np.linalg.norm(rotation_error_world(target.rotation, next_pose.rotation))
                    )
                )
                cur_cost = pos_err + rot_weight * rot_err
                next_cost = next_pos_err + rot_weight * next_rot_err
                if next_cost < cur_cost:
                    q = q_next
                    lam = max(1e-4, lam * 0.7)
                else:
                    q = np.clip(q + 0.5 * dq, lo, hi)
                    lam = min(0.3, lam * 1.8)

            pose = self.forward_kinematics(side, q)
            pos_err = float(np.linalg.norm(target.position - pose.position))
            rot_err = (
                0.0
                if position_only
                else float(np.linalg.norm(rotation_error_world(target.rotation, pose.rotation)))
            )
            cand = IKResult(
                success=pos_err <= pos_tol_m and (position_only or rot_err <= rot_tol_rad),
                q_rad=q,
                pos_error_m=pos_err,
                rot_error_rad=rot_err,
                iterations=max_iters,
                seed_index=seed_idx,
                message="converged"
                if (pos_err <= pos_tol_m and (position_only or rot_err <= rot_tol_rad))
                else "max_iters_reached",
            )
            if cand.success:
                return cand
            if best is None or (cand.pos_error_m + 0.25 * cand.rot_error_rad) < (
                best.pos_error_m + 0.25 * best.rot_error_rad
            ):
                best = cand

        assert best is not None
        return best

    def make_topdown_pose(
        self,
        side: Side,
        position: Sequence[float],
        yaw_rad: float = 0.0,
        pitch_tilt_rad: float = 0.0,
    ) -> PoseSE3:
        """Convenience helper for a tabletop grasp pose (TCP +Z pointing downward)."""
        # Base top-down orientation: TCP +Z = (0, 0, -1), +X = (1, 0, 0), +Y = (0, -1, 0)
        # Rotate around world Z by yaw_rad, then tilt around local Y by pitch_tilt_rad.
        r_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        r_yaw = axis_angle_to_matrix(np.array([0.0, 0.0, 1.0]), yaw_rad)
        r_tilt = axis_angle_to_matrix(np.array([0.0, 1.0, 0.0]), pitch_tilt_rad)
        _ = side  # reserved for side-specific conventions if needed later
        return PoseSE3(
            position=np.asarray(position, dtype=np.float64).reshape(3),
            rotation=r_yaw @ r_down @ r_tilt,
        )
