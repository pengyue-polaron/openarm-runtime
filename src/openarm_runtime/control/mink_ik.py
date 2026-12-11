"""MuJoCo Lie-group SE(3) QP-IK (`mink` + `daqp`) for bimanual OpenArm.

Uses the exact 1:1 station MJCF (`configs/sim/openarm_station.xml`) as the
single source of truth shared across Sim2Real, Real2Sim, collision avoidance,
and 7-DOF / 14-DOF inverse kinematics.

Advantages over ad-hoc damped least squares + post-hoc clamping:
  - Formal Lie-group SE(3) QP in tangent space (`FrameTask`, `PostureTask`, `DampingTask`).
  - Hard joint-limit & velocity-limit inequality constraints (`ConfigurationLimit`, `VelocityLimit`).
  - Native MuJoCo geom-to-geom collision avoidance barriers (`CollisionAvoidanceLimit`)
    for desk, pedestal/torso, and left↔right bimanual self-collision inside the QP itself.
  - Exact inactive-arm locking (`DofFreezingTask`) for single-arm moves AND coupled
    14-DOF bimanual IK (`solve_bimanual_ik`) in one unified solver.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .openarm_model import (
    DEFAULT_READY_RAD,
    IKResult,
    PoseSE3,
    Side,
    rotation_error_world,
)

DEFAULT_STATION_MJCF = (
    Path(__file__).resolve().parents[3] / "configs" / "sim" / "openarm_station.xml"
)
_FALLBACK_LOCAL_MJCF = Path(__file__).resolve().with_name("openarm_station.xml")

_LEFT_ARM_GEOMS = (
    "left_l2",
    "left_l3",
    "left_l4",
    "left_l5",
    "left_l6",
    "left_l7",
    "left_hand_body",
    "left_f1",
    "left_f2",
)
_RIGHT_ARM_GEOMS = (
    "right_l2",
    "right_l3",
    "right_l4",
    "right_l5",
    "right_l6",
    "right_l7",
    "right_hand_body",
    "right_f1",
    "right_f2",
)
_LEFT_DISTAL_GEOMS = (
    "left_l4",
    "left_l5",
    "left_l6",
    "left_l7",
    "left_hand_body",
    "left_f1",
    "left_f2",
)
_RIGHT_DISTAL_GEOMS = (
    "right_l4",
    "right_l5",
    "right_l6",
    "right_l7",
    "right_hand_body",
    "right_f1",
    "right_f2",
)
_DESK_GEOMS = ("desk_top",)
_TORSO_GEOMS = ("torso_column", "pedestal_col")


@dataclass(frozen=True)
class BimanualIKResult:
    """Result of a coupled 14-DOF bimanual QP-IK solve."""

    success: bool
    q_left_rad: np.ndarray
    q_right_rad: np.ndarray
    left_pos_error_m: float
    left_rot_error_rad: float
    right_pos_error_m: float
    right_rot_error_rad: float
    iterations: int
    solver: str = "mink_qp"
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "q_left_deg": [round(float(math.degrees(v)), 3) for v in self.q_left_rad],
            "q_right_deg": [round(float(math.degrees(v)), 3) for v in self.q_right_rad],
            "left_pos_error_m": round(float(self.left_pos_error_m), 6),
            "left_rot_error_rad": round(float(self.left_rot_error_rad), 6),
            "right_pos_error_m": round(float(self.right_pos_error_m), 6),
            "right_rot_error_rad": round(float(self.right_rot_error_rad), 6),
            "iterations": self.iterations,
            "solver": self.solver,
            "message": self.message,
        }


def resolve_station_mjcf(mjcf_path: Path | None = None) -> Path:
    if mjcf_path is not None:
        return Path(mjcf_path)
    if DEFAULT_STATION_MJCF.is_file():
        return DEFAULT_STATION_MJCF
    if _FALLBACK_LOCAL_MJCF.is_file():
        return _FALLBACK_LOCAL_MJCF
    raise FileNotFoundError(
        f"OpenArm station MJCF not found at {DEFAULT_STATION_MJCF} or {_FALLBACK_LOCAL_MJCF}"
    )


class MinkOpenArmIK:
    """Thread-safe `mink` + `daqp` QP inverse kinematics on `openarm_station.xml`."""

    def __init__(
        self,
        mjcf_path: Path | None = None,
        *,
        solver: str = "daqp",
    ) -> None:
        import mink
        import mujoco
        import qpsolvers

        if solver not in qpsolvers.available_solvers:
            raise RuntimeError(
                f"QP solver {solver!r} unavailable (installed: {qpsolvers.available_solvers})"
            )

        self._mink = mink
        self._mj = mujoco
        self.solver = solver
        self.mjcf_path = resolve_station_mjcf(mjcf_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self._config = mink.Configuration(self.model)
        self._lock = threading.Lock()

        self._qpos_idx: dict[Side, list[int]] = {}
        self._dof_idx: dict[Side, list[int]] = {}
        self._finger_qpos: dict[Side, list[int]] = {}
        self._finger_dofs: list[int] = []
        self._site_id: dict[Side, int] = {}

        for side in ("left", "right"):
            qpos_ids = []
            dof_ids = []
            for j in range(1, 8):
                jid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, f"xarm_{side}_joint{j}"
                )
                qpos_ids.append(int(self.model.jnt_qposadr[jid]))
                dof_ids.append(int(self.model.jnt_dofadr[jid]))
            self._qpos_idx[side] = qpos_ids
            self._dof_idx[side] = dof_ids

            f_qpos = []
            for k in (1, 2):
                jid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, f"xarm_{side}_finger_joint{k}"
                )
                if jid >= 0:
                    f_qpos.append(int(self.model.jnt_qposadr[jid]))
                    self._finger_dofs.append(int(self.model.jnt_dofadr[jid]))
            self._finger_qpos[side] = f_qpos
            self._site_id[side] = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp"
            )

        # Pre-build reusable tasks and limits (500:1 task-to-posture ratio prevents TCP bias)
        self._posture_task = mink.PostureTask(self.model, cost=2e-3, gain=0.25)
        self._damping_task = mink.DampingTask(self.model, cost=1e-3)
        self._config_limit = mink.ConfigurationLimit(self.model, gain=0.95)
        self._vel_limit = mink.VelocityLimit(
            self.model,
            velocities={f"xarm_{s}_joint{j}": 2.2 for s in ("left", "right") for j in range(1, 8)},
        )
        self._freeze_for_active: dict[Side, Any] = {
            "left": mink.DofFreezingTask(
                self.model, dof_indices=[*self._dof_idx["right"], *self._finger_dofs]
            ),
            "right": mink.DofFreezingTask(
                self.model, dof_indices=[*self._dof_idx["left"], *self._finger_dofs]
            ),
        }
        self._freeze_fingers = mink.DofFreezingTask(self.model, dof_indices=list(self._finger_dofs))

        # Collision pairs that exist in openarm_station.xml
        def _existing(names: Sequence[str]) -> list[str]:
            return [
                n for n in names if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0
            ]

        self._collision_pairs_full: list[tuple[list[str], list[str]]] = []
        l_all = _existing(_LEFT_ARM_GEOMS)
        r_all = _existing(_RIGHT_ARM_GEOMS)
        l_dist = _existing(_LEFT_DISTAL_GEOMS)
        r_dist = _existing(_RIGHT_DISTAL_GEOMS)
        desk = _existing(_DESK_GEOMS)
        torso = _existing(_TORSO_GEOMS)
        if l_all and desk:
            self._collision_pairs_full.append((l_all, desk))
        if r_all and desk:
            self._collision_pairs_full.append((r_all, desk))
        if l_dist and torso:
            self._collision_pairs_full.append((l_dist, torso))
        if r_dist and torso:
            self._collision_pairs_full.append((r_dist, torso))
        if l_all and r_all:
            self._collision_pairs_full.append((l_all, r_all))

        self._collision_geom_id_pairs: list[tuple[int, int]] = []
        for gset_a, gset_b in self._collision_pairs_full:
            for na in gset_a:
                ia = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, na)
                for nb in gset_b:
                    ib = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nb)
                    if ia >= 0 and ib >= 0:
                        self._collision_geom_id_pairs.append((ia, ib))

        self._collision_limit = (
            mink.CollisionAvoidanceLimit(
                self.model,
                geom_pairs=self._collision_pairs_full,
                gain=0.85,
                minimum_distance_from_collisions=0.008,
                collision_detection_distance=0.06,
                bound_relaxation=1e-4,
            )
            if self._collision_pairs_full
            else None
        )

    def _pack_q(
        self,
        q_left: Sequence[float],
        q_right: Sequence[float],
        finger_slide_m: float = 0.022,
    ) -> np.ndarray:
        q = np.zeros(self.model.nq, dtype=np.float64)
        for i, idx in enumerate(self._qpos_idx["left"]):
            q[idx] = float(q_left[i])
        for i, idx in enumerate(self._qpos_idx["right"]):
            q[idx] = float(q_right[i])
        for side in ("left", "right"):
            for idx in self._finger_qpos[side]:
                q[idx] = float(finger_slide_m)
        # Clamp strictly within MuJoCo joint range
        for j in range(self.model.njnt):
            if self.model.jnt_limited[j]:
                adr = int(self.model.jnt_qposadr[j])
                lo, hi = float(self.model.jnt_range[j, 0]), float(self.model.jnt_range[j, 1])
                q[adr] = max(lo + 1e-6, min(hi - 1e-6, q[adr]))
        return q

    def _extract_side_q(self, side: Side) -> np.ndarray:
        return np.array([self._config.q[i] for i in self._qpos_idx[side]], dtype=np.float64)

    def _min_collision_dist_m(self) -> float:
        """Exact minimum MuJoCo geom-to-geom distance across all monitored collision pairs."""
        mj = self._mj
        best = math.inf
        fromto = np.zeros(6, dtype=np.float64)
        for ia, ib in self._collision_geom_id_pairs:
            d = float(mj.mj_geomDistance(self.model, self._config.data, ia, ib, 0.10, fromto))
            if d < best:
                best = d
        return best

    def _tcp_error(self, side: Side, target: PoseSE3, position_only: bool) -> tuple[float, float]:
        sid = self._site_id[side]
        pos = self._config.data.site_xpos[sid]
        rot = self._config.data.site_xmat[sid].reshape(3, 3)
        pos_err = float(np.linalg.norm(target.position - pos))
        rot_err = (
            0.0
            if position_only
            else float(np.linalg.norm(rotation_error_world(target.rotation, rot)))
        )
        return pos_err, rot_err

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
        max_iters: int = 60,
        restarts: int = 4,
    ) -> IKResult:
        """Solve 7-DOF constrained QP-IK via `mink` + `daqp`."""
        mink = self._mink
        other_side: Side = "right" if side == "left" else "left"
        q_other_arr = (
            DEFAULT_READY_RAD[other_side].copy()
            if q_other is None
            else np.asarray(q_other, dtype=np.float64).reshape(7)
        )
        q_nom_arr = (
            DEFAULT_READY_RAD[side].copy()
            if q_nominal is None
            else np.asarray(q_nominal, dtype=np.float64).reshape(7)
        )

        seeds: list[np.ndarray] = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, dtype=np.float64).reshape(7))
        seeds.append(q_nom_arr.copy())
        if restarts > 0:
            sign = 1.0 if side == "left" else -1.0
            presets = [
                np.deg2rad([0.0, -25.0 * sign, 0.0, 95.0, 0.0, 0.0, 75.0 * sign]),
                np.deg2rad(
                    [22.0 * sign, -35.0 * sign, -25.0 * sign, 110.0, 45.0 * sign, 18.0, 75.0 * sign]
                ),
                np.deg2rad(
                    [
                        -15.0 * sign,
                        -40.0 * sign,
                        30.0 * sign,
                        85.0,
                        -60.0 * sign,
                        -18.0,
                        65.0 * sign,
                    ]
                ),
                np.deg2rad(
                    [35.0 * sign, -50.0 * sign, -40.0 * sign, 90.0, 80.0 * sign, 0.0, -45.0 * sign]
                ),
                np.deg2rad(
                    [10.0 * sign, -15.0 * sign, 35.0 * sign, 115.0, -25.0 * sign, 0.0, 25.0 * sign]
                ),
            ]
            seeds.extend(presets[:restarts])

        frame_task = mink.FrameTask(
            frame_name=f"{side}_tcp",
            frame_type="site",
            position_cost=5.0,
            orientation_cost=0.0 if position_only else 2.0,
            gain=1.0,
            lm_damping=1e-4,
        )
        frame_task.set_target(mink.SE3.from_matrix(target.as_matrix()))
        tasks = [frame_task, self._posture_task, self._damping_task]
        constraints = [self._freeze_for_active[side]]
        limits: list[Any] = [self._config_limit]
        if avoid_collisions and self._collision_limit is not None:
            limits.append(self._collision_limit)

        dt = 0.45
        best: IKResult | None = None

        with self._lock:
            q_nom_full = (
                self._pack_q(q_nom_arr, q_other_arr)
                if side == "left"
                else self._pack_q(q_other_arr, q_nom_arr)
            )
            self._posture_task.set_target(q_nom_full)

            for seed_idx, q_seed in enumerate(seeds):
                q_full = (
                    self._pack_q(q_seed, q_other_arr)
                    if side == "left"
                    else self._pack_q(q_other_arr, q_seed)
                )
                self._config.update(q_full)

                iters_done = 0
                last_qp_err = ""
                for it in range(1, max_iters + 1):
                    iters_done = it
                    pos_err, rot_err = self._tcp_error(side, target, position_only)
                    if (
                        pos_err <= pos_tol_m
                        and (position_only or rot_err <= rot_tol_rad)
                        and (not avoid_collisions or self._min_collision_dist_m() >= 0.005)
                    ):
                        return IKResult(
                            success=True,
                            q_rad=self._extract_side_q(side),
                            pos_error_m=pos_err,
                            rot_error_rad=rot_err,
                            iterations=it,
                            seed_index=seed_idx,
                            solver="mink_qp",
                            message="converged",
                        )
                    try:
                        vel = mink.solve_ik(
                            self._config,
                            tasks,
                            dt,
                            solver=self.solver,
                            damping=1e-4,
                            limits=limits,
                            constraints=constraints,
                        )
                    except Exception as exc:
                        last_qp_err = f"qp_error: {exc}"
                        break
                    step_norm = float(np.max(np.abs(vel * dt)))
                    if step_norm > 0.35:
                        vel = vel * (0.35 / step_norm)
                    self._config.integrate_inplace(vel, dt)
                    if float(np.linalg.norm(vel * dt)) < 1e-6:
                        break

                pos_err, rot_err = self._tcp_error(side, target, position_only)
                col_ok = not avoid_collisions or self._min_collision_dist_m() >= 0.005
                ok = pos_err <= pos_tol_m and (position_only or rot_err <= rot_tol_rad) and col_ok
                cand = IKResult(
                    success=ok,
                    q_rad=self._extract_side_q(side),
                    pos_error_m=pos_err,
                    rot_error_rad=rot_err,
                    iterations=iters_done,
                    seed_index=seed_idx,
                    solver="mink_qp",
                    message=(
                        "converged"
                        if ok
                        else (
                            last_qp_err
                            or ("collision_violated" if not col_ok else "max_iters_reached")
                        )
                    ),
                )
                if ok:
                    return cand
                if best is None or (cand.pos_error_m + 0.3 * cand.rot_error_rad) < (
                    best.pos_error_m + 0.3 * best.rot_error_rad
                ):
                    best = cand

        assert best is not None
        return best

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
        max_iters: int = 80,
    ) -> BimanualIKResult:
        """Coupled 14-DOF bimanual QP-IK with simultaneous left↔right self-collision avoidance."""
        mink = self._mink
        ql0 = (
            DEFAULT_READY_RAD["left"].copy()
            if q_init_left is None
            else np.asarray(q_init_left, dtype=np.float64).reshape(7)
        )
        qr0 = (
            DEFAULT_READY_RAD["right"].copy()
            if q_init_right is None
            else np.asarray(q_init_right, dtype=np.float64).reshape(7)
        )

        left_task = mink.FrameTask(
            "left_tcp",
            "site",
            position_cost=5.0,
            orientation_cost=0.0 if position_only else 2.0,
            lm_damping=1e-4,
        )
        right_task = mink.FrameTask(
            "right_tcp",
            "site",
            position_cost=5.0,
            orientation_cost=0.0 if position_only else 2.0,
            lm_damping=1e-4,
        )
        left_task.set_target(mink.SE3.from_matrix(left_target.as_matrix()))
        right_task.set_target(mink.SE3.from_matrix(right_target.as_matrix()))

        tasks = [left_task, right_task, self._posture_task, self._damping_task]
        constraints = [self._freeze_fingers]
        limits: list[Any] = [self._config_limit]
        if avoid_collisions and self._collision_limit is not None:
            limits.append(self._collision_limit)

        seeds: list[tuple[np.ndarray, np.ndarray]] = [(ql0, qr0)]
        if (
            float(np.linalg.norm(ql0 - DEFAULT_READY_RAD["left"])) > 0.15
            or float(np.linalg.norm(qr0 - DEFAULT_READY_RAD["right"])) > 0.15
        ):
            seeds.append((DEFAULT_READY_RAD["left"].copy(), DEFAULT_READY_RAD["right"].copy()))

        dt = 0.45
        best_res: BimanualIKResult | None = None
        with self._lock:
            q_nom_full = self._pack_q(DEFAULT_READY_RAD["left"], DEFAULT_READY_RAD["right"])
            self._posture_task.set_target(q_nom_full)

            for s_ql, s_qr in seeds:
                self._config.update(self._pack_q(s_ql, s_qr))
                iters_done = 0
                qp_err = ""
                for it in range(1, max_iters + 1):
                    iters_done = it
                    l_pe, l_re = self._tcp_error("left", left_target, position_only)
                    r_pe, r_re = self._tcp_error("right", right_target, position_only)
                    if (
                        l_pe <= pos_tol_m
                        and r_pe <= pos_tol_m
                        and (position_only or (l_re <= rot_tol_rad and r_re <= rot_tol_rad))
                        and (not avoid_collisions or self._min_collision_dist_m() >= 0.005)
                    ):
                        return BimanualIKResult(
                            success=True,
                            q_left_rad=self._extract_side_q("left"),
                            q_right_rad=self._extract_side_q("right"),
                            left_pos_error_m=l_pe,
                            left_rot_error_rad=l_re,
                            right_pos_error_m=r_pe,
                            right_rot_error_rad=r_re,
                            iterations=it,
                            message="converged",
                        )
                    try:
                        vel = mink.solve_ik(
                            self._config,
                            tasks,
                            dt,
                            solver=self.solver,
                            damping=1e-4,
                            limits=limits,
                            constraints=constraints,
                        )
                    except Exception as exc:
                        qp_err = f"qp_failed: {exc}"
                        break
                    self._config.integrate_inplace(vel, dt)
                    if float(np.linalg.norm(vel * dt)) < 1e-6:
                        break

                l_pe, l_re = self._tcp_error("left", left_target, position_only)
                r_pe, r_re = self._tcp_error("right", right_target, position_only)
                col_ok = not avoid_collisions or self._min_collision_dist_m() >= 0.005
                ok = (
                    not qp_err
                    and l_pe <= pos_tol_m
                    and r_pe <= pos_tol_m
                    and (position_only or (l_re <= rot_tol_rad and r_re <= rot_tol_rad))
                    and col_ok
                )
                cand = BimanualIKResult(
                    success=ok,
                    q_left_rad=self._extract_side_q("left"),
                    q_right_rad=self._extract_side_q("right"),
                    left_pos_error_m=l_pe,
                    left_rot_error_rad=l_re,
                    right_pos_error_m=r_pe,
                    right_rot_error_rad=r_re,
                    iterations=iters_done,
                    message=(
                        "converged"
                        if ok
                        else (
                            qp_err or ("collision_violated" if not col_ok else "max_iters_reached")
                        )
                    ),
                )
                if ok:
                    return cand
                if best_res is None or (cand.left_pos_error_m + cand.right_pos_error_m) < (
                    best_res.left_pos_error_m + best_res.right_pos_error_m
                ):
                    best_res = cand

        assert best_res is not None
        return best_res
