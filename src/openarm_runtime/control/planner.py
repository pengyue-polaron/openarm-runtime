"""Collision-aware bimanual motion planner & 150 Hz C2 trajectory generator.

Strategy (fast, deterministic, zero external solver dependencies):
  1. Validate target configuration against desk, pedestal, self-collision, and
     dynamic tabletop obstacles.
  2. Try direct joint-space or linear Cartesian path first (~1 ms).
  3. On obstacle/desk/self blockage, fall back to bidirectional RRT-Connect in
     active-arm 7-DOF space with greedy path shortcutting.
  4. Time-parameterize waypoints with velocity- and acceleration-bounded C2
     minimum-jerk segments sampled at 150 Hz (`OAP1` rate).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .collision import CollisionReport, SceneCollisionChecker
from .openarm_model import (
    OpenArmKinematics,
    PoseSE3,
    Side,
    matrix_to_quat_wxyz,
    quat_wxyz_to_matrix,
)


def slerp_quat_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two unit [w,x,y,z] quaternions."""
    a = q0 / (np.linalg.norm(q0) + 1e-15)
    b = q1 / (np.linalg.norm(q1) + 1e-15)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = (1.0 - alpha) * a + alpha * b
        return out / (np.linalg.norm(out) + 1e-15)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_0 = math.sin(theta_0)
    s0 = math.sin((1.0 - alpha) * theta_0) / sin_0
    s1 = math.sin(alpha * theta_0) / sin_0
    return s0 * a + s1 * b


def _min_jerk(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-jerk position s(u) and derivative ds/du for u in [0, 1]."""
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    s = 10.0 * u3 - 15.0 * u4 + 6.0 * u5
    ds = 30.0 * u2 - 60.0 * u3 + 30.0 * u4
    return s, ds


@dataclass(frozen=True)
class TrajectorySample:
    """One 150 Hz bimanual command sample (7 arm joints + gripper open_frac per side)."""

    t_s: float
    q_left: np.ndarray  # (7,) rad
    dq_left: np.ndarray  # (7,) rad/s
    q_right: np.ndarray  # (7,) rad
    dq_right: np.ndarray  # (7,) rad/s
    gripper_left: float  # open_frac in [0, 1]
    gripper_right: float  # open_frac in [0, 1]


@dataclass
class PlannedTrajectory:
    """Result of motion planning with 150 Hz samples and structured diagnostics."""

    success: bool
    reason: str
    planner_used: str
    samples: list[TrajectorySample] = field(default_factory=list)
    waypoints_q: list[np.ndarray] = field(default_factory=list)
    duration_s: float = 0.0
    min_desk_clearance_m: float = 1.0
    min_self_clearance_m: float = 1.0
    min_obstacle_clearance_m: float = 1.0
    detail: str = ""
    target_q_rad: np.ndarray | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        def _opt_round(val: float) -> float | None:
            f = float(val)
            return round(f, 5) if math.isfinite(f) else None

        return {
            "success": self.success,
            "reason": self.reason,
            "planner_used": self.planner_used,
            "duration_s": round(float(self.duration_s), 4),
            "sample_count": len(self.samples),
            "waypoint_count": len(self.waypoints_q),
            "min_desk_clearance_m": _opt_round(self.min_desk_clearance_m),
            "min_self_clearance_m": _opt_round(self.min_self_clearance_m),
            "min_obstacle_clearance_m": _opt_round(self.min_obstacle_clearance_m),
            "detail": self.detail,
            "target_q_deg": (
                None
                if self.target_q_rad is None
                else [round(float(math.degrees(v)), 3) for v in self.target_q_rad]
            ),
        }


def parameterize_bimanual_waypoints(
    left_waypoints: Sequence[np.ndarray],
    right_waypoints: Sequence[np.ndarray],
    gripper_left_waypoints: Sequence[float],
    gripper_right_waypoints: Sequence[float],
    *,
    rate_hz: float = 150.0,
    max_joint_vel_rad_s: float = 1.2,
    max_joint_acc_rad_s2: float = 3.0,
    min_segment_s: float = 0.15,
) -> tuple[list[TrajectorySample], float]:
    """Convert bimanual joint waypoints into smooth C2 150 Hz trajectory samples."""
    n = len(left_waypoints)
    if not (
        n == len(right_waypoints) == len(gripper_left_waypoints) == len(gripper_right_waypoints)
    ):
        raise ValueError("All waypoint sequences must have identical length")
    if n == 0:
        return [], 0.0
    if n == 1:
        z = np.zeros(7, dtype=np.float64)
        return (
            [
                TrajectorySample(
                    t_s=0.0,
                    q_left=left_waypoints[0].copy(),
                    dq_left=z.copy(),
                    q_right=right_waypoints[0].copy(),
                    dq_right=z.copy(),
                    gripper_left=float(gripper_left_waypoints[0]),
                    gripper_right=float(gripper_right_waypoints[0]),
                )
            ],
            0.0,
        )

    dt = 1.0 / float(rate_hz)
    samples: list[TrajectorySample] = []
    t_cursor = 0.0

    for i in range(n - 1):
        ql0, ql1 = left_waypoints[i], left_waypoints[i + 1]
        qr0, qr1 = right_waypoints[i], right_waypoints[i + 1]
        gl0, gl1 = float(gripper_left_waypoints[i]), float(gripper_left_waypoints[i + 1])
        gr0, gr1 = float(gripper_right_waypoints[i]), float(gripper_right_waypoints[i + 1])

        d_max = max(
            float(np.max(np.abs(ql1 - ql0))),
            float(np.max(np.abs(qr1 - qr0))),
        )
        g_max = max(abs(gl1 - gl0), abs(gr1 - gr0))
        # Minimum-jerk peak velocity is 1.875 * d / T; peak accel is 5.7735 * d / T^2
        t_vel = 1.875 * d_max / max(1e-3, max_joint_vel_rad_s)
        t_acc = math.sqrt(5.7735 * d_max / max(1e-3, max_joint_acc_rad_s2)) if d_max > 1e-6 else 0.0
        t_grip = 0.45 * g_max
        seg_dur = max(min_segment_s, t_vel, t_acc, t_grip)
        steps = max(2, math.ceil(seg_dur * rate_hz))
        actual_dur = steps * dt

        start_k = 0 if i == 0 else 1
        u = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        s, ds = _min_jerk(u)
        inv_dur = 1.0 / actual_dur

        for k in range(start_k, steps + 1):
            sk = float(s[k])
            dsk = float(ds[k]) * inv_dur
            samples.append(
                TrajectorySample(
                    t_s=t_cursor + k * dt,
                    q_left=ql0 + sk * (ql1 - ql0),
                    dq_left=dsk * (ql1 - ql0),
                    q_right=qr0 + sk * (qr1 - qr0),
                    dq_right=dsk * (qr1 - qr0),
                    gripper_left=gl0 + sk * (gl1 - gl0),
                    gripper_right=gr0 + sk * (gr1 - gr0),
                )
            )
        t_cursor += steps * dt

    return samples, t_cursor


class OpenArmMotionPlanner:
    """Collision-aware motion planner for bimanual OpenArm."""

    def __init__(
        self,
        kinematics: OpenArmKinematics | None = None,
        checker: SceneCollisionChecker | None = None,
        *,
        rate_hz: float = 150.0,
    ) -> None:
        self.kinematics = kinematics or OpenArmKinematics()
        self.checker = checker or SceneCollisionChecker(kinematics=self.kinematics)
        self.rate_hz = float(rate_hz)

    def _pair(
        self, side: Side, q_active: np.ndarray, q_other: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return (q_active, q_other) if side == "left" else (q_other, q_active)

    def _check_single_side(
        self,
        side: Side,
        q_active: np.ndarray,
        q_other: np.ndarray,
        *,
        margin_m: float | None = None,
        allow_tcp_near_desk_m: float = 0.0,
        ignore_obstacles: set[str] | None = None,
    ) -> CollisionReport:
        ql, qr = self._pair(side, q_active, q_other)
        return self.checker.check_state(
            ql,
            qr,
            margin_m=margin_m,
            allow_tcp_near_desk_m=allow_tcp_near_desk_m,
            ignore_obstacles=ignore_obstacles,
            ignore_obstacles_tcp_side=side if ignore_obstacles else None,
        )

    def _check_edge(
        self,
        side: Side,
        q0: np.ndarray,
        q1: np.ndarray,
        q_other: np.ndarray,
        *,
        step_rad: float = 0.06,
        margin_m: float | None = None,
        allow_tcp_near_desk_m: float = 0.0,
        ignore_obstacles: set[str] | None = None,
    ) -> tuple[bool, CollisionReport]:
        dist = float(np.linalg.norm(q1 - q0))
        n_steps = max(2, math.ceil(dist / step_rad))
        min_desk = math.inf
        min_self = math.inf
        min_obs = math.inf
        last_rep: CollisionReport | None = None
        for i in range(1, n_steps + 1):
            alpha = i / n_steps
            q = (1.0 - alpha) * q0 + alpha * q1
            rep = self._check_single_side(
                side,
                q,
                q_other,
                margin_m=margin_m,
                allow_tcp_near_desk_m=allow_tcp_near_desk_m,
                ignore_obstacles=ignore_obstacles,
            )
            last_rep = rep
            if rep.collision:
                return False, rep
            min_desk = min(min_desk, rep.min_desk_clearance_m)
            min_self = min(min_self, rep.min_self_clearance_m)
            min_obs = min(min_obs, rep.min_obstacle_clearance_m)
        assert last_rep is not None
        return True, CollisionReport(
            collision=False,
            reason="OK",
            min_desk_clearance_m=min_desk,
            min_self_clearance_m=min_self,
            min_obstacle_clearance_m=min_obs,
            detail="edge clear",
        )

    def _rrt_connect(
        self,
        side: Side,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        q_other: np.ndarray,
        *,
        max_iters: int = 350,
        extend_step_rad: float = 0.22,
        margin_m: float | None = None,
        allow_tcp_near_desk_m: float = 0.0,
        ignore_obstacles: set[str] | None = None,
        seed: int = 42,
    ) -> list[np.ndarray] | None:
        """Bidirectional RRT-Connect in 7-DOF active arm space + greedy shortcutting."""
        lo, hi = self.kinematics.joint_limits(side)
        rng = np.random.default_rng(seed)

        tree_a: list[np.ndarray] = [q_start.copy()]
        parent_a: list[int] = [-1]
        tree_b: list[np.ndarray] = [q_goal.copy()]
        parent_b: list[int] = [-1]

        def nearest_idx(tree: list[np.ndarray], q: np.ndarray) -> int:
            diffs = np.asarray(tree) - q[None, :]
            return int(np.argmin(np.sum(diffs * diffs, axis=1)))

        def extend(
            tree: list[np.ndarray],
            parents: list[int],
            q_target: np.ndarray,
        ) -> tuple[str, int]:
            idx = nearest_idx(tree, q_target)
            q_near = tree[idx]
            diff = q_target - q_near
            d = float(np.linalg.norm(diff))
            if d < 1e-6:
                return "reached", idx
            if d <= extend_step_rad:
                q_new = q_target.copy()
                status = "reached"
            else:
                q_new = q_near + (extend_step_rad / d) * diff
                status = "advanced"
            ok, _ = self._check_edge(
                side,
                q_near,
                q_new,
                q_other,
                step_rad=0.04,
                margin_m=margin_m,
                allow_tcp_near_desk_m=allow_tcp_near_desk_m,
                ignore_obstacles=ignore_obstacles,
            )
            if not ok:
                return "trapped", idx
            tree.append(q_new)
            parents.append(idx)
            return status, len(tree) - 1

        def connect(
            tree: list[np.ndarray],
            parents: list[int],
            q_target: np.ndarray,
        ) -> tuple[str, int]:
            last_idx = -1
            for _ in range(25):
                status, last_idx = extend(tree, parents, q_target)
                if status != "advanced":
                    return status, last_idx
            return "advanced", last_idx

        def trace(tree: list[np.ndarray], parents: list[int], idx: int) -> list[np.ndarray]:
            path = []
            cur = idx
            while cur >= 0:
                path.append(tree[cur])
                cur = parents[cur]
            path.reverse()
            return path

        swapped = False
        raw_path: list[np.ndarray] | None = None

        for it in range(max_iters):
            if it % 5 == 0:
                # Goal/bridge bias around midpoint lifted slightly
                q_rand = np.clip(
                    0.5 * (q_start + q_goal) + rng.normal(0.0, 0.45, size=7),
                    lo,
                    hi,
                )
            else:
                q_rand = rng.uniform(lo, hi)

            status, new_idx = extend(tree_a, parent_a, q_rand)
            if status != "trapped":
                c_status, c_idx = connect(tree_b, parent_b, tree_a[new_idx])
                if c_status == "reached":
                    path_a = trace(tree_a, parent_a, new_idx)
                    path_b = trace(tree_b, parent_b, c_idx)
                    path_b.reverse()
                    full = path_a + path_b[1:]
                    if swapped:
                        full.reverse()
                    raw_path = full
                    break

            tree_a, tree_b = tree_b, tree_a
            parent_a, parent_b = parent_b, parent_a
            swapped = not swapped

        if raw_path is None:
            return None

        # Greedy shortcutting to produce clean minimal waypoints
        path = list(raw_path)
        for _ in range(40):
            if len(path) <= 2:
                break
            i = int(rng.integers(0, len(path) - 2))
            j = int(rng.integers(i + 2, len(path)))
            ok, _ = self._check_edge(
                side,
                path[i],
                path[j],
                q_other,
                step_rad=0.04,
                margin_m=margin_m,
                allow_tcp_near_desk_m=allow_tcp_near_desk_m,
                ignore_obstacles=ignore_obstacles,
            )
            if ok:
                path = path[: i + 1] + path[j:]
        return path

    def _package_single_side(
        self,
        side: Side,
        waypoints_active: list[np.ndarray],
        q_other: np.ndarray,
        g_left: float,
        g_right: float,
        *,
        planner_used: str,
        speed_scale: float = 1.0,
        margin_m: float | None = None,
        allow_tcp_near_desk_m: float = 0.0,
        ignore_obstacles: set[str] | None = None,
    ) -> PlannedTrajectory:
        n = len(waypoints_active)
        if side == "left":
            wl = waypoints_active
            wr = [q_other.copy() for _ in range(n)]
        else:
            wl = [q_other.copy() for _ in range(n)]
            wr = waypoints_active
        gl = [float(g_left)] * n
        gr = [float(g_right)] * n

        scale = max(0.1, min(1.5, float(speed_scale)))
        samples, dur = parameterize_bimanual_waypoints(
            wl,
            wr,
            gl,
            gr,
            rate_hz=self.rate_hz,
            max_joint_vel_rad_s=1.2 * scale,
            max_joint_acc_rad_s2=3.0 * scale,
        )

        # Verify clearances & fail closed if any sampled state collides
        stride = max(1, len(samples) // 25)
        min_desk = math.inf
        min_self = math.inf
        min_obs = math.inf
        for s in samples[::stride] + ([samples[-1]] if samples else []):
            rep = self.checker.check_state(
                s.q_left,
                s.q_right,
                margin_m=margin_m,
                allow_tcp_near_desk_m=allow_tcp_near_desk_m,
                ignore_obstacles=ignore_obstacles,
                ignore_obstacles_tcp_side=side if ignore_obstacles else None,
            )
            if rep.collision:
                return PlannedTrajectory(
                    success=False,
                    reason=rep.reason,
                    planner_used=planner_used,
                    min_desk_clearance_m=rep.min_desk_clearance_m,
                    min_self_clearance_m=rep.min_self_clearance_m,
                    min_obstacle_clearance_m=rep.min_obstacle_clearance_m,
                    detail=f"Sampled trajectory collision: {rep.detail}",
                )
            min_desk = min(min_desk, rep.min_desk_clearance_m)
            min_self = min(min_self, rep.min_self_clearance_m)
            min_obs = min(min_obs, rep.min_obstacle_clearance_m)

        return PlannedTrajectory(
            success=True,
            reason="OK",
            planner_used=planner_used,
            samples=samples,
            waypoints_q=[w.copy() for w in waypoints_active],
            duration_s=dur,
            min_desk_clearance_m=min_desk if math.isfinite(min_desk) else 1.0,
            min_self_clearance_m=min_self if math.isfinite(min_self) else 1.0,
            min_obstacle_clearance_m=min_obs if math.isfinite(min_obs) else 1.0,
            detail=f"{planner_used} plan with {len(waypoints_active)} waypoints ({dur:.2f}s)",
            target_q_rad=waypoints_active[-1].copy(),
        )

    def plan_joint_move(
        self,
        side: Side,
        q_start_left: Sequence[float],
        q_start_right: Sequence[float],
        q_goal_active: Sequence[float],
        *,
        gripper_left: float = 0.5,
        gripper_right: float = 0.5,
        speed_scale: float = 1.0,
        margin_m: float | None = None,
        allow_tcp_near_desk_m: float = 0.0,
        ignore_obstacles: set[str] | None = None,
        use_rrt: bool = True,
    ) -> PlannedTrajectory:
        """Plan collision-free joint-space trajectory for one arm while holding the other."""
        ql0 = self.kinematics.clamp_joints("left", q_start_left)
        qr0 = self.kinematics.clamp_joints("right", q_start_right)
        q_start = ql0 if side == "left" else qr0
        q_other = qr0 if side == "left" else ql0
        q_goal = self.kinematics.clamp_joints(side, q_goal_active)

        # Validate goal state first
        goal_rep = self._check_single_side(
            side,
            q_goal,
            q_other,
            margin_m=margin_m,
            allow_tcp_near_desk_m=allow_tcp_near_desk_m,
            ignore_obstacles=ignore_obstacles,
        )
        if goal_rep.collision:
            return PlannedTrajectory(
                success=False,
                reason=goal_rep.reason,
                planner_used="none",
                min_desk_clearance_m=goal_rep.min_desk_clearance_m,
                min_self_clearance_m=goal_rep.min_self_clearance_m,
                min_obstacle_clearance_m=goal_rep.min_obstacle_clearance_m,
                detail=f"Goal collides: {goal_rep.detail}",
                target_q_rad=q_goal,
            )

        # 1. Try direct straight-line joint move
        ok, _ = self._check_edge(
            side,
            q_start,
            q_goal,
            q_other,
            step_rad=0.05,
            margin_m=margin_m,
            allow_tcp_near_desk_m=allow_tcp_near_desk_m,
            ignore_obstacles=ignore_obstacles,
        )
        if ok:
            return self._package_single_side(
                side,
                [q_start, q_goal],
                q_other,
                gripper_left,
                gripper_right,
                planner_used="direct",
                speed_scale=speed_scale,
                margin_m=margin_m,
                allow_tcp_near_desk_m=allow_tcp_near_desk_m,
                ignore_obstacles=ignore_obstacles,
            )

        if not use_rrt:
            return PlannedTrajectory(
                success=False,
                reason="PATH_BLOCKED",
                planner_used="direct",
                detail="Direct joint path collided and RRT fallback disabled",
                target_q_rad=q_goal,
            )

        # 2. Fall back to bidirectional RRT-Connect + shortcutting
        rrt_path = self._rrt_connect(
            side,
            q_start,
            q_goal,
            q_other,
            margin_m=margin_m,
            allow_tcp_near_desk_m=allow_tcp_near_desk_m,
            ignore_obstacles=ignore_obstacles,
        )
        if rrt_path is None:
            return PlannedTrajectory(
                success=False,
                reason="PLANNING_FAILED",
                planner_used="rrt_connect",
                detail="RRT-Connect could not find a collision-free path within iteration budget",
                target_q_rad=q_goal,
            )

        return self._package_single_side(
            side,
            rrt_path,
            q_other,
            gripper_left,
            gripper_right,
            planner_used="rrt_connect",
            speed_scale=speed_scale,
            margin_m=margin_m,
            allow_tcp_near_desk_m=allow_tcp_near_desk_m,
            ignore_obstacles=ignore_obstacles,
        )

    def plan_move_eef(
        self,
        side: Side,
        q_start_left: Sequence[float],
        q_start_right: Sequence[float],
        target_pose: PoseSE3,
        *,
        gripper_left: float = 0.5,
        gripper_right: float = 0.5,
        linear: bool = False,
        position_only: bool = False,
        speed_scale: float = 1.0,
        margin_m: float | None = None,
        allow_tcp_near_desk_m: float = 0.0,
        ignore_obstacles: set[str] | None = None,
    ) -> PlannedTrajectory:
        """Plan collision-free motion to a target SE(3) end-effector pose."""
        ql0 = self.kinematics.clamp_joints("left", q_start_left)
        qr0 = self.kinematics.clamp_joints("right", q_start_right)
        q_start = ql0 if side == "left" else qr0
        q_other = qr0 if side == "left" else ql0

        # If linear Cartesian move requested, interpolate SE(3) with warm-start-only IK & edge checks
        if linear:
            p_start = self.kinematics.forward_kinematics(side, q_start)
            dist = float(np.linalg.norm(target_pose.position - p_start.position))
            n_pts = max(4, math.ceil(dist / 0.025))
            q_cur = q_start.copy()
            waypoints = [q_cur.copy()]
            q0_quat = matrix_to_quat_wxyz(p_start.rotation)
            q1_quat = matrix_to_quat_wxyz(target_pose.rotation)
            linear_ok = True
            fail_reason = "IK_UNREACHABLE"
            fail_detail = ""
            for i in range(1, n_pts + 1):
                alpha = i / n_pts
                pos_i = (1.0 - alpha) * p_start.position + alpha * target_pose.position
                rot_i = quat_wxyz_to_matrix(slerp_quat_wxyz(q0_quat, q1_quat, alpha))
                ik = self.kinematics.solve_ik(
                    side,
                    PoseSE3(pos_i, rot_i),
                    q_init=q_cur,
                    q_other=q_other,
                    q_nominal=q_cur,
                    position_only=position_only,
                    avoid_collisions=(allow_tcp_near_desk_m <= 0.0),
                    restarts=0,
                    max_iters=60,
                    nullspace_gain=0.05,
                )
                if not ik.success:
                    linear_ok = False
                    fail_reason = "IK_UNREACHABLE"
                    fail_detail = f"Linear IK failed at step {i}/{n_pts} (pos_err={ik.pos_error_m * 1000:.1f}mm)"
                    break
                if float(np.max(np.abs(ik.q_rad - q_cur))) > 0.35:
                    linear_ok = False
                    fail_reason = "IK_BRANCH_JUMP"
                    fail_detail = f"Linear step {i}/{n_pts} exceeded 0.35 rad joint jump"
                    break
                edge_ok, rep = self._check_edge(
                    side,
                    q_cur,
                    ik.q_rad,
                    q_other,
                    step_rad=0.04,
                    margin_m=margin_m,
                    allow_tcp_near_desk_m=allow_tcp_near_desk_m,
                    ignore_obstacles=ignore_obstacles,
                )
                if not edge_ok:
                    linear_ok = False
                    fail_reason = rep.reason
                    fail_detail = f"Linear step {i}/{n_pts}: {rep.detail}"
                    break
                q_cur = ik.q_rad
                waypoints.append(q_cur.copy())

            if linear_ok:
                return self._package_single_side(
                    side,
                    waypoints,
                    q_other,
                    gripper_left,
                    gripper_right,
                    planner_used="cartesian",
                    speed_scale=speed_scale,
                    margin_m=margin_m,
                    allow_tcp_near_desk_m=allow_tcp_near_desk_m,
                    ignore_obstacles=ignore_obstacles,
                )
            return PlannedTrajectory(
                success=False,
                reason=fail_reason,
                planner_used="cartesian",
                detail=fail_detail,
            )

        # Non-linear: solve IK with live stationary-arm collision awareness
        ik = self.kinematics.solve_ik(
            side,
            target_pose,
            q_init=q_start,
            q_other=q_other,
            q_nominal=self.kinematics.ready_rad[side],
            position_only=position_only,
            avoid_collisions=(allow_tcp_near_desk_m <= 0.0),
            restarts=5,
        )
        if not ik.success:
            return PlannedTrajectory(
                success=False,
                reason="IK_UNREACHABLE",
                planner_used="none",
                detail=(
                    f"IK did not converge (pos_err={ik.pos_error_m * 1000:.1f} mm, "
                    f"rot_err={math.degrees(ik.rot_error_rad):.1f} deg)"
                ),
            )

        q_goal = ik.q_rad
        goal_rep = self._check_single_side(
            side,
            q_goal,
            q_other,
            margin_m=margin_m,
            allow_tcp_near_desk_m=allow_tcp_near_desk_m,
            ignore_obstacles=ignore_obstacles,
        )
        if goal_rep.collision:
            # Try one alternate elbow-out posture seed in case redundancy resolves collision
            sign = 1.0 if side == "left" else -1.0
            alt_nom = self.kinematics.clamp_joints(
                side,
                np.deg2rad([25.0 * sign, -35.0 * sign, -30.0 * sign, 110.0, 0.0, 0.0, 70.0 * sign]),
            )
            ik_alt = self.kinematics.solve_ik(
                side,
                target_pose,
                q_init=alt_nom,
                q_other=q_other,
                q_nominal=alt_nom,
                position_only=position_only,
                avoid_collisions=(allow_tcp_near_desk_m <= 0.0),
                restarts=3,
            )
            if ik_alt.success:
                rep_alt = self._check_single_side(
                    side,
                    ik_alt.q_rad,
                    q_other,
                    margin_m=margin_m,
                    allow_tcp_near_desk_m=allow_tcp_near_desk_m,
                    ignore_obstacles=ignore_obstacles,
                )
                if not rep_alt.collision:
                    q_goal = ik_alt.q_rad

        return self.plan_joint_move(
            side,
            ql0,
            qr0,
            q_goal,
            gripper_left=gripper_left,
            gripper_right=gripper_right,
            speed_scale=speed_scale,
            margin_m=margin_m,
            allow_tcp_near_desk_m=allow_tcp_near_desk_m,
            ignore_obstacles=ignore_obstacles,
        )

    def plan_bimanual_move_eef(
        self,
        q_start_left: Sequence[float],
        q_start_right: Sequence[float],
        left_target: PoseSE3,
        right_target: PoseSE3,
        *,
        gripper_left: float = 0.5,
        gripper_right: float = 0.5,
        position_only: bool = False,
        speed_scale: float = 0.85,
        margin_m: float | None = None,
    ) -> PlannedTrajectory:
        """Coupled 14-DOF bimanual EEF planning using `mink` simultaneous QP-IK."""
        ql0 = self.kinematics.clamp_joints("left", q_start_left)
        qr0 = self.kinematics.clamp_joints("right", q_start_right)
        bres = self.kinematics.solve_bimanual_ik(
            left_target,
            right_target,
            q_init_left=ql0,
            q_init_right=qr0,
            position_only=position_only,
            avoid_collisions=True,
        )
        if not bres.success:
            return PlannedTrajectory(
                success=False,
                reason="IK_UNREACHABLE",
                planner_used=bres.solver,
                detail=(
                    f"Bimanual IK failed (L={bres.left_pos_error_m * 1000:.1f}mm, "
                    f"R={bres.right_pos_error_m * 1000:.1f}mm)"
                ),
            )
        scale = max(0.1, min(1.5, float(speed_scale)))
        samples, dur = parameterize_bimanual_waypoints(
            [ql0, bres.q_left_rad],
            [qr0, bres.q_right_rad],
            [gripper_left, gripper_left],
            [gripper_right, gripper_right],
            rate_hz=self.rate_hz,
            max_joint_vel_rad_s=1.2 * scale,
            max_joint_acc_rad_s2=3.0 * scale,
        )
        # Dense verification across 150 Hz trajectory (~50 Hz / <=0.025 rad spacing)
        stride = max(1, int(self.rate_hz // 50))
        min_desk = math.inf
        min_self = math.inf
        min_obs = math.inf
        for s in samples[::stride] + ([samples[-1]] if samples else []):
            rep = self.checker.check_state(s.q_left, s.q_right, margin_m=margin_m)
            if rep.collision:
                return PlannedTrajectory(
                    success=False,
                    reason=rep.reason,
                    planner_used="bimanual_mink",
                    min_desk_clearance_m=rep.min_desk_clearance_m,
                    min_self_clearance_m=rep.min_self_clearance_m,
                    min_obstacle_clearance_m=rep.min_obstacle_clearance_m,
                    detail=f"Bimanual sweep collision: {rep.detail}",
                )
            min_desk = min(min_desk, rep.min_desk_clearance_m)
            min_self = min(min_self, rep.min_self_clearance_m)
            min_obs = min(min_obs, rep.min_obstacle_clearance_m)
        return PlannedTrajectory(
            success=True,
            reason="OK",
            planner_used="bimanual_mink",
            samples=samples,
            waypoints_q=[ql0, bres.q_left_rad],
            duration_s=dur,
            min_desk_clearance_m=min_desk if math.isfinite(min_desk) else 1.0,
            min_self_clearance_m=min_self if math.isfinite(min_self) else 1.0,
            min_obstacle_clearance_m=min_obs if math.isfinite(min_obs) else 1.0,
            detail=f"Coupled 14-DOF bimanual plan ({bres.solver}, {dur:.2f}s)",
            target_q_rad=bres.q_left_rad.copy(),
        )

    def plan_calibrated_homing(
        self,
        q_start_left: Sequence[float],
        q_start_right: Sequence[float],
        *,
        to_park: bool = False,
        gripper_left: float = 0.5,
        gripper_right: float = 0.5,
        speed_scale: float = 1.0,
    ) -> PlannedTrajectory:
        """Plan exact calibrated desk-safe bimanual transition to Ready or Park.

        Matches `openarm_unified_150hz` per-arm TCP classification so an already-
        parked/behind-desk arm never sweeps through the tabletop when `to_park=True`.
        """
        ql0 = self.kinematics.clamp_joints("left", q_start_left)
        qr0 = self.kinematics.clamp_joints("right", q_start_right)
        g_target = (
            self.kinematics.park_gripper_open_frac
            if to_park
            else self.kinematics.ready_gripper_open_frac
        )

        st = self.checker.station

        def _arm_waypoints(side: Side, q0: np.ndarray) -> tuple[list[np.ndarray], bool]:
            poses = self.kinematics.forward_kinematics_all(side, q0)
            tcp = poses[f"xarm_{side}_hand_tcp"].position
            hand = poses[f"xarm_{side}_hand"].position
            behind = bool(tcp[0] < (st.desk_x_min - 0.01) and tcp[2] < (st.desk_top_z + 0.08))
            low_over_desk = bool(
                not behind and (tcp[2] < (st.desk_top_z + 0.14) or hand[2] < (st.desk_top_z + 0.14))
            )
            if to_park:
                if behind:
                    return [q0, self.kinematics.park_rad[side]], False
                wps = [q0]
                if low_over_desk:
                    w_lift = q0.copy()
                    if side == "left":
                        w_lift[1] = min(float(q0[1]), math.radians(-14.0))
                    else:
                        w_lift[1] = max(float(q0[1]), math.radians(14.0))
                    w_lift[3] = max(float(q0[3]), math.radians(92.0))
                    w_lift[5] = 0.0
                    w_lift[6] = 0.0
                    wps.append(self.kinematics.clamp_joints(side, w_lift))
                if float(np.max(np.abs(wps[-1] - self.kinematics.ready_rad[side]))) > 0.07:
                    wps.append(self.kinematics.ready_rad[side])
                wps.extend(
                    [
                        self.kinematics.fold_high_rad[side],
                        self.kinematics.roll_out_rad[side],
                        self.kinematics.park_rad[side],
                    ]
                )
                return wps, low_over_desk
            if behind:
                return (
                    [
                        q0,
                        self.kinematics.roll_out_rad[side],
                        self.kinematics.fold_high_rad[side],
                        self.kinematics.ready_rad[side],
                    ],
                    False,
                )
            wps = [q0]
            if low_over_desk:
                w_lift = q0.copy()
                if side == "left":
                    w_lift[1] = min(float(q0[1]), math.radians(-14.0))
                else:
                    w_lift[1] = max(float(q0[1]), math.radians(14.0))
                w_lift[3] = max(float(q0[3]), math.radians(92.0))
                w_lift[5] = 0.0
                w_lift[6] = 0.0
                wps.append(self.kinematics.clamp_joints(side, w_lift))
            wps.append(self.kinematics.ready_rad[side])
            return wps, low_over_desk

        wl, low_l = _arm_waypoints("left", ql0)
        wr, low_r = _arm_waypoints("right", qr0)
        # Pad shorter side by holding its final waypoint so both sequences align
        max_len = max(len(wl), len(wr))
        while len(wl) < max_len:
            wl.append(wl[-1].copy())
        while len(wr) < max_len:
            wr.append(wr[-1].copy())

        gl = [float(gripper_left)] + [float(g_target)] * (max_len - 1)
        gr = [float(gripper_right)] + [float(g_target)] * (max_len - 1)
        scale = max(0.2, min(1.5, float(speed_scale)))
        samples, dur = parameterize_bimanual_waypoints(
            wl,
            wr,
            gl,
            gr,
            rate_hz=self.rate_hz,
            max_joint_vel_rad_s=1.0 * scale,
            max_joint_acc_rad_s2=2.5 * scale,
        )

        # Exact segment-0 duration for low-over-desk lift relaxation (only on lifting side(s))
        _, seg0_dur = parameterize_bimanual_waypoints(
            wl[:2],
            wr[:2],
            gl[:2],
            gr[:2],
            rate_hz=self.rate_hz,
            max_joint_vel_rad_s=1.0 * scale,
            max_joint_acc_rad_s2=2.5 * scale,
        )
        lifting_sides: set[Side] = set()
        if low_l:
            lifting_sides.add("left")
        if low_r:
            lifting_sides.add("right")

        # Allow smooth outward escape if q_start drifted slightly into soft safety margin (>=6 mm clear)
        start_rep = self.checker.check_state(ql0, qr0)
        start_clear = min(start_rep.min_desk_clearance_m, start_rep.min_self_clearance_m)
        escape_margin = (
            max(0.005, start_clear - 0.001)
            if (start_rep.collision and start_clear >= 0.006)
            else None
        )

        stride = max(1, int(self.rate_hz // 50))
        min_desk = math.inf
        min_self = math.inf
        min_obs = math.inf
        for s in samples[::stride] + ([samples[-1]] if samples else []):
            in_lift = bool(lifting_sides) and s.t_s <= seg0_dur + 1e-6
            in_escape = escape_margin is not None and s.t_s <= 0.6 and s is not samples[-1]
            rep = self.checker.check_state(
                s.q_left,
                s.q_right,
                margin_m=escape_margin if in_escape else None,
                allow_tcp_near_desk_m=0.030 if in_lift else 0.0,
                allow_tcp_near_desk_sides=lifting_sides if in_lift else None,
            )
            if rep.collision:
                return PlannedTrajectory(
                    success=False,
                    reason=rep.reason,
                    planner_used="calibrated_homing",
                    min_desk_clearance_m=rep.min_desk_clearance_m,
                    min_self_clearance_m=rep.min_self_clearance_m,
                    min_obstacle_clearance_m=rep.min_obstacle_clearance_m,
                    detail=f"Homing collision: {rep.detail}",
                )
            min_desk = min(min_desk, rep.min_desk_clearance_m)
            min_self = min(min_self, rep.min_self_clearance_m)
            min_obs = min(min_obs, rep.min_obstacle_clearance_m)

        return PlannedTrajectory(
            success=True,
            reason="OK",
            planner_used="calibrated_homing",
            samples=samples,
            waypoints_q=wl,
            duration_s=dur,
            min_desk_clearance_m=min_desk if math.isfinite(min_desk) else 1.0,
            min_self_clearance_m=min_self if math.isfinite(min_self) else 1.0,
            min_obstacle_clearance_m=min_obs if math.isfinite(min_obs) else 1.0,
            detail=f"Calibrated desk-safe {'park' if to_park else 'ready'} ({dur:.2f}s)",
            target_q_rad=wl[-1].copy(),
        )
