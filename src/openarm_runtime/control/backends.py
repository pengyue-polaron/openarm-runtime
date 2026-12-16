"""Swappable execution backends (DryRun, MuJoCo Sim2Real, Real 150 Hz OAP1).

Every backend implements the same small contract so planning, GraspGen, and
Agent skills run identically across kinematic dry-run, MuJoCo physics twin,
and real OpenArm hardware (`openarm_unified_150hz --mode policy-exec`).
"""

from __future__ import annotations

import contextlib
import math
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from embodied_ops.runtime import (
    ArmSample,
    ArmSpec,
    CameraFrame,
    CameraReader,
    FreshCameraReader,
    HttpCameraReader,
    RobotSnapshot,
    StateReader,
)

from .openarm_model import OpenArmKinematics, Side
from .planner import PlannedTrajectory
from .sim_twin import (
    _VL1S_MAGIC,
    DEFAULT_WEB_VL1S_SOCKET,
    MuJoCoSimTwin,
    decode_wire_packet,
    encode_vl1s_packet,
)


@dataclass(frozen=True)
class RobotStateSnapshot:
    """Unified bimanual robot state returned by all backends."""

    q_left: np.ndarray  # (7,) rad
    q_right: np.ndarray  # (7,) rad
    gripper_left: float  # open_frac [0, 1]
    gripper_right: float  # open_frac [0, 1]
    timestamp_s: float
    backend: str
    live: bool = True
    contacts: list[dict[str, Any]] = field(default_factory=list)
    ft_wrench_n: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class ExecutionResult:
    """Result of executing one PlannedTrajectory."""

    ok: bool
    reason: str  # "OK" | "ABORTED" | "CARRY_PAUSED" | "CONTACT_STOP" | "NOT_LIVE" | "FT_UNAVAILABLE" | "START_MISMATCH" | "EXEC_ERROR"
    executed_samples: int
    total_samples: int
    duration_s: float
    detail: str = ""
    contact_force_n: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "executed_samples": self.executed_samples,
            "total_samples": self.total_samples,
            "duration_s": round(float(self.duration_s), 4),
            "detail": self.detail,
            "contact_force_n": (
                None if self.contact_force_n is None else round(float(self.contact_force_n), 3)
            ),
        }


def openarm_arm_specs(kinematics: OpenArmKinematics) -> tuple[ArmSpec, ArmSpec]:
    """Build canonical ``embodied_ops.runtime.ArmSpec`` descriptors for bimanual OpenArm."""
    specs: list[ArmSpec] = []
    for side in ("left", "right"):
        lo, hi = kinematics.joint_limits(side)
        specs.append(
            ArmSpec(
                arm_id=side,
                joint_names=tuple(f"{side}_joint{i + 1}" for i in range(7)),
                lower_limits_rad=tuple(float(v) for v in lo),
                upper_limits_rad=tuple(float(v) for v in hi),
                has_gripper=True,
                gripper_binary=False,
            )
        )
    return (specs[0], specs[1])


class RobotBackend(StateReader, CameraReader, Protocol):
    name: str

    def arm_specs(self) -> tuple[ArmSpec, ...]: ...

    def snapshot(self) -> RobotSnapshot: ...

    def get_state(self) -> RobotStateSnapshot: ...

    def execute_trajectory(
        self,
        trajectory: PlannedTrajectory,
        stop_event: threading.Event,
        *,
        stop_on_contact_n: float | None = None,
    ) -> ExecutionResult: ...

    def close(self) -> None: ...


def _rgb_to_jpeg(rgb: np.ndarray) -> bytes | None:
    try:
        import cv2

        bgr = rgb[:, :, ::-1]
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return bytes(buf) if ok else None
    except Exception:
        pass
    try:
        import io

        from PIL import Image

        bio = io.BytesIO()
        Image.fromarray(rgb).save(bio, format="JPEG", quality=85)
        return bio.getvalue()
    except Exception:
        return None


class DryRunBackend:
    """Zero-dependency kinematic backend for instant offline planning & CI tests."""

    name = "dryrun"

    def __init__(self, kinematics: OpenArmKinematics | None = None) -> None:
        self.kinematics = kinematics or OpenArmKinematics()
        self._lock = threading.Lock()
        self._ql = self.kinematics.ready_rad["left"].copy()
        self._qr = self.kinematics.ready_rad["right"].copy()
        self._gl = self.kinematics.ready_gripper_open_frac
        self._gr = self.kinematics.ready_gripper_open_frac
        self._seq = 1
        self._mono_s = time.monotonic()

    def arm_specs(self) -> tuple[ArmSpec, ...]:
        return openarm_arm_specs(self.kinematics)

    def snapshot(self) -> RobotSnapshot:
        with self._lock:
            now = self._mono_s
            seq = self._seq
            ql = tuple(float(v) for v in self._ql)
            qr = tuple(float(v) for v in self._qr)
            gl, gr = float(self._gl), float(self._gr)
        return RobotSnapshot(
            robot_id="openarm",
            mode=self.name,
            arms={
                "left": ArmSample("left", ql, gl, seq=seq, monotonic_s=now),
                "right": ArmSample("right", qr, gr, seq=seq, monotonic_s=now),
            },
            live=True,
        )

    def get_state(self) -> RobotStateSnapshot:
        with self._lock:
            return RobotStateSnapshot(
                q_left=self._ql.copy(),
                q_right=self._qr.copy(),
                gripper_left=self._gl,
                gripper_right=self._gr,
                timestamp_s=time.time(),
                backend=self.name,
                live=True,
            )

    def execute_trajectory(
        self,
        trajectory: PlannedTrajectory,
        stop_event: threading.Event,
        *,
        stop_on_contact_n: float | None = None,
    ) -> ExecutionResult:
        _ = stop_on_contact_n
        total = len(trajectory.samples)
        if total == 0:
            return ExecutionResult(True, "OK", 0, 0, 0.0, "empty trajectory")
        if stop_event.is_set():
            return ExecutionResult(False, "ABORTED", 0, total, 0.0, "aborted before start")
        last = trajectory.samples[-1]
        with self._lock:
            self._ql = last.q_left.copy()
            self._qr = last.q_right.copy()
            self._gl = float(last.gripper_left)
            self._gr = float(last.gripper_right)
            self._seq += 1
            self._mono_s = time.monotonic()
        return ExecutionResult(
            ok=True,
            reason="OK",
            executed_samples=total,
            total_samples=total,
            duration_s=trajectory.duration_s,
            detail="dry-run complete",
        )

    def camera_roles(self) -> tuple[str, ...]:
        return ()

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        _ = role
        return None

    def close(self) -> None:
        pass


class MuJoCoSimBackend:
    """In-process MuJoCo physics twin backend (optional live VL1S mirror to Web Workspace)."""

    name = "sim"

    def __init__(
        self,
        kinematics: OpenArmKinematics | None = None,
        *,
        mjcf_path: Path | None = None,
        realtime: bool = False,
        web_vl1s_socket: Path | None = DEFAULT_WEB_VL1S_SOCKET,
    ) -> None:
        self.kinematics = kinematics or OpenArmKinematics()
        self.twin = MuJoCoSimTwin(mjcf_path=mjcf_path, kinematics=self.kinematics, start_ready=True)
        self.realtime = bool(realtime)
        self._web_vl1s = web_vl1s_socket
        self._tx_sock: socket.socket | None = None
        self._seq = {"left": 0, "right": 0}
        if self._web_vl1s is not None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.setblocking(False)
            self._tx_sock = sock
            self._publish_web_vl1s()

    def _publish_web_vl1s(self) -> None:
        if self._tx_sock is None or self._web_vl1s is None:
            return
        st = self.twin.get_state()
        for side in ("left", "right"):
            self._seq[side] += 1
            s = st[side]
            q8 = [*list(s["q_rad"]), float(s["j8_rad"])]
            pkt = encode_vl1s_packet(side, self._seq[side], q8, q8)
            with contextlib.suppress(OSError):
                self._tx_sock.sendto(pkt, str(self._web_vl1s))

    def arm_specs(self) -> tuple[ArmSpec, ...]:
        return openarm_arm_specs(self.kinematics)

    def snapshot(self) -> RobotSnapshot:
        st = self.twin.get_state()
        now = time.monotonic()
        return RobotSnapshot(
            robot_id="openarm",
            mode=self.name,
            arms={
                "left": ArmSample(
                    "left",
                    tuple(float(v) for v in st["left"]["q_rad"]),
                    float(st["left"]["gripper_open_frac"]),
                    seq=int(self._seq["left"]),
                    monotonic_s=now,
                ),
                "right": ArmSample(
                    "right",
                    tuple(float(v) for v in st["right"]["q_rad"]),
                    float(st["right"]["gripper_open_frac"]),
                    seq=int(self._seq["right"]),
                    monotonic_s=now,
                ),
            },
            live=True,
            contacts=tuple(st.get("contacts", ())),
        )

    def get_state(self) -> RobotStateSnapshot:
        st = self.twin.get_state()
        return RobotStateSnapshot(
            q_left=st["left"]["q_rad"].copy(),
            q_right=st["right"]["q_rad"].copy(),
            gripper_left=float(st["left"]["gripper_open_frac"]),
            gripper_right=float(st["right"]["gripper_open_frac"]),
            timestamp_s=time.time(),
            backend=self.name,
            live=True,
            contacts=list(st["contacts"]),
        )

    def execute_trajectory(
        self,
        trajectory: PlannedTrajectory,
        stop_event: threading.Event,
        *,
        stop_on_contact_n: float | None = None,
    ) -> ExecutionResult:
        samples = trajectory.samples
        total = len(samples)
        if total == 0:
            return ExecutionResult(True, "OK", 0, 0, 0.0, "empty trajectory")
        t_start = time.monotonic()
        dt = 1.0 / 150.0
        vl1s_accum = 0.0
        for i, sample in enumerate(samples):
            if stop_event.is_set():
                return ExecutionResult(
                    ok=False,
                    reason="ABORTED",
                    executed_samples=i,
                    total_samples=total,
                    duration_s=time.monotonic() - t_start,
                    detail="stopped by operator/agent",
                )
            self.twin.command_side("left", sample.q_left, gripper_open_frac=sample.gripper_left)
            self.twin.command_side("right", sample.q_right, gripper_open_frac=sample.gripper_right)
            self.twin.step(dt)
            if stop_on_contact_n is not None:
                f_peak = self.twin.max_contact_force_n()
                if f_peak >= float(stop_on_contact_n):
                    # Hold current joint state cleanly on contact stop
                    st_now = self.twin.get_state()
                    self.twin.command_side(
                        "left", st_now["left"]["q_rad"], st_now["left"]["gripper_open_frac"]
                    )
                    self.twin.command_side(
                        "right", st_now["right"]["q_rad"], st_now["right"]["gripper_open_frac"]
                    )
                    return ExecutionResult(
                        ok=False,
                        reason="CONTACT_STOP",
                        executed_samples=i,
                        total_samples=total,
                        duration_s=time.monotonic() - t_start,
                        detail=f"Sim contact stop: |F|={f_peak:.2f} N >= {stop_on_contact_n:.2f} N",
                        contact_force_n=f_peak,
                    )
            vl1s_accum += dt
            if vl1s_accum >= 0.01:
                vl1s_accum -= 0.01
                self._publish_web_vl1s()
            if self.realtime:
                target_t = t_start + (i + 1) * dt
                rem = target_t - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)

        for _ in range(12):
            self.twin.step(dt)
        self._publish_web_vl1s()
        return ExecutionResult(
            ok=True,
            reason="OK",
            executed_samples=total,
            total_samples=total,
            duration_s=time.monotonic() - t_start,
            detail=f"sim executed ({len(self.twin.active_contacts())} active contacts)",
        )

    def camera_roles(self) -> tuple[str, ...]:
        return ("overview", "topdown", "agent", "wrist_left", "wrist_right")

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        if role not in self.camera_roles():
            return None
        try:
            rgb = self.twin.render_camera(role, width=640, height=480)
            jpg = _rgb_to_jpeg(rgb)
        except Exception:
            return None
        if not jpg:
            return None
        seq = getattr(self, "_cam_seq", 0) + 1
        self._cam_seq = seq
        return CameraFrame(role=role, jpeg_bytes=jpg, seq=seq, monotonic_s=time.monotonic())

    def close(self) -> None:
        if self._tx_sock is not None:
            try:
                self._tx_sock.close()
            finally:
                self._tx_sock = None
        self.twin.close()


class RealOap1Backend:
    """Live hardware backend driving `openarm_unified_150hz --mode policy-exec`.

    Maintains a continuous 150 Hz OAP1 keepalive/hold stream (so the C++
    100 ms watchdog never faults between skills or on abort/contact-stop),
    verifies live VL1S freshness + sequence monotonicity + start continuity,
    supports optional Real-to-Sim MuJoCo mirror sync, and fails closed if
    `stop_on_contact_n` is requested without an FT sensor source.
    """

    name = "real"

    def __init__(
        self,
        kinematics: OpenArmKinematics | None = None,
        *,
        policy_socket: Path = Path("/run/openarm/openarm-policy.sock"),
        vl1s_socket: Path = Path("/run/openarm/teleop-state.sock"),
        camera_preview_url: str = "http://127.0.0.1:8088",
        ft_reader: Callable[[], tuple[float, float, float] | None] | None = None,
        mirror_twin: MuJoCoSimTwin | None = None,
        fresh_timeout_s: float = 0.5,
        start_tol_rad: float = 0.10,
        loopback=None,
    ) -> None:
        from ..teleoperation.openarm_bimanual_policy import OpenArmBimanualPolicyClient

        self.kinematics = kinematics or OpenArmKinematics()
        self.policy_socket = Path(policy_socket)
        self.vl1s_socket = Path(vl1s_socket)
        self.camera_preview_url = camera_preview_url.rstrip("/")
        self._http_camera_reader = FreshCameraReader(
            HttpCameraReader(
                self.camera_preview_url,
                roles=("agent", "wrist_left", "wrist_right", "left_wrist", "right_wrist"),
                role_aliases={"left_wrist": "wrist_left", "right_wrist": "wrist_right"},
                timeout_s=1.5,
            ),
            max_age_s=0.5,
        )
        self._mirror_cam_seq = 0
        self._ft_reader = ft_reader
        self._mirror_twin = mirror_twin
        self._fresh_timeout_s = float(fresh_timeout_s)
        self._start_tol_rad = float(start_tol_rad)
        self._loopback = loopback
        if loopback is None:
            self._client = OpenArmBimanualPolicyClient(
                self.policy_socket, initial_seq=time.monotonic_ns()
            )
            self._client.__enter__()
        else:
            self._client = loopback

        self._lock = threading.Lock()
        self._tx_lock = threading.Lock()
        self._commands: deque[tuple[int, int, tuple[float, ...], tuple[float, ...], int]] = deque(
            maxlen=300
        )
        self._measured_j8 = {"left": 0.0, "right": 0.0}
        self._stop_bg = threading.Event()
        self._max_side_skew_s = 0.05
        self._ql = self.kinematics.ready_rad["left"].copy()
        self._qr = self.kinematics.ready_rad["right"].copy()
        self._gl = self.kinematics.ready_gripper_open_frac
        self._gr = self.kinematics.ready_gripper_open_frac
        self._last_rx: dict[Side, float] = {"left": 0.0, "right": 0.0}
        self._last_rx_seq: dict[Side, int] = {"left": 0, "right": 0}
        self._hold_active = False
        self._streaming_traj = False
        self._hold_ql = self._ql.copy()
        self._hold_qr = self._qr.copy()
        self._hold_gl = self._gl
        self._hold_gr = self._gr

        self._rx_sock: socket.socket | None = None
        self._bound_vl1s_path: Path | None = None
        self._rx_thread: threading.Thread | None = None
        self._hold_thread: threading.Thread | None = None
        if loopback is None:
            self._start_vl1s_listener()
            self._start_keepalive_thread()
        else:
            loopback.feedback(self)

    def _start_vl1s_listener(self) -> None:
        try:
            self.vl1s_socket.parent.mkdir(parents=True, exist_ok=True)
            if self.vl1s_socket.exists():
                self.vl1s_socket.unlink()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(str(self.vl1s_socket))
            os.chmod(self.vl1s_socket, 0o666)
            sock.settimeout(0.1)
            self._rx_sock = sock
            self._bound_vl1s_path = self.vl1s_socket
        except OSError:
            self._rx_sock = None
            return
        self._rx_thread = threading.Thread(
            target=self._rx_loop, name="openarm-real-vl1s-rx", daemon=True
        )
        self._rx_thread.start()

    def _start_keepalive_thread(self) -> None:
        self._hold_thread = threading.Thread(
            target=self._keepalive_loop, name="openarm-real-oap1-hold", daemon=True
        )
        self._hold_thread.start()

    def _rx_loop(self) -> None:
        assert self._rx_sock is not None
        while not self._stop_bg.is_set():
            try:
                payload = self._rx_sock.recv(512)
            except TimeoutError:
                continue
            except OSError:
                break
            dec = decode_wire_packet(payload, _VL1S_MAGIC)
            if dec is None:
                continue
            side, seq, mono_ns, _leader, follower = dec
            now = time.monotonic()
            acq_s = (mono_ns * 1e-9) if mono_ns > 0 else now
            g_frac = self.kinematics.j8_rad_to_gripper_open_frac(side, follower[7])
            with self._lock:
                if seq <= self._last_rx_seq[side]:
                    continue
                self._last_rx_seq[side] = seq
                self._measured_j8[side] = float(follower[7])
                if side == "left":
                    self._ql = np.asarray(follower[:7], dtype=np.float64)
                    self._gl = g_frac
                else:
                    self._qr = np.asarray(follower[:7], dtype=np.float64)
                    self._gr = g_frac
                self._last_rx[side] = acq_s
                ql_c, qr_c, gl_c, gr_c = self._ql.copy(), self._qr.copy(), self._gl, self._gr
            if self._mirror_twin is not None:
                self._mirror_twin.set_bimanual_state(ql_c, qr_c, gl_c, gr_c)

    def _send_oap1_pair(
        self,
        q_left: np.ndarray,
        g_left: float,
        q_right: np.ndarray,
        g_right: float,
        dq_left: np.ndarray | None = None,
        dq_right: np.ndarray | None = None,
    ) -> None:
        gl_rad = self.kinematics.gripper_open_frac_to_j8_rad("left", g_left)
        gr_rad = self.kinematics.gripper_open_frac_to_j8_rad("right", g_right)
        dql = [0.0] * 8 if dq_left is None else [*list(dq_left), 0.0]
        dqr = [0.0] * 8 if dq_right is None else [*list(dq_right), 0.0]
        with self._tx_lock:
            self._send_locked([*q_left, gl_rad], [*q_right, gr_rad], dql, dqr)

    def _send_locked(
        self, left: list[float], right: list[float], dql: list[float], dqr: list[float]
    ) -> None:
        # Only publish complete, successfully sent pairs. Preserve raw measured J8
        # (the open-fraction conversion can clip a loaded gripper).
        self._client.send_bimanual(left, right, left_dq_rad_s=dql, right_dq_rad_s=dqr)
        with self._lock:
            now = time.monotonic_ns()
            if self._is_live_locked(now * 1e-9):
                measured = (
                    *self._ql,
                    self._measured_j8["left"],
                    *self._qr,
                    self._measured_j8["right"],
                )
                self._commands.append(
                    (
                        now,
                        round(max(self._last_rx.values()) * 1e9),
                        measured,
                        (*left, *right),
                        round(self._last_rx["right"] * 1e9),
                    )
                )

    def command_sample(
        self, target_ns: int, *, after_state_ns: int = -1, after_action_ns: int = -1
    ) -> dict[str, Any]:
        with self._lock:
            samples = tuple(self._commands)
        # Several 150 Hz commands may share one 100 Hz feedback packet. A
        # recorder must advance both streams, even when the nearest send repeats it.
        pair = min(
            (s for s in samples if s[0] > after_action_ns and s[1] > after_state_ns),
            key=lambda s: max(abs(s[0] - target_ns), abs(s[1] - target_ns)),
            default=None,
        )
        if pair is None:
            return {"ok": False, "reason": "NO_OAP1_SAMPLE"}
        ns, state_ns, state, action, *right_ns = pair
        return {
            "ok": True,
            "monotonic_ns": ns,
            "state_ns": state_ns,
            "right_state_ns": right_ns[0] if right_ns else None,
            "state_rad": state,
            "action_rad": action,
        }

    def _keepalive_loop(self) -> None:
        """Keep OAP1 alive at 150 Hz with dq=0 between skills so C++ watchdog stays happy."""
        dt = 1.0 / 150.0
        while not self._stop_bg.is_set():
            t0 = time.monotonic()
            # Serialize hold check + send under _tx_lock so an old hold packet can never
            # interleave after a trajectory thread starts streaming.
            with self._tx_lock:
                send_args = None
                with self._lock:
                    if (
                        self._hold_active
                        and not self._streaming_traj
                        and self._is_live_locked(time.monotonic())
                    ):
                        send_args = (
                            self._hold_ql.copy(),
                            self._hold_gl,
                            self._hold_qr.copy(),
                            self._hold_gr,
                        )
                if send_args is not None and self.policy_socket.exists():
                    gl_rad = self.kinematics.gripper_open_frac_to_j8_rad("left", send_args[1])
                    gr_rad = self.kinematics.gripper_open_frac_to_j8_rad("right", send_args[3])
                    with contextlib.suppress(OSError):
                        self._send_locked(
                            [*list(send_args[0]), gl_rad],
                            [*list(send_args[2]), gr_rad],
                            [0.0] * 8,
                            [0.0] * 8,
                        )
            rem = dt - (time.monotonic() - t0)
            if rem > 0.0:
                time.sleep(rem)

    def _is_live_locked(self, now: float) -> bool:
        age_l = now - self._last_rx["left"]
        age_r = now - self._last_rx["right"]
        return (
            self._last_rx["left"] > 0.0
            and self._last_rx["right"] > 0.0
            and 0.0 <= age_l <= self._fresh_timeout_s
            and 0.0 <= age_r <= self._fresh_timeout_s
            and abs(self._last_rx["left"] - self._last_rx["right"]) <= self._max_side_skew_s
        )

    def arm_specs(self) -> tuple[ArmSpec, ...]:
        return openarm_arm_specs(self.kinematics)

    def snapshot(self) -> RobotSnapshot:
        ft = self._ft_reader() if self._ft_reader is not None else None
        with self._lock:
            live = self._is_live_locked(time.monotonic())
            ql = tuple(float(v) for v in self._ql)
            qr = tuple(float(v) for v in self._qr)
            gl, gr = float(self._gl), float(self._gr)
            seq_l, seq_r = int(self._last_rx_seq["left"]), int(self._last_rx_seq["right"])
            t_l, t_r = float(self._last_rx["left"]), float(self._last_rx["right"])
        return RobotSnapshot(
            robot_id="openarm",
            mode=self.name,
            arms={
                "left": ArmSample("left", ql, gl, seq=seq_l, monotonic_s=t_l),
                "right": ArmSample("right", qr, gr, seq=seq_r, monotonic_s=t_r, ft_wrench_n=ft),
            },
            live=live,
        )

    def get_state(self) -> RobotStateSnapshot:
        ft = self._ft_reader() if self._ft_reader is not None else None
        with self._lock:
            live = self._is_live_locked(time.monotonic())
            return RobotStateSnapshot(
                q_left=self._ql.copy(),
                q_right=self._qr.copy(),
                gripper_left=self._gl,
                gripper_right=self._gr,
                timestamp_s=time.time(),
                backend=self.name,
                live=live,
                ft_wrench_n=ft,
            )

    def held_state(self) -> RobotStateSnapshot:
        """Retain the loaded gripper command and TCP setpoint across insertion strokes."""
        with self._lock:
            now = time.monotonic()
            if not (
                self._hold_active
                and not self._streaming_traj
                and self._is_live_locked(now)
                and self._commands
                and time.monotonic_ns() - self._commands[-1][0] < 50_000_000
            ):
                raise RuntimeError("No fresh held command")
            return RobotStateSnapshot(
                self._hold_ql.copy(),
                self._hold_qr.copy(),
                self._hold_gl,
                self._hold_gr,
                now,
                self.name,
            )

    def holding_start(self, trajectory: PlannedTrajectory) -> bool:
        first = trajectory.samples[0]
        with self._lock:
            return bool(
                self._hold_active
                and not self._streaming_traj
                and self._is_live_locked(time.monotonic())
                and self._commands
                and time.monotonic_ns() - self._commands[-1][0] < 50_000_000
                and np.allclose(self._hold_ql, first.q_left)
                and np.allclose(self._hold_qr, first.q_right)
                and np.isclose(self._hold_gl, first.gripper_left)
                and np.isclose(self._hold_gr, first.gripper_right)
                and np.max(abs(self._ql - first.q_left)) <= self._start_tol_rad
                and np.max(abs(self._qr - first.q_right)) <= self._start_tol_rad
            )

    def _latch_hold_from_measured(self) -> None:
        with self._lock:
            self._hold_ql = self._ql.copy()
            self._hold_qr = self._qr.copy()
            self._hold_gl = self._gl
            self._hold_gr = self._gr
            self._hold_active = True
            self._streaming_traj = False

    def _pause_carry(self, index, total, elapsed):
        # Arm setpoints come from feedback. Leave both already-issued, constant
        # gripper commands intact. Stop requests and faults use their own paths.
        with self._lock:
            self._hold_ql = self._ql.copy()
            self._hold_qr = self._qr.copy()
            self._streaming_traj = False
        return ExecutionResult(
            False, "CARRY_PAUSED", index, total, elapsed, "Measured arm hold with unchanged grasp"
        )

    def execute_route_a(self, stream, stop_event):
        """One owner for both arms. The observer may only submit future fits."""
        from .route_a import BRAKE, DONE, HZ
        from .route_stream import RouteStream

        if not isinstance(stream, RouteStream) or stream.tick != -1:
            raise ValueError("Expected unused Route A stream")
        start = stream.buffer.plan
        left = self.kinematics.ready_rad["left"]
        gl = self.kinematics.ready_gripper_open_frac
        timings = []
        with self._tx_lock, self._lock:
            if self._streaming_traj or not self._is_live_locked(time.monotonic()):
                raise RuntimeError("Busy or stale start")
            if not (
                np.max(abs(self._ql - left)) <= self._start_tol_rad
                and np.max(abs(self._qr - start.q[0])) <= self._start_tol_rad
                and abs(self._gr - start.grip[0]) < 0.05
                and abs(self._gl - gl) < 0.05
            ):
                raise RuntimeError("Route A start mismatch")
            if self._hold_active and (
                max(
                    abs(self._hold_gr - start.grip[0]),
                    abs(self._hold_gl - gl),
                    np.max(abs(self._hold_ql - left)),
                    np.max(abs(self._hold_qr - start.q[0])),
                )
                > 0.01
            ):
                raise RuntimeError("Held pose mismatch")
            self._streaming_traj = True
        t0 = time.perf_counter()
        drift = 0.0
        try:
            for i in range(DONE + BRAKE + 1):
                deadline = t0 + i / HZ + drift
                remaining = deadline - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                begin = time.perf_counter()
                with self._lock:
                    now = time.monotonic()
                    if not self._is_live_locked(now) or now - min(self._last_rx.values()) > 0.05:
                        return {"ok": False, "reason": "NOT_LIVE", "ticks": i}
                overrun = begin - deadline >= 1 / HZ
                if overrun:
                    drift += begin - deadline
                q, v, g, last = stream.read(
                    i, stop_event.is_set(), overrun=overrun and self._loopback is None
                )
                try:
                    self._send_oap1_pair(left, gl, q, g, None, v)
                except OSError as error:
                    return {"ok": False, "reason": "EXEC_ERROR", "detail": str(error), "ticks": i}
                with self._lock:
                    self._hold_ql, self._hold_gl = left.copy(), gl
                    self._hold_qr, self._hold_gr = q.copy(), float(g)
                    self._hold_active = True
                timings.append(((time.perf_counter() - begin) * 1000, (begin - deadline) * 1000))
                if self._loopback is not None:
                    self._loopback.advance(self, i, stream)
                if last:
                    p = stream.buffer.plan
                    return {
                        "ok": not stream.fault and p.status == "entry",
                        "reason": stream.fault or p.reason or "OK",
                        "ticks": i + 1,
                    }
            raise RuntimeError("Invalid route length")
        finally:
            stream.timings = timings
            with self._lock:
                self._streaming_traj = False

    def execute_trajectory(
        self,
        trajectory: PlannedTrajectory,
        stop_event: threading.Event,
        *,
        stop_on_contact_n: float | None = None,
        carry_pause: threading.Event | None = None,
    ) -> ExecutionResult:
        samples = trajectory.samples
        total = len(samples)
        if total == 0:
            return ExecutionResult(True, "OK", 0, 0, 0.0, "empty trajectory")
        if stop_on_contact_n is not None and self._ft_reader is None:
            return ExecutionResult(
                False,
                "FT_UNAVAILABLE",
                0,
                total,
                0.0,
                "stop_on_contact_n requested, but no FT reader is attached to RealOap1Backend.",
            )
        if not self.policy_socket.exists():
            return ExecutionResult(
                False,
                "NOT_LIVE",
                0,
                total,
                0.0,
                f"Policy socket missing ({self.policy_socket}); start 'just policy-bimanual' first.",
            )
        st = self.get_state()
        if not st.live:
            return ExecutionResult(
                False,
                "NOT_LIVE",
                0,
                total,
                0.0,
                f"No fresh VL1S telemetry on {self.vl1s_socket}; refusing blind motion.",
            )

        # Only pause an established constant grip. Never initiate a clamp here.
        if carry_pause is not None and (
            not self.holding_start(trajectory)
            or any(
                (s.gripper_left, s.gripper_right)
                != (samples[0].gripper_left, samples[0].gripper_right)
                for s in samples
            )
        ):
            return ExecutionResult(False, "START_MISMATCH", 0, total, 0.0, "Expected held carry")

        # Verify continuity between measured state and trajectory sample[0]
        s0 = samples[0]
        err_l = float(np.max(np.abs(s0.q_left - st.q_left)))
        err_r = float(np.max(np.abs(s0.q_right - st.q_right)))
        if max(err_l, err_r) > self._start_tol_rad:
            return ExecutionResult(
                False,
                "START_MISMATCH",
                0,
                total,
                0.0,
                f"Trajectory sample[0] diverges from measured joints by {math.degrees(max(err_l, err_r)):.1f} deg",
            )

        with self._lock:
            if self._streaming_traj:
                return ExecutionResult(False, "BUSY", 0, total, 0.0, "Stream active")
            self._streaming_traj = True
            self._hold_active = True

        dt = 1.0 / 150.0
        t_start = time.monotonic()
        try:
            for i, sample in enumerate(samples):
                with self._lock:
                    now = time.monotonic()
                    still_live = self._is_live_locked(now)
                if not still_live:
                    self._latch_hold_from_measured()
                    return ExecutionResult(
                        False,
                        "NOT_LIVE",
                        i,
                        total,
                        now - t_start,
                        "VL1S telemetry dropped mid-trajectory",
                    )
                if stop_event.is_set():
                    self._latch_hold_from_measured()
                    with contextlib.suppress(OSError):
                        self._send_oap1_pair(
                            self._hold_ql, self._hold_gl, self._hold_qr, self._hold_gr
                        )
                    return ExecutionResult(
                        False,
                        "ABORTED",
                        i,
                        total,
                        now - t_start,
                        "aborted by stop request; holding measured pose",
                    )
                if stop_on_contact_n is not None:
                    assert self._ft_reader is not None
                    ft = self._ft_reader()
                    if ft is None or not all(math.isfinite(v) for v in ft):
                        self._latch_hold_from_measured()
                        return ExecutionResult(
                            False,
                            "FT_UNAVAILABLE",
                            i,
                            total,
                            now - t_start,
                            "FT reading dropped while contact-stop guard was armed",
                        )
                    f_mag = math.sqrt(ft[0] ** 2 + ft[1] ** 2 + ft[2] ** 2)
                    if f_mag >= float(stop_on_contact_n):
                        self._latch_hold_from_measured()
                        with contextlib.suppress(OSError):
                            self._send_oap1_pair(
                                self._hold_ql, self._hold_gl, self._hold_qr, self._hold_gr
                            )
                        return ExecutionResult(
                            False,
                            "CONTACT_STOP",
                            i,
                            total,
                            now - t_start,
                            f"FT contact stop: |F|={f_mag:.2f} N >= {stop_on_contact_n:.2f} N",
                            contact_force_n=f_mag,
                        )
                if carry_pause is not None and carry_pause.is_set():
                    return self._pause_carry(i, total, now - t_start)
                try:
                    self._send_oap1_pair(
                        sample.q_left,
                        sample.gripper_left,
                        sample.q_right,
                        sample.gripper_right,
                        sample.dq_left,
                        sample.dq_right,
                    )
                except OSError as exc:
                    self._latch_hold_from_measured()
                    return ExecutionResult(
                        False,
                        "EXEC_ERROR",
                        i,
                        total,
                        time.monotonic() - t_start,
                        f"OAP1 send failed: {exc}",
                    )
                rem = (t_start + (i + 1) * dt) - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)

            # Keep trajectory ownership through settling so STOP/telemetry drop aborts cleanly.
            last = samples[-1]
            for settle_idx in range(9):
                with self._lock:
                    now = time.monotonic()
                    still_live = self._is_live_locked(now)
                if not still_live:
                    self._latch_hold_from_measured()
                    return ExecutionResult(
                        False,
                        "NOT_LIVE",
                        total,
                        total,
                        now - t_start,
                        "VL1S telemetry dropped during settle",
                    )
                if stop_event.is_set():
                    self._latch_hold_from_measured()
                    with contextlib.suppress(OSError):
                        self._send_oap1_pair(
                            self._hold_ql, self._hold_gl, self._hold_qr, self._hold_gr
                        )
                    return ExecutionResult(
                        False,
                        "ABORTED",
                        total,
                        total,
                        now - t_start,
                        f"aborted during settle step {settle_idx}; holding measured pose",
                    )
                if carry_pause is not None and carry_pause.is_set():
                    return self._pause_carry(total, total, now - t_start)
                with contextlib.suppress(OSError):
                    self._send_oap1_pair(
                        last.q_left, last.gripper_left, last.q_right, last.gripper_right
                    )
                time.sleep(dt)
            with self._lock:
                self._hold_ql = last.q_left.copy()
                self._hold_qr = last.q_right.copy()
                self._hold_gl = float(last.gripper_left)
                self._hold_gr = float(last.gripper_right)
                self._streaming_traj = False
            return ExecutionResult(
                True,
                "OK",
                total,
                total,
                time.monotonic() - t_start,
                "150 Hz OAP1 trajectory complete (settled & holding pose)",
            )
        finally:
            with self._lock:
                self._streaming_traj = False

    def camera_roles(self) -> tuple[str, ...]:
        base = self._http_camera_reader.camera_roles()
        if self._mirror_twin is not None:
            return (*base, "overview", "topdown")
        return base

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        if role in ("overview", "topdown") and self._mirror_twin is not None:
            try:
                jpg = _rgb_to_jpeg(self._mirror_twin.render_camera(role, width=640, height=480))
            except Exception:
                return None
            if not jpg:
                return None
            self._mirror_cam_seq += 1
            return CameraFrame(
                role=role,
                jpeg_bytes=jpg,
                seq=self._mirror_cam_seq,
                monotonic_s=time.monotonic(),
            )
        return self._http_camera_reader.latest_jpeg(role)

    def close(self) -> None:
        self._stop_bg.set()
        if self._hold_thread is not None:
            self._hold_thread.join(timeout=1.0)
        if self._rx_sock is not None:
            try:
                self._rx_sock.close()
            finally:
                self._rx_sock = None
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=1.0)
        if self._bound_vl1s_path is not None:
            self._bound_vl1s_path.unlink(missing_ok=True)
            self._bound_vl1s_path = None
        self._client.close()
        if self._mirror_twin is not None:
            self._mirror_twin.close()
