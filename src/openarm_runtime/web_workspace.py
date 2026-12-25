"""OpenArm OSS Web Workspace powered by ``embodied_ops.workspace``.

Exposes OpenArm's 150 Hz VL1S telemetry, Real2Sim 3D digital twin + mink QP-IK
collision checker, camera preview MJPEG proxy, and Skill Server proxy through
the unified ``embodied_ops.workspace`` aiohttp shell and packaged React 19 UI.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.client
import json
import math
import os
import select
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlsplit

from aiohttp import web
from embodied_ops import CollectionTaskLibrary
from embodied_ops.operator_panel import CapabilityUnavailable, OperatorPanelApplication
from embodied_ops.operator_panel.contracts import PanelAdapter
from embodied_ops.workspace import (
    CameraDescriptor,
    CatalogTaskLibraryProvider,
    LocalWorkflowProvider,
    WorkspaceCapabilities,
    WorkspaceConfig,
    create_workspace_app,
    probe_http_json,
)
from embodied_ops.workspace.auth import AuthPolicy, NoAuth, PasswordCookieAuth, require_same_origin

from .collection.export_queue import create_idle_export_worker, export_overview_for_repo
from .eval_dashboard import Conflict, Console, mount_eval_dashboard
from .teleoperation.openarm_oss import request_ready_position

DEFAULT_WEB_VL1S_SOCKET = Path(
    os.environ.get("OPENARM_WEB_VL1S_SOCKET", "/tmp/openarm-teleop-web.sock")
)
DEFAULT_RUNTIME_ALERT_PATH = Path(
    os.environ.get("OPENARM_RUNTIME_ALERT_PATH", "/run/openarm/runtime_alert.json")
)
DEFAULT_LAST_POSE_PATH = Path(
    os.environ.get("OPENARM_LAST_POSE_PATH", "/run/openarm/last_pose.json")
)
DEFAULT_SKILL_SERVER_URL = os.environ.get("OPENARM_SKILL_SERVER_URL", "http://127.0.0.1:8780")
DEFAULT_WEB_AUTH_DIR = os.environ.get("OPENARM_WEB_AUTH_DIR", "")
DEFAULT_EXTRA_STATIC_DIR = Path(__file__).with_name("web_assets")
DEFAULT_TELEOP_LOG_DIR = Path(
    os.environ.get(
        "OPENARM_TELEOP_LOG_DIR",
        str(Path(__file__).resolve().parents[2] / "logs" / "teleop"),
    )
)

_VL1S_STRUCT = struct.Struct("<4sHBBQQ8d8d")
_VL1S_MAGIC = b"VL1S"
_SIDE_BY_CODE = {0: "left", 1: "right"}
_JOINT_NAMES = ("J1", "J2", "J3", "J4", "J5", "J6", "J7")
_FRESH_TIMEOUT_S = 0.6
_SIGNAL_PERIOD_S = 0.05  # 20 Hz plot sampling
_SIGNAL_HISTORY = 2400  # 2 minutes at 20 Hz
_FLIGHT_PERIOD_S = 0.02  # 50 Hz persistent disk flight recorder
_FLIGHT_IDLE_SPLIT_S = 3.0  # start new session file after >3s idle
_FLIGHT_MAX_SESSIONS = 30


def _parse_url_host_port(url: str) -> tuple[str, int]:
    parsed = urlsplit(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, int(port)


@dataclass
class _SideTelemetry:
    last_rx_mono: float = 0.0
    source_ns: int = 0
    last_seq: int = 0
    packet_count: int = 0
    leader_deg: list[float] = field(default_factory=lambda: [0.0] * 8)
    follower_deg: list[float] = field(default_factory=lambda: [0.0] * 8)
    follower_rad: list[float] = field(default_factory=lambda: [0.0] * 8)
    rx_times: deque[float] = field(default_factory=lambda: deque(maxlen=150))


class Vl1sTelemetryHub:
    """Passive, read-only Unix DGRAM observer for OpenArm OSS 100 Hz VL1S frames."""

    def __init__(
        self,
        socket_path: Path = DEFAULT_WEB_VL1S_SOCKET,
        *,
        log_dir: Path | None = DEFAULT_TELEOP_LOG_DIR,
    ) -> None:
        self._path = Path(socket_path)
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket: socket.socket | None = None
        self._bind_error: str | None = None
        self._started_mono = time.monotonic()
        self._sides: dict[str, _SideTelemetry] = {
            "left": _SideTelemetry(),
            "right": _SideTelemetry(),
        }
        self._signals: deque[dict[str, Any]] = deque(maxlen=_SIGNAL_HISTORY)
        self._signal_seq = 0
        self._last_signal_mono = 0.0
        self._flight_fp: TextIO | None = None
        self._flight_path: Path | None = None
        self._flight_started_mono = 0.0
        self._last_flight_mono = 0.0
        self._flight_lines = 0

    @property
    def socket_path(self) -> Path:
        return self._path

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if self._path.exists():
                self._path.unlink()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(str(self._path))
            os.chmod(self._path, 0o666)
            sock.setblocking(False)
            self._socket = sock
            self._bind_error = None
        except OSError as exc:
            self._bind_error = str(exc)
            self._socket = None
            return
        self._thread = threading.Thread(
            target=self._serve_loop,
            name="openarm-web-vl1s-observer",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._socket is not None:
            with contextlib.suppress(OSError):
                self._socket.close()
            self._socket = None
        with contextlib.suppress(OSError):
            if self._path.exists():
                self._path.unlink()
        with self._lock:
            self._close_flight_log_locked()

    def _open_flight_log_locked(self, now: float) -> None:
        if self._log_dir is None or self._flight_fp is not None:
            return
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = self._log_dir / f"teleop-{stamp}.jsonl"
            fp = path.open("a", encoding="utf-8")
            self._flight_fp = fp
            self._flight_path = path
            self._flight_started_mono = now
            self._flight_lines = 0
            latest = self._log_dir / "latest.jsonl"
            tmp_link = self._log_dir / f".latest-{os.getpid()}.tmp"
            with contextlib.suppress(OSError):
                tmp_link.unlink()
            with contextlib.suppress(OSError):
                tmp_link.symlink_to(path.name)
                tmp_link.replace(latest)
            existing = sorted(self._log_dir.glob("teleop-*.jsonl"))
            for old in existing[:-_FLIGHT_MAX_SESSIONS]:
                with contextlib.suppress(OSError):
                    old.unlink()
        except OSError:
            self._flight_fp = None
            self._flight_path = None

    def _close_flight_log_locked(self) -> None:
        fp = self._flight_fp
        self._flight_fp = None
        if fp is not None:
            with contextlib.suppress(OSError):
                fp.flush()
                fp.close()

    def _record_flight_locked(self, now: float, sample: dict[str, Any]) -> None:
        if self._log_dir is None:
            return
        if self._flight_fp is not None and (now - self._last_flight_mono) > _FLIGHT_IDLE_SPLIT_S:
            self._close_flight_log_locked()
        if self._flight_fp is None:
            self._open_flight_log_locked(now)
        fp = self._flight_fp
        if fp is None:
            return
        try:
            row = {
                "t": round(now - self._flight_started_mono, 4),
                "wall": round(time.time(), 3),
                **sample,
            }
            fp.write(json.dumps(row, separators=(",", ":")) + "\n")
            self._flight_lines += 1
            if self._flight_lines % 50 == 0:
                fp.flush()
        except OSError:
            self._close_flight_log_locked()

    def ingest_packet(self, data: bytes, *, now_mono: float | None = None) -> bool:
        if len(data) != _VL1S_STRUCT.size:
            return False
        unpacked = _VL1S_STRUCT.unpack(data)
        magic, version, side_code = unpacked[0], unpacked[1], unpacked[2]
        if magic != _VL1S_MAGIC or version != 1 or side_code not in _SIDE_BY_CODE:
            return False
        seq = int(unpacked[4])
        leader_rad = unpacked[6:14]
        follower_rad = unpacked[14:22]
        if not all(math.isfinite(v) for v in (*leader_rad, *follower_rad)):
            return False
        side = _SIDE_BY_CODE[side_code]
        now = time.monotonic() if now_mono is None else now_mono
        leader_deg = [round(math.degrees(v), 3) for v in leader_rad]
        follower_deg = [round(math.degrees(v), 3) for v in follower_rad]
        with self._lock:
            st = self._sides[side]
            st.last_rx_mono = now
            st.source_ns = int(unpacked[5])
            st.last_seq = seq
            st.packet_count += 1
            st.leader_deg = leader_deg
            st.follower_deg = follower_deg
            st.follower_rad = [float(v) for v in follower_rad]
            st.rx_times.append(now)
            left_st = self._sides["left"]
            right_st = self._sides["right"]
            left_live = (
                left_st.packet_count > 0 and (now - left_st.last_rx_mono) <= _FRESH_TIMEOUT_S
            )
            right_live = (
                right_st.packet_count > 0 and (now - right_st.last_rx_mono) <= _FRESH_TIMEOUT_S
            )
            if now - self._last_flight_mono >= _FLIGHT_PERIOD_S:
                self._record_flight_locked(
                    now,
                    {
                        "left_leader": list(left_st.leader_deg[:7]) if left_live else None,
                        "left_follower": list(left_st.follower_deg[:7]) if left_live else None,
                        "right_leader": list(right_st.leader_deg[:7]) if right_live else None,
                        "right_follower": list(right_st.follower_deg[:7]) if right_live else None,
                        "left_gripper": [left_st.leader_deg[7], left_st.follower_deg[7]]
                        if left_live
                        else None,
                        "right_gripper": [right_st.leader_deg[7], right_st.follower_deg[7]]
                        if right_live
                        else None,
                    },
                )
                self._last_flight_mono = now
            if now - self._last_signal_mono >= _SIGNAL_PERIOD_S:
                self._last_signal_mono = now
                self._signal_seq += 1
                self._signals.append(
                    {
                        "seq": self._signal_seq,
                        "t": round(now - self._started_mono, 3),
                        "left_leader": list(left_st.leader_deg[:7]) if left_live else None,
                        "left_follower": list(left_st.follower_deg[:7]) if left_live else None,
                        "right_leader": list(right_st.leader_deg[:7]) if right_live else None,
                        "right_follower": list(right_st.follower_deg[:7]) if right_live else None,
                        "left_gripper": [left_st.leader_deg[7], left_st.follower_deg[7]]
                        if left_live
                        else None,
                        "right_gripper": [right_st.leader_deg[7], right_st.follower_deg[7]]
                        if right_live
                        else None,
                    }
                )
        return True

    def latest_follower_rad(self) -> tuple[tuple[list[float], bool], tuple[list[float], bool]]:
        now = time.monotonic()
        with self._lock:
            left_st = self._sides["left"]
            right_st = self._sides["right"]
            left_live = (
                left_st.packet_count > 0 and (now - left_st.last_rx_mono) <= _FRESH_TIMEOUT_S
            )
            right_live = (
                right_st.packet_count > 0 and (now - right_st.last_rx_mono) <= _FRESH_TIMEOUT_S
            )
            return (
                (list(left_st.follower_rad), left_live),
                (list(right_st.follower_rad), right_live),
            )

    def _serve_loop(self) -> None:
        sock = self._socket
        if sock is None:
            return
        while not self._stop.is_set():
            ready, _, _ = select.select([sock], [], [], 0.2)
            if not ready:
                now = time.monotonic()
                with self._lock:
                    if (
                        self._flight_fp is not None
                        and (now - self._last_flight_mono) > _FLIGHT_IDLE_SPLIT_S
                    ):
                        self._close_flight_log_locked()
                continue
            for _ in range(64):
                try:
                    data = sock.recv(512)
                except BlockingIOError:
                    break
                except OSError:
                    return
                self.ingest_packet(data)

    def require_fresh(self, sides: tuple[str, ...], max_age_s: float) -> None:
        with self._lock:
            now = time.monotonic_ns()
            for side in sides:
                if not 0 <= now - self._sides[side].source_ns <= max_age_s * 1e9:
                    raise RuntimeError(f"Waiting for fresh {side} teleoperation feedback")

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            sides_out: dict[str, Any] = {}
            for name, st in self._sides.items():
                age_s = (now - st.last_rx_mono) if st.packet_count > 0 else None
                online = age_s is not None and age_s <= _FRESH_TIMEOUT_S
                hz = 0.0
                if online and len(st.rx_times) >= 2:
                    span = st.rx_times[-1] - st.rx_times[0]
                    if span > 0.01:
                        hz = round((len(st.rx_times) - 1) / span, 1)
                errors = (
                    [round(st.follower_deg[i] - st.leader_deg[i], 2) for i in range(8)]
                    if online
                    else None
                )
                arm_rms = (
                    round(math.sqrt(sum(e * e for e in errors[:7]) / 7.0), 2)
                    if errors is not None
                    else None
                )
                sides_out[name] = {
                    "online": online,
                    "rate_hz": hz,
                    "age_ms": round(age_s * 1000.0, 1) if age_s is not None else None,
                    "packets": st.packet_count,
                    "leader_deg": list(st.leader_deg) if online else None,
                    "follower_deg": list(st.follower_deg) if online else None,
                    "error_deg": errors,
                    "arm_rms_deg": arm_rms,
                }
            return {
                "socket_path": str(self._path),
                "bind_error": self._bind_error,
                "robot_live": sides_out["left"]["online"] or sides_out["right"]["online"],
                "devices": {
                    "left_leader": sides_out["left"]["online"],
                    "left_follower": sides_out["left"]["online"],
                    "right_leader": sides_out["right"]["online"],
                    "right_follower": sides_out["right"]["online"],
                },
                "sides": sides_out,
            }

    def signals_after(self, after: int) -> dict[str, Any]:
        with self._lock:
            items = [s for s in self._signals if s["seq"] > after]
            oldest = self._signals[0]["seq"] if self._signals else 0
            latest = self._signal_seq
        return {
            "joints": list(_JOINT_NAMES),
            "oldest": oldest,
            "latest": latest,
            "samples": items,
        }


class _SkillServerProxy:
    """Lightweight health monitor, state poller, and action forwarder to Skill Server."""

    def __init__(self, url: str = DEFAULT_SKILL_SERVER_URL) -> None:
        self.url = url.rstrip("/")
        self._host, self._port = _parse_url_host_port(self.url)
        self._lock = threading.Lock()
        self._last_check_mono = 0.0
        self._cached_status: dict[str, Any] = {
            "online": False,
            "url": self.url,
            "backend": None,
            "live": False,
            "busy": False,
            "error": "not probed yet",
        }
        self._last_state_mono = 0.0
        self._cached_state: dict[str, Any] | None = None

    def _get_json(self, path: str, *, timeout_s: float = 0.35) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout_s)
        try:
            conn.request("GET", path, headers={"Cache-Control": "no-store"})
            resp = conn.getresponse()
            raw = resp.read(256 * 1024)
            data = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, data if isinstance(data, dict) else {}
        finally:
            conn.close()

    def _post_json(
        self, path: str, payload: dict[str, Any], *, timeout_s: float = 15.0
    ) -> tuple[int, dict[str, Any]]:
        body = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout_s)
        try:
            conn.request(
                "POST",
                path,
                body=body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
            )
            resp = conn.getresponse()
            raw = resp.read(512 * 1024)
            data = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, data if isinstance(data, dict) else {}
        finally:
            conn.close()

    def status(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_check_mono) < 1.0:
                return dict(self._cached_status)
        data = probe_http_json(f"{self.url}/health", timeout_s=0.35)
        if data is not None and bool(data.get("ok")):
            gate = data.get("gate") if isinstance(data.get("gate"), dict) else {}
            result = {
                "online": True,
                "url": self.url,
                "backend": data.get("backend"),
                "live": bool(data.get("live", False)),
                "busy": bool(gate.get("busy", data.get("busy", False))),
                "error": None,
            }
        else:
            result = {
                "online": False,
                "url": self.url,
                "backend": None,
                "live": False,
                "busy": False,
                "error": "Skill server offline",
            }
        with self._lock:
            self._last_check_mono = now
            self._cached_status = result
            if not result["online"]:
                self._cached_state = None
        return dict(result)

    def fetch_state(self) -> dict[str, Any] | None:
        st = self.status()
        if not st["online"]:
            return None
        now = time.monotonic()
        with self._lock:
            if self._cached_state is not None and (now - self._last_state_mono) < 0.2:
                return dict(self._cached_state)
        try:
            code, data = self._get_json("/api/state", timeout_s=0.45)
            if code == 200 and data.get("ok"):
                with self._lock:
                    self._last_state_mono = now
                    self._cached_state = data
                return dict(data)
        except Exception:
            pass
        return None


class _DigitalTwinManager:
    """Real2Sim FK/IK + collision clearance engine powering the WebGL 3D viewport."""

    def __init__(self, last_pose_path: Path = DEFAULT_LAST_POSE_PATH) -> None:
        self._lock = threading.Lock()
        self._kin: Any = None
        self._checker: Any = None
        self._init_error: str | None = None
        self._last_pose_path = Path(last_pose_path)
        self._last_pose_mtime = 0.0
        self._last_q_left: list[float] | None = None
        self._last_q_right: list[float] | None = None
        self._last_g_left: float = 0.5
        self._last_g_right: float = 0.5
        try:
            from .control.collision import SceneCollisionChecker
            from .control.openarm_model import OpenArmKinematics

            self._kin = OpenArmKinematics()
            self._checker = SceneCollisionChecker(kinematics=self._kin)
        except Exception as exc:
            self._init_error = str(exc)

    def _refresh_saved_pose(self) -> None:
        kin = self._kin
        if kin is None:
            return
        try:
            st = self._last_pose_path.stat()
            if st.st_mtime <= self._last_pose_mtime:
                return
            data = json.loads(self._last_pose_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                l_rad = data.get("left_rad")
                r_rad = data.get("right_rad")
                if isinstance(l_rad, list) and len(l_rad) >= 8:
                    self._last_q_left = [float(v) for v in l_rad[:7]]
                    self._last_g_left = float(
                        kin.j8_rad_to_gripper_open_frac("left", float(l_rad[7]))
                    )
                if isinstance(r_rad, list) and len(r_rad) >= 8:
                    self._last_q_right = [float(v) for v in r_rad[:7]]
                    self._last_g_right = float(
                        kin.j8_rad_to_gripper_open_frac("right", float(r_rad[7]))
                    )
                self._last_pose_mtime = st.st_mtime
        except (OSError, ValueError, TypeError):
            pass

    def _resolve_bimanual_pose(
        self,
        hub: Vl1sTelemetryHub,
        skill_proxy: _SkillServerProxy,
    ) -> tuple[list[float], list[float], float, float, str]:
        (left_rad, left_live), (right_rad, right_live) = hub.latest_follower_rad()
        kin = self._kin
        self._refresh_saved_pose()

        fallback_l = (
            list(self._last_q_left)
            if self._last_q_left is not None
            else [float(v) for v in kin.park_rad["left"]]
        )
        fallback_r = (
            list(self._last_q_right)
            if self._last_q_right is not None
            else [float(v) for v in kin.park_rad["right"]]
        )

        if left_live or right_live:
            q_left = list(left_rad[:7]) if left_live else fallback_l
            g_left = (
                float(kin.j8_rad_to_gripper_open_frac("left", left_rad[7]))
                if left_live
                else self._last_g_left
            )
            q_right = list(right_rad[:7]) if right_live else fallback_r
            g_right = (
                float(kin.j8_rad_to_gripper_open_frac("right", right_rad[7]))
                if right_live
                else self._last_g_right
            )
            self._last_q_left = list(q_left)
            self._last_q_right = list(q_right)
            self._last_g_left = g_left
            self._last_g_right = g_right
            source = "live_bimanual" if (left_live and right_live) else "live_partial"
            return q_left, q_right, g_left, g_right, source

        skill_state = skill_proxy.fetch_state()
        if skill_state is not None and "left" in skill_state and "right" in skill_state:
            q_left = [float(v) for v in skill_state["left"]["q_rad"][:7]]
            g_left = float(skill_state["left"].get("gripper_open_frac", 0.5))
            q_right = [float(v) for v in skill_state["right"]["q_rad"][:7]]
            g_right = float(skill_state["right"].get("gripper_open_frac", 0.5))
            backend = str(skill_state.get("backend") or "sim")
            return q_left, q_right, g_left, g_right, f"skill_{backend}"

        if self._last_q_left is not None or self._last_q_right is not None:
            return fallback_l, fallback_r, self._last_g_left, self._last_g_right, "last_real_pose"

        return (
            [float(v) for v in kin.park_rad["left"]],
            [float(v) for v in kin.park_rad["right"]],
            0.25,
            0.25,
            "park_idle",
        )

    def _clearance_dict(self, q_left: list[float], q_right: list[float]) -> dict[str, Any]:
        col = self._checker.check_state(q_left, q_right)
        return {
            "collision": bool(col.collision),
            "reason": str(col.reason),
            "min_desk_clearance_mm": round(float(col.min_desk_clearance_m) * 1000.0, 1),
            "min_self_clearance_mm": round(float(col.min_self_clearance_m) * 1000.0, 1),
        }

    def _tcp_dict(self, side: str, q_rad: list[float]) -> dict[str, Any]:
        pose = self._kin.forward_kinematics(side, q_rad)
        return {
            "position": [round(float(v), 5) for v in pose.position],
            "quat_wxyz": [round(float(v), 5) for v in pose.quat_wxyz],
        }

    def _link_poses_dict(
        self,
        q_left: list[float],
        q_right: list[float],
        g_left: float,
        g_right: float,
    ) -> dict[str, list[float]]:
        """World-frame [x, y, z, qw, qx, qy, qz] for every GLB link node."""
        out: dict[str, list[float]] = {"xarm_body_link0": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]}
        for side, q_rad, g_open in (("left", q_left, g_left), ("right", q_right, g_right)):
            poses = self._kin.forward_kinematics_all(side, q_rad)
            for name, pose in poses.items():
                if name.endswith("_tcp"):
                    continue
                qw, qx, qy, qz = pose.quat_wxyz
                out[name] = [
                    round(float(pose.position[0]), 5),
                    round(float(pose.position[1]), 5),
                    round(float(pose.position[2]), 5),
                    round(float(qw), 5),
                    round(float(qx), 5),
                    round(float(qy), 5),
                    round(float(qz), 5),
                ]
            hand = poses.get(f"xarm_{side}_hand")
            if hand is not None:
                half_w = 0.0425 * max(0.0, min(1.0, float(g_open)))
                qw, qx, qy, qz = hand.quat_wxyz
                for finger, sign in (("left_finger", 1.0), ("right_finger", -1.0)):
                    offset = hand.rotation @ [0.0, sign * half_w, 0.06]
                    p = hand.position + offset
                    out[f"xarm_{side}_{finger}"] = [
                        round(float(p[0]), 5),
                        round(float(p[1]), 5),
                        round(float(p[2]), 5),
                        round(float(qw), 5),
                        round(float(qx), 5),
                        round(float(qy), 5),
                        round(float(qz), 5),
                    ]
        return out

    def evaluate(self, hub: Vl1sTelemetryHub, skill_proxy: _SkillServerProxy) -> dict[str, Any]:
        if self._kin is None or self._checker is None:
            return {
                "available": False,
                "pose_source": "unavailable",
                "collision": False,
                "reason": "UNAVAILABLE",
                "min_desk_clearance_mm": None,
                "min_self_clearance_mm": None,
                "ik_backend": None,
                "error": self._init_error,
            }
        q_left, q_right, g_left, g_right, source = self._resolve_bimanual_pose(hub, skill_proxy)
        clr = self._clearance_dict(q_left, q_right)
        kin = self._kin
        limits_deg = {}
        for side in ("left", "right"):
            lo, hi = kin.joint_limits(side)
            limits_deg[side] = {
                "min": [round(math.degrees(float(v)), 1) for v in lo],
                "max": [round(math.degrees(float(v)), 1) for v in hi],
            }
        joint_labels = [f"J{i + 1}" for i in range(7)]
        return {
            "available": True,
            "pose_source": source,
            **clr,
            "ik_backend": str(kin.ik_backend),
            "camera_position": [1.05, 0.85, 0.95],
            "camera_target": [0.15, 0.42, 0.0],
            "arms": {
                "left": {
                    "label": "Left",
                    "joints": joint_labels,
                    "q_rad": [round(float(v), 5) for v in q_left],
                    "limits_deg": limits_deg["left"],
                    "gripper_open_frac": round(float(g_left), 4),
                    "tcp": self._tcp_dict("left", q_left),
                    "move_skill": "move_joints",
                    "move_arg_key": "q_rad",
                    "include_side": True,
                },
                "right": {
                    "label": "Right",
                    "joints": joint_labels,
                    "q_rad": [round(float(v), 5) for v in q_right],
                    "limits_deg": limits_deg["right"],
                    "gripper_open_frac": round(float(g_right), 4),
                    "tcp": self._tcp_dict("right", q_right),
                    "move_skill": "move_joints",
                    "move_arg_key": "q_rad",
                    "include_side": True,
                },
            },
            "link_poses": self._link_poses_dict(q_left, q_right, g_left, g_right),
            "error": None,
        }

    def solve_ik(
        self,
        hub: Vl1sTelemetryHub,
        skill_proxy: _SkillServerProxy,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self._kin is None or self._checker is None:
            raise RuntimeError(self._init_error or "Kinematics engine unavailable")
        from .control.openarm_model import PoseSE3

        side = str(payload.get("arm") or payload.get("side") or "").strip().lower()
        if side not in ("left", "right"):
            raise ValueError("arm must be 'left' or 'right'")
        pos = payload.get("position")
        if not isinstance(pos, list) or len(pos) != 3:
            raise ValueError("position must be [x, y, z]")
        q_left_cur, q_right_cur, gl, gr, _src = self._resolve_bimanual_pose(hub, skill_proxy)
        default_seed = q_left_cur if side == "left" else q_right_cur
        default_other = q_right_cur if side == "left" else q_left_cur

        seed = payload.get("seed_q_rad") or default_seed
        other = payload.get("other_q_rad") or default_other
        if len(seed) != 7 or len(other) != 7:
            raise ValueError("seed_q_rad and other_q_rad must have 7 values")

        quat_wxyz = payload.get("quat_wxyz")
        position_only = bool(payload.get("position_only", False))
        if isinstance(quat_wxyz, list) and len(quat_wxyz) == 4:
            target = PoseSE3.from_pos_quat(pos, quat_wxyz)
        else:
            cur_tcp = self._kin.forward_kinematics(side, seed)
            target = PoseSE3.from_pos_quat(pos, cur_tcp.quat_wxyz)

        with self._lock:
            res = self._kin.solve_ik(
                side,
                target,
                q_init=seed,
                q_other=other,
                position_only=position_only,
                avoid_collisions=True,
                restarts=2,
            )
            q_sol = [float(v) for v in res.q_rad]
            q_l = q_sol if side == "left" else [float(v) for v in other]
            q_r = [float(v) for v in other] if side == "left" else q_sol
            clr = self._clearance_dict(q_l, q_r)
            tcp_sol = self._tcp_dict(side, q_sol)
            link_poses = self._link_poses_dict(q_l, q_r, gl, gr)

        return {
            "ok": bool(res.success and not clr["collision"]),
            "converged": bool(res.success),
            "arm": side,
            "q_rad": [round(v, 5) for v in q_sol],
            "tcp": tcp_sol,
            "pos_err_mm": round(float(res.pos_error_m) * 1000.0, 2),
            "rot_err_deg": round(math.degrees(float(res.rot_error_rad)), 2),
            "clearance": clr,
            "link_poses": link_poses,
        }

    def check_fk(
        self,
        hub: Vl1sTelemetryHub,
        skill_proxy: _SkillServerProxy,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self._kin is None or self._checker is None:
            raise RuntimeError(self._init_error or "Kinematics engine unavailable")
        q_left_cur, q_right_cur, gl, gr, _src = self._resolve_bimanual_pose(hub, skill_proxy)
        arms_in = payload.get("arms") if isinstance(payload.get("arms"), dict) else {}
        q_l = [float(v) for v in (arms_in.get("left") or payload.get("q_left_rad") or q_left_cur)]
        q_r = [
            float(v) for v in (arms_in.get("right") or payload.get("q_right_rad") or q_right_cur)
        ]
        if len(q_l) != 7 or len(q_r) != 7:
            raise ValueError("left and right joint vectors must have 7 values")
        return {
            "ok": True,
            "arms": {
                "left": {"tcp": self._tcp_dict("left", q_l)},
                "right": {"tcp": self._tcp_dict("right", q_r)},
            },
            "clearance": self._clearance_dict(q_l, q_r),
            "link_poses": self._link_poses_dict(q_l, q_r, gl, gr),
        }


def _read_runtime_alert(path: Path = DEFAULT_RUNTIME_ALERT_PATH) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("active"):
            return data
    except (OSError, ValueError):
        pass
    return None


def _clear_runtime_alert(path: Path = DEFAULT_RUNTIME_ALERT_PATH) -> None:
    try:
        if path.exists():
            path.unlink()
    except PermissionError:
        subprocess.run(["sudo", "-n", "rm", "-f", str(path)], check=False, capture_output=True)
    except OSError:
        pass


def _build_state_payload(
    app: OperatorPanelApplication,
    hub: Vl1sTelemetryHub,
    *,
    camera_health_fn: Any,
    twin_mgr: _DigitalTwinManager,
    skill_proxy: _SkillServerProxy,
    ft_enabled: bool = True,
    alert_path: Path = DEFAULT_RUNTIME_ALERT_PATH,
) -> dict[str, Any]:
    teleop = hub.snapshot()
    workflow = app.workflow.snapshot()
    skill_state = skill_proxy.status()
    twin_state = twin_mgr.evaluate(hub, skill_proxy)
    alert = _read_runtime_alert(alert_path)
    try:
        cam_health = camera_health_fn()
    except Exception as exc:
        cam_health = {"available": False, "ok": False, "reason": str(exc), "streams": {}}

    streams = cam_health.get("streams") or {}
    cameras_out: dict[str, Any] = {}
    for role, info in streams.items():
        ready = bool(info.get("ready"))
        fresh = bool(info.get("fresh"))
        cameras_out[role] = {
            "live": ready and fresh,
            "online": ready,
            "preview_fps": info.get("preview_fps"),
            "age_s": info.get("age_s"),
            "error": info.get("error"),
        }

    desk_mm = twin_state.get("min_desk_clearance_mm")
    self_mm = twin_state.get("min_self_clearance_mm")
    diagnostics = [
        {
            "name": "OpenArm OSS Backend",
            "level": 0 if teleop["robot_live"] else 1,
            "message": (
                "150 Hz VL1S active"
                if teleop["robot_live"]
                else "Idle (click Operations -> Teleop or run `just teleop`)"
            ),
            "values": {
                "teleop_backend": "OpenArm OSS 150 Hz",
                "right_ft_comp": (
                    "ON (340 g payload)" if ft_enabled else "OFF (ft_sensor.enabled = false)"
                ),
                "left_rate": f"{teleop['sides']['left']['rate_hz']} Hz"
                if teleop["sides"]["left"]["online"]
                else "idle",
                "right_rate": f"{teleop['sides']['right']['rate_hz']} Hz"
                if teleop["sides"]["right"]["online"]
                else "idle",
            },
        },
        {
            "name": "3D Twin & Skill Server",
            "level": 2 if twin_state["collision"] else (0 if skill_state["online"] else 1),
            "message": (
                f"COLLISION: {twin_state['reason']}"
                if twin_state["collision"]
                else (
                    f"Skill online ({skill_state['backend']})"
                    if skill_state["online"]
                    else "Clear · Skill Server offline"
                )
            ),
            "values": {
                "pose_source": str(twin_state["pose_source"]),
                "desk_clearance": f"{desk_mm:.1f} mm" if desk_mm is not None else "n/a",
                "self_clearance": f"{self_mm:.1f} mm" if self_mm is not None else "n/a",
                "ik_solver": str(twin_state.get("ik_backend") or "n/a"),
                "skill_server": (
                    f"{skill_state['backend']} ({skill_state['url']})"
                    if skill_state["online"]
                    else "offline"
                ),
            },
        },
        {
            "name": "Camera Service",
            "level": 0 if cam_health.get("ok") else (1 if cam_health.get("available") else 2),
            "message": (
                "All streams fresh"
                if cam_health.get("ok")
                else str(cam_health.get("reason") or "Camera service offline")
            ),
            "values": {
                role: (
                    f"{info.get('preview_fps') or 0:.1f} fps · {(info.get('age_s') or 0) * 1000:.0f} ms"
                    if info.get("ready")
                    else str(info.get("error") or "offline")
                )
                for role, info in streams.items()
            },
        },
    ]
    status_groups: list[dict[str, Any]] = []
    for side, label in (("left", "Left Pair"), ("right", "Right Pair")):
        info = teleop["sides"][side]
        rms = info.get("arm_rms_deg")
        status_groups.append(
            {
                "label": label,
                "badges": [
                    {
                        "text": f"{info['rate_hz']:.0f} Hz" if info["online"] else "Idle",
                        "tone": "ok" if info["online"] else "neutral",
                    },
                    {
                        "text": f"RMS {rms:.1f}°" if rms is not None else "No telemetry",
                        "tone": "ok" if info["online"] else "neutral",
                    },
                ],
            }
        )
    if twin_state.get("available"):
        status_groups.append(
            {
                "label": "Clearance",
                "badges": [
                    {
                        "text": (
                            "Collision"
                            if twin_state["collision"]
                            else (f"Desk {desk_mm:.0f} mm" if desk_mm is not None else "Clear")
                        ),
                        "tone": "error" if twin_state["collision"] else "ok",
                    },
                    {
                        "text": (
                            f"Self {self_mm:.0f} mm"
                            if self_mm is not None
                            else str(twin_state.get("pose_source") or "idle")
                        ),
                        "tone": "error" if twin_state["collision"] else "neutral",
                    },
                ],
            }
        )
    status_groups.append(
        {
            "label": "Skill Server",
            "badges": [
                {
                    "text": (
                        f"Online ({skill_state.get('backend') or 'ready'})"
                        if skill_state["online"]
                        else "Offline"
                    ),
                    "tone": "ok" if skill_state["online"] else "neutral",
                }
            ],
        }
    )

    return {
        "backend": "openarm_oss",
        "status_groups": status_groups,
        "robot_live": teleop["robot_live"],
        "control_enabled": True,
        "devices": teleop["devices"],
        "cameras": cameras_out,
        "camera_health": cam_health,
        "twin": twin_state,
        "skill_server": skill_state,
        "alert": alert,
        "workflow": workflow,
        "diagnostics": diagnostics,
    }


def _mount_teleop_reset(app, panel, hub, config):
    # Keep the lock in the worker so a disconnected browser cannot free it
    # while the controller is still executing the request.
    busy = threading.Lock()

    def reset(payload):
        if not busy.acquire(blocking=False):
            raise RuntimeError("Reset already in progress")
        try:
            run_id = payload["run_id"]

            def current():
                status = panel.workflow.snapshot()
                if (
                    not run_id
                    or not status["active"]
                    or status["run_id"] != run_id
                    or status["state"] == "stopping"
                ):
                    raise RuntimeError("Teleoperation session changed or stopped")
                return status

            status = current()
            if status["workflow"] == "collect" and status["input_phase"] == "recording":
                # Only the recorder may pause ingestion and reset VL1S pairing.
                panel.input(
                    {
                        "action": "reset",
                        "run_id": run_id,
                        "input_revision": payload["input_revision"],
                    }
                )
                return {"state": "requested"}
            sides = {
                "teleop:both": ("left", "right"),
                "teleop:left": ("left",),
                "teleop:right": ("right",),
            }
            if status["workflow"] != "teleop" or status["name"] not in sides:
                raise RuntimeError("No active teleoperation session")

            def check_active():
                current()
                hub.require_fresh(sides[status["name"]], config.max_sample_age_s)

            check_active()
            request_ready_position(config.system.teleoperation.startup_timeout_s, check_active)
            return {"state": "ready"}
        finally:
            busy.release()

    async def handle(request):
        require_same_origin(request, strict=True)
        try:
            payload = await request.json()
            if not isinstance(payload, dict) or set(payload) - {"run_id", "input_revision"}:
                raise ValueError("Expected session identity")
            return web.json_response(await asyncio.to_thread(reset, payload))
        except (KeyError, ValueError, RuntimeError, OSError) as error:
            return web.json_response({"error": str(error)}, status=409)

    app.router.add_post("/api/teleop/reset", handle)


def create_openarm_workspace_app(
    adapter: PanelAdapter,
    *,
    bind: str = "0.0.0.0",
    port: int = 8766,
    extra_static_dir: Path = DEFAULT_EXTRA_STATIC_DIR,
    vl1s_web_socket: Path = DEFAULT_WEB_VL1S_SOCKET,
    skill_server_url: str = DEFAULT_SKILL_SERVER_URL,
    auth_dir: Path | None = None,
) -> tuple[web.Application, OperatorPanelApplication, Vl1sTelemetryHub]:
    """Assemble OpenArm's unified ``embodied_ops.workspace`` aiohttp app."""
    panel_app = OperatorPanelApplication(adapter)
    hub = Vl1sTelemetryHub(vl1s_web_socket)
    twin_mgr = _DigitalTwinManager()
    skill_proxy = _SkillServerProxy(skill_server_url)
    ft_enabled = True
    col_cfg = getattr(adapter, "collection_config", None)
    if col_cfg is not None and hasattr(col_cfg, "system"):
        ft_enabled = bool(col_cfg.system.ft_sensor.enabled)

    catalog = panel_app.catalog()
    camera_descriptors = tuple(
        CameraDescriptor(id=str(cam["id"]), label=str(cam.get("label") or cam["id"]))
        for cam in catalog.get("cameras", [])
        if "id" in cam
    )
    mjpeg_proxy_urls = {
        str(cam["id"]): f"http://127.0.0.1:{int(cam['port'])}{cam['path']}"
        for cam in catalog.get("cameras", [])
        if "id" in cam and "port" in cam and "path" in cam
    }

    def _safe_camera_health() -> dict[str, Any]:
        try:
            return panel_app.camera_health()
        except CapabilityUnavailable:
            return {"available": False, "ok": False, "reason": "No camera provider", "streams": {}}

    class _OpenArmTelemetry:
        def state(self) -> dict[str, Any]:
            return _build_state_payload(
                panel_app,
                hub,
                camera_health_fn=_safe_camera_health,
                twin_mgr=twin_mgr,
                skill_proxy=skill_proxy,
                ft_enabled=ft_enabled,
            )

        def signals(self, after: int) -> dict[str, Any]:
            return hub.signals_after(after)

    resolved_auth_dir = auth_dir or (Path(DEFAULT_WEB_AUTH_DIR) if DEFAULT_WEB_AUTH_DIR else None)
    auth: AuthPolicy = (
        PasswordCookieAuth(
            resolved_auth_dir,
            cookie_name="openarm-workspace",
            workspace_label="OpenArm workspace",
        )
        if resolved_auth_dir is not None
        else NoAuth()
    )

    class _OpenArmTwin:
        def solve_ik(self, payload: dict[str, Any]) -> dict[str, Any]:
            return twin_mgr.solve_ik(hub, skill_proxy, payload)

        def check_fk(self, payload: dict[str, Any]) -> dict[str, Any]:
            return twin_mgr.check_fk(hub, skill_proxy, payload)

    class _OpenArmWorkflow(LocalWorkflowProvider):
        evaluation: Console

        def start(self, payload):
            with self.evaluation.workspace_admission():
                return super().start(payload)

    def _extra_routes(web_app: web.Application, active_auth: AuthPolicy) -> None:
        import aiohttp

        from .calibration_dashboard import mount
        from .scene_align import mount_scene_align

        mount(web_app, active_auth)
        workflow.evaluation = mount_eval_dashboard(
            web_app,
            active_auth,
            runtime_dir=adapter.repo_root,
            panel_app=panel_app,
        )
        if col_cfg is not None:
            _mount_teleop_reset(web_app, panel_app, hub, col_cfg)

        snapshot_urls = {
            str(cam["id"]): f"http://127.0.0.1:{int(cam['port'])}/snapshot/{cam['id']}.jpg"
            for cam in catalog.get("cameras", [])
            if "id" in cam and "port" in cam
        }
        snapshot_client: dict[str, aiohttp.ClientSession | None] = {"session": None}

        async def _close_snapshot_client(_app: web.Application) -> None:
            sess = snapshot_client.get("session")
            snapshot_client["session"] = None
            if sess is not None and not sess.closed:
                await sess.close()

        web_app.on_cleanup.append(_close_snapshot_client)

        def _snapshot_session() -> aiohttp.ClientSession:
            sess = snapshot_client.get("session")
            if sess is None or sess.closed:
                sess = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2.0))
                snapshot_client["session"] = sess
            return sess

        mount_scene_align(web_app, active_auth, adapter.repo_root, snapshot_urls, _snapshot_session)

        async def _camera_snapshot(request: web.Request) -> web.Response:
            role = request.match_info["role"]
            upstream = snapshot_urls.get(role)
            if upstream is None:
                raise web.HTTPNotFound(text=f"unknown camera: {role}")
            sess = _snapshot_session()
            try:
                async with sess.get(upstream) as upstream_resp:
                    if upstream_resp.status != 200:
                        return web.Response(status=upstream_resp.status)
                    body = await upstream_resp.read()
                    return web.Response(
                        body=body,
                        content_type="image/jpeg",
                        headers={"Cache-Control": "no-store"},
                    )
            except (aiohttp.ClientError, TimeoutError):
                return web.Response(status=503, text="camera snapshot unavailable")

        web_app.router.add_get("/api/camera/{role}.jpg", _camera_snapshot)

        # The packaged workspace has no custom tab API. Decorate only its authenticated
        # index response, leaving asset URLs and the login page intact.
        # Also convert multi-camera infinite MJPEG <img> streams into bounded snapshot
        # polling (<=2 concurrent fetches) so 7+ cameras never exhaust Chrome/Safari's
        # 6-connection-per-origin HTTP/1.1 pool and starve /api/state into Disconnected.
        index = cfg.asset_root / "index.html"
        link = r"""<style>
        .oa-nav-btn{display:inline-flex;align-items:center;gap:6px;margin-left:10px;padding:4px 10px;border-radius:7px;border:1px solid var(--border);background:var(--surface);color:var(--foreground);font-size:12px;font-weight:550;text-decoration:none;cursor:pointer;line-height:1.3;transition:background .15s ease,border-color .15s ease,transform .1s ease}
        .oa-nav-btn[hidden]{display:none}
        .topbar .brand{display:flex;align-items:center;flex-wrap:wrap;gap:5px 7px;min-width:0}
        .topbar .brand .oa-nav-btn{margin-left:0;white-space:nowrap}
        @media (max-width:860px){.topbar .brand{max-width:50vw}}
        .oa-nav-btn:hover{background:var(--accent);border-color:var(--input)}
        .oa-nav-btn:active{transform:translateY(0.5px)}
        .oa-nav-btn[disabled]{opacity:.55;cursor:wait}
        .oa-nav-btn svg{width:13px;height:13px;flex-shrink:0;opacity:.8}
        .oa-nav-btn--accent{border-color:color-mix(in srgb,var(--online) 40%,var(--border));background:var(--online-soft);color:var(--foreground)}
        .oa-nav-btn.oa-teleop-stop{color:var(--destructive);background:var(--destructive-soft);border-color:color-mix(in srgb,var(--destructive) 40%,var(--border))}
        .oa-cam-sep{height:14px;width:1px;background:var(--border);margin:0 2px}
        .oa-cam-bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 12px;margin:0 0 10px 0;padding:6px 10px;border-radius:10px;border:1px solid var(--border);background:var(--surface)}
        .oa-cam-group{display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0}
        .oa-seg{display:inline-flex;align-items:center;padding:2px;border-radius:8px;background:var(--muted);border:1px solid var(--border)}
        .oa-seg-btn{display:inline-flex;align-items:center;gap:5px;padding:4px 9px;border:0;border-radius:6px;background:transparent;color:var(--muted-foreground);font-size:12px;font-weight:550;cursor:pointer;transition:background .15s ease,color .15s ease,box-shadow .15s ease}
        .oa-seg-btn svg{width:13px;height:13px;flex-shrink:0}
        .oa-seg-btn[aria-pressed="true"]{background:var(--background);color:var(--foreground);box-shadow:0 1px 2px rgba(0,0,0,.08)}
        .oa-seg-btn:hover:not([aria-pressed="true"]){color:var(--foreground)}
        .oa-chip{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:999px;border:1px solid var(--border);background:transparent;color:var(--muted-foreground);font-size:11.5px;font-weight:550;cursor:pointer;transition:all .15s ease;user-select:none}
        .oa-chip:hover{border-color:var(--input);color:var(--foreground);background:var(--accent)}
        .oa-chip[aria-pressed="true"]{background:var(--background);border-color:var(--input);color:var(--foreground);box-shadow:0 1px 2px rgba(0,0,0,.06)}
        .oa-chip-dot{width:6px;height:6px;border-radius:999px;background:var(--muted-foreground);opacity:.38;transition:all .15s ease}
        .oa-chip[aria-pressed="true"] .oa-chip-dot{background:var(--online);opacity:1;box-shadow:0 0 0 2px var(--online-soft)}
        .active-run-pill{display:none !important}
        .camera-previews .camera-frame{position:relative;aspect-ratio:4/3;background:#0d0d10;border-radius:8px;overflow:hidden}
        .camera-previews .camera-frame img{width:100%;height:100%;object-fit:cover;display:block}
        .oa-align-toggle{margin-left:auto}
        .oa-align-toggle[aria-pressed=true]{background:var(--muted);border-color:var(--input)}
        .oa-align-bar:not([hidden]){display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;padding:0 2px 8px;font-size:12px;font-variant-numeric:tabular-nums}
        .oa-align-bar select{width:clamp(110px,14vw,180px);min-width:0;color:var(--foreground);background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:4px 6px;text-overflow:ellipsis}
        .oa-align-bar label{display:flex;align-items:center;gap:6px;color:var(--muted-foreground)}
        .oa-align-bar input[type=range]{width:84px;accent-color:var(--foreground);cursor:pointer;padding:0}
        .oa-align-bar output{width:4ch}
        .oa-align-bar .oa-nav-btn{margin-left:auto}
        .oa-align-status{border-radius:12px;padding:3px 9px;background:var(--muted);color:var(--muted-foreground)}
        .oa-align-status[data-state=aligned]{color:var(--online);background:var(--online-soft)}
        .oa-align-status[data-state=offset]{color:var(--warning);background:color-mix(in srgb,#f4a62a 14%,var(--surface))}
        .camera-frame:has(.oa-align-layer){isolation:isolate}
        .oa-align-layer{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
        svg.oa-align-layer{filter:drop-shadow(0 1px 1px #000b)}
        .oa-align-badge{position:absolute;max-width:calc(100% - 12px);width:fit-content;height:auto;inset:6px auto auto 6px;padding:3px 6px;border-radius:5px;font:550 11px/1.4 ui-monospace,monospace;background:#080e17cc;color:#fff}
        .camera-previews.oa-single-layout{grid-template-columns:minmax(0,1fr)}
        @media (max-width:860px){.camera-previews[data-multi="true"]{grid-template-columns:repeat(2,minmax(0,1fr))}}
        @media (max-width:540px){.camera-previews:not(.oa-focus-layout){grid-template-columns:minmax(0,1fr)}}
        .camera-previews.oa-focus-layout{grid-template-columns:minmax(0,1.85fr) minmax(0,0.9fr);grid-template-rows:auto auto;gap:12px;align-items:stretch}
        .camera-previews.oa-focus-layout section.workspace-section.camera[aria-label="Agent 5"]{grid-column:1;grid-row:1 / span 2;display:flex;flex-direction:column}
        .camera-previews.oa-focus-layout section.workspace-section.camera[aria-label="Agent 5"] .camera-frame{flex:1;aspect-ratio:4/3;min-height:0}
        .camera-previews.oa-focus-layout section.workspace-section.camera[aria-label="Left wrist"]{grid-column:2;grid-row:1}
        .camera-previews.oa-focus-layout section.workspace-section.camera[aria-label="Right wrist"]{grid-column:2;grid-row:2}
        @media (max-width:860px){.camera-previews.oa-focus-layout{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.camera-previews.oa-focus-layout section.workspace-section.camera{grid-column:auto !important;grid-row:auto !important}}
        /* EVAL_STYLE */
        </style><script>
        /* EVAL_TAB */
        (() => {
          const WRIST_CHIPS = [
            {role: 'wrist_left', label: 'Left wrist', short: 'Wrist L'},
            {role: 'wrist_right', label: 'Right wrist', short: 'Wrist R'},
          ];
          const AGENT_CHIPS = [
            {role: 'agent_5', label: 'Agent 5', short: 'A5'},
            {role: 'agent',   label: 'Agent 1', short: 'A1'},
            {role: 'agent_2', label: 'Agent 2', short: 'A2'},
            {role: 'agent_3', label: 'Agent 3', short: 'A3'},
            {role: 'agent_4', label: 'Agent 4', short: 'A4'},
          ];
          const CAMERA_CHIPS = [...WRIST_CHIPS, ...AGENT_CHIPS];
          const LABEL_TO_ROLE = new Map(CAMERA_CHIPS.map(c => [c.label, c.role]));
          const PRESETS = {
            focus: ['agent_5', 'wrist_left', 'wrist_right'],
            agents: AGENT_CHIPS.map(c => c.role),
            all: CAMERA_CHIPS.map(c => c.role),
          };
          const CAMERA_STORAGE = 'oa_visible_cams_v2';

          function loadCameras() {
            try {
              const roles = JSON.parse(localStorage.getItem(CAMERA_STORAGE));
              if (Array.isArray(roles) && roles.length && new Set(roles).size === roles.length
                  && roles.every(role => PRESETS.all.includes(role))) return new Set(roles);
            } catch {}
            return new Set(PRESETS.focus);
          }

          let enabledCameras = loadCameras();
          const tracked = new Map();
          const queue = [];
          let inFlight = 0;
          const MAX_IN_FLIGHT = 2;
          const INTERVAL_MS = 120;

          /* SCENE_ALIGN */

          function isRoleHidden(role) {
            return PRESETS.all.includes(role) && !enabledCameras.has(role);
          }

          function matchesPreset(roles) {
            return enabledCameras.size === roles.length && roles.every(role => enabledCameras.has(role));
          }

          function selectCameras(roles) {
            enabledCameras = new Set(roles);
            try { localStorage.setItem(CAMERA_STORAGE, JSON.stringify([...enabledCameras])); } catch {}
            applyCameraVisibility();
            for (const entry of tracked.values()) {
              if (isRoleHidden(entry.role)) {
                clearTimeout(entry.timer);
                entry.controller?.abort();
              } else {
                enqueue(entry);
              }
            }
          }

          function applyCameraVisibility() {
            const container = document.querySelector('section[aria-label="Camera views"]');
            if (!container) return;
            const grid = container.querySelector('.camera-previews');
            if (!grid) return;
            const cards = Array.from(grid.querySelectorAll('section.workspace-section.camera'));
            let visibleCount = 0;
            for (const card of cards) {
              const label = card.getAttribute('aria-label') || '';
              const role = LABEL_TO_ROLE.get(label);
              const hide = isRoleHidden(role);
              card.style.display = hide ? 'none' : '';
              if (!hide) visibleCount += 1;
            }
            grid.classList.toggle('oa-focus-layout', matchesPreset(PRESETS.focus));
            grid.classList.toggle('oa-single-layout', visibleCount === 1);
            grid.setAttribute('data-count', String(visibleCount));
            grid.setAttribute('data-multi', visibleCount >= 5 ? 'true' : 'false');

            let bar = container.querySelector('.oa-cam-bar');
            if (!bar) {
              bar = document.createElement('div');
              bar.className = 'oa-cam-bar';
              bar.innerHTML = `
                <div class="oa-cam-group">
                  <div class="oa-seg" role="group" aria-label="Camera layout preset">
                    <button type="button" class="oa-seg-btn" data-preset="focus">Focus (3)</button>
                    <button type="button" class="oa-seg-btn" data-preset="agents">Agents (5)</button>
                    <button type="button" class="oa-seg-btn" data-preset="all">All (7)</button>
                  </div>
                  <div class="oa-cam-group oa-chips" role="group" aria-label="Visible cameras"></div>
                </div>
              `;
              const chipsWrap = bar.querySelector('.oa-chips');
              for (const item of CAMERA_CHIPS) {
                if (item === AGENT_CHIPS[0]) {
                  const sep = document.createElement('span');
                  sep.className = 'oa-cam-sep';
                  sep.setAttribute('aria-hidden', 'true');
                  chipsWrap.append(sep);
                }
                const chip = document.createElement('button');
                chip.type = 'button';
                chip.className = 'oa-chip';
                chip.dataset.role = item.role;
                chip.innerHTML = `<span class="oa-chip-dot"></span><span>${item.short}</span>`;
                chip.addEventListener('click', event => {
                  const next = new Set(enabledCameras);
                  if (next.has(item.role)) {
                    if (next.size === 1) return event.stopPropagation();
                    next.delete(item.role);
                  } else {
                    next.add(item.role);
                  }
                  selectCameras(next);
                });
                chipsWrap.append(chip);
              }
              for (const button of bar.querySelectorAll('[data-preset]')) {
                button.onclick = () => selectCameras(PRESETS[button.dataset.preset]);
              }
              container.insertBefore(bar, grid);
              mountSceneAlign(bar, grid, AGENT_CHIPS);
            }

            for (const button of bar.querySelectorAll('[data-preset]')) {
              const pressed = matchesPreset(PRESETS[button.dataset.preset]);
              button.setAttribute('aria-pressed', String(pressed));
            }
            for (const chip of bar.querySelectorAll('.oa-chip')) {
              const on = enabledCameras.has(chip.dataset.role);
              chip.setAttribute('aria-pressed', String(on));
            }
          }

          function pump() {
            if (document.hidden || window.__oaEvalActive) return;
            while (inFlight < MAX_IN_FLIGHT && queue.length > 0) {
              const entry = queue.shift();
              if (!entry || !entry.img.isConnected) {
                if (entry) cleanup(entry.img);
                continue;
              }
              entry.queued = false;
              if (isRoleHidden(entry.role)) continue;
              entry.busy = true;
              inFlight += 1;
              entry.controller = new AbortController();
              fetch(`/api/camera/${encodeURIComponent(entry.role)}.jpg`, {
                cache: 'no-store', signal: entry.controller.signal
              })
                .then(r => (r.ok ? r.blob() : null))
                .then(blob => {
                  if (!blob || !entry.img.isConnected) return;
                  const nextUrl = URL.createObjectURL(blob);
                  const prevUrl = entry.blobUrl;
                  entry.blobUrl = nextUrl;
                  entry.img.src = nextUrl;
                  if (prevUrl) setTimeout(() => URL.revokeObjectURL(prevUrl), 500);
                })
                .catch(() => {})
                .finally(() => {
                  inFlight -= 1;
                  entry.busy = false;
                  entry.controller = null;
                  if (entry.img.isConnected && !isRoleHidden(entry.role)) {
                    entry.timer = setTimeout(() => enqueue(entry), INTERVAL_MS);
                  } else if (!entry.img.isConnected) {
                    cleanup(entry.img);
                  }
                  pump();
                });
            }
          }

          function enqueue(entry) {
            if (!entry.img.isConnected) { cleanup(entry.img); return; }
            if (isRoleHidden(entry.role)) return;
            if (entry.busy || entry.queued) return;
            entry.queued = true;
            queue.push(entry);
            pump();
          }

          function cleanup(img) {
            const entry = tracked.get(img);
            if (!entry) return;
            entry.controller?.abort();
            if (entry.timer) clearTimeout(entry.timer);
            if (entry.blobUrl) URL.revokeObjectURL(entry.blobUrl);
            tracked.delete(img);
          }

          function hijackCameraImg(img) {
            const raw = img.getAttribute('src') || '';
            const m = raw.match(/^\/camera\/([^/?#]+)/);
            if (!m) return;
            const role = decodeURIComponent(m[1]);
            img.removeAttribute('src');
            let entry = tracked.get(img);
            if (!entry) {
              entry = {img, role, busy: false, queued: false, blobUrl: null, timer: null};
              tracked.set(img, entry);
            } else {
              entry.role = role;
            }
            enqueue(entry);
          }

          let latestStatus = null;

          function applySessionPolish() {
            const st = latestStatus;
            const isCollect = !!(st && st.active && st.workflow === 'collect');
            const phase = (st && st.input_phase) || '';
            const isRec = isCollect && phase === 'recording';

            // Merge Save episode + End session into one clear "Save & End" button while recording
            const primaryBtn = document.querySelector('.collection-primary');
            const footer = document.querySelector('.collection-footer');
            if (primaryBtn && isRec) {
              for (const node of primaryBtn.childNodes) {
                if (node.nodeType === 3 && (node.textContent.trim() === 'Save episode' || node.textContent.trim() === 'Stop & Save')) {
                  node.textContent = 'Save & End';
                }
              }
            }
            if (footer) {
              const endBtn = footer.querySelector('button.danger');
              const moreMenu = footer.querySelector('.collection-more');
              const hideRedundant = !!(isRec && primaryBtn);
              if (endBtn) endBtn.style.display = hideRedundant ? 'none' : '';
              if (moreMenu) moreMenu.style.display = hideRedundant ? 'none' : '';
              footer.style.display = hideRedundant ? 'none' : '';
            }
          }

          window.__oaSetStatus = (st) => {
            latestStatus = st;
            applySessionPolish();
          };

          function scanCameras(root) {
            if (!root || root.nodeType !== 1) return;
            if (root.closest('.oa-align-layer, .oa-align-bar, #oa-eval-panel')) return;
            if (root.tagName === 'IMG') hijackCameraImg(root);
            for (const img of root.querySelectorAll('img[src^="/camera/"]')) {
              hijackCameraImg(img);
            }
            for (const img of Array.from(tracked.keys())) {
              if (!img.isConnected) cleanup(img);
            }
            applyCameraVisibility();
            applySessionPolish();
          }

          function syncCameraPump() {
            if (document.hidden || window.__oaEvalActive) {
              for (const entry of tracked.values()) entry.controller?.abort();
              return;
            }
            for (const entry of tracked.values()) enqueue(entry);
            pump();
          }
          document.addEventListener('visibilitychange', syncCameraPump);
          window.addEventListener('oa-eval-change', syncCameraPump);

          const camObserver = new MutationObserver(mutations => {
            for (const mut of mutations) {
              if (mut.type === 'attributes' && mut.target.tagName === 'IMG') {
                hijackCameraImg(mut.target);
              } else {
                for (const node of mut.addedNodes) scanCameras(node);
                if (mut.removedNodes.length) {
                  for (const img of Array.from(tracked.keys())) {
                    if (!img.isConnected) cleanup(img);
                  }
                }
              }
            }
          });
          const rootEl = document.getElementById('root');
          if (rootEl) {
            camObserver.observe(rootEl, {childList: true, subtree: true, attributes: true, attributeFilter: ['src']});
            scanCameras(rootEl);
          }
        })();
        const calibrationLink = new MutationObserver(() => {
          const brand = document.querySelector('header.topbar .brand');
          if (!brand) return;
          calibrationLink.disconnect();
          const link = document.createElement('a');
          link.href = '/calibration';
          link.className = 'oa-nav-btn';
          link.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8"/><line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/><line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/></svg><span>Calibration</span>';
          link.addEventListener('click', event => {
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
            for (const image of document.querySelectorAll('img[src^="/camera/"]')) {
              image.removeAttribute('src');
            }
          });
          const teleop = document.createElement('button');
          teleop.type = 'button';
          teleop.className = 'oa-nav-btn';
          teleop.hidden = true;
          brand.append(link, teleop);
          // Collection already renders the reset input. Only plain teleop needs a button.
          const reset = document.createElement('button');
          reset.hidden = true;
          reset.type = 'button';
          reset.className = 'oa-nav-btn oa-nav-btn--accent';
          const resetLabel = (txt) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg><span>${txt}</span>`;
          reset.innerHTML = resetLabel('Reset to Ready');
          brand.append(reset);
          let status = null;
          let pending = '';
          let timer;
          let revision = 0;

          function renderControls() {
            const active = status?.active && status.workflow === 'teleop';
            const allowed = status && status.control_enabled !== false;
            const stopping = active && status.state === 'stopping';
            const hasRun = typeof status?.run_id === 'string' && status.run_id.length > 0;
            teleop.hidden = !allowed || (status.active !== false && !active);
            teleop.disabled = !!pending || stopping || (active && !hasRun);
            teleop.classList.toggle('oa-teleop-stop', !!active);
            const label = pending || (stopping ? 'Stopping…' : active ? 'Stop Teleop' : 'Teleop Only');
            if (teleop.textContent !== label) teleop.textContent = label;
            teleop.title = active && !hasRun ? 'Waiting for teleoperation run ID'
              : active ? 'Stop this teleoperation session' : 'Bimanual teleoperation without recording';
            reset.hidden = !(allowed && active && status.state === 'running' && hasRun && !pending);
            if (!reset.hidden) reset.dataset.run = status.run_id;
          }

          async function update() {
            const current = ++revision;
            try {
              const response = await fetch('/api/status', {cache: 'no-store'});
              if (!response.ok) throw Error();
              const next = await response.json();
              if (current !== revision) return;
              status = next;
              window.__oaSetStatus?.(status);
            } catch {
              if (current !== revision) return;
              status = null;
            }
            renderControls();
            timer = setTimeout(update, 1000);
          }
          update();

          teleop.onclick = async () => {
            if (teleop.disabled || teleop.hidden || !status) return;
            const stop = status.active;
            if (!stop && !window.confirm('Start bimanual teleoperation without recording? Confirm the workspace is clear.')) return;
            const payload = stop ? {run_id: status.run_id} : {workflow: 'teleop', values: {side: 'both'}};
            // Ignore a status request started before this mutation.
            ++revision;
            clearTimeout(timer);
            pending = stop ? 'Stopping…' : 'Starting…';
            renderControls();
            try {
              const response = await fetch(stop ? '/api/stop' : '/api/start', {
                method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
              });
              if (!response.ok) {
                const text = await response.text();
                let message = text;
                try { message = JSON.parse(text).error || text; } catch {}
                throw Error(message || `HTTP ${response.status}`);
              }
              status = await response.json();
              window.__oaSetStatus?.(status);
            } catch (error) {
              window.alert(`Could not ${stop ? 'stop' : 'start'} teleoperation: ${error.message}`);
            } finally {
              pending = '';
              renderControls();
              update();
            }
          };
          reset.onclick = async () => {
            if (reset.disabled || reset.hidden) return;
            reset.disabled = true;
            reset.innerHTML = resetLabel('Returning to Ready…');
            try {
              const response = await fetch('/api/teleop/reset', {method:'POST',
                headers:{'Content-Type':'application/json'},body:JSON.stringify({run_id:reset.dataset.run})});
              if (!response.ok) throw Error((await response.json()).error);
            } catch (error) { window.alert(error.message); }
            finally { reset.disabled = false; reset.innerHTML = resetLabel('Reset to Ready'); }
          };
        });
        calibrationLink.observe(document.getElementById('root'), {childList:true,subtree:true});
        </script>"""
        for marker, filename in (
            ("SCENE_ALIGN", "scene_align.js"),
            ("EVAL_STYLE", "eval_tab.css"),
            ("EVAL_TAB", "eval_tab.js"),
        ):
            link = link.replace(
                f"/* {marker} */", Path(__file__).with_name(filename).read_text(encoding="utf-8")
            )

        @web.middleware
        async def _navigation(request, handler):
            response = await handler(request)
            if request.path in ("/", "/index.html") and isinstance(response, web.FileResponse):
                html = await asyncio.to_thread(index.read_text, encoding="utf-8")
                return web.Response(
                    text=html.replace("</body>", link + "</body>"),
                    content_type="text/html",
                    headers=response.headers,
                )
            return response

        web_app.middlewares.append(_navigation)

        def dismiss_alert():
            with workflow.evaluation.workspace_admission():
                _clear_runtime_alert()

        async def _dismiss_alert(request: web.Request) -> web.Response:
            require_same_origin(request, strict=active_auth.strict_origin)
            try:
                await asyncio.to_thread(dismiss_alert)
            except Conflict as exc:
                raise web.HTTPConflict(text=str(exc)) from exc
            return web.json_response({"ok": True}, headers={"Cache-Control": "no-store"})

        web_app.router.add_post("/api/alert/dismiss", _dismiss_alert)

    cfg = WorkspaceConfig(
        capabilities=WorkspaceCapabilities(
            robot_id="openarm",
            title="OpenArm",
            auth_enabled=auth.enabled,
            control_enabled=True,
            features=(
                "collection",
                "collection_exports",
                "inference",
                "skills",
                "operations",
                "signals",
                "cameras",
                "twin_3d",
            ),
            cameras=camera_descriptors,
            viewer_3d="three_glb",
            model_asset_url="/extra/openarm_v10.glb",
            default_tab="collection",
        ),
        bind=bind,
        port=port,
        extra_static_dir=extra_static_dir,
        skill_server_url=skill_server_url,
        mjpeg_proxy_urls=mjpeg_proxy_urls,
    )

    def _cleanup() -> None:
        try:
            panel_app.workflow.stop(timeout_s=None)
        finally:
            hub.close()

    task_lib = CollectionTaskLibrary(adapter.repo_root)
    export_worker = (
        create_idle_export_worker(
            repo_root=adapter.repo_root,
            collection_config_path=col_cfg.path,
        )
        if col_cfg is not None
        else None
    )
    export_status_fn = (
        (
            lambda: export_overview_for_repo(
                adapter.repo_root,
                default_config_path=col_cfg.path,
            )
        )
        if col_cfg is not None
        else None
    )
    workflow = _OpenArmWorkflow(panel_app, task_library=task_lib)
    web_app = create_workspace_app(
        cfg,
        auth=auth,
        workflow=workflow,
        telemetry=_OpenArmTelemetry(),
        task_library=CatalogTaskLibraryProvider(task_lib),
        twin=_OpenArmTwin(),
        export_overview=export_status_fn,
        idle_export_worker=export_worker,
        extra_routes=_extra_routes,
        on_cleanup=_cleanup,
    )
    hub.start()
    return web_app, panel_app, hub


def serve_openarm_workspace(
    adapter: PanelAdapter,
    *,
    bind: str = "0.0.0.0",
    port: int = 8766,
    extra_static_dir: Path = DEFAULT_EXTRA_STATIC_DIR,
    vl1s_web_socket: Path = DEFAULT_WEB_VL1S_SOCKET,
    skill_server_url: str = DEFAULT_SKILL_SERVER_URL,
    auth_dir: Path | None = None,
) -> int:
    """Serve the unified OpenArm Web Workspace on ``bind:port``."""
    web_app, _panel_app, _hub = create_openarm_workspace_app(
        adapter,
        bind=bind,
        port=port,
        extra_static_dir=extra_static_dir,
        vl1s_web_socket=vl1s_web_socket,
        skill_server_url=skill_server_url,
        auth_dir=auth_dir,
    )

    async def _announce(_app: web.Application) -> None:
        print("[INFO] OpenArm Web Workspace (unified embodied_ops.workspace) ready.", flush=True)
        if bind == "0.0.0.0":
            print(f"[PASS] Workspace local: http://127.0.0.1:{port}", flush=True)
            print(
                f"[PASS] Workspace LAN:   http://<jetson-ip>:{port} (trusted LAN / SSH tunnel)",
                flush=True,
            )
        else:
            print(f"[PASS] Workspace: http://{bind}:{port}", flush=True)

    web_app.on_startup.append(_announce)
    web.run_app(
        web_app,
        host=bind,
        port=int(port),
        print=None,
        access_log=None,
        shutdown_timeout=2.0,
        handler_cancellation=True,
    )
    return 0


__all__ = [
    "DEFAULT_EXTRA_STATIC_DIR",
    "DEFAULT_LAST_POSE_PATH",
    "DEFAULT_RUNTIME_ALERT_PATH",
    "DEFAULT_SKILL_SERVER_URL",
    "DEFAULT_WEB_VL1S_SOCKET",
    "Vl1sTelemetryHub",
    "create_openarm_workspace_app",
    "serve_openarm_workspace",
]
