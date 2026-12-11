"""Dark Viser-style OpenArm OSS Web Workspace for openarm-runtime.

Wraps `embodied_ops.operator_panel.OperatorPanelApplication` single-owner
workflow supervision while adding:
  - Passive 100 Hz VL1S telemetry observer (`/tmp/openarm-teleop-web.sock`) for live
    4-arm status + 20 Hz joint/gripper signal ring buffer (`/api/signals?after=<seq>`)
  - Live Real2Sim kinematics, TCP poses, and desk/self collision clearances fed to the
    client-side Three.js WebGL Viser-style 3D viewport (using real OpenArm CAD `.glb`)
  - Interactive MoveIt-style endpoints:
      * `POST /api/ik/solve`   (mink QP-IK + collision clearance preview in ~2.8 ms)
      * `POST /api/fk/check`   (FK + collision clearance for joint slider jogging)
      * `POST /api/skill/action`      (ready / park / stop)
      * `POST /api/skill/move_joints` (collision-verified joint execution)
      * `POST /api/skill/move_eef`    (collision-verified EEF execution)
      * `POST /api/skill/gripper`     (gripper open/close)
  - Single-port MJPEG camera proxy (`/camera/<role>`)
  - Static React + Three.js assets & cached gzip `.glb` CAD meshes under `web_assets/`
"""

from __future__ import annotations

import contextlib
import gzip
import hmac
import http.client
import inspect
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
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from embodied_ops.operator_panel import OperatorPanelApplication
from embodied_ops.operator_panel.contracts import PanelAdapter
from embodied_ops.operator_panel.server import MAX_REQUEST_BYTES, _CapabilityUnavailable

DEFAULT_WEB_VL1S_SOCKET = Path(
    os.environ.get("VLAI_WEB_VL1S_SOCKET", "/tmp/openarm-teleop-web.sock")
)
DEFAULT_RUNTIME_ALERT_PATH = Path(
    os.environ.get("VLAI_RUNTIME_ALERT_PATH", "/run/openarm/runtime_alert.json")
)
DEFAULT_LAST_POSE_PATH = Path(os.environ.get("VLAI_LAST_POSE_PATH", "/run/openarm/last_pose.json"))
DEFAULT_SKILL_SERVER_URL = os.environ.get("VLAI_SKILL_SERVER_URL", "http://127.0.0.1:8780")
DEFAULT_ASSET_ROOT = Path(__file__).with_name("web_assets")

_VL1S_STRUCT = struct.Struct("<4sHBBQQ8d8d")
_VL1S_MAGIC = b"VL1S"
_SIDE_BY_CODE = {0: "left", 1: "right"}
_JOINT_NAMES = ("J1", "J2", "J3", "J4", "J5", "J6", "J7")
_SKILL_ACTIONS = ("ready", "park", "stop")
_FRESH_TIMEOUT_S = 0.6
_SIGNAL_PERIOD_S = 0.05  # 20 Hz plot sampling
_SIGNAL_HISTORY = 600  # 30 seconds at 20 Hz
_SKILL_HEALTH_TTL_S = 1.5
_SKILL_STATE_TTL_S = 0.12

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".json": "application/json; charset=utf-8",
    ".glb": "model/gltf-binary",
}


@dataclass
class _SideTelemetry:
    last_rx_mono: float = 0.0
    last_seq: int = 0
    packet_count: int = 0
    leader_deg: list[float] = field(default_factory=lambda: [0.0] * 8)
    follower_deg: list[float] = field(default_factory=lambda: [0.0] * 8)
    follower_rad: list[float] = field(default_factory=lambda: [0.0] * 8)
    rx_times: deque[float] = field(default_factory=lambda: deque(maxlen=120))


class Vl1sTelemetryHub:
    """Passive, non-owning Unix DGRAM observer for OpenArm 150 Hz VL1S packets."""

    def __init__(self, socket_path: Path = DEFAULT_WEB_VL1S_SOCKET) -> None:
        self._path = Path(socket_path)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._started_mono = time.monotonic()
        self._sides: dict[str, _SideTelemetry] = {
            "left": _SideTelemetry(),
            "right": _SideTelemetry(),
        }
        self._signal_seq = 0
        self._last_signal_mono = 0.0
        self._signals: deque[dict[str, Any]] = deque(maxlen=_SIGNAL_HISTORY)
        self._bind_error: str | None = None
        self._cleanup_hooks: list[Any] = []

    def add_cleanup(self, fn: Any) -> None:
        self._cleanup_hooks.append(fn)

    def start(self) -> None:
        if self._thread is not None:
            return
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
            return
        self._thread = threading.Thread(
            target=self._serve_loop,
            name="vlai-web-vl1s-hub",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._socket is not None:
            try:
                self._socket.close()
            finally:
                self._socket = None
        try:
            if self._path.exists():
                self._path.unlink()
        except OSError:
            pass
        for fn in self._cleanup_hooks:
            with contextlib.suppress(Exception):
                fn()
        self._cleanup_hooks.clear()

    def ingest_packet(self, payload: bytes, *, now_mono: float | None = None) -> bool:
        """Decode one 152-byte VL1S packet into live arm state & plot ring buffer."""
        if len(payload) != _VL1S_STRUCT.size:
            return False
        unpacked = _VL1S_STRUCT.unpack(payload)
        magic, version, side_code, _reserved, seq, _mono_ns = unpacked[:6]
        if magic != _VL1S_MAGIC or version != 1 or side_code not in _SIDE_BY_CODE:
            return False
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
            st.last_seq = seq
            st.packet_count += 1
            st.leader_deg = leader_deg
            st.follower_deg = follower_deg
            st.follower_rad = [float(v) for v in follower_rad]
            st.rx_times.append(now)
            if now - self._last_signal_mono >= _SIGNAL_PERIOD_S:
                self._last_signal_mono = now
                self._signal_seq += 1
                left_st = self._sides["left"]
                right_st = self._sides["right"]
                left_live = (
                    left_st.packet_count > 0 and (now - left_st.last_rx_mono) <= _FRESH_TIMEOUT_S
                )
                right_live = (
                    right_st.packet_count > 0 and (now - right_st.last_rx_mono) <= _FRESH_TIMEOUT_S
                )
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
        """Return `((left_rad_8, left_online), (right_rad_8, right_online))`."""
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
                continue
            for _ in range(64):
                try:
                    data = sock.recv(512)
                except BlockingIOError:
                    break
                except OSError:
                    return
                self.ingest_packet(data)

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
                    round(
                        math.sqrt(sum(e * e for e in errors[:7]) / 7.0),
                        2,
                    )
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

    def __init__(self, base_url: str = DEFAULT_SKILL_SERVER_URL) -> None:
        self._base_url = base_url.rstrip("/")
        parsed = urlsplit(self._base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._lock = threading.Lock()
        self._cached_mono = 0.0
        self._cached_status: dict[str, Any] = {
            "online": False,
            "url": self._base_url,
            "backend": None,
            "live": False,
        }
        self._cached_state_mono = 0.0
        self._cached_state: dict[str, Any] | None = None

    def status(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._cached_mono) < _SKILL_HEALTH_TTL_S:
                return dict(self._cached_status)

        result = {
            "online": False,
            "url": self._base_url,
            "backend": None,
            "live": False,
        }
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=0.25)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            raw = resp.read(8192)
            if resp.status == 200:
                data = json.loads(raw.decode("utf-8"))
                if isinstance(data, dict) and data.get("ok"):
                    result = {
                        "online": True,
                        "url": self._base_url,
                        "backend": str(data.get("backend") or "unknown"),
                        "live": bool(data.get("live")),
                    }
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()

        with self._lock:
            self._cached_mono = time.monotonic()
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
            if (
                self._cached_state is not None
                and (now - self._cached_state_mono) < _SKILL_STATE_TTL_S
            ):
                return self._cached_state

        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=0.35)
            conn.request("GET", "/api/state")
            resp = conn.getresponse()
            raw = resp.read(32768)
            if resp.status == 200:
                data = json.loads(raw.decode("utf-8"))
                if isinstance(data, dict) and data.get("ok"):
                    with self._lock:
                        self._cached_state = data
                        self._cached_state_mono = time.monotonic()
                    return data
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
        return None

    def forward_post(
        self, endpoint: str, body: dict[str, Any], *, timeout_s: float = 20.0
    ) -> tuple[HTTPStatus, dict[str, Any]]:
        body_bytes = json.dumps(body).encode("utf-8")
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=timeout_s)
            conn.request(
                "POST",
                endpoint,
                body=body_bytes,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read(65536)
            parsed = json.loads(raw.decode("utf-8")) if raw else {"ok": resp.status == 200}
            if not isinstance(parsed, dict):
                parsed = {"ok": resp.status == 200, "result": parsed}
            status = (
                HTTPStatus(resp.status)
                if resp.status in HTTPStatus._value2member_map_
                else HTTPStatus.OK
            )
            with self._lock:
                self._cached_mono = 0.0
                self._cached_state_mono = 0.0
            return status, parsed
        except (OSError, http.client.HTTPException):
            with self._lock:
                self._cached_mono = 0.0
                self._cached_state = None
            return HTTPStatus.SERVICE_UNAVAILABLE, {
                "ok": False,
                "error": (
                    f"Skill Server offline at {self._base_url} "
                    "(start with `just skill-server sim` or `just skill-server real`)."
                ),
            }
        except ValueError as exc:
            return HTTPStatus.BAD_GATEWAY, {
                "ok": False,
                "error": f"Invalid Skill Server JSON: {exc}",
            }
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()

    def trigger(
        self, action: str, *, speed_scale: float = 0.8
    ) -> tuple[HTTPStatus, dict[str, Any]]:
        if action not in _SKILL_ACTIONS:
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error": f"Unsupported skill action {action!r}; expected one of {_SKILL_ACTIONS}",
            }
        body: dict[str, Any] = {} if action == "stop" else {"speed_scale": float(speed_scale)}
        return self.forward_post(
            f"/api/skill/{action}",
            body,
            timeout_s=5.0 if action == "stop" else 30.0,
        )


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
        return {
            "available": True,
            "pose_source": source,
            **clr,
            "ik_backend": str(kin.ik_backend),
            "left": {
                "q_rad": [round(float(v), 5) for v in q_left],
                "gripper_open_frac": round(float(g_left), 4),
                "tcp": self._tcp_dict("left", q_left),
            },
            "right": {
                "q_rad": [round(float(v), 5) for v in q_right],
                "gripper_open_frac": round(float(g_right), 4),
                "tcp": self._tcp_dict("right", q_right),
            },
            "limits_deg": limits_deg,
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

        side = str(payload.get("side", "")).strip().lower()
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        pos = payload.get("position")
        if not isinstance(pos, list) or len(pos) != 3:
            raise ValueError("position must be [x, y, z]")
        q_left_cur, q_right_cur, _gl, _gr, _src = self._resolve_bimanual_pose(hub, skill_proxy)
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

        return {
            "ok": bool(res.success and not clr["collision"]),
            "converged": bool(res.success),
            "side": side,
            "q_rad": [round(v, 5) for v in q_sol],
            "tcp": tcp_sol,
            "pos_err_mm": round(float(res.pos_error_m) * 1000.0, 2),
            "rot_err_deg": round(math.degrees(float(res.rot_error_rad)), 2),
            "clearance": clr,
        }

    def check_fk(
        self,
        hub: Vl1sTelemetryHub,
        skill_proxy: _SkillServerProxy,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self._kin is None or self._checker is None:
            raise RuntimeError(self._init_error or "Kinematics engine unavailable")
        q_left_cur, q_right_cur, _gl, _gr, _src = self._resolve_bimanual_pose(hub, skill_proxy)
        q_l = [float(v) for v in (payload.get("q_left_rad") or q_left_cur)]
        q_r = [float(v) for v in (payload.get("q_right_rad") or q_right_cur)]
        if len(q_l) != 7 or len(q_r) != 7:
            raise ValueError("q_left_rad and q_right_rad must have 7 values")
        return {
            "ok": True,
            "left_tcp": self._tcp_dict("left", q_l),
            "right_tcp": self._tcp_dict("right", q_r),
            "clearance": self._clearance_dict(q_l, q_r),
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
                else "Idle (click Start Teleop or run `just teleop`)"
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
    return {
        "backend": "openarm_oss",
        "robot_live": teleop["robot_live"],
        "devices": teleop["devices"],
        "sides": teleop["sides"],
        "cameras": cameras_out,
        "camera_health": cam_health,
        "twin": twin_state,
        "skill_server": skill_state,
        "alert": alert,
        "workflow": workflow,
        "diagnostics": diagnostics,
    }


def create_workspace_server(
    adapter: PanelAdapter,
    *,
    bind: str = "127.0.0.1",
    port: int = 8766,
    asset_root: Path = DEFAULT_ASSET_ROOT,
    vl1s_web_socket: Path = DEFAULT_WEB_VL1S_SOCKET,
    skill_server_url: str = DEFAULT_SKILL_SERVER_URL,
) -> tuple[ThreadingHTTPServer, OperatorPanelApplication, Vl1sTelemetryHub]:
    app = OperatorPanelApplication(adapter)
    hub = Vl1sTelemetryHub(vl1s_web_socket)
    twin_mgr = _DigitalTwinManager()
    skill_proxy = _SkillServerProxy(skill_server_url)
    ft_enabled = True
    col_cfg = getattr(adapter, "collection_config", None)
    if col_cfg is not None and hasattr(col_cfg, "system"):
        ft_enabled = bool(col_cfg.system.ft_sensor.enabled)
    resolved_assets = asset_root.resolve()
    gzip_cache: dict[Path, bytes] = {}
    gzip_lock = threading.Lock()
    catalog = app.catalog()
    camera_ports = {
        str(cam["id"]): (int(cam["port"]), str(cam["path"]))
        for cam in catalog.get("cameras", [])
        if "id" in cam and "port" in cam and "path" in cam
    }

    def _safe_camera_health() -> dict[str, Any]:
        try:
            return app.camera_health()
        except _CapabilityUnavailable:
            return {"available": False, "ok": False, "reason": "No camera provider", "streams": {}}

    class WorkspaceHandler(BaseHTTPRequestHandler):
        server_version = "OpenArmWorkspace/3"

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == "/" or path == "/index.html":
                index_file = resolved_assets / "index.html"
                if not index_file.is_file():
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": f"Web workspace assets missing under {resolved_assets}"},
                    )
                    return
                body = index_file.read_text(encoding="utf-8").replace("__PANEL_TOKEN__", app.token)
                self._send_bytes(
                    HTTPStatus.OK,
                    body.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return
            if path.startswith("/assets/") or path in {
                "/openarm_v10.glb",
                "/favicon.svg",
                "/panel.css",
                "/panel.js",
            }:
                self._send_static(path.lstrip("/"))
                return
            if path == "/api/catalog":
                self._send_json(HTTPStatus.OK, app.catalog())
                return
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, app.workflow.snapshot())
                return
            if path == "/api/camera-health":
                self._send_json(HTTPStatus.OK, _safe_camera_health())
                return
            if path == "/api/state":
                self._send_json(
                    HTTPStatus.OK,
                    _build_state_payload(
                        app,
                        hub,
                        camera_health_fn=_safe_camera_health,
                        twin_mgr=twin_mgr,
                        skill_proxy=skill_proxy,
                        ft_enabled=ft_enabled,
                    ),
                )
                return
            if path == "/api/signals":
                qs = parse_qs(parsed.query)
                try:
                    after = int((qs.get("after") or ["0"])[0])
                    if after < 0:
                        raise ValueError("after must be >= 0")
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, hub.signals_after(after))
                return
            if path.startswith("/camera/"):
                role = path.removeprefix("/camera/")
                if role not in camera_ports:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown camera: {role}"})
                    return
                self._proxy_mjpeg(*camera_ports[role])
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if not hmac.compare_digest(self.headers.get("X-Operator-Panel-Token", ""), app.token):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid token"})
                return
            try:
                payload = self._read_json()
                path = urlsplit(self.path).path
                if path == "/api/start":
                    result = app.start(payload)
                elif path == "/api/input":
                    action = str(payload.get("action", ""))
                    sig = inspect.signature(app.workflow.send)
                    if "run_id" in sig.parameters:
                        snap = app.workflow.snapshot()
                        result = app.workflow.send(
                            action,
                            run_id=str(payload.get("run_id") or snap.get("run_id", "")),
                            input_revision=int(
                                payload.get("input_revision", snap.get("input_revision", 0))
                            ),
                        )
                    else:
                        result = app.workflow.send(action)
                elif path == "/api/stop":
                    snap = app.workflow.snapshot()
                    wf_kind = str(snap.get("workflow", ""))
                    if wf_kind in {"teleop", "control-real"}:
                        # OpenArm C++ runs under sudo (root), so signal it directly via sudo -n
                        subprocess.run(
                            [
                                "sudo",
                                "-n",
                                "pkill",
                                "-INT",
                                "-f",
                                "^([^[:space:]]*/)?openarm_unified_150hz([[:space:]]|$)",
                            ],
                            check=False,
                            capture_output=True,
                        )
                    try:
                        result = app.workflow.stop()
                    except PermissionError:
                        result = app.workflow.snapshot()
                elif path == "/api/alert/dismiss":
                    _clear_runtime_alert()
                    result = {"ok": True}
                elif path == "/api/ik/solve":
                    result = twin_mgr.solve_ik(hub, skill_proxy, payload)
                elif path == "/api/fk/check":
                    result = twin_mgr.check_fk(hub, skill_proxy, payload)
                elif path == "/api/skill/action":
                    action = str(payload.get("action", "")).strip().lower()
                    speed_scale = float(payload.get("speed_scale", 0.8))
                    status, skill_resp = skill_proxy.trigger(action, speed_scale=speed_scale)
                    self._send_json(status, skill_resp)
                    return
                elif path == "/api/skill/move_joints":
                    status, skill_resp = skill_proxy.forward_post(
                        "/api/skill/move_joints", payload, timeout_s=20.0
                    )
                    self._send_json(status, skill_resp)
                    return
                elif path == "/api/skill/move_eef":
                    status, skill_resp = skill_proxy.forward_post(
                        "/api/skill/move_eef", payload, timeout_s=20.0
                    )
                    self._send_json(status, skill_resp)
                    return
                elif path == "/api/skill/gripper":
                    status, skill_resp = skill_proxy.forward_post(
                        "/api/skill/gripper", payload, timeout_s=10.0
                    )
                    self._send_json(status, skill_resp)
                    return
                elif path == "/api/register":
                    result = app.register(payload)
                elif path == "/api/config/template":
                    result = app.config_template(payload)
                elif path == "/api/config/validate":
                    result = app.validate_config(payload)
                elif path == "/api/config/create":
                    result = app.create_config(payload)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                    return
            except (ValueError, FileNotFoundError, FileExistsError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except _CapabilityUnavailable:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            except RuntimeError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)

        def _proxy_mjpeg(self, upstream_port: int, upstream_path: str) -> None:
            conn = http.client.HTTPConnection("127.0.0.1", upstream_port, timeout=5)
            try:
                conn.request("GET", upstream_path)
                resp = conn.getresponse()
                if resp.status != 200:
                    self._send_json(
                        HTTPStatus.BAD_GATEWAY,
                        {"error": f"camera stream returned {resp.status}"},
                    )
                    return
                content_type = resp.getheader(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                while True:
                    chunk = resp.read(16384)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                conn.close()

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("invalid content length") from exc
            if length < 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("invalid request size")
            if length == 0:
                return {}
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            return payload

        def _send_static(self, relative: str) -> None:
            candidate = (resolved_assets / relative).resolve()
            try:
                candidate.relative_to(resolved_assets)
            except ValueError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            content_type = _CONTENT_TYPES.get(candidate.suffix.lower())
            if content_type is None or not candidate.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            cache_header = (
                "public, max-age=86400"
                if candidate.suffix.lower() in {".glb", ".js", ".css", ".woff2"}
                else "no-store"
            )
            accept_enc = self.headers.get("Accept-Encoding", "")
            if candidate.suffix.lower() == ".glb" and "gzip" in accept_enc:
                with gzip_lock:
                    body = gzip_cache.get(candidate)
                    if body is None:
                        body = gzip.compress(candidate.read_bytes(), compresslevel=6)
                        gzip_cache[candidate] = body
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache_header)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_bytes(
                HTTPStatus.OK,
                candidate.read_bytes(),
                content_type,
                cache_control=cache_header,
            )

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            self._send_bytes(
                status,
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            *,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((bind, port), WorkspaceHandler)
    server.daemon_threads = True
    hub.start()
    return server, app, hub


def serve_openarm_workspace(
    adapter: PanelAdapter,
    *,
    bind: str = "0.0.0.0",
    port: int = 8766,
    asset_root: Path = DEFAULT_ASSET_ROOT,
    vl1s_web_socket: Path = DEFAULT_WEB_VL1S_SOCKET,
    skill_server_url: str = DEFAULT_SKILL_SERVER_URL,
) -> int:
    server, app, hub = create_workspace_server(
        adapter,
        bind=bind,
        port=port,
        asset_root=asset_root,
        vl1s_web_socket=vl1s_web_socket,
        skill_server_url=skill_server_url,
    )
    print("[INFO] OpenArm OSS Web Workspace (Viser 3D + MoveIt IK) ready.", flush=True)
    if bind == "0.0.0.0":
        print(f"[PASS] Workspace local: http://127.0.0.1:{port}", flush=True)
        print(
            f"[PASS] Workspace LAN:   http://<jetson-ip>:{port} (trusted LAN / SSH tunnel)",
            flush=True,
        )
    else:
        print(f"[PASS] Workspace: http://{bind}:{port}", flush=True)
    try:
        while True:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                if not app.workflow.snapshot()["active"]:
                    break
                try:
                    app.workflow.stop()
                except RuntimeError as exc:
                    print(f"[FAIL] {exc}; workspace remains available.", flush=True)
                    continue
                break
    finally:
        hub.close()
        server.server_close()
    return 0
