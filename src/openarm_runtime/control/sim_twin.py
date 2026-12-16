"""Sim-to-Real and Real-to-Sim MuJoCo Digital Twin for the OpenArm station.

Two seamless modes sharing the exact `OAP1` (150 Hz target) & `VL1S` (100 Hz
state) Unix DGRAM protocols used by `openarm_unified_150hz`:

  1. **Sim-to-Real (`mode="sim"`)**: Acts as a drop-in virtual OpenArm robot.
     Accepts `OAP1` joint targets, steps MuJoCo physics at 150 Hz, checks
     exact MuJoCo contacts, and broadcasts `VL1S` telemetry (including to the
     Web Workspace `/tmp/openarm-teleop-web.sock`) so policies, Skill Server,
     and Agents run identically before touching real hardware.

  2. **Real-to-Sim (`mode="mirror"`)**: Subscribes to live `VL1S` packets from
     the physical `openarm_unified_150hz` daemon and keeps the MuJoCo digital
     twin continuously synced to real arm + gripper poses for live contact/
     clearance monitoring and offscreen camera rendering.
"""

from __future__ import annotations

import contextlib
import math
import os
import queue
import signal
import socket
import struct
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from .agent_rgbd import AgentRgbdFrame
from .calibration import CameraIntrinsics
from .collision import Obstacle
from .openarm_model import OpenArmKinematics, PoseSE3, Side

DEFAULT_STATION_MJCF = (
    Path(__file__).resolve().parents[3] / "configs" / "sim" / "openarm_station.xml"
)
DEFAULT_SIM_POLICY_SOCKET = Path(
    os.environ.get("VLAI_SIM_POLICY_SOCKET", "/tmp/openarm-sim-policy.sock")
)
DEFAULT_SIM_VL1S_SOCKET = Path(
    os.environ.get("VLAI_SIM_VL1S_SOCKET", "/tmp/openarm-sim-state.sock")
)
DEFAULT_WEB_VL1S_SOCKET = Path(
    os.environ.get("VLAI_WEB_VL1S_SOCKET", "/tmp/openarm-teleop-web.sock")
)

_WIRE_STRUCT = struct.Struct("<4sHBBQQ8d8d")
_OAP1_MAGIC = b"OAP1"
_VL1S_MAGIC = b"VL1S"
_SIDE_TO_CODE = {"left": 0, "right": 1}
_CODE_TO_SIDE = {0: "left", 1: "right"}
_MAX_FINGER_SLIDE_M = 0.044


def encode_vl1s_packet(
    side: Side,
    sequence: int,
    leader_q_rad: Sequence[float],
    follower_q_rad: Sequence[float],
    *,
    monotonic_ns: int | None = None,
) -> bytes:
    """Pack one 152-byte VL1S telemetry datagram matching `openarm_unified_150hz`."""
    stamp = time.monotonic_ns() if monotonic_ns is None else monotonic_ns
    return _WIRE_STRUCT.pack(
        _VL1S_MAGIC,
        1,
        _SIDE_TO_CODE[side],
        0,
        sequence,
        stamp,
        *(float(v) for v in leader_q_rad),
        *(float(v) for v in follower_q_rad),
    )


def decode_wire_packet(
    payload: bytes,
    expected_magic: bytes,
) -> tuple[Side, int, int, tuple[float, ...], tuple[float, ...]] | None:
    """Decode one 152-byte OAP1 or VL1S datagram."""
    if len(payload) != _WIRE_STRUCT.size:
        return None
    unpacked = _WIRE_STRUCT.unpack(payload)
    magic, version, side_code, _reserved, seq, mono_ns = unpacked[:6]
    if magic != expected_magic or version != 1 or side_code not in _CODE_TO_SIDE:
        return None
    first = unpacked[6:14]
    second = unpacked[14:22]
    if not all(math.isfinite(v) for v in (*first, *second)):
        return None
    return (_CODE_TO_SIDE[side_code], seq, mono_ns, first, second)


@dataclass(frozen=True)
class SimContact:
    geom1: str
    geom2: str
    dist_m: float

    def to_dict(self) -> dict[str, Any]:
        return {"geom1": self.geom1, "geom2": self.geom2, "dist_m": round(self.dist_m, 5)}


class MuJoCoSimTwin:
    """In-process MuJoCo digital twin for Sim2Real simulation and Real2Sim mirroring."""

    def __init__(
        self,
        mjcf_path: Path | None = None,
        *,
        kinematics: OpenArmKinematics | None = None,
        start_ready: bool = True,
        scene_xml: str | None = None,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco  # optional dependency (`uv sync --extra sim`)

        self._mj = mujoco
        self.kinematics = kinematics or OpenArmKinematics()
        self.mjcf_path = DEFAULT_STATION_MJCF if mjcf_path is None else Path(mjcf_path)
        if not self.mjcf_path.is_file():
            raise FileNotFoundError(f"Station MJCF not found: {self.mjcf_path}")

        self._lock = threading.RLock()
        self._obstacles: dict[str, Obstacle] = {}
        self.model = (
            self._mj.MjModel.from_xml_string(scene_xml)
            if scene_xml is not None
            else self._mj.MjModel.from_xml_path(str(self.mjcf_path))
        )
        self.data = self._mj.MjData(self.model)
        self._dt_accum: float = 0.0
        # Dedicated EGL render worker thread avoids EGL_BAD_ACCESS across HTTP threads
        self._render_init_lock = threading.Lock()
        self._render_req_q: queue.Queue[Any] = queue.Queue()
        self._render_thread: threading.Thread | None = None
        self._bind_indices()

        if start_ready:
            self.set_bimanual_state(
                self.kinematics.ready_rad["left"],
                self.kinematics.ready_rad["right"],
                self.kinematics.ready_gripper_open_frac,
                self.kinematics.ready_gripper_open_frac,
            )
        else:
            self.set_bimanual_state(
                self.kinematics.park_rad["left"],
                self.kinematics.park_rad["right"],
                self.kinematics.park_gripper_open_frac,
                self.kinematics.park_gripper_open_frac,
            )

    def _bind_indices(self) -> None:
        mj = self._mj
        self._qpos_idx: dict[Side, list[int]] = {}
        self._qvel_idx: dict[Side, list[int]] = {}
        self._finger_qpos: dict[Side, list[int]] = {}
        self._act_arm: dict[Side, list[int]] = {}
        self._act_finger: dict[Side, list[int]] = {}
        self._tcp_site: dict[Side, int] = {}

        for side in ("left", "right"):
            qpos_ids = []
            qvel_ids = []
            for j in range(1, 8):
                jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"xarm_{side}_joint{j}")
                if jid < 0:
                    raise ValueError(f"MJCF missing joint xarm_{side}_joint{j}")
                qpos_ids.append(int(self.model.jnt_qposadr[jid]))
                qvel_ids.append(int(self.model.jnt_dofadr[jid]))
            self._qpos_idx[side] = qpos_ids
            self._qvel_idx[side] = qvel_ids

            f_ids = []
            for k in (1, 2):
                jid = mj.mj_name2id(
                    self.model, mj.mjtObj.mjOBJ_JOINT, f"xarm_{side}_finger_joint{k}"
                )
                if jid >= 0:
                    f_ids.append(int(self.model.jnt_qposadr[jid]))
            self._finger_qpos[side] = f_ids

            prefix = "act_l" if side == "left" else "act_r"
            self._act_arm[side] = [
                mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{j}")
                for j in range(1, 8)
            ]
            self._act_finger[side] = [
                mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_ACTUATOR, f"{prefix}f{k}") for k in (1, 2)
            ]
            self._tcp_site[side] = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, f"{side}_tcp")

    def set_bimanual_state(
        self,
        q_left: Sequence[float],
        q_right: Sequence[float],
        gripper_left_open_frac: float = 0.5,
        gripper_right_open_frac: float = 0.5,
    ) -> None:
        """Directly synchronize MuJoCo digital twin state (used by Real2Sim & reset)."""
        with self._lock:
            for side, q, g in (
                ("left", q_left, gripper_left_open_frac),
                ("right", q_right, gripper_right_open_frac),
            ):
                q_arr = self.kinematics.clamp_joints(side, q)
                for i, idx in enumerate(self._qpos_idx[side]):
                    self.data.qpos[idx] = float(q_arr[i])
                    self.data.qvel[self._qvel_idx[side][i]] = 0.0
                    act_id = self._act_arm[side][i]
                    if act_id >= 0:
                        self.data.ctrl[act_id] = float(q_arr[i])
                slide = max(0.0, min(1.0, float(g))) * _MAX_FINGER_SLIDE_M
                for i, idx in enumerate(self._finger_qpos[side]):
                    self.data.qpos[idx] = slide
                    if i < len(self._act_finger[side]) and self._act_finger[side][i] >= 0:
                        self.data.ctrl[self._act_finger[side][i]] = slide
            self._mj.mj_forward(self.model, self.data)

    def command_side(
        self,
        side: Side,
        q_rad: Sequence[float],
        gripper_open_frac: float | None = None,
        *,
        dq_rad_s: Sequence[float] | None = None,
    ) -> None:
        """Set position actuator targets for one arm (Sim2Real physics control)."""
        with self._lock:
            q_arr = self.kinematics.clamp_joints(side, q_rad)
            has_act = all(a >= 0 for a in self._act_arm[side])
            if has_act:
                # OAP1 velocity targets complement the station's position servos.
                dofs = self._qvel_idx[side]
                if dq_rad_s is not None:
                    damping = (
                        self.model.dof_damping[dofs]
                        - self.model.actuator_biasprm[self._act_arm[side], 2]
                    )
                    self.data.qfrc_applied[dofs] = damping * dq_rad_s
                else:
                    self.data.qfrc_applied[dofs] = 0
                for i, act_id in enumerate(self._act_arm[side]):
                    self.data.ctrl[act_id] = float(q_arr[i])
                if gripper_open_frac is not None:
                    slide = max(0.0, min(1.0, float(gripper_open_frac))) * _MAX_FINGER_SLIDE_M
                    for act_id in self._act_finger[side]:
                        if act_id >= 0:
                            self.data.ctrl[act_id] = slide
            else:
                # Fallback for actuator-free mesh MJCFs: kinematic update
                for i, idx in enumerate(self._qpos_idx[side]):
                    self.data.qpos[idx] = float(q_arr[i])
                if gripper_open_frac is not None:
                    slide = max(0.0, min(1.0, float(gripper_open_frac))) * _MAX_FINGER_SLIDE_M
                    for idx in self._finger_qpos[side]:
                        self.data.qpos[idx] = slide
                self._mj.mj_forward(self.model, self.data)

    def step(self, dt_s: float = 1.0 / 150.0) -> None:
        """Advance MuJoCo simulation by `dt_s` seconds without clock drift."""
        with self._lock:
            has_act = self.model.nu > 0
            if not has_act:
                self._mj.mj_forward(self.model, self.data)
                return
            ts = float(self.model.opt.timestep)
            self._dt_accum += float(dt_s)
            substeps = int(self._dt_accum // ts)
            if substeps <= 0:
                substeps = 1
            self._dt_accum = max(0.0, self._dt_accum - substeps * ts)
            for _ in range(substeps):
                self._mj.mj_step(self.model, self.data)

    def max_contact_force_n(self) -> float:
        """Return peak Euclidean contact force (N) on any non-static contact pair."""
        with self._lock:
            mj = self._mj
            static_names = {
                "floor",
                "pedestal_base",
                "pedestal_col",
                "desk_top",
                "desk_leg_fl",
                "desk_leg_fr",
                "desk_leg_bl",
                "desk_leg_br",
            }
            peak = 0.0
            wrench = np.zeros(6, dtype=np.float64)
            for i in range(int(self.data.ncon)):
                con = self.data.contact[i]
                g1 = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_GEOM, con.geom1) or str(con.geom1)
                g2 = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_GEOM, con.geom2) or str(con.geom2)
                if g1 in static_names and g2 in static_names:
                    continue
                mj.mj_contactForce(self.model, self.data, i, wrench)
                f_mag = float(np.linalg.norm(wrench[:3]))
                if f_mag > peak:
                    peak = f_mag
            return peak

    def get_state(self) -> dict[str, Any]:
        """Read current simulated/mirrored bimanual joints, TCP poses, and contacts."""
        with self._lock:
            out: dict[str, Any] = {"sim_time_s": round(float(self.data.time), 4)}
            for side in ("left", "right"):
                q = np.array([self.data.qpos[i] for i in self._qpos_idx[side]], dtype=np.float64)
                dq = np.array([self.data.qvel[i] for i in self._qvel_idx[side]], dtype=np.float64)
                if self._finger_qpos[side]:
                    slide = float(self.data.qpos[self._finger_qpos[side][0]])
                    g_frac = max(0.0, min(1.0, slide / _MAX_FINGER_SLIDE_M))
                else:
                    g_frac = 0.5
                site_id = self._tcp_site[side]
                if site_id >= 0:
                    pos = self.data.site_xpos[site_id].copy()
                    rot = self.data.site_xmat[site_id].reshape(3, 3).copy()
                    tcp = PoseSE3(pos, rot)
                else:
                    tcp = self.kinematics.forward_kinematics(side, q)
                out[side] = {
                    "q_rad": q,
                    "dq_rad_s": dq,
                    "gripper_open_frac": g_frac,
                    "j8_rad": self.kinematics.gripper_open_frac_to_j8_rad(side, g_frac),
                    "tcp": tcp,
                }
            out["contacts"] = [c.to_dict() for c in self.active_contacts()]
            return out

    def active_contacts(self) -> list[SimContact]:
        """Return non-trivial MuJoCo contacts (excluding static floor/pedestal/desk)."""
        with self._lock:
            mj = self._mj
            static_names = {
                "floor",
                "pedestal_base",
                "pedestal_col",
                "desk_top",
                "desk_leg_fl",
                "desk_leg_fr",
                "desk_leg_bl",
                "desk_leg_br",
            }
            contacts: list[SimContact] = []
            for i in range(int(self.data.ncon)):
                con = self.data.contact[i]
                g1 = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_GEOM, con.geom1) or str(con.geom1)
                g2 = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_GEOM, con.geom2) or str(con.geom2)
                if g1 in static_names and g2 in static_names:
                    continue
                contacts.append(SimContact(geom1=g1, geom2=g2, dist_m=float(con.dist)))
            return contacts

    def _ensure_render_thread(self) -> None:
        with self._render_init_lock:
            if self._render_thread is not None and self._render_thread.is_alive():
                return
            self._render_thread = threading.Thread(
                target=self._render_worker, name="vlai-mujoco-egl-render", daemon=True
            )
            self._render_thread.start()

    def _render_worker(self) -> None:
        renderer: Any = None
        dims = (0, 0)
        try:
            while True:
                item = self._render_req_q.get()
                if item is None:
                    break
                cam_name, width, height, rgbd, reply_q = item
                try:
                    if renderer is None or dims != (width, height):
                        if renderer is not None:
                            renderer.close()
                        renderer = self._mj.Renderer(self.model, height=height, width=width)
                        dims = (width, height)
                    with self._lock:
                        renderer.update_scene(self.data, camera=cam_name)
                        frame = renderer.render().copy()
                        if rgbd:
                            renderer.enable_depth_rendering()
                            try:
                                depth = renderer.render()
                            finally:
                                renderer.disable_depth_rendering()
                            cam = self.data.camera(cam_name)
                            transform = np.eye(4)
                            # MuJoCo looks down -Z with Y up. Convert to optical axes.
                            transform[:3, :3] = cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
                            transform[:3, 3] = cam.xpos
                            fovy = self.model.camera(cam_name).fovy[0]
                            f = height / (2 * math.tan(math.radians(fovy) / 2))
                            intr = CameraIntrinsics(width, height, f, f, width / 2, height / 2)
                            frame = AgentRgbdFrame(
                                np.clip(np.rint(depth * 1000), 0, 65535).astype(np.uint16),
                                frame,
                                intr,
                                transform,
                            )
                    reply_q.put((frame, None))
                except Exception as exc:
                    reply_q.put((None, exc))
        finally:
            if renderer is not None:
                with contextlib.suppress(Exception):
                    renderer.close()

    def render_camera(
        self,
        camera_name: str = "overview",
        *,
        width: int = 640,
        height: int = 480,
    ) -> np.ndarray:
        """Thread-safe offscreen RGB render `(H, W, 3)` uint8 from a station camera."""
        return self._render(camera_name, width, height, rgbd=False)

    def render_agent_rgbd(self) -> AgentRgbdFrame:
        return self._render("agent", 640, 480, rgbd=True)

    def _render(self, camera_name: str, width: int, height: int, *, rgbd: bool) -> Any:
        self._ensure_render_thread()
        reply_q: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._render_req_q.put((camera_name, width, height, rgbd, reply_q))
        frame, exc = reply_q.get(timeout=10.0)
        if exc is not None:
            raise exc
        return frame

    def close(self) -> None:
        if self._render_thread is not None and self._render_thread.is_alive():
            self._render_req_q.put(None)
            self._render_thread.join(timeout=2.0)
            self._render_thread = None


class OpenArmSimDaemon:
    """Runs MuJoCoSimTwin on the exact `OAP1` / `VL1S` sockets (sim or real2sim mirror)."""

    def __init__(
        self,
        *,
        mode: str = "sim",
        mjcf_path: Path | None = None,
        policy_socket: Path = DEFAULT_SIM_POLICY_SOCKET,
        vl1s_socket: Path = DEFAULT_SIM_VL1S_SOCKET,
        web_vl1s_socket: Path = DEFAULT_WEB_VL1S_SOCKET,
        rate_hz: float = 150.0,
    ) -> None:
        if mode not in ("sim", "mirror"):
            raise ValueError(f"mode must be 'sim' or 'mirror', got {mode!r}")
        self.mode = mode
        self.policy_socket = Path(policy_socket)
        self.vl1s_socket = Path(vl1s_socket)
        self.web_vl1s_socket = Path(web_vl1s_socket)
        self.rate_hz = float(rate_hz)
        self.twin = MuJoCoSimTwin(mjcf_path=mjcf_path, start_ready=(mode == "sim"))
        self._stop = threading.Event()
        self._rx_sock: socket.socket | None = None
        self._tx_sock: socket.socket | None = None
        self._bound_rx_path: Path | None = None
        self._seq = {"left": 0, "right": 0}
        self._last_rx_seq = {"left": 0, "right": 0}

    def stop(self) -> None:
        self._stop.set()

    def _open_sockets(self) -> None:
        if self.mode == "sim":
            self.policy_socket.parent.mkdir(parents=True, exist_ok=True)
            if self.policy_socket.exists():
                self.policy_socket.unlink()
            rx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            rx.bind(str(self.policy_socket))
            os.chmod(self.policy_socket, 0o666)
            rx.setblocking(False)
            self._rx_sock = rx
            self._bound_rx_path = self.policy_socket

            tx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            tx.setblocking(False)
            self._tx_sock = tx
        else:
            # Mirror mode binds its own VL1S listener socket
            self.vl1s_socket.parent.mkdir(parents=True, exist_ok=True)
            if self.vl1s_socket.exists():
                self.vl1s_socket.unlink()
            rx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            rx.bind(str(self.vl1s_socket))
            os.chmod(self.vl1s_socket, 0o666)
            rx.setblocking(False)
            self._rx_sock = rx
            self._bound_rx_path = self.vl1s_socket

    def _close_sockets(self) -> None:
        if self._rx_sock is not None:
            try:
                self._rx_sock.close()
            finally:
                self._rx_sock = None
        if self._tx_sock is not None:
            try:
                self._tx_sock.close()
            finally:
                self._tx_sock = None
        if self._bound_rx_path is not None:
            self._bound_rx_path.unlink(missing_ok=True)
            self._bound_rx_path = None

    def _broadcast_vl1s(self) -> None:
        if self._tx_sock is None:
            return
        st = self.twin.get_state()
        for side in ("left", "right"):
            self._seq[side] += 1
            s = st[side]
            q8 = [*list(s["q_rad"]), float(s["j8_rad"])]
            pkt = encode_vl1s_packet(side, self._seq[side], q8, q8)
            for dest in (self.vl1s_socket, self.web_vl1s_socket):
                if dest is None:
                    continue
                with contextlib.suppress(OSError):
                    self._tx_sock.sendto(pkt, str(dest))

    def run_once_poll(self) -> int:
        """Drain pending socket packets and step/sync the twin once; returns packets processed."""
        processed = 0
        if self._rx_sock is not None:
            expected = _OAP1_MAGIC if self.mode == "sim" else _VL1S_MAGIC
            while True:
                try:
                    payload = self._rx_sock.recv(512)
                except BlockingIOError:
                    break
                except OSError:
                    break
                decoded = decode_wire_packet(payload, expected)
                if decoded is None:
                    continue
                side, seq, _mono, first, second = decoded
                if seq <= self._last_rx_seq[side]:
                    continue
                self._last_rx_seq[side] = seq
                processed += 1
                if self.mode == "sim":
                    g_frac = self.twin.kinematics.j8_rad_to_gripper_open_frac(side, first[7])
                    self.twin.command_side(side, first[:7], gripper_open_frac=g_frac)
                else:
                    # Mirror mode: `second` carries follower_q_rad[8]
                    g_frac = self.twin.kinematics.j8_rad_to_gripper_open_frac(side, second[7])
                    cur = self.twin.get_state()
                    if side == "left":
                        self.twin.set_bimanual_state(
                            second[:7],
                            cur["right"]["q_rad"],
                            g_frac,
                            cur["right"]["gripper_open_frac"],
                        )
                    else:
                        self.twin.set_bimanual_state(
                            cur["left"]["q_rad"],
                            second[:7],
                            cur["left"]["gripper_open_frac"],
                            g_frac,
                        )
        if self.mode == "sim":
            self.twin.step(1.0 / self.rate_hz)
        return processed

    def serve_forever(self) -> int:
        self._open_sockets()
        dt = 1.0 / self.rate_hz
        vl1s_period = 0.01  # 100 Hz
        last_vl1s = 0.0
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop.set()

        try:
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, _handle_sig)
                signal.signal(signal.SIGTERM, _handle_sig)
            if self.mode == "sim":
                print(
                    f"[PASS] OpenArm MuJoCo Sim2Real twin listening OAP1={self.policy_socket} "
                    f"-> VL1S={self.vl1s_socket} (+web={self.web_vl1s_socket})",
                    flush=True,
                )
            else:
                print(
                    f"[PASS] OpenArm MuJoCo Real2Sim mirror listening VL1S={self.vl1s_socket}",
                    flush=True,
                )
            while not self._stop.is_set():
                t0 = time.monotonic()
                self.run_once_poll()
                if self.mode == "sim" and (t0 - last_vl1s) >= vl1s_period:
                    self._broadcast_vl1s()
                    last_vl1s = t0
                sleep_s = dt - (time.monotonic() - t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        finally:
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            self._close_sockets()
            self.twin.close()
        return 0
