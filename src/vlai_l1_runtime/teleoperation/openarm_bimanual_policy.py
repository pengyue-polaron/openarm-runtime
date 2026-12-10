"""Thin bimanual 150 Hz policy target client (`OAP1` Unix DGRAM) for OpenArm OSS.

Streams 8-DOF (J1-J7 + Gripper J8) left/right joint targets directly to:
    openarm_unified_150hz --side both --mode policy-exec --policy-socket /run/vlai-l1/openarm-policy.sock

Zero X-Air dependencies; exact 152-byte wire format verified against `PolicyTargetPacket`
in `openarm_unified_150hz/main.cpp`.
"""

from __future__ import annotations

import math
import os
import socket
import struct
import time
from collections.abc import Sequence
from pathlib import Path

DEFAULT_POLICY_SOCKET = Path(
    os.environ.get("VLAI_OPENARM_POLICY_SOCKET", "/run/vlai-l1/openarm-policy.sock")
)

_OAP1_STRUCT = struct.Struct("<4sHBBQQ8d8d")
_OAP1_MAGIC = b"OAP1"
_OAP1_VERSION = 1
_SIDE_CODE = {"left": 0, "right": 1}


def encode_oap1_packet(
    side: str,
    sequence: int,
    q_rad: Sequence[float],
    dq_rad_s: Sequence[float] | None = None,
    *,
    monotonic_ns: int | None = None,
) -> bytes:
    """Pack one 152-byte OAP1 bimanual policy target datagram."""
    if side not in _SIDE_CODE:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if sequence < 0:
        raise ValueError("sequence must be non-negative")
    if len(q_rad) != 8:
        raise ValueError(f"q_rad must have 8 elements (J1-J7 + J8), got {len(q_rad)}")
    dq = (0.0,) * 8 if dq_rad_s is None else tuple(dq_rad_s)
    if len(dq) != 8:
        raise ValueError(f"dq_rad_s must have 8 elements, got {len(dq)}")
    q_vals = tuple(float(v) for v in q_rad)
    dq_vals = tuple(float(v) for v in dq)
    if not all(math.isfinite(v) for v in (*q_vals, *dq_vals)):
        raise ValueError("OAP1 target values must be finite")
    stamp = time.monotonic_ns() if monotonic_ns is None else monotonic_ns
    return _OAP1_STRUCT.pack(
        _OAP1_MAGIC,
        _OAP1_VERSION,
        _SIDE_CODE[side],
        0,
        sequence,
        stamp,
        *q_vals,
        *dq_vals,
    )


class OpenArmBimanualPolicyClient:
    """Non-blocking Unix DGRAM sender for bimanual OpenArm 150 Hz policy-exec."""

    def __init__(self, socket_path: Path = DEFAULT_POLICY_SOCKET, *, initial_seq: int = 0) -> None:
        self._path = str(socket_path)
        self._socket: socket.socket | None = None
        self._seq = {"left": int(initial_seq), "right": int(initial_seq)}

    def __enter__(self) -> OpenArmBimanualPolicyClient:
        if self._socket is not None:
            raise RuntimeError("policy client is already open")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        sock.setblocking(False)
        self._socket = sock
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        if self._socket is not None:
            try:
                self._socket.close()
            finally:
                self._socket = None

    def send_side(
        self,
        side: str,
        q_rad: Sequence[float],
        dq_rad_s: Sequence[float] | None = None,
    ) -> int:
        if self._socket is None:
            raise RuntimeError("policy client is not open; use as a context manager")
        self._seq[side] += 1
        seq = self._seq[side]
        payload = encode_oap1_packet(side, seq, q_rad, dq_rad_s)
        self._socket.sendto(payload, self._path)
        return seq

    def send_bimanual(
        self,
        left_q_rad: Sequence[float],
        right_q_rad: Sequence[float],
        *,
        left_dq_rad_s: Sequence[float] | None = None,
        right_dq_rad_s: Sequence[float] | None = None,
    ) -> tuple[int, int]:
        return (
            self.send_side("left", left_q_rad, left_dq_rad_s),
            self.send_side("right", right_q_rad, right_dq_rad_s),
        )

    def send_bimanual_degrees(
        self,
        left_q_deg: Sequence[float],
        right_q_deg: Sequence[float],
        *,
        left_dq_deg_s: Sequence[float] | None = None,
        right_dq_deg_s: Sequence[float] | None = None,
    ) -> tuple[int, int]:
        return self.send_bimanual(
            tuple(math.radians(v) for v in left_q_deg),
            tuple(math.radians(v) for v in right_q_deg),
            left_dq_rad_s=(
                None if left_dq_deg_s is None else tuple(math.radians(v) for v in left_dq_deg_s)
            ),
            right_dq_rad_s=(
                None if right_dq_deg_s is None else tuple(math.radians(v) for v in right_dq_deg_s)
            ),
        )
