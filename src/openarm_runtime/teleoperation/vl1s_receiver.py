"""Pure-Python Unix DGRAM receiver for OpenArm 152-byte VL1S state packets."""

from __future__ import annotations

import math
import select
import socket
import stat
import struct
import time
from collections import deque
from dataclasses import dataclass

from ..configuration import MOTOR_NAMES, SIDES, SystemConfig
from ..contracts import NamedJointVector, SampleMetadata, feature_names_for_sides

_PACKET = struct.Struct("<4sHBBQQ16d")
_MAGIC = b"VL1S"
_PROTOCOL_VERSION = 1
_SIDE_BY_CODE = {0: "left", 1: "right"}


def _monotonic_seconds() -> float:
    return time.monotonic()


def _require_timeout(value: object) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("timeout_s must be finite and non-negative")


@dataclass(frozen=True)
class TeleopStatePacket:
    side: str
    source_sequence: int
    monotonic_ns: int
    leader_radians: tuple[float, ...]
    follower_radians: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.side not in SIDES:
            raise ValueError(f"unknown VL1S side: {self.side!r}")
        for label, value in (
            ("source_sequence", self.source_sequence),
            ("monotonic_ns", self.monotonic_ns),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"VL1S {label} must be a non-negative integer")
        for label, vector in (
            ("leader", self.leader_radians),
            ("follower", self.follower_radians),
        ):
            if len(vector) != len(MOTOR_NAMES):
                raise ValueError(f"VL1S {label} state must contain exactly 8 positions")
            if any(not math.isfinite(value) for value in vector):
                raise ValueError(f"VL1S {label} state must be finite")

    @classmethod
    def decode(cls, payload: bytes) -> TeleopStatePacket:
        if not isinstance(payload, bytes) or len(payload) != _PACKET.size:
            raise ValueError(f"VL1S packet must contain exactly {_PACKET.size} bytes")
        magic, version, side_code, reserved, sequence, timestamp, *positions = _PACKET.unpack(
            payload
        )
        if magic != _MAGIC:
            raise ValueError("VL1S packet magic is invalid")
        if version != _PROTOCOL_VERSION:
            raise ValueError(f"unsupported VL1S packet version: {version}")
        if reserved != 0:
            raise ValueError("VL1S packet reserved byte must be zero")
        try:
            side = _SIDE_BY_CODE[side_code]
        except KeyError as exc:
            raise ValueError(f"unknown VL1S packet side code: {side_code}") from exc
        return cls(side, sequence, timestamp, tuple(positions[:8]), tuple(positions[8:]))


class Vl1sBimanualAssembler:
    """Combine fresh left/right VL1S packets into named degree-valued vectors."""

    def __init__(self, *, max_side_skew_s: float) -> None:
        if (
            isinstance(max_side_skew_s, bool)
            or not isinstance(max_side_skew_s, (int, float))
            or not math.isfinite(max_side_skew_s)
            or max_side_skew_s <= 0
        ):
            raise ValueError("max_side_skew_s must be finite and positive")
        self._max_side_skew_ns = int(max_side_skew_s * 1_000_000_000)
        self._latest: dict[str, TeleopStatePacket] = {}
        self._last_received: dict[str, int] = {}
        self._missing = dict.fromkeys(SIDES, 0)
        self._last_emitted: dict[str, int] = {}
        self._output_sequence = 0

    def accept(self, packet: TeleopStatePacket) -> tuple[NamedJointVector, NamedJointVector] | None:
        if not isinstance(packet, TeleopStatePacket):
            raise TypeError("Vl1sBimanualAssembler requires TeleopStatePacket")
        previous = self._last_received.get(packet.side)
        if previous is not None and packet.source_sequence <= previous:
            raise ValueError(f"non-increasing VL1S sequence for {packet.side}")
        if previous is not None:
            self._missing[packet.side] += packet.source_sequence - previous - 1
        self._last_received[packet.side] = packet.source_sequence
        self._latest[packet.side] = packet
        if len(self._latest) != len(SIDES):
            return None
        left = self._latest["left"]
        right = self._latest["right"]
        if (
            self._last_emitted.get("left") == left.source_sequence
            and self._last_emitted.get("right") == right.source_sequence
        ):
            return None
        if abs(left.monotonic_ns - right.monotonic_ns) > self._max_side_skew_ns:
            return None
        self._last_emitted["left"] = left.source_sequence
        self._last_emitted["right"] = right.source_sequence
        self._output_sequence += 1
        metadata = SampleMetadata(
            source_sequence=self._output_sequence,
            monotonic_ns=max(left.monotonic_ns, right.monotonic_ns),
            side_packets=tuple(
                (p.side, p.source_sequence, p.monotonic_ns, self._missing[p.side])
                for p in (left, right)
            ),
        )
        names = feature_names_for_sides(SIDES)
        follower = NamedJointVector(
            values=dict(
                zip(
                    names,
                    (math.degrees(v) for v in (*left.follower_radians, *right.follower_radians)),
                    strict=True,
                )
            ),
            metadata=metadata,
            feature_names=names,
        )
        leader = NamedJointVector(
            values=dict(
                zip(
                    names,
                    (math.degrees(v) for v in (*left.leader_radians, *right.leader_radians)),
                    strict=True,
                )
            ),
            metadata=metadata,
            feature_names=names,
        )
        return follower, leader


class Vl1sSingleSideAssembler:
    """Convert one side of VL1S packets into named degree-valued vectors."""

    def __init__(self, side: str) -> None:
        if side not in SIDES:
            raise ValueError(f"unknown VL1S side: {side!r}")
        self._side = side
        self._names = feature_names_for_sides((side,))
        self._last_received: int | None = None
        self._output_sequence = 0

    def accept(self, packet: TeleopStatePacket) -> tuple[NamedJointVector, NamedJointVector] | None:
        if not isinstance(packet, TeleopStatePacket):
            raise TypeError("Vl1sSingleSideAssembler requires TeleopStatePacket")
        if packet.side != self._side:
            return None
        if self._last_received is not None and packet.source_sequence <= self._last_received:
            raise ValueError(f"non-increasing VL1S sequence for {packet.side}")
        self._last_received = packet.source_sequence
        self._output_sequence += 1
        metadata = SampleMetadata(
            source_sequence=self._output_sequence,
            monotonic_ns=packet.monotonic_ns,
        )
        follower = NamedJointVector(
            values=dict(
                zip(
                    self._names,
                    (math.degrees(v) for v in packet.follower_radians),
                    strict=True,
                )
            ),
            metadata=metadata,
            feature_names=self._names,
        )
        leader = NamedJointVector(
            values=dict(
                zip(
                    self._names,
                    (math.degrees(v) for v in packet.leader_radians),
                    strict=True,
                )
            ),
            metadata=metadata,
            feature_names=self._names,
        )
        return follower, leader


class TeleopStateReceiver:
    """Own the configured Unix datagram endpoint and emit selected named vectors."""

    def __init__(self, config: SystemConfig, *, sides: tuple[str, ...] = SIDES) -> None:
        if not isinstance(config, SystemConfig):
            raise TypeError("TeleopStateReceiver requires SystemConfig")
        feature_names_for_sides(sides)
        self._path = config.teleoperation.state_socket_path
        self._max_side_skew_s = config.teleoperation.max_side_skew_s
        self._sides = sides
        self._assembler = self._new_assembler()
        self._history: deque[tuple[NamedJointVector, NamedJointVector]] = deque(maxlen=200)
        self._socket: socket.socket | None = None
        self._socket_inode: int | None = None

    def _new_assembler(self) -> Vl1sBimanualAssembler | Vl1sSingleSideAssembler:
        if len(self._sides) == 1:
            return Vl1sSingleSideAssembler(self._sides[0])
        return Vl1sBimanualAssembler(max_side_skew_s=self._max_side_skew_s)

    def __enter__(self) -> TeleopStateReceiver:
        if self._socket is not None:
            raise RuntimeError("VL1S state receiver is already open")
        if not self._path.parent.is_dir():
            raise FileNotFoundError(f"VL1S state socket directory is missing: {self._path.parent}")
        if self._path.exists() or self._path.is_symlink():
            raise FileExistsError(f"VL1S state socket path is already in use: {self._path}")
        receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK)
        try:
            receiver.bind(str(self._path))
            identity = self._path.lstat()
            if not stat.S_ISSOCK(identity.st_mode):
                raise RuntimeError("bound VL1S state endpoint is not a socket")
        except BaseException:
            receiver.close()
            raise
        self._socket = receiver
        self._socket_inode = identity.st_ino
        return self

    def receive(self, *, timeout_s: float) -> tuple[NamedJointVector, NamedJointVector] | None:
        _require_timeout(timeout_s)
        deadline = _monotonic_seconds() + timeout_s
        while True:
            remaining = max(0.0, deadline - _monotonic_seconds())
            packet = self.receive_packet(timeout_s=remaining)
            if packet is None:
                return None
            result = self._assembler.accept(packet)
            if result is not None:
                self._history.append(result)
                return result
            if _monotonic_seconds() >= deadline:
                return None

    def receive_packet(self, *, timeout_s: float) -> TeleopStatePacket | None:
        if self._socket is None:
            raise RuntimeError("VL1S state receiver is not open")
        _require_timeout(timeout_s)
        readable, _, _ = select.select((self._socket,), (), (), timeout_s)
        if not readable:
            return None
        return TeleopStatePacket.decode(self._socket.recv(_PACKET.size + 1))

    def receive_closest(
        self,
        *,
        target_monotonic_ns: int,
        timeout_s: float,
    ) -> tuple[NamedJointVector, NamedJointVector] | None:
        """Return the queued complete pair closest to the requested sample time."""
        if (
            isinstance(target_monotonic_ns, bool)
            or not isinstance(target_monotonic_ns, int)
            or target_monotonic_ns < 0
        ):
            raise ValueError("target_monotonic_ns must be a non-negative integer")
        _require_timeout(timeout_s)
        while True:
            packet = self.receive_packet(timeout_s=0)
            if packet is None:
                break
            candidate = self._assembler.accept(packet)
            if candidate is not None:
                self._history.append(candidate)
        if not self._history:
            first = self.receive(timeout_s=timeout_s)
            if first is None:
                return None
        # If the newest buffered state is still older than target_monotonic_ns, wait briefly for
        # fresher robot state so we straddle the camera exposure timestamp accurately.
        if self._history[-1][0].metadata.monotonic_ns < target_monotonic_ns:
            wait_deadline = _monotonic_seconds() + min(timeout_s, 0.03)
            while (
                self._history[-1][0].metadata.monotonic_ns < target_monotonic_ns
                and _monotonic_seconds() < wait_deadline
            ):
                rem = max(0.0, wait_deadline - _monotonic_seconds())
                if self.receive(timeout_s=min(rem, 0.01)) is None:
                    break
        closest: tuple[NamedJointVector, NamedJointVector] | None = None
        closest_key: tuple[int, int] | None = None
        for candidate in self._history:
            timestamp_ns = candidate[0].metadata.monotonic_ns
            key = (abs(timestamp_ns - target_monotonic_ns), -timestamp_ns)
            if closest_key is None or key < closest_key:
                closest = candidate
                closest_key = key
        return closest

    def reset_pairing(self) -> None:
        """Discard queued packets after a deliberate control-loop restart."""
        if self._socket is None:
            raise RuntimeError("VL1S state receiver is not open")
        self._history.clear()
        while True:
            readable, _, _ = select.select((self._socket,), (), (), 0)
            if not readable:
                break
            self._socket.recv(_PACKET.size + 1)
        self._assembler = self._new_assembler()

    def __exit__(self, exc_type, exc, traceback) -> None:
        receiver, self._socket = self._socket, None
        if receiver is not None:
            receiver.close()
        try:
            identity = self._path.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISSOCK(identity.st_mode) and identity.st_ino == self._socket_inode:
            self._path.unlink()
        self._socket_inode = None
