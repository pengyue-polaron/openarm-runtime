"""Passive CAN evidence for a managed collection session."""

from __future__ import annotations

import errno
import json
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType

from ..configuration import SystemConfig

_CAN_ERR_FLAG = 0x20000000
_CAN_EFF_FLAG = 0x80000000
_CAN_RTR_FLAG = 0x40000000
_CAN_SFF_MASK = 0x7FF
_CAN_ERR_MASK = 0x1FFFFFFF


def _link_state(interface: str) -> dict[str, object]:
    result = subprocess.run(
        ("ip", "-details", "-statistics", "-json", "link", "show", interface),
        capture_output=True,
        text=True,
        timeout=2,
        check=True,
    )
    link = json.loads(result.stdout)[0]
    can = link.get("linkinfo", {}).get("info_data", {})
    return {
        "operstate": link.get("operstate"),
        "state": can.get("state"),
        "berr_counter": can.get("berr_counter"),
        "xstats": link.get("linkinfo", {}).get("info_xstats"),
        "stats64": link.get("stats64"),
        "parentdev": link.get("parentdev"),
    }


class CollectionCanDiagnostic:
    """Read one SocketCAN interface without sending frames or owning the motors."""

    def __init__(self, config: SystemConfig, interface: str, root: Path) -> None:
        self.interface = interface
        self.root = root
        self._names = {motor.receive_id: motor.name for motor in config.motors}
        self._socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._sampler: threading.Thread | None = None
        self._stop = threading.Event()
        self._seen: dict[int, int] = {}
        self._counts: dict[int, int] = {}
        self._events: list[dict[str, object]] = []
        self._history: deque[dict[str, object]] = deque(maxlen=120)
        self._lock = threading.Lock()
        self._error: str | None = None

    def __enter__(self) -> CollectionCanDiagnostic:
        self.root.mkdir(parents=True, exist_ok=False)
        sock: socket.socket | None = None
        try:
            sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
            sock.setsockopt(
                socket.SOL_CAN_RAW,
                2,  # CAN_RAW_ERR_FILTER (not exposed by every Python build)
                struct.pack("=I", _CAN_ERR_MASK),
            )
            sock.settimeout(0.25)
            sock.bind((self.interface,))
            self._socket = sock
        except BaseException:
            if sock is not None:
                sock.close()
            raise
        self._thread = threading.Thread(
            target=self._read, name="vlai-collection-can-diagnostic", daemon=True
        )
        self._thread.start()
        self._sampler = threading.Thread(
            target=self._sample, name="vlai-collection-can-state", daemon=True
        )
        self._sampler.start()
        return self

    def _sample(self) -> None:
        while not self._stop.is_set():
            try:
                link = _link_state(self.interface)
            except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
                link = {"read_error": repr(exc)}
            with self._lock:
                now = time.monotonic_ns()
                ages = {
                    name: (
                        round((now - self._seen[response_id]) / 1_000_000, 2)
                        if response_id in self._seen
                        else None
                    )
                    for response_id, name in self._names.items()
                }
                self._history.append(
                    {
                        "monotonic_ns": now,
                        "realtime_ns": time.time_ns(),
                        "link": link,
                        "motor_age_ms": ages,
                    }
                )
            self._stop.wait(0.5)

    def _read(self) -> None:
        assert self._socket is not None
        while not self._stop.is_set():
            try:
                frame = self._socket.recv(72)
            except TimeoutError:
                continue
            except OSError as exc:
                if exc.errno == errno.ENETDOWN:
                    self._stop.wait(0.1)
                    continue
                if not self._stop.is_set():
                    self._error = repr(exc)
                return
            if len(frame) not in (16, 72):
                continue
            can_id = struct.unpack_from("=I", frame)[0]
            now = time.monotonic_ns()
            with self._lock:
                if can_id & _CAN_ERR_FLAG:
                    self._events.append(
                        {
                            "monotonic_ns": now,
                            "realtime_ns": time.time_ns(),
                            "error_class": f"0x{can_id & _CAN_ERR_MASK:08x}",
                            "payload_hex": frame[8:16].hex(),
                        }
                    )
                elif not can_id & (_CAN_EFF_FLAG | _CAN_RTR_FLAG):
                    response_id = can_id & _CAN_SFF_MASK
                    if response_id in self._names:
                        self._seen[response_id] = now
                        self._counts[response_id] = self._counts.get(response_id, 0) + 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        fault_ns = time.monotonic_ns()
        # Sample the link before the diagnostic socket is closed; the runtime may
        # already have brought the link down during its own fault cleanup.
        try:
            link = _link_state(self.interface)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as link_exc:
            link = {"read_error": repr(link_exc)}
        self._stop.set()
        if self._sampler is not None:
            self._sampler.join(timeout=3)
        if self._thread is not None:
            self._thread.join(timeout=1)
        if self._socket is not None:
            self._socket.close()
        with self._lock:
            motors = {
                name: {
                    "response_id": response_id,
                    "frames": self._counts.get(response_id, 0),
                    "last_seen_ms_before_exit": (
                        round((fault_ns - self._seen[response_id]) / 1_000_000, 2)
                        if response_id in self._seen
                        else None
                    ),
                }
                for response_id, name in self._names.items()
            }
            events = list(self._events)
            history = list(self._history)
        report = {
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "interface": self.interface,
            "exception": f"{type(exc).__name__}: {exc}" if exc is not None else None,
            "monitor_error": self._error,
            "link_at_exit": link,
            "motor_responses": motors,
            "can_error_frames": events,
            "recent_link_and_motor_history": history,
            "interpretation": "CAN error frames and missing responses can narrow the fault, but cannot prove a physical connector location.",
        }
        path = self.root / "can-fault.json"
        try:
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        except OSError as write_exc:
            print(f"[WARN] CAN diagnostic could not be saved: {write_exc}", flush=True)
            return
        if exc is not None or events or self._error:
            print(f"[WARN] CAN diagnostic saved: {path}", flush=True)
