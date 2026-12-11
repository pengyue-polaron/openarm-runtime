"""Open-source OpenArm 150 Hz unified C++ runtime session for openarm-runtime.

Drives all selected OpenArm arms from ONE
single-threaded C++17 process (`openarm_unified_150hz`), publishes 152-byte VL1S
state packets at 100 Hz, supports ADJUST_POSITION via Unix stream control socket,
and performs verified parallel 8/8 DISABLED shutdown with zero X-Air SDK linkage.
"""

from __future__ import annotations

import os
import resource
import signal
import socket
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

from .. import console

if TYPE_CHECKING:
    from ..collection.configuration import CollectionConfig
    from . import TeleopStateReceiver

_REPO_ROOT = Path(__file__).resolve().parents[3]
_IN_REPO_INSTALL = _REPO_ROOT / "cpp/install/bin"
_EXT_INSTALL = (
    Path(os.environ.get("OPENARM_OSS_ROOT", str(Path.home() / "openarm-oss"))) / "install/bin"
)
_REPO_OPENARM_CONFIG = _REPO_ROOT / "configs/openarm/calibrated_openarm_params.json"


def _resolve_default_tool(env_keys: tuple[str, ...], filename: str) -> Path:
    for key in env_keys:
        val = os.environ.get(key)
        if val:
            return Path(val)
    for base in (_IN_REPO_INSTALL, _EXT_INSTALL):
        cand = base / filename
        if cand.is_file():
            return cand
    return _IN_REPO_INSTALL / filename


DEFAULT_OPENARM_BIN = _resolve_default_tool(
    ("OPENARM_BIN", "VLAI_OPENARM_BIN"), "openarm_unified_150hz"
)
DEFAULT_OPENARM_BRINGUP = _resolve_default_tool(
    ("OPENARM_BRINGUP", "VLAI_OPENARM_BRINGUP"), "bringup_can_150hz.sh"
)
DEFAULT_OPENARM_CONFIG = Path(
    os.environ.get(
        "OPENARM_CONFIG",
        os.environ.get("VLAI_OPENARM_CONFIG", str(_REPO_OPENARM_CONFIG)),
    )
)
CONTROL_SOCKET_PATH = Path("/run/openarm/openarm-control.sock")


def _has_unprivileged_rt(rt_priority: int) -> bool:
    if os.geteuid() == 0:
        return True
    try:
        soft_rt, _hard_rt = resource.getrlimit(resource.RLIMIT_RTPRIO)
        return soft_rt >= max(1, rt_priority)
    except (AttributeError, OSError, ValueError):
        return False


def _runtime_sudo_prefix(rt_priority: int) -> tuple[str, ...]:
    if os.geteuid() == 0 or _has_unprivileged_rt(rt_priority):
        return ()
    return ("sudo", "-n")


def _side_flag(sides: tuple[str, ...]) -> str:
    if sides == ("left", "right"):
        return "both"
    if sides in (("left",), ("right",)):
        return sides[0]
    raise ValueError(f"unsupported teleoperation sides: {sides!r}")


def _can_interfaces_for_sides(sides: tuple[str, ...]) -> tuple[str, ...]:
    if sides == ("left", "right"):
        return ("can0", "can1", "can2", "can3")
    if sides == ("left",):
        return ("can1", "can3")
    if sides == ("right",):
        return ("can0", "can2")
    raise ValueError(f"unsupported teleoperation sides: {sides!r}")


def _pump_output(stream, buffer: deque[str]) -> None:
    try:
        for raw_line in stream:
            line = raw_line.rstrip()
            if line:
                buffer.append(line)
    finally:
        stream.close()


class ManagedOpenArmRuntime:
    """Single-process 150 Hz OpenArm OSS runtime matching RuntimeSession."""

    def __init__(
        self,
        config: CollectionConfig,
        *,
        binary: Path = DEFAULT_OPENARM_BIN,
        bringup_script: Path = DEFAULT_OPENARM_BRINGUP,
        openarm_config: Path = DEFAULT_OPENARM_CONFIG,
        home_first: bool = True,
        park_on_exit: bool = True,
        no_right_ft: bool | None = None,
    ) -> None:
        self._config = config
        self._sides = config.teleoperation_sides
        self._binary = Path(binary)
        self._bringup_script = Path(bringup_script)
        self._openarm_config = Path(openarm_config)
        self._home_first = home_first
        self._park_on_exit = park_on_exit
        if no_right_ft is None:
            no_right_ft = not config.system.ft_sensor.enabled
        self._no_right_ft = no_right_ft
        self._sudo = _runtime_sudo_prefix(config.system.teleoperation.rt_priority)
        self._process: subprocess.Popen[str] | None = None
        self._output: deque[str] = deque(maxlen=60)
        self._pump: threading.Thread | None = None

    @staticmethod
    def authorize() -> None:
        if _has_unprivileged_rt(20) and os.access("/run/openarm", os.W_OK | os.X_OK):
            return
        if os.geteuid() != 0:
            try:
                subprocess.run(
                    ("sudo", "-n", "true"),
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    "managed OpenArm lifecycle requires either RT limits (limits.d/99-openarm-rt.conf "
                    "+ writable /run/openarm) or working passwordless sudo"
                ) from exc

    def _build_command(self) -> tuple[str, ...]:
        system = self._config.system
        cmd = [
            *self._sudo,
            str(self._binary),
            "--config",
            str(self._openarm_config),
            "--side",
            _side_flag(self._sides),
            "--mode",
            "teleop",
            "--vl1s-socket",
            str(system.teleoperation.state_socket_path),
            "--control-socket",
            str(CONTROL_SOCKET_PATH),
            "--rt-priority",
            str(system.teleoperation.rt_priority),
        ]
        if self._home_first:
            cmd.append("--home-first")
        if self._park_on_exit:
            cmd.append("--park-on-exit")
        if self._no_right_ft:
            cmd.append("--no-right-ft")
        return tuple(cmd)

    def __enter__(self) -> ManagedOpenArmRuntime:
        if self._process is not None:
            raise RuntimeError("OpenArm runtime is already active")
        if not self._binary.is_file():
            raise RuntimeError(f"OpenArm unified binary missing: {self._binary}")
        if not self._openarm_config.is_file():
            raise RuntimeError(f"OpenArm config missing: {self._openarm_config}")
        if self._bringup_script.is_file():
            console.step("Configuring SocketCAN FD (1M/5M) & USB-port identity via OpenArm OSS")
            subprocess.run(
                (str(self._bringup_script), *_can_interfaces_for_sides(self._sides)),
                check=True,
            )
        # Ensure /run/openarm exists and is writable for VL1S + control socket.
        run_dir = CONTROL_SOCKET_PATH.parent
        if not (run_dir.is_dir() and os.access(run_dir, os.W_OK | os.X_OK)):
            subprocess.run(
                (*self._sudo, "install", "-d", "-m", "0775", str(run_dir)),
                check=True,
            )
        console.step(f"Starting OpenArm OSS 150 Hz unified teleop · side={_side_flag(self._sides)}")
        self._process = subprocess.Popen(
            self._build_command(),
            cwd=str(_REPO_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        if self._process.stdout is None:
            self._stop()
            raise RuntimeError("OpenArm unified process has no stdout stream")
        self._pump = threading.Thread(
            target=_pump_output,
            args=(self._process.stdout, self._output),
            name="vlai-openarm-output",
            daemon=True,
        )
        self._pump.start()
        return self

    def wait_until_ready(self, receiver: TeleopStateReceiver) -> None:
        timeout_s = self._config.system.teleoperation.startup_timeout_s
        deadline = time.monotonic() + timeout_s
        status = console.LiveStatusLine()
        try:
            while True:
                self.require_running()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"OpenArm OSS teleoperation did not emit fresh VL1S within {timeout_s:.1f}s"
                    )
                status.update(
                    f"Waiting for OpenArm OSS 150 Hz VL1S · {timeout_s - remaining:4.1f}s"
                )
                sample = receiver.receive(timeout_s=min(0.25, remaining))
                if sample is not None:
                    status.close()
                    console.success(
                        f"OpenArm OSS 150 Hz state is fresh · sides={','.join(self._sides)}"
                    )
                    return
        finally:
            status.close()

    def adjust_position(self, receiver: TeleopStateReceiver) -> None:
        self.require_running()
        console.step("Resetting OpenArm OSS arms to v4 desk-safe READY pose")
        timeout_s = self._config.system.teleoperation.startup_timeout_s
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(timeout_s)
        try:
            client.connect(str(CONTROL_SOCKET_PATH))
            client.sendall(b"ADJUST_POSITION\n")
            client.shutdown(socket.SHUT_WR)
            chunks: list[bytes] = []
            while True:
                chunk = client.recv(1024)
                if not chunk:
                    break
                chunks.append(chunk)
            resp = b"".join(chunks).decode("utf-8", errors="replace").strip()
        finally:
            client.close()
        if resp != "OK":
            raise RuntimeError(f"OpenArm ADJUST_POSITION failed: {resp or 'empty response'}")
        self.require_running()
        receiver.reset_pairing()
        deadline = time.monotonic() + min(timeout_s, 10.0)
        while time.monotonic() < deadline:
            self.require_running()
            if receiver.receive(timeout_s=0.25) is not None:
                console.success("OpenArm OSS Reset complete; fresh 100 Hz VL1S resumed")
                return
        raise TimeoutError("OpenArm OSS VL1S did not resume after ADJUST_POSITION")

    def require_running(self) -> None:
        if self._process is None:
            raise RuntimeError("OpenArm runtime is not running")
        code = self._process.poll()
        if code is not None:
            detail = self._output[-1] if self._output else "no output"
            raise RuntimeError(f"OpenArm unified exited unexpectedly (rc={code}): {detail}")

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop(raise_on_error=exc_type is None)

    def _signal_pgid(self, pgid: int, sig: signal.Signals) -> None:
        if self._sudo:
            sig_name = sig.name.removeprefix("SIG")
            subprocess.run(
                (*self._sudo, "kill", f"-{sig_name}", "--", f"-{pgid}"),
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            os.killpg(pgid, sig)

    def _stop(self, *, raise_on_error: bool = False) -> None:
        proc = self._process
        if proc is None:
            return
        forced_kill = False
        rc: int | None = None
        try:
            if proc.poll() is None:
                pgid = os.getpgid(proc.pid)
                # 1st SIGINT to process group -> graceful v4 reverse park + parallel 8/8 DISABLED.
                self._signal_pgid(pgid, signal.SIGINT)
                wait_s = float(self._config.system.teleoperation.shutdown_timeout_s)
                if self._park_on_exit:
                    wait_s = max(wait_s, 15.0)
                try:
                    proc.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    # 2nd SIGINT skips park -> instant <1ms parallel disable!
                    self._signal_pgid(pgid, signal.SIGINT)
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        forced_kill = True
                        self._signal_pgid(pgid, signal.SIGKILL)
                        proc.wait(timeout=2.0)
            rc = proc.returncode
        finally:
            if self._pump is not None:
                self._pump.join(timeout=2.0)
            self._process = None
            self._pump = None
        if not forced_kill and rc == 0:
            console.success("OpenArm OSS 150 Hz teleoperation stopped (verified 8/8 DISABLED)")
            return
        detail = self._output[-1] if self._output else "no output"
        msg = (
            f"OpenArm OSS shutdown did not verify clean disable "
            f"(rc={rc}, forced_kill={forced_kill}): {detail}"
        )
        console.warning(msg)
        if raise_on_error:
            raise RuntimeError(msg)
