"""One-command start/stop/auto-lease lifecycle manager for remote 4090 inference services.

Manages remote `systemd --user` policy services on `work-pc` (RTX 4090, capped at
`MemoryMax=30G, MemorySwapMax=0` per `shared-4090-usage.md`) paired with local
Jetson `tmux` SSH port-forward tunnels so starting an inference run brings up the
4090 service cleanly and ending (or Ctrl+C) immediately tears down the tunnel and
frees 4090 VRAM.

Strictly software/network only: never opens CAN interfaces or enables motors.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SSH_HOST = os.environ.get("VLAI_INFER_SSH_HOST", "work-pc")
DEFAULT_MEMORY_MAX = "30G"
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class InferenceProfile:
    """Declarative specification for one remote 4090 inference service."""

    name: str
    port: int
    unit: str
    tunnel_session: str
    remote_dir: str
    serve_cmd: str
    ssh_host: str = DEFAULT_SSH_HOST
    warmup_task: str | None = None
    sync_files: tuple[tuple[str, str], ...] = ()  # (repo_rel_src, remote_rel_dst)
    memory_max: str = DEFAULT_MEMORY_MAX
    protocol: str = "ws"  # "ws" or "http" 

    @property
    def unit_service(self) -> str:
        return self.unit if self.unit.endswith(".service") else f"{self.unit}.service"


INFERENCE_PROFILES: dict[str, InferenceProfile] = {
    "pi0": InferenceProfile(
        name="pi0",
        port=8808,
        unit="vlai-pi0-live",
        tunnel_session="vlai-pi0-tunnel",
        remote_dir="/data/research/pengyue/vlai-distance-inference-20261108",
        serve_cmd=(
            'source bin/env.sh; exec "$VLAI_PYTHON" bin/serve_native.py '
            '--kind pi0 --checkpoint "$VLAI_INFERENCE_ROOT/checkpoints/pi0-29999" --port 8808'
        ),
        warmup_task=None,
    ),
    "unified": InferenceProfile(
        name="unified",
        port=8809,
        unit="vlai-unified-live",
        tunnel_session="vlai-unified-tunnel",
        remote_dir="/data/research/pengyue/vlai-distance-inference-20261108",
        serve_cmd=(
            'source bin/env.sh; exec "$VLAI_PYTHON" bin/serve_native.py '
            '--kind unified --checkpoint "$VLAI_INFERENCE_ROOT/checkpoints/unified-29999" '
            "--port 8809 --history-capacity 16384"
        ),
        warmup_task="push-distance-unified",
    ),
    "pour": InferenceProfile(
        name="pour",
        port=8810,
        unit="vlai-pour-unified-live",
        tunnel_session="vlai-pour-unified-tunnel",
        remote_dir="/data/research/pengyue/vlai-pour-inference-20261112",
        serve_cmd=(
            'source bin/env.sh; exec "$VLAI_PYTHON" bin/serve_native.py '
            "--kind unified --task pour_sand --features bin/features.json "
            '--checkpoint "$VLAI_INFERENCE_ROOT/checkpoints/unified-pour-29999" '
            "--port 8810 --history-capacity 16384"
        ),
        warmup_task="pour-mass-unified",
        sync_files=(
            ("scripts/inference/serve_native.py", "bin/serve_native.py"),
            ("scripts/inference/pour_env.sh", "bin/env.sh"),
            ("configs/inference/pour_unified/features.json", "bin/features.json"),
        ),
    ),
    "wipe": InferenceProfile(
        name="wipe",
        port=8814,
        unit="vlai-wipe-unified-live",
        tunnel_session="vlai-wipe-unified-tunnel",
        remote_dir="/data/research/pengyue/vlai-wipe-unified-20261204",
        serve_cmd=(
            "source /data/research/pengyue/vlai-distance-inference-20261108/bin/env.sh; "
            'exec "$VLAI_PYTHON" /data/research/pengyue/vlai-distance-inference-20261108/bin/serve_native.py '
            "--kind unified --features bin/features.json "
            "--checkpoint /data/research/pengyue/vlai-wipe-unified-20261204/checkpoint "
            "--port 8814 --history-capacity 16384"
        ),
        warmup_task="wipe-board-unified",
        sync_files=(("configs/inference/wipe_board_unified/features.json", "bin/features.json"),),
    ),
    "graspgen": InferenceProfile(
        name="graspgen",
        port=8816,
        unit="vlai-graspgen-live",
        tunnel_session="vlai-graspgen-tunnel",
        remote_dir=os.environ.get("VLAI_GRASPGEN_REMOTE_DIR", "~/graspgen-service"),
        serve_cmd=(
            'export GRASPGENX_CHECKPOINT_DIR="$PWD/weights/GraspGenXModel"; '
            'export GRASPGENX_GRIPPER_CFG_DIR="$PWD/weights/gripper_descriptions"; '
            'exec "$PWD/GraspGenX/.venv/bin/python" '
            '"$PWD/serve_graspgenx.py" --host 127.0.0.1 --port 8816'
        ),
        warmup_task=None,
        protocol="http",
    ),
}


def get_profile(name: str) -> InferenceProfile:
    if name not in INFERENCE_PROFILES:
        valid = ", ".join(sorted(INFERENCE_PROFILES))
        raise ValueError(f"Unknown inference profile {name!r}; expected one of: {valid}")
    return INFERENCE_PROFILES[name]


def _ssh_cmd(host: str) -> list[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host]


def _resolve_remote_dir(ssh: list[str], remote_dir: str) -> str:
    """Expand leading `~` on the remote host so paths work with scp and systemd-run."""
    if remote_dir != "~" and not remote_dir.startswith("~/"):
        return remote_dir
    out = subprocess.run(
        [*ssh, 'printf %s "$HOME"'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not out:
        raise RuntimeError("Failed to resolve remote $HOME directory over SSH")
    return out if remote_dir == "~" else f"{out}/{remote_dir[2:]}" 


def _tcp_port_open(port: int, host: str = "127.0.0.1", timeout_s: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _remote_unit_state(profile: InferenceProfile) -> str:
    res = subprocess.run(
        [
            *_ssh_cmd(profile.ssh_host),
            f"systemctl --user is-active {shlex.quote(profile.unit_service)}",
        ],
        capture_output=True,
        text=True,
    )
    out = res.stdout.strip()
    if out:
        return out
    return "active" if res.returncode == 0 else "inactive"


def _tmux_session_alive(session: str) -> bool:
    return (
        subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
    )


def _query_remote_gpu(host: str = DEFAULT_SSH_HOST) -> str:
    res = subprocess.run(
        [
            *_ssh_cmd(host),
            "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return f"unreachable ({res.stderr.strip() or 'ssh error'})"
    return res.stdout.strip()


def _unpack_message(raw: bytes) -> Any:
    """Decode one msgpack-numpy payload from the remote policy WebSocket server."""
    import msgpack
    import numpy as np

    def _decode(item: Any) -> Any:
        if b"__ndarray__" in item or b"__npgeneric__" in item:
            dtype = np.dtype(item[b"dtype"])
            if dtype.kind not in "biuf":
                raise ValueError("non-numeric array dtype rejected")
            if b"__ndarray__" in item:
                shape = item[b"shape"]
                if (
                    not isinstance(shape, (list, tuple))
                    or len(shape) > 4
                    or any(type(n) is not int or n < 0 for n in shape)
                ):
                    raise ValueError("invalid prediction array shape")
                data = item[b"data"]
                if not isinstance(data, bytes) or math.prod(shape) * dtype.itemsize != len(data):
                    raise ValueError("prediction array buffer size mismatch")
                return np.frombuffer(data, dtype=dtype).reshape(shape)
            return dtype.type(item[b"data"])
        return item

    return msgpack.unpackb(raw, object_hook=_decode, strict_map_key=False)


def _verify_ws_handshake(port: int, *, timeout_s: float = 15.0) -> dict[str, Any]:
    """Connect over the local tunnel and verify the inference server's metadata handshake."""
    from websockets.sync.client import connect

    deadline = time.monotonic() + float(timeout_s)
    last_err: Exception | None = None
    while True:
        try:
            with connect(f"ws://127.0.0.1:{port}", open_timeout=5.0, close_timeout=2.0) as ws:
                raw = ws.recv(timeout=5.0)
                meta = (
                    _unpack_message(bytes(raw))
                    if isinstance(raw, (bytes, bytearray))
                    else {"raw": raw}
                )
                return dict(meta) if isinstance(meta, dict) else {"meta": meta}
        except Exception as exc:
            last_err = exc
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"WebSocket handshake failed on ws://127.0.0.1:{port}: {last_err}"
                ) from last_err
            time.sleep(0.5)


def start_profile(
    name: str,
    *,
    warmup: bool = True,
    wait_ready_s: float = 120.0,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Start (or reuse) remote 4090 systemd unit + local SSH tunnel + WebSocket readiness check."""
    profile = get_profile(name)
    ssh = _ssh_cmd(profile.ssh_host)

    state = _remote_unit_state(profile)
    already_active = state == "active"
    started_here = False
    try:
        if not already_active:
            remote_dir = _resolve_remote_dir(ssh, profile.remote_dir)
            if profile.sync_files:
                subprocess.run(
                    [
                        *ssh,
                        f"mkdir -p {shlex.quote(remote_dir)}/bin "
                        f"{shlex.quote(remote_dir)}/tmp "
                        f"{shlex.quote(remote_dir)}/cache",
                    ],
                    check=True,
                )
                for rel_src, rel_dst in profile.sync_files:
                    src = repo_root / rel_src
                    dst = f"{profile.ssh_host}:{remote_dir}/{rel_dst}"
                    subprocess.run(
                        ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", str(src), dst],
                        check=True,
                    )
            subprocess.run(
                [*ssh, f"systemctl --user reset-failed {shlex.quote(profile.unit_service)}"],
                capture_output=True,
            )
            launch = [
                "systemd-run",
                "--user",
                f"--unit={profile.unit}",
                f"--property=MemoryMax={profile.memory_max}",
                "--property=MemorySwapMax=0",
                f"--working-directory={remote_dir}",
                "/bin/bash",
                "-lc",
                profile.serve_cmd,
            ]
            subprocess.run([*ssh, shlex.join(launch)], check=True)
            started_here = True
            print(
                f"[START] Remote 4090 unit {profile.unit_service} launched ({profile.memory_max} cap)",
                flush=True,
            )
        else:
            print(f"[REUSE] Remote 4090 unit {profile.unit_service} already active", flush=True)

        # Ensure local SSH tunnel is open on 127.0.0.1:<port>
        if not _tmux_session_alive(profile.tunnel_session):
            if _tcp_port_open(profile.port):
                raise RuntimeError(
                    f"Local port 127.0.0.1:{profile.port} is already bound by another process "
                    f"(not tmux session {profile.tunnel_session!r}); stop it before starting {profile.name!r}."
                )
            tunnel_cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                "-NT",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                "-L",
                f"127.0.0.1:{profile.port}:127.0.0.1:{profile.port}",
                profile.ssh_host,
            ]
            subprocess.run(
                [
                    "tmux",
                    "new-session",
                    "-d",
                    "-s",
                    profile.tunnel_session,
                    "exec " + shlex.join(tunnel_cmd),
                ],
                check=True,
            )
            print(
                f"[TUNNEL] Opened {profile.tunnel_session}: "
                f"127.0.0.1:{profile.port} -> {profile.ssh_host}:{profile.port}",
                flush=True,
            )

        # Wait until remote port is listening through the tunnel (fail fast if remote unit dies)
        deadline = time.monotonic() + float(wait_ready_s)
        remote_check_at = 0.0
        while True:
            now = time.monotonic()
            if now >= remote_check_at:
                remote_check_at = now + 2.0
                u_state = _remote_unit_state(profile)
                if u_state in ("failed", "inactive"):
                    logs = subprocess.run(
                        [
                            *ssh,
                            f"journalctl --user -u {shlex.quote(profile.unit_service)} -n 20 --no-pager",
                        ],
                        capture_output=True,
                        text=True,
                    ).stdout
                    raise RuntimeError(
                        f"Remote 4090 service {profile.unit_service} exited ({u_state}):\n{logs}"
                    )
                port_ready = (
                    subprocess.run(
                        [*ssh, f"ss -tln | grep -q ':{profile.port} '"],
                        capture_output=True,
                    ).returncode
                    == 0
                )
                if port_ready and _tcp_port_open(profile.port):
                    break
            if now >= deadline:
                raise TimeoutError(
                    f"Timed out waiting {wait_ready_s:.0f}s for {profile.unit_service} on port {profile.port}"
                )
            time.sleep(0.5)

        metadata: dict[str, Any] = {}
        if warmup:
            if profile.protocol == "http":
                import urllib.request

                with urllib.request.urlopen(f"http://127.0.0.1:{profile.port}/health", timeout=15.0) as resp:
                    metadata = json.loads(resp.read().decode("utf-8"))
                print(
                    f"[HEALTH OK] model={metadata.get('model')} gripper={metadata.get('gripper')} "
                    f"gpu={metadata.get('gpu')}",
                    flush=True,
                )
            else:
                metadata = _verify_ws_handshake(profile.port)
                ckpt = metadata.get("checkpoint", {})
                ckpt_path = ckpt.get("path", "") if isinstance(ckpt, dict) else ""
                print(
                    f"[HANDSHAKE OK] kind={metadata.get('kind')} fps={metadata.get('fps')} "
                    f"horizon={metadata.get('prediction_horizon')} checkpoint={ckpt_path}",
                    flush=True,
                )
    except Exception:
        if started_here:
            stop_profile(profile.name)
        raise

    scheme = "http" if profile.protocol == "http" else "ws"
    print(
        f"[READY] 4090 profile={profile.name} endpoint={scheme}://127.0.0.1:{profile.port}",
        flush=True,
    )
    return {
        "ok": True,
        "profile": profile.name,
        "endpoint": f"{scheme}://127.0.0.1:{profile.port}",
        "already_active": already_active,
        "warmed": warmup,
        "metadata": metadata,
    }


def stop_profile(name: str) -> dict[str, Any]:
    """Stop local SSH tunnel and remote 4090 systemd service to free VRAM immediately."""
    profile = get_profile(name)
    ssh = _ssh_cmd(profile.ssh_host)

    tunnel_killed = False
    if _tmux_session_alive(profile.tunnel_session):
        subprocess.run(["tmux", "kill-session", "-t", profile.tunnel_session], capture_output=True)
        tunnel_killed = True

    subprocess.run(
        [*ssh, f"systemctl --user stop {shlex.quote(profile.unit_service)}"],
        capture_output=True,
    )
    subprocess.run(
        [*ssh, f"systemctl --user reset-failed {shlex.quote(profile.unit_service)}"],
        capture_output=True,
    )
    final_state = _remote_unit_state(profile)
    print(
        f"[STOP] 4090 profile={profile.name} remote={final_state} tunnel_closed={tunnel_killed}",
        flush=True,
    )
    return {
        "ok": final_state != "active",
        "profile": profile.name,
        "remote_state": final_state,
        "tunnel_closed": tunnel_killed,
    }


def stop_all() -> dict[str, Any]:
    """Stop every managed 4090 inference profile and tunnel."""
    results = {name: stop_profile(name) for name in INFERENCE_PROFILES}
    gpu = _query_remote_gpu()
    print(f"[GPU] {DEFAULT_SSH_HOST}: {gpu}", flush=True)
    return {"ok": all(r["ok"] for r in results.values()), "profiles": results, "gpu": gpu}


def status_all() -> dict[str, Any]:
    """Inspect 4090 GPU status and all managed inference profiles + tunnels."""
    gpu = _query_remote_gpu()
    profiles_out: dict[str, dict[str, Any]] = {}
    for name, prof in INFERENCE_PROFILES.items():
        profiles_out[name] = {
            "port": prof.port,
            "unit": prof.unit_service,
            "remote_state": _remote_unit_state(prof),
            "tunnel_alive": _tmux_session_alive(prof.tunnel_session),
            "local_port_open": _tcp_port_open(prof.port),
        }
    return {"gpu": gpu, "host": DEFAULT_SSH_HOST, "profiles": profiles_out}


class RemoteInferenceLease:
    """Context manager: auto-start 4090 service on enter, auto-stop on exit/error/Ctrl+C."""

    def __init__(
        self,
        profile_name: str,
        *,
        warmup: bool = True,
        always_stop: bool = True,
        repo_root: Path = _REPO_ROOT,
    ) -> None:
        self.profile_name = profile_name
        self.warmup = warmup
        self.always_stop = always_stop
        self.repo_root = repo_root
        self._info: dict[str, Any] | None = None

    def __enter__(self) -> dict[str, Any]:
        self._info = start_profile(self.profile_name, warmup=self.warmup, repo_root=self.repo_root)
        return self._info

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.always_stop or (self._info is not None and not self._info.get("already_active")):
            try:
                stop_profile(self.profile_name)
            except Exception as stop_exc:
                print(f"[WARN] Failed to stop {self.profile_name}: {stop_exc}", file=sys.stderr)


def run_with_profile(
    profile_name: str,
    command: Sequence[str],
    *,
    warmup: bool = True,
    repo_root: Path = _REPO_ROOT,
) -> int:
    """Start 4090 profile, run `command`, and always stop the 4090 service + tunnel when done."""
    if not command:
        raise ValueError("infer-run requires a command to execute after '--'")
    child: subprocess.Popen[bytes] | None = None

    def _forward_sig(signum: int, _frame: Any) -> None:
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    with RemoteInferenceLease(profile_name, warmup=warmup, always_stop=True, repo_root=repo_root):
        signal.signal(signal.SIGINT, _forward_sig)
        signal.signal(signal.SIGTERM, _forward_sig)
        try:
            child = subprocess.Popen(list(command))
            return child.wait()
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)


def print_status(as_json: bool = False) -> int:
    info = status_all()
    if as_json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    print(f"4090 Host ({info['host']}): {info['gpu']}")
    print(f"{'PROFILE':<10} {'PORT':<6} {'REMOTE_4090':<12} {'TUNNEL':<8} {'LOCAL_PORT':<10}")
    for name, st in info["profiles"].items():
        print(
            f"{name:<10} {st['port']:<6} {st['remote_state']:<12} "
            f"{'UP' if st['tunnel_alive'] else 'DOWN':<8} "
            f"{'OPEN' if st['local_port_open'] else 'CLOSED':<10}"
        )
    return 0
