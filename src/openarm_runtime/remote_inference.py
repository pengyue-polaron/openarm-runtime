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
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from embodied_ops.inference import (
    InferenceEndpoint,
    ManagedInferenceLease,
    ManagedResource,
)

DEFAULT_SSH_HOST = os.environ.get("OPENARM_INFER_SSH_HOST", "work-pc")
DEFAULT_MEMORY_MAX = "30G"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_STATE_DIR = Path("/run/openarm")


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

    @property
    def is_local(self) -> bool:
        return self.ssh_host in {"local", "localhost", "127.0.0.1"}


DEFAULT_PROFILES_PATH = _REPO_ROOT / "configs" / "inference" / "profiles.toml"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env_defaults(value: str) -> str:
    """Expand `${VAR:-default}` expressions using local environment variables."""

    def _sub(match: re.Match[str]) -> str:
        var, default = match.group(1), match.group(2)
        env_val = os.environ.get(var)
        if env_val:
            return env_val
        return default if default is not None else match.group(0)

    return _ENV_PATTERN.sub(_sub, value)


def load_inference_profiles(path: Path | None = None) -> dict[str, InferenceProfile]:
    """Load declarative inference profiles from `configs/inference/profiles.toml`."""
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        import tomli as tomllib  # type: ignore[no-redef]

    candidates = (
        [path]
        if path is not None
        else [
            DEFAULT_PROFILES_PATH,
            Path.cwd() / "configs" / "inference" / "profiles.toml",
        ]
    )
    resolved = next((p for p in candidates if p is not None and p.is_file()), None)
    if resolved is None:
        return {}
    raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    profiles: dict[str, InferenceProfile] = {}
    for name, cfg in (raw.get("profiles") or {}).items():
        sync_pairs = tuple((str(pair[0]), str(pair[1])) for pair in (cfg.get("sync_files") or ()))
        profiles[str(name)] = InferenceProfile(
            name=str(name),
            port=int(cfg["port"]),
            unit=str(cfg["unit"]),
            tunnel_session=str(cfg["tunnel_session"]),
            remote_dir=_expand_env_defaults(str(cfg["remote_dir"])),
            serve_cmd=str(cfg["serve_cmd"]).strip(),
            ssh_host=str(cfg.get("ssh_host", DEFAULT_SSH_HOST)),
            warmup_task=cfg.get("warmup_task"),
            sync_files=sync_pairs,
            memory_max=str(cfg.get("memory_max", DEFAULT_MEMORY_MAX)),
            protocol=str(cfg.get("protocol", "ws")),
        )
    return profiles


INFERENCE_PROFILES: dict[str, InferenceProfile] = load_inference_profiles()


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


def _local_pid_path(profile: InferenceProfile) -> Path:
    base = _LOCAL_STATE_DIR if os.access(_LOCAL_STATE_DIR, os.W_OK | os.X_OK) else Path("/tmp")
    return base / f"infer-{profile.name}.pid"


def _local_log_path(profile: InferenceProfile) -> Path:
    base = _LOCAL_STATE_DIR if os.access(_LOCAL_STATE_DIR, os.W_OK | os.X_OK) else Path("/tmp")
    return base / f"infer-{profile.name}.log"


def _read_local_pid(profile: InferenceProfile) -> int | None:
    path = _local_pid_path(profile)
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    try:
        os.kill(pid, 0)
        return pid
    except OSError:
        return None


def _remote_unit_state(profile: InferenceProfile) -> str:
    if profile.is_local:
        if _read_local_pid(profile) is not None or _tcp_port_open(profile.port):
            return "active"
        return "inactive"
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
    try:
        return (
            subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode
            == 0
        )
    except FileNotFoundError:
        return False


def _query_remote_gpu(host: str = DEFAULT_SSH_HOST) -> str:
    cmd = (
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader",
        ]
        if host in {"local", "localhost", "127.0.0.1"}
        else [
            *_ssh_cmd(host),
            "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader",
        ]
    )
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return f"unreachable ({res.stderr.strip() or 'gpu query error'})"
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


def _launch_local_unit(profile: InferenceProfile, repo_root: Path) -> None:
    work_dir = Path(profile.remote_dir).expanduser().resolve()
    if not work_dir.is_dir():
        raise RuntimeError(f"Local inference directory does not exist: {work_dir}")
    if profile.sync_files:
        import shutil

        for sub in ("bin", "tmp", "cache"):
            (work_dir / sub).mkdir(parents=True, exist_ok=True)
        for rel_src, rel_dst in profile.sync_files:
            src = repo_root / rel_src
            dst = work_dir / rel_dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    log_path = _local_log_path(profile)
    pid_path = _local_pid_path(profile)
    log_file = log_path.open("ab", buffering=0)
    try:
        proc = subprocess.Popen(
            ["/bin/bash", "-lc", profile.serve_cmd],
            cwd=str(work_dir),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_file.close()
    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
    print(
        f"[START] Local GPU service {profile.name} launched (pid={proc.pid}, log={log_path})",
        flush=True,
    )


def _stop_local_unit(profile: InferenceProfile) -> None:
    pid = _read_local_pid(profile)
    if pid is not None:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            with suppress(OSError):
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and _read_local_pid(profile) is not None:
            time.sleep(0.2)
        if _read_local_pid(profile) is not None:
            with suppress(OSError):
                os.killpg(pid, signal.SIGKILL)
    with suppress(FileNotFoundError):
        _local_pid_path(profile).unlink()


def _launch_remote_unit(profile: InferenceProfile, repo_root: Path) -> None:
    if profile.is_local:
        _launch_local_unit(profile, repo_root)
        return
    ssh = _ssh_cmd(profile.ssh_host)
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
    env_flags: list[str] = []
    for env_key in ("OPENARM_INFER_ROOT", "OPENARM_PYTHON"):
        env_val = os.environ.get(env_key)
        if env_val:
            env_flags.append(f"--setenv={env_key}={env_val}")
    launch = [
        "systemd-run",
        "--user",
        f"--unit={profile.unit}",
        f"--property=MemoryMax={profile.memory_max}",
        "--property=MemorySwapMax=0",
        *env_flags,
        f"--working-directory={remote_dir}",
        "/bin/bash",
        "-lc",
        profile.serve_cmd,
    ]
    subprocess.run([*ssh, shlex.join(launch)], check=True)
    print(
        f"[START] Remote 4090 unit {profile.unit_service} launched ({profile.memory_max} cap)",
        flush=True,
    )


def _stop_remote_unit(profile: InferenceProfile) -> None:
    if profile.is_local:
        _stop_local_unit(profile)
        return
    ssh = _ssh_cmd(profile.ssh_host)
    res = subprocess.run(
        [*ssh, f"systemctl --user stop {shlex.quote(profile.unit_service)}"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 and _remote_unit_state(profile) == "active":
        raise RuntimeError(
            f"failed to stop remote unit {profile.unit_service}: {res.stderr.strip() or res.returncode}"
        )
    subprocess.run(
        [*ssh, f"systemctl --user reset-failed {shlex.quote(profile.unit_service)}"],
        capture_output=True,
    )


def _launch_local_tunnel(profile: InferenceProfile) -> None:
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


def _stop_local_tunnel(profile: InferenceProfile) -> None:
    if _tmux_session_alive(profile.tunnel_session):
        res = subprocess.run(
            ["tmux", "kill-session", "-t", profile.tunnel_session],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 and _tmux_session_alive(profile.tunnel_session):
            raise RuntimeError(
                f"failed to stop tmux tunnel {profile.tunnel_session}: {res.stderr.strip() or res.returncode}"
            )


def _wait_and_verify_profile(
    profile: InferenceProfile,
    *,
    warmup: bool = True,
    wait_ready_s: float = 120.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + float(wait_ready_s)
    if profile.is_local:
        while True:
            if _tcp_port_open(profile.port):
                break
            if _read_local_pid(profile) is None:
                log_path = _local_log_path(profile)
                tail = (
                    "\n".join(log_path.read_text(errors="replace").splitlines()[-25:])
                    if log_path.is_file()
                    else "no log"
                )
                raise RuntimeError(
                    f"Local inference service {profile.name} exited before port {profile.port} opened:\n{tail}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting {wait_ready_s:.0f}s for local {profile.name} on port {profile.port}"
                )
            time.sleep(0.5)
    else:
        ssh = _ssh_cmd(profile.ssh_host)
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

            with urllib.request.urlopen(
                f"http://127.0.0.1:{profile.port}/health", timeout=15.0
            ) as resp:
                metadata = json.loads(resp.read().decode("utf-8"))
        else:
            metadata = _verify_ws_handshake(profile.port)
    return metadata


def start_profile(
    name: str,
    *,
    warmup: bool = True,
    wait_ready_s: float = 120.0,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Start (or reuse) remote 4090 systemd unit + local SSH tunnel + readiness check."""
    profile = get_profile(name)
    already_active = _remote_unit_state(profile) == "active"
    started_unit = False
    started_tunnel = False
    try:
        if not already_active:
            _launch_remote_unit(profile, repo_root)
            started_unit = True
        else:
            label = "Local GPU" if profile.is_local else "Remote 4090"
            print(f"[REUSE] {label} service {profile.name} already active", flush=True)
        if not profile.is_local and not _tmux_session_alive(profile.tunnel_session):
            _launch_local_tunnel(profile)
            started_tunnel = True
        metadata = _wait_and_verify_profile(profile, warmup=warmup, wait_ready_s=wait_ready_s)
    except BaseException:
        if started_tunnel:
            _stop_local_tunnel(profile)
        if started_unit:
            _stop_remote_unit(profile)
        raise

    scheme = "http" if profile.protocol == "http" else "ws"
    host_label = "local" if profile.is_local else profile.ssh_host
    print(
        f"[READY] {host_label} profile={profile.name} endpoint={scheme}://127.0.0.1:{profile.port}",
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
    """Stop inference service (and SSH tunnel when remote) to free GPU memory immediately."""
    profile = get_profile(name)
    tunnel_killed = False
    if profile.is_local:
        _stop_local_unit(profile)
    else:
        ssh = _ssh_cmd(profile.ssh_host)
        if _tmux_session_alive(profile.tunnel_session):
            subprocess.run(
                ["tmux", "kill-session", "-t", profile.tunnel_session], capture_output=True
            )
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
    host_label = "local" if profile.is_local else profile.ssh_host
    print(
        f"[STOP] {host_label} profile={profile.name} state={final_state} tunnel_closed={tunnel_killed}",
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
            "tunnel_alive": False if prof.is_local else _tmux_session_alive(prof.tunnel_session),
            "local_port_open": _tcp_port_open(prof.port),
        }
    return {"gpu": gpu, "host": DEFAULT_SSH_HOST, "profiles": profiles_out}


class RemoteInferenceLease:
    """Ownership-safe context manager over ``embodied_ops.inference.ManagedInferenceLease``.

    Tracks remote systemd worker ownership and local SSH tunnel ownership
    independently so a caller borrowing an already-running remote worker will
    not kill it on exit (unless ``always_stop=True`` is explicitly requested).
    """

    def __init__(
        self,
        profile_name: str,
        *,
        warmup: bool = True,
        always_stop: bool = False,
        repo_root: Path = _REPO_ROOT,
    ) -> None:
        self.profile_name = profile_name
        self.warmup = warmup
        self.always_stop = always_stop
        self.repo_root = repo_root
        self._profile = get_profile(profile_name)
        self._info: dict[str, Any] | None = None
        self._lease: ManagedInferenceLease | None = None

    def _build_lease(self) -> ManagedInferenceLease:
        prof = self._profile
        scheme = "http" if prof.protocol == "http" else "ws"
        endpoint = InferenceEndpoint(
            url=f"{scheme}://127.0.0.1:{prof.port}",
            protocol=scheme,
            model_id=prof.name,
            metadata={"ssh_host": prof.ssh_host, "unit": prof.unit_service},
        )

        def _verify_ready(_ep: InferenceEndpoint) -> None:
            meta = _wait_and_verify_profile(prof, warmup=self.warmup)
            self._info = {
                "ok": True,
                "profile": self.profile_name,
                "port": prof.port,
                "endpoint": _ep.url,
                "metadata": meta,
            }

        worker_res = ManagedResource.from_lifecycle(
            f"{'local' if prof.is_local else 'remote'}-unit:{prof.unit_service}",
            is_alive=lambda: _remote_unit_state(prof) == "active",
            start=lambda: _launch_remote_unit(prof, self.repo_root),
            stop=lambda: _stop_remote_unit(prof),
        )
        resources: tuple[ManagedResource, ...]
        if prof.is_local:
            resources = (worker_res,)
        else:
            tunnel_res = ManagedResource.from_lifecycle(
                f"ssh-tunnel:{prof.tunnel_session}",
                is_alive=lambda: _tmux_session_alive(prof.tunnel_session),
                start=lambda: _launch_local_tunnel(prof),
                stop=lambda: _stop_local_tunnel(prof),
            )
            resources = (worker_res, tunnel_res)
        return ManagedInferenceLease(
            endpoint,
            resources=resources,
            verify=_verify_ready,
            on_cleanup_error=lambda errs: print(
                f"[WARN] Failed to stop {self.profile_name}: {errs}", file=sys.stderr
            ),
        )

    @property
    def owned_resources(self) -> tuple[str, ...]:
        return () if self._lease is None else self._lease.owned_resources

    @property
    def borrowed_resources(self) -> tuple[str, ...]:
        return () if self._lease is None else self._lease.borrowed_resources

    def __enter__(self) -> dict[str, Any]:
        if self._lease is None:
            self._lease = self._build_lease()
        endpoint = self._lease.__enter__()
        if self._info is None:
            self._info = {
                "ok": True,
                "profile": self.profile_name,
                "port": self._profile.port,
                "url": endpoint.url,
                "already_active": True,
                "owned_resources": list(self._lease.owned_resources),
                "borrowed_resources": list(self._lease.borrowed_resources),
            }
        else:
            self._info["url"] = endpoint.url
            self._info["owned_resources"] = list(self._lease.owned_resources)
            self._info["borrowed_resources"] = list(self._lease.borrowed_resources)
        return self._info

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._lease is not None:
            self._lease.__exit__(exc_type, exc, tb)
        if self.always_stop:
            try:
                stop_profile(self.profile_name)
            except Exception as stop_exc:
                print(f"[WARN] Failed to stop {self.profile_name}: {stop_exc}", file=sys.stderr)


def run_with_profile(
    profile_name: str,
    command: Sequence[str],
    *,
    warmup: bool = True,
    always_stop: bool = False,
    repo_root: Path = _REPO_ROOT,
) -> int:
    """Start 4090 profile if needed, run `command`, and stop only owned resources on exit."""
    if not command:
        raise ValueError("infer-run requires a command to execute after '--'")
    child: subprocess.Popen[bytes] | None = None

    def _forward_sig(signum: int, _frame: Any) -> None:
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    with RemoteInferenceLease(
        profile_name, warmup=warmup, always_stop=always_stop, repo_root=repo_root
    ):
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
    print(f"GPU Host ({info['host']}): {info['gpu']}")
    print(f"{'PROFILE':<10} {'PORT':<6} {'SERVICE':<12} {'TUNNEL':<8} {'LOCAL_PORT':<10}")
    for name, st in info["profiles"].items():
        tunnel_col = (
            "LOCAL"
            if info["host"] in {"local", "localhost", "127.0.0.1"}
            else ("UP" if st["tunnel_alive"] else "DOWN")
        )
        print(
            f"{name:<10} {st['port']:<6} {st['remote_state']:<12} "
            f"{tunnel_col:<8} "
            f"{'OPEN' if st['local_port_open'] else 'CLOSED':<10}"
        )
    return 0
