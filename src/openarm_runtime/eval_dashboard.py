"""OpenArm v1.0 evaluation supervisor and authenticated workspace routes."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import os
import queue
import re
import signal
import stat
import subprocess
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from aiohttp import web
from embodied_ops.workspace.auth import AuthPolicy, require_same_origin

Record = dict[str, Any]
Process = subprocess.Popen[bytes]
HOME = Path.home()
PY = str(HOME / "openpi/.venv/bin/python")
AGENTS = ("agent_5", "agent", "agent_3", "agent_2", "agent_4")
ROLES = (*AGENTS, "wrist_right", "wrist_left")
SOCKET = Path("/run/openarm/openarm-policy.sock")
HOME_TIMEOUT = 30.0
SESSION_TIMEOUT = 45.0
PARK_TIMEOUT = 25.0
RESTORE = ["env", "--default-signal=INT,QUIT"]
ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# contract.py imports the policy environment. Keep the console independent and test parity.
RECIPES = {
    "base": ("pi05_openarm_v1_baseline", False, "Baseline"),
    "g3": ("pi05_openarm_v1_g3vla_stage2", True, "G3VLA"),
    "sf": ("pi05_openarm_v1_spatial_forcing", False, "Spatial Forcing"),
    "plk": ("pi05_openarm_v1_plucker_ray", True, "Plucker-Ray"),
}
CONFIG_GEOMETRY = {name: geo for name, geo, _ in RECIPES.values()}
METHODS = {name: label for name, _, label in RECIPES.values()}
TASK_HINTS = {
    "pour55": "pour_v2",
    "mug47": "mug",
    "tube58": "tube_v2",
    "tube": "tube",
    "pour": "pour",
    "mug": "mug",
}
L2B = [
    "--replan-steps",
    "12",
    "--lead-steps",
    "9",
    "--max-vel-deg-s",
    "40",
    "--max-acc-deg-s2",
    "300",
    "--max-step-deg",
    "1.35",
    "--smooth-hz",
    "5",
    "--blend-ms",
    "150",
    "--align-tau-s",
    "0.60",
    "--gripper-max-vel-deg-s",
    "90",
    "--camera-source",
    "bridge",
    "--hz",
    "30",
]


@dataclass(frozen=True)
class Settings:
    models_dir: Path = HOME / "openarm_v1_models"
    infer_dir: Path = HOME / "openarm_v1_infer"
    runtime_dir: Path = HOME / "openarm-runtime"
    eval_runs_dir: Path = HOME / "openarm_v1_eval_runs"
    camera_url: str = "http://127.0.0.1:8088"
    server_port: int = 8808
    alert_file: Path = Path(
        os.environ.get("OPENARM_RUNTIME_ALERT_PATH", "/run/openarm/runtime_alert.json")
    )
    policy_socket: Path = SOCKET
    blind_manifest: Path = HOME / ".openarm_blind_eval.json"

    def policy_env(self) -> dict[str, str]:
        root = HOME / "openpi_cam"
        paths = [root / p for p in (".overlay", "src", "packages/openpi-client/src", "scripts")]
        return dict(
            os.environ,
            PY=PY,
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
            OPENPI_DISABLE_TORCH_COMPILE="1",
            JAX_PLATFORMS="cpu",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OPENPI_DATA_HOME=os.getenv("OPENPI_DATA_HOME") or str(root / ".cache/openpi"),
            PYTHONPATH=os.pathsep.join(map(str, [*paths, self.runtime_dir / "src"])),
        )


def runtime_env() -> dict[str, str]:
    return dict(os.environ, OPENARM_NO_SUDO="1", PATH=f"{HOME}/.local/bin:{os.environ['PATH']}")


def preset(task: str, margin: float, lut: str, duration: float) -> Record:
    return {
        "task": task,
        "start_pose": "task",
        "desk_margin_mm": margin,
        "agent_lut": lut,
        "duration_s": duration,
        "calibration_candidates": [
            "~/openarm_v1_infer/calibration/live_pour_rig.json",
            f"~/openarm_v1_infer/calibration/{task}.npz",
            f"~/openarm_v1_models/calibration/{task}.npz",
        ],
    }


TASK_PRESETS = {
    "pour_v2": preset("pour_v2", 25.0, "auto", 26.0),
    "mug": preset("mug", 45.0, "auto", 22.0),
    "tube_v2": preset("tube_v2", 45.0, "none", 28.0),
    "tube": preset("tube", 45.0, "none", 28.0),
    "pour": preset("pour", 25.0, "auto", 26.0),
}


def presets(settings: Settings) -> Record:
    roots = [d / "calibration" for d in (settings.infer_dir, settings.models_dir)]
    ignored = ("candidate_wrist_", "column_anchor", "rig_internal")
    files = sorted(
        str(p)
        for d in roots
        for p in d.glob("*")
        if p.suffix in (".json", ".npz") and p.is_file() and not p.name.startswith(ignored)
    )
    result = {}
    for task, params in TASK_PRESETS.items():
        candidates = [
            roots[0] / "live_pour_rig.json",
            *(d / f"{task}.npz" for d in roots),
        ]
        cal = next((str(p) for p in candidates if p.is_file()), None)
        result[task] = dict(params, calibration=cal, calibration_files=files)
    return result


def checkpoint(path: Path) -> bool:
    return bool(
        ALIAS.fullmatch(path.name)
        and (path / "model.safetensors").is_file()
        and (path / "assets").is_dir()
    )


def recipe(alias: str) -> Record:
    prefix, *tokens = alias.split("-")
    config, geometry, method = next(
        (r for token, r in RECIPES.items() if token in tokens), (None, None, "Unknown")
    )
    step = tokens[-1] if tokens and tokens[-1].isdigit() else ""
    return {
        "alias": alias,
        "task_hint": TASK_HINTS.get(prefix, ""),
        "config_name": config,
        "geometry": geometry,
        "method_label": method,
        "step_str": step,
    }


def discover_models(models_dir: Path) -> list[Record]:
    rows = [recipe(p.name) for p in models_dir.glob("*") if checkpoint(p)]
    order = {name: i for i, name in enumerate(CONFIG_GEOMETRY)}
    return sorted(
        rows,
        key=lambda r: (
            r["task_hint"],
            order.get(r["config_name"], 99),
            -int(r["step_str"] or 0),
            r["alias"],
        ),
    )


# Never forward model identifiers or calibration paths in free-form diagnostics.
PRIVATE = re.compile(
    "|".join(re.escape(s) for s in (*CONFIG_GEOMETRY, *METHODS.values()))
    + r"|spatial_forcing|plucker|-(?:"
    + "|".join(RECIPES)
    + r")(?=-|\b)|calibration[/\\]|\.(?:npz|json)\b",
    re.IGNORECASE,
)


def blind_text(text: str) -> str:
    return "[redacted]" if PRIVATE.search(text) else text


@dataclass(frozen=True)
class BlindModel:
    alias: str
    label: str
    code: str
    target: tuple[str, str, str]  # Real config, task and alias, for server use only.


@dataclass(frozen=True)
class BlindCatalog:
    round_id: str | None
    step: str
    models: dict[str, BlindModel]

    def public(self, server: Record) -> Record:
        rows = []
        status = {"port": server["port"], "warm": False}
        for model in self.models.values():
            task = model.target[1]
            warm = matches(server, *model.target)
            if warm:
                status.update(warm=True, task=task, alias=model.alias, label=model.label)
            rows.append(
                {
                    "alias": model.alias,
                    "label": model.label,
                    "code": model.code,
                    "task_hint": task,
                    "config_name": "blind",
                    "geometry": None,
                    "method_label": "Blind",
                    "step_str": self.step,
                    "is_warm": warm,
                }
            )
        return {
            "blind_mode": True,
            "blind_round_id": self.round_id,
            "models": rows,
            "server": status,
            "configs": {},
        }


def blind_catalog(cfg: Settings) -> BlindCatalog | None:
    """Read a fresh snapshot for both display and admission. Only absence opts out."""
    invalid = BlindCatalog(None, "", {})
    try:
        cfg.blind_manifest.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        return invalid
    try:
        if not cfg.blind_manifest.is_file():
            return invalid
        manifest = json.loads(cfg.blind_manifest.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or type(manifest["version"]) is not int
            or manifest["version"] != 1
        ):
            return invalid
        round_id = manifest["round_id"]
        step = manifest.get("step_filter", "30000")
        tasks = manifest["tasks"]
        if (
            not isinstance(round_id, str)
            or not round_id.strip()
            or type(step) not in (str, int)
            or (str(step) and not str(step).isdigit())
            or not isinstance(tasks, dict)
        ):
            return invalid
        step = str(step)
        models = {}
        seen = set()
        public = [round_id]
        real_aliases = set()
        for task, entries in tasks.items():
            if task not in TASK_PRESETS or not isinstance(entries, list):
                return invalid
            for entry in entries:
                alias, real = entry["blind_alias"], entry["real_alias"]
                label, code = entry["label"], entry["code"]
                if (
                    not ALIAS.fullmatch(alias)
                    or not ALIAS.fullmatch(real)
                    or alias in seen
                    or not all(isinstance(s, str) and s.strip() for s in (label, code))
                ):
                    return invalid
                seen.add(alias)
                public.extend((alias, label, code))
                real_aliases.add(real)
                info = recipe(real)
                config = info["config_name"]
                if (
                    config in CONFIG_GEOMETRY
                    and (not step or info["step_str"] == step)
                    and checkpoint(cfg.models_dir / real)
                ):
                    models[alias] = BlindModel(alias, label, code, (config, task, real))
        fields = "\n".join(public)
        if PRIVATE.search(fields) or any(real in fields for real in real_aliases):
            return invalid
        return BlindCatalog(round_id, step or "30000", models)
    except (OSError, KeyError, ValueError, TypeError, RecursionError):
        return invalid


def validate_selection(task: str, config: str) -> None:
    if not isinstance(task, str) or task not in TASK_PRESETS:
        raise ValueError("Invalid task")
    if not isinstance(config, str) or config not in CONFIG_GEOMETRY:
        raise ValueError("Invalid config")


def build_session_command(
    *, task: str, desk_margin_mm: float, policy_socket: Path = SOCKET
) -> list[str]:
    return [
        *RESTORE,
        PY,
        "-u",
        "policy_session.py",
        "--task",
        task,
        "--desk-margin-mm",
        str(desk_margin_mm),
        "--start-pose-speed-deg-s",
        "35",
        "--start-settle-s",
        "0.12",
        *L2B,
        *(["--policy-socket", str(policy_socket)] if policy_socket != SOCKET else []),
    ]


def build_rollout_command(
    *,
    config: str,
    task: str,
    camera: str,
    geometry: bool,
    trial_dir: Path,
    port: int = 8808,
    calibration: str | Path | None = None,
    agent_lut: str | None = None,
    desk_margin_mm: float | None = None,
    duration_s: float | None = None,
) -> Record:
    validate_selection(task, config)
    defaults = TASK_PRESETS[task]
    margin = defaults["desk_margin_mm"] if desk_margin_mm is None else desk_margin_mm
    duration = defaults["duration_s"] if duration_s is None else duration_s
    lut = defaults["agent_lut"] if agent_lut is None else agent_lut
    if camera not in AGENTS or lut not in ("auto", "none", "mug"):
        raise ValueError("Invalid camera or agent_lut")
    if CONFIG_GEOMETRY[config] is not geometry:
        raise ValueError("Geometry does not match config")
    for value in (margin, duration):
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("Expected finite numeric limits")
    if margin < 0 or duration <= 0:
        raise ValueError("Require desk_margin_mm >= 0 and duration_s > 0")
    stem = trial_dir / trial_dir.name
    command = {
        "cmd": "rollout",
        "trial_id": trial_dir.name,
        "config": config,
        "task": task,
        "camera": camera,
        "geometry": geometry,
        "calibration": None,
        "agent_lut": lut,
        "desk_margin_mm": margin,
        "duration_s": duration,
        "port": port,
        "save_video": f"{stem}.mp4",
        "trace_jsonl": f"{stem}-trace.jsonl",
        "live_jsonl": f"{stem}-live.jsonl",
    }
    if not geometry:
        return command
    try:
        path = (
            Path(calibration).expanduser().resolve(strict=True)
            if isinstance(calibration, (str, Path))
            else None
        )
    except (OSError, RuntimeError) as exc:
        raise ValueError("Invalid calibration path") from exc
    if path is None or not path.is_file():
        raise ValueError("Geometry requires an existing calibration file")
    command["calibration"] = str(path)
    return command


def encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def cmdline(path: Path) -> list[str]:
    try:
        return path.read_bytes().decode(errors="replace").rstrip("\0").split("\0")
    except OSError:
        return []  # The process may have exited between enumeration and open.


def controller_pids(proc: Path = Path("/proc")) -> list[int]:
    names = {
        "openarm_unified_150hz",
        "openarm_teleop",
        "run_openarm_v1_policy.py",
        "policy_session.py",
    }
    return [
        int(p.parent.name)
        for p in proc.glob("[0-9]*/cmdline")
        if p.parent.name != str(os.getpid())
        and any(a.rsplit("/", 1)[-1] in names for a in cmdline(p))
    ]


def read_alert(path: Path) -> Any:
    try:
        raw = path.read_text(errors="replace")
    except FileNotFoundError:
        return None
    except OSError as exc:
        return {"error": str(exc)}
    try:
        return json.loads(raw) or {"alert": raw}
    except ValueError:
        return {"alert": raw}


def server_probe(settings: Settings, proc: Path = Path("/proc")) -> Record:
    port = settings.server_port
    cold = {"port": port, "warm": False}
    try:
        with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=0.4) as response:
            if response.read(32).strip() != b"OK":
                return cold
    except (OSError, HTTPException):
        return cold
    paths = []
    with contextlib.suppress(OSError, UnicodeError):
        pid = (settings.infer_dir / f"logs/server-{port}.pid").read_text().strip()
        if pid.isdecimal():
            paths.append(proc / pid / "cmdline")
    for path in [*paths, *proc.glob("[0-9]*/cmdline")]:
        argv = cmdline(path)
        for i, arg in enumerate(argv):
            if arg.rsplit("/", 1)[-1] != "serve_openarm_v1.py" or argv[i + 1 : i + 2] != ["serve"]:
                continue
            params = dict(zip(argv[i + 2 :: 2], argv[i + 3 :: 2], strict=False))
            if params.get("--port") == str(port) and all(
                params.get("--" + k) for k in ("config", "task", "alias")
            ):
                return {
                    "port": port,
                    "warm": True,
                    "pid": int(path.parent.name),
                    "config": params["--config"],
                    "task": params["--task"],
                    "alias": params["--alias"],
                }
    return cold


def matches(server: Record, config: str, task: str, alias: str) -> bool:
    return server["warm"] and (server["config"], server["task"], server["alias"]) == (
        config,
        task,
        alias,
    )


def can_states(root: Path = Path("/sys/class/net")) -> dict[str, str]:
    states = {}
    for i in range(4):
        name = f"can{i}"
        try:
            states[name] = (root / name / "operstate").read_text().strip()
        except OSError:
            states[name] = "unknown"
    return states


class Health:
    """Replace whole snapshots. HTTP readers never wait for a probe or a directory scan."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.blind = blind_catalog(settings)
        self.local: Record = {}
        self.remote: Record = {
            "can": {},
            "cameras": {},
            "models": discover_models(settings.models_dir),
            "presets": presets(settings),
        }
        self.server: Record = {"port": settings.server_port, "warm": False}
        self.controller: Process | None = None
        self.probe_lock = threading.Lock()
        self.local_lock = threading.Lock()
        self.refresh_local()

    def refresh_blind(self) -> BlindCatalog | None:
        catalog = blind_catalog(self.settings)
        self.blind = catalog
        return catalog

    def refresh_local(self) -> Record:
        with self.local_lock:
            if self.controller is not None:
                self.controller.poll()
            self.local = {
                "controller_pids": controller_pids(),
                "runtime_alert": read_alert(self.settings.alert_file),
            }
            return self.local

    def controller_active(self) -> bool:
        return self.controller is not None and self.controller.returncode is None

    def refresh_server(self) -> Record:
        with self.probe_lock:
            self.server = server_probe(self.settings)
            return self.server

    def poll(self, shutdown: threading.Event) -> None:
        while not shutdown.is_set():
            start = time.monotonic()
            try:
                self.refresh_blind()
                self.refresh_local()
                self.refresh_server()
                cfg = self.settings
                cameras = {}
                with (
                    contextlib.suppress(OSError, HTTPException, ValueError),
                    urlopen(cfg.camera_url.rstrip("/") + "/healthz", timeout=0.7) as response,
                ):
                    cameras = json.load(response)
                self.remote = {
                    "can": can_states(),
                    "cameras": cameras,
                    "models": discover_models(cfg.models_dir),
                    "presets": presets(cfg),
                }
            except Exception as exc:
                print(f"Health poll failed: {exc}", flush=True)
                self.local = {"controller_pids": [], "runtime_alert": {"health_error": str(exc)}}
            shutdown.wait(max(0.1, 1.5 - (time.monotonic() - start)))


def audit(settings: Settings, directory: Path, *, run_trace_audit: bool = True) -> Record:
    stem = directory / directory.name
    trace, live = Path(f"{stem}-trace.jsonl"), Path(f"{stem}-live.jsonl")
    result: Record = {
        "clamps": 0,
        "stop_reason": None,
        "max_arm_err": None,
        "max_late_ms": None,
        "latency_median_ms": None,
        "handoffs": None,
    }
    if live.is_file():
        with live.open(errors="replace") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("contact_clamp") is True:
                    result["clamps"] += 1
                if "clamps" in event:
                    result["clamps"] = event["clamps"]
                reason = event.get("safety_stop") or event.get("stop_reason")
                if reason:
                    result["stop_reason"] = reason
                elif event.get("interrupted") and not result["stop_reason"]:
                    result["stop_reason"] = "interrupted"
    if run_trace_audit and trace.is_file() and trace.stat().st_size:
        try:
            proc = subprocess.run(
                [PY, "audit_trace.py", str(trace)],
                cwd=settings.infer_dir,
                env=settings.policy_env(),
                capture_output=True,
                check=True,
                timeout=60,
            )
            data = json.loads(proc.stdout)
            result.update(
                max_arm_err=data.get("peak_arm_tracking_error_deg"),
                max_late_ms=data.get("late_ms", {}).get("max"),
                latency_median_ms=data.get("latency_ms", {}).get("median"),
                handoffs=data.get("handoffs"),
            )
            if data.get("safety_stops"):
                result["stop_reason"] = data["safety_stops"][-1]
        except (OSError, subprocess.SubprocessError, ValueError, AttributeError) as exc:
            result["audit_error"] = str(exc)
    url = "/api/eval/media/" + stem.relative_to(settings.eval_runs_dir).as_posix()
    for key, suffix in (("contact_sheet_url", "_contact.png"), ("video_url", ".mp4")):
        result[key] = url + suffix if Path(f"{stem}{suffix}").is_file() else None
    return result


class Conflict(RuntimeError):
    pass


@dataclass
class StopGate:
    """One gate per controller lifetime. The runtime's first stop can itself block for 15 s."""

    runtime: Path
    lock: threading.Lock = field(default_factory=threading.Lock)
    sent: int = 0
    first: float = 0

    def send(self, emergency: bool = False) -> None:
        with self.lock:
            while self.sent < (2 if emergency else 1):
                if self.sent:
                    time.sleep(max(0, self.first + 0.25 - time.monotonic()))
                proc = subprocess.Popen(
                    ["just", "stop"],
                    cwd=self.runtime,
                    env=runtime_env(),
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                self.sent += 1
                if self.sent == 1:
                    self.first = time.monotonic()
                threading.Thread(target=proc.wait, daemon=True).start()


class ParkRequested(Exception):
    """The operator or panel shutdown requested a graceful end to this session."""


@dataclass
class Session:
    gate: StopGate
    controller: Process | None = None
    controller_log: Path | None = None
    policy: Process | None = None
    events: queue.Queue[Record] = field(default_factory=queue.Queue)
    closing: threading.Event = field(default_factory=threading.Event)
    fault: str = ""
    emergency: bool = False

    def owns(self, pid: int) -> bool:
        # just and its controller child share the new session launched by Popen.
        try:
            sid = os.getsid(pid)
        except ProcessLookupError:
            return False
        return any(proc and proc.pid == sid for proc in (self.controller, self.policy))

    def check(self, cfg: Settings) -> None:
        if self.closing.is_set():
            raise ParkRequested
        if self.fault:
            raise RuntimeError(self.fault)
        if self.controller is not None:
            if self.controller.poll() is not None:
                raise RuntimeError("Controller exited unexpectedly")
            if cfg.alert_file.exists():
                raise RuntimeError("Runtime alert during evaluation")
        if self.policy is not None and self.policy.poll() is not None:
            raise RuntimeError("Policy session exited unexpectedly")

    def send(self, command: Record) -> None:
        assert self.policy
        assert self.policy.stdin
        self.policy.stdin.write(encode(command) + b"\n")
        self.policy.stdin.flush()


@dataclass
class Job:
    selection: Record
    server_target: tuple[str, str, str]
    directory: Path | None = None
    command: Record = field(default_factory=dict)
    stop_requested: bool = False
    stop_sent: bool = False
    needs_record: bool = False

    def warm(self, server: Record) -> bool:
        return matches(server, *self.server_target)

    @property
    def blind(self) -> bool:
        return "blind_round_id" in self.selection


class Console:
    def __init__(self, settings: Settings, panel_app=None):
        self.panel_app = panel_app
        self.cfg = settings
        self.health = Health(settings)
        self.lock = threading.RLock()
        self.admission = threading.Lock()
        self.phase = "IDLE"
        self.started = 0.0
        self.error = ""
        self.logs: deque[str] = deque(maxlen=25)
        self.log_round: str | None = None
        self.session: Session | None = None
        self.unverified: Session | None = None
        self.job: Job | None = None
        self.worker: threading.Thread | None = None
        self.shutdown = threading.Event()
        self.idle_gate = StopGate(settings.runtime_dir)
        self.last_stop_pids: set[int] = set()
        self.last_trial: Record | None = None
        local = self.health.local
        # An interrupted supervisor cannot provide the two exit markers on restart.
        self.pending = settings.eval_runs_dir / ".park-pending"
        self.park_ok = self.disabled = bool(
            not local["controller_pids"]
            and local["runtime_alert"] is None
            and not self.pending.exists()
        )
        self.warning = "" if self.park_ok else "Park and eight-axis disable not verified at startup"

    def workflow_active(self) -> bool:
        return self.panel_app is not None and bool(self.panel_app.workflow.snapshot().get("active"))

    @contextlib.contextmanager
    def workspace_admission(self):
        """Serialize the panel launch itself with Eval admission, even during cold loads."""
        with self.admission:
            if self.session or self.health.controller_active() or self.shutdown.is_set():
                raise Conflict("Evaluation in progress")
            yield

    def state(self) -> Record:
        workflow = self.workflow_active()
        blind = self.health.refresh_blind()
        with self.lock:
            local, remote, server = (
                self.health.local,
                self.health.remote,
                self.health.server,
            )
            running = workflow or bool(local["controller_pids"]) or self.health.controller_active()
            safe = (
                self.phase == "IDLE"
                and self.park_ok is True
                and self.disabled is True
                and not running
                and local["runtime_alert"] is None
            )
            current = self.job.selection if self.job and self.job.directory else None
            result = dict(
                **local,
                can=remote["can"],
                cameras=remote["cameras"],
                state=self.phase,
                error=self.error,
                armed=self.phase in ("HOMING", "RUNNING", "RETURNING", "READY", "PARKING")
                or self.health.controller_active(),
                safe_to_touch=safe,
                controller_running=running,
                workflow_active=workflow,
                park_ok=self.park_ok,
                verified_8axis_disabled=self.disabled,
                park_warning=self.warning,
                elapsed_s=round(time.monotonic() - self.started, 1) if self.session else 0,
                current_trial_id=current["trial_id"] if current else None,
                current_trial_meta=current,
                last_trial=self.last_trial,
                log_tail=list(self.logs),
            )
            if blind is None:
                result.update(
                    presets=remote["presets"],
                    models=[
                        dict(
                            r, is_warm=matches(server, r["config_name"], r["task_hint"], r["alias"])
                        )
                        for r in remote["models"]
                    ],
                    server=server,
                    configs=CONFIG_GEOMETRY,
                )
                return result

            result.update(blind.public(server))
            result["presets"] = {
                task: {
                    "task": task,
                    "start_pose": p["start_pose"],
                    "duration_s": p["duration_s"],
                    "desk_margin_mm": p["desk_margin_mm"],
                    "agent_lut": p["agent_lut"],
                    "calibration": None,
                    "calibration_files": [],
                }
                for task, p in remote["presets"].items()
            }
            # A manifest can be installed or replaced during a live session.
            for key in ("current_trial_meta", "last_trial"):
                row = result[key]
                if row and (not blind.round_id or row.get("blind_round_id") != blind.round_id):
                    result[key] = None
            if not result["current_trial_meta"]:
                result["current_trial_id"] = None
            if not blind.round_id or self.log_round != blind.round_id:
                result["log_tail"] = []
                result["error"] = "Evaluation failed" if self.error else ""
            if not blind.round_id:
                result["error"] = "Invalid or unreadable blind manifest"
            for key in ("runtime_alert", "cameras"):
                if PRIVATE.search(json.dumps(result[key])):
                    result[key] = {"alert": "Runtime alert"} if key == "runtime_alert" else {}
            result["park_warning"] = blind_text(self.warning)
            return result

    def transition(self, phase: str) -> None:
        with self.lock:
            self.started = time.monotonic()
            self.phase = phase
            self.logs.append(f"[{datetime.now():%H:%M:%S}] {phase}")

    def check_free(self, trial: bool, *, reuse: Session | None = None) -> None:
        local = self.health.refresh_local()
        if self.workflow_active():
            raise Conflict("Workspace workflow already active")
        pids = local["controller_pids"]
        if reuse:
            if any(not reuse.owns(pid) for pid in pids):
                raise Conflict("Another controller, teleop or policy is running")
        elif pids or self.health.controller_active():
            raise Conflict("Controller, teleop or policy already running")
        if trial and local["runtime_alert"] is not None:
            raise Conflict("Runtime alert requires operator clearance")

    def prepare(self, data: Record, trial: bool) -> Job:
        alias = data.get("alias")
        blind = self.health.refresh_blind()
        if not isinstance(alias, str) or not ALIAS.fullmatch(alias):
            raise ValueError("Invalid or missing checkpoint")
        if blind:
            entry = blind.models.get(alias)
            if entry is None:
                raise ValueError("Invalid or missing checkpoint")
            config, task, real_alias = entry.target
            if data.get("task", task) != task:
                raise ValueError("Invalid task")
            selection = {
                "alias": alias,
                "task": task,
                "config": "blind",
                "label": entry.label,
                "code": entry.code,
                "blind_round_id": blind.round_id,
                "method": "Blind",
                "geometry": None,
                "calibration": None,
            }
        else:
            if not checkpoint(self.cfg.models_dir / alias):
                raise ValueError("Invalid or missing checkpoint")
            model = recipe(alias)
            task = data.get("task", model["task_hint"])
            config = data.get("config", model["config_name"])
            validate_selection(task, config)
            real_alias = alias
            selection = {"config": config, "task": task, "alias": alias}
        job = Job(selection, (config, task, real_alias))
        if trial:
            defaults = presets(self.cfg)[task]
            camera = data.get("camera", "agent_5")
            if camera not in AGENTS:
                raise ValueError("Invalid camera")
            geometry = CONFIG_GEOMETRY[config]
            cal = defaults["calibration"]
            if not blind:
                geometry = data.get("geometry", geometry)
                cal = data.get("calibration") or cal
            elif geometry and not cal:
                raise ValueError("Model setup incomplete")
            now = datetime.now()
            name = alias if blind else f"{task}_{alias}"
            trial_id = f"{now:%Y%m%d_%H%M%S_%f}_{name}_{camera}"
            job.directory = self.cfg.eval_runs_dir / f"{now:%Y%m%d}" / trial_id
            params = {
                k: data.get(k, defaults[k]) for k in ("agent_lut", "desk_margin_mm", "duration_s")
            }
            if any(v is None for v in params.values()):
                raise ValueError("Invalid null trial parameter")
            job.command = build_rollout_command(
                task=task,
                config=config,
                camera=camera,
                geometry=geometry,
                calibration=cal if geometry else None,
                **params,
                trial_dir=job.directory,
                port=self.cfg.server_port,
            )
            selection.update(
                trial_id=trial_id,
                started_at=now.isoformat(),
                start_pose="task",
                camera=camera,
                **params,
            )
            if not blind:
                selection.update(
                    method=METHODS[config],
                    geometry=geometry,
                    calibration=job.command["calibration"],
                )
        return job

    def submit(self, data: Record, trial: bool) -> Record:
        with self.admission:
            if self.job or self.phase not in ("IDLE", "READY", "ERROR") or self.shutdown.is_set():
                raise Conflict("Console busy")
            reuse = self.session if self.phase == "READY" else None
            self.check_free(trial, reuse=reuse)
            job = self.prepare(data, trial)
            with self.lock:
                if reuse and (self.phase != "READY" or reuse.closing.is_set()):
                    raise Conflict("Session closing")
                self.logs.clear()
                self.log_round = job.selection.get("blind_round_id")
                self.error = ""
                self.job = job
                if trial and job.warm(self.health.server):
                    self.transition("RUNNING" if reuse else "HOMING")
                else:
                    self.transition("LOADING_MODEL")
                if not reuse:
                    self.start_worker(Session(StopGate(self.cfg.runtime_dir)))
                return {"accepted": True, "trial_id": job.selection.get("trial_id")}

    def start_worker(self, session: Session) -> None:
        self.session = session
        self.worker = threading.Thread(target=self.supervise, args=(session,), name="evaluation")
        self.worker.start()

    def clear_alert(self) -> Record:
        with self.admission:
            if self.session or self.phase not in ("IDLE", "ERROR"):
                raise Conflict("Console must be idle")
            self.check_free(False)
            self.cfg.alert_file.unlink(missing_ok=True)
            self.health.refresh_local()
            with self.lock:
                self.error = ""
                self.transition("IDLE")
            return {"cleared": True}

    def stop(self, emergency: bool, *, park: bool = False) -> Record:
        with self.admission:
            with self.lock:
                session = self.session
                if not session and park and self.phase == "ERROR" and self.unverified:
                    # Retry verification with the original gate. A second stop is an estop.
                    session = self.unverified
                    self.transition("PARKING")
                    self.start_worker(session)
                if session:
                    if (
                        emergency
                        or park
                        or self.phase == "HOMING"
                        or (self.phase == "LOADING_MODEL" and not session.controller)
                    ):
                        session.emergency |= emergency
                        session.closing.set()
                        if self.phase not in ("PARKING", "STOPPING"):
                            self.transition("PARKING" if session.controller else "STOPPING")
                    elif self.phase == "RUNNING" and self.job:
                        self.job.stop_requested = True
                        if (
                            not self.job.stop_sent
                            and session.policy
                            and session.policy.poll() is None
                        ):
                            self.job.stop_sent = True
                            with contextlib.suppress(OSError):
                                session.send({"cmd": "stop_rollout"})
            if session:
                if emergency:
                    session.gate.send(True)
            elif not park:
                pids = set(self.health.refresh_local()["controller_pids"])
                if pids - self.last_stop_pids and not self.health.controller_active():
                    self.idle_gate = StopGate(self.cfg.runtime_dir)
                self.last_stop_pids = pids
                if pids:
                    with self.lock:
                        self.park_ok = self.disabled = False
                        self.warning = "External controller stop, park not verified"
                if pids or emergency or self.health.controller_active():
                    self.idle_gate.send(emergency)
        return {"stopping": True, "emergency": emergency}

    def park_on_shutdown(self) -> None:
        self.shutdown.set()
        self.stop(False, park=True)
        if self.worker:
            self.worker.join()

    def ensure_server(self, session: Session, job: Job) -> None:
        if job.directory and job.warm(self.health.refresh_server()):
            return
        with self.lock:
            session.check(self.cfg)
            if self.phase != "LOADING_MODEL":
                self.transition("LOADING_MODEL")
            if job.blind:
                self.logs.append(f"Loading {job.selection['label']}...")
        env = dict(os.environ, OPENARM_FAST_LOAD="1", PORT=str(self.cfg.server_port))
        for args in (["stop"], ["start", *job.server_target]):
            session.check(self.cfg)
            try:
                proc = subprocess.run(
                    ["./start_server_thor.sh", *args],
                    env=env,
                    cwd=self.cfg.infer_dir,
                    timeout=360,
                    capture_output=True,
                    text=not job.blind,
                    stdin=subprocess.DEVNULL,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                if job.blind:
                    raise RuntimeError(
                        f"Model load failed; inspect server-{self.cfg.server_port}.log"
                    ) from exc
                raise
            if not job.blind:
                with self.lock:
                    self.logs.extend((proc.stdout + proc.stderr).splitlines()[-10:])
            session.check(self.cfg)
            if args[0] == "start" and proc.returncode:
                self.health.refresh_server()
                if job.blind:
                    raise RuntimeError(
                        f"Model load failed ({proc.returncode}); inspect server-{self.cfg.server_port}.log"
                    )
                raise RuntimeError(
                    f"Model load failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-500:]}"
                )
        if not job.warm(self.health.refresh_server()):
            raise RuntimeError("Inference server failed identity or health check")
        if job.blind:
            with self.lock:
                self.logs.append(f"Loaded {job.selection['label']}")

    def read_session(self, session: Session) -> None:
        """Drain stdout even between trials. Only protocol events enter the queue."""
        assert session.policy
        assert session.policy.stdout
        try:
            for line in session.policy.stdout:
                text = line.decode(errors="replace").strip()
                try:
                    data = json.loads(text)
                except ValueError:
                    data = None
                event = data.get("event") if isinstance(data, dict) else None
                protocol = event in (
                    "session_ready",
                    "rollout_started",
                    "returning",
                    "rollout_done",
                )
                with self.lock:
                    # Keep the raw protocol intact internally. Even a valid JSON event
                    # can contain a full command, traceback or calibration path.
                    blind = self.log_round is not None or self.health.blind is not None
                    if not blind:
                        self.logs.append(text[:400])
                    elif protocol or event == "session_error":
                        self.logs.append(event)
                if event == "session_error":
                    session.fault = (
                        "Policy session error"
                        if blind
                        else f"Policy session error: {data.get('error') or text}"
                    )
                elif protocol:
                    session.events.put(data)
        except Exception as exc:
            session.fault = f"Session output failed: {exc}"
        finally:
            if not session.closing.is_set() and not session.fault:
                session.fault = "Policy session output closed unexpectedly"

    def wait_event(
        self, session: Session, expected: str | tuple[str, ...], job: Job | None = None
    ) -> Record:
        allowed = (expected,) if isinstance(expected, str) else expected
        deadline = time.monotonic() + SESSION_TIMEOUT if allowed == ("session_ready",) else None
        while True:
            session.check(self.cfg)
            if job and allowed != ("rollout_done",) and job.stop_requested and not job.stop_sent:
                session.send({"cmd": "stop_rollout"})
                job.stop_sent = True
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for session_ready")
            try:
                data = session.events.get(timeout=0.05)
            except queue.Empty:
                continue
            event = data["event"]
            if job and data.get("trial_id", job.selection["trial_id"]) != job.selection["trial_id"]:
                raise RuntimeError("Unexpected rollout trial_id")
            if event == "rollout_done" and data.get("error"):
                raise RuntimeError(
                    "Policy rollout failed" if job and job.blind else str(data["error"])
                )
            if event not in allowed:
                raise RuntimeError(f"Expected {'/'.join(allowed)}, received {event}")
            return data

    def home(self, session: Session, job: Job) -> None:
        assert job.directory
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log = job.directory.parent / f"session_{stamp}" / "controller.log"
        log.parent.mkdir(parents=True)
        session.controller_log = log
        with log.open("xb") as stream, self.lock:
            session.check(self.cfg)
            if self.cfg.alert_file.exists():
                raise RuntimeError("Runtime alert before homing")
            if self.phase != "HOMING":
                self.transition("HOMING")
            atomic_write(self.pending, log.parent.name.encode())
            self.park_ok = self.disabled = False
            self.warning = ""
            self.unverified = None
            session.controller = subprocess.Popen(
                [*RESTORE, "stdbuf", "-oL", "-eL", "just", "policy-bimanual"],
                cwd=self.cfg.runtime_dir,
                env=runtime_env(),
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.health.controller = session.controller
        deadline = time.monotonic() + HOME_TIMEOUT
        while True:
            session.check(self.cfg)
            text = log.read_text(errors="replace")
            if "[HOME OK]" in text and "[LIVE]" in text and self.cfg.policy_socket.exists():
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for HOME, LIVE and policy socket")
            session.closing.wait(0.05)
        with self.lock:
            session.check(self.cfg)
            session.policy = subprocess.Popen(
                build_session_command(
                    task=job.selection["task"],
                    desk_margin_mm=job.selection["desk_margin_mm"],
                    policy_socket=self.cfg.policy_socket,
                ),
                cwd=self.cfg.infer_dir,
                env=self.cfg.policy_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        threading.Thread(
            target=self.read_session, args=(session,), name="eval-output", daemon=True
        ).start()
        self.wait_event(session, "session_ready")

    def execute(self, session: Session, job: Job) -> None:
        directory = job.directory
        assert directory
        self.check_free(True, reuse=session if session.controller else None)
        if job.command["geometry"] and not Path(job.command["calibration"]).is_file():
            raise ValueError(
                "Model setup incomplete" if job.blind else "Calibration disappeared during load"
            )
        if not session.controller:
            self.home(session, job)
        directory.mkdir(parents=True)
        job.needs_record = True
        for link, target in (("policy.log", "live_jsonl"), ("trace.jsonl", "trace_jsonl")):
            (directory / link).symlink_to(Path(job.command[target]).name)
        with self.lock:
            session.check(self.cfg)
            session.send(job.command)
            if self.phase != "RUNNING":
                self.transition("RUNNING")
        event = self.wait_event(session, ("rollout_started", "returning", "rollout_done"), job)
        if event["event"] == "rollout_started":
            event = self.wait_event(session, ("returning", "rollout_done"), job)
        if event["event"] == "returning":
            with self.lock:
                session.check(self.cfg)
                self.transition("RETURNING")
            self.wait_event(session, "rollout_done", job)

    def shutdown_policy(self, session: Session) -> None:
        policy = session.policy
        if not policy or policy.poll() is not None:
            return
        with contextlib.suppress(OSError):
            session.send({"cmd": "shutdown"})
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                policy.wait(timeout=2)
                return
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    policy.send_signal(sig)
        policy.wait(timeout=2)

    def park(self, session: Session) -> None:
        assert session.controller
        assert session.controller_log
        shutdown_error = None
        try:
            self.shutdown_policy(session)
            # During early homing, just may still be preparing CAN. Its stop recipe
            # only signals openarm_unified_150hz, which must exist for the signal to land.
            if not session.policy and not session.gate.sent:
                deadline = time.monotonic() + HOME_TIMEOUT
                while session.controller.poll() is None and time.monotonic() < deadline:
                    if not session.owns(session.controller.pid) or any(
                        session.owns(pid) for pid in controller_pids()
                    ):
                        break
                    time.sleep(0.05)
        except Exception as exc:
            shutdown_error = exc
        finally:
            session.gate.send()
        deadline = time.monotonic() + PARK_TIMEOUT
        while session.controller.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        exited = session.controller.poll() is not None
        text = session.controller_log.read_text(errors="replace")
        _, marker, after_park = text.rpartition("[PARK OK]")
        disabled = re.search(r"\bverified_8axis_disabled=ALL_OK\b", after_park) is not None
        verified = exited and bool(marker) and disabled
        with self.lock:
            self.park_ok = self.disabled = verified
            self.warning = (
                ""
                if verified
                else (
                    f"Park unverified: controller exited={exited}, PARK OK={bool(marker)}, eight-axis disabled={disabled}"
                )
            )
        if not verified:
            raise RuntimeError(self.warning)
        self.pending.unlink(missing_ok=True)
        if session.controller.returncode:
            raise RuntimeError(f"Controller exited with status {session.controller.returncode}")
        if shutdown_error:
            raise RuntimeError(f"Session shutdown failed: {shutdown_error}") from shutdown_error

    def record(self, session: Session, job: Job, error: str = "") -> None:
        assert job.directory
        row = dict(
            job.selection,
            park_ok=self.park_ok,
            verified_8axis_disabled=self.disabled,
            park_warning=self.warning,
            error=error,
            **audit(self.cfg, job.directory, run_trace_audit=False),
        )
        if session.emergency:
            row["stop_reason"] = "estop"
        elif not row["stop_reason"]:
            stopped = job.stop_requested or session.closing.is_set()
            row["stop_reason"] = error or ("operator stop" if stopped else "completed")
        if job.blind:
            for key in ("error", "stop_reason", "park_warning"):
                row[key] = blind_text(str(row[key]))
            if type(row["clamps"]) is not int:
                row["clamps"] = None
        atomic_write(job.directory / "meta.json", encode(row))
        with self.lock:
            self.last_trial = row

    def wait_io(self, session: Session, future: Future[None]) -> None:
        # A slow server script or trace audit must never delay the hardware stop.
        while not future.done():
            session.check(self.cfg)
            wait([future], timeout=0.05)
        future.result()
        session.check(self.cfg)

    def supervise(self, session: Session) -> None:
        """One owner from first admission through Ready holds to verified park."""
        errors = []
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval-io") as io_pool:
            try:
                while True:
                    session.check(self.cfg)
                    job = self.job
                    if job is None:
                        # Keep watching both processes and the alert file throughout Ready.
                        session.closing.wait(0.05)
                        continue
                    self.wait_io(session, io_pool.submit(self.ensure_server, session, job))
                    if job.directory:
                        self.execute(session, job)
                        recording = io_pool.submit(self.record, session, job)
                        job.needs_record = False
                        self.wait_io(session, recording)
                    if not session.controller:
                        break
                    with self.lock:
                        session.check(self.cfg)
                        self.job = None
                        self.transition("READY")
            except ParkRequested:
                pass
            except Exception as exc:
                errors.append(str(exc))
            finally:
                with self.lock:
                    session.closing.set()
                    if session.controller and self.phase != "PARKING":
                        self.transition("PARKING")
                if session.controller:
                    try:
                        self.park(session)
                    except Exception as exc:
                        errors.append(str(exc))
                        if not self.park_ok:
                            self.warning = self.warning or f"Unable to verify park: {exc}"
                if self.job and self.job.needs_record:
                    try:
                        self.record(session, self.job, " / ".join(errors))
                    except Exception as exc:
                        errors.append(f"Recording failed: {exc}")
        try:
            self.health.refresh_local()
        except Exception as exc:
            errors.append(f"Health refresh failed: {exc}")
        with self.admission, self.lock:
            self.last_stop_pids = set(self.health.local["controller_pids"])
            if session.controller:
                self.unverified = None if self.park_ok else session
                if session.fault and session.fault not in errors:
                    errors.append(session.fault)
                if self.health.local["runtime_alert"] is not None and not errors:
                    errors.append("Runtime alert during parking")
            if session.controller or session.emergency:
                self.idle_gate = session.gate
            self.session = self.job = None
            self.error = " / ".join(errors)
            if self.log_round:
                self.error = blind_text(self.error)
            if self.error:
                self.logs.append(self.error)
            self.transition("ERROR" if errors else "IDLE")


MUG_LUT = [int(min(i * 1.25 / 255, 1) ** 0.55 * 255) for i in range(256)]


def mug_jpeg(raw: bytes) -> tuple[bytes, str]:
    try:
        from PIL import Image
    except ImportError:
        return raw, "client"
    out = io.BytesIO()
    with Image.open(io.BytesIO(raw)) as image:
        image.convert("RGB").point(MUG_LUT * 3).save(out, format="JPEG", quality=92)
    return out.getvalue(), "server"


def open_media(root: Path, relative: str) -> io.BufferedReader:
    if (
        not relative
        or "\x00" in relative
        or relative.startswith("/")
        or "\\" in relative
        or Path(relative).suffix not in MEDIA_TYPES
        or ".." in relative.split("/")
    ):
        raise ValueError("Invalid media path")
    # Pin each directory while descending so a concurrent symlink swap cannot
    # redirect the read. Never let a named pipe block the request worker.
    parts = Path(relative).parts
    with contextlib.ExitStack() as stack:
        parent = os.open(root, os.O_DIRECTORY)
        stack.callback(os.close, parent)
        for part in parts[:-1]:
            parent = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
        name = parts[-1]
        # The supervisor publishes policy.log as an alias for the trial's live log.
        # Resolve only that known alias and still open its target with O_NOFOLLOW.
        if name == "policy.log" and len(parts) > 1:
            target = f"{parts[-2]}-live.jsonl"
            with contextlib.suppress(OSError):
                if os.readlink(name, dir_fd=parent) == target:
                    name = target
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError("Invalid media file")
        return os.fdopen(fd, "rb")


def byte_range(header: str, size: int) -> tuple[int, int]:
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match or not any(match.groups()):
        raise ValueError
    left, right = match.groups()
    start = int(left) if left else max(0, size - int(right))
    end = min(size - 1, int(right)) if left and right else size - 1
    if start > end:
        raise ValueError
    return start, end


MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".png": "image/png",
    ".json": "application/json",
    ".log": "text/plain",
}
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


def trial_media(settings: Settings, relative: str) -> io.BufferedReader:
    # Raw policy logs and earlier unblinded trials share the same media root.
    root = settings.eval_runs_dir
    blind = blind_catalog(settings)
    if blind:
        date, trial, name = relative.split("/")
        if not blind.round_id or name not in ("meta.json", f"{trial}.mp4", f"{trial}_contact.png"):
            raise ValueError("Invalid blind media")
        with open_media(root, f"{date}/{trial}/meta.json") as meta:
            row = json.load(meta)
        if (
            not isinstance(row, dict)
            or row.get("blind_round_id") != blind.round_id
            or row.get("trial_id") != trial
            or row.get("config") != "blind"
        ):
            raise ValueError("Invalid blind trial")
    return open_media(root, relative)


async def stream_media(request: web.Request, settings: Settings) -> web.StreamResponse:
    relative = request.match_info["path"]
    try:
        stream = await asyncio.to_thread(trial_media, settings, relative)
    except (OSError, RuntimeError, ValueError) as exc:
        raise web.HTTPNotFound(headers=HEADERS) from exc
    with stream:
        size = os.fstat(stream.fileno()).st_size
        headers = {**HEADERS, "Accept-Ranges": "bytes"}
        start, end = 0, size - 1
        partial = "Range" in request.headers
        if partial:
            try:
                start, end = byte_range(request.headers["Range"], size)
            except ValueError:
                headers["Content-Range"] = f"bytes */{size}"
                return web.Response(status=416, headers=headers)
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        response = web.StreamResponse(status=206 if partial else 200, headers=headers)
        remaining = end - start + 1
        response.content_type = MEDIA_TYPES[Path(relative).suffix]
        response.content_length = remaining
        await response.prepare(request)
        if request.method != "HEAD":
            stream.seek(start)
            while remaining:
                chunk = await asyncio.to_thread(stream.read, min(remaining, 256 * 1024))
                if not chunk:
                    break
                await response.write(chunk)
                remaining -= len(chunk)
        return response


def snapshot(settings: Settings, role: str, mug: bool) -> tuple[bytes, str]:
    url = settings.camera_url.rstrip("/") + f"/snapshot/{role}.jpg"
    with urlopen(url, timeout=1.5) as response:
        raw = response.read()
    return mug_jpeg(raw) if mug else (raw, "none")


def mount_eval_dashboard(
    web_app: web.Application,
    active_auth: AuthPolicy,
    *,
    runtime_dir: Path,
    panel_app=None,
    settings: Settings | None = None,
) -> Console:
    """Mount alongside the existing workspace routes, under the same auth middleware."""
    console = Console(settings or Settings(runtime_dir=Path(runtime_dir)), panel_app)
    api = "/api/eval/"
    poller = threading.Thread(
        target=console.health.poll, args=(console.shutdown,), name="eval-health", daemon=True
    )

    async def startup(_app):
        poller.start()

    async def cleanup(_app):
        await asyncio.to_thread(console.park_on_shutdown)
        if poller.ident is not None:
            await asyncio.to_thread(poller.join)

    async def state(_request):
        return web.json_response(await asyncio.to_thread(console.state), headers=HEADERS)

    async def camera(request):
        role = request.match_info["role"]
        if role not in ROLES:
            raise web.HTTPNotFound(headers=HEADERS)
        try:
            data, applied = await asyncio.to_thread(
                snapshot, console.cfg, role, request.query.get("lut") == "mug"
            )
        except (OSError, HTTPException, ValueError) as exc:
            raise web.HTTPBadGateway(headers=HEADERS) from exc
        return web.Response(
            body=data, content_type="image/jpeg", headers={**HEADERS, "X-Lut-Applied": applied}
        )

    async def media(request):
        return await stream_media(request, console.cfg)

    actions = {
        "start_trial": lambda data: console.submit(data, True),
        "load_model": lambda data: console.submit(data, False),
        "stop": lambda _: console.stop(False),
        "park": lambda _: console.stop(False, park=True),
        "estop": lambda _: console.stop(True),
        "clear_alert": lambda _: console.clear_alert(),
    }

    async def command(request):
        try:
            require_same_origin(request, strict=active_auth.strict_origin)
            if (request.content_length or 0) > 65536:
                raise ValueError("Invalid body size")
            raw = await request.read()
            if len(raw) > 65536:
                raise ValueError("Invalid body size")
            data = json.loads(raw) if raw else {}
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
            action = actions[request.path.removeprefix(api)]
            result = await asyncio.to_thread(action, data)
            return web.json_response(result, headers=HEADERS)
        except web.HTTPException as exc:
            exc.headers.update(HEADERS)
            raise
        except Conflict as exc:
            return web.json_response({"error": str(exc)}, status=409, headers=HEADERS)
        except (ValueError, OverflowError) as exc:
            return web.json_response({"error": str(exc)}, status=400, headers=HEADERS)
        except OSError as exc:
            return web.json_response({"error": str(exc)}, status=500, headers=HEADERS)

    web_app.on_startup.append(startup)
    web_app.on_cleanup.append(cleanup)
    web_app.router.add_get(api + "state", state)
    web_app.router.add_get(api + "camera/{role}.jpg", camera)
    web_app.router.add_get(api + "media/{path:.*}", media)
    for action in actions:
        web_app.router.add_post(api + action, command)
    return console
