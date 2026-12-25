"""Exercise the Eval workspace API with a simulated controller, policy, and camera bridge."""

import asyncio
import io
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from embodied_ops.workspace.auth import NoAuth
from PIL import Image

from openarm_runtime import eval_dashboard as ui

G3 = "pi05_openarm_v1_g3vla_stage2"
ALIAS = "mug47-base-30000"
CONFIG = "pi05_openarm_v1_baseline"
WARM = {"port": 8808, "warm": True, "alias": ALIAS, "task": "mug", "config": CONFIG}
PARK = "[PARK OK]\nverified_8axis_disabled=ALL_OK\n"


def checkpoint(root, name):
    path = root / name
    (path / "assets").mkdir(parents=True)
    (path / "model.safetensors").touch()
    return path


@pytest.fixture
def cfg(tmp_path):
    return ui.Settings(
        models_dir=tmp_path / "models",
        infer_dir=tmp_path / "infer",
        runtime_dir=tmp_path / "runtime",
        eval_runs_dir=tmp_path / "runs",
        policy_socket=tmp_path / "policy.sock",
        alert_file=tmp_path / "alert.json",
        blind_manifest=tmp_path / "blind.json",
    )


def test_discovery(tmp_path):
    for name in (
        "pour55-base",
        "tube58-plk-10000",
        "mug47-g3-20000",
        ALIAS,
        "tube-sf-123",
        "pour-g3",
        "mug-sf-21000",
        "mug47-g3-30000",
        "mug47-base-5000",
    ):
        checkpoint(tmp_path, name)
    (tmp_path / "calibration").mkdir()
    (checkpoint(tmp_path, "no-weights") / "model.safetensors").unlink()
    (checkpoint(tmp_path, "no-assets") / "assets").rmdir()
    rows = ui.discover_models(tmp_path)
    assert [r["alias"] for r in rows] == [
        ALIAS,
        "mug47-base-5000",
        "mug47-g3-30000",
        "mug47-g3-20000",
        "mug-sf-21000",
        "pour-g3",
        "pour55-base",
        "tube-sf-123",
        "tube58-plk-10000",
    ]
    assert [r["task_hint"] for r in rows] == ["mug"] * 5 + [
        "pour",
        "pour_v2",
        "tube",
        "tube_v2",
    ]
    assert [r["step_str"] for r in rows[5:]] == ["", "", "123", "10000"]
    assert [
        (r["config_name"], r["geometry"], r["method_label"])
        for r in rows[::2]
        if r["alias"] != "pour55-base"
    ] == [
        (CONFIG, False, "Baseline"),
        ("pi05_openarm_v1_g3vla_stage2", True, "G3VLA"),
        ("pi05_openarm_v1_spatial_forcing", False, "Spatial Forcing"),
        ("pi05_openarm_v1_plucker_ray", True, "Plucker-Ray"),
    ]


@pytest.mark.parametrize(
    ("task", "margin", "duration", "lut"),
    [
        ("pour_v2", 25, 26, "auto"),
        ("mug", 45, 22, "auto"),
        ("tube_v2", 45, 28, "none"),
        ("tube", 45, 28, "none"),
        ("pour", 25, 26, "auto"),
    ],
)
@pytest.mark.parametrize(("config", "geometry"), ui.CONFIG_GEOMETRY.items())
def test_session_and_rollout_commands(tmp_path, task, margin, duration, lut, config, geometry):
    cal = tmp_path / "rig.json"
    cal.touch()
    rollout = ui.build_rollout_command(
        task=task,
        config=config,
        geometry=geometry,
        trial_dir=tmp_path,
        camera="agent_4",
        calibration=cal,
        port=8899,
    )
    assert rollout == {
        "cmd": "rollout",
        "trial_id": tmp_path.name,
        "config": config,
        "task": task,
        "camera": "agent_4",
        "geometry": geometry,
        "calibration": str(cal) if geometry else None,
        "agent_lut": lut,
        "desk_margin_mm": margin,
        "duration_s": duration,
        "port": 8899,
        "save_video": str(tmp_path / (tmp_path.name + ".mp4")),
        "trace_jsonl": str(tmp_path / (tmp_path.name + "-trace.jsonl")),
        "live_jsonl": str(tmp_path / (tmp_path.name + "-live.jsonl")),
    }
    cmd = ui.build_session_command(task=task, desk_margin_mm=margin)
    assert cmd[:9] == [
        "env",
        "--default-signal=INT,QUIT",
        str(Path.home() / "openpi/.venv/bin/python"),
        "-u",
        "policy_session.py",
        "--task",
        task,
        "--desk-margin-mm",
        str(margin),
    ]
    assert cmd[9:] == [
        "--start-pose-speed-deg-s",
        "35",
        "--start-settle-s",
        "0.12",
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


def test_calibration_priority(cfg):
    for path in (
        cfg.models_dir / "calibration/tube.npz",
        cfg.infer_dir / "calibration/tube.npz",
        cfg.infer_dir / "calibration/live_pour_rig.json",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        assert ui.presets(cfg)["tube"]["calibration"] == str(path)
    (cfg.infer_dir / "calibration/candidate_wrist_right_dfoptix.json").touch()
    (cfg.infer_dir / "calibration/column_anchor.json").touch()
    (cfg.infer_dir / "calibration/rig_internal.json").touch()
    assert len(ui.presets(cfg)["mug"]["calibration_files"]) == 3


class Process:
    def __init__(self, code=None):
        self.returncode = code
        self.signals = []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise AssertionError("unexpected wait")
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)
        self.returncode = 0


class Policy(Process):
    def __init__(self, rig):
        super().__init__()
        self.rig = rig
        self.pid = 202
        self.messages = []
        self.lines = queue.Queue()
        self.stdout = iter(self.lines.get, None)
        self.stdin = io.BytesIO()
        self.stdin.flush = self.flush
        self.active = None
        self.lines.put(b"initializing policy\n")
        if rig.session_ready:
            self.emit("session_ready")

    def emit(self, event, **fields):
        self.lines.put(ui.encode({"event": event, **fields}) + b"\n")

    def flush(self):
        raw = self.stdin.getvalue()
        assert raw.endswith(b"\n")
        self.stdin.seek(0)
        self.stdin.truncate()
        msg = json.loads(raw)
        self.messages.append(msg)
        if msg["cmd"] == "rollout":
            assert self.active is None
            self.active = msg
            self.emit("rollout_started", trial_id=msg["trial_id"])
            self.rig.started.set()
            if not self.rig.hold:
                self.finish_rollout()
        elif msg == {"cmd": "stop_rollout"}:
            self.finish_rollout()
        else:
            assert msg == {"cmd": "shutdown"}
            if not self.rig.ignore_shutdown:
                self.exit(0)

    def finish_rollout(self):
        msg = self.active
        video = Path(msg["save_video"])
        video.write_bytes(b"video")
        video.with_name(video.stem + "_contact.png").touch()
        Path(msg["live_jsonl"]).write_text(
            'info\n{"contact_clamp":true}\n{"contact_clamp":false}\n'
        )
        Path(msg["trace_jsonl"]).write_text("{}\n")
        self.emit("returning", trial_id=msg["trial_id"])
        if not self.rig.hold_return:
            self.returned()

    def returned(self):
        self.emit("rollout_done", trial_id=self.active["trial_id"])
        self.active = None

    def exit(self, code):
        self.returncode = code
        self.lines.put(None)

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("policy_session.py", timeout)
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)
        if sig == signal.SIGTERM:
            self.exit(0)


class Runtime:
    def __init__(self, cfg):
        self.cfg = cfg
        self.server = WARM.copy()
        self.controllers = []
        self.commands = []
        self.stops = []
        self.stop_sent = threading.Event()
        self.parking = PARK
        self.controller = None
        self.policy = None
        self.hold = False
        self.hold_return = False
        self.session_ready = True
        self.ignore_shutdown = False
        self.ready = True
        self.fail_load = False
        self.loading = threading.Event()
        self.resume = threading.Event()
        self.resume.set()
        self.started = threading.Event()
        self.home = threading.Event()
        self.exits = True

    def run(self, cmd, **kwargs):
        self.commands.append(cmd)
        assert kwargs["cwd"] == self.cfg.infer_dir
        if cmd[0] == "./start_server_thor.sh":
            assert kwargs["env"]["OPENARM_FAST_LOAD"] == "1"
            assert kwargs["env"]["PORT"] == "8808"
            if cmd[1] == "stop":
                self.server = {"port": 8808, "warm": False}
                return SimpleNamespace(returncode=1, stdout="", stderr="")
            assert cmd[1] == "start"
            self.loading.set()
            assert self.resume.wait(3)
            self.server = {
                "port": 8808,
                "warm": True,
                "config": cmd[2],
                "task": cmd[3],
                "alias": cmd[4],
            }
            return SimpleNamespace(returncode=int(self.fail_load), stdout="", stderr="load")
        assert cmd[:2] == [ui.PY, "audit_trace.py"]
        assert kwargs["env"] == self.cfg.policy_env()
        trace = Path(cmd[2])
        assert trace.name == trace.parent.name + "-trace.jsonl"
        assert trace.with_name(trace.name.replace("-trace", "-live")).is_file()
        return SimpleNamespace(
            stdout=json.dumps(
                {
                    "peak_arm_tracking_error_deg": 1.2,
                    "late_ms": {"max": 4.5},
                    "latency_ms": {"median": 205},
                    "handoffs": 42,
                    "safety_stops": [],
                }
            )
        )

    def popen(self, cmd, **kwargs):
        self.commands.append(cmd)
        assert kwargs["start_new_session"] is True
        if "just" in cmd:
            assert kwargs["stdin"] == subprocess.DEVNULL
            assert kwargs["cwd"] == self.cfg.runtime_dir
            assert kwargs["env"]["OPENARM_NO_SUDO"] == "1"
            assert kwargs["env"]["PATH"].startswith(str(Path.home() / ".local/bin") + ":")
        if cmd == ["just", "stop"]:
            self.stops.append(time.monotonic())
            self.stop_sent.set()
            if self.controller:
                with self.controller_log.open("a") as f:
                    f.write(self.parking)
                if self.exits:
                    self.controller.returncode = self.controller.returncode or 0
            return Process(0)
        assert kwargs["stderr"] == -2
        if cmd[-1] == "policy-bimanual":
            path = Path(kwargs["stdout"].name)
            assert cmd == [
                "env",
                "--default-signal=INT,QUIT",
                "stdbuf",
                "-oL",
                "-eL",
                "just",
                "policy-bimanual",
            ]
            self.controller_log = path
            self.controller = Process()
            self.controller.pid = 201
            if self.ready:
                path.write_text("[HOME OK]\n[LIVE]\n")
                self.cfg.policy_socket.touch()
            self.home.set()
            return self.controller
        assert kwargs["stdin"] == kwargs["stdout"] == subprocess.PIPE
        assert kwargs["cwd"] == self.cfg.infer_dir
        assert cmd[:5] == [*ui.RESTORE, ui.PY, "-u", "policy_session.py"]
        assert cmd[-2:] == ["--policy-socket", str(self.cfg.policy_socket)]
        env = kwargs["env"]
        for key in (
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONNOUSERSITE",
            "OPENPI_DISABLE_TORCH_COMPILE",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
        ):
            assert env[key] == "1"
        assert env["JAX_PLATFORMS"] == "cpu"
        assert env["PYTHONPATH"].endswith(str(self.cfg.runtime_dir / "src"))

        self.policy = Policy(self)
        return self.policy


@pytest.fixture
def rig(cfg, monkeypatch):
    runtime = Runtime(cfg)
    monkeypatch.setattr(
        ui,
        "subprocess",
        SimpleNamespace(
            Popen=runtime.popen,
            run=runtime.run,
            PIPE=-1,
            STDOUT=-2,
            TimeoutExpired=subprocess.TimeoutExpired,
            DEVNULL=-3,
            SubprocessError=subprocess.SubprocessError,
        ),
    )
    monkeypatch.setattr(ui, "controller_pids", lambda: runtime.controllers)
    monkeypatch.setattr(ui, "server_probe", lambda cfg: runtime.server)
    checkpoint(cfg.models_dir, ALIAS)

    monkeypatch.setattr(ui, "urlopen", lambda *_a, **_kw: io.BytesIO(b'{"streams":{}}'))
    runtime.panel = SimpleNamespace(workflow=SimpleNamespace(snapshot=Mock(return_value={})))
    app = web.Application()
    runtime.app = ui.mount_eval_dashboard(
        app, NoAuth(), runtime_dir=cfg.runtime_dir, settings=cfg, panel_app=runtime.panel
    )
    runtime.app.health.refresh_server()

    async def connect():
        client = TestClient(TestServer(app))
        await client.start_server()
        return client

    with asyncio.Runner() as loop:
        runtime.loop = loop
        runtime.client = loop.run(connect())
        try:
            yield runtime
        finally:
            runtime.resume.set()
            loop.run(runtime.client.close())
            assert runtime.app.shutdown.is_set()
            assert not runtime.app.worker or not runtime.app.worker.is_alive()


def request(rig, path, data=None, code=200, *, head=False, **headers):
    async def call():
        method = "HEAD" if head else "GET" if data is None else "POST"
        async with rig.client.request(method, path, json=data, headers=headers) as response:
            raw = await response.read()
            assert response.status == code, (response.status, raw[:300])
            if response.status != 404 or "Cache-Control" in response.headers:
                assert response.headers["Cache-Control"] == "no-store"
            return response.headers, raw

    return rig.loop.run(call())


def api(rig, name="state", body=None, code=200):
    return json.loads(request(rig, "/api/eval/" + name, body, code)[1])


def finish(rig, *phases):
    deadline = time.monotonic() + 3
    while rig.app.phase not in (phases or ("IDLE", "READY", "ERROR")):
        assert time.monotonic() < deadline, rig.app.state()
        time.sleep(0.01)
    return api(rig)


def ready(rig):
    state = finish(rig)
    assert state["state"] == "READY", state
    assert state["armed"]
    assert state["controller_running"]
    assert not state["safe_to_touch"]
    assert not state["park_ok"]
    assert not state["verified_8axis_disabled"]
    assert state["current_trial_id"] is None
    return state["last_trial"]


def park(rig):
    api(rig, "park", {})
    return finish(rig)


def test_media(rig, tmp_path):
    root = rig.cfg.eval_runs_dir
    root.mkdir()
    (tmp_path / "secret.log").write_text("hidden")
    (root / "link").symlink_to(tmp_path)
    for path in (
        "../secret.log",
        "%2e%2e/secret.log",
        "%2E%2E%2Fsecret.log",
        "/etc/passwd",
        "%2Fetc/passwd",
        "link/secret.log",
        "x%00",
    ):
        request(rig, "/api/eval/media/" + path, code=404)
    for name, mime in (
        ("v.mp4", "video/mp4"),
        ("x.png", "image/png"),
        ("meta.json", "application/json"),
        ("a.log", "text/plain"),
    ):
        (root / name).write_bytes(b"0123456789")
        headers, raw = request(rig, "/api/eval/media/" + name)
        assert raw == b"0123456789"
        assert headers["Content-Type"] == mime
    for interval, expected in (
        ("2-6", "23456"),
        ("7-", "789"),
        ("-3", "789"),
        ("0-100", "0123456789"),
    ):
        headers, raw = request(rig, "/api/eval/media/v.mp4", code=206, Range="bytes=" + interval)
        assert raw == expected.encode()
        assert headers["Accept-Ranges"] == "bytes"
        assert headers["Content-Range"] == f"bytes {expected[0]}-{expected[-1]}/10"
    for interval in ("11-", "8-3", "-0", "", "0-1,4-6"):
        headers, _ = request(rig, "/api/eval/media/v.mp4", code=416, Range="bytes=" + interval)
        assert headers["Content-Range"] == "bytes */10"
    headers, raw = request(rig, "/api/eval/media/v.mp4", head=True, code=206, Range="bytes=-4")
    assert not raw
    assert headers["Content-Length"] == "4"
    (root / "large.mp4").write_bytes(b"x" * 600000)
    _, raw = request(rig, "/api/eval/media/large.mp4", code=206, Range="bytes=1-550000")
    assert raw == b"x" * 550000
    (root / "hidden.txt").touch()
    (root / "escape.log").symlink_to(tmp_path / "secret.log")
    for path in ("hidden.txt", "escape.log"):
        request(rig, "/api/eval/media/" + path, code=404)


def test_camera(rig, monkeypatch):
    out = io.BytesIO()
    Image.new("RGB", (8, 8), (70, 70, 70)).save(out, "JPEG")

    def upstream(url, timeout):
        if url.endswith("/healthz"):
            return io.BytesIO(b"{}")
        if url.endswith("/snapshot/agent_2.jpg"):
            return io.BytesIO(out.getvalue())
        raise OSError("offline")

    monkeypatch.setattr(ui, "urlopen", upstream)
    url = "/api/eval/camera/agent_2.jpg"
    headers, raw = request(rig, url)
    assert raw == out.getvalue()
    assert headers["X-Lut-Applied"] == "none"
    headers, mug = request(rig, url + "?lut=mug")
    assert headers["X-Lut-Applied"] == "server"
    assert headers["Content-Type"] == "image/jpeg"
    assert Image.open(io.BytesIO(mug)).getpixel((0, 0)) == (ui.MUG_LUT[70],) * 3
    monkeypatch.setitem(sys.modules, "PIL", None)
    headers, fallback = request(rig, url + "?lut=mug")
    assert raw == fallback
    assert headers["X-Lut-Applied"] == "client"
    request(rig, "/api/eval/camera/wrist_right.jpg", code=502)
    for path in ("unknown.jpg", "../agent.jpg", "agent_2.png", "agent%2Fetc.jpg"):
        request(rig, "/api/eval/camera/" + path, code=404)


def test_proc_and_can(tmp_path, monkeypatch):
    for i in range(4):
        for prefix in ("can", "canboard"):
            d = tmp_path / f"{prefix}{i}"
            d.mkdir()
            (d / "operstate").write_text("up\n" if prefix == "can" else "down")
    assert ui.can_states(tmp_path) == {f"can{i}": "up" for i in range(4)}
    for pid, name in [
        (101, "openarm_teleop"),
        (102, "openarm_unified_150hz"),
        (103, "run_openarm_v1_policy.py"),
        (104, "openarm_teleop.test"),
        (105, "policy_session.py"),
        (os.getpid(), "openarm_teleop"),
    ]:
        p = tmp_path / str(pid)
        p.mkdir()
        (p / "cmdline").write_bytes(f"/bin/{name}\0--x\0".encode())
    assert sorted(ui.controller_pids(tmp_path)) == [101, 102, 103, 105]
    (tmp_path / "logs").mkdir()

    port = 8808
    monkeypatch.setattr(ui, "urlopen", lambda *_a, **_kw: io.BytesIO(b"OK"))
    cfg = ui.Settings(infer_dir=tmp_path, server_port=port)
    cmd = f"python -u /app/serve_openarm_v1.py serve --port {port} --config {CONFIG} --task mug --alias {ALIAS}"
    (tmp_path / "104/cmdline").write_bytes(b"\0".join(cmd.encode().split()))
    for pid in (101, 104):
        (tmp_path / f"logs/server-{port}.pid").write_text(str(pid))
        assert ui.server_probe(cfg, tmp_path) == dict(WARM, port=port, pid=104)


@pytest.mark.parametrize("warm", [True, False])
def test_full_trial(rig, warm):
    if not warm:
        rig.server = dict(WARM, alias="mug-base")
        rig.app.health.refresh_server()
    state = api(rig)
    assert state["safe_to_touch"]
    assert state["models"][0]["is_warm"] == warm
    result = api(rig, "start_trial", {"alias": ALIAS, "camera": "agent_2"})
    row = ready(rig)
    state = api(rig)
    phases = [s.split("] ")[-1] for s in state["log_tail"] if s.startswith("[") and ":" in s[:9]]
    assert phases == ([] if warm else ["LOADING_MODEL"]) + [
        "HOMING",
        "RUNNING",
        "RETURNING",
        "READY",
    ]
    assert not rig.stops
    assert [cmd[1:] for cmd in rig.commands if cmd[0] == "./start_server_thor.sh"] == (
        [] if warm else [["stop"], ["start", CONFIG, "mug", ALIAS]]
    )
    assert row["trial_id"] == result["trial_id"]
    assert (row["clamps"], row["stop_reason"]) == (1, "completed")
    assert rig.controller_log.parent.name.startswith("session_")
    d = rig.controller_log.parent.parent / result["trial_id"]
    assert d.parent.name == d.name[:8]
    assert (d / "policy.log").readlink() == Path(d.name + "-live.jsonl")
    assert (
        request(rig, f"/api/eval/media/{d.parent.name}/{d.name}/policy.log")[1]
        == (d / "policy.log").read_bytes()
    )
    assert (d / "trace.jsonl").readlink() == Path(d.name + "-trace.jsonl")
    assert json.loads((d / "meta.json").read_text()) == row
    assert request(rig, row["video_url"])[1] == b"video"
    assert row["contact_sheet_url"].endswith(d.name + "_contact.png")
    assert not ui.Console(rig.cfg).state()["safe_to_touch"]
    state = park(rig)
    assert state["state"] == "IDLE"
    assert state["safe_to_touch"]
    assert state["park_ok"]
    assert state["verified_8axis_disabled"]
    assert not state["controller_running"]
    assert not state["armed"]
    assert rig.policy.messages[-1] == {"cmd": "shutdown"}
    assert not rig.policy.signals
    assert len(rig.stops) == 1
    assert ui.Console(rig.cfg).state()["safe_to_touch"]


@pytest.mark.parametrize(
    "markers",
    [
        "[PARK OK]",
        "verified_8axis_disabled=ALL_OK",
        "[PARK OK] verified_8axis_disabled=ALL_OKAY",
    ],
)
def test_park_unverified(rig, markers):
    rig.parking = markers
    api(rig, "start_trial", {"alias": ALIAS})
    ready(rig)
    state = park(rig)
    assert state["state"] == "ERROR"
    assert state["park_warning"]
    assert not state["safe_to_touch"]
    assert not state["park_ok"]
    assert not state["verified_8axis_disabled"]
    assert not ui.Console(rig.cfg).state()["safe_to_touch"]
    assert len(rig.stops) == 1


@pytest.mark.parametrize(
    "override",
    [
        {"alias": "../escape"},
        {"alias": "missing"},
        {"task": "invalid"},
        {"config": "unknown"},
        {"camera": "wrist_left"},
        {"geometry": True},
        {"agent_lut": "bad"},
        {"duration_s": 0},
        {"duration_s": True},
        {"duration_s": float("inf")},
        {"desk_margin_mm": -1},
        {"desk_margin_mm": float("nan")},
        {"config": G3},
        {"config": G3, "calibration": "/missing"},
    ],
)
def test_invalid_before_load(rig, override):
    rig.server = {"port": 8808, "warm": False}
    api(rig, "start_trial", {"alias": ALIAS, **override}, 400)
    assert rig.commands == []
    assert api(rig)["safe_to_touch"]


def test_alert_and_external_process(rig):
    rig.cfg.alert_file.write_text("broken json")
    api(rig, "start_trial", {"alias": ALIAS}, 409)
    assert not api(rig)["safe_to_touch"]
    rig.controllers = [13]
    for action in ("start_trial", "load_model", "clear_alert"):
        api(rig, action, {"alias": ALIAS}, 409)
    assert rig.cfg.alert_file.exists()
    assert api(rig)["controller_pids"] == [13]
    rig.controllers = []
    api(rig, "clear_alert", {})
    assert not rig.cfg.alert_file.exists()
    assert api(rig)["safe_to_touch"]
    assert not rig.commands


@pytest.mark.parametrize(("stop", "expected"), [("stop", 0), ("park", 1), ("estop", 2)])
def test_operator_stop(rig, stop, expected):
    rig.hold = True
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.started.wait(2)
    state = api(rig)
    assert state["state"] == "RUNNING"
    assert not state["park_ok"]
    assert not state["safe_to_touch"]
    assert state["current_trial_meta"]["camera"] == "agent_5"
    assert state["controller_running"]
    for action in ("start_trial", "load_model", "clear_alert"):
        api(rig, action, {"alias": ALIAS}, 409)
    api(rig, stop, {})
    api(rig, stop, {})
    state = finish(rig)
    assert len(rig.stops) == expected
    if stop == "stop":
        assert ready(rig)["stop_reason"] == "operator stop"
        assert rig.policy.messages[1:] == [{"cmd": "stop_rollout"}]
        return
    assert state["state"] == "IDLE", state
    assert rig.policy.messages[-1] == {"cmd": "shutdown"}
    if expected == 2:
        assert 0.24 <= rig.stops[1] - rig.stops[0] < 1
        assert state["last_trial"]["stop_reason"] == "estop"


def test_standalone_stop(rig):
    rig.controllers = [111]
    api(rig, "stop", {})
    api(rig, "stop", {})
    assert len(rig.stops) == 1
    api(rig, "estop", {})
    assert len(rig.stops) == 2


def test_homing_cancel(rig):
    rig.ready = False
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.home.wait(2)
    assert api(rig)["state"] == "HOMING"
    api(rig, "stop", {})
    assert finish(rig)["safe_to_touch"]
    assert not rig.policy
    assert len(rig.stops) == 1


def test_early_park_waits_for_controller_child(rig, monkeypatch):
    rig.ready = False
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.home.wait(2)
    monkeypatch.setattr(ui.os, "getsid", lambda pid: rig.controller.pid)
    api(rig, "park", {})
    assert not rig.stop_sent.wait(0.1)
    rig.controllers = [301]
    assert rig.stop_sent.wait(1)
    rig.controllers = []
    assert finish(rig)["park_ok"]
    assert len(rig.stops) == 1


@pytest.mark.parametrize("interrupt", ["cancel", "alert", "controller", "failed", "calibration"])
def test_cold_load_interlocks(rig, interrupt):
    rig.server = {"port": 8808, "warm": False}
    rig.resume.clear()
    data = {"alias": ALIAS}
    if interrupt == "calibration":
        cal = rig.cfg.models_dir / "calibration/mug.npz"
        cal.parent.mkdir()
        cal.touch()
        data["config"] = G3
    api(rig, "start_trial", data)
    assert rig.loading.wait(2)
    assert api(rig)["state"] == "LOADING_MODEL"
    if interrupt == "cancel":
        api(rig, "stop", {})
    elif interrupt == "alert":
        rig.cfg.alert_file.touch()
    elif interrupt == "controller":
        rig.controllers = [100]
    elif interrupt == "calibration":
        cal.unlink()
    else:
        rig.fail_load = True
    rig.resume.set()
    state = finish(rig)
    assert state["state"] == ("IDLE" if interrupt == "cancel" else "ERROR")
    assert not rig.controller
    assert not rig.stops
    assert state["safe_to_touch"] == (interrupt == "cancel")


def test_load_model(rig):
    api(rig, "load_model", {"alias": ALIAS})
    state = finish(rig)
    assert state["state"] == "IDLE"
    assert state["models"][0]["is_warm"]
    assert rig.commands == [
        ["./start_server_thor.sh", "stop"],
        ["./start_server_thor.sh", "start", CONFIG, "mug", ALIAS],
    ]


def test_state_does_not_wait_for_health(rig, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def slow_probe(_):
        entered.set()
        release.wait(2)
        return WARM

    monkeypatch.setattr(ui, "server_probe", slow_probe)
    probe = threading.Thread(target=rig.app.health.refresh_server)
    probe.start()
    try:
        assert entered.wait(1)
        start = time.monotonic()
        assert api(rig)["server"] == WARM
        assert time.monotonic() - start < 1
    finally:
        release.set()
        probe.join()


def test_scoring_and_ledger_removed(rig):
    for path in ("/api/eval/ledger", "/api/eval/trials", "/api/eval/ledger.csv"):
        request(rig, path, code=404)
    request(rig, "/api/eval/score", {"trial_id": "0", "score": 1}, code=404)


def test_park_requires_exit(rig, monkeypatch):
    monkeypatch.setattr(ui, "PARK_TIMEOUT", 0)
    rig.exits = False
    api(rig, "start_trial", {"alias": ALIAS})
    ready(rig)
    state = park(rig)
    assert state["state"] == "ERROR"
    assert "exited=False" in state["park_warning"]
    assert not state["safe_to_touch"]
    assert not state["verified_8axis_disabled"]
    assert state["controller_running"]
    api(rig, "load_model", {"alias": ALIAS}, 409)
    api(rig, "stop", {})
    assert len(rig.stops) == 1
    rig.controller.returncode = 0
    assert park(rig)["safe_to_touch"]
    assert len(rig.stops) == 1


@pytest.mark.parametrize("problem", ["exit", "timeout", "policy_spawn"])
def test_worker_fault_always_stops(rig, monkeypatch, problem):
    if problem == "policy_spawn":

        def popen(cmd, **kwargs):
            if "policy_session.py" in cmd:
                raise OSError("policy spawn failed")
            return rig.popen(cmd, **kwargs)

        monkeypatch.setattr(ui.subprocess, "Popen", popen)
    else:
        rig.ready = False
        if problem == "timeout":
            monkeypatch.setattr(ui, "HOME_TIMEOUT", 0)
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.home.wait(1)
    if problem == "exit":
        rig.controller.returncode = 1
    state = finish(rig)
    assert state["state"] == "ERROR"
    assert not state["safe_to_touch"]
    assert len(rig.stops) == 1
    assert rig.policy is None


def test_slow_park_can_only_be_escalated_explicitly(rig):
    rig.exits = False
    api(rig, "start_trial", {"alias": ALIAS})
    ready(rig)
    api(rig, "park", {})
    assert rig.stop_sent.wait(1)
    assert api(rig)["state"] == "PARKING"
    api(rig, "stop", {})
    api(rig, "stop", {})
    assert len(rig.stops) == 1
    rig.exits = True
    api(rig, "estop", {})
    assert len(rig.stops) == 2
    assert finish(rig)["state"] == "IDLE"


def test_incomplete_park_survives_restart(rig):
    rig.app.pending.parent.mkdir(parents=True)
    rig.app.pending.touch()
    assert not ui.Console(rig.cfg).state()["safe_to_touch"]


def test_homing_requires_all_markers_and_socket(rig):
    rig.ready = False
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.home.wait(1)
    rig.controller_log.write_text("[HOME OK]\n")
    assert not rig.started.wait(0.1)
    rig.controller_log.write_text("[HOME OK]\n[LIVE]\n")
    assert not rig.started.wait(0.1)
    rig.cfg.policy_socket.touch()
    assert rig.started.wait(1)
    ready(rig)


def test_three_rollouts_one_session(rig, monkeypatch):
    alias = "pour55-base-30000"
    checkpoint(rig.cfg.models_dir, alias)
    first = api(rig, "start_trial", {"alias": ALIAS})["trial_id"]
    assert ready(rig)["trial_id"] == first
    policy, controller = rig.policy, rig.controller
    assert policy.messages[0]["camera"] == "agent_5"
    assert next(
        cmd for cmd in rig.commands if "policy_session.py" in cmd
    ) == ui.build_session_command(
        task="mug", desk_margin_mm=45.0, policy_socket=rig.cfg.policy_socket
    )
    api(rig, "stop", {})
    api(rig, "clear_alert", {}, 409)
    assert ready(rig)["trial_id"] == first
    # Both the child of just and policy_session show up in /proc.
    rig.controllers = [301, policy.pid]
    monkeypatch.setattr(ui.os, "getsid", lambda pid: controller.pid if pid == 301 else pid)
    rig.controllers.append(999)
    api(rig, "start_trial", {"alias": alias}, 409)
    rig.controllers.pop()
    rig.resume.clear()
    api(rig, "load_model", {"alias": alias})
    assert rig.loading.wait(2)
    state = api(rig)
    assert state["state"] == "LOADING_MODEL"
    assert state["armed"]
    assert state["controller_running"]
    assert not state["safe_to_touch"]
    api(rig, "start_trial", {"alias": alias}, 409)
    rig.resume.set()
    assert ready(rig)["trial_id"] == first
    assert api(rig)["server"]["alias"] == alias
    assert len(policy.messages) == 1

    second = api(rig, "start_trial", {"alias": alias, "camera": "agent_2"})["trial_id"]
    row = ready(rig)
    assert row["trial_id"] == second
    assert row["video_url"].endswith(second + ".mp4")
    assert policy.messages[1]["camera"] == "agent_2"
    assert policy.messages[1]["task"] == "pour_v2"
    assert policy.messages[1]["desk_margin_mm"] == 25
    assert [cmd[1:] for cmd in rig.commands if cmd[0] == "./start_server_thor.sh"] == [
        ["stop"],
        ["start", CONFIG, "pour_v2", alias],
    ]

    rig.started.clear()
    rig.hold = rig.hold_return = True
    third = api(rig, "start_trial", {"alias": alias})["trial_id"]
    assert rig.started.wait(2)
    api(rig, "stop", {})
    assert finish(rig, "RETURNING")["armed"]
    assert policy.messages[-1] == {"cmd": "stop_rollout"}
    api(rig, "start_trial", {"alias": alias}, 409)
    policy.returned()
    row = ready(rig)
    assert row["trial_id"] == third
    assert row["stop_reason"] == "operator stop"
    assert request(rig, row["video_url"])[1] == b"video"
    assert [msg["cmd"] for msg in policy.messages] == ["rollout"] * 3 + ["stop_rollout"]
    assert sum("policy-bimanual" in cmd for cmd in rig.commands) == 1
    assert sum("policy_session.py" in cmd for cmd in rig.commands) == 1
    assert len(list(rig.cfg.eval_runs_dir.glob("*/*/meta.json"))) == 3
    assert rig.policy is policy
    assert rig.controller is controller
    assert not rig.stops
    rig.controllers = []
    assert park(rig)["safe_to_touch"]
    assert policy.messages[-1] == {"cmd": "shutdown"}
    assert len(rig.stops) == 1


@pytest.mark.parametrize("phase", ["READY", "RUNNING"])
@pytest.mark.parametrize("fault", ["controller", "policy", "session_error", "runtime_alert"])
def test_session_fault_parks_without_http_polling(rig, phase, fault):
    rig.hold = phase == "RUNNING"
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.started.wait(2)
    assert finish(rig, phase)["armed"]
    if fault == "controller":
        rig.controller.returncode = 2
    elif fault == "policy":
        rig.policy.exit(1)
    elif fault == "session_error":
        rig.policy.emit("session_error", error="lost feedback")
    else:
        rig.cfg.alert_file.write_text('{"fault":"latched"}')
    rig.app.worker.join(2)
    assert not rig.app.worker.is_alive()
    state = api(rig)
    assert state["state"] == "ERROR"
    assert state["error"]
    assert not state["armed"]
    assert not state["safe_to_touch"]
    assert any(line.endswith(" PARKING") for line in state["log_tail"])
    assert len(rig.stops) == 1
    if fault != "policy":
        assert rig.policy.messages[-1] == {"cmd": "shutdown"}
    if fault == "session_error":
        assert "lost feedback" in state["error"]
    if fault == "runtime_alert":
        assert state["runtime_alert"]["fault"] == "latched"
        api(rig, "clear_alert", {})
        assert api(rig)["safe_to_touch"]


@pytest.mark.parametrize("interrupt", ["park", "alert", "load_failure"])
def test_hot_load_teardown(rig, interrupt):
    api(rig, "start_trial", {"alias": ALIAS})
    ready(rig)
    rig.resume.clear()
    api(rig, "load_model", {"alias": ALIAS})
    assert rig.loading.wait(2)
    if interrupt == "load_failure":
        rig.fail_load = True
    else:
        if interrupt == "alert":
            rig.cfg.alert_file.touch()
        else:
            api(rig, "park", {})
        # Parking must not be queued behind the blocked server script.
        assert rig.stop_sent.wait(1)
        assert len(rig.stops) == 1
    rig.resume.set()
    state = finish(rig)
    assert state["state"] == ("IDLE" if interrupt == "park" else "ERROR")
    assert rig.policy.messages[-1] == {"cmd": "shutdown"}
    assert len(rig.stops) == 1


def test_park_while_returning_escalates_session_only(rig):
    rig.ignore_shutdown = rig.hold_return = True
    api(rig, "start_trial", {"alias": ALIAS})
    assert finish(rig, "RETURNING")["armed"]
    assert park(rig)["safe_to_touch"]
    assert rig.policy.signals == [signal.SIGINT, signal.SIGTERM]
    assert len(rig.stops) == 1


def test_session_ready_timeout_and_retry(rig, monkeypatch):
    rig.session_ready = False
    with monkeypatch.context() as patch:
        patch.setattr(ui, "SESSION_TIMEOUT", 0.1)
        api(rig, "start_trial", {"alias": ALIAS})
        state = finish(rig)
    assert state["state"] == "ERROR"
    assert "session_ready" in state["error"]
    assert rig.policy.messages == [{"cmd": "shutdown"}]
    assert len(rig.stops) == 1
    rig.session_ready = True
    api(rig, "start_trial", {"alias": ALIAS})
    assert ready(rig)["video_url"]


def test_park_ignores_pre_park_leader_disable_marker(rig):
    rig.ready = False
    rig.parking = "[PARK OK]\n"
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.home.wait(1)
    rig.controller_log.write_text("[HOME OK]\n  verified_8axis_disabled=ALL_OK\n[LIVE]\n")
    rig.cfg.policy_socket.touch()
    assert rig.started.wait(1)
    ready(rig)
    state = park(rig)
    assert state["state"] == "ERROR"
    assert not state["safe_to_touch"]
    assert not state["verified_8axis_disabled"]


def test_all_commands_require_same_origin(rig):
    for action in ("start_trial", "load_model", "stop", "park", "estop", "clear_alert"):
        request(
            rig, "/api/eval/" + action, {"alias": ALIAS}, 403, Origin="http://unrelated.invalid"
        )
    assert not rig.commands
    request(rig, "/api/eval/start_trial", [], 400)
    request(rig, "/api/eval/start_trial", {"note": "a" * 65536}, 400)


@pytest.mark.parametrize("workflow", ["collect", "teleop"])
def test_workflow_interlock(rig, workflow):
    rig.panel.workflow.snapshot.return_value = {"active": True, "workflow": workflow}
    assert not api(rig)["safe_to_touch"]
    for action in ("start_trial", "load_model", "clear_alert"):
        api(rig, action, {"alias": ALIAS}, 409)
    assert not rig.commands


def test_workflow_rechecked_after_load(rig):
    rig.server = {"port": 8808, "warm": False}
    rig.resume.clear()
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.loading.wait(2)
    rig.panel.workflow.snapshot.return_value = {"active": True}
    rig.resume.set()
    assert finish(rig)["state"] == "ERROR"
    assert rig.controller is None
    assert not rig.stops


def test_geometry_trial_and_next_run_replaces_last_video(rig):
    cal = rig.cfg.infer_dir / "calibration/live_pour_rig.json"
    cal.parent.mkdir(parents=True)
    cal.touch()
    alias = "mug47-g3-30000"
    checkpoint(rig.cfg.models_dir, alias)
    first = api(rig, "start_trial", {"alias": alias})["trial_id"]
    row = finish(rig)["last_trial"]
    assert rig.policy.messages[0]["geometry"]
    assert rig.policy.messages[0]["calibration"] == str(cal)
    assert row["calibration"] == str(cal)
    assert row["method"] == "G3VLA"
    assert row["trial_id"] == first
    rig.started.clear()
    rig.hold = True
    second = api(rig, "start_trial", {"alias": alias})["trial_id"]
    assert rig.started.wait(2)
    assert api(rig)["state"] == "RUNNING"
    api(rig, "stop", {})
    done = finish(rig)
    assert done["state"] == "READY"
    assert done["last_trial"]["trial_id"] == second


@pytest.mark.parametrize("running", [False, True])
def test_cleanup_parks_session(rig, running):
    rig.hold = running
    api(rig, "start_trial", {"alias": ALIAS})
    assert rig.started.wait(2)
    if not running:
        ready(rig)
    rig.loop.run(rig.client.close())
    assert rig.policy.messages[-1] == {"cmd": "shutdown"}
    assert len(rig.stops) == 1
    assert rig.app.state()["safe_to_touch"]
    assert not rig.app.worker.is_alive()
    assert not any(t.name == "eval-health" for t in threading.enumerate())


def test_workspace_injection_and_reverse_interlock(rig, monkeypatch, tmp_path):
    from openarm_runtime import web_workspace
    from openarm_runtime.panel import L1OperatorPanelAdapter

    root = Path(__file__).resolve().parents[1]
    adapter = L1OperatorPanelAdapter(root, root / "configs/collection/default.toml")
    monkeypatch.setattr(ui, "Settings", lambda **_: rig.cfg)
    app, panel, _ = web_workspace.create_openarm_workspace_app(
        adapter, vl1s_web_socket=tmp_path / "test.sock"
    )
    start = Mock(return_value={"active": True})
    monkeypatch.setattr(panel, "start", start)

    async def run():
        async with TestClient(TestServer(app)) as client:
            html = await (await client.get("/")).text()
            for fragment in (
                "oa-eval-panel",
                "oa-eval-active",
                "b.textContent.trim() === 'Inference'",
                "location.hash === '#eval' || location.hash === '#inference'",
                "window.__oaEvalActive",
                "oa-eval-change",
                "/api/eval/",
                "Start rollout",
                'id="oa-eval-park" hidden>Park</button>',
                "action('park')",
                "READY",
                "playsinline",
                "X-Lut-Applied",
            ):
                assert fragment in html
            for removed in (
                "data-oa-eval-tab",
                "data-score=",
                "ledger.csv",
                "oa-eval-estop",
                "oa-eval-legacy",
                "已停稳",
                "推理服务",
                ":8768",
            ):
                assert removed not in html
            assert "/* EVAL_" not in html
            assert (await (await client.get("/api/eval/state")).json())["state"] == "IDLE"
            origin = {"Origin": str(client.make_url("/")).rstrip("/")}
            rig.resume.clear()
            try:
                response = await client.post(
                    "/api/eval/load_model", json={"alias": ALIAS}, headers=origin
                )
                assert response.status == 200
                assert await asyncio.to_thread(rig.loading.wait, 2)
                payload = {"workflow": "teleop", "values": {"side": "both"}}
                response = await client.post("/api/start", json=payload, headers=origin)
                assert response.status == 409
                start.assert_not_called()
            finally:
                rig.resume.set()

            async def wait_for(phase):
                async with asyncio.timeout(3):
                    while True:
                        state = await (await client.get("/api/eval/state")).json()
                        assert state["state"] != "ERROR", state
                        if state["state"] == phase:
                            return state
                        await asyncio.sleep(0.01)

            await wait_for("IDLE")
            response = await client.post(
                "/api/eval/start_trial", json={"alias": ALIAS}, headers=origin
            )
            assert response.status == 200
            assert (await wait_for("READY"))["armed"]
            for workflow in ("collect", "teleop"):
                response = await client.post(
                    "/api/start", json={"workflow": workflow}, headers=origin
                )
                assert response.status == 409
            start.assert_not_called()
            assert (await client.post("/api/eval/park", headers=origin)).status == 200
            assert (await wait_for("IDLE"))["safe_to_touch"]
            for workflow in ("collect", "teleop"):
                response = await client.post(
                    "/api/start", json={"workflow": workflow}, headers=origin
                )
                assert response.status == 200
            assert start.call_count == 2

    rig.loop.run(run())


def test_authenticated_routes_and_strict_origin(rig, tmp_path):
    from embodied_ops.workspace.auth import PasswordCookieAuth

    async def run():
        auth = PasswordCookieAuth(tmp_path)
        app = web.Application(middlewares=[auth.middleware])
        ui.mount_eval_dashboard(app, auth, runtime_dir=rig.cfg.runtime_dir, settings=rig.cfg)
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/api/eval/state")).status == 401
            assert (await client.post("/api/eval/stop")).status == 401
            auth.sessions["test-session"] = time.monotonic() + 60
            client.session.cookie_jar.update_cookies({auth.cookie_name: "test-session"})
            assert (await client.get("/api/eval/state")).status == 200
            assert (await client.post("/api/eval/stop")).status == 403
            origin = str(client.make_url("/")).rstrip("/")
            result = await client.post("/api/eval/clear_alert", headers={"Origin": origin})
            assert result.status == 200

    rig.loop.run(run())
    assert not rig.commands


G3_ALIAS = "mug47-g3-30000"
ROUND = "20261223_r1"


def blind_entry(code="A", real=ALIAS, task="mug"):
    return {
        "code": code,
        "label": f"Model {code}",
        "blind_alias": f"{task}-{code}",
        "real_alias": real,
    }


def manifest(cfg, *entries, **overrides):
    data = {
        "version": 1,
        "round_id": ROUND,
        "step_filter": "30000",
        "tasks": {"mug": list(entries) or [blind_entry()]},
        **overrides,
    }
    cfg.blind_manifest.write_text(json.dumps(data))


def assert_blind(value, *extra):
    raw = json.dumps(value).lower()
    for token in (
        ALIAS,
        G3_ALIAS,
        *ui.CONFIG_GEOMETRY,
        *ui.METHODS.values(),
        "spatial_forcing",
        "plucker",
        "calibration_candidates",
        "live_pour_rig.json",
        ".npz",
        *extra,
    ):
        assert token.lower() not in raw


def test_blind_catalog_filters_and_rejects_real_or_unlisted_checkpoints(rig):
    cfg = rig.cfg
    for name in (
        G3_ALIAS,
        "mug47-base-15000",
        "mug47-sf-20000",
        "mug47-plk-27000",
        "legacy",
        "mug47-unknown-30000",
        "mug47-sf-30000",
    ):
        checkpoint(cfg.models_dir, name)
    entries = [
        blind_entry("C", G3_ALIAS),
        blind_entry(),
        blind_entry("D", "mug47-base-15000"),
        blind_entry("E", "mug47-unknown-30000"),
        blind_entry("F", "mug47-plk-30000"),
    ]
    manifest(cfg, *entries)
    rig.server["pid"] = 999
    state = api(rig)
    assert state["blind_mode"] is True
    assert state["blind_round_id"] == ROUND
    assert state["configs"] == {}
    assert state["models"] == [
        {
            "alias": f"mug-{code}",
            "label": f"Model {code}",
            "code": code,
            "task_hint": "mug",
            "config_name": "blind",
            "geometry": None,
            "method_label": "Blind",
            "step_str": "30000",
            "is_warm": code == "A",
        }
        for code in ("C", "A")
    ]
    assert state["server"] == {
        "port": 8808,
        "warm": True,
        "task": "mug",
        "alias": "mug-A",
        "label": "Model A",
    }
    for task, preset in state["presets"].items():
        assert preset["calibration"] is None
        assert preset["calibration_files"] == []
        for key in ("duration_s", "agent_lut", "desk_margin_mm"):
            assert preset[key] == ui.TASK_PRESETS[task][key]
    assert_blind(state, "legacy", "15000", "20000", "27000", "mug47")
    for alias in (None, [], "mug-D", "mug-E", "mug-F", *(p.name for p in cfg.models_dir.iterdir())):
        for trial in (False, True):
            with pytest.raises(ValueError, match=r"^Invalid or missing checkpoint$"):
                rig.app.prepare({"alias": alias}, trial)
    for task in ("pour_v2", None, []):
        with pytest.raises(ValueError, match=r"^Invalid task$"):
            rig.app.prepare({"alias": "mug-A", "task": task}, False)
    assert api(rig, "start_trial", {"alias": ALIAS}, 400) == {
        "error": "Invalid or missing checkpoint"
    }
    assert not rig.commands


@pytest.mark.parametrize(
    "bad",
    [
        {"version": 2},
        {"round_id": ""},
        {"tasks": {"other": []}},
        {"tasks": {"mug": [blind_entry()], "pour": [blind_entry()]}},
        {"tasks": {"mug": [blind_entry(), blind_entry("B", "../bad")]}},
        {"tasks": {"mug": [dict(blind_entry(), blind_alias="../bad")]}},
        {"tasks": {"mug": [dict(blind_entry(), label=G3)]}},
        {"tasks": {"mug": [dict(blind_entry(), blind_alias=ALIAS)]}},
        {"tasks": {"mug": [{}]}},
        {"tasks": []},
        {"step_filter": []},
    ],
)
def test_invalid_blind_manifest_never_falls_back_to_discovery(cfg, bad):
    checkpoint(cfg.models_dir, ALIAS)
    manifest(cfg, **bad)
    app = ui.Console(cfg)
    app.health.server = WARM
    state = app.state()
    assert state["blind_mode"]
    assert state["error"]
    assert state["models"] == []
    assert state["server"] == {"port": 8808, "warm": False}
    assert_blind(state)
    for alias in (ALIAS, "mug-A"):
        with pytest.raises(ValueError, match="Invalid or missing checkpoint"):
            app.prepare({"alias": alias}, False)


def test_blind_reload_during_session_and_malformed_manifest(rig):
    cfg = rig.cfg
    assert "blind_mode" not in api(rig)
    api(rig, "start_trial", {"alias": ALIAS})
    old = ready(rig)
    rig.app.logs.append(f"{ALIAS} {CONFIG}")
    manifest(cfg)
    state = api(rig)
    assert state["last_trial"] is None
    assert not state["log_tail"]
    assert_blind(state)
    request(rig, old["video_url"], code=404)

    other = "tube58-sf-20000"
    checkpoint(cfg.models_dir, other)
    tasks = {"tube_v2": [blind_entry("B", other, "tube_v2")]}
    manifest(cfg, tasks=tasks, round_id="next", step_filter=20000)
    state = api(rig)
    assert state["blind_round_id"] == "next"
    assert state["server"] == {"port": 8808, "warm": False}
    assert [(r["alias"], r["step_str"]) for r in state["models"]] == [("tube_v2-B", "20000")]
    assert_blind(state, other)
    api(rig, "load_model", {"alias": "mug-A"}, 400)
    manifest(cfg, tasks=tasks, step_filter="")
    assert rig.app.prepare({"alias": "tube_v2-B"}, False).server_target == (
        "pi05_openarm_v1_spatial_forcing",
        "tube_v2",
        other,
    )
    (cfg.models_dir / other / "model.safetensors").unlink()
    assert not api(rig)["models"]
    api(rig, "load_model", {"alias": "tube_v2-B"}, 400)

    for content in (b"{", b"null", b"\xff", None):
        if content is None:
            cfg.blind_manifest.unlink()
            cfg.blind_manifest.symlink_to(cfg.models_dir / "missing")
        else:
            cfg.blind_manifest.write_bytes(content)
        state = api(rig)
        assert state["blind_mode"]
        assert "manifest" in state["error"]
        assert state["models"] == []
        assert not state["configs"]
        assert_blind(state)
        api(rig, "load_model", {"alias": ALIAS}, 400)
    cfg.blind_manifest.unlink()
    assert api(rig)["server"] == WARM
    assert park(rig)["safe_to_touch"]


@pytest.fixture
def blind_rig(rig, monkeypatch):
    cfg = rig.cfg
    checkpoint(cfg.models_dir, G3_ALIAS)
    cal = cfg.infer_dir / "calibration/live_pour_rig.json"
    cal.parent.mkdir(parents=True)
    cal.touch()
    manifest(cfg, blind_entry("A", G3_ALIAS), blind_entry("B", ALIAS))
    rig.private = " ".join([ALIAS, G3_ALIAS, *ui.CONFIG_GEOMETRY, *ui.METHODS.values(), str(cal)])

    def noisy_run(cmd, **kwargs):
        proc = rig.run(cmd, **kwargs)
        proc.stdout = proc.stderr = "raw script output " + rig.private
        return proc

    monkeypatch.setattr(ui.subprocess, "run", noisy_run)
    return rig


def test_blind_load_and_rollout(blind_rig):
    rig = blind_rig
    cal = rig.cfg.infer_dir / "calibration/live_pour_rig.json"
    body = {
        "alias": "mug-A",
        "task": "mug",
        "camera": "agent_2",
        "config": CONFIG,
        "geometry": False,
        "calibration": "/tmp/fake.npz",
        "label": ALIAS,
        "code": "X",
        "agent_lut": "none",
        "duration_s": 12,
        "desk_margin_mm": 50,
    }
    api(rig, "load_model", body)
    loaded = finish(rig)
    assert loaded["state"] == "IDLE"
    assert "Loading Model A..." in loaded["log_tail"]
    assert "Loaded Model A" in loaded["log_tail"]
    assert loaded["server"]["alias"] == "mug-A"
    assert_blind(loaded, "raw script output", str(cal))
    rig.hold = True
    trial = api(rig, "start_trial", body)["trial_id"]
    assert re.fullmatch(r"\d{8}_\d{6}_\d{6}_mug-A_agent_2", trial)
    assert rig.started.wait(2)
    assert [cmd for cmd in rig.commands if cmd[0] == "./start_server_thor.sh"] == [
        ["./start_server_thor.sh", "stop"],
        ["./start_server_thor.sh", "start", G3, "mug", G3_ALIAS],
    ]
    running = api(rig)
    assert_blind(running, str(cal))
    assert running["current_trial_id"] == trial
    selection = running["current_trial_meta"]
    assert selection == {
        "trial_id": trial,
        "label": "Model A",
        "code": "A",
        "alias": "mug-A",
        "blind_round_id": ROUND,
        "config": "blind",
        "method": "Blind",
        "geometry": None,
        "calibration": None,
        "task": "mug",
        "camera": "agent_2",
        "start_pose": "task",
        "started_at": selection["started_at"],
        "agent_lut": "none",
        "duration_s": 12,
        "desk_margin_mm": 50,
    }
    cmd = rig.policy.messages[0]
    assert (cmd["config"], cmd["geometry"], cmd["calibration"]) == (G3, True, str(cal))
    directory = rig.cfg.eval_runs_dir / trial[:8] / trial
    for key, suffix in (
        ("save_video", ".mp4"),
        ("trace_jsonl", "-trace.jsonl"),
        ("live_jsonl", "-live.jsonl"),
    ):
        assert Path(cmd[key]) == directory / (trial + suffix)
    rig.policy.lines.put((rig.private + "\n").encode())
    rig.policy.emit("diagnostic", private=rig.private)
    rig.policy.finish_rollout()
    row = ready(rig)
    assert selection.items() <= row.items()
    assert json.loads((directory / "meta.json").read_text()) == row
    assert_blind(row, str(cal))
    assert_blind(api(rig), str(cal))
    assert_blind(list(rig.app.logs))
    assert "rollout_done" in rig.app.logs
    assert request(rig, row["video_url"])[1] == b"video"
    assert row["contact_sheet_url"].endswith(trial + "_contact.png")
    prefix = f"/api/eval/media/{trial[:8]}/{trial}/"
    assert json.loads(request(rig, prefix + "meta.json")[1]) == row
    request(rig, prefix + "policy.log", code=404)

    rig.hold = False
    api(rig, "start_trial", dict(body, alias="mug-B", geometry=True))
    assert ready(rig)["label"] == "Model B"
    cmd = rig.policy.messages[-1]
    assert (cmd["config"], cmd["geometry"], cmd["calibration"]) == (CONFIG, False, None)
    assert_blind(park(rig), "raw script output")


def test_blind_load_failure(blind_rig):
    rig = blind_rig
    rig.fail_load = True
    api(rig, "load_model", {"alias": "mug-A"})
    state = finish(rig)
    assert state["state"] == "ERROR"
    assert state["error"] == "Model load failed (1); inspect server-8808.log"
    assert_blind(state, "raw script output")
    assert_blind(list(rig.app.logs), "raw script output")
    assert not rig.controller


def test_blind_calibration_removed_while_loading(blind_rig):
    rig = blind_rig
    rig.resume.clear()
    api(rig, "start_trial", {"alias": "mug-A"})
    assert rig.loading.wait(2)
    (rig.cfg.infer_dir / "calibration/live_pour_rig.json").unlink()
    rig.resume.set()
    state = finish(rig)
    assert state["state"] == "ERROR"
    assert not rig.controller
    assert_blind(state)


@pytest.mark.parametrize("event", ["session_error", "rollout_done"])
def test_blind_policy_fault_and_live_log_do_not_leak(blind_rig, event):
    rig = blind_rig
    rig.hold = True
    api(rig, "start_trial", {"alias": "mug-A"})
    assert rig.started.wait(2)
    cmd = rig.policy.messages[0]
    Path(cmd["live_jsonl"]).write_text(json.dumps({"safety_stop": rig.private}))
    rig.policy.emit(event, error=rig.private, trial_id=cmd["trial_id"])
    state = finish(rig)
    assert state["state"] == "ERROR"
    assert state["park_ok"]
    assert state["last_trial"]["error"]
    assert_blind(state)
    assert_blind(list(rig.app.logs))
    assert_blind(Path(cmd["save_video"]).with_name("meta.json").read_text())
