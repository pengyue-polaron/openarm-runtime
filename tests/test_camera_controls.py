"""Camera locks with a synthetic UVC device, monotonic clock and MMAP queue."""

import errno
import io
import json
import mmap
import os
import struct
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from embodied_ops.runtime.camera_http import CameraPreviewHttpServer

from openarm_runtime import camera_bridge, camera_service
from openarm_runtime import v4l2_native as v4l
from openarm_runtime.camera_preview import CameraPreviewServer
from openarm_runtime.cameras import CameraSetValidator
from openarm_runtime.collection.configuration import load_collection_config
from openarm_runtime.collection.raw_recording import RAW_CAPTURE_CONTRACT, RawEpisodeRecorder
from openarm_runtime.collection.schema import ValidatedSample
from openarm_runtime.configuration import CameraConfig, ConfigError, load_system_config

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / "configs/system/openarm.toml"
CONFIG = load_system_config(SYSTEM)
CAMERAS = {s.role: s for s in CONFIG.cameras.streams}
AGENT = CAMERAS["agent"]
DEVICE = CameraConfig("agent", True, True, 640, 480, 30, "v4l2", "test", 0)


@pytest.mark.parametrize(
    "changes",
    [
        {"exposure_mode": "priority"},
        {"exposure_mode": "manual"},
        {"exposure_mode": "manual", "exposure_absolute": True},
        {"exposure_mode": "manual", "exposure_absolute": 0},
        {"exposure_mode": "auto", "exposure_absolute": 100},
        {"exposure_absolute": 100},
        {"gain": 0},
        {"exposure_mode": "auto", "gain": 1},
        {"exposure_mode": "manual", "exposure_absolute": 100, "gain": -1},
        {"exposure_mode": "manual", "exposure_absolute": 100, "gain": False},
        {"white_balance_mode": "locked"},
        {"white_balance_mode": "manual"},
        {"white_balance_mode": "manual", "white_balance_temperature": -1},
        {"white_balance_mode": "manual", "white_balance_temperature": 3700.0},
        {"white_balance_mode": "auto", "white_balance_temperature": 3700},
        {"white_balance_temperature": 3400},
        {"power_line_frequency": 1},
        {"power_line_frequency": False},
        {"power_line_frequency": 50.0},
        {"enabled": False, "device_id": None, "power_line_frequency": 0},
        {
            "enabled": False,
            "device_id": None,
            "exposure_mode": "manual",
            "exposure_absolute": 1,
            "gain": 1,
        },
    ],
)
def test_invalid_controls(changes):
    with pytest.raises(ConfigError, match="camera agent"):
        replace(DEVICE, **changes)


def test_optional_toml_controls(tmp_path):
    toml = tmp_path / "system.toml"
    toml.write_text(
        "\n".join(
            line
            for line in SYSTEM.read_text().splitlines()
            if line.partition(" = ")[0] not in DEVICE.control_settings
        )
    )
    config = load_system_config(toml)
    assert config.schema_version == 5
    assert all(s.control_settings == DEVICE.control_settings for s in config.cameras.streams)
    toml.write_text(SYSTEM.read_text().replace("gain = 64", "gain = true", 1))
    with pytest.raises(ConfigError, match="gain"):
        load_system_config(toml)


def test_calibration_preserved_and_forwarded(monkeypatch):
    validator = CameraSetValidator(CONFIG.cameras)
    assert len(validator._config.streams) == 7
    native = Mock()
    monkeypatch.setattr(camera_bridge, "NativeV4L2Stream", native)
    for s in validator._config.streams:
        assert s is not CAMERAS[s.role]
        assert s == CAMERAS[s.role]
        assert s.power_line_frequency == 50
        if s.role.startswith("wrist"):
            assert s.exposure_mode == "device"
            assert s.white_balance_mode == "auto"
            assert s.exposure_absolute is s.gain is s.white_balance_temperature is None
        else:
            assert s.exposure_mode == s.white_balance_mode == "manual"
            assert (s.exposure_absolute, s.gain) == (100, 64)
            assert s.white_balance_temperature == (3700 if s.role in ("agent", "agent_2") else 3400)
        camera_bridge._NativeV4L2Backend().open(s)
        assert s.control_settings.items() <= native.call_args.kwargs.items()


@pytest.mark.parametrize(
    "spec",
    [
        replace(DEVICE, exposure_mode="manual", exposure_absolute=10, gain=0),
        replace(DEVICE, white_balance_mode="auto"),
        replace(DEVICE, white_balance_mode="manual", white_balance_temperature=3400),
        replace(DEVICE, power_line_frequency=0),
    ],
)
def test_opencv_refuses_unsupported_settings(spec):
    with pytest.raises(RuntimeError, match="OpenCV"):
        camera_bridge._OpenCvBackend().open(spec)


class FakeCamera:
    """Each blocking select advances at most one frame. No real video nodes are opened."""

    def __init__(self):
        self.now = 0.0
        self.sequence = 0
        self.values = dict.fromkeys(v4l._CONTROL_IDS, 0)
        self.limits = {}
        self.errors = {}
        self.stuck = {}
        self.events = []
        self.writes = []
        self.pending = 0
        self.on_ready = None
        self.stream = None
        self.published = threading.Event()

    def prepare(self, stream):
        self.stream = stream
        stream._fd = os.open(os.devnull, os.O_RDWR)
        stream._mmaps = [mmap.mmap(-1, 4) for _ in range(2)]

    def select(self, readers, writers, errors, timeout):
        if not timeout:
            return (readers[:1] if self.pending else [], [], [])
        if self.stream._latest is not None:
            if self.on_ready:
                callback, self.on_ready = self.on_ready, None
                callback()
            else:
                self.published.set()
                self.stream._stop.wait(2)
                return [], [], []
        self.now += min(1 / 30, timeout)
        return (readers[:1] if timeout >= 1 / 30 else [], [], [])

    def ioctl(self, fd, op, buf, mutate=False):
        self.events.append(op)
        if op in (v4l._VIDIOC_STREAMON, v4l._VIDIOC_STREAMOFF):
            return
        if op == v4l._VIDIOC_DQBUF:
            self.sequence += 1
            self.pending = max(0, self.pending - 1)
            struct.pack_into("<I", buf, 8, 4)
            struct.pack_into("<I", buf, 56, self.sequence)
            return
        if op == v4l._VIDIOC_QBUF:
            return
        ctrl, value = struct.unpack_from("<Ii", buf)
        name = next(k for k, v in v4l._CONTROL_IDS.items() if v == ctrl)
        if op == v4l._VIDIOC_QUERYCTRL:
            assert len(buf) == 68
            if name not in self.values:
                raise OSError(errno.EINVAL, "unsupported")
            flags = 0x10 if name in v4l._MANUAL_CONTROLS else 0
            limits = self.limits.get(name, (0, 10000, flags))
            struct.pack_into("<ii8xI", buf, 40, *limits)
        elif op == v4l._VIDIOC_S_CTRL:
            self.writes.append((name, value, self.now, self.sequence))
            if self.errors.get(name):
                raise OSError(self.errors[name].pop(0), "busy")
            self.values[name] = self.stuck.get(name, value)
        else:
            assert op == v4l._VIDIOC_G_CTRL
            struct.pack_into("<i", buf, 4, self.values[name])

    def open(self, spec=AGENT, *, pixel_format="YUYV"):
        return v4l.NativeV4L2Stream(
            role=spec.role,
            device_resolver=lambda: Path(os.devnull),
            width=2,
            height=1,
            fps=30,
            pixel_format=pixel_format,
            auto_start=False,
            **spec.control_settings,
        )


@pytest.fixture
def camera(monkeypatch):
    device = FakeCamera()
    monkeypatch.setattr(v4l.NativeV4L2Stream, "_prepare_device_once", lambda s: device.prepare(s))
    monkeypatch.setattr(v4l, "_RECONNECT_BACKOFF_S", 0)
    monkeypatch.setattr(v4l, "fcntl", SimpleNamespace(ioctl=device.ioctl))
    monkeypatch.setattr(v4l, "select", SimpleNamespace(select=device.select))
    monkeypatch.setattr(
        v4l,
        "time",
        SimpleNamespace(monotonic=lambda: device.now, monotonic_ns=lambda: int(device.now * 1e9)),
    )
    yield device
    if device.stream:
        device.stream.close()


def test_streamon_order_settle_and_transient_retry(camera):
    camera.errors = {"exposure_absolute": [errno.EACCES], "gain": [errno.EBUSY]}
    stream = camera.open()
    assert not camera.events
    stream.start()
    assert camera.published.wait(1)
    assert camera.events[:9] == [v4l._VIDIOC_STREAMON] + [v4l._VIDIOC_QUERYCTRL] * 8
    assert [(name, value) for name, value, _, _ in camera.writes] == [
        ("exposure_auto_priority", 0),
        ("power_line_frequency", 1),
        ("exposure_auto", 1),
        ("autogain", 0),
        ("auto_white_balance", 0),
        ("exposure_absolute", 100),
        ("exposure_absolute", 100),
        ("gain", 64),
        ("gain", 64),
        ("white_balance_temperature", 3700),
    ]
    assert camera.writes[5][2] - camera.writes[4][2] >= 0.1
    assert camera.writes[5][3] >= 3
    assert camera.events.count(v4l._VIDIOC_DQBUF) == camera.events.count(v4l._VIDIOC_QBUF)
    assert (
        camera.events[: camera.events.index(v4l._VIDIOC_G_CTRL)].count(v4l._VIDIOC_QBUF)
        >= camera.writes[-1][3] + 4
    )
    assert len(stream.history()) == 1
    assert stream.latest().kernel_sequence == camera.sequence
    stats = stream.stats().to_dict()["controls"]
    assert stats["generation"] == 1
    assert stats["state"] == "verified"
    assert stats["actual"] == camera.values
    assert stats["requested"].items() <= stats["actual"].items()
    assert stats["last_verified_monotonic_ns"] > 0


@pytest.mark.parametrize("problem", ["unsupported", "disabled", "range", "read_only"])
def test_mandatory_preflight_before_any_writes(camera, problem):
    if problem == "unsupported":
        del camera.values["exposure_auto"]
    else:
        camera.limits["exposure_absolute"] = {
            "disabled": (0, 1000, 1),
            "range": (1, 99, 0),
            "read_only": (1, 1000, 4),
        }[problem]
    stream = camera.open()
    stream.start()
    with pytest.raises(RuntimeError, match="exposure_"):
        stream.capture(timeout_s=1)
    assert not camera.writes
    assert stream.stats().controls["state"] == "fault"


def test_stuck_readback_retries_then_fails_closed(camera):
    camera.stuck["gain"] = 63
    stream = camera.open()
    stream.start()
    with pytest.raises(RuntimeError, match="gain=63"):
        stream.capture(timeout_s=2)
    stats = stream.stats()
    assert stats.frames_captured == 0
    assert stats.controls["mismatch_count"] == 3
    assert stats.controls["generation"] == 0
    assert stats.controls["state"] == "fault"
    assert [name for name, *_ in camera.writes].count("power_line_frequency") == 3


def test_d405_optional_controls_and_cached_readback(camera):
    camera.values = {
        "auto_white_balance": 0,
        "power_line_frequency": 0,
        "white_balance_temperature": 4200,
    }
    camera.pending = 2
    stream = camera.open(CAMERAS["wrist_left"])
    stream.start()
    assert camera.published.wait(1)
    controls = stream.stats().controls
    assert controls["requested"] == {"power_line_frequency": 1, "auto_white_balance": 1}
    assert "exposure_auto" in controls["unsupported"]
    assert controls["actual"] == camera.values
    assert camera.sequence == 2 + 4 + 1
    assert len(camera.writes) == 2


@pytest.mark.parametrize(("hz", "code"), [(0, 0), (50, 1), (60, 2)])
def test_auto_exposure_and_priority_best_effort(camera, hz, code):
    camera.errors["exposure_auto_priority"] = [errno.EACCES]
    camera.values["exposure_auto_priority"] = 1
    stream = camera.open(replace(DEVICE, power_line_frequency=hz, exposure_mode="auto"))
    stream.start()
    assert camera.published.wait(1)
    controls = stream.stats().controls
    assert controls["requested"] == {"power_line_frequency": code, "exposure_auto": 3}
    assert controls["actual"]["exposure_auto_priority"] == 1


def test_depth_never_touches_controls(camera):
    stream = camera.open(pixel_format="Z16 ")
    stream.start()
    assert camera.published.wait(1)
    assert camera.events == [v4l._VIDIOC_STREAMON, v4l._VIDIOC_DQBUF, v4l._VIDIOC_QBUF]
    assert stream.stats().controls["generation"] == 0


def test_periodic_drift_clears_history_and_repairs_before_publication(camera):
    stream = camera.open()
    del camera.values["autogain"]

    def drift():
        camera.now = stream._next_control_check
        camera.values["gain"] = 20

    camera.on_ready = drift
    stream.start()
    assert camera.published.wait(1)
    controls = stream.stats().controls
    assert controls["state"] == "verified"
    assert controls["actual"]["gain"] == 64
    assert controls["reapply_count"] == controls["mismatch_count"] == 1
    assert controls["generation"] == 2
    assert "autogain" in controls["unsupported"]
    assert stream.stats().frames_captured == 2
    assert len(stream.history()) == 1
    assert stream.latest().source_sequence > 2


def test_periodic_readback_ignores_unmanaged_drift_and_keeps_generation(camera):
    stream = camera.open(CAMERAS["wrist_left"])

    def change_auto_temperature():
        camera.now = stream._next_control_check
        camera.values["white_balance_temperature"] = 4100

    camera.on_ready = change_auto_temperature
    stream.start()
    assert camera.published.wait(1)
    controls = stream.stats().controls
    assert controls["actual"]["white_balance_temperature"] == 4100
    assert controls["generation"] == 1
    assert controls["reapply_count"] == controls["mismatch_count"] == 0
    assert camera.events.count(v4l._VIDIOC_G_CTRL) == 2 * len(camera.values)
    assert stream._next_control_check - camera.now == pytest.approx(3)
    assert len(stream.history()) == 2


def test_failed_repair_reconnects_without_serving_stale_frames(camera):
    stream = camera.open()

    def drift():
        camera.now = stream._next_control_check
        camera.values["gain"] = 0
        camera.errors["gain"] = [errno.EACCES] * 3

    camera.on_ready = drift
    stream.start()
    assert camera.published.wait(1)
    stats = stream.stats()
    assert stats.reconnects == 1
    assert stats.controls["generation"] == 2
    assert stats.controls["mismatch_count"] == stats.controls["reapply_count"] == 1
    assert stats.controls["actual"]["gain"] == 64
    assert stats.controls["state"] == "verified"
    assert len(stream.history()) == 1
    assert camera.events.count(v4l._VIDIOC_STREAMON) == 2


def test_fault_invalidates_before_reopening_and_verifies_again(camera, monkeypatch):
    stream = camera.open()
    stream._streamon_with_retries(stream._fd)
    stream._streaming = True
    stream._apply_controls(stream._fd)
    initial = stream.stats().controls
    sample = v4l.V4L2Frame(1, 1, np.zeros((1, 2, 3), dtype=np.uint8))
    stream._latest = sample
    stream._ring.append(sample)
    camera.values["gain"] = 55
    original = stream._close_device

    def close_device():
        assert stream.latest() is None
        assert not stream.history()
        assert stream.stats().controls["state"] == "fault"
        original()

    with monkeypatch.context() as m:
        m.setattr(stream, "_close_device", close_device)
        assert stream._handle_stream_fault("test", 1)
    stats = stream.stats()
    assert stats.reconnects == 1
    assert stats.controls["generation"] == initial["generation"] + 1
    assert stats.controls["reapply_count"] == 1
    assert stats.controls["actual"]["gain"] == 64
    assert camera.events.count(v4l._VIDIOC_STREAMON) == 2


def test_health_serves_cached_controls(camera):
    stream = camera.open()
    stream.start()
    assert camera.published.wait(1)
    group = camera_bridge.V4L2CameraSet(CONFIG)
    group._readers = {"agent": stream}
    preview = CameraPreviewServer(CONFIG, group)
    http = CameraPreviewHttpServer(preview, health_provider=preview.health)
    request = Mock()
    request.makefile.return_value = io.BytesIO(b"GET /health HTTP/1.0\r\n\r\n")
    output = bytearray()
    request.sendall.side_effect = output.extend
    before = camera.events.copy()
    http._build_handler(threading.Event())(request, ("127.0.0.1", 1), Mock())
    payload = json.loads(output.split(b"\r\n\r\n", 1)[1])
    controls = payload["streams"]["agent"]["capture"]["controls"]
    assert controls == stream.stats().to_dict()["controls"]
    assert controls["state"] == "verified"
    stream.stats().controls["requested"]["gain"] = 0
    assert stream.stats().controls["requested"]["gain"] == 64
    assert camera.events == before


@pytest.mark.parametrize("online", [True, False])
def test_manifest_snapshots_controls_once_for_recorded_roles(tmp_path, monkeypatch, online):
    cfg = replace(
        load_collection_config(ROOT / "configs/collection/default.toml"),
        dataset_root=tmp_path / "datasets",
        record_camera_roles=("agent",),
    )
    live = {"state": "verified", "actual": {"gain": 64}, "generation": 2}
    entry = {"capture": {"controls": live}}
    health = Mock(return_value=(200, {"streams": {"agent": entry, "agent_2": entry}}))
    if not online:
        health.side_effect = ConnectionRefusedError
    monkeypatch.setattr(camera_service, "_preview_health", health)
    with RawEpisodeRecorder(config=cfg, experiment="test", task="pick") as sink:
        path = sink.recording_dir / "manifest.json"
        before = json.loads(path.read_text())
        sink.add_sample(ValidatedSample((), (), {}))
        sink.commit()
        after = json.loads(path.read_text())
        assert after == json.loads((sink.recording_dir / "episode.json").read_text())
        assert after["status"] == "finalized"
    assert after["capture_contract"] == RAW_CAPTURE_CONTRACT == "openarm_raw_recording_v1"
    expected = {"config": AGENT.control_settings}
    if online:
        expected.update(live)
    assert before["camera_controls"] == after["camera_controls"] == {"agent": expected}
    health.assert_called_once()
