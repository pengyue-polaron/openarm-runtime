"""All devices are synthetic, including VL1S and the managed runtime."""

import json
import os
import struct
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from embodied_ops import CollectionTaskLibrary

from openarm_runtime.cameras import CameraFrameMetadata
from openarm_runtime.collection import managed
from openarm_runtime.collection.capture import CaptureWriter
from openarm_runtime.collection.configuration import load_collection_config
from openarm_runtime.collection.raw_export import export_selected_segments
from openarm_runtime.collection.raw_index import append_event, read_frame
from openarm_runtime.collection.raw_recording import (
    RawEpisodeRecorder,
    iter_raw_samples,
    recover_recording,
)
from openarm_runtime.collection.schema import CameraSample, CollectionSample, SampleAssembler
from openarm_runtime.collection.segmenter import (
    export_segment_filmstrips,
    import_ai,
    propose_segments,
    save_segments,
    segment,
    signals,
)
from openarm_runtime.contracts import FEATURE_NAMES, NamedJointVector, SampleMetadata
from openarm_runtime.panel import L1OperatorPanelAdapter

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/collection/g3vla_long_7cam.toml"


@pytest.fixture
def cfg(tmp_path):
    return replace(
        load_collection_config(PROFILE),
        dataset_root=tmp_path / "datasets",
        checkpoint_interval_s=0.001,
    )


def samples(cfg, count=32):
    img = np.zeros((480, 640, 3), np.uint8)
    start = time.monotonic_ns() - count * 33_333_333
    for i in range(count):
        now = start + i * 33_333_333
        q = dict.fromkeys(FEATURE_NAMES, 0.0)
        q[FEATURE_NAMES[0]] = i * 1.0
        q[FEATURE_NAMES[7]] = 10.0 if count // 3 <= i < count * 2 // 3 else 0.0
        vector = NamedJointVector(q, SampleMetadata(i, now))
        cams = {
            r.role: CameraSample(CameraFrameMetadata(r.role, r.device_id, "test", i, now), img)
            for r in cfg.recording_camera_streams
        }
        yield CollectionSample(vector, vector, cams), now


def recorder(cfg):
    return RawEpisodeRecorder(config=cfg, experiment="offline", task="insert tube")


def record(cfg, count=32):
    assembler = SampleAssembler(cfg)
    with recorder(cfg) as sink:
        with CaptureWriter(sink) as writer:
            for sample, now in samples(cfg, count):
                writer.submit(sample, assembler.validate(sample, now_ns=now), now)
        return sink.commit()


def keep(a, b):
    return {**segment(a, b, "insert tube"), "label": "success", "reviewed": True, "keep": True}


def test_batch(cfg, monkeypatch):
    take = record(cfg, 42)
    from lerobot.datasets.image_writer import AsyncImageWriter

    waits = []
    wait = AsyncImageWriter.wait_until_done

    def drain(self):
        waits.append(self.queue.qsize())
        wait(self)

    monkeypatch.setattr(AsyncImageWriter, "wait_until_done", drain)
    items = [keep(0, 20), keep(21, 36)]

    def export():
        return export_selected_segments(take, items, config=cfg)

    result = export()
    assert len(waits) >= 4
    assert max(waits) <= 16 * 7
    assert result["exported"] == 2
    assert result["datasets"][0]["verified"] == dict.fromkeys(cfg.record_camera_roles, 35)
    assert export()["skipped"] == 2
    items.append(keep(36, 42))
    # A failed decoder check must leave the previously published bytes intact.
    from openarm_runtime.collection import raw_export

    root = cfg.dataset_root / "offline"

    def snapshot():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    with monkeypatch.context() as patch:
        patch.setattr(
            raw_export, "_verify_videos", MagicMock(side_effect=ValueError("decode error"))
        )
        with pytest.raises(ValueError, match="decode error"):
            export()
    assert snapshot() == before
    assert export()["datasets"][0]["verified"] == dict.fromkeys(cfg.record_camera_roles, 41)
    assert (
        len((cfg.dataset_root / "offline/meta/exported_segments.jsonl").read_text().splitlines())
        == 3
    )
    with pytest.raises(ValueError, match="overlap"):
        export_selected_segments(take, [keep(0, 5), keep(4, 6)], config=cfg)


def capture(cfg, sink, stream, command=None):
    report = managed._record_interactive_episode(
        samples=stream,
        read_command=command,
        assembler=SampleAssembler(cfg),
        sink=sink,
        task="insert tube",
        target_fps=30,
        minimum_fps=1e6,
        leading_stillness=cfg.leading_stillness,
    )
    return managed._complete_interactive_episode(
        sink, captured_frames=report.sampled_frames, decision=report.decision
    )


def test_catalog(cfg):
    tasks = CollectionTaskLibrary(ROOT).list_task_sets()
    prompts = {row["prompts"][0]["id"] for row in tasks if row["id"].startswith("g3vla_")}
    assert prompts == {"hang_teal_mug", "insert_tube", "pour_beads"}
    workflows = L1OperatorPanelAdapter(ROOT, PROFILE).catalog()["workflows"]
    collect = next(w for w in workflows if w["id"] == "collect")
    assert collect["fields"][0]["default"] == str(PROFILE.relative_to(ROOT))
    assert cfg.recording_mode == "long_take"
    assert len(cfg.record_camera_roles) == 7
    assert not cfg.reset_policy.after_save
    assert not cfg.leading_stillness.enabled
    assert load_collection_config(PROFILE.with_name("default.toml")).recording_mode == "episode"


@pytest.mark.parametrize("reason", ["d", "fault"])
def test_interrupted(cfg, reason, monkeypatch):

    from openarm_runtime.collection.segmenter import manifest

    def command():
        if reason == "fault":
            raise RuntimeError("injected runtime fault")
        return reason

    calls = iter([None, None, True])
    sink = recorder(cfg)
    try:
        with sink:
            capture(cfg, sink, samples(cfg, 3), lambda: command() if next(calls) else None)
    except RuntimeError:
        assert reason == "fault"
    m = manifest(sink.recording_dir)
    assert (m["status"], m["disposition"], m["sampled_frames"]) == ("incomplete", "review", 2)
    assert not m["automatic_export"]
    assert sink.durable_frames == 2


def test_jitter_and_low_fps(cfg):
    from openarm_runtime.collection.segmenter import manifest

    data = list(samples(cfg, 5))
    sample, now = data[1]
    data[1] = sample, now + 500_000_000
    with recorder(cfg) as sink:
        result = capture(cfg, sink, data, iter([None] * 4 + ["save"]).__next__)
    m = manifest(result.dataset_root)
    h = m["episode_health"]
    assert m["status"] == "finalized"
    assert m["disposition"] == "save"
    assert not m["automatic_export"]
    assert h["low_fps"]
    assert h["rejected_frames"] == 1
    assert sink.durable_frames == 3
    assert h["camera_sequence_gaps"] == dict.fromkeys(cfg.record_camera_roles, 1)
    assert signals(sink.recording_dir)["gaps"] == [1]
    with pytest.raises(ValueError, match="discontinuity"):
        export_selected_segments(result.dataset_root, [keep(0, 3)], config=cfg)


def test_reset_failure_after_commit(cfg, monkeypatch):
    from openarm_runtime.collection.live import LiveCollectionSource

    cfg = replace(
        cfg,
        recording_mode="episode",
        minimum_capture_fps=0.01,
        reset_policy=replace(cfg.reset_policy, after_save=True),
    )
    monkeypatch.setattr(managed, "CameraServiceController", MagicMock())
    monkeypatch.setattr(managed, "TeleopStateReceiver", MagicMock())
    monkeypatch.setattr(managed, "_preflight_cameras", MagicMock())
    monkeypatch.setattr(managed, "_wait_for_episode_start", lambda *a, **kw: True)
    monkeypatch.setattr(managed, "_poll_stdin_line", iter([None, None, "save"]).__next__)
    monkeypatch.setattr(LiveCollectionSource, "__enter__", lambda self: self)
    monkeypatch.setattr(LiveCollectionSource, "camera_source", None)
    monkeypatch.setattr(LiveCollectionSource, "samples", lambda self, **kw: samples(cfg, 3))

    def reset(_):
        take = next(cfg.dataset_root.parent.rglob("episode.json"))
        assert json.loads(take.read_text())["status"] == "finalized"
        raise RuntimeError("mock reset failed")

    factory = MagicMock()
    factory.return_value.__enter__.return_value.adjust_position.side_effect = reset
    with pytest.raises(RuntimeError, match="mock reset"):
        managed._collect_managed_session_locked(
            cfg, experiment="offline", task="insert tube", runtime_factory=factory
        )


@pytest.mark.parametrize("tail", ["samples.jsonl", "frames.bin"])
def test_recovery(cfg, tail):
    with recorder(cfg) as sink:
        take = sink.recording_dir
        assembler = SampleAssembler(cfg)
        for i, (sample, now) in enumerate(samples(cfg, 4)):
            sink.add_sample(assembler.validate(sample, now_ns=now), monotonic_ns=now)
            if i == 0:
                sink.checkpoint()
                checkpoint = (take / "checkpoint.json").read_bytes()
        with pytest.raises(BlockingIOError):
            recover_recording(take)
    (take / "checkpoint.json").write_bytes(checkpoint)
    (take / "samples.idx").unlink()
    os.truncate(take / tail, (take / tail).stat().st_size - 5)
    m = recover_recording(take)
    assert (m["status"], m["disposition"], m["sampled_frames"]) == ("recovered", "review", 3)
    assert (take / "samples.idx").stat().st_size == 24
    assert len(list(iter_raw_samples(take, 2, 3))) == 1
    cp = json.loads((take / "checkpoint.json").read_text())
    assert cp["durable_frames"] == 3
    assert cp["frames_bytes"] == (take / "frames.bin").stat().st_size
    with pytest.raises(ValueError, match="interrupted"):
        recover_recording(take)


def test_sparse_offsets(cfg):
    take = record(cfg, 2)
    offset = 2**32 + 100
    second = json.loads((take / "samples.jsonl").read_bytes().splitlines()[1])
    jpeg = read_frame(take, "agent", 1)
    key = "observation.images.agent"
    second["images"][key][:2] = [offset, len(jpeg)]
    for name, data in (
        ("frames.bin", jpeg),
        ("samples.jsonl", json.dumps(second).encode() + b"\n"),
    ):
        with (take / name).open("r+b") as f:
            f.seek(offset)
            f.write(data)
    (take / "samples.idx").write_bytes(struct.pack("<QQ", 0, offset))
    assert read_frame(take, "agent", 1) == jpeg
    assert next(iter_raw_samples(take, 1, 2)).state[0] == 1


def test_bounded_writer_failure(cfg, monkeypatch):
    gate = threading.Event()
    with recorder(cfg) as sink:

        def slow(*a, **kw):
            gate.wait(3)
            raise OSError("full disk")

        monkeypatch.setattr(sink, "add_sample", slow)
        writer = CaptureWriter(sink)

        def fill():
            with writer:
                assembler = SampleAssembler(cfg)
                for sample, now in samples(cfg, 6):
                    writer.submit(sample, assembler.validate(sample, now_ns=now), now)
                assert len(writer.pending) == 6
                gate.set()
                writer.submit(sample, None, now)

        with pytest.raises(OSError, match="full disk"):
            fill()
    assert writer.health["peak_queue_depth"] == 6
    assert sink.durable_frames == 0


def test_filmstrips(cfg):
    take = record(cfg)
    append_event(take, {"kind": "discontinuity", "frame": 15})
    rows = (take / "samples.jsonl").read_text().splitlines()
    append_event(take, {"kind": "mark", "t_ns": json.loads(rows[8])["t_ns"]})
    curves = signals(take)
    assert curves["edges"] == [10, 21]
    assert curves["markers"] == [8]
    items = propose_segments(take, curves)
    assert len(items) == 3
    assert items[0]["source"] == "marker"
    save_segments(take, items, 0)
    folder = export_segment_filmstrips(take)
    doc = json.loads((folder / "manifest.json").read_text())
    assert (folder / doc["strips"][0]["file"]).is_file()
    doc["segments"][0].update(end_frame=7, label="success", keep=True)
    item = import_ai(take, doc)["segments"][0]
    assert item["source"] == "vlm"
    assert not item["reviewed"]
    assert item["end_frame"] == 7
    with pytest.raises(RuntimeError):
        import_ai(take, doc)


def test_vl1s_packets(cfg):
    from openarm_runtime.teleoperation.vl1s_receiver import TeleopStatePacket, Vl1sBimanualAssembler

    pair = Vl1sBimanualAssembler(max_side_skew_s=0.05)
    assembler = SampleAssembler(cfg)
    q = (0.0,) * 8
    with recorder(cfg) as sink:
        with CaptureWriter(sink) as writer:
            for i, (sample, now) in enumerate(samples(cfg, 2)):
                pair.accept(TeleopStatePacket("left", i, now - 100, q, q))
                obs, action = pair.accept(TeleopStatePacket("right", i * 2, now, q, q))
                sample = CollectionSample(obs, action, sample.cameras)
                writer.submit(sample, assembler.validate(sample, now_ns=now), now)
        take = sink.commit()
    assert writer.health["vl1s_packet_gaps"] == {"left": 0, "right": 1}
    packets = json.loads((take / "samples.jsonl").read_text().splitlines()[1])["timing"]["vl1s"]
    assert packets["right"] == {"monotonic_ns": now, "missing": 1, "sequence": 2}
    assert packets["left"]["monotonic_ns"] == now - 100


def _crash_writer(tmp_path):
    cfg = replace(load_collection_config(PROFILE), dataset_root=tmp_path / "datasets")
    with recorder(cfg) as sink:
        sample, now = next(samples(cfg, 1))
        sink.add_sample(SampleAssembler(cfg).validate(sample, now_ns=now), monotonic_ns=now)
        sink.checkpoint()
        os._exit(19)


def test_ungraceful_exit(tmp_path):
    import multiprocessing

    p = multiprocessing.get_context("spawn").Process(target=_crash_writer, args=(tmp_path,))
    p.start()
    p.join(30)
    assert p.exitcode == 19
    take = next(tmp_path.rglob("episode.json")).parent
    assert json.loads((take / "episode.json").read_text())["status"] == "recording"
    assert recover_recording(take)["sampled_frames"] == 1


def test_panel_phases(cfg, monkeypatch, capsys):
    monkeypatch.setenv("OPERATOR_PANEL_PROTOCOL", "1")
    waiting = iter([None, None, ""])
    assert managed._wait_for_episode_start(lambda: None, lambda: None, waiting.__next__)
    with recorder(cfg) as sink:
        capture(cfg, sink, samples(cfg, 3), iter([None, None, "save"]).__next__)
    assert managed._wait_for_episode_start(lambda: None, lambda: None, lambda: "q") is False
    events = [
        json.loads(line.removeprefix("@@OPERATOR_PANEL "))["event"]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("@@OPERATOR_PANEL ")
    ]
    actions = [e["input"] for e in events if "input" in e]
    assert [a["phase"] for a in actions] == ["ready", "preparing", "recording", "saving", "ready"]
    assert actions[2]["actions"] == ["save"]
    assert any("durable" in e["progress"]["detail"] for e in events if "progress" in e)


def test_concurrent_legacy_scrub(cfg):
    from concurrent.futures import ThreadPoolExecutor

    take = record(cfg, 8)
    (take / "samples.idx").unlink()
    barrier = threading.Barrier(4)

    def frame(role):
        barrier.wait(timeout=3)
        return read_frame(take, role, 5)

    with ThreadPoolExecutor(max_workers=4) as pool:
        blobs = list(pool.map(frame, ("agent", "agent_2", "wrist_left", "wrist_right")))
    assert all(blob.startswith(b"\xff\xd8") for blob in blobs)
    assert (take / "samples.idx").stat().st_size == 64


@pytest.mark.parametrize("stop", ["save", "q", "EOF", "SIGINT", "SIGTERM"])
def test_one_click_long_take(cfg, monkeypatch, stop):
    import io
    import signal

    from openarm_runtime.collection.live import LiveCollectionSource
    from openarm_runtime.collection.segmenter import manifest
    from openarm_runtime.teleoperation.openarm_oss import ManagedOpenArmRuntime

    args = ManagedOpenArmRuntime(cfg)._build_command()
    assert "--park-on-exit" in args
    assert "--home-first" in args
    assert args[args.index("--side") + 1] == "both"
    monkeypatch.setattr(managed, "CameraServiceController", MagicMock())
    monkeypatch.setattr(managed, "TeleopStateReceiver", MagicMock())
    monkeypatch.setattr(managed, "_preflight_cameras", MagicMock())
    monkeypatch.setattr(managed, "_wait_for_episode_start", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(LiveCollectionSource, "__enter__", lambda self: self)
    monkeypatch.setattr(LiveCollectionSource, "camera_source", None)
    source = list(samples(cfg, 24))
    original = managed._poll_stdin_line
    factory = MagicMock()
    runtime = factory.return_value.__enter__.return_value

    def stream(self, **kw):
        runtime.wait_until_ready.assert_called_once()
        for i, row in enumerate(source):
            if i == 23 and stop.startswith("SIG"):
                signal.raise_signal(getattr(signal, stop))
            yield row

    monkeypatch.setattr(LiveCollectionSource, "samples", stream)
    commands = iter([None] * 10 + ["r"] + [None] * 12 + [stop])

    def command():
        key = next(commands)
        if key == "EOF":
            monkeypatch.setattr(managed.sys, "stdin", io.StringIO())
            monkeypatch.setattr(managed.select, "select", lambda *args: ([True], [], []))
            return original()
        return key

    monkeypatch.setattr(managed, "_poll_stdin_line", command)

    def reset(receiver):
        directory = next(cfg.dataset_root.parent.rglob("episode.json")).parent
        assert json.loads((directory / "checkpoint.json").read_text())["durable_frames"] == 10
        assert json.loads((directory / "events.jsonl").read_text())["kind"] == "reset_start"

    runtime.adjust_position.side_effect = reset

    def park(*args):
        directory = next(cfg.dataset_root.parent.rglob("episode.json")).parent
        assert manifest(directory)["status"] == "finalized"

    factory.return_value.__exit__.side_effect = park
    before = signal.getsignal(signal.SIGTERM)
    (result,) = managed.collect_managed_session(
        cfg, experiment="offline", task="insert tube", runtime_factory=factory
    )
    assert signal.getsignal(signal.SIGTERM) == before
    factory.return_value.__exit__.assert_called_once()
    runtime.adjust_position.assert_called_once()
    take = result.dataset_root
    m = manifest(take)
    assert m["disposition"] == "save"
    assert not m["automatic_export"]
    assert m["sampled_frames"] == 22
    assert m["episode_health"]["reset_count"] == 1
    assert sum(m["episode_health"]["camera_sequence_gaps"].values()) == 0
    assert (take / "samples.idx").stat().st_size == 22 * 8
    assert json.loads((take / "checkpoint.json").read_text())["durable_frames"] == 22
    assert [
        json.loads(line)["kind"] for line in (take / "events.jsonl").read_text().splitlines()
    ] == ["reset_start", "reset_end"]
    assert signals(take)["gaps"] == [10]
    assert all(not (s["start_frame"] < 10 < s["end_frame"]) for s in propose_segments(take))


def test_teleop_reset_route(cfg, monkeypatch, tmp_path):
    import asyncio

    from aiohttp.test_utils import TestClient, TestServer

    from openarm_runtime import web_workspace as web

    async def run():
        adapter = L1OperatorPanelAdapter(ROOT, PROFILE)
        app, panel, hub = web.create_openarm_workspace_app(
            adapter, vl1s_web_socket=tmp_path / "fake.sock"
        )
        status = {
            "active": True,
            "run_id": "abc",
            "workflow": "teleop",
            "name": "teleop:both",
            "state": "running",
            "input_phase": "",
        }
        reset = MagicMock()
        monkeypatch.setattr(web, "request_ready_position", reset)
        async with TestClient(TestServer(app)) as c:
            assert (await c.get("/slicer")).status == 404
            assert (await c.get("/api/slicer/takes")).status == 404
            home = await (await c.get("/")).text()
            assert "/slicer" not in home
            assert "/calibration" in home
            assert "/api/teleop/reset" in home
            url = "/api/teleop/reset"
            body = {"run_id": "abc", "input_revision": 4}
            here = str(c.make_url("/")).rstrip("/")

            def post(origin=here):
                return c.post(url, json=body, headers={"Origin": origin})

            assert (await post("https://other.invalid")).status == 403
            assert (await post()).status == 409
            monkeypatch.setattr(panel.workflow, "snapshot", lambda: status.copy())
            assert (await post()).status == 409
            reset.assert_not_called()
            monkeypatch.setattr(hub, "require_fresh", MagicMock())
            assert (await post()).status == 200
            reset.assert_called_once()
            hub.require_fresh.assert_called_once_with(("left", "right"), cfg.max_sample_age_s)
            status.update(workflow="collect", state="waiting_for_input", input_phase="recording")
            send = MagicMock()
            monkeypatch.setattr(panel, "input", send)
            assert (await post()).status == 200
            send.assert_called_once_with({**body, "action": "reset"})
            status["state"] = "stopping"
            assert (await post()).status == 409
            status.update(state="running", workflow="skill-server", name="skill-server:real")
            assert (await post()).status == 409
            reset.assert_called_once()

    asyncio.run(run())


def test_ring_sync_preserves_healthy_streams(cfg):
    from openarm_runtime.camera_bridge import CameraCapture, V4L2CameraSet

    group = V4L2CameraSet(cfg.system)
    now = time.monotonic_ns()
    group._executor = MagicMock()
    for i, stream in enumerate(group._streams):
        group._epochs[stream.role] = "fake"
        reader = MagicMock()
        reader.history.return_value = (
            [CameraCapture(11, now - 40_000_000, b"next")]
            if i == 0
            else [
                CameraCapture(10, now - 65_000_000, b"first"),
                CameraCapture(11, now - 32_000_000, b"second"),
            ]
        )
        group._readers[stream.role] = reader
    after = dict.fromkeys(group._readers, 9)
    result = group.sync_snapshot(after=after)
    assert [s.metadata.source_sequence for s in result.values()] == [11] + [10] * 6
    # Phase drift wider than a period. Advance only the laggard.
    group._readers["wrist_left"].history.return_value = [
        CameraCapture(10, now - 110_000_000, b"old"),
        CameraCapture(11, now - 77_000_000, b"next"),
    ]
    result = group.sync_snapshot(after=after)
    assert [s.metadata.source_sequence for s in result.values()] == [11] + [10] * 6


def test_external_drift_does_not_force_early_slips(cfg, monkeypatch):
    from openarm_runtime.camera_bridge import CameraCapture, V4L2CameraSet

    group = V4L2CameraSet(cfg.system)
    group._executor = MagicMock()
    now = time.monotonic_ns()
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    # Thor's measured relative phases, with two independent external clocks.
    streams = {}
    for stream, phase, period in zip(
        group._streams,
        (-1.7, 16.1, 0, 6.75, 8.03, 14.36, 20.89),
        (33337000, 33337000, 33344000, 33344000, 33353500, 33353500, 33353500),
        strict=True,
    ):
        role = stream.role
        streams[role] = (round(phase * 1e6), period)
        group._epochs[role] = "test"
        reader = MagicMock()
        reader.stats.return_value.effective_fps = 1e9 / period
        group._readers[role] = reader
    after = dict.fromkeys(streams, -1)
    base = now - 55_000_000
    for index in range(3600):
        now = base + 55_000_000 + index * 33353500
        for role, (phase, period) in streams.items():
            reader = group._readers[role]
            reader.history.return_value = tuple(
                CameraCapture(i + 10, base + phase + i * period, b"test")
                for i in range(index - 4, index + 3)
                if base + phase + i * period < now
            )
        selected = group.sync_snapshot(after=after)
        assert selected
        stamps = [s.metadata.monotonic_ns for s in selected.values()]
        assert max(stamps) - min(stamps) <= 35_333_333
        for role, sample in selected.items():
            if index and role.startswith("agent"):
                assert sample.metadata.source_sequence == after[role] + 1
            after[role] = sample.metadata.source_sequence
