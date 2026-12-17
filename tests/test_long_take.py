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


@pytest.mark.parametrize("reason", ["q", "d", "EOF", "SIGINT", "fault"])
def test_interrupted(cfg, reason, monkeypatch):
    import io

    from openarm_runtime.collection.segmenter import manifest

    def command():
        if reason == "SIGINT":
            raise KeyboardInterrupt
        if reason == "fault":
            raise RuntimeError("injected runtime fault")
        if reason == "EOF":
            monkeypatch.setattr(managed.sys, "stdin", io.StringIO())
            monkeypatch.setattr(managed.select, "select", lambda *a: ([True], [], []))
            return managed._poll_stdin_line()
        return reason

    calls = iter([None, None, True])
    sink = recorder(cfg)
    try:
        with sink:
            capture(cfg, sink, samples(cfg, 3), lambda: command() if next(calls) else None)
    except (KeyboardInterrupt, RuntimeError):
        assert reason in ("SIGINT", "fault")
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

    cfg = replace(cfg, reset_policy=replace(cfg.reset_policy, after_save=True))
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


def test_web_slicer(cfg):
    import asyncio

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from embodied_ops.workspace.auth import NoAuth

    from openarm_runtime.slicer_dashboard import API, mount

    async def exercise():
        app = web.Application()
        mount(app, NoAuth(), cfg)
        async with TestClient(TestServer(app)) as client:

            async def request(method, path, expected=200, **kw):
                async with client.request(method, API + path, **kw) as response:
                    assert response.status == expected, await response.text()
                    return await response.json()

            async def job(path, body):
                key = (await request("POST", path, json=body))["job"]
                async with asyncio.timeout(120):
                    while True:
                        state = await request("GET", "/jobs/" + key)
                        if state["state"] != "running":
                            assert state["state"] == "done", state
                            return state["result"]
                        await asyncio.sleep(0.05)

            assert (await client.get("/slicer")).status == 200
            with recorder(cfg) as sink, CaptureWriter(sink) as writer:
                assembler = SampleAssembler(cfg)
                for sample, now in samples(cfg, 16):
                    writer.submit(sample, assembler.validate(sample, now_ns=now), now)
                writer.progress()
                url = "/takes/" + sink.bag_id
                active = (await request("GET", "/active"))["active"]
                assert active["bag_id"] == sink.bag_id
                assert (await request("POST", "/active/mark", json=active))["kind"] == "mark"
            assert (await request("GET", "/active"))["active"] is None
            assert (await request("GET", "/takes"))["takes"][0]["status"] == "incomplete"
            assert (await job(url + "/recover", {}))["status"] == "recovered"
            assert (await request("POST", url + "/detect"))["segments"]
            assert (await request("GET", url + "/signals"))["markers"] == [16]
            async with client.get(API + url + "/frame/agent/10") as response:
                assert (await response.read()).startswith(b"\xff\xd8")
            assert (await client.get(API + url + "/frame/agent/16")).status == 404
            doc = {"revision": 0, "segments": [keep(2, 10)]}
            assert (await request("PUT", url + "/segments", json=doc))["revision"] == 1
            await request("PUT", url + "/segments", 409, json=doc)
            assert (await job(url + "/export", {"revision": 1}))["exported"] == 1

    asyncio.run(exercise())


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
