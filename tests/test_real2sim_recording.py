"""Exercise the HTTP and recording path using private loopback OAP1 and VL1S sockets."""

import json
import os
import socket
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from openarm_runtime.collection.autonomous import CommandSource
from openarm_runtime.control.backends import RealOap1Backend

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from openarm_runtime.cameras import CameraFrameMetadata
from openarm_runtime.collection.configuration import load_collection_config
from openarm_runtime.collection.raw_recording import iter_raw_samples
from openarm_runtime.collection.schema import CameraSample
from openarm_runtime.control import real2sim_runner as runner
from openarm_runtime.control.sim_twin import decode_wire_packet, encode_vl1s_packet
from openarm_runtime.control.skill_client import SkillClient
from openarm_runtime.control.skill_server import build_skill_service, create_skill_http_server


@contextmanager
def loopback(tmp_path):
    policy, feedback = tmp_path / "policy", tmp_path / "feedback"
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.bind(str(policy))
        sock.settimeout(0.003)
        if os.getenv("OPENARM_OFFLINE_TESTS") == "1":
            # Private datagram echo only. No listening HTTP server or station endpoints.
            service = build_skill_service("dryrun")
            service.backend = RealOap1Backend(
                service.kinematics, policy_socket=policy, vl1s_socket=feedback
            )
            server = None
        else:
            service = build_skill_service("real", policy_socket=policy, vl1s_socket=feedback)
            server = create_skill_http_server(service, host="127.0.0.1", port=0)
        stop = threading.Event()
        kin = service.kinematics
        joints = {
            side: [
                *kin.ready_rad[side],
                kin.gripper_open_frac_to_j8_rad(side, kin.ready_gripper_open_frac),
            ]
            for side in ("left", "right")
        }

        def echo():
            seq, deadline = 0, time.monotonic()
            while not stop.is_set():
                if time.monotonic() >= deadline:
                    seq += 1
                    for side, q in joints.items():
                        sock.sendto(encode_vl1s_packet(side, seq, q, q), str(feedback))
                    deadline = time.monotonic() + 0.01
                try:
                    packet = sock.recv(512)
                except TimeoutError:
                    continue
                side, _, _, q, _ = decode_wire_packet(packet, b"OAP1")
                joints[side] = q

        thread = threading.Thread(target=echo)
        thread.start()
        try:
            client = SkillClient(url=server.start()) if server else SkillClient(service)
            for _ in range(100):
                if service.backend.get_state().live:
                    break
                time.sleep(0.01)
            assert service.backend.command_sample(time.monotonic_ns())["reason"] == "NO_OAP1_SAMPLE"
            yield client
        finally:
            if server:
                server.close()
            stop.set()
            thread.join()
            service.close()


def test_sdk_error_restores_bridge(tmp_path):
    config = replace(
        load_collection_config(Path("configs/collection/real2sim_5cam.toml")),
        dataset_root=tmp_path / "datasets",
    )
    with (
        patch("openarm_runtime.camera_service.CameraServiceController") as camera,
        patch.object(runner, "capture_rs_scene", side_effect=TimeoutError("SDK frame")),
        pytest.raises(TimeoutError, match="SDK frame"),
    ):
        runner.capture_with_handoff(config, Path(__file__))
    camera.return_value.stop.assert_called_once()
    camera.return_value.start.assert_called_once()


def test_rejected_before_ready(tmp_path):
    with (
        loopback(tmp_path) as client,
        patch(
            "openarm_runtime.control.skill_server._isolated_transfer",
            side_effect=ValueError("No bilateral grip"),
        ),
    ):
        with pytest.raises(RuntimeError, match="No bilateral grip"):
            runner.execute_transfer(client, {"scene": {}, "index": 0, "hole": 1})
        with pytest.raises(RuntimeError, match="NO_OAP1_SAMPLE"):
            client.call("command_sample", target_ns=time.monotonic_ns())


def test_plan_stop_expiry_and_replay():
    service = build_skill_service("dryrun")
    traj, _ = runner.plan(runner.Pose(0.30, -0.133), runner.Pose(0.291, -0.061, 0.254))
    client = SkillClient(service)

    def prepare():
        return client.call("prepare_real2sim", scene={}, index=0, hole=1)["plan_id"]

    try:
        with (
            patch("openarm_runtime.control.skill_server._verify_transfer", return_value=traj),
            patch.object(
                service.backend, "execute_trajectory", wraps=service.backend.execute_trajectory
            ) as execute,
        ):
            key = prepare()
            service.stop()
            with pytest.raises(RuntimeError, match="stopped transfer"):
                client.call("run_prepared", plan_id=key, stage="ready")
            key = prepare()
            service._prepared.expires = 0
            with pytest.raises(RuntimeError, match="Expired"):
                client.call("run_prepared", plan_id=key, stage="ready")
            execute.assert_not_called()
            key = prepare()
            client.call("run_prepared", plan_id=key, stage="ready")
            client.call("run_prepared", plan_id=key, stage="transfer")
            assert execute.call_args.args[0] is traj
            with pytest.raises(RuntimeError, match="consumed"):
                client.call("run_prepared", plan_id=key, stage="transfer")
            assert execute.call_count == 2
    finally:
        service.close()


def test_recorded_transfer(tmp_path, monkeypatch):
    config = replace(
        load_collection_config(Path("configs/collection/real2sim_5cam.toml")),
        dataset_root=tmp_path / "datasets",
        path=tmp_path / "offline.toml",
    )
    camera = MagicMock()
    camera.__enter__.return_value = camera

    def frames(*, timeout_s):
        now = time.monotonic_ns()
        return {
            s.role: CameraSample(
                CameraFrameMetadata(s.role, s.device_id, "offline", now, now),
                np.zeros((s.height, s.width, 3), np.uint8),
            )
            for s in config.recording_camera_streams
        }

    camera.capture.side_effect = frames
    monkeypatch.setattr("openarm_runtime.collection.live.RawCameraBridgeClient", lambda _: camera)
    traj, _ = runner.plan(runner.Pose(0.30, -0.133), runner.Pose(0.291, -0.061, 0.254))
    short = replace(traj, samples=traj.samples[:90])

    def verify(params):
        time.sleep(0.25)  # Multiple frame periods during which only keepalive sends.
        return short

    with (
        loopback(tmp_path) as client,
        patch(
            "openarm_runtime.control.skill_server._isolated_transfer", side_effect=verify
        ) as verification,
    ):
        result, take = runner.execute_transfer(
            client,
            {"scene": {}, "index": 0, "hole": 1},
            config=config,
            experiment="offline",
            task="pick-and-insert",
            defer_export=True,
        )
    verification.assert_called_once()
    assert result["phases"][0]["executed_samples"] == 90
    samples = list(iter_raw_samples(take))
    assert len(samples) >= 12
    assert all(len(s.images) == 5 for s in samples)
    assert not np.allclose(samples[0].action, samples[-1].action)
    from openarm_runtime.collection.export_queue import enqueue_saved_recording, pending_exports

    assert not pending_exports(config)
    enqueue_saved_recording(config, take)
    assert pending_exports(config) == [take]
    health = json.loads((take / "episode.json").read_text())["episode_health"]
    assert health["max_camera_age_ns"] <= 250_000_000
    assert health["max_state_action_skew_ns"] <= 50_000_000
    assert health["max_robot_camera_skew_ns"] <= 50_000_000


@pytest.mark.skipif(
    os.getenv("OPENARM_OFFLINE_TESTS") == "1" or not os.getenv("OPENARM_LOOPBACK_SCAN"),
    reason="Requires RGB bridge and saved depth scan",
)
def test_two_takes_private_loopback(tmp_path, capsys):
    """Real cameras, private simulated joints. No policy daemon or real motion."""
    config = replace(
        load_collection_config(Path("configs/collection/real2sim_5cam.toml")),
        dataset_root=tmp_path / "datasets",
    )
    scene = runner.reconstruct(
        runner.fuse(runner.capture_rs_scene(os.environ["OPENARM_LOOPBACK_SCAN"]))
    )
    index = next(i for i, t in enumerate(scene.tubes) if t.hole == 1)
    tube = scene.tubes[index]
    tubes = list(scene.tubes)
    tubes[index] = replace(tube, hole=None, pose=replace(runner.DESK_DROP, yaw=tube.pose.yaw))
    insert = replace(scene, tubes=tuple(tubes), heights=(0.006, *scene.heights[1:]))
    with loopback(tmp_path) as client:
        for task, layout in [("pick-and-place", scene), ("pick-and-insert", insert)]:
            result, take = runner.execute_transfer(
                client,
                {"scene": asdict(layout), "index": index, "hole": 1, "flow": True},
                config=config,
                experiment="loopback",
                task=task,
                defer_export=True,
            )
            assert result["phases"][0]["executed_samples"] > 1000
            frames = sum(1 for _ in iter_raw_samples(take))
            manifest = json.loads((take / "episode.json").read_text())
            print(task, frames, manifest["episode_health"])
            assert frames >= 270
    log = capsys.readouterr().out
    print(log)
    assert log.count("Entered READY") == log.count("Reusing READY") == 1


def test_fresh_window_beats_old_tight_match():
    from openarm_runtime.camera_bridge import CameraCapture, V4L2CameraSet

    config = load_collection_config(Path("configs/collection/real2sim_5cam.toml"))
    cameras = V4L2CameraSet(config.system)
    now = time.monotonic_ns()
    for i, stream in enumerate(cameras._streams):
        reader = MagicMock()
        reader.history.return_value = (
            CameraCapture(1, now - 230_000_000 + i, b"old"),
            CameraCapture(2, now - 60_000_000 + i * 3_000_000, b"fresh"),
        )
        cameras._readers[stream.role] = reader
    after = dict.fromkeys(cameras._readers, -1)
    selection = cameras._match_from_rings(after=after, max_skew_ns=50_000_000)
    assert all(f.source_sequence == 2 for f in selection.values())
    # No viable new tuple if a camera has stalled.
    reader.history.return_value = (CameraCapture(1, now - 500_000_000, b"stale"),)
    assert cameras._match_from_rings(after=after, max_skew_ns=50_000_000) is None


def test_capture_failure_preserves_valid_frames_without_export(tmp_path):
    from openarm_runtime.collection.autonomous import record_episode
    from openarm_runtime.collection.export_queue import pending_exports
    from openarm_runtime.collection.schema import CollectionSample
    from openarm_runtime.contracts import FEATURE_NAMES, NamedJointVector, SampleMetadata

    config = replace(
        load_collection_config(Path("configs/collection/real2sim_5cam.toml")),
        dataset_root=tmp_path / "datasets",
        path=tmp_path / "offline.toml",
    )

    def samples():
        for age in (0, 307_000_000):
            now = time.monotonic_ns()
            ts = now - age
            vector = NamedJointVector(dict.fromkeys(FEATURE_NAMES, 0.0), SampleMetadata(ts, ts))
            cameras = {
                s.role: CameraSample(
                    CameraFrameMetadata(s.role, s.device_id, "offline", ts, ts),
                    np.zeros((s.height, s.width, 3), np.uint8),
                )
                for s in config.recording_camera_streams
            }
            yield CollectionSample(vector, vector, cameras), now

    with patch("openarm_runtime.collection.autonomous.LiveCollectionSource") as source:
        source.return_value.__enter__.return_value.samples.return_value = samples()
        with (
            pytest.raises(RuntimeError, match="stale"),
            record_episode(MagicMock(), config, "offline", "test") as take,
        ):
            time.sleep(0.05)
    manifest = json.loads((take / "episode.json").read_text())
    assert manifest["status"] == "incomplete"
    assert manifest["automatic_export"] is False
    assert len(list(iter_raw_samples(take))) == 1
    assert not pending_exports(config)


def test_command_source_advances_both_streams():

    backend = RealOap1Backend.__new__(RealOap1Backend)
    backend._lock = threading.Lock()
    q = (0.0,) * 16
    backend._commands = deque([(100, 95, q, q), (107, 95, q, q), (114, 110, q, q)])
    client = MagicMock()
    client.call.side_effect = lambda name, **kw: backend.command_sample(**kw)
    source = CommandSource(client)
    first = source.receive_closest(target_monotonic_ns=100, timeout_s=0.05)
    second = source.receive_closest(target_monotonic_ns=104, timeout_s=0.05)
    assert client.call.call_count == 2
    assert [v.metadata.monotonic_ns for v in first] == [95, 100]
    assert [v.metadata.monotonic_ns for v in second] == [110, 114]


def test_sent_oap1_not_echoed_vl1s():
    backend = RealOap1Backend.__new__(RealOap1Backend)
    backend._lock = threading.Lock()
    backend._commands = deque(maxlen=2)
    backend._client = Mock()
    backend._ql, backend._qr = np.zeros(7), np.ones(7)
    backend._measured_j8 = {"left": 0.12, "right": 0.42}
    backend._fresh_timeout_s = 0.5
    backend._max_side_skew_s = 0.05
    backend._last_rx = dict.fromkeys(("left", "right"), time.monotonic())
    backend._send_locked([0.1] * 8, [0.2] * 8, [0.0] * 8, [0.0] * 8)
    client = Mock()
    client.call.return_value = backend.command_sample(time.monotonic_ns())
    source = CommandSource(client)
    state, act = source.receive_closest(target_monotonic_ns=time.monotonic_ns(), timeout_s=0.1)
    np.testing.assert_allclose(
        list(state.values.values()), np.degrees([0] * 7 + [0.12] + [1] * 7 + [0.42])
    )
    np.testing.assert_allclose(list(act.values.values()), np.degrees([0.1] * 8 + [0.2] * 8))
    with pytest.raises(TimeoutError):
        source.receive_closest(target_monotonic_ns=0, timeout_s=0.1)
    backend._client.send_bimanual.side_effect = OSError("send failed")
    with pytest.raises(OSError, match="send failed"):
        backend._send_locked([0.0] * 8, [0.0] * 8, [0.0] * 8, [0.0] * 8)
    assert len(backend._commands) == 1


@pytest.mark.parametrize("http", [True, False])
def test_stop_between_skills(monkeypatch, http):
    import io

    service = build_skill_service("dryrun")

    def dispatch(req, timeout):
        assert req.full_url.endswith("/api/skills/invoke")
        body = json.loads(req.data)
        result = service.build_registry().invoke(
            body["skill"],
            body["arguments"],
            expected_stop_generation=body["expected_stop_generation"],
        )
        return io.BytesIO(json.dumps(result.to_dict()).encode())

    monkeypatch.setattr("openarm_runtime.control.skill_client.urlopen", dispatch)
    try:
        client = SkillClient(None if http else service)
        client.state()
        service.stop()
        with pytest.raises(RuntimeError, match="CANCELLED"):
            client.call("set_gripper", side="right", open_frac=0.05)
    finally:
        service.close()


def test_raw_take_preserves_actions(tmp_path, monkeypatch):
    from openarm_runtime.collection import autonomous

    profile = load_collection_config(Path("configs/collection/default.toml"))
    config = replace(
        profile,
        path=tmp_path / "offline.toml",
        leading_stillness=replace(profile.leading_stillness, enabled=False),
        dataset_root=tmp_path / "datasets",
        record_scale=False,
        record_ft=False,
    )
    camera = Mock()

    def frames(timeout_s):
        ns = time.monotonic_ns()
        return {
            s.role: CameraSample(
                CameraFrameMetadata(s.role, s.device_id, "offline", ns, ns),
                np.zeros((s.height, s.width, 3), np.uint8),
            )
            for s in config.recording_camera_streams
        }

    camera.capture.side_effect = frames
    camera.__enter__ = Mock(return_value=camera)
    camera.__exit__ = Mock(return_value=False)
    monkeypatch.setattr("openarm_runtime.collection.live.RawCameraBridgeClient", lambda _: camera)
    client = Mock()
    client.call.side_effect = lambda name, target_ns, **kw: {
        "state_ns": target_ns,
        "monotonic_ns": target_ns,
        "state_rad": [0.0] * 16,
        "action_rad": [0.1] * 16,
    }

    writer = MagicMock()
    writer.commit.return_value = config.dataset_root / "offline"
    writer.__enter__.return_value = writer
    monkeypatch.setattr(
        "openarm_runtime.collection.raw_export.DirectLeRobotEpisode", lambda **kwargs: writer
    )
    with autonomous.record_episode(client, config, "offline", "pick tube"):
        pass
    writer.commit.assert_called_once()
    frame = writer.add_frame.call_args.args[0]
    np.testing.assert_allclose(frame["observation.state"], np.zeros(16))
    np.testing.assert_allclose(frame["action"], np.full(16, np.degrees(0.1)))
    take = next((tmp_path / "recordings" / "offline").iterdir())
    first = next(iter_raw_samples(take))
    np.testing.assert_allclose(first.state, np.zeros(16))
    np.testing.assert_allclose(first.action, np.full(16, np.degrees(0.1)))


def test_ring_skips_gap_without_replaying_old_match():
    from openarm_runtime.camera_bridge import CameraCapture, V4L2CameraSet

    config = load_collection_config(Path("configs/collection/real2sim_5cam.toml"))
    cameras = V4L2CameraSet(config.system)
    now = time.monotonic_ns()
    for i, stream in enumerate(cameras._streams):
        reader = MagicMock()
        reader.history.return_value = (
            CameraCapture(1, now - 130_000_000, b"old"),
            CameraCapture(2, now - 80_000_000 + i * 1_000_000, b"matched"),
            CameraCapture(3, now - (70_000_000 if i else 1_000_000), b"latest"),
        )
        cameras._readers[stream.role] = reader
    result = cameras._match_from_rings(
        after=dict.fromkeys(cameras._readers, 0), max_skew_ns=20_000_000
    )
    assert [f.source_sequence for f in result.values()] == [2] + [3] * (len(result) - 1)


def test_seven_cameras_keep_contiguous_frames():
    from openarm_runtime.camera_bridge import CameraCapture, V4L2CameraSet

    config = load_collection_config(Path("configs/collection/real2sim_7cam.toml"))
    assert config.collection_ready
    assert config.fps == 30
    assert config.record_camera_roles == (
        "wrist_left",
        "wrist_right",
        "agent",
        "agent_2",
        "agent_3",
        "agent_4",
        "agent_5",
    )
    cameras = V4L2CameraSet(config.system)
    now = time.monotonic_ns()
    for i, stream in enumerate(cameras._streams):
        reader = MagicMock()
        frames = [CameraCapture(10, now - 60_000_000 + i * 4_000_000, b"next")]
        if i == 0:
            frames.append(CameraCapture(11, now - 27_000_000, b"following"))
        reader.history.return_value = frames
        cameras._readers[stream.role] = reader
    selected = cameras._match_from_rings(
        after=dict.fromkeys(cameras._readers, 9), max_skew_ns=50_000_000
    )
    assert all(f.source_sequence == 10 for f in selected.values())
    first = cameras._match_from_rings(
        after=dict.fromkeys(cameras._readers, -1), max_skew_ns=50_000_000
    )
    assert first["wrist_left"].source_sequence == 11


def test_parked_scan_single_use(tmp_path):
    options = ("pick-and-insert", 1, 0, True, Path("configs/collection/real2sim_7cam.toml"))
    parked = runner.ParkedScan(tmp_path, options, {"hole": 1})
    with pytest.raises(ValueError, match="parked scan"):
        parked.consume(tmp_path / "older", options)
    with pytest.raises(ValueError, match="parked scan"):
        parked.consume(tmp_path, ("pick-and-place", *options[1:]))
    assert parked.consume(tmp_path, options) == {"hole": 1}
    with pytest.raises(ValueError, match="parked scan"):
        parked.consume(tmp_path, options)
    with pytest.raises(SystemExit):
        runner.main(["--directory", str(tmp_path), "--execute-real", "--no-record"])


def test_scan_roundtrip(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"agent": {"rs_serial": "123", "color_intrinsics": {}}}))
    frames = {"agent": (np.ones((3, 4)), np.ones((3, 4, 3), dtype=np.uint8), {"fx": 2.3})}
    path = tmp_path / "parked"
    runner.save_scan(path, calibration, frames)
    depth, rgb, k = runner.capture_rs_scene(path, roles=("agent",))["agent"]
    np.testing.assert_array_equal(depth, frames["agent"][0])
    np.testing.assert_array_equal(rgb, frames["agent"][1])
    assert k == frames["agent"][2]
    with pytest.raises(FileExistsError):
        runner.save_scan(path, calibration, frames)


def test_parked_dispatch_does_not_open_sdk(tmp_path):
    profile = Path("configs/collection/real2sim_7cam.toml")
    options = ("pick-and-insert", 1, 0, True, profile)
    request = {"hole": 1, "flow": True}
    parked = runner.ParkedScan(tmp_path, options, request)
    args = [
        "--directory",
        str(tmp_path),
        "--execute-real",
        "--record",
        "trial",
        "--mode",
        "pick-and-insert",
        "--flow",
        "--collection-config",
        str(profile),
        "--defer-export",
    ]
    with (
        patch("openarm_runtime.control.skill_client.SkillClient") as client,
        patch.object(runner, "capture_rs_scene") as sdk,
        patch.object(runner, "execute_transfer", return_value=({"phases": []}, tmp_path)) as send,
    ):
        client.return_value.state.return_value = {"backend": "real"}
        runner.main(args, parked=parked)
        with pytest.raises(ValueError, match="consumed"):
            runner.main(args, parked=parked)
        sdk.assert_not_called()
        send.assert_called_once()
        assert send.call_args.args[1] is request
        assert send.call_args.kwargs["defer_export"]
        assert len(send.call_args.kwargs["config"].record_camera_roles) == 7


def test_depth_full_and_partial_chunks(tmp_path):
    import zlib

    from openarm_runtime.rgbd_recorder import _BoundedDepthWriter

    writer = _BoundedDepthWriter("depth", tmp_path, chunk_frames=2)
    frames = np.arange(3 * 4 * 5, dtype="<u2").reshape(3, 4, 5)
    try:
        for frame in frames:
            assert writer.push(frame)
    finally:
        writer.close()
    assert writer.chunks_written == 2
    chunks = []
    for path in sorted(tmp_path.iterdir()):
        if path.suffix == ".zst":
            import zstandard

            chunks.append(zstandard.ZstdDecompressor().decompress(path.read_bytes()))
        else:
            chunks.append(zlib.decompress(path.read_bytes()))
    assert b"".join(chunks) == frames.tobytes()


def test_tight_initial_phase_then_preserve_continuity():
    from openarm_runtime.camera_bridge import CameraCapture, V4L2CameraSet

    cfg = load_collection_config(Path("configs/collection/real2sim_7cam.toml"))
    group = V4L2CameraSet(cfg.system)
    now = time.monotonic_ns()
    for j, stream in enumerate(group._streams):
        reader = MagicMock()
        age = 52 if j == 0 else 8
        reader.history.return_value = [
            CameraCapture(seq, now - (age + 33 * (3 - seq)) * 1_000_000, b"frame")
            for seq in (1, 2, 3)
        ]
        group._readers[stream.role] = reader
    first = group._match_from_rings(after=dict.fromkeys(group._readers, -1), max_skew_ns=50_000_000)
    assert [v.source_sequence for v in first.values()] == [3] + [2] * 6
    after = dict.fromkeys(group._readers, 2)
    following = group._match_from_rings(after=after, max_skew_ns=50_000_000)
    assert all(v.source_sequence == 3 for v in following.values())


def test_blocked_writer_keeps_capture_running(tmp_path, monkeypatch):
    from openarm_runtime.collection import autonomous
    from openarm_runtime.collection.raw_recording import RawEpisodeRecorder
    from openarm_runtime.collection.schema import CollectionSample
    from openarm_runtime.contracts import FEATURE_NAMES, NamedJointVector, SampleMetadata

    cfg = replace(
        load_collection_config(Path("configs/collection/real2sim_7cam.toml")),
        dataset_root=tmp_path / "datasets",
        path=tmp_path / "offline.toml",
    )
    captured = threading.Event()
    done = threading.Event()
    original = RawEpisodeRecorder.add_sample

    def delayed(sink, sample, **kwargs):
        if kwargs["timing"]["camera_sequence"]["agent"] == 2:
            assert captured.wait(2)
        return original(sink, sample, **kwargs)

    monkeypatch.setattr(RawEpisodeRecorder, "add_sample", delayed)

    def frames():
        for i in range(1, 6):
            if i == 4:
                captured.set()
            if i == 5:
                done.wait(2)
            t = time.monotonic_ns()
            vector = NamedJointVector(dict.fromkeys(FEATURE_NAMES, 0.0), SampleMetadata(i, t))
            cams = {
                s.role: CameraSample(
                    CameraFrameMetadata(s.role, s.device_id, "offline", i, t),
                    np.zeros((s.height, s.width, 3), np.uint8),
                )
                for s in cfg.recording_camera_streams
            }
            yield CollectionSample(vector, vector, cams), t

    with patch.object(autonomous, "LiveCollectionSource") as source:
        source.return_value.__enter__.return_value.samples.return_value = frames()
        with autonomous.record_episode(
            MagicMock(), cfg, "offline", "test", defer_export=True
        ) as take:
            assert captured.wait(2)
            # Unblock the last frame after the recorder requests shutdown.
            timer = threading.Timer(0.05, done.set)
            timer.start()
        timer.join()
    rows = [json.loads(r) for r in (take / "samples.jsonl").read_text().splitlines()]
    assert [r["timing"]["camera_sequence"]["agent"] for r in rows] == list(range(1, len(rows) + 1))
    assert len(rows) >= 4
    assert all(r["timing"]["camera_ns"]["agent"] == r["timing"]["state_ns"] for r in rows)
