"""Exercise the shared skills with a real dryrun planner and a loopback model fixture."""

import base64
import io
import json
import math
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from openarm_runtime.control.skill_server import build_skill_service, create_skill_http_server

BOX = [300, 220, 340, 260]
CANDIDATE = {
    "candidate_id": "block",
    "position_m": [0, 0, 0.65],
    "quat_wxyz": [math.cos(0.125), 0, math.sin(0.125), 0],
    "frame": "agent",
    "width_m": None,
    "score": 0.9,
    "metadata": {"rank": 1},
}


@pytest.fixture
def model(monkeypatch):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, **payload):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, **payload}).encode())

        def do_GET(self):
            assert self.path == "/health"
            self.reply(model="GraspGen-X", gripper="franka_panda")

        def do_POST(self):
            assert self.path == "/infer"
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.reply(candidates=[CANDIDATE], infer_ms=2.5)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("OPENARM_GRASPGEN_URL", f"http://127.0.0.1:{server.server_port}")
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield calls
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def service(model):
    svc = build_skill_service("dryrun")
    try:
        yield svc
    finally:
        svc.close()


def observe(reg):
    result = reg.invoke("observe_scene", {"for_grasp": True})
    assert result.ok, result.payload
    return result.payload


def test_dryrun_flow(service, model):
    reg = service.build_registry()
    station = service.checker.station
    state = service.backend.snapshot()
    assert reg.invoke("grasp_health").payload == {
        "ok": True,
        "ready": True,
        "model": "GraspGen-X",
        "gripper": "franka_panda",
        "backend": "dryrun",
    }
    assert "frame_id" not in reg.invoke("observe_scene").payload
    scene = observe(reg)
    image = Image.open(io.BytesIO(base64.b64decode(scene["image_jpeg_b64"])))
    assert image.size == (scene["width"], scene["height"]) == (640, 480)
    assert image.getpixel((320, 240))[1] < 100
    target = {"frame_id": scene["frame_id"], "bbox_xyxy": BOX}
    result = reg.invoke("grasp_infer", target).payload
    assert result["ok"]
    assert result["frame_id"] == scene["frame_id"]
    assert result["candidate_count"] == 1
    assert result["infer_ms"] == 2.5
    assert result["candidates"][0].keys() == CANDIDATE.keys()
    assert result["candidates"][0]["metadata"] == CANDIDATE["metadata"]
    request = model[0]
    assert request["bbox_xyxy"] == BOX
    assert request["topk"] == 24
    depth = np.frombuffer(base64.b64decode(request["depth_mm_b64"]), np.uint16).reshape(480, 640)
    assert depth[240, 320] == 650
    assert depth[0, 0] == 754

    preview = reg.invoke("plan_grasp", target).payload
    assert preview["ok"], preview
    assert preview["selected_side"] == "right"
    assert preview["selected_candidate"]["position_m"] == [0.4, -0.23, 0.35]
    assert preview["duration_s"] > 0
    assert service.backend.snapshot() == state
    assert service.checker.station is station
    plan = {"plan_id": preview["plan_id"]}
    assert not reg.invoke("execute_grasp", {**plan, "execute": True}).ok
    done = reg.invoke("execute_grasp", plan).payload
    assert done["ok"]
    assert done["executed"]
    assert done["backend"] == "dryrun"
    assert done["grasp_held"] is None
    assert [p["phase"] for p in done["phases"]] == preview["phases"]
    assert not reg.invoke("execute_grasp", plan).ok
    assert not reg.invoke("plan_grasp", target).ok
    assert len(model) == 1


def test_observation_and_schema_checks(service, model):
    reg = service.build_registry()
    assert reg.invoke("perceive_grasp").status_code == 404
    assert not reg.invoke("observe_scene", {"for_grasp": "false"}).ok
    assert not reg.invoke("observe_scene", {"for_grasp": True, "camera": "wrist_left"}).ok
    old = observe(reg)
    scene = observe(reg)
    assert old["frame_id"] != scene["frame_id"]
    target = {"frame_id": scene["frame_id"], "bbox_xyxy": BOX}
    assert not reg.invoke("grasp_infer", {**target, "frame_id": old["frame_id"]}).ok
    for box in ([-1, 0, 1, 1], [0, 0, 641, 480], [1, 1, 1, 2], [True, 0, 2, 2]):
        assert not reg.invoke("plan_grasp", {**target, "bbox_xyxy": box}).ok
    for key in ("execute", "serial", "graspgen_url", "desk_top_z", "candidates"):
        assert not reg.invoke("plan_grasp", {**target, key: True}).ok
    service._observation.captured_at -= 60
    assert not reg.invoke("grasp_infer", target).ok
    assert not reg.invoke("plan_grasp", target).ok
    assert not model


@pytest.fixture
def planned(service):
    reg = service.build_registry()
    target = {"frame_id": observe(reg)["frame_id"], "bbox_xyxy": BOX, "side": "right"}
    preview = reg.invoke("plan_grasp", target)
    assert preview.ok, preview.payload
    return {"plan_id": preview.payload["plan_id"]}


def test_stop_invalidates_cached_frame(service, model):
    reg = service.build_registry()
    target = {"frame_id": observe(reg)["frame_id"], "bbox_xyxy": BOX, "side": "right"}
    assert reg.invoke("plan_grasp", target).ok
    reg.request_stop()
    assert reg.invoke("plan_grasp", target).payload["reason"] == "CANCELLED"
    assert not reg.invoke("grasp_infer", target).ok
    assert len(model) == 1
    target["frame_id"] = observe(reg)["frame_id"]
    assert reg.invoke("plan_grasp", target).ok


def test_stop_during_execution(service, planned, monkeypatch):
    reg = service.build_registry()
    entered = threading.Event()
    execute = service.backend.execute_trajectory

    def wait_for_stop(trajectory, stop_event, **kwargs):
        entered.set()
        assert stop_event.wait(timeout=3)
        return execute(trajectory, stop_event, **kwargs)

    monkeypatch.setattr(service.backend, "execute_trajectory", wait_for_stop)
    with ThreadPoolExecutor() as executor:
        run = executor.submit(reg.invoke, "execute_grasp", planned)
        assert entered.wait(timeout=3)
        assert reg.invoke("stop").payload["busy"]
        result = run.result(timeout=3).payload
    assert not result["executed"]
    assert result["reason"] == "ABORTED"
    assert len(result["phases"]) == 1
    assert result["phases"][0]["executed_samples"] == 0
    assert not service.gate.is_busy
    assert not reg.invoke("execute_grasp", planned).ok


@pytest.mark.parametrize("change", ["stop", "station", "expired", "replaced", "moved"])
def test_invalidated_plans(service, planned, change):
    reg = service.build_registry()
    if change == "stop":
        reg.request_stop()
    elif change == "station":
        service.update_station({"desk_top_z": 0.25})
    elif change == "expired":
        service._observation.captured_at -= 60
    elif change == "replaced":
        observe(reg)
    else:
        service.set_gripper({"side": "left", "open_frac": 1})
    state = service.backend.snapshot()
    assert not reg.invoke("execute_grasp", planned).ok
    assert service.backend.snapshot() == state


def test_check_script_is_read_only(service):
    server = create_skill_http_server(service, port=0)
    state = service.backend.snapshot()
    script = Path(__file__).parents[1] / "scripts/graspgen_check.py"
    try:
        output = subprocess.check_output(
            [sys.executable, str(script), "--skill-url", server.start(), "--side", "right"],
            text=True,
        )
        assert json.loads(output)["plan_id"]
        assert service.backend.snapshot() == state
    finally:
        server.close()


def test_empty_candidates(service, monkeypatch):
    monkeypatch.setattr(
        service.graspgen,
        "infer",
        lambda _payload: {
            "ok": True,
            "candidates": [],
            "infer_ms": 1,
        },
    )
    reg = service.build_registry()
    target = {"frame_id": observe(reg)["frame_id"], "bbox_xyxy": BOX}
    assert reg.invoke("grasp_infer", target).payload["candidate_count"] == 0
    preview = reg.invoke("plan_grasp", target)
    assert not preview.ok
    assert "plan_id" not in preview.payload


def test_mcp_jpeg_and_frame_id(service):
    from embodied_ops.skills import SkillMcpBridge

    bridge = SkillMcpBridge(registry=service.build_registry())
    try:
        response = bridge.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "robot_observe_scene", "arguments": {"for_grasp": True}},
            }
        )
        image, text = response["result"]["content"]
        assert image["mimeType"] == "image/jpeg"
        assert json.loads(text["text"])["frame_id"] == service._observation.frame_id
    finally:
        bridge.close()


def test_d455_alignment_and_pairing(service, monkeypatch):
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock

    from openarm_runtime.control import agent_rgbd

    depth = np.zeros((480, 640), dtype=np.uint16)
    depth[100, 100] = 600
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[108, 60] = (255, 0, 0)
    stamp = time.monotonic_ns()
    z16, color = Mock(), Mock()
    z16.wait_next.return_value = SimpleNamespace(image=depth, monotonic_ns=stamp)
    color.closest.return_value = SimpleNamespace(image=rgb, monotonic_ns=stamp)
    discover = Mock(
        return_value=[
            SimpleNamespace(kind="depth", pixel_format="Z16 "),
            SimpleNamespace(kind="rgb", pixel_format="YUYV"),
        ]
    )
    monkeypatch.setattr(agent_rgbd, "discover_realsense_streams", discover)
    monkeypatch.setattr(agent_rgbd, "NativeV4L2Stream", Mock(side_effect=[z16, color]))
    frame = agent_rgbd.capture_agent_rgbd(service.calibration.cameras["agent"])
    discover.assert_called_once_with(only_serial="251643060089")
    color.closest.assert_called_once_with(stamp, max_skew_ns=50_000_000)
    assert frame.depth_mm[100, 100] == 600
    assert frame.rgb[100, 100].tolist() == [255, 0, 0]
    color.close.assert_called_once()
    z16.close.assert_called_once()
