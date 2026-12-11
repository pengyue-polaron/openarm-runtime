"""Hardware-free integration tests for openarm-runtime over embodied-ops v0.11."""

from __future__ import annotations

import json
import math
import socket
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from openarm_runtime import remote_inference
from openarm_runtime.control.backends import DryRunBackend, RealOap1Backend
from openarm_runtime.control.collision import CollisionReport
from openarm_runtime.control.mcp_bridge import OpenArmMcpServer
from openarm_runtime.control.sim_twin import encode_vl1s_packet
from openarm_runtime.control.skill_server import (
    build_skill_service,
    create_skill_http_server,
)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    with urlopen(req, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_dryrun_snapshot_conforms_to_embodied_ops_runtime_contract() -> None:
    backend = DryRunBackend()
    specs = backend.arm_specs()
    assert tuple(s.arm_id for s in specs) == ("left", "right")
    assert all(s.dof == 7 for s in specs)

    snap = backend.snapshot()
    snap.validate_against_specs(specs, require_live=True)
    snap.validate_freshness(max_age_s=5.0, max_pair_skew_s=0.05)


def test_openarm_skill_server_http_legacy_canonical_and_mcp_parity() -> None:
    service = build_skill_service("dryrun")
    server = create_skill_http_server(service, host="127.0.0.1", port=0)
    url = server.start()
    try:
        # 1. Legacy GET /api/state (strict JSON finite check + infinity -> null guard)
        status, state = _http_json(f"{url}/api/state")
        assert status == 200
        assert state["ok"] is True
        assert state["backend"] == "dryrun"
        rep_inf = CollisionReport(False, "OK", 0.1, math.inf, math.inf).to_dict()
        assert rep_inf["min_self_clearance_m"] is None
        assert rep_inf["min_obstacle_clearance_m"] is None

        # 2. Canonical catalog exposes all OpenArm skills as single source of truth
        status, catalog = _http_json(f"{url}/api/skills/catalog")
        assert status == 200
        assert catalog["robot_id"] == "openarm"
        names = {s["name"] for s in catalog["skills"]}
        assert {"get_state", "move_eef", "move_joints", "set_gripper", "go_ready", "stop"} <= names

        # 3. Legacy POST /api/skill/gripper works through the unified registry
        status, grip_res = _http_json(
            f"{url}/api/skill/gripper",
            method="POST",
            payload={"side": "right", "open_frac": 0.25},
        )
        assert status == 200
        assert grip_res["ok"] is True
        assert grip_res["state"]["right"]["gripper_open_frac"] == pytest.approx(0.25, abs=1e-3)

        # 4. MCP stdio forwarding over HTTP uses exact same catalog and updates same state
        mcp = OpenArmMcpServer(skill_url=url, max_workers=1)
        try:
            tools_resp = mcp.handle_request(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
            )
            assert tools_resp is not None
            assert len(tools_resp["result"]["tools"]) == len(catalog["skills"])
            set_resp = mcp.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "robot_set_gripper",
                        "arguments": {"side": "left", "open_frac": 0.75},
                    },
                }
            )
            assert set_resp is not None
            assert json.loads(set_resp["result"]["content"][0]["text"])["ok"] is True
            st_resp = mcp.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "robot_get_state", "arguments": {}},
                }
            )
            assert st_resp is not None
            st_mcp = json.loads(st_resp["result"]["content"][0]["text"])
            assert st_mcp["left"]["gripper_open_frac"] == pytest.approx(0.75, abs=1e-3)
            assert st_mcp["right"]["gripper_open_frac"] == pytest.approx(0.25, abs=1e-3)
        finally:
            mcp.close()
    finally:
        assert server.close(timeout_s=3.0) is True
        service.close()


def test_real_oap1_backend_preserves_per_arm_seq_and_detects_skew() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        vl1s_sock = Path(tmp) / "teleop.sock"
        policy_sock = Path(tmp) / "policy.sock"
        backend = RealOap1Backend(policy_socket=policy_sock, vl1s_socket=vl1s_sock)
        tx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            q8 = [0.0] * 8
            t_now = time.monotonic_ns()
            # Send left & right with matching acquisition timestamps -> live & fresh.
            tx.sendto(encode_vl1s_packet("left", 5, q8, q8, monotonic_ns=t_now), str(vl1s_sock))
            tx.sendto(encode_vl1s_packet("right", 7, q8, q8, monotonic_ns=t_now), str(vl1s_sock))
            deadline = time.monotonic() + 2.0
            snap = backend.snapshot()
            while not snap.live and time.monotonic() < deadline:
                time.sleep(0.01)
                snap = backend.snapshot()
            assert snap.live is True
            assert snap.arm("left").seq == 5
            assert snap.arm("right").seq == 7
            snap.validate_against_specs(backend.arm_specs(), require_live=True)

            # Deliver right immediately with acquisition timestamp 200ms earlier -> skew detected!
            tx.sendto(
                encode_vl1s_packet("right", 8, q8, q8, monotonic_ns=t_now - 200_000_000),
                str(vl1s_sock),
            )
            deadline = time.monotonic() + 2.0
            while backend.snapshot().arm("right").seq != 8 and time.monotonic() < deadline:
                time.sleep(0.01)
            skewed = backend.snapshot()
            assert skewed.live is False
        finally:
            tx.close()
            backend.close()


def test_remote_inference_lease_preserves_borrowed_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    worker_alive = [True]  # Already running -> borrowed!
    tunnel_alive = [False]
    events: list[str] = []

    monkeypatch.setattr(
        remote_inference,
        "_remote_unit_state",
        lambda _p: "active" if worker_alive[0] else "inactive",
    )
    monkeypatch.setattr(remote_inference, "_tmux_session_alive", lambda _s: tunnel_alive[0])
    monkeypatch.setattr(
        remote_inference,
        "_launch_remote_unit",
        lambda _p, _r: (worker_alive.__setitem__(0, True), events.append("start:worker")),
    )
    monkeypatch.setattr(
        remote_inference,
        "_stop_remote_unit",
        lambda _p: (worker_alive.__setitem__(0, False), events.append("stop:worker")),
    )
    monkeypatch.setattr(
        remote_inference,
        "_launch_local_tunnel",
        lambda _p: (tunnel_alive.__setitem__(0, True), events.append("start:tunnel")),
    )
    monkeypatch.setattr(
        remote_inference,
        "_stop_local_tunnel",
        lambda _p: (tunnel_alive.__setitem__(0, False), events.append("stop:tunnel")),
    )
    monkeypatch.setattr(
        remote_inference, "_wait_and_verify_profile", lambda _p, **_kw: {"model": "ok"}
    )

    lease = remote_inference.RemoteInferenceLease("graspgen", warmup=True)
    with lease as info:
        assert info["ok"] is True
        assert any(r.startswith("remote-unit:") for r in lease.borrowed_resources)
        assert any(r.startswith("ssh-tunnel:") for r in lease.owned_resources)

    # Borrowed remote GPU worker survived; only owned SSH tunnel was closed.
    assert worker_alive[0] is True
    assert tunnel_alive[0] is False
    assert events == ["start:tunnel", "stop:tunnel"]


def test_camera_preview_server_and_skill_camera_route() -> None:
    import urllib.request
    from dataclasses import replace as dc_replace
    from types import SimpleNamespace

    from embodied_ops.runtime import CameraFrame, CameraReader, HttpCameraReader

    from openarm_runtime.camera_preview import CameraPreviewServer
    from openarm_runtime.configuration import load_system_config

    real_cfg = load_system_config(Path("configs/system/openarm.toml"))
    real_cfg = dc_replace(
        real_cfg,
        camera_preview=dc_replace(real_cfg.camera_preview, bind="127.0.0.1", port=0, fps=20.0),
    )

    enabled_roles = [s.role for s in real_cfg.cameras.streams if s.enabled]
    assert enabled_roles
    now_ns = time.monotonic_ns()
    fake_samples = {
        role: SimpleNamespace(
            image=role.encode("ascii"),
            metadata=SimpleNamespace(source_sequence=5, monotonic_ns=now_ns),
        )
        for role in enabled_roles
    }

    class _FakeSource:
        def latest(self):
            return fake_samples

    preview = CameraPreviewServer(
        real_cfg,
        _FakeSource(),
        encoder=lambda payload, _q: b"\xff\xd8" + payload + b"\xff\xd9",
    )
    assert isinstance(preview, CameraReader)
    preview.start()
    try:
        role0 = enabled_roles[0]
        deadline = time.monotonic() + 2.0
        while preview.latest_jpeg(role0) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        frame = preview.latest_jpeg(role0)
        assert isinstance(frame, CameraFrame)
        assert frame.seq == 5

        http_reader = HttpCameraReader(
            f"http://127.0.0.1:{preview.bound_port}",
            roles=tuple(enabled_roles),
        )
        fetched = http_reader.latest_jpeg(role0)
        assert fetched is not None
        assert fetched.jpeg_bytes == b"\xff\xd8" + role0.encode("ascii") + b"\xff\xd9"
        assert fetched.seq == 5

        # Inject HttpCameraReader into OpenArmSkillService and verify /api/camera/<role>.jpg
        from openarm_runtime.control.skill_server import OpenArmSkillService

        backend = DryRunBackend()
        service = OpenArmSkillService(backend, camera_reader=http_reader)
        srv = create_skill_http_server(service, host="127.0.0.1", port=0)
        url = srv.start()
        try:
            with urllib.request.urlopen(f"{url}/api/camera/{role0}.jpg", timeout=2.0) as resp:
                assert resp.status == 200
                assert resp.read() == fetched.jpeg_bytes
                assert resp.headers.get("X-Frame-Seq") == "5"
            with urllib.request.urlopen(f"{url}/api/scene?camera={role0}", timeout=2.0) as resp:
                scene = json.loads(resp.read().decode("utf-8"))
            assert scene["image_available"] is True
            assert scene["image_seq"] == 5
        finally:
            srv.close(timeout_s=2.0)
            service.close()
    finally:
        preview.close()
