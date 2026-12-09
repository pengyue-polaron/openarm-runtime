"""Offline tests for the Galaxea-style OpenArm OSS Web Workspace."""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from vlai_l1_runtime.panel import L1OperatorPanelAdapter
from vlai_l1_runtime.web_workspace import (
    DEFAULT_ASSET_ROOT,
    Vl1sTelemetryHub,
    create_workspace_server,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RIGHT_CONFIG = REPO_ROOT / "configs/collection/right_only.toml"
_VL1S_STRUCT = struct.Struct("<4sHBBQQ8d8d")


def _pack_vl1s(
    side_code: int, seq: int, leader_deg: list[float], follower_deg: list[float]
) -> bytes:
    return _VL1S_STRUCT.pack(
        b"VL1S",
        1,
        side_code,
        0,
        seq,
        time.monotonic_ns(),
        *(math.radians(v) for v in leader_deg),
        *(math.radians(v) for v in follower_deg),
    )


def test_vl1s_telemetry_hub_live_udp_roundtrip(tmp_path: Path) -> None:
    sock_path = tmp_path / "web-vl1s.sock"
    hub = Vl1sTelemetryHub(sock_path)
    hub.start()
    try:
        sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            for seq in range(1, 5):
                pkt_l = _pack_vl1s(0, seq, [10.0] * 7 + [-15.0], [10.5] * 7 + [-14.0])
                pkt_r = _pack_vl1s(1, seq, [-5.0] * 7 + [-20.0], [-4.5] * 7 + [-19.5])
                sender.sendto(pkt_l, str(sock_path))
                sender.sendto(pkt_r, str(sock_path))
                time.sleep(0.06)
        finally:
            sender.close()

        snap = hub.snapshot()
        assert snap["robot_live"] is True
        assert snap["devices"]["left_follower"] is True
        assert snap["devices"]["right_follower"] is True
        assert snap["sides"]["left"]["arm_rms_deg"] == 0.5
        assert snap["sides"]["right"]["follower_deg"][7] == -19.5

        win = hub.signals_after(0)
        assert win["joints"] == ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]
        assert len(win["samples"]) >= 2
        latest = win["latest"]
        empty_win = hub.signals_after(latest)
        assert empty_win["samples"] == []
    finally:
        hub.close()


def test_workspace_http_server_endpoints_and_token_guard(tmp_path: Path) -> None:
    adapter = L1OperatorPanelAdapter(REPO_ROOT, RIGHT_CONFIG)
    sock_path = tmp_path / "web-vl1s.sock"
    server, app, hub = create_workspace_server(
        adapter,
        bind="127.0.0.1",
        port=0,
        asset_root=DEFAULT_ASSET_ROOT,
        vl1s_web_socket=sock_path,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        hub.ingest_packet(_pack_vl1s(1, 1, [1.0] * 8, [1.2] * 8))

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert app.token in html
            assert "__PANEL_TOKEN__" not in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
            state = json.loads(resp.read().decode("utf-8"))
            assert state["backend"] == "openarm_oss"
            assert state["robot_live"] is True
            assert state["devices"]["right_follower"] is True
            assert "workflow" in state
            assert "diagnostics" in state

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/signals?after=0") as resp:
            signals = json.loads(resp.read().decode("utf-8"))
            assert signals["latest"] >= 1
            assert len(signals["samples"]) >= 1

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/stop",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req)
        assert exc_info.value.code == 403
    finally:
        server.shutdown()
        hub.close()
        server.server_close()
        thread.join(timeout=2.0)
