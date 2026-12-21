"""Exercise the injected operator controls through the packaged workspace routes."""

import asyncio
import re
from pathlib import Path
from unittest.mock import Mock

from aiohttp.test_utils import TestClient, TestServer

from openarm_runtime.panel import L1OperatorPanelAdapter
from openarm_runtime.web_workspace import create_openarm_workspace_app

ROOT = Path(__file__).resolve().parents[1]


def workspace(tmp_path):
    adapter = L1OperatorPanelAdapter(ROOT, ROOT / "configs/collection/default.toml")
    app, panel, _ = create_openarm_workspace_app(adapter, vl1s_web_socket=tmp_path / "test.sock")
    return TestClient(TestServer(app)), panel


def test_camera_selector_and_teleop_controls(tmp_path):
    async def run():
        client, _ = workspace(tmp_path)
        async with client:
            response = await client.get("/")
            assert response.status == 200
            return await response.text()

    html = asyncio.run(run())
    assert re.findall(r"role: '(\w+)',\s+label: '([^']+)', short: '([^']+)'", html) == [
        ("wrist_left", "Left wrist", "Wrist L"),
        ("wrist_right", "Right wrist", "Wrist R"),
        ("agent_5", "Agent 5", "A5"),
        ("agent", "Agent 1", "A1"),
        ("agent_2", "Agent 2", "A2"),
        ("agent_3", "Agent 3", "A3"),
        ("agent_4", "Agent 4", "A4"),
    ]
    assert re.findall(r'data-preset="(\w+)">([^<]+)', html) == [
        ("focus", "Focus (3)"),
        ("agents", "Agents (5)"),
        ("all", "All (7)"),
    ]
    for fragment in (
        "CAMERA_CHIPS = [...WRIST_CHIPS, ...AGENT_CHIPS]",
        "sep.className = 'oa-cam-sep'",
        "focus: ['agent_5', 'wrist_left', 'wrist_right']",
        "agents: AGENT_CHIPS.map(c => c.role)",
        "all: CAMERA_CHIPS.map(c => c.role)",
        "return PRESETS.all.includes(role) && !enabledCameras.has(role)",
        "if (isRoleHidden(entry.role)) continue",
        "entry.controller?.abort()",
        "if (next.size === 1) return",
        "oa_visible_cams_v2",
        "localStorage.getItem(CAMERA_STORAGE)",
        "localStorage.setItem(CAMERA_STORAGE",
        "return new Set(PRESETS.focus)",
        "'oa-focus-layout', matchesPreset(PRESETS.focus)",
        "'oa-single-layout', visibleCount === 1",
        "mountSceneAlign(bar, grid, AGENT_CHIPS)",
    ):
        assert fragment in html
    for fragment in (
        "brand.append(link, teleop)",
        "Teleop Only",
        "Stop Teleop",
        "Starting…",
        "Stopping…",
        "status.control_enabled !== false",
        "status.workflow === 'teleop'",
        "status.state === 'stopping'",
        "typeof status?.run_id === 'string' && status.run_id.length > 0",
        "Start bimanual teleoperation without recording? Confirm the workspace is clear.",
        "stop ? {run_id: status.run_id} : {workflow: 'teleop', values: {side: 'both'}}",
        "fetch(stop ? '/api/stop' : '/api/start'",
        "method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)",
    ):
        assert fragment in html


def test_teleop_only_start_and_stop(tmp_path, monkeypatch):
    async def run():
        client, panel = workspace(tmp_path)
        # Keep the real provider, catalog validation and OpenArm launch builder. Never spawn it.
        active = {"active": True, "workflow": "teleop", "state": "running", "run_id": "run-17"}
        start = Mock(return_value=active)
        stop = Mock(return_value={**active, "state": "stopping"})
        monkeypatch.setattr(panel.workflow, "start", start)
        monkeypatch.setattr(panel.workflow, "stop", stop)
        async with client:
            origin = {"Origin": str(client.make_url("/")).rstrip("/")}
            foreign = {"Origin": "https://other.invalid"}
            payload = {"workflow": "teleop", "values": {"side": "both"}}
            assert (await client.post("/api/start", json=payload, headers=foreign)).status == 403
            start.assert_not_called()
            response = await client.post("/api/start", json=payload, headers=origin)
            assert response.status == 200
            assert await response.json() == active
            start.assert_called_once()
            launch = start.call_args.args[0]
            assert launch.workflow == "teleop"
            assert launch.name == "teleop:both"
            assert "--side both --mode teleop" in launch.command[-1]

            monkeypatch.setattr(panel.workflow, "snapshot", lambda: active.copy())
            status = await (await client.get("/api/status")).json()
            assert status["control_enabled"] is True
            body = {"run_id": status["run_id"]}
            assert (await client.post("/api/stop", json=body, headers=foreign)).status == 403
            for invalid in ({"run_id": 1}, {"run_id": ["run-17"]}):
                assert (await client.post("/api/stop", json=invalid, headers=origin)).status == 400
            stop.assert_not_called()
            response = await client.post("/api/stop", json=body, headers=origin)
            assert response.status == 200
            assert (await response.json())["state"] == "stopping"
            stop.assert_called_once_with(run_id="run-17")

    asyncio.run(run())
