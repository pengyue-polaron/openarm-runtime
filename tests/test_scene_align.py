"""Native-pixel strip matching and workspace routes with synthetic bridge frames."""

import asyncio
import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from embodied_ops.workspace.auth import NoAuth

from openarm_runtime import rig_recovery as rig
from openarm_runtime import scene_align as align

API = "/api/align/"


def scene(dx=0, dy=0, ids=(0, 1, 2, 3)):
    rgb = np.full((480, 640, 3), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker in ids:
        x, y = 290 + dx, 60 + 95 * (marker % 4) + dy
        rgb[y : y + 60, x : x + 60] = cv2.aruco.generateImageMarker(dictionary, marker, 60)[
            :, :, None
        ]
    rgb[440:460, 40:120] = [240, 10, 40]
    return rgb


def jpeg(rgb):
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


@pytest.mark.parametrize(
    ("dx", "dy", "aligned", "hint"),
    [
        (0, 0, True, "已对齐"),
        (3, 4, True, "已对齐"),
        (4, 4, False, "画面左移 4 px"),
        (28, 0, False, "偏右 28 px → 画面左移 28 px"),
        (-12, 0, False, "画面右移 12 px"),
        (0, 15, False, "画面上移 15 px"),
        (0, -8, False, "画面下移 8 px"),
    ],
)
def test_shift_and_direction(dx, dy, aligned, hint):
    ref = align._landmarks(scene())
    assert ref["strip"] == "column_anchor_70mm"
    assert ref["ids"] == [0, 1, 2, 3]
    assert ref["h_px"] == pytest.approx(345, abs=0.2)
    result = align.measure_alignment(ref, scene(dx, dy))
    assert result["ok"]
    assert result["aligned"] is aligned
    assert hint in result["hint"]
    assert result["dx_px"] == pytest.approx(dx, abs=1e-4)
    assert result["dy_px"] == pytest.approx(dy, abs=1e-4)
    assert result["err_px"] == pytest.approx(math.hypot(dx, dy), abs=1e-4)
    assert result["scale_pct"] == pytest.approx(0, abs=1e-4)
    assert result["roll_deg"] == pytest.approx(0, abs=1e-4)
    assert result["ref_box"] == ref["bbox"]
    assert result["ref_center"] == [ref["cx"], ref["cy"]]
    for side in ("live", "ref"):
        assert np.shape(result[side + "_quads"]) == (4, 4, 2)
    json.dumps(result, allow_nan=False)


def test_partial_overlap_and_missing_tags():
    ref = align._landmarks(scene())
    result = align.measure_alignment(ref, scene(7, -8, (1, 2, 3)))
    assert result["matched_ids"] == [1, 2, 3]
    assert result["dy_px"] == pytest.approx(-8, abs=1e-4)
    assert result["dx_px"] == pytest.approx(7, abs=1e-4)
    assert result["ref_box"][1] > ref["bbox"][1] + 90
    for live in (scene(ids=()), scene(ids=(4, 5))):
        measurement = align.measure_alignment(ref, live)
        assert not measurement["ok"]
        assert not measurement["aligned"]
        assert measurement["status"] == "no_tags"
        assert measurement["matched_ids"] == []
        assert measurement["ref_box"] == ref["bbox"]
        assert "live_box" not in measurement
    assert align.measure_alignment(align._landmarks(scene(ids=())), scene())["status"] == "no_tags"


@pytest.mark.parametrize(("scale", "aligned"), [(1.02, True), (1.03, False), (0.96, False)])
def test_subpixel_roll_and_scale_with_fallback(monkeypatch, scale, aligned):
    strip, markers = rig.detect_column_anchor(scene())
    center = np.vstack(list(markers.values())).mean(axis=0)
    c, s = math.cos(math.radians(7)), math.sin(math.radians(7))
    calls = []

    def detect(rgb, upscale):
        calls.append(upscale)
        if upscale == 1:
            return None, {}
        if len(calls) == 2:
            return strip, markers
        return strip, {
            i: (q - center) @ np.array([[c, s], [-s, c]]) * scale + center + [1.125, -0.625]
            for i, q in markers.items()
        }

    monkeypatch.setattr(rig, "detect_column_anchor", detect)
    result = align.measure_alignment(align._landmarks(scene()), scene())
    assert calls == [1, 2, 1, 2]
    assert result["dx_px"] == pytest.approx(1.125)
    assert result["dy_px"] == pytest.approx(-0.625)
    assert result["roll_deg"] == pytest.approx(7)
    assert result["scale_pct"] == pytest.approx((scale - 1) * 100)
    assert result["aligned"] is aligned
    if not aligned:
        assert ("缩小" if scale > 1 else "放大") in result["hint"]


def assert_cyan(data):
    pixels = decode(data)
    assert pixels.shape == (480, 640, 4)
    opaque = pixels[:, :, 3] == 255
    assert 500 < opaque.sum() < 10000
    assert np.all(pixels[opaque, :3] == [255, 235, 0])
    assert np.all(pixels[~opaque, 3] == 0)


def test_build_and_seed(tmp_path):
    meta = align.build_reference_from_images(
        tmp_path, "tube_46", {"agent_5": scene(), "agent": scene(ids=())}, "试管"
    )
    folder = tmp_path / "tube_46"
    assert meta == json.loads((folder / "meta.json").read_text())
    assert meta["roles"] == ["agent", "agent_5"]
    assert meta["landmarks"]["agent"]["ids"] == []
    assert meta["landmarks"]["agent_5"]["cx"] == pytest.approx(319.5)
    assert meta["label"] == "试管"
    assert meta["created_at"]
    assert_cyan((folder / "agent_5_edges.png").read_bytes())
    bgr = decode((folder / "agent_5.jpg").read_bytes())
    assert bgr.shape == (480, 640, 3)
    assert bgr[450, 80, :].tolist() == pytest.approx([40, 10, 240], abs=3)
    seeded = align.seed_from_dir(tmp_path, "pour_32", folder)
    assert seeded["roles"] == meta["roles"]
    assert seeded["label"] == "pour_32"
    with pytest.raises(FileExistsError):
        align.build_reference_from_images(tmp_path, "tube_46", {"agent": scene()})
    with pytest.raises(ValueError, match="640x480"):
        align.build_reference_from_images(tmp_path, "invalid", {"agent": scene()[:100]})
    assert not (tmp_path / "invalid").exists()
    with pytest.raises(ValueError, match="roles"):
        align.build_reference_from_images(tmp_path, "ok", {"../agent": scene()})


@pytest.mark.parametrize("name", ["", None, 7, ".", "..", "../bad", "a/b", "a\\b", "a\n", "a" * 49])
def test_traversal(tmp_path, name):
    with pytest.raises(ValueError, match="reference ID"):
        align.build_reference_from_images(tmp_path, name, {"agent": scene()})


class Bridge:
    def __init__(self):
        self.frames = dict.fromkeys(align.ROLES, jpeg(scene()))
        self.calls = []

    @asynccontextmanager
    async def get(self, url, *, allow_redirects):
        assert not allow_redirects
        role = Path(url).stem
        assert url == f"http://127.0.0.1:8088/snapshot/{role}.jpg"
        self.calls.append(role)
        data = self.frames.get(role)
        yield SimpleNamespace(status=200 if data else 503, read=AsyncMock(return_value=data))


def workspace(repo, bridge):
    app = web.Application()
    urls = {k: f"http://127.0.0.1:8088/snapshot/{k}.jpg" for k in (*align.ROLES, "wrist_left")}
    align.mount_scene_align(app, NoAuth(), repo, urls, lambda: bridge)
    return TestClient(TestServer(app))


def test_capture_list_images_and_live_measure(tmp_path):
    async def run():
        bridge = Bridge()
        async with workspace(tmp_path, bridge) as client:
            assert (await (await client.get(API + "refs")).json())["refs"] == []
            body = {"id": "test.ref-1", "label": "首选"}
            url = API + "capture"
            bad = await client.post(url, json=body, headers={"Origin": "https://other.invalid"})
            assert bad.status == 403
            assert bad.headers["Cache-Control"] == "no-store"
            assert (await client.post(url, json={"id": "../bad"})).status == 400
            assert (await client.post(url, json=[])).status == 400
            assert not bridge.calls
            origin = str(client.make_url("/")).rstrip("/")
            response = await client.post(url, json=body, headers={"Origin": origin})
            assert response.status == 200
            meta = await response.json()
            assert meta["roles"] == list(align.ROLES)
            assert sorted(bridge.calls) == sorted(align.ROLES)
            assert (await client.post(url, json=body)).status == 409
            refs = await client.get(API + "refs")
            assert (await refs.json())["refs"] == [
                {k: v for k, v in meta.items() if k != "landmarks"}
            ]
            base = API + "ref/test.ref-1/agent_5"
            jpg, edges = await client.get(base + ".jpg"), await client.get(base + "_edges.png")
            assert jpg.headers["Content-Type"] == "image/jpeg"
            assert edges.headers["Content-Type"] == "image/png"
            assert decode(await jpg.read()).shape == (480, 640, 3)
            assert_cyan(await edges.read())
            measure = API + "measure?ref=test.ref-1&role=agent_5"
            bridge.frames["agent_5"] = jpeg(scene(28, -6))
            measured = await client.get(measure)
            result = await measured.json()
            assert "画面左移 28 px" in result["hint"]
            assert result["matched_ids"] == [0, 1, 2, 3]
            assert result["dx_px"] == pytest.approx(28, abs=0.1)
            assert result["dy_px"] == pytest.approx(-6, abs=0.1)
            for r in (response, refs, jpg, edges, measured):
                assert r.headers["Cache-Control"] == "no-store"
            bridge.frames["agent_5"] = jpeg(scene(ids=()))
            assert (await (await client.get(measure)).json())["status"] == "no_tags"
            bridge.frames["agent_5"] = b"bad frame"
            assert (await client.get(measure)).status == 503
            partial = await client.post(url, json={"id": "partial"})
            assert (await partial.json())["roles"] == list(align.ROLES[:-1])
            bridge.frames.clear()
            assert (await client.post(url, json={"id": "empty"})).status == 503

    asyncio.run(run())


def test_workspace_mount(tmp_path):
    from openarm_runtime.panel import L1OperatorPanelAdapter
    from openarm_runtime.web_workspace import create_openarm_workspace_app

    async def run():
        root = Path(__file__).resolve().parents[1]
        adapter = L1OperatorPanelAdapter(root, root / "configs/collection/default.toml")
        app, _, _ = create_openarm_workspace_app(adapter, vl1s_web_socket=tmp_path / "mock.sock")
        async with TestClient(TestServer(app)) as client:
            html = await (await client.get("/")).text()
            assert "Scene Align" in html
            assert "mountSceneAlign(bar, grid, AGENT_CHIPS)" in html
            assert "0 0 640 480" in html
            assert "/api/align/measure" in html
            assert (await client.post(API + "capture", json={"id": "../bad"})).status == 400

    asyncio.run(run())


def test_lazy_images_stale_landmarks_and_invalid_paths(tmp_path):
    root = tmp_path / "outputs/align_refs"
    folder = root / "manual"
    folder.mkdir(parents=True)
    image = folder / "agent.jpg"
    image.write_bytes(jpeg(scene()))
    (root / "alias").symlink_to(folder, target_is_directory=True)
    (folder / "agent_2.jpg").symlink_to(image)

    async def run():
        bridge = Bridge()
        async with workspace(tmp_path, bridge) as client:
            for path in (
                "measure?ref=..%2Fmanual&role=agent",
                "measure?ref=manual&role=..%2Fagent",
                "measure?ref=manual&role=wrist_left",
                "ref/alias/agent.jpg",
                "ref/manual/agent_2.jpg",
                "ref/manual/..%2Fagent.jpg",
                "ref/..%2Fmanual/agent.jpg",
                "ref/missing/agent_edges.png",
            ):
                assert (await client.get(API + path)).status in (400, 404)
            assert not bridge.calls
            meta = folder / "meta.json"
            meta.unlink(missing_ok=True)
            edge = await client.get(API + "ref/manual/agent_edges.png")
            assert_cyan(await edge.read())
            assert (folder / "agent_edges.png").read_bytes() == await edge.read()
            old = json.loads(meta.read_text())
            assert old["roles"] == ["agent"]
            image.write_bytes(jpeg(scene(20)))
            result = await (await client.get(API + "measure?ref=manual&role=agent")).json()
            assert result["dx_px"] == pytest.approx(-20, abs=0.1)
            assert json.loads(meta.read_text())["landmarks"] != old["landmarks"]
            updated = await client.get(API + "ref/manual/agent_edges.png")
            assert await updated.read() != await edge.read()
            meta.write_text('{"label":"manual","landmarks":{"agent":{}}}')
            refs = await (await client.get(API + "refs")).json()
            assert [r["id"] for r in refs["refs"]] == ["manual"]
            assert json.loads(meta.read_text())["landmarks"]["agent"]["ids"] == [0, 1, 2, 3]

    asyncio.run(run())
