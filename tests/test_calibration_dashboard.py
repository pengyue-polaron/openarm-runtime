"""A real five-view replay behind a fake bridge. No hardware or station writes."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from embodied_ops.workspace.auth import NoAuth
from scipy.spatial.transform import Rotation

from openarm_runtime import calibration_dashboard as dashboard
from openarm_runtime import calibration_vision as vision
from openarm_runtime import rig_recovery as rig

ROOT = Path(__file__).resolve().parents[1]
API = "/api/calibration/"
ROLES = dashboard.ROLES


class Replay:
    def __init__(self, folder):
        self.images = {
            k: cv2.cvtColor(cv2.imread(str(folder / f"{k}.png")), cv2.COLOR_BGR2RGB)
            for k in ROLES
            if folder is not None
        }
        self.opens = self.closes = 0
        self.stale = False

    def __enter__(self):
        self.opens += 1
        return self

    def __exit__(self, *args):
        self.closes += 1

    def capture(self, *, timeout_s):
        stamp = time.monotonic_ns() - int(self.stale) * 2_000_000_000
        return {
            k: SimpleNamespace(image=im, metadata=SimpleNamespace(monotonic_ns=stamp))
            for k, im in self.images.items()
        }


@pytest.fixture
def replay():
    for folder in (
        ROOT.parent / "g3vla-workspace/real_robot/scans/rig_calib_20261215/pose_00",
        Path.home() / "rig_calib_20261215/pose_00",
    ):
        if folder.is_dir():
            return Replay(folder)
    pytest.skip("DFOPTIX station images unavailable")


def client(service):
    app = web.Application()
    dashboard.mount(app, NoAuth(), service)
    return TestClient(TestServer(app))


async def wait_for(c, predicate, seconds=15):
    deadline = time.monotonic() + seconds
    while True:
        result = await (await c.get(API + "status")).json()
        if predicate(result):
            return result
        assert time.monotonic() < deadline, result
        await asyncio.sleep(0.05)


def test_workspace_and_origin(tmp_path):
    from openarm_runtime.panel import L1OperatorPanelAdapter
    from openarm_runtime.web_workspace import create_openarm_workspace_app

    async def run():
        adapter = L1OperatorPanelAdapter(ROOT, ROOT / "configs/collection/default.toml")
        app, _, _ = create_openarm_workspace_app(adapter, vl1s_web_socket=tmp_path / "mock.sock")
        async with TestClient(TestServer(app)) as c:
            home = await c.get("/")
            assert home.status == 200
            assert "/calibration" in await home.text()
            page = await c.get("/calibration")
            html = await page.text()
            assert page.status == 200
            positions = [html.index(f'<article id="{k}"') for k in ROLES]
            assert positions == sorted(positions)
            for label in (
                "开始录制",
                "手动拍一帧",
                "锁定当前为桌面锚点",
                "一键恢复 5 路外参",
                "停止录制并标定",
            ):
                assert label in html
            assert (
                await c.post(API + "record/start", headers={"Origin": "https://other.invalid"})
            ).status == 403
            assert (await c.get(API + "artifact/anchor.json")).status == 404
            assert (await c.get(API + "frame/wrist_left.jpg")).status == 404

    asyncio.run(run())


def test_live_and_idle(tmp_path, replay):
    async def run():
        service = dashboard.Calibration(tmp_path, client_factory=lambda: replay, idle_s=0.5)
        async with client(service) as c:
            await c.get("/calibration")
            assert replay.opens == 0
            s = await wait_for(c, lambda r: r["sequence"] >= 2)
            assert s["visible_count"] == 5
            assert s["fps"] > 0
            for k, row in s["cameras"].items():
                assert row["corners"] >= 10
                assert row["rms_px"] < 1
                jpg = await c.get(API + f"frame/{k}.jpg?v={s['sequence']}")
                assert jpg.status == 200
                assert jpg.headers["Cache-Control"] == "no-store"
                image = cv2.imdecode(np.frombuffer(await jpg.read(), np.uint8), 1)
                assert image.shape == (480, 640, 3)
                assert (
                    (image[:, :, 1].astype(int) - image[:, :, 2] > 60) & (image[:, :, 1] > 160)
                ).sum() > 100
            await asyncio.sleep(1)
            assert service.worker is None
            assert replay.opens == replay.closes == 1
            assert (await c.get(API + "frame/agent.jpg")).status == 200
        assert replay.opens == replay.closes == 2

    asyncio.run(run())


def test_pipeline(tmp_path, replay):
    async def run():
        service = dashboard.Calibration(tmp_path, client_factory=lambda: replay)
        async with client(service) as c:
            assert (
                await c.post(API + "record/start", json={"session_name": "../out"})
            ).status == 409
            start = await c.post(
                API + "record/start", json={"session_name": "test", "auto_capture": False}
            )
            assert (await start.json())["recording"]
            snap = await (await c.post(API + "record/snap")).json()
            assert snap["keyframes"] == 1
            assert all(v["frames"] == 1 for v in snap["cameras"].values())
            original = cv2.imread(str(tmp_path / "sessions/test/pose_000/agent.png"))
            np.testing.assert_array_equal(original, replay.images["agent"][:, :, ::-1])
            stop = await (await c.post(API + "record/stop")).json()
            assert not stop["recording"]
            assert stop["job"]
            done = await wait_for(c, lambda s: not s["job"])
            assert done["last_solve"]["rms_px"] < 0.6
            assert json.loads((tmp_path / "rig_internal.json").read_text())["bootstrap"]
            anchor = await (await c.post(API + "anchor")).json()
            assert anchor["anchor"]["rms_px"] < 2
            recovered = await (await c.post(API + "recover")).json()
            metrics = recovered["last_recovery"]
            assert max(metrics["rms_px"], *metrics["per_view_px"].values()) < 2
            assert len(metrics["per_view_px"]) == 5
            assert (tmp_path / "recovered_cameras.json").exists()
            for result in (metrics, done["last_solve"]):
                image = await c.get(result["overlay"])
                assert image.status == 200
                assert cv2.imdecode(np.frombuffer(await image.read(), np.uint8), 1).shape == (
                    960,
                    1920,
                    3,
                )

    asyncio.run(run())


def test_auto_capture_and_stale(tmp_path, replay):
    async def run():
        service = dashboard.Calibration(tmp_path, client_factory=lambda: replay, idle_s=0.4)
        async with client(service) as c:
            assert (await c.post(API + "record/start")).status == 200
            await wait_for(c, lambda r: r["keyframes"] == 1)
            await asyncio.sleep(0.85)
            assert service.status()["keyframes"] == 1
            assert replay.closes == 0
            replay.stale = True
            s = await wait_for(c, lambda r: r["state"] == "stale")
            assert s["visible_count"] == 0
            assert not s["bridge_ok"]
            assert (await c.post(API + "record/snap")).status == 409

    asyncio.run(run())


def pose(x=0, y=0, z=0, mm=0):
    R = Rotation.from_euler("xyz", [x, y, z], degrees=True).as_matrix()
    return vision.Pose(
        rig.transform(R, np.array([mm / 1000, 0, 0.5]) - R @ vision.CENTER[:3]), set(ROLES)
    )


def test_pose_selection():
    selector = vision.Selector()
    centers = dict.fromkeys(ROLES, np.zeros(2))
    assert not selector.consider(0, pose(), centers, [])[0]
    assert selector.consider(0.25, pose(), centers, [])[0]
    assert not selector.consider(0.5, pose(), centers, [pose(), pose(8)])[0]
    partial = dict.fromkeys(ROLES[:3], np.array([6, 0]))
    assert not selector.consider(1, pose(), partial, [])[0]
    assert not selector.consider(2.99, pose(), partial, [])[0]
    assert selector.consider(3, pose(), partial, [])[0]
    assert not pose(mm=34).distinct(pose())
    assert pose(mm=35).distinct(pose())
    assert pose(z=6).distinct(pose())
    assert not vision.coverage([pose(z=a) for a in range(0, 60, 10)])["ready"]
    assert not vision.coverage([pose(x=a) for a in range(0, 60, 10)])["ready"]
    poses = [pose(), pose(9), pose(-9), pose(y=9), pose(y=-9)]
    assert vision.coverage(poses)["ready"]
    for p in poses[:3]:
        p.views.remove("agent")
    assert not vision.coverage(poses)["ready"]


def synthetic_views(rx, ry):
    """Project a moving printed board into each nominal camera for end-to-end replay."""
    R = Rotation.from_euler("xyz", [180 + rx, ry, -100], degrees=True).as_matrix()
    board = rig.transform(R, [0.39, 0, 0.30] - R @ vision.CENTER[:3])
    template = np.pad(
        rig.BOARD.generateImage((1080, 810)), ((45, 45), (60, 60)), constant_values=255
    )
    src = (vision.QUAD[:, :2] * 6000 + [60, 45]).astype("f")
    images = {}
    for k in ROLES:
        dst = rig.project(k, np.linalg.inv(rig.BASE[k]) @ board, vision.QUAD).astype("f") * 3
        warp = cv2.getPerspectiveTransform(src, dst)
        im = cv2.warpPerspective(template, warp, (1920, 1440), borderValue=40)
        im = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
        images[k] = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    return images


def test_five_pose_auto_bundle(tmp_path):
    async def run():
        scenes = [synthetic_views(*a) for a in [(0, 0), (11, 0), (-11, 0), (0, 11), (0, -11)]]
        replay = Replay(None)
        replay.images = scenes[0]
        service = dashboard.Calibration(tmp_path, client_factory=lambda: replay)
        async with client(service) as c:
            await c.post(API + "record/start")
            for n, images in enumerate(scenes, 1):
                replay.images = images
                s = await wait_for(c, lambda row, target=n: row["keyframes"] == target)
            assert s["diversity"]["ready"]
            await c.post(API + "record/stop")
            s = await wait_for(c, lambda row: not row["job"], seconds=120)
            result = s["last_solve"]
            assert result is not None, s["message"]
            assert result["rms_px"] < 1
            assert len(result["leave_one_out_px"]) == 5
            assert max(result["leave_one_out_px"].values()) < 1
            assert set(result["per_view_px"]) == set(ROLES)

    asyncio.run(run())


STRIP_B = "column_anchor_56mm"


@pytest.mark.parametrize(("start", "name"), [(4, STRIP_B), (0, "column_anchor_70mm")])
def test_upside_down_strip_excludes_unrelated_ids(start, name):
    image = np.full((480, 640, 3), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    def draw(i, x, y):
        image[y : y + 80, x : x + 80] = cv2.aruco.generateImageMarker(dictionary, i, 80)[
            ::-1, ::-1, None
        ]

    draw(2 if start == 4 else 6, 80, 300)
    draw(12, 410, 90)
    draw(start, 240, 360)
    assert rig.detect_column_anchor(image) == (None, {})
    for j in range(1, 4):
        draw(start + j, 240, 360 - j * 100)
    for scale in (1, 2):
        strip, markers = rig.detect_column_anchor(image, scale)
        assert strip == name
        assert list(markers) == list(range(start, start + 4))
        assert markers[start][0, 0] > markers[start][2, 0]
        assert markers[start + 3][0, 1] < markers[start][0, 1]


def column_pose():
    # Local +Y runs up the mounted column. Optical +Z goes into the printed surface.
    return rig.transform(np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]), [0.042, 0.025, 0.300])


@pytest.mark.parametrize("pair", [("agent", "agent_2"), ("agent_3", "agent_4")])
def test_print_scale_and_relocated_pair(pair):
    base = rig.BASE[rig.REF]
    cams = {k: np.linalg.inv(base) @ v for k, v in rig.BASE.items()}
    T = column_pose()
    xyz = rig.strip_xyz(STRIP_B) * 0.956

    def project(world):
        return {
            k: (np.arange(16), rig.project(k, np.linalg.inv(world @ cams[k]) @ T, xyz))
            for k in ROLES
        }

    ref = project(base)
    anchor = rig.calibrate_column(cams, base, STRIP_B, ref)
    assert anchor["scale"] == pytest.approx(0.956, abs=1e-7)
    assert anchor["marker_mm"] == pytest.approx(40.152, abs=1e-5)
    np.testing.assert_allclose(anchor["T_base_column"], T, atol=1e-7)
    assert set(anchor["models"]) == {"triangulated", "planar"}
    for result in anchor["models"].values():
        assert max(result["held_out_px"].values()) < 1e-5
    truth = (
        rig.transform(
            Rotation.from_euler("ZYX", [25, -10, 0], degrees=True).as_matrix(), [0.20, -0.15, 0.08]
        )
        @ base
    )
    obs = project(truth)
    used = {k: obs[k] for k in pair}
    for model in anchor["models"]:
        points = rig.column_model({**anchor, "model": model})
        _, world, rms, _ = rig.recover(cams, anchor["T_base_column"], used, xyz=points)
        assert rms < 1e-5
        for k in ROLES:
            np.testing.assert_allclose(world[k], truth @ cams[k], atol=1e-6)
            pred = rig.project(k, np.linalg.inv(world[k]) @ T, points)
            assert rig.rms(pred - obs[k][1]) < 1e-5
    with pytest.raises(ValueError, match="two"):
        rig.recover(cams, T, {pair[0]: obs[pair[0]]}, xyz=xyz)
    used[pair[1]][1][::2] += 10
    with pytest.raises(ValueError, match="gate"):
        rig.recover(cams, T, used, xyz=xyz)


def test_column_dashboard(tmp_path, replay):
    # Add a scaled column to the actual reference images and replay through the same bridge.
    station = next(
        (
            p
            for p in (
                ROOT.parent / "g3vla-workspace/real_robot/scans/rig_calib_20261215",
                Path.home() / "rig_calib_20261215",
            )
            if (p / "rig_internal.json").is_file()
        ),
        None,
    )
    if station is None:
        pytest.skip("Multi-pose reference unavailable")
    (tmp_path / "pose_00").symlink_to(station / "pose_00", target_is_directory=True)
    (tmp_path / "rig_internal.json").symlink_to(station / "rig_internal.json")
    _, cams = rig.load_rig(tmp_path / "rig_internal.json")
    B, _, _, _ = rig.recover(
        cams,
        rig.fit_board(rig.BASE, rig.read_pose(station / "pose_00/corners.json"))[0],
        rig.read_pose(station / "pose_00/corners.json"),
    )
    xyz = rig.strip_xyz(STRIP_B) * 0.96
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for k, image in replay.images.items():
        uv = rig.project(k, np.linalg.inv(B @ cams[k]) @ column_pose(), xyz)
        plane = np.full((480 * 3, 640 * 3), 255, np.uint8)
        for j, quad in enumerate(uv.reshape(-1, 4, 2)):
            marker = cv2.aruco.generateImageMarker(dictionary, 4 + j, 120)
            warp = cv2.getPerspectiveTransform(
                np.float32([[0, 0], [120, 0], [120, 120], [0, 120]]), np.float32(quad * 3)
            )
            cv2.warpPerspective(
                marker, warp, (1920, 1440), dst=plane, borderMode=cv2.BORDER_TRANSPARENT
            )
        x, y, w, h = cv2.boundingRect(uv.astype("f"))
        crop = np.s_[y - 6 : y + h + 6, x - 6 : x + w + 6]
        image[crop] = cv2.resize(plane, (640, 480), interpolation=cv2.INTER_AREA)[crop][:, :, None]

    async def run():
        service = dashboard.Calibration(tmp_path, client_factory=lambda: replay)
        async with client(service) as c:
            s = await wait_for(c, lambda r: r["bridge_ok"])
            assert s["column"]["corners"] == 80
            locked = await (await c.post(API + "anchor", json={"anchor_type": "column"})).json()
            assert "column" in locked, locked
            doc = json.loads((tmp_path / "column_anchor.json").read_text())
            assert doc["scale"] == pytest.approx(0.96, abs=0.02)
            assert len(doc["monotonic_ns"]["agent"]) == 10
            assert not (tmp_path / "anchor.json").exists()
            s = await (await c.post(API + "recover")).json()
            assert s["last_recovery"]["anchor_type"] == "column"
            assert s["last_recovery"]["rms_px"] < 2
            assert (await c.get(s["last_recovery"]["overlay"])).status == 200
            # Blind all but the two outer cameras. No desktop or cached detections
            # should contribute to this solve, yet all five extrinsics must be written.
            pair = {"agent", "agent_2"}
            replay.images = {
                k: im if k in pair else np.zeros_like(im) for k, im in replay.images.items()
            }
            await wait_for(c, lambda r: r["column"]["visible_count"] == 2)
            sparse = await (await c.post(API + "recover")).json()
            assert set(sparse["last_recovery"]["per_view_px"]) == pair
            mounts = json.loads((tmp_path / "recovered_cameras.mounts.json").read_text())
            assert set(mounts["corners"]) == pair
            assert len(mounts["MOUNTS"]) == 5
            assert (await c.post(API + "recover", json={"anchor_type": "desktop"})).status == 409
            assert (
                len(json.loads((tmp_path / "recovered_cameras.json").read_text())["cameras"]) == 5
            )

    asyncio.run(run())
