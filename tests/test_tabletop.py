"""Contact rollouts use only the in-process station twin."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from openarm_runtime.control.depth_scene import (
    DESK,
    ROOT,
    Pose,
    capture_rs_scene,
    fuse,
    overlay,
    reconstruct,
)
from openarm_runtime.control.real2sim_runner import plan, verify
from openarm_runtime.control.refined_twin import PATCHES, STL, finray_mesh, smooth_stroke
from openarm_runtime.control.tabletop import CUPS, SURVEY, tabletop
from openarm_runtime.control.tabletop_runner import HANG, HANG_LEFT, POUR, insertion_scene, rollout

SCAN = Path(os.environ.get("OPENARM_TABLE_SCAN", ROOT / "scans/table_20261215"))


@pytest.mark.parametrize("sign", [-1, 1])
def test_finray_flat_face_matches_inward_contacts(sign):
    filename = "openarm_v1_finray_tpu_finger.stl"
    for folder in (
        ROOT / "assets/openarm/finray_tpu_jaws",
        Path(__file__).resolve().parents[1] / "hardware/openarm_finray_jaws/cad",
    ):
        if not (folder / filename).exists():
            continue
        verts, _ = finray_mesh(folder / filename, sign)
        distance = sign * verts[:, 1]
        flat = verts[np.isclose(distance, distance.min())]
        assert np.ptp(flat[:, 2]) == pytest.approx(0.0637, abs=5e-6)
        assert distance.min() == pytest.approx(-0.007)
        assert verts[:, 2].max() + 0.015 == pytest.approx(0.095744)


def test_compiled_contacts_follow_stl_flat_face():
    twin = tabletop({}, refined=True)
    for side in ("left", "right"):
        for i, sign in enumerate((-1, 1), 1):
            verts, _ = finray_mesh(STL, sign)
            face = verts[np.isclose(sign * verts[:, 1], -0.007)]
            lo, hi = face.min(axis=0), face.max(axis=0)
            edges = np.linspace(lo[2], hi[2], PATCHES + 1)
            for j in range(PATCHES):
                geom = twin.model.geom(f"{side}_f{i}_{j}")
                assert geom.contype[0]
                assert geom.conaffinity[0]
                assert geom.pos[1] - sign * geom.size[1] == pytest.approx(lo[1])
                # Only the one-micron seam allowance may shorten a contact patch.
                np.testing.assert_allclose(
                    [geom.pos[2] - geom.size[2], geom.pos[2] + geom.size[2]],
                    edges[j : j + 2],
                    atol=1.1e-6,
                    rtol=0,
                )
                assert geom.size[0] == pytest.approx((hi[0] - lo[0]) / 2)


def test_cluttered_table(tmp_path):
    if not SCAN.exists():
        pytest.skip("requires December tabletop scan")
    cloud = fuse(capture_rs_scene(SCAN))
    scene = reconstruct(cloud)
    assert [(t.hole, t.color) for t in scene.tubes] == [(1, "red"), (2, "yellow"), (3, "white")]
    assert overlay(scene, cloud, tmp_path / "overlay.png")[0] < 3


def test_flow_preserves_contacts_and_reduces_jerk():
    scene = insertion_scene()
    target = Pose(*scene.holes[0, :2], DESK + 0.006)
    trajectory, ends = plan(scene.tubes[0].pose, target, refined=True)
    samples = trajectory.samples[ends["clamp"] : ends["place"] + 1]
    q = np.array([s.q_right for s in samples])
    dq = np.array([s.dq_right for s in samples])
    old = q.copy()
    smooth_stroke(q, dq, 0.12)
    np.testing.assert_array_equal(q[[0, 1, 2, -3, -2, -1]], old[[0, 1, 2, -3, -2, -1]])
    assert np.linalg.norm(np.diff(q, n=3, axis=0)) < np.linalg.norm(np.diff(old, n=3, axis=0))


def test_flow_tracks_rotated_second_peg():
    from dataclasses import replace

    poses = dict(HANG, tree=replace(HANG["tree"], yaw=np.deg2rad(5)))
    twin, _, stats = rollout(poses, "right", flow=True)
    assert stats["last_contact_s"] == 0
    assert twin.model.geom("peg2").id in twin.data.contact.geom


@pytest.mark.parametrize("refined", [False, True])
def test_insertion(refined):
    scene = insertion_scene()
    assert scene.occupancy == (False, True, True)
    frames = []
    target = Pose(*scene.holes[0, :2], DESK + 0.006)
    result = verify(scene, 0, target, video_frames=frames, refined=refined)
    assert len(frames) == len(result.trajectory.samples[::5])
    assert result.error_m < 0.001
    if refined:
        _, ends = plan(scene.tubes[0].pose, target, refined=True)
        for join in ("approach", "lift", "transfer", "retract"):
            assert np.linalg.norm(result.trajectory.samples[ends[join]].dq_right) > 0.01


@pytest.mark.parametrize("refined", [False, True])
def test_pour(refined):
    if not all(mesh.exists() for mesh in CUPS.values()):
        pytest.skip("requires V3 cup meshes")
    twin, frames, metrics = rollout(POUR, "left", refined=refined)
    if refined:
        idx = [twin.model.joint(f"left_f1_compression{i}").qposadr[0] for i in range(3)]
        travel = np.array(frames)[:, idx]
        assert 0.0001 < travel.max() < 0.006
        assert np.ptp(travel, axis=1).max() > 0.0001
    assert not (
        {"rack", "tube0", "tree", "amber"}
        & {twin.model.body(i).name for i in range(twin.model.nbody)}
    )
    assert metrics["transferred"] == 4
    assert metrics["return_mm"] < 1
    assert metrics["tool_clearance_mm"] > 30


@pytest.mark.parametrize(
    ("side", "poses", "refined"),
    [("left", HANG_LEFT, False), ("right", HANG, False), ("right", HANG, True)],
)
def test_hanging(side, poses, refined):
    twin, _, metrics = rollout(poses, side, refined=refined)
    names = {twin.model.body(i).name for i in range(twin.model.nbody)}
    assert names & ({"rack", "tube0"} | SURVEY.keys()) == {"tree", "amber"}
    assert twin.model.neq == 0
    assert metrics["after_retract_s"] >= 1.5
    assert metrics["tool_clearance_mm"] > 25
    assert metrics["margin_deg"] > 10
    assert metrics["last_contact_s"] == 0
    assert np.isfinite(twin.data.qpos).all()


@pytest.mark.parametrize(
    ("inverted", "floor_z", "handle_z"), [((), 0.003, 0.054), (("teal",), 0.101, 0.050)]
)
def test_teal_orientation_independent_of_color(inverted, floor_z, handle_z):
    twin = tabletop({"teal": Pose(0.328, -0.081)}, inverted=inverted)
    m = twin.model
    geoms = np.flatnonzero(m.geom_bodyid == m.body("teal").id)
    assert m.geom_pos[geoms[0], 2] == pytest.approx(floor_z)
    assert m.geom_pos[geoms[-1], 2] == pytest.approx(handle_z)
