from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openarm_runtime.control import depth_scene as d
from openarm_runtime.control import real2sim_runner as r
from openarm_runtime.control.hover_insertion import HoverInsertion
from openarm_runtime.control.skill_server import _verify_transfer
from openarm_runtime.control.tube_alignment import Observation
from openarm_runtime.control.tube_roundtrip import desk_pose, on_desk


def test_reject_tilt_before_center_fit():
    fitter = Mock(hole=np.array([280, -45, 306]))
    fitter.fit.return_value = Observation(np.array([0, -95, -58]), np.array([0, 12.01]), 25, 1)
    with pytest.raises(ValueError, match="upright"):
        desk_pose(fitter, [{}] * 4)
    assert all(not call.kwargs.get("standing") for call in fitter.fit.call_args_list)
    fitter.fit.return_value = Observation(np.array([0, -95, -66]), np.array([0, 12]), 25, 1)
    np.testing.assert_allclose(desk_pose(fitter, [{}] * 4).xyz, r.ROUND_TRIP_DROP.xyz)


@pytest.mark.parametrize("extract", [True, False])
def test_roundtrip_server_geometry(extract):
    rack = d.Pose(0.27679, 0.01404, 0.248, 1.58317)
    tubes = tuple(
        d.Tube(d.Pose(*xy[:2], 0.254, np.deg2rad(21)), color, i)
        for i, (xy, color) in enumerate(
            zip(d.hole_centers(rack), ["red", "yellow", "white"], strict=True), 1
        )
    )
    scene = d.Scene(rack, (0.12,) * 3, tubes)
    if not extract:
        scene = on_desk(scene, 0, d.Pose(0.28, -0.14, 0.248, np.deg2rad(25)))
    args = {
        "scene": asdict(scene),
        "index": 0,
        "hole": 1,
        "extract": extract,
        "hover": True,
        "grasp_z_m": 0.096,
        "pinch_tilt_deg": 80,
    }
    traj = _verify_transfer(args)
    ctrl = HoverInsertion(scene, 0, None, None, None, extract=extract, grasp_z_m=0.096)
    last = traj.samples[-1]
    pose = ctrl.kin.forward_kinematics("right", last.q_right)
    assert pose.position[2] == pytest.approx(0.374 if extract else 0.422, abs=1e-5)
    rot = Rotation.from_quat(np.roll(r.PINCH, -1)).inv() * Rotation.from_matrix(pose.rotation)
    np.testing.assert_allclose(rot.as_rotvec(degrees=True), [0, 15, 0], atol=0.01)
    # READY starts at 0.50. Verify the opening at the stationary pick before closure.
    pick = scene.tubes[0].pose.xyz + np.array([0, 0, 0.096])
    openings = [
        p.gripper_right
        for p in traj.samples
        if np.linalg.norm(ctrl.kin.forward_kinematics("right", p.q_right).position - pick) < 1e-5
    ]
    assert max(openings) == pytest.approx(0.32 if extract else 0.90)
    assert min(openings) == pytest.approx(0.05)
    parts = ctrl.exit_path(last, pose)
    assert parts[0][0].position[2] == pytest.approx(0.344 if extract else 0.350)
    assert parts[1][2].samples[-1].gripper_right == pytest.approx(0.90 if extract else 0.32)


def test_combined_correction_and_vertical_lead_in():
    from openarm_runtime.control.hover_insertion import correction

    kin = r.OpenArmKinematics()
    target = d.Pose(0.275, -0.046, 0.254)
    traj, ends = r.plan(
        r.SMOOTH_DROP,
        target,
        desk_pick=True,
        hover=True,
        smooth=True,
        pinch_tilt_deg=80,
        grasp_z_m=0.092,
        clamp_frac=0.03,
    )
    for k in ("lift", "transfer"):
        assert np.linalg.norm(traj.samples[ends[k]].dq_right) > 0.005
    start = traj.samples[ends["hover"]]
    pose = kin.forward_kinematics("right", start.q_right)
    assert start.gripper_right == pytest.approx(0.03)
    assert pose.position[2] == pytest.approx(0.428, abs=1e-5)
    obs = Observation(np.array([-3.707, 2.023, 24.303]), np.array([-0.842, 7.806]), 25, 1)
    goal = correction(pose, obs, np.array([275.0, -46.0, 306.0]), 0.0, smooth=True)
    delta = (goal.position - pose.position) * 1000
    # Replay Tier 1's observed rotational tip response, independent of translation.
    np.testing.assert_allclose(obs.bottom[:2] + delta[:2] + [8.21, 1.12], [0, 0], atol=0.85)
    low = r.PoseSE3(pose.position + np.array([0.002, -0.001, -0.082]), pose.rotation)
    descent = r.insertion_stroke(kin, start, low, 0.03, 0.5, lead_in=True)
    for p in descent.samples:
        xyz = kin.forward_kinematics("right", p.q_right).position
        if xyz[2] < pose.position[2] - 0.012:
            np.testing.assert_allclose(xyz[:2], low.position[:2], atol=0.000005)
    with pytest.raises(ValueError, match="lead-in"):
        r.insertion_stroke(kin, start, pose, 0.03, 0.50, lead_in=True)


def test_smooth_extract_is_vertical_through_bore():
    kin = r.OpenArmKinematics()
    src = d.Pose(0.275, -0.046, 0.254)
    traj, ends = r.plan(
        src,
        r.SMOOTH_DROP,
        hover=True,
        extract=True,
        smooth=True,
        azimuth_deg=22,
        pinch_tilt_deg=80,
        grasp_z_m=0.094,
    )
    for p in traj.samples[ends["clamp"] : ends["lift"]]:
        xyz = kin.forward_kinematics("right", p.q_right).position
        if xyz[2] < 0.415:
            np.testing.assert_allclose(xyz[:2], src.xyz[:2], atol=0.00001)


def test_smooth_desk_occlusion_replay():
    import json

    from PIL import Image

    from openarm_runtime.control.tube_alignment import TubeFitter

    path = d.ROOT / "scans/task1_smooth_v1"
    if not (path / "rest_agent.png").exists():
        pytest.skip("Requires Smooth v1 extraction snapshots")
    scene = json.loads((path / "check.log").read_text().split("Verifying ")[1].splitlines()[0])[
        "scene"
    ]
    rack = d.Pose(**scene["rack"])
    hole = d.hole_centers(rack)[0] * 1000 + np.array([-3.462, 0.257, 0])

    def view(prefix):
        return {k: np.asarray(Image.open(path / f"{prefix}_{k}.png")) for k in d.ROLES}

    images = view("desk")
    fit = TubeFitter(
        json.loads((path / "parked/role_factory_calibration.json").read_text()), hole, [images]
    )
    legacy_drop = d.Pose(0.255, -0.210)
    seed = [*(legacy_drop.xyz * 1000 - hole), 0, 0, 25]
    assert np.linalg.norm(fit.fit(images, seed).tilt) > 6
    edges = fit.visible_desk_edges(images, seed)
    assert np.all(edges.any(axis=1))
    assert not edges.all()
    obs = fit.fit(images, seed, visible=edges)
    assert 1 < np.linalg.norm(obs.tilt) < 4
    rest = fit.fit(view("rest"), seed)
    assert np.linalg.norm(rest.tilt) < 4
    assert np.linalg.norm(obs.bottom - rest.bottom) < 1.5
    pose = desk_pose(fit, [images, view("post")], legacy_drop, mask_arm=True)
    np.testing.assert_allclose(pose.xyz * 1000, [249, -211, 248], atol=1.5)


def test_insert_only_requires_fresh_parked_desk_layout(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from openarm_runtime.control import depth_scene as depth
    from openarm_runtime.control import tube_roundtrip as trip

    cfg = SimpleNamespace(system=None)
    rack = d.Pose(0.271, 0.014, 0.248, 1.52)
    full = d.Scene(
        rack,
        (0.12,) * 3,
        tuple(
            d.Tube(d.Pose(*xy[:2], 0.254), color, i)
            for i, (xy, color) in enumerate(
                zip(d.hole_centers(rack), ["red", "yellow", "white"], strict=True), 1
            )
        ),
    )
    desk = on_desk(full, 0, r.SMOOTH_DROP)
    capture = Mock(return_value={})
    monkeypatch.setattr(r, "capture_with_handoff", capture)
    monkeypatch.setattr(r, "save_scan", Mock())
    monkeypatch.setattr(r, "check_recording", Mock())
    monkeypatch.setattr(depth, "fuse", Mock(return_value=np.array([[0.271, 0.014, 0.248]])))
    monkeypatch.setattr(depth, "overlay", Mock(return_value=[2.0, 6.0]))
    monkeypatch.setattr(
        depth,
        "surface",
        Mock(return_value=Mock(query=Mock(return_value=(np.array([0.002]), None)))),
    )
    monkeypatch.setattr(depth, "reconstruct", Mock(side_effect=[full, desk]))
    monkeypatch.setattr(trip, "RawCameraBridgeClient", MagicMock())
    monkeypatch.setattr(trip, "capture", Mock(return_value={}))
    monkeypatch.setattr(trip, "TubeFitter", Mock())
    monkeypatch.setattr(trip, "desk_pose", Mock(return_value=r.SMOOTH_DROP))
    verified = SimpleNamespace(request={"hover": True})
    check = Mock(return_value=verified)
    monkeypatch.setattr(trip.Transfer, "checked", check)
    scan = tmp_path / "parked"
    scan.mkdir()
    calibration = scan / "role_factory_calibration.json"
    calibration.write_text("{}")

    def preflight():
        return trip.RoundTrip.preflight(
            cfg, tmp_path, calibration, 65, 0.102, smooth=True, insert_only=True
        )

    with pytest.raises(ValueError, match="empty bore"):
        preflight()
    assert not check.called
    result = preflight()
    assert result.first is None
    assert result.second is verified
    assert check.call_count == 1
    assert capture.call_count == 2
    assert result.angles["grasp_z_m"] == 0.092
    assert result.angles["clamp_frac"] == 0.03
