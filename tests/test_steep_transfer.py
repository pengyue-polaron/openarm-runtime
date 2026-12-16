from dataclasses import asdict

import numpy as np
import pytest

from openarm_runtime.control import depth_scene as d
from openarm_runtime.control import steep_transfer as st
from openarm_runtime.control.openarm_model import PoseSE3
from openarm_runtime.control.precision_hover import adjust, aligned, axis_error
from openarm_runtime.control.skill_server import _verify_transfer
from openarm_runtime.control.tube_alignment import Observation


def obs(x, y, z, roll, pitch):
    return Observation(np.array([x, y, z]), np.array([roll, pitch]), 0, 1)


def test_low_gate_and_whole_bore():
    assert not aligned("red", obs(0, 0, 17.623, 0, 0))
    v2 = obs(0.745, 0.052, 17.623, -0.335, 1.13)
    assert axis_error(v2) == pytest.approx(1.806, abs=0.003)
    assert not aligned("red", obs(0.49, 0, 5, 0, 0.59))
    assert aligned("red", obs(0.49, 0, 5, 0, -0.59))
    assert not aligned("yellow", obs(0.34, 0, 5, 0, 0.39))
    assert aligned("yellow", obs(0.34, 0, 5, 0, -0.39))
    assert not aligned("yellow", obs(0, 0, 5, 0, 0.401))
    assert not aligned("red", obs(0.501, 0, 5, 0, 0))


def test_steep_fk():
    pose = PoseSE3(np.array([0.270, -0.045, 0.428]), st.orientation(90))
    q = st.elbow_ik(pose, [st.swivel(pose)])[0]
    fk = st.KIN.forward_kinematics("right", q)
    np.testing.assert_allclose(fk.as_matrix(), pose.as_matrix(), atol=1e-8)
    np.testing.assert_allclose(fk.rotation[:, 1], [1, 0, 0], atol=1e-8)
    corrected = adjust(fk, obs(2, 1, 22.5, 0, 0), np.array([270, -45, 306]), 5)
    np.testing.assert_allclose(corrected.position, [0.268, -0.046, 0.4105], atol=1e-8)


@pytest.mark.parametrize("hole", [1, 2])
def test_server_steep_transfer(hole):
    rack = d.Pose(0.27, 0.015, 0.248, np.pi / 2)
    tubes = [
        d.Tube(d.Pose(0.27, 0.015 + (i - 2) * 0.060, 0.254, np.deg2rad(yaw)), color, i)
        for i, (color, yaw) in enumerate(
            zip(["red", "yellow", "white"], [0, 39, 46], strict=True), 1
        )
    ]
    tubes[hole - 1] = d.Tube(d.Pose(*st.SPOTS[0], yaw=np.deg2rad(75)), tubes[hole - 1].color)
    scene = d.Scene(rack, tuple(0.058 if i == hole else 0.12 for i in (1, 2, 3)), tuple(tubes))
    req = {
        "scene": asdict(scene),
        "index": hole - 1,
        "hole": hole,
        "steep": True,
        "hover": True,
        "pinch_tilt_deg": 35,
        "azimuth_deg": 75,
        "clamp_frac": 0.05,
        "grasp_z_m": 0.092,
    }
    plan = _verify_transfer(req)
    assert max(abs(s.q_right[6]) for s in plan.samples) < np.deg2rad(55)
    start = plan.samples[-1]
    pose = st.KIN.forward_kinematics("right", start.q_right)
    assert pose.position[2] == pytest.approx(0.428)
    opening = _verify_transfer(dict(req, centered=True)).samples[-1]
    assert opening.gripper_right == pytest.approx(0.9)
    assert st.KIN.forward_kinematics("right", opening.q_right).position[2] == pytest.approx(0.352)
    low = PoseSE3(pose.position - [0, 0, 0.025], pose.rotation)
    first = st.stroke(start, low, 0.05, 0.5, "adjust")
    parts = list(st.finish_path(first.samples[-1], low, 0.0563))
    assert parts[0][3].duration_s >= 1.8
    assert parts[1][1].position[2] == pytest.approx(0.3467)
    assert parts[2][3].samples[-1].gripper_right == pytest.approx(0.9)
    assert parts[3][1].position[2] == pytest.approx(0.4657)
    with pytest.raises(ValueError, match="low hover"):
        list(st.finish_path(start, pose, 0.07804))


def test_steep_wrist_replay():
    import json
    from pathlib import Path

    import cv2

    from openarm_runtime.control import wrist_center as wrist

    paths = [d.ROOT / "scans/task1_steep/raw", Path("data/recordings")]
    take = next(
        (p.parent for root in paths for p in root.glob("task1_steep_red1/*/samples.jsonl")), None
    )
    if take is None:
        pytest.skip("Original steep take unavailable")
    rows = (take / "samples.jsonl").read_text().splitlines()

    def frame(i):
        offset, size, *_ = json.loads(rows[i])["images"]["observation.images.wrist_right"]
        with (take / "frames.bin").open("rb") as f:
            f.seek(offset)
            return cv2.imdecode(np.frombuffer(f.read(size), np.uint8), 1)[:, :, ::-1]

    for i, pixels, mm in ((131, -77.5, -15.72), (158, -73, -12.775)):
        m = wrist.measure(frame(i), "red")
        assert m.offset_px == pytest.approx(pixels, abs=1)
        assert m.offset_mm == pytest.approx(mm, abs=0.2)
        assert m.shift(st.orientation(90))[0] * 1e3 == pytest.approx(0.9 * mm, abs=0.2)
    with pytest.raises(ValueError, match="handle"):
        wrist.held(frame(180), "red")


@pytest.mark.parametrize(("color", "rgb"), [("red", [165, 20, 15]), ("yellow", [255, 195, 20])])
def test_wrist_center(color, rgb):
    from openarm_runtime.control import wrist_center as wrist

    image = np.zeros((480, 640, 3), np.uint8)
    image[290:, 60:185] = image[290:, 496:595] = [0, 127, 211]
    image[295:455, 270:411] = rgb
    assert wrist.measure(image, color).offset_mm == 0
    assert wrist.held(image, color)
    assert np.linalg.norm(
        wrist.Center(100, 510, 420, 105).shift(st.orientation(75))
    ) == pytest.approx(0.018)


def test_seated_pregrasp_higher_than_jaws():
    from pathlib import Path

    import cv2

    from openarm_runtime.control import wrist_center as wrist

    path = next(
        (
            p
            for root in (d.ROOT, Path.home())
            if (p := root / "scans/task1_center/red1/extract_center0_wrist_right.png").exists()
        ),
        None,
    )
    if path is None:
        pytest.skip("Seated raw frame unavailable")
    m = wrist.measure(cv2.imread(str(path))[:, :, ::-1], "red")
    assert m.tube_px == pytest.approx(245, abs=1)
    assert m.row == pytest.approx(278, abs=1)
    delta = m.shift(st.orientation(90)) * 1000
    assert delta[0] < -12
    assert delta[1] > 11
    assert abs(delta[2]) < 1e-8
    assert np.linalg.norm(delta) == pytest.approx(18)


def test_rack_lift_and_empty_carry_replay():
    import json
    from pathlib import Path

    from PIL import Image

    from openarm_runtime.control import wrist_center as wrist
    from openarm_runtime.control.tube_alignment import TubeFitter

    take = next(
        (p for root in (d.ROOT, Path.home()) if (p := root / "scans/task1_center2/red1").is_dir()),
        None,
    )
    if take is None:
        pytest.skip("Rack lift replay unavailable")

    def views(stage):
        return {
            role: np.asarray(Image.open(take / f"extract_{stage}_{role}.png"))
            for role in (*d.ROLES, "wrist_right")
        }

    closed, after, high = map(views, ("closed", "lift25", "lift125"))
    cal = json.loads((take.parent / "parked/role_factory_calibration.json").read_text())
    rack = d.Pose(0.261383514, 0.027890887, 0.248, 1.57993558)
    red, yellow, _ = d.hole_centers(rack)
    fitter = TubeFitter(cal, red * 1000, None)
    source = d.Pose(*red[:2], 0.254)
    assert wrist.rim_gap_mm(fitter, views("depth")) < 0
    assert wrist.rim_gap_mm(fitter, views("center2")) > 0
    other = d.Tube(d.Pose(*yellow[:2], 0.254), "yellow", 2)
    assert np.median(wrist.rise_mm(fitter, source, closed, after)) == pytest.approx(18.54, abs=0.2)
    assert np.median(
        wrist.rise_mm(fitter, other.pose, closed, after, color="yellow")
    ) == pytest.approx(11.7, abs=0.2)
    with pytest.raises(wrist.RackLift):
        wrist.check_lift(fitter, source, closed, after, other)
    assert wrist.held(closed["wrist_right"], "red", closed["wrist_right"])
    for frame in (after, high):
        assert not wrist.held(frame["wrist_right"], "red", closed["wrist_right"])


def test_grasp_height_clearance():
    from openarm_runtime.control import wrist_center as wrist

    assert wrist.clearance_trim_mm(300, True) == 21
    assert wrist.clearance_trim_mm(316, True) == 5
    assert wrist.clearance_trim_mm(315, False) == 5
    assert wrist.clearance_trim_mm(323, False) == 0
    with pytest.raises(ValueError, match="Invalid fingertip"):
        wrist.clearance_trim_mm(np.nan, True)


@pytest.mark.parametrize("height", [0.108, 0.112])
def test_raised_pick(height):
    extract = height == 0.112
    seat = d.Pose(0.270, -0.045, 0.254)
    table = d.Pose(*st.SPOTS[0])
    source, dest = (seat, table) if extract else (table, seat)
    plan, ends = st.plan(source, dest, 75, height, 0.05, extract)
    depth = plan.samples[ends["grasp"]]

    def fk(s):
        return st.KIN.forward_kinematics("right", s.q_right)

    pick = fk(depth)
    assert pick.position[2] == pytest.approx(source.z + height)
    parts = list(
        st.pickup_path(
            depth,
            pick,
            fk(plan.samples[ends["transfer"]]),
            fk(plan.samples[ends["hover"]]),
            0.05,
            at_depth=True,
        )
    )
    assert parts[0][0] == "clamp"
    assert parts[1][1].position[2] == pytest.approx(pick.position[2] + 0.025)
    assert parts[2][1].position[2] == pytest.approx(pick.position[2] + 0.125)
    assert max(abs(s.q_right[6]) for s in plan.samples) < np.deg2rad(55)


def test_large_measured_drop_trim_stays_high():
    p = PoseSE3(np.array([0.25, -0.145, 0.391]), st.orientation(75))
    target = adjust(p, obs(12.332, -28.548, 33.134, -2.618, 4.670), np.array([250, -145, 248]), 20)
    assert np.linalg.norm(target.position[:2] - p.position[:2]) == pytest.approx(0.018)
    assert target.position[2] >= p.position[2]
    assert target.position[1] > p.position[1]


def test_real_split_red_handle():
    import json
    from pathlib import Path

    from PIL import Image

    from openarm_runtime.control.tube_alignment import TubeFitter

    take = next(
        (
            p
            for root in (d.ROOT, Path.home())
            if (p := root / "scans/task1_high2/red1/hover_0_agent_5.png").exists()
        ),
        None,
    )
    if take is None:
        pytest.skip("Held red tube replay unavailable")
    root = take.parent.parent

    def views(stage):
        return {k: np.asarray(Image.open(root / f"red1/{stage}_{k}.png")) for k in d.ROLES}

    req = json.loads(
        (root / "check.log").read_text().split("Verified request ")[-1].splitlines()[0]
    )
    rack = d.Pose(**req["scene"]["rack"])
    f = TubeFitter(
        json.loads((root / "parked/role_factory_calibration.json").read_text()),
        d.hole_centers(rack)[0] * 1000,
        [views("pre")],
    )
    o = f.fit(views("hover_0"), [0, 0, 30, 0, 0, 0], split_handle=True)
    assert o.residual < 2
    np.testing.assert_allclose(o.bottom, [18.03, -28.95, 33.22], atol=0.6)
    assert np.linalg.norm(o.tilt) == pytest.approx(10.92, abs=0.6)


def test_bad_hover_is_recovered_before_entry(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from openarm_runtime.control import precision_hover as ph

    ctrl = object.__new__(ph.PrecisionHover)
    ctrl.extract = False
    ctrl.config = SimpleNamespace(system=None)
    ctrl.directory = tmp_path
    ctrl.label = "hover"
    ctrl.steps = []
    ctrl.closed_wrist = None
    ctrl.color = "red"
    ctrl.guard = lambda: None
    ctrl.pickup = lambda *_: None
    ctrl.pick_views = lambda *_: {"wrist_right": None}
    ctrl.return_to_source = lambda *_: "returned"
    ctrl.fitter = SimpleNamespace(fit=lambda *_args, **_kwargs: obs(0, 0, 30, 0, 34))
    monkeypatch.setattr(ph, "RawCameraBridgeClient", lambda _: nullcontext())
    monkeypatch.setattr(ph, "snapshot", lambda *_: {})
    monkeypatch.setattr(ph.wrist, "held", lambda *_: True)
    assert ctrl.finish(None) == "returned"


def test_raised_handle_inside_open_jaws():
    from openarm_runtime.control import wrist_center as wrist

    image = np.zeros((480, 640, 3), np.uint8)
    image[284:, 80:202] = image[284:, 500:586] = [0, 127, 211]
    image[220:318, 205:303] = [185, 20, 40]
    m = wrist.measure(image, "red")
    assert m.offset_mm < -27
    assert np.linalg.norm(m.shift(st.orientation(90))) == pytest.approx(0.018)
    image[220:318] = 0
    image[220:318, 141:239] = [185, 20, 40]
    with pytest.raises(ValueError, match="Invalid wrist geometry"):
        wrist.measure(image, "red")
