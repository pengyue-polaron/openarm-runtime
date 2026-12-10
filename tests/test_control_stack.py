"""End-to-end tests for OpenArm 7-DOF IK, collision planner, GraspGen, Sim2Real twin & Agent skills."""

from __future__ import annotations

import json
import os
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from vlai_l1_runtime.control.backends import DryRunBackend, RealOap1Backend
from vlai_l1_runtime.control.calibration import (
    HandEyeCalibration,
    default_station_calibration,
    solve_eye_to_hand,
)
from vlai_l1_runtime.control.collision import Obstacle, SceneCollisionChecker
from vlai_l1_runtime.control.grasp import GraspCandidate, plan_grasp_candidates, plan_place
from vlai_l1_runtime.control.mcp_bridge import _HttpSkillProxy, handle_mcp_request
from vlai_l1_runtime.control.openarm_model import (
    OpenArmKinematics,
    axis_angle_to_matrix,
    rotation_error_world,
)
from vlai_l1_runtime.control.planner import OpenArmMotionPlanner
from vlai_l1_runtime.control.sim_twin import (
    _VL1S_MAGIC,
    DEFAULT_STATION_MJCF,
    MuJoCoSimTwin,
    OpenArmSimDaemon,
    decode_wire_packet,
    encode_vl1s_packet,
)
from vlai_l1_runtime.control.skill_server import (
    OpenArmSkillService,
    build_skill_service,
    create_skill_http_server,
)


def _has_mujoco() -> bool:
    try:
        import mujoco  # noqa: F401

        return True
    except Exception:
        return False


def test_fk_jacobian_finite_difference_and_ik() -> None:
    kin = OpenArmKinematics()
    rng = np.random.default_rng(123)
    eps = 1e-6

    for side in ("left", "right"):
        lo, hi = kin.joint_limits(side)
        for _ in range(10):
            q = rng.uniform(lo + 0.15, hi - 0.15)
            pose, jac = kin.fk_and_jacobian(side, q)
            jac_fd = np.zeros((6, 7), dtype=np.float64)
            for j in range(7):
                qp = q.copy()
                qm = q.copy()
                qp[j] += eps
                qm[j] -= eps
                pp = kin.forward_kinematics(side, qp)
                pm = kin.forward_kinematics(side, qm)
                jac_fd[:3, j] = (pp.position - pm.position) / (2.0 * eps)
                jac_fd[3:, j] = rotation_error_world(pp.rotation, pm.rotation) / (2.0 * eps)
            assert np.max(np.abs(jac - jac_fd)) < 1e-5

            # Recover target pose via 7-DOF IK (disable collision barrier for unconstrained random joint tests)
            res = kin.solve_ik(side, pose, q_init=kin.ready_rad[side], avoid_collisions=False)
            assert res.success, res
            assert res.pos_error_m < 1.5e-3
            assert res.rot_error_rad < 1.5e-2


def test_collision_desk_self_and_obstacles() -> None:
    kin = OpenArmKinematics()
    checker = SceneCollisionChecker(kinematics=kin)

    # Ready & park poses must both be collision-free
    assert not checker.check_state(kin.ready_rad["left"], kin.ready_rad["right"]).collision
    assert not checker.check_state(kin.park_rad["left"], kin.park_rad["right"]).collision

    # Pose driven straight into the desk must trigger DESK_COLLISION (disable QP barrier to test checker)
    low_pose = kin.make_topdown_pose("right", [0.35, -0.15, 0.21], yaw_rad=0.0, pitch_tilt_rad=0.25)
    ik_low = kin.solve_ik("right", low_pose, avoid_collisions=False)
    if ik_low.success:
        rep = checker.check_state(kin.ready_rad["left"], ik_low.q_rad)
        assert rep.collision
        assert rep.reason == "DESK_COLLISION"

    # Place obstacle directly on right TCP at ready pose -> OBSTACLE_COLLISION
    tcp_r = kin.forward_kinematics("right", kin.ready_rad["right"]).position
    checker.add_obstacle(Obstacle("block", "sphere", tuple(tcp_r), (0.04, 0.0, 0.0)))
    rep_obs = checker.check_state(kin.ready_rad["left"], kin.ready_rad["right"])
    assert rep_obs.collision
    assert rep_obs.reason == "OBSTACLE_COLLISION"
    assert rep_obs.hit_obstacle_id == "block"


def test_planner_direct_cartesian_rrt_and_already_parked_homing() -> None:
    kin = OpenArmKinematics()
    checker = SceneCollisionChecker(kinematics=kin)
    planner = OpenArmMotionPlanner(kinematics=kin, checker=checker)
    ql, qr = kin.ready_rad["left"], kin.ready_rad["right"]

    # Direct EEF move
    p1 = kin.make_topdown_pose("right", [0.35, -0.15, 0.31], yaw_rad=0.0, pitch_tilt_rad=0.25)
    plan1 = planner.plan_move_eef("right", ql, qr, p1)
    assert plan1.success
    assert plan1.planner_used == "direct"
    assert len(plan1.samples) > 10

    # Linear Cartesian vertical lift from p1 up 6 cm
    q1_r = plan1.samples[-1].q_right
    p2 = kin.make_topdown_pose("right", [0.35, -0.15, 0.37], yaw_rad=0.0, pitch_tilt_rad=0.25)
    plan_lin = planner.plan_move_eef("right", ql, q1_r, p2, linear=True)
    assert plan_lin.success
    assert plan_lin.planner_used == "cartesian"

    # Calling go_park when already parked must NOT sweep through the desk
    park_again = planner.plan_calibrated_homing(
        kin.park_rad["left"], kin.park_rad["right"], to_park=True
    )
    assert park_again.success
    assert park_again.min_desk_clearance_m >= checker.station.safety_margin_m

    # Tall obstacle wall blocking direct sweep -> forces RRT-Connect
    checker.add_obstacle(Obstacle("wall", "box", (0.38, -0.11, 0.42), (0.08, 0.02, 0.16)))
    p3 = kin.make_topdown_pose("right", [0.35, 0.0, 0.36], yaw_rad=0.0, pitch_tilt_rad=0.25)
    plan_rrt = planner.plan_move_eef("right", ql, qr, p3)
    assert plan_rrt.success
    assert plan_rrt.planner_used == "rrt_connect"
    assert plan_rrt.min_obstacle_clearance_m >= checker.station.safety_margin_m - 1e-3


def test_graspgen_batch_ranking_and_place_pipeline() -> None:
    kin = OpenArmKinematics()
    planner = OpenArmMotionPlanner(kinematics=kin)
    ql, qr = kin.ready_rad["left"], kin.ready_rad["right"]
    ref_pose = kin.make_topdown_pose("right", [0.35, -0.15, 0.31], yaw_rad=0.0, pitch_tilt_rad=0.25)
    quat = tuple(float(v) for v in ref_pose.quat_wxyz)

    candidates = [
        GraspCandidate((0.95, -0.10, 0.30), quat, 0.05, score=0.99, candidate_id="unreachable"),
        GraspCandidate((0.35, -0.15, 0.16), quat, 0.05, score=0.95, candidate_id="desk_hit"),
        GraspCandidate((0.36, -0.19, 0.31), quat, 0.05, score=0.70, candidate_id="ok_low"),
        GraspCandidate((0.35, -0.14, 0.31), quat, 0.05, score=0.88, candidate_id="ok_best"),
    ]
    gplan = plan_grasp_candidates(planner, "right", ql, qr, candidates)
    assert gplan.success
    assert gplan.selected_candidate_id == "ok_best"
    phase_names = [p.name for p in gplan.phases]
    assert phase_names[-4:] == [
        "approach_pregrasp",
        "descend_to_grasp",
        "close_gripper",
        "lift_object",
    ]

    last = gplan.phases[-1].trajectory.samples[-1]
    place_pose = kin.make_topdown_pose(
        "right", [0.35, -0.22, 0.31], yaw_rad=0.0, pitch_tilt_rad=0.25
    )
    pplan = plan_place(planner, "right", last.q_left, last.q_right, place_pose)
    assert pplan.success
    assert [p.name for p in pplan.phases] == [
        "approach_preplace",
        "descend_to_place",
        "open_gripper",
        "retreat_up",
    ]


def test_hand_eye_calibration_and_opencv_solver(tmp_path: Path) -> None:
    cal = default_station_calibration()
    out = tmp_path / "hand_eye.json"
    cal.save(out)
    loaded = HandEyeCalibration.load(out)
    assert set(loaded.cameras) == {"agent", "wrist_left", "wrist_right"}

    # Center ray of agent camera should project onto the bimanual tabletop workspace
    pt = loaded.pixel_depth_to_base("agent", 320.0, 240.0, 0.65)
    assert 0.25 < pt[0] < 0.45
    assert abs(pt[1]) < 0.05
    assert 0.25 < pt[2] < 0.45

    # Camera-frame top-down target must stay pointing downward in base frame
    svc = OpenArmSkillService(DryRunBackend(), calibration=loaded)
    try:
        _, plan_out = svc.plan_move_eef(
            {"side": "right", "position": [-0.12, 0.05, 0.62], "frame": "agent"}
        )
        q_wxyz = plan_out["target_pose_base"]["quat_wxyz"]
        # Rotate +Z by target quat: Z component must point downward (< -0.8)
        _w, x, y, _z = q_wxyz
        tcp_z_world_z = 1.0 - 2.0 * (x * x + y * y)
        assert tcp_z_world_z < -0.8
    finally:
        svc.close()

    # Synthetic eye-to-hand calibration recovery via cv2.calibrateHandEye
    try:
        import cv2  # noqa: F401
    except Exception:
        pytest.skip("cv2 not installed")

    t_bc_true = cal.t_base_camera("agent")
    t_cb_true = np.linalg.inv(t_bc_true)
    t_ee_target = np.eye(4, dtype=np.float64)
    t_ee_target[:3, 3] = [0.02, -0.01, 0.05]

    rng = np.random.default_rng(19)
    t_be_list = []
    t_ct_list = []
    for _ in range(12):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rot = axis_angle_to_matrix(axis, float(rng.uniform(-1.1, 1.1)))
        t_be = np.eye(4, dtype=np.float64)
        t_be[:3, :3] = rot
        t_be[:3, 3] = rng.uniform([0.25, -0.25, 0.30], [0.45, 0.25, 0.55])
        t_ct = t_cb_true @ t_be @ t_ee_target
        t_be_list.append(t_be)
        t_ct_list.append(t_ct)

    est = solve_eye_to_hand(t_be_list, t_ct_list)
    assert float(np.linalg.norm(est.position - t_bc_true[:3, 3])) < 1e-4
    assert float(np.linalg.norm(rotation_error_world(t_bc_true[:3, :3], est.rotation))) < 1e-4


def test_real_backend_guards_and_ft_contact_stop(tmp_path: Path) -> None:
    kin = OpenArmKinematics()
    planner = OpenArmMotionPlanner(kinematics=kin)
    p_sock = tmp_path / "oap1.sock"
    v_sock = tmp_path / "vl1s.sock"
    rx_oap1 = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    rx_oap1.bind(str(p_sock))
    rx_oap1.setblocking(False)

    calls = {"n": 0}

    def fake_ft() -> tuple[float, float, float]:
        calls["n"] += 1
        return (0.0, 0.0, 12.0 if calls["n"] >= 3 else 0.5)

    backend = RealOap1Backend(
        kin,
        policy_socket=p_sock,
        vl1s_socket=v_sock,
        ft_reader=fake_ft,
        fresh_timeout_s=1.0,
    )
    try:
        traj = planner.plan_joint_move(
            "right",
            kin.ready_rad["left"],
            kin.ready_rad["right"],
            kin.ready_rad["right"] + np.deg2rad([0, 0, 0, -4, 0, 0, 0]),
        )
        assert traj.success
        # Without fresh VL1S telemetry, RealOap1Backend must refuse blind motion
        res_blind = backend.execute_trajectory(traj, threading.Event())
        assert not res_blind.ok
        assert res_blind.reason == "NOT_LIVE"

        # Inject fresh left+right VL1S telemetry
        tx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        q8_l = [*list(kin.ready_rad["left"]), kin.gripper_open_frac_to_j8_rad("left", 0.5)]
        q8_r = [*list(kin.ready_rad["right"]), kin.gripper_open_frac_to_j8_rad("right", 0.5)]
        tx.sendto(encode_vl1s_packet("left", 1, q8_l, q8_l), str(v_sock))
        tx.sendto(encode_vl1s_packet("right", 1, q8_r, q8_r), str(v_sock))
        tx.close()
        time.sleep(0.08)

        # Now FT contact guard must halt trajectory cleanly when |F| >= 5.0 N
        res_ft = backend.execute_trajectory(traj, threading.Event(), stop_on_contact_n=5.0)
        assert not res_ft.ok
        assert res_ft.reason == "CONTACT_STOP"
        assert res_ft.contact_force_n is not None
        assert res_ft.contact_force_n >= 5.0

        # Missing ft_reader must fail closed when stop_on_contact_n is requested
        backend._ft_reader = None
        res_no_ft = backend.execute_trajectory(traj, threading.Event(), stop_on_contact_n=5.0)
        assert not res_no_ft.ok
        assert res_no_ft.reason == "FT_UNAVAILABLE"
    finally:
        backend.close()
        rx_oap1.close()


def test_skill_http_and_mcp_bridge_dryrun() -> None:
    service = OpenArmSkillService(DryRunBackend())
    server = create_skill_http_server(service, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        proxy = _HttpSkillProxy(f"http://127.0.0.1:{port}")
        init = handle_mcp_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize"}, proxy.dispatch
        )
        assert init is not None
        assert "tools" in init["result"]["capabilities"]

        tlist = handle_mcp_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, proxy.dispatch
        )
        assert tlist is not None
        assert len(tlist["result"]["tools"]) == 13

        # Add obstacle via MCP, plan & execute grasp
        r_obs = handle_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "robot_manage_obstacles",
                    "arguments": {
                        "action": "add",
                        "id": "cup",
                        "kind": "cylinder",
                        "position": [0.35, -0.15, 0.28],
                        "size": [0.03, 0.04],
                    },
                },
            },
            proxy.dispatch,
        )
        assert r_obs is not None
        assert not r_obs["result"]["isError"]

        r_grasp = handle_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "robot_execute_grasp",
                    "arguments": {
                        "side": "right",
                        "position": [0.35, -0.15, 0.31],
                        "target_obstacle_id": "cup",
                    },
                },
            },
            proxy.dispatch,
        )
        assert r_grasp is not None
        payload = json.loads(r_grasp["result"]["content"][0]["text"])
        assert payload["ok"] is True

        with urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True
    finally:
        server.shutdown()
        server.server_close()
        service.close()


@pytest.mark.skipif(not _has_mujoco(), reason="mujoco not installed")
def test_mujoco_sim_twin_multithread_render_oap1_and_skill_execution(tmp_path: Path) -> None:
    kin = OpenArmKinematics()
    assert DEFAULT_STATION_MJCF.is_file()
    twin = MuJoCoSimTwin(kinematics=kin, start_ready=True)
    try:
        st = twin.get_state()
        assert len(st["contacts"]) == 0
        for side in ("left", "right"):
            fk = kin.forward_kinematics(side, st[side]["q_rad"])
            assert float(np.linalg.norm(fk.position - st[side]["tcp"].position)) < 1e-5

        # Verify zero-drift 150 Hz sim clock
        t0 = twin.data.time
        for _ in range(150):
            twin.step(1.0 / 150.0)
        assert abs((twin.data.time - t0) - 1.0) < 0.01

        # Verify multi-threaded offscreen rendering never hits EGL_BAD_ACCESS
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(twin.render_camera, cam, width=160, height=120)
                for cam in ("overview", "agent", "wrist_right")
            ]
            for f in futs:
                frame = f.result(timeout=10.0)
                assert frame.shape == (120, 160, 3)
    finally:
        twin.close()

    # OAP1 -> OpenArmSimDaemon -> VL1S loopback
    p_sock = tmp_path / "sim-oap1.sock"
    v_sock = tmp_path / "sim-vl1s.sock"
    rx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    rx.bind(str(v_sock))
    rx.settimeout(2.0)

    daemon = OpenArmSimDaemon(
        mode="sim",
        policy_socket=p_sock,
        vl1s_socket=v_sock,
        web_vl1s_socket=tmp_path / "unused.sock",
    )
    th = threading.Thread(target=daemon.serve_forever, daemon=True)
    th.start()
    try:
        time.sleep(0.15)
        tx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        q8 = [*list(kin.ready_rad["left"]), kin.gripper_open_frac_to_j8_rad("left", 0.75)]
        pkt = struct.pack(
            "<4sHBBQQ8d8d", b"OAP1", 1, 0, 0, 1, time.monotonic_ns(), *q8, *([0.0] * 8)
        )
        tx.sendto(pkt, str(p_sock))
        tx.close()

        got = None
        for _ in range(25):
            dec = decode_wire_packet(rx.recv(512), _VL1S_MAGIC)
            if dec and dec[0] == "left":
                got = dec
                break
        assert got is not None
    finally:
        daemon.stop()
        th.join(timeout=2.0)
        rx.close()

    # End-to-end SkillService with MuJoCoSimBackend (bimanual mink IK + grasp + park + double-park)
    svc = build_skill_service("sim", realtime_sim=False)
    try:
        st0 = svc.get_state()
        assert st0["ik_backend"] == "mink_qp"

        bi = svc.move_bimanual_eef(
            {
                "left": {"position": [0.35, 0.12, 0.35], "yaw_rad": 0.1},
                "right": {"position": [0.35, -0.12, 0.35], "yaw_rad": -0.1},
            }
        )
        assert bi["ok"] is True
        assert bi["state"]["clearance"]["collision"] is False

        res = svc.execute_grasp({"side": "right", "position": [0.35, -0.15, 0.31]})
        assert res["ok"] is True
        park1 = svc.go_park()
        assert park1["ok"] is True
        assert park1["state"]["clearance"]["collision"] is False
        assert len(park1["state"]["contacts"]) == 0
        # Test graceful Lift->Ready->Fold->Roll->Park from a low tabletop pose directly
        low_l = kin.make_topdown_pose("left", [0.35, 0.14, 0.31], yaw_rad=0.1, pitch_tilt_rad=0.25)
        low_r = kin.make_topdown_pose(
            "right", [0.35, -0.14, 0.31], yaw_rad=-0.1, pitch_tilt_rad=0.25
        )
        ik_l = kin.solve_ik("left", low_l, avoid_collisions=False)
        ik_r = kin.solve_ik("right", low_r, avoid_collisions=False)
        assert ik_l.success
        assert ik_r.success
        svc.backend.twin.set_bimanual_state(ik_l.q_rad, ik_r.q_rad, 0.5, 0.5)
        park_from_low = svc.go_park()
        assert park_from_low["ok"] is True
        assert len(park_from_low["state"]["contacts"]) == 0
        # Double-park when already hanging behind desk stays collision-free
        park2 = svc.go_park()
        assert park2["ok"] is True
        assert len(park2["state"]["contacts"]) == 0
    finally:
        svc.close()
