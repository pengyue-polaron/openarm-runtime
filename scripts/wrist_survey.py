"""Stationary right-hand ChArUco captures over the cleared work surface."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from openarm_runtime.camera_ipc import RawCameraBridgeClient
from openarm_runtime.collection.configuration import load_collection_config
from openarm_runtime.control.real2sim_runner import PINCH
from openarm_runtime.control.skill_client import SkillClient
from openarm_runtime.control.skill_server import build_skill_service

BOARD_NAMES = ("paper_5x7", "dfoptix_12x9")


def make_board(square_mm=None, *, preset="paper_5x7"):
    if preset == "dfoptix_12x9":
        if square_mm not in (None, 15.0):
            raise ValueError("DFOPTIX CC200-15-11.25 has fixed 15 mm pitch")
        return cv2.aruco.CharucoBoard(
            (12, 9),
            0.015,
            0.01125,
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100),
            np.arange(54, dtype=np.int32),
        )
    if preset != "paper_5x7":
        raise ValueError(f"Unknown board {preset}")
    if square_mm is None:
        square_mm = 20.0
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("square_mm must be finite and positive")
    pitch = square_mm / 1000
    return cv2.aruco.CharucoBoard(
        (5, 7),
        pitch,
        0.6 * pitch,
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        np.arange(17, 34, dtype=np.int32),
    )


def poses(center):
    wrist = Rotation.from_quat(np.roll(PINCH, -1))
    for t in [None, *np.arange(20) * np.pi / 10, None]:
        a, b, c, d = (
            (0, 0, 0, 0) if t is None else (np.sin(t), np.cos(t), np.sin(2 * t), np.cos(3 * t))
        )
        rot = (
            Rotation.from_euler("z", 17 + 9 * a, degrees=True)
            * wrist
            * Rotation.from_euler("yz", [-6 + 6 * b, 11 * c], degrees=True)
        )
        pos = np.add(center, [0.022 * a, -0.020 * a, 0.016 * d])
        yield {
            "side": "right",
            "position": pos.tolist(),
            "quat_wxyz": np.roll(rot.as_quat(), 1).tolist(),
            "speed_scale": 0.45,
        }


def check_path(kin, tr, planner="direct"):
    if not tr.success or tr.planner_used != planner or not tr.samples:
        raise ValueError((tr.reason, tr.detail, tr.planner_used))
    q = np.array([s.q_right for s in tr.samples])
    z = min(kin.forward_kinematics("right", v).position[2] for v in q)
    if not np.isfinite(q).all() or not z >= 0.38 or np.max(abs(q[:, 6])) > np.deg2rad(45):
        raise ValueError(f"Unsafe survey path: z={z}, J7={np.rad2deg(q[:, 6]).min()}")
    return q, z


def preview(sequence, service):
    kin = service.kinematics
    client = SkillClient(service)
    paths, targets, rotations = [], [], []
    for i, params in enumerate(sequence):
        if i == len(sequence) - 1:
            # Repeat the initial joint configuration, including the redundant DOF.
            st = service.backend.get_state()
            tr = service.planner.plan_joint_move(
                "right", st.q_left, st.q_right, targets[0], speed_scale=0.45, use_rrt=False
            )
        else:
            tr, _ = service.plan_move_eef(params)
        paths.append(check_path(kin, tr))
        q = paths[-1][0][-1]
        targets.append(q)
        rotations.append(kin.forward_kinematics_all("right", q)["xarm_right_hand"].rotation)
        client.call("move_joints", side="right", q_rad=q.tolist(), speed_scale=0.45)

    st = service.backend.get_state()
    direct = service.planner.plan_joint_move(
        "right", st.q_left, st.q_right, kin.ready_rad["right"], speed_scale=0.45, use_rrt=False
    )
    check_path(kin, direct)
    home = service.planner.plan_calibrated_homing(
        st.q_left,
        st.q_right,
        gripper_left=st.gripper_left,
        gripper_right=st.gripper_right,
        speed_scale=0.45,
    )
    paths.append(check_path(kin, home, "calibrated_homing"))
    client.call("go_ready", speed_scale=0.45)
    rel = Rotation.from_matrix(rotations[0].T @ np.array(rotations)).as_rotvec()
    sv = np.linalg.svd(rel, compute_uv=False)
    if sv[1] < 0.25:
        raise ValueError(f"Poor rotational diversity: {sv}")
    deg = np.rad2deg(np.vstack([q for q, _ in paths]))
    print(f"{len(targets)} direct + direct return and go_ready checked; {len(deg)} samples")
    print("first", np.rad2deg(targets[0]).round(2), "rotation SVD", sv.round(4))
    print("min", deg.min(0).round(2), "max", deg.max(0).round(2), "z_min", min(z for _, z in paths))
    return targets


def capture(client, bridge, kin, directory, index, detector, preset):
    time.sleep(0.35)
    client.state()
    positions = []
    state_ns = -1
    for _ in range(4):
        frame = bridge.capture(timeout_s=0.5)["wrist_right"]
        stamp = frame.metadata.monotonic_ns
        if not 0 <= time.monotonic_ns() - stamp < 150_000_000:
            raise RuntimeError("Stale wrist image")
        pair = client.call("command_sample", target_ns=stamp)
        right_ns = pair["right_state_ns"]
        if right_ns is None or right_ns <= state_ns or abs(right_ns - stamp) > 30_000_000:
            raise RuntimeError("Stale feedback")
        state_ns = right_ns
        positions.append(pair["state_rad"][8:15])
        time.sleep(0.04)
    if np.max(np.ptp(positions, axis=0)) > 0.006:
        raise RuntimeError("Arm not settled")
    q = np.asarray(positions[-1])
    if not np.isfinite(positions).all() or abs(q[6]) > np.deg2rad(45):
        raise RuntimeError("Invalid measured joints or J7 out of survey range")
    hand = kin.forward_kinematics_all("right", q)["xarm_right_hand"].as_matrix()
    raw = frame.image
    _corners, ids, _, _ = detector.detectBoard(
        cv2.resize(
            cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC
        )
    )
    count = 0 if ids is None else len(ids)
    stem = directory / f"{index:03d}"
    if not cv2.imwrite(str(stem.with_suffix(".png")), cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)):
        raise RuntimeError("Failed to write image")
    stem.with_suffix(".json").write_text(
        json.dumps(
            {
                "T_base_hand": hand.tolist(),
                "q": q.tolist(),
                "q_cmd": pair["action_rad"][8:15],
                "board": preset,
                "image_ns": stamp,
                "state_ns": state_ns,
                "fk_frame": "xarm_right_hand",
                "corners": count,
            }
        )
    )
    print(index, count, "corners", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", choices=BOARD_NAMES, default="paper_5x7")
    parser.add_argument("--center", type=float, nargs=3, default=[0.250, -0.100, 0.448])
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    sequence = list(poses(args.center))
    service = build_skill_service("dryrun")
    try:
        targets = preview(sequence, service)
        if args.capture:
            survey(args, targets, service)
    finally:
        service.close()


def survey(args, targets, service):
    cfg = load_collection_config(Path("configs/collection/real2sim_5cam.toml"))
    board = make_board(preset=args.board)
    directory = args.capture
    intr = json.loads(
        (Path.home() / "scans/table_20261215/role_factory_calibration.json").read_text()
    )["wrist_right"]["color_intrinsics"]
    cp = cv2.aruco.CharucoParameters()
    cp.cameraMatrix = np.array(
        [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], float
    )
    # Detect small markers at 3x. Resize maps pixel centers to 3*(u + .5) - .5.
    cp.cameraMatrix = np.array([[3, 0, 1], [0, 3, 1], [0, 0, 1]]) @ cp.cameraMatrix
    cp.distCoeffs = np.array(intr["coeffs"], float)
    detector = cv2.aruco.CharucoDetector(board, cp)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "intrinsics.json").write_text(json.dumps(intr))
    client = SkillClient()
    with RawCameraBridgeClient(cfg.system) as bridge:
        frame = bridge.capture(timeout_s=0.5)["wrist_right"]
        if frame.image.shape[:2] != (intr["height"], intr["width"]):
            raise RuntimeError("Wrist frame/intrinsics size mismatch")
        if client.state()["backend"] != "real":
            raise RuntimeError("No real controller")
        for i, q in enumerate(targets):
            st = client.state()
            plan = service.planner.plan_joint_move(
                "right",
                st["left"]["q_rad"],
                st["right"]["q_rad"],
                q,
                speed_scale=0.45,
                use_rrt=False,
            )
            check_path(service.kinematics, plan)
            if np.max(abs(q - st["right"]["q_rad"])) > 0.003:
                client.call("move_joints", side="right", q_rad=q.tolist(), speed_scale=0.45)
            n = capture(client, bridge, service.kinematics, directory, i, detector, args.board)
            if i == 0 and args.first:
                return
            if i == 0 and n < (20 if args.board == "dfoptix_12x9" else 12):
                raise RuntimeError("Insufficient first-station corners")
        st = client.state()
        home = service.planner.plan_calibrated_homing(
            st["left"]["q_rad"],
            st["right"]["q_rad"],
            speed_scale=0.45,
            gripper_left=st["left"]["gripper_open_frac"],
            gripper_right=st["right"]["gripper_open_frac"],
        )
        check_path(service.kinematics, home, "calibrated_homing")
        client.call("go_ready", speed_scale=0.45)
        print("Ready", client.state()["right"]["q_deg"], flush=True)


if __name__ == "__main__":
    main()
