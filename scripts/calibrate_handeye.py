#!/usr/bin/env python3
"""Automated ChArUco Eye-to-Hand calibration for Agent D455 -> OpenArm Base.

1) Generate printable A4 300-DPI ChArUco board:
     .venv/bin/python scripts/calibrate_handeye.py --generate-board /tmp/charuco_a4.png
2) Mount/grip the printed board rigidly in left or right gripper, start `control-real`, and run:
     .venv/bin/python scripts/calibrate_handeye.py --calibrate --side right
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from vlai_l1_runtime.control.agent_rgbd import DEFAULT_D455_INTRINSICS, capture_agent_rgbd
from vlai_l1_runtime.control.calibration import (
    CameraExtrinsics,
    CameraIntrinsics,
    HandEyeCalibration,
    solve_eye_to_hand,
)
from vlai_l1_runtime.control.openarm_model import OpenArmKinematics

SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LEN_M = 0.030
MARKER_LEN_M = 0.022
DICT_ID = cv2.aruco.DICT_5X5_100


def _make_board():
    aruco_dict = cv2.aruco.getPredefinedDictionary(DICT_ID)
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LEN_M, MARKER_LEN_M, aruco_dict)
    return aruco_dict, board


def generate_board_png(out_path: Path) -> None:
    _, board = _make_board()
    # A4 portrait at 300 DPI ~ 2480 x 3508; board is 150 mm x 210 mm -> 1772 x 2480 px
    img = board.generateImage((1772, 2480), marginSize=80, borderBits=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    print(f"[OK] Saved printable ChArUco board ({SQUARES_X}x{SQUARES_Y}, square={SQUARE_LEN_M*1000:.0f}mm) -> {out_path}")


def _http_json(url: str, payload: dict | None = None) -> dict:
    if payload is None:
        with urllib.request.urlopen(url, timeout=10.0) as r:
            return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as r:
        return json.loads(r.read().decode("utf-8"))


def run_calibration(side: str, serial: str, skill_url: str, out_json: Path) -> None:
    aruco_dict, board = _make_board()
    detector = cv2.aruco.CharucoDetector(board)
    kin = OpenArmKinematics()

    # 16 diverse, desk-safe tabletop orientations around Ready pose
    sgn = -1.0 if side == "left" else 1.0
    sweep_deg = [
        [0, sgn * 18, 0, 86, 0, 0, 0],
        [sgn * 12, sgn * 22, -sgn * 8, 78, sgn * 15, 10, -sgn * 15],
        [-sgn * 10, sgn * 24, sgn * 10, 82, -sgn * 18, -12, sgn * 18],
        [sgn * 15, sgn * 28, -sgn * 12, 95, sgn * 25, 18, -sgn * 20],
        [-sgn * 14, sgn * 26, sgn * 12, 92, -sgn * 25, 15, sgn * 22],
        [sgn * 6, sgn * 20, sgn * 15, 72, sgn * 30, -15, -sgn * 25],
        [-sgn * 8, sgn * 20, -sgn * 15, 74, -sgn * 30, 20, sgn * 25],
        [sgn * 18, sgn * 30, 0, 100, 0, 22, -sgn * 30],
        [-sgn * 16, sgn * 30, 0, 100, 0, -18, sgn * 30],
        [sgn * 10, sgn * 16, -sgn * 10, 68, sgn * 20, 15, 0],
        [-sgn * 10, sgn * 16, sgn * 10, 68, -sgn * 20, -10, 0],
        [0, sgn * 32, sgn * 14, 96, sgn * 22, -16, -sgn * 18],
    ]

    K = np.array(
        [
            [DEFAULT_D455_INTRINSICS["fx"], 0.0, DEFAULT_D455_INTRINSICS["cx"]],
            [0.0, DEFAULT_D455_INTRINSICS["fy"], DEFAULT_D455_INTRINSICS["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.zeros(5, dtype=np.float64)

    t_base_ee_list: list[np.ndarray] = []
    t_cam_target_list: list[np.ndarray] = []

    for idx, q_deg in enumerate(sweep_deg):
        res = _http_json(f"{skill_url}/api/skill/move_joints", {"side": side, "q_deg": q_deg, "speed_scale": 0.65})
        if not res.get("ok"):
            print(f"[SKIP] pose {idx}: {res.get("reason")}")
            continue
        time.sleep(0.35)
        st = _http_json(f"{skill_url}/api/state")
        q_rad = st[side]["q_rad"]
        frame = capture_agent_rgbd(serial=serial, with_rgb=True)
        if frame.rgb is None:
            print(f"[SKIP] pose {idx}: no RGB")
            continue
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        c_corners, c_ids, _, _ = detector.detectBoard(gray)
        if c_ids is None or len(c_ids) < 6:
            print(f"[SKIP] pose {idx}: only {0 if c_ids is None else len(c_ids)} ChArUco corners detected")
            continue
        obj_pts, img_pts = board.matchImagePoints(c_corners, c_ids)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)
        if not ok:
            continue
        R_ct, _ = cv2.Rodrigues(rvec)
        T_ct = np.eye(4, dtype=np.float64)
        T_ct[:3, :3] = R_ct
        T_ct[:3, 3] = tvec.reshape(3)
        T_be = kin.forward_kinematics(side, q_rad).as_matrix()
        t_base_ee_list.append(T_be)
        t_cam_target_list.append(T_ct)
        print(f"[OK] pose {idx}: {len(c_ids)} corners, board_z={tvec[2,0]:.3f}m")

    if len(t_base_ee_list) < 5:
        raise SystemExit(f"Only {len(t_base_ee_list)} valid ChArUco detections (need >= 5). Ensure board faces agent D455.")

    pose_bc = solve_eye_to_hand(t_base_ee_list, t_cam_target_list)
    cal = HandEyeCalibration.load(out_json) if out_json.exists() else HandEyeCalibration(cameras={})
    cal.cameras["agent"] = CameraExtrinsics(
        role="agent",
        parent_frame="base",
        position=tuple(float(v) for v in pose_bc.position),
        quat_wxyz=tuple(float(v) for v in pose_bc.quat_wxyz),
        intrinsics=CameraIntrinsics(
            fx=DEFAULT_D455_INTRINSICS["fx"],
            fy=DEFAULT_D455_INTRINSICS["fy"],
            cx=DEFAULT_D455_INTRINSICS["cx"],
            cy=DEFAULT_D455_INTRINSICS["cy"],
            width=640,
            height=480,
        ),
        calibrated=True,
    )
    cal.save(out_json)
    print(f"[DONE] Saved calibrated agent eye-to-hand extrinsic -> {out_json}")
    print(f"       T_base_agent pos={[round(v, 4) for v in pose_bc.position]} quat_wxyz={[round(v, 5) for v in pose_bc.quat_wxyz]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-board", type=Path, default=None)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--side", choices=("left", "right"), default="right")
    ap.add_argument("--serial", default="251643060089")
    ap.add_argument("--skill-url", default="http://127.0.0.1:8780")
    ap.add_argument("--out", type=Path, default=Path("configs/calibration/hand_eye.json"))
    args = ap.parse_args()
    if args.generate_board is not None:
        generate_board_png(args.generate_board)
    elif args.calibrate:
        run_calibration(args.side, args.serial, args.skill_url, args.out)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
