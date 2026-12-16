"""DFOPTIX hover-only demo. Real mode requires an attended, already guarded hover.

Default live mode requires an existing hover. The supervised --proof-dir
experiment starts at Ready and returns there. Neither mode starts services.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from openarm_runtime.control.wrist_ibvs import (
    CharucoCenterExtractor,
    HoverIBVSController,
    LocalJacobianCalibrator,
    ServoAbort,
    fresh,
    vector,
)


def align(target, observe, move):
    """Both plants expose absolute local offsets, relative to initial hover XY."""
    calibration = LocalJacobianCalibrator()
    origin = np.zeros(2)
    center, stamp = observe()
    probes, returns = [], []
    for offset in calibration.probe_offsets():
        move(offset, stamp)
        pixel, stamp = observe()
        probes.append(pixel)
        move(origin, stamp)
        uv, stamp = observe()
        calibration.check_return(center, uv)
        returns.append(uv)
    print("Opposite-return gaps (px)", calibration.return_report(center, returns)["hysteresis_px"])
    mapping = calibration.fit(probes)
    print(
        f"J (px/m) {mapping.J.tolist()}  cond {mapping.condition:.3f}  det {mapping.determinant:.1f}  RMS {mapping.rms_px:.4f} px",
        flush=True,
    )
    loop = HoverIBVSController(target, mapping.J_inv)
    offset = origin.copy()
    while True:
        delta = loop.step(uv, stamp, time.monotonic_ns())
        error = float(np.linalg.norm(uv - loop.target))
        print(f"error {error:.4f} px  requested step {1000 * delta} mm", flush=True)
        if loop.converged:
            return loop.iters, error
        offset += delta
        move(offset.copy(), stamp)
        uv, stamp = observe()


def dryrun():
    """Pinhole plant. The controller sees only pixels and commanded displacements.

    Approximate J4 sag as a rotation of the distal assembly about a horizontal
    axis, with a 0.28 m forearm. Teach the target under the same static load.
    The 18 mm initial error is measured from that loaded alignment.
    """
    sag = Rotation.from_euler("y", -6, degrees=True)
    yaw = Rotation.from_euler("z", 4, degrees=True)
    camera = yaw * sag * Rotation.from_euler("x", 180, degrees=True)
    lever = np.array([0.28, 0.0, 0.0])
    shift = yaw.apply(sag.apply(lever) - lever)
    initial = np.array([0.0144, -0.0108])
    position = initial.copy()

    def pixels(xy):
        ray = camera.inv().apply(-np.r_[xy, 0.18] - shift)
        return np.array([324.0, 243.0]) + 395 * ray[:2] / ray[2]

    def observe():
        return pixels(position), time.monotonic_ns()

    def move(offset, stamp):
        position[:] = initial + offset

    steps, error = align(pixels(np.zeros(2)), observe, move)
    final_mm = float(np.linalg.norm(position) * 1000)
    if not final_mm < 0.5 or steps > 5:
        raise RuntimeError("Dry-run convergence regression")
    print(
        f"PASS dryrun  J4 -6 deg  yaw +4 deg  18.000 -> {final_mm:.4f} mm  {error:.4f} px  {steps} steps"
    )
    return final_mm, error, steps


def attended(client, bridge, target):
    """Use existing linear, collision-checked right-arm skills at a clear hover."""

    def state():
        st = client.state()
        if st["backend"] != "real" or st["contacts"]:
            raise ServoAbort("Expected contact-free real hover")
        return st["right"]["tcp"]

    tcp = state()
    start = np.asarray(tcp["position"], float)
    if not np.isfinite(start).all() or start[2] < 0.38:
        raise ServoAbort("Expected a clear survey hover at or above 380 mm")
    extractor = CharucoCenterExtractor(scale=2)
    previous = -1
    commanded = start.copy()

    def observe():
        nonlocal previous
        # Require a new exposure after settling, including after a return probe.
        barrier = time.monotonic_ns() + 450_000_000
        time.sleep(0.45)
        for _ in range(5):
            f = bridge.capture(timeout_s=0.4)["wrist_right"]
            stamp = f.metadata.monotonic_ns
            fresh(stamp, time.monotonic_ns(), previous)
            previous = stamp
            if stamp >= barrier:
                break
        else:
            raise ServoAbort("No post-settle frame")
        if f.image.shape != (480, 640, 3):
            raise ServoAbort("Unexpected wrist resolution")
        uv = extractor.observe(f.image, stamp, time.monotonic_ns())
        fresh(stamp, time.monotonic_ns(), -1)
        if uv is None:
            raise ServoAbort("DFOPTIX lost")
        return vector(uv), stamp

    def move(offset, stamp):
        current = np.asarray(state()["position"])
        if not np.linalg.norm(current - commanded) < 0.005 or not np.linalg.norm(offset) <= 0.035:
            raise ServoAbort("Hover tracking or travel limit")
        destination = start + np.r_[offset, 0.0]
        fresh(stamp, time.monotonic_ns(), -1)
        client.call(
            "move_eef",
            side="right",
            frame="base",
            position=destination.tolist(),
            quat_wxyz=tcp["quat_wxyz"],
            linear=True,
            speed_scale=0.25,
        )
        commanded[:] = destination

    steps, error = align(target, observe, move)
    state()
    print(f"Converged in {steps} corrections at {error:.3f} px. Holding hover.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dryrun", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument(
        "--approve-motion",
        action="store_true",
        help="Attended only, E-stop staffed, clear right hover",
    )
    parser.add_argument("--target", type=float, nargs=2, metavar=("U", "V"), default=(320.0, 180.0))
    parser.add_argument(
        "--proof-dir", type=Path, help="Supervised Station 0 two-trial experiment, from Ready"
    )
    args = parser.parse_args(argv)
    if args.dryrun:
        dryrun()
        return
    if not args.approve_motion:
        parser.error("--live requires --approve-motion and an attended hover")
    if args.proof_dir:
        from wrist_ibvs_proof import run_proof

        run_proof(args.proof_dir)
        return
    target = vector(args.target)
    if not ((target > 0) & (target < [640, 480])).all():
        parser.error("Target outside the wrist image")
    from openarm_runtime.camera_ipc import RawCameraBridgeClient
    from openarm_runtime.configuration import load_system_config
    from openarm_runtime.control.skill_client import SkillClient

    cv2.setNumThreads(1)
    config = load_system_config(Path(__file__).resolve().parents[1] / "configs/system/openarm.toml")
    with RawCameraBridgeClient(config) as bridge:
        attended(SkillClient(), bridge, target)


if __name__ == "__main__":
    main()
