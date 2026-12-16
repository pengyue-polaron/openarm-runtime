"""Thor end of Task 1 insertions. Use the workstation launcher for visual review."""

import argparse
import json
import os
import signal
import socket
import subprocess as sp
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

from openarm_runtime.camera_ipc import RawCameraBridgeClient
from openarm_runtime.camera_service import CameraServiceController
from openarm_runtime.collection import diagnostics
from openarm_runtime.collection.autonomous import CommandSource
from openarm_runtime.collection.configuration import load_collection_config
from openarm_runtime.control import depth_scene as depth
from openarm_runtime.control import real2sim_runner as runner
from openarm_runtime.control.skill_client import SkillClient
from openarm_runtime.control.tube_roundtrip import RoundTrip

NAME = "task1_tube_7cam_v3"
ROOT = Path.home() / "scans/task1_take3_20261215"
PROFILE = Path("configs/collection/real2sim_7cam.toml")
COMMON = [
    "--mode",
    "pick-and-insert",
    "--hole",
    "1",
    "--desk-index",
    "0",
    "--align-hover",
    "--collection-config",
    str(PROFILE),
]
SOCK = Path("/run/openarm/openarm-policy.sock")


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def check_idle(cfg):
    require(
        not (cfg.dataset_root / NAME).exists()
        and not (cfg.dataset_root.parent / "recordings" / NAME).exists(),
        "Take already exists",
    )
    require(not Path("/run/openarm/runtime_alert.json").exists(), "Outstanding runtime alert")
    require(
        not SOCK.exists() and not Path("/run/openarm/teleop-state.sock").exists(),
        "Policy endpoint busy",
    )
    require(
        sp.run(["pgrep", "-f", "^([^ ]*/)?openarm_unified_150hz( |$)"]).returncode == 1,
        "Existing motor owner",
    )
    with socket.socket() as s:
        require(s.connect_ex(("127.0.0.1", 8780)) != 0, "Skill endpoint busy")
    require(
        cfg.collection_ready and CameraServiceController(cfg.system).status().healthy,
        "Cameras unavailable",
    )


def snapshot(cfg, prefix):
    with RawCameraBridgeClient(cfg.system) as camera:
        frames = camera.capture(timeout_s=cfg.max_sample_age_s)
    now = time.monotonic_ns()
    stamps = [f.metadata.monotonic_ns for f in frames.values()]
    print(
        prefix,
        "snapshot oldest/skew ms",
        (now - min(stamps)) / 1e6,
        (max(stamps) - min(stamps)) / 1e6,
    )
    for role, frame in frames.items():
        diagnostics.rgb(ROOT / f"{prefix}_{role}.png", frame.image)
    require(
        now - max(stamps) >= 0 and now - min(stamps) < cfg.max_sample_age_s * 1e9, "Stale snapshot"
    )
    return frames


def parked_scan(cfg):
    check_idle(cfg)
    scan = ROOT / "parked"
    calibration = Path.home() / "scans/table_20261215/role_factory_calibration.json"
    print("Parked scan", scan, time.strftime("%F %T %z"))
    parked = runner.main(
        [
            *COMMON,
            "--live-calibration",
            str(calibration),
            "--handoff-cameras",
            "--check-recording",
            "--save-scan",
            str(scan),
        ]
    )
    print("Verified request", json.dumps(parked.request))
    scene = parked.request["scene"]
    rack = depth.Pose(**scene["rack"])
    cloud = depth.fuse(depth.capture_rs_scene(scan))
    xyz = (cloud[:, :3] - rack.xyz) @ rack.rotation
    low = xyz[(np.abs(xyz[:, 0]) < 0.095) & (np.abs(xyz[:, 1]) < 0.040) & (xyz[:, 2] < 0.063)]
    err = depth.surface(depth.RACK).query(low)[0] * 1000
    print("Rack-only CAD n median p95 (mm)", len(low), np.percentile(err, [50, 95]))
    require(np.median(err) < 4, "Rack fit failed")
    pre = snapshot(cfg, "pre")
    with RawCameraBridgeClient(cfg.system) as camera:
        frames = camera.capture(timeout_s=cfg.max_sample_age_s)
    for role in depth.ROLES:
        a, b = pre[role], frames[role]
        require(a.metadata.stream_epoch == b.metadata.stream_epoch, "Camera restarted")
        reference = np.asarray(Image.open(scan / f"rim_{role}.png"))
        delta = np.abs(reference.astype(float) - b.image).mean(2)[220:370, 175:460]
        require(delta.mean() < 7 and np.mean(delta > 40) < 0.01, "Table changed since scan")
    return parked


def can_status(interface="can2"):
    x = json.loads(
        sp.check_output(["ip", "-j", "-details", "-statistics", "link", "show", interface])
    )[0]
    info = x["linkinfo"]
    state = [
        x["operstate"],
        info["info_data"]["state"],
        info["info_data"]["berr_counter"],
        info["info_xstats"],
        *[x["stats64"][k]["errors"] for k in ("rx", "tx")],
    ]
    print(interface.upper(), state)
    return state


def health():
    with urlopen("http://127.0.0.1:8780/health", timeout=1) as response:
        return json.load(response)


def wait_for(process, predicate):
    while process.poll() is None:
        try:
            if predicate():
                return
        except OSError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"{process.args} exited early: {process.returncode}")


def start(args, path):
    with path.open("x") as stream:
        return sp.Popen(
            args, stdout=stream, stderr=sp.STDOUT, stdin=sp.DEVNULL, start_new_session=True
        )


def shutdown(skill, policy, log):
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    try:
        if skill and skill.poll() is None:
            try:
                os.killpg(skill.pid, signal.SIGTERM)
                skill.wait(timeout=4)
            except (ProcessLookupError, sp.TimeoutExpired) as exc:
                print(exc)
    finally:
        if policy:
            if (
                policy.poll() is None
                and "[PARK]" not in log.read_text()
                and "FAULT" not in log.read_text()
            ):
                sp.run(["just", "stop"], stdin=sp.DEVNULL, restore_signals=True)
            policy.wait()
            print(log.read_text())


def live(cfg, parked, *, campaign=None):
    check_idle(cfg)
    svc = CameraServiceController(cfg.system)
    pid = svc.status().pid
    before = can_status()
    require(before[:3] == ["UP", "ERROR-ACTIVE", {"tx": 0, "rx": 0}], "CAN2 not healthy")
    runner.check_recording(cfg, NAME)
    skill = policy = None
    log = ROOT / "policy.log"

    def interrupted(*args):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        skill = start(["just", "skill-server", "real"], ROOT / "skill.log")
        wait_for(skill, lambda: health()["ok"])
        status = health()
        print("127.0.0.1:8780", status)
        require(
            status["backend"] == "real" and not status["live"] and not status["gate"]["busy"],
            "Unexpected owner",
        )
        policy = start(["stdbuf", "-oL", "-eL", "just", "policy-bimanual"], log)
        wait_for(
            policy, lambda: SOCK.is_socket() and health()["live"] and "[LIVE]" in log.read_text()
        )
        client = SkillClient()
        kin = runner.OpenArmKinematics()

        def ready():
            state = client.state()
            delta = max(
                np.max(abs(np.array(state[side]["q_rad"]) - kin.ready_rad[side]))
                for side in ("left", "right")
            )
            print("Ready peak joint delta deg", np.degrees(delta))
            return delta < np.deg2rad(2)

        text = log.read_text()
        print(text, SOCK, health())
        require(
            "FAULT" not in text
            and text.count("8/8 MIT+DISABLED") == 2
            and "[HOME OK]" in text
            and ready(),
            "Home failed",
        )
        require(
            before == can_status() and svc.status().pid == pid and svc.status().healthy,
            "Health changed",
        )
        try:
            if campaign is not None:

                def guard():
                    require(
                        before == can_status()
                        and svc.status().pid == pid
                        and svc.status().healthy
                        and policy.poll() is None
                        and "FAULT" not in log.read_text(),
                        "Station health changed",
                    )

                take = campaign(client, ready, guard)
            elif isinstance(parked, RoundTrip):
                if parked.first is None:
                    second = parked.second
                    require(second is not None, "Missing desk insertion")
                else:
                    runner.execute_transfer(
                        client, parked.first.request, alignment=parked.first.controller
                    )
                    require(ready(), "Extraction did not return to Ready")
                    snapshot(cfg, "desk")
                    require(before == can_status() and svc.status().pid == pid, "Health changed")
                    second = parked.measure()
                require(
                    ready() and before == can_status() and svc.status().pid == pid, "Health changed"
                )
                _, take = runner.execute_transfer(
                    client,
                    second.request,
                    config=cfg,
                    experiment=NAME,
                    task="pick-and-insert",
                    defer_export=True,
                    alignment=second.controller,
                )
            else:
                _, take = runner.main(
                    [
                        *COMMON,
                        "--directory",
                        str(parked.directory),
                        "--execute-real",
                        "--record",
                        NAME,
                        "--defer-export",
                    ],
                    parked=parked,
                )
        finally:
            snapshot(cfg, "post")
        print("Raw take", take, (take / "episode.json").read_text())
        require(ready(), "Did not return to Ready")
        CommandSource(client).receive_closest(
            target_monotonic_ns=time.monotonic_ns(), timeout_s=0.05
        )
    finally:
        shutdown(skill, policy, log)
        if isinstance(parked, RoundTrip):
            parked.save_images()
        elif campaign is None:
            parked.alignment.save_images()
        same = can_status() == before
        camera = svc.status()
        print("CAN2 unchanged", same, "Camera", camera)
    summary = log.read_text()
    require(
        "[PARK OK]" in summary
        and "verified_8axis_disabled=ALL_OK" in summary
        and not SOCK.exists(),
        "Inspect park",
    )
    require(
        summary.count("missed=0 overruns=0") == 2
        and same
        and camera.healthy
        and camera.pid == pid
        and skill.poll() is not None,
        "Inspect shutdown",
    )
    print("Park and session checks passed")


def validate_episode(cfg, path):
    manifest = json.loads((path / "episode.json").read_text())
    health = manifest["episode_health"]
    require(
        manifest["status"] == "finalized"
        and manifest["disposition"] == "save"
        and not manifest["automatic_export"],
        "Raw take not finalized",
    )
    require(
        manifest["experiment"] == NAME
        and manifest["fps"] == 30
        and manifest["sampled_frames"] > 0
        and tuple(manifest["camera_roles"]) == tuple(cfg.record_camera_roles)
        and len(cfg.record_camera_roles) == 7,
        "Recording contract mismatch",
    )
    require(
        all(health["camera_sequence_gaps"][role] == 0 for role in cfg.record_camera_roles),
        "Frame gaps",
    )
    print("Health", health)
    require(
        max(health["max_state_action_skew_ns"], health["max_robot_camera_skew_ns"]) < 50_000_000,
        "Skew >=50 ms",
    )
    return manifest["sampled_frames"]


def export_reviewed(cfg, *, render_prefix=None):
    from openarm_runtime.collection.export_queue import enqueue_saved_recording, run_job

    log = (ROOT / "check.log").read_text()
    # A later failed cycle must not discard a previously accepted take.
    # Check the actual shutdown summary even when the campaign unwound early.
    policy = (ROOT / "policy.log").read_text()
    require(
        "[PARK OK]" in policy
        and "verified_8axis_disabled=ALL_OK" in policy
        and "FAULT" not in policy
        and policy.count("missed=0 overruns=0") == 2
        and "CAN2 unchanged True Camera CameraServiceStatus(running=True, healthy=True" in log
        and not SOCK.exists(),
        "Incomplete shutdown",
    )
    (path,) = (cfg.dataset_root.parent / "recordings" / NAME).glob("*/episode.json")
    count = validate_episode(cfg, path.parent)
    require(not cfg.dataset_root_for(NAME).exists(), "Dataset exists")
    enqueue_saved_recording(cfg, path.parent)
    result = run_job(cfg, path.parent)
    print("Export", result)
    require(
        result and result["state"] == "exported" and result["stored_frames"] == count,
        "Export frame mismatch",
    )
    root = Path(result["dataset"])
    info = json.loads((root / "meta/info.json").read_text())
    require(
        info["codebase_version"] == "v3.0"
        and info["total_frames"] == count
        and all(f"observation.images.{r}" in info["features"] for r in cfg.record_camera_roles),
        "Expected LeRobot v3.0 seven views",
    )
    sp.run(
        [
            sys.executable,
            "scripts/render_real2sim.py",
            str(root),
            str(
                render_prefix
                or ROOT
                / (
                    NAME
                    if ROOT.name == NAME or ROOT.parent.name == NAME
                    else ROOT.name.rsplit("_", 1)[0]
                )
            ),
        ],
        check=True,
    )


def main():
    global NAME, ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--take", type=int, choices=(3, 4), default=3)
    parser.add_argument(
        "--round-trip",
        action="store_true",
        help="Extract from full rack, measure, then record insertion",
    )
    parser.add_argument(
        "--smooth", action="store_true", help="Use the verified Smooth v2 round-trip profile"
    )
    parser.add_argument(
        "--insert-only",
        action="store_true",
        help="With --smooth, start from a fresh parked desk scan and omit extraction",
    )
    parser.add_argument("--pinch-tilt-deg", type=float, default=runner.PINCH_TILT_DEG)
    parser.add_argument("--grasp-z-m", type=float, default=runner.INSERT_GRASP_M)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute-real", action="store_true")
    action.add_argument("--export-reviewed-success", action="store_true")
    args = parser.parse_args()
    NAME = f"task1_tube_7cam_v{args.take}"
    ROOT = Path.home() / f"scans/task1_take{args.take}_20261215"
    if args.insert_only and not args.smooth:
        parser.error("--insert-only requires --smooth")
    if args.smooth:
        if (args.pinch_tilt_deg, args.grasp_z_m) != (runner.PINCH_TILT_DEG, runner.INSERT_GRASP_M):
            parser.error("--smooth selects its own phase-specific geometry")
        args.round_trip = True
        NAME = "task1_smooth_v2"
        ROOT = Path.home() / "scans" / NAME
        if args.insert_only:
            ROOT = ROOT / "insertion"
    elif args.round_trip:
        NAME = f"task1_tier1_{args.pinch_tilt_deg:g}deg_{1000 * args.grasp_z_m:g}mm"
        ROOT = Path.home() / "scans" / NAME
    elif (args.pinch_tilt_deg, args.grasp_z_m) != (runner.PINCH_TILT_DEG, runner.INSERT_GRASP_M):
        parser.error("Use --round-trip for configurable grip geometry")
    cfg = load_collection_config(PROFILE)
    if args.execute_real:
        require(os.environ.get("OPENARM_NO_SUDO") == "1", "Use the workstation launcher")
        if args.round_trip:
            check_idle(cfg)
            calibration = Path.home() / "scans/table_20261215/role_factory_calibration.json"
            trip = RoundTrip.preflight(
                cfg,
                ROOT,
                calibration,
                args.pinch_tilt_deg,
                args.grasp_z_m,
                smooth=args.smooth,
                insert_only=args.insert_only,
            )
            print("Selected geometry", trip.angles, flush=True)
            snapshot(cfg, "pre")
            live(cfg, trip)
        else:
            live(cfg, parked_scan(cfg))
    else:
        export_reviewed(cfg)


if __name__ == "__main__":
    main()
