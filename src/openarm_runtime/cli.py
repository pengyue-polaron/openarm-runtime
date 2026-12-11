"""Command-line interface for the OpenArm OpenArm OSS runtime."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import console
from .camera_service import CameraServiceController, run_camera_service
from .collection.configuration import CollectionConfig, load_collection_config
from .collection.dataset import (
    identity_from_config,
    inspect_direct_dataset,
    provenance_from_config,
)
from .collection.managed import collect_managed_session, reset_managed_teleoperation
from .collection.migration import trim_leading_stillness_dataset
from .collection.v21 import export_v21_dataset
from .configuration import ConfigError, load_system_config
from .contracts import RobotDescription, robot_description
from .hardware_check import inspect_hardware, print_hardware_report
from .remote_inference import INFERENCE_PROFILES

DEFAULT_COLLECTION_CONFIG = Path("configs/collection/default.toml")
RIGHT_ONLY_COLLECTION_CONFIG = Path("configs/collection/right_only.toml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openarm-runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("validate-config", "describe"):
        child = subparsers.add_parser(command)
        child.add_argument("--config", type=Path, required=True)

    panel = subparsers.add_parser("panel", help="serve the OpenArm OSS Web Workspace")
    _add_collection_selection(panel)

    hardware = subparsers.add_parser("hardware", help="check configured CAN and cameras")
    _add_collection_selection(hardware)
    hardware.add_argument("--json", action="store_true")

    dataset = subparsers.add_parser("dataset", help="inspect or export canonical datasets")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    for command, help_text in (
        ("doctor", "validate a canonical LeRobot v3.0 dataset"),
        ("export-v21", "export a LeRobot v2.1 derivative"),
    ):
        child = dataset_commands.add_parser(command, help=help_text)
        _add_collection_selection(child)
        child.add_argument("experiment")
        child.add_argument("--json", action="store_true")

    trim = dataset_commands.add_parser(
        "trim-leading-stillness", help="trim leading stillness into a new canonical dataset"
    )
    _add_collection_selection(trim)
    trim.add_argument("source_experiment")
    trim.add_argument("target_experiment")
    trim.add_argument("--dry-run", action="store_true")
    trim.add_argument("--json", action="store_true")

    collect = subparsers.add_parser("collect", help="collect synchronized episodes")
    _add_collection_selection(collect)
    collect.add_argument("--task", required=True)
    collect.add_argument("experiment")

    reset = subparsers.add_parser("reset", help="move robot to collection reset state")
    _add_collection_selection(reset)

    camera_check = subparsers.add_parser("camera-check")
    camera_check.add_argument("--config", type=Path, required=True)
    camera_check.add_argument("--samples", type=int, required=True)
    camera_check.add_argument("--timeout", type=float, default=1.0)

    camera_service = subparsers.add_parser("camera-service")
    camera_service.add_argument("--config", type=Path, required=True)
    camera_service.add_argument("action", choices=("start", "stop", "status", "logs"))

    camera_service_run = subparsers.add_parser("camera-service-run")
    camera_service_run.add_argument("--config", type=Path, required=True)

    rgbd_bench = subparsers.add_parser(
        "rgbd-bench",
        help="stress-test all connected RealSense RGB(+Depth) cameras with kernel timestamps",
    )
    rgbd_bench.add_argument("--duration", type=float, default=15.0)
    rgbd_bench.add_argument("--fps", type=int, default=30)
    rgbd_bench.add_argument("--width", type=int, default=640)
    rgbd_bench.add_argument("--height", type=int, default=480)
    rgbd_bench.add_argument("--max-skew-ms", type=float, default=50.0)
    rgbd_bench.add_argument("--no-depth", action="store_true")
    rgbd_bench.add_argument("--exposure", type=int, default=None)
    rgbd_bench.add_argument("--serials", nargs="*", default=None)
    rgbd_bench.add_argument("--json", action="store_true")

    rgbd_record = subparsers.add_parser(
        "rgbd-record",
        help="stream all connected RealSense RGB(+Depth) cameras to disk via bounded queues",
    )
    rgbd_record.add_argument("output_dir", type=Path)
    rgbd_record.add_argument("--duration", type=float, default=30.0)
    rgbd_record.add_argument("--fps", type=int, default=30)
    rgbd_record.add_argument("--width", type=int, default=640)
    rgbd_record.add_argument("--height", type=int, default=480)
    rgbd_record.add_argument("--max-skew-ms", type=float, default=50.0)
    rgbd_record.add_argument("--no-depth", action="store_true")
    rgbd_record.add_argument("--exposure", type=int, default=None)
    rgbd_record.add_argument("--serials", nargs="*", default=None)
    rgbd_record.add_argument("--json", action="store_true")

    for command in ("validate-collection", "describe-collection"):
        child = subparsers.add_parser(command)
        _add_collection_selection(child)

    sim_cmd = subparsers.add_parser("sim", help="run MuJoCo Sim2Real twin on OAP1/VL1S sockets")
    sim_cmd.add_argument("--mjcf", type=Path, default=None)
    sim_cmd.add_argument("--policy-socket", type=Path, default=Path("/tmp/openarm-sim-policy.sock"))
    sim_cmd.add_argument("--vl1s-socket", type=Path, default=Path("/tmp/openarm-sim-state.sock"))
    sim_cmd.add_argument(
        "--web-vl1s-socket", type=Path, default=Path("/tmp/openarm-teleop-web.sock")
    )
    sim_cmd.add_argument("--rate-hz", type=float, default=150.0)

    mirror_cmd = subparsers.add_parser(
        "sim-mirror", help="run MuJoCo Real2Sim live mirror listening to hardware VL1S"
    )
    mirror_cmd.add_argument("--mjcf", type=Path, default=None)
    mirror_cmd.add_argument(
        "--vl1s-socket", type=Path, default=Path("/tmp/openarm-sim-mirror.sock")
    )

    skill_cmd = subparsers.add_parser(
        "skill-server", help="serve guarded OpenArm mink-IK/Planner/GraspGen/Agent Skill HTTP API"
    )
    skill_cmd.add_argument("--backend", choices=("dryrun", "sim", "real"), default="sim")
    skill_cmd.add_argument("--host", default="127.0.0.1")
    skill_cmd.add_argument("--port", type=int, default=8780)
    skill_cmd.add_argument("--mjcf", type=Path, default=None)
    skill_cmd.add_argument("--realtime-sim", action="store_true")
    skill_cmd.add_argument(
        "--policy-socket", type=Path, default=Path("/run/openarm/openarm-policy.sock")
    )
    skill_cmd.add_argument(
        "--vl1s-socket", type=Path, default=Path("/run/openarm/teleop-state.sock")
    )
    skill_cmd.add_argument("--calibration", type=Path, default=None)
    skill_cmd.add_argument("--real-mirror", action="store_true")

    infer_cmd = subparsers.add_parser(
        "infer",
        help="manage remote 4090 inference services and SSH tunnels (start/stop/status/run)",
    )
    infer_sub = infer_cmd.add_subparsers(dest="infer_command", required=True)
    infer_st = infer_sub.add_parser("status", help="show 4090 GPU and inference profile status")
    infer_st.add_argument("--json", action="store_true")
    infer_start = infer_sub.add_parser(
        "start", help="start remote 4090 service + tunnel + handshake"
    )
    infer_start.add_argument("profile", choices=tuple(INFERENCE_PROFILES.keys()))
    infer_start.add_argument("--no-warmup", action="store_true")
    infer_stop = infer_sub.add_parser("stop", help="stop remote 4090 service + tunnel (or all)")
    infer_stop.add_argument(
        "profile", choices=(*INFERENCE_PROFILES.keys(), "all"), default="all", nargs="?"
    )
    infer_run = infer_sub.add_parser("run", help="auto-start 4090 profile, run command, auto-stop")
    infer_run.add_argument("profile", choices=tuple(INFERENCE_PROFILES.keys()))
    infer_run.add_argument("--no-warmup", action="store_true")
    infer_run.add_argument("cmd", nargs=argparse.REMAINDER)

    mcp_cmd = subparsers.add_parser("skill-mcp", help="run MCP JSON-RPC stdio bridge for Agents")
    mcp_cmd.add_argument("--skill-url", default=None)
    mcp_cmd.add_argument("--backend", choices=("dryrun", "sim"), default="sim")
    return parser


def _add_collection_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path)
    parser.add_argument("--side", choices=("bimanual", "right"), default=None)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "sim":
            from .control.sim_twin import OpenArmSimDaemon

            return OpenArmSimDaemon(
                mode="sim",
                mjcf_path=args.mjcf,
                policy_socket=args.policy_socket,
                vl1s_socket=args.vl1s_socket,
                web_vl1s_socket=args.web_vl1s_socket,
                rate_hz=args.rate_hz,
            ).serve_forever()
        if args.command == "sim-mirror":
            from .control.sim_twin import OpenArmSimDaemon

            return OpenArmSimDaemon(
                mode="mirror",
                mjcf_path=args.mjcf,
                vl1s_socket=args.vl1s_socket,
            ).serve_forever()
        if args.command == "skill-server":
            from .control.skill_server import serve_skill_server

            return serve_skill_server(
                backend=args.backend,
                host=args.host,
                port=args.port,
                mjcf_path=args.mjcf,
                realtime_sim=args.realtime_sim,
                policy_socket=args.policy_socket,
                vl1s_socket=args.vl1s_socket,
                calibration_path=args.calibration,
                enable_real_mirror=args.real_mirror,
            )
        if args.command == "infer":
            from .remote_inference import (
                print_status,
                run_with_profile,
                start_profile,
                stop_all,
                stop_profile,
            )

            if args.infer_command == "status":
                return print_status(as_json=args.json)
            if args.infer_command == "start":
                start_profile(args.profile, warmup=not args.no_warmup)
                return 0
            if args.infer_command == "stop":
                if args.profile == "all":
                    stop_all()
                else:
                    stop_profile(args.profile)
                return 0
            if args.infer_command == "run":
                cmd = list(args.cmd)
                if cmd and cmd[0] == "--":
                    cmd = cmd[1:]
                return run_with_profile(args.profile, cmd, warmup=not args.no_warmup)
        if args.command == "skill-mcp":
            from .control.mcp_bridge import serve_mcp_stdio

            return serve_mcp_stdio(skill_url=args.skill_url, backend=args.backend)
        if args.command == "camera-check":
            return _run_camera_check(args)
        if args.command in {"camera-service", "camera-service-run"}:
            return _run_camera_service_command(args)
        if args.command in {"rgbd-bench", "rgbd-record"}:
            return _run_rgbd_command(args)
        if args.command == "hardware":
            config = _load_selected_collection_config(args)
            return print_hardware_report(inspect_hardware(config), json_output=args.json)
        if args.command in {"validate-config", "describe"}:
            config = load_system_config(args.config)
            if args.command == "validate-config":
                print(f"PASS {config.path}")
                return 0
            print(json.dumps(_description_json(robot_description(config)), indent=2))
            return 0
        return _run_collection_command(args)
    except KeyboardInterrupt:
        console.warning("Interrupted by operator")
        return 130
    except (ConfigError, ValueError, RuntimeError, OSError) as exc:
        console.failure(str(exc))
        return 2


def _selected_collection_config_path(args: argparse.Namespace) -> Path:
    if args.config is not None:
        return args.config
    if args.side == "right":
        return RIGHT_ONLY_COLLECTION_CONFIG
    if args.command == "panel" and args.side is None:
        try:
            load_collection_config(DEFAULT_COLLECTION_CONFIG)
            return DEFAULT_COLLECTION_CONFIG
        except ConfigError:
            return RIGHT_ONLY_COLLECTION_CONFIG
    return DEFAULT_COLLECTION_CONFIG


def _load_selected_collection_config(args: argparse.Namespace) -> CollectionConfig:
    return load_collection_config(_selected_collection_config_path(args))


def _run_collection_command(args: argparse.Namespace) -> int:
    config = _load_selected_collection_config(args)
    if args.command == "panel":
        from .panel import L1OperatorPanelAdapter
        from .web_workspace import serve_openarm_workspace

        adapter = L1OperatorPanelAdapter(config.repo_root, config.path)
        return serve_openarm_workspace(adapter, bind=adapter.panel_bind, port=adapter.panel_port)
    if args.command == "validate-collection":
        print(f"PASS {config.path}")
        return 0
    if args.command == "describe-collection":
        print(
            json.dumps(
                {
                    "config": str(config.path),
                    "teleoperation_sides": list(config.teleoperation_sides),
                    "record_camera_roles": list(config.record_camera_roles),
                    "record_ft": config.record_ft,
                    "record_scale": config.record_scale,
                    "fps": config.fps,
                },
                indent=2,
            )
        )
        return 0
    if args.command == "collect":
        collect_managed_session(config, experiment=args.experiment, task=args.task)
        return 0
    if args.command == "reset":
        reset_managed_teleoperation(config)
        return 0
    if args.command == "dataset":
        if args.dataset_command == "doctor":
            identity = identity_from_config(config, args.experiment)
            state = inspect_direct_dataset(
                identity, expected_provenance=provenance_from_config(config)
            )
            payload = {
                "repo_id": identity.repo_id,
                "target_root": str(identity.target_root),
                "total_episodes": state.total_episodes,
                "total_frames": state.total_frames,
            }
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                console.success(
                    f"Dataset valid: {identity.repo_id} ({state.total_episodes} episodes, "
                    f"{state.total_frames} frames)"
                )
            return 0
        if args.dataset_command == "export-v21":
            identity = identity_from_config(config, args.experiment)
            target_root = config.derivative_root / f"{args.experiment}_v21"
            result = export_v21_dataset(
                source=identity,
                target_root=target_root,
                repo_id=f"{identity.repo_id}_v21",
                expected_provenance=provenance_from_config(config),
            )
            if args.json:
                print(json.dumps(result, indent=2, default=str))
            else:
                console.success(f"Exported LeRobot v2.1: {target_root}")
            return 0
        if args.dataset_command == "trim-leading-stillness":
            result = trim_leading_stillness_dataset(
                config,
                source_experiment=args.source_experiment,
                target_experiment=args.target_experiment,
                dry_run=args.dry_run,
            )
            if args.json:
                print(
                    json.dumps(
                        result.to_dict() if hasattr(result, "to_dict") else str(result), indent=2
                    )
                )
            else:
                console.success(f"Trim leading stillness complete: {result}")
            return 0
    raise ValueError(f"Unsupported command: {args.command}")


def _run_rgbd_command(args: argparse.Namespace) -> int:
    from .rgbd_recorder import run_multicam_rgbd_session

    report = run_multicam_rgbd_session(
        duration_s=args.duration,
        width=args.width,
        height=args.height,
        fps=args.fps,
        include_depth=not args.no_depth,
        max_skew_ms=args.max_skew_ms,
        output_dir=getattr(args, "output_dir", None),
        exposure_mode="manual" if args.exposure is not None else "device",
        exposure_absolute=args.exposure,
        serials=args.serials,
    )
    if args.json:
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    else:
        status = "PASS" if report.synced_frames > 0 else "FAIL"
        print(
            f"{status} rgbd ({report.stream_count} streams, {report.synced_frames} synced frames in "
            f"{report.duration_s:.2f}s, {report.effective_fps:.2f} FPS, "
            f"skew p50={report.p50_skew_ms:.2f}ms p95={report.p95_skew_ms:.2f}ms "
            f"max={report.max_skew_ms:.2f}ms)"
        )
        for role, info in sorted(report.streams.items()):
            print(
                f"  - {role:22s} {info['effective_fps']:5.2f} fps | "
                f"frames={info['frames_captured']:4d} drops={info['kernel_drops']} "
                f"stalls={info['stalls']} reconn={info['reconnects']} "
                f"kts={'Y' if info['kernel_timestamps'] else 'N'} ({info['usb_port']})"
            )
    return 0 if report.synced_frames > 0 else 2


def _run_camera_check(args: argparse.Namespace) -> int:
    from .camera_ipc import RawCameraBridgeClient

    config = load_system_config(args.config)
    with RawCameraBridgeClient(config) as client:
        for _ in range(args.samples):
            client.capture(timeout_s=args.timeout)
    console.success(f"Captured {args.samples} synchronized camera sets")
    return 0


def _run_camera_service_command(args: argparse.Namespace) -> int:
    config = load_system_config(args.config)
    if args.command == "camera-service-run":
        return run_camera_service(config)
    controller = CameraServiceController(config)
    if args.action == "start":
        st = controller.start()
        console.success(f"Camera service running · pid={st.pid} · {st.detail}")
        return 0
    if args.action == "stop":
        controller.stop()
        console.success("Camera service stopped")
        return 0
    if args.action == "status":
        st = controller.status()
        print(
            json.dumps(
                {
                    "running": st.running,
                    "healthy": st.healthy,
                    "pid": st.pid,
                    "detail": st.detail,
                },
                indent=2,
            )
        )
        return 0 if st.running and st.healthy else 1
    if args.action == "logs":
        log_path = controller.log_path
        if log_path.is_file():
            sys.stdout.write(log_path.read_text(encoding="utf-8"))
        return 0
    return 1


def _description_json(description: RobotDescription) -> dict[str, object]:
    return {
        "robot_id": description.robot_id,
        "topology_id": description.topology_id,
        "provider": description.provider,
        "observation_features": [feature.__dict__ for feature in description.observation_features],
        "action_features": [feature.__dict__ for feature in description.action_features],
        "teleoperation_ready": description.teleoperation_ready,
        "teleoperation_blockers": list(description.teleoperation_blockers),
        "camera_roles": list(description.camera_roles),
        "collection_ready": description.collection_ready,
    }


if __name__ == "__main__":
    raise SystemExit(main())
