"""VLAI L1 command line interface."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from embodied_ops import (
    print_dataset_report,
    print_export_report,
    standard_dataset_report,
    standard_export_report,
)

from . import console
from .collection.configuration import load_collection_config
from .collection.dataset import (
    identity_from_config,
    inspect_direct_dataset,
    provenance_from_config,
)
from .collection.schema import DATASET_SCHEMA, canonical_dataset_contract
from .collection.v21 import export_v21_dataset
from .configuration import MOTOR_NAMES, ConfigError, load_system_config
from .contracts import RobotDescription, robot_description
from .teleoperation import (
    XAirStateReceiver,
    describe_xair_side,
    prepare_xair_assets,
    run_xair_side,
    verify_xair_dependency,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_COLLECTION_CONFIG = _REPO_ROOT / "configs/collection/default.toml"
_RIGHT_COLLECTION_CONFIG = _REPO_ROOT / "configs/collection/right_only.toml"


def build_parser() -> argparse.ArgumentParser:
    parser = console.ArgumentParser(
        prog="vlai-l1",
        description="Checks, reports, and tracked VLAI L1 operator workflows.",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{panel,hardware,dataset,collect,reset}",
    )
    panel = subparsers.add_parser("panel", help="serve the hardware-free VLAI L1 Operator Panel")
    _add_collection_selection(panel)
    hardware = subparsers.add_parser(
        "hardware",
        help="passively inspect selected CAN and camera hardware",
    )
    _add_collection_selection(hardware)
    hardware.add_argument("--json", action="store_true")
    dataset = subparsers.add_parser("dataset", help="inspect or export canonical datasets")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    for command, help_text in (
        ("doctor", "validate one canonical LeRobot v3 dataset"),
        ("export-v21", "export one canonical dataset to LeRobot v2.1"),
    ):
        child = dataset_commands.add_parser(command, help=help_text)
        _add_collection_selection(child)
        child.add_argument("experiment")
        child.add_argument("--json", action="store_true")
    trim_stillness = dataset_commands.add_parser(
        "trim-leading-stillness",
        help="rebuild a canonical dataset without stationary episode prefixes",
    )
    _add_collection_selection(trim_stillness)
    trim_stillness.add_argument("source_experiment")
    trim_stillness.add_argument("target_experiment")
    trim_stillness.add_argument(
        "--dry-run",
        action="store_true",
        help="print the exact per-episode trim plan without creating the target",
    )
    trim_stillness.add_argument("--json", action="store_true")
    collect = subparsers.add_parser(
        "collect",
        help="MOVES HARDWARE: reset, then record commissioned live episodes",
    )
    _add_collection_selection(collect)
    collect.add_argument("experiment", nargs="?")
    collect.add_argument("--experiment", dest="legacy_experiment", help=argparse.SUPPRESS)
    collect.add_argument("--task", required=True)
    reset = subparsers.add_parser(
        "reset",
        help="MOVES HARDWARE: run x_air AdjustPosition on selected sides",
    )
    _add_collection_selection(reset)

    task = subparsers.add_parser("task", help="saved-start Follower task workflows")
    task_sub = task.add_subparsers(dest="task_command", required=True)
    for name in ("check", "record-start", "import-start", "start"):
        child = task_sub.add_parser(name)
        child.add_argument("--config", type=Path, required=True)
        child.add_argument("--task", type=Path, required=True)
        if name == "record-start":
            child.add_argument("--replace", action="store_true")
        if name == "import-start":
            child.add_argument("--source", type=Path, required=True)
        if name == "start":
            child.add_argument("--output", type=Path, required=True)
    capture_park = task_sub.add_parser("record-park")
    capture_park.add_argument("--config", type=Path, required=True)
    capture_park.add_argument("--task", type=Path)
    capture_park.add_argument("--teleop", action="store_true")
    for name in ("status", "policy", "finish", "park", "shutdown"):
        child = task_sub.add_parser(name)
        child.add_argument("--session", type=Path, required=True)
        if name == "policy":
            child.add_argument(
                "--actions", type=int, help="optional episode count; default runs until finish"
            )

    automatic = subparsers.add_parser(
        "automatic-right",
        help="MOVES HARDWARE: isolated right Follower hold, bounded joint path, or verified sequence",
    )
    automatic.add_argument("--config", type=Path, required=True)
    automatic.add_argument("--policy", type=Path, required=True)
    automatic.add_argument("--output", type=Path, required=True)
    automatic.add_argument("--mode", choices=("hold", "sweep", "sequence", "paired"), required=True)

    review = subparsers.add_parser(
        "review-automatic", help="Hardware-free automatic capture review"
    )
    review.add_argument("--config", type=Path, required=True)
    review.add_argument("--source", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--recheck-offline-failure", action="store_true")

    for command in ("validate-config", "describe", "verify-xair"):
        child = subparsers.add_parser(command)
        child.add_argument("--config", type=Path, required=True)
    xair = subparsers.add_parser("describe-xair")
    xair.add_argument("--config", type=Path, required=True)
    xair.add_argument("--side", choices=("left", "right"), required=True)
    prepare_xair = subparsers.add_parser("prepare-xair")
    prepare_xair.add_argument("--config", type=Path, required=True)
    prepare_xair.add_argument("--output", type=Path, required=True)
    observe_xair = subparsers.add_parser("observe-xair")
    observe_xair.add_argument("--config", type=Path, required=True)
    observe_xair.add_argument("--side", choices=("left", "right", "bimanual"), required=True)
    observe_xair.add_argument("--samples", type=int, required=True)
    observe_xair.add_argument("--timeout", type=float, default=1.0)
    feedback = subparsers.add_parser(
        "capture-follower-feedback",
        help="LIVE CAN QUERIES: bounded Follower position/velocity/torque capture without enable",
    )
    feedback.add_argument("--config", type=Path, required=True)
    feedback.add_argument("--side", choices=("left", "right", "bimanual"), required=True)
    feedback.add_argument("--output", type=Path, required=True)
    feedback.add_argument(
        "--read-parameters-for",
        choices=MOTOR_NAMES,
        help="LIVE: after state probe, read eight identity/version/range registers of one motor",
    )
    leader_feedback = subparsers.add_parser(
        "capture-leader-feedback",
        help="LIVE CAN QUERIES: bounded Leader position/velocity/torque capture without enable",
    )
    leader_feedback.add_argument("--config", type=Path, required=True)
    leader_feedback.add_argument("--side", choices=("left", "right"), required=True)
    leader_feedback.add_argument("--output", type=Path, required=True)
    for capture_parser in (feedback, leader_feedback):
        capture_parser.add_argument(
            "--read-control-modes-only",
            action="store_true",
            help="LIVE read-only: all eight right-side CTRL_MODE registers; no SDK or state probe",
        )
    redecode = subparsers.add_parser(
        "redecode-follower-feedback",
        help="OFFLINE: compare saved raw feedback decoded with tracked ranges against SDK values",
    )
    redecode.add_argument("--config", type=Path, required=True)
    redecode.add_argument("--source", type=Path, required=True)
    redecode.add_argument("--output", type=Path, required=True)
    run_xair = subparsers.add_parser("run-xair")
    run_xair.add_argument("--config", type=Path, required=True)
    run_xair.add_argument("--side", choices=("left", "right"), required=True)
    run_xair.add_argument("--feedback-log", type=Path, help="optional passive Follower raw log")
    run_xair.add_argument("--feedback-max-frames", type=int, help="explicit bounded log capacity")
    run_xair.add_argument(
        "--feedback-retention",
        choices=("full", "latest"),
        default="full",
        help="full: fail at capacity; latest: retain a bounded recent window",
    )
    run_xair.add_argument(
        "--managed-startup-gate",
        action="store_true",
        help="wait after motion-free preflight for the bimanual parent release",
    )
    run_xair.add_argument(
        "--isolated-side",
        action="store_true",
        help="require the inactive arm pair to remain fully down",
    )
    camera_check = subparsers.add_parser("camera-check")
    camera_check.add_argument("--config", type=Path, required=True)
    camera_check.add_argument("--samples", type=int, required=True)
    camera_check.add_argument("--timeout", type=float, default=1.0)
    camera_service = subparsers.add_parser("camera-service")
    camera_service.add_argument("--config", type=Path, required=True)
    camera_service.add_argument("action", choices=("start", "stop", "status", "logs"))
    camera_service_run = subparsers.add_parser("camera-service-run")
    camera_service_run.add_argument("--config", type=Path, required=True)
    for command in ("validate-collection", "describe-collection"):
        child = subparsers.add_parser(command)
        _add_collection_selection(child)
    for command in ("dataset-doctor", "export-v21"):
        child = subparsers.add_parser(command)
        _add_collection_selection(child)
        child.add_argument("--experiment", required=True)
        child.add_argument("--json", action="store_true")
    sim_cmd = subparsers.add_parser(
        "sim", help="run MuJoCo Sim2Real digital twin on OAP1/VL1S sockets"
    )
    sim_cmd.add_argument("--mjcf", type=Path, default=None)
    sim_cmd.add_argument("--policy-socket", type=Path, default=Path("/tmp/vlai-l1-sim-policy.sock"))
    sim_cmd.add_argument("--vl1s-socket", type=Path, default=Path("/tmp/vlai-l1-sim-state.sock"))
    sim_cmd.add_argument(
        "--web-vl1s-socket", type=Path, default=Path("/tmp/vlai-l1-teleop-web.sock")
    )
    sim_cmd.add_argument("--rate-hz", type=float, default=150.0)

    mirror_cmd = subparsers.add_parser(
        "sim-mirror", help="run MuJoCo Real2Sim live mirror listening to hardware VL1S"
    )
    mirror_cmd.add_argument("--mjcf", type=Path, default=None)
    mirror_cmd.add_argument(
        "--vl1s-socket", type=Path, default=Path("/tmp/vlai-l1-sim-mirror.sock")
    )

    skill_cmd = subparsers.add_parser(
        "skill-server", help="serve guarded OpenArm IK/Planner/GraspGen/Agent Skill HTTP API"
    )
    skill_cmd.add_argument("--backend", choices=("dryrun", "sim", "real"), default="sim")
    skill_cmd.add_argument("--host", default="127.0.0.1")
    skill_cmd.add_argument("--port", type=int, default=8780)
    skill_cmd.add_argument("--mjcf", type=Path, default=None)
    skill_cmd.add_argument("--realtime-sim", action="store_true")
    skill_cmd.add_argument(
        "--policy-socket", type=Path, default=Path("/run/vlai-l1/openarm-policy.sock")
    )
    skill_cmd.add_argument(
        "--vl1s-socket", type=Path, default=Path("/run/vlai-l1/teleop-state.sock")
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
        "start", help="start remote 4090 service + tunnel (+ warmup)"
    )
    infer_start.add_argument("profile", choices=("pi0", "unified", "pour", "wipe"))
    infer_start.add_argument("--no-warmup", action="store_true")
    infer_stop = infer_sub.add_parser("stop", help="stop remote 4090 service + tunnel (or 'all')")
    infer_stop.add_argument(
        "profile", choices=("pi0", "unified", "pour", "wipe", "all"), default="all", nargs="?"
    )
    infer_run = infer_sub.add_parser(
        "run", help="auto-start 4090 profile, run command, auto-stop on exit"
    )
    infer_run.add_argument("profile", choices=("pi0", "unified", "pour", "wipe"))
    infer_run.add_argument("--no-warmup", action="store_true")
    infer_run.add_argument("cmd", nargs=argparse.REMAINDER)

    mcp_cmd = subparsers.add_parser(
        "skill-mcp", help="run MCP JSON-RPC stdio tool bridge for LLM/VLM Agents"
    )
    mcp_cmd.add_argument("--skill-url", default=None)
    mcp_cmd.add_argument("--backend", choices=("dryrun", "sim"), default="sim")
    return parser


def _add_collection_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--side",
        choices=("bimanual", "right"),
        default=None,
        help="select the bimanual or commissioned right-only collection contract",
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "task":
            return _run_task_command(args)
        if args.command == "automatic-right":
            from .teleoperation.automatic import run_automatic, run_automatic_sequence

            config = load_system_config(args.config)
            if args.mode == "sequence":
                report = run_automatic_sequence(config, args.policy, args.output)
            else:
                report = run_automatic(config, args.policy, args.output, mode=args.mode)
            return 0 if report["status"] == "passed" else 1
        if args.command == "review-automatic":
            from .automatic_review import review_automatic

            result = review_automatic(
                load_system_config(args.config),
                args.source,
                recheck_offline_failure=args.recheck_offline_failure,
            )
            with args.output.open("x") as stream:
                json.dump(result, stream, indent=2)
                stream.write("\n")
            return 0
        if args.command == "redecode-follower-feedback":
            from .feedback_decode import redecode_capture

            report = redecode_capture(load_system_config(args.config), args.source, args.output)
            console.success(f"Offline feedback comparison saved: {report}")
            return 0
        if args.command in ("capture-follower-feedback", "capture-leader-feedback"):
            from .teleoperation.feedback_capture import capture_follower_feedback

            sides = ("left", "right") if args.side == "bimanual" else (args.side,)
            report = capture_follower_feedback(
                load_system_config(args.config),
                sides=sides,
                output=args.output,
                parameter_motor=(
                    args.read_parameters_for
                    if args.command == "capture-follower-feedback"
                    else None
                ),
                role="leader" if args.command == "capture-leader-feedback" else "follower",
                control_modes_only=args.read_control_modes_only,
            )
            console.success(f"Motor feedback saved: {report}")
            return 0
        if args.command == "observe-xair":
            return _run_xair_observer(args)
        if args.command == "run-xair":
            return run_xair_side(
                load_system_config(args.config),
                args.side,
                managed_startup_gate=args.managed_startup_gate,
                isolated_side=args.isolated_side,
                feedback_log=args.feedback_log,
                feedback_max_frames=args.feedback_max_frames,
                feedback_retention=args.feedback_retention,
            )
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
        if args.command == "hardware":
            from .hardware_check import inspect_hardware, print_hardware_report

            config = _load_selected_collection_config(args)
            return print_hardware_report(
                inspect_hardware(config),
                json_output=args.json,
            )
        if args.command in {
            "validate-config",
            "describe",
            "verify-xair",
            "describe-xair",
            "prepare-xair",
        }:
            return _run_system_command(
                args.command,
                args.config,
                side=getattr(args, "side", None),
                output=getattr(args, "output", None),
            )
        return _run_collection_command(args)
    except KeyboardInterrupt:
        console.warning("Interrupted by operator")
        return 130
    except (ConfigError, ValueError, RuntimeError, OSError) as exc:
        console.failure(str(exc))
        return 2


def _run_system_command(
    command: str,
    path: Path,
    *,
    side: str | None = None,
    output: Path | None = None,
) -> int:
    config = load_system_config(path)
    if command == "validate-config":
        print(f"PASS {config.path}")
        return 0
    if command == "verify-xair":
        report = verify_xair_dependency(config)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "revision": report.revision,
                    "architecture": report.architecture,
                    "sdk_version": report.sdk_version,
                    "teleop_library": str(report.teleop_library),
                    "teleop_library_sha256": report.teleop_library_sha256,
                    "can_library": str(report.can_library),
                    "can_library_sha256": report.can_library_sha256,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if command == "describe-xair":
        if side is None:
            raise ValueError("describe-xair requires a side")
        print(json.dumps(describe_xair_side(config, side), indent=2, sort_keys=True))
        return 0
    if command == "prepare-xair":
        if output is None:
            raise ValueError("prepare-xair requires an output directory")
        print(json.dumps({"status": "PASS", "manifest": str(prepare_xair_assets(config, output))}))
        return 0
    print(json.dumps(_description_json(robot_description(config)), indent=2, sort_keys=True))
    return 0


def _run_collection_command(args: argparse.Namespace) -> int:
    try:
        config = _load_selected_collection_config(args)
    except ConfigError as exc:
        if (
            args.command == "panel"
            and getattr(args, "config", None) is None
            and getattr(args, "side", None) is None
            and str(exc).startswith("record_camera_roles are disabled in System config:")
        ):
            fallback = Path(__file__).resolve().parents[2] / "configs/collection/right_only.toml"
            print(f"[INFO] Panel falling back to {fallback.name} ({exc})", flush=True)
            config = load_collection_config(fallback)
        else:
            raise
    command = args.command
    if command == "dataset":
        command = {
            "doctor": "dataset-doctor",
            "export-v21": "export-v21",
            "trim-leading-stillness": "trim-leading-stillness",
        }[args.dataset_command]
    if command == "validate-collection":
        print(f"PASS {config.path}")
        return 0
    if command == "describe-collection":
        contract = canonical_dataset_contract(config)
        print(
            json.dumps(
                {
                    "dataset_schema": DATASET_SCHEMA,
                    "repo_id_prefix": config.repo_id_prefix,
                    "fps": config.fps,
                    "teleoperation_sides": list(config.teleoperation_sides),
                    "record_camera_roles": list(config.record_camera_roles),
                    "features": contract.features(),
                    "collection_ready": config.collection_ready,
                    "collection_blockers": list(config.collection_blockers),
                    "reset": {
                        "before_collection": config.reset_policy.before_collection,
                        "after_save": config.reset_policy.after_save,
                        "after_discard": config.reset_policy.after_discard,
                    },
                    "leading_stillness": {
                        "enabled": config.leading_stillness.enabled,
                        "reference_frames": config.leading_stillness.reference_frames,
                        "motion_frames": config.leading_stillness.motion_frames,
                        "preroll_frames": config.leading_stillness.preroll_frames,
                        "action_thresholds": list(config.leading_stillness.action_thresholds),
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if command == "panel":
        from .panel import L1OperatorPanelAdapter
        from .web_workspace import serve_openarm_workspace

        adapter = L1OperatorPanelAdapter(config.repo_root, config.path)
        return serve_openarm_workspace(
            adapter,
            bind=adapter.panel_bind,
            port=adapter.panel_port,
        )
    if command == "collect":
        from .collection.managed import collect_managed_session

        experiment = args.experiment or args.legacy_experiment
        if experiment is None:
            raise ValueError("collect requires an experiment")
        collect_managed_session(
            config,
            experiment=experiment,
            task=args.task,
        )
        return 0
    if command == "reset":
        from .collection.managed import reset_managed_teleoperation

        reset_managed_teleoperation(config)
        return 0
    if command == "trim-leading-stillness":
        from .collection.migration import trim_leading_stillness_dataset

        result = trim_leading_stillness_dataset(
            config,
            source_experiment=args.source_experiment,
            target_experiment=args.target_experiment,
            dry_run=args.dry_run,
            episode_completed=lambda episode: console.emit(
                "INFO",
                f"Rebuilt episode {episode.episode_index}: "
                f"trimmed {episode.trimmed_frames} of {episode.source_frames} frames",
                stream=sys.stderr if args.json else sys.stdout,
            ),
        )
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            console.success(
                "Leading-stillness trim plan ready"
                if args.dry_run
                else "Leading-stillness migration complete"
            )
            console.info(
                f"Dataset · source={result['source_experiment']} "
                f"· target={result['target_experiment']} · episodes={result['episodes']}"
            )
            console.info(
                f"Frames · source={result['source_frames']} "
                f"· trimmed={result['trimmed_frames']} · output={result['output_frames']}"
            )
        return 0

    identity = identity_from_config(config, args.experiment)
    expected_provenance = provenance_from_config(config)
    if command == "dataset-doctor":
        state = inspect_direct_dataset(identity, expected_provenance=expected_provenance)
        if state.total_episodes == 0:
            raise ValueError(f"canonical dataset does not exist: {identity.target_root}")
        report = standard_dataset_report(
            robot="vlai-l1",
            experiment=args.experiment,
            root=str(identity.target_root),
            repo_id=identity.repo_id,
            episodes=state.total_episodes,
            frames=state.total_frames,
            tasks=[state.task],
        )
        print_dataset_report(report, json_output=args.json)
        return 0
    result = export_v21_dataset(
        source=identity,
        target_root=config.v21_root_for(args.experiment),
        repo_id=config.repo_id_for(args.experiment, derivative="v2.1"),
        expected_provenance=expected_provenance,
    )
    report = standard_export_report(
        robot="vlai-l1",
        experiment=args.experiment,
        result=result,
    )
    print_export_report(report, json_output=args.json)
    return 0


def _load_selected_collection_config(args: argparse.Namespace):
    path = args.config
    selected_side = args.side or "bimanual"
    if path is None:
        path = _RIGHT_COLLECTION_CONFIG if selected_side == "right" else _DEFAULT_COLLECTION_CONFIG
    config = load_collection_config(path)
    expected_sides = ("right",) if selected_side == "right" else ("left", "right")
    if args.side is not None and config.teleoperation_sides != expected_sides:
        raise ValueError(
            f"--side {selected_side} does not match collection config sides "
            f"{config.teleoperation_sides}"
        )
    return config


def _run_xair_observer(args: argparse.Namespace) -> int:
    if args.samples <= 0:
        raise ValueError("samples must be a positive integer")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    config = load_system_config(args.config)
    snapshots: list[dict[str, object]] = []
    with XAirStateReceiver(config) as receiver:
        if args.side == "bimanual":
            first_sequence: int | None = None
            first_monotonic_ns: int | None = None
            observation = None
            action = None
            for _ in range(args.samples):
                sample = receiver.receive(timeout_s=args.timeout)
                if sample is None:
                    raise TimeoutError("timed out waiting for paired x_air state")
                observation, action = sample
                if first_sequence is None:
                    first_sequence = observation.metadata.source_sequence
                    first_monotonic_ns = observation.metadata.monotonic_ns
            assert observation is not None
            assert action is not None
            assert first_sequence is not None
            assert first_monotonic_ns is not None
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "mode": "bimanual",
                        "sample_count": args.samples,
                        "first_source_sequence": first_sequence,
                        "last_source_sequence": observation.metadata.source_sequence,
                        "first_monotonic_ns": first_monotonic_ns,
                        "last_monotonic_ns": observation.metadata.monotonic_ns,
                        "observation_deg": dict(observation.values),
                        "action_deg": dict(action.values),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        for _ in range(args.samples):
            deadline = time.monotonic() + args.timeout
            while True:
                remaining = max(0.0, deadline - time.monotonic())
                packet = receiver.receive_packet(timeout_s=remaining)
                if packet is None:
                    raise TimeoutError(f"timed out waiting for x_air {args.side} state")
                if packet.side == args.side:
                    break
            snapshots.append(
                {
                    "side": packet.side,
                    "source_sequence": packet.source_sequence,
                    "monotonic_ns": packet.monotonic_ns,
                    "leader_deg": {
                        motor: math.degrees(value)
                        for motor, value in zip(MOTOR_NAMES, packet.leader_radians, strict=True)
                    },
                    "follower_deg": {
                        motor: math.degrees(value)
                        for motor, value in zip(MOTOR_NAMES, packet.follower_radians, strict=True)
                    },
                }
            )
    print(json.dumps({"status": "PASS", "samples": snapshots}, indent=2, sort_keys=True))
    return 0


def _run_camera_check(args: argparse.Namespace) -> int:
    from .camera_bridge import check_camera_source
    from .camera_ipc import RawCameraBridgeClient
    from .camera_service import CameraServiceController

    config = load_system_config(args.config)
    CameraServiceController(config).start()
    with RawCameraBridgeClient(config) as cameras:
        report = check_camera_source(
            config,
            cameras,
            sample_count=args.samples,
            timeout_s=args.timeout,
        )
    print(
        json.dumps(
            {
                "status": "PASS",
                "sample_count": report.sample_count,
                "elapsed_s": report.elapsed_s,
                "effective_fps": report.effective_fps,
                "max_pair_skew_ms": report.max_pair_skew_ms,
                "streams": {
                    role: {
                        "device_id": stream.device_id,
                        "first_sequence": stream.first_sequence,
                        "last_sequence": stream.last_sequence,
                        "shape": stream.shape,
                        "configured_fps": stream.configured_fps,
                    }
                    for role, stream in report.streams.items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _run_camera_service_command(args: argparse.Namespace) -> int:
    from .camera_service import CameraServiceController, run_camera_service

    config = load_system_config(args.config)
    if args.command == "camera-service-run":
        return run_camera_service(config)
    controller = CameraServiceController(config)
    if args.action == "start":
        console.step("Starting or verifying persistent camera service")
        status = controller.start()
        enabled_camera_count = sum(stream.enabled for stream in config.cameras.streams)
        console.success(
            f"{enabled_camera_count}-camera service ready · preview port "
            f"{config.camera_preview.port} "
            f"· pid {status.pid}"
        )
    elif args.action == "stop":
        console.step("Stopping persistent camera service")
        status = controller.stop()
        console.success("Persistent camera service stopped")
    elif args.action == "logs":
        print(controller.log_tail())
        return 0
    else:
        status = controller.status()
        (console.success if status.healthy else console.info)(status.detail)
    print(
        json.dumps(
            {
                "status": "PASS" if status.healthy else "STOPPED",
                "running": status.running,
                "healthy": status.healthy,
                "pid": status.pid,
                "preview": (f"http://{config.camera_preview.bind}:{config.camera_preview.port}"),
                "raw_socket": str(config.camera_preview.bridge_socket_path),
                "log": str(status.log_path),
                "detail": status.detail,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if args.action != "status" or status.healthy else 1


def _run_task_command(args):
    if args.task_command == "record-park":
        from .parking_pose import capture_parking_pose
        from .task_definition import load_task

        config = load_system_config(args.config)
        task = load_task(config, args.task, require_start_pose=False) if args.task else None
        path = capture_parking_pose(config, task=task, teleop=args.teleop)
        print(json.dumps({"saved": str(path)}))
        return 0
    if args.task_command in ("status", "policy", "finish", "park", "shutdown"):
        from .task_runtime import volatile_task_session, wipe_board_run

        session = args.session
        volatile = volatile_task_session(session)
        session = volatile if volatile.is_dir() else wipe_board_run(session)
        status_path = session / "task-status.json"
        status = json.loads(status_path.read_text())
        if args.task_command == "status":
            # A saved file alone never proves a resident owner is still alive.
            import os
            from contextlib import suppress

            pid = status.get("owner_pid")
            native = status.get("native") or {}
            stamp = native.get("monotonic_ns", 0)
            try:
                # A sudo-owned controller can exist without signal permission.
                # Still require fresh controller feedback below.
                with suppress(PermissionError):
                    os.kill(int(pid), 0)
                alive = 0 <= time.monotonic_ns() - stamp < 1_000_000_000
            except (OSError, TypeError, ValueError):
                alive = False
            status["owner_observed_live"] = alive
            print(json.dumps(status, indent=2))
            return 0 if alive else 1
        if status.get("phase") == "stopped":
            raise ValueError("task session is stopped")
        if args.task_command == "park":
            native = status.get("native") or {}
            if not 0 <= time.monotonic_ns() - native.get("monotonic_ns", 0) < 1_000_000_000:
                raise ValueError("parking requires fresh task owner status")
        request = {"operation": args.task_command}
        if args.task_command == "policy":
            request["actions"] = args.actions
        import os
        import tempfile

        fd, temporary_name = tempfile.mkstemp(prefix=".request-", dir=session)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(request, stream)
                stream.write("\n")
            os.link(temporary, session / "request.json")  # atomic, create-only
        finally:
            temporary.unlink()
        print(json.dumps({"submitted": request, "session": str(args.session)}))
        return 0

    from .start_pose import CaptureSpec, capture_pose, import_task_pose
    from .task_definition import load_task
    from .task_runtime import (
        persist_task_session,
        render_task_spec,
        volatile_task_session,
        wipe_board_run,
    )
    from .teleoperation.automatic import run_automatic

    config = load_system_config(args.config)
    task = load_task(config, args.task, require_start_pose=args.task_command == "start")
    policy = json.loads(task.automatic_policy.read_text())
    render_task_spec(config, policy, task)
    if args.task_command == "check":
        print(
            json.dumps(
                {
                    "task": task.id,
                    "code_validation": "passed",
                    "start_recorded": task.pose is not None,
                    "start_pose": str(task.start_pose),
                    "checkpoint": task.expected_checkpoint,
                    "hardware_commissioned": False,
                },
                indent=2,
            )
        )
    elif args.task_command == "record-start":
        spec = CaptureSpec.load(task.root / "configs/tasks/pose_capture.json")
        record = capture_pose(config, spec, task_id=task.id, replace=args.replace)
        print(json.dumps({"saved": str(task.start_pose), "follower_deg": record["follower_deg"]}))
    elif args.task_command == "import-start":
        record = import_task_pose(config, task.id, args.source)
        print(json.dumps({"saved": str(task.start_pose), "provenance": record["provenance"]}))
    else:
        output = args.output
        volatile = volatile_task_session(output)
        if volatile.parent.exists():
            raise ValueError(f"temporary task session already exists for {output}")
        if persist_task_session(task):
            if task.id in {"wipe-board", "wipe-board-unified"}:
                output = wipe_board_run(output, next_run=True)
            report = run_automatic(config, task.automatic_policy, output, mode="task", task=task)
        else:
            from shutil import rmtree

            if output.exists() or output.is_symlink():
                raise ValueError(f"task session already exists: {output}")
            volatile.parent.mkdir(parents=True, mode=0o755)
            try:
                report = run_automatic(
                    config, task.automatic_policy, volatile, mode="task", task=task
                )
            finally:
                rmtree(volatile.parent)
        return 0 if report["disabled_verified"] else 1
    return 0


def _description_json(description: RobotDescription) -> dict[str, object]:
    return {
        "robot_id": description.robot_id,
        "topology_id": description.topology_id,
        "observation_features": [feature.__dict__ for feature in description.observation_features],
        "action_features": [feature.__dict__ for feature in description.action_features],
        "teleoperation_ready": description.teleoperation_ready,
        "teleoperation_blockers": list(description.teleoperation_blockers),
        "command_ready": description.command_ready,
        "command_blockers": list(description.command_blockers),
        "camera_roles": list(description.camera_roles),
        "collection_ready": description.collection_ready,
    }


if __name__ == "__main__":
    raise SystemExit(main())
