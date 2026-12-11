"""OpenArm adapter for the reusable embodied-ops Operator Panel."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import Any

from embodied_ops import (
    CollectionTaskLibrary,
    TaskCatalog,
    load_task_catalog,
    register_task_prompt,
    validate_experiment_name,
)
from embodied_ops.operator_panel import (
    PANEL_CATALOG_SCHEMA_VERSION,
    PanelCapabilities,
    WorkflowLaunch,
    combobox_field,
    fetch_camera_health,
    option,
    order_workflow_forms,
    select_field,
    standard_camera_controls,
    standard_core_workflows,
    standard_panel_product,
    text_field,
)

from .collection.configuration import load_collection_config
from .collection.interaction import L1_COLLECTION_INTERACTION
from .collection.schema import normalize_task
from .configuration import ConfigError
from .remote_inference import INFERENCE_PROFILES


class L1OperatorPanelAdapter:
    """Expose collection and dataset workflows from tracked readiness."""

    def __init__(self, repo_root: Path, collection_config: Path) -> None:
        self.repo_root = repo_root.expanduser().resolve()
        self.collection_config = load_collection_config(collection_config)
        if self.collection_config.repo_root != self.repo_root:
            raise ValueError("panel repo_root does not own the collection config")
        self.capabilities = PanelCapabilities(camera=self, registration=self)
        self.panel_bind = self.collection_config.system.operator_panel.bind
        self.panel_port = self.collection_config.system.operator_panel.port

    def catalog(self) -> dict[str, Any]:
        config = self.collection_config
        prompt_catalogs = self._prompt_catalogs()
        preview_port = config.system.camera_preview.port
        config_reference = self._reference(config.path)
        collection_options, experiment_options = self._collection_options()
        collection_field = select_field(
            "config",
            "Collection config",
            collection_options,
            default=config_reference,
        )
        dataset_fields = [
            collection_field,
            combobox_field(
                "experiment",
                "Experiment",
                experiment_options,
                placeholder="fruit_placement_v1",
                help_text="Select an existing canonical dataset or enter its exact name.",
                depends_on="config",
            ),
        ]
        workflows = standard_core_workflows(
            hardware_fields=[collection_field],
            collect_fields=[
                collection_field,
                combobox_field(
                    "experiment",
                    "Experiment",
                    experiment_options,
                    placeholder="fruit_placement_v1",
                    help_text=(
                        "Select an existing experiment to append episodes, or type "
                        "a new name to create one."
                    ),
                    depends_on="config",
                ),
                combobox_field(
                    "task",
                    "Task prompt",
                    [
                        option(task.prompt, f"{task.task_id} · {task.distribution.upper()}")
                        for catalog in prompt_catalogs
                        for task in catalog.tasks
                    ],
                    placeholder="place the fruit in the bowl",
                    help_text=(
                        "Select a tracked training prompt or type an exact new prompt. "
                        "One experiment may contain episodes from multiple prompts."
                    ),
                ),
            ],
            reset_fields=[collection_field],
            dataset_fields=dataset_fields,
            reset_confirm=(
                "This moves the selected leader/follower arm pair(s). "
                "Confirm the workspace is clear?"
            ),
        )
        workflows = order_workflow_forms(
            [
                *workflows,
                _teleop_workflow(),
                _skill_server_workflow(),
                _inference_workflow(prompt_catalogs),
                _validate_workflow(collection_options, config_reference),
            ]
        )
        return {
            "schema_version": PANEL_CATALOG_SCHEMA_VERSION,
            "product": standard_panel_product("OpenArm"),
            "cameras": [
                {
                    "id": stream.role,
                    "label": _camera_label(stream.role),
                    "port": preview_port,
                    "path": f"/{stream.role}.mjpg",
                }
                for stream in config.system.cameras.streams
                if stream.enabled
            ],
            "camera_controls": standard_camera_controls(
                stop_confirm="Stop the persistent read-only camera service?"
            ),
            "workflows": workflows,
            "registrations": [_prompt_registration(prompt_catalogs, self.repo_root)],
            "configuration_types": [],
            "configuration_groups": [
                {
                    "label": "Tracked configuration",
                    "items": [
                        option(config_reference, "Collection"),
                        option(self._reference(config.system.path), "System"),
                    ],
                },
                {
                    "label": "Registered prompts",
                    "items": [
                        option(
                            task.prompt,
                            f"{task.task_id} · {task.distribution.upper()}",
                        )
                        for catalog in prompt_catalogs
                        for task in catalog.tasks
                    ],
                },
            ],
        }

    def camera_health(self) -> dict[str, Any]:
        return fetch_camera_health(self.collection_config.system.camera_preview.port)

    def build_launch(self, workflow: str, values: dict[str, Any]) -> WorkflowLaunch:
        if not isinstance(values, dict):
            raise ValueError("workflow values must be an object")
        if workflow == "teleop":
            side = str(values.get("side", "both")).strip().lower()
            if side not in {"both", "left", "right"}:
                raise ValueError("teleop side must be both, left, or right")
            from .configuration import load_system_config
            from .teleoperation.openarm_oss import (
                DEFAULT_OPENARM_BIN,
                DEFAULT_OPENARM_BRINGUP,
                DEFAULT_OPENARM_CONFIG,
            )

            sys_cfg = load_system_config(self.collection_config.system.path)
            ft_flag = "" if sys_cfg.ft_sensor.enabled else " --no-right-ft"
            repo_root = Path(__file__).resolve().parents[2]
            cmd_line = (
                f"cd {shlex.quote(str(repo_root))} && "
                "([[ -d /run/openarm && -w /run/openarm ]] || sudo install -d -m 0777 /run/openarm) && "
                f"{DEFAULT_OPENARM_BRINGUP} && "
                'RUN_PREFIX=""; '
                f'if [[ "$EUID" -ne 0 ]] && [[ "$(ulimit -r 2>/dev/null || echo 0)" -lt {sys_cfg.teleoperation.rt_priority} ]] && sudo -n true 2>/dev/null; then RUN_PREFIX="sudo"; fi; '
                f"exec $RUN_PREFIX stdbuf -oL -eL {DEFAULT_OPENARM_BIN} "
                f"--config {DEFAULT_OPENARM_CONFIG} "
                f"--side {side} --mode teleop "
                f"--home-first --park-on-exit{ft_flag} "
                f"--vl1s-socket {sys_cfg.teleoperation.state_socket_path} "
                f"--control-socket /run/openarm/openarm-control.sock "
                f"--rt-priority {sys_cfg.teleoperation.rt_priority}"
            )
            return WorkflowLaunch(
                "teleop",
                f"teleop:{side}",
                ("bash", "-euo", "pipefail", "-c", cmd_line),
            )
        if workflow == "skill-server":
            backend = str(values.get("backend", "sim")).strip().lower()
            if backend not in {"sim", "real"}:
                raise ValueError("skill-server backend must be sim or real")
            return self._build_skill_server_launch("skill-server", backend)
        if workflow == "control-sim":
            return self._build_skill_server_launch("control-sim", "sim")
        if workflow == "control-real":
            return self._build_skill_server_launch("control-real", "real")
        if workflow == "inference":
            allowed_keys = {"weights", "task", "mode"}
            unknown = set(values) - allowed_keys
            if unknown:
                raise ValueError(f"unknown inference fields: {', '.join(sorted(unknown))}")
            profile = str(values.get("weights", "")).strip()
            if profile not in INFERENCE_PROFILES:
                raise ValueError(
                    f"inference profile must be one of: {', '.join(sorted(INFERENCE_PROFILES))}"
                )
            mode = str(values.get("mode", "run")).strip().lower()
            if mode not in {"run", "dry-run"}:
                raise ValueError("inference mode must be run or dry-run")
            if mode == "dry-run":
                return WorkflowLaunch(
                    "inference",
                    f"inference:dry-run:{profile}",
                    (sys.executable, "-u", "-m", "openarm_runtime.cli", "infer", "status"),
                )
            return WorkflowLaunch(
                "inference",
                f"inference:{profile}",
                (sys.executable, "-u", "-m", "openarm_runtime.cli", "infer", "start", profile),
            )
        if workflow == "camera":
            if set(values) != {"action"} or values["action"] not in {"start", "stop"}:
                raise ValueError("camera workflow requires action start or stop")
            action = str(values["action"])
            return WorkflowLaunch(
                workflow,
                f"camera:{action}",
                (str(self.repo_root / "scripts/camera_service.sh"), action),
            )
        if workflow == "collect":
            if set(values) == {"config", "task_id"}:
                selected_config = self._selected_collection_config(values["config"])
                task_entry = CollectionTaskLibrary(self.repo_root).resolve_task(
                    _text(values["task_id"], "task_id")
                )
                experiment_raw = task_entry["collection"]
                task_raw = task_entry["prompt"]
            elif set(values) == {"config", "experiment", "task"}:
                selected_config = self._selected_collection_config(values["config"])
                experiment_raw = values["experiment"]
                task_raw = values["task"]
            else:
                raise ValueError("collect requires config and task_id (or experiment and task)")
            if not selected_config.collection_ready:
                blockers = ", ".join(selected_config.collection_blockers)
                raise RuntimeError(f"live collection is unavailable: {blockers}")
            experiment = validate_experiment_name(_text(experiment_raw, "experiment"))
            task = normalize_task(task_raw)
            return WorkflowLaunch(
                workflow,
                f"collect:{experiment}",
                (
                    str(self.repo_root / "scripts/collect.sh"),
                    "--config",
                    str(selected_config.path),
                    "--task",
                    task,
                    experiment,
                ),
                input_actions=L1_COLLECTION_INTERACTION.input_actions,
            )
        if workflow in {
            "hardware",
            "validate-collection",
            "reset",
            "dataset-doctor",
            "export-v21",
        }:
            expected_keys = {"config"}
            if workflow in {"dataset-doctor", "export-v21"}:
                expected_keys.add("experiment")
            if set(values) != expected_keys:
                joined = ", ".join(sorted(expected_keys))
                raise ValueError(f"{workflow} requires exactly {joined}")
            selected_config = self._selected_collection_config(values["config"])
        if workflow in {"hardware", "validate-collection", "reset"}:
            if set(values) != {"config"}:
                raise ValueError(f"{workflow} requires exactly config")
            return WorkflowLaunch(
                workflow,
                workflow,
                (
                    sys.executable,
                    "-m",
                    "openarm_runtime.cli",
                    workflow,
                    "--config",
                    str(selected_config.path),
                ),
            )
        if workflow in {"dataset-doctor", "export-v21"}:
            experiment = validate_experiment_name(_text(values["experiment"], "experiment"))
            return WorkflowLaunch(
                workflow,
                f"{workflow}:{experiment}",
                (
                    sys.executable,
                    "-m",
                    "openarm_runtime.cli",
                    "dataset",
                    "doctor" if workflow == "dataset-doctor" else "export-v21",
                    "--config",
                    str(selected_config.path),
                    experiment,
                ),
            )
        raise ValueError(f"unknown operator workflow: {workflow!r}")

    def register(self, registration: str, values: dict[str, Any]) -> dict[str, Any]:
        if registration != "prompt":
            raise ValueError(f"unknown registration: {registration!r}")
        required = {"catalog", "task_id", "prompt", "distribution"}
        if set(values) != required:
            raise ValueError(
                "prompt registration requires catalog, task_id, prompt, and distribution"
            )
        prompt = normalize_task(values["prompt"])
        target = register_task_prompt(
            self._prompt_catalog_path(_text(values["catalog"], "catalog")),
            task_id=_text(values["task_id"], "task_id"),
            prompt=prompt,
            distribution=_text(values["distribution"], "distribution"),
            repo_root=self.repo_root,
        )
        return {
            "created": self._reference(target),
            "activate": {"panel": "collect", "values": {"task": prompt}},
        }

    def _reference(self, path: Path) -> str:
        try:
            return path.relative_to(self.repo_root).as_posix()
        except ValueError:
            return str(path)

    def _prompt_catalogs(self) -> tuple[TaskCatalog, ...]:
        return tuple(
            load_task_catalog(path, repo_root=self.repo_root)
            for path in sorted((self.repo_root / "configs/tasks").glob("*/catalog.json"))
        )

    def _prompt_catalog_path(self, value: str) -> Path:
        candidate = (self.repo_root / value).resolve()
        allowed = (self.repo_root / "configs/tasks").resolve()
        if (
            not candidate.is_relative_to(allowed)
            or candidate.name != "catalog.json"
            or not candidate.is_file()
        ):
            raise ValueError("prompt catalog must be a catalog.json under configs/tasks")
        load_task_catalog(candidate, repo_root=self.repo_root)
        return candidate

    def _collection_options(self) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        collection_options = []
        experiment_options = []
        for path in sorted((self.repo_root / "configs/collection").glob("*.toml")):
            try:
                config = load_collection_config(path)
            except ConfigError as exc:
                if not str(exc).startswith("record_camera_roles are disabled in System config:"):
                    raise
                # A retired camera contract must not prevent the active panel
                # from offering its valid collection configuration.
                continue
            if config.repo_root != self.repo_root:
                raise ValueError("panel repo_root does not own the collection config")
            reference = self._reference(config.path)
            collection_options.append(option(reference, path.stem))
            if not config.dataset_root.is_dir():
                continue
            for dataset in sorted(config.dataset_root.iterdir(), key=lambda item: item.name):
                if not dataset.is_dir() or dataset.name.startswith("."):
                    continue
                try:
                    experiment = validate_experiment_name(dataset.name)
                except ValueError:
                    continue
                experiment_options.append(option(experiment, experiment, depends_value=reference))
        return collection_options, experiment_options

    def _build_skill_server_launch(self, workflow: str, backend: str) -> WorkflowLaunch:
        if backend == "sim":
            return WorkflowLaunch(
                workflow,
                f"{workflow}:sim",
                (
                    sys.executable,
                    "-u",
                    "-m",
                    "openarm_runtime.cli",
                    "skill-server",
                    "--backend",
                    "sim",
                ),
            )
        from .configuration import load_system_config
        from .teleoperation.openarm_oss import (
            DEFAULT_OPENARM_BIN,
            DEFAULT_OPENARM_BRINGUP,
            DEFAULT_OPENARM_CONFIG,
        )

        sys_cfg = load_system_config(self.collection_config.system.path)
        ft_flag = "" if sys_cfg.ft_sensor.enabled else " --no-right-ft"
        repo_root = Path(__file__).resolve().parents[2]
        cmd_line = f"""
set -euo pipefail
cd {shlex.quote(str(repo_root))}
[[ -d /run/openarm && -w /run/openarm ]] || sudo install -d -m 0777 /run/openarm
{DEFAULT_OPENARM_BRINGUP}
RUN_PREFIX=()
if [[ "$EUID" -ne 0 ]] && [[ "$(ulimit -r 2>/dev/null || echo 0)" -lt {sys_cfg.teleoperation.rt_priority} ]] && sudo -n true 2>/dev/null; then
  RUN_PREFIX=(sudo)
fi
"${{RUN_PREFIX[@]}}" stdbuf -oL -eL {DEFAULT_OPENARM_BIN} \
  --config {DEFAULT_OPENARM_CONFIG} \
  --side both --mode policy-exec \
  --home-first --park-on-exit{ft_flag} \
  --policy-socket /run/openarm/openarm-policy.sock \
  --vl1s-socket {sys_cfg.teleoperation.state_socket_path} \
  --control-socket /run/openarm/openarm-control.sock \
  --rt-priority {sys_cfg.teleoperation.rt_priority} &
OPENARM_WRAP_PID=$!
SKILL_PID=""
cleanup() {{
  trap - INT TERM
  if [ -n "$SKILL_PID" ]; then kill -TERM "$SKILL_PID" 2>/dev/null || true; fi
  pkill -INT -f "^{DEFAULT_OPENARM_BIN}([[:space:]]|$)" 2>/dev/null || sudo -n pkill -INT -f "^{DEFAULT_OPENARM_BIN}([[:space:]]|$)" 2>/dev/null || true
  wait "$OPENARM_WRAP_PID" 2>/dev/null || true
  if [ -n "$SKILL_PID" ]; then wait "$SKILL_PID" 2>/dev/null || true; fi
}}
trap cleanup INT TERM
for _ in $(seq 1 120); do
  if ! kill -0 "$OPENARM_WRAP_PID" 2>/dev/null; then
    echo "[FAIL] openarm_unified_150hz exited during startup" >&2
    exit 1
  fi
  if [ -S /run/openarm/openarm-policy.sock ]; then
    break
  fi
  sleep 0.2
done
{sys.executable} -u -m openarm_runtime.cli skill-server --backend real &
SKILL_PID=$!
wait -n "$OPENARM_WRAP_PID" "$SKILL_PID" || true
cleanup
"""
        return WorkflowLaunch(
            workflow,
            f"{workflow}:real",
            ("bash", "-c", cmd_line),
        )

    def _selected_collection_config(self, value: Any):
        reference = _text(value, "config")
        candidate = (self.repo_root / reference).resolve()
        allowed = (self.repo_root / "configs/collection").resolve()
        if not candidate.is_relative_to(allowed) or candidate.suffix != ".toml":
            raise ValueError("config must be a repository TOML under configs/collection")
        if not candidate.is_file():
            raise FileNotFoundError(f"repository config is missing: {candidate}")
        config = load_collection_config(candidate)
        if config.repo_root != self.repo_root:
            raise ValueError("panel repo_root does not own the collection config")
        return config


def _teleop_workflow() -> dict[str, Any]:
    return {
        "id": "teleop",
        "label": "Teleop",
        "eyebrow": "TELEOPERATION",
        "title": "Run live teleoperation",
        "description": "Home leader/follower pairs and start 150 Hz teleoperation without recording.",
        "submit_label": "Start teleop",
        "tone": "danger",
        "confirm": "This moves the selected leader/follower arm pair(s). Confirm the workspace is clear?",
        "fields": [
            select_field(
                "side",
                "Arm pair",
                [
                    option("both", "Both arms"),
                    option("left", "Left arm"),
                    option("right", "Right arm"),
                ],
                default="both",
            )
        ],
    }


def _skill_server_workflow() -> dict[str, Any]:
    return {
        "id": "skill-server",
        "label": "Skill Server",
        "eyebrow": "CONTROL",
        "title": "Start OpenArm Skill Server",
        "description": "Start the HTTP Skill Server (sim or real policy-exec) for 3D View execution and Skills.",
        "submit_label": "Start Skill Server",
        "fields": [
            select_field(
                "backend",
                "Backend",
                [
                    option("sim", "Sim (dry-run)"),
                    option("real", "Real robot"),
                ],
                default="sim",
            )
        ],
    }


def _inference_workflow(prompt_catalogs: tuple[TaskCatalog, ...]) -> dict[str, Any]:
    profile_options = [
        option(name, f"{name} (:{profile.port} · {profile.protocol})")
        for name, profile in INFERENCE_PROFILES.items()
    ]
    task_options = [
        option(task.prompt, f"{task.task_id} · {task.distribution.upper()}")
        for catalog in prompt_catalogs
        for task in catalog.tasks
    ]
    return {
        "id": "inference",
        "label": "Inference",
        "eyebrow": "POLICY",
        "title": "Run policy inference",
        "description": "Start a configured remote 4090 inference profile or run a readiness check.",
        "submit_label": "Start inference",
        "fields": [
            select_field(
                "weights",
                "Policy profile",
                profile_options,
                default=profile_options[0]["value"] if profile_options else "",
            ),
            select_field(
                "task",
                "Task",
                task_options,
                required=False,
            ),
            select_field(
                "mode",
                "Mode",
                [option("run", "Run"), option("dry-run", "Dry run")],
                default="run",
                required=False,
            ),
        ],
    }


def _validate_workflow(
    config_options: list[dict[str, str]], config_reference: str
) -> dict[str, Any]:
    return {
        "id": "validate-collection",
        "label": "Config check",
        "eyebrow": "CONFIGURATION",
        "title": "Validate collection contract",
        "description": "Validate tracked collection and System configuration.",
        "submit_label": "Validate",
        "fields": [
            select_field(
                "config",
                "Collection config",
                config_options,
                default=config_reference,
            )
        ],
    }


def _prompt_registration(
    catalogs: tuple[TaskCatalog, ...],
    repo_root: Path,
) -> dict[str, Any]:
    return {
        "id": "prompt",
        "label": "Prompts",
        "eyebrow": "TASK REGISTRY",
        "title": "Register a collection prompt",
        "description": "Create one validated prompt record without replacing existing data.",
        "submit_label": "Register prompt",
        "confirm": "Register this prompt in the repository?",
        "fields": [
            select_field(
                "catalog",
                "Catalog",
                [
                    option(
                        catalog.path.relative_to(repo_root).as_posix(),
                        catalog.catalog_id,
                    )
                    for catalog in catalogs
                ],
            ),
            text_field("prompt", "Prompt", placeholder="place the fruit in the bowl"),
            {
                **text_field("task_id", "Task ID", placeholder="place_fruit_in_bowl"),
                "derive_from": "prompt",
                "transform": "snake_case",
            },
            select_field(
                "distribution",
                "Distribution",
                [option("train", "Train"), option("ood", "OOD")],
                default="train",
            ),
        ],
    }


def _camera_label(role: str) -> str:
    return {
        "wrist_left": "Left wrist",
        "wrist_right": "Right wrist",
        "agent": "Agent 1",
        "agent_2": "Agent 2",
        "agent_3": "Agent 3",
        "agent_4": "Agent 4",
        "agent_5": "Agent 5",
    }.get(role, role)


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be normalized non-empty text")
    return value
