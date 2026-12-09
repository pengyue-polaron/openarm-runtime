"""Warm Unified with a saved real observation; prediction only, no motor access."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from websockets.exceptions import InvalidHandshake

from vlai_l1_runtime.configuration import load_system_config
from vlai_l1_runtime.pi0_inference import (
    Pi0Observation,
    Pi0PredictionClient,
    Pi0Spec,
    unpack_message,
)
from vlai_l1_runtime.task_definition import load_task
from vlai_l1_runtime.task_runtime import check_target


def ready_client(spec):
    deadline = time.monotonic() + 180
    while True:
        client = Pi0PredictionClient(spec, expected_kind="unified")
        try:
            return client.__enter__()
        except (OSError, TimeoutError, EOFError, InvalidHandshake):
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="push-distance-unified")
    parser.add_argument(
        "--request",
        type=Path,
        help="Saved observation; defaults to the configured task distance.",
    )
    args = parser.parse_args()
    config = load_system_config(root / "configs/system/vlai_l1.toml")
    task = load_task(config, root / f"configs/tasks/{args.task}.json")
    if args.request is None and task.target_force_n is not None:
        from contact_replay import recorded_request

        payload, source = recorded_request(task)
    elif args.request is None and task.target_mass_g is not None:
        from pour_replay import recorded_request

        payload, source = recorded_request(task)
    else:
        retarget_saved_observation = False
        if args.request is None:
            args.request = root / (
                f"data/inference-validation-20261108/requests/unified-{task.distance_cm:g}cm.msgpack"
            )
            if not args.request.is_file():
                candidates = list(args.request.parent.glob("unified-*cm.msgpack"))
                if not candidates:
                    raise FileNotFoundError("no saved Unified observation for warmup")
                args.request = min(
                    candidates,
                    key=lambda path: abs(
                        float(path.stem.removeprefix("unified-").removesuffix("cm"))
                        - task.distance_cm
                    ),
                )
                retarget_saved_observation = True
        payload = unpack_message(args.request.read_bytes())
        source = str(args.request)
        if retarget_saved_observation:
            payload["target_distance_cm"] = task.distance_cm
            payload["prompt"] = task.prompt
    if task.target_force_n is not None:
        matching = (
            payload.get("target_force_n") == task.target_force_n
            and "quantity_normalized" not in payload
            and "target_distance_cm" not in payload
            and "target_mass_g" not in payload
        )
    elif task.target_mass_g is None:
        matching = payload.get("target_distance_cm") == task.distance_cm
    else:
        matching = (
            payload.get("target_mass_g") == task.target_mass_g
            and payload.get("quantity_normalized") == task.target_mass_g / 100
            and "target_distance_cm" not in payload
        )
    if not matching or payload["prompt"] != task.prompt:
        raise ValueError("warmup observation must match configured task target and prompt")
    spec = Pi0Spec.load(task.inference_spec, kind="unified")
    capacity = json.loads((task.features_directory / "features.json").read_text())["capacity"]
    # Preserve the measured prefix and add only masked zero padding.
    for key in (
        "interaction_history",
        "interaction_dt",
        "interaction_mask",
        "interaction_force_mask",
    ):
        value = np.asarray(payload[key])
        if len(value) > capacity:
            raise ValueError("saved history exceeds configured capacity")
        padding = [(0, capacity - len(value)), *[(0, 0)] * (value.ndim - 1)]
        payload[key] = np.pad(value, padding)
    observation = Pi0Observation(payload, 0, 0)
    client = ready_client(spec)
    try:
        if client.server_metadata.get("checkpoint") != task.expected_checkpoint:
            raise ValueError("Unified checkpoint identity mismatch")
        if client.server_metadata.get("history_delivery") != "full_causal_prefix":
            raise ValueError("Unified requires full causal history delivery")
        if client.server_metadata.get("history_capacity") != capacity:
            raise ValueError("Unified server/client history capacity mismatch")
        if task.target_mass_g is not None:
            expected_hash = hashlib.sha256(task.unified_features.read_bytes()).hexdigest()
            if (
                client.server_metadata.get("task") != "pour_sand"
                or client.server_metadata.get("features_sha256") != expected_hash
            ):
                raise ValueError("pouring server input contract mismatch")
        if task.target_force_n is not None:
            expected_hash = hashlib.sha256(task.unified_features.read_bytes()).hexdigest()
            if (
                client.server_metadata.get("task") != "contact_force"
                or client.server_metadata.get("features_sha256") != expected_hash
            ):
                raise ValueError("contact server input contract mismatch")
        for index in range(2):
            started = time.monotonic()
            actions, _ = client.predict(observation)
            for row in actions:
                check_target(config, row)
            print(
                json.dumps(
                    {
                        "model": Path(task.expected_checkpoint["path"]).name,
                        "source": source,
                        "saved_observation": True,
                        "history_capacity": capacity,
                        "motor_commands_sent": False,
                        "pass": index + 1,
                        "shape": list(actions.shape),
                        "roundtrip_s": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
