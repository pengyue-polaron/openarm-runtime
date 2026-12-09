"""Replay held-out whiteboard frames through Unified without motor commands."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from vlai_l1_runtime.configuration import load_system_config
from vlai_l1_runtime.pi0_inference import Pi0Observation, Pi0PredictionClient, Pi0Spec
from vlai_l1_runtime.task_definition import FEATURES, load_task
from vlai_l1_runtime.task_runtime import check_target
from vlai_l1_runtime.unified_inference import UnifiedFeatures


def recorded_request(task, episode, frame):
    dataset = task.root / "data/datasets-right-only/wipe_board"
    info = json.loads((dataset / "meta/info.json").read_text())
    if tuple(info["features"]["observation.state"]["names"]) != FEATURES:
        raise ValueError("Recorded joint order mismatch")
    episodes = sorted((dataset / "meta/episodes").glob("chunk-*/*.parquet"))
    meta = next(
        row
        for file in episodes
        for row in pq.read_table(file).to_pylist()
        if row["episode_index"] == episode
    )
    chunk = meta["data/chunk_index"]
    file = meta["data/file_index"]
    columns = [
        "observation.state",
        "observation.ft_wrench",
        "observation.ft_time_delta_s",
        "timestamp",
        "frame_index",
        "episode_index",
    ]
    table = pq.read_table(
        dataset / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet", columns=columns
    )
    rows = sorted(
        (row for row in table.to_pylist() if row["episode_index"] == episode),
        key=lambda row: row["frame_index"],
    )[: frame + 1]
    if [row["frame_index"] for row in rows] != list(range(frame + 1)):
        raise ValueError("Replay requires a complete causal episode prefix")
    state = np.asarray([row["observation.state"] for row in rows], np.float32)
    measured = np.asarray([row["observation.ft_wrench"] for row in rows], np.float32)
    stamps = np.asarray([row["timestamp"] for row in rows], np.float64)
    offsets = np.asarray([row["observation.ft_time_delta_s"] for row in rows], np.float64)
    sensor_stamps = stamps + offsets.reshape(-1)
    if (
        not np.isfinite(np.r_[stamps, sensor_stamps]).all()
        or np.any(np.diff(stamps) <= 0)
        or np.any(np.diff(sensor_stamps) <= 0)
    ):
        raise ValueError("Replay joint and sensor timestamps must increase")
    latest = np.searchsorted(sensor_stamps, stamps, side="right") - 1
    valid = latest >= 0
    if np.any(latest > np.arange(len(rows))):
        raise ValueError("Replay force lookup would use a future row")
    force = np.zeros_like(measured)
    force[valid] = measured[latest[valid]]

    features = UnifiedFeatures(task.features_directory)
    capacity = features.settings["capacity"]
    if len(rows) > capacity:
        raise ValueError("Recorded prefix exceeds model capacity")
    history = np.zeros((capacity, 22), np.float32)
    previous = None
    for index, (joints, wrench) in enumerate(zip(state, force, strict=True)):
        history[index], previous = features.encode(joints, wrench, previous)
        if not valid[index]:
            history[index, :6] = 0
    short = np.concatenate([state, force], axis=-1)[-10:]
    left_pad = 10 - len(short)
    dt = np.zeros(capacity, np.float32)
    dt[: len(rows)] = np.r_[1 / 30, np.diff(stamps)]
    payload = {
        "state": state[-1],
        "prompt": task.prompt,
        "joint_names": list(FEATURES),
        "position_unit": "degree",
        "short_state": np.pad(short, ((left_pad, 0), (0, 0)), mode="edge"),
        "force_history_mask": np.pad(valid[-10:], (left_pad, 0)),
        "interaction_history": history,
        "interaction_dt": dt,
        "interaction_mask": np.arange(capacity) < len(rows),
        "interaction_force_mask": np.pad(valid, (0, capacity - len(rows))),
    }

    for camera, key in (("agent", "image"), ("wrist_right", "wrist_image")):
        prefix = f"videos/observation.images.{camera}"
        video = dataset / (
            f"{prefix}/chunk-{meta[prefix + '/chunk_index']:03d}/"
            f"file-{meta[prefix + '/file_index']:03d}.mp4"
        )
        timestamp = meta[prefix + "/from_timestamp"] + stamps[-1] - stamps[0]
        payload[key] = read_image(video, timestamp)
    return payload


def read_image(path, timestamp):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for frame in container.decode(stream):
            if frame.time is None or abs(float(frame.time) - timestamp) > 1 / 60:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            h, w = rgb.shape[:2]
            scale = max(h / 224, w / 224)
            resized = Image.fromarray(rgb).resize(
                (int(w / scale), int(h / scale)), Image.Resampling.BILINEAR
            )
            canvas = Image.new("RGB", (224, 224))
            canvas.paste(resized, ((224 - resized.width) // 2, (224 - resized.height) // 2))
            return np.asarray(canvas).copy()
    raise ValueError(f"No matching recorded image at {timestamp:g} s in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, default=42)
    parser.add_argument("--frame", type=int, nargs="+", default=[30, 90, 240])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = load_system_config(root / "configs/system/vlai_l1.toml")
    task = load_task(config, root / "configs/tasks/wipe-board-unified.json")
    spec = Pi0Spec.load(task.inference_spec, kind="unified")
    features_hash = hashlib.sha256(task.unified_features.read_bytes()).hexdigest()
    requests = [recorded_request(task, args.episode, frame) for frame in args.frame]
    with Pi0PredictionClient(spec, expected_kind="unified") as client:
        metadata = client.server_metadata
        if (
            metadata.get("checkpoint") != task.expected_checkpoint
            or metadata.get("task") != "wipe_board"
            or metadata.get("features_sha256") != features_hash
            or metadata.get("history_delivery") != "full_causal_prefix"
            or metadata.get("history_capacity") != 2048
        ):
            raise ValueError("Unified whiteboard checkpoint or feature contract mismatch")
        for frame, payload in zip(args.frame, requests, strict=True):
            start = time.monotonic()
            actions, _ = client.predict(Pi0Observation(payload, 0, 0))
            elapsed = time.monotonic() - start
            for action in actions:
                check_target(config, action)
            print(
                json.dumps(
                    {
                        "episode": args.episode,
                        "frame": frame,
                        "shape": list(actions.shape),
                        "history_rows": int(payload["interaction_mask"].sum()),
                        "roundtrip_s": round(elapsed, 4),
                        "motor_commands_sent": False,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
