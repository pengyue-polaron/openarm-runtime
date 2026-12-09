"""Build a prediction-only warmup from a real local sand-pouring recording."""

import json

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from vlai_l1_runtime.task_definition import FEATURES
from vlai_l1_runtime.unified_inference import UnifiedFeatures


def recorded_request(task, *, frame=30):
    dataset = task.root / f"data/datasets-right-only/pour_sand_{task.target_mass_g:g}g"
    info = json.loads((dataset / "meta/info.json").read_text())
    if tuple(info["features"]["observation.state"]["names"]) != FEATURES:
        raise ValueError("recorded joint order mismatch")
    meta = pq.read_table(dataset / "meta/episodes/chunk-000/file-000.parquet").to_pylist()[0]
    chunk, file = meta["data/chunk_index"], meta["data/file_index"]
    columns = [
        "observation.state",
        "observation.ft_wrench",
        "timestamp",
        "task_index",
        "episode_index",
    ]
    table = pq.read_table(
        dataset / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet", columns=columns
    )
    rows = [row for row in table.to_pylist() if row["episode_index"] == meta["episode_index"]][
        : frame + 1
    ]
    if len(rows) != frame + 1 or {r["task_index"] for r in rows} != {rows[0]["task_index"]}:
        raise ValueError("complete single-task recorded prefix required")
    tasks = pq.read_table(dataset / "meta/tasks.parquet").to_pylist()
    prompt = next(r["task"] for r in tasks if r["task_index"] == rows[0]["task_index"])
    if prompt != task.prompt:
        raise ValueError("recorded prompt differs from configured pouring task")
    state = np.asarray([r["observation.state"] for r in rows], np.float32)
    force = np.asarray([r["observation.ft_wrench"] for r in rows], np.float32)
    stamps = np.asarray([r["timestamp"] for r in rows], np.float64)
    if np.any(np.diff(stamps) <= 0) or not np.isfinite(stamps).all():
        raise ValueError("recorded timestamps must increase")
    features = UnifiedFeatures(task.features_directory)
    capacity = features.settings["capacity"]
    if len(rows) > capacity:
        raise ValueError("recorded prefix exceeds history capacity")
    history = np.zeros((capacity, 22), np.float32)
    previous = None
    for i, (joints, wrench) in enumerate(zip(state, force, strict=True)):
        history[i], previous = features.encode(joints, wrench, previous)
    short = np.concatenate([state, force], axis=-1)[-10:]
    short = np.pad(short, ((10 - len(short), 0), (0, 0)), mode="edge")
    dt = np.zeros(capacity, np.float32)
    dt[: len(rows)] = np.r_[1 / 30, np.diff(stamps)]
    mask = np.arange(capacity) < len(rows)
    payload = {
        "state": state[-1],
        "prompt": prompt,
        "joint_names": list(FEATURES),
        "position_unit": "degree",
        "target_mass_g": task.target_mass_g,
        "quantity_normalized": task.target_mass_g / 100,
        "short_state": short,
        "force_history_mask": np.ones(10, bool),
        "interaction_history": history,
        "interaction_dt": dt,
        "interaction_mask": mask,
        "interaction_force_mask": mask.copy(),
    }
    for camera, key in (("agent", "image"), ("wrist_right", "wrist_image")):
        prefix = f"videos/observation.images.{camera}"
        video = dataset / (
            f"{prefix}/chunk-{meta[prefix + '/chunk_index']:03d}/"
            f"file-{meta[prefix + '/file_index']:03d}.mp4"
        )
        target = meta[prefix + "/from_timestamp"] + stamps[-1] - stamps[0]
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            for decoded in container.decode(stream):
                if abs(float(decoded.time) - target) <= 1 / 60:
                    rgb = decoded.to_ndarray(format="rgb24")
                    height, width = rgb.shape[:2]
                    ratio = max(height / 224, width / 224)
                    size = (int(width / ratio), int(height / ratio))
                    canvas = Image.new("RGB", (224, 224))
                    canvas.paste(
                        Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR),
                        ((224 - size[0]) // 2, (224 - size[1]) // 2),
                    )
                    payload[key] = np.asarray(canvas).copy()
                    break
            else:
                raise ValueError(f"missing matching recorded image: {video}")
    return payload, str(dataset)
