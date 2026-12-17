"""Frame-exact human review, offline motion proposals and an upload-free VLM interchange."""

import itertools
import json
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from embodied_ops.export_queue import RECORDING_ID_RE, lock_recording

from .raw_index import append_event, iter_rows, publish, read_frame
from .schema import normalize_task


def manifest(take):
    doc = json.loads((take / "episode.json").read_text())
    if doc["bag_id"] != take.name or not RECORDING_ID_RE.fullmatch(take.name):
        raise ValueError("Invalid recording identity")
    return doc


def annotations(take):
    manifest(take)
    return take.parents[2] / "annotations" / take.name


def active_recording(root):
    try:
        info = json.loads((root / ".active_recording.json").read_text())
    except FileNotFoundError:
        return None
    if not 0 <= time.time_ns() - info["updated_ns"] < 3_000_000_000:
        return None
    return info


def mark(take):
    active = active_recording(take.parents[2])
    if (
        not active
        or active["bag_id"] != take.name
        or active["experiment"] != take.parent.name
        or manifest(take)["status"] != "recording"
    ):
        raise ValueError("Recording changed or stopped")
    event = {"kind": "mark", "t_ns": time.monotonic_ns(), "frame": active["acquired"]}
    append_event(take, event, sync=True)
    return event


def segment(start, end, prompt, source="manual", confidence=1.0):
    return {
        "id": uuid4().hex,
        "start_frame": int(start),
        "end_frame": int(end),
        "task_prompt": prompt,
        "label": "uncertain",
        "keep": False,
        "confidence": confidence,
        "source": source,
        "reviewed": False,
    }


def validate_segments(items, count):
    if not isinstance(items, list):
        raise ValueError("Expected a segment list")
    ids = set()
    for item in items:
        if not isinstance(item, dict) or set(item) != set(segment(0, 1, "")):
            raise ValueError("Invalid segment fields")
        a, b = item["start_frame"], item["end_frame"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= count:
            raise ValueError(f"Invalid range [{a}, {b}) for {count} frames")
        if not isinstance(item["id"], str) or not item["id"] or item["id"] in ids:
            raise ValueError("Missing or duplicate segment ID")
        ids.add(item["id"])
        if (
            item["label"] not in ("success", "failure", "reset", "uncertain")
            or item["source"] not in ("kinematic", "manual", "vlm", "marker")
            or type(item["confidence"]) not in (int, float)
            or not 0 <= item["confidence"] <= 1
            or type(item["keep"]) is not bool
            or type(item["reviewed"]) is not bool
            or normalize_task(item["task_prompt"]) != item["task_prompt"]
        ):
            raise ValueError("Invalid segment values")
    selected = sorted((i for i in items if i["keep"]), key=lambda i: i["start_frame"])
    for a, b in itertools.pairwise(selected):
        if a["end_frame"] > b["start_frame"]:
            raise ValueError("Selected segments overlap")
    return selected


def load_segments(take):
    path = annotations(take) / "segments.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"schema_version": 1, "bag_id": take.name, "revision": 0, "segments": []}


def save_segments(take, items, revision):
    with lock_recording(take.parents[2], take.name, exclusive=True):
        data = load_segments(take)
        if type(revision) is not int or revision != data["revision"]:
            raise RuntimeError("Revision conflict. Reload before saving.")
        m = manifest(take)
        if m["status"] not in ("recovered", "finalized"):
            raise ValueError("Recover interrupted recording first")
        validate_segments(items, m["sampled_frames"])
        data.update(segments=items, revision=revision + 1)
        folder = annotations(take)
        folder.mkdir(parents=True, exist_ok=True)
        publish(folder / "segments.json", data)
        return data


def signals(take):
    """One metadata pass, including source gaps on older takes without events."""
    m = manifest(take)
    n = m["sampled_frames"]
    if not n or m["status"] not in ("finalized", "recovered"):
        raise ValueError("Take is not ready for review")
    q = np.empty((n, 16))
    times = np.empty(n, dtype=np.int64)
    gaps = set()
    previous = None
    for i, row in enumerate(iter_rows(take, end_frame=n)):
        times[i] = row["t_ns"]
        q[i] = row["state"]
        timing = row.get("timing", {})
        seq = timing.get("camera_sequence")
        if i and (
            times[i] - times[i - 1] > 1.8e9 / m["fps"]
            or (previous and seq and any(seq[k] != previous[k] + 1 for k in previous))
        ):
            gaps.add(i)
        previous = seq
    markers = set()
    path = take / "events.jsonl"
    if path.exists():
        with path.open("rb") as events:
            for line in events:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                if event["kind"] == "mark":
                    markers.add(int(np.searchsorted(times, event["t_ns"])))
                elif (
                    event["kind"] in ("discontinuity", "reset_start", "reset_end")
                    and 0 < event["frame"] < n
                ):
                    gaps.add(event["frame"])
    dt = np.maximum(np.diff(times, prepend=times[0]) * 1e-9, 0.001)
    energy = np.zeros(n)
    edges = np.zeros(n, dtype=bool)
    for j in (0, 8):
        v = np.diff(q[:, j : j + 7], axis=0, prepend=q[:1, j : j + 7]) / dt[:, None]
        energy = np.maximum(energy, np.linalg.norm(v, axis=1))
        gripper = q[:, j + 7]
        low, high = np.percentile(gripper, [5, 95])
        if high - low >= 3:
            # Schmitt trigger, independent of left/right gripper sign.
            threshold = (high - low) * 0.3
            outside = np.flatnonzero((gripper <= low + threshold) | (gripper >= high - threshold))
            changes = np.diff(gripper[outside] > (low + high) / 2)
            edges[outside[1:][changes]] = True
    energy[list(gaps)] = 0
    energy = np.convolve(energy, np.ones(min(5, n)) / min(5, n), mode="same")
    return {
        "energy": energy.round(2).tolist(),
        "left": q[:, 7].round(2).tolist(),
        "right": q[:, 15].round(2).tolist(),
        "edges": np.flatnonzero(edges).tolist(),
        "gaps": sorted(gaps),
        "markers": sorted(markers),
    }


def propose_segments(take, curves=None):
    m = manifest(take)
    data = curves or signals(take)
    fps = m["fps"]
    energy = np.asarray(data["energy"])
    active = energy > max(4.0, min(15.0, np.percentile(energy, 20) * 3))
    active[data["edges"]] = True
    cuts = sorted({0, len(active), *data["gaps"], *data["markers"]})
    result = []
    for lo, hi in itertools.pairwise(cuts):
        moving = np.flatnonzero(active[lo:hi]) + lo
        marked = hi in data["markers"]
        if not len(moving):
            if marked:
                result.append(segment(lo, hi, m["task"], "marker", 0.4))
            continue
        groups = (
            [moving]
            if marked
            else np.split(moving, np.flatnonzero(np.diff(moving) > fps * 1.3) + 1)
        )
        for group in groups:
            if len(group) < max(2, round(fps * 0.15)) and not marked:
                continue
            a = max(lo, group[0] - round(fps * 0.25))
            b = min(hi, group[-1] + 1 + round(fps * 0.35))
            grasp = sum(a <= i < b for i in data["edges"])
            result.append(
                segment(
                    a,
                    b,
                    m["task"],
                    "marker" if marked else "kinematic",
                    0.9 if marked else 0.8 if grasp >= 2 else 0.45,
                )
            )
    return result


def export_segment_filmstrips(take, output=None):
    """Each column refers to one source frame. No external client or network use."""
    import io

    from PIL import Image, ImageDraw

    output = Path(output or annotations(take) / "filmstrips")
    output.mkdir(parents=True, exist_ok=True)
    data = load_segments(take)
    if not data["segments"]:
        raise ValueError("Save proposals or add a segment first")
    roles = ["agent", "wrist_right", "wrist_left"]
    strips = []
    for i, item in enumerate(data["segments"]):
        a, b = item["start_frame"], item["end_frame"]
        frames = np.linspace(a, b - 1, min(8, b - a), dtype=int).tolist()
        image = Image.new("RGB", (224 * len(frames), 528))
        draw = ImageDraw.Draw(image)
        for col, n in enumerate(frames):
            draw.text((224 * col + 8, 4), f"Frame {n}")
            for r, role in enumerate(roles):
                with Image.open(io.BytesIO(read_frame(take, role, n))) as frame:
                    image.paste(frame.resize((224, 168)), (224 * col, 24 + r * 168))
        name = f"segment-{i:04}.jpg"
        image.save(output / name, quality=88)
        strips.append({"id": item["id"], "file": name, "frames": frames})
    publish(
        output / "manifest.json",
        {
            **data,
            "strips": strips,
            "roles": roles,
            "instructions": "Return bag_id, revision and segments. Use original zero-based [start_frame,end_frame). Keep IDs and fields. Labels: success, failure, reset, uncertain. Only keep clear successes. Flag occluded outcomes for review.",
        },
    )
    return output


def import_ai(take, document):
    current = load_segments(take)
    if document["bag_id"] != take.name or document["revision"] != current["revision"]:
        raise RuntimeError("Wrong take or stale AI revision")
    by_id = {item["id"]: item for item in current["segments"]}
    for proposed in document["segments"]:
        item = by_id[proposed["id"]]
        item.update(
            {
                k: proposed[k]
                for k in ("start_frame", "end_frame", "label", "keep", "task_prompt", "confidence")
                if k in proposed
            }
        )
        item.update(source="vlm", reviewed=False)
    return save_segments(take, list(by_id.values()), current["revision"])
