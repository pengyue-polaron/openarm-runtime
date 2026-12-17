"""64-bit row offsets and crash recovery for OpenArm's append-only raw streams."""

import fcntl
import json
import math
import os
import struct
import time
from contextlib import contextmanager
from pathlib import Path

from embodied_ops import atomic_write_json
from embodied_ops.artifacts import atomic_output_file
from embodied_ops.export_queue import sync_path

OFFSET = struct.Struct("<Q")


def publish(path, payload):
    atomic_write_json(path, payload)
    sync_path(path)
    sync_path(path.parent)


@contextmanager
def exclusive(directory, *, wait=False):
    """The capture writer and recovery must never touch the same streams concurrently."""
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def append_event(directory, event, *, sync=False):
    # One append syscall permits independent recorder and web marker producers.
    payload = (json.dumps({"t_ns": time.monotonic_ns(), **event}, allow_nan=False) + "\n").encode()
    with (directory / "events.jsonl").open("ab", buffering=0) as fp:
        if fp.write(payload) != len(payload):
            raise OSError("short event write")
        if sync:
            os.fsync(fp.fileno())


def ensure_index(directory):
    path = directory / "samples.idx"
    m = json.loads((directory / "episode.json").read_text())
    count = m["sampled_frames"]

    def ready():
        return path.is_file() and path.stat().st_size == count * OFFSET.size

    if ready():
        return path
    if m["status"] not in ("finalized", "recovered"):
        raise ValueError("Recover interrupted recording before rebuilding its index")
    # Four previews can request the same missing legacy index at once.
    # Waiting is safe only on sealed recordings. Recovery always fails fast.
    with exclusive(directory, wait=True):
        if ready():
            return path
        with (
            atomic_output_file(path) as tmp,
            (directory / "samples.jsonl").open("rb") as rows,
            tmp.open("wb") as idx,
        ):
            for line in rows:
                idx.write(OFFSET.pack(rows.tell() - len(line)))
            if idx.tell() != count * OFFSET.size:
                raise ValueError("Raw sample count mismatch, recover first")
    return path


def iter_rows(directory, start_frame=0, end_frame=None, index=None):
    directory = Path(directory)
    if start_frame < 0 or (end_frame is not None and end_frame < start_frame):
        raise ValueError("Invalid frame range")
    with (directory / "samples.jsonl").open("rb") as rows:
        if start_frame:
            with (Path(index) if index is not None else ensure_index(directory)).open("rb") as idx:
                idx.seek(start_frame * OFFSET.size)
                packed = idx.read(OFFSET.size)
                if len(packed) != OFFSET.size:
                    raise ValueError("Frame outside recording")
                rows.seek(OFFSET.unpack(packed)[0])
        n = start_frame
        while end_frame is None or n < end_frame:
            line = rows.readline()
            if not line:
                if end_frame is not None:
                    raise ValueError("Recording shorter than selected range")
                break
            yield json.loads(line)
            n += 1


def read_blob(fp, span):
    offset, length, _, _ = span
    if not 0 < length <= 64 * 1024**2 or offset < 0:
        raise ValueError("Invalid frame span")
    fp.seek(offset)
    data = fp.read(length)
    if len(data) != length or not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError(f"Truncated or invalid JPEG at {offset}")
    return data


def read_frame(directory, role, n):
    row = next(iter_rows(directory, n, n + 1))
    with (directory / "frames.bin").open("rb") as fp:
        return read_blob(fp, row["images"]["observation.images." + role])


def recover_recording(recording_dir):
    """Roll back only a torn tail. Refuse interior corruption or an active recording."""
    from .raw_recording import RAW_CAPTURE_CONTRACT, _decode_rgb_jpeg

    d = Path(recording_dir)
    with exclusive(d):
        manifest = json.loads((d / "episode.json").read_text())
        if (
            manifest["capture_contract"] != RAW_CAPTURE_CONTRACT
            or manifest["bag_id"] != d.name
            or manifest["status"] not in ("recording", "incomplete")
        ):
            raise ValueError("Expected an interrupted raw recording")
        roles = manifest["camera_roles"]
        keys = {"observation.images." + role for role in roles}
        width = 8 * sum(r.startswith("wrist_") for r in roles)
        cp = d / "checkpoint.json"
        checkpoint = json.loads(cp.read_text()) if cp.exists() else {}
        n = offset = size = last = 0
        previous = {}
        gaps = dict.fromkeys(roles, 0)
        with (
            (d / "frames.bin").open("r+b") as frames,
            (d / "samples.jsonl").open("r+b") as rows,
            atomic_output_file(d / "samples.idx") as tmp,
        ):
            with tmp.open("wb") as idx:
                while line := rows.readline():
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if (
                        set(row["images"]) != keys
                        or row["t_ns"] <= last
                        or any(
                            len(row[k]) != width or not all(map(math.isfinite, row[k]))
                            for k in ("state", "action")
                        )
                    ):
                        raise ValueError(f"Corrupt sample at {n}")
                    end = offset
                    for span in sorted(row["images"].values()):
                        pos, length, h, w = span
                        if pos != end or length <= 0:
                            raise ValueError(f"Noncontiguous image at {n}")
                        if end + length > os.fstat(frames.fileno()).st_size:
                            break
                        if _decode_rgb_jpeg(read_blob(frames, span)).shape[:2] != (h, w):
                            raise ValueError(f"JPEG shape mismatch at {n}")
                        end += length
                    else:
                        seq = row.get("timing", {}).get("camera_sequence", {})
                        for role in seq.keys() & previous.keys():
                            gaps[role] += max(0, seq[role] - previous[role] - 1)
                        previous = seq
                        idx.write(OFFSET.pack(size))
                        n += 1
                        offset, size, last = end, rows.tell(), row["t_ns"]
                        if n == checkpoint.get("durable_frames") and (
                            offset != checkpoint["frames_bytes"]
                            or size != checkpoint["samples_bytes"]
                            or last != checkpoint["last_monotonic_ns"]
                        ):
                            raise ValueError("Checkpoint mismatch")
                        continue
                    break
                if not n:
                    raise ValueError("No intact samples. Source left untouched.")
                idx.flush()
                os.fsync(idx.fileno())
            for fp, length in ((frames, offset), (rows, size)):
                fp.truncate(length)
                os.fsync(fp.fileno())
        publish(
            cp,
            {
                "durable_frames": n,
                "frames_bytes": offset,
                "samples_bytes": size,
                "last_monotonic_ns": last,
            },
        )
        manifest.update(
            status="recovered",
            disposition="review",
            automatic_export=False,
            sampled_frames=n,
            end_ns=time.time_ns(),
            episode_health={
                **manifest.get("episode_health", {}),
                "camera_sequence_gaps": gaps,
                "previous_durable_frames": checkpoint.get("durable_frames", 0),
            },
        )
        publish(d / "episode.json", manifest)
        return manifest
