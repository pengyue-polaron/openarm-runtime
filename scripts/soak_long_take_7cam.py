"""120-second camera-only qualification using the running bridge and a synthetic clock."""

import json
import math
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from openarm_runtime.camera_ipc import RawCameraBridgeClient
from openarm_runtime.camera_service import _preview_health
from openarm_runtime.collection.configuration import load_collection_config
from openarm_runtime.collection.live import LiveCollectionSource
from openarm_runtime.collection.managed import _record_interactive_episode
from openarm_runtime.collection.raw_export import export_selected_segments
from openarm_runtime.collection.raw_index import iter_rows
from openarm_runtime.collection.raw_recording import RawEpisodeRecorder
from openarm_runtime.collection.schema import SampleAssembler
from openarm_runtime.collection.segmenter import manifest, propose_segments, signals
from openarm_runtime.contracts import FEATURE_NAMES, NamedJointVector, SampleMetadata

PROFILE = Path(__file__).resolve().parents[1] / "configs/collection/g3vla_long_7cam.toml"
TASK = "Synthetic camera qualification"


class Synthetic:
    """Evaluate the nearest sample of a 150 Hz bimanual signal without opening a socket."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def receive_closest(self, *, target_monotonic_ns, timeout_s):
        tick = round(target_monotonic_ns * 150 / 1e9)
        phase = (tick % 600) / 150
        arm = [20 * math.sin(phase * math.pi) if phase < 2 else 0.0] * 7 + [
            40.0 if 0.4 < phase < 1.6 else 0.0
        ]
        v = NamedJointVector(
            dict(zip(FEATURE_NAMES, arm * 2, strict=True)),
            SampleMetadata(tick, round(tick * 1e9 / 150)),
        )
        return v, v


def rss_mb():
    line = next(
        s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmRSS:")
    )
    return round(int(line.split()[1]) * 1024 / 1e6, 2)


def counters(cfg):
    status, health = _preview_health(cfg.system)
    if status != 200 or not health["ok"]:
        raise RuntimeError("Running camera service is required")
    return {r: health["streams"][r]["capture"] for r in cfg.record_camera_roles}


def run(tmp):
    cfg = replace(load_collection_config(PROFILE), dataset_root=tmp / "datasets")
    if (
        cfg.record_ft
        or cfg.record_scale
        or len(cfg.record_camera_roles) != 7
        or cfg.recording_mode != "long_take"
    ):
        raise ValueError("Expected seven-camera-only profile")
    before = counters(cfg)
    with (
        LiveCollectionSource(
            cfg, state_source=Synthetic(), camera_source=RawCameraBridgeClient(cfg.system)
        ) as source,
        RawEpisodeRecorder(config=cfg, experiment="camera_soak", task=TASK) as sink,
    ):
        rss = rss_mb()
        deadline = time.monotonic() + 120
        capture = _record_interactive_episode(
            samples=source,
            read_command=lambda: "save" if time.monotonic() >= deadline else None,
            assembler=SampleAssembler(cfg),
            sink=sink,
            task=TASK,
            target_fps=cfg.fps,
            minimum_fps=cfg.minimum_capture_fps,
            leading_stillness=cfg.leading_stillness,
        )
        take = sink.commit()
        elapsed = time.monotonic() - deadline + 120
        end_rss = rss_mb()
    after = counters(cfg)
    m = manifest(take)
    n = m["sampled_frames"]
    cp = json.loads((take / "checkpoint.json").read_text())
    assert n == capture.sampled_frames == cp["durable_frames"]
    assert (take / "samples.idx").stat().st_size == 8 * n
    assert cp["frames_bytes"] == (take / "frames.bin").stat().st_size
    assert cp["samples_bytes"] == (take / "samples.jsonl").stat().st_size
    first = next(iter_rows(take))["timing"]["camera_ns"]
    last = next(iter_rows(take, n - 1, n))["timing"]["camera_ns"]
    streams = {}
    for role in first:
        streams[role] = {
            k: after[role][k] - before[role][k]
            for k in ("frames_captured", "kernel_drops", "reconnects", "stalls")
        }
        streams[role]["recorded_fps"] = round((n - 1) * 1e9 / (last[role] - first[role]), 4)
    print(
        "CAPTURE",
        json.dumps(
            {
                "elapsed": elapsed,
                "rss_mb": [rss, end_rss],
                "checkpoint": cp,
                "health": m["episode_health"],
                "streams": streams,
                "disk_MB_s": round(
                    sum(f.stat().st_size for f in take.iterdir() if f.is_file()) / elapsed / 1e6, 3
                ),
            }
        ),
        flush=True,
    )
    start = time.monotonic()
    curves = signals(take)
    proposals = propose_segments(take, curves)
    chosen = sorted(proposals, key=lambda s: s["end_frame"] - s["start_frame"], reverse=True)[:2]
    assert len(chosen) == 2
    for item in chosen:
        item.update(
            keep=True,
            reviewed=True,
            label="success",
            end_frame=min(item["end_frame"], item["start_frame"] + 60),
        )
    expected = sum(s["end_frame"] - s["start_frame"] for s in chosen)
    print(
        "DETECT",
        json.dumps(
            {
                "seconds": time.monotonic() - start,
                "count": len(proposals),
                "gaps": len(curves["gaps"]),
                "chosen": chosen,
            }
        ),
        flush=True,
    )
    result = export_selected_segments(take, chosen, config=cfg)
    retry = export_selected_segments(take, chosen, config=cfg)
    print("EXPORT", json.dumps([result, retry]), flush=True)
    assert result["exported"] == retry["skipped"] == 2
    assert retry["exported"] == 0
    assert result["datasets"][0]["verified"] == dict.fromkeys(cfg.record_camera_roles, expected)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="openarm-camera-only-", dir=Path.home()) as folder:
        run(Path(folder))
    print("Temporary data removed", not Path(folder).exists())
