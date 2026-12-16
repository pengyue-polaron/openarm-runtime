"""Render verified hang episodes on camera time, never accelerating stationary intervals."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

VIEWS = ("agent_5", "agent_4", "agent_2", "wrist_right")


def frames(src, row):
    manifest = json.loads((src / "episode.json").read_text())
    data = [json.loads(s) for s in (src / "samples.jsonl").read_text().splitlines()]
    roles = manifest["camera_roles"]
    if len(data) != row["frames"] or len(roles) != 7 or not row["hang"]:
        raise ValueError("invalid episode")
    times = np.array([[r["timing"]["camera_ns"][k] for k in roles] for r in data]).mean(1)
    stamp = (times - times[0]) / 1.0e9
    if not (np.diff(stamp) > 0).all():
        raise ValueError("camera clock")
    with (src / "frames.bin").open("rb") as f:
        for ix in range(round(stamp[-1] * 30) + 1):
            i = int(
                np.clip(
                    np.searchsorted(stamp, ix / 30 + 1 / 60, side="right") - 1, 0, len(data) - 1
                )
            )
            grid = np.empty((600, 800, 3), np.uint8)
            for j, role in enumerate(VIEWS):
                start, n, height, width = data[i]["images"]["observation.images." + role]
                f.seek(start)
                image = cv2.imdecode(np.frombuffer(f.read(n), np.uint8), cv2.IMREAD_COLOR)
                if image.shape != (height, width, 3):
                    raise ValueError("frame shape")
                y, x = 300 * (j // 2), 400 * (j % 2)
                tile = grid[y : y + 300, x : x + 400]
                cv2.resize(image, (400, 300), dst=tile, interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, 0), (111, 22), (29, 23, 16), -1)
                cv2.putText(tile, role, (7, 16), 0, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
            yield grid, stamp[i]


def render(out, rows, speed):
    name = "best_1x" if speed == 1 else "series_2x"
    path = out / f"task3_smooth_{name}.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "800x600",
            "-r",
            str(30 * speed),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    count = 0
    try:
        for row in rows:
            src = out / "raw" / Path(row["raw"]).name
            for grid, stamp in frames(src, row):
                x, y = row["desk"][:2]
                text = f"Hang {row['cycle']}    {x:.0f}, {y:.0f} mm    {speed}x    {stamp:05.2f} s"
                cv2.rectangle(grid, (465, 575), (799, 599), (29, 23, 16), -1)
                cv2.putText(grid, text, (475, 592), 0, 0.5, (218, 246, 231), 1, cv2.LINE_AA)
                proc.stdin.write(grid.tobytes())
                count += 1
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code or not count:
        raise RuntimeError("render failed")
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,codec_name,pix_fmt,r_frame_rate,duration,nb_read_frames",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    b = path.read_bytes()
    if not (
        b.index(b"moov") < b.index(b"mdat")
        and info["width"] == 800
        and info["height"] == 600
        and info["codec_name"] == "h264"
        and info["pix_fmt"] == "yuv420p"
        and int(info["nb_read_frames"]) == count
    ):
        raise ValueError("invalid video")
    print(path, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for p in args.root.rglob("manifest.jsonl")
        if "raw" not in p.parts
        for line in p.read_text().splitlines()
    ]
    ok = sorted((r for r in rows if r.get("hang")), key=lambda r: r["cycle"])
    if not ok:
        raise ValueError("no verified hang")
    best = min(ok, key=lambda r: (bool(r["issues"]), r["trims"], r["frames"], r["alignment"][1]))
    render(args.root, [best], 1)
    render(args.root, ok, 2)
