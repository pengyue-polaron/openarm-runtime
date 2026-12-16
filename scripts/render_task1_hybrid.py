"""Render synchronized camera frames from one checked Task 1 episode."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROLES = ("agent_5", "agent_4", "agent_2", "wrist_right")


def keyframes(directory):
    reset = ["full", "extract_depth", "extract_lift125"]
    reset.extend(sorted({p.name.split("_agent")[0] for p in directory.glob("drop_*_agent_5.png")}))
    reset.extend(["extract_desk_adjust", "extract_desk_release", "extract_desk_retract", "desk"])
    insert = [
        "pick_open",
        "pick_closed",
        "pick_lift125",
        "hover_0",
        "pick_pre_entry",
        "pick_entry",
        "pick_seat",
        "post",
    ]
    if not (directory / "post_agent_5.png").exists():
        insert.extend(["return_30", "pick_returned", "../post"])
    if not (directory / "desk_agent_5.png").exists():
        reset.extend(["../post", "../parked_after"])
    for prefix, stages in (("reset", reset), ("insert", insert)):
        if prefix == "reset" and not (directory / "full_agent_5.png").exists():
            continue
        if prefix == "insert" and not (directory / "pick_open_agent_5.png").exists():
            continue
        seq = [s for s in stages if (directory / f"{s}_agent_5.png").exists()]
        if not seq:
            continue
        rows = []
        for k in ("agent_5", "wrist_right"):
            views = []
            for s in seq:
                img = cv2.imread(str(directory / f"{s}_{k}.png"))
                if img is None:
                    raise FileNotFoundError(s)
                img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
                cv2.rectangle(img, (0, 0), (319, 23), (30, 26, 24), -1)
                cv2.putText(
                    img,
                    {"../post": "before park", "../parked_after": "parked"}.get(s, s),
                    (10, 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (237, 245, 255),
                    1,
                    cv2.LINE_AA,
                )
                views.append(img)
            rows.append(np.hstack(views))
        if not cv2.imwrite(str(directory / f"{prefix}_keyframes.jpg"), np.vstack(rows)):
            raise OSError("Unable to write strip")


def gif(dataset, output):
    info = json.loads((dataset / "meta/info.json").read_text())
    if info["fps"] != 30 or info["total_episodes"] != 1:
        raise ValueError("Expected one verified episode at 30 Hz")
    args = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-filter_complex_threads", "4"]
    filters = []
    for i, role in enumerate(ROLES):
        (path,) = (dataset / "videos" / f"observation.images.{role}").rglob("*.mp4")
        args.extend(["-i", str(path)])
        filters.append(
            f"[{i}:v]select='not(mod(n,3))',setpts=N/(20*TB),scale=400:300:flags=lanczos,drawtext=text='{role}':fontcolor=white:fontsize=14:box=1:boxcolor=black@0.58:boxborderw=4:x=12:y=10[v{i}]"
        )
    filters.extend(
        [
            "[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|400_0|0_300|400_300,split[a][b]",
            "[a]palettegen=stats_mode=diff[p]",
            "[b][p]paletteuse=dither=bayer:bayer_scale=3[out]",
        ]
    )
    subprocess.run(
        [
            *args,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-r",
            "20",
            "-loop",
            "0",
            str(output),
        ],
        check=True,
    )
    with Image.open(output) as g:
        duration = 0
        for j in range(g.n_frames):
            g.seek(j)
            duration += g.info["duration"]
        print(output, g.size, g.n_frames, duration)
        if g.size != (800, 600) or abs(duration - info["total_frames"] * 1000 / 60) > 60:
            raise ValueError("Unexpected output size or speed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    keyframes(args.directory)
    if args.dataset:
        gif(args.dataset, args.directory.parent / f"{args.dataset.name}_4view_2x.gif")
