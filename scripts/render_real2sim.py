"""Validate every camera in a LeRobot take, copy agent_5 and label a 2x2 H.264 mosaic."""

import argparse
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROLES = ("agent_5", "agent", "agent_2", "wrist_right", "wrist_left")
LABELS = ("Front   /   agent_5", "Side   /   agent", "Side   /   agent_2", "Right wrist")


def render(root: Path, prefix: Path) -> None:
    info = json.loads((root / "meta/info.json").read_text())
    count = info["total_frames"]
    if info["fps"] != 30 or info["total_episodes"] != 1 or count <= 0:
        raise ValueError("Expected a single nonempty 30 fps episode")
    paths = []
    roles = ROLES + tuple(
        key.removeprefix("observation.images.")
        for key in info["features"]
        if key.startswith("observation.images.")
        and key.removeprefix("observation.images.") not in ROLES
    )
    for role in roles:
        (path,) = (root / "videos" / f"observation.images.{role}").rglob("*.mp4")
        paths.append(path)

    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    front, grid, still = (
        Path(f"{prefix}_{suffix}") for suffix in ("front.mp4", "4view.mp4", "final_frame.jpg")
    )
    with ExitStack() as stack:
        sources = [stack.enter_context(av.open(str(p))) for p in paths]
        for role, src in zip(roles, sources, strict=True):
            stream = src.streams.video[0]
            if (stream.average_rate, stream.frames, stream.width, stream.height) != (
                30,
                count,
                640,
                480,
            ):
                raise ValueError(f"Unexpected video format or length for {role}")
            stream.codec_context.thread_count = 2
        with av.open(str(grid), "w", options={"movflags": "+faststart"}) as out:
            enc = out.add_stream("libx264", rate=30)
            enc.width, enc.height = 1280, 960
            enc.pix_fmt = "yuv420p"
            enc.options = {"crf": "16", "preset": "fast", "threads": "6"}
            decoded = 0
            for i, frames in enumerate(zip(*(v.decode(video=0) for v in sources), strict=True)):
                sheet = Image.new("RGB", (1280, 960))
                draw = ImageDraw.Draw(sheet, "RGBA")
                for k, frame in enumerate(frames):
                    image = frame.to_image()
                    if (
                        abs(frame.time - i / 30) > 0.001
                        or np.asarray(image.resize((64, 48))).mean() < 5
                    ):
                        raise ValueError(
                            f"Invalid timestamp or black frame at {roles[k]} frame {i}"
                        )
                    if k == 0 and i == count - 1:
                        image.save(still, quality=98)
                    if k >= len(LABELS):
                        continue
                    x, y = k % 2 * 640, k // 2 * 480
                    sheet.paste(image, (x, y))
                    label = LABELS[k]
                    draw.rounded_rectangle(
                        (x + 14, y + 14, x + 38 + font.getlength(label), y + 48),
                        radius=7,
                        fill=(10, 18, 25, 196),
                    )
                    draw.text((x + 26, y + 30), label, font=font, anchor="lm", fill="white")
                output = av.VideoFrame.from_image(sheet)
                output.pts = i
                for packet in enc.encode(output):
                    out.mux(packet)
                decoded += 1
            for packet in enc.encode():
                out.mux(packet)
            if decoded != count:
                raise ValueError(f"Decoded {decoded} of {count} frames")
    shutil.copyfile(paths[0], front)
    for path in (front, grid):
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            if stream.average_rate != 30 or sum(1 for _ in video.decode(video=0)) != count:
                raise ValueError(f"Output verification failed for {path}")
            print(
                path,
                path.stat().st_size,
                stream.codec_context.name,
                count,
                float(stream.duration * stream.time_base),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    render(args.dataset, args.prefix)
