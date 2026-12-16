"""Render the accepted factory traces in sequence at twice simulation speed."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render_reciprocal import scene as pour_scene
from render_task3 import scene as hang_scene

from openarm_runtime.control import hang_factory, hang_sim, reciprocal, route_a
from openarm_runtime.control.factory_dataset import station
from openarm_runtime.control.factory_sim import DEFAULT_ROOT

INK = "#0d1926"
ACCENTS = ["#55e3c8", "#ffd262", "#8bd5ff"]
TITLES = [
    "Route A     /     Continuous insertion",
    "Reciprocal bead transfer",
    "Closed-loop hang and return",
]
FONTS = [
    ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{w}.ttf", n)
    for w, n in (("Heavy", 16), ("Bold", 20), ("Heavy", 25))
]


def ease(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def tube(cam, i, labels, d, s):
    t = i * 5
    u = ease((t - 1070) / 540) * (1 - ease((t - 2100) / 410))
    cam.azimuth = 158 + 16 * u
    cam.elevation = -27 + 10 * u
    cam.distance = 0.67 - 0.355 * u
    p = np.array([0.265, -0.084, 0.362])
    p[2] += 0.047 * ease((t - 690) / 320) * (1 - ease((t - 1110) / 350))
    cam.lookat[:] = p + u * (np.array([0.272, -0.045, 0.335]) - p)
    phase = next(
        name
        for end, name in [
            (600, "Approach"),
            (735, "Grasp"),
            (960, "Lift"),
            (1335, "Carry"),
            (1635, "Align in motion"),
            (1980, "Insert"),
            (2070, "Release"),
            (2310, "Retract"),
            (2641, "Return to ready"),
        ]
        if t < end
    )
    detail = f"150 Hz     /     {s['joins']} splices     /     {s['holds']} hover holds"
    if t >= 2070:
        detail = f"Seated     /     Radial error  {s['seat_xy_mm']:.2f} mm"
    return phase, detail


def pour(cam, i, labels, d, s):
    arm, _phase = labels[i].split()
    left = arm == "left"
    center = labels.index(arm + " wait")
    u = ease((i - center + 70) / 55) * ease((center + 85 - i) / 50)
    base = d.body("target" if left else "source")
    close = base.xpos + np.array([0.024, 0.025 if left else -0.019, 0.099])
    wide = np.array([0.315, 0, 0.401])
    cam.lookat[:] = wide + u * (close - wide)
    cam.distance = 0.87 - 0.58 * u
    cam.azimuth = 180 + u * (-40 if left else 52)
    cam.elevation = -31 + u * 14
    beads = [d.body(f"bead{j}").id for j in range(24)]
    w, y = [
        int(reciprocal.inside(d, beads, k).sum()) for k in (reciprocal.WHITE, reciprocal.YELLOW)
    ]
    return (
        "White  →  Yellow" if left else "Yellow  →  White"
    ), f"White   {w:02d}        In flight   {24 - w - y:02d}        Yellow   {y:02d}"


def hang(cam, i, labels, d, s):
    u = ease((i - labels.index("align") + 35) / 35) * ease(
        (labels.index("transport") + 30 - i) / 40
    )
    cam.lookat[:] = [0.35, -0.159, 0.388] + u * np.array([0.028, 0.020, -0.003])
    cam.distance = 0.72 - 0.368 * u
    cam.azimuth = 121 - 36 * u
    cam.elevation = -25 + 12 * u
    phase = labels[i]
    if phase in ("exposure", "settle"):
        phase = "Observe"
    detail = "Five views     /     60 ms latency"
    if i >= labels.index("thread"):
        detail = f"Peg 2     /     Entry error   {s['true_gap_mm']:.2f} mm"
    if i >= labels.index("verify"):
        detail = "Handle supported     /     Gripper clear"
    if i >= labels.index("pregrasp"):
        detail = "Reacquire     /     Unhang     /     Return to desk"
    if i >= labels.index("ready"):
        detail = (
            f"Desk error   {s['reset_mm']:.2f} mm     /     Tree shift   {s['shift_mm']:.2f} mm"
        )
    return phase.capitalize(), detail


def frames(root, n):
    task = f"task{n + 1}"
    with np.load(root / "traces" / task / "0000.npz") as trace:
        q, labels, s = trace["qpos"], trace["labels"].tolist(), json.loads(str(trace["metrics"]))
    if n == 0:
        twin = station(task, s)
        q = q[s["extract_frames"] :]
        if len(q) != route_a.DONE // 5 + 1 or s["holds"]:
            raise ValueError("Incomplete Route A trace")
    elif n == 1:
        if s["diameter"] != 11:
            raise ValueError("This camera setup expects the 24-bead load")
        twin = reciprocal.station(11, 0.85, pour_scene)
    else:
        twin = hang_sim.station(hang_factory.HANG, 0.85, hang_scene)
    m, d = twin.model, twin.data
    m.vis.quality.offsamples = 4
    m.vis.map.znear = 0.001
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 600
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    if n:
        opt.geomgroup[5] = 0
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    accent = ACCENTS[n]
    with mj.Renderer(m, 600, 960) as renderer:
        for i in range(0, len(q) - 1, 2):
            d.qpos[:] = q[i]
            mj.mj_forward(m, d)
            phase, detail = (tube, pour, hang)[n](cam, i, labels, d, s)
            renderer.update_scene(d, camera=cam, scene_option=opt)
            frame = Image.new("RGB", (960, 720), INK)
            frame.paste(Image.fromarray(renderer.render()), (0, 60))
            draw = ImageDraw.Draw(frame)
            draw.rounded_rectangle((20, 13, 69, 47), radius=6, fill=accent)
            draw.text((44, 29), f"0{n + 1}", fill=INK, font=FONTS[1], anchor="mm")
            draw.text((86, 29), TITLES[n], font=FONTS[2], fill="white", anchor="lm")
            draw.text(
                (938, 30),
                "OPENARM    /    SIMULATION     2\N{MULTIPLICATION SIGN}",
                font=FONTS[0],
                fill=accent,
                anchor="rm",
            )
            draw.rectangle((0, 660, 960 * (i + 2) / len(q), 663), fill=accent)
            draw.text((22, 690), phase, font=FONTS[1], fill=accent, anchor="lm")
            draw.text((938, 690), detail, font=FONTS[1], fill="#e2edf8", anchor="rm")
            yield frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    with av.open(str(args.output), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 960, 720, "yuv420p"
        stream.options = {"crf": "15", "preset": "fast", "threads": "3"}
        for n in range(3):
            for frame in frames(args.root, n):
                for packet in stream.encode(av.VideoFrame.from_image(frame)):
                    out.mux(packet)
            print("Rendered", n + 1, flush=True)
        for packet in stream.encode():
            out.mux(packet)
