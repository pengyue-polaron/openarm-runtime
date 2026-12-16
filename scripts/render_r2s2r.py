"""Render verified full-cycle trajectories. One simulation second per 15 frames."""

import csv
import sys
from pathlib import Path

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from r2s2r_benchmark import Selector, case
from render_tabletop import detailed

from openarm_runtime.control.hang_sim import station
from openarm_runtime.control.peg_selector import Candidate

NAME = "r2s2r_task3_full_random_6peg_2arm.mp4"
TITLE = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
META = ImageFont.truetype("DejaVuSans.ttf", 18)
SMALL = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)


def frames(row, number):
    i = int(row["id"])
    poses, dest, stress = case(i)
    choice = Candidate(row["side"], int(row["peg"]), float(row["yaw"]), float(row["elbow"]))
    p = Selector().verify(poses, dest, stress, choice, i, True)
    if (
        p.stats["reason"]
        or not p.stats["reset"]
        or not np.isclose(p.stats["seconds"], float(row["seconds"]))
    ):
        raise ValueError(p.stats)

    def scene(root):
        detailed(root)
        root.find("visual/headlight").set("ambient", ".54 .54 .54")
        root.find(f".//geom[@name='peg{choice.peg}']").set("rgba", "1 .64 .12 1")
        for geom in root.findall(".//body[@name='amber']/geom"):
            geom.set("rgba", ".02 .61 .58 .95")

    twin = station(poses, stress.mu, scene)
    m, d = twin.model, twin.data
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    opt.geomgroup[5] = 0
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    sign = 1 if choice.side == "right" else -1
    stages = [k for k, _ in p.frames]
    focus = stages.index("thread")
    wide = stages.index("transport")
    phase = "Observe"
    color = "#62e5ce" if sign == 1 else "#9fc7ff"
    tree = poses["tree"]
    with mj.Renderer(m, height=600, width=960) as renderer:
        for j, (stage, q) in enumerate(p.frames):
            if j % 2:
                continue
            d.qpos[:] = q
            mj.mj_forward(m, d)
            u = np.clip(min((j - focus + 47) / 55, (wide + 48 - j) / 52), 0.0, 1.0)
            u = u * u * (3 - 2 * u)
            close = np.add(d.geom(f"peg{choice.peg}").xpos, [-0.025, -0.018 * sign, -0.028])
            cam.lookat[:] = (1 - u) * np.array([0.333, -0.159 * sign, 0.389]) + u * close
            cam.distance = 0.775 - 0.377 * u
            cam.azimuth = sign * (120 - 33 * u)
            cam.elevation = -26 + 13 * u
            renderer.update_scene(d, camera=cam, scene_option=opt)
            frame = Image.new("RGB", (960, 720), "#0e1b29")
            frame.paste(Image.fromarray(renderer.render()), (0, 60))
            draw = ImageDraw.Draw(frame)
            draw.text(
                (22, 15), f"{number:02}   /   {choice.side.upper()} ARM", fill=color, font=TITLE
            )
            draw.text((264, 19), f"PEG  {choice.peg}   /   6", fill="#ffc55a", font=META)
            draw.text(
                (936, 20),
                f"TREE   {tree.x * 1000:.0f}, {tree.y * 1000:+.0f} mm    {np.degrees(tree.yaw):+.0f}°     /     MUJOCO   2\u00d7",
                font=SMALL,
                anchor="ra",
                fill="#e5edf8",
            )
            if stage not in ("exposure", "settle"):
                phase = stage.capitalize()
            detail = f"Droop   {stress.droop_mm} mm      Slip input   {stress.slip_deg:+}°      Delay   45 ms"
            if j >= focus:
                detail = f"Entry error   {p.stats['true_gap_mm']:.2f} mm     /     {p.stats['true_angle_deg']:.2f}°"
            if j >= stages.index("verify"):
                detail = "Mug supported   /   Gripper clear"
            if j >= stages.index("pregrasp"):
                detail = f"Desk target   {dest.x * 1000:.0f}, {dest.y * 1000:+.0f} mm"
            if j >= stages.index("ready"):
                detail = f"Reset error   {p.stats['reset_mm']:.2f} mm     /     {p.stats['reset_deg']:.2f}°"
            draw.text((22, 677), phase, fill=color, font=META)
            draw.text((938, 677), detail, font=META, anchor="ra", fill="#eef4fc")
            draw.rectangle((0, 660, int(960 * (j + 1) / len(stages)), 662), fill=color)
            yield frame


def render(folder):
    with (folder / "peg_random_sim.csv").open() as f:
        rows = list(csv.DictReader(f))
    with av.open(str(folder / NAME), "w", options={"movflags": "+faststart"}) as out:
        video = out.add_stream("libx264", rate=30)
        video.width, video.height = 960, 720
        video.pix_fmt = "yuv420p"
        video.options = {"crf": "15", "preset": "fast", "threads": "3"}
        for number, i in enumerate([0, 22, 14], 1):
            print("render", i, flush=True)
            for frame in frames(rows[i], number):
                for packet in video.encode(av.VideoFrame.from_image(frame)):
                    out.mux(packet)
        for packet in video.encode():
            out.mux(packet)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
