"""Replay continuous Task 2 state at twice simulation speed with visible bead inventory."""

import os
import subprocess
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render_tabletop import detailed

from openarm_runtime.control.reciprocal import WHITE, YELLOW, inside, station, trial

OUTPUT = Path("outputs/task2_reciprocal_sim/task2_reciprocal_beads_sim.mp4")
FPS = 30
HZ = 150
TICKS = 2 * HZ // FPS


def scene(root):
    detailed(root)
    root.find("visual/headlight").set("ambient", ".48 .48 .49")
    for name, color in [(WHITE, ".92 .97 1 .30"), (YELLOW, "1 .67 .025 .36")]:
        root.find(f".//geom[@mesh='{name}']").set("rgba", color)
    for i in range(24):
        root.find(f".//body[@name='bead{i}']/geom").set("rgba", "1 .035 .018 1")


def smooth(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


class View:
    def __init__(self):
        twin = station(11, 0.85, scene)
        self.m, self.d = twin.model, twin.data
        self.m.vis.quality.offsamples = 2
        self.opt = mj.MjvOption()
        self.opt.sitegroup[:] = 0
        self.opt.geomgroup[5] = 0
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.renderer = mj.Renderer(self.m, height=604, width=960)
        self.beads = [self.d.body(f"bead{i}").id for i in range(24)]
        self.bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
        self.text = ImageFont.truetype("DejaVuSans.ttf", 18)
        self.small = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)

    def frame(self, args):
        idx, i, e, state = args
        d, cam = self.d, self.cam
        d.qpos[:] = state
        mj.mj_forward(self.m, d)
        left = idx % 2 == 0
        src, dst = (WHITE, YELLOW) if left else (YELLOW, WHITE)
        base = d.body(dst)
        cup = d.body(src)
        zoom = smooth((i - e["lower"] - 10) / (e["pour"] - e["lower"] - 110)) * smooth(
            (e["untilt"] - i) / (e["untilt"] - e["wait"] - 50)
        )
        wide = np.array([0.285, 0, 0.423])
        close = base.xpos + np.array([0.024, 0.025 if left else -0.019, 0.099])
        cam.lookat[:] = wide + zoom * (close - wide)
        cam.distance = 0.985 - 0.702 * zoom
        cam.azimuth = 180 + zoom * (-40 if left else 52)
        cam.elevation = -31 + zoom * 14
        self.renderer.update_scene(d, camera=cam, scene_option=self.opt)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        frame = Image.new("RGB", (960, 720), "#101b29")
        frame.paste(Image.fromarray(self.renderer.render()), (0, 58))
        draw = ImageDraw.Draw(frame)
        color = "#83def6" if left else "#ffd354"
        label = "Left    White → Yellow" if left else "Right    Yellow → White"
        draw.text((22, 28), f"{idx // 2 + 1:02d} / 05", font=self.text, fill="#c6d3e5", anchor="lm")
        draw.text((125, 27), label, font=self.bold, fill=color, anchor="lm")
        role = "7-CAM EPISODE" if left else "UNRECORDED RESET"
        draw.text(
            (937, 29),
            f"{role}     /     MUJOCO    2×",  # noqa: RUF001
            font=self.small,
            anchor="rm",
            fill="#e3ecf9",
        )
        phase = next(
            p
            for end, p in [
                ("close", "Grasp"),
                ("lift", "Lift"),
                ("lower", "Carry"),
                ("pour", "Pour"),
                ("wait", "Hold"),
                ("untilt", "Untilting"),
                ("return", "Return"),
                ("release", "Set down"),
                ("ready", "Retreat"),
            ]
            if i <= e[end]
        )
        tilt = np.degrees(np.arccos(np.clip(cup.xmat[8], -1, 1)))
        draw.text((22, 691), f"{phase}    {tilt:.0f}°", font=self.text, fill=color, anchor="lm")
        white, yellow = [int(inside(d, self.beads, k).sum()) for k in (WHITE, YELLOW)]
        draw.text(
            (482, 691),
            f"White  {white:02d}      Yellow  {yellow:02d}      In flight  {24 - white - yellow:02d}",
            font=self.text,
            fill="white",
            anchor="mm",
        )
        draw.text((938, 691), "24 BEADS    Ø11 mm", font=self.small, fill="#e3ecf9", anchor="rm")
        draw.rectangle((0, 662, int(960 * (idx + i / e["ready"]) / 10), 665), fill=color)
        return frame


def init():
    global view
    view = View()


def pixels(args):
    return view.frame(args).tobytes()


def frames(trace):
    offset = 0
    for idx, (e, states) in enumerate(trace):
        for i in range((-offset) % TICKS, len(states), TICKS):
            yield idx, i, e, states[i]
        offset += len(states)


def render(trace, path=OUTPUT, jobs=4):
    path.parent.mkdir(exist_ok=True, parents=True)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x720",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "fast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        get_context("spawn").Pool(jobs, initializer=init) as pool,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
    ):
        for i, data in enumerate(pool.imap(pixels, frames(trace))):
            encoder.stdin.write(data)
            if i % 150 == 0:
                print(i, flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("H.264 encode failed")


if __name__ == "__main__":
    trace = []
    trial(11, 0, 0.85, trace=trace)
    render(trace)
