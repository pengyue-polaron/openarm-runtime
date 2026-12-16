"""Render a synchronized two-case MuJoCo replay and joint continuity charts."""

import subprocess
from contextlib import ExitStack
from functools import cache

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from task1_route_a_sim import CASES, OUT, a, model_for

NAMES = ("R3", "Y2")
COLORS = ("#ff756a", "#ffd252")
INK, GRAY, MINT = "#101c29", "#a6b9cb", "#64e3c7"


@cache
def font(size, weight="Bold"):
    return ImageFont.truetype(f"/usr/share/fonts/truetype/lato/Lato-{weight}.ttf", size)


class Panel:
    def __init__(self, name, stack):
        self.case = next(c for c in CASES if c.name == name)
        self.scene = self.case.scene()
        self.twin = model_for(self.scene, self.case.index)
        m = self.twin.model
        m.vis.map.znear = 0.001
        m.vis.quality.offsamples = 4
        self.renderer = stack.enter_context(mj.Renderer(m, 390, 390))
        self.camera = mj.MjvCamera()
        mj.mjv_defaultCamera(self.camera)
        self.opt = mj.MjvOption()
        self.opt.sitegroup[:] = 0
        with np.load(OUT / f"{name}.npz") as saved:
            self.poses = saved["poses"]
            self.history = saved["history"]
        if len(self.history) != a.DONE + 1 or abs(self.history[-1, 2] + 52) >= 1:
            raise ValueError("Expected a complete insertion")

    def draw(self, im, tick):
        i = self.case.index
        left = i * 398 + 6
        cam = self.camera
        close = a.smooth((tick - 1080) / 575) * (1 - a.smooth((tick - 2130) / 440))
        cam.azimuth = 164 + close * 7
        cam.distance = 0.59 - 0.25 * close
        cam.elevation = -24 + close * 6
        focus = self.scene.holes[i].copy()
        focus[2] += 0.031
        start = np.array([0.265, -0.079, 0.355])
        start[2] += 0.054 * a.smooth((tick - 680) / 375) * (1 - a.smooth((tick - 1150) / 385))
        cam.lookat[:] = start + close * (focus - start)
        d = self.twin.data
        d.qpos[:] = self.poses[tick // 5]
        mj.mj_forward(self.twin.model, d)
        self.renderer.update_scene(d, camera=cam, scene_option=self.opt)
        im.paste(Image.fromarray(self.renderer.render()), (left, 100))
        draw = ImageDraw.Draw(im)
        color = COLORS[i]
        draw.ellipse((left + 15, 70, left + 27, 82), fill=color)
        draw.text(
            (left + 36, 64),
            ("Red   /   Hole 1", "Yellow   /   Hole 2")[i],
            font=font(19),
            fill=color,
        )
        draw.text(
            (left + 375, 67),
            ("1.0", "0.5")[i] + " mm clearance",
            anchor="ra",
            font=font(15),
            fill=GRAY,
        )
        x, y, z, tilt = self.history[tick]
        draw.text((left + 15, 500), f"XY   {np.hypot(x, y):.2f} mm", font=font(16), fill="white")
        draw.text((left + 168, 500), f"Tilt   {tilt:.2f}°", font=font(16), fill="white")
        draw.text((left + 375, 500), f"Z   {z:+.1f} mm", anchor="ra", font=font(16), fill="white")


def compose(panels, tick):
    im = Image.new("RGB", (800, 600), INK)
    draw = ImageDraw.Draw(im)
    draw.text(
        (19, 10), "TASK 1     /     Continuous insertion", font=font(25, "Heavy"), fill="white"
    )
    draw.text(
        (780, 17),
        "ROUTE A     •     MuJoCo     •     2\N{MULTIPLICATION SIGN}",
        anchor="ra",
        font=font(17),
        fill=MINT,
    )
    draw.line((20, 53, 780, 53), fill="#344553")
    for panel in panels:
        panel.draw(im, tick)
    phase = next(
        text
        for end, text in [
            (a.GRASP, "Approach"),
            (a.LIFT, "Side grasp"),
            (960, "Lift"),
            (1335, "Carry"),
            (a.GATE, "Align in motion"),
            (a.SEAT, "Gate passed   /   Insert"),
            (a.RELEASE, "Release"),
            (a.HIGH, "Vertical retract"),
            (a.DONE + 1, "Return to ready"),
        ]
        if tick < end
    )
    draw.text((20, 536), phase, font=font(21), fill=MINT)
    draw.text(
        (780, 540), f"{tick / a.HZ:04.1f} s   /   17.6 s", anchor="ra", font=font(18), fill="white"
    )
    draw.rounded_rectangle((20, 575, 780, 581), 3, fill="#384857")
    draw.rectangle((20, 575, 20 + 760 * tick / a.DONE, 581), fill=MINT)
    for t in (a.GRASP, a.LIFT, a.GATE, a.SEAT, a.HIGH):
        x = 20 + 760 * t / a.DONE
        draw.line((x, 572, x, 584), fill="white", width=2)
    return im


def render():
    dest = OUT / "task1_routeA_sim_4x3.gif"
    filters = (
        "split[a][b];[a]palettegen=stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "800x600",
        "-r",
        "20",
        "-i",
        "-",
        "-filter_complex_threads",
        "1",
        "-filter_complex",
        filters,
        "-loop",
        "0",
        str(dest),
    ]
    with ExitStack() as stack:
        panels = [Panel(n, stack) for n in NAMES]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            for tick in range(0, a.DONE, 15):
                writer.stdin.write(compose(panels, tick).tobytes())
        if writer.returncode:
            raise RuntimeError("GIF encoding failed")
    with Image.open(dest) as im:
        duration = 0
        for k in range(im.n_frames):
            im.seek(k)
            duration += im.info["duration"]
        if im.size != (800, 600) or duration != 8800:
            raise ValueError("Unexpected dimensions or timing")
        print(im.size, im.n_frames, duration)


def chart(names, filename, title):
    """Plot signed command differences, preserving samples on both sides of every join."""
    image = Image.new("RGB", (1640, 1140), "#f7fafc")
    draw = ImageDraw.Draw(image)
    draw.text((52, 32), title, font=font(36, "Heavy"), fill=INK)
    draw.text(
        (53, 87),
        "150 Hz commands   /   Thin vertical lines mark replacements. The dark line marks the gate or early brake.",
        font=font(22),
        fill="#546980",
    )
    palette = ("#206493", "#c04d36", "#2d8273", "#b46d00", "#7451b3", "#cc5180", "#263550")
    for j, color in enumerate(palette):
        x = 920 + j * 94
        draw.line((x, 55, x + 28, 55), fill=color, width=5)
        draw.text((x + 34, 44), f"J{j + 1}", fill=INK, font=font(18))
    for i, name in enumerate(names):
        with np.load(OUT / f"{name}.npz") as saved:
            q, splices = saved["q"], saved["splices"]
        x0 = 128 + 795 * i
        x1 = x0 + 666
        end = min(1815, len(q) - 1)
        start = 780
        event = min(a.GATE, len(q) - 1 - a.BRAKE)

        def xpos(t, x0=x0, start=start, end=end):
            return x0 + (t - start) * 666 / (end - start)

        draw.text(
            (x0, 143),
            ("Red" if name.startswith("R") else "Yellow") + f"   /   {name}",
            font=font(26, "Heavy"),
            fill=INK,
        )
        draw.text(
            (x1, 146), f"{len(splices)} replacements", anchor="ra", font=font(21), fill="#546980"
        )
        for order, label in enumerate(
            ("Velocity   ·   rad/s", "Acceleration   ·   rad/s²", "Jerk   ·   rad/s³"), 1
        ):
            values = np.diff(q, n=order, axis=0) * a.HZ**order
            t = np.arange(len(values)) + order / 2
            region = (t >= start) & (t <= end)
            peak = np.max(abs(values[region]))
            y = 228 + (order - 1) * 288
            draw.text((x0, y - 37), label, font=font(21), fill=INK)
            draw.text((x1, y - 37), f"Peak  {peak:.3f}", anchor="ra", font=font(20), fill=INK)
            draw.rectangle((x0, y, x1, y + 210), fill="white")
            for k in splices:
                if start <= k <= end:
                    draw.line((xpos(k), y, xpos(k), y + 210), fill="#dbe3ee")
            draw.line((xpos(event), y, xpos(event), y + 210), fill="#525e6d", width=2)
            for v in (-1, 0, 1):
                height = y + 105 - 97 * v
                draw.line((x0, height, x1, height), fill="#bdcad7" if v == 0 else "#ebeff5")
                draw.text(
                    (x0 - 12, height), f"{peak * v:.2f}", anchor="rm", font=font(17), fill="#546980"
                )
            for j, col in enumerate(palette):
                draw.line(
                    list(
                        zip(xpos(t[region]), y + 105 - values[region, j] / peak * 97, strict=True)
                    ),
                    fill=col,
                    width=2,
                )
            if order == 3:
                for second in range(6, 1 + end // a.HZ):
                    draw.text(
                        (xpos(second * a.HZ), y + 221),
                        str(second),
                        font=font(18),
                        fill=INK,
                        anchor="ma",
                    )
                draw.text(
                    ((x0 + x1) // 2, y + 256),
                    "Simulation time (s)",
                    font=font(20),
                    fill=INK,
                    anchor="ma",
                )
    image.save(OUT / filename)


if __name__ == "__main__":
    chart(NAMES, "spline_continuity.png", "Carry and continuous entry")
    chart(("RF", "YF"), "brake_continuity.png", "Slip and gate rejection")
    render()
