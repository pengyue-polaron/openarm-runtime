"""Replay the matched MuJoCo trials at 2x. Render geometry never drives contacts."""

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render_tabletop import detailed

from openarm_runtime.control.hang_factory import OUTPUT, case, simulate
from openarm_runtime.control.hang_sim import station

INDEX = 3
VIDEO = OUTPUT / "task3_hang_real2sim_roundtrip.mp4"
FONTS = [ImageFont.truetype("DejaVuSans-Bold.ttf", size) for size in (16, 20, 25)]


def scene(root):
    detailed(root)
    root.find("visual/headlight").set("ambient", ".52 .52 .52")
    root.find(".//geom[@name='peg2']").set("rgba", ".89 .58 .23 1")
    for geom in root.findall(".//body[@name='amber']/geom"):
        geom.set("rgba", ".91 .36 .055 .91")


def main():
    poses, dest, stress, _ = case("paired", INDEX)
    twin = station(poses, stress.mu, scene)
    m, d = twin.model, twin.data
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    opt.geomgroup[5] = 0
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    with (
        mj.Renderer(m, height=600, width=960) as renderer,
        av.open(str(VIDEO), "w", options={"movflags": "+faststart"}) as out,
    ):
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height = 960, 720
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "15", "preset": "fast", "threads": "3"}
        for old in (True, False):
            trial = simulate("paired", INDEX, old, replay=True)
            s = trial.stats
            if s["hang"] == old or (not old and not s["reset"]):
                raise ValueError("Trial outcome changed")
            color = "#ff946f" if old else "#55e3cc"
            stages = [name for name, _ in trial.frames]
            focus = stages.index("thread") if old else stages.index("align")
            wide = stages.index("retreat" if old else "transport")
            prev = ""
            print(old, s, flush=True)
            for i, (stage, qpos) in enumerate(trial.frames):
                if i % 2:
                    continue
                d.qpos[:] = qpos
                mj.mj_forward(m, d)
                u = np.clip(min((i - focus + 30) / 30, (wide + 28 - i) / 32), 0, 1)
                u = u * u * (3 - 2 * u)
                cam.lookat[:] = [0.35, -0.159, 0.388] + u * np.array([0.028, 0.020, -0.003])
                cam.distance = 0.72 - 0.368 * u
                cam.azimuth = 121 - 36 * u
                cam.elevation = -25 + 12 * u
                renderer.update_scene(d, camera=cam, scene_option=opt)
                frame = Image.new("RGB", (960, 720), "#101b29")
                frame.paste(Image.fromarray(renderer.render()), (0, 60))
                draw = ImageDraw.Draw(frame)
                title = "01    Open loop" if old else "02    Closed loop"
                draw.text((23, 14), title, font=FONTS[2], fill=color)
                draw.text(
                    (936, 20),
                    "TASK 03     /     MUJOCO     /     2×",  # noqa: RUF001
                    font=FONTS[0],
                    anchor="ra",
                    fill="#d3dfef",
                )
                if stage not in ("settle", "exposure"):
                    prev = stage
                phase = prev.replace("proof lift", "Test lift").capitalize() or "Observe"
                detail = f"{stress.droop_mm} mm droop     {stress.tilt_deg}° tilt     μ {stress.mu}"
                if old and i >= stages.index("release"):
                    phase = "Support lost"
                    detail = f"Peak tree shift   {s['shift_mm']:.2f} mm"
                if not old:
                    if i >= focus and i < stages.index("release"):
                        detail = "Five views    /    60 ms delay"
                        if i >= stages.index("thread"):
                            detail = f"Entry error    {s['true_gap_mm']:.2f} mm    /    {s['true_angle_deg']:.2f}°"
                    if i >= stages.index("release"):
                        detail = "Hang    /    Recorded"
                    if i >= stages.index("verify"):
                        phase = "Verify support"
                        detail = "Handle on peg 2    /    Gripper clear"
                    if i >= stages.index("pregrasp"):
                        phase = prev.capitalize()
                        detail = "Reset    /    Unrecorded"
                    if i >= stages.index("place"):
                        detail = f"Target   ({dest.x * 1000:.1f}, {dest.y * 1000:.1f}) mm    {np.degrees(dest.yaw):+.1f}°"
                    if i >= stages.index("ready"):
                        phase = "Reset complete"
                        detail = f"Desk error   {s['reset_mm']:.2f} mm     Tree shift   {s['shift_mm']:.2f} mm"
                draw.text((22, 676), phase, font=FONTS[1], fill=color)
                draw.text((938, 678), detail, font=FONTS[0], anchor="ra", fill="#f3f5ff")
                draw.rectangle([0, 660, int(960 * (i + 1) / len(stages)), 663], fill=color)
                for packet in stream.encode(av.VideoFrame.from_image(frame)):
                    out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


if __name__ == "__main__":
    main()
