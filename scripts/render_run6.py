"""Render the checked MuJoCo qpos history at 2x with a second fixed arm view."""

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render_tabletop import detailed
from task3_motion import actual, dp, sim


def visual(root):
    actual(root)
    detailed(root)
    root.find("visual/headlight").set("ambient", ".54 .54 .54")
    root.find(".//geom[@name='peg2']").set("rgba", ".97 .60 .14 1")


def render(p, scene, out):
    twin = sim.station(scene, 0.85, visual)
    m, d = twin.model, twin.data
    m.vis.quality.offsamples = 2
    m.vis.quality.shadowsize = 512
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    opt.geomgroup[5] = 0
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    stages = [label for label, _ in p.frames]
    start = stages.index("carry")
    end = stages.index("exit")
    path = out / "task3_run6_fixed_sim.mp4"
    fonts = [ImageFont.truetype("DejaVuSans-Bold.ttf", n) for n in [13, 16, 21]]
    checker = dp.SceneCollisionChecker(dp.KIN)
    qidx = twin._qpos_idx["right"]
    with (
        mj.Renderer(m, height=496, width=800) as main,
        mj.Renderer(m, height=144, width=214) as inset,
        av.open(str(path), "w", options={"movflags": "+faststart"}) as video,
    ):
        stream = video.add_stream("libx264", rate=30)
        stream.width, stream.height = 800, 600
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "15", "preset": "fast", "threads": "3"}
        for i in range(0, len(p.frames), 2):
            stage, q = p.frames[i]
            d.qpos[:] = q
            mj.mj_forward(m, d)
            u = np.clip(min((i - start + 3) / 45, (end + 38 - i) / 42), 0, 1)
            u = u * u * (3 - 2 * u)
            cam.lookat[:] = [0.329, -0.047, 0.387] + u * np.array([0.010, 0.081, 0.012])
            cam.distance = 0.795 - 0.414 * u
            cam.elevation = -24 + 13 * u
            cam.azimuth = 126 - 32 * u
            main.update_scene(d, camera=cam, scene_option=opt)
            frame = Image.new("RGB", (800, 600), "#101e2b")
            frame.paste(Image.fromarray(main.render()), (0, 54))
            draw = ImageDraw.Draw(frame)
            cam.lookat[:] = [0.145, -0.06, 0.49]
            cam.distance = 0.84
            cam.elevation = -61
            cam.azimuth = 159
            inset.update_scene(d, camera=cam, scene_option=opt)
            inset.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            inset.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
            draw.rectangle((571, 66, 788, 213), fill="#e6ebec")
            frame.paste(Image.fromarray(inset.render()), (573, 68))
            teal = "#62e3d5"
            draw.text((18, 13), "PEG 2    /    RUN 6", font=fonts[2], fill=teal)
            draw.text(
                (782, 16), "MUJOCO SIMULATION    •    2x", font=fonts[1], anchor="ra", fill="white"
            )
            title = {
                "slide": "Slide in",
                "align": "Align aperture",
                "level": "Level mug",
                "lower": "Seat handle",
                "exit": "Clear stand",
                "verify": "Hanging on Peg 2",
            }.get(stage, stage.capitalize())
            draw.text((18, 564), title, font=fonts[1], fill="white")
            gap = 1000 * checker.forearm_torso_gap("right", p.frame_commands[i][:7] - dp.BIAS)
            draw.text(
                (781, 565),
                f"Planned forearm gap   {gap:.1f} mm       J7   {np.degrees(q[qidx[6]]):+.1f}°      {i / 30:04.1f} s",
                font=fonts[0],
                fill=teal,
                anchor="ra",
            )
            draw.rectangle((0, 596, round(799 * i / (len(stages) - 1)), 599), fill=teal)
            for packet in stream.encode(av.VideoFrame.from_image(frame)):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
