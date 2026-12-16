"""Render three independent physics trials and optionally the archived survey."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from openarm_runtime.control.depth_scene import (
    DESK,
    ROOT,
    Pose,
    capture_rs_scene,
    fuse,
    reconstruct,
)
from openarm_runtime.control.real2sim_runner import scene_xml, verify
from openarm_runtime.control.refined_twin import PATCHES, STL, compliant, contact_face, finray_mesh
from openarm_runtime.control.sim_twin import MuJoCoSimTwin
from openarm_runtime.control.tabletop import SURVEY, tabletop
from openarm_runtime.control.tabletop_runner import HANG, POUR, insertion_scene, rollout


def finray(root, finger, name, sign):
    # The print STL is length / depth / width, in mm. Skin the front to the
    # simulated patches and keep the mounting portion fixed on the carriage.
    verts, faces = finray_mesh(STL, sign)

    def fmt(arr):
        return " ".join(map(str, arr.ravel()))

    skin = ET.SubElement(
        root.find("deformable"),
        "skin",
        name=name,
        vertex=fmt(verts),
        face=fmt(faces),
        rgba=".14 .48 .56 1",
    )
    start, length, _, _ = contact_face(sign)
    coord = np.clip((verts[:, 2] - start) * PATCHES / length - 0.5, 0, PATCHES - 1)
    flex = np.clip((verts[:, 2] - 0.013) / 0.016, 0, 1)
    weights = {finger.get("name"): 1 - flex}
    for j in range(PATCHES):
        weights[f"{name}_pad{j}"] = flex * np.maximum(0, 1 - np.abs(coord - j))
    for body, w in weights.items():
        idx = np.flatnonzero(w > 0)
        ET.SubElement(
            skin,
            "bone",
            body=body,
            bindpos="0 0 0",
            bindquat="1 0 0 0",
            vertid=fmt(idx),
            vertweight=fmt(w[idx]),
        )
    ET.SubElement(
        finger,
        "geom",
        type="box",
        size=".013 .011 .009",
        pos=f"0 {sign * 0.008} .006",
        mass="0",
        contype="0",
        conaffinity="0",
        material="hand_mat",
    )


def detailed(root):
    reference = ROOT / "mujoco/openarm_base.xml"
    model = ET.parse(reference)
    asset = root.find("asset")
    ET.SubElement(root, "deformable")
    asset.find("material[@name='desk_oak']").set("rgba", ".085 .105 .115 1")
    asset.find("texture[@name='grid_tex']").attrib.update(rgb1=".49 .50 .51", rgb2=".51 .52 .53")
    root.find("visual/headlight").attrib.update(diffuse=".35 .35 .35", specular=".12 .12 .12")
    root.find("worldbody/light").set("diffuse", ".54 .53 .50")
    for body in root.find("worldbody").iter("body"):
        name = body.get("name", "")
        if not name.startswith("xarm_"):
            if "_pad" in name:
                for geom in body.findall("geom"):
                    geom.set("group", "5")
            continue
        for geom in body.findall("geom"):
            geom.set("group", "5")
        if name.endswith("_finger"):
            side, jaw = name.split("_")[1:3]
            sign = -1 if jaw == "right" else 1
            finray(root, body, f"{side}_f{1 if sign < 0 else 2}", sign)
            continue
        source = model.find(f".//body[@name='{name}']/geom[@group='1']")
        if source is None:
            continue
        mesh = source.get("mesh")
        path = model.find(f"asset/mesh[@name='{mesh}']").get("file")
        ET.SubElement(asset, "mesh", name=mesh, file=str(reference.parent / path))
        material = source.get("material")
        if asset.find(f"material[@name='{material}']") is None:
            asset.append(model.find(f"asset/material[@name='{material}']"))
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=mesh,
            mass="0",
            contype="0",
            conaffinity="0",
            material=material,
        )


def views(name, u):
    if name == "survey":
        return [
            ([0.38, 0, 0.405], 1.18, 138 + 84 * u, -22),
            ([0.438, -0.018, 0.355], 0.785, 220 - 84 * u, -48),
        ]
    if name == "insert":
        return [
            ([0.275, -0.125, 0.42], 0.98, 146, -30),
            ([0.30, -0.14, 0.36], 0.48, 158, -23),
        ]
    if name == "pour":
        top = np.clip((u - 0.69) / 0.23, 0, 1)
        top = top * top * (3 - 2 * top)
        return [
            ([0.315, 0.185, 0.43], 0.98, 219, -30),
            (
                [0.395 + 0.075 * top, 0.2 - 0.05 * top, 0.36 - 0.05 * top],
                0.50 - 0.20 * top,
                186,
                -26 - 58 * top,
            ),
        ]
    return [([0.30, -0.14, 0.43], 1.02, 141, -30), ([0.36, -0.15, 0.364], 0.5, 89, -14)]


def render(path, twin, states, labels):
    import av

    m = twin.model
    compression = [m.jnt_qposadr[j] for j in range(m.njnt) if "_compression" in m.joint(j).name]
    if compression:
        print(
            "peak pad compression (mm)",
            np.max(np.asarray(states)[:, compression]) * 1000,
            flush=True,
        )
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    opt.geomgroup[5] = 0
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    small = ImageFont.truetype("DejaVuSans.ttf", 17)
    with (
        mj.Renderer(m, height=600, width=720) as renderer,
        av.open(str(path), "w", options={"movflags": "+faststart"}) as out,
    ):
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height = 1440, 664
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "fast", "crf": "16", "threads": "4"}
        for i, state in enumerate(states):
            d.qpos[:] = state
            mj.mj_forward(m, d)
            frame = Image.new("RGB", (1440, 664), "#101921")
            draw = ImageDraw.Draw(frame)
            for j, (center, dist, az, el) in enumerate(views(path.stem, i / len(states))):
                if compression and j == 0:
                    center = [0.25, center[1] * 0.65, 0.46]
                    dist = 1.25
                if compression and j == 1 and path.stem == "insert":
                    center = np.add(d.body("tube0").xpos, [0, 0, 0.08])
                    dist, az, el = 0.34, 130, -21
                cam.lookat[:] = center
                cam.distance, cam.azimuth, cam.elevation = dist, az, el
                renderer.update_scene(d, camera=cam, scene_option=opt)
                rgb = renderer.render()
                if rgb.std() < 5:
                    raise ValueError("Blank view")
                frame.paste(Image.fromarray(rgb), (720 * j, 0))
                draw.text(
                    (720 * j + 22, 630),
                    labels[j],
                    font=font if j == 0 else small,
                    fill="#eff7fa",
                    anchor="lm",
                )
            draw.line((719, 0, 719, 600), fill="#101921", width=3)
            draw.text((1416, 630), f"{i / 30:05.2f} s", anchor="rm", font=small, fill="#82e2cf")
            draw.rectangle((0, 661, 1440 * (i + 1) / len(states), 663), fill="#66d2bf")
            video = av.VideoFrame.from_image(frame)
            video.pts = i
            out.mux(stream.encode(video))
        out.mux(stream.encode())
    print(path, len(states), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--refined", action="store_true")
    parser.add_argument("--flow", action="store_true")
    parser.add_argument("--survey", action="store_true", help="Also rebuild the mixed survey")
    args = parser.parse_args()
    args.refined = args.refined or args.flow
    out = args.scan / (
        "flow_renders" if args.flow else "cad_renders" if args.refined else "sim_renders"
    )
    out.mkdir(parents=True, exist_ok=True)
    scene = insertion_scene()
    states = []
    result = verify(
        scene,
        0,
        Pose(*scene.holes[0, :2], DESK + 0.006),
        video_frames=states,
        refined=args.refined,
        flow=args.flow,
    )
    xml = scene_xml(scene, free_rack=True)
    if args.refined:
        root = compliant(ET.fromstring(xml))
        detailed(root)
        xml = ET.tostring(root, encoding="unicode")
    print({"seconds": result.trajectory.duration_s, "error_mm": result.error_m * 1000})
    render(
        out / "insert.mp4",
        MuJoCoSimTwin(scene_xml=xml),
        states,
        ("01    /    Tube insertion     ·     Right arm", "Red tube    /    Hole 1"),
    )
    for name, poses, side, labels in [
        (
            "pour",
            POUR,
            "left",
            (
                "02    /    Pouring     ·     Left arm",
                "Side grasp    /    116° roll    /    Four free beads",
            ),
        ),
        (
            "hang",
            HANG,
            "right",
            (
                "03    /    Mug hanging     ·     Right arm",
                "Body grasp    /    Peg 2    /    Free release",
            ),
        ),
    ]:
        twin, states, stats = rollout(
            poses,
            side,
            refined=args.refined,
            visual=detailed if args.refined else None,
            flow=args.flow,
        )
        print({k: round(float(v), 5) for k, v in stats.items()}, flush=True)
        render(out / f"{name}.mp4", twin, states, labels)
    if not args.survey:
        return
    scene = reconstruct(fuse(capture_rs_scene(args.scan)))
    twin = tabletop(SURVEY, rack=scene, inverted=("teal",))
    kin = twin.kinematics
    twin.set_bimanual_state(kin.park_rad["left"], kin.park_rad["right"])
    render(
        out / "survey.mp4",
        twin,
        [twin.data.qpos] * 180,
        (
            "Reference    /    Tabletop survey     ·     15 Dec 2026",
            "Five RGB-D views    /    Fitted geometry",
        ),
    )


if __name__ == "__main__":
    main()
