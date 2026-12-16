"""December tabletop survey and free-body models. All dimensions in metres."""

from xml.etree import ElementTree as ET

import numpy as np

from .depth_scene import RACK, Pose
from .real2sim_runner import scene_xml, station
from .refined_twin import compliant
from .sim_twin import MuJoCoSimTwin

CUPS = {
    "source": RACK.parent / "prop_t2_source_cup_64x88_v3.stl",
    "target": RACK.parent / "prop_t2_target_cup_84to74x90_v3.stl",
}
SURVEY = {
    "source": Pose(0.605, 0.065),
    "target": Pose(0.4175, 0.1255),
    "tree": Pose(0.414, -0.028, yaw=np.deg2rad(-12)),
    "amber": Pose(0.437, -0.170, yaw=np.deg2rad(76)),
    "teal": Pose(0.540, -0.054, yaw=np.deg2rad(-57)),
    "red": Pose(0.519, 0.106, yaw=np.deg2rad(-132)),
}
# Local outward direction, axis height at post face and tip, bottom to top.
PEGS = [
    ((0, 1), 0.114, 0.142),
    ((0, -1), 0.137, 0.166),
    ((-1, 0), 0.178, 0.206),
    ((1, 0), 0.199, 0.228),
    ((0, 1), 0.261, 0.290),
    ((0, -1), 0.280, 0.309),
]
TINT = {"amber": ".58 .28 .06 .78", "red": ".72 .16 .035 .78", "teal": ".02 .37 .40 .8"}
CLEAR = "0 0 0 0"


def vec(values):
    return " ".join(map(str, values))


def geom(body, kind, pos, size, color, **kw):
    ET.SubElement(
        body,
        "geom",
        type=kind,
        pos=vec(pos),
        size=vec(size),
        rgba=color,
        solref=".003 1",
        density="650",
        **kw,
    )


def vessel(body, radius, height, wall, bottom, color, upside=False):
    """Tangent wall facets keep the cavity open to fingers, pegs and particles."""
    floor_z = height - bottom / 2 if upside else bottom / 2
    geom(body, "cylinder", [0, 0, floor_z], [radius, bottom / 2], color)
    for a in np.arange(32) * np.pi / 16:
        r = radius - wall / 2
        geom(
            body,
            "box",
            [r * np.cos(a), r * np.sin(a), height / 2 + (0 if upside else bottom / 2)],
            [wall / 2, r * np.tan(np.pi / 32), (height if upside else height - bottom) / 2],
            color,
            euler=f"0 0 {a}",
        )


def tree(body):
    wood = ".30 .12 .057 1"
    geom(body, "cylinder", [0, 0, 0.007], [0.070, 0.007], wood, name="base")
    geom(body, "box", [0, 0, 0.1545], [0.011, 0.011, 0.1405], wood, name="post")
    for i, ((x, y), h, z) in enumerate(PEGS, 1):
        ET.SubElement(
            body,
            "geom",
            type="capsule",
            name=f"peg{i}",
            size=".0045",
            fromto=vec([x * 0.011, y * 0.011, h, x * 0.068, y * 0.068, z]),
            rgba=wood,
            solref=".003 1",
        )


def mug(body, name, *, upside=False):
    color = TINT[name]
    vessel(body, 0.0385, 0.104, 0.0028, 0.006, color, upside=upside)
    # 22 mm clear aperture, 8 mm section. Orientation is independent of tint.
    z = 0.050 if upside else 0.054
    for dz in [-0.034, 0.034]:
        geom(body, "box", [0.051, 0, z + dz], [0.014, 0.005, 0.004], color)
    geom(body, "box", [0.065, 0, z], [0.004, 0.005, 0.035], color)


def tabletop(
    poses, *, inverted=(), rack=None, beads=False, bead_count=4, refined=False, visual=None
):
    root = ET.fromstring(scene_xml(rack, free_rack=True)) if rack else station().getroot()
    world = root.find("worldbody")
    root.find(".//material[@name='desk_oak']").set("rgba", ".12 .18 .20 1")
    # Fin-Ray pad tip +95.744 mm from hand, inner face 43 mm at full slide.
    for side in ("left", "right"):
        for i, sign in [(1, -1), (2, 1)]:
            pad = world.find(f".//geom[@name='{side}_f{i}']")
            pad.attrib.update(pos=f"0 {-sign * 0.002} .047872", size=".010 .005 .032872")
    for name, pose in poses.items():
        body = ET.SubElement(world, "body", name=name, pos=vec(pose.xyz), euler=f"0 0 {pose.yaw}")
        ET.SubElement(body, "freejoint")
        if name == "tree":
            tree(body)
        elif name in TINT:
            mug(body, name, upside=name in inverted)
        else:
            ET.SubElement(
                root.find("asset"), "mesh", name=name, file=str(CUPS[name]), scale=".001 .001 .001"
            )
            color = ".96 .97 1 1" if name == "source" else "1 .62 .025 1"
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=name,
                rgba=color,
                mass="0",
                contype="0",
                conaffinity="0",
            )
            if name == "source":
                vessel(body, 0.032, 0.088, 0.0028, 0.007, CLEAR)
            else:
                vessel(body, 0.037, 0.090, 0.003, 0.009, CLEAR)
                geom(body, "cylinder", [0, 0, 0.002], [0.042, 0.002], CLEAR)
    if beads:
        if bead_count == 4:
            points = [(x, y, 0.014) for x, y in [(-0.009, 0), (0.009, 0), (0, 0.011), (0, -0.011)]]
        elif 1 <= bead_count <= 38:
            # Two layers of a hexagonal bed. The outer centres are 22.6 mm from the axis.
            points = []
            for layer in range(2):
                points.append((0, 0, 0.013 + layer * 0.0115))
                for n, radius in ((6, 0.0113), (12, 0.0226)):
                    for a in (np.arange(n) + layer * 0.5) * 2 * np.pi / n:
                        points.append(
                            (radius * np.cos(a), radius * np.sin(a), 0.013 + layer * 0.0115)
                        )
        else:
            raise ValueError("Unsupported bead count")
        for i, point in enumerate(points[:bead_count]):
            b = ET.SubElement(
                world, "body", name=f"bead{i}", pos=vec(np.add(poses["source"].xyz, point))
            )
            ET.SubElement(b, "freejoint")
            geom(
                b,
                "sphere",
                [0, 0, 0],
                [0.0055],
                ".9 .05 .03 1",
                friction=".25 .001 .0001",
                priority="2",
            )
    if refined:
        compliant(root)
    if visual:
        visual(root)
    return MuJoCoSimTwin(scene_xml=ET.tostring(root, encoding="unicode"))
