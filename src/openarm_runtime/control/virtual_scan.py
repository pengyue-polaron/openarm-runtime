"""Calibrated synthetic depth, known task and coarse staging zones, no object IDs."""

from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from .depth_scene import DESK, Pose
from .real2sim_runner import scene_xml
from .refined_twin import compliant
from .sim_twin import MuJoCoSimTwin
from .tabletop import tabletop
from .tabletop_runner import HANG, POUR, insertion_scene

LAYOUTS = {
    "insert": {"red": insertion_scene().tubes[0].pose, "rack": insertion_scene().rack},
    "pour": POUR,
    "hang": HANG,
}


def tubes(poses):
    scene = replace(insertion_scene(), rack=poses["rack"])
    red, *seated = scene.tubes
    items = [replace(red, pose=poses["red"])]
    for tube in seated:
        x, y = scene.holes[tube.hole - 1, :2]
        items.append(replace(tube, pose=replace(tube.pose, x=x, y=y)))
    return replace(scene, tubes=tuple(items))


def build(task, poses, visual=None):
    if task != "insert":
        return tabletop(poses, beads=task == "pour", refined=True, visual=visual)
    root = compliant(ET.fromstring(scene_xml(tubes(poses), free_rack=True)))
    if visual:
        visual(root)
    return MuJoCoSimTwin(scene_xml=ET.tostring(root, encoding="unicode"))


def cameras(task):
    center = np.mean([p.xyz for p in LAYOUTS[task].values()], axis=0)
    for az, el in [(65, -36), (120, -40), (180, -59), (240, -40), (295, -36)]:
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = np.add(center, [0, 0, 0.10])
        cam.distance = 0.78
        cam.azimuth, cam.elevation = az, el
        yield cam


def calibration(renderer):
    # MuJoCo renders the centre eye when stereo is off. Camera axes are RDF.
    left, right = renderer.scene.camera
    f = renderer.height * left.frustum_near / (left.frustum_top - left.frustum_bottom)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([np.cross(left.forward, left.up), -left.up, left.forward])
    transform[:3, 3] = (left.pos + right.pos) / 2
    return f, transform


def scan(task, twin, rng, noise_mm):
    m, d = twin.model, twin.data
    kin = twin.kinematics
    twin.set_bimanual_state(kin.park_rad["left"], kin.park_rad["right"])
    mj.mj_forward(m, d)
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    depths, colors, extrinsics = [], [], []
    with mj.Renderer(m, height=480, width=640) as renderer:
        for cam in cameras(task):
            renderer.update_scene(d, camera=cam, scene_option=opt)
            f, transform = calibration(renderer)
            extrinsics.append(transform)
            colors.append(renderer.render())
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            depths.append(
                np.round(depth * 1000 + rng.normal(0, noise_mm, depth.shape)).astype(np.uint16)
            )
    return {
        "rgb": np.stack(colors),
        "depth_mm": np.stack(depths),
        "world_from_camera": np.stack(extrinsics),
        "focal_px": f,
    }


def unproject(depth_mm, world_from_camera, focal_px):
    _, h, w = depth_mm.shape
    v, u = np.indices((h, w))
    rays = np.stack(
        [(u + 0.5 - w / 2) / focal_px, (v + 0.5 - h / 2) / focal_px, np.ones_like(u)], axis=-1
    )
    points = []
    for depth, tf in zip(depth_mm, world_from_camera, strict=True):
        xyz = (rays.reshape(-1, 3) @ tf[:3, :3].T) * depth.reshape(-1, 1) * 0.001 + tf[:3, 3]
        xyz[:, 2] -= DESK
        points.append(xyz[(xyz[:, 2] > 0.006) & (xyz[:, 2] < 0.33)])
    return np.vstack(points)


def fit_shape(xy, radius, square=False):
    if len(xy) < 60:
        raise ValueError("insufficient surface samples")
    center = np.percentile(xy, [2, 98], axis=0).mean(axis=0)

    def residual(p):
        delta = xy - p[:2]
        if not square:
            return np.linalg.norm(delta, axis=1) - radius
        c, s = np.cos(p[2]), np.sin(p[2])
        local = delta @ np.array([[c, -s], [s, c]])
        return np.max(np.abs(local), axis=1) - radius

    result = least_squares(
        residual, np.r_[center, 0.0] if square else center, loss="soft_l1", f_scale=0.0007
    )
    if not result.success or np.median(abs(result.fun)) > 0.003:
        raise ValueError("poor surface fit")
    return Pose(*result.x[:2], yaw=result.x[2] if square else 0.0)


def estimate(task, cloud):
    # Work in metres above the desk. Zones disambiguate the known task props.
    def band(name, lo, hi, r):
        origin = LAYOUTS[task][name].xyz[:2]
        dist = np.linalg.norm(cloud[:, :2] - origin, axis=1)
        return cloud[(dist < r) & (cloud[:, 2] > lo) & (cloud[:, 2] < hi)]

    if task == "insert":
        foot = fit_shape(band("red", 0.010, 0.050, 0.058)[:, :2], 0.0165)
        cap = fit_shape(band("red", 0.071, 0.107, 0.058)[:, :2], 0.014, True)
        # Known protocol: holes 2 and 3 occupied. Infer the rack axis from their handles.
        handles = band("rack", 0.076, 0.110, 0.12)[:, :2]
        split = np.percentile(handles[:, 1], [1, 99]).mean()
        mid = fit_shape(handles[handles[:, 1] < split], 0.014, True)
        far = fit_shape(handles[handles[:, 1] >= split], 0.014, True)
        delta = far.xyz - mid.xyz
        if abs(np.linalg.norm(delta) - 0.060) > 0.003:
            raise ValueError("rack pitch mismatch")
        return {
            "red": replace(foot, yaw=cap.yaw),
            "rack": replace(mid, yaw=np.arctan2(delta[1], delta[0])),
        }
    if task == "pour":
        return {
            name: fit_shape(band(name, 0.018, 0.058, 0.079)[:, :2], radius)
            for name, radius in (("source", 0.03185), ("target", 0.037))
        }
    post = fit_shape(band("tree", 0.022, 0.104, 0.06)[:, :2], 0.011, True)
    wall = band("amber", 0.012, 0.070, 0.078)[:, :2]
    initial = fit_shape(wall, 0.0385)
    radius = np.linalg.norm(wall - initial.xyz[:2], axis=1)
    mug = fit_shape(wall[abs(radius - 0.0385) < 0.002], 0.0385)
    xy = band("amber", 0.028, 0.077, 0.110)[:, :2] - mug.xyz[:2]
    dist = np.linalg.norm(xy, axis=1)
    handle = xy[(dist > 0.058) & (dist < 0.072)]
    if len(handle) < 15:
        raise ValueError("handle not visible")
    x, y = np.median(handle, axis=0)
    return {"amber": replace(mug, yaw=np.arctan2(y, x)), "tree": post}
