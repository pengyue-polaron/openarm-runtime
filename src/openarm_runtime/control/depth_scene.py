"""Metric RGB-D fusion, table removal and upright CAD registration (metres, base frame)."""

from __future__ import annotations

import colorsys
import json
import os
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(os.getenv("OPENARM_CAD_ROOT", Path.home() / "Codespace/g3vla-workspace/real_robot"))
RACK = ROOT / "assets/openarm/task12_props_v3/prop_t1_tube_rack_3hole_v3.stl"
DIAMETER = {"red": 33, "yellow": 34, "white": 34.6}
TUBE_MESH = {color: ROOT / f"cad/props_t1_v5/Upright_D{d}.stl" for color, d in DIAMETER.items()}
DESK = 0.248
# cam1..cam5, in order of increasing rig Y.
ROLES = ("agent", "agent_4", "agent_5", "agent_3", "agent_2")
RIG_TO_BASE = np.eye(4)
RIG_TO_BASE[:3, 3] = [0.84, -0.02, DESK]
# Fixed optical corrections to printed mounts: desk-edge yaw (deg), XY from
# surveyed bore 1, height offset and desk normal in nominal rig coordinates.
# Calibrated once on rs_factory; all views then share a single rigid transform.
MOUNTS = [
    (1.58, -0.0003, 0.0629, -0.01373, [0.03277, 0.00355, 0.99946]),
    (-0.79, -0.0082, -0.0217, -0.01773, [0.02671, 0.03374, 0.99907]),
    (-0.45, -0.0081, -0.029, -0.01200, [0.03004, 0.01251, 0.99947]),
    (-1.69, 0.0058, -0.0422, -0.01423, [0.02355, -0.01071, 0.99967]),
    (-1.85, 0.0106, 0.0002, -0.00553, [0.00156, -0.02302, 0.99973]),
]


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float = DESK
    yaw: float = 0.0

    @property
    def xyz(self):
        return np.array([self.x, self.y, self.z])

    @property
    def rotation(self):
        return Rotation.from_euler("z", self.yaw).as_matrix()


@dataclass(frozen=True)
class Tube:
    pose: Pose
    color: str
    hole: int | None = None

    @property
    def mesh(self):
        return TUBE_MESH[self.color]


@dataclass(frozen=True)
class Scene:
    rack: Pose
    heights: tuple[float, ...]
    tubes: tuple[Tube, ...]

    @property
    def holes(self):
        return hole_centers(self.rack)

    @property
    def occupancy(self):
        return tuple(True if h > 0.080 else False if h < 0.068 else None for h in self.heights)


def hole_centers(rack):
    """Bore entrances, numbered along the positive rack axis."""
    return (
        rack.xyz + np.array([[-0.06, 0, 0.058], [0, 0, 0.058], [0.06, 0, 0.058]]) @ rack.rotation.T
    )


def capture_rs_scene(directory=None, roles=ROLES, *, calibration=None, pipelines=None):
    """Read aligned frames from disk, borrowed pipelines or temporary SDK owners."""
    path = Path(directory) if directory else None
    if path:
        calibration = path / "role_factory_calibration.json"
    meta = json.loads(Path(calibration).read_text()) if calibration else {}
    frames = {}
    for role in roles:
        if path:
            serial = meta[role]["rs_serial"]
            depth, rgb = (np.load(path / f"{serial}_{suffix}.npy") for suffix in ("depth_m", "rgb"))
            k = meta[role]["color_intrinsics"]
        else:
            import pyrealsense2 as rs

            pipe = (pipelines or {}).get(role)
            owned = pipe is None
            if owned:
                pipe = rs.pipeline()
                config = rs.config()
                config.enable_device(meta[role]["rs_serial"])
                config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
                pipe.start(config)
            try:
                align = rs.align(rs.stream.color)
                for _ in range(10 if owned else 1):
                    pair = align.process(pipe.wait_for_frames())
                color = pair.get_color_frame()
                d = pair.get_depth_frame()
                depth = np.asarray(d.get_data()) * d.get_units()
                rgb = np.asarray(color.get_data()).copy()
                if color.profile.format() == rs.format.bgr8:
                    rgb = rgb[:, :, ::-1]
                i = color.profile.as_video_stream_profile().intrinsics
                k = {"fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy, "coeffs": i.coeffs}
            finally:
                if owned:
                    pipe.stop()
        frames[role] = (depth, rgb, k)
    return frames


def deproject(depth, rgb, k):
    v, u = np.nonzero((depth > 0.05) & (depth < 1.5))
    K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])
    xy = cv2.undistortPoints(np.column_stack((u, v)).astype(float), K, np.array(k["coeffs"]))
    return np.c_[xy.reshape(-1, 2), np.ones(len(u))] * depth[v, u, None], rgb[v, u]


def plane(points, up):
    """RANSAC followed by orthogonal inlier refinement."""
    rng = np.random.default_rng(7)
    p = points[rng.choice(len(points), min(6000, len(points)), replace=False)]
    a, b, c = p[rng.integers(len(p), size=(3, 128))]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    h = -(a * n).sum(1)
    i = np.argmax((np.abs(p @ n.T + h) < 0.005).sum(0) * (np.abs(n @ up) > 0.92))
    normal, height = n[i], h[i]
    for _ in range(4):
        q = p[abs(p @ normal + height) < 0.005]
        normal = np.linalg.eigh(np.cov(q.T))[1][:, 0]
        normal *= np.sign(normal @ up)
        height = -q.mean(0) @ normal
    return normal, height


def camera_mount(i, cam):
    """Optical frame to surveyed rig, in metres."""
    z = np.array(cam["local_look_dir"])
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z]).T
    yaw, dx, dy, dz, n = MOUNTS[i]
    local = np.eye(4)
    level = Rotation.align_vectors([[0, 0, 1]], [n])[0].as_matrix()
    local[:3, :3] = level @ Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ R
    local[:3, 3] = np.add(cam["local_pos_m"], [dx, dy, dz])
    return local


def fuse(
    frames,
    rig_to_base=RIG_TO_BASE,
    *,
    wrist_to_base=None,
    rig_spec=ROOT / "mujoco/rig_spec.json",
    max_height=0.15,
    views=None,
):
    cameras = (
        json.loads(Path(rig_spec).read_text())["local_cameras"] if set(frames) & set(ROLES) else []
    )
    clouds = []
    for role, frame in frames.items():
        p, rgb = deproject(*frame)
        if role.startswith("wrist"):
            if wrist_to_base is None:
                raise ValueError("Supply the optical-to-base transform at wrist capture time")
            T = wrist_to_base
        else:
            i = ROLES.index(role)
            cam = cameras[i]
            T = rig_to_base @ camera_mount(i, cam)
        b = p @ T[:3, :3].T + T[:3, 3]
        keep = (b[:, 0] > 0.16) & (b[:, 0] < 0.917) & (b[:, 1] > -0.88) & (b[:, 1] < 0.628)
        clouds.append(np.c_[b[keep], rgb[keep]])
        if views is not None and role in ROLES:
            views[role] = (T[:3, 3], clouds[-1])
    cloud = np.vstack(clouds)
    b = cloud[:, :3]
    table = b[abs(b[:, 2] - DESK) < 0.05]
    if len(table) < 3:
        raise ValueError("Table not visible in the calibrated workspace")
    normal, h = plane(table, np.array([0, 0, 1.0]))
    b[:] = b @ Rotation.align_vectors([[0, 0, 1]], [normal])[0].as_matrix().T
    b[:, 2] += DESK + h
    return cloud[(b[:, 2] > DESK + 0.008) & (b[:, 2] < DESK + max_height)]


def clusters(cloud):
    """Connected 4 mm XY cells, retaining original XYZ and RGB samples."""
    grid = np.floor(cloud[:, :2] / 0.004).astype(int)
    if not len(grid):
        return
    grid -= grid.min(0)
    counts = np.zeros(grid.max(0) + 1, int)
    np.add.at(counts, tuple(grid.T), 1)
    thresh = max(2, len(cloud) // 2400)
    ids, n = label(counts >= thresh, np.ones((3, 3)))
    index = ids[tuple(grid.T)]
    for j in range(1, n + 1):
        if (index == j).sum() >= 60:
            yield cloud[index == j]


@cache
def surface(path):
    # Binary STL records: normal, vertices, attribute count. Sample by triangle area.
    triangles = np.fromfile(path, dtype="3f4,(3,3)f4,u2", offset=84)["f1"].astype(float) * 0.001
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(a), 50000, p=area / area.sum())
    return cKDTree(np.einsum("ij,ijk->ik", rng.dirichlet(np.ones(3), len(idx)), triangles[idx]))


def register(points, path, z, *, center=None):
    """Robust planar ICP. The support plane fixes Z, roll and pitch."""
    tree = surface(path)
    p = points[:: max(1, len(points) // 1200), :3].copy()
    p[:, 2] -= z
    rack = path == RACK
    axis = np.linalg.eigh(np.cov(p[:, :2].T))[1][:, -1]
    angle = np.arctan2(*axis[::-1])
    best = np.inf
    shifts = (-0.04, 0.0, 0.04) if rack else (0.0,)
    for shift in shifts:
        for yaw in angle + np.array([-0.12, 0, 0.12]) if rack else np.arange(4) * np.pi / 8:
            R = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
            mid = np.percentile(p[:, :2] @ R, [1, 99], axis=0).mean(0)
            xy = mid @ R.T if center is None else np.array(center)
            if rack:
                xy = xy + axis * shift + np.sign(axis[1]) * np.array([-axis[1], axis[0]]) * 0.008
            for _ in range(35):
                q = np.c_[(p[:, :2] - xy) @ R, p[:, 2]]
                dist, idx = tree.query(q, distance_upper_bound=0.016)
                ok = dist < 0.016
                if ok.sum() < len(p) * 0.35:
                    break
                a = tree.data[idx[ok], :2]
                b = p[ok, :2]
                w = 1 / (1 + (dist[ok] / 0.005) ** 2)
                w /= w.sum()
                ma, mb = (w @ a, w @ b) if center is None else (np.zeros(2), xy)
                H = ((a - ma) * w[:, None]).T @ (b - mb)
                yaw = np.arctan2(H[0, 1] - H[1, 0], np.trace(H))
                R = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
                if center is None:
                    xy = mb - ma @ R.T
            score = (
                float(np.percentile(dist, 70)) if rack else float(np.minimum(dist, 0.012).mean())
            )
            if score < best:
                best = score
                if rack and np.sin(yaw) < 0:
                    yaw += np.pi
                pose = Pose(*xy, z, yaw)
    return pose, best


def color_label(points):
    h, s, _ = colorsys.rgb_to_hsv(*(np.median(points[:, 3:], axis=0) / 255))
    v = s * np.exp(2j * np.pi * h)
    palette = {"red": 1, "yellow": np.exp(1j * np.pi / 3), "white": 0}
    return min(palette, key=lambda k: abs(v - palette[k]))


def _handle_yaw(group, pose):
    # The cylindrical base gives poor rotational constraints. Fit the 28 mm
    # square cross-section away from the shoulder and the top cap.
    local = group[:, :3] - pose.xyz
    xy = local[(local[:, 2] > 0.063) & (local[:, 2] < 0.103), :2]
    if len(xy) < 60:
        return pose.yaw
    xy = xy[:: max(1, len(xy) // 1200)]
    angles = np.deg2rad(np.arange(-45, 45, 0.5))
    axes = Rotation.from_euler("z", angles[:, None]).as_matrix()[:, :2, :2]
    residual = np.max(np.abs(xy @ axes), axis=2) - 0.014
    loss = np.log1p((residual / 0.003) ** 2).mean(axis=1)
    return float(angles[np.argmin(loss)])


def _red_mask(rgb):
    return (rgb[:, 0] > 65) & (rgb[:, 0] > 1.6 * rgb[:, 1]) & (rgb[:, 0] > 1.4 * rgb[:, 2])


def silhouette_yaw(views, pose):
    """Measure angular widths before fusion so camera translation errors don't blur edges."""
    angles = np.deg2rad(np.arange(-45, 45, 0.5))
    errors = []
    for origin, cloud in views.values():
        band = cloud[np.abs(cloud[:, 2] - DESK - 0.085) < 0.017]
        red = band[_red_mask(band[:, 3:]), :2]
        red = red[np.linalg.norm(red - pose.xyz[:2], axis=1) < 0.04]
        if len(red) < 60:
            continue
        rays = red - origin[:2]
        phi = np.arctan2(*np.median(rays, axis=0)[::-1])
        delta = np.arctan2(rays[:, 1], rays[:, 0]) - phi
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
        width = np.ptp(np.percentile(delta, [1, 99])) * np.linalg.norm(pose.xyz[:2] - origin[:2])
        expected = 0.028 * (abs(np.cos(angles - phi)) + abs(np.sin(angles - phi)))
        errors.append((width - expected) ** 2)
    if len(errors) < 3:
        raise ValueError("Red handle needs three unobstructed views")
    rms = np.sqrt(np.mean(errors, axis=0))
    if rms.min() > 0.005:
        raise ValueError("Inconsistent red handle silhouettes")
    return float(angles[rms.argmin()])


def reconstruct(cloud):
    racks = []
    tubes = []
    for group in clusters(cloud):
        h = group[:, 2] - DESK
        span = np.ptp(np.percentile(group[:, :2], [1, 99], axis=0), axis=0)
        if 0.125 < np.linalg.norm(span) < 0.30:
            low = group[h < 0.063]
            if len(low) > 50:
                pose, error = register(low, RACK, DESK)
                racks.append((error, pose))
    if not racks or min(racks)[0] > 0.006:
        raise ValueError("No three-bore rack in tabletop depth")
    rack = min(racks)[1]
    # Remove rack volume so nearby standalone tubes segment cleanly even when almost touching.
    rel = (cloud[:, :3] - rack.xyz) @ rack.rotation
    outside_rack = (np.abs(rel[:, 0]) > 0.095) | (np.abs(rel[:, 1]) > 0.038)
    for group in clusters(cloud[outside_rack]):
        # Dark table-edge returns can bridge into a red tube at floor level.
        # Isolate the dominant red component, then apply the same CAD gates.
        rgb = group[:, 3:]
        red = _red_mask(rgb)
        if red.mean() > 0.5:
            group = max(clusters(group[red]), key=len, default=group)
        h = group[:, 2] - DESK
        span = np.ptp(np.percentile(group[:, :2], [1, 99], axis=0), axis=0)
        if (
            0.024 < span.max() < 0.055
            and 0.106 < np.percentile(h, 95) < 0.123
            and np.percentile(h, 10) < 0.06
        ):
            color = color_label(group[h > 0.06])
            pose, error = register(group, TUBE_MESH[color], DESK)
            if error < 0.005:
                if color == "red":
                    pose = replace(pose, yaw=_handle_yaw(group, pose))
                tubes.append(Tube(pose, color))
    heights = []
    for i, c in enumerate(hole_centers(rack), 1):
        near = cloud[np.linalg.norm(cloud[:, :2] - c[:2], axis=1) < 0.022]
        height = np.percentile(near[:, 2] - DESK, 95) if len(near) else np.nan
        heights.append(height)
        if height > 0.080:
            handle = near[near[:, 2] > DESK + 0.065]
            color = color_label(handle)
            pose, _ = register(handle, TUBE_MESH[color], DESK + 0.006, center=c[:2])
            tubes.append(Tube(pose, color, i))
    return Scene(rack, tuple(heights), tuple(tubes))


def overlay(scene, cloud, path="/tmp/depth_cad_fit.png"):
    """Orthographic 3D projections with measured point-to-CAD distances."""
    from PIL import Image, ImageDraw

    parts = [(scene.rack, RACK), *((t.pose, t.mesh) for t in scene.tubes)]
    cad = np.vstack([surface(m).data @ p.rotation.T + p.xyz for p, m in parts])
    pts = cloud[:, :3]
    local = (pts - scene.rack.xyz) @ scene.rack.rotation
    keep = (abs(local[:, 0]) < 0.095) & (abs(local[:, 1]) < 0.04) & (local[:, 2] < 0.065)
    for tube in scene.tubes:
        keep |= np.linalg.norm(pts[:, :2] - tube.pose.xyz[:2], axis=1) < 0.023
    pts = pts[keep]
    err = cKDTree(cad).query(pts)[0] * 1000
    stats = np.percentile(err, [50, 95])
    img = np.full((560, 1360, 3), [17, 26, 35], np.uint8)
    for offset, angle in [(340, 0.44), (1020, np.pi / 2)]:
        for xyz, color in [(cad[::4], [78, 141, 195]), (pts, [255, 185, 74])]:
            x, y, z = (xyz - scene.rack.xyz).T
            u = np.rint(offset + 3100 * y).astype(int)
            v = np.rint(290 + 3100 * (x * np.sin(angle) - (z - 0.06) * np.cos(angle))).astype(int)
            ok = (v > 55) & (v < 500) & (abs(u - offset) < 335)
            img[v[ok], u[ok]] = color
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    draw.text((30, 18), "Oblique     /     depth (amber) + sampled STL (blue)", font_size=21)
    draw.text((740, 18), "Top     /     bore pitch 60 mm", font_size=21)
    draw.text(
        (30, 513),
        f"Depth to CAD    median {stats[0]:.2f} mm     p95 {stats[1]:.2f} mm     n = {len(pts)}",
        font_size=21,
    )
    im.save(path)
    return stats
