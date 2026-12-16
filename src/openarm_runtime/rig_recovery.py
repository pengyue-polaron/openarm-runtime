"""DFOPTIX CC200-15-11.25 and permanent OpenArm column anchors. T_A_B maps optical B into A, in metres.

The camera path uses only the persistent OpenArm RGB bridge.
The station snapshot below follows wrist1215_dfoptix_v1/external_fit.py.
Re-export if the camera role assignment, optics or reference mounts change.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from numpy.linalg import inv, norm
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROLES = ("agent", "agent_4", "agent_5", "agent_3", "agent_2")
REF = "agent_5"
PRESET = "dfoptix_12x9"
BOARD = cv2.aruco.CharucoBoard(
    (12, 9), 0.015, 0.01125, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
)
XYZ = BOARD.getChessboardCorners().astype(float)
# 640x480 RGB, wrist1215_full_v2/forensics/park, rig_spec local cameras,
# depth_scene.MOUNTS and RIG_TO_BASE, in ROLES order (2026-12-15).
SERIALS = dict(
    zip(
        ROLES,
        (
            "251643060089",
            "261143061975",
            "261143061969",
            "263723060705",
            "201523060521",
        ),
        strict=True,
    )
)
INTR = {
    "agent": {
        "width": 640,
        "height": 480,
        "fx": 387.2958679199219,
        "fy": 386.4499816894531,
        "cx": 315.4599609375,
        "cy": 244.85867309570312,
        "coeffs": [
            -0.05531376972794533,
            0.06474653631448746,
            -0.0005658748559653759,
            -0.0003152626450173557,
            -0.02144346758723259,
        ],
    },
    "agent_4": {
        "width": 640,
        "height": 480,
        "fx": 606.6871337890625,
        "fy": 606.4009399414062,
        "cx": 328.1523132324219,
        "cy": 242.2073974609375,
        "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "agent_5": {
        "width": 640,
        "height": 480,
        "fx": 604.1045532226562,
        "fy": 603.5133056640625,
        "cx": 323.1806640625,
        "cy": 245.32687377929688,
        "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "agent_3": {
        "width": 640,
        "height": 480,
        "fx": 612.67724609375,
        "fy": 611.677001953125,
        "cx": 325.8213806152344,
        "cy": 253.3538818359375,
        "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "agent_2": {
        "width": 640,
        "height": 480,
        "fx": 388.12030029296875,
        "fy": 387.1142272949219,
        "cx": 326.65374755859375,
        "cy": 237.99765014648438,
        "coeffs": [
            -0.054458390921354294,
            0.061240795999765396,
            -0.001264194492250681,
            0.0004656081728171557,
            -0.019856061786413193,
        ],
    },
}
NOMINAL = {
    "agent": ([-0.0821, -0.2684, 0.34], [-0.85239, 0.38264, -0.35639]),
    "agent_4": ([-0.021, -0.1403, 0.42], [-0.87838, 0.18705, -0.43984]),
    "agent_5": ([0.0, 0.0, 0.37], [-0.92468, 0.0, -0.38075]),
    "agent_3": ([-0.021, 0.1403, 0.43], [-0.8732, -0.18595, -0.45049]),
    "agent_2": ([-0.0821, 0.2684, 0.33], [-0.85667, -0.38456, -0.34385]),
}
MOUNTS = [
    (1.58, -0.0003, 0.0629, -0.01373, [0.03277, 0.00355, 0.99946]),
    (-0.79, -0.0082, -0.0217, -0.01773, [0.02671, 0.03374, 0.99907]),
    (-0.45, -0.0081, -0.029, -0.012, [0.03004, 0.01251, 0.99947]),
    (-1.69, 0.0058, -0.0422, -0.01423, [0.02355, -0.01071, 0.99967]),
    (-1.85, 0.0106, 0.0002, -0.00553, [0.00156, -0.02302, 0.99973]),
]
DOCK = np.array(
    [
        [1.0, 0.0, 0.0, 0.84],
        [0.0, 1.0, 0.0, -0.02],
        [0.0, 0.0, 1.0, 0.248],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def checked(T):
    T = np.asarray(T, float)
    if (
        T.shape != (4, 4)
        or not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1])
        or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-7)
        or np.linalg.det(T[:3, :3]) < 0
    ):
        raise ValueError("Invalid SE(3) matrix")
    return T


def nominal(role):
    pos, axis = NOMINAL[role]
    z = axis / norm(axis)
    x = np.cross(z, [0, 0, 1])
    x /= norm(x)
    return transform(np.stack([x, np.cross(z, x), z], axis=1), pos)


def mount(role, params):
    yaw, dx, dy, dz, n = params
    level = Rotation.align_vectors([[0, 0, 1]], [n])[0]
    T = nominal(role)
    T[:3, :3] = (level * Rotation.from_euler("z", yaw, degrees=True)).as_matrix() @ T[:3, :3]
    T[:3, 3] += [dx, dy, dz]
    return T


def mount_params(role, T):
    """Inverse of depth_scene's level @ yaw @ nominal, in the physical dock frame."""
    N = nominal(role)
    R = T[:3, :3] @ N[:3, :3].T
    # Separate the twist about Z from the shortest-arc levelling rotation.
    _, _, z, w = Rotation.from_matrix(R).as_quat()
    angle = 2 * np.arctan2(z, w)
    n = Rotation.from_euler("z", angle).apply(R[2])
    return [
        np.degrees(angle),
        *(T[:3, 3] - N[:3, 3]),
        n.tolist(),
    ]


BASE = {k: DOCK @ mount(k, m) for k, m in zip(ROLES, MOUNTS, strict=True)}
OPTICS = {
    k: (
        np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1.0]]),
        np.array(i["coeffs"]),
    )
    for k, i in INTR.items()
}


def pack(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def unpack(x):
    return transform(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:])


def project(role, T, points=XYZ):
    return cv2.projectPoints(points, T[:3, :3], T[:3, 3], *OPTICS[role])[0].reshape(-1, 2)


def rms(res):
    return float(np.sqrt(np.mean(np.sum(np.square(res), axis=-1))))


def pnp(role, obs, xyz=XYZ):
    ids, p = obs
    obj = xyz[ids]
    if len(ids) < 6 or np.linalg.matrix_rank(obj[:, :2] - obj[:, :2].mean(0), tol=1e-6) < 2:
        raise ValueError("Insufficient board coverage")
    ok, r, t = cv2.solvePnP(obj, p, *OPTICS[role])
    if not ok:
        raise ValueError("PnP failed")
    T = transform(cv2.Rodrigues(r)[0], t)
    if np.min(obj @ T[2, :3] + T[2, 3]) <= 0 or T[:3, 2] @ T[:3, 3] <= 0:
        raise ValueError("Board behind camera or reversed")
    return T, rms(project(role, T, obj) - p)


def decode(role, g, scale=4):
    cp = cv2.aruco.CharucoParameters()
    K, D = OPTICS[role]
    u = (scale - 1) / 2
    cp.cameraMatrix = np.array([[scale, 0, u], [0, scale, u], [0, 0, 1]]) @ K
    cp.distCoeffs = D
    det = cv2.aruco.CharucoDetector(BOARD, cp)
    c, ids, *_ = det.detectBoard(
        cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    )
    if ids is None or len(ids) < 6:
        return None
    obs = ids.ravel(), (c.reshape(-1, 2).astype(float) - u) / scale
    try:
        T, e = pnp(role, obs)
    except (ValueError, cv2.error):
        return None
    return (T, obs) if e < 1.5 else None


# ~half the original rectification resolution. Sample a coarse smooth lens map,
# then use exact native projection for final subpixel coordinates.
def _template(pitch, pad):
    image = np.pad(BOARD.generateImage((12 * pitch, 9 * pitch)), pad, constant_values=255)
    mask = np.zeros_like(image)
    margin = pad + round(0.225 * pitch)
    mask[margin:-margin, margin:-margin] = 255
    h, w = image.shape
    grid = np.indices((h // 8, w // 8))[::-1].reshape(2, -1).T * 8 + 3.5
    return pitch / 0.015, pad, image, mask, grid


_FULL = _template(40, 64)
_LIVE = _template(16, 24)


def rectify(role, g, T, *, live=False):
    SCALE, PAD, TEMPLATE, MASK, GRID = _LIVE if live else _FULL
    H, W = TEMPLATE.shape
    win = 3 if live else 5
    criteria = (3, 12, 0.0003) if live else (3, 30, 1e-5)

    def native(p):
        return project(role, T, np.c_[(p - PAD) / SCALE, np.zeros(len(p))])

    if np.min(XYZ @ T[2, :3] + T[2, 3]) <= 0:
        return None
    grid = native(GRID).reshape(H // 8, W // 8, 2).astype("f")
    rect = cv2.remap(g, cv2.resize(grid, (W, H)), None, cv2.INTER_CUBIC)
    if rect.std() < 8:
        return None
    warp = np.eye(3, dtype="f")
    try:
        for blur in (7, 3) if live else (15, 7, 3):
            corr, warp = cv2.findTransformECC(
                TEMPLATE, rect, warp, cv2.MOTION_HOMOGRAPHY, criteria, MASK, blur
            )
        if not corr >= 0.60:
            return None
        pred = cv2.perspectiveTransform((XYZ[:, :2] * SCALE + PAD).astype("f")[:, None, :], warp)
        p = cv2.cornerSubPix(
            cv2.GaussianBlur(rect, (5, 5), 1),
            pred.copy(),
            (win, win),
            (-1, -1),
            (3, 40, 0.005),
        )
        uv = native(p[:, 0])
        good = (
            (norm((p - pred)[:, 0], axis=1) < (2.0 if live else 3.75))
            & (uv > 3).all(1)
            & (uv < [636, 476]).all(1)
        )
        # cornerSubPix can leave an unsupported initial guess unchanged.
        texture = cv2.cornerMinEigenVal(rect, 9)
        xi, yi = np.rint(p[:, 0]).astype(int).T
        good &= texture[yi.clip(0, H - 1), xi.clip(0, W - 1)] > 1e-5
        obs = np.flatnonzero(good), uv[good]
        _, e = pnp(role, obs)
        return obs if e < 1.5 else None
    except (cv2.error, ValueError):
        return None


def perimeter_seed(role, g, *, live=False):
    """Last resort for two grazing views with no decodable individual tags.

    Rank white 200 x 150 mm carrier outlines by full-pattern correlation.
    A rectangular outline alone never counts as a detection.
    """
    outer = np.array(
        [
            [-0.010, -0.0075, 0],
            [0.190, -0.0075, 0],
            [0.190, 0.1425, 0],
            [-0.010, 0.1425, 0],
        ]
    )
    template = cv2.GaussianBlur(BOARD.generateImage((180, 135)), (7, 7), 2)
    dst = (outer[:, :2] * 1000 + [10, 7.5]).astype("f")
    candidates = []
    # A bright tabletop or the room behind a board at the table edge can merge
    # with the carrier at one threshold. Still require full template agreement.
    contours = (
        c
        for level in (135, 180, 200, 220)
        for c in cv2.findContours(
            (g > level).astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )[0]
    )
    for c in contours:
        if not 1500 < cv2.contourArea(c) < 200000:
            continue
        q = cv2.approxPolyDP(c, 0.025 * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        if cv2.contourArea(q, oriented=True) < 0:
            q = q[::-1]
        for shift in range(4):
            uv = np.roll(q[:, 0], shift, axis=0).astype("f")
            warp = cv2.getPerspectiveTransform(uv, dst)
            crop = cv2.warpPerspective(g, warp, (200, 150))[7:142, 10:190]
            score = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)[0, 0]
            if score > 0.35:
                candidates.append((score, uv))
    for _, uv in sorted(candidates, key=lambda pair: -pair[0])[:2]:
        ok, r, t = cv2.solvePnP(outer, uv, *OPTICS[role])
        if ok:
            obs = rectify(role, g, transform(cv2.Rodrigues(r)[0], t), live=live)
            if obs is not None:
                return pnp(role, obs)[0], obs
    return None


def detect(images, cams):
    gray = {}
    for k, im in images.items():
        if im is None or im.shape != (480, 640, 3):
            raise ValueError(f"Expected 640x480 image for {k}")
        gray[k] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    # A decoded seed supplies scale and ID orientation. Never use the old
    # desktop pose as an OOD initialization or synthesize blind observations.
    direct = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for scale in (4, 3, 2):
            keys = list(gray)
            seeds = list(pool.map(lambda k, s=scale: decode(k, gray[k], s), keys))
            direct = {k: s for k, s in zip(keys, seeds, strict=False) if s is not None}
            if direct:
                break
        if not direct:
            seeds = pool.map(lambda k: perimeter_seed(k, gray[k]), keys)
            direct = {k: s for k, s in zip(keys, seeds, strict=False) if s is not None}
        if not direct:
            raise ValueError("No decoded DFOPTIX seed. Check visibility and board orientation")
        best = max(direct, key=lambda k: len(direct[k][1][0]))
        B = cams[best] @ direct[best][0]

        def refine(k):
            T = inv(cams[k]) @ B
            obs = rectify(k, gray[k], T)
            if obs is None and k in direct:
                own, raw = direct[k]
                obs = rectify(k, gray[k], own) or raw
            if obs is None and k not in direct:
                fallback = perimeter_seed(k, gray[k])
                if fallback is not None:
                    obs = fallback[1]
            return obs

        return {k: o for k, o in zip(keys, pool.map(refine, keys), strict=False) if o is not None}


def camera_client():
    import openarm_runtime
    from openarm_runtime.camera_ipc import RawCameraBridgeClient
    from openarm_runtime.configuration import load_system_config

    config = load_system_config(
        Path(openarm_runtime.__file__).resolve().parents[2] / "configs/system/openarm.toml"
    )
    if config.camera_preview.bridge_socket_path.name != "camera-bridge.sock":
        raise ValueError("Unexpected camera bridge path")
    streams = {s.role: s for s in config.cameras.streams if s.enabled}
    for role, serial in SERIALS.items():
        stream = streams.get(role)
        if (
            stream is None
            or stream.device_id != serial
            or stream.crop is not None
            or (stream.width, stream.height) != (640, 480)
        ):
            raise ValueError(
                f"Camera role or image geometry changed for {role}. Check station intrinsics"
            )
    return RawCameraBridgeClient(config)


def capture(frames):
    if not 1 <= frames <= 100:
        raise ValueError("Expected 1..100 frames")
    images = {k: [] for k in ROLES}
    times = {k: [] for k in ROLES}
    with camera_client() as client:
        for _ in range(frames):
            samples = client.capture(timeout_s=1.0)
            for k in ROLES:
                f = samples[k]
                stamp = f.metadata.monotonic_ns
                if not 0 <= time.monotonic_ns() - stamp < 500_000_000 or (
                    times[k] and stamp <= times[k][-1]
                ):
                    raise ValueError(f"Stale frame {k}")
                times[k].append(stamp)
                images[k].append(cv2.cvtColor(f.image, cv2.COLOR_RGB2BGR))
    return {
        k: v[0] if frames == 1 else np.median(v, axis=0).astype("uint8") for k, v in images.items()
    }, times


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist())
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(raw + "\n")
    os.replace(f.name, path)


def png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Cannot write {path}")


def overlay(path, images, obs, poses, xyz=XYZ, strip=None):
    tiles = []
    for k in reversed(ROLES):
        im = images[k].copy() if k in images else np.zeros((480, 640, 3), np.uint8)
        label = f"{k}   unobserved"
        if strip and k in images:
            projected = project(k, poses[k], xyz)
            for quad in projected.reshape(-1, 4, 2):
                cv2.polylines(
                    im,
                    [np.rint(quad * 16).astype(np.int32)],
                    True,
                    (75, 255, 112),
                    1,
                    cv2.LINE_AA,
                    4,
                )
        if k in obs:
            ids, uv = obs[k]
            pred = project(k, poses[k], xyz[ids])
            label = f"{k}   {len(ids)} pts   {rms(pred - uv):.3f} px"
            for a, b in zip(uv, pred, strict=False):
                if strip:
                    cv2.circle(
                        im, np.rint(a * 16).astype(int), 16, (255, 215, 70), -1, cv2.LINE_AA, 4
                    )
                    cv2.circle(
                        im, np.rint(b * 16).astype(int), 38, (75, 255, 112), 1, cv2.LINE_AA, 4
                    )
                    continue
                cv2.drawMarker(im, a.round().astype(int), (255, 255, 0), cv2.MARKER_CROSS, 7, 1)
                cv2.circle(im, b.round().astype(int), 2, (0, 0, 255), 1)
        cv2.rectangle(im, (0, 0), (640, 34), (26, 26, 26), -1)
        cv2.putText(im, label, (10, 24), 0, 0.68, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    legend = np.full_like(tiles[0], 26)
    for j, (name, color) in enumerate(
        [
            (strip, (255, 255, 255)),
            ("observed corners", (255, 215, 70)),
            ("projected markers", (75, 255, 112)),
        ]
        if strip
        else [
            ("DFOPTIX   CC200-15-11.25", (255, 255, 255)),
            ("+   observed", (255, 255, 0)),
            ("o   projected", (40, 40, 255)),
        ]
    ):
        cv2.putText(legend, name, (45, 160 + j * 64), 0, 0.95, color, 2, cv2.LINE_AA)
    tiles.append(legend)
    png(path, np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def capture_pose(root, name, frames):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Expected a single pose name")
    folder = root / name
    if folder.exists():
        raise FileExistsError(folder)
    images, times = capture(frames)
    save_pose(folder, images, times)


def save_pose(folder, images, times):
    folder.mkdir(parents=True)
    for k, im in images.items():
        png(folder / f"{k}.png", im)
    save_corners(folder, images, detect(images, BASE), times)


def save_corners(folder, images, obs, times):
    poses = {}
    rows = {}
    for k in ROLES:
        if k not in obs:
            print(k, "0 corners")
            continue
        ids, p = obs[k]
        poses[k], e = pnp(k, obs[k])
        rows[k] = {"ids": ids, "xy": p, "pnp_rms_px": e}
        print(f"{k} {len(ids)} corners  PnP {e:.4f} px", flush=True)
    overlay(folder / "preview.png", images, obs, poses)
    if len(obs) < 2:
        raise ValueError("Need two or more views")
    write_json(
        folder / "corners.json",
        {"board": PRESET, "intrinsics": INTR, "monotonic_ns": times, "cameras": rows},
    )


def read_pose(path):
    data = json.loads(path.read_text())
    if data["board"] != PRESET or data["intrinsics"] != INTR:
        raise ValueError("Board or intrinsics mismatch")
    obs = {}
    for k, row in data["cameras"].items():
        ids, p = np.asarray(row["ids"]), np.asarray(row["xy"], float)
        if (
            k not in ROLES
            or ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(ids)
            or np.any((ids < 0) | (ids >= len(XYZ)))
            or p.shape != (len(ids), 2)
            or not np.isfinite(p).all()
        ):
            raise ValueError(f"Invalid corners for {k}")
        obs[k] = ids, p
    if len(obs) < 2:
        raise ValueError("Need two or more views")
    return obs


def errors(cams, B, obs, xyz=XYZ):
    return {k: project(k, inv(cams[k]) @ B, xyz[ids]) - uv for k, (ids, uv) in obs.items()}


def optimize(fun, x):
    fit = least_squares(fun, x, x_scale="jac", max_nfev=100)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Optimization failed: {fit.message}")
    return fit.x


def fit_board(cams, obs, xyz=XYZ):
    if len(obs) < 2:
        raise ValueError("At least two independently observed views required")

    def residual(x):
        return np.vstack(list(errors(cams, unpack(x), obs, xyz).values())).ravel()

    # A slightly bowed strip is nearly planar. Seed from its projection onto
    # the fitted plane, avoiding unstable non-planar DLT. Optimize with all 3D points.
    seed = xyz.copy()
    seed[:, 2] = 0
    guesses = [pack(cams[k] @ pnp(k, o, seed)[0]) for k, o in obs.items()]
    B = unpack(optimize(residual, min(guesses, key=lambda x: norm(residual(x)))))
    for k in obs:
        T = inv(cams[k]) @ B
        if np.min(xyz @ T[2, :3] + T[2, 3]) <= 0 or T[:3, 2] @ T[:3, 3] <= 0:
            raise ValueError("Invalid board orientation")
    return B, errors(cams, B, obs, xyz)


def bundle(poses, roles=ROLES):
    """Joint BA with fixed optics and identity agent_5 gauge. Allow partial poses."""
    rel = {(name, k): pnp(k, o)[0] for name, obs in poses.items() for k, o in obs.items()}
    cams = {REF: np.eye(4)}
    boards = {}
    while len(cams) < len(roles) or len(boards) < len(poses):
        before = len(cams) + len(boards)
        for (name, k), T in rel.items():
            if k in cams and name not in boards:
                boards[name] = cams[k] @ T
            if name in boards and k not in cams:
                cams[k] = boards[name] @ inv(T)
        if before == len(cams) + len(boards):
            raise ValueError("Disconnected camera graph. Capture more overlapping views")
    free = [k for k in roles if k != REF]
    x0 = np.concatenate([pack(cams[k]) for k in free] + [pack(boards[n]) for n in poses])

    def split(x):
        matrices = [unpack(v) for v in x.reshape(-1, 6)]
        return {REF: np.eye(4), **dict(zip(free, matrices, strict=False))}, dict(
            zip(poses, matrices[len(free) :], strict=False)
        )

    def residual(x):
        C, B = split(x)
        return np.vstack([e for n, o in poses.items() for e in errors(C, B[n], o).values()]).ravel()

    x = optimize(residual, x0)
    return split(x)[0], rms(residual(x).reshape(-1, 2))


def cross_validate(poses):
    """Hold out all corners of each pose. Fit only its board pose to the frozen rig.
    Compare independent held-out PnP camera baselines to the training baselines.
    """
    folds = {}
    if len(poses) < 2:
        return folds
    for n, obs in poses.items():
        train = {key: v for key, v in poses.items() if key != n}
        seen = {k for o in train.values() for k in o}
        if REF not in seen or not set(obs) <= seen:
            raise ValueError(f"Fold {n} needs repeated camera coverage")
        cams, _ = bundle(train, [k for k in ROLES if k in seen])
        _, res = fit_board(cams, obs)
        local = {k: pnp(k, o)[0] for k, o in obs.items()}
        ref = REF if REF in obs else next(iter(obs))
        delta = [
            inv(inv(cams[ref]) @ cams[k]) @ local[ref] @ inv(local[k]) for k in obs if k != ref
        ]
        folds[n] = {
            "rms_px": rms(np.vstack(list(res.values()))),
            "per_view_px": {k: rms(v) for k, v in res.items()},
            "rigid_rms_mm": 1000 * rms([T[:3, 3] for T in delta]),
            "rigid_rms_deg": np.degrees(rms([pack(T)[:3] for T in delta])),
        }
    return folds


def save_anchor(path, anchor_pose, obs):
    B, res = fit_board(BASE, obs)
    anchor_e = rms(np.vstack(list(res.values())))
    print(f"MOUNTS anchor fit {anchor_e:.4f} px")
    if anchor_e >= 2.0:
        raise ValueError("Reference rig mismatch. Anchor requires original placement")
    write_json(
        path,
        {
            "board": PRESET,
            "pose": anchor_pose,
            "source": "depth_scene.MOUNTS + rig_spec at original dock",
            "T_base_anchor": B,
            "rms_px": anchor_e,
        },
    )
    return anchor_e


def solve_rig(root, out, anchor_pose=None, anchor_out=None):
    poses = {p.parent.name: read_pose(p) for p in sorted(root.glob("*/corners.json"))}
    if not poses:
        raise ValueError("No pose directories containing corners.json")
    cams, e = bundle(poses)
    cv = cross_validate(poses)
    print(f"BA {len(poses)} poses  {e:.4f} px", flush=True)
    for n, m in cv.items():
        print(
            f"held out {n}  {m['rms_px']:.4f} px  {m['rigid_rms_mm']:.4f} mm  {m['rigid_rms_deg']:.4f} deg"
        )
    if anchor_pose:
        if anchor_pose not in poses:
            raise ValueError("Unknown anchor pose")
        save_anchor(anchor_out or out.with_name("anchor.json"), anchor_pose, poses[anchor_pose])
    write_json(
        out,
        {
            "board": PRESET,
            "reference": REF,
            "intrinsics": INTR,
            "T_rig_cam": cams,
            "poses": list(poses),
            "bootstrap": len(poses) == 1,
            "rms_px": e,
            "leave_one_out": cv,
        },
    )
    return cams, e, cv, poses


def recover(cams, anchor, obs, max_rms=2.0, xyz=XYZ):
    B, res = fit_board(cams, obs, xyz)
    e = rms(np.vstack(list(res.values())))
    per = {k: rms(v) for k, v in res.items()}
    if not np.isfinite(max_rms) or not max([e, *per.values()]) < max_rms:
        raise ValueError(f"Reprojection gate failed: {e:.4f} px, {per}")
    base_rig = checked(anchor) @ inv(B)
    return base_rig, {k: base_rig @ cams[k] for k in ROLES}, e, per


COLUMN_SCHEMA = "openarm-column-lock-v1"


@lru_cache(maxsize=1)
def column_strips():
    here = Path(__file__).resolve()
    spec = "openarm_column_anchor_spec.json"
    path = here.parent / "board" / spec
    if not path.exists():
        path = here.parents[2] / "configs/calibration" / spec
    data = json.loads(path.read_text())
    if data["schema"] != "openarm-column-anchor-v1" or any(
        s["dictionary"] != "DICT_4X4_50" for s in data["strips"].values()
    ):
        raise ValueError("Unexpected column anchor specification")
    return data["strips"]


def strip_xyz(name):
    strip = column_strips()[name]
    return np.vstack([strip["corners_m"][str(i)] for i in strip["ids"]])


def detect_column_anchor(image_rgb, upscale=1):
    """Return (strip name, {marker id: four native pixels in decoded corner order})."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    if upscale not in (1, 2):
        raise ValueError("Expected native or 2x detection")
    if upscale == 2:
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5 * upscale
    params.relativeCornerRefinmentWinSize = 0.6
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None, {}
    # Exclude ambiguous duplicate IDs and never combine different strip families.
    decoded = {
        int(i): (p[0].astype(float) + 0.5) / upscale - 0.5
        for i, p in zip(ids.ravel(), corners, strict=True)
        if np.count_nonzero(ids == i) == 1
    }
    counts = {n: len(decoded.keys() & set(s["ids"])) for n, s in column_strips().items()}
    name = max(counts, key=counts.get)
    if counts[name] < 2 or list(counts.values()).count(counts[name]) != 1:
        return None, {}
    return name, {i: decoded[i] for i in column_strips()[name]["ids"] if i in decoded}


def column_observations(images, upscale, name=None):
    """Convert BGR image sets to the same indexed observation format as DFOPTIX."""

    def detect_one(k):
        if images[k] is None or images[k].shape != (480, 640, 3):
            raise ValueError(f"Expected 640x480 image for {k}")
        return detect_column_anchor(cv2.cvtColor(images[k], cv2.COLOR_BGR2GRAY), upscale)

    with ThreadPoolExecutor(max_workers=5) as pool:
        found = dict(zip(images, pool.map(detect_one, images), strict=True))
    if name is None:
        counts = {n: sum(len(m) for s, m in found.values() if s == n) for n in column_strips()}
        name = max(counts, key=counts.get)
        if list(counts.values()).count(counts[name]) != 1:
            raise ValueError("Missing or ambiguous column strip")
    ids = column_strips()[name]["ids"]
    obs = {}
    for k, (strip, markers) in found.items():
        if strip == name:
            indices = np.concatenate([4 * ids.index(i) + np.arange(4) for i in markers])
            obs[k] = indices, np.vstack(list(markers.values()))
    return name, obs


def triangulate_column(cams, obs):
    """Intersect undistorted rays, then refine independent corners in pixel space."""
    rays = {}
    for k, (ids, uv) in obs.items():
        xy = cv2.undistortPoints(uv[:, None, :], *OPTICS[k])[:, 0]
        direction = np.c_[xy, np.ones(len(xy))] @ cams[k][:3, :3].T
        for i, d in zip(ids, direction, strict=True):
            rays.setdefault(i, []).append((k, np.eye(3) - np.outer(d, d) / (d @ d)))
    points = []
    for i in range(16):
        views = rays.get(i, [])
        if len(views) < 2:
            raise ValueError("Each column corner needs at least two calibration views")
        A = np.vstack([P for _, P in views])
        b = np.concatenate([P @ cams[k][:3, 3] for k, P in views])
        points.append(np.linalg.lstsq(A, b, rcond=None)[0])

    def residual(x):
        return np.vstack(list(errors(cams, np.eye(4), obs, x.reshape(-1, 3)).values())).ravel()

    return optimize(residual, np.ravel(points)).reshape(-1, 3)


def fit_column_models(cams, obs, name):
    nominal = strip_xyz(name)
    cloud = triangulate_column(cams, obs)
    src = nominal - nominal.mean(0)
    dst = cloud - cloud.mean(0)
    u, _, vt = np.linalg.svd(dst.T @ src)
    rot = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    scale = norm(dst) / norm(src)
    initial = transform(rot, cloud.mean(0) - scale * rot @ nominal.mean(0))

    def residual(x):
        return np.vstack(
            list(errors(cams, unpack(x[:6]), obs, nominal * np.exp(x[6])).values())
        ).ravel()

    x = optimize(residual, np.r_[pack(initial), np.log(scale)])
    T, scale = unpack(x[:6]), float(np.exp(x[6]))
    free = (cloud - T[:3, 3]) @ T[:3, :3]
    return T, scale, {"planar": nominal * scale, "triangulated": free}


def column_model(anchor):
    if anchor["schema"] != COLUMN_SCHEMA:
        raise ValueError("Incompatible column anchor")
    planar = strip_xyz(anchor["strip_name"]) * float(anchor["scale"])
    xyz = {"planar": planar, "triangulated": np.asarray(anchor["triangulated_column_m"], float)}[
        anchor["model"]
    ]
    if xyz.shape != (16, 3) or not np.isfinite(xyz).all() or not anchor["scale"] > 0:
        raise ValueError("Invalid column geometry")
    return xyz


def calibrate_column(cams, base_rig, name, obs):
    """Cross-validation re-triangulates without each held-out camera, avoiding leakage."""
    if set(obs) != set(ROLES) or any(len(ids) != 16 for ids, _ in obs.values()):
        raise ValueError("Lock requires all four markers in five views")
    T, scale, models = fit_column_models(cams, obs, name)
    metrics = {}
    for model, xyz in models.items():
        residuals = errors(cams, T, obs, xyz)
        metrics[model] = {
            "rms_px": rms(np.vstack(list(residuals.values()))),
            "per_view_px": {k: rms(v) for k, v in residuals.items()},
            "held_out_px": {},
        }
    for key in obs:
        train = {k: v for k, v in obs.items() if k != key}
        _, _, fold = fit_column_models(cams, train, name)
        for model, xyz in fold.items():
            B, _ = fit_board(cams, train, xyz)
            metrics[model]["held_out_px"][key] = rms(errors(cams, B, {key: obs[key]}, xyz)[key])
    for m in metrics.values():
        m["validation_px"] = float(np.sqrt(np.mean(np.square(list(m["held_out_px"].values())))))
    # Prefer the plane for comparable errors. Allow a curved print only with blind-view evidence.
    choice = "planar"
    if metrics["triangulated"]["validation_px"] < metrics["planar"]["validation_px"] * (
        0.95 if metrics["planar"]["rms_px"] < 0.8 else 1.0
    ):
        choice = "triangulated"
    best = metrics[choice]
    if not max(best["rms_px"], *best["per_view_px"].values(), *best["held_out_px"].values()) < 2:
        raise ValueError(f"Column reprojection gate failed: {best}")
    spec = column_strips()[name]
    return {
        "schema": COLUMN_SCHEMA,
        "strip_name": name,
        "ids": spec["ids"],
        "scale": scale,
        "marker_mm": scale * spec["marker_mm"],
        "T_base_column": checked(base_rig) @ T,
        "T_base_rig_lock": base_rig,
        "model": choice,
        "triangulated_column_m": models["triangulated"],
        "models": metrics,
        "rms_px": best["rms_px"],
    }


def load_rig(path):
    rig = json.loads(path.read_text())
    if rig["board"] != PRESET or rig["reference"] != REF or rig["intrinsics"] != INTR:
        raise ValueError("Incompatible rig")
    cams = {k: checked(rig["T_rig_cam"][k]) for k in ROLES}
    if not np.allclose(cams[REF], np.eye(4)):
        raise ValueError("Incorrect rig reference")
    return rig, cams


def dock_reference(cams, folder, images):
    """Use the original DFOPTIX observations at the dock, even if the desk board moved."""
    obs = read_pose(folder / "corners.json")
    A, res = fit_board(BASE, obs)
    mounts_rms = rms(np.vstack(list(res.values())))
    if mounts_rms >= 2:
        raise ValueError("Reference does not match MOUNTS")
    W, _, e, _ = recover(cams, A, obs)
    shifts = {}
    for k in ROLES:
        old = cv2.imread(str(folder / f"{k}.png"), 0)
        current = cv2.cvtColor(images[k], cv2.COLOR_BGR2GRAY)
        if old is None or old.shape != current.shape:
            raise ValueError(f"Missing dock reference image for {k}")
        pts = cv2.goodFeaturesToTrack(old, 400, 0.01, 10)
        nxt, st, err = cv2.calcOpticalFlowPyrLK(old, current, pts, None)
        valid = (st.ravel() == 1) & (err.ravel() < 10)
        if valid.sum() < 20:
            raise ValueError(f"Insufficient static reference features for {k}")
        shifts[k] = float(np.median(norm((nxt - pts)[valid][:, 0], axis=1)))
    if np.median(list(shifts.values())) >= 2:
        raise ValueError("Rig no longer matches original dock. Use recovery instead.")
    return W, {
        "source": "depth_scene.MOUNTS + rig_spec / " + folder.name,
        "mounts_rms_px": mounts_rms,
        "reference_rms_px": e,
        "feature_shift_px": shifts,
    }


def lock_column_anchor(images, times, rig_path, out):
    rig, cams = load_rig(rig_path)
    if rig["bootstrap"]:
        raise ValueError("Column lock requires a multi-pose calibrated rig")
    W, reference = dock_reference(cams, rig_path.parent / "pose_00", images)
    candidates = {}
    for factor in (1, 2):
        try:
            name, obs = column_observations(images, factor)
            result = calibrate_column(cams, W, name, obs)
            result["upscale"] = factor
            candidates[factor] = result
        except ValueError as exc:
            print(f"{factor}x unavailable: {exc}", flush=True)
    if not candidates:
        raise ValueError("Check column visibility and geometry in all five views")
    anchor = min(candidates.values(), key=lambda a: a["models"]["planar"]["rms_px"])
    anchor.update(
        reference=reference,
        rig_rms_px=rig["rms_px"],
        monotonic_ns=times,
        detector_rms_px={str(k): v["models"]["planar"]["rms_px"] for k, v in candidates.items()},
    )
    write_json(out, anchor)
    return anchor


def run_recovery(args):
    if args.live:
        images, times = capture(1)
    else:
        images = {
            k: cv2.imread(str(args.from_dir / f"{k}.png"))
            for k in ROLES
            if (args.from_dir / f"{k}.png").is_file()
        }
        times = None
    anchor_type = getattr(args, "anchor_type", "auto")
    path = args.anchor
    if path is None:
        path = anchor_file(args.rig.parent, anchor_type)
    return recover_images(
        images, times, args.rig, path, args.out, args.overlay, args.max_rms, anchor_type
    )


def anchor_file(root, anchor_type="auto"):
    if anchor_type not in ("auto", "column", "desktop"):
        raise ValueError("Unknown anchor type")
    column = root / "column_anchor.json"
    if anchor_type == "column" or (anchor_type == "auto" and column.is_file()):
        return column
    return root / "anchor.json"


def recover_images(
    images, times, rig_path, anchor_path, out, preview, max_rms=2.0, anchor_type="auto"
):
    rig, cams = load_rig(rig_path)
    anchor = json.loads(anchor_path.read_text())
    kind = "column" if anchor.get("schema") == COLUMN_SCHEMA else "desktop"
    if anchor_type not in ("auto", kind):
        raise ValueError("Anchor type mismatch")
    strip = None
    if kind == "column":
        xyz = column_model(anchor)
        strip, obs = column_observations(images, anchor["upscale"], anchor["strip_name"])
        A = checked(anchor["T_base_column"])
    else:
        if anchor.get("board") != PRESET:
            raise ValueError("Incompatible desktop anchor")
        xyz = XYZ
        obs = detect(images, cams)
        A = checked(anchor["T_base_anchor"])
    base_rig, world, e, per = recover(cams, A, obs, max_rms, xyz)
    entries = {}
    for k, T in world.items():
        q = np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1)
        print(
            k,
            f"{len(obs[k][0])} corners  {per[k]:.4f} px" if k in obs else "rig propagation only",
        )
        entries[k] = {
            "role": k,
            "parent_frame": "base",
            "position": T[:3, 3],
            "quat_wxyz": q,
            "calibrated": not rig["bootstrap"]
            and all(f["rms_px"] < 0.5 for f in rig["leave_one_out"].values()),
            "intrinsics": INTR[k],
            "note": (strip or "DFOPTIX")
            + " rigid recovery"
            + (" (single pose bootstrap)" if rig["bootstrap"] else ""),
        }
    # Keep the reference camera's original mounting convention. Only the dock moves.
    dock = base_rig @ inv(BASE[REF]) @ DOCK
    summary = {
        "ROLES": ROLES,
        "RIG_TO_BASE": dock,
        "MOUNTS": [mount_params(k, inv(dock) @ world[k]) for k in ROLES],
        "T_base_rig": base_rig,
        "anchor_type": kind,
        "strip_name": strip,
        "corners": {k: len(o[0]) for k, o in obs.items()},
        "rms_px": e,
        "per_view_px": per,
        "monotonic_ns": times,
        "external": {
            "recovered": {k: {"T_cam_to_base": T, "K": OPTICS[k][0]} for k, T in world.items()}
        },
    }
    overlay(
        preview or out.with_suffix(".png"),
        images,
        obs,
        {k: inv(T) @ A for k, T in world.items()},
        xyz,
        strip,
    )
    write_json(out.with_suffix(".mounts.json"), summary)
    write_json(
        out,
        {
            "schema": "vlai-openarm-hand-eye-v1",
            "frame_convention": "opencv_optical_to_openarm_base",
            "cameras": entries,
        },
    )
    print(f"PASS  joint {e:.4f} px")
    return e, per


def main():
    start = time.perf_counter()
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture-pose")
    cap.add_argument("--name", required=True)
    cap.add_argument("--frames", type=int, default=10)
    solve = sub.add_parser("solve-rig")
    solve.add_argument("--poses", type=Path, required=True)
    solve.add_argument("--anchor-pose")
    solve.add_argument("--anchor-out", type=Path)
    lock = sub.add_parser(
        "lock-column-anchor", help="Lock a median of 10 live frames at the original dock"
    )
    lock.add_argument("--rig", type=Path, required=True)
    rec = sub.add_parser("recover")
    rec.add_argument("--rig", type=Path, required=True)
    rec.add_argument("--anchor", type=Path)
    rec.add_argument("--anchor-type", choices=("auto", "column", "desktop"), default="auto")
    rec.add_argument("--overlay", type=Path)
    rec.add_argument("--max-rms", type=float, default=2.0)
    src = rec.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-dir", type=Path)
    src.add_argument("--live", action="store_true")
    for p in (cap, solve, lock, rec):
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "capture-pose":
        capture_pose(args.out, args.name, args.frames)
    elif args.cmd == "lock-column-anchor":
        result = lock_column_anchor(*capture(10), args.rig, args.out)
        print(
            result["strip_name"],
            result["model"],
            result["scale"],
            result["marker_mm"],
            "mm",
            result["rms_px"],
            "px",
        )
    elif args.cmd == "solve-rig":
        if args.anchor_out and not args.anchor_pose:
            parser.error("--anchor-out needs --anchor-pose")
        solve_rig(args.poses, args.out, args.anchor_pose, args.anchor_out)
    else:
        run_recovery(args)
    print(f"Elapsed after imports {time.perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
