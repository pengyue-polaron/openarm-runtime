"""Visual scene references and image-space alignment using the existing RGB bridge."""

from __future__ import annotations

import asyncio
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import aiohttp
import numpy as np
from aiohttp import web
from embodied_ops.workspace.auth import require_same_origin

ROLES = ("agent", "agent_2", "agent_3", "agent_4", "agent_5")
REF_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}")
NO_STORE = {"Cache-Control": "no-store"}


def _detect(rgb):
    # Keep the optional camera and rig dependencies out of workspace startup.
    from .rig_recovery import detect_column_anchor

    name, markers = detect_column_anchor(rgb, upscale=1)
    return (name, markers) if markers else detect_column_anchor(rgb, upscale=2)


def _geometry(quads):
    points = quads.reshape(-1, 2)
    return {
        "center": points.mean(axis=0).tolist(),
        "box": [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()],
        "quads": quads.tolist(),
    }


def _landmarks(rgb):
    strip, markers = _detect(rgb)
    ids = sorted(markers)
    result = {"strip": strip, "ids": ids, "corners": {str(i): markers[i].tolist() for i in ids}}
    if ids:
        quads = np.array([markers[i] for i in ids])
        geom = _geometry(quads)
        cx, cy = geom["center"]
        box = geom["box"]
        # Strip axis relative to vertical, independent of upside-down mounting.
        x, y = quads[-1].mean(axis=0) - quads[0].mean(axis=0)
        angle = (math.degrees(math.atan2(-x, y)) + 90) % 180 - 90
        result.update(cx=cx, cy=cy, bbox=box, h_px=box[3] - box[1], roll_deg=angle)
    return result


def _hint(dx, dy, err, scale, aligned):
    if aligned:
        return f"✓ 已对齐 {err:.1f} px"
    if err <= 5:
        return f"画面{'缩小' if scale > 0 else '放大'} · 比例偏差 {scale:+.1f}%"
    # The offset describes the live image. The requested correction has the opposite sign.
    moves = []
    for delta, positive, negative in ((dx, "右", "左"), (dy, "下", "上")):
        if abs(delta) >= 0.5:
            side, correction = (positive, negative) if delta > 0 else (negative, positive)
            moves.append(f"偏{side} {abs(delta):.0f} px → 画面{correction}移 {abs(delta):.0f} px")
    return " · ".join(moves)


def measure_alignment(ref_landmarks, live_rgb):
    """Compare corresponding corners only. Positive x is right, y down, roll clockwise."""
    _, markers = _detect(live_rgb)
    corners = {int(i): q for i, q in (ref_landmarks or {}).get("corners", {}).items()}
    ids = sorted(corners.keys() & markers.keys())
    if not ids:
        # Keep the target visible even before the live strip comes into view.
        target = _geometry(np.array(list(corners.values()), dtype=float)) if corners else {}
        return {
            "ok": False,
            "aligned": False,
            "status": "no_tags",
            "matched_ids": [],
            "hint": "等待标签",
            **{f"ref_{k}": val for k, val in target.items()},
        }

    ref = np.array([corners[i] for i in ids], dtype=float)
    live = np.array([markers[i] for i in ids], dtype=float)
    a, b = _geometry(ref), _geometry(live)
    dx, dy = (np.array(b["center"]) - a["center"]).tolist()
    err = math.hypot(dx, dy)
    # Fit rotation over all centered correspondences, including a single common quad.
    u = ref.reshape(-1, 2) - a["center"]
    v = live.reshape(-1, 2) - b["center"]
    ratio = float(np.linalg.norm(v) / np.linalg.norm(u))
    scale = (ratio - 1) * 100
    cross = u[:, 0] @ v[:, 1] - u[:, 1] @ v[:, 0]
    roll = math.degrees(math.atan2(cross, (u * v).sum()))
    aligned = err <= 5.0 and 0.975 <= ratio <= 1.025
    return {
        "ok": True,
        "status": "aligned" if aligned else "offset",
        "aligned": aligned,
        "matched_ids": ids,
        "dx_px": dx,
        "dy_px": dy,
        "err_px": err,
        "scale_pct": scale,
        "roll_deg": roll,
        "hint": _hint(dx, dy, err, scale, aligned),
        **{f"ref_{k}": val for k, val in a.items()},
        **{f"live_{k}": val for k, val in b.items()},
    }


def _folder(root, ref_id):
    if not isinstance(ref_id, str) or not REF_ID.fullmatch(ref_id):
        raise ValueError("Invalid reference ID")
    folder = Path(root) / ref_id
    if folder.is_symlink():
        raise ValueError("Invalid reference directory")
    return folder


def _decode(data):
    import cv2

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None or image.shape != (480, 640, 3):
        raise ValueError("Expected a 640x480 camera image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _edges(rgb):
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    alpha = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 110)
    bgra = np.empty((*alpha.shape, 4), np.uint8)
    bgra[:, :, :3] = (255, 235, 0)
    bgra[:, :, 3] = alpha
    return cv2.imencode(".png", bgra)[1].tobytes()


def _publish(path, data):
    # A simultaneous reader must never see a partially written cache file.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def _save_meta(folder, meta):
    _publish(folder / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2).encode())


def build_reference_from_images(root, ref_id, images_rgb_by_role, label=None):
    """Publish a new preset atomically. Never replace an existing reference."""
    import cv2

    folder = _folder(root, ref_id)
    if folder.exists():
        raise FileExistsError(ref_id)
    if not images_rgb_by_role or set(images_rgb_by_role).difference(ROLES):
        raise ValueError("Expected AgentView roles")
    roles = [role for role in ROLES if role in images_rgb_by_role]
    meta = {
        "id": ref_id,
        "label": label or ref_id,
        "created_at": datetime.now(UTC).isoformat(),
        "roles": roles,
        "landmarks": {},
    }
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".capture-") as staging:
        work = Path(staging)
        for role in roles:
            rgb = images_rgb_by_role[role]
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"Expected 640x480 uint8 RGB for {role}")
            image = work / f"{role}.jpg"
            image.write_bytes(
                cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
            )
            (work / f"{role}_edges.png").write_bytes(_edges(rgb))
            meta["landmarks"][role] = {**_landmarks(rgb), "mtime_ns": image.stat().st_mtime_ns}
        _save_meta(work, meta)
        work.rename(folder)
    return meta


def seed_from_dir(root, ref_id, source, label=None):
    """Import AgentView JPG/PNG files named by role from an exported dataset frame."""
    images = {}
    for role in ROLES:
        for suffix in (".jpg", ".png"):
            path = Path(source) / (role + suffix)
            if path.is_file():
                images[role] = _decode(path.read_bytes())
                break
    return build_reference_from_images(root, ref_id, images, label)


def _reference(folder):
    """Discover JPEG-only presets and repair missing or outdated detections."""
    meta_file = folder / "meta.json"
    try:
        old = json.loads(meta_file.read_bytes()) if not meta_file.is_symlink() else {}
    except (FileNotFoundError, ValueError):
        old = {}
    if not isinstance(old, dict):
        old = {}
    cached = old.get("landmarks")
    landmarks = {}
    for role in ROLES:
        image = folder / f"{role}.jpg"
        if image.is_symlink() or not image.is_file():
            continue
        stamp = image.stat().st_mtime_ns
        entry = cached.get(role) if isinstance(cached, dict) else None
        if (
            not isinstance(entry, dict)
            or entry.get("mtime_ns") != stamp
            or not {"strip", "ids", "corners"} <= entry.keys()
            or not isinstance(entry["ids"], list)
            or not isinstance(entry["corners"], dict)
            or {str(i) for i in entry["ids"]} != entry["corners"].keys()
            or any(np.shape(q) != (4, 2) for q in entry["corners"].values())
            or (entry["ids"] and not {"cx", "cy", "bbox", "h_px", "roll_deg"} <= entry.keys())
        ):
            entry = {**_landmarks(_decode(image.read_bytes())), "mtime_ns": stamp}
        landmarks[role] = entry
    if not landmarks:
        raise FileNotFoundError(folder.name)
    meta = {
        "id": folder.name,
        "label": old.get("label") or folder.name,
        "created_at": old.get("created_at")
        or datetime.fromtimestamp(folder.stat().st_mtime, UTC).isoformat(),
        "roles": list(landmarks),
        "landmarks": landmarks,
    }
    if meta != old:
        _save_meta(folder, meta)
    return meta


def _list_refs(root):
    refs = []
    if root.is_dir():
        for folder in sorted(root.iterdir()):
            if REF_ID.fullmatch(folder.name) and not folder.is_symlink() and folder.is_dir():
                try:
                    meta = _reference(folder)
                except (FileNotFoundError, ValueError):
                    continue
                refs.append({k: meta[k] for k in ("id", "label", "created_at", "roles")})
    return refs


def _ref_image(folder, role, edges):
    if role not in _reference(folder)["roles"]:
        raise FileNotFoundError(role)
    image = folder / f"{role}.jpg"
    if not edges:
        return image.read_bytes()
    overlay = folder / f"{role}_edges.png"
    if (
        overlay.is_symlink()
        or not overlay.is_file()
        or overlay.stat().st_mtime_ns < image.stat().st_mtime_ns
    ):
        _publish(overlay, _edges(_decode(image.read_bytes())))
    return overlay.read_bytes()


def mount_scene_align(web_app, active_auth, repo_root, snapshot_urls, get_session):
    """Mount on the authenticated workspace, sharing its loopback snapshot client."""
    root = Path(repo_root) / "outputs" / "align_refs"
    api = "/api/align/"

    async def snapshot(role):
        try:
            async with get_session().get(snapshot_urls[role], allow_redirects=False) as response:
                if response.status == 200:
                    return await asyncio.to_thread(_decode, await response.read())
        except (aiohttp.ClientError, TimeoutError, ValueError):
            pass
        return None

    async def refs(request):
        return web.json_response(
            {"refs": await asyncio.to_thread(_list_refs, root)}, headers=NO_STORE
        )

    def target(ref_id, role):
        if role not in ROLES:
            raise web.HTTPNotFound(headers=NO_STORE)
        try:
            return _folder(root, ref_id)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc), headers=NO_STORE) from exc

    async def image(request):
        role = request.match_info["role"]
        folder = target(request.match_info["ref_id"], role)
        edges = request.path.endswith("_edges.png")
        try:
            data = await asyncio.to_thread(_ref_image, folder, role, edges)
        except (FileNotFoundError, ValueError) as exc:
            raise web.HTTPNotFound(headers=NO_STORE) from exc
        return web.Response(
            body=data, content_type="image/png" if edges else "image/jpeg", headers=NO_STORE
        )

    async def measure(request):
        role = request.query.get("role")
        folder = target(request.query.get("ref"), role)
        if role not in snapshot_urls:
            raise web.HTTPNotFound(headers=NO_STORE)
        try:
            meta = await asyncio.to_thread(_reference, folder)
            landmarks = meta["landmarks"][role]
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise web.HTTPNotFound(headers=NO_STORE) from exc
        live = await snapshot(role)
        if live is None:
            return web.json_response(
                {"ok": False, "status": "offline", "hint": "相机离线"}, status=503, headers=NO_STORE
            )
        result = await asyncio.to_thread(measure_alignment, landmarks, live)
        return web.json_response(result, headers=NO_STORE)

    capture_lock = asyncio.Lock()

    async def capture(request):
        try:
            require_same_origin(request, strict=active_auth.strict_origin)
        except web.HTTPForbidden as exc:
            exc.headers.update(NO_STORE)
            raise
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Expected an object")
            ref_id, label = body.get("id"), body.get("label")
            folder = _folder(root, ref_id)
            if label is not None and not isinstance(label, str):
                raise ValueError("Invalid label")
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc), headers=NO_STORE) from exc
        async with capture_lock:
            if folder.exists():
                raise web.HTTPConflict(text="Reference ID already exists", headers=NO_STORE)
            roles = [k for k in ROLES if k in snapshot_urls]
            images = await asyncio.gather(*(snapshot(k) for k in roles))
            available = {k: v for k, v in zip(roles, images, strict=True) if v is not None}
            if not available:
                raise web.HTTPServiceUnavailable(text="No AgentView snapshots", headers=NO_STORE)
            meta = await asyncio.to_thread(
                build_reference_from_images, root, ref_id, available, label
            )
        return web.json_response(meta, headers=NO_STORE)

    web_app.router.add_get(api + "refs", refs)
    web_app.router.add_get(api + "ref/{ref_id}/{role}.jpg", image)
    web_app.router.add_get(api + "ref/{ref_id}/{role}_edges.png", image)
    web_app.router.add_get(api + "measure", measure)
    web_app.router.add_post(api + "capture", capture)
