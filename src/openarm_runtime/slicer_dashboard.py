"""Authenticated raw review routes. No control interfaces or device ownership."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from aiohttp import web
from embodied_ops.export_queue import raw_recordings, recordings_root
from embodied_ops.workspace.auth import require_same_origin

from .collection import segmenter as seg
from .collection.export_queue import _resolve_job_config
from .collection.raw_export import export_selected_segments
from .collection.raw_index import read_frame, recover_recording
from .collection.raw_recording import RAW_CAPTURE_CONTRACT
from .configuration import CAMERA_ROLES

API = "/api/slicer"
NO_STORE = {"Cache-Control": "no-store"}


def mount(app, auth, config):
    root = config.dataset_root.parent
    paths = {}
    jobs = {}
    running = set()

    def catalog():
        takes = []
        for path, m in raw_recordings(recordings_root(root)):
            if (
                m.get("capture_contract") != RAW_CAPTURE_CONTRACT
                or m["bag_id"] != path.name
                or tuple(m.get("camera_roles", ())) != CAMERA_ROLES
                or m["status"] not in ("recording", "incomplete", "finalized", "recovered")
            ):
                continue
            paths[path.name] = path
            count = m["sampled_frames"]
            checkpoint = path / "checkpoint.json"
            if m["status"] == "recording" and checkpoint.exists():
                count = json.loads(checkpoint.read_text())["durable_frames"]
            gaps = m.get("episode_health", {}).get("camera_sequence_gaps")
            takes.append(
                {
                    "id": path.name,
                    "experiment": m["experiment"],
                    "task": m["task"],
                    "start_ms": m["start_ns"] // 1000000,
                    "status": m["status"],
                    "fps": m["fps"],
                    "frames": count,
                    "duration_s": round(count / m["fps"], 2),
                    "gaps": sum(gaps.values()) if gaps is not None else None,
                }
            )
        return {"takes": sorted(takes, key=lambda t: t["start_ms"], reverse=True)}

    def resolve(bag):
        if bag not in paths:
            catalog()
        if bag not in paths:
            raise web.HTTPNotFound()
        path = paths[bag]
        if (
            path.resolve() != path
            or not path.is_dir()
            or any(
                (path / k).is_symlink()
                for k in (
                    "samples.idx",
                    "episode.json",
                    "frames.bin",
                    "samples.jsonl",
                    "events.jsonl",
                    "checkpoint.json",
                )
            )
        ):
            raise web.HTTPNotFound()
        return path

    async def run_job(job, fn):
        def progress(message):
            job["progress"] = message

        try:
            job["result"] = await asyncio.to_thread(fn, progress)
            job["state"] = "done"
        except Exception as exc:
            job.update(state="failed", error=str(exc))

    def launch(fn):
        if running:
            raise RuntimeError("Another review job is running")
        key = uuid4().hex
        if len(jobs) >= 32:
            jobs.pop(next(iter(jobs)))
        jobs[key] = {"id": key, "state": "running", "progress": "Starting"}
        task = asyncio.create_task(run_job(jobs[key], fn))
        running.add(task)
        task.add_done_callback(running.discard)
        return {"job": key}

    async def handle(request):
        match = request.match_info
        cmd = request.path.split("/")[-1]
        if request.method != "GET":
            require_same_origin(request, strict=auth.strict_origin)
        try:
            body = await request.json() if request.can_read_body else {}
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            if "job" in match:
                if match["job"] not in jobs:
                    raise web.HTTPNotFound()
                result = jobs[match["job"]]
            elif cmd == "takes":
                result = await asyncio.to_thread(catalog)
            elif cmd == "active":
                result = {"active": await asyncio.to_thread(seg.active_recording, root)}
            else:
                take = await asyncio.to_thread(resolve, match.get("bag") or body["bag_id"])
                if "role" in match:
                    role = match["role"]
                    n = int(match["n"])
                    if role not in CAMERA_ROLES or n < 0:
                        raise web.HTTPNotFound()

                    def frame():
                        m = seg.manifest(take)
                        if (
                            m["status"] not in ("finalized", "recovered")
                            or n >= m["sampled_frames"]
                        ):
                            raise web.HTTPNotFound()
                        return read_frame(take, role, n)

                    return web.Response(
                        body=await asyncio.to_thread(frame),
                        content_type="image/jpeg",
                        headers=NO_STORE,
                    )
                if cmd == "mark":
                    result = await asyncio.to_thread(seg.mark, take)
                elif cmd == "signals":
                    result = await asyncio.to_thread(seg.signals, take)
                elif cmd == "segments":
                    if request.method == "GET":
                        result = await asyncio.to_thread(seg.load_segments, take)
                    else:
                        result = await asyncio.to_thread(
                            seg.save_segments, take, body["segments"], body["revision"]
                        )
                elif cmd == "detect":
                    result = {"segments": await asyncio.to_thread(seg.propose_segments, take)}
                elif cmd == "import":
                    result = await asyncio.to_thread(seg.import_ai, take, body)
                elif cmd == "recover":
                    result = launch(lambda _: recover_recording(take))
                elif cmd == "filmstrips":
                    result = launch(lambda _: {"path": str(seg.export_segment_filmstrips(take))})
                elif cmd == "export":
                    data = await asyncio.to_thread(seg.load_segments, take)
                    if body["revision"] != data["revision"]:
                        raise RuntimeError("Revision conflict")

                    def export(progress):
                        m = seg.manifest(take)
                        cfg = (
                            config
                            if config.config_sha256 == m["collection_config_sha256"]
                            else _resolve_job_config(config, m)
                        )
                        if cfg.dataset_root != config.dataset_root:
                            raise ValueError("Dataset root mismatch")
                        return export_selected_segments(
                            take, data["segments"], config=cfg, progress=progress
                        )

                    result = launch(export)
                else:
                    raise web.HTTPNotFound()
            return web.json_response(result, headers=NO_STORE)
        except (KeyError, ValueError, RuntimeError, OSError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=409, headers=NO_STORE)

    async def cleanup(app):
        await asyncio.gather(*running)

    async def page(request):
        return web.FileResponse(Path(__file__).with_name("slicer.html"), headers=NO_STORE)

    app.on_cleanup.append(cleanup)
    app.router.add_get("/slicer", page)
    for path in (
        "takes",
        "active",
        "jobs/{job}",
        "takes/{bag}/frame/{role}/{n}",
        "takes/{bag}/signals",
        "takes/{bag}/segments",
    ):
        app.router.add_get(API + "/" + path, handle)
    app.router.add_post(API + "/active/mark", handle)
    app.router.add_put(API + "/takes/{bag}/segments", handle)
    for name in ("detect", "recover", "filmstrips", "import", "export"):
        app.router.add_post(API + "/takes/{bag}/" + name, handle)
