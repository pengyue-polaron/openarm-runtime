"""Camera-only calibration routes for the OpenArm workspace."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from aiohttp import web
from embodied_ops.workspace.auth import require_same_origin

ROLES = ("agent_2", "agent_3", "agent_5", "agent_4", "agent")
NO_STORE = {"Cache-Control": "no-store"}
ROOT = Path.home() / "rig_calib_20261215"
LOG = logging.getLogger(__name__)


class Calibration:
    """One bridge owner. Publish immutable frame sets and serialize recording commands."""

    def __init__(self, root=ROOT, *, client_factory=None, idle_s=15):
        self.root = root
        self.client_factory = client_factory
        self.idle_s = idle_s
        self.lock = threading.Condition()
        self.commands = threading.Lock()
        self.closed = threading.Event()
        self.worker = self.solver = None
        self.expires = 0
        self.sequence = 0
        self.previews = deque(maxlen=4)
        self.sample = None
        self.error = self.message = self.job = ""
        self.ticks = deque(maxlen=16)
        self.recording = self.auto = False
        self.session = None
        self.poses = []
        self.diversity = {
            "tilt_deg": [0, 0],
            "tilt_span_deg": 0,
            "translation_span_mm": 0,
            "ready": False,
            "angles_ready": False,
            "counts": dict.fromkeys(ROLES, 0),
        }
        self.hint = ""
        self.solve_result = self.recovery_result = None
        self.anchor_result = None
        self.manual_pending = False

    def touch(self):
        with self.lock:
            self.expires = time.monotonic() + self.idle_s
            if self.worker is None and not self.closed.is_set():
                self.error = ""
                self.worker = threading.Thread(target=self._run, name="rig-preview", daemon=True)
                self.worker.start()

    def close(self):
        self.closed.set()
        with self.lock:
            self.lock.notify_all()
            threads = self.worker, self.solver
        for thread in threads:
            if thread:
                thread.join()

    def _active(self):
        return not self.closed.is_set() and (self.recording or time.monotonic() < self.expires)

    def _run(self):
        try:
            from . import calibration_vision as vision

            vision.cv2.setNumThreads(1)
            factory = self.client_factory or vision.rig.camera_client
            with ThreadPoolExecutor(max_workers=5, thread_name_prefix="rig-view") as pool:
                while self._active():
                    try:
                        with factory() as client:
                            self._stream(client, pool, vision)
                    except Exception as exc:
                        with self.lock:
                            self.error = str(exc) or type(exc).__name__
                            self.ticks.clear()
                            self.lock.notify_all()
                        self.closed.wait(0.75)
        except Exception as exc:
            LOG.exception("Calibration worker")
            with self.lock:
                self.error = str(exc)
        finally:
            with self.lock:
                self.worker = self.sample = None
                self.previews.clear()
                self.ticks.clear()
                self.lock.notify_all()
                # A poll may have arrived during bridge teardown.
                if not self.error and self._active():
                    self.touch()

    def _stream(self, client, pool, vision):
        cv = vision.cv2
        last = {}
        selector = vision.Selector()
        session = None
        while self._active():
            start = time.monotonic()
            batch = client.capture(timeout_s=1.0)
            stamps = {k: batch[k].metadata.monotonic_ns for k in ROLES}
            now = time.monotonic_ns()
            for k, stamp in stamps.items():
                if not 0 <= now - stamp < 500_000_000 or stamp <= last.get(k, 0):
                    raise ValueError(f"{k} 数据过期")
            last = stamps
            images = {k: cv.cvtColor(batch[k].image, cv.COLOR_RGB2BGR) for k in ROLES}
            rows, frames, centers, pose = vision.live(images, pool)
            done = time.monotonic()
            sample = {
                "images": images,
                "times": {k: [t] for k, t in stamps.items()},
                "stamp": min(stamps.values()) / 1e9,
                "rows": rows,
                "frames": frames,
                "pose": pose,
                "latency_ms": (done - start) * 1000,
            }
            with self.lock:
                self.error = ""
                self.ticks.append(done)
                self.sequence += 1
                self.previews.append((str(self.sequence), frames))
                self.sample = sample
                self.lock.notify_all()
            if self.recording and self.auto and self.commands.acquire(blocking=False):
                try:
                    if self.session != session:
                        session = self.session
                        selector = vision.Selector()
                    take, hint = selector.consider(done, pose, centers, self.poses)
                    if take and self.recording and self.auto and self._fresh():
                        self._save(sample)
                        hint = "已拍摄 · 换个倾角"
                    self.hint = hint
                except Exception as exc:
                    self.hint = f"未保存 · {exc}"
                finally:
                    self.commands.release()
            self.closed.wait(max(0, 0.25 + start - time.monotonic()))

    def _fresh(self):
        return (
            self.sample is not None
            and not self.error
            and time.monotonic() - self.sample["stamp"] < 1
        )

    def _current(self):
        with self.lock:
            self.lock.wait_for(
                lambda: self._fresh() or self.error or self.closed.is_set(), timeout=4
            )
            if not self._fresh():
                raise ValueError(self.error or "等待新画面")
            return self.sample

    def jpeg(self, role, sequence):
        if not sequence:
            return self._current()["frames"][role]
        with self.lock:
            if self._fresh():
                for version, frames in reversed(self.previews):
                    if version == sequence:
                        return frames[role]
        raise ValueError("数据过期")

    def _column_status(self, rows):
        # CLI locks are also visible without restarting the panel.
        try:
            anchor = json.loads((self.root / "column_anchor.json").read_text())
            locked = {
                key: anchor[key] for key in ("strip_name", "marker_mm", "scale", "model", "rms_px")
            }
        except (OSError, ValueError, KeyError, TypeError):
            locked = None
        names = [r["column_strip"] for r in rows.values() if r.get("column_strip")]
        name = locked["strip_name"] if locked else max(names, key=names.count, default=None)
        ids = [r["column_ids"] for r in rows.values() if name and r.get("column_strip") == name]
        return {
            "anchor": locked,
            "strip_name": name,
            "visible_count": len(ids),
            "ids": sorted({i for group in ids for i in group}),
            "corners": sum(len(group) * 4 for group in ids),
        }

    def _median(self, sample):
        """Collect distinct frame sets from the existing bridge owner during a lock."""
        import numpy as np

        samples = [sample]
        while len(samples) < 10:
            with self.lock:
                if (
                    not self.lock.wait_for(
                        lambda: (
                            self.closed.is_set() or self.error or self.sample is not samples[-1]
                        ),
                        timeout=2,
                    )
                    or self.closed.is_set()
                    or not self._fresh()
                ):
                    raise ValueError(self.error or "等待新画面")
                samples.append(self.sample)
        times = {k: [s["times"][k][0] for s in samples] for k in ROLES}
        if any(min(np.diff(stamps)) <= 0 for stamps in times.values()):
            raise ValueError("数据过期")
        images = {
            k: np.median([s["images"][k] for s in samples], axis=0).astype("uint8") for k in ROLES
        }
        return images, times

    def status(self):
        with self.lock:
            fresh = self._fresh()
            state = "online" if fresh else "waiting"
            if self.error:
                state = "stale" if "数据过期" in self.error else "disconnected"
            elif self.sample and not fresh:
                state = "stale"
            rows = {}
            for k in ROLES:
                row = (
                    self.sample["rows"][k]
                    if fresh
                    else {"corners": 0, "rms_px": None, "quality": "none"}
                )
                rows[k] = dict(**row, frames=self.diversity["counts"][k])
            fps = 0
            if len(self.ticks) > 1 and fresh:
                fps = (len(self.ticks) - 1) / (self.ticks[-1] - self.ticks[0])
            return {
                "state": state,
                "bridge_ok": fresh,
                "error": self.error,
                "sequence": self.sequence,
                "fps": round(fps, 2),
                "latency_ms": round(self.sample["latency_ms"], 1) if fresh else None,
                "age_s": round(time.monotonic() - self.sample["stamp"], 3) if self.sample else None,
                "visible_count": sum(r["quality"] == "ok" for r in rows.values()),
                "cameras": rows,
                "column": self._column_status(rows),
                "recording": self.recording,
                "manual_pending": self.manual_pending,
                "auto_capture": self.auto,
                "keyframes": len(self.poses),
                "session_name": self.session.name if self.session else None,
                "diversity": self.diversity,
                "hint": self.hint,
                "job": self.job,
                "message": self.message,
                "last_solve": self.solve_result,
                "last_recovery": self.recovery_result,
                "anchor": self.anchor_result,
                "anchored": (self.root / "anchor.json").is_file(),
                "rig_available": (self.root / "rig_internal.json").is_file(),
            }

    def _new_session(self, name=None):
        if name is None:
            name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,64}", name):
            raise ValueError("录制名称仅支持文字、数字、下划线和短横线")
        folder = self.root / "sessions" / name
        folder.mkdir(parents=True, exist_ok=False)
        from .calibration_vision import coverage

        with self.lock:
            self.session = folder
            self.poses = []
            self.manual_pending = False
            self.diversity = coverage([])
            self.hint = ""

    def _save(self, sample):
        from .calibration_vision import coverage, rig

        pose = sample["pose"]
        if pose is None:
            raise ValueError("请保持清晰 · 至少 3 路可见")
        if not all(pose.distinct(p) for p in self.poses):
            raise ValueError("已有相同姿态 · 换个倾角或平移")
        if self.session is None:
            self._new_session()
        name = f"pose_{len(self.poses):03d}"
        folder = self.session / f".{name}"
        folder.mkdir(exist_ok=True)
        for k, im in sample["images"].items():
            rig.png(folder / f"{k}.png", im)
        rig.write_json(folder / "timestamps.json", sample["times"])
        folder.rename(self.session / name)
        poses = [*self.poses, pose]
        stats = coverage(poses)
        with self.lock:
            self.poses, self.diversity = poses, stats

    def _progress(self, text):
        with self.lock:
            self.job = text

    def _solve(self):
        from .calibration_vision import solve

        try:
            result = solve(self.session, self.root, self._progress)
            with self.lock:
                self.solve_result = result
                self.message = f"联合 RMS {result['rms_px']:.3f} px · {result['file']}"
        except Exception as exc:
            LOG.exception("Rig solve")
            self.message = f"标定未完成 · {exc}"
        finally:
            self._progress("")

    def command(self, action, data):
        with self.commands:
            if self.job:
                raise ValueError("正在处理 · " + self.job)
            self.message = ""
            if action == "record/start":
                auto = data.get("auto_capture", True)
                if not isinstance(auto, bool) or self.recording:
                    raise ValueError("检查录制状态和 auto_capture")
                self._new_session(data.get("session_name"))
                self.auto, self.recording = auto, True
                self.touch()
            elif action == "record/stop":
                self.recording = self.auto = self.manual_pending = False
                self.hint = ""
                if not self.poses:
                    self.message = "录制已停止 · 尚无有效帧"
                else:
                    self._progress("正在标定")
                    self.solver = threading.Thread(
                        target=self._solve, name="rig-solve", daemon=True
                    )
                    self.solver.start()
            else:
                self.touch()
                sample = self._current()
                if action == "record/snap":
                    self._save(sample)
                    self.manual_pending = not self.recording
                    self.message = "已手动拍摄"
                else:
                    try:
                        self._measure(action, sample, data.get("anchor_type", "auto"))
                    except Exception as exc:
                        raise ValueError(str(exc)) from exc
            return self.status()

    def _measure(self, action, sample, kind):
        from . import rig_recovery as rig

        start = time.monotonic()
        root = self.root
        internal = root / "rig_internal.json"
        images = sample["images"]
        if (
            action == "anchor"
            and kind == "auto"
            and any(r.get("column_strip") for r in sample["rows"].values())
        ):
            kind = "column"
        anchor = rig.anchor_file(root, kind)
        column = anchor.name == "column_anchor.json"
        label = "主立柱" if column else "桌面"
        self._progress(f"锁定{label}锚点" if action == "anchor" else f"正在恢复外参 · {label}")
        try:
            if action == "anchor" and column:
                if not internal.is_file():
                    raise ValueError("请先完成多姿态标定")
                result = rig.lock_column_anchor(*self._median(sample), internal, anchor)
                self.recovery_result = None
                self.message = (
                    f"主立柱已锁定 · {result['marker_mm']:.2f} mm · {result['rms_px']:.3f} px"
                )
            elif action == "anchor":
                obs = rig.detect(images, rig.BASE)
                e = rig.save_anchor(anchor, "dashboard", obs)
                self.anchor_result = {"rms_px": e}
                self.message = f"锚点已锁定 · {e:.2f} px"
            elif action == "recover":
                if not internal.is_file() or not anchor.is_file():
                    raise ValueError(f"请先完成标定并锁定{label}锚点")
                e, per = rig.recover_images(
                    images,
                    sample["times"],
                    internal,
                    anchor,
                    root / "recovered_cameras.json",
                    root / ".recovery.png",
                    anchor_type=kind,
                )
                (root / ".recovery.png").replace(root / "recovery.png")
                self.recovery_result = {
                    "anchor_type": "column" if column else "desktop",
                    "rms_px": e,
                    "per_view_px": per,
                    "elapsed_s": round(time.monotonic() - start, 3),
                    "overlay": "/api/calibration/artifact/recovery.png",
                }
                self.message = f"{label}恢复 · RMS {e:.3f} px"
        finally:
            self._progress("")


def mount(app, auth, service=None):
    service = service or Calibration()

    async def page(request):
        return web.FileResponse(Path(__file__).with_name("calibration.html"), headers=NO_STORE)

    async def status(request):
        service.touch()
        return web.json_response(service.status(), headers=NO_STORE)

    async def frame(request):
        k = request.match_info["role"]
        if k not in ROLES:
            raise web.HTTPNotFound()
        service.touch()
        try:
            jpeg = await asyncio.to_thread(service.jpeg, k, request.query.get("v"))
        except ValueError as exc:
            raise web.HTTPServiceUnavailable(text=str(exc), headers=NO_STORE) from exc
        return web.Response(body=jpeg, content_type="image/jpeg", headers=NO_STORE)

    async def artifact(request):
        name = request.match_info["name"]
        path = service.root / name
        if name not in ("solve.png", "recovery.png") or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers=NO_STORE)

    async def command(request):
        require_same_origin(request, strict=auth.strict_origin)
        try:
            data = await request.json() if request.can_read_body else {}
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            action = request.path.removeprefix("/api/calibration/")
            result = await asyncio.to_thread(service.command, action, data)
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=409, headers=NO_STORE)
        return web.json_response(result, headers=NO_STORE)

    async def cleanup(app):
        await asyncio.to_thread(service.close)

    app.router.add_get("/calibration", page)
    app.router.add_get("/api/calibration/status", status)
    app.router.add_get("/api/calibration/frame/{role}.jpg", frame)
    app.router.add_get("/api/calibration/artifact/{name}", artifact)
    for action in ("record/start", "record/snap", "record/stop", "anchor", "recover"):
        app.router.add_post("/api/calibration/" + action, command)
    app.on_cleanup.append(cleanup)
