"""Task 2 verification, recording and control within one policy session."""

import json
import threading
import time

import numpy as np

from openarm_runtime.camera_ipc import RawCameraBridgeClient
from openarm_runtime.collection import diagnostics
from openarm_runtime.collection.autonomous import record_episode
from openarm_runtime.control import dry_pour as dp
from openarm_runtime.control.cup_vision import held, left_wrist_rim


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


START_XY = np.array([346.65, 150.36])
ARC = dp.BeadArc()
INSERTIONS = (3.0, 0.0, 3.0, 1.0, 0.0)


def register_left(root):
    params = np.array(json.loads((root / "left_fit.json").read_text()))
    require(params.shape == (13,) and np.isfinite(params).all(), "Invalid survey")
    dp.LEFT_BIAS[:] = np.radians(params[:7])
    dp.LEFT_BASE[:] = params[7:10]
    dp.LEFT_TOOL[:] = params[10:13]


def loop_spots(start):
    # Return to the reset spot with 6 mm extra margin from the target.
    return [start, *dp.LEFT_SPOTS[1:], start + np.array([0.0, 6.0])]


def checked_pour(src, target, dest, *, insertion_mm=0.0, particles=False):
    # Advance only the side entry. Verify against the actual cup, including release.
    require(0 <= insertion_mm <= 3, "Unverified insertion")
    pickup = src + insertion_mm * dp.rot(-10)[:2, 0]
    require(src[0] >= 250 and np.linalg.norm(src - target) >= 120, "Source location")
    motion = dp.plan(pickup, target, dest, side="left", bead_arc=ARC)
    stats = dp.verify(motion, src, target, dest, bead_arc=ARC, beads=particles)
    require(
        min(stats["drooped_min_sim"], stats["drooped_min_fk"]) >= 18
        and 18 <= stats["peak_gap"] <= 27
        and stats["jaw_rim_z"] >= 15,
        "Pour clearance",
    )
    return motion, stats


def run(s, line):
    if line == f"episode{s.cycle}" and s.cycle <= 5:
        episode(s)
    elif line == "resetpick" and s.loaded and s.stage in ("close", "test"):
        # Only for a reviewed failed lift. Retrace the checked path to the
        # desk before opening, then retreat along the original entry path.
        s.guard()
        if s.stage == "test":
            reverse(s, "close", "test")
            s.stage = "close"
        reverse(s, "down", "close")
        s.stage = "down"
        require(s.client.state()["left"]["gripper_open_frac"] > 0.85, "open")
        s.loaded = False
        reverse(s, None, "down")
        s.at_ready = True
        s.ready()
        s.snap("reset")
    else:
        raise ValueError(line)


def episode(s):
    s.ready()
    i = s.cycle
    name = f"task2_pour_v4_ep{i}"
    out = s.log.parent / name
    out.mkdir(exist_ok=True)
    recordings = s.cfg.dataset_root.parent / "recordings"
    attempt = 0
    while list((recordings / name).glob("*")):
        prior = list((recordings / name).glob("*/episode.json"))
        require(
            prior and all(json.loads(item.read_text())["status"] == "incomplete" for item in prior),
            "Existing take",
        )
        attempt += 1
        name = out.name + "_retry" + (str(attempt) if attempt > 1 else "")
    require(not s.cfg.dataset_root_for(name).exists(), "Existing dataset")
    episode_label = out.name
    src, target = s.vision.desk(s.snap(episode_label + "/pre"), s.src)
    require(np.linalg.norm(s.target - target) < 2, "Yellow moved")
    if i == 1:
        s.origin = src
    dest = loop_spots(s.origin)[i]
    print("Endpoints", src, target, dest, flush=True)
    insertion = INSERTIONS[i - 1]
    m, stats = checked_pour(src, target, dest, insertion_mm=insertion, particles=True)
    s.motion = m
    (out / "plan.json").write_text(
        json.dumps(
            {
                "src": src.tolist(),
                "target": target.tolist(),
                "dest": dest.tolist(),
                "ends": m.ends,
                "sim": stats,
                "arc": vars(ARC),
                "insertion_mm": insertion,
            },
            indent=2,
        )
    )
    s.ready()
    s.src = src
    now, gold = s.vision.desk(s.snap(episode_label + "/verified"), src)
    require(
        np.linalg.norm(now - src) < 3 and np.linalg.norm(gold - target) < 2,
        "Cups moved after verification",
    )
    frames = {}

    def observe(label):
        batch = camera.capture(timeout_s=0.25)
        age = (time.monotonic_ns() - min(f.metadata.monotonic_ns for f in batch.values())) / 1e9
        require(0 <= age < 0.25, "Stale frames")
        frames[label] = {k: f.image for k, f in batch.items()}
        return frames[label]

    def segment(a, b, *, carry_pause=None):
        st = s.dispatch(m.part(a, b), b, carry_pause=carry_pause)
        s.stage = b
        return st["gripper_open_frac"]

    def transport(a, b):
        done = threading.Event()
        lost = []
        pause = threading.Event()

        def watch():
            try:
                while not done.wait(0.06):
                    batch = camera.capture(timeout_s=0.25)
                    sample = batch["wrist_left"]
                    age = (time.monotonic_ns() - sample.metadata.monotonic_ns) / 1e9
                    img = sample.image
                    if not 0 <= age < 0.25 or not left_wrist_rim(img):
                        lost.append("wrist loss or stale")
                        frames["alert"] = {k: f.image for k, f in batch.items()}
                        pause.set()
                        return
            except Exception as ex:
                lost.append(str(ex))
                pause.set()

        thread = threading.Thread(target=watch)
        thread.start()
        try:
            g = segment(a, b, carry_pause=pause)
        finally:
            done.set()
            thread.join()
        require(not lost, str(lost))
        return g

    try:
        with (
            RawCameraBridgeClient(s.cfg.system) as camera,
            record_episode(
                s.client,
                s.cfg,
                name,
                "Pick the white cup, dry pour into the yellow cup and set the white cup upright at the next spot.",
                defer_export=True,
            ) as take,
        ):
            s.stage = None
            s.at_ready = False
            s.loaded = True
            g = segment(None, "close")
            # Allow viscoelastic settling under the original clamp while supported.
            time.sleep(0.72)
            observe("closed")
            g = s.client.state()["left"]["gripper_open_frac"]
            require(0.39 < g < 0.77, "Grip unconfirmed")
            start = "close"
            if "test" in m.ends:
                g = segment(start, "test")
                time.sleep(0.38)
                v = observe("test")
                g = s.client.state()["left"]["gripper_open_frac"]
                require(0.39 < g < 0.77, "Grip changed during test lift")
                rgb = v["wrist_left"][240:430, 265:410].astype(float)
                white = ((rgb.min(2) > 90) & (np.ptp(rgb, axis=2) < 70)).mean()
                print("Wrist white fraction", white, "settled grip", g, flush=True)
                require(
                    left_wrist_rim(v["wrist_left"])
                    and 17 < rise(s.vision, src, frames["closed"], v) < 38,
                    "Test lift visual check",
                )
                start = "test"
            s.grip_reference = g
            g = transport(start, "wait")
            view = observe("tilt")
            require(
                held(g, s.grip_reference) and left_wrist_rim(view["wrist_left"]),
                "Unconfirmed cup at pour",
            )
            # The soft fins settle gradually. Renew once, only with the wrist
            # confirming retention and the original grip guard still satisfied.
            lift_reference = s.grip_reference
            s.grip_reference = g
            g = transport("wait", "place")
            view = observe("desk")
            require(
                held(g, s.grip_reference)
                and g >= lift_reference - 0.020
                and left_wrist_rim(view["wrist_left"]),
                "Unconfirmed cup at set-down",
            )
            s.grip_reference = None
            g = segment("place", "release")
            require(g > 0.85, "Release unconfirmed")
            s.loaded = False
            segment("release", "ready")
            s.at_ready = True
            time.sleep(0.1)
        print("Saved", take, (take / "episode.json").read_text(), flush=True)
    finally:
        for label, batch in frames.items():
            for role, img in batch.items():
                diagnostics.rgb(out / f"{label}_{role}.png", img)
    s.ready()
    s.src, y = s.vision.desk(s.snap(episode_label + "/post"), dest)
    print("Target shift mm", np.linalg.norm(y - target))
    require(np.linalg.norm(y - target) < 2, "Yellow displaced")
    health = json.loads((take / "episode.json").read_text())["episode_health"]
    gaps = health["camera_sequence_gaps"]
    print("Recording gaps", gaps, "eligible for review", not any(gaps.values()), flush=True)
    (out / "result.json").write_text(
        json.dumps(
            {
                "src": src.tolist(),
                "dest": dest.tolist(),
                "recording": name,
                "post": s.src.tolist(),
                "target": target.tolist(),
                "post_target": y.tolist(),
                "shift": float(np.linalg.norm(y - target)),
                "gaps": gaps,
            },
            indent=2,
        )
    )
    s.cycle += 1


def reverse(s, a, b):
    from dataclasses import replace

    path = s.motion.part(a, b)
    samples = [
        replace(t, t_s=i / 150, dq_left=-t.dq_left) for i, t in enumerate(reversed(path.samples))
    ]
    s.dispatch(dp.check_path(samples), "reverse_" + b)


def rise(c, src, before, after):
    values = []
    for role in c.cams:
        a, b = c.project(role, np.array([[*src, 248], [*src, 276]]))
        x, y = np.rint(a).astype(int)

        def bottom(img, x=x, y=y):
            crop = img[max(y - 47, 0) : y + 52, x - 11 : x + 12].astype(float)
            mask = (crop.min(2) > 83) & (np.ptp(crop, axis=2) < 67)
            rows = np.flatnonzero(mask.sum(1) > 10)
            return rows[-1] if len(rows) else np.nan

        values.append(28 * (bottom(before[role]) - bottom(after[role])) / (a[1] - b[1]))
    print("Observed lift mm", np.round(values, 2), flush=True)
    return np.nanmedian(values)
