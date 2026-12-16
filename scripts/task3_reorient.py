"""Regrasp on the desk when a single rigid grasp cannot reach peg 2."""

from types import SimpleNamespace

import numpy as np
from task3_motion import LEFT, READY, actual, reverse, sim
from task3_smooth import Plan, Route, clearance, desk, dp, h, jaw, join, require


def side(scene, delta, entry):
    r = Route(Plan(), scene, 0.36, delta_grasp_yaw=delta)
    src = scene["teal"]
    r.entry_yaw = entry - np.degrees(src.yaw)
    pick = r.grasp.target(h.PoseSE3(src.xyz, src.rotation))
    r.move("approach", h.shift(pick, 0.115 * h.Z), 1, opening=1.0)
    r.move("down", pick)
    r.move("close", opening=0.36)
    r.loaded = True
    r.move("proof lift")
    p = dict(r.p.paths)
    return r, {
        "approach": join(p, "approach standoff slide", [1.2, 1.35, 1.12]),
        "close": jaw(p["close"], 0.80),
        "proof": p["proof lift"],
    }


def reorient_desk_mug(scene, target, azimuth, entry, exit_angle):
    delta = azimuth - np.degrees(scene["teal"].yaw)
    r, paths = side(scene, delta, entry)
    end, back = side(dict(scene, teal=target), delta, exit_angle)
    r.move("transfer", end.pose, 1.85)
    paths["transfer"] = r.p.paths[-1][1]
    paths["lower"] = reverse(back["proof"])
    paths["release"] = reverse(back["close"])
    paths["ready"] = reverse(back["approach"])
    require(
        np.max(abs(paths["transfer"].samples[-1].q_right - paths["lower"].samples[0].q_right))
        < 1e-7,
        "transfer junction",
    )
    return paths


def replay(scene, paths, target):
    from task3_smooth_sim import base, obj, play

    p = sim.Plant(scene, sim.Stress(0, 0, 0, 0, 90, 0.85, 45), visual=actual)
    p.t.set_bimanual_state(LEFT, READY, 0.5, 1.0)
    p.actual_q = []
    for k, path in paths.items():
        try:
            play(p, k, path, 0, k in ("proof", "transfer", "lower"))
        except Exception as e:
            raise ValueError((str(e), p.stats["forbidden"])) from e
        if k == "proof":
            lift = base(obj(p))[2]
            require(18 < lift < 35 and p.mug.xmat[8] > np.cos(np.radians(10)), "unstable proof")
        if k == "transfer":
            require(not p.on_desk and len(p.grasp) == 2, "lost lift")
        if k == "lower":
            require(abs(base(obj(p))[2]) < 2, "setdown height")
    p.execute("rest", np.tile(READY, (90, 1)), np.zeros((90, 7)), np.ones(90), 0)
    o = obj(p)
    yaw = np.arctan2(*o.rotation[1::-1, 0])
    tilt = np.degrees(np.arccos(o.rotation[2, 2]))
    gap = clearance(
        {
            "feedback": SimpleNamespace(
                samples=[SimpleNamespace(q_right=q - dp.BIAS) for q in p.actual_q]
            )
        }
    )
    require(
        p.on_desk
        and not p.grasp
        and tilt < 2
        and np.linalg.norm(o.position - target.xyz) < 0.004
        and abs(yaw - target.yaw) < np.radians(2),
        "unstable landing",
    )
    require(
        gap >= 30
        and p.stats["right_deg"] <= 50
        and not p.stats["handle_hits"]
        and not p.stats["rim_hits"]
        and not p.stats["forbidden"],
        "replay margin",
    )
    result = {
        "landed": [*base(o)[:2], np.degrees(yaw)],
        "tilt": tilt,
        "proof_mm": lift,
        "gap_mm": gap,
        "j7": p.stats["right_deg"],
    }
    print("reorientation replay", result, flush=True)
    return result


def plan_stage(scene, first):
    src = scene["teal"]
    h.validate(src, scene["tree"])
    yaw = np.degrees(src.yaw)
    if first:
        options = [(320, -124, 18, 12, 3, 5), (320, -124, 19, 12, 3, 6), (320, -124, 20, 11, 3, 7)]
    else:
        options = [
            (x, y, -6, az, 12, ex)
            for x, y, ex in [(310, -110, 12), (315, -117, 10), (315, -120, 10)]
            for az in (22, 20, 18, 24)
        ]
    errors = []
    for x, y, a, az, entry, exit_angle in options:
        target = desk((x, y), a)
        try:
            h.validate(target, scene["tree"])
            paths = reorient_desk_mug(scene, target, az, entry, exit_angle)
            gap = clearance(paths)
            require(gap >= 30, "planned forearm margin")
            stats = replay(scene, paths, target)
            return paths, {
                "target": [x, y, a],
                "azimuth": az,
                "delta": az - yaw,
                "planned_gap": gap,
                "simulation": stats,
            }
        except (ValueError, RuntimeError) as exc:
            errors.append(str(exc))
    raise ValueError("no verified table transfer " + str(errors))
