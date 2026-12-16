"""Contact replay of the same 150 Hz samples as the live series."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from task3_feedback import base, chart
from task3_motion import LEFT, READY, actual, dp, h, poses, sim
from task3_run6_sim import gap
from task3_smooth import SPOTS, clearance, desk, pickup, preview, reset_strokes


def play(p, k, path, level, held=False):
    ss = path.samples[1:]
    p.execute(
        k,
        np.array([s.q_right + dp.BIAS for s in ss]),
        np.array([s.dq_right for s in ss]),
        np.array([s.gripper_right for s in ss]),
        level,
        require_grip=held,
    )


def obj(p):
    return h.PoseSE3(p.mug.xpos.copy(), p.mug.xmat.reshape(3, 3).copy())


def case(i):
    spot = (*SPOTS, (291.65, -139.05), (323, -110), (315, -91))[i]
    drop = [15, 18, 20, 15, 15, 17][i]
    scene = poses(Path("../g3vla-workspace/real_robot/scans/task3_live/task3_live_run10"))
    scene["teal"] = desk(spot)
    p = sim.Plant(scene, sim.Stress(drop, 0, 0, 0, 90, 0.85, 45), visual=actual)
    p.t.set_bimanual_state(LEFT, READY, 0.5, 1.0)
    p.recording = True
    r, pa = pickup(scene)
    tr = r.tree()
    reserve = [clearance(pa)]
    for k in ("approach", "close", "carry"):
        play(p, k, pa[k], int(k == "carry"), k == "carry")
    trim_seconds = 0.0
    for step in range(5):
        m = chart(obj(p), tr)
        r, trim, ft, g = preview(r, obj(p), tr)
        reserve.append(g)
        if trim is None:
            break
        assert step < 4
        trim_seconds += trim.duration_s
        play(p, "align", trim, 1, True)
    play(p, "lower", ft["insert"], 1, True)
    assert p.on_peg
    assert p.threaded()
    assert not p.stats["post_hits"]
    play(p, "release", ft["release"], 1)
    p.execute(
        "release",
        np.tile(ft["release"].samples[-1].q_right + dp.BIAS, (11, 1)),
        np.zeros((11, 7)),
        np.ones(11),
        1,
    )
    play(p, "retract", ft["ready"], 0)
    p.execute("rest", np.tile(READY, (600, 1)), np.zeros((600, 7)), np.ones(600), 0)
    assert p.supported()
    p.stats["hang"] = True
    p.stress = sim.Stress(0, 0, 0, 0, 90, 0.85, 45)
    paths = reset_strokes(scene, obj(p))
    reserve.append(clearance(paths))
    for k, label, level in [
        ("approach", "pregrasp", 1),
        ("close", "clamp", 1),
        ("remove", "unseat", 1),
        ("setdown", "transport", 0),
        ("release", "open", 0),
        ("ready", "ready", 0),
    ]:
        play(p, label, paths[k], level, k in ("remove", "setdown"))
        if k == "remove":
            assert not p.on_peg
            assert not p.threaded()
            p.stats["unhang"] = True
    assert p.on_desk
    assert p.mug.xmat[8] > 0.999
    assert not p.grasp
    assert np.linalg.norm(base(obj(p))[:2] - spot) < 8
    actual_gap = gap(np.array([a[p.t._qpos_idx["right"]] for _, _, a in p.take]) - dp.BIAS)
    assert actual_gap >= 25
    assert not p.stats["forbidden"]
    p.stats["reset"] = True
    return dict(
        hang_motion_s=sum(path.duration_s for path in [*pa.values(), *ft.values()]) + trim_seconds,
        spot=spot,
        droop=drop,
        alignment=m.tolist(),
        feedback_mm=actual_gap,
        command_mm=min(reserve),
        desk=base(obj(p)).tolist(),
        **p.stats,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(case, range(6)):
            print(json.dumps(row, default=float), flush=True)
