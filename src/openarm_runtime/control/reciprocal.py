"""Offline Task 2 reciprocal pouring. Coordinates in base mm, time in seconds."""

import mujoco as mj
import numpy as np

from . import dry_pour as dp
from .cup_transfer import check_joints
from .layouts import Frame
from .tabletop import tabletop, vec

WHITE = "source"
YELLOW = "target"
# Outer radius, cavity radius and height above the supporting plane.
DIM = {WHITE: (32, 29.2, 88), YELLOW: (37, 34, 90)}
BIAS = {"left": dp.LEFT_BIAS, "right": dp.BIAS}
INITIAL = np.array([[360.0, 100.0], [370.0, -65.0]])
LOADS = {11: 24, 6: 30, 18: 8}


def station(diameter, mu, visual=None, *, positions=INITIAL, loaded=WHITE):
    if diameter not in LOADS or not 0.85 <= mu <= 1.0:
        raise ValueError("Unsupported reciprocal load or pad friction")

    def setup(root):
        # Apply the two local registrations to the respective shoulder roots.
        for side, offset in [("left", dp.LEFT_BASE), ("right", dp.BASE)]:
            dp.calibrated(root, side)
            shoulder = root.find(f".//body[@name='xarm_{side}_link0']")
            shoulder.set("pos", vec(np.fromstring(shoulder.get("pos"), sep=" ") + offset * 0.001))
            for i, sign in [(1, -1), (2, 1)]:
                for patch in root.findall(
                    f".//body[@name='xarm_{side}_{'right' if i == 1 else 'left'}_finger']/body/geom"
                ):
                    p = np.fromstring(patch.get("pos"), sep=" ")
                    p[1] -= sign * 0.0013
                    patch.attrib.update(pos=vec(p), friction=f"{mu} .009 .001")
        root.find(".//body[@name='xarm_body_link0']").set("pos", "0 0 0")
        flare(root)
        for i in range(LOADS[diameter]):
            bead = root.find(f".//body[@name='bead{i}']")
            bead.find("geom").set("size", str(diameter * 0.0005))
            if diameter == 18:
                # Eight red balls. White needs a second layer, Yellow fits a ring of seven.
                yellow = loaded == YELLOW
                n, radius = (7, 22) if yellow else (6, 19)
                angle = (i - 1) * 2 * np.pi / n
                point = (
                    np.zeros(2)
                    if i in (0, n + 1)
                    else radius * np.array([np.cos(angle), np.sin(angle)])
                )
                z = (19 if yellow else 17) + (19 if i > n else 0)
                xyz = np.r_[positions[int(yellow)] + point, dp.DESK * 1000 + z]
                bead.set("pos", vec(xyz * 0.001))
            elif loaded == YELLOW:
                offset = np.r_[np.subtract(positions[1], positions[0]), 2.0]
                bead.set("pos", vec(np.fromstring(bead.get("pos"), sep=" ") + offset * 0.001))
        if visual:
            visual(root)

    t = tabletop(
        {name: dp.Pose(*(xy * 0.001)) for name, xy in zip(DIM, positions, strict=True)},
        beads=True,
        bead_count=LOADS[diameter],
        refined=True,
        visual=setup,
    )
    t.set_bimanual_state(dp.KIN.ready_rad["left"] + dp.LEFT_BIAS, dp.READY + dp.BIAS, 1.0, 1.0)
    return t


def plan(side, source, target, dest, z=0, *, clamp=0.50):
    points = np.asarray([source, target, dest], dtype=float)
    if points.shape != (3, 2) or not np.isfinite(points).all() or not -10 <= z <= 10:
        raise ValueError("Invalid reciprocal geometry")
    if points[:, 0].min() < 260 or clamp not in (0.46, 0.50):
        raise ValueError("Invalid reciprocal placement or grip")
    sign = 1 if side == "left" else -1
    if min(points[[0, 2], 1] * sign) <= 0 or target[1] * sign >= 0:
        raise ValueError("Expected White at +Y and Yellow at -Y")
    if min(np.linalg.norm(points[[0, 2]] - target, axis=1)) < 135:
        raise ValueError("Unsafe cup spacing")
    kwargs = (
        {"bead_arc": dp.BeadArc(z_offset=z)}
        if side == "left"
        else {"return_arc": dp.ReturnArc(z_offset=z), "clamp": clamp, "place": 47}
    )
    m = dp.plan(source, target, dest, side=side, **kwargs)
    check_joints(m.samples)
    return m


def inside(d, beads, name):
    cup = d.body(name)
    p = (d.xpos[beads] - cup.xpos) @ cup.xmat.reshape(3, 3) * 1000
    _, radius, height = DIM[name]
    return (np.linalg.norm(p[:, :2], axis=1) < radius) & (p[:, 2] > 0) & (p[:, 2] < height)


def flare(root):
    """Add the 4-20 mm taper from the yellow CAD and remove overlapping floor mass."""
    from xml.etree import ElementTree as ET

    base = root.find(".//body[@name='target']")
    floor = base.find("geom[@type='cylinder']")
    floor.attrib.update(pos="0 0 .0065", size=".037 .0025")
    vertices = []
    for r, z in [(36.9, 4), (42, 4), (37, 20)]:
        for sign in (-1, 1):
            vertices.extend([r, sign * r * np.tan(np.pi / 32), z])
    ET.SubElement(
        root.find("asset"), "mesh", name="flare", vertex=vec(vertices), scale=".001 .001 .001"
    )
    for a in np.arange(32) * np.pi / 16:
        ET.SubElement(
            base,
            "geom",
            type="mesh",
            mesh="flare",
            euler=f"0 0 {a}",
            density="650",
            rgba="0 0 0 0",
            solref=".003 1",
        )


def layouts(seed, cycles, *, measured=None):
    rng = np.random.default_rng(seed)
    w, y = np.array(INITIAL if measured is None else measured, float)
    frame = Frame.cups(w, y)
    home = frame.local(w)
    for _ in range(cycles):
        for _ in range(200):
            a = frame.world(home + rng.uniform([-23, -10], [35, 6])).round(1)
            b = frame.world(rng.uniform([-2, -11], [33, 17])).round(1)
            if (
                np.linalg.norm(w - a) >= 25
                and np.linalg.norm(y - b) >= 18
                and min(np.linalg.norm(a - y), np.linalg.norm(a - b)) >= 135
            ):
                if measured is not None:
                    try:
                        plan("left", w, y, a)
                        plan("right", y, a, b)
                    except ValueError:
                        continue
                break
        else:
            raise ValueError("No feasible reciprocal layout")
        yield a, b
        w, y = a, b


def pour(t, motion, dest, beads, survivors, trace):
    side, e = motion.side, motion.ends
    left = side == "left"
    src, dst = (WHITE, YELLOW) if left else (YELLOW, WHITE)
    m, d = t.model, t.data
    cup, base = d.body(src), d.body(dst)
    start = cup.xpos[:2] * 1000
    target = base.xpos[:2] * 1000
    before = inside(d, beads, src)
    already = inside(d, beads, dst)
    fingers = dp.pads(m, side)
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    allowed = {frozenset((name, "desk_top")) for name in DIM}
    allowed.update(frozenset((src, names[f])) for f in fingers)
    # Only particle contacts can be skipped. Record desk impacts even if a bead bounces back.
    first_bead = int(m.body(beads[0]).geomadr[0])
    desk = m.geom("desk_top").id
    n = len(motion.samples)
    steps = n * 1000 // dp.HZ
    j = np.empty((steps, 2))
    wrist = [t._qpos_idx[k][6] for k in BIAS]
    history = np.empty((steps, 12))
    particles = np.empty((n, len(beads), 3))
    qpos = []
    checker = dp.SceneCollisionChecker(dp.KIN)
    errors = set()
    impacts = set()
    rim_contacts = 0
    grip_low = np.inf
    grip_high = -np.inf
    k = 0
    for i, s in enumerate(motion.samples):
        report = checker.check_state(s.q_left, s.q_right)
        if report.collision:
            errors.add("planner collision")
        t.command_side(
            side,
            getattr(s, "q_" + side) + BIAS[side],
            getattr(s, "gripper_" + side),
            dq_rad_s=getattr(s, "dq_" + side),
        )
        for _ in range((i + 1) * 1000 // dp.HZ - i * 1000 // dp.HZ):
            mj.mj_step(m, d)
            j[k] = d.qpos[wrist]
            history[k, :3] = cup.xpos
            history[k, 3:6] = cup.xmat[2::3]
            history[k, 6:9] = base.xpos
            history[k, 9:] = base.xmat[2::3]
            k += 1
            contact = d.contact
            pairs = contact.geom
            active = np.where(
                (pairs[:, 0] < first_bead) & (pairs[:, 1] < first_bead)
                | (pairs[:, 0] == desk)
                | (pairs[:, 1] == desk)
            )[0]
            grasp = set()
            for idx in active:
                a, b = pairs[idx]
                if max(a, b) >= first_bead:
                    impacts.add(max(a, b) - first_bead)
                    continue
                pair = frozenset((names[a], names[b]))
                if pair not in allowed:
                    errors.add("/".join(sorted(pair)))
                if dst in pair and "desk_top" not in pair:
                    rim_contacts += 1
                if src in pair:
                    if "desk_top" in pair and e["lift"] <= i <= e["return"]:
                        errors.add("drop")
                    for f in (a, b):
                        if f in fingers:
                            grasp.add(fingers[f])
                            z = (contact.pos[idx] - cup.xpos) @ cup.xmat[2::3] * 1000
                            grip_low = min(grip_low, z)
                            grip_high = max(grip_high, z)
            if e["close"] < i < e["place"] and len(grasp) != 2:
                errors.add("grip")
        particles[i] = (d.xpos[beads] - base.xpos) @ base.xmat.reshape(3, 3) * 1000
        if trace is not None:
            qpos.append(d.qpos.copy())
    if d.warning.number.any() or not np.isfinite(history).all():
        raise RuntimeError("Invalid MuJoCo integration")
    if trace is not None:
        trace.append((e, np.array(qpos)))
    # Conservative vertical separation of the entire moving rim above the high edge.
    u, v = history[:, 3:6], history[:, 9:]
    r, _, h = DIM[src]
    rb, _, hb = DIM[dst]
    delta = (history[:, :3] - history[:, 6:9]) * 1000
    gap = (
        delta[:, 2]
        + h * u[:, 2]
        - r * np.linalg.norm(u[:, :2], axis=1)
        - hb * v[:, 2]
        - rb * np.linalg.norm(v[:, :2], axis=1)
    )

    def at(label):
        return (e[label] + 1) * 1000 // dp.HZ - 1

    travel = slice(at("lift"), at("return") + 1)
    tilt = np.degrees(np.arccos(np.clip(u[:, 2], -1, 1)))
    shift = np.linalg.norm(history[:, 6:8] * 1000 - target, axis=1)
    j = np.abs(np.degrees(j - [bias[6] for bias in BIAS.values()])).max(axis=0)
    caught = inside(d, beads, dst)
    held = inside(d, beads, src)
    lost = ~(held | caught)
    survivors &= before & caught
    survivors[list(impacts)] = False
    # First downward crossing in receiver coordinates, interpolated at the rim plane.
    a, b = np.where((particles[:-1, :, 2] >= hb) & (particles[1:, :, 2] < hb))
    _, ix = np.unique(b, return_index=True)
    a, b = a[ix], b[ix]
    p = particles[a, b]
    dr = particles[a + 1, b] - p
    hits = (p + dr * ((hb - p[:, 2]) / dr[:, 2])[:, None])[:, :2]
    return {
        "side": side,
        "record": left,
        "start_x": start[0],
        "start_y": start[1],
        "receiver_x": target[0],
        "receiver_y": target[1],
        "dest_x": dest[0],
        "dest_y": dest[1],
        "loaded": int(before.sum()),
        "prior_receiver": int(already.sum()),
        "transferred": int((before & caught).sum()),
        "receiver": int(caught.sum()),
        "retained": int(held.sum()),
        "outside": int(lost.sum()),
        "new_spills": int((before & lost).sum()),
        "desk_beads": len(impacts),
        "perfect": int(survivors.sum()),
        "crossings": len(hits),
        "max_crossing_mm": np.linalg.norm(hits, axis=1).max(initial=0.0),
        "j7_left_deg": j[0],
        "j7_right_deg": j[1],
        "cmd_j7_deg": max(abs(np.degrees(getattr(s, "q_" + side)[6])) for s in motion.samples),
        "min_gap_mm": gap[travel].min(),
        "hold_gap_mm": gap[at("wait")],
        "tilt_deg": tilt[at("wait")],
        "rim_contacts": rim_contacts,
        "shift_mm": shift.max(),
        "receiver_tilt_deg": np.degrees(np.arccos(np.clip(v[:, 2].min(), -1, 1))),
        "place_error_mm": np.linalg.norm(cup.xpos[:2] * 1000 - dest),
        "release_tilt_deg": tilt[at("release") :].max(),
        "final_tilt_deg": tilt[-1],
        "grip_low_mm": grip_low,
        "grip_high_mm": grip_high,
        "seconds": steps * 0.001,
        "end_s": d.time,
        "errors": "|".join(sorted(errors)),
    }


def trial(diameter, z, mu, seed=26, cycles=5, trace=None):
    t = station(diameter, mu)
    d = t.data
    beads = [d.body(f"bead{i}").id for i in range(LOADS[diameter])]
    survivors = np.ones(len(beads), dtype=bool)
    rows = []
    for cycle, (w, y) in enumerate(layouts(seed, cycles), 1):
        for side, src, dst, dest in [("left", WHITE, YELLOW, w), ("right", YELLOW, WHITE, y)]:
            motion = plan(side, d.body(src).xpos[:2] * 1000, d.body(dst).xpos[:2] * 1000, dest, z)
            result = pour(t, motion, dest, beads, survivors, trace)
            row = dict(diameter_mm=diameter, z_mm=z, mu=mu, seed=seed, cycle=cycle, **result)
            print(
                diameter,
                z,
                mu,
                cycle,
                side,
                row["receiver"],
                row["perfect"],
                row["errors"],
                flush=True,
            )
            rows.append(row)
    return rows


def qualified(row):
    """Evaluate each pour independently, including every previously lost particle."""
    count = LOADS[row["diameter_mm"]]
    left = row["side"] == "left"
    low, high = (108, 115) if left else (112, 120)
    gap = row["hold_gap_mm"] - row.get("z_mm", 0)
    return (
        not row["errors"]
        and (18 <= gap <= 27 if left else 15 <= gap <= 22)
        and np.isfinite([row["grip_low_mm"], row["grip_high_mm"]]).all()
        and row["rim_contacts"] == row["desk_beads"] == row["outside"] == row["retained"] == 0
        and row["perfect"] == row["transferred"] == row["receiver"] == row["crossings"] == count
        and row["min_gap_mm"] >= 7
        and low <= row["tilt_deg"] <= high
        and all(row[k] < 50 for k in ("j7_left_deg", "j7_right_deg", "cmd_j7_deg"))
        and row["shift_mm"] < 2
        and row["place_error_mm"] < 8
        and row["receiver_tilt_deg"] < 3
        and row["release_tilt_deg"] < 3
        and row["final_tilt_deg"] < 3
        and (left or row["grip_low_mm"] > 20)
    )


def write_csv(path, rows):
    import csv

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "passed"])
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "passed": qualified(r)})


def benchmark(root, cycles, jobs, diameters=(11, 6), reference=None):
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product

    from .cup_layouts import register_left

    root.mkdir(parents=True, exist_ok=True)
    cases = product(diameters, (0, -10, 10), (0.85, 1.0))
    with ProcessPoolExecutor(
        jobs, initializer=register_left if reference else None, initargs=(reference,)
    ) as pool:
        futures = [pool.submit(trial, d, z, mu, cycles=cycles) for d, z, mu in cases]
        rows = [row for job in futures for row in job.result()]
    write_csv(root / "sim_results.csv", rows)
    print(f"{sum(map(qualified, rows))}/{len(rows)} pours passed")
    return rows


def verify_half(
    side,
    white,
    yellow,
    dest,
    diameter,
    *,
    clamp=0.50,
    episode=None,
    nominal_object=None,
    cache=None,
):
    """Separate admission replay for a newly observed pickup. Never used in continuous trials."""
    src, dst = (white, yellow) if side == "left" else (yellow, white)
    motion = plan(side, src, dst, dest, clamp=clamp)
    if episode is not None:
        motion = dp.corrected_arc(motion, episode, nominal_object)
    loaded = WHITE if side == "left" else YELLOW
    key = (diameter, loaded)
    if cache is None or key not in cache:
        twin = station(diameter, 0.85, positions=(white, yellow), loaded=loaded)
        if cache is not None:
            cache[key] = (
                twin,
                np.array([white, yellow]).copy(),
                twin.data.qpos.copy(),
                twin.data.ctrl.copy(),
            )
    else:
        twin, origin, initial, ctrl = cache[key]
        m, d = twin.model, twin.data
        mj.mj_resetData(m, d)
        d.qpos[:] = initial
        d.ctrl[:] = ctrl
        delta = (np.array([white, yellow]) - origin) * 0.001
        for name in (WHITE, YELLOW, *(f"bead{i}" for i in range(LOADS[diameter]))):
            j = m.jnt_qposadr[m.body(name).jntadr[0]]
            d.qpos[j : j + 2] += delta[int((loaded if name.startswith("bead") else name) == YELLOW)]
        mj.mj_forward(m, d)
    beads = [twin.data.body(f"bead{i}").id for i in range(LOADS[diameter])]
    row = pour(twin, motion, dest, beads, np.ones(len(beads), dtype=bool), None)
    row["diameter_mm"] = diameter
    if not qualified(row) or row["min_gap_mm"] < 10:
        raise ValueError(f"Reciprocal replay rejected {row}")
    return motion, row
