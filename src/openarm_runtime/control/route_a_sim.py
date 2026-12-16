"""Offline-only 150 Hz Route A stress test with free MuJoCo rack and tubes."""

import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from openarm_runtime.control import depth_scene as depth
from openarm_runtime.control import real2sim_runner as runner
from openarm_runtime.control import route_a as a
from openarm_runtime.control.route_a_vision import FastTubeFitter

OUT = Path("outputs/task1_route_a_sim")
CAL = depth.ROOT / "scans/task1_hybrid2/task1_hybrid2b/parked/role_factory_calibration.json"


@dataclass(frozen=True)
class Case:
    name: str
    x: float
    y: float
    yaw: float
    tilt: float
    shift: float
    direction: float
    bias: tuple
    period: int = 15
    fault: bool = False

    @property
    def index(self):
        return int(self.name.startswith("Y"))

    def scene(self):
        rack = depth.Pose(0.2646116, 0.0152921, yaw=1.691154)
        tubes = [
            depth.Tube(depth.Pose(*xyz[:2], 0.254, np.radians(yaw)), c, j + 1)
            for j, (xyz, c, yaw) in enumerate(
                zip(depth.hole_centers(rack), depth.DIAMETER, (22, 42, 30), strict=True)
            )
        ]
        tubes[self.index] = depth.Tube(
            depth.Pose(self.x / 1000, self.y / 1000, yaw=np.radians(self.yaw)),
            tubes[self.index].color,
        )
        return depth.Scene(
            rack, tuple(0.058 if t.hole is None else 0.12 for t in tubes), tuple(tubes)
        )


CASES = [
    Case("R1", 252.46, -162.33, 28.54, 2, 3, 20, (3, -3, -4)),
    Case("R2", 274, -174, 23, 4, 6, 110, (-3, 3, 4), 20),
    Case("R3", 262, -151, 26, 6, 9, 210, (3, 2, -4)),
    Case("R4", 246, -181, 22, 8, 11, 300, (-2, -3, 4), 30),
    Case("R5", 285, -157, 25, 10, 12, 40, (-3, 3, -4)),
    Case("Y1", 255, -165, 24, 3, 4, 170, (3, -3, 4)),
    Case("Y2", 269, -147, 27, 6, 9, 260, (-3, 3, -4), 20),
    Case("Y3", 280, -172, 25, 10, 12, 60, (3, 3, -4)),
    Case("R0", 252.46, -162.33, 25, 0, 0, 0, (0, 0, 0)),
    Case("Y0", 255, -165, 25, 0, 0, 0, (0, 0, 0)),
    Case("YF", 255, -165, 25, 3, 4, 170, (3, -3, 4)),
    Case("RF", 252.46, -162.33, 25, 4, 6, 20, (3, -3, -4), fault=True),
]


# Additional independent exposure noise / latency draws on every stressed layout.
CASES.extend([replace(c, name=c.name + suffix) for suffix in ("b", "c") for c in CASES[:8]])


def model_for(scene, index):
    root = ET.fromstring(runner.scene_xml(scene, free_rack=True))
    root.find("option").set("timestep", str(1 / (a.HZ * 6)))
    # A soft grasp constraint permits a reproducible imposed change in the
    # tube-to-hand transform after the two contact sensors confirm acquisition.
    eq = ET.SubElement(root, "equality")
    ET.SubElement(
        eq,
        "weld",
        name="grip",
        body1="xarm_right_hand",
        body2=f"tube{index}",
        active="false",
        solref=".004 1",
        torquescale="1",
    )
    # Independent masks for pad <-> payload contacts during the imposed slip.
    for i in (1, 2):
        root.find(f".//geom[@name='right_f{i}']").attrib.update(contype="2", conaffinity="5")
    for geom in root.findall(f".//body[@name='tube{index}']/geom")[1:]:
        geom.attrib.update(contype="4", conaffinity="1")
    return runner.MuJoCoSimTwin(scene_xml=ET.tostring(root, encoding="unicode"))


class Contacts:
    def __init__(self, m, index):
        self.table = np.zeros((m.ngeom, m.ngeom), dtype=int)
        self.m = m
        for i in range(m.ngeom):
            name = m.geom(i).name
            body = m.body(m.geom_bodyid[i]).name
            if not (name.startswith("right_") or body == f"tube{index}"):
                continue
            for j in range(m.ngeom):
                other = m.body(m.geom_bodyid[j]).name
                if other.startswith("tube") and other != f"tube{index}":
                    code = 1
                elif name.startswith("right_") and other in ("rack", "operation_desk"):
                    code = 2
                elif body == f"tube{index}" and other == "rack":
                    code = 3
                elif name.startswith("right_") and m.geom(j).name.startswith(("left_", "right_")):
                    code = 4
                else:
                    continue
                self.table[i, j] = self.table[j, i] = code

    def flags(self, data):
        i, j = data.contact.geom.T
        return self.table[i, j]


class Sweep:
    """Check the rolling tail with MuJoCo FK, all station contacts and a carried cylinder."""

    def __init__(self, twin, scene, index, contacts):
        self.m, self.d = twin.model, mj.MjData(twin.model)
        self.d.qpos[:] = twin.data.qpos
        self.arm = twin._qpos_idx["right"]
        self.fingers = twin._finger_qpos["right"]
        self.contacts = contacts
        self.hole = scene.holes[index]
        self.payload = self.d.body(f"tube{index}").id
        self.local = self.d.qpos[self.m.jnt_qposadr[self.m.body_jntadr[self.payload]] :][:7]
        self.source = self.local.copy()
        self.controller = None

    def __call__(self, now, poses, joints, grip, stop):
        d, m = self.d, self.m
        carried = poses[:, :3] - a.LEVER
        rot = a.tilt_matrix(poses[:, 3:5])
        if self.controller is not None and self.controller.last:
            obs = self.controller.last.obs
            sample = self.controller.path[self.controller.last.tick]
            past = a.tilt_matrix(sample[None, 3:5])[0]
            delta = rot @ past.T
            carried = poses[:, :3] + delta @ (obs.bottom + self.hole * 1000 - sample[:3])
            rot = delta @ a.tilt_matrix(obs.tilt[None])[0]
        quats = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
        if stop is not None and stop >= a.GATE - 300:
            gap = carried[-1, 2] - self.hole[2] * 1000 - 17 * np.linalg.norm(rot[-1, 2, :2])
            if gap < 1:
                raise ValueError("insufficient braking reserve")
        for k, q in enumerate(joints):
            tick = now + k
            d.qpos[self.arm] = q
            d.qpos[self.fingers] = 0.044 * max(grip[k], 0.20)
            if tick <= a.LIFT:
                self.local[:] = self.source
            elif tick <= a.RELEASE:
                self.local[:3] = carried[k] / 1000
                self.local[3:] = quats[k]
            else:
                self.local[:3] = self.hole - [0, 0, 0.052]
            mj.mj_fwdPosition(m, d)
            flags = self.contacts.flags(d)
            if np.any((flags > 0) & ((flags != 3) | (tick < a.GATE))):
                raise ValueError(f"predicted contact at {tick}: {flags.max()}")


def grip_transform(case, tick, m):
    fraction = a.smooth((tick - a.LIFT - 55) / 36)
    angle = np.radians(case.direction)
    tilt = case.tilt * fraction
    shift = case.shift * fraction
    if case.fault:
        fault = a.smooth((tick - a.GATE + 125) / 25)
        tilt += 25 * fault
        shift += 40 * fault
    if case.name == "YF":
        shift += 1.6 * a.smooth((tick - a.GATE + 50) / 15)
    direction = np.array([np.cos(angle), np.sin(angle), 0.0])
    rotation = Rotation.from_rotvec(np.cross(direction, [0, 0, 1]) * tilt, degrees=True)
    tube = rotation * Rotation.from_euler("z", case.yaw, degrees=True)
    m.eq_data[0, 3:6] = [0, 0, 0.08] + a.HAND.T @ ((direction * shift - a.LEVER) / 1000)
    m.eq_data[0, 6:10] = Rotation.from_matrix(a.HAND.T @ tube.as_matrix()).as_quat()[[3, 0, 1, 2]]


def observe(fitter, world, seed, tick, rng):
    # Forward sensor is independent of the derivative code. Correlated per-view
    # jitter, edge noise and partial support loss perturb all five projections.
    support = (fitter.project(world) @ fitter.directions).max(1)
    support += rng.normal(0, 0.09, (5, 2)) @ fitter.directions
    support += rng.normal(0, 0.22, support.shape)
    support -= (rng.random(support.shape) < 0.03) * rng.uniform(1, 4, support.shape)
    fit = fitter.fit_support(support, seed)
    return a.Estimate(tick, fit, 0.16)


def splice_jumps(q, splices):
    """One-sided sixth-order polynomial derivative estimates at each join."""

    def derivatives(tick, sign):
        offsets = np.arange(7) * sign
        coeff = np.polynomial.polynomial.polyfit(offsets / a.HZ, q[tick + offsets] - q[tick], 6)
        return coeff[:3] * np.array([[1], [1], [2]])

    differences = [abs(derivatives(k, 1) - derivatives(k, -1)) for k in splices]
    return dict(
        zip(
            ("join_rad", "join_rad_s", "join_rad_s2"), np.max(differences, axis=(0, 2)), strict=True
        )
    )


def simulate(case, verbose=False):
    with ThreadPoolExecutor(max_workers=1) as worker:
        return episode(case, worker, verbose)


def episode(case, worker, verbose):
    scene, index = case.scene(), case.index
    tube = scene.tubes[index]
    hole = scene.holes[index] * 1000
    twin = model_for(scene, index)
    m, d = twin.model, twin.data
    contacts = Contacts(m, index)
    sweep = Sweep(twin, scene, index, contacts)
    ctrl = a.RollingInsertion(tube.pose.xyz * 1000, hole, tube.color, sweep)
    sweep.controller = ctrl
    fitter = FastTubeFitter(json.loads(CAL.read_text()), hole, None, color=tube.color)
    obj, rack = d.body(f"tube{index}"), d.body("rack")
    rng = np.random.default_rng(2600 + CASES.index(case))
    pending = None
    next_frame = None
    pad_ids = [m.geom(f"right_f{i}").id for i in (1, 2)]
    qids = twin._qvel_idx["right"]
    jac = np.empty((6, m.nv))
    frames, history, delays = [], [], []
    costs, speeds = [], []
    hits = np.zeros(5, dtype=int)
    shift = max_j7 = 0.0
    tick = 0
    while tick <= ctrl.end:
        if tick == a.LIFT:
            touched = {g for pair in d.contact.geom if obj.id in m.geom_bodyid[pair] for g in pair}
            if not set(pad_ids) <= touched:
                raise ValueError(f"{case.name}: no bilateral grasp")
            m.geom_conaffinity[pad_ids] = 1
            d.eq_active[0] = 1
        if tick == a.SEAT + 55:
            d.eq_active[0] = 0
            m.geom_conaffinity[pad_ids] = 5
        if d.eq_active[0]:
            grip_transform(case, tick, m)
        if next_frame is None and tick > a.LIFT and obj.xpos[2] >= depth.DESK + 0.025:
            next_frame = tick
        if tick == next_frame and ctrl.status == "tracking":
            if ctrl.last is None:
                seed = np.r_[ctrl.path[tick, :3] - a.LEVER - hole, 0, 0, case.yaw]
            else:
                pred = ctrl.predict(tick)
                seed = np.r_[pred.bottom, pred.tilt, pred.yaw]
            delay = int(rng.integers(6, 10))
            delays.append(delay)
            world = fitter.vertices @ obj.xmat.reshape(3, 3).T + obj.xpos * 1000
            pending = tick + delay, worker.submit(observe, fitter, world, seed, tick, rng)
            next_frame += case.period
        # Advance virtual camera time independently of host scheduling.
        fit = pending[1] if pending and pending[0] == tick else None
        if fit:
            wait([fit])
        start = time.perf_counter()
        if ctrl.receive(tick, fit):
            pending = None
        if ctrl.splices and ctrl.splices[-1] == tick:
            costs.append((time.perf_counter() - start) * 1000)
        q, vel, grip = ctrl.sample(tick)
        # Add load-dependent tracking error to the arm, including a persistent
        # directional reversal on descent. The observer never sees this bias.
        weight = a.smooth((tick - a.LIFT - 95) / 180) * (1 - 2 * a.smooth((tick - 1180) / 315))
        weight *= 1 - a.smooth((tick - a.RELEASE) / 210)
        bias = np.zeros(7)
        if weight:
            mj.mj_jacSite(m, d, jac[:3], jac[3:], m.site("right_tcp").id)
            bias = np.linalg.lstsq(
                jac[:, qids], np.r_[weight * np.array(case.bias) / 1000, 0, 0, 0], rcond=None
            )[0]
        twin.command_side("right", q + bias, grip, dq_rad_s=vel)
        if d.eq_active[0]:
            # The compressed grip load balances the closing drive while attached.
            d.qfrc_applied[twin._finger_qpos["right"]] = (
                max(0, 0.008 - 0.044 * ctrl.grip[tick]) * 800
            )
        else:
            d.qfrc_applied[twin._finger_qpos["right"]] = 0.0
        for _ in range(6):
            mj.mj_step(m, d)
            flags = contacts.flags(d)
            hits += np.bincount(flags, minlength=5)
            max_j7 = max(max_j7, abs(np.degrees(d.qpos[twin._qpos_idx["right"][-1]])))
            shift = max(shift, np.linalg.norm(rack.xpos[:2] - scene.rack.xyz[:2]) * 1000)
        speeds.append(np.max(abs(d.qvel[qids])))
        diff = obj.xpos * 1000 - hole
        tilt = np.degrees(np.arccos(np.clip(obj.xmat[8], -1, 1)))
        history.append([*diff, tilt])
        if tick % 5 == 0:
            frames.append(d.qpos.copy())
        if verbose and (
            tick % 150 == 0 or (fit and tick > a.GATE - 160) or tick in (a.GATE, ctrl.end)
        ):
            print(
                tick,
                np.round(diff, 3),
                round(tilt, 3),
                ctrl.status,
                ctrl.reason,
                hits[1:],
                flush=True,
            )
        tick += 1
    target = rack.xpos + rack.xmat.reshape(3, 3) @ np.array([0.06 * (index - 1), 0, 0.006])
    error = (obj.xpos - target) * 1000
    radial = np.linalg.norm(error[:2])
    success = (
        ctrl.status == "entry"
        and radial < a.LIMITS[tube.color][-1]
        and abs(error[2]) < 1
        and obj.xmat[8] > 0.999
        and shift < 2
        and not hits[[1, 2, 4]].any()
        and max_j7 <= 55
    )
    gate = ctrl.gate.obs if ctrl.gate else None
    q = ctrl.q[: ctrl.end + 1]
    stats = {
        "case": case.name,
        "x_mm": case.x,
        "y_mm": case.y,
        "yaw_deg": case.yaw,
        "slip_deg": case.tilt if not case.fault else 25,
        "shift_mm": case.shift if not case.fault else 40,
        "bias_mm": str(case.bias),
        "hz": a.HZ / case.period,
        "latency_min_ms": min(delays) * 1000 / a.HZ,
        "latency_max_ms": max(delays) * 1000 / a.HZ,
        "success": bool(success),
        "status": ctrl.status,
        "reason": ctrl.reason,
        "seconds": ctrl.end / a.HZ,
        "frames_30hz": len(frames),
        "replacements": len(ctrl.splices),
        "gate_xy_mm": np.linalg.norm(gate.bottom[:2]) if gate else None,
        "gate_deg": np.linalg.norm(gate.tilt) if gate else None,
        "gate_gap_mm": gate.bottom[2] if gate else None,
        "final_xy_mm": radial,
        "seat_dz_mm": error[2],
        "final_tilt_deg": tilt,
        "rack_peak_mm": shift,
        "neighbor_contacts": hits[1],
        "other_contacts": hits[2] + hits[4],
        "rack_contacts": hits[3],
        "first_lift_mm": history[next_frame - len(delays) * case.period][2] + 58,
        "gate_true_xy_mm": np.linalg.norm(history[a.GATE][:2]) if gate else None,
        "gate_true_deg": history[a.GATE][3] if gate else None,
        "gate_true_gap_mm": history[a.GATE][2] if gate else None,
        "min_edge_after_fault_mm": min(
            v[2] - 17 * np.sin(np.radians(v[3])) for v in history[a.GATE - 125 :]
        )
        if ctrl.status == "braked" and ctrl.end > a.GATE - 125
        else None,
        "max_abs_j7_deg": max_j7,
        "final_gap_mm": diff[2],
        "first_frame": next_frame - len(delays) * case.period,
        "hold_ticks": int(
            (
                np.max(abs(np.diff(q[a.LIFT : min(a.SEAT, ctrl.end) + 1], axis=0)), axis=1) < 1e-12
            ).sum()
        ),
    }
    stats.update(
        seed=2600 + CASES.index(case),
        direction_deg=case.direction,
        gate_uncertainty_mm=ctrl.gate.uncertainty_mm if gate else None,
        planning_p50_ms=np.median(costs),
        planning_max_ms=max(costs),
        measured_peak_rad_s=max(speeds),
        measured_end_rad_s=speeds[-1],
        gate_velocity_mm_s=(history[a.GATE][2] - history[a.GATE - 1][2]) * a.HZ if gate else None,
    )
    stats.update(splice_jumps(q, ctrl.splices))
    for order, key in enumerate(("vel", "acc", "jerk"), 1):
        magnitude = np.max(abs(np.diff(q, n=order, axis=0)), axis=1) * a.HZ**order
        stats[key] = magnitude.max()
        stats["splice_" + key] = max(magnitude[k - 3 : k + 4].max() for k in ctrl.splices)
    print(
        case.name,
        ctrl.status,
        ctrl.reason,
        stats["success"],
        stats["gate_xy_mm"],
        stats["gate_deg"],
        radial,
        shift,
        hits[1:],
        flush=True,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez(OUT / f"{case.name}.npz", poses=frames, q=q, splices=ctrl.splices, history=history)
    return stats
