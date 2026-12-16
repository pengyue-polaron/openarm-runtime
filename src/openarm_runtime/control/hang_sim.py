"""Task 3 physical plant. Only this module sees imposed tracking errors."""

from dataclasses import dataclass, replace

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .depth_scene import DESK
from .hang_vision import CENTER, MUG, ROLES, TREE, apply
from .refined_twin import pads
from .tabletop import tabletop
from .tabletop_runner import HZ, tabletop_motion

OPEN = {"right": 97.4, "left": 99.4}


@dataclass(frozen=True)
class Stress:
    droop_mm: float
    dx_mm: float
    dy_mm: float
    tilt_deg: float
    az_deg: float
    mu: float
    latency_ms: float
    slip_deg: float = 0.0
    yaw_deg: float = 0.0


def station(poses, mu, visual=None, *, stock=False):
    def calibrate(root):
        for side, width in OPEN.items():
            if stock:
                width = 86.0
            for sign, name in ((-1, "right"), (1, "left")):
                finger = root.find(f".//body[@name='xarm_{side}_{name}_finger']")
                finger.set("pos", f"0 {sign * (0.006 + (width - 86) / 2000)} .015")
                for pad in finger.findall("body/geom"):
                    pad.set("friction", f"{mu} .009 .001")
        if visual:
            visual(root)

    return tabletop(poses, refined=True, visual=calibrate)


def biased(kin, q, s, load, side="right"):
    """World-frame displacement and angular error at the tool, mapped through IK."""
    a = np.radians(s.az_deg)
    error = np.array(
        [
            s.dx_mm / 1000,
            s.dy_mm / 1000,
            -s.droop_mm / 1000,
            np.radians(s.tilt_deg) * np.cos(a),
            np.radians(s.tilt_deg) * np.sin(a),
            np.radians(s.yaw_deg),
        ]
    )
    ids = np.unique(np.r_[np.arange(0, len(q), 6), len(q) - 1])
    offsets = []
    for i in ids:
        if not load[i]:
            offsets.append(np.zeros(7))
            continue
        pose, j = kin.fk_and_jacobian(side, q[i])
        off = np.linalg.lstsq(j, error * load[i], rcond=None)[0]
        actual, j = kin.fk_and_jacobian(side, q[i] + off)
        delta = np.r_[
            actual.position - pose.position,
            Rotation.from_matrix(actual.rotation @ pose.rotation.T).as_rotvec(),
        ]
        offsets.append(off + np.linalg.lstsq(j, error * load[i] - delta, rcond=None)[0])
    return CubicSpline(ids, offsets)(np.arange(len(q))) if len(ids) > 1 else np.array(offsets)


class Stop(ValueError):
    pass


def check_wrist(q):
    j = np.abs(np.degrees(np.asarray(q)[..., 6]))
    if not np.isfinite(j).all() or np.any(j >= 55):
        raise Stop("J7 hard limit or invalid state")
    if np.any(j >= 50):
        raise Stop("J7 operating limit")


class Plant:
    def __init__(
        self,
        poses,
        stress,
        *,
        legacy=False,
        replay=False,
        debug=False,
        stock=False,
        visual=None,
        side="right",
        peg=2,
        twin=None,
    ):
        self.side = side
        self.peg_name = f"peg{peg}"
        self.t = twin or station(poses, stress.mu, stock=stock, visual=visual)
        self.gap_offset = -0.002 if stock else (OPEN[side] - 88) * 0.001
        self.kin = self.t.kinematics
        self.m, self.d = m, d = self.t.model, self.t.data
        self.stress, self.legacy, self.debug = stress, legacy, debug
        self.frames = [] if replay else None
        self.frame_commands = []
        self.mug_name = "teal" if "teal" in poses else "amber"
        self.tree, self.mug = d.body("tree"), d.body(self.mug_name)
        self.peg = m.geom(self.peg_name)
        self.fingers = pads(m, side)
        self.names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
        self.allowed = {
            frozenset(p)
            for p in [
                ("base", "desk_top"),
                (self.mug_name, "desk_top"),
                (self.mug_name, self.peg_name),
                (self.mug_name, "post"),
                *((self.mug_name, self.names[f]) for f in self.fingers),
            ]
        }
        if self.mug_name == "teal":
            self.allowed.remove(frozenset(("teal", "post")))
        self.tick = 0
        self.mug_geoms = np.flatnonzero(m.geom_bodyid == self.mug.id)
        self.begin_take()

    def begin_take(self):
        self.origin = self.tree.xpos.copy()
        self.start = self.d.time
        self.stats = {
            "cmd_deg": 0.0,
            "servo_deg": 0.0,
            "right_deg": 0.0,
            "left_deg": 0.0,
            "shift_mm": 0.0,
            "tree_deg": 0.0,
            "peg_hits": 0,
            "post_hits": 0,
            "rim_hits": 0,
            "handle_hits": 0,
            "unhang": False,
            "forbidden": "",
            "hang": False,
            "reset": False,
            "reason": "",
        }
        self.released = False
        self.reversed = False
        self.grasp = set()
        self.missing = 0
        self.on_peg = self.on_desk = False
        self.level = 0.0
        self.recording = False
        self.take = []
        self.last_contact = -1000

    def capture(self, rng):
        packets = []
        for template, body in ((MUG, self.mug), (TREE, self.tree)):
            truth = body.xpos + template @ body.xmat.reshape(3, 3).T
            packets.append({k: truth + rng.normal(0, 0.00025, truth.shape) for k in ROLES})
        return self.d.time, packets

    def gate_metrics(self, target):
        R = self.mug.xmat.reshape(3, 3)
        self.stats["true_gap_mm"] = 1000 * np.linalg.norm(
            self.mug.xpos + R @ CENTER - apply(target, CENTER)
        )
        self.stats["true_angle_deg"] = np.degrees(
            Rotation.from_matrix(target.rotation @ R.T).magnitude()
        )

    def execute(self, label, q, v, g, level, *, require_grip=False):
        s, d, m, t = self.stats, self.d, self.m, self.t
        load = self.level + (level - self.level) * np.sin(np.linspace(0, np.pi / 2, len(q))) ** 2
        off = biased(self.kin, q, self.stress, load, self.side)
        if self.reversed or (label == "retract" and not self.legacy):
            reverse = replace(self.stress, dx_mm=-self.stress.dx_mm, dy_mm=-self.stress.dy_mm)
            other = biased(self.kin, q, reverse, load, self.side)
            if not self.reversed:
                off += (other - off) * np.sin(np.linspace(0, np.pi / 2, len(q)))[:, None] ** 2
                self.reversed = True
            else:
                off = other
        tcp = d.body(f"xarm_{self.side}_hand_tcp")
        if label == "lift":
            initial = tcp.xmat.reshape(3, 3).T @ self.mug.xmat.reshape(3, 3)
            sliding = bool(self.stress.slip_deg)
            torque = 0.0
        servo = q + off
        if hasattr(self, "check_path"):
            self.check_path(label, servo)
        dv = np.gradient(off, axis=0) * HZ if len(q) > 1 else np.zeros_like(off)
        if not self.legacy:
            lo, hi = self.kin.joint_limits(self.side)
            for angles in (q, servo):
                check_wrist(angles)
                if not ((angles > lo) & (angles < hi)).all():
                    raise Stop(label + " joint limit")
        s["cmd_deg"] = max(s["cmd_deg"], np.degrees(abs(q[:, 6])).max())
        s["servo_deg"] = max(s["servo_deg"], np.degrees(abs(servo[:, 6])).max())
        left, right = (t._qpos_idx[k][6] for k in ("left", "right"))
        for i, target in enumerate(servo):
            t.command_side(self.side, target, g[i], dq_rad_s=v[i] + dv[i])
            for _ in range((self.tick + 1) * 1000 // HZ - self.tick * 1000 // HZ):
                if label == "lift" and sliding:
                    hand = tcp.xmat.reshape(3, 3)
                    rel = hand.T @ self.mug.xmat.reshape(3, 3) @ initial.T
                    slip = np.degrees(np.arctan2(rel[0, 2], rel[2, 2]))
                    # Remove the pulse before the target to allow for angular momentum.
                    # Always report measured residual slip separately.
                    if abs(slip) >= abs(self.stress.slip_deg) * 0.82:
                        sliding = False
                        torque = 0.0
                    elif i > len(q) * 0.1:
                        torque += np.sign(self.stress.slip_deg) * 0.00032
                    d.xfrc_applied[self.mug.id, 3:] = hand[:, 1] * torque
                mj.mj_step(m, d)
                if hasattr(self, "actual_q"):
                    self.actual_q.append(d.qpos[t._qpos_idx[self.side]].copy())
                j7_deg = float(np.degrees(d.qpos[right]))
                s["right_deg"] = max(s["right_deg"], abs(j7_deg))
                s["min_right_j7_deg"] = min(s.get("min_right_j7_deg", j7_deg), j7_deg)
                s["max_right_j7_deg"] = max(s.get("max_right_j7_deg", j7_deg), j7_deg)
                s["left_deg"] = max(s["left_deg"], abs(np.degrees(d.qpos[left])))
                s["tree_deg"] = max(
                    s["tree_deg"], np.degrees(np.arccos(np.clip(self.tree.xmat[8], -1, 1)))
                )
                s["shift_mm"] = max(
                    s["shift_mm"], np.linalg.norm(self.tree.xpos[:2] - self.origin[:2]) * 1000
                )
                if (
                    label == "release"
                    and s.get("before_release")
                    and not self.grasp
                    and g[i] >= 0.90
                ):
                    self.released = True
                self.grasp = set()
                self.on_desk = self.on_peg = False
                for contact, (a, b) in enumerate(d.contact.geom):
                    pair = frozenset((self.names[a], self.names[b]))
                    resting = (
                        pair == {"teal", "post"}
                        and self.released
                        and s.get("before_release")
                        and (
                            label in ("release", "retract", "exit", "verify", "ready", "rest")
                            or (
                                s["hang"]
                                and not s["unhang"]
                                and self.threaded()
                                and label
                                in {
                                    "settle",
                                    "exposure",
                                    "wait for swing",
                                    "pregrasp",
                                    "back out",
                                    "regrasp",
                                    "center grasp",
                                    "clamp",
                                    "unseat",
                                }
                            )
                        )
                    )
                    if pair not in self.allowed and not resting:
                        s["forbidden"] = s["forbidden"] or label + "/" + "/".join(sorted(pair))
                    if self.mug_name in pair:
                        if "post" in pair:
                            s["post_hits"] += 1
                        if self.peg_name in pair:
                            self.on_peg = True
                            self.last_contact = d.time
                            s["peg_hits"] += 1
                        if "desk_top" in pair:
                            self.on_desk = True
                        for f in (a, b):
                            if f in self.fingers:
                                self.grasp.add(self.fingers[f])
                                other = b if a == f else a
                                if other >= self.mug_geoms[-3]:
                                    s["handle_hits"] += 1
                                z = (
                                    d.contact.pos[contact] - self.mug.xpos
                                ) @ self.mug.xmat.reshape(3, 3)[:, 2]
                                if z > 0.101:
                                    s["rim_hits"] += 1
                                    s.setdefault("rim_stage", label)
                                if label in (
                                    "approach",
                                    "down",
                                    "standoff",
                                    "slide",
                                    "pregrasp",
                                    "regrasp",
                                ):
                                    s["forbidden"] = s["forbidden"] or label + "/early pad contact"
                if not self.legacy:
                    if max(s["right_deg"], s["left_deg"]) >= 50 or not np.isfinite(d.qpos).all():
                        raise Stop("feedback")
                    if s["rim_hits"] or s["handle_hits"]:
                        raise Stop(label + " rim or handle contact")
                    if (
                        s["forbidden"]
                        or s["shift_mm"] >= 2
                        or s["tree_deg"] >= (2 if self.released and self.mug_name == "teal" else 1)
                    ):
                        raise Stop(label + " collision or tree motion")
                    self.missing = self.missing + 1 if require_grip and len(self.grasp) < 2 else 0
                    if self.missing > 6:
                        raise Stop(label + " grasp lost")
            if self.frames is not None and self.tick % 5 == 0:
                self.frames.append((label, d.qpos.copy()))
                self.frame_commands.append(np.r_[q[i], g[i]])
            if self.recording:
                self.take.append((q[i], g[i], d.qpos.copy()))
            self.tick += 1
        if label == "lift":
            d.xfrc_applied[self.mug.id, 3:] = 0
            rel = tcp.xmat.reshape(3, 3).T @ self.mug.xmat.reshape(3, 3) @ initial.T
            s["slip_actual_deg"] = np.degrees(np.arctan2(rel[0, 2], rel[2, 2]))
        if label in ("close", "clamp"):
            s[label + "_N"] = np.mean(abs(d.actuator_force[t._act_finger[self.side]]))
            s[label + "_mm"] = 1000 * (sum(d.qpos[t._finger_qpos[self.side]]) + self.gap_offset)
        if label == "release":
            # A single pad brushed by a swinging cup cannot re-establish
            # a two-sided grip after verified separation at full opening.
            separated = not self.grasp or (
                self.released and len(self.grasp) == 1 and self.threaded()
            )
            self.released = bool(s.get("before_release") and separated and g[-1] >= 0.999)
        if label in ("lower", "seat"):
            s["before_release"] = self.on_peg
        if label == "carry":
            s["carry_tilt_deg"] = np.degrees(np.arccos(np.clip(self.mug.xmat[8], -1, 1)))
        self.level = level
        if self.debug:
            print(
                label,
                self.tick,
                "mug",
                ((self.mug.xpos - [0, 0, DESK]) * 1000).round(2),
                Rotation.from_matrix(self.mug.xmat.reshape(3, 3))
                .as_euler("xyz", degrees=True)
                .round(2),
                "grip",
                len(self.grasp),
                "peg",
                self.on_peg,
                "desk",
                self.on_desk,
                "shift",
                round(s["shift_mm"], 3),
                s["forbidden"],
            )

    def threaded(self):
        R = self.mug.xmat.reshape(3, 3)
        p = (self.peg_position() - self.mug.xpos) @ R
        axis = self.d.geom_xmat[self.peg.id].reshape(3, 3)[:, 2] @ R
        if abs(axis[1]) < 0.2:
            return False
        u = -p[1] / axis[1]
        x, _, z = p + u * axis
        return bool(abs(u) < self.peg.size[1] and 0.0385 < x < 0.061 and 0.024 < z < 0.084)

    def supported(self):
        return bool(
            self.threaded()
            and not self.grasp
            and not self.on_desk
            and self.d.time - self.last_contact < 0.02
            and self.mug.xpos[2] > DESK + 0.03
        )

    def peg_position(self):
        return self.d.geom_xpos[self.peg.id]


def baseline(poses, stress, **kw):
    plant = Plant(poses, stress, legacy=True, **kw)
    s = plant.stats
    try:
        samples, ends = tabletop_motion(poses, "right", flow=True)
        start = 0
        for label, end in {**ends, "settle": len(samples) - 1}.items():
            level = (
                1.0 if label in ("lift", "carry", "thread", "lower", "release", "retreat") else 0.0
            )
            plant.execute(label, *map(np.array, zip(*samples[start : end + 1], strict=True)), level)
            start = end + 1
        s["hang"] = plant.supported()
        if not s["hang"]:
            s["reason"] = "lost support" if s["peg_hits"] else "miss"
        elif (
            s["forbidden"]
            or s["rim_hits"]
            or s["handle_hits"]
            or s["shift_mm"] >= 2
            or s["tree_deg"] >= 1
        ):
            s["reason"] = "collision or tree motion"
        elif max(s[k] for k in ("cmd_deg", "servo_deg", "right_deg", "left_deg")) >= 50:
            s["reason"] = "J7"
    except ValueError as exc:
        s["reason"] = str(exc)
    s["seconds"] = plant.d.time
    return plant
