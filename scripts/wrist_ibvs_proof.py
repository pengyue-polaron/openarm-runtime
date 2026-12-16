"""Station 0 guarded hover proof. Running this file directly previews paths only."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from wrist_survey import make_board, poses

from openarm_runtime.camera_ipc import RawCameraBridgeClient
from openarm_runtime.configuration import load_system_config
from openarm_runtime.control.openarm_model import PoseSE3
from openarm_runtime.control.skill_client import SkillClient
from openarm_runtime.control.skill_server import build_skill_service
from openarm_runtime.control.wrist_ibvs import (
    HoverIBVSController,
    LocalJacobianCalibrator,
    ServoAbort,
    fresh,
)

CENTER = np.array([0.242, -0.110, 0.424])
SHIFTS = np.array([[0.015, -0.012], [-0.014, 0.014]])
SPEED = 0.45


def save(path, data):
    raw = json.dumps(data, allow_nan=False, indent=2, default=lambda x: x.tolist())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(raw + "\n")
    tmp.replace(path)


class PathCheck:
    def __init__(self, service):
        self.s = service
        self.kin = service.kinematics
        self.station = next(poses(CENTER))
        tr, _ = service.plan_move_eef(self.station)
        self.validate(tr)
        self.seed = tr.samples[-1].q_right.copy()

    def goal(self, offset):
        # Hold wrist attitude and resolve sub-mm commands on the same IK branch.
        xyz = CENTER + np.r_[offset, 0.0]
        if not np.linalg.norm(offset) <= 0.030:
            raise ServoAbort("Outside local hover area")
        target = PoseSE3.from_pos_quat(xyz, self.station["quat_wxyz"])
        r = self.kin.solve_ik_dls(
            "right",
            target,
            q_init=self.seed,
            nullspace_gain=0,
            pos_tol_m=1e-6,
            rot_tol_rad=1e-5,
            restarts=0,
        )
        if not r.success or np.max(abs(r.q_rad - self.seed)) > 0.25:
            raise ServoAbort("Local IK failed or changed branch")
        return r.q_rad

    def validate(self, tr, planner="direct"):
        if not tr.success or tr.planner_used != planner or not tr.samples:
            raise ServoAbort(str(tr.to_summary_dict()))
        q = np.array([x.q_right for x in tr.samples])
        z = min(self.kin.forward_kinematics("right", v).position[2] for v in q)
        j7 = np.degrees(q[:, 6]).min()
        if not np.isfinite(q).all() or not z >= 0.400 or not j7 >= -45:
            raise ServoAbort(f"Path limits {z=} {j7=}")
        return {"min_z_m": z, "min_j7_deg": j7, "samples": len(q), "duration_s": tr.duration_s}

    def plan(self, left, right, goal):
        tr = self.s.planner.plan_joint_move(
            "right", left, right, goal, speed_scale=SPEED, use_rrt=False
        )
        return self.validate(tr)

    def ready(self, left, right):
        return self.validate(
            self.s.planner.plan_calibrated_homing(left, right, speed_scale=SPEED),
            "calibrated_homing",
        )

    def preview(self):
        left = self.kin.ready_rad["left"]
        right = self.kin.ready_rad["right"]
        zero = np.zeros(2)
        waypoints = [zero]
        for shift in SHIFTS:
            waypoints.append(shift)
            for probe in LocalJacobianCalibrator().probe_offsets():
                waypoints.extend([shift + probe, shift])
            waypoints.extend(shift * a for a in [0.75, 0.5, 0.25, 0.08, 0])
        checks = []
        for offset in waypoints:
            goal = self.goal(offset)
            checks.append(self.plan(left, right, goal))
            right = goal
        checks.append(self.ready(left, right))
        print(
            "Preview",
            len(checks),
            "direct/Ready paths",
            sum(c["samples"] for c in checks),
            "samples  z_min",
            min(c["min_z_m"] for c in checks),
            "J7_min",
            min(c["min_j7_deg"] for c in checks),
            flush=True,
        )
        return checks


class Board:
    def __init__(self, intr):
        self.K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1.0]])
        self.D = np.array(intr["coeffs"], float)
        cp = cv2.aruco.CharucoParameters()
        cp.cameraMatrix = np.array([[3, 0, 1], [0, 3, 1], [0, 0, 1]]) @ self.K
        cp.distCoeffs = self.D
        board = make_board(preset="dfoptix_12x9")
        self.det = cv2.aruco.CharucoDetector(board, cp)
        self.points = board.getChessboardCorners().astype(float)

    def measure(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        c, ids, *_ = self.det.detectBoard(
            cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        )
        if ids is None or len(ids) < 20:
            raise ServoAbort(f"Detection abort: {0 if ids is None else len(ids)} corners")
        obj = self.points[ids.ravel()]
        px = (c[:, 0].astype(float) - 1) / 3
        hull = cv2.convexHull(obj[:, :2].astype("f"))
        if cv2.pointPolygonTest(hull, (0.09, 0.0675), False) < 0:
            raise ServoAbort("Board centre outside detected hull")
        ok, r, t = cv2.solvePnP(obj, px, self.K, self.D)
        if not ok or t[2, 0] <= 0:
            raise ServoAbort("PnP failed")
        fitted = cv2.projectPoints(obj, r, t, self.K, self.D)[0][:, 0]
        rms = np.sqrt(np.mean(np.sum((fitted - px) ** 2, axis=1)))
        if not rms < 0.8:
            raise ServoAbort(f"PnP reprojection {rms} px")
        # Homography centre is the servo signal. PnP is a separate metric.
        H, mask = cv2.findHomography(obj[:, :2], px, cv2.RANSAC, 1.5)
        if H is None or mask.sum() < 0.8 * len(ids):
            raise ServoAbort("Inconsistent board detection")
        u, v = cv2.perspectiveTransform(np.array([[[0.09, 0.0675]]]), H)[0, 0]
        R = cv2.Rodrigues(r)[0]
        return {
            "u": u,
            "v": v,
            "corners": len(ids),
            "pnp_rms_px": rms,
            "t_cam_board": t.ravel(),
            "center_cam_m": t.ravel() + R @ [0.09, 0.0675, 0],
            "rotvec": r.ravel(),
            "ids": ids.ravel(),
            "pixels": px,
        }


class Proof:
    def __init__(self, folder, client, bridge, board, path):
        self.d = folder
        self.client = client
        self.bridge = bridge
        self.board = board
        self.path = path
        self.start = time.monotonic()
        self.stamp = -1
        self.target = None
        self.rows = []
        self.actions = []
        self.origin = np.zeros(2)

    def state(self):
        st = self.client.state()
        if st["backend"] != "real" or st["contacts"]:
            raise ServoAbort("Unavailable or contact state")
        for side in ("right", "left"):
            arm = st[side]
            if not arm["tcp"]["position"][2] >= 0.4 or not arm["q_deg"][6] >= -45:
                raise ServoAbort(f"State outside limits {arm}")
        return st

    def move(self, offset, *, first=False):
        st = self.state()
        left, right = st["left"]["q_rad"], st["right"]["q_rad"]
        if first:
            if (
                max(
                    np.max(abs(self.path.kin.ready_rad[k] - st[k]["q_rad"]))
                    for k in ("left", "right")
                )
                > 0.05
            ):
                raise ServoAbort("Not at Ready")
        elif not np.max(abs(self.previous_q - right)) < 0.03:
            raise ServoAbort("Unexpected tracking drift")
        goal = self.path.goal(offset)
        check = self.path.plan(left, right, goal)
        if not first:
            # Planning can consume tens of milliseconds. Independently confirm
            # no feature motion or loss after planning, before dispatch.
            frame = self.bridge.capture(timeout_s=0.5)["wrist_right"]
            stamp = frame.metadata.monotonic_ns
            fresh(stamp, time.monotonic_ns(), self.stamp)
            guard = self.board.measure(frame.image)
            change = np.linalg.norm(np.subtract([guard["u"], guard["v"]], self.last_uv))
            if not change < 1.0:
                raise ServoAbort(f"Feature drift during planning {change:.3f} px")
            check.update(guard_ns=stamp, guard_drift_px=change)
            self.stamp = stamp
        self.actions.append(dict(xy_cmd=CENTER[:2] + offset, q_goal=goal, **check))
        save(self.d / "paths.json", self.actions)
        if not first:
            fresh(self.stamp, time.monotonic_ns(), -1)
        self.client.call("move_joints", side="right", q_rad=goal.tolist(), speed_scale=SPEED)
        self.previous_q = goal
        self.xy = CENTER[:2] + offset

    def observe(self, trial, phase, step=0):
        # Sample the settled endpoint. The final exposure drives control.
        barrier = time.monotonic_ns() + 450_000_000
        time.sleep(0.45)
        self.state()
        qs = []
        for _ in range(3):
            frame = self.bridge.capture(timeout_s=0.5)["wrist_right"]
            ts = frame.metadata.monotonic_ns
            fresh(ts, time.monotonic_ns(), self.stamp)
            self.stamp = ts
            pair = self.client.call("command_sample", target_ns=ts)
            skew = pair["right_state_ns"] - ts
            if abs(skew) > 30_000_000 or abs(pair["monotonic_ns"] - ts) > 30_000_000:
                raise ServoAbort(f"State or command sync {skew=} ns")
            q = np.asarray(pair["state_rad"][8:15])
            qs.append(q)
            z = self.path.kin.forward_kinematics("right", q).position[2]
            if not z >= 0.4 or not np.degrees(q[-1]) >= -45:
                raise ServoAbort(f"Telemetry outside limits {q=} {z=}")
        if ts < barrier or not np.max(np.ptp(qs, axis=0)) < 0.006:
            raise ServoAbort("No settled wrist sample")
        name = f"t{trial}_{phase}"
        if not cv2.imwrite(
            str(self.d / (name + ".png")),
            cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        ):
            raise ServoAbort("Frame write failed")
        row = {
            "name": name,
            "trial": trial,
            "phase": phase,
            "step": step,
            "xy_cmd": self.xy,
            "z_cmd": CENTER[2],
            "image_ns": ts,
            "state_ns": pair["right_state_ns"],
            "cmd_ns": pair["monotonic_ns"],
            "skew_ms": skew / 1e6,
            "q_cmd": pair["action_rad"][8:15],
            "q_measured": q,
            "z_fk_m": z,
            "j7_deg": np.degrees(q[-1]),
            "wall_time_s": time.time(),
            "elapsed_s": time.monotonic() - self.start,
        }
        save(self.d / (name + ".json"), row)
        r = self.board.measure(frame.image)
        uv = np.array([r["u"], r["v"]])
        if self.target is None:
            self.target = uv.copy()
        err = np.linalg.norm(uv - self.target)
        row.update(**r, reference_px=self.target, pixel_err=err, converged=bool(err < 1.5))
        self.rows.append(row)
        save(self.d / (name + ".json"), row)
        print(
            f"{name}  {len(r['ids'])} pts  uv {uv.round(3)}  error {err:.3f}px  PnP {r['pnp_rms_px']:.3f}px  skew {skew / 1e6:.2f}ms",
            flush=True,
        )
        fresh(ts, time.monotonic_ns(), -1)
        self.last_uv = uv.copy()
        return uv

    def trial(self, i, shift, mapping=None):
        self.move(shift)
        uv = self.observe(i, "before")
        if mapping is None:
            cal = LocalJacobianCalibrator()
            start = uv.copy()
            probes, returns = [], []
            for j, probe in enumerate(cal.probe_offsets(), 1):
                self.move(shift + probe)
                probes.append(self.observe(i, f"probe_{j}"))
                self.move(shift)
                uv = self.observe(i, f"return_{j}")
                drift = cal.check_return(start, uv)
                print(f"Return {j} drift {drift:.3f} px", flush=True)
                returns.append(uv)
            report = cal.return_report(start, returns)
            report.update(start_uv=start, probe_uv=np.array(probes), settle_s=0.45)
            save(self.d / "calibration.json", report)
            # Fit the common intercept from the balanced probes. The initial
            # approach is tested separately from the two directional slopes.
            mapping = cal.fit(probes)
            report.update(**vars(mapping), intercept_uv=np.mean(probes, axis=0))
            save(self.d / "calibration.json", report)
            print("J", mapping.J, "cond", mapping.condition, "fit RMS", mapping.rms_px, flush=True)
            save(self.d / "jacobian.json", vars(mapping))
        offset = shift.copy()
        loop = HoverIBVSController(self.target, mapping.J_inv)
        while True:
            delta = loop.step(uv, self.stamp, time.monotonic_ns())
            row = self.rows[-1]
            row.update(
                delta_xy_m=delta,
                travel_m=loop.travel_m,
                Jacobian=mapping.J,
                cond=mapping.condition,
                fit_rms=mapping.rms_px,
            )
            save(self.d / (row["name"] + ".json"), row)
            if loop.converged:
                break
            offset = offset + delta
            self.move(offset)
            uv = self.observe(i, f"step_{loop.iters}", loop.iters)
        self.annotate(mapping)
        print(f"Trial {i} converged after {loop.iters} steps", flush=True)
        return mapping

    def annotate(self, mapping):
        for row in self.rows:
            if "Jacobian" not in row:
                row.update(Jacobian=mapping.J, cond=mapping.condition, fit_rms=mapping.rms_px)
                save(self.d / (row["name"] + ".json"), row)

    def run(self):
        self.move(self.origin, first=True)
        self.observe(0, "reference")
        mapping = self.trial(1, SHIFTS[0])
        self.trial(2, SHIFTS[1], mapping)
        st = self.state()
        check = self.path.ready(st["left"]["q_rad"], st["right"]["q_rad"])
        self.client.call("go_ready", speed_scale=SPEED)
        end = self.state()
        save(self.d / "ready.json", {"path": check, "state": end})
        print("Ready", end["right"]["q_deg"], flush=True)


def run_proof(folder):
    if (folder / "paths.json").exists() or not (folder / "supervised").exists():
        raise ServoAbort("Expected new supervised proof directory")
    cv2.setNumThreads(3)
    intr = json.loads(
        (Path.home() / "scans/table_20261215/role_factory_calibration.json").read_text()
    )["wrist_right"]["color_intrinsics"]
    save(folder / "intrinsics.json", intr)
    board = Board(intr)
    config = load_system_config(Path("configs/system/openarm.toml"))
    service = build_skill_service("dryrun")
    try:
        paths = PathCheck(service)
        with RawCameraBridgeClient(config) as bridge:
            frame = bridge.capture(timeout_s=0.5)["wrist_right"]
            if frame.image.shape != (intr["height"], intr["width"], 3):
                raise ServoAbort("Camera dimensions")
            Proof(folder, SkillClient(url="http://127.0.0.1:8780"), bridge, board, paths).run()
    finally:
        service.close()


if __name__ == "__main__":
    srv = build_skill_service("dryrun")
    try:
        PathCheck(srv).preview()
    finally:
        srv.close()
