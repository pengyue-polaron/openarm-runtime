"""Task adapters for the persistent owner. Never send a simulation trace to hardware."""

import json
from dataclasses import replace

import numpy as np

from ..collection.campaign import Resample
from . import depth_scene as depth
from . import reciprocal as cups
from .agent_api import positions
from .cup_scene import require
from .layouts import Frame


class Driver:
    proposals = 16

    def __init__(self, agent, args):
        self.agent, self.args = agent, args
        self.rng = np.random.default_rng(26)

    def begin(self, n):
        self.agent.ready()
        self.out = self.agent.root / f"episode_{n:05}"
        self.out.mkdir()
        self.number = n


class Pour(Driver):
    task = "Pour beads from white into yellow and place the white cup upright."

    def __init__(self, agent, args):
        super().__init__(agent, args)
        self.hints = np.array(cups.INITIAL)
        self.size = args.bead_mm

    def observe(self, n):
        self.begin(n)
        self.w, self.y = positions(self.agent.observe_scene(*self.hints))

    def sample(self, proposal):
        try:
            self.dest, self.back = next(
                cups.layouts(26 + self.number * 101 + proposal, 1, measured=(self.w, self.y))
            )
        except (ValueError, StopIteration) as exc:
            raise Resample("No reachable pour") from exc

    def plan(self):
        cups.plan("left", self.w, self.y, self.dest)
        cups.plan("right", self.y, self.dest, self.back)

    def verify(self):
        try:
            for side, w, dest in [("left", self.w, self.dest), ("right", self.dest, self.back)]:
                cups.verify_half(side, w, self.y, dest, self.size, cache=self.agent.twins)
        except ValueError as exc:
            raise Resample(str(exc)) from exc

    def pick(self):
        self.agent.prepare("left")

    def execute(self, take):
        self.result = self.agent.pour_cup(
            "left", self.w, self.y, self.dest, out=self.out, record=take.record, bead_mm=self.size
        )
        self.w, self.y = np.array(self.result.pop("post"))
        return self.result

    def validate(self, result):
        p = result["peak"]
        require(
            np.linalg.norm(self.w - self.dest) < 8
            and result["shift_mm"] < 2
            and 106 <= p["tilt_deg"] <= 115
            and 18 <= p["clearance_mm"] <= 32
            and sum(v <= 2 for v in p["edge_px"]) >= 3,
            "Unconfirmed forward pour",
        )

    def reset(self):
        self.hints, peak = self.agent.return_beads(
            self.w, self.y, self.back, bead_mm=self.size, out=self.out / "reset"
        )
        require(peak["clearance_mm"] >= 10, "Reverse clearance")
        self.result["reset_peak"] = peak

    def relocalize(self):
        self.hints = positions(self.agent.observe_scene(*self.hints))
        return self.hints.tolist()


class Tube(Driver):
    task = "Extract the red tube, place it on the desk and insert it into its measured bore."

    def __init__(self, agent, args):
        from task1_steep import Campaign

        from .tube_factory import occupied

        super().__init__(agent, args)
        # Depth is read only from the supplied parked scan. RGB updates use the bridge.
        frames = depth.capture_rs_scene(args.scan)
        self.ref = {k: v[1] for k, v in frames.items()}
        self.c = Campaign(agent.scene.cfg, agent.root)
        self.c.cloud = depth.fuse(frames)
        self.c.scene = depth.reconstruct(self.c.cloud)
        occupied(self.c.scene)
        require(
            {t.color: t.hole for t in self.c.scene.tubes} == {"red": 1, "yellow": 2, "white": 3},
            "Unexpected rack",
        )
        self.c.desk_start = False
        self.c.cal = json.loads((args.scan / "role_factory_calibration.json").read_text())
        self.c.guard = self.guard

    def guard(self):
        require(not self.agent.stop_requested, "Stop requested")
        self.agent.feedback()
        self.agent.scene.health()

    def observe(self, n):
        from .route_a_vision import FastTubeFitter

        self.begin(n)
        s = self.c.scene
        self.before = self.agent.scene.capture()
        self.fit = FastTubeFitter(self.c.cal, s.holes[0] * 1000, None)
        dx, dy, angle = self.fit.rack_shift(s.rack, self.ref, self.before, se2=True)
        require(
            np.hypot(dx, dy) < 5 and abs(angle) < 0.05, "Relocalize rack from a fresh parked scan"
        )
        rack = replace(
            s.rack, x=s.rack.x + dx * 0.001, y=s.rack.y + dy * 0.001, yaw=s.rack.yaw + angle
        )
        holes = depth.hole_centers(rack)
        tubes = tuple(
            replace(
                t,
                pose=replace(
                    t.pose, x=holes[t.hole - 1, 0], y=holes[t.hole - 1, 1], yaw=t.pose.yaw + angle
                ),
            )
            for t in s.tubes
        )
        self.c.scene = replace(s, rack=rack, tubes=tubes)
        self.ref = self.before

    def sample(self, proposal):
        frame = Frame(self.c.scene.rack.xyz[:2], self.c.scene.rack.yaw)
        self.drop = frame.world(self.rng.uniform([-0.144, -0.002], [-0.125, 0.021]))

    def plan(self):
        try:
            self.c.first = self.c.plan_outbound("red", self.number, self.drop, self.before)
        except (ValueError, RuntimeError) as exc:
            raise Resample(str(exc)) from exc

    def verify(self):
        from task1_steep import update

        from . import hybrid

        req, ctrl = self.c.first
        estimated = depth.Pose(*np.subtract(self.drop, [0, 0.035]), yaw=np.radians(75))
        scene = update(ctrl.scene, req["index"], depth.Tube(estimated, "red"), np.zeros(2))
        try:
            hybrid.prepare(scene, "red", ctrl.fitter, self.c.cfg, ctrl.directory, self.guard)
        except ValueError as exc:
            raise Resample(str(exc)) from exc

    def transfer(self, pair):
        from .real2sim_runner import execute_transfer

        req, ctrl = pair
        ctrl.guard = self.guard
        ctrl.residuals = self.agent.residuals
        self.agent.stage = "transfer"
        try:
            execute_transfer(self.agent.client, req, alignment=ctrl)
        finally:
            self.agent.loaded = ctrl.loaded
        self.agent.stage = "ready"
        self.agent.ready()

    def pick(self):
        from task1_steep import photos, update

        self.transfer(self.c.first)
        req, ctrl = self.c.first
        refs = photos(self.c.cfg, self.out, "desk")
        delta = ctrl.fitter.rack_shift(ctrl.scene.rack, self.before, refs[1])
        require(np.linalg.norm(delta) < 2, "Rack shift on extraction")
        self.c.scene = update(
            ctrl.scene, req["index"], depth.Tube(depth.Pose(*ctrl.landing_xy), "red"), delta
        )
        self.insertion = self.c.inbound("red", self.number, refs)
        self.ref = refs[1]

    def execute(self, take):
        with take.record():
            self.transfer(self.insertion)
        return {"color": "red", "hole": 1}

    def validate(self, result):
        ctrl = self.insertion[1]
        require(ctrl.success and not ctrl.loaded, "Unconfirmed tube release")
        self.after = self.agent.scene.capture()
        self.shift = ctrl.fitter.rack_shift(self.c.scene.rack, self.ref, self.after)
        require(np.linalg.norm(self.shift) < 2, "Rack shifted")
        self.yaw = ctrl.fitter.seated_handle(self.after)[1]
        result["rack_shift_mm"] = self.shift.tolist()

    def reset(self):
        from task1_steep import update

        scene = self.c.scene
        t = depth.Tube(
            depth.Pose(*scene.holes[0, :2], depth.DESK + 0.006, np.deg2rad(self.yaw)), "red", 1
        )
        self.c.scene = update(scene, self.insertion[0]["index"], t, self.shift)
        self.ref = self.after

    def relocalize(self):
        self.fit.seated_handle(self.agent.scene.capture())
        return self.c.scene.rack.xyz.tolist()


class Mug(Driver):
    task = "Hang the teal mug on peg 2 of the wooden tree."

    def __init__(self, agent, args):
        from task3_feedback import Tracker
        from task3_live import SmoothSeries
        from task3_motion import poses

        super().__init__(agent, args)
        self.scene = poses(args.scan)
        self.tr = Tracker(args.scan)
        self.trial = SmoothSeries(agent, self.tr)
        self.trial.residuals = agent.residuals
        self.hint = self.scene["teal"].xyz[:2] * 1000

    def localize(self):
        from task3_feedback import desk_fit
        from task3_smooth import desk

        frames = self.agent.scene.capture()
        tree, _ = self.trial.tree(frames)
        self.scene["tree"] = depth.Pose(
            *tree.position[:2], yaw=np.arctan2(tree.rotation[1, 0], tree.rotation[0, 0])
        )
        xy = desk_fit(self.tr, frames, self.hint)
        self.scene["teal"] = desk(xy[:2], xy[2])
        return xy

    def observe(self, n):
        self.begin(n)
        self.trial.index = n
        self.trial.row = {}
        self.trial.images.clear()
        self.xy = self.localize()

    def sample(self, proposal):
        self.dest = replace(
            self.scene["teal"],
            x=self.xy[0] * 0.001 + self.rng.uniform(-0.012, 0.012),
            y=self.xy[1] * 0.001 + self.rng.uniform(-0.018, 0.018),
        )

    def plan(self):
        from task3_smooth import pickup

        self.route, self.paths = pickup(self.scene, split=True)

    def verify(self):
        from task3_smooth import clearance, preview

        from .hang import aperture

        clearance(self.paths)
        tree = self.route.tree()
        preview(self.route, aperture(tree, -0.042), tree)
        try:
            from task3_smooth import pickup

            clearance(pickup(dict(self.scene, teal=self.dest), split=True)[1])
        except (ValueError, RuntimeError) as exc:
            raise Resample(str(exc)) from exc

    def pick(self):
        self.agent.prepare("right")
        require(self.agent.calibrated["right"] >= 92, "Jaw opening")

    def execute(self, take):
        with take.record():
            try:
                self.trial.hang(self.route, self.paths)
            finally:
                if self.trial.history:
                    self.trial.unwind()
        return self.trial.row

    def validate(self, result):
        import time

        a, _ = self.trial.observe_hang("post")
        time.sleep(0.6)
        self.hanging, _ = self.trial.observe_hang("stable")
        require(np.linalg.norm(a.position - self.hanging.position) < 0.01, "Unsettled mug")
        result["hang"] = True

    def reset(self):
        from task3_smooth import reset_strokes

        strokes = reset_strokes(dict(self.scene, teal=self.dest), self.hanging)
        try:
            self.trial.remove(strokes)
        finally:
            if self.trial.history:
                self.trial.unwind()
        self.hint = self.dest.xyz[:2] * 1000

    def relocalize(self):
        return self.localize().tolist()
