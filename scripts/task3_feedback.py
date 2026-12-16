"""Stopped multiview measurements for the upright ribbed mug. Base mm above desk."""

import json

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from task3_register import BASE, BODY, HANDLE, POST, RIM, TIPS, View, rot, world

from openarm_runtime.control import depth_scene as ds
from openarm_runtime.control import hang as h
from openarm_runtime.control.cup_scene import require
from openarm_runtime.control.cup_vision import boundary, dist, fit
from openarm_runtime.control.multiview import preprocess, quorum, refine_contour


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def edge(rgb):
    g = cv2.GaussianBlur(rgb, (3, 3), 0.7)
    e = cv2.Canny(g, 19, 44)
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, 5)


def pose(xyz, r):
    return h.PoseSE3(np.array(xyz) * 0.001 + [0, 0, ds.DESK], r)


def base(x):
    return (x.position - [0, 0, ds.DESK]) * 1000


def inconsistent_jump(previous, primary, alternate):
    """Compare movement of both cylinder centers in mm, independent of yaw."""

    def drift(obj):
        delta = base(obj) - base(previous)
        rim = delta + 104 * (obj.rotation[:, 2] - previous.rotation[:, 2])
        return max(np.linalg.norm(delta), np.linalg.norm(rim))

    return drift(primary) < 6 and drift(alternate) > 10


def chart(held, tree):
    normal = tree.rotation @ h.AXIS
    tip = h.apply(tree, h.TIP)
    d = (h.apply(held, h.CENTER) - tip) * 1000
    along = d @ normal
    radial = np.linalg.norm(d - along * normal)
    angle = np.degrees(np.arccos(np.clip(normal @ held.rotation[:, 1], -1, 1)))
    return np.array([along, radial, angle])


def aligned(m):
    along, radial, angle = m
    return bool(np.isfinite(m).all() and abs(along + 42) <= 5 and radial <= 5.0 and angle <= 6.5)


class Tracker:
    def __init__(self, path):
        cv2.setNumThreads(1)
        info = json.loads((path / "scene.json").read_text())
        tree = info["tree_xy_mm_yaw_deg"]
        mug = info["mug_xy_mm_yaw_deg"]
        self.origin = pose([*mug[:2], 0], rot(mug[2]))
        self.tree = pose([*tree[:2], 0], rot(tree[2]))
        frames = ds.capture_rs_scene(path / "parked")
        marks = json.loads((path / "landmarks.json").read_text())
        spec = json.loads((ds.ROOT / "mujoco/rig_spec.json").read_text())["local_cameras"]
        self.views = {}
        self.offset = {}
        self.ref = {}
        self.points = {}
        for i, k in enumerate(ds.ROLES):
            v = self.views[k] = View(i, frames[k], spec, marks[k])
            ref = self.ref[k] = cv2.imread(str(path / f"after_{k}.png"))[:, :, ::-1].copy()
            self.points[k] = {}
            for name, pts in [
                ("tree", world(np.vstack([POST, TIPS, BASE]), tree)),
                ("mug", world(np.vstack([BODY, HANDLE]), mug)),
                ("base", world(BASE, tree)),
            ]:
                mask = np.zeros((480, 640), np.uint8)
                cv2.fillConvexPoly(mask, cv2.convexHull(v.project(pts).astype(np.int32)), 255)
                self.points[k][name] = cv2.goodFeaturesToTrack(gray(ref), 80, 0.009, 5, mask=mask)
            pts = np.vstack([boundary(v.project(world(BODY, mug))), v.project(world(RIM, mug))])
            ed = edge(ref)
            r = fit(lambda x, ed=ed, pts=pts: dist(ed, pts + x), np.zeros(2), 1.4)
            self.offset[k] = r.x
            require(np.linalg.norm(r.x) < 8, "Invalid camera alignment")

        self._peg_points()

    def _peg_points(self):
        # Track real corners close to each projected tip. Fitting displacements
        # cancels the fixed camera-to-base registration bias.
        self.pegs = {}
        for k, v in self.views.items():
            if k not in self.ref:
                continue
            uv = v.project(TIPS @ self.tree.rotation.T + base(self.tree))
            mask = np.zeros(self.ref[k].shape[:2], np.uint8)
            for u in uv:
                cv2.circle(mask, tuple(np.rint(u).astype(int)), 12, 255, -1)
            corners = cv2.goodFeaturesToTrack(gray(self.ref[k]), 96, 0.008, 3, mask=mask)
            if corners is not None:
                ids = np.linalg.norm(corners - uv[None], axis=2).argmin(1)
                self.pegs[k] = (corners, ids)

    def set_parked_reference(self, frames):
        """Track base corners from this parked exposure, never a moving-arm frame."""
        self.ref = frames
        self._peg_points()
        points = BASE @ self.tree.rotation.T + base(self.tree)
        for k, view in self.views.items():
            if k not in frames:
                continue
            mask = np.zeros(frames[k].shape[:2], np.uint8)
            uv = view.project(points).astype(np.int32)
            cv2.fillConvexPoly(mask, cv2.convexHull(uv), 255)
            corners = cv2.goodFeaturesToTrack(gray(frames[k]), 80, 0.009, 5, mask=mask)
            if corners is None:
                corners = np.empty((0, 1, 2), np.float32)
            self.points[k]["base"] = corners

    def flow(self, images, kind):
        out = {}
        for k in self.views:
            x = self.points[k][kind]
            if x is None or len(x) < 8 or k not in images or k not in self.ref:
                continue
            if kind == "tree":
                x = np.concatenate((x, self.points[k]["base"]))
            # Only test for small shifts here. Coarse pyramid levels mix the arm
            # in the background into the translucent cup and the thin post.
            before, now = gray(self.ref[k]), gray(images[k])
            kw = {"winSize": (13, 13), "maxLevel": 0}
            y, ok, err = cv2.calcOpticalFlowPyrLK(before, now, x, None, **kw)
            back, valid, _ = cv2.calcOpticalFlowPyrLK(now, before, y, None, **kw)
            mask = (ok == 1) & (valid == 1) & (err < 12) & (np.linalg.norm(back - x, axis=2) < 0.7)
            u = (y - x)[mask]
            if len(u) < 8:
                continue

            out[k] = np.median(u, axis=0)
        require(len(out) >= 3, "insufficient visible views")
        return out

    def match(self, images):
        for kind in ("mug", "base", "tree"):
            delta = np.array(list(self.flow(images, kind).values()))
            print(kind, "5-view drift px", delta.round(2).tolist(), flush=True)
            require(np.max(np.linalg.norm(delta, axis=1)) < 1.8, "parked scene changed")

    def stand(self, images):
        flow = self.flow(images, "base")
        t = base(self.tree)
        points = np.vstack((np.zeros((1, 3)), TIPS)) @ self.tree.rotation.T

        def base_error(x):
            return np.concatenate(
                [
                    self.views[k].project((t + np.r_[x, 0])[None])[0]
                    - self.views[k].project(t[None])[0]
                    - u
                    for k, u in flow.items()
                ]
            )

        shift_xy = least_squares(base_error, np.zeros(2), loss="soft_l1", f_scale=0.5).x
        tracks = {}
        for k in self.pegs:
            if k not in images:
                continue
            x, ids = self.pegs[k]
            a, b = gray(self.ref[k]), gray(images[k])
            kw = {"winSize": (19, 19), "maxLevel": 2}
            y, ok, err = cv2.calcOpticalFlowPyrLK(a, b, x, None, **kw)
            back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, y, None, **kw)
            good = (
                (ok == 1) & (valid == 1) & (err < 15) & (np.linalg.norm(back - x, axis=2) < 0.7)
            ).ravel()
            labels = np.unique(ids[good])
            shifts = [np.median((y - x)[good & (ids == i), 0], axis=0) for i in labels]
            # Recover tips beyond the small-flow basin by matching a local
            # patch. Reject broad/weak matches before the joint projection fit.
            patches = dict(zip(labels, shifts, strict=True))
            for idx, (u, v) in enumerate(
                np.rint(self.views[k].project(points[1:] + t)).astype(int)
            ):
                if not (36 < u < a.shape[1] - 36 and 36 < v < a.shape[0] - 36):
                    continue
                scores = cv2.matchTemplate(
                    b[v - 35 : v + 36, u - 35 : u + 36],
                    a[v - 11 : v + 12, u - 11 : u + 12],
                    cv2.TM_CCOEFF_NORMED,
                )
                _, val, _, loc = cv2.minMaxLoc(scores)
                if val > 0.82:
                    shift = np.subtract(loc, [24, 24])
                    if idx not in patches or np.linalg.norm(patches[idx] - shift) > 2:
                        patches[idx] = shift
            if not patches and k not in flow:
                continue
            ids = np.array(list(patches), dtype=int) + 1
            shifts = list(patches.values())
            if k in flow:
                ids = np.r_[np.zeros(4, dtype=int), ids]
                shifts = [flow[k]] * 4 + shifts
            xyz = points[ids]
            tracks[k] = (xyz, self.views[k].project(xyz + t) + np.vstack(shifts))

        def errors(q, k):
            xyz, uv = tracks[k]
            return self.views[k].project(xyz @ rot(q[2]).T + t + [q[0], q[1], 0]) - uv

        def support(angle):
            q = np.r_[shift_xy, angle]
            return sum(np.maximum(0, 1 - (errors(q, k) ** 2).sum(1) / 9).sum() for k in tracks)

        yaw = max(range(-24, 25, 2), key=support)
        guess = np.r_[shift_xy, yaw]
        for _ in range(3):
            require(len(tracks) >= 3, "insufficient constrained tree views")
            r = least_squares(
                lambda q, keys=tuple(tracks): np.vstack([errors(q, k) for k in keys]).ravel(),
                guess,
                loss="cauchy",
                f_scale=1.2,
            )
            guess = r.x
            survivors = {}
            for k, (xyz, uv) in tracks.items():
                keep = np.linalg.norm(errors(r.x, k), axis=1) < 2.2
                if keep.any():
                    survivors[k] = (xyz[keep], uv[keep])
            if sum(len(v[0]) for v in survivors.values()) == sum(
                len(v[0]) for v in tracks.values()
            ):
                break
            tracks = survivors
        heights = np.unique(np.vstack([v[0] for v in tracks.values()])[:, 2]) if tracks else []
        require(
            len(tracks) >= 3
            and np.count_nonzero(heights) >= 2
            and r.success
            and np.linalg.cond(r.jac) < 30,
            "stand motion unresolved",
        )
        return pose(t + np.r_[r.x[:2], 0], rot(r.x[2]) @ self.tree.rotation)

    def measure(self, images, start, seeds, *, label):
        maps = quorum(
            {k: v for k, v in preprocess(images, edge, self.views).items() if np.ptp(v) > 0}
        )
        ref = base(start)

        def decode(q):
            return ref + q[:3], Rotation.from_rotvec(np.radians(q[3:])).as_matrix() @ start.rotation

        def objective(q):
            loc, R = decode(q)
            points = np.vstack([BODY, HANDLE]) @ R.T + loc
            rows = []
            for k, v in self.views.items():
                if k not in maps:
                    continue
                uv = v.project(points) + self.offset[k]
                contour = boundary(uv[:192])
                handle = uv[192:]
                # Fit crossbars and vertical segment on both sides of the opening.
                bars = (
                    handle[:-1, None, :]
                    + np.diff(handle, axis=0)[:, None, :] * np.linspace(0, 1, 10)[None, :, None]
                ).reshape(-1, 2)
                rows.append(dist(maps[k], np.vstack([contour, uv[:96:2], bars])))
            return np.array(rows)

        bars = (
            HANDLE[:-1, None]
            + np.diff(HANDLE, axis=0)[:, None] * np.linspace(0, 1, 10)[None, :, None]
        )
        vertices = np.vstack([BODY, bars.reshape(-1, 3)]) @ start.rotation.T
        candidates = []
        for seed in seeds:
            q0 = np.array([0.0, 0.0, seed, 0.0, 0.0, 0.0]) if np.isscalar(seed) else seed
            q = refine_contour(q0, vertices, ref, maps, self.views, self.offset, len(RIM))
            a, b = decode(q)
            e = objective(q)
            score = np.mean(np.minimum(e, 4))
            if label == "lift":
                # During a vertical lift, score translation of the pinch point
                # rather than the bottom of a possibly rotating mug.
                shift = a + b[:, 2] * 48 - ref
                score += 0.025 * np.linalg.norm(shift[:2])
            candidates.append(
                (score, pose(a, b), np.median(e[:, :148], 1), np.median(e[:, 148:], 1))
            )
        candidates.sort(key=lambda c: c[0])
        score, obj, med, bar = candidates[0]
        self.ambiguous = any(
            s - score < 0.06
            and (
                np.linalg.norm(base(x) - base(obj)) > 6
                or Rotation.from_matrix(x.rotation @ obj.rotation.T).magnitude() > np.radians(6)
            )
            for s, x, _, _ in candidates[1:]
        )
        tilt = np.degrees(np.arccos(np.clip(obj.rotation[2, 2], -1, 1)))
        print(
            label,
            "five-view candidates [score,xyz mm,rot deg]",
            [
                (
                    round(float(s), 3),
                    base(x).round(2).tolist(),
                    Rotation.from_matrix(x.rotation)
                    .as_euler("xyz", degrees=True)
                    .round(2)
                    .tolist(),
                )
                for s, x, _, _ in candidates
            ],
            "edge px",
            med.round(2),
            bar.round(2),
            flush=True,
        )
        require(
            np.isfinite([score, tilt, *med, *bar]).all()
            and np.median(med) < 2
            and np.sum(med < 2.5) >= 3,
            "body fit",
        )
        self.inliers = int(np.sum(med < 2.5))
        scales = [
            ((base(obj) - self.views[k].origin) @ self.views[k].r)[2] / self.views[k].k[0, 0]
            for k in maps
        ]
        self.fit_error_mm = float(np.median(med * scales))
        return obj, tilt, med, bar

    def lift(self, images, yaw):
        # A cup can rotate about the pinch line even at constant encoder width.
        # Seed the base displacement induced by rotation, not just vertical motion.
        axis = self.origin.rotation @ rot(yaw)[:, 1]
        pivot = np.array([0.0, 0.0, 48.0])
        seeds = [25, 0]
        for degrees in (9, 19, -9):
            rv = axis * degrees
            offset = pivot - Rotation.from_rotvec(np.deg2rad(rv)).apply(pivot)
            seeds.append(np.r_[np.add(offset, [0, 0, 24]), rv])
        return self.measure(images, self.origin, seeds, label="lift")[:2]

    def wrist(self, closed, images):
        a, b = [gray(x["wrist_right"])[130:430, 160:485] for x in [closed, images]]
        require(a.std() > 8 and b.std() > 8, "wrist occluded")
        return float(cv2.matchTemplate(b, a[35:-35, 35:-35], cv2.TM_CCOEFF_NORMED).max())

    def settled(self, previous, current, mug):
        """Compare actual image motion during a stationary hold across the six views."""
        motion = {}
        for k in (*self.views, "wrist_right"):
            if k not in previous or k not in current:
                continue
            a, b = gray(previous[k]), gray(current[k])
            mask = np.zeros_like(a)
            if k == "wrist_right":
                mask[140:395, 185:460] = 255
            else:
                uv = self.views[k].project(BODY @ mug.rotation.T + base(mug)) + self.offset[k]
                cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 255)
            x = cv2.goodFeaturesToTrack(a, 100, 0.008, 4, mask=mask)
            if x is None or len(x) < 8:
                continue
            y, ok, err = cv2.calcOpticalFlowPyrLK(a, b, x, None, winSize=(13, 13), maxLevel=1)
            valid = (ok == 1) & (err < 12)
            if valid.mean() < 0.8:
                continue
            motion[k] = float(np.percentile(np.linalg.norm((y - x)[valid], axis=1), 90))
        print("hold optical flow p90 px", motion, flush=True)
        return len(self.views.keys() & motion.keys()) >= 3 and all(
            v < (2 if k == "wrist_right" else 1) for k, v in motion.items()
        )

    def overlay(self, images, obj, tree, path, caption):
        panels = []
        for k in (*self.views, "wrist_right"):
            im = images[k][:, :, ::-1].copy()
            if k in self.views:
                v = self.views[k]

                def draw(pts, color, closed=False, im=im):
                    cv2.polylines(
                        im, [np.rint(pts).astype(np.int32)], closed, color, 1, cv2.LINE_AA
                    )

                uv = (
                    v.project(np.vstack([BODY, HANDLE]) @ obj.rotation.T + base(obj))
                    + self.offset[k]
                )
                draw(boundary(uv[:192]), (224, 255, 40), True)
                draw(uv[192:], (224, 255, 40), True)
                draw(
                    v.project(
                        (h.TIP + np.array([[-0.050], [0], [0.060]]) * h.AXIS)
                        @ tree.rotation.T
                        * 1000
                        + base(tree)
                    ),
                    (0, 255, 255),
                )
                for pt, c in [
                    (h.apply(tree, h.TIP), (0, 218, 255)),
                    (h.apply(obj, h.CENTER), (255, 60, 255)),
                ]:
                    xy = v.project((pt - [0, 0, ds.DESK])[None] * 1000)[0]
                    cv2.circle(im, tuple(np.rint(xy).astype(int)), 4, c, 2)
            cv2.rectangle(im, (0, 0), (639, 28), (25, 18, 12), -1)
            cv2.putText(im, k + "   " + caption, (8, 20), 0, 0.49, (255, 246, 210), 1, cv2.LINE_AA)
            panels.append(im)
        require(
            cv2.imwrite(
                str(path), np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]), [1, 96]
            ),
            "overlay",
        )


def desk_fit(tracker, images, seed):
    """Fast upright registration in the small landing region of a known reset."""
    maps = quorum(
        {k: v for k, v in preprocess(images, edge, tracker.views).items() if np.ptp(v) > 0}
    )

    def features(q):
        points = world(np.vstack([BODY, HANDLE]), q)
        rows = []
        for k, v in tracker.views.items():
            if k not in maps:
                continue
            uv = v.project(points) + tracker.offset[k]
            lines = uv[192:]
            bars = (
                lines[:-1, None, :]
                + np.diff(lines, axis=0)[:, None, :] * np.linspace(0, 1, 16)[None, :, None]
            )
            rows.append(
                dist(maps[k], np.vstack([boundary(uv[:192]), uv[:96], bars.reshape(-1, 2)]))
            )
        return np.array(rows)

    # Fit the rotationally symmetric body independently of the handle.
    # Evaluate all centre hypotheses together, including the two full rings.
    def centre_score(centres):
        points = BODY[::4] + np.column_stack((centres, np.zeros(len(centres))))[:, None, :]
        scores = []
        for k, im in maps.items():
            uv = tracker.views[k].project(points.reshape(-1, 3)) + tracker.offset[k]
            scores.append(np.minimum(dist(im, uv), 5).reshape(len(centres), -1).mean(1))
        return np.mean(scores, axis=0)

    centre = np.asarray(seed[:2], float)
    for step, n in [(10, 6), (2, 4), (0.5, 3)]:
        grid = np.arange(-n, n + 1) * step
        centres = centre + np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        centre = centres[centre_score(centres).argmin()]

    # Project the two visible edges (10 mm either side from RGB calibration). A centreline alone can
    # lock onto either edge, particularly with a head-on view of the handle.
    def scores(angles):
        rotations = Rotation.from_euler("z", angles[:, None], degrees=True).as_matrix()
        sides = HANDLE[None, :, :] + np.array([[0, -10, 0], [0, 10, 0]])[:, None, :]
        pts = sides.reshape(-1, 3) @ rotations.transpose(0, 2, 1) + np.r_[centre, 0]
        rows = []
        for k, im in maps.items():
            uv = (tracker.views[k].project(pts.reshape(-1, 3)) + tracker.offset[k]).reshape(
                len(angles), 2, 8, 2
            )
            bars = (
                uv[:, :, :-1, None]
                + np.diff(uv, axis=2)[:, :, :, None]
                * np.linspace(0, 1, 12)[None, None, None, :, None]
            )
            e = dist(im, bars.reshape(-1, 2)).reshape(len(angles), -1)
            rows.append(np.minimum(e, 5).mean(1))
        return np.mean(rows, axis=0)

    angles = np.arange(-180.0, 180.0, 4.0)
    costs = scores(angles)
    minima = np.flatnonzero((costs <= np.roll(costs, 1)) & (costs <= np.roll(costs, -1)))
    starts = angles[minima[np.argsort(costs[minima])[:5]]]
    fine = (starts[:, None] + np.arange(-4, 4.1, 0.5)).ravel()
    yaw = fine[scores(fine).argmin()]
    q = np.r_[centre, (yaw + 180) % 360 - 180]
    e = features(q)
    med = np.median(e[:, :196], axis=1)
    print("desk fit", q, "errors px", med, "handle", np.median(e[:, 196:], axis=1), flush=True)
    require(
        np.sum(med < 2.5) >= 3
        and np.median(med) < 1.8
        and np.sum(np.median(e[:, 196:], axis=1) < 4) >= 3,
        "desk fit",
    )
    return q


def supported_rings(errors):
    """Require both projected ends of the mug in the same three views."""
    return sum(np.all((e < 3).mean(axis=1) >= 0.65) for e in errors) >= 3


def verify_hanging_body(tracker, images, obj):
    # A mug tipped against the stand can match the peg and handle edges
    # while the entire projected bottom falls outside the real mug.
    points = BODY @ obj.rotation.T + base(obj)
    errors = [
        dist(edge(images[k]), view.project(points) + tracker.offset[k]).reshape(2, -1)
        for k, view in tracker.views.items()
        if k in images
    ]
    require(supported_rings(errors), "hanging mug rim/base mismatch")
    return obj


def hanging_fit(tracker, images, tree):
    """Initialise from the gravity-settled Run 10 rim and two alternate swing positions."""
    seed = pose(
        np.add(base(tree), [36, -65, 64]),
        Rotation.from_euler("xyz", [-11, -53, 15], degrees=True).as_matrix(),
    )
    seeds = [
        0,
        np.array([2, 11, 3, 3, 0, 0.0]),
        np.array([3, 21, 4, 3, 0, 5.0]),
        np.array([0, -3, 0, 0, 0, -5.0]),
    ]
    obj, tilt, _, _ = tracker.measure(images, seed, seeds, label="hanging")
    p = (h.apply(tree, h.TIP) - obj.position) @ obj.rotation
    axis = tree.rotation @ h.AXIS @ obj.rotation
    require(axis[1] > 0.7 and 35 < tilt < 70, "unexpected hanging orientation")
    along = -p[1] / axis[1]
    x, _, z = p + axis * along
    print("hanging intersection mm", np.round(np.array([along, x, z]) * 1000, 2), flush=True)
    require(
        0.002 < along < 0.046 and 0.036 < x < 0.069 and 0.061 < z < 0.093, "missing peg support"
    )
    return verify_hanging_body(tracker, images, obj)


def reviewed_hang(tracker, images, tree, reference):
    """Reacquire a visually confirmed low resting pose near the post.

    Require the recorded appearance and a fresh five-view geometric fit.
    A desk scene or another swing position must use the normal solver.
    """
    from scipy.spatial.transform import Rotation

    if reference is None:
        return hanging_fit(tracker, images, tree)
    matches = []
    for xyz, angles, frames in reference:
        seed = pose(xyz, Rotation.from_euler("xyz", angles, degrees=True).as_matrix())
        scores = []
        for k, view in tracker.views.items():
            if k not in frames or k not in images:
                continue
            center = base(seed) + seed.rotation[:, 2] * 52
            x, y = np.rint(view.project(center[None])[0] + tracker.offset[k]).astype(int)
            region = np.s_[y - 62 : y + 62, x - 51 : x + 51]
            a, b = (gray(src[k])[region] for src in (frames, images))
            scores.append(float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]))
        if len(scores) >= 3:
            matches.append((np.median(scores), seed, scores))
    require(matches, "insufficient views")
    score, seed, scores = max(matches, key=lambda match: match[0])
    print("reviewed pose correlation", np.round(scores, 3), flush=True)
    if score <= 0.90:
        return hanging_fit(tracker, images, tree)
    obj, _, _, _ = tracker.measure(images, seed, [0, [0, 0, 4, 0, 0, 0]], label="settled")
    angle = np.degrees(Rotation.from_matrix(obj.rotation @ seed.rotation.T).magnitude())
    require(np.linalg.norm(base(obj) - base(seed)) < 5 and angle < 6, "resting pose changed")
    return verify_hanging_body(tracker, images, obj)
