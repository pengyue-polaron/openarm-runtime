"""Finger STL envelopes against the two seated CAD handles at each commanded sample."""

from xml.etree import ElementTree as ET

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from . import depth_scene as d
from . import real2sim_runner as run
from . import refined_twin as rt


class Neighbors:
    def __init__(self, scene, index):
        root = ET.fromstring(run.scene_xml(scene))
        self.index = index
        self.scene = scene
        self.vertices = []
        for j, sign in enumerate((-1, 1), 1):
            v, _ = rt.finray_mesh(rt.STL, sign)
            v = v[ConvexHull(v).vertices]
            name = f"right_f{j}"
            ET.SubElement(
                root.find("asset"), "mesh", name=name, vertex=" ".join(map(str, v.ravel()))
            )
            g = root.find(f".//geom[@name='{name}']")
            g.attrib.pop("size")
            g.attrib.update(mesh=name, type="mesh", pos="0 0 0")
            self.vertices.append(v)
        self.twin = run.MuJoCoSimTwin(scene_xml=ET.tostring(root, encoding="unicode"))
        m = self.twin.model
        self.hand = [m.geom(name).id for name in ("right_f1", "right_f2", "right_hand_body")]
        self.objects = {
            t.color: int(m.body(f"tube{i}").geomadr[0]) + 2
            for i, t in enumerate(scene.tubes)
            if i != index
        }

    def set(self, s, loaded):
        # Sweep the outside of a loaded jaw at the nominal 28 mm square face,
        # in addition to checking the actual requested narrow opening.
        g = max(0.341, s.gripper_right) if loaded else s.gripper_right
        self.twin.set_bimanual_state(s.q_left, s.q_right, s.gripper_left, g)

    def check(self, samples, phase, loaded=True):
        m, data = self.twin.model, self.twin.data
        dist = dict.fromkeys(self.objects, np.inf)
        for s in samples:
            self.set(s, loaded)
            for key, target in self.objects.items():
                for geom in self.hand:
                    dist[key] = min(
                        dist[key], mj.mj_geomDistance(m, data, geom, target, 0.2, None) * 1000
                    )
        print("CAD mm", phase, {k: round(v, 3) for k, v in dist.items()}, flush=True)
        if min(dist.values()) <= 0:
            raise ValueError(f"Neighbor contact {phase}: {dist}")
        return dist

    def visibility(self, s, fitter):
        """Projected lower tube area outside the two finger hulls at low hover."""
        self.set(s, True)
        data = self.twin.data
        vertices = fitter.vertices
        tube = fitter.project(vertices[vertices[:, 2] <= 56.1] + fitter.hole + np.array([0, 0, 6]))
        jaws = []
        for j, v in enumerate(self.vertices):
            b = data.body("xarm_right_" + ("right", "left")[j] + "_finger")
            jaws.append(fitter.project(1000 * (v @ b.xmat.reshape(3, 3).T + b.xpos)))
        visible = {}
        for i, key in enumerate(d.ROLES):
            mask = np.zeros((480, 640), np.uint8)

            def draw(p, val, mask=mask, i=i):
                cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(p[i]).astype(np.int32)), val)

            draw(tube, 1)
            total = mask.sum()
            for jaw in jaws:
                draw(jaw, 0)
            visible[key] = round(float(mask.sum() / total), 3) if total else 0
        print("Projected cylinder visible fraction outside jaws", visible)
        if min(visible.values()) <= 0:
            raise ValueError("Hidden tube body")
        return visible
