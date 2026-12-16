"""Offline only: compliant contact patches and C2 fly-throughs."""

from functools import cache
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.linalg import solveh_banded
from scipy.sparse import diags

from .depth_scene import ROOT

HZ = 150
PATCHES = 3
TIP = 0.095744 - 0.015
STL = ROOT / "assets/openarm/finray_tpu_jaws/openarm_v1_finray_tpu_finger.stl"


def finray_mesh(stl, sign):
    """Map the print axes (length, depth, width) to the sliding finger frame."""
    triangles = np.fromfile(stl, offset=84, dtype="3f4,(3,3)f4,u2")["f1"]
    vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    x, y, z = vertices.T
    # The two print exports differ by a half turn about X. The narrow tip
    # lies against the flat face. Rotate depth AND width to preserve winding.
    face = 1 if y[x > x.max() - 5].mean() > (y.min() + y.max()) / 2 else -1
    depth = face * y
    verts = np.column_stack(
        (
            sign * face * (z - (z.min() + z.max()) / 2),
            sign * (depth.max() - depth - 7),
            x - x.max() + 1000 * TIP,
        )
    )
    return verts / 1000, faces


@cache
def contact_face(sign):
    """Use the flat portion of the mounted finger, not the rounded tip."""
    vertices, _ = finray_mesh(STL, sign)
    inward = sign * vertices[:, 1]
    face = vertices[np.isclose(inward, inward.min())].astype(float)
    return face[:, 2].min(), np.ptp(face[:, 2]), face[0, 1], np.ptp(face[:, 0]) / 2


def compliant(root, stiffness=3200):
    """Lumped normal compliance, not an identified TPU material law."""
    for side in ("right", "left"):
        for i, sign in enumerate((-1, 1), 1):
            name = f"{side}_f{i}"
            finger = root.find(f".//geom[@name='{name}']/..")
            pad = finger.find(f"geom[@name='{name}']")
            finger.remove(pad)
            finger.find("inertial").set("mass", "0.028")
            start, length, face_y, half_width = contact_face(sign)
            for j in range(PATCHES):
                z = start + (j + 0.5) * length / PATCHES
                part = ET.SubElement(finger, "body", name=f"{name}_pad{j}", gravcomp="1")
                ET.SubElement(
                    root.find("contact"),
                    "exclude",
                    body1=f"xarm_{side}_hand",
                    body2=part.get("name"),
                )
                ET.SubElement(
                    part,
                    "joint",
                    type="slide",
                    axis=f"0 {sign} 0",
                    stiffness=str(stiffness),
                    damping="6",
                    range="0 .006",
                    name=f"{name}_compression{j}",
                )
                attrs = dict(
                    pad.attrib,
                    name=f"{name}_{j}",
                    mass=".004",
                    pos=f"0 {face_y + sign * 0.005} {z}",
                    size=f"{half_width} .005 {length / PATCHES / 2 - 1e-6}",
                )
                ET.SubElement(part, "geom", attrs)
    return root


def pads(model, side):
    return {
        i: model.geom(i).name.split("_")[1]
        for i in range(model.ngeom)
        if model.geom(i).name.split("_")[:2] in ([side, "f1"], [side, "f2"])
    }


def smooth_stroke(q, v, seconds):
    """Penalize joint jerk on a fixed clock with clamped contact boundaries."""
    n = len(q)
    d = diags([-1.0, 3.0, -3.0, 1.0], np.arange(4), shape=(n - 3, n), format="csc")
    weight = (seconds * HZ) ** 6
    # Solve for offsets with the first/last three samples pinned. D^T D
    # has three off-diagonals, so this stays linear in trajectory length.
    free = d[:, 3:-3]
    cost = weight * (free.T @ free)
    bands = np.stack([np.pad(cost.diagonal(k), (0, k)) for k in range(4)])
    bands[0] += 1
    delta = np.zeros_like(q)
    delta[3:-3] = solveh_banded(bands, -weight * (free.T @ (d @ q)), lower=True)
    t = np.arange(n) / HZ
    q += delta
    v += CubicSpline(t, delta, bc_type="clamped")(t, 1)


def blend(q, v, ends, joins, *, flow=False):
    """Replace only the neighbourhood of each join, preserving endpoint q, dq, ddq."""
    q, v = np.array(q), np.array(v)
    a = np.gradient(v, axis=0) * HZ
    labels = list(ends)
    for label in joins:
        k = labels.index(label)
        mid = ends[label]
        prev = ends[labels[k - 1]] if k else 0
        nxt = ends[labels[k + 1]]
        radius = int((0.32 if label == "transfer" else 0.46) * min(mid - prev, nxt - mid))
        lft, rgt = mid - radius, mid + radius
        t = np.arange(lft, rgt + 1) / HZ
        curve = BPoly.from_derivatives([t[0], t[-1]], [[q[i], v[i], a[i]] for i in (lft, rgt)])
        q[lft : rgt + 1] = curve(t)
        v[lft : rgt + 1] = curve(t, 1)
    if flow:
        if "grasp" in ends:
            strokes = [(None, "grasp"), ("clamp", "place"), ("release", "ready")]
        elif "pour" in ends:
            strokes = [(None, "down"), ("close", "pour"), ("wait", "place"), ("release", "ready")]
        else:
            strokes = [(None, "down"), ("close", "lower"), ("release", "ready")]
        for start, stop in strokes:
            part = slice(ends.get(start, 0), ends[stop] + 1)
            smooth_stroke(q[part], v[part], 0.12 if start == "clamp" else 0.095)
    return q, v
