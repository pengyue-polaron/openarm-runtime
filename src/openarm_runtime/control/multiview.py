"""Shared external-view quorum and parallel RGB preprocessing."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .depth_scene import ROLES

_POOL = ThreadPoolExecutor(5, thread_name_prefix="rgb-observer")


def quorum(items):
    if len(items) < 3:
        raise ValueError("Insufficient visible views (need three)")
    return items


def preprocess(images, extract, roles=ROLES):
    jobs = {
        k: _POOL.submit(extract, images[k]) for k in roles if k in images and images[k] is not None
    }
    out = {}
    for k, job in jobs.items():
        try:
            value = job.result()
        except (cv2.error, ValueError):
            continue
        if np.isfinite(value).all():
            out[k] = value
    return quorum(out)


def supports(fitter, images, centers, split):
    rows = np.full((len(ROLES), fitter.directions.shape[1]), np.nan)
    for i, role in enumerate(ROLES):
        if images.get(role) is None or role not in vars(fitter).get("calibrated", ROLES):
            continue
        try:
            rows[i] = fitter._support(role, images[role], centers[i], split_handle=split)
        except (ValueError, cv2.error):
            continue
    quorum(np.flatnonzero(np.isfinite(rows).all(1)))
    return rows


def contour_step(q, vertices, origin, maps, views, offsets, rim_count):
    """Analytic distance-field Jacobian with a fixed active hull for one GN step.

    The first two rings describe a cylinder. Additional vertices describe the
    handle. Interpolate hull edges so the long walls have comparable weight.
    """
    rot, jr = cv2.Rodrigues(np.deg2rad(q[3:]))
    xyz = vertices @ rot.T + origin + q[:3]
    dr = np.deg2rad(jr.reshape(3, 3, 3) @ vertices.T).transpose(2, 1, 0)
    residuals = []
    jac = []
    zero = np.zeros(3)
    for key, im in maps.items():
        v = views[key]
        uv, p = cv2.projectPoints((xyz - v.origin) @ v.r, zero, zero, v.k, v.d)
        uv = uv[:, 0] + offsets[key]
        hull = cv2.convexHull(uv[: 2 * rim_count].astype(np.float32), returnPoints=False).ravel()
        hull = np.append(hull, hull[0])
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv[hull], axis=0), axis=1))]
        t = np.arange(100) * arc[-1] / 100
        idx = np.searchsorted(arc, t, side="right") - 1
        w = ((t - arc[idx]) / np.maximum(arc[idx + 1] - arc[idx], 1e-8))[:, None]
        direct = np.r_[0:rim_count:2, 2 * rim_count : len(uv)]

        def sample(a, hull=hull, idx=idx, w=w, direct=direct):
            low = a[hull[idx]]
            high = a[hull[idx + 1]]
            return np.concatenate(
                [low + (high - low) * w.reshape((len(w),) + (1,) * (low.ndim - 1)), a[direct]]
            )

        xy = sample(uv)
        # Bilinear distance and a central gradient across a one-pixel stencil.
        stencil = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        z = cv2.remap(
            im,
            (xy[None] + stencil[:, None]).astype(np.float32),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=30,
        )
        du = p[:, 3:6].reshape(-1, 2, 3) @ v.r.T
        j = sample(np.concatenate((du, du @ dr), axis=2))
        residuals.append(z[0])
        jac.append(0.5 * ((z[1] - z[2])[:, None] * j[:, 0] + (z[3] - z[4])[:, None] * j[:, 1]))
    return np.array(residuals), np.vstack(jac)


def refine_contour(seed, *args):
    q = np.array(seed, dtype=float)
    best = np.inf
    for _ in range(10):
        errors, j = contour_step(q, *args)
        e = errors.ravel()
        cost = np.sqrt(1 + (e / 1.6) ** 2)
        if cost.sum() >= best:
            break
        best = cost.sum()
        result = q
        jw = j.T / cost
        step = np.linalg.solve(jw @ j + 0.1 * np.eye(6), jw @ e)
        if np.linalg.norm(step) < 0.05:
            break
        q = q - step
    return result
