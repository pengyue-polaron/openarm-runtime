"""Paired benchmark against archived Hybrid 2 RGB frames, with both paths warm."""

import json
import time

import cv2
import numpy as np
import pytest
from PIL import Image

from openarm_runtime.control import depth_scene as depth
from openarm_runtime.control.route_a_vision import FastTubeFitter


def archive():
    root = depth.ROOT / "scans/task1_hybrid2"
    if not (root / "task1_hybrid2b/check.log").exists():
        pytest.skip("Hybrid 2 archived five-view frames unavailable")
    for letter in "bdef":
        folder = root / f"task1_hybrid2{letter}"
        req = json.loads(
            (folder / "check.log").read_text().split("Verified request ")[1].splitlines()[0]
        )

        def images(prefix, folder=folder):
            return {
                r: np.array(Image.open(folder / "red1" / f"{prefix}_{r}.png")) for r in depth.ROLES
            }

        hole = depth.hole_centers(depth.Pose(**req["scene"]["rack"]))[0] * 1000
        fitter = FastTubeFitter(
            json.loads((folder / "parked/role_factory_calibration.json").read_text()),
            hole,
            [images("pre")],
        )
        yaw = 25.0
        for i, _ in enumerate(sorted((folder / "red1").glob("hover_*_agent_5.png"))):
            im = images(f"hover_{i}")
            seed = np.array([0.0, 0.0, 6.5 if i else 15.0, 0.0, 0.0, yaw])
            yield fitter, im, seed
            yaw = fitter.fit(im, seed, split_handle=True).yaw


def test_archived_accuracy_and_speed():
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        cases = list(archive())
        assert len(cases) == 17
        times, errors = [], []
        for repeat in range(4):
            for f, im, seed in cases:
                pair = [0.0, 0.0]
                for j in (repeat % 2, 1 - repeat % 2):
                    start = time.perf_counter()
                    if j:
                        fast = f.fit_moving(im, seed)
                    else:
                        orig = f.fit(im, seed, split_handle=True)
                    pair[j] = (time.perf_counter() - start) * 1000
                errors.append(np.linalg.norm(fast.bottom - orig.bottom))
                times.append(pair)
        old, new = np.median(times, axis=0)
        print("median ms", old, new, "speedup", old / new, "max mm", max(errors))
        assert max(errors) < 1e-4
        assert old / new >= 2.5
    finally:
        cv2.setNumThreads(threads)


def test_derivative():
    f, _, p = next(archive())
    p[3:5] = [1.53, -3.77]
    _, jac = f.linearize(p)
    eps = 1e-5
    numeric = np.column_stack(
        [
            ((f.linearize(p + v)[0] - f.linearize(p - v)[0]) / (2 * eps)).ravel()
            for v in np.eye(6) * eps
        ]
    )
    np.testing.assert_allclose(jac, numeric, atol=1e-7)


def test_async_archive():
    from concurrent.futures import ThreadPoolExecutor

    fitter, images, seed = next(archive())
    with ThreadPoolExecutor(max_workers=1) as worker:
        result = worker.submit(fitter.estimate, images, seed, 863, 0.2).result()
    assert result.tick == 863
    assert result.valid(872)
    assert not result.valid(910)
