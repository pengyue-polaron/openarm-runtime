"""Five-view active-vertex Jacobian for free tube poses in mm and degrees."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from .depth_scene import ROLES
from .multiview import quorum, supports
from .tube_alignment import Observation, TubeFitter


class FastTubeFitter(TubeFitter):
    def fit_moving(self, images, seed):
        centers = self.project((self.hole + seed[:3])[None])[:, 0]
        measured = supports(self, images, centers + self.offset, True)
        return self.fit_support(measured, seed)

    def linearize(self, p):
        """Differentiate only the active support point in each image direction."""
        r, jr = cv2.Rodrigues(np.radians([p[3], p[4], 0.0]))
        y, jy = cv2.Rodrigues(np.radians([0.0, 0.0, p[5]]))
        xyz = self.vertices @ (r @ y).T + self.hole + p[:3]
        dr = np.radians(
            np.stack([jr[0].reshape(3, 3) @ y, jr[1].reshape(3, 3) @ y, r @ jy[2].reshape(3, 3)])
        )
        dv = (dr @ self.vertices.T).transpose(2, 1, 0)
        n = self.directions.shape[1]
        cols = np.arange(n)
        support = np.empty((len(self.views), n))
        jac = np.empty((*support.shape, 6))
        zero = np.zeros(3)
        for i, (origin, axes, k, dist) in enumerate(self.views):
            uv, j = cv2.projectPoints((xyz - origin) @ axes, zero, zero, k, dist)
            scores = (uv[:, 0] + self.offset[i]) @ self.directions
            winners = scores.argmax(0)
            support[i] = scores[winners, cols]
            # OpenCV columns 3:6 differentiate translation in optical coordinates.
            du = j[:, 3:6].reshape(-1, 2, 3)[winners] @ axes.T
            grad = np.einsum("ni,nij->nj", self.directions.T, du)
            jac[i, :, :3] = grad
            jac[i, :, 3:] = np.einsum("ni,nij->nj", grad, dv[winners])
        return support, jac.reshape(-1, 6)

    def fit_support(self, measured, seed):
        if np.shape(measured) != (len(ROLES), self.directions.shape[1]):
            raise ValueError("Expected five complete support vectors")
        keep = np.isfinite(measured).all(1)
        quorum(np.flatnonzero(keep))
        # Cache per solve. SciPy's robust loss rescales its Jacobian in place.
        last = derivative = None

        def residual(p):
            nonlocal last, derivative
            support, derivative = self.linearize(p)
            derivative = derivative.reshape(len(keep), -1, 6)[keep].reshape(-1, 6)
            last = p.copy()
            return (support - measured)[keep].ravel()

        def jac(p):
            if not np.array_equal(p, last):
                residual(p)
            return derivative.copy()

        res = least_squares(residual, seed, jac=jac, loss="soft_l1", f_scale=0.9, max_nfev=70)
        v = res.x
        return Observation(v[:3], v[3:5], v[5], float(np.median(abs(res.fun))))

    def estimate(self, images, seed, tick, uncertainty_mm):
        """Submit this method to a worker with a frozen timestamped RGB set."""
        from .route_a import Estimate

        centers = self.project((self.hole + seed[:3])[None])[:, 0]
        measured = supports(self, images, centers + self.offset, True)
        n = int(np.isfinite(measured).all(1).sum())
        return Estimate(tick, self.fit_support(measured, seed), uncertainty_mm, views=n)
