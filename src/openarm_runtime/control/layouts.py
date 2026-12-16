"""Planar work frames. Angles in radians, lengths in caller units."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    origin: np.ndarray
    yaw: float

    def __post_init__(self):
        if np.shape(self.origin) != (2,) or not np.isfinite([*self.origin, self.yaw]).all():
            raise ValueError("invalid measured frame")

    @property
    def rotation(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    def world(self, local):
        return np.asarray(local) @ self.rotation.T + self.origin

    def local(self, world):
        return (np.asarray(world) - self.origin) @ self.rotation

    @classmethod
    def cups(cls, white, yellow):
        # Circular cup yaw is unobservable. The line of centres fixes +Y.
        delta = np.subtract(white, yellow)
        if np.linalg.norm(delta) < 135:
            raise ValueError("cup spacing")
        return cls(np.asarray(yellow), np.arctan2(-delta[0], delta[1]))
