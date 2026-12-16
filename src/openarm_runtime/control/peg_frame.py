"""Measured tree to peg geometry. The planner solves in a reflected frame for left."""

from dataclasses import dataclass

import numpy as np

from .hang_vision import CENTER
from .openarm_model import PoseSE3
from .tabletop import PEGS


@dataclass(frozen=True)
class PegFrame:
    number: int
    tip: np.ndarray
    axis: np.ndarray
    level: np.ndarray

    @classmethod
    def from_tree(cls, tree, number, side="right"):
        if number not in range(1, len(PEGS) + 1) or side not in ("right", "left"):
            raise ValueError("unknown peg or arm")
        (x, y), root, tip = PEGS[number - 1]
        origin = tree.xyz if hasattr(tree, "xyz") else tree.position
        a = tree.rotation @ [-0.057 * x, -0.057 * y, root - tip]
        z = tree.rotation[:, 2]
        u = tree.rotation @ [-x, -y, 0.0]
        if side == "left":
            u = -u
        return cls(
            number,
            origin + tree.rotation @ [0.068 * x, 0.068 * y, tip],
            a / np.linalg.norm(a),
            np.column_stack((np.cross(u, z), u, z)),
        )

    def object(self, depth, *, level=False):
        x, y, _ = self.level.T
        axis = self.axis * np.sign(self.axis @ y)
        rotation = self.level if level else np.column_stack((x, axis, np.cross(x, axis)))
        return PoseSE3(self.tip + depth * self.axis - rotation @ CENTER, rotation)
