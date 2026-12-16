"""Unified OpenArm factory. Simulation never opens a device or policy socket."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from openarm_runtime.control.autofactory import main

if __name__ == "__main__":
    main()
