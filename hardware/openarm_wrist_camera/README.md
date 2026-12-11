# OpenArm v1.0 / v1.1 Wrist Camera Mount (Intel RealSense D405)

Local mirror of the official **OpenArm v1.1** Intel RealSense D405 wrist camera mount CAD files from [enactic/openarm_hardware](https://github.com/enactic/openarm_hardware) (licensed under [CERN-OHL-S-2.0](https://github.com/enactic/openarm_hardware/blob/main/LICENSE.txt); see [OpenArm Issue #307](https://github.com/enactic/openarm/issues/307)).

## CAD Files

| File | Format | Envelope (mm) | Volume | Role |
|---|---|---|---:|---|
| [`wrist-camera_base.stl`](cad/wrist-camera_base.stl) · [`.step`](cad/wrist-camera_base.step) | STL / STEP | `168.1 × 77.0 × 26.0` | `9.8 cm³` | End-effector rail mounting plate with integrated camera arm base (replaces/overlays the stock gripper rail plate on the DM4310 front) |
| [`wrist-camera_D405.stl`](cad/wrist-camera_D405.stl) · [`.step`](cad/wrist-camera_D405.step) | STL / STEP | `45.1 × 74.6 × 45.4` | `13.4 cm³` | Angled RealSense D405 camera housing (~37° downward tilt toward gripper tips) |

Both STLs are verified watertight.

## Fabrication & Mounting Notes

- **Material**: `wrist-camera_base` is originally designed as sheet metal / CNC aluminum (if 3D printing, use rigid **PETG-CF / PA-CF / PETG** at 0.2 mm layer height, 4–5 walls, ≥40% gyroid infill). `wrist-camera_D405` prints cleanly in **PETG / PLA+** with supports for the camera recess.
- **Compatibility with the inline F/T sensor**: Because this mount attaches to the DM4310 / parallel-link gripper distal to the [Hangkai HKVL-75B F/T sensor](../openarm_ft_sensor/README.md), it works directly without modifying the F/T adapters. Use a soft, thin flexible USB-C cable with a loose service loop anchored on `link6`/`link5` so cable drag does not bias wrist wrench measurements.
