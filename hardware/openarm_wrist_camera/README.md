# OpenArm v1.0 / v1.1 Wrist Camera Mount (Intel RealSense D405)

Local mirror of the official **OpenArm v1.1** Intel RealSense D405 wrist camera mount CAD files from [enactic/openarm_hardware](https://github.com/enactic/openarm_hardware) (licensed under [CERN-OHL-S-2.0](https://github.com/enactic/openarm_hardware/blob/main/LICENSE.txt); see [OpenArm Issue #307](https://github.com/enactic/openarm/issues/307)).

![OpenArm v1.1 Official D405 Wrist Camera Mount Exploded and Assembled View](../../docs/assets/openarm_oss/openarm_d405_mount_exploded.webp)

## Why Two Parts?

- **Part 1 — `wrist-camera_base` (Structural Rail Baseplate)**: Replaces the stock 168 mm gripper linear-rail mounting plate sandwiched between the DM4310 motor and the gripper linear rail/jaws. Because it carries all gripper clamping loads, it is designed for metal (sheet metal / CNC aluminum) or stiff fiber-reinforced print (`PETG-CF` / `PA-CF`), and adds a **3 mm top tab** with **4 × M3 tapped holes** (`Ø2.5 mm` pilot, `10 × 12 mm` pattern).
- **Part 2 — `wrist-camera_D405` (Swappable 3D-Printed Camera Head)**: Bolts onto the **rear face** of Part 1's 3 mm tab using **4 × M3×6 SHCS screws** (recessed into `Ø6.0 × 3.5 mm` rear counterbores + `Ø3.3 mm` clearance holes in Part 2). Splitting the camera head lets you print it cheaply in `PETG`/`PLA+` and swap cameras or tilt angles without touching the gripper rail.

## CAD Files

| File | Format | Envelope (mm) | Volume | Role |
|---|---|---|---:|---|
| [`wrist-camera_base.stl`](cad/wrist-camera_base.stl) · [`.step`](cad/wrist-camera_base.step) | STL / STEP | `168.1 × 77.0 × 26.0` | `9.8 cm³` | Structural gripper rail baseplate + top 3 mm M3-tapped mounting tab (`10 × 12 mm` bolt pattern) |
| [`wrist-camera_D405.stl`](cad/wrist-camera_D405.stl) · [`.step`](cad/wrist-camera_D405.step) | STL / STEP | `45.1 × 74.6 × 45.4` | `13.4 cm³` | Angled RealSense D405 housing (~37° downward tilt toward gripper tips), rear `4 × M3` counterbores |

Both STLs are verified watertight.

## Fabrication & Mounting Notes

- **Material & Fasteners**: CNC aluminum / sheet metal (or rigid **PETG-CF / PA-CF** at 0.2 mm layers, 4–5 walls, ≥40% gyroid infill) for `wrist-camera_base`; **PETG / PLA+** for `wrist-camera_D405`. Join Part 2 to Part 1 from behind with **4 × M3×6 SHCS** screws (tap the `Ø2.5 mm` tab holes to M3×0.5, or use M2.5 screws + nuts if printed).
- **Compatibility with the inline F/T sensor**: Because this mount attaches to the DM4310 / parallel-link gripper distal to the [Hangkai HKVL-75B F/T sensor](../openarm_ft_sensor/README.md), it works directly without modifying the F/T adapters. Use a soft, flexible USB-C cable with a loose service loop anchored on `link6`/`link5` so cable drag does not bias wrist wrench measurements.
