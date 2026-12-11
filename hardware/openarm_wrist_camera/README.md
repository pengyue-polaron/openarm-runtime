# OpenArm v1.0 / v1.1 Wrist Camera Mounts (Intel RealSense D405)

Two mounting options for an **Intel RealSense D405** on OpenArm v1.0 / v1.1:

1. **Fixed 28° DM4310 Split-Collar Mount (Recommended for Inline F/T Sensor)** — keeps the stock CNC aluminum gripper rail plate untouched, eliminates hinge drift, and gives a balanced `28.0°` downward FOV (`11.8 cm` fingertip depth, clear of D405's `7–10 cm` Min-Z blind zone, full `30 cm` forward approach headroom).
2. **Official OpenArm v1.1 2-Part Mount** — local mirror from [enactic/openarm_hardware](https://github.com/enactic/openarm_hardware) ([CERN-OHL-S-2.0](https://github.com/enactic/openarm_hardware/blob/main/LICENSE.txt); [Issue #307](https://github.com/enactic/openarm/issues/307)), steeper `36.9°` close-up pitch.

---

## Option 1 · Fixed 28° DM4310 Split-Collar Mount (Recommended)

![OpenArm DM4310 Fixed 28-deg D405 Split-Collar Mount Showcase](../../docs/assets/openarm_oss/openarm_d405_fixed28_mount_showcase.webp)

- **Why this mount**: Reuses the official Enactic D405 full-wrap protective shroud (`20 mm` rear M3 spacing + dual-side USB-C cutouts) fused directly onto a rigid `Ø57.3 mm` split clamp (`1.4 mm` preload gap) over the smooth front `18 mm` band of the DM4310 motor (`Z = 626–644 mm`). Preserves the stock CNC aluminum gripper rail plate for maximum force-control stiffness and adds a rear zip-tie loop for USB-C strain relief.
- **Verified clearances**: `0.0 mm³` interference with DM4310 (`Ø57.0 mm`) and D405 (`42 × 42 × 23 mm`); `+8.5 mm` clear of the rear F/T adapter, `+8.2 mm` clear of the linear rail, `+9.9 mm` clear of the jaws, and `0%` self-occlusion in the `87° × 58°` D405 FOV.

| File (Print-Ready) | Envelope (mm) | Volume | Hardware |
|---|---|---:|---|
| [`openarm_d405_fixed28_collar_top.stl`](cad/openarm_d405_fixed28_collar_top.stl) | `95.0 × 85.0 × 42.8` | `29.6 cm³` (~38 g PETG) | `2 × M3×6` SHCS into D405 rear; `4 × M3×16` SHCS into flush top counterbores |
| [`openarm_d405_fixed28_collar_bottom.stl`](cad/openarm_d405_fixed28_collar_bottom.stl) | `33.2 × 85.0 × 18.0` | `11.1 cm³` (~14 g PETG) | `4 × M3` DIN 934 hex nuts (captive `5.75 mm` press-fit pockets underneath) |

**Print settings**: `PETG` / `PETG-CF` / `PLA+`, `0.2 mm` layers, `4` walls, `35–40%` gyroid infill. Both STLs are pre-oriented flat on the axial collar face so continuous circular perimeters carry the clamping preload without layer delamination (minimal tree support only under the tilted D405 shroud; zero support needed on `collar_bottom`).

---

## Option 2 · Official OpenArm v1.1 2-Part Modular Mount

![OpenArm v1.1 Official D405 Wrist Camera Mount Exploded and Assembled View](../../docs/assets/openarm_oss/openarm_d405_mount_exploded.webp)

- **Part 1 — `wrist-camera_base` (Structural Rail Baseplate)**: Replaces the stock 168 mm gripper linear-rail mounting plate sandwiched between the DM4310 motor and the gripper linear rail/jaws. Designed for sheet metal / CNC aluminum (or stiff `PETG-CF` / `PA-CF`), adding a **3 mm top tab** with **4 × M3 tapped holes** (`Ø2.5 mm` pilot, `10 × 12 mm` pattern).
- **Part 2 — `wrist-camera_D405` (Swappable 3D-Printed Camera Head)**: Bolts onto the **rear face** of Part 1's 3 mm tab using **4 × M3×6 SHCS screws** (`Ø6.0 × 3.5 mm` rear counterbores + `Ø3.3 mm` clearance holes), tilting the D405 ~37° downward directly at the fingertips (`10.7 cm` fingertip depth).

| File | Format | Envelope (mm) | Volume | Role |
|---|---|---|---:|---|
| [`wrist-camera_base.stl`](cad/wrist-camera_base.stl) · [`.step`](cad/wrist-camera_base.step) | STL / STEP | `168.1 × 77.0 × 26.0` | `9.8 cm³` | Structural gripper rail baseplate + top 3 mm M3-tapped mounting tab (`10 × 12 mm` bolt pattern) |
| [`wrist-camera_D405.stl`](cad/wrist-camera_D405.stl) · [`.step`](cad/wrist-camera_D405.step) | STL / STEP | `45.1 × 74.6 × 45.4` | `13.4 cm³` | Angled RealSense D405 housing (~37° downward tilt toward gripper tips), rear `4 × M3` counterbores |

All STLs are verified watertight.

## F/T Sensor Cable Note

Both mounts attach distal to the [Hangkai HKVL-75B F/T sensor](../openarm_ft_sensor/README.md). Use an ultra-flexible silicone or FPC USB-C cable with a loose service loop anchored on `link6`/`link5` so cable drag does not bias wrist wrench readings.
