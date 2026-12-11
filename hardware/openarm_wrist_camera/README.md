# OpenArm v1.0 / v1.1 Wrist Camera Mounts (Intel RealSense D405)

Two screw-locked mounting options for an **Intel RealSense D405** on OpenArm v1.0 / v1.1:

1. **Sandwiched 4×M3 Fixed 28° Mount (Recommended for Inline F/T Sensor)** — single monolithic printed part clamped flat between `hkvl75b_to_gripper_adapter.stl` and the DM4310 rear face by the 4 × M3 (`PCD Ø38.0 mm`) steel bolts + contoured top saddle (zero rock, keeps the stock CNC aluminum gripper rail plate untouched, balanced `28.0°` FOV with `12.4 cm` fingertip depth and full `30 cm` approach headroom).
2. **Official OpenArm v1.1 2-Part Mount** — local mirror from [enactic/openarm_hardware](https://github.com/enactic/openarm_hardware) ([CERN-OHL-S-2.0](https://github.com/enactic/openarm_hardware/blob/main/LICENSE.txt); [Issue #307](https://github.com/enactic/openarm/issues/307)), steeper `36.9°` close-up pitch.

---

## Option 1 · Sandwiched 4×M3 Fixed 28° Mount (Recommended)

![OpenArm Sandwiched 4xM3 Fixed 28-deg D405 Mount Showcase](../../docs/assets/openarm_oss/openarm_d405_sandwich_fixed28_showcase.webp)

- **Rigid screw-locked stack**: Clamps a `4.0 mm` flat flange (`Ø57.0 mm` OD flush with DM4310, `Ø20.0 mm` center bore) face-to-face between the CNC aluminum [`hkvl75b_to_gripper_adapter.stl`](../openarm_ft_sensor/cad/hkvl75b_to_gripper_adapter.stl) and the DM4310 rear housing via **4 × M3×16/18 SHCS** on the exact `PCD Ø38.0 mm` (`45°/135°/225°/315°`) bolt circle, reinforced by a `20 mm` contoured top saddle hugging the DM4310 top arc (clears the side 2-pin connector by >12 mm).
- **Official Enactic D405 shroud at 28.0°**: Preserves the exact `42 × 42 × 23 mm` inner pocket, `20 mm` rear `2 × M3` screw spacing, and symmetric dual-side USB-C cutouts (left/right arm compatible), plus a rear dorsal zip-tie through-slot for USB-C cable strain relief.
- **Verified clearances**: `0.0 mm³` collision against DM4310 (`Ø57.0 mm`), FT rear adapter, D405 body, and all 4 × M3 bolts; `+17.2 mm` clear of linear rail, `+18.9 mm` clear of jaws, and `0%` self-occlusion in the `87° × 58°` D405 FOV.

| File (Print-Ready) | Envelope (mm) | Volume | Hardware |
|---|---|---:|---|
| [`openarm_d405_sandwich_fixed28.stl`](cad/openarm_d405_sandwich_fixed28.stl) | `125.7 × 57.0 × 46.3` | `35.4 cm³` (~45 g PETG) | `4 × M3×16` or `M3×18` SHCS (adapter `8 mm` floor + `4 mm` flange + `4–6 mm` DM4310 thread); `2 × M3×6` SHCS into D405 rear |

**Print settings**: `PETG` / `PETG-CF` / `PA-CF`, `0.2 mm` layers, `4–5` walls, `40%` gyroid infill. Pre-oriented flat on the rear `4.0 mm` flange face (glass-smooth mating surface against the CNC aluminum adapter; minimal tree support only under the tilted D405 shroud).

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
