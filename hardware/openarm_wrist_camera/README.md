# OpenArm v1.0 / v1.1 Wrist Camera Mounts (Intel RealSense D405)

Two screw-locked mounting options for an **Intel RealSense D405** on OpenArm v1.0 / v1.1:

1. **Sandwiched 4×M3 Fixed 31° Mount — v2 (Recommended for Inline F/T Sensor)** — single monolithic printed part with a slim `2.5 mm` solid flange clamped flat between `hkvl75b_to_gripper_adapter.stl` and the DM4310 rear face by the 4 × M3 (`PCD Ø38.0 mm`) steel bolts + `28 mm` contoured DM4310 top saddle. Lens center at `X = 84 mm, Z = 656 mm` completely clears the physical CNC aluminum gripper arch (`X ≈ 54 mm` at `Z ≈ 663 mm`) in true `640×480` (`fx=425`, `74° H × 58.9° V`) POV with `12.9 cm` fingertip depth and full `30 cm` approach headroom.
2. **Official OpenArm v1.1 2-Part Mount** — local mirror from [enactic/openarm_hardware](https://github.com/enactic/openarm_hardware) ([CERN-OHL-S-2.0](https://github.com/enactic/openarm_hardware/blob/main/LICENSE.txt); [Issue #307](https://github.com/enactic/openarm/issues/307)), steeper `36.9°` close-up pitch.

---

## Option 1 · Sandwiched 2.5 mm Flange Fixed 31° Mount — v2 (Recommended)

![OpenArm Sandwiched 2.5mm Flange Fixed 31-deg D405 Mount Showcase](../../docs/assets/openarm_oss/openarm_d405_sandwich_fixed31_showcase.webp)

- **Rigid screw-locked stack**: Clamps a slim **`2.5 mm` solid flange** (`Ø57.0 mm` OD flush with DM4310, `Ø20.0 mm` center bore; 100% solid print layers for zero axial creep) face-to-face between [`hkvl75b_to_gripper_adapter.stl`](../openarm_ft_sensor/cad/hkvl75b_to_gripper_adapter.stl) and the DM4310 rear housing via **4 × M3×14/16 SHCS** on the exact `PCD Ø38.0 mm` (`45°/135°/225°/315°`) bolt circle, reinforced by a **`28 mm` contoured top saddle** over the DM4310 top shoulder (clears the side 2-pin connector by >12 mm) and a solid `26 × 26 mm` neck (`~61 g` at 100% solid, `~40 g` at 35% gyroid infill).
- **Clears the physical CNC gripper arch**: Measured directly from real-robot photography, the OpenArm gripper's front CNC aluminum roller arch rises to `X ≈ 54 mm` at `Z ≈ 663 mm` (omitted in OpenArm's simplified `hand.dae` URDF mesh). Placing the D405 lens at `(X = 84 mm, Z = 656 mm)` at fixed `31.0°` downward pitch puts the arch 100% below the bottom edge of the `640×480` (`fx=425`) frame while keeping fingertip depth at `12.9 cm` and pinch depth at `11.4 cm` (well clear of D405's `7–10 cm` Min-Z blind zone).
- **Official Enactic D405 shroud**: Preserves the exact `42 × 42 × 23 mm` inner pocket, `20 mm` rear `2 × M3` screw spacing, symmetric dual-side USB-C cutouts (left/right arm compatible), and a rear dorsal zip-tie through-slot for USB-C cable strain relief.
- **Verified clearances**: `0.0 mm³` collision against DM4310 (`Ø57.0 mm`), FT rear adapter, D405 body, real CNC gripper arch (`X <= 56 mm`), and all 4 × M3 bolts; `0%` self-occlusion or arch occlusion in true `640×480` POV.

| File (Print-Ready) | Envelope (mm) | Volume | Hardware |
|---|---|---:|---|
| [`openarm_d405_sandwich_fixed31.stl`](cad/openarm_d405_sandwich_fixed31.stl) | `146.4 × 57.0 × 57.0` | `48.0 cm³` (~40 g @ 35% infill) | `4 × M3×14` or `M3×16` SHCS (`8 mm` adapter floor + `2.5 mm` flange + `3.5–5.5 mm` DM4310 thread); `2 × M3×6` SHCS into D405 rear |

**Print settings**: **Use `PETG-CF` or `PA-CF` (avoid plain PLA, which creeps under M3 bolt preload!)**, `0.2 mm` layers, `5` walls (so the `2.5 mm` flange prints 100% solid), `35–40%` gyroid infill, plus blue threadlocker (`Loctite 243`) on the 4 × M3 bolts. Pre-oriented flat on the rear `2.5 mm` flange face; minimal tree support only under the tilted D405 shroud.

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
