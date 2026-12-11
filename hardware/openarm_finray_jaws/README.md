# OpenArm v1.0 / v1.1 Hybrid UMI Fin-Ray TPU 95A Gripper Jaws

Drop-in compliant Fin-Ray replacement jaws for the OpenArm v1.0 / v1.1 parallel gripper, replacing the stock curved jaws' `28.3 mm` hollow center belly with a `0.12 mm` full-length flat grasping face and passive wrap-around compliance (Stanford UMI / Festo Fin-Ray geometry).

![OpenArm v1 Hybrid UMI Fin-Ray TPU 95A Gripper Jaws Showcase](../../docs/assets/openarm_oss/openarm_v1_finray_jaws_showcase.webp)

## Design Highlights (Codex Cross-Reviewed v2)

- **2-Piece Hybrid Architecture**: Rigid `PETG` / `PLA+` base shoes bolt rigidly to the OpenArm linear carriages (extracting 100% verbatim geometry from official `left-jaw.STL` & `right-jaw.STL`, including their asymmetric rear stabilizer tabs: left `Y = 41.05..45.05`, right `Y = 16.85..20.85`). Swappable symmetric **TPU 95A** Fin-Ray fingers slide vertically onto a `0.25 mm`-clearance trapezoidal dovetail with bottom stop ledge and lock via `2 × M3×16` SHCS + captive DIN 934 M3 hex nuts.
- **True Fin-Ray Kinematics**: `2.00 mm` front contact wall (`1.75 mm` min at `0.25 mm` flat-bottomed micro-texture grooves, `>85%` flat land for **3M TB641 / GM641** grip tape), `2.50 mm` normal outer back-spine, and `6 × 1.60 mm` internal ribs angled `10.0°` toward the root with `R = 0.90 mm` living-hinge fillets.
- **Verified Zero Interference**: All 3 STLs are watertight; full 3D fastener-solid boolean checks confirm `0.0000 mm³` collision for all carriage screws, `M3×16` locking bolts, and captive hex nuts.

## Print-Ready STL Files

| File | Qty | Material | Envelope (mm) | Mass (est.) | Print Orientation & Supports |
|---|---:|---|---|---:|---|
| [`openarm_v1_finray_base_left.stl`](cad/openarm_v1_finray_base_left.stl) | 1 | `PETG` / `PLA+` / `PETG-CF` | `30.6 × 29.6 × 61.0` | `~17 g` | Pre-oriented upright (`Y` vertical); enable auto tree supports touching buildplate (for rear tab & stop ledge) |
| [`openarm_v1_finray_base_right.stl`](cad/openarm_v1_finray_base_right.stl) | 1 | `PETG` / `PLA+` / `PETG-CF` | `30.6 × 29.6 × 61.0` | `~17 g` | Pre-oriented upright (`Y` vertical); enable auto tree supports touching buildplate |
| [`openarm_v1_finray_tpu_finger.stl`](cad/openarm_v1_finray_tpu_finger.stl) | **2** | **TPU 95A** | `69.9 × 28.7 × 26.0` | `~23 g` ea | Pre-oriented flat on side face; **ZERO supports** (`0.2 mm` layers, `4–5` walls so ribs & walls print solid) |

## Assembly Order & Hardware

1. **Bolt rigid bases first**: Mount `base_left` and `base_right` onto the OpenArm linear carriages reusing the **4 × original OpenArm stock carriage screws** per jaw (`15.0 × 21.6 mm`, `Ø4.70 mm` counterbores) **before** sliding on the TPU fingers.
2. **Seat captive nuts**: Press **2 × DIN 934 M3 hex nuts** into the inner sloped pockets of each rigid dovetail stub.
3. **Slide & lock TPU fingers**: Slide one `tpu_finger` down onto each rigid dovetail (flip 180° around X for the right side) until seated on the bottom stop ledge, and lock with **2 × M3×16 SHCS** per side (`4` total per gripper).
4. **Add grip tape (recommended)**: Apply `25 mm` wide **3M TB641 / GM641** grip tape (or `1 mm` high-friction silicone grip tape) along the flat inner grasping faces.
