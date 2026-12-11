# OpenArm v1.0 Wrist Force/Torque Sensor Mounting

The right follower arm in **OpenArm Runtime** (OpenArm v1.0 / v1.1) mounts a six-axis **Hangkai HKVL-75B** force/torque (F/T) sensor inline between the silver `link7` U-fork wrist bracket and the DM4310 parallel-link gripper actuator using two custom CNC aluminum adapters. The **Intel RealSense D405** wrist camera mounts distal to the sensor via the recommended [v2 4×M3 sandwiched fixed-31° mount](../openarm_wrist_camera/README.md) (clamped flat between the distal adapter and DM4310) or a clamp bracket. [OpenArm CAD & BOM](https://github.com/enactic/openarm_hardware) · [OpenArm URDF & xacro](https://github.com/enactic/openarm_description)

![OpenArm Runtime wrist showing the robot wrist, inline Hangkai HKVL-75B F/T sensor, RealSense D405 wrist camera, and parallel-link gripper](../../docs/assets/openarm_oss/openarm_ft_sensor_installation.webp)

The inline stack from arm to tool is `link7` U-fork → **6 mm proximal adapter** → **Hangkai HKVL-75B (31.5 mm)** → **14 mm distal adapter** → **DM4310 gripper actuator + D405 wrist camera**. In the stock OpenArm v1.0 assembly, four M3 screws on a Ø38 mm pitch circle connect the `link7` wrist bracket directly to the rear of the DM4310 actuator. [OpenArm wrist bracket mesh](https://github.com/enactic/openarm_description/blob/1717c4fa8948cb8156fb1eea48307f5634a269e2/assets/end_effector/parallel_link/meshes/visual/link7.stl)

---

## Sensor Specifications (Hangkai HKVL-75B)

Manufactured by **Suzhou Hangkai Microelectronics (苏州航凯微电子)**. The installed unit has a silver aluminum housing with a laser-etched `+X` marker and radial cable exit, and a black anodized load-side flange. [Hangkai HKVL-75 series page & mounting drawing](https://www.hkvtech.cn/archives/137/)

| Parameter | HKVL-75B |
|---|---|
| Housing | Aluminum alloy, Ø75 × 31.5 mm |
| Sensor mass | ≤0.30 kg |
| Rated force (`Fx`, `Fy`, `Fz`) | ±200 N |
| Rated torque (`Mx`, `My`, `Mz`) | ±8 N·m |
| Overload capacity | 300% FS (public series specification) |
| Accuracy / repeatability | 0.5% FS / 0.1% FS |
| Sampling rate | 150–1,000 Hz (factory configurable) |
| Supply voltage | 24 VDC in the public listing (unit notes list 12–36 VDC; verify against the actual unit label) |
| Interface | RS-485 or CAN-FD (OpenArm Runtime uses USB–RS-485 at `1,000,000` baud, 8N1) |
| Tool-face mounting | 4 × M6 on Ø50 mm PCD (ISO 9409-1-50-4-M6, 8 mm thread depth in public drawing) |

---

## Custom Adapter STLs

![Dimensioned STL views of both adapters and exploded inline wrist assembly showing the M3-first, M6-second distal fastening order](../../docs/assets/openarm_oss/openarm_ft_sensor_adapters.webp)

Both binary STL exports are in millimetres and verified watertight. CNC-machined 6061-T6 aluminum is recommended (mass estimates below use 2.70 g/cm³).

| Adapter STL (original CAD export) | Envelope & key features | Verified bolt patterns | Volume / est. Al 6061 mass |
|---|---|---|---:|
| [`wrist_to_hkvl75b_adapter.stl`](cad/wrist_to_hkvl75b_adapter.stl) (`机械臂连接2.STL`) | Ø75.0 × 6.0 mm, Ø25.0 mm center bore, 4 weight-saving fan cutouts | **Wrist side**: 4 × Ø2.5 mm pilots on Ø38.0 mm PCD (0°, 90°, 180°, 270°). **Sensor side**: 12 × Ø3.3 mm through holes on Ø66.0 mm PCD (6 pairs at 60°×k ± 10°). | 17.95 cm³ / 48.5 g |
| [`hkvl75b_to_gripper_adapter.stl`](cad/hkvl75b_to_gripper_adapter.stl) (`机械臂连接.STL`) | Ø65.0 × 14.0 mm (4.0 mm base flange + 10.0 mm 4-lobe boss with 4 radial scallops), Ø15.0 mm center bore | **Sensor side**: 4 × Ø6.1 mm through holes on Ø50.0 mm PCD (0°, 90°, 180°, 270°). **Gripper side**: 4 × Ø3.3 mm through holes on Ø38.0 mm PCD (±45°, ±135°) with Ø7.0 × 6.0 mm counterbores opening on the sensor side. | 21.03 cm³ / 56.8 g |

> **Base hole-pattern check**: The proximal adapter provides 12 × Ø3.3 mm clearance holes on Ø66 mm PCD for the installed HKVL-75B unit. Hangkai's [public series drawing](https://www.hkvtech.cn/usr/uploads/2025/04/1121474297.png) lists six Ø4.20 mm features on the base, so verify the matching positions, thread size, and usable depth on your specific unit before selecting base fasteners.

---

## Fasteners & Installation Sequence

| Joint | Fasteners | Fit & access |
|---|---|---|
| `link7` wrist bracket → proximal adapter | 4 × M3 screws (tap Ø2.5 mm pilots to M3) | Tap the Ø2.5 mm adapter pilots for M3, or verify pass-through/thread fit if using M2.5. |
| Proximal adapter → HKVL-75B base | M3 screws at matching Ø66 mm PCD positions | Confirm hole count and blind-hole depth on the installed sensor base. |
| Distal adapter → DM4310 gripper actuator | 4 × M3 socket-head cap screws | Insert from the sensor side into the Ø7.0 × 6.0 mm counterbores; heads must sit flush/below the face. |
| Distal adapter → HKVL-75B tool face | 4 × M6 socket-head cap screws | Insert from the gripper side through the 4 radial scallops into the sensor's ISO-50 flange (8 mm hole depth in public drawing). |

1. **Power down and detach stock gripper**: With the arm unpowered and gripper supported, remove the stock DM4310 gripper assembly from the `link7` U-fork. Dry-fit [`wrist_to_hkvl75b_adapter.stl`](cad/wrist_to_hkvl75b_adapter.stl) onto the 4 × Ø38 mm wrist holes and fasten it to the bracket.
2. **Mount HKVL-75B to proximal adapter**: Clock the `+X` mark and radial cable exit consistently with the wrist frame, record the orientation relative to `link7`, and fasten the sensor base through the matching Ø66 mm holes.
3. **Bolt distal adapter to the DM4310 actuator FIRST**: Seat 4 × M3 socket-head cap screws from the counterbored sensor side of [`hkvl75b_to_gripper_adapter.stl`](cad/hkvl75b_to_gripper_adapter.stl) into the rear of the DM4310 gripper motor, confirming the screw heads sit flush below the mating face.
4. **Bolt the gripper subassembly to the HKVL-75B**: Insert 4 × M6 socket-head cap screws through the four radial scallops into the sensor's black load-side flange. (The sensor covers the M3 counterbores once mounted.)
5. **Mount D405 & route cables**: If using the recommended [v2 sandwiched fixed-31° D405 mount](../openarm_wrist_camera/README.md), sandwich its `2.5 mm` flange between the distal adapter and DM4310 during Step 3 (`4 × M3×14/16` SHCS). Route the HKVL-75B cable back along the wrist with arm-side strain relief, and leave a soft service loop on the D405 cable so cable tension does not bias wrench readings across wrist motion.

---

## Runtime Configuration, Serial & Calibration

- **Enable / disable in runtime**: Configured under `[ft_sensor]` in [`configs/system/openarm.toml`](../../configs/system/openarm.toml) (see [`configs/examples/station.example.toml`](../../configs/examples/station.example.toml) for a clean template). Setting `[ft_sensor].enabled = false` automatically turns off both FT recording and right-arm 340 g KDL payload compensation across `just teleop`, `just policy-bimanual`, and `just collect`.
- **Serial protocol & standalone capture**: See [`docs/HKVL_SERIAL.md`](../../docs/HKVL_SERIAL.md) for the 28-byte binary frame format (`53 54` + 6×float32 + CRC16/MODBUS) and standalone CLI test command.
- **Kinematics & gravity compensation**:
  - The inline stack adds **+51.5 mm** (6.0 + 31.5 + 14.0 mm) along `link7` local Z relative to the stock OpenArm v1.0 URDF `link7 -> hand` offset (+100.1 mm → nominal +151.6 mm). Update TCP / D405 hand-eye calibration (`configs/calibration/hand_eye.json`) after mounting or removing the sensor.
  - Right-follower arm KDL gravity compensation uses the calibrated `ft_sensor_assembly` payload (**0.3404 kg**, `com_in_hand_m = [0.0094, -0.0140, 0.0703]`) in [`configs/openarm/calibrated_openarm_params.json`](../../configs/openarm/calibrated_openarm_params.json). Full dynamics and gain tuning details are in [`docs/DYNAMICS_AND_CALIBRATION.md`](../../docs/DYNAMICS_AND_CALIBRATION.md).
