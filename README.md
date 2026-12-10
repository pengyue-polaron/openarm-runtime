# OpenArm Runtime

High-precision 150 Hz open-source bimanual control, dynamics & F/T payload compensation, inline wrist F/T sensor hardware kit, 1:1 MuJoCo digital twin, and LeRobot / VLA deployment stack for **OpenArm v1.0 / v1.1**.

<p>
  <a href="https://github.com/enactic/openarm_hardware"><img alt="OpenArm v1.0 / v1.1" src="https://img.shields.io/badge/OpenArm-v1.0_%2F_v1.1-1F4E79"></a>
  <img alt="C++17 · Python 3.12" src="https://img.shields.io/badge/Stack-C%2B%2B17_%C2%B7_Python_3.12-2C5E8A">
  <img alt="SocketCAN FD 150 Hz" src="https://img.shields.io/badge/Bus-SocketCAN_FD_150_Hz-2E7D6B">
  <a href="https://huggingface.co/docs/lerobot/index"><img alt="LeRobotDataset v3.0 | v2.1" src="https://img.shields.io/badge/LeRobotDataset-v3.0_%7C_v2.1-4A5568"></a>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_station_hero.png" alt="OpenArm Runtime bimanual workstation" width="88%">
</p>

**OpenArm Runtime** is an open-source control and embodied-AI station stack built for **OpenArm** hardware (tested on **Jetson Orin NX** with zero closed-source X-Air SDK dependencies). It combines a tuned **150 Hz C++17 SocketCAN FD** dynamics controller, an **inline 6-axis wrist F/T sensor mounting kit with calibrated 340 g payload gravity compensation**, a **1:1 MuJoCo Real2Sim/Sim2Real twin**, a **Web operator console**, **synchronized LeRobot v3.0/v2.1 collection**, and **VLA / Agent Skill execution**.

> **Backward-compatibility note**: The internal Python package (`src/vlai_l1_runtime/`), runtime Unix sockets (`/run/vlai-l1/`), and default reference station config (`configs/system/vlai_l1.toml`) retain their original `vlai_l1` identifiers so existing deployments keep running without breaking changes. Clean templates for adapting to your own station live in [`configs/examples/`](configs/examples/README.md).

---

## Key Contributions & Capabilities

1. **150 Hz Open-Source Dynamics & Tracking Optimization** ([`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md))
   - Single-process C++17 controller (`openarm_unified_150hz`) driving 4 arms (32 Damiao MIT motors over 4 SocketCAN FD buses, `4.94 ms` p50 RTT, **0 CAN overruns**, ~11% of 1 CPU core).
   - Calibrated KDL gravity scaling, RNE inertia feedforward, static friction feedforward, adaptive One-Euro filtering, Damiao `[0, 5]` `kd`-limit gain tuning, and physical hard-stop J8 gripper mapping (**3.5× lower J1–J7 RMS**, **6× lower hover jitter**, **97.6% / 97.9%** usable gripper stroke).
2. **Inline Wrist F/T Sensor Kit + 340 g Payload Gravity Compensation** ([`hardware/openarm_ft_sensor/`](hardware/openarm_ft_sensor/README.md))
   - Ready-to-machine CNC aluminum adapter STLs to mount a six-axis **Hangkai HKVL-75B** inline between OpenArm `link7` and the DM4310 gripper actuator (with RealSense D405 clamped distal to the sensor).
   - Integrated 340.4 g `ft_sensor_assembly` KDL gravity/CoM payload compensation and USB–RS-485 `1 Mbps` binary parser ([`docs/HKVL_SERIAL.md`](docs/HKVL_SERIAL.md)), toggleable with one config flag (`[ft_sensor].enabled`).
3. **Full Embodied-AI Station Stack**
   - **Synchronized LeRobot Collection**: Multi-view RGB + 150 Hz joint state/action + optional 6-axis FT wrench & scale into atomic LeRobot v3.0 datasets with one-command v2.1 export ([`docs/DATASETS.md`](docs/DATASETS.md)).
   - **Web Operator Workspace & 3D Real2Sim Twin**: Browser console (`just panel` on `:8766`) with live camera streams, embedded 3D Real2Sim twin (`Overview` / `Topdown` / `Agent` / `Wrist` views + live desk/self clearance), 4-arm telemetry, and one-click `Go Ready` / `Go Park` / `Stop`.
   - **7-DOF / 14-DOF IK, GraspGen, VLA & Agent Skills**: MuJoCo Lie-group SE(3) QP-IK (`mink` + `daqp` + NumPy fallback), desk/self collision planner, batch GraspGen ranking, 150 Hz bimanual VLA policy runner (`OAP1`), guarded HTTP Skill Server (`:8780`), and zero-dep MCP bridge.

---

## Wrist F/T Sensor Kit (Hangkai HKVL-75B)

The right follower arm mounts a six-axis **Hangkai HKVL-75B** F/T sensor (Ø75 × 31.5 mm, ±200 N / ±8 N·m, USB–RS-485 at `1,000,000` baud 8N1) inline between the OpenArm v1.0 `link7` U-fork wrist bracket and the DM4310 parallel-link gripper actuator using two custom CNC aluminum adapters, adding **+51.5 mm** axial wrist length and **0.34 kg** calibrated KDL payload (`configs/openarm/calibrated_openarm_params.json`). The **Intel RealSense D405** wrist camera clamps distal to the sensor on the DM4310 housing.

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_installation.webp" alt="OpenArm wrist, inline Hangkai HKVL-75B F/T sensor, RealSense D405 wrist camera, and gripper" width="76%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_adapters.webp" alt="Dimensioned CAD views of the two custom adapter STLs and exploded inline wrist assembly" width="100%">
  <br>
  <em><strong>Custom wrist adapter CAD &amp; inline assembly.</strong> (A) 6 mm proximal plate adapting OpenArm <code>link7</code> (Ø38 mm PCD) to the HKVL-75B base (Ø66 mm PCD). (B) 14 mm stepped 4-lobe flange adapting the HKVL-75B ISO-50 tool face (4 × M6 on Ø50 mm PCD) to the DM4310 gripper actuator (4 × M3 on Ø38 mm PCD, counterbored from the sensor side). (C) Assembly order: fasten the distal adapter to the DM4310 actuator first with 4 × M3, then bolt the subassembly to the HKVL-75B with 4 × M6 through the radial scallops.</em>
</p>

- **Full assembly guide & BOM**: [`hardware/openarm_ft_sensor/README.md`](hardware/openarm_ft_sensor/README.md) · **Serial protocol**: [`docs/HKVL_SERIAL.md`](docs/HKVL_SERIAL.md)
- **Custom adapter STLs**: [`wrist_to_hkvl75b_adapter.stl`](hardware/openarm_ft_sensor/cad/wrist_to_hkvl75b_adapter.stl) (proximal, Ø75 × 6 mm) · [`hkvl75b_to_gripper_adapter.stl`](hardware/openarm_ft_sensor/cad/hkvl75b_to_gripper_adapter.stl) (distal, Ø65 × 14 mm)
- **Upstream OpenArm v1.0 CAD / URDF**: [enactic/openarm_hardware](https://github.com/enactic/openarm_hardware) · [enactic/openarm_description](https://github.com/enactic/openarm_description) · [docs.openarm.dev](https://docs.openarm.dev)

---

## Dynamics & Tracking Benchmarks (Before vs. After)

All measurements below are from live 4-arm powered OpenArm hardware on Jetson Orin NX comparing the pre-tuning baseline against the calibrated 150 Hz open-source stack (**0 CAN overruns**, ~11% of 1 CPU core). Full parameters and calibration notes are documented in [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md).

<p align="center">
  <img src="docs/assets/openarm_oss/fig1_baseline_vs_tuned.png" alt="Dynamics and tracking Before vs After" width="100%">
  <br>
  <em><strong>Figure 1. Dynamics &amp; tracking (Before vs. After).</strong> (a–b) Real right-arm (340 g FT payload) tracking across Lift, 7-Axis Fast Sine, Static Hold, and Return: calibrated KDL gravity + FT payload + friction feedforward reduces mean J1–J7 RMS by 3.5× (<code>1.46° → 0.42°</code>) and peak error by 4.4× (<code>6.76° → 1.52°</code>). (c) RNE inertia + friction feedforward at 150 Hz tightens simultaneous bimanual tracking to <code>0.295°</code> (left) and <code>0.359°</code> (right).</em>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig2_stability_and_gripper.png" alt="Hover/stop stability and gripper stroke Before vs After" width="100%">
  <br>
  <em><strong>Figure 2. Stop/hover stability &amp; gripper calibration (Before vs. After).</strong> (a–b) Adaptive One-Euro filtering and deadbeat damping cut 7–11 Hz hover velocity jitter by 6.20× (left: <code>8.3 → 1.3 °/s</code>) and 5.85× (right: <code>8.1 → 1.4 °/s</code>), and reduce worst post-stop TCP peak by 20% / 31%. (c) Physical hard-stop calibration expands usable J8 follower stroke from <code>41.9% / 55.7%</code> (1:1 map) to <code>97.6% / 97.9%</code> with steady <code>+0.31 / +0.32 Nm</code> closed pinch hold.</em>
</p>

---

## Station Geometry & Desk-Safe Homing

In the reference station profile, OpenArm sits on a **50.0 cm** pedestal **16.0 cm** behind the front edge of a **150.8 × 75.7 × 74.6 cm** desk, placing the tabletop at `z = +24.6 cm` above the robot base (`45.2 cm` below shoulder height `69.8 cm`).

- **Pedestal height optimization**: Sweeping pedestal height across 150,000 MuJoCo FK poses within commissioned joint limits puts **`50.0 cm`** inside the optimal **`48.6–50.1 cm`** band for collision-free top-down tabletop reach.
- **Bimanual reachable volume**: **`137 L`** left / **`136 L`** right collision-free 3D manipulation volume above the desk, with a **`43 L`** shared bimanual core (`0.40 m²` total reach, `0.11 m²` overlap across `X ∈ [17.5, 47.5] cm × Y ∈ [-22.5, +22.5] cm`).
- **Desk-safe startup & reverse park**: Because unpowered arms hang vertically behind the desk, startup (`--home-first`) curls the arms high over the desk edge (**+70.3 mm** 3D mesh clearance) into Ready, and shutdown (`--park-on-exit`) reverses the trajectory before verified 8/8 motor disable.

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_workspace_3d.png" alt="3D volumetric bimanual workspace rendered in MuJoCo" width="100%">
  <br>
  <em><strong>3D bimanual reachable workspace.</strong> Collision-free 3D manipulation shells above the work desk extracted from 220,000 MuJoCo forward-kinematics samples (left arm 137 L, right arm 136 L, shared bimanual overlap core 43 L).</em>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig3_workspace_and_desk_height.png" alt="Bimanual tabletop workspace, pedestal height selection, and side homing profile" width="100%">
  <br>
  <em><strong>Station geometry &amp; workspace.</strong> (a) Collision-free left, right, and shared bimanual reach on the tabletop at <code>z = +24.6 cm</code>. (b) Pedestal height sweep for a 74.6 cm desk showing the selected <code>50.0 cm</code> height inside the <code>48.6–50.1 cm</code> band. (c) Side profile of the station and desk-safe homing trajectory (<code>+70.3 mm</code> mesh clearance).</em>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_homing.gif" alt="Desk-safe startup homing and reverse park animation" width="76%">
</p>

---

## Quick Start

### Adapting to Your Own OpenArm Station

Start from the clean templates in [`configs/examples/`](configs/examples/README.md) (`station.example.toml` and `collection.example.toml`) to bind your USB CAN ports, camera serials, desk dimensions, and optional `[ft_sensor]` toggle. Setting `[ft_sensor].enabled = false` automatically disables both FT capture and right-arm 340 g payload compensation across teleop, policy execution, and data collection.

### Build, Teleop & Web Workspace

```bash
# Build & offline verification (no motor power required)
just oss-build    # Build openarm_unified_150hz (OpenArmCAN + KDL)
just oss-check    # C++ ctest, --check-only (FT on/off), and zero-X-Air ldd audit
just check        # Python ruff check & ruff format --check

# Teleoperation & Web workspace
just up           # Configure 4× CAN FD (1M/5M, USB-port verified) & read-only probe 32/32 motors
just teleop       # Start 150 Hz bimanual teleop (desk-safe homing + Ctrl-C reverse park)
just panel        # Open Web Workspace at http://<host-ip>:8766
just stop         # Graceful reverse park + verified 8/8 DISABLED (run twice to disable immediately)
```

Shortcuts: `just probe`, `just teleop-left`, `just teleop-right`.

### Data Collection (Optional F/T Sensor & Scale)

```bash
just collect <exp> "<prompt>"           # Bimanual collection
just collect-right <exp> "<prompt>"     # Right-arm collection
just dataset-doctor <exp>               # Validate canonical LeRobot v3.0 dataset
just export-v21 <exp>                   # Export LeRobot v2.1 derivative
```

### Policy Execution, Digital Twin & Agent Skills

```bash
# 150 Hz bimanual policy runner (OAP1 Unix DGRAM at /run/vlai-l1/openarm-policy.sock)
just policy-bimanual

# Remote GPU inference lifecycle (auto-start systemd unit + tunnel, auto-stop to free VRAM)
just infer-status                       # GPU memory + profile/tunnel status
just infer-start unified                # Start remote inference service + SSH tunnel + WS handshake
just infer-stop unified                 # Stop service + close tunnel (or `just infer-stop all`)
just infer-run unified <cmd...>         # Auto-start, run command, auto-stop on exit / Ctrl+C

# MuJoCo 1:1 digital twin (drop-in OAP1/VL1S virtual robot; also feeds Web Workspace)
just sim
just sim-mirror                         # Real2Sim live mirror subscribing to physical VL1S telemetry

# Guarded Agent Skill HTTP server (:8780) & zero-dep MCP bridge (13 guarded tools)
just skill-server sim                   # Switch --backend between sim, real, dryrun
just skill-server real --real-mirror    # Real hardware + live MuJoCo Real2Sim mirror
just skill-mcp                          # In-process MuJoCo sim (or --skill-url http://127.0.0.1:8780)
```

---

## Repository Structure

```text
openarm-runtime/
├── Justfile                                    # Operator commands (up, teleop, panel, collect, infer-*, policy-*, sim, skill-*)
├── hardware/openarm_ft_sensor/                 # Hangkai HKVL-75B wrist mounting guide, BOM & custom CNC adapter STLs
├── configs/
│   ├── examples/                               # Portable station & collection templates for new OpenArm setups
│   ├── system/vlai_l1.toml                     # Reference station profile (CAN, cameras, optional FT/scale, IPC & Web ports)
│   ├── openarm/                                # calibrated_openarm_params.json & tracked openarm_v10.urdf
│   ├── sim/                                    # 1:1 MuJoCo station MJCF & station_layout.json
│   ├── calibration/hand_eye.json               # Camera-to-base hand-eye extrinsics
│   ├── collection/                             # Collection contracts (default.toml, right_only.toml)
│   └── tasks/ & inference/                     # Prompt catalogs and remote policy configs
├── docs/
│   ├── DYNAMICS_AND_CALIBRATION.md             # 150 Hz KDL gravity, RNE, friction, FT payload & gripper calibration guide
│   ├── HKVL_SERIAL.md                          # HKVL-75B USB–RS-485 28-byte binary frame protocol & CLI capture
│   ├── DATASETS.md                             # LeRobot v3.0 / v2.1 dataset schema & validation contracts
│   └── assets/openarm_oss/                     # Station figures, benchmarks, homing animation & F/T CAD visuals
├── src/vlai_l1_runtime/                        # Runtime package (teleop, mink QP-IK, planner, GraspGen, twin, Web UI, collection)
└── external/embodied-ops/                      # Hardware-agnostic dataset & operator panel contracts
```

| Layer | Responsibility |
| --- | --- |
| `openarm-oss` (`openarm_unified_150hz`) | Real-time 150 Hz C++17 SocketCAN FD loop, KDL dynamics, filtering, desk-safe homing/park |
| `openarm-runtime` (`src/vlai_l1_runtime/`) | Station configs, camera/FT/scale collection, Web workspace, digital twin, IK & policy orchestration |
| `embodied-ops` | Hardware-independent LeRobot dataset contracts, prompt registry, workflow process supervision |

Real-time C++ control communicates with Python and the Web UI strictly over non-blocking local Unix sockets (`VL1S`, `ADJUST_POSITION`, `OAP1`, `camera-bridge.sock`).
