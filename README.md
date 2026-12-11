<h1 align="center">OpenArm Runtime</h1>

<p align="center">
  Native real-time bimanual control, dynamics and F/T payload calibration, open-source wrist hardware kits, and embodied-ops workflows for OpenArm.
</p>

<p align="center">
  <a href="https://github.com/enactic/openarm_hardware"><img alt="OpenArm v1.0 / v1.1" src="https://img.shields.io/badge/OpenArm-v1.0_%2F_v1.1-1F4E79"></a>
  <img alt="C++17 · Python 3.12" src="https://img.shields.io/badge/Stack-C%2B%2B17_%C2%B7_Python_3.12-2C5E8A">
  <img alt="SocketCAN FD 150 Hz" src="https://img.shields.io/badge/Bus-SocketCAN_FD_150_Hz-2E7D6B">
  <a href="https://huggingface.co/docs/lerobot/index"><img alt="LeRobotDataset v3.0 | v2.1" src="https://img.shields.io/badge/LeRobotDataset-v3.0_%7C_v2.1-4A5568"></a>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_station_hero.webp" alt="OpenArm Runtime bimanual station" width="88%">
</p>

## Overview

`openarm-runtime` is the real-time hardware control and operational runtime for bimanual OpenArm stations, built directly on [`embodied-ops`](https://github.com/pengyue-polaron/embodied-ops). A standalone C++17 SocketCAN FD controller drives all four arms and thirty-two Damiao MIT motors directly on Linux with zero ROS middleware at runtime and zero closed-source vendor SDKs. Above the real-time actuator boundary, the unified Web Workspace, multi-camera preview transport, two-stage LeRobot dataset pipeline, and guarded HTTP and MCP skills are all shared through `embodied-ops`.

## Hardware Setup and Open-Source Wrist Kits

A complete station pairs two seven-degree-of-freedom OpenArm follower arms and two leader arms on a rigid pedestal facing a tabletop workspace, equipped with RealSense workspace cameras and wrist-mounted Intel RealSense D405 cameras. To enable force-aware manipulation, rigid camera mounting, and compliant grasping, this repository ships three open-source mechanical kits with ready-to-manufacture CAD and assembly guides.

| Mechanical Kit | Construction | Key Specifications | Files & Guide |
| --- | --- | --- | --- |
| **Inline Wrist F/T Sensor Kit** | Two CNC 6061-T6 aluminum adapters mounting a six-axis Hangkai HKVL-75B inline between link 7 and the DM4310 gripper | Ø75 × 31.5 mm sensor, ±200 N / ±8 N·m range, +51.5 mm axial stack, 0.34 kg calibrated payload, 1 Mbps USB–RS-485 | [Assembly Guide & STLs](hardware/openarm_ft_sensor/README.md) · [Serial Protocol](docs/HKVL_SERIAL.md) |
| **Sandwiched D405 Wrist Mount** | Single-piece PETG-CF or PA-CF bracket clamped between the distal adapter and DM4310 with four M3×14 or M3×16 bolts | 2.5 mm solid flange, fixed 31° downward pitch, solid neck clearing the CNC gripper arch with zero lens occlusion | [Mount Guide & CAD](hardware/openarm_wrist_camera/README.md) |
| **Hybrid UMI Fin-Ray Jaws** | Rigid PETG carriage bases with a dovetail slide interface holding drop-in compliant TPU 95A Fin-Ray fingers | Six angled internal ribs per finger, flat full-length jaw closure, fast finger swap via two M3 clamping screws | [Jaw Guide & STLs](hardware/openarm_finray_jaws/README.md) |

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_installation.webp" alt="OpenArm wrist with inline Hangkai HKVL-75B F/T sensor, D405 camera, and parallel-link gripper" width="76%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_adapters.webp" alt="Exploded inline wrist F/T sensor assembly and CNC aluminum adapters" width="96%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_d405_sandwich_fixed31_showcase.webp" alt="Sandwiched fixed 31-degree Intel RealSense D405 wrist camera mount" width="96%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_v1_finray_jaws_showcase.webp" alt="Hybrid UMI Fin-Ray TPU 95A compliant gripper jaws" width="96%">
</p>

Additional references: [OpenArm Hardware CAD](https://github.com/enactic/openarm_hardware) · [OpenArm URDF Description](https://github.com/enactic/openarm_description)

## Core Capabilities

- **Native Real-Time Bimanual Control**: A single C++17 SocketCAN FD process runs bilateral teleoperation, gravity and inverse-dynamics compensation, and fault-isolated soft landing across all four arms, publishing lightweight Unix datagram telemetry for visualization and flight logging without perturbing bus timing.
- **Unified Web Workspace and 3D Digital Twin**: Powered by `embodied-ops[web]`, the browser console combines up to seven live camera streams, a Three.js Real2Sim digital twin with interactive `mink` QP-IK and desk-clearance checks, real-time joint and gripper plots, one-click Skill Server management, and supervised teleoperation and inference controls.
- **Two-Stage Data Collection**: Live demonstrations stream raw frames and joint states directly to disk so collection never stalls the control loop. While the station is idle, `embodied_ops.export_queue` exports finalized episodes into canonical LeRobotDataset v3.0 with integrity checks, and LeRobot v2.1 derivatives can be built on demand via `just export-v21`.
- **Policy Inference, GraspGen, and Guarded Agent Skills**: Deploy bimanual VLA policies over the low-latency `OAP1` Unix datagram loop, solve collision-free 7-DoF and 14-DoF motions with `mink` and `daqp`, run RGB-D GraspGen pipelines, and expose guarded manipulation over unified HTTP and MCP interfaces.

## Optimizations Over the Official Stack

Default OpenArm control scripts omit calibrated joint friction, wrist F/T payload dynamics, gripper stroke calibration, and desk-safe homing trajectories. We rebuilt the full control path in C++17, identified per-joint dynamics and friction parameters on live hardware, tuned hover damping with One-Euro filtering, and calibrated the full follower gripper travel.

| Metric | Official Baseline | OpenArm Runtime |
| --- | --- | --- |
| Control rate and CAN timing (Orin NX, 8-axis) | Uncalibrated baseline | 150 Hz SocketCAN FD, 4.94 ms p50 RTT, 0 overruns |
| J1–J7 tracking RMS error (right follower) | 1.46° | **0.42°** (3.5× lower) |
| Peak multi-phase tracking error | 6.76° | **1.52°** |
| Hover velocity jitter (left / right) | 8.3°/s / 8.1°/s | **1.3°/s / 1.4°/s** (6× lower) |
| Usable gripper stroke (left / right) | 41.9% / 55.7% (naive 1:1) | **97.6% / 97.9%** (calibrated) |
| Desk-safe homing clearance | Manual positioning | **+70.3 mm** minimum mesh clearance |

<p align="center">
  <img src="docs/assets/openarm_oss/fig1_baseline_vs_tuned.png" alt="Per-joint RMS, multi-phase tracking, and RNE feedforward refinement before and after calibration" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig2_stability_and_gripper.png" alt="Post-stop TCP settling, hover jitter, and calibrated gripper stroke before and after tuning" width="100%">
</p>

### Reachable Workspace and Desk-Safe Posture Transitions

Using a fifty-centimeter pedestal elevates the shoulder hub cleanly above the work surface, yielding generous left and right reachable volumes alongside a central bimanual manipulation zone. Startup and shutdown follow a three-stage trajectory between the hanging **Park** posture and the raised **Ready** posture so the elbows and grippers clear the tabletop edge reliably in both directions.

| Workspace Parameter | Measured Value |
| --- | --- |
| Pedestal height / tabletop Z offset | 50.0 cm / +24.6 cm above base |
| Left / right collision-free reach volume | 137 L / 136 L above desk |
| Shared bimanual overlap volume | 43 L (30 × 45 cm tabletop core) |
| Minimum mesh clearance along Ready/Park path | +70.3 mm |

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_workspace_3d.png" alt="3D bimanual reachable workspace and shared tabletop overlap" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig3_workspace_and_desk_height.png" alt="Tabletop reachability map, pedestal height sweep, and side-view desk-safe homing profile" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_homing.gif" alt="Desk-safe Ready startup homing and reverse Park transition" width="76%">
</p>

Complete system identification, MIT gain schedules, and payload compensation equations are documented in [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md).

## Dependencies and Quick Start

`openarm-runtime` targets Python 3.12+ on Linux workstations, Jetson Thor, or Jetson Orin NX with zero Git submodules. Building the native C++17 controller requires `cmake`, `g++`, `pkg-config`, `OpenArmCAN`, `orocos-kdl`, `kdl_parser`, `urdfdom`, `urdfdom_headers`, `yaml-cpp`, and `Eigen`.

| Layer | Dependency | Source | Responsibility |
| --- | --- | --- | --- |
| Operational core & Web UI | [`embodied-ops[lerobot-dataset,web]`](https://github.com/pengyue-polaron/embodied-ops) `>=0.15.0` | PyPI | Unified Web Workspace, guarded HTTP and MCP skills, `ThreadedCameraPreviewServer`, `IdleExportWorker`, `AtomicLeRobotEpisode`, and LeRobot v3/v2.1 mechanics |
| Optional `[camera]` | `opencv-python-headless`, `numpy`, `zstandard` | PyPI | Live V4L2 and RealSense capture owner and MJPEG preview |
| Optional `[dataset]` | `lerobot[dataset]`, `torch+cpu`, `torchvision+cpu`, `pandas`, system `ffmpeg`/`ffprobe` | PyPI + PyTorch CPU | Raw episode conversion into canonical LeRobotDataset v3.0 and on-demand v2.1 export |
| Optional `[sim]` | `mujoco`, `mink`, `daqp` | PyPI | MuJoCo physics twin, live Real2Sim mirror, and 7/14-DoF QP-IK |
| Real-time controller | `OpenArmCAN`, `orocos-kdl`, `Eigen`, `yaml-cpp` | System packages | Real-time SocketCAN FD control, KDL gravity and RNE feedforward, and F/T payload compensation |

### Install and Build

```bash
uv sync --frozen                   # Add --extra camera --extra dataset --extra sim as needed
just oss-build && just oss-check   # Build the C++17 controller and run offline CTest checks
```

For a new physical station, start from [`configs/examples/`](configs/examples/README.md). Set `[ft_sensor].enabled = false` in your station config if no inline wrist F/T sensor is installed.

### Common Workflows

Hardware control sessions (`just teleop`, `just collect-right`, `just policy-bimanual`, and `just skill-server real`) own the CAN bus exclusively and are run one at a time.

```bash
# Hardware-free skill server and MCP stdio bridge
just skill-server dryrun
just skill-mcp --skill-url http://127.0.0.1:8780

# Hardware bring-up, teleoperation, and Web Workspace
just up
just teleop               # Desk-safe Ready posture and graceful reverse Park on Ctrl-C
just panel                # Launch the unified Web Workspace and 3D digital twin
just stop                 # Reverse Park and disable motors safely

# Data collection, validation, and v2.1 export
just collect-right <exp> "<prompt>"
just dataset-doctor-right <exp> && just export-v21-right <exp>

# Policy inference, simulation, and live hardware skills
just policy-bimanual
just sim
just skill-server real
```

### Repository Map

| Path | Contents |
| --- | --- |
| `cpp/openarm_unified_150hz/` | Native C++17 150 Hz SocketCAN FD controller, KDL dynamics, and OAP1 policy bridge |
| `src/openarm_runtime/` | Python runtime package, Web Workspace integration, guarded skills, IK, and collection |
| `hardware/` | Inline F/T adapter STLs, D405 wrist camera mounts, and Fin-Ray jaw designs |
| `configs/openarm/`, `configs/sim/` | Calibrated dynamics parameters, URDF, and MuJoCo station models |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layered architecture and `embodied-ops` ownership boundary |
| [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md) | Dynamics identification, MIT gain tuning, friction, and F/T payload compensation |
| [`docs/DATASETS.md`](docs/DATASETS.md) | LeRobotDataset v3.0 and v2.1 schema and validation |
