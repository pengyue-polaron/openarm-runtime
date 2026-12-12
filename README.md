<h1 align="center">OpenArm Runtime</h1>

<p align="center">
  Native 150 Hz real-time bimanual control, dynamics and F/T payload calibration, open-source wrist hardware kits, and embodied-ops workflows for OpenArm.
</p>

<p align="center">
  <a href="https://github.com/pengyue-polaron/embodied-ops"><img alt="embodied-ops >=0.15" src="https://img.shields.io/badge/embodied--ops-%3E%3D0.15-2E5F8A?style=flat-square&logo=pypi&logoColor=white"></a>
  <a href="pyproject.toml"><img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-334155?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://huggingface.co/docs/lerobot/index"><img alt="LeRobot v3.0 | v2.1" src="https://img.shields.io/badge/LeRobot-v3.0_%7C_v2.1-D97706?style=flat-square&logo=huggingface&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square"></a>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_station_hero.webp" alt="OpenArm Runtime bimanual tabletop station" width="88%">
</p>

## Overview

`openarm-runtime` is the real-time hardware control and operational runtime for bimanual OpenArm stations, built directly on [`embodied-ops`](https://github.com/pengyue-polaron/embodied-ops). A standalone C++17 SocketCAN FD controller drives all four arms and thirty-two Damiao MIT motors directly on Linux with zero ROS middleware at runtime and zero closed-source vendor SDKs. Above the real-time actuator boundary, the unified Web Workspace, multi-camera preview transport, two-stage LeRobot dataset pipeline, and guarded HTTP and MCP skills are shared through `embodied-ops`.

## Hardware Setup and Open-Source Wrist Kits

A complete station pairs two seven-degree-of-freedom OpenArm follower arms and two leader arms on a rigid pedestal facing a tabletop workspace, equipped with RealSense workspace cameras and wrist-mounted Intel RealSense D405 cameras. To support force-aware manipulation, rigid camera mounting, and compliant grasping, this repository ships three open-source mechanical kits with ready-to-manufacture CAD and assembly guides.

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/openarm_oss/openarm_ft_sensor_installation.webp" alt="Installed OpenArm wrist with inline Hangkai HKVL-75B F/T sensor, D405 camera, and gripper" width="100%">
      <br>
      <sub><strong>Assembled Wrist Stack</strong> · Inline 6-axis F/T sensor, fixed 31° D405 camera, and gripper.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/openarm_oss/openarm_ft_sensor_adapters.webp" alt="Exploded CNC aluminum adapters for inline wrist F/T sensor" width="100%">
      <br>
      <sub><strong>Inline Wrist F/T Adapters</strong> · CNC 6061-T6 proximal and distal flanges for HKVL-75B.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/openarm_oss/openarm_d405_sandwich_fixed31_showcase.webp" alt="Sandwiched fixed 31-degree Intel RealSense D405 wrist camera mount" width="100%">
      <br>
      <sub><strong>Sandwiched D405 Mount</strong> · Single-piece PETG-CF / PA-CF bracket with fixed 31° pitch.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/openarm_oss/openarm_v1_finray_jaws_showcase.webp" alt="Hybrid UMI Fin-Ray TPU 95A compliant gripper jaws" width="100%">
      <br>
      <sub><strong>Hybrid Fin-Ray Jaws</strong> · Rigid PETG dovetail bases with drop-in TPU 95A compliant fingers.</sub>
    </td>
  </tr>
</table>

| Mechanical Kit | Construction | Key Specifications | Files & Guide |
| --- | --- | --- | --- |
| **Inline Wrist F/T Sensor Kit** | Two CNC 6061-T6 aluminum adapters mounting a six-axis Hangkai HKVL-75B inline between link 7 and the DM4310 gripper | Ø75 × 31.5 mm sensor, ±200 N / ±8 N·m range, +51.5 mm axial stack, 0.34 kg calibrated payload, 1 Mbps USB–RS-485 | [Assembly Guide & STLs](hardware/openarm_ft_sensor/README.md) · [Serial Protocol](docs/HKVL_SERIAL.md) |
| **Sandwiched D405 Wrist Mount** | Single-piece PETG-CF or PA-CF bracket clamped between the distal adapter and DM4310 with four M3×14 or M3×16 bolts | 2.5 mm solid flange, fixed 31° downward pitch, solid neck clearing the CNC gripper arch with zero lens occlusion | [Mount Guide & CAD](hardware/openarm_wrist_camera/README.md) |
| **Hybrid UMI Fin-Ray Jaws** | Rigid PETG carriage bases with a dovetail slide interface holding drop-in compliant TPU 95A Fin-Ray fingers | Six angled internal ribs per finger, flat full-length jaw closure, fast finger swap via two M3 clamping screws | [Jaw Guide & STLs](hardware/openarm_finray_jaws/README.md) |

Additional upstream references: [OpenArm Hardware CAD](https://github.com/enactic/openarm_hardware) · [OpenArm URDF Description](https://github.com/enactic/openarm_description)

## Core Capabilities

- **Native Real-Time Bimanual Control**: A single C++17 SocketCAN FD process runs bilateral teleoperation, gravity and inverse-dynamics compensation, and fault-isolated soft landing across all four arms, publishing lightweight Unix datagram telemetry without perturbing bus timing.
- **Unified Web Workspace and 3D Digital Twin**: Powered by `embodied-ops[web]`, the browser console combines up to seven live camera streams, a Three.js Real2Sim digital twin with interactive `mink` QP-IK and desk-clearance checks, real-time joint and gripper plots, one-click Skill Server management, and supervised teleoperation and inference controls.
- **Two-Stage Data Collection**: Live demonstrations stream raw frames and joint states directly to disk so capture never stalls the control loop. While the station is idle, `embodied_ops.export_queue` exports finalized episodes into canonical LeRobotDataset v3.0 with integrity checks, and LeRobot v2.1 derivatives build on demand via `just export-v21`.
- **Policy Inference, GraspGen, and Guarded Agent Skills**: Deploy bimanual VLA policies over the low-latency `OAP1` Unix datagram loop, solve collision-free 7-DoF and 14-DoF motions with `mink` and `daqp`, run RGB-D GraspGen pipelines, and expose guarded manipulation over unified HTTP and MCP interfaces.

## Optimizations Over the Official Stack

Default OpenArm control scripts omit calibrated joint friction, wrist F/T payload dynamics, gripper stroke calibration, and desk-safe homing trajectories. We rebuilt the full control path in C++17, identified per-joint dynamics and friction parameters on live hardware, tuned hover damping with One-Euro filtering, and calibrated the full follower gripper travel.

| Metric | Before Tuning / Uncalibrated | OpenArm Runtime |
| --- | --- | --- |
| Control rate and CAN timing (Orin NX, 8-axis) | Uncalibrated baseline | **150 Hz** SocketCAN FD, 4.94 ms p50 RTT, 0 overruns |
| J1–J7 tracking RMS error (right follower) | 1.46° | **0.42°** (3.5× lower) |
| Peak single-joint multi-phase error | 6.76° | **1.52°** |
| Hover velocity jitter (left / right) | 8.3°/s / 8.1°/s | **1.3°/s / 1.4°/s** (6× lower) |
| Usable gripper stroke (left / right) | 41.9% / 55.7% (naive 1:1) | **97.6% / 97.9%** (calibrated) |
| Desk-safe homing clearance | Manual positioning | **+70.3 mm** minimum mesh clearance |

<p align="center">
  <img src="docs/assets/openarm_oss/fig1_baseline_vs_tuned.png" alt="Per-joint RMS, multi-phase tracking, and RNE feedforward refinement before and after calibration" width="100%">
  <br>
  <em>Per-joint tracking RMS, multi-phase RMS trace (legend reports peak single-joint error), and RNE inverse-dynamics feedforward refinement on live hardware.</em>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig2_stability_and_gripper.png" alt="Post-stop TCP settling, hover jitter, and calibrated gripper stroke before and after tuning" width="100%">
  <br>
  <em>Post-stop TCP settling, hover velocity stability, and follower gripper stroke recovery after calibration.</em>
</p>

### Reachable Workspace and Desk-Safe Posture Transitions

A fifty-centimeter pedestal raises the shoulder hub cleanly above the work surface, yielding generous single-arm volumes alongside a shared central bimanual zone. Startup and shutdown execute a pose-aware multi-stage trajectory between the hanging **Park** posture and the raised **Ready** posture so elbows and grippers clear the tabletop edge reliably in both directions.

<table>
  <tr>
    <td width="54%" align="center" valign="top">
      <img src="docs/assets/openarm_oss/openarm_workspace_3d.png" alt="3D bimanual reachable workspace and shared tabletop overlap" width="100%">
      <br>
      <sub><strong>3D Reachable Volume</strong> · 137 L left, 136 L right, and 43 L shared bimanual core above the desk.</sub>
    </td>
    <td width="46%" align="center" valign="top">
      <img src="docs/assets/openarm_oss/openarm_homing.gif" alt="Desk-safe Ready startup homing and reverse Park transition" width="100%">
      <br>
      <sub><strong>Ready / Park Trajectory</strong> · Pose-aware desk-safe startup and reverse park with +70.3 mm minimum clearance.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/openarm_oss/fig3_workspace_and_desk_height.png" alt="Tabletop reachability map, pedestal height sweep, and side-view desk-safe homing profile" width="100%">
  <br>
  <em>Tabletop reachability heatmap, pedestal-height sweep, and side-view clearance profile along the Ready/Park path.</em>
</p>

Complete system identification, MIT gain schedules, and payload compensation equations live in [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md).

## Dependencies and Quick Start

`openarm-runtime` targets Python 3.12+ on Linux workstations, Jetson Thor, or Jetson Orin NX with zero Git submodules. Building the native C++17 controller requires `cmake`, `g++`, `pkg-config`, `OpenArmCAN`, `orocos-kdl`, `kdl_parser`, `urdfdom`, `urdfdom_headers`, `yaml-cpp`, and `Eigen`.

```bash
uv sync --frozen                   # Add --extra camera --extra dataset --extra sim as needed
just oss-build && just oss-check   # Build the C++17 controller and run offline CTest checks
```

For a new physical station, start from [`configs/examples/`](configs/examples/README.md). Set `[ft_sensor].enabled = false` in your station config if no inline wrist F/T sensor is installed.

### Common Workflows

Hardware control sessions (`just teleop`, `just collect-right`, and `just policy-bimanual`) own the CAN bus exclusively and run one at a time. Live skills (`just skill-server real`) run alongside `just policy-bimanual` over local `OAP1` IPC.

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

<details>
<summary><strong>Dependency Matrix &amp; Repository Map</strong></summary>

### Dependencies

| Layer | Dependency | Source | Responsibility |
| --- | --- | --- | --- |
| Operational core & Web UI | [`embodied-ops[lerobot-dataset,web]`](https://github.com/pengyue-polaron/embodied-ops) `>=0.15.0,<0.16` | PyPI | Unified Web Workspace, guarded HTTP and MCP skills, `ThreadedCameraPreviewServer`, `IdleExportWorker`, `AtomicLeRobotEpisode`, and LeRobot v3/v2.1 mechanics |
| Optional `[camera]` | `opencv-python-headless`, `numpy`, `zstandard` | PyPI | Live V4L2 and RealSense capture owner and MJPEG preview |
| Optional `[dataset]` | `lerobot[dataset]`, `torch+cpu`, `torchvision+cpu`, `pandas`, system `ffmpeg`/`ffprobe` | PyPI + PyTorch CPU | Raw episode conversion into canonical LeRobotDataset v3.0 and on-demand v2.1 export |
| Optional `[sim]` | `mujoco`, `mink`, `daqp` | PyPI | MuJoCo physics twin, live Real2Sim mirror, and 7/14-DoF QP-IK |
| Real-time controller | `OpenArmCAN`, `orocos-kdl`, `Eigen`, `yaml-cpp` | System packages | Real-time SocketCAN FD control, KDL gravity and RNE feedforward, and F/T payload compensation |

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

</details>
