<h1 align="center">OpenArm Runtime</h1>

<p align="center">
  Native real-time bimanual control, dynamics calibration, open-source wrist hardware kits, and embodied-ops workflows for OpenArm.
</p>

<p align="center">
  <a href="https://github.com/enactic/openarm_hardware"><img alt="OpenArm v1.0 / v1.1" src="https://img.shields.io/badge/OpenArm-v1.0_%2F_v1.1-1F4E79"></a>
  <img alt="C++17 · Python 3.12" src="https://img.shields.io/badge/Stack-C%2B%2B17_%C2%B7_Python_3.12-2C5E8A">
  <img alt="SocketCAN FD" src="https://img.shields.io/badge/Bus-SocketCAN_FD-2E7D6B">
  <a href="https://huggingface.co/docs/lerobot/index"><img alt="LeRobotDataset v3.0 | v2.1" src="https://img.shields.io/badge/LeRobotDataset-v3.0_%7C_v2.1-4A5568"></a>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_station_hero.png" alt="OpenArm Runtime bimanual station" width="88%">
</p>

## Overview

`openarm-runtime` is the hardware control and operational runtime for bimanual OpenArm stations, built directly on [`embodied-ops`](https://github.com/pengyue-polaron/embodied-ops). It communicates directly with Damiao MIT motors over native C++17 SocketCAN FD with zero ROS dependencies and zero closed-source SDK requirements. All operational tooling above the actuator loop, including the unified Web Workspace, camera preview transport, LeRobot dataset export queue, and guarded HTTP and MCP skills, is shared through `embodied-ops`.

## Hardware Setup

A standard station mounts two seven-degree-of-freedom OpenArm follower arms alongside two leader arms on a rigid pedestal, paired with RealSense workspace and wrist cameras. To support contact-rich manipulation and clean visual observation, this repository also provides open-source mechanical kits for the distal wrist:

- **Inline Wrist F/T Sensor Kit**: Machined aluminum adapters mount a six-axis Hangkai HKVL-75B force-torque sensor inline between the wrist fork and gripper, with full payload compensation calibrated into the dynamics model.
- **Sandwiched D405 Wrist Camera Mount**: A rigid fixed-angle flange clamps an Intel RealSense D405 directly between the distal adapter and gripper using the same four bolts, keeping the camera neck clear of the gripper arch.
- **Hybrid UMI Fin-Ray Gripper Jaws**: Drop-in compliant TPU fingers mounted on rigid bases improve grasp conformity without sacrificing jaw alignment.

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_installation.webp" alt="OpenArm wrist with inline Hangkai HKVL-75B F/T sensor and D405 camera" width="76%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_adapters.webp" alt="Dimensioned adapter STLs and inline wrist assembly" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_d405_sandwich_fixed31_showcase.webp" alt="OpenArm v2 sandwiched fixed-angle D405 wrist camera mount" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_v1_finray_jaws_showcase.webp" alt="OpenArm hybrid UMI Fin-Ray compliant gripper jaws" width="100%">
</p>

Mechanical files and bills of materials: [F/T Assembly Guide](hardware/openarm_ft_sensor/README.md) · [D405 Wrist Camera Mounts](hardware/openarm_wrist_camera/README.md) · [Fin-Ray TPU Jaws](hardware/openarm_finray_jaws/README.md) · [HKVL Serial Protocol](docs/HKVL_SERIAL.md) · [OpenArm CAD](https://github.com/enactic/openarm_hardware) · [OpenArm URDF](https://github.com/enactic/openarm_description)

## Core Capabilities

- **Native Bimanual Control and Teleoperation**: A single C++17 SocketCAN FD loop drives all four arms with calibrated KDL gravity, inverse dynamics, and friction feedforward, fault-isolated soft landing, and desk-safe startup and reverse park routines.
- **Unified Web Workspace and 3D Twin**: Powered by `embodied-ops[web]`, the browser workspace brings together live camera views, a Real2Sim Three.js digital twin with interactive inverse kinematics, real-time joint signals, teleoperation and policy controls, and one-click Skill Server management.
- **Two-Stage Data Collection**: Live teleoperation records lightweight raw episodes without stalling the control loop, then exports canonical LeRobotDataset v3.0 and v2.1 derivatives automatically while idle via `embodied_ops.export_queue`.
- **Policy Inference, GraspGen, and Guarded Skills**: Run bimanual VLA policies over low-latency UDP, plan collision-free 7-DoF and 14-DoF trajectories with `mink` QP-IK, trigger GraspGen pick pipelines, and expose guarded skills over HTTP and MCP for AI agents.

## Optimizations Over the Official Stack

Factory control examples leave substantial performance on the table in tracking accuracy, hover stability, gripper range, and tabletop clearance. We replaced the baseline control loop with a tuned C++17 SocketCAN FD controller, identified per-joint dynamics and friction parameters on real hardware, calibrated the full gripper travel, and designed a staged homing and reverse-park sequence that clears the desk reliably.

| Metric | Official Baseline | OpenArm Runtime |
| --- | --- | --- |
| Control loop & bus timing | Uncalibrated baseline | 150 Hz SocketCAN FD, 4.94 ms p50 RTT, 0 overruns |
| J1–J7 tracking RMS error | 1.46° | **0.42°** (3.5× lower) |
| Hover stability jitter | Baseline | **6.2× lower** |
| Usable gripper stroke | Partial travel | **97.6% left / 97.9% right** |
| Desk-safe homing clearance | Manual positioning | **+70.3 mm** mesh clearance with staged reverse park |

<p align="center">
  <img src="docs/assets/openarm_oss/fig1_baseline_vs_tuned.png" alt="Dynamics and tracking comparison before and after calibration" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig2_stability_and_gripper.png" alt="Hover stability and gripper calibration before and after tuning" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_workspace_3d.png" alt="3D bimanual reachable workspace" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig3_workspace_and_desk_height.png" alt="Tabletop workspace, pedestal height sweep, and homing profile" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_homing.gif" alt="Desk-safe startup homing and reverse park" width="76%">
</p>

Full calibration methodology and hardware measurements are documented in [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md).

## Dependencies and Quick Start

`openarm-runtime` targets Python 3.12+ on Linux workstations, Jetson Thor, or Jetson Orin NX with zero Git submodules. Building the native C++17 controller requires `cmake`, `g++`, `pkg-config`, `OpenArmCAN`, `orocos-kdl`, `kdl_parser`, `urdfdom`, `urdfdom_headers`, `yaml-cpp`, and `Eigen`.

| Layer | Dependency | Source | Responsibility |
| --- | --- | --- | --- |
| Operational core & Web UI | [`embodied-ops[lerobot-dataset,web]`](https://github.com/pengyue-polaron/embodied-ops) `>=0.15.0` | PyPI | Unified Web Workspace, guarded HTTP and MCP skills, camera preview transport, background export worker, and LeRobot v3/v2.1 mechanics |
| Optional `[camera]` | `opencv-python-headless`, `numpy`, `zstandard` | PyPI | Live V4L2 and RealSense capture owner and MJPEG preview |
| Optional `[dataset]` | `lerobot[dataset]`, `torch+cpu`, `torchvision+cpu`, `pandas` | PyPI + PyTorch CPU | Raw episode conversion into canonical LeRobotDataset v3.0 |
| Optional `[sim]` | `mujoco`, `mink`, `daqp` | PyPI | MuJoCo digital twin, live Real2Sim mirror, and QP-IK planner |
| Real-time controller | `OpenArmCAN`, `orocos-kdl`, `Eigen`, `yaml-cpp` | System packages | Real-time SocketCAN FD control, gravity and RNE feedforward, and F/T payload compensation |

### Install and Build

```bash
uv sync --frozen                   # Add --extra camera --extra dataset --extra sim as needed
just oss-build && just oss-check   # Build the C++17 controller and run offline checks
```

For a new physical station, start from [`configs/examples/`](configs/examples/README.md).

### Common Workflows

```bash
# Hardware-free skill server and MCP bridge
just skill-server dryrun
just skill-mcp --skill-url http://127.0.0.1:8780

# Hardware bring-up, teleoperation, and Web Workspace
just up
just teleop               # Desk-safe ready posture and graceful reverse park on exit
just panel                # Launch the unified Web Workspace and 3D digital twin
just stop                 # Reverse park and disable motors

# Data collection and dataset validation
just collect-right <exp> "<prompt>"
just dataset-doctor-right <exp> && just export-v21-right <exp>

# Policy inference, simulation, and live agent skills
just policy-bimanual
just sim
just skill-server real
```

### Repository Map

| Path | Contents |
| --- | --- |
| `src/openarm_runtime/` | Python runtime package, Web Workspace integration, skills, IK, and collection |
| `configs/openarm/`, `configs/sim/` | Calibrated dynamics parameters, URDF, and MuJoCo station models |
| `hardware/` | Inline F/T adapter STLs, D405 wrist camera mounts, and Fin-Ray jaw designs |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layered architecture and `embodied-ops` ownership boundary |
| [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md) | Control loop tuning, friction identification, and payload modeling |
| [`docs/DATASETS.md`](docs/DATASETS.md) | LeRobot dataset schema and validation |
