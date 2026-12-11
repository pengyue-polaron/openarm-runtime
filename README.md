# OpenArm Runtime

Open-source **150 Hz** bimanual control, dynamics & F/T payload calibration, inline wrist F/T sensor kit, 3D digital twin, and LeRobot / VLA runtime for **OpenArm v1.0 / v1.1** (zero closed-source SDK dependencies).

<p>
  <a href="https://github.com/enactic/openarm_hardware"><img alt="OpenArm v1.0 / v1.1" src="https://img.shields.io/badge/OpenArm-v1.0_%2F_v1.1-1F4E79"></a>
  <img alt="C++17 · Python 3.12" src="https://img.shields.io/badge/Stack-C%2B%2B17_%C2%B7_Python_3.12-2C5E8A">
  <img alt="SocketCAN FD 150 Hz" src="https://img.shields.io/badge/Bus-SocketCAN_FD_150_Hz-2E7D6B">
  <a href="https://huggingface.co/docs/lerobot/index"><img alt="LeRobotDataset v3.0 | v2.1" src="https://img.shields.io/badge/LeRobotDataset-v3.0_%7C_v2.1-4A5568"></a>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_station_hero.png" alt="OpenArm Runtime bimanual station" width="88%">
</p>

- **150 Hz C++17 SocketCAN FD Control**: 4 arms (32 Damiao MIT motors), `4.94 ms` p50 RTT, **0 CAN overruns**, calibrated KDL gravity / RNE / friction feedforward, fault-isolated soft-landing, **3.5× lower J1–J7 RMS**, **6× lower hover jitter**, and **98%** usable gripper stroke.
- **Open-Source Wrist Hardware Kits**: Inline CNC **Hangkai HKVL-75B** F/T sensor adapters (`340 g` calibrated payload + `1 Mbps` RS-485), 4×M3 sandwiched fixed-31° **RealSense D405** mount (solid `26×26 mm` neck clearing the CNC gripper arch), and drop-in **Hybrid UMI Fin-Ray TPU 95A** compliant gripper jaws.
- **Unified Web Workspace & 3D Twin**: Browser workspace (`:8766`, powered by PyPI `embodied-ops[web]`) with up to 7 live cameras, Real2Sim Three.js twin + IK/FK planner, one-click Skill Server & Teleop controls, and two-stage raw capture + background LeRobot v3.0 export.
- **Data, IK & Policy Stack**: Two-stage raw recording + idle LeRobot v3.0 / v2.1 export, `mink` QP-IK (7-DOF / 14-DOF), collision planner, GraspGen, 150 Hz VLA policy runner (`OAP1`), and unified `embodied-ops` HTTP/MCP Agent Skills.

---

## Wrist F/T Sensor, D405 Camera Mount & Fin-Ray Jaws

Two CNC 6061 aluminum adapters mount a six-axis **Hangkai HKVL-75B** (`Ø75 × 31.5 mm`, ±200 N / ±8 N·m) inline between the OpenArm `link7` U-fork and DM4310 gripper (`+51.5 mm` axial, `0.34 kg` calibrated payload), with the **v2 Sandwiched Fixed-31° RealSense D405 Mount** clamped between the distal adapter and DM4310 by the same `4 × M3` bolts and drop-in **Hybrid UMI Fin-Ray TPU 95A** gripper jaws on the linear carriages.

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_installation.webp" alt="OpenArm wrist with inline Hangkai HKVL-75B F/T sensor and D405 camera" width="76%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_adapters.webp" alt="Dimensioned adapter STLs and inline wrist assembly" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_d405_sandwich_fixed31_showcase.webp" alt="OpenArm v2 sandwiched 2.5 mm flange fixed 31-degree D405 wrist camera mount" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_v1_finray_jaws_showcase.webp" alt="OpenArm v1 hybrid UMI Fin-Ray TPU 95A compliant gripper jaws" width="100%">
</p>

[F/T Assembly Guide & BOM](hardware/openarm_ft_sensor/README.md) · [D405 Wrist Camera Mounts](hardware/openarm_wrist_camera/README.md) · [Fin-Ray TPU Jaws](hardware/openarm_finray_jaws/README.md) · [HKVL Serial Protocol](docs/HKVL_SERIAL.md) · [OpenArm CAD](https://github.com/enactic/openarm_hardware) · [OpenArm URDF](https://github.com/enactic/openarm_description)

---

## Control Benchmarks (Before vs. After)

Live 4-arm OpenArm hardware on Jetson Orin NX (**3.5× lower J1–J7 RMS**: `1.46° → 0.42°`; **6.2× lower hover jitter**; **97.6% / 97.9%** gripper stroke). See [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md).

<p align="center">
  <img src="docs/assets/openarm_oss/fig1_baseline_vs_tuned.png" alt="Dynamics and tracking Before vs After" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig2_stability_and_gripper.png" alt="Hover stability and gripper calibration Before vs After" width="100%">
</p>

---

## Workspace & Desk-Safe Homing

`50.0 cm` pedestal (`z_desk = +24.6 cm`), **`137 L / 136 L`** collision-free reach (**`43 L`** bimanual overlap), and 3-stage desk-safe startup / reverse park (`+70.3 mm` mesh clearance).

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_workspace_3d.png" alt="3D bimanual reachable workspace" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig3_workspace_and_desk_height.png" alt="Tabletop workspace, pedestal height sweep, and homing profile" width="100%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_homing.gif" alt="Desk-safe startup homing and reverse park" width="76%">
</p>

---

## Quick Start

For a fresh clone on a workstation, Jetson Thor, or Jetson Orin NX (**Python 3.12+**, zero Git submodules; `embodied-ops` is installed from PyPI; C++17 build requires `cmake`, `g++`, `pkg-config`, `OpenArmCAN`, `orocos-kdl`, `kdl_parser`, `urdfdom`/`urdfdom_headers`, `yaml-cpp`, and `Eigen`):

```bash
uv sync --frozen                   # Add `--extra camera --extra dataset --extra sim` as needed
just oss-build && just oss-check   # Build C++17 150 Hz controller & offline CTest
```

### Dependencies & Package Boundaries

| Layer | Dependency | Source | Role |
|---|---|---|---|
| Core runtime & Web UI | [`embodied-ops[lerobot-dataset,web]`](https://github.com/pengyue-polaron/embodied-ops) (`>=0.14.4`) | PyPI | Unified Web Workspace (`:8766`), guarded HTTP/MCP skills, `ThreadedCameraPreviewServer`, `IdleExportWorker`, `AtomicLeRobotEpisode`, LeRobot v3/v2.1 validation & conversion |
| Optional `[camera]` | `opencv-python-headless`, `numpy`, `zstandard` | PyPI | Live V4L2/RealSense capture owner & `:8088` MJPEG preview |
| Optional `[dataset]` | `lerobot[dataset]`, `torch+cpu`, `torchvision+cpu`, `pandas` | PyPI + PyTorch CPU | Two-stage raw recording → canonical LeRobotDataset v3.0 export |
| Optional `[sim]` | `mujoco`, `mink`, `daqp` | PyPI | 1:1 MuJoCo twin, 3D Real2Sim mirror, and 7/14-DOF QP-IK |
| Real-time C++17 core | `OpenArmCAN`, `orocos-kdl`, `kdl_parser`, `urdfdom`, `yaml-cpp`, `Eigen` | System packages | `150 Hz` SocketCAN FD control, KDL gravity/RNE/friction & FT payload compensation |

For a new physical station, start from [`configs/examples/`](configs/examples/README.md) (set `[ft_sensor].enabled = false` to disable FT capture and right-arm 340 g payload comp).

```bash
# Hardware-free skill server & MCP (no CAN hardware or MuJoCo needed for dryrun)
just skill-server dryrun           # Or `just skill-server sim` (requires `--extra sim`)
just skill-mcp --skill-url http://127.0.0.1:8780

# Hardware bring-up, 150 Hz teleop & Web console (:8766)
just up
just teleop               # Desk-safe homing + Ctrl-C reverse park
just panel                # Web workspace + 3D Real2Sim twin
just stop                 # Graceful reverse park + motor disable

# Data collection (shipped config uses right-only cameras -> `data/datasets-right-only/`)
just collect-right <exp> "<prompt>"
just dataset-doctor-right <exp> && just export-v21-right <exp>
# (For bimanual collection once `wrist_left` is enabled in `openarm.toml`, use `just collect`.)

# Real policy & guarded skills (:8780 / MCP; start `just cameras start` for live :8088 snapshots)
just policy-bimanual               # 150 Hz OAP1 policy runner (see `just infer-*` for remote GPU)
just sim                           # 1:1 MuJoCo twin (`just sim-mirror` for live Real2Sim)
just skill-server real             # Add `--real-mirror` (requires `--extra sim`) for 3D mirror views
```

---

## Documentation & Layout

| Path | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layered architecture, `embodied-ops` v0.14 ownership map, camera IPC vs. preview split, and skill/MCP parity |
| [`hardware/openarm_ft_sensor/`](hardware/openarm_ft_sensor/README.md) | Hangkai HKVL-75B mounting guide, BOM, and CNC adapter STLs |
| [`hardware/openarm_wrist_camera/`](hardware/openarm_wrist_camera/README.md) | RealSense D405 wrist camera mounts (fixed 31° sandwiched STL + official OpenArm v1.1 STL/STEP) |
| [`hardware/openarm_finray_jaws/`](hardware/openarm_finray_jaws/README.md) | Drop-in hybrid UMI Fin-Ray TPU 95A compliant gripper jaws (rigid bases + symmetric TPU fingers) |
| [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md) | 150 Hz SocketCAN FD, MIT gains, KDL gravity/RNE/friction & 340 g FT payload model |
| [`docs/HKVL_SERIAL.md`](docs/HKVL_SERIAL.md) | HKVL-75B `1 Mbps` USB–RS-485 binary frame format & CLI capture |
| [`docs/DATASETS.md`](docs/DATASETS.md) | LeRobot v3.0 / v2.1 dataset schema & validation |
| [`configs/examples/`](configs/examples/README.md) | Portable station & collection config templates |
| `configs/openarm/` · `configs/sim/` | `calibrated_openarm_params.json`, `openarm_v10.urdf`, MuJoCo station MJCF |
| `src/openarm_runtime/` | Runtime package (original module & `/run/openarm/` socket names kept for compatibility) |
