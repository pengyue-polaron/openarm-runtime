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

- **150 Hz C++17 SocketCAN FD Control**: 4 arms (32 Damiao MIT motors), `4.94 ms` p50 RTT, **0 CAN overruns**, calibrated KDL gravity / RNE / friction feedforward, **3.5× lower J1–J7 RMS**, **6× lower hover jitter**, and **98%** usable gripper stroke.
- **Inline Wrist F/T Sensor Kit**: Custom CNC adapter STLs for **Hangkai HKVL-75B** (between `link7` and DM4310 gripper) + calibrated **340 g** KDL payload compensation + `1 Mbps` RS-485 driver, toggleable via `[ft_sensor].enabled`.
- **1:1 MuJoCo Twin & Web Console**: Browser workspace (`:8766`) with live cameras, Real2Sim 3D twin, desk-safe startup homing / reverse park (`+70.3 mm` clearance), and 4-arm telemetry.
- **Data, IK & Policy Stack**: Synchronized LeRobot v3.0 capture (with v2.1 export), `mink` QP-IK (7-DOF / 14-DOF), collision planner, GraspGen, 150 Hz VLA policy runner (`OAP1`), and unified `embodied-ops` HTTP/MCP Agent Skills.

---

## Wrist F/T Sensor Kit (Hangkai HKVL-75B)

Two CNC 6061 aluminum adapters mount a six-axis **Hangkai HKVL-75B** (`Ø75 × 31.5 mm`, ±200 N / ±8 N·m) inline between the OpenArm `link7` U-fork and DM4310 gripper (`+51.5 mm` axial, `0.34 kg` calibrated payload), with RealSense D405 clamped on the gripper side.

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_installation.webp" alt="OpenArm wrist with inline Hangkai HKVL-75B F/T sensor and D405 camera" width="76%">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_ft_sensor_adapters.webp" alt="Dimensioned adapter STLs and inline wrist assembly" width="100%">
</p>

[Assembly Guide & BOM](hardware/openarm_ft_sensor/README.md) · [Proximal STL (6 mm)](hardware/openarm_ft_sensor/cad/wrist_to_hkvl75b_adapter.stl) · [Distal STL (14 mm)](hardware/openarm_ft_sensor/cad/hkvl75b_to_gripper_adapter.stl) · [HKVL Serial Protocol](docs/HKVL_SERIAL.md) · [OpenArm CAD](https://github.com/enactic/openarm_hardware) · [OpenArm URDF](https://github.com/enactic/openarm_description)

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

For a fresh clone on a workstation or Jetson Orin NX (C++ build requires `cmake`, `g++`, `pkg-config`, OpenArmCAN, `orocos-kdl`, `kdl_parser`, `urdfdom`/`urdfdom_headers`, `yaml-cpp`, and Eigen):

```bash
git submodule update --init --recursive
uv sync --dev                      # Add `--extra sim --extra camera --extra dataset` as needed
just oss-build && just oss-check   # Build C++17 150 Hz controller & offline CTest
uv run pytest -q                   # Hardware-free integration tests
```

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
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layered architecture, `embodied-ops` v0.13 ownership map, camera IPC vs. preview split, and skill/MCP parity |
| [`hardware/openarm_ft_sensor/`](hardware/openarm_ft_sensor/README.md) | Hangkai HKVL-75B mounting guide, BOM, and CNC adapter STLs |
| [`hardware/openarm_wrist_camera/`](hardware/openarm_wrist_camera/README.md) | RealSense D405 wrist camera mounts (fixed 31° sandwiched STL + official OpenArm v1.1 STL/STEP) |
| [`hardware/openarm_finray_jaws/`](hardware/openarm_finray_jaws/README.md) | Drop-in hybrid UMI Fin-Ray TPU 95A compliant gripper jaws (rigid bases + symmetric TPU fingers) |
| [`docs/DYNAMICS_AND_CALIBRATION.md`](docs/DYNAMICS_AND_CALIBRATION.md) | 150 Hz SocketCAN FD, MIT gains, KDL gravity/RNE/friction & 340 g FT payload model |
| [`docs/HKVL_SERIAL.md`](docs/HKVL_SERIAL.md) | HKVL-75B `1 Mbps` USB–RS-485 binary frame format & CLI capture |
| [`docs/DATASETS.md`](docs/DATASETS.md) | LeRobot v3.0 / v2.1 dataset schema & validation |
| [`configs/examples/`](configs/examples/README.md) | Portable station & collection config templates |
| `configs/openarm/` · `configs/sim/` | `calibrated_openarm_params.json`, `openarm_v10.urdf`, MuJoCo station MJCF |
| `src/openarm_runtime/` | Runtime package (original module & `/run/openarm/` socket names kept for compatibility) |
