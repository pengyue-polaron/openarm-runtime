# VLAI L1 Runtime

Bimanual OpenArm teleoperation, synchronized LeRobot dataset collection, Web operator workspace, and VLA policy deployment on **Jetson Orin NX**.

<p>
  <img alt="OpenArmCAN C++17" src="https://img.shields.io/badge/OpenArmCAN-C%2B%2B17_150Hz-0A7BBC">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB">
  <img alt="LeRobot v3.0 / v2.1" src="https://img.shields.io/badge/LeRobotDataset-v3.0_%7C_v2.1-FFD21E">
  <img alt="Zero X-Air" src="https://img.shields.io/badge/CAN_Stack-100%25_Open--Source-2D7A4F">
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_station_hero.png" alt="VLAI L1 bimanual OpenArm station in MuJoCo" width="90%">
</p>

This repository is the runtime composition root for the **VLAI L1** bimanual OpenArm station. It owns hardware configuration, CAN bring-up and motor probing, synchronized multi-sensor data collection, the local Web workspace, and policy execution—with zero closed-source X-Air SDK dependencies.

---

## What It Does

- **Bimanual 150 Hz Teleoperation**: Drives 4 OpenArm arms (32 Damiao MIT motors across 4 SocketCAN FD buses) through the unified open-source C++17 controller (`openarm_unified_150hz`), with calibrated KDL gravity/dynamics feedforward, J8 full-stroke gripper mapping, and desk-safe `v4` homing & reverse park.
- **Synchronized Data Collection**: Records joint states, actions, multi-view cameras, and **optional** 6-axis FT wrench / electronic scale readings directly into atomic LeRobot v3.0 datasets, with one-command export to LeRobot v2.1.
- **Web Operator Workspace**: Provides a lightweight browser console (`just panel` on `:8766`) with live camera streams, 4-arm online telemetry, one-click episode recording/reset controls, real-time joint/gripper plots, and dataset/hardware operations.
- **VLA Policy Deployment**: Supports both guarded right-arm task inference (`vlai_l1_automatic_follower` for Pi0 / Unified / Pour / Contact models) and 150 Hz bimanual policy execution (`OAP1` Unix socket interface).

---

## Modules & Repository Layout

```text
vlai-l1-runtime/
├── Justfile                           # Short operator commands (up, teleop, panel, collect, task-*, policy-*)
├── configs/
│   ├── system/vlai_l1.toml            # CAN endpoints, cameras, optional FT/scale ports, Web & IPC settings
│   ├── openarm/calibrated_openarm_params.json  # Calibrated KDL gravity/RNE, gains, FT payload, J8 endpoints
│   ├── collection/                    # Collection contracts (default.toml bimanual, right_only.toml)
│   ├── tasks/ & poses/                # Task definitions, start/park poses, prompt catalogs
│   └── inference/                     # Remote Pi0 / Unified / Pour / Contact server specs
├── native/openarm_follower/           # C++17 open-source right-arm task runner (OpenArmCAN + KDL, zero X-Air)
├── src/vlai_l1_runtime/
│   ├── teleoperation/                 # OpenArm OSS runtime manager, pure-SocketCAN Damiao probe, OAP1 bimanual client
│   ├── collection/                    # Synchronized live capture, optional FT/scale sources, LeRobot v3/v2.1 pipeline
│   ├── web_workspace.py & web_assets/ # Galaxea-style React Web workspace + passive VL1S telemetry hub + MJPEG proxy
│   ├── camera_service.py & camera_ipc.py  # Persistent read-only camera bridge & preview service (:8088)
│   ├── task_runtime.py & *_inference.py   # Guarded policy supervision & remote inference clients
│   └── cli.py                         # Unified CLI entry point
├── external/embodied-ops/             # Hardware-agnostic process supervisor, dataset & operator panel contracts
└── tests/                             # Hardware-free unit and contract tests (pytest + CTest)
```

### Package Boundaries

| Component | Responsibility |
| --- | --- |
| `vlai-l1-runtime` (this repo) | Station configs, camera/FT/scale collection, Web workspace, guarded task & policy orchestration |
| `openarm-oss` (`openarm_unified_150hz`) | Real-time 150 Hz C++17 SocketCAN FD motor loop, KDL dynamics, anti-wobble filtering, desk-safe homing/park |
| `embodied-ops` | Hardware-independent LeRobot v3/v2.1 contracts, prompt registry, single-owner workflow supervision |

All real-time control runs in C++17 and talks to Python/Web strictly over local non-blocking Unix sockets (`VL1S` state at 100 Hz, `ADJUST_POSITION` reset, `OAP1` policy targets, and `camera-bridge.sock`), so browser or Python activity never perturbs CAN timing.

---

## Quick Start

All commands run from `~/vlai-l1-runtime` on Jetson Orin NX.

### 1. Build & Offline Self-Check (No Motor Power Needed)

```bash
just oss-build    # Build openarm_unified_150hz & native/openarm_follower against OpenArmCAN
just oss-check    # Run C++ ctest, --check-only (FT on/off), and strict zero-X-Air ldd audit
just check        # Run Python pytest, ruff check, and ruff format --check
```

### 2. Daily Teleoperation & Web Workspace

```bash
just up           # Bring up 4× CAN FD (1M/5M, USB-port verified) & read-only probe 32/32 motors
just teleop       # Start 150 Hz bimanual teleop (v4 desk-safe homing + Ctrl-C reverse park)
just panel        # Launch Web Workspace at http://<jetson-ip>:8766
just stop         # Graceful v4 reverse park + verified 8/8 DISABLED (run twice to disable immediately)
```

Shortcuts: `just probe`, `just teleop-left`, `just teleop-right`, `just teleop-no-ft`.

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_v4_homing.gif" alt="OpenArm v4 desk-safe startup homing and reverse park animation" width="78%">
  <br>
  <em><strong>Desk-safe startup &amp; reverse park (<code>v4</code>).</strong> On startup (<code>--home-first</code>), arms tuck back behind the desk, curl high with +70.3 mm mesh clearance, and reach smoothly to Ready; on exit (<code>--park-on-exit</code>), they reverse cleanly back to vertical hang before verified 8/8 disable.</em>
</p>

### 3. Data Collection (FT Sensor & Scale Optional)

Both the 6-axis HKVL FT sensor and electronic scale are built in and recorded by default when installed, and can be disabled cleanly when detached:

```bash
# Standard collection (cameras + FT + scale)
just collect <experiment> "<exact prompt>"
just collect-right <experiment> "<exact prompt>"

# Without FT sensor or scale (also disables right-arm FT payload gravity compensation)
just collect-no-ft <experiment> "<exact prompt>"
just collect-right-no-ft <experiment> "<exact prompt>"

# Dataset validation & LeRobot v2.1 export
just dataset-doctor <experiment>
just export-v21 <experiment>
```

You can also toggle sensors per collection profile with `record_ft = false` / `record_scale = false` in `configs/collection/*.toml`, or via `VLAI_COLLECT_NO_FT=1` / `VLAI_COLLECT_NO_SCALE=1`.

### 4. Policy Execution & Inference

**Bimanual 150 Hz policy runner (`OAP1` socket):**
```bash
just policy-bimanual          # Listens on /run/vlai-l1/openarm-policy.sock (use OpenArmBimanualPolicyClient)
just policy-bimanual-no-ft    # Same without right-arm FT payload compensation
```

**Guarded right-arm task inference (Pi0 / Unified / Pour / Contact):**
```bash
just task-check <task>
just task-start <task> <session_dir>   # Opens CAN, moves to saved start pose, holds
just task-status <session_dir>
just task-policy <session_dir>         # Streams live policy actions
just task-finish <session_dir>         # Returns to start pose (keeps torque)
just task-park <session_dir>           # Moves smoothly to parking pose (keeps torque)
just task-shutdown <session_dir>       # Disables motors and closes session
```

Remote inference servers run on `asus4090` (`work-pc` from Jetson) via local SSH tunnels (`8808` Pi0, `8809` Unified, `8810` Pour, `8811` Contact). Persistent cameras are managed via `just cameras start|status|stop`.

---

## Control Stack Optimizations & Hardware Benchmarks

After migrating from the legacy closed-source X-Air stack to our open-source C++17 `OpenArmCAN` 150 Hz controller, we tuned tracking, damping, gripper mapping, and desk-safe trajectories directly on the 4-arm station:

- **Unified 150 Hz Scheduling**: Single-thread 4-slot staggered CAN-FD loop (`SCHED_FIFO`) across 32 motors with **0 overruns** (~11% of 1 CPU core) and verified parallel 8/8 `DISABLED` shutdown.
- **Abrupt-Stop & Hover Micro-Tremor Suppression**: Adaptive One-Euro filtering (`4.5 Hz` at rest → `>40 Hz` in motion), velocity-gated lead, `tanh(4·dq)` friction smoothing, and deadbeat `Kd` reduced hover jitter RMS by **6.20×** (left) / **5.85×** (right) and post-stop TCP overshoot by **20–31%**.
- **High-Speed Bimanual Tracking**: Calibrated Orocos KDL gravity + RNE inertia (`0.85×`) + friction feedforward achieved **0.295°** mean RMS (left, `3.97 mm` TCP) and **0.359°** mean RMS (right with 340 g FT, `0.049°` static hold).
- **Full-Stroke Gripper Calibration (J8)**: Probed physical hard stops on all 4 grippers and enabled linear full-stroke mapping, increasing usable follower travel from **42% / 57%** to **97.6% / 97.9%** with gentle `+0.31/+0.32 Nm` pinch hold.
- **Desk-Safe Compact Homing & Reverse Park (`v4`)**: 4-phase bicep-curl trajectory verified in MuJoCo against exact station CAD and live 4-arm runs, providing **+70.3 mm** 3D mesh clearance above the work desk with **60.5% less lateral sweep** than `v3` (`max |Y| = 25.1 cm`).

<p align="center">
  <img src="docs/assets/openarm_oss/fig1_baseline_vs_tuned.png" alt="Figure 1: Before vs After dynamics and 150 Hz tracking evaluation" width="100%">
  <br>
  <em><strong>Figure 1. Dynamics &amp; tracking (Before vs. After).</strong> (a–b) Real right-arm (340 g FT payload) tracking across Lift, 7-Axis Fast Sine, Static Hold, and Return: calibrated KDL gravity + FT payload + friction feedforward reduces mean J1–J7 RMS by 3.5× (1.46° → 0.42°) and peak error by 4.4× (6.76° → 1.52°). (c) Adding RNE inertia + friction refinement at 150 Hz further tightens simultaneous bimanual high-speed tracking to 0.295° (left) and 0.359° (right).</em>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig2_stop_and_hover.png" alt="Figure 2: Before vs After abrupt-stop settling and hover micro-tremor" width="100%">
  <br>
  <em><strong>Figure 2. Abrupt-stop &amp; hover stability (Before vs. After).</strong> Real-hardware A/B comparison of adaptive One-Euro filtering and deadbeat damping on abrupt stops and 7–11 Hz hover excitation: hover velocity jitter RMS drops by 6.20× (left: 8.3 → 1.3 °/s) and 5.85× (right: 8.1 → 1.4 °/s), while worst post-stop TCP peak decreases by 20% / 31%.</em>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/fig3_gripper_and_homing.png" alt="Figure 3: Before vs After gripper calibration and desk-safe homing" width="100%">
  <br>
  <em><strong>Figure 3. Gripper calibration &amp; desk-safe homing (Before vs. After).</strong> (a–b) Calibrating physical J8 hard stops expands realized follower stroke from 41.9% / 55.7% (1:1 map) to 97.6% / 97.9% with gentle +0.31 / +0.32 Nm closed pinch hold. (c) <code>v4</code> compact bicep-curl homing reduces lateral sweep by 60.5% vs. <code>v3</code> (63.5 → 25.1 cm) while maintaining +70.3 mm desk mesh clearance and 1.52 / 2.38 mm hands-off hold TCP RMS.</em>
</p>
