# VLAI L1 Runtime

Bimanual OpenArm teleoperation, synchronized LeRobot dataset collection, Web operator workspace, and VLA policy deployment on **Jetson Orin NX**.

<p>
  <img alt="C++17 · Python 3.12" src="https://img.shields.io/badge/Stack-C%2B%2B17_%C2%B7_Python_3.12-2C5E8A">
  <img alt="SocketCAN FD" src="https://img.shields.io/badge/Bus-SocketCAN_FD-2E7D6B">
  <a href="https://huggingface.co/docs/lerobot/index"><img alt="LeRobotDataset v3.0 | v2.1" src="https://img.shields.io/badge/LeRobotDataset-v3.0_%7C_v2.1-4A5568"></a>
</p>

<p align="center">
  <img src="docs/assets/openarm_oss/openarm_station_hero.png" alt="VLAI L1 bimanual OpenArm station" width="88%">
</p>

Runtime composition root for the **VLAI L1** bimanual OpenArm station: hardware configuration, SocketCAN FD bring-up, synchronized multi-sensor data collection, local Web workspace, and real-time policy execution—with zero closed-source X-Air SDK dependencies.

---

## Capabilities

- **150 Hz Open-Source Teleoperation**: Single-process C++17 controller (`openarm_unified_150hz`) driving 4 arms (32 Damiao MIT motors over 4 SocketCAN FD buses) with calibrated KDL gravity/RNE/friction feedforward, full-stroke gripper mapping, and desk-safe homing & reverse park.
- **Synchronized Data Collection**: Records joint states, actions, multi-view cameras, and **optional** 6-axis FT wrench / electronic scale into atomic LeRobot v3.0 datasets, with one-command v2.1 export.
- **Web Operator Workspace**: Lightweight browser console (`just panel` on `:8766`) with live camera streams, 4-arm telemetry, episode controls, real-time joint/gripper plots, and workflow execution.
- **VLA Policy Deployment**: Guarded right-arm task inference (`native/openarm_follower`) and 150 Hz bimanual policy execution (`OAP1` Unix socket).
- **7-DOF IK, Motion Planning & GraspGen**: MuJoCo Lie-group SE(3) QP-IK (`mink` + `daqp`, with hard joint/velocity/desk/self-collision barriers and coupled 14-DOF bimanual IK, plus pure-NumPy fallback), desk/self/obstacle collision checker, Cartesian & RRT-Connect planner, batch GraspGen candidate ranking, and hand-eye calibration (`configs/calibration/hand_eye.json`).
- **Sim2Real / Real2Sim Twin & Agent Skills**: 1:1 MuJoCo station twin (`configs/sim/openarm_station.xml`) speaking the exact `OAP1`/`VL1S` protocols, plus a guarded HTTP Skill Server (`:8780`) and zero-dep MCP tool bridge for LLM/VLM Agents.

---

## Repository Structure

```text
vlai-l1-runtime/
├── Justfile                                    # Operator commands (up, teleop, panel, collect, policy-*, task-*)
├── configs/
│   ├── system/vlai_l1.toml                     # CAN endpoints, cameras, optional FT/scale, Web & IPC ports
│   ├── openarm/calibrated_openarm_params.json  # Calibrated KDL dynamics, gains, FT payload, J8 limits, poses
│   ├── collection/                             # Collection contracts (default.toml, right_only.toml)
│   └── tasks/ & poses/ & inference/            # Task specs, start/park poses, remote policy server configs
├── native/openarm_follower/                    # C++17 open-source task runner (OpenArmCAN + KDL)
├── src/vlai_l1_runtime/
│   ├── teleoperation/                          # OpenArm OSS runtime, pure-SocketCAN Damiao probe, OAP1 client
│   ├── control/                                # 7-DOF IK, collision planner, GraspGen, MuJoCo twin, Skill Server & MCP
│   ├── collection/                             # Synchronized capture, optional FT/scale sources, LeRobot pipeline
│   ├── web_workspace.py & web_assets/          # React Web workspace + passive VL1S telemetry hub + MJPEG proxy
│   ├── camera_service.py & camera_ipc.py       # Persistent read-only camera bridge (:8088)
│   └── task_runtime.py & *_inference.py        # Policy supervision & remote inference clients
├── external/embodied-ops/                      # Hardware-agnostic dataset & operator panel contracts
└── tests/                                      # Hardware-free unit and contract tests (pytest + CTest)
```

| Layer | Responsibility |
| --- | --- |
| `openarm-oss` (`openarm_unified_150hz`) | Real-time 150 Hz C++17 SocketCAN FD loop, KDL dynamics, filtering, desk-safe homing/park |
| `vlai-l1-runtime` (this repo) | Station configs, camera/FT/scale collection, Web workspace, guarded task & policy orchestration |
| `embodied-ops` | Hardware-independent LeRobot dataset contracts, prompt registry, workflow process supervision |

Real-time C++ control communicates with Python and the Web UI strictly over non-blocking local Unix sockets (`VL1S`, `ADJUST_POSITION`, `OAP1`, `camera-bridge.sock`).

---

## Station Geometry & Bimanual Workspace

The robot sits on a **50.0 cm** pedestal **16.0 cm** behind the front edge of the **150.8 × 75.7 × 74.6 cm** work desk, placing the tabletop at `z = +24.6 cm` above the OpenArm base (`45.2 cm` below shoulder height `69.8 cm`).

- **How desk & pedestal height were selected**: Using MuJoCo forward kinematics over 150,000 valid poses within commissioned joint limits, we swept pedestal height against collision-free top-down tabletop manipulation area (requiring TCP within `0–14 cm` above the desk, wrist `≥ 5 cm` and elbow `≥ 14 cm` above the desk, and downward grasp pitch). Raising the pedestal above `50 cm` reduces reach across the tabletop; lowering it below `48.6 cm` crowds elbow and startup clearance. **`50.0 cm`** sits inside the optimal **`48.6–50.1 cm`** band.
- **Resulting bimanual workspace**: **`137 L`** left / **`136 L`** right collision-free 3D manipulation volume above the desk, with a **`43 L`** shared bimanual core (`0.40 m²` total tabletop reach and `0.11 m²` bimanual overlap spanning `X ∈ [17.5, 47.5] cm` × `Y ∈ [-22.5, +22.5] cm`).
- **Desk-safe startup & reverse park**: Because powered-off arms hang vertically behind the desk, startup (`--home-first`) tucks the arms back, curls them high above the desk edge (**+70.3 mm** 3D mesh clearance, **25.1 cm** max lateral reach), and reaches cleanly into Ready; shutdown (`--park-on-exit`) reverses the path back to vertical hang before verified 8/8 motor disable.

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

All commands run from `~/vlai-l1-runtime` on Jetson Orin NX.

```bash
# Build & offline verification (no motor power required)
just oss-build    # Build openarm_unified_150hz & native/openarm_follower (OpenArmCAN)
just oss-check    # C++ ctest, --check-only (FT on/off), and zero-X-Air ldd audit
just check        # Python pytest, ruff check, ruff format --check

# Teleoperation & Web workspace
just up           # Configure 4× CAN FD (1M/5M, USB-port verified) & read-only probe 32/32 motors
just teleop       # Start 150 Hz bimanual teleop (desk-safe homing + Ctrl-C reverse park)
just panel        # Open Web Workspace at http://<jetson-ip>:8766
just stop         # Graceful reverse park + verified 8/8 DISABLED (run twice to disable immediately)
```

Shortcuts: `just probe`, `just teleop-left`, `just teleop-right`, `just teleop-no-ft`.

### Data Collection (FT Sensor & Scale Optional)

```bash
just collect <exp> "<prompt>"           # Bimanual (cameras + FT + scale)
just collect-no-ft <exp> "<prompt>"     # Bimanual without FT/scale (also disables right FT payload comp)
just collect-right <exp> "<prompt>"     # Right-only (cameras + FT + scale)
just collect-right-no-ft <exp> "<prompt>"
just dataset-doctor <exp>               # Validate canonical LeRobot v3.0 dataset
just export-v21 <exp>                   # Export LeRobot v2.1 derivative
```

Sensors can also be toggled per profile (`record_ft = false` / `record_scale = false` in `configs/collection/*.toml`) or via `VLAI_COLLECT_NO_FT=1` / `VLAI_COLLECT_NO_SCALE=1`.

### Policy Execution

```bash
# Remote 4090 inference lifecycle (auto-start systemd unit + tunnel, auto-stop to free VRAM)
just infer-status                       # 4090 GPU memory + profile/tunnel status (pi0, unified, pour, wipe)
just infer-start unified                # Start 4090 service (30G cap) + SSH tunnel + WS handshake
just infer-stop unified                 # Stop 4090 service + close tunnel (or `just infer-stop all`)
just infer-run unified <cmd...>         # Auto-start 4090, run command, auto-stop on exit / Ctrl+C

# 150 Hz bimanual policy runner (OAP1 Unix DGRAM at /run/vlai-l1/openarm-policy.sock)
just policy-bimanual
just policy-bimanual-no-ft

# Guarded right-arm task inference (Pi0 / Unified / Pour / Contact on work-pc)
just task-check <task>
just task-start <task> <session_dir>
just task-status <session_dir>
just task-policy <session_dir>
just task-finish <session_dir>          # Return to start pose (hold torque)
just task-park <session_dir>            # Move to parking pose (hold torque)
just task-shutdown <session_dir>        # Disable motors and close session
```

### Sim2Real / Real2Sim Digital Twin & Agent Skills

```bash
# MuJoCo 1:1 digital twin (drop-in OAP1/VL1S virtual robot; also feeds Web Workspace)
just sim

# Real2Sim live mirror subscribing to physical robot VL1S telemetry
just sim-mirror

# Guarded Agent Skill HTTP server (:8780) — switch --backend between sim, real, dryrun
just skill-server sim                   # Physics simulation backend (default)
just skill-server real                  # Live 150 Hz OAP1 + VL1S (start `just policy-bimanual` first)
just skill-server real --real-mirror    # Real hardware + live MuJoCo Real2Sim mirror

# Zero-dependency MCP stdio tool bridge for LLM/VLM Agents (13 guarded tools, including coupled bimanual EEF)
just skill-mcp                          # In-process MuJoCo sim
just skill-mcp --skill-url http://127.0.0.1:8780
```

---

## Open-Source Stack Benchmarks (Before vs. After)

All measurements below are from live 4-arm powered hardware on Jetson Orin NX comparing the pre-tuning baseline against the calibrated 150 Hz open-source stack (**0 CAN overruns**, ~11% of 1 CPU core):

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
