# VLAI L1 Runtime (OpenArm OSS 150 Hz)

Open-source, zero-X-Air bimanual teleoperation, LeRobot v3 data collection, Galaxea-style Web workspace, and real-time VLA / Pi0 / Unified policy deployment for **OpenArm** on **Jetson Orin NX**.

<p align="center">
  <img src="docs/assets/openarm_oss/04_openarm_oss_summary_card.png" alt="OpenArm OSS 150 Hz Optimization Summary" width="100%">
</p>

---

## Architecture & Modularity

The runtime is cleanly separated into three hardware-isolated layers communicating over lightweight, non-blocking local Unix sockets so Web/Python overhead never jitters real-time CAN control:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 3 · Operator Interface & Workflows (Python + React Web Workspace) │
│   • Galaxea-style Web UI (`just panel` -> :8766)                        │
│   • Single-owner process supervisor (`embodied-ops`)                    │
│   • Synchronized LeRobot v3 collection (cameras + optional FT / scale)  │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ VL1S (100 Hz) / ADJUST_POSITION / OAP1  │ MJPEG / IPC
┌───────────────▼─────────────────────────────────────────▼───────────────┐
│ Layer 2 · Real-Time C++17 Control Kernel (100% Open-Source OpenArmCAN)  │
│   • `openarm_unified_150hz`: single-process 4-bus 32-motor 150 Hz loop  │
│     - Calibrated Orocos KDL gravity + RNE inertia + optional FT payload │
│     - One-Euro anti-wobble filter + J8 physical hard-stop mapping       │
│     - `v4` desk-safe compact homing & reverse park                      │
│   • `native/openarm_follower/vlai_l1_automatic_follower`: guarded       │
│     right-arm task/policy execution linked strictly to `OpenArmCAN`     │
└───────────────┬─────────────────────────────────────────────────────────┘
                │ Linux SocketCAN FD (1 Mbps / 5 Mbps, 4× PEAK PCAN-USB)
┌───────────────▼─────────────────────────────────────────────────────────┐
│ Layer 1 · Hardware (4× OpenArm / 32× Damiao MIT Motors + Cameras + FT)  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Key Configuration Single-Source Paths
- **System & CAN / Camera / Optional FT & Scale**: `configs/system/vlai_l1.toml`
- **Calibrated OpenArm Dynamics, Gains & Gripper Endpoints**: `configs/openarm/calibrated_openarm_params.json`
- **Collection Contracts**: `configs/collection/default.toml` (bimanual), `configs/collection/right_only.toml` (right-only)
- **Task & Policy Specs**: `configs/tasks/` and `configs/inference/`

---

## Real-Hardware Control & Safety Optimizations

All control binaries are verified offline with **zero `libxarm*` linkage** (`just oss-check`) and benchmarked on live 4-arm powered hardware on Jetson Orin NX:

| Metric | Result (Real Hardware) | What Was Optimized |
| --- | --- | --- |
| **Control Rate & Timing** | **150 Hz** across 4 CAN-FD buses (32 motors), **0 overruns**, ~11% of 1 CPU core | Unified single-thread C++17 loop with 4-slot staggered CAN scheduling (`SCHED_FIFO`) + pure-SocketCAN Damiao preflight probe |
| **Abrupt-Stop & Hover Micro-Tremor** | Hover jitter RMS **6.20× ↓** (left) / **5.85× ↓** (right); stop TCP peak **-20% / -31%** | Replaced fixed high-gain lead + steep `tanh(10·dq)` zero-velocity negative damping with adaptive One-Euro filter (`4.5 Hz` rest → `>40 Hz` motion), velocity-gated lead, `tanh(4·dq)`, and deadbeat `Kd` |
| **High-Speed Bimanual 7-Axis Tracking** | Left **0.295°** mean RMS (`3.97 mm` TCP), Right (w/ 340 g FT) **0.359°** mean RMS (static **0.049°**) | Calibrated KDL gravity + RNE dynamic feedforward (`0.85×`) + Coulomb/viscous friction feedforward (`0.65×`) |
| **Real Human Teleop & J8 Gripper** | Left TCP **1.27 mm** mean / **6.64 mm** peak; J8 stroke **42%/57% → 97.6%/97.9%** | Probed physical J8 hard stops across all 4 grippers and enabled calibrated linear full-stroke `gripper_map` with gentle `+0.31/+0.32 Nm` pinch hold |
| **Desk-Safe Homing & Reverse Park (`v4`)** | **+70.3 mm** 3D mesh desk clearance (`0` contacts), **-60.5%** lateral reach vs `v3` (`max |Y| = 25.1 cm`) | 4-phase compact bicep-curl homing (`--home-first`) and reverse park (`--park-on-exit`) verified in MuJoCo against exact RealDesk CAD and live 4-arm hardware |

### 1. Abrupt-Stop Wobble & Hover Micro-Tremor A/B Suppression
<p align="center">
  <img src="docs/assets/openarm_oss/01_ab_stop_wobble_suppression.png" alt="A/B Stop Wobble Suppression" width="100%">
</p>

### 2. Simultaneous 150 Hz Bimanual 7-Axis High-Speed Tracking
<p align="center">
  <img src="docs/assets/openarm_oss/02_bimanual_150hz_highspeed_tracking.png" alt="150 Hz Bimanual High-Speed Tracking" width="100%">
</p>

### 3. Live Human Teleoperation & Gripper (J8) Full-Stroke Calibration
<p align="center">
  <img src="docs/assets/openarm_oss/03_human_teleop_and_gripper_calibration.png" alt="Human Teleop and Gripper Calibration" width="100%">
</p>

### 4. MuJoCo-Verified `v4` Compact Desk-Safe Homing vs `v3`
<p align="center">
  <img src="docs/assets/openarm_oss/mujoco_v4_compact_vs_v3.png" alt="MuJoCo v4 Compact Desk-Safe Homing" width="100%">
</p>

---

## Daily Operator Commands (`just`)

All commands run from `~/vlai-l1-runtime` on Jetson Orin NX:

### Teleoperation & Health
| Command | Purpose |
| --- | --- |
| `just up` | Enforce physical USB-port CAN-FD (`1M/5M`) identity and passively probe all 32/32 motors (`MIT+DISABLED`). |
| `just probe` | Read-only 4-arm status check (never enables motors). |
| `just teleop` | Start 150 Hz OpenArm OSS bimanual teleop (`v4` desk-safe home + graceful reverse park + 100 Hz `VL1S`). |
| `just teleop-no-ft` | Same as `just teleop`, with right-arm 340 g FT payload gravity compensation disabled. |
| `just teleop-left` / `just teleop-right` | Single-side 150 Hz teleoperation. |
| `just stop` | Send graceful `SIGINT` (`v4` reverse park + verified 8/8 `DISABLED`); run twice to skip park for immediate disable. |

### Galaxea-Style Web Workspace & Data Collection
| Command | Purpose |
| --- | --- |
| `just panel` | Launch the Galaxea-style Web Workspace at `http://<jetson-ip>:8766` (**Overview** multi-camera + 4-arm status + episode buttons, **Signals & logs** live 20 Hz joint/gripper plots, **Operations**). |
| `just collect <exp> "<prompt>"` | Collect bimanual LeRobot v3 episodes (with cameras + FT + scale). |
| `just collect-no-ft <exp> "<prompt>"` | Collect bimanual episodes **without FT sensor or scale** (also disables right FT gravity comp). |
| `just collect-right <exp> "<prompt>"` | Collect right-only episodes (with FT + scale). |
| `just collect-right-no-ft <exp> "<prompt>"` | Collect right-only episodes **without FT sensor or scale**. |
| `just reset` / `just reset-right` | Run standalone `v4` alignment reset and verified disable. |
| `just dataset-doctor <exp>` / `just export-v21 <exp>` | Validate canonical LeRobot v3 dataset or export LeRobot v2.1 derivative. |

> **Optional FT & Scale Sensors**: FT (`HKVLCollectionSource`) and electronic scale (`ScaleCollectionSource`) are decoupled from the core visual-proprioceptive pipeline. Disable either per-config via `record_ft = false` / `record_scale = false` in any `configs/collection/*.toml`, or per-run via `VLAI_COLLECT_NO_FT=1` / `VLAI_COLLECT_NO_SCALE=1` (wrapped in `just collect-no-ft` and `just collect-right-no-ft`).

### Policy Execution & VLA Inference
| Command | Purpose |
| --- | --- |
| `just policy-bimanual` / `just policy-bimanual-no-ft` | Start 150 Hz bimanual policy runner (`--mode policy-exec`) listening on `/run/vlai-l1/openarm-policy.sock` (`OAP1` 152-byte Unix DGRAM, client in `vlai_l1_runtime.teleoperation.OpenArmBimanualPolicyClient`). |
| `just task-check <task>` | Validate a right-arm task definition offline. |
| `just task-start <task> <session>` | Start open-source `vlai_l1_automatic_follower`, move to saved start pose, and hold. |
| `just task-status <session>` | Inspect live owner state and arrival. |
| `just task-policy <session>` | Stream live Pi0 / Unified policy actions into the running session. |
| `just task-finish <session>` / `just task-park <session>` | Return smoothly to start pose or parking pose while holding torque. |
| `just task-shutdown <session>` | Explicitly disable Follower motors and close the session. |

### Offline Build & Zero-X-Air Audit
| Command | Purpose |
| --- | --- |
| `just oss-build` | Build and install `openarm_unified_150hz` + `build/openarm-follower/vlai_l1_automatic_follower` against `OpenArmCAN` (zero X-Air). |
| `just oss-check` | Run both C++ `ctest` suites, `--check-only` (FT on/off), and strict `ldd` audit confirming zero `libxarm*` / missing libraries. |
| `just check` | Run Python `pytest`, `ruff check`, and `ruff format --check`. |

---

## Inference Server Notes (`work-pc` / `asus4090`)

- Remote inference services live on `asus4090` (`work-pc` from Jetson); Jetson tmux tunnels expose local ports (`8808` Pi0, `8809` Unified, `8810` Pour Unified, `8811` Contact Unified).
- Use `just cameras status` / `just cameras start` for the persistent read-only camera service (`:8088`, proxied automatically into `just panel` at `:8766`).
- Use `just capture-start-pose-right <task>` (from teleop IPC) or `just capture-start-pose-right-idle <task>` (pure SocketCAN motion-free probe, zero X-Air) to record or refresh task start poses.
