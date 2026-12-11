# OpenArm 150 Hz Dynamics, Friction & F/T Payload Calibration

**OpenArm Runtime** replaces closed-source SDK wrappers with a single-process C++17 SocketCAN FD controller (`openarm_unified_150hz`) driving all four arms (32 Damiao MIT actuators across `can0`–`can3`) at **150 Hz** with calibrated KDL gravity, RNE inertia, static friction, and wrist F/T payload compensation.

All calibrated reference parameters live in [`configs/openarm/calibrated_openarm_params.json`](../configs/openarm/calibrated_openarm_params.json).

---

## 1. Real-Time 150 Hz SocketCAN FD Architecture

- **Bus settings**: CAN FD `1 Mbps` nominal / `5 Mbps` data bitrate, `txqueuelen = 1000`, `restart_ms = 100`, USB-port-verified `parentdev` binding.
- **Multi-bus phase staggering**: Enabled across the 4 PEAK PCAN-USB FD buses to avoid simultaneous USB bursts.
- **Measured 8-axis RTT on Jetson Orin NX**: `p50 = 4.94 ms`, `p95 = 5.06 ms`, `max = 5.27 ms` (inside the `6.67 ms` 150 Hz period, **0 CAN overruns**, ~11% of 1 CPU core).

---

## 2. Follower Control, KDL Dynamics & F/T Payload Compensation

### MIT Gain Tuning (Within Damiao `[0, 5]` `kd` Limit)

Damiao MIT motors clamp `kd` to `[0.0, 5.0]`. Gains are tuned per arm inside hardware limits, with slightly stiffer wrist axes (`J5`–`J7`) on the right follower to hold the 340 g inline F/T sensor assembly without oscillation:

| Arm | `kp` (`J1`–`J7`, `J8`) | `kd` (`J1`–`J7`, `J8`) | 150 Hz Fast 7-Axis Sine RMS | Static Hold RMS |
|---|---|---|---:|---:|
| Left follower (bare) | `[320, 320, 300, 320, 82, 96, 82, 18]` | `[5.0, 5.0, 4.9, 5.0, 1.25, 1.35, 1.25, 0.32]` | `0.291°` | `0.088°` |
| Right follower (+ HKVL-75B) | `[320, 320, 300, 320, 85, 108, 88, 18]` | `[5.0, 5.0, 5.0, 5.0, 1.35, 1.55, 1.35, 0.32]` | `0.303°` | `0.053°` |

### Gravity, Inertia & Static Friction Feedforward

- **KDL gravity scaling**: Per-joint `gravity_scale` on the left follower (`[1.199, 1.213, 1.078, 1.147, 1.080, 1.258, 1.124]`) and `bare_gravity_scale = 1.2924` on the right follower compensate for real link/harness/motor mass discrepancy against the nominal URDF (`configs/openarm/openarm_v10.urdf`).
- **RNE dynamic feedforward**: `rne_dyn_scale = 0.85` (teleop: `0.55` left, `0.65` right) with `teleop_lead_gain = 0.85`.
- **Static friction feedforward**: Measured per-joint breakaway torques (`measured_static_friction_nm`) scaled by `friction_ff_scale = 0.65` (teleop: `0.30`).
- **Inline F/T sensor payload model (`right_follower.extra_payload`)**:
  - Attached link: `xarm_right_hand`
  - Calibrated mass: **`0.3404 kg`** (Hangkai HKVL-75B + two CNC 6061 aluminum adapters + fasteners)
  - Calibrated CoM in hand frame: **`[0.0094, -0.0140, 0.0703] m`**
  - Diagonal inertia: **`[0.0018, 0.0018, 0.0018] kg·m²`**
  - **One-flag toggle**: Setting `[ft_sensor].enabled = false` in [`configs/system/openarm.toml`](../configs/system/openarm.toml) automatically disables both FT data capture and right-arm `extra_payload` compensation across `just teleop`, `just policy-bimanual`, and `just collect`.

<p align="center">
  <img src="assets/openarm_oss/fig1_baseline_vs_tuned.png" alt="Dynamics and tracking Before vs After" width="100%">
  <br>
  <em><strong>Figure 1. Dynamics &amp; tracking (Before vs. After).</strong> Calibrated KDL gravity + 340 g F/T payload + RNE inertia + friction feedforward cuts right-arm J1–J7 RMS by 3.5× (<code>1.46° → 0.42°</code>) and peak error by 4.4× (<code>6.76° → 1.52°</code>), reaching <code>0.295°</code> (left) and <code>0.359°</code> (right) during simultaneous 150 Hz bimanual tracking.</em>
</p>

---

## 3. Leader Gravity Compensation, Hover Stability & Gripper Calibration

- **Hands-off zero-drift leaders**: Per-joint `gravity_scale`, smooth sub-friction compensation (`sub_friction_ratio = 0.32`, `tanh_k = 5.0`), and joint-space `virtual_damping_nm_s_rad` (`[0.24, 0.24, 0.16, 0.16, 0.04, 0.05, 0.04]`) yield **0.04°–0.39°** (left) and **0.02°–0.09°** (right) max drift over 3 s hands-off holds.
- **Hover stability**: Adaptive One-Euro filtering + deadbeat damping cuts 7–11 Hz hover velocity jitter by **6.20×** (left: `8.3 → 1.3 °/s`) and **5.85×** (right: `8.1 → 1.4 °/s`), reducing worst post-stop TCP overshoot by 20% / 31%.
- **Physical hard-stop J8 gripper mapping**: Each arm's mechanical open/closed stops are measured and mapped linearly across the full usable range (expanding follower stroke from `41.9% / 55.7%` under naive 1:1 mapping to **`97.6% / 97.9%`** with steady `+0.31 / +0.32 Nm` closed pinch hold):

| Arm | Measured Physical Stops (`[closed, open]`) | Commissioned Map (`[closed, open]`) |
|---|---|---|
| Left follower | `[0.84°, -68.47°]` | `[2.0°, -67.0°]` |
| Right follower | `[5.63°, -66.00°]` | `[6.8°, -64.5°]` |
| Left leader | `[0.27°, -28.80°]` | `[-0.3°, -27.8°]` |
| Right leader | `[4.49°, -35.42°]` | `[3.8°, -34.2°]` |

<p align="center">
  <img src="assets/openarm_oss/fig2_stability_and_gripper.png" alt="Hover/stop stability and gripper stroke Before vs After" width="100%">
  <br>
  <em><strong>Figure 2. Stop/hover stability &amp; gripper calibration (Before vs. After).</strong> Adaptive One-Euro filtering and physical hard-stop gripper calibration.</em>
</p>

---

## 4. Desk-Safe Startup Homing & Reverse Park

Because unpowered OpenArm arms hang vertically behind the desk, `poses` in `calibrated_openarm_params.json` defines a desk-guarded 3-stage trajectory (`desk_front_x_m = 0.160`, `desk_top_z_m = 0.246`, `desk_clearance_margin_m = 0.045`):

1. **Startup (`--home-first`)**: `park` → `roll_out` (`1.1 s`) → `fold_high` (`1.2 s`, `+70.3 mm` 3D mesh clearance above the desk edge) → `ready` (`1.3 s`, 50% gripper open).
2. **Shutdown (`--park-on-exit` / `just stop`)**: Reverses cleanly (`park_retract` → `park_unfold` → `park_settle`) to vertical hang before verified 8/8 motor disable.

---

## 5. Adapting to Your Own OpenArm Hardware

When deploying on a different OpenArm v1.0 / v1.1 unit:

1. Start from [`configs/examples/station.example.toml`](../configs/examples/station.example.toml) and update CAN `parentdev` USB paths, camera IDs, and `[ft_sensor]` / `[scale]` flags.
2. Re-measure J8 gripper hard stops (`gripper_map`) before enabling closed pinch hold—leader and follower zero offsets vary by a few degrees per unit.
3. If you mount the [Hangkai HKVL-75B F/T sensor](../hardware/openarm_ft_sensor/README.md) on the left arm instead of (or in addition to) the right arm, move or duplicate the `extra_payload` block to `arms.left_follower` and update `xarm_left_hand` accordingly.
4. Adjust `poses.desk_front_x_m` and `poses.desk_top_z_m` (and [`configs/sim/station_layout.json`](../configs/sim/station_layout.json)) to match your pedestal and tabletop height before running `--home-first`.
