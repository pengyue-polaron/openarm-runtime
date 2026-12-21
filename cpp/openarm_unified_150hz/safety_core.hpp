#pragma once

#include "calibrated_config.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace openarm_unified {

inline constexpr uint8_t kMotorDisabled = 0x0;
inline constexpr uint8_t kMotorEnabled = 0x1;
inline constexpr uint8_t kMotorErrorThreshold = 0x8;

// Project-level conservative motor torque envelopes (Nm): DM8009, DM8009, DM4340, DM4340, DM4310x3, DM4310(J8).
inline constexpr std::array<double, kTotalDof> kMaxSafeTauNm = {
    25.0, 25.0, 18.0, 18.0, 6.0, 6.0, 6.0, 3.0};
inline constexpr double kMaxSafeVelRadS = 12.0;

struct JawTorqueLimit {
    double ceiling_nm = 1.80;
    double step_down_nm = 1.50;
    double measured_threshold_nm = 1.95;

    bool enabled() const { return ceiling_nm > 0.0; }
};

inline JawTorqueLimit parse_jaw_torque_limit(const char* value) {
    if (!value) return {};
    // Only an explicit "0" may disable protection, never malformed input or underflow.
    if (std::strcmp(value, "0") == 0) return {0.0, 0.0, 0.0};
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (*end != '\0' || !std::isfinite(parsed) || parsed <= 0.0) {
        throw std::invalid_argument("OPENARM_GRIPPER_MAX_TAU_NM must be positive and finite or 0");
    }
    const double cap = std::clamp(parsed, 0.5, 2.5);
    return {cap, 0.85 * cap, cap + 0.15};
}

// With zero feedforward, scale both MIT terms together even when their signs cancel.
inline double jaw_gain_scale(double proportional, double derivative, double measured,
                             const JawTorqueLimit& limit = {}) {
    if (!limit.enabled()) return 1.0;
    const double demand = std::abs(proportional) + std::abs(derivative);
    const double ceiling = std::abs(measured) >= limit.measured_threshold_nm
                               ? limit.step_down_nm : limit.ceiling_nm;
    return demand > ceiling ? ceiling / demand : 1.0;
}

inline std::string damiao_fault_label(uint8_t code) {
    switch (code) {
        case 0x08: return "0x08 (over-voltage)";
        case 0x09: return "0x09 (under-voltage)";
        case 0x0A: return "0x0A (over-current)";
        case 0x0B: return "0x0B (MOS over-temperature)";
        case 0x0C: return "0x0C (coil/rotor over-temperature)";
        case 0x0D: return "0x0D (communication lost)";
        case 0x0E: return "0x0E (overload)";
        default: {
            char hex[5];
            std::snprintf(hex, sizeof(hex), "0x%02X", static_cast<unsigned>(code));
            return hex;
        }
    }
}

struct MotorFault {
    std::size_t joint = 0;  // One-based, zero if no hardware fault.
    uint8_t code = 0;

    bool thermal() const { return code == 0x0B || code == 0x0C; }
    std::string label() const { return joint == 8 ? "Gripper (J8)" : "J" + std::to_string(joint); }
};

struct AxisStatsSnapshot {
    uint64_t responses = 0;
    uint32_t malformed_frames = 0;
    uint32_t rejected_commands = 0;
    uint8_t error_code = 0;
    double q = 0.0;
    double dq = 0.0;
    double tau = 0.0;
};

struct ArmFrameSnapshot {
    uint64_t generation = 0;
    uint64_t monotonic_ns = 0;
    bool valid = false;
    std::array<double, kTotalDof> q{};
    std::array<double, kTotalDof> dq{};
    std::array<double, kTotalDof> tau{};
    std::array<uint8_t, kTotalDof> error_codes{};
};

// Missing policy packets are not motor feedback faults. A stream that has
// started and subsequently expires stays stopped even if queued packets arrive.
inline bool policy_stream_expired(const ArmFrameSnapshot& target, int64_t now_ns,
                                  double timeout_s) {
    return target.valid &&
           now_ns - static_cast<int64_t>(target.monotonic_ns) > static_cast<int64_t>(timeout_s * 1e9);
}

struct FrameBaseline {
    std::array<uint64_t, kTotalDof> responses{};
    std::array<uint32_t, kTotalDof> malformed_frames{};
};

enum class FrameCheckStatus {
    kPending,
    kComplete,
    kMalformedOrFault,
};

enum class ExpectedMotorState {
    kDisabled,
    kEnabled,
    kAnyNonFault,
};

// Validates that all 8 motors produced a FRESH, WELL-FORMED, FINITE reply with expected motor state.
inline FrameCheckStatus inspect_8axis_reply(const FrameBaseline& base,
                                            const std::array<AxisStatsSnapshot, kTotalDof>& cur,
                                            bool bus_ok,
                                            ExpectedMotorState expected_state,
                                            std::string* reason_out = nullptr,
                                            MotorFault* fault_out = nullptr) {
    if (fault_out) *fault_out = {};
    if (!bus_ok) {
        if (reason_out) *reason_out = "CAN BusStatus unhealthy (bus-off / overflow / write error)";
        return FrameCheckStatus::kMalformedOrFault;
    }
    bool all_received = true;
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        if (cur[i].malformed_frames > base.malformed_frames[i]) {
            if (reason_out) {
                *reason_out = "J" + std::to_string(i + 1) + " malformed CAN frame";
            }
            return FrameCheckStatus::kMalformedOrFault;
        }
        if (cur[i].responses <= base.responses[i]) {
            all_received = false;
            continue;
        }
        if (!std::isfinite(cur[i].q) || !std::isfinite(cur[i].dq) || !std::isfinite(cur[i].tau)) {
            if (reason_out) {
                *reason_out = "J" + std::to_string(i + 1) + " non-finite motor state";
            }
            return FrameCheckStatus::kMalformedOrFault;
        }
        if (cur[i].error_code >= kMotorErrorThreshold) {
            if (fault_out) *fault_out = {i + 1, cur[i].error_code};
            if (reason_out) {
                *reason_out = "J" + std::to_string(i + 1) + " motor hardware fault code " +
                              damiao_fault_label(cur[i].error_code);
            }
            return FrameCheckStatus::kMalformedOrFault;
        }
        if (expected_state == ExpectedMotorState::kDisabled && cur[i].error_code != kMotorDisabled) {
            if (reason_out) {
                *reason_out = "J" + std::to_string(i + 1) + " expected DISABLED(0), got " +
                              std::to_string(cur[i].error_code);
            }
            return FrameCheckStatus::kMalformedOrFault;
        }
        if (expected_state == ExpectedMotorState::kEnabled && cur[i].error_code != kMotorEnabled) {
            if (reason_out) {
                *reason_out = "J" + std::to_string(i + 1) + " expected ENABLED(1), got " +
                              std::to_string(cur[i].error_code);
            }
            return FrameCheckStatus::kMalformedOrFault;
        }
    }
    return all_received ? FrameCheckStatus::kComplete : FrameCheckStatus::kPending;
}

// Preflight validation of measured joint positions & velocities BEFORE enabling any motor.
inline bool validate_measured_pose(const std::array<double, kTotalDof>& q_rad,
                                   const std::array<double, kTotalDof>& dq_rad_s,
                                   const JointLimitsRad& limits,
                                   std::string* reason_out = nullptr) {
    constexpr double kMarginRad = 15.0 * (M_PI / 180.0);
    constexpr double kMaxStartupVelRadS = 2.5;
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        if (!std::isfinite(q_rad[i]) || !std::isfinite(dq_rad_s[i])) {
            if (reason_out) *reason_out = "J" + std::to_string(i + 1) + " non-finite pre-enable state";
            return false;
        }
        if (std::abs(dq_rad_s[i]) > kMaxStartupVelRadS) {
            if (reason_out) {
                *reason_out = "J" + std::to_string(i + 1) + " moving too fast at pre-enable (" +
                              std::to_string(dq_rad_s[i]) + " rad/s)";
            }
            return false;
        }
    }
    for (std::size_t i = 0; i < kArmDof; ++i) {
        if (q_rad[i] < limits.min_rad[i] - kMarginRad || q_rad[i] > limits.max_rad[i] + kMarginRad) {
            if (reason_out) {
                *reason_out = "J" + std::to_string(i + 1) + " pre-enable angle " +
                              std::to_string(q_rad[i] * 180.0 / M_PI) + " deg outside limits +/-15 deg";
            }
            return false;
        }
    }
    if (std::abs(q_rad[7] * 180.0 / M_PI) > 180.0) {
        if (reason_out) {
            *reason_out = "J8 abnormal gripper reading " + std::to_string(q_rad[7] * 180.0 / M_PI) + " deg";
        }
        return false;
    }
    return true;
}

// Final safety envelope gate executed immediately before encoding any MIT command to CAN.
inline bool validate_and_clamp_mit_command(const std::array<double, kTotalDof>& kp,
                                           const std::array<double, kTotalDof>& kd,
                                           const std::array<double, kTotalDof>& q,
                                           std::array<double, kTotalDof>& dq,
                                           std::array<double, kTotalDof>& tau,
                                           std::string* reason_out = nullptr) {
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        if (!std::isfinite(kp[i]) || !std::isfinite(kd[i]) || !std::isfinite(q[i]) ||
            !std::isfinite(dq[i]) || !std::isfinite(tau[i])) {
            if (reason_out) *reason_out = "Non-finite MIT command on J" + std::to_string(i + 1);
            return false;
        }
        if (kp[i] < 0.0 || kp[i] > 500.0 || kd[i] < 0.0 || kd[i] > 15.0) {
            if (reason_out) *reason_out = "Out-of-range MIT gain on J" + std::to_string(i + 1);
            return false;
        }
        dq[i] = std::clamp(dq[i], -kMaxSafeVelRadS, kMaxSafeVelRadS);
        tau[i] = std::clamp(tau[i], -kMaxSafeTauNm[i], kMaxSafeTauNm[i]);
    }
    return true;
}

inline double euclidean_dist_m(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// Enforces BOTH per-joint tracking error (28 deg) AND TCP Cartesian following error (100 mm).
inline bool check_tracking_envelope(const std::array<double, kTotalDof>& q_cmd,
                                    const std::array<double, kTotalDof>& q_meas,
                                    const std::array<double, 3>& tcp_cmd,
                                    const std::array<double, 3>& tcp_meas,
                                    const SafetyConfig& safety,
                                    double* ee_err_mm_out,
                                    std::string* reason_out = nullptr) {
    const double max_jnt_rad = safety.max_joint_tracking_error_deg * (M_PI / 180.0);
    for (std::size_t i = 0; i < kArmDof; ++i) {
        const double err = std::abs(q_cmd[i] - q_meas[i]);
        if (!std::isfinite(err) || err > max_jnt_rad) {
            if (reason_out) {
                *reason_out = "J" + std::to_string(i + 1) + " joint tracking error " +
                              std::to_string(err * 180.0 / M_PI) + " deg > " +
                              std::to_string(safety.max_joint_tracking_error_deg) + " deg";
            }
            return false;
        }
    }
    const double ee_m = euclidean_dist_m(tcp_cmd, tcp_meas);
    if (ee_err_mm_out) *ee_err_mm_out = ee_m * 1000.0;
    if (!std::isfinite(ee_m) || ee_m > safety.max_ee_following_error_m) {
        if (reason_out) {
            *reason_out = "TCP following error " + std::to_string(ee_m * 1000.0) + " mm > " +
                          std::to_string(safety.max_ee_following_error_m * 1000.0) + " mm";
        }
        return false;
    }
    return true;
}

inline double quintic_blend(double u) {
    u = std::clamp(u, 0.0, 1.0);
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
}

inline double quintic_blend_deriv(double u) {
    u = std::clamp(u, 0.0, 1.0);
    return 30.0 * u * u * (1.0 - u) * (1.0 - u);
}

inline double gripper_angle_from_frac(const GripperMapConfig& gm, double open_frac) {
    const double f = std::clamp(open_frac, 0.0, 1.0);
    return gm.closed_rad + f * (gm.open_rad - gm.closed_rad);
}

// Signed distance from a 3D point to the front work-desk forbidden half-box (X >= desk_front_x_m, Z <= desk_top_z_m).
// Positive = safe clearance outside desk; Negative = penetrating under/into desk!
inline double desk_signed_clearance_m(const std::array<double, 3>& pt,
                                      double desk_front_x_m,
                                      double desk_top_z_m) {
    const double dx = std::max(desk_front_x_m - pt[0], 0.0);
    const double dz = std::max(pt[2] - desk_top_z_m, 0.0);
    if (dx > 0.0 || dz > 0.0) {
        return std::sqrt(dx * dx + dz * dz);
    }
    return -std::min(pt[0] - desk_front_x_m, desk_top_z_m - pt[2]);
}

// Piece-wise quintic multi-waypoint evaluator for MuJoCo-verified desk-avoiding Home & Reverse Park trajectories.
// waypoints.size() == segment_durations_s.size() + 1 (at least 2 waypoints).
inline void eval_multi_waypoint_quintic(const std::vector<std::array<double, kTotalDof>>& waypoints,
                                        const std::vector<double>& seg_durations_s,
                                        double t_s,
                                        std::array<double, kTotalDof>& q_out,
                                        std::array<double, kTotalDof>& dq_out) {
    if (waypoints.empty()) {
        q_out.fill(0.0);
        dq_out.fill(0.0);
        return;
    }
    if (waypoints.size() == 1 || seg_durations_s.empty() || t_s <= 0.0) {
        q_out = waypoints.front();
        dq_out.fill(0.0);
        return;
    }
    double accum = 0.0;
    for (std::size_t seg = 0; seg < seg_durations_s.size() && seg + 1 < waypoints.size(); ++seg) {
        const double dur = std::max(0.05, seg_durations_s[seg]);
        if (t_s < accum + dur || seg + 2 == waypoints.size()) {
            const double u = std::clamp((t_s - accum) / dur, 0.0, 1.0);
            const double s = quintic_blend(u);
            const double ds = (u > 0.0 && u < 1.0) ? (quintic_blend_deriv(u) / dur) : 0.0;
            for (std::size_t i = 0; i < kTotalDof; ++i) {
                const double delta = waypoints[seg + 1][i] - waypoints[seg][i];
                q_out[i] = waypoints[seg][i] + s * delta;
                dq_out[i] = (i < kArmDof) ? ds * delta : 0.0;
            }
            return;
        }
        accum += dur;
    }
    q_out = waypoints.back();
    dq_out.fill(0.0);
}

inline double map_gripper_rad(double leader_rad, const GripperMapConfig& lead_map,
                              const GripperMapConfig& foll_map,
                              double min_rad, double max_rad) {
    double out = leader_rad;
    if (lead_map.enabled && foll_map.enabled) {
        const double span_l = lead_map.open_rad - lead_map.closed_rad;
        if (std::abs(span_l) >= 1e-4) {
            const double norm = std::clamp((leader_rad - lead_map.closed_rad) / span_l, 0.0, 1.0);
            out = foll_map.closed_rad + norm * (foll_map.open_rad - foll_map.closed_rad);
        }
    }
    return std::clamp(out, min_rad, max_rad);
}

// Calibrated leader feedforward torque (Kp=0, Kd=0):
// origin-fitted gravity + sub-threshold smooth Coulomb friction (Fo=0) - gentle virtual damping.
inline std::array<double, kTotalDof> compute_leader_torque(
    const LeaderArmConfig& cfg,
    const std::array<double, kArmDof>& gravity_nm,
    const std::array<double, kTotalDof>& dq_rad_s) {
    std::array<double, kTotalDof> tau{};
    for (std::size_t i = 0; i < kArmDof; ++i) {
        const double sub_fric = cfg.sub_friction_ratio * cfg.measured_fc_nm[i] *
                                std::tanh(cfg.sub_friction_tanh_k * dq_rad_s[i]);
        const double damp = -cfg.virtual_damping[i] * dq_rad_s[i];
        tau[i] = std::clamp(gravity_nm[i] + sub_fric + damp, -kMaxSafeTauNm[i], kMaxSafeTauNm[i]);
    }
    // Gripper J8 gets zero bias torque (no index-out-of-bounds bug, no spontaneous push).
    tau[7] = 0.0;
    return tau;
}

struct FollowerFilterState {
    bool initialized = false;
    bool has_prev_source = false;
    bool has_q_euro = false;
    uint64_t last_source_generation = 0;
    uint64_t last_source_ns = 0;
    std::array<double, kTotalDof> q_src_prev{};
    std::array<double, kArmDof> q_euro_filt{};
    std::array<double, kTotalDof> dq_filt{};
    std::array<double, kTotalDof> ddq_filt{};
    std::array<double, kTotalDof> q0_follower{};
};

struct FollowerStepOutput {
    bool fault = false;
    std::string fault_reason;
    std::array<double, kTotalDof> q_cmd{};
    std::array<double, kTotalDof> dq_cmd{};
    std::array<double, kArmDof> ddq_filt_arm{};
    bool aligned = false;
};

// Pure, unit-testable follower target preparation + step-jump kill switch + soft align + lead prediction.
inline FollowerStepOutput compute_follower_targets(
    const FollowerArmConfig& cfg,
    const GripperMapConfig& leader_gripper_map,
    const SafetyConfig& safety,
    const JointLimitsRad& limits,
    double nominal_hz,
    double elapsed_s,
    double source_age_s,
    const ArmFrameSnapshot& source_snap,
    const std::array<double, kTotalDof>& q_follower_now,
    FollowerFilterState& st,
    bool is_policy_mode = false) {
    FollowerStepOutput out;
    if (!source_snap.valid) {
        out.fault = true;
        out.fault_reason = "source snapshot not valid";
        return out;
    }
    if (!std::isfinite(source_age_s) || source_age_s > safety.bus_freshness_timeout_s) {
        out.fault = true;
        out.fault_reason = "source state stale (" + std::to_string(source_age_s * 1000.0) + " ms)";
        return out;
    }
    if (!st.initialized) {
        st.q0_follower = q_follower_now;
        st.dq_filt.fill(0.0);
        st.ddq_filt.fill(0.0);
        st.initialized = true;
    }

    const bool is_new_generation =
        (!st.has_prev_source) || (source_snap.generation != st.last_source_generation);

    // Single-tick corrupted step-jump kill switch (> max_joint_step_jump_deg between consecutive source frames).
    if (st.has_prev_source && is_new_generation) {
        const double max_step_rad = safety.max_joint_step_jump_deg * (M_PI / 180.0);
        for (std::size_t i = 0; i < kArmDof; ++i) {
            const double diff = std::abs(source_snap.q[i] - st.q_src_prev[i]);
            if (!std::isfinite(diff) || diff > max_step_rad) {
                out.fault = true;
                out.fault_reason = "corrupted source step jump on J" + std::to_string(i + 1) + " (" +
                                   std::to_string(diff * 180.0 / M_PI) + " deg > " +
                                   std::to_string(safety.max_joint_step_jump_deg) + " deg)";
                return out;
            }
        }
    }

    std::array<double, kTotalDof> q_tgt = source_snap.q;
    for (std::size_t i = 0; i < kArmDof; ++i) {
        q_tgt[i] = std::clamp(q_tgt[i], limits.min_rad[i], limits.max_rad[i]);
    }
    if (is_policy_mode) {
        q_tgt[7] = std::clamp(source_snap.q[7], cfg.gripper_min_rad, cfg.gripper_max_rad);
    } else {
        q_tgt[7] = map_gripper_rad(source_snap.q[7], leader_gripper_map, cfg.gripper_map,
                                   cfg.gripper_min_rad, cfg.gripper_max_rad);
    }

    if (elapsed_s < safety.soft_align_duration_s) {
        const double s = quintic_blend(elapsed_s / std::max(0.05, safety.soft_align_duration_s));
        for (std::size_t i = 0; i < kTotalDof; ++i) {
            out.q_cmd[i] = st.q0_follower[i] + s * (q_tgt[i] - st.q0_follower[i]);
            out.dq_cmd[i] = 0.0;
        }
        for (std::size_t i = 0; i < kArmDof; ++i) {
            st.q_euro_filt[i] = out.q_cmd[i];
        }
        st.has_q_euro = true;
        st.dq_filt.fill(0.0);
        st.ddq_filt.fill(0.0);
        out.ddq_filt_arm.fill(0.0);
        st.q_src_prev = source_snap.q;
        st.has_prev_source = true;
        st.last_source_generation = source_snap.generation;
        st.last_source_ns = source_snap.monotonic_ns;
        out.aligned = false;
        return out;
    }

    // Update velocity & acceleration filters ONLY on fresh source generations using measured dt.
    // Clean policy trajectories use light filtering (minimal phase lag); human teleop uses One-Euro + smoothing.
    double dt_s = 1.0 / std::max(1.0, nominal_hz);
    if (is_new_generation) {
        const double alpha_vel = is_policy_mode ? 0.85 : 0.42;
        const double alpha_acc = is_policy_mode ? 0.50 : 0.25;
        const double max_ddq = is_policy_mode ? 20.0 : 15.0;
        if (st.has_prev_source && source_snap.monotonic_ns > st.last_source_ns) {
            dt_s = std::clamp(static_cast<double>(source_snap.monotonic_ns - st.last_source_ns) / 1e9,
                              0.002, 0.025);
        }
        for (std::size_t i = 0; i < kArmDof; ++i) {
            const double dq_prev = st.dq_filt[i];
            st.dq_filt[i] = (1.0 - alpha_vel) * st.dq_filt[i] + alpha_vel * source_snap.dq[i];
            const double ddq_raw = std::clamp((st.dq_filt[i] - dq_prev) / dt_s, -max_ddq, max_ddq);
            st.ddq_filt[i] = (1.0 - alpha_acc) * st.ddq_filt[i] + alpha_acc * ddq_raw;
            if (!st.has_q_euro) {
                st.q_euro_filt[i] = q_tgt[i];
            } else if (!is_policy_mode) {
                // One-Euro adaptive low-pass: 4.5 Hz at rest (suppresses 7-12 Hz hand tremor & desk wobble),
                // ramps rapidly to >40 Hz during fast motion (beta=25) -> zero lag when moving fast!
                const double fc = 4.5 + 25.0 * std::abs(st.dq_filt[i]);
                const double tau_f = 1.0 / (2.0 * M_PI * fc);
                const double alpha_q = dt_s / (dt_s + tau_f);
                st.q_euro_filt[i] += alpha_q * (q_tgt[i] - st.q_euro_filt[i]);
            } else {
                st.q_euro_filt[i] = q_tgt[i];
            }
        }
        st.has_q_euro = true;
        st.q_src_prev = source_snap.q;
        st.has_prev_source = true;
        st.last_source_generation = source_snap.generation;
        st.last_source_ns = source_snap.monotonic_ns;
    }

    const double lead_dt = std::clamp(source_age_s, 0.0, 0.012) + 0.0025;
    for (std::size_t i = 0; i < kArmDof; ++i) {
        const double dq_abs = std::abs(st.dq_filt[i]);
        // Velocity-gated lead prediction & micro-tremor velocity attenuation in teleop:
        // full responsiveness above 0.30 rad/s; smoothly fades to 0 on abrupt stops & hover!
        double lead_gain = 0.0;
        double dq_out = st.dq_filt[i];
        if (!is_policy_mode) {
            const double speed_gate = quintic_blend((dq_abs - 0.08) / 0.22);
            lead_gain = cfg.teleop_lead_gain * speed_gate;
            // Attenuate tiny 7-12 Hz hand tremor velocity commands near rest while keeping full dq in motion.
            dq_out = st.dq_filt[i] * (0.25 + 0.75 * speed_gate);
        }
        out.dq_cmd[i] = std::clamp(dq_out, -kMaxSafeVelRadS, kMaxSafeVelRadS);
        out.ddq_filt_arm[i] = st.ddq_filt[i];
        const double q_base = is_policy_mode ? q_tgt[i] : st.q_euro_filt[i];
        out.q_cmd[i] = std::clamp(q_base + lead_gain * lead_dt * out.dq_cmd[i],
                                  limits.min_rad[i], limits.max_rad[i]);
    }
    // J8 gripper: position-only MIT tracking (dq_cmd=0 avoids wrong-sign outward push at endpoints).
    out.q_cmd[7] = q_tgt[7];
    out.dq_cmd[7] = 0.0;
    out.aligned = true;
    return out;
}

inline std::array<double, kTotalDof> assemble_follower_tau_ff(
    const FollowerArmConfig& cfg,
    const std::array<double, kArmDof>& gravity_nm,
    const std::array<double, kArmDof>& rne_dyn_nm,
    const std::array<double, kTotalDof>& dq_cmd,
    bool is_policy_mode = false) {
    const double dyn_scale = is_policy_mode ? cfg.rne_dyn_scale : cfg.teleop_rne_dyn_scale;
    const double fric_scale = is_policy_mode ? cfg.friction_ff_scale : cfg.teleop_friction_ff_scale;
    const double fric_tanh_k = is_policy_mode ? 10.0 : 4.0;  // Gentle zero-vel slope in teleop prevents negative damping!
    const double dyn_clip = is_policy_mode ? 8.0 : 6.0;
    std::array<double, kTotalDof> tau{};
    for (std::size_t i = 0; i < kArmDof; ++i) {
        const double dyn = std::clamp(dyn_scale * rne_dyn_nm[i], -dyn_clip, dyn_clip);
        const double fric = fric_scale * cfg.measured_fc_nm[i] * std::tanh(fric_tanh_k * dq_cmd[i]);
        tau[i] = std::clamp(gravity_nm[i] + dyn + fric, -kMaxSafeTauNm[i], kMaxSafeTauNm[i]);
    }
    tau[7] = 0.0;
    return tau;
}

// Exact 152-byte VL1S wire packet (<4sHBBQQ16d).
#pragma pack(push, 1)
struct Vl1sWirePacket {
    char magic[4];
    uint16_t version;
    uint8_t side_code;  // 0 = left, 1 = right
    uint8_t reserved;
    uint64_t source_sequence;
    uint64_t monotonic_ns;
    double leader_radians[kTotalDof];
    double follower_radians[kTotalDof];
};
#pragma pack(pop)
static_assert(sizeof(Vl1sWirePacket) == 152, "VL1S packet must be exactly 152 bytes");

inline bool encode_vl1s_packet(uint8_t side_code, uint64_t seq, uint64_t mono_ns,
                               const std::array<double, kTotalDof>& leader_q,
                               const std::array<double, kTotalDof>& follower_q,
                               Vl1sWirePacket& pkt) {
    if (side_code > 1) return false;
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        if (!std::isfinite(leader_q[i]) || !std::isfinite(follower_q[i])) return false;
    }
    std::memcpy(pkt.magic, "VL1S", 4);
    pkt.version = 1;
    pkt.side_code = side_code;
    pkt.reserved = 0;
    pkt.source_sequence = seq;
    pkt.monotonic_ns = mono_ns;
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        pkt.leader_radians[i] = leader_q[i];
        pkt.follower_radians[i] = follower_q[i];
    }
    return true;
}

// Phase accumulator for exact average 100 Hz publishing from 150 Hz control loop.
struct RateAccumulator {
    double phase = 0.0;
    double step = 100.0 / 150.0;

    explicit RateAccumulator(double target_hz, double source_hz)
        : phase(0.0), step(std::clamp(target_hz / std::max(1.0, source_hz), 0.0, 1.0)) {}

    bool tick() {
        phase += step;
        if (phase >= 1.0 - 1e-12) {
            phase -= 1.0;
            return true;
        }
        return false;
    }
};

// Collision-free 4-slot phase schedule (ns) inside a 150 Hz (6.667 ms) period:
// left_leader=0.00ms, right_follower=1.97ms, right_leader=3.33ms, left_follower=5.30ms.
struct FourBusScheduleNs {
    int64_t period_ns = 6666667;
    int64_t left_leader_offset_ns = 0;
    int64_t right_follower_offset_ns = 1966667;
    int64_t right_leader_offset_ns = 3333333;
    int64_t left_follower_offset_ns = 5300000;
};

inline FourBusScheduleNs compute_four_bus_schedule(double hz) {
    if (!std::isfinite(hz) || hz < 100.0 || hz > 155.0) {
        throw std::runtime_error("control_hz outside qualified staggered schedule range [100, 155] Hz");
    }
    FourBusScheduleNs s;
    s.period_ns = static_cast<int64_t>(std::llround(1e9 / hz));
    constexpr int64_t kLeaderToFollowerOffsetNs = 5300000;  // 5.30 ms (> 5.15 ms P99 RTT -> ~0.2 ms age)
    s.left_leader_offset_ns = 0;
    s.left_follower_offset_ns = kLeaderToFollowerOffsetNs % s.period_ns;
    s.right_leader_offset_ns = s.period_ns / 2;
    s.right_follower_offset_ns = (s.right_leader_offset_ns + kLeaderToFollowerOffsetNs) % s.period_ns;

    // Mathematically guarantee collision-free cyclic separation (>= 1.2 ms) across all 4 slots!
    const std::array<int64_t, 4> slots = {
        s.left_leader_offset_ns, s.right_follower_offset_ns,
        s.right_leader_offset_ns, s.left_follower_offset_ns};
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = i + 1; j < 4; ++j) {
            const int64_t d = std::abs(slots[i] - slots[j]);
            const int64_t cyclic_gap = std::min(d, s.period_ns - d);
            if (cyclic_gap < 1200000LL) {
                throw std::runtime_error("4-bus schedule collapsed (min cyclic gap < 1.2 ms)");
            }
        }
    }
    return s;
}

enum class SlotAction {
    kWait,
    kFire,
    kSkipOverrun,
};

// Pure testable slot evaluator: skips expired slots (> max_lateness_ns late) WITHOUT firing,
// preventing OS scheduling hiccups from collapsing 4 staggered CAN buses into a simultaneous burst!
inline SlotAction evaluate_slot_schedule(int64_t now_ns, int64_t& next_send_ns,
                                         int64_t period_ns, int64_t max_lateness_ns) {
    if (now_ns < next_send_ns) {
        return SlotAction::kWait;
    }
    if (now_ns - next_send_ns > max_lateness_ns) {
        const int64_t missed_periods = (now_ns - next_send_ns) / period_ns + 1;
        next_send_ns += missed_periods * period_ns;
        return SlotAction::kSkipOverrun;
    }
    next_send_ns += period_ns;
    return SlotAction::kFire;
}


// Async-signal-safe stop signal tracker with debounce:
// 1st SIGINT/SIGTERM initiates graceful park; duplicate signals within debounce_ns
// (e.g., parent sudo forwarding SIGINT right after pkill) are ignored so park is never
// accidentally aborted. A deliberate 2nd signal after debounce_ns triggers instant E-stop.
struct StopSignalTracker {
    static_assert(std::atomic<int>::is_always_lock_free, "int atomic must be lock-free");
    static_assert(std::atomic<int64_t>::is_always_lock_free, "int64_t atomic must be lock-free");

    // Store first_stop_ns before raising stop_count so main never observes requested() with count==0.
    std::atomic<int64_t> first_stop_ns{0};
    std::atomic<int> stop_count{0};

    void reset() noexcept {
        stop_count.store(0, std::memory_order_release);
        first_stop_ns.store(0, std::memory_order_release);
    }

    int record_signal(int64_t now_ns, int64_t debounce_ns = 300000000LL) noexcept {
        int cur = stop_count.load(std::memory_order_acquire);
        if (cur == 0) {
            first_stop_ns.store(now_ns, std::memory_order_release);
            if (stop_count.compare_exchange_strong(cur, 1, std::memory_order_acq_rel)) {
                return 1;
            }
        }
        const int64_t first = first_stop_ns.load(std::memory_order_acquire);
        if (first > 0 && (now_ns - first) >= debounce_ns) {
            return stop_count.fetch_add(1, std::memory_order_acq_rel) + 1;
        }
        return stop_count.load(std::memory_order_acquire);
    }

    bool requested() const noexcept {
        return stop_count.load(std::memory_order_acquire) > 0;
    }

    int count() const noexcept {
        return stop_count.load(std::memory_order_acquire);
    }
};

// Pure-math command for fault-isolated gentle viscous-damped gravity fade-out:
// Zero position stiffness (kp=0, so corrupted/missing encoders can never kick),
// smooth quintic fade of gravity compensation from 1.0 -> 0.0 over duration_s,
// viscous damping kd on J1..J7 to brake descent smoothly, and zero torque on Gripper J8.
struct FaultFadeCommand {
    std::array<double, kTotalDof> kp{};
    std::array<double, kTotalDof> kd{};
    std::array<double, kTotalDof> tau{};
    double gravity_scale = 0.0;
};

inline FaultFadeCommand compute_fault_fade_command(
    const std::array<double, kArmDof>& gravity_nm,
    double elapsed_s,
    double duration_s,
    bool is_leader) {
    constexpr std::array<double, kArmDof> kFollowerFadeKd = {4.5, 4.5, 4.0, 4.5, 1.2, 1.2, 1.0};
    constexpr std::array<double, kArmDof> kLeaderFadeKd = {2.4, 2.4, 2.0, 2.4, 0.5, 0.5, 0.4};
    const double dur = std::max(0.2, duration_s);
    const double u = std::clamp(elapsed_s / dur, 0.0, 1.0);
    const double alpha = 1.0 - quintic_blend(u);
    // Keep gentle viscous damping active until the very end, fading out in the final 15%.
    const double kd_scale = (u < 0.85) ? 1.0 : std::clamp((1.0 - u) / 0.15, 0.0, 1.0);
    FaultFadeCommand cmd{};
    cmd.gravity_scale = alpha;
    const auto& base_kd = is_leader ? kLeaderFadeKd : kFollowerFadeKd;
    for (std::size_t i = 0; i < kArmDof; ++i) {
        cmd.kp[i] = 0.0;
        cmd.kd[i] = base_kd[i] * kd_scale;
        const double g_i = std::isfinite(gravity_nm[i]) ? gravity_nm[i] : 0.0;
        cmd.tau[i] = std::clamp(alpha * g_i, -kMaxSafeTauNm[i], kMaxSafeTauNm[i]);
    }
    cmd.kp[7] = 0.0;
    cmd.kd[7] = 0.0;
    cmd.tau[7] = 0.0;
    return cmd;
}

}  // namespace openarm_unified
