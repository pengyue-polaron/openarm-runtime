#pragma once

#include <yaml-cpp/yaml.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>

namespace openarm_unified {

inline constexpr std::size_t kArmDof = 7;
inline constexpr std::size_t kTotalDof = 8;

struct PayloadConfig {
    bool enabled = false;
    std::string name;
    double mass_kg = 0.0;
    std::array<double, 3> com_in_hand_m{0.0, 0.0, 0.0};
    std::array<double, 3> inertia_diag_kgm2{0.0015, 0.0015, 0.0015};
};

struct GripperMapConfig {
    bool enabled = false;
    double closed_rad = 0.0;
    double open_rad = -1.0472;  // -60 deg default OpenArm stroke
};

struct LeaderArmConfig {
    std::string can_interface;
    std::string expected_parentdev;
    std::string side;
    std::array<double, kArmDof> gravity_scale{};
    std::array<double, kArmDof> measured_fc_nm{};
    double sub_friction_ratio = 0.35;
    double sub_friction_tanh_k = 12.0;
    std::array<double, kArmDof> virtual_damping{};
    GripperMapConfig gripper_map;
};

struct FollowerArmConfig {
    std::string can_interface;
    std::string expected_parentdev;
    std::string side;
    std::array<double, kTotalDof> kp{};
    std::array<double, kTotalDof> kd{};
    // Always normalized to 7-element array (whether JSON specifies gravity_scale[] or scalar bare_gravity_scale)
    std::array<double, kArmDof> gravity_scale{};
    std::array<double, kArmDof> measured_fc_nm{};
    double rne_dyn_scale = 0.85;
    double friction_ff_scale = 0.65;
    double teleop_friction_ff_scale = 0.50;
    double teleop_lead_gain = 0.85;
    double teleop_rne_dyn_scale = 0.45;
    double gripper_min_rad = -75.0 * (M_PI / 180.0);
    double gripper_max_rad = 15.0 * (M_PI / 180.0);
    PayloadConfig payload;
    GripperMapConfig gripper_map;
};

struct JointLimitsRad {
    std::array<double, kArmDof> min_rad{};
    std::array<double, kArmDof> max_rad{};
};

struct SafetyConfig {
    double max_ee_following_error_m = 0.10;
    double max_joint_tracking_error_deg = 28.0;
    double max_joint_step_jump_deg = 12.0;
    double bus_freshness_timeout_s = 0.10;
    double soft_align_duration_s = 1.5;
    JointLimitsRad left_limits;
    JointLimitsRad right_limits;
};

struct PosesConfig {
    bool desk_guard_enabled = true;
    double desk_front_x_m = 0.160;
    double desk_top_z_m = 0.246;
    double desk_clearance_margin_m = 0.045;
    double roll_duration_s = 0.8;
    double fold_duration_s = 1.2;
    double ready_duration_s = 1.4;
    double handoff_duration_s = 0.5;
    double park_retract_duration_s = 1.3;
    double park_unfold_duration_s = 1.2;
    double park_settle_duration_s = 0.7;
    double ready_gripper_open_frac = 0.5;
    double park_gripper_open_frac = 0.25;
    std::array<double, kArmDof> left_roll_out_rad{
        0.0, -22.0 * (M_PI / 180.0), -85.0 * (M_PI / 180.0), 5.0 * (M_PI / 180.0), 0.0, 0.0, 0.0};
    std::array<double, kArmDof> right_roll_out_rad{
        0.0, 22.0 * (M_PI / 180.0), 85.0 * (M_PI / 180.0), 5.0 * (M_PI / 180.0), 0.0, 0.0, 0.0};
    std::array<double, kArmDof> left_fold_high_rad{
        0.0, -24.0 * (M_PI / 180.0), -85.0 * (M_PI / 180.0), 108.0 * (M_PI / 180.0), 0.0, 0.0, 0.0};
    std::array<double, kArmDof> right_fold_high_rad{
        0.0, 24.0 * (M_PI / 180.0), 85.0 * (M_PI / 180.0), 108.0 * (M_PI / 180.0), 0.0, 0.0, 0.0};
    std::array<double, kArmDof> left_ready_rad{
        0.0, -18.0 * (M_PI / 180.0), 0.0, 86.0 * (M_PI / 180.0), 0.0, 0.0, 0.0};
    std::array<double, kArmDof> right_ready_rad{
        0.0, 18.0 * (M_PI / 180.0), 0.0, 86.0 * (M_PI / 180.0), 0.0, 0.0, 0.0};
    std::array<double, kArmDof> left_park_rad{
        0.0, -4.0 * (M_PI / 180.0), 0.0, 5.0 * (M_PI / 180.0), 0.0, 0.0, 0.0};
    std::array<double, kArmDof> right_park_rad{
        0.0, 4.0 * (M_PI / 180.0), 0.0, 5.0 * (M_PI / 180.0), 0.0, 0.0, 0.0};
};

struct UnifiedConfig {
    double control_hz = 150.0;
    double vl1s_publish_hz = 100.0;
    std::string leader_urdf;
    std::string follower_urdf;
    std::string root_link = "xarm_body_link0";
    SafetyConfig safety;
    PosesConfig poses;
    LeaderArmConfig left_leader;
    LeaderArmConfig right_leader;
    FollowerArmConfig left_follower;
    FollowerArmConfig right_follower;
};

namespace detail {

inline double read_finite_in_range(const YAML::Node& node, const char* key, double default_val,
                                   double min_val, double max_val) {
    const double v = (node && node[key]) ? node[key].as<double>() : default_val;
    if (!std::isfinite(v) || v < min_val || v > max_val) {
        throw std::runtime_error(std::string("Config key out of finite safe range: ") + key +
                                 " = " + std::to_string(v));
    }
    return v;
}

template <std::size_t N>
std::array<double, N> read_array(const YAML::Node& node, const char* key,
                                 double min_val = -1e6, double max_val = 1e6) {
    if (!node[key] || !node[key].IsSequence() || node[key].size() < N) {
        throw std::runtime_error(std::string("Missing or undersized array key: ") + key);
    }
    std::array<double, N> out{};
    for (std::size_t i = 0; i < N; ++i) {
        out[i] = node[key][i].as<double>();
        if (!std::isfinite(out[i]) || out[i] < min_val || out[i] > max_val) {
            throw std::runtime_error(std::string("Out-of-range/non-finite value in key: ") + key);
        }
    }
    return out;
}

inline JointLimitsRad read_limits_deg(const YAML::Node& node) {
    const auto lo_deg = read_array<kArmDof>(node, "min", -360.0, 360.0);
    const auto hi_deg = read_array<kArmDof>(node, "max", -360.0, 360.0);
    JointLimitsRad out{};
    constexpr double kDegToRad = M_PI / 180.0;
    for (std::size_t i = 0; i < kArmDof; ++i) {
        out.min_rad[i] = lo_deg[i] * kDegToRad;
        out.max_rad[i] = hi_deg[i] * kDegToRad;
        if (!(out.min_rad[i] < out.max_rad[i])) {
            throw std::runtime_error("Invalid joint limit: min >= max");
        }
    }
    return out;
}

inline GripperMapConfig read_gripper_map(const YAML::Node& n) {
    GripperMapConfig gm;
    if (n["gripper_map"] && n["gripper_map"].IsMap()) {
        const auto& m = n["gripper_map"];
        gm.enabled = m["enabled"].as<bool>(false);
        gm.closed_rad = read_finite_in_range(m, "closed_deg", 0.0, -180.0, 180.0) * (M_PI / 180.0);
        gm.open_rad = read_finite_in_range(m, "open_deg", -60.0, -180.0, 180.0) * (M_PI / 180.0);
    }
    return gm;
}

inline LeaderArmConfig read_leader(const YAML::Node& n) {
    LeaderArmConfig cfg;
    cfg.can_interface = n["can"].as<std::string>();
    cfg.expected_parentdev = n["parentdev"] ? n["parentdev"].as<std::string>() : "";
    cfg.side = n["side"].as<std::string>();
    cfg.gravity_scale = read_array<kArmDof>(n, "gravity_scale", 0.0, 2.5);
    cfg.measured_fc_nm = read_array<kArmDof>(n, "measured_static_friction_nm", 0.0, 5.0);
    cfg.sub_friction_ratio = read_finite_in_range(n, "sub_friction_ratio", 0.35, 0.0, 0.9);
    cfg.sub_friction_tanh_k = read_finite_in_range(n, "sub_friction_tanh_k", 12.0, 0.1, 100.0);
    cfg.virtual_damping = read_array<kArmDof>(n, "virtual_damping_nm_s_rad", 0.0, 2.0);
    cfg.gripper_map = read_gripper_map(n);
    return cfg;
}

inline FollowerArmConfig read_follower(const YAML::Node& n, bool disable_payload) {
    FollowerArmConfig cfg;
    cfg.can_interface = n["can"].as<std::string>();
    cfg.expected_parentdev = n["parentdev"] ? n["parentdev"].as<std::string>() : "";
    cfg.side = n["side"].as<std::string>();
    cfg.kp = read_array<kTotalDof>(n, "kp", 0.0, 500.0);
    cfg.kd = read_array<kTotalDof>(n, "kd", 0.0, 15.0);
    if (n["gravity_scale"] && n["gravity_scale"].IsSequence()) {
        cfg.gravity_scale = read_array<kArmDof>(n, "gravity_scale", 0.0, 2.5);
    } else if (n["bare_gravity_scale"]) {
        const double s = read_finite_in_range(n, "bare_gravity_scale", 1.0, 0.0, 2.5);
        cfg.gravity_scale.fill(s);
    } else {
        cfg.gravity_scale.fill(1.0);
    }
    cfg.measured_fc_nm = read_array<kArmDof>(n, "measured_static_friction_nm", 0.0, 5.0);
    cfg.rne_dyn_scale = read_finite_in_range(n, "rne_dyn_scale", 0.85, 0.0, 1.2);
    cfg.friction_ff_scale = read_finite_in_range(n, "friction_ff_scale", 0.65, 0.0, 1.0);
    cfg.teleop_friction_ff_scale = read_finite_in_range(n, "teleop_friction_ff_scale", 0.50, 0.0, 1.0);
    cfg.teleop_lead_gain = read_finite_in_range(n, "teleop_lead_gain", 0.85, 0.0, 1.5);
    cfg.teleop_rne_dyn_scale = read_finite_in_range(n, "teleop_rne_dyn_scale", 0.45, 0.0, 1.2);
    cfg.gripper_map = read_gripper_map(n);
    if (cfg.gripper_map.enabled) {
        cfg.gripper_min_rad = std::min(cfg.gripper_map.closed_rad, cfg.gripper_map.open_rad);
        cfg.gripper_max_rad = std::max(cfg.gripper_map.closed_rad, cfg.gripper_map.open_rad);
    } else if (n["gripper_limits_deg"] && n["gripper_limits_deg"].IsSequence() &&
               n["gripper_limits_deg"].size() >= 2) {
        const double lo = n["gripper_limits_deg"][0].as<double>();
        const double hi = n["gripper_limits_deg"][1].as<double>();
        if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi)) {
            throw std::runtime_error("Invalid gripper_limits_deg");
        }
        cfg.gripper_min_rad = lo * (M_PI / 180.0);
        cfg.gripper_max_rad = hi * (M_PI / 180.0);
    }
    if (!disable_payload && n["extra_payload"] && n["extra_payload"].IsMap()) {
        const auto& p = n["extra_payload"];
        cfg.payload.enabled = p["enabled"].as<bool>(true);
        cfg.payload.name = p["name"].as<std::string>("payload");
        cfg.payload.mass_kg = read_finite_in_range(p, "mass_kg", 0.0, 0.0, 3.0);
        cfg.payload.com_in_hand_m = read_array<3>(p, "com_in_hand_m", -0.5, 0.5);
        if (p["inertia_diag_kgm2"]) {
            cfg.payload.inertia_diag_kgm2 = read_array<3>(p, "inertia_diag_kgm2", 0.0, 0.5);
        }
    } else {
        cfg.payload.enabled = false;
    }
    return cfg;
}

inline std::string resolve_config_relative_path(
    const std::string& config_path, const std::string& raw_path) {
    namespace fs = std::filesystem;
    const fs::path p(raw_path);
    if (p.is_absolute() || fs::exists(p)) {
        return p.string();
    }
    const fs::path cfg_dir = fs::weakly_canonical(fs::path(config_path)).parent_path();
    for (const fs::path& cand : {
             cfg_dir / p,
             cfg_dir.parent_path().parent_path() / p,
             cfg_dir / p.filename(),
         }) {
        if (fs::exists(cand)) {
            return fs::weakly_canonical(cand).string();
        }
    }
    return raw_path;
}

}  // namespace detail

inline UnifiedConfig load_unified_config(const std::string& path, bool no_right_ft = false) {
    const YAML::Node root = YAML::LoadFile(path);
    UnifiedConfig cfg;
    cfg.control_hz = detail::read_finite_in_range(root["can_setup"], "control_hz", 150.0, 100.0, 155.0);
    cfg.leader_urdf = detail::resolve_config_relative_path(
        path, root["urdf_base"]["leader"].as<std::string>());
    cfg.follower_urdf = detail::resolve_config_relative_path(
        path, root["urdf_base"]["follower"].as<std::string>());
    cfg.root_link = root["urdf_base"]["root_link"].as<std::string>("xarm_body_link0");

    const auto& saf = root["safety"];
    cfg.safety.max_ee_following_error_m =
        detail::read_finite_in_range(saf, "max_ee_following_error_m", 0.10, 0.01, 0.50);
    cfg.safety.max_joint_tracking_error_deg =
        detail::read_finite_in_range(saf, "max_joint_tracking_error_deg", 28.0, 2.0, 90.0);
    cfg.safety.max_joint_step_jump_deg =
        detail::read_finite_in_range(saf, "max_joint_step_jump_deg", 12.0, 1.0, 45.0);
    cfg.safety.bus_freshness_timeout_s =
        detail::read_finite_in_range(saf, "bus_freshness_timeout_s", 0.10, 0.01, 1.0);
    cfg.safety.soft_align_duration_s =
        detail::read_finite_in_range(saf, "soft_align_duration_s", 1.5, 0.1, 10.0);
    cfg.safety.left_limits = detail::read_limits_deg(saf["limits_deg"]["left"]);
    cfg.safety.right_limits = detail::read_limits_deg(saf["limits_deg"]["right"]);

    if (root["poses"] && root["poses"].IsMap()) {
        const auto& po = root["poses"];
        constexpr double kDegToRad = M_PI / 180.0;
        cfg.poses.desk_guard_enabled = po["desk_guard_enabled"] ? po["desk_guard_enabled"].as<bool>() : true;
        cfg.poses.desk_front_x_m = detail::read_finite_in_range(po, "desk_front_x_m", 0.160, 0.05, 0.60);
        cfg.poses.desk_top_z_m = detail::read_finite_in_range(po, "desk_top_z_m", 0.246, -0.20, 0.60);
        cfg.poses.desk_clearance_margin_m =
            detail::read_finite_in_range(po, "desk_clearance_margin_m", 0.045, 0.0, 0.20);
        cfg.poses.roll_duration_s = detail::read_finite_in_range(po, "roll_duration_s", 0.8, 0.2, 5.0);
        cfg.poses.fold_duration_s = detail::read_finite_in_range(po, "fold_duration_s", 1.2, 0.3, 6.0);
        cfg.poses.ready_duration_s = detail::read_finite_in_range(po, "ready_duration_s", 1.4, 0.4, 8.0);
        cfg.poses.handoff_duration_s = detail::read_finite_in_range(po, "handoff_duration_s", 0.5, 0.1, 3.0);
        cfg.poses.park_retract_duration_s =
            detail::read_finite_in_range(po, "park_retract_duration_s", 1.3, 0.4, 8.0);
        cfg.poses.park_unfold_duration_s =
            detail::read_finite_in_range(po, "park_unfold_duration_s", 1.2, 0.3, 6.0);
        cfg.poses.park_settle_duration_s =
            detail::read_finite_in_range(po, "park_settle_duration_s", 0.7, 0.2, 5.0);
        cfg.poses.ready_gripper_open_frac =
            detail::read_finite_in_range(po, "ready_gripper_open_frac", 0.5, 0.0, 1.0);
        cfg.poses.park_gripper_open_frac =
            detail::read_finite_in_range(po, "park_gripper_open_frac", 0.25, 0.0, 1.0);
        auto read_pose_checked = [&](const YAML::Node& parent, const char* key,
                                     const JointLimitsRad& lim) -> std::array<double, kArmDof> {
            const auto deg = detail::read_array<kArmDof>(parent, key, -360.0, 360.0);
            std::array<double, kArmDof> rad{};
            for (std::size_t i = 0; i < kArmDof; ++i) {
                rad[i] = deg[i] * kDegToRad;
                if (rad[i] < lim.min_rad[i] || rad[i] > lim.max_rad[i]) {
                    throw std::runtime_error(std::string("Pose '") + key + "' J" + std::to_string(i + 1) +
                                             " outside joint limits");
                }
            }
            return rad;
        };
        if (po["roll_out_deg"] && po["roll_out_deg"].IsMap()) {
            cfg.poses.left_roll_out_rad = read_pose_checked(po["roll_out_deg"], "left", cfg.safety.left_limits);
            cfg.poses.right_roll_out_rad = read_pose_checked(po["roll_out_deg"], "right", cfg.safety.right_limits);
        }
        if (po["fold_high_deg"] && po["fold_high_deg"].IsMap()) {
            cfg.poses.left_fold_high_rad = read_pose_checked(po["fold_high_deg"], "left", cfg.safety.left_limits);
            cfg.poses.right_fold_high_rad = read_pose_checked(po["fold_high_deg"], "right", cfg.safety.right_limits);
        }
        if (po["ready_deg"] && po["ready_deg"].IsMap()) {
            cfg.poses.left_ready_rad = read_pose_checked(po["ready_deg"], "left", cfg.safety.left_limits);
            cfg.poses.right_ready_rad = read_pose_checked(po["ready_deg"], "right", cfg.safety.right_limits);
        }
        if (po["park_deg"] && po["park_deg"].IsMap()) {
            cfg.poses.left_park_rad = read_pose_checked(po["park_deg"], "left", cfg.safety.left_limits);
            cfg.poses.right_park_rad = read_pose_checked(po["park_deg"], "right", cfg.safety.right_limits);
        }
    }

    const auto& arms = root["arms"];
    cfg.left_leader = detail::read_leader(arms["left_leader"]);
    cfg.right_leader = detail::read_leader(arms["right_leader"]);
    cfg.left_follower = detail::read_follower(arms["left_follower"], false);
    cfg.right_follower = detail::read_follower(arms["right_follower"], no_right_ft);

    // Reject duplicate CAN interface assignments across the 4 configured arms.
    std::set<std::string> seen_can = {
        cfg.left_leader.can_interface,
        cfg.right_leader.can_interface,
        cfg.left_follower.can_interface,
        cfg.right_follower.can_interface,
    };
    if (seen_can.size() != 4) {
        throw std::runtime_error("Duplicate CAN interface detected across configured arms");
    }
    return cfg;
}

}  // namespace openarm_unified
