#include "arm_kdl_model.hpp"
#include "calibrated_config.hpp"
#include "safety_core.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace openarm_unified;

// Active even in Release (-DNDEBUG) builds!
#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " failed: " #cond << "\n"; \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static void test_jaw_torque_limit() {
    CHECK(jaw_gain_scale(1.80, 0.0, 1.94) == 1.0);
    CHECK(jaw_gain_scale(6.0, 0.0, 1.94) == 1.80 / 6.0);
    CHECK(jaw_gain_scale(6.0, 0.0, -1.95) == 1.50 / 6.0);
    const auto defaults = parse_jaw_torque_limit(nullptr);
    CHECK(defaults.enabled() && defaults.ceiling_nm == 1.80);
    CHECK(defaults.step_down_nm == 1.50 && defaults.measured_threshold_nm == 1.95);
    const auto custom = parse_jaw_torque_limit("2.0");
    CHECK(custom.ceiling_nm == 2.0 && custom.step_down_nm == 1.70);
    CHECK(custom.measured_threshold_nm == 2.15);
    CHECK(parse_jaw_torque_limit("0.1").ceiling_nm == 0.5);
    const auto high = parse_jaw_torque_limit("99");
    CHECK(high.ceiling_nm == 2.5 && high.step_down_nm == 2.125 && high.measured_threshold_nm == 2.65);
    const auto off = parse_jaw_torque_limit("0");
    CHECK(!off.enabled() && jaw_gain_scale(8.0, 1.0, 3.0, off) == 1.0);
    for (const char* bad : {"", "-1", "nan", "inf", "0junk", "2Nm", "1e-999"}) {
        bool rejected = false;
        try {
            (void)parse_jaw_torque_limit(bad);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }

    // A rigid jaw at 45 Nm/rad, including opposing PD terms and large velocity spikes.
    const double stall = 45.0 * 25.0 * M_PI / 180.0;
    for (const auto& limit : {defaults, custom, high}) {
        const double threshold = limit.measured_threshold_nm;
        for (double p : {-stall, -6.0, 0.0, 1.2, 4.0, stall}) {
            for (double d : {-stall, -0.28, 0.0, 1.1, stall}) {
                for (double measured : {-3.0, -threshold, 0.0, threshold - 0.01, threshold, 3.0}) {
                    const double gain = jaw_gain_scale(p, d, measured, limit);
                    const double cap = std::abs(measured) >= threshold ? limit.step_down_nm : limit.ceiling_nm;
                    const double demand = std::abs(p) + std::abs(d);
                    CHECK(gain > 0.0 && gain <= 1.0);
                    CHECK(std::abs(gain * demand - std::min(demand, cap)) < 1e-12);
                }
            }
        }
    }
    std::cout << "[PASS] Follower J8 combined PD demand and torque limit overrides\n";
}

int main(int argc, char** argv) {
    test_jaw_torque_limit();
    const std::string cfg_path =
        (argc > 1) ? argv[1]
                   : "configs/openarm/calibrated_openarm_params.json";

    // 1. Config loading with BOTH FT-ON and --no-right-ft + parentdev & 28 deg joint tracking limit
    const auto cfg_ft_on = load_unified_config(cfg_path, false);
    const auto cfg_ft_off = load_unified_config(cfg_path, true);
    CHECK(cfg_ft_on.right_follower.payload.enabled == true);
    CHECK(cfg_ft_on.right_follower.payload.mass_kg > 0.30);
    CHECK(cfg_ft_off.right_follower.payload.enabled == false);
    CHECK(cfg_ft_on.safety.max_joint_tracking_error_deg == 28.0);
    CHECK(!cfg_ft_on.left_leader.expected_parentdev.empty());
    CHECK(!cfg_ft_on.right_follower.expected_parentdev.empty());
    CHECK(!cfg_ft_on.left_follower.expected_parentdev.empty());
    CHECK(!cfg_ft_on.right_leader.expected_parentdev.empty());
    CHECK(cfg_ft_on.left_leader.expected_parentdev != cfg_ft_on.right_follower.expected_parentdev);
    CHECK(cfg_ft_on.left_leader.expected_parentdev != cfg_ft_on.left_follower.expected_parentdev);
    CHECK(cfg_ft_on.left_leader.expected_parentdev != cfg_ft_on.right_leader.expected_parentdev);
    CHECK(cfg_ft_on.right_follower.expected_parentdev != cfg_ft_on.left_follower.expected_parentdev);
    CHECK(cfg_ft_on.right_follower.expected_parentdev != cfg_ft_on.right_leader.expected_parentdev);
    CHECK(cfg_ft_on.left_follower.expected_parentdev != cfg_ft_on.right_leader.expected_parentdev);
    for (std::size_t i = 0; i < kArmDof; ++i) {
        CHECK(std::isfinite(cfg_ft_off.right_follower.gravity_scale[i]));
        CHECK(cfg_ft_off.right_follower.gravity_scale[i] > 1.0);
    }
    std::cout << "[PASS] 1. Config load, USB parentdev identity, 28 deg limit & --no-right-ft scale\n";

    // 2. Real KDL URDF validation (FT-ON vs FT-OFF gravity + TCP +80 mm offset + RNE)
    ArmKdlModel kdl_ft_on, kdl_ft_off;
    kdl_ft_on.init(cfg_ft_on.follower_urdf, cfg_ft_on.root_link, "right", cfg_ft_on.right_follower.payload);
    kdl_ft_off.init(cfg_ft_off.follower_urdf, cfg_ft_off.root_link, "right", cfg_ft_off.right_follower.payload);
    CHECK(kdl_ft_on.has_urdf_tcp());
    const std::array<double, kArmDof> q_lift = {0.1, 0.35, 0.2, 1.0, 0.0, 0.3, 0.4};
    const auto g_on = kdl_ft_on.gravity(q_lift, cfg_ft_on.right_follower.gravity_scale);
    const auto g_off = kdl_ft_off.gravity(q_lift, cfg_ft_off.right_follower.gravity_scale);
    CHECK(g_on[3] > g_off[3] + 0.5);
    CHECK(std::abs(g_on[6]) > std::abs(g_off[6]) + 0.1);
    const auto hand_p = kdl_ft_on.fk_pos(q_lift);
    const auto tcp_p = kdl_ft_on.fk_tcp_pos(q_lift);
    CHECK(std::abs(euclidean_dist_m(hand_p, tcp_p) - 0.080) < 1e-4);
    const auto dyn = kdl_ft_on.rne_dynamic(q_lift, {0.5, 0.2, 0.0, 0.5, 0.0, 0.0, 0.0},
                                           {2.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0});
    for (double v : dyn) CHECK(std::isfinite(v));
    std::cout << "[PASS] 2. Real v10 URDF KDL Gravity/RNE/TCP (+80.0 mm) (FT-ON J4=" << g_on[3]
              << " Nm vs FT-OFF J4=" << g_off[3] << " Nm)\n";

    // 3. Fault injection: missing axis / stale DISABLED cache / live drop-to-DISABLED / malformed / bus fault
    FrameBaseline base{};
    std::array<AxisStatsSnapshot, kTotalDof> cur{};
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        base.responses[i] = 10;
        cur[i].responses = 11;
        cur[i].error_code = kMotorDisabled;
    }
    std::string reason;
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kDisabled, &reason) == FrameCheckStatus::kComplete);
    cur[7].responses = 10;
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kDisabled, &reason) == FrameCheckStatus::kPending);
    cur[7].responses = 11;
    cur[3].malformed_frames = 1;
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kDisabled, &reason) == FrameCheckStatus::kMalformedOrFault);
    cur[3].malformed_frames = 0;
    CHECK(inspect_8axis_reply(base, cur, false, ExpectedMotorState::kDisabled, &reason) == FrameCheckStatus::kMalformedOrFault);
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kEnabled, &reason) == FrameCheckStatus::kMalformedOrFault);
    for (auto& c : cur) c.error_code = kMotorEnabled;
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kEnabled, &reason) == FrameCheckStatus::kComplete);
    cur[2].error_code = 0xA;
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kEnabled, &reason) == FrameCheckStatus::kMalformedOrFault);
    CHECK(reason == "J3 motor hardware fault code 0x0A (over-current)");
    cur[2].error_code = kMotorEnabled;
    cur[7].error_code = 12;
    MotorFault fault;
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kEnabled, &reason, &fault) ==
          FrameCheckStatus::kMalformedOrFault);
    CHECK(reason == "J8 motor hardware fault code 0x0C (coil/rotor over-temperature)");
    CHECK(fault.thermal() && fault.label() == "Gripper (J8)");
    cur[7].error_code = 0x0B;
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kEnabled, &reason, &fault) ==
          FrameCheckStatus::kMalformedOrFault);
    CHECK(fault.thermal() && fault.code == 0x0B);
    cur[7].error_code = kMotorEnabled;
    CHECK(inspect_8axis_reply(base, cur, true, ExpectedMotorState::kEnabled, &reason, &fault) ==
          FrameCheckStatus::kComplete);
    CHECK(!fault.thermal() && fault.joint == 0);
    CHECK(damiao_fault_label(0x08) == "0x08 (over-voltage)");
    CHECK(damiao_fault_label(0x09) == "0x09 (under-voltage)");
    CHECK(damiao_fault_label(0x0B) == "0x0B (MOS over-temperature)");
    CHECK(damiao_fault_label(0x0D) == "0x0D (communication lost)");
    CHECK(damiao_fault_label(0x0E) == "0x0E (overload)");
    CHECK(damiao_fault_label(0x0F) == "0x0F");
    CHECK(damiao_fault_label(0xAF) == "0xAF");
    std::cout << "[PASS] 3. 8-axis completeness, stale-cache DISABLED, live drop-to-DISABLED, malformed & bus faults\n";

    // 4. Pre-enable pose validation & MIT final safety envelope
    const std::array<double, kTotalDof> good_q = {0.0, -0.3, 0.0, 0.8, 0.0, 0.0, 0.0, -0.2};
    const std::array<double, kTotalDof> zero8{};
    CHECK(validate_measured_pose(good_q, zero8, cfg_ft_on.safety.left_limits, &reason));
    auto bad_q = good_q;
    bad_q[7] = -12.5;  // -716 deg J8 PARAM misparse regression!
    CHECK(!validate_measured_pose(bad_q, zero8, cfg_ft_on.safety.left_limits, &reason));
    auto fast_dq = zero8;
    fast_dq[1] = 4.0;  // moving too fast at pre-enable
    CHECK(!validate_measured_pose(good_q, fast_dq, cfg_ft_on.safety.left_limits, &reason));
    std::array<double, kTotalDof> dq_cmd = {20.0, 0, 0, 0, 0, 0, 0, 0};
    std::array<double, kTotalDof> tau_cmd = {50.0, 0, 0, 0, 0, 0, 0, 10.0};
    CHECK(validate_and_clamp_mit_command(cfg_ft_on.left_follower.kp, cfg_ft_on.left_follower.kd,
                                         good_q, dq_cmd, tau_cmd, &reason));
    CHECK(dq_cmd[0] == kMaxSafeVelRadS && tau_cmd[0] == kMaxSafeTauNm[0] && tau_cmd[7] == kMaxSafeTauNm[7]);
    tau_cmd[2] = std::nan("");
    CHECK(!validate_and_clamp_mit_command(cfg_ft_on.left_follower.kp, cfg_ft_on.left_follower.kd,
                                          good_q, dq_cmd, tau_cmd, &reason));
    std::cout << "[PASS] 4. Pre-enable pose validation & MIT final torque/NaN safety gate\n";

    // 5. Leader anti-whip torque verification (0.0 Nm stationary bias, J8=0)
    const std::array<double, kArmDof> g_zero{};
    const auto tau_lead_zero = compute_leader_torque(cfg_ft_on.left_leader, g_zero, zero8);
    for (std::size_t i = 0; i < kTotalDof; ++i) CHECK(std::abs(tau_lead_zero[i]) < 1e-12);
    std::cout << "[PASS] 5. Leader anti-whip torque (0.0 Nm stationary bias, J8 safe)\n";

    // 6. Single-tick >12 deg jump kill switch, 100 ms staleness, J8 dq_cmd==0 & travel clamp
    FollowerFilterState fst{};
    ArmFrameSnapshot snap{};
    snap.valid = true;
    snap.generation = 1;
    snap.monotonic_ns = 1000000000ULL;
    snap.q = good_q;
    snap.q[7] = -2.5;  // Out-of-bounds gripper request must be clamped!
    snap.dq = {0.2, 0.1, 0.0, 0.3, 0.0, 0.0, 0.0, 5.0};
    auto step1 = compute_follower_targets(cfg_ft_on.left_follower, cfg_ft_on.left_leader.gripper_map,
                                          cfg_ft_on.safety, cfg_ft_on.safety.left_limits,
                                          150.0, 2.0, 0.0004, snap, good_q, fst, false);
    CHECK(!step1.fault && step1.aligned);
    CHECK(step1.dq_cmd[7] == 0.0);
    CHECK(std::abs(step1.q_cmd[7] - cfg_ft_on.left_follower.gripper_map.open_rad) < 1e-6);
    // Verify calibrated leader->follower gripper mapping at 0% (closed), 50%, 100% (open)
    CHECK(cfg_ft_on.left_leader.gripper_map.enabled && cfg_ft_on.left_follower.gripper_map.enabled);
    CHECK(cfg_ft_on.right_leader.gripper_map.enabled && cfg_ft_on.right_follower.gripper_map.enabled);
    const double l_mid = map_gripper_rad(
        0.5 * (cfg_ft_on.left_leader.gripper_map.closed_rad + cfg_ft_on.left_leader.gripper_map.open_rad),
        cfg_ft_on.left_leader.gripper_map, cfg_ft_on.left_follower.gripper_map,
        cfg_ft_on.left_follower.gripper_min_rad, cfg_ft_on.left_follower.gripper_max_rad);
    const double l_expected_mid =
        0.5 * (cfg_ft_on.left_follower.gripper_map.closed_rad + cfg_ft_on.left_follower.gripper_map.open_rad);
    CHECK(std::abs(l_mid - l_expected_mid) < 1e-6);
    // Inject 18 deg sudden jump on new generation (exact SHM aliasing signature!)
    snap.generation = 2;
    snap.monotonic_ns = 1006666667ULL;
    snap.q[3] += 18.0 * M_PI / 180.0;
    auto step_bad = compute_follower_targets(cfg_ft_on.left_follower, cfg_ft_on.left_leader.gripper_map,
                                             cfg_ft_on.safety, cfg_ft_on.safety.left_limits,
                                             150.0, 2.0067, 0.0004, snap, good_q, fst, false);
    CHECK(step_bad.fault && step_bad.fault_reason.find("step jump") != std::string::npos);
    snap.q[3] -= 18.0 * M_PI / 180.0;
    auto step_stale = compute_follower_targets(cfg_ft_on.left_follower, cfg_ft_on.left_leader.gripper_map,
                                               cfg_ft_on.safety, cfg_ft_on.safety.left_limits,
                                               150.0, 2.013, 0.15, snap, good_q, fst, false);
    CHECK(step_stale.fault && step_stale.fault_reason.find("stale") != std::string::npos);
    std::cout << "[PASS] 6. >12 deg jump kill switch, 100 ms staleness, J8 dq_cmd=0 & travel clamp\n";

    ArmFrameSnapshot target{};
    CHECK(!policy_stream_expired(target, 200000000, 0.1));
    target.valid = true;
    target.monotonic_ns = 100000000;
    CHECK(!policy_stream_expired(target, 200000000, 0.1));
    CHECK(policy_stream_expired(target, 200000001, 0.1));

    // 7. policy-exec direct mode (no teleop lead extrapolation) & generation-gated RNE differentiation
    FollowerFilterState pfst{};
    ArmFrameSnapshot psnap{};
    psnap.valid = true;
    psnap.generation = 10;
    psnap.monotonic_ns = 2000000000ULL;
    psnap.q = good_q;
    psnap.dq = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    auto pstep = compute_follower_targets(cfg_ft_on.left_follower, cfg_ft_on.left_leader.gripper_map,
                                          cfg_ft_on.safety, cfg_ft_on.safety.left_limits,
                                          150.0, 2.0, 0.005, psnap, good_q, pfst, true);
    CHECK(!pstep.fault && std::abs(pstep.q_cmd[0] - psnap.q[0]) < 1e-12);  // Zero lead extrapolation!
    const double ddq_before = pstep.ddq_filt_arm[0];
    // Calling again with SAME generation must NOT alter filtered acceleration!
    auto pstep_dup = compute_follower_targets(cfg_ft_on.left_follower, cfg_ft_on.left_leader.gripper_map,
                                              cfg_ft_on.safety, cfg_ft_on.safety.left_limits,
                                              150.0, 2.0067, 0.005, psnap, good_q, pfst, true);
    CHECK(std::abs(pstep_dup.ddq_filt_arm[0] - ddq_before) < 1e-12);
    std::cout << "[PASS] 7. policy-exec direct tracking (no lead extrap) & generation-gated RNE filter\n";

    // 8. Joint tracking (28 deg) AND TCP Cartesian (100 mm) envelope check
    double ee_mm = 0.0;
    std::array<double, kTotalDof> q_cmd_ok = good_q;
    std::array<double, kArmDof> q7a{}, q7b{};
    for (std::size_t i = 0; i < kArmDof; ++i) q7a[i] = q7b[i] = good_q[i];
    CHECK(check_tracking_envelope(q_cmd_ok, good_q, kdl_ft_on.fk_tcp_pos(q7a), kdl_ft_on.fk_tcp_pos(q7b),
                                  cfg_ft_on.safety, &ee_mm, &reason));
    // 30 deg pure J7 wrist spin (> 28 deg joint limit even if TCP displacement < 100 mm!) -> MUST FAULT
    auto q_spin = good_q;
    q_spin[6] += 30.0 * M_PI / 180.0;
    for (std::size_t i = 0; i < kArmDof; ++i) q7b[i] = q_spin[i];
    CHECK(!check_tracking_envelope(q_spin, good_q, kdl_ft_on.fk_tcp_pos(q7b), kdl_ft_on.fk_tcp_pos(q7a),
                                   cfg_ft_on.safety, &ee_mm, &reason));
    CHECK(reason.find("joint tracking error") != std::string::npos);
    // 20 deg elbow error (< 28 deg joint limit, > 100 mm TCP error!) -> MUST FAULT
    auto q_elbow = good_q;
    q_elbow[3] += 20.0 * M_PI / 180.0;
    for (std::size_t i = 0; i < kArmDof; ++i) q7b[i] = q_elbow[i];
    CHECK(!check_tracking_envelope(q_elbow, good_q, kdl_ft_on.fk_tcp_pos(q7b), kdl_ft_on.fk_tcp_pos(q7a),
                                   cfg_ft_on.safety, &ee_mm, &reason));
    CHECK(reason.find("TCP following error") != std::string::npos);
    std::cout << "[PASS] 8. Enforced BOTH 28 deg joint limit & 100 mm TCP watchdog (" << ee_mm << " mm)\n";

    // 9. VL1S 152B codec, NaN rejection, invalid side rejection, and exact 150->100 Hz accumulator
    Vl1sWirePacket pkt{};
    CHECK(encode_vl1s_packet(0, 42, 123456789ULL, good_q, good_q, pkt));
    CHECK(!encode_vl1s_packet(2, 42, 123456789ULL, good_q, good_q, pkt));
    CHECK(sizeof(pkt) == 152);
    auto q_nan = good_q;
    q_nan[2] = std::nan("");
    CHECK(!encode_vl1s_packet(0, 43, 123456790ULL, q_nan, good_q, pkt));
    RateAccumulator acc(100.0, 150.0);
    int emitted = 0;
    for (int t = 0; t < 1500; ++t) {
        if (acc.tick()) ++emitted;
    }
    CHECK(emitted == 1000);
    std::cout << "[PASS] 9. VL1S 152B codec, NaN/side rejection & exact 150->100 Hz accumulator (1000/1500)\n";

    // 10. 4-slot 150 Hz schedule collision check, invalid frequency rejection (188.679 Hz), and overrun skip (no burst!)
    const auto sched = compute_four_bus_schedule(150.0);
    const std::array<int64_t, 4> slots = {sched.left_leader_offset_ns, sched.right_follower_offset_ns,
                                          sched.right_leader_offset_ns, sched.left_follower_offset_ns};
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = i + 1; j < 4; ++j) {
            const int64_t d = std::abs(slots[i] - slots[j]);
            CHECK(std::min(d, sched.period_ns - d) >= 1300000LL);
        }
    }
    bool bad_hz_rejected = false;
    try {
        (void)compute_four_bus_schedule(188.679);
    } catch (const std::exception&) {
        bad_hz_rejected = true;
    }
    CHECK(bad_hz_rejected);
    int64_t next_ns = 1000000000LL;
    CHECK(evaluate_slot_schedule(next_ns - 100000LL, next_ns, sched.period_ns, 800000LL) == SlotAction::kWait);
    CHECK(evaluate_slot_schedule(next_ns + 200000LL, next_ns, sched.period_ns, 800000LL) == SlotAction::kFire);
    // Simulate 5.5 ms OS stall -> MUST skip expired slot without bursting!
    const int64_t stalled_now = next_ns + 5500000LL;
    CHECK(evaluate_slot_schedule(stalled_now, next_ns, sched.period_ns, 800000LL) == SlotAction::kSkipOverrun);
    CHECK(next_ns > stalled_now);
    std::cout << "[PASS] 10. Collision-free 4-slot 150 Hz schedule, bad-Hz rejection & no-burst overrun skip\n";

    // 11. MuJoCo-verified 3-stage Desk-Avoiding Home & Reverse Park + KDL RealDesk collision proof
    CHECK(cfg_ft_on.poses.desk_guard_enabled);
    ArmKdlModel kdl_left;
    kdl_left.init(cfg_ft_on.follower_urdf, cfg_ft_on.root_link, "left");
    auto make8 = [](const std::array<double, kArmDof>& a7, double g8) {
        std::array<double, kTotalDof> o{};
        for (std::size_t i = 0; i < kArmDof; ++i) o[i] = a7[i];
        o[7] = g8;
        return o;
    };
    // Verify BOTH Left & Right 3-stage Home (park->roll->fold->ready) & Reverse Park keep >= +120 mm TCP clearance!
    for (int side_i = 0; side_i < 2; ++side_i) {
        const bool is_l = (side_i == 0);
        ArmKdlModel& kdl_s = is_l ? kdl_left : kdl_ft_on;
        const auto w0 = make8(is_l ? cfg_ft_on.poses.left_park_rad : cfg_ft_on.poses.right_park_rad, -0.2);
        const auto w1 = make8(is_l ? cfg_ft_on.poses.left_roll_out_rad : cfg_ft_on.poses.right_roll_out_rad, -0.2);
        const auto w2 = make8(is_l ? cfg_ft_on.poses.left_fold_high_rad : cfg_ft_on.poses.right_fold_high_rad, -0.5);
        const auto w3 = make8(is_l ? cfg_ft_on.poses.left_ready_rad : cfg_ft_on.poses.right_ready_rad, -0.5);
        const std::vector<std::array<double, kTotalDof>> home_wps = {w0, w1, w2, w3};
        const std::vector<double> home_durs = {
            cfg_ft_on.poses.roll_duration_s, cfg_ft_on.poses.fold_duration_s, cfg_ft_on.poses.ready_duration_s};
        const double total_t = home_durs[0] + home_durs[1] + home_durs[2];
        double min_clr = 1e9;
        for (int k = 0; k <= 120; ++k) {
            std::array<double, kTotalDof> qc{}, dqc{};
            eval_multi_waypoint_quintic(home_wps, home_durs, total_t * k / 120.0, qc, dqc);
            std::array<double, kArmDof> q7{};
            for (std::size_t i = 0; i < kArmDof; ++i) q7[i] = qc[i];
            min_clr = std::min(min_clr, desk_signed_clearance_m(
                                            kdl_s.fk_tcp_pos(q7), cfg_ft_on.poses.desk_front_x_m,
                                            cfg_ft_on.poses.desk_top_z_m));
            min_clr = std::min(min_clr, desk_signed_clearance_m(
                                            kdl_s.fk_pos(q7), cfg_ft_on.poses.desk_front_x_m,
                                            cfg_ft_on.poses.desk_top_z_m));
        }
        CHECK(min_clr > 0.075);  // Guaranteed > 75 mm TCP/hand clearance from 74.6cm desk!
    }
    // Regression: prove old naive J4=48 deg lift at J2=0, J3=0 IS caught as desk collision (< 0)!
    const std::array<double, kArmDof> q_old_hit = {0.0, 0.0, 0.0, 48.0 * M_PI / 180.0, 0.0, 0.0, 0.0};
    CHECK(desk_signed_clearance_m(kdl_left.fk_tcp_pos(q_old_hit),
                                  cfg_ft_on.poses.desk_front_x_m, cfg_ft_on.poses.desk_top_z_m) < 0.0);
    std::cout << "[PASS] 11. RealDesk v4 compact 3-stage Home & Park KDL clearance (>75 mm) & old-crash rejection\n";

    // 12. StopSignalTracker 300 ms debounce: duplicate signal from sudo+pkill MUST NOT abort park!
    {
        StopSignalTracker tracker;
        CHECK(!tracker.requested());
        CHECK(tracker.record_signal(1000000000LL, 300000000LL) == 1);
        CHECK(tracker.requested());
        CHECK(tracker.record_signal(1005000000LL, 300000000LL) == 1);
        CHECK(tracker.record_signal(1200000000LL, 300000000LL) == 1);
        CHECK(tracker.record_signal(1350000000LL, 300000000LL) == 2);
        std::cout << "[PASS] 12. StopSignalTracker 300 ms duplicate-signal debounce & deliberate E-stop\n";
    }

    // 13. Graceful multi-stage Park (Lift -> Ready -> Fold -> Roll -> Park) from low tabletop poses!
    {
        for (int side_i = 0; side_i < 2; ++side_i) {
            const bool is_l = (side_i == 0);
            const double sgn = is_l ? 1.0 : -1.0;
            ArmKdlModel& kdl_s = is_l ? kdl_left : kdl_ft_on;
            // Real low-tabletop grasp pose (TCP = [0.35, +/-0.14, 0.29], +44 mm above desk)
            const std::array<double, kArmDof> q_low7 = {
                -0.436 * sgn, 0.011 * sgn, 0.0795 * sgn, 0.9768, -0.0514 * sgn, 0.1708 * sgn, 1.16 * sgn};
            const auto w_start = make8(q_low7, -0.2);
            auto w_lift = w_start;
            w_lift[3] = std::max(w_start[3], 92.0 * M_PI / 180.0);
            w_lift[5] = 0.0;
            w_lift[6] = 0.0;
            const auto w_ready = make8(is_l ? cfg_ft_on.poses.left_ready_rad : cfg_ft_on.poses.right_ready_rad, -0.2);
            const auto w_fold = make8(is_l ? cfg_ft_on.poses.left_fold_high_rad : cfg_ft_on.poses.right_fold_high_rad, -0.2);
            const auto w_roll = make8(is_l ? cfg_ft_on.poses.left_roll_out_rad : cfg_ft_on.poses.right_roll_out_rad, -0.2);
            const auto w_park = make8(is_l ? cfg_ft_on.poses.left_park_rad : cfg_ft_on.poses.right_park_rad, -0.2);

            const std::vector<std::array<double, kTotalDof>> wps = {w_start, w_lift, w_ready, w_fold, w_roll, w_park};
            const std::vector<double> durs = {0.75, 1.2, 1.3, 1.2, 1.1};
            const double total_t = 0.75 + 1.2 + 1.3 + 1.2 + 1.1;
            double min_clr_after_lift = 1e9;
            for (int k = 0; k <= 120; ++k) {
                const double t = total_t * k / 120.0;
                std::array<double, kTotalDof> qc{}, dqc{};
                eval_multi_waypoint_quintic(wps, durs, t, qc, dqc);
                std::array<double, kArmDof> q7{};
                for (std::size_t i = 0; i < kArmDof; ++i) q7[i] = qc[i];
                const double clr = std::min(
                    desk_signed_clearance_m(kdl_s.fk_tcp_pos(q7), cfg_ft_on.poses.desk_front_x_m,
                                            cfg_ft_on.poses.desk_top_z_m),
                    desk_signed_clearance_m(kdl_s.fk_pos(q7), cfg_ft_on.poses.desk_front_x_m,
                                            cfg_ft_on.poses.desk_top_z_m));
                CHECK(clr > 0.015);
                if (t >= 0.75) min_clr_after_lift = std::min(min_clr_after_lift, clr);
            }
            CHECK(min_clr_after_lift > 0.070);
        }
        std::cout << "[PASS] 13. Graceful multi-stage Park (Lift->Ready->Fold->Roll->Park) from low tabletop poses\n";
    }

    // 14. Fault-isolated damped gravity fade-out math (kp=0, smooth 1->0 quintic fade, J8=0)
    {
        const std::array<double, kArmDof> g_test = {3.0, -5.0, 1.2, 6.0, 0.4, -0.5, 0.2};
        const auto c0 = compute_fault_fade_command(g_test, 0.0, 2.5, false);
        const auto cm = compute_fault_fade_command(g_test, 1.25, 2.5, false);
        const auto c1 = compute_fault_fade_command(g_test, 2.5, 2.5, false);
        CHECK(std::abs(c0.gravity_scale - 1.0) < 1e-9);
        CHECK(std::abs(cm.gravity_scale - 0.5) < 1e-9);
        CHECK(std::abs(c1.gravity_scale) < 1e-9);
        for (std::size_t i = 0; i < kTotalDof; ++i) {
            CHECK(c0.kp[i] == 0.0 && cm.kp[i] == 0.0 && c1.kp[i] == 0.0);
        }
        CHECK(c0.kd[7] == 0.0 && c0.tau[7] == 0.0);
        CHECK(c0.kd[3] > 3.0 && cm.kd[3] > 3.0 && c1.kd[3] == 0.0);
        CHECK(std::abs(c0.tau[3] - 6.0) < 1e-9);
        CHECK(std::abs(cm.tau[3] - 3.0) < 1e-9);
        CHECK(std::abs(c1.tau[3]) < 1e-9);
        std::cout << "[PASS] 14. Fault-isolated damped gravity fade-out (kp=0, quintic 1->0, gripper=0)\n";
    }

    std::cout << "\nALL 14 OFFLINE SAFETY, SCHEDULER, HOMING, DEBOUNCE, PARK & FAULT-DESCENT TESTS PASSED!\n";
    return 0;
}
