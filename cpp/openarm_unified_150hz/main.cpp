#include "arm_kdl_model.hpp"
#include "calibrated_config.hpp"
#include "safety_core.hpp"

#include <openarm/can/socket/openarm.hpp>
#include <openarm/damiao_motor/dm_motor_constants.hpp>

#include <fcntl.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace openarm_unified;
namespace oa = openarm::can::socket;
namespace dm = openarm::damiao_motor;
namespace fs = std::filesystem;

StopSignalTracker g_stop_tracker{};

const JawTorqueLimit& follower_jaw_limit() {
    // OPENARM_LIMIT_RIGHT_JAW=1 is now covered by the default for both followers.
    static const auto limit = parse_jaw_torque_limit(std::getenv("OPENARM_GRIPPER_MAX_TAU_NM"));
    return limit;
}

void signal_handler(int) {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const int64_t now_ns = static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
    (void)g_stop_tracker.record_signal(now_ns, 300000000LL);
}

bool stop_requested() {
    return g_stop_tracker.requested();
}

void throw_if_stop_requested(const char* phase) {
    if (stop_requested()) {
        throw std::runtime_error(std::string("Stop requested during ") + phase);
    }
}

int64_t monotonic_now_ns() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

void sleep_until_ns(int64_t target_ns) {
    struct timespec ts {};
    ts.tv_sec = static_cast<time_t>(target_ns / 1000000000LL);
    ts.tv_nsec = static_cast<long>(target_ns % 1000000000LL);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
        if (stop_requested()) break;
    }
}

double parse_strict_double(const std::string& raw, const char* flag_name) {
    std::size_t pos = 0;
    double v = 0.0;
    try {
        v = std::stod(raw, &pos);
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("Invalid numeric value for ") + flag_name + ": " + raw);
    }
    if (pos != raw.size() || !std::isfinite(v)) {
        throw std::runtime_error(std::string("Invalid numeric value for ") + flag_name + ": " + raw);
    }
    return v;
}

// Exclusive advisory file lock per CAN interface: prevents two controllers from driving the same bus.
class CanBusLock {
public:
    explicit CanBusLock(const std::string& can_if)
        : path_("/run/openarm/openarm_can_" + can_if + ".lock") {
        std::error_code ec;
        fs::create_directories("/run/openarm", ec);
        (void)::chmod("/run/openarm", 0777);
        fd_ = ::open(path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        if (fd_ < 0) {
            throw std::runtime_error("Cannot open lock file " + path_ + ": " + std::strerror(errno));
        }
        (void)::fchmod(fd_, 0666);
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            const int err = errno;
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("CAN bus " + can_if + " is already owned by another process (" +
                                     std::strerror(err) + ")");
        }
    }

    ~CanBusLock() {
        if (fd_ >= 0) {
            ::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
    }

    CanBusLock(const CanBusLock&) = delete;
    CanBusLock& operator=(const CanBusLock&) = delete;

private:
    std::string path_;
    int fd_ = -1;
};

// Verifies /sys/class/net/<iface> is a PEAK USB CAN adapter on the exact expected USB port.
void verify_can_usb_identity(const std::string& can_if, const std::string& expected_parentdev) {
    const fs::path net_dir = fs::path("/sys/class/net") / can_if;
    if (!fs::exists(net_dir)) {
        throw std::runtime_error("CAN interface does not exist in sysfs: " + can_if);
    }
    const fs::path driver_link = net_dir / "device/driver";
    std::error_code ec;
    const fs::path resolved_drv = fs::canonical(driver_link, ec);
    if (ec || resolved_drv.filename() != "peak_usb") {
        throw std::runtime_error("CAN interface " + can_if + " is not backed by peak_usb (got '" +
                                 (ec ? std::string("unknown") : resolved_drv.filename().string()) + "')");
    }
    if (!expected_parentdev.empty()) {
        const fs::path resolved_dev = fs::canonical(net_dir / "device", ec);
        if (ec || resolved_dev.filename() != expected_parentdev) {
            throw std::runtime_error("CAN interface " + can_if + " physical USB port mismatch: expected '" +
                                     expected_parentdev + "', found '" +
                                     (ec ? std::string("unknown") : resolved_dev.filename().string()) +
                                     "'. Run bringup_can_150hz.sh first!");
        }
    }
}

class NonBlockingVl1sSender {
public:
    explicit NonBlockingVl1sSender(const std::string& socket_path,
                                   const std::string& web_mirror_path = "/tmp/openarm-teleop-web.sock")
        : path_(socket_path), web_path_(web_mirror_path) {
        if (path_.empty() || path_ == "none") return;
        fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to create VL1S Unix socket");
        }
        std::memset(&addr_, 0, sizeof(addr_));
        addr_.sun_family = AF_UNIX;
        if (path_.size() >= sizeof(addr_.sun_path)) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("VL1S socket path too long: " + path_);
        }
        std::strncpy(addr_.sun_path, path_.c_str(), sizeof(addr_.sun_path) - 1);
        if (!web_path_.empty() && web_path_ != "none" && web_path_ != path_ &&
            web_path_.size() < sizeof(web_addr_.sun_path)) {
            std::memset(&web_addr_, 0, sizeof(web_addr_));
            web_addr_.sun_family = AF_UNIX;
            std::strncpy(web_addr_.sun_path, web_path_.c_str(), sizeof(web_addr_.sun_path) - 1);
            web_enabled_ = true;
        }
    }

    ~NonBlockingVl1sSender() {
        if (fd_ >= 0) ::close(fd_);
    }

    bool send(uint8_t side_code, uint64_t& seq, uint64_t mono_ns,
              const std::array<double, kTotalDof>& leader_q,
              const std::array<double, kTotalDof>& follower_q) {
        if (fd_ < 0) return false;
        Vl1sWirePacket pkt{};
        if (!encode_vl1s_packet(side_code, seq, mono_ns, leader_q, follower_q, pkt)) {
            ++invalid_skipped_;
            return false;
        }
        // Always advance sequence on every publication attempt so drops appear as visible gaps!
        ++seq;
        // Best-effort passive mirror for the Web Workspace (non-blocking; ignored when panel is closed).
        if (web_enabled_) {
            (void)::sendto(fd_, &pkt, sizeof(pkt), MSG_DONTWAIT,
                           reinterpret_cast<const sockaddr*>(&web_addr_), sizeof(web_addr_));
        }
        const ssize_t n = ::sendto(fd_, &pkt, sizeof(pkt), MSG_DONTWAIT,
                                   reinterpret_cast<const sockaddr*>(&addr_), sizeof(addr_));
        if (n == static_cast<ssize_t>(sizeof(pkt))) {
            ++sent_ok_;
            return true;
        }
        if (errno == ENOENT || errno == ECONNREFUSED) {
            ++no_listener_;
        } else {
            ++dropped_;
        }
        return false;
    }

    uint64_t sent_ok() const { return sent_ok_; }
    uint64_t dropped() const { return dropped_; }
    uint64_t no_listener() const { return no_listener_; }
    uint64_t invalid_skipped() const { return invalid_skipped_; }

private:
    std::string path_;
    std::string web_path_;
    int fd_ = -1;
    sockaddr_un addr_{};
    sockaddr_un web_addr_{};
    bool web_enabled_ = false;
    uint64_t sent_ok_ = 0;
    uint64_t dropped_ = 0;
    uint64_t no_listener_ = 0;
    uint64_t invalid_skipped_ = 0;
};

#pragma pack(push, 1)
struct PolicyTargetPacket {
    char magic[4];       // "OAP1"
    uint16_t version;    // 1
    uint8_t side_code;   // 0=left, 1=right
    uint8_t flags;       // 0
    uint64_t sequence;
    uint64_t monotonic_ns;
    double q_rad[kTotalDof];
    double dq_rad_s[kTotalDof];
};
#pragma pack(pop)
static_assert(sizeof(PolicyTargetPacket) == 152, "PolicyTargetPacket must be 152 bytes");

class NonBlockingPolicyReceiver {
public:
    explicit NonBlockingPolicyReceiver(const std::string& path) : path_(path) {
        if (path_.empty() || path_ == "none") return;
        ::unlink(path_.c_str());
        fd_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd_ < 0) throw std::runtime_error("Failed to create policy Unix socket");
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (path_.size() >= sizeof(addr.sun_path)) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Policy socket path too long: " + path_);
        }
        std::strncpy(addr.sun_path, path_.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
            const int err = errno;
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Failed to bind policy socket " + path_ + ": " + std::strerror(err));
        }
        ::chmod(path_.c_str(), 0666);
    }

    ~NonBlockingPolicyReceiver() { close_input(); }

    void close_input() noexcept {
        if (fd_ < 0) return;
        ::close(fd_);
        fd_ = -1;
        ::unlink(path_.c_str());
    }

    // Bounded receive (max 64 datagrams/tick), validating strictly increasing sequence & source timestamp.
    void poll_latest(ArmFrameSnapshot& left_target, ArmFrameSnapshot& right_target,
                     double freshness_timeout_s) {
        if (fd_ < 0) return;
        constexpr int kMaxDatagramsPerTick = 64;
        constexpr int64_t kMaxFutureSkewNs = 50000000LL;  // 50 ms clock skew bound
        const int64_t now_ns = monotonic_now_ns();
        const int64_t max_age_ns = static_cast<int64_t>(freshness_timeout_s * 1e9);

        PolicyTargetPacket pkt{};
        for (int count = 0; count < kMaxDatagramsPerTick; ++count) {
            const ssize_t n = ::recv(fd_, &pkt, sizeof(pkt), MSG_DONTWAIT);
            if (n < 0) break;
            if (n != static_cast<ssize_t>(sizeof(pkt))) continue;
            if (std::memcmp(pkt.magic, "OAP1", 4) != 0 || pkt.version != 1) continue;
            if (pkt.side_code > 1) continue;
            if (pkt.monotonic_ns == 0) continue;

            const int64_t pkt_ts = static_cast<int64_t>(pkt.monotonic_ns);
            if (pkt_ts > now_ns + kMaxFutureSkewNs) continue;
            if (now_ns - pkt_ts > max_age_ns) continue;

            ArmFrameSnapshot& dst = (pkt.side_code == 0) ? left_target : right_target;
            if (dst.valid && pkt.sequence <= dst.generation) continue;

            bool finite = true;
            for (std::size_t i = 0; i < kTotalDof; ++i) {
                if (!std::isfinite(pkt.q_rad[i]) || !std::isfinite(pkt.dq_rad_s[i])) finite = false;
            }
            if (!finite) continue;

            for (std::size_t i = 0; i < kTotalDof; ++i) {
                dst.q[i] = pkt.q_rad[i];
                dst.dq[i] = pkt.dq_rad_s[i];
                dst.tau[i] = 0.0;
                dst.error_codes[i] = kMotorEnabled;
            }
            dst.generation = pkt.sequence;
            dst.monotonic_ns = pkt.monotonic_ns;
            dst.valid = true;
        }
    }

private:
    std::string path_;
    int fd_ = -1;
};

// Non-blocking Unix stream server for openarm-runtime ADJUST_POSITION resets between collection episodes.
class NonBlockingControlServer {
public:
    explicit NonBlockingControlServer(const std::string& path) : path_(path) {
        if (path_.empty() || path_ == "none") return;
        ::unlink(path_.c_str());
        fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd_ < 0) throw std::runtime_error("Failed to create control Unix socket");
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (path_.size() >= sizeof(addr.sun_path)) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Control socket path too long: " + path_);
        }
        std::strncpy(addr.sun_path, path_.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0 ||
            ::listen(fd_, 4) < 0) {
            const int err = errno;
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Failed to bind/listen control socket " + path_ + ": " +
                                     std::strerror(err));
        }
        ::chmod(path_.c_str(), 0666);
    }

    ~NonBlockingControlServer() {
        if (pending_ >= 0) ::close(pending_);
        if (fd_ >= 0) ::close(fd_);
        if (!path_.empty() && path_ != "none") ::unlink(path_.c_str());
    }

    // Returns accepted client fd (>=0) if an ADJUST_POSITION request arrived, else -1.
    int poll_adjust_request() {
        if (fd_ < 0) return -1;
        if (pending_ < 0) {
            pending_ = ::accept4(fd_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
            if (pending_ < 0) return -1;
            deadline_ns_ = monotonic_now_ns() + 200000000LL;
            used_ = 0;
        }
        const int cfd = pending_;
        // A slow or fragmented reset request must never stall a CAN tick.
        if (monotonic_now_ns() < deadline_ns_) {
            const ssize_t n = ::recv(cfd, request_ + used_, sizeof(request_) - used_, MSG_DONTWAIT);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return -1;
            if (n > 0) used_ += static_cast<std::size_t>(n);
            if (n > 0 && used_ < sizeof(request_) && !std::memchr(request_, '\n', used_)) return -1;
            if (n >= 0) {
                const std::string line(request_, used_);
                if (line == "ADJUST_POSITION\n" || line == "ADJUST_POSITION") {
                    pending_ = -1;
                    return cfd;
                }
            }
        }
        pending_ = -1;
        reply_and_close(cfd, false, "unsupported or incomplete command");
        return -1;
    }

    static void reply_and_close(int cfd, bool ok, const std::string& detail = "") {
        if (cfd < 0) return;
        const std::string msg = ok ? "OK\n" : ("ERR " + detail + "\n");
        (void)::send(cfd, msg.data(), msg.size(), MSG_NOSIGNAL);
        ::close(cfd);
    }

private:
    int pending_ = -1;
    int64_t deadline_ns_ = 0;
    char request_[128]{};
    std::size_t used_ = 0;
    std::string path_;
    int fd_ = -1;
};

void maybe_enable_realtime(int rt_priority) {
    if (rt_priority <= 0) return;
    const int prio = std::clamp(rt_priority, 1, 80);
    if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        std::cerr << "[RT WARN] mlockall failed (" << std::strerror(errno) << "); continuing.\n";
    }
    sched_param sp{};
    sp.sched_priority = prio;
    if (::sched_setscheduler(0, SCHED_FIFO, &sp) != 0) {
        std::cerr << "[RT WARN] SCHED_FIFO prio=" << prio << " failed (" << std::strerror(errno)
                  << "); run with sudo/CAP_SYS_NICE for hard RT.\n";
    } else {
        std::cout << "[RT] SCHED_FIFO priority=" << prio << " + mlockall active.\n";
    }
}

enum class ArmRole { kLeader, kFollower };

struct ManagedArm {
    std::string name;
    std::string side;
    std::string can_if;
    std::string expected_parentdev;
    ArmRole role = ArmRole::kLeader;
    int64_t phase_offset_ns = 0;

    LeaderArmConfig leader_cfg;
    FollowerArmConfig follower_cfg;
    JointLimitsRad limits;
    ArmKdlModel kdl;
    std::unique_ptr<CanBusLock> bus_lock;
    std::unique_ptr<oa::OpenArm> hw;

    // Runtime scheduling & integrity state
    int64_t next_send_ns = 0;
    bool in_flight = false;
    int64_t send_time_ns = 0;
    int64_t deadline_ns = 0;
    FrameBaseline baseline{};
    ArmFrameSnapshot latest{};
    FollowerFilterState follower_filter{};
    std::array<double, kTotalDof> last_q_cmd{};
    std::array<double, kTotalDof> in_flight_leader_q{};
    bool has_in_flight_leader_q = false;
    std::array<double, kTotalDof> policy_hold_q{};
    bool has_q_cmd = false;
    bool align_started = false;
    int64_t align_start_ns = 0;
    bool enabled = false;

    // Telemetry counters
    uint64_t ticks = 0;
    uint64_t missed_rx = 0;
    uint64_t overruns = 0;
    uint64_t consec_missed = 0;
    double rtt_max_ms = 0.0;
    double ee_err_max_mm = 0.0;
    double ee_err_sum_mm = 0.0;
    uint64_t ee_err_count = 0;
};

std::array<AxisStatsSnapshot, kTotalDof> read_axis_stats(oa::OpenArm& arm) {
    std::array<AxisStatsSnapshot, kTotalDof> out{};
    const auto& arm_motors = arm.get_arm().get_motors();
    for (std::size_t i = 0; i < kArmDof; ++i) {
        const auto& st = arm.get_arm().get_link_stats(static_cast<int>(i));
        out[i].responses = st.responses;
        out[i].malformed_frames = st.malformed_frames;
        out[i].rejected_commands = st.rejected_commands;
        out[i].error_code = arm_motors[i].get_error_code();
        out[i].q = arm_motors[i].get_position();
        out[i].dq = arm_motors[i].get_velocity();
        out[i].tau = arm_motors[i].get_torque();
    }
    const auto& g_motors = arm.get_gripper().get_motors();
    const auto& gst = arm.get_gripper().get_link_stats(0);
    out[7].responses = gst.responses;
    out[7].malformed_frames = gst.malformed_frames;
    out[7].rejected_commands = gst.rejected_commands;
    out[7].error_code = g_motors[0].get_error_code();
    out[7].q = g_motors[0].get_position();
    out[7].dq = g_motors[0].get_velocity();
    out[7].tau = g_motors[0].get_torque();
    return out;
}

FrameBaseline capture_baseline(oa::OpenArm& arm) {
    FrameBaseline b{};
    const auto cur = read_axis_stats(arm);
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        b.responses[i] = cur[i].responses;
        b.malformed_frames[i] = cur[i].malformed_frames;
    }
    return b;
}

void commit_snapshot(ManagedArm& m, const std::array<AxisStatsSnapshot, kTotalDof>& cur, int64_t now_ns) {
    m.latest.generation += 1;
    m.latest.monotonic_ns = static_cast<uint64_t>(now_ns);
    m.latest.valid = true;
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        m.latest.q[i] = cur[i].q;
        m.latest.dq[i] = cur[i].dq;
        m.latest.tau[i] = cur[i].tau;
        m.latest.error_codes[i] = cur[i].error_code;
    }
}

void send_mit_checked(oa::OpenArm& arm,
                      const std::string& arm_name,
                      const std::array<double, kTotalDof>& kp,
                      const std::array<double, kTotalDof>& kd,
                      const std::array<double, kTotalDof>& q,
                      std::array<double, kTotalDof> dq,
                      std::array<double, kTotalDof> tau) {
    std::string reason;
    if (!validate_and_clamp_mit_command(kp, kd, q, dq, tau, &reason)) {
        throw std::runtime_error(arm_name + " MIT safety gate rejected command: " + reason);
    }
    std::vector<dm::MITParam> arm_cmds;
    arm_cmds.reserve(kArmDof);
    for (std::size_t i = 0; i < kArmDof; ++i) {
        arm_cmds.push_back(dm::MITParam{kp[i], kd[i], q[i], dq[i], tau[i]});
    }
    double gain = 1.0;
    const auto& limit = follower_jaw_limit();
    if (limit.enabled() && (arm_name == "left_follower" || arm_name == "right_follower")) {
        const auto motor = arm.get_gripper().get_motors().at(0);
        gain = jaw_gain_scale(kp[7] * (q[7] - motor.get_position()),
                              kd[7] * (dq[7] - motor.get_velocity()), motor.get_torque(), limit);
        tau[7] = 0.0;
    }
    std::vector<dm::MITParam> grip_cmds = {dm::MITParam{gain * kp[7], gain * kd[7], q[7], dq[7], tau[7]}};
    arm.get_arm().mit_control_all(arm_cmds);
    arm.get_gripper().mit_control_all(grip_cmds);
}

// Parallel all-bus emergency/normal shutdown:
// Phase A sends disable_all() to EVERY opened bus immediately (<1 ms total), catching per-bus exceptions.
// Phase B concurrently verifies fresh 8/8 DISABLED replies across all buses under shared 35 ms rounds.
bool verified_disable_all_arms(std::vector<std::unique_ptr<ManagedArm>>& arms) noexcept {
    const std::size_t n = arms.size();
    std::vector<bool> confirmed(n, false);
    std::vector<FrameBaseline> baselines(n);
    std::vector<std::string> reasons(n);

    for (std::size_t idx = 0; idx < n; ++idx) {
        if (!arms[idx] || !arms[idx]->hw) {
            confirmed[idx] = true;
        }
    }

    for (int round = 0; round < 4; ++round) {
        bool any_pending = false;
        // Phase A: Immediate broadcast of disable_all() to all unconfirmed buses!
        for (std::size_t idx = 0; idx < n; ++idx) {
            if (confirmed[idx]) continue;
            any_pending = true;
            try {
                arms[idx]->hw->recv_all(0);
                baselines[idx] = capture_baseline(*arms[idx]->hw);
                arms[idx]->hw->disable_all();
            } catch (const std::exception& e) {
                reasons[idx] = std::string("disable_all exception: ") + e.what();
            } catch (...) {
                reasons[idx] = "disable_all unknown exception";
            }
        }
        if (!any_pending) break;

        // Phase B: Concurrent verification across all unconfirmed buses under a shared 35 ms window.
        const int64_t dl = monotonic_now_ns() + 35000000LL;
        while (monotonic_now_ns() < dl) {
            bool all_done = true;
            for (std::size_t idx = 0; idx < n; ++idx) {
                if (confirmed[idx]) continue;
                all_done = false;
                try {
                    arms[idx]->hw->recv_all(0);
                    const auto cur = read_axis_stats(*arms[idx]->hw);
                    const auto st = inspect_8axis_reply(
                        baselines[idx], cur, true, ExpectedMotorState::kDisabled, &reasons[idx]);
                    if (st == FrameCheckStatus::kComplete) {
                        arms[idx]->enabled = false;
                        confirmed[idx] = true;
                    }
                } catch (const std::exception& e) {
                    reasons[idx] = std::string("recv/check exception: ") + e.what();
                } catch (...) {
                    reasons[idx] = "recv/check unknown exception";
                }
            }
            if (all_done) break;
            struct timespec ts {0, 300000};  // 300 us poll, non-interruptible by stop flag
            nanosleep(&ts, nullptr);
        }
    }

    bool all_ok = true;
    for (std::size_t idx = 0; idx < n; ++idx) {
        if (confirmed[idx]) continue;
        all_ok = false;
        try {
            const auto cur = read_axis_stats(*arms[idx]->hw);
            std::cerr << "[DISABLE UNCONFIRMED] " << arms[idx]->name << " (" << arms[idx]->can_if
                      << ") codes=[";
            for (std::size_t i = 0; i < kTotalDof; ++i) {
                std::cerr << (i ? "," : "") << static_cast<int>(cur[i].error_code);
            }
            std::cerr << "] reason=" << reasons[idx] << "\n";
        } catch (...) {
            std::cerr << "[DISABLE UNCONFIRMED] " << arms[idx]->name << " (" << arms[idx]->can_if
                      << ") reason=" << reasons[idx] << "\n";
        }
    }
    return all_ok;
}

void open_and_probe_disabled(ManagedArm& m) {
    throw_if_stop_requested("can_identity_check");
    verify_can_usb_identity(m.can_if, m.expected_parentdev);
    m.bus_lock = std::make_unique<CanBusLock>(m.can_if);

    throw_if_stop_requested("open_can");
    m.hw = std::make_unique<oa::OpenArm>(m.can_if, true);
    const std::vector<dm::MotorType> types = {
        dm::MotorType::DM8009, dm::MotorType::DM8009,
        dm::MotorType::DM4340, dm::MotorType::DM4340,
        dm::MotorType::DM4310, dm::MotorType::DM4310, dm::MotorType::DM4310};
    m.hw->init_arm_motors(types, {1, 2, 3, 4, 5, 6, 7}, {17, 18, 19, 20, 21, 22, 23});
    // Note: upstream openarm_can::init_gripper_motor() writes CTRL_MODE=MIT to J8 (never enables).
    m.hw->init_gripper_motor(dm::MotorType::DM4310, 8, 24);
    sleep_until_ns(monotonic_now_ns() + 30000000LL);
    throw_if_stop_requested("init_drain");
    m.hw->recv_all(0);

    // 1) Verify all 8 motors are in MIT control mode (RID::CTRL_MODE == 1) while disabled.
    m.hw->set_callback_mode_all(dm::CallbackMode::PARAM);
    bool ctrl_mode_ok = false;
    std::string ctrl_reason;
    const int rid_ctrl = static_cast<int>(dm::RID::CTRL_MODE);
    for (int attempt = 0; attempt < 3 && !ctrl_mode_ok; ++attempt) {
        throw_if_stop_requested("ctrl_mode_probe");
        m.hw->recv_all(0);
        const auto base = capture_baseline(*m.hw);
        m.hw->query_param_all(rid_ctrl);
        const int64_t dl = monotonic_now_ns() + 40000000LL;
        while (monotonic_now_ns() < dl) {
            throw_if_stop_requested("ctrl_mode_wait");
            m.hw->recv_all(500);
            const auto cur = read_axis_stats(*m.hw);
            bool malformed = false;
            bool all_replied = true;
            for (std::size_t i = 0; i < kTotalDof; ++i) {
                if (cur[i].malformed_frames > base.malformed_frames[i]) {
                    malformed = true;
                    ctrl_reason = "J" + std::to_string(i + 1) + " malformed PARAM reply";
                    break;
                }
                if (cur[i].responses <= base.responses[i]) all_replied = false;
            }
            if (malformed) break;
            if (all_replied) {
                const auto& arm_motors = m.hw->get_arm().get_motors();
                const auto& grip_motors = m.hw->get_gripper().get_motors();
                bool all_mit = true;
                for (std::size_t i = 0; i < kTotalDof; ++i) {
                    const double mode_val = (i < kArmDof) ? arm_motors[i].get_param(rid_ctrl)
                                                          : grip_motors[0].get_param(rid_ctrl);
                    if (!std::isfinite(mode_val) || std::llround(mode_val) != 1) {
                        all_mit = false;
                        ctrl_reason = "J" + std::to_string(i + 1) + " CTRL_MODE=" +
                                      std::to_string(mode_val) + " (expected 1=MIT)";
                        break;
                    }
                }
                if (all_mit) ctrl_mode_ok = true;
                break;
            }
        }
    }
    if (!ctrl_mode_ok) {
        throw std::runtime_error(m.name + " (" + m.can_if + ") CTRL_MODE==MIT check failed: " +
                                 (ctrl_reason.empty() ? "incomplete 8/8 PARAM reply" : ctrl_reason));
    }

    // 2) Switch to STATE mode, drain any late PARAM frames, send disable_all() + verify 8/8 DISABLED.
    sleep_until_ns(monotonic_now_ns() + 15000000LL);
    throw_if_stop_requested("state_drain");
    m.hw->recv_all(0);
    m.hw->set_callback_mode_all(dm::CallbackMode::STATE);

    bool ok = false;
    std::string reason;
    for (int attempt = 0; attempt < 3 && !ok; ++attempt) {
        throw_if_stop_requested("disabled_probe");
        m.hw->recv_all(0);
        const auto base = capture_baseline(*m.hw);
        m.hw->disable_all();
        const int64_t dl = monotonic_now_ns() + 40000000LL;
        while (monotonic_now_ns() < dl) {
            throw_if_stop_requested("disabled_wait");
            m.hw->recv_all(500);
            const auto cur = read_axis_stats(*m.hw);
            const auto st = inspect_8axis_reply(base, cur, m.hw->get_bus_status().healthy(),
                                                ExpectedMotorState::kDisabled, &reason);
            if (st == FrameCheckStatus::kComplete) {
                commit_snapshot(m, cur, monotonic_now_ns());
                ok = true;
                break;
            }
            if (st == FrameCheckStatus::kMalformedOrFault) break;
        }
    }
    if (!ok) {
        throw std::runtime_error(m.name + " (" + m.can_if + ") disabled preflight failed: " +
                                 (reason.empty() ? "incomplete 8/8 reply" : reason));
    }
    std::string pose_reason;
    if (!validate_measured_pose(m.latest.q, m.latest.dq, m.limits, &pose_reason)) {
        throw std::runtime_error(m.name + " pre-enable pose invalid: " + pose_reason);
    }
    std::cout << "[PROBE OK] " << m.name << " (" << m.can_if << " @ " << m.expected_parentdev
              << ") 8/8 MIT+DISABLED q_deg=[";
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        std::cout << (i ? ", " : "") << std::fixed << std::setprecision(1)
                  << (m.latest.q[i] * 180.0 / M_PI);
    }
    std::cout << "]\n";
}

struct TraceRow {
    double t_s = 0.0;
    uint8_t arm_idx = 0;
    std::array<double, kTotalDof> q_cmd{};
    std::array<double, kTotalDof> q_meas{};
    std::array<double, kTotalDof> dq_meas{};
    std::array<double, kTotalDof> tau_meas{};
    double tcp_err_mm = 0.0;
};

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --config <path>         Path to calibrated_openarm_params.json\n"
              << "  --side left|right|both  Which arm side(s) to manage (default: left)\n"
              << "  --mode teleop|leader-only|policy-exec (default: teleop)\n"
              << "  --no-right-ft           Disable right-follower FT sensor payload model\n"
              << "  --duration <sec>        Run duration in seconds (0 = until Ctrl+C, max 86400)\n"
              << "  --vl1s-socket <path>    Optional VL1S 152B Unix datagram target (default: none)\n"
              << "  --policy-socket <path>  Unix datagram path for --mode policy-exec\n"
              << "  --control-socket <path> Optional Unix stream control socket (ADJUST_POSITION)\n"
              << "  --rt-priority <0..80>   Optional SCHED_FIFO real-time priority (default: 0)\n"
              << "  --log-csv <path>        Optional post-shutdown trajectory CSV (zero RT I/O)\n"
              << "  --home-first            Two-stage Lift->Ready homing + smooth leader handoff before live\n"
              << "  --park-on-exit          Smoothly park arms on normal exit / 1st Ctrl+C (2nd Ctrl+C = E-stop)\n"
              << "  --check-only            Validate config + URDF/KDL offline (NEVER opens CAN)\n"
              << "  --probe-only            Verify USB identity, MIT mode & 8/8 DISABLED (NEVER enables)\n";
}

// Builds MuJoCo-verified desk-avoiding multi-waypoint trajectory for an arm and pre-verifies
// every sample point against the configured front work-desk forbidden volume using real KDL FK.
struct PlannedArmTrajectory {
    std::vector<std::array<double, kTotalDof>> waypoints;
    std::vector<double> seg_durations_s;
    double move_total_s = 0.0;
};

PlannedArmTrajectory build_and_verify_pose_trajectory(ManagedArm& m,
                                                      const PosesConfig& poses,
                                                      const std::array<double, kTotalDof>& q_start,
                                                      bool is_park_phase) {
    const bool is_left = (m.side == "left");
    const auto& gm = (m.role == ArmRole::kLeader) ? m.leader_cfg.gripper_map : m.follower_cfg.gripper_map;
    const double g_ready = gripper_angle_from_frac(gm, poses.ready_gripper_open_frac);
    const double g_park = gripper_angle_from_frac(gm, poses.park_gripper_open_frac);

    auto make8 = [](const std::array<double, kArmDof>& a7, double g8) {
        std::array<double, kTotalDof> out{};
        for (std::size_t i = 0; i < kArmDof; ++i) out[i] = a7[i];
        out[7] = g8;
        return out;
    };

    const auto w_roll = make8(is_left ? poses.left_roll_out_rad : poses.right_roll_out_rad,
                              is_park_phase ? g_park : q_start[7]);
    const auto w_fold = make8(is_left ? poses.left_fold_high_rad : poses.right_fold_high_rad,
                              is_park_phase ? g_park : g_ready);
    const auto w_ready = make8(is_left ? poses.left_ready_rad : poses.right_ready_rad, g_ready);
    const auto w_park = make8(is_left ? poses.left_park_rad : poses.right_park_rad, g_park);

    std::array<double, kArmDof> q0_7{};
    for (std::size_t i = 0; i < kArmDof; ++i) q0_7[i] = q_start[i];
    const auto tcp0 = m.kdl.fk_tcp_pos(q0_7);
    const auto hand0 = m.kdl.fk_pos(q0_7);
    const bool behind_and_below_desk =
        (tcp0[0] < poses.desk_front_x_m - 0.01) && (tcp0[2] < poses.desk_top_z_m + 0.08);
    const double start_clr = std::min(
        desk_signed_clearance_m(tcp0, poses.desk_front_x_m, poses.desk_top_z_m),
        desk_signed_clearance_m(hand0, poses.desk_front_x_m, poses.desk_top_z_m));

    auto max_joint_diff = [](const std::array<double, kTotalDof>& a,
                             const std::array<double, kTotalDof>& b) -> double {
        double md = 0.0;
        for (std::size_t i = 0; i < kArmDof; ++i) md = std::max(md, std::abs(a[i] - b[i]));
        return md;
    };

    PlannedArmTrajectory plan;
    plan.waypoints.push_back(q_start);
    double lift_escape_end_s = 0.0;

    if (!is_park_phase) {
        if (behind_and_below_desk) {
            // Hanging behind desk: 1) Compact tuck-back/roll -> 2) Curl high clear of desk -> 3) Poke OVER desk to READY!
            plan.waypoints.push_back(w_roll);
            plan.waypoints.push_back(w_fold);
            plan.waypoints.push_back(w_ready);
            plan.seg_durations_s = {poses.roll_duration_s, poses.fold_duration_s, poses.ready_duration_s};
        } else {
            // Already above/over desk: lift gently clear if low, then glide straight above desk to READY.
            if (tcp0[2] < poses.desk_top_z_m + 0.14 || hand0[2] < poses.desk_top_z_m + 0.14) {
                auto w_clear = q_start;
                w_clear[3] = std::max(q_start[3], 92.0 * M_PI / 180.0);
                w_clear[5] = 0.0;
                w_clear[6] = 0.0;
                plan.waypoints.push_back(w_clear);
                plan.seg_durations_s.push_back(0.75);
                lift_escape_end_s = 0.75;
            }
            const double dq_r = max_joint_diff(plan.waypoints.back(), w_ready);
            if (dq_r > 0.05) {
                plan.waypoints.push_back(w_ready);
                plan.seg_durations_s.push_back(std::clamp(dq_r / 0.85, 0.75, poses.ready_duration_s));
            }
        }
    } else {
        if (!behind_and_below_desk) {
            // Graceful multi-stage park:
            //   0) Lift clear vertically if currently low near the tabletop
            //   1) Return smoothly to calibrated READY pose first
            //   2) Fold high behind desk front edge (W2)
            //   3) Unfold behind desk edge (W1)
            //   4) Lower smoothly to hanging PARK pose (W0)
            if (tcp0[2] < poses.desk_top_z_m + 0.14 || hand0[2] < poses.desk_top_z_m + 0.14) {
                auto w_lift = q_start;
                w_lift[3] = std::max(q_start[3], 92.0 * M_PI / 180.0);
                w_lift[5] = 0.0;
                w_lift[6] = 0.0;
                std::array<double, kArmDof> wl7{};
                for (std::size_t i = 0; i < kArmDof; ++i) wl7[i] = w_lift[i];
                const double wl_clr = std::min(
                    desk_signed_clearance_m(m.kdl.fk_tcp_pos(wl7), poses.desk_front_x_m, poses.desk_top_z_m),
                    desk_signed_clearance_m(m.kdl.fk_pos(wl7), poses.desk_front_x_m, poses.desk_top_z_m));
                if (wl_clr < poses.desk_clearance_margin_m) {
                    w_lift[0] = 0.5 * (w_lift[0] + w_ready[0]);
                    w_lift[1] = 0.5 * (w_lift[1] + w_ready[1]);
                }
                plan.waypoints.push_back(w_lift);
                plan.seg_durations_s.push_back(0.75);
                lift_escape_end_s = 0.75;
            }
            const double dq_to_ready = max_joint_diff(plan.waypoints.back(), w_ready);
            if (dq_to_ready > 0.07) {  // > ~4 deg away from ready_deg
                auto w_ready_park = w_ready;
                w_ready_park[7] = g_park;
                plan.waypoints.push_back(w_ready_park);
                plan.seg_durations_s.push_back(std::clamp(dq_to_ready / 0.85, 0.8, 1.8));
            }
            plan.waypoints.push_back(w_fold);
            plan.seg_durations_s.push_back(poses.park_retract_duration_s);
            plan.waypoints.push_back(w_roll);
            plan.seg_durations_s.push_back(poses.park_unfold_duration_s);
            plan.waypoints.push_back(w_park);
            plan.seg_durations_s.push_back(poses.park_settle_duration_s);
        } else {
            // Already hanging behind desk: settle directly and smoothly to park_deg.
            plan.waypoints.push_back(w_park);
            plan.seg_durations_s = {poses.park_settle_duration_s};
        }
    }

    for (double d : plan.seg_durations_s) plan.move_total_s += d;

    // Pre-verify EVERY sampled point along the planned trajectory against the desk forbidden box via KDL FK!
    // When starting close to the tabletop (start_clr < margin), allow monotonic escape during lift_escape_end_s
    // (never descending closer to the desk than start_clr - 5mm and never penetrating < 8mm), then require full margin.
    if (poses.desk_guard_enabled && plan.move_total_s > 0.0) {
        constexpr int kSamples = 120;
        double best_lift_clr = start_clr;
        for (int k = 0; k <= kSamples; ++k) {
            const double t = (plan.move_total_s * k) / kSamples;
            std::array<double, kTotalDof> qc{}, dqc{};
            eval_multi_waypoint_quintic(plan.waypoints, plan.seg_durations_s, t, qc, dqc);
            std::array<double, kArmDof> q7{};
            for (std::size_t i = 0; i < kArmDof; ++i) q7[i] = qc[i];
            const double clr = std::min(
                desk_signed_clearance_m(m.kdl.fk_tcp_pos(q7), poses.desk_front_x_m, poses.desk_top_z_m),
                desk_signed_clearance_m(m.kdl.fk_pos(q7), poses.desk_front_x_m, poses.desk_top_z_m));
            const bool in_lift_escape =
                (lift_escape_end_s > 0.0) && (t < lift_escape_end_s - 1e-6) &&
                (start_clr < poses.desk_clearance_margin_m);
            const double req_clr =
                in_lift_escape
                    ? std::max(0.008, std::min(poses.desk_clearance_margin_m, best_lift_clr - 0.002))
                    : poses.desk_clearance_margin_m;
            if (in_lift_escape && clr > best_lift_clr) best_lift_clr = clr;
            if (clr < req_clr) {
                throw std::runtime_error(
                    m.name + " planned " + (is_park_phase ? "park" : "home") +
                    " trajectory violates RealDesk clearance at t=" + std::to_string(t) + "s (" +
                    std::to_string(clr * 1000.0) + " mm < " + std::to_string(req_clr * 1000.0) + " mm)");
            }
        }
    }
    return plan;
}

// Runs a synchronized 150 Hz 4-slot staggered homing (Roll-Out -> Fold-High -> Poke-Over-Desk -> Handoff) or reverse park.
// Returns true on clean completion, false if aborted by signal or fault (populating fault_reason on fault).
bool run_staggered_pose_phase(std::vector<std::unique_ptr<ManagedArm>>& arms,
                              const UnifiedConfig& cfg,
                              const FourBusScheduleNs& sched,
                              bool is_park_phase,
                              std::string& fault_reason,
                              MotorFault& motor_fault) {
    constexpr int64_t kRxDeadlineNs = 6200000LL;
    constexpr int64_t kMaxSlotLatenessNs = 800000LL;
    constexpr std::array<double, kTotalDof> kLeaderHomeKp = {90.0, 90.0, 80.0, 90.0, 20.0, 24.0, 20.0, 10.0};
    constexpr std::array<double, kTotalDof> kLeaderHomeKd = {2.8, 2.8, 2.4, 2.8, 0.5, 0.6, 0.5, 0.2};

    const std::size_t n = arms.size();
    std::vector<PlannedArmTrajectory> plans(n);
    double max_move_s = 0.0;

    try {
        for (std::size_t idx = 0; idx < n; ++idx) {
            auto& m = arms[idx];
            m->in_flight = false;
            m->consec_missed = 0;
            plans[idx] = build_and_verify_pose_trajectory(*m, cfg.poses, m->latest.q, is_park_phase);
            max_move_s = std::max(max_move_s, plans[idx].move_total_s);
        }
    } catch (const std::exception& e) {
        fault_reason = e.what();
        return false;
    }

    const double t_handoff = is_park_phase ? 0.15 : cfg.poses.handoff_duration_s;
    const double total_s = max_move_s + t_handoff;

    const int64_t t0_ns = monotonic_now_ns() + 2000000LL;
    const int64_t t_end_ns = t0_ns + static_cast<int64_t>(total_s * 1e9);
    for (auto& m : arms) {
        m->next_send_ns = t0_ns + m->phase_offset_ns;
    }

    // If park was entered from normal duration completion (count==0), the 1st Ctrl+C aborts immediately;
    // if entered from 1st Ctrl+C (count==1), the 2nd Ctrl+C (after 300 ms debounce) aborts immediately.
    const int park_abort_threshold = std::max(1, g_stop_tracker.count() + 1);
    auto should_abort = [&]() -> bool {
        if (is_park_phase) {
            return g_stop_tracker.count() >= park_abort_threshold;
        }
        return stop_requested();
    };

    while (!should_abort()) {
        const int64_t loop_now_ns = monotonic_now_ns();
        if (loop_now_ns >= t_end_ns) break;

        // 1) Non-blocking RX drain & tracking-envelope check
        for (std::size_t idx = 0; idx < n; ++idx) {
            auto& m = arms[idx];
            m->hw->recv_all(0);
            if (!m->in_flight) continue;
            const int64_t rx_now_ns = monotonic_now_ns();
            if (rx_now_ns > m->deadline_ns) {
                m->in_flight = false;
                m->consec_missed += 1;
                if (m->consec_missed >= 8) {
                    fault_reason = m->name + " 8 consecutive missed replies during " +
                                   (is_park_phase ? "park" : "home");
                    return false;
                }
                continue;
            }
            const auto cur = read_axis_stats(*m->hw);
            std::string rx_reason;
            const auto st = inspect_8axis_reply(m->baseline, cur, m->hw->get_bus_status().healthy(),
                                                ExpectedMotorState::kEnabled, &rx_reason, &motor_fault);
            if (st == FrameCheckStatus::kComplete) {
                commit_snapshot(*m, cur, rx_now_ns);
                m->in_flight = false;
                m->consec_missed = 0;
                if (m->has_q_cmd) {
                    std::array<double, kArmDof> qc7{}, qm7{};
                    for (std::size_t j = 0; j < kArmDof; ++j) {
                        qc7[j] = m->last_q_cmd[j];
                        qm7[j] = m->latest.q[j];
                    }
                    double ee_mm = 0.0;
                    std::string env_reason;
                    if (!check_tracking_envelope(m->last_q_cmd, m->latest.q, m->kdl.fk_tcp_pos(qc7),
                                                 m->kdl.fk_tcp_pos(qm7), cfg.safety, &ee_mm,
                                                 &env_reason)) {
                        fault_reason = m->name + " (" + (is_park_phase ? "park" : "home") + ") " + env_reason;
                        return false;
                    }
                }
            } else if (st == FrameCheckStatus::kMalformedOrFault) {
                fault_reason = m->name + " bus/motor fault during " +
                               (is_park_phase ? "park" : "home") + ": " + rx_reason;
                return false;
            }
        }
        if (should_abort()) break;

        // 2) Fire staggered 150 Hz phase slots
        int64_t next_wake_ns = monotonic_now_ns() + 150000LL;
        for (std::size_t idx = 0; idx < n; ++idx) {
            auto& m = arms[idx];
            const int64_t now_ns = monotonic_now_ns();
            const SlotAction act =
                evaluate_slot_schedule(now_ns, m->next_send_ns, sched.period_ns, kMaxSlotLatenessNs);
            if (act == SlotAction::kFire && !m->in_flight) {
                const double t_s = std::max(0.0, static_cast<double>(now_ns - t0_ns) / 1e9);
                std::array<double, kTotalDof> q_cmd{}, dq_cmd{};
                eval_multi_waypoint_quintic(plans[idx].waypoints, plans[idx].seg_durations_s,
                                            std::min(t_s, plans[idx].move_total_s), q_cmd, dq_cmd);
                if (t_s >= plans[idx].move_total_s) {
                    dq_cmd.fill(0.0);
                }

                std::array<double, kArmDof> q7{};
                for (std::size_t j = 0; j < kArmDof; ++j) q7[j] = q_cmd[j];

                std::array<double, kTotalDof> kp{}, kd{}, tau{};
                if (m->role == ArmRole::kLeader) {
                    const auto g = m->kdl.gravity(q7, m->leader_cfg.gravity_scale);
                    const auto tau_free = compute_leader_torque(m->leader_cfg, g, m->latest.dq);
                    double gain_scale = 1.0;
                    if (is_park_phase) {
                        gain_scale = quintic_blend(t_s / 0.25);
                    } else if (t_s >= max_move_s) {
                        const double u_h = (t_s - max_move_s) / std::max(0.05, t_handoff);
                        gain_scale = 1.0 - quintic_blend(u_h);
                    }
                    for (std::size_t j = 0; j < kTotalDof; ++j) {
                        kp[j] = kLeaderHomeKp[j] * gain_scale;
                        kd[j] = kLeaderHomeKd[j] * gain_scale;
                    }
                    for (std::size_t j = 0; j < kArmDof; ++j) {
                        tau[j] = gain_scale * g[j] + (1.0 - gain_scale) * tau_free[j];
                    }
                    tau[7] = 0.0;
                } else {
                    const auto g = m->kdl.gravity(q7, m->follower_cfg.gravity_scale);
                    double kp_scale = 0.65;
                    if (!is_park_phase && t_s >= max_move_s) {
                        const double u_h = (t_s - max_move_s) / std::max(0.05, t_handoff);
                        kp_scale = 0.65 + 0.35 * quintic_blend(u_h);
                    }
                    for (std::size_t j = 0; j < kArmDof; ++j) {
                        kp[j] = m->follower_cfg.kp[j] * kp_scale;
                        kd[j] = m->follower_cfg.kd[j];
                        tau[j] = g[j];
                    }
                    kp[7] = m->follower_cfg.kp[7];
                    kd[7] = m->follower_cfg.kd[7];
                    tau[7] = 0.0;
                }

                m->last_q_cmd = q_cmd;
                m->has_q_cmd = true;
                m->hw->recv_all(0);
                m->baseline = capture_baseline(*m->hw);
                send_mit_checked(*m->hw, m->name, kp, kd, q_cmd, dq_cmd, tau);
                m->in_flight = true;
                m->send_time_ns = now_ns;
                m->deadline_ns = now_ns + kRxDeadlineNs;
            }
            if (m->next_send_ns < next_wake_ns) next_wake_ns = m->next_send_ns;
        }
        if (should_abort()) break;
        if (next_wake_ns > monotonic_now_ns()) {
            sleep_until_ns(next_wake_ns);
        }
    }

    // Drain any final in-flight frame cleanly (skipped immediately on E-stop abort)
    const bool aborted = should_abort();
    for (auto& m : arms) {
        if (!aborted && m->in_flight) {
            sleep_until_ns(monotonic_now_ns() + 6000000LL);
            m->hw->recv_all(0);
            const auto cur = read_axis_stats(*m->hw);
            if (inspect_8axis_reply(m->baseline, cur, m->hw->get_bus_status().healthy(),
                                    ExpectedMotorState::kEnabled) == FrameCheckStatus::kComplete) {
                commit_snapshot(*m, cur, monotonic_now_ns());
            }
            m->in_flight = false;
        }
        m->has_q_cmd = false;
    }
    return !should_abort() && fault_reason.empty();
}

constexpr const char* kRuntimeAlertPath = "/run/openarm/runtime_alert.json";

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

void clear_runtime_alert() noexcept {
    std::remove(kRuntimeAlertPath);
}

std::string pretty_arm_label(const ManagedArm& m) {
    const std::string side = (m.side == "left") ? "Left" : "Right";
    const std::string role = (m.role == ArmRole::kLeader) ? "Leader" : "Follower";
    return side + " " + role;
}

std::vector<std::string> diagnose_fault_joints(const ManagedArm& m) {
    std::vector<std::string> bad;
    const auto cur = read_axis_stats(*m.hw);
    static constexpr const char* kNames[kTotalDof] = {
        "J1", "J2", "J3", "J4", "J5", "J6", "J7", "Gripper (J8)"};
    for (std::size_t i = 0; i < kTotalDof; ++i) {
        const bool silent = (cur[i].responses <= m.baseline.responses[i]);
        const bool malformed = (cur[i].malformed_frames > m.baseline.malformed_frames[i]);
        const bool err = (cur[i].error_code != 1 && cur[i].error_code != 0);
        if (silent || malformed || err) {
            bad.emplace_back(kNames[i]);
        }
    }
    return bad;
}

void write_runtime_alert(const ManagedArm* fault_arm,
                         const std::vector<std::string>& fault_joints,
                         const std::string& reason,
                         const MotorFault& motor_fault) noexcept {
    try {
        std::string title = "Runtime safety stop";
        std::string message = "Fault detected. Check controller output for the shutdown result.";
        std::string detail = reason;
        std::string arm_name = fault_arm ? fault_arm->name : "";
        std::string side = fault_arm ? fault_arm->side : "";
        std::string can_if = fault_arm ? fault_arm->can_if : "";

        if (motor_fault.joint != 0) {
            const std::string prefix = fault_arm ? pretty_arm_label(*fault_arm) + " · " : "";
            title = prefix + motor_fault.label();
            if (motor_fault.thermal()) {
                title += " over-temperature protection";
                message = "Let the motor cool for 3-5 min or longer. Power-cycle only after "
                          "shutdown, with the arm supported and the motor cool.";
            } else {
                title += " motor fault " + damiao_fault_label(motor_fault.code);
            }
        } else if (fault_arm) {
            const std::string label = pretty_arm_label(*fault_arm);
            if (!fault_joints.empty()) {
                std::string jlist;
                for (std::size_t i = 0; i < fault_joints.size(); ++i) {
                    if (i > 0) jlist += ", ";
                    jlist += fault_joints[i];
                }
                title = label + " · " + jlist + " connection lost";
                detail = "Check & reseat " + jlist + " CAN plug on " + label +
                         " before restarting. [" + reason + "]";
            } else {
                title = label + " (" + can_if + ") fault detected";
            }
        }

        const std::string tmp_path = std::string(kRuntimeAlertPath) + ".tmp";
        std::ofstream ofs(tmp_path, std::ios::trunc);
        if (!ofs) return;
        ofs << "{"
            << "\"active\":true,"
            << "\"severity\":\"warning\","
            << "\"title\":\"" << json_escape(title) << "\","
            << "\"message\":\"" << json_escape(message) << "\","
            << "\"detail\":\"" << json_escape(detail) << "\","
            << "\"arm\":\"" << json_escape(arm_name) << "\","
            << "\"side\":\"" << json_escape(side) << "\","
            << "\"can\":\"" << json_escape(can_if) << "\","
            << "\"fault_joints\":[";
        for (std::size_t i = 0; i < fault_joints.size(); ++i) {
            if (i > 0) ofs << ",";
            ofs << "\"" << json_escape(fault_joints[i]) << "\"";
        }
        ofs << "],"
            << "\"reason\":\"" << json_escape(reason) << "\""
            << "}\n";
        ofs.flush();
        ofs.close();
        std::rename(tmp_path.c_str(), kRuntimeAlertPath);
    } catch (...) {
    }
}

// Fault-isolated graceful descent:
// - Healthy arms execute their desk-safe reverse Park trajectory cleanly (NEVER dropped!).
// - The faulted arm runs a best-effort non-fatal 2.5 s damped gravity fade-out (kp=0, kd=safe_damp,
//   tau=alpha(t)*g(q)) so remaining healthy joints float softly down instead of slamming.
// - A deliberate user Ctrl+C during descent (stop_count >= abort_on_count) immediately aborts to disable_all().
void run_fault_graceful_descent(std::vector<std::unique_ptr<ManagedArm>>& arms,
                                std::size_t fault_arm_idx,
                                const UnifiedConfig& cfg,
                                const FourBusScheduleNs& sched,
                                int abort_on_count) {
    constexpr double kFaultFadeDurationS = 2.5;
    constexpr int64_t kMaxSlotLatenessNs = 800000LL;
    constexpr std::array<double, kTotalDof> kLeaderParkKp = {90.0, 90.0, 80.0, 90.0, 20.0, 24.0, 20.0, 10.0};
    constexpr std::array<double, kTotalDof> kLeaderParkKd = {2.8, 2.8, 2.4, 2.8, 0.5, 0.6, 0.5, 0.2};
    const std::array<double, kTotalDof> zero8{};

    const std::size_t n = arms.size();
    std::vector<bool> use_fade(n, false);
    std::vector<PlannedArmTrajectory> plans(n);
    double total_s = kFaultFadeDurationS;

    for (std::size_t idx = 0; idx < n; ++idx) {
        auto& m = arms[idx];
        m->in_flight = false;
        m->consec_missed = 0;
        if (idx == fault_arm_idx) {
            use_fade[idx] = true;
            // Clear latched BusStatus once so best-effort damped fade frames can still reach healthy J1..J7
            // if the fault was a transient single-motor (e.g. gripper J8) disconnect!
            m->hw->clear_bus_status();
            continue;
        }
        try {
            if (!m->latest.valid) {
                use_fade[idx] = true;
            } else {
                plans[idx] = build_and_verify_pose_trajectory(*m, cfg.poses, m->latest.q, /*is_park_phase=*/true);
                total_s = std::max(total_s, plans[idx].move_total_s + 0.15);
            }
        } catch (...) {
            use_fade[idx] = true;
        }
    }

    const int64_t t0_ns = monotonic_now_ns() + 2000000LL;
    const int64_t t_end_ns = t0_ns + static_cast<int64_t>(total_s * 1e9);
    for (auto& m : arms) {
        m->next_send_ns = t0_ns + m->phase_offset_ns;
    }

    std::cout << "\n[FAULT SOFT-LAND] Healthy arms parking smoothly while faulted arm fades softly over "
              << std::fixed << std::setprecision(1) << kFaultFadeDurationS
              << "s (Ctrl+C for instant E-stop)...\n";

    while (monotonic_now_ns() < t_end_ns) {
        if (g_stop_tracker.count() >= abort_on_count) {
            std::cout << "[FAULT SOFT-LAND ABORTED] User E-stop -> instant parallel disable!\n";
            return;
        }

        // 1) Non-blocking drain (updates live q for any responding joints, downgrades any newly-faulted healthy arm)
        for (std::size_t idx = 0; idx < n; ++idx) {
            auto& m = arms[idx];
            try {
                m->hw->recv_all(0);
            } catch (...) {
                use_fade[idx] = true;
                continue;
            }
            const auto cur = read_axis_stats(*m->hw);
            // Update individual fresh finite joint positions even on a degraded/faulted arm!
            for (std::size_t j = 0; j < kTotalDof; ++j) {
                if (cur[j].responses > m->baseline.responses[j] && std::isfinite(cur[j].q)) {
                    m->latest.q[j] = cur[j].q;
                    if (std::isfinite(cur[j].dq)) m->latest.dq[j] = cur[j].dq;
                }
            }
            if (!use_fade[idx] && !m->hw->get_bus_status().healthy()) {
                use_fade[idx] = true;
                m->hw->clear_bus_status();
            }
        }

        // 2) Fire staggered 150 Hz slots
        int64_t next_wake_ns = monotonic_now_ns() + 150000LL;
        for (std::size_t idx = 0; idx < n; ++idx) {
            auto& m = arms[idx];
            const int64_t now_ns = monotonic_now_ns();
            const SlotAction act =
                evaluate_slot_schedule(now_ns, m->next_send_ns, sched.period_ns, kMaxSlotLatenessNs);
            if (act == SlotAction::kFire) {
                const double t_s = std::max(0.0, static_cast<double>(now_ns - t0_ns) / 1e9);
                try {
                    m->hw->recv_all(0);
                    m->baseline = capture_baseline(*m->hw);
                    if (use_fade[idx]) {
                        std::array<double, kArmDof> q7{};
                        for (std::size_t j = 0; j < kArmDof; ++j) q7[j] = m->latest.q[j];
                        const auto& g_scale = (m->role == ArmRole::kLeader)
                                                  ? m->leader_cfg.gravity_scale
                                                  : m->follower_cfg.gravity_scale;
                        const auto g = m->kdl.gravity(q7, g_scale);
                        const auto fade = compute_fault_fade_command(
                            g, t_s, kFaultFadeDurationS, m->role == ArmRole::kLeader);
                        send_mit_checked(*m->hw, m->name, fade.kp, fade.kd, zero8, zero8, fade.tau);
                    } else {
                        std::array<double, kTotalDof> q_cmd{}, dq_cmd{};
                        eval_multi_waypoint_quintic(plans[idx].waypoints, plans[idx].seg_durations_s,
                                                    t_s, q_cmd, dq_cmd);
                        std::array<double, kArmDof> q7{};
                        for (std::size_t j = 0; j < kArmDof; ++j) q7[j] = q_cmd[j];
                        std::array<double, kTotalDof> kp{}, kd{}, tau{};
                        if (m->role == ArmRole::kLeader) {
                            const auto g = m->kdl.gravity(q7, m->leader_cfg.gravity_scale);
                            kp = kLeaderParkKp;
                            kd = kLeaderParkKd;
                            for (std::size_t j = 0; j < kArmDof; ++j) tau[j] = g[j];
                            tau[7] = 0.0;
                        } else {
                            const auto g = m->kdl.gravity(q7, m->follower_cfg.gravity_scale);
                            for (std::size_t j = 0; j < kArmDof; ++j) {
                                kp[j] = m->follower_cfg.kp[j] * 0.65;
                                kd[j] = m->follower_cfg.kd[j];
                                tau[j] = g[j];
                            }
                            kp[7] = m->follower_cfg.kp[7];
                            kd[7] = m->follower_cfg.kd[7];
                            tau[7] = 0.0;
                        }
                        send_mit_checked(*m->hw, m->name, kp, kd, q_cmd, dq_cmd, tau);
                    }
                } catch (...) {
                    // Best-effort during fault descent: never abort healthy arms because faulted bus threw.
                    use_fade[idx] = true;
                }
            }
            if (m->next_send_ns < next_wake_ns) next_wake_ns = m->next_send_ns;
        }
        if (next_wake_ns > monotonic_now_ns()) {
            sleep_until_ns(next_wake_ns);
        }
    }
    std::cout << "[FAULT SOFT-LAND OK] All arms smoothly lowered; disabling motors.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto& limit = follower_jaw_limit();
        if (limit.enabled()) {
            std::printf("[J8] follower gripper torque cap active: %.2f Nm "
                        "(step-down %.2f Nm @ >=%.2f Nm), zero feedforward\n",
                        limit.ceiling_nm, limit.step_down_nm, limit.measured_threshold_nm);
            std::fflush(stdout);
        } else {
            std::cerr << "[J8] WARNING: follower gripper torque cap disabled for diagnostics\n";
        }
        std::string config_path =
            "configs/openarm/calibrated_openarm_params.json";
        std::string side_arg = "left";
        std::string mode_arg = "teleop";
        std::string vl1s_socket = "none";
        std::string policy_socket = "/run/openarm/openarm-policy.sock";
        std::string control_socket = "none";
        std::string log_csv_path;
        int rt_priority = 0;
        bool no_right_ft = false;
        bool simulate_teleop_input = false;
        bool home_first = false;
        bool park_on_exit = false;
        bool check_only = false;
        bool probe_only = false;
        double duration_s = 0.0;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto need = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                return argv[++i];
            };
            if (a == "--help" || a == "-h") {
                print_usage(argv[0]);
                return 0;
            } else if (a == "--config") {
                config_path = need("--config");
            } else if (a == "--side") {
                side_arg = need("--side");
            } else if (a == "--mode") {
                mode_arg = need("--mode");
            } else if (a == "--no-right-ft") {
                no_right_ft = true;
            } else if (a == "--duration") {
                duration_s = parse_strict_double(need("--duration"), "--duration");
            } else if (a == "--vl1s-socket") {
                vl1s_socket = need("--vl1s-socket");
            } else if (a == "--policy-socket") {
                policy_socket = need("--policy-socket");
            } else if (a == "--control-socket") {
                control_socket = need("--control-socket");
            } else if (a == "--rt-priority") {
                rt_priority = static_cast<int>(parse_strict_double(need("--rt-priority"), "--rt-priority"));
            } else if (a == "--log-csv") {
                log_csv_path = need("--log-csv");
            } else if (a == "--simulate-teleop-input") {
                simulate_teleop_input = true;
            } else if (a == "--home-first") {
                home_first = true;
            } else if (a == "--park-on-exit") {
                park_on_exit = true;
            } else if (a == "--check-only") {
                check_only = true;
            } else if (a == "--probe-only") {
                probe_only = true;
            } else {
                std::cerr << "Unknown option: " << a << "\n";
                print_usage(argv[0]);
                return 2;
            }
        }

        if (duration_s < 0.0 || duration_s > 86400.0) {
            throw std::runtime_error("--duration must be in [0, 86400] seconds");
        }
        if (mode_arg != "teleop" && mode_arg != "leader-only" && mode_arg != "policy-exec") {
            throw std::runtime_error("Invalid --mode: " + mode_arg);
        }

        const UnifiedConfig cfg = load_unified_config(config_path, no_right_ft);
        const FourBusScheduleNs sched = compute_four_bus_schedule(cfg.control_hz);

        std::vector<std::string> sides;
        if (side_arg == "both") {
            sides = {"left", "right"};
        } else if (side_arg == "left" || side_arg == "right") {
            sides = {side_arg};
        } else {
            throw std::runtime_error("Invalid --side: " + side_arg);
        }

        std::vector<std::unique_ptr<ManagedArm>> arms;
        ManagedArm* left_leader = nullptr;
        ManagedArm* right_leader = nullptr;

        for (const auto& s : sides) {
            const bool is_left = (s == "left");
            if (mode_arg == "teleop" || mode_arg == "leader-only") {
                auto m = std::make_unique<ManagedArm>();
                m->name = s + "_leader";
                m->side = s;
                m->role = ArmRole::kLeader;
                m->leader_cfg = is_left ? cfg.left_leader : cfg.right_leader;
                m->can_if = m->leader_cfg.can_interface;
                m->expected_parentdev = m->leader_cfg.expected_parentdev;
                m->limits = is_left ? cfg.safety.left_limits : cfg.safety.right_limits;
                m->phase_offset_ns = is_left ? sched.left_leader_offset_ns
                                             : (sides.size() == 1 ? 0 : sched.right_leader_offset_ns);
                m->kdl.init(cfg.leader_urdf, cfg.root_link, s);
                if (is_left) left_leader = m.get();
                else right_leader = m.get();
                arms.push_back(std::move(m));
            }
            if (mode_arg == "teleop" || mode_arg == "policy-exec") {
                auto m = std::make_unique<ManagedArm>();
                m->name = s + "_follower";
                m->side = s;
                m->role = ArmRole::kFollower;
                m->follower_cfg = is_left ? cfg.left_follower : cfg.right_follower;
                m->can_if = m->follower_cfg.can_interface;
                m->expected_parentdev = m->follower_cfg.expected_parentdev;
                m->limits = is_left ? cfg.safety.left_limits : cfg.safety.right_limits;
                m->phase_offset_ns = is_left ? sched.left_follower_offset_ns
                                             : (sides.size() == 1 ? sched.left_follower_offset_ns
                                                                  : sched.right_follower_offset_ns);
                m->kdl.init(cfg.follower_urdf, cfg.root_link, s, m->follower_cfg.payload);
                arms.push_back(std::move(m));
            }
        }

        // Offline check: verify KDL gravity, TCP FK, AND RealDesk homing/park clearance on every arm!
        std::array<double, kArmDof> q_zero{};
        for (auto& m : arms) {
            const auto& scale = (m->role == ArmRole::kLeader) ? m->leader_cfg.gravity_scale
                                                              : m->follower_cfg.gravity_scale;
            const auto g = m->kdl.gravity(q_zero, scale);
            const auto tcp = m->kdl.fk_tcp_pos(q_zero);
            const bool is_left = (m->side == "left");
            std::array<double, kTotalDof> q_park8{}, q_ready8{};
            const auto& p7 = is_left ? cfg.poses.left_park_rad : cfg.poses.right_park_rad;
            const auto& r7 = is_left ? cfg.poses.left_ready_rad : cfg.poses.right_ready_rad;
            for (std::size_t j = 0; j < kArmDof; ++j) {
                q_park8[j] = p7[j];
                q_ready8[j] = r7[j];
            }
            (void)build_and_verify_pose_trajectory(*m, cfg.poses, q_park8, false);
            (void)build_and_verify_pose_trajectory(*m, cfg.poses, q_ready8, true);
            std::cout << "[CHECK OK] " << m->name << " can=" << m->can_if
                      << " usb=" << (m->expected_parentdev.empty() ? "any" : m->expected_parentdev)
                      << " phase=" << std::fixed << std::setprecision(2)
                      << (m->phase_offset_ns / 1e6) << "ms"
                      << " payload=" << (m->kdl.has_payload() ? "ON" : "OFF")
                      << " g0_J4=" << std::setprecision(3) << g[3]
                      << "Nm tcp0_z=" << tcp[2] << "m desk_home_park=CLEAR\n";
        }
        if (check_only) {
            std::cout << "[CHECK-ONLY] Config, URDF/KDL (TCP), and 4-slot 150 Hz schedule verified. No CAN opened.\n";
            return 0;
        }

        {
            struct sigaction sa {};
            sa.sa_handler = signal_handler;
            sigemptyset(&sa.sa_mask);
            sigaddset(&sa.sa_mask, SIGINT);
            sigaddset(&sa.sa_mask, SIGTERM);
            sa.sa_flags = 0;
            sigaction(SIGINT, &sa, nullptr);
            sigaction(SIGTERM, &sa, nullptr);
        }

        // RAII parallel shutdown guard installed BEFORE opening live CAN so any exception or signal sweeps all opened buses.
        bool all_disabled_ok = true;
        struct ShutdownGuard {
            std::vector<std::unique_ptr<ManagedArm>>& arms;
            bool& all_ok;
            bool done = false;
            bool shutdown_now() noexcept {
                if (done) return all_ok;
                done = true;
                all_ok = verified_disable_all_arms(arms);
                return all_ok;
            }
            ~ShutdownGuard() noexcept { shutdown_now(); }
        } shutdown_guard{arms, all_disabled_ok};

        for (auto& m : arms) {
            open_and_probe_disabled(*m);
        }
        if (probe_only) {
            const bool dis_ok = shutdown_guard.shutdown_now();
            std::cout << "[PROBE-ONLY] All configured arms verified USB-ID + MIT + 8/8 DISABLED ("
                      << (dis_ok ? "ALL_OK" : "INCOMPLETE") << "). Exiting safely.\n";
            return dis_ok ? 0 : 1;
        }

        NonBlockingVl1sSender vl1s((mode_arg == "teleop" || mode_arg == "policy-exec") ? vl1s_socket : "none");
        NonBlockingPolicyReceiver policy_rx(mode_arg == "policy-exec" ? policy_socket : "none");
        NonBlockingControlServer control_srv(mode_arg == "teleop" ? control_socket : "none");
        maybe_enable_realtime(rt_priority);
        ArmFrameSnapshot policy_left{}, policy_right{};
        bool policy_stopped = false;
        RateAccumulator vl1s_acc_left(cfg.vl1s_publish_hz, cfg.control_hz);
        RateAccumulator vl1s_acc_right(cfg.vl1s_publish_hz, cfg.control_hz);
        uint64_t vl1s_seq_left = 0, vl1s_seq_right = 0;

        // Explicitly enable each arm (checking stop flag before EVERY step), verify 8/8 ENABLED,
        // and verify initial gravity-compensated hold reply before entering the 150 Hz loop.
        const std::array<double, kTotalDof> zero8{};
        for (auto& m : arms) {
            throw_if_stop_requested("pre_enable");
            m->hw->recv_all(0);
            const auto enable_base = capture_baseline(*m->hw);
            m->hw->enable_all();
            m->enabled = true;
            bool en_ok = false;
            std::string en_reason;
            const int64_t en_dl = monotonic_now_ns() + 40000000LL;
            while (monotonic_now_ns() < en_dl) {
                throw_if_stop_requested("enable_wait");
                m->hw->recv_all(500);
                const auto cur = read_axis_stats(*m->hw);
                const auto st = inspect_8axis_reply(enable_base, cur, m->hw->get_bus_status().healthy(),
                                                    ExpectedMotorState::kEnabled, &en_reason);
                if (st == FrameCheckStatus::kComplete) {
                    commit_snapshot(*m, cur, monotonic_now_ns());
                    en_ok = true;
                    break;
                }
                if (st == FrameCheckStatus::kMalformedOrFault) break;
            }
            if (!en_ok) {
                throw std::runtime_error(m->name + " enable_all verification failed: " +
                                         (en_reason.empty() ? "incomplete 8/8 ENABLED reply" : en_reason));
            }

            throw_if_stop_requested("initial_hold");
            m->policy_hold_q = m->latest.q;
            std::array<double, kArmDof> q7{};
            for (std::size_t i = 0; i < kArmDof; ++i) q7[i] = m->latest.q[i];
            m->hw->recv_all(0);
            const auto hold_base = capture_baseline(*m->hw);
            if (m->role == ArmRole::kLeader) {
                const auto g = m->kdl.gravity(q7, m->leader_cfg.gravity_scale);
                const auto tau = compute_leader_torque(m->leader_cfg, g, zero8);
                send_mit_checked(*m->hw, m->name, zero8, zero8, zero8, zero8, tau);
            } else {
                const auto g = m->kdl.gravity(q7, m->follower_cfg.gravity_scale);
                std::array<double, kTotalDof> tau{};
                for (std::size_t i = 0; i < kArmDof; ++i) tau[i] = g[i];
                send_mit_checked(*m->hw, m->name, m->follower_cfg.kp, m->follower_cfg.kd,
                                 m->latest.q, zero8, tau);
            }
            bool hold_ok = false;
            std::string hold_reason;
            const int64_t hold_dl = monotonic_now_ns() + 20000000LL;
            while (monotonic_now_ns() < hold_dl) {
                throw_if_stop_requested("hold_wait");
                m->hw->recv_all(500);
                const auto cur = read_axis_stats(*m->hw);
                const auto st = inspect_8axis_reply(hold_base, cur, m->hw->get_bus_status().healthy(),
                                                    ExpectedMotorState::kEnabled, &hold_reason);
                if (st == FrameCheckStatus::kComplete) {
                    commit_snapshot(*m, cur, monotonic_now_ns());
                    hold_ok = true;
                    break;
                }
                if (st == FrameCheckStatus::kMalformedOrFault) break;
            }
            if (!hold_ok) {
                throw std::runtime_error(m->name + " initial hold verification failed: " +
                                         (hold_reason.empty() ? "incomplete 8/8 reply" : hold_reason));
            }
        }

        // All arms now have verified hold replies. A stop can use normal parking.
        std::string fault_reason;
        MotorFault motor_fault;
        std::size_t fault_arm_idx = arms.size();
        std::vector<std::string> fault_joints;
        SafetyConfig live_safety = cfg.safety;

        if (home_first && !stop_requested()) {
            std::cout << "[HOME] Running two-stage Lift->Ready homing + leader handoff...\n";
            if (run_staggered_pose_phase(arms, cfg, sched, false, fault_reason, motor_fault)) {
                std::cout << "[HOME OK] All arms at READY pose & leaders floating smoothly.\n";
                clear_runtime_alert();
                for (auto& m : arms) m->policy_hold_q = m->latest.q;
                live_safety.soft_align_duration_s = std::min(live_safety.soft_align_duration_s, 0.3);
            } else if (fault_reason.empty() && stop_requested()) {
                // Preserve the signal count. The common exit path plans from
                // measured poses on the first stop and honors a second stop.
                std::cout << "[HOME ABORTED] Stop requested during homing.\n";
            } else {
                const bool disabled_ok = shutdown_guard.shutdown_now();
                if (motor_fault.joint != 0) write_runtime_alert(nullptr, {}, fault_reason, motor_fault);
                std::cerr << "[HOME FAULT] " << fault_reason << "\n";
                std::cout << "  verified_8axis_disabled=" << (disabled_ok ? "ALL_OK" : "INCOMPLETE") << "\n";
                return 1;
            }
        } else {
            clear_runtime_alert();
        }

        const int64_t t_start_ns = monotonic_now_ns() + 2000000LL;
        const int64_t t_end_ns =
            (duration_s > 0.0) ? (t_start_ns + static_cast<int64_t>(duration_s * 1e9)) : INT64_MAX;
        for (auto& m : arms) {
            m->next_send_ns = t_start_ns + m->phase_offset_ns;
            if (mode_arg == "teleop") {
                m->align_started = true;
                m->align_start_ns = t_start_ns;
            }
        }

        std::cout << "[LIVE] Unified C++ 150 Hz active (mode=" << mode_arg
                  << ", side=" << side_arg << ", right_ft=" << (!no_right_ft ? "ON" : "OFF")
                  << ", home=" << (home_first ? "ON" : "OFF")
                  << ", park=" << (park_on_exit ? "ON" : "OFF")
                  << "); Ctrl+C disables all arms.\n";

        constexpr int64_t kRxDeadlineNs = 6200000LL;       // 6.2 ms bounded CAN FD RTT
        constexpr int64_t kMaxSlotLatenessNs = 800000LL;   // 0.8 ms (< 1.36 ms min inter-slot gap)
        std::vector<TraceRow> trace_rows;
        if (!log_csv_path.empty()) {
            const std::size_t est = static_cast<std::size_t>(
                (duration_s > 0.0 ? std::min(duration_s, 120.0) : 60.0) * cfg.control_hz * arms.size());
            trace_rows.reserve(est + 512);
        }

        while (!stop_requested()) {
            const int64_t loop_now_ns = monotonic_now_ns();
            if (loop_now_ns >= t_end_ns) break;

            if (mode_arg == "policy-exec" && !policy_stopped) {
                const double timeout = cfg.safety.bus_freshness_timeout_s;
                policy_rx.poll_latest(policy_left, policy_right, timeout);
                if ((side_arg != "right" && policy_stream_expired(policy_left, loop_now_ns, timeout)) ||
                    (side_arg != "left" && policy_stream_expired(policy_right, loop_now_ns, timeout))) {
                    policy_stopped = true;
                    // Make the loss of command authority visible to senders.
                    policy_rx.close_input();
                    for (auto& arm : arms) {
                        if (arm->has_q_cmd) arm->policy_hold_q = arm->last_q_cmd;
                    }
                    std::cerr << "[HOLD] OAP1 expired. Holding last commands. Stop to park before restarting policy.\n";
                }
            }
            if (mode_arg == "teleop") {
                const int cfd = control_srv.poll_adjust_request();
                if (cfd >= 0) {
                    std::cout << "[CONTROL] ADJUST_POSITION requested -> running v4 desk-safe home...\n";
                    std::string adj_fault;
                    const bool adj_ok = run_staggered_pose_phase(arms, cfg, sched, false, adj_fault,
                                                                 motor_fault);
                    NonBlockingControlServer::reply_and_close(cfd, adj_ok, adj_fault);
                    if (!adj_ok) {
                        if (adj_fault.empty() && stop_requested()) break;
                        fault_reason = adj_fault.empty() ? "ADJUST_POSITION aborted" : adj_fault;
                        g_stop_tracker.record_signal(monotonic_now_ns(), 0);
                        break;
                    }
                    const int64_t resume_ns = monotonic_now_ns() + 2000000LL;
                    for (auto& m : arms) {
                        m->follower_filter = FollowerFilterState{};
                        m->next_send_ns = resume_ns + m->phase_offset_ns;
                        m->align_started = true;
                        m->align_start_ns = resume_ns;
                    }
                    live_safety.soft_align_duration_s = std::min(live_safety.soft_align_duration_s, 0.3);
                    std::cout << "[CONTROL OK] ADJUST_POSITION completed; 150 Hz teleop resumed.\n";
                    continue;
                }
            }

            // 1) Non-blocking drain of all active CAN buses (overlapped RTTs!)
            for (std::size_t arm_idx = 0; arm_idx < arms.size(); ++arm_idx) {
                auto& m = arms[arm_idx];
                m->hw->recv_all(0);
                if (!m->in_flight) continue;
                const int64_t rx_now_ns = monotonic_now_ns();
                if (rx_now_ns > m->deadline_ns) {
                    m->in_flight = false;
                    m->missed_rx += 1;
                    m->consec_missed += 1;
                    if (m->consec_missed >= 8) {
                        fault_reason = m->name + " 8 consecutive incomplete/late 8-axis replies";
                        fault_arm_idx = arm_idx;
                        fault_joints = diagnose_fault_joints(*m);
                        g_stop_tracker.record_signal(monotonic_now_ns(), 0);
                        break;
                    }
                    continue;
                }
                const auto cur = read_axis_stats(*m->hw);
                std::string rx_reason;
                const auto st = inspect_8axis_reply(m->baseline, cur, m->hw->get_bus_status().healthy(),
                                                    ExpectedMotorState::kEnabled, &rx_reason, &motor_fault);
                if (st == FrameCheckStatus::kComplete) {
                    const double rtt_ms = static_cast<double>(rx_now_ns - m->send_time_ns) / 1e6;
                    if (rtt_ms > m->rtt_max_ms) m->rtt_max_ms = rtt_ms;
                    commit_snapshot(*m, cur, rx_now_ns);
                    m->in_flight = false;
                    m->consec_missed = 0;

                    if (m->role == ArmRole::kFollower && m->has_q_cmd) {
                        const bool is_left = (m->side == "left");
                        // Enforce BOTH 28 deg per-joint AND 100 mm TCP following error during BOTH soft-align and tracking!
                        std::array<double, kArmDof> q_cmd7{}, q_meas7{};
                        for (std::size_t i = 0; i < kArmDof; ++i) {
                            q_cmd7[i] = m->last_q_cmd[i];
                            q_meas7[i] = m->latest.q[i];
                        }
                        const auto tcp_cmd = m->kdl.fk_tcp_pos(q_cmd7);
                        const auto tcp_meas = m->kdl.fk_tcp_pos(q_meas7);
                        double ee_mm = 0.0;
                        std::string env_reason;
                        if (!check_tracking_envelope(m->last_q_cmd, m->latest.q, tcp_cmd, tcp_meas,
                                                     cfg.safety, &ee_mm, &env_reason)) {
                            fault_reason = m->name + " " + env_reason;
                            fault_arm_idx = arm_idx;
                            fault_joints = diagnose_fault_joints(*m);
                            g_stop_tracker.record_signal(monotonic_now_ns(), 0);
                            break;
                        }
                        m->ee_err_sum_mm += ee_mm;
                        m->ee_err_count += 1;
                        if (ee_mm > m->ee_err_max_mm) m->ee_err_max_mm = ee_mm;

                        if (!log_csv_path.empty() && trace_rows.size() < 200000) {
                            TraceRow row{};
                            row.t_s = static_cast<double>(rx_now_ns - t_start_ns) / 1e9;
                            row.arm_idx = static_cast<uint8_t>(arm_idx);
                            row.q_cmd = m->last_q_cmd;
                            row.q_meas = m->latest.q;
                            row.dq_meas = m->latest.dq;
                            row.tau_meas = m->latest.tau;
                            row.tcp_err_mm = ee_mm;
                            trace_rows.push_back(row);
                        }

                        // Publish paired state at 100 Hz in both teleop and policy-exec modes.
                        if ((mode_arg == "teleop" && m->has_in_flight_leader_q) ||
                            mode_arg == "policy-exec") {
                            auto& acc = is_left ? vl1s_acc_left : vl1s_acc_right;
                            auto& seq = is_left ? vl1s_seq_left : vl1s_seq_right;
                            if (acc.tick()) {
                                const auto& cmd_q =
                                    (mode_arg == "teleop") ? m->in_flight_leader_q : m->latest.q;
                                vl1s.send(is_left ? 0 : 1, seq, static_cast<uint64_t>(rx_now_ns),
                                          cmd_q, m->latest.q);
                            }
                        }
                    }
                } else if (st == FrameCheckStatus::kMalformedOrFault) {
                    fault_reason = m->name + " bus/motor fault: " + rx_reason;
                    fault_arm_idx = arm_idx;
                    fault_joints = diagnose_fault_joints(*m);
                    g_stop_tracker.record_signal(monotonic_now_ns(), 0);
                    break;
                }
            }
            if (stop_requested()) break;

            // 2) Fire scheduled 150 Hz phase slots (fresh clock per arm, skip expired slots without bursting!)
            int64_t next_wake_ns = monotonic_now_ns() + 150000LL;
            for (std::size_t arm_idx = 0; arm_idx < arms.size(); ++arm_idx) {
                auto& m = arms[arm_idx];
                const int64_t now_ns = monotonic_now_ns();
                const SlotAction act =
                    evaluate_slot_schedule(now_ns, m->next_send_ns, sched.period_ns, kMaxSlotLatenessNs);
                if (act == SlotAction::kSkipOverrun) {
                    m->overruns += 1;
                } else if (act == SlotAction::kFire && !m->in_flight) {
                    if (m->role == ArmRole::kLeader) {
                        std::array<double, kArmDof> q7{};
                        for (std::size_t i = 0; i < kArmDof; ++i) q7[i] = m->latest.q[i];
                        const auto g = m->kdl.gravity(q7, m->leader_cfg.gravity_scale);
                        const auto tau = compute_leader_torque(m->leader_cfg, g, m->latest.dq);
                        m->hw->recv_all(0);
                        m->baseline = capture_baseline(*m->hw);
                        send_mit_checked(*m->hw, m->name, zero8, zero8, zero8, zero8, tau);
                    } else {
                        const bool is_left = (m->side == "left");
                        const bool is_policy = (mode_arg == "policy-exec");
                        const ArmFrameSnapshot* src =
                            is_policy
                                ? (is_left ? &policy_left : &policy_right)
                                : (is_left ? (left_leader ? &left_leader->latest : nullptr)
                                           : (right_leader ? &right_leader->latest : nullptr));
                        const GripperMapConfig& lead_gmap =
                            is_left ? cfg.left_leader.gripper_map : cfg.right_leader.gripper_map;
                        // Evaluate policy age at the same poll boundary for both sides.
                        const int64_t source_now_ns = is_policy ? loop_now_ns : now_ns;
                        const double age_s =
                            (src && src->valid)
                                ? std::max(0.0, static_cast<double>(source_now_ns - static_cast<int64_t>(src->monotonic_ns)) / 1e9)
                                : 1e9;
                        if (is_policy && (policy_stopped || !src || !src->valid)) {
                            // Initial enable pose before the first packet, last command on stream loss.
                            std::array<double, kArmDof> q7{};
                            for (std::size_t i = 0; i < kArmDof; ++i) q7[i] = m->policy_hold_q[i];
                            const auto g = m->kdl.gravity(q7, m->follower_cfg.gravity_scale);
                            std::array<double, kTotalDof> tau{};
                            for (std::size_t i = 0; i < kArmDof; ++i) tau[i] = g[i];
                            m->last_q_cmd = m->policy_hold_q;
                            m->has_q_cmd = true;
                            m->has_in_flight_leader_q = false;
                            m->hw->recv_all(0);
                            m->baseline = capture_baseline(*m->hw);
                            send_mit_checked(*m->hw, m->name, m->follower_cfg.kp, m->follower_cfg.kd,
                                             m->policy_hold_q, zero8, tau);
                        } else {
                            if (!m->align_started) {
                                m->align_started = true;
                                m->align_start_ns = now_ns;
                            }
                            const double elapsed_s = static_cast<double>(now_ns - m->align_start_ns) / 1e9;
                            const bool use_policy_law = is_policy && !simulate_teleop_input;
                            auto step = compute_follower_targets(
                                m->follower_cfg, lead_gmap, live_safety, m->limits, cfg.control_hz,
                                elapsed_s, age_s, *src, m->latest.q, m->follower_filter, use_policy_law);
                            if (step.fault) {
                                fault_reason = m->name + ": " + step.fault_reason;
                                fault_arm_idx = arm_idx;
                                fault_joints = diagnose_fault_joints(*m);
                                g_stop_tracker.record_signal(monotonic_now_ns(), 0);
                                break;
                            }
                            std::array<double, kArmDof> q_cmd7{}, dq_cmd7{};
                            for (std::size_t i = 0; i < kArmDof; ++i) {
                                q_cmd7[i] = step.q_cmd[i];
                                dq_cmd7[i] = step.dq_cmd[i];
                            }
                            const auto g = m->kdl.gravity(q_cmd7, m->follower_cfg.gravity_scale);
                            const auto dyn = step.aligned
                                                 ? m->kdl.rne_dynamic(q_cmd7, dq_cmd7, step.ddq_filt_arm)
                                                 : std::array<double, kArmDof>{};
                            const auto tau_ff = assemble_follower_tau_ff(
                                m->follower_cfg, g, dyn, step.dq_cmd, use_policy_law);
                            m->last_q_cmd = step.q_cmd;
                            m->has_q_cmd = true;
                            m->in_flight_leader_q = src->q;
                            m->has_in_flight_leader_q = true;
                            m->hw->recv_all(0);
                            m->baseline = capture_baseline(*m->hw);
                            send_mit_checked(*m->hw, m->name, m->follower_cfg.kp, m->follower_cfg.kd,
                                             step.q_cmd, step.dq_cmd, tau_ff);
                        }
                    }
                    m->in_flight = true;
                    m->send_time_ns = now_ns;
                    m->deadline_ns = now_ns + kRxDeadlineNs;
                    m->ticks += 1;
                }
                if (m->next_send_ns < next_wake_ns) next_wake_ns = m->next_send_ns;
            }
            if (stop_requested()) break;
            if (next_wake_ns > monotonic_now_ns()) {
                sleep_until_ns(next_wake_ns);
            }
        }

        // Fault-isolated graceful descent OR clean reverse park (deliberate 2nd Ctrl+C = instant E-stop!).
        if (!fault_reason.empty()) {
            const ManagedArm* fault_arm = (fault_arm_idx < arms.size()) ? arms[fault_arm_idx].get() : nullptr;
            write_runtime_alert(fault_arm, fault_joints, fault_reason, motor_fault);
            const int abort_on_count = g_stop_tracker.count() + 1;
            run_fault_graceful_descent(arms, fault_arm_idx, cfg, sched, abort_on_count);
        } else if (park_on_exit && g_stop_tracker.count() <= 1) {
            std::cout << "\n[PARK] Smoothly parking all arms to park_deg (Ctrl+C again for instant E-stop)...\n";
            std::string park_fault;
            if (run_staggered_pose_phase(arms, cfg, sched, true, park_fault, motor_fault)) {
                std::cout << "[PARK OK] All arms smoothly parked.\n";
            } else if (!park_fault.empty()) {
                fault_reason = park_fault;
                write_runtime_alert(nullptr, {}, fault_reason, motor_fault);
                run_fault_graceful_descent(arms, arms.size(), cfg, sched, g_stop_tracker.count() + 1);
            } else {
                std::cout << "[PARK ABORTED] 2nd Ctrl+C received -> instant parallel disable!\n";
            }
        }

        // Immediately broadcast disable_all() to ALL arms in parallel and verify 8/8 DISABLED before summary!
        const bool disabled_ok = shutdown_guard.shutdown_now();

        std::cout << "\n=== UNIFIED C++ 150 Hz SUMMARY ===\n";
        std::cout << "  verified_8axis_disabled=" << (disabled_ok ? "ALL_OK" : "INCOMPLETE") << "\n";
        if (!fault_reason.empty()) {
            std::cerr << "[FAULT LATCHED] " << fault_reason << "\n";
        }
        for (const auto& m : arms) {
            std::cout << "  " << m->name << " (" << m->can_if << "): ticks=" << m->ticks
                      << " missed=" << m->missed_rx << " overruns=" << m->overruns
                      << " rtt_max=" << std::fixed << std::setprecision(2) << m->rtt_max_ms << "ms";
            if (m->ee_err_count > 0) {
                std::cout << " tcp_mean=" << (m->ee_err_sum_mm / m->ee_err_count)
                          << "mm tcp_max=" << m->ee_err_max_mm << "mm";
            }
            std::cout << "\n";
        }
        if ((mode_arg == "teleop" || mode_arg == "policy-exec") &&
            vl1s_socket != "none" && !vl1s_socket.empty()) {
            std::cout << "  VL1S sent=" << vl1s.sent_ok() << " no_listener=" << vl1s.no_listener()
                      << " dropped=" << vl1s.dropped()
                      << " invalid_skipped=" << vl1s.invalid_skipped() << "\n";
        }
        if (!log_csv_path.empty()) {
            std::ofstream ofs(log_csv_path);
            if (ofs.is_open()) {
                ofs << "t_s,arm";
                for (int i = 0; i < 8; ++i) ofs << ",q_cmd_" << (i + 1);
                for (int i = 0; i < 8; ++i) ofs << ",q_meas_" << (i + 1);
                for (int i = 0; i < 8; ++i) ofs << ",dq_meas_" << (i + 1);
                for (int i = 0; i < 8; ++i) ofs << ",tau_meas_" << (i + 1);
                ofs << ",tcp_err_mm\n";
                ofs << std::fixed << std::setprecision(6);
                for (const auto& r : trace_rows) {
                    ofs << r.t_s << "," << arms[r.arm_idx]->name;
                    for (double v : r.q_cmd) ofs << "," << v;
                    for (double v : r.q_meas) ofs << "," << v;
                    for (double v : r.dq_meas) ofs << "," << v;
                    for (double v : r.tau_meas) ofs << "," << v;
                    ofs << "," << r.tcp_err_mm << "\n";
                }
                std::cout << "  LOG CSV saved: " << log_csv_path << " (" << trace_rows.size()
                          << " rows)\n";
            }
        }
        return (fault_reason.empty() && disabled_ok) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}
