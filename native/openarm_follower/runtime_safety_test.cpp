#include "runtime_safety.hpp"

#include <pthread.h>
#include <sched.h>

#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void expect_can_failure(const vlai_l1::CanHealthSnapshot& baseline,
                        const std::function<void(vlai_l1::CanHealthSnapshot&)>& mutate,
                        bool allow_single_receive_error = false) {
    auto current = baseline;
    mutate(current);
    try {
        vlai_l1::require_can_health("can-test", baseline, current, allow_single_receive_error);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("unhealthy CAN transition was accepted");
}

vlai_l1::JointSafetyLimits joint_limits() {
    vlai_l1::JointSafetyLimits limits;
    limits.min_deg.fill(-90.0);
    limits.max_deg.fill(90.0);
    limits.max_following_error_deg.fill(10.0);
    limits.following_error_timeout_ns = 100'000'000;
    return limits;
}

double radians(double degrees) { return degrees * 3.14159265358979323846 / 180.0; }

}  // namespace

int main() {
    try {
        require(vlai_l1::bounded_fifo_priority(50, 20) == 20,
                "FIFO requests above the tracked value must be capped");
        require(vlai_l1::bounded_fifo_priority(10, 20) == 10,
                "FIFO requests below the tracked value must be preserved");
        require(vlai_l1::bounded_fifo_priority(50, 0) == 50,
                "a disabled cap must preserve the request");
        vlai_l1::configure_fifo_priority_cap(20);
        const sched_param normal_priority{0};
        require(pthread_setschedparam(pthread_self(), SCHED_OTHER, &normal_priority) == 0,
                "pthread scheduling interposition must resolve the host implementation");

        vlai_l1::CanHealthSnapshot baseline;
        baseline.state = CAN_STATE_ERROR_ACTIVE;
        vlai_l1::require_can_health("can-test", baseline, baseline);

        std::vector<std::function<void(vlai_l1::CanHealthSnapshot&)>> faults{
            [](auto& value) { value.state = CAN_STATE_ERROR_WARNING; },
            [](auto& value) { value.live_errors.txerr = 1; },
            [](auto& value) { value.live_errors.rxerr = 1; },
            [](auto& value) { value.cumulative.bus_error = 1; },
            [](auto& value) { value.cumulative.error_warning = 1; },
            [](auto& value) { value.cumulative.error_passive = 1; },
            [](auto& value) { value.cumulative.bus_off = 1; },
            [](auto& value) { value.cumulative.arbitration_lost = 1; },
            [](auto& value) { value.cumulative.restarts = 1; },
        };
        for (const auto& fault : faults) {
            expect_can_failure(baseline, fault);
        }

        auto single_receive_error = baseline;
        single_receive_error.live_errors.rxerr = 1;
        vlai_l1::require_can_health("can-test", baseline, single_receive_error, true);
        expect_can_failure(baseline, [](auto& v) { v.live_errors.rxerr = 2; }, true);
        expect_can_failure(baseline, [](auto& v) { v.live_errors.txerr = 1; }, true);
        expect_can_failure(baseline, [](auto& v) { v.state = CAN_STATE_ERROR_WARNING; }, true);
        expect_can_failure(baseline, [](auto& v) { v.cumulative.bus_error = 1; }, true);
        expect_can_failure(baseline, [](auto& v) { v.cumulative.restarts = 1; }, true);
        expect_can_failure(single_receive_error, [](auto&) {}, true);

        auto transient = baseline;
        transient.live_errors.rxerr = 1;
        transient.cumulative.bus_error = 1;
        vlai_l1::require_can_operational("can-test", baseline, transient);
        transient.live_errors.rxerr = 0;
        transient.cumulative.arbitration_lost = 1;
        vlai_l1::require_can_operational("can-test", baseline, transient);
        for (const auto& fatal : {
                 std::function<void(vlai_l1::CanHealthSnapshot&)>(
                     [](auto& value) { value.state = CAN_STATE_ERROR_WARNING; }),
                 std::function<void(vlai_l1::CanHealthSnapshot&)>(
                     [](auto& value) { value.state = CAN_STATE_ERROR_PASSIVE; }),
                 std::function<void(vlai_l1::CanHealthSnapshot&)>(
                     [](auto& value) { value.cumulative.error_warning = 1; }),
                 std::function<void(vlai_l1::CanHealthSnapshot&)>(
                     [](auto& value) { value.cumulative.error_passive = 1; }),
                 std::function<void(vlai_l1::CanHealthSnapshot&)>(
                     [](auto& value) { value.cumulative.bus_off = 1; }),
                 std::function<void(vlai_l1::CanHealthSnapshot&)>(
                     [](auto& value) { value.cumulative.restarts = 1; }),
             }) {
            auto current = baseline;
            fatal(current);
            try {
                vlai_l1::require_can_operational("can-test", baseline, current);
                throw std::runtime_error("degraded CAN state was accepted");
            } catch (const std::runtime_error& error) {
                require(std::string(error.what()).find("CAN live health failed") !=
                            std::string::npos,
                        "degraded CAN state must fail with health detail");
            }
        }

        auto unhealthy_baseline = baseline;
        unhealthy_baseline.live_errors.txerr = 1;
        expect_can_failure(unhealthy_baseline, [](auto&) {});

        std::array<double, vlai_l1::kArmJointCount> leader{};
        std::array<double, vlai_l1::kArmJointCount> follower{};
        vlai_l1::JointSafetyMonitor normal("right", joint_limits());
        require(!normal.observe(1, leader, follower).has_value(),
                "in-range matching joints must pass");

        auto limits = joint_limits();
        limits.min_deg[3] = 0.0;
        limits.max_deg[3] = 140.0;
        for (const char* side : {"left", "right"}) {
            vlai_l1::JointSafetyMonitor leader_monitor(side, limits);
            auto outside = leader;
            outside.fill(radians(-100.0));
            outside[3] = radians(-0.273);
            require(!leader_monitor.observe(1, outside, follower).has_value(),
                    "Leader readings below nominal bounds must pass on every joint");
            outside.fill(radians(150.0));
            require(!leader_monitor.observe(2, outside, follower).has_value(),
                    "Leader readings above nominal bounds must pass on every joint");

            vlai_l1::JointSafetyMonitor follower_monitor(side, limits);
            auto measured = follower;
            measured[3] = radians(-4.999);
            require(!follower_monitor.observe(1, leader, measured).has_value(),
                    "Follower position within five degrees of the lower bound must pass");
            measured[3] = radians(144.999);
            require(!follower_monitor.observe(2, leader, measured).has_value(),
                    "Follower position within five degrees of the upper bound must pass");

            for (const double degrees : {-5.001, 145.001}) {
                follower_monitor.reset();
                measured[3] = radians(degrees);
                const auto fault = follower_monitor.observe(1, leader, measured);
                require(fault.has_value() && fault->fatal &&
                            fault->detail.find(std::string(side) + " joint_4 follower position") !=
                                std::string::npos,
                        "Follower position outside the tolerance must identify the failed joint");
            }
        }

        leader[2] = radians(20.0);
        vlai_l1::JointSafetyMonitor following_monitor("right", joint_limits());
        require(!following_monitor.observe(1, leader, follower).has_value(),
                "a new following error must start its bounded grace period");
        require(!following_monitor.observe(99'000'001, leader, follower).has_value(),
                "a following error shorter than the timeout must not fail");
        const auto following_fault =
            following_monitor.observe(100'000'001, leader, follower);
        require(following_fault.has_value() && following_fault->fatal &&
                    following_fault->detail.find("right joint_3 following error") !=
                        std::string::npos,
                "a sustained following error must identify the affected joint");

        auto warning_limits = joint_limits();
        warning_limits.stop_on_following_error = false;
        vlai_l1::JointSafetyMonitor warning_monitor("right", warning_limits);
        require(!warning_monitor.observe(1, leader, follower).has_value(),
                "warning-only following error must retain its grace period");
        const auto warning = warning_monitor.observe(100'000'001, leader, follower);
        require(warning.has_value() && !warning->fatal &&
                    warning->detail.find("right joint_3 following error") !=
                        std::string::npos,
                "warning-only following error must emit one nonfatal event");
        require(!warning_monitor.observe(120'000'001, leader, follower).has_value(),
                "warning-only following error must not flood repeated events");

        vlai_l1::JointSafetyMonitor cleared_monitor("left", joint_limits());
        require(!cleared_monitor.observe(1, leader, follower).has_value(),
                "a following-error timer must start");
        leader[2] = radians(5.0);
        require(!cleared_monitor.observe(50'000'001, leader, follower).has_value(),
                "a recovered joint must clear its following-error timer");
        leader[2] = radians(20.0);
        require(!cleared_monitor.observe(150'000'001, leader, follower).has_value(),
                "a later following error must receive a fresh grace period");
        require(!cleared_monitor.observe(249'000'001, leader, follower).has_value(),
                "a fresh following error must use its own start time");

        const auto timestamp_fault =
            cleared_monitor.observe(249'000'001, leader, follower);
        require(timestamp_fault.has_value() && timestamp_fault->fatal &&
                    timestamp_fault->detail.find("timestamp did not increase") !=
                        std::string::npos,
                "non-increasing joint safety timestamps must fail closed");
        cleared_monitor.reset();
        require(!cleared_monitor.observe(1, follower, follower).has_value(),
                "reset must clear safety timing state after AdjustPosition");
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS runtime safety contracts\n";
    return 0;
}
