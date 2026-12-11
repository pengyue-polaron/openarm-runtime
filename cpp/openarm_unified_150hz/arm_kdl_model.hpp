#pragma once

#include "calibrated_config.hpp"

#include <kdl/chain.hpp>
#include <kdl/chaindynparam.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainidsolver_recursive_newton_euler.hpp>
#include <kdl/jntarray.hpp>
#include <kdl/tree.hpp>
#include <kdl_parser/kdl_parser.hpp>
#include <urdf_parser/urdf_parser.h>

#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace openarm_unified {

class ArmKdlModel {
public:
    ArmKdlModel() = default;

    void init(const std::string& urdf_path, const std::string& root_link, const std::string& side,
              const PayloadConfig& payload = PayloadConfig{}) {
        std::ifstream ifs(urdf_path);
        if (!ifs.is_open()) {
            throw std::runtime_error("Cannot open URDF: " + urdf_path);
        }
        std::stringstream buf;
        buf << ifs.rdbuf();
        auto model = urdf::parseURDF(buf.str());
        if (!model) {
            throw std::runtime_error("Failed to parse URDF: " + urdf_path);
        }
        KDL::Tree tree;
        if (!kdl_parser::treeFromUrdfModel(*model, tree)) {
            throw std::runtime_error("Failed to build KDL tree from URDF: " + urdf_path);
        }
        const std::string hand_link = "xarm_" + side + "_hand";
        if (!tree.getChain(root_link, hand_link, base_chain_)) {
            throw std::runtime_error("Failed to extract KDL chain " + root_link + " -> " + hand_link);
        }
        if (base_chain_.getNrOfJoints() != kArmDof) {
            throw std::runtime_error("Expected 7-DOF arm chain, got " +
                                     std::to_string(base_chain_.getNrOfJoints()));
        }

        // TCP chain for Cartesian following-error watchdog (catches wrist rotation at +80 mm TCP!).
        const std::string tcp_link = "xarm_" + side + "_hand_tcp";
        if (tree.getChain(root_link, tcp_link, tcp_chain_) && tcp_chain_.getNrOfJoints() == kArmDof) {
            has_urdf_tcp_ = true;
        } else {
            tcp_chain_ = base_chain_;
            has_urdf_tcp_ = false;
        }

        const KDL::Vector gravity_vec(0.0, 0.0, -9.81);
        grav_base_ = std::make_unique<KDL::ChainDynParam>(base_chain_, gravity_vec);
        rne_base_ = std::make_unique<KDL::ChainIdSolver_RNE>(base_chain_, gravity_vec);
        fk_hand_solver_ = std::make_unique<KDL::ChainFkSolverPos_recursive>(base_chain_);
        fk_tcp_solver_ = std::make_unique<KDL::ChainFkSolverPos_recursive>(tcp_chain_);
        fext_base_.assign(base_chain_.getNrOfSegments(), KDL::Wrench::Zero());

        has_payload_ = payload.enabled && payload.mass_kg > 1e-6;
        if (has_payload_) {
            payload_chain_ = base_chain_;
            const KDL::Vector com(payload.com_in_hand_m[0], payload.com_in_hand_m[1],
                                  payload.com_in_hand_m[2]);
            const KDL::RotationalInertia rot_i(payload.inertia_diag_kgm2[0],
                                               payload.inertia_diag_kgm2[1],
                                               payload.inertia_diag_kgm2[2]);
            const KDL::RigidBodyInertia rbi(payload.mass_kg, com, rot_i);
            payload_chain_.addSegment(
                KDL::Segment(payload.name, KDL::Joint(KDL::Joint::None), KDL::Frame::Identity(), rbi));
            grav_payload_ = std::make_unique<KDL::ChainDynParam>(payload_chain_, gravity_vec);
            rne_payload_ = std::make_unique<KDL::ChainIdSolver_RNE>(payload_chain_, gravity_vec);
            fext_payload_.assign(payload_chain_.getNrOfSegments(), KDL::Wrench::Zero());
        } else {
            grav_payload_.reset();
            rne_payload_.reset();
            fext_payload_.clear();
        }

        q_.resize(kArmDof);
        dq_.resize(kArmDof);
        ddq_.resize(kArmDof);
        g_bare_.resize(kArmDof);
        g_pay_.resize(kArmDof);
        tau_rne_.resize(kArmDof);
        initialized_ = true;
    }

    bool has_payload() const { return has_payload_; }
    bool has_urdf_tcp() const { return has_urdf_tcp_; }

    // Pre-allocated, zero heap allocations per tick.
    std::array<double, kArmDof> gravity(const std::array<double, kArmDof>& q_rad,
                                        const std::array<double, kArmDof>& scale) {
        if (!initialized_) throw std::runtime_error("ArmKdlModel not initialized");
        for (std::size_t i = 0; i < kArmDof; ++i) {
            if (!std::isfinite(q_rad[i])) throw std::runtime_error("Non-finite q in gravity()");
            q_(i) = q_rad[i];
        }
        if (grav_base_->JntToGravity(q_, g_bare_) < 0) {
            throw std::runtime_error("KDL JntToGravity(base) failed");
        }
        std::array<double, kArmDof> out{};
        if (has_payload_) {
            if (grav_payload_->JntToGravity(q_, g_pay_) < 0) {
                throw std::runtime_error("KDL JntToGravity(payload) failed");
            }
            for (std::size_t i = 0; i < kArmDof; ++i) {
                const double g_extra = g_pay_(i) - g_bare_(i);
                out[i] = g_bare_(i) * scale[i] + g_extra;
                if (!std::isfinite(out[i])) throw std::runtime_error("Non-finite gravity output");
            }
        } else {
            for (std::size_t i = 0; i < kArmDof; ++i) {
                out[i] = g_bare_(i) * scale[i];
                if (!std::isfinite(out[i])) throw std::runtime_error("Non-finite gravity output");
            }
        }
        return out;
    }

    // Pure inertial + Coriolis torque: M(q)*ddq + C(q,dq)*dq (gravity subtracted).
    std::array<double, kArmDof> rne_dynamic(const std::array<double, kArmDof>& q_rad,
                                            const std::array<double, kArmDof>& dq_rad,
                                            const std::array<double, kArmDof>& ddq_rad) {
        if (!initialized_) throw std::runtime_error("ArmKdlModel not initialized");
        for (std::size_t i = 0; i < kArmDof; ++i) {
            if (!std::isfinite(q_rad[i]) || !std::isfinite(dq_rad[i]) || !std::isfinite(ddq_rad[i])) {
                throw std::runtime_error("Non-finite state in rne_dynamic()");
            }
            q_(i) = q_rad[i];
            dq_(i) = dq_rad[i];
            ddq_(i) = ddq_rad[i];
        }
        std::array<double, kArmDof> out{};
        if (has_payload_) {
            if (grav_payload_->JntToGravity(q_, g_pay_) < 0 ||
                rne_payload_->CartToJnt(q_, dq_, ddq_, fext_payload_, tau_rne_) < 0) {
                throw std::runtime_error("KDL RNE(payload) failed");
            }
            for (std::size_t i = 0; i < kArmDof; ++i) {
                out[i] = tau_rne_(i) - g_pay_(i);
                if (!std::isfinite(out[i])) throw std::runtime_error("Non-finite RNE output");
            }
        } else {
            if (grav_base_->JntToGravity(q_, g_bare_) < 0 ||
                rne_base_->CartToJnt(q_, dq_, ddq_, fext_base_, tau_rne_) < 0) {
                throw std::runtime_error("KDL RNE(base) failed");
            }
            for (std::size_t i = 0; i < kArmDof; ++i) {
                out[i] = tau_rne_(i) - g_bare_(i);
                if (!std::isfinite(out[i])) throw std::runtime_error("Non-finite RNE output");
            }
        }
        return out;
    }

    // Hand origin FK (xarm_<side>_hand).
    std::array<double, 3> fk_pos(const std::array<double, kArmDof>& q_rad) {
        return eval_fk(*fk_hand_solver_, q_rad, false);
    }

    // Calibrated TCP FK (xarm_<side>_hand_tcp, +80 mm along hand Z).
    std::array<double, 3> fk_tcp_pos(const std::array<double, kArmDof>& q_rad) {
        return eval_fk(*fk_tcp_solver_, q_rad, !has_urdf_tcp_);
    }

private:
    std::array<double, 3> eval_fk(KDL::ChainFkSolverPos_recursive& solver,
                                  const std::array<double, kArmDof>& q_rad,
                                  bool apply_fallback_tcp_z) {
        if (!initialized_) throw std::runtime_error("ArmKdlModel not initialized");
        for (std::size_t i = 0; i < kArmDof; ++i) {
            if (!std::isfinite(q_rad[i])) throw std::runtime_error("Non-finite q in FK");
            q_(i) = q_rad[i];
        }
        KDL::Frame f;
        if (solver.JntToCart(q_, f) < 0) {
            throw std::runtime_error("KDL FK failed");
        }
        const KDL::Vector p = apply_fallback_tcp_z ? (f * KDL::Vector(0.0, 0.0, 0.08)) : f.p;
        if (!std::isfinite(p.x()) || !std::isfinite(p.y()) || !std::isfinite(p.z())) {
            throw std::runtime_error("Non-finite FK output");
        }
        return {p.x(), p.y(), p.z()};
    }

    bool initialized_ = false;
    bool has_payload_ = false;
    bool has_urdf_tcp_ = false;
    KDL::Chain base_chain_;
    KDL::Chain tcp_chain_;
    KDL::Chain payload_chain_;
    std::unique_ptr<KDL::ChainDynParam> grav_base_;
    std::unique_ptr<KDL::ChainDynParam> grav_payload_;
    std::unique_ptr<KDL::ChainIdSolver_RNE> rne_base_;
    std::unique_ptr<KDL::ChainIdSolver_RNE> rne_payload_;
    std::unique_ptr<KDL::ChainFkSolverPos_recursive> fk_hand_solver_;
    std::unique_ptr<KDL::ChainFkSolverPos_recursive> fk_tcp_solver_;
    std::vector<KDL::Wrench> fext_base_;
    std::vector<KDL::Wrench> fext_payload_;
    KDL::JntArray q_, dq_, ddq_, g_bare_, g_pay_, tau_rne_;
};

}  // namespace openarm_unified
