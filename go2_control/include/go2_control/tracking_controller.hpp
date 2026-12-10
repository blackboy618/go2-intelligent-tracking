#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace go2_control {

// Mirror go2_interfaces/msg/BehaviorState constants so pure math header stays ROS-free.
namespace behavior_state {
inline constexpr uint8_t STATE_IDLE = 0;
inline constexpr uint8_t STATE_TRACKING = 1;
inline constexpr uint8_t STATE_OCCLUDED_PREDICT = 2;
inline constexpr uint8_t STATE_SEARCHING = 3;
inline constexpr uint8_t STATE_PAUSED = 4;
inline constexpr uint8_t STATE_ESTOP = 5;
inline constexpr uint8_t STATE_FAULT = 6;
inline constexpr uint8_t STATE_PARKED = 7;
}  // namespace behavior_state

// Mirror go2_interfaces/msg/TargetState tracking_status constants.
namespace target_status {
inline constexpr uint8_t STATUS_NONE = 0;
inline constexpr uint8_t STATUS_TRACKING = 1;
inline constexpr uint8_t STATUS_OCCLUDED = 2;
inline constexpr uint8_t STATUS_LOST = 3;
}  // namespace target_status

struct Twist2D {
  double vx{0.0};
  double vy{0.0};
  double wz{0.0};
};

struct TargetInput {
  bool valid{false};
  int32_t target_id{0};
  double distance{0.0};
  double bearing{0.0};  // rad, +left/CCW in base_footprint
  double vel_x{0.0};    // m/s in base_footprint
  double vel_y{0.0};    // m/s in base_footprint
  bool distance_valid{false};
  uint8_t tracking_status{target_status::STATUS_NONE};
  double age_sec{999.0};
};

struct BehaviorInput {
  bool valid{false};
  uint8_t state{behavior_state::STATE_IDLE};
  int32_t locked_target_id{0};
  double target_distance{0.0};
  double target_bearing{0.0};
  double state_elapsed_sec{0.0};
  double age_sec{999.0};
};

struct OdomInput {
  bool valid{false};
  double vx{0.0};
  double vy{0.0};
  double wz{0.0};
};

struct TrackingControllerConfig {
  // Distance PID + feedforward
  double d_ref{1.20};
  double distance_deadzone_m{0.12};
  double kp_dist{0.85};
  double ki_dist{0.12};
  double kd_dist{0.18};
  double integral_max_dist{0.25};
  double deriv_tau_dist{0.10};
  double kff_vx{0.70};
  double max_ff_vx{0.35};
  double ff_deadband_mps{0.03};
  double min_distance_m{0.20};
  double max_distance_m{25.0};

  // Bearing PD + lateral strafe coupling + yaw feedforward
  double bearing_deadzone_rad{0.03};
  double kp_yaw{1.35};
  double kd_yaw{0.12};
  double deriv_tau_yaw{0.08};
  double kff_yaw{0.50};
  double max_ff_yaw{0.40};
  double min_ff_distance_m{0.45};

  bool enable_strafe_coupling{true};
  double k_strafe_bearing{0.18};
  double k_strafe_vel{0.30};
  double strafe_min_bearing_rad{0.15};

  // Adaptive linear scaling for large bearing misalignment or uncertain distance
  double bearing_slow_start_rad{0.25};
  double bearing_stop_linear_rad{0.95};
  double bearing_min_linear_scale{0.15};
  bool uncertain_distance_stop_linear{true};
  double uncertain_distance_max_vx{0.0};
  double uncertain_distance_yaw_scale{0.80};

  // Occlusion prediction & search behavior
  double occlusion_decay_rate{0.50};
  double occlusion_min_scale{0.0};
  double max_occlusion_predict_sec{1.50};
  double occlusion_max_vx{0.25};
  double search_angular_vel{0.45};

  // Freshness & output bounds
  double target_timeout_sec{0.50};
  double behavior_timeout_sec{0.60};
  bool require_behavior_state{true};
  double vx_min{-0.25};
  double vx_max{0.42};
  double vy_max{0.20};
  double wz_max{0.75};
};

struct TrackingStepResult {
  Twist2D cmd;
  double distance_error_m{0.0};
  double bearing_error_rad{0.0};
  double bearing_scale{1.0};
  double occlusion_scale{1.0};
  bool active{false};
  std::string mode_label{"IDLE"};
};

class TrackingController {
 public:
  explicit TrackingController(const TrackingControllerConfig& cfg) : cfg_(cfg) {}

  void setConfig(const TrackingControllerConfig& cfg) { cfg_ = cfg; }
  const TrackingControllerConfig& config() const { return cfg_; }

  void reset() {
    integral_dist_ = 0.0;
    prev_e_d_ = 0.0;
    d_filt_dist_ = 0.0;
    has_prev_dist_ = false;
    prev_e_theta_ = 0.0;
    d_filt_theta_ = 0.0;
    has_prev_theta_ = false;
  }

  static double sanitize(double v) {
    return std::isfinite(v) ? v : 0.0;
  }

  static double normalizeAngle(double a) {
    if (!std::isfinite(a)) {
      return 0.0;
    }
    return std::atan2(std::sin(a), std::cos(a));
  }

  static double applySoftDeadzone(double error, double deadzone) {
    const double dz = std::max(0.0, deadzone);
    const double mag = std::abs(error);
    if (mag <= dz) {
      return 0.0;
    }
    return std::copysign(mag - dz, error);
  }

  double computeBearingLinearScale(double abs_bearing_rad) const {
    const double slow_start = std::max(0.0, cfg_.bearing_slow_start_rad);
    const double stop_rad = std::max(slow_start + 1e-4, cfg_.bearing_stop_linear_rad);
    if (abs_bearing_rad >= stop_rad) {
      return 0.0;
    }
    if (abs_bearing_rad <= slow_start) {
      return 1.0;
    }
    const double frac = (abs_bearing_rad - slow_start) / (stop_rad - slow_start);
    const double min_scale = std::clamp(cfg_.bearing_min_linear_scale, 0.0, 1.0);
    return min_scale + (1.0 - min_scale) * (1.0 - frac);
  }

  TrackingStepResult step(
      const TargetInput& target,
      const BehaviorInput& behavior,
      const OdomInput& odom,
      double dt) {
    (void)odom;
    TrackingStepResult res;

    if (dt <= 0.0 || !std::isfinite(dt)) {
      return res;
    }

    // Track last non-trivial bearing sign to guide yaw search direction.
    if (target.valid && std::isfinite(target.bearing) &&
        target.age_sec <= cfg_.target_timeout_sec &&
        target.tracking_status != target_status::STATUS_LOST &&
        target.tracking_status != target_status::STATUS_NONE) {
      last_known_bearing_ = normalizeAngle(target.bearing);
    } else if (behavior.valid && std::isfinite(behavior.target_bearing) &&
               std::abs(behavior.target_bearing) > 0.02) {
      last_known_bearing_ = normalizeAngle(behavior.target_bearing);
    }

    const bool behavior_fresh =
        behavior.valid && (behavior.age_sec <= cfg_.behavior_timeout_sec);
    uint8_t active_state = behavior_state::STATE_TRACKING;
    if (cfg_.require_behavior_state) {
      if (!behavior_fresh) {
        reset();
        res.mode_label = "BEHAVIOR_TIMEOUT";
        return res;
      }
      active_state = behavior.state;
    } else if (behavior_fresh || (behavior.valid && behavior.state == behavior_state::STATE_PARKED)) {
      active_state = behavior.state;
    }

    if (active_state == behavior_state::STATE_IDLE ||
        active_state == behavior_state::STATE_PAUSED ||
        active_state == behavior_state::STATE_ESTOP ||
        active_state == behavior_state::STATE_FAULT ||
        active_state == behavior_state::STATE_PARKED) {
      reset();
      res.mode_label = stateLabel(active_state);
      return res;
    }

    if (active_state == behavior_state::STATE_SEARCHING) {
      reset();
      const double ref_b =
          (behavior_fresh && std::isfinite(behavior.target_bearing) &&
           std::abs(behavior.target_bearing) > 0.02)
              ? normalizeAngle(behavior.target_bearing)
              : last_known_bearing_;
      const double dir = (ref_b < 0.0) ? -1.0 : 1.0;
      const double search_wz =
          std::clamp(dir * std::abs(cfg_.search_angular_vel), -cfg_.wz_max, cfg_.wz_max);
      res.cmd = Twist2D{0.0, 0.0, search_wz};
      res.active = true;
      res.mode_label = "SEARCHING";
      return res;
    }

    const bool occluded_mode =
        (active_state == behavior_state::STATE_OCCLUDED_PREDICT);

    // Resolve target estimate from /perception/target (or BehaviorState fallback in occlusion).
    bool target_usable =
        target.valid &&
        (target.age_sec <= cfg_.target_timeout_sec) &&
        (target.tracking_status == target_status::STATUS_TRACKING ||
         target.tracking_status == target_status::STATUS_OCCLUDED);

    if (target_usable && behavior_fresh && behavior.locked_target_id > 0 &&
        target.target_id > 0 && target.target_id != behavior.locked_target_id) {
      target_usable = false;
    }

    double tgt_distance = 0.0;
    double tgt_bearing = 0.0;
    double tgt_vx = 0.0;
    double tgt_vy = 0.0;
    bool dist_valid = false;

    if (target_usable) {
      tgt_distance = sanitize(target.distance);
      tgt_bearing = normalizeAngle(target.bearing);
      tgt_vx = sanitize(target.vel_x);
      tgt_vy = sanitize(target.vel_y);
      dist_valid =
          target.distance_valid &&
          std::isfinite(target.distance) &&
          (tgt_distance >= cfg_.min_distance_m) &&
          (tgt_distance <= cfg_.max_distance_m);
    } else if (occluded_mode && behavior_fresh &&
               std::isfinite(behavior.target_bearing)) {
      tgt_bearing = normalizeAngle(behavior.target_bearing);
      if (std::isfinite(behavior.target_distance) &&
          behavior.target_distance >= cfg_.min_distance_m &&
          behavior.target_distance <= cfg_.max_distance_m) {
        tgt_distance = behavior.target_distance;
        dist_valid = true;
      }
      target_usable = true;
    }

    if (!target_usable) {
      reset();
      res.mode_label = occluded_mode ? "OCCLUDED_NO_TARGET" : "NO_TARGET";
      return res;
    }

    // Occlusion velocity decay
    double occ_scale = 1.0;
    if (occluded_mode ||
        (target.valid && target.tracking_status == target_status::STATUS_OCCLUDED)) {
      const double elapsed =
          (occluded_mode && behavior_fresh) ? std::max(0.0, behavior.state_elapsed_sec) : 0.0;
      if (occluded_mode && elapsed > cfg_.max_occlusion_predict_sec) {
        occ_scale = 0.0;
      } else {
        occ_scale = std::clamp(
            std::exp(-std::max(0.0, cfg_.occlusion_decay_rate) * elapsed),
            cfg_.occlusion_min_scale, 1.0);
      }
    }
    res.occlusion_scale = occ_scale;

    if (occ_scale <= 1e-6) {
      reset();
      res.mode_label = "OCCLUDED_EXPIRED";
      return res;
    }

    // 1. Bearing loop (PD + yaw feedforward)
    const double e_theta_raw = tgt_bearing;
    const double e_theta = applySoftDeadzone(e_theta_raw, cfg_.bearing_deadzone_rad);
    res.bearing_error_rad = e_theta_raw;

    if (has_prev_theta_) {
      const double raw_d_theta = (e_theta - prev_e_theta_) / dt;
      const double alpha_theta = dt / (std::max(1e-4, cfg_.deriv_tau_yaw) + dt);
      d_filt_theta_ = alpha_theta * raw_d_theta + (1.0 - alpha_theta) * d_filt_theta_;
    } else {
      d_filt_theta_ = 0.0;
      has_prev_theta_ = true;
    }
    prev_e_theta_ = e_theta;

    double wz_ff = 0.0;
    const double v_perp =
        -tgt_vx * std::sin(tgt_bearing) + tgt_vy * std::cos(tgt_bearing);
    if (!occluded_mode && dist_valid && tgt_distance >= cfg_.min_ff_distance_m) {
      if (std::abs(v_perp) > cfg_.ff_deadband_mps) {
        wz_ff = std::clamp(
            cfg_.kff_yaw * (v_perp / std::max(cfg_.min_ff_distance_m, tgt_distance)),
            -cfg_.max_ff_yaw, cfg_.max_ff_yaw);
      }
    }

    double wz_cmd = cfg_.kp_yaw * e_theta + cfg_.kd_yaw * d_filt_theta_ + wz_ff;
    if (!dist_valid) {
      wz_cmd *= std::clamp(cfg_.uncertain_distance_yaw_scale, 0.0, 1.0);
    }
    wz_cmd = std::clamp(wz_cmd, -cfg_.wz_max, cfg_.wz_max) * occ_scale;

    // 2. Adaptive linear scaling for bearing misalignment
    const double bearing_scale = computeBearingLinearScale(std::abs(e_theta_raw));
    res.bearing_scale = bearing_scale;

    // 3. Distance loop (PID + radial velocity feedforward)
    double vx_cmd = 0.0;
    double vy_cmd = 0.0;

    if (!dist_valid) {
      // Target distance uncertain: clear integrator and stop/cap linear motion safely.
      integral_dist_ = 0.0;
      has_prev_dist_ = false;
      d_filt_dist_ = 0.0;
      prev_e_d_ = 0.0;
      res.distance_error_m = 0.0;
      vx_cmd = cfg_.uncertain_distance_stop_linear
                   ? 0.0
                   : std::clamp(cfg_.uncertain_distance_max_vx, 0.0, cfg_.vx_max);
      vy_cmd = 0.0;
      res.mode_label = occluded_mode ? "OCCLUDED_NO_DIST" : "UNCERTAIN_DIST";
    } else {
      const double e_d_raw = tgt_distance - cfg_.d_ref;
      const double e_d = applySoftDeadzone(e_d_raw, cfg_.distance_deadzone_m);
      res.distance_error_m = e_d_raw;

      if (has_prev_dist_) {
        const double raw_d_dist = (e_d - prev_e_d_) / dt;
        const double alpha_dist = dt / (std::max(1e-4, cfg_.deriv_tau_dist) + dt);
        d_filt_dist_ = alpha_dist * raw_d_dist + (1.0 - alpha_dist) * d_filt_dist_;
      } else {
        d_filt_dist_ = 0.0;
        has_prev_dist_ = true;
      }
      prev_e_d_ = e_d;

      // Radial velocity in base_footprint along line-of-sight to target
      // (equals target.velocity.x when bearing == 0).
      const double v_radial =
          tgt_vx * std::cos(tgt_bearing) + tgt_vy * std::sin(tgt_bearing);
      double vx_ff = 0.0;
      if (!occluded_mode && std::abs(v_radial) > cfg_.ff_deadband_mps) {
        vx_ff = std::clamp(cfg_.kff_vx * v_radial, -cfg_.max_ff_vx, cfg_.max_ff_vx);
      }

      if (e_d == 0.0) {
        // Inside deadzone at d_ref: decay integrator smoothly so robot settles to exact stop.
        integral_dist_ *= std::max(0.0, 1.0 - 10.0 * dt);
        if (std::abs(integral_dist_) < 1e-4) {
          integral_dist_ = 0.0;
        }
      }

      const double p_term = cfg_.kp_dist * e_d;
      const double d_term = cfg_.kd_dist * d_filt_dist_;

      double candidate_int = integral_dist_;
      if (!occluded_mode && e_d != 0.0 && bearing_scale > 0.5 && cfg_.ki_dist > 0.0) {
        candidate_int = std::clamp(
            integral_dist_ + e_d * dt,
            -cfg_.integral_max_dist,
            cfg_.integral_max_dist);
      } else if (occluded_mode) {
        candidate_int = 0.0;
        integral_dist_ = 0.0;
      }

      const double u_unsat = p_term + cfg_.ki_dist * candidate_int + d_term + vx_ff;
      const bool sat_pos = (u_unsat > cfg_.vx_max) && (e_d > 0.0);
      const bool sat_neg = (u_unsat < cfg_.vx_min) && (e_d < 0.0);
      if (!occluded_mode && e_d != 0.0 && bearing_scale > 0.5 && !sat_pos && !sat_neg) {
        integral_dist_ = candidate_int;
      }

      double vx_raw = p_term + cfg_.ki_dist * integral_dist_ + d_term + vx_ff;
      vx_raw *= bearing_scale;
      vx_raw = std::clamp(vx_raw, cfg_.vx_min, cfg_.vx_max);
      if (occluded_mode) {
        vx_raw = std::clamp(vx_raw, cfg_.vx_min * 0.5, cfg_.occlusion_max_vx);
      }
      vx_cmd = std::clamp(vx_raw * occ_scale, cfg_.vx_min, cfg_.vx_max);

      // Lateral strafe coupling (optional) for sharp turns or lateral target motion
      if (cfg_.enable_strafe_coupling && bearing_scale > 0.0) {
        double vy_raw = 0.0;
        if (std::abs(e_theta_raw) >= cfg_.strafe_min_bearing_rad) {
          vy_raw += cfg_.k_strafe_bearing * e_theta;
        }
        if (!occluded_mode && std::abs(v_perp) > cfg_.ff_deadband_mps) {
          vy_raw += cfg_.k_strafe_vel * v_perp;
        }
        vy_raw = std::clamp(vy_raw, -cfg_.vy_max, cfg_.vy_max);
        vy_cmd = std::clamp(vy_raw * occ_scale, -cfg_.vy_max, cfg_.vy_max);
      }

      res.mode_label = occluded_mode ? "OCCLUDED_PREDICT" : "TRACKING";
    }

    res.cmd = Twist2D{sanitize(vx_cmd), sanitize(vy_cmd), sanitize(wz_cmd)};
    res.active = true;
    return res;
  }

  double integralDist() const { return integral_dist_; }

 private:
  static std::string stateLabel(uint8_t s) {
    switch (s) {
      case behavior_state::STATE_IDLE:
        return "IDLE";
      case behavior_state::STATE_PAUSED:
        return "PAUSED";
      case behavior_state::STATE_ESTOP:
        return "ESTOP";
      case behavior_state::STATE_FAULT:
        return "FAULT";
      case behavior_state::STATE_PARKED:
        return "PARKED";
      default:
        return "INACTIVE";
    }
  }

  TrackingControllerConfig cfg_;
  double integral_dist_{0.0};
  double prev_e_d_{0.0};
  double d_filt_dist_{0.0};
  bool has_prev_dist_{false};
  double prev_e_theta_{0.0};
  double d_filt_theta_{0.0};
  bool has_prev_theta_{false};
  double last_known_bearing_{0.0};
};

}  // namespace go2_control
