#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "go2_control/tracking_controller.hpp"

namespace go2_control {

struct AxisConfig {
  double max_accel{0.0};
  double max_decel{0.0};
  double max_jerk{0.0};
};

struct VelocitySmootherConfig {
  double deadband_eps{0.005};
  double vx_min{-0.25};
  double vx_max{0.42};
  double vy_max{0.20};
  double wz_max{0.75};
  double rot_coupling_weight{0.35};

  double turn_arc_min_linear_ratio{0.35};
  double turn_arc_gain{1.2};
  double turn_arc_floor_vx{0.05};

  AxisConfig vx_axis{1.10, 1.60, 6.00};
  AxisConfig vy_axis{0.80, 1.20, 4.50};
  AxisConfig wz_axis{1.80, 2.40, 10.00};

  double accel_gain{9.0};
  double feedforward_gain{0.75};
  double velocity_snap_eps{0.003};
  double accel_snap_eps{0.05};
};

struct AxisState {
  double v{0.0};
  double a{0.0};
  double prev_ref{0.0};
  bool has_prev_ref{false};
};

struct SmootherStepResult {
  Twist2D clamped_target;
  Twist2D output_cmd;
  Twist2D output_accel;
  Twist2D output_jerk;
  double envelope_scale{1.0};
};

/**
 * @brief Continuous 50Hz S-curve jerk-limited velocity smoother & elliptic arbiter.
 */
class VelocitySmoother {
 public:
  explicit VelocitySmoother(const VelocitySmootherConfig& cfg) : cfg_(cfg) {}

  void setConfig(const VelocitySmootherConfig& cfg) { cfg_ = cfg; }
  const VelocitySmootherConfig& config() const { return cfg_; }

  void reset() {
    state_x_ = AxisState{};
    state_y_ = AxisState{};
    state_z_ = AxisState{};
  }

  static double sanitize(double val) {
    return std::isfinite(val) ? val : 0.0;
  }

  static bool isFiniteTwist(double vx, double vy, double wz) {
    return std::isfinite(vx) && std::isfinite(vy) && std::isfinite(wz);
  }

  Twist2D clampElliptic(const Twist2D& raw, double* out_scale = nullptr) const {
    double vx = std::clamp(sanitize(raw.vx), cfg_.vx_min, cfg_.vx_max);
    double vy = std::clamp(sanitize(raw.vy), -cfg_.vy_max, cfg_.vy_max);
    double wz = std::clamp(sanitize(raw.wz), -cfg_.wz_max, cfg_.wz_max);

    if (std::abs(vx) < cfg_.deadband_eps) vx = 0.0;
    if (std::abs(vy) < cfg_.deadband_eps) vy = 0.0;
    if (std::abs(wz) < cfg_.deadband_eps) wz = 0.0;

    const double vx_denom = (vx >= 0.0) ? std::max(1e-6, cfg_.vx_max)
                                        : std::max(1e-6, std::abs(cfg_.vx_min));
    const double vy_denom = std::max(1e-6, cfg_.vy_max);
    const double wz_denom = std::max(1e-6, cfg_.wz_max);

    const double nx = vx / vx_denom;
    const double ny = vy / vy_denom;
    const double nz = wz / wz_denom;

    const double r2 = nx * nx + ny * ny + cfg_.rot_coupling_weight * nz * nz;
    double scale = 1.0;
    if (r2 > 1.0) {
      scale = 1.0 / std::sqrt(r2);
      vx *= scale;
      vy *= scale;
      wz *= scale;
    }
    if (out_scale) {
      *out_scale = scale;
    }
    return Twist2D{vx, vy, wz};
  }

  Twist2D applyTurnArcBlending(const Twist2D& cmd) const {
    Twist2D out = cmd;
    if (std::abs(cmd.vx) > cfg_.deadband_eps &&
        std::abs(cmd.wz) > cfg_.deadband_eps &&
        cfg_.wz_max > 1e-6) {
      const double wz_norm = std::min(1.0, std::abs(cmd.wz) / cfg_.wz_max);
      const double ratio =
          cfg_.turn_arc_min_linear_ratio +
          (1.0 - cfg_.turn_arc_min_linear_ratio) *
              std::exp(-cfg_.turn_arc_gain * wz_norm * wz_norm);
      double blended_vx = cmd.vx * ratio;
      const double min_floor =
          std::min(std::abs(cmd.vx), cfg_.turn_arc_floor_vx);
      if (std::abs(blended_vx) < min_floor) {
        blended_vx = std::copysign(min_floor, cmd.vx);
      }
      out.vx = blended_vx;
    }
    return out;
  }

  SmootherStepResult step(const Twist2D& raw_target, double dt, bool force_zero_target) {
    SmootherStepResult result;
    const Twist2D effective_raw = force_zero_target ? Twist2D{0.0, 0.0, 0.0} : raw_target;

    double env_scale = 1.0;
    const Twist2D clamped = clampElliptic(effective_raw, &env_scale);
    const Twist2D blended = applyTurnArcBlending(clamped);

    result.clamped_target = blended;
    result.envelope_scale = env_scale;

    if (dt <= 0.0 || !std::isfinite(dt)) {
      result.output_cmd = Twist2D{state_x_.v, state_y_.v, state_z_.v};
      result.output_accel = Twist2D{state_x_.a, state_y_.a, state_z_.a};
      return result;
    }

    const double prev_ax = state_x_.a;
    const double prev_ay = state_y_.a;
    const double prev_az = state_z_.a;

    stepAxis(blended.vx, dt, cfg_.vx_axis, state_x_);
    stepAxis(blended.vy, dt, cfg_.vy_axis, state_y_);
    stepAxis(blended.wz, dt, cfg_.wz_axis, state_z_);

    Twist2D out_cmd{state_x_.v, state_y_.v, state_z_.v};
    out_cmd = clampElliptic(out_cmd, nullptr);
    state_x_.v = out_cmd.vx;
    state_y_.v = out_cmd.vy;
    state_z_.v = out_cmd.wz;

    result.output_cmd = out_cmd;
    result.output_accel = Twist2D{state_x_.a, state_y_.a, state_z_.a};
    result.output_jerk = Twist2D{
        (state_x_.a - prev_ax) / dt,
        (state_y_.a - prev_ay) / dt,
        (state_z_.a - prev_az) / dt};
    return result;
  }

  Twist2D currentVelocity() const {
    return Twist2D{state_x_.v, state_y_.v, state_z_.v};
  }

  Twist2D currentAccel() const {
    return Twist2D{state_x_.a, state_y_.a, state_z_.a};
  }

 private:
  void stepAxis(double target_v, double dt, const AxisConfig& ax, AxisState& st) const {
    const double v_err = target_v - st.v;
    const bool decelerating =
        (st.v * v_err < 0.0) ||
        (std::abs(target_v) < std::abs(st.v) && st.v * target_v >= 0.0);
    const double a_lim = decelerating ? ax.max_decel : ax.max_accel;

    if (std::abs(v_err) <= cfg_.velocity_snap_eps &&
        std::abs(st.a) <= cfg_.accel_snap_eps) {
      st.v = target_v;
      st.a = 0.0;
      st.prev_ref = target_v;
      st.has_prev_ref = true;
      return;
    }

    double a_ff = 0.0;
    if (st.has_prev_ref && dt > 1e-6) {
      a_ff = cfg_.feedforward_gain * (target_v - st.prev_ref) / dt;
    }
    st.prev_ref = target_v;
    st.has_prev_ref = true;

    const double a_brake_bound =
        (ax.max_jerk > 0.0) ? std::sqrt(2.0 * ax.max_jerk * std::abs(v_err)) : a_lim;
    const double a_bound = std::min(a_lim, a_brake_bound);
    const double a_des =
        std::clamp(cfg_.accel_gain * v_err + a_ff, -a_bound, a_bound);

    const double max_da = ax.max_jerk * dt;
    const double da = std::clamp(a_des - st.a, -max_da, max_da);
    double a_next = std::clamp(st.a + da, -a_lim, a_lim);
    double v_next = st.v + 0.5 * (st.a + a_next) * dt;

    if (target_v == 0.0 && st.v * v_next <= 0.0) {
      // Hold zero while the remaining braking acceleration ramps down.
      v_next = 0.0;
    } else if ((v_err > 0.0 && v_next > target_v) || (v_err < 0.0 && v_next < target_v)) {
      if (std::abs(a_next) <= max_da * 2.0 + cfg_.accel_snap_eps) {
        v_next = target_v;
        a_next = 0.0;
      }
    }

    st.v = v_next;
    st.a = a_next;
  }

  VelocitySmootherConfig cfg_;
  AxisState state_x_;
  AxisState state_y_;
  AxisState state_z_;
};

struct SmootherSourceInput {
  bool has_planning{false};
  double planning_age_sec{999.0};
  Twist2D planning_cmd;

  bool has_tracking{false};
  double tracking_age_sec{999.0};
  Twist2D tracking_cmd;

  bool allow_direct_tracking_bypass{false};
  double cmd_timeout_sec{0.20};

  bool has_behavior{false};
  double behavior_age_sec{999.0};
  uint8_t behavior_state{behavior_state::STATE_IDLE};
  bool require_behavior_state{true};
  double behavior_timeout_sec{0.60};
  double parked_elapsed_sec{0.0};
};

struct ArbiterDecision {
  Twist2D raw_target;
  bool force_zero_target{true};
  bool hard_zero_immediate{false};
  bool timed_out{true};
  std::string active_source{"NONE"};
  std::string reason{"INIT"};
};

inline ArbiterDecision arbitrateSmootherInput(const SmootherSourceInput& in) {
  ArbiterDecision out;

  const bool behavior_fresh = in.has_behavior && in.behavior_age_sec <= in.behavior_timeout_sec;
  const bool parked = in.has_behavior && in.behavior_state == behavior_state::STATE_PARKED;
  if ((in.require_behavior_state || parked) && !behavior_fresh) {
    out.reason = in.has_behavior ? "BEHAVIOR_TIMEOUT" : "NO_BEHAVIOR_STATE";
    return out;
  }

  if (behavior_fresh) {
    if (in.behavior_state == behavior_state::STATE_ESTOP ||
        in.behavior_state == behavior_state::STATE_FAULT) {
      out.force_zero_target = true;
      out.hard_zero_immediate = true;
      out.timed_out = false;
      out.reason = (in.behavior_state == behavior_state::STATE_ESTOP)
                       ? "BEHAVIOR_ESTOP"
                       : "BEHAVIOR_FAULT";
      return out;
    }
    if (in.behavior_state == behavior_state::STATE_IDLE ||
        in.behavior_state == behavior_state::STATE_PAUSED) {
      out.force_zero_target = true;
      out.hard_zero_immediate = false;
      out.timed_out = false;
      out.reason = (in.behavior_state == behavior_state::STATE_IDLE)
                       ? "BEHAVIOR_IDLE"
                       : "BEHAVIOR_PAUSED";
      return out;
    }
  }

  const bool planning_fresh =
      in.has_planning && (in.planning_age_sec <= in.cmd_timeout_sec) &&
      (!parked || in.planning_age_sec < in.parked_elapsed_sec);
  const bool tracking_fresh =
      !parked && in.allow_direct_tracking_bypass &&
      in.has_tracking && (in.tracking_age_sec <= in.cmd_timeout_sec);

  if (planning_fresh) {
    out.raw_target = in.planning_cmd;
    out.force_zero_target = false;
    out.timed_out = false;
    out.active_source = "PLANNING";
    out.reason = "OK";
    return out;
  }

  if (tracking_fresh) {
    out.raw_target = in.tracking_cmd;
    out.force_zero_target = false;
    out.timed_out = false;
    out.active_source = "DIRECT_TRACKING_BYPASS";
    out.reason = "DIRECT_TRACKING_FALLBACK";
    return out;
  }

  out.force_zero_target = true;
  out.timed_out = true;
  out.active_source = "NONE";
  out.reason = "CMD_WATCHDOG_TIMEOUT";
  return out;
}

}  // namespace go2_control
