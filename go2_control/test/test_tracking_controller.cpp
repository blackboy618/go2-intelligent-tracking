#include <gtest/gtest.h>
#include <cmath>
#include <limits>

#include "go2_control/tracking_controller.hpp"

namespace bs = go2_control::behavior_state;
namespace ts = go2_control::target_status;

using go2_control::BehaviorInput;
using go2_control::OdomInput;
using go2_control::TargetInput;
using go2_control::TrackingController;
using go2_control::TrackingControllerConfig;

namespace {

TrackingControllerConfig makeConfig() {
  TrackingControllerConfig cfg;
  cfg.d_ref = 1.20;
  cfg.distance_deadzone_m = 0.12;
  cfg.kp_dist = 0.85;
  cfg.ki_dist = 0.12;
  cfg.kd_dist = 0.18;
  cfg.integral_max_dist = 0.25;
  cfg.deriv_tau_dist = 0.10;
  cfg.kff_vx = 0.70;
  cfg.bearing_deadzone_rad = 0.03;
  cfg.kp_yaw = 1.35;
  cfg.kd_yaw = 0.12;
  cfg.enable_strafe_coupling = true;
  cfg.uncertain_distance_stop_linear = true;
  cfg.search_angular_vel = 0.45;
  return cfg;
}

BehaviorInput activeBehavior(uint8_t state = bs::STATE_TRACKING, int32_t locked_id = 7) {
  BehaviorInput b;
  b.valid = true;
  b.state = state;
  b.locked_target_id = locked_id;
  b.age_sec = 0.02;
  return b;
}

TargetInput validTarget(double dist, double bearing, double vx = 0.0, double vy = 0.0, int32_t id = 7) {
  TargetInput t;
  t.valid = true;
  t.target_id = id;
  t.distance = dist;
  t.bearing = bearing;
  t.vel_x = vx;
  t.vel_y = vy;
  t.distance_valid = true;
  t.tracking_status = ts::STATUS_TRACKING;
  t.age_sec = 0.02;
  return t;
}

}  // namespace

TEST(TrackingControllerTest, DistanceDeadzoneAndZeroStopAtDRef) {
  TrackingController ctrl(makeConfig());
  const auto beh = activeBehavior();
  const OdomInput odom{true, 0.0, 0.0, 0.0};

  // Exact d_ref and aligned bearing -> zero output
  auto res = ctrl.step(validTarget(1.20, 0.0), beh, odom, 0.033);
  EXPECT_TRUE(res.active);
  EXPECT_DOUBLE_EQ(res.cmd.vx, 0.0);
  EXPECT_DOUBLE_EQ(res.cmd.vy, 0.0);
  EXPECT_DOUBLE_EQ(res.cmd.wz, 0.0);

  // Inside +/- 0.12 m deadzone -> zero linear vx
  for (double d : {1.09, 1.15, 1.25, 1.31}) {
    auto r = ctrl.step(validTarget(d, 0.01), beh, odom, 0.033);
    EXPECT_DOUBLE_EQ(r.cmd.vx, 0.0) << "Expected zero vx inside deadzone at d=" << d;
    EXPECT_DOUBLE_EQ(r.cmd.wz, 0.0);
  }

  // Outside deadzone: farther -> positive vx, closer -> negative vx
  auto far_res = ctrl.step(validTarget(1.50, 0.0), beh, odom, 0.033);
  EXPECT_GT(far_res.cmd.vx, 0.05);

  ctrl.reset();
  auto close_res = ctrl.step(validTarget(0.80, 0.0), beh, odom, 0.033);
  EXPECT_LT(close_res.cmd.vx, -0.05);
}

TEST(TrackingControllerTest, PidStepResponseConvergesWithoutOvershoot) {
  TrackingController ctrl(makeConfig());
  const auto beh = activeBehavior();
  const OdomInput odom{true, 0.0, 0.0, 0.0};

  double dist = 2.80;
  const double dt = 0.033;
  // Simulate 10 seconds of closed-loop distance convergence toward stationary target
  for (int i = 0; i < 300; ++i) {
    auto res = ctrl.step(validTarget(dist, 0.0), beh, odom, dt);
    EXPECT_LE(res.cmd.vx, 0.42 + 1e-6);
    EXPECT_GE(res.cmd.vx, -0.25 - 1e-6);
    dist -= res.cmd.vx * dt;
  }

  // Should settle cleanly inside deadzone around d_ref = 1.20 m with zero velocity
  EXPECT_NEAR(dist, 1.20, 0.13);
  auto settled = ctrl.step(validTarget(dist, 0.0), beh, odom, dt);
  EXPECT_NEAR(settled.cmd.vx, 0.0, 1e-3);
}

TEST(TrackingControllerTest, AntiWindupClampsIntegralDuringSaturation) {
  TrackingController ctrl(makeConfig());
  const auto beh = activeBehavior();
  const OdomInput odom{true, 0.0, 0.0, 0.0};

  for (int i = 0; i < 200; ++i) {
    auto res = ctrl.step(validTarget(6.0, 0.0), beh, odom, 0.05);
    EXPECT_DOUBLE_EQ(res.cmd.vx, 0.42);
  }
  EXPECT_LE(std::abs(ctrl.integralDist()), 0.25 + 1e-6);
}

TEST(TrackingControllerTest, FeedforwardAndUncertainDistanceFallback) {
  TrackingController ctrl(makeConfig());
  const auto beh = activeBehavior();
  const OdomInput odom{true, 0.0, 0.0, 0.0};

  // Target at d_ref moving away at 0.30 m/s with distance_valid=true -> feedforward kicks in
  auto ff_res = ctrl.step(validTarget(1.20, 0.0, 0.30, 0.0), beh, odom, 0.033);
  EXPECT_GT(ff_res.cmd.vx, 0.15);

  // When distance_valid=false -> linear vx/vy stop conservatively, yaw tracks bearing gently
  TargetInput uncert = validTarget(1.80, 0.35, 0.30, 0.0);
  uncert.distance_valid = false;
  auto safe_res = ctrl.step(uncert, beh, odom, 0.033);
  EXPECT_DOUBLE_EQ(safe_res.cmd.vx, 0.0);
  EXPECT_DOUBLE_EQ(safe_res.cmd.vy, 0.0);
  EXPECT_GT(safe_res.cmd.wz, 0.10);
}

TEST(TrackingControllerTest, AdaptiveBearingScalingAndStrafeCoupling) {
  TrackingController ctrl(makeConfig());
  const auto beh = activeBehavior();
  const OdomInput odom{true, 0.0, 0.0, 0.0};

  // Moderate bearing (0.50 rad) reduces vx and couples positive lateral strafe vy
  auto mod_res = ctrl.step(validTarget(2.0, 0.50), beh, odom, 0.033);
  auto aligned_res = ctrl.step(validTarget(2.0, 0.0), beh, odom, 0.033);
  EXPECT_GT(mod_res.cmd.vx, 0.0);
  EXPECT_LT(mod_res.cmd.vx, aligned_res.cmd.vx);
  EXPECT_GT(mod_res.cmd.vy, 0.01);
  EXPECT_GT(mod_res.cmd.wz, 0.20);

  // Large bearing (>= 0.95 rad) stops linear vx to spin toward target first
  auto large_res = ctrl.step(validTarget(2.0, 1.20), beh, odom, 0.033);
  EXPECT_DOUBLE_EQ(large_res.cmd.vx, 0.0);
  EXPECT_GT(large_res.cmd.wz, 0.40);
}

TEST(TrackingControllerTest, BehaviorStatesOcclusionDecayAndSearch) {
  TrackingController ctrl(makeConfig());
  const OdomInput odom{true, 0.0, 0.0, 0.0};

  // Inactive states must zero output
  for (uint8_t s : {bs::STATE_IDLE, bs::STATE_PAUSED, bs::STATE_ESTOP, bs::STATE_FAULT}) {
    auto res = ctrl.step(validTarget(2.5, 0.4), activeBehavior(s), odom, 0.033);
    EXPECT_DOUBLE_EQ(res.cmd.vx, 0.0);
    EXPECT_DOUBLE_EQ(res.cmd.vy, 0.0);
    EXPECT_DOUBLE_EQ(res.cmd.wz, 0.0);
    EXPECT_FALSE(res.active);
  }

  // Occluded predict decays command conservatively and stops past max_occlusion_predict_sec
  auto beh_occ0 = activeBehavior(bs::STATE_OCCLUDED_PREDICT);
  beh_occ0.state_elapsed_sec = 0.10;
  auto occ0 = ctrl.step(validTarget(2.4, 0.30, 0.30, 0.0), beh_occ0, odom, 0.033);

  auto beh_occ1 = activeBehavior(bs::STATE_OCCLUDED_PREDICT);
  beh_occ1.state_elapsed_sec = 1.00;
  auto occ1 = ctrl.step(validTarget(2.4, 0.30, 0.30, 0.0), beh_occ1, odom, 0.033);
  EXPECT_GT(occ0.cmd.vx, occ1.cmd.vx);
  EXPECT_GT(occ1.cmd.vx, 0.0);

  auto beh_exp = activeBehavior(bs::STATE_OCCLUDED_PREDICT);
  beh_exp.state_elapsed_sec = 2.00;
  auto occ_exp = ctrl.step(validTarget(2.4, 0.30), beh_exp, odom, 0.033);
  EXPECT_DOUBLE_EQ(occ_exp.cmd.vx, 0.0);
  EXPECT_DOUBLE_EQ(occ_exp.cmd.wz, 0.0);

  // Searching turns in-place toward last known bearing sign
  auto beh_search = activeBehavior(bs::STATE_SEARCHING);
  beh_search.target_bearing = -0.60;
  auto search_res = ctrl.step(TargetInput{}, beh_search, odom, 0.033);
  EXPECT_TRUE(search_res.active);
  EXPECT_DOUBLE_EQ(search_res.cmd.vx, 0.0);
  EXPECT_DOUBLE_EQ(search_res.cmd.vy, 0.0);
  EXPECT_NEAR(search_res.cmd.wz, -0.45, 1e-6);
}

TEST(TrackingControllerTest, ParkedProducesNoTrackingCommand) {
  TrackingController ctrl(makeConfig());
  const OdomInput odom{true, 0.0, 0.0, 0.0};
  const auto target = validTarget(2.5, 0.4);
  ASSERT_TRUE(ctrl.step(target, activeBehavior(), odom, 0.033).active);

  auto res = ctrl.step(target, activeBehavior(bs::STATE_PARKED), odom, 0.033);
  EXPECT_FALSE(res.active);
  EXPECT_EQ(res.mode_label, "PARKED");
  EXPECT_DOUBLE_EQ(res.cmd.vx, 0.0);
  EXPECT_DOUBLE_EQ(res.cmd.vy, 0.0);
  EXPECT_DOUBLE_EQ(res.cmd.wz, 0.0);
}

TEST(TrackingControllerTest, StaleParkedStateKeepsTrackingInactiveInOptionalBehaviorMode) {
  auto cfg = makeConfig();
  cfg.require_behavior_state = false;
  TrackingController ctrl(cfg);
  const OdomInput odom{true, 0.0, 0.0, 0.0};
  auto parked = activeBehavior(bs::STATE_PARKED);
  parked.age_sec = cfg.behavior_timeout_sec + 0.1;

  const auto res = ctrl.step(validTarget(2.5, 0.4), parked, odom, 0.033);
  EXPECT_FALSE(res.active);
  EXPECT_DOUBLE_EQ(res.cmd.vx, 0.0);
}

TEST(TrackingControllerTest, NonFiniteInputsSanitizedSafely) {
  TrackingController ctrl(makeConfig());
  const auto beh = activeBehavior();
  const OdomInput odom{true, 0.0, 0.0, 0.0};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  auto bad = validTarget(nan, inf, nan, -inf);
  auto res = ctrl.step(bad, beh, odom, 0.033);
  EXPECT_TRUE(std::isfinite(res.cmd.vx));
  EXPECT_TRUE(std::isfinite(res.cmd.vy));
  EXPECT_TRUE(std::isfinite(res.cmd.wz));
  EXPECT_DOUBLE_EQ(res.cmd.vx, 0.0);
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
