#include <gtest/gtest.h>
#include <cmath>
#include <limits>

#include "go2_control/velocity_smoother.hpp"

namespace bs = go2_control::behavior_state;

using go2_control::SmootherSourceInput;
using go2_control::SmootherStepResult;
using go2_control::Twist2D;
using go2_control::VelocitySmoother;
using go2_control::VelocitySmootherConfig;
using go2_control::arbitrateSmootherInput;

namespace {

VelocitySmootherConfig makeSmootherConfig() {
  VelocitySmootherConfig cfg;
  cfg.deadband_eps = 0.005;
  cfg.vx_min = -0.25;
  cfg.vx_max = 0.42;
  cfg.vy_max = 0.20;
  cfg.wz_max = 0.75;
  cfg.rot_coupling_weight = 0.35;
  cfg.turn_arc_min_linear_ratio = 0.35;
  cfg.turn_arc_gain = 1.2;
  cfg.turn_arc_floor_vx = 0.05;
  cfg.vx_axis = {1.10, 1.60, 6.00};
  cfg.vy_axis = {0.80, 1.20, 4.50};
  cfg.wz_axis = {1.80, 2.40, 10.00};
  cfg.accel_gain = 9.0;
  cfg.feedforward_gain = 0.75;
  cfg.velocity_snap_eps = 0.003;
  cfg.accel_snap_eps = 0.05;
  return cfg;
}

}  // namespace

TEST(VelocitySmootherTest, EllipticEnvelopeClampsAndSanitizes) {
  VelocitySmoother smoother(makeSmootherConfig());

  double scale = 0.0;
  auto fwd = smoother.clampElliptic(Twist2D{0.42, 0.0, 0.0}, &scale);
  EXPECT_NEAR(fwd.vx, 0.42, 1e-6);
  EXPECT_NEAR(scale, 1.0, 1e-6);

  // Coupled overshoot respects elliptic envelope and sanitizes NaN/Inf
  auto coupled = smoother.clampElliptic(
      Twist2D{1.0, std::numeric_limits<double>::quiet_NaN(), 0.75}, &scale);
  EXPECT_DOUBLE_EQ(coupled.vy, 0.0);
  EXPECT_LT(scale, 1.0);
  const double nx = coupled.vx / 0.42;
  const double ny = coupled.vy / 0.20;
  const double nz = coupled.wz / 0.75;
  EXPECT_LE(nx * nx + ny * ny + 0.35 * nz * nz, 1.0 + 1e-6);

  auto back = smoother.clampElliptic(Twist2D{-1.2, 0.0, 0.0}, &scale);
  EXPECT_NEAR(back.vx, -0.25, 1e-6);
}

TEST(VelocitySmootherTest, TurnArcBlendingPreservesForwardProgress) {
  VelocitySmoother smoother(makeSmootherConfig());

  auto arc = smoother.applyTurnArcBlending(Twist2D{0.40, 0.0, 0.75});
  EXPECT_GE(arc.vx, 0.05);
  EXPECT_LT(arc.vx, 0.40);

  auto spin = smoother.applyTurnArcBlending(Twist2D{0.0, 0.0, 0.60});
  EXPECT_DOUBLE_EQ(spin.vx, 0.0);
  EXPECT_DOUBLE_EQ(spin.wz, 0.60);
}

TEST(VelocitySmootherTest, SCurveAccelDecelAndJerkClamping) {
  const auto cfg = makeSmootherConfig();
  VelocitySmoother smoother(cfg);
  const double dt = 0.02;  // 50 Hz

  double prev_a = 0.0;
  SmootherStepResult res;
  for (int i = 0; i < 60; ++i) {
    res = smoother.step(Twist2D{0.42, 0.0, 0.0}, dt, false);
    const double da = std::abs(res.output_accel.vx - prev_a);
    EXPECT_LE(da, cfg.vx_axis.max_jerk * dt + 1e-5);
    EXPECT_LE(res.output_accel.vx, cfg.vx_axis.max_accel + 1e-5);
    EXPECT_GE(res.output_accel.vx, -cfg.vx_axis.max_decel - 1e-5);
    prev_a = res.output_accel.vx;
  }
  EXPECT_NEAR(res.output_cmd.vx, 0.42, 0.005);

  // Decelerate smoothly to zero within max_decel & max_jerk
  for (int i = 0; i < 50; ++i) {
    res = smoother.step(Twist2D{0.0, 0.0, 0.0}, dt, true);
    const double da = std::abs(res.output_accel.vx - prev_a);
    EXPECT_LE(da, cfg.vx_axis.max_jerk * dt + 1e-5);
    EXPECT_GE(res.output_accel.vx, -cfg.vx_axis.max_decel - 1e-5);
    prev_a = res.output_accel.vx;
  }
  EXPECT_NEAR(res.output_cmd.vx, 0.0, 1e-3);
}

TEST(VelocitySmootherTest, StoppingASearchTurnDoesNotReverseDirection) {
  const auto cfg = makeSmootherConfig();
  const double dt = 0.02;
  for (const double direction : {-1.0, 1.0}) {
    VelocitySmoother smoother(cfg);
    for (int tick = 0; tick < 200; ++tick) {
      smoother.step(Twist2D{0.0, 0.0, direction * 0.45}, dt, false);
    }

    SmootherStepResult result;
    for (int tick = 0; tick < 40; ++tick) {
      result = smoother.step(Twist2D{}, dt, true);
      EXPECT_GE(direction * result.output_cmd.wz, 0.0);
      EXPECT_LE(std::abs(result.output_jerk.wz), cfg.wz_axis.max_jerk + 1e-5);
    }
    EXPECT_DOUBLE_EQ(result.output_cmd.wz, 0.0);
    EXPECT_DOUBLE_EQ(result.output_accel.wz, 0.0);
  }
}

TEST(VelocitySmootherTest, WatchdogTimeoutBypassAndBehaviorArbitration) {
  SmootherSourceInput src;
  src.has_behavior = true;
  src.behavior_age_sec = 0.02;
  src.behavior_state = bs::STATE_TRACKING;
  src.require_behavior_state = true;
  src.behavior_timeout_sec = 0.60;
  src.cmd_timeout_sec = 0.20;

  // Tracking command alone is blocked when allow_direct_tracking_bypass == false
  src.has_tracking = true;
  src.tracking_age_sec = 0.02;
  src.tracking_cmd = Twist2D{0.30, 0.0, 0.20};
  src.allow_direct_tracking_bypass = false;
  auto dec = arbitrateSmootherInput(src);
  EXPECT_TRUE(dec.force_zero_target);
  EXPECT_TRUE(dec.timed_out);

  // Enabling allow_direct_tracking_bypass permits fallback to /tracking/cmd_vel
  src.allow_direct_tracking_bypass = true;
  dec = arbitrateSmootherInput(src);
  EXPECT_FALSE(dec.force_zero_target);
  EXPECT_EQ(dec.active_source, "DIRECT_TRACKING_BYPASS");
  EXPECT_DOUBLE_EQ(dec.raw_target.vx, 0.30);

  // Fresh /planning/cmd_vel takes priority over direct tracking bypass
  src.has_planning = true;
  src.planning_age_sec = 0.02;
  src.planning_cmd = Twist2D{0.20, 0.10, -0.15};
  dec = arbitrateSmootherInput(src);
  EXPECT_FALSE(dec.force_zero_target);
  EXPECT_EQ(dec.active_source, "PLANNING");
  EXPECT_DOUBLE_EQ(dec.raw_target.vx, 0.20);
  EXPECT_DOUBLE_EQ(dec.raw_target.vy, 0.10);

  // Watchdog expiration (> 200 ms) forces zero target
  src.planning_age_sec = 0.25;
  src.tracking_age_sec = 0.25;
  dec = arbitrateSmootherInput(src);
  EXPECT_TRUE(dec.force_zero_target);
  EXPECT_TRUE(dec.timed_out);
  EXPECT_EQ(dec.reason, "CMD_WATCHDOG_TIMEOUT");

  // ESTOP forces immediate hard zero even with fresh planning command
  src.planning_age_sec = 0.01;
  src.behavior_state = bs::STATE_ESTOP;
  dec = arbitrateSmootherInput(src);
  EXPECT_TRUE(dec.force_zero_target);
  EXPECT_TRUE(dec.hard_zero_immediate);
  EXPECT_EQ(dec.reason, "BEHAVIOR_ESTOP");
}

TEST(VelocitySmootherTest, ParkedAcceptsOnlyPlanningCommandsReceivedDuringParking) {
  SmootherSourceInput src;
  src.has_behavior = true;
  src.behavior_age_sec = 0.02;
  src.behavior_state = bs::STATE_PARKED;
  src.parked_elapsed_sec = 0.05;
  src.allow_direct_tracking_bypass = true;
  src.has_tracking = true;
  src.tracking_age_sec = 0.01;
  src.tracking_cmd = Twist2D{0.30, 0.0, 0.20};
  EXPECT_TRUE(arbitrateSmootherInput(src).force_zero_target);

  src.has_planning = true;
  src.planning_cmd = Twist2D{0.10, 0.0, -0.15};
  src.planning_age_sec = 0.10;
  EXPECT_TRUE(arbitrateSmootherInput(src).force_zero_target);

  src.planning_age_sec = 0.03;
  auto decision = arbitrateSmootherInput(src);
  EXPECT_FALSE(decision.force_zero_target);
  EXPECT_EQ(decision.active_source, "PLANNING");
  EXPECT_DOUBLE_EQ(decision.raw_target.vx, 0.10);

  src.parked_elapsed_sec = 0.50;
  src.planning_age_sec = 0.21;
  EXPECT_TRUE(arbitrateSmootherInput(src).force_zero_target);

  src.planning_age_sec = 0.03;
  src.require_behavior_state = false;
  src.behavior_age_sec = 0.61;
  EXPECT_TRUE(arbitrateSmootherInput(src).force_zero_target);
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
