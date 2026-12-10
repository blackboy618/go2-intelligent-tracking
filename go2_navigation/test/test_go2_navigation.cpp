#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "go2_navigation/dwa_planner.hpp"

using namespace go2_navigation;

namespace {

std::vector<ObstaclePoint2D> makeBoxObstacle(double cx, double cy, double half_size) {
  std::vector<ObstaclePoint2D> pts;
  for (double dx = -half_size; dx <= half_size + 1e-6; dx += 0.08) {
    for (double dy = -half_size; dy <= half_size + 1e-6; dy += 0.08) {
      pts.push_back(ObstaclePoint2D{cx + dx, cy + dy});
    }
  }
  return pts;
}

}  // namespace

TEST(Go2NavigationTest, ClearPathPassesDesiredCmdUnmodified) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);
  const Twist2D desired{0.35, 0.0, 0.10};
  const Twist2D curr{0.20, 0.0, 0.05};
  ScanSectorMetrics scan;
  TargetGoal2D target{true, true, 2.5, 0.2, 0.08};

  const auto out = planner.compute(
      desired, curr, {}, {}, scan, target, PlannerMode::V2_DWA);
  EXPECT_FALSE(out.bypass_active);
  EXPECT_FALSE(out.blocked);
  EXPECT_NEAR(out.cmd.vx, desired.vx, 1e-6);
  EXPECT_NEAR(out.cmd.vy, desired.vy, 1e-6);
  EXPECT_NEAR(out.cmd.wz, desired.wz, 1e-6);
}

TEST(Go2NavigationTest, V1SafetyZoneSlowsAndStopsOnCloseObstacle) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);
  const Twist2D desired{0.40, 0.0, 0.20};
  const Twist2D curr{0.30, 0.0, 0.0};
  TargetGoal2D target{false, false, 0.0, 0.0, 0.0};

  // Slowdown zone (0.80m in [0.50, 1.10])
  ScanSectorMetrics slow_scan;
  slow_scan.front_min_m = 0.80;
  slow_scan.omni_min_m = 0.80;
  const auto slow_out = planner.compute(
      desired, curr, {}, {}, slow_scan, target, PlannerMode::V1_SAFETY_ZONE);
  EXPECT_TRUE(slow_out.bypass_active);
  EXPECT_FALSE(slow_out.blocked);
  EXPECT_GT(slow_out.cmd.vx, 0.05);
  EXPECT_LT(slow_out.cmd.vx, desired.vx);
  EXPECT_NEAR(slow_out.cmd.wz, desired.wz, 1e-6);

  // Stop zone (0.40m <= 0.50m)
  ScanSectorMetrics stop_scan;
  stop_scan.front_min_m = 0.40;
  stop_scan.omni_min_m = 0.40;
  const auto stop_out = planner.compute(
      desired, curr, {}, {}, stop_scan, target, PlannerMode::V1_SAFETY_ZONE);
  EXPECT_TRUE(stop_out.blocked);
  EXPECT_NEAR(stop_out.cmd.vx, 0.0, 1e-6);
}

TEST(Go2NavigationTest, V2DwaBypassesStaticObstacleAndResumesTrackingOnceClear) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);

  // Closed-loop simulation in world coordinates:
  // Robot starts at (0, 0, 0), static obstacle box centered at (1.2, 0.0) half=0.22,
  // tracked target stands at (4.0, 0.0).
  double rx = 0.0, ry = 0.0, ryaw = 0.0;
  Twist2D curr_vel{0.0, 0.0, 0.0};
  const double tx_w = 4.0, ty_w = 0.0;
  const double obs_wx = 1.2, obs_wy = 0.0, obs_half = 0.22;
  const auto obs_world = makeBoxObstacle(obs_wx, obs_wy, obs_half);

  bool saw_detour = false;
  bool resumed_straight = false;
  double min_dist_to_obs = std::numeric_limits<double>::infinity();
  const double dt = 0.1;

  for (int step = 0; step < 160; ++step) {
    const double dx_t = tx_w - rx;
    const double dy_t = ty_w - ry;
    const double dist_t = std::hypot(dx_t, dy_t);
    if (dist_t < 1.25) {
      break;
    }

    const double c = std::cos(ryaw);
    const double s = std::sin(ryaw);
    // Target in base_footprint
    const double tx_b = dx_t * c + dy_t * s;
    const double ty_b = -dx_t * s + dy_t * c;
    const double bearing = std::atan2(ty_b, tx_b);
    TargetGoal2D target{true, true, tx_b, ty_b, bearing};

    // Tracking controller desired cmd toward target
    const Twist2D desired{
        std::clamp(0.45 * (dist_t - 1.2), 0.0, 0.38),
        0.0,
        std::clamp(1.2 * bearing, -0.70, 0.70)};

    // Transform world box obstacle points into base_footprint
    std::vector<ObstaclePoint2D> local_obs;
    ScanSectorMetrics scan;
    for (const auto& ow : obs_world) {
      const double ddx = ow.x - rx;
      const double ddy = ow.y - ry;
      const double lx = ddx * c + ddy * s;
      const double ly = -ddx * s + ddy * c;
      local_obs.push_back(ObstaclePoint2D{lx, ly});
      const double r = std::hypot(lx, ly);
      min_dist_to_obs = std::min(min_dist_to_obs, r);
      scan.omni_min_m = std::min(scan.omni_min_m, r);
      const double ang = std::atan2(ly, lx);
      if (std::abs(ang) <= cfg.front_cone_half_rad) {
        scan.front_min_m = std::min(scan.front_min_m, r);
      }
    }

    const auto out = planner.compute(
        desired, curr_vel, local_obs, {}, scan, target, PlannerMode::V2_DWA);
    ASSERT_FALSE(out.blocked) << "DWA froze at step " << step;

    if (out.bypass_active && (std::abs(out.cmd.vy) > 0.05 || std::abs(out.cmd.wz) > 0.15)) {
      saw_detour = true;
    }
    if (rx > 2.0 && !out.bypass_active && out.cmd.vx > 0.25) {
      resumed_straight = true;
    }

    // Integrate robot pose
    rx += (out.cmd.vx * c - out.cmd.vy * s) * dt;
    ry += (out.cmd.vx * s + out.cmd.vy * c) * dt;
    ryaw = detail::wrapAngle(ryaw + out.cmd.wz * dt);
    curr_vel = out.cmd;
  }

  EXPECT_TRUE(saw_detour);
  EXPECT_TRUE(resumed_straight);
  EXPECT_GT(rx, 2.4);
  EXPECT_GT(min_dist_to_obs, 0.25);
}

TEST(Go2NavigationTest, V2DwaBypassesSymmetricCrateUnderSafetyConeWithoutOscillation) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);

  // Exact Scenario 3 crate geometry: center (1.35, 0.05), size 0.38x0.44 m
  std::vector<ObstaclePoint2D> crate;
  for (double x = 1.16; x <= 1.5401; x += 0.05) {
    for (double y = -0.17; y <= 0.2701; y += 0.05) {
      if (x < 1.19 || x > 1.51 || y < -0.14 || y > 0.24) {
        crate.push_back(ObstaclePoint2D{x, y});
      }
    }
  }

  double rx = 0.0, ry = 0.0, ryaw = 0.0;
  Twist2D curr{0.0, 0.0, 0.0};
  bool front_stopped = false;
  double max_abs_y = 0.0;
  double min_front_cone = std::numeric_limits<double>::infinity();

  for (int step = 0; step < 180; ++step) {
    const double t = step * 0.1;
    const double tx = 2.2 + 0.28 * t;
    const double ty = 0.0;
    const double dx = tx - rx;
    const double dy = ty - ry;
    const double dist = std::hypot(dx, dy);
    const double c = std::cos(ryaw);
    const double s = std::sin(ryaw);
    const double tx_b = dx * c + dy * s;
    const double ty_b = -dx * s + dy * c;
    const double br = std::atan2(ty_b, tx_b);
    const Twist2D desired{
        std::clamp(0.85 * (dist - 1.20) + 0.70 * 0.28 * c, -0.25, 0.42),
        (std::abs(br) > 0.15) ? std::clamp(0.18 * br, -0.20, 0.20) : 0.0,
        std::clamp(1.35 * br, -0.75, 0.75)};

    std::vector<ObstaclePoint2D> local_obs;
    ScanSectorMetrics scan;
    for (const auto& p : crate) {
      const double lx = (p.x - rx) * c + (p.y - ry) * s;
      const double ly = -(p.x - rx) * s + (p.y - ry) * c;
      local_obs.push_back(ObstaclePoint2D{lx, ly});
      const double r = std::hypot(lx, ly);
      const double a = std::atan2(ly, lx);
      scan.omni_min_m = std::min(scan.omni_min_m, r);
      if (std::abs(a) <= 0.43633) {
        scan.front_min_m = std::min(scan.front_min_m, r);
      }
    }
    min_front_cone = std::min(min_front_cone, scan.front_min_m);

    const auto out = planner.compute(
        desired, curr, local_obs, {}, scan,
        TargetGoal2D{true, true, tx_b, ty_b, br}, PlannerMode::V2_DWA);
    ASSERT_FALSE(out.blocked);

    Twist2D cmd = out.cmd;
    const double lin_scale = std::max(0.35, 1.0 - 0.35 * (std::abs(cmd.wz) / 0.75));
    cmd.vx *= lin_scale;
    cmd.vy *= lin_scale;
    front_stopped = front_stopped ? (scan.front_min_m < 0.56) : (scan.front_min_m < 0.46);
    if (front_stopped && cmd.vx > 0.0) {
      cmd.vx = 0.0;
    } else if (scan.front_min_m < 0.90 && cmd.vx > 0.0) {
      const double sc = 0.30 + 0.70 * (scan.front_min_m - 0.46) / 0.44;
      cmd.vx *= sc;
      cmd.vy *= sc;
      cmd.wz *= sc;
    }
    curr.vx = 0.5 * curr.vx + 0.5 * (0.80 * cmd.vx);
    curr.vy = 0.5 * curr.vy + 0.5 * (0.70 * cmd.vy);
    curr.wz = 0.5 * curr.wz + 0.5 * (0.85 * cmd.wz);
    rx += (curr.vx * c - curr.vy * s) * 0.1;
    ry += (curr.vx * s + curr.vy * c) * 0.1;
    ryaw = detail::wrapAngle(ryaw + curr.wz * 0.1);
    max_abs_y = std::max(max_abs_y, std::abs(ry));
  }

  EXPECT_GT(max_abs_y, 0.25);
  EXPECT_GT(rx, 4.0);
  EXPECT_LT(std::abs(ry), 0.20);
  EXPECT_GT(min_front_cone, 0.50);
}

TEST(Go2NavigationTest, V2DwaEvadesDynamicCrossingObstacle) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);

  const Twist2D desired{0.38, 0.0, 0.0};
  const Twist2D curr{0.35, 0.0, 0.0};
  TargetGoal2D target{true, true, 3.0, 0.0, 0.0};

  // Dynamic obstacle crossing right-to-left across robot's forward path (x=1.2, y=-0.45, vy=+0.65)
  std::vector<DynamicObstacle2D> dyn_obs = {
      {1.2, -0.45, 0.0, 0.65, 0.25, true},
  };
  ScanSectorMetrics scan;
  scan.front_min_m = 2.0;
  scan.omni_min_m = 1.28;

  const auto out = planner.compute(
      desired, curr, {}, dyn_obs, scan, target, PlannerMode::V2_DWA);
  EXPECT_TRUE(out.bypass_active);
  EXPECT_FALSE(out.blocked);
  // Planner should either slow/yield or dodge behind (-y / negative yaw) to avoid predicted crossing
  const bool evaded = (out.cmd.vx < desired.vx - 0.05) || (out.cmd.vy < -0.05) || (out.cmd.wz < -0.10);
  EXPECT_TRUE(evaded);
}

TEST(Go2NavigationTest, V2DwaEscapesApproachingDynamicObstacleInsteadOfFreezing) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);

  // Exact Scenario 5 dynamic obstacle proximity state where inflated radius triggers at k=1:
  // obstacle at (0.68, -0.29) moving (-0.35, +0.45), radius=0.24, robot cruising forward at 0.35 m/s
  const Twist2D desired{0.35, 0.0, 0.0};
  const Twist2D curr{0.35, 0.0, 0.0};
  TargetGoal2D target{true, true, 2.5, 0.0, 0.0};
  std::vector<DynamicObstacle2D> dyn_obs = {
      {0.68, -0.29, -0.35, 0.45, 0.24, true},
  };
  ScanSectorMetrics scan;
  scan.front_min_m = 0.72;
  scan.omni_min_m = 0.72;

  const auto out = planner.compute(
      desired, curr, {}, dyn_obs, scan, target, PlannerMode::V2_DWA);
  EXPECT_FALSE(out.blocked);
  EXPECT_TRUE(out.bypass_active);
  const double move_spd = std::hypot(out.cmd.vx, out.cmd.vy);
  EXPECT_GT(move_spd, 0.10);
  EXPECT_TRUE(out.cmd.vx < 0.0 || out.cmd.vy > 0.05);
}

TEST(Go2NavigationTest, V2DwaDodgesDynamicObstacleEvenWhenStationaryOrRotating) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);

  // Desired command is pure rotation (vx=0, vy=0, wz=0.30), while dynamic obstacle approaches from front-right
  const Twist2D desired{0.0, 0.0, 0.30};
  const Twist2D curr{0.0, 0.0, 0.25};
  TargetGoal2D target{false, false, 0.0, 0.0, 0.0};
  std::vector<DynamicObstacle2D> dyn_obs = {
      {0.75, -0.15, -0.45, 0.10, 0.25, true},
  };
  ScanSectorMetrics scan;
  scan.front_min_m = 0.76;
  scan.omni_min_m = 0.76;

  const auto out = planner.compute(
      desired, curr, {}, dyn_obs, scan, target, PlannerMode::V2_DWA);
  EXPECT_FALSE(out.blocked);
  EXPECT_TRUE(out.bypass_active);
  EXPECT_GT(std::hypot(out.cmd.vx, out.cmd.vy), 0.10);
}

TEST(Go2NavigationTest, V2DwaEvadesLateralClosingObstacleDespiteForwardMotion) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);

  // Exact t=17.0 Scenario 5 edge case: robot passing above dyn_obs_crossing while
  // tracking asks to turn right (wz < 0), which would swing the rear circle into obstacle.
  const Twist2D desired{0.25, 0.11, -0.35};
  const Twist2D curr{0.25, 0.10, -0.20};
  TargetGoal2D target{true, true, 1.8, -0.65, -0.34};
  std::vector<DynamicObstacle2D> dyn_obs = {
      {0.26, -0.56, -0.26, 0.32, 0.24, true},
  };
  ScanSectorMetrics scan;
  scan.front_min_m = 1.2;
  scan.right_min_m = 0.56;
  scan.omni_min_m = 0.56;

  const auto out = planner.compute(
      desired, curr, {}, dyn_obs, scan, target, PlannerMode::V2_DWA);
  EXPECT_FALSE(out.blocked);
  EXPECT_TRUE(out.bypass_active);
  // Must yield/evade laterally (+vy) or avoid sharp right rear-swing toward closing obstacle
  EXPECT_TRUE(out.cmd.vy > desired.vy + 0.04 || out.cmd.wz > desired.wz + 0.10);
}

TEST(Go2NavigationTest, V2DwaEscapeDoesNotChargeIntoFrontStopConeOrTunnel) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);

  // Exact t=17.6 Scenario 5 Escape Pass regression: occluded target asks for gentle forward
  // tracking while crossing dynamic obstacle surface sits at 0.43 m ahead (safety_supervisor
  // triggers DIRECTION_BLOCKED at 0.46 m). Escape pass must back/sidestep, never surge forward.
  const Twist2D desired{0.14, 0.0, -0.11};
  const Twist2D curr{-0.17, 0.14, 0.0};
  TargetGoal2D target{false, false, 0.0, 0.0, 0.0};
  std::vector<ObstaclePoint2D> static_obs = {{0.43, -0.02}, {0.44, 0.03}};
  std::vector<DynamicObstacle2D> dyn_obs = {
      {0.58, -0.05, -0.25, 0.30, 0.24, true},
  };
  ScanSectorMetrics scan;
  scan.front_min_m = 0.42;
  scan.omni_min_m = 0.42;

  const auto out = planner.compute(
      desired, curr, static_obs, dyn_obs, scan, target, PlannerMode::V2_DWA);
  EXPECT_FALSE(out.blocked);
  EXPECT_TRUE(out.bypass_active);
  EXPECT_LE(out.cmd.vx, 0.02);
  EXPECT_GT(std::hypot(out.cmd.vx, out.cmd.vy), 0.10);
}

TEST(Go2NavigationTest, ParkingYieldsBeforeAnObstacleReachesTheStopPoint) {
  DwaLocalPlanner planner;
  ScanSectorMetrics scan;
  scan.omni_min_m = 1.2;
  const auto approach = planner.computeParking(
      {}, {{0.05, -1.3, 0.0, 0.39, 0.24, true}}, scan);
  EXPECT_TRUE(approach.bypass_active);
  EXPECT_GT(std::hypot(approach.cmd.vx, approach.cmd.vy), 0.12);
  EXPECT_EQ(approach.cmd.wz, 0.0);

  const auto passed = planner.computeParking(
      {}, {{0.05, 1.3, 0.0, 0.39, 0.24, true}}, scan);
  EXPECT_FALSE(passed.bypass_active);
  EXPECT_EQ(std::hypot(passed.cmd.vx, passed.cmd.vy), 0.0);
}

TEST(Go2NavigationTest, ParkingPreservesTheNearFieldStop) {
  DwaLocalPlanner planner;
  ScanSectorMetrics scan;
  scan.omni_min_m = 0.20;
  const auto stopped = planner.computeParking(
      {}, {{0.1, -0.45, 0.0, 0.39, 0.24, true}}, scan);
  EXPECT_EQ(std::hypot(stopped.cmd.vx, stopped.cmd.vy), 0.0);
}

TEST(Go2NavigationTest, ParkingChecksAQuickCrossingDuringTheResponseDelay) {
  DwaLocalPlanner planner;
  ScanSectorMetrics scan;
  scan.omni_min_m = 0.65;
  const auto crossing = planner.computeParking(
      {}, {{0.695, -0.345, 0.0, 1.15, 0.24, true}}, scan);
  EXPECT_TRUE(crossing.bypass_active);
}

TEST(Go2NavigationTest, ParkingRemembersAConfirmedTrackThroughBriefOcclusion) {
  ParkingObstacleMemory memory;
  const DynamicObstacle2D last_seen{3.3, 0.8, 0.0, 0.32, 0.24, true, 12, 4};
  memory.update({last_seen}, 10.0);
  memory.update({last_seen}, 10.2);
  memory.update({}, 11.0);
  const auto predicted = memory.predict(12.5);
  ASSERT_EQ(predicted.size(), 1u);
  EXPECT_NEAR(predicted[0].y, 1.60, 1e-6);
  EXPECT_GT(predicted[0].radius, 0.24);
  EXPECT_TRUE(memory.predict(14.0).empty());
  memory.clear();
  EXPECT_TRUE(memory.predict(12.5).empty());
}

TEST(Go2NavigationTest, SanitizesNanAndInfCommandsSafely) {
  PlannerConfig cfg;
  DwaLocalPlanner planner(cfg);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  const auto out = planner.compute(
      Twist2D{nan, inf, -inf}, Twist2D{}, {}, {}, ScanSectorMetrics{},
      TargetGoal2D{}, PlannerMode::V2_DWA);
  EXPECT_TRUE(std::isfinite(out.cmd.vx));
  EXPECT_TRUE(std::isfinite(out.cmd.vy));
  EXPECT_TRUE(std::isfinite(out.cmd.wz));
  EXPECT_NEAR(out.cmd.vx, 0.0, 1e-9);
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
