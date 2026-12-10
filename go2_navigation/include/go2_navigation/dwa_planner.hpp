#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace go2_navigation {

enum class PlannerMode {
  V1_SAFETY_ZONE = 1,
  V2_DWA = 2,
  V3_MPPI_NAV2 = 3,
};

inline PlannerMode parsePlannerMode(const std::string& mode_str) {
  if (mode_str == "v1_safety_zone" || mode_str == "v1") {
    return PlannerMode::V1_SAFETY_ZONE;
  }
  if (mode_str == "v3_mppi_nav2" || mode_str == "v3") {
    return PlannerMode::V3_MPPI_NAV2;
  }
  return PlannerMode::V2_DWA;
}

inline std::string plannerModeName(PlannerMode mode) {
  switch (mode) {
    case PlannerMode::V1_SAFETY_ZONE:
      return "v1_safety_zone";
    case PlannerMode::V3_MPPI_NAV2:
      return "v3_mppi_nav2";
    case PlannerMode::V2_DWA:
    default:
      return "v2_dwa";
  }
}

struct Twist2D {
  double vx{0.0};
  double vy{0.0};
  double wz{0.0};
};

struct Pose2D {
  double x{0.0};
  double y{0.0};
  double theta{0.0};
};

struct ObstaclePoint2D {
  double x{0.0};
  double y{0.0};
};

struct DynamicObstacle2D {
  double x{0.0};
  double y{0.0};
  double vx{0.0};
  double vy{0.0};
  double radius{0.25};
  bool is_moving{false};
  int id{-1};
  int hits{-1};
};

class ParkingObstacleMemory {
 public:
  void clear() { tracks_.clear(); }

  void update(const std::vector<DynamicObstacle2D>& observations, double now) {
    for (auto it = tracks_.begin(); it != tracks_.end();) {
      const double age = now - it->second.stamp;
      if (age < 0.0 || age > retention_sec) {
        it = tracks_.erase(it);
      } else {
        ++it;
      }
    }
    for (auto obstacle : observations) {
      if (!obstacle.is_moving || obstacle.id < 0) continue;
      const auto previous = tracks_.find(obstacle.id);
      if (previous != tracks_.end()) {
        // Smooth velocity in odom so changes in the robot heading and a
        // shifting visible edge do not steer the prediction.
        const auto& old = previous->second.obstacle;
        if (obstacle.hits >= 0 && obstacle.hits == old.hits) continue;
        if (obstacle.hits >= old.hits) {
          obstacle.vx = 0.75 * old.vx + 0.25 * obstacle.vx;
          obstacle.vy = 0.75 * old.vy + 0.25 * obstacle.vy;
        }
      }
      tracks_[obstacle.id] = {obstacle, now};
    }
  }

  std::vector<DynamicObstacle2D> predict(double now) const {
    std::vector<DynamicObstacle2D> predictions;
    for (const auto& item : tracks_) {
      const auto& track = item.second;
      const double age = now - track.stamp;
      if (age < 0.0 || age > retention_sec) continue;
      auto obstacle = track.obstacle;
      obstacle.x += obstacle.vx * age;
      obstacle.y += obstacle.vy * age;
      obstacle.radius = std::max(0.24, obstacle.radius) + 0.045 * age;
      predictions.push_back(obstacle);
    }
    return predictions;
  }

 private:
  static constexpr double retention_sec = 3.3;
  struct Track {
    DynamicObstacle2D obstacle;
    double stamp;
  };
  std::unordered_map<int, Track> tracks_;
};

struct TargetGoal2D {
  bool has_target{false};
  bool distance_valid{false};
  double x{0.0};
  double y{0.0};
  double bearing{0.0};
};

struct ScanSectorMetrics {
  double front_min_m{std::numeric_limits<double>::infinity()};
  double rear_min_m{std::numeric_limits<double>::infinity()};
  double left_min_m{std::numeric_limits<double>::infinity()};
  double right_min_m{std::numeric_limits<double>::infinity()};
  double omni_min_m{std::numeric_limits<double>::infinity()};
};

struct PlannerConfig {
  // Kinematic bounds matching Go2 EDU spec
  double vx_min{-0.25};
  double vx_max{0.42};
  double vy_max{0.20};
  double wz_max{0.75};
  double max_accel_vx{1.10};
  double max_accel_vy{0.80};
  double max_accel_wz{1.80};

  // Scan sector / V1 safety zone thresholds
  double scan_noise_floor_m{0.14};
  double front_cone_half_rad{0.48869};  // 28 deg
  double rear_cone_half_rad{0.48869};   // 28 deg
  double side_cone_half_rad{0.52360};   // 30 deg
  double stop_distance_m{0.50};
  double slowdown_distance_m{1.10};
  double omni_stop_distance_m{0.30};
  double min_slowdown_scale{0.25};

  // DWA trajectory rollout & obstacle geometry
  double sim_time_sec{1.80};
  double sim_dt_sec{0.20};
  double window_dt_sec{0.35};
  int vx_samples{7};
  int vy_samples{5};
  int wz_samples{9};
  double max_obstacle_range_m{3.80};
  double obstacle_grid_res_m{0.06};
  double robot_front_circle_x{0.16};
  double robot_rear_circle_x{-0.16};
  double robot_circle_radius{0.30};
  double dynamic_safety_margin_m{0.23};
  double soft_clearance_m{0.34};
  double clearance_cap_m{0.85};
  double target_personal_space_m{0.42};

  // DWA scoring weights
  double w_cmd_vel{1.4};
  double w_goal_progress{5.0};
  double w_clearance{2.5};
  double w_soft_clearance{3.0};
  double w_heading{0.75};
  double w_smooth{0.35};
  double w_stagnation{2.0};
  double w_hysteresis{2.2};
};

struct DwaOutput {
  Twist2D cmd{};
  std::vector<Pose2D> trajectory;
  double min_clearance_m{std::numeric_limits<double>::infinity()};
  bool bypass_active{false};
  bool blocked{false};
  std::string mode_used{"v2_dwa"};
};

namespace detail {
inline double clampFinite(double val, double lo, double hi) {
  if (!std::isfinite(val)) return 0.0;
  return std::max(lo, std::min(hi, val));
}

inline double wrapAngle(double a) {
  return std::atan2(std::sin(a), std::cos(a));
}

inline uint64_t packGridCell(int gx, int gy) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(gx)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(gy));
}
}  // namespace detail

/**
 * @brief Extract directional and omnidirectional clearance metrics from a LaserScan.
 */
inline ScanSectorMetrics computeScanSectorMetrics(
    const std::vector<float>& ranges,
    double angle_min,
    double angle_increment,
    double range_min,
    double range_max,
    const PlannerConfig& cfg) {
  ScanSectorMetrics m;
  const double floor_m = std::max(cfg.scan_noise_floor_m, range_min);
  const double ceil_m = (range_max > floor_m) ? range_max : std::numeric_limits<double>::infinity();
  constexpr double kPi = 3.14159265358979323846;

  for (size_t i = 0; i < ranges.size(); ++i) {
    const double r = static_cast<double>(ranges[i]);
    if (!std::isfinite(r) || r <= floor_m || r >= ceil_m) {
      continue;
    }
    const double ang = detail::wrapAngle(angle_min + static_cast<double>(i) * angle_increment);
    m.omni_min_m = std::min(m.omni_min_m, r);
    if (std::abs(ang) <= cfg.front_cone_half_rad) {
      m.front_min_m = std::min(m.front_min_m, r);
    }
    if (std::abs(ang) >= (kPi - cfg.rear_cone_half_rad)) {
      m.rear_min_m = std::min(m.rear_min_m, r);
    }
    if (std::abs(ang - 0.5 * kPi) <= cfg.side_cone_half_rad) {
      m.left_min_m = std::min(m.left_min_m, r);
    }
    if (std::abs(ang + 0.5 * kPi) <= cfg.side_cone_half_rad) {
      m.right_min_m = std::min(m.right_min_m, r);
    }
  }
  return m;
}

/**
 * @brief Convert LaserScan points plus optional 3D cloud obstacle points into a deduplicated 2D grid.
 */
inline std::vector<ObstaclePoint2D> buildLocalObstaclePoints(
    const std::vector<float>& scan_ranges,
    double angle_min,
    double angle_increment,
    double range_min,
    double range_max,
    const std::vector<ObstaclePoint2D>& extra_points,
    const PlannerConfig& cfg) {
  std::vector<ObstaclePoint2D> out;
  const double res = std::max(0.02, cfg.obstacle_grid_res_m);
  const double inv = 1.0 / res;
  const double floor_m = std::max(cfg.scan_noise_floor_m, range_min);
  const double max_r = std::min(cfg.max_obstacle_range_m,
                                (range_max > floor_m) ? range_max : cfg.max_obstacle_range_m);
  std::unordered_set<uint64_t> seen;
  seen.reserve(scan_ranges.size() + extra_points.size());

  auto tryAdd = [&](double x, double y) {
    if (!std::isfinite(x) || !std::isfinite(y)) return;
    const double r = std::hypot(x, y);
    if (r <= floor_m || r > cfg.max_obstacle_range_m) return;
    const int gx = static_cast<int>(std::floor(x * inv));
    const int gy = static_cast<int>(std::floor(y * inv));
    if (seen.insert(detail::packGridCell(gx, gy)).second) {
      out.push_back(ObstaclePoint2D{x, y});
    }
  };

  for (size_t i = 0; i < scan_ranges.size(); ++i) {
    const double r = static_cast<double>(scan_ranges[i]);
    if (!std::isfinite(r) || r <= floor_m || r > max_r) continue;
    const double ang = angle_min + static_cast<double>(i) * angle_increment;
    tryAdd(r * std::cos(ang), r * std::sin(ang));
  }
  for (const auto& pt : extra_points) {
    tryAdd(pt.x, pt.y);
  }
  return out;
}

/**
 * @brief Local Avoidance Planner supporting V1 Safety Zone and V2 Omnidirectional DWA.
 */
class DwaLocalPlanner {
 public:
  explicit DwaLocalPlanner(const PlannerConfig& cfg = PlannerConfig{}) : cfg_(cfg) {}

  void setConfig(const PlannerConfig& cfg) { cfg_ = cfg; }
  const PlannerConfig& config() const { return cfg_; }

  void resetState() {
    prev_cmd_ = Twist2D{};
    last_evasion_sign_ = 0.0;
    parking_yielding_ = false;
  }

  DwaOutput computeParking(
      const std::vector<ObstaclePoint2D>& static_obs,
      const std::vector<DynamicObstacle2D>& moving_obs,
      const ScanSectorMetrics& scan) {
    DwaOutput out;
    out.mode_used = "v2_parking";
    if (scan.omni_min_m <= cfg_.omni_stop_distance_m || moving_obs.empty()) {
      return out;
    }

    constexpr double horizon_sec = 4.8;
    constexpr double reaction_sec = 0.25;
    constexpr double shift_sec = 3.1;
    constexpr double dt = 0.15;
    const auto held_distance = [&](double ox, double oy) {
      return std::min(
          std::hypot(ox - cfg_.robot_front_circle_x, oy),
          std::hypot(ox - cfg_.robot_rear_circle_x, oy));
    };
    const auto clearance = [&](const Twist2D& cmd, bool consider_static) {
      double dynamic_clearance = std::numeric_limits<double>::infinity();
      for (double t = dt; t <= horizon_sec; t += dt) {
        // Predict a brief translation followed by a stationary hold, with time
        // allowed for the command to pass through the velocity smoother.
        const double shift_t = std::clamp(t - reaction_sec, 0.0, shift_sec);
        const double x = cmd.vx * shift_t;
        const double y = cmd.vy * shift_t;
        const auto footprint_distance = [&](double ox, double oy) {
          return std::min(
              std::hypot(ox - x - cfg_.robot_front_circle_x, oy - y),
              std::hypot(ox - x - cfg_.robot_rear_circle_x, oy - y));
        };
        if (consider_static && t <= reaction_sec + shift_sec + dt) {
          for (const auto& point : static_obs) {
            const double limit = std::min(
                cfg_.robot_circle_radius + 0.03, held_distance(point.x, point.y));
            if (footprint_distance(point.x, point.y) < limit - 1e-3) {
              return -std::numeric_limits<double>::infinity();
            }
          }
        }
        for (const auto& obstacle : moving_obs) {
          if (!obstacle.is_moving) continue;
          const double radius = std::clamp(obstacle.radius, 0.24, 0.50);
          const double ox = obstacle.x + obstacle.vx * t;
          const double oy = obstacle.y + obstacle.vy * t;
          const double distance = footprint_distance(ox, oy);
          const double physical_clearance = distance - cfg_.robot_circle_radius - radius;
          if (consider_static && t <= 0.60 && physical_clearance <= 0.0 &&
              distance < held_distance(ox, oy) - 1e-3) {
            return -std::numeric_limits<double>::infinity();
          }
          if (t <= 0.60 && physical_clearance > 0.0) continue;
          const double buffer = 0.12 + 0.035 * t;
          dynamic_clearance = std::min(dynamic_clearance, physical_clearance - buffer);
        }
      }
      return dynamic_clearance;
    };

    const double hold_clearance = clearance(Twist2D{}, false);
    out.min_clearance_m = hold_clearance;
    if (hold_clearance >= (parking_yielding_ ? 0.10 : 0.0)) {
      parking_yielding_ = false;
      return out;
    }

    double best_clearance = hold_clearance + 0.03;
    const double forward = std::min(0.20, cfg_.vx_max);
    const double reverse = std::max(-0.20, cfg_.vx_min);
    const double lateral = std::min(0.20, cfg_.vy_max);
    const std::vector<Twist2D> candidates = {
        {0.0, lateral, 0.0}, {0.0, -lateral, 0.0}, {reverse, 0.0, 0.0}, {forward, 0.0, 0.0},
        {0.7 * reverse, 0.7 * lateral, 0.0}, {0.7 * reverse, -0.7 * lateral, 0.0},
        {0.7 * forward, 0.7 * lateral, 0.0}, {0.7 * forward, -0.7 * lateral, 0.0},
    };
    for (const auto& cmd : candidates) {
      // Leave room for the downstream safety supervisor's directional stop latches.
      if ((cmd.vx > 0.0 && scan.front_min_m < 0.56) ||
          (cmd.vx < 0.0 && scan.rear_min_m < 0.56) ||
          (cmd.vy > 0.0 && scan.left_min_m < 0.46) ||
          (cmd.vy < 0.0 && scan.right_min_m < 0.46)) {
        continue;
      }
      const double candidate_clearance = clearance(cmd, true);
      if (candidate_clearance > best_clearance) {
        best_clearance = candidate_clearance;
        out.cmd = cmd;
        out.min_clearance_m = candidate_clearance;
        out.bypass_active = true;
      }
    }
    out.blocked = !out.bypass_active;
    if (out.bypass_active) {
      parking_yielding_ = true;
      out.trajectory = {{0.0, 0.0, 0.0}, {out.cmd.vx * shift_sec, out.cmd.vy * shift_sec, 0.0}};
    }
    return out;
  }

  DwaOutput compute(
      const Twist2D& raw_desired_cmd,
      const Twist2D& current_odom_vel,
      const std::vector<ObstaclePoint2D>& obstacle_points,
      const std::vector<DynamicObstacle2D>& dynamic_obstacles,
      const ScanSectorMetrics& scan_metrics,
      const TargetGoal2D& target,
      PlannerMode mode) {
    DwaOutput out;
    out.mode_used = plannerModeName(mode);

    const Twist2D desired{
        detail::clampFinite(raw_desired_cmd.vx, cfg_.vx_min, cfg_.vx_max),
        detail::clampFinite(raw_desired_cmd.vy, -cfg_.vy_max, cfg_.vy_max),
        detail::clampFinite(raw_desired_cmd.wz, -cfg_.wz_max, cfg_.wz_max)};

    const double trans_spd = std::hypot(desired.vx, desired.vy);
    bool dyn_threat = false;
    if (mode == PlannerMode::V2_DWA && !dynamic_obstacles.empty()) {
      const bool stationary_des = (trans_spd < 1e-3);
      std::vector<DynamicObstacle2D> check_mobs;
      check_mobs.reserve(dynamic_obstacles.size());
      for (const auto& mob : dynamic_obstacles) {
        if (!mob.is_moving) continue;
        // When tracking pauses stationary (e.g. target close during occlusion), ignore
        // obstacles already walking away unless physically within 0.60 m.
        if (stationary_des &&
            (mob.x * mob.vx + mob.y * mob.vy) >= 0.0 &&
            std::hypot(mob.x, mob.y) >= 0.60) {
          continue;
        }
        check_mobs.push_back(mob);
      }
      if (!check_mobs.empty()) {
        const RolloutEval check_dyn = rolloutCandidate(desired, {}, check_mobs, target);
        dyn_threat = !check_dyn.feasible || (check_dyn.min_soft_clr < 0.22);
      }
    }
    const bool prox_threat =
        dyn_threat || (mode == PlannerMode::V2_DWA && scan_metrics.omni_min_m < 0.38);

    if (trans_spd < 1e-3 && std::abs(desired.wz) < 1e-3 && !prox_threat) {
      prev_cmd_ = Twist2D{};
      last_evasion_sign_ = 0.0;
      out.cmd = Twist2D{};
      return out;
    }

    // Pure angular command (e.g. searching or bearing alignment in place),
    // bypassed if a dynamic or close obstacle threatens the stationary/rotating robot.
    if (trans_spd < 1e-3 && !prox_threat) {
      if (scan_metrics.omni_min_m < cfg_.omni_stop_distance_m) {
        out.cmd = Twist2D{};
        out.blocked = true;
      } else {
        out.cmd = desired;
      }
      prev_cmd_ = out.cmd;
      return out;
    }

    if (mode == PlannerMode::V1_SAFETY_ZONE) {
      out = evaluateV1SafetyZone(desired, scan_metrics);
      prev_cmd_ = out.cmd;
      return out;
    }

    out = evaluateV2Dwa(desired, current_odom_vel, obstacle_points,
                        dynamic_obstacles, scan_metrics, target);
    prev_cmd_ = out.cmd;
    return out;
  }

 private:
  DwaOutput evaluateV1SafetyZone(
      const Twist2D& desired,
      const ScanSectorMetrics& m) const {
    DwaOutput out;
    out.mode_used = "v1_safety_zone";

    double relevant_min = std::numeric_limits<double>::infinity();
    if (desired.vx > 0.01) relevant_min = std::min(relevant_min, m.front_min_m);
    if (desired.vx < -0.01) relevant_min = std::min(relevant_min, m.rear_min_m);
    if (desired.vy > 0.01) relevant_min = std::min(relevant_min, m.left_min_m);
    if (desired.vy < -0.01) relevant_min = std::min(relevant_min, m.right_min_m);

    out.min_clearance_m = std::min(m.omni_min_m, relevant_min);

    if (m.omni_min_m <= cfg_.omni_stop_distance_m || relevant_min <= cfg_.stop_distance_m) {
      out.cmd.vx = 0.0;
      out.cmd.vy = 0.0;
      out.cmd.wz = (m.omni_min_m > cfg_.omni_stop_distance_m) ? desired.wz : 0.0;
      out.blocked = true;
      out.bypass_active = true;
      return out;
    }

    if (relevant_min < cfg_.slowdown_distance_m) {
      const double denom = std::max(1e-3, cfg_.slowdown_distance_m - cfg_.stop_distance_m);
      const double alpha = std::clamp((relevant_min - cfg_.stop_distance_m) / denom, 0.0, 1.0);
      const double scale = cfg_.min_slowdown_scale + (1.0 - cfg_.min_slowdown_scale) * alpha;
      out.cmd.vx = desired.vx * scale;
      out.cmd.vy = desired.vy * scale;
      out.cmd.wz = desired.wz;
      out.bypass_active = true;
      return out;
    }

    out.cmd = desired;
    return out;
  }

  struct RolloutEval {
    bool feasible{false};
    double min_hard_clr{std::numeric_limits<double>::infinity()};
    double min_soft_clr{std::numeric_limits<double>::infinity()};
    double min_static_soft_clr{std::numeric_limits<double>::infinity()};
    double start_soft_clr{std::numeric_limits<double>::infinity()};
    double end_soft_clr{std::numeric_limits<double>::infinity()};
    double min_phys_clr{std::numeric_limits<double>::infinity()};
    double min_static_phys_clr{std::numeric_limits<double>::infinity()};
    double start_phys_clr{std::numeric_limits<double>::infinity()};
    double end_phys_clr{std::numeric_limits<double>::infinity()};
    std::vector<Pose2D> poses;
  };

  Twist2D clampEllipticForDynRollout(const Twist2D& raw) const {
    double vx = std::clamp(raw.vx, cfg_.vx_min, cfg_.vx_max);
    double vy = std::clamp(raw.vy, -cfg_.vy_max, cfg_.vy_max);
    double wz = std::clamp(raw.wz, -cfg_.wz_max, cfg_.wz_max);
    const double vx_d = (vx >= 0.0) ? std::max(1e-6, cfg_.vx_max)
                                    : std::max(1e-6, std::abs(cfg_.vx_min));
    const double nx = vx / vx_d;
    const double ny = vy / std::max(1e-6, cfg_.vy_max);
    const double nz = wz / std::max(1e-6, cfg_.wz_max);
    const double r2 = nx * nx + ny * ny + 0.35 * nz * nz;
    if (r2 > 1.0) {
      const double s = 1.0 / std::sqrt(r2);
      vx *= s;
      vy *= s;
      wz *= s;
    }
    return Twist2D{vx, vy, wz};
  }

  static bool isTrackedTargetMob(
      const DynamicObstacle2D& mob,
      const TargetGoal2D& target,
      double tgt_dist,
      bool check_target_soft) {
    return check_target_soft &&
           std::hypot(mob.x - target.x, mob.y - target.y) < 0.55 &&
           std::hypot(mob.x, mob.y) >= (tgt_dist - 0.25);
  }

  RolloutEval rolloutCandidate(
      const Twist2D& cand,
      const std::vector<ObstaclePoint2D>& static_obs,
      const std::vector<DynamicObstacle2D>& dyn_obs,
      const TargetGoal2D& target,
      bool escape_mode = false) const {
    RolloutEval eval;
    const Twist2D eff = dyn_obs.empty() ? cand : clampEllipticForDynRollout(cand);
    const int steps = std::max(1, static_cast<int>(std::round(cfg_.sim_time_sec / cfg_.sim_dt_sec)));
    const double dt = cfg_.sim_time_sec / static_cast<double>(steps);
    eval.poses.reserve(static_cast<size_t>(steps) + 1);

    Pose2D p{0.0, 0.0, 0.0};
    eval.poses.push_back(p);

    const bool check_target_soft = target.has_target && target.distance_valid;
    const double tgt_dist = check_target_soft ? std::hypot(target.x, target.y) : 0.0;

    for (int k = 1; k <= steps; ++k) {
      const double c = std::cos(p.theta);
      const double s = std::sin(p.theta);
      p.x += (eff.vx * c - eff.vy * s) * dt;
      p.y += (eff.vx * s + eff.vy * c) * dt;
      p.theta = detail::wrapAngle(p.theta + eff.wz * dt);
      eval.poses.push_back(p);

      const double cn = std::cos(p.theta);
      const double sn = std::sin(p.theta);
      const double fcx = p.x + cn * cfg_.robot_front_circle_x;
      const double fcy = p.y + sn * cfg_.robot_front_circle_x;
      const double rcx = p.x + cn * cfg_.robot_rear_circle_x;
      const double rcy = p.y + sn * cfg_.robot_rear_circle_x;
      double step_soft_clr = std::numeric_limits<double>::infinity();
      double step_phys_clr = std::numeric_limits<double>::infinity();

      for (const auto& ob : static_obs) {
        const double d1 = std::hypot(ob.x - fcx, ob.y - fcy);
        const double d2 = std::hypot(ob.x - rcx, ob.y - rcy);
        const double clr = std::min(d1, d2) - cfg_.robot_circle_radius;
        eval.min_hard_clr = std::min(eval.min_hard_clr, clr);
        eval.min_phys_clr = std::min(eval.min_phys_clr, clr);
        eval.min_static_phys_clr = std::min(eval.min_static_phys_clr, clr);
        step_phys_clr = std::min(step_phys_clr, clr);
        if (!escape_mode && eval.min_hard_clr <= 0.0) {
          eval.feasible = false;
          return eval;
        }
        if (check_target_soft &&
            std::hypot(ob.x - target.x, ob.y - target.y) < cfg_.target_personal_space_m) {
          continue;
        }
        eval.min_soft_clr = std::min(eval.min_soft_clr, clr);
        eval.min_static_soft_clr = std::min(eval.min_static_soft_clr, clr);
        step_soft_clr = std::min(step_soft_clr, clr);
      }

      const double t_k = static_cast<double>(k) * dt;
      const double base_dyn_buf =
          std::min(1.0, t_k / 0.55) * cfg_.dynamic_safety_margin_m + 0.07 * t_k;
      for (const auto& mob : dyn_obs) {
        if (!mob.is_moving) continue;
        // Skip only the tracked target itself, never an obstacle crossing in front of it.
        if (isTrackedTargetMob(mob, target, tgt_dist, check_target_soft)) {
          continue;
        }
        const double mob_range = std::hypot(mob.x, mob.y);
        const bool is_receding =
            (mob_range > 0.25) &&
            ((mob.x * mob.vx + mob.y * mob.vy) > 0.02 * mob_range);
        const double dyn_buf =
            is_receding ? std::min(base_dyn_buf, 0.12) : base_dyn_buf;
        const double mx = mob.x + mob.vx * t_k;
        const double my = mob.y + mob.vy * t_k;
        const double d1 = std::hypot(mx - fcx, my - fcy);
        const double d2 = std::hypot(mx - rcx, my - rcy);
        const double min_d = std::min(d1, d2);
        const double eff_mob_r = std::max(0.24, mob.radius * 0.72);
        const double phys_r =
            std::min(cfg_.robot_circle_radius, 0.24) + eff_mob_r;
        const double phys_clr = min_d - phys_r;
        const double clr = min_d - (phys_r + dyn_buf);
        const double min_d0 = std::min(
            std::hypot(mob.x - cfg_.robot_front_circle_x, mob.y),
            std::hypot(mob.x - cfg_.robot_rear_circle_x, mob.y));
        const bool opening_early =
            (t_k <= 0.55 && phys_clr >= 0.14 && min_d >= (min_d0 - 0.02));
        if (!opening_early) {
          eval.min_hard_clr = std::min(eval.min_hard_clr, clr);
        }
        eval.min_soft_clr = std::min(eval.min_soft_clr,
                                     phys_clr - 0.10 * std::min(1.0, t_k / 0.55));
        eval.min_phys_clr = std::min(eval.min_phys_clr, phys_clr);
        step_soft_clr = std::min(step_soft_clr,
                                 phys_clr - 0.10 * std::min(1.0, t_k / 0.55));
        step_phys_clr = std::min(step_phys_clr, phys_clr);
        if (!escape_mode && !opening_early && eval.min_hard_clr <= 0.0) {
          eval.feasible = false;
          return eval;
        }
      }

      if (k == 1) {
        eval.start_soft_clr = step_soft_clr;
        eval.start_phys_clr = step_phys_clr;
      }
      if (k == steps) {
        eval.end_soft_clr = step_soft_clr;
        eval.end_phys_clr = step_phys_clr;
      }
    }

    eval.feasible = true;
    return eval;
  }

  static std::vector<double> linspace(double lo, double hi, int count, double include_val) {
    std::vector<double> vals;
    if (count <= 1 || std::abs(hi - lo) < 1e-6) {
      vals.push_back(lo);
    } else {
      vals.reserve(static_cast<size_t>(count) + 2);
      for (int i = 0; i < count; ++i) {
        vals.push_back(lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(count - 1));
      }
    }
    auto addUnique = [&](double v) {
      if (v < lo - 1e-6 || v > hi + 1e-6) return;
      for (double existing : vals) {
        if (std::abs(existing - v) < 1e-3) return;
      }
      vals.push_back(v);
    };
    addUnique(0.0);
    addUnique(include_val);
    return vals;
  }

  DwaOutput evaluateV2Dwa(
      const Twist2D& desired,
      const Twist2D& current_vel,
      const std::vector<ObstaclePoint2D>& static_obs,
      const std::vector<DynamicObstacle2D>& dyn_obs,
      const ScanSectorMetrics& scan_metrics,
      const TargetGoal2D& target) {
    DwaOutput out;
    out.mode_used = "v2_dwa";

    // Check clear pass-through first so clear tracking incurs zero unnecessary deviation;
    // do not bypass evasion on clearing_behind when a dynamic obstacle is closing nearby.
    const RolloutEval desired_eval = rolloutCandidate(desired, static_obs, dyn_obs, target);
    const double clearing_min_req = dyn_obs.empty() ? 0.18 : 0.32;
    const bool clearing_behind =
        desired_eval.min_soft_clr >= clearing_min_req &&
        std::isfinite(desired_eval.end_soft_clr) &&
        std::isfinite(desired_eval.start_soft_clr) &&
        (desired_eval.end_soft_clr > desired_eval.start_soft_clr + 0.08);
    if (desired_eval.feasible &&
        (desired_eval.min_soft_clr >= cfg_.soft_clearance_m || clearing_behind) &&
        scan_metrics.omni_min_m > 0.38) {
      out.cmd = desired;
      out.trajectory = desired_eval.poses;
      out.min_clearance_m = std::min(desired_eval.min_hard_clr, desired_eval.min_soft_clr);
      out.bypass_active = false;
      last_evasion_sign_ *= 0.5;
      if (std::abs(last_evasion_sign_) < 0.05) last_evasion_sign_ = 0.0;
      return out;
    }

    // Build dynamic window centered around current velocity (or previous command)
    const double base_vx = std::isfinite(current_vel.vx) ? current_vel.vx : prev_cmd_.vx;
    const double base_vy = std::isfinite(current_vel.vy) ? current_vel.vy : prev_cmd_.vy;
    const double base_wz = std::isfinite(current_vel.wz) ? current_vel.wz : prev_cmd_.wz;

    const double dvx = cfg_.max_accel_vx * cfg_.window_dt_sec;
    const double dvy = cfg_.max_accel_vy * cfg_.window_dt_sec;
    const double dwz = cfg_.max_accel_wz * cfg_.window_dt_sec;

    const bool actively_evading_dyn =
        !dyn_obs.empty() &&
        (!desired_eval.feasible || desired_eval.min_soft_clr < cfg_.soft_clearance_m);
    const double vx_lo = dyn_obs.empty()
                             ? std::max(cfg_.vx_min, std::min(0.0, base_vx - dvx))
                             : cfg_.vx_min;
    const double close_reverse_cap =
        (scan_metrics.omni_min_m < 0.40 && (base_vx < 0.02 || prev_cmd_.vx < -0.05))
            ? 0.02
            : cfg_.vx_max;
    const double max_track_vx =
        actively_evading_dyn ? cfg_.vx_max : std::max(0.22, desired.vx + 0.06);
    const double vx_hi =
        actively_evading_dyn
            ? std::min(close_reverse_cap, cfg_.vx_max)
            : std::min(close_reverse_cap,
                       std::min(cfg_.vx_max,
                                std::min(max_track_vx,
                                         std::max(desired.vx + 0.06, base_vx + dvx))));
    const double vy_lo = dyn_obs.empty() ? std::max(-cfg_.vy_max, base_vy - dvy) : -cfg_.vy_max;
    const double vy_hi = dyn_obs.empty() ? std::min(cfg_.vy_max, base_vy + dvy) : cfg_.vy_max;
    const double wz_lo = std::max(-cfg_.wz_max, base_wz - dwz);
    const double wz_hi = std::min(cfg_.wz_max, base_wz + dwz);

    // Local goal point G for progress & heading alignment
    double gx = 0.0;
    double gy = 0.0;
    if (target.has_target && target.distance_valid &&
        std::hypot(target.x, target.y) > 0.25 && desired.vx >= -0.02) {
      const double d = std::hypot(target.x, target.y);
      const double scale = std::min(1.0, 2.2 / d);
      gx = target.x * scale;
      gy = target.y * scale;
    } else if (target.has_target && !target.distance_valid &&
               std::isfinite(target.bearing) && desired.vx >= -0.02) {
      gx = 1.8 * std::cos(target.bearing);
      gy = 1.8 * std::sin(target.bearing);
    } else {
      const double spd = std::hypot(desired.vx, desired.vy);
      if (spd > 1e-3) {
        const double yaw_turn = 0.5 * desired.wz * cfg_.sim_time_sec;
        const double base_ang = std::atan2(desired.vy, desired.vx) + yaw_turn;
        gx = std::cos(base_ang) * 1.8;
        gy = std::sin(base_ang) * 1.8;
      }
    }
    const double start_goal_dist = std::hypot(gx, gy);

    double best_score = -std::numeric_limits<double>::infinity();
    Twist2D best_cmd{};
    RolloutEval best_eval{};
    bool any_feasible = false;
    bool any_moving_feasible = false;

    // Normal DWA uses balanced weights so early far obstacles don't force huge lateral drift
    // (preserving tracked_ratio >= 0.80), while FOV protection guards against extreme spin-out.
    const double hyst_weight =
        dyn_obs.empty() ? cfg_.w_hysteresis : 0.0;
    const double goal_weight = cfg_.w_goal_progress;
    const double soft_weight = cfg_.w_soft_clearance;

    const std::vector<double> vx_grid = linspace(vx_lo, vx_hi, cfg_.vx_samples, desired.vx);
    const std::vector<double> vy_grid = linspace(vy_lo, vy_hi, cfg_.vy_samples, desired.vy);
    const std::vector<double> wz_grid = linspace(wz_lo, wz_hi, cfg_.wz_samples, desired.wz);

    for (double vx : vx_grid) {
      for (double vy : vy_grid) {
        for (double wz : wz_grid) {
          const Twist2D cand{vx, vy, wz};
          const RolloutEval eval = rolloutCandidate(cand, static_obs, dyn_obs, target);
          if (!eval.feasible) continue;

          any_feasible = true;
          const bool is_moving = (std::hypot(vx, vy) > 0.05 || std::abs(wz) > 0.05);
          if (is_moving) any_moving_feasible = true;

          const Pose2D& end_p = eval.poses.back();
          const double end_goal_dist = std::hypot(gx - end_p.x, gy - end_p.y);
          const double progress = start_goal_dist - end_goal_dist;

          double heading_err = 0.0;
          if (target.has_target && target.distance_valid &&
              std::hypot(target.x, target.y) > 0.25) {
            const double rem_x = target.x - end_p.x;
            const double rem_y = target.y - end_p.y;
            const double goal_ang = (std::hypot(rem_x, rem_y) > 0.75)
                                        ? std::atan2(rem_y, rem_x)
                                        : std::atan2(target.y, target.x);
            heading_err = std::abs(detail::wrapAngle(goal_ang - end_p.theta));
          } else if (target.has_target && !target.distance_valid &&
                     std::isfinite(target.bearing)) {
            heading_err = std::abs(detail::wrapAngle(target.bearing - end_p.theta));
          } else if (start_goal_dist > 0.25 && desired.vx >= 0.0) {
            const double goal_ang = std::atan2(gy - end_p.y, gx - end_p.x);
            heading_err = std::abs(detail::wrapAngle(goal_ang - end_p.theta));
          }
          const double fov_thresh = dyn_obs.empty() ? 0.65 : 0.40;
          const double fov_gain = dyn_obs.empty() ? 1.2 : 1.6;
          double fov_pen =
              (target.has_target && (dyn_obs.empty() || target.distance_valid))
                  ? (fov_gain * std::max(0.0, heading_err - fov_thresh))
                  : 0.0;
          if (!dyn_obs.empty() && target.has_target && !target.distance_valid &&
              (std::hypot(desired.vx, desired.vy) > 0.02 || std::abs(desired.wz) < 0.35)) {
            const double desired_end_theta = desired.wz * cfg_.sim_time_sec;
            const double yaw_dev = std::abs(detail::wrapAngle(desired_end_theta - end_p.theta));
            fov_pen += 1.8 * std::max(0.0, yaw_dev - 0.25);
          }

          const double eff_clr = std::min(eval.min_soft_clr, cfg_.clearance_cap_m);
          double soft_pen = 0.0;
          if (eval.min_soft_clr < cfg_.soft_clearance_m) {
            const double ratio = (cfg_.soft_clearance_m - eval.min_soft_clr) /
                                 std::max(0.1, cfg_.soft_clearance_m);
            soft_pen = ratio * ratio;
          }
          double static_soft_pen = 0.0;
          const double dyn_static_thresh = std::max(cfg_.soft_clearance_m, 0.48);
          if (!dyn_obs.empty() && eval.min_static_soft_clr < dyn_static_thresh) {
            const double s_ratio = (dyn_static_thresh - eval.min_static_soft_clr) /
                                   std::max(0.1, dyn_static_thresh);
            static_soft_pen = 1.00 * s_ratio * s_ratio;
          }

          const double wz_err_w = dyn_obs.empty() ? 1.25 : 2.25;
          const double vel_err = std::hypot(vx - desired.vx, vy - desired.vy) +
                                 wz_err_w * std::abs(wz - desired.wz);
          const double smooth_pen = std::hypot(vx - prev_cmd_.vx, vy - prev_cmd_.vy) +
                                    0.4 * std::abs(wz - prev_cmd_.wz);
          const double sign_flip_pen =
              (!dyn_obs.empty() && scan_metrics.omni_min_m < 0.48 &&
               base_vx < 0.05 && (vx * prev_cmd_.vx < -0.0025))
                  ? 0.45
                  : 0.0;
          const double cand_spd = std::hypot(vx, vy);
          const double des_spd = std::hypot(desired.vx, desired.vy);
          const double stagnation_thresh = std::min(0.14, 0.5 * des_spd);
          const double stagnation_pen =
              (des_spd > 0.08 && cand_spd < stagnation_thresh) ? 1.0 : 0.0;

          // Commit bypass direction strictly by rolled-out lateral displacement (end_p.y),
          // preventing sign cancellation between lateral strafe (vy) and yaw compensation (wz).
          const double lateral_disp = std::clamp(end_p.y, -0.6, 0.6);
          const double hyst_clear_scale =
              (!dyn_obs.empty() &&
               desired.vx > 0.15 &&
               eval.min_soft_clr >= (cfg_.soft_clearance_m + 0.08) &&
               eval.min_static_soft_clr >= dyn_static_thresh &&
               (desired.vy * last_evasion_sign_ < -0.02))
                  ? 0.25
                  : 1.0;
          const double hyst_bonus = hyst_clear_scale * last_evasion_sign_ * lateral_disp;

          double crossing_tail_pen = 0.0;
          if (!dyn_obs.empty()) {
            const bool check_tgt = target.has_target && target.distance_valid;
            const double tgt_d = check_tgt ? std::hypot(target.x, target.y) : 0.0;
            for (const auto& mob : dyn_obs) {
              if (!mob.is_moving) continue;
              if (isTrackedTargetMob(mob, target, tgt_d, check_tgt)) continue;
              // For mostly lateral-crossing obstacles ahead, prefer passing behind their tail
              // and avoid turning into their forward exit half-plane.
              if (mob.x > 0.35 && mob.x < 2.20 &&
                  std::abs(mob.vy) > 0.18 && std::abs(mob.vx) < 0.15) {
                const double dot_cross = mob.y * mob.vy;
                if (dot_cross < 0.02) {
                  if (end_p.y * mob.vy > 0.0) {
                    crossing_tail_pen += 1.6 * std::min(0.45, std::abs(end_p.y));
                  }
                  if (vy * mob.vy > 0.02) {
                    crossing_tail_pen += 0.65;
                  }
                }
                if (dot_cross < 0.04) {
                  if (end_p.theta * mob.vy > 0.0) {
                    crossing_tail_pen += 1.6 * std::min(0.60, std::abs(end_p.theta));
                  }
                  if (wz * mob.vy > 0.02) {
                    crossing_tail_pen += 0.60;
                  }
                }
              }
            }
          }

          const double reverse_pen =
              (!dyn_obs.empty() && desired.vx >= -0.02 && vx < -0.02 &&
               scan_metrics.front_min_m > 0.60 &&
               scan_metrics.omni_min_m > 0.55)
                  ? (4.2 * std::abs(vx))
                  : 0.0;

          const double score =
              goal_weight * progress +
              cfg_.w_clearance * eff_clr -
              soft_weight * (soft_pen + static_soft_pen) -
              (0.75 * cfg_.w_cmd_vel) * vel_err -
              (0.45 * cfg_.w_heading) * heading_err -
              fov_pen -
              cfg_.w_smooth * smooth_pen -
              sign_flip_pen -
              cfg_.w_stagnation * stagnation_pen -
              crossing_tail_pen -
              reverse_pen +
              hyst_weight * hyst_bonus;

          if (score > best_score) {
            best_score = score;
            best_cmd = cand;
            best_eval = eval;
          }
        }
      }
    }

    if (!any_feasible || scan_metrics.omni_min_m < 0.33) {
      // Escape pass: when inflated margins block all rollouts, pick a non-colliding escape
      // maneuver that avoids safety_supervisor directional stop cones (0.46/0.56 m front/rear,
      // 0.36/0.46 m lateral) and penalizes physical penetration heavily to prevent tunneling.
      const double esc_vx_hi = std::min(
          cfg_.vx_max,
          std::min(0.22, std::max(0.0, desired.vx + 0.04)));
      const std::vector<double> esc_vx =
          linspace(cfg_.vx_min, esc_vx_hi, cfg_.vx_samples, 0.0);
      const std::vector<double> esc_vy =
          linspace(-cfg_.vy_max, cfg_.vy_max, cfg_.vy_samples, 0.0);
      const std::vector<double> esc_wz =
          linspace(-cfg_.wz_max, cfg_.wz_max, 7, desired.wz);

      bool front_corner_blocked = false;
      for (const auto& ob : static_obs) {
        if (ob.x > 0.12 && ob.x < 0.54 && std::abs(ob.y) < 0.27) {
          front_corner_blocked = true;
          break;
        }
      }
      const double esc_desired_wz =
          (scan_metrics.omni_min_m < 0.45) ? std::clamp(desired.wz, -0.25, 0.25) : desired.wz;

      double best_esc_score = -std::numeric_limits<double>::infinity();
      Twist2D esc_cmd{};
      RolloutEval esc_eval{};
      bool esc_found = false;

      auto runEscapeSearch = [&](double min_long_clr, double min_lat_clr, bool check_corner) {
        for (double vx : esc_vx) {
          if (vx > 0.02 && (scan_metrics.front_min_m < min_long_clr ||
                            (check_corner && front_corner_blocked))) {
            continue;
          }
          if (vx < -0.02 && scan_metrics.rear_min_m < min_long_clr) continue;
          for (double vy : esc_vy) {
            if (vy > 0.02 && scan_metrics.left_min_m < min_lat_clr) continue;
            if (vy < -0.02 && scan_metrics.right_min_m < min_lat_clr) continue;
            for (double wz : esc_wz) {
              const Twist2D cand{vx, vy, wz};
              const RolloutEval eval = rolloutCandidate(cand, static_obs, dyn_obs, target, true);
              const double min_p =
                  std::isfinite(eval.min_phys_clr) ? eval.min_phys_clr : scan_metrics.omni_min_m;
              const double min_sp =
                  std::isfinite(eval.min_static_phys_clr) ? eval.min_static_phys_clr : min_p;
              const double start_p =
                  std::isfinite(eval.start_phys_clr) ? eval.start_phys_clr : min_p;
              const double end_p =
                  std::isfinite(eval.end_phys_clr) ? eval.end_phys_clr : min_p;
              const double clr_gain = end_p - start_p;
              const double static_coll_pen =
                  20.0 * std::max(0.0, -min_sp) +
                  (dyn_obs.empty() ? 0.0 : 4.5 * std::max(0.0, 0.62 - min_sp));
              const double dyn_coll_pen =
                  14.0 * std::max(0.0, -min_p) + 6.0 * std::max(0.0, -start_p);
              const double smooth_pen =
                  std::hypot(vx - prev_cmd_.vx, vy - prev_cmd_.vy) +
                  0.45 * std::abs(wz - prev_cmd_.wz);
              const double esc_lat_disp =
                  eval.poses.empty() ? 0.0 : std::clamp(eval.poses.back().y, -0.6, 0.6);
              const double esc_hyst_weight = dyn_obs.empty() ? 0.85 : 0.0;
              const double esc_hyst_bonus = last_evasion_sign_ * esc_lat_disp;
              const double esc_score =
                  6.0 * std::min(min_p, 0.6) +
                  1.8 * std::min(end_p, 0.8) +
                  1.6 * clr_gain -
                  static_coll_pen -
                  dyn_coll_pen +
                  ((min_p > 0.02) ? 0.10 * std::hypot(vx, vy) : 0.0) +
                  esc_hyst_weight * esc_hyst_bonus -
                  1.20 * std::abs(wz - esc_desired_wz) -
                  0.15 * std::abs(wz) -
                  0.45 * smooth_pen;
              if (!esc_found || esc_score > best_esc_score) {
                best_esc_score = esc_score;
                esc_cmd = cand;
                esc_eval = eval;
                esc_found = true;
              }
            }
          }
        }
      };

      // Primary pass keeps clear of safety_supervisor stop cones; fallback relaxes when boxed in.
      runEscapeSearch(0.54, 0.42, true);
      if (!esc_found || (std::hypot(esc_cmd.vx, esc_cmd.vy) <= 0.02 && std::abs(esc_cmd.wz) <= 0.02)) {
        best_esc_score = -std::numeric_limits<double>::infinity();
        esc_found = false;
        runEscapeSearch(0.40, 0.30, false);
      }

      if (esc_found && (std::hypot(esc_cmd.vx, esc_cmd.vy) > 0.02 || std::abs(esc_cmd.wz) > 0.02)) {
        out.cmd = esc_cmd;
        out.trajectory = esc_eval.poses;
        out.bypass_active = true;
        out.blocked = false;
        out.min_clearance_m =
            std::isfinite(esc_eval.min_phys_clr) ? esc_eval.min_phys_clr : scan_metrics.omni_min_m;
        if (!esc_eval.poses.empty()) {
          const double esc_end_y = esc_eval.poses.back().y;
          if (std::abs(esc_end_y) > 0.05) {
            last_evasion_sign_ = (esc_end_y > 0.0) ? 1.0 : -1.0;
          }
        }
        return out;
      }

      out.cmd = Twist2D{};
      out.blocked = true;
      out.bypass_active = true;
      out.min_clearance_m = scan_metrics.omni_min_m;
      return out;
    }

    out.cmd = best_cmd;
    out.trajectory = best_eval.poses;
    out.min_clearance_m = std::min(best_eval.min_hard_clr, best_eval.min_soft_clr);
    out.blocked = !any_moving_feasible;
    out.bypass_active =
        (std::hypot(best_cmd.vx - desired.vx, best_cmd.vy - desired.vy) > 0.03) ||
        (std::abs(best_cmd.wz - desired.wz) > 0.05);

    if (out.bypass_active && !best_eval.poses.empty()) {
      const double end_y = best_eval.poses.back().y;
      if (last_evasion_sign_ == 0.0 && std::abs(end_y) > 0.05) {
        last_evasion_sign_ = (end_y > 0.0) ? 1.0 : -1.0;
      } else if (std::abs(end_y) > 0.12) {
        last_evasion_sign_ = (end_y > 0.0) ? 1.0 : -1.0;
      }
    }
    return out;
  }

  PlannerConfig cfg_;
  Twist2D prev_cmd_{};
  double last_evasion_sign_{0.0};
  bool parking_yielding_{false};
};

}  // namespace go2_navigation
