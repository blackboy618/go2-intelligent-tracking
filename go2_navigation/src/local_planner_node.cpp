#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "go2_interfaces/msg/behavior_state.hpp"
#include "go2_interfaces/msg/target_state.hpp"
#include "go2_navigation/dwa_planner.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "std_msgs/msg/string.hpp"

namespace go2_navigation {

namespace {

double quatToYaw(const geometry_msgs::msg::Quaternion& q) {
  const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
  const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  return std::atan2(siny_cosp, cosy_cosp);
}

// Lightweight JSON array parser for /fusion/obstacle_clusters {"frame_id":...,"obstacles":[{...}]}
std::vector<DynamicObstacle2D> parseObstacleClustersJson(
    const std::string& json,
    bool has_odom,
    double odom_x,
    double odom_y,
    double odom_yaw) {
  std::vector<DynamicObstacle2D> out;
  bool in_odom = (json.find("\"frame_id\":\"odom\"") != std::string::npos);
  const size_t arr_pos = json.find("\"obstacles\":[");
  if (arr_pos == std::string::npos) return out;

  auto extractDouble = [](const std::string& obj, const std::string& key, double def_val) {
    const size_t kpos = obj.find("\"" + key + "\":");
    if (kpos == std::string::npos) return def_val;
    const size_t vstart = kpos + key.size() + 3;
    try {
      return std::stod(obj.substr(vstart));
    } catch (...) {
      return def_val;
    }
  };

  size_t pos = arr_pos + 12;
  const double c = std::cos(odom_yaw);
  const double s = std::sin(odom_yaw);

  while (pos < json.size()) {
    const size_t obj_start = json.find('{', pos);
    if (obj_start == std::string::npos) break;
    const size_t obj_end = json.find('}', obj_start);
    if (obj_end == std::string::npos) break;
    const std::string obj = json.substr(obj_start, obj_end - obj_start + 1);
    pos = obj_end + 1;

    const bool is_moving = (obj.find("\"is_moving\":true") != std::string::npos);
    if (!is_moving) continue;

    double ox = extractDouble(obj, "x", 0.0);
    double oy = extractDouble(obj, "y", 0.0);
    double vx = extractDouble(obj, "vx", 0.0);
    double vy = extractDouble(obj, "vy", 0.0);
    const double rad = extractDouble(obj, "radius", 0.25);

    DynamicObstacle2D dyn;
    if (in_odom) {
      if (!has_odom) continue;
      const double dx = ox - odom_x;
      const double dy = oy - odom_y;
      dyn.x = dx * c + dy * s;
      dyn.y = -dx * s + dy * c;
      dyn.vx = vx * c + vy * s;
      dyn.vy = -vx * s + vy * c;
    } else {
      dyn.x = ox;
      dyn.y = oy;
      dyn.vx = vx;
      dyn.vy = vy;
    }
    dyn.radius = rad;
    dyn.is_moving = true;
    const double id = extractDouble(obj, "id", -1.0);
    if (id >= 0.0 && id <= std::numeric_limits<int>::max()) {
      dyn.id = static_cast<int>(id);
    }
    const double hits = extractDouble(obj, "hits", -1.0);
    if (hits >= 0.0 && hits <= std::numeric_limits<int>::max()) {
      dyn.hits = static_cast<int>(hits);
    }
    out.push_back(dyn);
  }
  return out;
}

}  // namespace

class LocalPlannerNode : public rclcpp::Node {
 public:
  LocalPlannerNode() : Node("local_planner_node") {
    tracking_cmd_topic_ =
        declare_parameter<std::string>("tracking_cmd_topic", "/tracking/cmd_vel");
    planning_cmd_topic_ =
        declare_parameter<std::string>("planning_cmd_topic", "/planning/cmd_vel");
    nav2_cmd_topic_ =
        declare_parameter<std::string>("nav2_cmd_topic", "/nav2/cmd_vel");
    scan_topic_ = declare_parameter<std::string>("scan_topic", "/scan");
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/odom");
    target_topic_ = declare_parameter<std::string>("target_topic", "/perception/target");
    behavior_topic_ = declare_parameter<std::string>("behavior_topic", "/behavior/state");
    obstacle_points_topic_ =
        declare_parameter<std::string>("obstacle_points_topic", "/fusion/obstacle_points");
    obstacle_clusters_topic_ =
        declare_parameter<std::string>("obstacle_clusters_topic", "/fusion/obstacle_clusters");
    local_plan_topic_ =
        declare_parameter<std::string>("local_plan_topic", "/navigation/local_plan");
    status_topic_ =
        declare_parameter<std::string>("status_topic", "/navigation/status");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_footprint");

    const std::string mode_str = declare_parameter<std::string>("planner_mode", "v2_dwa");
    planner_mode_ = parsePlannerMode(mode_str);
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 20.0);
    cmd_timeout_sec_ = declare_parameter<double>("cmd_timeout_sec", 0.50);
    scan_timeout_sec_ = declare_parameter<double>("scan_timeout_sec", 0.60);
    cloud_timeout_sec_ = declare_parameter<double>("cloud_timeout_sec", 0.60);
    clusters_timeout_sec_ = declare_parameter<double>("clusters_timeout_sec", 0.60);
    nav2_timeout_sec_ = declare_parameter<double>("nav2_timeout_sec", 0.50);
    require_behavior_active_ = declare_parameter<bool>("require_behavior_active", false);

    cfg_.vx_min = declare_parameter<double>("vx_min", -0.25);
    cfg_.vx_max = declare_parameter<double>("vx_max", 0.42);
    cfg_.vy_max = declare_parameter<double>("vy_max", 0.20);
    cfg_.wz_max = declare_parameter<double>("wz_max", 0.75);
    cfg_.max_accel_vx = declare_parameter<double>("max_accel_vx", 1.10);
    cfg_.max_accel_vy = declare_parameter<double>("max_accel_vy", 0.80);
    cfg_.max_accel_wz = declare_parameter<double>("max_accel_wz", 1.80);

    cfg_.scan_noise_floor_m = declare_parameter<double>("scan_noise_floor_m", 0.14);
    cfg_.stop_distance_m = declare_parameter<double>("stop_distance_m", 0.50);
    cfg_.slowdown_distance_m = declare_parameter<double>("slowdown_distance_m", 1.10);
    cfg_.omni_stop_distance_m = declare_parameter<double>("omni_stop_distance_m", 0.30);
    cfg_.min_slowdown_scale = declare_parameter<double>("min_slowdown_scale", 0.25);

    cfg_.sim_time_sec = declare_parameter<double>("sim_time_sec", 1.80);
    cfg_.sim_dt_sec = declare_parameter<double>("sim_dt_sec", 0.20);
    cfg_.window_dt_sec = declare_parameter<double>("window_dt_sec", 0.35);
    cfg_.vx_samples = declare_parameter<int>("vx_samples", 7);
    cfg_.vy_samples = declare_parameter<int>("vy_samples", 5);
    cfg_.wz_samples = declare_parameter<int>("wz_samples", 9);
    cfg_.max_obstacle_range_m = declare_parameter<double>("max_obstacle_range_m", 3.80);
    cfg_.obstacle_grid_res_m = declare_parameter<double>("obstacle_grid_res_m", 0.06);
    cfg_.robot_front_circle_x = declare_parameter<double>("robot_front_circle_x", 0.16);
    cfg_.robot_rear_circle_x = declare_parameter<double>("robot_rear_circle_x", -0.16);
    cfg_.robot_circle_radius = declare_parameter<double>("robot_circle_radius", 0.30);
    cfg_.dynamic_safety_margin_m = declare_parameter<double>("dynamic_safety_margin_m", 0.23);
    cfg_.soft_clearance_m = declare_parameter<double>("soft_clearance_m", 0.34);
    cfg_.clearance_cap_m = declare_parameter<double>("clearance_cap_m", 0.85);
    cfg_.target_personal_space_m = declare_parameter<double>("target_personal_space_m", 0.42);

    cfg_.w_cmd_vel = declare_parameter<double>("w_cmd_vel", 1.4);
    cfg_.w_goal_progress = declare_parameter<double>("w_goal_progress", 5.0);
    cfg_.w_clearance = declare_parameter<double>("w_clearance", 2.5);
    cfg_.w_soft_clearance = declare_parameter<double>("w_soft_clearance", 3.0);
    cfg_.w_heading = declare_parameter<double>("w_heading", 0.75);
    cfg_.w_smooth = declare_parameter<double>("w_smooth", 0.35);
    cfg_.w_stagnation = declare_parameter<double>("w_stagnation", 2.0);
    cfg_.w_hysteresis = declare_parameter<double>("w_hysteresis", 2.2);

    planner_.setConfig(cfg_);

    auto reliable_qos = rclcpp::QoS(10).reliable().durability_volatile();
    auto reliable_cmd = rclcpp::QoS(5).reliable().durability_volatile();

    cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>(planning_cmd_topic_, reliable_cmd);
    parking_cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>(
        declare_parameter<std::string>("parking_cmd_topic", "/planning/parking_cmd_vel"), reliable_cmd);
    plan_pub_ = create_publisher<nav_msgs::msg::Path>(local_plan_topic_, reliable_qos);
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, reliable_qos);

    tracking_sub_ = create_subscription<geometry_msgs::msg::Twist>(
        tracking_cmd_topic_, reliable_cmd,
        std::bind(&LocalPlannerNode::trackingCmdCallback, this, std::placeholders::_1));
    nav2_sub_ = create_subscription<geometry_msgs::msg::Twist>(
        nav2_cmd_topic_, reliable_cmd,
        std::bind(&LocalPlannerNode::nav2CmdCallback, this, std::placeholders::_1));
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
        scan_topic_, rclcpp::SensorDataQoS(),
        std::bind(&LocalPlannerNode::scanCallback, this, std::placeholders::_1));
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, reliable_qos,
        std::bind(&LocalPlannerNode::odomCallback, this, std::placeholders::_1));
    target_sub_ = create_subscription<go2_interfaces::msg::TargetState>(
        target_topic_, reliable_cmd,
        std::bind(&LocalPlannerNode::targetCallback, this, std::placeholders::_1));
    behavior_sub_ = create_subscription<go2_interfaces::msg::BehaviorState>(
        behavior_topic_, reliable_qos,
        std::bind(&LocalPlannerNode::behaviorCallback, this, std::placeholders::_1));
    obs_pts_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        obstacle_points_topic_, rclcpp::SensorDataQoS(),
        std::bind(&LocalPlannerNode::obstaclePointsCallback, this, std::placeholders::_1));
    clusters_sub_ = create_subscription<std_msgs::msg::String>(
        obstacle_clusters_topic_, reliable_qos,
        std::bind(&LocalPlannerNode::clustersCallback, this, std::placeholders::_1));

    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, control_rate_hz_));
    timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        std::bind(&LocalPlannerNode::controlLoop, this));

    RCLCPP_INFO(
        get_logger(),
        "local_planner_node started: mode=%s, %s -> %s (%.1f Hz)",
        plannerModeName(planner_mode_).c_str(),
        tracking_cmd_topic_.c_str(), planning_cmd_topic_.c_str(), control_rate_hz_);
  }

 private:
  static double monoSec() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void trackingCmdCallback(const geometry_msgs::msg::Twist::ConstSharedPtr msg) {
    desired_cmd_.vx = msg->linear.x;
    desired_cmd_.vy = msg->linear.y;
    desired_cmd_.wz = msg->angular.z;
    last_cmd_mono_ = monoSec();
    has_cmd_ = true;
  }

  void nav2CmdCallback(const geometry_msgs::msg::Twist::ConstSharedPtr msg) {
    nav2_cmd_.vx = msg->linear.x;
    nav2_cmd_.vy = msg->linear.y;
    nav2_cmd_.wz = msg->angular.z;
    last_nav2_mono_ = monoSec();
    has_nav2_cmd_ = true;
  }

  void scanCallback(const sensor_msgs::msg::LaserScan::ConstSharedPtr msg) {
    latest_scan_ = *msg;
    last_scan_mono_ = monoSec();
    has_scan_ = true;
  }

  void odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr msg) {
    odom_x_ = msg->pose.pose.position.x;
    odom_y_ = msg->pose.pose.position.y;
    odom_yaw_ = quatToYaw(msg->pose.pose.orientation);
    odom_vel_.vx = msg->twist.twist.linear.x;
    odom_vel_.vy = msg->twist.twist.linear.y;
    odom_vel_.wz = msg->twist.twist.angular.z;
    last_odom_mono_ = monoSec();
    has_odom_ = true;
  }

  void targetCallback(const go2_interfaces::msg::TargetState::ConstSharedPtr msg) {
    target_.has_target = (msg->tracking_status != go2_interfaces::msg::TargetState::STATUS_LOST &&
                          msg->tracking_status != go2_interfaces::msg::TargetState::STATUS_NONE);
    target_.distance_valid = msg->distance_valid;
    target_.x = msg->position_3d.x;
    target_.y = msg->position_3d.y;
    target_.bearing = msg->bearing;
    last_target_mono_ = monoSec();
  }

  void behaviorCallback(const go2_interfaces::msg::BehaviorState::ConstSharedPtr msg) {
    const auto parked = go2_interfaces::msg::BehaviorState::STATE_PARKED;
    if (behavior_state_ != msg->state && (behavior_state_ == parked || msg->state == parked)) {
      parking_obstacles_.clear();
      planner_.resetState();
    }
    behavior_state_ = msg->state;
    last_behavior_mono_ = monoSec();
    has_behavior_ = true;
  }

  void obstaclePointsCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    if (msg->data.empty()) {
      cloud_obs_pts_.clear();
      has_cloud_obs_ = false;
      return;
    }
    std::vector<ObstaclePoint2D> pts;
    pts.reserve(static_cast<size_t>(msg->width) * msg->height);
    try {
      sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
      for (; ix != ix.end(); ++ix, ++iy, ++iz) {
        if (!std::isfinite(*ix) || !std::isfinite(*iy) || !std::isfinite(*iz)) continue;
        if (*iz < 0.06f || *iz > 1.10f) continue;
        pts.push_back(ObstaclePoint2D{static_cast<double>(*ix), static_cast<double>(*iy)});
      }
      cloud_obs_pts_ = std::move(pts);
      last_cloud_mono_ = monoSec();
      has_cloud_obs_ = true;
    } catch (const std::exception&) {
    }
  }

  void clustersCallback(const std_msgs::msg::String::ConstSharedPtr msg) {
    latest_clusters_json_ = msg->data;
    last_clusters_mono_ = monoSec();
    has_clusters_ = true;
    // Keep the parked prediction in odom across updates so moving the robot
    // does not move a remembered obstacle in the opposite direction.
    if (behavior_state_ == go2_interfaces::msg::BehaviorState::STATE_PARKED &&
        msg->data.find("\"frame_id\":\"odom\"") != std::string::npos) {
      parking_obstacles_.update(
          parseObstacleClustersJson(msg->data, true, 0.0, 0.0, 0.0), this->now().seconds());
    }
  }

  void controlLoop() {
    const double now_m = monoSec();
    const bool parked = has_behavior_ &&
        behavior_state_ == go2_interfaces::msg::BehaviorState::STATE_PARKED;
    const bool parking = parked && planner_mode_ == PlannerMode::V2_DWA &&
        (now_m - last_behavior_mono_) <= 0.60;

    // Check behavior state gating
    bool behavior_allows = true;
    if (has_behavior_) {
      const uint8_t s = behavior_state_;
      behavior_allows =
          (s == go2_interfaces::msg::BehaviorState::STATE_TRACKING ||
           s == go2_interfaces::msg::BehaviorState::STATE_OCCLUDED_PREDICT ||
           s == go2_interfaces::msg::BehaviorState::STATE_SEARCHING || parking);
    } else if (require_behavior_active_) {
      behavior_allows = false;
    }

    if (!behavior_allows) {
      planner_.resetState();
      publishZeroAndStatus("behavior_inactive", std::numeric_limits<double>::infinity(), false);
      return;
    }

    // Gather fresh scan & obstacle points
    ScanSectorMetrics scan_metrics;
    std::vector<float> scan_ranges;
    double angle_min = -3.14159265358979323846;
    double angle_inc = 0.0;
    double range_min = 0.15;
    double range_max = 15.0;
    if (has_scan_ && (now_m - last_scan_mono_) <= scan_timeout_sec_) {
      scan_ranges = latest_scan_.ranges;
      angle_min = latest_scan_.angle_min;
      angle_inc = latest_scan_.angle_increment;
      range_min = latest_scan_.range_min;
      range_max = latest_scan_.range_max;
      scan_metrics = computeScanSectorMetrics(
          scan_ranges, angle_min, angle_inc, range_min, range_max, cfg_);
    }

    // V3 Nav2 MPPI passthrough when active and fresh
    if (planner_mode_ == PlannerMode::V3_MPPI_NAV2 &&
        has_nav2_cmd_ && (now_m - last_nav2_mono_) <= nav2_timeout_sec_) {
      // Still guard against immediate omni collision via V1 check
      const Twist2D nav2_clamped{
          detail::clampFinite(nav2_cmd_.vx, cfg_.vx_min, cfg_.vx_max),
          detail::clampFinite(nav2_cmd_.vy, -cfg_.vy_max, cfg_.vy_max),
          detail::clampFinite(nav2_cmd_.wz, -cfg_.wz_max, cfg_.wz_max)};
      if (scan_metrics.omni_min_m <= cfg_.omni_stop_distance_m) {
        publishCmd(Twist2D{}, "v3_mppi_nav2", scan_metrics.omni_min_m, true, {});
      } else {
        publishCmd(nav2_clamped, "v3_mppi_nav2", scan_metrics.omni_min_m, false, {});
      }
      return;
    }

    // Check tracking command freshness
    if (!parking && (!has_cmd_ || (now_m - last_cmd_mono_) > cmd_timeout_sec_)) {
      planner_.resetState();
      publishZeroAndStatus("cmd_timeout", scan_metrics.omni_min_m, false);
      return;
    }

    const std::vector<ObstaclePoint2D>& extra_pts =
        (has_cloud_obs_ && (now_m - last_cloud_mono_) <= cloud_timeout_sec_)
            ? cloud_obs_pts_
            : empty_pts_;

    const std::vector<ObstaclePoint2D> static_obs = buildLocalObstaclePoints(
        scan_ranges, angle_min, angle_inc, range_min, range_max, extra_pts, cfg_);

    if (parking) {
      if (scan_ranges.empty() || !has_odom_ || (now_m - last_odom_mono_) > 0.60) {
        publishCmd(Twist2D{}, "parking_sensor_unavailable", scan_metrics.omni_min_m, false, {}, true);
        return;
      }
      auto risks = parking_obstacles_.predict(this->now().seconds());
      const double c = std::cos(odom_yaw_);
      const double s = std::sin(odom_yaw_);
      for (auto& risk : risks) {
        const double dx = risk.x - odom_x_;
        const double dy = risk.y - odom_y_;
        const double vx = risk.vx;
        risk.x = c * dx + s * dy;
        risk.y = -s * dx + c * dy;
        risk.vx = c * vx + s * risk.vy;
        risk.vy = -s * vx + c * risk.vy;
      }
      const auto out = planner_.computeParking(static_obs, risks, scan_metrics);
      publishCmd(out.cmd, out.mode_used, out.min_clearance_m, out.bypass_active, out.trajectory, true);
      return;
    }

    std::vector<DynamicObstacle2D> dyn_obs;
    if (has_clusters_ && (now_m - last_clusters_mono_) <= clusters_timeout_sec_) {
      dyn_obs = parseObstacleClustersJson(
          latest_clusters_json_, has_odom_, odom_x_, odom_y_, odom_yaw_);
    }

    const TargetGoal2D active_target =
        ((now_m - last_target_mono_) <= 0.60) ? target_ : TargetGoal2D{};

    const Twist2D curr_vel =
        (has_odom_ && (now_m - last_odom_mono_) <= 0.60)
            ? odom_vel_
            : Twist2D{std::numeric_limits<double>::quiet_NaN(),
                      std::numeric_limits<double>::quiet_NaN(),
                      std::numeric_limits<double>::quiet_NaN()};

    const PlannerMode active_mode =
        (planner_mode_ == PlannerMode::V3_MPPI_NAV2) ? PlannerMode::V2_DWA : planner_mode_;

    const DwaOutput out = planner_.compute(
        desired_cmd_, curr_vel, static_obs, dyn_obs, scan_metrics, active_target, active_mode);

    publishCmd(out.cmd, out.mode_used, out.min_clearance_m, out.bypass_active, out.trajectory);
  }

  void publishZeroAndStatus(const std::string& reason, double clearance, bool bypass) {
    publishCmd(Twist2D{}, reason, clearance, bypass, {});
  }

  void publishCmd(
      const Twist2D& cmd,
      const std::string& mode_label,
      double min_clearance,
      bool bypass_active,
      const std::vector<Pose2D>& traj,
      bool parking = false) {
    geometry_msgs::msg::Twist tw;
    tw.linear.x = detail::clampFinite(cmd.vx, cfg_.vx_min, cfg_.vx_max);
    tw.linear.y = detail::clampFinite(cmd.vy, -cfg_.vy_max, cfg_.vy_max);
    tw.angular.z = detail::clampFinite(cmd.wz, -cfg_.wz_max, cfg_.wz_max);
    (parking ? parking_cmd_pub_ : cmd_pub_)->publish(tw);

    nav_msgs::msg::Path path;
    path.header.stamp = this->now();
    path.header.frame_id = base_frame_;
    path.poses.reserve(traj.size());
    for (const auto& p : traj) {
      geometry_msgs::msg::PoseStamped ps;
      ps.header = path.header;
      ps.pose.position.x = p.x;
      ps.pose.position.y = p.y;
      ps.pose.orientation.z = std::sin(0.5 * p.theta);
      ps.pose.orientation.w = std::cos(0.5 * p.theta);
      path.poses.push_back(ps);
    }
    plan_pub_->publish(path);

    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"mode\":\"" << mode_label << "\","
       << "\"vx\":" << tw.linear.x << ","
       << "\"vy\":" << tw.linear.y << ","
       << "\"wz\":" << tw.angular.z << ","
       << "\"bypass_active\":" << (bypass_active ? "true" : "false") << ","
       << "\"min_clearance_m\":" << (std::isfinite(min_clearance) ? min_clearance : 99.9)
       << "}";
    std_msgs::msg::String st;
    st.data = os.str();
    status_pub_->publish(st);
  }

  std::string tracking_cmd_topic_;
  std::string planning_cmd_topic_;
  std::string nav2_cmd_topic_;
  std::string scan_topic_;
  std::string odom_topic_;
  std::string target_topic_;
  std::string behavior_topic_;
  std::string obstacle_points_topic_;
  std::string obstacle_clusters_topic_;
  std::string local_plan_topic_;
  std::string status_topic_;
  std::string base_frame_;

  PlannerMode planner_mode_{PlannerMode::V2_DWA};
  double control_rate_hz_{20.0};
  double cmd_timeout_sec_{0.50};
  double scan_timeout_sec_{0.60};
  double cloud_timeout_sec_{0.60};
  double clusters_timeout_sec_{0.60};
  double nav2_timeout_sec_{0.50};
  bool require_behavior_active_{false};

  PlannerConfig cfg_;
  DwaLocalPlanner planner_;

  Twist2D desired_cmd_{};
  double last_cmd_mono_{0.0};
  bool has_cmd_{false};

  Twist2D nav2_cmd_{};
  double last_nav2_mono_{0.0};
  bool has_nav2_cmd_{false};

  sensor_msgs::msg::LaserScan latest_scan_;
  double last_scan_mono_{0.0};
  bool has_scan_{false};

  double odom_x_{0.0};
  double odom_y_{0.0};
  double odom_yaw_{0.0};
  Twist2D odom_vel_{};
  double last_odom_mono_{0.0};
  bool has_odom_{false};

  TargetGoal2D target_{};
  double last_target_mono_{0.0};
  double last_behavior_mono_{0.0};

  uint8_t behavior_state_{0};
  bool has_behavior_{false};
  ParkingObstacleMemory parking_obstacles_;

  std::vector<ObstaclePoint2D> cloud_obs_pts_;
  std::vector<ObstaclePoint2D> empty_pts_;
  double last_cloud_mono_{0.0};
  bool has_cloud_obs_{false};

  std::string latest_clusters_json_;
  double last_clusters_mono_{0.0};
  bool has_clusters_{false};

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr parking_cmd_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr plan_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;

  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr tracking_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr nav2_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<go2_interfaces::msg::TargetState>::SharedPtr target_sub_;
  rclcpp::Subscription<go2_interfaces::msg::BehaviorState>::SharedPtr behavior_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr obs_pts_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr clusters_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace go2_navigation

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<go2_navigation::LocalPlannerNode>());
  rclcpp::shutdown();
  return 0;
}
