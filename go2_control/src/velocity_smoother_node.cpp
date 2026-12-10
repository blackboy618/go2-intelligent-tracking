#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>

#include "geometry_msgs/msg/twist.hpp"
#include "go2_control/velocity_smoother.hpp"
#include "go2_interfaces/msg/behavior_state.hpp"
#include "rclcpp/rclcpp.hpp"

namespace go2_control {

class VelocitySmootherNode : public rclcpp::Node {
 public:
  VelocitySmootherNode() : Node("velocity_smoother_node") {
    planning_cmd_topic_ =
        declare_parameter<std::string>("planning_cmd_topic", "/planning/cmd_vel");
    tracking_cmd_topic_ =
        declare_parameter<std::string>("tracking_cmd_topic", "/tracking/cmd_vel");
    behavior_state_topic_ =
        declare_parameter<std::string>("behavior_state_topic", "/behavior/state");
    output_topic_ = declare_parameter<std::string>("output_topic", "/control/cmd_vel");

    allow_direct_tracking_bypass_ =
        declare_parameter<bool>("allow_direct_tracking_bypass", false);
    require_behavior_state_ =
        declare_parameter<bool>("require_behavior_state", true);
    control_rate_hz_ =
        std::clamp(declare_parameter<double>("control_rate_hz", 50.0), 10.0, 200.0);
    cmd_timeout_sec_ = declare_parameter<double>("cmd_timeout_sec", 0.20);
    behavior_timeout_sec_ = declare_parameter<double>("behavior_timeout_sec", 0.60);

    VelocitySmootherConfig cfg;
    cfg.deadband_eps = declare_parameter<double>("deadband_eps", 0.005);
    cfg.vx_min = declare_parameter<double>("vx_min", -0.25);
    cfg.vx_max = declare_parameter<double>("vx_max", 0.42);
    cfg.vy_max = declare_parameter<double>("vy_max", 0.20);
    cfg.wz_max = declare_parameter<double>("wz_max", 0.75);
    cfg.rot_coupling_weight = declare_parameter<double>("rot_coupling_weight", 0.35);

    cfg.turn_arc_min_linear_ratio =
        declare_parameter<double>("turn_arc_min_linear_ratio", 0.35);
    cfg.turn_arc_gain = declare_parameter<double>("turn_arc_gain", 1.2);
    cfg.turn_arc_floor_vx = declare_parameter<double>("turn_arc_floor_vx", 0.05);

    cfg.vx_axis.max_accel = declare_parameter<double>("max_accel_vx", 1.10);
    cfg.vx_axis.max_decel = declare_parameter<double>("max_decel_vx", 1.60);
    cfg.vx_axis.max_jerk = declare_parameter<double>("max_jerk_vx", 6.00);

    cfg.vy_axis.max_accel = declare_parameter<double>("max_accel_vy", 0.80);
    cfg.vy_axis.max_decel = declare_parameter<double>("max_decel_vy", 1.20);
    cfg.vy_axis.max_jerk = declare_parameter<double>("max_jerk_vy", 4.50);

    cfg.wz_axis.max_accel = declare_parameter<double>("max_accel_wz", 1.80);
    cfg.wz_axis.max_decel = declare_parameter<double>("max_decel_wz", 2.40);
    cfg.wz_axis.max_jerk = declare_parameter<double>("max_jerk_wz", 10.00);

    cfg.accel_gain = declare_parameter<double>("accel_gain", 9.0);
    cfg.feedforward_gain = declare_parameter<double>("feedforward_gain", 0.75);
    cfg.velocity_snap_eps = declare_parameter<double>("velocity_snap_eps", 0.003);
    cfg.accel_snap_eps = declare_parameter<double>("accel_snap_eps", 0.05);

    smoother_ = std::make_unique<VelocitySmoother>(cfg);

    const auto cmd_qos = rclcpp::QoS(5).reliable().durability_volatile();
    const auto state_qos = rclcpp::QoS(10).reliable().durability_volatile();

    cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>(output_topic_, cmd_qos);

    planning_sub_ = create_subscription<geometry_msgs::msg::Twist>(
        planning_cmd_topic_, cmd_qos,
        [this](geometry_msgs::msg::Twist::ConstSharedPtr msg) { planningCallback(msg, false); });
    parking_sub_ = create_subscription<geometry_msgs::msg::Twist>(
        declare_parameter<std::string>("parking_cmd_topic", "/planning/parking_cmd_vel"), cmd_qos,
        [this](geometry_msgs::msg::Twist::ConstSharedPtr msg) { planningCallback(msg, true); });

    if (allow_direct_tracking_bypass_ && !tracking_cmd_topic_.empty() &&
        tracking_cmd_topic_ != planning_cmd_topic_) {
      tracking_sub_ = create_subscription<geometry_msgs::msg::Twist>(
          tracking_cmd_topic_, cmd_qos,
          std::bind(&VelocitySmootherNode::trackingCallback, this, std::placeholders::_1));
    }

    behavior_sub_ = create_subscription<go2_interfaces::msg::BehaviorState>(
        behavior_state_topic_, state_qos,
        std::bind(&VelocitySmootherNode::behaviorCallback, this, std::placeholders::_1));

    const auto period = std::chrono::duration<double>(1.0 / control_rate_hz_);
    timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        std::bind(&VelocitySmootherNode::controlStep, this));

    last_step_steady_ = std::chrono::steady_clock::now();

    RCLCPP_INFO(
        get_logger(),
        "velocity_smoother_node started @ %.1fHz: %s -> %s (bypass=%s, vx:[%.2f,%.2f], vy:%.2f, wz:%.2f, timeout=%.2fs)",
        control_rate_hz_, planning_cmd_topic_.c_str(), output_topic_.c_str(),
        allow_direct_tracking_bypass_ ? "true" : "false",
        cfg.vx_min, cfg.vx_max, cfg.vy_max, cfg.wz_max, cmd_timeout_sec_);
  }

 private:
  static bool isFiniteMsg(const geometry_msgs::msg::Twist& msg) {
    return std::isfinite(msg.linear.x) && std::isfinite(msg.linear.y) &&
           std::isfinite(msg.linear.z) && std::isfinite(msg.angular.x) &&
           std::isfinite(msg.angular.y) && std::isfinite(msg.angular.z);
  }

  void planningCallback(const geometry_msgs::msg::Twist::ConstSharedPtr msg, bool parking) {
    if (parking != (behavior_state_ == behavior_state::STATE_PARKED)) {
      return;
    }
    if (!isFiniteMsg(*msg)) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "Rejected non-finite Twist on %s", planning_cmd_topic_.c_str());
      return;
    }
    planning_cmd_ = Twist2D{msg->linear.x, msg->linear.y, msg->angular.z};
    last_planning_steady_ = std::chrono::steady_clock::now();
    has_planning_ = true;
  }

  void trackingCallback(const geometry_msgs::msg::Twist::ConstSharedPtr msg) {
    if (!allow_direct_tracking_bypass_) {
      return;
    }
    if (!isFiniteMsg(*msg)) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "Rejected non-finite Twist on %s", tracking_cmd_topic_.c_str());
      return;
    }
    tracking_cmd_ = Twist2D{msg->linear.x, msg->linear.y, msg->angular.z};
    last_tracking_steady_ = std::chrono::steady_clock::now();
    has_tracking_ = true;
  }

  void behaviorCallback(const go2_interfaces::msg::BehaviorState::ConstSharedPtr msg) {
    const auto now = std::chrono::steady_clock::now();
    if (msg->state != behavior_state_) {
      if (msg->state == behavior_state::STATE_PARKED) {
        parked_entry_steady_ = now;
        has_planning_ = false;
      } else if (behavior_state_ == behavior_state::STATE_PARKED) {
        // Wait for a new plan after parking relinquishes control.
        has_planning_ = false;
      }
    }
    behavior_state_ = msg->state;
    last_behavior_steady_ = now;
    has_behavior_ = true;

    if (behavior_state_ == behavior_state::STATE_ESTOP ||
        behavior_state_ == behavior_state::STATE_FAULT) {
      smoother_->reset();
      cmd_pub_->publish(geometry_msgs::msg::Twist{});
    }
  }

  void controlStep() {
    const auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - last_step_steady_).count();
    last_step_steady_ = now;
    if (dt <= 0.0 || dt > 0.25) {
      dt = 1.0 / control_rate_hz_;
    }

    SmootherSourceInput src;
    src.has_planning = has_planning_;
    src.planning_age_sec =
        has_planning_ ? std::chrono::duration<double>(now - last_planning_steady_).count()
                      : 999.0;
    src.planning_cmd = planning_cmd_;

    src.has_tracking = has_tracking_;
    src.tracking_age_sec =
        has_tracking_ ? std::chrono::duration<double>(now - last_tracking_steady_).count()
                      : 999.0;
    src.tracking_cmd = tracking_cmd_;

    src.allow_direct_tracking_bypass = allow_direct_tracking_bypass_;
    src.cmd_timeout_sec = cmd_timeout_sec_;

    src.has_behavior = has_behavior_;
    src.behavior_age_sec =
        has_behavior_ ? std::chrono::duration<double>(now - last_behavior_steady_).count()
                      : 999.0;
    src.behavior_state = behavior_state_;
    src.require_behavior_state = require_behavior_state_;
    src.behavior_timeout_sec = behavior_timeout_sec_;
    if (behavior_state_ == behavior_state::STATE_PARKED) {
      src.parked_elapsed_sec = std::chrono::duration<double>(now - parked_entry_steady_).count();
    }

    const ArbiterDecision dec = arbitrateSmootherInput(src);

    geometry_msgs::msg::Twist out_msg;
    if (dec.hard_zero_immediate) {
      smoother_->reset();
    } else {
      const SmootherStepResult res =
          smoother_->step(dec.raw_target, dt, dec.force_zero_target);
      out_msg.linear.x = res.output_cmd.vx;
      out_msg.linear.y = res.output_cmd.vy;
      out_msg.angular.z = res.output_cmd.wz;
    }
    cmd_pub_->publish(out_msg);

    if (dec.reason != last_reason_) {
      last_reason_ = dec.reason;
      RCLCPP_INFO(
          get_logger(), "Smoother arbiter state -> %s (source=%s)",
          dec.reason.c_str(), dec.active_source.c_str());
    }
  }

  std::string planning_cmd_topic_;
  std::string tracking_cmd_topic_;
  std::string behavior_state_topic_;
  std::string output_topic_;
  bool allow_direct_tracking_bypass_{false};
  bool require_behavior_state_{true};
  double control_rate_hz_{50.0};
  double cmd_timeout_sec_{0.20};
  double behavior_timeout_sec_{0.60};

  std::unique_ptr<VelocitySmoother> smoother_;
  Twist2D planning_cmd_;
  Twist2D tracking_cmd_;
  uint8_t behavior_state_{behavior_state::STATE_IDLE};
  bool has_planning_{false};
  bool has_tracking_{false};
  bool has_behavior_{false};

  std::chrono::steady_clock::time_point last_planning_steady_;
  std::chrono::steady_clock::time_point last_tracking_steady_;
  std::chrono::steady_clock::time_point last_behavior_steady_;
  std::chrono::steady_clock::time_point parked_entry_steady_;
  std::chrono::steady_clock::time_point last_step_steady_;
  std::string last_reason_;

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr planning_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr parking_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr tracking_sub_;
  rclcpp::Subscription<go2_interfaces::msg::BehaviorState>::SharedPtr behavior_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace go2_control

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<go2_control::VelocitySmootherNode>());
  rclcpp::shutdown();
  return 0;
}
