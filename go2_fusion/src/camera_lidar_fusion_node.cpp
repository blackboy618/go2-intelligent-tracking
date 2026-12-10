#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "go2_fusion/camera_lidar_fusion.hpp"
#include "go2_fusion/point_cloud_layout.hpp"
#include "go2_fusion/kalman_tracker.hpp"
#include "go2_interfaces/msg/behavior_state.hpp"
#include "go2_interfaces/msg/target_array.hpp"
#include "go2_interfaces/msg/target_state.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "tf2/exceptions.h"
#include "tf2/time.h"
#include "tf2_eigen/tf2_eigen.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

namespace go2_fusion {

namespace {

RigidTransform3D toRigidTransform(const geometry_msgs::msg::TransformStamped& tf_msg) {
  const Eigen::Isometry3d iso = tf2::transformToEigen(tf_msg.transform);
  RigidTransform3D out;
  out.R = iso.rotation();
  out.t = iso.translation();
  return out;
}

double quatToYaw(const geometry_msgs::msg::Quaternion& q) {
  const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
  const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  return std::atan2(siny_cosp, cosy_cosp);
}

}  // namespace

class CameraLidarFusionNode : public rclcpp::Node {
 public:
  CameraLidarFusionNode() : Node("camera_lidar_fusion_node") {
    detections_topic_ =
        declare_parameter<std::string>("detections_topic", "/perception/detections");
    camera_info_topic_ =
        declare_parameter<std::string>("camera_info_topic", "/camera/camera_info");
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/lidar/points");
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/odom");
    behavior_topic_ = declare_parameter<std::string>("behavior_topic", "/behavior/state");
    target_topic_ = declare_parameter<std::string>("target_topic", "/perception/target");
    fused_detections_topic_ =
        declare_parameter<std::string>("fused_detections_topic", "/fusion/fused_detections");
    markers_topic_ =
        declare_parameter<std::string>("markers_topic", "/fusion/projected_markers");

    base_frame_ = declare_parameter<std::string>("base_frame", "base_footprint");
    default_camera_frame_ =
        declare_parameter<std::string>("default_camera_frame", "camera_optical_frame");
    default_lidar_frame_ =
        declare_parameter<std::string>("default_lidar_frame", "utlidar_lidar");
    preferred_class_ = declare_parameter<std::string>("preferred_class", "person");

    max_sync_dt_sec_ = declare_parameter<double>("max_sync_dt_sec", 0.15);
    cloud_buffer_size_ = declare_parameter<int>("cloud_buffer_size", 20);
    tf_timeout_sec_ = declare_parameter<double>("tf_timeout_sec", 0.02);
    filter_in_odom_frame_ = declare_parameter<bool>("filter_in_odom_frame", true);
    odom_timeout_sec_ = declare_parameter<double>("odom_timeout_sec", 0.50);
    publish_markers_ = declare_parameter<bool>("publish_markers", true);
    marker_lifetime_sec_ = declare_parameter<double>("marker_lifetime_sec", 0.25);

    fusion_cfg_.min_cam_depth_m = declare_parameter<double>("min_cam_depth_m", 0.25);
    fusion_cfg_.max_cam_depth_m = declare_parameter<double>("max_cam_depth_m", 15.0);
    fusion_cfg_.min_target_z_m = declare_parameter<double>("min_target_z_m", 0.08);
    fusion_cfg_.max_target_z_m = declare_parameter<double>("max_target_z_m", 2.20);
    fusion_cfg_.roi_width_ratio = declare_parameter<double>("roi_width_ratio", 0.60);
    fusion_cfg_.roi_height_ratio = declare_parameter<double>("roi_height_ratio", 0.70);
    fusion_cfg_.roi_vertical_bias = declare_parameter<double>("roi_vertical_bias", -0.04);
    fusion_cfg_.min_roi_px = declare_parameter<double>("min_roi_px", 8.0);
    fusion_cfg_.min_roi_points = declare_parameter<int>("min_roi_points", 2);
    fusion_cfg_.depth_cluster_gap_m = declare_parameter<double>("depth_cluster_gap_m", 0.45);
    fusion_cfg_.min_cluster_points = declare_parameter<int>("min_cluster_points", 2);
    fusion_cfg_.mad_scale_thresh = declare_parameter<double>("mad_scale_thresh", 2.5);
    fusion_cfg_.min_mad_m = declare_parameter<double>("min_mad_m", 0.08);
    fusion_cfg_.prior_depth_gate_m = declare_parameter<double>("prior_depth_gate_m", 0.55);
    fusion_cfg_.sibling_mask_margin_px = declare_parameter<double>("sibling_mask_margin_px", 4.0);
    kalman_prior_max_age_sec_ = declare_parameter<double>("kalman_prior_max_age_sec", 4.50);

    kalman_cfg_.process_noise_acc = declare_parameter<double>("kalman_process_noise_acc", 1.5);
    kalman_cfg_.meas_noise_pos = declare_parameter<double>("kalman_meas_noise_pos", 0.08);
    kalman_cfg_.init_pos_var = declare_parameter<double>("kalman_init_pos_var", 0.25);
    kalman_cfg_.init_vel_var = declare_parameter<double>("kalman_init_vel_var", 1.00);
    kalman_cfg_.max_speed_mps = declare_parameter<double>("kalman_max_speed_mps", 4.0);
    kalman_cfg_.bridge_max_sec = declare_parameter<double>("kalman_bridge_max_sec", 0.40);
    kalman_cfg_.bridge_max_pos_var = declare_parameter<double>("kalman_bridge_max_pos_var", 0.30);
    kalman_cfg_.mahalanobis_gate_sq = declare_parameter<double>("kalman_mahalanobis_gate_sq", 9.0);
    kalman_cfg_.reanchor_reject_count = declare_parameter<int>("kalman_reanchor_reject_count", 15);
    kalman_cfg_.reanchor_min_age_sec = declare_parameter<double>("kalman_reanchor_min_age_sec", 1.80);
    kalman_cfg_.track_expire_sec = declare_parameter<double>("kalman_track_expire_sec", 8.0);
    kalman_bank_.updateConfig(kalman_cfg_);

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    auto reliable_qos = rclcpp::QoS(10).reliable().durability_volatile();
    auto reliable_depth5 = rclcpp::QoS(5).reliable().durability_volatile();

    target_pub_ =
        create_publisher<go2_interfaces::msg::TargetState>(target_topic_, reliable_depth5);
    fused_array_pub_ = create_publisher<go2_interfaces::msg::TargetArray>(
        fused_detections_topic_, reliable_depth5);
    markers_pub_ =
        create_publisher<visualization_msgs::msg::MarkerArray>(markers_topic_, reliable_qos);

    cam_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        camera_info_topic_, rclcpp::SensorDataQoS(),
        std::bind(&CameraLidarFusionNode::cameraInfoCallback, this, std::placeholders::_1));
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, rclcpp::SensorDataQoS(),
        std::bind(&CameraLidarFusionNode::cloudCallback, this, std::placeholders::_1));
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, reliable_qos,
        std::bind(&CameraLidarFusionNode::odomCallback, this, std::placeholders::_1));
    behavior_sub_ = create_subscription<go2_interfaces::msg::BehaviorState>(
        behavior_topic_, reliable_qos,
        std::bind(&CameraLidarFusionNode::behaviorCallback, this, std::placeholders::_1));
    detections_sub_ = create_subscription<go2_interfaces::msg::TargetArray>(
        detections_topic_, reliable_depth5,
        std::bind(&CameraLidarFusionNode::detectionsCallback, this, std::placeholders::_1));

    RCLCPP_INFO(
        get_logger(),
        "camera_lidar_fusion_node started: detections=%s, lidar=%s, cam_info=%s -> %s",
        detections_topic_.c_str(), cloud_topic_.c_str(),
        camera_info_topic_.c_str(), target_topic_.c_str());
  }

 private:
  struct CachedCloud {
    double stamp_sec{0.0};
    builtin_interfaces::msg::Time raw_stamp;
    std::string frame_id;
    std::vector<Point3f> points;
  };

  void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {
    CameraIntrinsics k;
    k.fx = msg->k[0];
    k.fy = msg->k[4];
    k.cx = msg->k[2];
    k.cy = msg->k[5];
    k.width = static_cast<int>(msg->width);
    k.height = static_cast<int>(msg->height);
    if (k.isValid()) {
      cam_intrinsics_ = k;
      camera_frame_ = msg->header.frame_id.empty() ? default_camera_frame_ : msg->header.frame_id;
      has_cam_info_ = true;
    }
  }

  void odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr msg) {
    odom_x_ = msg->pose.pose.position.x;
    odom_y_ = msg->pose.pose.position.y;
    odom_yaw_ = quatToYaw(msg->pose.pose.orientation);
    last_odom_wall_sec_ = this->now().seconds();
    has_odom_ = true;
  }

  void behaviorCallback(const go2_interfaces::msg::BehaviorState::ConstSharedPtr msg) {
    locked_target_id_ = msg->locked_target_id;
    has_behavior_ = true;
  }

  void cloudCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    if (!hasPackedXyz(*msg)) {
      return;
    }
    CachedCloud entry;
    const double msg_sec = rclcpp::Time(msg->header.stamp).seconds();
    entry.stamp_sec = (msg_sec > 0.0) ? msg_sec : this->now().seconds();
    entry.raw_stamp = msg->header.stamp;
    entry.frame_id = msg->header.frame_id.empty() ? default_lidar_frame_ : msg->header.frame_id;
    entry.points.reserve(static_cast<size_t>(msg->width) * msg->height);

    try {
      sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
      for (; ix != ix.end(); ++ix, ++iy, ++iz) {
        if (std::isfinite(*ix) && std::isfinite(*iy) && std::isfinite(*iz)) {
          entry.points.push_back(Point3f{*ix, *iy, *iz});
        }
      }
    } catch (const std::exception& ex) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Failed reading PointCloud2 fields: %s", ex.what());
      return;
    }

    cloud_buffer_.push_back(std::move(entry));
    while (static_cast<int>(cloud_buffer_.size()) > std::max(1, cloud_buffer_size_)) {
      cloud_buffer_.pop_front();
    }
  }

  bool lookupTransformWithFallback(
      const std::string& target,
      const std::string& source,
      const builtin_interfaces::msg::Time& stamp,
      RigidTransform3D& out_tf) {
    if (target == source) {
      out_tf = RigidTransform3D{};
      return true;
    }
    try {
      geometry_msgs::msg::TransformStamped tf_msg;
      const rclcpp::Time t(stamp);
      if (t.nanoseconds() > 0 &&
          tf_buffer_->canTransform(
              target, source, t, tf2::durationFromSec(tf_timeout_sec_))) {
        tf_msg = tf_buffer_->lookupTransform(target, source, t);
      } else {
        tf_msg = tf_buffer_->lookupTransform(target, source, tf2::TimePointZero);
      }
      out_tf = toRigidTransform(tf_msg);
      return true;
    } catch (const tf2::TransformException&) {
      return false;
    }
  }

  const CachedCloud* findClosestCloud(double target_stamp_sec, double& out_dt) const {
    if (cloud_buffer_.empty()) return nullptr;
    const CachedCloud* best = nullptr;
    double best_abs_dt = std::numeric_limits<double>::infinity();
    for (const auto& c : cloud_buffer_) {
      const double dt = std::abs(c.stamp_sec - target_stamp_sec);
      if (dt < best_abs_dt) {
        best_abs_dt = dt;
        best = &c;
      }
    }
    out_dt = best_abs_dt;
    return (best != nullptr && best_abs_dt <= max_sync_dt_sec_) ? best : nullptr;
  }

  bool useOdomFilter(double now_sec) const {
    return filter_in_odom_frame_ && has_odom_ &&
           std::abs(now_sec - last_odom_wall_sec_) <= odom_timeout_sec_;
  }

  void detectionsCallback(const go2_interfaces::msg::TargetArray::ConstSharedPtr msg) {
    const double det_stamp_sec = rclcpp::Time(msg->header.stamp).seconds();
    const double now_sec = (det_stamp_sec > 0.0) ? det_stamp_sec : this->now().seconds();
    const double wall_now = this->now().seconds();
    const bool odom_active = useOdomFilter(wall_now);

    kalman_bank_.pruneStale(now_sec);

    // 1. Lookup camera->base transform for visual bearing fallback
    RigidTransform3D T_base_cam;
    bool has_base_cam_tf = false;
    if (has_cam_info_) {
      has_base_cam_tf = lookupTransformWithFallback(
          base_frame_, camera_frame_, msg->header.stamp, T_base_cam);
    }

    // 2. Match synchronized LiDAR cloud & project into camera plane via TF2
    std::vector<ProjectedLidarPoint> projected_pts;
    bool lidar_synced = false;
    double sync_dt = 0.0;
    const CachedCloud* sync_cloud = findClosestCloud(now_sec, sync_dt);
    if (has_cam_info_ && sync_cloud != nullptr) {
      RigidTransform3D T_cam_lidar, T_base_lidar;
      const bool ok_cam = lookupTransformWithFallback(
          camera_frame_, sync_cloud->frame_id, sync_cloud->raw_stamp, T_cam_lidar);
      const bool ok_base = lookupTransformWithFallback(
          base_frame_, sync_cloud->frame_id, sync_cloud->raw_stamp, T_base_lidar);
      if (ok_cam && ok_base) {
        projected_pts = projectLidarToCamera(
            sync_cloud->points, T_cam_lidar, T_base_lidar, cam_intrinsics_, fusion_cfg_);
        lidar_synced = true;
      } else {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "TF lookup failed for %s -> (%s, %s)",
            sync_cloud->frame_id.c_str(), camera_frame_.c_str(), base_frame_.c_str());
      }
    }

    // 3. Fuse every detection in TargetArray
    go2_interfaces::msg::TargetArray fused_array;
    fused_array.header.stamp = msg->header.stamp;
    fused_array.header.frame_id = base_frame_;
    fused_array.targets.reserve(msg->targets.size());

    std::vector<DetectionCandidate> candidates;
    candidates.reserve(msg->targets.size());

    std::vector<Eigen::Vector3d> primary_inliers;
    int primary_id = -1;

    for (size_t det_idx = 0; det_idx < msg->targets.size(); ++det_idx) {
      const auto& det = msg->targets[det_idx];
      go2_interfaces::msg::TargetState out = det;
      out.header.stamp = msg->header.stamp;
      out.header.frame_id = base_frame_;

      const float cx_px = (det.center_x > 0.0f || det.center_y > 0.0f)
                              ? det.center_x
                              : 0.5f * (det.bbox[0] + det.bbox[2]);
      const float cy_px = (det.center_x > 0.0f || det.center_y > 0.0f)
                              ? det.center_y
                              : 0.5f * (det.bbox[1] + det.bbox[3]);
      out.center_x = cx_px;
      out.center_y = cy_px;

      // Visual bearing fallback in base_footprint
      double visual_bearing = static_cast<double>(det.bearing);
      if (has_cam_info_) {
        visual_bearing = computeVisualBearing(
            cx_px, cy_px, cam_intrinsics_, T_base_cam, has_base_cam_tf);
      } else if (!std::isfinite(visual_bearing)) {
        visual_bearing = 0.0;
      }

      auto& kf = kalman_bank_.getOrCreate(det.target_id);
      const bool prev_odom_flag = track_in_odom_[det.target_id];
      if (kf.initialized() && prev_odom_flag != odom_active) {
        kf.reset();
      }
      track_in_odom_[det.target_id] = odom_active;

      PriorTargetState prior;
      double kf_bearing = visual_bearing;
      if (kf.initialized() && kf.measCount() >= 2 &&
          (now_sec - kf.lastMeasSec()) <= kalman_prior_max_age_sec_) {
        kf.predictTo(now_sec);
        const KalmanState2D pst = kf.state(now_sec);
        double px = pst.x;
        double py = pst.y;
        if (odom_active) {
          const double c = std::cos(odom_yaw_);
          const double s = std::sin(odom_yaw_);
          const double dx = pst.x - odom_x_;
          const double dy = pst.y - odom_y_;
          px = dx * c + dy * s;
          py = -dx * s + dy * c;
        }
        prior.has_prior = true;
        prior.range_xy = std::hypot(px, py);
        prior.max_gate_m = fusion_cfg_.prior_depth_gate_m +
                           0.25 * std::max(0.0, now_sec - kf.lastMeasSec());
        if (prior.range_xy > 1e-3) {
          kf_bearing = std::atan2(py, px);
        }
      }

      std::vector<std::array<float, 4>> sibling_bboxes;
      if (msg->targets.size() > 1) {
        sibling_bboxes.reserve(msg->targets.size() - 1);
        for (size_t j = 0; j < msg->targets.size(); ++j) {
          if (j != det_idx) {
            sibling_bboxes.push_back(msg->targets[j].bbox);
          }
        }
      }

      TargetFusionMatch match;
      if (lidar_synced) {
        match = associateProjectedPointsToTarget(
            projected_pts, det.bbox, cam_intrinsics_, fusion_cfg_, sibling_bboxes, prior);
      }

      bool kalman_accepted = false;
      if (match.matched) {
        double meas_x = match.position_base.x();
        double meas_y = match.position_base.y();
        const double meas_z = match.position_base.z();
        if (odom_active) {
          const double c = std::cos(odom_yaw_);
          const double s = std::sin(odom_yaw_);
          const double ox = odom_x_ + meas_x * c - meas_y * s;
          const double oy = odom_y_ + meas_x * s + meas_y * c;
          meas_x = ox;
          meas_y = oy;
        }
        kalman_accepted = kf.update(meas_x, meas_y, meas_z, now_sec);
      } else if (kf.initialized()) {
        kf.predictTo(now_sec);
      }

      if (kalman_accepted || kf.canBridgeMiss(now_sec)) {
        const KalmanState2D st = kf.state(now_sec);
        double bx = st.x;
        double by = st.y;
        double bvx = st.vx;
        double bvy = st.vy;
        if (odom_active) {
          const double c = std::cos(odom_yaw_);
          const double s = std::sin(odom_yaw_);
          const double dx = st.x - odom_x_;
          const double dy = st.y - odom_y_;
          bx = dx * c + dy * s;
          by = -dx * s + dy * c;
          bvx = st.vx * c + st.vy * s;
          bvy = -st.vx * s + st.vy * c;
        }

        out.position_3d.x = bx;
        out.position_3d.y = by;
        out.position_3d.z = st.z;
        out.velocity.x = bvx;
        out.velocity.y = bvy;
        out.velocity.z = 0.0;
        out.distance = static_cast<float>(std::hypot(bx, by));
        out.bearing = static_cast<float>(std::atan2(by, bx));
        out.distance_valid = std::isfinite(out.distance) && out.distance > 1e-3f;
        out.tracking_status = go2_interfaces::msg::TargetState::STATUS_TRACKING;
      } else {
        // Stage 4.1 Fallback Safety Rule: never fabricate unverified distance!
        const bool fg_occluded =
            prior.has_prior &&
            ((match.matched && !kalman_accepted) ||
             (!match.matched &&
              static_cast<int>(match.roi_point_count) >= std::max(1, fusion_cfg_.min_roi_points)));
        out.distance_valid = false;
        out.distance = 0.0f;
        out.bearing = static_cast<float>(fg_occluded ? kf_bearing : visual_bearing);
        out.position_3d.x = 0.0;
        out.position_3d.y = 0.0;
        out.position_3d.z = 0.0;
        out.velocity.x = 0.0;
        out.velocity.y = 0.0;
        out.velocity.z = 0.0;
        if (out.tracking_status == go2_interfaces::msg::TargetState::STATUS_NONE) {
          out.tracking_status = go2_interfaces::msg::TargetState::STATUS_TRACKING;
        }
      }

      fused_array.targets.push_back(out);

      DetectionCandidate cand;
      cand.target_id = out.target_id;
      cand.class_name = out.class_name;
      cand.confidence = out.confidence;
      cand.reid_similarity = out.reid_similarity;
      cand.bbox = out.bbox;
      cand.center_x = out.center_x;
      cand.center_y = out.center_y;
      candidates.push_back(cand);

      if (match.matched) {
        if (locked_target_id_ > 0 && out.target_id == locked_target_id_) {
          primary_inliers = match.inlier_points_base;
          primary_id = out.target_id;
        } else if (locked_target_id_ <= 0 && primary_inliers.empty()) {
          primary_inliers = match.inlier_points_base;
          primary_id = out.target_id;
        }
      }
    }

    fused_array_pub_->publish(fused_array);

    // 4. Select and publish primary /perception/target
    const int active_lock = has_behavior_ ? locked_target_id_ : -1;
    const int primary_idx = selectPrimaryCandidateIndex(candidates, active_lock, preferred_class_);

    go2_interfaces::msg::TargetState primary_msg;
    if (primary_idx >= 0) {
      primary_msg = fused_array.targets[static_cast<size_t>(primary_idx)];
      if (primary_msg.target_id != primary_id) {
        primary_inliers.clear();
      }
    } else {
      primary_msg.header.stamp = msg->header.stamp;
      primary_msg.header.frame_id = base_frame_;
      primary_msg.target_id = (active_lock > 0) ? active_lock : -1;
      primary_msg.distance_valid = false;
      primary_msg.tracking_status = go2_interfaces::msg::TargetState::STATUS_LOST;
    }
    target_pub_->publish(primary_msg);

    if (publish_markers_) {
      publishTargetMarkers(primary_msg, primary_inliers);
    }
  }

  void publishTargetMarkers(
      const go2_interfaces::msg::TargetState& target,
      const std::vector<Eigen::Vector3d>& inliers) {
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker clear_m;
    clear_m.header = target.header;
    clear_m.ns = "fusion_target";
    clear_m.id = 0;
    clear_m.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(clear_m);

    if (target.distance_valid) {
      visualization_msgs::msg::Marker sphere;
      sphere.header = target.header;
      sphere.ns = "fusion_target";
      sphere.id = 1;
      sphere.type = visualization_msgs::msg::Marker::SPHERE;
      sphere.action = visualization_msgs::msg::Marker::ADD;
      sphere.pose.position = target.position_3d;
      sphere.pose.orientation.w = 1.0;
      sphere.scale.x = 0.35;
      sphere.scale.y = 0.35;
      sphere.scale.z = 0.35;
      sphere.color.r = 0.1f;
      sphere.color.g = 0.95f;
      sphere.color.b = 0.35f;
      sphere.color.a = 0.85f;
      sphere.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);
      ma.markers.push_back(sphere);

      visualization_msgs::msg::Marker vel_arrow;
      vel_arrow.header = target.header;
      vel_arrow.ns = "fusion_target";
      vel_arrow.id = 2;
      vel_arrow.type = visualization_msgs::msg::Marker::ARROW;
      vel_arrow.action = visualization_msgs::msg::Marker::ADD;
      geometry_msgs::msg::Point p0 = target.position_3d;
      geometry_msgs::msg::Point p1;
      p1.x = p0.x + target.velocity.x;
      p1.y = p0.y + target.velocity.y;
      p1.z = p0.z;
      vel_arrow.points.push_back(p0);
      vel_arrow.points.push_back(p1);
      vel_arrow.scale.x = 0.05;
      vel_arrow.scale.y = 0.10;
      vel_arrow.scale.z = 0.12;
      vel_arrow.color.r = 0.2f;
      vel_arrow.color.g = 0.8f;
      vel_arrow.color.b = 1.0f;
      vel_arrow.color.a = 0.95f;
      vel_arrow.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);
      ma.markers.push_back(vel_arrow);

      if (!inliers.empty()) {
        visualization_msgs::msg::Marker pts_m;
        pts_m.header = target.header;
        pts_m.ns = "fusion_target";
        pts_m.id = 3;
        pts_m.type = visualization_msgs::msg::Marker::POINTS;
        pts_m.action = visualization_msgs::msg::Marker::ADD;
        pts_m.scale.x = 0.06;
        pts_m.scale.y = 0.06;
        pts_m.color.r = 1.0f;
        pts_m.color.g = 0.85f;
        pts_m.color.b = 0.1f;
        pts_m.color.a = 0.9f;
        pts_m.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);
        for (const auto& pt : inliers) {
          geometry_msgs::msg::Point gp;
          gp.x = pt.x();
          gp.y = pt.y();
          gp.z = pt.z();
          pts_m.points.push_back(gp);
        }
        ma.markers.push_back(pts_m);
      }
    }

    markers_pub_->publish(ma);
  }

  std::string detections_topic_;
  std::string camera_info_topic_;
  std::string cloud_topic_;
  std::string odom_topic_;
  std::string behavior_topic_;
  std::string target_topic_;
  std::string fused_detections_topic_;
  std::string markers_topic_;

  std::string base_frame_;
  std::string default_camera_frame_;
  std::string default_lidar_frame_;
  std::string camera_frame_{"camera_optical_frame"};
  std::string preferred_class_;

  double max_sync_dt_sec_{0.15};
  int cloud_buffer_size_{20};
  double tf_timeout_sec_{0.02};
  bool filter_in_odom_frame_{true};
  double odom_timeout_sec_{0.50};
  double kalman_prior_max_age_sec_{1.20};
  bool publish_markers_{true};
  double marker_lifetime_sec_{0.25};

  FusionConfig fusion_cfg_;
  KalmanConfig kalman_cfg_;
  MultiTargetKalmanBank kalman_bank_;
  std::unordered_map<int, bool> track_in_odom_;

  CameraIntrinsics cam_intrinsics_;
  bool has_cam_info_{false};
  double odom_x_{0.0};
  double odom_y_{0.0};
  double odom_yaw_{0.0};
  double last_odom_wall_sec_{0.0};
  bool has_odom_{false};
  int locked_target_id_{-1};
  bool has_behavior_{false};

  std::deque<CachedCloud> cloud_buffer_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Publisher<go2_interfaces::msg::TargetState>::SharedPtr target_pub_;
  rclcpp::Publisher<go2_interfaces::msg::TargetArray>::SharedPtr fused_array_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<go2_interfaces::msg::BehaviorState>::SharedPtr behavior_sub_;
  rclcpp::Subscription<go2_interfaces::msg::TargetArray>::SharedPtr detections_sub_;
};

}  // namespace go2_fusion

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<go2_fusion::CameraLidarFusionNode>());
  rclcpp::shutdown();
  return 0;
}
