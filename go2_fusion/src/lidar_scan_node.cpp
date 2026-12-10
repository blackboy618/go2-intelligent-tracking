#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "go2_fusion/lidar_processing.hpp"
#include "go2_fusion/point_cloud_layout.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2/exceptions.h"
#include "tf2/time.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "tf2_sensor_msgs/tf2_sensor_msgs.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

namespace go2_fusion {

class LidarScanNode : public rclcpp::Node {
 public:
  LidarScanNode() : Node("lidar_scan_node") {
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/lidar/points");
    scan_topic_ = declare_parameter<std::string>("scan_topic", "/scan");
    obstacle_points_topic_ =
        declare_parameter<std::string>("obstacle_points_topic", "/fusion/obstacle_points");
    obstacle_clusters_topic_ =
        declare_parameter<std::string>("obstacle_clusters_topic", "/fusion/obstacle_clusters");
    dynamic_markers_topic_ =
        declare_parameter<std::string>("dynamic_markers_topic", "/fusion/dynamic_markers");

    target_frame_ = declare_parameter<std::string>("target_frame", "base_footprint");
    tracking_frame_ = declare_parameter<std::string>("tracking_frame", "odom");
    use_tracking_frame_tf_ = declare_parameter<bool>("use_tracking_frame_tf", true);
    tf_timeout_sec_ = declare_parameter<double>("tf_timeout_sec", 0.05);
    scan_time_sec_ = declare_parameter<double>("scan_time_sec", 0.10);

    filter_cfg_.body_box_half_x = declare_parameter<double>("body_box_half_x", 0.42);
    filter_cfg_.body_box_half_y = declare_parameter<double>("body_box_half_y", 0.26);
    filter_cfg_.z_min = declare_parameter<double>("z_min", 0.06);
    filter_cfg_.z_max = declare_parameter<double>("z_max", 1.10);
    filter_cfg_.num_rays = declare_parameter<int>("num_rays", 360);
    filter_cfg_.range_min = declare_parameter<double>("range_min", 0.15);
    filter_cfg_.range_max = declare_parameter<double>("range_max", 15.0);
    filter_cfg_.outlier_filter_enabled = declare_parameter<bool>("outlier_filter_enabled", true);
    filter_cfg_.outlier_radius_m = declare_parameter<double>("outlier_radius_m", 0.18);
    filter_cfg_.outlier_min_neighbors = declare_parameter<int>("outlier_min_neighbors", 1);
    filter_cfg_.obstacle_voxel_size_m = declare_parameter<double>("obstacle_voxel_size_m", 0.05);

    cluster_cfg_.voxel_size_m = declare_parameter<double>("cluster_voxel_size_m", 0.06);
    cluster_cfg_.cluster_tolerance_m = declare_parameter<double>("cluster_tolerance_m", 0.24);
    cluster_cfg_.dbscan_min_neighbors = declare_parameter<int>("dbscan_min_neighbors", 1);
    cluster_cfg_.min_cluster_points = declare_parameter<int>("min_cluster_points", 2);
    cluster_cfg_.max_cluster_points = declare_parameter<int>("max_cluster_points", 300);
    cluster_cfg_.max_cluster_extent_m = declare_parameter<double>("max_cluster_extent_m", 1.10);
    cluster_cfg_.track_assoc_dist_m = declare_parameter<double>("track_assoc_dist_m", 0.60);
    cluster_cfg_.track_timeout_sec = declare_parameter<double>("track_timeout_sec", 0.45);
    cluster_cfg_.velocity_ema_alpha = declare_parameter<double>("velocity_ema_alpha", 0.50);
    cluster_cfg_.min_track_hits = declare_parameter<int>("min_track_hits", 3);
    cluster_cfg_.min_moving_speed_mps = declare_parameter<double>("min_moving_speed_mps", 0.15);
    cluster_cfg_.max_obstacle_speed_mps = declare_parameter<double>("max_obstacle_speed_mps", 1.15);
    marker_lifetime_sec_ = declare_parameter<double>("marker_lifetime_sec", 0.30);

    tracker_ = std::make_unique<ObstacleTracker>(cluster_cfg_);
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    auto reliable_qos = rclcpp::QoS(10).reliable().durability_volatile();
    scan_pub_ = create_publisher<sensor_msgs::msg::LaserScan>(scan_topic_, reliable_qos);
    obs_cloud_pub_ =
        create_publisher<sensor_msgs::msg::PointCloud2>(obstacle_points_topic_, reliable_qos);
    clusters_pub_ =
        create_publisher<std_msgs::msg::String>(obstacle_clusters_topic_, reliable_qos);
    markers_pub_ =
        create_publisher<visualization_msgs::msg::MarkerArray>(dynamic_markers_topic_, reliable_qos);

    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, rclcpp::SensorDataQoS(),
        std::bind(&LidarScanNode::cloudCallback, this, std::placeholders::_1));

    RCLCPP_INFO(
        get_logger(),
        "lidar_scan_node started: %s -> %s / %s (frame=%s, rays=%d, box=(%.2f,%.2f), z=[%.2f,%.2f])",
        cloud_topic_.c_str(), scan_topic_.c_str(), obstacle_points_topic_.c_str(),
        target_frame_.c_str(), filter_cfg_.num_rays,
        filter_cfg_.body_box_half_x, filter_cfg_.body_box_half_y,
        filter_cfg_.z_min, filter_cfg_.z_max);
  }

 private:
  bool lookupTransformWithFallback(
      const std::string& target,
      const std::string& source,
      const rclcpp::Time& stamp,
      geometry_msgs::msg::TransformStamped& out_tf) {
    try {
      if (tf_buffer_->canTransform(
              target, source, stamp, tf2::durationFromSec(tf_timeout_sec_))) {
        out_tf = tf_buffer_->lookupTransform(target, source, stamp);
      } else {
        out_tf = tf_buffer_->lookupTransform(target, source, tf2::TimePointZero);
      }
      return true;
    } catch (const tf2::TransformException&) {
      return false;
    }
  }

  void publishScan(const builtin_interfaces::msg::Time& stamp, const std::vector<float>& ranges) {
    constexpr double kPi = 3.14159265358979323846;
    const int rays = std::max(1, filter_cfg_.num_rays);
    const double angle_inc = (2.0 * kPi) / static_cast<double>(rays);
    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = stamp;
    scan.header.frame_id = target_frame_;
    scan.angle_min = static_cast<float>(-kPi);
    scan.angle_increment = static_cast<float>(angle_inc);
    scan.angle_max = static_cast<float>(-kPi + (rays - 1) * angle_inc);
    scan.time_increment = 0.0f;
    scan.scan_time = static_cast<float>(scan_time_sec_);
    scan.range_min = static_cast<float>(filter_cfg_.range_min);
    scan.range_max = static_cast<float>(filter_cfg_.range_max);
    scan.ranges = ranges;
    scan_pub_->publish(scan);
  }

  void cloudCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    if (!hasPackedXyz(*msg)) {
      publishScan(msg->header.stamp, {});
      return;
    }

    sensor_msgs::msg::PointCloud2 cloud_tf;
    std::vector<Point3f> points;
    try {
      if (msg->header.frame_id.empty() || msg->header.frame_id == target_frame_) {
        cloud_tf = *msg;
      } else {
        geometry_msgs::msg::TransformStamped tf_stamped;
        if (!lookupTransformWithFallback(target_frame_, msg->header.frame_id, msg->header.stamp, tf_stamped)) {
          RCLCPP_WARN_THROTTLE(
              get_logger(), *get_clock(), 2000,
              "TF transform %s -> %s unavailable",
              msg->header.frame_id.c_str(), target_frame_.c_str());
          return;
        }
        tf2::doTransform(*msg, cloud_tf, tf_stamped);
      }
      points.reserve(static_cast<size_t>(cloud_tf.width) * cloud_tf.height);
      sensor_msgs::PointCloud2ConstIterator<float> iter_x(cloud_tf, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iter_y(cloud_tf, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iter_z(cloud_tf, "z");
      for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
        points.push_back(Point3f{*iter_x, *iter_y, *iter_z});
      }
    } catch (const std::exception& ex) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "PointCloud2 xyz read failed: %s", ex.what());
      publishScan(msg->header.stamp, {});
      return;
    }

    const ScanProjectionResult proj = processPointsToScan(points, filter_cfg_);

    // 1. Publish 2D LaserScan
    publishScan(msg->header.stamp, proj.ranges);

    // 2. Publish filtered 3D obstacle PointCloud2 in base_footprint
    publishObstacleCloud(msg->header.stamp, proj.downsampled_points);

    // 3. Run DBSCAN/Euclidean clustering & multi-frame obstacle tracking
    std::string active_frame = target_frame_;
    std::vector<Point3f> track_points;
    geometry_msgs::msg::TransformStamped tf_track;
    if (use_tracking_frame_tf_ && tracking_frame_ != target_frame_ &&
        lookupTransformWithFallback(tracking_frame_, target_frame_, msg->header.stamp, tf_track)) {
      active_frame = tracking_frame_;
      track_points.reserve(proj.downsampled_points.size());
      for (const auto& pt : proj.downsampled_points) {
        geometry_msgs::msg::PointStamped pin, pout;
        pin.point.x = pt.x;
        pin.point.y = pt.y;
        pin.point.z = pt.z;
        tf2::doTransform(pin, pout, tf_track);
        track_points.push_back(Point3f{
            static_cast<float>(pout.point.x),
            static_cast<float>(pout.point.y),
            static_cast<float>(pout.point.z)});
      }
    } else {
      track_points = proj.downsampled_points;
    }

    const double stamp_sec = rclcpp::Time(msg->header.stamp).seconds();
    const double eff_stamp = (stamp_sec > 0.0) ? stamp_sec : this->now().seconds();
    const std::vector<Cluster> clusters = clusterObstaclesXY(track_points, cluster_cfg_);
    tracker_->update(clusters, eff_stamp);
    publishClustersAndMarkers(
        active_frame, msg->header.stamp, eff_stamp, clusters.size(), tracker_->tracks());
  }

  void publishObstacleCloud(
      const builtin_interfaces::msg::Time& stamp,
      const std::vector<Point3f>& pts) {
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header.stamp = stamp;
    cloud.header.frame_id = target_frame_;
    cloud.height = 1;
    cloud.width = static_cast<uint32_t>(pts.size());
    cloud.is_dense = true;
    sensor_msgs::PointCloud2Modifier mod(cloud);
    mod.setPointCloud2FieldsByString(1, "xyz");
    mod.resize(pts.size());

    sensor_msgs::PointCloud2Iterator<float> ix(cloud, "x");
    sensor_msgs::PointCloud2Iterator<float> iy(cloud, "y");
    sensor_msgs::PointCloud2Iterator<float> iz(cloud, "z");
    for (const auto& p : pts) {
      *ix = p.x;
      *iy = p.y;
      *iz = p.z;
      ++ix;
      ++iy;
      ++iz;
    }
    obs_cloud_pub_->publish(cloud);
  }

  void publishClustersAndMarkers(
      const std::string& frame_id,
      const builtin_interfaces::msg::Time& stamp,
      double stamp_sec,
      size_t cluster_count,
      const std::vector<ObstacleTrack>& tracks) {
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker clear_m;
    clear_m.header.frame_id = frame_id;
    clear_m.header.stamp = stamp;
    clear_m.ns = "fusion_obstacles";
    clear_m.id = 0;
    clear_m.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(clear_m);

    size_t moving_count = 0;
    std::ostringstream json;
    json << std::fixed << std::setprecision(4)
         << "{"
         << "\"frame_id\":\"" << frame_id << "\","
         << "\"stamp_sec\":" << stamp_sec << ","
         << "\"cluster_count\":" << cluster_count << ","
         << "\"track_count\":" << tracks.size() << ","
         << "\"obstacles\":[";

    bool first = true;
    for (const auto& tr : tracks) {
      const double speed = std::hypot(tr.vx, tr.vy);
      if (tr.is_moving) {
        ++moving_count;
      }
      if (!first) json << ",";
      first = false;
      json << "{"
           << "\"id\":" << tr.id << ","
           << "\"x\":" << tr.x << ","
           << "\"y\":" << tr.y << ","
           << "\"z\":" << tr.z << ","
           << "\"vx\":" << tr.vx << ","
           << "\"vy\":" << tr.vy << ","
           << "\"speed\":" << speed << ","
           << "\"radius\":" << tr.radius << ","
           << "\"hits\":" << tr.hits << ","
           << "\"is_moving\":" << (tr.is_moving ? "true" : "false")
           << "}";

      if (tr.hits < 2) {
        continue;
      }
      visualization_msgs::msg::Marker cyl;
      cyl.header.frame_id = frame_id;
      cyl.header.stamp = stamp;
      cyl.ns = "fusion_obstacles";
      cyl.id = tr.id * 2;
      cyl.type = visualization_msgs::msg::Marker::CYLINDER;
      cyl.action = visualization_msgs::msg::Marker::ADD;
      cyl.pose.position.x = tr.x;
      cyl.pose.position.y = tr.y;
      cyl.pose.position.z = tr.z;
      cyl.pose.orientation.w = 1.0;
      cyl.scale.x = std::max(0.20, tr.radius * 2.0);
      cyl.scale.y = std::max(0.20, tr.radius * 2.0);
      cyl.scale.z = std::max(0.30, tr.size_z);
      cyl.color.r = tr.is_moving ? 1.0f : 0.25f;
      cyl.color.g = tr.is_moving ? 0.30f : 0.70f;
      cyl.color.b = tr.is_moving ? 0.05f : 0.90f;
      cyl.color.a = 0.65f;
      cyl.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);
      ma.markers.push_back(cyl);

      if (tr.is_moving) {
        visualization_msgs::msg::Marker arrow;
        arrow.header.frame_id = frame_id;
        arrow.header.stamp = stamp;
        arrow.ns = "fusion_obstacles";
        arrow.id = tr.id * 2 + 1;
        arrow.type = visualization_msgs::msg::Marker::ARROW;
        arrow.action = visualization_msgs::msg::Marker::ADD;
        geometry_msgs::msg::Point p0, p1;
        p0.x = tr.x;
        p0.y = tr.y;
        p0.z = tr.z + 0.30;
        p1.x = tr.x + tr.vx;
        p1.y = tr.y + tr.vy;
        p1.z = tr.z + 0.30;
        arrow.points.push_back(p0);
        arrow.points.push_back(p1);
        arrow.scale.x = 0.05;
        arrow.scale.y = 0.10;
        arrow.scale.z = 0.12;
        arrow.color.r = 1.0f;
        arrow.color.g = 0.90f;
        arrow.color.b = 0.10f;
        arrow.color.a = 0.95f;
        arrow.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);
        ma.markers.push_back(arrow);
      }
    }
    json << "],\"moving_count\":" << moving_count << "}";

    std_msgs::msg::String msg;
    msg.data = json.str();
    clusters_pub_->publish(msg);
    markers_pub_->publish(ma);
  }

  std::string cloud_topic_;
  std::string scan_topic_;
  std::string obstacle_points_topic_;
  std::string obstacle_clusters_topic_;
  std::string dynamic_markers_topic_;
  std::string target_frame_;
  std::string tracking_frame_;
  bool use_tracking_frame_tf_{true};
  double tf_timeout_sec_{0.05};
  double scan_time_sec_{0.10};
  double marker_lifetime_sec_{0.30};

  LidarFilterConfig filter_cfg_;
  ObstacleClusterConfig cluster_cfg_;
  std::unique_ptr<ObstacleTracker> tracker_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scan_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr obs_cloud_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr clusters_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
};

}  // namespace go2_fusion

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<go2_fusion::LidarScanNode>());
  rclcpp::shutdown();
  return 0;
}
