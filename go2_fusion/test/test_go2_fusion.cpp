#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "go2_fusion/camera_lidar_fusion.hpp"
#include "go2_fusion/kalman_tracker.hpp"
#include "go2_fusion/lidar_processing.hpp"

using namespace go2_fusion;

namespace {

CameraIntrinsics makeCameraIntrinsics() {
  CameraIntrinsics k;
  k.width = 1280;
  k.height = 720;
  k.fx = 640.0;
  k.fy = 640.0;
  k.cx = 640.0;
  k.cy = 360.0;
  return k;
}

// Construct nominal Go2 EDU extrinsics matching ARCHITECTURE_SPEC.md:
// camera_link at (0.327, 0, 0.043) in base; optical frame R_base_cam has +Z_cam -> +X_base, +X_cam -> -Y_base, +Y_cam -> -Z_base
RigidTransform3D makeBaseToOpticalTransform() {
  // Returns T_{cam_optical <- base_footprint}
  RigidTransform3D tf;
  // Base (+X fwd, +Y left, +Z up) -> Cam (+X right, +Y down, +Z fwd)
  tf.R << 0.0, -1.0,  0.0,
          0.0,  0.0, -1.0,
          1.0,  0.0,  0.0;
  const Eigen::Vector3d p_cam_in_base(0.32715, 0.0, 0.30);
  tf.t = -(tf.R * p_cam_in_base);
  return tf;
}

}  // namespace

TEST(LidarScanProcessingTest, FiltersBodyBoxHeightOutliersAndProjects360And720) {
  LidarFilterConfig cfg;
  cfg.body_box_half_x = 0.42;
  cfg.body_box_half_y = 0.26;
  cfg.z_min = 0.06;
  cfg.z_max = 1.10;
  cfg.num_rays = 720;
  cfg.range_min = 0.15;
  cfg.range_max = 15.0;
  cfg.outlier_filter_enabled = true;
  cfg.outlier_radius_m = 0.18;
  cfg.outlier_min_neighbors = 1;
  cfg.obstacle_voxel_size_m = 0.05;

  std::vector<Point3f> pts = {
      // Self-body hits -> rejected
      {0.25f, 0.12f, 0.35f},
      {-0.35f, -0.20f, 0.30f},
      // Ground / ceiling -> rejected
      {2.0f, 0.0f, 0.02f},
      {2.0f, 0.0f, 1.35f},
      // Isolated outlier -> rejected
      {4.5f, 3.0f, 0.45f},
      // Valid obstacle cluster directly ahead at x = 2.0 m
      {2.0f, 0.0f, 0.40f},
      {2.0f, 0.08f, 0.40f},
      // NaN -> rejected
      {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.4f},
  };

  const auto res = processPointsToScan(pts, cfg);
  EXPECT_EQ(res.ranges.size(), 720u);
  EXPECT_EQ(res.filtered_points.size(), 2u);
  EXPECT_EQ(res.outlier_rejected_count, 1u);
  EXPECT_GE(res.downsampled_points.size(), 1u);
  EXPECT_NEAR(res.ranges[360], 2.0f, 0.03f);
}

TEST(LidarScanProcessingTest, DistinguishesAnInvalidCloudFromNoObstaclesInTheSlice) {
  LidarFilterConfig cfg;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(processPointsToScan({}, cfg).ranges.empty());
  EXPECT_TRUE(processPointsToScan({{nan, nan, nan}}, cfg).ranges.empty());

  const auto floor_only = processPointsToScan({{2.0f, 0.0f, static_cast<float>(cfg.z_min) - 0.1f}}, cfg);
  ASSERT_EQ(floor_only.ranges.size(), static_cast<size_t>(cfg.num_rays));
  EXPECT_EQ(floor_only.valid_rays, 0u);
  EXPECT_EQ(floor_only.ranges.front(), std::numeric_limits<float>::infinity());
}

TEST(LidarClusteringTest, DbscanRejectsNoiseAndTracksDynamicVelocity) {
  ObstacleClusterConfig cfg;
  cfg.voxel_size_m = 0.08;
  cfg.cluster_tolerance_m = 0.35;
  cfg.dbscan_min_neighbors = 2;
  cfg.min_cluster_points = 3;
  cfg.max_cluster_points = 200;
  cfg.max_cluster_extent_m = 1.50;
  cfg.track_assoc_dist_m = 0.80;
  cfg.track_timeout_sec = 0.60;
  cfg.velocity_ema_alpha = 0.5;
  cfg.min_track_hits = 3;
  cfg.min_moving_speed_mps = 0.15;

  ObstacleTracker tracker(cfg);
  for (int step = 0; step < 5; ++step) {
    const double t = step * 0.2;
    const float mx = static_cast<float>(1.6 + 0.6 * t);
    std::vector<Point3f> pts = {
        // Dynamic cluster
        {mx, 0.0f, 0.4f},
        {mx + 0.09f, 0.0f, 0.4f},
        {mx, 0.09f, 0.4f},
        {mx + 0.09f, 0.09f, 0.4f},
        // Static cluster
        {3.5f, -1.5f, 0.5f},
        {3.59f, -1.5f, 0.5f},
        {3.5f, -1.41f, 0.5f},
        // Isolated noise point (ignored by DBSCAN)
        {6.0f, 6.0f, 0.5f},
    };
    const auto clusters = clusterObstaclesXY(pts, cfg);
    ASSERT_EQ(clusters.size(), 2u);
    tracker.update(clusters, t);
  }

  const auto& tracks = tracker.tracks();
  ASSERT_EQ(tracks.size(), 2u);
  int moving = 0;
  int stat = 0;
  for (const auto& tr : tracks) {
    if (tr.is_moving) {
      ++moving;
      EXPECT_NEAR(tr.vx, 0.6, 0.12);
      EXPECT_NEAR(tr.vy, 0.0, 0.05);
    } else {
      ++stat;
    }
  }
  EXPECT_EQ(moving, 1);
  EXPECT_EQ(stat, 1);
}

TEST(LidarClusteringTest, KeepsReciprocatingObstacleMovingWhenReturningPastBirthSpot) {
  ObstacleClusterConfig cfg;
  cfg.min_track_hits = 3;
  cfg.min_moving_speed_mps = 0.15;
  cfg.velocity_ema_alpha = 0.35;
  cfg.track_assoc_dist_m = 0.85;
  cfg.track_timeout_sec = 0.85;

  ObstacleTracker tracker(cfg);
  auto mkCluster = [](double x, double y) {
    Cluster c;
    c.cx = x;
    c.cy = y;
    c.cz = 0.4;
    c.radius = 0.24;
    c.size_z = 0.8;
    c.point_count = 6;
    return c;
  };

  // Reciprocating obstacle (like dyn_obs_crossing) leaves (4.2, 0.0) down to (4.7, -0.6)
  // over 2.0 s and returns directly back through its birth position (4.2, 0.0) at 0.39 m/s.
  for (int i = 0; i <= 20; ++i) {
    const double t = 0.2 * static_cast<double>(i);
    const double phase = t / 2.0;
    const double x = (phase <= 1.0) ? (4.2 + 0.5 * phase) : (4.7 - 0.5 * (phase - 1.0));
    const double y = (phase <= 1.0) ? (-0.6 * phase) : (-0.6 + 0.6 * (phase - 1.0));
    tracker.update({mkCluster(x, y)}, t);
  }
  // Right as it returns to (4.2, 0.0) at t = 4.0 s (0 m net displacement from birth):
  const auto& tracks = tracker.tracks();
  ASSERT_EQ(tracks.size(), 1u);
  EXPECT_NEAR(tracks[0].x, 4.2, 0.15);
  EXPECT_NEAR(tracks[0].y, 0.0, 0.15);
  EXPECT_TRUE(tracks[0].is_moving);
}

TEST(LidarClusteringTest, ClearsMovingFlagForStaleUnmatchedTracksAndAttenuatesSplitSpikes) {
  ObstacleClusterConfig cfg;
  cfg.min_track_hits = 3;
  cfg.min_moving_speed_mps = 0.15;
  cfg.velocity_ema_alpha = 0.5;
  cfg.track_assoc_dist_m = 0.60;
  cfg.track_timeout_sec = 0.45;
  cfg.max_obstacle_speed_mps = 1.15;

  ObstacleTracker tracker(cfg);
  auto mkCluster = [](double x, double y) {
    Cluster c;
    c.cx = x;
    c.cy = y;
    c.cz = 0.4;
    c.radius = 0.24;
    c.size_z = 0.8;
    c.point_count = 6;
    return c;
  };

  for (int i = 0; i < 6; ++i) {
    const double t = 0.1 * static_cast<double>(i);
    tracker.update({mkCluster(2.0 + 0.5 * t, 0.0)}, t);
  }
  ASSERT_EQ(tracker.tracks().size(), 1u);
  EXPECT_TRUE(tracker.tracks()[0].is_moving);

  // Cluster split centroid jump (+0.40 m over 0.10 s = 4.0 m/s) must be attenuated below spike
  tracker.update({mkCluster(2.65, 0.0)}, 0.60);
  ASSERT_EQ(tracker.tracks().size(), 1u);
  EXPECT_LT(tracker.tracks()[0].vx, 0.85);

  // Brief <=0.22s occlusion keeps moving flag; >0.22s without observation clears is_moving
  tracker.update({}, 0.75);
  ASSERT_EQ(tracker.tracks().size(), 1u);
  EXPECT_TRUE(tracker.tracks()[0].is_moving);

  tracker.update({}, 0.90);
  ASSERT_EQ(tracker.tracks().size(), 1u);
  EXPECT_FALSE(tracker.tracks()[0].is_moving);
}

TEST(CameraLidarFusionTest, TfProjectionAndInnerRoiRejectsBackgroundWallAndForegroundSpeck) {
  const CameraIntrinsics K = makeCameraIntrinsics();
  const RigidTransform3D T_cam_base = makeBaseToOpticalTransform();
  const RigidTransform3D T_base_lidar;  // test with points already in base_footprint
  FusionConfig cfg;

  // Target person stands at (2.82715, 0.50, 0.50) in base_footprint -> Z_cam = 2.50, X_cam = -0.50, Y_cam = -0.20
  // u = 640 + 640 * (-0.50 / 2.50) = 512, v = 360 + 640 * (-0.20 / 2.50) = 308.8
  const std::array<float, 4> bbox = {450.0f, 180.0f, 574.0f, 520.0f};

  std::vector<Point3f> cloud = {
      // Person torso hits inside inner ROI (~2.83m in base_footprint)
      {2.82f, 0.50f, 0.60f},
      {2.83f, 0.48f, 0.50f},
      {2.84f, 0.52f, 0.40f},
      {2.83f, 0.50f, 0.70f},
      // Background wall behind person inside same bbox (~6.0m) -> must be rejected!
      {6.00f, 1.13f, 0.80f},
      {6.02f, 1.14f, 0.60f},
      {6.01f, 1.12f, 0.40f},
      // Single foreground stray dust speck (~1.0m) -> must be rejected!
      {1.00f, 0.13f, 0.35f},
      // Edge-bleed point near outer bbox border (x_base = 4.5, u ~ 455 -> outside inner 60% ROI!)
      {4.50f, 1.21f, 0.50f},
      // Ground hit inside bbox -> rejected by z_min
      {2.80f, 0.50f, 0.02f},
  };

  const auto projected = projectLidarToCamera(cloud, T_cam_base, T_base_lidar, K, cfg);
  const auto match = associateProjectedPointsToTarget(projected, bbox, K, cfg);

  ASSERT_TRUE(match.matched);
  EXPECT_EQ(match.inlier_point_count, 4u);
  EXPECT_NEAR(match.position_base.x(), 2.83, 0.05);
  EXPECT_NEAR(match.position_base.y(), 0.50, 0.05);
  EXPECT_NEAR(match.distance, std::hypot(2.83, 0.50), 0.06);
  EXPECT_NEAR(match.bearing, std::atan2(0.50, 2.83), 0.03);
}

TEST(CameraLidarFusionTest, FallbackRuleSetsDistanceValidFalseWhenNoLidarMatchOrStaleKalman) {
  const CameraIntrinsics K = makeCameraIntrinsics();
  const RigidTransform3D T_cam_base = makeBaseToOpticalTransform();
  const RigidTransform3D T_base_lidar;
  FusionConfig cfg;

  const std::array<float, 4> bbox = {600.0f, 200.0f, 680.0f, 500.0f};
  // Points far away from target bbox
  std::vector<Point3f> cloud = {
      {3.0f, 2.5f, 0.5f},
      {3.0f, -2.5f, 0.5f},
  };
  const auto projected = projectLidarToCamera(cloud, T_cam_base, T_base_lidar, K, cfg);
  const auto match = associateProjectedPointsToTarget(projected, bbox, K, cfg);
  EXPECT_FALSE(match.matched);

  // Kalman bridging and safety timeout
  KalmanConfig kcfg;
  kcfg.bridge_max_sec = 0.35;
  kcfg.bridge_max_pos_var = 0.25;
  TargetKalmanFilter2D kf(kcfg);

  // Never measured -> cannot bridge -> distance_valid must stay false
  EXPECT_FALSE(kf.canBridgeMiss(1.0));

  // Feed 5 measurements of target moving at vx = 0.4, vy = -0.2
  for (int i = 0; i < 6; ++i) {
    const double t = i * 0.1;
    kf.update(2.0 + 0.4 * t, 0.5 - 0.2 * t, 0.6, t);
  }
  const auto st = kf.state(0.5);
  EXPECT_NEAR(st.vx, 0.4, 0.12);
  EXPECT_NEAR(st.vy, -0.2, 0.12);

  // Brief LiDAR miss at t = 0.7 (0.2s after last meas) -> bridges cleanly
  kf.predictTo(0.7);
  EXPECT_TRUE(kf.canBridgeMiss(0.7));
  EXPECT_NEAR(kf.state(0.7).x, 2.0 + 0.4 * 0.7, 0.10);

  // Prolonged LiDAR miss at t = 1.2 (0.7s > bridge_max_sec) -> safety fallback triggers!
  kf.predictTo(1.2);
  EXPECT_FALSE(kf.canBridgeMiss(1.2));
}

TEST(CameraLidarFusionTest, VisualBearingMatchesCameraOpticalGeometry) {
  const CameraIntrinsics K = makeCameraIntrinsics();
  const RigidTransform3D T_cam_base = makeBaseToOpticalTransform();
  RigidTransform3D T_base_cam;
  T_base_cam.R = T_cam_base.R.transpose();
  T_base_cam.t = -T_base_cam.R * T_cam_base.t;

  // Center pixel -> 0 rad; left pixel (u < cx) -> positive (+left) bearing
  EXPECT_NEAR(computeVisualBearing(640.0, 360.0, K, T_base_cam, true), 0.0, 1e-6);
  const double left_bearing = computeVisualBearing(320.0, 360.0, K, T_base_cam, true);
  EXPECT_GT(left_bearing, 0.4);
  EXPECT_NEAR(left_bearing, std::atan2(0.5, 1.0), 1e-5);
}

TEST(CameraLidarFusionTest, SiblingMaskAndKalmanPriorRejectForegroundCrossingSnap) {
  const CameraIntrinsics K = makeCameraIntrinsics();
  const RigidTransform3D T_cam_base = makeBaseToOpticalTransform();
  const RigidTransform3D T_base_lidar;
  FusionConfig cfg;

  // Target person bbox centered around u=640 (x_base ~ 2.10 m)
  const std::array<float, 4> target_bbox = {570.0f, 180.0f, 710.0f, 520.0f};
  // Sibling distractor bbox overlaps left half of target bbox (u in [540, 645])
  const std::array<float, 4> sibling_bbox = {540.0f, 200.0f, 645.0f, 510.0f};

  // Points at (0.75, 0.02, 0.45) project near u ~ 610 (inside sibling_bbox & target inner ROI)
  // Points at (2.10, -0.08, 0.50) project near u ~ 668 (uncovered right part of target inner ROI)
  std::vector<Point3f> cloud = {
      {0.75f, 0.02f, 0.45f},
      {0.76f, 0.01f, 0.50f},
      {0.75f, 0.03f, 0.40f},
      {2.10f, -0.08f, 0.50f},
      {2.11f, -0.09f, 0.55f},
      {2.10f, -0.07f, 0.45f},
  };
  const auto projected = projectLidarToCamera(cloud, T_cam_base, T_base_lidar, K, cfg);

  // 1. Sibling mask isolates target cluster at 2.10 m even without prior
  const auto match_masked = associateProjectedPointsToTarget(
      projected, target_bbox, K, cfg, {sibling_bbox}, PriorTargetState{});
  ASSERT_TRUE(match_masked.matched);
  EXPECT_NEAR(match_masked.distance, 2.10, 0.08);

  // 2. Kalman prior rejects unlabelled foreground cluster (0.75 m) when both or only foreground exist
  PriorTargetState prior{true, 2.08, 0.75};
  const auto match_prior = associateProjectedPointsToTarget(
      projected, target_bbox, K, cfg, {}, prior);
  ASSERT_TRUE(match_prior.matched);
  EXPECT_NEAR(match_prior.distance, 2.10, 0.08);

  std::vector<Point3f> occluded_only_fg = {
      {0.75f, 0.02f, 0.45f},
      {0.76f, 0.01f, 0.50f},
      {0.75f, 0.03f, 0.40f},
  };
  const auto proj_fg = projectLidarToCamera(occluded_only_fg, T_cam_base, T_base_lidar, K, cfg);
  const auto match_fg_only = associateProjectedPointsToTarget(
      proj_fg, target_bbox, K, cfg, {}, prior);
  EXPECT_FALSE(match_fg_only.matched);

  // 3. Kalman filter rejects transient foreground jump at dt=0.05s without corrupting state
  TargetKalmanFilter2D kf;
  kf.update(2.10, 0.0, 0.5, 1.00);
  kf.update(2.12, 0.0, 0.5, 1.05);
  EXPECT_FALSE(kf.update(0.70, 0.0, 0.5, 1.10));
  EXPECT_GT(kf.state(1.10).x, 2.0);
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
