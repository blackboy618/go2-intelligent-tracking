#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <unordered_map>
#include <vector>

namespace go2_fusion {

struct Point3f {
  float x{0.0f};
  float y{0.0f};
  float z{0.0f};
};

struct LidarFilterConfig {
  double body_box_half_x{0.42};
  double body_box_half_y{0.26};
  double z_min{0.06};
  double z_max{1.10};
  int num_rays{360};
  double range_min{0.15};
  double range_max{15.0};
  bool outlier_filter_enabled{true};
  double outlier_radius_m{0.18};
  int outlier_min_neighbors{1};
  double obstacle_voxel_size_m{0.05};
};

struct ScanProjectionResult {
  std::vector<float> ranges;
  std::vector<Point3f> filtered_points;
  std::vector<Point3f> downsampled_points;
  size_t raw_count{0};
  size_t slice_box_count{0};
  size_t outlier_rejected_count{0};
  size_t valid_rays{0};
};

namespace detail {
inline int64_t packCell2D(int gx, int gy) {
  return (static_cast<int64_t>(gx) << 32) ^ static_cast<uint32_t>(gy);
}

inline uint64_t packCell3D(int gx, int gy, int gz) {
  const uint64_t ux = static_cast<uint64_t>(static_cast<int64_t>(gx) & 0x1FFFFF);
  const uint64_t uy = static_cast<uint64_t>(static_cast<int64_t>(gy) & 0x1FFFFF);
  const uint64_t uz = static_cast<uint64_t>(static_cast<int64_t>(gz) & 0x1FFFFF);
  return (ux << 42) | (uy << 21) | uz;
}
}  // namespace detail

/**
 * @brief Voxel-downsample 3D points on an axis-aligned cubic grid.
 */
inline std::vector<Point3f> voxelDownsample3D(
    const std::vector<Point3f>& points,
    double voxel_size_m) {
  if (voxel_size_m <= 1e-6 || points.empty()) {
    return points;
  }
  struct Accum {
    double sx{0.0};
    double sy{0.0};
    double sz{0.0};
    int count{0};
  };
  std::unordered_map<uint64_t, Accum> grid;
  grid.reserve(points.size());
  const double inv = 1.0 / voxel_size_m;
  for (const auto& pt : points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
      continue;
    }
    const int gx = static_cast<int>(std::floor(pt.x * inv));
    const int gy = static_cast<int>(std::floor(pt.y * inv));
    const int gz = static_cast<int>(std::floor(pt.z * inv));
    auto& acc = grid[detail::packCell3D(gx, gy, gz)];
    acc.sx += pt.x;
    acc.sy += pt.y;
    acc.sz += pt.z;
    acc.count += 1;
  }
  std::vector<Point3f> out;
  out.reserve(grid.size());
  for (const auto& kv : grid) {
    const double n = static_cast<double>(kv.second.count);
    out.push_back(Point3f{
        static_cast<float>(kv.second.sx / n),
        static_cast<float>(kv.second.sy / n),
        static_cast<float>(kv.second.sz / n)});
  }
  return out;
}

/**
 * @brief Filter 3D points in base_footprint (body box, z slice, XY range, 2D spatial outlier)
 *        and project into a 360/720-ray planar LaserScan plus voxel-filtered 3D cloud.
 */
inline ScanProjectionResult processPointsToScan(
    const std::vector<Point3f>& points,
    const LidarFilterConfig& cfg) {
  ScanProjectionResult res;
  res.raw_count = points.size();

  const int rays = std::max(1, cfg.num_rays);
  std::vector<Point3f> candidates;
  candidates.reserve(points.size());

  bool has_finite_point = false;
  for (const auto& pt : points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
      continue;
    }
    has_finite_point = true;
    if (std::abs(pt.x) < cfg.body_box_half_x &&
        std::abs(pt.y) < cfg.body_box_half_y) {
      continue;
    }
    if (pt.z < cfg.z_min || pt.z > cfg.z_max) {
      continue;
    }
    const double r = std::hypot(static_cast<double>(pt.x), static_cast<double>(pt.y));
    if (r < cfg.range_min || r > cfg.range_max) {
      continue;
    }
    candidates.push_back(pt);
  }
  if (!has_finite_point) {
    return res;
  }
  res.ranges.assign(static_cast<size_t>(rays), std::numeric_limits<float>::infinity());
  res.slice_box_count = candidates.size();

  if (cfg.outlier_filter_enabled && cfg.outlier_min_neighbors > 0 &&
      cfg.outlier_radius_m > 1e-6 && !candidates.empty()) {
    const double cell_size = cfg.outlier_radius_m;
    const double r2_lim = cfg.outlier_radius_m * cfg.outlier_radius_m;
    std::unordered_map<int64_t, std::vector<size_t>> grid;
    grid.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i) {
      const int gx = static_cast<int>(std::floor(candidates[i].x / cell_size));
      const int gy = static_cast<int>(std::floor(candidates[i].y / cell_size));
      grid[detail::packCell2D(gx, gy)].push_back(i);
    }

    res.filtered_points.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
      const auto& p = candidates[i];
      const int gx = static_cast<int>(std::floor(p.x / cell_size));
      const int gy = static_cast<int>(std::floor(p.y / cell_size));
      int neighbors = 0;
      for (int dx = -1; dx <= 1 && neighbors < cfg.outlier_min_neighbors; ++dx) {
        for (int dy = -1; dy <= 1 && neighbors < cfg.outlier_min_neighbors; ++dy) {
          auto it = grid.find(detail::packCell2D(gx + dx, gy + dy));
          if (it == grid.end()) continue;
          for (size_t j : it->second) {
            if (j == i) continue;
            const double ddx = static_cast<double>(candidates[j].x - p.x);
            const double ddy = static_cast<double>(candidates[j].y - p.y);
            if (ddx * ddx + ddy * ddy <= r2_lim) {
              ++neighbors;
              if (neighbors >= cfg.outlier_min_neighbors) break;
            }
          }
        }
      }
      if (neighbors >= cfg.outlier_min_neighbors) {
        res.filtered_points.push_back(p);
      } else {
        ++res.outlier_rejected_count;
      }
    }
  } else {
    res.filtered_points = std::move(candidates);
  }

  constexpr double kPi = 3.14159265358979323846;
  const double angle_min = -kPi;
  const double angle_inc = (2.0 * kPi) / static_cast<double>(rays);

  for (const auto& pt : res.filtered_points) {
    const double r = std::hypot(static_cast<double>(pt.x), static_cast<double>(pt.y));
    const double angle = std::atan2(static_cast<double>(pt.y), static_cast<double>(pt.x));
    int idx = static_cast<int>(std::floor((angle - angle_min) / angle_inc + 0.5));
    idx = ((idx % rays) + rays) % rays;
    if (static_cast<float>(r) < res.ranges[static_cast<size_t>(idx)]) {
      res.ranges[static_cast<size_t>(idx)] = static_cast<float>(r);
    }
  }

  for (float rng : res.ranges) {
    if (std::isfinite(rng)) {
      ++res.valid_rays;
    }
  }

  res.downsampled_points = voxelDownsample3D(res.filtered_points, cfg.obstacle_voxel_size_m);
  return res;
}

struct Cluster {
  double cx{0.0};
  double cy{0.0};
  double cz{0.0};
  double size_x{0.0};
  double size_y{0.0};
  double size_z{0.0};
  double radius{0.0};
  size_t point_count{0};
};

struct ObstacleClusterConfig {
  double voxel_size_m{0.06};
  double cluster_tolerance_m{0.24};
  int dbscan_min_neighbors{1};  // 1 -> Euclidean connected components; >=2 -> DBSCAN core filter
  int min_cluster_points{2};
  int max_cluster_points{300};
  double max_cluster_extent_m{1.10};

  double track_assoc_dist_m{0.85};
  double track_timeout_sec{0.85};
  double velocity_ema_alpha{0.50};
  int min_track_hits{3};
  double min_moving_speed_mps{0.15};
  double max_obstacle_speed_mps{3.00};
};

struct TrackHistorySample {
  double stamp_sec{0.0};
  double x{0.0};
  double y{0.0};
};

struct ObstacleTrack {
  int id{0};
  double birth_x{0.0};
  double birth_y{0.0};
  double birth_stamp_sec{0.0};
  double x{0.0};
  double y{0.0};
  double z{0.0};
  double vx{0.0};
  double vy{0.0};
  double radius{0.2};
  double size_z{0.4};
  int hits{1};
  double last_seen_sec{0.0};
  bool is_moving{false};
  std::deque<TrackHistorySample> history;
};

/**
 * @brief Voxel-downsample and extract bounded XY DBSCAN/Euclidean obstacle clusters.
 */
inline std::vector<Cluster> clusterObstaclesXY(
    const std::vector<Point3f>& points,
    const ObstacleClusterConfig& cfg) {
  std::vector<Cluster> clusters;
  if (points.empty()) return clusters;

  std::vector<Point3f> downsampled;
  if (cfg.voxel_size_m > 1e-6) {
    std::unordered_map<int64_t, Point3f> voxels;
    voxels.reserve(points.size());
    for (const auto& pt : points) {
      if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
        continue;
      }
      const int gx = static_cast<int>(std::floor(pt.x / cfg.voxel_size_m));
      const int gy = static_cast<int>(std::floor(pt.y / cfg.voxel_size_m));
      voxels.try_emplace(detail::packCell2D(gx, gy), pt);
    }
    downsampled.reserve(voxels.size());
    for (const auto& kv : voxels) {
      downsampled.push_back(kv.second);
    }
  } else {
    downsampled = points;
  }

  const double tol = std::max(1e-3, cfg.cluster_tolerance_m);
  const double tol2 = tol * tol;
  std::unordered_map<int64_t, std::vector<size_t>> grid;
  grid.reserve(downsampled.size());
  for (size_t i = 0; i < downsampled.size(); ++i) {
    const int gx = static_cast<int>(std::floor(downsampled[i].x / tol));
    const int gy = static_cast<int>(std::floor(downsampled[i].y / tol));
    grid[detail::packCell2D(gx, gy)].push_back(i);
  }

  auto regionQuery = [&](size_t idx) {
    std::vector<size_t> neighbors;
    const auto& p = downsampled[idx];
    const int gx = static_cast<int>(std::floor(p.x / tol));
    const int gy = static_cast<int>(std::floor(p.y / tol));
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        auto it = grid.find(detail::packCell2D(gx + dx, gy + dy));
        if (it == grid.end()) continue;
        for (size_t nb : it->second) {
          const double ddx = static_cast<double>(downsampled[nb].x - p.x);
          const double ddy = static_cast<double>(downsampled[nb].y - p.y);
          if (ddx * ddx + ddy * ddy <= tol2) {
            neighbors.push_back(nb);
          }
        }
      }
    }
    return neighbors;
  };

  std::vector<bool> visited(downsampled.size(), false);
  std::vector<bool> assigned(downsampled.size(), false);
  const int min_core_pts = std::max(1, cfg.dbscan_min_neighbors);

  for (size_t i = 0; i < downsampled.size(); ++i) {
    if (visited[i]) continue;
    visited[i] = true;

    std::vector<size_t> seeds = regionQuery(i);
    if (static_cast<int>(seeds.size()) < min_core_pts) {
      continue;
    }

    std::queue<size_t> q;
    std::vector<size_t> indices;
    assigned[i] = true;
    indices.push_back(i);
    for (size_t nb : seeds) {
      if (!assigned[nb]) {
        assigned[nb] = true;
        q.push(nb);
      }
    }

    while (!q.empty()) {
      const size_t curr = q.front();
      q.pop();
      indices.push_back(curr);
      if (!visited[curr]) {
        visited[curr] = true;
        std::vector<size_t> nbs = regionQuery(curr);
        if (static_cast<int>(nbs.size()) >= min_core_pts) {
          for (size_t nb : nbs) {
            if (!assigned[nb]) {
              assigned[nb] = true;
              q.push(nb);
            }
          }
        }
      }
    }

    if (static_cast<int>(indices.size()) < cfg.min_cluster_points ||
        static_cast<int>(indices.size()) > cfg.max_cluster_points) {
      continue;
    }

    double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    double min_z = std::numeric_limits<double>::infinity();
    double max_z = -std::numeric_limits<double>::infinity();

    for (size_t idx : indices) {
      const auto& p = downsampled[idx];
      sum_x += p.x;
      sum_y += p.y;
      sum_z += p.z;
      min_x = std::min(min_x, static_cast<double>(p.x));
      max_x = std::max(max_x, static_cast<double>(p.x));
      min_y = std::min(min_y, static_cast<double>(p.y));
      max_y = std::max(max_y, static_cast<double>(p.y));
      min_z = std::min(min_z, static_cast<double>(p.z));
      max_z = std::max(max_z, static_cast<double>(p.z));
    }

    const double sx = max_x - min_x;
    const double sy = max_y - min_y;
    const double sz = max_z - min_z;
    if (sx > cfg.max_cluster_extent_m || sy > cfg.max_cluster_extent_m) {
      continue;
    }

    Cluster c;
    const double n = static_cast<double>(indices.size());
    c.cx = sum_x / n;
    c.cy = sum_y / n;
    c.cz = sum_z / n;
    c.size_x = sx;
    c.size_y = sy;
    c.size_z = sz;
    c.radius = std::max(0.10, 0.5 * std::hypot(sx, sy));
    c.point_count = indices.size();
    clusters.push_back(c);
  }

  return clusters;
}

/**
 * @brief Multi-frame nearest-neighbor obstacle tracker with EMA velocity estimation.
 */
class ObstacleTracker {
 public:
  explicit ObstacleTracker(const ObstacleClusterConfig& cfg) : cfg_(cfg) {}

  void update(const std::vector<Cluster>& clusters, double stamp_sec) {
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(),
                       [&](const ObstacleTrack& t) {
                         return (stamp_sec - t.last_seen_sec) > cfg_.track_timeout_sec;
                       }),
        tracks_.end());

    std::vector<bool> cluster_matched(clusters.size(), false);
    std::vector<bool> track_matched(tracks_.size(), false);

    struct MatchPair {
      double dist;
      size_t track_idx;
      size_t cluster_idx;
    };
    std::vector<MatchPair> pairs;
    pairs.reserve(tracks_.size() * clusters.size());

    for (size_t ti = 0; ti < tracks_.size(); ++ti) {
      const double dt = std::max(0.0, stamp_sec - tracks_[ti].last_seen_sec);
      const double pred_x = tracks_[ti].x + tracks_[ti].vx * dt;
      const double pred_y = tracks_[ti].y + tracks_[ti].vy * dt;
      for (size_t ci = 0; ci < clusters.size(); ++ci) {
        const double d = std::hypot(clusters[ci].cx - pred_x, clusters[ci].cy - pred_y);
        if (d <= cfg_.track_assoc_dist_m) {
          pairs.push_back(MatchPair{d, ti, ci});
        }
      }
    }

    std::sort(pairs.begin(), pairs.end(),
              [](const MatchPair& a, const MatchPair& b) { return a.dist < b.dist; });

    for (const auto& mp : pairs) {
      if (track_matched[mp.track_idx] || cluster_matched[mp.cluster_idx]) {
        continue;
      }
      track_matched[mp.track_idx] = true;
      cluster_matched[mp.cluster_idx] = true;

      auto& tr = tracks_[mp.track_idx];
      const auto& cl = clusters[mp.cluster_idx];
      const double dt = stamp_sec - tr.last_seen_sec;
      if (dt > 1e-3) {
        const double raw_vx = (cl.cx - tr.x) / dt;
        const double raw_vy = (cl.cy - tr.y) / dt;
        const double alpha = std::clamp(cfg_.velocity_ema_alpha, 0.0, 1.0);
        const double raw_spd = std::hypot(raw_vx, raw_vy);
        if (raw_spd > cfg_.max_obstacle_speed_mps && raw_spd > 1e-6) {
          // Attenuate instantaneous cluster-split/edge-jump velocity spikes.
          const double step_scale = (0.35 * cfg_.max_obstacle_speed_mps) / raw_spd;
          tr.vx = alpha * (raw_vx * step_scale) + (1.0 - alpha) * tr.vx;
          tr.vy = alpha * (raw_vy * step_scale) + (1.0 - alpha) * tr.vy;
        } else {
          tr.vx = alpha * raw_vx + (1.0 - alpha) * tr.vx;
          tr.vy = alpha * raw_vy + (1.0 - alpha) * tr.vy;
        }

        const double spd = std::hypot(tr.vx, tr.vy);
        if (spd > cfg_.max_obstacle_speed_mps && spd > 1e-6) {
          const double scale = cfg_.max_obstacle_speed_mps / spd;
          tr.vx *= scale;
          tr.vy *= scale;
        }
      }
      tr.x = cl.cx;
      tr.y = cl.cy;
      tr.z = cl.cz;
      tr.radius = cl.radius;
      tr.size_z = std::max(0.20, cl.size_z);
      tr.hits += 1;
      tr.last_seen_sec = stamp_sec;
      tr.history.push_back(TrackHistorySample{stamp_sec, tr.x, tr.y});
      // Keep an ~0.85-1.2 s sliding displacement anchor so reciprocating obstacles returning
      // near their birth coordinates remain classified as moving while static jitter stays gated.
      while (tr.history.size() > 2 && (stamp_sec - tr.history[1].stamp_sec) >= 0.85) {
        tr.history.pop_front();
      }
      const double spd = std::hypot(tr.vx, tr.vy);
      const auto& anchor = tr.history.front();
      const double win_disp = std::hypot(tr.x - anchor.x, tr.y - anchor.y);
      const double win_age = std::max(0.1, stamp_sec - anchor.stamp_sec);
      const double win_speed = win_disp / win_age;
      tr.is_moving =
          (tr.hits >= cfg_.min_track_hits) &&
          (spd >= cfg_.min_moving_speed_mps) &&
          (win_disp >= 0.16) &&
          (win_speed >= 0.14);
    }

    for (size_t ci = 0; ci < clusters.size(); ++ci) {
      if (cluster_matched[ci]) continue;
      ObstacleTrack nt;
      nt.id = next_id_++;
      nt.birth_x = clusters[ci].cx;
      nt.birth_y = clusters[ci].cy;
      nt.birth_stamp_sec = stamp_sec;
      nt.x = clusters[ci].cx;
      nt.y = clusters[ci].cy;
      nt.z = clusters[ci].cz;
      nt.radius = clusters[ci].radius;
      nt.size_z = std::max(0.20, clusters[ci].size_z);
      nt.hits = 1;
      nt.last_seen_sec = stamp_sec;
      nt.is_moving = false;
      nt.history.push_back(TrackHistorySample{stamp_sec, nt.x, nt.y});
      tracks_.push_back(nt);
    }

    // Do not continue broadcasting stale unmatched tracks as active moving obstacles.
    for (auto& tr : tracks_) {
      if ((stamp_sec - tr.last_seen_sec) > 0.22) {
        tr.is_moving = false;
        tr.vx *= 0.6;
        tr.vy *= 0.6;
      }
    }
  }

  const std::vector<ObstacleTrack>& tracks() const { return tracks_; }

 private:
  ObstacleClusterConfig cfg_;
  std::vector<ObstacleTrack> tracks_;
  int next_id_{1};
};

}  // namespace go2_fusion
