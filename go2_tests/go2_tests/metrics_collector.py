"""ROS 2 live telemetry collector and quantitative KPI computation for E2E benchmarks."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import PoseArray, PoseStamped, Twist
from go2_interfaces.msg import (
    BehaviorState,
    GestureCommand,
    SafetyStatus,
    SystemMetrics,
    TargetArray,
    TargetState,
)
from go2_interfaces.srv import SafetyEstop, SetTargetLock, SetTrackingMode
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String

from go2_tests.contracts import StaticObstacle2D, robot_clearance_to_obstacles


def _quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _stamp_key(stamp: Any) -> Tuple[int, int]:
    return (int(stamp.sec), int(stamp.nanosec))


def _stamp_sec(key: Tuple[int, int]) -> float:
    return key[0] + key[1] * 1e-9


@dataclass
class SamplePoint:
    """Time-aligned telemetry sample captured during a benchmark window."""

    wall_sec: float
    sim_sec: float
    odom_xyyaw: Optional[Tuple[float, float, float]] = None
    odom_speed: Optional[float] = None
    target_gt_xy: Optional[Tuple[float, float]] = None
    distractor_gt_xy: Optional[Tuple[float, float]] = None
    target_stamp_sec: Optional[float] = None
    target_dist: Optional[float] = None
    target_bearing: Optional[float] = None
    target_valid: bool = False
    target_id: int = -1
    reid_sim: float = 0.0
    behavior_state: int = -1
    behavior_locked_id: int = -1
    cmd_vx: float = 0.0
    cmd_wz: float = 0.0
    cmd_speed: float = 0.0
    clearance_m: float = float('inf')


class BenchmarkMonitorNode(Node):
    """Subscribes to all canonical ROS 2 streams and computes quantitative E2E metrics."""

    def __init__(self, use_sim_time: bool = True) -> None:
        super().__init__('qa_benchmark_monitor')
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', use_sim_time)
        else:
            from rclpy.parameter import Parameter
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, bool(use_sim_time))])

        self._lock = threading.Lock()
        self._recording = False
        self._static_obstacles: List[StaticObstacle2D] = []
        self._dynamic_radii: List[float] = []

        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        cmd_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.create_subscription(Image, '/camera/image_raw', self._on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self._on_odom, reliable_qos)
        self.create_subscription(PoseStamped, '/sim/target_gt', self._on_target_gt, reliable_qos)
        self.create_subscription(PoseArray, '/sim/obstacles_gt', self._on_obstacles_gt, reliable_qos)
        self.create_subscription(TargetArray, '/perception/detections', self._on_detections, cmd_qos)
        self.create_subscription(TargetState, '/perception/target', self._on_target, cmd_qos)
        self.create_subscription(TargetState, '/behavior/predicted_target', self._on_predicted, cmd_qos)
        self.create_subscription(BehaviorState, '/behavior/state', self._on_behavior, reliable_qos)
        self.create_subscription(SafetyStatus, '/safety/status', self._on_safety, reliable_qos)
        self.create_subscription(GestureCommand, '/perception/gesture', self._on_gesture, cmd_qos)
        self.create_subscription(Twist, '/control/cmd_vel', self._on_control_cmd, cmd_qos)
        self.create_subscription(Twist, '/cmd_vel', self._on_cmd_vel, cmd_qos)
        self.create_subscription(SystemMetrics, '/dashboard/metrics', self._on_metrics, reliable_qos)
        self.create_subscription(String, '/navigation/status', self._on_nav_status, reliable_qos)
        self.create_subscription(String, '/driver/sport_status', self._on_sport_status, reliable_qos)

        self.traj_pub = self.create_publisher(String, '/sim/trajectory_cmd', 10)
        self.mock_lm_pub = self.create_publisher(String, '/interaction/mock_landmarks', 10)

        self.lock_cli = self.create_client(SetTargetLock, '/behavior/set_target_lock')
        self.mode_cli = self.create_client(SetTrackingMode, '/behavior/set_tracking_mode')
        self.estop_cli = self.create_client(SafetyEstop, '/safety/estop')
        self.set_entity_cli = self.create_client(SetEntityState, '/gazebo/set_entity_state')

        self._reset_counters_locked()

    def _reset_counters_locked(self) -> None:
        self.counts: Dict[str, int] = {
            'camera': 0,
            'scan': 0,
            'odom': 0,
            'target_gt': 0,
            'obstacles_gt': 0,
            'detections': 0,
            'target': 0,
            'predicted': 0,
            'behavior': 0,
            'safety': 0,
            'gesture': 0,
            'control_cmd': 0,
            'cmd_vel': 0,
            'dashboard_metrics': 0,
            'nav_status': 0,
            'sport_status': 0,
        }
        self.latest_odom: Optional[Tuple[float, float, float, float, float, float]] = None
        self.latest_target_gt: Optional[Tuple[float, float]] = None
        self._target_gt_stamp_sec: Optional[float] = None
        self.latest_obstacles_gt: List[Tuple[float, float]] = []
        self._obstacles_gt_stamp_sec: Optional[float] = None
        self._actor_pose_pair: Optional[Tuple[float, Tuple[float, float], Tuple[float, float]]] = None
        self.latest_detections: Optional[TargetArray] = None
        self.latest_target: Optional[TargetState] = None
        self.latest_behavior: Optional[BehaviorState] = None
        self.latest_safety: Optional[SafetyStatus] = None
        self.latest_cmd_vel: Optional[Tuple[float, float, float]] = None
        self.latest_control_cmd: Optional[Tuple[float, float, float]] = None
        self.latest_metrics: Optional[SystemMetrics] = None
        self.latest_nav_status: str = ''
        self.latest_sport_status: str = ''
        self.triggered_gestures: List[Tuple[int, str, float]] = []

        self.samples: List[SamplePoint] = []
        self.behavior_history: List[int] = []
        self.safety_history: List[Tuple[bool, bool, bool, bool, int]] = []
        self.det_wall_times: List[float] = []
        self.cmd_wall_times: List[float] = []
        self.dash_visual_fps: List[float] = []
        self.dash_control_hz: List[float] = []
        self.dash_latency_ms: List[float] = []
        self.dash_dist_err_m: List[float] = []

        self._img_wall_by_stamp: Dict[Tuple[int, int], float] = {}
        self._det_wall_by_stamp: Dict[Tuple[int, int], float] = {}
        self._pending_target_wall: Optional[Tuple[float, Optional[float], Optional[float]]] = None
        self.cam_to_det_latencies_ms: List[float] = []
        self.det_to_fusion_latencies_ms: List[float] = []
        self.e2e_control_latencies_ms: List[float] = []
        self._fused_distances: Dict[Tuple[int, int], float] = {}
        self.window_start_wall: Optional[float] = None
        self.window_start_sim: Optional[float] = None

    def sim_time_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def start_window(
        self,
        static_obstacles: Sequence[StaticObstacle2D] = (),
        dynamic_radii: Sequence[float] = (),
    ) -> None:
        with self._lock:
            self._static_obstacles = list(static_obstacles)
            self._dynamic_radii = list(dynamic_radii)
            self._reset_counters_locked()
            self._recording = True
            self.window_start_wall = time.monotonic()
            self.window_start_sim = self.sim_time_sec()

    def stop_window(self) -> None:
        with self._lock:
            self._recording = False

    def _record_sample_locked(self) -> None:
        if not self._recording:
            return
        now_w = time.monotonic()
        now_s = self.sim_time_sec()
        odom_xyyaw = None
        odom_spd = None
        clearance = float('inf')
        if self.latest_odom is not None:
            rx, ry, ryaw, vx, vy, wz = self.latest_odom
            odom_xyyaw = (rx, ry, ryaw)
            odom_spd = math.hypot(vx, vy)
            dyn_circles = []
            for idx, (ox, oy) in enumerate(self.latest_obstacles_gt):
                rad = self._dynamic_radii[idx] if idx < len(self._dynamic_radii) else 0.25
                dyn_circles.append((ox, oy, rad))
            if self._static_obstacles or dyn_circles:
                clearance = robot_clearance_to_obstacles(
                    rx, ry, ryaw, self._static_obstacles, dyn_circles
                )

        cmd_vx = self.latest_cmd_vel[0] if self.latest_cmd_vel else 0.0
        cmd_wz = self.latest_cmd_vel[2] if self.latest_cmd_vel else 0.0
        cmd_spd = math.hypot(self.latest_cmd_vel[0], self.latest_cmd_vel[1]) if self.latest_cmd_vel else 0.0

        target_stamp_sec = None
        if self.latest_target is not None:
            target_stamp_sec = _stamp_sec(_stamp_key(self.latest_target.header.stamp))

        target_gt_xy = self.latest_target_gt
        distractor_gt_xy = None
        if (
            self._dynamic_radii
            and self._actor_pose_pair is not None
            and target_stamp_sec is not None
            and abs(target_stamp_sec - self._actor_pose_pair[0]) <= 0.25
        ):
            _, target_gt_xy, distractor_gt_xy = self._actor_pose_pair

        self.samples.append(
            SamplePoint(
                wall_sec=now_w,
                sim_sec=now_s,
                odom_xyyaw=odom_xyyaw,
                odom_speed=odom_spd,
                target_gt_xy=target_gt_xy,
                distractor_gt_xy=distractor_gt_xy,
                target_stamp_sec=target_stamp_sec,
                target_dist=float(self.latest_target.distance) if self.latest_target else None,
                target_bearing=float(self.latest_target.bearing) if self.latest_target else None,
                target_valid=bool(self.latest_target.distance_valid) if self.latest_target else False,
                target_id=int(self.latest_target.target_id) if self.latest_target else -1,
                reid_sim=float(self.latest_target.reid_similarity) if self.latest_target else 0.0,
                behavior_state=int(self.latest_behavior.state) if self.latest_behavior else -1,
                behavior_locked_id=int(self.latest_behavior.locked_target_id) if self.latest_behavior else -1,
                cmd_vx=cmd_vx,
                cmd_wz=cmd_wz,
                cmd_speed=cmd_spd,
                clearance_m=clearance,
            )
        )

    def _on_image(self, msg: Image) -> None:
        now_w = time.monotonic()
        with self._lock:
            self.counts['camera'] += 1
            key = _stamp_key(msg.header.stamp)
            self._img_wall_by_stamp[key] = now_w
            if len(self._img_wall_by_stamp) > 200:
                oldest = next(iter(self._img_wall_by_stamp))
                self._img_wall_by_stamp.pop(oldest, None)

    def _on_scan(self, _msg: LaserScan) -> None:
        with self._lock:
            self.counts['scan'] += 1

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        tw = msg.twist.twist
        yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)
        with self._lock:
            self.counts['odom'] += 1
            self.latest_odom = (float(p.x), float(p.y), yaw, float(tw.linear.x), float(tw.linear.y), float(tw.angular.z))
            self._record_sample_locked()

    def _on_target_gt(self, msg: PoseStamped) -> None:
        with self._lock:
            self.counts['target_gt'] += 1
            self.latest_target_gt = (float(msg.pose.position.x), float(msg.pose.position.y))
            self._target_gt_stamp_sec = _stamp_sec(_stamp_key(msg.header.stamp))
            self._update_actor_pose_pair_locked()

    def _on_obstacles_gt(self, msg: PoseArray) -> None:
        with self._lock:
            self.counts['obstacles_gt'] += 1
            self.latest_obstacles_gt = [(float(p.position.x), float(p.position.y)) for p in msg.poses]
            self._obstacles_gt_stamp_sec = _stamp_sec(_stamp_key(msg.header.stamp))
            self._update_actor_pose_pair_locked()

    def _update_actor_pose_pair_locked(self) -> None:
        # Scenario 5 publishes the distractor first, stamped together with the target.
        # Retain the previous complete pair while either topic delivers a newer pose.
        stamp = self._target_gt_stamp_sec
        if (
            stamp is not None and stamp == self._obstacles_gt_stamp_sec
            and self.latest_target_gt is not None and self.latest_obstacles_gt
        ):
            self._actor_pose_pair = (stamp, self.latest_target_gt, self.latest_obstacles_gt[0])

    def _on_detections(self, msg: TargetArray) -> None:
        now_w = time.monotonic()
        with self._lock:
            self.counts['detections'] += 1
            self.latest_detections = msg
            if self._recording:
                self.det_wall_times.append(now_w)
            key = _stamp_key(msg.header.stamp)
            self._det_wall_by_stamp[key] = now_w
            if len(self._det_wall_by_stamp) > 200:
                oldest = next(iter(self._det_wall_by_stamp))
                self._det_wall_by_stamp.pop(oldest, None)
            img_w = self._img_wall_by_stamp.get(key)
            if self._recording and img_w is not None and 0.0 <= (now_w - img_w) <= 2.0:
                self.cam_to_det_latencies_ms.append((now_w - img_w) * 1000.0)

    def _on_target(self, msg: TargetState) -> None:
        now_w = time.monotonic()
        with self._lock:
            self.counts['target'] += 1
            self.latest_target = msg
            key = _stamp_key(msg.header.stamp)
            det_w = self._det_wall_by_stamp.get(key)
            img_w = self._img_wall_by_stamp.get(key)
            if self._recording:
                distance = float(msg.distance)
                if (
                    msg.distance_valid and math.isfinite(distance) and distance > 0.0
                    and self.window_start_sim is not None and _stamp_sec(key) >= self.window_start_sim
                ):
                    self._fused_distances[key] = distance
                if det_w is not None and 0.0 <= (now_w - det_w) <= 2.0:
                    self.det_to_fusion_latencies_ms.append((now_w - det_w) * 1000.0)
                if img_w is not None:
                    self._pending_target_wall = (now_w, img_w, det_w)

    def _on_predicted(self, _msg: TargetState) -> None:
        with self._lock:
            self.counts['predicted'] += 1

    def _on_behavior(self, msg: BehaviorState) -> None:
        with self._lock:
            self.counts['behavior'] += 1
            self.latest_behavior = msg
            if self._recording:
                st = int(msg.state)
                if not self.behavior_history or self.behavior_history[-1] != st:
                    self.behavior_history.append(st)

    def _on_safety(self, msg: SafetyStatus) -> None:
        with self._lock:
            self.counts['safety'] += 1
            self.latest_safety = msg
            if self._recording:
                sig = (
                    bool(msg.estop_active),
                    bool(msg.safe_to_move),
                    bool(msg.cmd_timeout),
                    bool(msg.sensor_timeout),
                    int(msg.risk_level),
                )
                if not self.safety_history or self.safety_history[-1] != sig:
                    self.safety_history.append(sig)

    def _on_gesture(self, msg: GestureCommand) -> None:
        with self._lock:
            self.counts['gesture'] += 1
            if msg.triggered:
                self.triggered_gestures.append(
                    (int(msg.gesture_code), str(msg.gesture_name), time.monotonic())
                )

    def _on_control_cmd(self, msg: Twist) -> None:
        with self._lock:
            self.counts['control_cmd'] += 1
            self.latest_control_cmd = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))

    def _on_cmd_vel(self, msg: Twist) -> None:
        now_w = time.monotonic()
        with self._lock:
            self.counts['cmd_vel'] += 1
            self.latest_cmd_vel = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
            if self._recording:
                self.cmd_wall_times.append(now_w)
                if self._pending_target_wall is not None:
                    _tgt_w, img_w, _det_w = self._pending_target_wall
                    if img_w is not None and 0.0 <= (now_w - img_w) <= 2.5:
                        self.e2e_control_latencies_ms.append((now_w - img_w) * 1000.0)
                    self._pending_target_wall = None

    def _on_metrics(self, msg: SystemMetrics) -> None:
        with self._lock:
            self.counts['dashboard_metrics'] += 1
            self.latest_metrics = msg
            if self._recording:
                if msg.visual_fps > 0.0:
                    self.dash_visual_fps.append(float(msg.visual_fps))
                if msg.control_hz > 0.0:
                    self.dash_control_hz.append(float(msg.control_hz))
                if msg.pipeline_latency_ms > 0.0:
                    self.dash_latency_ms.append(float(msg.pipeline_latency_ms))
                if math.isfinite(msg.distance_error_m):
                    self.dash_dist_err_m.append(float(msg.distance_error_m))

    def _on_nav_status(self, msg: String) -> None:
        with self._lock:
            self.counts['nav_status'] += 1
            self.latest_nav_status = str(msg.data)

    def _on_sport_status(self, msg: String) -> None:
        with self._lock:
            self.counts['sport_status'] += 1
            self.latest_sport_status = str(msg.data)

    def summarize_window(self, d_ref: float = 1.20, target_radius_m: float = 0.24) -> Dict[str, Any]:
        """Compute quantitative statistics over the recorded window."""
        with self._lock:
            samples = list(self.samples)
            det_t = list(self.det_wall_times)
            cmd_t = list(self.cmd_wall_times)
            lat_cam_det = list(self.cam_to_det_latencies_ms)
            lat_det_fus = list(self.det_to_fusion_latencies_ms)
            lat_e2e = list(self.e2e_control_latencies_ms)
            dash_fps = list(self.dash_visual_fps)
            dash_hz = list(self.dash_control_hz)
            dash_lat = list(self.dash_latency_ms)
            beh_hist = list(self.behavior_history)
            counts = dict(self.counts)
            fused_distances = list(self._fused_distances.values())

        def _rate(ts: List[float]) -> float:
            if len(ts) < 2:
                return 0.0
            span = ts[-1] - ts[0]
            return round((len(ts) - 1) / span, 2) if span > 1e-3 else 0.0

        def _mean(vals: List[float]) -> float:
            return round(sum(vals) / len(vals), 3) if vals else 0.0

        valid_dist_errs = [abs(distance - d_ref) for distance in fused_distances]
        gt_surface_errs = [
            abs(math.hypot(s.target_gt_xy[0] - s.odom_xyyaw[0], s.target_gt_xy[1] - s.odom_xyyaw[1]) - target_radius_m - d_ref)
            for s in samples
            if s.target_gt_xy is not None and s.odom_xyyaw is not None
        ]
        abs_bearings = [
            abs(s.target_bearing)
            for s in samples
            if s.target_bearing is not None and s.behavior_state == BehaviorState.STATE_TRACKING
        ]
        clearances = [s.clearance_m for s in samples if math.isfinite(s.clearance_m)]
        collisions = sum(1 for c in clearances if c < 0.0)
        odom_pts = [s.odom_xyyaw for s in samples if s.odom_xyyaw is not None]
        disp_m = 0.0
        max_abs_y = 0.0
        yaw_span = 0.0
        if len(odom_pts) >= 2:
            x0, y0, yaw0 = odom_pts[0]
            x1, y1, _ = odom_pts[-1]
            disp_m = math.hypot(x1 - x0, y1 - y0)
            max_abs_y = max(abs(p[1]) for p in odom_pts)
            yaws = [p[2] for p in odom_pts]
            yaw_span = max(yaws) - min(yaws)

        tracked_samples = sum(1 for s in samples if s.behavior_state == BehaviorState.STATE_TRACKING)
        tracked_ratio = round(tracked_samples / len(samples), 3) if samples else 0.0

        return {
            'samples': len(samples),
            'visual_fps': _rate(det_t),
            'dashboard_visual_fps': _mean(dash_fps),
            'control_hz': _rate(cmd_t),
            'dashboard_control_hz': _mean(dash_hz),
            'camera_to_perception_ms': _mean(lat_cam_det),
            'perception_to_fusion_ms': _mean(lat_det_fus),
            'perception_to_control_ms': _mean(lat_e2e),
            'dashboard_latency_ms': _mean(dash_lat),
            'avg_fused_distance_error_m': _mean(valid_dist_errs) if valid_dist_errs else None,
            'max_fused_distance_error_m': round(max(valid_dist_errs), 3) if valid_dist_errs else None,
            'fused_distance_frames': len(valid_dist_errs),
            'avg_gt_surface_distance_error_m': _mean(gt_surface_errs),
            'avg_abs_bearing_rad': _mean(abs_bearings),
            'robot_displacement_m': round(disp_m, 3),
            'max_abs_y_m': round(max_abs_y, 3),
            'yaw_span_rad': round(yaw_span, 3),
            'tracked_ratio': tracked_ratio,
            'behavior_states_visited': beh_hist,
            'min_obstacle_clearance_m': round(min(clearances), 3) if clearances else None,
            'collision_samples': collisions,
            'counts': counts,
        }
