"""ROS 2 Behavior Manager Node publishing /behavior/state and /behavior/predicted_target."""

from __future__ import annotations

import math
from typing import List, Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from go2_interfaces.msg import (
    BehaviorState,
    GestureCommand,
    SafetyStatus,
    TargetArray,
    TargetState,
)
from go2_interfaces.srv import SetTargetLock, SetTrackingMode
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo

from .behavior_logic import (
    BehaviorConfig,
    BehaviorSupervisor,
    GestureRecord,
    SafetyRecord,
)
from .kalman_predictor import yaw_from_quaternion
from .reid_matcher import ReIDMatchConfig, TargetRecord


def _msg_to_target_record(msg: TargetState, now: float) -> TargetRecord:
    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    return TargetRecord(
        target_id=int(msg.target_id),
        class_name=str(msg.class_name),
        confidence=float(msg.confidence),
        bbox=(float(msg.bbox[0]), float(msg.bbox[1]), float(msg.bbox[2]), float(msg.bbox[3])),
        center_x=float(msg.center_x),
        center_y=float(msg.center_y),
        distance=float(msg.distance),
        bearing=float(msg.bearing),
        velocity=(float(msg.velocity.x), float(msg.velocity.y), float(msg.velocity.z)),
        position_3d=(float(msg.position_3d.x), float(msg.position_3d.y), float(msg.position_3d.z)),
        distance_valid=bool(msg.distance_valid),
        tracking_status=int(msg.tracking_status),
        reid_similarity=float(msg.reid_similarity),
        timestamp=stamp if stamp > 0.0 else float(now),
    )


def _target_record_to_msg(rec: TargetRecord, stamp_msg) -> TargetState:
    msg = TargetState()
    msg.header.stamp = stamp_msg
    msg.header.frame_id = 'base_footprint'
    msg.target_id = int(rec.target_id)
    msg.class_name = str(rec.class_name)
    msg.confidence = float(rec.confidence)
    msg.bbox = [float(v) for v in rec.bbox]
    msg.center_x = float(rec.center_x)
    msg.center_y = float(rec.center_y)
    msg.distance = float(rec.distance)
    msg.bearing = float(rec.bearing)
    msg.velocity.x = float(rec.velocity[0])
    msg.velocity.y = float(rec.velocity[1])
    msg.velocity.z = float(rec.velocity[2])
    msg.position_3d.x = float(rec.position_3d[0])
    msg.position_3d.y = float(rec.position_3d[1])
    msg.position_3d.z = float(rec.position_3d[2])
    msg.distance_valid = bool(rec.distance_valid)
    msg.tracking_status = int(rec.tracking_status)
    msg.reid_similarity = float(rec.reid_similarity)
    return msg


class BehaviorManagerNode(Node):
    """ROS 2 node wrapping BehaviorSupervisor at 20 Hz with target lock & mode services."""

    def __init__(self, node_name: str = 'behavior_manager_node') -> None:
        super().__init__(node_name)
        cfg = self._load_config()
        self.supervisor = BehaviorSupervisor(cfg)
        self._last_logged_state: Optional[int] = None
        self._last_logged_id: Optional[int] = None

        qos_perception = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        qos_status = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.create_subscription(
            TargetArray, '/perception/detections', self._on_detections, qos_perception
        )
        self.create_subscription(
            TargetState, '/perception/target', self._on_fused_target, qos_perception
        )
        self.create_subscription(
            GestureCommand, '/perception/gesture', self._on_gesture, qos_perception
        )
        self.create_subscription(
            SafetyStatus, '/safety/status', self._on_safety_status, qos_status
        )
        self.create_subscription(Odometry, '/odom', self._on_odom, qos_status)
        self.create_subscription(
            CameraInfo, '/camera/camera_info', self._on_camera_info, qos_sensor
        )

        self._state_pub = self.create_publisher(BehaviorState, '/behavior/state', qos_status)
        self._pred_pub = self.create_publisher(
            TargetState, '/behavior/predicted_target', qos_perception
        )

        self.create_service(SetTargetLock, '/behavior/set_target_lock', self._srv_set_target_lock)
        self.create_service(
            SetTrackingMode, '/behavior/set_tracking_mode', self._srv_set_tracking_mode
        )

        period = 1.0 / max(1.0, float(cfg.tick_hz))
        self._timer = self.create_timer(period, self._on_timer)
        self.get_logger().info(
            f'BehaviorManagerNode started @ {cfg.tick_hz:.1f} Hz '
            f'(auto_lock_on_start={cfg.auto_lock_on_start}, '
            f'reid_thresh={cfg.reid.reid_reacquire_thresh:.2f})'
        )

    def _load_config(self) -> BehaviorConfig:
        defaults = BehaviorConfig()
        reid_defaults = ReIDMatchConfig()

        self.declare_parameter('tick_hz', defaults.tick_hz)
        self.declare_parameter('default_target_class', defaults.default_target_class)
        self.declare_parameter('auto_lock_on_start', defaults.auto_lock_on_start)
        self.declare_parameter('detection_stale_sec', defaults.detection_stale_sec)
        self.declare_parameter('occlusion_enter_sec', defaults.occlusion_enter_sec)
        self.declare_parameter('occlusion_predict_sec', defaults.occlusion_predict_sec)
        self.declare_parameter('search_timeout_sec', defaults.search_timeout_sec)
        self.declare_parameter('search_sweep_half_sec', defaults.search_sweep_half_sec)
        self.declare_parameter('search_default_bearing_rad', defaults.search_default_bearing_rad)
        self.declare_parameter('clear_lock_on_search_timeout', defaults.clear_lock_on_search_timeout)
        self.declare_parameter('park_after_search_timeout', defaults.park_after_search_timeout)
        self.declare_parameter('clear_lock_on_estop', defaults.clear_lock_on_estop)
        self.declare_parameter('require_safety_status', defaults.require_safety_status)
        self.declare_parameter('safety_stale_sec', defaults.safety_stale_sec)
        self.declare_parameter('safety_hold_timeout_sec', defaults.safety_hold_timeout_sec)
        self.declare_parameter('reid_switch_min_missing_sec', defaults.reid_switch_min_missing_sec)
        self.declare_parameter('distractor_memory_sec', defaults.distractor_memory_sec)
        self.declare_parameter('point_select_starts_tracking', defaults.point_select_starts_tracking)
        self.declare_parameter('kalman_process_noise_pos', defaults.kalman_process_noise_pos)
        self.declare_parameter('kalman_process_noise_vel', defaults.kalman_process_noise_vel)
        self.declare_parameter('kalman_measurement_noise_pos', defaults.kalman_measurement_noise_pos)
        self.declare_parameter('kalman_vel_decay_per_sec', defaults.kalman_vel_decay_per_sec)
        self.declare_parameter('kalman_max_speed_mps', defaults.kalman_max_speed_mps)
        self.declare_parameter('kalman_min_predict_dist_m', defaults.kalman_min_predict_dist_m)
        self.declare_parameter('kalman_max_predict_dist_m', defaults.kalman_max_predict_dist_m)

        self.declare_parameter('reid_reacquire_thresh', reid_defaults.reid_reacquire_thresh)
        self.declare_parameter('min_track_confidence', reid_defaults.min_track_confidence)
        self.declare_parameter('min_reacquire_confidence', reid_defaults.min_reacquire_confidence)
        self.declare_parameter('require_reid_for_id_switch', reid_defaults.require_reid_for_id_switch)
        self.declare_parameter('kinematic_gate_expire_sec', reid_defaults.kinematic_gate_expire_sec)
        self.declare_parameter('reacquire_base_jump_m', reid_defaults.reacquire_base_jump_m)
        self.declare_parameter('reacquire_max_speed_mps', reid_defaults.reacquire_max_speed_mps)
        self.declare_parameter('reacquire_base_bearing_rad', reid_defaults.reacquire_base_bearing_rad)
        self.declare_parameter('reacquire_bearing_rate_rad_s', reid_defaults.reacquire_bearing_rate_rad_s)
        self.declare_parameter('min_bbox_area_ratio', reid_defaults.min_bbox_area_ratio)
        self.declare_parameter('max_bbox_area_ratio', reid_defaults.max_bbox_area_ratio)
        self.declare_parameter('image_width', reid_defaults.image_width)
        self.declare_parameter('image_height', reid_defaults.image_height)
        self.declare_parameter('point_bbox_margin_norm', reid_defaults.point_bbox_margin_norm)
        self.declare_parameter('point_max_dist_norm', reid_defaults.point_max_dist_norm)

        reid_cfg = ReIDMatchConfig(
            reid_reacquire_thresh=float(self.get_parameter('reid_reacquire_thresh').value),
            min_track_confidence=float(self.get_parameter('min_track_confidence').value),
            min_reacquire_confidence=float(self.get_parameter('min_reacquire_confidence').value),
            require_reid_for_id_switch=bool(self.get_parameter('require_reid_for_id_switch').value),
            kinematic_gate_expire_sec=float(self.get_parameter('kinematic_gate_expire_sec').value),
            reacquire_base_jump_m=float(self.get_parameter('reacquire_base_jump_m').value),
            reacquire_max_speed_mps=float(self.get_parameter('reacquire_max_speed_mps').value),
            reacquire_base_bearing_rad=float(self.get_parameter('reacquire_base_bearing_rad').value),
            reacquire_bearing_rate_rad_s=float(self.get_parameter('reacquire_bearing_rate_rad_s').value),
            min_bbox_area_ratio=float(self.get_parameter('min_bbox_area_ratio').value),
            max_bbox_area_ratio=float(self.get_parameter('max_bbox_area_ratio').value),
            image_width=float(self.get_parameter('image_width').value),
            image_height=float(self.get_parameter('image_height').value),
            point_bbox_margin_norm=float(self.get_parameter('point_bbox_margin_norm').value),
            point_max_dist_norm=float(self.get_parameter('point_max_dist_norm').value),
        )

        return BehaviorConfig(
            tick_hz=float(self.get_parameter('tick_hz').value),
            default_target_class=str(self.get_parameter('default_target_class').value),
            auto_lock_on_start=bool(self.get_parameter('auto_lock_on_start').value),
            detection_stale_sec=float(self.get_parameter('detection_stale_sec').value),
            occlusion_enter_sec=float(self.get_parameter('occlusion_enter_sec').value),
            occlusion_predict_sec=float(self.get_parameter('occlusion_predict_sec').value),
            search_timeout_sec=float(self.get_parameter('search_timeout_sec').value),
            search_sweep_half_sec=float(self.get_parameter('search_sweep_half_sec').value),
            search_default_bearing_rad=float(self.get_parameter('search_default_bearing_rad').value),
            clear_lock_on_search_timeout=bool(self.get_parameter('clear_lock_on_search_timeout').value),
            park_after_search_timeout=bool(self.get_parameter('park_after_search_timeout').value),
            clear_lock_on_estop=bool(self.get_parameter('clear_lock_on_estop').value),
            require_safety_status=bool(self.get_parameter('require_safety_status').value),
            safety_stale_sec=float(self.get_parameter('safety_stale_sec').value),
            safety_hold_timeout_sec=float(self.get_parameter('safety_hold_timeout_sec').value),
            reid_switch_min_missing_sec=float(self.get_parameter('reid_switch_min_missing_sec').value),
            distractor_memory_sec=float(self.get_parameter('distractor_memory_sec').value),
            point_select_starts_tracking=bool(self.get_parameter('point_select_starts_tracking').value),
            kalman_process_noise_pos=float(self.get_parameter('kalman_process_noise_pos').value),
            kalman_process_noise_vel=float(self.get_parameter('kalman_process_noise_vel').value),
            kalman_measurement_noise_pos=float(self.get_parameter('kalman_measurement_noise_pos').value),
            kalman_vel_decay_per_sec=float(self.get_parameter('kalman_vel_decay_per_sec').value),
            kalman_max_speed_mps=float(self.get_parameter('kalman_max_speed_mps').value),
            kalman_min_predict_dist_m=float(self.get_parameter('kalman_min_predict_dist_m').value),
            kalman_max_predict_dist_m=float(self.get_parameter('kalman_max_predict_dist_m').value),
            reid=reid_cfg,
        )

    def _now_sec(self) -> float:
        ns = self.get_clock().now().nanoseconds
        if ns <= 0:
            return 0.0
        return float(ns) * 1e-9

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if msg.width > 0 and msg.height > 0:
            self.supervisor.update_image_size(float(msg.width), float(msg.height))

    def _on_detections(self, msg: TargetArray) -> None:
        now = self._now_sec()
        records: List[TargetRecord] = [_msg_to_target_record(t, now) for t in msg.targets]
        self.supervisor.on_detections(records, now)

    def _on_fused_target(self, msg: TargetState) -> None:
        now = self._now_sec()
        self.supervisor.on_fused_target(_msg_to_target_record(msg, now), now)

    def _on_gesture(self, msg: GestureCommand) -> None:
        now = self._now_sec()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.supervisor.on_gesture(
            GestureRecord(
                gesture_name=str(msg.gesture_name),
                gesture_code=int(msg.gesture_code),
                finger_count=int(msg.finger_count),
                confidence=float(msg.confidence),
                hold_duration=float(msg.hold_duration),
                triggered=bool(msg.triggered),
                point_x_norm=float(msg.point_x_norm),
                point_y_norm=float(msg.point_y_norm),
                timestamp=stamp if stamp > 0.0 else now,
            ),
            now,
        )

    def _on_safety_status(self, msg: SafetyStatus) -> None:
        now = self._now_sec()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.supervisor.on_safety_status(
            SafetyRecord(
                estop_active=bool(msg.estop_active),
                safe_to_move=bool(msg.safe_to_move),
                risk_level=int(msg.risk_level),
                min_obstacle_distance=float(msg.min_obstacle_distance),
                speed_scale=float(msg.speed_scale),
                cmd_timeout=bool(msg.cmd_timeout),
                sensor_timeout=bool(msg.sensor_timeout),
                lidar_fusion_fallback=bool(msg.lidar_fusion_fallback),
                active_reason=str(msg.active_reason),
                timestamp=stamp if stamp > 0.0 else now,
                received=True,
            ),
            now,
        )

    def _on_odom(self, msg: Odometry) -> None:
        now = self._now_sec()
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        w = msg.twist.twist.angular
        yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        if not all(math.isfinite(val) for val in (p.x, p.y, p.z, yaw, v.x, v.y, w.z)):
            return
        self.supervisor.on_odom(p.x, p.y, p.z, yaw, v.x, v.y, w.z, now)

    def _srv_set_target_lock(
        self, req: SetTargetLock.Request, res: SetTargetLock.Response
    ) -> SetTargetLock.Response:
        now = self._now_sec()
        ok, tid, msg = self.supervisor.handle_set_target_lock(
            bool(req.lock),
            int(req.target_id),
            str(req.target_class),
            float(req.norm_x),
            float(req.norm_y),
            now,
        )
        res.success = bool(ok)
        res.locked_target_id = int(tid)
        res.message = str(msg)
        return res

    def _srv_set_tracking_mode(
        self, req: SetTrackingMode.Request, res: SetTrackingMode.Response
    ) -> SetTrackingMode.Response:
        now = self._now_sec()
        ok, state, msg = self.supervisor.handle_set_tracking_mode(str(req.command), now)
        res.success = bool(ok)
        res.current_state = int(state)
        res.message = str(msg)
        return res

    def _on_timer(self) -> None:
        now_msg = self.get_clock().now().to_msg()
        now = self._now_sec()
        out = self.supervisor.tick(now)

        if self._last_logged_state != out.state or self._last_logged_id != out.locked_target_id:
            self._last_logged_state = out.state
            self._last_logged_id = out.locked_target_id
            self.get_logger().info(
                f'State -> {out.state_name} (id={out.locked_target_id}, reason="{out.status_reason}")'
            )

        msg = BehaviorState()
        msg.header.stamp = now_msg
        msg.header.frame_id = 'base_footprint'
        msg.state = int(out.state)
        msg.state_name = str(out.state_name)
        msg.locked_target_id = int(out.locked_target_id)
        msg.target_class = str(out.target_class)
        msg.target_distance = float(out.target_distance)
        msg.target_bearing = float(out.target_bearing)
        msg.state_elapsed_sec = float(out.state_elapsed_sec)
        msg.status_reason = str(out.status_reason)
        self._state_pub.publish(msg)

        if out.predicted_target is not None:
            self._pred_pub.publish(_target_record_to_msg(out.predicted_target, now_msg))


def main(args=None) -> None:
    """Entrypoint for behavior_manager_node."""
    rclpy.init(args=args)
    node = BehaviorManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
