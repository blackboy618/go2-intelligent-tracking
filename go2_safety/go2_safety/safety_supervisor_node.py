#!/usr/bin/env python3
"""Independent 50 Hz Safety Supervisor Node for Go2 EDU intelligent tracking."""
import math
import time

from geometry_msgs.msg import Twist
from go2_interfaces.msg import SafetyStatus, TargetState
from go2_interfaces.srv import SafetyEstop
from nav_msgs.msg import Odometry
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from go2_safety.safety_logic import (
    SafetyConfig,
    SafetySupervisorLogic,
    ScanMetrics,
    compute_scan_metrics,
)


class SafetySupervisorNode(Node):
    def __init__(self):
        super().__init__('safety_supervisor_node')

        self.declare_parameter('input_cmd_topic', '/control/cmd_vel')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('target_topic', '/perception/target')
        self.declare_parameter('output_cmd_topic', '/cmd_vel')
        self.declare_parameter('status_topic', '/safety/status')
        self.declare_parameter('estop_service', '/safety/estop')

        self.declare_parameter('control_rate_hz', 50.0)
        self.declare_parameter('status_rate_hz', 20.0)
        self.declare_parameter('cmd_timeout_sec', 0.20)
        self.declare_parameter('require_scan', True)
        self.declare_parameter('sensor_timeout_sec', 0.50)
        self.declare_parameter('target_timeout_sec', 0.60)
        self.declare_parameter('scan_noise_floor_m', 0.14)

        self.declare_parameter('front_cone_half_deg', 25.0)
        self.declare_parameter('rear_cone_half_deg', 25.0)
        self.declare_parameter('side_cone_half_deg', 25.0)

        self.declare_parameter('stop_distance_m', 0.46)
        self.declare_parameter('stop_release_distance_m', 0.56)
        self.declare_parameter('slowdown_distance_m', 0.90)
        self.declare_parameter('slowdown_release_distance_m', 1.02)
        self.declare_parameter('omni_stop_distance_m', 0.28)
        self.declare_parameter('omni_stop_release_distance_m', 0.34)
        self.declare_parameter('side_stop_distance_m', 0.36)
        self.declare_parameter('side_stop_release_distance_m', 0.46)
        self.declare_parameter('min_slowdown_scale', 0.30)
        self.declare_parameter('fusion_fallback_speed_scale', 0.50)
        self.declare_parameter('max_reported_distance_m', 30.0)
        self.declare_parameter('deadband_eps', 0.005)

        self.declare_parameter('vx_min', -0.25)
        self.declare_parameter('vx_max', 0.42)
        self.declare_parameter('vy_max', 0.20)
        self.declare_parameter('wz_max', 0.75)
        self.declare_parameter('max_accel_vx', 1.50)
        self.declare_parameter('max_accel_vy', 1.20)
        self.declare_parameter('max_accel_wz', 2.50)

        self.input_cmd_topic = str(self.get_parameter('input_cmd_topic').value)
        self.scan_topic = str(self.get_parameter('scan_topic').value)
        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.target_topic = str(self.get_parameter('target_topic').value)
        self.output_cmd_topic = str(self.get_parameter('output_cmd_topic').value)
        self.status_topic = str(self.get_parameter('status_topic').value)
        self.estop_service_name = str(self.get_parameter('estop_service').value)

        self.control_rate_hz = max(10.0, float(self.get_parameter('control_rate_hz').value))
        self.status_rate_hz = max(1.0, float(self.get_parameter('status_rate_hz').value))
        self.target_timeout_sec = float(self.get_parameter('target_timeout_sec').value)

        self.cfg = SafetyConfig(
            cmd_timeout_sec=float(self.get_parameter('cmd_timeout_sec').value),
            require_scan=bool(self.get_parameter('require_scan').value),
            sensor_timeout_sec=float(self.get_parameter('sensor_timeout_sec').value),
            scan_noise_floor_m=float(self.get_parameter('scan_noise_floor_m').value),
            front_cone_half_rad=math.radians(
                float(self.get_parameter('front_cone_half_deg').value)
            ),
            rear_cone_half_rad=math.radians(
                float(self.get_parameter('rear_cone_half_deg').value)
            ),
            side_cone_half_rad=math.radians(
                float(self.get_parameter('side_cone_half_deg').value)
            ),
            stop_distance_m=float(self.get_parameter('stop_distance_m').value),
            stop_release_distance_m=float(
                self.get_parameter('stop_release_distance_m').value
            ),
            slowdown_distance_m=float(self.get_parameter('slowdown_distance_m').value),
            slowdown_release_distance_m=float(
                self.get_parameter('slowdown_release_distance_m').value
            ),
            omni_stop_distance_m=float(self.get_parameter('omni_stop_distance_m').value),
            omni_stop_release_distance_m=float(
                self.get_parameter('omni_stop_release_distance_m').value
            ),
            side_stop_distance_m=float(self.get_parameter('side_stop_distance_m').value),
            side_stop_release_distance_m=float(
                self.get_parameter('side_stop_release_distance_m').value
            ),
            min_slowdown_scale=float(self.get_parameter('min_slowdown_scale').value),
            fusion_fallback_speed_scale=float(
                self.get_parameter('fusion_fallback_speed_scale').value
            ),
            max_reported_distance_m=float(
                self.get_parameter('max_reported_distance_m').value
            ),
            deadband_eps=float(self.get_parameter('deadband_eps').value),
            vx_min=float(self.get_parameter('vx_min').value),
            vx_max=float(self.get_parameter('vx_max').value),
            vy_max=float(self.get_parameter('vy_max').value),
            wz_max=float(self.get_parameter('wz_max').value),
            max_accel_vx=float(self.get_parameter('max_accel_vx').value),
            max_accel_vy=float(self.get_parameter('max_accel_vy').value),
            max_accel_wz=float(self.get_parameter('max_accel_wz').value),
        )
        self._logic = SafetySupervisorLogic(self.cfg)

        self._scan_metrics = ScanMetrics()
        self._scan_mono = 0.0
        self._has_scan = False

        self._odom_pose = (0.0, 0.0, 0.0)
        self._odom_mono = 0.0
        self._has_odom = False

        self._has_target = False
        self._target_mono = 0.0
        self._target_distance_valid = True
        self._target_tracking_status = TargetState.STATUS_NONE

        self._last_step_mono = time.monotonic()
        self._last_status_mono = 0.0
        self._last_published_sig = None

        cmd_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        state_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.cmd_pub = self.create_publisher(Twist, self.output_cmd_topic, cmd_qos)
        self.status_pub = self.create_publisher(SafetyStatus, self.status_topic, state_qos)

        self.create_subscription(Twist, self.input_cmd_topic, self._cmd_cb, cmd_qos)
        self.create_subscription(
            LaserScan, self.scan_topic, self._scan_cb, qos_profile_sensor_data
        )
        self.create_subscription(Odometry, self.odom_topic, self._odom_cb, state_qos)
        self.create_subscription(TargetState, self.target_topic, self._target_cb, cmd_qos)

        self.create_service(SafetyEstop, self.estop_service_name, self._estop_srv_cb)

        self.create_timer(
            1.0 / self.control_rate_hz,
            self._control_loop,
            clock=Clock(clock_type=ClockType.STEADY_TIME),
        )

        self.get_logger().info(
            f'safety_supervisor_node started @ {self.control_rate_hz:.1f}Hz: '
            f'{self.input_cmd_topic} -> {self.output_cmd_topic} '
            f'(require_scan={self.cfg.require_scan}, cmd_timeout={self.cfg.cmd_timeout_sec:.2f}s, '
            f'sensor_timeout={self.cfg.sensor_timeout_sec:.2f}s)'
        )

    def _cmd_cb(self, msg: Twist) -> None:
        accepted = self._logic.on_command_received(
            time.monotonic(),
            msg.linear.x,
            msg.linear.y,
            msg.angular.z,
            vz=msg.linear.z,
            wx=msg.angular.x,
            wy=msg.angular.y,
        )
        if not accepted:
            self.cmd_pub.publish(Twist())
            self.get_logger().warn(
                'Rejected non-finite Twist on %s; published zero velocity' % self.input_cmd_topic,
                throttle_duration_sec=1.0,
            )

    def _scan_cb(self, msg: LaserScan) -> None:
        self._scan_metrics = compute_scan_metrics(
            msg.ranges,
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
            self.cfg,
            angle_max=msg.angle_max,
        )
        self._scan_mono = time.monotonic()
        self._has_scan = True

    def _odom_cb(self, msg: Odometry) -> None:
        px = msg.pose.pose.position.x
        py = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        if all(math.isfinite(v) for v in (px, py, q.x, q.y, q.z, q.w)):
            siny = 2.0 * (q.w * q.z + q.x * q.y)
            cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            self._odom_pose = (px, py, math.atan2(siny, cosy))
            self._odom_mono = time.monotonic()
            self._has_odom = True

    def _target_cb(self, msg: TargetState) -> None:
        self._has_target = True
        self._target_mono = time.monotonic()
        self._target_distance_valid = bool(msg.distance_valid)
        self._target_tracking_status = int(msg.tracking_status)

    def _is_fusion_fallback(self, now_mono: float) -> bool:
        if not self._has_target:
            return False
        if (now_mono - self._target_mono) > self.target_timeout_sec:
            return False
        active_track = self._target_tracking_status in (
            TargetState.STATUS_TRACKING,
            TargetState.STATUS_OCCLUDED,
        )
        return active_track and (not self._target_distance_valid)

    def _publish_status(self, now_mono: float, dec, force: bool = False) -> None:
        sig = (
            dec.estop_active,
            dec.safe_to_move,
            dec.risk_level,
            dec.cmd_timeout,
            dec.sensor_timeout,
            dec.lidar_fusion_fallback,
            dec.active_reason,
        )
        period = 1.0 / self.status_rate_hz
        if not force and sig == self._last_published_sig and (now_mono - self._last_status_mono) < period:
            return

        self._last_status_mono = now_mono
        self._last_published_sig = sig

        msg = SafetyStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.estop_active = bool(dec.estop_active)
        msg.safe_to_move = bool(dec.safe_to_move)
        msg.risk_level = int(dec.risk_level)
        msg.min_obstacle_distance = float(dec.min_obstacle_distance)
        msg.speed_scale = float(dec.speed_scale)
        msg.cmd_timeout = bool(dec.cmd_timeout)
        msg.sensor_timeout = bool(dec.sensor_timeout)
        msg.lidar_fusion_fallback = bool(dec.lidar_fusion_fallback)
        msg.active_reason = str(dec.active_reason)
        self.status_pub.publish(msg)

    def _estop_srv_cb(self, request: SafetyEstop.Request, response: SafetyEstop.Response):
        now_mono = time.monotonic()
        if request.engage:
            reason = request.reason.strip() if request.reason else 'SERVICE_ESTOP'
            self._logic.engage_estop(reason)
            self.cmd_pub.publish(Twist())
            response.success = True
            response.message = f'E-STOP engaged ({reason}); {self.output_cmd_topic} locked to zero'
            self.get_logger().warn(response.message)
        else:
            self._logic.release_estop(now_mono)
            self.cmd_pub.publish(Twist())
            reason = request.reason.strip() if request.reason else 'SERVICE_RELEASE'
            response.success = True
            response.message = f'E-STOP released ({reason}); awaiting fresh upstream command'
            self.get_logger().info(response.message)

        scan_age = (now_mono - self._scan_mono) if self._has_scan else 999.0
        dec = self._logic.evaluate(
            now_mono=now_mono,
            dt=1.0 / self.control_rate_hz,
            scan_age_sec=scan_age,
            has_scan=self._has_scan,
            metrics=self._scan_metrics,
            fusion_fallback=self._is_fusion_fallback(now_mono),
        )
        self._publish_status(now_mono, dec, force=True)
        return response

    def _control_loop(self) -> None:
        now_mono = time.monotonic()
        dt = now_mono - self._last_step_mono
        self._last_step_mono = now_mono
        if dt <= 0.0 or dt > 0.25:
            dt = 1.0 / self.control_rate_hz

        scan_age = (now_mono - self._scan_mono) if self._has_scan else 999.0
        dec = self._logic.evaluate(
            now_mono=now_mono,
            dt=dt,
            scan_age_sec=scan_age,
            has_scan=self._has_scan,
            metrics=self._scan_metrics,
            fusion_fallback=self._is_fusion_fallback(now_mono),
        )

        out = Twist()
        out.linear.x = dec.vx
        out.linear.y = dec.vy
        out.angular.z = dec.wz
        self.cmd_pub.publish(out)

        self._publish_status(now_mono, dec, force=False)


def main():
    rclpy.init()
    node = SafetySupervisorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
