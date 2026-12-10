import math
import time

from geometry_msgs.msg import Twist
from go2_interfaces.msg import SafetyStatus, TargetState
from go2_interfaces.srv import SafetyEstop
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from go2_safety.safety_supervisor_node import SafetySupervisorNode


def _spin_until(executor, predicate, on_tick=None, timeout_sec: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if on_tick is not None:
            on_tick()
        for _ in range(5):
            executor.spin_once(timeout_sec=0.005)
        if predicate():
            return True
        time.sleep(0.015)
    return False


def _make_isolated_supervisor():
    args = [
        '--ros-args',
        '-p', 'input_cmd_topic:=/test_safety/control_cmd_vel',
        '-p', 'scan_topic:=/test_safety/scan',
        '-p', 'odom_topic:=/test_safety/odom',
        '-p', 'target_topic:=/test_safety/target',
        '-p', 'output_cmd_topic:=/test_safety/cmd_vel',
        '-p', 'status_topic:=/test_safety/status',
        '-p', 'estop_service:=/test_safety/estop',
        '-p', 'control_rate_hz:=50.0',
        '-p', 'status_rate_hz:=50.0',
    ]
    rclpy.init(args=args)
    return SafetySupervisorNode()


def test_safety_supervisor_ros_watchdogs_estop_and_nan():
    sup = _make_isolated_supervisor()
    probe = Node('test_safety_probe')
    executor = SingleThreadedExecutor()
    executor.add_node(sup)
    executor.add_node(probe)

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

    latest_cmd = []
    latest_status = []

    probe.create_subscription(
        Twist, '/test_safety/cmd_vel', lambda m: latest_cmd.append(m), cmd_qos
    )
    probe.create_subscription(
        SafetyStatus, '/test_safety/status', lambda m: latest_status.append(m), state_qos
    )
    cmd_pub = probe.create_publisher(Twist, '/test_safety/control_cmd_vel', cmd_qos)
    scan_pub = probe.create_publisher(LaserScan, '/test_safety/scan', qos_profile_sensor_data)
    target_pub = probe.create_publisher(TargetState, '/test_safety/target', cmd_qos)
    estop_client = probe.create_client(SafetyEstop, '/test_safety/estop')

    def pub_scan(ranges):
        s = LaserScan()
        s.angle_min = -math.pi
        s.angle_increment = 2.0 * math.pi / 36.0
        s.angle_max = -math.pi + 35.0 * s.angle_increment
        s.range_min = 0.10
        s.range_max = 15.0
        s.ranges = ranges
        scan_pub.publish(s)

    def pub_clear_scan():
        pub_scan([4.0] * 36)

    def pub_cmd(vx, vy=0.0, wz=0.0):
        t = Twist()
        t.linear.x = float(vx)
        t.linear.y = float(vy)
        t.angular.z = float(wz)
        cmd_pub.publish(t)

    try:
        # 1. Sensor freshness timeout before scan arrives
        assert _spin_until(executor, lambda: len(latest_status) > 0)
        assert latest_status[-1].sensor_timeout is True
        assert latest_status[-1].safe_to_move is False

        # 2. Publish scan & command -> output becomes non-zero
        assert _spin_until(
            executor,
            lambda: (
                len(latest_status) > 0
                and len(latest_cmd) > 0
                and not latest_status[-1].sensor_timeout
                and not latest_status[-1].cmd_timeout
                and latest_cmd[-1].linear.x > 0.10
            ),
            on_tick=lambda: (pub_clear_scan(), pub_cmd(0.35)),
        )

        # 3. 200 ms cmd watchdog: keep scan fresh, stop publishing cmd -> drops to 0.0
        assert _spin_until(
            executor,
            lambda: latest_status[-1].cmd_timeout is True and latest_cmd[-1].linear.x == 0.0,
            on_tick=pub_clear_scan,
        )

        # 4. 500 ms scan freshness watchdog: publish cmd, stop publishing scan -> drops to 0.0
        assert _spin_until(
            executor,
            lambda: (
                not latest_status[-1].sensor_timeout
                and not latest_status[-1].cmd_timeout
                and latest_cmd[-1].linear.x > 0.05
            ),
            on_tick=lambda: (pub_clear_scan(), pub_cmd(0.30)),
        )
        assert _spin_until(
            executor,
            lambda: latest_status[-1].sensor_timeout is True and latest_cmd[-1].linear.x == 0.0,
            on_tick=lambda: pub_cmd(0.30),
        )

        # Restore fresh scan & motion
        assert _spin_until(
            executor,
            lambda: not latest_status[-1].sensor_timeout and latest_cmd[-1].linear.x > 0.05,
            on_tick=lambda: (pub_clear_scan(), pub_cmd(0.30)),
        )

        # A stream of empty scans must stop motion even with fresh commands.
        assert _spin_until(
            executor,
            lambda: (
                latest_status[-1].active_reason == 'SENSOR_INVALID_SCAN'
                and not latest_status[-1].cmd_timeout
                and latest_cmd[-1].linear.x == 0.0
            ),
            on_tick=lambda: (pub_scan([]), pub_cmd(0.30)),
        )
        assert _spin_until(
            executor,
            lambda: not latest_status[-1].sensor_timeout and latest_cmd[-1].linear.x > 0.05,
            on_tick=lambda: (pub_scan([math.inf] * 36), pub_cmd(0.30)),
        )

        # 5. E-stop engage & release requires fresh command
        assert estop_client.wait_for_service(timeout_sec=2.0)
        fut = estop_client.call_async(SafetyEstop.Request(engage=True, reason='TEST_ESTOP'))
        assert _spin_until(executor, fut.done, on_tick=pub_clear_scan)
        assert fut.result().success is True
        assert _spin_until(
            executor,
            lambda: (
                latest_status[-1].estop_active is True
                and latest_status[-1].risk_level == SafetyStatus.RISK_ESTOP
                and latest_cmd[-1].linear.x == 0.0
            ),
            on_tick=pub_clear_scan,
        )

        fut_rel = estop_client.call_async(
            SafetyEstop.Request(engage=False, reason='TEST_RELEASE')
        )
        assert _spin_until(executor, fut_rel.done, on_tick=pub_clear_scan)
        assert fut_rel.result().success is True

        # Wait a few ticks after release without sending any new command -> MUST remain zero
        for _ in range(5):
            pub_clear_scan()
            for _ in range(4):
                executor.spin_once(timeout_sec=0.005)
            time.sleep(0.015)
        assert latest_cmd[-1].linear.x == 0.0
        assert latest_status[-1].cmd_timeout is True

        # Fresh command resumes + fusion fallback detection
        tgt = TargetState()
        tgt.tracking_status = TargetState.STATUS_TRACKING
        tgt.distance_valid = False
        assert _spin_until(
            executor,
            lambda: (
                latest_status[-1].lidar_fusion_fallback is True
                and not latest_status[-1].cmd_timeout
                and latest_cmd[-1].linear.x > 0.0
            ),
            on_tick=lambda: (pub_clear_scan(), target_pub.publish(tgt), pub_cmd(0.30)),
        )

        # 6. NaN rejection
        assert _spin_until(
            executor,
            lambda: (
                latest_status[-1].active_reason == 'INVALID_CMD_NAN'
                and latest_cmd[-1].linear.x == 0.0
            ),
            on_tick=lambda: (pub_clear_scan(), pub_cmd(math.nan)),
        )
    finally:
        executor.shutdown()
        probe.destroy_node()
        sup.destroy_node()
        rclpy.try_shutdown()
