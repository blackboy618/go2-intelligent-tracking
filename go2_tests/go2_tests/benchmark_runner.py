"""Headless Gazebo + ROS 2 End-to-End Quantitative Benchmark & Stress/Fault Suite."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import json
import math
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ament_index_python.packages import get_package_share_directory
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import GetEntityState, SetEntityState, SpawnEntity
from go2_interfaces.msg import BehaviorState, GestureCommand, SafetyStatus
from go2_interfaces.srv import SafetyEstop, SetTargetLock, SetTrackingMode
import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
import yaml

from go2_tests.contracts import (
    StaticObstacle2D,
    make_hand_landmarks,
    parse_static_obstacles_from_world,
    robot_clearance_to_obstacles,
)
from go2_tests.metrics_collector import BenchmarkMonitorNode
from go2_tests.report_writer import write_benchmark_reports


def _matching_pids(pattern: str, process_group: int) -> List[int]:
    """Find processes belonging to the current Gazebo launch."""
    out: List[int] = []
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            if os.getpgid(pid) != process_group:
                continue
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\x00', b' ').decode('utf-8', errors='ignore')
        except OSError:
            continue
        if pattern in cmd:
            out.append(pid)
    return out


def _signal_matching(pattern: str, sig: int, process_group: int) -> None:
    for pid in _matching_pids(pattern, process_group):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


@contextmanager
def managed_launch(cmd: List[str], log_path: str):
    """Stop only the benchmark's launch session."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=12.0)
                except subprocess.TimeoutExpired:
                    pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def _spin_for(executor: SingleThreadedExecutor, duration_wall: float) -> None:
    end = time.monotonic() + duration_wall
    while time.monotonic() < end:
        executor.spin_once(timeout_sec=0.02)


def _spin_sim_time(monitor: BenchmarkMonitorNode, executor: SingleThreadedExecutor, sim_dur: float, max_wall: float = 90.0) -> float:
    """Spin until sim clock advances by sim_dur seconds (with wall-time cap)."""
    start_wall = time.monotonic()
    while monitor.sim_time_sec() <= 0.0 and (time.monotonic() - start_wall) < max_wall:
        executor.spin_once(timeout_sec=0.02)
    t0 = monitor.sim_time_sec()
    while (monitor.sim_time_sec() - t0) < sim_dur and (time.monotonic() - start_wall) < max_wall:
        executor.spin_once(timeout_sec=0.02)
    return monitor.sim_time_sec() - t0


def _call_service(executor: SingleThreadedExecutor, client, req, timeout_sec: float = 6.0):
    if not client.wait_for_service(timeout_sec=timeout_sec):
        raise RuntimeError(f'Service {client.srv_name} not available within {timeout_sec}s')
    fut = client.call_async(req)
    deadline = time.monotonic() + timeout_sec
    while not fut.done() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.02)
    if not fut.done():
        raise RuntimeError(f'Timeout calling service {client.srv_name}')
    return fut.result()


def _wait_stack_ready(
    monitor: BenchmarkMonitorNode,
    executor: SingleThreadedExecutor,
    require_target_gt: bool = True,
    require_dashboard: bool = False,
    timeout_wall: float = 75.0,
) -> None:
    deadline = time.monotonic() + timeout_wall
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.05)
        c = monitor.counts
        has_core = (
            monitor.sim_time_sec() > 0.5
            and c['odom'] >= 5
            and c['scan'] >= 2
            and c['camera'] >= 3
            and c['detections'] >= 2
            and c['behavior'] >= 3
            and c['safety'] >= 3
        )
        if require_target_gt and c['target_gt'] < 2:
            has_core = False
        if require_dashboard and c['dashboard_metrics'] < 2:
            has_core = False
        if has_core:
            return
    raise RuntimeError(f'Simulation stack readiness timeout; counts={monitor.counts}')


def _lock_target_near_gt(monitor: BenchmarkMonitorNode, executor: SingleThreadedExecutor, timeout_wall: float = 15.0) -> int:
    """Reset/wait for person detection closest to target GT and lock onto it."""
    deadline = time.monotonic() + timeout_wall
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.05)
        dets = monitor.latest_detections
        odom = monitor.latest_odom
        tgt_gt = monitor.latest_target_gt
        if dets is None or not dets.targets:
            continue
        persons = [t for t in dets.targets if t.class_name == 'person' and t.target_id > 0]
        if not persons:
            continue
        chosen_id = persons[0].target_id
        if odom is not None and tgt_gt is not None:
            rx, ry, ryaw = odom[:3]
            gt_bearing = math.atan2(tgt_gt[1] - ry, tgt_gt[0] - rx) - ryaw
            gt_bearing = math.atan2(math.sin(gt_bearing), math.cos(gt_bearing))
            persons.sort(key=lambda t: abs(t.bearing - gt_bearing))
            chosen_id = int(persons[0].target_id)
        res = _call_service(
            executor,
            monitor.lock_cli,
            SetTargetLock.Request(lock=True, target_id=chosen_id, target_class='person', norm_x=-1.0, norm_y=-1.0),
        )
        if res.success:
            # Wait briefly for BehaviorState.STATE_TRACKING
            t_wait = time.monotonic() + 3.0
            while time.monotonic() < t_wait:
                executor.spin_once(timeout_sec=0.02)
                if monitor.latest_behavior and monitor.latest_behavior.state == BehaviorState.STATE_TRACKING:
                    return int(res.locked_target_id)
    raise RuntimeError('Failed to lock onto target_person in STATE_TRACKING')


def _send_trajectory(monitor: BenchmarkMonitorNode, executor: SingleThreadedExecutor, traj: str, settle_wall: float = 0.8) -> None:
    monitor.traj_pub.publish(String(data=traj))
    _spin_for(executor, settle_wall)


def _spawn_static_box(
    monitor: BenchmarkMonitorNode,
    executor: SingleThreadedExecutor,
    name: str,
    x: float,
    y: float,
    z: float,
    sx: float,
    sy: float,
    sz: float,
) -> StaticObstacle2D:
    cli = monitor.create_client(SpawnEntity, '/spawn_entity')
    try:
        sdf = f"""<?xml version='1.0'?>
<sdf version='1.6'>
  <model name='{name}'>
    <static>true</static>
    <pose>{x} {y} {z} 0 0 0</pose>
    <link name='link'>
      <collision name='c'><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></collision>
      <visual name='v'><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></visual>
    </link>
  </model>
</sdf>"""
        req = SpawnEntity.Request(name=name, xml=sdf, reference_frame='world')
        res = _call_service(executor, cli, req, timeout_sec=8.0)
        if not res.success:
            raise RuntimeError(f'Failed to spawn {name}: {res.status_message}')
    finally:
        monitor.destroy_client(cli)
    return StaticObstacle2D(name=name, shape='box', x=x, y=y, yaw=0.0, sx=sx, sy=sy, radius=0.0)


def _set_entity_pose(monitor: BenchmarkMonitorNode, executor: SingleThreadedExecutor, name: str, x: float, y: float, z: float = 0.0) -> None:
    req = SetEntityState.Request()
    st = EntityState()
    st.name = name
    st.reference_frame = 'world'
    st.pose.position.x = float(x)
    st.pose.position.y = float(y)
    st.pose.position.z = float(z)
    st.pose.orientation.w = 1.0
    req.state = st
    res = _call_service(executor, monitor.set_entity_cli, req, timeout_sec=5.0)
    if not res.success:
        raise RuntimeError(f'SetEntityState failed for {name}')


def _http_json(url: str, method: str = 'GET', body: Optional[dict] = None, timeout: float = 4.0) -> dict:
    data = json.dumps(body).encode('utf-8') if body is not None else None
    headers = {'Content-Type': 'application/json'} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


async def _ws_read_n(url: str, n: int = 3, timeout: float = 4.0) -> List[dict]:
    import websockets

    frames: List[dict] = []
    async with websockets.connect(url) as ws:
        for _ in range(n):
            raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            frames.append(json.loads(raw))
    return frames


def _load_dynamic_obstacle_radii(include_distractor: bool = True) -> List[float]:
    pkg_sim = get_package_share_directory('go2_simulation')
    cfg_path = os.path.join(pkg_sim, 'config', 'dynamic_obstacles.yaml')
    with open(cfg_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    # target_actor_controller prepends distractor_person (r=0.24 m) before YAML obstacles when enabled.
    radii: List[float] = [0.24] if include_distractor else []
    for spec in data.get('obstacles', []):
        if 'radius' in spec:
            radii.append(float(spec['radius']))
        elif 'size' in spec:
            sz = spec['size']
            radii.append(0.5 * math.hypot(float(sz[0]), float(sz[1])))
        else:
            radii.append(0.25)
    return radii


def _world_obstacles(world_name: str) -> List[StaticObstacle2D]:
    pkg_sim = get_package_share_directory('go2_simulation')
    return parse_static_obstacles_from_world(os.path.join(pkg_sim, 'worlds', f'{world_name}.world'))


def _distance_text(value: Optional[float]) -> str:
    return f'{value:.3f}m' if value is not None else 'n/a'


def _sim_launch_cmd(
    world: str,
    trajectory: str,
    planner_mode: str = 'v2_dwa',
    sim_mode: Optional[str] = None,
    perception_backend: str = 'pytorch',
    enable_gesture: bool = False,
    enable_dashboard: bool = False,
    dashboard_port: int = 18080,
    auto_lock_on_start: bool = False,
    enable_rviz: bool = False,
) -> List[str]:
    command = [
        'ros2', 'launch', 'go2_bringup', 'tracking_sim.launch.py',
        f'world:={world}',
        'headless:=true',
        f"sim_mode:={sim_mode or os.environ.get('GO2_E2E_SIM_MODE', 'quadruped')}",
        f"sim_camera_profile:={os.environ.get('GO2_E2E_CAMERA_PROFILE', 'standard')}",
        f"quadruped_tuning:={os.environ.get('GO2_E2E_QUADRUPED_TUNING', 'false')}",
        f"perception_device:={os.environ.get('GO2_E2E_PERCEPTION_DEVICE', 'cuda:0')}",
        f'trajectory:={trajectory}',
        f'planner_mode:={planner_mode}',
        f'perception_backend:={perception_backend}',
        f"enable_gesture:={'true' if enable_gesture else 'false'}",
        f"enable_dashboard:={'true' if enable_dashboard else 'false'}",
        f'dashboard_port:={dashboard_port}',
        f"auto_lock_on_start:={'true' if auto_lock_on_start else 'false'}",
        f"enable_rviz:={'true' if enable_rviz else 'false'}",
    ]
    imgsz = os.environ.get('GO2_E2E_PERCEPTION_IMGSZ', '').strip()
    if imgsz:
        command.append(f'perception_imgsz:={imgsz}')
    return command


def run_scenario_1a_straight(log_dir: str) -> Dict[str, Any]:
    """1a. Straight tracking in tracking_open with dashboard & latency measurements."""
    cmd = _sim_launch_cmd(
        world='tracking_open',
        trajectory='static',
        planner_mode='v2_dwa',
        enable_gesture=False,
        enable_dashboard=True,
        dashboard_port=18080,
    )
    with managed_launch(cmd, os.path.join(log_dir, '1a_straight.log')):
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            _wait_stack_ready(monitor, executor, require_target_gt=True, require_dashboard=True)
            _send_trajectory(monitor, executor, 'straight', settle_wall=0.5)
            locked_id = _lock_target_near_gt(monitor, executor)

            obs = _world_obstacles('tracking_open')
            monitor.start_window(static_obstacles=obs)
            sim_elapsed = _spin_sim_time(monitor, executor, sim_dur=15.0, max_wall=60.0)
            monitor.stop_window()
            m = monitor.summarize_window()

            health = _http_json('http://127.0.0.1:18080/api/health')
            state = _http_json('http://127.0.0.1:18080/api/state')

            m['det_to_cam_ratio'] = round(m['counts']['detections'] / max(1, m['counts']['camera']), 3)
            error_m = m['avg_fused_distance_error_m']
            assertions = {
                'locked_target_id_valid': locked_id > 0,
                'visual_fps_ge_8': m['visual_fps'] >= 8.0,
                'perception_throughput_ge_90pct': m['det_to_cam_ratio'] >= 0.90,
                'control_hz_ge_35': m['control_hz'] >= 35.0,
                'perception_to_control_ms_lt_250': 0.0 < m['perception_to_control_ms'] < 250.0,
                'avg_fused_distance_error_lt_0_35': error_m is not None and error_m < 0.35,
                'robot_displacement_ge_1_5': m['robot_displacement_m'] >= 1.5,
                'tracked_ratio_ge_0_85': m['tracked_ratio'] >= 0.85,
                'collisions_zero': m['collision_samples'] == 0,
                'dashboard_metrics_active': m['counts']['dashboard_metrics'] >= 10,
                'dashboard_http_ok': health.get('status') == 'ok' and bool(state.get('ros_connected')),
            }
            passed = all(assertions.values())
            summary = (
                f"sim={sim_elapsed:.1f}s disp={m['robot_displacement_m']:.2f}m "
                f"fps={m['visual_fps']:.1f} ctrl={m['control_hz']:.1f}Hz "
                f"p2c={m['perception_to_control_ms']:.1f}ms derr={_distance_text(error_m)}"
            )
            return {'name': '1a_straight_tracking', 'passed': passed, 'summary': summary, 'metrics': m, 'assertions': assertions}
        finally:
            executor.shutdown()
            monitor.destroy_node()


def run_scenario_1b_stop_and_go(log_dir: str) -> Dict[str, Any]:
    """1b. Stop-and-go tracking: verify following during motion and clean stop when target stops."""
    cmd = _sim_launch_cmd(world='tracking_open', trajectory='static', planner_mode='v2_dwa')
    with managed_launch(cmd, os.path.join(log_dir, '1b_stop_and_go.log')):
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            _wait_stack_ready(monitor, executor, require_target_gt=True)
            _send_trajectory(monitor, executor, 'stop_and_go', settle_wall=0.05)
            t_traj0 = monitor.sim_time_sec()
            _lock_target_near_gt(monitor, executor)

            obs = _world_obstacles('tracking_open')
            monitor.start_window(static_obstacles=obs)
            _spin_sim_time(monitor, executor, sim_dur=14.0, max_wall=60.0)
            monitor.stop_window()
            m = monitor.summarize_window()

            # Target stops in [4.0, 7.0] and [11.0, 14.0] from t_traj0; sample deep inside both dwells.
            stop_samples = [
                s for s in monitor.samples
                if (4.9 <= (s.sim_sec - t_traj0) <= 6.7) or (11.9 <= (s.sim_sec - t_traj0) <= 13.7)
            ]
            stop_cmd_speeds = [s.cmd_speed for s in stop_samples]
            stop_odom_speeds = [s.odom_speed for s in stop_samples if s.odom_speed is not None]
            stop_mean_cmd = round(sum(stop_cmd_speeds) / len(stop_cmd_speeds), 3) if stop_cmd_speeds else 9.99
            stop_mean_odom = round(sum(stop_odom_speeds) / len(stop_odom_speeds), 3) if stop_odom_speeds else 9.99
            m['stop_phase_samples'] = len(stop_samples)
            m['stop_phase_mean_cmd_mps'] = stop_mean_cmd
            m['stop_phase_mean_odom_mps'] = stop_mean_odom

            error_m = m['avg_fused_distance_error_m']
            assertions = {
                'robot_displacement_ge_0_8': m['robot_displacement_m'] >= 0.8,
                'tracked_ratio_ge_0_85': m['tracked_ratio'] >= 0.85,
                'stop_phase_sampled': len(stop_samples) >= 10,
                'stop_phase_cmd_settled': stop_mean_cmd <= 0.12,
                'stop_phase_odom_settled': stop_mean_odom <= 0.14,
                'avg_fused_distance_error_lt_0_35': error_m is not None and error_m < 0.35,
            }
            passed = all(assertions.values())
            summary = (
                f"disp={m['robot_displacement_m']:.2f}m stop_cmd={stop_mean_cmd:.3f}m/s "
                f"stop_odom={stop_mean_odom:.3f}m/s derr={_distance_text(error_m)}"
            )
            return {'name': '1b_stop_and_go_tracking', 'passed': passed, 'summary': summary, 'metrics': m, 'assertions': assertions}
        finally:
            executor.shutdown()
            monitor.destroy_node()


def run_scenario_2_curve(log_dir: str) -> Dict[str, Any]:
    """2. Curve tracking: continuous tracking and angular alignment without target loss."""
    cmd = _sim_launch_cmd(world='tracking_open', trajectory='static', planner_mode='v2_dwa')
    with managed_launch(cmd, os.path.join(log_dir, '2_curve.log')):
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            _wait_stack_ready(monitor, executor, require_target_gt=True)
            _send_trajectory(monitor, executor, 'curve', settle_wall=0.2)
            _lock_target_near_gt(monitor, executor)

            obs = _world_obstacles('tracking_open')
            monitor.start_window(static_obstacles=obs)
            _spin_sim_time(monitor, executor, sim_dur=22.0, max_wall=80.0)
            monitor.stop_window()
            m = monitor.summarize_window()

            error_m = m['avg_fused_distance_error_m']
            assertions = {
                'tracked_ratio_ge_0_90': m['tracked_ratio'] >= 0.90,
                'yaw_alignment_ge_0_35_rad': m['yaw_span_rad'] >= 0.35,
                'avg_abs_bearing_lt_0_50_rad': m['avg_abs_bearing_rad'] < 0.50,
                'robot_displacement_ge_1_5': m['robot_displacement_m'] >= 1.5,
                'avg_fused_distance_error_lt_0_40': error_m is not None and error_m < 0.40,
                'collisions_zero': m['collision_samples'] == 0,
            }
            passed = all(assertions.values())
            summary = (
                f"tracked={m['tracked_ratio']*100:.1f}% yaw_span={m['yaw_span_rad']:.2f}rad "
                f"mean_|bearing|={m['avg_abs_bearing_rad']:.3f}rad derr={_distance_text(error_m)}"
            )
            return {'name': '2_curve_tracking', 'passed': passed, 'summary': summary, 'metrics': m, 'assertions': assertions}
        finally:
            executor.shutdown()
            monitor.destroy_node()


def run_scenario_3_static_obstacles(log_dir: str) -> Dict[str, Any]:
    """3. Static obstacle avoidance (v2_dwa): bypass obstacle with 0 collisions and resume tracking."""
    cmd = _sim_launch_cmd(world='tracking_obstacles', trajectory='static', planner_mode='v2_dwa')
    with managed_launch(cmd, os.path.join(log_dir, '3_static_obstacles.log')):
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            _wait_stack_ready(monitor, executor, require_target_gt=True)
            # Low static crate at (1.35, 0.05) triggers LiDAR DWA lateral bypass while keeping person visible
            crate_obs = _spawn_static_box(monitor, executor, 'qa_static_avoid_crate', x=1.35, y=0.05, z=0.16, sx=0.38, sy=0.44, sz=0.32)
            _send_trajectory(monitor, executor, 'straight', settle_wall=0.2)
            _lock_target_near_gt(monitor, executor)

            obs = _world_obstacles('tracking_obstacles') + [crate_obs]
            monitor.start_window(static_obstacles=obs)
            _spin_sim_time(monitor, executor, sim_dur=18.0, max_wall=75.0)
            monitor.stop_window()
            m = monitor.summarize_window()

            final_x = monitor.latest_odom[0] if monitor.latest_odom else 0.0
            final_state = int(monitor.latest_behavior.state) if monitor.latest_behavior else -1
            m['final_robot_x_m'] = round(final_x, 3)
            m['final_behavior_state'] = final_state

            assertions = {
                'collisions_zero': m['collision_samples'] == 0,
                'min_clearance_positive': (m['min_obstacle_clearance_m'] is not None and m['min_obstacle_clearance_m'] > 0.0),
                'lateral_bypass_executed': m['max_abs_y_m'] >= 0.12,
                'bypassed_and_resumed_forward': final_x >= 2.1,
                'tracking_resumed': final_state == BehaviorState.STATE_TRACKING and m['tracked_ratio'] >= 0.75,
            }
            passed = all(assertions.values())
            summary = (
                f"collisions={m['collision_samples']} min_clr={_distance_text(m['min_obstacle_clearance_m'])} "
                f"max_|y|={m['max_abs_y_m']:.3f}m final_x={final_x:.2f}m tracked={m['tracked_ratio']*100:.1f}%"
            )
            return {'name': '3_static_obstacle_avoidance', 'passed': passed, 'summary': summary, 'metrics': m, 'assertions': assertions}
        finally:
            executor.shutdown()
            monitor.destroy_node()


def run_scenario_4_occlusion_and_timeout(log_dir: str) -> Dict[str, Any]:
    """4. Short-term occlusion -> searching -> recovery AND disappearance search-timeout safe stop."""
    cmd = _sim_launch_cmd(world='tracking_obstacles', trajectory='static', planner_mode='v2_dwa')
    with managed_launch(cmd, os.path.join(log_dir, '4_occlusion_timeout.log')) as launch_proc:
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            _wait_stack_ready(monitor, executor, require_target_gt=True)
            _send_trajectory(monitor, executor, 'occlude_pillar', settle_wall=0.2)
            _lock_target_near_gt(monitor, executor)

            obs = _world_obstacles('tracking_obstacles')
            monitor.start_window(static_obstacles=obs)
            # Phases B/C run first from the clear spawn area (robot near origin, no obstacle blocking search);
            # Phase A (natural occlude_pillar trajectory) runs last.
            natural_states: List[int] = []
            natural_predicted_msgs = 0

            # Phase B: guarantee controlled short-term occlusion -> OCCLUDED_PREDICT -> SEARCHING -> TRACKING recovery
            # Freeze target_actor_controller so we can place target_person behind wall & restore cleanly
            _signal_matching('target_actor_controller', signal.SIGSTOP, launch_proc.pid)
            recovery_states: List[int] = []
            try:
                _set_entity_pose(monitor, executor, 'target_person', -3.2, -4.8, 0.0)
                t_start = monitor.sim_time_sec()
                saw_occ = False
                saw_search = False
                while (monitor.sim_time_sec() - t_start) < 4.5:
                    executor.spin_once(timeout_sec=0.03)
                    if monitor.latest_behavior:
                        st = int(monitor.latest_behavior.state)
                        if not recovery_states or recovery_states[-1] != st:
                            recovery_states.append(st)
                        if st == BehaviorState.STATE_OCCLUDED_PREDICT:
                            saw_occ = True
                        if st == BehaviorState.STATE_SEARCHING:
                            saw_search = True
                            break

                # Place target_person 2.1 m directly in front of current robot pose for re-acquisition
                rx, ry, ryaw = monitor.latest_odom[:3] if monitor.latest_odom else (0.0, 0.0, 0.0)
                _set_entity_pose(
                    monitor, executor, 'target_person',
                    rx + 2.1 * math.cos(ryaw), ry + 2.1 * math.sin(ryaw), 0.0
                )
                recovered_tracking = False
                t_rec = monitor.sim_time_sec()
                while (monitor.sim_time_sec() - t_rec) < 6.0:
                    executor.spin_once(timeout_sec=0.03)
                    if monitor.latest_behavior:
                        st = int(monitor.latest_behavior.state)
                        if not recovery_states or recovery_states[-1] != st:
                            recovery_states.append(st)
                        if st == BehaviorState.STATE_TRACKING:
                            recovered_tracking = True
                            break

                # Phase C: full target disappearance -> OCCLUDED_PREDICT (0.35+1.5s) -> SEARCHING (8.0s) -> STATE_IDLE & zero cmd_vel
                _set_entity_pose(monitor, executor, 'target_person', -3.5, -5.2, 0.0)
                timeout_states: List[int] = []
                reached_idle_timeout = False
                search_wz_observed = False
                t_dis = monitor.sim_time_sec()
                while (monitor.sim_time_sec() - t_dis) < 13.5:
                    executor.spin_once(timeout_sec=0.03)
                    if monitor.latest_behavior:
                        st = int(monitor.latest_behavior.state)
                        if not timeout_states or timeout_states[-1] != st:
                            timeout_states.append(st)
                        if st == BehaviorState.STATE_SEARCHING and monitor.latest_cmd_vel:
                            if abs(monitor.latest_cmd_vel[2]) > 0.05:
                                search_wz_observed = True
                        if st == BehaviorState.STATE_IDLE and len(timeout_states) >= 2:
                            reached_idle_timeout = True
                            break

                _spin_for(executor, 0.4)
                final_cmd = monitor.latest_cmd_vel or (9.9, 9.9, 9.9)
                final_locked_id = int(monitor.latest_behavior.locked_target_id) if monitor.latest_behavior else -99
            finally:
                _signal_matching('target_actor_controller', signal.SIGCONT, launch_proc.pid)

            # Phase A: re-acquire lock in front of robot, then run natural occlude_pillar trajectory
            rx, ry, ryaw = monitor.latest_odom[:3] if monitor.latest_odom else (0.0, 0.0, 0.0)
            _set_entity_pose(
                monitor, executor, 'target_person',
                rx + 2.1 * math.cos(ryaw), ry + 2.1 * math.sin(ryaw), 0.0
            )
            _spin_for(executor, 0.8)
            _lock_target_near_gt(monitor, executor)
            _send_trajectory(monitor, executor, 'occlude_pillar', settle_wall=0.2)
            pre_natural_states = len(monitor.behavior_history)
            _spin_sim_time(monitor, executor, sim_dur=16.0, max_wall=65.0)
            natural_states = list(monitor.behavior_history[pre_natural_states - 1:])
            natural_predicted_msgs = monitor.counts['predicted']

            monitor.stop_window()
            m = monitor.summarize_window()
            m['natural_occlude_states'] = natural_states
            m['natural_predicted_msgs'] = natural_predicted_msgs
            m['controlled_recovery_states'] = recovery_states
            m['timeout_states'] = timeout_states
            m['search_wz_observed'] = search_wz_observed
            m['final_cmd_vel_after_timeout'] = [round(v, 4) for v in final_cmd]
            m['final_locked_id_after_timeout'] = final_locked_id

            assertions = {
                'recovery_saw_occluded_predict': saw_occ,
                'recovery_saw_searching': saw_search,
                'recovered_back_to_tracking': recovered_tracking,
                'predicted_target_published': monitor.counts['predicted'] >= 5,
                'search_yaw_motion_observed': search_wz_observed,
                'search_timeout_reached_idle': reached_idle_timeout,
                'lock_cleared_on_timeout': final_locked_id == -1,
                'cmd_vel_zero_on_timeout': max(abs(v) for v in final_cmd) <= 0.02,
            }
            passed = all(assertions.values())
            summary = (
                f"natural={natural_states} recovery={recovery_states} "
                f"timeout={timeout_states} final_cmd={m['final_cmd_vel_after_timeout']}"
            )
            return {'name': '4_occlusion_and_search_timeout', 'passed': passed, 'summary': summary, 'metrics': m, 'assertions': assertions}
        finally:
            executor.shutdown()
            monitor.destroy_node()


def run_scenario_5_dynamic_multi_target(log_dir: str) -> Dict[str, Any]:
    """5. Dynamic obstacles & distractor crossover: 0 collisions and locked ReID identity retention."""
    cmd = _sim_launch_cmd(world='tracking_dynamic', trajectory='static', planner_mode='v2_dwa')
    with managed_launch(cmd, os.path.join(log_dir, '5_dynamic_multi_target.log')):
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            _wait_stack_ready(monitor, executor, require_target_gt=True)
            _send_trajectory(monitor, executor, 'multi_target_cross', settle_wall=0.2)
            initial_locked_id = _lock_target_near_gt(monitor, executor)

            obs = _world_obstacles('tracking_dynamic')
            dyn_radii = _load_dynamic_obstacle_radii()
            monitor.start_window(static_obstacles=obs, dynamic_radii=dyn_radii)
            _spin_sim_time(monitor, executor, sim_dur=20.0, max_wall=75.0)
            monitor.stop_window()
            m = monitor.summarize_window()

            target_errs: List[float] = []
            distractor_matches = 0
            evaluated_frames = set()
            for s in monitor.samples:
                if (
                    s.behavior_state == BehaviorState.STATE_TRACKING
                    and s.target_id == s.behavior_locked_id > 0
                    and s.target_valid
                    and s.target_dist is not None
                    and s.target_bearing is not None
                    and s.odom_xyyaw is not None
                    and s.target_gt_xy is not None
                    and s.distractor_gt_xy is not None
                    and s.target_stamp_sec is not None
                    and s.target_stamp_sec not in evaluated_frames
                    and math.isfinite(s.target_dist)
                    and math.isfinite(s.target_bearing)
                ):
                    evaluated_frames.add(s.target_stamp_sec)
                    rx, ry, ryaw = s.odom_xyyaw
                    ang = ryaw + s.target_bearing
                    fx = rx + s.target_dist * math.cos(ang)
                    fy = ry + s.target_dist * math.sin(ang)
                    d_tgt = math.hypot(fx - s.target_gt_xy[0], fy - s.target_gt_xy[1])
                    dx_p, dy_p = s.distractor_gt_xy
                    d_dist = math.hypot(fx - dx_p, fy - dy_p)
                    target_errs.append(d_tgt)
                    if d_dist < 0.55 and d_tgt > 1.1:
                        distractor_matches += 1

            mean_tgt_err = round(sum(target_errs) / len(target_errs), 3) if target_errs else 9.99
            m['initial_locked_id'] = initial_locked_id
            m['final_locked_id'] = int(monitor.latest_behavior.locked_target_id) if monitor.latest_behavior else -1
            m['mean_target_world_err_m'] = mean_tgt_err
            m['distractor_switch_samples'] = distractor_matches
            m['target_eval_samples'] = len(target_errs)

            assertions = {
                'collisions_zero': m['collision_samples'] == 0,
                'min_clearance_positive': (m['min_obstacle_clearance_m'] is not None and m['min_obstacle_clearance_m'] > 0.0),
                'tracked_ratio_ge_0_80': m['tracked_ratio'] >= 0.80,
                'target_eval_sampled': len(target_errs) >= 15,
                'no_switch_to_distractor': distractor_matches == 0,
                'mean_target_world_err_lt_1_0': mean_tgt_err < 1.0,
            }
            passed = all(assertions.values())
            summary = (
                f"collisions={m['collision_samples']} min_clr={_distance_text(m['min_obstacle_clearance_m'])} "
                f"distractor_switches={distractor_matches} tgt_err={mean_tgt_err:.3f}m"
            )
            return {'name': '5_dynamic_multi_target_reid', 'passed': passed, 'summary': summary, 'metrics': m, 'assertions': assertions}
        finally:
            executor.shutdown()
            monitor.destroy_node()


def _stream_gesture_and_wait(
    monitor: BenchmarkMonitorNode,
    executor: SingleThreadedExecutor,
    landmarks: Optional[List[List[float]]],
    expected_code: int,
    expected_behavior_state: int,
    hold_wall_sec: float = 2.6,
) -> Tuple[bool, bool]:
    """Stream mock hand landmarks at 25 Hz so GestureNode hold timer triggers cleanly over MediaPipe stream."""
    payload = json.dumps({'landmarks': landmarks, 'confidence': 0.96 if landmarks else 0.0})
    start_count = len(monitor.triggered_gestures)
    deadline = time.monotonic() + hold_wall_sec
    saw_gesture = False
    saw_state = False
    while time.monotonic() < deadline:
        monitor.mock_lm_pub.publish(String(data=payload))
        _spin_for(executor, 0.04)
        for code, _name, _t in monitor.triggered_gestures[start_count:]:
            if code == expected_code:
                saw_gesture = True
        if monitor.latest_behavior and int(monitor.latest_behavior.state) == expected_behavior_state:
            saw_state = True
        if saw_gesture and saw_state:
            return True, True
    return saw_gesture, saw_state


def run_scenario_6_and_7_gesture_dashboard_faults(log_dir: str) -> List[Dict[str, Any]]:
    """6 & 7. Gesture state transitions, Dashboard REST/WS/E-Stop, and Safety fault injection."""
    cmd = _sim_launch_cmd(
        world='tracking_open',
        trajectory='static',
        planner_mode='v2_dwa',
        enable_gesture=True,
        enable_dashboard=True,
        dashboard_port=18081,
    )
    results: List[Dict[str, Any]] = []
    with managed_launch(cmd, os.path.join(log_dir, '6_7_gesture_dashboard_faults.log')) as launch_proc:
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            _wait_stack_ready(monitor, executor, require_target_gt=True, require_dashboard=True)
            _send_trajectory(monitor, executor, 'straight', settle_wall=0.3)
            _lock_target_near_gt(monitor, executor)

            # --- Scenario 6: Dashboard Live + Gesture Control ---
            monitor.start_window()
            _spin_sim_time(monitor, executor, sim_dur=2.0, max_wall=10.0)

            health = _http_json('http://127.0.0.1:18081/api/health')
            state_json = _http_json('http://127.0.0.1:18081/api/state')
            ws_frames = asyncio.run(_ws_read_n('ws://127.0.0.1:18081/ws/telemetry', n=3, timeout=4.0))

            palm_pts = make_hand_landmarks((4, 8, 12, 16, 20), thumb_pos=(0.35, 0.66))
            thumb_pts = make_hand_landmarks((4,), thumb_pos=(0.44, 0.52))
            fist_pts = make_hand_landmarks(())

            g_pause, s_pause = _stream_gesture_and_wait(
                monitor, executor, palm_pts, GestureCommand.GESTURE_PAUSE, BehaviorState.STATE_PAUSED
            )
            _stream_gesture_and_wait(monitor, executor, None, -1, -1, hold_wall_sec=0.45)
            _spin_for(executor, 1.65)

            g_resume, s_resume = _stream_gesture_and_wait(
                monitor, executor, thumb_pts, GestureCommand.GESTURE_START_RESUME, BehaviorState.STATE_TRACKING
            )
            _stream_gesture_and_wait(monitor, executor, None, -1, -1, hold_wall_sec=0.45)
            _spin_for(executor, 1.65)

            g_stop, s_stop = _stream_gesture_and_wait(
                monitor, executor, fist_pts, GestureCommand.GESTURE_STOP, BehaviorState.STATE_IDLE
            )
            _stream_gesture_and_wait(monitor, executor, None, -1, -1, hold_wall_sec=0.45)

            # Re-lock and verify /api/safety/estop engage + release
            _lock_target_near_gt(monitor, executor)
            estop_on = _http_json(
                'http://127.0.0.1:18081/api/safety/estop',
                method='POST',
                body={'engage': True, 'reason': 'qa_dashboard_estop'},
            )
            _spin_for(executor, 0.35)
            estop_active_seen = bool(monitor.latest_safety and monitor.latest_safety.estop_active)
            estop_zero_cmd = bool(monitor.latest_cmd_vel and max(abs(v) for v in monitor.latest_cmd_vel) < 1e-4)

            estop_off = _http_json(
                'http://127.0.0.1:18081/api/safety/estop',
                method='POST',
                body={'engage': False, 'reason': 'qa_dashboard_release'},
            )
            _spin_for(executor, 0.4)
            monitor.stop_window()
            m6 = monitor.summarize_window()

            assertions_6 = {
                'dashboard_metrics_published': m6['counts']['dashboard_metrics'] >= 5,
                'api_health_ok': health.get('status') == 'ok' and health.get('mock_mode') is False,
                'api_state_tracking_seen': state_json.get('behavior_state', {}).get('state_name') == 'TRACKING',
                'ws_telemetry_frames_ge_3': len(ws_frames) >= 3,
                'gesture_pause_transition': g_pause and s_pause,
                'gesture_resume_transition': g_resume and s_resume,
                'gesture_stop_transition': g_stop and s_stop,
                'dashboard_estop_engaged_zero_cmd': bool(estop_on.get('success')) and estop_active_seen and estop_zero_cmd,
                'dashboard_estop_released': bool(estop_off.get('success')) and (estop_off.get('estop_active') is False),
            }
            results.append({
                'name': '6_gesture_and_dashboard_live',
                'passed': all(assertions_6.values()),
                'summary': (
                    f"dash_metrics={m6['counts']['dashboard_metrics']} ws_frames={len(ws_frames)} "
                    f"gestures=(PAUSE:{s_pause},TRACKING:{s_resume},IDLE:{s_stop}) estop={estop_active_seen}"
                ),
                'metrics': m6,
                'assertions': assertions_6,
            })

            # --- Scenario 7: Fault Injection (Watchdog >200ms, Scan Timeout >500ms, E-Stop Service) ---
            _lock_target_near_gt(monitor, executor)
            monitor.start_window()
            _spin_for(executor, 0.6)

            # 7a: Drop /control/cmd_vel (> 200 ms) by pausing velocity_smoother_node
            _signal_matching('velocity_smoother_node', signal.SIGSTOP, launch_proc.pid)
            cmd_timeout_seen = False
            cmd_timeout_zero = False
            t_f = time.monotonic()
            while (time.monotonic() - t_f) < 0.75:
                executor.spin_once(timeout_sec=0.02)
                if monitor.latest_safety and monitor.latest_safety.cmd_timeout:
                    cmd_timeout_seen = True
                    if monitor.latest_cmd_vel and max(abs(v) for v in monitor.latest_cmd_vel) < 1e-4:
                        cmd_timeout_zero = True
                        break
            _signal_matching('velocity_smoother_node', signal.SIGCONT, launch_proc.pid)
            _spin_for(executor, 0.5)
            cmd_timeout_cleared = bool(monitor.latest_safety and not monitor.latest_safety.cmd_timeout)

            # 7b: Drop /scan (> 500 ms) by pausing lidar_scan_node
            _signal_matching('lidar_scan_node', signal.SIGSTOP, launch_proc.pid)
            scan_timeout_seen = False
            scan_timeout_zero = False
            t_f = time.monotonic()
            while (time.monotonic() - t_f) < 1.25:
                executor.spin_once(timeout_sec=0.02)
                if monitor.latest_safety and monitor.latest_safety.sensor_timeout:
                    scan_timeout_seen = True
                    if monitor.latest_cmd_vel and max(abs(v) for v in monitor.latest_cmd_vel) < 1e-4:
                        scan_timeout_zero = True
                        break
            _signal_matching('lidar_scan_node', signal.SIGCONT, launch_proc.pid)
            _spin_for(executor, 0.6)
            scan_timeout_cleared = bool(monitor.latest_safety and not monitor.latest_safety.sensor_timeout)

            # 7c: Direct /safety/estop service engage & release
            srv_on = _call_service(executor, monitor.estop_cli, SafetyEstop.Request(engage=True, reason='qa_fault_estop'))
            _spin_for(executor, 0.35)
            srv_estop_flags = bool(
                monitor.latest_safety
                and monitor.latest_safety.estop_active
                and monitor.latest_safety.risk_level == SafetyStatus.RISK_ESTOP
                and not monitor.latest_safety.safe_to_move
            )
            srv_estop_zero = bool(monitor.latest_cmd_vel and max(abs(v) for v in monitor.latest_cmd_vel) < 1e-4)
            srv_off = _call_service(executor, monitor.estop_cli, SafetyEstop.Request(engage=False, reason='qa_fault_release'))
            _spin_for(executor, 0.35)
            srv_released = bool(monitor.latest_safety and not monitor.latest_safety.estop_active)

            monitor.stop_window()
            m7 = monitor.summarize_window()
            assertions_7 = {
                'cmd_watchdog_triggered_200ms': cmd_timeout_seen and cmd_timeout_zero,
                'cmd_watchdog_recovered': cmd_timeout_cleared,
                'scan_timeout_triggered_500ms': scan_timeout_seen and scan_timeout_zero,
                'scan_timeout_recovered': scan_timeout_cleared,
                'service_estop_flags_and_zero': srv_on.success and srv_estop_flags and srv_estop_zero,
                'service_estop_released': srv_off.success and srv_released,
            }
            results.append({
                'name': '7_fault_injection_safety',
                'passed': all(assertions_7.values()),
                'summary': (
                    f"cmd_to={cmd_timeout_seen}/{cmd_timeout_cleared} "
                    f"scan_to={scan_timeout_seen}/{scan_timeout_cleared} estop={srv_estop_flags}/{srv_released}"
                ),
                'metrics': m7,
                'assertions': assertions_7,
            })
            return results
        finally:
            _signal_matching('velocity_smoother_node', signal.SIGCONT, launch_proc.pid)
            _signal_matching('lidar_scan_node', signal.SIGCONT, launch_proc.pid)
            executor.shutdown()
            monitor.destroy_node()


def run_scenario_8a_nav2_mppi(log_dir: str) -> Dict[str, Any]:
    """8a. Nav2 MPPI (v3_mppi_nav2) closed-loop simulation smoke check."""
    cmd = _sim_launch_cmd(
        world='tracking_obstacles',
        trajectory='static',
        planner_mode='v3_mppi_nav2',
        auto_lock_on_start=False,
    )
    with managed_launch(cmd, os.path.join(log_dir, '8a_nav2_mppi.log')):
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            _wait_stack_ready(monitor, executor, require_target_gt=True, timeout_wall=55.0)
            _send_trajectory(monitor, executor, 'straight', settle_wall=0.3)
            _lock_target_near_gt(monitor, executor, timeout_wall=20.0)

            obs = _world_obstacles('tracking_obstacles')
            monitor.start_window(static_obstacles=obs)
            _spin_sim_time(monitor, executor, sim_dur=12.0, max_wall=65.0)
            monitor.stop_window()
            m = monitor.summarize_window()

            cmd_vel_pubs = [i.node_name for i in monitor.get_publishers_info_by_topic('/cmd_vel')]
            m['cmd_vel_publishers'] = cmd_vel_pubs
            m['latest_nav_status'] = monitor.latest_nav_status

            assertions = {
                'single_safety_cmd_vel_authority': cmd_vel_pubs == ['safety_supervisor_node'],
                'nav_status_v3_mppi_active': 'v3_mppi_nav2' in monitor.latest_nav_status,
                'robot_moved_ge_0_40': m['robot_displacement_m'] >= 0.40,
                'tracked_ratio_ge_0_80': m['tracked_ratio'] >= 0.80,
                'collisions_zero': m['collision_samples'] == 0,
            }
            passed = all(assertions.values())
            summary = (
                f"disp={m['robot_displacement_m']:.2f}m tracked={m['tracked_ratio']*100:.1f}% "
                f"collisions={m['collision_samples']} cmd_vel_pubs={cmd_vel_pubs}"
            )
            return {'name': '8a_nav2_mppi_smoke', 'passed': passed, 'summary': summary, 'metrics': m, 'assertions': assertions}
        finally:
            executor.shutdown()
            monitor.destroy_node()


def run_scenario_8b_real_dry_run(log_dir: str) -> Dict[str, Any]:
    """8b. tracking_real.launch.py dry-run check with allow_hardware_tx:=false."""
    cmd = [
        'ros2', 'launch', 'go2_bringup', 'tracking_real.launch.py',
        'use_sim_time:=false',
        'allow_hardware_tx:=false',
        'dry_run:=true',
        'perception_backend:=mock',
        'camera_capture_mode:=mock',
        'enable_gesture:=true',
        'enable_dashboard:=true',
        'dashboard_port:=18082',
        'enable_rviz:=false',
    ]
    with managed_launch(cmd, os.path.join(log_dir, '8b_real_dry_run.log')):
        monitor = BenchmarkMonitorNode(use_sim_time=False)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.05)
                c = monitor.counts
                if (
                    c['camera'] >= 5
                    and c['odom'] >= 5
                    and c['behavior'] >= 3
                    and c['safety'] >= 3
                    and c['sport_status'] >= 2
                    and c['dashboard_metrics'] >= 2
                ):
                    break

            health = _http_json('http://127.0.0.1:18082/api/health')
            sport_status = json.loads(monitor.latest_sport_status) if monitor.latest_sport_status else {}
            cmd_vel_pubs = [i.node_name for i in monitor.get_publishers_info_by_topic('/cmd_vel')]

            metrics = {
                'counts': dict(monitor.counts),
                'sport_status': sport_status,
                'dashboard_health': health,
                'cmd_vel_publishers': cmd_vel_pubs,
            }
            assertions = {
                'hardware_tx_strictly_locked': (
                    sport_status.get('allow_hardware_tx') is False
                    and sport_status.get('tx_blocked') is True
                    and sport_status.get('dry_run') is True
                    and all(sport_status.get(field) == 0 for field in (
                        'tx_move_count', 'tx_stop_count', 'tx_balance_stand_count', 'tx_damp_count',
                    ))
                ),
                'camera_mock_streaming': monitor.counts['camera'] >= 5,
                'odom_streaming': monitor.counts['odom'] >= 5,
                'behavior_and_safety_active': monitor.counts['behavior'] >= 3 and monitor.counts['safety'] >= 3,
                'dashboard_real_mode_ok': health.get('status') == 'ok' and str(health.get('system_mode', '')).lower() == 'real',
                'single_safety_cmd_vel_authority': cmd_vel_pubs == ['safety_supervisor_node'],
            }
            passed = all(assertions.values())
            summary = (
                f"allow_hw_tx={sport_status.get('allow_hardware_tx')} "
                f"cam={monitor.counts['camera']} odom={monitor.counts['odom']} "
                f"dash_mode={health.get('system_mode')}"
            )
            return {'name': '8b_real_hardware_dry_run', 'passed': passed, 'summary': summary, 'metrics': metrics, 'assertions': assertions}
        finally:
            executor.shutdown()
            monitor.destroy_node()


def observe_parking_crossing(
    monitor: BenchmarkMonitorNode,
    executor: SingleThreadedExecutor,
    parking_enabled: bool,
) -> Dict[str, Any]:
    """Park at the reproduced pose and observe the scripted crossing after stopping."""
    _wait_stack_ready(monitor, executor, require_target_gt=True)
    _lock_target_near_gt(monitor, executor)
    _send_trajectory(monitor, executor, 'manual', settle_wall=0.2)
    _set_entity_pose(monitor, executor, 'target_person', -10.0, 0.0)

    expected_state = BehaviorState.STATE_PARKED if parking_enabled else BehaviorState.STATE_IDLE
    leave_tracking = time.monotonic() + 32.0
    while time.monotonic() < leave_tracking:
        executor.spin_once(timeout_sec=0.03)
        state = monitor.latest_behavior
        if state and (state.state, state.locked_target_id) == (expected_state, -1):
            break
    else:
        raise RuntimeError(f'Automatic stop did not reach state {expected_state}')

    _send_trajectory(monitor, executor, 'multi_target_cross', settle_wall=0.2)
    crossing_ready = time.monotonic() + 30.0
    while time.monotonic() < crossing_ready:
        executor.spin_once(timeout_sec=0.03)
        # Place the robot only after the distractor has left the original
        # collision area. Its return must be handled by the live stack.
        if monitor.latest_obstacles_gt and monitor.latest_obstacles_gt[0][1] < -0.95:
            break
    else:
        raise RuntimeError('Distractor did not leave the reproducible parking area')
    _set_entity_pose(monitor, executor, 'go2_edu', 3.00, 2.48, 0.30)
    _spin_for(executor, 0.2)

    get_pose = monitor.create_client(GetEntityState, '/gazebo/get_entity_state')
    if not get_pose.wait_for_service(timeout_sec=3.0):
        raise RuntimeError('Gazebo did not expose its live entity poses')
    monitor.start_window(
        static_obstacles=_world_obstacles('tracking_dynamic'),
        dynamic_radii=_load_dynamic_obstacle_radii(),
    )
    start = monitor.sim_time_sec()
    deadline = time.monotonic() + 95.0
    live_poses = []
    request = GetEntityState.Request(name='distractor_person', reference_frame='world')
    pending = None
    next_poll = start
    while monitor.sim_time_sec() - start < 34.0 and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.025)
        now = monitor.sim_time_sec()
        if pending is not None and pending.done():
            response = pending.result()
            if response.success and monitor.latest_odom is not None:
                person = response.state.pose.position
                clearance = robot_clearance_to_obstacles(
                    *monitor.latest_odom[:3], (), [(person.x, person.y, 0.24)]
                )
                live_poses.append((now, person.y, clearance))
            pending = None
        if pending is None and now >= next_poll:
            pending = get_pose.call_async(request)
            next_poll = now + 0.15
    elapsed = monitor.sim_time_sec() - start
    monitor.stop_window()
    metrics = monitor.summarize_window()
    first_yield = next(
        (sample for sample in monitor.samples
         if sample.cmd_speed > 0.035 and math.isfinite(sample.clearance_m)), None
    )
    closest = min(monitor.samples, key=lambda sample: sample.clearance_m, default=None)
    lead_clearance = first_yield.clearance_m if first_yield is not None else None
    last_pose = monitor.samples[-1].odom_xyyaw if monitor.samples else None
    still_since = monitor.samples[-1].sim_sec - 5.0 if monitor.samples else 0.0
    final_samples = [sample for sample in monitor.samples if sample.sim_sec >= still_since]
    final_speed = max(
        (sample.odom_speed for sample in final_samples if sample.odom_speed is not None),
        default=math.inf,
    )
    live_nearest = min(live_poses, key=lambda pose: pose[2], default=None)
    actual_y = [pose[1] for pose in live_poses]
    poses_before_crossing = [
        s.odom_xyyaw for s in monitor.samples
        if s.odom_xyyaw is not None and live_nearest is not None and s.sim_sec <= live_nearest[0]
    ]
    shift_before_crossing = max(
        (math.dist(poses_before_crossing[0][:2], p[:2]) for p in poses_before_crossing),
        default=0.0,
    )
    metrics.update(
        observation_sim_sec=round(elapsed, 3),
        first_yield_clearance_m=round(lead_clearance, 3) if lead_clearance is not None else None,
        first_yield_sec=round(first_yield.sim_sec - monitor.window_start_sim, 3) if first_yield else None,
        closest_approach_sec=round(closest.sim_sec - monitor.window_start_sim, 3) if closest else None,
        gazebo_distractor_clearance_m=round(live_nearest[2], 3) if live_nearest else None,
        gazebo_distractor_pose_samples=len(live_poses),
        shift_before_crossing_m=round(shift_before_crossing, 3),
        final_odom_pose=last_pose,
        final_5s_max_speed_mps=round(final_speed, 3) if math.isfinite(final_speed) else None,
    )
    assertions = {
        'observed_full_crossing_after_stop': (
            elapsed >= 34.0 and len(actual_y) >= 40 and min(actual_y) <= -2.0 and max(actual_y) >= 2.0
        ),
        'yielded_before_contact': (
            lead_clearance is not None and lead_clearance > 0.03 and shift_before_crossing >= 0.10
        ),
        'collision_samples_zero': metrics['collision_samples'] == 0,
        'gazebo_distractor_clearance_positive': live_nearest is not None and live_nearest[2] > 0.0,
        'returned_to_standstill': len(final_samples) >= 25 and final_speed <= 0.025,
        'target_stayed_unlocked': (
            bool(monitor.samples) and all(
                sample.behavior_locked_id == -1 and sample.behavior_state in (-1, expected_state)
                for sample in monitor.samples
            )
        ),
    }
    summary = (
        f"sim={elapsed:.1f}s collisions={metrics['collision_samples']} "
        f"min_clr={_distance_text(metrics['min_obstacle_clearance_m'])} "
        f"yield_clr={_distance_text(metrics['first_yield_clearance_m'])} "
        f"final_speed={final_speed:.3f}m/s"
    )
    return {
        'name': '9_moving_obstacle_after_parking', 'passed': all(assertions.values()),
        'summary': summary, 'metrics': metrics, 'assertions': assertions,
    }


def run_scenario_9_parking(log_dir: str) -> Dict[str, Any]:
    parking_enabled = os.environ.get('GO2_E2E_PARKING_ENABLED', 'true') == 'true'
    cmd = _sim_launch_cmd(
        world='tracking_dynamic', trajectory='static', sim_mode='kinematic',
        enable_rviz=os.environ.get('GO2_E2E_ENABLE_RVIZ', 'false') == 'true',
    )
    cmd.append(f"park_after_search_timeout:={'true' if parking_enabled else 'false'}")
    with managed_launch(cmd, os.path.join(log_dir, '9_moving_obstacle_after_parking.log')):
        monitor = BenchmarkMonitorNode(use_sim_time=True)
        executor = SingleThreadedExecutor()
        executor.add_node(monitor)
        try:
            return observe_parking_crossing(monitor, executor, parking_enabled)
        finally:
            executor.shutdown()
            monitor.destroy_node()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Go2 Intelligent Tracking Quantitative E2E Benchmark Runner')
    parser.add_argument(
        '--scenario',
        default='all',
        choices=['all', '1a', '1b', '2', '3', '4', '5', '6_7', '8a', '8b', '9'],
        help='Which benchmark scenario(s) to run',
    )
    default_out = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
    parser.add_argument('--output-dir', default=default_out, help='Output directory for JSON/MD reports')
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    log_dir = tempfile.mkdtemp(prefix='go2_e2e_', dir=args.output_dir)

    rclpy.init()
    scenarios: List[Dict[str, Any]] = []
    try:
        runners = {
            '1a': lambda: [run_scenario_1a_straight(log_dir)],
            '1b': lambda: [run_scenario_1b_stop_and_go(log_dir)],
            '2': lambda: [run_scenario_2_curve(log_dir)],
            '3': lambda: [run_scenario_3_static_obstacles(log_dir)],
            '4': lambda: [run_scenario_4_occlusion_and_timeout(log_dir)],
            '5': lambda: [run_scenario_5_dynamic_multi_target(log_dir)],
            '6_7': lambda: run_scenario_6_and_7_gesture_dashboard_faults(log_dir),
            '8a': lambda: [run_scenario_8a_nav2_mppi(log_dir)],
            '8b': lambda: [run_scenario_8b_real_dry_run(log_dir)],
            '9': lambda: [run_scenario_9_parking(log_dir)],
        }
        order = list(runners) if args.scenario == 'all' else [args.scenario]
        for key in order:
            print(f'=== Running scenario {key} ===', flush=True)
            res_list = runners[key]()
            for r in res_list:
                scenarios.append(r)
                status = 'PASS' if r['passed'] else 'FAIL'
                print(f"[{status}] {r['name']}: {r['summary']}", flush=True)
                if not r['passed']:
                    print(f"  Assertions: {r['assertions']}", flush=True)
    finally:
        rclpy.try_shutdown()

    env_meta = {
        'os': platform.freedesktop_os_release().get('PRETTY_NAME', 'Linux'),
        'kernel': platform.release(),
        'sim_mode': 'kinematic' if args.scenario == '9' else os.environ.get('GO2_E2E_SIM_MODE', 'quadruped'),
        'sim_camera_profile': os.environ.get('GO2_E2E_CAMERA_PROFILE', 'standard'),
        'quadruped_tuning': os.environ.get('GO2_E2E_QUADRUPED_TUNING', 'false'),
        'perception_device': os.environ.get('GO2_E2E_PERCEPTION_DEVICE', 'cuda:0'),
        'perception_imgsz': os.environ.get('GO2_E2E_PERCEPTION_IMGSZ') or None,
        'rmw': os.environ.get('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp'),
        'ros_domain_id': os.environ.get('ROS_DOMAIN_ID', '92'),
        'scenario_filter': args.scenario,
    }
    if args.scenario == '9':
        env_meta['rviz_enabled'] = os.environ.get('GO2_E2E_ENABLE_RVIZ', 'false') == 'true'
        env_meta['parking_enabled'] = os.environ.get('GO2_E2E_PARKING_ENABLED', 'true') == 'true'
    paths = write_benchmark_reports(args.output_dir, scenarios, env_meta)
    print(f"Reports written: {paths['json']} , {paths['markdown']}", flush=True)

    return 0 if (scenarios and all(s['passed'] for s in scenarios)) else 1


if __name__ == '__main__':
    sys.exit(main())
