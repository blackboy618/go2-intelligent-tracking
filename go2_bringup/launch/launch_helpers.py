"""Shared validation and node/include builders for go2_bringup launch files."""
import os
from typing import Dict, List

from ament_index_python.packages import get_package_share_directory
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


VALID_WORLDS = ('tracking_open', 'tracking_obstacles', 'tracking_dynamic')
VALID_SIM_MODES = ('quadruped', 'kinematic')
VALID_TRAJECTORIES = (
    'straight',
    'curve',
    'stop_and_go',
    'occlude_pillar',
    'multi_target_cross',
    'static',
)
VALID_PLANNER_MODES = ('v1_safety_zone', 'v2_dwa', 'v3_mppi_nav2')
VALID_PERCEPTION_BACKENDS = ('pytorch', 'onnx', 'mock')


def parse_bool(raw: str) -> bool:
    return str(raw).strip().lower() in ('true', '1', 'yes', 'on')


def bool_str(val: bool) -> str:
    return 'true' if val else 'false'


def validate_choice(name: str, value: str, allowed: tuple) -> str:
    norm = str(value).strip().lower()
    if norm not in allowed:
        raise RuntimeError(f"Unsupported {name} '{value}'. Expected one of {allowed}.")
    return norm


def resolve_perception_model_path(backend: str) -> str:
    if backend == 'onnx':
        return '~/go2_tracking_assets/yolov8n.onnx'
    return '~/go2_tracking_assets/yolov8n.pt'


DEFAULT_PARAMS_FILES = {
    'go2_driver': ('config', 'driver_real.yaml'),
    'go2_perception': ('config', 'perception_params.yaml'),
    'go2_fusion': ('config', 'fusion_params.yaml'),
    'go2_behavior': ('config', 'behavior_params.yaml'),
    'go2_navigation': ('config', 'local_planner_params.yaml'),
    'go2_control': ('config', 'control_params.yaml'),
    'go2_safety': ('config', 'safety_params.yaml'),
    'go2_interaction': ('config', 'interaction_params.yaml'),
    'go2_dashboard': ('config', 'dashboard_params.yaml'),
}


def include_launch(pkg_name: str, launch_rel: str, launch_args: Dict[str, str]):
    pkg_share = get_package_share_directory(pkg_name)
    args = dict(launch_args)
    if 'params_file' not in args and pkg_name in DEFAULT_PARAMS_FILES:
        args['params_file'] = os.path.join(pkg_share, *DEFAULT_PARAMS_FILES[pkg_name])
    # Wrap in scoped GroupAction so DeclareLaunchArgument(params_file=...) in one
    # included launch (such as gazebo_ros/gzserver.launch.py) never leaks to siblings.
    return GroupAction(
        scoped=True,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(pkg_share, 'launch', launch_rel)),
                launch_arguments=args.items(),
            )
        ],
    )


def build_rviz_node(use_sim_time: bool) -> Node:
    pkg_bringup = get_package_share_directory('go2_bringup')
    rviz_cfg = os.path.join(pkg_bringup, 'rviz', 'tracking_console.rviz')
    return Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_cfg],
        output='screen',
        additional_env={
            'MESA_D3D12_DEFAULT_ADAPTER_NAME': 'NVIDIA',
            'GALLIUM_DRIVER': 'd3d12',
            'QT_X11_NO_MITSHM': '1',
        },
        parameters=[{'use_sim_time': use_sim_time}],
    )


def build_robot_state_publisher_node(sim_mode: str = 'quadruped', use_sim_time: bool = False) -> Node:
    pkg_desc = get_package_share_directory('go2_description')
    xacro_file = os.path.join(pkg_desc, 'urdf', 'go2_edu.urdf.xacro')
    robot_description = ParameterValue(
        Command([FindExecutable(name='xacro'), ' ', xacro_file, f' sim_mode:={sim_mode}']),
        value_type=str,
    )
    return Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description, 'use_sim_time': use_sim_time}],
    )


def build_core_perception_fusion_behavior(
    use_sim_time: bool,
    perception_backend: str,
    perception_device: str,
    publish_debug_image: bool,
    auto_lock_on_start: bool,
    perception_imgsz: str = '',
    park_after_search_timeout: bool = False,
) -> List:
    sim_time_str = bool_str(use_sim_time)
    model_path = resolve_perception_model_path(perception_backend)
    return [
        include_launch(
            'go2_perception',
            'perception.launch.py',
            {
                'use_sim_time': sim_time_str,
                'backend': perception_backend,
                'model_path': model_path,
                'device': perception_device,
                'imgsz': perception_imgsz,
                'publish_debug_image': bool_str(publish_debug_image),
            },
        ),
        include_launch(
            'go2_fusion',
            'fusion.launch.py',
            {'use_sim_time': sim_time_str},
        ),
        include_launch(
            'go2_behavior',
            'behavior.launch.py',
            {
                'use_sim_time': sim_time_str,
                'auto_lock_on_start': bool_str(auto_lock_on_start),
                'park_after_search_timeout': bool_str(park_after_search_timeout),
            },
        ),
    ]
