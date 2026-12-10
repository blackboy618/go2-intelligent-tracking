import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    pkg_dir = get_package_share_directory('go2_navigation')
    planner_mode = LaunchConfiguration('planner_mode').perform(context).strip()
    use_sim_time_str = LaunchConfiguration('use_sim_time').perform(context).strip().lower()
    use_sim_time = use_sim_time_str == 'true'
    params_file = LaunchConfiguration('params_file').perform(context).strip()
    overrides = {'use_sim_time': use_sim_time, 'planner_mode': planner_mode}
    dynamic_margin = LaunchConfiguration('dynamic_safety_margin_m').perform(context).strip()
    if dynamic_margin:
        margin_m = float(dynamic_margin)
        if not math.isfinite(margin_m) or margin_m < 0.0:
            raise ValueError('dynamic_safety_margin_m must be a finite nonnegative distance')
        overrides['dynamic_safety_margin_m'] = margin_m

    actions = [
        Node(
            package='go2_navigation',
            executable='local_planner_node',
            name='local_planner_node',
            output='screen',
            parameters=[params_file, overrides],
        )
    ]

    if planner_mode == 'v3_mppi_nav2':
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg_dir, 'launch', 'nav2_local_avoidance.launch.py')
                ),
                launch_arguments={
                    'use_sim_time': use_sim_time_str,
                    'autostart': 'true',
                    'launch_local_planner': 'false',
                }.items(),
            )
        )

    return actions


def generate_launch_description():
    pkg_dir = get_package_share_directory('go2_navigation')
    default_params = os.path.join(pkg_dir, 'config', 'local_planner_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'planner_mode',
            default_value='v2_dwa',
            description='Avoidance planner tier: v1_safety_zone | v2_dwa | v3_mppi_nav2',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation clock (/clock)',
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='Path to local_planner_params.yaml',
        ),
        DeclareLaunchArgument(
            'dynamic_safety_margin_m',
            default_value='',
            description='Optional override for the moving-obstacle clearance margin in metres',
        ),
        OpaqueFunction(function=_launch_setup),
    ])
