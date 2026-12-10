"""Launch file for Go2 EDU behavior_manager_node."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory('go2_behavior')
    default_params = os.path.join(pkg_dir, 'config', 'behavior_params.yaml')

    use_sim_time_arg = DeclareLaunchArgument('use_sim_time', default_value='true')
    auto_lock_arg = DeclareLaunchArgument('auto_lock_on_start', default_value='false')
    park_arg = DeclareLaunchArgument('park_after_search_timeout', default_value='false')
    params_arg = DeclareLaunchArgument('params_file', default_value=default_params)

    behavior_node = Node(
        package='go2_behavior',
        executable='behavior_manager_node',
        name='behavior_manager_node',
        output='screen',
        parameters=[
            LaunchConfiguration('params_file'),
            {
                'use_sim_time': LaunchConfiguration('use_sim_time'),
                'auto_lock_on_start': LaunchConfiguration('auto_lock_on_start'),
                'park_after_search_timeout': LaunchConfiguration('park_after_search_timeout'),
            },
        ],
    )

    return LaunchDescription([
        use_sim_time_arg,
        auto_lock_arg,
        park_arg,
        params_arg,
        behavior_node,
    ])
