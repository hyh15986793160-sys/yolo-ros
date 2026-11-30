import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('limo_gesture_car')
    params = os.path.join(pkg, 'config', 'params.yaml')
    use_fake = LaunchConfiguration('use_fake')

    commander = Node(package='limo_gesture_car', executable='gesture_commander',
                     output='screen', parameters=[params])
    fake = Node(package='limo_gesture_car', executable='fake_gesture_publisher',
                output='screen', parameters=[params], condition=IfCondition(use_fake))

    return LaunchDescription([
        DeclareLaunchArgument('use_fake', default_value='false'),
        commander, fake,
    ])
