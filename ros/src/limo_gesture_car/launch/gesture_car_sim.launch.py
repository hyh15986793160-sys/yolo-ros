import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('limo_gesture_car')
    params = os.path.join(pkg, 'config', 'params.yaml')
    urdf = os.path.join(pkg, 'urdf', 'limo_sim.urdf.xacro')
    desc = xacro.process_file(urdf).toxml()

    use_fake = LaunchConfiguration('use_fake')
    gui = LaunchConfiguration('gui')

    rsp = Node(package='robot_state_publisher', executable='robot_state_publisher',
               output='screen',
               parameters=[{'robot_description': desc, 'use_sim_time': True}])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')),
        launch_arguments={'gui': gui}.items())

    spawn = Node(package='gazebo_ros', executable='spawn_entity.py',
                 arguments=['-topic', 'robot_description', '-entity', 'limo'],
                 output='screen')

    commander = Node(package='limo_gesture_car', executable='gesture_commander',
                     output='screen', parameters=[params])

    fake = Node(package='limo_gesture_car', executable='fake_gesture_publisher',
                output='screen', parameters=[params], condition=IfCondition(use_fake))

    rviz = Node(package='rviz2', executable='rviz2', output='screen',
                arguments=['-d', os.path.join(pkg, 'rviz', 'limo.rviz')],
                condition=IfCondition(LaunchConfiguration('rviz')))

    return LaunchDescription([
        DeclareLaunchArgument('use_fake', default_value='true'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='false'),
        rsp, gazebo, spawn, commander, fake, rviz,
    ])
