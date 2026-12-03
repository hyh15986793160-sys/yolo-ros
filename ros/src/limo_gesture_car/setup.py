from glob import glob
from setuptools import setup
package_name = 'limo_gesture_car'
setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/urdf', glob('urdf/*')),
        ('share/' + package_name + '/rviz', glob('rviz/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='wpc',
    maintainer_email='wpc@example.com',
    description='Gesture command driver for AgileX LIMO',
    license='MIT',
    entry_points={'console_scripts': [
        'gesture_commander = limo_gesture_car.gesture_commander:main',
        'fake_gesture_publisher = limo_gesture_car.fake_gesture_publisher:main',
        'gesture_keyboard = limo_gesture_car.gesture_keyboard:main',
        'csv_replay = limo_gesture_car.csv_replay:main',
        'gesture_bridge = limo_gesture_car.gesture_bridge:main',
    ]},
)
