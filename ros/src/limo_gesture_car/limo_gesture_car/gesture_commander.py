"""手势指令节点：订阅 /gesture，看门狗 + 线性减速 + stop 保持，发布 /cmd_vel。

契约对齐 yolo-ros/ros/INTERFACE.md：
- command 枚举：up / down / left / right / stop / idle
- 识别端已完成消抖，本节点默认不再重复（debounce_frames=1）
- 接收端保护：0.5s 无消息 -> 线性减速停车
- seq 只在同一会话内单调；超过 seq_reset_timeout 无消息视为对端重启，重置计数
"""
import math

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32

from limo_gesture_interfaces.msg import Gesture
from limo_gesture_interfaces.srv import SetMode

COMMANDS = ('up', 'down', 'left', 'right', 'stop', 'idle')
MOTION_COMMANDS = ('up', 'down', 'left', 'right')


class GestureCommander(Node):

    def __init__(self):
        super().__init__('gesture_commander')

        p = self.declare_parameter
        self.base_speed = float(p('base_speed', 0.15).value)
        self.turn_angular = float(p('turn_angular', 0.90).value)
        self.turn_ratio = float(p('turn_linear_ratio', 0.80).value)
        self.back_ratio = float(p('backward_ratio', 0.70).value)
        self.max_linear = float(p('max_linear', 0.30).value)
        cmd_rate = float(p('cmd_rate', 20.0).value)
        self.debounce_frames = int(p('debounce_frames', 1).value)
        self.watchdog_timeout = float(p('watchdog_timeout', 0.50).value)
        self.decel_time = float(p('decel_time', 0.40).value)
        self.stop_hold = float(p('stop_hold', 0.30).value)
        self.conf_threshold = float(p('conf_threshold', 0.50).value)
        self.expect_schema = int(p('schema_version', 1).value)
        self.seq_reset_timeout = float(p('seq_reset_timeout', 2.0).value)
        self.estop_enabled = bool(p('estop_enabled', False).value)
        self.estop_distance = float(p('estop_distance', 0.35).value)
        self.mode = str(p('mode', 'gesture').value)

        self.target = None
        self.candidate = None
        self.candidate_count = 0
        self.last_stamp = None
        self.last_seq = -1
        self.stop_until = None
        self.estop = False
        self.dropped = 0

        self.out_v = 0.0
        self.out_w = 0.0
        self.ramping = False
        self.ramp_from = (0.0, 0.0)
        self.ramp_start = None
        self.last_logged = None
        self.was_moving = False

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.drop_pub = self.create_publisher(Int32, '/gesture_dropped', 10)
        self.create_subscription(Gesture, '/gesture', self.on_gesture, 10)
        if self.estop_enabled:
            self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_service(SetMode, 'set_mode', self.on_set_mode)
        self.create_timer(1.0 / cmd_rate, self.on_timer)

        self.get_logger().info(
            'base=%.2f turn=%.2f debounce=%d watchdog=%.2fs decel=%.2fs hold=%.2fs '
            'schema=%d seq_reset=%.1fs'
            % (self.base_speed, self.turn_angular, self.debounce_frames,
               self.watchdog_timeout, self.decel_time, self.stop_hold,
               self.expect_schema, self.seq_reset_timeout))

    def drop(self):
        self.dropped += 1
        self.drop_pub.publish(Int32(data=self.dropped))

    def on_gesture(self, msg):
        now = self.get_clock().now()

        # 对端重启检测：长时间没消息后 seq 会从 0 重新开始，必须先重置
        if self.last_stamp is not None:
            gap = (now - self.last_stamp).nanoseconds / 1e9
            if gap > self.seq_reset_timeout:
                self.get_logger().info(
                    '%.1fs 无消息，视为识别端重启，重置 seq 计数' % gap)
                self.last_seq = -1

        schema = int(msg.schema_version)
        if schema not in (0, self.expect_schema):
            self.get_logger().warn(
                '协议版本 %d 与实现 %d 不一致，请核对 INTERFACE.md'
                % (schema, self.expect_schema), throttle_duration_sec=10.0)

        cmd = msg.command.strip().lower()
        conf = float(msg.confidence)
        seq = int(msg.seq)

        if seq < self.last_seq:
            self.drop()
            return
        self.last_seq = seq

        if cmd not in COMMANDS:
            self.drop()
            return

        if cmd == 'idle':
            self.last_stamp = now
            self.target = None
            self.candidate = None
            self.candidate_count = 0
            return

        if conf < self.conf_threshold:
            self.drop()
            return

        self.last_stamp = now

        if cmd == self.candidate:
            self.candidate_count += 1
        else:
            self.candidate = cmd
            self.candidate_count = 1

        if self.candidate_count >= self.debounce_frames:
            if self.candidate == 'stop':
                self.stop_until = now + Duration(nanoseconds=int(self.stop_hold * 1e9))
            self.target = self.candidate

    def on_scan(self, msg):
        half = math.radians(30.0)
        estop = False
        for i, r in enumerate(msg.ranges):
            angle = msg.angle_min + i * msg.angle_increment
            if abs(angle) > half:
                continue
            if math.isfinite(r) and r < self.estop_distance:
                estop = True
                break
        self.estop = estop

    def on_set_mode(self, req, res):
        m = req.mode.strip().lower()
        if m not in ('gesture', 'keyboard', 'idle'):
            res.success = False
            res.message = 'unknown mode: ' + m
            return res
        self.mode = m
        if m != 'gesture':
            self.target = None
            self.out_v = 0.0
            self.out_w = 0.0
            self.ramping = False
            self.emit(0.0, 0.0, None)
        self.get_logger().info('mode -> %s' % m)
        res.success = True
        res.message = 'mode -> ' + m
        return res

    def on_timer(self):
        if self.mode != 'gesture':
            return
        now = self.get_clock().now()

        alive = False
        if self.last_stamp is not None:
            age = (now - self.last_stamp).nanoseconds / 1e9
            alive = age <= self.watchdog_timeout

        want = self.target if alive else None
        if self.estop_enabled and self.estop:
            want = None
        if want in MOTION_COMMANDS and self.stop_until is not None and now < self.stop_until:
            want = None

        if want in MOTION_COMMANDS:
            v, w = self.speeds_for(want)
            self.ramping = False
        elif self.out_v == 0.0 and self.out_w == 0.0:
            v, w = 0.0, 0.0
            self.ramping = False
        else:
            if not self.ramping:
                self.ramping = True
                self.ramp_from = (self.out_v, self.out_w)
                self.ramp_start = now
            v, w = self.ramp_step(now)

        self.out_v, self.out_w = v, w
        self.emit(v, w, want)

    def ramp_step(self, now):
        if self.decel_time <= 0.0 or self.ramp_start is None:
            self.ramping = False
            return 0.0, 0.0
        elapsed = (now - self.ramp_start).nanoseconds / 1e9
        k = 1.0 - elapsed / self.decel_time
        if k <= 0.0:
            self.ramping = False
            return 0.0, 0.0
        return self.ramp_from[0] * k, self.ramp_from[1] * k

    def speeds_for(self, label):
        v = min(self.base_speed, self.max_linear)
        if label == 'up':
            return v, 0.0
        if label == 'down':
            return -min(self.base_speed * self.back_ratio, self.max_linear), 0.0
        if label == 'left':
            return min(self.base_speed * self.turn_ratio, self.max_linear), self.turn_angular
        if label == 'right':
            return min(self.base_speed * self.turn_ratio, self.max_linear), -self.turn_angular
        return 0.0, 0.0

    def emit(self, v, w, want):
        msg = Twist()
        msg.linear.x = v
        msg.angular.z = w
        self.cmd_pub.publish(msg)

        if want != self.last_logged:
            self.last_logged = want
            if want is None:
                self.get_logger().info('停止 -> 减速 (v=%.3f w=%.3f)' % (v, w))
            else:
                self.get_logger().info('%s -> v=%.3f w=%.3f' % (want, v, w))

        is_zero = (v == 0.0 and w == 0.0)
        if is_zero and self.was_moving:
            self.get_logger().info('已停稳')
        self.was_moving = not is_zero


def main(args=None):
    rclpy.init(args=args)
    node = GestureCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.cmd_pub.publish(Twist())
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
