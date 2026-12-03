"""键盘指令工具：手打 up/down/left/right/stop，按 15 Hz 发布到 /gesture。"""
import threading

import rclpy
from rclpy.node import Node

from limo_gesture_interfaces.msg import Gesture

HELP = """
可用 command（回车执行，名称与 INTERFACE.md 一致）：
  f / up        前进（持续，直到换指令或按 s）
  b / down      后退
  l / left      左转
  r / right     右转
  f 3           前进 3 秒后自动停
  s / stop      发 stop（减速停车，锁 0.3s）
  o / off       停止发送（模拟手放下，靠看门狗兜底）
  q / quit      退出

注：f/b 是 up/down 的简写，实际发送的 command 就是 up/down。
"""

ALIAS = {
    'f': 'up', 'up': 'up', 'forward': 'up',
    'b': 'down', 'down': 'down', 'backward': 'down',
    'l': 'left', 'left': 'left',
    'r': 'right', 'right': 'right',
}
GESTURE = {
    'up': 'Thumbs-Up', 'down': 'Thumbs-Down', 'left': 'Left',
    'right': 'Right', 'stop': 'Stop', 'idle': '',
}


class GestureKeyboard(Node):

    def __init__(self):
        super().__init__('gesture_keyboard')
        self.confidence = float(self.declare_parameter('confidence', 0.9).value)
        self.rate = float(self.declare_parameter('rate', 15.0).value)
        self.schema = int(self.declare_parameter('schema_version', 1).value)

        self.pub = self.create_publisher(Gesture, '/gesture', 10)
        self.label = None
        self.deadline = None
        self.seq_no = 0
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info('键盘工具就绪，%.0fHz 发布到 /gesture' % self.rate)

    def set_command(self, line):
        line = line.strip().lower()
        if not line:
            return True
        if line in ('q', 'quit', 'exit'):
            return False

        parts = line.split()
        name = parts[0]

        if name in ('o', 'off', 'idle'):
            self.label = None
            self.deadline = None
            print('  [已停止发送] 0.5s 后看门狗触发减速')
            return True

        if name in ('s', 'stop'):
            self.label = 'stop'
            self.deadline = None
            print('  --> stop，持续发送中')
            return True

        label = ALIAS.get(name)
        if label is None:
            print('  未知指令: %s（可用 f/b/l/r/s/o/q）' % name)
            return True

        seconds = None
        if len(parts) > 1:
            try:
                seconds = float(parts[1])
            except ValueError:
                print('  时长必须是数字，例如: f 3')
                return True

        self.label = label
        if seconds:
            now = self.get_clock().now().nanoseconds / 1e9
            self.deadline = now + seconds
            print('  --> %s，持续 %.1fs' % (label, seconds))
        else:
            self.deadline = None
            print('  --> %s，持续中（按 s 停止）' % label)
        return True

    def tick(self):
        now = self.get_clock().now()
        if self.deadline is not None and now.nanoseconds / 1e9 >= self.deadline:
            self.label = None
            self.deadline = None
            print('  [时长到，自动停止发送]')

        if self.label is None:
            return

        msg = Gesture()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = 'camera'
        msg.schema_version = self.schema
        msg.seq = self.seq_no
        msg.gesture = GESTURE.get(self.label, '')
        msg.command = self.label
        msg.confidence = self.confidence
        msg.stable_ms = 0
        msg.model_id = 'keyboard'
        msg.latency_ms = 0.0
        self.seq_no += 1
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = GestureKeyboard()

    spinner = threading.Thread(target=_spin, args=(node,), daemon=True)
    spinner.start()

    print(HELP)
    try:
        while rclpy.ok():
            try:
                line = input('command> ')
            except EOFError:
                break
            if not node.set_command(line):
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.label = None
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _spin(node):
    try:
        rclpy.spin(node)
    except Exception:
        pass
