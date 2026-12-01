"""模拟识别端：按预设序列发布手势指令，用于识别端未就绪时跑通全链路。"""
import rclpy
from rclpy.node import Node

from limo_gesture_interfaces.msg import Gesture

GESTURE = {
    'up': 'Thumbs-Up', 'down': 'Thumbs-Down', 'left': 'Left',
    'right': 'Right', 'stop': 'Stop', 'idle': '',
}


class FakeGesturePublisher(Node):

    def __init__(self):
        super().__init__('fake_gesture_publisher')
        self.declare_parameter('sequence', 'up,left,up,right,stop')
        self.declare_parameter('hold_sec', 2.0)
        self.declare_parameter('loop', False)
        self.declare_parameter('confidence', 0.9)
        self.declare_parameter('rate', 15.0)
        self.declare_parameter('schema_version', 1)

        seq = self.get_parameter('sequence').value
        self.labels = [s.strip() for s in seq.split(',') if s.strip()]
        self.hold = float(self.get_parameter('hold_sec').value)
        self.loop = bool(self.get_parameter('loop').value)
        self.conf = float(self.get_parameter('confidence').value)
        self.rate = float(self.get_parameter('rate').value)
        self.schema = int(self.get_parameter('schema_version').value)

        self.pub = self.create_publisher(Gesture, '/gesture', 10)
        self.idx = 0
        self.seq_no = 0
        self.t0 = self.get_clock().now()
        self.done = False
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(
            'sequence=%s hold=%.1fs loop=%s rate=%.0fHz'
            % (self.labels, self.hold, self.loop, self.rate))

    def tick(self):
        if self.done:
            return

        now = self.get_clock().now()
        elapsed = (now - self.t0).nanoseconds / 1e9
        if elapsed >= self.hold:
            self.idx += 1
            self.t0 = now
            if self.idx >= len(self.labels):
                if self.loop:
                    self.idx = 0
                else:
                    self.done = True
                    self.get_logger().info('序列播完，停止发布（触发看门狗）')
                    return

        cmd = self.labels[self.idx]
        msg = Gesture()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = 'camera'
        msg.schema_version = self.schema
        msg.seq = self.seq_no
        msg.gesture = GESTURE.get(cmd, '')
        msg.command = cmd
        msg.confidence = self.conf
        msg.stable_ms = 0
        msg.model_id = 'fake'
        msg.latency_ms = 0.0
        self.seq_no += 1
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FakeGesturePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
