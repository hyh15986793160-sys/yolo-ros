"""UDP JSON → /gesture 桥节点。

识别端（linux_app/udp_sender.py）把稳定后的指令按 15 Hz 打成 JSON 发 UDP，
本节点收包、转成 Gesture，发布到 /gesture，后面接的就是 gesture_commander。

为什么不做成 ROS 话题直连：
  识别端在宿主机（conda + CUDA），ROS 在虚拟机，跨机器；
  在 conda 里 import rclpy 要凑 Python 3.10 + 同一份 DDS，成本远高于几十行 UDP。

用法：
  ros2 run limo_gesture_car gesture_bridge
  ros2 run limo_gesture_car gesture_bridge --ros-args -p listen_port:=52002

参数：
  listen_host  绑定地址，默认 0.0.0.0（接受同网段其他机器）
  listen_port  默认 52001，需与识别端 GESTURE_UDP_PORT 一致
  check_rate   收包轮询频率 Hz，默认 60
"""
import json
import socket

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32

from limo_gesture_interfaces.msg import Gesture


class GestureBridge(Node):

    def __init__(self):
        super().__init__('gesture_bridge')

        p = self.declare_parameter
        self.host = str(p('listen_host', '0.0.0.0').value)
        self.port = int(p('listen_port', 52001).value)
        check_hz = float(p('check_rate', 60.0).value)

        self.pub = self.create_publisher(Gesture, '/gesture', 10)
        self.bad_pub = self.create_publisher(Int32, '/bridge_bad', 10)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.bind((self.host, self.port))
        except OSError as exc:
            self.get_logger().error(
                '绑定 %s:%d 失败：%s（端口被占用？）'
                % (self.host, self.port, exc))
            raise
        self.sock.setblocking(False)

        self.got = 0
        self.bad = 0
        self.last_rx = None
        self.last_report = self.get_clock().now()
        self.create_timer(1.0 / max(check_hz, 1.0), self.poll)

        self.get_logger().info(
            'UDP 监听 %s:%d -> /gesture（识别端 GESTURE_UDP_HOST 填本机 IP）'
            % (self.host, self.port))

    # ---------- 收包 ----------

    def poll(self):
        for _ in range(32):              # 一次最多处理 32 个包，别把定时器拖住
            try:
                data, _peer = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            except OSError as exc:
                self.get_logger().warn('UDP 收包出错：%s' % exc,
                                       throttle_duration_sec=5.0)
                break
            self._on_packet(data)

        now = self.get_clock().now()
        if (now - self.last_report).nanoseconds / 1e9 >= 10.0:
            self.last_report = now
            age = '无'
            if self.last_rx is not None:
                age = '%.1fs 前' % ((now - self.last_rx).nanoseconds / 1e9)
            self.get_logger().info(
                '收包 %d，坏包 %d，最后一包 %s' % (self.got, self.bad, age))

    def _on_packet(self, data):
        # 注意：不要把这个方法命名为 handle。
        # rclpy.node.Node.handle 是返回底层句柄的属性，Node.__init__ 里会
        # `with self.handle:` 使用它；子类一旦定义同名方法就会覆盖该属性，
        # 导致构造节点时抛 AttributeError: __enter__。
        try:
            pkt = json.loads(data.decode('utf-8'))
            msg = Gesture()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'camera'
            msg.schema_version = int(pkt.get('schema_version', 1))
            msg.seq = int(pkt.get('seq', 0))
            msg.gesture = pkt.get('gesture') or ''
            msg.command = str(pkt.get('command', 'idle')).strip().lower()
            msg.confidence = float(pkt.get('confidence') or 0.0)
            msg.stable_ms = int(pkt.get('stable_ms') or 0)
            msg.model_id = str(pkt.get('model_id') or '')
            msg.latency_ms = float(pkt.get('latency_ms') or 0.0)
        except (ValueError, TypeError, UnicodeDecodeError, AttributeError) as exc:
            self.bad += 1
            self.bad_pub.publish(Int32(data=self.bad))
            self.get_logger().warn('坏包已丢弃：%s' % exc,
                                   throttle_duration_sec=5.0)
            return

        self.got += 1
        self.last_rx = self.get_clock().now()
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = GestureBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.sock.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
