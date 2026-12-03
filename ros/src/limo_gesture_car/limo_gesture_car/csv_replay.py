"""把识别端录制的 session_*.csv 按原时序回放成 /gesture 消息。

识别端（Windows，PyQt）目前只把逐帧结果写进 CSV，没有 ROS 发布者。
本节点读这张表，按原始时间间隔重新发布 Gesture，用来在不改动识别端、
也不需要 Udp 桥的前提下，验证「真实识别数据 → 小车」这条链路。

用法：
  ros2 run limo_gesture_car csv_replay \
      --ros-args -p csv:=/home/wpc/sessions/session_20261201_153000.csv

参数：
  csv            必填，CSV 绝对路径
  speed          时间倍率，2.0 = 两倍速（默认 1.0）
  loop           播完从头再来（默认 false）
  start          从第几秒开始播（默认 0.0）
  tail_sec       播完后静默多久再收尾（默认 1.0），交给看门狗停车
  model_id       填进消息的 model_id（默认 csv_replay）
  tick_rate      检查游标的频率 Hz（默认 50）

CSV 列（由 app/worker.py 写出）：
  stamp_ms, frame, source, raw_gesture, gesture, command,
  confidence, stable_ms, votes, latency_ms, lr_mode, stabilize
"""
import csv
import os

import rclpy
from rclpy.node import Node

from limo_gesture_interfaces.msg import Gesture


class CsvReplay(Node):

    def __init__(self):
        super().__init__('csv_replay')

        p = self.declare_parameter
        self.path = str(p('csv', '').value).strip()
        self.speed = max(0.01, float(p('speed', 1.0).value))
        self.loop = bool(p('loop', False).value)
        self.start = float(p('start', 0.0).value)
        self.tail = max(0.0, float(p('tail_sec', 1.0).value))
        self.frame_id = str(p('frame_id', 'camera').value)
        self.schema = int(p('schema_version', 1).value)
        self.model_id = str(p('model_id', 'csv_replay').value)
        tick_hz = float(p('tick_rate', 50.0).value)

        self.pub = self.create_publisher(Gesture, '/gesture', 10)
        self.seq = 0
        self.idx = 0
        self.t0 = None
        self.finished = False
        self.rows = []
        self.duration = 0.0
        self.counts = {}
        self.invalid = 0
        self.lr_mode = ''

        if not self.load():
            return
        self.create_timer(1.0 / max(tick_hz, 1.0), self.tick)

    # ---------- 读取 ----------

    def load(self):
        if not self.path:
            self.get_logger().error('缺少参数 csv，例如 -p csv:=/home/wpc/s.csv')
            return False
        if not os.path.isfile(self.path):
            self.get_logger().error('找不到文件：%s' % self.path)
            return False

        rows = []
        with open(self.path, 'r', encoding='utf-8-sig', newline='') as fp:
            reader = csv.DictReader(fp)
            fields = set(reader.fieldnames or [])
            need = {'stamp_ms', 'command', 'confidence'}
            missing = need - fields
            if missing:
                self.get_logger().error(
                    'CSV 缺列：%s（实际列：%s）'
                    % (', '.join(sorted(missing)), ', '.join(sorted(fields))))
                return False
            for raw in reader:
                t = self._num(raw.get('stamp_ms'), None)
                if t is None:
                    continue
                cmd = (raw.get('command') or '').strip().lower()
                rows.append({
                    't': t / 1000.0,
                    'command': cmd,
                    'gesture': (raw.get('gesture') or '').strip(),
                    'confidence': self._num(raw.get('confidence'), 0.0),
                    'stable_ms': int(self._num(raw.get('stable_ms'), 0)),
                    'latency_ms': self._num(raw.get('latency_ms'), 0.0),
                    'lr_mode': (raw.get('lr_mode') or '').strip(),
                })

        if not rows:
            self.get_logger().error('CSV 里没有可用数据行：%s' % self.path)
            return False

        rows.sort(key=lambda r: r['t'])
        base = rows[0]['t']
        for r in rows:
            r['t'] = max(0.0, r['t'] - base)
        total = rows[-1]['t']

        if self.start > 0.0:
            rows = [r for r in rows if r['t'] >= self.start]
            if not rows:
                self.get_logger().error(
                    'start=%.1fs 之后没有数据（总时长 %.1fs）'
                    % (self.start, total))
                return False
            off = rows[0]['t']
            for r in rows:
                r['t'] -= off

        self.rows = rows
        self.duration = rows[-1]['t']
        self.collect_stats()

        self.get_logger().info(
            '载入 %s' % os.path.basename(self.path))
        self.get_logger().info(
            '共 %d 帧 / %.2fs，平均 %.1f Hz，时间倍率 %.2fx'
            % (len(rows), self.duration,
               len(rows) / self.duration if self.duration > 0 else 0.0,
               self.speed))
        self.get_logger().info('指令分布：%s' % self.describe_counts())
        if self.lr_mode:
            self.get_logger().info('CSV 记录的左右基准：%s' % self.lr_mode)
        if self.invalid:
            self.get_logger().warn(
                '有 %d 帧 command 不在白名单内，会照原样发出（小车侧应丢弃）'
                % self.invalid)
        return True

    def collect_stats(self):
        for r in self.rows:
            self.counts[r['command']] = self.counts.get(r['command'], 0) + 1
            if r['command'] not in ('up', 'down', 'left', 'right', 'stop', 'idle'):
                self.invalid += 1
            if not self.lr_mode and r['lr_mode']:
                self.lr_mode = r['lr_mode']

    def describe_counts(self):
        if not self.counts:
            return '（空）'
        parts = ['%s=%d' % (k, v) for k, v in sorted(self.counts.items())]
        return '，'.join(parts)

    @staticmethod
    def _num(value, default):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    # ---------- 回放 ----------

    def tick(self):
        if not self.rows or self.finished:
            return

        now = self.get_clock().now()
        if self.t0 is None:
            self.t0 = now
            self.get_logger().info(
                '开始回放，Ctrl+C 结束；播完会静默 %.1fs 交给看门狗' % self.tail)

        elapsed = (now - self.t0).nanoseconds / 1e9 * self.speed

        while self.idx < len(self.rows) and self.rows[self.idx]['t'] <= elapsed:
            self.publish_row(self.rows[self.idx])
            self.idx += 1

        if self.idx < len(self.rows):
            return

        if self.loop:
            self.idx = 0
            self.t0 = now
            self.get_logger().info('循环播放，回到开头')
            return

        if elapsed > self.duration + self.tail:
            self.finished = True
            self.get_logger().info(
                '回放结束：%d 帧 / %.2fs；已停发，0.5s 内看门狗应触发减速停车'
                % (len(self.rows), self.duration))
            self.get_logger().info('指令分布：%s' % self.describe_counts())

    def publish_row(self, row):
        msg = Gesture()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.schema_version = self.schema
        msg.seq = self.seq
        self.seq += 1
        msg.gesture = row['gesture']
        msg.command = row['command']
        msg.confidence = float(row['confidence'])
        msg.stable_ms = int(row['stable_ms'])
        msg.model_id = self.model_id
        msg.latency_ms = float(row['latency_ms'])
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = CsvReplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
