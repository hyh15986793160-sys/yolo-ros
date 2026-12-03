"""JSON over UDP 发送端。

INTERFACE.md 第 1 节明确「传输方式本版不做限制：JSON over UDP 均可承载」，
第 11 节把「最终传输方式」列为待确认项。这里选 UDP 的理由：
识别端跑在宿主机（有 GPU），ROS 跑在虚拟机，两边跨机器；
UDP 无连接、丢一帧无害，且不需要在 conda 环境里装 rclpy。
"""
from __future__ import annotations

import json
import socket
import time


class UdpSender:

    def __init__(self, host: str, port: int, enabled: bool = True):
        self.host = host
        self.port = port
        self.enabled = bool(enabled) and bool(host)
        self.seq = 0
        self.sent = 0
        self.errors = 0
        self._last_warn = 0.0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def describe(self) -> str:
        if not self.enabled:
            return 'UDP 已关闭（GESTURE_UDP_ENABLE=0），只做本地显示'
        return 'UDP -> %s:%d' % (self.host, self.port)

    # ---------- 对外 ----------

    def send(self, frame: dict, model_id: str, lr_mode: str) -> None:
        gesture = frame.get('gesture') or None
        self._emit({
            'schema_version': 1,
            'stamp': int(time.time() * 1000),
            'seq': self._next_seq(),
            'gesture': gesture,
            'command': str(frame.get('command') or 'idle'),
            'confidence': round(float(frame.get('confidence') or 0.0), 3),
            'stable_ms': int(frame.get('stable_ms') or 0),
            'model_id': model_id,
            'latency_ms': round(float(frame.get('latency') or 0.0), 1),
            'lr_mode': lr_mode,
        })

    def send_idle(self, model_id: str, lr_mode: str) -> None:
        """识别停摆（暂停 / 播完 / 无新帧）时的心跳。

        继续发 idle 而不是干脆不发，是为了区分「识别端活着但没手势」
        和「识别端死了」——后者靠对端 0.5 s 看门狗判定。
        """
        self._emit({
            'schema_version': 1,
            'stamp': int(time.time() * 1000),
            'seq': self._next_seq(),
            'gesture': None,
            'command': 'idle',
            'confidence': 0.0,
            'stable_ms': 0,
            'model_id': model_id,
            'latency_ms': 0.0,
            'lr_mode': lr_mode,
        })

    # ---------- 内部 ----------

    def _next_seq(self) -> int:
        seq = self.seq
        self.seq += 1
        return seq

    def _emit(self, packet: dict) -> None:
        if not self.enabled:
            return
        try:
            data = json.dumps(packet, ensure_ascii=False).encode('utf-8')
            self.sock.sendto(data, (self.host, self.port))
            self.sent += 1
        except OSError as exc:
            # 网络抖动不能打断推理；桥那边有看门狗兜底。
            self.errors += 1
            now = time.monotonic()
            if now - self._last_warn > 5.0:
                self._last_warn = now
                print('[udp] 发送失败（累计 %d 次）：%s' % (self.errors, exc))
