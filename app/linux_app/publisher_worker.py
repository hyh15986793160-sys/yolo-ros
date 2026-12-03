"""在 InferenceWorker 上挂一个 UDP 心跳，不改上游任何一行。

做法只有两件事：
1. 子类化 worker.InferenceWorker，多接两个已有的 Qt 信号
   （frame_ready 拿逐帧结果，model_ready 拿权重名）；
2. 起一个 15 Hz 的 QTimer 发心跳。

因为 run() 里的推理、稳定器、CSV 落盘全部原样复用，
所以界面、`ui_main`、`worker.py` 都不需要复制或修改。

心跳单独用定时器、不用帧回调，原因：
  - INTERFACE 第 7 节要求「指令不变时也按 15 Hz 持续发布」，
    而推理帧率可能是 6 fps（CPU）也可能 30 fps，不能拿帧率当心跳；
  - 暂停 / 视频播完时没有新帧，若继续发最后一条指令，车会一直跑。
    因此超过 STALE_SEC 没有新帧就改发 idle。
"""
import time

from PyQt5.QtCore import QTimer

from worker import InferenceWorker

import bridge_config as config
from udp_sender import UdpSender


class PublishingWorker(InferenceWorker):

    def __init__(self, cfg, parent=None):
        super().__init__(cfg, parent)

        self._sender = UdpSender(config.HOST, config.PORT, config.ENABLED)
        self._model_id = ''
        self._frame = None
        self._frame_at = 0.0

        # 两个信号都已由上游 emit，这里只是多挂一个槽，不影响原来的界面刷新
        self.frame_ready.connect(self._on_frame)
        self.model_ready.connect(self._on_model)

        interval = int(round(1000.0 / max(config.HZ, 1.0)))
        self._timer = QTimer(self)
        self._timer.setInterval(interval)
        self._timer.timeout.connect(self._flush)
        self._timer.start()

        print('[bridge] %s，心跳 %.0f Hz' % (self._sender.describe(), config.HZ))

    # ---------- 信号槽 ----------

    def _on_model(self, info):
        self._model_id = str(info.get('name') or '')

    def _on_frame(self, data):
        self._frame = data
        self._frame_at = time.monotonic()

    def _flush(self):
        if not self._sender.enabled:
            return
        fresh = (self._frame is not None
                 and time.monotonic() - self._frame_at <= config.STALE_SEC)
        if fresh:
            self._sender.send(self._frame, self._model_id, self._lr_mode())
        else:
            self._sender.send_idle(self._model_id, self._lr_mode())

    def _lr_mode(self):
        # 用运行时的 lr_mode（界面「左右基准」可在运行中切换），不是启动时那份 cfg
        return str(getattr(self, 'lr_mode', 'image') or 'image')

    # ---------- 收尾 ----------

    def stop(self):
        super().stop()
        self._timer.stop()
