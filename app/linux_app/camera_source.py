"""摄像头源：绕开 MJPEG/YUYV 的带宽陷阱，并做分辨率降级。

上游 `sources.CameraSource` 硬请求 1280x720：

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):

有两层坑：

1. **像素格式**：OpenCV 在 Linux 上不指定 FOURCC 时按 YUYV（未压缩）协商，
   1280x720@30 的 YUYV 约需 442 Mbps，超过 USB 2.0 实际带宽，
   于是 `cap.set()` 返回成功、`cap.read()` 一直拿不到帧（`select() timeout`）。
   同一台摄像头用 MJPG 就能出帧——MJPG 是压过的，带宽只要十分之一。

2. **码流截断**：USB 直通带宽吃紧时，MJPG 帧会缺数据，解码器不报错，
   而是给出"顶部有内容、下部整片黑"的半张图。这种帧喂给 YOLO 等于黑图，
   而 `read()` 依然返回 True，光看返回值发现不了。所以选档时要看像素。

做法：分辨率 × 格式逐档试，每档连读几帧取最后一帧判截断；
第一档"能出帧且不截断"的胜出。全都截断时退而取第一档能出帧的，
保证程序还能跑，同时把警告打出来。
"""
from __future__ import annotations

import sys
import time

import cv2

from sources import CameraSource

# 优先高分辨率，逐级降级
SIZES = (
    (1280, 720),
    (960, 540),
    (848, 480),
    (640, 480),
    (640, 360),
    (424, 240),
    (320, 240),
)

FOURCCS = ('MJPG', None)   # None = 不指定，走驱动默认（通常是 YUYV）

PROBE_FRAMES = 3           # 每档读几帧再判断，避开开流瞬间的空帧
PROBE_GAP = 0.03


class RobustCameraSource(CameraSource):
    """属性集与父类一致，父类的 read/describe/close 直接复用。"""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        tried = []
        skipped = []
        fallback = None          # 第一档"能出帧但截断"的 (cap, w, h, fourcc)

        for w, h in self._sizes(width, height):
            for fourcc in FOURCCS:
                label = '%dx%d %s' % (w, h, fourcc or 'default')
                tried.append(label)
                cap = self._open(index, w, h, fourcc)
                if cap is None:
                    continue

                frame = self._grab(cap)
                if frame is None:
                    cap.release()
                    continue

                if self._truncated(frame):
                    skipped.append(label)
                    if fallback is None:
                        fallback = (cap, label)
                    else:
                        cap.release()
                    continue

                self._adopt(cap, index, label, frame)
                return

        if fallback is not None:
            cap, label = fallback
            self._adopt(cap, index, label, None)
            print('[camera] 警告：所有档位都有截断，暂用 %s；'
                  '若画面只有顶部一条，说明 USB 带宽不足' % label)
            return

        raise RuntimeError(
            '摄像头 %d 没有可用组合，试过：%s' % (index, ', '.join(tried)))

    # ---------- 内部 ----------

    def _adopt(self, cap, index, label, frame):
        self.cap = cap
        self.index = index
        self.current_name = 'camera:%d' % index
        if frame is None:
            print('[camera] %d %s 出帧' % (index, label))
        else:
            print('[camera] %d %s 出帧，实到 %dx%d'
                  % (index, label, frame.shape[1], frame.shape[0]))

    @staticmethod
    def _grab(cap):
        """连读几帧取最后一帧：开流初期常常是空帧，只看第一帧会误判。"""
        last = None
        for i in range(PROBE_FRAMES):
            ok, frame = cap.read()
            if ok and frame is not None:
                last = frame
            time.sleep(PROBE_GAP)
        return last

    @staticmethod
    def _truncated(frame):
        """顶部有内容、底部整片黑 —— MJPEG 丢包的典型形态。"""
        h = frame.shape[0]
        band = max(1, h // 10)
        top = float(frame[:band].mean())
        bottom = float(frame[-band:].mean())
        return bottom < 3.0 and top > 15.0

    @staticmethod
    def _sizes(width, height):
        seen = set()
        for size in ((width, height),) + SIZES:
            if size not in seen:
                seen.add(size)
                yield size

    @staticmethod
    def _open(index, w, h, fourcc):
        if sys.platform.startswith('linux'):
            backends = (cv2.CAP_V4L2, cv2.CAP_ANY)
        elif sys.platform.startswith('win'):
            backends = (cv2.CAP_DSHOW, cv2.CAP_ANY)
        else:
            backends = (cv2.CAP_ANY,)

        cap = None
        for backend in backends:
            candidate = cv2.VideoCapture(index, backend)
            if candidate.isOpened():
                cap = candidate
                break
            candidate.release()
        if cap is None:
            return None

        # 必须先 FOURCC 后分辨率：V4L2 在 S_FMT 时就把格式定下来
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
