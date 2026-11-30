# -*- coding: utf-8 -*-
"""推理线程：读帧 → 检测 → 稳定判定 → 渲染 → 上报界面。"""
from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from detector import GestureDetector, GESTURE_COMMAND
from gesture import GestureStabilizer
from sources import CameraSource, VideoFolderSource

CMD_COLORS = {
    "up": (90, 200, 120),
    "down": (60, 150, 240),
    "left": (230, 170, 70),
    "right": (200, 120, 220),
    "stop": (70, 70, 220),
    "idle": (150, 150, 150),
}


@dataclass
class RunConfig:
    model_path: str
    source_type: str = "folder"
    video_dir: str = ""
    video_name: str = ""
    camera_index: int = 0
    imgsz: int = 416
    device: str = "cuda:0"
    conf: float = 0.5
    iou: float = 0.45
    loop: bool = True
    realtime: bool = True
    record_csv: bool = True
    logs_dir: str = ""


class InferenceWorker(QThread):
    frame_ready = pyqtSignal(dict)
    model_ready = pyqtSignal(dict)
    log = pyqtSignal(str)
    failed = pyqtSignal(str)
    finished_ok = pyqtSignal()

    def __init__(self, cfg: RunConfig, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self._stop = threading.Event()
        self._paused = False
        self.conf = cfg.conf
        self.imgsz = cfg.imgsz

    def stop(self) -> None:
        self._stop.set()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def set_runtime(self, conf: Optional[float] = None, imgsz: Optional[int] = None) -> None:
        if conf is not None:
            self.conf = float(conf)
        if imgsz is not None:
            self.imgsz = int(imgsz)

    def run(self) -> None:
        cfg = self.cfg
        source = None
        csv_file = None
        writer = None
        try:
            self.log.emit(f"正在加载模型 {Path(cfg.model_path).name} ...")
            detector = GestureDetector(cfg.model_path, device=cfg.device)
            self.model_ready.emit(
                {
                    "name": detector.info.name,
                    "classes": detector.classes,
                    "valid": detector.info.valid,
                    "message": detector.info.message,
                }
            )
            if not detector.info.valid:
                self.failed.emit(detector.info.message)
                return

            self.log.emit("模型加载完成，正在预热 ...")
            detector.warmup(imgsz=self.imgsz, rounds=3)

            if cfg.source_type == "camera":
                source = CameraSource(cfg.camera_index)
            else:
                source = VideoFolderSource(
                    cfg.video_dir, loop=cfg.loop, only=cfg.video_name or None
                )
            self.log.emit(f"视频源就绪：{source.describe()}")

            if cfg.record_csv:
                logs = Path(cfg.logs_dir or "logs")
                logs.mkdir(parents=True, exist_ok=True)
                csv_path = logs / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
                csv_file = csv_path.open("w", newline="", encoding="utf-8-sig")
                writer = csv.writer(csv_file)
                writer.writerow(
                    [
                        "stamp_ms",
                        "frame",
                        "source",
                        "raw_gesture",
                        "gesture",
                        "command",
                        "confidence",
                        "stable_ms",
                        "votes",
                        "latency_ms",
                    ]
                )
                self.log.emit(f"CSV 记录：{csv_path}")

            stabilizer = GestureStabilizer()
            stabilizer.reset(int(time.time() * 1000))

            frame_idx = 0
            fps_ema: Optional[float] = None
            last_t: Optional[float] = None
            last_cmd = ""
            source_name = getattr(source, "current_name", "")

            while not self._stop.is_set():
                if self._paused:
                    time.sleep(0.05)
                    last_t = None
                    continue

                t_frame = time.perf_counter()
                frame = source.read()
                if frame is None:
                    self.log.emit("视频播放结束")
                    break

                if getattr(source, "current_name", "") != source_name:
                    source_name = source.current_name
                    self.log.emit(f"切换到：{source_name}")

                dets, latency = detector.infer(
                    frame,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    iou=cfg.iou,
                )
                top = detector.pick_top(dets)
                raw_gesture = top.gesture if top else None
                raw_conf = top.confidence if top else 0.0

                now_ms = int(time.time() * 1000)
                state = stabilizer.update(raw_gesture, raw_conf, now_ms)

                now = time.perf_counter()
                if last_t is not None:
                    inst = 1.0 / max(now - last_t, 1e-6)
                    fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
                last_t = now

                annotated = self._annotate(
                    frame.copy(), dets, top, state, fps_ema, latency, detector.info.name
                )
                h, w, _ = annotated.shape
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                image = QImage(
                    rgb.data, w, h, 3 * w, QImage.Format_RGB888
                ).copy()

                self.frame_ready.emit(
                    {
                        "image": image,
                        "frame_idx": frame_idx,
                        "source": source_name,
                        "gesture": state.gesture,
                        "command": state.command,
                        "confidence": state.confidence,
                        "stable_ms": state.stable_ms,
                        "candidate": state.candidate,
                        "votes": state.votes,
                        "history": state.history,
                        "fps": fps_ema or 0.0,
                        "latency": latency,
                        "detections": len(dets),
                        "raw_gesture": raw_gesture,
                    }
                )

                if state.command != last_cmd:
                    if state.command != "idle":
                        self.log.emit(
                            f"指令 → {state.command.upper()}（{state.gesture} "
                            f"{state.confidence:.2f}）"
                        )
                    else:
                        self.log.emit("指令 → IDLE（无有效手势）")
                    last_cmd = state.command

                if writer is not None:
                    writer.writerow(
                        [
                            now_ms,
                            frame_idx,
                            source_name,
                            raw_gesture or "",
                            state.gesture or "",
                            state.command,
                            f"{state.confidence:.3f}",
                            state.stable_ms,
                            state.votes,
                            f"{latency:.1f}",
                        ]
                    )
                    if frame_idx % 30 == 0:
                        csv_file.flush()

                frame_idx += 1

                if cfg.realtime:
                    interval = 1.0 / max(source.fps, 1.0)
                    elapsed = time.perf_counter() - t_frame
                    if elapsed < interval:
                        time.sleep(interval - elapsed)

        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if source is not None:
                source.close()
            if csv_file is not None:
                csv_file.close()
            self.finished_ok.emit()

    @staticmethod
    def _annotate(
        frame: np.ndarray,
        dets,
        top,
        state,
        fps: Optional[float],
        latency: float,
        model_name: str,
    ) -> np.ndarray:
        color = CMD_COLORS.get(state.command, (150, 150, 150))

        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d.xyxy]
            is_top = top is not None and d is top
            dc = CMD_COLORS.get(GESTURE_COMMAND.get(d.gesture or "", ""), (180, 180, 180))
            cv2.rectangle(frame, (x1, y1), (x2, y2), dc, 3 if is_top else 1)
            label = f"{d.raw_name} {d.confidence:.2f}"
            tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            y_text = max(y1 - 6, th + 4)
            cv2.rectangle(
                frame, (x1, y_text - th - 4), (x1 + tw + 6, y_text + 2), dc, -1
            )
            cv2.putText(
                frame,
                label,
                (x1 + 3, y_text - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

        hud = f"FPS {fps or 0:4.1f} | {latency:4.1f} ms | {model_name} | {state.command.upper()}"
        cv2.rectangle(frame, (8, 8), (8 + 11 * len(hud), 34), (30, 30, 30), -1)
        cv2.putText(
            frame, hud, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (240, 240, 240), 1, cv2.LINE_AA,
        )

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 54), (w, h), color, -1)
        if state.command != "idle":
            text = (
                f"CMD  {state.command.upper()}   "
                f"{state.gesture} {state.confidence:.2f}   "
                f"stable {state.stable_ms / 1000.0:.1f}s"
            )
        else:
            text = "CMD  IDLE   waiting for gesture"
        cv2.putText(
            frame, text, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
            (20, 20, 20), 2, cv2.LINE_AA,
        )
        return frame
