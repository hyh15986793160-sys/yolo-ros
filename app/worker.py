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
from gesture import GestureStabilizer, raw_state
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
    # 左右基准：image=按画面方向（默认，不换算）；intent=按“我的左右”（Left/Right 对调 + 镜像预览）
    # 到底该用哪个取决于摄像头/素材的朝向，用界面上的「方向自检」实测一次再定。
    lr_mode: str = "image"
    # 稳定器开关：True=投票去抖（正常使用）；False=逐帧直出（对比/排障用）
    stabilize: bool = True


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
        self.lr_mode = cfg.lr_mode
        self.intent = False   # 是否按“我的左右”理解（预览镜像 + Left/Right 互换语义）
        self.stabilize = cfg.stabilize

    def stop(self) -> None:
        self._stop.set()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def set_runtime(
        self,
        conf: Optional[float] = None,
        imgsz: Optional[int] = None,
        lr_mode: Optional[str] = None,
        stabilize: Optional[bool] = None,
    ) -> None:
        if conf is not None:
            self.conf = float(conf)
        if imgsz is not None:
            self.imgsz = int(imgsz)
        if lr_mode is not None:
            self.lr_mode = str(lr_mode)
            self._apply_lr_mode()
        if stabilize is not None:
            self.stabilize = bool(stabilize)

    def _apply_lr_mode(self) -> None:
        """解析左右基准。

        不猜摄像头朝向——有的摄像头给的是“像照镜子”的画面（我指左，画面里也朝左），
        有的给的是真实方位（我指左，画面里朝右）。用界面上的「方向自检」实测决定，
        所以这里只认用户显式选的值，默认 image（原样，不做任何换算）。
        """
        mode = (self.lr_mode or "image").lower()
        self.intent = mode == "intent"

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
            self._apply_lr_mode()
            self.log.emit(
                "左右基准：" + ("我的左右（Left/Right 对调，预览镜像）"
                              if self.intent else "画面方向（原样，不换算）")
            )
            self.log.emit(
                "稳定器：" + ("开启（滑窗投票，低帧率自动放宽窗口）"
                             if self.stabilize else "关闭（逐帧直出，模型判什么就是什么）")
            )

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
                        "lr_mode",
                        "stabilize",
                    ]
                )
                self.log.emit(f"CSV 记录：{csv_path}")

            stabilizer = GestureStabilizer()
            stabilizer.reset(int(time.time() * 1000))
            tuned_window = stabilizer.window_ms

            frame_idx = 0
            fps_ema: Optional[float] = None
            last_t: Optional[float] = None
            last_cmd = ""
            last_cmd_log = -10**9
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

                # 摄像头是“人对着镜头”：你朝自己的左指，画面里是朝右。
                # 推理仍用原始像素（模型按画面方向训练，翻转会掉点），
                # 只在语义层把 Left/Right 换成“我的左右”，预览再翻给用户看。
                gesture = raw_gesture
                if self.intent and gesture in ("Left", "Right"):
                    gesture = "Right" if gesture == "Left" else "Left"

                now_ms = int(time.time() * 1000)
                if self.stabilize:
                    state = stabilizer.update(gesture, raw_conf, now_ms)

                    # 低帧率下窗口会被自动放大（否则 300ms 装不下 3 帧，永远凑不齐票），
                    # 只在窗口真正变化时打一行日志，避免刷屏。
                    tinfo = stabilizer.tune_info()
                    if tinfo["window_ms"] != tuned_window:
                        tuned_window = tinfo["window_ms"]
                        if tuned_window > 300:
                            self.log.emit(
                                f"帧率偏低（{tinfo['fps']:.1f} fps）：稳定器窗口 "
                                f"300→{tuned_window}ms，票数 {tinfo['agree']}/{tinfo['capacity']}"
                            )
                else:
                    # 稳定器关闭：逐帧直出，帧率/投票都不再限制指令
                    state = raw_state(gesture, raw_conf)

                now = time.perf_counter()
                if last_t is not None:
                    inst = 1.0 / max(now - last_t, 1e-6)
                    fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
                last_t = now

                annotated = self._annotate(
                    frame.copy(), dets, top, state, fps_ema, latency,
                    detector.info.name,
                    mirror_display=self.intent, intent=self.intent,
                    stabilize=self.stabilize,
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
                    # 关掉稳定器后指令会逐帧跳，日志限流到 400ms 一条，避免刷屏
                    if self.stabilize or now_ms - last_cmd_log >= 400:
                        if state.command != "idle":
                            self.log.emit(
                                f"指令 → {state.command.upper()}（{state.gesture} "
                                f"{state.confidence:.2f}）"
                            )
                        else:
                            self.log.emit("指令 → IDLE（无有效手势）")
                        last_cmd_log = now_ms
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
                            "intent" if self.intent else "image",
                            int(self.stabilize),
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
        mirror_display: bool = False,
        intent: bool = False,
        stabilize: bool = True,
    ) -> np.ndarray:
        """在原始帧上画框，再整体水平翻转成“自拍预览”。

        翻转必须在画框之后、写字之前：框跟着画面一起翻（坐标做 x' = w - x），
        文字重新按翻转后的坐标绘制，否则字会变成镜像反字。
        """
        color = CMD_COLORS.get(state.command, (150, 150, 150))
        frame = cv2.flip(frame, 1) if mirror_display else frame
        w_img = frame.shape[1]

        def to_display(xyxy):
            x1, y1, x2, y2 = xyxy
            if mirror_display:
                return (w_img - x2, y1, w_img - x1, y2)
            return (x1, y1, x2, y2)

        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in to_display(d.xyxy)]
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

        hud_lines = [
            f"FPS {fps or 0:4.1f} | {latency:4.1f} ms | {state.command.upper()}",
            f"{model_name} | LR {'INTENT' if intent else 'IMAGE'}"
            + (" | MIRROR" if mirror_display else "")
            + ("" if stabilize else " | STAB OFF"),
        ]
        w_img = frame.shape[1]
        scale = 0.52
        widest = max(
            cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            for t in hud_lines
        )
        if widest > w_img - 28:                      # 窄画面上按比例缩字号，避免被裁掉
            scale = max(0.30, scale * (w_img - 28) / widest)
        line_h = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][1] + 6
        cv2.rectangle(
            frame, (8, 8), (18 + int(widest * scale / 0.52), 12 + line_h * len(hud_lines)),
            (30, 30, 30), -1,
        )
        for i, t in enumerate(hud_lines):
            cv2.putText(
                frame, t, (14, 12 + line_h * (i + 1) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 240), 1, cv2.LINE_AA,
            )

        h, w = frame.shape[:2]
        bar_h = max(34, int(h * 0.13))
        cv2.rectangle(frame, (0, h - bar_h), (w, h), color, -1)
        if state.command != "idle":
            text = (
                f"CMD {state.command.upper()}  "
                f"{state.gesture} {state.confidence:.2f}  "
                + (f"stable {state.stable_ms / 1000.0:.1f}s" if stabilize else "no-stab")
            )
        else:
            text = "CMD IDLE  waiting for gesture"
        if intent and state.gesture in ("Left", "Right"):
            model_said = "Right" if state.gesture == "Left" else "Left"
            text += f"  (model saw {model_said})"
        bscale = 0.68
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, bscale, 2)[0][0]
        if tw > w - 32:
            bscale = max(0.34, bscale * (w - 32) / tw)
        cv2.putText(
            frame, text, (16, h - int(bar_h * 0.32)), cv2.FONT_HERSHEY_SIMPLEX,
            bscale, (20, 20, 20), 2, cv2.LINE_AA,
        )
        return frame
