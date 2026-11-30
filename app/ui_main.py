# -*- coding: utf-8 -*-
"""PyQt5 主界面。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import time
from collections import Counter

from PyQt5.QtCore import QRect, Qt, QTimer
from PyQt5.QtGui import QColor, QImage, QPainter, QTextOption
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QApplication,
)

from detector import scan_model_files
from sources import list_videos
from worker import InferenceWorker, RunConfig

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
VIDEO_DIR = REPO_ROOT / "video"
SETTINGS_PATH = APP_DIR / "settings.json"

CMD_STYLE = {
    "up": "#0F6E56",
    "down": "#993C1D",
    "left": "#185FA5",
    "right": "#534AB7",
    "stop": "#A32D2D",
    "idle": "#5F5E5A",
}


class VideoView(QWidget):
    """直接绘制 QImage，避免 QLabel 每帧改尺寸触发整窗重排。"""

    def __init__(self, hint: str = ""):
        super().__init__()
        self._image: QImage | None = None
        self._hint = hint
        self.setMinimumSize(560, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    def set_image(self, image: QImage | None) -> None:
        self._image = image
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#141414"))
        if self._image is None or self._image.isNull():
            painter.setPen(QColor("#B4B2A9"))
            painter.drawText(self.rect(), Qt.AlignCenter, self._hint)
            return
        iw, ih = self._image.width(), self._image.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = max(1, int(iw * scale)), max(1, int(ih * scale))
        x, y = (self.width() - w) // 2, (self.height() - h) // 2
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawImage(QRect(x, y, w, h), self._image)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker: InferenceWorker | None = None
        self._pending: dict | None = None
        self._running = False
        self._paused = False
        self._calib: dict | None = None   # 方向自检的采集状态

        self.setWindowTitle("手势识别可视化中转 · YOLO 稳定性测试")
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        w = min(1320, int(avail.width() * 0.92)) if avail else 1180
        h = min(840, int(avail.height() * 0.90)) if avail else 720
        self.resize(max(w, 980), max(h, 640))
        self._build_ui()
        self._load_models()
        self._refresh_video_info()
        self._load_settings()

        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._apply_pending)
        self._ui_timer.start(33)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)

        self.video_view = VideoView("选择视频源后点击「开始」")
        outer.addWidget(self.video_view, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(372)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel = QWidget()
        scroll.setWidget(panel)
        outer.addWidget(scroll, 0)

        col = QVBoxLayout(panel)
        col.setContentsMargins(4, 4, 8, 4)
        col.setSpacing(10)

        model_box = QGroupBox("模型")
        mv = QVBoxLayout(model_box)
        self.model_combo = QComboBox()
        mv.addWidget(self.model_combo)
        self.model_info = QLabel("选择权重后点击开始")
        self.model_info.setWordWrap(True)
        self.model_info.setStyleSheet("color:#5F5E5A;")
        mv.addWidget(self.model_info)
        col.addWidget(model_box)

        src_box = QGroupBox("视频源")
        sv = QVBoxLayout(src_box)
        self.source_combo = QComboBox()
        self.source_combo.addItem("视频文件夹 video/（优先）", "folder")
        self.source_combo.addItem("摄像头", "camera")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        sv.addWidget(self.source_combo)

        row_vid = QHBoxLayout()
        row_vid.addWidget(QLabel("视频文件"))
        self.video_combo = QComboBox()
        row_vid.addWidget(self.video_combo, 1)
        sv.addLayout(row_vid)

        row_cam = QHBoxLayout()
        row_cam.addWidget(QLabel("摄像头序号"))
        self.camera_spin = QSpinBox()
        self.camera_spin.setRange(0, 9)
        self.camera_spin.setFixedWidth(64)
        self.camera_spin.setEnabled(False)
        row_cam.addWidget(self.camera_spin)
        row_cam.addStretch(1)
        sv.addLayout(row_cam)

        self.video_info = QLabel("")
        self.video_info.setWordWrap(True)
        self.video_info.setStyleSheet("color:#5F5E5A;")
        sv.addWidget(self.video_info)
        col.addWidget(src_box)

        param_box = QGroupBox("参数")
        form = QFormLayout(param_box)
        form.setLabelAlignment(Qt.AlignLeft)

        conf_row = QHBoxLayout()
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(30, 90)
        self.conf_slider.setValue(50)
        self.conf_value = QLabel("0.50")
        self.conf_value.setFixedWidth(38)
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        conf_row.addWidget(self.conf_slider, 1)
        conf_row.addWidget(self.conf_value)
        form.addRow("置信度", conf_row)

        self.imgsz_combo = QComboBox()
        for size in (320, 416, 640):
            self.imgsz_combo.addItem(str(size), size)
        self.imgsz_combo.setCurrentIndex(1)
        self.imgsz_combo.currentIndexChanged.connect(self._on_runtime_changed)
        form.addRow("推理尺寸", self.imgsz_combo)

        self.device_combo = QComboBox()
        self.device_combo.addItem("CUDA (GPU)", "cuda:0")
        self.device_combo.addItem("CPU", "cpu")
        if not self._cuda_available():
            self.device_combo.setCurrentIndex(1)
        form.addRow("设备", self.device_combo)

        self.realtime_check = QCheckBox("按视频帧率播放")
        self.realtime_check.setChecked(True)
        form.addRow("", self.realtime_check)

        self.loop_check = QCheckBox("循环播放")
        self.loop_check.setChecked(True)
        form.addRow("", self.loop_check)

        self.record_check = QCheckBox("记录 CSV")
        self.record_check.setChecked(True)
        form.addRow("", self.record_check)

        lr_row = QHBoxLayout()
        lr_row.setSpacing(6)
        self.lr_combo = QComboBox()
        self.lr_combo.addItem("画面方向（默认，不换算）", "image")
        self.lr_combo.addItem("我的左右（左右对调 + 镜像预览）", "intent")
        self.lr_combo.setToolTip(
            "决定输出的 left/right 按谁的方向算。\n\n"
            "· 画面方向：模型判什么就是什么。你指的画面左侧 → left。\n"
            "   摄像头画面本来就“像照镜子”（我指左、画面里也朝左）时，用这个就对了。\n"
            "· 我的左右：把模型输出的 Left/Right 对调，并把预览水平镜像。\n"
            "   摄像头给的是真实方位（我指左、画面里朝右）时，用这个才不反。\n\n"
            "拿不准就点右边的「方向自检」实测一次，结果会自动存下来。"
        )
        self.lr_combo.currentIndexChanged.connect(self._on_lr_changed)
        lr_row.addWidget(self.lr_combo, 1)

        self.calib_btn = QPushButton("方向自检")
        self.calib_btn.setFixedWidth(84)
        self.calib_btn.setToolTip(
            "先点“开始”让画面跑起来，再点这里：按提示朝自己的左边指 3 秒，\n"
            "工具会统计模型的判定并自动选好左右基准。"
        )
        self.calib_btn.clicked.connect(self._start_calibration)
        lr_row.addWidget(self.calib_btn)
        form.addRow("左右基准", lr_row)

        self.stab_check = QCheckBox("启用稳定器（滑窗投票去抖）")
        self.stab_check.setChecked(True)
        self.stab_check.setToolTip(
            "关闭后模型每帧判什么就输出什么，HUD 会标 STAB OFF。\n\n"
            "· 开启：窗口内 3 票以上才切换指令，手抖和单帧误检不会变成指令，\n"
            "   代价是反应慢 0.1~0.3 秒；低帧率下窗口会自动放大。\n"
            "· 关闭：响应最快，但换手势瞬间会在新旧指令之间闪，漏检一帧就掉回 IDLE。\n\n"
            "排查“指令一直出不来”时可以先关掉：关掉后正常，说明卡在等票\n"
            "（帧率太低或左右在摇摆）；关掉后依然不出，问题在模型或画面朝向。\n"
            "运行中可随时切换。"
        )
        self.stab_check.toggled.connect(self._on_stab_toggled)
        form.addRow("", self.stab_check)
        col.addWidget(param_box)
        col.addWidget(param_box)

        result_box = QGroupBox("识别结果")
        rv = QVBoxLayout(result_box)

        self.gesture_label = QLabel("手势 —")
        self.gesture_label.setStyleSheet("font-size:16px; font-weight:500;")
        rv.addWidget(self.gesture_label)

        self.command_label = QLabel("IDLE")
        self.command_label.setStyleSheet(
            "font-size:30px; font-weight:500; color:#5F5E5A;"
        )
        rv.addWidget(self.command_label)

        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setFormat("置信度 %p%")
        rv.addWidget(self.conf_bar)

        self.stable_label = QLabel("稳定 0.0 s")
        rv.addWidget(self.stable_label)

        self.vote_label = QLabel("投票 —")
        self.vote_label.setStyleSheet("color:#5F5E5A;")
        rv.addWidget(self.vote_label)

        self.history_label = QLabel("最近 —")
        self.history_label.setWordWrap(True)
        self.history_label.setStyleSheet("color:#5F5E5A;")
        rv.addWidget(self.history_label)
        col.addWidget(result_box)

        perf_box = QGroupBox("性能")
        pv = QVBoxLayout(perf_box)
        self.perf_label = QLabel("FPS —\n延迟 —\n帧 —")
        pv.addWidget(self.perf_label)
        col.addWidget(perf_box)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("开始")
        self.pause_btn = QPushButton("暂停")
        self.stop_btn = QPushButton("停止")
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._start)
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.stop_btn.clicked.connect(self._stop)
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.pause_btn)
        btn_row.addWidget(self.stop_btn)
        col.addLayout(btn_row)

        log_box = QGroupBox("事件日志")
        lv = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(600)
        self.log_view.setFixedHeight(118)
        self.log_view.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.log_view.setWordWrapMode(QTextOption.WrapAnywhere)
        lv.addWidget(self.log_view)
        col.addWidget(log_box)

        col.addStretch(1)
        self.statusBar().showMessage("就绪")

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:  # noqa: BLE001
            return False

    def _load_models(self) -> None:
        # 只扫仓库内目录：外部备份目录（手势课设资源/weights）只作冷备份，不进下拉框
        files = scan_model_files(REPO_ROOT / "yolo" / "weights" / "weights")
        self.model_combo.clear()
        for p in files:
            self.model_combo.addItem(p.name, str(p))
            self.model_combo.setItemData(
                self.model_combo.count() - 1, str(p), Qt.ToolTipRole
            )
        if not files:
            self.model_combo.addItem("未找到 .pt 权重", "")
            self.model_info.setText("把权重放到 yolo/weights/weights/ 后重启工具")
            return

        # 默认选部署权重（左右最准的 s@640），选不到就退到第一个 best_
        idx = self.model_combo.findText("best_yolov8s_640.pt")
        if idx < 0:
            for i in range(self.model_combo.count()):
                if self.model_combo.itemText(i).startswith("best_"):
                    idx = i
                    break
        if idx > 0:
            self.model_combo.setCurrentIndex(idx)

    def _refresh_video_info(self) -> None:
        files = list_videos(VIDEO_DIR)
        self.video_combo.clear()
        self.video_combo.addItem("全部视频（按顺序）", "")
        for p in files:
            self.video_combo.addItem(p.name, p.name)
        if files:
            names = "、".join(p.name for p in files[:6])
            more = "" if len(files) <= 6 else f" 等 {len(files)} 个"
            self.video_info.setText(f"video/：{names}{more}")
        else:
            self.video_info.setText(f"video/ 为空，请放入视频：{VIDEO_DIR}")

    def _on_source_changed(self) -> None:
        is_camera = self.source_combo.currentData() == "camera"
        self.camera_spin.setEnabled(is_camera)
        self.video_combo.setEnabled(not is_camera)
        self.video_info.setVisible(not is_camera)

    def _on_conf_changed(self, value: int) -> None:
        conf = value / 100.0
        self.conf_value.setText(f"{conf:.2f}")
        if self.worker is not None:
            self.worker.set_runtime(conf=conf)

    def _on_runtime_changed(self) -> None:
        if self.worker is not None:
            self.worker.set_runtime(imgsz=self.imgsz_combo.currentData())

    def _on_lr_changed(self) -> None:
        mode = self.lr_combo.currentData()
        if self.worker is not None:
            self.worker.set_runtime(lr_mode=mode)
        label = {
            "intent": "我的左右（对调 + 镜像预览）",
            "image": "画面方向（原样）",
        }.get(mode, str(mode))
        self.statusBar().showMessage(f"左右基准：{label}")
        self._save_settings()

    def _on_stab_toggled(self, checked: bool) -> None:
        if self.worker is not None:
            self.worker.set_runtime(stabilize=checked)
        self.statusBar().showMessage(
            "稳定器：开启（滑窗投票去抖）" if checked else "稳定器：关闭（逐帧直出）"
        )
        self._save_settings()

    # ---- 设置持久化：左右基准只跟机器/摄像头有关，存一次省得每次重选 ----
    def _load_settings(self) -> None:
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - 首次运行、文件损坏都按默认值处理
            return
        mode = data.get("lr_mode")
        idx = self.lr_combo.findData(mode)
        if idx >= 0:
            self.lr_combo.blockSignals(True)
            self.lr_combo.setCurrentIndex(idx)
            self.lr_combo.blockSignals(False)
        if isinstance(data.get("stabilize"), bool):
            self.stab_check.blockSignals(True)
            self.stab_check.setChecked(data["stabilize"])
            self.stab_check.blockSignals(False)

    def _save_settings(self) -> None:
        try:
            SETTINGS_PATH.write_text(
                json.dumps(
                    {
                        "lr_mode": self.lr_combo.currentData(),
                        "stabilize": bool(self.stab_check.isChecked()),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001 - 存不下不影响使用
            pass

    # ---- 方向自检：让用户朝自己的左边指 3 秒，看模型判成什么 ----
    def _start_calibration(self) -> None:
        if not self._running or self.worker is None:
            QMessageBox.information(
                self, "先开始识别",
                "方向自检要读实时画面：请先点「开始」，让画面跑起来再点这里。",
            )
            return
        self._calib = {"votes": Counter(), "end": time.monotonic() + 3.0}
        self.calib_btn.setEnabled(False)
        self.statusBar().showMessage("自检中：请朝你自己的左边指，保持 3 秒 …")
        self.worker.log.emit("方向自检开始：请朝你自己的左边指，保持 3 秒")

    def _tick_calibration(self, raw_gesture: str | None) -> None:
        calib = self._calib
        if not calib:
            return
        if raw_gesture in ("Left", "Right"):
            calib["votes"][raw_gesture] += 1
        remain = calib["end"] - time.monotonic()
        if remain > 0:
            self.statusBar().showMessage(
                f"自检中：请朝自己的左边指，保持 … {remain:.1f}s"
            )
            return
        self._finish_calibration()

    def _finish_calibration(self) -> None:
        calib, self._calib = self._calib, None
        self.calib_btn.setEnabled(True)
        votes = calib["votes"] if calib else Counter()
        left, right = votes.get("Left", 0), votes.get("Right", 0)

        if left + right < 3:
            QMessageBox.warning(
                self, "自检没采到数据",
                f"3 秒内只识别到 {left + right} 帧左右手势。\n"
                "请把手抬到画面中间、单独伸出手指再试一次。",
            )
            self.statusBar().showMessage("方向自检失败：样本不足")
            return

        if left >= right:
            mode, verdict = "image", "画面方向（不换算）"
            detail = (
                f"你朝自己的左边指，模型 {left} 帧判成 Left、{right} 帧判成 Right。\n"
                "说明摄像头画面本身就是“像照镜子”的：我指左、画面里也朝左。\n"
                "维持「画面方向」，指令不会反。"
            )
        else:
            mode, verdict = "intent", "我的左右（对调 + 镜像预览）"
            detail = (
                f"你朝自己的左边指，模型 {left} 帧判成 Left、{right} 帧判成 Right。\n"
                "说明摄像头给的是真实方位：我指左、画面里朝右，直接输出会反。\n"
                "已切到「我的左右」，把 Left/Right 对调并把预览镜像，视角更顺手。"
            )

        idx = self.lr_combo.findData(mode)
        if idx >= 0:
            self.lr_combo.setCurrentIndex(idx)
            self._on_lr_changed()   # 索引没变时 currentIndexChanged 不触发，这里补一次确保生效
        QMessageBox.information(self, "方向自检结果", f"{detail}\n\n当前基准：{verdict}（已保存）")
        self.statusBar().showMessage(f"方向自检完成：{verdict}")

    def _start(self) -> None:
        if self._running:
            return
        model_path = self.model_combo.currentData()
        if not model_path:
            QMessageBox.warning(self, "缺少模型", "没有找到可用的 .pt 权重。")
            return
        if self.source_combo.currentData() == "folder" and not list_videos(VIDEO_DIR):
            QMessageBox.warning(
                self, "缺少视频", f"请先把视频放进：\n{VIDEO_DIR}"
            )
            return

        cfg = RunConfig(
            model_path=model_path,
            source_type=self.source_combo.currentData(),
            video_dir=str(VIDEO_DIR),
            video_name=self.video_combo.currentData() or "",
            camera_index=self.camera_spin.value(),
            imgsz=int(self.imgsz_combo.currentData()),
            device=self.device_combo.currentData(),
            conf=self.conf_slider.value() / 100.0,
            iou=0.45,
            loop=self.loop_check.isChecked(),
            realtime=self.realtime_check.isChecked(),
            record_csv=self.record_check.isChecked(),
            logs_dir=str(APP_DIR / "logs"),
            lr_mode=self.lr_combo.currentData(),
            stabilize=self.stab_check.isChecked(),
        )

        self.worker = InferenceWorker(cfg)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.model_ready.connect(self._on_model_ready)
        self.worker.log.connect(self._log)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.finished.connect(self.worker.deleteLater)

        self._running = True
        self._paused = False
        self._set_controls_enabled(False)
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.start_btn.setEnabled(False)
        self.command_label.setText("加载中")
        self.statusBar().showMessage("正在启动 ...")
        self.worker.start()

    def _toggle_pause(self) -> None:
        if self.worker is None:
            return
        self._paused = not self._paused
        self.worker.set_paused(self._paused)
        self.pause_btn.setText("继续" if self._paused else "暂停")
        self.statusBar().showMessage("已暂停" if self._paused else "运行中")

    def _stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.statusBar().showMessage("正在停止 ...")
            self.stop_btn.setEnabled(False)
        if self._calib:                      # 自检中途停止：丢弃采集，恢复按钮
            self._calib = None
            self.calib_btn.setEnabled(True)

    def _on_model_ready(self, info: dict) -> None:
        classes = info.get("classes") or []
        if info.get("valid"):
            self.model_info.setText(
                f"通过校验：{len(classes)} 类\n" + " / ".join(classes)
            )
            self.model_info.setStyleSheet("color:#0F6E56;")
        else:
            self.model_info.setText(f"拒绝启用：{info.get('message', '')}")
            self.model_info.setStyleSheet("color:#A32D2D;")

    def _on_frame(self, data: dict) -> None:
        self._pending = data
        if self._calib:
            self._tick_calibration(data.get("raw_gesture"))

    def _apply_pending(self) -> None:
        data = self._pending
        if data is None:
            return
        self._pending = None
        self.video_view.set_image(data.get("image"))

        cmd = data.get("command", "idle")
        self.command_label.setText(cmd.upper())
        self.command_label.setStyleSheet(
            f"font-size:30px; font-weight:500; color:{CMD_STYLE.get(cmd, '#5F5E5A')};"
        )

        gesture = data.get("gesture")
        self.gesture_label.setText(f"手势 {gesture}" if gesture else "手势 —")
        conf = float(data.get("confidence") or 0.0)
        self.conf_bar.setValue(int(round(conf * 100)))
        self.stable_label.setText(f"稳定 {data.get('stable_ms', 0) / 1000.0:.1f} s")

        candidate = data.get("candidate")
        if candidate:
            self.vote_label.setText(f"候选 {candidate} · {data.get('votes', 0)}/5")
        else:
            self.vote_label.setText("投票 —")

        history = data.get("history") or []
        self.history_label.setText(
            "最近 " + " ".join(g if g else "·" for g in history)
        )

        self.perf_label.setText(
            f"FPS {data.get('fps', 0):.1f}\n"
            f"延迟 {data.get('latency', 0):.1f} ms\n"
            f"帧 {data.get('frame_idx', 0)} · {data.get('source', '')}"
        )

    def _on_failed(self, message: str) -> None:
        self._log(f"错误：{message}")
        self.statusBar().showMessage("运行失败")
        QMessageBox.critical(self, "运行失败", message)

    def _on_finished(self) -> None:
        self._running = False
        self._paused = False
        self.worker = None
        self._set_controls_enabled(True)
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText("暂停")
        self.stop_btn.setEnabled(False)
        self.command_label.setText("IDLE")
        self.command_label.setStyleSheet(
            "font-size:30px; font-weight:500; color:#5F5E5A;"
        )
        self.statusBar().showMessage("已停止")

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.model_combo,
            self.source_combo,
            self.video_combo,
            self.camera_spin,
            self.imgsz_combo,
            self.device_combo,
            self.realtime_check,
            self.loop_check,
            self.record_check,
        ):
            w.setEnabled(enabled)
        if enabled:
            is_camera = self.source_combo.currentData() == "camera"
            self.camera_spin.setEnabled(is_camera)
            self.video_combo.setEnabled(not is_camera)

    def _log(self, message: str) -> None:
        self.log_view.appendPlainText(f"[{datetime.now():%H:%M:%S}] {message}")

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
        event.accept()
