# -*- coding: utf-8 -*-
"""模型扫描与 YOLO 推理封装。

约定：类别一律按“规范化名称”匹配，禁止用 class id 跨模型映射。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

CANONICAL = ["Down", "Left", "Right", "Stop", "Thumbs-Down", "Thumbs-Up", "Up"]

# 实际参与控制的映射；Up / Down 保留类别但不产生指令
GESTURE_COMMAND = {
    "Thumbs-Up": "up",
    "Thumbs-Down": "down",
    "Left": "left",
    "Right": "right",
    "Stop": "stop",
}


def norm_name(name: str) -> str:
    """小写并去掉空格、连字符、下划线，用于跨模型比较类别名。"""
    return re.sub(r"[\s_\-]+", "", str(name)).lower()


CANON_BY_NORM = {norm_name(n): n for n in CANONICAL}

# 互斥的两个方向：同一帧里同时出现且置信度接近，说明模型分不清，不应给指令
OPPOSITE_GESTURE = {"Left": "Right", "Right": "Left"}


def _iou(a: tuple, b: tuple) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def directional_conflict(
    dets: list["Detection"],
    iou_thr: float = 0.4,
    conf_ratio: float = 1.3,
) -> bool:
    """左右两类落在同一只手上且置信度接近时判为歧义。

    模型在 fliplr 增强下训练时，Left / Right 的边界本身就是模糊的，
    逐帧会出现两个框互相顶替。此时宁可不给指令，也不要在左右之间跳。
    """
    lefts = [d for d in dets if d.gesture == "Left"]
    rights = [d for d in dets if d.gesture == "Right"]
    for l in lefts:
        for r in rights:
            if _iou(l.xyxy, r.xyxy) < iou_thr:
                continue
            lo, hi = sorted((l.confidence, r.confidence))
            if hi < conf_ratio * max(lo, 1e-6):
                return True
    return False


def scan_model_files(*dirs: Path) -> list[Path]:
    """扫描给定目录下的 .pt 权重，去重后按文件名排序。"""
    seen: dict[str, Path] = {}
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.pt")):
            key = p.name.lower()
            if key not in seen:
                seen[key] = p
    return [seen[k] for k in sorted(seen)]


@dataclass
class Detection:
    cls_id: int
    raw_name: str
    gesture: Optional[str]
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass
class ModelInfo:
    path: Path
    classes: list[str] = field(default_factory=list)
    valid: bool = False
    message: str = ""

    @property
    def name(self) -> str:
        return self.path.name


class GestureDetector:
    """一次性加载一个权重，提供逐帧推理。"""

    def __init__(self, weights: str | Path, device: str = "cuda:0"):
        from ultralytics import YOLO

        self.path = Path(weights)
        self.device = 0 if str(device).lower().startswith("cuda") else "cpu"
        self.model = YOLO(str(self.path))
        self.names: dict[int, str] = dict(self.model.names)
        self.classes = [self.names[i] for i in sorted(self.names)]

        self.id_to_canon: dict[int, Optional[str]] = {}
        for i, raw in self.names.items():
            self.id_to_canon[i] = CANON_BY_NORM.get(norm_name(raw))

        normed = {norm_name(n) for n in self.classes}
        self.valid = (
            len(self.classes) == len(CANONICAL)
            and normed == set(CANON_BY_NORM)
            and all(v is not None for v in self.id_to_canon.values())
        )

        if not self.valid:
            self.info = ModelInfo(
                path=self.path,
                classes=self.classes,
                valid=False,
                message=(
                    f"该权重有 {len(self.classes)} 个类别，不是约定的 7 类手势模型，"
                    "已拒绝启用。"
                ),
            )
        else:
            self.info = ModelInfo(
                path=self.path,
                classes=self.classes,
                valid=True,
                message="7 类手势模型，类别校验通过",
            )

    def warmup(self, imgsz: int = 416, rounds: int = 3) -> None:
        if not self.valid:
            return
        blank = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        for _ in range(rounds):
            self.model.predict(
                blank, imgsz=imgsz, device=self.device, verbose=False
            )

    def infer(
        self,
        frame: np.ndarray,
        imgsz: int = 416,
        conf: float = 0.5,
        iou: float = 0.45,
    ) -> tuple[list[Detection], float]:
        t0 = time.perf_counter()
        result = self.model.predict(
            frame,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
        )[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        dets: list[Detection] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                raw = self.names.get(int(k), str(k))
                dets.append(
                    Detection(
                        cls_id=int(k),
                        raw_name=raw,
                        gesture=self.id_to_canon.get(int(k)),
                        confidence=float(c),
                        xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    )
                )
        return dets, latency_ms

    @staticmethod
    def pick_top(
        dets: list[Detection], veto_ambiguous: bool = True
    ) -> Optional[Detection]:
        """只取置信度最高的有效手势；Up/Down 与未知类别不参与判定。

        veto_ambiguous=True 时，左右两类在同一只手上"五五开"则返回 None，
        让稳定器按"无有效手势"处理，避免指令在 left / right 之间抖动。
        """
        valid = [d for d in dets if d.gesture in GESTURE_COMMAND]
        if not valid:
            return None
        if veto_ambiguous and directional_conflict(valid):
            return None
        valid.sort(
            key=lambda d: (
                d.confidence,
                (d.xyxy[2] - d.xyxy[0]) * (d.xyxy[3] - d.xyxy[1]),
            ),
            reverse=True,
        )
        return valid[0]
