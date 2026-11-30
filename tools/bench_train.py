# -*- coding: utf-8 -*-
"""单轮计时：估算 100 epoch 的实际耗时（不改动仓库里的正式训练配置）。

用法：
    python tools/bench_train.py            # 默认测 n@416、n@640、m@640
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]          # 仓库根
DS = ROOT / "yolo" / "dataset_clean"
BASE = ROOT / "yolo"                      # 基座权重（不随部署权重清理）

JOBS = [
    ("yolov8n", BASE / "yolov8n.pt", 416, 16),
    ("yolov8n", BASE / "yolov8n.pt", 640, 16),
    ("yolov8m", DS / "yolov8m.pt", 640, 8),
]


def main() -> None:
    os.chdir(DS)                      # data_relative.yaml 里是 path: .
    print(f"设备: {torch.cuda.get_device_name(0)}  "
          f"显存 {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB", flush=True)
    for tag, wp, imgsz, batch in JOBS:
        if not Path(wp).is_file():
            print(f"跳过 {wp}（文件不存在）", flush=True)
            continue
        t0 = time.perf_counter()
        YOLO(str(wp)).train(
            data="data_relative.yaml", epochs=1, imgsz=imgsz, batch=batch,
            # cache 用 disk：ram 模式下每个 dataloader 子进程各复制一份，会打爆内存
            device=0, fliplr=0.0, flipud=0.0, degrees=0.0, cache="disk",
            project=str(ROOT / "yolo" / "runs"), name=f"bench_{tag}_{imgsz}",
            exist_ok=True, plots=False, verbose=False, workers=4,
        )
        dt = time.perf_counter() - t0
        print(f"BENCH {tag} imgsz={imgsz} batch={batch}: 单轮 {dt:.1f}s "
              f"-> 100 轮约 {dt * 100 / 60:.0f} 分钟", flush=True)


if __name__ == "__main__":
    sys.exit(main())
