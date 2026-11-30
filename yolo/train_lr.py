# -*- coding: utf-8 -*-
"""重训左右两类：关闭水平翻转，从 COCO 预训练的 yolov8n 起训。

为什么必须 fliplr=0.0
---------------------
Left / Right 是唯一一对"镜像后语义互换"的类别。水平翻转增强会让一半的
"向左指"样本被镜像成向右的姿态却仍然带着 Left 标签，监督信号自相矛盾，
模型只能学到一条模糊边界。实测现有三个权重（都是 fliplr=0.5）在验证集
左右两类上的正确率分别只有 3/22、11/20、14/20，且强烈偏向一侧；
其余类别（Stop、Thumbs-Up、Up）都在 80% 以上。

用法
----
    python yolo/train_lr.py                     # yolov8n, 40 epoch, imgsz 416
    python yolo/train_lr.py --epochs 60 --model yolov8s.pt
    python yolo/train_lr.py --device cpu --batch 8   # 无显卡时保守一点

输出
----
    yolo/runs/lr_fix/weights/best.pt

训练完成后脚本会打印 best.pt 的类别名，请确认是
    ['Down', 'Left', 'Right', 'Stop', 'Thumbs-Down', 'Thumbs-Up', 'Up']
顺序错了说明 data_relative.yaml 又被改回去了，界面里左右会整体反过来。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset_clean"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt", help="起点权重，默认 COCO 预训练 yolov8n")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto", help="auto / cpu / 0")
    ap.add_argument("--name", default="lr_fix")
    args = ap.parse_args()

    if not (DATA_DIR / "data_relative.yaml").is_file():
        raise SystemExit(f"找不到数据集配置：{DATA_DIR / 'data_relative.yaml'}")

    # data_relative.yaml 里写的是 path: . ，必须在数据集目录下启动
    os.chdir(DATA_DIR)

    if args.device == "auto":
        import torch

        device = 0 if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data="data_relative.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        fliplr=0.0,      # 关键：左/右语义会被镜像反转，必须关闭
        flipud=0.0,
        degrees=0.0,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    if best.is_file():
        names = dict(YOLO(str(best)).names)
        print("\n训练完成：", best)
        print("类别表：", names)
        expect = ["Down", "Left", "Right", "Stop", "Thumbs-Down", "Thumbs-Up", "Up"]
        got = [names[i].replace(" ", "-") for i in sorted(names)]
        print("顺序校验：", "通过" if got == expect else f"不匹配！实际 {got}")


if __name__ == "__main__":
    main()
