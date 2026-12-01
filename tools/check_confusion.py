# -*- coding: utf-8 -*-
"""在验证集上统计每个权重的 7x7 混淆矩阵，检查名字表与标注 id 是否一致。

用法：
    python tools/check_confusion.py yolo/weights/weights/best_yolov8s_640.pt
    python tools/check_confusion.py --imgsz 640 yolo/weights/weights/best_yolov8n_640.pt
"""
import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]          # 仓库根（yolo/）
DS = ROOT / "yolo" / "dataset_clean"                # 仓库内自带一层 yolo/ 目录
IMGS = sorted((DS / "images" / "val").glob("*.jpg"))
LBL = DS / "labels" / "val"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(p: Path, w: int, h: int):
    out = []
    f = LBL / (p.stem + ".txt")
    if not f.is_file():
        return out
    for line in f.read_text().strip().splitlines():
        c = line.split()
        if len(c) < 5:
            continue
        cid, cx, cy, bw, bh = int(float(c[0])), *map(float, c[1:5])
        out.append((cid, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def main(models, imgsz=416, device=0, quiet=False):
    rows_out = []
    for wp in models:
        m = YOLO(str(wp))
        names = m.names
        conf = [[0] * 7 for _ in range(7)]   # [gt][pred]
        missed = 0
        for img in IMGS:
            frame = cv2.imread(str(img))
            h, w = frame.shape[:2]
            gts = load_gt(img, w, h)
            if not gts:
                continue
            res = m.predict(frame, imgsz=imgsz, conf=0.25, verbose=False, device=device)[0]
            preds = [(int(b.cls), b.xyxy[0].tolist(), float(b.conf)) for b in res.boxes]
            for gid, gbox in gts:
                best, bi = 0.0, -1
                for i, (pid, pbox, pc) in enumerate(preds):
                    v = iou(gbox, pbox)
                    if v > best:
                        best, bi = v, i
                if bi >= 0 and best >= 0.5:
                    conf[gid][preds[bi][0]] += 1
                else:
                    missed += 1
        if not quiet:
            print("=" * 66)
            print(f"{wp.name}  imgsz={imgsz}  names={[names[i] for i in range(len(names))]}")
            print("GT↓ / 预测→   " + "".join(f"{names[i][:6]:>8s}" for i in range(7)))
            for i in range(7):
                row = conf[i]
                if sum(row) == 0:
                    continue
                print(f"{names[i][:12]:<14s}" + "".join(f"{v:8d}" for v in row))
            tot = sum(map(sum, conf))
            acc = sum(conf[i][i] for i in range(7))
            print(f"框总数 {tot}  命中 {acc}  准确率 {acc / max(tot,1):.1%}  未检出 {missed}")
            lr = conf[1][1] + conf[1][2] + conf[2][1] + conf[2][2]
            if lr:
                print(f"左右两类：GT=Left→pred[Left={conf[1][1]}, Right={conf[1][2]}]  "
                      f"GT=Right→pred[Left={conf[2][1]}, Right={conf[2][2]}]")
            sys.stdout.flush()
        rows_out.append({"name": wp.name, "imgsz": imgsz, "conf": conf,
                         "names": [names[i] for i in range(len(names))],
                         "missed": missed})
    return rows_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--device", default="0")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    main([Path(p) for p in a.weights], imgsz=a.imgsz,
         device=0 if a.device.isdigit() else a.device, quiet=a.quiet)
