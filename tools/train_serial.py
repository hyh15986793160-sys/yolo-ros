# -*- coding: utf-8 -*-
"""串行训练 yolov8n / yolov8s / yolov8m，用于修复 Left/Right 语义。

为什么要关掉翻转
----------------
Left / Right 是唯一一对"镜像后语义互换"的类别，Up / Down 同理。水平或垂直
翻转增强会让被翻转的样本仍然带着原来的标签，监督信号自相矛盾。旧权重
（fliplr=0.5）在验证集上左右两类的正确率只有个位数百分比，就是这个问题。
所以这里固定 fliplr=0.0、flipud=0.0、degrees=0.0。

用法
----
    # 三个模型依次训练（默认 100 轮，patience 30，imgsz 640）
    python tools/train_serial.py

    # 只跑 nano，先验证左右修好了没
    python tools/train_serial.py --only n

    # 换分辨率 / 轮数
    python tools/train_serial.py --imgsz 416 --epochs 60

    # 已训完的会自动跳过，加 --force 才重训
    python tools/train_serial.py --force

    # 半夜中断后接着训（从 last.pt 续，不用从头再来）
    python tools/train_serial.py --resume

输出
----
    runs/lr_n_640/weights/best.pt
    runs/lr_s_640/weights/best.pt
    runs/lr_m_640/weights/best.pt
    logs/train_<时间戳>.log          完整控制台日志
    logs/train_summary_<时间戳>.md   三个模型的指标与左右混淆汇总

训练完会打印每个模型的类别表并校验顺序；顺序不匹配说明
data_relative.yaml 被改回去了，那份权重在界面里会导致左右反转。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # 仓库根（yolo/）
DS = ROOT / "yolo" / "dataset_clean"            # 数据集目录
LOG_DIR = ROOT / "tools" / "logs"
TRAIN_LOG = ROOT / "tools" / "train_log"        # runs/ 清空后留档的逐轮指标与参数
DEPLOY_DIR = ROOT / "yolo" / "weights" / "weights"   # 训练产物复制后的部署目录

EXPECT_NAMES = ["Down", "Left", "Right", "Stop", "Thumbs-Down", "Thumbs-Up", "Up"]

# 每个模型的起点权重与 batch。m 在 8GB 显存上 640 只能到 8，大了会 OOM。
JOBS = [
    {"tag": "n", "label": "yolov8n",
     "weights": ["yolo/yolov8n.pt", "yolo/weights/weights/yolov8n.pt"], "batch": 16},
    {"tag": "s", "label": "yolov8s",
     "weights": ["yolo/yolov8s.pt"], "batch": 16},
    {"tag": "m", "label": "yolov8m",
     "weights": ["yolo/dataset_clean/yolov8m.pt"], "batch": 8},
]


class Tee:
    """把 stdout/stderr 同时写到控制台和日志文件。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass
        return len(data)

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"


def find_weights(job: dict) -> Path | None:
    for rel in job["weights"]:
        p = ROOT / rel
        if p.is_file():
            return p
    return None


def run_name(job: dict, imgsz: int) -> str:
    return f"lr_{job['tag']}_{imgsz}"


def read_results(run_dir: Path) -> dict | None:
    """读逐轮指标。

    runs/ 清空后 results.csv 已抽到 tools/train_log/，这里做一次回退，
    否则“已训完就跳过”的判断会失效，一不小心就重训两小时。
    """
    f = run_dir / "results.csv"
    if not f.is_file():
        f = TRAIN_LOG / f"{run_dir.name}_results.csv"
    if not f.is_file():
        return None
    rows = []
    with f.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({k.strip(): v for k, v in r.items()})
    if not rows:
        return None
    key = "metrics/mAP50-95(B)"
    best = max(rows, key=lambda r: float(r.get(key, 0) or 0))
    return {
        "epochs_done": len(rows),
        "best_epoch": int(float(best["epoch"])) + 1,
        "mAP50": float(best.get("metrics/mAP50(B)", 0) or 0),
        "mAP50_95": float(best.get(key, 0) or 0),
        "precision": float(best.get("metrics/precision(B)", 0) or 0),
        "recall": float(best.get("metrics/recall(B)", 0) or 0),
    }


def patch_ckpt_workers(last: Path, workers: int) -> None:
    """resume 会用 checkpoint 里存的参数（含 workers），要改只能改在这里。"""
    import torch

    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    ta = ckpt.get("train_args") or {}
    if ta.get("workers") != workers:
        ta["workers"] = workers
        ckpt["train_args"] = ta
        torch.save(ckpt, last)
        print(f"[续训] 已把 checkpoint 里的 workers 改为 {workers}", flush=True)


def train_one(job: dict, weights: Path, args, name: str, resume: bool = False) -> dict:
    from ultralytics import YOLO

    run_dir = ROOT / "runs" / name
    batch = job["batch"]
    if args.batch:
        batch = args.batch

    if resume:
        last = run_dir / "weights" / "last.pt"
        patch_ckpt_workers(last, args.workers)
        print(f"\n{'#' * 70}\n# {job['label']}  从 {last.name} 续训（{name}，workers={args.workers}）\n{'#' * 70}", flush=True)
        t0 = time.time()
        YOLO(str(last)).train(resume=True)
    else:
        print(f"\n{'#' * 70}\n# {job['label']}  起点 {weights.name}  imgsz={args.imgsz}  "
              f"batch={batch}  epochs={args.epochs}  patience={args.patience}\n{'#' * 70}", flush=True)

        t0 = time.time()
        for attempt in range(3):
            try:
                model = YOLO(str(weights))
                model.train(
                    data="data_relative.yaml",
                    epochs=args.epochs,
                    imgsz=args.imgsz,
                    batch=batch,
                    device=args.device,
                    patience=args.patience,
                    fliplr=0.0,       # Left/Right 语义互反，必须关闭
                    flipud=0.0,       # Up/Down 同理
                    degrees=0.0,      # 大角度旋转会把"指左"转成"指上"
                    cache=args.cache,   # 默认 disk：Windows 上 ram 缓存会被每个 worker 复制一份
                    workers=args.workers,
                    project=str(ROOT / "runs"),
                    name=name,
                    exist_ok=True,
                    plots=True,
                    verbose=True,
                    seed=0,
                )
                break
            except RuntimeError as e:
                msg = str(e).lower()
                if "out of memory" in msg and batch > 2:
                    batch //= 2
                    print(f"\n[!] 显存不足，batch 降到 {batch} 重试（第 {attempt + 2} 次）", flush=True)
                    time.sleep(3)
                    continue
                raise

    dt = time.time() - t0
    best = run_dir / "weights" / "best.pt"
    info = read_results(run_dir) or {}
    info.update({"label": job["label"], "weights": str(weights.relative_to(ROOT)),
                 "batch": batch, "minutes": dt / 60, "best_pt": str(best),
                 "ok": best.is_file()})
    print(f"\n[{job['label']}] 用时 {dt / 60:.0f} 分钟，best.pt {'已生成' if info['ok'] else '缺失'}", flush=True)

    if best.is_file():
        names = dict(YOLO(str(best)).names)
        got = [str(names[i]).replace(" ", "-") for i in sorted(names)]
        info["names"] = got
        info["names_ok"] = got == EXPECT_NAMES
        print(f"[{job['label']}] 类别表：{got}")
        print(f"[{job['label']}] 顺序校验：{'通过' if info['names_ok'] else '不匹配！'}"
              f"{'' if info['names_ok'] else ' 期望 ' + str(EXPECT_NAMES)}", flush=True)
    return info


def write_summary(results: list[dict], conf_rows: dict, args, path: Path) -> None:
    lines = ["# 训练结果汇总", "",
             f"- 时间：{time.strftime('%Y-%m-%d %H:%M')}",
             f"- 配置：imgsz={args.imgsz}，epochs={args.epochs}，patience={args.patience}，"
             f"fliplr/flipud=0，cache={args.cache}，workers={args.workers if args.workers is not None else 4}", "",
             "| 模型 | 起点 | batch | 实际轮数 | best 轮 | mAP50 | mAP50-95 | P | R | 类别顺序 | 用时(分) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if not r.get("ok"):
            lines.append(f"| {r['label']} | {r['weights']} | {r['batch']} | - | - | - | - | - | - | 失败 | - |")
            continue
        lines.append(
            f"| {r['label']} | {r['weights']} | {r['batch']} | {r.get('epochs_done', '-')} | "
            f"{r.get('best_epoch', '-')} | {r.get('mAP50', 0):.4f} | {r.get('mAP50_95', 0):.4f} | "
            f"{r.get('precision', 0):.3f} | {r.get('recall', 0):.3f} | "
            f"{'正常' if r.get('names_ok') else '异常'} | {r.get('minutes', 0):.0f} |")

    for label, rows in conf_rows.items():
        lines += ["", f"## {label} 左右混淆（验证集 183 张，conf=0.25，IoU=0.5）", ""]
        for row in rows:
            conf = row["conf"]
            tot = sum(map(sum, conf))
            hit = sum(conf[i][i] for i in range(7))
            lr_tot = conf[1][1] + conf[1][2] + conf[2][1] + conf[2][2]
            lr_hit = conf[1][1] + conf[2][2]
            lines.append(f"- **imgsz={row['imgsz']}**：7 类命中 {hit}/{tot} = {hit / max(tot, 1):.1%}"
                         f"；左右两类 {lr_hit}/{lr_tot}"
                         f"（GT=Left → {conf[1][1]} 判对 / {conf[1][2]} 判成 Right；"
                         f"GT=Right → {conf[2][1]} 判成 Left / {conf[2][2]} 判对）")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="只跑指定模型，逗号分隔：n / s / m")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=0, help="覆盖各模型默认 batch，0 表示用内置值")
    ap.add_argument("--device", default="0")
    ap.add_argument("--cache", default="disk", choices=["disk", "ram", "none"],
                    help="disk 用内存映射的 npy（默认，多进程不重复占内存）；ram 需 >=16GB 空闲")
    ap.add_argument("--workers", type=int, default=None,
                    help="dataloader 子进程数；默认新训 4、续训 0（Windows 上子进程容易在验证阶段死锁）")
    ap.add_argument("--force", action="store_true", help="已有 best.pt 也重训")
    ap.add_argument("--resume", action="store_true",
                    help="发现未完成的 last.pt 时从断点续训（半夜中断后重跑可加这个）")
    ap.add_argument("--no-eval", action="store_true", help="训练完不做混淆矩阵评估")
    ap.add_argument("--eval-imgsz", default="640,416", help="评估分辨率，逗号分隔")
    ap.add_argument("--suffix", default="", help="训练目录名后缀，用于试跑")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_f = (LOG_DIR / f"train_{stamp}{args.suffix}.log").open("w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_f)
    sys.stderr = Tee(sys.__stderr__, log_f)

    import torch
    print(f"PyTorch {torch.__version__}  CUDA {torch.cuda.is_available()}  "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")
    # cache=ram 在 Windows 上会被每个 dataloader 子进程各复制一份，内存不够时进程会被系统直接杀掉
    if args.cache == "ram":
        import ctypes

        class _Mem(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = _Mem()
        m.dwLength = ctypes.sizeof(_Mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        avail = m.ullAvailPhys / 2 ** 30
        print(f"可用物理内存 {avail:.1f} GB")
        if avail < 12:
            print("[!] 可用内存不足 12GB，cache=ram 会被每个 worker 复制，自动降级为 disk")
            args.cache = "disk"
    if not DS.is_dir():
        raise SystemExit(f"找不到数据集目录：{DS}")
    os.chdir(DS)     # data_relative.yaml 里是 path: . ，必须在数据集目录下启动

    todo = [j for j in JOBS if not args.only or j["tag"] in
            {x.strip() for x in args.only.split(",")}]
    if not todo:
        raise SystemExit(f"--only {args.only} 没有匹配到模型，可选 n / s / m")

    results: list[dict] = []
    for job in todo:
        w = find_weights(job)
        if w is None:
            print(f"\n[跳过] {job['label']} 找不到起点权重：{job['weights']}")
            results.append({"label": job["label"], "weights": job["weights"][0],
                            "batch": job["batch"], "ok": False})
            continue
        name = run_name(job, args.imgsz) + args.suffix
        run_dir = ROOT / "runs" / name
        best = run_dir / "weights" / "best.pt"
        last = run_dir / "weights" / "last.pt"
        # runs/ 只留骨架后，用部署目录里的同名副本判断“已训完”，避免误重训；
        # 续训仍只认 runs/ 自己的 last.pt（连着优化器状态，复制出来的那份不能用）
        if not best.is_file():
            alt = DEPLOY_DIR / f"best_yolov8{job['tag']}_{args.imgsz}.pt"
            if alt.is_file():
                best = alt
        info0 = read_results(run_dir) or {}
        done = int(info0.get("epochs_done", 0) or 0)
        complete = done >= args.epochs      # 按实际跑完的轮数判断，best.pt 存在不代表训完

        resume = bool(args.resume and last.is_file() and not complete)
        if args.workers is None:            # 新训默认 4 个子进程；续训默认 0，避开 Windows 死锁
            args.workers = 0 if resume else 4

        if resume:
            print(f"\n[续训] {name} 只跑了 {done}/{args.epochs} 轮，从 last.pt 接着训")
        elif best.is_file() and not args.force:
            why = "已训完" if complete else f"只跑了 {done}/{args.epochs} 轮（可能早停或中断）"
            print(f"\n[跳过] {name} {why}；加 --resume 续训，加 --force 重训")
            info = dict(info0)
            info.update({"label": job["label"], "weights": str(w.relative_to(ROOT)),
                         "batch": job["batch"], "minutes": 0, "best_pt": str(best), "ok": True})
            results.append(info)
            continue
        try:
            results.append(train_one(job, w, args, name, resume=resume))
        except Exception:
            print(f"\n[失败] {job['label']}\n{traceback.format_exc()}")
            results.append({"label": job["label"], "weights": str(w.relative_to(ROOT)),
                            "batch": job["batch"], "ok": False})

    # 混淆矩阵：对每个训好的模型，在评估分辨率上各跑一次
    conf_rows: dict[str, list] = {}
    if not args.no_eval:
        sys.path.insert(0, str(Path(__file__).parent))
        import check_confusion as cc
        eval_sizes = [int(x) for x in str(args.eval_imgsz).split(",") if x.strip()]
        for r in results:
            if not r.get("ok"):
                continue
            rows = []
            for sz in eval_sizes:
                rows += cc.main([Path(r["best_pt"])], imgsz=sz, device=args.device, quiet=False)
            conf_rows[r["label"]] = rows

    summary = LOG_DIR / f"train_summary_{stamp}{args.suffix}.md"
    write_summary([r for r in results], conf_rows, args, summary)
    print(f"\n汇总已写入 {summary}")
    print(f"完整日志 {log_f.name}")

    # 末尾把左右结论再单独喊一遍，避免淹没在长日志里
    print("\n" + "=" * 70)
    for label, rows in conf_rows.items():
        for row in rows:
            c = row["conf"]
            lr = c[1][1] + c[1][2] + c[2][1] + c[2][2]
            hit = c[1][1] + c[2][2]
            print(f"{label} @imgsz={row['imgsz']}: 左右 {hit}/{lr} = {hit / max(lr, 1):.1%}")
    print("=" * 70)
    log_f.flush()


if __name__ == "__main__":
    main()
