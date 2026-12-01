# -*- coding: utf-8 -*-
"""摄像头现场诊断：分清"看不见手 / 左右反了 / 帧率不够"到底是哪一种。

做三件事：
1. 逐帧跑模型，打印 Top-1、置信度与第二候选，看得出模型是"判成别的类"还是"什么都没检出"；
2. 统计整段的类别分布与等效帧率；低于约 7 fps 时 300ms 窗口凑不满 3 票，指令根本出不来；
3. 存几张带框样张，事后能看清手在画面里的位置与大小（是不是贴边/出画）。

用法：
    python tools/diag_camera.py                            # 默认摄像头 0，跑 8 秒
    python tools/diag_camera.py --camera 1 --flip          # 试镜像之后的判定
    python tools/diag_camera.py --video ../video/test.mp4  # 用已录视频做对照
    python tools/diag_camera.py --model best_yolov8n_640.pt --imgsz 416 --device cpu

对着镜头做同三个动作各 2~3 秒：朝自己左边指、朝自己右边指、竖拇指。
跑完看最后的"结论"段，它会直接给判定和下一步建议。
"""
from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "app"))

from detector import GESTURE_COMMAND, GestureDetector  # noqa: E402
from gesture import GestureStabilizer  # noqa: E402

WEIGHTS_DIR = ROOT / "yolo" / "weights" / "weights"
OUT_DIR = HERE / "diag_out"


def imwrite_cn(path: Path, img: np.ndarray) -> bool:
    """cv2.imwrite 在中文路径下会返回 False，改用 imencode。"""
    ok, buf = cv2.imencode(path.suffix or ".jpg", img)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return True


def open_source(args):
    if args.video:
        p = Path(args.video)
        if not p.is_absolute():
            for base in (Path.cwd(), ROOT, ROOT.parent):
                if (base / p).is_file():
                    p = (base / p).resolve()
                    break
        if not p.is_file():
            raise SystemExit(f"打不开视频：{args.video}（相对路径按当前目录/仓库根依次找过）")
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise SystemExit(f"打不开视频：{p}")
        return cap, f"视频 {p.name}"

    index = args.camera
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(
            f"打不开摄像头 {index}。\n"
            "· 先关掉微信/QQ/腾讯会议/浏览器里占用摄像头的页面；\n"
            "· Windows 设置 → 隐私 → 相机，确认“允许桌面应用访问相机”已开；\n"
            "· 换一个编号试试：--camera 1"
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap, f"摄像头 {index}"


def resolve_model(name: str) -> Path:
    p = Path(name)
    if p.is_file():
        return p
    cand = WEIGHTS_DIR / name
    if cand.is_file():
        return cand
    raise SystemExit(f"找不到权重：{name}（在 {WEIGHTS_DIR} 下也没有）")


def annotate(frame: np.ndarray, dets, top, flip: bool) -> np.ndarray:
    out = frame
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d.xyxy]
        is_top = top is not None and d is top
        color = (60, 200, 60) if is_top else (140, 140, 140)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2 if is_top else 1)
        label = f"{d.raw_name} {d.confidence:.2f}"
        cv2.putText(out, label, (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    tag = "FLIPPED" if flip else "RAW"
    cv2.putText(out, tag, (10, out.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="摄像头/视频识别诊断")
    ap.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    ap.add_argument("--video", default="", help="改成读视频文件，便于对照")
    ap.add_argument("--model", default="best_yolov8s_640.pt", help="权重文件名或路径")
    ap.add_argument("--imgsz", type=int, default=416, choices=[320, 416, 640], help="推理尺寸")
    ap.add_argument("--conf", type=float, default=0.5, help="置信度阈值")
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda:0")
    ap.add_argument("--seconds", type=float, default=8.0, help="采集时长（秒）")
    ap.add_argument("--flip", action="store_true", help="先把画面水平翻转再推理（测镜像）")
    ap.add_argument("--width", type=int, default=1280, help="请求的摄像头宽度")
    ap.add_argument("--height", type=int, default=720, help="请求的摄像头高度")
    ap.add_argument("--no-save", action="store_true", help="不存样张")
    args = ap.parse_args()

    weights = resolve_model(args.model)
    print(f"权重   {weights.name}")
    print(f"推理   imgsz={args.imgsz}  conf={args.conf}  device={args.device}")
    det = GestureDetector(weights, device=args.device)
    cap, desc = open_source(args)
    print(f"输入   {desc}（预告 {args.width}x{args.height}，实到 "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}）")
    print("动作   朝自己左边指 / 朝自己右边指 / 竖拇指，各保持 2~3 秒\n")

    stab = GestureStabilizer()
    records: list[tuple[int, str | None, float]] = []
    cmd_counter: collections.Counter[str] = collections.Counter()
    raw_counter: collections.Counter[str] = collections.Counter()
    second_counter: collections.Counter[str] = collections.Counter()
    latencies: list[float] = []
    samples: list[np.ndarray] = []

    t_start = time.time()
    t_first = None
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("！读帧失败，可能是摄像头被抢占或视频结束")
            break

        now = time.time()
        if t_first is None:
            t_first = now

        if args.flip:
            frame = cv2.flip(frame, 1)

        dets, latency = det.infer(frame, imgsz=args.imgsz, conf=args.conf, iou=0.45)
        top = det.pick_top(dets)
        latencies.append(latency)

        raw_name = top.raw_name if top else None
        conf = top.confidence if top else 0.0
        # 第二候选只看同一只手上被 veto 掉的另一类，用于判断"左右五五开"
        second = ""
        if len(dets) >= 2:
            s = max((d for d in dets if d is not top), key=lambda d: d.confidence, default=None)
            if s is not None:
                second = f"{s.raw_name} {s.confidence:.2f}"
                second_counter[s.raw_name] += 1

        raw_counter[raw_name or "-"] += 1
        now_ms = int((now - t_first) * 1000)
        st = stab.update(raw_name, conf, now_ms)
        cmd_counter[st.command] += 1
        records.append((now_ms, raw_name, conf))

        if frame_idx % 5 == 0:
            extra = f"  2nd {second}" if second else ""
            shown = raw_name or "-"
            print(f"  #{frame_idx:<4} {shown:<11}{conf:4.2f}{extra:<18}{latency:5.1f}ms")

        if not args.no_save and len(samples) < 6 and frame_idx % 15 == 0:
            samples.append(annotate(frame.copy(), dets, top, args.flip))

        frame_idx += 1
        elapsed = now - t_start
        if args.seconds > 0 and elapsed >= args.seconds:
            break

    cap.release()

    if frame_idx == 0:
        print("没读到任何帧")
        return 1

    span = max(0.001, (records[-1][0] - records[0][0]) / 1000.0)
    fps = (len(records) - 1) / span if len(records) > 1 else 0.0
    med_lat = float(np.median(latencies))
    valid = sum(v for k, v in raw_counter.items() if k != "-")

    print("\n" + "=" * 62)
    print(f"帧数 {len(records)}   等效 {fps:.1f} fps   单帧推理中位数 {med_lat:.0f} ms")
    ti = stab.tune_info()
    print(f"稳定器   窗口 {ti['window_ms']}ms   票数 {ti['agree']}/{ti['capacity']}"
          + (f"   实测帧间隔 {1000.0 / ti['fps']:.0f}ms" if ti["fps"] else ""))
    print("模型 Top-1 分布：" + "  ".join(
        f"{k}={v}" for k, v in raw_counter.most_common()))
    print("稳定器输出分布：" + "  ".join(
        f"{k}={v}" for k, v in cmd_counter.most_common()))
    if second_counter:
        print("同手第二候选：" + "  ".join(
            f"{k}={v}" for k, v in second_counter.most_common()))

    # ---------- 结论 ----------
    print("\n【结论】")
    left = raw_counter.get("Left", 0)
    right = raw_counter.get("Right", 0)
    cmds = cmd_counter
    lines: list[str] = []

    if fps < 7.0:
        lines.append(
            f"· 帧率只有 {fps:.1f} fps。稳定器已按实测帧间隔把窗口放大到 "
            f"{ti['window_ms']}ms（票数 {ti['agree']}/{ti['capacity']}），"
            "所以不是“凑不齐票”导致的。\n"
            "  这个速度仍然偏慢：手一动就容易漏帧。想更跟手就换 best_yolov8n_640.pt、"
            "保持 --imgsz 416，或关掉别的占 CPU 的程序。")

    if valid == 0:
        lines.append(
            "· 一帧都没检出有效手势。先看样张里手在画面中的大小和位置：\n"
            "  手要占画面高度的 1/4 以上、完整入框、别贴边；光线别背光。")
    elif left == 0 and right >= 5:
        lines.append(
            f"· 你要的 Left 一次都没出现，而 Right 出现 {right} 次 —— "
            "典型的“画面方向与你的左右相反”。\n"
            f"  用 --flip 再跑一遍：若此时 Left 出现、Right 消失，就是镜像源，"
            "去界面点「方向自检」或把左右基准切成「我的左右」。")
    elif left == 0 and valid >= 5:
        top_other = ", ".join(f"{k}({v})" for k, v in raw_counter.most_common(3) if k != "-")
        lines.append(
            f"· Left 一次都没出现，但别的类有检出（{top_other}）。\n"
            "  说明模型把“朝左指”判成了别的类，多半是手型/角度与训练集差太多，"
            "或手离镜头太近、指尖出画。")

    if left >= 3 and cmds.get("left", 0) == 0:
        lines.append(
            f"· 模型判出 Left {left} 次，但指令层一次 left 都没输出 —— 被稳定器拦住了：\n"
            f"  左右互切保护要求“窗口内 {ti['need_flip']}/{ti['capacity']} 票 + 持续 600ms”，"
            "若镜头下左右来回跳就会一直被拦。\n"
            "  看上面的“同手第二候选”：如果 Right 几乎每帧都在，就是左右证据五五开，"
            "先确认左右基准（--flip 对比）再说。")

    if left >= 3 and cmds.get("left", 0) > 0:
        lines.append(f"· Left 判定 {left} 次、输出 left 指令 {cmds['left']} 次，"
                     "说明左右链路是通的；若实际仍觉得不灵，问题在响应速度（帧率/稳定时长）。")

    if not lines:
        lines.append("· 三个动作都正常识别，没发现明显问题。")
    print("\n".join(lines))

    if not args.no_save and samples:
        stamp = time.strftime("%H%M%S")
        saved = []
        for i, img in enumerate(samples):
            p = OUT_DIR / f"diag_{stamp}_{i}.jpg"
            if imwrite_cn(p, img):
                saved.append(p.name)
        if saved:
            print(f"\n样张已存到 {OUT_DIR}：" + ", ".join(saved))
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
