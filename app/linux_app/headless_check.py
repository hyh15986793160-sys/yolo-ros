"""不启动界面，直接跑「读源 + 推理」，用来把崩溃定位到模型栈还是 Qt。

为什么要这个：界面里点「开始」后崩溃，可能出在两处——
  1. 模型栈（cv2 / numpy / torch 版本不匹配）；这是原生的段错误，Python 抓不到；
  2. Qt 与 cv2 抢同一份 Qt 库。
两者现象一样（进程没了），处理方式完全不同。这个脚本没有 Qt，
跑通说明模型栈是好的，问题在界面；跑崩就说明是依赖装坏了。

用法：
    cd ~/yolo-ros/app/linux_app
    python3 -X faulthandler headless_check.py                 # 用摄像头
    python3 -X faulthandler headless_check.py --source video  # 用 video/ 里的第一个视频
    python3 -X faulthandler headless_check.py --frames 20

`-X faulthandler` 很关键：段错误发生时它会打印 C 层调用栈，
能直接看出是 cv2、numpy 还是 torch 崩的。
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
REPO = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detector import GestureDetector  # noqa: E402
from camera_source import RobustCameraSource  # noqa: E402
from sources import VideoFolderSource  # noqa: E402

DEFAULT_MODEL = REPO / 'yolo' / 'weights' / 'weights' / 'best.pt'


def print_env():
    print('--- 环境 ---')
    print('python    %s' % sys.version.split()[0])
    print('cv2       %s (%s)' % (cv2.__version__, cv2.__file__))
    print('numpy     %s (%s)' % (np.__version__, np.__file__))
    try:
        import torch
        print('torch     %s (%s)' % (torch.__version__, torch.__file__))
        print('cuda 可用 %s' % torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        print('torch     导入失败：%s' % exc)


def main() -> int:
    ap = argparse.ArgumentParser(description='无界面推理自检')
    ap.add_argument('--source', choices=['camera', 'video'], default='camera')
    ap.add_argument('--model', default=str(DEFAULT_MODEL))
    ap.add_argument('--frames', type=int, default=15)
    ap.add_argument('--imgsz', type=int, default=416)
    ap.add_argument('--conf', type=float, default=0.5)
    args = ap.parse_args()

    print_env()

    model = Path(args.model)
    if not model.is_file():
        print('[失败] 找不到权重：%s' % model)
        return 1

    print('\n--- 加载模型 ---')
    det = GestureDetector(model, device='cpu')
    print('权重     %s' % model.name)
    print('类别     %s' % det.names)
    print('七类校验 %s' % det.info.valid)
    det.warmup(imgsz=args.imgsz, rounds=2)
    print('预热完成')

    print('\n--- 打开输入 ---')
    if args.source == 'camera':
        src = RobustCameraSource(0)
    else:
        src = VideoFolderSource(REPO / 'video', loop=False)
    print('输入     %s' % src.describe())

    print('\n--- 推理 %d 帧 ---' % args.frames)
    n = 0
    t0 = time.perf_counter()
    while n < args.frames:
        frame = src.read()
        if frame is None:
            print('读帧结束（共 %d 帧）' % n)
            break
        dets, latency = det.infer(frame, imgsz=args.imgsz, conf=args.conf)
        top = det.pick_top(dets)
        print('  #%-3d %-12s %.2f  %5.1f ms  框数 %d'
              % (n, (top.raw_name if top else '-'),
                 (top.confidence if top else 0.0), latency, len(dets)))
        n += 1

    span = max(1e-6, time.perf_counter() - t0)
    src.close()
    print('\n完成 %d 帧，平均 %.1f fps' % (n, n / span))
    if n == 0:
        print('[失败] 一帧都没读到')
        return 1
    print('[通过] 模型栈正常，崩溃问题在 Qt 侧')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
