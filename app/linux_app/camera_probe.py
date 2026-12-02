"""摄像头连通性自检：不依赖 Qt，只用 OpenCV。

为什么要单独写：上游 `tools/diag_camera.py` 不设 FOURCC，在只吃 MJPG 的摄像头上
必然 `select() timeout`。这个探针复用 `camera_source.RobustCameraSource`，
先设 MJPG 再设分辨率，逐档试到真出帧为止。

为什么要预热：UVC 摄像头打开后的头几百毫秒自动曝光还没收敛，前几帧是纯黑的。
如果读完立刻存图，会得到一张全黑 jpg，误以为摄像头坏了。所以先丢弃若干帧，
再从稳定后的画面里取帧，并且打印亮度做客观判断。

为什么要查截断：MJPEG 在 USB 上丢包时不会报错，而是解出"顶部有内容、下部纯黑"
的半张图。这种帧喂给 YOLO 等于黑图，必须和"曝光未就绪"区分开。

用法：
    cd ~/yolo-ros/app/linux_app
    ~/venv_gesture/bin/python camera_probe.py
    ~/venv_gesture/bin/python camera_probe.py --width 640 --height 480
    ~/venv_gesture/bin/python camera_probe.py --camera 1 --warmup 1.2
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import cv2  # noqa: E402

from camera_source import RobustCameraSource  # noqa: E402

DARK_MEAN = 8.0      # 整帧均值低于这个数基本就是黑的（0~255）
EDGE_BAND = 0.10     # 取上下各 10% 的高度比较


def split_means(frame):
    """返回 (顶部条带均值, 底部条带均值)。"""
    h = frame.shape[0]
    band = max(1, int(h * EDGE_BAND))
    return float(frame[:band].mean()), float(frame[-band:].mean())


def looks_truncated(top, bottom):
    """顶部有内容、底部整片黑 —— MJPEG 丢包或解码中断的典型样子。"""
    return bottom < 3.0 and top > 15.0


def sample(src, seconds, max_frames=120):
    """在给定时间内取帧，返回统计字典。"""
    deadline = time.perf_counter() + seconds
    n = 0
    first = None
    means = []
    truncated = 0
    while n < max_frames and time.perf_counter() < deadline:
        frame = src.read()
        if frame is None:
            time.sleep(0.02)
            continue
        n += 1
        if first is None:
            first = frame
        means.append(float(frame.mean()))
        if looks_truncated(*split_means(frame)):
            truncated += 1
    return {
        'n': n,
        'first': first,
        'means': means,
        'truncated': truncated,
        'last_truncated': bool(means) and looks_truncated(*split_means(first)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description='摄像头连通性自检')
    ap.add_argument('--camera', type=int, default=0, help='摄像头序号，默认 0')
    ap.add_argument('--width', type=int, default=1280, help='请求宽度，默认 1280')
    ap.add_argument('--height', type=int, default=720, help='请求高度，默认 720')
    ap.add_argument('--warmup', type=float, default=0.8,
                    help='预热秒数，丢弃这期间的帧（默认 0.8）')
    ap.add_argument('--seconds', type=float, default=1.5,
                    help='采样秒数，默认 1.5')
    ap.add_argument('--out', default='camera_probe.jpg', help='稳定帧保存路径')
    args = ap.parse_args()

    try:
        src = RobustCameraSource(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print('[失败] %s' % exc)
        print('       设备在不在：ls -l /dev/video*')
        print('       支持什么格式：v4l2-ctl -d /dev/video%d --list-formats-ext'
              % args.camera)
        return 1

    print('输入：%s' % src.describe())

    warm = sample(src, args.warmup)
    if warm['means']:
        print('预热 %.1fs，丢弃 %d 帧（亮度 %.1f ~ %.1f，截断 %d 帧）'
              % (args.warmup, warm['n'], min(warm['means']),
                 max(warm['means']), warm['truncated']))

    res = sample(src, args.seconds)
    if res['n'] == 0:
        print('[失败] 预热后仍读不到帧，摄像头被别的进程占用或链路断了')
        src.close()
        return 1

    avg = sum(res['means']) / len(res['means'])
    print('采样 %d 帧 / %.1fs，约 %.1f fps'
          % (res['n'], args.seconds, res['n'] / args.seconds))
    print('画面亮度 %.1f（0 全黑，255 全白），截断帧 %d/%d'
          % (avg, res['truncated'], res['n']))

    ok = cv2.imwrite(args.out, res['first'])
    print('样本已存：%s（%dx%d）%s'
          % (args.out, res['first'].shape[1], res['first'].shape[0],
             '' if ok else '——写入失败'))

    src.close()

    if res['truncated'] > res['n'] * 0.3:
        print('[失败] 大量帧被截断（顶部有内容、下部全黑）。'
              'MJPEG 码流在 USB 上丢包，降一档分辨率再试：')
        print('       python camera_probe.py --width 640 --height 480')
        return 3
    if avg < DARK_MEAN:
        print('[注意] 画面几乎全黑：镜头隐私开关、被别的程序占用或环境光太暗。'
              '能出帧说明通路是通的。')
        return 2

    print('[通过] 摄像头可用，可以启动 ./run.sh')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
