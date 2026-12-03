# linux_app — 识别端的 Linux 入口 + UDP 发布

上游 `app/` 是 Windows 调试台（`run.bat` + `E:\miniconda`），并且**没有发布端**：结果只上界面、只写 CSV。本目录不修改上游任何文件，只为它补两样东西：

1. 一个 Linux 能直接跑的启动入口（`run.sh`，字体、路径都已适配）；
2. 一个 15 Hz 的 UDP 发布线程，把 `command` 送出去给 ROS 侧的 `gesture_bridge`。

## 一、复用什么、新增什么

| 文件 | 来源 | 说明 |
| --- | --- | --- |
| `detector.py` | **复用** | 上游原文件，直接 import |
| `gesture.py` | **复用** | 稳定器 |
| `sources.py` | **复用** | 摄像头 / 视频源 |
| `worker.py` | **复用** | 推理主循环、CSV 落盘，一行不改 |
| `ui_main.py` | **复用** | 界面，一行不改 |
| `main.py` | 新增 | 入口；注入 worker 子类与摄像头降级、挑中文字体 |
| `publisher_worker.py` | 新增 | 给 `InferenceWorker` 挂 UDP 心跳 |
| `camera_source.py` | 新增 | 摄像头分辨率降级（上游硬请求 1280x720） |
| `udp_sender.py` | 新增 | JSON over UDP，字段按 INTERFACE 4.1 |
| `bridge_config.py` | 新增 | 目标地址 / 端口 / 频率，走环境变量 |
| `run.sh` | 新增 | 等价于 `run.bat` 的 Linux 版 |

### 为什么可以完全不改上游

`ui_main.py` 顶部是 `from worker import InferenceWorker`，绑的是模块级名字。所以入口里写一行

```python
ui_main.InferenceWorker = PublishingWorker
```

`_start()` 里构造出来的就是子类，界面代码、`RunConfig`、信号连接全部原样生效。

`PublishingWorker` 也没有重写 `run()`——它只是多接了两个**上游已经在发**的信号：

- `frame_ready(dict)`：逐帧结果（`command` / `gesture` / `confidence` / `stable_ms` / `latency`）
- `model_ready(dict)`：权重名，用来填 `model_id`

## 二、跑起来

```bash
# 放进仓库后
cd app/linux_app
chmod +x run.sh
./run.sh --check          # 只查解释器和依赖
./run.sh                  # 启动
```

`run.sh` 会自动带上 `GESTURE_UDP_*` 环境变量。默认发到 `127.0.0.1:52001`。

**跨机器时改目标地址**（app 在宿主机、ROS 在虚拟机）：

```bash
GESTURE_UDP_HOST=192.168.137.128 ./run.sh
```

虚拟机 IP 用 `ip a | grep "inet "` 查。端口要和 `gesture_bridge` 一致。

关掉发布、只当本地调试台：

```bash
GESTURE_UDP_ENABLE=0 ./run.sh
```

## 三、ROS 侧对接

```bash
ros2 run limo_gesture_car gesture_bridge
```

链路：

```
linux_app（推理 + 稳定器）
   │  UDP JSON 15 Hz          ← GESTURE_UDP_HOST
   ▼
gesture_bridge（虚拟机）
   │  /gesture
   ▼
gesture_commander → /cmd_vel → Gazebo / limo_base
```

验证顺序：

```bash
ros2 topic hz /gesture        # 应该稳定在 15 左右
ros2 topic echo /gesture      # command 随手势变化
```

## 四、两个设计取舍

**心跳用独立定时器，不用帧回调。** INTERFACE 第 7 节要求「指令不变时也按 15 Hz 持续发布」，而推理帧率可能是 6 fps（CPU）也可能是 30 fps。拿帧率当心跳，低帧率下就不达标；独立定时器与帧率解耦。

**超过 0.5 s 没新帧就改发 `idle`。** 暂停、视频播完、进程卡住时，如果继续拿最后一条指令当心跳，车会一直往前跑。这里和对端 `watchdog_timeout: 0.5` 对齐。

## 五、在虚拟机里跑（摄像头 + 依赖）

`app` 跑在虚拟机里时，UDP 目标保持默认 `127.0.0.1` 就行，不用填 IP。

### 5.1 先确认摄像头真的进来了

VMware 需要做 USB 直通（虚拟机菜单 → 可移动设备 → 连接摄像头），不是自动共享。连上后：

```bash
ls -l /dev/video*
sudo apt install -y v4l-utils
v4l2-ctl --list-devices
```

看不到 `/dev/video0` 时按顺序查：宿主机有程序占用摄像头（微信/相机/浏览器）→ 先关掉；虚拟机没连设备 → 菜单里手动连接；连了但读帧失败 → 拔插一次。

### 5.2 720p 只有 MJPG，OpenCV 默认走 YUYV

`v4l2-ctl --list-formats-ext` 里 1280x720 只出现在 `[0]: MJPG` 那一组。这很关键：

| 格式 | 1280x720@30 需要的带宽 | 结果 |
| --- | --- | --- |
| YUYV（未压缩，OpenCV 默认） | 约 442 Mbps | 超过 USB 2.0 实际带宽 → `select() timeout` |
| MJPG（压缩） | 约 40 Mbps | 正常出帧 |

所以症状是 `cap.set()` 返回成功、`cap.read()` 一直拿不到帧，界面黑屏且不报错。

`camera_source.py` 的做法：**先设 `FOURCC=MJPG`，再设分辨率**，并且每次都要真读到一帧才算成功；MJPG 不行才退回默认格式，分辨率再逐级降。

```
[camera] 0 1280x720 MJPG 出帧，实到 1280x720
```

先单独验证（不经过 Python），这条能出帧就说明硬件没问题：

```bash
v4l2-ctl -d /dev/video0 --set-fmt-video=width=1280,height=720,pixelformat=MJPG \
         --stream-mmap --stream-count=10 --stream-to=/dev/null
```

看到一串 `<<<<<<` 就是通了。**注意这里必须带 `pixelformat=MJPG`**——不加的话 v4l2-ctl 也走 YUYV，同样会卡，容易误判成"摄像头不支持 720p"。

### 5.3 用 venv 装依赖，不要 `--user`

```bash
sudo apt install -y python3-venv libgl1 libxcb-xinerama0 libxkbcommon-x11-0 fonts-noto-cjk
python3 -m venv ~/venv_gesture
~/venv_gesture/bin/pip install -U pip
~/venv_gesture/bin/pip install -r ../requirements.txt
~/venv_gesture/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**不要 `pip install --user`**：`--user` 装进系统 Python 的 site-packages，`ultralytics` 会带进 numpy 2.x，而 ROS 2 Humble 的 `cv_bridge` / `rclpy` 依赖 numpy 1.x，装完可能出现「ROS 节点起来了但 import numpy 报错」。venv 把两边彻底隔开。

指定解释器启动：

```bash
PYTHON=~/venv_gesture/bin/python ./run.sh
```

### 5.4 先跑诊断脚本，再开界面

`tools/diag_camera.py` 会直接给结论，比盲开 GUI 有用：

```bash
cd ~/yolo-ros/tools
~/venv_gesture/bin/python diag_camera.py --camera 0 --imgsz 416 --device cpu --seconds 8 \
    --width 640 --height 480
```

**必须带 `--width 640 --height 480`**：`diag_camera.py` 是上游文件，不设 FOURCC，默认走 YUYV，请求 720p 会超带宽而 timeout。它的 `--width/--height` 默认就是 1280x720，不改就会卡住。

看三段输出：实际分辨率、等效帧率、模型 Top-1 分布。结尾的【结论】会直接告诉你左右是否反了、手是不是太小、帧率够不够。

## 六、已知限制

- 虚拟机里没有 CUDA，CPU 跑 `v8s@640` 大约 6 fps，稳定器会自动放宽投票窗口；这不影响指令正确性，只影响切换速度。
- 摄像头需要 USB 直通到虚拟机才拿得到 `/dev/video0`。
- UDP 不保证送达，丢一帧不影响（下一帧 66 ms 后就来）；持续丢包会由对端看门狗兜底。
- `settings.json` 仍写在上游 `app/` 目录下，那是它原本的行为，没有改动。
