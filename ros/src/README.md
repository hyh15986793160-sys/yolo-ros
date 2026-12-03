# limo_gesture — 手势指令驱动 LIMO 小车

把识别端输出的离散手势指令，转换成速度指令驱动小车。**本目录是课设项目「小车侧」的全部实现**：接口定义、指令节点、仿真模型、启动文件、调试工具。

## 一、一条指令的完整路径

```
识别端 app/（Windows，PyQt + YOLO）
      │
      │  UDP JSON 15 Hz        ← 跨机器，识别端不需要装 rclpy
      ▼
gesture_bridge（本包）            ← 收包转话题
      │
      │  /gesture 15 Hz
      ▼
gesture_commander（本包）         ← 看门狗 · 线性减速 · stop 保持
      │
      │  /cmd_vel 20 Hz
      ▼
Gazebo 差速插件 / limo_base
```

识别端负责「看到什么手势、判定是否稳定」，本包负责「收到指令后怎么让车动」，两边通过 `/gesture` 解耦。

> **当前状态**：识别端（`app/`）本身没有 rclpy，指令通过 UDP 发出；本包的 `gesture_bridge` 负责转成 ROS 话题。跨机启动步骤见 [`../docs/启动流程.md`](../docs/启动流程.md)。

## 二、包与节点

| 包 | 作用 |
| --- | --- |
| `limo_gesture_interfaces` | `Gesture.msg` 与 `SetMode.srv` |
| `limo_gesture_car` | 五个节点 + 仿真模型 + launch + 参数 |

| 可执行文件 | 职责 | 什么时候用 |
| --- | --- | --- |
| `gesture_commander` | **核心**。订阅 `/gesture`，看门狗、线性减速、stop 保持，发布 `/cmd_vel` | 始终运行 |
| `gesture_bridge` | UDP JSON → `/gesture`，跨机对接识别端 | 接 Windows 识别端时 |
| `csv_replay` | 回放识别端录制的 `session_*.csv`，按原时序重发 | 离线验证真实识别数据 |
| `fake_gesture_publisher` | 按预设序列发指令 | 无人值守演示、冒烟测试 |
| `gesture_keyboard` | 手打 `up/down/left/right/stop` | 手动调试 |

## 三、自建的仿真模型

官方 `limo_car` 自带的 `ackermann_gazebo.launch.py` **不可用**：它加载的 `ackermann_with_sensor.xacro` 只定义传感器 link，没有 include 底盘 URDF，`robot_state_publisher` 会因 `base_link` 不存在而崩溃；其阿克曼插件是力控 + PID 结构，增益默认全 0 且不报错，车轮零力矩。

因此本包自建了：

| 文件 | 说明 |
| --- | --- |
| `urdf/limo_sim.urdf.xacro` | include 官方底盘 URDF + 自写差速插件 + 关节状态发布插件 |
| `launch/gesture_car_sim.launch.py` | RSP + Gazebo + spawn + 指令节点 + 可选假数据源 / RViz |
| `launch/gesture_car_real.launch.py` | 只起指令节点，底盘由 `limo_base` 单独起 |

## 四、快速开始

### 4.1 拿到代码

```bash
git clone https://github.com/hyh15986793160-sys/yolo-ros.git
cd yolo-ros/ros/src
```

### 4.2 装系统依赖（第三方，一次性）

```bash
sudo apt install -y ros-humble-desktop-full ros-humble-gazebo-ros-pkgs \
                    ros-humble-joint-state-publisher-gui \
                    ros-humble-teleop-twist-keyboard
```

### 4.3 拉底盘模型包（第三方，必须放进 src/）

```bash
# 当前目录应为 yolo-ros/ros/src
git clone -b humble https://github.com/agilexrobotics/limo_ros2.git
```

`limo_ros2` 不入库（约 30 MB，第三方），但**必须拉进 `ros/src/`**：
`limo_gesture_car/urdf/limo_sim.urdf.xacro` 里 include 了
`$(find limo_car)/urdf/limo_ackerman_base.xacro`。缺它时 `colcon build` 能过，
`ros2 launch` 会直接报找不到 `limo_car`。

拉完 `ros/src/` 应该是：

```
ros/src/
├── limo_ros2/                  ← 第三方底盘模型
├── limo_gesture_interfaces/    ← 我们的接口包
└── limo_gesture_car/           ← 我们的逻辑包
```

### 4.4 编译

```bash
cd ~/yolo-ros/ros
colcon build --symlink-install
source install/setup.bash
```

### 4.5 运行

完整的三端启动（仿真 + 桥 + Windows 识别端）见 [`../docs/启动流程.md`](../docs/启动流程.md)。

只测小车侧：

```bash
ros2 launch limo_gesture_car gesture_car_sim.launch.py use_fake:=true rviz:=true
```

```bash
ros2 run limo_gesture_car gesture_keyboard
```

键盘：`f`=up、`b`=down、`l`=left、`r`=right、`s`=stop、`o`=停止发送、`q`=退出，`f 3` 表示 3 秒。

## 五、接口

| 话题 | 类型 | 方向 | 频率 |
| --- | --- | --- | --- |
| `/gesture` | `limo_gesture_interfaces/msg/Gesture` | 桥 / 调试源 → `gesture_commander` | 15 Hz 心跳 |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | `gesture_commander` → 底盘 | 20 Hz 持续 |

语义与判定规则以 [`../INTERFACE.md`](../INTERFACE.md) 为准；字段映射、时序、参数与排查见 [`../docs/小车系统说明.md`](../docs/小车系统说明.md)。

## 六、已知约束

1. **跨机必须走 UDP**。识别端跑在 Windows 的 conda 环境里（CUDA + 摄像头），ROS 在虚拟机，两边 Python 版本和 DDS 都不一致，所以在 conda 里 `import rclpy` 不现实。UDP 只传 JSON，识别端零依赖。
2. **`limo_ros2` 是外部依赖**，不入库，需按 4.3 单独拉取。
3. **仿真用差速底盘**，与实车阿克曼的运动学不完全一致；因此转向统一设计为弧线，避免依赖原地旋转。

## 七、关键设计（为什么这样做）

1. **看门狗 + 线性减速**：0.5 s 收不到消息进入减速段，0.4 s 内线性降到零。硬切只留给 `/scan` 的 `ESTOP`。
2. **stop 保持 0.3 s**：对应识别端「stop 最少保持 300 ms」，防止手势闪烁造成"停了又走"。
3. **重复指令不叠加**：速度是设定值，每帧重算，连发 100 次 `up` 与发 1 次结果相同。
4. **消抖只在识别端**：识别端已做 3 帧一致 + 300 ms 冷却，本节点 `debounce_frames=1`，避免双重消抖把响应拖慢。
5. **不做左右二次对调**：识别端 `lr_mode` 已在内部换算，`command` 到达时就是最终语义。收到 `left` 即左转，任何情况下不再对调。
6. **桥不判断业务**：`gesture_bridge` 只做格式转换，坏包计数发到 `/bridge_bad`，所有语义校验仍在 `gesture_commander` 里，保证换数据源不改变行为。
