# limo_gesture — 手势指令驱动 LIMO 小车

把识别端输出的离散手势指令，转换为速度指令驱动小车。**本目录是课设项目「小车侧」的全部实现**：接口定义、指令节点、仿真模型、启动文件、调试工具。

## 一、一条指令的完整路径

```
识别端 app/（PyQt 调试台）      本目录节点              底盘
        │                          │                     │
        │    /gesture 15 Hz        │   /cmd_vel 20 Hz    │
        └────── command ──────────►│──── 速度指令 ──────►│  Gazebo 插件 / limo_base
                                   │
                            看门狗 · 线性减速 · stop 保持
```

识别端负责「看到什么手势、判定是否稳定」，本目录负责「收到指令后怎么让车动」，两边只通过 `/gesture` 一个话题解耦。

> **当前状态**：识别端（`app/`）是 PyQt 桌面调试台，**只显示指令和写 CSV，没有 ROS 发布能力**。因此现阶段用 `fake_gesture_publisher` 或 `gesture_keyboard` 顶替数据源；真实联调需要识别端补一个发布模块（见第六节）。

## 二、包与节点

| 包 | 作用 |
| --- | --- |
| `limo_gesture_interfaces` | `Gesture.msg` 与 `SetMode.srv` |
| `limo_gesture_car` | 三个节点 + 仿真模型 + launch + 参数 |

| 可执行文件 | 职责 | 什么时候用 |
| --- | --- | --- |
| `gesture_commander` | **核心**。订阅 `/gesture`，看门狗、线性减速、stop 保持，发布 `/cmd_vel` | 始终运行 |
| `fake_gesture_publisher` | 按预设序列发指令 | 识别端未就绪、无人值守演示 |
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

```bash
# 仿真：自动跑预设序列 + 开 RViz
ros2 launch limo_gesture_car gesture_car_sim.launch.py use_fake:=true rviz:=true
```

```bash
# 手动控制：先起仿真 use_fake:=false，再开键盘
ros2 run limo_gesture_car gesture_keyboard
```

键盘：`f`=up、`b`=down、`l`=left、`r`=right、`s`=stop、`o`=停止发送、`q`=退出，`f 3` 表示 3 秒。

## 五、接口

- `/gesture`：识别端 → 本包，15 Hz 心跳
- `/cmd_vel`：本包 → 底盘，20 Hz 持续

语义与判定规则以 [`../INTERFACE.md`](../INTERFACE.md) 为准；字段映射、时序、参数与排查见 [`../docs/小车系统说明.md`](../docs/小车系统说明.md)。

## 六、已知缺口

1. **识别端没有 ROS 发布能力**。`app/` 是 PyQt 程序，`grep rclpy` 为空，`/gesture` 目前没有真实发布者。要让链路真跑起来，需在 `app/` 里加发布线程（15 Hz 读稳定器输出 → 组 `Gesture` → publish），或单独写 bridge 节点。**这是联调前必须补的一环**，不影响本包自测。
2. **`limo_ros2` 是外部依赖**，不入库，需按 4.3 单独拉取。
3. **仿真用差速底盘**，与实车阿克曼的运动学不完全一致；因此转向统一设计为弧线，避免依赖原地旋转。

## 七、关键设计（为什么这样做）

1. **看门狗 + 线性减速**：0.5 s 收不到消息进入减速段，0.4 s 内线性降到零。硬切只留给 `/scan` 的 `ESTOP`。
2. **stop 保持 0.3 s**：对应识别端「stop 最少保持 300 ms」，防止手势闪烁造成"停了又走"。
3. **重复指令不叠加**：速度是设定值，每帧重算，连发 100 次 `up` 与发 1 次结果相同。
4. **消抖只在识别端**：本节点 `debounce_frames=1`，避免双重消抖把响应拖到 0.5 s。
5. **不做左右二次对调**：识别端 `lr_mode` 已在内部换算，`command` 到达时就是最终语义。收到 `left` 即左转，任何情况下不再对调。
