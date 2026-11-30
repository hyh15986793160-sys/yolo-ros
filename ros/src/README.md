# limo_gesture — 手势指令驱动 LIMO 小车

把识别端发出的离散手势指令，转换为速度指令驱动小车运动。**本目录是课设项目「小车侧」的全部实现**：接口定义、指令节点、仿真模型、启动文件、调试工具。

## 一、一条指令的完整路径

```
识别端（YOLO）        本目录的节点              底盘
     │                     │                     │
     │  /gesture 15Hz      │   /cmd_vel 20Hz     │
     └──── 手势指令 ───────►│──── 速度指令 ──────►│  Gazebo 插件 / 实车 limo_base
                           │
                    看门狗 · 线性减速 · stop 保持
```

识别端只负责「看到什么手势」，本目录只负责「听到指令后怎么让车动」，两边通过 `/gesture` 一个话题解耦。

## 二、我们实现的内容

### 2.1 两个包

| 包 | 作用 |
| --- | --- |
| `limo_gesture_interfaces` | 定义 `Gesture.msg`（8 字段）与 `SetMode.srv` |
| `limo_gesture_car` | 三个节点 + 仿真模型 + launch + 参数 |

### 2.2 三个节点

| 可执行文件 | 职责 | 什么时候用 |
| --- | --- | --- |
| `gesture_commander` | **核心**。订阅 `/gesture`，做看门狗、减速、stop 保持，发布 `/cmd_vel` | 始终运行 |
| `fake_gesture_publisher` | 按预设序列发指令，识别端未就绪时顶替 | 无人值守演示 |
| `gesture_keyboard` | 手打 `up/down/left/right/stop`，按 15 Hz 发出 | 手动调试 |

### 2.3 自建的仿真模型

官方 `limo_car` 自带的 `ackermann_gazebo.launch.py` **不可用**：它加载的 `ackermann_with_sensor.xacro` 只定义了传感器 link，没有 include 底盘 URDF，`robot_state_publisher` 会因 `base_link` 不存在而崩溃；其阿克曼插件是力控 + PID 结构，增益默认全 0 且不报错，车轮零力矩。

因此本包自建了：

| 文件 | 说明 |
| --- | --- |
| `urdf/limo_sim.urdf.xacro` | include 官方底盘 URDF + 自写差速驱动插件 + 关节状态发布插件 |
| `launch/gesture_car_sim.launch.py` | RSP + Gazebo + spawn + 指令节点 + 可选假数据源 / RViz |
| `launch/gesture_car_real.launch.py` | 只起指令节点，底盘由 `limo_base` 单独起 |

## 三、关键设计

1. **看门狗 + 线性减速**：0.5 s 收不到消息进入减速段，0.4 s 内线性降到零，不做硬切。硬切留给 `/scan` 的 `ESTOP`（急刹语义）。
2. **stop 保持**：收到 `stop` 后 0.3 s 内忽略运动指令，防止手势闪烁导致「停了又走」。
3. **重复指令不叠加**：速度是设定值，每帧重算。发 1 次 `up` 和发 100 次 `up`，输出都是 `0.15 m/s`。
4. **职责划分**：三帧消抖与 300 ms 冷却由识别端负责（其 INTERFACE.md 第 6 节），本节点 `debounce_frames=1`，避免双重消抖把响应拖到 0.5 s。
5. **转向走弧线**：不依赖原地旋转，兼容实车阿克曼模式。仿真用差速底盘，两者指令语义一致。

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

拉完 `ros/src/` 应该是这样：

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

键盘键位：`f`=up、`b`=down、`l`=left、`r`=right、`s`=stop、`o`=停止发送、`q`=退出，`f 3` 表示前进 3 秒。

### 4.6 接真实识别端

```bash
# 关掉键盘工具，直接起识别端节点，指令节点不用重启
ros2 run <识别端包> <节点>
```

## 五、接口

| 话题 | 类型 | 方向 | 频率 |
| --- | --- | --- | --- |
| `/gesture` | `limo_gesture_interfaces/msg/Gesture` | 识别端 → 本包 | 15 Hz 心跳 |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | 本包 → 底盘 | 20 Hz 持续 |

指令语义、判定规则以 [`../INTERFACE.md`](../INTERFACE.md)（v1.1）为准；ROS 落地细节（字段映射、`idle` 处理、`seq` 校验）见 `docs/小车系统说明.md`。

## 六、文档

| 文档 | 内容 |
| --- | --- |
| `../INTERFACE.md` | 契约（识别端制定）：类别、映射、稳定规则、验收用例 |
| `docs/小车系统说明.md` | 时序、参数表、消息字段、排查表、启动流程 |
