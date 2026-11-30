# 手势识别可视化中转（YOLO 识别端调试台）

识别端的本地可视化工具：选模型、选视频源、实时看检测框和稳定后的指令，并把逐帧结果记成 CSV，用于评估识别稳定性。

本工具**不含发布端**，只输出指令供本地观察。识别端与发布端之间的接口见 [`../ros/INTERFACE.md`](../ros/INTERFACE.md)。

## 运行

```bat
:: 方式一：双击
app\run.bat

:: 方式二：命令行
E:\miniconda\envs\yolo_env\python.exe app\main.py
```

`run.bat` 里写死了本机 conda 环境路径，换机器需要改这一行。依赖见 `requirements.txt`，GPU 推理需装对应 CUDA 版本的 torch。

## 视频源

优先级从高到低：

1. **单个视频**：`video/` 下按文件名列出，选一个循环或播一遍。
2. **全部视频**：`video/` 里所有视频按文件名顺序连播。
3. **摄像头**：可选序号 0–9。

把待测视频放进 `yolo/video/` 即可被自动扫描到。视频源为空时点「开始」会弹提示。

## 界面

| 区域 | 内容 |
|---|---|
| 模型 | 扫描 `yolo/weights/weights/` 与 `../weights/` 下的 `.pt`。启动时只读元数据，选中后才加载；类别不是 7 类手势的权重（如 COCO 的 `yolov8n.pt`）会被拒绝，避免误用 |
| 视频源 | 上述三种来源 + 摄像头序号 |
| 参数 | 置信度阈值、`imgsz`（320/416/640）、设备（CUDA/CPU）、按视频帧率播放、循环、记录 CSV |
| 画面 | 检测框 + 类别 + 置信度，右下角 FPS / 推理延迟 |
| 识别结果 | 当前手势、稳定指令、置信度、稳定时长、候选票数、最近帧手势序列 |
| 事件日志 | 启动、模型切换、错误、CSV 落盘路径 |

## 手势 → 指令

| 手势 | 指令 | 语义 |
|---|---|---|
| Thumbs-Up | `up` | 前进 |
| Thumbs-Down | `down` | 后退 |
| Left | `left` | 左转 |
| Right | `right` | 右转 |
| Stop | `stop` | 停止（优先级最高） |
| Up / Down | 不产生指令 | 类别保留 |

**类别一律按规范化名称匹配（小写、去空格/连字符/下划线），禁止按 class id 跨模型映射。** 实测 `best.pt` 里 `1=Right, 2=Left`，`best_42.pt` 里 `1=Left, 2=Right`，按 id 映射会把左右直接打反。

## 稳定规则（默认值）

- 置信度阈值 0.5
- 300 ms 滑窗内多数投票
- 连续 3 帧一致才切换指令
- 切换冷却 300 ms
- 无有效手势超过 500 ms 回 `idle`
- `stop` 最少保持 300 ms，不被其他指令覆盖

## CSV 输出

每帧一行，写到 `app/logs/session_YYYYmmdd_HHMMSS.csv`（该目录不入库）：

```
stamp_ms, frame, source, raw_gesture, gesture, command, confidence, stable_ms, votes, latency_ms
```

`raw_gesture` 是模型原始类别，`gesture` 是规范化后的类别，`command` 是稳定器输出的指令。可以用这张表统计指令分布、切换次数和抖动。

## 已知限制

- 没有发布端，指令只显示和落盘。
- 投票窗口、冷却、`idle` 超时按约定写死，界面上未暴露；需要现场调参时再加高级面板。
- 摄像头通路代码已实现，但未在实机上验证。
