# 对齐 yolo-ros/ros/INTERFACE.md
std_msgs/Header header   # header.stamp 承载 INTERFACE 的 stamp（sec/nanosec 换算毫秒）
uint8 schema_version     # 格式版本，当前 1；接收端不一致时告警
uint32 seq               # 单调递增，从 0 开始；对端重启后可重新计数
string gesture           # Thumbs-Up / Thumbs-Down / Left / Right / Stop / Up / Down
string command           # up | down | left | right | stop | idle
float32 confidence       # 0.0 ~ 1.0；idle 时为 0
int32 stable_ms          # 当前指令已保持的毫秒数
string model_id          # 权重文件名，仅排查用
float32 latency_ms       # 本帧推理耗时 ms
