# 对齐 yolo-ros/ros/INTERFACE.md v1.1
std_msgs/Header header   # header.stamp 承担 INTERFACE 里的 stamp
uint32 seq               # 单调递增，从 0 开始
string gesture           # Thumbs-Up / Thumbs-Down / Left / Right / Stop / Up / Down
string command           # up | down | left | right | stop | idle
float32 confidence       # 0.0 ~ 1.0；idle 时为 0
int32 stable_ms          # 当前指令已保持的毫秒数
string model_id          # 权重文件名，仅排查用
float32 latency_ms       # 本帧推理耗时 ms
