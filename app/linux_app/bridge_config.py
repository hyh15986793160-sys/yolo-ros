"""linux_app 的配置：UDP 目标、心跳频率。

不改上游 app 的任何文件，所以这些值不放进 worker.RunConfig，
而是走环境变量，run.sh 里 export 就行。

环境变量：
  GESTURE_UDP_HOST    桥所在机器 IP（同机用 127.0.0.1）
  GESTURE_UDP_PORT    UDP 端口，需与 gesture_bridge 一致
  GESTURE_UDP_ENABLE  1/0，关掉就退化成纯界面调试台
  GESTURE_UDP_HZ      心跳频率，INTERFACE 要求 15
"""
import os


def _flag(name, default=True):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ('0', 'false', 'no', 'off', '')


HOST = os.environ.get('GESTURE_UDP_HOST', '127.0.0.1').strip()
PORT = int(os.environ.get('GESTURE_UDP_PORT', '52001'))
ENABLED = _flag('GESTURE_UDP_ENABLE', True)
HZ = float(os.environ.get('GESTURE_UDP_HZ', '15'))

# 超过这个时间没新帧，就当识别已停止，改发 idle。
# 理由：暂停、视频播完、进程卡住时不能继续用最后一条指令当心跳，
# 否则车会一直往前跑。与 INTERFACE 的 500 ms idle 超时一致。
STALE_SEC = 0.5
