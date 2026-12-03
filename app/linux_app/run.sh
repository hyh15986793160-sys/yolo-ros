#!/usr/bin/env bash
# linux_app 启动脚本，对应上游 app/run.bat 在 Linux 上的角色。
# 用法：
#   ./run.sh            正常启动
#   ./run.sh --check    只检查环境和依赖，不启动
set -euo pipefail
cd "$(dirname "$0")"

APP_DIR="$(cd .. && pwd)"
MODE="${1:-}"

# ============ UDP 目标 ============
# app 跑在宿主机、ROS 在虚拟机：填虚拟机的 IP（虚拟机里执行 ip a | grep "inet "）
# 两者在同一台机器：保持 127.0.0.1
export GESTURE_UDP_HOST="${GESTURE_UDP_HOST:-127.0.0.1}"
export GESTURE_UDP_PORT="${GESTURE_UDP_PORT:-52001}"
export GESTURE_UDP_ENABLE="${GESTURE_UDP_ENABLE:-1}"
export GESTURE_UDP_HZ="${GESTURE_UDP_HZ:-15}"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

PY="${PYTHON:-python3}"

echo "=============================================="
echo "手势识别 · linux_app"
echo "=============================================="

if ! command -v "$PY" >/dev/null 2>&1; then
    echo "[错误] 找不到解释器：$PY"
    echo "       装 Python 3.9+ 或指定：PYTHON=/path/to/python ./run.sh"
    exit 1
fi
echo "[1/3] 解释器：$(command -v "$PY")"
"$PY" - <<'PY'
import sys
print("      版本：%d.%d.%d" % sys.version_info[:3])
if sys.version_info < (3, 9):
    print("      版本过低，需要 3.9+")
    raise SystemExit(1)
PY

echo "[2/3] 检查依赖 ultralytics / opencv / numpy / torch / PyQt5 ..."
if ! "$PY" - <<'PY'
import importlib.util as u
import sys
mods = [('ultralytics', 'ultralytics'), ('cv2', 'opencv-python'), ('numpy', 'numpy'),
        ('torch', 'torch'), ('PyQt5', 'PyQt5')]
miss = [pkg for mod, pkg in mods if u.find_spec(mod) is None]
if miss:
    print('      缺少：' + ', '.join(miss))
    sys.exit(1)
print('      依赖齐全')
PY
then
    echo
    echo "依赖缺失。安装前先看清两件事："
    echo
    echo "  1) 直接 ${PY} -m pip install 会装进 ~/.local，污染系统 Python；"
    echo "     ultralytics 会带进 numpy 2.x，可能和 ROS 2 Humble 的 numpy 1.x 打架。"
    echo "  2) requirements.txt 里没有 pin torch，pip 会从 PyPI 拉 torch，"
    echo "     而 Linux 上 PyPI 的 torch 默认是 CUDA 版，多占 2~3 GB；"
    echo "     虚拟机没有 GPU，装 CPU 版就够了。"
    echo
    echo "推荐流程（venv 隔离）："
    echo "  python3 -m venv ~/venv_gesture"
    echo "  ~/venv_gesture/bin/pip install -U pip"
    echo "  ~/venv_gesture/bin/pip install ultralytics PyQt5 opencv-python numpy"
    echo "  ~/venv_gesture/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu"
    echo "  PYTHON=~/venv_gesture/bin/python ./run.sh"
    echo
    echo "已经装到 ~/.local 也能跑，那就直接用 ${PY} 启动本脚本，不用再装。"
    exit 1
fi

if [ "$MODE" = "--check" ]; then
    echo "[3/3] --check 仅检查，未启动"
    exit 0
fi

echo "[3/3] UDP 目标：${GESTURE_UDP_HOST}:${GESTURE_UDP_PORT}（${GESTURE_UDP_HZ} Hz，启用=${GESTURE_UDP_ENABLE}）"
echo "      启动 main.py ..."
echo

exec "$PY" main.py
