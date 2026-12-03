"""linux_app 启动入口：复用上游 app/ 的全部模块，只把 worker 类换掉。

不改 app/worker.py、app/ui_main.py，靠一行模块名替换完成注入：

    ui_main.InferenceWorker = PublishingWorker

因为 ui_main 顶部是 `from worker import InferenceWorker`，绑定的是模块级名字，
覆盖它之后 `_start()` 里构造出来的就是我们的子类，界面代码一行不用动。

顺带处理 Linux 上的两个环境问题：
1. 字体：上游 main.py 写死 `Microsoft YaHei`，Linux 上没有，中文容易变方框；
2. Qt 插件路径：`cv2` 导入时会把 `QT_QPA_PLATFORM_PLUGIN_PATH` 指向自带的
   `cv2/qt/plugins`，那里的 xcb 插件和 PyQt5 的 Qt 版本不匹配，会让程序以
   `Could not load the Qt platform plugin "xcb"` 直接退出。这里改回 PyQt5 自己的目录。
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from PyQt5.QtCore import QLibraryInfo, Qt
from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import QApplication

import ui_main
import worker
from camera_source import RobustCameraSource
from publisher_worker import PublishingWorker

# 注入点一：把 worker 类换成带 UDP 发布的子类，必须在 MainWindow 创建之前
ui_main.InferenceWorker = PublishingWorker

# 注入点二：摄像头降级。worker.py 是 `from sources import CameraSource`，
# 名字在 worker 模块里，所以覆盖它即可，不必改 sources.py。
# 上游硬请求 1280x720，虚拟机直通的摄像头常常只有 848x480，会一帧都读不到。
worker.CameraSource = RobustCameraSource

FONT_CANDIDATES = (
    'Noto Sans CJK SC',
    'Source Han Sans SC',
    'Source Han Sans CN',
    'WenQuanYi Micro Hei',
    'WenQuanYi Zen Hei',
    'Microsoft YaHei',
)


def pick_font(app):
    families = set(QFontDatabase().families())
    for name in FONT_CANDIDATES:
        if name in families:
            app.setFont(QFont(name, 9))
            print('[font] %s' % name)
            return
    print('[font] 没找到中文字体，用系统默认；出现方框请装 fonts-noto-cjk')


def fix_qt_plugin_path():
    """把 Qt 的平台插件目录改回 PyQt5 自带的那个（仅 Linux 需要）。

    `sources.py` 在模块级 `import cv2`，Linux 上 cv2 会把
    QT_QPA_PLATFORM_PLUGIN_PATH 写成 <site-packages>/cv2/qt/plugins。
    那里的 libqxcb.so 和我们安装的 PyQt5 不是同一套 Qt，加载失败后程序直接 abort。

    Windows 上 cv2 不做这件事，平台插件名是 windows 而不是 xcb，
    强制设置反而会让 Qt 找不到插件，所以这里必须按平台区分。
    """
    if not sys.platform.startswith('linux'):
        return
    plugins = QLibraryInfo.location(QLibraryInfo.PluginsPath)
    if not plugins:
        return
    current = os.environ.get('QT_QPA_PLATFORM_PLUGIN_PATH', '')
    if current and current != plugins:
        print('[qt] 插件路径 %s -> %s' % (current, plugins))
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = plugins
    os.environ['QT_PLUGIN_PATH'] = plugins
    os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    fix_qt_plugin_path()
    app = QApplication(sys.argv)
    app.setApplicationName('Gesture Viewer · linux_app')
    pick_font(app)
    win = ui_main.MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
