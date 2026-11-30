@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title 手势识别 · Gesture Viewer

rem ==================== 参数 ====================
rem 用法: run.bat          正常启动, 缺依赖会询问是否安装
rem       run.bat --check  只检查环境, 不启动程序
set "CHECKONLY="
if /i "%~1"=="--check" set "CHECKONLY=1"

echo ==============================================
echo    手势识别可视化 - 启动环境检查
echo ==============================================
echo.

if not exist "main.py" (
    echo [错误] 当前目录找不到 main.py。
    echo        请确认 run.bat 与 main.py 在同一个文件夹内。
    echo.
    pause
    exit /b 1
)

rem ==================== 1/3 定位 Python ====================
rem 查找顺序: 当前激活的 conda 环境 - GESTURE_PYTHON 环境变量 - 本机常见路径 - PATH - py 启动器
set "PY="
rem 若先 conda activate 再运行本脚本, CONDA_PREFIX 指向该环境, 会被优先使用
call :try_py "%CONDA_PREFIX%\python.exe"
call :try_py "%GESTURE_PYTHON%"
call :try_py "E:\miniconda\envs\yolo_env\python.exe"
call :try_py "%USERPROFILE%\miniconda3\envs\yolo_env\python.exe"
call :try_py "%USERPROFILE%\anaconda3\envs\yolo_env\python.exe"
call :try_py "D:\tools\miniconda3\envs\yolo_env\python.exe"
call :try_py "D:\tools\miniconda3\envs\yolov8\python.exe"
call :try_py "C:\ProgramData\miniconda3\envs\yolo_env\python.exe"

if not defined PY (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        if not defined PY call :try_py "%%I"
    )
)
if not defined PY (
    for /f "delims=" %%I in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do (
        if not defined PY call :try_py "%%I"
    )
)

if not defined PY (
    echo [错误] 未找到可用的 Python 3 解释器, 需要 3.9 及以上版本。
    echo.
    echo        请先安装 Python 或 Miniconda 再运行本脚本。
    echo        若已安装但不在常见路径, 可先设置环境变量指定:
    echo            set GESTURE_PYTHON=D:\你的路径\python.exe
    echo.
    pause
    exit /b 1
)
echo [1/3] Python: %PY%
echo.

rem ==================== 2/3 检查依赖 ====================
rem 用 importlib.util.find_spec 判断, 比 pip show 快, 也不会真的加载 torch
echo [2/3] 检查依赖 ultralytics / opencv-python / numpy / torch / PyQt5 ...
"%PY%" -c "import importlib.util as u,sys;mods=[('ultralytics','ultralytics'),('cv2','opencv-python'),('numpy','numpy'),('torch','torch'),('PyQt5','PyQt5')];miss=[p for m,p in mods if u.find_spec(m) is None];print(('  missing: '+', '.join(miss)) if miss else '  all installed');sys.exit(1 if miss else 0)"
if not errorlevel 1 goto :deps_ok

echo.
echo        ^>^> 缺少上面的依赖, 程序无法启动。
echo.
choice /c YN /n /m "       是否现在自动安装 requirements.txt? [Y=安装 / N=退出] "
if errorlevel 2 (
    echo.
    echo 已取消。可稍后手动执行:
    echo    "%PY%" -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo.
echo [3/3] 正在安装依赖, 首次安装 torch 体积较大, 请耐心等待...
echo.
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [错误] 依赖安装失败。常见原因: 网络超时、pip 版本过旧、权限不足。
    echo        可尝试改用国内镜像后重试:
    echo            "%PY%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo.
    pause
    exit /b 1
)

rem 安装后复查, 避免装完仍缺却直接启动
echo.
echo        安装完成, 正在复查...
"%PY%" -c "import importlib.util as u,sys;mods=['ultralytics','cv2','numpy','torch','PyQt5'];miss=[m for m in mods if u.find_spec(m) is None];print(('  still missing: '+', '.join(miss)) if miss else '  all installed');sys.exit(1 if miss else 0)"
if errorlevel 1 (
    echo.
    echo [错误] 安装后仍有依赖缺失, 请检查上面的提示信息。
    echo.
    pause
    exit /b 1
)

:deps_ok
echo        依赖齐全, 可以启动。
echo.

if defined CHECKONLY (
    echo [--check] 仅检查模式, 未启动程序。
    exit /b 0
)

rem ==================== 3/3 启动 ====================
echo [3/3] 正在启动 main.py ...
echo.
"%PY%" main.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [退出] 程序异常结束, 返回码 %RC%
    pause
)
exit /b %RC%

rem ==================== 子程序: 验证候选解释器 ====================
:try_py
if defined PY exit /b 0
if "%~1"=="" exit /b 0
if not exist "%~1" exit /b 0
set "CAND=%~1"
rem 排除 Windows 应用商店的 python 占位程序, 执行它会弹出商店
if not "!CAND:WindowsApps=!"=="!CAND!" exit /b 0
rem 要求 Python 3.9 以上, 且能正常执行
"%~1" -c "import sys;sys.exit(0 if sys.version_info>=(3,9) else 1)" >nul 2>&1 || exit /b 0
set "PY=%~1"
exit /b 0
