@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

set "PY=E:\miniconda\envs\yolo_env\python.exe"
if not exist "%PY%" (
    echo [错误] 找不到 Python：%PY%
    echo 请修改本文件里的 PY 变量，或先确认 yolo_env 环境存在。
    pause
    exit /b 1
)

echo ============================================================
echo 串行训练 yolov8n / yolov8s / yolov8m
echo 100 轮，patience 30，imgsz 640，fliplr/flipud = 0
echo 日志：tools\logs\train_*.log
echo 汇总：tools\logs\train_summary_*.md
echo 中断后重跑会跳过已训完的模型；断在半路加 --resume 从 last.pt 接着训
echo ============================================================
echo.

"%PY%" tools\train_serial.py %*

echo.
echo 训练结束，退出码 %ERRORLEVEL%
pause
