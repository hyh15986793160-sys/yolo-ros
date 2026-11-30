@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
"E:\miniconda\envs\yolo_env\python.exe" main.py
if errorlevel 1 pause
