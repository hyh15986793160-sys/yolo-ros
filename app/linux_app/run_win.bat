@echo off
rem ============================================================
rem Windows launcher for the gesture app.
rem Reuses upstream app/ modules, adds JSON-over-UDP publishing.
rem
rem Usage:
rem   run_win.bat                     send to 127.0.0.1:52001
rem   run_win.bat 192.168.203.129     send to the VM IP
rem
rem Interpreter lookup order:
rem   repo .venv  ->  %%CONDA_PREFIX%%  ->  py -3  ->  python on PATH
rem
rem NOTE: keep this file ASCII-only. cmd.exe parses .bat using the
rem console code page, and non-ASCII bytes get split into garbage
rem commands. All messages here are intentionally English.
rem ============================================================
setlocal EnableExtensions
cd /d "%~dp0"

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=127.0.0.1"
set "GESTURE_UDP_HOST=%TARGET%"
if not defined GESTURE_UDP_PORT set "GESTURE_UDP_PORT=52001"
if not defined GESTURE_UDP_HZ set "GESTURE_UDP_HZ=15"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

rem Switch console to UTF-8 so Python's Chinese output shows correctly.
chcp 65001 >nul

rem ---- 1) explicit override ----
set "PY="
if defined GESTURE_PYTHON if exist "%GESTURE_PYTHON%" set "PY=%GESTURE_PYTHON%"

rem ---- 2) ASCII-path venv (required: Qt cannot resolve plugin
rem        paths containing non-ASCII characters on Windows) ----
if not defined PY if exist "C:\venv_gesture\Scripts\python.exe" set "PY=C:\venv_gesture\Scripts\python.exe"

rem ---- 3) repo venv (only if the repo path is ASCII) ----
if not defined PY if exist "%~dp0..\..\.venv\Scripts\python.exe" set "PY=%~dp0..\..\.venv\Scripts\python.exe"

rem ---- 4) active conda env ----
if not defined PY if exist "%CONDA_PREFIX%\python.exe" set "PY=%CONDA_PREFIX%\python.exe"

rem ---- 5) py launcher default ----
if not defined PY (
    for /f "delims=" %%I in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do (
        if not defined PY set "PY=%%I"
    )
)

rem ---- 6) python on PATH ----
if not defined PY (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        if not defined PY set "PY=%%I"
    )
)

if not defined PY (
    echo [ERROR] python.exe not found.
    echo         Create a venv first:
    echo           py -3 -m venv "%~dp0..\..\.venv"
    pause
    exit /b 1
)

echo ==============================================
echo Gesture app - Windows publisher
echo Python : %PY%
echo UDP    : %GESTURE_UDP_HOST%:%GESTURE_UDP_PORT%  %GESTURE_UDP_HZ% Hz
echo ==============================================
echo.

rem ---- dependency check: wrong interpreter is the usual failure ----
"%PY%" -c "import importlib.util as u,sys; m=[k for p,k in [('ultralytics','ultralytics'),('cv2','opencv-python'),('torch','torch'),('PyQt5','PyQt5')] if u.find_spec(p) is None]; print('missing: '+', '.join(m)) if m else print('deps ok'); sys.exit(1 if m else 0)"
if errorlevel 1 (
    echo.
    echo Missing packages for this interpreter. Install them into it:
    echo   "%PY%" -m pip install ultralytics PyQt5 opencv-python
    echo.
    echo If this is not the interpreter you want, delete .venv in the repo
    echo root and try again, or run "conda activate yolo_env" first.
    pause
    exit /b 1
)
echo.

"%PY%" main.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [exit] return code %RC%
    pause
)
exit /b %RC%
