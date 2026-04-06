@echo off
setlocal
cd /d %~dp0

echo Starting HAR backend (Live Serial) on http://127.0.0.1:8000 ...
start "HAR Backend (Live)" cmd /k "c:\Users\HP\Project2\.venv\Scripts\python.exe serial_test.py --port COM16 --baud 921600 --inference-mode rf --dynamic-motion-threshold 0.14 --static-motion-threshold 0.07 --squat-min-conf 0.50 --squat-margin 0.10 --switch-confidence 0.62 --switch-persistence 3 --verbose-live"

timeout /t 2 >nul

echo Starting frontend on http://127.0.0.1:5500/index.html ...
start "HAR Frontend" cmd /k "c:\Users\HP\Project2\.venv\Scripts\python.exe -m http.server 5500"

timeout /t 2 >nul
start "" http://127.0.0.1:5500/index.html

echo Live dashboard launch complete.
endlocal
