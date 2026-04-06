@echo off
setlocal
cd /d %~dp0

echo Starting HAR backend on http://127.0.0.1:8000 ...
start "HAR Backend (Mock)" cmd /k "c:\Users\HP\Project2\.venv\Scripts\python.exe serial_test.py --mock"

timeout /t 2 >nul

echo Starting frontend on http://127.0.0.1:5500/index.html ...
start "HAR Frontend" cmd /k "c:\Users\HP\Project2\.venv\Scripts\python.exe -m http.server 5500"

timeout /t 2 >nul
start "" http://127.0.0.1:5500/index.html

echo Dashboard launch complete.
endlocal
