Set-Location $PSScriptRoot

Write-Host "Starting HAR backend (Live Serial) on http://127.0.0.1:8000 ..."
Start-Process powershell -ArgumentList '-NoExit','-Command','Set-Location "' + $PSScriptRoot + '"; c:\Users\HP\Project2\.venv\Scripts\python.exe serial_test.py --port COM16 --baud 921600 --inference-mode rf --dynamic-motion-threshold 0.14 --static-motion-threshold 0.07 --squat-min-conf 0.50 --squat-margin 0.10 --switch-confidence 0.62 --switch-persistence 3 --verbose-live'

Start-Sleep -Seconds 2

Write-Host "Starting frontend on http://127.0.0.1:5500/index.html ..."
Start-Process powershell -ArgumentList '-NoExit','-Command','Set-Location "' + $PSScriptRoot + '"; c:\Users\HP\Project2\.venv\Scripts\python.exe -m http.server 5500'

Start-Sleep -Seconds 2
Start-Process 'http://127.0.0.1:5500/index.html'

Write-Host "Live dashboard launch complete."
