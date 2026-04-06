Set-Location $PSScriptRoot

Write-Host "Starting HAR backend on http://127.0.0.1:8000 ..."
Start-Process powershell -ArgumentList '-NoExit','-Command','Set-Location "' + $PSScriptRoot + '"; c:\Users\HP\Project2\.venv\Scripts\python.exe serial_test.py --mock'

Start-Sleep -Seconds 2

Write-Host "Starting frontend on http://127.0.0.1:5500/index.html ..."
Start-Process powershell -ArgumentList '-NoExit','-Command','Set-Location "' + $PSScriptRoot + '"; c:\Users\HP\Project2\.venv\Scripts\python.exe -m http.server 5500'

Start-Sleep -Seconds 2
Start-Process 'http://127.0.0.1:5500/index.html'

Write-Host "Dashboard launch complete."
