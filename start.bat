@echo off
setlocal

cd /d "%~dp0"

set "MODEL=%CD%\runs\detect\siteguard-yolov8s\weights\best.pt"
set "FRONTEND=%CD%\app\frontend"

if not exist "%MODEL%" (
    echo ERROR: Trained model not found:
    echo %MODEL%
    pause
    exit /b 1
)

where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python was not found on PATH.
    pause
    exit /b 1
)

if not exist "%FRONTEND%\node_modules" (
    echo ERROR: Frontend packages are missing. Run npm install in app\frontend first.
    pause
    exit /b 1
)

echo Starting SiteGuard API...
start "SiteGuard API" cmd /k "cd /d ""%CD%"" && set ""SITEGUARD_MODEL=%MODEL%"" && python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000"

echo Starting SiteGuard web interface...
start "SiteGuard Web" cmd /k "cd /d ""%FRONTEND%"" && npm.cmd run dev"

echo Opening http://localhost:5173/
timeout /t 4 /nobreak >nul
start "" "http://localhost:5173/"

endlocal
