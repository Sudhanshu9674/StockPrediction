@echo off
setlocal

for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "$pids = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique; if ($pids) { $pids | ForEach-Object { $_ } }"`) do (
    echo Stopping process listening on port 8501: PID %%P
    taskkill /PID %%P /T /F >nul
    if errorlevel 1 (
        echo Failed to stop PID %%P on port 8501.
        exit /b 1
    )
    set "STOPPED_PORT_8501=1"
)

if defined STOPPED_PORT_8501 (
    echo StockPrediction app stopped.
    exit /b 0
)

tasklist /v /fi "IMAGENAME eq cmd.exe" /fi "WINDOWTITLE eq StockPrediction App" | find /I "StockPrediction App" >nul
if errorlevel 1 (
    echo No app was found on port 8501 or in the StockPrediction App window.
    exit /b 0
)

taskkill /fi "WINDOWTITLE eq StockPrediction App" /t /f >nul
if errorlevel 1 (
    echo Failed to stop the StockPrediction app.
    exit /b 1
)

echo StockPrediction app stopped.