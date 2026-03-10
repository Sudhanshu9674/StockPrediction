@echo off
setlocal
cd /d "%~dp0"

if not "%~1"=="" goto run_direct

echo Starting StockPrediction dashboard...
echo Also starting the full-stock email report job...
echo Loading environment variables from the system or .env if available...
echo Your browser should open in a few seconds at http://localhost:8501

start "StockPrediction App" cmd /k "cd /d ""%~dp0"" && python app.py --email-on-start"
timeout /t 6 /nobreak >nul
python -m webbrowser "http://localhost:8501" >nul 2>&1
goto :eof

:run_direct
python app.py %*
if errorlevel 1 (
    echo.
    echo Failed to start the app.
    pause
)