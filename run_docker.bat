@echo off
REM Double-click this file to start the chat app inside Docker.
REM Needs Docker Desktop installed and running.
cd /d "%~dp0"
echo Building and starting the app (the first time can take 5-10 minutes)...
docker compose up --build -d
if errorlevel 1 (
  echo.
  echo Something went wrong. Is Docker Desktop open and running?
  pause
  exit /b 1
)
echo.
echo Ready! Opening http://localhost:8501 in your browser...
timeout /t 5 >nul
start http://localhost:8501
echo To stop the app later, run:  docker compose down
pause
