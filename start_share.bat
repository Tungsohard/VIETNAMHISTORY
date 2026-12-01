@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  echo Project virtual environment was not found.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" server.py --share --open-browser
pause
