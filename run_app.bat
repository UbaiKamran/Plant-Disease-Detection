@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run: installing what the app needs. This takes a few minutes.
  python -m venv .venv || goto :fail
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
)
echo Starting. The page opens in your browser when it is ready. Close this window to stop the app.
.venv\Scripts\python.exe app\server.py --open
goto :eof
:fail
echo Setup failed. Check that Python 3.12 or newer is installed, then run this file again.
pause
