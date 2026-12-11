@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  python -m venv .venv || goto :fail
)
.venv\Scripts\python.exe -m pip install -q -r requirements.txt || goto :fail
.venv\Scripts\python.exe run.py
goto :eof
:fail
echo Setup failed. Check that Python 3.10 or newer is installed and added to PATH.
pause
