@echo off
rem One command for the paper's results: installs extras, downloads real datasets, evaluates every model.
rem Optional LLM column: set FINDOCAI_LLM_URL and FINDOCAI_LLM_MODEL first, then run: run_full_evaluation.bat --llm
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  python -m venv .venv || goto :fail
)
.venv\Scripts\python.exe -m pip install -q -r requirements.txt -r requirements-finbert.txt -r requirements-data.txt || goto :fail
.venv\Scripts\python.exe prepare_datasets.py || goto :fail
.venv\Scripts\python.exe -m backend.evaluate --suite %* || goto :fail
echo.
echo Results: evaluation_results\RESULTS.md  (also shown in the app under Model lab)
pause
goto :eof
:fail
echo Something failed. Read the message above. Python 3.10 to 3.12 is safest for torch.
pause
