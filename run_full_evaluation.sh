#!/usr/bin/env sh
# One command for the paper's results: installs extras, downloads real datasets, evaluates every model.
# Optional LLM column:  export FINDOCAI_LLM_URL=... FINDOCAI_LLM_MODEL=...  then  sh run_full_evaluation.sh --llm
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install -q -r requirements.txt -r requirements-finbert.txt -r requirements-data.txt
.venv/bin/python prepare_datasets.py
.venv/bin/python -m backend.evaluate --suite "$@"
echo "Results: evaluation_results/RESULTS.md  (also shown in the app under Model lab)"
