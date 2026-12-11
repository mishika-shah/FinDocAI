"""Central settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SAMPLES_DIR = ROOT / "samples"
FRONTEND_DIR = ROOT / "frontend"
STORAGE_DIR = Path(os.getenv("FINDOCAI_STORAGE", ROOT / "storage"))

MAX_UPLOAD_MB = int(os.getenv("FINDOCAI_MAX_UPLOAD_MB", "25"))
ALLOWED_SUFFIXES = {".pdf", ".txt", ".md", ".docx"}

# "auto" uses FinBERT when transformers + torch are installed, else the offline hybrid.
ENGINE = os.getenv("FINDOCAI_ENGINE", "auto").lower()
FINBERT_MODEL = os.getenv("FINDOCAI_FINBERT_MODEL", "ProsusAI/finbert")

# Optional LLM (any OpenAI-compatible chat endpoint, including a local Ollama).
LLM_URL = os.getenv("FINDOCAI_LLM_URL", "").strip()
LLM_MODEL = os.getenv("FINDOCAI_LLM_MODEL", "").strip()
LLM_KEY = os.getenv("FINDOCAI_LLM_KEY", "").strip()
LLM_TIMEOUT = int(os.getenv("FINDOCAI_LLM_TIMEOUT", "90"))

# Optional: a labelled CSV (text,label) the app's offline engines are trained on.
# Default: data/real/phrasebank_50agree.csv when prepared, else the small bundled set.
TRAIN_DATA = os.getenv("FINDOCAI_TRAIN_DATA", "").strip()
