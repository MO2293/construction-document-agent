"""Settings read from environment variables (and an optional .env file)."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = Path(os.getenv("DOCAGENT_DOCUMENTS_DIR", PROJECT_ROOT / "data" / "documents"))
INDEX_DIR = Path(os.getenv("DOCAGENT_INDEX_DIR", PROJECT_ROOT / "data" / "index"))
EVAL_FILE = PROJECT_ROOT / "eval" / "questions.json"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL = os.getenv("DOCAGENT_MODEL", "claude-opus-5-6")
EFFORT = os.getenv("DOCAGENT_EFFORT", "medium")
MAX_AGENT_STEPS = int(os.getenv("DOCAGENT_MAX_STEPS", "8"))

# Chunking
CHUNK_MAX_WORDS = 120
CHUNK_OVERLAP_WORDS = 20
