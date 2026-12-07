"""Paths, model names and limits. Secrets come only from environment variables / .env."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv is optional at runtime (e.g. hosted secrets)
    pass

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "knowledge_base"
DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "images"
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)

KB_FILES = ["equipment_manual.txt", "troubleshooting_guide.txt", "safety_escalation_sop.txt"]

CHAT_MODEL = os.getenv("MODULE8_CHAT_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("MODULE8_EMBEDDING_MODEL", "models/gemini-embedding-001")
RERANK_MODEL = os.getenv("MODULE8_RERANK_MODEL", "ms-marco-MiniLM-L-12-v2")

AGENT_RECURSION_LIMIT = 14     # bounded execution: at most ~6 tool round-trips
TOP_K = 4                      # chunks returned by the knowledge tool


def has_api_key() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY"))
