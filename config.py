# config.py
"""
Central configuration for the Agent Benchmarking project.
All settings are loaded from environment variables with sensible defaults.
Uses Groq API (free tier) with open-source LLMs (Llama, Qwen, Mixtral).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR / "data"
EVAL_DIR  = BASE_DIR / "evaluation"
CACHE_DIR = BASE_DIR / ".cache"

for d in [DATA_DIR, EVAL_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Groq API ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is not set.\n"
        "Get a free key at https://console.groq.com, "
        "then copy .env.example → .env and fill it in."
    )

# Generation model (runs 1000+ queries — keep fast)
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "llama-3.1-8b-instant")

# Judge model (fewer calls, can afford smarter model)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile")

# ── Groq model catalogue (for reference in reports) ───────────────────────────
GROQ_MODELS = {
    "llama-3.1-8b-instant":    {"params": "8B",   "context": 128_000},
    "llama-3.3-70b-versatile": {"params": "70B",  "context": 128_000},
    "mixtral-8x7b-32768":      {"params": "46B",  "context": 32_768},
    "qwen-qwq-32b":            {"params": "32B",  "context": 128_000},
    "gemma2-9b-it":            {"params": "9B",   "context": 8_192},
}

# ── Benchmark ─────────────────────────────────────────────────────────────────
NUM_QUERIES  = int(os.getenv("NUM_QUERIES",  "1000"))
BATCH_SIZE   = int(os.getenv("BATCH_SIZE",   "5"))
TOP_K        = int(os.getenv("TOP_K",        "3"))
MAX_TOKENS   = int(os.getenv("MAX_TOKENS",   "512"))
TEMPERATURE  = float(os.getenv("TEMPERATURE","0.0"))

# Agentic RAG settings
AGENT_MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "4"))
AGENT_MAX_TOKENS     = int(os.getenv("AGENT_MAX_TOKENS",     "1024"))

# ── Embeddings ────────────────────────────────────────────────────────────────
# Kept local (sentence-transformers — no API cost for indexing)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIM = 384   # matches all-MiniLM-L6-v2

# ── Evaluation ────────────────────────────────────────────────────────────────
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS  = 512
RANDOM_SEED       = 42

# ── Rate limiting (Groq free tier limits) ─────────────────────────────────────
# Free tier: ~30 req/min for most models, 6000 req/day
# We add a small sleep between calls in the runner to stay safe
GROQ_RPM_LIMIT    = int(os.getenv("GROQ_RPM_LIMIT", "25"))   # leave headroom
GROQ_RETRY_WAIT   = float(os.getenv("GROQ_RETRY_WAIT", "2.0"))

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")