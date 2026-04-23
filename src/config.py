"""
config.py — Centralized Configuration for the AutoStream Agent.

All settings, paths, and model parameters are defined here.
This ensures a single source of truth across the entire project.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Load Environment Variables ────────────────────────────────────────────────
load_dotenv()

# ── Project Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"

# ── HuggingFace Configuration ────────────────────────────────────────────────
# Supports both HF_API_TOKEN and HUGGINGFACEHUB_API_TOKEN env variable names
HF_API_TOKEN = os.getenv("HF_API_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

# LLM Model — runs via HuggingFace Inference API (free tier)
LLM_MODEL = "HuggingFaceH4/zephyr-7b-beta"
LLM_TEMPERATURE = 0.1              # Low temp for determinism
LLM_MAX_NEW_TOKENS = 1024          # Max output tokens per call

# Embedding Model — runs locally via sentence-transformers (no API needed)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── RAG Configuration ─────────────────────────────────────────────────────────
CHUNK_SIZE = 500                    # Characters per chunk
CHUNK_OVERLAP = 50                  # Overlap between chunks
TOP_K_RESULTS = 3                   # Number of relevant chunks to retrieve

# ── Agent Configuration ───────────────────────────────────────────────────────
MAX_CONVERSATION_TURNS = 20
COMPANY_NAME = "AutoStream"

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
ENABLE_DEBUG_LOGGING = os.getenv("DEBUG", "false").lower() == "true"
