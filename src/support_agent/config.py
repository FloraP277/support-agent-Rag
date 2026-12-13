from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Help center source: Plausible Analytics docs (CC BY-SA 4.0), pinned so scores stay comparable.
DOCS_REPO = "https://github.com/plausible/docs"
DOCS_COMMIT = os.getenv("DOCS_COMMIT", "bba421e6334c12a43b6b29a75b582a1233104cc9")
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "vendor" / "plausible-docs"))
DOCS_BASE_URL = "https://plausible.io/docs/"

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://agent:agent@localhost:5432/support")

# Chunking
MAX_CHUNK_WORDS = int(os.getenv("MAX_CHUNK_WORDS", "220"))   # ~300 tokens

# Embeddings: "lsa" runs fully offline (TF-IDF + SVD fitted on the corpus).
# "voyage" / "openai" use a hosted model when the key is set.
EMBEDDER = os.getenv("EMBEDDER", "lsa")
EMBED_DIM = int(os.getenv("EMBED_DIM", "256"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")  # vector | keyword | hybrid
RRF_K = 60

# Agent
LLM_BACKEND = os.getenv("LLM_BACKEND", "offline")  # offline | claude
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")
MAX_STEPS = int(os.getenv("MAX_STEPS", "6"))
# Hand off when the best vector similarity is below this. Tuned on the dev split (evals/tune.py).
HANDOFF_MIN_SCORE = float(os.getenv("HANDOFF_MIN_SCORE", "0.30"))
