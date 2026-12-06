"""Single source of truth for settings shared with the data/indexing teammates."""
import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root = parent of the careergpt/ package. Anchoring paths here means a
# script run from ANY working directory sees the same .env, the same Chroma DB
# and the same tool log.
#
# Before this, CHROMA_DIR="./chroma_db" resolved against the current working
# directory, so running a script from the wrong directory silently opened an
# EMPTY database (count 0, no error at all). It bit us twice: one script
# reported "0 chunks" and produced confidently wrong analysis that was only
# caught because it contradicted an earlier run.
ROOT = Path(__file__).resolve().parents[1]

# cwd first (preserves the previous behaviour when run from the repo root),
# then the repo-root .env fills in anything missing.
load_dotenv()
load_dotenv(ROOT / ".env")


def _resolve(path: str) -> str:
    """Anchor relative paths at the repo root; absolute paths pass through
    unchanged (tests and deployments set absolute temp paths).

    A leading separator is checked separately because on Windows a POSIX-style
    path like /var/lib/x has no drive letter, so is_absolute() is False -- it is
    still an intentional root path and must not be prefixed with ROOT.
    """
    p = Path(path)
    raw = str(p)
    if p.is_absolute() or raw[:1] in ("/", "\\"):
        return raw
    return str(ROOT / p)


# Logical key -> actual ChromaDB collection name. Indexing team MUST use these.
COLLECTIONS = {
    "blogs": "careergpt_blogs",
    "booklets": "careergpt_booklets",
    "resumes": "careergpt_resumes",
    "policies": "careergpt_policies",
}

CHROMA_DIR = _resolve(os.getenv("CHROMA_DIR", "./chroma_db"))
# Must be the SAME model used at indexing time and query time.
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", "5"))
# Hybrid search: a BM25 keyword channel that REORDERS the vector channel's own
# top-k (RRF). The returned set is always vector's top-k, so recall@k cannot
# change — only the order. "0" = pure vector (the pre-hybrid behaviour), "1" =
# hybrid. Set in .env or the environment; flipping back to "0" reverts with no
# code change.
HYBRID_ENABLED = os.getenv("HYBRID_ENABLED", "0").strip().lower() in ("1", "true", "yes")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TOOL_LOG_PATH = _resolve(os.getenv("TOOL_LOG_PATH", "./logs/tool_calls.jsonl"))
# Hard cap on resume text injected into the prompt (context + cost guard).
MAX_RESUME_CHARS = int(os.getenv("MAX_RESUME_CHARS", "8000"))
