"""Run the free retrieval gate against the BGE index WITHOUT the query instruction.

NOTE (2026-12-08): store.py no longer adds the prefix unless
QUERY_PREFIX_ENABLED=1, so plain `run_eval.py --retrieval-only` with the BGE
store now measures this same no-prefix config. Kept for reproducibility.

Why this exists: `eval/run_eval.py --retrieval-only` goes through
`store.search_rows`, which applies BGE's model-card query instruction by
default. That measures the *prefixed* config (recall@5 0.757). The no-prefix
config -- the one that scores 0.829 -- needs the instruction cleared before the
first query, which is what this wrapper does.

    python eval/gate_bge_noprefix.py

Run it from the repo root (the same directory as server.py).
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BGE_INDEX = r"C:\Users\Lenovo\AppData\Local\Temp\opencode\chroma_db_bge_full"

# Set BEFORE careergpt.config is imported: config reads these at import time,
# and load_dotenv() will not override an existing environment variable.
os.environ["EMBED_MODEL"] = "BAAI/bge-base-en-v1.5"
os.environ["CHROMA_DIR"] = BGE_INDEX

if not Path(BGE_INDEX).is_dir():
    sys.exit(
        f"BGE index not found: {BGE_INDEX}\n"
        "Rebuild it with:\n"
        "  python migrate_bge.py --out "
        '"C:\\Users\\Lenovo\\AppData\\Local\\Temp\\opencode\\chroma_db_bge_full"'
    )

sys.path.insert(0, str(REPO))

from careergpt import store  # noqa: E402  (env is set above)

store._QUERY_INSTRUCTIONS.clear()  # no-prefix variant: must precede any query

ef = store._embedder()
print(f"model      : {ef.model_name}")
print(f"index      : {os.environ['CHROMA_DIR']}")
print(f"instruction: {ef.query_instruction!r}  (cleared -> no-prefix variant)")
print()

# runpy preserves __file__, which run_eval.py needs to anchor ROOT/EVAL_DIR
sys.argv = [str(REPO / "eval" / "run_eval.py"), "--retrieval-only"]
runpy.run_path(str(REPO / "eval" / "run_eval.py"), run_name="__main__")
