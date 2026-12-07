"""Smoke check: the new EF behaves correctly on the CURRENT (MiniLM) index."""
import sys

sys.path.insert(0, ".")

from careergpt import store
from careergpt.config import EMBED_DEVICE, EMBED_MODEL

print("EMBED_MODEL =", EMBED_MODEL, "| EMBED_DEVICE =", EMBED_DEVICE)
ef = store._embedder()
print("EF class =", type(ef).__name__, "| name() =", type(ef).name())
print("instruction =", repr(getattr(ef, "query_instruction", "MISSING")))
print("normalize =", ef.normalize_embeddings)

# embed_query must fall through to __call__ for a model with no instruction:
q = ef.embed_query(["what is the internship process"])
d = ef(["what is the internship process"])
same = all(abs(a - b) < 1e-6 for ra, rb in zip(q, d) for a, b in zip(ra, rb))
print("embed_query == __call__ for MiniLM:", same)

for k in ("blogs", "booklets", "resumes", "policies"):
    rows = store.search_rows(k, "amex american express intern project", k=3)
    sims = [round(r["similarity"], 3) for r in rows]
    print(f"{k:10} {len(rows)} rows | sim={sims}")

# hybrid path still works (flag off by default, but exercise the fusion code)
from careergpt import config as cfg

print("HYBRID_ENABLED =", cfg.HYBRID_ENABLED)
