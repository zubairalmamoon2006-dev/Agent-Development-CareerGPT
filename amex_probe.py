"""Free probe: how does hybrid search handle an 'amex' query? (no LLM quota)"""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from careergpt import store

QUERY = "show me the projects done by students who got amex intern"
COL = "resumes"

print("=" * 70)
print("QUERY:", QUERY)
print("tokenized:", store._tokenize(QUERY))
print("=" * 70)

# --- what the vector channel alone picks -----------------------------------
col = store.get_collection(COL)
print(f"\n[Collections] resumes count = {col.count()}")

vrows = store._vector_rows(col.query(query_texts=[QUERY], n_results=5))
print("\n--- 1. VECTOR CHANNEL (MiniLM) top-5 ---")
for i, r in enumerate(vrows, 1):
    meta = r["metadata"]
    src = (meta.get("source") or "")[:70]
    txt = r["document"]
    has_amex = bool(re.search(r"\bamex\b", txt, re.I))
    print(f"  rank {i}: sim={r['similarity']:.4f} id={r['id']}")
    print(f"          src={src}")
    print(f"          contains literal 'amex' in text? {has_amex}")

v_ids = [r["id"] for r in vrows]

# --- what BM25 alone would pick (unconstrained, for comparison) --------------
print("\n--- 2. BM25 CHANNEL alone (top-8 over WHOLE collection) ---")
kw_all = store._bm25_ranks(COL, QUERY, 8)
index, ids = store._bm25_index(COL)
scores = index.get_scores(store._tokenize(QUERY))
import numpy as np
s_by_id = dict(zip(ids, scores))
for i, cid in enumerate(kw_all, 1):
    doc = col.get(ids=[cid], include=["documents"])["documents"][0]
    m = col.get(ids=[cid], include=["metadatas"])["metadatas"][0]
    print(f"  rank {i}: bm25={s_by_id[cid]:.3f} id={cid}")
    print(f"          src={(m.get('source') or '')[:70]}")

# --- the constrained fusion actually used ------------------------------------
print("\n--- 3. CONSTRAINED FUSION (what the agent actually sees) ---")
kw = store._bm25_ranks(COL, QUERY, len(v_ids), allowed=set(v_ids))
print("  BM25 ranking WITHIN vector's top-5:", kw)
order = store._rrf([v_ids, kw], [store._RRF_W_VEC, store._RRF_W_BM25], k=len(v_ids))
pos = {r["id"]: r for r in vrows}
for i, cid in enumerate(order, 1):
    r = pos[cid]
    m = r["metadata"]
    in_v = v_ids.index(cid) + 1
    in_k = (kw.index(cid) + 1) if cid in kw else "-"
    print(f"  final rank {i}: {cid}  (vector rank {in_v}, bm25 rank {in_k})")
    print(f"          src={(m.get('source') or '')[:70]}")

# --- does 'amex' vs 'american express' matter? -------------------------------
print("\n--- 4. TERM ANALYSIS ---")
all_ids = ids
docs = col.get(include=["documents"])["documents"]
amex_ids = [i for i, d in zip(ids, docs) if re.search(r"\bamex\b", d, re.I)]
aexp_ids = [i for i, d in zip(ids, docs) if re.search(r"american express", d, re.I)]
both = set(amex_ids) & set(aexp_ids)
print(f"  docs containing literal 'amex'          : {len(amex_ids)}")
print(f"  docs containing 'american express'      : {len(aexp_ids)}")
print(f"  docs containing both                    : {len(both)}")
print(f"  'american express' but NOT 'amex'       : {len(set(aexp_ids) - set(amex_ids))}")
print("\n  BM25 score for query terms in these docs:")
for t in ["amex", "american", "express", "intern", "projects"]:
    one = store._bm25_ranks(COL, t, 3)
    sc = index.get_scores(store._tokenize(t))
    print(f"    term {t!r}: positive-score docs = {(sc > 0).sum():5d} / {len(sc)}, "
          f"top3={one}")
