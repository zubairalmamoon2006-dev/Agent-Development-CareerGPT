"""Probe 2: where did the agent's AmEx chunks come from? (free, no LLM)"""
import os, sys, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
from careergpt import store

COL = "resumes"
col = store.get_collection(COL)

# 1. how many chunks are American Express by METADATA?
data = col.get(include=["documents", "metadatas"])
amex_by_meta = []
for cid, d, m in zip(data["ids"], data["documents"], data["metadatas"]):
    m = m or {}
    blob = " ".join(str(m.get(k, "")) for k in
                    ("source", "recruitment_company", "company"))
    if re.search(r"american express|\bamex\b", blob, re.I):
        amex_by_meta.append((cid, d, m))
print(f"chunks whose METADATA says American Express: {len(amex_by_meta)}")
for cid, d, m in amex_by_meta[:12]:
    print(f"  {cid}  src={(m.get('source') or '')[:75]}")

# 2. do their document texts contain 'amex'/'american express'?
txt_hit = sum(1 for _, d, _ in amex_by_meta
              if re.search(r"american express|\bamex\b", d or "", re.I))
print(f"  ...of which their TEXT also mentions the company: {txt_hit}")

# 3. what did the agent ACTUALLY query? (tool_calls log)
log = r"E:\careerGPT\CareerGPT Agent Development\careergpt\careergpt\logs\tool_calls.jsonl"
if os.path.exists(log):
    print("\n--- tool calls mentioning amex / american express ---")
    with open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("event") != "tool_call":
                continue
            args = json.dumps(ev.get("args") or ev.get("arguments") or {})
            if re.search(r"amex|american express", args, re.I):
                print(" ", json.dumps(ev)[:600])

# 4. does query reformulation fix retrieval? (vector channel, several phrasings)
print("\n--- vector top-5 for better phrasings ---")
for q in ["American Express internship",
          "American Express analytics placement resume",
          "show me the projects done by students who got amex intern"]:
    rows = store._vector_rows(col.query(query_texts=[q], n_results=5))
    hits = sum(1 for r in rows
               if re.search(r"american express|\bamex\b",
                            (r["metadata"].get("source") or "") + r["document"], re.I))
    print(f"  {hits}/5 AmEx chunks for: {q!r}")
    for r in rows[:5]:
        print(f"      sim={r['similarity']:.3f} {(r['metadata'].get('source') or '')[:70]}")

# 5. BM25 for 'american express' (2-token query) vs 'amex'
print("\n--- BM25 channel (unconstrained) for company-name queries ---")
for q in ["american express", "amex", "american express internship"]:
    top = store._bm25_ranks(COL, q, 5)
    print(f"  {q!r}:")
    for cid in top:
        m = col.get(ids=[cid], include=["metadatas"])["metadatas"][0] or {}
        print(f"      {(m.get('source') or '')[:75]}")

# 6. does a where-filter path exist? (search_rows supports `where`)
print("\n--- search_rows with where filter on company ---")
rows = store.search_rows(COL, "projects", k=5,
                         where={"source": {"$contains": "American Express"}})
print(f"  rows returned with $contains filter: {len(rows)}")
for r in rows[:5]:
    print(f"      sim={r['similarity']:.3f} {(r['metadata'].get('source') or '')[:75]}")
