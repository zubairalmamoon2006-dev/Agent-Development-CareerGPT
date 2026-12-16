r"""Per-collection retrieval gate: recall@k and MRR at nested question counts.

For each collection the question list is, in order:
  1. every gold group for that collection in eval/questions.jsonl (a multi-part
     question contributes one item per group, using the group's own `query`)
  2. eval/<collection>_questions_extra.jsonl
     (resumes: eval/resume_questions_extra.jsonl)
Scores are reported cumulatively at 5, 10, 15, 20, 25 and 30 items.

Goes through store.search_rows() (same path as the agent), so HYBRID_ENABLED /
EXPAND_ENABLED / TOP_K from .env apply. Model and store come from EMBED_MODEL /
CHROMA_DIR (env vars override .env).

    python eval/collection_gate.py                       # all four, MiniLM
    python eval/collection_gate.py policies blogs        # just these
    # BGE, no query prefix (PowerShell):
    $env:EMBED_MODEL="BAAI/bge-base-en-v1.5"
    $env:CHROMA_DIR="C:\Users\Lenovo\AppData\Local\Temp\opencode\chroma_db_bge_full"
    python eval/collection_gate.py --no-prefix

Optional: --json out.json writes per-item ranks; --k N forces one k for every
collection (default: each collection's own config.top_k_for, e.g. resumes 10).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from careergpt import config, store  # noqa: E402

if "--no-prefix" in sys.argv:
    store._QUERY_INSTRUCTIONS.clear()  # must precede any query

from eval import retrieval as R  # noqa: E402

SIZES = (5, 10, 15, 20, 25, 30)
ALL = ("resumes", "policies", "booklets", "blogs", "internship_companies",
       "placement_companies")
EXTRA = {"resumes": "resume_questions_extra.jsonl"}


def _read(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_items(col: str) -> list[dict]:
    items = []
    for name in ("questions.jsonl", EXTRA.get(col, f"{col}_questions_extra.jsonl")):
        for q in _read(REPO / "eval" / name):
            for g in q.get("gold") or []:
                if g["collection"] == col:
                    items.append({"id": q["id"], "query": g.get("query") or q["query"], "group": g})
    return items


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--json" in sys.argv:
        out_path = sys.argv[sys.argv.index("--json") + 1]
        args = [a for a in args if a != out_path]
    force_k = None
    if "--k" in sys.argv:
        force_k = int(sys.argv[sys.argv.index("--k") + 1])
        args = [a for a in args if a != str(force_k)]
    cols = [a for a in args if a in ALL] or list(ALL)
    ef = store._embedder()
    print(f"model={ef.model_name}  prefix={ef.query_instruction!r}")
    print(f"store={config.CHROMA_DIR}  HYBRID={config.HYBRID_ENABLED}  "
          f"EXPAND={config.EXPAND_ENABLED}  ADAPTIVE_K={config.ADAPTIVE_K_ENABLED}  "
          f"k={force_k or config.TOP_K_BY_COLLECTION}")
    result = {}
    for col in cols:
        rows = []
        for it in load_items(col):
            s = R.score_retrieval({"query": it["query"], "gold": [it["group"]]}, k=force_k)
            rows.append({"id": it["id"], "query": it["query"], "rank": s["groups"][0]["rank"],
                         "n": s["groups"][0]["k"]})
        result[col] = rows
        print(f"\n[{col}] {len(rows)} items")
        for i, r in enumerate(rows, 1):
            print(f"  {i:2} {r['id']:28} rank={r['rank']}  n={r['n']}")
        k = force_k or ("adaptive" if config.ADAPTIVE_K_ENABLED else config.top_k_for(col))
        print(f"  {'n':>3} {'recall@' + str(k):>15} {'MRR':>6} {'chunks':>7}")
        for n in SIZES:
            if n > len(rows):
                break
            sub = rows[:n]
            rec = sum(r["rank"] is not None for r in sub) / n
            mrr = sum(1 / r["rank"] for r in sub if r["rank"]) / n
            avg = sum(r["n"] for r in sub) / n
            print(f"  {n:>3} {rec:>15.3f} {mrr:>6.3f} {avg:>7.1f}")
    if "--json" in sys.argv:
        Path(out_path).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
