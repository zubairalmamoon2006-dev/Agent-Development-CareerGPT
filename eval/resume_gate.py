r"""Resume-only retrieval gate: recall@k and MRR over 'resumes' gold groups.

Question set (nested, in this order):
  1-5   the resume-labelled questions already in eval/questions.jsonl
  6-30  eval/resume_questions_extra.jsonl
Scores are reported cumulatively at 5, 10, 15, 20, 25 and 30 questions.

Goes through store.search_rows() (same path as the agent), so HYBRID_ENABLED /
EXPAND_ENABLED / TOP_K from .env apply. Model and store come from EMBED_MODEL /
CHROMA_DIR (env vars override .env).

    python eval/resume_gate.py                 # MiniLM, live chroma_db
    # BGE, no query prefix (PowerShell):
    $env:EMBED_MODEL="BAAI/bge-base-en-v1.5"
    $env:CHROMA_DIR="C:\Users\Lenovo\AppData\Local\Temp\opencode\chroma_db_bge_full"
    python eval/resume_gate.py --no-prefix

Optional: --json out.json writes per-question ranks.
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


def load_questions() -> list[dict]:
    out = []
    for name in ("questions.jsonl", "resume_questions_extra.jsonl"):
        p = REPO / "eval" / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            groups = [g for g in (q.get("gold") or []) if g["collection"] == "resumes"]
            if groups:
                out.append({**q, "gold": groups})
    return out


def main() -> None:
    ef = store._embedder()
    print(f"model={ef.model_name}  prefix={ef.query_instruction!r}")
    print(f"store={config.CHROMA_DIR}  HYBRID={config.HYBRID_ENABLED}  "
          f"EXPAND={config.EXPAND_ENABLED}  k={config.TOP_K}")
    qs = load_questions()
    rows = []
    for q in qs:
        s = R.score_retrieval(q)
        rank = s["groups"][0]["rank"]
        rows.append({"id": q["id"], "query": q["query"], "rank": rank})
        print(f"  {len(rows):2} {q['id']:22} rank={rank}")
    print(f"\n{'n':>3} {'recall@' + str(config.TOP_K):>9} {'MRR':>6}")
    for n in SIZES:
        if n > len(rows):
            break
        sub = rows[:n]
        rec = sum(r["rank"] is not None for r in sub) / n
        mrr = sum(1 / r["rank"] for r in sub if r["rank"]) / n
        print(f"{n:>3} {rec:>9.3f} {mrr:>6.3f}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
