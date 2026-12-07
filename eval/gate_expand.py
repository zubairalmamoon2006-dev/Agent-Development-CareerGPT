"""Free A/B gate for abbreviation expansion (config.EXPAND_ENABLED).

    python eval/gate_expand.py

Both arms run in one process against the same index, so the flag is the only
difference: arm A is the single-channel behaviour shipped today, arm B adds the
expanded second vector channel (store._ALIASES, weights in store._rrf). Rule-
based recall@5 / MRR only — no LLM, no API key, no quota.

What it reports:
  * overall and per-collection scores for both arms;
  * every abbreviation question's gold rank in each arm;
  * the legacy questions (all 35 that predate the abbreviation set) and whether
    ANY of them changed — they must not, because no alias occurs in their
    queries. A change there means an alias is firing where it should not, and
    the script exits non-zero.

Run it from the repo root (the same directory as server.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

import retrieval as R                      # noqa: E402  (eval/ is on the path)
from careergpt import store                # noqa: E402
from run_eval import load_questions        # noqa: E402

QUESTIONS = load_questions(REPO / "eval" / "questions.jsonl")
ABBREV = [q for q in QUESTIONS if q["category"] == "abbrev"]
LEGACY = [q for q in QUESTIONS if q["category"] != "abbrev"]


def run(flag: bool) -> list[dict]:
    store.EXPAND_ENABLED = flag
    cache: dict = {}
    return [{**q, "retrieval": R.score_retrieval(q, cache=cache)}
            for q in QUESTIONS]


def signature(rec: dict):
    ret = rec.get("retrieval")
    return None if not ret else [(g["collection"], g["rank"]) for g in ret["groups"]]


def head(recs: list[dict]) -> tuple[float, float]:
    s = R.summarize(recs)
    return s["recall_at_k"], s["mrr"]


print(f"model : {store.EMBED_MODEL}")
print(f"index : {store.CHROMA_DIR}")
print(f"set   : {len(QUESTIONS)} questions / "
      f"{sum(bool(q.get('gold')) for q in QUESTIONS)} labeled "
      f"({len(ABBREV)} abbreviation + {len(LEGACY)} legacy)\n")

a = run(False)
b = run(True)

ra, ma = head(a)
rb, mb = head(b)

print("=" * 74)
print("ARM A: EXPAND_ENABLED=0 (today)   vs   ARM B: EXPAND_ENABLED=1")
print("=" * 74)
print(f"{'':26} {'recall@5':>9} {'MRR':>7}")
print(f"{'A  expansion off':26} {ra:>9.3f} {ma:>7.3f}")
print(f"{'B  expansion on':26} {rb:>9.3f} {mb:>7.3f}")
print(f"{'delta':26} {rb - ra:>+9.3f} {mb - ma:>+7.3f}")

sa, sb = R.summarize(a), R.summarize(b)
print(f"\n{'collection':12} {'groups':>6} {'A recall':>9} {'B recall':>9} "
      f"{'A MRR':>7} {'B MRR':>7}")
for c in sorted(set(sa["by_collection"]) | set(sb["by_collection"])):
    va = sa["by_collection"].get(c, {"groups": 0, "recall_at_k": 0, "mrr": 0})
    vb = sb["by_collection"].get(c, {"groups": 0, "recall_at_k": 0, "mrr": 0})
    print(f"{c:12} {va['groups']:>6} {va['recall_at_k']:>9.3f} "
          f"{vb['recall_at_k']:>9.3f} {va['mrr']:>7.3f} {vb['mrr']:>7.3f}")

print("\n" + "=" * 74)
print("ABBREVIATION QUESTIONS  (gold rank, '-' = not in top-5)")
print("=" * 74)
print(f"{'id':20} {'query':44} {'A':>4} {'B':>4}")
fixed = 0
for qa, qb in zip([q for q in a if q["category"] == "abbrev"],
                  [q for q in b if q["category"] == "abbrev"]):
    ga = qa["retrieval"]["groups"][0]["rank"]
    gb = qb["retrieval"]["groups"][0]["rank"]
    fixed += gb is not None
    print(f"{qa['id']:20} {qa['query'][:44]:44} "
          f"{ga or '-':>4} {gb or '-':>4}")
print(f"\nfixed {fixed}/{len(ABBREV)}")

print("\n" + "=" * 74)
print("LEGACY QUESTIONS  (must be byte-identical between arms)")
print("=" * 74)
changed = [(qa["id"], signature(qa), signature(qb))
           for qa, qb in zip([q for q in a if q["category"] != "abbrev"],
                             [q for q in b if q["category"] != "abbrev"])
           if signature(qa) != signature(qb)]
if changed:
    for qid, sa_, sb_ in changed:
        print(f"  CHANGED {qid}: A={sa_} B={sb_}")
else:
    print(f"  all {len(LEGACY)} identical -> expansion is inert where no "
          "abbreviation appears; the documented baseline did not move")

ra_l, ma_l = head([q for q in a if q["category"] != "abbrev"])
rb_l, mb_l = head([q for q in b if q["category"] != "abbrev"])
print(f"\nlegacy-only subset: A {ra_l:.3f}/{ma_l:.3f}  B {rb_l:.3f}/{mb_l:.3f}"
      f"  (BGE report baseline was 0.857/0.698 on these 35)")

sys.exit(1 if changed else 0)
