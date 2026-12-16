"""Offline TOP_K sweep -- no API calls, pure Chroma queries.

Two measurements:
  A) gold-label recall@k / MRR for k in (5, 10, 20)  -- does raising TOP_K help
     the search layer find the labelled information needs?
  B) for each term the agent actually failed to mention, does it appear in the
     raw-question top-k at all?  (the 15/16 'retrieved=False' finding)

Caveat recorded in the output: the agent issues its OWN rewritten queries, so
raw-question retrieval is a proxy, not a replay of what the agent saw.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from eval.retrieval import is_relevant, retrieve  # noqa: E402

KMAX = 20
CUTS = (5, 10, 20)

rows = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8")
        if l.strip()]
labeled = [r for r in rows if r.get("gold")]
print(f"questions: {len(rows)}   with gold labels: {len(labeled)}   "
      f"gold groups: {sum(len(r['gold']) for r in labeled)}\n")

# ---------------------------------------------------------------- A) gold recall
cache: dict = {}
# per-question, per-cut sums
q_score = {c: [] for c in CUTS}          # cut -> list of per-question recall
q_mrr = {c: [] for c in CUTS}
col_groups = defaultdict(lambda: {c: {"g": 0, "hit": {k: 0 for k in CUTS},
                                      "rr": 0.0} for c in CUTS})
ranks = []

for r in labeled:
    per_cut_hits = {c: 0 for c in CUTS}
    per_cut_rr = {c: 0.0 for c in CUTS}
    n_groups = 0
    for g in r["gold"]:
        query = g.get("query") or r["query"]
        key = (g["collection"], query)
        if key not in cache:
            cache[key] = retrieve(g["collection"], query, k=KMAX)
        rows20 = cache[key]
        rank = next((i for i, (_, m, d) in enumerate(rows20, 1)
                     if is_relevant(g["match"], m, d)), None)
        n_groups += 1
        ranks.append(rank)
        acc = col_groups[g["collection"]]
        for c in CUTS:
            acc[c]["g"] += 1
            if rank is not None and rank <= c:
                acc[c]["hit"][c] += 1
                per_cut_hits[c] += 1
                per_cut_rr[c] += 1.0 / rank
    for c in CUTS:
        q_score[c].append(per_cut_hits[c] / n_groups)
        q_mrr[c].append(per_cut_rr[c] / n_groups)

print("=== A) gold-label retrieval at different cutoffs ===")
print(f"{'cutoff':>7} {'recall@k':>10} {'MRR':>8}")
for c in CUTS:
    rec = sum(q_score[c]) / len(q_score[c])
    mrr = sum(q_mrr[c]) / len(q_mrr[c])
    print(f"{c:>7} {rec:>10.3f} {mrr:>8.3f}")

print("\n  per collection (groups / recall@k):")
print(f"  {'collection':12s} " + " ".join(f"{'@'+str(c):>14s}" for c in CUTS))
for coll in sorted(col_groups):
    cells = []
    for c in CUTS:
        a = col_groups[coll][c]
        cells.append(f"{a['hit'][c]}/{a['g']}={a['hit'][c]/a['g']:.3f}")
    print(f"  {coll:12s} " + " ".join(f"{x:>14s}" for x in cells))

# how deep do relevant chunks sit?
found = [r for r in ranks if r]
print(f"\n  rank distribution of first relevant chunk "
      f"({len(found)}/{len(ranks)} groups found within {KMAX}):")
buckets = defaultdict(int)
for r in ranks:
    if r is None:
        buckets[f">{KMAX}"] += 1
    else:
        b = ((r - 1) // 5) * 5 + 1
        buckets[f"{b}-{b+4}"] += 1
for b in sorted(buckets, key=lambda x: (x.startswith('>'), x)):
    print(f"     {b:>6}: {buckets[b]:3d} {'#' * buckets[b]}")

# ------------------------------------------- B) failing terms vs raw top-k
post = json.loads(Path("eval/results/20261201-125336-gemini-3.5-flash-lite.json")
                  .read_text(encoding="utf-8"))
TOOL2COL = {"search_placement_blogs": "blogs",
            "search_career_booklets": "booklets",
            "search_resume_patterns": "resumes",
            "search_institute_policies": "policies",
            "search_internship_companies": "internship_companies",
            "search_placement_companies": "placement_companies"}

fail_terms = []
for q in post["questions"]:
    if q["passed"]:
        continue
    for t in q.get("missing_terms") or []:
        fail_terms.append((q["id"], t, [TOOL2COL[x] for x in q["expected_tools"]
                                        if x in TOOL2COL]))

print(f"\n\n=== B) the {len(fail_terms)} failing terms: present in raw-question top-k? ===")
print(f"  {'question':26s} {'term':16s} " + " ".join(f"{'@'+str(c):>6s}" for c in CUTS)
      + "   collection")
rescued = {c: 0 for c in CUTS}
for qid, term, cols in fail_terms:
    # search every collection the question's tools reach
    hits = {c: None for c in CUTS}
    for coll in cols:
        key = (coll, next(r["query"] for r in rows if r["id"] == qid))
        if key not in cache:
            cache[key] = retrieve(coll, key[1], k=KMAX)
        for i, (_, m, d) in enumerate(cache[key], 1):
            blob = ((d or "") + " " + str(m or "")).lower()
            if term.lower() in blob:
                for c in CUTS:
                    if i <= c and (hits[c] is None or i < hits[c]):
                        hits[c] = i
                break
    line = f"  {qid:26s} {term:16s} "
    for c in CUTS:
        line += f"{(str(hits[c]) if hits[c] else '-'):>6s}"
    line += f"   {','.join(cols)}"
    print(line)
    for c in CUTS:
        if hits[c]:
            rescued[c] += 1

print(f"\n  terms visible at cutoff: " +
      "  ".join(f"@{c}: {rescued[c]}/{len(fail_terms)}" for c in CUTS))
print("\n  NOTE: the agent issues its own rewritten queries, so these numbers are")
print("        computed from the RAW question -- a proxy, not a replay of what the")
print("        agent actually saw. Treat as an upper bound on what TOP_K alone buys.")
