"""Retrieval quality: recall@k and MRR, measured on the search layer directly (no LLM).

Each question in questions.jsonl may carry a `gold` list. Every entry is one *gold group*:
an information need that must be satisfied from one collection.

  "gold": [{"collection": "policies",
            "match": {"doc_title": "Resume Verification", "text": "Self.Project"}}]

A retrieved chunk is relevant to a group when EVERY field rule in `match` holds:
  - the value is a case-insensitive regex searched in that metadata field
    (`text` means the chunk's document text instead of a metadata field);
  - a list value means all of its regexes must match.
Optional `query` on a group overrides the question text for that collection
(useful for multi-part questions); by default the raw question is the query, which
measures the retriever independently of how Gemini would rewrite it.

Labels are rule-based (metadata + text patterns) rather than fixed chunk ids, because
the policies collection holds near-duplicate notices across seasons and ids change on
re-ingest. A group is "hit" if any relevant chunk is in the top k.
  recall@k = hit groups / gold groups   (per question, then averaged)
  MRR      = mean over groups of 1/rank of the first relevant chunk (0 if not in top k)
"""
from __future__ import annotations

import re

from careergpt.internships import INTERN_KEY, intern_search_rows
from careergpt.placements import PLACE_KEY, placement_search_rows
from careergpt.store import filtered_search_rows


def _field_ok(pattern, value) -> bool:
    patterns = pattern if isinstance(pattern, list) else [pattern]
    s = "" if value is None else str(value)
    return all(re.search(p, s, flags=re.IGNORECASE) for p in patterns)


def is_relevant(match: dict, meta: dict, doc: str) -> bool:
    meta = meta or {}
    return all(_field_ok(p, doc if field == "text" else meta.get(field))
               for field, p in match.items())


def retrieve(key: str, query: str, k: int | None = None) -> list[tuple[str, dict, str]]:
    """Same rows the search tools run (store.search_rows), as (id, meta, doc).

    One retrieval path for agent and eval, so the free recall@k gate measures
    exactly what the model sees — including the hybrid channel when
    HYBRID_ENABLED=1 and the query-derived blog/policy filters
    (store.filtered_search_rows, METADATA_FILTERS_ENABLED=1).
    """
    if key == INTERN_KEY:
        rows, _applied, _dropped = intern_search_rows(query, k)
    elif key == PLACE_KEY:
        rows, _applied, _dropped = placement_search_rows(query, k)
    else:
        rows, _applied, _dropped = filtered_search_rows(key, query, k)
    return [(r["id"], r["metadata"], r["document"]) for r in rows]


def score_retrieval(q: dict, k: int | None = None, cache: dict | None = None) -> dict | None:
    """Return recall@k / MRR for one question, or None if it has no gold labels."""
    groups = q.get("gold") or []
    if not groups:
        return None
    cache = {} if cache is None else cache
    out = []
    for g in groups:
        query = g.get("query") or q["query"]
        # k=None: the search decides, exactly as for the agent (adaptive per
        # query when ADAPTIVE_K_ENABLED=1, else config.top_k_for). The k recorded
        # is how many chunks actually came back.
        ck = (g["collection"], query, k)
        if ck not in cache:
            cache[ck] = retrieve(g["collection"], query, k)
        rows = cache[ck]
        kg = len(rows)
        rank = next((r for r, (_, m, d) in enumerate(rows, 1)
                     if is_relevant(g["match"], m, d)), None)
        out.append({"collection": g["collection"], "rank": rank, "k": kg,
                    "top": [(m.get("doc_title") or m.get("source") or i)[:80]
                            for i, m, _ in rows]})
    hits = sum(o["rank"] is not None for o in out)
    return {"recall_at_k": hits / len(out),
            "mrr": sum(1 / o["rank"] for o in out if o["rank"]) / len(out),
            "k": k or "per-collection", "groups": out}


def summarize(records: list[dict]) -> dict:
    """Aggregate per-question retrieval scores, overall and per collection."""
    scored = [r for r in records if r.get("retrieval")]
    if not scored:
        return {"n": 0}
    by_col: dict[str, dict] = {}
    for r in scored:
        for g in r["retrieval"]["groups"]:
            c = by_col.setdefault(g["collection"], {"groups": 0, "hits": 0, "rr": 0.0})
            c["groups"] += 1
            c["hits"] += g["rank"] is not None
            c["rr"] += 1 / g["rank"] if g["rank"] else 0.0
    n = len(scored)
    return {
        "n": n,
        "k": scored[0]["retrieval"]["k"],
        "recall_at_k": round(sum(r["retrieval"]["recall_at_k"] for r in scored) / n, 3),
        "mrr": round(sum(r["retrieval"]["mrr"] for r in scored) / n, 3),
        "by_collection": {c: {"groups": v["groups"],
                              "recall_at_k": round(v["hits"] / v["groups"], 3),
                              "mrr": round(v["rr"] / v["groups"], 3)}
                          for c, v in sorted(by_col.items())},
    }
