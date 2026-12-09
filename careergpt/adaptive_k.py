"""Adaptive chunk count: how many passages a search returns, decided per query.

A fixed k gives every question the same number of chunks. That is too many for
a one-fact lookup ("When is the M.Sc. registration deadline?" has its answer at
rank 1 and a sharp score drop behind it) and too few for an open advice question
("How should I write my SOP and get LORs?" first finds its gold passage at rank
11 in the booklets). This module picks k from two signals, with no LLM call:

1. Query type, by rules (classify()):
     lookup  - one specific fact: when / who / deadline / stipend / eligibility,
               yes-no questions ("Does X hire interns?"), "how many / how much"
     advice  - open guidance: "how do I / how should I / how did students",
               prepare, tips, "what kind of", "what was X like", process
     broad   - multi-part questions (two questions in one)
     default - anything else
   Each type has its own [min, max] per collection (POLICY).

2. Score shape: of a generous pool (config.ADAPTIVE_POOL_K, vector channel),
   keep every chunk whose cosine is within `delta` of the best one. A sharp
   drop after the top hit gives a small count, a flat profile a large one.
   That count is then clamped to the type's [min, max].

List questions are not handled here: they already have their own paths
(search_placement_blogs list_all / eligible_minor / rank_by_stipend, resume company
mode).

Calibrated 2026-12-09 on eval/collection_gate.py (30 questions per collection,
BGE-base, hybrid on). The rules and bounds were tuned on the same 120 items
they were scored on, so treat the gate gain as optimistic; see eval/README.md.
"""
from __future__ import annotations

import re

LOOKUP, ADVICE, BROAD, DEFAULT = "lookup", "advice", "broad", "default"

_MULTI = re.compile(r"\?\s*\w|,\s*and\s+(how|what|when|which|who)\b|\band\s+(how|when|what)\s",
                    re.IGNORECASE)
_HOW_MUCH = re.compile(r"\bhow (many|much)\b", re.IGNORECASE)
_ADVICE = re.compile(
    r"\bhow (do|does|should|can|to|did|would)\b|\bprepar|\btips?\b|\badvice\b"
    r"|\b(kinds?|types?) of\b|\bskills?\b|\bsuggest|\bimprove|\bexperiences?\b"
    r"|\blike\b|\bprocess\b|\bstrateg|\bguid", re.IGNORECASE)
_LOOKUP = re.compile(
    r"^(when|who|is|are|does|do|can|am|will|was)\b"
    r"|\b(deadline|dates?|stipend|ctc|salary|package|eligib\w*|documents?|funding"
    r"|syllabus|rules?|penalt\w*|requirements?|timeline|calculated)\b", re.IGNORECASE)


def classify(query: str) -> str:
    """lookup | advice | broad | default, by rules (see module docstring)."""
    q = (query or "").strip()
    if q.count("?") > 1 or _MULTI.search(q):
        return BROAD
    if _HOW_MUCH.search(q):
        return LOOKUP
    if _ADVICE.search(q):
        return ADVICE
    if _LOOKUP.search(q):
        return LOOKUP
    return DEFAULT


# Per collection: score window `delta` and [min, max] chunks per query type.
# Fixed k before this (config.TOP_K_BY_COLLECTION): resumes 10, blogs 10,
# booklets 5, policies 5. Gate result of these settings vs fixed k
# (recall@k / mean chunks returned):
#   policies  0.833 / 5    -> 0.900 / 6.4
#   booklets  0.767 / 5    -> 0.867 / 8.2
#   resumes   0.700 / 10   -> 0.733 / 11.5
#   blogs     1.000 / 10   -> 1.000 / 9.5
# Blogs and resumes chunks score in a narrow band (top-20 cosines within ~0.03
# of each other on most questions), so the window rarely cuts there; their
# saving comes from the lookup bounds.
POLICY: dict[str, dict] = {
    "policies": {"delta": 0.04, LOOKUP: (3, 6), ADVICE: (6, 12), BROAD: (8, 12), DEFAULT: (4, 10)},
    "booklets": {"delta": 0.05, LOOKUP: (3, 6), ADVICE: (6, 12), BROAD: (8, 12), DEFAULT: (4, 10)},
    "resumes":  {"delta": 0.06, LOOKUP: (5, 10), ADVICE: (10, 15), BROAD: (10, 15), DEFAULT: (10, 10)},
    "blogs":    {"delta": 0.03, LOOKUP: (4, 8), ADVICE: (8, 12), BROAD: (8, 12), DEFAULT: (6, 10)},
}


def max_k(key: str) -> int:
    """Largest k any query type can get in this collection (sizes the pool)."""
    p = POLICY.get(key)
    return max(hi for t, v in p.items() if t != "delta" for hi in [v[1]]) if p else 0


def choose_k(key: str, query: str, sims: list[float], fallback: int) -> int:
    """Chunks to return for this query, from its type and the pool's cosine scores.

    sims: vector similarities of the pool, any order. fallback: the fixed k used
    when the collection has no policy or the pool is empty."""
    p = POLICY.get(key)
    if not p or not sims:
        return fallback
    lo, hi = p[classify(query)]
    top = max(sims)
    n = sum(s >= top - p["delta"] for s in sims)
    return max(lo, min(hi, n))
