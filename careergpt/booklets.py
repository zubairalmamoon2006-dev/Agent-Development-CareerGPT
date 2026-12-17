"""Dedicated retrieval pipeline for `search_career_booklets` (careergpt_booklets).

Combines three retrieval channels plus Cross-Encoder reranking:
  1. Semantic search   — BGE-base cosine search over ChromaDB (`careergpt_booklets`).
  2. Keyword search    — Unconstrained BM25 over the full booklets collection so exact
                         course codes, acronyms, company/program names (MEMS, EECS,
                         DS203, DAAD, MITACS, C-MInDS) are rescued into the pool.
  3. Metadata search   — Extracts company, program, domain, department/branch,
                         internship/placement type, country, and year from the query.
                         Applies hard Chroma filters with safe relaxation fallback for
                         high-precision facets, AND fuses a soft metadata-match channel
                         into Reciprocal Rank Fusion (RRF).
  4. Reranking         — Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L6-v2` by
                         default) scores `(query, chunk)` jointly over the top-15 fused
                         candidates before returning top-k.

Only `search_career_booklets` calls this module; other collections (`blogs`, `resumes`,
`policies`) are completely untouched.
"""
from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from functools import lru_cache

from .config import (EMBED_DEVICE, FILTER_MIN_ROWS, METADATA_FILTERS_ENABLED,
                     top_k_for)
from . import store

log = logging.getLogger(__name__)

# ---- Tunable environment settings (booklets-only) -------------------------- #
BOOKLETS_POOL_K = int(os.getenv("BOOKLETS_POOL_K", "25"))
BOOKLETS_RERANK_ENABLED = os.getenv("BOOKLETS_RERANK_ENABLED", "1").strip().lower() in (
    "1", "true", "yes"
)
BOOKLETS_RERANK_MODEL = os.getenv(
    "BOOKLETS_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"
)
BOOKLETS_RERANK_DEPTH = int(os.getenv("BOOKLETS_RERANK_DEPTH", "15"))

_RRF_K = 60
_W_VEC = 1.0
_W_BM25 = 1.2
_W_META = 0.8

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_YEAR_RE = re.compile(r"\b(20\d{2}(?:-\d{2})?)\b")

# IITB-specific domain, department, country, and firm synonyms.
_DOMAIN_PATTERNS: dict[str, tuple[str, ...]] = {
    "Quant": (r"\bquant(?:itative)?\b", r"\bhft\b", r"\btrading\b", r"\bmarket\s*making\b"),
    "Consult": (r"\bconsult(?:ing|ancy)?\b", r"\bmbb\b", r"\bcase\s+prep\b", r"\bguesstimates?\b"),
    "Core": (r"\bcore\b", r"\bmechanical\b", r"\bchemical\b", r"\baerospace\b", r"\bcivil\b", r"\bmetallurg"),
    "Analytics": (r"\banalytics\b", r"\bdata\s+scien", r"\bmachine\s+learning\b", r"\bml\b", r"\bai\b"),
    "IT/Software": (r"\bsoftware\b", r"\bsde\b", r"\bswe\b", r"\bdeveloper\b", r"\bcoding\b", r"\bdsa\b"),
    "Finance": (r"\bfinance\b", r"\binvestment\s+bank", r"\bib\b", r"\bfintech\b"),
    "Product": (r"\bproduct\s+manage", r"\bapm\b", r"\bpm\s+role"),
    "FMCG": (r"\bfmcg\b", r"\bsupply\s+chain\b"),
}

# Map canonical department keys -> (metadata stems to match, query regexes)
_DEPT_PATTERNS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "metallurg": (("metallurg", "mems", "material"), (r"\bmetallurg\w*\b", r"\bmems\b", r"\bmaterials?\s+science\b")),
    "computer": (("computer", "cse"), (r"\bcse\b", r"\bcomputer\s+science\b", r"\beecs\b")),
    "electrical": (("electrical", "elec", "ee"), (r"\belectrical\b", r"\belec\b", r"\bee\b", r"\beecs\b")),
    "mechanical": (("mechanical", "mech"), (r"\bmechanical\b", r"\bmech\b")),
    "chemical": (("chemical", "chem"), (r"\bchemical\b", r"\bchem\b")),
    "aerospace": (("aerospace", "aero"), (r"\baerospace\b", r"\baero\b")),
    "civil": (("civil",), (r"\bcivil\b",)),
    "physics": (("physics", "ep"), (r"\bengineering\s+physics\b", r"\bphysics\b")),
    "energy": (("energy", "ese"), (r"\benergy\b", r"\bese\b")),
    "ieor": (("ieor",), (r"\bieor\b", r"\boperations\s+research\b")),
    "bioscience": (("bioscience", "bsbe"), (r"\bbioscience\b", r"\bbsbe\b")),
    "economics": (("economics", "econ"), (r"\beconomics\b", r"\becon\b")),
}

_HIGHER_STUDIES_RE = re.compile(
    r"\b(?:postgrad\w*|masters?|ms\b|m\.?s\.?|phd|ph\.?d\.?|grad(?:uate)?\s*(?:school|studies|booklet|admit)|"
    r"higher\s+studies|apping|gre\b|toefl\b|sop\b|statement\s+of\s+purpose|lor\b|letters?\s+of\s+recommendation)\b",
    re.I,
)
_FOREIGN_INTERN_RE = re.compile(
    r"\b(?:university\s+intern\w*|foreign\s+(?:research\s+)?intern\w*|research\s+intern\w*|"
    r"daad|mitacs|charpak|surp|surf|sn\s+bose|epfl|eth\s+zurich)\b",
    re.I,
)

_COUNTRY_ALIASES: dict[str, str] = {
    "usa": "USA", "us": "USA", "america": "USA", "united states": "USA",
    "uk": "England", "england": "England", "britain": "England",
    "germany": "Germany", "german": "Germany",
    "switzerland": "Switzerland", "swiss": "Switzerland",
    "canada": "Canada", "canadian": "Canada",
    "japan": "Japan", "japanese": "Japan",
    "france": "France", "french": "France",
    "singapore": "Singapore",
    "korea": "South Korea", "south korea": "South Korea",
    "india": "India",
}

_COMPANY_ALIASES: dict[str, str] = {
    "amex": "american express",
    "gs": "goldman sachs",
    "bofa": "bank of america",
    "mck": "mckinsey",
    "bcg": "boston consulting",
    "jpm": "jp morgan",
    "hrt": "hudson river trading",
    "pg": "p&g",
    "p&g": "p&g",
}

_GENERIC_WORDS = {
    "core", "data", "tech", "india", "global", "research", "summer", "winter",
    "intern", "internship", "placement", "placements", "program", "programme",
    "university", "institute", "student", "students", "science", "engineering",
    "general", "guide", "booklet", "masters", "phd", "grad", "school", "review",
    "tips", "advice", "prep", "preparation", "process", "resume", "interview",
    "strategy", "visa", "shell", "tower", "jump", "air", "ola",
    # Common English stop-words (prevent false matches from ALL-CAPS titles)
    "for", "the", "and", "are", "was", "were", "can", "all", "new", "one", "two",
    "use", "how", "who", "why", "get", "has", "not", "but", "out", "off", "our",
    "you", "your", "its", "into", "from", "with", "that", "this", "have", "been",
    "will", "more", "most", "some", "such", "only", "also", "than", "then", "about",
    "computational", "experimental", "mathematics", "center", "centre", "national",
    "international", "fellowship", "scholars", "visiting", "undergraduate", "department",
}

# Cache: (row_count, {field_name: {normalized_key: set[raw_values]}})
_meta_vocab_cache: tuple[int, dict[str, dict[str, set[str]]]] | None = None


def _norm(text: str) -> str:
    return " ".join(_TOKEN_RE.findall((text or "").lower()))


def _booklet_vocab() -> dict[str, dict[str, set[str]]]:
    """Scan `careergpt_booklets` metadata once per collection size to index known
    companies, programs, domains, countries, and years."""
    global _meta_vocab_cache
    col = store.get_collection("booklets")
    n = col.count()
    if _meta_vocab_cache is not None and _meta_vocab_cache[0] == n:
        return _meta_vocab_cache[1]

    vocab: dict[str, dict[str, set[str]]] = {
        "company": defaultdict(set),
        "program": defaultdict(set),
        "domain": defaultdict(set),
        "country": defaultdict(set),
        "year": defaultdict(set),
    }
    if n > 0:
        metas = col.get(include=["metadatas"]).get("metadatas") or []
        for m in metas:
            if not m:
                continue
            for field in ("company", "program", "domain", "country", "year"):
                val = str(m.get(field) or "").strip()
                if not val:
                    continue
                nk = _norm(val)
                if nk and nk not in _GENERIC_WORDS:
                    vocab[field][nk].add(val)
                # Also index genuine acronyms for mixed-case programs (e.g. DAAD, MITACS, SURP)
                if field == "program" and not val.isupper():
                    for tok in re.findall(r"\b[A-Z]{3,8}\b", val):
                        tl = tok.lower()
                        if tl not in _GENERIC_WORDS:
                            vocab[field][tl].add(val)

    frozen = {k: dict(v) for k, v in vocab.items()}
    _meta_vocab_cache = (n, frozen)
    return frozen


def extract_booklet_signals(query: str) -> dict:
    """Parse query for structured metadata signals present in `careergpt_booklets`.

    Returns a dict with:
      - hard_filters: list of (name, chroma_where_clause, display_label) ordered
                      most-specific first (company, program, country, year)
      - soft_signals: dict of facet -> set[str] used to boost matching rows in RRF
    """
    q = query or ""
    ql = q.lower()
    qn = _norm(q)
    vocab = _booklet_vocab()

    hard_filters: list[tuple[str, dict, str]] = []
    soft: dict[str, set[str]] = defaultdict(set)

    # 1. Company detection (exact normalized match + known aliases)
    matched_companies: set[str] = set()
    q_for_alias = ql
    for ab, full in _COMPANY_ALIASES.items():
        if re.search(rf"\b{re.escape(ab)}\b", q_for_alias):
            for nk, raws in vocab["company"].items():
                if full in nk or nk in full:
                    matched_companies.update(raws)
    for nk, raws in vocab["company"].items():
        if len(nk) >= 3 and re.search(rf"\b{re.escape(nk)}\b", qn):
            matched_companies.update(raws)
    if matched_companies:
        names = sorted(matched_companies)
        label = min(names, key=lambda s: (len(s), s))
        hard_filters.append(("company", {"company": {"$in": names}}, label))
        soft["company"].update(names)

    # 2. Program detection (skip internship program matches on higher-studies queries)
    is_higher_studies = bool(_HIGHER_STUDIES_RE.search(q))
    is_foreign_intern = bool(_FOREIGN_INTERN_RE.search(q))
    matched_programs: set[str] = set()
    if not is_higher_studies:
        for nk, raws in vocab["program"].items():
            if len(nk) >= 3 and re.search(rf"\b{re.escape(nk)}\b", qn):
                matched_programs.update(raws)
    if matched_programs:
        names = sorted(matched_programs)
        label = min(names, key=lambda s: (len(s), s))
        hard_filters.append(("program", {"program": {"$in": names}}, label))
        soft["program"].update(names)

    # 3. Country detection (skip hard-filter on higher-studies queries so US grad
    #    queries aren't flooded by Univ Intern Booklet US summer programs)
    matched_countries: set[str] = set()
    for alias, canon in _COUNTRY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", ql):
            for nk, raws in vocab["country"].items():
                if _norm(canon) == nk or alias == nk:
                    matched_countries.update(raws)
    if matched_countries:
        names = sorted(matched_countries)
        if not is_higher_studies:
            hard_filters.append(("country", {"country": {"$in": names}}, ", ".join(names)))
        soft["country"].update(names)

    # 4. Year detection
    years = sorted(set(_YEAR_RE.findall(ql)))
    matched_years: set[str] = set()
    for y in years:
        for nk, raws in vocab["year"].items():
            if y in nk or nk in y:
                matched_years.update(raws)
    if matched_years:
        names = sorted(matched_years)
        hard_filters.append(("year", {"year": {"$in": names}}, ", ".join(names)))
        soft["year"].update(names)

    # 5. High-level intent detection (prevents corporate jobs drowning out higher-studies queries)
    if is_higher_studies:
        soft["intent"].add("higher_studies")
    if is_foreign_intern:
        soft["intent"].add("foreign_intern")

    # 6. Domain detection (soft signal — skip corporate domain boost on higher-studies queries)
    if not is_higher_studies:
        for dom, pats in _DOMAIN_PATTERNS.items():
            if any(re.search(p, ql) for p in pats):
                soft["domain"].add(dom.lower())

    # 7. Department / branch detection (multi-stem so 'metallurgy' matches both 'Metallurgical' and 'MEMS')
    for _key, (stems, pats) in _DEPT_PATTERNS.items():
        if any(re.search(p, ql) for p in pats):
            soft["department"].update(stems)

    # 8. Internship vs Placement type (soft signal)
    is_intern = bool(re.search(r"\bintern(?:ship)?s?\b", ql))
    is_place = bool(re.search(r"\bplacements?\b|\bplaced\b|\bfull[- ]time\b", ql))
    if is_intern != is_place:
        soft["resource_type"].add("internship" if is_intern else "placement")

    return {"hard_filters": hard_filters, "soft_signals": dict(soft)}


def _and_clause(clauses: list[dict]) -> dict | None:
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _metadata_match_score(meta: dict, soft_signals: dict[str, set[str]]) -> int:
    """Count how many detected metadata facets match a chunk's metadata."""
    if not soft_signals or not meta:
        return 0
    hits = 0
    if "company" in soft_signals and str(meta.get("company") or "") in soft_signals["company"]:
        hits += 2
    if "program" in soft_signals and str(meta.get("program") or "") in soft_signals["program"]:
        hits += 2
    if "country" in soft_signals and str(meta.get("country") or "") in soft_signals["country"]:
        hits += 1
    if "year" in soft_signals and str(meta.get("year") or "") in soft_signals["year"]:
        hits += 1
    if "domain" in soft_signals:
        dom = str(meta.get("domain") or "").lower()
        if any(d in dom for d in soft_signals["domain"]):
            hits += 1
    if "intent" in soft_signals:
        st = str(meta.get("source_type") or "").lower()
        sd = str(meta.get("source_doc") or "").lower()
        if "higher_studies" in soft_signals["intent"] and (st == "grad_booklet" or sd == "apping_guide"):
            hits += 2
        if "foreign_intern" in soft_signals["intent"] and (st == "univ_intern_booklet" or sd == "univ_intern_booklet"):
            hits += 2
    if "department" in soft_signals:
        dept = (str(meta.get("department") or "") + " " + str(meta.get("branch") or "")).lower()
        if any(re.search(rf"\b{re.escape(stem)}", dept) for stem in soft_signals["department"]):
            hits += 1
    if "resource_type" in soft_signals:
        rt = str(meta.get("resource_type") or "").lower()
        if rt in soft_signals["resource_type"]:
            hits += 1
    return hits


@lru_cache(maxsize=1)
def _get_reranker(model_name: str):
    """Lazy-load CrossEncoder; returns None on failure so retrieval degrades gracefully."""
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(model_name, device=EMBED_DEVICE)
    except Exception as exc:
        log.warning("Booklets CrossEncoder '%s' unavailable (%s); falling back to RRF order.",
                    model_name, exc)
        return None


def _rerank_rows(query: str, rows: list[dict], k: int,
                 reranker=None) -> list[dict]:
    """Rerank top BOOKLETS_RERANK_DEPTH candidates jointly with a Cross-Encoder."""
    if not rows or len(rows) <= 1 or not BOOKLETS_RERANK_ENABLED:
        return rows[:k]
    model = reranker if reranker is not None else _get_reranker(BOOKLETS_RERANK_MODEL)
    if model is None:
        return rows[:k]
    depth = min(max(k, BOOKLETS_RERANK_DEPTH), len(rows))
    head = rows[:depth]
    pairs = [(query, r["document"]) for r in head]
    scores = model.predict(pairs)
    rescored = []
    for row, sc in zip(head, scores):
        copy = dict(row)
        copy["rerank_score"] = float(sc)
        rescored.append(copy)
    rescored.sort(key=lambda r: r["rerank_score"], reverse=True)
    return rescored[:k]


def _fetch_by_ids(col, ids: list[str]) -> dict[str, dict]:
    """Fetch Chroma rows by ID for BM25-only hits not in the vector top-N."""
    if not ids:
        return {}
    got = col.get(ids=ids, include=["documents", "metadatas"])
    out: dict[str, dict] = {}
    for cid, doc, meta in zip(got.get("ids") or [],
                              got.get("documents") or [],
                              got.get("metadatas") or []):
        if not doc:
            continue
        out[cid] = {"id": cid, "document": doc, "metadata": meta or {}, "similarity": 0.0}
    return out


def search_booklets_rows(
    query: str,
    k: int | None = None,
    *,
    reranker=None,
) -> tuple[list[dict], list[tuple[str, str]], list[tuple[str, str]]]:
    """Tri-hybrid retrieval (Semantic ∪ BM25 + Metadata) + Cross-Encoder reranking.

    Returns (rows, applied_filters, dropped_filters).
    """
    col = store.get_collection("booklets")
    n = col.count()
    if n == 0:
        return [], [], []

    target_k = k if k is not None else store.resolve_k("booklets", query)
    pool_k = min(max(BOOKLETS_POOL_K, target_k * 3), n)

    signals = extract_booklet_signals(query) if METADATA_FILTERS_ENABLED else {
        "hard_filters": [], "soft_signals": {}
    }
    hard_filters = signals["hard_filters"]
    soft_signals = signals["soft_signals"]

    # 1. Semantic channel: always run unfiltered vector search so recall never
    #    drops below baseline, plus run filtered vector search when high-precision
    #    metadata facets (company/program/country/year) are detected.
    applied: list[tuple[str, str]] = []
    dropped: list[tuple[str, str]] = []
    filtered_rows: list[dict] = []
    need = min(FILTER_MIN_ROWS, target_k)

    if hard_filters:
        for n_kept in range(len(hard_filters), 0, -1):
            where = _and_clause([c for _, c, _ in hard_filters[:n_kept]])
            cand = store._vector_rows(
                col.query(query_texts=[query], n_results=min(pool_k, n), where=where)
            )
            if len(cand) >= need:
                filtered_rows = cand
                applied = [(a, l) for a, _, l in hard_filters[:n_kept]]
                dropped = [(a, l) for a, _, l in hard_filters[n_kept:]]
                break
        if not filtered_rows:
            dropped = [(a, l) for a, _, l in hard_filters]

    # Only `company` is an exclusive filter (matching blogs/resumes company mode);
    # `program`, `country`, and `year` are additive (unioned with unfiltered vector)
    # so spelling variants like "MS in CS" vs "MS in Computer Science" never drop recall.
    has_company_filter = any(name == "company" for name, _ in applied)
    if filtered_rows and has_company_filter:
        vrows = filtered_rows
    else:
        unfiltered_vrows = store._vector_rows(
            col.query(query_texts=[query], n_results=min(pool_k, n))
        )
        if filtered_rows:
            seen_v = {r["id"] for r in filtered_rows}
            vrows = filtered_rows + [r for r in unfiltered_vrows if r["id"] not in seen_v]
        else:
            vrows = unfiltered_vrows

    rows_by_id: dict[str, dict] = {r["id"]: r for r in vrows}
    vec_ids = [r["id"] for r in vrows]

    # 2. Unconstrained BM25 keyword channel (rescues exact terms vector missed)
    bm25_ids: list[str] = []
    try:
        allowed_ids = set(vec_ids) if (filtered_rows and has_company_filter) else None
        bm25_ids = store._bm25_ranks("booklets", query, limit=pool_k, allowed=allowed_ids)
    except RuntimeError as exc:
        log.warning("BM25 unavailable for booklets (%s); continuing without keyword channel.", exc)

    missing_ids = [cid for cid in bm25_ids if cid not in rows_by_id]
    if missing_ids:
        rows_by_id.update(_fetch_by_ids(col, missing_ids))
    # Keep only BM25 ids that resolved to non-empty documents
    bm25_ids = [cid for cid in bm25_ids if cid in rows_by_id]

    # 3. Soft metadata channel over the union pool
    # For branch-specific higher-studies queries (e.g. "metallurgy students going to top 15 QS"),
    # inject matching grad_booklet overview chunks additively so lexical terms like "QS ranking"
    # cannot crowd out the department's actual admits.
    dept_overview_ids: list[str] = []
    if "higher_studies" in soft_signals.get("intent", set()) and "department" in soft_signals:
        try:
            got_grad = col.get(
                where={"$and": [{"source_type": "grad_booklet"}, {"section": "overview"}]},
                include=["documents", "metadatas"],
            )
            stems = soft_signals["department"]
            best_by_student: dict[str, tuple[str, str, dict, str]] = {}
            for cid, doc, meta in zip(
                got_grad.get("ids") or [],
                got_grad.get("documents") or [],
                got_grad.get("metadatas") or [],
            ):
                if not doc:
                    continue
                m = meta or {}
                dept_txt = (str(m.get("department") or "") + " " + str(m.get("branch") or "")).lower()
                if any(re.search(rf"\b{re.escape(st)}", dept_txt) for st in stems):
                    student_key = str(m.get("name") or cid).strip().lower()
                    yr = str(m.get("year") or "")
                    prev = best_by_student.get(student_key)
                    if prev is None or yr > prev[0]:
                        best_by_student[student_key] = (yr, cid, m, doc)
            for _yr, cid, m, doc in best_by_student.values():
                dept_overview_ids.append(cid)
                if cid not in rows_by_id:
                    rows_by_id[cid] = {
                        "id": cid, "document": doc, "metadata": m, "similarity": 0.0,
                    }
        except Exception as exc:
            log.debug("Grad overview lookup skipped: %s", exc)

    meta_scored = [
        (cid, _metadata_match_score(row["metadata"], soft_signals))
        for cid, row in rows_by_id.items()
    ]
    meta_ids = [
        cid for cid, sc in sorted(meta_scored, key=lambda x: -x[1]) if sc > 0
    ]
    if dept_overview_ids:
        dept_set = set(dept_overview_ids)
        meta_ids = dept_overview_ids + [cid for cid in meta_ids if cid not in dept_set]

    # Fuse Semantic + BM25 + Metadata via weighted RRF
    channels = [vec_ids]
    weights = [_W_VEC]
    if bm25_ids:
        channels.append(bm25_ids)
        weights.append(_W_BM25)
    if meta_ids:
        channels.append(meta_ids)
        weights.append(_W_META)

    fusion_depth = min(max(BOOKLETS_RERANK_DEPTH, target_k), len(rows_by_id))
    fused_ids = store._rrf(channels, weights, k=fusion_depth)
    if dept_overview_ids:
        fused_set = set(fused_ids)
        extra_dept = [cid for cid in dept_overview_ids if cid not in fused_set]
        if extra_dept:
            keep_n = max(target_k, fusion_depth - len(extra_dept))
            fused_ids = fused_ids[:keep_n] + extra_dept
    fused_rows = [rows_by_id[cid] for cid in fused_ids if cid in rows_by_id]

    # 4. Cross-Encoder reranking over top fused candidates
    if dept_overview_ids:
        # Rerank the full candidate list including all matched department overviews,
        # then rank unique matched-department admits first so a general Cross-Encoder
        # does not crowd them out when terms like "QS ranking" appear.
        reranked = _rerank_rows(query, fused_rows, k=len(fused_rows), reranker=reranker)
        dept_set = set(dept_overview_ids)
        reranked.sort(
            key=lambda r: (
                1 if r["id"] in dept_set else 0,
                r.get("rerank_score", r.get("similarity", 0.0)),
            ),
            reverse=True,
        )
        final_rows = reranked[:target_k]
    else:
        final_rows = _rerank_rows(query, fused_rows, k=target_k, reranker=reranker)
    return final_rows, applied, dropped


def search_booklets(query: str, k: int | None = None) -> str:
    """Formatted tool output for `search_career_booklets`."""
    if store.get_collection("booklets").count() == 0:
        return "No results: the 'booklets' collection is empty (data not indexed yet)."

    rows, applied, dropped = search_booklets_rows(query, k=k)
    if not rows:
        return "No relevant passages found in 'booklets'."

    note_parts = []
    filter_note = store._query_filter_note("booklets", applied, dropped)
    if filter_note:
        note_parts.append(filter_note)
    if "rerank_score" in rows[0] and rows[0]["rerank_score"] < -1.5:
        note_parts.append(
            "LOW CONFIDENCE: the top retrieved booklet passages scored poorly against this "
            "query and may not answer it. Do not invent facts; state clearly if the booklets "
            "do not cover this topic."
        )
    note = " ".join(note_parts)
    blocks = []
    for i, r in enumerate(rows, 1):
        m = r["metadata"]
        tags = []
        for field in ("company", "program", "domain", "department", "branch", "year", "section"):
            if m.get(field):
                tags.append(f"{field}={m[field]}")
        tag_str = (" " + " ".join(tags)) if tags else ""
        rerank_str = f" rerank={r['rerank_score']:.2f}" if "rerank_score" in r else ""
        # Keep `similarity=` immediately after `source=` so middleware._SOURCE_RE parses
        # the clean source label without triggering a false grounding_fix regeneration.
        blocks.append(
            f"[{i}] source={m.get('source', 'unknown')} similarity={r['similarity']:.2f}"
            f"{rerank_str}{tag_str}\n{r['document']}"
        )
    body = "\n\n".join(blocks)
    return f"{note}\n\n{body}" if note else body
