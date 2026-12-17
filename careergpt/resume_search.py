"""Resume-only retrieval: metadata filters, fallback, grouping by resume, alias expansion.

Only the `resumes` collection uses this module. Blogs, booklets and policies keep
going through store.search_rows() exactly as before.

Why it exists: the resume chunk TEXT never says which company recruited the
student, which domain folder the resume came from, or whether it was an
internship or a placement. Those live only in metadata (recruitment_company,
repository_domain, recruitment_type, ...). Plain similarity search cannot see
them, so "projects of students who got American Express" returned random
analytics projects. This module turns those questions into a Chroma `where`
filter, then ranks inside the filtered set.

Flow of search_resume_rows():
  1. Resolve filters. Explicit tool arguments (filled by Gemini) win; anything
     not given is detected from the query text (company names and short forms,
     one domain word, one section word) when RESUME_AUTO_FILTERS=1.
  2. Company names go through the alias table (careergpt/data/resume_aliases.json):
     "Amex", "AEIPL", "American express" all become the canonical American
     Express, which is then mapped back to EVERY raw recruitment_company
     spelling present in the collection ($in filter). Misspellings fall back
     to a fuzzy match (difflib) against canonical names and raw labels.
  3. Count the rows matching the filter. If the set is small (<= k) all of it
     is returned; otherwise the best RESUME_POOL_K rows are ranked (vector, then
     the existing BM25 reorder when HYBRID_ENABLED) and grouped by resume_id so
     one resume cannot fill the whole answer (RESUME_MAX_PER_RESUME chunks each).
  4. If fewer than k rows came back, filters are relaxed one at a time, least
     important first (year_of_internship, cycle, department, recruitment type,
     domain, entry type, company last), and the extra rows are marked as
     broader matches.
  5. Short forms in the query that the resume text spells out (MI -> Mood
     Indigo, KVPY, WnCC, ...) are added to the query text before embedding.

Set RESUME_SMART_ENABLED=0 to fall back to the old plain search for resumes.
"""
from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

from . import store
from .config import (HYBRID_ENABLED, RESUME_ALIASES_PATH, RESUME_AUTO_FILTERS,
                     RESUME_MAX_PER_RESUME, RESUME_POOL_K, top_k_for)

KEY = "resumes"

# --------------------------------------------------------------------------- #
# vocabularies (values as stored in the v1.3 / v1.4 resume metadata)
# --------------------------------------------------------------------------- #

# Friendly name shown to the model -> repository_domain value in the data.
DOMAINS = {
    "Software": "Software", "Core": "Core", "Consulting": "Consult",
    "Analytics": "Analytics", "Quant": "Quant", "Finance": "Finance",
    "Product Management": "Product Management", "FMCG": "FMCG",
    "Supply Chain": "FMCG- Supply Chain", "Design": "Design", "ML-AI": "ML-AI",
    "Strategy": "Strategy",
}
ENTRY_TYPES = ("project", "por", "professional", "research", "skills", "achievement",
               "extracurricular", "course", "certification", "publication",
               "hackathon", "international_exposure", "other")
RECRUITMENT_TYPES = ("internship", "placement")
CYCLES = ("2024-25", "2025-26", "2026-27")

# Words in a query that name one domain. Only used when exactly one domain is found.
_DOMAIN_WORDS = [
    (r"\bquant(?:s|itative)?\b", "Quant"),
    (r"\bconsult(?:ing|ancy|ant|ants)?\b", "Consult"),
    (r"\bsoftware\b|\bsde\b|\bswe\b", "Software"),
    (r"\banalytics\b|\bdata analy(?:st|sts|tics)\b", "Analytics"),
    (r"\bfinance\b|\bfinancial\b|\binvestment bank", "Finance"),
    (r"\bproduct manage(?:r|rs|ment)\b|\bproduct roles?\b", "Product Management"),
    (r"\bsupply chain\b", "FMCG- Supply Chain"),
    (r"\bfmcg\b", "FMCG"),
    (r"\bcore\b", "Core"),
    (r"\bdesign roles?\b|\bdesigners?\b", "Design"),
    (r"\bml[- /]ai\b|\bmachine learning roles?\b", "ML-AI"),
]
# Words that name one resume section. Only used when exactly one is found.
_ENTRY_WORDS = [
    (r"\bprojects?\b", "project"),
    (r"\bpors?\b|\bpositions? of responsibilit", "por"),
    (r"\bwork experience\b|\binternship experience\b|\bprior internships?\b|"
     r"\b(?:previous|past|earlier) internships?\b|\binternships?\b[^.?]*\bdone before\b|"
     r"\binternships? (?:appear|listed|shown?|show up|on (?:their |the )?resumes?)\b", "professional"),
    (r"\bresearch\b", "research"),
    (r"\bskills?\b", "skills"),
    (r"\bachievements?\b|\bawards?\b", "achievement"),
    (r"\bextra[- ]?curricular", "extracurricular"),
    (r"\bcourses?\b|\bcoursework\b", "course"),
    (r"\bcertifications?\b|\bcertificates?\b", "certification"),
    (r"\bpublications?\b|\bpapers?\b", "publication"),
    (r"\bhackathons?\b", "hackathon"),
    (r"\binternational exposure\b|\bexchange programs?\b", "international_exposure"),
]
# Department short forms students type -> words of the stored department name.
_DEPT_ALIASES = {
    "cse": "computer science", "cs": "computer science", "ee": "electrical",
    "me": "mechanical", "mech": "mechanical", "che": "chemical", "chem": "chemical",
    "mems": "metallurgical", "meta": "metallurgical", "ep": "engineering physics",
    "civil": "civil", "ce": "civil", "aero": "aerospace", "ae": "aerospace",
    "eco": "economics", "econ": "economics", "ese": "energy", "energy": "energy",
    "env": "environmental", "idc": "industrial design", "ieor": "industrial engineering",
    "bsbe": "biosciences", "bio": "biosciences", "maths": "mathematics", "math": "mathematics",
}
# Single-word company names that are also ordinary words; they are only matched
# through the explicit `company` argument, never from free query text.
_AMBIGUOUS_COMPANY_WORDS = {"strategy", "shell", "visa", "apple", "turing", "nation",
                            "pattern", "first", "finance", "citi", "ola"}
# Relaxation order: dropped first ... dropped last.
_RELAX_ORDER = ("year_of_internship", "recruitment_cycle", "department",
                "recruitment_type", "domain", "entry_type", "company")


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


# --------------------------------------------------------------------------- #
# alias table
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def aliases() -> dict:
    p = Path(RESUME_ALIASES_PATH)
    if not p.exists():
        return {"companies": {}, "company_aliases": {}, "term_aliases": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def _alias_hit(alias: str, text: str) -> bool:
    """Whole-word match. Aliases of 1-2 letters (MI, TA, MS, TI, GS) only match
    when typed in capitals, so 'mi' or 'ms' in ordinary words never fire."""
    flags = 0 if len(alias) <= 2 else re.IGNORECASE
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", text, flags) is not None


def expand_terms(query: str) -> tuple[str, list[str]]:
    """Query with the full names of any short forms it contains appended, and
    the list of 'SHORT = Full name' notes (empty when nothing fired)."""
    fired = []
    for short, full in aliases().get("term_aliases", {}).items():
        if _alias_hit(short, query) and full.lower() not in query.lower():
            fired.append((short, full))
    if not fired:
        return query, []
    extra = "; ".join(full for _, full in fired)
    return f"{query} ({extra})", [f"{s} = {f}" for s, f in fired]


# --------------------------------------------------------------------------- #
# what is actually in the collection (cached by row count)
# --------------------------------------------------------------------------- #

_meta_cache: dict = {}


def _collection_values() -> dict:
    col = store.get_collection(KEY)
    n = col.count()
    if _meta_cache.get("n") == n:
        return _meta_cache["vals"]
    metas = col.get(include=["metadatas"])["metadatas"] if n else []
    companies = sorted({m.get("recruitment_company") for m in metas
                        if m and m.get("recruitment_company")})
    depts = sorted({m.get("student_department") for m in metas
                    if m and m.get("student_department")})
    vals = {"companies": companies, "departments": depts}
    _meta_cache.update(n=n, vals=vals)
    return vals


def _canonical_index() -> tuple[dict, dict]:
    """(canonical -> raw labels present in the collection, lookup key -> canonicals).

    A raw label that the alias table does not know becomes its own canonical,
    so a company added after the table was written still works."""
    table = aliases().get("companies", {})
    label_to_canon: dict[str, set] = {}
    for canon, labels in table.items():
        for lab in labels:
            label_to_canon.setdefault(_key(lab), set()).add(canon)
    groups: dict[str, set] = {}
    for raw in _collection_values()["companies"]:
        canons = label_to_canon.get(_key(raw)) or {raw}
        for c in canons:
            groups.setdefault(c, set()).add(raw)
    lookup: dict[str, set] = {}
    for canon, raws in groups.items():
        lookup.setdefault(_key(canon), set()).add(canon)
        # canonical without a trailing "(ABBR)", e.g. "Bharat Petroleum (BPCL)"
        lookup.setdefault(_key(re.sub(r"\s*\(.*?\)\s*$", "", canon)), set()).add(canon)
        for raw in raws:
            lookup.setdefault(_key(raw), set()).add(canon)
    for alias, canons in aliases().get("company_aliases", {}).items():
        present = {c for c in canons if c in groups}
        if present:
            lookup.setdefault(_key(alias), set()).update(present)
    lookup.pop("", None)
    return groups, lookup


def resolve_company(name: str) -> tuple[list[str], list[str], str]:
    """Company text -> (canonical names, raw labels to filter on, how it matched).

    Order: alias / canonical / raw label exact match; a name that is the start
    of a canonical name ("Goldman" -> Goldman Sachs); then a fuzzy match for
    misspellings ("Qaud Eye" -> Quadeye). Returns ([], [], "") when nothing is
    close enough, so the caller can say so instead of filtering on a guess."""
    groups, lookup = _canonical_index()
    k = _key(name)
    if not k:
        return [], [], ""
    for alias in aliases().get("company_aliases", {}):
        if len(alias) <= 2 and _key(alias) == k and name.strip() != alias:
            return [], [], ""          # 'ms' / 'ti' typed in lower case: too ambiguous
    canons = lookup.get(k)
    how = "exact"
    if not canons and len(k) >= 4:
        canons = {c for lk, cs in lookup.items() if lk.startswith(k) for c in cs}
        how = "prefix"
    if not canons and len(k) >= 4:
        best = difflib.get_close_matches(k, [lk for lk in lookup if len(lk) >= 4], n=1, cutoff=0.82)
        canons = lookup[best[0]] if best else set()
        how = "fuzzy"
    if not canons:
        return [], [], ""
    raws = sorted({r for c in canons for r in groups.get(c, ())})
    return sorted(canons), raws, how


def detect_company(query: str) -> str | None:
    """A company named in free query text, or None.

    Exact matches only (alias, canonical name or raw label, 1-4 word spans,
    longest first) plus a strict fuzzy match on spans of 6+ letters. Ordinary
    words that are also company names (Strategy&, Shell, Visa ...) are skipped."""
    _, lookup = _canonical_index()
    words = re.findall(r"[A-Za-z0-9&.'_-]+", query)
    for span in range(4, 0, -1):
        for i in range(len(words) - span + 1):
            text = " ".join(words[i:i + span]).strip(".'")
            k = _key(text)
            if not k or (span == 1 and k in _AMBIGUOUS_COMPANY_WORDS):
                continue
            if len(k) <= 2:
                if text in aliases().get("company_aliases", {}):
                    return text
                continue
            if k in lookup:
                return text
    for span in (3, 2, 1):
        for i in range(len(words) - span + 1):
            text = " ".join(words[i:i + span])
            k = _key(text)
            if len(k) < 6 or (span == 1 and not text[:1].isupper()):
                continue
            if difflib.get_close_matches(k, [lk for lk in lookup if len(lk) >= 6], n=1, cutoff=0.9):
                return text
    return None


def resolve_department(name: str) -> list[str]:
    depts = _collection_values()["departments"]
    n = (name or "").strip().lower()
    if not n:
        return []
    n = _DEPT_ALIASES.get(_key(n), n)
    hits = [d for d in depts if n in d.lower()]
    if not hits:
        best = difflib.get_close_matches(n, [d.lower() for d in depts], n=1, cutoff=0.6)
        hits = [d for d in depts if best and d.lower() == best[0]]
    return hits


def _single(patterns, query: str):
    found = {val for rx, val in patterns if re.search(rx, query, re.IGNORECASE)}
    return found.pop() if len(found) == 1 else None


# --------------------------------------------------------------------------- #
# filters
# --------------------------------------------------------------------------- #

def build_filters(query: str, company: str = "", recruitment_type: str = "any",
                  recruitment_cycle: str = "any", department: str = "",
                  entry_type: str = "any", domain: str = "any",
                  year_of_internship: int = 0, auto: bool | None = None):
    """-> (ordered dict name -> (chroma clause, label shown to the model), notes)."""
    auto = RESUME_AUTO_FILTERS if auto is None else auto
    f: dict[str, tuple[dict, str]] = {}
    notes: list[str] = []

    if not company and auto:
        company = detect_company(query) or ""
    if company:
        canons, raws, how = resolve_company(company)
        if raws:
            f["company"] = ({"recruitment_company": {"$in": raws}},
                            f"company={', '.join(canons)}"
                            + (f" (matched '{company}' {how})" if how != "exact" else ""))
        else:
            notes.append(f"Company '{company}' is not in the resume repository; "
                         f"searched without a company filter.")
    if recruitment_type in RECRUITMENT_TYPES:
        f["recruitment_type"] = ({"recruitment_type": recruitment_type},
                                 f"recruitment_type={recruitment_type}")
    if recruitment_cycle in CYCLES:
        f["recruitment_cycle"] = ({"recruitment_cycle": recruitment_cycle},
                                  f"cycle={recruitment_cycle}")
    if department:
        depts = resolve_department(department)
        if depts:
            f["department"] = ({"student_department": {"$in": depts}},
                               f"department={', '.join(depts)}")
        else:
            notes.append(f"Department '{department}' not recognised; ignored.")
    if entry_type == "any" and auto:
        entry_type = _single(_ENTRY_WORDS, query) or "any"
    if entry_type in ENTRY_TYPES:
        f["entry_type"] = ({"entry_type": entry_type}, f"section={entry_type}")
    raw_domain = DOMAINS.get(domain) or (domain if domain in DOMAINS.values() else None)
    if not raw_domain and domain == "any" and auto:
        raw_domain = _single(_DOMAIN_WORDS, query)
    if raw_domain:
        f["domain"] = ({"repository_domain": raw_domain}, f"domain={raw_domain}")
    if year_of_internship and 1 <= int(year_of_internship) <= 5:
        f["year_of_internship"] = ({"year_of_internship": int(year_of_internship)},
                                   f"internship in year {int(year_of_internship)} of study")
    # keep relaxation order: least important first
    ordered = {k: f[k] for k in _RELAX_ORDER if k in f}
    return ordered, notes


def _where(filters: dict) -> dict | None:
    clauses = [c for c, _ in filters.values()]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


# --------------------------------------------------------------------------- #
# ranking
# --------------------------------------------------------------------------- #

def _rank(query: str, where: dict | None, n_match: int, pool: int) -> list[dict]:
    col = store.get_collection(KEY)
    n = min(pool, n_match)
    if n <= 0:
        return []
    rows = store._vector_rows(col.query(query_texts=[query], n_results=n, where=where))
    if HYBRID_ENABLED and rows:
        ids = [r["id"] for r in rows]
        kw = store._bm25_ranks(KEY, query, len(ids), allowed=set(ids))
        order = store._rrf([ids, kw], [store._RRF_W_VEC, store._RRF_W_BM25], k=len(ids))
        pos = {r["id"]: r for r in rows}
        rows = [pos[i] for i in order if i in pos]
    return rows


def _group(rows: list[dict], k: int, per_resume: int, taken: set) -> list[dict]:
    """Best rows first, at most `per_resume` per resume_id, skipping ids in `taken`."""
    out, count = [], {}
    for r in rows:
        if r["id"] in taken:
            continue
        rid = r["metadata"].get("resume_id") or r["id"]
        if count.get(rid, 0) >= per_resume:
            continue
        count[rid] = count.get(rid, 0) + 1
        out.append(r)
        if len(out) >= k:
            break
    return out


def search_resume_rows(query: str, k: int | None = None, where: dict | None = None,
                       **filter_args) -> list[dict]:
    """Rows for the resume tool and for eval: {id, document, metadata, similarity}.

    Each row also carries `match`: "filtered" (meets every filter) or the
    label of the broader search it came from after relaxing filters."""
    return search_resume(query, k=k, where=where, **filter_args)["rows"]


def search_resume(query: str, k: int | None = None, where: dict | None = None,
                  **filter_args) -> dict:
    k = k or top_k_for(KEY)
    col = store.get_collection(KEY)
    if col.count() == 0:
        return {"rows": [], "filters": {}, "notes": [], "expanded": []}
    text, expanded = expand_terms(query)
    filters, notes = build_filters(query, **filter_args)
    if where:   # caller-supplied raw clause (kept for API compatibility)
        filters = {"raw": (where, "custom filter"), **filters}
    company = filters.get("company")
    if company:  # the company name is not in chunk text; adding it helps the
        # keyword channel on 'professional' entries whose Header names it
        text = f"{text} {company[1].split('=', 1)[1].split(' (matched')[0]}"

    rows: list[dict] = []
    taken: set = set()
    active = dict(filters)
    first = True
    while True:
        w = _where(active)
        n_match = len(col.get(where=w, include=[])["ids"]) if w else col.count()
        if n_match:
            if n_match <= k:
                ranked = _rank(text, w, n_match, n_match)       # small set: all of it
                new = [r for r in ranked if r["id"] not in taken][: k - len(rows)]
            else:
                ranked = _rank(text, w, n_match, max(RESUME_POOL_K, k))
                new = _group(ranked, k - len(rows), RESUME_MAX_PER_RESUME, taken)
                if len(new) < k - len(rows):   # grouping too strict for this pool
                    new += _group(ranked, k - len(rows) - len(new), 10**6,
                                  taken | {r["id"] for r in new})
            kept = ", ".join(lab for key, (_, lab) in filters.items() if key in active)
            label = "filtered" if first else (f"broader match, kept {kept}" if kept
                                              else "broader match, no filter")
            for r in new:
                r["match"] = label
                taken.add(r["id"])
            rows += new
        if len(rows) >= k or not active:
            break
        # relax the least important remaining filter
        drop = next(key for key in ("raw", *_RELAX_ORDER) if key in active)
        notes.append(f"Only {len(rows)} passage(s) matched every filter; relaxed {active[drop][1]}.")
        active.pop(drop)
        first = False
    return {"rows": rows[:k], "filters": filters, "notes": notes, "expanded": expanded}


# --------------------------------------------------------------------------- #
# formatting for the model
# --------------------------------------------------------------------------- #

def _labels(m: dict) -> str:
    parts = [m.get("recruitment_type"), m.get("recruitment_cycle"),
             m.get("repository_domain"), m.get("recruitment_company"),
             m.get("student_department"), m.get("degree")]
    return " | ".join(str(p) for p in parts if p)


def format_resume_results(res: dict) -> str:
    rows = res["rows"]
    head = []
    if res["filters"]:
        shown = sorted(res["filters"].items(), key=lambda kv: -_RELAX_ORDER.index(kv[0])
                       if kv[0] in _RELAX_ORDER else 1)
        head.append("Filters: " + "; ".join(lab for _, (_, lab) in shown))
    if res["expanded"]:
        head.append("Short forms read as: " + "; ".join(res["expanded"]))
    head += res["notes"]
    if not rows:
        return "\n".join(head + ["No relevant passages found in 'resumes'."])
    # group the output by resume so the model sees whole students, not loose chunks
    order, by_resume = [], {}
    for r in rows:
        rid = r["metadata"].get("resume_id") or r["id"]
        if rid not in by_resume:
            order.append(rid)
            by_resume[rid] = []
        by_resume[rid].append(r)
    out, i = [], 0
    for n, rid in enumerate(order, 1):
        first = by_resume[rid][0]
        tag = "" if first.get("match", "filtered") == "filtered" else f" [{first['match']}]"
        out.append(f"=== Resume {n}: {_labels(first['metadata'])}{tag}")
        for r in by_resume[rid]:
            i += 1
            out.append(f"[{i}] source={r['metadata'].get('source', 'unknown')} "
                       f"similarity={r['similarity']:.2f}\n{r['document']}")
    return "\n".join(head) + ("\n\n" if head else "") + "\n\n".join(out)


def search_resumes(query: str, **filter_args) -> str:
    """Tool entry point: formatted text for the model."""
    if store.get_collection(KEY).count() == 0:
        return "No results: the 'resumes' collection is empty (data not indexed yet)."
    return format_resume_results(search_resume(query, **filter_args))
