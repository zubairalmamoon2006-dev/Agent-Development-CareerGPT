"""Internship postings tool (2026-27 season): self-contained on purpose.

Nothing in store.py knows about this module. It only uses store's generic search
(search_rows) and collection access, and keeps its own company names,
abbreviations and filter, so changing it cannot change blog, resume, policy or
booklet results.
"""
import re
from functools import lru_cache

from .config import (FILTER_MIN_ROWS, INTERN_MAX_JOBS, INTERN_MAX_JOBS_COMPANY,
                     INTERN_POOL_K, METADATA_FILTERS_ENABLED)
from .store import _TOKEN, _query_filter_note, get_collection, search_rows

# --------------------------------------------------------------------------- #
# internship postings (collection "internship_companies", 2026-27 season).
# One posting (doc_key "intern:2026:autumn:COMPANY:ROLE") is stored as 2-12
# section chunks: overview, eligibility_selection, description (1/n ..),
# additional_info; plus one company_info chunk per company (doc_key
# "company:COMPANY_KEY") from the company PDFs. Every chunk starts with the
# same one-line "[Company | Role | location | stipend | CPI | apply by]" header.
#
# A plain top-k returns scattered pieces of several postings, often without the
# eligibility chunk that answers "can I apply", and repeats the header per piece.
# search_internships() searches the section chunks (store.search_rows, with
# this module's own company filter), groups the hits by posting, adds each posting's overview +
# eligibility_selection with one metadata get (no extra embedding), and prints
# one block per posting with the header once.
# --------------------------------------------------------------------------- #

INTERN_KEY = "internship_companies"
_SECTION_ORDER = {"company_info": 0, "overview": 1, "eligibility_selection": 2,
                  "description": 3, "additional_info": 4}
_ALWAYS_SECTIONS = ["overview", "eligibility_selection"]
# Student abbreviations, spelled out before matching and searching.
_INTERN_ALIASES = {"amex": "American Express", "gs": "Goldman Sachs", "mck": "McKinsey",
                   "bcg": "Boston Consulting Group", "hrt": "Hudson River Trading",
                   "hul": "Hindustan Unilever", "qrt": "Qube Research & Technologies"}
# Company names that are also ordinary words: matched only when written with
# their capital letters ("Visa", "IDeaS"), never inside "visa process".
_INTERN_WORD_NAMES = {"strategy and", "ideas", "toast", "visa", "navi", "axd", "glean", "postman",
                      "growth source", "willings", "citi", "ey", "itc", "slb"}
# First words that do not name a firm on their own ("American" Express, "Flow" Traders).
_INTERN_WEAK_FIRST = {"strategy", "american", "british", "dynamic", "flow", "futures", "growth",
                      "money", "pocket", "peak", "the", "tech", "neo", "media", "wealthy",
                      "pinpoint", "da", "texas", "boston", "hindustan", "axis",
                      "hudson", "morgan", "transunion", "metlife", "nomura", "baring",
                      "tata", "jsw", "icici", "idfc", "samsung", "piramal"}
_INTERN_NOISE = re.compile(
    r"\[.*?\]|\(.*?\)|\b(private|pvt|limited|ltd|llp|llc|inc|india|co|b\.?v|pte|sg|"
    r"services|solutions|group|company)\b\.?", re.IGNORECASE)


def _norm_words(s: str) -> str:
    return " ".join(_TOKEN.findall((s or "").replace("&", " and ").replace(".", "").lower()))


@lru_cache(maxsize=1)
def _intern_companies() -> dict[str, str]:
    """Lower-case name form -> canonical `company`, from the collection itself.

    Forms: the `company` field, the legal `company_name` without suffixes, the
    `company_key` slug, and the first word when it is distinctive and unique
    ("mckinsey", "citadel"). Cached; restart after re-ingesting."""
    col = get_collection(INTERN_KEY)
    if col.count() == 0:
        return {}
    metas = col.get(include=["metadatas"])["metadatas"]
    forms: dict[str, set[str]] = {}
    firsts: dict[str, set[str]] = {}
    for m in metas:
        c = m.get("company") or m.get("company_name")
        if not c:
            continue
        for raw in (c, m.get("company_name", ""), _INTERN_NOISE.sub(" ", m.get("company_name", "")),
                    (m.get("company_key") or "").replace("-", " ")):
            f = _norm_words(raw)
            if len(f) >= 2:
                forms.setdefault(f, set()).add(c)
        first = _norm_words(c).split(" ")[0]
        if len(first) >= 4 and first not in _INTERN_WEAK_FIRST:
            firsts.setdefault(first, set()).add(c)
    out = {f: next(iter(cs)) for f, cs in forms.items() if len(cs) == 1}
    for f, cs in firsts.items():
        if len(cs) == 1:
            out.setdefault(f, next(iter(cs)))
    return out


def _expand(query: str) -> str:
    """Query with the abbreviations above spelled out (whole words, any case)."""
    q = query or ""
    for ab, full in _INTERN_ALIASES.items():
        q = re.sub(rf"\b{ab}\b", full, q, flags=re.IGNORECASE)
    return q


def intern_companies_in_query(query: str) -> list[str]:
    """Canonical company names the query names (abbreviations expanded)."""
    q = _expand(query)
    words = f" {_norm_words(q)} "
    found: list[str] = []
    for form, company in sorted(_intern_companies().items(), key=lambda x: -len(x[0])):
        if f" {form} " not in words or company in found:
            continue
        if (form in _INTERN_WORD_NAMES or _norm_words(company) in _INTERN_WORD_NAMES) \
                and not re.search(rf"(?<!\w){re.escape(company)}(?!\w)", q):   # needs its capitals
            continue
        found.append(company)
        words = words.replace(f" {form} ", " ")   # a longer name claims its words
    return found


def intern_search_rows(query: str, k: int | None = None
                       ) -> tuple[list[dict], list[tuple[str, str]], list[tuple[str, str]]]:
    """(rows, applied, dropped): company-filtered when the query names a firm,
    plain search when it does not or when fewer than FILTER_MIN_ROWS chunks match."""
    q = _expand(query)
    names = intern_companies_in_query(query) if METADATA_FILTERS_ENABLED else []
    if not names:
        return search_rows(INTERN_KEY, q, k), [], []
    label = [("company", " / ".join(names))]
    rows = search_rows(INTERN_KEY, q, k, {"company": {"$in": names}})
    if len(rows) >= (min(FILTER_MIN_ROWS, k) if k else FILTER_MIN_ROWS):
        return rows, label, []
    return search_rows(INTERN_KEY, q, k), [], label


def _split_intern_header(doc: str) -> tuple[str, str]:
    first, _, rest = (doc or "").partition("\n")
    return (first, rest) if first.startswith("[") and first.endswith("]") else ("", doc)


def _section_sort(meta: dict) -> tuple:
    return (_SECTION_ORDER.get(meta.get("section", ""), 9), int(meta.get("part") or 1))


def search_internships(query: str, max_jobs: int | None = None,
                       pool_k: int | None = None) -> str:
    """Internship postings for a query, one block per posting (see above)."""
    col = get_collection(INTERN_KEY)
    if col.count() == 0:
        return f"No results: the '{INTERN_KEY}' collection is empty (data not indexed yet)."
    rows, applied, dropped = intern_search_rows(query, pool_k or INTERN_POOL_K)
    if not rows:
        return f"No relevant passages found in '{INTERN_KEY}'."
    company_mode = any(a == "company" for a, _ in applied)
    limit = max_jobs or (INTERN_MAX_JOBS_COMPANY if company_mode else INTERN_MAX_JOBS)

    jobs: dict[str, dict] = {}            # doc_key -> best similarity, chunks by id
    for r in rows:
        dk = r["metadata"].get("doc_key") or r["id"]
        if dk not in jobs:
            if len(jobs) >= limit:
                continue
            jobs[dk] = {"sim": r["similarity"], "chunks": {}}
        jobs[dk]["chunks"][r["id"]] = (r["metadata"], r["document"])

    # Overview + eligibility of every kept posting, in one metadata get.
    postings = [dk for dk in jobs if not dk.startswith("company:")]
    if postings:
        got = col.get(where={"$and": [{"doc_key": {"$in": postings}},
                                      {"section": {"$in": _ALWAYS_SECTIONS}}]},
                      include=["documents", "metadatas"])
        for cid, meta, doc in zip(got["ids"], got["metadatas"], got["documents"]):
            jobs[meta["doc_key"]]["chunks"].setdefault(cid, (meta, doc))
    # Company mode: the named companies' PDF info once, ahead of their postings.
    if company_mode:
        names = sorted({m.get("company") for j in jobs.values()
                        for m, _ in j["chunks"].values()} - {None})
        if names:
            got = col.get(where={"$and": [{"section": "company_info"}, {"company": {"$in": names}}]},
                          include=["documents", "metadatas"])
            for cid, meta, doc in zip(got["ids"], got["metadatas"], got["documents"]):
                dk = meta.get("doc_key") or cid
                if dk not in jobs:
                    jobs = {dk: {"sim": None, "chunks": {}}, **jobs}
                jobs[dk]["chunks"].setdefault(cid, (meta, doc))

    blocks = []
    for i, (dk, job) in enumerate(jobs.items(), 1):
        parts = sorted(job["chunks"].items(), key=lambda kv: _section_sort(kv[1][0]))
        header, body = "", []
        for cid, (meta, doc) in parts:
            h, rest = _split_intern_header(doc)
            header = header or h
            body.append(rest.strip())
        meta0 = parts[0][1][0]
        sim = f" similarity={job['sim']:.2f}" if job["sim"] is not None else " similarity=n/a"
        blocks.append(f"[{i}] source={meta0.get('source', 'unknown')}{sim}\n"
                      + (header + "\n" if header else "") + "\n".join(body))

    head = (f"POSTINGS: {len(blocks)} block(s) from the 2026-27 internship portal and company "
            f"PDFs, one per posting. Overview and Eligibility & Selection are always included; "
            f"Description / Additional Info only where they matched the query.")
    note = _query_filter_note(INTERN_KEY, applied, dropped)
    return "\n\n".join(x for x in (note, head, *blocks) if x)


# --------------------------------------------------------------------------- #
# list mode: "which internships are in Singapore?", "which firms offer ...?".
# The normal search keeps 5 postings, so it can never answer these completely
# (14 postings are in Singapore). List mode does no similarity search: it reads
# every posting's metadata, filters by city and prints one line per company.
#
# There is deliberately no sector filter. The portal's sector labels are
# unreliable (Quadeye is "Engineering & Technology", Goldman Sachs "Other",
# Barclays "Education"), so a filter on them would drop firms without saying so.
# The model sees every role and picks the ones the question asks for.
# --------------------------------------------------------------------------- #

_CITY_ALIASES = {"bengaluru": "bangalore", "gurugram": "gurgaon", "new delhi": "delhi",
                 "bombay": "mumbai", "calcutta": "kolkata", "madras": "chennai",
                 "us": "usa", "united states": "usa", "america": "usa",
                 "international": "abroad", "overseas": "abroad", "foreign": "abroad",
                 "outside india": "abroad", "ncr": "delhi ncr"}
_REGIONS = {"delhi ncr": {"delhi", "gurgaon", "noida"},
            "japan": {"japan", "tokyo", "akashi"},
            "usa": {"usa", "savannah", "san francisco", "mountain view", "pasadena"},
            "australia": {"sydney"}, "netherlands": {"amsterdam"}, "korea": {"south korea"}}
_INDIA_PLACES = {"bangalore", "mumbai", "gurgaon", "hyderabad", "pune", "noida", "chennai",
                 "delhi", "kolkata"}
_WALK_IN = re.compile(r"\s*\[walk-?ins?\]\s*", re.IGNORECASE)


def _places(meta: dict) -> set[str]:
    """Lower-case places of a posting; "Akashi (Japan)" -> akashi. A posting that
    only says "India" counts as PAN India."""
    raw = (meta.get("cities") or meta.get("location") or "").lower()
    got = {re.sub(r"\(.*?\)", "", p).strip() for p in raw.split(",")} - {""}
    return {"pan india" if p in ("india", "pan") else p for p in got}


def _matches_city(places: set[str], want: str) -> bool:
    anywhere = {"pan india", "remote"}
    if want == "abroad":
        return bool(places - _INDIA_PLACES - anywhere)
    if want == "india":
        return bool(places & (_INDIA_PLACES | {"pan india"}))
    return bool(places & _REGIONS.get(want, {want}))


def _list_facts(meta: dict) -> str:
    """"Singapore, SGD 33,500/month (~INR 2,395,250), CPI 8+, apply by 2026-07-19"."""
    facts = [meta.get("cities") or meta.get("location") or "location not stated"]
    amount, cur = meta.get("stipend_amount"), meta.get("stipend_currency")
    if amount:
        inr = meta.get("stipend_inr_month")
        facts.append(f"{cur} {amount:,.0f}/month"
                     + (f" (~INR {inr:,.0f})" if inr and cur != "INR" else ""))
    else:
        facts.append("stipend not stated")
    cpi = meta.get("cpi_cutoff")
    facts.append(f"CPI {cpi:g}+" if cpi else "no CPI cutoff listed")
    if meta.get("closes_at"):
        facts.append(f"apply by {meta['closes_at']}")
    return ", ".join(facts)


def list_internships(city: str = "") -> str:
    """Every 2026-27 posting (in `city`, if given), one line per company."""
    col = get_collection(INTERN_KEY)
    # One overview chunk per posting; chunks shared between copies have none.
    metas = col.get(where={"section": "overview"}, include=["metadatas"])["metadatas"] \
        if col.count() else []
    if not metas:
        return f"No results: the '{INTERN_KEY}' collection is empty (data not indexed yet)."
    want = " ".join(city.lower().split())
    want = _CITY_ALIASES.get(want, want)
    hits = [m for m in metas if _matches_city(_places(m), want)] if want else metas
    if not hits:
        known = sorted({p for m in metas for p in _places(m)})
        return (f"LIST MODE: no 2026-27 internship posting lists '{city}' as a location. "
                f"Places in the postings: {', '.join(known)}.")

    # company -> role line -> number of postings; a walk-in copy joins its original.
    firms: dict[str, dict[str, list[tuple[bool, str]]]] = {}
    for m in sorted(hits, key=lambda m: (m["company"].lower(), m.get("role", ""),
                                         m.get("closes_at") or "")):
        role = m.get("role", "role not stated")
        base = _WALK_IN.sub("", role)
        facts = _list_facts(m)
        roles = firms.setdefault(m["company"], {})
        same = next((k for k in roles if k.split(" (")[0] == base.split(" (")[0]
                     and k.startswith(base + " (")
                     and k.rsplit(", apply by", 1)[0] == f"{base} ({facts}".rsplit(", apply by", 1)[0]), None)
        roles.setdefault(same or f"{base} ({facts})", []).append((base != role, m.get("closes_at") or ""))

    lines = []
    for company, roles in firms.items():
        shown = []
        for text, copies in roles.items():
            walk_ins = [w for w, _ in copies]
            extra = ""
            if any(walk_ins):
                extra = " [walk-in only]" if all(walk_ins) else \
                    " [also walk-in, apply by " + (max(d for w, d in copies if w) or "not stated") + "]"
            elif len(walk_ins) > 1:
                extra = f" [{len(walk_ins)} postings]"
            shown.append(text + extra)
        lines.append(f"- {company}: " + "; ".join(shown))

    where = f" in '{city}'" if want else ""
    head = (f"LIST MODE: all {len(hits)} internship postings{where} from {len(firms)} companies, "
            f"2026-27 season (source: Internship portal 2026-27). The list is complete. If the "
            f"question asks for a kind of role (quant, software, design ...), judge it from the "
            f"role names and the company, and include EVERY one that fits. For full eligibility or "
            f"selection details of one posting, search again with the company name.")
    if want and (want in _INDIA_PLACES or want == "delhi ncr"):
        more = sorted({m["company"] for m in metas if "pan india" in _places(m)
                       and not _matches_city(_places(m), want)})
        if more:
            head += f" Also PAN India, so possibly here too: {', '.join(more)}."
    return head + "\n\n" + "\n".join(lines)
