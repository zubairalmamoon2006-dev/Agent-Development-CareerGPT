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
from .eligibility import minors_in
from .seasons import CPI_NOTE, CURRENT_SEASON, WINDOW_NOTE, window
from .stipends import CHECK_ABOVE_INR, lakh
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
# First part of every posting's source label. List outputs carry it in the same
# "source=... similarity=" form as search results, or the fact check sees no source.
INTERN_SOURCE = f"Internship portal {CURRENT_SEASON}"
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
        dated = next((m for _cid, (m, _d) in parts if m.get("closes_at")), None)
        sim = f" similarity={job['sim']:.2f}" if job["sim"] is not None else " similarity=n/a"
        blocks.append(f"[{i}] source={meta0.get('source', 'unknown')}{sim}\n"
                      + (header + "\n" if header else "")
                      + (f"Internship season {CURRENT_SEASON}, {window(dated.get('opens_at'), dated['closes_at'])}\n"
                         if dated else "")
                      + ("CHECK: this stipend is so large that it may be the total for the whole "
                         "internship, not one month. Say so when you quote it, unless the posting "
                         "also gives a separate total.\n"
                         if any((m.get("stipend_inr_month") or 0) > CHECK_ABOVE_INR for _c, (m, _d) in parts)
                         else "") + "\n".join(body))

    head = (f"POSTINGS: {len(blocks)} block(s) from the 2026-27 internship portal and company "
            f"PDFs, one per posting. Overview and Eligibility & Selection are always included; "
            f"Description / Additional Info only where they matched the query. {CPI_NOTE} {WINDOW_NOTE}")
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
    """"Singapore, SGD 33,500/month (~INR 2,395,250), CPI 8+, applications in mid July 2026"."""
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
        facts.append(window(meta.get("opens_at"), meta["closes_at"]))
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
                     and k.rsplit(", applications", 1)[0] == f"{base} ({facts}".rsplit(", applications", 1)[0]), None)
        roles.setdefault(same or f"{base} ({facts})", []).append((base != role, window(None, m.get("closes_at"))))

    lines = []
    for company, roles in firms.items():
        shown = []
        for text, copies in roles.items():
            walk_ins = [w for w, _ in copies]
            extra = ""
            if any(walk_ins):
                extra = " [walk-in only]" if all(walk_ins) else \
                    " [also walk-in, " + next(d for w, d in reversed(copies) if w) + "]"
            elif len(walk_ins) > 1:
                extra = f" [{len(walk_ins)} postings]"
            shown.append(text + extra)
        lines.append(f"- {company}: " + "; ".join(shown))

    where = f" in '{city}'" if want else ""
    head = (f"source={INTERN_SOURCE} similarity=n/a\n"
            f"LIST MODE: all {len(hits)} internship postings{where} from {len(firms)} companies, "
            f"{CURRENT_SEASON} internship season. Cite '{INTERN_SOURCE}' under each heading or next to "
            f"each company you name. The list is complete. If the "
            f"question asks for a kind of role (quant, software, design ...), judge it from the "
            f"role names and the company, and include EVERY one that fits. For full eligibility or "
            f"selection details of one posting, search again with the company name. "
            f"{CPI_NOTE} {WINDOW_NOTE}")
    if want and (want in _INDIA_PLACES or want == "delhi ncr"):
        more = sorted({m["company"] for m in metas if "pan india" in _places(m)
                       and not _matches_city(_places(m), want)})
        if more:
            head += f" Also PAN India, so possibly here too: {', '.join(more)}."
    return head + "\n\n" + "\n".join(lines)


# --- ranking by stipend, and minors ------------------------------------------- #

def rank_internships(min_inr: float = 0, top_n: int = 50) -> str:
    """Companies of this season ranked by their highest stipend (INR a month)."""
    col = get_collection(INTERN_KEY)
    metas = col.get(where={"section": "overview"}, include=["metadatas"])["metadatas"] \
        if col.count() else []
    if not metas:
        return f"No results: the '{INTERN_KEY}' collection is empty (data not indexed yet)."
    firms: dict[str, list[dict]] = {}
    for m in metas:
        if (m.get("stipend_inr_month") or 0) >= max(min_inr, 1):
            firms.setdefault(m["company"], []).append(m)
    floor = f" of at least {lakh(min_inr)}/month" if min_inr else ""
    if not firms:
        return (f"source={INTERN_SOURCE} similarity=n/a\nSTIPEND RANKING: no {CURRENT_SEASON} "
                f"internship posting lists a stipend{floor}. Say so; do not guess.")
    for ms in firms.values():
        ms.sort(key=lambda m: -m["stipend_inr_month"])
    order = sorted(firms.items(), key=lambda kv: (-kv[1][0]["stipend_inr_month"], kv[0].lower()))
    stated = {m["company"] for m in metas if m.get("stipend_inr_month")}
    unstated = len({m["company"] for m in metas} - stated)
    shown = order[:max(1, top_n)]
    lines = []
    for i, (company, ms) in enumerate(shown, 1):
        groups: dict[str, list[str]] = {}           # same figure for several roles: once
        for m in ms:
            fig = f"{m['stipend_currency']} {m['stipend_amount']:,.0f}/month"
            if m["stipend_currency"] != "INR":
                fig += f" (about {lakh(m['stipend_inr_month'])}/month)"
            if m["stipend_inr_month"] > CHECK_ABOVE_INR:
                fig += " [CHECK]"
            role = _WALK_IN.sub("", m.get("role", "role not stated"))
            if role not in groups.setdefault(fig, []):
                groups[fig].append(role)
        lines.append(f"{i}. {company}: " + "; ".join(
            f"{fig} for {', '.join(rs[:3])}" + (f" +{len(rs) - 3} more roles" if len(rs) > 3 else "")
            for fig, rs in list(groups.items())[:3]) + (
                f"; +{len(groups) - 3} lower stipends" if len(groups) > 3 else ""))
    return (f"source={INTERN_SOURCE} similarity=n/a\n"
            f"STIPEND RANKING, internship season {CURRENT_SEASON}: {len(order)} companies have a stipend{floor}, "
            f"ranked by each company's highest one; showing {len(shown)} of {len(order)}"
            + (" (tell the student how many more there are)" if len(shown) < len(order) else "") + ". "
            + (f"{unstated} companies state no stipend. " if unstated else "")
            + "Keep this order, quote the original figure and "
            "give the rupee value of foreign ones as approximate. [CHECK] = labelled per month on the portal "
            "but so large that it may be the total for the whole internship: say so. Stipends can differ by "
            "degree; this is the highest. For earlier years or growth, compare with "
            "search_placement_blogs(rank_by_stipend=true, year=...).\n" + "\n".join(lines))


def internships_by_minor(minors: set[str]) -> str:
    """This season's postings whose eligibility text admits one of `minors`."""
    col = get_collection(INTERN_KEY)
    got = col.get(where={"section": "eligibility_selection"}, include=["documents", "metadatas"]) \
        if col.count() else {"documents": [], "metadatas": []}
    if not got["documents"]:
        return f"No results: the '{INTERN_KEY}' collection is empty (data not indexed yet)."
    lines = []
    for doc, m in sorted(zip(got["documents"], got["metadatas"]),
                         key=lambda x: (x[1]["company"], x[1].get("role", ""))):
        text = " ".join(_split_intern_header(doc)[1].split())      # the PDFs wrap mid-sentence
        at = re.search(r"(?:Open for|Students from|- )[^:]{0,40}?(?:(?!Open for|Students from| - ).){0,400}?"
                       r"\bminors?\b(?:\s+in(?:\s+\w+){1,3})?", text, re.I)
        line = at.group(0) if at else ""
        found = minors_in(line)
        if line and re.search(r"\bc-? ?minds\b", line, re.I):    # "C-MInDS, CSE or Statistics minor"
            found.add("DS")
        if found & minors:
            lines.append(f"- {m['company']}: {m.get('role', '?')} ({m.get('cities') or 'location not stated'}); "
                         f"open to minors: {', '.join(sorted(found))}. Posting says: \"{line[:400]}\"")
    label = " or ".join(sorted(minors))
    head = f"source={INTERN_SOURCE} similarity=n/a\nMINOR ELIGIBILITY, internship season {CURRENT_SEASON}: "
    if not lines:
        return head + (f"no posting mentions the {label} minor. Most postings never mention minors, so this "
                       f"means 'not given', not 'not allowed'. Say so; suggest asking the placement office "
                       f"or seniors.")
    return (head + f"{len(lines)} postings name the {label} minor in their eligibility text. Name every one. The "
            f"minor makes students eligible to APPLY; never write that they were 'accepted'. The "
            f"other postings do not mention this minor: for them it is 'not given', not 'not allowed'. "
            f"For earlier years use search_placement_blogs(eligible_minor=...).\n" + "\n".join(lines))
