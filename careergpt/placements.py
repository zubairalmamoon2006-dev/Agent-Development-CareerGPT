"""Placement postings tool (2026-27 season).

Built like internships.py. Each tool keeps its own company names and filter;
companies.py joins the names across tools, and seasons.py the years and dates.
Nothing in store.py knows about this module; it only uses store's generic search.

Data (collection "placement_companies"): one posting (doc_key
"place:2026:autumn:COMPANY:ROLE") is stored as section chunks: overview,
eligibility_selection, description parts, additional_info. Companies also have
company_profile / company_pdf chunks (doc_key ending ":_company" or ":_pdf-...").
Every chunk of a document starts with the same one-line "Company | Role |
location | CTC | CPI | apply by" header.

Three ways in:
  search_placements(query)   best postings, each with overview + eligibility
  ... when a company is named, also one line for each posting that did not fit
  list_placements(city)      every posting, one line per company, no similarity
  rank_placements(min_lpa)   companies ranked by their highest CTC
"""
import re
from functools import lru_cache

from .config import (FILTER_MIN_ROWS, METADATA_FILTERS_ENABLED, PLACE_LIST_FULL_MAX,
                     PLACE_MAX_JOBS, PLACE_MAX_JOBS_COMPANY, PLACE_POOL_K)
from .seasons import CPI_NOTE, CURRENT_SEASON, WINDOW_NOTE, window
from .store import _TOKEN, _query_filter_note, get_collection, search_rows

PLACE_KEY = "placement_companies"
# First part of every posting's source label; see INTERN_SOURCE in internships.py.
PLACE_SOURCE = f"Placement portal {CURRENT_SEASON}"
_SECTION_ORDER = {"company_profile": 0, "company_pdf": 1, "overview": 2,
                  "eligibility_selection": 3, "description": 4, "additional_info": 5}
_ALWAYS_SECTIONS = ["overview", "eligibility_selection"]

# --- company names in a question -------------------------------------------- #
# Student abbreviations (regex -> name as stored in `company`).
_ALIASES = {r"amex": "American Express", r"bofa": "Bank of America", r"mck": "McKinsey",
            r"l\s?&\s?t(?!\s+finance)": "Larsen & Toubro", r"p\s?&\s?g": "Procter & Gamble",
            r"(?<!reliance )jio": "Reliance Jio", r"ril": "Reliance Industries",
            r"zomato": "Eternal (Zomato)", r"cdac": "C-DAC", r"cdot": "C-DOT",
            r"(?<!walt )disney": "The Walt Disney Company", r"d\.?\s?e\.? shaw": "DE Shaw",
            r"one97": "Paytm"}
# Names that are also ordinary words: matched only as written here, capitals included.
_WORD_NAMES = {"Temple", "Outreach", "Pronto", "Blitz", "ReNew", "Marsh", "Navi", "IDeaS",
               "Strategy&", "Arcana", "Avathon", "Deriv", "EY", "ITC", "SLB", "LTM", "Ola",
               "slice", "commotion"}
# First words that do not name a firm on their own ("Applied" Materials).
_WEAK_FIRST = {"aditya", "american", "applied", "aurora", "axis", "bank", "bharat", "cactus",
               "capital", "credence", "demolish", "energy", "engineers", "futures", "gimbal",
               "global", "green", "hero", "infinite", "jade", "maven", "media", "menon", "neo",
               "orbit", "outcome", "pace", "people", "pocket", "rainforest", "reliance", "rosy",
               "shree", "solar", "spectrum", "stallion", "strategy", "tata", "texas", "tower",
               "urban", "vantage", "vector", "walt", "walter", "zero", "the"}
_WEAK_PAIR_END = {"of", "and", "the", "for", "in"}


def _norm_words(s: str) -> str:
    return " ".join(_TOKEN.findall((s or "").replace("&", " and ").replace(".", "").lower()))


@lru_cache(maxsize=1)
def _companies() -> dict[str, str]:
    """Lower-case name form -> `company`, from the collection itself.

    Forms: display name, portal name, the first two words of a longer name
    ("tower research"), and a distinctive first word ("quadeye"); short forms
    only when one company has them. The portal's company_key is NOT a form: it is
    cut too hard ("engineer" = Engineers India, "one" = Capital One).
    Cached; restart after re-ingesting."""
    col = get_collection(PLACE_KEY)
    if col.count() == 0:
        return {}
    full: dict[str, set[str]] = {}
    short: dict[str, set[str]] = {}
    for m in col.get(include=["metadatas"])["metadatas"]:
        c = m.get("company")
        if not c:
            continue
        plain = re.sub(r"\[.*?\]|\(.*?\)", " ", c)
        for raw in (c, plain, m.get("company_name", "")):
            f = _norm_words(raw)
            if len(f) >= 2:
                full.setdefault(f, set()).add(c)
        words = _norm_words(plain).split()
        if not words:
            continue
        if len(words[0]) >= 4 and words[0] not in _WEAK_FIRST:
            short.setdefault(words[0], set()).add(c)
        if len(words) >= 3 and words[0] != "the" and words[1] not in _WEAK_PAIR_END:
            short.setdefault(" ".join(words[:2]), set()).add(c)
    out = {f: next(iter(cs)) for f, cs in full.items() if len(cs) == 1}
    for f, cs in short.items():
        if len(cs) == 1:
            out.setdefault(f, next(iter(cs)))
    return out


def _expand(query: str) -> str:
    """Query with the abbreviations above spelled out (whole words, any case)."""
    q = query or ""
    for pat, full in _ALIASES.items():
        q = re.sub(rf"(?<!\w)(?:{pat})(?!\w)", lambda _m, f=full: f, q, flags=re.IGNORECASE)
    return q


def placement_companies_in_query(query: str) -> list[str]:
    """`company` values the query names (abbreviations expanded)."""
    # "Navi Mumbai" is a place, not the company Navi.
    q = re.sub(r"\bnavi mumbai\b", "mumbai", _expand(query), flags=re.IGNORECASE)
    words = f" {_norm_words(q)} "
    found: list[str] = []
    for form, company in sorted(_companies().items(), key=lambda x: -len(x[0])):
        if f" {form} " not in words or company in found:
            continue
        if company in _WORD_NAMES and not re.search(rf"(?<!\w){re.escape(company)}(?!\w)", q):
            continue
        found.append(company)
        words = words.replace(f" {form} ", " | ")   # a longer name claims its words
    return found


def placement_search_rows(query: str, k: int | None = None
                          ) -> tuple[list[dict], list[tuple[str, str]], list[tuple[str, str]]]:
    """(rows, applied, dropped): company-filtered when the query names a firm,
    plain search when it does not or when fewer than FILTER_MIN_ROWS chunks match."""
    q = _expand(query)
    names = placement_companies_in_query(query) if METADATA_FILTERS_ENABLED else []
    if not names:
        return search_rows(PLACE_KEY, q, k), [], []
    label = [("company", " / ".join(names))]
    rows = search_rows(PLACE_KEY, q, k, {"company": {"$in": names}})
    if len(rows) >= (min(FILTER_MIN_ROWS, k) if k else FILTER_MIN_ROWS):
        return rows, label, []
    return search_rows(PLACE_KEY, q, k), [], label


# --- one-line facts ---------------------------------------------------------- #

def _lakh(x: float) -> str:
    return f"{x / 1e5:.1f}".rstrip("0").rstrip(".")


def _pay(meta: dict) -> str:
    """"CTC INR 23.8 LPA"; foreign pay keeps its own currency first."""
    lo, hi = meta.get("ctc_min_inr"), meta.get("ctc_max_inr")
    if not hi:
        return "CTC not stated"
    lo = lo or hi
    inr = f"{_lakh(hi)} LPA" if _lakh(lo) == _lakh(hi) else f"{_lakh(lo)}-{_lakh(hi)} LPA"
    cur = meta.get("currency") or "INR"
    if cur == "INR":
        return f"CTC INR {inr}"
    a, b = meta.get("ctc_min_orig") or meta.get("ctc_max_orig"), meta.get("ctc_max_orig")
    orig = f"{b:,.0f}" if a == b else f"{a:,.0f}-{b:,.0f}"
    return f"CTC {cur} {orig} (~INR {inr})"


def _deadline(meta: dict) -> str:
    return window(meta.get("opens_ts") or meta.get("opens_at"), meta.get("deadline_ts"))


def _facts(meta: dict) -> str:
    cpi = meta.get("cpi_cutoff") if meta.get("has_cpi_cutoff") else None
    return ", ".join([meta.get("cities") or "location not stated", _pay(meta),
                      f"CPI {cpi:g}+" if cpi else "no CPI cutoff listed", _deadline(meta)])


def _role_line(metas: list[dict], full: bool) -> str:
    """Roles of one company; identical repeats are counted, not repeated."""
    seen: dict[str, int] = {}
    for m in sorted(metas, key=lambda m: (m.get("role", ""), m.get("deadline_ts") or 0)):
        facts = _facts(m) if full else f"{m.get('cities') or '?'}, {_pay(m)[4:]}"
        text = f"{m.get('role', 'role not stated')} ({facts})"
        seen[text] = seen.get(text, 0) + 1
    return "; ".join(t + (f" [{n} postings]" if n > 1 else "") for t, n in seen.items())


# --- search ------------------------------------------------------------------ #

def _is_posting(doc_key: str) -> bool:
    return not doc_key.rsplit(":", 1)[-1].startswith("_")


def _section_sort(item: tuple) -> tuple:
    cid, (meta, _doc) = item
    tail = re.search(r"-(\d+)$", cid)
    return (_SECTION_ORDER.get(meta.get("section", ""), 9), int(tail.group(1)) if tail else 0)


def search_placements(query: str, max_jobs: int | None = None,
                      pool_k: int | None = None) -> str:
    """Placement postings for a query, one block per posting."""
    col = get_collection(PLACE_KEY)
    if col.count() == 0:
        return f"No results: the '{PLACE_KEY}' collection is empty (data not indexed yet)."
    rows, applied, dropped = placement_search_rows(query, pool_k or PLACE_POOL_K)
    if not rows:
        return f"No relevant passages found in '{PLACE_KEY}'."
    company_mode = any(a == "company" for a, _ in applied)
    limit = max_jobs or (PLACE_MAX_JOBS_COMPANY if company_mode else PLACE_MAX_JOBS)

    docs: dict[str, dict] = {}            # doc_key -> best similarity, chunks by id
    n_jobs = 0
    for r in rows:
        dk = r["metadata"].get("doc_key") or r["id"]
        if dk not in docs:
            if _is_posting(dk):
                if n_jobs >= limit:
                    continue
                n_jobs += 1
            docs[dk] = {"sim": r["similarity"], "chunks": {}}
        docs[dk]["chunks"][r["id"]] = (r["metadata"], r["document"])

    # Overview + eligibility of every kept posting, in one metadata get.
    postings = [dk for dk in docs if _is_posting(dk)]
    if postings:
        got = col.get(where={"$and": [{"doc_key": {"$in": postings}},
                                      {"section": {"$in": _ALWAYS_SECTIONS}}]},
                      include=["documents", "metadatas"])
        for cid, meta, doc in zip(got["ids"], got["metadatas"], got["documents"]):
            docs[meta["doc_key"]]["chunks"].setdefault(cid, (meta, doc))

    # Postings first, company profile / PDF pages after them.
    blocks = []
    for i, (dk, d) in enumerate(sorted(docs.items(), key=lambda kv: not _is_posting(kv[0])), 1):
        parts = sorted(d["chunks"].items(), key=_section_sort)
        header = parts[0][1][1].partition("\n")[0]
        body = []
        for _cid, (_meta, doc) in parts:
            first, _, rest = doc.partition("\n")
            body.append((rest if first == header else doc).strip())
        source = parts[0][1][0].get("source", "unknown")
        job = next((m for _cid, (m, _d) in parts if m.get("deadline_ts")), None)
        if job:
            body.insert(0, f"Placement season {CURRENT_SEASON}, {_deadline(job)}")
        blocks.append(f"[{i}] source={source} similarity={d['sim']:.2f}\n{header}\n" + "\n".join(body))

    # A company can have far more postings than fit (LTM has 25): name the rest.
    rest_note = ""
    if company_mode:
        names = sorted({m["company"] for d in docs.values() for m, _ in d["chunks"].values()})
        got = col.get(where={"$and": [{"section": "overview"}, {"company": {"$in": names}}]},
                      include=["metadatas"])["metadatas"]
        more: dict[str, list[dict]] = {}
        for m in got:
            if m["doc_key"] not in docs:
                more.setdefault(m["company"], []).append(m)
        if more:
            rest_note = ("OTHER POSTINGS of the company, not shown in full above (search again "
                         "with the role name for details):\n"
                         + "\n".join(f"- {c}: {_role_line(ms, True)}" for c, ms in more.items()))

    head = (f"POSTINGS: {len(postings)} posting(s) from the 2026-27 placement portal, one block "
            f"each. Overview and Eligibility are always included; Description / Additional Info "
            f"only where they matched the query. CTC is the annual figure listed on the portal. "
            f"{CPI_NOTE} {WINDOW_NOTE}")
    note = _query_filter_note(PLACE_KEY, applied, dropped)
    return "\n\n".join(x for x in (note, head, *blocks, rest_note) if x)


# --- list mode ---------------------------------------------------------------- #
# No similarity search: reads every posting's overview metadata, so the answer is
# complete. No sector filter: the model sees the role names and judges them.

_CITY_ALIASES = {"bengaluru": "bangalore", "gurugram": "gurgaon", "new delhi": "delhi",
                 "bombay": "mumbai", "calcutta": "kolkata", "madras": "chennai",
                 "ncr": "delhi ncr", "uae": "dubai", "california": "usa",
                 "us": "usa", "united states": "usa", "america": "usa",
                 "international": "abroad", "overseas": "abroad", "foreign": "abroad",
                 "outside india": "abroad"}
_REGIONS = {"delhi ncr": {"delhi ncr", "delhi", "gurgaon", "noida"},
            "delhi": {"delhi", "delhi ncr"},
            "gujarat": {"gujarat", "ahmedabad", "gandhinagar", "jamnagar", "surat", "vapi", "vadodara"},
            "japan": {"tokyo", "utsunomiya"}, "usa": {"palo alto"},
            "africa": {"west africa"}, "middle east": {"dubai", "bahrain"}}
_ABROAD = {"singapore", "dubai", "bahrain", "tokyo", "utsunomiya", "palo alto", "west africa"}
_ANYWHERE = {"pan india", "remote", "not fixed"}


def _places(meta: dict) -> set[str]:
    return {p.strip().lower() for p in (meta.get("cities") or "").split(",")} - {""}


def _matches_city(places: set[str], want: str) -> bool:
    if want == "abroad":
        return bool(places & _ABROAD)
    if want == "india":
        return bool(places - _ABROAD - {"remote", "not fixed"})
    return bool(places & _REGIONS.get(want, {want}))


def list_placements(city: str = "") -> str:
    """Every 2026-27 posting (in `city`, if given), one line per company."""
    col = get_collection(PLACE_KEY)
    metas = col.get(where={"section": "overview"}, include=["metadatas"])["metadatas"] \
        if col.count() else []
    if not metas:
        return f"No results: the '{PLACE_KEY}' collection is empty (data not indexed yet)."
    want = " ".join(city.lower().split())
    want = _CITY_ALIASES.get(want, want)
    hits = [m for m in metas if _matches_city(_places(m), want)] if want else metas
    if not hits:
        known = sorted({p for m in metas for p in _places(m)})
        return (f"LIST MODE: no 2026-27 placement posting lists '{city}' as a location. "
                f"Places in the postings: {', '.join(known)}.")

    firms: dict[str, list[dict]] = {}
    for m in sorted(hits, key=lambda m: m["company"].lower()):
        firms.setdefault(m["company"], []).append(m)
    full = len(hits) <= PLACE_LIST_FULL_MAX
    lines = [f"- {c}: {_role_line(ms, full)}" for c, ms in firms.items()]

    where = f" in '{city}'" if want else ""
    head = (f"source={PLACE_SOURCE} similarity=n/a\n"
            f"LIST MODE: all {len(hits)} placement postings{where} from {len(firms)} companies, "
            f"{CURRENT_SEASON} placement season. Cite '{PLACE_SOURCE}' under each heading or next to "
            f"each company you name. The list is complete. CTC is "
            f"annual. If the question asks for a kind of role (quant, software, design ...), judge "
            f"it from the role names and the company, and include EVERY one that fits. For full "
            f"eligibility or selection details, search again with the company name.")
    if full:
        head += f" {CPI_NOTE} {WINDOW_NOTE}"
    if not full:
        head += (" Because the list is long, CPI cutoffs and deadlines are left out: search the "
                 "company for them.")
    if want and want not in _REGIONS.keys() - {"delhi", "delhi ncr", "gujarat"} \
            and want not in _ABROAD | _ANYWHERE | {"abroad", "india"}:
        more = sorted({m["company"] for m in metas if "pan india" in _places(m)
                       and not _matches_city(_places(m), want)})
        if more:
            head += f" Also PAN India, so possibly here too: {', '.join(more)}."
    return head + "\n\n" + "\n".join(lines)


# --- ranking by CTC ------------------------------------------------------------ #

def rank_placements(min_lpa: float = 0, top_n: int = 50) -> str:
    """Companies of this season ranked by their highest annual CTC."""
    col = get_collection(PLACE_KEY)
    metas = col.get(where={"section": "overview"}, include=["metadatas"])["metadatas"] \
        if col.count() else []
    if not metas:
        return f"No results: the '{PLACE_KEY}' collection is empty (data not indexed yet)."
    firms: dict[str, list[dict]] = {}
    for m in metas:
        if (m.get("ctc_max_inr") or 0) >= max(min_lpa * 1e5, 1):
            firms.setdefault(m["company"], []).append(m)
    floor = f" of at least {min_lpa:g} LPA" if min_lpa else ""
    if not firms:
        return (f"source={PLACE_SOURCE} similarity=n/a\nCTC RANKING: no {CURRENT_SEASON} placement posting "
                f"lists a CTC{floor}. Say so; do not guess.")
    for ms in firms.values():
        ms.sort(key=lambda m: -m["ctc_max_inr"])
    order = sorted(firms.items(), key=lambda kv: (-kv[1][0]["ctc_max_inr"], kv[0].lower()))
    shown = order[:max(1, top_n)]
    lines = []
    for i, (company, ms) in enumerate(shown, 1):
        groups: dict[str, list[str]] = {}           # same CTC for several roles: once
        for m in ms:
            roles = groups.setdefault(_pay(m)[4:], [])
            text = f"{m.get('role', 'role not stated')} ({m.get('cities') or 'location not stated'})"
            if text not in roles:
                roles.append(text)
        lines.append(f"{i}. {company}: " + "; ".join(
            f"{fig} for {', '.join(rs[:3])}" + (f" +{len(rs) - 3} more roles" if len(rs) > 3 else "")
            for fig, rs in list(groups.items())[:3]) + (
                f"; +{len(groups) - 3} lower CTCs" if len(groups) > 3 else ""))
    return (f"source={PLACE_SOURCE} similarity=n/a\n"
            f"CTC RANKING, placement season {CURRENT_SEASON}: {len(order)} companies have a CTC{floor}, ranked by "
            f"each company's highest one; showing {len(shown)} of {len(order)}"
            + (" (tell the student how many more there are)" if len(shown) < len(order) else "")
            + ". CTC is the annual figure listed on the portal. Keep this order, quote the original figure and "
            "give the rupee value of foreign ones as approximate. For earlier years or growth, compare with "
            "search_placement_blogs.\n" + "\n".join(lines))
