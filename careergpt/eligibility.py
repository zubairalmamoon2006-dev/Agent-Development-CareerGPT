"""Eligibility mode: "which companies take students with a CS / C-MInDS minor?"

Why this exists (2026-12-08, trace q_20261208_212112_d07b12): the question was
answered with 2 companies although 41 internship companies open a profile to
CS/DS-minor students. List mode ranks chunks by embedding similarity, and the
100-chunk pool for "minor CS CMinDS required shortlist" was 60% shortlist posts
of quant firms; only 4 of the 100 chunks mentioned a minor at all. Who may apply
lives in the `open_for` METADATA of every IAF/JAF chunk, so a semantic search
is the wrong tool: this module scans that field exhaustively instead (28k rows,
one cached pass) and groups the matches by company.

Minor names in `open_for` are free text ("C-MInDS or CSE minor", "minor in Data
Science or Computer Science", "CS/CMINDS minor", "CSE, EE, & DS Minor"), so they
are parsed into canonical labels by minors_in().
"""
import re
from collections import defaultdict

from .store import company_key, get_collection

# canonical label -> spellings seen in open_for (lower-cased, matched whole-word)
_MINOR_ALIASES = {
    "DS": ["c-minds", "c- minds", "cminds", "c minds", "ds", "data science"],
    "CS": ["cs", "cse", "computer science"],
    "SysCon": ["syscon", "systems and control"],
    "IEOR": ["ieor"],
    "Robotics": ["robotics"],
    "Physics": ["physics"],
    "Statistics": ["statistics"],
}
_ALIAS_TO_LABEL = {a: lab for lab, al in _MINOR_ALIASES.items() for a in al}
_ALT = "|".join(sorted((re.escape(a) for a in _ALIAS_TO_LABEL), key=len, reverse=True))
# Only "or" and "/" chain two subjects: in "CSE, EE, & DS Minor" CSE and EE are
# majors, and only DS is a minor.
_CHAIN = rf"(?:{_ALT})(?:\s*(?:\bor\b|/)\s*(?:{_ALT}))*"
_BEFORE = re.compile(rf"\b({_CHAIN})\s+minors?\b", re.I)      # "C-MInDS or CS minor"
_AFTER = re.compile(rf"\bminors?\s+in\s+({_CHAIN})\b", re.I)    # "minor in CMINDS or CS"
_SPLIT = re.compile(rf"{_ALT}", re.I)


def minors_in(open_for: str) -> set[str]:
    """Canonical minors an open_for text admits, e.g. {"CS", "DS"}."""
    text = (open_for or "").replace("\xa0", " ")
    found = set()
    for rx in (_BEFORE, _AFTER):
        for m in rx.finditer(text):
            for part in _SPLIT.findall(m.group(1)):
                found.add(_ALIAS_TO_LABEL[re.sub(r"\s+", " ", part.lower())])
    return found


# Broad role buckets so "tech and quant" questions can be grouped without
# dropping anything: a company matching neither is listed under "Other".
_QUANT = re.compile(r"quant|trad(?:er|ing)|\balgo|hft|market mak", re.I)
_TECH = re.compile(r"software|\bsde\b|develop|engineer|backend|frontend|full ?stack|"
                   r"\bai\b|\bml\b|machine learning|data|\bllm|cloud|blockchain|"
                   r"research|computing|technical|techno", re.I)
CATEGORIES = ("Quant", "Software, AI/ML & data", "Other")


def _category(company: str, roles: set[str]) -> str:
    text = " ".join(roles) + " " + company
    if any(_QUANT.search(r) for r in roles) or _QUANT.search(company):
        return "Quant"
    if _TECH.search(text):
        return "Software, AI/ML & data"
    return "Other"


# Same firm under names company_key() cannot join ("SRI Delhi" is Samsung
# Research Institute Delhi). Keep this small; a corpus-wide alias map is the
# real fix for unnormalised company names.
_SAME_FIRM = {"sri delhi": "samsung institute"}

_rows_cache: tuple[int, list[dict]] | None = None


def _profile_rows() -> list[dict]:
    """Metadata of every blog chunk that has an open_for (IAF/JAF profiles)."""
    global _rows_cache
    col = get_collection("blogs")
    n = col.count()
    if _rows_cache is not None and _rows_cache[0] == n:
        return _rows_cache[1]
    rows = []
    if n:
        for m in col.get(include=["metadatas"])["metadatas"]:
            of = (m or {}).get("open_for") or ""
            if of and of != "Unspecified":
                rows.append(m)
    _rows_cache = (n, rows)
    return rows


def find_by_minor(minors: set[str], domain: str | None = None,
                  year: str | None = None) -> dict[str, dict]:
    """Companies whose open_for admits ANY of `minors`, grouped by company_key.

    Each value: {names, years, roles, open_for (distinct texts), sources, urls,
    minors (the matched ones), category}.
    """
    out: dict[str, dict] = {}
    for m in _profile_rows():
        if domain and m.get("domain") != domain:
            continue
        if year and m.get("year") != year:
            continue
        hit = minors_in(m["open_for"]) & minors
        if not hit:
            continue
        name = m.get("company") or "Unknown"
        ck = company_key(name)
        g = out.setdefault(_SAME_FIRM.get(ck, ck), defaultdict(set))
        g["names"].add(name)
        g["years"].add(m.get("year") or "?")
        g["domains"].add(m.get("domain") or "?")
        if m.get("role"):
            g["roles"].add(m["role"])
        of = re.sub(r"\s+", " ", m["open_for"].replace("\xa0", " ")).strip()
        g["open_for"].add(of)
        g["by_year"].add((m.get("year") or "?", m.get("role") or "role not stated", of))
        g["sources"].add(m.get("source") or "unknown")
        if m.get("url"):
            g["urls"].add(m["url"])
        g["minors"] |= hit
    for g in out.values():
        g["category"] = _category(" ".join(g["names"]), g["roles"])
    return out


def _clip(items, n: int) -> str:
    items = sorted(items)
    return "; ".join(items[:n]) + (f"; +{len(items) - n} more" if len(items) > n else "")


def format_by_minor(minors: set[str], domain: str | None = None,
                    year: str | None = None) -> str:
    """Eligibility-mode tool output: EVERY matching company, grouped by category."""
    if get_collection("blogs").count() == 0:
        return "No results: the 'blogs' collection is empty (data not indexed yet)."
    groups = find_by_minor(minors, domain, year)
    scope = ", ".join(x for x in (domain, year) if x) or "all years, internships and placements"
    label = " or ".join(sorted(minors))
    if not groups:
        return (f"ELIGIBILITY MODE: no company's 'Open For' text mentions a {label} minor "
                f"({scope}). Say so; do not guess.")
    lines = [
        f"ELIGIBILITY MODE: exhaustive scan of the 'Open For' field of every IAF/JAF post "
        f"({scope}). {len(groups)} distinct companies admit students with a {label} minor. "
        f"This is the COMPLETE list: name every company below (grouped by category), and do "
        f"not add any that are not listed. 'Open For' says who may APPLY: a minor makes "
        f"students outside the listed branches eligible; it is not a shortlisting cutoff. Write "
        f"'open to' or 'eligible to apply', never 'accepted'. Give each role under its own year.",
    ]
    by_cat = defaultdict(list)
    for ck, g in groups.items():
        by_cat[g["category"]].append(g)
    i = 0
    for cat in CATEGORIES:
        gs = sorted(by_cat.get(cat, []), key=lambda g: min(g["names"]).lower())
        if not gs:
            continue
        lines.append(f"\n## {cat} ({len(gs)} companies)")
        for g in gs:
            i += 1
            src = " ".join(f"source={s}" for s in sorted(g["sources"]))
            lines.append(
                f"[{i}] company={min(g['names'], key=len)} {src}\n"
                f"Years: {', '.join(sorted(g['years']))} | {'/'.join(sorted(g['domains']))} | "
                f"minor matched: {', '.join(sorted(g['minors']))}\n"
                + "\n".join(
                    f"{y}: Roles: {_clip({r for yy, r, _ in g['by_year'] if yy == y}, 4)} | "
                    f"Open For: {_clip({o for yy, _, o in g['by_year'] if yy == y}, 2)}"
                    for y in sorted(g["years"], reverse=True))
            )
    return "\n".join(lines)
