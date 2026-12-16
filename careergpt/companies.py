"""One company list across every tool.

data/company_names.json (built by build_company_names.py) says which names each
tool uses for one firm, and what students call it. With it, code can tell the
model, before any search, which tools hold data about the firm in the question
and under which name, so the tool is chosen by where the data is and not by which
collection happens to contain the most similar text.

Names marked `maybe` in the file still need a person's decision and are never
treated as the same firm here.
"""
import json
import re
from functools import lru_cache

from .config import ROOT

TOOLS = ("internships", "placements", "blogs", "resumes")
TOOL_NAMES = {"internships": "search_internship_companies",
              "placements": "search_placement_companies",
              "blogs": "search_placement_blogs", "resumes": "search_resume_patterns"}
_FILE = ROOT / "data" / "company_names.json"
# Short names students also type in lower case. Other short names (TI, BP, MS)
# and ordinary words (Eternal, Plum) only count when written with capitals.
_ANY_CASE = {"amex", "bofa", "bcg", "mck", "gs", "hrt", "hul", "qrt", "ril", "jpm", "jpmc",
             "png", "p&g", "l&t", "pwc", "cdac", "cdot", "imc", "jio"}
_CAPITALS = {"eternal", "plum", "goldman", "unilever"}


@lru_cache(maxsize=1)
def entries() -> list[dict]:
    if not _FILE.is_file():
        return []
    return json.loads(_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _by_tool_name() -> dict[tuple[str, str], int]:
    return {(t, n): i for i, e in enumerate(entries()) for t in TOOLS for n in e.get(t, [])}


def _norm(s: str) -> str:
    return " ".join(w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w != "and")


def _user_name_hits(query: str) -> list[int]:
    out = []
    for i, e in enumerate(entries()):
        for u in e.get("user_names", []):
            strict = u.lower() in _CAPITALS or (len(u) <= 4 and u.lower() not in _ANY_CASE)
            for m in re.finditer(rf"(?<![\w&]){re.escape(u)}(?![\w&])", query, 0 if strict else re.I):
                # "L&T Finance" is its own company, not L&T.
                if u == "L&T" and re.match(r"\s+financ", query[m.end():], re.I):
                    continue
                out.append(i)
                break
    return out


def companies_in_question(query: str) -> list[dict]:
    """Entries of the companies a question names, in no particular order.

    Each tool's own name matcher is used (they guard against ordinary words), plus
    the students' short names; matches of one firm in several tools are one entry."""
    from .internships import intern_companies_in_query
    from .placements import placement_companies_in_query
    from .store import blog_companies_in_query, companies_in_query

    q = re.sub(r"\bnavi mumbai\b", " ", query or "", flags=re.I)   # a place, not the firm Navi
    index, found = _by_tool_name(), {}
    for i in _user_name_hits(q):
        found[i] = None
    for tool, names in (("internships", intern_companies_in_query(q)),
                        ("placements", placement_companies_in_query(q))):
        for n in names:
            if (tool, n) in index:
                found[index[(tool, n)]] = None
    # Blogs / resumes match on looser forms ("reliance"): skip a form that is only
    # part of the name of a firm already found ("Reliance Jio").
    taken = [f" {_norm(n)} " for i in found for t in TOOLS for n in (entries()[i]["name"], *entries()[i].get(t, []))]
    for tool, matches in (("blogs", blog_companies_in_query(q)), ("resumes", companies_in_query(q))):
        for form, names in matches.items():
            ids = {index[(tool, n)] for n in names if (tool, n) in index}
            if not ids or ids & set(found) or any(f" {_norm(form)} " in t for t in taken):
                continue
            best = min(ids, key=lambda i: len(entries()[i]["name"]))
            # The tools' matchers also try words glued together ("earned in" -> Earnin).
            if _norm(entries()[best]["name"]).split()[:1] and not any(
                    f" {_norm(n).split()[0]} " in f" {_norm(q)} " for n in names if _norm(n)):
                continue
            found[best] = None
    return [entries()[i] for i in found]


def tool_query(query: str, tool: str) -> tuple[str, list[str], list[str]]:
    """(query for `tool`, companies it has, companies it does not have).

    The tool's own spelling is added when the question uses another one
    ("Zomato" -> "Eternal (Zomato)"), so its company filter always applies."""
    from .internships import intern_companies_in_query
    from .placements import placement_companies_in_query
    from .store import blog_companies_in_query
    if tool == "blogs":
        seen = set().union(*blog_companies_in_query(query).values())
    else:
        seen = {"internships": intern_companies_in_query,
                "placements": placement_companies_in_query}[tool](query)
    have, missing = [], []
    for e in companies_in_question(query):
        names = e.get(tool, [])
        if not names:
            missing.append(e["name"])
            continue
        have.append(e["name"])
        # Blogs have many spellings per firm; their most used one is enough.
        query += "".join(f" {n}" for n in (names[:1] if tool == "blogs" else names) if n not in seen)
    return query, have, missing


def where_else(name: str) -> str:
    """"search_placement_blogs (as 'LTIMindtree')" for each tool that has the firm."""
    e = next((e for e in entries() if e["name"] == name), {})
    places = "; ".join(f"{TOOL_NAMES[t]} (as '{min(e[t], key=len)}')" for t in TOOLS if e.get(t))
    if e.get("maybe"):
        places += (f". Possibly related, not confirmed as the same firm: {', '.join(e['maybe'][:3])} "
                   "(search that name, and say it may be a different firm)")
    return places


def known_names() -> set[str]:
    """Every company name in the list, for the fact check on answers."""
    return {n for e in entries() for n in (e["name"], *(x for t in TOOLS for x in e.get(t, [])))}
