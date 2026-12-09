"""Stipend mode: "highest internship stipends", "stipends above 1 lakh", ranked.

Why this exists (2026-12-09): "hierarchical order of the highest stipends above
1 lakh during internships" was answered with ~12 entries topped by WinZO at
2.25L, and no quant firm at all. An offline scan of the blogs collection finds
~200 internship offers at or above 1 lakh a month, led by foreign-currency quant
offers (HRT 44,750 USD, Jane Street 187,500 HKD, Da Vinci 22,500 EUR). Two
causes: top-k semantic search cannot answer a ranking or "list everything above
X" question (it returns the 10 passages most SIMILAR to the query, not the 10
largest numbers), and figures in USD/EUR/HKD were never compared with INR ones.

The stipend lives in the `stipend` METADATA of every IAF chunk (free text such as
"INR 1,10,000/month", "26,000 USD/month", "For MSc: 30000 INR/month , For BTech:
20000 INR/month"), so, like eligibility.py, this module scans that field across
the whole collection, parses it, converts it to INR a month and ranks companies
by the highest offer each one made.
"""
import re
from collections import defaultdict

from .store import company_key, get_collection

# Approximate INR per unit, early December 2026 (USD/INR averaged ~92.9 over
# 1-4 Dec 2026; the others are rounded cross rates). Used ONLY to rank mixed
# currencies; the tool output always carries the original figure too. Update
# here when rates move a lot.
RATES_AS_OF = "early December 2026"
INR_PER = {"INR": 1.0, "USD": 93.0, "EUR": 107.0, "GBP": 125.0, "SGD": 71.5,
           "HKD": 11.9, "JPY": 0.60, "CAD": 66.0}

# Above this many rupees a month a figure is flagged: the posts label even
# the largest foreign offers "/month", but some of them are probably a total
# for the whole internship (or an annualised figure), and only the post can say.
CHECK_ABOVE_INR = 10_00_000

_CUR_WORDS = {
    "inr": "INR", "rs": "INR", "rs.": "INR", "₹": "INR", "rupees": "INR",
    "usd": "USD", "us$": "USD", "$": "USD", "dollars": "USD",
    "eur": "EUR", "euro": "EUR", "euros": "EUR", "€": "EUR",
    "gbp": "GBP", "£": "GBP", "pounds": "GBP",
    "sgd": "SGD", "hkd": "HKD", "jpy": "JPY", "yen": "JPY", "¥": "JPY", "cad": "CAD",
}
_CUR = r"(?:us\$|rs\.?|inr|usd|eur(?:os?)?|euros?|gbp|sgd|hkd|jpy|yen|cad|rupees|dollars|pounds|[₹$€£¥])"
# An amount: digits with , grouping (Indian 1,00,000 or Western 100,000), never
# part of "2nd"/"3rd"/"1st" or of a longer word.
_AMOUNT = r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?!\d)(?!(?:st|nd|rd|th)\b)"
_TOKEN = re.compile(rf"(?:(?<![a-z])(?P<before>{_CUR}))?\s*{_AMOUNT}\s*(?P<after>{_CUR}(?![a-z]))?", re.I)


def _clean(text: str) -> str:
    t = (text or "").replace("\xa0", " ")
    t = re.sub(r"(?<=\d)[oO]{3}\b", "000", t)          # "25ooo" -> "25000"
    t = re.sub(r"(\d)\.(\d{2},\d{3})", r"\1\2", t)      # "1.00,000" -> "1,00,000"
    return t


def _cur(token: str | None) -> str | None:
    return _CUR_WORDS.get(token.lower()) if token else None


def parse_stipend(text: str) -> dict | None:
    """Best (largest) figure in a stipend text, converted to INR a month.

    Returns {amount, currency, period ("month" | "day" | "unstated"), inr_month}
    or None when the text has no figure with a known currency ("Unspecified",
    "Unpaid", "Performance-based", "Through DAAD-WISE program").
    Several figures ("For MSc: 30000 INR/month, For BTech: 20000 INR/month", a
    range "INR 0-50,000", a base plus a performance bonus) give the largest
    base figure; an allowance in brackets is not stipend and is skipped.
    """
    t = _clean(text)
    curs = {_cur(m) for m in re.findall(_CUR, t, re.I)} - {None}
    best = None
    for m in _TOKEN.finditer(t):
        try:
            amount = float(m.group(2).replace(",", ""))
        except ValueError:
            continue
        if amount <= 0:
            continue
        if re.search(r"allowance|increment|bonus", t[max(0, m.start() - 30):m.start()], re.I):
            continue
        # The currency named right after the number wins ("$3000 CAD"), then the
        # one right before it, then the text's only currency ("INR 0-50,000").
        cur = _cur(m.group("after")) or _cur(m.group("before")) or (
            next(iter(curs)) if len(curs) == 1 else None)
        if cur not in INR_PER:
            continue
        tail = t[m.end():m.end() + 25].lower()
        if re.match(r"\s*(?:/|per|a)\s*day", tail) or re.match(r"\s*/\s*day", tail):
            period, mult = "day", 30
        elif "month" in tail or re.search(r"month", t, re.I):
            period, mult = "month", 1
        else:
            period, mult = "unstated", 1
        inr = amount * INR_PER[cur] * mult
        if best is None or inr > best["inr_month"]:
            best = {"amount": amount, "currency": cur, "period": period, "inr_month": inr}
    return best


def lakh(inr: float) -> str:
    """₹ in lakh with two decimals: 1,25,000 -> "₹1.25L"."""
    return f"₹{inr / 1e5:.2f}L"


_rows_cache: tuple[int, list[dict]] | None = None


def _stipend_rows() -> list[dict]:
    """Metadata of every blog chunk whose stipend text has a parseable figure."""
    global _rows_cache
    col = get_collection("blogs")
    n = col.count()
    if _rows_cache is not None and _rows_cache[0] == n:
        return _rows_cache[1]
    rows = []
    if n:
        for m in col.get(include=["metadatas"])["metadatas"]:
            raw = (m or {}).get("stipend") or ""
            if raw in ("", "Unspecified", "None"):
                continue
            p = parse_stipend(raw)
            if p:
                rows.append({**m, "_parsed": p})
    _rows_cache = (n, rows)
    return rows


def rank_stipends(min_inr: float = 0, year: str | None = None) -> list[dict]:
    """One entry per company (company_key), its highest offer first, ranked desc.

    Each entry: {name, best: {raw, role, year, source, url, parsed}, offers (distinct
    (raw, role, year) offers at or above min_inr, best first), n_offers}.
    Only internship (IAF) posts carry a stipend field, so this is internships only.
    """
    groups: dict[str, dict] = {}
    for m in _stipend_rows():
        if m.get("domain") not in (None, "internship"):
            continue
        if year and m.get("year") != year:
            continue
        p = m["_parsed"]
        if p["inr_month"] < min_inr:
            continue
        name = m.get("company") or "Unknown"
        g = groups.setdefault(company_key(name), {"names": set(), "offers": {}})
        g["names"].add(name)
        raw = re.sub(r"\s+", " ", m["stipend"].replace("\xa0", " ")).strip()
        key = (raw, m.get("role") or "", m.get("year") or "?")
        g["offers"].setdefault(key, {"raw": raw, "role": key[1], "year": key[2],
                                     "source": m.get("source") or "unknown",
                                     "url": m.get("url") or "", "parsed": p})
    out = []
    for g in groups.values():
        offers = sorted(g["offers"].values(), key=lambda o: (-o["parsed"]["inr_month"], o["year"]))
        out.append({"name": min(g["names"], key=len), "best": offers[0],
                    "offers": offers, "n_offers": len(offers)})
    out.sort(key=lambda e: (-e["best"]["parsed"]["inr_month"], e["name"].lower()))
    return out


def _fmt_offer(o: dict) -> str:
    p = o["parsed"]
    if p["currency"] == "INR" and p["period"] != "day":
        conv = f" (= {lakh(p['inr_month'])}/month)"
    else:
        conv = f" ≈ {lakh(p['inr_month'])}/month"
    flags = []
    if p["period"] == "day":
        flags.append("daily rate x30")
    if p["period"] == "unstated":
        flags.append("period not stated")
    if p["inr_month"] > CHECK_ABOVE_INR:
        flags.append("CHECK: may be a whole-internship total, verify on the post")
    return f"{o['raw']}{conv}" + (f" [{'; '.join(flags)}]" if flags else "")


def format_stipend_ranking(min_inr: float = 0, year: str | None = None,
                           top_n: int = 50) -> str:
    """Stipend-mode tool output: companies ranked by their highest stipend."""
    if get_collection("blogs").count() == 0:
        return "No results: the 'blogs' collection is empty (data not indexed yet)."
    ranked = rank_stipends(min_inr, year)
    scope = f"year {year}" if year else "all years"
    floor = f" of at least {lakh(min_inr)}/month" if min_inr else ""
    if not ranked:
        return (f"STIPEND MODE: no internship post ({scope}) lists a stipend{floor}. "
                f"Say so; do not guess.")
    top_n = max(1, top_n)
    shown = ranked[:top_n]
    n_offers = sum(e["n_offers"] for e in ranked)
    rates = ", ".join(f"1 {c} = ₹{r:g}" for c, r in INR_PER.items() if c != "INR")
    lines = [
        f"STIPEND MODE: exhaustive scan of the stipend field of every internship (IAF) post "
        f"({scope}). {len(ranked)} companies ({n_offers} distinct offers) have a stipend{floor}, "
        f"ranked by the highest offer each company made; "
        + (f"showing ALL {len(ranked)}." if len(shown) == len(ranked) else
           f"showing the top {len(shown)} of {len(ranked)}: tell the student how many more "
           f"there are and that they can ask for the full list.")
        + "\nFor the answer: keep this order and number; quote each original figure verbatim and "
        f"give the ₹ equivalent as approximate. Foreign currencies were converted at rough rates "
        f"({RATES_AS_OF}: {rates}) only so they can be ranked against INR. Items marked CHECK "
        f"are labelled per month in the post but are very large, so some may be totals for the "
        f"whole internship: say so rather than presenting them as certain monthly pay. "
        f"Stipends differ by year, role and degree (UG/PG); the figure shown is the largest one.",
    ]
    for i, e in enumerate(shown, 1):
        b = e["best"]
        seen, others = {(b["raw"], b["year"])}, []
        for o in e["offers"][1:]:                 # same figure for several roles: once
            if (o["raw"], o["year"]) not in seen:
                seen.add((o["raw"], o["year"]))
                others.append(o)
        more = ""
        if others:
            more = "\nOther offers: " + "; ".join(
                f"{o['raw']} ({o['year']})" for o in others[:2]) + (
                f"; +{len(others) - 2} more" if len(others) > 2 else "")
        lines.append(
            f"[{i}] company={e['name']} source={b['source']}\n"
            f"Stipend: {_fmt_offer(b)} | Role: {b['role'] or '?'} | Year: {b['year']}"
            + (f" | URL: {b['url']}" if b["url"] else "") + more)
    return "\n".join(lines)
