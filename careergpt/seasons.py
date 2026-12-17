"""Seasons, internship vs placement, and which tool holds which year.

The 2026-27 postings live in search_internship_companies and
search_placement_companies; the blogs hold earlier years only. Students rarely
type "2025-26": they say "this season", "last year", "how has it grown". Leaving
that to the model gave answers with no year, or last year's stipend presented as
today's. So it is worked out here, in code:

  read_question(q)  time words -> academic years, internship / placement, and
                    what is asked (pay, CPI, deadline, minor, rules, trend)
  turn_note(q)      the result as a short note added to the prompt for the turn,
                    with the tools that hold each named company
  check_answer(..)  what a finished answer still gets wrong (used by the
                    grounding check, which asks for one rewrite)
  window(..)        "mid July to early August 2026" instead of exact past dates
"""
import re
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

from .config import BLOG_FIRST_YEAR, CURRENT_SEASON

_START = int(CURRENT_SEASON[:4])
_IST = timezone(timedelta(hours=5, minutes=30))


def label(start: int) -> str:
    """2025 -> "2025-26"."""
    return f"{start}-{(start + 1) % 100:02d}"


PAST_SEASONS = [label(y) for y in range(BLOG_FIRST_YEAR, _START)]

# Printed with the results of both 2026-27 tools.
CPI_NOTE = ("'No CPI cutoff listed' only means the portal lists none, NOT that low CPIs are "
            "selected: say so and suggest asking seniors who applied.")
WINDOW_NOTE = ("Give application dates as the window in months and say to expect a similar "
               "window next season, not the same dates.")

_NUM = {"two": 2, "three": 3, "four": 4, "five": 5, "couple of": 2, "few": 3}
_N = r"(\d|two|three|four|five|few|couple of)"
_UNIT = r"(?:academic |placement |internship |intern |recruitment |hiring )?(?:years?|seasons?|cycles?|sessions?|batch)"
_CURRENT = re.compile(rf"\b(?:(?:this|current|ongoing|present|latest|running) {_UNIT}|this time|currently|"
                      r"right now|nowadays|these days|at present|as of now|so far|(?:is+|abhi) (?:saal|baar))\b", re.I)
_LAST2 = re.compile(rf"\b(?:last to last {_UNIT}|{_UNIT} before last|pichh?le se pichh?l[ei] (?:saal|baar))\b", re.I)
_LAST = re.compile(rf"\b(?:(?:last|previous|prior|preceding|past) {_UNIT}|last time|year ago|"
                   r"pichh?l[ei] (?:saal|baar))\b", re.I)
_LAST_N = re.compile(rf"\b(?:last|past|previous|recent) {_N} {_UNIT}", re.I)
_AGO = re.compile(rf"\b{_N} {_UNIT} (?:ago|back|earlier)\b", re.I)
_PAST = re.compile(r"\b(?:(?:previous|past|earlier|older|prior|recent|other|preceding) (?:academic |placement |internship )?"
                   r"(?:years|seasons|batches|records|data)|older|historical(?:ly)?|in the past|"
                   r"history|back then|seniors got|used to)\b", re.I)
_TREND = re.compile(r"\b(?:trends?|year[- ](?:on|over|by|wise)[- ]?(?:year)?|yoy|over the (?:years|seasons|last)|"
                    r"across (?:the )?(?:years|seasons)|(?:every|each) (?:year|season)|evol(?:ved|ution)|"
                    r"since 20\d\d|compared? (?:to|with) (?:last|previous|earlier)|(?:vs|versus) last)\b", re.I)
# Only a trend when pay, CPI or a company is being discussed ("increase my chances" is not).
_TREND_WEAK = re.compile(r"\b(?:growth(?! source)|grown|grew|increas\w+|decreas\w+|hike[ds]?|risen|rising|rose|"
                         r"fallen|dropp(?:ed|ing)|chang(?:ed|es|ing)|progression|usually|typically|generally|"
                         r"consistent(?:ly)?|patterns?|average over)\b", re.I)
_NEXT = re.compile(rf"\b(?:(?:next|coming|upcoming|following) {_UNIT}|agl[ei] (?:saal|baar))\b", re.I)
_SPAN = re.compile(r"\b(20\d\d)\s*[-–/]\s*(?:20)?(\d\d)\b")
_YEAR = re.compile(r"(?<![\d,.-])(20[12]\d)(?![\d,]|\s*[-–/]\s*\d|\.\d)")

_INTERN = re.compile(r"\b(?:interns?|internships?|interning|stipends?|iaf)\b", re.I)
_PLACE = re.compile(r"\b(?:placements?|placed|full[- ]?time|jobs?|ctc|packages?|lpa|jaf|fte)\b", re.I)
_PAY = re.compile(r"\b(?:stipends?|ctc|packages?|salar(?:y|ies)|compensation|pay(?:s|ing)?|paid|lpa|"
                  r"how much (?:does|do|did|will))\b", re.I)
_CPI = re.compile(r"\b(?:cpi|cgpa|gpa|cut-?offs?)\b", re.I)
_DEADLINE = re.compile(r"\b(?:deadlines?|last date|apply by|clos(?:e|es|ing)|opens?|opening date|"
                       r"application (?:window|period|date)s?|when (?:does|do|did|will|is|are|can|should))\b", re.I)
_MINOR = re.compile(r"\b(?:minors?|c-? ?minds)\b", re.I)
_RULE = re.compile(r"\b(?:rules?|polic(?:y|ies)|allowed|permitted|penalt(?:y|ies)|debar\w*|deregist\w*|"
                   r"registration|register|verif\w+|ppos?|pre-?placement offers?|withdraw\w*|declin\w+|"
                   r"one (?:student|job)|off-?campus|placement office|incentive points?|can i (?:still )?apply|"
                   r"eligible to (?:register|sit))\b", re.I)


def minor_choices(question: str) -> list[str]:
    """eligible_minor values that cover the minors named in the question.

    "CMinDS minor or CS minor" -> ["CS or DS"]; a question that says only "minor"
    also gets both, since those are the two minors the postings name most."""
    from .eligibility import minors_in
    q = re.sub(r"\s*(?:,|&|\band\b)\s*", " or ", question or "", flags=re.I)
    named = minors_in(q)
    if re.search(r"\bc-? ?minds\b", q, re.I):
        named.add("DS")
    if not named or {"CS", "DS"} <= named:
        return ["CS or DS"] + sorted(named - {"CS", "DS"})
    return sorted(named)


@dataclass
class Reading:
    current: bool = False
    years: list = field(default_factory=list)      # past / explicit seasons named, oldest first
    future: bool = False
    trend: bool = False
    tracks: tuple = ()                             # ("internship",), ("placement",) or () = not said
    pay: bool = False
    cpi: bool = False
    deadline: bool = False
    minor: bool = False
    rule: bool = False
    said: list = field(default_factory=list)       # "'last year' = 2025-26"

    @property
    def past(self) -> list:
        return [y for y in self.years if y < CURRENT_SEASON]


def read_question(question: str, has_company: bool = False) -> Reading:
    q = question or ""
    r = Reading()
    r.pay, r.cpi = bool(_PAY.search(q)), bool(_CPI.search(q))
    r.deadline, r.minor, r.rule = bool(_DEADLINE.search(q)), bool(_MINOR.search(q)), bool(_RULE.search(q))
    plain = re.sub(r"\bpre-?placement offers?\b", " ", q, flags=re.I)
    r.tracks = tuple(t for t, rx in (("internship", _INTERN), ("placement", _PLACE)) if rx.search(plain))
    years: set[str] = set()

    def note(words: str, got: list[str]) -> None:
        years.update(got)
        r.said.append(f"'{' '.join(words.split())}' = {', '.join(got)}")

    rest = q
    for m in _SPAN.finditer(q):
        if int(m.group(2)) == (int(m.group(1)) + 1) % 100:
            years.add(label(int(m.group(1))))
    rest = _SPAN.sub(" ", rest)
    for rx, kind in ((_LAST_N, "n"), (_AGO, "ago"), (_LAST2, "last2"), (_LAST, "last"), (_CURRENT, "now"),
                     (_NEXT, "next")):
        for m in rx.finditer(rest):
            w = m.group(0)
            if kind in ("n", "ago"):
                n = _NUM.get(m.group(1).lower()) or int(m.group(1))
                if not n:
                    continue
                note(w, [label(y) for y in range(_START - n, _START)] if kind == "n" else [label(_START - n)])
                r.trend = r.trend or (kind == "n" and n > 1)
            elif kind == "last2":
                note(w, [label(_START - 2)])
            elif kind == "last" and not w.lower().endswith(("years", "seasons", "cycles", "sessions")):
                note(w, [label(_START - 1)])
            elif kind == "now":
                note(w, [CURRENT_SEASON])
            elif kind == "next":
                r.future = True
                r.said.append(f"'{w}' = {label(_START + 1)}")
        if kind != "last":
            rest = rx.sub(" ", rest)
        else:
            rest = rx.sub(lambda m: m.group(0) if m.group(0).lower().endswith("s") else " ", rest)
    for m in _YEAR.finditer(rest):                 # a bare year: the season that starts in it
        y = int(m.group(1))
        if BLOG_FIRST_YEAR - 5 <= y <= _START:
            note(m.group(1), [label(y)])
        elif y == _START + 1:                      # "summer 2027 internship" is hired in 2026-27
            note(m.group(1), [CURRENT_SEASON])
    if _PAST.search(rest) and not [y for y in years if y < CURRENT_SEASON]:
        note(_PAST.search(rest).group(0), PAST_SEASONS)
    context = r.pay or r.cpi or has_company
    r.trend = r.trend or bool(_TREND.search(q)) or bool(context and _TREND_WEAK.search(q))
    if r.trend and not [y for y in years if y < CURRENT_SEASON]:
        years.update(PAST_SEASONS)
    r.current = CURRENT_SEASON in years or r.trend or not years
    r.years = sorted(years)
    return r


def _tool(track: str) -> str:
    return {"internship": "search_internship_companies", "placement": "search_placement_companies"}[track]


@lru_cache(maxsize=256)
def turn_note(question: str) -> str:
    """Prompt note for this question, or "" when there is nothing to add."""
    from .companies import companies_in_question
    if not (question or "").strip():
        return ""
    try:
        firms = companies_in_question(question)
    except Exception:            # index missing: the season rules still apply
        firms = []
    r = read_question(question, bool(firms))
    if not (firms or r.said or r.years or r.trend or r.pay or r.cpi or r.minor or r.rule or r.deadline):
        return ""
    tracks = r.tracks or ("internship", "placement")
    out = []
    if r.said:
        out.append("Time words: " + "; ".join(r.said) + ".")
    if r.rule:
        out.append("Looks rule based: call search_institute_policies and put the institute rule first. "
                   "Anything a posting or blog says differently goes below it, marked as that source's own.")
    list_by_minor = r.minor and not firms          # its own line below names the calls
    if (firms or r.pay or r.cpi or r.trend or r.years) and not list_by_minor:
        want = []
        if r.current:
            want.append(f"{CURRENT_SEASON}: " + " and ".join(_tool(t) for t in tracks))
        held = [y for y in r.past if y in PAST_SEASONS]
        if held:
            # Blog search filters on a year and on internship / placement written in the query.
            want.append(f"{', '.join(held)}: search_placement_blogs (write the year, e.g. "
                        f"\"{held[-1]}\", in the query; one search per year"
                        + ("" if r.tracks else ", once with 'internship' and once with 'placement'") + ")")
        if want:
            out.append("Where the seasons are: " + "; ".join(want) + ".")
    if r.years:
        gone = [y for y in r.years if y < PAST_SEASONS[0]]
        if gone:
            out.append(f"No records exist for {', '.join(gone)} (oldest is {PAST_SEASONS[0]}): say so.")
    if r.trend:
        out.append("TREND question: give one line per academic year, oldest first, taking past years from "
                   f"the blogs and {CURRENT_SEASON} from the new tools, internship and placement apart. "
                   "Mark a year with no figure as 'data not available'; never estimate it.")
    if not r.tracks and (firms or r.pay or r.cpi):
        out.append("The student did not say internship or placement: unless the conversation already "
                   "settled it, give both under separate headings that name the season, e.g. "
                   f"'Internship season {CURRENT_SEASON}' and 'Placement season {CURRENT_SEASON}'.")
    for e in firms[:6]:
        have = [f"{t}: {'YES, as ' + repr(e[k][0]) if e.get(k) else 'no posting'}"
                for t, k in ((f"internships {CURRENT_SEASON}", "internships"),
                             (f"placements {CURRENT_SEASON}", "placements"))]
        have.append(f"blogs (past years): {'YES, as ' + repr(min(e['blogs'], key=len)) if e.get('blogs') else 'none'}")
        have.append(f"resumes: {'YES, as ' + repr(min(e['resumes'], key=len)) if e.get('resumes') else 'none'}")
        line = f"Company {e['name']} - " + "; ".join(have) + "."
        if e.get("maybe"):
            line += (" Possibly related names, NOT confirmed as the same firm: "
                     + ", ".join(e["maybe"][:4]) + ". Keep them apart.")
        out.append(line)
    if firms:
        out.append("Use these names and only the tools that have the company; where it says 'no posting' "
                   "or 'none', tell the student the data is not available there.")
    if r.cpi:
        out.append("CPI: when no cutoff is listed, say the portal lists none, that this does not mean low "
                   "CPIs get selected, and suggest asking seniors who applied.")
    if r.minor:
        # No year named: every season counts. The model used to pick one year and one
        # minor by itself and lost 24 of 44 companies (FIXES_LOG #17).
        calls, held = [], [y for y in r.past if y in PAST_SEASONS]
        for m in minor_choices(question):
            if r.current and "internship" in tracks:
                calls.append(f"search_internship_companies(eligible_minor=\"{m}\") for {CURRENT_SEASON}")
            if m != "Statistics" and (held or not r.years):
                dom = f", domain=\"{tracks[0]}\"" if len(tracks) == 1 else ""
                for y in held or [""]:
                    calls.append(f"search_placement_blogs(eligible_minor=\"{m}\"{dom}, year=\"{y}\") for "
                                 + (y or f"all of {', '.join(PAST_SEASONS)} at once"))
        if calls:
            out.append("If the student asks which companies take a minor, "
                       + ("no year was named, so cover EVERY season: " if not r.years else "")
                       + "make all of these calls, with these arguments: " + "; ".join(calls)
                       + ". Then name every company they return, under its season.")
        out.append("Minors decide who may APPLY: write 'open to' or 'eligible to apply', never that the "
                   "company 'accepted' or 'selected' these students.")
        if r.current and "placement" in tracks:
            out.append(f"The {CURRENT_SEASON} placement postings do not mention minors: say it is not given.")
    if r.future or (r.deadline and (firms or r.tracks)):
        out.append("Dates of companies: give the window in months, name the season, and say to expect a "
                   "similar window next season. Official institute deadlines stay exact.")
    return ("\n--- FOR THIS QUESTION (worked out in code; follow it) ---\n"
            f"Current season: {CURRENT_SEASON}.\n" + "\n".join(f"- {x}" for x in out)
            + "\n--- END ---\n") if out else ""


# --- application windows ------------------------------------------------------ #

def _day(value) -> date | None:
    if not value:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, _IST).date()
    s = str(value)
    try:
        if "T" in s:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(_IST).date()
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _part(d: date) -> str:
    return "early" if d.day <= 10 else "mid" if d.day <= 20 else "late"


def window(opens, closes, today: date | None = None) -> str:
    """"mid July to early August 2026"; the exact closing date only while still open."""
    a, b = _day(opens), _day(closes)
    if not b:
        return "application dates not stated"
    if b >= (today or datetime.now(_IST).date()):
        return f"applications open until {b:%Y-%m-%d}"
    a = a if a and a <= b else b
    end = f"{b:%B %Y}"
    if (a.year, a.month) == (b.year, b.month):
        span = f"{_part(b)} {end}" if _part(a) == _part(b) else f"{_part(a)} to {_part(b)} {end}"
    else:
        span = f"{_part(a)} {a:%B}{'' if a.year == b.year else f' {a.year}'} to {_part(b)} {end}"
    return f"applications in {span}"


# --- checks on a finished answer ---------------------------------------------- #
_MONEY = re.compile(r"(?:₹|\$|€|£|\b(?:inr|usd|eur|gbp|sgd|hkd|aud|aed|jpy|rs)\b)\s*\.?\s*\d|\d\s*(?:lpa|lakhs?|crores?|k?/month|per month)",
                    re.I)
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_EXACT = re.compile(rf"\b20\d\d-\d\d-\d\d\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\b|"
                    rf"\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?!\d)", re.I)
_NONE_CPI = re.compile(r"\bno (?:specific |minimum |explicit )?(?:cpi|cgpa|cut-?off)|"
                       r"(?:cpi|cut-?off)[^.\n]{0,40}\b(?:not|none|no)\b", re.I)


_NUMBER = re.compile(r"(?<![\w.,])\d[\d,]*(?:\.\d+)?(?![\d,]*\d)")
# "7.5-8.5 LPA" -> "7.5 LPA 8.5 LPA"
_RANGE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:[-–—]|to)\s*(?:₹|inr\s*)?(\d[\d,]*(?:\.\d+)?)\s*"
                    r"(lpa|lakhs?|l\b|crores?|cr\b)", re.I)
_SHORT = re.compile(r"(?<![\w.,])(\d[\d,]*(?:\.\d+)?)\s*(lpa|lakhs?|l\b|crores?|cr\b)", re.I)


def unknown_figures(answer: str, tool_text: str, question: str = "") -> list[str]:
    """Large figures in the answer that no retrieved passage contains.

    Catches a zero too many: "4,50,000" in the post copied as "4,500,000". Commas are
    ignored; "INR 2,175,000", "21.75 LPA" and "0.2175 crore" count as one figure."""
    def values(text: str) -> tuple[list[str], list[float]]:
        raw, vals = [], []
        text = _RANGE.sub(r"\1 \3 \2 \3", text)
        for m in _SHORT.finditer(text):
            raw.append(m.group(0))
            vals.append(float(m.group(1).replace(",", "")) * (1e7 if m.group(2).lower().startswith("cr") else 1e5))
        for m in _NUMBER.finditer(_SHORT.sub(" ", text)):
            v = float(m.group(0).replace(",", "").rstrip("."))
            if v >= 10_000:
                raw.append(m.group(0))
                vals.append(v)
        return raw, vals

    raw, vals = values(answer or "")
    known = sorted(set(values(f"{tool_text or ''}\n{question or ''}")[1]))
    bad = []
    for r, v in zip(raw, vals):
        i = bisect_left(known, v * 0.99)           # 1%: "about 23.6 LPA" for 23,59,500
        if not (i < len(known) and known[i] <= v * 1.01) and r not in bad:
            bad.append(r)
    return bad


def check_answer(question: str, answer: str, sources: set[str], tools: set[str]) -> list[str]:
    """Problems with seasons / tracks in a finished answer, as rewrite instructions.

    sources and tools are those of the current turn."""
    a = answer or ""
    intern = any(s.startswith("Internship portal") for s in sources)
    place = any(s.startswith("Placement portal") for s in sources)
    r = read_question(question)
    out = []
    if (intern or place) and _MONEY.search(a) and not re.search(
            rf"{_START}\s*[-–]\s*(?:20)?{(_START + 1) % 100}", a):
        out.append(f"Say which season each pay figure is from (the portal postings are {CURRENT_SEASON}).")
    if intern and _MONEY.search(a) and not re.search(r"\bintern", a, re.I):
        out.append("Say that the internship portal figures are for the internship season.")
    if place and _MONEY.search(a) and not re.search(r"\bplacement|full[- ]time", a, re.I):
        out.append("Say that the placement portal figures are for the placement season.")
    if r.rule and "search_institute_policies" in tools and not any(
            not re.match(r"(?:Internship|Placement) portal|placement_blog|.*resume repository", s) for s in sources):
        out.append("No institute policy passage was retrieved. Do not state an institute rule from memory: say "
                   "the rule could not be checked and to ask the Placement Office.")
    new = {"search_internship_companies", "search_placement_companies"} & tools
    blogs = "search_placement_blogs" in tools
    if r.trend and (r.pay or r.cpi) and bool(new) != blogs:
        out.append("This is a trend question but only "
                   + ("past years" if blogs else f"{CURRENT_SEASON}") + " was searched. Call "
                   + ("search_internship_companies / search_placement_companies for " + CURRENT_SEASON if blogs
                      else "search_placement_blogs for " + ", ".join(r.past or PAST_SEASONS))
                   + " too, then compare year by year.")
    if r.cpi and (intern or place) and _NONE_CPI.search(a) and "senior" not in a.lower():
        out.append("Where no CPI cutoff is listed, add that this does not mean low CPIs are selected and "
                   "suggest asking seniors.")
    # Official institute dates stay exact, so with the policy tool only lines about
    # applications to a company count.
    lines = a.splitlines() if "search_institute_policies" in tools else [a]
    if r.deadline and (intern or place) and any(
            _EXACT.search(x) and "open until" not in x.lower()
            and (len(lines) == 1 or re.search(r"\bappl|portal", x, re.I)) for x in lines):
        out.append("Give past company application dates as a window in months (e.g. 'mid July to early "
                   "August 2026'), not exact days, and say to expect a similar window next season.")
    return out
