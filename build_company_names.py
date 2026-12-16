"""Build data/company_names.json: one entry per company across every tool.

    python build_company_names.py

Blogs, resumes, internships and placements each write company names their own way
("LTIMindtree" / "LTM", "Schlumberger" / "SLB"). This reads the names from the
index (read-only) and groups the spellings of one firm:

  automatically   same name once legal words, case and punctuation are ignored
  MERGE           the same firm under different names, checked by hand
  MAYBE           probably related, but a person must decide. These are written to
                  the file as `maybe` and are NOT treated as the same company.

USER_NAMES are short names students type. careergpt/companies.py reads the file.
"""
import json
import re
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "company_names.json"
TOOLS = {"internships": "internship_companies", "placements": "placement_companies",
         "blogs": "blogs", "resumes": "resumes"}

_LEGAL = re.compile(r"\b(private|pvt|limited|ltd|llp|llc|inc|corp|corporation|co|company|india|the|plc|bv)\b")
# Blog "company" values that are really post titles.
_TITLE = re.compile(r"\b(jafs?|iafs?|shortlist|schedule|tests?|reminder|announcement|placements?|season|"
                    r"internships?|form|updates?|mock|cutoff|deadline|session|workshop|webinar|talk|notice|"
                    r"registration|framework|interviews?|unspecified|unknown|20\d\d)\b", re.I)

# entry name -> pattern for the other names of the SAME firm
MERGE = {
    "AB InBev": r"ab inbev", "Accenture": r"accenture(?! japan)", "Accordion": r"accordion",
    "Adobe": r"adobe", "Akasa Air": r"akasa", "Algoquant Fintech": r"algoquant", "Amazon": r"amazon",
    "Arpwood Capital": r"arpwood", "Atlassian": r"atlassian", "AuxoAI": r"auxo ?ai",
    "Avendus Capital": r"avendus", "Axxela": r"axxela", "Ayaan Autonomous Systems": r"ayaan",
    "Baring Private Equity": r"baring private", "Boston Consulting Group": r"boston consulting",
    "C-DAC": r"c-?dac|centre for development of advanced computing",
    "C-DOT": r"c-?dot|centre for development of telematics",
    "Cadence Design Systems": r"cadence", "Caltech": r"caltech", "CBRE": r"cbre", "Cisco": r"cisco",
    "Citi": r"citi( bank.*| \(.*)?$", "CleanMax": r"cleanmax", "Coupa Software": r"coupa",
    "DE Shaw": r"d\.? ?e\.? ?shaw", "Da Vinci Derivatives": r"da vinci",
    "Dynamic Technology Lab": r"dynamics? technolog(y|ies) labs?", "Flipkart": r"flipkart",
    "Flowserve": r"flowserve", "Fujitsu Research": r"fujitsu research", "Glean": r"glean",
    "Google": r"google", "Graviton Research Capital": r"graviton", "Hero MotoCorp": r"hero moto",
    "Hindustan Unilever": r"hindustan unilever|hul$", "ICICI Lombard": r"icici lombard",
    "IDFC First Bank": r"idfc", "IMC Trading": r"imc\b", "ideaForge": r"ideaforge",
    "IvyCap Ventures": r"ivycap", "KLA": r"kla\b", "Larsen & Toubro": r"larsen",
    "LEK Consulting": r"l\.?e\.?k\b", "Mathworks": r"mathworks", "Maven Magnet": r"maven ?mag",
    "Micron Technology": r"micron\b", "Microsoft": r"microsoft", "Morgan Stanley": r"morgan stanley",
    "Motilal Oswal": r"motilal", "Nanosniff Technologies": r"nanosniff", "NatWest Group": r"natwest",
    "Navi": r"navi\b(?! mumbai)", "Nikko": r"nikko", "Niva Bupa Health Insurance": r"niva bupa",
    "NK Securities": r"nk securities", "NoBroker": r"nobroker",
    "Nomura Research Institute": r"nomura research", "NVIDIA": r"nvidia",
    "Ola": r"ola ?(\(|found|$)", "Plutus Research": r"plutus", "Procter & Gamble": r"procter",
    "Prodigal Technologies": r"prodigal", "PwC US": r"pwc us", "Pureplay Skin Sciences (Plum)": r"pureplay|plum$",
    "ExxonMobil": r"exxon", "JP Morgan Chase": r"jp ?morgan", "Quadeye": r"quadeye", "Qualcomm": r"qualcomm", "QuantBox Research": r"quantbox",
    "Qube Research & Technologies": r"qube research|qrt$", "Reliance Industries": r"reliance in",
    "Risa Labs": r"risa labs", "SLB (Schlumberger)": r"slb|schlumberger", "Sigmoid": r"sigmoid",
    "Sony Japan": r"sony (japan|group ?\[japan)", "Tower Research Capital": r"tower research",
    "Virtusa": r"virtusa", "Walmart Global Tech India": r"walmart", "Walter P Moore": r"walter p",
    "Willings": r"willings",
}
# entry name -> (pattern of possibly related names, question for the reviewer)
MAYBE = {
    "LTM": (r"lti ?mindtree", "Is LTM the new name of LTIMindtree?"),
    "Citadel Securities": (r"citadel$", "Citadel and Citadel Securities are separate firms. Which one do these resumes mean?"),
    "KPMG": (r"kpmg ", "Is this the same recruiter as plain KPMG?"),
    "McKinsey & Company": (r"mckinsey (ccn|knowledge)", "Should McKinsey CCN / Knowledge Centre stay separate from McKinsey & Company?"),
    "Deloitte Consulting": (r"deloitte( india)?$", "Same recruiter as Deloitte / Deloitte India?"),
    "Deutsche Bank": (r"deutsche india", "Is Deutsche India the bank's own hiring entity?"),
    "EY": (r"ey (global|parthenon)", "Should EY GDS and EY Parthenon count as EY?"),
    "Geminus Group": (r"geminus (tech|soft)", "Same firm as Geminus Tech / Geminus Software?"),
    "Honda R&D": (r"honda$", "Does plain Honda mean Honda R&D?"),
    "ICICI Bank": (r"icici$", "Does plain ICICI mean ICICI Bank?"),
    "JSW Steel": (r"jsw$", "Does plain JSW mean JSW Steel?"),
    "L&T Finance": (r"l&t financial", "Same firm as L&T Financial Services?"),
    "Larsen & Toubro": (r"l&t$", "Does plain L&T mean Larsen & Toubro?"),
    "Marsh": (r"marsh .*mclennan", "Same recruiter as Marsh McLennan?"),
    "Reliance Industries": (r"reliance$", "Does plain Reliance mean Reliance Industries?"),
    "Samsung": (r"samsung .+", "Which Samsung unit is the plain 'Samsung' posting?"),
    "Siemens": (r"siemens (tech|energy)", "Should Siemens Technology / Siemens Energy stay separate?"),
    "TransUnion Global": (r"transunion cibil", "Should TransUnion Global and TransUnion CIBIL stay separate?"),
    "YCP": (r"ycp auctus", "Same firm as YCP Auctus?"),
    "Infosys Consulting": (r"infosys( limited| ltd)?$", "Same recruiter as Infosys?"),
    "Amperehour Solar Technology": (r"amperehour energy", "Same firm as AmpereHour Energy?"),
    "Hilti Technology": (r"hilti (tech$|technological|manufact)", "Are these Hilti units one recruiter?"),
    "YPoint Combinator": (r"$^", "Is this Y Combinator, or a different firm? The portal spells it this way."),
}
USER_NAMES = {
    "American Express": ["Amex"], "Bank of America": ["BofA"], "Boston Consulting Group": ["BCG"],
    "McKinsey & Company": ["McKinsey", "McK"], "Goldman Sachs": ["GS", "Goldman"], "Hudson River Trading": ["HRT"],
    "Hindustan Unilever": ["HUL", "Unilever"], "Qube Research & Technologies": ["QRT"],
    "Procter & Gamble": ["P&G", "PnG"], "Larsen & Toubro": ["L&T"], "Reliance Industries": ["RIL"],
    "Reliance Jio": ["Jio"], "Eternal (Zomato)": ["Zomato", "Eternal"], "Paytm": ["One97"],
    "The Walt Disney Company": ["Disney", "Walt Disney"], "SLB (Schlumberger)": ["Schlumberger"],
    "DE Shaw": ["D. E. Shaw", "DESCO"], "British Petroleum": ["BP"], "Engineers India": ["EIL"],
    "Bharat Electronics": ["BEL"], "Texas Instruments": ["TI"],
    "C-DAC": ["CDAC"], "C-DOT": ["CDOT"], "Pureplay Skin Sciences (Plum)": ["Plum"],
    "People Interactive": ["Shaadi.com"], "The Energy and Resources Institute": ["TERI"],
    "JLL": ["Jones Lang LaSalle"], "ExxonMobil": ["Exxon"], "Niva Bupa Health Insurance": ["Niva Bupa"],
    "Pocket FM": ["PocketFM"], "L'Oreal": ["Loreal"], "JP Morgan Chase": ["JPMC", "JP Morgan", "JPM"],
    "Walmart Global Tech India": ["Walmart"], "PwC US": ["PwC"], "QuantBox Research": ["QuantBox"],
    "Alvarez & Marsal": ["A&M"], "Da Vinci Derivatives": ["Da Vinci"], "IMC Trading": ["IMC"],
}


def _light(name: str) -> str:
    s = re.sub(r"[\(\[].*?[\)\]]", " ", name).lower().replace("&", " and ").replace(".", "").replace("'", "")
    words = re.findall(r"[a-z0-9]+", _LEGAL.sub(" ", s))
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w != "and"]
    return "".join(words) or re.sub(r"\W", "", name.lower())


def _matches(pattern: str, name: str) -> bool:
    return re.match(rf"(?:{pattern})", " ".join(name.lower().split())) is not None


def build(names: dict[str, Counter]) -> list[dict]:
    """names: tool -> Counter(company value). Returns the entries, new seasons first."""
    groups: dict[str, dict] = {}
    for tool in TOOLS:                      # internships first: their names are the cleaned ones
        for name, _n in names.get(tool, Counter()).most_common():
            if tool in ("blogs", "resumes") and _TITLE.search(name):
                continue
            entry = next((e for e, p in MERGE.items() if _matches(p, name)), None)
            g = groups.setdefault(f"={entry}" if entry else _light(name), {"name": entry or name})
            g.setdefault(tool, []).append(name)
    out = []
    for g in groups.values():
        for e, (pattern, ask) in MAYBE.items():
            if g["name"] == e:
                g["maybe"] = sorted({n for o in groups.values() if o is not g for t in TOOLS
                                     for n in o.get(t, []) if _matches(pattern, n)})
                g["question"] = ask
        g["user_names"] = USER_NAMES.get(g["name"], [])
        out.append(g)
    return sorted(out, key=lambda g: (not ("internships" in g or "placements" in g), g["name"].lower()))


def main() -> None:
    from careergpt.store import get_collection
    names = {}
    for tool, key in TOOLS.items():
        metas = get_collection(key).get(include=["metadatas"])["metadatas"]
        names[tool] = Counter(m["company"] for m in metas if m.get("company"))
    entries = build(names)
    OUT.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    season = sum("internships" in e or "placements" in e for e in entries)
    print(f"wrote {len(entries)} companies to {OUT} ({season} in the 2026-27 tools, "
          f"{sum(bool(e.get('question')) for e in entries)} with a question to settle)")
    unused = [n for n in (*MERGE, *MAYBE, *USER_NAMES) if n not in {e["name"] for e in entries}]
    if unused:
        print("names in this script that match no company:", ", ".join(sorted(set(unused))))


if __name__ == "__main__":
    main()
