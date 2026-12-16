"""Add the CareerGPT fields to a placement chunk export before ingest.py.

    python prep_placements.py PATH\\iitb_placement_2026_autumn_chunks.jsonl --out PATH\\placement.prepared.jsonl
    python ingest.py PATH\\placement.prepared.jsonl --collection placement_companies --re-embed

Chunk text and ids stay as exported. Metadata changes:

  company        short display name, one per company_key. Names the automatic
                 clean-up gets wrong are set in data/placement_2026_company_map.json.
                 The portal's own name is kept as `company_name`.
  cities         where the JOB is, read from `location` with spellings unified
                 ("Banglore", "BENGALURU" -> Bangalore). The portal's `city` field is
                 often the company's office address (jobs in Bangalore marked "Palo
                 Alto"), so it is not used.
  academic_year  "2026-27" (--academic-year)
  domain         "placement"
  source         "Placement portal 2026-27 / COMPANY / ROLE": the citation shown.
                 The exported value is kept as `source_original`.

Safe to re-run on a new export: ids are the exporter's, so ingest upserts.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

_SUFFIX = re.compile(r"[\s,.]*\b(private|pvt|limited|ltd|llp|inc)\b[\s,.]*$", re.IGNORECASE)

# First pattern that should win comes first; every match in a location counts.
_PLACES = [
    ("PAN India", r"\bpan[- ]?india\b|\bacross india\b|\boffice in india\b|^\s*india\s*$"),
    ("Remote", r"\bremote\b"),
    ("Navi Mumbai", r"\bnavi mumbai\b"),
    ("Mumbai", r"(?<!navi )\bmumbai\b|\baxis house\b"),
    ("Bangalore", r"\b(?:bengaluru|bangalore|banglore|benagluru|benguluru|bagalore)\b"),
    ("Hyderabad", r"\bhyd(?:erabad)?\b"),
    ("Pune", r"\bpune\b"),
    ("Chennai", r"\bchennai\b"),
    ("Gurgaon", r"\b(?:gurgaon|gurugram|ggm)\b"),
    ("Noida", r"\bnoida\b"),
    ("Delhi NCR", r"\bncr\b"),
    ("Delhi", r"\bdelhi\b(?! ncr)"),
    ("Kolkata", r"\bkolkata\b"),
    ("Ahmedabad", r"\bahmeda?bad\b|\bsanand\b"),
    ("Gandhinagar", r"\bgift city\b|\bgandhinagar\b"),
    ("Nashik", r"\b(?:nashik|nahsik)\b"),
    ("Bhubaneswar", r"\bbhubanesh?war\b"),
    ("Gujarat", r"\bguja?rat\b"),
    ("West Africa", r"\bwest afric[ae]\b"),
] + [(p, rf"\b{p.lower()}\b") for p in (
    "Nagpur", "Thane", "Jaipur", "Lucknow", "Jamnagar", "Kolhapur", "Indore", "Surat", "Vapi",
    "Vadodara", "Dharwad", "Raipur", "Coimbatore", "Krishnagiri", "Goa", "Guwahati",
    "Singapore", "Dubai", "Bahrain", "Tokyo", "Utsunomiya", "Palo Alto")]


def job_cities(location: str) -> str:
    """"Bengaluru / Krishnagiri, TN" -> "Bangalore, Krishnagiri"."""
    # "Noida (Delhi NCR)" is Noida: the bracket only says where Noida is.
    loc = re.sub(r"\(delhi nc.*$", "", (location or "").lower())
    found = [name for name, pat in _PLACES if re.search(pat, loc)]
    return ", ".join(found) or "Not fixed"


def short_name(name: str) -> str:
    s = re.sub(r"\[.*?\]|\(.*?\)", " ", name or "")
    while _SUFFIX.search(s):
        s = _SUFFIX.sub("", s)
    s = re.sub(r"\s+India$", "", " ".join(s.split()))
    return s.strip(" ,.") or name


def prepare(rec: dict, names: dict[str, str], academic_year: str) -> dict:
    md = dict(rec.get("metadata") or {})
    md.setdefault("company_name", md.get("company", ""))
    company = names.get(md.get("company_key", "")) or short_name(md["company_name"])
    what = {"company_profile": "company profile",
            "company_pdf": "company PDF"}.get(md.get("section"), md.get("role", ""))
    if md.get("source") and "source_original" not in md:
        md["source_original"] = md["source"]
    if md.get("location"):
        md["cities"] = job_cities(md["location"])
    md.update({"company": company, "academic_year": academic_year, "domain": "placement",
               "source": " / ".join(x for x in (f"Placement portal {academic_year}", company, what) if x)})
    return {**rec, "metadata": md}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path")
    ap.add_argument("--out", help="default: INPUT.prepared.jsonl")
    ap.add_argument("--map", default=str(ROOT / "data" / "placement_2026_company_map.json"))
    ap.add_argument("--academic-year", default="2026-27")
    args = ap.parse_args()
    names = json.loads(Path(args.map).read_text(encoding="utf-8"))
    src = Path(args.path)
    out = Path(args.out) if args.out else src.with_suffix(".prepared.jsonl")
    companies: dict[str, set[str]] = {}
    unplaced: set[str] = set()
    n = 0
    with src.open(encoding="utf-8") as fin, out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = prepare(json.loads(line), names, args.academic_year)
            md = rec["metadata"]
            companies.setdefault(md["company"], set()).add(md.get("company_key", ""))
            if md.get("cities") == "Not fixed":
                unplaced.add(md["location"])
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} records from {len(companies)} companies to {out}")
    for c, keys in companies.items():
        if len(keys) > 1:
            print(f"  note: {c} covers several portal companies: {', '.join(sorted(keys))}")
    if unplaced:
        print(f"  locations with no city (stored as 'Not fixed'): {'; '.join(sorted(unplaced))}")


if __name__ == "__main__":
    main()
