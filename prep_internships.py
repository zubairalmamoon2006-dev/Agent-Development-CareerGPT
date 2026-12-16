"""Add the CareerGPT fields to an internship chunk export before ingest.py.

    python prep_internships.py PATH\\internship_2026_chunks_final.jsonl
    python ingest.py PATH\\internship_2026_chunks_final.prepared.jsonl --collection internship_companies --re-embed

Only ADDS metadata; chunk text, ids and every existing field stay as exported
(the original `source` is kept as `source_original`):

  company        short display name from data/internship_2026_company_map.json
                 (company_key -> name; the spelling the placement blogs use where
                 the firm is in them). Unmapped keys fall back to company_name
                 without legal suffixes and are listed, so add them to the map.
  academic_year  "2026-27" (--academic-year): the season label blogs use.
  domain         "internship"
  source         "Internship portal 2026-27 / COMPANY / ROLE" (company_info
                 chunks: ".../ company info"): the citation the agent shows.

Safe to re-run on a new export: ids are the exporter's, so ingest upserts.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_NOISE = re.compile(r"\[.*?\]|\(.*?\)|\b(private|pvt|limited|ltd|llp|llc|inc|india|"
                    r"b\.?v|pte|sg)\b\.?", re.IGNORECASE)


def short_name(company_name: str) -> str:
    return " ".join(_NOISE.sub(" ", company_name or "").split()) or company_name


def prepare(rec: dict, names: dict[str, str], academic_year: str, unmapped: set) -> dict:
    md = dict(rec.get("metadata") or {})
    key = md.get("company_key", "")
    company = names.get(key)
    if not company:
        company = short_name(md.get("company_name", key))
        unmapped.add(f"{key} -> {company}")
    what = "company info" if md.get("section") == "company_info" else md.get("role", "")
    if md.get("source") and "source_original" not in md:
        md["source_original"] = md["source"]
    md.update({"company": company, "academic_year": academic_year, "domain": "internship",
               "source": " / ".join(x for x in (f"Internship portal {academic_year}", company, what) if x)})
    return {**rec, "metadata": md}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path")
    ap.add_argument("--out", help="default: INPUT.prepared.jsonl")
    ap.add_argument("--map", default=str(ROOT / "data" / "internship_2026_company_map.json"))
    ap.add_argument("--academic-year", default="2026-27")
    args = ap.parse_args()
    names = json.loads(Path(args.map).read_text(encoding="utf-8"))
    src = Path(args.path)
    out = Path(args.out) if args.out else src.with_suffix(".prepared.jsonl")
    unmapped: set[str] = set()
    n = 0
    with src.open(encoding="utf-8") as fin, out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if line.strip():
                fout.write(json.dumps(prepare(json.loads(line), names, args.academic_year, unmapped),
                                      ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} records to {out}")
    if unmapped:
        print(f"{len(unmapped)} company_key(s) not in {args.map}; used cleaned names:")
        for u in sorted(unmapped):
            print("  ", u)


if __name__ == "__main__":
    main()
