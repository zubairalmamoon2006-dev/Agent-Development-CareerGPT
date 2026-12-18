"""Paths, file helpers and statistics shared by the benchmark modules."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]          # colab_bench/
ROOT = BENCH_DIR.parent                                    # repo root
QUESTIONS_DIR = BENCH_DIR / "questions"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

TOOL_COLLECTION = {
    "search_placement_blogs": "blogs",
    "search_career_booklets": "booklets",
    "search_resume_patterns": "resumes",
    "search_institute_policies": "policies",
    "search_internship_companies": "internship_companies",
    "search_placement_companies": "placement_companies",
    "load_user_resume": "(uploaded resume)",
}
KNOWN_TOOLS = set(TOOL_COLLECTION)


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass  # a line cut off when a Colab session died mid-write
    return out


def append_jsonl(path: str | Path, rec: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def pct(values, q: float):
    vals = sorted(v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v)))
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 3)


def mean(values):
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def rate(n: int, d: int):
    return round(n / d, 3) if d else None
