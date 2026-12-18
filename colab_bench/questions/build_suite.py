"""Build colab_bench/questions/suite.jsonl from three sources and print the counts.

  1. eval/questions.jsonl          the 92 questions of the Gemini eval (tier set below)
  2. new_questions.jsonl           43 benchmark questions written for this suite:
                                   multi-tool / cross-collection, year filters on past
                                   seasons, and resume-based ones with MADE-UP resumes
  3. converted_extra.jsonl         137 retrieval-gate questions (eval/*_extra.jsonl),
                                   turned into agent questions: the tool of the
                                   collection their gold passage is in is expected

Every expected fact (must_mention) in 2 and 3 was checked against the Chroma DB by
running the expected tools on the question (2026-12-18): see README "Question suite".
Run:  python colab_bench/questions/build_suite.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from bench.common import KNOWN_TOOLS, TOOL_COLLECTION  # noqa: E402

SMOKE = {"company_role_04", "cross_04", "multi_part_07", "timeline_01", "prep_03", "project_por_01",
         "policy_01", "negative_01", "resume_gate_01"}
CORE = {"company_role_01", "company_role_03", "company_role_07", "timeline_02", "timeline_04",
        "prep_01", "prep_05", "prep_06", "project_por_03", "project_por_04", "policy_02", "policy_04",
        "multi_part_01", "multi_part_02", "multi_part_03", "multi_part_04", "multi_part_06",
        "multi_part_08", "multi_part_09", "multi_part_10", "negative_02", "policy_one_job",
        "policy_jee_rank", "policy_intern_timeline_2026", "upsc_01", "abbrev_amex_01", "abbrev_gs_01",
        "cross_01", "cross_03", "cross_07", "cross_09", "cross_10", "cross_11", "cross_12", "cross_14",
        "cross_15", "cross_16", "cross_17"}

# Answer keys loosened for this suite only (eval/questions.jsonl stays as it is, so the
# Gemini eval keeps its baseline). The alternatives were looked up in what the expected
# tools return (2026-12-18).
KEY_OVERRIDES = {
    # the 2026-27 notice in the policies collection puts the internship process in July
    "timeline_01": {"must_mention": [], "must_mention_any": [["July", "August", "October"]]},
    "project_por_01": {"must_mention": [], "must_mention_any": [
        ["Kaggle", "machine learning", "predictive", "prediction", "classification", "regression",
         "time series", "forecasting"]]},
    # does not say internship or placement: either season's date is right
    "multi_part_01": {"must_mention_any": [["July", "August", "October", "November", "December"]]},
}


def read(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    base = read(ROOT / "eval" / "questions.jsonl")
    for q in base:
        q["tier"] = "smoke" if q["id"] in SMOKE else "core" if q["id"] in CORE else "full"
        q["source"] = "eval/questions.jsonl"
        q.update(KEY_OVERRIDES.get(q["id"], {}))
    new = read(HERE / "new_questions.jsonl")
    for q in new:
        q.setdefault("source", "colab_bench/questions/new_questions.jsonl")
    suite = base + new + read(HERE / "converted_extra.jsonl")
    ids = [q["id"] for q in suite]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for q in suite:
        tools = set(q.get("expected_tools", [])) | {t for g in q.get("expected_any", []) for t in g} \
            | set(q.get("forbidden_tools", [])) | set(q.get("expected_args", {}))
        assert tools <= KNOWN_TOOLS, (q["id"], tools - KNOWN_TOOLS)
    order = {"smoke": 0, "core": 1, "full": 2}
    suite.sort(key=lambda q: order[q["tier"]])  # smoke first, so a cut-short run has the smoke set
    with open(HERE / "suite.jsonl", "w", encoding="utf-8") as f:
        for q in suite:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    def n_tools(q):
        return len(q.get("expected_tools", [])) + len(q.get("expected_any", []))
    print(f"suite.jsonl: {len(suite)} questions")
    for tier in ("smoke", "core", "full"):
        sel = [q for q in suite if order[q["tier"]] <= order[tier]]
        cov = Counter(TOOL_COLLECTION[t] for q in sel for t in
                      set(q.get("expected_tools", [])) | {t for g in q.get("expected_any", []) for t in g})
        print(f"  {tier:5}: {len(sel):3} questions, {sum(n_tools(q) >= 2 for q in sel):3} multi-tool, "
              f"{sum(bool(q.get('expected_args')) for q in sel):2} with argument checks, "
              f"{sum(bool(q.get('resume_text')) for q in sel):2} with a made-up resume | "
              + ", ".join(f"{k} {v}" for k, v in sorted(cov.items())))


if __name__ == "__main__":
    main()
