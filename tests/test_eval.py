"""Offline tests for the evaluation harness — no LLM, no API key, no network."""
import json
from pathlib import Path

from eval.run_eval import KNOWN_TOOLS, load_questions, score_answer, run_one, build_fake_agent

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def test_questions_file_is_valid():
    questions = load_questions(EVAL_DIR / "questions.jsonl")
    assert len(questions) >= 30
    assert all(set(q["expected_tools"]) <= KNOWN_TOOLS for q in questions)


def test_questions_cover_all_categories():
    cats = {q["category"] for q in load_questions(EVAL_DIR / "questions.jsonl")}
    assert cats >= {"company_role", "timeline_process", "preparation", "project_por",
                    "policy", "multi_part", "negative", "resume_gate"}


def test_multi_part_questions_need_two_tools():
    qs = [q for q in load_questions(EVAL_DIR / "questions.jsonl") if q["category"] == "multi_part"]
    # an expected_any group ("blogs OR policies") counts as one required tool
    assert qs and all(len(q["expected_tools"]) + len(q.get("expected_any", [])) >= 2 for q in qs)


def test_score_answer_any_groups_and_dash_normalising():
    from eval.run_eval import score_answer
    q = {"expected_tools": ["search_career_booklets"],
         "expected_any": [["search_placement_blogs", "search_institute_policies"]],
         "must_mention": ["one page"], "must_mention_any": [["November", "December"]]}
    ok = score_answer(q, ["search_institute_policies", "search_career_booklets"],
                      "Keep it One-Page. Day 1 is in December.")
    assert ok["passed"]
    bad = score_answer(q, ["search_career_booklets"], "Keep it one page.")
    assert bad["missing_tools"] == ["search_placement_blogs|search_institute_policies"]
    assert bad["missing_terms"] == ["November|December"]
    assert not bad["passed"]


def test_gold_file_ids_match_seed_conventions():
    for line in (EVAL_DIR / "gold_passages.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        assert g["collection"] in {"blogs", "booklets", "resumes", "policies"}
        assert g["gold_ids"]


def test_score_pass_and_fail():
    q = {"expected_tools": ["search_placement_blogs"], "must_mention": ["ExampleCorp"],
         "forbidden_tools": [], "must_not_mention": []}
    ok = score_answer(q, ["search_placement_blogs"], "ExampleCorp offers a data analyst role.")
    assert ok["passed"]
    bad_tool = score_answer(q, ["search_career_booklets"], "ExampleCorp ...")
    assert not bad_tool["passed"] and bad_tool["missing_tools"] == ["search_placement_blogs"]
    bad_term = score_answer(q, ["search_placement_blogs"], "Some unnamed company.")
    assert not bad_term["passed"] and bad_term["missing_terms"] == ["ExampleCorp"]


def test_score_negative_question():
    q = {"expected_tools": [], "forbidden_tools": ["search_placement_blogs"], "must_mention": [],
         "must_not_mention": ["ExampleCorp"]}
    clean = score_answer(q, [], "I cannot help with that.")
    assert clean["passed"]
    fabricated = score_answer(q, ["search_placement_blogs"], "ExampleCorp is coming.")
    assert not fabricated["passed"]


def test_fake_agent_end_to_end():
    agent, model_name = build_fake_agent()
    assert model_name == "fake-scripted"
    q = {"id": "smoke", "query": "anything", "expected_tools": ["search_placement_blogs"],
         "must_mention": ["ExampleCorp"]}
    tools_called, answer, tool_outputs, tokens = run_one(agent, q)
    assert tools_called == ["search_placement_blogs"]
    assert "ExampleCorp" in answer
    assert [t["tool"] for t in tool_outputs] == ["search_placement_blogs"]
    assert set(tokens) == {"input", "output"}


def test_gold_labels_are_well_formed():
    import re
    for q in load_questions(EVAL_DIR / "questions.jsonl"):
        for g in q.get("gold", []):
            assert g["collection"] in {"blogs", "booklets", "resumes", "policies",
                                       "internship_companies", "placement_companies"}, q["id"]
            assert g["match"], q["id"]
            for p in g["match"].values():
                for pat in (p if isinstance(p, list) else [p]):
                    re.compile(pat)


def test_relevance_rules():
    from eval.retrieval import is_relevant
    meta = {"doc_title": "Resume Verification Guidelines 2026-27", "season": "2026-27"}
    doc = "Self-Projects: Git repository ... The words Self Project must be mentioned."
    assert is_relevant({"doc_title": "resume verification", "text": "self.project"}, meta, doc)
    assert is_relevant({"text": ["git", "self project"]}, meta, doc)
    assert not is_relevant({"text": ["git", "JEE"]}, meta, doc)
    assert not is_relevant({"section": "Eligibility"}, meta, doc)   # missing field


def test_judge_scoring_with_stub_model():
    from types import SimpleNamespace
    from eval.judge import judge_answer, summarize

    class Stub:
        def invoke(self, prompt):
            assert "CONTEXT" in prompt and "Git repository" in prompt
            return SimpleNamespace(content='```json\n{"claims": ['
                '{"claim": "a", "verdict": "supported"},'
                '{"claim": "b", "verdict": "unsupported"},'
                '{"claim": "c", "verdict": "unsupported"}]}\n```',
                usage_metadata={"input_tokens": 10, "output_tokens": 5})

    outs = [{"tool": "search_institute_policies", "content": "[1] Git repository needed"}]
    f = judge_answer(Stub(), "q", "answer text", outs)
    assert f["n_claims"] == 3 and f["supported"] == 1 and f["memory_flag"]
    assert judge_answer(Stub(), "q", "answer", [{"tool": "load_user_resume", "content": "x"}]) is None
    s = summarize([{"id": "x", "faithfulness": f}, {"id": "y", "faithfulness": None}])
    assert s["n_judged"] == 1 and s["memory_flagged"] == ["x"]
