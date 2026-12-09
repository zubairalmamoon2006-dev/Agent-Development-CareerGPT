"""Phase 2 tests: prompt switching, grounding helpers, log redaction, session isolation,
CLI resume parsing. All offline — no API key, no network."""
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage

from careergpt.middleware import (answer_cites, extract_sources, pick_prompt,
                                  truncate_resume, write_tool_log)
from careergpt.prompts import BASE_PROMPT, RESUME_AWARE_PROMPT

TOOL = ToolMessage("[1] source=placement_blog_2025 similarity=0.87\nFinCo process details.",
                   tool_call_id="c1")
HUMAN = HumanMessage("question about FinCo")


# --------------------------------------------------------------------------- #
# 2.1 / 2.3: dynamic prompt selection
# --------------------------------------------------------------------------- #
def test_prompt_is_base_before_resume_loaded():
    assert pick_prompt({}) == BASE_PROMPT
    assert pick_prompt({"resume_loaded": False, "uploaded_resume_text": "SECRET"}) == BASE_PROMPT


def test_prompt_is_resume_aware_after_load():
    out = pick_prompt({"resume_loaded": True, "uploaded_resume_text": "I built a chatbot."})
    assert out.startswith(BASE_PROMPT)
    assert RESUME_AWARE_PROMPT.split("{resume}")[0] in out
    assert "I built a chatbot." in out


def test_prompt_does_not_contain_resume_before_load():
    out = pick_prompt({"uploaded_resume_text": "SECRET RESUME TEXT"})
    assert "SECRET" not in out  # stored but not visible until load_user_resume flips the flag


def test_long_resume_is_truncated():
    out = truncate_resume("x" * 20000, limit=1000)
    assert len(out) < 1200 and out.endswith("[resume truncated]")


# --------------------------------------------------------------------------- #
# 2.2: grounding helpers
# --------------------------------------------------------------------------- #
def test_extract_sources_from_tool_messages():
    assert extract_sources([HUMAN, TOOL]) == {"placement_blog_2025"}
    assert extract_sources([HUMAN]) == set()


def test_extract_sources_keeps_labels_with_spaces():
    # Resume and booklet labels contain spaces; they used to be cut to
    # "placement" / "University", which the UI then showed as "Booklets".
    tool = ToolMessage(
        "[1] source=placement resume repository 2026-27 / SDE / TruckX similarity=0.71\nx\n\n"
        "[2] source=University Internship Booklet 2026-27 similarity=0.66\ny\n\n"
        "[1] company=QRT source=internship resume repository 2025-26 / Quant / QRT similarity=0.60\nz",
        tool_call_id="c2")
    assert extract_sources([tool]) == {
        "placement resume repository 2026-27 / SDE / TruckX",
        "University Internship Booklet 2026-27",
        "internship resume repository 2025-26 / Quant / QRT",
    }
    # a bare "placement" no longer counts as citing a resume source
    assert not answer_cites("Do placement prep early.", extract_sources([tool]))


def test_answer_cites_source_case_insensitive():
    srcs = {"placement_blog_2025"}
    assert answer_cites("FinCo process (source=placement_blog_2025)", srcs)
    assert answer_cites("see PLACEMENT_BLOG_2025 for details", srcs)
    assert not answer_cites("FinCo process — trust me.", srcs)


# --------------------------------------------------------------------------- #
# 2.3: log redaction (PII) — monkeypatched log path, no shared-state surprises
# --------------------------------------------------------------------------- #
def test_tool_log_redacts_long_args_and_sets_event(tmp_path, monkeypatch):
    from careergpt import middleware as mw
    log = tmp_path / "log.jsonl"
    monkeypatch.setattr(mw, "TOOL_LOG_PATH", str(log))

    mw.write_tool_log({"name": "load_user_resume",
                       "args": {"resume_text": "A" * 5000}}, "success", None, 0.123)
    mw.write_tool_log({"name": "search_placement_blogs",
                       "args": {"query": "analytics internships"}}, "success", None, 0.05)

    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == "tool_call" and lines[0]["status"] == "success"
    assert lines[0]["args"]["resume_text"] == "<5000 chars>"
    assert "AAAA" not in log.read_text(encoding="utf-8")      # raw resume never logged
    assert lines[1]["args"]["query"] == "analytics internships"  # short args untouched
    assert {"ts", "event", "tool", "args", "status", "error", "latency_s"} <= set(lines[0])


# --------------------------------------------------------------------------- #
# 2.3: session isolation — a resume in session A must be invisible in session B
# --------------------------------------------------------------------------- #
def test_session_isolation():
    from eval.run_eval import build_fake_agent
    agent, _ = build_fake_agent()
    cfg_a = {"configurable": {"thread_id": "sess-A"}}
    cfg_b = {"configurable": {"thread_id": "sess-B"}}

    agent.invoke({"messages": [{"role": "user", "content": "hello"}],
                  "uploaded_resume_text": "SECRET RESUME"}, cfg_a)

    state_a = agent.get_state(cfg_a).values
    state_b = agent.get_state(cfg_b).values
    assert state_a.get("uploaded_resume_text") == "SECRET RESUME"  # kept for its own session
    assert "uploaded_resume_text" not in state_b                   # never leaks across threads
    assert "SECRET" not in json.dumps(state_b, default=str)


# --------------------------------------------------------------------------- #
# 2.4: CLI resume parsing
# --------------------------------------------------------------------------- #
def test_parse_resume_arg_same_line():
    import run_cli
    path, followup = run_cli.parse_resume_arg(
        r"/resume E:\Downloads\Resume (15).pdf give me feedback")
    assert path == r"E:\Downloads\Resume (15).pdf"
    assert followup == "give me feedback"


def test_parse_resume_arg_path_only():
    import run_cli
    path, followup = run_cli.parse_resume_arg(r"/resume C:\resumes\cv.pdf")
    assert path == r"C:\resumes\cv.pdf" and followup == ""


def test_resolve_path_fuzzy_and_missing(tmp_path):
    import run_cli
    (tmp_path / "Resume (1).pdf").write_bytes(b"%PDF")
    hit, corrected = run_cli.resolve_path(str(tmp_path / "Resume(1).pdf"))
    assert hit.endswith("Resume (1).pdf") and corrected is True
    miss, _ = run_cli.resolve_path(str(tmp_path / "definitely_missing.pdf"))
    assert miss is None


# --------------------------------------------------------------------------- #
# per-entity grounding (2026-12-08): a leading question about six firms got
# "Yes, all" plus an uncited Two Sigma bullet that no passage mentioned.
# --------------------------------------------------------------------------- #
_FIRMS_TOOL = ("[1] source=placement_blog_2024-25 similarity=0.70\nCompany: IMC Trading\n"
               "[2] source=placement_blog_2023-24 similarity=0.68\nCompany: Hudson River Trading\n"
               "Company: Graviton Research Capital\nCompany: Tower Research Capital")
_FIRMS_Q = "does not imc, graviton, hrt, tower, two sigma offer internships"
_FIRMS_SRCS = {"placement_blog_2024-25", "placement_blog_2023-24"}
_KNOWN = frozenset({"imc", "graviton", "hudson river", "tower", "jane street"})


def test_unsupported_entity_is_flagged_and_acronym_is_not():
    from careergpt.middleware import unsupported_entities
    ans = ("Yes, all of them:\n\n"
           "- **IMC Trading**: quant intern (source=placement_blog_2024-25)\n"
           "- **HRT**: yes (source=placement_blog_2023-24)\n"
           "- **Two Sigma**: offers quantitative research internships.\n")
    assert unsupported_entities(ans, _FIRMS_TOOL, _FIRMS_Q, _KNOWN) == ["Two Sigma"]


def test_not_found_bullet_and_labels_are_fine():
    from careergpt.middleware import unsupported_entities
    ans = ("- **Two Sigma**: not found in the records.\n"
           "- **Online Assessment**: usually first.\n"
           "- **Eligibility**: all branches.\n")
    assert unsupported_entities(ans, _FIRMS_TOOL, _FIRMS_Q, _KNOWN) == []


def test_unindexed_firm_from_memory_is_flagged_by_org_word():
    from careergpt.middleware import unsupported_entities
    ans = "- **Jump Trading**: offers internships.\n"
    assert unsupported_entities(ans, _FIRMS_TOOL, "which quant firms hire?", _KNOWN) \
        == ["Jump Trading"]


def test_uncited_entity_bullets_on_list_answers():
    from careergpt.middleware import uncited_entity_bullets
    ans = ("### Firms\n"
           "- **IMC Trading**: intern (source=placement_blog_2024-25)\n"
           "- **Graviton**: intern (placement blog 2023-24)\n"
           "- **Tower Research Capital**: intern\n")
    assert uncited_entity_bullets(ans, _FIRMS_SRCS, _FIRMS_Q, _KNOWN) == ["Tower Research Capital"]
    # a section-level Sources line covers the bullets in that section
    assert uncited_entity_bullets(ans + "\nSource: placement_blog_2024-25\n",
                                  _FIRMS_SRCS, _FIRMS_Q, _KNOWN) == []
    # fewer than three entity bullets: not a list answer, not checked
    two = "\n".join(ans.splitlines()[:3])
    assert uncited_entity_bullets(two, _FIRMS_SRCS, _FIRMS_Q, _KNOWN) == []


def test_strip_unsupported_removes_bullet_and_notes_it():
    from careergpt.middleware import strip_unsupported
    ans = ("- **IMC Trading**: intern (source=placement_blog_2024-25)\n"
           "- **Two Sigma**: offers internships.\n  - stipend 2L\n"
           "- **Graviton**: intern (source=placement_blog_2023-24)\n")
    out, removed = strip_unsupported(ans, _FIRMS_TOOL, _FIRMS_Q, _KNOWN)
    assert removed == ["Two Sigma"]
    assert "offers internships" not in out and "stipend 2L" not in out
    assert "IMC Trading" in out and "Graviton" in out
    assert "Not found in the retrieved records" in out


def test_answer_cites_resume_repository_head():
    srcs = {"placement resume repository 2026-27 / Analytics / American Express"}
    assert answer_cites("Use SQL segmentation (`placement resume repository 2026-27`).", srcs)
    assert not answer_cites("Use SQL segmentation (placement prep).", srcs)


def test_answer_sources_only_counts_this_turn():
    from langchain_core.messages import AIMessage
    from careergpt.middleware import answer_sources
    old_tool = ToolMessage("[1] source=University Internship Booklet 2026-27 similarity=0.5\nx",
                           tool_call_id="c0")
    new_tool = ToolMessage(
        "[1] source=internship resume repository 2025-26 / Analytics / American Express similarity=0.6\ny\n\n"
        "[2] source=placement_blog_2025-26 similarity=0.5\nz", tool_call_id="c2")
    msgs = [HumanMessage("q1"), old_tool, AIMessage("a1"), HumanMessage("q2"), new_tool]
    ans = "Credit scoring (internship resume repository 2025-26 / Analytics / American Express)."
    assert answer_sources(msgs, ans) == {"internship resume repository 2025-26 / Analytics / American Express"}
    # cites nothing by label: fall back to this turn's sources, never earlier turns'
    assert answer_sources(msgs, "no citation") == {
        "internship resume repository 2025-26 / Analytics / American Express", "placement_blog_2025-26"}
    # an earlier turn's source counts only when the answer names it in full
    assert "University Internship Booklet 2026-27" in answer_sources(
        msgs, ans + " See University Internship Booklet 2026-27.")
