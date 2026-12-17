"""The search tools working together: seasons, company names, pay, labels (no LLM)."""
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

import careergpt.companies as co
import careergpt.internships as it
import careergpt.placements as pl
from careergpt.seasons import check_answer, read_question, turn_note, window

PAST = ["2023-24", "2024-25", "2025-26"]
I, P, B = "search_internship_companies", "search_placement_companies", "search_placement_blogs"


# --- time words -> academic years ------------------------------------------- #

@pytest.mark.parametrize("question, years, current, trend", [
    ("Quadeye stipend", [], True, False),
    ("Quadeye stipend this season", ["2026-27"], True, False),
    ("Quadeye stipend last year", ["2025-26"], False, False),
    ("stipend last to last year", ["2024-25"], False, False),
    ("ctc 2 years ago", ["2024-25"], False, False),
    ("pichle saal ka stipend", ["2025-26"], False, False),
    ("stipend in 2024-25", ["2024-25"], False, False),
    ("stipend in 2025", ["2025-26"], False, False),
    ("summer 2027 internship", ["2026-27"], True, False),
    ("previous years shortlists", PAST, False, False),
    ("ctc in the last 2 years", ["2024-25", "2025-26"], True, True),
    ("how has the stipend grown", PAST, True, True),
    ("CTC trend", PAST, True, True),
    ("package this year vs last year", ["2025-26", "2026-27"], True, True),
    ("increase my chances in consulting", [], True, False),
    ("last date to apply", [], True, False),
])
def test_time_words(question, years, current, trend):
    r = read_question(question)
    assert (r.years, r.current, r.trend) == (years, current, trend)


def test_internship_or_placement():
    assert read_question("what stipend").tracks == ("internship",)
    assert read_question("what CTC").tracks == ("placement",)
    assert read_question("what does it pay").tracks == ()
    assert read_question("internship and placement pay").tracks == ("internship", "placement")
    assert read_question("I have a pre-placement offer").tracks == ()


def test_application_window():
    today = date(2026, 12, 16)
    assert window("2026-07-16", "2026-08-03", today) == "applications in mid July to early August 2026"
    assert window("2026-07-16", "2026-07-17", today) == "applications in mid July 2026"
    assert window("2026-12-09T11:40:00.000Z", "2026-12-11T12:30:00.000Z", today) == \
        "applications in early to mid December 2026"
    assert window("2026-12-09", "2026-12-20", today) == "applications open until 2026-12-20"
    assert window(None, None, today) == "application dates not stated"


# --- company list ------------------------------------------------------------- #

def test_company_file_has_one_entry_per_name():
    seen = {}
    for e in co.entries():
        for t in co.TOOLS:
            for n in e.get(t, []):
                assert seen.setdefault((t, n), e["name"]) == e["name"], (t, n)
    assert len({e["name"] for e in co.entries()}) == len(co.entries())


def test_every_company_of_the_new_tools_is_listed():
    root = Path(co.ROOT)
    for tool, file in (("internships", "internship_2026_company_map.json"),
                       ("placements", "placement_2026_company_map.json")):
        assert (root / "data" / file).is_file()
        assert sum(bool(e.get(tool)) for e in co.entries()) >= 120


@pytest.fixture
def small_list(monkeypatch):
    """Real company list, but the tools know only a few firms."""
    for mod, names in ((it, ["SLB", "Navi Technologies", "Hudson River Trading", "Quadeye"]),
                       (pl, ["SLB", "Navi", "Eternal (Zomato)", "LTM", "Quadeye"])):
        fn = "_intern_companies" if mod is it else "_companies"
        forms = {mod._norm_words(n): n for n in names}
        monkeypatch.setattr(mod, fn, lambda forms=forms: forms)
    import careergpt.store as st
    monkeypatch.setattr(st, "blog_companies_in_query", lambda q: {})
    monkeypatch.setattr(st, "companies_in_query", lambda q: {})
    turn_note.cache_clear()
    yield
    turn_note.cache_clear()


def test_students_names_reach_the_right_tool(small_list):
    names = lambda q: [e["name"] for e in co.companies_in_question(q)]
    assert names("zomato ctc") == ["Eternal (Zomato)"]
    assert names("Schlumberger roles") == ["SLB (Schlumberger)"]
    assert names("HRT stipend") == ["Hudson River Trading"]
    assert names("jobs in Navi Mumbai") == []
    assert names("MS students") == [] and names("will I have to bp") == []
    q, have, missing = co.tool_query("Schlumberger stipend", "internships")
    assert q.endswith(" SLB") and have == ["SLB (Schlumberger)"] and missing == []
    assert co.tool_query("zomato stipend", "internships")[2] == ["Eternal (Zomato)"]


def test_missing_company_is_not_replaced_by_similar_text(small_list, monkeypatch):
    import careergpt.tools as tools
    monkeypatch.setattr(tools, "search_internships", lambda q: pytest.fail("must not search"))
    out = tools.search_internship_companies.invoke({"query": "zomato internship stipend"})
    assert out.startswith("NOT AVAILABLE: Eternal (Zomato)") and P in out
    monkeypatch.setattr(tools, "search_internships", lambda q: "ran: " + q)
    assert tools.search_internship_companies.invoke({"query": "data roles in Pune"}) == "ran: data roles in Pune"


def test_turn_note(small_list):
    n = turn_note("What does HRT pay?")
    assert "placements 2026-27: no posting" in n and "Internship season" in n
    n = turn_note("How has the Quadeye stipend changed over the years?")
    assert "TREND" in n and I in n and B in n and "2023-24" in n
    n = turn_note("LTM package last year")
    assert "LTIMindtree" in n and "NOT confirmed" in n
    assert "seniors" in turn_note("CPI cutoff of Quadeye")
    assert "search_institute_policies" in turn_note("What is the one student one job rule?")
    assert "No records exist for 2021-22" in turn_note("Quadeye stipend in 2021-22")
    assert turn_note("How do I write a good resume?") == "" == turn_note("")


def test_note_is_added_to_the_prompt(small_list):
    from careergpt.middleware import pick_prompt
    from careergpt.prompts import BASE_PROMPT
    msg = SimpleNamespace(type="human", content="Quadeye stipend last year")
    assert pick_prompt({"messages": [msg]}) == BASE_PROMPT + turn_note("Quadeye stipend last year")
    assert "2025-26" in pick_prompt({"messages": [msg], "resume_loaded": True, "uploaded_resume_text": "{x}"})


# --- rankings and minors ------------------------------------------------------ #

def _col(monkeypatch, mod, metas, docs=None):
    class Col:
        def count(self):
            return len(metas)

        def get(self, where=None, include=None):
            return {"metadatas": metas, "documents": docs or [""] * len(metas)}
    monkeypatch.setattr(mod, "get_collection", lambda key: Col())


def _sources(text):
    from careergpt.middleware import extract_sources
    return extract_sources([SimpleNamespace(type="tool", content=text)])


def test_internship_ranking(monkeypatch):
    def m(c, r, amt, cur, inr):
        return {"company": c, "role": r, "stipend_amount": amt, "stipend_currency": cur, "stipend_inr_month": inr}
    _col(monkeypatch, it, [m("Low", "A", 50000.0, "INR", 50000), m("Quant", "B", 33500.0, "SGD", 2395250),
                           m("Mid", "C", 200000.0, "INR", 200000), m("None", "D", None, None, None)])
    out = it.rank_internships()
    assert out.index("1. Quant") < out.index("2. Mid") < out.index("3. Low")
    assert "SGD 33,500/month (about ₹23.95L/month) [CHECK]" in out and "1 companies state no stipend" in out
    assert "Low" not in it.rank_internships(100000) and "showing 1 of 3" in it.rank_internships(top_n=1)
    assert "do not guess" in it.rank_internships(1e9)
    assert _sources(out) == {"Internship portal 2026-27"}


def test_placement_ranking(monkeypatch):
    def m(c, lpa, **kw):
        return {"company": c, "role": "SDE", "cities": "Pune", "currency": "INR",
                "ctc_min_inr": lpa * 1e5, "ctc_max_inr": lpa * 1e5, **kw}
    _col(monkeypatch, pl, [m("A", 12), m("B", 60), m("B", 20), m("C", 132, currency="USD", ctc_max_orig=150000)])
    out = pl.rank_placements()
    assert out.index("1. C: USD 150,000 (~INR 132 LPA)") < out.index("2. B: INR 60 LPA") < out.index("3. A")
    assert "2 companies have a CTC of at least 40 LPA" in pl.rank_placements(40)
    assert _sources(out) == {"Placement portal 2026-27"}


def test_internship_minors(monkeypatch):
    metas = [{"company": c, "role": "Quant", "cities": "Mumbai"} for c in ("Alpha", "Toasty", "Plain")]
    _col(monkeypatch, it, metas, [
        "[h]\n[Eligibility]\nOpen for: 3rd\nyear students with C-MInDS, CSE or Statistics minor\nNote: x",
        "[h]\n- Students from branches other than CSE with minors in computer science are eligible",
        "[h]\nEligible departments: CSE"])
    ds = it.internships_by_minor({"DS"})
    assert "- Alpha:" in ds and "Toasty" not in ds and "year students with C-MInDS" in ds
    both = it.internships_by_minor({"CS", "DS"})
    assert "- Alpha:" in both and "- Toasty:" in both and "Plain" not in both
    assert "not given" in it.internships_by_minor({"IEOR"})


def test_list_modes_carry_a_source_label(monkeypatch):
    _col(monkeypatch, it, [{"company": "X", "role": "R", "cities": "Pune"}])
    _col(monkeypatch, pl, [{"company": "X", "role": "R", "cities": "Pune"}])
    assert _sources(it.list_internships()) == {"Internship portal 2026-27"}
    assert _sources(pl.list_placements()) == {"Placement portal 2026-27"}


# --- checks on the answer ------------------------------------------------------- #

def test_answer_checks():
    src = {"Internship portal 2026-27 / Quadeye / Trader"}
    ok = "Internship season 2026-27: INR 2,25,000/month (Internship portal 2026-27)."
    assert check_answer("Quadeye stipend", ok, src, {I}) == []
    assert any("season" in p for p in check_answer("Quadeye stipend", "It pays ₹2.25 lakh.", src, {I}))
    trend = check_answer("stipend growth at Quadeye", ok, src, {I})
    assert len(trend) == 1 and B in trend[0]
    assert check_answer("stipend growth at Quadeye", ok, src, {I, B}) == []
    cpi = "Internship season 2026-27: no CPI cutoff is listed."
    assert check_answer("CPI cutoff at Quadeye", cpi, src, {I})
    assert not check_answer("CPI cutoff at Quadeye", cpi + " Ask your seniors.", src, {I})
    late = check_answer("Quadeye deadline", "Internship season 2026-27: closed on 17 July 2026.", src, {I})
    assert late and "window" in late[0]
    assert not check_answer("registration deadline", "It is 5 August 2026.", {"Policy"}, {"search_institute_policies"})


def test_cross_tool_questions():
    from eval.run_eval import KNOWN_TOOLS, load_questions
    qs = [q for q in load_questions() if q["category"] == "cross_tool"]
    assert len(qs) >= 15
    for q in qs:
        assert set(q["expected_tools"]) | {t for g in q.get("expected_any", []) for t in g} <= KNOWN_TOOLS


def test_old_questions_no_longer_want_only_the_blogs():
    for line in (Path(co.ROOT) / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if q["expected_tools"] == [B] and not q.get("expected_any"):
            assert read_question(q["query"]).past, q["id"]      # only when a past season is asked


def test_copied_figures_must_exist_in_the_passages():
    from careergpt.seasons import unknown_figures as f
    post = "Stipend: 4,50,000 INR/month | CTC INR 23.8 LPA | SGD 33,500/month (about ₹23.95L/month) | 2,175,000"
    assert f("It paid 4,500,000 INR/month.", post) == ["4,500,000"]        # seen live, 2026-12-16
    assert f("450,000 INR; ₹4.5 lakh; 23.8 LPA; SGD 33,500; ₹21.75 LPA; season 2026-27", post) == []
    assert f("CTC of 32 LPA", post) == ["32 LPA"]
    assert f("INR 750,000 to INR 850,000", "CTC INR 7.5-8.5 LPA") == []
    assert f("internships above 1,00,000", post, "which pay above 1 lakh?") == []


def test_rule_answer_needs_a_policy_passage():
    Y = "search_institute_policies"
    src = {"Placement portal 2026-27 / Microsoft / SDE"}
    q = "Can I sit for placements after accepting a PPO?"
    assert any("from memory" in p for p in check_answer(q, "No.", src, {Y, P}))
    assert not check_answer(q, "Yes, limited.", src | {"Student Placement Policy 2026-27"}, {Y, P})


def test_policies_have_their_own_client():
    import careergpt.store as st
    assert st._client(True) is not st._client(False)
    n = st.get_collection("policies").count()
    st.upsert_passages("policies", [{"id": "own-client", "text": "PPO rule text", "source": "Policy X"}])
    assert st.get_collection("policies").count() == n + 1
    st.get_collection("policies").delete(ids=["own-client"])


# --- minor questions (FIXES_LOG #17) and the blogs' readable label (#18) ------- #

def test_minor_question_covers_every_season_and_both_minors(small_list):
    q = ("give me the list of all the companies that put an eligibility criteria of having a CMinDS minor "
         "or CS Minor for non-curcuital branches during internships?")
    n = turn_note(q)
    assert 'search_internship_companies(eligible_minor="CS or DS")' in n
    assert 'search_placement_blogs(eligible_minor="CS or DS", domain="internship", year="")' in n
    assert "EVERY season" in n and "2023-24, 2024-25, 2025-26" in n and "eligible to apply" in n
    assert "placement postings do not mention minors" not in n


def test_minor_question_keeps_the_year_and_minor_named(small_list):
    n = turn_note("Which internships accepted a DS minor last year?")
    assert 'eligible_minor="DS", domain="internship", year="2025-26"' in n
    assert "search_internship_companies(" not in n and "EVERY season" not in n
    n = turn_note("Which internships take a CS minor this season?")
    assert 'search_internship_companies(eligible_minor="CS")' in n and "search_placement_blogs(" not in n


def test_minor_choices():
    from careergpt.seasons import minor_choices
    assert minor_choices("CS and C-MInDS minor") == ["CS or DS"]
    assert minor_choices("which firms take students with a minor?") == ["CS or DS"]
    assert minor_choices("open to C-MInDS students") == ["DS"]
    assert minor_choices("IEOR minor") == ["IEOR"]


def test_readable_blog_label_counts_as_the_source():
    from langchain_core.messages import HumanMessage, ToolMessage
    from careergpt.middleware import answer_sources, source_cited, uncited_entity_bullets
    b25, b24, portal = "placement_blog_2025-26", "placement_blog_2024-25", "Internship portal 2026-27"
    assert source_cited(b25, "Source: Past placement blogs 2025-26")
    assert not source_cited(b24, "Source: Past placement blogs 2025-26")
    assert source_cited(b24, "Past placement blogs 2023-24, 2024\u201325") and source_cited(b24, "past placement blogs")
    assert not source_cited(b25, "ask your placement office")
    msgs = [HumanMessage("q"), ToolMessage(f"[1] source={b25} similarity=0.5\nx", tool_call_id="a"),
            ToolMessage(f"source={portal} similarity=n/a\ny", tool_call_id="b")]
    ans = ("- **Atlassian**: intern \u2014 Source: Past placement blogs 2025-26\n"
           "- **Bloomberg**: intern \u2014 Source: Past placement blogs 2025-26\n"
           "- **Toast**: intern \u2014 Source: Internship portal 2026-27")
    assert answer_sources(msgs, ans) == {b25, portal}
    known = frozenset({"atlassian", "bloomberg", "toast"})
    assert uncited_entity_bullets(ans, {b25, portal}, "", known) == []


def test_blog_minor_list_keeps_roles_under_their_year(monkeypatch):
    import careergpt.eligibility as el
    of = "all students with CS or DS minor"
    monkeypatch.setattr(el, "_profile_rows", lambda: [
        {"company": "Firm", "role": r, "domain": "internship", "year": y, "open_for": of,
         "source": f"placement_blog_{y}"} for r, y in (("Analyst", "2023-24"), ("Scientist", "2025-26"))])
    monkeypatch.setattr(el, "get_collection", lambda k: SimpleNamespace(count=lambda: 2))
    out = el.format_by_minor({"CS", "DS"}, "internship")
    assert "2025-26: Roles: Scientist |" in out and "2023-24: Roles: Analyst |" in out
    assert "eligible to apply" in out
