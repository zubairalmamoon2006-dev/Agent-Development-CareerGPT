"""search_placement_companies: names, cities, grouping and list mode (no LLM)."""
import careergpt.placements as pl
from prep_placements import job_cities, prepare, short_name

HEAD = "Acme Motors | Design Engineer | Pune | CTC 12 LPA | CPI 7+ | apply by 11 Dec 2026"


def _meta(company, role, cities, **extra):
    key = f"{company}:{role}".lower().replace(" ", "-")
    return {"section": "overview", "company": company, "company_name": company, "role": role,
            "cities": cities, "doc_key": f"place:2026:autumn:{key}", "currency": "INR",
            "ctc_min_inr": 1200000, "ctc_max_inr": 1200000, "has_cpi_cutoff": True,
            "cpi_cutoff": 7.0, "deadline_ts": 1796992200,
            "source": f"Placement portal 2026-27 / {company} / {role}", **extra}


def _fake(monkeypatch, metas):
    class Col:
        def count(self):
            return len(metas)

        def get(self, where=None, include=None):
            return {"metadatas": metas}
    monkeypatch.setattr(pl, "get_collection", lambda key: Col())
    pl._companies.cache_clear()


def teardown_function():
    pl._companies.cache_clear()


def test_prep_names_and_cities():
    assert short_name("Walmart Global Tech India [WM Services Private Limited]") == "Walmart Global Tech"
    assert short_name("ICICI Bank Ltd.") == "ICICI Bank"
    assert short_name("Risa Labs, Inc") == "Risa Labs"
    assert job_cities("Benagluru") == job_cities("BENGALURU / Bangalore") == "Bangalore"
    assert job_cities("Vashi, Navi Mumbai") == "Navi Mumbai"
    assert job_cities("Noida (Delhi NCR)") == "Noida"
    assert job_cities("Pan India") == job_cities("India") == "PAN India"
    assert job_cities("India - Bangalore") == "Bangalore"
    assert job_cities("As per project") == "Not fixed"
    rec = {"id": "x", "text": "t", "metadata": {"company": "One97 Ltd[Paytm]", "company_key": "paytm",
           "role": "SDE", "section": "overview", "location": "Noida", "city": "Palo Alto", "source": "s"}}
    out = prepare(rec, {"paytm": "Paytm"}, "2026-27")
    assert out["text"] == "t" and out["metadata"]["cities"] == "Noida"
    assert out["metadata"]["source"] == "Placement portal 2026-27 / Paytm / SDE"
    assert out["metadata"]["company_name"] == "One97 Ltd[Paytm]"


def test_company_names_in_query(monkeypatch):
    _fake(monkeypatch, [_meta(c, "Engineer", "Pune") for c in (
        "Larsen & Toubro", "L&T Finance", "Engineers India", "Capital One", "Temple", "Navi",
        "Tower Research Capital", "Quadeye", "American Express", "DE Shaw")])
    f = pl.placement_companies_in_query
    assert f("L&T placement CTC") == ["Larsen & Toubro"]
    assert f("L&T Finance trainee") == ["L&T Finance"]
    assert f("amex roles") == ["American Express"]
    assert f("D. E. Shaw and quadeye") == ["DE Shaw", "Quadeye"] or \
        sorted(f("D. E. Shaw and quadeye")) == ["DE Shaw", "Quadeye"]
    assert f("Tower Research roles") == ["Tower Research Capital"]
    assert f("jobs for engineers in India's capital") == []     # ordinary words
    assert f("jobs in Navi Mumbai") == [] and f("Navi data roles") == ["Navi"]
    assert f("temple architecture jobs") == []


def test_grouped_by_posting_with_rest_named():
    import careergpt.store as st
    from careergpt.tools import search_placement_companies
    rows = []
    for i in range(8):
        m = _meta("Acme Motors", f"Role {i}", "Pune")
        head = HEAD.replace("Design Engineer", f"Role {i}")
        for n, (sec, body) in enumerate((("overview", "[Overview]\nCTC 12 LPA"),
                                         ("eligibility_selection", f"[Eligibility]\nCPI cutoff: 7 for role {i}")), 1):
            rows.append({"id": f"{m['doc_key']}#{sec}-{n}", "text": f"{head}\n{body}", **m, "section": sec})
    other = _meta("Beta Foods", "Chemist", "Vapi")
    rows.append({"id": other["doc_key"] + "#overview-1", "text": "Beta Foods | Chemist\n[Overview]\nx", **other})
    st.upsert_passages("placement_companies", rows)
    pl._companies.cache_clear()
    out = search_placement_companies.invoke({"query": "Acme Motors CPI cutoff"})
    assert "company = Acme Motors" in out and "Beta Foods" not in out
    shown = [i for i in range(8) if f"CPI cutoff: 7 for role {i}" in out]
    assert len(shown) == pl.PLACE_MAX_JOBS_COMPANY
    assert "OTHER POSTINGS" in out
    assert all(f"Role {i}" in out for i in range(8))            # none silently missing
    assert all(out.count(HEAD.replace("Design Engineer", f"Role {i}")) == 1 for i in shown)


def test_list_mode(monkeypatch):
    _fake(monkeypatch, [
        _meta("Pune Co", "SDE", "Pune"), _meta("Pune Co", "SDE", "Pune"),
        _meta("Multi Co", "Analyst", "Mumbai, Pune"), _meta("Pan Co", "GET", "PAN India"),
        _meta("Tokyo Co", "Engineer", "Tokyo", currency="JPY", ctc_min_orig=6000000,
              ctc_max_orig=7000000, ctc_min_inr=3480000, ctc_max_inr=4060000),
        _meta("Remote Co", "SDE", "Remote", has_cpi_cutoff=False, cpi_cutoff=None)])
    pune = pl.list_placements("pune")
    assert "all 3 placement postings" in pune and "from 2 companies" in pune
    assert "[2 postings]" in pune and "possibly here too: Pan Co" in pune
    assert "CPI 7+, applications in mid December 2026" in pune
    japan = pl.list_placements("Japan")
    assert "CTC JPY 6,000,000-7,000,000 (~INR 34.8-40.6 LPA)" in japan and "Pune Co" not in japan
    assert "all 1 placement" in pl.list_placements("abroad")
    assert "Remote Co" not in pl.list_placements("India")
    monkeypatch.setattr(pl, "PLACE_LIST_FULL_MAX", 2)
    short = pl.list_placements()
    assert "all 6 placement" in short and "applications in" not in short and "INR 12 LPA" in short
    assert "lists 'Paris'" in pl.list_placements("Paris")
