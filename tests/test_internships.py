"""search_internship_companies: posting grouping and company filter (no LLM)."""
import os
import tempfile

os.environ.setdefault("CHROMA_DIR", tempfile.mkdtemp())

HEAD = "[Acme Quant | Quant Research Intern | Singapore | SGD 10,000/mo | CPI 8+ | apply by 2026-08-01]"


def _rows():
    dk = "intern:2026:autumn:acme-quant:quant-research-intern"
    base = {"company": "Acme Quant", "company_name": "Acme Quant Pte Ltd", "company_key": "acme-quant",
            "doc_key": dk, "academic_year": "2026-27", "domain": "internship",
            "source": "Internship portal 2026-27 / Acme Quant / Quant Research Intern"}
    secs = [("overview", HEAD + "\n[Overview]\nRole: Quant Research Intern\nStipend: SGD 10,000/month"),
            ("eligibility_selection", HEAD + "\n[Eligibility & Selection]\nCPI cutoff: 8\nEligible programs: B.Tech"),
            ("description", HEAD + "\n[Description]\nYou will build trading signals in Python and C++."),
            ("additional_info", HEAD + "\n[Additional Info]\nBenefits: housing")]
    rows = [{"id": f"{dk}#{s}", "text": t, "section": s, "part": 1, "parts": 1, **base} for s, t in secs]
    other = HEAD.replace("Acme Quant", "Beta Bank").replace("Quant Research", "Analyst")
    rows.append({"id": "intern:2026:autumn:beta-bank:analyst#overview",
                 "text": other + "\n[Overview]\nRole: Analyst Intern", "section": "overview", "part": 1,
                 "parts": 1, "company": "Beta Bank", "company_name": "Beta Bank Ltd",
                 "company_key": "beta-bank", "doc_key": "intern:2026:autumn:beta-bank:analyst",
                 "source": "Internship portal 2026-27 / Beta Bank / Analyst Intern"})
    return rows


def test_posting_grouped_with_eligibility_and_company_filter():
    import careergpt.internships as it
    import careergpt.store as st
    from careergpt.tools import search_internship_companies
    st.upsert_passages("internship_companies", _rows())
    it._intern_companies.cache_clear()
    assert it.intern_companies_in_query("Acme Quant python trading signals") == ["Acme Quant"]
    out = search_internship_companies.invoke({"query": "Acme Quant python trading signals"})
    assert "company = Acme Quant" in out
    assert out.count("source=Internship portal 2026-27 / Acme Quant / Quant Research Intern") == 1
    assert out.count(HEAD) == 1                      # header printed once per posting
    assert "CPI cutoff: 8" in out                    # eligibility always attached
    assert "Beta Bank" not in out


def test_common_word_company_needs_capitals():
    import careergpt.internships as it
    it._INTERN_WORD_NAMES.add("beta bank")
    try:
        it._intern_companies.cache_clear()
        assert it.intern_companies_in_query("beta bank analyst") == []
        assert it.intern_companies_in_query("Beta Bank analyst") == ["Beta Bank"]
    finally:
        it._INTERN_WORD_NAMES.discard("beta bank")


def test_strategy_is_not_a_company(monkeypatch):
    import careergpt.internships as it
    monkeypatch.setattr(it, "_intern_companies", lambda: {"strategy and": "Strategy&"})
    assert it.intern_companies_in_query("strategy and operations internship") == []
    assert it.intern_companies_in_query("Strategy& internship stipend") == ["Strategy&"]


def _posting(company, role, cities, **extra):
    key = f"{company}:{role}:{cities}".lower().replace(" ", "-")
    return {"section": "overview", "doc_key": f"intern:{key}", "company": company, "role": role,
            "cities": cities, "stipend_amount": 1000.0, "stipend_currency": "SGD",
            "stipend_inr_month": 71500, "cpi_cutoff": 8.0, "closes_at": "2026-08-01", **extra}


def _fake_collection(monkeypatch, metas):
    import careergpt.internships as it

    class Col:
        def count(self):
            return len(metas)

        def get(self, where=None, include=None):
            assert where == {"section": "overview"}
            return {"metadatas": metas}
    monkeypatch.setattr(it, "get_collection", lambda key: Col())


def test_list_mode_returns_every_posting_grouped_by_company(monkeypatch):
    from careergpt.tools import search_internship_companies
    metas = [_posting(f"Firm {i}", "Analyst", "Singapore") for i in range(9)]
    metas += [_posting("Quant Co", "Researcher", "Singapore"),
              _posting("Quant Co", "Researcher [Walk-in]", "Singapore", closes_at="2026-08-09"),
              _posting("Quant Co", "Engineer", "Singapore"),
              _posting("Desi Co", "Analyst", "Bangalore, Mumbai")]
    _fake_collection(monkeypatch, metas)
    out = search_internship_companies.invoke({"query": "", "list_all": True, "city": "singapore"})
    assert "all 12 internship postings" in out and "from 10 companies" in out
    assert all(f"- Firm {i}: " in out for i in range(9))       # more than the normal 5
    assert out.count("- Quant Co: ") == 1 and out.count("Researcher (") == 1
    assert "[also walk-in, applications in early August 2026]" in out and "Engineer (" in out
    assert "Desi Co" not in out


def test_list_mode_places(monkeypatch):
    import careergpt.internships as it
    _fake_collection(monkeypatch, [
        _posting("Blr Co", "SDE", "Bangalore"), _posting("Tokyo Co", "SDE", "Tokyo"),
        _posting("Akashi Co", "SDE", "Akashi (Japan)"), _posting("Pan Co", "SDE", "PAN India"),
        _posting("Remote Co", "SDE", "Remote"),
        _posting("India Co", "SDE", "", location="India", stipend_amount=None)])
    japan = it.list_internships("Japan")
    assert "Tokyo Co" in japan and "Akashi Co" in japan and "Blr Co" not in japan
    abroad = it.list_internships("abroad")
    assert "all 2 internship" in abroad and "Remote Co" not in abroad
    blr = it.list_internships("Bengaluru")
    assert "- Blr Co: " in blr and "possibly here too: India Co, Pan Co" in blr
    assert "stipend not stated" in it.list_internships("India")
    assert "all 6 internship" in it.list_internships()
    assert "no 2026-27 internship posting lists 'Paris'" in it.list_internships("Paris")
