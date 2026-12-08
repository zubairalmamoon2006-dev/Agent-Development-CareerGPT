"""Company mode for resume search: a named firm returns passages from every
domain that firm hired into, not just the domain whose chunks mention it most."""
import careergpt.store as store


def _fake_companies(monkeypatch):
    table = {
        "american expres": {"American Express", "American Express India Pvt. Ltd. (AEIPL)"},
        "goldman sach": {"Goldman Sachs"},
        "icici": {"ICICI"},
        "icici bank": {"ICICI BANK"},
    }
    monkeypatch.setattr(store, "_resume_companies", lambda: table)


def test_company_detected_with_abbreviation(monkeypatch):
    _fake_companies(monkeypatch)
    assert list(store.companies_in_query("projects for Amex internship")) == ["american expres"]
    assert list(store.companies_in_query("GS quant projects")) == ["goldman sach"]
    assert store.companies_in_query("msgs and gsoc projects") == {}
    assert store.companies_in_query("resume patterns for data science") == {}


def test_longer_company_name_wins(monkeypatch):
    _fake_companies(monkeypatch)
    assert list(store.companies_in_query("ICICI Bank analytics")) == ["icici bank"]


def test_name_tokens_drop_noise_and_parentheticals():
    assert store._name_tokens("American Express India Pvt. Ltd. (AEIPL)") == "american expres"


def test_resume_filters_parse_year_type_domain_in_priority_order():
    f = store.resume_filters("ml projects of students who got analytics internships in 2025-26")
    assert [(n, lbl) for n, _, lbl in f] == [
        ("year", "2025-26"), ("type", "internship"), ("domain", "Analytics"),
        ("entry_type", "project/research/hackathon")]
    assert store.resume_filters("resume patterns") == []
    # both internship and placement named: no type filter
    assert [n for n, _, _ in store.resume_filters("internship and placement resumes")] == []
    # "core projects" / "system design" are not the Core / Design domains
    assert [n for n, _, _ in store.resume_filters("core projects for system design")] == ["entry_type"]


def test_mismatches_label_other_year_and_placement():
    f = store.resume_filters("analytics internship 2025-26")
    meta = {"recruitment_cycle": "2026-27", "recruitment_type": "placement",
            "repository_domain": "Analytics"}
    assert store._mismatches(meta, f) == ["other year: 2026-27", "placement, not internship"]
    exact = {"recruitment_cycle": "2025-26", "recruitment_type": "internship",
             "repository_domain": "Analytics"}
    assert store._mismatches(exact, f) == []


def test_tiered_rows_put_full_matches_first(monkeypatch):
    rows_by_where = {}

    def fake_search_rows(key, query, k, where):
        n = 0 if where is None else len(where.get("$and", [where]))
        rows_by_where[n] = True
        meta = {"recruitment_cycle": "2025-26" if n >= 1 else "2024-25",
                "recruitment_type": "internship", "repository_domain": "Analytics"}
        return [{"id": f"r{n}", "metadata": meta, "similarity": 0.5, "document": "x"}]

    monkeypatch.setattr(store, "search_rows", fake_search_rows)
    f = store.resume_filters("analytics internship 2025-26")
    out = store._tiered_rows("q", [], f, 10)
    assert [r["id"] for r, _ in out] == ["r3", "r2", "r1", "r0"]
    assert out[0][1] == [] and out[-1][1] == ["other year: 2024-25"]
