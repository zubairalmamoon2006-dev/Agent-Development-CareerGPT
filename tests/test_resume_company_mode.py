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


# --------------------------------------------------------------------------- #
# Company mode output: one block per domain, sized by resume count, diverse
# --------------------------------------------------------------------------- #
def _row(rid, entry, domain, rtype, year, doc):
    meta = {"resume_id": rid, "repository_domain": domain, "recruitment_type": rtype,
            "recruitment_cycle": year, "company": "American Express",
            "source": f"{rtype} resume repository {year} / {domain} / American Express"}
    return {"id": f"{rid}_E{entry:03d}_C01", "metadata": meta, "similarity": 0.6, "document": doc}


def _fake_company_db(monkeypatch):
    rows = [
        # Analytics: 3 internship resumes
        _row("RES_a1", 1, "Analytics", "internship", "2025-26", "Type: project\nCredit scoring"),
        _row("RES_a1", 2, "Analytics", "internship", "2025-26", "Type: project\nRecommender"),
        _row("RES_a1", 3, "Analytics", "internship", "2025-26", "Type: project\nChurn model"),
        _row("RES_a2", 1, "Analytics", "internship", "2024-25", "Type: project\nFraud model"),
        _row("RES_a3", 1, "Analytics", "internship", "2026-27", "Type: project\nDashboard"),
        # Software: one resume
        _row("RES_s1", 1, "Software", "internship", "2026-27", "Type: project\nData Analytics course"),
        _row("RES_s1", 2, "Software", "internship", "2026-27", "Type: project\nRAG agent"),
        # Finance: placement only, the same resume indexed twice
        _row("RES_f1", 1, "Finance", "placement", "2026-27", "Type: professional\nActuarial Intern, Dec'22"),
        _row("RES_f2", 1, "Finance", "placement", "2026-27", "Type: professional\nActuarial Intern, Dec '22"),
        _row("RES_f1", 2, "Finance", "placement", "2026-27", "Type: project\nDelivery simulation"),
    ]

    class Col:
        def count(self):
            return len(rows)

        def get(self, where=None, include=None):
            return {"metadatas": [r["metadata"] for r in rows]}

    def match(meta, where):
        if where is None:
            return True
        for c in where.get("$and", [where]):
            (field, want), = c.items()
            ok = meta.get(field) in want["$in"] if isinstance(want, dict) else meta.get(field) == want
            if not ok:
                return False
        return True

    monkeypatch.setattr(store, "get_collection", lambda key: Col())
    monkeypatch.setattr(store, "companies_in_query",
                        lambda q: {"american expres": {"American Express"}} if "amex" in q.lower() else {})
    monkeypatch.setattr(store, "search_rows",
                        lambda key, q, k, where: [r for r in rows if match(r["metadata"], where)][:k])


def test_company_mode_groups_passages_under_domain_blocks(monkeypatch):
    _fake_company_db(monkeypatch)
    out = store.search_resumes("projects for amex internship")
    blocks = out.split("=== DOMAIN: ")[1:]
    assert [b.split(" |", 1)[0] for b in blocks] == ["Analytics", "Software", "Finance"]
    # a passage stays in its own domain's block, whatever its topic
    assert "Data Analytics course" in blocks[1] and "Data Analytics course" not in blocks[0]
    assert "never call one 'other domains'" in out


def test_company_mode_marks_placement_only_domain_and_puts_it_last(monkeypatch):
    _fake_company_db(monkeypatch)
    out = store.search_resumes("projects for amex internship")
    finance = out.split("=== DOMAIN: Finance")[1]
    assert "PARTIAL DOMAIN" in finance and "from placement resumes only" in finance
    assert "PARTIAL DOMAIN" not in out.split("=== DOMAIN: Finance")[0]
    # the duplicate copy of the same resume is shown once
    assert finance.count("Actuarial Intern") == 1


def test_company_mode_budget_and_one_resume_note(monkeypatch):
    _fake_company_db(monkeypatch)
    out = store.search_resumes("projects for amex internship")
    analytics = out.split("=== DOMAIN: Analytics")[1].split("=== DOMAIN:")[0]
    software = out.split("=== DOMAIN: Software")[1].split("=== DOMAIN:")[0]
    # 3 internship resumes -> 3 passages, one per resume before any resume gets a second
    assert analytics.count("source=") == 3
    for doc in ("Fraud model", "Dashboard"):
        assert doc in analytics
    assert "ONE student's resume" in software and "ONE student's resume" not in analytics


def test_pick_diverse_caps_chunks_per_resume():
    rows = [(_row("RES_x", i, "Analytics", "internship", "2025-26", f"doc {i}"), []) for i in range(5)]
    picked = store._pick_diverse(rows, 5, set())
    assert len(picked) == store.COMPANY_MAX_PER_RESUME
