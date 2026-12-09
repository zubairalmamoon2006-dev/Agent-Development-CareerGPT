"""Stipend mode: stipend parsing, INR conversion and the exhaustive ranking (no LLM)."""
import os, tempfile
os.environ.setdefault("CHROMA_DIR", tempfile.mkdtemp())

from careergpt.stipends import INR_PER, parse_stipend


def _p(text):
    r = parse_stipend(text)
    return r and (r["amount"], r["currency"], r["period"])


def test_parse_formats():
    assert _p("INR 1,10,000/month") == (110000, "INR", "month")      # Indian grouping
    assert _p("1.00,000 INR/month") == (100000, "INR", "month")      # typo'd separator
    assert _p("25ooo INR/month") == (25000, "INR", "month")
    assert _p("44,750 USD/month") == (44750, "USD", "month")
    assert _p("HKD 1,66,666/ month") == (166666, "HKD", "month")
    assert _p("$3000 CAD/month") == (3000, "CAD", "month")           # word after wins over $
    assert _p("1,000 Euro/month") == (1000, "EUR", "month")
    assert _p("22 euros/day") == (22, "EUR", "day")
    assert _p("USD 7100") == (7100, "USD", "unstated")
    assert _p("INR 0-50,000") == (50000, "INR", "unstated")          # range: the top


def test_parse_takes_largest_base_figure():
    # tiers by degree: the largest; "2nd"/"1st" are not amounts
    assert _p("For All 3rd Year: 20,000 INR/month, For All 2nd Year: 15,000 INR/month & "
              "For MSc 1st Year: 10,000 INR/month") == (20000, "INR", "month")
    assert _p("15,000 INR/Month for B.Tech 2nd year and 18,000INR/Month for B.Tech 3rd year") \
        == (18000, "INR", "month")
    # allowances and increments are not stipend
    assert _p("861 EUR + Travel Allowance (1050 EUR)")[0] == 861
    assert _p("20,000 INR/Month + 10,000 increment (based on performance)")[0] == 20000


def test_parse_no_figure():
    for t in ("Unspecified", "Unpaid", "Performance-based", "Through DAAD-WISE program",
              "None", "0 INR/month", ""):
        assert parse_stipend(t) is None, t


def test_conversion_to_inr_month():
    assert parse_stipend("1,000 USD/month")["inr_month"] == 1000 * INR_PER["USD"]
    assert parse_stipend("22 euros/day")["inr_month"] == 22 * INR_PER["EUR"] * 30


def test_ranking_is_exhaustive_ordered_and_filtered():
    from careergpt.store import get_collection, upsert_passages
    from careergpt.tools import search_placement_blogs
    rows = [  # company, stipend, year
        ("Hudson River Trading", "44,750 USD/month", "2025-26"),
        ("Jane Street", "187,500 HKD/month", "2025-26"),
        ("IMC Trading", "1,250,000 INR/month", "2025-26"),
        ("WinZO", "2,25,000 INR/month", "2024-25"),
        ("Goldman Sachs", "260,000 INR/month", "2025-26"),
        ("Goldman Sachs", "150,000 INR/month", "2023-24"),
        ("Small Startup", "30,000 INR/month", "2025-26"),
        ("Unpaid Lab", "Unpaid", "2025-26"),
    ]
    upsert_passages("blogs", [
        {"id": f"st{i}", "text": f"Company: {c}\nStipend / Compensation: {s}",
         "source": f"placement_blog_{y}", "company": c, "role": "Intern", "domain": "internship",
         "year": y, "stipend": s, "chunk_type": "profile_iaf"}
        for i, (c, s, y) in enumerate(rows)])
    try:
        out = search_placement_blogs.invoke({"query": "x", "rank_by_stipend": True,
                                             "min_stipend_inr": 100000})
        assert out.startswith("STIPEND MODE") and "5 companies" in out and "showing ALL 5" in out
        order = [c for c in ("Hudson River", "Jane Street", "IMC Trading", "Goldman Sachs", "WinZO")]
        pos = [out.index(f"company={c}") for c in order]
        assert pos == sorted(pos)
        assert "Small Startup" not in out and "Unpaid Lab" not in out
        assert "44,750 USD/month ≈ ₹" in out and "CHECK" in out          # verbatim + converted
        assert "Other offers: 150,000 INR/month (2023-24)" in out      # Goldman's 2nd year
        top2 = search_placement_blogs.invoke({"query": "x", "rank_by_stipend": True, "top_n": 2})
        assert "top 2 of 6" in top2 and "IMC" not in top2               # count kept when cut
        y = search_placement_blogs.invoke({"query": "x", "rank_by_stipend": True,
                                           "year": "2024-25"})
        assert "1 companies" in y and "WinZO" in y
    finally:  # the test DB is shared per run; other tests expect an empty blogs collection
        get_collection("blogs").delete(ids=[f"st{i}" for i in range(len(rows))])
