"""Eligibility mode: open_for parsing and the exhaustive minor scan (no LLM)."""
import os, tempfile
os.environ["CHROMA_DIR"] = tempfile.mkdtemp()

from careergpt.eligibility import minors_in


def test_minor_parsing_variants():
    assert minors_in("All 3rd Year CSE, EE and students with C-MInDS or CS minor") == {"CS", "DS"}
    assert minors_in("those who are pursuing a\xa0minor in CMINDS or CS.") == {"CS", "DS"}
    assert minors_in("all UG 3rd year students with C-MInDS/ CS minor") == {"CS", "DS"}
    assert minors_in("a minor in Data Science or Computer Science") == {"CS", "DS"}
    assert minors_in("All B.Tech and Dual Degree with CS/CMINDS minor only.") == {"CS", "DS"}
    # CSE and EE are majors here; only DS is a minor
    assert minors_in("All 3rd Year B.Tech CSE, EE, & DS Minor Students only") == {"DS"}
    assert minors_in("all UG students with a minor in SysCon or IEOR") == {"SysCon", "IEOR"}
    assert minors_in("3rd year CSE, Electrical, EP and all UG students") == set()


def test_scan_lists_every_company_and_filters():
    from careergpt.store import get_collection, upsert_passages
    from careergpt.tools import search_placement_blogs
    rows = [
        ("Qube Research & Technologies India", "Quant Research Intern", "internship", "2025-26",
         "3rd year CSE and all UG 3rd year students with C-MInDS/ CS minor"),
        ("Bloomberg", "Software Engineer Internship", "internship", "2025-26",
         "All 3rd Year CSE and all B.Tech students with C-MInDS or CSE minor"),
        ("Nikko Co. Ltd", "Summer Intern", "internship", "2024-25",
         "UG 3rd year CSE & all 3rd year students with DS minor"),
        ("Optiver", "Quant Trader", "internship", "2025-26", "3rd year CSE, EE"),
        ("AB Inbev GCC", "Machine Learning Engineer", "placement", "2025-26",
         "All students with CS or DS minor"),
    ]
    upsert_passages("blogs", [
        {"id": f"el{i}", "text": f"Company: {c}\nOpen For: {of}", "source": f"placement_blog_{y}",
         "company": c, "role": r, "domain": d, "year": y, "open_for": of}
        for i, (c, r, d, y, of) in enumerate(rows)])
    out = search_placement_blogs.invoke({"query": "x", "eligible_minor": "CS or DS",
                                         "domain": "internship"})
    assert out.startswith("ELIGIBILITY MODE") and "3 distinct companies" in out
    for c in ("Qube Research", "Bloomberg", "Nikko"):
        assert f"company={c}" in out
    assert "Optiver" not in out and "AB Inbev" not in out
    assert out.index("## Quant") < out.index("## Software") < out.index("## Other")
    only_cs = search_placement_blogs.invoke({"query": "x", "eligible_minor": "CS",
                                             "domain": "internship", "year": "2025-26"})
    try:
        assert "2 distinct companies" in only_cs and "Nikko" not in only_cs
    finally:  # the test DB is shared per run; other tests expect an empty blogs collection
        get_collection("blogs").delete(ids=[f"el{i}" for i in range(len(rows))])
