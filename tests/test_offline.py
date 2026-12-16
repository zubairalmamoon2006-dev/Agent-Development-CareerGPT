"""No LLM / API key needed: checks the retrieval layer and middleware wiring."""
import os, tempfile
os.environ["CHROMA_DIR"] = tempfile.mkdtemp()
os.environ["TOOL_LOG_PATH"] = os.path.join(tempfile.mkdtemp(), "log.jsonl")

from careergpt.store import search
from careergpt.tools import search_placement_blogs, ALL_TOOLS


def test_empty_collection_message():
    assert "empty" in search("blogs", "anything").lower()


def test_search_after_seed():
    import seed_dummy_data as s
    from careergpt.store import upsert_passages
    for k, rows in s.DUMMY.items():
        upsert_passages(k, [{"id": f"d{k}{i}", "text": t, "source": src, "dummy": True}
                            for i, (t, src) in enumerate(rows)])
    out = search_placement_blogs.invoke({"query": "analytics internship"})
    assert "source=" in out and "similarity=" in out


def test_list_mode_returns_one_passage_per_company():
    """search_placement_blogs(list_all=True): many chunks of one firm collapse
    to one block, so other firms are not crowded out."""
    from careergpt.store import company_key, upsert_passages
    rows = [{"id": f"lm{i}", "text": f"Company: {c}\nRole: Quant Trading Intern {i}",
             "source": "placement_blog_2024-25", "company": c, "domain": "internship"}
            for i, c in enumerate(["Optiver"] * 6 + ["Jane Street", "IMC Trading",
                                                       "Graviton Research Capital LLP",
                                                       "Graviton"])]
    upsert_passages("blogs", rows)
    out = search_placement_blogs.invoke({"query": "quant trading intern", "list_all": True,
                                         "domain": "internship"})
    assert out.startswith("LIST MODE")
    assert out.count("company=Optiver ") == 1
    for c in ("Jane Street", "IMC Trading"):
        assert f"company={c} " in out
    assert out.count("company=Graviton") == 1
    assert "source=placement_blog_2024-25" in out
    assert company_key("D.E. Shaw") == company_key("DE Shaw India Pvt. Ltd.") == "de shaw"


def test_seven_tools_registered():
    assert len(ALL_TOOLS) == 7


def test_hybrid_matches_vector_format_and_killswitch():
    """HYBRID_ENABLED=1 must keep the exact tool-output contract, and the flag
    must be a real kill-switch (flag off == pure vector results)."""
    import seed_dummy_data as s
    import careergpt.store as st

    rows = s.DUMMY.get("blogs") or next(iter(s.DUMMY.values()))
    st.upsert_passages("blogs", [{"id": f"h{i}", "text": t, "source": src}
                                 for i, (t, src) in enumerate(rows)])

    st.HYBRID_ENABLED = False
    vector = st.search("blogs", "analytics internship")
    vrows = st.search_rows("blogs", "analytics internship", 5)
    st.HYBRID_ENABLED = True
    hybrid = st.search("blogs", "analytics internship")
    hrows = st.search_rows("blogs", "analytics internship", 5)
    st.HYBRID_ENABLED = False  # leave the flag as the default for other tests

    for out in (vector, hybrid):
        assert "source=" in out and "similarity=" in out
        # a FILTERED note line may precede the passages (FIXES_LOG #14)
        body = out.split("\n\n", 1)[1] if out.startswith("FILTER") else out
        assert body.startswith("[1]")
    # same corpus, same k -> same number of result blocks from either path
    assert vector.count("] source=") == hybrid.count("] source=") > 0
    # constrained fusion: the SET is always exactly vector's top-k, so recall@k
    # can never differ between the flag's two positions — only the order.
    assert hrows and {r["id"] for r in hrows} == {r["id"] for r in vrows}
    assert len(hrows) == len(vrows)


def test_rrf_is_weighted_and_stable():
    """Weighted RRF: a channel's weight scales its contribution, and ties keep
    the vector channel's order (deterministic output for the model)."""
    from careergpt.store import _rrf

    vec = ["a", "b", "c"]
    kw = ["c", "a"]
    # vector strongly weighted -> its own order survives even where BM25 differs
    assert _rrf([vec, kw], [4.0, 0.25], k=3)[0] == "a"
    # zero-weight channel contributes nothing: result equals single channel
    assert _rrf([vec, kw], [1.0, 0.0], k=3) == vec
    # a keyword-only row can still enter the top-k (the rescue case)
    assert "c" in _rrf([vec, kw], [1.0, 1.0], k=3)


def test_query_expansion_scopes_aliases_and_keeps_the_original():
    """EXPAND_ENABLED: an abbreviation is spelled out only where it is safe to
    do so, and search_rows still returns the normal top-k row shape."""
    import careergpt.store as st

    # fires in the collection the alias is scoped to ...
    assert st._expand_query("Which roles does Amex hire for?", "blogs") \
        == "Which roles does American Express hire for?"
    # ... stays silent where the same letters mean something else (booklets:
    # "gs" = General Studies) or where the abbreviation carries real signal
    # (resumes: "amex" occurs in 4 chunks) ...
    assert st._expand_query("Does GS come to campus?", "booklets") is None
    assert st._expand_query("Which roles does Amex hire for?", "resumes") is None
    # ... and never fires without an alias, so the documented baseline is inert
    assert st._expand_query("analytics internship", "blogs") is None
    # whole-word only: "msgs" must not be read as "gs"; the full form keeps its
    # canonical casing (that is what the measured gate embedded)
    assert st._expand_query("amex and msgs and bcg", "blogs") \
        == "American Express and msgs and Boston Consulting"

    import seed_dummy_data as s
    rows = s.DUMMY.get("blogs") or next(iter(s.DUMMY.values()))
    st.upsert_passages("blogs", [{"id": f"x{i}", "text": t, "source": src}
                                 for i, (t, src) in enumerate(rows)])
    flag = st.EXPAND_ENABLED
    st.EXPAND_ENABLED = True
    try:
        got = st.search_rows("blogs", "Which roles does Amex hire for?", 5)
    finally:
        st.EXPAND_ENABLED = flag   # leave the flag as it was for other tests
    assert 0 < len(got) <= 5
    assert all({"id", "document", "metadata", "similarity"} <= set(r) for r in got)
