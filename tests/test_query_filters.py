"""Query-derived metadata filters for blogs and policies (FIXES_LOG #14)."""
from careergpt import store

NAMES = ["Jane Street", "D.E. Shaw", "DE Shaw", "D.E.Shaw", "D.E. Shaw IAF Open",
         "Citadel Securities", "Tower Research Capital", "Capital One",
         "JP Morgan Chase & Co.", "Hudson River Trading", "EY", "Morgan Stanley",
         "Placements 2023-24", "Prepare For Core", "Bombay Shirts", "Strategy"]


class _MetaCol:
    def __init__(self, names):
        self.names = names

    def count(self):
        return len(self.names)

    def get(self, include=None, where=None):
        return {"metadatas": [{"company": n} for n in self.names], "documents": []}


def _patch(monkeypatch, prose=("bombay", "prepare", "placement")):
    monkeypatch.setattr(store, "get_collection", lambda key: _MetaCol(NAMES))
    monkeypatch.setattr(store, "_blog_company_cache", None)
    monkeypatch.setattr(store, "_prose_words", lambda: frozenset(prose))


def _companies(q):
    return set().union(*store.blog_companies_in_query(q).values()) \
        if store.blog_companies_in_query(q) else set()


def test_company_spellings_and_aliases(monkeypatch):
    _patch(monkeypatch)
    assert _companies("What roles does Jane Street offer?") == {"Jane Street"}
    # every spelling of the firm is collected, including post-title variants
    assert _companies("DE Shaw interview") == {"D.E. Shaw", "DE Shaw", "D.E.Shaw",
                                               "D.E. Shaw IAF Open"}
    assert _companies("Does Citadel hire interns?") == {"Citadel Securities"}
    assert _companies("Tower Research stipend") == {"Tower Research Capital"}
    assert _companies("HRT shortlist") == {"Hudson River Trading"}
    assert _companies("JP Morgan roles") == {"JP Morgan Chase & Co."}  # not Morgan Stanley
    assert _companies("capital one analyst") == {"Capital One"}
    assert _companies("What roles does EY offer?") == {"EY"}


def test_ordinary_words_and_post_titles_are_not_companies(monkeypatch):
    _patch(monkeypatch)
    for q in ("how do i prepare for consulting interviews",
              "Placements 2023-24 timeline", "interns from IIT Bombay",
              "strategy roles on campus", "they want an eye test", "tower of hanoi"):
        assert _companies(q) == set(), q


def test_blog_filters_order_and_fields(monkeypatch):
    _patch(monkeypatch)
    f = store.blog_filters("Jane Street internship stipend 2024-25")
    assert [n for n, _, _ in f] == ["company", "year", "type"]
    assert f[1][1] == {"year": {"$in": ["2024-25"]}}
    assert f[2][1] == {"domain": "internship"}
    assert store.blog_filters("internship vs placement offers") == []  # both -> no type


def test_policy_season_only_with_year():
    assert store.policy_filters("resume guidelines") == []
    assert store.policy_filters("average package in 2023-24") == \
        [("season", {"season": {"$in": ["2023-24"]}}, "2023-24")]


def test_fallback_drops_least_important_filter(monkeypatch):
    calls = []

    def fake_rows(key, query, k, where=None):
        calls.append(where)
        if where is None:
            return [{"id": f"u{i}"} for i in range(5)]
        if "$and" in where:          # company + year: too few
            return [{"id": "x"}]
        return [{"id": f"c{i}"} for i in range(4)]  # company only

    monkeypatch.setattr(store, "search_rows", fake_rows)
    monkeypatch.setattr(store, "FILTER_MIN_ROWS", 3)
    monkeypatch.setattr(store, "query_filters", lambda key, q: [
        ("company", {"company": {"$in": ["Jane Street"]}}, "Jane Street"),
        ("year", {"year": {"$in": ["2022-23"]}}, "2022-23")])
    rows, applied, dropped = store.filtered_search_rows("blogs", "q")
    assert [r["id"] for r in rows] == ["c0", "c1", "c2", "c3"]
    assert applied == [("company", "Jane Street")] and dropped == [("year", "2022-23")]

    # nothing filtered survives -> plain unfiltered search
    monkeypatch.setattr(store, "search_rows",
                        lambda key, query, k, where=None: [] if where else [{"id": "u"}] * 5)
    rows, applied, dropped = store.filtered_search_rows("blogs", "q")
    assert len(rows) == 5 and applied == [] and len(dropped) == 2


def test_flag_off_and_other_collections(monkeypatch):
    monkeypatch.setattr(store, "METADATA_FILTERS_ENABLED", False)
    assert store.query_filters("policies", "rules for 2023-24") == []
    monkeypatch.setattr(store, "METADATA_FILTERS_ENABLED", True)
    assert store.query_filters("booklets", "2023-24 guide") == []


def test_note_wording():
    note = store._query_filter_note("blogs", [("company", "Jane Street")], [("year", "2022-23")])
    assert note.startswith("FILTERED: only 'blogs' passages with company = Jane Street")
    assert "never fill the gap" in note and "FILTER RELAXED" in note
    assert store._query_filter_note("blogs", [], []) == ""
