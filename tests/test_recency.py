"""Recency preference for versioned policy notices (FIXES_LOG #12)."""
from careergpt import store


class _FakeCol:
    def __init__(self, rows):
        self.rows = rows  # (id, similarity, metadata)

    def query(self, query_texts, n_results, where=None):
        rows = sorted(self.rows, key=lambda r: -r[1])[:n_results]
        return {"ids": [[r[0] for r in rows]],
                "documents": [["doc " + r[0] for r in rows]],
                "metadatas": [[r[2] for r in rows]],
                "distances": [[1 - r[1] for r in rows]]}


ROWS = [("old1", 0.68, {"season": "2022-23", "is_latest": False}),
        ("old2", 0.67, {"season": "2023-24", "is_latest": False}),
        ("new1", 0.645, {"season": "2026-27", "is_latest": True}),
        ("misc", 0.60, {"season": "2024-25", "is_latest": False})]


def test_latest_row_beats_older_near_copy(monkeypatch):
    monkeypatch.setattr(store, "LATEST_BOOST", 0.05)
    out = store._vector_topk(_FakeCol(ROWS), "policies", "q", 2, 4, None)
    assert [r["id"] for r in out] == ["new1", "old1"]
    assert abs(out[0]["similarity"] - 0.645) < 1e-9  # raw cosine kept


def test_other_collections_and_zero_boost_unchanged(monkeypatch):
    out = store._vector_topk(_FakeCol(ROWS), "blogs", "q", 2, 4, None)
    assert [r["id"] for r in out] == ["old1", "old2"]
    monkeypatch.setattr(store, "LATEST_BOOST", 0.0)
    out = store._vector_topk(_FakeCol(ROWS), "policies", "q", 2, 4, None)
    assert [r["id"] for r in out] == ["old1", "old2"]


def test_version_tag():
    assert store._version_tag({"season": "2026-27", "is_latest": True}) == \
        " season=2026-27 latest=yes"
    assert store._version_tag({"is_latest": "false"}) == " latest=no"
    assert store._version_tag({}) == ""
