"""No stored chunk may exceed the embedding model's token window (see
careergpt/chunking.py): past max_seq_length the encoder silently truncates and
the chunk's tail becomes unsearchable."""
from pathlib import Path

import pytest

from careergpt.chunking import (count_tokens, split_header, split_passages,
                                split_text, tokenizer_for)
from careergpt.config import EMBED_MODEL, ROOT


@pytest.fixture(scope="module")
def tok():
    return tokenizer_for(EMBED_MODEL)


def _long_policy() -> str:
    paras = [f"Rule {i}) Students who accept an offer in category {i} may not apply to "
             f"further companies, and must inform the Placement Office in writing within "
             f"{i + 2} days; violations lead to deregistration for the season." for i in range(60)]
    return "[Student Placement Policy 2026-27 | Graded Penalty]\n" + "\n\n".join(paras)


def test_short_text_is_untouched(tok):
    t = "[Doc | Section]\nOne short paragraph."
    assert split_text(t, *tok) == [t]


def test_header_detection():
    assert split_header("[A | B]\nbody")[0] == "[A | B]"
    h, b = split_header("Company: X\nRole: Y\nCandidates: " + "a, " * 200)
    assert h == "Company: X\nRole: Y" and b.startswith("Candidates:")
    assert split_header("plain text\nmore")[0] == ""


def test_long_text_pieces_fit_and_keep_header(tok):
    tokenizer, max_len = tok
    text = _long_policy()
    assert count_tokens(tokenizer, text) > max_len
    pieces = split_text(text, tokenizer, max_len)
    assert len(pieces) > 1
    for p in pieces:
        assert count_tokens(tokenizer, p) <= max_len
        assert p.startswith("[Student Placement Policy 2026-27 | Graded Penalty]\n")
    # nothing lost: every rule sentence lands in some piece
    for i in range(60):
        assert any(f"Rule {i})" in p for p in pieces), i


def test_unbroken_text_is_hard_split(tok):
    tokenizer, max_len = tok
    text = "[D | S]\n" + "certify/student/employed/" * 300  # no whitespace at all
    pieces = split_text(text, tokenizer, max_len)
    assert len(pieces) > 1
    assert all(count_tokens(tokenizer, p) <= max_len for p in pieces)


def test_split_passages_keeps_metadata_and_drops_stale_embedding():
    short = {"id": "s", "text": "short", "doc_title": "T", "section": "S"}
    long_ = {"id": "L", "text": _long_policy(), "doc_title": "Student Placement Policy 2026-27",
             "section": "Graded Penalty", "season": "2026-27"}
    out, embs = split_passages([short, long_], [[1.0], [2.0]], EMBED_MODEL)
    assert out[0] == short and embs[0] == [1.0]
    parts = out[1:]
    assert len(parts) > 1 and all(e is None for e in embs[1:])
    for n, p in enumerate(parts, 1):
        assert p["id"] == f"L#p{n}" and p["parent_id"] == "L"
        assert p["part"] == n and p["parts"] == len(parts)
        assert p["doc_title"] == long_["doc_title"] and p["section"] == "Graded Penalty"
        assert p["season"] == "2026-27"


def test_upsert_never_stores_an_over_long_chunk(tok):
    from careergpt import store
    tokenizer, max_len = tok
    store.upsert_passages("policies", [{"id": "test-long", "text": _long_policy(),
                                        "doc_title": "Student Placement Policy 2026-27",
                                        "section": "Graded Penalty", "source": "t"}])
    col = store.get_collection("policies")
    rows = col.get(where={"parent_id": "test-long"})
    assert len(rows["ids"]) > 1
    assert all(count_tokens(tokenizer, d) <= max_len for d in rows["documents"])
    store.delete_where("policies", {"parent_id": "test-long"})


LIVE = Path(ROOT) / "chroma_db_bge"


@pytest.mark.skipif(not LIVE.exists() or "bge" not in EMBED_MODEL,
                    reason="live BGE index not present")
def test_live_index_has_no_chunk_over_max_seq_length(tok):
    import chromadb
    from careergpt.config import COLLECTIONS
    tokenizer, max_len = tok
    client = chromadb.PersistentClient(path=str(LIVE))
    over = {}
    for key, name in COLLECTIONS.items():
        col = client.get_collection(name)
        bad, off = [], 0
        while True:
            r = col.get(offset=off, limit=5000, include=["documents"])
            if not r["ids"]:
                break
            lens = tokenizer(r["documents"], add_special_tokens=True,
                             truncation=False, verbose=False)["input_ids"]
            bad += [i for i, ids in zip(r["ids"], lens) if len(ids) > max_len]
            off += len(r["ids"])
        if bad:
            over[key] = bad[:5] + ([f"... {len(bad)} total"] if len(bad) > 5 else [])
    assert not over, f"chunks over {max_len} tokens: {over}"
