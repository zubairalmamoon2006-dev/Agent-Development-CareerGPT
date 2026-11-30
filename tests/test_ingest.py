"""Offline tests for ingest.py helpers — no model load, no data files needed."""
import json

from ingest import friendly_source, load_records, normalize


def test_normalize_drops_nulls_and_non_scalars():
    meta = {"year": 2025, "company": "FinCo", "note": None, "tags": ["a"], "score": 0.8}
    out = normalize(meta)
    assert out["year"] == 2025 and out["company"] == "FinCo" and out["score"] == 0.8
    assert "note" not in out and "tags" not in out
    assert out["source"]  # contract: every passage gets a citation label


def test_normalize_adds_source_for_booklet_records():
    uni = normalize({"source_type": "univ_intern_booklet", "edition": "2025-26",
                     "program_name": "OIST"})
    assert uni["source"] == "University Internship Booklet 2025-26"
    grad = normalize({"source_type": "grad_booklet",
                      "source_document": "GRAD_Booklet'26.pdf"})
    assert grad["source"] == "GRAD_Booklet'26.pdf"
    plain = normalize({"source_document": "placement_blog_2025.pdf"})
    assert plain["source"] == "placement_blog_2025.pdf"


def test_normalize_never_overwrites_existing_source():
    assert normalize({"source": "placement_blog_2025"})["source"] == "placement_blog_2025"


def test_load_records_scrubs_roll_numbers(tmp_path):
    from ingest import load_records
    rec = {"id": "x1",
           "text": "Candidates: 200070085 (Congratulations) Stipend 40,000 INR Year 2024-25",
           "metadata": {"candidate": "210040045", "year": "2024-25"}}
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    out = load_records(str(p))
    assert "200070085" not in out[0]["document"]
    assert "[roll number removed]" in out[0]["document"]
    assert "40,000" in out[0]["document"] and "2024-25" in out[0]["document"]  # kept
    assert out[0]["metadata"]["candidate"] == "[roll number removed]"
    assert out[0]["metadata"]["year"] == "2024-25"


def test_scrub_roll_numbers_pattern():
    from careergpt.middleware import scrub_roll_numbers
    assert scrub_roll_numbers("id 200070085 done") == "id [roll number removed] done"
    assert scrub_roll_numbers("stipend 40,000 / 2024-25 / 12345") == "stipend 40,000 / 2024-25 / 12345"
    assert scrub_roll_numbers("mixed 220010045 and 987654321") == "mixed [roll number removed] and 987654321"
    assert scrub_roll_numbers("") == ""
    # older alphanumeric roll formats
    assert scrub_roll_numbers("19D070015 and 22M1075") == "[roll number removed] and [roll number removed]"
    assert scrub_roll_numbers("Batch B2B and v2 API") == "Batch B2B and v2 API"


def test_normalize_strips_auto_collection_field():
    assert "collection" not in normalize({"collection": "booklets", "year": 2025})


def test_load_records_accepts_wrapped_and_bare_lists(tmp_path):
    rec = {"id": "x1", "document": "text", "metadata": {}}
    wrapped = tmp_path / "w.json"
    wrapped.write_text(json.dumps({"records": [rec]}), encoding="utf-8")
    bare = tmp_path / "b.json"
    bare.write_text(json.dumps([rec]), encoding="utf-8")
    assert load_records(str(wrapped)) == [rec]
    assert load_records(str(bare)) == [rec]


def test_load_records_rejects_missing_id(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"document": "no id"}]), encoding="utf-8")
    try:
        load_records(str(bad))
        raise AssertionError("expected AssertionError for missing id")
    except AssertionError as e:
        assert "missing id" in str(e)


def test_load_records_dedupes_repeated_ids(tmp_path):
    from ingest import load_records
    p = tmp_path / "x.jsonl"
    p.write_text("\n".join(json.dumps({"id": "a", "text": t, "metadata": {}}) for t in ("one", "two", "three")),
                 encoding="utf-8")
    out = load_records(str(p))
    assert [r["id"] for r in out] == ["a", "a__1", "a__2"]


def test_friendly_source_policy_doc_title():
    from ingest import friendly_source
    assert friendly_source({"source_type": "policy_pdf", "doc_title": "Student Placement Policy 2026-27"}) \
        == "Student Placement Policy 2026-27"
