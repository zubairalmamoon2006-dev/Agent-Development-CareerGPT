"""Resume-only retrieval (careergpt/resume_search.py). No model download, no API key:
a tiny hashing embedding stands in for BGE so the filter / fallback / grouping /
alias logic can be checked offline."""
import hashlib
import re

import chromadb
import numpy as np
import pytest
from chromadb.api.types import EmbeddingFunction

import careergpt.resume_search as rs
import careergpt.store as store


class HashEF(EmbeddingFunction):
    """Bag-of-words hashed into 256 dims: same words -> similar vectors."""

    def __init__(self):
        pass

    def __call__(self, input):
        out = []
        for t in input:
            v = np.zeros(256, dtype=np.float32)
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
        return out

    def embed_query(self, input):
        return self(input)

    @staticmethod
    def name():
        return "test_hash_ef"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashEF()


def _row(rid, n, text, company, *, rtype="internship", cycle="2025-26", domain="Analytics",
         etype="project", dept="Electrical Engineering", yoi=None):
    md = {"resume_id": rid, "recruitment_company": company, "recruitment_type": rtype,
          "recruitment_cycle": cycle, "repository_domain": domain, "entry_type": etype,
          "student_department": dept, "degree": "B.Tech",
          "source": f"{rtype} resume repository {cycle} / {domain} / {company}"}
    if yoi:
        md["year_of_internship"] = yoi
    return {"id": f"{rid}_E{n:03d}", "text": f"Type: {etype}\n{text}", **md}


ROWS = [
    _row("R1", 1, "Credit risk model with XGBoost on card spend data", "American Express"),
    _row("R1", 2, "Customer churn dashboard in Power BI", "American Express"),
    _row("R1", 3, "Fraud detection with graph features", "American Express"),
    _row("R2", 1, "Sales forecasting with ARIMA for retail data", "American express"),
    _row("R3", 1, "Marketing mix model for a bank", "American Express India Pvt. Ltd. (AEIPL)"),
    _row("R4", 1, "Options pricing with Monte Carlo simulation", "Goldman Sachs",
         rtype="placement", domain="Finance"),
    _row("R4", 2, "Head, Finance Club: led 20 member team", "Goldman Sachs",
         rtype="placement", domain="Finance", etype="por"),
    _row("R5", 1, "Low latency order book in C++", "Quadeye", domain="Quant"),
    _row("R6", 1, "Coordinator, Mood Indigo, IIT Bombay: managed hospitality", "Microsoft",
         domain="Software", etype="por", dept="Computer Science and Engineering"),
    _row("R7", 1, "Analytics intern at a bank: built credit dashboards", "Texas Instruments",
         rtype="placement", domain="Core", etype="professional", yoi=3),
    _row("R8", 1, "Strategy project for an FMCG brand", "Strategy&", domain="Consult"),
]


@pytest.fixture()
def resumes(tmp_path, monkeypatch):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    ef = HashEF()
    monkeypatch.setattr(store, "_client", lambda own=False: client)
    monkeypatch.setattr(store, "_embedder", lambda: ef)
    monkeypatch.setattr(store, "split_passages", lambda p, e, m: (p, e))
    monkeypatch.setattr(rs, "HYBRID_ENABLED", False)
    rs._meta_cache.clear()
    store._bm25_cache.clear()
    store.upsert_passages("resumes", [dict(r) for r in ROWS])
    yield
    rs._meta_cache.clear()


def _companies(rows):
    return {r["metadata"]["recruitment_company"] for r in rows}


def test_company_alias_maps_every_spelling(resumes):
    canons, raws, _ = rs.resolve_company("Amex")
    assert canons == ["American Express"]
    assert set(raws) == {"American Express", "American express",
                         "American Express India Pvt. Ltd. (AEIPL)"}


def test_company_misspelling_and_prefix(resumes):
    assert rs.resolve_company("Qaud Eye")[0] == ["Quadeye"]
    assert rs.resolve_company("Goldman")[0] == ["Goldman Sachs"]
    assert rs.resolve_company("Some Unknown Firm")[1] == []
    # two-letter short forms only count in capitals
    assert rs.resolve_company("GS")[0] == ["Goldman Sachs"]
    assert rs.resolve_company("gs")[1] == []


def test_amex_query_returns_only_amex_resumes(resumes):
    rows = rs.search_resume_rows("amex intern projects", k=4)
    assert rows and _companies(rows) <= {"American Express", "American express",
                                         "American Express India Pvt. Ltd. (AEIPL)"}
    # grouped: at most 2 chunks from resume R1 although it has 3 matching chunks
    assert sum(r["metadata"]["resume_id"] == "R1" for r in rows) <= 2


def test_small_filtered_set_is_returned_whole_then_relaxed(resumes):
    res = rs.search_resume("projects", k=3, company="Quadeye")
    assert res["rows"][0]["metadata"]["recruitment_company"] == "Quadeye"
    assert res["rows"][0]["match"] == "filtered"
    # only 1 Quadeye chunk: the rest come from a relaxed search and say so
    assert len(res["rows"]) == 3
    assert all(r["match"] != "filtered" for r in res["rows"][1:])
    assert any("relaxed" in n for n in res["notes"])


def test_explicit_filters(resumes):
    rows = rs.search_resume_rows("what did they lead", k=5, company="Goldman Sachs",
                                 entry_type="por", recruitment_type="placement")
    assert rows[0]["id"] == "R4_E002" and rows[0]["match"] == "filtered"
    rows = rs.search_resume_rows("past internships", k=1, entry_type="professional",
                                 year_of_internship=3)
    assert rows[0]["id"] == "R7_E001"
    rows = rs.search_resume_rows("anything", k=1, department="CSE")
    assert rows[0]["metadata"]["student_department"] == "Computer Science and Engineering"


def test_domain_and_section_detected_from_text(resumes):
    f, _ = rs.build_filters("What PORs do software applicants hold?")
    assert set(f) == {"entry_type", "domain"}
    assert f["domain"][0] == {"repository_domain": "Software"}
    # two different domains named -> no domain filter
    f, _ = rs.build_filters("quant or consulting projects")
    assert "domain" not in f


def test_ordinary_words_are_not_companies(resumes):
    assert rs.detect_company("consulting strategy projects") is None
    assert rs.detect_company("projects at Strategy&") == "Strategy&"


def test_short_form_expansion():
    text, notes = rs.expand_terms("MI coordinator PORs")
    assert "Mood Indigo" in text and notes == ["MI = Mood Indigo"]
    assert rs.expand_terms("mi casa")[1] == []          # lower-case 2-letter: no


def test_formatted_output_groups_by_resume_and_shows_labels(resumes):
    out = rs.search_resumes("amex intern projects", k=4)
    assert out.startswith("Filters: company=American Express")
    assert "=== Resume 1: internship | 2025-26 | Analytics |" in out
    assert "source=internship resume repository" in out


def test_unknown_company_is_reported_not_guessed(resumes):
    out = rs.search_resumes("projects", company="Zyxwv Capital")
    assert "not in the resume repository" in out


def test_other_collections_do_not_use_the_resume_path(resumes, monkeypatch):
    called = []
    monkeypatch.setattr(rs, "search_resume_rows", lambda *a, **k: called.append(1) or [])
    store.upsert_passages("blogs", [{"id": "b1", "text": "Amex internship stipend",
                                     "source": "placement_blog_2025"}])
    assert store.search_rows("blogs", "amex", k=1)[0]["id"] == "b1"
    assert called == []
    store.search_rows("resumes", "amex", k=1)
    assert called == [1]


def test_killswitch_restores_plain_search(resumes, monkeypatch):
    monkeypatch.setattr(store, "RESUME_SMART_ENABLED", False)
    rows = store.search_rows("resumes", "amex intern projects", k=3)
    assert all("match" not in r for r in rows)
