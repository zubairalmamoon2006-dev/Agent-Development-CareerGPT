"""Single source of truth for settings shared with the data/indexing teammates."""
import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root = parent of the careergpt/ package. Anchoring paths here means a
# script run from ANY working directory sees the same .env, the same Chroma DB
# and the same tool log.
#
# Before this, CHROMA_DIR="./chroma_db" resolved against the current working
# directory, so running a script from the wrong directory silently opened an
# EMPTY database (count 0, no error at all). It bit us twice: one script
# reported "0 chunks" and produced confidently wrong analysis that was only
# caught because it contradicted an earlier run.
ROOT = Path(__file__).resolve().parents[1]

# cwd first (preserves the previous behaviour when run from the repo root),
# then the repo-root .env fills in anything missing.
load_dotenv()
load_dotenv(ROOT / ".env")


def _resolve(path: str) -> str:
    """Anchor relative paths at the repo root; absolute paths pass through
    unchanged (tests and deployments set absolute temp paths).

    A leading separator is checked separately because on Windows a POSIX-style
    path like /var/lib/x has no drive letter, so is_absolute() is False -- it is
    still an intentional root path and must not be prefixed with ROOT.
    """
    p = Path(path)
    raw = str(p)
    if p.is_absolute() or raw[:1] in ("/", "\\"):
        return raw
    return str(ROOT / p)


# Logical key -> actual ChromaDB collection name. Indexing team MUST use these.
COLLECTIONS = {
    "blogs": "careergpt_blogs",
    "booklets": "careergpt_booklets",
    "resumes": "careergpt_resumes",
    "policies": "careergpt_policies",
    # 2026-27 internship portal postings + company PDFs (one posting = several
    # section chunks sharing a doc_key). Searched by internships.py.
    "internship_companies": "careergpt_internship_companies",
    # 2026-27 placement portal postings + company PDFs. Searched by placements.py.
    "placement_companies": "careergpt_placement_companies",
}

CHROMA_DIR = _resolve(os.getenv("CHROMA_DIR", "./chroma_db_bge"))
# Must be the SAME model used at indexing time and query time.
# 2026-12-08: default switched to BAAI/bge-base-en-v1.5 (768-dim, index in
# ./chroma_db_bge), queried WITHOUT the model-card prefix (QUERY_PREFIX_ENABLED=0).
# On the 120-question per-collection gate (eval/collection_gate.py, hybrid on)
# it beat all-MiniLM-L6-v2: recall@5 0.775 vs 0.725, MRR 0.672 vs 0.602; it
# loses on policies (0.833 vs 0.933). See the decision log in eval/README.md.
# This default must keep matching CHROMA_DIR: a mismatch fails LOUD (query dim
# vs index dim raises InvalidArgumentError). Roll back to MiniLM with
# EMBED_MODEL=all-MiniLM-L6-v2 and CHROMA_DIR=./chroma_db in .env.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
# Device the embedding model runs on: "cpu" (default) or "cuda". Queries are a
# single vector and are fine on cpu; the bulk re-embedding migration script
# (migrate_bge.py) sets cuda to move ~39k passages quickly.
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cpu")
TOP_K = int(os.getenv("TOP_K", "5"))
# Per-collection override of TOP_K: TOP_K_<COLLECTION> (e.g. TOP_K_RESUMES=10).
# Resumes default to 10 (2026-12-08): resume patterns are spread across many
# short entries, so the agent sees twice as many. Blogs also default to 10
# (2026-12-08): ~28.5k chunks spread over ~2.7k companies, and top-5 named only
# 3 firms for "which quant firms offer internships?". The other collections use TOP_K.
_TOP_K_DEFAULTS = {"resumes": 10, "blogs": 10}
TOP_K_BY_COLLECTION = {
    key: int(os.getenv(f"TOP_K_{key.upper()}", str(_TOP_K_DEFAULTS.get(key, TOP_K))))
    for key in COLLECTIONS
}
# List mode of search_placement_blogs ("which firms ...", "list all ..."): pull a
# wide pool of blog chunks, then keep the best chunk per company so one firm with
# many posts cannot crowd the others out. On "quantitative trading firms offering
# internships" a 100-chunk pool holds 28 distinct companies (Jane Street, IMC,
# HRT, Tower, Graviton, Citadel, ...) where top-5 held 3.
LIST_POOL_K = int(os.getenv("LIST_POOL_K", "100"))
LIST_MAX_COMPANIES = int(os.getenv("LIST_MAX_COMPANIES", "25"))
# Characters of each company's chunk shown in list mode (the header lines with
# company, post type, role, year and stipend come first in every blog chunk).
LIST_SNIPPET_CHARS = int(os.getenv("LIST_SNIPPET_CHARS", "450"))


# The season in the internship / placement tools, and the oldest season in the blogs.
# Change CURRENT_SEASON when next year's postings are loaded (see seasons.py).
CURRENT_SEASON = os.getenv("CURRENT_SEASON", "2026-27")
BLOG_FIRST_YEAR = 2023

# Internship postings (internships.search_internships): a posting is split into 2-12
# section chunks (overview, eligibility_selection, description parts,
# additional_info). The search pulls INTERN_POOL_K chunks, groups them by posting
# (doc_key), keeps the best INTERN_MAX_JOBS postings (INTERN_MAX_JOBS_COMPANY when
# the query names a company: the most postings one company has is 8) and adds each
# posting's overview + eligibility chunks, so a CPI or deadline question always
# sees them.
INTERN_POOL_K = int(os.getenv("INTERN_POOL_K", "20"))
INTERN_MAX_JOBS = int(os.getenv("INTERN_MAX_JOBS", "5"))
INTERN_MAX_JOBS_COMPANY = int(os.getenv("INTERN_MAX_JOBS_COMPANY", "8"))
# Placement postings (placements.py): same idea. One company can have 25 postings,
# so those beyond PLACE_MAX_JOBS_COMPANY are named in one line each. List mode
# leaves out CPI and deadline when it holds more than PLACE_LIST_FULL_MAX postings.
PLACE_POOL_K = int(os.getenv("PLACE_POOL_K", "20"))
PLACE_MAX_JOBS = int(os.getenv("PLACE_MAX_JOBS", "5"))
PLACE_MAX_JOBS_COMPANY = int(os.getenv("PLACE_MAX_JOBS_COMPANY", "6"))
PLACE_LIST_FULL_MAX = int(os.getenv("PLACE_LIST_FULL_MAX", "120"))


def top_k_for(key: str) -> int:
    """Chunks returned per search for one collection (see TOP_K_BY_COLLECTION)."""
    return TOP_K_BY_COLLECTION.get(key, TOP_K)
# Adaptive chunk count (careergpt/adaptive_k.py): when a search does not pass an
# explicit k, pick it per query from its type (lookup / advice / multi-part) and
# how sharply the cosine scores of a vector pool of ADAPTIVE_POOL_K drop, within
# per-collection [min, max] bounds. "1" (default) = adaptive; "0" = the fixed
# TOP_K_BY_COLLECTION above, the behaviour before 2026-12-09. Costs one extra
# vector query per search (~the time of the search itself, no LLM call).
ADAPTIVE_K_ENABLED = os.getenv("ADAPTIVE_K_ENABLED", "1").strip().lower() in ("1", "true", "yes")
ADAPTIVE_POOL_K = int(os.getenv("ADAPTIVE_POOL_K", "20"))
# Recency preference (2026-12-09, FIXES_LOG #12): policies hold ~15 yearly
# versions of the same notice (e.g. resume verification guidelines 2021-22 ..
# 2026-27). Older, shorter chunks out-scored the current ones on cosine
# (~0.68 vs ~0.645), so "minor on resume" got the 2022-23 rule. For these
# collections the vector channel looks at a wider pool and adds LATEST_BOOST to
# the ranking score of rows whose metadata has is_latest=True, then keeps top k.
# The reported `similarity` stays raw cosine. LATEST_BOOST=0 turns it off.
RECENCY_COLLECTIONS = frozenset(
    c.strip() for c in os.getenv("RECENCY_COLLECTIONS", "policies").split(",") if c.strip())
LATEST_BOOST = float(os.getenv("LATEST_BOOST", "0.05"))
# Query-derived metadata filters (2026-12-10, FIXES_LOG #14). Blogs: a named
# company, an academic year ("2024-25") and internship/placement become a Chroma
# `where`; policies: a named academic year becomes a `season` filter (else the
# LATEST_BOOST above applies as before). If a filtered search returns fewer than
# FILTER_MIN_ROWS chunks, filters are dropped least important first (type, year,
# then company) down to the plain unfiltered search. "0" turns it all off.
METADATA_FILTERS_ENABLED = os.getenv("METADATA_FILTERS_ENABLED", "1").strip().lower() in ("1", "true", "yes")
FILTER_MIN_ROWS = int(os.getenv("FILTER_MIN_ROWS", "3"))
# --- resume tool only (careergpt/resume_search.py) ------------------------- #
# "1" (default) = the resume tool filters on metadata (company, domain, section,
# internship/placement, cycle, department, year of internship), relaxes filters
# when too few rows match, groups results by resume and expands short forms.
# "0" = main's earlier query-text company mode (store.search_resumes). Other
# collections never use this path.
RESUME_SMART_ENABLED = os.getenv("RESUME_SMART_ENABLED", "1").strip().lower() in ("1", "true", "yes")
# Detect company / domain / section from the query text when the model did not
# pass them as tool arguments (also what the free eval gate exercises).
RESUME_AUTO_FILTERS = os.getenv("RESUME_AUTO_FILTERS", "1").strip().lower() in ("1", "true", "yes")
# Candidates ranked inside the filtered set before grouping by resume.
RESUME_POOL_K = int(os.getenv("RESUME_POOL_K", "30"))
# At most this many chunks from one resume in a single result.
RESUME_MAX_PER_RESUME = int(os.getenv("RESUME_MAX_PER_RESUME", "2"))
# Company / short-form alias table (built from the resume data, reviewed 2026-12-08).
RESUME_ALIASES_PATH = _resolve(os.getenv("RESUME_ALIASES_PATH", "./careergpt/data/resume_aliases.json"))
# Hybrid search: a BM25 keyword channel that REORDERS the vector channel's own
# top-k (RRF). The returned set is always vector's top-k, so recall@k cannot
# change — only the order. "0" = pure vector (the pre-hybrid behaviour), "1" =
# hybrid. Set in .env or the environment; flipping back to "0" reverts with no
# code change.
HYBRID_ENABLED = os.getenv("HYBRID_ENABLED", "0").strip().lower() in ("1", "true", "yes")
# Abbreviation expansion: when a query contains a student abbreviation the
# corpus only spells out in full ("Amex" -> "American Express"), search the
# original AND the expanded query and fuse the two vector channels (RRF, weights
# in store._rrf). The alias table and its per-collection safety scoping live in
# store.py; the dictionary is data, not config, because which aliases are safe
# depends on what is actually indexed.
#
# Default "1": on the free gate (eval/gate_expand.py, 2026-12-07) it fixed 6 of
# 7 abbreviation questions that score 0 today, moved overall recall@5 0.714 ->
# 0.857 and MRR 0.581 -> 0.692, and left all 63 pre-existing questions
# byte-identical (no alias occurs in their queries), so the documented baseline
# 0.857/0.698 is unchanged. Costs one extra embed+query only when an alias
# actually fires (~0.1 s). "0" = single-channel, the original behaviour; set it
# in .env or the environment to revert with no code change.
EXPAND_ENABLED = os.getenv("EXPAND_ENABLED", "1").strip().lower() in ("1", "true", "yes")
# Query instruction ("prefix") for models whose card recommends one, e.g. BGE's
# "Represent this sentence for searching relevant passages: ". Default "0" = no
# prefix: on the free gate (eval/collection_gate.py, 2026-12-08, 30 questions per
# collection, hybrid on) BGE without the prefix beat BGE with it, and
# eval/bge_gate_report.md found the same. Models with no instruction (MiniLM)
# are unaffected either way. "1" restores the model-card prefix.
QUERY_PREFIX_ENABLED = os.getenv("QUERY_PREFIX_ENABLED", "0").strip().lower() in ("1", "true", "yes")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TOOL_LOG_PATH = _resolve(os.getenv("TOOL_LOG_PATH", "./logs/tool_calls.jsonl"))
# Hard cap on resume text injected into the prompt (context + cost guard).
MAX_RESUME_CHARS = int(os.getenv("MAX_RESUME_CHARS", "8000"))
# --- deployment (README "Deploying") ---------------------------------------- #
# Private Hugging Face dataset holding the zipped index. Only used when
# CHROMA_DIR has no index (careergpt/bootstrap.py); HF_TOKEN is read there.
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "").strip()
HF_DATASET_FILE = os.getenv("HF_DATASET_FILE", "chroma_db_bge.zip").strip()
# Browser origins allowed to call the API, on top of the local Vite ones:
# comma-separated, e.g. "https://careergpt.vercel.app". The regex (full match) is
# for Vercel preview URLs, which change with every deployment.
CORS_ORIGINS = [
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:4173", "http://127.0.0.1:4173",
] + [o.strip().rstrip("/") for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
CORS_ORIGIN_REGEX = os.getenv("CORS_ORIGIN_REGEX", "").strip() or None
