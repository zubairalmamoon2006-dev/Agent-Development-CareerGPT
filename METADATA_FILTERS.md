# Metadata filtering in CareerGPT

Updated 2026-12-11. This file lists every place where CareerGPT narrows or ranks search results using the metadata stored on each chunk, rather than text similarity alone. It also says which ChromaDB folder to share so the code runs.

## Summary by collection

| Collection | Chunks | Metadata filters | Where in code |
|---|---|---|---|
| `resumes` | 8,013 | Company mode, plus year, internship/placement, domain and entry-type filters | `store.search_resumes` |
| `blogs` | 28,539 | Company, year and internship/placement filters (new, #14); a type filter in list mode; full scans for minor eligibility and stipend ranking | `store.filtered_search_rows`, `store.search_companies`, `eligibility.py`, `stipends.py` |
| `policies` | 273 | Season filter when a year is named (new, #14); otherwise a boost for the newest version; season and "latest" tags in the output | `store.filtered_search_rows`, `store._vector_topk`, `store._version_tag` |
| `internship_companies` | 1,298 | Company filter when a company is named; results grouped by posting (`doc_key`) with overview + eligibility always attached | `internships.search_internships` |
| `placement_companies` | 3,248 | Company filter when a company is named; results grouped by posting with overview + eligibility always attached; list mode with a city filter | `placements.search_placements` |
| `booklets` | 2,669 | None: plain search (vector + BM25 hybrid) | `store.search` |

"Filter" here means a ChromaDB `where` clause, or a scan over the metadata, decided from what the student's question says. The model never sets these filters itself; code reads them from the query. The one exception is the blog tool's parameters (`list_all`, `domain`, `eligible_minor`, `year`, `rank_by_stipend`), which the model sets when it calls the tool.

---

## 1. Resumes (`search_resume_patterns`)

Metadata used: `company`, `recruitment_cycle` (year), `recruitment_type` (internship/placement), `repository_domain`, `entry_type`, `resume_id`.

### 1a. Ranked filters (year, type, domain, entry type)
- **Year:** "2025-26" in the question becomes `recruitment_cycle in [2025-26]`.
- **Internship or placement:** "intern"/"internship" or "placement"/"placed"/"full-time" becomes `recruitment_type`. If the question says both, no type filter is used.
- **Domain:** words map to `repository_domain`. For example, "analytics / data science" maps to Analytics, "software / SDE / developer" to Software, "quant / trading" to Quant, "consulting" to Consult and Strategy. There are also mappings for Finance, Core, Product Management, FMCG and Design.
- **Entry type:** "projects" matches project/research/hackathon entries; "POR" matches positions of responsibility; "skills" matches skills.
- **Ranking, not hard cutting:** chunks matching every filter come first. Then the least important filter is dropped, one at a time (entry type, then domain, then type, then year), to fill the remaining slots. Chunks that only partly match are tagged `match=PARTIAL (other year: 2024-25)` etc. The model is told to put them last, under their own label.

### 1b. Company mode
- If the question names a company found in the resume metadata ("projects for an Amex internship"), results come only from that company's resumes (`company in [...]`). Abbreviations such as Amex, GS and McK are expanded first.
- Results are grouped by `repository_domain`, one block per domain the company hires into (for example Analytics AND Software for Amex). Each domain gets 2 to 5 passages depending on how many resumes it has, with at most 2 from any one resume. Near-duplicate re-uploads are removed.
- Each block header shows how many internship and placement resumes the domain has, and from which years. The year, type and domain filters from 1a still apply inside each block.

FIXES_LOG #8, plus the resume filter work of 2026-12-08.

---

## 2. Blogs (`search_placement_blogs`)

Metadata used: `company`, `year` (2023-24, 2024-25, 2025-26), `domain` (internship or placement), `open_for`, `stipend`.

### 2a. Company, year and type filters on normal search (new, FIXES_LOG #14)
- **Company:** if the question names a firm, only that firm's posts are searched. The name is matched against every spelling of `company` in the blog metadata. For example, "DE Shaw" also matches "D.E. Shaw", "D.E.Shaw" and "DE Shaw India Pvt. Ltd.", and "Citadel" matches "Citadel Securities". Abbreviations are expanded: Amex, GS, BofA, BCG, HRT, JP Morgan / JPM, and "EY" when written in capitals. Guards stop ordinary words and post titles from counting as companies, for example "prepare for", "Placements 2023-24", "Bombay" and "strategy".
- **Year:** "2024-25" in the question becomes `year in [2024-25]`.
- **Internship or placement:** becomes `domain = internship` or `domain = placement`. If both are mentioned, no type filter is used.
- **Fallback:** if a filtered search returns fewer than 3 chunks (`FILTER_MIN_ROWS`), filters are dropped least important first (type, then year, then company), ending at the plain unfiltered search. Recall can therefore never fall below the old behaviour.
- **What the model sees:** a first line such as `FILTERED: only 'blogs' passages with company = Jane Street; year = 2024-25 are shown.` When a company filter is on, the model is also told not to fill gaps with other firms. If filters were dropped, it sees `FILTER RELAXED: ...` and is told to check each passage's company and year.
- **Effect:** on 22 company questions, the share of returned chunks about the named firm went from 0.91 to 1.00 (HRT 0 to 1.00, JP Morgan 0 to 1.00, EY 0.33 to 1.00). Collection-gate recall and MRR were unchanged for all four collections.

### 2b. List mode type filter (`list_all=True`)
- For "which firms offer ...?" questions, the tool searches 100 chunks and keeps the best chunk per company (up to 25). The model's `domain` parameter ("internship" or "placement") becomes a `where` filter on `domain`. List mode does not use the 2a filters.

### 2c. Minor eligibility scan (`eligible_minor`)
- Scans the `open_for` field of every IAF/JAF post (no semantic search) to list every company that admits a CS or DS (C-MInDS) minor, or another minor. Can be narrowed by `domain` and `year`. Results are grouped as Quant / Software, AI/ML & data / Other. FIXES_LOG #10.

### 2d. Stipend ranking scan (`rank_by_stipend`)
- Scans the `stipend` field of every internship post, converts foreign currencies to INR a month, and ranks companies by their highest offer. Can be narrowed by `year` and a minimum stipend (`min_stipend_inr`). Internship posts only. FIXES_LOG #13.

---

## 3. Policies (`search_institute_policies`)

Metadata used: `season` (2021-22 to 2026-27), `is_latest`.

### 3a. Season filter when a year is named (new, FIXES_LOG #14)
- "2023-24" in the question becomes `season in [2023-24]`. The same fallback as blogs applies: fewer than 3 chunks and the filter is dropped.

### 3b. Newest-version boost when no year is named (FIXES_LOG #12)
- Policies hold about 15 yearly copies of the same notices. Search looks at a wider pool (20 chunks or 3 times k), adds 0.05 to the score of chunks with `is_latest=True`, then keeps the top k. The `similarity` shown stays the raw cosine. Controlled by `LATEST_BOOST` (0 = off) and `RECENCY_COLLECTIONS`.

### 3c. Version tags in the output
- Each policy chunk is shown with `season=2026-27 latest=yes/no`, and the prompt tells the model to follow the newest season when seasons disagree.

---

## 4. Booklets (`search_career_booklets`)

No metadata filters. Booklets use vector search with the BM25 keyword reorder (hybrid) and adaptive k, like every collection.

---

## 5. Internship postings 2026-27 (`search_internship_companies`)

Data: the 2026 autumn portal export plus 18 company PDFs: 1,298 chunks, 127 companies, 235 postings. `prep_internships.py` only adds `company`, `academic_year`, `domain` and a readable `source`; chunk text and ids are unchanged.

The tool is independent: all of its code is in `careergpt/internships.py`, with its own abbreviations and filter. `store.py` and the blog tool are unchanged, and the prompt does not tell the agent to combine it with blogs.

- **Company filter:** a named firm becomes `company in [...]`. Matched forms: display name, legal name, slug, a distinctive first word, and the abbreviations Amex, GS, McK, BCG, HRT, HUL, QRT. Names that are also common words (Visa, Toast, IDeaS) need their capitals. Dropped when fewer than 3 chunks match (`FILTER_MIN_ROWS`).
- **Posting grouping:** the search takes a 20-chunk pool, groups it by `doc_key` and keeps the best 5 postings (8 when a company is named). Each posting's overview and eligibility chunks are fetched by metadata, so they are always present. The header line is printed once per posting. When a company is named, its `company_info` chunk comes first.
- **List mode (`list_all=True`):** no similarity search. Reads every posting's overview metadata, filters by `city` (aliases such as Bengaluru, regions such as Japan, USA, Delhi NCR, and "abroad"), and prints one line per company with all its roles; walk-in copies are merged with the original. There is no sector filter because the portal's sector labels are unreliable (Quadeye is "Engineering & Technology", Goldman Sachs "Other").
- **Settings:** `INTERN_POOL_K` (20), `INTERN_MAX_JOBS` (5), `INTERN_MAX_JOBS_COMPANY` (8).

---

## 6. Placement postings 2026-27 (`search_placement_companies`)

Data: the 2026 autumn placement portal export plus company PDFs: 3,248 chunks, 265 companies, 594 postings. `prep_placements.py` adds `company` (short name, one per portal company), `cities`, `academic_year`, `domain` and a readable `source`; chunk text and ids are unchanged.

Built like the internship tool but in its own file, `careergpt/placements.py`; they share no code and neither touches `store.py`.

- **Job location:** `cities` is read from the portal's `location`. The portal's own `city` is often the company's office (jobs in Bangalore marked "Palo Alto"), so it is not used.
- **Company filter:** display name, portal name, first two words of a longer name, a distinctive first word, and abbreviations (Amex, BofA, McK, L&T, P&G, Jio, RIL, Zomato, Disney). The portal's `company_key` is not matched: it is cut too hard ("engineer" is Engineers India).
- **Posting grouping:** as for internships: best 5 postings, or 6 when a company is named. A named company's remaining postings follow in one line each (LTM has 25).
- **List mode (`list_all=True`):** every posting, filtered by `city`, one line per company. Above 120 postings, CPI and deadlines are left out to keep it short.
- **Settings:** `PLACE_POOL_K` (20), `PLACE_MAX_JOBS` (5), `PLACE_MAX_JOBS_COMPANY` (6), `PLACE_LIST_FULL_MAX` (120).

---

## 7. The tools working together

- **Seasons** (`careergpt/seasons.py`): words such as "this season", "last year", "2 years ago", "over the years" are turned into academic years in code. 2026-27 comes from the two posting tools, 2023-24 to 2025-26 from the blogs. `CURRENT_SEASON` sets the current one.
- **Company list** (`data/company_names.json`, built by `python build_company_names.py`, read by `careergpt/companies.py`): one entry per company with its name in each tool and what students type. A named company that a tool does not have returns `NOT AVAILABLE` plus the tools that do have it, never other firms. Names under `maybe` wait for a person's decision and are kept apart.
- **Note per question**: `middleware.pick_prompt` adds the years, tools and company names worked out above to the prompt of that turn.
- **Rankings and minors**: `search_internship_companies(rank_by_stipend, min_stipend_inr, top_n, eligible_minor)` and `search_placement_companies(rank_by_ctc, min_ctc_lpa, top_n)`. Placement postings never mention minors.
- **Dates**: a closed application window is shown in months ("mid July to early August 2026"); an exact date only while it is open.
- **Source labels**: list and ranking outputs start with `source=Internship portal 2026-27` or `source=Placement portal 2026-27`, so the grounding check reads them.
- **Answer checks** (`seasons.check_answer`): pay without its season, a trend answer that looked at only one side, "no cutoff" without the advice to ask seniors, and exact past dates each trigger the one rewrite of the grounding check.

## Settings (`.env`)

| Setting | Default | What it does |
|---|---|---|
| `METADATA_FILTERS_ENABLED` | `1` | Blog company/year/type and policy season filters (2a, 3a). `0` turns them off. |
| `FILTER_MIN_ROWS` | `3` | Fewest chunks a filtered search may return before a filter is dropped. |
| `LATEST_BOOST` | `0.05` | Newest-version boost for policies (3b). `0` turns it off. |
| `RECENCY_COLLECTIONS` | `policies` | Collections that get the newest-version boost. |
| `LIST_POOL_K` / `LIST_MAX_COMPANIES` | `100` / `25` | Blog list mode pool and company cap (2b). |

The resume filters (1a, 1b) and the eligibility and stipend scans (2c, 2d) have no on/off switch.

## Known gaps
- A firm's first word on its own is ignored as a company name if it appears in 3 or more booklet or policy chunks. This is meant to catch plain words like "Bombay", but it also catches "Goldman": the Placement Blue Book has 8 chunks headed "Goldman Sachs - campus placement at IIT Bombay". So "Goldman" alone does not filter, while "Goldman Sachs" and "GS" do. A fix is proposed but not applied.
- The full agent eval (routing, faithfulness) has not been re-run since the #14 filters.

---

## What to share besides the repo

The ChromaDB index is not in git (`.gitignore` excludes `chroma_db*/`). Share this folder from the repo root:

- **`chroma_db_bge/`** (about 322 MB). This is the default database the code opens (`CHROMA_DIR=./chroma_db_bge`, BGE-base embeddings). It holds all four collections: `careergpt_blogs` (28,539), `careergpt_resumes` (8,013), `careergpt_booklets` (2,669) and `careergpt_policies` (273).

Zip the whole folder, including `chroma.sqlite3` and the four UUID-named subfolders. The friend unzips it into the repo root so the path is `<repo>/chroma_db_bge/`.

You do **not** need to share:
- `chroma_db/`: the old MiniLM index, used only to roll back.
- `chroma_db_bge_pre_rechunk/`: a backup taken before re-chunking.

`.env` is also not in git, and it holds your API key, so **don't send your `.env`**. The friend makes their own with their own Gemini key and these lines:

```
EMBED_MODEL=BAAI/bge-base-en-v1.5
CHROMA_DIR=./chroma_db_bge
TOP_K=5
HYBRID_ENABLED=1
```

`HYBRID_ENABLED=1` matters: the code's built-in default is `0`, and every eval number above was measured with it on. The first run downloads the BGE model (about 440 MB) from Hugging Face automatically.
