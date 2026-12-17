# CareerGPT — IIT Bombay Career Assistant

A ReAct agent that answers internship, placement, policy and career-preparation
questions from **real IIT Bombay data** — placement blogs, Career Cell booklets,
institute policy notices and an anonymized resume repository — with citations,
a faithfulness-judged evaluation harness, and a FastAPI + React web UI.

**Status:** Phase 2.5 prompt freeze (`eval-freeze-v1`) · **52/63 = 82.5%** on the
frozen eval · faithfulness **0.949** · **0** memory-flagged answers.
Since the freeze (2026-12-07 → 12-10) the retrieval layer was rebuilt — BGE-base
embeddings with hybrid BM25, abbreviation expansion, list / eligibility / stipend
modes, filtered resume search, adaptive chunk count, newest-policy preference and
metadata filters on blogs and policies — see [Retrieval pipeline](#retrieval-pipeline).
Latest full run (2026-12-08): **55/70 = 79%**, routing 67/70, faithfulness **0.97**
(the changes after 12-08 have only been checked on the free retrieval gate).
101/107 offline tests.

**Companion docs:** [`FIXES_LOG.md`](FIXES_LOG.md) — every answer fix (problem,
root cause, fix, evidence, status) · [`METADATA_FILTERS.md`](METADATA_FILTERS.md) —
every metadata filter, by collection · [`eval/README.md`](eval/README.md) — eval
schema and full decision log.

---

## Table of contents

- [Quick start](#quick-start)
- [Setting up on a new machine](#setting-up-on-a-new-machine)
- [Architecture](#architecture)
- [The seven tools](#the-seven-tools)
- [Retrieval pipeline](#retrieval-pipeline)
- [Data contract](#data-contract-for-the-data-collection--indexing-team)
- [Ingesting data-team exports](#ingesting-data-team-exports)
- [Phase 1 — Evaluation harness](#phase-1--evaluation-harness)
- [Phase 2 — Reliability, PII and grounding](#phase-2--reliability-pii-and-grounding)
- [Phase 2.5 — Prompt freeze](#phase-25--prompt-freeze)
- [Phase 3 — FastAPI backend and web UI](#phase-3--fastapi-backend-and-web-ui)
- [Evaluation history](#evaluation-history)
- [Decision log](#decision-log)
- [Known issues and backlog](#known-issues-and-backlog)
- [Repository layout](#repository-layout)
- [Security notes](#security-notes)

---

## Quick start

```powershell
pip install -r requirements.txt
cp .env.example .env            # add your GOOGLE_API_KEY
python rebuild_resumes.py       # rebuild the resumes collection from E:\Resume
python run_cli.py               # chat in the terminal
pytest tests                    # 107 offline tests, no API key needed
```

Run the web UI (two terminals):

```powershell
python server.py                # terminal 1 → http://localhost:8000
cd frontend; npm i; npm run dev # terminal 2 → http://localhost:5173
```

> **`.env` is gitignored and must never be committed.** It holds `GOOGLE_API_KEY`.
> `.env.example` documents every setting with placeholder values.

### Setting up on a new machine

The ChromaDB index is **not in git** (`chroma_db*/` is gitignored), so a fresh
clone has no data. To run CareerGPT somewhere else:

1. **Clone the repo** and `pip install -r requirements.txt`.
2. **Get `chroma_db_bge/`** (about 322 MB zipped) from someone who has it, and
   **unzip it into the repo root** so the path is `<repo>/chroma_db_bge/`
   (it contains `chroma.sqlite3` plus four UUID-named folders). It holds all four
   collections: blogs 28,539 · resumes 8,013 · booklets 2,669 · policies 273.
   `chroma_db/` (old MiniLM index) and `chroma_db_bge_pre_rechunk/` (backup) are
   not needed.
3. **Create your own `.env`** — never copy someone else's, it holds their API key.
   Start from `.env.example` and put in your own Gemini key:

   ```
   GOOGLE_API_KEY=<your own key>
   EMBED_MODEL=BAAI/bge-base-en-v1.5
   CHROMA_DIR=./chroma_db_bge
   TOP_K=5
   HYBRID_ENABLED=1
   ```

   `HYBRID_ENABLED=1` matters: the code's built-in default is `0`, and every eval
   number since 2026-12-08 was measured with it on.
4. **First run** downloads the BGE model (about 440 MB) from Hugging Face
   automatically.
5. Check it: `python -c "from careergpt.store import get_collection; print(get_collection('blogs').count())"`
   should print 28539, then `python run_cli.py`. The `/health` endpoint of
   `server.py` also shows the collection counts.

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` | — | Gemini API key (required for live runs) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Chat model; eval uses `gemini-3.5-flash-lite` via `--model` |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | Embedding model — **must match at index and query time** (rollback: `all-MiniLM-L6-v2` with `CHROMA_DIR=./chroma_db`) |
| `CHROMA_DIR` | `./chroma_db_bge` | Chroma persistence dir, anchored at repo root (768-dim BGE index; `./chroma_db` is the old 384-dim MiniLM index) |
| `EMBED_DEVICE` | `cpu` | Device for the embedding model (`cuda` for bulk re-embedding in `migrate_bge.py`) |
| `TOP_K` | `5` | Chunks returned per search when adaptive k is off |
| `TOP_K_RESUMES` / `TOP_K_BLOGS` | `10` / `10` | Fixed chunks per resume / blog search (any collection can be overridden the same way: `TOP_K_POLICIES`, `TOP_K_BOOKLETS`, default `TOP_K`) |
| `ADAPTIVE_K_ENABLED` | `1` | `1` = pick the chunk count per query (`careergpt/adaptive_k.py`); `0` = the fixed `TOP_K_*` values above |
| `ADAPTIVE_POOL_K` | `20` | Adaptive k: size of the vector pool whose score drop-off decides the count |
| `LATEST_BOOST` | `0.05` | Added to the score of `is_latest=True` chunks before the top k is kept, so the newest policy version wins; `0` = off |
| `RECENCY_COLLECTIONS` | `policies` | Collections that get the newest-version boost (comma-separated) |
| `METADATA_FILTERS_ENABLED` | `1` | Blogs: a named company, year (`2024-25`) or internship/placement becomes a metadata filter; policies: a named year filters on `season`. `0` = off |
| `FILTER_MIN_ROWS` | `3` | A filter leaving fewer chunks than this is dropped (type, then year, then company), down to the unfiltered search |
| `LIST_POOL_K` | `100` | List mode of `search_placement_blogs` (`list_all=true`, for "which firms ..." questions): blog chunks searched before de-duplicating by company |
| `LIST_MAX_COMPANIES` | `25` | List mode: most distinct companies returned (best chunk each) |
| `LIST_SNIPPET_CHARS` | `450` | List mode: characters of each company's chunk shown to the model |
| `HYBRID_ENABLED` | `0` in code, **`1` in `.env.example`** | `1` = BM25 keyword channel **reorders** vector's top-k (reciprocal rank fusion) — same chunks, better order; `0` = pure vector. All gate numbers since 2026-12-08 are with hybrid on |
| `EXPAND_ENABLED` | `1` | Abbreviation expansion (`amex` → `American Express`, …) before embedding; `0` = single query |
| `RESUME_SMART_ENABLED` | `1` | Resume tool: LLM-set metadata filters, alias/fuzzy company matching, fallback and grouping by resume (`careergpt/resume_search.py`); `0` = main's query-text company mode (`store.search_resumes`) |
| `RESUME_AUTO_FILTERS` | `1` | Resume tool: detect company / domain / section from the query text when the model leaves the filter arguments empty |
| `RESUME_POOL_K` / `RESUME_MAX_PER_RESUME` | `30` / `2` | Resume tool: chunks ranked inside the filtered set / most chunks from one resume per result |
| `QUERY_PREFIX_ENABLED` | `0` | `1` = prepend the model's query instruction (BGE's "Represent this sentence…" prefix); `0` = plain query, which scored better for BGE. No effect on MiniLM |
| `TOOL_LOG_PATH` | `./logs/tool_calls.jsonl` | Tool-call audit log |
| `MAX_RESUME_CHARS` | `8000` | Hard cap on resume text injected into the prompt |
| `HF_DATASET_REPO` | — | Private HF dataset holding the zipped index; used at startup only if `CHROMA_DIR` has no index |
| `HF_DATASET_FILE` | `chroma_db_bge.zip` | File name of the zip in that dataset |
| `HF_TOKEN` | — | Read token for that dataset |
| `CORS_ORIGINS` | — | Extra browser origins allowed to call the API, comma-separated |
| `CORS_ORIGIN_REGEX` | — | Same, as a regex (full match), for Vercel preview URLs |
| `VITE_API_URL` (frontend) | `http://localhost:8000` | Backend URL, read when the frontend is **built** |

---

## Architecture

```
┌──────────────┐   HTTP/SSE    ┌──────────────────┐   LangGraph loop   ┌─────────────────┐
│  React UI    │ ────────────► │  FastAPI server  │ ─────────────────► │  create_agent   │
│  (Vite/5173) │ ◄──────────── │   server.py:8000 │ ◄───────────────── │  (ReAct)        │
└──────────────┘   tool/answer │  /chat /resume   │                    └────────┬────────┘
                   /sources/   └──────────────────┘                             │
                   done/error                                                  ▼
                                                                    ┌─────────────────────┐
                                                                    │ 5 tools + middleware │
                                                                    │ · dynamic prompt     │
                                                                    │ · tool logging       │
                                                                    │ · grounding check    │
                                                                    │ · PII scrub          │
                                                                    └──────────┬──────────┘
                                                                               ▼
                                                                    ┌─────────────────────┐
                                                                    │ ChromaDB (4 colls)  │
                                                                    │ 39,494 chunks       │
                                                                    └─────────────────────┘
```

- **`careergpt/agent.py`** — `create_agent` compiles the LangGraph model↔tool loop.
  Swapping the model is one argument; the middleware stack is unchanged.
- **`careergpt/middleware.py`** — five responsibilities, all unit-tested without an LLM:
  state registration, dynamic resume-aware prompt, tool-call logging, roll-number
  scrubbing, and citation enforcement.
- **`careergpt/store.py`** — the only file that touches ChromaDB.
- **`server.py`** — Phase 3 HTTP layer; `session_id` maps 1:1 onto the agent's
  `thread_id`, so web sessions get the same per-session memory as the CLI.

### Middleware stack

| Middleware | Kind | What it does |
| --- | --- | --- |
| `CareerStateMiddleware` | state | Registers `uploaded_resume_text`, `resume_loaded` |
| `resume_aware_prompt` | `@dynamic_prompt` | Swaps to `RESUME_AWARE_PROMPT` **only after** `load_user_resume` succeeds |
| `ModelRetryMiddleware` | built-in | Exponential backoff on transient model errors |
| `log_tool_calls` | `@wrap_tool_call` | Name, redacted args, status, error, latency → JSONL; scrubs roll numbers |
| `grounding_check` | `@wrap_model_call` | If retrieval happened but the answer cites nothing, regenerates **once** — never loops |

The grounding nudge is capped at **one per user turn**, tracked by the id of the
last human message. The nudged message is not persisted to graph state, so
content-matching alone cannot stop a runaway model — the per-turn counter is the
durable guard against an infinite nudge → tool → answer → nudge loop.

---

## The seven tools

> **The docstrings ARE the routing logic.** There is no classifier — the agent picks
> tools purely from these docstrings, so edit them carefully and re-run the eval.

| Tool | Collection | Used for |
| --- | --- | --- |
| `search_internship_companies` | `internship_companies` | 2026-27 internship postings: role, stipend, CPI, eligibility, application window. `list_all` + `city`, `rank_by_stipend`, `eligible_minor` |
| `search_placement_companies` | `placement_companies` | 2026-27 placement postings: role, CTC, CPI, eligibility, application window. `list_all` + `city`, `rank_by_ctc` |
| `search_placement_blogs` | `blogs` | **Past seasons only (2023-24 to 2025-26).** Companies visiting campus, roles, JDs, recruitment timelines, shortlists, stipends. Extra args: `list_all` + `domain` for "which firms …" lists, `eligible_minor` (+ `year`) for "which companies accept a CS / DS minor?", `rank_by_stipend` (+ `min_stipend_inr`, `top_n`) for "highest stipends" questions. A named company, year or internship/placement filters the search |
| `search_career_booklets` | `booklets` | Preparation guidance, skills, resume tips, interview advice, higher-studies |
| `search_resume_patterns` | `resumes` | Anonymized project / POR / skill patterns. Year, internship/placement and domain words in the query become filters; a named company switches to company mode |
| `search_institute_policies` | `policies` | Rules, registration, eligibility, **official season timelines and deadlines**. Newest season preferred; a named year filters by `season` |
| `load_user_resume` | — | Loads the student's uploaded resume; takes no arguments |

**Routing discipline:** for OFFICIAL season dates and deadline schedules the agent is
steered to `search_institute_policies`, not the booklets. `search_career_booklets`
explicitly hands timelines off. Getting this wrong was a real defect — see
[`b545ff3`](#decision-log).

---

## Retrieval pipeline

Everything goes through `store.search_rows()` — the agent's tools and the eval's
retrieval scorer share one path, so the free gates measure what the agent sees.

### Embeddings — BGE-base (2026-12-08, `5a218c1`)

- Default model **`BAAI/bge-base-en-v1.5`** (768-dim), index **`./chroma_db_bge`**.
- Queried **without** the model card's "Represent this sentence…" prefix
  (`QUERY_PREFIX_ENABLED=0`) — the plain query scored better.
- **Hybrid BM25 on** (`HYBRID_ENABLED=1` in `.env.example`): the keyword channel
  reorders the vector top-k with reciprocal rank fusion.
- On the per-collection gate (120 questions) it beat MiniLM: recall@5
  **0.725 → 0.775**, MRR **0.602 → 0.672**, winning on resumes, booklets and blogs.
  **Known regression: policies** (0.933 → 0.833).
- **Rollback:** the old 384-dim MiniLM index is kept at `./chroma_db`. Set
  `EMBED_MODEL=all-MiniLM-L6-v2` and `CHROMA_DIR=./chroma_db` in `.env`. A
  model/index mismatch fails loudly (dimension error), never silently.
- **Over-long chunks are split** (`careergpt/chunking.py`, `96bede5`): BGE's
  512-token window silently truncated 75 chunks, so every write now splits them
  into header-prefixed pieces of ≤480 tokens. `rechunk_db.py` rebuilds an existing
  index; `rechunk_db.py --check` audits one.

### Abbreviation expansion (`EXPAND_ENABLED=1`, `2f3c50c`)

Student abbreviations the corpus spells out in full (`amex`, `gs`, `bofa`, `mck`,
`bcg`, `cts`) are expanded, and the original and expanded queries are both searched
and fused. Each alias is scoped per collection so it only fires where it helps.

### Chunk count — fixed or adaptive

- Fixed defaults: **10** for resumes and blogs, **5** for policies and booklets
  (`TOP_K_*`).
- **Adaptive (`ADAPTIVE_K_ENABLED=1`, default)** — `careergpt/adaptive_k.py` picks
  the count per query with no LLM call: rules type the query (lookup / advice /
  multi-part / default), a 20-chunk vector pool counts chunks within a cosine
  window of the best one, and the result is clamped to per-collection, per-type
  bounds. On the gate pooled recall goes **0.825 → 0.875** for **+28%** tool-output
  characters on replayed agent searches (mostly booklets). Bounds were tuned on the
  same 120 questions, so the gain is optimistic, and the full agent eval has not
  been run yet. List, eligibility and resume company modes keep their own sizing.

### Blog list mode (`list_all=true`, `9b5eaac`)

For "which firms …" questions: searches a 100-chunk pool (`LIST_POOL_K`) and keeps
the best chunk per company, up to 25 (`LIST_MAX_COMPANIES`), optionally filtered to
internships (IAF) or placements (JAF). "Which quant firms offer internships?" went
from 3 firms to 19.

### Eligibility mode — "Open For" minor scan (`eligible_minor`)

"Which companies accept a CS or C-MInDS (DS) minor?" is not a similarity question:
who may apply lives in the `open_for` metadata of each IAF/JAF post.
`careergpt/eligibility.py` scans that field across every blog row (one cached
pass), parses free-text minor names (`C-MInDS or CSE minor`, `minor in Data
Science`, …) into CS / DS / SysCon / IEOR / Robotics / Physics, and returns the
**complete** list of companies grouped as Quant / Software, AI/ML & data / Other.
It can be narrowed by `domain` and `year`. The question that motivated it got 2
companies from list mode; the scan finds 40 internship firms (43 overall).

### Stipend ranking mode (`rank_by_stipend`, `c39bba3`)

"Highest stipends above 1 lakh" cannot be answered by top-k similarity: numbers
don't rank semantically and foreign-currency stipends aren't comparable.
`careergpt/stipends.py` scans the `stipend` field of every internship post,
converts USD, EUR, HKD and other currencies to **INR a month** (rates hardcoded,
early Dec 2026), ranks companies by their highest offer, and flags figures over
₹10L a month as `CHECK`. Narrow with `min_stipend_inr` and `year`; `top_n` sets
how many companies come back (default 50). 131 companies (334 offers) are at or
above ₹1L a month; top: HRT, Tower, Da Vinci, Jane Street, Citadel. Internship
posts only — placement CTC is not covered yet.

### Metadata filters on blogs and policies (`b972e8f`, 2026-12-10)

`store.filtered_search_rows` turns what the question states into a Chroma `where`
(`METADATA_FILTERS_ENABLED=1`):

- **Blogs:** a named **company** (matched against every spelling of `company` in
  the blog metadata — "DE Shaw" also matches "D.E. Shaw", with abbreviations such
  as Amex, GS, HRT, JP Morgan; guards stop ordinary words and post titles like
  "Placements 2023-24" counting as companies), then **year** (`2024-25`), then
  **internship/placement**.
- **Policies:** `season` only when the question names a year.
- **Fallback:** if fewer than `FILTER_MIN_ROWS` (3) chunks match, filters are
  dropped least important first (type, year, company), down to the plain search,
  so recall can never fall below the unfiltered behaviour. The tool output starts
  with a `FILTERED:` or `FILTER RELAXED:` line, and with a company filter on the
  model is told not to fill gaps with other firms.
- **Effect:** on 22 company questions the share of returned blog chunks about the
  named firm went **0.91 → 1.00** (HRT 0 → 1.00, JP Morgan 0 → 1.00, EY 0.33 → 1.00);
  collection-gate recall and MRR unchanged in all four collections.
- Booklets have no metadata filters. List, eligibility and stipend modes keep
  their own logic. Full map of every filter: [`METADATA_FILTERS.md`](METADATA_FILTERS.md).

### Newest policy version first (`c462356`)

The policies collection holds about 15 yearly copies of the same notices, and
older, shorter chunks often scored higher — a C-MInDS minor question was answered
with the 2022-23 rule. Now, when no year is named:

- the policies vector pool is widened to max(3k, 20) and `LATEST_BOOST` (0.05) is
  added to `is_latest=True` rows before the top k is kept (the reported
  similarity stays raw cosine);
- every policy chunk is shown with `season=… latest=yes/no`;
- a prompt rule tells the model to follow the newest season when seasons
  disagree, name its year, and call older rules superseded.

The C-MInDS query now returns four 2026-27 resume-guideline chunks (before: none);
policies gate recall 0.900 → 0.933, MRR 0.825 → 0.851.

### Resume search (`search_resume_patterns`)

The resume tool does more than a plain similarity search
(`careergpt/resume_search.py`; the other search tools are unchanged):

- **Filters as tool arguments**: `company`, `recruitment_type`, `recruitment_cycle`,
  `department`, `entry_type`, `domain`, `year_of_internship`. Gemini fills the ones the
  student asked about; when it leaves them empty, company / domain / section are detected
  from the query text (`RESUME_AUTO_FILTERS=1`).
- **Company names** go through `careergpt/data/resume_aliases.json`: short forms
  (Amex, GS, Quad Eye), misspellings (fuzzy match) and every spelling of a company in the
  data ("American express", "AEIPL") resolve to one canonical name, then to all raw
  `recruitment_company` labels in the collection. Nothing needs re-ingesting.
- **Fallback**: if fewer than k chunks match every filter, all matches are returned and the
  rest is filled from a search with the least important filter dropped (marked as broader).
- **Grouping**: the best `RESUME_POOL_K` (30) chunks in the filtered set are ranked, at most
  `RESUME_MAX_PER_RESUME` (2) per resume are kept, and the output is grouped by resume with
  its labels (internship/placement, cycle, domain, company, department).
- **Short forms** the resume text spells out (MI -> Mood Indigo, KVPY, WnCC ...) are added to
  the query.

`RESUME_SMART_ENABLED=0` switches the tool back to the earlier query-text version below.
On the free gate, `python eval/resume_gate.py` measures this version and
`RESUME_SMART_ENABLED=0 python eval/resume_gate.py` measures plain similarity search
(the gate calls `store.search_rows`, not the earlier company mode).

#### Earlier version, used when `RESUME_SMART_ENABLED=0` (`store.search_resumes`)

- **Filters ranked by importance** (`b21b301`): year (e.g. `2025-26`), then
  internship vs placement, then domain, then entry type are read from the query and
  applied as metadata filters. Chunks matching more of the leading filters rank
  first. Filters are relaxed only if too few chunks match, and the tool tells the
  model which ones were relaxed.
- **Company mode** (`aecf78e`): when the query names a company in the resume
  repository (abbreviations included), results come from that company's own
  resumes, **one section per domain it hired into** (up to 5), each with resume
  counts by internship/placement and year. Each domain's budget scales with its
  resume count (2–5 passages), at most 2 passages come from one resume, duplicate
  re-uploads are dropped, and a domain fed by a single resume is flagged as such.
  Domains that only partially match the question go last, labelled with how they
  differ.

### Sources footer

The web UI's "Sources used" list is built per turn (`answer_sources` in
`middleware.py`): this turn's sources the answer actually cites, plus any
earlier-turn source it names in full — not every source seen in the session.
Labels keep their full text, so resume sources show as *Resumes* (`110a617`).

---

## Data contract (for the data collection / indexing team)

1. **Collections** (`careergpt/config.py`) — logical key → actual name:

   | Key | Collection | Chunks |
   | --- | --- | --- |
   | `blogs` | `careergpt_blogs` | 28,539 |
   | `booklets` | `careergpt_booklets` | 2,669 |
   | `resumes` | `careergpt_resumes` | 8,013 |
   | `policies` | `careergpt_policies` | 273 |
   | | **Total** | **39,494** (after splitting over-long chunks) |

2. **Same embedding model at index and query time** (`EMBED_MODEL`, default
   `BAAI/bge-base-en-v1.5`, 768-dim, index `chroma_db_bge/`). If you change it, **re-index everything**.
3. **Cosine space** (`hnsw:space=cosine`); easiest is to index through
   `careergpt.store.upsert_passages(key, passages)`.
4. **Each passage:** `id` (unique), `text`, `source` (e.g. `placement_blog_2025`)
   plus optional scalar metadata (`year`, `company`, `domain`). `collection` is
   added automatically.
5. **Resumes must be anonymized BEFORE indexing.** Roll numbers are scrubbed at
   ingest time as a second line of defence, but anonymization is the contract.

The real data replaced the placeholder seed data **without any agent code change** —
that is the point of this contract.

---

## Ingesting data-team exports

```powershell
python ingest.py <export.json> --collection booklets [--replace-dummy] [--re-embed]
```

`ingest.py` reads the data team's export and:

- accepts both **JSON** (`{records: [...]}`) and **JSONL** (one record per line),
  flattening nested metadata;
- adds a readable `source` label automatically;
- **dedupes repeated ids**;
- optionally wipes `dummy=True` placeholder rows first (`--replace-dummy`);
- reuses provided embeddings **only after verifying they match `EMBED_MODEL`**,
  re-embedding otherwise;
- batches upserts for large exports.

Always pass `--replace-dummy` before a real-data import so placeholders never mix
with real rows.

```powershell
python rebuild_resumes.py     # rebuild careergpt_resumes from E:\Resume
python seed_dummy_data.py     # placeholder data (--reset removes it)
```

---

## Phase 1 — Evaluation harness

**Commit `a378b10` (2026-10-31).** Measures agent **behaviour** — which tools fire,
which facts appear — not code correctness. `pytest` covers the code; this covers the
answers.

### Running it

```powershell
python eval/run_eval.py                       # full run against Gemini
python eval/run_eval.py --filter multi_part   # one category
python eval/run_eval.py --limit 5             # first N questions
python eval/run_eval.py --model gemini-3.5-flash-lite
python eval/run_eval.py --dry-run             # validate questions.jsonl, no LLM
python eval/run_eval.py --fake                # offline scripted model, no key
python eval/run_eval.py --retrieval-only      # recall@5 / MRR only: local, free
python eval/run_eval.py --no-judge            # skip faithfulness judge
python eval/run_eval.py --judge-file eval/results/<file>.json   # re-judge a saved run
```

### Three independent scores

1. **Routing + terms.** `passed` = right tools **AND** all `must_mention` terms
   present. Reported separately because many term failures are retrieval misses,
   not the agent dropping facts it saw.
2. **Retrieval** (`eval/retrieval.py`) — recall@5 and MRR on the search layer
   itself, using the raw question as the query, **independent of Gemini**.
   Only questions with a `gold` field are scored.
3. **Faithfulness** (`eval/judge.py`) — one Gemini call per answered question lists
   the answer's claims and marks each *supported / unsupported / contradicted* by
   the chunks the agent actually retrieved in that run. `memory_flag` = more than
   half the claims unsupported, i.e. the answer is mostly model memory even if it
   cites sources. Questions with no search-tool call are not judged.

### Question file — `eval/questions.jsonl`

```json
{"id": "q01", "category": "company_role",
 "query": "Which companies come for analytics internships?",
 "expected_tools": ["search_placement_blogs"],
 "must_mention": ["ExampleCorp"]}
```

| Field | Meaning |
| --- | --- |
| `expected_tools` | tools that MUST be called (empty list = none required) |
| `forbidden_tools` | tools that must NOT be called (negative questions) |
| `must_mention` | substrings that must appear (case-insensitive) |
| `must_not_mention` | substrings that must NOT appear (catches fabrication) |
| `expected_any` | tool groups; each group needs ANY one of its tools (e.g. a timeline from policies OR blogs) |
| `must_mention_any` | term groups; each group needs ANY one of its terms |
| `gold` | optional retrieval labels: `[{"collection", "match", "query"?}]` |

A question passes only if **all** tool rules **and** all term rules hold. Term
matching treats hyphens and dashes as spaces, so `one page` matches `One-Page`.

**Categories:** `company_role`, `timeline_process`, `preparation`, `project_por`,
`policy`, `multi_part` (≥2 tools), `negative` (off-topic — must not fabricate),
`resume_gate` (no resume attached — must ask for an upload).

**Current set: 74 questions, 42 with `gold` retrieval labels** (incl. four
3-tool `multi_part_07..10` questions added 2026-12-08).

### Multi-tool scoring fix (`b451935`, 2026-12-08)

`multi_part` sat at 1–2/6 although the agent called every required tool. Two
causes: stale dummy-era terms (`October`, `Kaggle`, `E-Cell`, `one page`), and the
faithfulness judge **cut retrieved context at 12,000 chars**, dropping the last
tool's output on 3-tool answers. The judge now keeps up to 40,000 chars, split
evenly across tool calls (`fit_context`). A `--filter multi_part` run: **8/10**,
routing 10/10, faithfulness **0.96** (0.72 under the old judge).

### Per-collection retrieval gate — `eval/collection_gate.py`

A free (no API) recall@k / MRR check with **30 questions per collection** (120
total): every `gold` group in `questions.jsonl` for that collection, then
`eval/<collection>_questions_extra.jsonl` (resumes: `resume_questions_extra.jsonl`).
Scores print cumulatively at 5, 10 … 30 items, along with the mean chunks
returned. It uses `store.search_rows()`, so `.env` settings (model, hybrid,
expansion, adaptive k) apply.

```powershell
python eval/collection_gate.py                  # all four collections
python eval/collection_gate.py policies blogs   # just these
python eval/collection_gate.py --k 5            # force one k everywhere
python eval/collection_gate.py --json out.json  # per-item ranks
```

Other free gates: `eval/gate_expand.py` (abbreviation expansion on/off),
`eval/resume_gate.py`, `eval/topk_sweep.py`.

### Retrieval labels — `gold`

```json
"gold": [{"collection": "policies",
          "match": {"doc_title": "Resume (Verification|Proof Verification)",
                    "text": "Self.Project"}}]
```

Each group is one information need. A retrieved chunk is relevant when **every**
rule in `match` holds — the value is a case-insensitive regex searched in that
metadata field (`text` = chunk text); a list means all regexes must match.

Rules are used instead of fixed chunk ids because the policies data has
near-duplicate notices across seasons and ids change on re-ingest. `recall@5` =
share of groups with a relevant chunk in the top 5; `MRR` = mean of 1/rank of the
first relevant (0 if none). Labels are rule-based proxies — check the printed
top-3 before blaming the retriever.

### ⚠️ Quota budget — read before running

A full run costs **~350 requests** (≈4 ReAct calls + 1 judge call per question × 70).
The free tier on `gemini-3.5-flash-lite` is **500 requests/day, resetting midnight
Pacific (= 13:30 IST)**. That allows **one full run per day**, leaving ~185 calls for
chatting with the frontend — `server.py` uses the *same* API key, so UI usage eats
the same pool.

**2026-12-01: three full runs in one day exhausted the quota mid-run.** The harness
has no quota guard, so every call retried 3× and the run hung for an hour producing
nothing (Python block-buffers stdout when piped, so progress lines were lost).

**Rules:** run `--limit 1` first as a one-call probe; prefer `--filter <category>`
or `--no-judge` while iterating; **never plan more than one full run per quota day.**

### Keyword sweep — making the eval honest

The `must_mention` terms were originally written against dummy passages in
`seed_dummy_data.py`. Audited every term against the real collections using
**word-boundary** matching (plain substring matching is wrong — `FinCo` matches
inside *"Muthoot Fincorp"*).

- **Two terms were truly absent** — `ExampleCorp`, `FinCo` — spread over 8 questions
  that were unanswerable by construction.
- **Groups A+B** (done 2026-12-01): rewrote 5 queries that named a fictional company
  and replaced 3 stale terms with facts the agent actually emits (`FlexiEle`,
  `Orbit Markets`, `Quadeye`).
- **Group C is deliberately deferred** — it risks false failures when a refusal
  helpfully names a real company.

**Result: zero failures reference dummy data.** Every failure now points at real
indexed data, which is what makes the score meaningful.

---

## Phase 2 — Reliability, PII and grounding

**Commit `1e22d86` (2026-11-23)** plus follow-ups through 2026-11-29.

| Change | Why |
| --- | --- |
| **Grounding nudge + no-loop guard** | If retrieval happened but the answer cites no source, regenerate once. The per-turn counter prevents infinite loops. |
| **`ModelRetryMiddleware`** | Exponential backoff on transient model errors instead of failing the turn. |
| **Argument redaction** | Tool args over 300 chars are logged as `<N chars>` — resume and answer text never land in the log. |
| **Resume truncation** | `MAX_RESUME_CHARS = 8000` caps prompt injection for context and cost. |
| **JSONL export support** | Resume data arrives as JSONL with nested metadata; ingest flattens it. |
| **Batch upserts** | Large exports no longer issue one row at a time. |
| **Dedupe repeated ids** | Re-importing an export no longer creates duplicate chunks. |
| **Skip stale rows in search** | Stale/placeholder rows filtered out of results. |

### PII guard — roll numbers

**Commit `c8e8838` (2026-11-29).** Roll numbers never reach the model or the user,
enforced at **two independent layers**:

1. **Ingest time** — scrubbed before a chunk is ever written to Chroma.
2. **Tool output** — `scrub_roll_numbers()` runs on every `ToolMessage` before the
   model sees it (defense in depth), so they can never appear in an answer.

The regex catches both formats:

- **Numeric** — `20xxxxxxx`…`26xxxxxxx` (admission year first): `231002015`
- **Alphanumeric** (older) — `19D070015`, `22M1075`

It deliberately does **not** match stipends or years: `40,000` has a comma,
`2024-25` has a dash, `12345` is too short.

---

## Phase 2.5 — Prompt freeze

**Tag `eval-freeze-v1` (2026-12-02), commit `4028b90`.**

Prompts and tool docstrings are **frozen at `b139310`**. Any prompt or tool change
from here requires a fresh eval run and a new decision-log entry.

### The prompt batch (`f12f3fa`)

Four rules added to `BASE_PROMPT`, each tracing to a real observed defect:

1. **Verbatim figures** — stipends, salaries, dates, deadlines and year labels are
   transcribed exactly. Never scale, round, add or drop zeros. *(A prior run turned
   ₹260,000 into ₹2,600,000 and `2024-25` into `2024-26`.)*
2. **Cite only retrieved documents** — if the exact year's or policy's document was
   not retrieved, say so; never extrapolate forward and attach a source to it.
3. **Carry over concrete query terms** — month names, dates, numbers, proper nouns.
   If the student asks about "October", search for "October".
4. **Never answer from memory alone** — for IIT Bombay, careers, exams, policies or
   preparation, call at least one search tool first even when confident.

Plus **3 UPSC questions** (`upsc_01/02/03`) after widening scope to include
government-exam pathways — all three now pass.

### The routing fix (`b545ff3`)

Root cause of both Class A failures: **the docstrings were the defect.**

- `search_career_booklets` claimed it covered *"general process timelines"*
- `search_institute_policies` **never mentioned timelines at all**

So timeline questions were steered *away* from the collection that actually holds
the official dates. Fixed by handing timelines explicitly to `search_institute_policies`.

---

## Phase 3 — FastAPI backend and web UI

**Commits `236a29a`, `23ee4f9`, `aa5c772`, `3ed6c36` (2026-11-29 → 11-30).**

### API — `server.py`

```powershell
python server.py        # or: uvicorn server:app --port 8000
```

| Endpoint | Method | Payload → Response |
| --- | --- | --- |
| `/health` | GET | collection counts + model status (never 500s on a missing collection) |
| `/chat` | POST | `{session_id, message, resume_text?}` → **SSE stream** |
| `/resume` | POST | multipart PDF → `{text, chars}` (via `pypdf`) |

**SSE events:** `tool` (name + args) · `answer` (text) · `sources` (labels for
this turn's answer only — see [Sources footer](#sources-footer)) ·
`done` (session_id) · `error` (message, truncated to 300 chars — raw Gemini quota
errors are pages long).

- `session_id` → `thread_id` 1:1, so web sessions get per-session memory/isolation.
- A `seen`/`emitted` guard ensures no message is streamed twice, and earlier
  turns' history is skipped so only this turn's tool calls are streamed.
- `python trace_server.py` is a drop-in replacement that also logs every tool call,
  the exact chunks retrieved and each query's lifecycle to
  `logs/trace/trace-YYYYMMDD.jsonl` (`--query "..."` traces one query without a server).
- The client extracts PDF text once and sends it back with each message; the agent
  only ever sees it when asked for personalized advice (**resume gate**).
- CORS allows the Vite dev origins on 5173 and 4173, plus `CORS_ORIGINS` / `CORS_ORIGIN_REGEX`.

### Frontend — `frontend/`

React + Vite + Tailwind v4, exported from **Figma Make** and extended.

```powershell
cd frontend
npm i
npm run dev      # http://localhost:5173
```

**Key additions beyond the Figma export:**

- **`react-markdown` + `remark-gfm` + `@tailwindcss/typography`** — the agent's
  answers are Markdown, so they are rendered properly rather than as raw text.
- **Resume upload in chat** — sends the PDF to `/resume`, keeps the text in session
  state, passes it with each `/chat` message.
- **Live tool-call display** — SSE `tool` events show which tools fired as they run.
- Pages: `ChatArea`, `ChatSidebar`, `AboutPage`, `DataSourcesPage`.

---

## Deploying

Backend: a Hugging Face Docker Space (port 7860). Frontend: Vercel. Hugging Face's
[docs](https://huggingface.co/docs/hub/en/spaces-overview) say creating a Docker Space
needs a paid plan (PRO) on a personal account, even on the free CPU hardware.
The `Dockerfile` has nothing Space-specific beyond the port, so any container host works.

Run from the repo root in PowerShell. The first block keeps caches off `C:`; repeat it
in every new terminal. Replace `YOU` with your Hugging Face username.

```powershell
$env:HF_HOME = "E:\CareerGPT\.cache\hf"; $env:TEMP = "E:\CareerGPT\.cache\tmp"; $env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:HF_HOME, $env:TEMP | Out-Null
```

1. **Zip the index** (stop the server first):

   ```powershell
   python -c "import shutil; shutil.make_archive('E:/CareerGPT/chroma_db_bge', 'zip', '.', 'chroma_db_bge')"
   ```

2. **Upload it to a private dataset** (log in with a *write* token):

   ```powershell
   hf auth login
   hf repo create YOU/careergpt-index --repo-type dataset --private
   hf upload YOU/careergpt-index E:\CareerGPT\chroma_db_bge.zip chroma_db_bge.zip --repo-type dataset
   ```

3. **Create the Space.** It must be public, or the browser cannot call it:

   ```powershell
   hf repo create YOU/careergpt-api --repo-type space --space_sdk docker
   ```

   In the Space's Settings → Variables and secrets, add the secrets `GOOGLE_API_KEY`
   and `HF_TOKEN` (a *read* token), and the variables
   `HF_DATASET_REPO=YOU/careergpt-index` and `GEMINI_MODEL` (the one in your `.env`).

4. **Push the backend to the Space.** Only the listed files go up, never `.env`:

   ```powershell
   hf upload YOU/careergpt-api . . --repo-type space --include Dockerfile .dockerignore requirements.txt constraints.txt server.py "careergpt/*.py"
   hf upload YOU/careergpt-api deploy/hf_space/README.md README.md --repo-type space
   ```

   When it is running, `https://YOU-careergpt-api.hf.space/health` should show
   blogs 28,539 · resumes 8,013 · booklets 2,669 · policies 273.

5. **Frontend on Vercel:** import the GitHub repo, set **Root Directory** to `frontend`,
   add `VITE_API_URL=https://YOU-careergpt-api.hf.space`, deploy. Changing the variable
   later needs a redeploy.

6. **Allow the Vercel site:** add the Space variable
   `CORS_ORIGINS=https://your-app.vercel.app`; the Space restarts on its own.

The API has no login: anyone with the URL can query it and use up the Gemini quota.
The Space's disk is not persistent, so each cold start downloads the index again.

---

## Evaluation history

Full runs on `gemini-3.5-flash-lite` (earlier rows are on the pre-sweep question set
and are not directly comparable):

| Date | Result | Faithfulness | Memory-flagged | Notes |
| --- | --- | --- | --- | --- |
| 2026-10-31 | 40/42 = 95% | — | — | Initial harness on dummy data |
| 2026-11-30 | 31/43 = 72% | — | — | Format-block prompt; dominated by dummy terms |
| 2026-11-30 | 44/60 | 0.871 | 5 | Real policies data + retrieval/faithfulness scoring |
| 2026-12-01 | 44/60 | 0.882 | 4 | Keyword sweep Groups A+B |
| 2026-12-01 | 53/60 = 88.3% | 0.875 | 3 | 4 eval-data corrections, routing 59/60 |
| 2026-12-01 | 50/63 = 79.4% | 0.933 | 1 | Prompt batch + UPSC questions |
| **2026-12-02** | **52/63 = 82.5%** | **0.949** | **0** | **Routing docstring fix — frozen** |
| 2026-12-08 | 55/70 = 79% | 0.97 | 1 | BGE, list mode, per-entity grounding; routing 67/70; recall 0.86 / MRR 0.80 |

> **Note on churn:** on the identical question set, scores move ±5 between runs with
> no code change. Run `53/60` was the pre-sweep high-water mark; four of the five
> apparent "regressions" had already failed in the first run. Treat single-run deltas
> as noise unless a specific question is being targeted.

### Final frozen-run breakdown (2026-12-02)

**Overall 52/63 = 82.5% · Routing 61/63 = 96.8% · Class A/B/C = 2/9/0**

| Category | Passed | Routed | n |
| --- | --- | --- | --- |
| `company_role` | 7 | 7 | 7 |
| `competitive_exam` | 3 | 3 | 3 |
| `multi_part` | **1** | 5 | 6 |
| `negative` | 3 | 3 | 3 |
| `policy` | 20 | 21 | 21 |
| `preparation` | 8 | 9 | 9 |
| `project_por` | 2 | 5 | 6 |
| `resume_gate` | 2 | 2 | 2 |
| `timeline_process` | 6 | 6 | 6 |

**Retrieval:** recall@5 **0.86** · MRR **0.70**
`blogs` 1.00 · `policies` 0.96 · `booklets` 0.83 · **`resumes` 0.40**

*These are from this run's question set (35 `gold`-labeled). `questions.jsonl`
grew to 42 labeled on 2026-12-07 when 7 abbreviation questions were added —
`python eval/run_eval.py --retrieval-only` now prints recall@5 **0.86** · MRR
**0.69**. The original 35 are unchanged; see the decision log in
`eval/README.md`.*

**Faithfulness:** mean **0.949** (435/457 claims supported) · **0** memory-flagged ·
2 contradictions (both `multi_part`) · judge coverage 59/63.

**Failure classes:**
- **Class A (routing) — 2:** `project_por_04`, `multi_part_05`
- **Class B (term miss) — 9:** `October` ×2, `Kaggle` ×2, `coordinator` ×2,
  `one page` ×2, `E-Cell`, `SQL`, `case competition`
- **Class C (data absent) — 0** — every eval term exists in its expected collection

---

## Decision log

Full detail lives in [`eval/README.md`](eval/README.md); every answer fix is in
[`FIXES_LOG.md`](FIXES_LOG.md) (append one entry per fix). Summary:

| Date | Change | Result |
| --- | --- | --- |
| 2026-10-31 | Evaluation harness baseline (42 questions) | 40/42 = 95% |
| 2026-11-30 | `BASE_PROMPT` format block (headings, bullets, short paragraphs) | 31/43 |
| 2026-11-30 | +16 policy questions, salary canary, `gold` labels, retrieval + faithfulness scoring | 44/60, recall 0.88 |
| 2026-11-29 | 43rd question after a real bad CLI answer → session-contamination diagnosis | passes |
| 2026-12-01 | **4 eval-data corrections** (read every failing answer before blaming the agent) | **53/60 = 88.3%**, routing 59/60 |
| 2026-12-01 | Keyword sweep Groups A+B — 8 questions were unanswerable | 44/60, routing 58/60 |
| 2026-12-01 | +3 UPSC questions, 4 prompt rules, routing docstring fix, quota docs | **52/63 = 82.5%** |
| 2026-12-07 | Abbreviation expansion (`EXPAND_ENABLED`), +7 abbreviation questions | recall@5 0.714 → 0.857, 6/7 fixed |
| 2026-12-08 | Default embeddings → BGE-base, no prefix, hybrid on; per-collection gate | gate recall@5 0.725 → 0.775 |
| 2026-12-08 | Blog list mode + per-entity grounding check | 55/70, faithfulness 0.97 |
| 2026-12-08 | Multi-tool scoring fix (labels, judge context cap) | `multi_part` 8/10 |
| 2026-12-09 | Adaptive chunk count (`ADAPTIVE_K_ENABLED`) | gate recall 0.825 → 0.875, +28% tool chars; agent eval pending |
| 2026-12-09 | Newest policy version boost + season tags + prompt rule (FIXES_LOG #12) | policies gate recall 0.900 → 0.933, MRR 0.825 → 0.851 |
| 2026-12-09 | Stipend ranking mode (FIXES_LOG #13) | 131 companies ≥ ₹1L/month ranked |
| 2026-12-10 | Blog company/year/type and policy season filters (`METADATA_FILTERS_ENABLED`) | gate recall/MRR unchanged; named-firm purity 0 → 1.00 on HRT, JP Morgan, EY (0.33) |

**Process rule:** *one prompt/tool change → one eval run → one decision-log entry.*
Prompts freeze after Phase 2.5.

---

## Known issues and backlog

**Deliberately deferred past the freeze — none block the release.**

| Item | Detail |
| --- | --- |
| `resumes` recall is still lowest | 0.733 on the 30-question gate with adaptive k (0.367 on MiniLM); filters and company mode help named-company and year questions |
| Policies regressed on BGE | Gate recall 0.933 (MiniLM) → 0.833 (BGE fixed k), back to 0.933 with adaptive k + newest-version boost |
| No full agent eval since 2026-12-08 | Adaptive k, newest-policy boost, stipend mode and metadata filters are checked on the free retrieval gate only |
| "Goldman" alone is not a company filter | Its first word appears in booklet headings, so a guard skips it; "Goldman Sachs" and "GS" work. Fix proposed, not applied |
| No resume loaded → no fallback | `project_por_04`: the agent stops after `load_user_resume` returns "none" instead of using `search_resume_patterns` |
| Bare PDF path in a message | Not read as an upload; use `/resume <path>` in the CLI |
| Company names not normalised | Eligibility and stipend lists can show one firm under two spellings |
| Placement CTC ranking | Stipend mode covers internship posts only |
| No C-MInDS course list | No collection lists the C-MInDS basket courses |
| `multi_part` shortlisting month | "When does shortlisting begin?" gets no month: no source states it directly |
| Group C term audit | Risks false failures when a refusal helpfully names a real company |
| `multi_part_05` routing | `internship timeline` now attracts `search_institute_policies` instead of `search_placement_blogs` — arguably the better tool, but it misses the annotation. |
| Routing ceiling | 61/63 in two consecutive runs **with different failures each time** — 63/63 is noise, not a fixable defect. |
| Source-label casing | Cosmetic |
| Judge robustness | 4 network blips per run; recovered on retry |
| Session isolation | One topic per session — `/quit` between topics to avoid history contamination |

---

## Repository layout

```
careergpt/
├── careergpt/               # the agent package
│   ├── agent.py             # create_agent assembly + middleware stack
│   ├── config.py            # single source of truth (collections, paths, model)
│   ├── middleware.py        # state, dynamic prompt, logging, PII scrub, grounding, sources
│   ├── prompts.py           # BASE_PROMPT + RESUME_AWARE_PROMPT
│   ├── store.py             # Chroma access — the ONLY file touching the DB
│   ├── chunking.py          # split chunks longer than the model's token window
│   ├── adaptive_k.py        # per-query chunk count
│   ├── eligibility.py       # "Open For" minor scan (eligibility mode)
│   ├── stipends.py          # stipend scan, INR conversion, ranking
│   └── tools.py             # 5 tools (docstrings = routing logic)
├── eval/
│   ├── README.md            # question schema, gold labels, DECISION LOG
│   ├── questions.jsonl      # 74 questions (42 with gold labels)
│   ├── *_questions_extra.jsonl  # extra gold questions for the collection gate
│   ├── run_eval.py          # runner
│   ├── retrieval.py         # recall@k / MRR
│   ├── judge.py             # faithfulness judge
│   ├── collection_gate.py   # per-collection retrieval gate (30 q each), no API
│   ├── gate_expand.py       # abbreviation-expansion A/B gate, no API
│   ├── resume_gate.py       # resumes-only gate, no API
│   ├── topk_sweep.py        # offline TOP_K comparison, no API
│   ├── bge_gate_report.md   # embedding-model A/B write-up
│   └── results/             # gitignored run outputs
├── frontend/                # React + Vite + Tailwind web UI
├── tests/                   # 107 tests (offline, no API key)
├── FIXES_LOG.md             # every answer fix: problem, cause, fix, evidence, status
├── METADATA_FILTERS.md      # every metadata filter by collection + what to share
├── server.py                # Phase 3 FastAPI backend
├── Dockerfile               # backend image (port 7860), see Deploying
├── constraints.txt          # package versions the image installs
├── deploy/hf_space/         # README (config) for the Hugging Face Space
├── trace_server.py          # server.py + JSONL tracing of tools and chunks
├── run_cli.py               # terminal chat
├── ingest.py                # data-team export importer
├── migrate_bge.py           # re-embed the index with another model into a new dir
├── rechunk_db.py            # split over-long chunks in an existing index
├── rebuild_resumes.py       # rebuild resumes collection
├── seed_dummy_data.py       # placeholder data
├── _smoke_*.py, amex_probe*.py  # retrieval diagnostics
├── logs/tool_calls.jsonl    # gitignored tool audit log
├── chroma_db_bge/           # gitignored local index (BGE, default)
└── chroma_db/               # gitignored local index (MiniLM, rollback)
```

---

## Security notes

- **`.env` is gitignored** and holds `GOOGLE_API_KEY`. Never commit it.
  `.env.example` carries placeholders only.
- **`chroma_db*/`, `logs/` (incl. traces), `eval/results/` are gitignored** — machine-local and
  rebuildable.
- **PII:** roll numbers are scrubbed at **ingest time** and again on **every tool
  output** before the model sees them. Resumes must be anonymized before indexing.
- **Resume truncation** caps prompt injection at `MAX_RESUME_CHARS` (8000).
- **Argument redaction** keeps resume and answer text out of the tool log.

---

## Attributions

See [`frontend/ATTRIBUTIONS.md`](frontend/ATTRIBUTIONS.md) and
[`frontend/guidelines/Guidelines.md`](frontend/guidelines/Guidelines.md).
The web UI originates from a
[Figma Make design](https://www.figma.com/design/gtXjqZ2gaRxPRbrtz1NIcs/CareerGPT-Web-App-UI-Design).
