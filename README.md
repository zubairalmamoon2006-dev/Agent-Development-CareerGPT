# CareerGPT — IIT Bombay Career Assistant

A ReAct agent that answers internship, placement, policy and career-preparation
questions from **real IIT Bombay data** — placement blogs, Career Cell booklets,
institute policy notices and an anonymized resume repository — with citations,
a faithfulness-judged evaluation harness, and a FastAPI + React web UI.

**Status:** Phase 2.5 prompt freeze (`eval-freeze-v1`) · **52/63 = 82.5%** on the
frozen eval · faithfulness **0.949** · **0** memory-flagged answers · 38/38 tests.

---

## Table of contents

- [Quick start](#quick-start)
- [Architecture](#architecture)
- [The five tools](#the-five-tools)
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
pytest tests                    # 38 offline tests, no API key needed
```

Run the web UI (two terminals):

```powershell
python server.py                # terminal 1 → http://localhost:8000
cd frontend; npm i; npm run dev # terminal 2 → http://localhost:5173
```

> **`.env` is gitignored and must never be committed.** It holds `GOOGLE_API_KEY`.
> `.env.example` documents every setting with placeholder values.

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` | — | Gemini API key (required for live runs) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Chat model; eval uses `gemini-3.5-flash-lite` via `--model` |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | Embedding model — **must match at index and query time** (rollback: `all-MiniLM-L6-v2` with `CHROMA_DIR=./chroma_db`) |
| `CHROMA_DIR` | `./chroma_db_bge` | Chroma persistence dir, anchored at repo root (768-dim BGE index; `./chroma_db` is the old 384-dim MiniLM index) |
| `TOP_K` | `5` | Chunks returned per search |
| `TOP_K_RESUMES` / `TOP_K_BLOGS` | `10` / `10` | Chunks returned per resume / blog search (any collection can be overridden the same way: `TOP_K_POLICIES`, `TOP_K_BOOKLETS`, default `TOP_K`) |
| `LIST_POOL_K` | `100` | List mode of `search_placement_blogs` (`list_all=true`, for "which firms ..." questions): blog chunks searched before de-duplicating by company |
| `LIST_MAX_COMPANIES` | `25` | List mode: most distinct companies returned (best chunk each) |
| `LIST_SNIPPET_CHARS` | `450` | List mode: characters of each company's chunk shown to the model |
| `HYBRID_ENABLED` | `0` | `1` = BM25 keyword channel **reorders** vector's top-k (reciprocal rank fusion) — same chunks, better order; `0` = pure vector |
| `QUERY_PREFIX_ENABLED` | `0` | `1` = prepend the model's query instruction (BGE's "Represent this sentence…" prefix); `0` = plain query, which scored better for BGE. No effect on MiniLM |
| `TOOL_LOG_PATH` | `./logs/tool_calls.jsonl` | Tool-call audit log |
| `MAX_RESUME_CHARS` | `8000` | Hard cap on resume text injected into the prompt |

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
                                                                    │ 39,414 chunks       │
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

## The five tools

> **The docstrings ARE the routing logic.** There is no classifier — the agent picks
> tools purely from these docstrings, so edit them carefully and re-run the eval.

| Tool | Collection | Used for |
| --- | --- | --- |
| `search_placement_blogs` | `blogs` | Companies visiting campus, roles, JDs, recruitment timelines, shortlists, stipends |
| `search_career_booklets` | `booklets` | Preparation guidance, skills, resume tips, interview advice, higher-studies |
| `search_resume_patterns` | `resumes` | Anonymized project / POR / skill patterns by domain |
| `search_institute_policies` | `policies` | Rules, registration, eligibility, **official season timelines and deadlines** |
| `load_user_resume` | — | Loads the student's uploaded resume; takes no arguments |

**Routing discipline:** for OFFICIAL season dates and deadline schedules the agent is
steered to `search_institute_policies`, not the booklets. `search_career_booklets`
explicitly hands timelines off. Getting this wrong was a real defect — see
[`b545ff3`](#decision-log).

---

### Resume search (search_resume_patterns)

The resume tool does more than a plain similarity search
(`careergpt/resume_search.py`; the other three search tools are unchanged):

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

`RESUME_SMART_ENABLED=0` restores the old plain search. Compare on the free gate:
`RESUME_SMART_ENABLED=0 python eval/resume_gate.py` vs `python eval/resume_gate.py`.

## Data contract (for the data collection / indexing team)

1. **Collections** (`careergpt/config.py`) — logical key → actual name:

   | Key | Collection | Chunks |
   | --- | --- | --- |
   | `blogs` | `careergpt_blogs` | 28,489 |
   | `booklets` | `careergpt_booklets` | 2,669 |
   | `resumes` | `careergpt_resumes` | 8,001 |
   | `policies` | `careergpt_policies` | 255 |
   | | **Total** | **39,414** |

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
| `gold` | optional retrieval labels: `[{"collection", "match", "query"?}]` |

A question passes only if **all** tool rules **and** all term rules hold.

**Categories:** `company_role`, `timeline_process`, `preparation`, `project_por`,
`policy`, `multi_part` (≥2 tools), `negative` (off-topic — must not fabricate),
`resume_gate` (no resume attached — must ask for an upload).

**Current set: 70 questions, 42 with `gold` retrieval labels.**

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

**SSE events:** `tool` (name + args) · `answer` (text) · `sources` (labels) ·
`done` (session_id) · `error` (message, truncated to 300 chars — raw Gemini quota
errors are pages long).

- `session_id` → `thread_id` 1:1, so web sessions get per-session memory/isolation.
- A `seen`/`emitted` guard ensures no message is streamed twice.
- The client extracts PDF text once and sends it back with each message; the agent
  only ever sees it when asked for personalized advice (**resume gate**).
- CORS allows the Vite dev origins on 5173 and 4173.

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

Full detail lives in [`eval/README.md`](eval/README.md). Summary:

| Date | Change | Result |
| --- | --- | --- |
| 2026-10-31 | Evaluation harness baseline (42 questions) | 40/42 = 95% |
| 2026-11-30 | `BASE_PROMPT` format block (headings, bullets, short paragraphs) | 31/43 |
| 2026-11-30 | +16 policy questions, salary canary, `gold` labels, retrieval + faithfulness scoring | 44/60, recall 0.88 |
| 2026-11-29 | 43rd question after a real bad CLI answer → session-contamination diagnosis | passes |
| 2026-12-01 | **4 eval-data corrections** (read every failing answer before blaming the agent) | **53/60 = 88.3%**, routing 59/60 |
| 2026-12-01 | Keyword sweep Groups A+B — 8 questions were unanswerable | 44/60, routing 58/60 |
| 2026-12-01 | +3 UPSC questions, 4 prompt rules, routing docstring fix, quota docs | **52/63 = 82.5%** |

**Process rule:** *one prompt/tool change → one eval run → one decision-log entry.*
Prompts freeze after Phase 2.5.

---

## Known issues and backlog

**Deliberately deferred past the freeze — none block the release.**

| Item | Detail |
| --- | --- |
| `resumes` recall@5 = **0.40** | Biggest retrieval gap; needs query-strategy work, not a prompt tweak |
| `multi_part` **1/6** | Weakest category; all failures are term misses needing per-question reading |
| Group C term audit | Risks false failures when a refusal helpfully names a real company |
| `project_por_04` routing | Agent calls `load_user_resume`, gets "none", stops instead of falling back to `search_resume_patterns`. Fix: prompt rule to still answer from the repository. |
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
│   ├── middleware.py        # state, dynamic prompt, logging, PII scrub, grounding
│   ├── prompts.py           # BASE_PROMPT + RESUME_AWARE_PROMPT
│   ├── store.py             # Chroma access — the ONLY file touching the DB
│   └── tools.py             # 5 tools (docstrings = routing logic)
├── eval/
│   ├── README.md            # question schema, gold labels, DECISION LOG
│   ├── questions.jsonl      # 70 questions (42 with gold labels)
│   ├── run_eval.py          # runner
│   ├── retrieval.py         # recall@5 / MRR
│   ├── judge.py             # faithfulness judge
│   ├── topk_sweep.py        # offline TOP_K comparison, no API
│   └── results/             # gitignored run outputs
├── frontend/                # React + Vite + Tailwind web UI
├── tests/                   # 38 tests (offline, no API key)
├── server.py                # Phase 3 FastAPI backend
├── run_cli.py               # terminal chat
├── ingest.py                # data-team export importer
├── rebuild_resumes.py       # rebuild resumes collection
├── seed_dummy_data.py       # placeholder data
├── logs/tool_calls.jsonl    # gitignored tool audit log
├── chroma_db_bge/           # gitignored local index (BGE, default)
└── chroma_db/               # gitignored local index (MiniLM, rollback)
```

---

## Security notes

- **`.env` is gitignored** and holds `GOOGLE_API_KEY`. Never commit it.
  `.env.example` carries placeholders only.
- **`chroma_db/`, `chroma_db_bge/`, `logs/`, `eval/results/` are gitignored** — machine-local and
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
