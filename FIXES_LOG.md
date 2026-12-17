# CareerGPT fixes log

A running record of every fix made to the agent's answers: what the student asked or saw,
why it went wrong, what was changed, how it was checked, and whether it is in `main`.

**Append a new entry for every future fix** (newest at the bottom, keep the numbering).
Status values: **Pushed** (committed and on `origin/main`), **Local only** (in the working
tree, not committed), **Proposed** (diagnosed, no code yet), **Open** (known, no fix yet).

Last audited against the code: 2026-12-09 (94 tests pass).

## Summary

| # | Issue | Status | Commits |
| --- | --- | --- | --- |
| 1 | Wrong answer to a resume skills question | Mostly pushed, one part open | `110a617`, `b21b301`, `ea6b372` |
| 2 | Chunk count per search (why 5, booklets too shallow) | Pushed | `4801c77`, `ea6b372` |
| 3 | Embedding model: MiniLM to BGE-base, plus hybrid BM25 | Pushed | `7f1d408`, `05760da`, `5a218c1` |
| 4 | "amex" retrieves Amgen (abbreviations) | Pushed | `2f3c50c` |
| 5 | Over-long chunks truncated by BGE | Pushed | `96bede5` |
| 6 | Hallucinated companies and lists cut short | Pushed | `9b5eaac` |
| 7 | Resume sources shown as Booklets | Pushed | `110a617` |
| 8 | Amex projects answer: wrong labels, invented details | Pushed | `aecf78e`, `b21b301`, `b9c22a4`, `ea6b372` |
| 9 | Low scores on multi-tool questions | Pushed | `b451935` |
| 10 | Minor eligibility list returned 2 firms, not 40 | Pushed | `ea6b372` |
| 11 | Adaptive chunk count per query | Pushed (agent eval pending) | `ea6b372` |
| 12 | C-MInDS minor answer quotes the 2022-23 rule | Pushed | see entry 12 |
| 13 | Stipend ranking misses quant firms | Pushed | see entry 13 |

---

## 1. Wrong answer to a resume skills question

- **Date:** diagnosed 2026-11-24; fixes landed 2026-12-08 and 2026-12-09
- **Query / problem:** In the CLI: `E:\Downloads\Resume (15).pdf which skills should I focus on to land myself an internship in Software Development roles?` The agent searched booklets for CERN openlab and the ETH Zurich fellowship, called `load_user_resume`, and answered about the ETH deadline. It never searched resumes or talked about SWE skills.
- **Root cause:** (a) earlier ETH/CERN questions in the same session steered the tool queries (session-history contamination); (b) a PDF path pasted into the message is not read as an upload (the CLI only attaches a resume through `/resume <path>`); (c) the citation check cut source labels at the first space, so almost any answer passed; (d) resume search had no domain or section filters, and software resumes are split across `IT-Software` and `Software`.
- **Fix:**
  - Full source labels in the citation check, so "placement" alone no longer counts as a citation (`110a617`).
  - Resume search filters for year, internship/placement, domain and section, e.g. `skills` (`b21b301`, `store.py`).
  - Sources footer and server streaming use only the current turn (`ea6b372`).
  - Session isolation documented: one topic per session, `/quit` between topics.
- **Files:** `careergpt/middleware.py`, `careergpt/store.py`, `careergpt/tools.py`, `server.py`, `README.md`
- **Tests / eval:** `tests/test_phase2.py` (labels); 43rd eval question `prep_resume_projects` passes in a fresh session.
- **Status:** Pushed. **Still open:** answering from resume patterns when no resume is loaded (`project_por_04` still stops after `load_user_resume` returns "none"; the prompt still says to ask for an upload). Bare PDF paths in a message are still not detected; use `/resume`.

## 2. Chunk count per search (why 5, booklets too shallow)

- **Date:** 2026-11-24 (question), 2026-12-08 and 2026-12-09 (fixes)
- **Query / problem:** "Why is the number of chunks returned 5 or a multiple of 5?" Every search returned `TOP_K=5`; each tool call adds its own 5. Five was too few for resumes, blogs and advice questions on booklets.
- **Root cause:** one global `TOP_K=5` for all collections and query types.
- **Fix:** per-collection k (`TOP_K_RESUMES=10`, `TOP_K_BLOGS=10`, others 5) via `top_k_for()` (`4801c77`). Later adaptive k (entry 11) raised booklets from 5 to about 10 chunks on advice questions.
- **Files:** `careergpt/config.py`, `careergpt/store.py`, `eval/collection_gate.py`, `eval/retrieval.py`, `.env.example`
- **Tests / eval:** resumes recall@10 0.700 vs recall@5 0.500, MRR 0.377 vs 0.362.
- **Status:** Pushed.

## 3. Embedding model: MiniLM to BGE-base, plus hybrid BM25

- **Date:** 2026-12-06 to 2026-12-08
- **Query / problem:** resumes recall@5 was 0.40 on MiniLM; exact names and keywords were missed by vector search alone.
- **Root cause:** a small 384-dim model, and no keyword channel.
- **Fix:** constrained hybrid search, vector top-k reordered by BM25 with RRF (`7f1d408`); BGE queried without its prefix, which scored better (`05760da`, `QUERY_PREFIX_ENABLED=0`); default model `BAAI/bge-base-en-v1.5`, index `./chroma_db_bge` (`5a218c1`). Rollback: `EMBED_MODEL=all-MiniLM-L6-v2`, `CHROMA_DIR=./chroma_db`.
- **Files:** `careergpt/config.py`, `careergpt/store.py`, `eval/collection_gate.py`, `eval/*_questions_extra.jsonl`, `requirements.txt`, `.env.example`
- **Tests / eval:** per-collection gate (120 questions): recall@5 0.725 to 0.775, MRR 0.602 to 0.672. Known regression: policies 0.933 to 0.833. The 2026-12-07 hold on a policy-heavy set is recorded in `eval/bge_gate_report.md`.
- **Status:** Pushed.

## 4. "amex" retrieves Amgen (abbreviations)

- **Date:** 2026-12-07
- **Query / problem:** Amex questions retrieved Amgen chunks.
- **Root cause:** the corpus spells companies in full; the abbreviation alone has no matching signal.
- **Fix:** per-collection alias expansion (`amex`, `gs`, `bofa`, `mck`, `bcg`, `cts`); original and expanded queries are both searched and fused 1:2 (`EXPAND_ENABLED=1`).
- **Files:** `careergpt/store.py`, `careergpt/config.py`, `eval/gate_expand.py`, `eval/questions.jsonl`, `tests/test_offline.py`
- **Tests / eval:** recall@5 0.714 to 0.857, MRR 0.581 to 0.692; 6 of 7 abbreviation questions fixed; all 63 older questions unchanged. `abbrev_amex_02` still fails.
- **Status:** Pushed (`2f3c50c`).

## 5. Over-long chunks truncated by BGE

- **Date:** 2026-12-08
- **Query / problem:** policy answers missed text from the end of long chunks.
- **Root cause:** BGE's 512-token window silently cut 75 of 39,414 chunks (policies 14, blogs 49, resumes 12), so their tails were never embedded.
- **Fix:** every write splits over-long chunks into header-prefixed pieces of at most 480 tokens with a small overlap, keeping metadata plus `parent_id/part/parts`. `rechunk_db.py` rebuilds an index; `--check` audits one.
- **Files:** `careergpt/chunking.py`, `careergpt/store.py`, `migrate_bge.py`, `rechunk_db.py`, `tests/test_chunking.py`
- **Tests / eval:** recall unchanged on the 120-question gate; policies MRR 0.794 to 0.800.
- **Status:** Pushed (`96bede5`).

## 6. Hallucinated companies and lists cut short

- **Date:** 2026-12-08
- **Query / problem:** a leading question naming six firms got a bullet confirming Two Sigma with no source; "which quant firms offer internships?" listed only 3 firms.
- **Root cause:** top-k semantic search returned many chunks from one firm, and nothing stopped the model from confirming a company it had not retrieved.
- **Fix:** `search_placement_blogs(list_all=True, domain=...)` searches a 100-chunk pool and keeps the best chunk per company (up to 25). Prompt rule: never confirm a company or fact without a retrieved source; answer per item with "not found in the records". `grounding_check` flags bold entity bullets that no retrieved passage mentions (one regeneration, then strips them).
- **Files:** `careergpt/store.py`, `careergpt/tools.py`, `careergpt/prompts.py`, `careergpt/middleware.py`, `careergpt/config.py`, `tests/test_phase2.py`, `tests/test_offline.py`
- **Tests / eval:** 55/70; faithfulness 0.97 (best recorded); quant list 3 to 19 firms; Two Sigma now answered as not found.
- **Status:** Pushed (`9b5eaac`).

## 7. Resume sources shown as Booklets

- **Date:** 2026-12-08
- **Query / problem:** in the web UI, resume sources were filed under Booklets.
- **Root cause:** labels were read with a one-token pattern, so `placement resume repository 2026-27 / ...` became `placement`.
- **Fix:** labels read up to the similarity field; the UI groups by blog, resume repository and booklet, with everything else under Policies.
- **Files:** `careergpt/middleware.py`, `frontend/src/app/components/ChatArea.tsx`, `tests/test_phase2.py`
- **Status:** Pushed (`110a617`).

## 8. Amex projects answer: wrong labels, invented details

- **Date:** 2026-12-08 (fix), committed 2026-12-09
- **Query / problem:** "projects for an Amex internship" labelled internships as placements, invented details, mixed domains under "other domains", and the sources footer listed the whole session.
- **Root cause:** resume search returned one domain's chunks and duplicate re-uploads crowded out the rest; the footer used every source in the session.
- **Fix:** company mode returns one block per domain the company hires into, sized by resume count (2 to 5 passages, at most 2 per resume), drops near-duplicates at query time, prints internship/placement and year counts, and ranks by year and domain. The footer lists only this turn's cited sources.
- **Files:** `careergpt/store.py`, `careergpt/tools.py`, `careergpt/prompts.py`, `careergpt/middleware.py`, `server.py`, `trace_server.py`, `tests/test_resume_company_mode.py`
- **Tests / eval:** 68 tests passed at the time; `project_por` live eval routing 6/6, faithfulness 1.00. No eval question uses company mode yet.
- **Status:** Pushed (`aecf78e`, `b21b301`, `b9c22a4`, `ea6b372`).

## 9. Low scores on multi-tool questions

- **Date:** 2026-12-08
- **Query / problem:** `multi_part` questions scored 1 to 2 of 6 in every run.
- **Root cause:** not routing (every required tool was called). Expected terms were stale dummy-data labels (`October`, `Kaggle`, `E-Cell`, `one page`), and the faithfulness judge cut context at 12,000 chars, so the last tool's output on 3-tool answers was scored unsupported.
- **Fix:** `expected_any` / `must_mention_any` groups and dash-normalised matching; relabelled 6 questions; 4 new 3-tool questions; judge cap 40,000 chars split across tool calls.
- **Files:** `eval/run_eval.py`, `eval/judge.py`, `eval/questions.jsonl`, `eval/README.md`, `tests/test_eval.py`
- **Tests / eval:** 8/10 pass, routing 10/10; faithfulness re-judged 0.72 to 0.96.
- **Status:** Pushed (`b451935`). Remaining: "when does shortlisting begin?" gets no month, since no source states it.

## 10. Minor eligibility list returned 2 firms, not 40

- **Date:** 2026-12-08, committed 2026-12-09
- **Query / problem:** "which companies require a CS / C-MInDS minor?" listed 2 companies.
- **Root cause:** list mode is semantic; the 100-chunk pool was mostly shortlist posts and only 4 chunks mentioned a minor. Eligibility lives in the `Open For` metadata.
- **Fix:** `eligibility.py` scans `open_for` on every IAF/JAF post and groups by Quant / Software, AI/ML & data / Other; new `eligible_minor` and `year` params on `search_placement_blogs`; prompt line to list every company returned.
- **Files:** `careergpt/eligibility.py`, `careergpt/tools.py`, `careergpt/prompts.py`, `tests/test_eligibility.py`
- **Tests / eval:** CS or DS minor: internship 40 companies, placement 4, overall 43.
- **Status:** Pushed (`ea6b372`). Follow-up: company names are not normalised across the corpus.

## 11. Adaptive chunk count per query

- **Date:** 2026-12-09
- **Query / problem:** the user wanted k chosen per query instead of fixed.
- **Fix:** `adaptive_k.py` types the query by rules (lookup / advice / multi-part / default), counts chunks within a cosine window of the best in a 20-chunk pool, and clamps to per-collection bounds. No LLM call. `ADAPTIVE_K_ENABLED=0` restores fixed k.
- **Files:** `careergpt/adaptive_k.py`, `careergpt/store.py`, `careergpt/config.py`, `eval/collection_gate.py`, `eval/retrieval.py`, `tests/test_adaptive_k.py`
- **Tests / eval:** gate recall 0.825 to 0.875; mean chunks 7.5 to 8.9; replayed agent searches +28% tool-output chars (mostly booklets). Bounds were tuned on the same 120 questions.
- **Status:** Pushed (`ea6b372`). Agent eval (faithfulness, tokens) not run yet.

## 12. C-MInDS minor answer quotes the 2022-23 rule

- **Date:** 2026-12-09
- **Query / problem:** asked how to show a C-MInDS minor on the resume, the agent quoted the 2022-23 rule ("1 course") and left out the 2026-27 rule (one basket course tagged M, or two tagged ALC/Elective).
- **Root cause:** policies hold about 15 yearly versions of the resume guidelines. Older, shorter chunks score higher (~0.68 vs ~0.645), and search output shows only `source=`, not `season` or `is_latest`, so the model cannot tell old from current.
- **Fix:** (a) `store.search` prints `season=` and `latest=yes/no` next to each policy chunk; (b) `_vector_topk` widens the policies vector pool to max(3k, 20) and adds `LATEST_BOOST` (0.05) to rows with `is_latest=True` before keeping top k (reported similarity stays raw cosine; `LATEST_BOOST=0` or `RECENCY_COLLECTIONS=` turns it off); (c) prompt rule: when seasons disagree, follow the newest, name its year, and call older rules superseded.
- **Files:** `careergpt/config.py`, `careergpt/store.py`, `careergpt/prompts.py`, `tests/test_recency.py`
- **Tests / eval:** the C-MInDS query now returns four 2026-27 resume-guideline chunks (with the M-tag / two ALC-Elective rule) where before it returned none. Policies gate at n=30: recall 0.900 -> 0.933, MRR 0.825 -> 0.851. 94 tests pass. Not yet re-run through the full agent.
- **Status:** Pushed. Follow-up: no C-MInDS basket course list exists in any collection.

## 13. Stipend ranking misses quant firms

- **Date:** 2026-12-09
- **Query / problem:** "highest stipends above 1 lakh" returned about 12 low entries with WinZO on top.
- **Root cause:** top-k semantic search cannot rank numbers, and foreign-currency stipends were not comparable.
- **Fix:** `stipends.py` scans the stipend of every internship post, converts USD, EUR, HKD and others to INR a month (rates hardcoded, early Dec 2026), ranks companies by highest offer, and flags figures over ₹10L a month as CHECK. New `rank_by_stipend`, `min_stipend_inr`, `top_n` params on `search_placement_blogs`, plus a prompt line.
- **Files:** `careergpt/stipends.py` (new), `careergpt/tools.py`, `careergpt/prompts.py`, `careergpt/adaptive_k.py` (docstring), `tests/test_stipends.py` (new)
- **Tests / eval:** 131 companies (334 offers) at or above ₹1L a month; top: HRT, Tower, Da Vinci, Jane Street, Citadel. 91 tests pass.
- **Status:** Pushed 2026-12-09 at the user's request. Placement CTC is not covered yet.

## 14. Blog answers mix in other companies; no year or season filter

- **Date:** 2026-12-10
- **Query / problem:** company questions ("HRT shortlist", "JP Morgan roles for internships", "What roles does EY offer in placements?") got blog chunks about other firms, which the model blended into hallucinated company answers. A year or internship/placement in a blog question, and a year in a policy question, did not narrow the search.
- **Root cause:** blog search was a plain top-k over 28.5k chunks from about 2k companies. When the query's spelling of a firm is not in the chunk text (HRT, JP Morgan, EY), other firms fill the slots. Blog chunks already carry `company`, `year` and `domain` (internship/placement), and policy chunks carry `season`, but only resume search used metadata filters.
- **Fix:** `store.filtered_search_rows` turns what the query states into a Chroma `where`. Blogs: company (matched against every `company` spelling in the blog metadata, with abbreviations such as Amex, GS, HRT, JP Morgan, and guards so ordinary words and post titles such as "Placements 2023-24" or "Bombay Shirts" never count), then year (`2024-25`), then internship/placement. Policies: `season` only when the query names a year; otherwise the newest-first boost applies as before. If fewer than `FILTER_MIN_ROWS` (3) chunks match, filters are dropped least important first (type, year, company), down to the plain unfiltered search. `store.search` prints a `FILTERED:` / `FILTER RELAXED:` line so the model knows what it is reading, and tells it not to fill gaps with other firms. Booklets, list mode, eligibility and stipend modes are unchanged. `METADATA_FILTERS_ENABLED=0` turns it off. `eval/retrieval.py` now goes through the same function, so the gate measures what the agent sees.
- **Files:** `careergpt/store.py`, `careergpt/config.py`, `eval/retrieval.py`, `tests/test_query_filters.py` (new), `tests/test_offline.py`, `README.md`
- **Tests / eval:** 101 tests pass (94 before, +7 new; one existing test updated for the new note line). Collection gate (BGE, hybrid on) unchanged for all four collections: blogs recall 1.000 / MRR 1.000, policies 0.933 / 0.851, booklets 0.867 / 0.584, resumes 0.733 / 0.386; no question changed rank. Share of returned blog chunks about the named firm, over 22 company questions: 0.91 -> 1.00 (HRT 0.00 -> 1.00, JP Morgan 0.00 -> 1.00, EY 0.33 -> 1.00, Optiver 0.70 -> 1.00, Micron 0.92 -> 1.00). Not yet re-run through the full agent.
- **Status:** Pushed. Follow-up: a bare first name that also appears in booklet text ("Goldman" alone) is not treated as a company; the full name or abbreviation is.

## 15. Combining the 2026-27 tools with the older ones

- **Date:** 2026-12-16
- **Query / problem:** the internship and placement tools worked alone, but nothing said which tool holds which year, company names differed between tools, the blogs tool claimed to have the current year, and the fact check skipped the new list outputs.
- **Fix:** years, company names and application windows are worked out in code (`seasons.py`, `companies.py`) and added to the prompt per question; stipend / CTC ranking and minor eligibility for the new tools; readable source labels; answer checks for seasons, trends, CPI and dates; the blogs description now says past seasons only. Details: METADATA_FILTERS.md section 7.
- **Files:** `careergpt/seasons.py`, `careergpt/companies.py`, `build_company_names.py`, `data/company_names.json` (new); `careergpt/{config,eligibility,internships,placements,middleware,prompts,tools}.py`; `eval/questions.jsonl` (27 old questions no longer expect only the blogs, 18 new `cross_tool` ones); tests.
- **Status:** not yet run with the live model (no API key). Company names wait for the team's approval.

## 16. Placement and internship portal answers shown as Policies

- **Date:** 2026-12-17
- **Query / problem:** in the web UI, "List all companies with placement roles in Bangalore this season." was answered from the placement portal, but the footer said "Sources used: Policies".
- **Root cause:** `ChatArea.tsx` files every source label it does not recognise under Policies, and the new `Placement portal 2026-27` / `Internship portal 2026-27` labels were never added to it. The tool call and the label sent by the backend were correct.
- **Fix:** labels starting with "Placement portal" or "Internship portal" get their own group and icon, checked before the other rules.
- **Files:** `frontend/src/app/components/ChatArea.tsx`
- **Status:** on branch `2-tools-added`, not yet in `main`. Frontend build passes.

## 17. CS / C-MInDS minor list missed 24 of 44 companies

- **Date:** 2026-12-17
- **Query / problem:** "all the companies that put an eligibility criteria of having a CMinDS minor or CS Minor ... during internships" returned 20 companies. All were correct, but Toast (2026-27) and 23 companies that appear only in 2024-25 or 2023-24 were missing, and it said they "accepted" students.
- **Root cause:** the model chose `year="2025-26"` although no year was named, and `eligible_minor="DS"` for the portal although both minors were named. The per-question note did not give the arguments.
- **Fix:** the note now gives the exact calls: both minors when both (or none) are named, every season when no year is named. Roles in the blogs list are shown under their own year. Wording is "open to" / "eligible to apply".
- **Files:** `careergpt/{seasons,eligibility,internships,prompts}.py`, `tests/test_combined_tools.py`
- **Evidence:** the same question asked 3 times with `gemini-3.5-flash-lite` named all 44 companies each time (Samsung Research Institute Delhi appears as "SRI Delhi" in some). Full list: `issues/2026-12-17-minor-eligibility-incomplete.md`.
- **Status:** on branch `2-tools-added`, not yet in `main`.

## 18. "Sources used" left out the blogs

- **Date:** 2026-12-17
- **Query / problem:** the answer in entry 17 cited "Past placement blogs 2025-26", but the footer listed only the internship portal.
- **Root cause:** the code looked for the raw label `placement_blog_2025-26`. The fact check had the same mismatch, so it reported cited companies as uncited and forced a rewrite.
- **Fix:** `source_cited()` accepts the readable blog name with its year or years; the footer and the fact check both use it.
- **Files:** `careergpt/middleware.py`, `tests/test_combined_tools.py`
- **Evidence:** 155 offline tests pass; in the 3 live runs the footer sources were the portal and all three blog years.
- **Status:** on branch `2-tools-added`, not yet in `main`.

Longer write-ups of entries 16 to 18 are in the `issues/` folder.
