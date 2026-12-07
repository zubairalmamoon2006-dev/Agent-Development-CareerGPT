# BGE migration — gate report (2026-12-07)

**Decision: swap HELD. Live index is still `all-MiniLM-L6-v2`. Nothing was changed in `./chroma_db`.**

Heads selected `bge-base-en-v1.5` on MTEB scores (63.55 avg / 53.25 retrieval).
This report is the corpus-specific counter-evidence: on our own labeled set BGE
loses to MiniLM. Full repro commands at the bottom.

---

## 1. Headline — free retrieval gate (35 labeled questions, 36 gold groups, k=5)

| config | recall@5 | MRR | recall@10 | policies | resumes | booklets | blogs |
|---|---|---|---|---|---|---|---|
| **MiniLM + hybrid** | **0.857** | **0.763** | **0.886** | **0.957** | 0.40 | 0.833 | 1.00 |
| MiniLM (current, hybrid off) | 0.857 | 0.698 | 0.886 | **0.957** | 0.40 | 0.833 | 1.00 |
| BGE, no prefix + hybrid | 0.829 | 0.749 | 0.843 | 0.783 | **0.80** | 0.833 | 1.00 |
| BGE, no prefix | 0.829 | 0.671 | 0.843 | 0.783 | **0.80** | 0.833 | 1.00 |
| BGE + prefix (model card) | 0.757 | 0.629 | 0.857 | 0.783 | 0.40 | 0.833 | 1.00 |
| BGE + prefix + hybrid | 0.757 | 0.710 | 0.857 | 0.783 | 0.40 | 0.833 | 1.00 |

Baseline reproduced exactly (0.86 / 0.70) before and after the `store.py` change,
so the regression below is attributable to the embedding model, not the code.

## 2. Three findings

### 2.1 The model-card query instruction *hurts* us

BGE's card says to prefix queries with
`Represent this sentence for searching relevant passages: ` and never passages.
We implemented it correctly (verified: documents unprefixed, queries prefixed,
chroma routes `query_texts` → `embed_query`), and it still costs
**0.829 → 0.757 recall**. Its FAQ targets *"short queries to find long related
documents"*; our eval queries are already full questions, so the instruction
adds noise instead of disambiguating.

Not adopted. BGE numbers above are the no-prefix row unless stated.

### 2.2 BGE drifts to topically-adjacent chunks (not a truncation artifact)

Ruled out truncation first: policy chunks are median 1254 chars / p90 1923 /
max 3309. Only **15/255** exceed BGE's 512-token window, while **146/255**
exceed MiniLM's smaller 256-token window — yet MiniLM wins. It truncates *more*
and still ranks better.

The actual failure mode is drift toward near-miss documents:

- `policy_04` ("What must I complete on the portal before the placement
  deadline?") — MiniLM returns the *Placement Season Timeline* docs; BGE returns
  four *Resume Guidelines/Pointers* docs. Right neighborhood, wrong building.
- `policy_intern_eligibility` — BGE finds the correct *Student Internship
  Policy* document but ranks **MISCELLANEOUS RULE** sections above the
  **Eligibility** section the label requires. MiniLM hits Eligibility at rank 3.

The second case is the one honest ambiguity: right document, wrong section. A
human might accept BGE's answer. Under the agreed labels it is still a loss, and
`policy_04` is unambiguous — BGE simply retrieves the wrong topic.

### 2.3 BGE ranks worse at k=5 but *finds* more at depth

| config | in top-5 | in top-10 | in top-20 | absent (>50) |
|---|---|---|---|---|
| MiniLM | **31**/36 | 32 | 32 | **3** |
| BGE + prefix | 27 | 31 | **34** | **1** |
| BGE, no prefix | 29 | 30 | 33 | **1** |

MiniLM's 3 misses: `policy_05`, `prep_resume_projects`, `upsc_03`.
BGE's only miss: `upsc_03` (both models fail it — likely a labeling gap).

So BGE recovers 2 groups MiniLM cannot find at all, and surfaces more gold
within top-20 — but buries them below rank 5, which is what `TOP_K=5` sees.

## 3. Where BGE genuinely wins: resumes

| question | MiniLM rank | BGE rank |
|---|---|---|
| `prep_resume_projects` | **absent** | **2** |
| `project_por_01` | 6 | **3** |
| `project_por_03` | **1** | 4 |
| `project_por_05` | **1** | 2 |
| `project_por_02` | 21 | 15 (both fail) |

Resume recall **0.40 → 0.80**. Caveat on MRR: MiniLM's 2 hits are both rank 1
(MRR 0.40), BGE's 4 hits sit at ranks 2–4 (MRR 0.32). BGE finds more resume
gold but never at rank 1.

Policies is **23 of 36** gold groups vs resumes' 5, so the resume win cannot
offset the policy loss: net **31 → 29** groups in top-5.

## 4. Build quality — the index itself is correct

The failure is *retrieval quality*, not a bad build. Verified on the built
index (39,414 rows, 768-dim, built in 296.5s on CUDA):

- per-collection counts identical to source: 28,489 / 2,669 / 8,001 / 255
- **worst cosine between a stored vector and its own document = 1.000000**
  (rules out document/vector misalignment)
- metadata byte-identical to source on every sampled row
- source `./chroma_db` never written to (counts re-checked after the run)
- dimension mismatch fails loud in both directions (`InvalidArgumentError`)
- `pytest tests` → **40 passed** with the new embedding function; MiniLM
  behavior unchanged (baseline reproduced exactly)

Also confirmed while implementing: chroma does **not** rebuild an embedding
function from persisted config on reopen (falls back to its 384-dim default),
and `get_or_create_collection` validates the EF's `name()` against the persisted
config — so the subclass deliberately keeps the inherited `sentence_transformer`
name, and `store.get_collection()` must keep passing the EF explicitly.

## 5. Recommendation

**Stay on MiniLM** unless the heads weight resumes heavily enough to accept the
policy regression. Supporting facts:

1. MiniLM+hybrid (0.857 / 0.763) beats every BGE config on *both* metrics.
   *(On the 42-question set added later the same day the two are level — see
   §7. This point, and every number in §1–§4, is the 35-question set.)*
2. The one free upgrade still on the table is **hybrid search**, already
   committed as `7f1d408`, unpushed, `HYBRID_ENABLED` still defaulting to `0`.
   It lifts MRR 0.698 → 0.763 at identical recall, with zero recall risk by
   construction (BM25 may only reorder vector's top-k).
3. If BGE is still wanted, the honest options are: raise `TOP_K` to 10+ to
   exploit BGE's better depth (recall@10 0.843 vs 0.886 — still behind), or
   accept it as a resumes-specialist trade.

If the decision is to adopt BGE anyway, the swap path is ready and costs ~5 min:
rebuild with `migrate_bge.py`, set `EMBED_MODEL` in `.env` + `config.py`
default + `.env.example` + both READMEs + the teammate `chroma_db_share` bundle,
then run one full 63-question eval.

## 6. Reproduce (all free, no API quota)

> **No placeholders below — every path is literal. Copy and run as-is.**

```powershell
cd "E:\careerGPT\CareerGPT Agent Development\careergpt\careergpt"

# gate: MiniLM baseline (the live index, no env vars needed)
python eval/run_eval.py --retrieval-only

# gate: BGE against the already-built index
$env:EMBED_MODEL="BAAI/bge-base-en-v1.5"
$env:CHROMA_DIR="C:\Users\Lenovo\AppData\Local\Temp\opencode\chroma_db_bge_full"
python eval/run_eval.py --retrieval-only

# clear the overrides to return to the live MiniLM index
$env:EMBED_MODEL=$null
$env:CHROMA_DIR=$null
```

Expected — note these are **three different** numbers, because
`run_eval.py` goes through `store.search_rows`, which applies BGE's query
instruction by default:

| command | config | on the 35-q set this report measured | what it prints now (42 q) |
|---|---|---|---|
| baseline (no env vars) | MiniLM, live index | `recall@5 0.857 / MRR 0.698` | `0.86 / 0.69` |
| BGE, `run_eval.py` below | BGE **with** instruction | `0.757 / 0.629` | `0.80 / 0.68` |
| `eval/gate_bge_noprefix.py` | BGE **without** instruction | `0.829 / 0.671` | `0.86 / 0.71` |

> **Why two columns.** Later the same day (2026-12-07) seven `abbrev_*`
> questions were added to `eval/questions.jsonl` for the abbreviation-expansion
> gate (`EXPAND_ENABLED`, now default on) — the set is 70 questions / 42
> labeled, and §7 has the analysis. **Expansion is inert on the original 35 in
> all three configs** (no alias occurs in their queries), so the left column
> still reproduces exactly. To see those legacy numbers printed rather than
> inferred, run `python eval/gate_expand.py` (live index) or
> `python "C:\Users\Lenovo\AppData\Local\Temp\opencode\bge_current.py" live`
> (any config — the `legacy 35` rows).

To measure the no-prefix variant, use the wrapper (it clears the instruction
before the first query, and exits 0):

```powershell
python eval/gate_bge_noprefix.py
```

Both env vars must be set **in the same PowerShell window** as the `python`
call — they do not persist across windows.

### Rebuild the index (only if you deleted it, ~5 min on CUDA)

```powershell
cd "E:\careerGPT\CareerGPT Agent Development\careergpt\careergpt"
python migrate_bge.py --out "C:\Users\Lenovo\AppData\Local\Temp\opencode\chroma_db_bge_full"
```

The source `./chroma_db` is opened read-only; the script refuses to write to
its own source directory.

### Deeper diagnostics (scripts in the temp folder)

```powershell
cd "E:\careerGPT\CareerGPT Agent Development\careergpt\careergpt"

# BGE with vs without the model-card query instruction
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\ab_prefix.py"
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\ab_prefix.py" --no-prefix

# all six configs in one table (embedding model x hybrid on/off)
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\ab_hybrid.py"

# rank-depth table: where does each gold group actually sit?
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\diag_ranks.py"
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\diag_ranks.py" --no-prefix

# why BGE loses on policies: what each model ranks instead
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\diag_policies.py"

# exact 3dp figures for the current 42-question set (full + legacy 35), in one
# of: live | bge | bge_noprefix — add $env:HYBRID_ENABLED="1" for the hybrid rows
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\bge_current.py" live
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\bge_current.py" bge
python "C:\Users\Lenovo\AppData\Local\Temp\opencode\bge_current.py" bge_noprefix
```

Artifacts:
- `migrate_bge.py` — repo root, untracked
- `eval/bge_gate_report.md` — this file
- built index — `C:\Users\Lenovo\AppData\Local\Temp\opencode\chroma_db_bge_full`
  (319.7 MB; delete freely, it is a 5-minute rebuild)

### Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `InternalError: ... (os error 123)` | `CHROMA_DIR` contains `<`, `>` or other characters illegal in Windows filenames — a placeholder was not replaced | use a real path, e.g. the one above |
| `InvalidArgumentError ... dimension of X, got Y` | query model does not match the index (768 vs 384) | set `EMBED_MODEL` to match the index you are querying; this failure is **loud by design** |
| results unchanged after setting env vars | vars set in a different window, or set *after* `python` started | set them in the same window, before the `python` call |

## 7. Same-day addendum — the question set grew to 42 labeled, and what that does to the comparison

Later on 2026-12-07 seven `abbrev_*` questions were added to
`eval/questions.jsonl` (now 70 questions / 42 labeled) to gate the abbreviation
expansion feature (`EXPAND_ENABLED`, default on — `eval/README.md` decision log).
They are **blogs** queries written the way a student writes them (*"Which roles
does Amex hire for on campus?"*). No index, model or retrieval code changed
apart from that flag, and **every legacy-35 figure in §1–§5 reproduces exactly**,
because no alias occurs in those queries:

| config | legacy 35 (§1 of this report) | 42 q, expansion off | 42 q, expansion on *(shipped)* |
|---|---|---|---|
| MiniLM | 0.857 / 0.698 | 0.714 / 0.581 | 0.857 / 0.692 |
| **MiniLM + hybrid** | **0.857 / 0.763** | 0.714 / 0.636 | **0.857 / 0.779** |
| BGE + instruction | 0.757 / 0.629 | 0.726 / 0.619 | 0.798 / 0.679 |
| BGE + instruction + hybrid | 0.757 / 0.710 | 0.726 / 0.687 | 0.798 / 0.758 |
| BGE no instruction | 0.829 / 0.671 | 0.786 / 0.655 | 0.857 / 0.714 |
| BGE no instruction + hybrid | 0.829 / 0.749 | 0.786 / 0.719 | 0.857 / 0.790 |

Three things to read off it.

1. **The report's evidence is unchanged.** Column 1 reproduces the headline
   table cell for cell, including MiniLM+hybrid beating every BGE config, and
   the policies gap that drives it: **0.957 vs 0.783 over 23 of the 36 gold
   groups — 64% of everything scored.** The model-card instruction still hurts
   (0.857 → 0.798 with expansion on).

2. **On the current 42-question set the two models are level, and that is a
   property of the new questions, not a change in the index.** Recall is
   identical at 0.857; MRR favours BGE no-instruction + hybrid by **0.011**
   (0.790 vs 0.779) — roughly half a reciprocal-rank unit summed across all 42
   questions, i.e. one near-miss, not a signal. The entire swing comes from the
   7 new questions: BGE finds **7/7**, MiniLM finds **6/7** (`abbrev_amex_02`),
   and BGE is natively better at abbreviations — without expansion it leads
   MiniLM **0.786 → 0.714** on recall. Expansion is what closes that: it buys
   MiniLM **+0.143** recall and BGE **+0.071**, ending level. Those 7 questions
   were written to gate a *feature*, not to compare *models* — 7 questions, one
   collection, two companies — so they should not outvote 23 policy groups in a
   model decision.

3. **§5's recommendation stands, but it is no longer an argument from a clear
   win on today's set.** Hold the swap on the strength of the legacy set and the
   policies finding; if the deciding metric is instead "recall on the full
   current question set", the honest answer is now a tie, and re-running §6 will
   show it. A recall tie, plus a rebuild-and-swap cost, plus a MiniLM MRR lead
   on the set this report was built from, still favours holding — just say so
   rather than quoting 0.857 vs 0.829 as if it were current.
