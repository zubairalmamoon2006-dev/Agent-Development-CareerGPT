# CareerGPT open-model benchmark on a free Colab GPU

This folder tests open models as CareerGPT's brain. Each model is loaded inside a Google Colab notebook on the free T4 GPU, and the **real** agent runs against it, with the same 7 tools over the 6 Chroma collections and the same grounding check. Every question and every model call is logged.

The three models under test, with files checked on Hugging Face on 18 Dec 2026:

| Key | Model | File | Size | Parameters (total / active) |
|---|---|---|---|---|
| `minicpm5-15b-a2.5b-q4` | MiniCPM5-15B-A2.5B, 4-bit | `openbmb/MiniCPM5-15B-A2.5B-GGUF` / `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | 9.1 GB | 15.0B / 2.5B (MoE) |
| `qwen3.8-27b-iq3` | Qwen3.8 27B, 3-bit | `unsloth/Qwen3.8-27B-GGUF` / `Qwen3.8-27B-UD-IQ3_XXS.gguf` | 10.9 GB | 27.8B / 27.8B |
| `gemma4-31b-iq3` | Gemma 4 31B, 3-bit | `unsloth/gemma-4-31B-it-GGUF` / `gemma-4-31B-it-UD-IQ3_XXS.gguf` | 11.8 GB | 31.3B / 31.3B |

All three are Apache-2.0. `tiny-test` (Qwen3 0.6B, 0.6 GB) is a one-minute wiring check.

---

## 1. What gets measured, and how

| Metric | How it is measured | Where it is saved |
|---|---|---|
| **Parameter size** | Total and active parameters (models.py, from Hugging Face), quantization, file size, and the count llama.cpp prints while loading | `sessions.jsonl` |
| **Latency** | For each question, the wall time from start to answer. For each model call: latency, time to first token (prompt processing time + one decode step, from llama.cpp's `timings`), and prompt-processing and generation speed in tokens/s | `questions.jsonl`, `calls.jsonl` |
| **Accuracy / tool-calling reliability** | The same checks as `eval/run_eval.py`: the right tools called, no forbidden tool, and the expected facts in the answer. On top of that: the right **arguments** (year filters, `list_all`, `city`, `eligible_minor`, `rank_by_stipend`), malformed tool calls (invalid JSON), unknown tool names, tool errors, no tool called, empty answers, the grounding check firing, and answers cut off by the length limit. Also, per collection, how often the model searched a collection that the question needed | `questions.jsonl`, `summary.json` |
| **Cost** | The actual cost is $0 (free tier). An equivalent cost uses `--gpu-hour-usd`: GPU seconds × rate, given per question, per 1,000 questions and per 1M output tokens | `summary.json` |
| **Traffic capacity** | The `load` step restarts the server with N slots (N = 1, 2, 4, 8). N workers send the agent's real first call (~5.7k tokens) back to back for 2 minutes. Recorded: requests/s, input and output tokens/s, p50/p95 latency and time to first token, error rate, and peak GPU memory. `--agent` also measures whole-agent questions per minute | `load_test.jsonl` |
| **Input / output tokens** | `usage` of every call, summed per question, plus how many prompt tokens were served from the prompt cache. Thinking tokens count as output | `calls.jsonl`, `questions.jsonl` |
| **API errors** | Every HTTP call is recorded, including failed ones: timeout, connection, `context_overflow` (prompt longer than the context), HTTP 5xx, 503 busy, bad JSON. CareerGPT retries a failed call twice, so the retries show up as extra calls. A question whose last call failed counts as failed | `calls.jsonl`, `summary.json` |
| **Memory** | See below | `sessions.jsonl`, `memory.csv`, `questions.jsonl` |

### Static vs dynamic memory

Serverless APIs do not show memory, so the model runs inside the notebook, where both kinds can be measured.

**Static memory** is the fixed cost of loading. The runner takes snapshots in this order:

1. GPU memory before anything starts (the baseline).
2. After Chroma and the BGE embedder are loaded and every collection has been searched once (the embedder runs on the CPU by default).
3. After llama-server reports healthy. Step 3 minus step 2 is the LLM's static memory. NVML also gives the server process's own GPU memory.

llama.cpp allocates the weights, the **KV cache for the whole context window** and its compute buffers when it loads. The runner reads that breakdown from the server log (`server_log.gpu_mib`: `model`, `kv`, `rs` = recurrent state, and `compute`). From the KV buffer and the context size it also works out the **KV bytes per token**.

**Dynamic memory** is what varies while the agent works:

- **Context-window memory actually used:** for every call, the tokens in context (prompt + cached + generated) × KV bytes per token = `kv_used_mib`. The maximum per question shows how much of the reserved KV cache a multi-tool question really fills.
- **GPU peak:** a background NVML sampler (every 0.2 s) records GPU memory, tagged with the question id. `dynamic_gpu_mib` is the peak during a question minus the static level. With llama.cpp it is small, because the KV cache is preallocated, so the KV figure above is the meaningful one. Any growth seen here comes from CUDA memory pools.
- **Host RAM:** the RSS of llama-server and of the Python process (Chroma + embedder + LangGraph state) over time.
- **Memory vs context size:** the `sweep` step restarts the server at `-c` 4k, 8k, 16k and 32k and records the static memory each one costs. It then sends 2k–30k-token prompts and records prefill time, generation speed and KV memory filled.

---

## 2. Question suite (`questions/`)

`suite.jsonl` holds **272 questions** in three tiers. Each tier includes the smaller ones, and smoke questions come first:

| Tier | Questions | Multi-tool | Argument checks | Made-up resume |
|---|---|---|---|---|
| smoke | 12 | 4 | 1 | 1 |
| core | 79 | 41 | 10 | 3 |
| full | 272 | 61 | 17 | 6 |

Times each tool is expected (core / full): internship companies 38 / 108, placement companies 22 / 89, blogs 20 / 55, booklets 20 / 55, resumes 19 / 51, policies 18 / 46, and uploaded resume 4 / 8. These counts include questions where any one of several tools is accepted.

The questions come from three sources (`build_suite.py` rebuilds the suite):

- **`eval/questions.jsonl`**: the 92 questions of the existing Gemini eval, unchanged.
- **`new_questions.jsonl`**: 43 new questions:
  - 30 multi-tool and cross-collection questions, for example a company's internship and placement this season plus past blogs plus resumes; policy plus company; booklets plus postings.
  - 7 year-filter questions on past seasons.
  - 6 resume-based questions with **made-up** resumes (no real student data).
- **`converted_extra.jsonl`**: the 137 retrieval-gate questions (`eval/*_extra.jsonl`), turned into agent questions. Each expects the tool of the collection its gold passage is in.

**Checked against the data:** every new and converted question was run through its expected tools on the real Chroma DB (18 Dec 2026). Every expected fact (`must_mention`) appeared in the tool output. Facts are only names that the question itself contains, such as a company, because a model's wording of figures varies.

**Estimated time per model on a T4.** These are rough estimates from typical T4 speeds, not measured. The smoke run gives the real number (see `e2e_mean_s`):

| | per question | smoke (12) | core (79) | full (272) |
|---|---|---|---|---|
| MiniCPM5 15B-A2.5B (2.5B active) | ~1 min | ~15 min | ~1.5 h | ~5 h |
| Qwen3.8 27B (dense) | ~3–4 min | ~45 min | ~4.5 h | ~16 h |
| Gemma 4 31B (dense) | ~3–5 min | ~50 min | ~5.5 h | ~18 h |

Thinking can multiply the output tokens. `--thinking off` is much faster but changes what is being tested, so record which mode you used. Recommended plan: run **smoke, then core, for all three models**. Run **full** only for the model you are leaning towards, over several sessions (`--budget-min`, automatic resume) or with `--shard 0/2` and `--shard 1/2`. Free Colab sessions last at most 12 hours and may end earlier.

---

## 3. One-time preparation (laptop)

1. **Push the branch.** The notebook clones `colab-model-bench` from GitHub.
2. **Zip the index.** In PowerShell on the laptop:

   ```powershell
   Compress-Archive -Path "E:\CareerGPT\CareerGPT Agent Development\careergpt\careergpt\chroma_db_bge" -DestinationPath "E:\CareerGPT\chroma_db_bge.zip"
   ```

3. **Upload the zip.** In Google Drive, create the folder `careergpt_bench` in *My Drive* and upload `chroma_db_bge.zip` into it (~400 MB).
   **Privacy:** the index contains text from real student resumes. Keep the folder private, don't share it, and delete it when you are done.
   The deployment's private Hugging Face dataset also works (step 5 in the notebook, option B).

## 4. Running on Colab

1. Open `colab_bench/notebooks/01_run_benchmark.ipynb` in Colab: File > Open notebook > GitHub, then paste the repo URL and choose the branch. Or upload the file.
2. Runtime > Change runtime type > **T4 GPU**.
3. In cell 1, set `MODEL` and `TIER` (start with `smoke`). Leave `THINKING` empty for the model's default.
4. Run the cells in order:
   - 2: check the GPU
   - 3: mount Drive
   - 4: clone and install
   - 5: unzip the index
   - 6: set the environment
   - 7: install llama.cpp and download the model
   - 8: run the questions
   - 9: context sweep
   - 10: load test
   - 11: summary
5. **If the session disconnects:** run cells 1–7 again, then cell 8. Questions already done are skipped.
6. **Next model:** set the next `MODEL` and run from cell 6. Restarting the runtime is cleanest, because it frees GPU memory and disk.

Each model writes to `MyDrive/careergpt_bench/results/<model>/`:

```
sessions.jsonl          one line per session: model, GPU, llama.cpp build, context size, static memory
questions.jsonl         one line per question: answer, tools and arguments, checks, latency, tokens, memory
calls.jsonl             one line per model call: tokens, timings, time to first token, errors, KV used
memory.csv              memory timeline, tagged with the question id / sweep / load level
context_sweep.jsonl     prompt length vs prefill time, generation speed, KV used, peak GPU
ctx_memory_sweep.jsonl  -c size vs static GPU memory and buffer breakdown
load_test.jsonl         concurrency vs requests/s, tokens/s, p50/p95 latency, errors, memory
server-*.log            llama-server logs (memory breakdown, chat template, errors)
summary.json            everything above, aggregated (python -m colab_bench.bench.cli summarize --model ...)
```

The same steps from a terminal (repo root): `python -m colab_bench.bench.cli setup|run|sweep|load|summarize|compare --help`.

## 5. Analysing the results

Open `notebooks/02_analyse_results.ipynb` (a CPU runtime is enough) and run it. It writes `results/_comparison/`:

- `comparison.md` / `comparison.csv`: one row per model, covering accuracy, tool-calling, speed, tokens, cost and memory.
- `per_category.csv` and `collection_recall.csv`: where each model is weak.
- `failures.csv`: for each failed question, the missing tools, wrong arguments, missing facts or error.
- Charts: `accuracy.png`, `latency.png`, `tokens.png`, `memory.png` (static breakdown with the dynamic peak on top, against the T4's ~15 GB), `load_test.png` and `context.png`.

**How to read it:**

1. **Is it usable at all?** Look at `routing` (right tools) and `multi_tool_routing`. Below ~60% on core, CareerGPT would often search the wrong collection.
2. **Is it reliable?** Look at `invalid_tool_calls`, `bad_tool_args_json`, `no_tool_called` and `api_errors_by_type`. Many `context_overflow` errors mean the context is too small for multi-tool questions: look at `max_context_tokens` and use a larger `--ctx`. Many `length_cutoffs` mean answers are hitting the token limit.
3. **Does it follow the data?** Look at `facts` and `args`, and how often `grounding_retries` fire. To also check faithfulness, see the optional judge below.
4. **Is it fast enough?** Look at `e2e_p50_s` / `e2e_p95_s` per question and `ttft_p50_s`. A chat user notices anything above ~10 s before the first words.
5. **Memory:** weights + KV reserved + compute = static. `kv_used_mib_max` shows how much of the reserved KV a real question fills. If it is much lower, a smaller `-c` would free memory for more parallel slots.
6. **Capacity:** `best_rps` at its concurrency level. Requests/s × ~3 calls per question gives an upper bound on questions per second for one T4.

To compare with Gemini, run `eval/run_eval.py` on the same 92 `eval/questions.jsonl` ids. This spends Gemini quota, so it is not part of this setup. Filter the suite results on `source == "eval/questions.jsonl"` to compare like with like.

**Optional judge (laptop, spends Gemini quota):** copy `results/<model>/questions.jsonl` to the laptop, then:

```powershell
py -3.11 -m colab_bench.bench.judge_export questions.jsonl judge_in.json
```

```powershell
py -3.11 eval/run_eval.py --judge-file judge_in.json
```

## 6. Troubleshooting

- **Server killed mid-run (SIGKILL, no error in its log):** the 12.7 GB of host RAM ran out. llama-server keeps old prompts in RAM; the runner limits that to 2 GB (`--cache-ram`) and limits the context checkpoints per slot. To go lower, set `os.environ["LLAMA_CACHE_RAM_MIB"] = "0"` before cell 8.
- **Scores changed after an update:** reports re-apply the current answer keys to the stored answers, so old results are corrected without running the model again. An empty answer always fails. `api_error_rate` counts only the latest attempt of each question; calls to a dead server are listed under `superseded_or_server_down_errors`.
- **Out of GPU memory at start:** with `--ctx 0` (the default), the runner tries the model's context sizes from largest to smallest (Gemma: 32k, 24k, 16k, 12k). To force one, use `--ctx 16384`. For Gemma, the KV cache is already q8_0. As a last resort, add `--extra-args "-ngl 60"` to keep some layers on the CPU (slower, and static memory then covers fewer layers).
- **The prebuilt llama.cpp does not run:** `setup` falls back to building from source for the T4 (about 10–15 min). `LLAMA_CPP_TAG` picks another release (default `b13435`; MiniCPM5 needs b12847 or later).
- **Tool-call loops (same tool called again and again):** these have been reported for some Qwen models. The recursion limit (30 steps) stops a question, which is recorded as an error. Try `--thinking off`, or llama.cpp's sampling options in `--extra-args`.
- **Host RAM:** Colab has ~12 GB. If the runtime crashes while loading, add `--extra-args "--load-mode none"` (no memory-mapping of the model file).
- **Colab rules:** the free tier does not allow driving a runtime mainly through a separate web UI, or remote proxies/SSH. Everything here runs inside the notebook on `127.0.0.1`, so don't tunnel the server out.

## 7. Code

- `careergpt/llm.py`: chooses the chat model. `LLM_PROVIDER=gemini` is the default and behaves as before; `LLM_PROVIDER=openai_compat` with `LLM_BASE_URL` uses any OpenAI-compatible server.
- `bench/server.py`: installs llama.cpp, downloads the model, starts and stops the server, and reads its log.
- `bench/memory.py`: NVML / psutil sampling.
- `bench/recorder.py`: records every model call through an httpx transport.
- `bench/runner.py`: runs the questions, scores them and saves the results.
- `bench/loadtest.py`: traffic and context sweeps.
- `bench/summary.py` and `bench/analyze.py`: aggregation, tables and charts.
- `bench/cli.py`: the command line.
- Tests: `tests/test_colab_bench.py` (a mock OpenAI-compatible server, no GPU) and `tests/test_llm.py`.
