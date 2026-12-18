"""Writes 01_run_benchmark.ipynb and 02_analyse_results.ipynb (edit here, then run)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook(cells):
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


RUN = [
    md("""
# CareerGPT open-model benchmark (free Colab T4)

Runs CareerGPT's real agent (7 tools over the 6 Chroma collections, grounding check included)
against an open model loaded **in this notebook** with llama.cpp, and records accuracy,
tool-calling reliability, latency, tokens, API errors, cost, traffic capacity and memory
(static vs dynamic). Full guide: `colab_bench/README.md` in the repo.

**Before you start:** Runtime > Change runtime type > **T4 GPU**. Run the cells top to bottom.
One model per session is simplest: to switch model, change `MODEL` and run again from step 6
(the server for the previous model is stopped at the end of each step).

**Privacy:** the Chroma index contains text from real student resumes. Keep the Drive copy in your
own private Drive, do not share the folder, and delete it when the benchmark is done.
"""),
    md("## 1. Settings"),
    code("""
MODEL = "minicpm5-15b-a2.5b-q4"   # or "qwen3.8-27b-iq3", "gemma4-31b-iq3"; "tiny-test" = 1-minute wiring check
REPO_URL = "https://github.com/zubairalmamoon2006-dev/Agent-Development-CareerGPT.git"
BRANCH = "colab-model-bench"
DRIVE_ROOT = "/content/drive/MyDrive/careergpt_bench"      # results + the index zip live here
INDEX_ZIP = f"{DRIVE_ROOT}/chroma_db_bge.zip"              # upload this once (see README)
TIER = "smoke"          # smoke (12) -> core (79) -> full (272)
BUDGET_MIN = 0          # >0: stop starting new questions after this many minutes (resume later)
THINKING = ""           # "" = model default, "on" or "off"
GPU_HOUR_USD = 0.0      # reference price for the cost columns, e.g. 0.35 for an on-demand T4
"""),
    md("## 2. Check the GPU"),
    code("""
!nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
"""),
    md("## 3. Mount Google Drive (results are written there, so they survive the session)"),
    code("""
from google.colab import drive
drive.mount("/content/drive")
import os
os.makedirs(f"{DRIVE_ROOT}/results", exist_ok=True)
print(os.listdir(DRIVE_ROOT))
"""),
    md("## 4. Get the code and install packages (~2 min)"),
    code("""
%cd /content
!test -d careergpt || git clone --depth 1 --branch $BRANCH $REPO_URL careergpt
%cd /content/careergpt
!git pull --ff-only
!pip install -q -r requirements.txt -r colab_bench/requirements-colab.txt
"""),
    md("""
## 5. Put the Chroma index in place

Option A (default): `chroma_db_bge.zip` uploaded to `DRIVE_ROOT` (zip the `chroma_db_bge` folder on
the laptop, see README). Option B: the private Hugging Face dataset the deployment uses: add
`HF_TOKEN` in Colab's Secrets (key icon) and set `HF_DATASET_REPO` below.
"""),
    code("""
import os, sys, shutil
from pathlib import Path
os.chdir("/content/careergpt"); sys.path.insert(0, "/content/careergpt")
target = Path("/content/careergpt/chroma_db_bge")
HF_DATASET_REPO = ""   # option B, e.g. "your-name/careergpt-index"
if not (target / "chroma.sqlite3").exists():
    if HF_DATASET_REPO:
        from google.colab import userdata
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
        from careergpt.bootstrap import ensure_index
        ensure_index(str(target), HF_DATASET_REPO, "chroma_db_bge.zip")
    else:
        from careergpt.bootstrap import _unzip
        local = Path("/content/chroma_db_bge.zip")
        shutil.copy(INDEX_ZIP, local)
        _unzip(local, Path("/content/_idx"))
        found = sorted(Path("/content/_idx").rglob("chroma.sqlite3"), key=lambda p: len(p.parts))[0]
        shutil.move(str(found.parent), str(target))
        local.unlink()
print("index:", target, round(sum(f.stat().st_size for f in target.rglob('*') if f.is_file()) / 1e6), "MB")
"""),
    md("## 6. Environment for this session"),
    code("""
os.environ.update({
    "CHROMA_DIR": "/content/careergpt/chroma_db_bge",
    "BENCH_OUT": f"{DRIVE_ROOT}/results",
    "TOOL_LOG_PATH": "/content/tool_calls.jsonl",
    "EMBED_DEVICE": "cpu",          # keeps the GPU for the LLM; "cuda" also works (~0.6 GB)
    "GPU_HOUR_USD": str(GPU_HOUR_USD),
    "TOKENIZERS_PARALLELISM": "false",
})
COMMON = f"--model {MODEL}" + (f" --thinking {THINKING}" if THINKING else "")
"""),
    md("## 7. Install llama.cpp (prebuilt CUDA build) and download the model (~3-8 min)"),
    code("""
!python -m colab_bench.bench.cli setup $COMMON
"""),
    md("""
## 8. Run the questions

Starts llama-server, measures static memory, runs the tier, stops the server. Re-running skips
questions already done (results append to `results/<model>/questions.jsonl` on Drive), so after a
disconnect just run the cell again. Run `smoke` first; if it looks sane run `core`, then `full`.
"""),
    code("""
!python -m colab_bench.bench.cli run $COMMON --tier $TIER --budget-min $BUDGET_MIN
"""),
    md("""
### 8b. If cell 8 showed errors: diagnostics

Shows the GPU, any llama-server still running, the crash records and the end of the newest server log.
Send this output when asking for help.
"""),
    code("""
!nvidia-smi --query-gpu=memory.used,memory.total --format=csv
!pgrep -a llama-server || echo "no llama-server running"
!free -m | head -2
RES_DIR = f"{DRIVE_ROOT}/results/{MODEL}"
!cat "$RES_DIR/crashes.jsonl" 2>/dev/null || echo "no crashes recorded"
!ls -t "$RES_DIR"/server-*.log | head -3
!grep -h -i -E "buffer size|n_ctx  |error|fail|abort|out of memory|exceed" $(ls -t "$RES_DIR"/server-*.log | head -1) | tail -40
!tail -n 40 $(ls -t "$RES_DIR"/server-*.log | head -1)
"""),
    md("""
## 9. Context sweep: memory and speed vs context length (~10 min)

Restarts the server at several `-c` values (static memory per context size) and then sends prompts of
2k-30k tokens with caching off (prefill time, generation speed, KV cache filled).
"""),
    code("""
!python -m colab_bench.bench.cli sweep $COMMON
"""),
    md("""
## 10. Traffic capacity (~10 min)

For 1, 2, 4 and 8 concurrent requests (server slots), sends the agent's first call for 2 minutes per
level. Levels that do not fit in GPU memory are recorded as failed. Add `--agent` to also run the
whole agent with N questions at once (slower).
"""),
    code("""
!python -m colab_bench.bench.cli load $COMMON --levels 1,2,4,8 --duration 120
"""),
    md("## 11. Summary for this model"),
    code("""
import json
from colab_bench.bench.summary import summarize, flat_row
s = summarize(f"{DRIVE_ROOT}/results/{MODEL}", GPU_HOUR_USD)
print(json.dumps(flat_row(s), indent=1))
"""),
]

ANALYSE = [
    md("""
# Compare the models

Reads every `results/<model>/` folder on Drive and writes `results/_comparison/`: tables (CSV and
Markdown) and charts. No GPU needed (Runtime type: CPU is fine).
"""),
    code("""
DRIVE_ROOT = "/content/drive/MyDrive/careergpt_bench"
REPO_URL = "https://github.com/zubairalmamoon2006-dev/Agent-Development-CareerGPT.git"
BRANCH = "colab-model-bench"
GPU_HOUR_USD = 0.0   # same reference price as in notebook 01
from google.colab import drive
drive.mount("/content/drive")
%cd /content
!test -d careergpt || git clone --depth 1 --branch $BRANCH $REPO_URL careergpt
%cd /content/careergpt
!git pull --ff-only
!pip install -q pandas matplotlib
"""),
    code("""
import sys; sys.path.insert(0, "/content/careergpt")
from pathlib import Path
from colab_bench.bench.analyze import compare
RES = Path(DRIVE_ROOT) / "results"
rows = compare(RES, gpu_hour_usd=GPU_HOUR_USD)
"""),
    md("## Charts"),
    code("""
from IPython.display import Image, display
for name in ["accuracy", "latency", "tokens", "memory", "context", "load_test"]:
    p = RES / "_comparison" / f"{name}.png"
    if p.exists():
        display(Image(str(p)))
"""),
    md("## Tables"),
    code("""
import pandas as pd
cmp = pd.read_csv(RES / "_comparison" / "comparison.csv")
display(cmp.set_index("model").T)
display(pd.read_csv(RES / "_comparison" / "per_category.csv"))
display(pd.read_csv(RES / "_comparison" / "collection_recall.csv"))
"""),
    md("## Failures: what went wrong, per question"),
    code("""
f = pd.read_csv(RES / "_comparison" / "failures.csv")
display(f.groupby("model").size().rename("failed questions"))
display(f.head(50))
"""),
    md("## Memory over time for one model (static level vs peaks while answering)"),
    code("""
%matplotlib inline
import matplotlib.pyplot as plt
MODEL = cmp["key"].iloc[0]
m = pd.read_csv(RES / MODEL / "memory.csv")
m["t"] -= m["t"].min()
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(m["t"] / 60, m["gpu_used_mib"], lw=0.8, label="GPU used (all)")
ax.plot(m["t"] / 60, m["server_gpu_mib"], lw=0.8, label="llama-server GPU")
ax.plot(m["t"] / 60, m["python_rss_mib"], lw=0.8, label="Python RSS (Chroma + embedder + agent)")
ax.plot(m["t"] / 60, m["host_used_mib"], lw=0.8, label="RAM used (whole machine, 12.7 GB on Colab)")
ax.set_xlabel("minutes"); ax.set_ylabel("MiB"); ax.legend(frameon=False); ax.set_title(MODEL, loc="left")
plt.show()
"""),
    md("## Per question: time and context used"),
    code("""
from colab_bench.bench.runner import scored_records   # latest attempt, current scoring
q = pd.DataFrame(scored_records(RES / MODEL / "questions.jsonl"))
display(q[["id", "category", "status", "empty_answer", "e2e_s", "llm_calls",
           "input_tokens", "output_tokens", "max_context_tokens", "dynamic_gpu_mib",
           "error"]].sort_values("e2e_s", ascending=False).head(30))
"""),
    md("""
## Optional: faithfulness judge (Gemini) on a laptop

The deterministic checks above need no API key. To also judge faithfulness with Gemini, copy
`results/<model>/questions.jsonl` to the laptop and see README, "Optional judge". This spends Gemini quota.
"""),
]

for name, cells in (("01_run_benchmark.ipynb", RUN), ("02_analyse_results.ipynb", ANALYSE)):
    (HERE / name).write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", name)
