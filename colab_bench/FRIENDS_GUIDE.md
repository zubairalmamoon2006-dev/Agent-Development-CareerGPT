# Running one model of the CareerGPT benchmark on your own Colab

You run **one model** on your own free Colab GPU and send the results folder back.

| Person | `MODEL` to set in cell 1 |
|---|---|
| Friend 1 | `qwen3.8-27b-iq3` (Qwen3.8 27B, 3-bit) |
| Friend 2 | `gemma4-31b-iq3` (Gemma 4 31B, 3-bit) |

You need a Google account with Drive space for about 0.3 GB, and a few hours of Colab GPU time.
These two models are bigger and slower than the MiniCPM5 run, so the 79-question run can take
several hours. It can be split across sessions (step 6).

## 1. Put the database file in your Drive (once)

1. You will get a Drive share of `chroma_db_bge.zip` from Zubair.
2. In Google Drive, create a folder `careergpt_bench` directly in **My Drive**.
3. Open "Shared with me", right-click `chroma_db_bge.zip` > **Make a copy**, then move the copy into
   `My Drive/careergpt_bench/` and rename it to exactly `chroma_db_bge.zip`
   (remove "Copy of").

**Privacy:** this file contains text from real student resumes. Don't share it with anyone or
use it for anything else, and delete it (and empty the Drive trash) when you're done.

## 2. Open the notebook

Open this link (Colab will ask you to sign in with Google):

https://colab.research.google.com/github/zubairalmamoon2006-dev/Agent-Development-CareerGPT/blob/colab-model-bench/colab_bench/notebooks/01_run_benchmark.ipynb

Then:
- **Runtime > Change runtime type > T4 GPU > Save.**
- **File > Save a copy in Drive**, so your edits are kept.

## 3. Set your model in cell 1

Change only these two lines in cell 1 ("Settings"):

```python
MODEL = "qwen3.8-27b-iq3"      # Friend 2: "gemma4-31b-iq3"
TIER = "smoke"                 # 12 quick questions first
```

Leave everything else as it is.

## 4. Run cells 1 to 8, one at a time, top to bottom

| Cell | What it does | Notes |
|---|---|---|
| 1 Settings | | |
| 2 GPU check | should show **Tesla T4, 15360 MiB** | if not, redo the runtime step |
| 3 Drive | asks you to allow Drive access | click through and allow |
| 4 Code + packages | ~2 min | red "pip dependency resolver" warnings are harmless |
| 5 Database | unzips the database | prints `index: ... MB` |
| 6 Environment | instant | |
| 7 Setup | installs llama.cpp and downloads the model, 5-10 min | should print `llama.cpp build: 13435`. The "HF_TOKEN" warning is harmless |
| 8 Run | starts the model and runs the questions | prints one PASS / FAIL / ERROR line per question |

Things that are normal and need no action:
- Colab's **"connected to a GPU runtime, but not utilizing the GPU"** popup: close it with the X.
  **Never** click "Change to a standard runtime".
- A message from langchain-openai about `http_socket_options` / proxy.
- `ctx 32768 did not load ... trying a smaller one`: the model didn't fit with that much context,
  so it tries a smaller one automatically.

## 5. Check the smoke run, then run the 79 questions

When cell 8 finishes, it prints a summary. If most lines are PASS/FAIL (not ERROR), go on:

1. In cell 1 set `TIER = "core"` and run **cell 1**.
2. Run **cell 8** again. It skips the 12 questions already done and runs the rest.

If you see ERROR lines, or cell 8 stops with an error, run cell **8b** (diagnostics) and send its
output and a screenshot of the end of cell 8 to Zubair.

## 6. If Colab disconnects or you have to stop

Results are saved to Drive after every question, so nothing is lost. To continue:
**Runtime > Restart session** (or reconnect), make sure the runtime is still **T4 GPU**, then run
cells **1 to 8** again. After a full disconnect, cell 7 downloads the model again (a few minutes). Cell 8 continues where
it stopped.

**Gemma 4 31B** is the slowest of the three. We estimate 4-8 minutes per question, so plan the 79
questions over 2-4 sessions with `BUDGET_MIN = 150`, and always run `smoke` first. Cell 8 prints
the context size it managed to load: include it when you report back.

To end a session on your own terms, set `BUDGET_MIN = 120` in cell 1: cell 8 stops starting new
questions after 120 minutes, and you continue later.

## 7. Optional extra measurements (after core is done)

Run these only if you still have GPU time: cell **9** (context sweep, about 10 min), cell
**10** (traffic capacity, about 10 min) and cell **11** (summary).

## 8. Send the results back

Your results stay in **your own Drive**, in `My Drive/careergpt_bench/results/<your model>/`
(for example `results/qwen3.8-27b-iq3/`).

**Option A (preferred): share the folder.** In Drive, open `careergpt_bench/results/`,
right-click your model's folder (`qwen3.8-27b-iq3` or `gemma4-31b-iq3`) > **Share**, add **only
Zubair's email**, set it to **Viewer** and press Send. Don't use "Anyone with the link". If you
run more questions later, he sees the new results automatically.

**Option B: send a zip.** Add a new code cell at the end and run:

```python
MODEL = "qwen3.8-27b-iq3"   # or "gemma4-31b-iq3"
!cd /content/drive/MyDrive/careergpt_bench/results && zip -qr ../{MODEL}_results.zip {MODEL} && ls -lh ../{MODEL}_results.zip
```

Then share `My Drive/careergpt_bench/<model>_results.zip` with Zubair only, as Viewer.

The results contain the agent's answers, which can quote resume text, so treat them like the
database file.

When you're done:
- delete `chroma_db_bge.zip` from your Drive and empty the trash;
- **Runtime > Disconnect and delete runtime**, so the GPU is released.

---

## For Zubair: putting the shared results next to yours

- **Folder shared (option A):** in Drive, open **Shared with me**, right-click the friend's model
  folder > **Organize > Add shortcut**, and choose `My Drive/careergpt_bench/results/`. The
  shortcut must keep the folder's name (`qwen3.8-27b-iq3` / `gemma4-31b-iq3`).
- **Zip sent (option B):** download it and unzip it into `My Drive/careergpt_bench/results/`, so
  you get `results/<model>/questions.jsonl`.

Then run `02_analyse_results.ipynb`. It reads every `results/<model>/` folder, shortcuts included,
and writes nothing into them: tables, charts and per-model summaries go to `results/_comparison/`.
