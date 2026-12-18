"""Traffic capacity and context-length sweeps against llama-server.

load_sweep: for each concurrency level N the server is restarted with N slots
(-np N, context = N x per-slot context) and N workers send requests back to back
for `duration` seconds. Each request is the agent's real FIRST call (system
prompt + the 7 tool schemas, ~5.7k tokens) with a different student question, so
the shared prefix can be cached as it would be for real users. Reported per
level: requests/s, output tokens/s, p50/p95 latency and time to first token,
error rate, and peak GPU memory (each slot adds its own KV cache).

agent_load: the whole agent, N questions at a time (questions completed per minute).

context_sweep: one slot; prompts of increasing length with prompt caching off,
to see prefill time, generation speed and KV memory as the context fills.
ctx_memory_sweep: restart at several -c values and record the static memory
each one costs (memory vs context-window size).
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .common import mean, pct, rate
from .recorder import classify_error


def agent_first_call_body(question: str, max_tokens: int = 256) -> dict:
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from careergpt.prompts import BASE_PROMPT
    from careergpt.tools import ALL_TOOLS
    return {"messages": [{"role": "system", "content": BASE_PROMPT},
                         {"role": "user", "content": question}],
            "tools": [convert_to_openai_tool(t) for t in ALL_TOOLS],
            "temperature": 0, "max_tokens": max_tokens}


def post(base_url: str, body: dict, timeout: float = 600) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    status, text, exc = None, "", None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, text = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        exc = e
    dt = time.time() - t0
    rec = {"latency_s": round(dt, 3), "status": status, "error": classify_error(status, text, exc)}
    if not rec["error"]:
        try:
            d = json.loads(text)
            u, t = d.get("usage") or {}, d.get("timings") or {}
            rec.update({"prompt_tokens": u.get("prompt_tokens", 0),
                        "completion_tokens": u.get("completion_tokens", 0),
                        "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"),
                        "gen_tps": t.get("predicted_per_second"),
                        "ttft_s": round(((t.get("prompt_ms") or 0) + (t.get("predicted_per_token_ms") or 0)) / 1000, 3)})
        except ValueError:
            rec["error"] = "bad_json_response"
    return rec


def run_level(base_url: str, questions: list[str], concurrency: int, duration: float = 120,
              max_tokens: int = 256, sampler=None) -> dict:
    stop_at = time.time() + duration
    results, lock = [], threading.Lock()
    counter = [0]

    def worker(w):
        while time.time() < stop_at:
            with lock:
                q = questions[counter[0] % len(questions)]
                counter[0] += 1
            r = post(base_url, agent_first_call_body(q, max_tokens))
            r["worker"] = w
            with lock:
                results.append(r)

    if sampler:
        sampler.set_tag(f"load_c{concurrency}")
        sampler.window_start()
    t0 = time.time()
    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(worker, range(concurrency)))
    elapsed = time.time() - t0
    mem = sampler.window_peak() if sampler else {}
    if sampler:
        sampler.set_tag("idle")
    ok = [r for r in results if not r["error"]]
    errs: dict[str, int] = {}
    for r in results:
        if r["error"]:
            errs[r["error"]] = errs.get(r["error"], 0) + 1
    return {"concurrency": concurrency, "requests": len(results), "ok": len(ok),
            "elapsed_s": round(elapsed, 1), "rps": rate(len(ok), elapsed),
            "output_tps": rate(sum(r.get("completion_tokens", 0) for r in ok), elapsed),
            "input_tps": rate(sum(r.get("prompt_tokens", 0) for r in ok), elapsed),
            "p50_latency_s": pct([r["latency_s"] for r in ok], .5),
            "p95_latency_s": pct([r["latency_s"] for r in ok], .95),
            "p50_ttft_s": pct([r.get("ttft_s") for r in ok], .5),
            "p95_ttft_s": pct([r.get("ttft_s") for r in ok], .95),
            "mean_gen_tps_per_request": mean([r.get("gen_tps") for r in ok]),
            "error_rate": rate(len(results) - len(ok), len(results)), "errors": errs, **mem}


def agent_load(agent_factory, questions: list[dict], concurrency: int, recorder, max_questions: int = 0,
               sampler=None) -> dict:
    """The whole agent, `concurrency` questions in flight at once."""
    from .runner import run_question
    qs = questions[: max_questions or len(questions)]
    agent = agent_factory()
    if sampler:
        sampler.set_tag(f"agent_load_c{concurrency}")
        sampler.window_start()
    t0 = time.time()
    with ThreadPoolExecutor(concurrency) as ex:
        recs = list(ex.map(lambda q: run_question(agent, {**q, "id": f"load{concurrency}:{q['id']}"},
                                                  recorder), qs))
    elapsed = time.time() - t0
    mem = sampler.window_peak() if sampler else {}
    return {"concurrency": concurrency, "questions": len(recs), "elapsed_s": round(elapsed, 1),
            "questions_per_min": rate(len(recs) * 60, elapsed),
            "p50_e2e_s": pct([r["e2e_s"] for r in recs], .5),
            "p95_e2e_s": pct([r["e2e_s"] for r in recs], .95),
            "errors": sum(1 for r in recs if r["error"]),
            "pass_rate": rate(sum(r["passed"] for r in recs), len(recs)), **mem}


FILLER = ("Placement season notes. Company: Example Analytics. Role: Data Analyst. Eligibility: "
          "B.Tech and Dual Degree students with CPI 7.0 or above. Selection: online test, two "
          "technical interviews and an HR round. Stipend 1,20,000 INR a month. Location: Mumbai. ")


def tokenize_count(base_url: str, text: str) -> int | None:
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/tokenize",
                                     data=json.dumps({"content": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return len(json.loads(r.read())["tokens"])
    except Exception:
        return None


def context_sweep(base_url: str, sizes: list[int], kv_bytes_per_token: float | None = None,
                  sampler=None, gen_tokens: int = 64) -> list[dict]:
    per = tokenize_count(base_url, FILLER) or 60
    out = []
    for size in sizes:
        reps = max(1, size // per)
        body = {"messages": [{"role": "user", "content": FILLER * reps + "\nSummarise the notes in one line."}],
                "max_tokens": gen_tokens, "temperature": 0, "cache_prompt": False}
        if sampler:
            sampler.set_tag(f"ctx_{size}")
            sampler.window_start()
        r = post(base_url, body)
        mem = sampler.window_peak() if sampler else {}
        ctx = (r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)
        rec = {"target_tokens": size, "context_tokens": ctx, **r, **mem}
        if kv_bytes_per_token and ctx:
            rec["kv_used_mib"] = round(ctx * kv_bytes_per_token / 2**20, 1)
        if r.get("prompt_ms") and r.get("prompt_tokens"):
            rec["prefill_tps"] = round(r["prompt_tokens"] / (r["prompt_ms"] / 1000), 1)
        out.append(rec)
        print(f"  ctx {size:>6}: {ctx} tokens, ttft {r.get('ttft_s')} s, gen {r.get('gen_tps')} tok/s, "
              f"peak GPU {mem.get('peak_gpu_used_mib')} MiB {r['error']}", flush=True)
    if sampler:
        sampler.set_tag("idle")
    return out
