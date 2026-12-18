"""Run the question suite through CareerGPT's real agent against the loaded model.

Each question: fresh thread, the real 7 tools over the 6 Chroma collections, the
real middleware (grounding check included). Per question we save the answer, the
tool calls with their arguments, the deterministic checks from eval/run_eval.py,
tool-calling reliability, latency, tokens, API errors, cost and memory.
Results are appended to questions.jsonl one line at a time, so a Colab session
that dies loses at most the question in progress; the next run skips done ids.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from .common import KNOWN_TOOLS, QUESTIONS_DIR, TOOL_COLLECTION, append_jsonl, read_jsonl
from .recorder import CallRecorder, current_phase, current_qid

TIERS = ("smoke", "core", "full")

# Errors that say nothing about the model: the server was down, hung or overloaded.
INFRA_MARKERS = ("APIError: connection", "APIError: timeout", "APIError: http_5xx", "APIError: http_503",
                 "APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout")


def is_infra_error(error: str) -> bool:
    return bool(error) and any(m in error for m in INFRA_MARKERS)


def status_of(rec: dict) -> str:
    """pass / fail / error. 'error' = infrastructure failure: excluded from accuracy and
    retried on the next run. Older rows without a status are classified from their error."""
    if rec.get("status") in ("pass", "fail", "error"):
        return rec["status"]
    if is_infra_error(rec.get("error", "")):
        return "error"
    return "pass" if rec.get("passed_strict") else "fail"


def rescore(rec: dict, suite: dict[str, dict] | None = None) -> dict:
    """Apply today's answer key and rules to a stored record (the answer and the tool calls
    are kept, so old runs need no GPU time to be corrected). An empty answer never passes."""
    if rec.get("error") or status_of(rec) == "error":
        return rec
    from run_eval import score_answer
    rec = dict(rec)
    q = (suite or {}).get(rec["id"])
    if q and q.get("query") == rec.get("query"):
        rec.update(score_answer(q, rec.get("tools_called") or [], rec.get("answer") or ""))
    if "answer" in rec and not (rec["answer"] or "").strip():
        rec["empty_answer"], rec["passed"], rec["terms_ok"] = True, False, False
    rec["passed_strict"] = bool(rec.get("passed") and rec.get("args_ok") is not False)
    rec["status"] = "pass" if rec["passed_strict"] else "fail"
    return rec


def scored_records(path) -> list[dict]:
    """latest_records() with today's scoring applied: what every report uses."""
    suite = {q["id"]: q for q in read_jsonl(QUESTIONS_DIR / "suite.jsonl")}
    return [rescore(r, suite) for r in latest_records(path)]


def latest_records(path) -> list[dict]:
    """One record per question id: the last one written (a retried question appears twice)."""
    by_id = {}
    for r in read_jsonl(path):
        by_id[r["id"]] = r
    return list(by_id.values())


# --------------------------------------------------------------------------- #
# questions
# --------------------------------------------------------------------------- #
def load_suite(path: str | Path | None = None, tier: str = "smoke", shard: str = "",
               ids: list[str] | None = None, category: str = "") -> list[dict]:
    """tier: smoke < core < full (each includes the smaller ones).
    shard: "i/n" keeps every n-th question starting at i (0-based), to split a tier
    over several sessions or Colab accounts' days."""
    qs = read_jsonl(path or QUESTIONS_DIR / "suite.jsonl")
    if tier not in TIERS:
        raise SystemExit(f"tier must be one of {TIERS}")
    keep = TIERS[: TIERS.index(tier) + 1]
    qs = [q for q in qs if q.get("tier", "full") in keep]
    if category:
        qs = [q for q in qs if q.get("category") == category]
    if ids:
        qs = [q for q in qs if q["id"] in set(ids)]
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        qs = qs[i::n]
    return qs


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def _match(val, want) -> bool:
    if isinstance(want, bool) or isinstance(want, (int, float)):
        return val == want
    return str(want).lower() in str(val).lower()


def _args_match(a: dict, spec: dict) -> bool:
    return all(_match(a.get("query", ""), v) if k == "query_contains" else (k in a and _match(a[k], v))
               for k, v in spec.items())


def check_args(q: dict, calls: list[dict]) -> dict:
    """expected_args: {tool: spec} where spec is {arg: value} or a list of such dicts
    (any one may match). A string value matches when it is contained in the argument
    (case-insensitive); "query_contains" checks the query argument. Passes when, for
    every tool listed, at least one of its calls matches."""
    want = q.get("expected_args") or {}
    missing = []
    for tool, spec in want.items():
        specs = spec if isinstance(spec, list) else [spec]
        tool_calls = [c["args"] for c in calls if c["name"] == tool]
        if not any(_args_match(a, sp) for a in tool_calls for sp in specs):
            missing.append(f"{tool}:{json.dumps(spec, sort_keys=True)}")
    return {"args_ok": not missing if want else None, "missing_args": missing}


def inspect_messages(messages) -> dict:
    """Tool calls (name + args, in order), malformed calls, unknown tools, tool errors."""
    calls, invalid, tool_errors = [], [], 0
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            calls.append({"name": tc.get("name"), "args": tc.get("args") or {}})
        for bad in getattr(m, "invalid_tool_calls", None) or []:
            invalid.append({"name": bad.get("name"), "error": str(bad.get("error"))[:200]})
        if getattr(m, "type", "") == "tool" and getattr(m, "status", "success") == "error":
            tool_errors += 1
    unknown = sorted({c["name"] for c in calls} - KNOWN_TOOLS)
    steps = sum(1 for m in messages if getattr(m, "type", "") == "ai")
    parallel = sum(1 for m in messages if len(getattr(m, "tool_calls", None) or []) > 1)
    return {"tool_calls": calls, "invalid_tool_calls": invalid, "unknown_tools": unknown,
            "tool_errors": tool_errors, "ai_steps": steps, "parallel_tool_turns": parallel}


def _text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return " ".join(str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content)


def call_stats(calls: list[dict]) -> dict:
    ok = [c for c in calls if not c.get("error")]
    errs: dict[str, int] = {}
    for c in calls:
        if c.get("error"):
            errs[c["error"]] = errs.get(c["error"], 0) + 1
    s = lambda k: sum((c.get(k) or 0) for c in ok)
    return {
        "llm_calls": len(calls), "llm_calls_failed": len(calls) - len(ok), "api_errors": errs,
        "input_tokens": s("prompt_tokens"), "output_tokens": s("completion_tokens"),
        "cached_tokens": s("cached_tokens"),
        "prompt_ms": round(s("prompt_ms"), 1), "gen_ms": round(s("predicted_ms"), 1),
        "llm_seconds": round(sum(c["latency_s"] for c in calls), 2),
        "first_ttft_s": next((c.get("ttft_s") for c in ok if c.get("ttft_s") is not None), None),
        "max_context_tokens": max((c.get("context_tokens") or 0 for c in ok), default=0),
        "max_kv_used_mib": max((c.get("kv_used_mib") or 0 for c in ok), default=0),
        "grounding_retries": sum(1 for c in calls if c.get("grounding_retry")),
        "bad_tool_args_json": sum(c.get("bad_tool_args_json", 0) for c in ok),
        "reasoning_chars": s("reasoning_chars"),
        "length_cutoffs": sum(1 for c in ok if c.get("finish_reason") == "length"),
    }


def failed_scoring(q: dict) -> dict:
    return {"tools_ok": False, "terms_ok": False, "passed": False,
            "missing_tools": sorted(set(q.get("expected_tools", [])))
            + ["|".join(g) for g in q.get("expected_any", [])],
            "forbidden_called": [], "missing_terms": list(q.get("must_mention", [])),
            "banned_terms": []}


# --------------------------------------------------------------------------- #
# agent
# --------------------------------------------------------------------------- #
def build_bench_agent(base_url: str, model_name: str, recorder: CallRecorder,
                      timeout: float = 1800, thinking: str = "", max_tokens: int | None = None):
    """CareerGPT's own build_agent() with the OpenAI-compatible model from careergpt/llm.py."""
    os.environ.setdefault("LANGCHAIN_OPENAI_TCP_KEEPALIVE", "0")  # silences a proxy warning on Colab
    os.environ.update({"LLM_PROVIDER": "openai_compat", "LLM_BASE_URL": base_url.rstrip("/") + "/v1",
                       "LLM_MODEL": model_name, "LLM_TIMEOUT": str(timeout),
                       "LLM_ENABLE_THINKING": thinking})
    if max_tokens:
        os.environ["LLM_MAX_TOKENS"] = str(max_tokens)
    from careergpt.agent import build_agent
    from careergpt.llm import build_chat_model
    return build_agent(build_chat_model(http_client=recorder.client(timeout)))


def run_question(agent, q: dict, recorder: CallRecorder, sampler=None, static_gpu_mib: float = 0.0,
                 gpu_hour_usd: float = 0.0, recursion_limit: int = 30) -> dict:
    from run_eval import score_answer  # eval/run_eval.py (same checks as the Gemini eval)

    tok_q = current_qid.set(q["id"])
    tok_p = current_phase.set("question")
    if sampler:
        sampler.set_tag(q["id"])
        sampler.window_start()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": recursion_limit}
    payload = {"messages": [{"role": "user", "content": q["query"]}]}
    if q.get("resume_text"):
        payload["uploaded_resume_text"] = q["resume_text"]
    messages, error = [], ""
    earlier_calls = len(recorder.for_question(q["id"]))  # a retried question: count only this attempt
    t0 = time.time()
    try:
        for state in agent.stream(payload, cfg, stream_mode="values"):
            messages = state["messages"]
    except Exception as e:  # timeouts, context overflow, recursion limit, parse errors
        error = f"{type(e).__name__}: {e}"[:400]
    e2e = round(time.time() - t0, 2)
    current_qid.reset(tok_q)
    current_phase.reset(tok_p)
    mem = sampler.window_peak() if sampler else {}
    if sampler:
        sampler.set_tag("idle")

    q_calls = recorder.for_question(q["id"])[earlier_calls:]
    if not error and q_calls and q_calls[-1].get("error"):
        # CareerGPT's ModelRetryMiddleware retries twice, then turns the failure into an
        # AI message instead of raising: count the question as failed by an API error.
        error = f"APIError: {q_calls[-1]['error']} (after {len(q_calls)} calls)"
    info = inspect_messages(messages)
    names = [c["name"] for c in info["tool_calls"]]
    answer = _text(messages[-1]) if messages and getattr(messages[-1], "type", "") == "ai" else ""
    scoring = score_answer(q, names, answer) if not error else failed_scoring(q)
    stats = call_stats(q_calls)
    rec = {
        "id": q["id"], "tier": q.get("tier"), "category": q.get("category"),
        "query": q["query"], "expected_tools": q.get("expected_tools", []),
        "expected_any": q.get("expected_any", []),
        "collections_expected": sorted({TOOL_COLLECTION[t] for t in q.get("expected_tools", [])}),
        "tools_called": names,
        "collections_called": sorted({TOOL_COLLECTION.get(n, n) for n in names}),
        "answer": answer, "error": error, "empty_answer": not answer.strip(),
        "e2e_s": e2e, **scoring, **check_args(q, info["tool_calls"]), **info, **stats,
        "gpu_seconds": e2e, "cost_usd_at_rate": round(e2e / 3600 * gpu_hour_usd, 6),
        **mem,
    }
    if mem and static_gpu_mib:
        rec["dynamic_gpu_mib"] = round(mem["peak_gpu_used_mib"] - static_gpu_mib, 1)
    # tool outputs, for the optional faithfulness judge run later on a laptop
    rec["tool_outputs"] = [{"tool": getattr(m, "name", "") or "", "content": _text(m)[:6000]}
                           for m in messages if getattr(m, "type", "") == "tool"]
    if not answer.strip():
        rec["passed"] = rec["terms_ok"] = False  # an empty answer never passes
    rec["passed_strict"] = bool(rec["passed"] and rec["args_ok"] is not False and not error)
    rec["status"] = "error" if is_infra_error(error) else ("pass" if rec["passed_strict"] else "fail")
    return rec


def run_suite(agent, questions: list[dict], out_dir: Path, recorder: CallRecorder, sampler=None,
              static_gpu_mib: float = 0.0, gpu_hour_usd: float = 0.0, budget_min: float = 0,
              sleep: float = 0.0, verbose: bool = True, server_ctl=None,
              max_infra_failures: int = 3) -> list[dict]:
    """Run questions not yet answered in out_dir/questions.jsonl (questions whose last
    record is an infrastructure 'error' are run again). budget_min > 0 stops before a
    question that would likely run past the budget (based on the mean time so far).

    server_ctl (optional): object with healthy() -> bool and restart(reason) -> bool. It
    is checked before every question and after an infrastructure error; a dead server is
    restarted and the question retried once. After max_infra_failures infrastructure
    failures in a row the run stops instead of failing every remaining question."""
    out = Path(out_dir) / "questions.jsonl"
    done = {r["id"] for r in latest_records(out) if status_of(r) != "error"}
    todo = [q for q in questions if q["id"] not in done]
    if verbose:
        print(f"{len(questions)} questions in selection, {len(done & {q['id'] for q in questions})} "
              f"already done, {len(todo)} to run")
    t_start, times, results, infra_streak = time.time(), [], [], 0
    for i, q in enumerate(todo, 1):
        if budget_min:
            avg = sum(times) / len(times) if times else 0
            if (time.time() - t_start + avg) / 60 > budget_min:
                print(f"time budget of {budget_min} min reached; {len(todo) - i + 1} left for next run")
                break
        if server_ctl and not server_ctl.healthy():
            if not server_ctl.restart(f"down before {q['id']}"):
                print("model server is down and did not restart: stopping. Re-run to continue.")
                break
        rec = run_question(agent, q, recorder, sampler, static_gpu_mib, gpu_hour_usd)
        if rec["status"] == "error" and server_ctl and not server_ctl.healthy():
            if server_ctl.restart(f"crashed during {q['id']}"):
                print(f"    server restarted, retrying {q['id']}")
                rec = run_question(agent, q, recorder, sampler, static_gpu_mib, gpu_hour_usd)
        append_jsonl(out, rec)
        results.append(rec)
        times.append(rec["e2e_s"])
        if verbose:
            mark = rec["status"].upper()
            err = f" ERROR {rec['error'][:70]}" if rec["error"] else ""
            print(f"[{i}/{len(todo)}] {mark:5} {q['id']:30} {rec['e2e_s']:6.1f}s "
                  f"in={rec['input_tokens']} out={rec['output_tokens']} tools={rec['tools_called']}{err}",
                  flush=True)
        infra_streak = infra_streak + 1 if rec["status"] == "error" else 0
        if infra_streak >= max_infra_failures:
            print(f"{infra_streak} infrastructure errors in a row: stopping. These questions are marked "
                  "'error' and will be run again next time.")
            break
        if sleep:
            time.sleep(sleep)
    return results
