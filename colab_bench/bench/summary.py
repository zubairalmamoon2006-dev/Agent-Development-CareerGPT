"""Turn one model's run folder into summary.json (+ one flat row for comparisons)."""
from __future__ import annotations

import json
from pathlib import Path

from .common import TOOL_COLLECTION, mean, pct, rate, read_jsonl


def memory_split(static: dict, sweep: list[dict], model: dict, n_ctx: int | None) -> tuple[dict, float | None]:
    """(GPU MiB per part, KV bytes per token). From the server log when it has the buffer
    lines; otherwise estimated from the sweep: static memory grows linearly with the context
    size, the slope is the KV cost of a token, and the weights are the size of the file."""
    log = static.get("server_log") or {}
    if (log.get("gpu_mib") or {}).get("model"):
        return {**log["gpu_mib"], "source": "server log"}, log.get("kv_bytes_per_token")
    pts = {r["n_ctx"]: r["static_gpu_mib"] for r in sweep if r.get("static_gpu_mib") and not r.get("error")}
    total = static.get("llm_static_gpu_mib")
    if len(pts) < 2 or not total or not n_ctx:
        return {}, None
    mx, my = sum(pts) / len(pts), sum(pts.values()) / len(pts)
    slope = sum((x - mx) * (y - my) for x, y in pts.items()) / sum((x - mx) ** 2 for x in pts)
    if slope <= 0:
        return {}, None
    kv = round(slope * n_ctx, 1)
    weights = round(min((model.get("file_bytes") or 0) / 2**20, total - kv), 1)
    return {"model": weights, "kv": kv, "compute": round(max(0, total - kv - weights), 1),
            "source": "estimated from the context sweep"}, round(slope * 2**20, 1)


def summarize(model_dir: str | Path, gpu_hour_usd_ref: float = 0.0, out_path: str | Path | None = None) -> dict:
    d = Path(model_dir)
    from .runner import scored_records, status_of
    allq = [q for q in scored_records(d / "questions.jsonl") if not str(q["id"]).startswith("load")]
    # infrastructure errors (server down / hung) say nothing about the model: report them
    # separately and leave them out of every accuracy, latency and token figure
    infra = [q for q in allq if status_of(q) == "error"]
    qs = [q for q in allq if status_of(q) != "error"]
    calls = [c for c in read_jsonl(d / "calls.jsonl") if c.get("phase") == "question"]
    sessions = read_jsonl(d / "sessions.jsonl")
    meta = sessions[-1] if sessions else {}
    n = len(qs)
    by_cat, coverage = {}, {}
    for q in qs:
        c = by_cat.setdefault(q.get("category") or "?", {"n": 0, "passed": 0, "tools_ok": 0})
        c["n"] += 1
        c["passed"] += bool(q.get("passed_strict"))
        c["tools_ok"] += bool(q.get("tools_ok"))
        for col in q.get("collections_expected", []):
            v = coverage.setdefault(col, {"expected": 0, "called_when_expected": 0})
            v["expected"] += 1
            v["called_when_expected"] += col in q.get("collections_called", [])
    multi = [q for q in qs if len(q.get("expected_tools", [])) + len(q.get("expected_any", [])) >= 2]
    with_args = [q for q in qs if q.get("args_ok") is not None]
    # API errors of the attempts that count (latest per question, server was up). Calls of
    # superseded attempts and of a dead server are reported apart, not in the rate.
    errs: dict[str, int] = {}
    for q in qs:
        for k, v in (q.get("api_errors") or {}).items():
            errs[k] = errs.get(k, 0) + v
    n_calls = sum(q.get("llm_calls", 0) for q in qs)
    all_errs: dict[str, int] = {}
    for c in calls:
        if c.get("error"):
            all_errs[c["error"]] = all_errs.get(c["error"], 0) + 1
    other_errs = {k: v - errs.get(k, 0) for k, v in all_errs.items() if v > errs.get(k, 0)}
    q_errs: dict[str, int] = {}
    for q in qs:
        if q.get("error"):
            k = q["error"].split(":")[0]
            q_errs[k] = q_errs.get(k, 0) + 1
    tool_freq: dict[str, int] = {}
    for q in qs:
        for t in q.get("tools_called", []):
            tool_freq[t] = tool_freq.get(t, 0) + 1
    ok_calls = [c for c in calls if not c.get("error")]
    e2e = [q["e2e_s"] for q in qs]
    static = meta.get("static_memory", {})
    ctx_sweep = read_jsonl(d / "context_sweep.jsonl")
    mem_sweep = read_jsonl(d / "ctx_memory_sweep.jsonl")
    split, kv_bpt = memory_split(static, mem_sweep, meta.get("model", {}), meta.get("ctx_per_slot"))
    if kv_bpt:
        for q in qs:
            if not q.get("max_kv_used_mib") and q.get("max_context_tokens"):
                q["max_kv_used_mib"] = round(q["max_context_tokens"] * kv_bpt / 2**20, 1)
        for r in ctx_sweep:
            if not r.get("kv_used_mib") and r.get("context_tokens"):
                r["kv_used_mib"] = round(r["context_tokens"] * kv_bpt / 2**20, 1)
    total_gpu_s = sum(e2e)
    rate_usd = meta.get("gpu_hour_usd", 0.0) or gpu_hour_usd_ref
    s = {
        "model": meta.get("model", {}), "gpu": meta.get("gpu", {}),
        "llama_build": meta.get("llama_build"), "ctx_per_slot": meta.get("ctx_per_slot"),
        "thinking": meta.get("thinking"), "sessions": len(sessions),
        "questions": n, "questions_infra_error": len(infra),
        "infra_error_ids": [q["id"] for q in infra],
        "crashes": read_jsonl(d / "crashes.jsonl"),
        "accuracy": {
            "pass_rate_strict": rate(sum(bool(q.get("passed_strict")) for q in qs), n),
            "pass_rate": rate(sum(bool(q.get("passed")) for q in qs), n),
            "routing_rate": rate(sum(bool(q.get("tools_ok")) for q in qs), n),
            "facts_rate": rate(sum(bool(q.get("terms_ok")) for q in qs), n),
            "args_rate": rate(sum(bool(q.get("args_ok")) for q in with_args), len(with_args)),
            "multi_tool_routing_rate": rate(sum(bool(q.get("tools_ok")) for q in multi), len(multi)),
            "multi_tool_questions": len(multi),
            "by_category": by_cat,
            "collection_recall": {k: {**v, "rate": rate(v["called_when_expected"], v["expected"])}
                                  for k, v in sorted(coverage.items())},
        },
        "tool_reliability": {
            "questions_with_invalid_tool_call": sum(1 for q in qs if q.get("invalid_tool_calls")),
            "invalid_tool_calls": sum(len(q.get("invalid_tool_calls") or []) for q in qs),
            "bad_tool_args_json": sum(q.get("bad_tool_args_json", 0) for q in qs),
            "unknown_tool_names": sum(len(q.get("unknown_tools") or []) for q in qs),
            "tool_errors": sum(q.get("tool_errors", 0) for q in qs),
            "forbidden_tool_used": sum(1 for q in qs if q.get("forbidden_called")),
            "no_tool_called": sum(1 for q in qs if not q.get("tools_called")
                                  and (q.get("expected_tools") or q.get("expected_any"))),
            "empty_answers": sum(1 for q in qs if q.get("empty_answer")),
            "grounding_retries": sum(q.get("grounding_retries", 0) for q in qs),
            "length_cutoffs": sum(q.get("length_cutoffs", 0) for q in qs),
            "mean_tool_calls_per_question": mean([len(q.get("tools_called", [])) for q in qs]),
            "mean_ai_steps": mean([q.get("ai_steps") for q in qs]),
            "tool_frequency": tool_freq,
        },
        "latency": {
            "e2e_mean_s": mean(e2e), "e2e_p50_s": pct(e2e, .5), "e2e_p95_s": pct(e2e, .95),
            "e2e_max_s": max(e2e) if e2e else None,
            "call_latency_p50_s": pct([c["latency_s"] for c in ok_calls], .5),
            "call_latency_p95_s": pct([c["latency_s"] for c in ok_calls], .95),
            "ttft_p50_s": pct([c.get("ttft_s") for c in ok_calls], .5),
            "ttft_p95_s": pct([c.get("ttft_s") for c in ok_calls], .95),
            "prefill_tps_mean": mean([c.get("prompt_tps") for c in ok_calls if (c.get("prompt_n") or 0) > 64]),
            "gen_tps_mean": mean([c.get("gen_tps") for c in ok_calls if (c.get("predicted_n") or 0) > 8]),
            "llm_calls_per_question": rate(n_calls, n),
            "prompt_cache_hit_share": rate(sum(c.get("cache_n") or 0 for c in ok_calls),
                                           sum((c.get("cache_n") or 0) + (c.get("prompt_n") or 0) for c in ok_calls)),
        },
        "tokens": {
            "input_total": sum(q.get("input_tokens", 0) for q in qs),
            "output_total": sum(q.get("output_tokens", 0) for q in qs),
            "input_per_question": mean([q.get("input_tokens") for q in qs]),
            "output_per_question": mean([q.get("output_tokens") for q in qs]),
            "reasoning_chars_per_question": mean([q.get("reasoning_chars") for q in qs]),
            "max_context_tokens": max((q.get("max_context_tokens", 0) for q in qs), default=0),
        },
        "errors": {"api_errors_by_type": errs, "api_calls": n_calls,
                   "api_error_rate": rate(sum(errs.values()), n_calls),
                   "superseded_or_server_down_errors": other_errs,
                   "question_errors_by_type": q_errs},
        "cost": {
            "actual_usd": 0.0, "gpu_hour_usd_used": rate_usd, "gpu_hours": round(total_gpu_s / 3600, 3),
            "usd_per_question": round(mean(e2e) / 3600 * rate_usd, 5) if e2e else None,
            "usd_per_1k_questions": round(mean(e2e) / 3600 * rate_usd * 1000, 2) if e2e else None,
            "usd_per_1m_output_tokens": (round(total_gpu_s / 3600 * rate_usd /
                                               max(1, sum(q.get("output_tokens", 0) for q in qs)) * 1e6, 2)
                                         if qs else None),
        },
        "memory": {
            "static": static, "split_mib": split, "kv_bytes_per_token": kv_bpt,
            "dynamic": {
                "peak_gpu_used_mib": max((q.get("peak_gpu_used_mib", 0) for q in qs), default=0),
                "dynamic_gpu_mib_max": max((q.get("dynamic_gpu_mib", 0) for q in qs), default=0),
                "dynamic_gpu_mib_mean": mean([q.get("dynamic_gpu_mib") for q in qs]),
                "kv_used_mib_max": max((q.get("max_kv_used_mib", 0) for q in qs), default=0),
                "kv_used_mib_mean": mean([q.get("max_kv_used_mib") for q in qs]),
                "kv_reserved_mib": split.get("kv"),
                "server_rss_peak_mib": max((q.get("peak_server_rss_mib", 0) for q in qs), default=0),
                "python_rss_peak_mib": max((q.get("peak_python_rss_mib", 0) for q in qs), default=0),
                "host_used_peak_mib": max((q.get("peak_host_used_mib", 0) for q in qs), default=0),
            },
        },
        "load_test": read_jsonl(d / "load_test.jsonl"),
        "context_sweep": ctx_sweep,
        "ctx_memory_sweep": mem_sweep,
    }
    # A folder shared with you as Viewer (a Drive shortcut) is read-only: write elsewhere then.
    target = Path(out_path) if out_path else d / "summary.json"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    except OSError as e:
        print(f"note: could not write {target} ({e.strerror}); summary kept in memory only")
    return s


def flat_row(s: dict) -> dict:
    m, a, l, t, mem = s["model"], s["accuracy"], s["latency"], s["tokens"], s["memory"]
    st = mem["static"]
    lt = {r["concurrency"]: r for r in s["load_test"] if "rps" in r}
    best = max(lt.values(), key=lambda r: r["rps"] or 0) if lt else {}
    return {
        "model": m.get("label"), "quant": m.get("quant"),
        "total_params_b": round((m.get("total_params") or 0) / 1e9, 2),
        "active_params_b": round((m.get("active_params") or 0) / 1e9, 2),
        "file_gb": round((m.get("file_bytes") or 0) / 1e9, 2), "ctx": s.get("ctx_per_slot"),
        "questions": s["questions"], "infra_errors": s.get("questions_infra_error", 0), "pass_strict": a["pass_rate_strict"], "routing": a["routing_rate"],
        "facts": a["facts_rate"], "args": a["args_rate"], "multi_tool_routing": a["multi_tool_routing_rate"],
        "invalid_tool_calls": s["tool_reliability"]["invalid_tool_calls"],
        "e2e_p50_s": l["e2e_p50_s"], "e2e_p95_s": l["e2e_p95_s"], "ttft_p50_s": l["ttft_p50_s"],
        "prefill_tps": l["prefill_tps_mean"], "gen_tps": l["gen_tps_mean"],
        "in_tok_per_q": t["input_per_question"], "out_tok_per_q": t["output_per_question"],
        "api_error_rate": s["errors"]["api_error_rate"],
        "usd_per_1k_q": s["cost"]["usd_per_1k_questions"],
        "static_llm_gpu_mib": st.get("llm_static_gpu_mib"),
        "weights_mib": mem["split_mib"].get("model"),
        "kv_reserved_mib": mem["split_mib"].get("kv"),
        "memory_split_source": mem["split_mib"].get("source"),
        "dynamic_gpu_mib_max": mem["dynamic"]["dynamic_gpu_mib_max"],
        "kv_used_mib_max": mem["dynamic"]["kv_used_mib_max"],
        "peak_gpu_mib": mem["dynamic"]["peak_gpu_used_mib"],
        "best_rps": best.get("rps"), "best_rps_concurrency": best.get("concurrency"),
    }
