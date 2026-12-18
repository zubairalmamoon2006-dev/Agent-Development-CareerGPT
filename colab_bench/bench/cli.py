"""Command line for the Colab benchmark. Run from the repo root:

  python -m colab_bench.bench.cli setup   --model qwen3.8-27b-iq3
  python -m colab_bench.bench.cli run     --model qwen3.8-27b-iq3 --tier smoke
  python -m colab_bench.bench.cli sweep   --model qwen3.8-27b-iq3
  python -m colab_bench.bench.cli load    --model qwen3.8-27b-iq3 --levels 1,2,4
  python -m colab_bench.bench.cli summarize --model qwen3.8-27b-iq3
  python -m colab_bench.bench.cli compare

Results go to --out/<model key>/ (put --out on Google Drive so they survive the session).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

from .common import QUESTIONS_DIR, append_jsonl, read_jsonl
from .models import get_model


def _args():
    ap = argparse.ArgumentParser(prog="colab_bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, need_model=True):
        if need_model:
            p.add_argument("--model", required=True, help="key in colab_bench/bench/models.py")
        p.add_argument("--out", default=os.getenv("BENCH_OUT", "bench_results"),
                       help="results root (a Google Drive folder on Colab)")
        p.add_argument("--llama-dir", default=os.getenv("LLAMA_DIR", "/content/llama.cpp"))
        p.add_argument("--model-dir", default=os.getenv("MODEL_DIR", "/content/models"))
        p.add_argument("--port", type=int, default=0,
                       help="llama-server port (default: a free one; Colab itself uses 8080)")
        p.add_argument("--ctx", type=int, default=0, help="context per slot (default: models.py)")
        p.add_argument("--extra-args", default="", help="extra llama-server arguments, space separated")
        p.add_argument("--base-url", default="",
                       help="use an already running server instead of starting one")
        p.add_argument("--gpu-hour-usd", type=float, default=float(os.getenv("GPU_HOUR_USD", "0")),
                       help="reference GPU price for the cost columns (free tier: 0)")
        p.add_argument("--thinking", default="", choices=["", "on", "off"],
                       help="force the model's thinking on/off (default: the model's own default)")
        p.add_argument("--embed-device", default=os.getenv("EMBED_DEVICE", "cpu"), choices=["cpu", "cuda"])

    p = sub.add_parser("setup", help="install llama.cpp and download the model")
    common(p)
    p = sub.add_parser("run", help="run the question suite")
    common(p)
    p.add_argument("--tier", default="smoke", choices=["smoke", "core", "full"])
    p.add_argument("--shard", default="", help="i/n: every n-th question from i")
    p.add_argument("--ids", default="", help="comma-separated question ids")
    p.add_argument("--category", default="")
    p.add_argument("--budget-min", type=float, default=0, help="stop starting questions after N minutes")
    p.add_argument("--questions", default=str(QUESTIONS_DIR / "suite.jsonl"))
    p.add_argument("--timeout", type=float, default=1800,
                   help="seconds per model call (a dense 31B on a T4 can need 10 min for a long one)")
    p.add_argument("--max-tokens", type=int, default=4096,
                   help="cap on generated tokens per call (stops runaway thinking from filling the context); 0 = none")
    p.add_argument("--interval", type=float, default=0.2, help="memory sample interval (s)")
    p = sub.add_parser("sweep", help="context-length sweep + memory vs -c")
    common(p)
    p.add_argument("--sizes", default="2000,4000,8000,12000,16000,24000,30000")
    p.add_argument("--load-ctx", default="4096,8192,16384,32768",
                   help="-c values to restart at for the static-memory-vs-context table ('' to skip)")
    p = sub.add_parser("load", help="traffic capacity: concurrency sweep")
    common(p)
    p.add_argument("--levels", default="1,2,4,8",
                   help="concurrency levels; per-slot context is --ctx or 8192 (16384 with --agent)")
    p.add_argument("--duration", type=float, default=120, help="seconds per level")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--agent", action="store_true", help="also run whole-agent load (slower)")
    p.add_argument("--agent-questions", type=int, default=8)
    p = sub.add_parser("summarize", help="write summary.json for one model")
    common(p)
    p = sub.add_parser("compare", help="compare every model under --out (tables + charts)")
    common(p, need_model=False)
    return ap.parse_args()


# --------------------------------------------------------------------------- #
def _model_dir(args) -> Path:
    d = Path(args.out) / args.model
    d.mkdir(parents=True, exist_ok=True)
    return d


def _install(args, model):
    from .server import build_number, download_model, install_llama_cpp
    binary = install_llama_cpp(args.llama_dir)
    b = build_number(binary)
    need = model.get("min_llama_build") or 0
    print(f"llama.cpp build: {b if b else 'unknown'} ({binary})")
    if need and b is None:
        print(f"WARNING: could not read the llama.cpp build number; {model['label']} needs >= {need}. "
              "Continuing: if the model fails to load, install a newer LLAMA_CPP_TAG.")
    elif need and b < need and os.getenv("LLAMA_SKIP_VERSION_CHECK", "") != "1":
        raise SystemExit(f"{model['label']} needs llama.cpp build >= {need}, have {b} "
                         "(set LLAMA_SKIP_VERSION_CHECK=1 to try anyway)")
    path = download_model(model, args.model_dir)
    return binary, b, path


def _warm_retrieval():
    """Load Chroma + the BGE embedder and touch every collection once, so their memory
    is counted before the LLM loads and the first question is not slowed by it."""
    from careergpt.store import search, search_resumes
    from careergpt.tools import search_internship_companies, search_placement_companies
    for key in ("blogs", "booklets", "policies"):
        search(key, "internship eligibility")
    search_resumes("data science projects")
    search_internship_companies.invoke({"query": "analytics internship"})
    search_placement_companies.invoke({"query": "software engineer"})


def _start_server(args, model, binary, path, d: Path, parallel: int = 1, ctx: int = 0, tag: str = "run"):
    from .server import LlamaServer, free_port
    if not args.port:
        args.port = free_port()
    n = len(list(d.glob("server-*.log")))
    srv = LlamaServer(binary, path, model, port=args.port, ctx_per_slot=ctx or args.ctx or model["ctx"],
                      parallel=parallel, log_path=d / f"server-{n:02d}-{tag}.log",
                      extra_args=args.extra_args.split() if args.extra_args else None)
    print("starting:", " ".join(srv.command()))
    load_s = srv.start()
    print(f"server ready in {load_s}s")
    return srv


def _start_fitting(args, model, binary, path, d: Path, tag: str = "run"):
    """--ctx N: start with N. --ctx 0: try the model's ctx_candidates, largest first, and
    keep the first that loads (a context that does not fit makes llama-server exit)."""
    cands = [args.ctx] if args.ctx else model.get("ctx_candidates") or [model["ctx"]]
    last = None
    for c in cands:
        try:
            srv = _start_server(args, model, binary, path, d, ctx=c, tag=f"{tag}-ctx{c}")
            args.ctx = c
            return srv
        except Exception as e:
            from .server import PortInUse
            if isinstance(e, PortInUse):
                raise  # not a memory problem: smaller contexts would fail the same way
            last = e
            print(f"ctx {c} did not load ({str(e).splitlines()[0][:160]}); trying a smaller one")
            time.sleep(3)
    raise RuntimeError(f"no context size in {cands} loaded: {last}")


def _thinking(args) -> str:
    return {"on": "1", "off": "0"}.get(args.thinking, "")


class ServerCtl:
    """Lets the runner check the server and restart it after a crash. Each crash is saved:
    the server's exit code and last log lines go to crashes.jsonl and server_crash_<n>.log."""

    def __init__(self, args, model, binary, path, d: Path, srv, sampler=None, max_restarts: int = 3):
        self.args, self.model, self.binary, self.path, self.d = args, model, binary, path, d
        self.srv, self.sampler, self.restarts, self.max_restarts = srv, sampler, 0, max_restarts

    def healthy(self) -> bool:
        if time.time() - getattr(self, "_synced", 0) > 120:  # keep the Drive copy of the log fresh
            self.srv.sync_log()
            self._synced = time.time()
        return self.srv.healthy()

    def restart(self, reason: str) -> bool:
        from .server import tail
        status = self.srv.exit_status()
        code = status.get("exit_code")
        self.srv.sync_log()
        n = len(list(self.d.glob("server_crash_*.log")))
        crash_log = self.d / f"server_crash_{n:02d}.log"
        crash_log.write_text(tail(self.srv.log_path, 200), encoding="utf-8")
        append_jsonl(self.d / "crashes.jsonl", {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason,
                                                **status, "server_log": str(self.srv.log_dest),
                                                "crash_log": crash_log.name})
        print(f"!! model server not healthy ({reason}: {status['status']}, exit code {code}); last log lines saved to {crash_log}")
        print(tail(self.srv.log_path, 15))
        self.srv.stop()
        if self.restarts >= self.max_restarts:
            print(f"!! already restarted {self.restarts} times: giving up")
            return False
        self.restarts += 1
        time.sleep(5)
        try:
            self.srv = _start_server(self.args, self.model, self.binary, self.path, self.d,
                                     ctx=self.args.ctx, tag=f"restart{self.restarts}")
        except Exception as e:
            print(f"!! restart failed: {str(e)[-300:]}")
            return False
        if self.sampler:
            self.sampler.server_pid = self.srv.pid
        return True


def cmd_setup(args):
    model = get_model(args.model)
    binary, b, path = _install(args, model)
    print(json.dumps({"llama_server": str(binary), "build": b, "model_path": str(path),
                      "size_gb": round(path.stat().st_size / 1e9, 2)}, indent=2))


def cmd_run(args):
    from .memory import GPU, MemorySampler, snapshot
    from .recorder import CallRecorder, current_phase, current_qid
    from .runner import build_bench_agent, load_suite, run_suite
    from .summary import summarize

    os.environ["EMBED_DEVICE"] = args.embed_device
    model = get_model(args.model)
    d = _model_dir(args)
    questions = load_suite(args.questions, args.tier, args.shard,
                           [i for i in args.ids.split(",") if i] or None, args.category)
    gpu = GPU()
    mem = {"baseline": snapshot(gpu)}
    t = time.time()
    _warm_retrieval()
    mem["retrieval_warm_s"] = round(time.time() - t, 1)
    mem["after_embedder"] = snapshot(gpu)

    srv, binary, b, path, ctl = None, None, None, None, None
    if args.base_url:
        base_url, kv_bpt, log_info, load_s = args.base_url, None, {}, None
    else:
        binary, b, path = _install(args, model)
        srv = _start_fitting(args, model, binary, path, d)
        base_url, load_s = srv.base_url, srv.load_seconds
        time.sleep(2)
        log_info = srv.log_info()
        kv_bpt = log_info.get("kv_bytes_per_token")
    mem["after_llm"] = snapshot(gpu, srv.pid if srv else None)
    static = {
        "baseline_gpu_mib": mem["baseline"]["gpu_used_mib"],
        "embedder_gpu_mib": round(mem["after_embedder"]["gpu_used_mib"] - mem["baseline"]["gpu_used_mib"], 1),
        "llm_static_gpu_mib": round(mem["after_llm"]["gpu_used_mib"] - mem["after_embedder"]["gpu_used_mib"], 1),
        "total_static_gpu_mib": mem["after_llm"]["gpu_used_mib"],
        "server_process_gpu_mib": mem["after_llm"]["server_gpu_mib"],
        "server_rss_mib_after_load": mem["after_llm"]["server_rss_mib"],
        "python_rss_mib_after_embedder": mem["after_embedder"]["python_rss_mib"],
        "host_used_mib_after_load": mem["after_llm"]["host_used_mib"],
        "load_seconds": load_s, "retrieval_warm_s": mem["retrieval_warm_s"],
        "server_log": log_info,
    }
    session = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "cmd": "run", "tier": args.tier,
               "shard": args.shard, "model": model, "gpu": gpu.info(), "llama_build": b,
               "ctx_per_slot": args.ctx or model["ctx"], "thinking": args.thinking or "model default",
               "embed_device": args.embed_device, "gpu_hour_usd": args.gpu_hour_usd,
               "max_tokens_per_call": args.max_tokens, "server_command": srv.command() if srv else None,
               "python": platform.python_version(), "static_memory": static, "snapshots": mem,
               "n_questions_selected": len(questions)}
    append_jsonl(d / "sessions.jsonl", session)
    print(json.dumps(static, indent=2, default=str))

    recorder = CallRecorder(d / "calls.jsonl", kv_bpt)
    sampler = MemorySampler(d / "memory.csv", gpu, args.interval, srv.pid if srv else None).start()
    try:
        agent = build_bench_agent(base_url, model["key"], recorder, args.timeout, _thinking(args),
                                  args.max_tokens or None)
        # one warm-up call (CUDA kernels, prompt cache of the system prompt); logged as phase "warmup"
        tq, tp = current_qid.set("_warmup"), current_phase.set("warmup")
        try:
            agent.invoke({"messages": [{"role": "user", "content": "Hi"}]},
                         {"configurable": {"thread_id": "warmup"}, "recursion_limit": 10})
        except Exception as e:
            print(f"warm-up failed: {e}")
        current_qid.reset(tq)
        current_phase.reset(tp)
        ctl = ServerCtl(args, model, binary, path, d, srv, sampler) if srv else None
        run_suite(agent, questions, d, recorder, sampler, static["total_static_gpu_mib"],
                  args.gpu_hour_usd, args.budget_min, server_ctl=ctl)
    finally:
        sampler.stop()
        if srv:
            (ctl.srv if ctl else srv).stop()
    s = summarize(d)
    print(json.dumps({k: s[k] for k in ("questions", "accuracy", "latency", "tokens")}, indent=1,
                     default=str)[:3000])


def cmd_sweep(args):
    from .loadtest import context_sweep
    from .memory import GPU, MemorySampler, snapshot
    model = get_model(args.model)
    d = _model_dir(args)
    binary, b, path = _install(args, model)
    gpu = GPU()
    for c in [int(x) for x in args.load_ctx.split(",") if x.strip()]:
        before = snapshot(gpu)
        try:
            srv = _start_server(args, model, binary, path, d, ctx=c, tag=f"ctx{c}")
        except Exception as e:
            append_jsonl(d / "ctx_memory_sweep.jsonl", {"n_ctx": c, "error": str(e)[-500:]})
            print(f"-c {c}: failed to start ({str(e)[-200:]})")
            continue
        time.sleep(2)
        after = snapshot(gpu, srv.pid)
        info = srv.log_info()
        rec = {"n_ctx": c, "static_gpu_mib": round(after["gpu_used_mib"] - before["gpu_used_mib"], 1),
               "load_seconds": srv.load_seconds, "gpu_mib": info.get("gpu_mib"),
               "host_mib": info.get("host_mib"), "kv_bytes_per_token": info.get("kv_bytes_per_token"),
               "server_rss_mib": after["server_rss_mib"]}
        append_jsonl(d / "ctx_memory_sweep.jsonl", rec)
        print(f"-c {c}: static {rec['static_gpu_mib']} MiB, buffers {info.get('gpu_mib')}")
        srv.stop()
        time.sleep(3)
    srv = _start_fitting(args, model, binary, path, d, tag="sweep")
    ctx = args.ctx
    sizes = [s for s in (int(x) for x in args.sizes.split(",")) if s <= ctx - 256]
    sampler = MemorySampler(d / "memory.csv", gpu, 0.1, srv.pid).start()
    try:
        for rec in context_sweep(srv.base_url, sizes, srv.log_info().get("kv_bytes_per_token"), sampler):
            append_jsonl(d / "context_sweep.jsonl", {"n_ctx": ctx, **rec})
    finally:
        sampler.stop()
        srv.stop()


def cmd_load(args):
    from .loadtest import agent_load, run_level
    from .memory import GPU, MemorySampler, snapshot
    from .recorder import CallRecorder
    from .runner import build_bench_agent, load_suite
    model = get_model(args.model)
    d = _model_dir(args)
    binary, b, path = _install(args, model)
    suite = load_suite(tier="core")
    texts = [q["query"] for q in suite]
    gpu = GPU()
    for n in [int(x) for x in args.levels.split(",")]:
        before = snapshot(gpu)
        try:
            srv = _start_server(args, model, binary, path, d, parallel=n,
                                ctx=args.ctx or (16384 if args.agent else 8192), tag=f"load{n}")
        except Exception as e:
            append_jsonl(d / "load_test.jsonl", {"concurrency": n, "error": f"server did not start: {str(e)[-300:]}"})
            print(f"concurrency {n}: server did not start (likely out of GPU memory)")
            break
        static = round(snapshot(gpu, srv.pid)["gpu_used_mib"] - before["gpu_used_mib"], 1)
        sampler = MemorySampler(d / "memory.csv", gpu, 0.2, srv.pid).start()
        try:
            r = run_level(srv.base_url, texts, n, args.duration, args.max_tokens, sampler)
            r.update({"mode": "first_call", "static_gpu_mib": static,
                      "ctx_per_slot": args.ctx or (16384 if args.agent else 8192)})
            append_jsonl(d / "load_test.jsonl", r)
            print(f"concurrency {n}: {r['rps']} req/s, {r['output_tps']} out tok/s, "
                  f"p50 {r['p50_latency_s']}s p95 {r['p95_latency_s']}s, errors {r['error_rate']}")
            if args.agent:
                rec = CallRecorder(d / "calls_load.jsonl", srv.log_info().get("kv_bytes_per_token"))
                ra = agent_load(lambda: build_bench_agent(srv.base_url, model["key"], rec),
                                suite, n, rec, args.agent_questions, sampler)
                ra.update({"mode": "agent"})
                append_jsonl(d / "load_test.jsonl", ra)
                print(f"  agent: {ra['questions_per_min']} questions/min, p50 {ra['p50_e2e_s']}s")
        finally:
            sampler.stop()
            srv.stop()
            time.sleep(3)


def cmd_summarize(args):
    from .summary import summarize
    s = summarize(_model_dir(args), args.gpu_hour_usd)
    print(json.dumps(s, indent=1, default=str)[:6000])


def cmd_compare(args):
    from .analyze import compare
    compare(Path(args.out), gpu_hour_usd=args.gpu_hour_usd)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    args = _args()
    {"setup": cmd_setup, "run": cmd_run, "sweep": cmd_sweep, "load": cmd_load,
     "summarize": cmd_summarize, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
