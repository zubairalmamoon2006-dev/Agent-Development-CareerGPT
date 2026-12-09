"""Trace backend: drop-in replacement for `python server.py` that logs every
tool call, the exact chunks retrieved, and the whole query lifecycle to JSONL.

Nothing inside the agent is modified — three seams are patched from outside,
then the normal FastAPI server starts:

  careergpt.store.get_collection    -> proxy intercepts col.query()   (chunks)
  careergpt.middleware._append_log  -> taps tool status/error/latency + grounding fixes
  careergpt.agent.build_agent       -> wraps the compiled graph        (query lifecycle)

Usage:
  python trace_server.py                 # backend with tracing (port 8000)
  python trace_server.py --port 8009     # different port
  python trace_server.py --no-console    # file logging only
  python trace_server.py --query "..."   # one traced query, no server

Output: logs/trace/trace-YYYYMMDD.jsonl (append, one JSON event per line, gitignored)
Events: trace_start, query_start, step, tool_call, retrieval, grounding_fix,
        answer, query_error, query_end
Every text field is roll-number-scrubbed; resume text is never logged (length only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from careergpt import agent as agent_mod          # noqa: E402
from careergpt import config                      # noqa: E402
from careergpt import middleware as mw            # noqa: E402
from careergpt import store as store_mod          # noqa: E402
from careergpt.middleware import _message_text, answer_sources, current_turn, scrub_roll_numbers

scrub = scrub_roll_numbers

# --------------------------------------------------------------------------- #
# state
# --------------------------------------------------------------------------- #
_QUERIES: dict[str, dict] = {}          # qid -> {t0, session, stats}
_active: ContextVar[str | None] = ContextVar("trace_query", default=None)
_tracer: "Tracer | None" = None

_orig_get_collection = store_mod.get_collection
_orig_append_log = mw._append_log
_orig_build_agent = agent_mod.build_agent


def _stats(qid: str | None) -> dict | None:
    entry = _QUERIES.get(qid) if qid else None
    return entry["stats"] if entry else None


def _scrub_args(args: dict) -> dict:
    return {k: (scrub(v) if isinstance(v, str) else v) for k, v in (args or {}).items()}


# --------------------------------------------------------------------------- #
# tracer
# --------------------------------------------------------------------------- #
class Tracer:
    def __init__(self, path: Path, console: bool = True):
        self.path = path
        self.console = console
        self.count = 0
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def emit(self, event: str, **fields) -> None:
        """Never raises: a tracing bug must not break the agent."""
        try:
            rec: dict = {"ts": round(time.time(), 3), "event": event}
            rec.update(fields)          # payload's own ts wins when present
            line = json.dumps(rec, ensure_ascii=False, default=str)
            with self._lock:
                self._fh.write(line + "\n")
                self._fh.flush()
                self.count += 1
            if self.console:
                print(_pretty(rec), flush=True)
        except Exception as e:
            print(f"[trace] dropped {event}: {type(e).__name__}: {e}", file=sys.stderr)

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def _pretty(r: dict) -> str:
    t = datetime.fromtimestamp(r["ts"]).strftime("%H:%M:%S.%f")[:-3]
    e = r.get("event")
    if e == "trace_start":
        return f"[{t}] trace start -> {r.get('log_file')}"
    if e == "query_start":
        return (f"[{t}] QUERY {r.get('query_id')} sess={str(r.get('session_id'))[:8]} "
                f"resume={r.get('resume_chars')} {str(r.get('message'))[:70]!r}")
    if e == "step":
        names = ", ".join(tc.get("name", "?") for tc in r.get("tool_calls", []))
        return f"[{t}]   think -> {names}"
    if e == "tool_call":
        st = r.get("status")
        tag = "ok" if st == "success" else f"FAIL({st})"
        args = json.dumps(r.get("args") or {}, ensure_ascii=False)
        return f"[{t}]   tool {r.get('tool')} {args[:70]} {tag} {r.get('latency_s')}s"
    if e == "retrieval":
        ch = r.get("chunks") or []
        top = f"top={ch[0]['similarity']} src={ch[0]['source']}" if ch else "NO HITS"
        return (f"[{t}]   retrieve {r.get('collection')} "
                f"q={str(r.get('query'))[:50]!r} -> {len(ch)} chunks ({top})")
    if e == "grounding_fix":
        return f"[{t}]   GROUNDING nudge sources={r.get('sources')}"
    if e == "answer":
        return f"[{t}] answer {str(r.get('text'))[:70]!r} sources={r.get('sources')}"
    if e == "query_end":
        err = f" ERROR={r.get('error')}" if r.get("error") else ""
        return (f"[{t}] done {r.get('duration_s')}s steps={r.get('n_steps')} "
                f"tools={r.get('n_tool_calls')} retrievals={r.get('n_retrievals')} "
                f"chunks={r.get('n_chunks')}{err}")
    if e == "query_error":
        return f"[{t}] QUERY ERROR {r.get('error')}"
    return f"[{t}] {e} {json.dumps(r, ensure_ascii=False, default=str)[:120]}"


# --------------------------------------------------------------------------- #
# tap 1: every Chroma query -> the exact chunks the model saw
# --------------------------------------------------------------------------- #
class _TracedCollection:
    """Transparent proxy: only col.query() is observed, everything else passes through."""

    __slots__ = ("_inner", "_key")

    def __init__(self, inner, key: str):
        self._inner = inner
        self._key = key

    def query(self, *args, **kwargs):
        t0 = time.perf_counter()
        res = self._inner.query(*args, **kwargs)
        try:
            _trace_retrieval(self._key, kwargs, res, time.perf_counter() - t0)
        except Exception as e:
            print(f"[trace] retrieval log failed: {e}", file=sys.stderr)
        return res

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _trace_retrieval(key: str, kwargs: dict, res: dict, dt: float) -> None:
    qid = _active.get()
    qtexts = kwargs.get("query_texts") or []
    query = qtexts[0] if qtexts else ""
    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    chunks = []
    # Same enumerate/skip-empty logic as store.search, so ranks match the [i]
    # labels the model sees in its context.
    for i, (cid, d, m, dist) in enumerate(zip(ids, docs, metas, dists), 1):
        if not d:
            continue
        m = m or {}
        chunks.append({
            "rank": i,
            "id": cid,
            "source": m.get("source", "unknown"),
            "similarity": round(1 - float(dist), 4),
            "text": scrub(d),
            "meta": {k: (scrub(v) if isinstance(v, str) else v) for k, v in m.items()},
        })

    st = _stats(qid)
    if st:
        st["n_retrievals"] += 1
        st["n_chunks"] += len(chunks)
    _tracer.emit(
        "retrieval", query_id=qid, collection=key, query=scrub(str(query)),
        requested=kwargs.get("n_results"), where=kwargs.get("where"),
        latency_s=round(dt, 3), chunks=chunks,
    )


# --------------------------------------------------------------------------- #
# tap 2: the existing middleware log -> status, error, latency, grounding fixes
# --------------------------------------------------------------------------- #
def _tap_append_log(payload: dict) -> None:
    _orig_append_log(payload)                       # keep logs/tool_calls.jsonl identical
    try:
        ev = payload.get("event", "log")
        qid = _active.get()
        rec = {k: v for k, v in payload.items() if k != "event"}
        if ev == "tool_call":
            rec["args"] = _scrub_args(rec.get("args") or {})
            st = _stats(qid)
            if st:
                st["n_tool_calls"] += 1
        rec["query_id"] = qid
        _tracer.emit(ev, **rec)
    except Exception as e:
        print(f"[trace] middleware tap failed: {e}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# tap 3: query lifecycle around the compiled graph
# --------------------------------------------------------------------------- #
def _traced_build_agent(*args, **kwargs):
    return TracedGraph(_orig_build_agent(*args, **kwargs))


class TracedGraph:
    """Delegates everything to the real graph; observes stream()/invoke()."""

    def __init__(self, graph):
        self._g = graph

    def __getattr__(self, name):
        return getattr(self._g, name)

    def stream(self, *args, **kwargs):
        return _traced_stream(self._g, *args, **kwargs)

    def invoke(self, payload=None, config=None, **kwargs):
        qid, entry = _begin(payload, config)
        msgs, answer, err, result = [], None, None, None
        tok = _active.set(qid)
        try:
            result = self._g.invoke(payload, config, **kwargs)
        except BaseException as e:
            err = f"{type(e).__name__}: {e}"
            _tracer.emit("query_error", query_id=qid, error=err[:500])
            _end(qid, entry, None, msgs, err)
            raise
        finally:
            _active.reset(tok)
        if isinstance(result, dict):
            msgs = result.get("messages") or []
        elif isinstance(result, list):
            msgs = result
        ai = [m for m in msgs
              if getattr(m, "type", "") == "ai" and not getattr(m, "tool_calls", None)]
        if ai:
            answer = _message_text(ai[-1]).strip() or None
        _end(qid, entry, answer, msgs, None)
        return result


def _begin(payload, config) -> tuple[str, dict]:
    qid = f"q_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    msg, resume_chars = "", 0
    if isinstance(payload, dict):
        resume_chars = len(payload.get("uploaded_resume_text") or "")
        msg_list = payload.get("messages") or []
    elif isinstance(payload, list):
        msg_list = payload
    else:
        msg_list = []
    if msg_list:
        last = msg_list[-1]
        msg = (str(last.get("content") or "") if isinstance(last, dict)
               else _message_text(last))
    session = None
    if isinstance(config, dict):
        session = (config.get("configurable") or {}).get("thread_id")
    entry = {"t0": time.time(), "session": session,
             "stats": {"n_steps": 0, "n_tool_calls": 0,
                       "n_retrievals": 0, "n_chunks": 0}}
    _QUERIES[qid] = entry
    _tracer.emit("query_start", query_id=qid, session_id=session,
                 message=scrub(msg), resume_chars=resume_chars)
    return qid, entry


def _end(qid: str, entry: dict, answer: str | None, msgs: list, err: str | None) -> None:
    try:
        if answer:
            _tracer.emit("answer", query_id=qid, text=scrub(answer),
                         sources=sorted(answer_sources(msgs, answer)))
    except Exception:
        pass
    try:
        _tracer.emit("query_end", query_id=qid, session_id=entry["session"],
                     duration_s=round(time.time() - entry["t0"], 3),
                     answer_chars=len(answer or ""), error=err, **entry["stats"])
    finally:
        _QUERIES.pop(qid, None)


def _traced_stream(graph, payload=None, config=None, **kwargs):
    qid, entry = _begin(payload, config)
    stats = entry["stats"]
    msgs, seen, emitted = [], 0, set()
    answer, err = None, None
    inner = graph.stream(payload, config, **kwargs)
    try:
        while True:
            # Bind the query only while the graph advances: tool calls and
            # Chroma queries happen inside next(), on this very call stack.
            tok = _active.set(qid)
            try:
                state = next(inner)
            except StopIteration:
                break                       # normal end (PEP 479: never leak it)
            finally:
                _active.reset(tok)
            if isinstance(state, dict) and "messages" in state:
                msgs = state["messages"]
                if seen == 0:  # skip earlier turns' history: only this turn's messages
                    seen = len(msgs) - len(current_turn(msgs))
                for m in msgs[seen:]:
                    if id(m) in emitted:
                        continue
                    emitted.add(id(m))
                    if getattr(m, "type", "") != "ai":
                        continue
                    tcs = getattr(m, "tool_calls", None) or []
                    text = _message_text(m).strip()
                    if tcs:
                        stats["n_steps"] += 1
                        _tracer.emit(
                            "step", query_id=qid, step=stats["n_steps"],
                            tool_calls=[{"name": tc.get("name"),
                                         "args": _scrub_args(tc.get("args") or {})}
                                        for tc in tcs],
                            content=scrub(text[:300]) if text else None,
                        )
                    elif text:
                        answer = text          # final answer (post-grounding rewrite)
                seen = len(msgs)
            yield state
    except GeneratorExit:
        err = "client disconnected"
        raise
    except BaseException as e:
        err = f"{type(e).__name__}: {e}"
        _tracer.emit("query_error", query_id=qid, error=err[:500])
        raise
    finally:
        _end(qid, entry, answer, msgs, err)


# --------------------------------------------------------------------------- #
def install(tracer: Tracer) -> None:
    global _tracer
    _tracer = tracer
    store_mod.get_collection = lambda key: _TracedCollection(_orig_get_collection(key), key)
    mw._append_log = _tap_append_log
    agent_mod.build_agent = _traced_build_agent


def main() -> None:
    ap = argparse.ArgumentParser(
        description="CareerGPT backend with full query tracing (JSONL).",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-console", action="store_true", help="log to file only")
    ap.add_argument("-q", "--query", help="run one traced query and exit (no server)")
    args = ap.parse_args()

    log_dir = Path(config.TOOL_LOG_PATH).parent / "trace"
    tracer = Tracer(log_dir / f"trace-{datetime.now():%Y%m%d}.jsonl",
                    console=not args.no_console)
    install(tracer)
    tracer.emit("trace_start", pid=os.getpid(),
                mode="query" if args.query else "server",
                model=config.GEMINI_MODEL, embed_model=config.EMBED_MODEL,
                top_k=config.TOP_K, chroma_dir=config.CHROMA_DIR,
                log_file=str(tracer.path))

    if args.query:
        agent = agent_mod.build_agent()
        cfg = {"configurable": {"thread_id": f"q-{uuid.uuid4().hex[:8]}"}}
        payload = {"messages": [{"role": "user", "content": args.query}]}
        msgs: list = []
        try:
            for state in agent.stream(payload, cfg, stream_mode="values"):
                if isinstance(state, dict):
                    msgs = state.get("messages") or msgs
        except Exception as e:
            print(f"(error: {type(e).__name__}: {e})", file=sys.stderr)
        ai = [m for m in msgs
              if getattr(m, "type", "") == "ai" and not getattr(m, "tool_calls", None)]
        if ai:
            print("\ncareergpt>", _message_text(ai[-1]))
        print(f"\n[trace] {tracer.count} events -> {tracer.path}")
        tracer.close()
        return

    print("CareerGPT trace backend")
    print(f"  trace log : {tracer.path}")
    print(f"  tool log  : {config.TOOL_LOG_PATH} (unchanged)")
    print(f"  model     : {config.GEMINI_MODEL}  top_k={config.TOP_K}  "
          f"embed={config.EMBED_MODEL}")
    print(f"  listening : http://{args.host}:{args.port}")
    import server                                    # noqa: E402  (after install())
    import uvicorn
    try:
        uvicorn.run(server.app, host=args.host, port=args.port)
    finally:
        print(f"\n[trace] {tracer.count} events -> {tracer.path}")
        tracer.close()


if __name__ == "__main__":
    main()
