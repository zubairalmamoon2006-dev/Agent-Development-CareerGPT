"""Record every HTTP call the agent makes to the model server.

An httpx transport wrapper sits under the OpenAI client (ChatOpenAI(http_client=...)),
so each model call is timed and its request/response read in full, including the
llama.cpp `timings` block (prompt vs generation speed, cached prompt tokens) that
LangChain does not pass on, and including calls that FAIL (timeouts, HTTP errors),
which would otherwise disappear into a retry or an exception.
"""
from __future__ import annotations

import contextvars
import json
import threading
import time
from pathlib import Path

import httpx

current_qid: contextvars.ContextVar[str] = contextvars.ContextVar("current_qid", default="")
current_phase: contextvars.ContextVar[str] = contextvars.ContextVar("current_phase", default="")

GROUNDING_MARK = "Grounding check failed."


def classify_error(status: int | None, body: str, exc: Exception | None) -> str:
    if exc is not None:
        name = type(exc).__name__
        if "Timeout" in name:
            return "timeout"
        if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError)):
            return "connection"
        return f"exception:{name}"
    if status is None or status < 400:
        return ""
    low = body.lower()
    if status == 400 and ("context" in low and ("exceed" in low or "too long" in low or "size" in low)):
        return "context_overflow"
    if status == 503:
        return "http_503_busy"
    if status >= 500:
        return "http_5xx"
    return f"http_{status}"


class RecordingTransport(httpx.BaseTransport):
    def __init__(self, recorder: "CallRecorder", inner: httpx.BaseTransport | None = None):
        self.recorder, self.inner = recorder, inner or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        t0 = time.time()
        req_body = request.content.decode("utf-8", "replace") if request.content else ""
        try:
            response = self.inner.handle_request(request)
        except Exception as e:
            self.recorder.add(t0, time.time(), request, req_body, None, "", e)
            raise
        raw = response.read()
        t1 = time.time()
        self.recorder.add(t0, t1, request, req_body, response.status_code,
                          raw.decode("utf-8", "replace"), None)
        # hand the already-read body back to the OpenAI client
        return httpx.Response(response.status_code, headers=response.headers, content=raw,
                              request=request, extensions=response.extensions)

    def close(self):
        self.inner.close()


class CallRecorder:
    """Keeps call records in memory and appends them to calls.jsonl."""

    def __init__(self, out_path: str | Path | None = None, kv_bytes_per_token: float | None = None):
        self.out_path = Path(out_path) if out_path else None
        self.kv_bytes_per_token = kv_bytes_per_token
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def client(self, timeout: float = 600.0) -> httpx.Client:
        return httpx.Client(transport=RecordingTransport(self), timeout=timeout)

    def add(self, t0, t1, request, req_body: str, status, body: str, exc):
        rec = parse_call(req_body, status, body, exc)
        rec.update({"ts": round(t0, 3), "latency_s": round(t1 - t0, 3), "qid": current_qid.get(),
                    "phase": current_phase.get(), "path": request.url.path})
        if self.kv_bytes_per_token and rec.get("context_tokens"):
            rec["kv_used_mib"] = round(rec["context_tokens"] * self.kv_bytes_per_token / 2**20, 1)
        with self._lock:
            self.calls.append(rec)
            if self.out_path:
                self.out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

    def for_question(self, qid: str) -> list[dict]:
        with self._lock:
            return [c for c in self.calls if c["qid"] == qid]


def parse_call(req_body: str, status, body: str, exc) -> dict:
    rec: dict = {"status": status, "error": classify_error(status, body, exc)}
    try:
        req = json.loads(req_body) if req_body else {}
    except ValueError:
        req = {}
    msgs = req.get("messages") or []
    rec["n_messages"] = len(msgs)
    rec["request_chars"] = len(req_body)
    rec["n_tools_offered"] = len(req.get("tools") or [])
    rec["grounding_retry"] = any(GROUNDING_MARK in (m.get("content") or "") for m in msgs
                                 if isinstance(m.get("content"), str))
    if exc is not None:
        rec["error_detail"] = f"{type(exc).__name__}: {exc}"[:300]
        return rec
    if rec["error"]:
        rec["error_detail"] = body[:300]
        return rec
    try:
        data = json.loads(body)
    except ValueError:
        rec["error"] = "bad_json_response"
        rec["error_detail"] = body[:300]
        return rec
    usage = data.get("usage") or {}
    rec["prompt_tokens"] = usage.get("prompt_tokens", 0)
    rec["completion_tokens"] = usage.get("completion_tokens", 0)
    rec["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    t = data.get("timings") or {}
    if t:
        rec.update({"prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                    "prompt_ms": t.get("prompt_ms"), "predicted_n": t.get("predicted_n"),
                    "predicted_ms": t.get("predicted_ms"),
                    "prompt_tps": t.get("prompt_per_second"),
                    "gen_tps": t.get("predicted_per_second")})
        # non-streaming: time to first token = prompt processing + one decode step
        rec["ttft_s"] = round(((t.get("prompt_ms") or 0) + (t.get("predicted_per_token_ms") or 0)) / 1000, 3)
        rec["context_tokens"] = (t.get("prompt_n") or 0) + (t.get("cache_n") or 0) + (t.get("predicted_n") or 0)
    else:
        rec["context_tokens"] = rec["prompt_tokens"] + rec["completion_tokens"]
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    rec["finish_reason"] = choice.get("finish_reason")
    calls = msg.get("tool_calls") or []
    rec["tool_calls"] = [c.get("function", {}).get("name") for c in calls]
    bad = 0
    for c in calls:
        try:
            json.loads(c.get("function", {}).get("arguments") or "{}")
        except ValueError:
            bad += 1
    rec["bad_tool_args_json"] = bad
    rec["content_chars"] = len(msg.get("content") or "")
    rec["reasoning_chars"] = len(msg.get("reasoning_content") or "")
    return rec
