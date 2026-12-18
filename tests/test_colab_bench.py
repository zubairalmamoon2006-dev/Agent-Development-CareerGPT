"""colab_bench: recorder, runner, load test and summary against a MOCK
OpenAI-compatible server (no GPU, no model, no Gemini)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from colab_bench.bench import loadtest, runner, server, summary
from colab_bench.bench.recorder import CallRecorder, classify_error, parse_call

SERVER_LOG = """
print_info: file type   = IQ3_XXS - 3.0625 bpw
print_info: model params     = 27.32 B
load_tensors: offloaded 65/65 layers to GPU
load_tensors:        CUDA0 model buffer size = 10240.50 MiB
load_tensors:   CPU_Mapped model buffer size =   515.00 MiB
llama_context: n_ctx         = 16384
llama_context: flash_attn    = auto
llama_kv_cache:      CUDA0 KV buffer size =  1024.00 MiB
llama_context:      CUDA0 compute buffer size =   600.00 MiB
llama_context:  CUDA_Host compute buffer size =    40.00 MiB
"""


def test_parse_server_log():
    info = server.parse_server_log(SERVER_LOG)
    assert info["gpu_mib"] == {"model": 10240.5, "kv": 1024.0, "compute": 600.0}
    assert info["host_mib"]["model"] == 515.0
    assert info["params_reported"] == pytest.approx(27.32e9)
    assert info["n_ctx"] == 16384
    assert info["layers_on_gpu"] == "65/65"
    assert info["kv_bytes_per_token"] == 1024 * 2**20 / 16384


def test_prometheus():
    m = server.parse_prometheus("# HELP x\nllamacpp:prompt_tokens_total 12\nllamacpp:requests_processing 1\n")
    assert m == {"llamacpp:prompt_tokens_total": 12.0, "llamacpp:requests_processing": 1.0}


def test_classify_error():
    assert classify_error(400, '{"error":{"message":"the request exceeds the available context size"}}', None) == "context_overflow"
    assert classify_error(500, "boom", None) == "http_5xx"
    assert classify_error(503, "loading", None) == "http_503_busy"
    assert classify_error(200, "", None) == ""


# --------------------------------------------------------------------------- #
# mock llama-server: tool call first, then an answer citing the source label
# --------------------------------------------------------------------------- #
TIMINGS = {"cache_n": 100, "prompt_n": 900, "prompt_ms": 450.0, "prompt_per_token_ms": 0.5,
           "prompt_per_second": 2000.0, "predicted_n": 40, "predicted_ms": 800.0,
           "predicted_per_token_ms": 20.0, "predicted_per_second": 50.0}


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._send(200, {"status": "ok"})
        return self._send(200, {})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._send(200, {"tokens": list(range(len(req["content"]) // 4))})
        msgs = req["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        if "OVERFLOW" in user:
            return self._send(400, {"error": {"message": "the request exceeds the available context size"}})
        usage = {"prompt_tokens": 1000, "completion_tokens": 40, "total_tokens": 1040,
                 "prompt_tokens_details": {"cached_tokens": 100}}
        if req.get("tools") and msgs[-1]["role"] == "user" and "Grounding" not in str(msgs[-1]["content"]):
            msg = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {
                    "name": "search_career_booklets", "arguments": json.dumps({"query": "consulting prep"})}},
                {"id": "c2", "type": "function", "function": {
                    "name": "search_institute_policies", "arguments": "{bad json"}}]}
            finish = "tool_calls"
        else:
            msg = {"role": "assistant", "content": "Practise case interviews (source=Placement Blue Book).",
                   "reasoning_content": "thinking..."}
            finish = "stop"
        self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "mock",
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                         "usage": usage, "timings": TIMINGS})


@pytest.fixture()
def mock_url():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture()
def fake_search(monkeypatch):
    from careergpt import tools
    monkeypatch.setattr(tools, "search", lambda key, q, **kw:
                        f"[1] source=Placement Blue Book similarity=0.80\nCase interviews: practise guesstimates.")


def test_parse_call_reads_timings_and_tool_calls():
    body = json.dumps({"choices": [{"message": {"tool_calls": [
        {"function": {"name": "a", "arguments": "{}"}}, {"function": {"name": "b", "arguments": "{x"}}]},
        "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        "timings": TIMINGS})
    rec = parse_call('{"messages": []}', 200, body, None)
    assert rec["tool_calls"] == ["a", "b"] and rec["bad_tool_args_json"] == 1
    assert rec["context_tokens"] == 900 + 100 + 40
    assert rec["ttft_s"] == pytest.approx(0.47)


def test_runner_end_to_end(mock_url, fake_search, tmp_path):
    rec = CallRecorder(tmp_path / "calls.jsonl", kv_bytes_per_token=65536)
    agent = runner.build_bench_agent(mock_url, "mock", rec, timeout=30)
    qs = [{"id": "t1", "category": "prep", "query": "How do I prepare for consulting interviews?",
           "expected_tools": ["search_career_booklets"], "must_mention": ["case"],
           "expected_args": {"search_career_booklets": {"query_contains": "consulting"}}},
          {"id": "t2", "category": "prep", "query": "OVERFLOW please",
           "expected_tools": ["search_career_booklets"], "must_mention": []}]
    out = runner.run_suite(agent, qs, tmp_path, rec, verbose=False)
    r1, r2 = out
    assert r1["tools_called"] == ["search_career_booklets"]       # the malformed call is not run
    assert r1["invalid_tool_calls"] and r1["invalid_tool_calls"][0]["name"] == "search_institute_policies"
    assert r1["bad_tool_args_json"] == 1
    assert r1["passed"] and r1["args_ok"] is True
    assert r1["llm_calls"] >= 2 and r1["input_tokens"] >= 2000 and r1["output_tokens"] >= 80
    assert r1["max_kv_used_mib"] == pytest.approx(1040 * 65536 / 2**20, 0.01)
    assert r1["collections_called"] == ["booklets"]
    assert r2["error"] and not r2["passed"]
    assert set(r2["api_errors"]) == {"context_overflow"}   # retried by ModelRetryMiddleware
    assert r2["error"].startswith("APIError: context_overflow")
    # resume: a second run skips both
    assert runner.run_suite(agent, qs, tmp_path, rec, verbose=False) == []
    calls = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert {c["qid"] for c in calls} == {"t1", "t2"}
    s = summary.summarize(tmp_path)
    assert s["questions"] == 2
    assert s["accuracy"]["routing_rate"] == 0.5
    assert s["errors"]["api_errors_by_type"]["context_overflow"] >= 1
    assert s["tool_reliability"]["invalid_tool_calls"] == 1


def test_load_level(mock_url, fake_search):
    r = loadtest.run_level(mock_url, ["q1", "q2"], concurrency=2, duration=1.0, max_tokens=16)
    # a mock on Windows can drop a connection under a tight loop: allow a few errors
    assert r["ok"] >= 2 and r["error_rate"] < 0.2 and r["rps"] > 0
    assert r["p50_ttft_s"] == pytest.approx(0.47)


def test_context_sweep(mock_url):
    out = loadtest.context_sweep(mock_url, [500, 1000], kv_bytes_per_token=1000.0)
    assert len(out) == 2 and all(not r["error"] for r in out)


def test_check_args_alternatives():
    q = {"expected_args": {"search_placement_blogs": [{"query_contains": "2024-25"}, {"year": "2024-25"}]}}
    calls = [{"name": "search_placement_blogs", "args": {"query": "quant", "year": "2024-25"}}]
    assert runner.check_args(q, calls)["args_ok"] is True
    assert runner.check_args(q, [{"name": "search_placement_blogs", "args": {"query": "quant"}}])["args_ok"] is False


def test_suite_file_is_valid():
    qs = runner.load_suite(tier="full")
    smoke = runner.load_suite(tier="smoke")
    assert len(qs) >= 250 and 8 <= len(smoke) <= 15
    assert {q["id"] for q in smoke} <= {q["id"] for q in qs}
    half = runner.load_suite(tier="core", shard="0/2") + runner.load_suite(tier="core", shard="1/2")
    assert len(half) == len(runner.load_suite(tier="core"))


def test_notebooks_are_valid_json():
    for nb in (Path(__file__).resolve().parents[1] / "colab_bench" / "notebooks").glob("*.ipynb"):
        data = json.loads(nb.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4 and data["cells"]


@pytest.mark.parametrize("text,want", [
    ("version: 6123 (abc1234)\nbuilt with GNU 13.3.0 for Linux x86_64", 6123),
    ("version: 1.2.0 (b13435)\nbuilt with GNU 13.3.0 for Linux x86_64", 13435),
    ("version: 1 (5f3e2a1)\nbuilt with GNU 13.3.0 for Linux x86_64", None),
    ("/content/llama.cpp/llama-b13435/llama-server", 13435),
    ("", None),
])
def test_parse_build(text, want):
    assert server.parse_build(text) == want


def test_free_port_skips_busy_port():
    import socket
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        assert server.free_port(taken) != taken


class _FakeServer(server.LlamaServer):
    def __init__(self, tmp_path, script):
        fake = tmp_path / "bin" / "llama-server"
        fake.parent.mkdir()
        fake.write_text("")
        super().__init__(fake, tmp_path / "m.gguf", {"key": "m", "ctx": 1024}, port=1,
                         log_path=tmp_path / "s.log")
        self.script = script

    def command(self):
        import sys
        return [sys.executable, "-c", self.script]


def test_bind_error_is_a_port_error_not_memory(tmp_path):
    s = _FakeServer(tmp_path, "print(\"start: couldn't bind HTTP server socket, port: 8080\"); raise SystemExit(1)")
    with pytest.raises(server.PortInUse):
        s.start(timeout=30)


def test_other_exit_shows_log_lines(tmp_path):
    s = _FakeServer(tmp_path, "print('cudaMalloc failed: out of memory'); raise SystemExit(1)")
    with pytest.raises(RuntimeError) as e:
        s.start(timeout=30)
    assert not isinstance(e.value, server.PortInUse) and "out of memory" in str(e.value)


def test_infra_errors_are_retried_and_excluded(tmp_path):
    from colab_bench.bench.common import append_jsonl
    out = tmp_path / "questions.jsonl"
    # an old-format row from a dead server (no status field) and a real model failure
    append_jsonl(out, {"id": "a", "error": "APIError: connection (after 3 calls)", "passed_strict": False,
                       "passed": False, "e2e_s": 3.0, "tools_called": []})
    append_jsonl(out, {"id": "b", "error": "", "passed_strict": False, "passed": False, "e2e_s": 30.0,
                       "tools_called": ["search_career_booklets"]})
    assert runner.status_of(runner.read_jsonl(out)[0]) == "error"
    s = summary.summarize(tmp_path)
    assert s["questions"] == 1 and s["questions_infra_error"] == 1 and s["infra_error_ids"] == ["a"]

    class Ctl:
        restarts = 0
        def healthy(self): return True
        def restart(self, reason): return True

    ran = []
    import colab_bench.bench.runner as R
    orig = R.run_question
    R.run_question = lambda agent, q, *a, **k: ran.append(q["id"]) or {
        "id": q["id"], "status": "pass", "passed_strict": True, "passed": True, "error": "", "e2e_s": 1.0,
        "input_tokens": 0, "output_tokens": 0, "tools_called": []}
    try:
        R.run_suite(None, [{"id": "a"}, {"id": "b"}], tmp_path, CallRecorder(), verbose=False, server_ctl=Ctl())
    finally:
        R.run_question = orig
    assert ran == ["a"]                      # only the infra-error question is run again
    assert runner.latest_records(out)[0]["status"] == "pass"


def test_stops_after_repeated_infra_errors(tmp_path):
    import colab_bench.bench.runner as R

    class Dead:
        def healthy(self): return False
        def restart(self, reason): return False

    orig = R.run_question
    R.run_question = lambda *a, **k: pytest.fail("must not run questions with a dead server")
    try:
        assert R.run_suite(None, [{"id": "x"}], tmp_path, CallRecorder(), verbose=False, server_ctl=Dead()) == []
    finally:
        R.run_question = orig


def test_parse_b13435_style_log():
    log = ("0.00.120.100 I load_tensors:        CUDA0 model buffer size =  8456.31 MiB\n"
           "0.00.120.101 I load_tensors:   CPU_Mapped model buffer size =   315.00 MiB\n"
           "0.00.125.000 I llama_context: n_ctx                 = 32768\n"
           "0.00.126.000 I llama_kv_cache:      CUDA0 KV buffer size =   768.00 MiB\n"
           "0.00.127.000 I sched_reserve:      CUDA0 compute buffer size =   410.50 MiB\n"
           "0.00.127.001 I sched_reserve:  CUDA_Host compute buffer size =    72.01 MiB\n")
    info = server.parse_server_log(log)
    assert info["gpu_mib"] == {"model": 8456.31, "kv": 768.0, "compute": 410.5}
    assert info["host_mib"] == {"model": 315.0, "compute": 72.01}
    assert info["n_ctx"] == 32768 and info["kv_bytes_per_token"] == 768 * 2**20 / 32768


def test_describe_exit():
    assert server.describe_exit(-9)["signal"] == "SIGKILL"
    assert server.describe_exit(137)["signal"] == "SIGKILL"
    assert server.describe_exit(-11)["status"].startswith("crashed")
    assert server.describe_exit(1) == {"exit_code": 1, "status": "exited"}
    assert server.describe_exit(None)["exit_code"] is None


def test_log_written_locally_and_copied(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_LOCAL_LOGS", str(tmp_path / "local"))
    s = _FakeServer(tmp_path, "print('cudaMalloc failed: out of memory'); raise SystemExit(1)")
    s.log_dest = tmp_path / "drive" / "s.log"
    s.log_path = server.local_log_path(s.log_dest)
    assert s.log_path.parent == tmp_path / "local"
    with pytest.raises(RuntimeError):
        s.start(timeout=30)
    assert "out of memory" in s.log_dest.read_text()


def test_summarize_read_only_folder(tmp_path, monkeypatch):
    from colab_bench.bench.common import append_jsonl
    append_jsonl(tmp_path / "m" / "questions.jsonl", {"id": "b", "error": "", "passed_strict": True,
                                                      "passed": True, "e2e_s": 3.0, "tools_called": []})
    real_write = Path.write_text

    def no_write(self, *a, **k):
        if self.parent == tmp_path / "m":
            raise PermissionError(13, "Permission denied")
        return real_write(self, *a, **k)
    monkeypatch.setattr(Path, "write_text", no_write)
    s = summary.summarize(tmp_path / "m")                     # read-only: no crash
    assert s["questions"] == 1
    from colab_bench.bench.analyze import compare
    compare(tmp_path, charts=False)
    assert (tmp_path / "_comparison" / "summaries" / "m.json").exists()
    assert not (tmp_path / "m" / "summary.json").exists()


def _row(i, **k):
    return {"id": i, "query": f"q {i}", "error": "", "passed": True, "passed_strict": True, "tools_ok": True,
            "terms_ok": True, "args_ok": None, "answer": "fine", "e2e_s": 3.0, "tools_called": [],
            "llm_calls": 3, "api_errors": {}, "max_context_tokens": 16384, **k}


def test_summary_corrects_old_results(tmp_path):
    """Results written before the fixes: empty answers, superseded calls, no buffer lines."""
    from colab_bench.bench.common import append_jsonl
    out = tmp_path / "questions.jsonl"
    append_jsonl(out, _row("c", error="APIError: connection (after 3 calls)", passed=False, passed_strict=False))
    append_jsonl(out, _row("a"))
    append_jsonl(out, _row("b", answer=" ", empty_answer=True))
    append_jsonl(out, _row("c"))
    append_jsonl(out, _row("d", error="BadRequest: 400", passed=False, passed_strict=False, answer="",
                           api_errors={"context_overflow": 1}))
    for e in ["connection"] * 3 + [""] * 11 + ["context_overflow"]:
        append_jsonl(tmp_path / "calls.jsonl", {"phase": "question", "error": e, "latency_s": 1})
    append_jsonl(tmp_path / "sessions.jsonl", {"ctx_per_slot": 32768, "model": {"file_bytes": 8000 * 2**20},
                                               "static_memory": {"llm_static_gpu_mib": 9000.0, "server_log": {}}})
    for ctx in (4096, 8192, 16384):
        append_jsonl(tmp_path / "ctx_memory_sweep.jsonl", {"n_ctx": ctx, "static_gpu_mib": 8100 + ctx / 40.96})
    s = summary.summarize(tmp_path)
    assert s["accuracy"]["pass_rate_strict"] == 0.5 and s["tool_reliability"]["empty_answers"] == 1
    assert s["errors"]["api_error_rate"] == round(1 / 12, 3)
    assert s["errors"]["superseded_or_server_down_errors"] == {"connection": 3}
    assert s["latency"]["llm_calls_per_question"] == 3
    assert s["memory"]["split_mib"]["kv"] == 800.0 and s["memory"]["split_mib"]["model"] == 8000.0
    assert s["memory"]["dynamic"]["kv_used_mib_max"] == 400.0
    assert summary.flat_row(s)["weights_mib"] == 8000.0


def test_server_command_limits_host_ram(tmp_path, monkeypatch):
    from colab_bench.bench.models import get_model
    cmd = lambda key, **k: server.LlamaServer(tmp_path / "x", tmp_path / "m", get_model(key), **k).command()
    c = cmd("gemma4-31b-iq3")
    assert c[c.index("--cache-ram") + 1] == "2048" and c[c.index("--ctx-checkpoints") + 1] == "4"
    assert c[c.index("-lv") + 1] == "4"
    monkeypatch.setenv("LLAMA_CACHE_RAM_MIB", "0")
    c = cmd("qwen3.8-27b-iq3", extra_args=["--cache-ram", "512"])
    assert c[c.index("--cache-ram") + 1] == "0" and c[-2:] == ["--cache-ram", "512"]


def test_compute_buffer_printed_twice_is_not_added():
    line = "x: CUDA0 compute buffer size = {} MiB\n"
    assert server.parse_server_log(line.format(400) + line.format(450))["gpu_mib"]["compute"] == 450


def test_one_slow_health_answer_is_not_a_crash(tmp_path, monkeypatch):
    s = _FakeServer(tmp_path, "")
    monkeypatch.setattr(server.time, "sleep", lambda *_: None)

    class Alive:
        def poll(self): return None
    s.proc = Alive()
    answers = iter(["down", "ok"])
    s.health = lambda: next(answers)
    assert s.healthy()
    s.health = lambda: "down"
    assert not s.healthy()
