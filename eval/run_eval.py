"""Evaluation harness: run eval/questions.jsonl against the agent and score it.

Usage:
  python eval/run_eval.py                  # full run with Gemini (needs GOOGLE_API_KEY)
  python eval/run_eval.py --filter multi_part
  python eval/run_eval.py --limit 5
  python eval/run_eval.py --dry-run        # validate the question file only, no LLM
  python eval/run_eval.py --fake           # offline plumbing check with a scripted model

Each question gets a FRESH thread_id, so no conversation state leaks between questions.
Scoring per question:
  tools_ok    = every expected tool was called AND no forbidden tool was called
                AND, for each expected_any group, at least one of its tools was called
  terms_ok    = every must_mention substring appears in the answer (case-insensitive,
                hyphens/dashes count as spaces, so "one page" matches "one-page")
                AND, for each must_mention_any group, at least one of its terms appears
                AND no must_not_mention substring appears
  passed      = tools_ok AND terms_ok
Results: printed table + eval/results/<timestamp>.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # allow `python eval/run_eval.py` from anywhere

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

KNOWN_TOOLS = {"search_placement_blogs", "search_career_booklets", "search_resume_patterns",
               "search_institute_policies", "search_internship_companies",
               "search_placement_companies", "load_user_resume"}
REQUIRED_KEYS = {"id", "category", "query", "expected_tools"}


# --------------------------------------------------------------------------- #
# loading / validation
# --------------------------------------------------------------------------- #
def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    questions = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path.name}:{lineno}: invalid JSON ({e})")
        missing = REQUIRED_KEYS - q.keys()
        if missing:
            raise SystemExit(f"{path.name}:{lineno} ({q.get('id', '?')}): missing {sorted(missing)}")
        any_tools = {t for g in q.get("expected_any", []) for t in g}
        bad = (set(q.get("expected_tools", [])) | set(q.get("forbidden_tools", []))
               | any_tools) - KNOWN_TOOLS
        if bad:
            raise SystemExit(f"{path.name}:{lineno} ({q['id']}): unknown tools {sorted(bad)}")
        questions.append(q)
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path.name}: duplicate question ids")
    return questions


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
_DASHES = re.compile(r"[-‐-―]")


def _norm(text: str) -> str:
    """Lower-case, dashes as spaces, whitespace collapsed: "One-Page" == "one page"."""
    return " ".join(_DASHES.sub(" ", text.lower()).split())


def score_answer(q: dict, tools_called: list[str], answer: str) -> dict:
    called = set(tools_called)
    required = set(q.get("expected_tools", []))
    forbidden = set(q.get("forbidden_tools", []))

    missing_tools = sorted(required - called)
    # expected_any: each group is satisfied by ANY one of its tools (e.g. a timeline can
    # come from the policies notices or from the blogs). A missed group is reported as
    # "a|b" so it stays visible in missing_tools.
    for group in q.get("expected_any", []):
        if not called & set(group):
            missing_tools.append("|".join(group))
    forbidden_called = sorted(forbidden & called)
    tools_ok = not missing_tools and not forbidden_called

    answer_n = _norm(answer)
    missing_terms = [t for t in q.get("must_mention", []) if _norm(t) not in answer_n]
    for group in q.get("must_mention_any", []):
        if not any(_norm(t) in answer_n for t in group):
            missing_terms.append("|".join(group))
    banned_terms = [t for t in q.get("must_not_mention", []) if _norm(t) in answer_n]
    terms_ok = not missing_terms and not banned_terms

    return {
        "tools_ok": tools_ok,
        "missing_tools": missing_tools,
        "forbidden_called": forbidden_called,
        "terms_ok": terms_ok,
        "missing_terms": missing_terms,
        "banned_terms": banned_terms,
        "passed": tools_ok and terms_ok,
    }


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #
def _retry_delay(e: Exception) -> float | None:
    """Seconds to wait from a 429's RetryInfo, or None if this isn't a rate limit."""
    text = str(e)
    if "429" not in text and "RESOURCE_EXHAUSTED" not in text:
        return None
    m = re.search(r"retry in ([\d.]+)s", text) or re.search(r"'retryDelay': '(\d+)s'", text)
    return min(float(m.group(1)) + 3.0, 70.0) if m else 30.0


def with_retries(fn, max_retries: int = 3):
    """Call fn(), retrying on free-tier rate limits (429) after the delay the API asks for."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            wait = _retry_delay(e)
            attempt += 1
            if wait is None or attempt > max_retries:
                raise
            print(f"    (rate limited, waiting {wait:.0f}s, attempt {attempt}/{max_retries})")
            time.sleep(wait)


def run_one(agent, q: dict, max_retries: int = 3) -> tuple[list[str], str, list[dict], dict]:
    """Send one question on a fresh thread; return (tools called in order, final answer,
    tool outputs [{tool, content}], agent token usage).
    Retries on free-tier rate limits (429), waiting the time the API asks for."""
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    payload = {"messages": [{"role": "user", "content": q["query"]}]}
    tools_called: list[str] = []
    messages = []
    attempt = 0
    while True:
        try:
            tools_called = []
            for state in agent.stream(payload, cfg, stream_mode="values"):
                messages = state["messages"]
                # collect tool calls from all messages seen so far, in order
                seen = []
                for m in messages:
                    for tc in getattr(m, "tool_calls", None) or []:
                        seen.append(tc["name"])
                tools_called = seen
            break
        except Exception as e:
            wait = _retry_delay(e)
            attempt += 1
            if wait is None or attempt > max_retries:
                raise
            print(f"    (rate limited, waiting {wait:.0f}s, attempt {attempt}/{max_retries})")
            time.sleep(wait)
    answer = _text(messages[-1]) if messages else ""
    tool_outputs = [{"tool": getattr(m, "name", "") or "", "content": _text(m)}
                    for m in messages if getattr(m, "type", "") == "tool"]
    tokens = {"input": 0, "output": 0}
    for m in messages:
        usage = getattr(m, "usage_metadata", None) or {}
        tokens["input"] += usage.get("input_tokens", 0)
        tokens["output"] += usage.get("output_tokens", 0)
    return tools_called, answer, tool_outputs, tokens


def _text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return " ".join(str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content)


def build_real_agent(model_name: str):
    from langchain_google_genai import ChatGoogleGenerativeAI
    from careergpt.agent import build_agent
    return build_agent(ChatGoogleGenerativeAI(model=model_name, temperature=0)), model_name


def build_fake_agent():
    """Offline scripted model: call one search tool, then answer. Proves the harness
    plumbing (thread handling, tool capture, scoring) without any API key or cost."""
    from langchain_core.messages import AIMessage
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult
    from careergpt.agent import build_agent

    class ScriptedModel(BaseChatModel):
        step: int = 0

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            last = messages[-1]
            last_text = last.content if isinstance(getattr(last, "content", None), str) else ""
            if "did not cite any source" in last_text:
                # respond to the grounding nudge like a real model: rewrite, no new tool call
                msg = AIMessage(content="ExampleCorp offers a Data Analyst Intern role "
                                        "(source=placement_blog_2025).")
                return ChatResult(generations=[ChatGeneration(message=msg)])
            if self.step == 0:
                self.step = 1
                msg = AIMessage(content="", tool_calls=[{
                    "name": "search_placement_blogs", "args": {"query": "eval"},
                    "id": "call_eval_1", "type": "tool_call"}])
            else:
                self.step = 0
                msg = AIMessage(content="ExampleCorp offers a Data Analyst Intern role (fake model).")
            return ChatResult(generations=[ChatGeneration(message=msg)])

    return build_agent(model=ScriptedModel()), "fake-scripted"


def _print_retrieval(records: list[dict], rsum: dict) -> None:
    if not rsum.get("n"):
        print("\nRETRIEVAL: no questions with gold labels")
        return
    print(f"\nRETRIEVAL (search layer, raw question as query, k={rsum['k']}, "
          f"{rsum['n']} labeled questions)")
    print(f"{'collection':12} {'groups':>6} {'recall@k':>9} {'MRR':>6}")
    for c, v in rsum["by_collection"].items():
        print(f"{c:12} {v['groups']:>6} {v['recall_at_k']:>9.2f} {v['mrr']:>6.2f}")
    print(f"{'OVERALL':12} {'':>6} {rsum['recall_at_k']:>9.2f} {rsum['mrr']:>6.2f}")
    for r in records:
        ret = r.get("retrieval")
        if ret and ret["recall_at_k"] < 1:
            for g in ret["groups"]:
                if g["rank"] is None:
                    print(f"  MISS {r['id']} [{g['collection']}] top={g['top'][:3]}")


def _print_faithfulness(fsum: dict) -> None:
    if not fsum.get("n_judged"):
        print("\nFAITHFULNESS: nothing judged")
        return
    print(f"\nFAITHFULNESS (LLM judge, {fsum['n_judged']} answers with retrieved context)")
    print(f"  mean faithfulness: {fsum['mean_faithfulness']:.2f} "
          f"({fsum['claims_supported']}/{fsum['claims']} claims supported)")
    print(f"  mostly-from-memory: {len(fsum['memory_flagged'])} {fsum['memory_flagged']}")
    print(f"  with contradictions: {len(fsum['with_contradictions'])} {fsum['with_contradictions']}")
    t = fsum["judge_tokens"]
    print(f"  judge tokens: {t['input']} in / {t['output']} out")


def run_judge(records: list[dict], judge_model: str, sleep: float) -> None:
    """Fill r['faithfulness'] in place for every record that has retrieved context."""
    import judge as J
    jm = J.build_judge(judge_model)
    for i, r in enumerate(records, 1):
        try:
            r["faithfulness"] = J.judge_answer(jm, r["query"], r.get("answer", ""),
                                               r.get("tool_outputs", []), invoke=with_retries)
        except Exception as e:
            r["faithfulness"] = {"error": f"{type(e).__name__}: {e}"}
        f = r["faithfulness"]
        if f is None:
            continue
        if "error" in f:
            tag = f"judge error: {f['error'][:80]}"
        else:
            tag = f"faith={f['faithfulness']}" + (" MEMORY" if f.get("memory_flag") else "")
        print(f"  judge [{i:2}/{len(records)}] {r['id']:28} {tag}")
        if sleep:
            time.sleep(sleep)


def main() -> None:
    import judge as J
    import retrieval as R

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="CareerGPT evaluation harness")
    ap.add_argument("--filter", help="run only one category")
    ap.add_argument("--limit", type=int, help="run at most N questions")
    ap.add_argument("--dry-run", action="store_true", help="validate questions.jsonl only")
    ap.add_argument("--fake", action="store_true", help="offline scripted model, no API key")
    ap.add_argument("--sleep", type=float, default=15.0,
                    help="seconds between questions (free tier: 5 req/min means ~15s pacing)")
    ap.add_argument("--model", default=None, help="Gemini model name (default: config.GEMINI_MODEL)")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="only recall@k / MRR on the search layer: no LLM, no API key")
    ap.add_argument("--no-judge", action="store_true", help="skip the faithfulness judge")
    ap.add_argument("--judge-model", default=None,
                    help="Gemini model for the judge (default: same as --model)")
    ap.add_argument("--judge-sleep", type=float, default=5.0,
                    help="seconds between judge calls")
    ap.add_argument("--judge-file", type=Path,
                    help="re-judge an existing results JSON (no agent calls), then save it")
    args = ap.parse_args()
    if args.model is None:
        from careergpt.config import GEMINI_MODEL
        args.model = GEMINI_MODEL
    args.judge_model = args.judge_model or args.model

    if args.judge_file:
        data = json.loads(args.judge_file.read_text(encoding="utf-8"))
        run_judge(data["questions"], args.judge_model, args.judge_sleep)
        data["judge_model"] = args.judge_model
        data["faithfulness"] = J.summarize(data["questions"])
        args.judge_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        _print_faithfulness(data["faithfulness"])
        print(f"\nsaved: {args.judge_file}")
        return

    questions = load_questions()
    if args.filter:
        questions = [q for q in questions if q["category"] == args.filter]
        if not questions:
            raise SystemExit(f"no questions with category '{args.filter}'")
    if args.limit:
        questions = questions[: args.limit]

    if args.dry_run:
        cats = {}
        for q in questions:
            cats[q["category"]] = cats.get(q["category"], 0) + 1
        print(f"OK: {len(questions)} questions valid "
              f"({sum(bool(q.get('gold')) for q in questions)} with gold labels)")
        for c, n in sorted(cats.items()):
            print(f"  {c:16} {n}")
        return

    cache: dict = {}
    if args.retrieval_only:
        records = [{**q, "retrieval": R.score_retrieval(q, cache=cache)} for q in questions]
        _print_retrieval(records, R.summarize(records))
        return

    agent, model_name = build_fake_agent() if args.fake else build_real_agent(args.model)
    print(f"Running {len(questions)} questions against '{model_name}'...\n")

    records = []
    for i, q in enumerate(questions, 1):
        tool_outputs, tokens = [], {"input": 0, "output": 0}
        try:
            tools_called, answer, tool_outputs, tokens = run_one(agent, q)
            s = score_answer(q, tools_called, answer)
        except Exception as e:  # e.g. free-tier 429 — record and keep going
            tools_called, answer, s = [], "", {
                "tools_ok": False, "missing_tools": sorted(set(q.get("expected_tools", [])))
                + ["|".join(g) for g in q.get("expected_any", [])],
                "forbidden_called": [], "terms_ok": False,
                "missing_terms": q.get("must_mention", [])
                + ["|".join(g) for g in q.get("must_mention_any", [])], "banned_terms": [],
                "passed": False, "error": f"{type(e).__name__}: {e}"}
        mark = "PASS" if s["passed"] else "FAIL"
        print(f"[{i:2}/{len(questions)}] {mark} {q['id']:28} tools={tools_called}")
        records.append({**q, "tools_called": tools_called, "answer": answer,
                        "tool_outputs": tool_outputs, "agent_tokens": tokens,
                        "retrieval": R.score_retrieval(q, cache=cache), **s})
        if args.sleep and not args.fake:
            time.sleep(args.sleep)

    if not (args.fake or args.no_judge):
        print(f"\nJudging faithfulness with '{args.judge_model}'...")
        run_judge(records, args.judge_model, args.judge_sleep)

    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"{ts}-{'fake' if args.fake else model_name.replace('/', '_')}.json"

    total = len(records)
    passed = sum(r["passed"] for r in records)
    routed = sum(r["tools_ok"] for r in records)
    by_cat = {}
    for r in records:
        c = by_cat.setdefault(r["category"], {"n": 0, "passed": 0, "tools_ok": 0})
        c["n"] += 1
        c["passed"] += r["passed"]
        c["tools_ok"] += r["tools_ok"]
    tool_freq = {}
    for r in records:
        for t in set(r["tools_called"]):
            tool_freq[t] = tool_freq.get(t, 0) + 1
    agent_tokens = {k: sum(r["agent_tokens"][k] for r in records) for k in ("input", "output")}

    rsum = R.summarize(records)
    fsum = J.summarize(records)
    summary = {"ts": ts, "model": model_name, "judge_model": args.judge_model, "n": total,
               "passed": passed, "pass_rate": round(passed / total, 3) if total else 0.0,
               "routing_ok": routed, "routing_rate": round(routed / total, 3) if total else 0.0,
               "by_category": by_cat, "tool_frequency": tool_freq,
               "retrieval": rsum, "faithfulness": fsum, "agent_tokens": agent_tokens,
               "questions": records}
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'category':16} {'passed':>8} {'routed':>8} {'n':>4}")
    for c, v in sorted(by_cat.items()):
        print(f"{c:16} {v['passed']:>8} {v['tools_ok']:>8} {v['n']:>4}")
    print(f"\nOVERALL (tools + terms): {passed}/{total} = {summary['pass_rate']:.0%}")
    print(f"ROUTING (tools only):    {routed}/{total} = {summary['routing_rate']:.0%}")
    for r in records:
        if r["passed"]:
            continue
        err = f" error={r['error'][:80]}" if r.get("error") else ""
        print(f"  FAIL {r['id']}: missing_tools={r['missing_tools']} "
              f"forbidden={r['forbidden_called']} missing_terms={r['missing_terms']} "
              f"banned={r['banned_terms']}{err}")
    _print_retrieval(records, rsum)
    _print_faithfulness(fsum)
    print(f"\nagent tokens: {agent_tokens['input']} in / {agent_tokens['output']} out")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
