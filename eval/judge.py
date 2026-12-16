"""Answer faithfulness: an LLM judge checks each claim in the final answer against the
chunks the agent actually retrieved (the search tools' outputs in that run).

One judge call per answered question, so the cost is ~1 extra request per question:
  - only questions where the agent called at least one search tool are judged
    (off-topic / resume-gate answers have no retrieved context to be faithful to);
  - retrieved context is capped at MAX_CONTEXT_CHARS, split evenly across the tool calls
    when over the cap (so the LAST tool of a multi-tool answer is never cut off whole);
    the answer is truncated to MAX_ANSWER_CHARS;
  - the judge lists at most MAX_CLAIMS short claims.

Per question:
  faithfulness   = supported claims / all claims
  memory_flag    = more than half the claims are unsupported by the retrieved chunks,
                   i.e. the answer is mostly from model memory even if sources are cited
  contradicted   = number of claims the retrieved chunks contradict
"""
from __future__ import annotations

import json
import re

MAX_CONTEXT_CHARS = 40000   # was 12000: cut 3-tool contexts (~20k) mid-way, so the
                            # later tools' facts were judged "unsupported"
MAX_ANSWER_CHARS = 4000
MAX_CLAIMS = 12
MEMORY_THRESHOLD = 0.5   # unsupported share above this => memory_flag

SEARCH_TOOLS = {"search_placement_blogs", "search_career_booklets",
                "search_resume_patterns", "search_institute_policies",
                "search_internship_companies", "search_placement_companies"}

JUDGE_PROMPT = """You check whether a chatbot ANSWER is grounded in the CONTEXT it retrieved.

Split the ANSWER into at most {max_claims} atomic factual claims (names, dates, numbers, rules,
processes, statistics, recommendations presented as facts). Skip greetings, formatting,
offers to help, and generic filler like "prepare well". Keep each claim under 20 words.

For each claim give a verdict:
- "supported": stated in, or directly implied by, the CONTEXT
- "unsupported": not found in the CONTEXT (even if it is true general knowledge)
- "contradicted": the CONTEXT says something different

A citation such as "(source: X)" does NOT make a claim supported; only the CONTEXT text does.

Reply with JSON only, no prose:
{{"claims": [{{"claim": "...", "verdict": "supported|unsupported|contradicted"}}]}}

QUESTION:
{question}

CONTEXT (retrieved chunks):
{context}

ANSWER:
{answer}
"""


def build_judge(model_name: str):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model_name, temperature=0)


def _parse(text: str) -> list[dict]:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"judge returned no JSON: {text[:200]!r}")
    raw = m.group(0)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # the judge sometimes copies a stray backslash from the answer ("\_", "\(");
        # double every backslash that does not start a valid JSON escape, then retry
        data = json.loads(re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw))
    claims = data.get("claims", [])
    return [c for c in claims if isinstance(c, dict) and c.get("verdict")]


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return " ".join(str(c.get("text", "")) if isinstance(c, dict) else str(c) for c in content)


def fit_context(parts: list[str], limit: int | None = None) -> str:
    """Join tool outputs within `limit` chars. Over the limit, every part keeps an equal
    share (unused share of short parts is handed to the long ones), so no tool's output is
    dropped just because it came last."""
    limit = MAX_CONTEXT_CHARS if limit is None else limit
    if sum(len(p) for p in parts) + 2 * (len(parts) - 1) <= limit:
        return "\n\n".join(parts)
    budget = limit - 2 * (len(parts) - 1)
    caps = [0] * len(parts)
    remaining = sorted(range(len(parts)), key=lambda i: len(parts[i]))
    while remaining:
        share = budget // len(remaining)
        i = remaining.pop(0)
        caps[i] = min(len(parts[i]), share)
        budget -= caps[i]
    return "\n\n".join(p[:c] for p, c in zip(parts, caps))


def judge_answer(judge, question: str, answer: str, tool_outputs: list[dict],
                 invoke=None) -> dict | None:
    """Return the faithfulness record for one answer, or None when it is not judged.
    `invoke(callable)` lets the caller wrap the API call (rate-limit retries)."""
    context_parts = [f"[{t['tool']}]\n{t['content']}" for t in tool_outputs
                     if t["tool"] in SEARCH_TOOLS and t["content"].strip()]
    if not context_parts or not answer.strip():
        return None
    context = fit_context(context_parts)
    prompt = JUDGE_PROMPT.format(max_claims=MAX_CLAIMS, question=question,
                                 context=context, answer=answer[:MAX_ANSWER_CHARS])
    call = (lambda: judge.invoke(prompt))
    msg = invoke(call) if invoke else call()
    claims = _parse(_text(msg.content))
    usage = getattr(msg, "usage_metadata", None) or {}
    n = len(claims)
    sup = sum(c["verdict"] == "supported" for c in claims)
    unsup = sum(c["verdict"] == "unsupported" for c in claims)
    contra = sum(c["verdict"] == "contradicted" for c in claims)
    return {
        "n_claims": n,
        "supported": sup,
        "unsupported": unsup,
        "contradicted": contra,
        "faithfulness": round(sup / n, 3) if n else None,
        "memory_flag": bool(n) and unsup / n > MEMORY_THRESHOLD,
        "claims": claims,
        "tokens": {"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0)},
    }


def summarize(records: list[dict]) -> dict:
    judged = [r["faithfulness"] for r in records
              if r.get("faithfulness") and r["faithfulness"].get("faithfulness") is not None]
    if not judged:
        return {"n_judged": 0}
    return {
        "n_judged": len(judged),
        "mean_faithfulness": round(sum(j["faithfulness"] for j in judged) / len(judged), 3),
        "claims": sum(j["n_claims"] for j in judged),
        "claims_supported": sum(j["supported"] for j in judged),
        "memory_flagged": [r["id"] for r in records
                           if r.get("faithfulness") and r["faithfulness"].get("memory_flag")],
        "with_contradictions": [r["id"] for r in records
                                if r.get("faithfulness") and r["faithfulness"].get("contradicted")],
        "judge_tokens": {
            "input": sum(j["tokens"]["input"] for j in judged),
            "output": sum(j["tokens"]["output"] for j in judged)},
    }
