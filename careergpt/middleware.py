"""Middleware: state registration, dynamic resume prompt, tool-call logging,
and grounding (citation) enforcement around the model call."""
import json, os, re, time
from functools import lru_cache
from typing_extensions import NotRequired

from langchain.agents import AgentState
from langchain.agents.middleware import (AgentMiddleware, ModelRequest, ModelResponse,
                                         dynamic_prompt, wrap_model_call, wrap_tool_call)
from langchain_core.messages import HumanMessage, ToolMessage

from .config import MAX_RESUME_CHARS, TOOL_LOG_PATH
from .prompts import BASE_PROMPT, RESUME_AWARE_PROMPT
from .seasons import check_answer, turn_note, unknown_figures


class CareerState(AgentState):
    uploaded_resume_text: NotRequired[str]   # set by the app when a student uploads a resume
    resume_loaded: NotRequired[bool]         # set by load_user_resume


class CareerStateMiddleware(AgentMiddleware[CareerState]):
    """Registers the extra state fields on the agent."""
    state_schema = CareerState


# --------------------------------------------------------------------------- #
# helpers (pure, unit-tested without any LLM)
# --------------------------------------------------------------------------- #
def truncate_resume(text: str, limit: int = MAX_RESUME_CHARS) -> str:
    text = text or ""
    if len(text) > limit:
        return text[:limit] + "\n[resume truncated]"
    return text


def pick_prompt(state: dict) -> str:
    """Resume-aware prompt only after load_user_resume succeeded, plus the note worked
    out in code for the student's latest question (seasons, companies; see seasons.py)."""
    note = turn_note(_latest_question(state.get("messages")))
    if state.get("resume_loaded"):
        return RESUME_AWARE_PROMPT.format(
            resume=truncate_resume(state.get("uploaded_resume_text", ""))) + note
    return BASE_PROMPT + note


def _message_text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return " ".join(str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content)


def extract_sources(messages) -> set[str]:
    """Source labels present in tool results. Labels can contain spaces
    ("placement resume repository 2026-27", "University Internship Booklet 2026-27"),
    so take everything up to the " similarity=" field store.py writes after it.
    The old one-token pattern cut those to "placement" / "University", so resume
    chunks showed up as "Booklets" in the UI and "placement" matched any answer."""
    sources = set()
    for m in messages or []:
        if getattr(m, "type", "") == "tool":
            for mt in _SOURCE_RE.finditer(_message_text(m)):
                s = (mt.group(1) or mt.group(2) or "").strip()
                if s:
                    sources.add(s)
    return sources


# store.search / list mode write "source=<label> similarity=<x.xx>"; fall back to
# a single token when no similarity field follows (older or hand-made results).
_SOURCE_RE = re.compile(r"source=([^\n]+?)(?=[ \t]+similarity=)|source=([\w.\-]+)")


def citation_keys(sources: set[str]) -> set[str]:
    """Strings that count as citing a source. Resume labels look like
    "placement resume repository 2026-27 / Analytics / American Express" and the
    model usually cites only the part before the first " / ", so accept that too."""
    keys = set()
    for s in sources:
        keys.add(s)
        head = s.split(" / ", 1)[0].strip()
        if head:
            keys.add(head)
    return keys


_BLOG_LABEL = re.compile(r"placement_blog_(\d{4}-\d{2})$")
_BLOG_NAMED = re.compile(r"placement blogs?\b([^\n]{0,120})")


def source_cited(source: str, text: str) -> bool:
    """Is this source label named in the text? The prompt asks for readable names, so
    the blogs' label placement_blog_2025-26 is usually written "Past placement blogs
    2025-26" (or "... 2023-24, 2024-25"); with no year at all, any blog year counts."""
    low = re.sub(r"[\u2010-\u2015]", "-", (text or "").lower())
    if any(k.lower() in low for k in citation_keys({source})):
        return True
    m = _BLOG_LABEL.match(source)
    if not m:
        return False
    if f"{m.group(1)} placement blog" in low:
        return True
    return any(m.group(1) in after or not re.search(r"\d{4}-\d{2}", after)
               for after in _BLOG_NAMED.findall(low))


def current_turn(messages) -> list:
    """Messages after the latest human message: this turn's tool calls and results.
    Session history is kept across turns, so the whole list holds every earlier
    turn's retrievals too."""
    msgs = list(messages or [])
    last = max((i for i, m in enumerate(msgs) if getattr(m, "type", "") == "human"), default=-1)
    return msgs[last + 1:]


def answer_sources(messages, answer: str) -> set[str]:
    """Source labels for the answer's "Sources used" footer: this turn's sources the
    answer cites (all of this turn's sources if it cites none by label), plus any
    earlier-turn source the answer names in full. Not every label in the session."""
    turn = extract_sources(current_turn(messages))
    a = (answer or "").lower()
    cited = {s for s in turn if source_cited(s, a)}
    earlier = {s for s in extract_sources(messages) - turn if s.lower() in a}
    return (cited or turn) | earlier


def answer_cites(answer: str, sources: set[str]) -> bool:
    return any(source_cited(s, answer) for s in sources)


# --------------------------------------------------------------------------- #
# per-entity grounding: answers list companies as bullets with a **bold** lead
# ("- **Two Sigma**: offers quant internships"). answer_cites() only asks
# whether ANY source is cited, so one cited bullet let a fabricated one through
# (2026-12-08: a leading question got "Yes, all" and an uncited Two Sigma bullet;
# no retrieved passage mentions Two Sigma). These helpers check each bullet.
# --------------------------------------------------------------------------- #
_BULLET_RE = re.compile(r"^(?P<indent>\s*)(?:[-*+•]|\d+[.)])\s+\*\*(?P<lead>[^*]+?)\*\*(?P<rest>.*)$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s")
_WORD_RE = re.compile(r"[a-z0-9]+")
# A bullet that SAYS the item is unsupported is the correct answer, not a claim.
_NOT_FOUND_RE = re.compile(
    r"not found|no records?|no (?:information|data|mention|passages?|evidence|results?)|"
    r"not (?:in|mentioned in|present in|available in) the (?:records|retrieved|passages|data)|"
    r"(?:could|did|do) not find|couldn't find|didn't find|was not retrieved|not retrieved|"
    r"no .{0,30}(?:found|retrieved)", re.I)
# Bold leads made only of these words are labels ("**Key Takeaways**",
# "**Eligibility**"), not entities, and are never checked against passages.
_GENERIC_WORDS = set("""
a an and the of for to in on at by with or from as is are be this that your you
note notes tip tips summary overview key takeaway takeaways important next step steps
eligibility eligible stipend stipends compensation salary ctc role roles profile profiles
deadline deadlines timeline timelines date dates process selection selections round rounds
test tests interview interviews shortlist shortlists shortlisting application applications
apply registration resume resumes cv project projects skill skills por pors preparation
prepare advice guidance recommendation recommendations conclusion example examples detail
details source sources domain domains year years internship internships intern interns
placement placements job jobs offer offers offered company companies firm firms what why
how when where who which yes no answer short long general other others more also
quant quantitative trading trader traders research researcher developer software data
analyst analytics finance consulting core product management engineering online offline
submission submissions verification proof cutoff cutoffs cpi season seasons window windows
technical hr gd group discussion case study location duration cgpa criteria branch branches
open for all not found records record status update updates
""".split())


def _tool_text(messages) -> str:
    """All tool output text in the conversation (what the model was shown)."""
    return "\n".join(_message_text(m) for m in messages or []
                     if getattr(m, "type", "") == "tool")


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _bullet_blocks(answer: str) -> list[dict]:
    """Bold-lead bullets with their block (sub-bullets / continuation lines)
    and the non-bullet lines of the ### section they sit in."""
    lines = (answer or "").splitlines()
    out, section_start = [], 0
    owned = [False] * len(lines)
    i = 0
    while i < len(lines):
        if _HEADING_RE.match(lines[i]):
            section_start = i
        m = _BULLET_RE.match(lines[i])
        if not m:
            i += 1
            continue
        indent = len(m.group("indent").expandtabs(4))
        j = i + 1
        while j < len(lines):
            ln = lines[j]
            if not ln.strip() or _HEADING_RE.match(ln):
                break
            sub = re.match(r"^(\s*)(?:[-*+•]|\d+[.)])\s", ln)
            if sub and len(sub.group(1).expandtabs(4)) <= indent:
                break
            j += 1
        for k in range(i, j):
            owned[k] = True
        out.append({"lead": m.group("lead"), "start": i, "end": j,
                    "block": "\n".join(lines[i:j]), "section_start": section_start})
        i = j
    for b in out:  # section text = its lines not owned by any bullet block
        k = b["section_start"]
        end = k + 1
        while end < len(lines) and not _HEADING_RE.match(lines[end]):
            end += 1
        b["section"] = "\n".join(lines[x] for x in range(k, end) if not owned[x])
    return out


# Words that mark a bold lead as an organisation name even when the firm is
# not in the index ("Jump Trading", "Millennium Partners").
_ORG_WORDS = {"trading", "capital", "securities", "partners", "llp", "ltd", "limited",
              "inc", "llc", "bank", "holdings", "ventures", "labs", "investments",
              "technologies", "consultants", "associates", "fintech", "quantcap"}


def _latest_question(messages) -> str:
    for m in reversed(messages or []):
        if getattr(m, "type", "") == "human":
            return _message_text(m)
    return ""


def _is_entity(lead: str, question_words: set, known: frozenset) -> bool:
    """A Title Case bold lead is checked as an entity only when it is
    something the student named, a company the index knows, or carries an
    organisation word. Labels such as "**Online Assessment**" are left alone."""
    sig = _entity_tokens(lead)
    if not sig:
        return False
    if all(t in question_words for t in sig):
        return True
    lw = set(_WORD_RE.findall(lead.lower()))
    if lw & _ORG_WORDS:
        return True
    from .store import company_key
    return company_key(re.sub(r"[\(\[].*?[\)\]]", " ", lead)) in known


def _entity_tokens(lead: str) -> list[str]:
    """Significant words of a bold lead, or [] when it is a label, not a name.

    A lead can be a name when every alphabetic word starts upper-case
    ("Jane Street", "IMC", "D.E. Shaw") and at least one word is not generic.
    """
    lead = re.sub(r"[\(\[].*?[\)\]]", " ", lead).strip().rstrip(":-–— ")
    words = re.findall(r"[A-Za-z][A-Za-z0-9&.'\-]*", lead)
    if not words or len(words) > 6 or any(not w[0].isupper() for w in words):
        return []
    toks = [t for t in _WORD_RE.findall(lead.lower()) if not t.isdigit()]
    sig = [t for t in toks if t not in _GENERIC_WORDS and len(t) >= 2]
    return sig


def _acronym_supported(lead: str, tool_text: str) -> bool:
    """"HRT" is supported when the passages spell out Hudson River Trading."""
    ab = re.sub(r"[^A-Za-z]", "", lead)
    if not (2 <= len(ab) <= 5 and ab.isupper()):
        return False
    n = len(ab)
    for run in re.findall(r"[A-Z][\w&]*(?:[ 	]+[A-Z][\w&]*)+", tool_text):
        initials = "".join(w[0] for w in run.split()).upper()
        if any(initials[i:i + n] == ab for i in range(len(initials) - n + 1)):
            return True
    return False


@lru_cache(maxsize=1)
def _listed_keys() -> frozenset:
    """Every company of the shared list, so the 2026-27 tools' firms are checked too."""
    from .companies import known_names
    from .store import company_key
    return frozenset(company_key(n) for n in known_names())


def _tools_called(messages) -> set[str]:
    return {m.name for m in messages or []
            if getattr(m, "type", "") == "tool" and getattr(m, "name", None)}


def _known_companies() -> frozenset:
    try:
        from .store import known_company_keys
        return known_company_keys("blogs") | _listed_keys()
    except Exception:  # no index available: fall back to question + org words
        return frozenset()


def unsupported_entities(answer: str, tool_text: str, question: str = "",
                         known: frozenset | None = None) -> list[str]:
    """Bold-lead entities the answer presents as facts that no retrieved
    passage mentions. A bullet that says the item was not found is fine."""
    tool_words = set(_WORD_RE.findall((tool_text or "").lower()))
    q_words = set(_WORD_RE.findall((question or "").lower()))
    known = _known_companies() if known is None else known
    bad = []
    for b in _bullet_blocks(answer):
        sig = _entity_tokens(b["lead"])
        if not sig or _NOT_FOUND_RE.search(b["block"]):
            continue
        if not _is_entity(b["lead"], q_words, known):
            continue
        if all(t in tool_words for t in sig):
            continue
        if _acronym_supported(b["lead"], tool_text or ""):
            continue
        bad.append(b["lead"].strip().rstrip(":"))
    return bad


def _cites(text: str, sources: set[str]) -> bool:
    t = _norm(text)
    return (any(_norm(k) and _norm(k) in t for k in citation_keys(sources))
            or any(source_cited(s, text) for s in sources))


def uncited_entity_bullets(answer: str, sources: set[str], question: str = "",
                           known: frozenset | None = None) -> list[str]:
    """Entity bullets with no source label in the bullet (or its sub-bullets)
    or in its section's own lines. Only checked on list-style answers (3+
    entity bullets): a single trailing "Sources:" line for a whole list cannot
    say which firm came from which passage."""
    q_words = set(_WORD_RE.findall((question or "").lower()))
    known = _known_companies() if known is None else known
    blocks = [b for b in _bullet_blocks(answer)
              if _is_entity(b["lead"], q_words, known)
              and not _NOT_FOUND_RE.search(b["block"])]
    if len(blocks) < 3 or not sources:
        return []
    return [b["lead"].strip().rstrip(":") for b in blocks
            if not _cites(b["block"], sources) and not _cites(b["section"], sources)]


def strip_unsupported(answer: str, tool_text: str, question: str = "",
                      known: frozenset | None = None) -> tuple[str, list[str]]:
    """Remove bullets about entities no passage mentions; say so at the end."""
    bad = set(unsupported_entities(answer, tool_text, question, known))
    if not bad:
        return answer, []
    lines = (answer or "").splitlines()
    drop, removed = set(), []
    for b in _bullet_blocks(answer):
        name = b["lead"].strip().rstrip(":")
        if name in bad:
            drop.update(range(b["start"], b["end"]))
            removed.append(name)
    kept = [ln for k, ln in enumerate(lines) if k not in drop]
    note = ("\n\n_Removed unsupported claims about: " + ", ".join(removed) +
            ". Not found in the retrieved records._")
    return "\n".join(kept).rstrip() + note, removed


def _append_log(payload: dict) -> None:
    os.makedirs(os.path.dirname(TOOL_LOG_PATH) or ".", exist_ok=True)
    with open(TOOL_LOG_PATH, "a") as f:
        f.write(json.dumps(payload) + "\n")


# IITB roll numbers: numeric (20xxxxxxx-26xxxxxxx, admission year first) or the
# older alphanumeric format (19D070015, 22M1075). Stipends/years never match:
# 40,000 has a comma, 2024-25 has a dash, 12345 is too short.
_ROLL_RE = re.compile(r"(?<!\d)(?:2\d{8}|\d{2}[A-Za-z]\d{4,})(?!\d)")


def scrub_roll_numbers(text: str) -> str:
    """PII guard: roll numbers never reach the model or the user."""
    return _ROLL_RE.sub("[roll number removed]", text or "")


def write_tool_log(call: dict, status: str, error, latency_s: float) -> None:
    """JSONL log line. Args are redacted when long: resume/answer text never lands here."""
    redacted = {k: (f"<{len(v)} chars>" if isinstance(v, str) and len(v) > 300 else v)
                for k, v in (call.get("args") or {}).items()}
    _append_log({"ts": time.time(), "event": "tool_call", "tool": call.get("name"),
                 "args": redacted, "status": status, "error": error,
                 "latency_s": round(latency_s, 3)})


# One nudge per user turn, tracked by the id of the last human message.
# The nudged message itself is NOT persisted to graph state (it only exists in the
# overridden request), so content-matching alone cannot stop a model that keeps
# replying with tool calls — this cap is the durable guard against an infinite
# nudge -> tool -> answer -> nudge loop.
_nudged_turns: dict[str, int] = {}


def _turn_key(messages) -> str | None:
    for m in reversed(messages or []):
        if getattr(m, "type", "") == "human":
            return getattr(m, "id", None) or _message_text(m)[:200]
    return None


# --------------------------------------------------------------------------- #
# hooks
# --------------------------------------------------------------------------- #
@dynamic_prompt
def resume_aware_prompt(request: ModelRequest) -> str:
    """Dynamic prompt switching: resume-aware prompt only after load_user_resume succeeded."""
    return pick_prompt(request.state)


@wrap_tool_call
def log_tool_calls(request, handler):
    """Tool-call monitoring: name, args (redacted), success/failure, latency."""
    call = request.tool_call
    t0 = time.time()
    status, error, result = "success", None, None
    try:
        result = handler(request)
    except Exception as e:  # keep the agent alive; let it see the error
        status, error = "failure", str(e)
        result = ToolMessage(f"Tool error: {e}. Nothing was retrieved. Do not answer this part from "
                             "memory: tell the student this source could not be checked right now.",
                             tool_call_id=call["id"], status="error", name=call.get("name"))
    # PII guard: roll numbers are stripped from tool output before the model
    # sees them, so they can never appear in an answer (defense in depth on
    # top of the ingest-time scrub).
    if isinstance(result, ToolMessage) and isinstance(result.content, str):
        result = result.model_copy(update={"content": scrub_roll_numbers(result.content)})
    write_tool_log(call, status, error, time.time() - t0)
    return result


@wrap_model_call
def grounding_check(request, handler):
    """Grounding enforcement on the final answer of a turn:
      * the answer must cite at least one retrieved source label;
      * figures and dates of companies must name their season, a trend answer must
        have looked at both past years and this one (seasons.check_answer);
      * every **bold** entity bullet must name something a retrieved passage
        mentions (or say it was not found), and on list-style answers each
        entity bullet must carry its own source.
    Any failure triggers ONE corrective regeneration per turn (never loops).
    Entity bullets still unsupported after that are stripped, with a note
    saying what was removed. Logs 'grounding_fix' / 'grounding_strip' events."""
    response = handler(request)
    messages = response.result if isinstance(response, ModelResponse) else [response]
    final = messages[-1] if messages else None
    if final is None or getattr(final, "tool_calls", None):
        return response  # intermediate step (tool calls pending) or empty response

    history = request.state.get("messages", [])
    sources = extract_sources(history)
    if not sources:
        return response
    tool_text = _tool_text(history)
    question = _latest_question(request.messages)
    answer = _message_text(final)

    problems = []
    if not answer_cites(answer, sources):
        problems.append("Your last answer did not cite any source label from the retrieved passages.")
    unsupported = unsupported_entities(answer, tool_text, question)
    if unsupported:
        problems.append("These items are presented as facts but NO retrieved passage mentions them: "
                        + ", ".join(unsupported) + ". For each one, either search for it by name or "
                        "state that it was not found in the records. Do not confirm it from memory.")
    uncited = uncited_entity_bullets(answer, sources, question)
    if uncited:
        problems.append("These list items have no source next to them: " + ", ".join(uncited)
                        + ". Cite the source label for each item.")
    wrong = unknown_figures(answer, tool_text, question)
    if wrong:
        problems.append("These figures are in NO retrieved passage: " + ", ".join(wrong)
                        + ". Copy each one again exactly as the passage writes it, commas included.")
    turn_msgs = current_turn(history)
    problems += check_answer(question, answer, extract_sources(turn_msgs), _tools_called(turn_msgs))
    if not problems:
        return response

    nudge_head = "Grounding check failed."
    turn = _turn_key(request.messages)
    already = (turn and _nudged_turns.get(turn, 0) >= 1) or any(
        nudge_head in _message_text(m) for m in (request.messages or []))
    if already:
        return _strip_response(response, final, tool_text, question)  # never loop: strip

    if turn:
        _nudged_turns[turn] = _nudged_turns.get(turn, 0) + 1
        if len(_nudged_turns) > 500:  # bound memory: keep the most recent turns
            for old in list(_nudged_turns)[:250]:
                _nudged_turns.pop(old, None)

    nudge = HumanMessage(content=(
        nudge_head + " " + " ".join(problems) + " Rewrite the answer, citing the source "
        "(e.g. Source: Internship portal 2026-27) for each factual claim, and do not add any new facts "
        "that are not in the retrieved passages."))
    _append_log({"ts": time.time(), "event": "grounding_fix", "status": "regenerated",
                 "sources": sorted(sources), "unsupported": unsupported, "uncited": uncited})
    retry = handler(request.override(messages=[*request.messages, nudge]))
    r_msgs = retry.result if isinstance(retry, ModelResponse) else [retry]
    r_final = r_msgs[-1] if r_msgs else None
    if r_final is None or getattr(r_final, "tool_calls", None):
        return retry  # the model chose to search again (e.g. for the named item)
    return _strip_response(retry, r_final, tool_text, question)


def _strip_response(response, final, tool_text: str, question: str = ""):
    """Response with unsupported entity bullets removed from the final message."""
    text, removed = strip_unsupported(_message_text(final), tool_text, question)
    wrong = unknown_figures(text, tool_text, question)
    if wrong:            # still there after the rewrite: never leave it looking certain
        text += ("\n\n_Please check on the portal: these figures could not be matched to the records: "
                 + ", ".join(wrong) + "._")
    if not removed and not wrong:
        return response
    _append_log({"ts": time.time(), "event": "grounding_strip", "removed": removed, "figures": wrong})
    new_final = final.model_copy(update={"content": text})
    if isinstance(response, ModelResponse):
        return ModelResponse(result=[*response.result[:-1], new_final],
                             structured_response=response.structured_response)
    return new_final
