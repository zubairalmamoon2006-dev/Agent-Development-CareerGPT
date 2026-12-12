"""CareerGPT Phase 3: FastAPI backend for the web UI.

  python server.py            # or: uvicorn server:app --port 8000

Endpoints (per the framework spec §1.5):
  GET  /health    collection counts + status (no auth)
  POST /chat      {session_id, message, resume_text?} -> SSE stream
                   events: tool (name+args), answer (text), sources, done, error
  POST /resume    multipart PDF -> {text} (extracted via pypdf, client keeps it
                   in session state and sends it back with each message)

session_id maps 1:1 onto the agent's thread_id, so web sessions get the same
per-session memory/isolation the CLI has (one thread_id = one conversation).
"""
from __future__ import annotations

import json
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from careergpt.agent import build_agent
from careergpt.bootstrap import ensure_index
from careergpt.middleware import _message_text, answer_sources, current_turn
from careergpt.store import get_collection
from careergpt.config import COLLECTIONS, CORS_ORIGIN_REGEX, CORS_ORIGINS

app = FastAPI(title="CareerGPT API", version="0.3.0")
# Local Vite origins plus whatever CORS_ORIGINS / CORS_ORIGIN_REGEX add.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX,
    allow_methods=["*"],
    allow_headers=["*"],
)

ensure_index()  # deployments: fetch the Chroma index if it is not on disk
agent = build_agent()  # one agent for the process; thread_id isolates sessions


class ChatReq(BaseModel):
    session_id: str | None = None
    message: str
    resume_text: str | None = None


@app.get("/health")
def health():
    counts = {}
    for key in COLLECTIONS:
        try:
            counts[key] = get_collection(key).count()
        except Exception as e:  # a missing collection should not 500 the probe
            counts[key] = f"error: {e}"
    return {"status": "ok", "model": __import__("careergpt.config", fromlist=["GEMINI_MODEL"]).GEMINI_MODEL,
            "collections": counts}


@app.post("/resume")
async def upload_resume(file: UploadFile = File(...)):
    """PDF -> plain text (same extraction run_cli.py uses). Client stores the
    text in session state; the agent only ever sees it when asked for
    personalized advice (resume gate)."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "only .pdf resumes are supported")
    from pypdf import PdfReader
    import io
    try:
        reader = PdfReader(io.BytesIO(await file.read()))
        text = "\n".join(p.extract_text() or "" for p in reader.pages)
    except Exception as e:
        raise HTTPException(400, f"could not read PDF: {e}")
    if not text.strip():
        raise HTTPException(422, "no extractable text (scanned image PDF?)")
    return {"text": text, "chars": len(text)}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat")
def chat(req: ChatReq):
    message = (req.message or "").strip()
    if not message:
        raise HTTPException(422, "message is empty")
    session_id = req.session_id or str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": session_id}}
    payload: dict = {"messages": [{"role": "user", "content": message}]}
    if req.resume_text:
        payload["uploaded_resume_text"] = req.resume_text

    def stream():
        seen = 0
        emitted: set[int] = set()  # guard: never emit the same message twice
        try:
            for state in agent.stream(payload, cfg, stream_mode="values"):
                msgs = state["messages"]
                if seen == 0:  # skip earlier turns' history: only this turn's messages
                    seen = len(msgs) - len(current_turn(msgs))
                for m in msgs[seen:]:
                    if id(m) in emitted:
                        continue
                    emitted.add(id(m))
                    for tc in getattr(m, "tool_calls", None) or []:
                        yield _sse("tool", {"name": tc["name"], "args": tc["args"]})
                    # Gemini returns content as a list of blocks, not a str
                    text = _message_text(m).strip() if m.type == "ai" else ""
                    if m.type == "ai" and not getattr(m, "tool_calls", None) and text:
                        # final (possibly grounding-rewritten) answer
                        yield _sse("answer", {"text": text})
                        yield _sse("sources", {"labels": sorted(answer_sources(msgs, text))})
                seen = len(msgs)
            yield _sse("done", {"session_id": session_id})
        except Exception as e:  # surface model/API errors to the UI, don't die silently
            msg = f"{type(e).__name__}: {e}"
            if len(msg) > 300:  # raw Gemini quota errors are pages long
                msg = msg[:300] + "…"
            yield _sse("error", {"message": msg})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
