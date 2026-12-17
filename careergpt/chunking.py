"""Keep every stored chunk inside the embedding model's token window.

A SentenceTransformer silently TRUNCATES input past ``max_seq_length`` (512
tokens for bge-base-en-v1.5, 256 for all-MiniLM-L6-v2): the tail of an
over-long chunk is still stored and shown to the model, but it never reaches
the vector, so a query about that tail cannot find it. Measured 2026-12-08 on
./chroma_db_bge: 75 of 39,414 chunks were over 512 tokens (policies 14 of 255,
blogs 49, resumes 12).

``split_passages`` is applied on every write (``store.upsert_passages`` and
``migrate_bge.py``), so a rebuild cannot reintroduce the problem. A passage
that fits is returned unchanged (same id, same text, same embedding). One that
does not is cut into pieces of at most ``TARGET_TOKENS``:

  * split on paragraph, then line, then sentence, then list-item / clause,
    then word boundaries, and only as a last resort on raw token offsets;
  * consecutive pieces share ~``OVERLAP_TOKENS`` of text;
  * the chunk's header -- policies' ``[Doc title | Section]`` line, or the
    leading ``Key: value`` lines of blog / resume / booklet chunks -- is
    repeated at the top of every piece, so each piece embeds with its context;
  * every metadata field is copied to every piece (doc_title, section,
    company, ... -- the gold labels in eval/ match on these), plus
    ``parent_id``, ``part`` and ``parts``;
  * ids become ``<id>#p<n>`` (n from 1), and a shipped embedding for a split
    passage is dropped so the pieces get embedded fresh.
"""
from __future__ import annotations

import re
from functools import lru_cache

# Pieces are packed to this many tokens (special tokens included), leaving
# headroom under a 512 window. Windows smaller than this (MiniLM: 256) use
# window - 32 instead; see _target().
TARGET_TOKENS = 480
OVERLAP_TOKENS = 48
# A header longer than this is not repeated (it would eat the piece budget).
MAX_HEADER_TOKENS = 120

_BRACKET_HEADER = re.compile(r"^\[[^\n]{1,300}\]$")
# "Company: X", "Round / Post Type: Y", "Original section: Z", "dates_original: ..."
_KV_LINE = re.compile(r"^[A-Za-z][\w /&().'-]{0,40}:\s?")
_KV_MAX_CHARS = 200          # a longer Key: value line is body (e.g. Candidates: ...)

# Boundaries tried in order; each regex matches the SEPARATOR between units.
_SEPARATORS = [
    re.compile(r"\n\s*\n"),                      # paragraph
    re.compile(r"\n"),                           # line
    re.compile(r"(?<=[.!?;])\s+"),               # sentence
    re.compile(r"(?<=[,)\]])\s+|\s+(?=\d+\)|[a-z]\)\s)"),  # list item / clause
    re.compile(r"\s+"),                          # word
]


@lru_cache(maxsize=4)
def tokenizer_for(model_name: str):
    """(tokenizer, max_seq_length) for a SentenceTransformer model -- the same
    tokenizer and limit the model applies when it encodes."""
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(model_name, device="cpu")
    return st.tokenizer, int(st.max_seq_length)


def count_tokens(tokenizer, text: str) -> int:
    """Tokens the model sees for ``text``, special tokens ([CLS]/[SEP]) included."""
    return len(tokenizer(text, add_special_tokens=True, truncation=False,
                         verbose=False)["input_ids"])


def _target(max_seq_length: int) -> int:
    return min(TARGET_TOKENS, max_seq_length - 32)


def split_header(text: str) -> tuple[str, str]:
    """(header, body). Header is the policies' bracket line, or the leading run of
    short ``Key: value`` lines (needs at least 2). Empty header if neither."""
    lines = text.split("\n")
    if lines and _BRACKET_HEADER.match(lines[0].strip()):
        return lines[0], "\n".join(lines[1:])
    n = 0
    while (n < len(lines) - 1 and len(lines[n]) <= _KV_MAX_CHARS
           and _KV_LINE.match(lines[n])):
        n += 1
    if n >= 2:
        return "\n".join(lines[:n]), "\n".join(lines[n:])
    return "", text


def _units(body: str, start: int, end: int, level: int) -> list[tuple[int, int]]:
    """Split body[start:end] into (start, end) spans at separator ``level``.
    Separators stay inside the span that precedes them, so concatenating spans
    reproduces the original text exactly."""
    sep = _SEPARATORS[level]
    out, cur = [], start
    for m in sep.finditer(body, start, end):
        if m.start() > cur:
            out.append((cur, m.end()))
            cur = m.end()
    if cur < end:
        out.append((cur, end))
    return out or [(start, end)]


def _hard_split(tokenizer, body, start, end, budget) -> list[tuple[int, int]]:
    """Last resort: cut on token offsets (e.g. 'ThisistocertifythatI,...')."""
    enc = tokenizer(body[start:end], add_special_tokens=False,
                    return_offsets_mapping=True, verbose=False)
    offs = enc["offset_mapping"]
    spans, i = [], 0
    while i < len(offs):
        j = min(i + budget, len(offs))
        s = start + offs[i][0]
        e = start + (offs[j][0] if j < len(offs) else end - start)
        spans.append((s, e))
        i = j
    if spans:
        spans[0] = (start, spans[0][1])
    return spans


def _atoms(tokenizer, body, start, end, budget, level=0) -> list[tuple[int, int]]:
    """Spans that each fit in ``budget`` body tokens, finest split needed only."""
    def ntok(s, e):
        return len(tokenizer(body[s:e], add_special_tokens=False, verbose=False)["input_ids"])
    if ntok(start, end) <= budget:
        return [(start, end)]
    if level >= len(_SEPARATORS):
        return _hard_split(tokenizer, body, start, end, budget)
    out = []
    for s, e in _units(body, start, end, level):
        out.extend(_atoms(tokenizer, body, s, e, budget, level + 1)
                   if ntok(s, e) > budget else [(s, e)])
    return out


def split_text(text: str, tokenizer, max_seq_length: int,
               target: int | None = None, overlap: int = OVERLAP_TOKENS) -> list[str]:
    """Return ``[text]`` if it fits the window, else header-prefixed pieces that
    each fit. Pure function of the text and tokenizer."""
    if count_tokens(tokenizer, text) <= max_seq_length:
        return [text]
    target = target or _target(max_seq_length)
    header, body = split_header(text)
    if header and count_tokens(tokenizer, header) > MAX_HEADER_TOKENS:
        header, body = "", text
    prefix = header.rstrip() + "\n" if header else ""
    # body budget: window minus header minus [CLS]/[SEP] minus join slack
    budget = target - (count_tokens(tokenizer, prefix) if prefix else 2) - 4
    atoms = _atoms(tokenizer, body, 0, len(body), budget)
    sizes = [len(tokenizer(body[s:e], add_special_tokens=False, verbose=False)["input_ids"])
             for s, e in atoms]

    pieces, i = [], 0
    while i < len(atoms):
        j, used = i, 0
        while j < len(atoms) and (j == i or used + sizes[j] <= budget):
            used += sizes[j]
            j += 1
        pieces.append((atoms[i][0], atoms[j - 1][1]))
        if j >= len(atoms):
            break
        # next piece starts with the trailing atoms of this one, up to `overlap`
        k, back = j, 0
        while (k - 1 > i and back + sizes[k - 1] <= overlap
               and back + sizes[k - 1] + sizes[j] <= budget):
            back += sizes[k - 1]
            k -= 1
        i = k

    out = []
    for s, e in pieces:
        chunk = body[s:e].strip()
        if not chunk:
            continue
        piece = prefix + chunk
        # token counts of joined text can differ by a token or two from the sum;
        # guarantee the window, never exceed it
        while count_tokens(tokenizer, piece) > max_seq_length:
            chunk = chunk[: int(len(chunk) * 0.9)]
            piece = prefix + chunk
        out.append(piece)
    return out


def split_passages(passages: list[dict], embeddings: list | None,
                   model_name: str) -> tuple[list[dict], list | None]:
    """Apply split_text to store-style passages ({"id", "text", **metadata}).

    Passages that fit pass through untouched with their embedding. When any
    passage is split, the returned embeddings list holds ``None`` for its
    pieces; callers embed those (store.upsert_passages does).
    """
    tok, max_len = tokenizer_for(model_name)
    out_p, out_e = [], []
    for idx, p in enumerate(passages):
        texts = split_text(p["text"], tok, max_len)
        emb = embeddings[idx] if embeddings is not None else None
        if len(texts) == 1:
            out_p.append(p)
            out_e.append(emb)
            continue
        for n, t in enumerate(texts, 1):
            out_p.append({**p, "id": f"{p['id']}#p{n}", "text": t,
                          "parent_id": p["id"], "part": n, "parts": len(texts)})
            out_e.append(None)
    return out_p, (out_e if embeddings is not None else None)
