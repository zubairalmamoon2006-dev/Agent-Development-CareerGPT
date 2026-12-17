"""ChromaDB access layer. The agent only talks to this module, so swapping in the
real indexed data later needs no agent changes as long as the contract holds
(see README: collection names, embedding model, metadata fields).

search_rows() is the ONE retrieval seam: store.search (what the tools format for
the model) and eval/retrieval.py (the free recall@k / MRR gate) both call it, so
the eval always measures exactly what the agent will see. With HYBRID_ENABLED=1
a BM25 keyword channel REORDERS the vector channel's own top-k (reciprocal rank
fusion) — the returned set is always exactly vector's top-k, so recall@k cannot
change, only the order the model sees the chunks in. With the flag off it is the
original pure-vector search. EXPAND_ENABLED=1 adds a second vector channel: the
query rewritten with any student abbreviation it carries spelled out ("Amex" ->
"American Express"), fused with the original by RRF. Unlike hybrid that one CAN
change which rows come back — it exists to fix queries whose abbreviation never
occurs in the indexed text.
"""
import re
import threading
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.utils import embedding_functions

from . import adaptive_k
from .chunking import split_passages
from .config import (ADAPTIVE_K_ENABLED, ADAPTIVE_POOL_K,
                     CHROMA_DIR, COLLECTIONS, EMBED_DEVICE, EMBED_MODEL,
                     EXPAND_ENABLED, FILTER_MIN_ROWS, HYBRID_ENABLED,
                     LIST_MAX_COMPANIES, LATEST_BOOST, LIST_POOL_K,
                     LIST_SNIPPET_CHARS, METADATA_FILTERS_ENABLED,
                     QUERY_PREFIX_ENABLED, RECENCY_COLLECTIONS,
                     RESUME_SMART_ENABLED, top_k_for)


# The model may call several tools at once; without the lock two threads load the
# embedding model / open the index together on the first question and both fail.
_OPEN_LOCK = threading.RLock()

# Collections below Chroma's sync threshold (1,000 records) have no index file of
# their own on disk. Once enough other collections were opened on the same client,
# searching such a one fails ("Error creating hnsw segment reader: Nothing found on
# disk"), so it gets a client to itself. "/." is the same folder; Chroma shares one
# client per path string, so the plain path would not be separate.
_OWN_CLIENT = {"policies"}


@lru_cache(maxsize=2)
def _client(own: bool = False):
    return chromadb.PersistentClient(path=CHROMA_DIR + ("/." if own else ""))


# --- query-side instruction ------------------------------------------------- #
# Some embedding models are trained so QUERIES carry a fixed instruction while
# PASSAGES must not. BGE's model card, footnote [1]: "If you need to search the
# relevant passages to a query, we suggest to add the instruction to the query
# ... In all cases, no instruction needs to be added to passages." Its FAQ 3
# recommends the instruction specifically for "short queries to find long
# related documents" -- exactly what the agent's search tools do.
#
# Chroma already separates the two sides: Collection.query(query_texts=...)
# calls ef.embed_query(), while adding documents calls ef(). The base
# embed_query() is literally `return self.__call__(input)` (chromadb/api/types.py),
# so models that need no instruction are unaffected by this subclass.
_QUERY_INSTRUCTIONS = {
    # English BGE models share one instruction (original and v1.5 alike).
    "bge-base-en": "Represent this sentence for searching relevant passages: ",
    "bge-large-en": "Represent this sentence for searching relevant passages: ",
    "bge-small-en": "Represent this sentence for searching relevant passages: ",
}


def _query_instruction(model_name: str) -> str:
    for stem, instruction in _QUERY_INSTRUCTIONS.items():
        if stem in model_name:
            return instruction
    return ""


# NOTE: the class deliberately keeps the inherited name()
# ("sentence_transformer"). chromadb validates that name against the config
# persisted in each collection (validate_embedding_function_conflict_on_get)
# and raises if it differs -- so renaming would break the live index and every
# teammate's unzipped chroma_db. Renaming would buy nothing anyway: chroma does
# not rebuild an EF from persisted config on get (it falls back to its own
# 384-dim default), so build_from_config would never run. What matters is that
# store.get_collection() always hands chroma THIS object, which is what makes
# embed_query() reachable.
class _EmbeddingFunction(embedding_functions.SentenceTransformerEmbeddingFunction):
    """SentenceTransformer EF that can apply the model's query instruction.

    The instruction is only applied when QUERY_PREFIX_ENABLED=1 (default 0).

    Documents go through ``__call__`` (no instruction); queries arriving as
    ``query_texts`` go through ``embed_query`` (instruction prefixed). Because
    the asymmetry lives here, search_rows(), eval/retrieval.py, trace_server.py
    and the probes all keep passing plain query text and stay correct.

    The EF must be handed to every get_collection() call -- store.get_collection
    does this -- because chroma falls back to its own 384-dim default when none
    is given, which would then fail loudly against a 768-dim index.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        instruction = _query_instruction(self.model_name)
        # The prefix is opt-in (config.QUERY_PREFIX_ENABLED, default off): BGE
        # scored better without it on the retrieval gate. Normalisation below
        # still follows the model, not the flag.
        self.query_instruction = instruction if QUERY_PREFIX_ENABLED else ""
        if instruction:
            # BGE's model card recommends unit-length vectors. Under chroma's
            # cosine space this cannot change ranking (cosine is scale
            # invariant), but it keeps the vectors valid if hnsw:space is ever
            # switched to inner product.
            self.normalize_embeddings = True

    def embed_query(self, input):
        if not self.query_instruction:
            return super().embed_query(input)   # base: falls back to __call__
        texts = [input] if isinstance(input, str) else list(input)
        return self([self.query_instruction + t for t in texts])


@lru_cache(maxsize=1)
def _embedder():
    return _EmbeddingFunction(model_name=EMBED_MODEL, device=EMBED_DEVICE)


def get_collection(key: str):
    """key is one of COLLECTIONS: blogs | booklets | resumes | policies."""
    with _OPEN_LOCK:
        return _client(key in _OWN_CLIENT).get_or_create_collection(
            name=COLLECTIONS[key],
            embedding_function=_embedder(),
            metadata={"hnsw:space": "cosine"},  # cosine similarity, as in the design doc
        )


def upsert_passages(key: str, passages: list[dict], embeddings: list | None = None) -> None:
    """Helper for the indexing team. Each passage:
    {"id": str, "text": str, "source": str, ...extra scalar metadata (year, company, domain)}
    `embeddings` may be passed when they were produced by EMBED_MODEL (verified by ingest.py);
    omit it and Chroma embeds the text itself.
    """
    # Never store a chunk longer than the model's token window: the encoder
    # would silently truncate it and its tail would be unsearchable. Fitting
    # passages pass through unchanged; over-long ones become header-prefixed
    # pieces (<id>#p<n>) with the same metadata. See careergpt/chunking.py.
    passages, embeddings = split_passages(passages, embeddings, EMBED_MODEL)
    if embeddings is not None and any(e is None for e in embeddings):
        todo = [i for i, e in enumerate(embeddings) if e is None]
        fresh = _embedder()([passages[i]["text"] for i in todo])
        embeddings = list(embeddings)
        for i, e in zip(todo, fresh):
            embeddings[i] = e
    col = get_collection(key)
    # Chroma caps a single upsert batch (~5461 rows); chunk to stay under it.
    B = 5000
    for i in range(0, len(passages), B):
        chunk = passages[i:i + B]
        emb = embeddings[i:i + B] if embeddings is not None else None
        col.upsert(
            ids=[p["id"] for p in chunk],
            documents=[p["text"] for p in chunk],
            embeddings=emb,
            metadatas=[
                {**{k: v for k, v in p.items() if k not in ("id", "text")}, "collection": key}
                for p in chunk
            ],
        )
    _bm25_cache.pop(key, None)  # keyword index no longer matches this collection


def delete_where(key: str, where: dict) -> int:
    """Delete matching passages (e.g. {'dummy': True}); returns how many ids matched."""
    col = get_collection(key)
    ids = col.get(where=where)["ids"]
    if ids:
        col.delete(ids=ids)
        _bm25_cache.pop(key, None)
    return len(ids)


# --------------------------------------------------------------------------- #
# hybrid search: vector channel + BM25 keyword channel, fused with reciprocal
# rank fusion. Only active when config.HYBRID_ENABLED; the flag-off path in
# search_rows() below is the original pure-vector behaviour, unchanged.
# --------------------------------------------------------------------------- #

_TOKEN = re.compile(r"[a-z0-9]+")
_RRF_K = 60  # RRF smoothing constant (Cormack et al. 2009)
# Channel weights for the fusion above (vector, BM25) — see _rrf docstring.
# Under CONSTRAINED fusion the returned set is always vector's top-k, so recall
# cannot change with these values (verified: 0.8571 at every ratio tested) —
# they only order the set. RRF is scale-invariant, so only the ratio matters:
# measured MRR is 0.6976 at ratio 0.5, rises to 0.7676 at r=2, and plateaus at
# 0.7629 from r=3 to r=16. This sits inside that plateau rather than on the peak.
_RRF_W_VEC = 1.0
_RRF_W_BM25 = 4.0

# Channel weights for query-expansion fusion (original query, expanded query);
# only read when EXPAND_ENABLED. Chosen on the abbreviation gate — 7 questions
# that fail today plus 3 that already work: 1:2 fixes 6/7 with no regression on
# the 3, while weighting the original higher (2:1) fixes 0/7, because the
# expanded channel is the only one that can reach the gold chunk. RRF is
# scale-invariant, so only the ratio matters; higher expansion ratios (up to
# 64:1) scored no better than 1:2 on that set, and 1:1 scored worse (MRR 0.55
# vs 0.77) because rows both queries agree on then outrank gold that only the
# expansion finds.
_RRF_W_ORIG = 1.0
_RRF_W_EXP = 2.0

# key -> (row count at build time, BM25Okapi, ids aligned with its corpus)
_bm25_cache: dict[str, tuple] = {}


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def _bm25_index(key: str):
    """Keyword index over a collection's documents, built lazily and cached.

    Derived entirely from data already in Chroma (nothing new to share with
    teammates). Invalidated when this process writes to the collection, and
    rebuilt if the row count changes (another process ingested). The rank_bm25
    import is lazy so pure-vector mode never needs the dependency.
    """
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as e:  # flag is on but the dependency was never installed
        raise RuntimeError(
            "HYBRID_ENABLED=1 needs rank_bm25. Run "
            "`pip install -r requirements.txt` (or `pip install rank-bm25`), "
            "or set HYBRID_ENABLED=0 to stay on pure vector search."
        ) from e
    col = get_collection(key)
    n = col.count()
    hit = _bm25_cache.get(key)
    if hit is not None and hit[0] == n:
        return hit[1], hit[2]
    data = col.get(include=["documents"])
    ids = data["ids"]
    corpus = [_tokenize(d) for d in data["documents"]]
    index = BM25Okapi(corpus) if any(corpus) else None
    _bm25_cache[key] = (n, index, ids)
    return index, ids


def _bm25_ranks(key: str, query: str, limit: int, allowed: set | None = None) -> list[str]:
    """Ids matching the query's terms, best BM25 score first (positive only).

    `allowed` restricts the output to an id set (the vector channel's top-k in
    constrained fusion) — the caller intersects rather than this function
    filtering, so the caller's set can never be changed here.
    """
    index, ids = _bm25_index(key)
    if index is None:
        return []
    scores = np.asarray(index.get_scores(_tokenize(query)))
    out: list[str] = []
    for i in np.argsort(scores)[::-1]:
        if scores[i] <= 0:
            break
        if allowed is not None and ids[i] not in allowed:
            continue
        out.append(ids[i])
        if len(out) >= limit:
            break
    return out


def _rrf(channels: list[list[str]], weights: list[float], k: int) -> list[str]:
    """Weighted reciprocal rank fusion: score = sum_c w_c / (RRF_K + rank_c).

    Two callers, two different invariants. In constrained hybrid fusion both
    channels rank the SAME ids (the vector channel's top-k), so this can only
    permute that set — never add or drop a row. In query-expansion fusion the
    channels rank DIFFERENT ids (original query vs abbreviated rewrite), so rows
    may enter from the expanded channel; the original's weight keeps a row both
    queries agree on above a row only the expansion found.

    BM25 outranks the vector channel in the hybrid case because within an already
    correct set the keyword match is the better tie-breaker: on
    eval/questions.jsonl it lifts the first relevant chunk to rank 1 on 25 of 36
    gold groups (vector alone: 20). Ties keep channel order (vector first), so a
    row the keyword channel has no opinion on holds its vector position."""
    scores: dict[str, float] = {}
    for w, ch in zip(weights, channels):
        for rank, cid in enumerate(ch, 1):
            scores[cid] = scores.get(cid, 0.0) + w / (_RRF_K + rank)
    return sorted(scores, key=lambda cid: -scores[cid])[:k]


def _vector_rows(res: dict) -> list[dict]:
    """Chroma query result -> rows; skips stale rows with no document."""
    rows = []
    for cid, d, m, dist in zip(res["ids"][0], res["documents"][0],
                               res["metadatas"][0], res["distances"][0]):
        if not d:
            continue
        rows.append({"id": cid, "document": d, "metadata": m or {},
                     "similarity": 1 - dist})
    return rows


# --------------------------------------------------------------------------- #
# abbreviation expansion: students write "amex", the index says "American
# Express". Word-boundary count over all 39,414 indexed chunks decides both the
# entry and its scope, per collection:
#   abbrev count == 0    -> the abbreviation carries no signal here, so
#                           spelling it out cannot discard a working match;
#   full form count >=10 -> the full form is attested here, so the rewritten
#                           query actually lands on chunks.
# Both numbers must hold IN THAT COLLECTION, which is why scoping is per
# collection and not global. `gs` is the reason: 0 occurrences in blogs (34 for
# "goldman sachs") but 28 in the booklets where it means General Studies (UPSC)
# and 3 in resumes where it is Seth GS Medical College / GS Works — same three
# letters, different organisations. `amex` fails the same test in booklets (2)
# and resumes (4), so it too is blogs-only.
#
# Re-audit when the corpus grows (teammates are still sending booklet chunks):
# the criterion is a count over indexed text, so new chunks containing an
# abbreviation in a collection it is scoped out of are exactly what to look for.
# --------------------------------------------------------------------------- #

_ALIASES: dict[str, tuple[str, set[str]]] = {
    "amex": ("American Express", {"blogs"}),
    "gs":   ("Goldman Sachs",    {"blogs"}),
    "bofa": ("Bank of America",  {"blogs"}),
    "mck":  ("McKinsey",         {"blogs", "resumes"}),
    "bcg":  ("Boston Consulting", {"blogs"}),
    "cts":  ("Cognizant",        {"blogs"}),
}


def _expand_query(query: str, key: str) -> str | None:
    """Query with student abbreviations spelled out, or None if none applies.

    Case-insensitive, whole-word, only in the collections the alias is scoped to
    (`gs` inside "msgs" must not fire). The caller never replaces the original
    query with this: it embeds both and fuses them, so a wrong expansion costs
    rank rather than removing the evidence the user's own words produced.
    """
    out, fired = query, False
    for ab, (full, keys) in _ALIASES.items():
        if key not in keys:
            continue
        new = re.sub(rf"\b{re.escape(ab)}\b", full, out, flags=re.IGNORECASE)
        if new != out:
            out, fired = new, True
    return out if fired else None


def resolve_k(key: str, query: str, where: dict | None = None,
              alt: str | None = None) -> int:
    """Chunks a search returns when the caller gives no k.

    ADAPTIVE_K_ENABLED=0 -> the fixed config.top_k_for(key).
    ADAPTIVE_K_ENABLED=1 -> adaptive_k.choose_k: query type + how sharply the
    cosine scores of a vector pool drop. When abbreviation expansion fires, the
    rewritten query is scored too (max per chunk): "amex" alone matches nothing,
    so its own scores say nothing about how many chunks the question needs."""
    fixed = top_k_for(key)
    if not ADAPTIVE_K_ENABLED or key not in adaptive_k.POLICY:
        return fixed
    col = get_collection(key)
    pool = max(ADAPTIVE_POOL_K, adaptive_k.max_k(key))
    best: dict[str, float] = {}
    for q in (query, alt) if alt else (query,):
        for r in _vector_rows(col.query(query_texts=[q], n_results=pool, where=where)):
            best[r["id"]] = max(best.get(r["id"], -1.0), r["similarity"])
    return adaptive_k.choose_k(key, query, list(best.values()), fixed)


def _is_latest(meta: dict) -> bool:
    v = meta.get("is_latest")
    return v is True or str(v).strip().lower() in ("true", "1", "yes")


def _vector_topk(col, key: str, text: str, k: int, n: int,
                 where: dict | None) -> list[dict]:
    """Vector top-k. For RECENCY_COLLECTIONS (policies) the pool is widened and
    rows with is_latest=True get LATEST_BOOST added to their ranking score, so
    the current version of a yearly notice beats an older, shorter near-copy
    (FIXES_LOG #12). `similarity` on each row stays the raw cosine."""
    if key not in RECENCY_COLLECTIONS or LATEST_BOOST <= 0:
        return _vector_rows(col.query(query_texts=[text], n_results=min(k, n),
                                      where=where))
    pool = _vector_rows(col.query(query_texts=[text],
                                  n_results=min(max(3 * k, ADAPTIVE_POOL_K), n),
                                  where=where))
    pool.sort(key=lambda r: r["similarity"]
              + (LATEST_BOOST if _is_latest(r["metadata"]) else 0.0),
              reverse=True)
    return pool[:k]


def _version_tag(meta: dict) -> str:
    """' season=2026-27 latest=yes' for versioned documents, so the model can
    tell the current notice from an older year's copy."""
    parts = []
    if meta.get("season"):
        parts.append(f"season={meta['season']}")
    if "is_latest" in meta:
        parts.append(f"latest={'yes' if _is_latest(meta) else 'no'}")
    return (" " + " ".join(parts)) if parts else ""


def search_rows(key: str, query: str, k: int | None = None,
                where: dict | None = None) -> list[dict]:
    """Top-k rows for one collection as dicts: {id, document, metadata, similarity}.

    k=None lets resolve_k() decide: adaptive per query (ADAPTIVE_K_ENABLED=1,
    see careergpt/adaptive_k.py) or the collection's fixed config.top_k_for(key).

    The single retrieval path (see module docstring): store.search formats these
    for the model, eval/retrieval.py scores them — so the free recall@k gate
    always measures exactly what the agent will see. `similarity` is cosine in
    every case.

    HYBRID_ENABLED=0 -> pure vector top-k (the original behaviour).

    HYBRID_ENABLED=1 -> CONSTRAINED fusion: the vector channel alone picks WHICH
    k rows are returned, and the BM25 channel only reorders them within that
    set. The set is therefore always exactly vector's top-k, so recall@k cannot
    differ from pure vector by construction — the flag can only change the order
    the model sees the chunks in (measured: MRR 0.70 -> 0.76, recall unchanged
    at 0.86 on eval/questions.jsonl).

    An earlier unconstrained variant let BM25 push rows in from outside vector's
    top-k; on the free gate its recall matched, but it displaced a relevant row
    out of top-5 on one real agent query (eval `policy_01`, term 'portal' moved
    rank 5 -> 6) for no measurable recall gain anywhere. Reordering-only keeps
    the gains and makes that failure mode impossible.

    EXPAND_ENABLED=1 -> a second vector channel. If the query carries an
    abbreviation the corpus spells out in full (see _ALIASES), that rewrite is
    embedded too and the two top-k sets are fused (RRF, original : expanded =
    1 : 2). This is the one flag here that CAN change which rows come back: it
    exists because "amex" occurs in 0 indexed chunks while "american express"
    occurs in 118, so the original query has nothing to match and the rewrite is
    the only channel that can retrieve. Fusing rather than replacing keeps the
    user's own words in the running — a row both queries agree on outscores one
    only the expansion found.
    """
    if key == "resumes" and RESUME_SMART_ENABLED:
        # Resume-only path: metadata filters, fallback, grouping by resume and
        # short-form expansion (careergpt/resume_search.py). Every other
        # collection continues below, unchanged. k=None -> top_k_for("resumes").
        from .resume_search import search_resume_rows
        return search_resume_rows(query, k=k, where=where)
    col = get_collection(key)
    n = col.count()
    if n == 0:
        return []
    alt = _expand_query(query, key) if EXPAND_ENABLED else None
    if k is None:
        k = resolve_k(key, query, where, alt=alt)
    vrows = _vector_topk(col, key, query, k, n, where)
    if alt and vrows:
        erows = _vector_topk(col, key, alt, k, n, where)
        if erows:
            # Shared ids keep the ORIGINAL row: `similarity` should describe the
            # query the caller actually asked, not the rewritten one.
            pos = {r["id"]: r for r in erows}
            pos.update({r["id"]: r for r in vrows})
            order = _rrf([[r["id"] for r in vrows], [r["id"] for r in erows]],
                         [_RRF_W_ORIG, _RRF_W_EXP], k=k)
            vrows = [pos[cid] for cid in order if cid in pos]
    if not HYBRID_ENABLED or not vrows:
        return vrows

    # Reorder vector's own top-k with the keyword channel. Restricted to the ids
    # vector already chose: BM25 can promote or demote within the set, never add.
    # When expansion fired the keyword channel searches the rewritten query too —
    # "amex" matches nothing in the index, so BM25 on the original would be a
    # no-op exactly where the keyword channel could help most.
    v_ids = [r["id"] for r in vrows]
    kw = _bm25_ranks(key, alt or query, len(v_ids), allowed=set(v_ids))
    order = _rrf([v_ids, kw], [_RRF_W_VEC, _RRF_W_BM25], k=len(v_ids))
    pos = {r["id"]: r for r in vrows}
    return [pos[cid] for cid in order if cid in pos]


def search(key: str, query: str, k: int | None = None, where: dict | None = None) -> str:
    """Top-k search in one collection, formatted for the LLM.

    With no explicit `where`, blogs and policies apply the filters the query
    states (filtered_search_rows) and say so in a first line."""
    if get_collection(key).count() == 0:
        return f"No results: the '{key}' collection is empty (data not indexed yet)."
    note = ""
    if where is None:
        rows, applied, dropped = filtered_search_rows(key, query, k)
        note = _query_filter_note(key, applied, dropped)
    else:
        rows = search_rows(key, query, k, where)
    if not rows:
        return f"No relevant passages found in '{key}'."
    return (note + "\n\n" if note else "") + "\n\n".join(
        f"[{i}] source={r['metadata'].get('source', 'unknown')}"
        f"{_version_tag(r['metadata']) if key in RECENCY_COLLECTIONS else ''} "
        f"similarity={r['similarity']:.2f}\n{r['document']}"
        for i, r in enumerate(rows, 1)
    )


# --------------------------------------------------------------------------- #
# list mode: "which firms ...", "list all companies that ...". A normal top-k
# returns the k most similar CHUNKS, and one firm with many posts (shortlists,
# test updates, JAF reminders) fills most of them, so a broad question named 3
# firms out of the ~28 the index holds for it. List mode searches a wide pool
# through the same search_rows() path, then keeps the best chunk per company.
# --------------------------------------------------------------------------- #

# Words that do not tell two firms apart: legal suffixes, geography and generic
# finance nouns ("Graviton Research Capital LLP" and "Graviton" are one firm).
_COMPANY_NOISE = {
    "private", "pvt", "limited", "ltd", "llp", "llc", "inc", "the", "india",
    "indian", "co", "corp", "corporation", "company", "group", "capital",
    "research", "securities", "trading", "technologies", "technology",
    "services", "solutions", "global", "and", "hong", "kong", "singapore",
    "london", "uk", "usa", "us",
}


def company_key(name: str) -> str:
    """Normalised company name for de-duplication ("D.E. Shaw" == "DE Shaw").

    Parentheticals are dropped, dots removed (so "D.E." becomes "de"), noise
    words (and geography such as "Hong Kong") removed, plurals folded, and the
    first two remaining words kept. If every word is
    noise (e.g. "Indian Oil" keeps "oil"; "Capital Group" keeps nothing) the
    plain lower-cased name is used, so no company collapses into an empty key.
    """
    raw = re.sub(r"[\(\[].*?[\)\]]", " ", name or "").replace(".", "").lower()
    words = _TOKEN.findall(raw)
    # Plural folding: "Dynamic Technologies Labs" == "Dynamic Technology Lab".
    kept = [w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in words if w not in _COMPANY_NOISE]
    return " ".join(kept[:2]) or " ".join(words) or (name or "").strip().lower()


_known_companies_cache: dict[str, tuple[int, frozenset]] = {}


def known_company_keys(key: str = "blogs") -> frozenset:
    """company_key() of every company in a collection's metadata (cached,
    rebuilt when the row count changes). Lets the grounding check tell a firm
    name ("Citadel") from a label ("Eligibility") in an answer."""
    try:
        col = get_collection(key)
        n = col.count()
    except Exception:
        return frozenset()
    hit = _known_companies_cache.get(key)
    if hit is not None and hit[0] == n:
        return hit[1]
    names = {(m or {}).get("company") for m in col.get(include=["metadatas"])["metadatas"]} if n else set()
    keys = frozenset(company_key(c) for c in names if c)
    _known_companies_cache[key] = (n, keys)
    return keys


def search_companies(key: str, query: str, where: dict | None = None,
                     pool_k: int | None = None,
                     max_companies: int | None = None) -> str:
    """List-mode search formatted for the LLM: one chunk per distinct company.

    Pulls `pool_k` rows (config.LIST_POOL_K, default 100) through search_rows()
    -- the same vector + hybrid + expansion path as a normal search -- and keeps
    the highest-ranked chunk for each company until `max_companies`
    (config.LIST_MAX_COMPANIES, default 25). Each chunk is trimmed to
    LIST_SNIPPET_CHARS; blog chunks start with their Company / Post Type / Role /
    Year / Stipend header, so the trimmed text keeps the facts a list needs.
    """
    pool_k = pool_k or LIST_POOL_K
    max_companies = max_companies or LIST_MAX_COMPANIES
    if get_collection(key).count() == 0:
        return f"No results: the '{key}' collection is empty (data not indexed yet)."
    rows = search_rows(key, query, pool_k, where)
    picked: dict[str, dict] = {}
    for r in rows:
        name = r["metadata"].get("company") or "Unknown"
        ck = company_key(name)
        if ck not in picked:
            picked[ck] = r
            if len(picked) >= max_companies:
                break
    if not picked:
        return f"No relevant passages found in '{key}'."
    blocks = []
    for i, r in enumerate(picked.values(), 1):
        doc = r["document"]
        if len(doc) > LIST_SNIPPET_CHARS:
            doc = doc[:LIST_SNIPPET_CHARS].rstrip() + " ..."
        blocks.append(f"[{i}] company={r['metadata'].get('company', 'Unknown')} "
                      f"source={r['metadata'].get('source', 'unknown')} "
                      f"similarity={r['similarity']:.2f}\n{doc}")
    header = (f"LIST MODE: {len(picked)} distinct companies from the {len(rows)} "
              f"most relevant '{key}' passages (best passage per company). Check each "
              f"passage's role/post text before including that company in an answer.")
    return header + "\n\n" + "\n\n".join(blocks)


# --------------------------------------------------------------------------- #
# company mode for resumes: "what projects should I have for an Amex internship?"
# A plain top-k for "American Express internship projects" is won by whichever
# domain has the most chunks that MENTION the firm. For Amex that is Analytics
# (its resumes describe Amex work), while the Software resume for Amex lists
# course projects that never say "American Express", so the SWE track vanished
# from the answer (2026-12-08, trace q_20261208_170312). The company is in the
# metadata of every chunk, so filter on it and take the best chunks per domain.
# --------------------------------------------------------------------------- #
_resume_company_cache: tuple[int, dict] | None = None


def _fold(words: list[str]) -> list[str]:
    # same plural folding as company_key, so "express" matches key "expres"
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


# Company names that are also ordinary words in student questions ("resume
# patterns", "strategy roles", "visa for MS"): never treated as a company mention.
_GENERIC_COMPANY_NAMES = {"air", "jump", "strategy", "pattern", "elevation", "tower",
                          "shell", "cam", "len", "turing", "visa", "nk", "png", "ola"}


def _name_tokens(name: str) -> str:
    """Folded, noise-free word sequence of a company name, e.g.
    "American Express India Pvt. Ltd. (AEIPL)" -> "american expres"."""
    raw = re.sub(r"[\(\[].*?[\)\]]", " ", name or "").replace(".", "").lower()
    return " ".join(w for w in _fold(_TOKEN.findall(raw)) if w not in _COMPANY_NOISE)


def _resume_companies() -> dict[str, set[str]]:
    """name word sequence -> raw `company` values in the resumes collection (cached)."""
    global _resume_company_cache
    col = get_collection("resumes")
    n = col.count()
    if _resume_company_cache and _resume_company_cache[0] == n:
        return _resume_company_cache[1]
    out: dict[str, set[str]] = {}
    for m in (col.get(include=["metadatas"])["metadatas"] if n else []):
        name = (m or {}).get("company")
        toks = _name_tokens(name) if name else ""
        if toks and len(toks) >= 3 and toks not in _GENERIC_COMPANY_NAMES:
            out.setdefault(toks, set()).add(name)
    _resume_company_cache = (n, out)
    return out


def companies_in_query(query: str) -> dict[str, set[str]]:
    """Resume-repository companies the query names (abbreviations expanded): every
    non-noise word of the company name must appear, in order, as whole words.
    Longest names first, so "icici bank" wins over a bare "icici"."""
    q = query
    for ab, (full, _keys) in _ALIASES.items():
        q = re.sub(r"\b" + re.escape(ab) + r"\b", full, q, flags=re.IGNORECASE)
    toks = " " + " ".join(_fold(_TOKEN.findall(q.replace(".", "").lower()))) + " "
    found: dict[str, set[str]] = {}
    for key, names in sorted(_resume_companies().items(), key=lambda kv: -len(kv[0])):
        if f" {key} " not in toks:
            continue
        if any(f" {key} " in f" {other} " for other in found):
            continue  # "icici" inside an already matched "icici bank"
        found[key] = names
    return found


# --------------------------------------------------------------------------- #
# metadata filters for resumes. "ml projects of students who got analytics
# internships in 2025-26" used to be a plain top-10 over all 8k chunks: 9 of 10
# came from placement resumes or other years (trace q_20261208_182608), and the
# answer led with an LLM/RAG item from a 2026-27 PLACEMENT resume. Every chunk
# carries recruitment_type, recruitment_cycle, repository_domain and entry_type,
# so what the question states is applied as a filter, relaxed only if too few
# chunks match (and the relaxation is announced to the model).
# --------------------------------------------------------------------------- #
_YEAR_RE = re.compile(r"\b20(\d{2})\s*[-/–]\s*(?:20)?(\d{2})\b")

# phrase -> repository_domain values. Matched on whole words, lower-cased.
_DOMAIN_WORDS: list[tuple[str, list[str]]] = [
    (r"analytics?|data scien\w*|data analy\w*|business analy\w*", ["Analytics"]),
    (r"software|swe|sde|developer|software engineer\w*", ["Software"]),
    (r"quant\w*|trading", ["Quant"]),
    (r"consult\w*", ["Consult", "Strategy"]),
    (r"finance|financial|banking|investment bank\w*", ["Finance"]),
    (r"core (?:engineering|roles?|domains?|internships?|jobs?|companies|sector)|mechanical|electrical|chemical|civil|metallurg\w*", ["Core"]),
    (r"product management|product manager|\bpm\b", ["Product Management"]),
    (r"fmcg|supply chain", ["FMCG", "FMCG- Supply Chain"]),
    (r"design (?:roles?|domains?|internships?|jobs?)|ui/?ux|ux|product design", ["Design"]),
]
_ENTRY_WORDS: list[tuple[str, list[str]]] = [
    (r"projects?", ["project", "research", "hackathon"]),
    (r"pors?|positions? of responsibility", ["por"]),
    (r"skills?", ["skills"]),
]


def resume_filters(query: str) -> list[tuple[str, dict, str]]:
    """(name, chroma clause, human label) for every attribute the query states,
    MOST important first: year, then internship/placement, then domain, then
    entry type. Ranking prefers chunks that match more of the leading filters."""
    q = (query or "").lower()
    out: list[tuple[str, dict, str]] = []
    years = sorted({f"20{a}-{b}" for a, b in _YEAR_RE.findall(q)
                    if int(b) == (int(a) + 1) % 100})
    if years:
        out.append(("year", {"recruitment_cycle": {"$in": years}}, ", ".join(years)))
    intern = re.search(r"\bintern(?:ship)?s?\b", q)
    place = re.search(r"\bplacements?\b|\bplaced\b|\bfull[- ]time\b", q)
    if bool(intern) != bool(place):
        t = "internship" if intern else "placement"
        out.append(("type", {"recruitment_type": t}, t))
    domains: list[str] = []
    for pat, vals in _DOMAIN_WORDS:
        if re.search(rf"\b(?:{pat})\b", q):
            domains += [v for v in vals if v not in domains]
    if domains:
        out.append(("domain", {"repository_domain": {"$in": domains}}, " / ".join(domains)))
    for pat, vals in _ENTRY_WORDS:
        if re.search(rf"\b(?:{pat})\b", q):
            out.append(("entry_type", {"entry_type": {"$in": vals}}, "/".join(vals)))
            break
    return out


_FILTER_FIELD = {"year": "recruitment_cycle", "type": "recruitment_type",
                 "domain": "repository_domain", "entry_type": "entry_type"}


def _and(clauses: list[dict]) -> dict | None:
    return None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _mismatches(meta: dict, filters: list[tuple[str, dict, str]]) -> list[str]:
    """Human-readable ways a chunk differs from what the question asked."""
    out = []
    for name, clause, _label in filters:
        field = _FILTER_FIELD[name]
        want = clause[field]
        ok = meta.get(field) in want["$in"] if isinstance(want, dict) else meta.get(field) == want
        if not ok:
            if name == "year":
                out.append(f"other year: {meta.get(field)}")
            elif name == "type":
                out.append(f"{meta.get(field)}, not {want}")
            elif name == "domain":
                out.append(f"other domain: {meta.get(field)}")
            # a non-project entry is not worth flagging to the student
    return out


def _tiered_rows(query: str, base: list[dict], filters: list[tuple[str, dict, str]],
                 k: int) -> list[tuple[dict, list[str]]]:
    """Up to k rows, best matches first. Tier 0 matches every filter; each next
    tier gives up the LEAST important remaining filter (entry type, then domain,
    then internship/placement, then year). Rows are never dropped for not
    matching: they just come after every row that matches more."""
    seen: set[str] = set()
    out: list[tuple[dict, list[str]]] = []
    for n_kept in range(len(filters), -1, -1):
        where = _and(base + [c for _, c, _ in filters[:n_kept]])
        for r in search_rows("resumes", query, k, where):
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            out.append((r, _mismatches(r["metadata"], filters)))
            if len(out) >= k:
                return out
    return out


def _fmt_tiered(rows: list[tuple[dict, list[str]]], start: int = 1) -> list[str]:
    blocks = []
    for i, (r, miss) in enumerate(rows, start):
        tag = f" match=PARTIAL ({'; '.join(miss)})" if miss else ""
        blocks.append(f"[{i}] source={r['metadata'].get('source', 'unknown')} "
                      f"similarity={r['similarity']:.2f}{tag}\n{r['document']}")
    return blocks


def _filter_note(filters: list[tuple[str, dict, str]],
                 rows: list[tuple[dict, list[str]]]) -> str:
    asked = ", ".join(f"{n} = {lbl}" for n, _, lbl in filters if n != "entry_type")
    if not asked:
        return ""
    n_exact = sum(1 for _, m in rows if not m)
    note = (f"The student asked about: {asked}. {n_exact} of {len(rows)} passages match all "
            f"of it and come first.")
    if n_exact < len(rows):
        note += (" Passages tagged match=PARTIAL differ as stated in the tag. Answer from "
                 "the full matches first; put any PARTIAL material LAST, under its own "
                 "label such as 'From other years:' or 'From placement resumes:', and "
                 "never present it as matching the year, internship/placement or domain asked.")
    return note


# Company mode budget: each domain gets passages in proportion to how many of the
# firm's resumes it holds (clamped), and no single resume may fill a domain.
COMPANY_MIN_PER_DOMAIN = 2
COMPANY_MAX_PER_DOMAIN = 5
COMPANY_MAX_PER_RESUME = 2


def _resume_key(row: dict) -> str:
    m = row.get("metadata") or {}
    return m.get("resume_id") or row["id"].split("_E", 1)[0]


def _text_key(doc: str) -> str:
    """Normalised chunk text: the same resume indexed twice (re-upload, or filed under
    two domains) differs only in spacing/punctuation ("Dec'22" vs "Dec '22") or in
    its header fields (title/organization parsed differently), so compare the
    description lines only, falling back to the whole text when there are none."""
    lines = (doc or "").splitlines()
    body = [l for l in lines if not re.match(r"^\s*[A-Za-z_ ]{2,30}:\s", l)]
    norm = lambda xs: re.sub(r"[^a-z0-9]+", "", " ".join(xs).lower())
    return norm(body) or norm(lines)


def _pick_diverse(rows: list[tuple[dict, list[str]]], n: int,
                  seen_text: set[str]) -> list[tuple[dict, list[str]]]:
    """Up to n rows, keeping tier order: drop text already shown, take one chunk per
    resume first, then allow up to COMPANY_MAX_PER_RESUME per resume."""
    pool = []
    for r, miss in rows:
        t = _text_key(r.get("document", ""))
        if t in seen_text:
            continue
        seen_text.add(t)
        pool.append((r, miss))
    picked: list[int] = []
    per: dict[str, int] = {}
    for cap in (1, COMPANY_MAX_PER_RESUME):
        for i, (r, _m) in enumerate(pool):
            if len(picked) >= n:
                break
            key = _resume_key(r)
            if i in picked or per.get(key, 0) >= cap:
                continue
            picked.append(i)
            per[key] = per.get(key, 0) + 1
    # unpicked texts may be shown by another domain later
    for i, (r, _m) in enumerate(pool):
        if i not in picked:
            seen_text.discard(_text_key(r.get("document", "")))
    picked.sort(key=lambda i: (len(pool[i][1]), i))
    return [pool[i] for i in picked]


def _years(ys: set) -> str:
    return ", ".join(sorted(y for y in ys if y)) or "year unknown"


def search_resumes(query: str, k: int | None = None, per_domain: int | None = None,
                   max_domains: int = 5) -> str:
    """The resume tool's search: company mode and/or ranked metadata filters.

    per_domain=None sizes each company-mode domain by its resume count
    (COMPANY_MIN/MAX_PER_DOMAIN); an int forces that many passages per domain."""
    col = get_collection("resumes")
    if col.count() == 0:
        return "No results: the 'resumes' collection is empty (data not indexed yet)."
    found = companies_in_query(query)
    names = sorted(set().union(*found.values())) if found else []
    filters = resume_filters(query)

    if names:
        from collections import Counter
        company = [{"company": {"$in": names}}]
        metas = col.get(where=company[0], include=["metadatas"])["metadatas"]
        # domain -> recruitment type -> {resume ids}, plus years seen
        by_domain: dict[str, dict[str, set]] = {}
        years: dict[tuple[str, str], set] = {}
        for m in metas:
            d = m.get("repository_domain") or "Other"
            t = m.get("recruitment_type") or "unknown"
            by_domain.setdefault(d, {}).setdefault(t, set()).add(m.get("resume_id") or m.get("source"))
            years.setdefault((d, t), set()).add(m.get("recruitment_cycle"))
        n_res = {d: len(set().union(*tv.values())) for d, tv in by_domain.items()}
        asked_domains = next((c["repository_domain"]["$in"] for n, c, _ in filters
                              if n == "domain"), None)
        asked_type = next((c["recruitment_type"] for n, c, _ in filters if n == "type"), None)
        domains = sorted(by_domain, key=lambda d: (asked_domains is not None and d not in asked_domains,
                                                   -n_res[d]))[:max_domains]
        # The domain grouping already covers the domain filter.
        sub = [f for f in filters if f[0] != "domain"]
        firm = Counter(m.get("company") for m in metas).most_common(1)[0][0]

        blocks = []  # (is_partial, order, text, rows)
        seen_text: set[str] = set()
        for order, d in enumerate(domains):
            relevant = len(by_domain[d].get(asked_type, set())) if asked_type else n_res[d]
            budget = per_domain or max(COMPANY_MIN_PER_DOMAIN, min(COMPANY_MAX_PER_DOMAIN, relevant))
            pool = []
            for r, miss in _tiered_rows(query, company + [{"repository_domain": d}], sub, budget * 4):
                if asked_domains is not None and d not in asked_domains:
                    miss = miss + [f"other domain: {d}"]
                pool.append((r, miss))
            rows = _pick_diverse(pool, budget, seen_text)
            if not rows:
                continue
            counts = "; ".join(f"{len(ids)} {t} resume{'s' if len(ids) != 1 else ''} ({_years(years[(d, t)])})"
                               for t, ids in sorted(by_domain[d].items()))
            partial = all(miss for _, miss in rows)
            line = f"=== DOMAIN: {d} | {firm} resumes in this domain: {counts} ==="
            if filters and partial:
                how = sorted({x for _, miss in rows for x in miss})
                hint = []
                if any(x.endswith(", not internship") for x in how):
                    hint.append("from placement resumes only")
                if any(x.endswith(", not placement") for x in how):
                    hint.append("from internship resumes only")
                if any(x.startswith("other year") for x in how):
                    hint.append("from other years")
                if any(x.startswith("other domain") for x in how) and not hint:
                    hint.append("outside the domain asked")
                line += (f"\nPARTIAL DOMAIN: no passage here matches what was asked ({'; '.join(how)}). "
                         f"Put this section LAST and say how it differs in its heading, "
                         f"e.g. '### {d} ({', '.join(hint)})'.")
            if len({_resume_key(r) for r, _ in rows}) == 1:
                line += "\nAll passages in this domain come from ONE student's resume: say so."
            blocks.append((partial and bool(filters), order, line, rows))
        if not blocks:
            return f"No relevant passages found in 'resumes' for {firm}."
        blocks.sort(key=lambda b: (b[0], b[1]))

        names_txt = ", ".join(b[2].split(" | ", 1)[0].replace("=== DOMAIN: ", "") for b in blocks)
        header = (f"COMPANY MODE: resumes of students selected by {firm}, grouped by the domain "
                  f"they were hired into: {names_txt}. Every one of these is a domain {firm} hires "
                  f"into, so never call one 'other domains'. Unless the student asked about one "
                  f"domain only, write one ### section per DOMAIN block, in the order given, headed "
                  f"with that domain's name, and do not skip a domain. Put each passage ONLY under "
                  f"the DOMAIN block it appears in, even when its topic sounds like another domain. "
                  f"Cite each passage with its full source label. Describe each passage as its Type "
                  f"says: 'project'/'research'/'hackathon' are projects, 'professional' is an "
                  f"internship or job, 'por' is a position of responsibility; never call those last "
                  f"two projects. Use only details written in the passage.")
        all_rows = [rm for b in blocks for rm in b[3]]
        note = _filter_note(filters, all_rows)
        out, i = [], 1
        for _p, _o, line, rows in blocks:
            out.append(line + "\n\n" + "\n\n".join(_fmt_tiered(rows, start=i)))
            i += len(rows)
        return "\n".join(x for x in (header, note) if x) + "\n\n" + "\n\n".join(out)

    k = k or resolve_k("resumes", query)
    if not filters:
        return search("resumes", query, k)
    rows = _tiered_rows(query, [], filters, k)
    if not rows:
        return f"No relevant passages found in 'resumes'."
    note = _filter_note(filters, rows)
    return (note + "\n\n" if note else "") + "\n\n".join(_fmt_tiered(rows))


def search_resumes_by_company(query: str, per_domain: int | None = None,
                              max_domains: int = 5) -> str | None:
    """Earlier API: company mode only, None when the query names no company."""
    return search_resumes(query, per_domain=per_domain, max_domains=max_domains) \
        if companies_in_query(query) else None


# --------------------------------------------------------------------------- #
# query-derived metadata filters for blogs and policies (FIXES_LOG #14).
# Blogs: "what roles does Jane Street offer?" was a plain top-k over 28.5k chunks
# from ~2k companies, so chunks about other firms filled the slots the named firm
# did not, and the model blended them into the answer. Every blog chunk carries
# company / year / domain (internship|placement), so a named company, an
# academic year and internship/placement become a Chroma `where`. Policies: a
# named academic year ("2023-24") becomes a `season` filter; with no year the
# LATEST_BOOST ranking applies as before. A filter that leaves fewer than
# FILTER_MIN_ROWS chunks is dropped (least important first), down to the plain
# unfiltered search, so recall never falls below the unfiltered path.
# --------------------------------------------------------------------------- #

# Single-word blog company keys that are ordinary words in student questions.
_BLOG_GENERIC = _GENERIC_COMPANY_NAMES | {
    "assessment", "catalyst", "clear", "commotion", "communicate", "conversely",
    "digital", "discovery", "eclipse", "edge", "engineer", "equilibrium",
    "extended", "first", "liminal", "lyric", "marsh", "oil", "one", "quest",
    "raven", "recording", "reminder", "rhythm", "swan", "temple", "urban",
    "vantage", "vine", "wood", "willing", "plum", "bespoke", "chronicle",
    "minimalist", "multiplier", "uncompromised", "nri", "games", "layer",
    "mercury",
}
# A form containing one of these words is a post title, not a firm
# ("Placements 2023-24", "Quant Mock Test 1", "Cutoff for IATs & ICTs").
_POST_WORDS = {"placement", "internship", "intern", "interview", "test", "mock",
               "schedule", "shortlist", "update", "result", "session", "cutoff",
               "deadline", "announcement", "registration", "workshop", "webinar",
               "talk", "notice", "reminder", "postponement", "preparatory"}
# A derived (not full-key) form with one of these is a phrase, not a firm name.
_FUNCTION_WORDS = {"for", "of", "on", "by", "to", "in", "with", "at", "is", "as",
                   "be", "will", "how", "what", "from", "about"}
# First words that do not identify one firm on their own.
_GENERIC_FIRST = {"american", "indian", "national", "international", "global",
                  "united", "general", "future", "smart", "green", "standard",
                  "royal", "new", "open", "data", "bank", "small", "reserve",
                  "institute", "knowledge", "interview", "schedule", "texas"}
# Student spellings that match no company key as written.
_BLOG_EXTRA_ALIASES = {"jp morgan": "jp morgan chase", "jpmorgan": "jp morgan chase",
                       "jpm": "jp morgan chase", "hrt": "hudson river"}
_blog_company_cache: tuple[int, dict] | None = None


def _squash(s: str) -> str:
    return s.replace(" ", "")


def _blog_companies() -> dict[str, set[str]]:
    """match form -> raw `company` values in blogs (cached on row count).

    Forms per company name: its noise-free key ("Citadel Securities" ->
    "citadel securitie"), the key without spaces ("D.E.Shaw" and "DE Shaw" both
    -> "deshaw"), its first two raw words when noise removal emptied or shortened
    it ("Tower Research Capital" -> "tower research", "Capital One"), and the
    key's first word when every key starting with that word names one firm
    ("citadel", "goldman", "morgan"). Keys that are ordinary words are skipped.
    Names whose key EXTENDS a matched key ("de shaw interview schedule") are
    folded in, so a match collects every spelling of the firm."""
    global _blog_company_cache
    col = get_collection("blogs")
    n = col.count()
    if _blog_company_cache and _blog_company_cache[0] == n:
        return _blog_company_cache[1]
    by_key: dict[str, set[str]] = {}
    for m in (col.get(include=["metadatas"])["metadatas"] if n else []):
        name = (m or {}).get("company")
        key = _name_tokens(name) if name else ""
        if key:
            by_key.setdefault(key, set()).add(name)
    forms: dict[str, set[str]] = {}

    for short in set(_SHORT_FIRMS.values()) & set(by_key):
        forms[short] = set(by_key[short])  # only reachable via _SHORT_FIRMS

    def add(form: str, names: set[str], derived: bool = False) -> None:
        words = form.split()
        post_title = any(w in _POST_WORDS or w.isdigit() for w in words) \
            or any(p in form for p in ("placement2", "internship2"))  # squashed titles
        if (len(form) >= 3 and form not in _BLOG_GENERIC and not post_title
                and not (derived and _FUNCTION_WORDS & set(words))):
            forms.setdefault(form, set()).update(names)

    first_seconds: dict[str, set[str]] = {}
    for key, names in by_key.items():
        add(key, names)
        if " " in key and len(_squash(key)) >= 5:
            add(_squash(key), names, derived=True)
        for name in names:
            raw = _fold(_TOKEN.findall(re.sub(r"[\(\[].*?[\)\]]", " ", name)
                                       .replace(".", "").lower()))
            if len(raw) >= 2 and " ".join(raw[:2]) != key:
                add(" ".join(raw[:2]), {name}, derived=True)
        w = key.split()
        if len(w) >= 2:
            first_seconds.setdefault(w[0], set()).add(w[1])
    prose = _prose_words()
    for first, seconds in first_seconds.items():
        if len(seconds) == 1 and len(first) >= 5 and first not in _GENERIC_FIRST \
                and first not in forms and first not in prose:
            add(first, set().union(*(v for k2, v in by_key.items()
                                     if k2.split()[0] == first)))
    # fold in names whose key extends a form ("de shaw" + "de shaw design")
    for form in list(forms):
        if " " in form:
            for key, names in by_key.items():
                if key.startswith(form + " "):
                    forms[form] |= names
        sq = _squash(form)
        for key, names in by_key.items():
            if _squash(key) == sq:
                forms[form] |= names
    _blog_company_cache = (n, forms)
    return forms


_prose_cache: frozenset | None = None


def _prose_words(min_docs: int = 3) -> frozenset:
    """Words in at least `min_docs` booklet or policy chunks: ordinary prose
    ("bombay", "quant", "prepare"), so a bare first word of a company name that
    is one of them ("Bombay Shirts", "Quant Mock Test") never counts as naming
    that company."""
    global _prose_cache
    if _prose_cache is None:
        df: dict[str, int] = {}
        for key in ("booklets", "policies"):
            try:
                docs = get_collection(key).get(include=["documents"])["documents"]
            except Exception:
                docs = []
            for d in docs:
                for w in set(_fold(_TOKEN.findall((d or "").lower()))):
                    df[w] = df.get(w, 0) + 1
        _prose_cache = frozenset(w for w, c in df.items() if c >= min_docs)
    return _prose_cache


# Two-letter firm names, matched only when the query writes them in capitals.
_SHORT_FIRMS = {"EY": "ey"}


def blog_companies_in_query(query: str) -> dict[str, set[str]]:
    """Blog companies the query names: matched form -> raw company names.

    Abbreviations are expanded first ("Amex" -> "American Express"). The query's
    word n-grams (5 words down to 1) are looked up as written and without spaces;
    a longer match claims its words, so "jp morgan" is not also read as
    "morgan" (Stanley)."""
    q = query or ""
    for ab, (full, keys) in _ALIASES.items():
        if "blogs" in keys:
            q = re.sub(rf"\b{re.escape(ab)}\b", full, q, flags=re.IGNORECASE)
    toks = _fold(_TOKEN.findall(q.replace(".", "").lower()))
    forms = _blog_companies()
    squashed: dict[str, str] = {}
    for f in forms:
        squashed.setdefault(_squash(f), f)
    used = [False] * len(toks)
    found: dict[str, set[str]] = {}
    for size in range(min(5, len(toks)), 0, -1):
        for i in range(len(toks) - size + 1):
            if any(used[i:i + size]):
                continue
            gram = " ".join(toks[i:i + size])
            if gram in _BLOG_EXTRA_ALIASES:
                gram = _BLOG_EXTRA_ALIASES[gram]
            if len(gram) < 3:
                continue
            form = gram if gram in forms else squashed.get(_squash(gram)) \
                if len(_squash(gram)) >= 5 else None
            if not form:
                continue
            found[form] = forms[form]
            used[i:i + size] = [True] * size
    for word in set(re.findall(r"\b[A-Z]{2}\b", q)) & set(_SHORT_FIRMS):
        form = _SHORT_FIRMS[word]
        if form in forms:
            found[form] = forms[form]
    return found


def _years_in(query: str) -> list[str]:
    return sorted({f"20{a}-{b}" for a, b in _YEAR_RE.findall((query or "").lower())
                   if int(b) == (int(a) + 1) % 100})


def _label_names(names: set[str]) -> str:
    # the shortest spelling reads best ("DE Shaw" over "DE Shaw India Pvt. Ltd.")
    return min(names, key=lambda s: (len(s), s))


def blog_filters(query: str) -> list[tuple[str, dict, str]]:
    """(name, chroma clause, label) for what the query states, most important
    first: company, then year, then internship/placement."""
    q = (query or "").lower()
    out: list[tuple[str, dict, str]] = []
    found = blog_companies_in_query(query)
    if found:
        names = sorted(set().union(*found.values()))
        out.append(("company", {"company": {"$in": names}},
                    " / ".join(_label_names(v) for v in found.values())))
    years = _years_in(query)
    if years:
        out.append(("year", {"year": {"$in": years}}, ", ".join(years)))
    intern = re.search(r"\bintern(?:ship)?s?\b", q)
    place = re.search(r"\bplacements?\b|\bplaced\b|\bfull[- ]time\b", q)
    if bool(intern) != bool(place):
        t = "internship" if intern else "placement"
        out.append(("type", {"domain": t}, t))
    return out


def policy_filters(query: str) -> list[tuple[str, dict, str]]:
    """Season filter, only when the query names an academic year."""
    years = _years_in(query)
    return [("season", {"season": {"$in": years}}, ", ".join(years))] if years else []


def query_filters(key: str, query: str) -> list[tuple[str, dict, str]]:
    if not METADATA_FILTERS_ENABLED:
        return []
    if key == "blogs":
        return blog_filters(query)
    if key == "policies":
        return policy_filters(query)
    return []


def filtered_search_rows(key: str, query: str, k: int | None = None
                         ) -> tuple[list[dict], list[tuple[str, str]], list[tuple[str, str]]]:
    """search_rows() with the filters the query states: (rows, applied, dropped).

    All filters are tried first; while fewer than FILTER_MIN_ROWS chunks come
    back, the least important remaining filter is dropped, ending at the plain
    unfiltered search. applied / dropped are (filter name, label) pairs."""
    filters = query_filters(key, query)
    if not filters:
        return search_rows(key, query, k), [], []
    need = min(FILTER_MIN_ROWS, k) if k else FILTER_MIN_ROWS
    for n_kept in range(len(filters), 0, -1):
        rows = search_rows(key, query, k, _and([c for _, c, _ in filters[:n_kept]]))
        if len(rows) >= need:
            return (rows, [(a, l) for a, _, l in filters[:n_kept]],
                    [(a, l) for a, _, l in filters[n_kept:]])
    return search_rows(key, query, k), [], [(a, l) for a, _, l in filters]


def _query_filter_note(key: str, applied: list[tuple[str, str]],
                       dropped: list[tuple[str, str]]) -> str:
    parts = []
    if applied:
        what = "; ".join(f"{a} = {l}" for a, l in applied)
        parts.append(f"FILTERED: only '{key}' passages with {what} are shown.")
        if any(a == "company" for a, _ in applied):
            parts.append("Every passage below is about the company named. If they do not "
                         "state what was asked, say the posts do not say; never fill the gap "
                         "with other companies or general knowledge.")
    if dropped:
        what = "; ".join(f"{a} = {l}" for a, l in dropped)
        parts.append(f"FILTER RELAXED: too few passages matched {what}, so that filter was "
                     f"dropped. Check each passage's own company/year/season before using "
                     f"it, and say when the material is not about what was asked.")
    return " ".join(parts)
