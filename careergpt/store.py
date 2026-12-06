"""ChromaDB access layer. The agent only talks to this module, so swapping in the
real indexed data later needs no agent changes as long as the contract holds
(see README: collection names, embedding model, metadata fields).

search_rows() is the ONE retrieval seam: store.search (what the tools format for
the model) and eval/retrieval.py (the free recall@k / MRR gate) both call it, so
the eval always measures exactly what the agent will see. With HYBRID_ENABLED=1
a BM25 keyword channel REORDERS the vector channel's own top-k (reciprocal rank
fusion) — the returned set is always exactly vector's top-k, so recall@k cannot
change, only the order the model sees the chunks in. With the flag off it is the
original pure-vector search.
"""
import re
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.utils import embedding_functions

from .config import CHROMA_DIR, COLLECTIONS, EMBED_MODEL, HYBRID_ENABLED, TOP_K


@lru_cache(maxsize=1)
def _client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


@lru_cache(maxsize=1)
def _embedder():
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)


def get_collection(key: str):
    """key is one of COLLECTIONS: blogs | booklets | resumes | policies."""
    return _client().get_or_create_collection(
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

    Used by constrained fusion, where both channels rank the SAME ids (the
    vector channel's top-k), so this can only permute that set — never add or
    drop a row. BM25 outranks the vector channel here because within an already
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


def search_rows(key: str, query: str, k: int = TOP_K,
                where: dict | None = None) -> list[dict]:
    """Top-k rows for one collection as dicts: {id, document, metadata, similarity}.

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
    """
    col = get_collection(key)
    n = col.count()
    if n == 0:
        return []
    vrows = _vector_rows(col.query(query_texts=[query], n_results=min(k, n),
                                   where=where))
    if not HYBRID_ENABLED or not vrows:
        return vrows

    # Reorder vector's own top-k with the keyword channel. Restricted to the ids
    # vector already chose: BM25 can promote or demote within the set, never add.
    v_ids = [r["id"] for r in vrows]
    kw = _bm25_ranks(key, query, len(v_ids), allowed=set(v_ids))
    order = _rrf([v_ids, kw], [_RRF_W_VEC, _RRF_W_BM25], k=len(v_ids))
    pos = {r["id"]: r for r in vrows}
    return [pos[cid] for cid in order if cid in pos]


def search(key: str, query: str, k: int = TOP_K, where: dict | None = None) -> str:
    """Top-k search in one collection, formatted for the LLM."""
    if get_collection(key).count() == 0:
        return f"No results: the '{key}' collection is empty (data not indexed yet)."
    rows = search_rows(key, query, k, where)
    if not rows:
        return f"No relevant passages found in '{key}'."
    return "\n\n".join(
        f"[{i}] source={r['metadata'].get('source', 'unknown')} "
        f"similarity={r['similarity']:.2f}\n{r['document']}"
        for i, r in enumerate(rows, 1)
    )
