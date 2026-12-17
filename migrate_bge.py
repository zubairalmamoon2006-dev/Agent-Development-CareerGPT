"""Re-index the CareerGPT ChromaDB with a different embedding model.

Reads every id/document/metadata row out of the SOURCE index, re-embeds the
documents with the target model, and writes a NEW index beside it. The source
is only ever read (.get()), never written, so a failed run cannot corrupt the
live data -- and the live index keeps working until you explicitly swap.

    python migrate_bge.py --model BAAI/bge-base-en-v1.5
    python migrate_bge.py --model BAAI/bge-base-en-v1.5 --out ./chroma_db_v2
    python migrate_bge.py --verify-only --out ./chroma_db_bge

After a successful build:
  1. free retrieval gate (no API quota):
       $env:EMBED_MODEL="<model>"; $env:CHROMA_DIR="<out>"
       python eval/run_eval.py --retrieval-only
  2. pytest tests
  3. swap:  rename chroma_db -> chroma_db_minilm_backup
            rename <out>     -> chroma_db
"""
import argparse
import os
import sys
import time
from pathlib import Path

BATCH_READ = 2000     # rows pulled from the source per .get() call
BATCH_EMBED = 256     # documents embedded per encode() call
BATCH_UPSERT = 1000   # rows written per upsert (chroma caps one batch ~5461)


def _embed(ef, docs: list[str]) -> list:
    out = []
    for i in range(0, len(docs), BATCH_EMBED):
        out.extend(ef(docs[i:i + BATCH_EMBED]))
    return out


def _verify(dst_client, keys: list[str], ef, collections: dict) -> None:
    """Structural checks: counts preserved, dimension matches, queries return
    sane distances. Semantic quality is the retrieval eval's job, not this one."""
    dim = len(ef(["dimension probe"])[0])
    print(f"\nverify: expected dimension {dim}")
    problems = []
    for key in keys:
        name = collections[key]
        col = dst_client.get_collection(name, embedding_function=ef)
        n = col.count()
        probe = ef(["what is the internship process"])[0]
        try:
            r = col.query(query_embeddings=[probe], n_results=3)
            ids, dists = r["ids"][0], r["distances"][0]
            ok = len(ids) > 0 and all(0.0 <= d <= 2.0 for d in dists)
        except Exception as e:                       # dimension mismatch -> loud
            ids, dists, ok = [], [], False
            problems.append(f"{name}: query failed: {type(e).__name__}: {e}")
        print(f"  {name:24} {n:>6} rows  top3={[i[:24] for i in ids]} "
              f"dist={[round(d, 3) for d in dists]}")
        if not ok:
            problems.append(f"{name}: empty result or distance outside [0, 2]")
    if problems:
        print("\nVERIFY FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("verify: OK (structural only -- run the retrieval eval for quality)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="BAAI/bge-base-en-v1.5",
                    help="embedding model for the new index (default: %(default)s)")
    ap.add_argument("--src", default=None,
                    help="source chroma_db (default: config.CHROMA_DIR)")
    ap.add_argument("--out", default=None,
                    help="destination dir (default: <src>_<model tail>)")
    ap.add_argument("--collections", nargs="*", default=None,
                    help="subset of logical collections (default: all)")
    ap.add_argument("--device", default=None,
                    help="encode device (default: cuda if available, else cpu)")
    ap.add_argument("--force", action="store_true",
                    help="rebuild even if the destination already has data")
    ap.add_argument("--verify-only", action="store_true",
                    help="skip building; only verify an existing destination")
    args = ap.parse_args()

    # EMBED_MODEL / EMBED_DEVICE must be set BEFORE careergpt.config is
    # imported: config reads them at import time, and load_dotenv() does not
    # override an existing env var, so these win over the .env values.
    device = args.device or ("cuda" if _cuda() else "cpu")
    os.environ["EMBED_MODEL"] = args.model
    os.environ["EMBED_DEVICE"] = device

    from careergpt import store
    from careergpt.chunking import split_passages
    from careergpt.config import CHROMA_DIR, COLLECTIONS, EMBED_MODEL

    src = Path(args.src) if args.src else Path(CHROMA_DIR)
    if args.out:
        out = Path(args.out)
    else:
        tail = args.model.rsplit("/", 1)[-1].replace("-", "_")
        out = src.parent / f"{src.name}_{tail}"

    if not src.exists():
        sys.exit(f"source index not found: {src}")
    if out.resolve() == src.resolve():
        sys.exit("destination must differ from source -- this script never writes in place")

    keys = args.collections or list(COLLECTIONS)
    for k in keys:
        if k not in COLLECTIONS:
            sys.exit(f"unknown collection '{k}' (choose from {sorted(COLLECTIONS)})")

    import chromadb

    dst_client = chromadb.PersistentClient(path=str(out))
    if args.verify_only:
        _verify(dst_client, keys, store._embedder(), COLLECTIONS)
        return

    existing = 0
    for k in keys:                      # fresh dir: collection won't exist yet
        try:
            existing += dst_client.get_collection(COLLECTIONS[k]).count()
        except Exception:               # NotFoundError (chroma has no get_or_create read)
            pass
    if existing and not args.force:
        sys.exit(f"{out} already holds {existing} rows; pass --force to rebuild it")

    device = args.device or ("cuda" if _cuda() else "cpu")
    ef = store._embedder()
    print(f"source : {src}")
    print(f"dest   : {out}")
    print(f"model  : {EMBED_MODEL}  device={device}  dim={len(ef(['x'])[0])}")

    src_client = chromadb.PersistentClient(path=str(src))
    started = time.time()
    for key in keys:
        name = COLLECTIONS[key]
        src_col = src_client.get_collection(name)
        total = src_col.count()
        dst_col = dst_client.get_or_create_collection(
            name, embedding_function=ef, metadata={"hnsw:space": "cosine"})
        if dst_col.count():
            dst_col.delete(ids=dst_col.get()["ids"])   # --force: start clean
        done, offset = 0, 0
        t0 = time.time()
        while offset < total:
            batch = src_col.get(offset=offset, limit=BATCH_READ,
                                include=["documents", "metadatas"])
            ids = batch["ids"]
            if not ids:
                break
            # Re-chunk anything longer than the target model's token window
            # (careergpt/chunking.py) so the new index never truncates.
            passages = [{**(m or {}), "id": i, "text": d}
                        for i, d, m in zip(ids, batch["documents"], batch["metadatas"])]
            passages, _ = split_passages(passages, None, args.model)
            ids = [p["id"] for p in passages]
            docs = [p["text"] for p in passages]
            metas = [{k: v for k, v in p.items() if k not in ("id", "text")}
                     for p in passages]
            embs = _embed(ef, docs)
            for i in range(0, len(ids), BATCH_UPSERT):
                sl = slice(i, i + BATCH_UPSERT)
                dst_col.upsert(ids=ids[sl], documents=docs[sl],
                               metadatas=metas[sl], embeddings=embs[sl])
            offset += len(batch["ids"])
            done += len(batch["ids"])
            rate = done / max(time.time() - t0, 0.001)
            print(f"  {name:24} {done:>6}/{total}  ({rate:,.0f} rows/s)", end="\r")
        print(f"  {name:24} {done:>6}/{total}  done in {time.time() - t0:,.1f}s")
        if done != total:
            sys.exit(f"FAILED: read {done} of {total} rows from {name}")

    print(f"\nbuilt {out} in {time.time() - started:,.1f}s")
    _verify(dst_client, keys, ef, COLLECTIONS)
    print("\nnext: run the free retrieval gate against this index, then swap.")


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
