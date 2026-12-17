"""Re-chunk an existing Chroma index so no chunk exceeds the model's token window.

Copies SRC to OUT, then in OUT replaces every chunk longer than the embedding
model's max_seq_length with header-prefixed pieces (careergpt/chunking.py),
embedding only those pieces. Rows that already fit keep their id, text,
metadata and stored vector. SRC is never written.

    python rechunk_db.py --src ./chroma_db_bge --out ./chroma_db_bge_rechunked
    python rechunk_db.py --check ./chroma_db_bge      # count over-long chunks only

Swap after verifying:
    rename chroma_db_bge           -> chroma_db_bge_pre_rechunk
    rename chroma_db_bge_rechunked -> chroma_db_bge
"""
import argparse
import shutil
import sys
from pathlib import Path

import chromadb

from careergpt import store
from careergpt.chunking import count_tokens, split_passages, tokenizer_for
from careergpt.config import COLLECTIONS, EMBED_MODEL


def _all_rows(col, include):
    out = {"ids": [], **{k: [] for k in include}}
    off = 0
    while True:
        r = col.get(offset=off, limit=5000, include=include)
        if not r["ids"]:
            return out
        out["ids"] += r["ids"]
        for k in include:
            out[k] += list(r[k])
        off += len(r["ids"])


def over_long(client, model: str) -> dict[str, list[str]]:
    tok, max_len = tokenizer_for(model)
    found = {}
    for key, name in COLLECTIONS.items():
        rows = _all_rows(client.get_collection(name), ["documents"])
        found[key] = [i for i, d in zip(rows["ids"], rows["documents"])
                      if count_tokens(tok, d) > max_len]
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src")
    ap.add_argument("--out")
    ap.add_argument("--check", metavar="DIR", help="only report over-long chunks in DIR")
    args = ap.parse_args()

    if args.check:
        found = over_long(chromadb.PersistentClient(path=args.check), EMBED_MODEL)
        for k, ids in found.items():
            print(f"  {k:9} over window: {len(ids)}")
        sys.exit(1 if any(found.values()) else 0)

    if not (args.src and args.out):
        ap.error("--src and --out are required (or use --check DIR)")
    src, out = Path(args.src), Path(args.out)
    if out.exists():
        sys.exit(f"{out} already exists; remove it or pick another --out")
    shutil.copytree(src, out)
    print(f"copied {src} -> {out}")

    client = chromadb.PersistentClient(path=str(out))
    ef = store._embedder()
    _, max_len = tokenizer_for(EMBED_MODEL)
    print(f"model {EMBED_MODEL}  max_seq_length {max_len}")
    for key, ids in over_long(client, EMBED_MODEL).items():
        col = client.get_collection(COLLECTIONS[key], embedding_function=ef)
        before = col.count()
        if not ids:
            print(f"  {key:9} {before:>6} rows, none over the window")
            continue
        r = col.get(ids=ids, include=["documents", "metadatas"])
        passages = [{**(m or {}), "id": i, "text": d}
                    for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]
        pieces, _ = split_passages(passages, None, EMBED_MODEL)
        embs = ef([p["text"] for p in pieces])
        col.delete(ids=ids)
        col.upsert(ids=[p["id"] for p in pieces],
                   documents=[p["text"] for p in pieces],
                   metadatas=[{k: v for k, v in p.items() if k not in ("id", "text")}
                              for p in pieces],
                   embeddings=embs)
        print(f"  {key:9} {before:>6} rows: split {len(ids)} over-long chunks into "
              f"{len(pieces)} pieces -> {col.count()} rows")

    left = over_long(client, EMBED_MODEL)
    print("over window after re-chunk:", {k: len(v) for k, v in left.items()})
    if any(left.values()):
        sys.exit("FAILED: chunks still over the window")


if __name__ == "__main__":
    main()
