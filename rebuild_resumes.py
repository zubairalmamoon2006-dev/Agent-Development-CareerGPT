"""Rebuild the `resumes` collection from the FINAL E:\Resume chunk set (6 JSONLs).

Safety: verifies the target rows are the expected old set before deleting, and
aborts if any JSONL fails to load.
"""
import glob
import sys

from careergpt import store
from careergpt.config import COLLECTIONS
from ingest import load_records, normalize

FILES = sorted(glob.glob("E:/Resume/*.jsonl"))
assert len(FILES) == 6, f"expected 6 JSONL files, found {len(FILES)}: {FILES}"

# 1. load everything FIRST — fail before touching the live collection
records = []
for p in FILES:
    try:
        rs = load_records(p)
    except Exception as e:
        print(f"ABORT: {p} failed to load: {type(e).__name__}: {e}")
        sys.exit(1)
    print(f"  loaded {len(rs):5d}  {p}")
    records.extend(rs)

ids = [r["id"] for r in records]
assert len(ids) == len(set(ids)), "duplicate ids across files"
print(f"total to ingest: {len(records)} unique chunks")

# 2. snapshot the current collection
col = store.get_collection("resumes")
before = col.count()
print(f"\n'resumes' currently holds {before} passages -> will be replaced")

# 3. delete everything currently in it (confirm the where clause matches all)
existing = col.get(where={"collection": "resumes"})["ids"]
if len(existing) != before:
    print(f"ABORT: filter matched {len(existing)} != count {before}; not deleting")
    sys.exit(1)
deleted = store.delete_where("resumes", {"collection": "resumes"})
print(f"deleted {deleted} old passages; collection now {col.count()}")
assert col.count() == 0, "collection not empty after delete"

# 4. ingest the final set
passages = [{"id": r["id"], "text": r["document"], **normalize(r.get("metadata") or {})}
            for r in records]
print(f"\nembedding + upserting {len(passages)} passages with EMBED_MODEL ...")
store.upsert_passages("resumes", passages)

col = store.get_collection("resumes")
print(f"\nDONE: 'resumes' now holds {col.count()} passages "
      f"(chroma collection: {COLLECTIONS['resumes']})")
