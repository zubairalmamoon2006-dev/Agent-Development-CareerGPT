"""Probe 3: what metadata keys does the LIVE resumes collection have? (free)"""
import os, sys, re, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
from careergpt import store

col = store.get_collection("resumes")
data = col.get(include=["metadatas", "documents"])

keys = collections.Counter()
for m in data["metadatas"]:
    for k in (m or {}):
        keys[k] += 1
print("metadata keys in LIVE resumes collection:")
for k, c in keys.most_common():
    print(f"  {k:28s} present in {c} / {len(data['ids'])} rows")

# exact company values
vals = collections.Counter()
for m in data["metadatas"]:
    m = m or {}
    src = str(m.get("source") or "")
    if "american express" in src.lower():
        vals[src] += 1
print("\nexact 'source' values containing American Express:")
for v, c in vals.most_common():
    print(f"  {c:4d}  {v}")

# does $eq work on source?
one = next(iter(vals))
rows = store.search_rows("resumes", "projects", k=3,
                         where={"source": {"$eq": one}})
print(f"\nwhere source $eq {one!r} -> {len(rows)} rows")

# how many AmEx chunks contain 'project' in text (what the user asked for)
proj = 0
for cid, d, m in zip(data["ids"], data["documents"], data["metadatas"]):
    m = m or {}
    if "american express" in str(m.get("source", "")).lower() and \
       re.search(r"\bproject", d or "", re.I):
        proj += 1
print(f"AmEx chunks whose TEXT contains 'project': {proj} / {sum(vals.values())}")

# the two chunks shown in the user's screenshots — do they exist here?
for probe_id in ("RES_0d06c603e9f3535_E001_C01", "RES_0d06c603e9f3535_E002_C01"):
    got = col.get(ids=[probe_id])
    print(f"  {probe_id} in live index? {bool(got['ids'])}")
