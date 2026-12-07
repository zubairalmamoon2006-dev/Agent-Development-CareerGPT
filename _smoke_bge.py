"""Verify the BGE query-instruction asymmetry end to end.

Must hold:
  * documents are embedded WITHOUT the instruction (model card: passages never)
  * queries arriving as query_texts ARE embedded WITH the instruction
  * the resulting vectors are 768-dim and unit length (normalize=True)
  * a query against a mismatched 384-dim index fails loudly, not silently
"""
import shutil
import sys

sys.path.insert(0, ".")

import numpy as np

from careergpt import store
from careergpt.config import COLLECTIONS

MODEL = "BAAI/bge-base-en-v1.5"
INSTR = "Represent this sentence for searching relevant passages: "

ef = store._EmbeddingFunction(model_name=MODEL, device="cpu")
print("instruction =", repr(ef.query_instruction))
print("normalize   =", ef.normalize_embeddings)
assert ef.query_instruction == INSTR, "instruction missing"
assert ef.normalize_embeddings is True, "BGE should normalize"

# 1. document path (what ingest/upsert use) must NOT be prefixed
doc_emb = ef(["placement process timeline"])[0]
raw_emb = store._EmbeddingFunction(model_name=MODEL, device="cpu")._model.encode(
    ["placement process timeline"], convert_to_numpy=True, normalize_embeddings=True)[0]
assert len(doc_emb) == 768, f"dim {len(doc_emb)}"
assert np.allclose(doc_emb, raw_emb, atol=1e-5), "document WAS prefixed -- model card forbids this"
print("documents: 768-dim, un-prefixed, unit length =", round(float(np.linalg.norm(doc_emb)), 4))

# 2. query path (what search_rows uses) MUST be prefixed
q_emb = ef.embed_query(["placement process timeline"])[0]
assert not np.allclose(q_emb, doc_emb, atol=1e-4), "query embedding == document embedding; prefix not applied"
print("query:     differs from document embedding (prefix applied)")

# 3. full round trip through a throwaway index: query_texts must reach embed_query
td = r"C:\Users\Lenovo\AppData\Local\Temp\opencode\bge_roundtrip"
shutil.rmtree(td, ignore_errors=True)
import chromadb

client = chromadb.PersistentClient(path=td)
col = client.get_or_create_collection("roundtrip", embedding_function=ef,
                                      metadata={"hnsw:space": "cosine"})
col.upsert(ids=["a", "b"],
           documents=["the internship process starts in august",
                      "companies conduct placement talks in july"],
           embeddings=[ef(["the internship process starts in august"])[0],
                       ef(["companies conduct placement talks in july"])[0]])

seen = []
orig = type(ef).embed_query
def spy(self, input):
    out = orig(self, input)
    seen.append((list(input), out[0]))
    return out
type(ef).embed_query = spy
col.query(query_texts=["when does the internship process start"], n_results=1)
type(ef).embed_query = orig

# chroma must route query_texts -> embed_query (not __call__), and the vector
# it gets back must differ from the unprefixed embedding of the same text.
assert seen, "chroma never called embed_query for query_texts"
raw_in, out_vec = seen[0]
unprefixed = ef(["when does the internship process start"])[0]
assert raw_in == ["when does the internship process start"], raw_in
assert not np.allclose(out_vec, unprefixed, atol=1e-4), \
    "embed_query returned the UNPREFIXED vector -- instruction was dropped"
print("chroma query_texts -> embed_query, prefix applied to the vector used for search")

# 4. mismatched dimension must fail loudly
try:
    col.query(query_embeddings=[[0.0] * 384], n_results=1)
    print("FAIL: 384-dim query against 768 index was accepted")
    sys.exit(1)
except Exception as e:
    print("384-dim query vs 768 index -> LOUD:", type(e).__name__)

print("\nBGE query-instruction asymmetry: OK")
