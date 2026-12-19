"""Part D Task 2: build (or rebuild) the retrieval index over the 18 help-centre policies.

Run from the repo root: PYTHONPATH=. python scripts/partD_build_index.py
Uses the brief's fallback: TF-IDF vectors with cosine similarity instead of all-MiniLM-L6-v2, and a
small on-disk store in chroma_store/ instead of ChromaDB (both are allowed when no model is downloaded).
"""
import json
import shutil
from pathlib import Path

import joblib
import numpy as np

from app import retrieval
from src.utils import write_block

REPORT = "reports/partD_support_assistant.md"
STORE = Path("chroma_store")


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ")):
    """Split text into chunks of at most chunk_size characters, trying the largest separators first."""
    if len(text) <= chunk_size:
        return [text]
    for sep in separators:
        if sep in text:
            chunks, current = [], ""
            for piece in text.split(sep):
                candidate = piece if not current else current + sep + piece
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = piece
            chunks.append(current)
            return [c for chunk in chunks for c in recursive_split(chunk, chunk_size, separators)]
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


# Delete and rebuild the store in one command
if STORE.exists():
    shutil.rmtree(STORE)
STORE.mkdir()

index = retrieval.load_index()
vectors = index["matrix"]
dimension = vectors.shape[1]
norms = np.linalg.norm(vectors, axis=1)
assert np.allclose(norms, 1, atol=1e-6), "document vectors are not unit length"
longest_text = max(len(t) for t in index["plain"])
longest_indexed = max(len(t) for t in index["texts"])
chunks = [recursive_split(t, chunk_size=300) for t in index["texts"]]
assert all(len(c) == 1 for c in chunks), "a document was split"

metadata = [{"category": doc_id.split("-")[1]} for doc_id in index["doc_ids"]]    # two letters after ZPOL-
joblib.dump({"ids": index["doc_ids"], "documents": index["texts"], "vectors": vectors, "metadata": metadata,
             "vectorizer": index["vectorizer"]}, STORE / "tfidf_index.joblib")
store = joblib.load(STORE / "tfidf_index.joblib")

# One query filtered by metadata: only refund (RF) policies
question = "How long until my cancelled order's money comes back?"
query = retrieval.embed([question])[0]
similarity = store["vectors"] @ query
rf_rows = [i for i, m in enumerate(store["metadata"]) if m["category"] == "RF"]
rf_results = sorted(((store["ids"][i], round(float(similarity[i]), 4)) for i in rf_rows), key=lambda r: -r[1])

print(f"Embedding: {retrieval.EMBEDDING_NAME}; dimension {dimension}; all 18 vectors have unit length")
print(f"Longest text {longest_text} characters, longest indexed string {longest_indexed}")
print("Chunks per document with chunk_size=300:", [len(c) for c in chunks])
print("Collection count:", len(store["ids"]))
print("Filtered query (category RF):", rf_results)
write_block(REPORT, "task2_index", "\n".join([
    f"- Embedding: {retrieval.EMBEDDING_NAME}. Dimension {dimension} (the TF-IDF vocabulary size, not 384), "
    "the same vectorizer for documents and queries, every vector unit length within 1e-6.",
    f"- Longest text: {longest_text} characters; longest indexed string `<doc_id>: <text>`: {longest_indexed} characters.",
    "- A recursive splitter with chunk_size=300 keeps all 18 documents as single chunks.",
    f"- Store: `chroma_store/tfidf_index.joblib` (rebuilt by this script), collection count {len(store['ids'])}.",
    f"- Query filtered to category RF: \"{question}\" -> {rf_results}",
]))
print("Wrote", REPORT)
