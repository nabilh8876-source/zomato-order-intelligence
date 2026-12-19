"""The four retrievers over the 18 help-centre policies.

Embeddings use the brief's fallback: TF-IDF vectors with cosine similarity (labelled as such),
because no embedding model is downloaded. There is no cross-encoder either, so the re-ranked
retriever (d) returns the hybrid order unchanged, as the brief allows.
"""
import json
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

EMBEDDING_NAME = "TF-IDF vectors with cosine similarity (fallback for all-MiniLM-L6-v2)"
RRF_K = 60


def tokenise(text):
    """Letters-and-digits tokens, so ZPOL-GC-04 becomes zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def load_index():
    """Read the policies once and build both indexes."""
    with open("data/help_center.json", encoding="utf-8") as f:
        docs = json.load(f)
    doc_ids = [d["doc_id"] for d in docs]
    texts = [f"{d['doc_id']}: {d['text']}" for d in docs]          # indexed string: "<doc_id>: <text>"
    vectorizer = TfidfVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True, stop_words="english")
    matrix = vectorizer.fit_transform(texts).toarray()            # each row has unit length (L2 norm)
    bm25 = BM25Okapi([tokenise(t) for t in texts])
    return {"doc_ids": doc_ids, "texts": texts, "plain": [d["text"] for d in docs],
            "vectorizer": vectorizer, "matrix": matrix, "bm25": bm25}


def embed(texts):
    """Unit-length TF-IDF vectors for queries or documents."""
    return load_index()["vectorizer"].transform(texts).toarray()


def dense_scores(question):
    return load_index()["matrix"] @ embed([question])[0]            # cosine similarity (unit vectors)


def ranked(scores, k=10):
    """Document positions sorted by score (ties: earlier document first), top k."""
    return list(np.lexsort((np.arange(len(scores)), -scores))[:k])


def dense(question, k=10):
    scores = dense_scores(question)
    return [(load_index()["doc_ids"][i], float(scores[i])) for i in ranked(scores, k)]


def bm25(question, k=10):
    scores = np.array(load_index()["bm25"].get_scores(tokenise(question)))
    return [(load_index()["doc_ids"][i], float(scores[i])) for i in ranked(scores, k)]


def hybrid(question, k=10):
    """Reciprocal rank fusion: 1 / (60 + dense rank) + 1 / (60 + BM25 rank), over both top-10 lists."""
    fused = {}
    for results in (dense(question, 10), bm25(question, 10)):
        for rank, (doc_id, _) in enumerate(results, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (RRF_K + rank)
    order = sorted(fused.items(), key=lambda item: (-item[1], load_index()["doc_ids"].index(item[0])))
    return order[:k]


def reranked(question, k=10):
    """No cross-encoder is available, so (d) keeps the hybrid order (the brief's accepted fallback)."""
    return hybrid(question, k)


RETRIEVERS = {"dense": dense, "bm25": bm25, "hybrid": hybrid, "reranked": reranked}


def policy_text(doc_id):
    index = load_index()
    return index["plain"][index["doc_ids"].index(doc_id)]
