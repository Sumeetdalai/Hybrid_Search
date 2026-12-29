
from rank_bm25 import BM25Okapi
import re


def tokenize(text):
    return re.findall(r"\b[\w.-]+\b", text.lower())


def create_bm25_index(chunks):

    tokenized_chunks = [
        tokenize(chunk) for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    return bm25


def bm25_retrieve(query, bm25, chunks, top_k=5):

    tokenized_query = tokenize(query)

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for idx in ranked_indices:

        if scores[idx] <= 0:
            continue

        results.append({
            "chunk": chunks[idx],
            "score": float(scores[idx])
        })

    return results
