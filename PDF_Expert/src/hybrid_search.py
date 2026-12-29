
from src.retriever import retrieve
from src.bm25_search import bm25_retrieve


def reciprocal_rank_fusion(
    vector_results,
    keyword_results,
    k=60
):
    fused_scores = {}

    # Process vector search results
    for rank, result in enumerate(vector_results, start=1):

        chunk = result["chunk"]

        fused_scores[chunk] = (
            fused_scores.get(chunk, 0)
            + 1 / (k + rank)
        )

    # Process BM25 results
    for rank, result in enumerate(keyword_results, start=1):

        chunk = result["chunk"]

        fused_scores[chunk] = (
            fused_scores.get(chunk, 0)
            + 1 / (k + rank)
        )

    ranked_chunks = sorted(
        fused_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        {
            "chunk": chunk,
            "rrf_score": score
        }
        for chunk, score in ranked_chunks
    ]


def hybrid_retrieve(
    query,
    model,
    index,
    bm25,
    chunks,
    top_k=5
):

    vector_results = retrieve(
        query, model, index, chunks, top_k
    )

    keyword_results = bm25_retrieve(
        query, bm25, chunks, top_k
    )

    return reciprocal_rank_fusion(
        vector_results,
        keyword_results
    )[:top_k]
