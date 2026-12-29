
from sentence_transformers import SentenceTransformer

from src.vector_store import create_vector_store
from src.bm25_search import create_bm25_index
from src.hybrid_search import hybrid_retrieve
from src.reranker import rerank
from src.generator import generate_answer


class HybridRAG:

    def __init__(self, chunks):

        self.chunks = chunks

        # Load embedding model
        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        # Create embeddings
        embeddings = self.model.encode(chunks)

        # Build FAISS index
        self.index = create_vector_store(embeddings)

        # Build BM25 index
        self.bm25 = create_bm25_index(chunks)

    def ask(self, query):

        # Hybrid retrieval
        results = hybrid_retrieve(
            query=query,
            model=self.model,
            index=self.index,
            bm25=self.bm25,
            chunks=self.chunks,
            top_k=5
        )

        # Reranking
        final_results = rerank(
            query,
            results,
            top_k=3
        )

        # Generate answer
        answer = generate_answer(
            query,
            final_results
        )

        return {
            "answer": answer,
            "sources": final_results
        }
