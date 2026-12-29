
import numpy as np
from sentence_transformers import SentenceTransformer
from src.reranker import rerank
from src.vector_store import create_vector_store
from src.bm25_search import create_bm25_index
from src.hybrid_search import hybrid_retrieve

# Sample documents
chunks = [
    "PLC sensor T-204 operating temperature is 1650 degrees Celsius.",
    "The furnace operates using an electrical heating mechanism.",
    "Temperature monitoring is essential during the melting process.",
    "Sensor T-105 measures pressure inside the furnace.",
    "The melting process requires proper temperature control."
]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(chunks)

# Build FAISS index
index = create_vector_store(embeddings)

# Build BM25 index
bm25 = create_bm25_index(chunks)

# Test hybrid retrieval
query = "What is the operating temperature of T-204?"

results = hybrid_retrieve(
    query=query,
    model=model,
    index=index,
    bm25=bm25,
    chunks=chunks,
    top_k=3
)

print("\n--- HYBRID SEARCH RESULTS ---")

for result in results:
    print("\nRRF Score:", result["rrf_score"])
    print("Chunk:", result["chunk"])


final_results = rerank(
    query,
    results,
    top_k=3
)

print("\n--- RERANKED RESULTS ---")

for result in final_results:
    print("\nScore:", result["rerank_score"])
    print("Chunk:", result["chunk"])