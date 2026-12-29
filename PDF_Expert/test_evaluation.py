
from sentence_transformers import SentenceTransformer

from src.vector_store import create_vector_store
from src.retriever import retrieve
from src.bm25_search import create_bm25_index, bm25_retrieve
from src.hybrid_search import hybrid_retrieve
from src.reranker import rerank

# Sample dataset
chunks = [
    "PLC sensor T-204 operating temperature is 1650 degrees Celsius.",
    "The furnace operates using an electrical heating mechanism.",
    "Temperature monitoring is essential during the melting process.",
    "Sensor T-105 measures pressure inside the furnace.",
    "The melting process requires proper temperature control."
]

# Queries and expected relevant chunks
test_cases = [
    {
        "query": "What is the operating temperature of T-204?",
        "expected": chunks[0]
    },
    {
        "query": "Which sensor measures furnace pressure?",
        "expected": chunks[3]
    }
]

# Initialize models and indexes
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)
index = create_vector_store(embeddings)
bm25 = create_bm25_index(chunks)


def evaluate(results, expected):

    return int(
        any(result["chunk"] == expected for result in results)
    )


methods = {
    "FAISS": lambda q: retrieve(q, model, index, chunks, 3),
    "BM25": lambda q: bm25_retrieve(q, bm25, chunks, 3),
    "Hybrid": lambda q: hybrid_retrieve(
        q, model, index, bm25, chunks, 3
    ),
    "Hybrid + Reranking": lambda q: rerank(
        q,
        hybrid_retrieve(q, model, index, bm25, chunks, 5),
        3
    )
}

for name, search_function in methods.items():

    hits = 0

    for test in test_cases:

        results = search_function(test["query"])

        hits += evaluate(results, test["expected"])

    accuracy = hits / len(test_cases) * 100

    print(f"{name}: {accuracy:.2f}%")
