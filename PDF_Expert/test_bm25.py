
from src.bm25_search import create_bm25_index, bm25_retrieve

chunks = [
    "PLC sensor T-204 operating temperature is 1650 degrees Celsius.",
    "The furnace operates using an electrical heating mechanism.",
    "Temperature monitoring is essential during the melting process.",
    "Sensor T-105 measures pressure inside the furnace.",
    "The melting process requires proper temperature control."
]

# Create BM25 index
bm25 = create_bm25_index(chunks)

# Search query
query = "T-204 operating temperature"

results = bm25_retrieve(
    query,
    bm25,
    chunks,
    top_k=3
)

for result in results:
    print("\nScore:", result["score"])
    print("Chunk:", result["chunk"])
