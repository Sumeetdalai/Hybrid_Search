
from src.hybrid_rag import HybridRAG

chunks = [
    "PLC sensor T-204 operating temperature is 1650 degrees Celsius.",
    "The furnace operates using an electrical heating mechanism.",
    "Temperature monitoring is essential during the melting process.",
    "Sensor T-105 measures pressure inside the furnace.",
    "The melting process requires proper temperature control."
]

rag = HybridRAG(chunks)

query = "What is the operating temperature of T-204?"

result = rag.ask(query)

print("\n--- ANSWER ---")
print(result["answer"])

print("\n--- SOURCES ---")

for source in result["sources"]:
    print(source["chunk"])
    print("Score:", source["rerank_score"])
