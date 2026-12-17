from sentence_transformers import SentenceTransformer
import json
import numpy as np
from pathlib import Path


def load_embeddings(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def search_knowledge(query, embedded_data, model, top_k=3):
    # Convert the user's question into an embedding
    query_embedding = model.encode([query])[0]

    results = []

    for item in embedded_data:
        document_embedding = np.array(item["embedding"])

        # Calculate cosine similarity
        similarity = np.dot(query_embedding, document_embedding) / (
            np.linalg.norm(query_embedding) *
            np.linalg.norm(document_embedding)
        )

        results.append({
            "similarity": float(similarity),
            "timestamp": item["timestamp"],
            "end": item["end"],
            "type": item["type"],
            "text": item["text"]
        })

    # Sort by similarity
    results.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    return results[:top_k]


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    embeddings_file = project_root / "output" / "embeddings.json"

    embedded_data = load_embeddings(embeddings_file)

    print("Loading embedding model...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    query = input("\nAsk a question about the video: ")

    results = search_knowledge(
        query,
        embedded_data,
        model,
        top_k=3
    )

    print("\n--- RETRIEVED INFORMATION ---")

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print(f"Similarity: {result['similarity']:.4f}")
        print(f"Timestamp: {result['timestamp']:.2f}s")
        print(f"Type: {result['type']}")
        print(f"Text: {result['text']}")