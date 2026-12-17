from sentence_transformers import SentenceTransformer
import json
from pathlib import Path


def create_embeddings(knowledge_base, model=None):
    if not knowledge_base:
        raise ValueError("Knowledge base is empty; cannot create embeddings.")

    if model is None:
        print("Loading embedding model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [item["text"] for item in knowledge_base]

    print(f"Creating embeddings for {len(texts)} entries...")

    embeddings = model.encode(texts)

    return embeddings


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    knowledge_file = project_root / "output" / "knowledge_base.json"
    embeddings_file = project_root / "output" / "embeddings.json"

    # Load knowledge base
    with open(knowledge_file, "r", encoding="utf-8") as f:
        knowledge_base = json.load(f)

    # Create embeddings
    embeddings = create_embeddings(knowledge_base)

    # Combine knowledge with embeddings
    embedded_data = []

    for item, embedding in zip(knowledge_base, embeddings):
        embedded_data.append({
            "timestamp": item["timestamp"],
            "end": item["end"],
            "type": item["type"],
            "text": item["text"],
            "embedding": embedding.tolist()
        })

    # Save everything
    with open(embeddings_file, "w", encoding="utf-8") as f:
        json.dump(
            embedded_data,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nEmbeddings saved successfully!")
    print("Total entries:", len(embedded_data))
    print("Vector size:", len(embedded_data[0]["embedding"]))
    print("Saved to:", embeddings_file)