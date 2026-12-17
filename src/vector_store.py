import faiss
import json
import numpy as np
from pathlib import Path


def create_faiss_index(embedded_data, index_file, metadata_file):
    if not embedded_data:
        raise ValueError("No embedded entries provided to build FAISS index.")

    embeddings = np.array(
        [item["embedding"] for item in embedded_data],
        dtype="float32"
    )

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings array is empty or invalid.")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    # Add embeddings
    index.add(embeddings)

    index_path = Path(index_file)
    metadata_path = Path(metadata_file)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    # Save FAISS index
    faiss.write_index(
        index,
        str(index_path)
    )

    # Create metadata
    metadata = []

    for item in embedded_data:
        metadata.append({
            "timestamp": item["timestamp"],
            "end": item["end"],
            "type": item["type"],
            "text": item["text"]
        })

    # Save metadata
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nFAISS index created successfully!")
    print("Number of vectors:", index.ntotal)
    print("Vector dimension:", dimension)
    print("Index saved to:", index_file)
    print("Metadata saved to:", metadata_file)

    return index, metadata


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent

    embeddings_file = project_root / "output" / "embeddings.json"
    index_file = project_root / "output" / "lecture.index"
    metadata_file = project_root / "output" / "metadata.json"

    with open(embeddings_file, "r", encoding="utf-8") as f:
        embedded_data = json.load(f)

    create_faiss_index(
        embedded_data,
        index_file,
        metadata_file
    )