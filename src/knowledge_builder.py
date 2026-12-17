import json
from pathlib import Path


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_knowledge_base(chunks, ocr_results):
    knowledge = []

    # Add speech chunks
    for chunk in chunks:
        knowledge.append({
            "timestamp": chunk["timestamp"],
            "end": chunk["end"],
            "type": "speech",
            "text": chunk["text"]
        })

    # Add OCR slide information
    for item in ocr_results:
        knowledge.append({
            "timestamp": item["timestamp"],
            "end": item["timestamp"],
            "type": "slide",
            "text": item["text"]
        })

    # Sort everything by timestamp
    knowledge.sort(key=lambda x: x["timestamp"])

    return knowledge


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent

    chunks_file = project_root / "output" / "chunks.json"
    ocr_file = project_root / "output" / "ocr_results.json"
    output_file = project_root / "output" / "knowledge_base.json"

    # Load chunks and OCR
    chunks = load_json(chunks_file)
    ocr_results = load_json(ocr_file)

    # Build knowledge base
    knowledge = build_knowledge_base(
        chunks,
        ocr_results
    )

    # Save knowledge base
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            knowledge,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nKnowledge base created successfully!")
    print("Total entries:", len(knowledge))
    print("Saved to:", output_file)