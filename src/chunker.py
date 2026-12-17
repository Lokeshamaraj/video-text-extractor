import json
from pathlib import Path


def create_chunks(transcript_segments, max_words=80, overlap_segments=1):
    chunks = []

    current_segments = []
    current_words = 0

    for segment in transcript_segments:
        text = segment["text"].strip()
        if not text:
            continue

        words = text.split()
        current_segments.append({"start": segment["start"], "end": segment["end"], "text": text})
        current_words += len(words)

        if current_words >= max_words:
            chunks.append({
                "timestamp": current_segments[0]["start"],
                "end": current_segments[-1]["end"],
                "type": "speech",
                "text": " ".join(seg["text"] for seg in current_segments),
            })

            if overlap_segments > 0 and len(current_segments) > overlap_segments:
                current_segments = current_segments[-overlap_segments:]
                current_words = sum(len(seg["text"].split()) for seg in current_segments)
            else:
                current_segments = []
                current_words = 0

    # Add remaining text if it wasn't just the overlapping tail
    if current_segments:
        tail_text = " ".join(seg["text"] for seg in current_segments)
        if not chunks or chunks[-1]["text"] != tail_text:
            chunks.append({
                "timestamp": current_segments[0]["start"],
                "end": current_segments[-1]["end"],
                "type": "speech",
                "text": tail_text,
            })

    return chunks


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    transcript_file = project_root / "output" / "lecture.json"
    output_file = project_root / "output" / "chunks.json"

    with open(transcript_file, "r", encoding="utf-8") as f:
        transcript_segments = json.load(f)

    chunks = create_chunks(transcript_segments)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            chunks,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nChunking completed!")
    print("Total chunks:", len(chunks))
    print("Saved to:", output_file)
