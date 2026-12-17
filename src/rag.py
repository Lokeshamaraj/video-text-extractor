import json
import os
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.translator import chat_with_fallback, is_english, normalize_language, translate_text

DEFAULT_RAG_MODEL = os.getenv("RAG_MODEL", "qwen2.5:0.5b-instruct")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who", "why", "with",
}


def load_faiss_index(index_file):
    return faiss.read_index(str(index_file))


def load_metadata(metadata_file):
    with open(metadata_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
        if tok not in _STOPWORDS
    }


def _keyword_overlap(query_tokens: set[str], doc_text: str) -> float:
    if not query_tokens:
        return 0.0
    doc_tokens = _content_tokens(doc_text)
    if not doc_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens)


def _is_near_duplicate(text_a: str, text_b: str, threshold: float = 0.85) -> bool:
    tokens_a = _content_tokens(text_a)
    tokens_b = _content_tokens(text_b)
    if not tokens_a or not tokens_b:
        return False
    union = tokens_a | tokens_b
    return (len(tokens_a & tokens_b) / len(union)) >= threshold


def retrieve_context(query, index, metadata, model, top_k=3):
    if index is None or not metadata or index.ntotal == 0:
        return []

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    ).astype("float32")

    # Fetch a broader candidate pool for hybrid reranking and deduplication
    candidate_k = min(max(top_k * 3, top_k), index.ntotal)
    scores, indices = index.search(query_embedding, candidate_k)

    query_tokens = _content_tokens(query)
    candidates = []

    for score, index_position in zip(scores[0], indices[0]):
        if index_position == -1 or index_position >= len(metadata):
            continue

        entry = metadata[index_position]
        semantic_sim = float(score)
        kw_score = _keyword_overlap(query_tokens, entry["text"])
        combined_score = (0.82 * semantic_sim) + (0.18 * kw_score)

        candidates.append({
            "similarity": semantic_sim,
            "score": combined_score,
            "timestamp": entry["timestamp"],
            "end": entry["end"],
            "type": entry["type"],
            "text": entry["text"],
        })

    # Rerank by hybrid score, deduplicating near-identical slide/speech entries
    candidates.sort(key=lambda item: item["score"], reverse=True)
    selected = []
    for cand in candidates:
        if any(_is_near_duplicate(cand["text"], existing["text"]) for existing in selected):
            continue
        selected.append(cand)
        if len(selected) >= top_k:
            break

    return selected


def _format_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def generate_answer(question, context, model=DEFAULT_RAG_MODEL, target_language="English"):
    target = normalize_language(target_language)

    if not context:
        fallback = "I couldn't find relevant information in the lecture."
        if not is_english(target):
            return translate_text(fallback, target)
        return fallback

    # Present context chronologically so explanations follow lecture flow
    ordered_context = sorted(context, key=lambda item: item["timestamp"])
    context_text = ""
    for item in ordered_context:
        start_label = _format_mmss(item["timestamp"])
        end_label = _format_mmss(item["end"])
        context_text += (
            f"[{start_label} - {end_label} ({item['timestamp']:.1f}s) | {item['type']}]\n"
            f"{item['text']}\n\n"
        )

    prompt = f"""
You are a grounded study assistant for a video lecture.

Answer the user's question using ONLY the lecture excerpts below.

Rules:
- Do not use outside knowledge or guess missing details.
- If the excerpts do not contain the answer, reply with exactly:
  "I couldn't find this information in the lecture."
- Keep the answer clear, accurate, and concise.
- Cite the supporting timestamp(s) from the excerpts (e.g., 00:15).

LECTURE CONTEXT:
{context_text}

USER QUESTION:
{question}
"""

    response = chat_with_fallback(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        options={
            "num_ctx": 2048,
            "temperature": 0.1,
        },
    )

    answer = response["message"]["content"].strip()
    if not is_english(target):
        answer = translate_text(answer, target)

    return answer


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    index_file = project_root / "output" / "lecture.index"
    metadata_file = project_root / "output" / "metadata.json"

    index = load_faiss_index(index_file)
    metadata = load_metadata(metadata_file)
    model = SentenceTransformer("all-MiniLM-L6-v2")

    question = input("\nAsk a question about the video: ")
    context = retrieve_context(question, index, metadata, model, top_k=3)
    context = [item for item in context if item["similarity"] >= 0.38]

    answer = generate_answer(question, context)
    print("\n--- AI ANSWER ---")
    print(answer)
