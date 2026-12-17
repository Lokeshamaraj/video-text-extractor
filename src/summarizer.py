import os
import re
from pathlib import Path

from src.translator import chat_with_fallback, is_english, normalize_language, translate_text

DEFAULT_NOTES_MODEL = os.getenv("NOTES_MODEL", "llama3.2:1b")


def build_lecture_context(transcript_text: str, ocr_results: list[dict] | None = None, max_chars: int = 12000) -> str:
    """Combine speech transcript with deduplicated slide OCR entries for note/summary generation."""
    parts = [f"SPEECH TRANSCRIPT:\n{transcript_text.strip()}"]
    if ocr_results:
        slide_lines = []
        seen = set()
        for item in ocr_results:
            text = (item.get("text") or "").strip()
            norm = text.lower()
            if text and norm not in seen:
                seen.add(norm)
                ts = item.get("timestamp", 0)
                slide_lines.append(f"[{ts}s] {text}")
        if slide_lines:
            parts.append("SLIDE TEXT (OCR):\n" + "\n".join(slide_lines))

    combined = "\n\n".join(parts)
    return combined[:max_chars]


def generate_summary(lecture_text: str, target_language: str = "English", model: str = DEFAULT_NOTES_MODEL) -> str:
    """Generate a concise automatic lecture summary grounded in the lecture content."""
    if not lecture_text or not lecture_text.strip():
        return ""

    target = normalize_language(target_language)
    prompt = f"""
You are a concise academic assistant.

Summarize the lecture below using ONLY facts stated in the lecture content.
Provide:
1. A short 2-3 sentence overview of the topic.
2. 3 to 5 bullet-point key takeaways.

Do not invent information outside the lecture content.

LECTURE CONTENT:
{lecture_text}
"""
    response = chat_with_fallback(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": 2048, "temperature": 0.2},
    )
    summary = response["message"]["content"].strip()
    if not is_english(target):
        summary = translate_text(summary, target)
    return summary


def _extract_sections(markdown_text: str) -> dict[str, str]:
    """Split markdown output into normalized section buckets."""
    heading_map = {
        "lecture summary": "summary",
        "summary": "summary",
        "key points": "key_points",
        "important concepts": "concepts",
        "important definitions": "definitions",
        "possible exam questions": "exam_questions",
        "exam questions": "exam_questions",
        "flashcards": "flashcards",
    }

    sections = {v: [] for v in heading_map.values()}
    current_key = None

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        cleaned_heading = re.sub(r"^[#*]+\s*|\s*[*]+$", "", line).strip().rstrip(":").lower()
        is_heading = line.startswith("#") or (
            line.startswith("**") and line.endswith("**") and cleaned_heading in heading_map
        )
        if is_heading and cleaned_heading in heading_map:
            current_key = heading_map[cleaned_heading]
            continue

        if current_key:
            sections[current_key].append(raw_line)

    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _parse_bullets(block: str) -> list[str]:
    items = []
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cleaned = re.sub(r"^[-*•]\s+|^\d+[.)]\s+", "", stripped).strip()
        if cleaned:
            items.append(cleaned)
    return items


def _parse_term_pairs(block: str, value_key: str) -> list[dict]:
    items = []
    for line in block.splitlines():
        stripped = re.sub(r"^[-*•]\s+|^\d+[.)]\s+", "", line.strip()).strip()
        if not stripped:
            continue
        match = re.match(r"^\*\*([^*]+)\*\*\s*[:-]?\s*(.+)$", stripped)
        if match:
            items.append({"term": match.group(1).strip().rstrip(":"), value_key: match.group(2).strip()})
            continue
        if ":" in stripped:
            term, desc = stripped.split(":", 1)
            items.append({"term": term.strip("* "), value_key: desc.strip()})
        else:
            items.append({"term": stripped, value_key: ""})
    return items


def _parse_qa_pairs(block: str) -> list[dict]:
    pairs = []
    current_q = None
    current_a_lines = []

    for raw_line in block.splitlines():
        line = re.sub(r"^\d+[.)]\s*", "", raw_line.strip())
        if not line:
            continue

        q_match = re.match(r"^(?:\*\*)?Q(?:\d+)?(?:\*\*)?\s*:\s*(.+)$", line, re.IGNORECASE)
        a_match = re.match(r"^(?:\*\*)?(?:A|Answer)(?:\*\*)?\s*:\s*(.+)$", line, re.IGNORECASE)

        if q_match:
            if current_q:
                pairs.append({
                    "question": current_q,
                    "answer": " ".join(current_a_lines).strip(),
                })
            current_q = q_match.group(1).strip()
            current_a_lines = []
        elif a_match and current_q:
            current_a_lines.append(a_match.group(1).strip())
        elif current_q and current_a_lines:
            current_a_lines.append(line)
        elif not current_q:
            # Plain numbered question fallback
            pairs.append({"question": line.strip("* "), "answer": ""})

    if current_q:
        pairs.append({
            "question": current_q,
            "answer": " ".join(current_a_lines).strip(),
        })

    return pairs


def parse_study_pack_markdown(markdown_text: str) -> dict:
    """Parse structured study-pack markdown into JSON-friendly sections."""
    sections = _extract_sections(markdown_text)

    summary = sections.get("summary", "").strip()
    key_points = _parse_bullets(sections.get("key_points", ""))
    concepts = _parse_term_pairs(sections.get("concepts", ""), "explanation")
    definitions = _parse_term_pairs(sections.get("definitions", ""), "definition")
    exam_questions = _parse_qa_pairs(sections.get("exam_questions", ""))
    flashcards = _parse_qa_pairs(sections.get("flashcards", ""))

    return {
        "summary": summary,
        "key_points": key_points,
        "concepts": concepts,
        "definitions": definitions,
        "exam_questions": exam_questions,
        "flashcards": flashcards,
        "markdown": markdown_text.strip(),
    }


def translate_study_pack(pack: dict, target_language: str, translate_fn=translate_text) -> dict:
    """Translate a parsed study pack into any target language while preserving structure."""
    target = normalize_language(target_language)
    if is_english(target):
        return pack

    def _t(text: str) -> str:
        return translate_fn(text, target) if text and text.strip() else ""

    def _t_list(items: list[str]) -> list[str]:
        if not items:
            return []
        joined = "\n".join(f"[{i}] {item}" for i, item in enumerate(items, start=1))
        translated = translate_fn(joined, target)
        mapping = {}
        for line in translated.splitlines():
            m = re.match(r"^\[(\d+)\]\s*(.+)$", line.strip())
            if m:
                mapping[int(m.group(1))] = m.group(2).strip()
        return [mapping.get(i, _t(item)) for i, item in enumerate(items, start=1)]

    translated_summary = _t(pack.get("summary", ""))
    translated_points = _t_list(pack.get("key_points", []))

    concepts = pack.get("concepts", [])
    concept_terms = _t_list([c.get("term", "") for c in concepts])
    concept_exps = _t_list([c.get("explanation", "") for c in concepts])
    translated_concepts = [
        {"term": t, "explanation": e}
        for t, e in zip(concept_terms, concept_exps)
    ]

    defs = pack.get("definitions", [])
    def_terms = _t_list([d.get("term", "") for d in defs])
    def_vals = _t_list([d.get("definition", "") for d in defs])
    translated_defs = [
        {"term": t, "definition": d}
        for t, d in zip(def_terms, def_vals)
    ]

    exams = pack.get("exam_questions", [])
    exam_qs = _t_list([e.get("question", "") for e in exams])
    exam_as = _t_list([e.get("answer", "") for e in exams])
    translated_exams = [
        {"question": q, "answer": a}
        for q, a in zip(exam_qs, exam_as)
    ]

    cards = pack.get("flashcards", [])
    card_qs = _t_list([c.get("question", "") for c in cards])
    card_as = _t_list([c.get("answer", "") for c in cards])
    translated_cards = [
        {"question": q, "answer": a}
        for q, a in zip(card_qs, card_as)
    ]

    translated_md = _t(pack.get("markdown", ""))

    return {
        "summary": translated_summary,
        "key_points": translated_points,
        "concepts": translated_concepts,
        "definitions": translated_defs,
        "exam_questions": translated_exams,
        "flashcards": translated_cards,
        "markdown": translated_md,
    }


def generate_notes(transcript, target_language="English", model=DEFAULT_NOTES_MODEL):
    target = normalize_language(target_language)
    prompt = f"""
You are an AI study assistant.

Analyze the following lecture content and create well-structured study notes.

Use exactly these sections:

# Lecture Summary
Give a short and clear summary of the lecture.

# Key Points
List the most important points as bullet points.

# Important Concepts
Explain the important technical concepts in simple words using "Term: explanation" format.

# Important Definitions
Give clear definitions of important terms using "Term: definition" format.

# Possible Exam Questions
Create 5 exam questions with concise model answers in this exact format:

Q: Question
A: Concise answer

# Flashcards
Create 5 flashcards in this exact format:

Q: Question
A: Answer

Rules:
- Use only information present in the lecture content.
- Do not invent information.
- Keep explanations simple and student-friendly.
- Avoid unnecessary repetition.

Lecture Content:
{transcript}
"""

    response = chat_with_fallback(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={"num_ctx": 2048, "temperature": 0.2},
    )

    notes = response["message"]["content"].strip()
    if not is_english(target):
        notes = translate_text(notes, target)

    return notes


def generate_study_pack(lecture_text: str, target_language: str = "English", model: str = DEFAULT_NOTES_MODEL) -> dict:
    """Generate structured summary, notes, exam questions, and flashcards in any target language."""
    target = normalize_language(target_language)
    raw_markdown = generate_notes(lecture_text, target_language="English", model=model)
    pack = parse_study_pack_markdown(raw_markdown)
    if not is_english(target):
        pack = translate_study_pack(pack, target)
    return pack


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    text_file = project_root / "output" / "lecture.txt"
    notes_file = project_root / "output" / "ai_notes.txt"

    with open(text_file, "r", encoding="utf-8") as f:
        transcript = f.read()

    print("\nGenerating AI notes...")

    notes = generate_notes(transcript)

    print("\n--- AI GENERATED NOTES ---")
    print(notes)

    with open(notes_file, "w", encoding="utf-8") as f:
        f.write(notes)

    print(f"\nAI notes saved to: {notes_file}")
