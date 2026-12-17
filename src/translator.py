import os
import re
import ollama

DEFAULT_TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "llama3.2:1b")
FALLBACK_MODELS = ("llama3.2:1b", "qwen2.5:0.5b-instruct")


def _is_retryable_model_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "out-of-memory",
            "out of memory",
            "failed to allocate",
            "kv cache",
            "not enough memory",
            "model not found",
            "not found",
        )
    )


def chat_with_fallback(
    model: str,
    messages: list[dict],
    options: dict | None = None,
    fallback_models: tuple[str, ...] = FALLBACK_MODELS,
):
    """Call ollama.chat and step down context size or model on OOM/missing-model errors."""
    base_opts = dict(options or {})
    requested_ctx = int(base_opts.get("num_ctx", 1536))

    attempts: list[tuple[str, int]] = [(model, requested_ctx)]
    if requested_ctx > 1024:
        attempts.append((model, 1024))
    for fb in fallback_models:
        for ctx in (min(requested_ctx, 1536), 1024):
            pair = (fb, ctx)
            if pair not in attempts:
                attempts.append(pair)

    last_exc = None
    for candidate_model, candidate_ctx in attempts:
        attempt_opts = {**base_opts, "num_ctx": candidate_ctx}
        try:
            return ollama.chat(
                model=candidate_model,
                messages=messages,
                options=attempt_opts,
            )
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_model_error(exc):
                raise

    raise last_exc

LANGUAGE_ALIASES = {
    "en": "English",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ar": "Arabic",
    "zh": "Chinese (Simplified)",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "it": "Italian",
    "nl": "Dutch",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ur": "Urdu",
    "fa": "Persian",
    "pl": "Polish",
    "uk": "Ukrainian",
    "sv": "Swedish",
    "no": "Norwegian",
    "da": "Danish",
    "fi": "Finnish",
    "el": "Greek",
    "he": "Hebrew",
    "sw": "Swahili",
}

COMMON_LANGUAGES = [
    {"code": "en", "name": "English"},
    {"code": "hi", "name": "Hindi"},
    {"code": "es", "name": "Spanish"},
    {"code": "fr", "name": "French"},
    {"code": "de", "name": "German"},
    {"code": "ar", "name": "Arabic"},
    {"code": "zh", "name": "Chinese (Simplified)"},
    {"code": "ja", "name": "Japanese"},
    {"code": "ko", "name": "Korean"},
    {"code": "pt", "name": "Portuguese"},
    {"code": "ru", "name": "Russian"},
    {"code": "it", "name": "Italian"},
    {"code": "bn", "name": "Bengali"},
    {"code": "ta", "name": "Tamil"},
    {"code": "te", "name": "Telugu"},
    {"code": "mr", "name": "Marathi"},
    {"code": "ur", "name": "Urdu"},
    {"code": "tr", "name": "Turkish"},
    {"code": "vi", "name": "Vietnamese"},
    {"code": "id", "name": "Indonesian"},
]


def normalize_language(language: str | None) -> str:
    """Normalize a language code or name; accepts any non-empty language string."""
    if not language or not language.strip():
        raise ValueError("Target language cannot be empty.")

    cleaned = re.sub(r"\s+", " ", language.strip())
    lowered = cleaned.lower()
    return LANGUAGE_ALIASES.get(lowered, cleaned)


def is_english(language: str | None) -> bool:
    if not language:
        return True
    return normalize_language(language).lower() == "english"


def _split_text_chunks(text: str, max_chars: int = 1800) -> list[str]:
    """Split long text along paragraph/line/sentence boundaries for reliable local LLM translation."""
    if len(text) <= max_chars:
        return [text]

    chunks = []
    current = []
    current_len = 0

    for block in text.split("\n"):
        block_len = len(block) + 1
        if current and current_len + block_len > max_chars:
            chunks.append("\n".join(current))
            current = [block]
            current_len = block_len
        elif block_len > max_chars:
            if current:
                chunks.append("\n".join(current))
                current = []
                current_len = 0
            sentences = re.split(r"(?<=[.!?])\s+", block)
            sent_buf = []
            sent_len = 0
            for sentence in sentences:
                if sent_buf and sent_len + len(sentence) + 1 > max_chars:
                    chunks.append(" ".join(sent_buf))
                    sent_buf = [sentence]
                    sent_len = len(sentence)
                else:
                    sent_buf.append(sentence)
                    sent_len += len(sentence) + 1
            if sent_buf:
                chunks.append(" ".join(sent_buf))
        else:
            current.append(block)
            current_len += block_len

    if current:
        chunks.append("\n".join(current))

    return chunks


def translate_text(
    text: str,
    target_language: str,
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> str:
    """Translate text into any target language using a local Ollama model."""
    if not text or not text.strip():
        return ""

    target = normalize_language(target_language)
    chunks = _split_text_chunks(text.strip())
    translated_chunks = []

    for chunk in chunks:
        prompt = (
            f"Translate the text inside the triple quotes into {target}.\n"
            "Output ONLY the translated text, preserving Markdown formatting, "
            "bullet points, Q:/A: prefixes, and timestamps.\n\n"
            f'"""\n{chunk}\n"""'
        )

        response = chat_with_fallback(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"num_ctx": 1536, "temperature": 0.1},
        )
        cleaned = response["message"]["content"].strip()
        if cleaned.startswith('"""') and cleaned.endswith('"""') and len(cleaned) >= 6:
            cleaned = cleaned[3:-3].strip()
        translated_chunks.append(cleaned)

    return "\n".join(translated_chunks)


def translate_segments(
    segments: list[dict],
    target_language: str,
    model: str = DEFAULT_TRANSLATION_MODEL,
) -> list[dict]:
    """Translate timestamped transcript segments while preserving start/end timestamps."""
    if not segments:
        return []

    target = normalize_language(target_language)
    translated_segments = []

    # Process in small batches so each call stays fast and reliable
    batch_size = 10
    for i in range(0, len(segments), batch_size):
        batch = segments[i : i + batch_size]
        numbered = "\n".join(
            f"[{idx}] {seg['text'].strip()}" for idx, seg in enumerate(batch, start=1)
        )
        prompt = (
            f"Translate each numbered line below into {target}.\n"
            "Rules:\n"
            "- Keep the exact [N] prefix at the start of each line.\n"
            "- Output ONLY the translated numbered lines, one per input line.\n"
            "- Do not merge or skip lines.\n\n"
            f"{numbered}"
        )
        response = chat_with_fallback(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"num_ctx": 1536, "temperature": 0.1},
        )
        raw_lines = [
            line.strip()
            for line in response["message"]["content"].splitlines()
            if line.strip()
        ]

        parsed = {}
        for line in raw_lines:
            match = re.match(r"^\[(\d+)\]\s*(.+)$", line)
            if match:
                parsed[int(match.group(1))] = match.group(2).strip()

        for idx, seg in enumerate(batch, start=1):
            translated_text = parsed.get(idx)
            if not translated_text:
                translated_text = translate_text(seg["text"], target, model=model)
            translated_segments.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": translated_text,
                }
            )

    return translated_segments
