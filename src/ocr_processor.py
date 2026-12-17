import cv2
import pytesseract
import json
import re
from pathlib import Path


def preprocess_image(image):
    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Improve text visibility
    _, threshold = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return threshold


def clean_text(text):
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing spaces
    text = text.strip()

    return text


def _token_set(text):
    return {
        tok.lower()
        for tok in re.findall(r"[a-zA-Z0-9]{2,}", text)
    }


def _jaccard_similarity(a_tokens, b_tokens):
    if not a_tokens or not b_tokens:
        return 0.0
    union = a_tokens | b_tokens
    return len(a_tokens & b_tokens) / len(union) if union else 0.0


def is_good_ocr(text):
    if not text or len(text) < 12:
        return False

    words = text.split()
    if len(words) < 3:
        return False

    # Require words that look like actual text (>= 2 letters, mostly alphabetic)
    real_words = [
        word for word in words
        if sum(c.isalpha() for c in word) >= 2
        and sum(c.isalpha() for c in word) / len(word) >= 0.6
    ]
    if len(real_words) < 3 or len(real_words) / len(words) < 0.6:
        return False

    # Require at least one substantial word (4+ letters) to filter short-token OCR noise
    if not any(sum(c.isalpha() for c in w) >= 4 for w in real_words):
        return False

    # Reject heavy symbol/punctuation gibberish
    alpha_chars = sum(c.isalpha() for c in text)
    noise_chars = len(re.findall(r"[^a-zA-Z0-9\s.,:;?!'\"()\-/%]", text))
    if alpha_chars < 10 or noise_chars / max(len(text), 1) > 0.15:
        return False

    return True


def extract_text_from_frames(frames_folder, dedup_threshold=0.85):
    results = []
    last_tokens = set()

    frame_files = sorted(Path(frames_folder).glob("frame_*.jpg"))
    print(f"Found {len(frame_files)} frames.")

    for frame_path in frame_files:
        timestamp = int(frame_path.stem.split("_")[1])

        image = cv2.imread(str(frame_path))
        if image is None:
            print(f"Could not read: {frame_path}")
            continue

        processed_image = preprocess_image(image)
        text = pytesseract.image_to_string(
            processed_image,
            config="--psm 6"
        )
        text = clean_text(text)

        if not is_good_ocr(text):
            print(f"Low-quality OCR ignored: {frame_path.name}")
            continue

        tokens = _token_set(text)
        if last_tokens and _jaccard_similarity(tokens, last_tokens) >= dedup_threshold:
            print(f"Duplicate slide OCR skipped: {frame_path.name}")
            continue

        last_tokens = tokens
        results.append({
            "timestamp": timestamp,
            "text": text
        })
        print(f"OCR accepted: {frame_path.name}")

    return results


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    frames_folder = project_root / "output" / "frames"
    output_file = project_root / "output" / "ocr_results.json"

    results = extract_text_from_frames(frames_folder)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nOCR processing completed!")
    print(f"Accepted OCR entries: {len(results)}")
    print(f"Results saved to: {output_file}")
