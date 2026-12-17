import whisper
import json
from pathlib import Path


def transcribe_audio(audio_path):
    print("Loading Whisper model...")

    model = whisper.load_model("base")

    print("Transcribing audio...")

    result = model.transcribe(str(audio_path))

    return result


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    audio = project_root / "output" / "lecture.wav"

    result = transcribe_audio(audio)

    # Get complete transcript
    transcript = result["text"]

    # Save normal text transcript
    text_file = project_root / "output" / "lecture.txt"

    with open(text_file, "w", encoding="utf-8") as f:
        f.write(transcript.replace(". ", ".\n\n"))

    # Save timestamped transcript
    segments_file = project_root / "output" / "lecture.json"

    segments = []

    for segment in result["segments"]:
        segments.append({
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"].strip()
        })

    with open(segments_file, "w", encoding="utf-8") as f:
        json.dump(segments, f, indent=4, ensure_ascii=False)

    print("\nTranscript saved to:", text_file)
    print("Timestamped transcript saved to:", segments_file)