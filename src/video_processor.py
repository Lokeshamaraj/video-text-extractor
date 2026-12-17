import subprocess
from pathlib import Path
import cv2


def validate_video_file(video_path):
    """Verify the file can be opened as a readable video with valid frames."""
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        video.release()
        raise ValueError("Uploaded file is not a valid or readable video.")

    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        success, _ = video.read()
        if not success or not fps or fps <= 0 or total_frames <= 0:
            raise ValueError("Video stream is empty or corrupted.")
    finally:
        video.release()


def extract_audio(video_path, audio_path):
    Path(audio_path).parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(audio_path)
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True
        )
    except subprocess.CalledProcessError as exc:
        stderr_tail = (exc.stderr or "").strip().splitlines()[-3:]
        detail = " | ".join(stderr_tail) if stderr_tail else str(exc)
        raise RuntimeError(f"Audio extraction failed: {detail}") from exc


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    video = project_root / "input" / "lecture.mp4"
    audio = project_root / "output" / "lecture.wav"

    extract_audio(video, audio)

    print("Audio extraction completed!")