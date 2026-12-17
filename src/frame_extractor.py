import cv2
from pathlib import Path


def extract_frames(video_path, output_folder, interval=5):
    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        video.release()
        raise ValueError("Could not open video.")

    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        if not fps or fps <= 0 or total_frames <= 0:
            raise ValueError("Invalid or unreadable video stream.")

        duration = total_frames / fps

        print(f"FPS: {fps}")
        print(f"Duration: {duration:.2f} seconds")

        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        current_time = 0

        while current_time < duration:
            video.set(cv2.CAP_PROP_POS_MSEC, current_time * 1000)

            success, frame = video.read()

            if success:
                filename = output_folder / f"frame_{int(current_time):04d}.jpg"
                cv2.imwrite(str(filename), frame)

                print(f"Saved: {filename}")

            current_time += interval
    finally:
        video.release()

    print("\nFrame extraction completed!")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    video_path = project_root / "input" / "lecture.mp4"
    frames_folder = project_root / "output" / "frames"

    extract_frames(video_path, frames_folder, interval=5)