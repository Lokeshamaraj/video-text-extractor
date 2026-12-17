import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np
from fastapi.testclient import TestClient

import src.app as app_module
from src.video_processor import validate_video_file


def _build_dummy_index(texts):
    """Build a small normalized FAISS index and metadata list using the real embedding model."""
    embeddings = app_module.embedding_model.encode(texts).astype("float32")
    faiss.normalize_L2(embeddings)
    idx = faiss.IndexFlatIP(embeddings.shape[1])
    idx.add(embeddings)
    meta = [
        {
            "timestamp": float(i * 10),
            "end": float(i * 10 + 8),
            "type": "speech",
            "text": text,
        }
        for i, text in enumerate(texts)
    ]
    return idx, meta


class Phase1BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self.temp_dir.name)

        # Save original module paths/state so tests never alter real project output/
        self._orig = {
            "input_dir": app_module.input_dir,
            "output_dir": app_module.output_dir,
            "index_file": app_module.index_file,
            "metadata_file": app_module.metadata_file,
            "index": app_module.index,
            "metadata": app_module.metadata,
            "current_mode": app_module.current_mode,
            "video_ready": app_module.video_ready,
            "upload_in_progress": app_module.upload_in_progress,
            "current_video": app_module.current_video,
            "last_error": app_module.last_error,
            "max_size": app_module.MAX_UPLOAD_SIZE_BYTES,
        }

        app_module.input_dir = self.tmp_root / "input"
        app_module.output_dir = self.tmp_root / "output"
        app_module.index_file = app_module.output_dir / "lecture.index"
        app_module.metadata_file = app_module.output_dir / "metadata.json"
        app_module.input_dir.mkdir(parents=True, exist_ok=True)
        app_module.output_dir.mkdir(parents=True, exist_ok=True)

        app_module.index = None
        app_module.metadata = []
        app_module.current_mode = "remember"
        app_module.video_ready = False
        app_module.upload_in_progress = False
        app_module.current_video = None
        app_module.last_error = None

        self.client = TestClient(app_module.app)

    def tearDown(self):
        app_module.input_dir = self._orig["input_dir"]
        app_module.output_dir = self._orig["output_dir"]
        app_module.index_file = self._orig["index_file"]
        app_module.metadata_file = self._orig["metadata_file"]
        app_module.index = self._orig["index"]
        app_module.metadata = self._orig["metadata"]
        app_module.current_mode = self._orig["current_mode"]
        app_module.video_ready = self._orig["video_ready"]
        app_module.upload_in_progress = self._orig["upload_in_progress"]
        app_module.current_video = self._orig["current_video"]
        app_module.last_error = self._orig["last_error"]
        app_module.MAX_UPLOAD_SIZE_BYTES = self._orig["max_size"]
        self.temp_dir.cleanup()

    def _seed_persisted_video(self, texts=None):
        texts = texts or [
            "Tokens are the basic building blocks that large language models use to process text."
        ]
        idx, meta = _build_dummy_index(texts)
        faiss.write_index(idx, str(app_module.index_file))
        with open(app_module.metadata_file, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        return idx, meta

    def test_health_and_status_when_no_video(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["message"], "Video RAG API is running!")

        status = self.client.get("/status")
        self.assertEqual(status.status_code, 200)
        body = status.json()
        self.assertEqual(body["mode"], "remember")
        self.assertFalse(body["video_ready"])
        self.assertFalse(body["upload_in_progress"])
        self.assertFalse(body["has_previous_video"])

    def test_ask_protection_no_video_empty_question_and_in_progress(self):
        # No video available
        res = self.client.post("/ask", json={"question": "What is a token?"})
        self.assertEqual(res.status_code, 400)

        # Upload in progress -> 409
        app_module.upload_in_progress = True
        res = self.client.post("/ask", json={"question": "What is a token?"})
        self.assertEqual(res.status_code, 409)
        app_module.upload_in_progress = False

        # Empty question when video is ready -> 400
        idx, meta = self._seed_persisted_video()
        app_module.index = idx
        app_module.metadata = meta
        app_module.video_ready = True

        res = self.client.post("/ask", json={"question": "   "})
        self.assertEqual(res.status_code, 400)
        self.assertIn("empty", res.json()["detail"].lower())

    def test_ask_succeeds_when_ready_and_handles_llm_failure(self):
        idx, meta = self._seed_persisted_video()
        app_module.index = idx
        app_module.metadata = meta
        app_module.video_ready = True

        with patch("src.app.generate_answer", return_value="Tokens are building blocks (0.00s)."):
            res = self.client.post("/ask", json={"question": "What are tokens?"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["answer"], "Tokens are building blocks (0.00s).")
        self.assertGreaterEqual(len(data["sources"]), 1)

        with patch("src.app.generate_answer", side_effect=RuntimeError("Ollama down")):
            res = self.client.post("/ask", json={"question": "What are tokens?"})
        self.assertEqual(res.status_code, 503)

    def test_remember_and_fresh_modes_via_query_and_json(self):
        self._seed_persisted_video()

        # Switch to remember mode via query param -> loads persisted index
        res = self.client.post("/set-mode?mode=remember")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["mode"], "remember")
        self.assertTrue(res.json()["video_ready"])

        # Switch to fresh mode via JSON body -> blocks /ask without destroying persisted index
        res = self.client.post("/set-mode", json={"mode": "fresh"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["mode"], "fresh")
        self.assertFalse(res.json()["video_ready"])

        ask_fresh = self.client.post("/ask", json={"question": "What are tokens?"})
        self.assertEqual(ask_fresh.status_code, 400)
        self.assertIn("fresh", ask_fresh.json()["detail"].lower())

        # Switch back to remember -> previous video is still available
        res = self.client.post("/set-mode", json={"mode": "remember"})
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["video_ready"])

        with patch("src.app.generate_answer", return_value="Mock answer"):
            ask_remember = self.client.post("/ask", json={"question": "What are tokens?"})
        self.assertEqual(ask_remember.status_code, 200)

        # Invalid mode -> 400
        bad = self.client.post("/set-mode?mode=unknown")
        self.assertEqual(bad.status_code, 400)

        # Blocked during upload -> 409
        app_module.upload_in_progress = True
        busy = self.client.post("/set-mode?mode=fresh")
        self.assertEqual(busy.status_code, 409)

    def test_upload_validation_rejects_bad_files_and_concurrent_uploads(self):
        # Unsupported extension
        res = self.client.post(
            "/upload",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        self.assertEqual(res.status_code, 400)

        # Bad MIME type with .mp4 extension
        res = self.client.post(
            "/upload",
            files={"file": ("fake.mp4", b"hello world", "text/plain")},
        )
        self.assertEqual(res.status_code, 400)

        # Empty file
        res = self.client.post(
            "/upload",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("empty", res.json()["detail"].lower())

        # Oversized file -> 413
        app_module.MAX_UPLOAD_SIZE_BYTES = 10
        res = self.client.post(
            "/upload",
            files={"file": ("big.mp4", b"0123456789abcdef", "video/mp4")},
        )
        self.assertEqual(res.status_code, 413)
        app_module.MAX_UPLOAD_SIZE_BYTES = self._orig["max_size"]

        # Corrupt / non-video bytes with .mp4 extension -> 400 from validate_video_file
        res = self.client.post(
            "/upload",
            files={"file": ("corrupt.mp4", b"not a real video stream", "video/mp4")},
        )
        self.assertEqual(res.status_code, 400)
        self.assertFalse(app_module.upload_in_progress)
        self.assertEqual(list(app_module.input_dir.iterdir()), [])

        # Concurrent upload -> 409
        app_module.upload_in_progress = True
        res = self.client.post(
            "/upload",
            files={"file": ("lecture.mp4", b"bytes", "video/mp4")},
        )
        self.assertEqual(res.status_code, 409)

    def test_failed_upload_recovers_cleanly_and_preserves_remembered_video(self):
        idx, meta = self._seed_persisted_video()
        app_module.index = idx
        app_module.metadata = meta
        app_module.current_mode = "remember"
        app_module.video_ready = True

        # Simulate failure mid-pipeline (e.g. ffmpeg / whisper failure)
        with patch("src.app.validate_video_file", return_value=None), patch(
            "src.app.extract_audio", side_effect=RuntimeError("ffmpeg missing audio")
        ):
            res = self.client.post(
                "/upload",
                files={"file": ("broken_lecture.mp4", b"fake-mp4-header", "video/mp4")},
            )

        self.assertEqual(res.status_code, 422)
        self.assertFalse(app_module.upload_in_progress)
        # Previous remembered video must remain ready and intact
        self.assertTrue(app_module.video_ready)
        self.assertIs(app_module.index, idx)
        self.assertEqual(app_module.metadata, meta)
        # No temp or staging artifacts left behind
        self.assertEqual(list(app_module.input_dir.iterdir()), [])
        staging_leftovers = [p for p in app_module.output_dir.iterdir() if p.name.startswith("_staging_")]
        self.assertEqual(staging_leftovers, [])

    def test_successful_upload_in_fresh_and_remember_modes(self):
        # Seed old video
        self._seed_persisted_video(["Old lecture about sorting algorithms."])
        self.client.post("/set-mode?mode=fresh")

        # Stale frame to verify frames folder is replaced cleanly
        stale_frames = app_module.output_dir / "frames"
        stale_frames.mkdir(parents=True, exist_ok=True)
        (stale_frames / "frame_9999.jpg").write_bytes(b"stale")

        def fake_extract_audio(_v, audio_path):
            Path(audio_path).write_bytes(b"RIFF")

        def fake_transcribe(_a):
            return {
                "text": "Binary search divides the sorted array in half.",
                "segments": [
                    {"start": 0.0, "end": 4.0, "text": "Binary search divides the sorted array in half."}
                ],
            }

        def fake_extract_frames(_v, frames_folder, interval=5):
            Path(frames_folder).mkdir(parents=True, exist_ok=True)
            (Path(frames_folder) / "frame_0000.jpg").write_bytes(b"newframe")

        with patch("src.app.validate_video_file", return_value=None), patch(
            "src.app.extract_audio", side_effect=fake_extract_audio
        ), patch("src.app.transcribe_audio", side_effect=fake_transcribe), patch(
            "src.app.extract_frames", side_effect=fake_extract_frames
        ), patch(
            "src.app.extract_text_from_frames",
            return_value=[{"timestamp": 0, "text": "Binary Search O(log n)"}],
        ):
            res = self.client.post(
                "/upload",
                files={"file": ("binary_search.mp4", b"valid-video-bytes", "video/mp4")},
            )

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["video_ready"])
        self.assertEqual(body["mode"], "fresh")
        self.assertEqual(body["filename"], "binary_search.mp4")
        self.assertFalse(app_module.upload_in_progress)
        self.assertTrue((app_module.input_dir / "binary_search.mp4").exists())
        self.assertFalse((app_module.output_dir / "frames" / "frame_9999.jpg").exists())
        self.assertTrue((app_module.output_dir / "frames" / "frame_0000.jpg").exists())

        with patch("src.app.generate_answer", return_value="Binary search takes O(log n) time."):
            ask_res = self.client.post("/ask", json={"question": "What is binary search?"})
        self.assertEqual(ask_res.status_code, 200)
        self.assertIn("Binary", ask_res.json()["sources"][0]["text"])

    def test_validate_video_file_on_real_sample_lecture(self):
        sample_video = self._orig["input_dir"] / "lecture.mp4"
        if sample_video.exists():
            # Should pass without raising
            validate_video_file(sample_video)


if __name__ == "__main__":
    unittest.main()
