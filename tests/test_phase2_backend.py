import tempfile
import unittest
from pathlib import Path

import faiss
from fastapi.testclient import TestClient

import src.app as app_module


class Phase2BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self.temp_dir.name)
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
            "processing_stage": app_module.processing_stage,
            "processing_progress": app_module.processing_progress,
        }
        app_module.input_dir = self.tmp_root / "input"
        app_module.output_dir = self.tmp_root / "output"
        app_module.index_file = app_module.output_dir / "lecture.index"
        app_module.metadata_file = app_module.output_dir / "metadata.json"
        app_module.input_dir.mkdir(parents=True, exist_ok=True)
        app_module.output_dir.mkdir(parents=True, exist_ok=True)

        # Create dummy video bytes and populate index
        self.video_bytes = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        (app_module.input_dir / "sample.mp4").write_bytes(self.video_bytes)

        emb = app_module.embedding_model.encode(["Sample lecture content."]).astype("float32")
        faiss.normalize_L2(emb)
        idx = faiss.IndexFlatIP(emb.shape[1])
        idx.add(emb)

        app_module.index = idx
        app_module.metadata = [
            {"timestamp": 0.0, "end": 5.0, "type": "speech", "text": "Sample lecture content."}
        ]
        app_module.current_mode = "remember"
        app_module.video_ready = True
        app_module.upload_in_progress = False
        app_module.current_video = "sample.mp4"
        app_module.processing_stage = "Ready"
        app_module.processing_progress = 100

        self.client = TestClient(app_module.app)

    def tearDown(self):
        for key, val in self._orig.items():
            setattr(app_module, key, val)
        self.temp_dir.cleanup()

    def test_status_reports_progress_and_active_video(self):
        res = self.client.get("/status")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["current_video"], "sample.mp4")
        self.assertEqual(body["processing_stage"], "Ready")
        self.assertEqual(body["processing_progress"], 100)

    def test_video_streaming_full_and_range_requests(self):
        # Full video fetch
        res = self.client.get("/video")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.content, self.video_bytes)
        self.assertEqual(res.headers.get("accept-ranges"), "bytes")

        # Partial byte-range request (used by HTML5 <video> seeking)
        range_res = self.client.get("/video", headers={"Range": "bytes=4-15"})
        self.assertEqual(range_res.status_code, 206)
        self.assertEqual(range_res.content, self.video_bytes[4:16])
        self.assertEqual(
            range_res.headers.get("content-range"),
            f"bytes 4-15/{len(self.video_bytes)}",
        )

        # Invalid range -> 416
        bad_range = self.client.get("/video", headers={"Range": "bytes=999-1000"})
        self.assertEqual(bad_range.status_code, 416)

        # Blocked in fresh mode until new video uploaded
        self.client.post("/set-mode?mode=fresh")
        fresh_video = self.client.get("/video")
        self.assertEqual(fresh_video.status_code, 400)


if __name__ == "__main__":
    unittest.main()
