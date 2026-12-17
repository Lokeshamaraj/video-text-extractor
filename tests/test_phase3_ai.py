import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
from fastapi.testclient import TestClient

import src.app as app_module
from src.chunker import create_chunks
from src.ocr_processor import is_good_ocr
from src.rag import retrieve_context
from src.summarizer import parse_study_pack_markdown, translate_study_pack


SAMPLE_NOTES_MD = """# Lecture Summary
Tokens are the core units LLMs use to encode and process language.

# Key Points
- Tokens are smaller units than full words or characters.
- Token IDs map text into numeric vectors.

# Important Concepts
- **Tokenization**: Splitting input text or code into subword units.
- **Vector**: Numerical representation of token IDs.

# Important Definitions
- **Token**: A single unit of text processed by a language model.

# Possible Exam Questions
Q: Why do LLMs convert tokens into IDs?
A: So text can be represented numerically in vectors.
Q: Does token count always equal character count?
A: No, one token typically spans multiple characters.

# Flashcards
Q: What is tokenization?
A: The process of breaking text into model-readable units called tokens.
Q: What does a tokenizer output?
A: Numeric token IDs.
"""


class Phase3AIFeatureTests(unittest.TestCase):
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
        }
        app_module.input_dir = self.tmp_root / "input"
        app_module.output_dir = self.tmp_root / "output"
        app_module.index_file = app_module.output_dir / "lecture.index"
        app_module.metadata_file = app_module.output_dir / "metadata.json"
        app_module.input_dir.mkdir(parents=True, exist_ok=True)
        app_module.output_dir.mkdir(parents=True, exist_ok=True)

        texts = ["Tokens are the building blocks that LLMs use to process language."]
        emb = app_module.embedding_model.encode(texts).astype("float32")
        faiss.normalize_L2(emb)
        idx = faiss.IndexFlatIP(emb.shape[1])
        idx.add(emb)

        app_module.index = idx
        app_module.metadata = [
            {"timestamp": 0.0, "end": 5.0, "type": "speech", "text": texts[0]}
        ]
        app_module.current_mode = "remember"
        app_module.video_ready = True
        app_module.upload_in_progress = False
        (app_module.output_dir / "lecture.txt").write_text(texts[0], encoding="utf-8")

        self.client = TestClient(app_module.app)

    def tearDown(self):
        for key, val in self._orig.items():
            setattr(app_module, key, val)
        self.temp_dir.cleanup()

    def test_ocr_noise_filter_rejects_gibberish_and_accepts_slides(self):
        self.assertFalse(is_good_ocr(": re i * ij aa : ___ v but"))
        self.assertFalse(is_good_ocr("+ Mie et tae ev A his |"))
        self.assertTrue(is_good_ocr("100 tokens roughly equals 75 English words"))

    def test_chunker_applies_segment_overlap(self):
        segments = [
            {"start": 0.0, "end": 3.0, "text": " ".join(["word"] * 50)},
            {"start": 3.0, "end": 6.0, "text": " ".join(["bridge"] * 40)},
            {"start": 6.0, "end": 9.0, "text": " ".join(["tail"] * 30)},
        ]
        chunks = create_chunks(segments, max_words=80, overlap_segments=1)
        self.assertEqual(len(chunks), 2)
        self.assertIn("bridge", chunks[0]["text"])
        self.assertIn("bridge", chunks[1]["text"])
        self.assertIn("tail", chunks[1]["text"])

    def test_rag_deduplicates_near_duplicate_entries_and_computes_hybrid_score(self):
        docs = [
            "Binary search runs in O(log n) time on sorted arrays.",
            "Binary search runs in O(log n) time on sorted arrays!",
            "Hash tables provide O(1) average lookup time.",
        ]
        emb = app_module.embedding_model.encode(docs).astype("float32")
        faiss.normalize_L2(emb)
        idx = faiss.IndexFlatIP(emb.shape[1])
        idx.add(emb)
        meta = [
            {"timestamp": float(i * 5), "end": float(i * 5 + 4), "type": "slide", "text": t}
            for i, t in enumerate(docs)
        ]

        results = retrieve_context("What is the time complexity of binary search?", idx, meta, app_module.embedding_model, top_k=3)
        # Should deduplicate the two identical binary search slides
        binary_matches = [r for r in results if "Binary search" in r["text"]]
        self.assertEqual(len(binary_matches), 1)
        self.assertIn("score", results[0])

    def test_parse_and_translate_study_pack(self):
        pack = parse_study_pack_markdown(SAMPLE_NOTES_MD)
        self.assertIn("Tokens are the core units", pack["summary"])
        self.assertEqual(len(pack["key_points"]), 2)
        self.assertEqual(len(pack["concepts"]), 2)
        self.assertEqual(len(pack["definitions"]), 1)
        self.assertEqual(len(pack["exam_questions"]), 2)
        self.assertEqual(len(pack["flashcards"]), 2)
        self.assertEqual(pack["flashcards"][0]["question"], "What is tokenization?")

        translated = translate_study_pack(
            pack,
            "Spanish",
            translate_fn=lambda text, lang: f"[{lang}] {text}",
        )
        self.assertTrue(translated["summary"].startswith("[Spanish]"))
        self.assertEqual(len(translated["flashcards"]), 2)

    def test_summary_notes_flashcards_and_exam_endpoints(self):
        with patch("src.app.generate_summary", return_value="Concise lecture summary."):
            sum_res = self.client.get("/summary")
        self.assertEqual(sum_res.status_code, 200)
        self.assertEqual(sum_res.json()["summary"], "Concise lecture summary.")

        with patch("src.app.generate_notes", return_value=SAMPLE_NOTES_MD):
            notes_res = self.client.post("/notes", json={"target_language": "English"})
            cards_res = self.client.post("/flashcards", json={"target_language": "English"})
            exam_res = self.client.post("/exam-questions", json={"target_language": "English"})

        self.assertEqual(notes_res.status_code, 200)
        self.assertEqual(len(notes_res.json()["study_pack"]["flashcards"]), 2)
        self.assertEqual(cards_res.status_code, 200)
        self.assertEqual(len(cards_res.json()["flashcards"]), 2)
        self.assertEqual(exam_res.status_code, 200)
        self.assertEqual(len(exam_res.json()["exam_questions"]), 2)

    def test_automatic_summary_during_upload_and_graceful_skip_on_ollama_error(self):
        def fake_audio(_v, a):
            Path(a).write_bytes(b"RIFF")

        def fake_transcribe(_a):
            return {
                "text": "Graphs consist of vertices and edges.",
                "segments": [{"start": 0.0, "end": 3.0, "text": "Graphs consist of vertices and edges."}],
            }

        def fake_frames(_v, f, interval=5):
            Path(f).mkdir(parents=True, exist_ok=True)
            (Path(f) / "frame_0000.jpg").write_bytes(b"frame")

        # Even if generate_summary raises (e.g. Ollama offline), upload still succeeds
        with patch("src.app.validate_video_file", return_value=None), patch(
            "src.app.extract_audio", side_effect=fake_audio
        ), patch("src.app.transcribe_audio", side_effect=fake_transcribe), patch(
            "src.app.extract_frames", side_effect=fake_frames
        ), patch("src.app.extract_text_from_frames", return_value=[]), patch(
            "src.app.generate_summary", side_effect=RuntimeError("Ollama offline")
        ):
            res = self.client.post(
                "/upload",
                files={"file": ("graphs.mp4", b"video-bytes", "video/mp4")},
            )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["video_ready"])

        # When generate_summary succeeds, summary.txt is persisted automatically
        with patch("src.app.validate_video_file", return_value=None), patch(
            "src.app.extract_audio", side_effect=fake_audio
        ), patch("src.app.transcribe_audio", side_effect=fake_transcribe), patch(
            "src.app.extract_frames", side_effect=fake_frames
        ), patch("src.app.extract_text_from_frames", return_value=[]), patch(
            "src.app.generate_summary", return_value="Auto summary of graphs lecture."
        ):
            res2 = self.client.post(
                "/upload",
                files={"file": ("graphs2.mp4", b"video-bytes", "video/mp4")},
            )
        self.assertEqual(res2.status_code, 200)
        self.assertTrue((app_module.output_dir / "summary.txt").exists())
        self.assertEqual(
            (app_module.output_dir / "summary.txt").read_text(encoding="utf-8"),
            "Auto summary of graphs lecture.",
        )


if __name__ == "__main__":
    unittest.main()
