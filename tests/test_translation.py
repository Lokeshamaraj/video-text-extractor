import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
from fastapi.testclient import TestClient

import src.app as app_module
from src.translator import (
    chat_with_fallback,
    normalize_language,
    translate_segments,
    translate_text,
)


def _build_dummy_index(texts):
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


class MultilingualTranslationTests(unittest.TestCase):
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
        idx, meta = _build_dummy_index(texts)
        app_module.index = idx
        app_module.metadata = meta
        app_module.current_mode = "remember"
        app_module.video_ready = True
        app_module.upload_in_progress = False

        (app_module.output_dir / "lecture.txt").write_text(texts[0], encoding="utf-8")
        with open(app_module.output_dir / "lecture.json", "w", encoding="utf-8") as f:
            json.dump([{"start": 0.0, "end": 5.0, "text": texts[0]}], f)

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
        self.temp_dir.cleanup()

    def test_normalize_language_supports_codes_and_any_custom_language(self):
        self.assertEqual(normalize_language("hi"), "Hindi")
        self.assertEqual(normalize_language("es"), "Spanish")
        self.assertEqual(normalize_language("ja"), "Japanese")
        self.assertEqual(normalize_language("Swahili"), "Swahili")
        self.assertEqual(normalize_language("  Bhojpuri  "), "Bhojpuri")
        with self.assertRaises(ValueError):
            normalize_language("   ")

    def test_languages_endpoint(self):
        res = self.client.get("/languages")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["allows_custom"])
        names = {item["name"] for item in body["languages"]}
        self.assertIn("Hindi", names)
        self.assertIn("Spanish", names)
        self.assertIn("Japanese", names)

    def test_translate_text_and_segments_with_ollama_mock(self):
        with patch(
            "src.translator.ollama.chat",
            return_value={"message": {"content": "टोकन भाषा मॉडल के मूल भाग हैं।"}},
        ):
            out = translate_text("Tokens are building blocks.", "hi")
        self.assertIn("टोकन", out)

        with patch(
            "src.translator.ollama.chat",
            return_value={"message": {"content": "[1] Hola mundo\n[2] Adios"}},
        ):
            segs = translate_segments(
                [
                    {"start": 0.0, "end": 2.0, "text": "Hello world"},
                    {"start": 2.0, "end": 4.0, "text": "Goodbye"},
                ],
                "Spanish",
            )
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]["text"], "Hola mundo")
        self.assertEqual(segs[1]["start"], 2.0)

    def test_ask_transcript_notes_and_translate_endpoints_for_any_language(self):
        # /ask with non-English target_language
        with patch("src.app.generate_answer", return_value="Los tokens son bloques básicos.") as mock_gen:
            res = self.client.post(
                "/ask",
                json={"question": "What are tokens?", "target_language": "es"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["target_language"], "Spanish")
        self.assertEqual(res.json()["answer"], "Los tokens son bloques básicos.")
        mock_gen.assert_called_once()

        # /transcript translated to any custom language (e.g. Swahili)
        with patch("src.app.translate_text", return_value="Tafsiri ya Swahili"), patch(
            "src.app.translate_segments",
            return_value=[{"start": 0.0, "end": 5.0, "text": "Tafsiri ya Swahili"}],
        ):
            tr_res = self.client.get("/transcript?target_language=Swahili")
        self.assertEqual(tr_res.status_code, 200)
        self.assertEqual(tr_res.json()["target_language"], "Swahili")
        self.assertEqual(tr_res.json()["transcript"], "Tafsiri ya Swahili")

        # /notes translated to Hindi
        with patch("src.app.generate_notes", return_value="# Lecture Summary\nTokens explained."), patch(
            "src.app.translate_text", return_value="# व्याख्यान सारांश\nटोकन समझाए गए।"
        ):
            notes_res = self.client.post("/notes", json={"target_language": "hi"})
        self.assertEqual(notes_res.status_code, 200)
        self.assertEqual(notes_res.json()["target_language"], "Hindi")
        self.assertIn("व्याख्यान", notes_res.json()["notes"])

        # /translate arbitrary text into Japanese
        with patch("src.app.translate_text", return_value="トークンは基本単位です。"):
            t_res = self.client.post(
                "/translate",
                json={
                    "source_type": "text",
                    "text": "Tokens are basic units.",
                    "target_language": "ja",
                },
            )
        self.assertEqual(t_res.status_code, 200)
        self.assertEqual(t_res.json()["target_language"], "Japanese")
        self.assertEqual(t_res.json()["translated_text"], "トークンは基本単位です。")

        # /translate rejects empty target language or invalid source_type
        bad_lang = self.client.post(
            "/translate",
            json={"source_type": "text", "text": "hi", "target_language": "   "},
        )
        self.assertEqual(bad_lang.status_code, 400)

    def test_chat_with_fallback_recovers_from_oom(self):
        calls = []

        def fake_chat(model, messages, options):
            calls.append((model, options["num_ctx"]))
            if model == "llama3.2:3b" or options["num_ctx"] > 1024:
                raise RuntimeError("llama-server reported out-of-memory during startup: failed to allocate buffer for kv cache")
            return {"message": {"content": "ok"}}

        with patch("src.translator.ollama.chat", side_effect=fake_chat):
            res = chat_with_fallback("llama3.2:3b", [{"role": "user", "content": "hi"}], {"num_ctx": 2048})

        self.assertEqual(res["message"]["content"], "ok")
        self.assertEqual(
            calls,
            [
                ("llama3.2:3b", 2048),
                ("llama3.2:3b", 1024),
                ("llama3.2:1b", 1536),
                ("llama3.2:1b", 1024),
            ],
        )

        with patch("src.translator.ollama.chat", side_effect=ConnectionError("connection refused")):
            with self.assertRaises(ConnectionError):
                chat_with_fallback("llama3.2:1b", [{"role": "user", "content": "hi"}], {"num_ctx": 1536})


if __name__ == "__main__":
    unittest.main()
