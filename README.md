# Video-Text Extractor

Full-stack lecture video indexing, retrieval-augmented Q&A, study-pack generation, and offline multilingual translation app built with **FastAPI**, **FAISS**, **Whisper**, **Tesseract OCR**, **Ollama**, and **React + Vite**.

## Features

- **Video Validation & Indexing Pipeline**: Validates uploaded video formats (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.m4v`, `.mpeg`, `.mpg`, `.wmv`), extracts audio, transcribes speech with Whisper, extracts video frames, runs OCR with noise filtering, builds a unified knowledge base, and indexes embeddings (`all-MiniLM-L6-v2`) into FAISS.
- **Remember & Fresh Modes**: Resume a previously indexed lecture (`remember`) or clear active state for a new lecture (`fresh`).
- **Grounded Q&A & Clickable Timestamps**: Retrieves relevant speech/slide chunks and seeks the HTML5 video player directly to cited timestamps via HTTP `Range` streaming (`/video`).
- **Study Pack Generation**: Generates lecture summary, key points, important concepts, definitions, flashcards, and practice exam questions.
- **Offline Multilingual Translation**: Translates Q&A answers, timestamped transcript segments, summaries, study notes, flashcards, and exam questions into common or custom languages using local Ollama models with automatic OOM/context fallback.

## Project Structure

```text
Video-Text Extractor/
├── src/
│   ├── app.py               # FastAPI server & API endpoints
│   ├── video_processor.py   # Video validation & audio extraction
│   ├── transcriber.py       # Whisper speech-to-text
│   ├── frame_extractor.py   # Periodic frame sampling
│   ├── ocr_processor.py     # Frame OCR & noise filtering
│   ├── chunker.py           # Overlapping speech chunking
│   ├── knowledge_builder.py # Combines speech chunks & OCR text
│   ├── embeddings.py        # SentenceTransformer embeddings
│   ├── vector_store.py      # FAISS index creation
│   ├── rag.py               # Hybrid retrieval & grounded Q&A
│   ├── summarizer.py        # Summary, notes & study-pack parser/translator
│   └── translator.py        # Multilingual translation & OOM fallback helper
├── frontend/
│   └── src/App.jsx          # React + Tailwind UI
├── tests/                   # Unit & API tests (unittest + FastAPI TestClient)
└── requirements.txt
```

## Setup & Running Locally

### 1. Prerequisites
- Python environment with dependencies from `requirements.txt` (e.g., `conda` env `video-notes`)
- Node.js & npm (for `frontend/`)
- **FFmpeg** & **Tesseract OCR** installed on PATH
- **Ollama** running locally with lightweight models pulled:
  ```powershell
  ollama pull qwen2.5:0.5b-instruct
  ollama pull llama3.2:1b
  ```

### 2. Optional Environment Variables
- `RAG_MODEL` (default: `qwen2.5:0.5b-instruct`)
- `NOTES_MODEL` (default: `llama3.2:1b`)
- `TRANSLATION_MODEL` (default: `llama3.2:1b`)
- `MAX_UPLOAD_SIZE_MB` (default: `500`)

### 3. Start Backend & Frontend
Backend (port `8000`):
```powershell
conda run -n video-notes uvicorn src.app:app --reload --port 8000
```

Frontend (port `5173`):
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## API Endpoints

- `GET /` — Health check
- `GET /status` — Mode, readiness, processing stage/progress, and active video info
- `GET /languages` — Supported common languages (`allows_custom: true`)
- `POST /set-mode` — Switch between `remember` and `fresh`
- `POST /upload` — Upload and index a video file
- `GET /video` — Stream active video with HTTP `Range` support
- `POST /ask` — Grounded Q&A with clickable timestamp sources
- `GET /transcript` — Transcript text and timestamped segments (`target_language`)
- `GET /summary` — Lecture summary (`target_language`, `force_regenerate`)
- `POST /notes` — Full study pack & markdown (`target_language`, `force_regenerate`)
- `POST /flashcards` — Flashcards from study pack
- `POST /exam-questions` — Practice exam questions from study pack
- `GET /study-pack` — Study pack JSON (`target_language`, `force_regenerate`)
- `POST /translate` — Translate text, transcript, segments, or notes

## Running Tests

Backend tests:
```powershell
python -m unittest discover -s tests -v
```

Frontend lint & build:
```powershell
cd frontend
npm run lint
npm run build
```
