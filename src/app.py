import json
import mimetypes
import os
import re
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from starlette.concurrency import run_in_threadpool

from src.chunker import create_chunks
from src.embeddings import create_embeddings
from src.frame_extractor import extract_frames
from src.knowledge_builder import build_knowledge_base
from src.ocr_processor import extract_text_from_frames
from src.rag import (
    generate_answer,
    load_faiss_index,
    load_metadata,
    retrieve_context,
)
from src.summarizer import (
    build_lecture_context,
    generate_notes,
    generate_summary,
    parse_study_pack_markdown,
    translate_study_pack,
)
from src.transcriber import transcribe_audio
from src.translator import (
    COMMON_LANGUAGES,
    is_english,
    normalize_language,
    translate_segments,
    translate_text,
)
from src.vector_store import create_faiss_index
from src.video_processor import extract_audio, validate_video_file

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
    ".mpeg",
    ".mpg",
    ".wmv",
}
ALLOWED_VIDEO_CONTENT_TYPES = {"application/octet-stream"}
MAX_UPLOAD_SIZE_BYTES = int(os.getenv("MAX_UPLOAD_SIZE_MB", "500")) * 1024 * 1024
SIMILARITY_THRESHOLD = 0.38

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str
    target_language: str = "English"


class ModeRequest(BaseModel):
    mode: str


class NotesRequest(BaseModel):
    target_language: str = "English"
    force_regenerate: bool = False


class TranslateRequest(BaseModel):
    target_language: str
    text: str | None = None
    source_type: str = "text"


class VideoValidationError(ValueError):
    """Raised when an uploaded file fails video format or content validation."""


# Project paths
project_root = Path(__file__).resolve().parent.parent
input_dir = project_root / "input"
output_dir = project_root / "output"
index_file = output_dir / "lecture.index"
metadata_file = output_dir / "metadata.json"

# Application state
state_lock = threading.Lock()
index = None
metadata = []

# Default mode: remember previous video
current_mode = "remember"
video_ready = False
upload_in_progress = False
current_video = None
last_error = None
processing_stage = "idle"
processing_progress = 0


def _set_progress(stage: str, progress: int):
    global processing_stage, processing_progress
    with state_lock:
        processing_stage = stage
        processing_progress = progress


def _resolve_persisted_video_name():
    info_file = output_dir / "video_info.json"
    if info_file.exists():
        try:
            data = json.loads(info_file.read_text(encoding="utf-8"))
            filename = data.get("filename")
            if filename and (input_dir / filename).is_file():
                return filename
        except Exception:
            pass

    if input_dir.exists():
        candidates = [
            p
            for p in input_dir.iterdir()
            if p.is_file()
            and not p.name.startswith(".tmp_")
            and p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS
        ]
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0].name
    return None


def _has_persisted_video():
    return index_file.exists() and metadata_file.exists()


def _load_persisted_index():
    """Load FAISS index and metadata from disk if present and non-empty."""
    global index, metadata, current_video
    if not _has_persisted_video():
        return False

    try:
        loaded_index = load_faiss_index(index_file)
        loaded_metadata = load_metadata(metadata_file)
        if loaded_index is None or loaded_index.ntotal == 0 or not loaded_metadata:
            return False
        index = loaded_index
        metadata = loaded_metadata
        current_video = _resolve_persisted_video_name()
        return True
    except Exception as exc:
        print(f"Warning: failed to load previous index/metadata: {exc}")
        index = None
        metadata = []
        current_video = None
        return False


def _is_index_populated():
    return index is not None and len(metadata) > 0 and getattr(index, "ntotal", 0) > 0


# Load previous video if available
if _load_persisted_index():
    video_ready = True
    print("Previous video loaded successfully!")
else:
    print("No previous video found. Please upload a video.")

# Load embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("RAG system ready!")


def _write_json(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def _validate_upload_metadata(file: UploadFile):
    safe_filename = Path(file.filename or "").name.strip()
    if not safe_filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a valid filename.")

    ext = Path(safe_filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext or 'none'}'. Allowed formats: {allowed}.",
        )

    content_type = (file.content_type or "").lower().strip()
    if (
        content_type
        and not content_type.startswith("video/")
        and content_type not in ALLOWED_VIDEO_CONTENT_TYPES
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid content type '{content_type}'. Please upload a video file.",
        )

    return safe_filename


def _process_video_pipeline(video_path: Path, staging_dir: Path):
    """Run validation and full extraction/indexing pipeline into a staging directory."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    frames_folder = staging_dir / "frames"

    _set_progress("Validating video file", 10)
    try:
        validate_video_file(video_path)
    except ValueError as exc:
        raise VideoValidationError(str(exc)) from exc

    audio_path = staging_dir / "lecture.wav"
    _set_progress("Extracting audio track", 20)
    print("Extracting audio...")
    extract_audio(video_path, audio_path)

    _set_progress("Transcribing speech (Whisper)", 35)
    print("Starting transcription...")
    result = transcribe_audio(audio_path)

    transcript = result.get("text", "")
    _write_json(
        staging_dir / "lecture.json",
        [
            {
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"].strip(),
            }
            for segment in result.get("segments", [])
        ],
    )
    with open(staging_dir / "lecture.txt", "w", encoding="utf-8") as f:
        f.write(transcript)
    print("Transcription completed!")

    _set_progress("Extracting video frames", 55)
    print("Extracting video frames...")
    extract_frames(video_path, frames_folder, interval=5)
    print("Frame extraction completed!")

    _set_progress("Running slide OCR", 68)
    print("Starting OCR...")
    ocr_results = extract_text_from_frames(frames_folder)
    print(f"OCR completed! Found {len(ocr_results)} text entries.")
    _write_json(staging_dir / "ocr_results.json", ocr_results)

    _set_progress("Building knowledge base", 80)
    with open(staging_dir / "lecture.json", "r", encoding="utf-8") as f:
        transcript_segments = json.load(f)

    chunks = create_chunks(transcript_segments)
    print(f"Created {len(chunks)} speech chunks.")
    _write_json(staging_dir / "chunks.json", chunks)

    knowledge = build_knowledge_base(chunks, ocr_results)
    if not knowledge:
        raise ValueError("No speech or slide text could be extracted from the video.")

    _write_json(staging_dir / "knowledge_base.json", knowledge)
    print(f"Knowledge base created successfully! Total entries: {len(knowledge)}")

    _set_progress("Generating embeddings", 90)
    print("Creating embeddings...")
    embeddings = create_embeddings(knowledge, model=embedding_model)
    embedded_data = [
        {
            "timestamp": item["timestamp"],
            "end": item["end"],
            "type": item["type"],
            "text": item["text"],
            "embedding": embedding.tolist(),
        }
        for item, embedding in zip(knowledge, embeddings)
    ]
    _write_json(staging_dir / "embeddings.json", embedded_data)

    _set_progress("Building FAISS search index", 94)
    print("Creating FAISS index...")
    new_index, new_metadata = create_faiss_index(
        embedded_data,
        staging_dir / "lecture.index",
        staging_dir / "metadata.json",
    )
    print("FAISS index created successfully!")

    # Automatic lecture summarization (best-effort so an offline LLM does not fail indexing)
    _set_progress("Generating lecture summary", 98)
    try:
        combined_context = build_lecture_context(transcript, ocr_results)
        auto_summary = generate_summary(combined_context, target_language="English")
        if auto_summary:
            (staging_dir / "summary.txt").write_text(auto_summary, encoding="utf-8")
            print("Automatic lecture summary generated!")
    except Exception as exc:
        print(f"Warning: automatic summarization skipped ({exc})")

    return new_index, new_metadata


def _commit_staged_outputs(temp_video_path: Path, safe_filename: str, staging_dir: Path):
    """Promote validated video and staged outputs into input/ and output/."""
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    final_video_path = input_dir / safe_filename
    shutil.move(str(temp_video_path), str(final_video_path))

    # Replace frames folder cleanly so stale frames from previous videos do not linger
    target_frames = output_dir / "frames"
    if target_frames.exists():
        shutil.rmtree(target_frames)
    staged_frames = staging_dir / "frames"
    if staged_frames.exists():
        shutil.move(str(staged_frames), str(target_frames))

    artifact_names = [
        "lecture.wav",
        "lecture.txt",
        "lecture.json",
        "ocr_results.json",
        "chunks.json",
        "knowledge_base.json",
        "embeddings.json",
        "lecture.index",
        "metadata.json",
        "summary.txt",
    ]
    for stale_name in ("ai_notes.txt", "study_pack.json", "summary.txt"):
        stale_file = output_dir / stale_name
        if stale_file.exists():
            stale_file.unlink()

    for name in artifact_names:
        src = staging_dir / name
        if src.exists():
            dst = output_dir / name
            if name == "lecture.index":
                dst = index_file
            elif name == "metadata.json":
                dst = metadata_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))

    _write_json(output_dir / "video_info.json", {"filename": safe_filename})


@app.get("/")
def home():
    return {"message": "Video RAG API is running!"}


@app.get("/languages")
def get_languages():
    return {
        "languages": COMMON_LANGUAGES,
        "allows_custom": True,
    }


@app.get("/status")
def get_status():
    return {
        "mode": current_mode,
        "video_ready": video_ready,
        "upload_in_progress": upload_in_progress,
        "has_previous_video": _is_index_populated() or _has_persisted_video(),
        "current_video": current_video if video_ready else None,
        "chunks_count": len(metadata) if video_ready else 0,
        "processing_stage": processing_stage,
        "processing_progress": processing_progress,
        "has_summary": (output_dir / "summary.txt").exists() if video_ready else False,
        "has_study_pack": (
            ((output_dir / "study_pack.json").exists() or (output_dir / "ai_notes.txt").exists())
            if video_ready
            else False
        ),
        "last_error": last_error,
    }


def _iter_file_range(path: Path, start: int, end: int, chunk_size: int = 1024 * 1024):
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


@app.get("/video")
def stream_active_video(request: Request):
    _ensure_video_ready_for_query()

    filename = current_video or _resolve_persisted_video_name()
    if not filename:
        raise HTTPException(status_code=404, detail="Video file not found on server.")

    video_path = input_dir / Path(filename).name
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found on server.")

    media_type, _ = mimetypes.guess_type(str(video_path))
    media_type = media_type or "video/mp4"
    file_size = video_path.stat().st_size

    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(
            path=video_path,
            media_type=media_type,
            headers={"Accept-Ranges": "bytes"},
        )

    match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match or (not match.group(1) and not match.group(2)):
        raise HTTPException(
            status_code=416,
            detail="Invalid Range header.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    start_str, end_str = match.group(1), match.group(2)
    if start_str:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
    else:
        suffix_len = int(end_str)
        start = max(0, file_size - suffix_len)
        end = file_size - 1

    if start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            detail="Requested range not satisfiable.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    end = min(end, file_size - 1)
    content_length = end - start + 1

    return StreamingResponse(
        _iter_file_range(video_path, start, end),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
        },
    )


@app.post("/set-mode")
def set_mode(
    mode: str | None = Query(default=None),
    body: ModeRequest | None = Body(default=None),
):
    global current_mode, video_ready, current_video

    if upload_in_progress:
        raise HTTPException(
            status_code=409,
            detail="Cannot change mode while a video upload is in progress.",
        )

    selected_mode = mode if mode is not None else (body.mode if body is not None else None)
    if selected_mode not in ["remember", "fresh"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid mode. Choose 'remember' or 'fresh'.",
        )

    current_mode = selected_mode

    if selected_mode == "remember":
        if not _is_index_populated():
            _load_persisted_index()
        elif not current_video:
            current_video = _resolve_persisted_video_name()
        video_ready = _is_index_populated()
    else:
        video_ready = False

    return {
        "message": f"Mode changed to {selected_mode}",
        "mode": current_mode,
        "video_ready": video_ready,
        "has_previous_video": _is_index_populated() or _has_persisted_video(),
        "current_video": current_video if video_ready else None,
    }


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    global index, metadata, video_ready, upload_in_progress, current_video, last_error, processing_stage, processing_progress

    safe_filename = _validate_upload_metadata(file)

    with state_lock:
        if upload_in_progress:
            raise HTTPException(
                status_code=409,
                detail="Another video upload and processing job is already in progress.",
            )
        upload_in_progress = True
        video_ready = False
        last_error = None
        processing_stage = "Uploading video file"
        processing_progress = 5

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = uuid.uuid4().hex
    temp_video_path = input_dir / f".tmp_{run_id}_{safe_filename}"
    staging_dir = output_dir / f"_staging_{run_id}"

    try:
        total_bytes = 0
        with open(temp_video_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                    max_mb = MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file exceeds maximum allowed size of {max_mb} MB.",
                    )
                buffer.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        print("Video uploaded successfully! Starting processing...")
        new_index, new_metadata = await run_in_threadpool(
            _process_video_pipeline,
            temp_video_path,
            staging_dir,
        )

        _commit_staged_outputs(temp_video_path, safe_filename, staging_dir)

        with state_lock:
            index = new_index
            metadata = new_metadata
            current_video = safe_filename
            video_ready = True
            last_error = None
            processing_stage = "Completed"
            processing_progress = 100

        return {
            "message": "Video uploaded, transcribed, and frames extracted successfully!",
            "filename": safe_filename,
            "mode": current_mode,
            "video_ready": video_ready,
            "chunks_count": len(metadata),
        }
    except HTTPException as exc:
        with state_lock:
            last_error = exc.detail
            video_ready = current_mode == "remember" and _is_index_populated()
        raise
    except VideoValidationError as exc:
        with state_lock:
            last_error = str(exc)
            video_ready = current_mode == "remember" and _is_index_populated()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        with state_lock:
            last_error = str(exc)
            video_ready = current_mode == "remember" and _is_index_populated()
        raise HTTPException(
            status_code=422,
            detail=f"Failed to process uploaded video: {exc}",
        ) from exc
    finally:
        await file.close()
        if temp_video_path.exists():
            try:
                temp_video_path.unlink()
            except OSError:
                pass
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        with state_lock:
            upload_in_progress = False
            if last_error:
                processing_stage = "Failed"
            elif video_ready:
                processing_stage = "Ready"


def _ensure_video_ready_for_query():
    if upload_in_progress:
        raise HTTPException(
            status_code=409,
            detail="Video processing is currently in progress. Please wait until it finishes.",
        )

    if not video_ready or not _is_index_populated():
        if current_mode == "fresh":
            raise HTTPException(
                status_code=400,
                detail="Fresh Upload mode is active. Please upload a video before asking questions.",
            )
        raise HTTPException(
            status_code=400,
            detail="No processed video is available. Please upload a video first.",
        )


def _load_active_transcript_text() -> str:
    transcript_file = output_dir / "lecture.txt"
    if transcript_file.exists():
        text = transcript_file.read_text(encoding="utf-8").strip()
        if text:
            return text

    speech_chunks = [item["text"] for item in metadata if item.get("type") == "speech"]
    if speech_chunks:
        return " ".join(speech_chunks)

    raise HTTPException(
        status_code=404,
        detail="Transcript for the active video was not found.",
    )


def _load_active_segments() -> list[dict]:
    segments_file = output_dir / "lecture.json"
    if segments_file.exists():
        with open(segments_file, "r", encoding="utf-8") as f:
            return json.load(f)

    return [
        {
            "start": item["timestamp"],
            "end": item["end"],
            "text": item["text"],
        }
        for item in metadata
        if item.get("type") == "speech"
    ]


def _load_active_ocr_results() -> list[dict]:
    ocr_file = output_dir / "ocr_results.json"
    if ocr_file.exists():
        try:
            with open(ocr_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    return [
        {
            "timestamp": item["timestamp"],
            "text": item["text"],
        }
        for item in metadata
        if item.get("type") == "slide"
    ]


def _get_or_create_study_pack(force_regenerate: bool = False) -> dict:
    pack_file = output_dir / "study_pack.json"
    notes_file = output_dir / "ai_notes.txt"

    if pack_file.exists() and not force_regenerate:
        try:
            with open(pack_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    if notes_file.exists() and not force_regenerate:
        notes_text = notes_file.read_text(encoding="utf-8").strip()
        if notes_text:
            pack = parse_study_pack_markdown(notes_text)
            _write_json(pack_file, pack)
            return pack

    lecture_context = build_lecture_context(
        _load_active_transcript_text(),
        _load_active_ocr_results(),
    )
    notes_text = generate_notes(lecture_context, target_language="English")
    notes_file.parent.mkdir(parents=True, exist_ok=True)
    notes_file.write_text(notes_text, encoding="utf-8")

    pack = parse_study_pack_markdown(notes_text)
    _write_json(pack_file, pack)

    summary_file = output_dir / "summary.txt"
    if pack.get("summary") and (force_regenerate or not summary_file.exists()):
        summary_file.write_text(pack["summary"], encoding="utf-8")

    return pack


@app.post("/ask")
def ask_question(request: QuestionRequest):
    _ensure_video_ready_for_query()

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        target_language = normalize_language(request.target_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    context = retrieve_context(
        question,
        index,
        metadata,
        embedding_model,
        top_k=3,
    )
    context = [item for item in context if item["similarity"] >= SIMILARITY_THRESHOLD]

    # If the user asked in another language and direct retrieval found no strong match,
    # translate the query to English and retry FAISS search.
    if not context and not is_english(target_language):
        try:
            english_query = translate_text(question, "English")
            if english_query and english_query.lower() != question.lower():
                retry_context = retrieve_context(
                    english_query,
                    index,
                    metadata,
                    embedding_model,
                    top_k=3,
                )
                context = [
                    item for item in retry_context
                    if item["similarity"] >= SIMILARITY_THRESHOLD
                ]
        except Exception:
            pass

    try:
        answer = generate_answer(
            question,
            context,
            target_language=target_language,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to generate answer from LLM: {exc}",
        ) from exc

    sources = [
        {
            "timestamp": item["timestamp"],
            "end": item["end"],
            "type": item["type"],
            "similarity": round(item["similarity"], 4),
            "score": round(item.get("score", item["similarity"]), 4),
            "text": item["text"],
        }
        for item in context
    ]

    return {
        "question": question,
        "target_language": target_language,
        "answer": answer,
        "sources": sources,
    }


@app.get("/transcript")
def get_transcript(target_language: str = "English"):
    _ensure_video_ready_for_query()

    try:
        target = normalize_language(target_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    transcript_text = _load_active_transcript_text()
    segments = _load_active_segments()

    if not is_english(target):
        try:
            transcript_text = translate_text(transcript_text, target)
            segments = translate_segments(segments, target)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Failed to translate transcript: {exc}",
            ) from exc

    return {
        "target_language": target,
        "transcript": transcript_text,
        "segments": segments,
    }


@app.get("/summary")
def get_summary(target_language: str = "English", force_regenerate: bool = False):
    _ensure_video_ready_for_query()

    try:
        target = normalize_language(target_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    summary_file = output_dir / "summary.txt"
    try:
        if summary_file.exists() and not force_regenerate:
            summary_text = summary_file.read_text(encoding="utf-8").strip()
        else:
            lecture_context = build_lecture_context(
                _load_active_transcript_text(),
                _load_active_ocr_results(),
            )
            summary_text = generate_summary(lecture_context, target_language="English")
            summary_file.parent.mkdir(parents=True, exist_ok=True)
            summary_file.write_text(summary_text, encoding="utf-8")

        if not is_english(target) and summary_text:
            summary_text = translate_text(summary_text, target)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to generate or translate summary: {exc}",
        ) from exc

    return {
        "target_language": target,
        "summary": summary_text,
    }


@app.post("/notes")
def get_or_generate_notes(request: NotesRequest | None = Body(default=None)):
    _ensure_video_ready_for_query()

    req = request or NotesRequest()
    try:
        target = normalize_language(req.target_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        pack = _get_or_create_study_pack(force_regenerate=req.force_regenerate)
        if not is_english(target):
            pack = translate_study_pack(pack, target, translate_fn=translate_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to generate or translate study notes: {exc}",
        ) from exc

    return {
        "target_language": target,
        "notes": pack.get("markdown", ""),
        "study_pack": pack,
    }


@app.post("/flashcards")
def get_or_generate_flashcards(request: NotesRequest | None = Body(default=None)):
    _ensure_video_ready_for_query()

    req = request or NotesRequest()
    try:
        target = normalize_language(req.target_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        pack = _get_or_create_study_pack(force_regenerate=req.force_regenerate)
        if not is_english(target):
            pack = translate_study_pack(pack, target, translate_fn=translate_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to generate flashcards: {exc}",
        ) from exc

    return {
        "target_language": target,
        "flashcards": pack.get("flashcards", []),
    }


@app.post("/exam-questions")
def get_or_generate_exam_questions(request: NotesRequest | None = Body(default=None)):
    _ensure_video_ready_for_query()

    req = request or NotesRequest()
    try:
        target = normalize_language(req.target_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        pack = _get_or_create_study_pack(force_regenerate=req.force_regenerate)
        if not is_english(target):
            pack = translate_study_pack(pack, target, translate_fn=translate_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to generate exam questions: {exc}",
        ) from exc

    return {
        "target_language": target,
        "exam_questions": pack.get("exam_questions", []),
    }


@app.post("/translate")
def translate_content(request: TranslateRequest):
    try:
        target = normalize_language(request.target_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    source_type = (request.source_type or "text").lower().strip()
    if source_type not in {"text", "transcript", "segments", "notes"}:
        raise HTTPException(
            status_code=400,
            detail="Invalid source_type. Choose 'text', 'transcript', 'segments', or 'notes'.",
        )

    if source_type == "text":
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="Text to translate cannot be empty.")
        try:
            translated = translate_text(request.text, target)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Translation failed: {exc}",
            ) from exc
        return {
            "source_type": "text",
            "target_language": target,
            "translated_text": translated,
        }

    _ensure_video_ready_for_query()

    try:
        if source_type == "transcript":
            transcript_text = _load_active_transcript_text()
            return {
                "source_type": "transcript",
                "target_language": target,
                "translated_text": translate_text(transcript_text, target),
            }

        if source_type == "segments":
            segments = _load_active_segments()
            return {
                "source_type": "segments",
                "target_language": target,
                "segments": translate_segments(segments, target),
            }

        notes_file = output_dir / "ai_notes.txt"
        if notes_file.exists():
            notes_text = notes_file.read_text(encoding="utf-8").strip()
        else:
            notes_text = generate_notes(_load_active_transcript_text(), target_language="English")
            notes_file.parent.mkdir(parents=True, exist_ok=True)
            notes_file.write_text(notes_text, encoding="utf-8")

        return {
            "source_type": "notes",
            "target_language": target,
            "translated_text": translate_text(notes_text, target),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Translation failed: {exc}",
        ) from exc


@app.get("/study-pack")
def get_study_pack(target_language: str = "English", force_regenerate: bool = False):
    _ensure_video_ready_for_query()

    try:
        target = normalize_language(target_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        pack = _get_or_create_study_pack(force_regenerate=force_regenerate)
        if not is_english(target):
            pack = translate_study_pack(pack, target, translate_fn=translate_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to generate study pack: {exc}") from exc

    return {
        "target_language": target,
        **pack,
    }
