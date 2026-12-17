import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";

function formatTimestamp(seconds) {
  const numeric = Number(seconds);
  if (Number.isNaN(numeric) || numeric < 0) return "00:00";
  const totalSec = Math.floor(numeric);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
}

function AnswerWithTimestamps({ text, onJump }) {
  const parts = text.split(/(\b\d+(?:\.\d+)?s\b|\b\d+:\d{2}\b)/g);

  return (
    <div className="space-y-2 text-sm leading-6 text-zinc-800 whitespace-pre-line">
      {parts.map((part, idx) => {
        const secMatch = part.match(/^(\d+(?:\.\d+)?)s$/);
        if (secMatch) {
          const target = parseFloat(secMatch[1]);
          return (
            <button
              key={idx}
              type="button"
              onClick={() => onJump(target)}
              className="mx-0.5 inline-flex items-center rounded border border-zinc-300 bg-zinc-100 px-1.5 py-0.5 font-mono text-xs text-zinc-800 hover:bg-zinc-200 cursor-pointer"
              title={`Seek to ${formatTimestamp(target)}`}
            >
              {part}
            </button>
          );
        }

        const minMatch = part.match(/^(\d+):(\d{2})$/);
        if (minMatch) {
          const target = parseInt(minMatch[1], 10) * 60 + parseInt(minMatch[2], 10);
          return (
            <button
              key={idx}
              type="button"
              onClick={() => onJump(target)}
              className="mx-0.5 inline-flex items-center rounded border border-zinc-300 bg-zinc-100 px-1.5 py-0.5 font-mono text-xs text-zinc-800 hover:bg-zinc-200 cursor-pointer"
              title={`Seek to ${part}`}
            >
              {part}
            </button>
          );
        }

        return <span key={idx}>{part}</span>;
      })}
    </div>
  );
}

function App() {
  const videoRef = useRef(null);
  const pollTimerRef = useRef(null);

  const [mode, setMode] = useState("remember");
  const [videoReady, setVideoReady] = useState(false);
  const [hasPreviousVideo, setHasPreviousVideo] = useState(false);
  const [currentVideo, setCurrentVideo] = useState(null);
  const [chunksCount, setChunksCount] = useState(0);
  const [videoVersion, setVideoVersion] = useState(1);

  const [selectedFile, setSelectedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [processingStage, setProcessingStage] = useState("idle");
  const [processingProgress, setProcessingProgress] = useState(0);
  const [statusMessage, setStatusMessage] = useState(null);
  const [errorBanner, setErrorBanner] = useState(null);

  const [languages, setLanguages] = useState([
    { code: "en", name: "English" },
    { code: "hi", name: "Hindi" },
    { code: "es", name: "Spanish" },
    { code: "fr", name: "French" },
  ]);
  const [selectedLanguage, setSelectedLanguage] = useState("English");
  const [useCustomLanguage, setUseCustomLanguage] = useState(false);
  const [customLanguage, setCustomLanguage] = useState("");

  const [activeTab, setActiveTab] = useState("query");

  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [answerLanguage, setAnswerLanguage] = useState("English");
  const [sources, setSources] = useState([]);
  const [asking, setAsking] = useState(false);

  const [segments, setSegments] = useState([]);
  const [transcriptText, setTranscriptText] = useState("");
  const [transcriptLang, setTranscriptLang] = useState("");
  const [loadingTranscript, setLoadingTranscript] = useState(false);

  const [summaryText, setSummaryText] = useState("");
  const [summaryLang, setSummaryLang] = useState("");
  const [loadingSummary, setLoadingSummary] = useState(false);

  const [studyPack, setStudyPack] = useState(null);
  const [notesText, setNotesText] = useState("");
  const [notesLang, setNotesLang] = useState("");
  const [loadingNotes, setLoadingNotes] = useState(false);
  const [showRawNotes, setShowRawNotes] = useState(false);

  const [cardIndex, setCardIndex] = useState(0);
  const [cardFlipped, setCardFlipped] = useState(false);
  const [showAllCards, setShowAllCards] = useState(false);
  const [revealedExams, setRevealedExams] = useState({});

  const effectiveLanguage = useCustomLanguage
    ? customLanguage.trim() || "English"
    : selectedLanguage;

  const clearLectureOutputs = () => {
    setAnswer("");
    setSources([]);
    setSegments([]);
    setTranscriptText("");
    setSummaryText("");
    setStudyPack(null);
    setNotesText("");
    setCardIndex(0);
    setCardFlipped(false);
    setRevealedExams({});
  };

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const applyStatus = useCallback(
    (data) => {
      setMode(data.mode || "remember");
      setVideoReady(Boolean(data.video_ready));
      setHasPreviousVideo(Boolean(data.has_previous_video));
      setCurrentVideo(data.current_video || null);
      setChunksCount(data.chunks_count || 0);
      setProcessingStage(data.processing_stage || "idle");
      setProcessingProgress(data.processing_progress || 0);
      if (!data.upload_in_progress) {
        setUploading(false);
        stopPolling();
      }
    },
    [stopPolling]
  );

  const fetchStatus = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/status`);
      if (!res.ok) return null;
      const data = await res.json();
      applyStatus(data);
      return data;
    } catch {
      return null;
    }
  }, [applyStatus]);

  const startPolling = useCallback(() => {
    stopPolling();
    pollTimerRef.current = setInterval(async () => {
      await fetchStatus();
    }, 700);
  }, [fetchStatus, stopPolling]);

  useEffect(() => {
    const init = async () => {
      const status = await fetchStatus();
      if (status?.upload_in_progress) {
        setUploading(true);
        startPolling();
      }
      try {
        const langRes = await fetch(`${API_BASE}/languages`);
        if (langRes.ok) {
          const langData = await langRes.json();
          if (Array.isArray(langData.languages) && langData.languages.length > 0) {
            setLanguages(langData.languages);
          }
        }
      } catch {
        // Fallback list stays active if backend is not reachable yet
      }
    };
    init();
    return () => stopPolling();
  }, [fetchStatus, startPolling, stopPolling]);

  const handleModeChange = async (newMode) => {
    if (uploading || newMode === mode) return;
    setErrorBanner(null);
    setStatusMessage(null);

    try {
      const res = await fetch(`${API_BASE}/set-mode`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: newMode }),
      });
      const data = await res.json();
      if (!res.ok) {
        setErrorBanner(data.detail || "Failed to switch mode.");
        return;
      }

      setMode(data.mode);
      setVideoReady(Boolean(data.video_ready));
      setHasPreviousVideo(Boolean(data.has_previous_video));
      setCurrentVideo(data.current_video || null);

      if (newMode === "fresh") {
        clearLectureOutputs();
        setStatusMessage("Fresh mode: upload a new video file to index.");
      } else if (data.video_ready) {
        setVideoVersion((v) => v + 1);
        setStatusMessage("Loaded previous index.");
      } else {
        setStatusMessage("Remember mode active (no saved index found).");
      }
    } catch {
      setErrorBanner("Backend unreachable.");
    }
  };

  const uploadVideo = async () => {
    if (!selectedFile || uploading) return;

    setUploading(true);
    setErrorBanner(null);
    setStatusMessage(null);
    setProcessingStage("Uploading video file");
    setProcessingProgress(5);
    startPolling();

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch(`${API_BASE}/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        setErrorBanner(data.detail || "Upload failed.");
      } else {
        clearLectureOutputs();
        setSelectedFile(null);
        setVideoVersion((v) => v + 1);
        setStatusMessage(`Indexed ${data.filename} (${data.chunks_count} chunks).`);
      }
    } catch {
      setErrorBanner("Upload failed: could not reach backend.");
    } finally {
      stopPolling();
      setUploading(false);
      await fetchStatus();
    }
  };

  const askQuestion = async () => {
    if (!question.trim() || !videoReady || uploading || asking) return;

    setAsking(true);
    setErrorBanner(null);
    setAnswer("");
    setSources([]);

    try {
      const response = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: question.trim(),
          target_language: effectiveLanguage,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        setErrorBanner(data.detail || "Query failed.");
      } else {
        setAnswer(data.answer);
        setAnswerLanguage(data.target_language || effectiveLanguage);
        setSources(data.sources || []);
      }
    } catch {
      setErrorBanner("Backend unreachable.");
    } finally {
      setAsking(false);
    }
  };

  const loadTranscript = async () => {
    if (!videoReady || uploading || loadingTranscript) return;
    setLoadingTranscript(true);
    setErrorBanner(null);

    try {
      const params = new URLSearchParams({ target_language: effectiveLanguage });
      const res = await fetch(`${API_BASE}/transcript?${params.toString()}`);
      const data = await res.json();
      if (!res.ok) {
        setErrorBanner(data.detail || "Failed to load transcript.");
      } else {
        setTranscriptText(data.transcript || "");
        setSegments(data.segments || []);
        setTranscriptLang(data.target_language || effectiveLanguage);
      }
    } catch {
      setErrorBanner("Backend unreachable.");
    } finally {
      setLoadingTranscript(false);
    }
  };

  const loadSummary = async (forceRegenerate = false) => {
    if (!videoReady || uploading || loadingSummary) return;
    setLoadingSummary(true);
    setErrorBanner(null);

    try {
      const params = new URLSearchParams({
        target_language: effectiveLanguage,
        force_regenerate: String(forceRegenerate),
      });
      const res = await fetch(`${API_BASE}/summary?${params.toString()}`);
      const data = await res.json();
      if (!res.ok) {
        setErrorBanner(data.detail || "Failed to load summary.");
      } else {
        setSummaryText(data.summary || "");
        setSummaryLang(data.target_language || effectiveLanguage);
      }
    } catch {
      setErrorBanner("Backend unreachable.");
    } finally {
      setLoadingSummary(false);
    }
  };

  const loadStudyPack = async (forceRegenerate = false) => {
    if (!videoReady || uploading || loadingNotes) return;
    setLoadingNotes(true);
    setErrorBanner(null);

    try {
      const res = await fetch(`${API_BASE}/notes`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_language: effectiveLanguage,
          force_regenerate: forceRegenerate,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setErrorBanner(data.detail || "Failed to generate study notes.");
      } else {
        setNotesText(data.notes || "");
        setStudyPack(data.study_pack || null);
        setNotesLang(data.target_language || effectiveLanguage);
        setCardIndex(0);
        setCardFlipped(false);
        setRevealedExams({});
      }
    } catch {
      setErrorBanner("Backend unreachable.");
    } finally {
      setLoadingNotes(false);
    }
  };

  const jumpToTimestamp = (seconds) => {
    const videoEl = videoRef.current;
    if (!videoEl) return;
    const target = Math.max(0, Number(seconds) || 0);
    videoEl.currentTime = target;
    videoEl.play().catch(() => {});
  };

  const videoSrc = videoReady ? `${API_BASE}/video?v=${videoVersion}` : null;
  const flashcards = studyPack?.flashcards || [];
  const examQuestions = studyPack?.exam_questions || [];
  const currentCard = flashcards[cardIndex] || null;

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900">
      {/* Header Bar */}
      <header className="border-b border-zinc-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-5 py-3">
          <div className="flex items-center gap-3">
            <span className="font-mono text-sm font-semibold tracking-tight text-zinc-900">
              video-text-extractor
            </span>
            <span className="text-zinc-300">/</span>
            <span className="inline-flex items-center gap-1.5 font-mono text-xs text-zinc-600">
              <span
                className={`h-2 w-2 rounded-full ${
                  uploading
                    ? "bg-amber-500"
                    : videoReady
                      ? "bg-emerald-600"
                      : "bg-zinc-400"
                }`}
              />
              {uploading
                ? `processing (${processingProgress}%)`
                : videoReady
                  ? `ready · ${chunksCount} chunks`
                  : mode === "fresh"
                    ? "awaiting upload"
                    : "no index"}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Mode Switch */}
            <div className="inline-flex rounded-md border border-zinc-200 bg-zinc-100 p-0.5">
              <button
                type="button"
                disabled={uploading}
                onClick={() => handleModeChange("remember")}
                className={`rounded px-2.5 py-1 text-xs font-medium transition cursor-pointer disabled:opacity-50 ${
                  mode === "remember"
                    ? "bg-white text-zinc-900 shadow-2xs"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                Remember
              </button>
              <button
                type="button"
                disabled={uploading}
                onClick={() => handleModeChange("fresh")}
                className={`rounded px-2.5 py-1 text-xs font-medium transition cursor-pointer disabled:opacity-50 ${
                  mode === "fresh"
                    ? "bg-white text-zinc-900 shadow-2xs"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                Fresh
              </button>
            </div>

            {/* Output Language */}
            <div className="flex items-center gap-1.5">
              <label className="text-xs text-zinc-500">Lang:</label>
              <select
                value={useCustomLanguage ? "__custom__" : selectedLanguage}
                onChange={(e) => {
                  if (e.target.value === "__custom__") {
                    setUseCustomLanguage(true);
                  } else {
                    setUseCustomLanguage(false);
                    setSelectedLanguage(e.target.value);
                  }
                }}
                className="rounded-md border border-zinc-300 bg-white px-2 py-1 text-xs text-zinc-800 outline-none focus:border-zinc-500"
              >
                {languages.map((lang) => (
                  <option key={lang.code} value={lang.name}>
                    {lang.name}
                  </option>
                ))}
                <option value="__custom__">Custom...</option>
              </select>

              {useCustomLanguage && (
                <input
                  type="text"
                  placeholder="Language name"
                  value={customLanguage}
                  onChange={(e) => setCustomLanguage(e.target.value)}
                  className="w-28 rounded-md border border-zinc-300 bg-white px-2 py-1 text-xs outline-none focus:border-zinc-500"
                />
              )}
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-5 py-5">
        {errorBanner && (
          <div className="mb-4 flex items-center justify-between rounded-md border border-red-300 bg-red-50 px-3 py-2 text-xs text-red-800">
            <span className="font-mono">{errorBanner}</span>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              className="ml-4 font-medium text-red-700 hover:underline cursor-pointer"
            >
              close
            </button>
          </div>
        )}

        {statusMessage && !errorBanner && (
          <div className="mb-4 flex items-center justify-between rounded-md border border-zinc-300 bg-white px-3 py-2 text-xs text-zinc-700">
            <span>{statusMessage}</span>
            <button
              type="button"
              onClick={() => setStatusMessage(null)}
              className="ml-4 text-zinc-500 hover:underline cursor-pointer"
            >
              close
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left Pane: Video + Ingest */}
          <div className="space-y-4 lg:col-span-5">
            <section className="rounded-md border border-zinc-200 bg-white">
              <div className="flex items-center justify-between border-b border-zinc-200 px-3.5 py-2.5">
                <span className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                  Video
                </span>
                {currentVideo && (
                  <span className="max-w-[240px] truncate font-mono text-xs text-zinc-500">
                    {currentVideo}
                  </span>
                )}
              </div>

              <div className="p-3.5">
                {videoSrc ? (
                  <video
                    ref={videoRef}
                    key={videoSrc}
                    controls
                    preload="metadata"
                    src={videoSrc}
                    className="aspect-video w-full rounded border border-zinc-200 bg-black"
                  />
                ) : (
                  <div className="flex aspect-video w-full flex-col items-center justify-center rounded border border-dashed border-zinc-300 bg-zinc-50 px-4 text-center">
                    <p className="font-mono text-xs text-zinc-600">
                      {mode === "fresh" ? "fresh mode — no video loaded" : "no video indexed"}
                    </p>
                    <p className="mt-1 text-xs text-zinc-400">
                      {mode === "fresh" && hasPreviousVideo
                        ? "Upload a new file or switch to Remember."
                        : "Select a video file below to run extraction."}
                    </p>
                  </div>
                )}
              </div>
            </section>

            <section className="rounded-md border border-zinc-200 bg-white">
              <div className="border-b border-zinc-200 px-3.5 py-2.5">
                <span className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                  Upload &amp; Index
                </span>
              </div>

              <div className="space-y-3 p-3.5">
                <input
                  type="file"
                  accept="video/*"
                  disabled={uploading}
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                  className="block w-full rounded border border-zinc-300 bg-zinc-50 p-2 text-xs text-zinc-700 file:mr-3 file:rounded file:border file:border-zinc-300 file:bg-white file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-zinc-800 hover:file:bg-zinc-100 disabled:opacity-50"
                />

                {selectedFile && !uploading && (
                  <div className="flex items-center justify-between font-mono text-xs text-zinc-600">
                    <span className="truncate">{selectedFile.name}</span>
                    <span className="ml-2 shrink-0">
                      {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                    </span>
                  </div>
                )}

                <button
                  type="button"
                  disabled={!selectedFile || uploading}
                  onClick={uploadVideo}
                  className="w-full rounded-md bg-zinc-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
                >
                  {uploading ? "Processing..." : "Upload & Index"}
                </button>

                {uploading && (
                  <div className="space-y-1.5 border-t border-zinc-100 pt-2.5">
                    <div className="flex items-center justify-between font-mono text-xs text-zinc-700">
                      <span>{processingStage}</span>
                      <span>{processingProgress}%</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded bg-zinc-200">
                      <div
                        className="h-full bg-zinc-900 transition-all duration-300"
                        style={{ width: `${Math.max(5, processingProgress)}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>
            </section>
          </div>

          {/* Right Pane: Query / Transcript / Notes / Flashcards / Exam */}
          <div className="lg:col-span-7">
            <section className="rounded-md border border-zinc-200 bg-white">
              <div className="flex flex-wrap items-center justify-between border-b border-zinc-200 px-3.5">
                <div className="flex flex-wrap gap-1">
                  {[
                    { id: "query", label: "Query" },
                    { id: "transcript", label: "Transcript" },
                    { id: "notes", label: "Summary & Notes" },
                    { id: "flashcards", label: "Flashcards" },
                    { id: "exam", label: "Exam Prep" },
                  ].map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setActiveTab(tab.id)}
                      className={`border-b-2 px-3 py-2.5 text-xs font-semibold transition cursor-pointer ${
                        activeTab === tab.id
                          ? "border-zinc-900 text-zinc-900"
                          : "border-transparent text-zinc-500 hover:text-zinc-800"
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
                <span className="font-mono text-[11px] text-zinc-400">
                  out: {effectiveLanguage}
                </span>
              </div>

              <div className="p-4">
                {/* Query Tab */}
                {activeTab === "query" && (
                  <div className="space-y-4">
                    <div className="flex gap-2">
                      <input
                        type="text"
                        placeholder={
                          videoReady
                            ? "Ask about lecture content..."
                            : "Load or upload a video first"
                        }
                        disabled={!videoReady || uploading || asking}
                        value={question}
                        onChange={(e) => setQuestion(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") askQuestion();
                        }}
                        className="flex-1 rounded-md border border-zinc-300 px-3 py-2 text-sm outline-none focus:border-zinc-600 disabled:bg-zinc-100"
                      />
                      <button
                        type="button"
                        disabled={!videoReady || uploading || asking || !question.trim()}
                        onClick={askQuestion}
                        className="rounded-md bg-zinc-900 px-4 py-2 text-xs font-medium text-white hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
                      >
                        {asking ? "Running..." : "Ask"}
                      </button>
                    </div>

                    {answer ? (
                      <div className="space-y-4">
                        <div className="rounded-md border border-zinc-200 bg-zinc-50 p-3.5">
                          <div className="mb-2 flex items-center justify-between border-b border-zinc-200 pb-1.5">
                            <span className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                              Answer
                            </span>
                            <span className="font-mono text-[11px] text-zinc-500">
                              {answerLanguage}
                            </span>
                          </div>
                          <AnswerWithTimestamps
                            text={answer}
                            onJump={jumpToTimestamp}
                          />
                        </div>

                        <div>
                          <div className="mb-2 flex items-center justify-between">
                            <span className="text-xs font-semibold uppercase tracking-wider text-zinc-600">
                              Sources
                            </span>
                            <span className="font-mono text-xs text-zinc-400">
                              {sources.length} matched
                            </span>
                          </div>

                          {sources.length === 0 ? (
                            <p className="text-xs text-zinc-500">
                              No chunks met the similarity threshold.
                            </p>
                          ) : (
                            <div className="divide-y divide-zinc-200 rounded-md border border-zinc-200">
                              {sources.map((source, idx) => (
                                <div key={idx} className="p-3 text-sm">
                                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                                    <div className="flex items-center gap-2">
                                      <button
                                        type="button"
                                        onClick={() => jumpToTimestamp(source.timestamp)}
                                        className="rounded border border-zinc-300 bg-zinc-100 px-2 py-0.5 font-mono text-xs text-zinc-800 hover:bg-zinc-200 cursor-pointer"
                                      >
                                        {formatTimestamp(source.timestamp)} -{" "}
                                        {formatTimestamp(source.end)}
                                      </button>
                                      <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[11px] text-zinc-600">
                                        {source.type}
                                      </span>
                                    </div>
                                    <span className="font-mono text-xs text-zinc-500">
                                      score {(source.score ?? source.similarity).toFixed(2)}
                                    </span>
                                  </div>
                                  <p className="text-xs leading-5 text-zinc-700">
                                    {source.text}
                                  </p>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    ) : (
                      <div className="rounded-md border border-dashed border-zinc-200 py-10 text-center font-mono text-xs text-zinc-400">
                        ready for query
                      </div>
                    )}
                  </div>
                )}

                {/* Transcript Tab */}
                {activeTab === "transcript" && (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs text-zinc-500">
                        {transcriptLang ? `lang: ${transcriptLang}` : "timestamped segments"}
                      </span>
                      <button
                        type="button"
                        disabled={!videoReady || uploading || loadingTranscript}
                        onClick={loadTranscript}
                        className="rounded-md bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-40 cursor-pointer"
                      >
                        {loadingTranscript
                          ? "Loading..."
                          : `Fetch (${effectiveLanguage})`}
                      </button>
                    </div>

                    {segments.length > 0 ? (
                      <div className="custom-scroll max-h-[520px] divide-y divide-zinc-200 overflow-y-auto rounded-md border border-zinc-200">
                        {segments.map((seg, idx) => (
                          <div key={idx} className="flex items-start gap-3 p-2.5">
                            <button
                              type="button"
                              onClick={() => jumpToTimestamp(seg.start)}
                              className="shrink-0 rounded border border-zinc-300 bg-zinc-100 px-2 py-0.5 font-mono text-xs text-zinc-800 hover:bg-zinc-200 cursor-pointer"
                            >
                              {formatTimestamp(seg.start)}
                            </button>
                            <p className="text-xs leading-5 text-zinc-800">
                              {seg.text}
                            </p>
                          </div>
                        ))}
                      </div>
                    ) : transcriptText ? (
                      <p className="whitespace-pre-line text-xs leading-6 text-zinc-800">
                        {transcriptText}
                      </p>
                    ) : (
                      <div className="rounded-md border border-dashed border-zinc-200 py-10 text-center font-mono text-xs text-zinc-400">
                        click Fetch to load transcript
                      </div>
                    )}
                  </div>
                )}

                {/* Summary & Notes Tab */}
                {activeTab === "notes" && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-xs text-zinc-500">
                        {notesLang
                          ? `notes: ${notesLang}`
                          : summaryLang
                            ? `summary: ${summaryLang}`
                            : "auto summary & structured notes"}
                      </span>
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          disabled={!videoReady || uploading || loadingSummary}
                          onClick={() => loadSummary(false)}
                          className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50 disabled:opacity-40 cursor-pointer"
                        >
                          {loadingSummary ? "Summarizing..." : `Summary (${effectiveLanguage})`}
                        </button>
                        <button
                          type="button"
                          disabled={!videoReady || uploading || loadingNotes}
                          onClick={() => loadStudyPack(false)}
                          className="rounded-md bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-40 cursor-pointer"
                        >
                          {loadingNotes ? "Generating..." : `Full Study Pack (${effectiveLanguage})`}
                        </button>
                        {studyPack && (
                          <>
                            <button
                              type="button"
                              disabled={!videoReady || uploading || loadingNotes}
                              onClick={() => loadStudyPack(true)}
                              className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-40 cursor-pointer"
                            >
                              Regenerate
                            </button>
                            <button
                              type="button"
                              onClick={() => setShowRawNotes((v) => !v)}
                              className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-[11px] text-zinc-600 hover:bg-zinc-50 cursor-pointer"
                            >
                              {showRawNotes ? "Structured" : "Markdown"}
                            </button>
                          </>
                        )}
                      </div>
                    </div>

                    {summaryText && !studyPack && (
                      <div className="rounded-md border border-zinc-200 bg-zinc-50 p-3.5">
                        <div className="mb-1.5 font-mono text-[11px] uppercase tracking-wider text-zinc-500">
                          Lecture Summary
                        </div>
                        <div className="whitespace-pre-line text-xs leading-6 text-zinc-800">
                          {summaryText}
                        </div>
                      </div>
                    )}

                    {studyPack ? (
                      showRawNotes ? (
                        <div className="custom-scroll max-h-[520px] overflow-y-auto rounded-md border border-zinc-200 bg-zinc-50 p-3.5">
                          <div className="whitespace-pre-line font-mono text-xs leading-6 text-zinc-800">
                            {notesText}
                          </div>
                        </div>
                      ) : (
                        <div className="custom-scroll max-h-[540px] space-y-4 overflow-y-auto pr-1">
                          {studyPack.summary && (
                            <div className="rounded-md border border-zinc-200 bg-zinc-50 p-3.5">
                              <h3 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-zinc-600">
                                Summary
                              </h3>
                              <p className="whitespace-pre-line text-xs leading-6 text-zinc-800">
                                {studyPack.summary}
                              </p>
                            </div>
                          )}

                          {studyPack.key_points?.length > 0 && (
                            <div className="rounded-md border border-zinc-200 p-3.5">
                              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-600">
                                Key Points
                              </h3>
                              <ul className="list-disc space-y-1 pl-4 text-xs leading-5 text-zinc-800">
                                {studyPack.key_points.map((pt, idx) => (
                                  <li key={idx}>{pt}</li>
                                ))}
                              </ul>
                            </div>
                          )}

                          {studyPack.concepts?.length > 0 && (
                            <div className="rounded-md border border-zinc-200 p-3.5">
                              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-600">
                                Important Concepts
                              </h3>
                              <div className="divide-y divide-zinc-100">
                                {studyPack.concepts.map((c, idx) => (
                                  <div key={idx} className="py-1.5 text-xs leading-5">
                                    <span className="font-semibold text-zinc-900">{c.term}</span>
                                    {c.explanation && (
                                      <span className="text-zinc-700"> — {c.explanation}</span>
                                    )}
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}

                          {studyPack.definitions?.length > 0 && (
                            <div className="rounded-md border border-zinc-200 p-3.5">
                              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-600">
                                Definitions
                              </h3>
                              <div className="divide-y divide-zinc-100">
                                {studyPack.definitions.map((d, idx) => (
                                  <div key={idx} className="py-1.5 text-xs leading-5">
                                    <span className="font-mono font-semibold text-zinc-900">
                                      {d.term}
                                    </span>
                                    {d.definition && (
                                      <span className="text-zinc-700">: {d.definition}</span>
                                    )}
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      )
                    ) : !summaryText ? (
                      <div className="rounded-md border border-dashed border-zinc-200 py-10 text-center font-mono text-xs text-zinc-400">
                        click Summary or Full Study Pack
                      </div>
                    ) : null}
                  </div>
                )}

                {/* Flashcards Tab */}
                {activeTab === "flashcards" && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-xs text-zinc-500">
                        {flashcards.length > 0
                          ? `${flashcards.length} cards · ${notesLang || effectiveLanguage}`
                          : "active recall deck"}
                      </span>
                      <div className="flex gap-2">
                        {flashcards.length > 0 && (
                          <button
                            type="button"
                            onClick={() => setShowAllCards((v) => !v)}
                            className="rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50 cursor-pointer"
                          >
                            {showAllCards ? "Deck view" : "List all"}
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={!videoReady || uploading || loadingNotes}
                          onClick={() => loadStudyPack(false)}
                          className="rounded-md bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-40 cursor-pointer"
                        >
                          {loadingNotes ? "Generating..." : `Load Flashcards (${effectiveLanguage})`}
                        </button>
                      </div>
                    </div>

                    {flashcards.length === 0 ? (
                      <div className="rounded-md border border-dashed border-zinc-200 py-10 text-center font-mono text-xs text-zinc-400">
                        click Load Flashcards to generate deck
                      </div>
                    ) : showAllCards ? (
                      <div className="custom-scroll max-h-[500px] divide-y divide-zinc-200 overflow-y-auto rounded-md border border-zinc-200">
                        {flashcards.map((card, idx) => (
                          <div key={idx} className="p-3 text-xs leading-5">
                            <p className="font-semibold text-zinc-900">
                              <span className="mr-1.5 font-mono text-zinc-400">Q{idx + 1}.</span>
                              {card.question}
                            </p>
                            <p className="mt-1 text-zinc-700">
                              <span className="mr-1.5 font-mono text-zinc-400">A:</span>
                              {card.answer}
                            </p>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="space-y-3">
                        <button
                          type="button"
                          onClick={() => setCardFlipped((f) => !f)}
                          className="flex min-h-[180px] w-full flex-col justify-between rounded-md border border-zinc-300 bg-zinc-50 p-5 text-left transition hover:border-zinc-400 cursor-pointer"
                        >
                          <div className="flex w-full items-center justify-between font-mono text-[11px] uppercase text-zinc-500">
                            <span>{cardFlipped ? "Answer" : "Question"}</span>
                            <span>
                              {cardIndex + 1} / {flashcards.length}
                            </span>
                          </div>
                          <p className="my-4 text-sm font-medium leading-6 text-zinc-900">
                            {cardFlipped ? currentCard?.answer : currentCard?.question}
                          </p>
                          <span className="font-mono text-[11px] text-zinc-400">
                            click card to flip
                          </span>
                        </button>

                        <div className="flex items-center justify-between">
                          <button
                            type="button"
                            disabled={cardIndex === 0}
                            onClick={() => {
                              setCardIndex((i) => Math.max(0, i - 1));
                              setCardFlipped(false);
                            }}
                            className="rounded-md border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-40 cursor-pointer"
                          >
                            Prev
                          </button>
                          <button
                            type="button"
                            onClick={() => setCardFlipped((f) => !f)}
                            className="rounded-md border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50 cursor-pointer"
                          >
                            {cardFlipped ? "Show Question" : "Show Answer"}
                          </button>
                          <button
                            type="button"
                            disabled={cardIndex >= flashcards.length - 1}
                            onClick={() => {
                              setCardIndex((i) => Math.min(flashcards.length - 1, i + 1));
                              setCardFlipped(false);
                            }}
                            className="rounded-md border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-40 cursor-pointer"
                          >
                            Next
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* Exam Prep Tab */}
                {activeTab === "exam" && (
                  <div className="space-y-4">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs text-zinc-500">
                        {examQuestions.length > 0
                          ? `${examQuestions.length} questions · ${notesLang || effectiveLanguage}`
                          : "practice exam questions"}
                      </span>
                      <button
                        type="button"
                        disabled={!videoReady || uploading || loadingNotes}
                        onClick={() => loadStudyPack(false)}
                        className="rounded-md bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-40 cursor-pointer"
                      >
                        {loadingNotes ? "Generating..." : `Load Questions (${effectiveLanguage})`}
                      </button>
                    </div>

                    {examQuestions.length === 0 ? (
                      <div className="rounded-md border border-dashed border-zinc-200 py-10 text-center font-mono text-xs text-zinc-400">
                        click Load Questions to generate practice exam
                      </div>
                    ) : (
                      <div className="custom-scroll max-h-[520px] divide-y divide-zinc-200 overflow-y-auto rounded-md border border-zinc-200">
                        {examQuestions.map((item, idx) => {
                          const isShown = Boolean(revealedExams[idx]);
                          return (
                            <div key={idx} className="p-3.5 text-xs leading-5">
                              <div className="flex items-start justify-between gap-3">
                                <p className="font-medium text-zinc-900">
                                  <span className="mr-1.5 font-mono text-zinc-400">
                                    {idx + 1}.
                                  </span>
                                  {item.question}
                                </p>
                                {item.answer && (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setRevealedExams((prev) => ({
                                        ...prev,
                                        [idx]: !prev[idx],
                                      }))
                                    }
                                    className="shrink-0 rounded border border-zinc-300 bg-white px-2 py-0.5 font-mono text-[11px] text-zinc-700 hover:bg-zinc-50 cursor-pointer"
                                  >
                                    {isShown ? "hide" : "answer"}
                                  </button>
                                )}
                              </div>
                              {isShown && item.answer && (
                                <div className="mt-2 rounded border border-zinc-200 bg-zinc-50 p-2.5 text-zinc-700">
                                  {item.answer}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </section>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
