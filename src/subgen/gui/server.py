from __future__ import annotations

import json
import mimetypes
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from subgen.asr.reinforce import find_repair_windows, reinforce_audio_windows, reinforce_text_polish
from subgen.asr.remote_gpu import check_remote_gpu
from subgen.config import SubgenConfig
from subgen.export.metadata import ReleaseMetadata
from subgen.export.mux import mux_softsub
from subgen.lyrics.online import (
    compare_lyrics,
    map_lyrics_to_existing_timings,
    parse_lrc,
    search_lrclib,
)
from subgen.media.ingest import extract_wav
from subgen.media.waveform import compute_waveform_peaks
from subgen.pipeline import cues_from_dicts, export_cues, run_pipeline
from subgen.post.qa import build_qa_report
from subgen.translate.translator import translate_cues
from subgen.utils.cache import (
    StageCache,
    clean_all_cache,
    clean_job_cache,
    clean_models_and_pip,
    list_cached_jobs,
)
from subgen.utils.hardware import detect_hardware
from subgen.utils.paths import (
    CACHE_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    configure_portable_env,
    from_portable_rel,
    load_secrets,
    mask_secrets,
    resolve_portable_media_path,
    save_secrets,
    storage_summary,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus"}
EXPLICIT_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
}


class _TaskManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_job: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "progress": 0,
            "message": "Ready",
            "error": None,
            "result": None,
            "logs": [],
        }
        self.translation: dict[str, Any] = {}
        self.installer: dict[str, Any] = {
            "running": False,
            "target": "",
            "returncode": None,
            "logs": [],
        }

    def start_pipeline_job(self, payload: dict[str, Any]) -> bool:
        with self._lock:
            if self.active_job["running"]:
                return False
            self.active_job = {
                "running": True,
                "stage": "starting",
                "progress": 2,
                "message": "Starting pipeline...",
                "error": None,
                "result": None,
                "logs": [f"[{time.strftime('%H:%M:%S')}] Job started"],
            }

        def _worker() -> None:
            def _progress(stage: str, pct: int, msg: str) -> None:
                with self._lock:
                    self.active_job["stage"] = stage
                    self.active_job["progress"] = max(pct, self.active_job["progress"])
                    self.active_job["message"] = msg
                    self.active_job["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")

            try:
                mode = str(payload.get("mode", "speech"))
                overrides = {
                    "model_size": payload.get("model_size"),
                    "language": payload.get("language"),
                    "task": payload.get("task") or "transcribe",
                    "speed_profile": payload.get("speed_profile"),
                    "asr_backend": payload.get("asr_backend"),
                    "compute_type": payload.get("compute_type"),
                    "beam_size": int(payload["beam_size"]) if payload.get("beam_size") else None,
                    "word_timestamps": (
                        bool(payload["word_timestamps"])
                        if "word_timestamps" in payload and payload["word_timestamps"] is not None
                        else None
                    ),
                    "vocal_chunking": (
                        bool(payload["vocal_chunking"])
                        if "vocal_chunking" in payload and payload["vocal_chunking"] is not None
                        else None
                    ),
                    "separator": payload.get("separator"),
                    "use_vad": payload.get("use_vad"),
                    "max_cpl": int(payload["max_cpl"]) if payload.get("max_cpl") else None,
                    "max_cps": float(payload["max_cps"]) if payload.get("max_cps") else None,
                    "initial_prompt": (payload.get("initial_prompt") or "").strip() or None,
                    "formats": payload.get("formats") or ["srt", "vtt", "json"],
                    "cache_dir": str(CACHE_DIR),
                }
                cfg = SubgenConfig.from_preset(mode, overrides=overrides)
                in_path = Path(str(payload["input_path"]))
                out_dir = Path(str(payload.get("out_dir") or OUTPUT_DIR))
                lyrics_path = Path(str(payload["lyrics_path"])) if payload.get("lyrics_path") else None
                meta = ReleaseMetadata.from_dict(payload.get("metadata"))
                result = run_pipeline(
                    input_path=in_path,
                    cfg=cfg,
                    out_dir=out_dir,
                    lyrics_path=lyrics_path,
                    metadata=meta,
                    force=bool(payload.get("force", False)),
                    progress_cb=_progress,
                )
                with self._lock:
                    self.active_job["running"] = False
                    self.active_job["progress"] = 100
                    self.active_job["stage"] = "done"
                    self.active_job["result"] = result
            except Exception as exc:
                with self._lock:
                    self.active_job["running"] = False
                    self.active_job["stage"] = "error"
                    self.active_job["error"] = str(exc)
                    self.active_job["message"] = f"Failed: {exc}"
                    self.active_job["logs"].append(f"[{time.strftime('%H:%M:%S')}] ERROR: {exc}")

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def start_translation(self, options: dict[str, Any]) -> str | None:
        """Keep translation separate from ASR. Only the editor can apply a completed result."""
        with self._lock:
            if self.translation.get("status") in ("running", "cancelling"):
                return None
            job = {
                "id": uuid.uuid4().hex, "status": "running", "batch": 0, "batches": 0,
                "message": "Starting translation…",
            }
            self.translation = job

        def progress(batch: int, batches: int) -> None:
            with self._lock:
                if job["status"] == "cancelling":
                    raise InterruptedError("Translation cancelled.")
                job.update(batch=batch, batches=batches, message=f"Translating batch {batch}/{batches}…")

        def run() -> None:
            try:
                result = translate_cues(**options, progress_cb=progress)
            except Exception as exc:
                with self._lock:
                    if job["status"] == "cancelling":
                        job.update(status="cancelled", message="Translation cancelled.")
                    else:
                        job.update(status="error", message=str(exc))
                return
            with self._lock:
                if job["status"] == "cancelling":
                    job.update(status="cancelled", message="Translation cancelled.")
                else:
                    job.update(status="done", result=result, message=result["message"])

        threading.Thread(target=run, daemon=True).start()
        return job["id"]

    def translation_snapshot(self, task_id: str, cancel: bool = False) -> dict[str, Any] | None:
        with self._lock:
            if self.translation.get("id") != task_id:
                return None
            if cancel and self.translation["status"] == "running":
                self.translation.update(status="cancelling", message="Cancelling after the current request…")
            return dict(self.translation)

    def start_install(self, extra: str) -> bool:
        allowed = {"asr", "mdx", "music", "vad", "align", "dev"}
        if extra not in allowed:
            raise ValueError(f"Unsupported backend extra: {extra}")
        with self._lock:
            if self.installer["running"]:
                return False
            self.installer = {
                "running": True,
                "target": extra,
                "returncode": None,
                "logs": [f"Installing [{extra}] into portable runtime: {sys.executable}"],
            }

        def _worker() -> None:
            configure_portable_env()
            cmd = [sys.executable, "-m", "pip", "install", "-e", f"{PROJECT_ROOT}[{extra}]"]
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    with self._lock:
                        self.installer["logs"].append(line.rstrip())
                        if len(self.installer["logs"]) > 200:
                            self.installer["logs"] = self.installer["logs"][-200:]
                rc = proc.wait()
                with self._lock:
                    self.installer["returncode"] = rc
                    self.installer["running"] = False
            except Exception as exc:
                with self._lock:
                    self.installer["logs"].append(f"ERROR: {exc}")
                    self.installer["returncode"] = 1
                    self.installer["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def job_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.active_job)

    def install_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.installer)


TASKS = _TaskManager()


def _browse_local_file(kind: str = "media") -> str:
    """Open a native OS file picker dialog in a short-lived Python subprocess."""
    if kind == "dir":
        code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "p = filedialog.askdirectory(title='Select Folder'); print(p or '')"
        )
    elif kind == "lyrics":
        code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "p = filedialog.askopenfilename(title='Select Lyrics File', "
            "filetypes=[('Lyrics/Text', '*.txt *.lrc *.srt'), ('All', '*.*')]); print(p or '')"
        )
    else:
        code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "p = filedialog.askopenfilename(title='Select Video or Audio File', "
            "filetypes=[('Media', '*.mp4 *.mkv *.mov *.webm *.avi *.mp3 *.wav *.flac *.m4a *.ogg'), ('All', '*.*')]); "
            "print(p or '')"
        )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    return res.stdout.strip()


def _scan_nearby_media() -> list[dict[str, Any]]:
    roots = [PROJECT_ROOT.parent, OUTPUT_DIR]
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        try:
            for p in sorted(root.iterdir()):
                if p.is_file() and p.suffix.lower() in MEDIA_EXTS:
                    key = str(p.resolve())
                    if key not in seen:
                        seen.add(key)
                        found.append(
                            {
                                "name": p.name,
                                "path": key,
                                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                            }
                        )
        except OSError:
            pass
    return found[:40]


class SubgenHandler(BaseHTTPRequestHandler):
    server_version = "SubgenStudio/0.2"

    def log_message(self, format: str, *args: Any) -> None:
        return  # keep console clean

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        body = self.rfile.read(length).decode("utf-8")
        return json.loads(body) if body else {}

    def _resolve_job_audio(self, body: dict[str, Any]) -> Path:
        job_id = str(body.get("job_id") or "")
        if job_id:
            cache = StageCache(CACHE_DIR, job_id)
            if cache.exists("sep_meta.json"):
                try:
                    meta = cache.read_json("sep_meta.json")
                    vp = from_portable_rel(str(meta.get("vocals_path", "")), cache.dir)
                    if vp.exists():
                        return vp
                except Exception:
                    pass
            if cache.exists("audio_16k.wav"):
                return cache.path("audio_16k.wav")
        src_str = str(body.get("source_path") or "")
        src = resolve_portable_media_path(src_str) if src_str else Path("")
        if src_str and src.exists():
            tmp_cache = StageCache(CACHE_DIR, "adhoc_reinforce")
            dst = tmp_cache.path("audio_16k.wav")
            return extract_wav(src, dst, sample_rate=16000, channels=1)
        raise FileNotFoundError("No cached audio WAV or source media file found for reinforcement.")

    def _serve_static(self, rel: str) -> None:
        clean = "index.html" if rel in ("", "/") else rel.lstrip("/")
        target = (STATIC_DIR / clean).resolve()
        if not target.exists() or not target.is_file() or STATIC_DIR.resolve() not in target.parents:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        raw = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _stream_media(
        self,
        path_str: str,
        job_id: str = "",
        audio_fallback: bool = False,
        head_only: bool = False,
    ) -> None:
        p: Path | None = None
        if not audio_fallback and path_str:
            cand = resolve_portable_media_path(path_str)
            if cand.exists() and cand.is_file():
                p = cand
        if p is None and job_id:
            wav_cand = StageCache(CACHE_DIR, job_id).path("audio_16k.wav")
            if wav_cand.exists() and wav_cand.is_file():
                p = wav_cand
        if p is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Media file not found")
            return

        file_size = p.stat().st_size
        ctype = EXPLICIT_MIME.get(p.suffix.lower()) or mimetypes.guess_type(str(p))[0] or "application/octet-stream"

        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header and range_header.startswith("bytes="):
            spec = range_header.replace("bytes=", "").split(",")[0]
            s_part, _, e_part = spec.partition("-")
            if s_part:
                start = int(s_part)
            if e_part:
                end = min(file_size - 1, int(e_part))
            if start >= file_size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()
        if head_only:
            return

        with p.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    break
                remaining -= len(chunk)

    def do_HEAD(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/media":
            qs = urllib.parse.parse_qs(parsed.query)
            self._stream_media(
                (qs.get("path") or [""])[0],
                job_id=(qs.get("job_id") or [""])[0],
                audio_fallback=(qs.get("audio_fallback") or ["0"])[0] == "1",
                head_only=True,
            )
            return
        self.send_response(HTTPStatus.OK)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/api/status":
                self._send_json(
                    {
                        "hardware": detect_hardware().to_dict(),
                        "secrets": mask_secrets(load_secrets()),
                        "default_output_dir": str(OUTPUT_DIR),
                        "nearby_media": _scan_nearby_media(),
                        "cached_jobs": list_cached_jobs(CACHE_DIR),
                    }
                )
            elif path == "/api/translate/status":
                job = TASKS.translation_snapshot((qs.get("id") or [""])[0])
                self._send_json(job or {"error": "Translation task not found."}, status=200 if job else 404)
            elif path == "/api/job-status":
                self._send_json(TASKS.job_snapshot())
            elif path == "/api/install-status":
                self._send_json(TASKS.install_snapshot())
            elif path == "/api/storage":
                self._send_json(
                    {
                        "storage": storage_summary(),
                        "cached_jobs": list_cached_jobs(CACHE_DIR),
                        "secrets": mask_secrets(load_secrets()),
                    }
                )
            elif path == "/api/secrets":
                self._send_json(mask_secrets(load_secrets()))
            elif path == "/api/job/load":
                job_id = (qs.get("job_id") or [""])[0]
                cache = StageCache(CACHE_DIR, job_id)
                info = cache.read_json("media_info.json") if cache.exists("media_info.json") else {}
                if info.get("path"):
                    healed = resolve_portable_media_path(str(info["path"]))
                    if healed.exists():
                        info["path"] = str(healed)
                cues = []
                if cache.exists("edited_cues.json"):
                    cues = cache.read_json("edited_cues.json")
                elif cache.exists("transcript_raw.json"):
                    raw = cache.read_json("transcript_raw.json")
                    cues = [
                        {
                            "index": i + 1,
                            "start": s["start"],
                            "end": s["end"],
                            "text": s["text"],
                            "words": s.get("words", []),
                        }
                        for i, s in enumerate(raw.get("segments", []))
                    ]
                qa = cache.read_json("qa_report.json") if cache.exists("qa_report.json") else {}
                language = cache.read_json("cue_language.json") if cache.exists("cue_language.json") else "auto"
                self._send_json({"job_id": job_id, "media_info": info, "cues": cues, "qa": qa, "language": language})
            elif path == "/api/media":
                media_path = (qs.get("path") or [""])[0]
                job_id = (qs.get("job_id") or [""])[0]
                audio_fallback = (qs.get("audio_fallback") or ["0"])[0] == "1"
                self._stream_media(media_path, job_id=job_id, audio_fallback=audio_fallback)
            elif path == "/api/waveform":
                media_path = (qs.get("path") or [""])[0]
                job_id = (qs.get("job_id") or [""])[0]
                bins = int((qs.get("bins") or ["1200"])[0])
                audio_wav = self._resolve_job_audio({"job_id": job_id, "source_path": media_path})
                self._send_json(compute_waveform_peaks(audio_wav, bins=bins))
            elif path == "/api/guide":
                doc = (qs.get("doc") or ["guide"])[0]
                target = PROJECT_ROOT / ("SETUP_CLOUD_AND_COLAB.md" if doc == "cloud" else "GUIDE.md")
                text = target.read_text(encoding="utf-8") if target.exists() else "Guide not found."
                self._send_json({"markdown": text})
            else:
                self._serve_static(path)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json()

            if path == "/api/browse":
                chosen = _browse_local_file(str(body.get("kind", "media")))
                self._send_json({"path": chosen})

            elif path == "/api/run":
                started = TASKS.start_pipeline_job(body)
                if not started:
                    self._send_json({"error": "Another job is already running."}, status=409)
                    return
                self._send_json({"started": True})

            elif path == "/api/install-backend":
                started = TASKS.start_install(str(body.get("extra", "asr")))
                if not started:
                    self._send_json({"error": "An installation is already running."}, status=409)
                    return
                self._send_json({"started": True})

            elif path == "/api/lyrics/search":
                results = search_lrclib(
                    query=str(body.get("query", "")),
                    track_name=str(body.get("track_name", "")),
                    artist_name=str(body.get("artist_name", "")),
                )
                self._send_json({"results": results})

            elif path == "/api/lyrics/compare":
                diff = compare_lyrics(body.get("cues") or [], str(body.get("reference_text", "")))
                self._send_json(diff)

            elif path == "/api/lyrics/parse-lrc":
                cues = parse_lrc(
                    str(body.get("lrc_text", "")),
                    total_duration_s=body.get("duration_s"),
                )
                self._send_json({"cues": [c.__dict__ for c in cues]})

            elif path == "/api/lyrics/map-timings":
                mapped = map_lyrics_to_existing_timings(
                    body.get("cues") or [],
                    str(body.get("reference_text", "")),
                )
                self._send_json({"cues": mapped})

            elif path == "/api/cues/qa":
                cfg = SubgenConfig.from_preset(str(body.get("mode", "speech")))
                cues = cues_from_dicts(body.get("cues") or [])
                qa = build_qa_report(cues, [], cfg)
                self._send_json({"qa": qa})

            elif path == "/api/cues/save":
                job_id = str(body.get("job_id") or "")
                cues = body.get("cues") or []
                if job_id:
                    cache = StageCache(CACHE_DIR, job_id)
                    cache.write_json("edited_cues.json", cues)
                self._send_json({"saved": True, "count": len(cues)})

            elif path == "/api/export":
                cues = cues_from_dicts(body.get("cues") or [])
                if not cues:
                    self._send_json({"error": "No subtitle cues to export."}, status=400)
                    return
                meta = ReleaseMetadata.from_dict(body.get("metadata"))
                out_dir = Path(str(body.get("out_dir") or OUTPUT_DIR))
                stem = str(body.get("stem") or meta.title or "subtitles").strip() or "subtitles"
                formats = body.get("formats") or ["srt", "vtt", "ass", "lrc", "json"]
                cfg = SubgenConfig.from_preset(str(body.get("mode", "speech")))
                qa = build_qa_report(cues, [], cfg)
                written = export_cues(cues, out_dir, stem, formats, qa=qa, metadata=meta)
                outputs = [str(p) for p in written]

                job_id = str(body.get("job_id") or "")
                if job_id:
                    cache = StageCache(CACHE_DIR, job_id)
                    cache.write_json("edited_cues.json", [c.__dict__ for c in cues])
                    cache.write_json("release_metadata.json", meta.to_dict())

                mux_container = str(body.get("mux_container") or "none").lower()
                source_path = str(body.get("source_path") or "")
                if mux_container in ("mkv", "mp4") and source_path and Path(source_path).exists():
                    preferred_sub = next(
                        (p for p in written if p.suffix.lower() in (".ass", ".srt") and (mux_container == "mkv" or p.suffix.lower() == ".srt")),
                        written[0],
                    )
                    mux_out = out_dir / f"{stem}_subtitled.{mux_container}"
                    mux_softsub(Path(source_path), preferred_sub, mux_out, metadata=meta)
                    outputs.append(str(mux_out))

                self._send_json({"outputs": outputs, "qa": qa})

            elif path == "/api/secrets":
                updated = save_secrets(body)
                self._send_json(mask_secrets(updated))

            elif path == "/api/remote-gpu/test":
                url = str(body.get("remote_gpu_url") or "") or None
                tok = body.get("remote_gpu_token")
                if tok == "__KEEP__":
                    tok = None
                info = check_remote_gpu(url=url, token=tok)
                self._send_json({"ok": True, "worker": info})

            elif path == "/api/reinforce/inspect":
                audio_wav = self._resolve_job_audio(body)
                windows = find_repair_windows(
                    audio_wav,
                    body.get("cues") or [],
                    qa=body.get("qa"),
                    min_gap_s=float(body.get("min_gap_s") or 8.0),
                )
                self._send_json({"windows": windows, "count": len(windows)})

            elif path == "/api/reinforce/audio":
                audio_wav = self._resolve_job_audio(body)
                res = reinforce_audio_windows(
                    audio_wav=audio_wav,
                    cues=body.get("cues") or [],
                    provider=str(body.get("provider") or "gemini"),
                    model_size=body.get("model_size"),
                    mode=str(body.get("mode") or "music"),
                    language=str(body.get("language") or "auto"),
                    qa=body.get("qa"),
                    reference_lyrics=str(body.get("reference_lyrics") or ""),
                    windows=body.get("windows"),
                )
                self._send_json(res)

            elif path == "/api/reinforce/text":
                res = reinforce_text_polish(
                    cues=body.get("cues") or [],
                    provider=str(body.get("provider") or "gemini"),
                    reference_lyrics=str(body.get("reference_lyrics") or ""),
                    title=str(body.get("title") or ""),
                    artist=str(body.get("artist") or ""),
                    language=str(body.get("language") or "auto"),
                )
                self._send_json(res)

            elif path == "/api/translate/test":
                provider = str(body.get("provider") or "gemini")
                sample = translate_cues(
                    [{"index": 1, "text": "今日は晴れです。"}], target_lang="id", source_lang="ja",
                    provider=provider, style="natural_subtitles", include_romanization=True,
                )
                self._send_json({"ok": True, "provider": provider, "sample": sample["cues"][0]})

            elif path == "/api/translate/cancel":
                job = TASKS.translation_snapshot(str(body.get("id") or ""), cancel=True)
                self._send_json(job or {"error": "Translation task not found."}, status=200 if job else 404)

            elif path == "/api/translate":
                if not body.get("cues"):
                    self._send_json({"error": "No cues to translate."}, status=400)
                    return
                options = dict(
                    cues=body.get("cues") or [],
                    target_lang=str(body.get("target_lang") or "en"),
                    provider=str(body.get("provider") or "gemini"),
                    source_lang=str(body.get("source_lang") or "auto"),
                    style=str(body.get("style") or "song_lyrics"),
                    include_romanization=bool(body.get("include_romanization", False)),
                    title=str(body.get("title") or ""),
                    artist=str(body.get("artist") or ""),
                    model_override=str(body.get("model_override") or ""),
                )
                if body.get("async", True):
                    task_id = TASKS.start_translation(options)
                    if task_id:
                        self._send_json({"id": task_id}, status=202)
                    else:
                        self._send_json({"error": "Another translation is running."}, status=409)
                else:
                    res = translate_cues(**options)
                    if body.get("job_id"):
                        StageCache(CACHE_DIR, str(body["job_id"])).write_json("edited_cues.json", res["cues"])
                    self._send_json(res)

            elif path == "/api/cache/clean":
                action = str(body.get("action", "all_cache"))
                if action == "job":
                    res = clean_job_cache(
                        str(body["job_id"]),
                        cache_root=CACHE_DIR,
                        audio_only=bool(body.get("audio_only", False)),
                    )
                elif action == "audio_only":
                    res = clean_all_cache(cache_root=CACHE_DIR, audio_only=True)
                elif action == "all_cache":
                    res = clean_all_cache(cache_root=CACHE_DIR, audio_only=False)
                elif action == "models":
                    res = clean_models_and_pip(include_models=True, include_pip_cache=True)
                else:
                    self._send_json({"error": f"Unknown clean action: {action}"}, status=400)
                    return
                self._send_json(
                    {
                        "cleaned": res,
                        "storage": storage_summary(),
                        "cached_jobs": list_cached_jobs(CACHE_DIR),
                    }
                )
            else:
                self._send_json({"error": "Not found"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def _open_url_safely(url: str) -> None:
    import os

    if os.name == "nt":
        try:
            os.startfile(url)  # type: ignore[attr-defined]
            return
        except Exception:
            pass
    try:
        webbrowser.open(url)
    except Exception:
        pass


def launch_gui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    configure_portable_env()
    server: ThreadingHTTPServer | None = None
    bound_port = port
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer((host, candidate), SubgenHandler)
            bound_port = candidate
            break
        except OSError:
            continue
    if server is None:
        server = ThreadingHTTPServer((host, 0), SubgenHandler)
        bound_port = int(server.server_address[1])

    url = f"http://{host}:{bound_port}/"
    print(f"Subgen Studio running at {url}", flush=True)
    print(f"Portable runtime folder: {PROJECT_ROOT / '_runtime'}", flush=True)
    print("Keep this window open while using the browser UI. Press Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: _open_url_safely(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Subgen Studio...")
    finally:
        server.server_close()
