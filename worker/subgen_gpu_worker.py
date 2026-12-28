"""Self-contained Remote GPU Worker for Subgen Studio (Colab / Kaggle / RunPod).

Uses async job submission (POST /jobs + GET /jobs/{id}) so long vocal separation,
first-time model downloads, and long videos NEVER hit Cloudflare's 100s HTTP 524 timeout!
Defaults to fast 66MB UVR-MDX-NET-Inst_HQ_3.onnx (~10s on T4 GPU) with model caching
and live elapsed-time heartbeats.

Usage:
    SUBGEN_WORKER_TOKEN=mysecret uvicorn subgen_gpu_worker:app --host 0.0.0.0 --port 8899
"""
from __future__ import annotations

import ctypes
import glob
import importlib.util
import os
import shutil
import site
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile


def _preload_nvidia_cuda_libs() -> tuple[list[str], list[str]]:
    """Fix `libcublas.so.12 / libcudnn not found` on Google Colab / Kaggle / RunPod.

    1. Discovers `site-packages/nvidia/*/lib`, `torch/lib`, and `/usr/local/cuda*/lib64`.
    2. Registers them in `/etc/ld.so.conf.d/subgen-cuda.conf` + runs `ldconfig` (instant glibc cache fix!).
    3. Preloads libcublas/libcudnn with RTLD_GLOBAL as an extra safeguard.
    """
    loaded: list[str] = []
    failed: list[str] = []
    lib_dirs: list[str] = []
    roots = list(site.getsitepackages())
    try:
        user_sp = site.getusersitepackages()
        if user_sp:
            roots.append(user_sp)
    except Exception:
        pass

    for root in roots:
        for pat in ("nvidia/*/lib", "torch/lib"):
            for d in glob.glob(os.path.join(root, pat)):
                if os.path.isdir(d) and d not in lib_dirs:
                    lib_dirs.append(d)
    for sys_cuda in ("/usr/local/cuda/lib64", "/usr/local/cuda-12/lib64", "/usr/local/cuda-12.4/lib64", "/usr/local/cuda-12.2/lib64"):
        if os.path.isdir(sys_cuda) and sys_cuda not in lib_dirs:
            lib_dirs.append(sys_cuda)

    if lib_dirs:
        cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur_ld] if cur_ld else []))
        # Register with Linux system linker cache (works immediately on Colab/Kaggle/RunPod as root!)
        try:
            conf_path = Path("/etc/ld.so.conf.d/subgen-cuda.conf")
            if conf_path.parent.exists():
                conf_path.write_text("\n".join(lib_dirs) + "\n", encoding="utf-8")
                subprocess.run(["ldconfig"], check=False, capture_output=True)
        except Exception:
            pass

    for name_pat in (
        "libnvJitLink.so*",
        "libcudart.so.12*",
        "libcublasLt.so.12*",
        "libcublas.so.12*",
        "libcudnn_ops.so.9*",
        "libcudnn_cnn.so.9*",
        "libcudnn.so.9*",
        "libcudnn.so.8*",
    ):
        for d in lib_dirs:
            for so_path in sorted(glob.glob(os.path.join(d, name_pat))):
                base = os.path.basename(so_path)
                if base in loaded:
                    continue
                try:
                    ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                    loaded.append(base)
                except OSError as exc:
                    failed.append(f"{base}: {exc}")
    return loaded, failed


_PRELOADED_CUDA_LIBS, _FAILED_CUDA_LIBS = _preload_nvidia_cuda_libs()

app = FastAPI(title="Subgen Remote GPU Worker", version="0.5.4")

WORKER_TOKEN = os.environ.get("SUBGEN_WORKER_TOKEN", "").strip()
DEFAULT_MODEL = os.environ.get("SUBGEN_GPU_MODEL", "large-v3-turbo")
# Fast 66MB ONNX vocal separator (~8-15s on T4 GPU vs 2-5 min for 640MB BS-RoFormer)
SEP_MODEL = os.environ.get("SUBGEN_SEP_MODEL", "UVR-MDX-NET-Inst_HQ_3.onnx")
SEP_MODEL_DIR = os.environ.get("SUBGEN_SEP_MODEL_DIR", "/tmp/subgen-sep-models")

_WHISPER_CACHE: dict[str, Any] = {}
_SEP_LOCK = threading.Lock()
_SEP_MODEL_LOADED: str | None = None
_SEP_INSTANCE: Any = None

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _verify_auth(authorization: str | None = Header(default=None)) -> None:
    if not WORKER_TOKEN:
        return
    if not authorization or authorization.strip() != f"Bearer {WORKER_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


def _detect_gpu() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda": True,
                "name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
            }
    except Exception:
        pass
    return {"cuda": False, "name": "CPU", "vram_gb": 0.0}


def _to_wav_16k(src: Path, dst: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(dst)],
        check=True,
    )
    return dst


def _load_pcm16(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _get_separator(work_dir: Path, status_cb=None):
    global _SEP_INSTANCE, _SEP_MODEL_LOADED
    from audio_separator.separator import Separator

    Path(SEP_MODEL_DIR).mkdir(parents=True, exist_ok=True)
    if _SEP_INSTANCE is None or _SEP_MODEL_LOADED != SEP_MODEL:
        if status_cb:
            status_cb("loading_separator", 18, f"Loading/downloading vocal separator '{SEP_MODEL}' (~66 MB)...")
        sep = Separator(
            model_file_dir=SEP_MODEL_DIR,
            output_dir=str(work_dir),
            output_format="WAV",
            output_single_stem="Vocals",
            mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.25, "batch_size": 4, "enable_denoise": False},
        )
        sep.load_model(model_filename=SEP_MODEL)
        _SEP_INSTANCE = sep
        _SEP_MODEL_LOADED = SEP_MODEL
    else:
        _SEP_INSTANCE.output_dir = str(work_dir)
    return _SEP_INSTANCE


def _separate_on_gpu(src_audio: Path, work_dir: Path, status_cb=None) -> Path:
    if importlib.util.find_spec("audio_separator") is not None:
        stop_evt = threading.Event()
        t0 = time.monotonic()

        def _heartbeat() -> None:
            while not stop_evt.wait(4.0):
                elapsed = int(time.monotonic() - t0)
                if status_cb:
                    status_cb("separating", min(44, 24 + elapsed // 4), f"Separating vocals ({SEP_MODEL}, {elapsed}s elapsed)...")

        hb = threading.Thread(target=_heartbeat, daemon=True)
        hb.start()
        try:
            with _SEP_LOCK:
                sep = _get_separator(work_dir, status_cb=status_cb)
                if status_cb:
                    status_cb("separating", 26, f"Separating vocals with {SEP_MODEL} on GPU...")
                outputs = sep.separate(str(src_audio))
        finally:
            stop_evt.set()

        for item in outputs:
            p = Path(item)
            if not p.is_absolute():
                p = work_dir / p
            if p.exists():
                elapsed = time.monotonic() - t0
                if status_cb:
                    status_cb("separating", 46, f"Vocal separation done in {elapsed:.1f}s!")
                return _to_wav_16k(p, work_dir / "vocals_16k.wav")

    if importlib.util.find_spec("demucs") is not None:
        if status_cb:
            status_cb("separating", 26, "Separating vocals with Demucs on GPU...")
        subprocess.run(
            ["python3", "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-o", str(work_dir), str(src_audio)],
            check=True,
        )
        v = work_dir / "htdemucs" / src_audio.stem / "vocals.wav"
        if v.exists():
            return _to_wav_16k(v, work_dir / "vocals_16k.wav")

    return _to_wav_16k(src_audio, work_dir / "raw_16k.wav")


def _get_whisper(model_size: str, force_cpu: bool = False):
    _preload_nvidia_cuda_libs()
    from faster_whisper import WhisperModel

    gpu = _detect_gpu()
    device = "cpu" if force_cpu else ("cuda" if gpu["cuda"] else "cpu")
    compute = "float16" if device == "cuda" else "int8"
    key = f"{model_size}:{device}:{compute}"
    if key not in _WHISPER_CACHE:
        try:
            _WHISPER_CACHE[key] = WhisperModel(model_size, device=device, compute_type=compute)
        except Exception as exc:
            if device == "cuda" and ("libcublas" in str(exc) or "libcudnn" in str(exc) or "CUDA" in str(exc)):
                return _get_whisper(model_size, force_cpu=True)
            raise
    return _WHISPER_CACHE[key]


def _decode_with_model(
    model,
    audio_arr: np.ndarray,
    lang: str | None,
    task: str,
    beam_size: int,
    is_music: bool,
    word_timestamps: bool,
    initial_prompt: str,
    upd_fn,
) -> tuple[list[dict[str, Any]], Any]:
    use_vad = not is_music
    segs_iter, info = model.transcribe(
        audio_arr,
        language=lang,
        task="translate" if task == "translate" else "transcribe",
        beam_size=max(1, int(beam_size)),
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        repetition_penalty=1.12,
        compression_ratio_threshold=2.2,
        no_speech_threshold=0.95 if is_music else 0.6,
        log_prob_threshold=-1.5 if is_music else -1.0,
        initial_prompt=initial_prompt.strip() or None,
        word_timestamps=word_timestamps,
        vad_filter=use_vad,
        condition_on_previous_text=False,
    )
    total_dur = max(1.0, float(info.duration or (len(audio_arr) / 16000.0)))
    segments: list[dict[str, Any]] = []
    for seg in segs_iter:
        words = [
            {
                "word": w.word,
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "prob": round(float(w.probability), 3),
            }
            for w in (seg.words or [])
        ]
        segments.append(
            {
                "id": int(seg.id),
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg.text.strip(),
                "avg_logprob": round(float(seg.avg_logprob), 3),
                "no_speech_prob": round(float(seg.no_speech_prob), 3),
                "compression_ratio": round(float(seg.compression_ratio), 3),
                "words": words,
            }
        )
        frac = min(1.0, float(seg.end) / total_dur)
        upd_fn("transcribing", 62 + int(frac * 34), f"Decoding {seg.end:.0f}s / {total_dur:.0f}s ({len(segments)} segments)...")
    return segments, info


def _run_gpu_pipeline(
    raw_bytes: bytes,
    filename: str,
    mode: str,
    model_size: str,
    language: str,
    task: str,
    separate_vocals: bool,
    beam_size: int,
    word_timestamps: bool,
    initial_prompt: str,
    status_cb=None,
) -> dict[str, Any]:
    def _upd(stage: str, pct: int, msg: str) -> None:
        if status_cb:
            status_cb(stage, pct, msg)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        in_path = work / (filename or "upload.mp3")
        in_path.write_bytes(raw_bytes)

        if separate_vocals:
            wav_16k = _separate_on_gpu(in_path, work, status_cb=_upd)
        else:
            _upd("extracting", 35, "Converting uploaded audio to 16kHz WAV (skipping separation)...")
            wav_16k = _to_wav_16k(in_path, work / "raw_16k.wav")

        audio_arr = _load_pcm16(wav_16k)
        use_model = model_size or DEFAULT_MODEL
        _upd("loading_whisper", 50, f"Loading Whisper '{use_model}' on GPU...")
        model = _get_whisper(use_model)

        lang = None if language in ("auto", "", None) else language
        is_music = mode == "music"
        _upd("transcribing", 62, f"Transcribing on GPU ({use_model}, lang={language}, beam={beam_size})...")

        try:
            segments, info = _decode_with_model(
                model, audio_arr, lang, task, beam_size, is_music, word_timestamps, initial_prompt, _upd
            )
        except Exception as exc:
            if "libcublas" in str(exc) or "libcudnn" in str(exc) or "CUDA" in str(exc):
                _upd("transcribing", 58, f"CUDA lib missing ({exc}) — falling back to Colab CPU int8 seamlessly...")
                cpu_model = _get_whisper(use_model, force_cpu=True)
                segments, info = _decode_with_model(
                    cpu_model, audio_arr, lang, task, beam_size, is_music, word_timestamps, initial_prompt, _upd
                )
            else:
                raise

        return {
            "language": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "duration": round(float(info.duration), 3),
            "model_size": f"remote_gpu:{use_model}",
            "separated_on_gpu": separate_vocals,
            "segments": segments,
        }


@app.get("/health", dependencies=[Depends(_verify_auth)])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.5.4",
        "async_jobs": True,
        "cuda_libs_preloaded": len(_PRELOADED_CUDA_LIBS),
        "cuda_libs_loaded": _PRELOADED_CUDA_LIBS,
        "cuda_libs_failed": _FAILED_CUDA_LIBS[:5],
        "gpu": _detect_gpu(),
        "engines": {
            "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
            "audio_separator": importlib.util.find_spec("audio_separator") is not None,
            "demucs": importlib.util.find_spec("demucs") is not None,
        },
        "default_model": DEFAULT_MODEL,
        "separator_model": SEP_MODEL,
    }


@app.post("/jobs", dependencies=[Depends(_verify_auth)])
async def submit_job(
    file: UploadFile = File(...),
    mode: str = Form("music"),
    model_size: str = Form(DEFAULT_MODEL),
    language: str = Form("auto"),
    task: str = Form("transcribe"),
    separate_vocals: str = Form("true"),
    beam_size: int = Form(5),
    word_timestamps: str = Form("true"),
    initial_prompt: str = Form(""),
) -> dict[str, Any]:
    """Async job submission — returns immediately (<2s) so Cloudflare never fires HTTP 524!"""
    raw_bytes = await file.read()
    filename = file.filename or "upload.mp3"
    job_id = uuid.uuid4().hex[:12]

    with _JOBS_LOCK:
        if len(_JOBS) > 20:
            oldest = sorted(_JOBS.items(), key=lambda kv: kv[1].get("created_at", 0))[:-20]
            for k, _ in oldest:
                _JOBS.pop(k, None)
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 5,
            "message": "Queued on Remote GPU...",
            "result": None,
            "error": None,
            "created_at": time.time(),
        }

    def _set_status(stage: str, pct: int, msg: str) -> None:
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id]["status"] = "running"
                _JOBS[job_id]["stage"] = stage
                _JOBS[job_id]["progress"] = pct
                _JOBS[job_id]["message"] = msg

    def _worker() -> None:
        try:
            res = _run_gpu_pipeline(
                raw_bytes=raw_bytes,
                filename=filename,
                mode=mode,
                model_size=model_size,
                language=language,
                task=task,
                separate_vocals=separate_vocals.lower() in ("true", "1", "yes"),
                beam_size=beam_size,
                word_timestamps=word_timestamps.lower() in ("true", "1", "yes"),
                initial_prompt=initial_prompt,
                status_cb=_set_status,
            )
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "done"
                _JOBS[job_id]["stage"] = "done"
                _JOBS[job_id]["progress"] = 100
                _JOBS[job_id]["message"] = f"Completed: {len(res.get('segments', []))} segments."
                _JOBS[job_id]["result"] = res
        except Exception as exc:
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "error"
                _JOBS[job_id]["stage"] = "error"
                _JOBS[job_id]["error"] = str(exc)
                _JOBS[job_id]["message"] = f"GPU worker error: {exc}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}", dependencies=[Depends(_verify_auth)])
def get_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return dict(job)


@app.post("/transcribe", dependencies=[Depends(_verify_auth)])
async def transcribe(
    file: UploadFile = File(...),
    mode: str = Form("music"),
    model_size: str = Form(DEFAULT_MODEL),
    language: str = Form("auto"),
    task: str = Form("transcribe"),
    separate_vocals: str = Form("true"),
    beam_size: int = Form(5),
    word_timestamps: str = Form("true"),
    initial_prompt: str = Form(""),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    return _run_gpu_pipeline(
        raw_bytes=raw_bytes,
        filename=file.filename or "upload.mp3",
        mode=mode,
        model_size=model_size,
        language=language,
        task=task,
        separate_vocals=separate_vocals.lower() in ("true", "1", "yes"),
        beam_size=beam_size,
        word_timestamps=word_timestamps.lower() in ("true", "1", "yes"),
        initial_prompt=initial_prompt,
    )
