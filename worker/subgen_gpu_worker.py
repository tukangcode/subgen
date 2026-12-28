"""Self-contained Remote GPU Worker for Subgen Studio (Colab / Kaggle / RunPod).

Runs neural vocal separation (audio-separator BS-RoFormer/MDX-Net or Demucs)
+ faster-whisper large-v3 / large-v3-turbo on CUDA float16 in ~15-30s per song.

Usage:
    SUBGEN_WORKER_TOKEN=mysecret uvicorn subgen_gpu_worker:app --host 0.0.0.0 --port 8899
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

app = FastAPI(title="Subgen Remote GPU Worker", version="0.3.0")

WORKER_TOKEN = os.environ.get("SUBGEN_WORKER_TOKEN", "").strip()
DEFAULT_MODEL = os.environ.get("SUBGEN_GPU_MODEL", "large-v3-turbo")
SEP_MODEL = os.environ.get("SUBGEN_SEP_MODEL", "model_bs_roformer_ep_317_sdr_12.9755.ckpt")
_WHISPER_CACHE: dict[str, Any] = {}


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


def _separate_on_gpu(src_audio: Path, work_dir: Path) -> Path:
    if importlib.util.find_spec("audio_separator") is not None:
        from audio_separator.separator import Separator

        sep = Separator(output_dir=str(work_dir), output_format="WAV", output_single_stem="Vocals")
        try:
            sep.load_model(model_filename=SEP_MODEL)
        except Exception:
            sep.load_model(model_filename="UVR-MDX-NET-Inst_HQ_3.onnx")
        outputs = sep.separate(str(src_audio))
        for item in outputs:
            p = Path(item)
            if not p.is_absolute():
                p = work_dir / p
            if p.exists():
                return _to_wav_16k(p, work_dir / "vocals_16k.wav")

    if importlib.util.find_spec("demucs") is not None:
        subprocess.run(
            ["python3", "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-o", str(work_dir), str(src_audio)],
            check=True,
        )
        v = work_dir / "htdemucs" / src_audio.stem / "vocals.wav"
        if v.exists():
            return _to_wav_16k(v, work_dir / "vocals_16k.wav")

    return _to_wav_16k(src_audio, work_dir / "raw_16k.wav")


def _get_whisper(model_size: str):
    from faster_whisper import WhisperModel

    gpu = _detect_gpu()
    device = "cuda" if gpu["cuda"] else "cpu"
    compute = "float16" if gpu["cuda"] else "int8"
    key = f"{model_size}:{device}:{compute}"
    if key not in _WHISPER_CACHE:
        _WHISPER_CACHE[key] = WhisperModel(model_size, device=device, compute_type=compute)
    return _WHISPER_CACHE[key]


@app.get("/health", dependencies=[Depends(_verify_auth)])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.3.0",
        "gpu": _detect_gpu(),
        "engines": {
            "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
            "audio_separator": importlib.util.find_spec("audio_separator") is not None,
            "demucs": importlib.util.find_spec("demucs") is not None,
        },
        "default_model": DEFAULT_MODEL,
        "separator_model": SEP_MODEL,
    }


@app.post("/transcribe", dependencies=[Depends(_verify_auth)])
async def transcribe(
    file: UploadFile = File(...),
    mode: str = Form("music"),
    model_size: str = Form(DEFAULT_MODEL),
    language: str = Form("auto"),
    separate_vocals: str = Form("true"),
    beam_size: int = Form(5),
    word_timestamps: str = Form("true"),
    initial_prompt: str = Form(""),
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        in_path = work / (file.filename or "upload.mp3")
        in_path.write_bytes(await file.read())

        do_sep = separate_vocals.lower() in ("true", "1", "yes")
        wav_16k = _separate_on_gpu(in_path, work) if do_sep else _to_wav_16k(in_path, work / "raw_16k.wav")

        audio_arr = _load_pcm16(wav_16k)
        model = _get_whisper(model_size or DEFAULT_MODEL)
        lang = None if language in ("auto", "", None) else language
        is_music = mode == "music"
        use_vad = not is_music

        segs_iter, info = model.transcribe(
            audio_arr,
            language=lang,
            beam_size=max(1, int(beam_size)),
            temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            repetition_penalty=1.12,
            compression_ratio_threshold=2.2,
            no_speech_threshold=0.95 if is_music else 0.6,
            log_prob_threshold=-1.5 if is_music else -1.0,
            initial_prompt=initial_prompt.strip() or None,
            word_timestamps=word_timestamps.lower() in ("true", "1", "yes"),
            vad_filter=use_vad,
            condition_on_previous_text=False,
        )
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

        return {
            "language": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "duration": round(float(info.duration), 3),
            "model_size": f"remote_gpu:{model_size}",
            "separated_on_gpu": do_sep,
            "segments": segments,
        }
