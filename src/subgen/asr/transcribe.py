from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from subgen.config import SubgenConfig
from subgen.utils.hardware import detect_hardware
from subgen.utils.paths import WHISPER_CPP_DIR, resolve_tool

_GGML_URLS = {
    "tiny": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    "base": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    "small": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
    "medium": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
    "large-v3-turbo": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
}


def _ensure_ggml_model(model_size: str) -> Path:
    WHISPER_CPP_DIR.mkdir(parents=True, exist_ok=True)
    key = model_size if model_size in _GGML_URLS else "base"
    url = _GGML_URLS[key]
    filename = url.rsplit("/", 1)[-1]
    dest = WHISPER_CPP_DIR / filename
    if not dest.exists() or dest.stat().st_size < 1024 * 1024:
        urllib.request.urlretrieve(url, dest)
    return dest


def _transcribe_whisper_cpp(audio_wav: Path, cfg: SubgenConfig, whisper_cli: str) -> dict[str, Any]:
    """Native whisper.cpp backend (ideal for Termux/Android ARM64 and low-RAM CPUs)."""
    model_path = _ensure_ggml_model(cfg.model_size)
    out_prefix = audio_wav.parent / "whisper_cpp_out"
    json_out = Path(f"{out_prefix}.json")

    hw = detect_hardware()
    cmd = [
        whisper_cli,
        "-m",
        str(model_path),
        "-f",
        str(audio_wav),
        "-t",
        str(max(1, hw.cpu_count)),
        "-ojf",
        "-of",
        str(out_prefix),
    ]
    if cfg.language not in ("auto", "", None):
        cmd += ["-l", cfg.language]
    else:
        cmd += ["-l", "auto"]
    if cfg.initial_prompt:
        cmd += ["--prompt", cfg.initial_prompt]

    subprocess.run(cmd, check=True)
    if not json_out.exists():
        raise RuntimeError(f"whisper-cli finished without producing {json_out}")

    raw = json.loads(json_out.read_text(encoding="utf-8"))
    segments: list[dict[str, Any]] = []
    for idx, item in enumerate(raw.get("transcription", []), start=1):
        offsets = item.get("offsets") or {}
        start = round(float(offsets.get("from", 0)) / 1000.0, 3)
        end = round(float(offsets.get("to", 0)) / 1000.0, 3)
        words = []
        for tok in item.get("tokens") or []:
            tok_text = str(tok.get("text", ""))
            if tok_text.startswith("[_") and tok_text.endswith("]"):
                continue
            t_off = tok.get("offsets") or {}
            words.append(
                {
                    "word": tok_text,
                    "start": round(float(t_off.get("from", offsets.get("from", 0))) / 1000.0, 3),
                    "end": round(float(t_off.get("to", offsets.get("to", 0))) / 1000.0, 3),
                    "prob": round(float(tok.get("p", 0.8)), 3),
                }
            )
        segments.append(
            {
                "id": idx,
                "start": start,
                "end": max(start + 0.1, end),
                "text": str(item.get("text", "")).strip(),
                "avg_logprob": -0.35,
                "no_speech_prob": 0.1,
                "compression_ratio": 1.1,
                "words": words,
            }
        )

    lang = raw.get("result", {}).get("language") or cfg.language
    duration = segments[-1]["end"] if segments else 0.0
    return {
        "language": lang,
        "language_probability": 0.9,
        "duration": duration,
        "model_size": f"whisper.cpp:{cfg.model_size}",
        "segments": segments,
    }


def transcribe_audio(audio_wav: Path, cfg: SubgenConfig) -> dict[str, Any]:
    """Run faster-whisper (desktop) or whisper.cpp (Termux/ARM64) and return JSON-serializable transcript."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        whisper_cli = resolve_tool("whisper-cli") or resolve_tool("whisper-cpp")
        if whisper_cli:
            return _transcribe_whisper_cpp(audio_wav, cfg, whisper_cli)
        raise RuntimeError(
            "No ASR engine installed. On Windows/Linux run setup_portable.bat (faster-whisper); "
            "on Termux/Android run ./termux/setup_termux.sh (whisper.cpp)."
        )

    hw = detect_hardware()
    compute_type = cfg.compute_type if hw.has_cuda else "int8"
    language = None if cfg.language in ("auto", "", None) else cfg.language

    model = WhisperModel(
        cfg.model_size,
        device=hw.recommended_device,
        compute_type=compute_type,
        cpu_threads=max(1, hw.cpu_count),
    )

    segments_iter, info = model.transcribe(
        str(audio_wav),
        language=language,
        beam_size=cfg.beam_size,
        initial_prompt=cfg.initial_prompt,
        word_timestamps=True,
        vad_filter=cfg.use_vad,
        vad_parameters={
            "threshold": cfg.vad_threshold,
            "min_speech_duration_ms": cfg.vad_min_speech_ms,
            "min_silence_duration_ms": cfg.vad_min_silence_ms,
            "speech_pad_ms": cfg.vad_pad_ms,
        },
        condition_on_previous_text=False,
    )

    segments: list[dict[str, Any]] = []
    for seg in segments_iter:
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
        "model_size": cfg.model_size,
        "segments": segments,
    }
