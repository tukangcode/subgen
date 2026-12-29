from __future__ import annotations

import json
import subprocess
import tempfile
import urllib.request
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from subgen.asr.cloud import transcribe_gemini, transcribe_groq
from subgen.asr.remote_gpu import transcribe_remote_gpu
from subgen.config import SubgenConfig
from subgen.media.chunking import detect_vocal_chunks
from subgen.media.ingest import extract_wav
from subgen.utils.hardware import detect_hardware
from subgen.utils.paths import WHISPER_CPP_DIR, resolve_tool

TranscribeProgress = Callable[[int, str], None]

_GGML_URLS = {
    "tiny": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    "tiny.en": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin",
    "base": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    "base.en": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
    "small": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
    "small.en": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin",
    "medium": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
    "large-v3": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
    "large-v3-turbo": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
}


def _load_wav_float32_16k(audio_wav: Path):
    """Read 16 kHz mono PCM16 WAV into a float32 numpy array without touching PyAV.

    This completely avoids PyAV>=19 `av.open(metadata_errors=...)` crashes inside faster-whisper.
    """
    import numpy as np

    target = audio_wav
    with wave.open(str(target), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        if sr != 16000 or ch != 1 or sw != 2:
            norm_wav = audio_wav.with_name(f"{audio_wav.stem}_16k_mono.wav")
            extract_wav(audio_wav, norm_wav, sample_rate=16000, channels=1)
            target = norm_wav

    with wave.open(str(target), "rb") as wf:
        raw = wf.readframes(wf.getnframes())

    pcm = np.frombuffer(raw, dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _ensure_ggml_model(model_size: str) -> Path:
    WHISPER_CPP_DIR.mkdir(parents=True, exist_ok=True)
    if model_size not in _GGML_URLS:
        raise ValueError(f"Unsupported whisper.cpp model '{model_size}'. Choose one of: {', '.join(_GGML_URLS)}.")
    url = _GGML_URLS[model_size]
    filename = url.rsplit("/", 1)[-1]
    dest = WHISPER_CPP_DIR / filename
    if not dest.exists() or dest.stat().st_size < 1024 * 1024:
        # A failed download must never look like a cached model on the next run.
        with tempfile.TemporaryDirectory(dir=WHISPER_CPP_DIR) as tmp:
            partial = Path(tmp) / filename
            urllib.request.urlretrieve(url, partial)
            if partial.stat().st_size < 1024 * 1024:
                raise RuntimeError(f"Incomplete whisper.cpp model download: {filename}")
            partial.replace(dest)
    return dest


def _transcribe_whisper_cpp(
    audio_wav: Path,
    cfg: SubgenConfig,
    whisper_cli: str,
    progress_cb: TranscribeProgress | None = None,
) -> dict[str, Any]:
    """Native whisper.cpp backend (ideal for Termux/Android ARM64 and fast CPU runs)."""
    if progress_cb:
        progress_cb(58, f"Preparing whisper.cpp model ({cfg.model_size})...")
    model_path = _ensure_ggml_model(cfg.model_size)
    out_prefix = audio_wav.parent / "whisper_cpp_out"
    json_out = Path(f"{out_prefix}.json")

    hw = detect_hardware()
    threads = cfg.cpu_threads if cfg.cpu_threads > 0 else max(1, hw.cpu_count)
    cmd = [
        whisper_cli,
        "-m",
        str(model_path),
        "-f",
        str(audio_wav),
        "-t",
        str(threads),
        "-bs",
        str(max(1, cfg.beam_size)),
        "-bo",
        str(max(1, cfg.best_of)),
        "-ojf",
        "-of",
        str(out_prefix),
    ]
    if cfg.language not in ("auto", "", None):
        cmd += ["-l", cfg.language]
    else:
        cmd += ["-l", "auto"]
    if cfg.task == "translate":
        cmd += ["-tr"]
    if cfg.initial_prompt:
        cmd += ["--prompt", cfg.initial_prompt]

    if progress_cb:
        progress_cb(65, f"Running whisper-cli ({cfg.model_size}, {cfg.speed_profile}, beam={cfg.beam_size})...")
    json_out.unlink(missing_ok=True)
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
        if cfg.word_timestamps:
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
        "speed_profile": cfg.speed_profile,
        "segments": segments,
    }


def _decode_array_single(
    model,
    audio_array,
    cfg: SubgenConfig,
    language: str | None,
    use_vad_flag: bool,
    time_offset_s: float = 0.0,
    progress_cb: TranscribeProgress | None = None,
    temp_schedule: tuple[float, ...] | None = None,
    rep_penalty: float | None = None,
    beam_override: int | None = None,
) -> tuple[list[dict[str, Any]], Any]:
    is_music = cfg.mode == "music"
    # Always use a temperature fallback tuple so Whisper escapes repetition loops automatically!
    temps = temp_schedule or (
        (0.0, 0.2, 0.4, 0.6, 0.8) if cfg.speed_profile == "ultra_fast" else (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    )
    beam = beam_override if beam_override is not None else max(1, cfg.beam_size)
    penalty = rep_penalty if rep_penalty is not None else 1.12
    no_repeat_ngram = 0 if is_music else 3
    no_speech_thresh = 0.95 if is_music else 0.6
    log_prob_thresh = -1.5 if is_music else -1.0

    segs_iter, dec_info = model.transcribe(
        audio_array,
        language=language,
        task="translate" if cfg.task == "translate" else "transcribe",
        beam_size=beam,
        best_of=max(beam, cfg.best_of),
        temperature=temps,
        repetition_penalty=penalty,
        no_repeat_ngram_size=no_repeat_ngram,
        compression_ratio_threshold=2.2,
        log_prob_threshold=log_prob_thresh,
        no_speech_threshold=no_speech_thresh,
        initial_prompt=cfg.initial_prompt,
        word_timestamps=bool(cfg.word_timestamps),
        vad_filter=use_vad_flag,
        vad_parameters={
            "threshold": cfg.vad_threshold,
            "min_speech_duration_ms": cfg.vad_min_speech_ms,
            "min_silence_duration_ms": cfg.vad_min_silence_ms,
            "speech_pad_ms": cfg.vad_pad_ms,
        },
        condition_on_previous_text=False,
    )
    total_dur = max(1.0, float(dec_info.duration or (len(audio_array) / 16000.0)))
    out_segs: list[dict[str, Any]] = []
    last_pct = 56
    for seg in segs_iter:
        words = [
            {
                "word": w.word,
                "start": round(time_offset_s + float(w.start), 3),
                "end": round(time_offset_s + float(w.end), 3),
                "prob": round(float(w.probability), 3),
            }
            for w in (seg.words or [])
        ]
        out_segs.append(
            {
                "id": int(seg.id),
                "start": round(time_offset_s + float(seg.start), 3),
                "end": round(time_offset_s + float(seg.end), 3),
                "text": seg.text.strip(),
                "avg_logprob": round(float(seg.avg_logprob), 3),
                "no_speech_prob": round(float(seg.no_speech_prob), 3),
                "compression_ratio": round(float(seg.compression_ratio), 3),
                "words": words,
            }
        )
        if progress_cb and time_offset_s == 0.0:
            frac = min(1.0, float(seg.end) / total_dur)
            pct = 58 + int(frac * 30)
            if pct >= last_pct + 4:
                last_pct = pct
                progress_cb(
                    pct,
                    f"Transcribing {seg.end:.0f}s / {total_dur:.0f}s ({len(out_segs)} segments)...",
                )
    return out_segs, dec_info


def transcribe_audio(
    audio_wav: Path,
    cfg: SubgenConfig,
    progress_cb: TranscribeProgress | None = None,
) -> dict[str, Any]:
    """Route transcription across local (faster-whisper / whisper.cpp) and online/remote backends."""
    cfg.validate_asr()
    if cfg.asr_backend == "groq":
        return transcribe_groq(audio_wav, cfg, progress_cb=progress_cb)
    if cfg.asr_backend == "gemini":
        return transcribe_gemini(audio_wav, cfg, progress_cb=progress_cb)
    if cfg.asr_backend == "remote_gpu":
        return transcribe_remote_gpu(audio_wav, cfg, progress_cb=progress_cb)

    whisper_cli = resolve_tool("whisper-cli") or resolve_tool("whisper-cpp")

    if cfg.asr_backend == "whisper_cpp":
        if not whisper_cli:
            raise RuntimeError(
                "whisper_cpp backend requested, but whisper-cli was not found in _runtime/tools or PATH. "
                "On Windows, switch ASR Backend to 'Auto Local (faster-whisper)', 'Gemini Audio API', "
                "'Groq Whisper', or 'Remote GPU Worker' (whisper.cpp is mainly for Termux/Android)."
            )
        return _transcribe_whisper_cpp(audio_wav, cfg, whisper_cli, progress_cb=progress_cb)

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        if cfg.asr_backend == "auto" and whisper_cli:
            return _transcribe_whisper_cpp(audio_wav, cfg, whisper_cli, progress_cb=progress_cb)
        raise RuntimeError(
            "No local ASR engine installed. On Windows/Linux run setup_portable.bat (faster-whisper); "
            "on Termux/Android run ./termux/setup_termux.sh (whisper.cpp); or select groq / gemini / remote_gpu."
        )

    hw = detect_hardware()
    compute_type = (
        cfg.compute_type
        if hw.has_cuda
        else (cfg.compute_type if cfg.compute_type in ("int8", "float32") else "int8")
    )
    threads = cfg.cpu_threads if cfg.cpu_threads > 0 else max(1, hw.cpu_count)
    language = None if cfg.language in ("auto", "", None) else cfg.language

    if progress_cb:
        progress_cb(
            56,
            f"Loading faster-whisper '{cfg.model_size}' ({compute_type}, {threads}T, speed={cfg.speed_profile}, beam={cfg.beam_size})...",
        )

    model = WhisperModel(
        cfg.model_size,
        device=hw.recommended_device,
        compute_type=compute_type,
        cpu_threads=threads,
    )

    audio_array = _load_wav_float32_16k(audio_wav)
    total_audio_s = len(audio_array) / 16000.0

    def decode_with_vad(samples, offset=0.0, report=None):
        segments, info = _decode_array_single(
            model, samples, cfg, language, use_vad_flag=cfg.use_vad, time_offset_s=offset, progress_cb=report
        )
        if not cfg.use_vad or not len(samples):
            return segments, info

        def coverage(items):
            return sum(max(0.0, s["end"] - s["start"]) for s in items if s["text"])

        spoken = coverage(segments)
        duration = len(samples) / 16000.0
        if (not spoken or (duration > 15 and spoken < 4)) and float(abs(samples).max()) > 0.01:
            if progress_cb:
                progress_cb(58 + int(offset / total_audio_s * 30), f"VAD kept {spoken:.1f}s, retrying without VAD...")
            retry, retry_info = _decode_array_single(
                model, samples, cfg, language, use_vad_flag=False, time_offset_s=offset, progress_cb=report
            )
            if coverage(retry) > spoken:
                return retry, retry_info
        return segments, info

    # Vocal-energy chunking (<=28.5s native Whisper windows) prevents skipped verses & loop collapse!
    if cfg.vocal_chunking and total_audio_s > 28.0:
        chunks = detect_vocal_chunks(audio_wav, target_chunk_s=22.0, max_chunk_s=28.0, overlap_s=0.0)
        if len(chunks) > 1:
            all_segs: list[dict[str, Any]] = []
            detected_lang = cfg.language
            lang_prob = 0.9
            for idx, (c_start, c_end) in enumerate(chunks, start=1):
                if progress_cb:
                    pct = 58 + int(((idx - 1) / len(chunks)) * 30)
                    progress_cb(
                        pct,
                        f"Chunk {idx}/{len(chunks)} ({c_start:.0f}s–{c_end:.0f}s) — anti-skip <=28s window...",
                    )
                s_idx = max(0, int(c_start * 16000))
                e_idx = min(len(audio_array), int(c_end * 16000))
                chunk_arr = audio_array[s_idx:e_idx]
                if len(chunk_arr) < 1600:
                    continue
                c_segs, c_info = decode_with_vad(chunk_arr, c_start)

                # Automatic per-chunk loop recovery: if a chunk hit a repetition loop, retry with stronger penalty & beam!
                hit_loop = any(float(s.get("compression_ratio", 1.0)) > 2.4 for s in c_segs)
                if hit_loop:
                    if progress_cb:
                        progress_cb(
                            pct,
                            f"Chunk {idx}/{len(chunks)} hit repetition loop — retrying with anti-loop beam...",
                        )
                    retry_segs, retry_info = _decode_array_single(
                        model,
                        chunk_arr,
                        cfg,
                        language,
                        use_vad_flag=False,
                        time_offset_s=c_start,
                        temp_schedule=(0.2, 0.4, 0.6, 0.8),
                        rep_penalty=1.25,
                        beam_override=max(3, cfg.beam_size),
                    )
                    retry_max_cr = max((float(s.get("compression_ratio", 1.0)) for s in retry_segs), default=99.0)
                    orig_max_cr = max((float(s.get("compression_ratio", 1.0)) for s in c_segs), default=99.0)
                    if retry_segs and retry_max_cr < orig_max_cr:
                        c_segs, c_info = retry_segs, retry_info

                if not all_segs and getattr(c_info, "language", None):
                    detected_lang = c_info.language
                    lang_prob = round(float(c_info.language_probability), 3)
                # No overlap between windows. Clip decoder padding instead of dropping the next line.
                for seg in c_segs:
                    for item in [seg, *seg["words"]]:
                        item["start"] = min(item["start"], c_end)
                        item["end"] = min(item["end"], c_end)
                    all_segs.append(seg)

            for i, seg in enumerate(all_segs, start=1):
                seg["id"] = i
            return {
                "language": detected_lang,
                "language_probability": lang_prob,
                "duration": round(total_audio_s, 3),
                "model_size": cfg.model_size,
                "speed_profile": cfg.speed_profile,
                "beam_size": cfg.beam_size,
                "word_timestamps": cfg.word_timestamps,
                "vocal_chunking": True,
                "segments": all_segs,
            }

    segments, info = decode_with_vad(audio_array, report=progress_cb)
    return {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 3),
        "duration": round(float(info.duration), 3),
        "model_size": cfg.model_size,
        "speed_profile": cfg.speed_profile,
        "beam_size": cfg.beam_size,
        "word_timestamps": cfg.word_timestamps,
        "vocal_chunking": False,
        "segments": segments,
    }
