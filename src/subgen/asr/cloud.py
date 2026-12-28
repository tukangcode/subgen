from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from subgen.config import SubgenConfig
from subgen.utils.paths import load_secrets, resolve_tool

ProgressFn = Callable[[int, str], None]


def compress_audio_for_upload(src_wav: Path, dst_mp3: Path, bitrate: str = "48k") -> Path:
    """Compress WAV to tiny 16 kHz mono MP3 (~1.4 MB per 4-min song) for fast cloud/remote upload."""
    ffmpeg = resolve_tool("ffmpeg") or "ffmpeg"
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(src_wav),
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        bitrate,
        str(dst_mp3),
    ]
    subprocess.run(cmd, check=True)
    return dst_mp3


def slice_audio_segment(src_audio: Path, dst_wav: Path, start_s: float, end_s: float) -> Path:
    """Extract a precise [start_s, end_s] WAV slice using FFmpeg."""
    ffmpeg = resolve_tool("ffmpeg") or "ffmpeg"
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, end_s - start_s)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_s):.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(src_audio),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True)
    return dst_wav


def build_multipart_body(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
) -> tuple[bytes, str]:
    """Pure-stdlib multipart/form-data encoder (zero external deps)."""
    boundary = f"----SubgenBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, val in fields:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{val}\r\n".encode("utf-8")
        )
    for field_name, filename, content, mime in files:
        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("utf-8")
        parts.append(header + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")[:400]
    except Exception:
        body = ""
    return f"HTTP {exc.code}: {body or exc.reason}"


def transcribe_groq(
    audio_wav: Path,
    cfg: SubgenConfig,
    api_key: str | None = None,
    model_name: str | None = None,
    progress_cb: ProgressFn | None = None,
) -> dict[str, Any]:
    """Fast cloud Whisper large-v3-turbo / large-v3 via Groq API (pure stdlib)."""
    secrets = load_secrets()
    key = (api_key or secrets.get("groq_api_key") or "").strip()
    if not key:
        raise RuntimeError(
            "Groq API key not configured. Add it in GUI Tab 5 (Cloud & Remote GPU) or set GROQ_API_KEY."
        )
    groq_model = (model_name or secrets.get("groq_model") or "whisper-large-v3-turbo").strip()

    with tempfile.TemporaryDirectory() as tmp:
        mp3_path = compress_audio_for_upload(audio_wav, Path(tmp) / "upload.mp3")
        mp3_bytes = mp3_path.read_bytes()

    if progress_cb:
        progress_cb(62, f"Uploading {len(mp3_bytes)/1024:.0f} KB to Groq ({groq_model})...")

    fields: list[tuple[str, str]] = [
        ("model", groq_model),
        ("response_format", "verbose_json"),
        ("temperature", str(cfg.temperature)),
        ("timestamp_granularities[]", "segment"),
    ]
    if cfg.word_timestamps:
        fields.append(("timestamp_granularities[]", "word"))
    if cfg.language not in ("auto", "", None):
        fields.append(("language", cfg.language))
    if cfg.initial_prompt:
        fields.append(("prompt", cfg.initial_prompt[:800]))

    body, content_type = build_multipart_body(
        fields=fields,
        files=[("file", "audio.mp3", mp3_bytes, "audio/mpeg")],
    )
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": content_type,
            "User-Agent": "subgen/0.3",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Groq API error — {_http_error_detail(exc)}") from exc

    all_words = raw.get("words") or []
    segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(raw.get("segments") or [], start=1):
        s_start = round(float(seg.get("start", 0.0)), 3)
        s_end = round(float(seg.get("end", s_start + 0.5)), 3)
        seg_words = [
            {
                "word": str(w.get("word", "")) + " ",
                "start": round(float(w.get("start", s_start)), 3),
                "end": round(float(w.get("end", s_end)), 3),
                "prob": 0.92,
            }
            for w in all_words
            if float(w.get("start", -1)) >= s_start - 0.05 and float(w.get("end", -1)) <= s_end + 0.08
        ]
        segments.append(
            {
                "id": idx,
                "start": s_start,
                "end": max(s_start + 0.1, s_end),
                "text": str(seg.get("text", "")).strip(),
                "avg_logprob": round(float(seg.get("avg_logprob", -0.25)), 3),
                "no_speech_prob": round(float(seg.get("no_speech_prob", 0.05)), 3),
                "compression_ratio": round(float(seg.get("compression_ratio", 1.1)), 3),
                "words": seg_words,
            }
        )

    if not segments and raw.get("text"):
        segments.append(
            {
                "id": 1,
                "start": 0.0,
                "end": float(raw.get("duration") or 5.0),
                "text": str(raw["text"]).strip(),
                "avg_logprob": -0.25,
                "no_speech_prob": 0.05,
                "compression_ratio": 1.0,
                "words": [],
            }
        )

    return {
        "language": str(raw.get("language") or cfg.language),
        "language_probability": 0.95,
        "duration": round(float(raw.get("duration") or (segments[-1]["end"] if segments else 0.0)), 3),
        "model_size": f"groq:{groq_model}",
        "speed_profile": "cloud_fast",
        "segments": segments,
    }


def _parse_ts_seconds(val: Any) -> float:
    if isinstance(val, (int, float)):
        return max(0.0, float(val))
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                return max(0.0, int(parts[0]) * 60.0 + float(parts[1]))
            if len(parts) == 3:
                return max(0.0, int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2]))
        except ValueError:
            pass
    try:
        return max(0.0, float(re.sub(r"[^0-9.]", "", s) or "0"))
    except ValueError:
        return 0.0


def _extract_json_block(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", cleaned, re.S)
        if m:
            return json.loads(m.group(1))
        raise


def transcribe_gemini(
    audio_wav: Path,
    cfg: SubgenConfig,
    api_key: str | None = None,
    model_name: str | None = None,
    reference_hint: str = "",
    progress_cb: ProgressFn | None = None,
) -> dict[str, Any]:
    """Multimodal Gemini Audio transcription (excels on singing, backing music, EN/RU/JA)."""
    secrets = load_secrets()
    key = (api_key or secrets.get("gemini_api_key") or "").strip()
    if not key:
        raise RuntimeError(
            "Gemini API key not configured. Add it in GUI Tab 5 (Cloud & Remote GPU) or set GEMINI_API_KEY."
        )
    gem_model = (model_name or secrets.get("gemini_model") or "gemini-2.5-flash").strip()

    with tempfile.TemporaryDirectory() as tmp:
        mp3_path = compress_audio_for_upload(audio_wav, Path(tmp) / "upload.mp3", bitrate="48k")
        mp3_bytes = mp3_path.read_bytes()

    if len(mp3_bytes) > 15 * 1024 * 1024:
        raise RuntimeError(
            "Compressed audio exceeds 15 MB inline limit. Use targeted reinforcement or split long videos."
        )

    if progress_cb:
        progress_cb(62, f"Sending {len(mp3_bytes)/1024:.0f} KB audio to Gemini ({gem_model})...")

    lang_hint = f"Target language: {cfg.language}." if cfg.language not in ("auto", "", None) else "Auto-detect the spoken/sung language(s) accurately."
    mode_hint = (
        "This audio is a song/music track. Transcribe ALL sung lyrics accurately in their original language (never skip verses/choruses, ignore purely instrumental sections)."
        if cfg.mode == "music"
        else "Transcribe all spoken dialogue accurately into concise subtitle lines."
    )
    extra_hint = ""
    if reference_hint.strip():
        extra_hint = f"\nReference lyrics / vocabulary hint (use for accurate spelling if heard in audio):\n{reference_hint.strip()[:1200]}"
    elif cfg.initial_prompt:
        extra_hint = f"\nVocabulary hint: {cfg.initial_prompt[:600]}"

    prompt = (
        f"{mode_hint} {lang_hint}{extra_hint}\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        '{"language": "<iso_code>", "segments": [{"start": 0.0, "end": 3.5, "text": "..."}]}\n'
        "Rules: start and end MUST be floating-point seconds from the start of the audio, strictly increasing, "
        "each line concise (<= 2 short lines), no hallucinated credits or commentary."
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "audio/mp3",
                            "data": base64.b64encode(mp3_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gem_model}:generateContent?key={key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "subgen/0.3"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Gemini API error — {_http_error_detail(exc)}") from exc

    cands = raw.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Gemini returned no candidates: {json.dumps(raw)[:300]}")
    text_out = "".join(
        str(p.get("text", "")) for p in (cands[0].get("content", {}).get("parts") or [])
    )
    parsed = _extract_json_block(text_out)
    raw_segs = parsed.get("segments", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])

    segments: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_segs, start=1):
        if not isinstance(item, dict):
            continue
        txt = str(item.get("text", "")).strip()
        if not txt:
            continue
        s = round(_parse_ts_seconds(item.get("start", 0.0)), 3)
        e = round(max(s + 0.3, _parse_ts_seconds(item.get("end", s + 2.5))), 3)
        segments.append(
            {
                "id": idx,
                "start": s,
                "end": e,
                "text": txt,
                "avg_logprob": -0.15,
                "no_speech_prob": 0.02,
                "compression_ratio": 1.0,
                "words": [],
            }
        )

    lang = str(parsed.get("language") if isinstance(parsed, dict) else "") or cfg.language
    dur = segments[-1]["end"] if segments else 0.0
    return {
        "language": lang,
        "language_probability": 0.96,
        "duration": dur,
        "model_size": f"gemini:{gem_model}",
        "speed_profile": "cloud_multimodal",
        "segments": segments,
    }


def call_llm_json(prompt: str, provider: str = "gemini") -> Any:
    """Lightweight text-only LLM call (Gemini or OpenAI-compatible) for fast draft polishing."""
    secrets = load_secrets()
    if provider == "gemini":
        key = secrets.get("gemini_api_key", "").strip()
        if not key:
            raise RuntimeError("Gemini API key not configured in _runtime/secrets.json.")
        model = secrets.get("gemini_model") or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Gemini LLM error — {_http_error_detail(exc)}") from exc
        parts = raw.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return _extract_json_block("".join(str(p.get("text", "")) for p in parts))

    if provider == "openai":
        key = secrets.get("openai_api_key", "").strip()
        if not key:
            raise RuntimeError("OpenAI-compatible API key not configured in _runtime/secrets.json.")
        base_url = (secrets.get("openai_base_url") or "https://api.openai.com/v1").rstrip("/")
        model = secrets.get("openai_model") or "gpt-4o-mini"
        payload = {
            "model": model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You are a precise subtitle editor. Always return valid JSON."},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"OpenAI-compatible LLM error — {_http_error_detail(exc)}") from exc
        content = raw["choices"][0]["message"]["content"]
        return _extract_json_block(content)

    if provider == "openrouter":
        from subgen.translate.translator import _call_openrouter_json

        return _call_openrouter_json(prompt)

    if provider == "opencode":
        from subgen.translate.translator import _call_opencode_json

        return _call_opencode_json(prompt)

    raise ValueError(f"Unsupported text polish provider: {provider}")
