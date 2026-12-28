from __future__ import annotations

import json
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from subgen.asr.cloud import build_multipart_body, compress_audio_for_upload
from subgen.config import SubgenConfig
from subgen.utils.paths import load_secrets

ProgressFn = Callable[[int, str], None]


def check_remote_gpu(url: str | None = None, token: str | None = None) -> dict[str, Any]:
    """Ping a Subgen Remote GPU Worker (Colab / Kaggle / RunPod) and inspect its GPU & engines."""
    secrets = load_secrets()
    base = (url or secrets.get("remote_gpu_url") or "").strip().rstrip("/")
    tok = (token if token is not None else secrets.get("remote_gpu_token") or "").strip()
    if not base:
        raise RuntimeError("Remote GPU Worker URL is not configured.")

    headers = {"User-Agent": "subgen/0.3"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    req = urllib.request.Request(f"{base}/health", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Remote GPU worker error HTTP {exc.code}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"Cannot reach Remote GPU worker at {base}: {exc}") from exc


def transcribe_remote_gpu(
    audio_wav: Path,
    cfg: SubgenConfig,
    url: str | None = None,
    token: str | None = None,
    progress_cb: ProgressFn | None = None,
) -> dict[str, Any]:
    """Offload heavy vocal separation (BS-RoFormer/Demucs) + Whisper large-v3 to a Remote GPU Worker."""
    secrets = load_secrets()
    base = (url or secrets.get("remote_gpu_url") or "").strip().rstrip("/")
    tok = (token if token is not None else secrets.get("remote_gpu_token") or "").strip()
    if not base:
        raise RuntimeError(
            "Remote GPU Worker URL not configured. Start worker/Subgen_GPU_Worker.ipynb on Colab/Kaggle "
            "or worker/start_runpod.sh on RunPod, then paste the URL in Tab 5."
        )

    with tempfile.TemporaryDirectory() as tmp:
        mp3_path = compress_audio_for_upload(audio_wav, Path(tmp) / "upload.mp3", bitrate="96k")
        mp3_bytes = mp3_path.read_bytes()

    if progress_cb:
        progress_cb(60, f"Uploading {len(mp3_bytes)/1024:.0f} KB to Remote GPU Worker ({base})...")

    fields = [
        ("mode", cfg.mode),
        ("model_size", cfg.model_size if cfg.model_size not in ("tiny", "base") else "large-v3-turbo"),
        ("language", cfg.language or "auto"),
        ("separate_vocals", "true" if (cfg.separate_vocals or cfg.mode == "music") else "false"),
        ("beam_size", str(max(1, cfg.beam_size))),
        ("word_timestamps", "true" if cfg.word_timestamps else "false"),
        ("initial_prompt", cfg.initial_prompt or ""),
    ]
    body, content_type = build_multipart_body(
        fields=fields,
        files=[("file", "audio.mp3", mp3_bytes, "audio/mpeg")],
    )
    headers = {
        "Content-Type": content_type,
        "User-Agent": "subgen/0.3",
    }
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    req = urllib.request.Request(f"{base}/transcribe", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Remote GPU transcribe failed HTTP {exc.code}: {err_body}") from exc

    if progress_cb:
        progress_cb(88, f"Received {len(result.get('segments', []))} GPU-transcribed segments!")
    return result
