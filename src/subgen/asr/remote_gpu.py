from __future__ import annotations

import json
import tempfile
import time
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

    headers = {"User-Agent": "subgen/0.5"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    req = urllib.request.Request(f"{base}/health", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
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
    poll_interval_s: float = 2.5,
    max_wait_s: float = 1200.0,
) -> dict[str, Any]:
    """Offload vocal separation + Whisper large-v3 to Remote GPU Worker via async /jobs polling.

    Uses POST /jobs + GET /jobs/{id} so Cloudflare Quick Tunnels (100s limit) NEVER fire HTTP 524!
    Falls back cleanly to legacy POST /transcribe if talking to an older worker.
    """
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
        progress_cb(58, f"Uploading {len(mp3_bytes)/1024:.0f} KB to Remote GPU Worker ({base})...")

    fields = [
        ("mode", cfg.mode),
        ("model_size", cfg.model_size if cfg.model_size not in ("tiny", "base") else "large-v3-turbo"),
        ("language", cfg.language or "auto"),
        ("task", cfg.task or "transcribe"),
        ("separate_vocals", "true" if cfg.separate_vocals else "false"),
        ("beam_size", str(max(1, cfg.beam_size))),
        ("word_timestamps", "true" if cfg.word_timestamps else "false"),
        ("initial_prompt", cfg.initial_prompt or ""),
    ]
    body, content_type = build_multipart_body(
        fields=fields,
        files=[("file", "audio.mp3", mp3_bytes, "audio/mpeg")],
    )
    auth_headers = {"User-Agent": "subgen/0.5"}
    if tok:
        auth_headers["Authorization"] = f"Bearer {tok}"
    post_headers = {**auth_headers, "Content-Type": content_type}

    # 1. Preferred async submit (immune to Cloudflare 100s HTTP 524 + retries fresh tunnel DNS)
    use_legacy = False
    job_id = ""
    for attempt in range(3):
        submit_req = urllib.request.Request(f"{base}/jobs", data=body, headers=post_headers, method="POST")
        try:
            with urllib.request.urlopen(submit_req, timeout=90) as resp:
                submitted = json.loads(resp.read().decode("utf-8"))
                job_id = str(submitted.get("job_id") or "")
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                use_legacy = True
                break
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Remote GPU submit failed HTTP {exc.code}: {err_body}") from exc
        except urllib.error.URLError as exc:
            if attempt < 2:
                if progress_cb:
                    progress_cb(59, f"Tunnel DNS/connect retry ({attempt + 1}/3)...")
                time.sleep(2.5)
                continue
            raise RuntimeError(
                f"Cannot resolve/reach Remote GPU URL ({base}): {exc}. "
                "Make sure Colab Cell 2 is still running and paste the latest trycloudflare.com URL in Tab 5."
            ) from exc

    if not use_legacy and job_id:
        if progress_cb:
            progress_cb(60, f"Remote GPU job {job_id} queued — polling live progress (HTTP 524-safe)...")
        deadline = time.monotonic() + max_wait_s
        consecutive_errors = 0
        last_msg = ""
        while time.monotonic() < deadline:
            time.sleep(poll_interval_s)
            poll_req = urllib.request.Request(f"{base}/jobs/{job_id}", headers=auth_headers, method="GET")
            try:
                with urllib.request.urlopen(poll_req, timeout=30) as resp:
                    status_data = json.loads(resp.read().decode("utf-8"))
                consecutive_errors = 0
            except Exception as exc:
                consecutive_errors += 1
                if consecutive_errors >= 6:
                    raise RuntimeError(f"Lost connection polling Remote GPU job {job_id}: {exc}") from exc
                continue

            st = str(status_data.get("status") or "")
            msg = str(status_data.get("message") or "")
            gpu_pct = int(status_data.get("progress") or 0)
            mapped_pct = 60 + int(min(100, max(0, gpu_pct)) * 0.28)
            if progress_cb and msg and msg != last_msg:
                last_msg = msg
                progress_cb(mapped_pct, f"[Remote GPU] {msg}")

            if st == "done":
                result = status_data.get("result") or {}
                if progress_cb:
                    progress_cb(88, f"Received {len(result.get('segments', []))} GPU-transcribed segments!")
                return result
            if st == "error":
                raise RuntimeError(f"Remote GPU worker failed: {status_data.get('error') or msg}")

        raise RuntimeError(f"Remote GPU job {job_id} timed out after {int(max_wait_s)}s.")

    # 2. Fallback for older workers without /jobs
    req = urllib.request.Request(f"{base}/transcribe", data=body, headers=post_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 524:
            raise RuntimeError(
                "Cloudflare HTTP 524 (100s timeout) on legacy /transcribe endpoint! "
                "Please re-run Cell 1 & Cell 2 in Google Colab to pull the updated v0.5.1 async GPU worker "
                "(uses /jobs polling so it never times out)."
            ) from exc
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Remote GPU transcribe failed HTTP {exc.code}: {err_body}") from exc

    if progress_cb:
        progress_cb(88, f"Received {len(result.get('segments', []))} GPU-transcribed segments!")
    return result
