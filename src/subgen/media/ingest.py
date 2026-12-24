from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from subgen.utils.paths import resolve_tool


@dataclass
class MediaInfo:
    path: str
    duration_s: float
    sample_rate: int
    channels: int
    has_video: bool
    codec: str


def probe_media(path: Path) -> MediaInfo:
    ffprobe = resolve_tool("ffprobe") or "ffprobe"
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio_stream is None:
        raise ValueError(f"No audio stream found in {path}")

    has_video = any(s.get("codec_type") == "video" for s in streams)
    duration_s = float(data.get("format", {}).get("duration") or audio_stream.get("duration") or 0.0)
    return MediaInfo(
        path=str(path),
        duration_s=duration_s,
        sample_rate=int(audio_stream.get("sample_rate") or 0),
        channels=int(audio_stream.get("channels") or 0),
        has_video=has_video,
        codec=str(audio_stream.get("codec_name") or "unknown"),
    )


def extract_wav(src: Path, dst: Path, sample_rate: int = 16000, channels: int = 1) -> Path:
    """Extract normalized PCM WAV via FFmpeg for ASR or vocal separation."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_tool("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst
