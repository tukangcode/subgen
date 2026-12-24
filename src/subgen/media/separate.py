from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

from subgen.utils.paths import resolve_tool


def separate_vocals(
    audio_wav: Path,
    out_dir: Path,
    separator: str = "demucs",
    demucs_model: str = "htdemucs",
    shifts: int = 0,
) -> Path:
    """Isolate vocals from music. Falls back to FFmpeg vocal bandpass if Demucs isn't installed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if separator == "none":
        return audio_wav

    if separator == "demucs" and importlib.util.find_spec("demucs") is not None:
        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems",
            "vocals",
            "-n",
            demucs_model,
            "--shifts",
            str(shifts),
            "-o",
            str(out_dir),
            str(audio_wav),
        ]
        subprocess.run(cmd, check=True)
        vocal_path = out_dir / demucs_model / audio_wav.stem / "vocals.wav"
        if vocal_path.exists():
            return vocal_path

    # Lightweight CPU fallback: high/low-pass + gentle presence boost for vocal clarity
    fallback_path = out_dir / "vocals_bandpass.wav"
    ffmpeg = resolve_tool("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(audio_wav),
        "-af",
        "highpass=f=120,lowpass=f=7600,equalizer=f=2500:width_type=o:width=1.5:g=3,dynaudnorm",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(fallback_path),
    ]
    subprocess.run(cmd, check=True)
    return fallback_path
