from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

from subgen.media.ingest import extract_wav
from subgen.utils.paths import MDX_MODELS_DIR, resolve_tool


def _separate_mdx_onnx(
    audio_wav: Path,
    out_dir: Path,
    mdx_model: str = "UVR-MDX-NET-Inst_HQ_3.onnx",
) -> Path | None:
    """Lightweight CPU-friendly neural vocal isolation via audio-separator (ONNX Runtime)."""
    if importlib.util.find_spec("audio_separator") is None:
        return None
    from audio_separator.separator import Separator  # type: ignore[import-not-found]

    MDX_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sep = Separator(
        model_file_dir=str(MDX_MODELS_DIR),
        output_dir=str(out_dir),
        output_format="WAV",
        output_single_stem="Vocals",
    )
    sep.load_model(model_filename=mdx_model)
    out_files = sep.separate(str(audio_wav))
    for item in out_files:
        p = Path(item)
        if not p.is_absolute():
            p = out_dir / p
        if p.exists():
            norm_path = out_dir / "vocals_mdx_16k.wav"
            extract_wav(p, norm_path, sample_rate=16000, channels=1)
            return norm_path
    return None


def effective_separator_name(requested: str) -> tuple[str, str | None]:
    """Return (actual_separator_to_run, optional_warning_note) without silently misleading the user."""
    if requested == "none":
        return "none", None
    if requested == "mdx_onnx":
        if importlib.util.find_spec("audio_separator") is not None:
            return "mdx_onnx", None
        return (
            "ffmpeg_bandpass",
            "MDX-Net ONNX (audio-separator) is not installed — using fast FFmpeg bandpass fallback. "
            "Install MDX-Net ONNX in Tab 5 or use Gemini / Remote GPU for true vocal separation.",
        )
    if requested == "demucs":
        if importlib.util.find_spec("demucs") is not None:
            return "demucs", None
        return (
            "ffmpeg_bandpass",
            "Demucs is not installed — using fast FFmpeg bandpass fallback.",
        )
    return "ffmpeg_bandpass", None


def separate_vocals(
    audio_wav: Path,
    out_dir: Path,
    separator: str = "mdx_onnx",
    demucs_model: str = "htdemucs",
    mdx_model: str = "UVR-MDX-NET-Inst_HQ_3.onnx",
    shifts: int = 0,
) -> Path:
    """Isolate vocals from music.

    Supports:
    - mdx_onnx: Lightweight ONNX Runtime neural vocal separator (best offline CPU option)
    - demucs: PyTorch Demucs vocal isolation
    - ffmpeg_bandpass: Instant zero-dep CPU vocal presence filter fallback
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if separator == "none":
        return audio_wav

    if separator == "mdx_onnx":
        vocal_path = _separate_mdx_onnx(audio_wav, out_dir, mdx_model=mdx_model)
        if vocal_path and vocal_path.exists():
            return vocal_path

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
            norm_path = out_dir / "vocals_demucs_16k.wav"
            extract_wav(vocal_path, norm_path, sample_rate=16000, channels=1)
            return norm_path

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
