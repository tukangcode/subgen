from __future__ import annotations

import subprocess
from pathlib import Path

from subgen.export.metadata import ReleaseMetadata
from subgen.utils.paths import resolve_tool


def mux_softsub(
    media_path: Path,
    subtitle_path: Path,
    out_path: Path,
    metadata: ReleaseMetadata | None = None,
) -> Path:
    """Losslessly mux finalized subtitles + release metadata into an .mkv or .mp4 container."""
    ffmpeg = resolve_tool("ffmpeg") or "ffmpeg"
    meta = metadata or ReleaseMetadata()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ext = out_path.suffix.lower()
    sub_codec = "mov_text" if ext == ".mp4" else "copy"

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-i",
        str(subtitle_path),
        "-map",
        "0",
        "-map",
        "1:0",
        "-c",
        "copy",
        "-c:s",
        sub_codec,
    ]
    if meta.title:
        cmd += ["-metadata", f"title={meta.title}"]
    if meta.artist:
        cmd += ["-metadata", f"artist={meta.artist}"]
    if meta.album:
        cmd += ["-metadata", f"album={meta.album}"]
    if meta.year:
        cmd += ["-metadata", f"date={meta.year}"]
    if meta.comment:
        cmd += ["-metadata", f"comment={meta.comment}"]
    if meta.language and meta.language != "und":
        cmd += ["-metadata:s:s:0", f"language={meta.language}"]
    if meta.title:
        cmd += ["-metadata:s:s:0", f"title={meta.title}"]

    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)
    return out_path
