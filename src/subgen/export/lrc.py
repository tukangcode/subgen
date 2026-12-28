from __future__ import annotations

from pathlib import Path

from subgen.export.metadata import ReleaseMetadata, format_cue_text_for_track
from subgen.post.segment import Cue


def _fmt_lrc_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    m, rem = divmod(cs_total, 6000)
    s, cs = divmod(rem, 100)
    return f"[{m:02d}:{s:02d}.{cs:02d}]"


def write_lrc(cues: list[Cue], out_path: Path, metadata: ReleaseMetadata | None = None) -> Path:
    track = metadata.export_track if metadata else "original"
    lines: list[str] = []
    if metadata:
        if metadata.title:
            lines.append(f"[ti:{metadata.title}]")
        if metadata.artist:
            lines.append(f"[ar:{metadata.artist}]")
        if metadata.album:
            lines.append(f"[al:{metadata.album}]")
        if metadata.author:
            lines.append(f"[by:{metadata.author}]")
        if metadata.language and metadata.language != "und":
            lines.append(f"[la:{metadata.language}]")
        if metadata.version:
            lines.append(f"[ve:{metadata.version}]")
        if lines:
            lines.append("")

    for cue in cues:
        formatted = format_cue_text_for_track(cue, track, sep=" / ")
        flat = formatted.replace("\n", " ").strip()
        lines.append(f"{_fmt_lrc_time(cue.start)}{flat}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
