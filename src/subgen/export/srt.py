from __future__ import annotations

from pathlib import Path

from subgen.export.metadata import ReleaseMetadata, format_cue_text_for_track
from subgen.post.segment import Cue


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[Cue], out_path: Path, metadata: ReleaseMetadata | None = None) -> Path:
    track = metadata.export_track if metadata else "original"
    lines: list[str] = []
    for cue in cues:
        lines.append(str(cue.index))
        lines.append(f"{_fmt_srt_time(cue.start)} --> {_fmt_srt_time(cue.end)}")
        lines.append(format_cue_text_for_track(cue, track))
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
