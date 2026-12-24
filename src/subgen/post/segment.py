from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from subgen.config import SubgenConfig


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)


def _wrap_lines(text: str, max_cpl: int, max_lines: int) -> str:
    words = text.split()
    if not words:
        return ""
    lines: list[str] = []
    current = words[0]
    for w in words[1:]:
        candidate = f"{current} {w}"
        if len(candidate) <= max_cpl or len(lines) + 1 >= max_lines:
            current = candidate
        else:
            lines.append(current)
            current = w
    lines.append(current)
    return "\n".join(lines)


def build_cues(segments: list[dict[str, Any]], cfg: SubgenConfig) -> list[Cue]:
    """Convert filtered ASR segments into readable, non-overlapping subtitle cues."""
    max_chars = cfg.max_cpl * cfg.max_lines
    raw_cues: list[Cue] = []

    for seg in segments:
        words = seg.get("words") or []
        if not words:
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            raw_cues.append(
                Cue(
                    index=0,
                    start=float(seg["start"]),
                    end=float(seg["end"]),
                    text=_wrap_lines(text, cfg.max_cpl, cfg.max_lines),
                )
            )
            continue

        buf: list[dict[str, Any]] = []
        for i, w in enumerate(words):
            buf.append(w)
            cur_text = "".join(x["word"] for x in buf).strip()
            cur_dur = float(buf[-1]["end"]) - float(buf[0]["start"])
            next_gap = 0.0
            if i + 1 < len(words):
                next_gap = float(words[i + 1]["start"]) - float(w["end"])

            hit_punct = w["word"].rstrip().endswith((".", "?", "!", "。", "？", "！"))
            hit_break = (
                len(cur_text) >= max_chars
                or cur_dur >= cfg.max_duration_s
                or next_gap >= cfg.max_pause_break_s
                or (hit_punct and cur_dur >= cfg.min_duration_s)
            )
            if hit_break and cur_text:
                raw_cues.append(
                    Cue(
                        index=0,
                        start=float(buf[0]["start"]),
                        end=float(buf[-1]["end"]),
                        text=_wrap_lines(cur_text, cfg.max_cpl, cfg.max_lines),
                        words=list(buf),
                    )
                )
                buf = []

        if buf:
            cur_text = "".join(x["word"] for x in buf).strip()
            if cur_text:
                raw_cues.append(
                    Cue(
                        index=0,
                        start=float(buf[0]["start"]),
                        end=float(buf[-1]["end"]),
                        text=_wrap_lines(cur_text, cfg.max_cpl, cfg.max_lines),
                        words=list(buf),
                    )
                )

    # Enforce monotonic non-overlapping timestamps and min_gap_ms
    min_gap_s = cfg.min_gap_ms / 1000.0
    final: list[Cue] = []
    for cue in raw_cues:
        start = max(0.0, cue.start)
        end = max(start + cfg.min_duration_s * 0.25, cue.end)
        if final:
            prev = final[-1]
            if start < prev.end + min_gap_s:
                if prev.end - prev.start > min_gap_s + 0.3:
                    prev.end = max(prev.start + 0.25, start - min_gap_s)
                else:
                    start = prev.end + min_gap_s
                    end = max(start + 0.25, end)
        cue.start = round(start, 3)
        cue.end = round(end, 3)
        cue.index = len(final) + 1
        final.append(cue)

    return final
