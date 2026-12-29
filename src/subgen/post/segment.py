from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from subgen.config import SubgenConfig

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CJK_BREAK_CHARS = ("。", "、", "！", "？", "，", "；", " ", "　")


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)
    translation: str = ""
    romanization: str = ""


def _is_cjk_heavy(text: str) -> bool:
    if not text:
        return False
    cjk_count = len(_CJK_RE.findall(text))
    return cjk_count >= max(3, int(len(text) * 0.25))


def _wrap_cjk(text: str, max_cpl: int, max_lines: int) -> str:
    # CJK characters are roughly twice as wide visually as Latin characters
    limit = max(12, min(max_cpl, int(max_cpl * 0.55)))
    clean = text.strip()
    if len(clean) <= limit or max_lines <= 1:
        return clean

    lines: list[str] = []
    rest = clean
    while len(rest) > limit and len(lines) + 1 < max_lines:
        cut = -1
        # Keep short final lines balanced and avoid moving punctuation onto its own line.
        ideal = min(limit, (len(rest) + 1) // 2)
        for i in range(ideal - 1, max(3, ideal // 2), -1):
            if rest[i] in _CJK_BREAK_CHARS:
                cut = i + 1
                break
        if cut <= 0:
            cut = ideal
        while cut < len(rest) and rest[cut] in "。、！？；，」』）】":
            cut += 1
        lines.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        lines.append(rest)
    return "\n".join(lines)


def _wrap_lines(text: str, max_cpl: int, max_lines: int) -> str:
    if _is_cjk_heavy(text):
        return _wrap_cjk(text, max_cpl, max_lines)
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
    """Convert filtered ASR segments into readable, non-overlapping subtitle cues (Latin + Cyrillic + CJK)."""
    max_chars = cfg.max_cpl * cfg.max_lines
    raw_cues: list[Cue] = []

    for seg in segments:
        words = seg.get("words") or []
        text = str(seg.get("text", "")).strip()
        if words and _CJK_RE.search(text):
            # Some engines return only a subset of word timings or split UTF-8 tokens.
            # In that case preserve the complete Japanese text at segment granularity.
            joined = "".join(w["word"] for w in words).strip()
            if joined != text:
                compact = [{**w, "word": w["word"].strip()} for w in words]
                words = compact if "".join(w["word"] for w in compact) == text else []
        if not words:
            if not text:
                continue
            raw_cues.append(
                Cue(
                    index=0,
                    start=float(seg["start"]),
                    end=float(seg["end"]),
                    text=_wrap_lines(text, cfg.max_cpl, cfg.max_lines),
                    translation=str(seg.get("translation", "")).strip(),
                    romanization=str(seg.get("romanization", "")).strip(),
                )
            )
            continue

        buf: list[dict[str, Any]] = []
        for i, w in enumerate(words):
            buf.append(w)
            cur_text = "".join(x["word"] for x in buf).strip()
            eff_limit = max(24, int(max_chars * 0.55)) if _is_cjk_heavy(cur_text) else max_chars
            cur_dur = float(buf[-1]["end"]) - float(buf[0]["start"])
            next_gap = 0.0
            if i + 1 < len(words):
                next_gap = float(words[i + 1]["start"]) - float(w["end"])

            hit_punct = w["word"].rstrip().endswith((".", "?", "!", "。", "？", "！"))
            phrase_end = w["word"].rstrip().endswith(("、", "，", "；"))
            hit_break = (
                (phrase_end and (cur_dur >= cfg.max_duration_s * 0.55 or len(cur_text) >= eff_limit * 0.55))
                or len(cur_text) >= eff_limit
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
