from __future__ import annotations

import re
from typing import Any

from subgen.config import SubgenConfig

# Common Whisper phantom outputs emitted on silence or instrumental music
_PHANTOM_PATTERNS = [
    re.compile(r"^(thank(s| you)( very much)? for watching[.!]*)$", re.I),
    re.compile(r"^(subtitles? by .*)$", re.I),
    re.compile(r"^(please subscribe[.!]*)$", re.I),
    re.compile(r"^(music|applause|laughter|♪|\s)+$", re.I),
]

_LOW_CONF_PHANTOMS = re.compile(r"^(thank(s| you)[.!]*|bye[.!]*|you[.!]*)$", re.I)


def _is_phantom(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    return any(p.match(cleaned) for p in _PHANTOM_PATTERNS)


def filter_segments(
    segments: list[dict[str, Any]],
    cfg: SubgenConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove likely hallucinations/loops and return (kept, dropped_with_reason)."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    last_norm = ""
    repeat_run = 0

    for seg in segments:
        text = str(seg.get("text", "")).strip()
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start + 0.5))
        no_speech = float(seg.get("no_speech_prob", 0.0))
        avg_logprob = float(seg.get("avg_logprob", 0.0))
        comp_ratio = float(seg.get("compression_ratio", 1.0))

        reason: str | None = None
        if "start" in seg and "end" in seg and (end - start) < 0.08:
            reason = "micro_glitch"
        elif _is_phantom(text):
            reason = "phantom_text"
        elif _LOW_CONF_PHANTOMS.match(text) and no_speech > 0.6 and avg_logprob < -0.7:
            reason = "phantom_low_conf"
        elif no_speech > cfg.no_speech_prob_max and avg_logprob < cfg.avg_logprob_min:
            reason = "high_no_speech_low_conf"
        elif comp_ratio > cfg.compression_ratio_max:
            reason = "high_compression_ratio"
        else:
            norm = re.sub(r"\W+", " ", text.lower()).strip()
            if norm and norm == last_norm:
                repeat_run += 1
            else:
                last_norm = norm
                repeat_run = 1
            if repeat_run >= cfg.dedupe_repeat_min:
                reason = "consecutive_repetition"

        if reason:
            dropped.append({**seg, "drop_reason": reason})
        else:
            kept.append(seg)

    return kept, dropped
