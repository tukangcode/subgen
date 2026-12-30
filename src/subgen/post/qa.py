from __future__ import annotations

from typing import Any

from subgen.config import SubgenConfig
from subgen.post.segment import Cue


def build_qa_report(
    cues: list[Cue],
    dropped_segments: list[dict[str, Any]],
    cfg: SubgenConfig,
) -> dict[str, Any]:
    """Flag cues that need human review (fast CPS, long lines, low-confidence words, overlaps)."""
    warnings: list[dict[str, Any]] = []
    prev_end = -1.0

    for cue in cues:
        dur = max(0.001, cue.end - cue.start)
        flat_text = cue.text.replace("\n", " ")
        cps = len(flat_text) / dur

        if cue.start < prev_end:
            warnings.append({"cue": cue.index, "type": "overlap", "detail": f"{cue.start} < {prev_end}"})
        if cps > cfg.max_cps:
            warnings.append({"cue": cue.index, "type": "high_cps", "detail": f"{cps:.1f} > {cfg.max_cps}"})
        if dur < cfg.min_duration_s:
            warnings.append({"cue": cue.index, "type": "short_cue", "detail": f"{dur:.2f}s"})
        if cue.words:
            if cue.words[0].get("estimated_start"):
                warnings.append({
                    "cue": cue.index, "type": "estimated_start",
                    "detail": f"Check Japanese onset near {cue.start:.2f}s after a long VAD pause.",
                })
            low_words = [w["word"].strip() for w in cue.words if float(w.get("prob", 1.0)) < 0.45]
            if low_words:
                warnings.append(
                    {"cue": cue.index, "type": "low_confidence", "detail": ", ".join(low_words[:5])}
                )
        prev_end = cue.end

    return {
        "total_cues": len(cues),
        "dropped_segments": len(dropped_segments),
        "warning_count": len(warnings),
        "warnings": warnings,
    }
