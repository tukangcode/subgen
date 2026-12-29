from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from subgen.asr.cloud import call_llm_json, slice_audio_segment, transcribe_gemini, transcribe_groq
from subgen.asr.remote_gpu import transcribe_remote_gpu
from subgen.config import SubgenConfig
from subgen.media.chunking import detect_active_audio_gaps


def find_repair_windows(
    audio_wav: Path,
    cues: list[dict[str, Any]],
    qa: dict[str, Any] | None = None,
    min_gap_s: float = 8.0,
    pad_s: float = 1.0,
) -> list[dict[str, Any]]:
    """Detect both skipped active-audio gaps AND low-confidence cue clusters to repair online."""
    raw_windows: list[dict[str, Any]] = []

    # 1. Skipped active audio gaps (e.g., 60s verse missed by local Whisper)
    for g in detect_active_audio_gaps(audio_wav, cues, min_gap_s=min_gap_s):
        raw_windows.append(
            {
                "start": max(0.0, float(g["start"]) - pad_s),
                "end": float(g["end"]) + pad_s,
                "reason": f"skipped_gap ({g['duration_s']}s)",
            }
        )

    # 2. Low-confidence cues flagged by QA or word probabilities
    low_cue_ids: set[int] = set()
    if qa and qa.get("warnings"):
        for w in qa["warnings"]:
            if w.get("type") == "low_confidence":
                low_cue_ids.add(int(w["cue"]))

    for idx, c in enumerate(cues, start=1):
        words = c.get("words") or []
        bad_words = sum(1 for w in words if float(w.get("prob", 1.0)) < 0.45)
        is_low = idx in low_cue_ids or (words and bad_words / len(words) >= 0.35)
        if is_low:
            raw_windows.append(
                {
                    "start": max(0.0, float(c["start"]) - pad_s),
                    "end": float(c["end"]) + pad_s,
                    "reason": f"low_confidence (cue #{idx})",
                }
            )

    if not raw_windows:
        return []

    # Merge overlapping/nearby windows so we make minimal, clean API calls
    raw_windows.sort(key=lambda w: w["start"])
    merged: list[dict[str, Any]] = [raw_windows[0]]
    for w in raw_windows[1:]:
        prev = merged[-1]
        if w["start"] <= prev["end"] + 2.5 and (w["end"] - prev["start"]) <= 75.0:
            prev["end"] = max(prev["end"], w["end"])
            if w["reason"] not in prev["reason"]:
                prev["reason"] += f"; {w['reason']}"
        else:
            merged.append(w)

    for m in merged:
        m["start"] = round(m["start"], 3)
        m["end"] = round(m["end"], 3)
        m["duration_s"] = round(m["end"] - m["start"], 2)
    return merged


def reinforce_audio_windows(
    audio_wav: Path,
    cues: list[dict[str, Any]],
    provider: str = "gemini",
    mode: str = "music",
    language: str = "auto",
    qa: dict[str, Any] | None = None,
    reference_lyrics: str = "",
    windows: list[dict[str, Any]] | None = None,
    model_size: str | None = None,
) -> dict[str, Any]:
    """Run targeted online audio reinforcement ONLY on skipped gaps & low-confidence windows."""
    target_windows = windows if windows is not None else find_repair_windows(audio_wav, cues, qa=qa)
    if not target_windows:
        return {
            "repaired_windows": 0,
            "cues": cues,
            "message": "No skipped active gaps or low-confidence windows detected!",
        }

    cfg = SubgenConfig.from_preset(mode, overrides={"language": language, "use_vad": False})
    if provider == "remote_gpu":
        cfg.asr_backend = "remote_gpu"
        cfg.model_size = model_size or "large-v3-turbo"
    repaired_segments: list[dict[str, Any]] = []
    repaired_windows = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for i, win in enumerate(target_windows):
            w_start = float(win["start"])
            w_end = float(win["end"])
            slice_wav = slice_audio_segment(audio_wav, tmp_dir / f"win_{i}.wav", w_start, w_end)

            if provider == "gemini":
                res = transcribe_gemini(slice_wav, cfg, reference_hint=reference_lyrics)
            elif provider == "groq":
                res = transcribe_groq(slice_wav, cfg)
            elif provider == "remote_gpu":
                res = transcribe_remote_gpu(slice_wav, cfg)
            else:
                raise ValueError(f"Unsupported audio reinforcement provider: {provider}")

            before = len(repaired_segments)
            for seg in res.get("segments", []):
                abs_s = round(w_start + float(seg["start"]), 3)
                abs_e = round(min(w_end + 0.5, w_start + float(seg["end"])), 3)
                if not str(seg.get("text", "")).strip():
                    continue
                words = [
                    {
                        "word": w["word"],
                        "start": round(w_start + float(w["start"]), 3),
                        "end": round(w_start + float(w["end"]), 3),
                        "prob": float(w.get("prob", 0.95)),
                    }
                    for w in (seg.get("words") or [])
                ]
                repaired_segments.append(
                    {
                        "start": abs_s,
                        "end": max(abs_s + 0.25, abs_e),
                        "text": str(seg["text"]).strip(),
                        "words": words,
                    }
                )

            if len(repaired_segments) > before:
                repaired_windows.append(win)

    if not repaired_windows:
        return {
            "provider": provider, "repaired_windows": 0, "windows": [], "new_segments": 0,
            "cues": cues, "message": "No usable replacement audio segments. Original cues kept.",
        }

    # Keep local cues that fall OUTSIDE repaired windows, then splice in repaired cues
    def _overlaps_repaired(c: dict[str, Any]) -> bool:
        mid = (float(c["start"]) + float(c["end"])) / 2.0
        return any(float(w["start"]) <= mid <= float(w["end"]) for w in repaired_windows)

    kept_local = [c for c in cues if not _overlaps_repaired(c)]
    combined = kept_local + repaired_segments
    combined.sort(key=lambda x: float(x["start"]))

    final_cues: list[dict[str, Any]] = []
    for idx, c in enumerate(combined, start=1):
        s = round(max(0.0, float(c["start"])), 3)
        e = round(max(s + 0.25, float(c["end"])), 3)
        if final_cues and s < final_cues[-1]["end"]:
            final_cues[-1]["end"] = round(max(final_cues[-1]["start"] + 0.2, s - 0.04), 3)
        final_cues.append(
            {
                **c,
                "index": idx,
                "start": s,
                "end": e,
                "text": str(c["text"]).strip(),
                "words": c.get("words") or [],
            }
        )

    return {
        "provider": provider,
        "repaired_windows": len(repaired_windows),
        "windows": repaired_windows,
        "new_segments": len(repaired_segments),
        "cues": final_cues,
        "message": f"Repaired {len(repaired_windows)} window(s) via {provider} -> {len(final_cues)} total cues.",
    }


def reinforce_text_polish(
    cues: list[dict[str, Any]],
    provider: str = "gemini",
    reference_lyrics: str = "",
    title: str = "",
    artist: str = "",
    language: str = "auto",
) -> dict[str, Any]:
    """Fast text-only LLM pass fixing misheard words, spelling, and punctuation while keeping timestamps."""
    if not cues:
        return {"cues": [], "changed_count": 0, "message": "No cues to polish."}

    compact = [{"index": i + 1, "text": str(c.get("text", ""))} for i, c in enumerate(cues)]
    context_bits = []
    if title:
        context_bits.append(f"Title: {title}")
    if artist:
        context_bits.append(f"Artist: {artist}")
    if language and language not in ("auto", "und"):
        context_bits.append(f"Language: {language}")
    ref_block = f"\nOfficial/reference lyrics (use to fix misheard words):\n{reference_lyrics[:3000]}\n" if reference_lyrics.strip() else ""

    prompt = (
        "Clean up and correct this ASR subtitle draft. Fix obvious misheard words/mondegreens, "
        "spelling, kanji/cyrillic/accents, and punctuation.\n"
        f"{' | '.join(context_bits)}{ref_block}\n"
        "STRICT RULES:\n"
        "1. Keep the EXACT SAME number of items and the EXACT SAME `index` numbers.\n"
        "2. Do NOT merge, split, delete, or reorder lines.\n"
        "3. Keep lines concise and natural for subtitles.\n"
        'Return ONLY JSON: {"items": [{"index": 1, "text": "..."}]}\n\n'
        f"Input cues:\n{json.dumps(compact, ensure_ascii=False)}"
    )

    parsed = call_llm_json(prompt, provider=provider)
    items = parsed.get("items", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    by_idx = {int(it["index"]): str(it["text"]).strip() for it in items if isinstance(it, dict) and "index" in it and "text" in it}

    updated: list[dict[str, Any]] = []
    changed = 0
    for i, c in enumerate(cues, start=1):
        old_txt = str(c.get("text", "")).strip()
        new_txt = by_idx.get(i, old_txt) or old_txt
        if new_txt != old_txt:
            changed += 1
        updated.append(
            {
                **c,
                "index": i,
                "text": new_txt,
                "words": [] if new_txt != old_txt else (c.get("words") or []),
            }
        )

    return {
        "provider": provider,
        "changed_count": changed,
        "cues": updated,
        "message": f"Polished {changed} of {len(updated)} cue(s) via {provider} (timestamps preserved).",
    }
