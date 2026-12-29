from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any


def _compute_rms_envelope(
    audio_wav: Path, frame_ms: int = 200, *, start_s: float = 0.0, duration_s: float | None = None,
) -> tuple[list[float], float]:
    """Compute per-frame RMS energy (0.0..1.0) using pure stdlib wave + math (zero extra deps)."""
    with wave.open(str(audio_wav), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sw != 2 or sr <= 0:
            return [], 0.0
        offset = min(total_frames, max(0, round(start_s * sr)))
        if offset:
            wf.setpos(offset)
        total_frames -= offset
        if duration_s is not None:
            total_frames = min(total_frames, max(0, round(duration_s * sr)))
        step = max(1, int(sr * (frame_ms / 1000.0)))
        energies: list[float] = []
        read = 0
        while read < total_frames:
            raw = wf.readframes(min(step, total_frames - read))
            if not raw:
                break
            n_samples = len(raw) // 2
            if n_samples == 0:
                break
            samples = struct.unpack(f"<{n_samples}h", raw)
            if ch > 1:
                samples = samples[::ch]
            mean_sq = sum(s * s for s in samples) / max(1, len(samples))
            energies.append(math.sqrt(mean_sq) / 32768.0)
            read += step
        return energies, total_frames / float(sr)


def speech_restart_before(audio_wav: Path, boundary: float) -> float | None:
    """Find a sustained onset just before a word following a long pause."""
    try:
        energy, _ = _compute_rms_envelope(audio_wav, 20, start_s=boundary - 1, duration_s=1)
    except (OSError, EOFError, wave.Error):
        return None
    if len(energy) != 50:
        return None
    # The first 400 ms must be quiet. Ignore isolated clicks and weak background noise.
    floor = max(0.01, max(energy[:20]) * 3)
    for i in range(20, len(energy) - 3):
        if min(energy[i:i + 3]) > floor:
            return round(boundary - 1 + i * 0.02, 3)
    return None


def detect_vocal_chunks(
    audio_wav: Path,
    target_chunk_s: float = 22.0,
    max_chunk_s: float = 28.0,
    min_chunk_s: float = 12.0,
    overlap_s: float = 0.6,
) -> list[tuple[float, float]]:
    """Split long audio on local RMS energy valleys strictly within Whisper's 30s native window.

    Keeping every chunk <= 28.5s prevents awkward leftover tail windows and loop collapses.
    """
    frame_ms = 200
    energies, total_dur = _compute_rms_envelope(audio_wav, frame_ms=frame_ms)
    if total_dur <= max_chunk_s or not energies:
        return [(0.0, round(total_dur, 3))]

    frame_s = frame_ms / 1000.0
    chunks: list[tuple[float, float]] = []
    start_s = 0.0

    while start_s < total_dur - 1.0:
        ideal_end = start_s + target_chunk_s
        if total_dur - start_s <= max_chunk_s:
            chunks.append((round(max(0.0, start_s - (overlap_s if chunks else 0.0)), 3), round(total_dur, 3)))
            break

        lo_idx = max(0, int((start_s + min_chunk_s) / frame_s))
        hi_idx = min(len(energies) - 1, int((start_s + max_chunk_s) / frame_s))
        search_lo = max(lo_idx, int((ideal_end - 5.0) / frame_s))
        search_hi = min(hi_idx, int((ideal_end + 5.0) / frame_s))
        if search_lo > search_hi:
            search_lo, search_hi = lo_idx, hi_idx

        # Pick quietest valley near target_chunk_s
        best_idx = min(range(search_lo, search_hi + 1), key=lambda i: energies[i])
        end_s = min(total_dur, (best_idx + 1) * frame_s)
        c_start = max(0.0, start_s - (overlap_s if chunks else 0.0))
        chunks.append((round(c_start, 3), round(end_s, 3)))
        start_s = end_s

    return chunks


def detect_active_audio_gaps(
    audio_wav: Path,
    cues: list[dict[str, Any]],
    min_gap_s: float = 8.0,
    energy_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    """Find long timeline gaps where audio has significant energy yet local ASR produced no cues."""
    frame_ms = 200
    energies, total_dur = _compute_rms_envelope(audio_wav, frame_ms=frame_ms)
    if not energies or total_dur <= min_gap_s:
        return []

    frame_s = frame_ms / 1000.0
    sorted_e = sorted(energies)
    median_e = sorted_e[len(sorted_e) // 2]
    p85_e = sorted_e[int(len(sorted_e) * 0.85)]
    active_thresh = max(0.012, min(median_e, p85_e * energy_ratio))

    ordered = sorted(cues, key=lambda c: float(c.get("start", 0.0)))
    raw_gaps: list[tuple[float, float]] = []

    cursor = 0.0
    for c in ordered:
        s = float(c.get("start", 0.0))
        e = float(c.get("end", s))
        if s - cursor >= min_gap_s:
            raw_gaps.append((cursor, s))
        cursor = max(cursor, e)
    if total_dur - cursor >= min_gap_s:
        raw_gaps.append((cursor, total_dur))

    suspicious: list[dict[str, Any]] = []
    for g_start, g_end in raw_gaps:
        lo = max(0, int(g_start / frame_s))
        hi = min(len(energies), int(g_end / frame_s))
        if hi <= lo:
            continue
        window = energies[lo:hi]
        active_frames = sum(1 for v in window if v >= active_thresh)
        active_frac = active_frames / max(1, len(window))
        if active_frac >= 0.35:
            suspicious.append(
                {
                    "start": round(g_start, 3),
                    "end": round(g_end, 3),
                    "duration_s": round(g_end - g_start, 2),
                    "active_ratio": round(active_frac, 2),
                    "reason": "skipped_active_audio_gap",
                }
            )
    return suspicious
