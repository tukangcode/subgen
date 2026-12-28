from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any


def compute_waveform_peaks(audio_wav: Path, bins: int = 1000) -> dict[str, Any]:
    """Compute downsampled normalized peak amplitudes (0.0..1.0) from PCM16 WAV using pure stdlib."""
    bins = max(100, min(4000, int(bins)))
    with wave.open(str(audio_wav), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sr <= 0 or total_frames <= 0 or sw != 2:
            return {"duration_s": 0.0, "peaks": []}

        duration_s = total_frames / float(sr)
        frames_per_bin = max(1, total_frames // bins)
        peaks: list[float] = []

        # Read in bin-sized chunks; stride inside large chunks for fast 2-core CPU speed
        stride = max(1, frames_per_bin // 160)
        read = 0
        while read < total_frames and len(peaks) < bins:
            n_read = min(frames_per_bin, total_frames - read)
            raw = wf.readframes(n_read)
            if not raw:
                break
            read += n_read
            n_samples = len(raw) // 2
            if n_samples == 0:
                peaks.append(0.0)
                continue
            samples = struct.unpack(f"<{n_samples}h", raw)
            step = max(1, ch * stride)
            max_abs = 0
            for idx in range(0, len(samples), step):
                v = abs(samples[idx])
                if v > max_abs:
                    max_abs = v
            peaks.append(round(min(1.0, max_abs / 32768.0), 3))

        # Soft normalize so quiet vocals remain clearly visible on the timeline
        max_peak = max(peaks) if peaks else 0.0
        if max_peak > 0.05:
            scale = 1.0 / max_peak
            peaks = [round(min(1.0, p * scale), 3) for p in peaks]

        return {"duration_s": round(duration_s, 3), "bins": len(peaks), "peaks": peaks}
