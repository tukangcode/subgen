from __future__ import annotations

import importlib.util
from pathlib import Path


def detect_speech_windows(
    audio_wav: Path,
    threshold: float = 0.5,
    min_speech_ms: int = 250,
    min_silence_ms: int = 500,
    pad_ms: int = 200,
) -> list[dict[str, float]]:
    """Return list of {start, end} vocal/speech activity windows in seconds.

    Uses Silero VAD if installed; otherwise returns empty list so the caller
    falls back to faster-whisper's built-in Silero VAD filter.
    """
    if importlib.util.find_spec("silero_vad") is None or importlib.util.find_spec("torch") is None:
        return []

    from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

    model = load_silero_vad()
    wav = read_audio(str(audio_wav), sampling_rate=16000)
    raw = get_speech_timestamps(
        wav,
        model,
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=pad_ms,
        return_seconds=True,
    )
    return [{"start": float(w["start"]), "end": float(w["end"])} for w in raw]
