from __future__ import annotations

from pathlib import Path
from typing import Any


def align_known_lyrics(audio_wav: Path, lyrics_path: Path, language: str = "auto") -> dict[str, Any]:
    """Phase 2 hook: align user-provided lyrics directly to isolated vocals via stable-ts."""
    try:
        import stable_whisper  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Known-lyrics forced alignment requires stable-ts. Run: pip install -e \".[align]\""
        ) from exc

    text = lyrics_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Lyrics file is empty: {lyrics_path}")

    model = stable_whisper.load_model("base")
    lang = None if language in ("auto", "", None) else language
    result = model.align(str(audio_wav), text, language=lang)
    return result.to_dict()
