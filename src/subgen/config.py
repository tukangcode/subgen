from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from subgen.utils.paths import CACHE_DIR, PROJECT_ROOT, configure_portable_env

DEFAULT_CONFIGS_DIR = PROJECT_ROOT / "configs"
if not DEFAULT_CONFIGS_DIR.is_dir():
    DEFAULT_CONFIGS_DIR = Path(__file__).parent / "configs"
configure_portable_env()

SPEED_PROFILES: dict[str, dict[str, Any]] = {
    "ultra_fast": {
        "beam_size": 1,
        "best_of": 1,
        "word_timestamps": False,
        "temperature": 0.0,
    },
    "fast": {
        "beam_size": 1,
        "best_of": 1,
        "word_timestamps": True,
        "temperature": 0.0,
    },
    "accurate": {
        "beam_size": 5,
        "best_of": 5,
        "word_timestamps": True,
        "temperature": 0.0,
    },
}


@dataclass
class SubgenConfig:
    mode: str = "speech"
    model_size: str = "base"
    compute_type: str = "int8"
    language: str = "auto"
    task: str = "transcribe"  # transcribe | translate (offline Whisper -> English)
    asr_backend: str = "auto"  # auto | faster_whisper | whisper_cpp | groq | gemini | remote_gpu
    speed_profile: str = "fast"  # ultra_fast | fast | accurate
    beam_size: int = 1
    best_of: int = 1
    word_timestamps: bool = True
    temperature: float = 0.0
    cpu_threads: int = 0  # 0 = auto detect CPU cores
    vocal_chunking: bool = False  # split long music on RMS valleys so verses aren't skipped
    initial_prompt: str | None = None

    separate_vocals: bool = False
    separator: str = "none"  # none | ffmpeg_bandpass | mdx_onnx | demucs
    mdx_model: str = "UVR-MDX-NET-Inst_HQ_3.onnx"
    demucs_model: str = "htdemucs"
    demucs_shifts: int = 0

    use_vad: bool = True
    vad_threshold: float = 0.5
    vad_min_speech_ms: int = 250
    vad_min_silence_ms: int = 500
    vad_pad_ms: int = 200

    no_speech_prob_max: float = 0.65
    avg_logprob_min: float = -1.1
    compression_ratio_max: float = 2.4
    dedupe_repeat_min: int = 3

    max_cpl: int = 42
    max_lines: int = 2
    max_cps: float = 18.0
    min_duration_s: float = 0.9
    max_duration_s: float = 6.0
    min_gap_ms: int = 80
    max_pause_break_s: float = 0.7

    formats: list[str] = field(default_factory=lambda: ["srt", "vtt", "json"])
    cache_dir: str = field(default_factory=lambda: str(CACHE_DIR))

    def __post_init__(self) -> None:
        if (self.language or "").lower().strip() in ("ja", "jp", "japanese", "ja-jp", "ja_jp"):
            self.language = "ja"

    def validate_asr(self) -> None:
        if self.task not in ("transcribe", "translate"):
            raise ValueError(f"Unsupported Whisper task: {self.task}")
        if self.asr_backend in ("gemini", "groq"):
            if self.task == "translate":
                raise ValueError("Use Transcribe with this API, then AI Translation in the editor.")
            return
        english_only = self.model_size.endswith(".en") or self.model_size.startswith("distil-")
        if english_only and (self.language not in ("auto", "en", "", None) or self.task == "translate"):
            raise ValueError(f"{self.model_size} is English-only. Choose a multilingual model such as small or large-v3.")
        if self.task == "translate" and self.model_size in ("turbo", "large-v3-turbo"):
            raise ValueError("Turbo cannot translate to English. Choose medium or large-v3, or Transcribe and use AI Translation.")

    @classmethod
    def from_preset(cls, mode: str, overrides: dict[str, Any] | None = None) -> "SubgenConfig":
        preset_path = DEFAULT_CONFIGS_DIR / f"{mode}.yaml"
        data: dict[str, Any] = {}
        if preset_path.exists():
            import yaml

            data = yaml.safe_load(preset_path.read_text(encoding="utf-8")) or {}
        elif preset_path.with_suffix(".json").exists():
            data = json.loads(preset_path.with_suffix(".json").read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid preset: {mode}")

        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}

        # Apply speed profile defaults first, then let explicit overrides win
        req_profile = (overrides or {}).get("speed_profile") or filtered.get("speed_profile")
        if req_profile in SPEED_PROFILES:
            filtered["speed_profile"] = req_profile
            for k, v in SPEED_PROFILES[req_profile].items():
                if k not in filtered or (overrides and "speed_profile" in overrides):
                    filtered[k] = v

        if overrides:
            for k, v in overrides.items():
                if v is not None and k in valid_names:
                    filtered[k] = v
        if overrides and overrides.get("separator") and overrides.get("separate_vocals") is None:
            filtered["separate_vocals"] = overrides["separator"] != "none"
        return cls(**filtered)
