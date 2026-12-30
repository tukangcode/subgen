from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from subgen.asr.align import align_known_lyrics
from subgen.asr.transcribe import transcribe_audio
from subgen.asr.vad import detect_speech_windows
from subgen.config import SubgenConfig
from subgen.export.ass import write_ass
from subgen.export.json_io import write_json
from subgen.export.lrc import write_lrc
from subgen.export.metadata import ReleaseMetadata
from subgen.export.srt import write_srt
from subgen.export.vtt import write_vtt
from subgen.media.ingest import extract_wav, probe_media
from subgen.media.separate import effective_separator_name, separate_vocals
from subgen.post.filter import filter_segments
from subgen.post.qa import build_qa_report
from subgen.post.segment import Cue, build_cues
from subgen.utils.cache import StageCache, file_fingerprint
from subgen.utils.paths import from_portable_rel, to_portable_rel

ProgressCallback = Callable[[str, int, str], None]


def export_cues(
    cues: list[Cue],
    out_dir: Path,
    stem: str,
    formats: list[str],
    qa: dict[str, Any] | None = None,
    metadata: ReleaseMetadata | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        f = fmt.lower().strip()
        if f == "srt":
            written.append(write_srt(cues, out_dir / f"{stem}.srt", metadata=metadata))
        elif f == "vtt":
            written.append(write_vtt(cues, out_dir / f"{stem}.vtt", metadata=metadata))
        elif f == "ass":
            written.append(write_ass(cues, out_dir / f"{stem}.ass", metadata=metadata))
        elif f == "lrc":
            written.append(write_lrc(cues, out_dir / f"{stem}.lrc", metadata=metadata))
        elif f == "json":
            written.append(write_json(cues, out_dir / f"{stem}.json", qa=qa, metadata=metadata))
        else:
            raise ValueError(f"Unsupported export format: {fmt}")
    return written


def cues_from_dicts(items: list[dict[str, Any]]) -> list[Cue]:
    cues: list[Cue] = []
    for i, item in enumerate(items, start=1):
        start = round(max(0.0, float(item.get("start", 0.0))), 3)
        end = round(max(start + 0.1, float(item.get("end", start + 1.0))), 3)
        cues.append(
            Cue(
                index=i,
                start=start,
                end=end,
                text=str(item.get("text", "")).strip(),
                words=list(item.get("words") or []),
                translation=str(item.get("translation", "")).strip(),
                romanization=str(item.get("romanization", "")).strip(),
            )
        )
    return cues


def run_post_and_export(
    transcript: dict[str, Any],
    cfg: SubgenConfig,
    out_dir: Path,
    stem: str,
    cache: StageCache | None = None,
    metadata: ReleaseMetadata | None = None,
) -> dict[str, Any]:
    raw_segments = transcript.get("segments", [])
    kept, dropped = filter_segments(raw_segments, cfg)
    audio = cache.path("audio_16k.wav") if cache and cache.exists("audio_16k.wav") else None
    cues = build_cues(kept, cfg, audio_wav=audio)
    if not cues:
        raise RuntimeError(f"No usable cues after filtering ({len(dropped)} dropped). Check mode and audio quality.")
    qa = build_qa_report(cues, dropped, cfg)

    if cache is not None:
        cache.write_json("cue_language.json", transcript.get("language", cfg.language))
        cache.write_json("filtered_dropped.json", dropped)
        cache.write_json("qa_report.json", qa)
        cache.write_json("edited_cues.json", [asdict(c) for c in cues])

    written = export_cues(cues, out_dir, stem, cfg.formats, qa=qa, metadata=metadata)
    return {
        "cues_count": len(cues),
        "cues": [asdict(c) for c in cues],
        "dropped": len(dropped),
        "qa": qa,
        "language": transcript.get("language", cfg.language),
        "outputs": [str(p) for p in written],
    }


def _config_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def run_pipeline(
    input_path: Path,
    cfg: SubgenConfig,
    out_dir: Path | None = None,
    lyrics_path: Path | None = None,
    metadata: ReleaseMetadata | None = None,
    force: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    def _report(stage: str, pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, pct, msg)

    input_path = input_path.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    if lyrics_path is None:
        cfg.validate_asr()
    job_id = file_fingerprint(input_path)
    cache = StageCache(Path(cfg.cache_dir), job_id)
    target_dir = (out_dir or input_path.parent).resolve()

    # Stage 1: Probe & extract WAV
    _report("ingest", 10, f"Probing & extracting audio from {input_path.name}...")
    if force or not cache.exists("media_info.json"):
        info = probe_media(input_path)
        cache.write_json("media_info.json", info.__dict__)
    else:
        info = cache.read_json("media_info.json")

    raw_wav = cache.path("audio_16k.wav")
    if force or not cache.exists("audio_16k.wav"):
        extract_wav(input_path, raw_wav, sample_rate=16000, channels=1)

    # Stage 2: Optional vocal separation (config-aware & drive-letter-portable cache!)
    asr_wav = raw_wav
    # Skip local vocal separation if sending directly to Remote GPU (the remote GPU runs BS-RoFormer/Demucs!)
    run_local_sep = cfg.separate_vocals and cfg.separator != "none" and cfg.asr_backend != "remote_gpu"
    actual_sep, sep_warn = effective_separator_name(cfg.separator) if run_local_sep else ("none", None)
    sep_key = _config_hash(
        {
            "separate_vocals": run_local_sep,
            "separator": actual_sep if run_local_sep else "none",
            "mdx_model": cfg.mdx_model,
            "demucs_model": cfg.demucs_model,
            "demucs_shifts": cfg.demucs_shifts,
        }
    )
    if run_local_sep:
        if sep_warn:
            _report("separate", 26, sep_warn)
        else:
            _report("separate", 28, f"Isolating vocals ({actual_sep})...")
        sep_dir = cache.path("separated")
        sep_meta_name = "sep_meta.json"
        reused_sep = False
        if not force and cache.exists(sep_meta_name):
            try:
                sep_meta = cache.read_json(sep_meta_name)
                cand = from_portable_rel(str(sep_meta.get("vocals_path", "")), cache.dir)
                if sep_meta.get("sep_key") == sep_key and cand.exists():
                    asr_wav = cand
                    reused_sep = True
            except Exception:
                pass
        if not reused_sep:
            asr_wav = separate_vocals(
                raw_wav,
                sep_dir,
                separator=cfg.separator,
                demucs_model=cfg.demucs_model,
                mdx_model=cfg.mdx_model,
                shifts=cfg.demucs_shifts,
            )
            rel_vocals = to_portable_rel(asr_wav, cache.dir)
            cache.write_json(sep_meta_name, {"sep_key": sep_key, "vocals_path": rel_vocals})
            cache.path("vocals_path.txt").write_text(rel_vocals, encoding="utf-8")

    # Stage 3: Optional VAD metadata
    if cfg.asr_backend != "remote_gpu" and cfg.use_vad and (force or not cache.exists("vad_segments.json")):
        _report("vad", 40, "Checking speech/vocal activity windows...")
        windows = detect_speech_windows(
            asr_wav,
            threshold=cfg.vad_threshold,
            min_speech_ms=cfg.vad_min_speech_ms,
            min_silence_ms=cfg.vad_min_silence_ms,
            pad_ms=cfg.vad_pad_ms,
        )
        cache.write_json("vad_segments.json", windows)

    # Stage 4: Transcription or known-lyrics alignment (config-aware cache!)
    asr_key = _config_hash(
        {
            "decoder_rev": 3,
            "mode": cfg.mode,
            "compute_type": cfg.compute_type,
            "remote_separation": cfg.asr_backend == "remote_gpu" and cfg.separate_vocals,
            "vad_min_speech_ms": cfg.vad_min_speech_ms,
            "vad_min_silence_ms": cfg.vad_min_silence_ms,
            "vad_pad_ms": cfg.vad_pad_ms,
            "model_size": cfg.model_size,
            "language": cfg.language,
            "task": cfg.task,
            "asr_backend": cfg.asr_backend,
            "speed_profile": cfg.speed_profile,
            "beam_size": cfg.beam_size,
            "best_of": cfg.best_of,
            "word_timestamps": cfg.word_timestamps,
            "vocal_chunking": cfg.vocal_chunking,
            "use_vad": cfg.use_vad,
            "vad_threshold": cfg.vad_threshold,
            "sep_key": sep_key,
            "initial_prompt": cfg.initial_prompt or "",
            "lyrics_path": str(lyrics_path.resolve()) if lyrics_path else "",
        }
    )
    transcript_name = "transcript_aligned.json" if lyrics_path else "transcript_raw.json"
    cached_transcript: dict[str, Any] | None = None
    if not force and cache.exists(transcript_name):
        try:
            cand_tr = cache.read_json(transcript_name)
            if cand_tr.get("asr_key") == asr_key and len(cand_tr.get("segments", [])) > 0:
                cached_transcript = cand_tr
        except Exception:
            cached_transcript = None

    if cached_transcript is None:
        if lyrics_path is not None:
            _report("align", 55, "Running forced alignment against known lyrics...")
            transcript = align_known_lyrics(asr_wav, lyrics_path, language=cfg.language)
        else:
            _report(
                "transcribe",
                55,
                f"Running Whisper ({cfg.model_size}, {cfg.language}, speed={cfg.speed_profile}, beam={cfg.beam_size}, vad={cfg.use_vad})...",
            )
            transcript = transcribe_audio(
                asr_wav,
                cfg,
                progress_cb=lambda p, m: _report("transcribe", p, m),
            )
        if not transcript.get("segments"):
            raise RuntimeError(
                "No segments detected. Check audio, language and model. For songs, try Music with VAD off. "
                "For Remote GPU, restart the updated worker."
            )
        transcript["asr_key"] = asr_key
        if lyrics_path is None and cfg.task == "translate":
            transcript["source_language"] = transcript.get("language", cfg.language)
            transcript["language"] = "en"
        cache.write_json(transcript_name, transcript)
    else:
        _report("transcribe", 75, "Reusing cached transcript (exact settings match)...")
        transcript = cached_transcript

    # Stage 5 & 6: Filter, segment, QA, export
    _report("post", 90, "Filtering hallucinations, segmenting lines, and exporting...")
    result = run_post_and_export(transcript, cfg, target_dir, input_path.stem, cache=cache, metadata=metadata)
    result["job_id"] = job_id
    result["source_path"] = str(input_path)
    result["cache_dir"] = str(cache.dir.resolve())
    _report("done", 100, f"Finished: {result['cues_count']} cues generated.")
    return result
