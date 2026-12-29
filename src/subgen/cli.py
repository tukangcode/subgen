from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from subgen.asr.reinforce import find_repair_windows, reinforce_audio_windows, reinforce_text_polish
from subgen.asr.remote_gpu import check_remote_gpu
from subgen.config import SubgenConfig
from subgen.export.metadata import ReleaseMetadata
from subgen.lyrics.online import search_lrclib
from subgen.pipeline import cues_from_dicts, export_cues, run_pipeline, run_post_and_export
from subgen.translate.translator import translate_cues
from subgen.utils.cache import StageCache, clean_all_cache, clean_job_cache, clean_models_and_pip, list_cached_jobs
from subgen.utils.hardware import detect_hardware
from subgen.utils.paths import CACHE_DIR, configure_portable_env, from_portable_rel


def _cmd_doctor(_args: argparse.Namespace) -> int:
    hw = detect_hardware()
    print(json.dumps(hw.to_dict(), indent=2))
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from subgen.gui.server import launch_gui

    launch_gui(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def _cmd_tui(_args: argparse.Namespace) -> int:
    from subgen.tui.app import launch_tui

    return launch_tui()


def _cmd_run(args: argparse.Namespace) -> int:
    overrides = {
        "model_size": args.model,
        "language": args.lang,
        "task": args.task,
        "speed_profile": args.speed,
        "beam_size": args.beam_size,
        "word_timestamps": False if args.no_word_timestamps else None,
        "use_vad": args.vad,
        "vocal_chunking": args.chunked,
        "asr_backend": args.backend,
        "compute_type": args.compute_type,
        "formats": [x.strip() for x in args.formats.split(",") if x.strip()] if args.formats else None,
        "max_cpl": args.max_cpl,
        "max_cps": args.max_cps,
        "separator": args.separator,
        "initial_prompt": args.prompt,
        "cache_dir": args.cache_dir,
    }
    cfg = SubgenConfig.from_preset(args.mode, overrides=overrides)
    result = run_pipeline(
        input_path=Path(args.input),
        cfg=cfg,
        out_dir=Path(args.out) if args.out else None,
        lyrics_path=Path(args.lyrics) if args.lyrics else None,
        force=args.force,
    )
    summary = {k: v for k, v in result.items() if k != "cues"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_reexport(args: argparse.Namespace) -> int:
    cfg = SubgenConfig.from_preset(
        args.mode,
        overrides={
            "formats": [x.strip() for x in args.formats.split(",") if x.strip()] if args.formats else None,
            "max_cpl": args.max_cpl,
            "max_cps": args.max_cps,
            "cache_dir": args.cache_dir,
        },
    )
    cache = StageCache(Path(cfg.cache_dir), args.job_id)
    if args.track:
        if not cache.exists("edited_cues.json"):
            print(f"No edited_cues.json found for job_id={args.job_id}", file=sys.stderr)
            return 1
        cues = cues_from_dicts(cache.read_json("edited_cues.json"))
        metadata = ReleaseMetadata(export_track=args.track)
        outputs = export_cues(cues, Path(args.out), args.stem or args.job_id, cfg.formats, metadata=metadata)
        print(json.dumps({"cues_count": len(cues), "outputs": [str(p) for p in outputs]}, ensure_ascii=False))
        return 0
    if not cache.exists("transcript_raw.json"):
        print(f"No cached transcript_raw.json found for job_id={args.job_id}", file=sys.stderr)
        return 1
    transcript = cache.read_json("transcript_raw.json")
    result = run_post_and_export(transcript, cfg, Path(args.out), args.stem or args.job_id)
    summary = {k: v for k, v in result.items() if k != "cues"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    cache_root = Path(args.cache_dir)
    if args.list:
        print(json.dumps(list_cached_jobs(cache_root), ensure_ascii=False, indent=2))
        return 0
    if args.job:
        res = clean_job_cache(args.job, cache_root=cache_root, audio_only=args.audio_only)
        print(json.dumps(res, indent=2))
        return 0
    out: dict = {}
    if args.all or args.audio_only:
        out["cache"] = clean_all_cache(cache_root=cache_root, audio_only=args.audio_only)
    if args.models:
        out["models"] = clean_models_and_pip(include_models=True, include_pip_cache=True)
    if not out:
        out["cache"] = clean_all_cache(cache_root=cache_root, audio_only=False)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_lyrics(args: argparse.Namespace) -> int:
    results = search_lrclib(query=args.query, track_name=args.track or "", artist_name=args.artist or "")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _cmd_remote_test(args: argparse.Namespace) -> int:
    info = check_remote_gpu(url=args.url or None, token=args.token or None)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_reinforce(args: argparse.Namespace) -> int:
    cache = StageCache(Path(args.cache_dir), args.job_id)
    if not cache.exists("edited_cues.json"):
        print(f"No edited_cues.json found for job_id={args.job_id}", file=sys.stderr)
        return 1
    cues = cache.read_json("edited_cues.json")
    qa = cache.read_json("qa_report.json") if cache.exists("qa_report.json") else None
    ref_text = Path(args.lyrics).read_text(encoding="utf-8") if args.lyrics and Path(args.lyrics).exists() else ""

    audio_wav = cache.path("audio_16k.wav")
    if cache.exists("sep_meta.json"):
        meta = cache.read_json("sep_meta.json")
        vp = from_portable_rel(str(meta.get("vocals_path", "")), cache.dir)
        if vp.exists():
            audio_wav = vp

    if args.inspect:
        wins = find_repair_windows(audio_wav, cues, qa=qa)
        print(json.dumps({"windows": wins, "count": len(wins)}, ensure_ascii=False, indent=2))
        return 0

    if args.type == "text":
        res = reinforce_text_polish(cues, provider=args.provider, reference_lyrics=ref_text, language=args.lang)
    else:
        res = reinforce_audio_windows(
            audio_wav, cues, provider=args.provider, mode=args.mode, language=args.lang, qa=qa, reference_lyrics=ref_text
        )
    cache.write_json("edited_cues.json", res["cues"])
    summary = {k: v for k, v in res.items() if k != "cues"}
    summary["cues_count"] = len(res["cues"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_translate(args: argparse.Namespace) -> int:
    cache = StageCache(Path(args.cache_dir), args.job_id)
    if not cache.exists("edited_cues.json"):
        print(f"No edited_cues.json found for job_id={args.job_id}", file=sys.stderr)
        return 1
    cues = cache.read_json("edited_cues.json")
    if args.source_lang == "auto" and cache.exists("cue_language.json"):
        args.source_lang = cache.read_json("cue_language.json")
    res = translate_cues(
        cues=cues,
        target_lang=args.to,
        provider=args.provider,
        source_lang=args.source_lang,
        style=args.style,
        include_romanization=args.romanize,
        title=args.title,
        artist=args.artist,
        model_override=args.model,
    )
    cache.write_json("edited_cues.json", res["cues"])
    summary = {k: v for k, v in res.items() if k != "cues"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="subgen", description="Portable stage-cached video & music subtitle studio")
    sub = p.add_subparsers(dest="command", required=True)

    doc = sub.add_parser("doctor", help="Inspect hardware, FFmpeg, portable paths, and installed ML backends")
    doc.set_defaults(func=_cmd_doctor)

    gui = sub.add_parser("gui", help="Launch local web GUI studio")
    gui.add_argument("--host", default="127.0.0.1")
    gui.add_argument("--port", type=int, default=8765)
    gui.add_argument("--no-browser", action="store_true")
    gui.set_defaults(func=_cmd_gui)

    tui = sub.add_parser("tui", help="Launch interactive terminal UI (Windows & Termux/Android)")
    tui.set_defaults(func=_cmd_tui)

    run = sub.add_parser("run", help="Run subtitle generation pipeline on a video or audio file")
    run.add_argument("input", help="Path to video or audio file")
    run.add_argument("--mode", choices=["fast", "speech", "music"], default="speech")
    run.add_argument("--model", default=None, help="Whisper model (tiny, tiny.en, base, base.en, distil-small.en, small, medium, large-v3, large-v3-turbo)")
    run.add_argument("--speed", choices=["ultra_fast", "fast", "accurate"], default=None, help="Whisper speed profile")
    run.add_argument("--beam-size", type=int, default=None, help="Decoder beam size (1=greedy fastest, 5=accurate)")
    run.add_argument("--no-word-timestamps", action="store_true", help="Skip word DTW alignment for ~2x faster CPU speed")
    run.add_argument("--vad", action=argparse.BooleanOptionalAction, default=None, help="Override preset VAD (off for music)")
    run.add_argument("--chunked", action=argparse.BooleanOptionalAction, default=None, help="Split long songs on RMS valleys")
    run.add_argument("--backend", choices=["auto", "faster_whisper", "whisper_cpp", "gemini", "groq", "remote_gpu"], default=None)
    run.add_argument("--compute-type", choices=["int8", "float16", "float32"], default=None)
    run.add_argument("--lang", default=None, help="Language code (auto, en, ja, ru, id, es, zh, ...)")
    run.add_argument("--task", choices=["transcribe", "translate"], default="transcribe", help="Whisper task (translate = offline audio->English)")
    run.add_argument("--formats", default=None, help="Comma-separated formats: srt,vtt,ass,lrc,json")
    run.add_argument("--separator", choices=["none", "ffmpeg_bandpass", "mdx_onnx", "demucs"], default=None)
    run.add_argument("--prompt", default=None, help="Optional Whisper initial prompt / glossary / lyrics hint")
    run.add_argument("--lyrics", default=None, help="Optional known lyrics .txt for forced alignment")
    run.add_argument("--out", default=None, help="Output directory (defaults to input folder)")
    run.add_argument("--max-cpl", type=int, default=None)
    run.add_argument("--max-cps", type=float, default=None)
    run.add_argument("--cache-dir", default=str(CACHE_DIR))
    run.add_argument("--force", action="store_true", help="Re-run all cached stages")
    run.set_defaults(func=_cmd_run)

    reexp = sub.add_parser("reexport", help="Re-filter, re-segment, and re-export from cached job")
    reexp.add_argument("job_id")
    reexp.add_argument("--mode", choices=["speech", "music"], default="speech")
    reexp.add_argument("--formats", default="srt,vtt,json")
    reexp.add_argument("--out", default=".")
    reexp.add_argument("--stem", default=None)
    reexp.add_argument("--track", choices=["original", "translation", "bilingual", "trilingual"],
                       help="Export saved edits and translations instead of re-segmenting raw ASR")
    reexp.add_argument("--max-cpl", type=int, default=None)
    reexp.add_argument("--max-cps", type=float, default=None)
    reexp.add_argument("--cache-dir", default=str(CACHE_DIR))
    reexp.set_defaults(func=_cmd_reexport)

    cln = sub.add_parser("clean", help="Inspect or clean cached stages and downloaded models")
    cln.add_argument("--list", action="store_true", help="List cached jobs and disk usage")
    cln.add_argument("--job", default=None, help="Clean a specific job_id")
    cln.add_argument("--audio-only", action="store_true", help="Delete heavy WAV/stem files but keep transcripts")
    cln.add_argument("--all", action="store_true", help="Delete all cached jobs")
    cln.add_argument("--models", action="store_true", help="Delete downloaded AI models in _runtime/models")
    cln.add_argument("--cache-dir", default=str(CACHE_DIR))
    cln.set_defaults(func=_cmd_clean)

    lyr = sub.add_parser("lyrics-search", help="Search online synced/plain lyrics via LRCLIB")
    lyr.add_argument("query", nargs="?", default="")
    lyr.add_argument("--track", default="")
    lyr.add_argument("--artist", default="")
    lyr.set_defaults(func=_cmd_lyrics)

    rt = sub.add_parser("remote-test", help="Ping configured Remote GPU Worker (Colab / Kaggle / RunPod)")
    rt.add_argument("--url", default="")
    rt.add_argument("--token", default="")
    rt.set_defaults(func=_cmd_remote_test)

    rf = sub.add_parser("reinforce", help="Reinforce a local cached job online (gap/weak audio repair or text polish)")
    rf.add_argument("job_id")
    rf.add_argument("--type", choices=["audio", "text"], default="audio")
    rf.add_argument("--provider", choices=["gemini", "groq", "remote_gpu", "openai"], default="gemini")
    rf.add_argument("--mode", choices=["fast", "speech", "music"], default="music")
    rf.add_argument("--lang", default="auto")
    rf.add_argument("--lyrics", default="")
    rf.add_argument("--inspect", action="store_true", help="Only list detected gaps & low-confidence windows")
    rf.add_argument("--cache-dir", default=str(CACHE_DIR))
    rf.set_defaults(func=_cmd_reinforce)

    tr = sub.add_parser("translate", help="AI-translate cached cues (Gemini / OpenRouter / OpenAI / OpenCode CLI)")
    tr.add_argument("job_id")
    tr.add_argument("--to", default="en", help="Target language code (en, id, ja, ru, es, zh, ...)")
    tr.add_argument("--provider", choices=["gemini", "openrouter", "openai", "opencode"], default="gemini")
    tr.add_argument("--source-lang", default="auto")
    tr.add_argument("--style", choices=["song_lyrics", "natural_subtitles", "literal"], default="song_lyrics")
    tr.add_argument("--romanize", action="store_true", help="Also generate Romaji / Pinyin / Cyrillic Latin reading")
    tr.add_argument("--model", default="", help="Optional model override (OpenRouter / OpenCode)")
    tr.add_argument("--title", default="")
    tr.add_argument("--artist", default="")
    tr.add_argument("--cache-dir", default=str(CACHE_DIR))
    tr.set_defaults(func=_cmd_translate)

    return p


def main(argv: list[str] | None = None) -> int:
    configure_portable_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
