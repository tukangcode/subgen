from __future__ import annotations

import math
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

from subgen.asr.reinforce import find_repair_windows, reinforce_audio_windows, reinforce_text_polish
from subgen.config import SubgenConfig
from subgen.export.metadata import ReleaseMetadata
from subgen.export.mux import mux_softsub
from subgen.lyrics.online import (
    compare_lyrics,
    map_lyrics_to_existing_timings,
    parse_lrc,
    search_lrclib,
)
from subgen.pipeline import cues_from_dicts, export_cues, run_pipeline
from subgen.post.qa import build_qa_report
from subgen.translate.translator import translate_cues
from subgen.utils.cache import (
    StageCache,
    clean_all_cache,
    clean_job_cache,
    clean_models_and_pip,
    file_fingerprint,
    list_cached_jobs,
)
from subgen.tui import settings
from subgen.tui.terminal import (
    BOLD, CYAN, DIM, GREEN, RED, RESET, YELLOW,
    ask as _ask, clip, mobile_output, pause as _pause, seconds, split_line, width as _width,
)
from subgen.utils.paths import (
    CACHE_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    configure_portable_env,
    from_portable_rel,
    is_termux,
    load_secrets,
    RUNTIME_DIR,
    resolve_tool,
    storage_summary,
)

MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".3gp", ".aac", ".m4v", ".amr", ".m4b"}


def _enable_windows_ansi() -> None:
    if os.name == "nt":
        os.system("")


def _clear() -> None:
    print("\033[2J\033[H", end="", flush=True)


def _hr(char: str = "─") -> str:
    return DIM + (char * _width()) + RESET


class SubgenTUI:
    """Interactive Terminal UI designed for both Desktop and Termux/Android."""

    def __init__(self) -> None:
        configure_portable_env()
        _enable_windows_ansi()
        self.job_id: str = ""
        self.source_path: str = ""
        self.mode: str = "speech"
        self.model_size: str = "base"
        self.speed_profile: str = "fast"  # ultra_fast | fast | accurate
        self.beam_size: int = 1
        self.word_timestamps: bool = True
        self.vocal_chunking: bool = False
        self.asr_backend: str = "auto"
        self.language: str = "auto"
        self.task = "transcribe"
        self.use_vad = True
        self.separator: str = "none"
        self.initial_prompt: str = ""
        self.cues: list[dict[str, Any]] = []
        self.undo_stack: list[list[dict[str, Any]]] = []
        self.qa: dict[str, Any] | None = None
        self.reference_lyrics: str = ""
        self.metadata = ReleaseMetadata()
        backend_path = RUNTIME_DIR / "termux_backend"
        self.mobile = is_termux() or backend_path.is_file()
        self.out_dir: Path = mobile_output() if self.mobile else OUTPUT_DIR
        if self.mobile:
            backend = backend_path.read_text().strip() if backend_path.is_file() else ""
            if backend not in ("remote_gpu", "whisper_cpp"):
                backend = "whisper_cpp" if resolve_tool("whisper-cli") else "remote_gpu"
            self._set_backend(backend)

    def _set_backend(self, backend: str) -> None:
        self.asr_backend = backend
        if backend == "whisper_cpp":
            self.model_size = "tiny"
            self.use_vad = self.vocal_chunking = False
            if self.mode == "music":
                self.separator = "ffmpeg_bandpass"
        elif backend == "remote_gpu":
            self.model_size = "small"
            self.use_vad = self.mode != "music"
            self.vocal_chunking = self.mode == "music"
            if self.mode == "music":
                self.separator = "mdx_onnx"

    def _header(self, title: str) -> None:
        _clear()
        tag = "TERMUX" if self.mobile else "TUI"
        print(f"{BOLD}{CYAN}{clip(f'SUBGEN {tag} • {title}')}{RESET}")
        print(clip(f"{self.asr_backend} / {self.model_size} / {self.mode}"))
        if self.source_path or self.cues:
            print(clip(f"{len(self.cues)} cues • {Path(self.source_path).name}"))
        print(_hr())

    def _new_source(self, path: str) -> None:
        self.source_path = path
        self.job_id = self.initial_prompt = self.reference_lyrics = ""
        self.cues = []
        self.undo_stack.clear()
        self.qa = None
        self.metadata = ReleaseMetadata(title=Path(path).stem)

    def _push_undo(self) -> None:
        self.undo_stack.append([dict(c) for c in self.cues])
        if len(self.undo_stack) > 25:
            self.undo_stack.pop(0)

    def _scan_media(self) -> list[Path]:
        roots = []
        if self.mobile:
            roots.extend(Path.home() / "storage" / name for name in ("downloads", "movies", "music"))
            roots.extend(Path("/sdcard") / name for name in ("Download", "Movies", "Music"))
        roots.extend((Path.cwd(), PROJECT_ROOT.parent, OUTPUT_DIR))
        found: list[Path] = []
        seen: set[str] = set()
        for r in roots:
            if not r.exists():
                continue
            try:
                for p in sorted(r.iterdir(), key=lambda f: f.name.casefold()):
                    if p.suffix.lower() in MEDIA_EXTS and p.is_file():
                        k = str(p.resolve())
                        if k not in seen:
                            seen.add(k)
                            found.append(Path(k))
                            if len(found) == 25:
                                return found
            except OSError:
                pass
        return found[:25]

    def _pick_media(self) -> bool:
        nearby = self._scan_media()
        for i, path in enumerate(nearby, 1):
            print(clip(f"{i:2d}. {path.name}"))
        if not nearby and self.mobile:
            print("Cek izin termux-setup-storage.")
        val = _ask("No. / path (0 back)")
        if not val or val == "0":
            return False
        if val.isdecimal() and len(val) <= 2 and 1 <= int(val) <= len(nearby):
            path = nearby[int(val) - 1]
        else:
            path = Path(val.strip("\"'")).expanduser()
        if not path.is_file():
            print("File not found.")
            _pause()
            return False
        path = str(path.resolve())
        if path != self.source_path:
            self._new_source(path)
        return True

    def run(self) -> int:
        try:
            while True:
                self._header("Menu")
                if self.mobile:
                    print("  1  Transkripsi cepat")
                    print("  2  Lirik / impor LRC")
                    print("  3  Editor & cek subtitle")
                    print("  4  Ekspor & metadata")
                    print("  5  Cache & panduan")
                    print("  6  Lanjutkan proyek")
                    print("  7  Remote GPU & API")
                    print("  8  Jepang → ID + romaji")
                    print("  9  Pengaturan transkripsi")
                    print("  0  Keluar")
                else:
                    print("  1  Input & generate subtitles")
                    print("  2  Internet lyrics / import LRC")
                    print("  3  Subtitle editor & QA")
                    print("  4  Metadata & release export")
                    print("  5  Storage, cache & guide")
                    print("  6  Resume cached job")
                    print("  7  Remote GPU & API")
                    print("  8  Japanese → ID + romaji")
                    print("  0  Exit")
                print(_hr())
                choice = _ask("Menu", "1")
                if choice == "0":
                    return 0
                actions = {
                    "1": self.quick_generate if self.mobile else self.screen_generate,
                    "2": self.screen_lyrics, "3": self.screen_editor, "4": self.screen_release,
                    "5": self.screen_storage, "6": self.screen_resume_job,
                    "7": self.screen_connections, "8": self.translate_japanese,
                    "9": self.screen_generate,
                }
                if choice in actions:
                    try:
                        actions[choice]()
                    except (ValueError, OSError, RuntimeError, KeyError, IndexError) as exc:
                        print(f"{RED}{exc}{RESET}")
                        _pause()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

    def quick_generate(self) -> None:
        self._header("Transkripsi")
        if self.asr_backend not in ("remote_gpu", "whisper_cpp"):
            self.screen_generate()
            return
        remote = self.asr_backend == "remote_gpu"
        if remote and not load_secrets()["remote_gpu_url"]:
            print("Atur worker di menu 7 → 1 dulu.")
            _pause()
            return
        print("1  Dialog Jepang\n2  Lagu Jepang\n3  Dialog, bahasa otomatis\n0  Kembali")
        preset = _ask("Pilih", "1")
        if preset not in ("1", "2", "3") or not self._pick_media():
            return
        music = preset == "2"
        self.mode = "music" if music else "speech"
        self.language = "auto" if preset == "3" else "ja"
        self.task = "transcribe"
        self.speed_profile = "fast"
        self.beam_size = 1
        self.word_timestamps = remote
        self.use_vad = remote and not music
        self.vocal_chunking = remote and music
        self.separator = ("mdx_onnx" if remote else "ffmpeg_bandpass") if music else "none"
        models = ["tiny", "base", "small"]
        if remote:
            models.extend(["medium", "large-v3", "large-v3-turbo"])
        for i, model in enumerate(models, 1):
            print(f"{i}  {model}")
        if not remote:
            print("Model diunduh saat pertama dipakai.")
        choice = _ask("Model (0 batal)", "3" if remote else "1")
        if choice not in [str(i) for i in range(1, len(models) + 1)]:
            return
        self.model_size = models[int(choice) - 1]
        print(Path(self.source_path).name)
        print(f"{self.language} • {self.model_size}")
        self._execute_pipeline()

    def screen_connections(self) -> None:
        while True:
            self._header("Remote GPU & API")
            cfg = load_secrets()
            print(clip(cfg["remote_gpu_url"] or "Worker URL -"))
            print(clip("Translator • " + cfg["default_translate_provider"]))
            print("1  Worker URL & token")
            print("2  Test worker / CUDA")
            print("3  Translator & API key")
            print("4  Test JA → ID (1 API call)")
            print("5  Remote GPU / local CPU")
            print("6  Groq Whisper API")
            print("0  Back")
            choice = _ask("Menu", "0")
            if choice == "0":
                return
            try:
                if choice == "1":
                    settings.configure_worker()
                    print("Worker tersimpan. Pilih 2 untuk tes.")
                elif choice == "2":
                    settings.test_worker()
                elif choice == "3":
                    settings.configure_provider()
                elif choice == "4":
                    settings.test_provider()
                elif choice == "5":
                    target = _ask("1 Remote / 2 whisper.cpp / 0 Back")
                    if target not in ("1", "2"):
                        continue
                    if target == "2" and not (resolve_tool("whisper-cli") or resolve_tool("whisper-cpp")):
                        print("Run bash subgen.sh --local")
                        _pause()
                        continue
                    self._set_backend("remote_gpu" if target == "1" else "whisper_cpp")
                    if self.mobile:
                        (RUNTIME_DIR / "termux_backend").write_text(self.asr_backend + "\n")
                elif choice == "6":
                    settings.configure_provider(groq=True)
                else:
                    continue
            except (ValueError, OSError, RuntimeError) as exc:
                print(f"{RED}{exc}{RESET}")
            _pause()

    def translate_japanese(self) -> None:
        self._header("JA → ID + romaji")
        if not self.cues:
            print("Pilih menu 1 atau 6 dulu.")
            _pause()
            return
        provider = load_secrets()["default_translate_provider"]
        print(f"Kirim {len(self.cues)} teks subtitle ke {provider}?")
        if self.metadata.language not in ("ja", "jp", "und", "auto"):
            print(f"Bahasa terdeteksi {self.metadata.language}. Pastikan sumbernya Jepang.")
        if _ask("1 Terjemahkan / 0 Batal", "0") != "1":
            return
        result = translate_cues(
            self.cues, source_lang="ja", target_lang="id", provider=provider,
            style="song_lyrics" if self.mode == "music" else "natural_subtitles",
            include_romanization=True, title=self.metadata.title, artist=self.metadata.artist,
            progress_cb=lambda batch, total: print(f"Terjemahan {batch}/{total}"),
        )
        self._push_undo()
        self.cues = result["cues"]
        if self.job_id:
            StageCache(CACHE_DIR, self.job_id).write_json("edited_cues.json", self.cues)
        stem = Path(self.source_path).stem or "subtitles"
        for suffix, track in (("id", "translation"), ("ja-id", "trilingual")):
            metadata = replace(self.metadata, export_track=track, language="id" if suffix == "id" else "ja")
            written = export_cues(cues_from_dicts(self.cues), self.out_dir, f"{stem}.{suffix}", ["srt"], metadata=metadata)
            print(written[0])
        _pause()

    # ── SCREEN 1: GENERATE ───────────────────────────────────────────────────
    def screen_generate(self) -> None:
        while True:
            self._header("1. Input & Generate")
            print(clip(f"a  Media    {Path(self.source_path).name or '-'}"))
            print(f"b  Preset   {self.mode}")
            print(clip(f"c  Model    {self.model_size}"))
            print(f"d  Speed    {self.speed_profile} / beam {self.beam_size}")
            print(clip(f"e  Language {self.language} / {self.task}"))
            print(clip(f"f  Vocals   {self.separator}"))
            if self.asr_backend != "whisper_cpp":
                print(f"   VAD {self.use_vad} / chunks {self.vocal_chunking}")
            print(clip(f"g  Engine   {self.asr_backend}"))
            print(clip(f"h  Prompt   {self.initial_prompt or '-'}"))
            print(f"{GREEN}r  Run{RESET}   {YELLOW}F  Force run{RESET}   0 Back")
            print(_hr())
            ch = _ask("Choose option", "0")
            if ch == "0":
                return
            elif ch == "a":
                self._pick_media()
            elif ch == "b":
                m = _ask("Preset (fast / speech / music)", self.mode).lower()
                if m in ("fast", "speech", "music"):
                    self.mode = m
                    self.use_vad = m != "music" and self.asr_backend != "whisper_cpp"
                    self.vocal_chunking = m == "music" and self.asr_backend != "whisper_cpp"
                    if m == "fast":
                        self.model_size = "tiny"
                        self.speed_profile = "ultra_fast"
                        self.beam_size = 1
                        self.word_timestamps = False
                        self.separator = "none"
                    elif m == "music":
                        self.model_size = "small"
                        self.speed_profile = "fast"
                        self.beam_size = 1
                        self.word_timestamps = True
                        self.separator = "ffmpeg_bandpass" if self.asr_backend == "whisper_cpp" else "mdx_onnx"
                    else:
                        self.model_size = "base"
                        self.speed_profile = "fast"
                        self.beam_size = 1
                        self.word_timestamps = True
                        self.separator = "none"
            elif ch == "c":
                self.model_size = _ask(
                    "Model (tiny / tiny.en / base / base.en / distil-small.en / small / medium / large-v3 / large-v3-turbo)",
                    self.model_size,
                )
            elif ch == "d":
                sp = _ask("Speed profile (ultra_fast / fast / accurate)", self.speed_profile).lower()
                if sp == "ultra_fast":
                    self.speed_profile = "ultra_fast"
                    self.beam_size = 1
                    self.word_timestamps = False
                elif sp == "fast":
                    self.speed_profile = "fast"
                    self.beam_size = 1
                    self.word_timestamps = True
                elif sp == "accurate":
                    self.speed_profile = "accurate"
                    self.beam_size = 5
                    self.word_timestamps = True
                bm = _ask("Beam size (1=greedy fastest, 5=accurate)", str(self.beam_size))
                if bm.isdigit():
                    self.beam_size = max(1, int(bm))
                wt = _ask("Word timestamps for karaoke? (y/n)", "y" if self.word_timestamps else "n").lower()
                self.word_timestamps = wt.startswith("y")
            elif ch == "e":
                self.language = _ask("Language (auto, en, id, ja, ru, zh, ko, ...)", self.language)
                task = _ask("Whisper task (transcribe / translate to English)", self.task).lower()
                if task in ("transcribe", "translate"):
                    self.task = task
            elif ch == "f":
                self.separator = _ask("Separator (none / ffmpeg_bandpass / mdx_onnx / demucs)", self.separator)
                if self.asr_backend == "whisper_cpp":
                    continue
                vc = _ask("Enable vocal-energy chunking for long songs? (y/n)", "y" if self.vocal_chunking else "n").lower()
                self.vocal_chunking = vc.startswith("y")
                self.use_vad = _ask("Speech VAD? (y/n)", "y" if self.use_vad else "n").lower().startswith("y")
            elif ch == "g":
                bk = _ask("ASR backend (auto / faster_whisper / whisper_cpp / gemini / groq / remote_gpu)", self.asr_backend).lower()
                if bk in ("auto", "faster_whisper", "whisper_cpp", "gemini", "groq", "remote_gpu"):
                    if bk != self.asr_backend:
                        self._set_backend(bk)
            elif ch == "h":
                self.initial_prompt = _ask("Initial prompt / glossary hint (blank to clear)", self.initial_prompt)
            elif ch in ("r", "F"):
                if not self.source_path or not Path(self.source_path).exists():
                    print(f"{RED}Please pick an existing media file first.{RESET}")
                    _pause()
                    continue
                self._execute_pipeline(force=(ch == "F"))

    def _execute_pipeline(self, force: bool = False) -> None:
        if self.source_path:
            edited = CACHE_DIR / file_fingerprint(Path(self.source_path)) / "edited_cues.json"
            if edited.is_file():
                print("Cache subtitle akan diganti. Gunakan menu 6 untuk melanjutkan edit.")
        if self.asr_backend in ("remote_gpu", "groq", "gemini"):
            dest = load_secrets()["remote_gpu_url"] if self.asr_backend == "remote_gpu" else self.asr_backend
            if not dest:
                print("Worker URL missing. Open menu 7 → 1.")
                _pause()
                return
            print(f"Audio → {dest}")
            if _ask("1 Upload & run / 0 Back", "0") != "1":
                return
        elif self.mobile and _ask("1 Mulai lokal / 0 Batal", "0") != "1":
            return
        cfg = SubgenConfig.from_preset(
            self.mode,
            overrides={
                "model_size": self.model_size,
                "cpu_threads": 2 if self.mobile else 0,
                "speed_profile": self.speed_profile,
                "beam_size": self.beam_size,
                "word_timestamps": self.word_timestamps,
                "vocal_chunking": self.vocal_chunking,
                "asr_backend": self.asr_backend,
                "language": self.language,
                "task": self.task,
                "use_vad": self.use_vad,
                "separator": self.separator,
                "separate_vocals": self.separator != "none",
                "initial_prompt": self.initial_prompt or None,
                "cache_dir": str(CACHE_DIR),
            },
        )
        print(f"\n{CYAN}Starting pipeline...{RESET}")

        def _cb(stage: str, pct: int, msg: str) -> None:
            if self.mobile or _width() < 60:
                print(f"{pct:3d}% {msg}")
                return
            bar_n = int(pct / 5)
            bar = "█" * bar_n + "░" * (20 - bar_n)
            print(f"  [{bar}] {pct:3d}% ({stage}) {msg}")

        try:
            res = run_pipeline(
                input_path=Path(self.source_path),
                cfg=cfg,
                out_dir=self.out_dir,
                metadata=replace(self.metadata, export_track="original"),
                force=force,
                progress_cb=_cb,
            )
            self.job_id = res["job_id"]
            self.cues = res["cues"]
            self.undo_stack.clear()
            self.qa = res["qa"]
            StageCache(CACHE_DIR, self.job_id).write_json("tui_mode.json", self.mode)
            if res.get("language"):
                self.metadata.language = res["language"]
            if self.mobile:
                print(f"{GREEN}{len(self.cues)} cues • menu 8 untuk JA → ID{RESET}")
            else:
                print(f"\n{GREEN}Success! {len(self.cues)} cues generated (job {self.job_id}).{RESET}")
            for warning in (self.qa or {}).get("warnings", []):
                if warning["type"] == "estimated_start":
                    print(f"Periksa waktu awal #{warning['cue']} di menu 3.")
            print(f"{DIM}Outputs:{RESET}")
            for p in res["outputs"]:
                print(f"  ✓ {Path(p).name if self.mobile else p}")
            if self.mobile:
                print(self.out_dir)
        except Exception as exc:
            print(f"\n{RED}Pipeline failed: {exc}{RESET}")
        _pause()

    # ── SCREEN 2: LYRICS COMPARE ─────────────────────────────────────────────
    def screen_lyrics(self) -> None:
        results: list[dict[str, Any]] = []
        while True:
            self._header("2. Online Lyrics Search & Compare (LRCLIB)")
            ref_lines = len([x for x in self.reference_lyrics.splitlines() if x.strip()])
            print(f"  Reference lyrics loaded: {BOLD}{ref_lines} lines{RESET}\n")
            print(f"  {BOLD}1.{RESET} Search online lyrics via LRCLIB (free, no API key)")
            print(f"  {BOLD}2.{RESET} Load local .txt / .lrc lyrics file")
            print(f"  {BOLD}3.{RESET} Compare generated subtitles vs reference lyrics (side-by-side diff)")
            print(f"  {BOLD}4.{RESET} Adopt synced LRC timestamps directly into Editor")
            print(f"  {BOLD}5.{RESET} Map clean reference text onto current cue timings")
            print(f"  {BOLD}6.{RESET} Send lyrics excerpt to Whisper Initial Prompt")
            print(f"  {BOLD}0.{RESET} Back")
            print(_hr())
            ch = _ask("Choose", "0")
            if ch == "0":
                return
            elif ch == "1":
                default_q = Path(self.source_path).stem if self.source_path else ""
                q = _ask("Search query (song / artist)", default_q)
                if not q:
                    continue
                try:
                    print(f"{DIM}Searching LRCLIB...{RESET}")
                    results = search_lrclib(query=q)
                    if not results:
                        print(f"{YELLOW}No results found.{RESET}")
                        _pause()
                        continue
                    for i, r in enumerate(results[:10], 1):
                        tag = f"{GREEN}SYNCED{RESET}" if r["has_synced"] else f"{YELLOW}PLAIN {RESET}"
                        print(f"  {i:2d}. [{tag}] {r['track_name']} — {r['artist_name']} ({int(r['duration'])}s)")
                    pick = _ask("Pick result # to load (blank to cancel)")
                    if pick.isdigit() and 1 <= int(pick) <= len(results[:10]):
                        sel = results[int(pick) - 1]
                        self.reference_lyrics = sel["synced_lyrics"] or sel["plain_lyrics"]
                        if sel["track_name"]:
                            self.metadata.title = sel["track_name"]
                        if sel["artist_name"]:
                            self.metadata.artist = sel["artist_name"]
                        if sel["album_name"]:
                            self.metadata.album = sel["album_name"]
                        print(f"{GREEN}Loaded lyrics for {sel['track_name']}!{RESET}")
                except Exception as exc:
                    print(f"{RED}Search error: {exc}{RESET}")
                _pause()
            elif ch == "2":
                p = Path(_ask("Path to .txt or .lrc file").strip('"')).expanduser()
                if p.is_file():
                    self.reference_lyrics = p.read_text(encoding="utf-8", errors="replace")
                    print(f"{GREEN}Loaded {p.name}.{RESET}")
                else:
                    print(f"{RED}File not found.{RESET}")
                _pause()
            elif ch == "3":
                if not self.reference_lyrics.strip():
                    print(f"{YELLOW}Load or search reference lyrics first.{RESET}")
                    _pause()
                    continue
                diff = compare_lyrics(self.cues, self.reference_lyrics)
                print(
                    f"\n{BOLD}Similarity: {CYAN}{diff['similarity_pct']}%{RESET}  "
                    f"({diff['generated_line_count']} generated vs {diff['reference_line_count']} reference lines)\n"
                )
                col_w = max(24, (_width() - 16) // 2)
                for row in diff["rows"][:40]:
                    st = row["status"]
                    color = GREEN if st == "equal" else (YELLOW if st == "replace" else RED)
                    g = row["gen_text"][:col_w].ljust(col_w)
                    r = row["ref_text"][:col_w]
                    print(f"  {color}{st:7s}{RESET} | {g} | {r}")
                if len(diff["rows"]) > 40:
                    print(f"  {DIM}... ({len(diff['rows']) - 40} more rows){RESET}")
                _pause()
            elif ch == "4":
                parsed = parse_lrc(self.reference_lyrics)
                if not parsed:
                    print(f"{YELLOW}No [mm:ss.xx] LRC timestamps found in reference text.{RESET}")
                else:
                    self._push_undo()
                    self.cues = [c.__dict__ for c in parsed]
                    print(f"{GREEN}Adopted {len(self.cues)} synced LRC cues into Manual Editor!{RESET}")
                _pause()
            elif ch == "5":
                if not self.cues or not self.reference_lyrics.strip():
                    print(f"{YELLOW}Need both generated cues and reference lyrics.{RESET}")
                else:
                    self._push_undo()
                    self.cues = map_lyrics_to_existing_timings(self.cues, self.reference_lyrics)
                    print(f"{GREEN}Mapped clean lyrics onto {len(self.cues)} cues.{RESET}")
                _pause()
            elif ch == "6":
                cleaned = " ".join(self.reference_lyrics.splitlines())
                self.initial_prompt = cleaned[:500]
                print(f"{GREEN}Saved excerpt to Whisper initial prompt.{RESET}")
                _pause()

    # ── SCREEN 3: MANUAL EDITOR ──────────────────────────────────────────────
    def screen_editor(self) -> None:
        page = 0
        while True:
            compact = self.mobile or _width() < 64
            rows = shutil.get_terminal_size((84, 24)).lines
            per_page = max(1, min(5, (rows - 13) // 3)) if compact else 12
            self._header("3. Editor")
            for idx, cue in enumerate(self.cues, 1):
                cue["index"] = idx
            total = len(self.cues)
            max_page = max(0, (total - 1) // per_page)
            page = max(0, min(page, max_page))
            start_i = page * per_page
            slice_cues = self.cues[start_i : start_i + per_page]

            if not slice_cues:
                print(f"  {YELLOW}No cues loaded yet. Generate subtitles (Step 1), adopt LRC (Step 2), or add a cue.{RESET}")
            else:
                print(f"{DIM}Page {page + 1}/{max_page + 1} • {total} cues{RESET}")
                for idx, c in enumerate(slice_cues, start=start_i + 1):
                    dur = max(0.01, float(c["end"]) - float(c["start"]))
                    flat = str(c["text"]).replace("\n", " / ")
                    cps = len(flat) / dur
                    if compact:
                        mark = "!" if cps > 20 else " "
                        print(clip(f"{idx}{mark} {c['start']:.1f}s {flat}"))
                        for field in ("romanization", "translation"):
                            if c.get(field):
                                print(f"{DIM}{clip('  ' + str(c[field]))}{RESET}")
                    else:
                        flag = f"{YELLOW}!CPS{RESET}" if cps > 20 else f"{GREEN}OK  {RESET}"
                        print(f"  {BOLD}{idx:3d}{RESET} [{c['start']:7.2f} -> {c['end']:7.2f}] {flag} {clip(flat, _width() - 34)}")

            print(_hr())
            if compact:
                print("No. lihat • e 1 edit • t 1 waktu")
                print("sp 1 bagi • mg 1 gabung • d 1 hapus")
                print("a tambah • tr terjemah • qa • u undo")
                print("n/p halaman • s simpan • 0 kembali")
            else:
                print(
                    f"  {BOLD}e <n>{RESET} Edit  | {BOLD}t <n>{RESET} Timing | {BOLD}sp <n>{RESET} Split | {BOLD}mg <n>{RESET} Merge↓ | {BOLD}d <n>{RESET} Del\n"
                    f"  {BOLD}a{RESET} Add Cue | {BOLD}sh <sec>{RESET} Shift | {BOLD}fr{RESET} Find/Rep | {BOLD}qa{RESET} QA | {BOLD}tr{RESET} Translate AI/Manual | {BOLD}rf{RESET} Reinforce | {BOLD}u{RESET} Undo\n"
                    f"  {BOLD}n/p{RESET} Next/Prev Page | {BOLD}s{RESET} Save to Cache | {BOLD}0{RESET} Back"
                )
            cmd = _ask("Editor command", "0").strip()
            parts = cmd.split()
            if not parts or parts[0] == "0":
                return
            op = parts[0].lower()

            if op.isdecimal() and 1 <= int(op) <= total:
                cue = self.cues[int(op) - 1]
                print(f"{cue['start']:.2f}s → {cue['end']:.2f}s")
                for field in ("text", "romanization", "translation"):
                    if cue.get(field):
                        print(cue[field])
                _pause()
            elif op == "n" and page < max_page:
                page += 1
            elif op == "p" and page > 0:
                page -= 1
            elif op == "e" and len(parts) == 2 and parts[1].isdigit():
                i = int(parts[1]) - 1
                if 0 <= i < len(self.cues):
                    self._push_undo()
                    new_txt = _ask("New text (use \\n for 2nd line)", self.cues[i]["text"].replace("\n", "\\n"))
                    self.cues[i]["text"] = new_txt.replace("\\n", "\n")
                    self.cues[i]["words"] = []
            elif op == "t" and len(parts) == 2 and parts[1].isdigit():
                i = int(parts[1]) - 1
                if 0 <= i < len(self.cues):
                    self._push_undo()
                    s_val = seconds("Start", self.cues[i]["start"])
                    e_val = seconds("End", self.cues[i]["end"])
                    self.cues[i]["start"] = round(max(0.0, s_val), 3)
                    self.cues[i]["end"] = round(max(s_val + 0.1, e_val), 3)
            elif op == "sp" and len(parts) == 2 and parts[1].isdigit():
                i = int(parts[1]) - 1
                if 0 <= i < len(self.cues):
                    c = self.cues[i]
                    halves = split_line(c["text"])
                    if not halves or float(c["end"]) - float(c["start"]) < 0.2:
                        print("Cue too short to split.")
                        _pause()
                        continue
                    if c.get("translation") or c.get("romanization"):
                        if _ask("Split clears this cue's translations. 1 OK / 0 Back", "0") != "1":
                            continue
                    self._push_undo()
                    c["translation"] = c["romanization"] = ""
                    mid = round((float(c["start"]) + float(c["end"])) / 2.0, 3)
                    left, right = halves
                    old_end = float(c["end"])
                    c["end"] = mid
                    c["text"] = left
                    c["words"] = []
                    self.cues.insert(i + 1, {"index": i + 2, "start": mid, "end": old_end, "text": right, "words": []})
            elif op == "mg" and len(parts) == 2 and parts[1].isdigit():
                i = int(parts[1]) - 1
                if 0 <= i < len(self.cues) - 1:
                    self._push_undo()
                    nxt = self.cues.pop(i + 1)
                    self.cues[i]["end"] = nxt["end"]
                    for field in ("text", "translation", "romanization"):
                        self.cues[i][field] = "\n".join(x for x in (self.cues[i].get(field), nxt.get(field)) if x)
                    self.cues[i]["words"] = []
            elif op == "d" and len(parts) == 2 and parts[1].isdigit():
                i = int(parts[1]) - 1
                if 0 <= i < len(self.cues):
                    self._push_undo()
                    self.cues.pop(i)
            elif op == "a":
                self._push_undo()
                s_val = seconds("Start", self.cues[-1]["end"] + 0.2 if self.cues else 0.0)
                e_val = max(s_val + 0.1, seconds("End", round(s_val + 2.5, 3)))
                txt = _ask("Subtitle text", "New line")
                self.cues.append({"index": len(self.cues) + 1, "start": round(s_val, 3), "end": round(e_val, 3), "text": txt, "words": []})
                self.cues.sort(key=lambda x: float(x["start"]))
            elif op == "sh" and len(parts) == 2:
                try:
                    delta = float(parts[1])
                    if not math.isfinite(delta):
                        continue
                    self._push_undo()
                    for c in self.cues:
                        c["start"] = round(max(0.0, float(c["start"]) + delta), 3)
                        c["end"] = round(max(c["start"] + 0.1, float(c["end"]) + delta), 3)
                except ValueError:
                    pass
            elif op == "fr":
                find_s = _ask("Find text")
                rep_s = _ask("Replace with")
                if find_s:
                    self._push_undo()
                    for c in self.cues:
                        if find_s in c["text"]:
                            c["text"] = c["text"].replace(find_s, rep_s)
                            c["words"] = []
            elif op == "qa":
                cfg = SubgenConfig.from_preset(self.mode)
                self.qa = build_qa_report(cues_from_dicts(self.cues), [], cfg)
                print(f"\n{BOLD}QA Report:{RESET} {self.qa['total_cues']} cues, {self.qa['warning_count']} warnings")
                for w in self.qa["warnings"][:20]:
                    print(f"  {YELLOW}Cue #{w['cue']}{RESET} [{w['type']}] {w['detail']}")
                _pause()
            elif op == "rf":
                self._tui_reinforce()
            elif op == "tr":
                self._tui_translate()
            elif op == "u":
                if self.undo_stack:
                    self.cues = self.undo_stack.pop()
            elif op == "s":
                if self.job_id:
                    StageCache(CACHE_DIR, self.job_id).write_json("edited_cues.json", self.cues)
                    print(f"{GREEN}Saved edits to job cache {self.job_id}.{RESET}")
                else:
                    print(f"{YELLOW}No active job_id yet — use Step 4 to export directly.{RESET}")
                _pause()

    def _tui_translate(self) -> None:
        print(f"\n{BOLD}{CYAN}Multilingual Subtitle Translation{RESET}")
        print("  1. AI Translate all cues (gemini / openrouter / openai / opencode)")
        print("  2. Edit manual translation for a single cue #")
        ch = _ask("Choose [1-2]", "1")
        try:
            if ch == "1":
                prov = _ask("Provider (gemini / openrouter / openai / opencode)", load_secrets()["default_translate_provider"]).lower()
                to_lang = _ask("Target language (en, id, ja, ru, es, zh, ...)", "en")
                style = _ask("Style (song_lyrics / natural_subtitles / literal)", "song_lyrics")
                rom = _ask("Also generate Romaji/Pinyin/Cyrillic reading? (y/N)", "n").lower().startswith("y")
                model_ov = _ask("Optional model override (blank=default)") if prov in ("openrouter", "opencode") else ""
                res = translate_cues(
                    self.cues,
                    target_lang=to_lang,
                    provider=prov,
                    source_lang=self.metadata.language if self.metadata.language != "und" else self.language,
                    style=style,
                    include_romanization=rom,
                    title=self.metadata.title,
                    artist=self.metadata.artist,
                    model_override=model_ov,
                    progress_cb=lambda i, n: print(f"Batch {i}/{n}"),
                )
                self._push_undo()
                self.cues = res["cues"]
                print(f"{GREEN}{res['message']}{RESET}")
            elif ch == "2":
                num = _ask("Cue number #")
                if num.isdigit() and 1 <= int(num) <= len(self.cues):
                    i = int(num) - 1
                    print(f"  Original: {self.cues[i]['text']}")
                    self._push_undo()
                    self.cues[i]["translation"] = _ask("Translation", str(self.cues[i].get("translation", "")))
        except Exception as exc:
            print(f"{RED}Translation failed: {exc}{RESET}")
        _pause()

    def _tui_reinforce(self) -> None:
        print(f"\n{BOLD}{CYAN}Local-First Online Reinforcement{RESET}")
        print("  1. Detect skipped active-audio gaps & weak clips")
        print("  2. Repair skipped gaps & weak clips (Audio: gemini / groq / remote_gpu)")
        print("  3. Polish subtitle text only (LLM: gemini / openai — keeps timestamps)")
        ch = _ask("Choose [1-3]", "0")
        audio_wav: Path | None = None
        if self.job_id:
            cache = StageCache(CACHE_DIR, self.job_id)
            if cache.exists("sep_meta.json"):
                meta = cache.read_json("sep_meta.json")
                vp = from_portable_rel(str(meta.get("vocals_path", "")), cache.dir)
                if vp.exists():
                    audio_wav = vp
            if audio_wav is None and cache.exists("audio_16k.wav"):
                audio_wav = cache.path("audio_16k.wav")
        try:
            if ch == "1":
                if not audio_wav:
                    print(f"{YELLOW}Run Step 1 first so cached audio exists.{RESET}")
                else:
                    wins = find_repair_windows(audio_wav, self.cues, qa=self.qa)
                    print(f"Detected {len(wins)} repair window(s):")
                    for w in wins:
                        print(f"  [{w['start']:.1f}s -> {w['end']:.1f}s] {w['reason']}")
            elif ch == "2":
                if not audio_wav:
                    print(f"{YELLOW}Run Step 1 first so cached audio exists.{RESET}")
                else:
                    prov = _ask("Audio repair provider (gemini / groq / remote_gpu)", "gemini").lower()
                    res = reinforce_audio_windows(
                        audio_wav, self.cues, provider=prov, mode=self.mode, language=self.language,
                        qa=self.qa, reference_lyrics=self.reference_lyrics, model_size=self.model_size,
                    )
                    if res["repaired_windows"] > 0:
                        self._push_undo()
                        self.cues = res["cues"]
                    print(f"{GREEN}{res['message']}{RESET}")
            elif ch == "3":
                prov = _ask("Text polish provider (gemini / openai)", "gemini").lower()
                res = reinforce_text_polish(
                    self.cues, provider=prov, reference_lyrics=self.reference_lyrics, title=self.metadata.title, artist=self.metadata.artist, language=self.metadata.language
                )
                self._push_undo()
                self.cues = res["cues"]
                print(f"{GREEN}{res['message']}{RESET}")
        except Exception as exc:
            print(f"{RED}Reinforcement failed: {exc}{RESET}")
        _pause()

    # ── SCREEN 4: METADATA & RELEASE ─────────────────────────────────────────
    def screen_release(self) -> None:
        formats = ["srt", "vtt", "ass", "lrc", "json"]
        mux_container = "none"
        stem = self.metadata.title or (Path(self.source_path).stem if self.source_path else "subtitles")
        while True:
            self._header("4. Metadata & Final Release Export")
            m = self.metadata
            print(clip(f"1  Title / artist   {m.title or '-'} / {m.artist or '-'} / {m.album or '-'}"))
            print(clip(f"2  Language / year  {m.language} / {m.year or '-'}"))
            print(clip(f"3  Author / translator  {m.author or '-'} / {m.translator or '-'}"))
            print(clip(f"4  Version / license  {m.version} / {m.license or '-'}"))
            print(clip(f"5  Notes    {m.comment or '-'}"))
            print(clip(f"6  Track    {m.export_track}"))
            print(clip(f"   {', '.join(formats)}"))
            print(clip(f"7  Output   {self.out_dir.name} / {stem}"))
            print(f"8  Mux      {mux_container}")
            print(f"{GREEN}x  Export{RESET}   0 Back")
            print(_hr())
            ch = _ask("Choose", "0")
            if ch == "0":
                return
            elif ch == "1":
                m.title = _ask("Title", m.title)
                m.artist = _ask("Artist / Creator", m.artist)
                m.album = _ask("Album / Series", m.album)
                if m.title:
                    stem = m.title
            elif ch == "2":
                m.language = _ask("Language code (en, ja, ru, id, und)", m.language)
                m.year = _ask("Year", m.year)
            elif ch == "3":
                m.author = _ask("Subber / Author", m.author)
                m.translator = _ask("Translator", m.translator)
            elif ch == "4":
                m.version = _ask("Version", m.version)
                m.license = _ask("License", m.license)
            elif ch == "5":
                m.comment = _ask("Release notes / comment", m.comment)
            elif ch == "6":
                raw = _ask("Comma-separated formats (srt,vtt,ass,lrc,json)", ",".join(formats))
                formats = [x.strip().lower() for x in raw.split(",") if x.strip()]
                m.export_track = _ask("Track mode (original / translation / bilingual / trilingual)", m.export_track).lower()
            elif ch == "7":
                self.out_dir = Path(_ask("Output directory", str(self.out_dir)).strip('"')).expanduser()
                stem = _ask("Filename stem", stem)
            elif ch == "8":
                mux_container = _ask("Softsub mux (none / mkv / mp4)", mux_container).lower()
            elif ch == "x":
                if not self.cues:
                    print(f"{RED}No cues to export.{RESET}")
                    _pause()
                    continue
                try:
                    if not stem or Path(stem).name != stem or stem in (".", ".."):
                        raise ValueError("Enter a filename without folders. Set the folder with option 7.")
                    cue_objs = cues_from_dicts(self.cues)
                    cfg = SubgenConfig.from_preset(self.mode)
                    qa = build_qa_report(cue_objs, [], cfg)
                    written = export_cues(cue_objs, self.out_dir, stem, formats, qa=qa, metadata=m)
                    if mux_container in ("mkv", "mp4") and self.source_path and Path(self.source_path).exists():
                        pref = next(
                            (p for p in written if p.suffix.lower() in (".ass", ".srt") and (mux_container == "mkv" or p.suffix.lower() == ".srt")),
                            written[0],
                        )
                        mux_out = self.out_dir / f"{stem}_subtitled.{mux_container}"
                        mux_softsub(Path(self.source_path), pref, mux_out, metadata=m)
                        written.append(mux_out)
                    print(f"\n{GREEN}Exported release package:{RESET}")
                    for p in written:
                        print(f"  ✓ {p}")
                except Exception as exc:
                    print(f"{RED}Export failed: {exc}{RESET}")
                _pause()

    # ── SCREEN 5: STORAGE, CACHE & GUIDE ─────────────────────────────────────
    def screen_storage(self) -> None:
        while True:
            self._header("5. Storage, Cache Cleaner & Guide")
            st = storage_summary()
            print(f"Runtime   {st['total_runtime_human']}")
            for key in ("venv", "models", "cache", "tools", "pip_cache"):
                print(f"  {key:10s} {st['sizes_human'][key]:>9s}")
            if st["models"]:
                for m in st["models"]:
                    print(clip(f"  {m['size_human']} • {m['name']}"))
            print(_hr())
            print("1  Clear cached audio only")
            print("2  Delete all cached jobs")
            print("3  Delete models & pip cache")
            print("4  Guide")
            print("5  Remote GPU & API")
            print("0  Back")
            ch = _ask("Choose", "0")
            if ch == "0":
                return
            elif ch == "1":
                res = clean_all_cache(CACHE_DIR, audio_only=True)
                print(f"{GREEN}Cleaned audio WAVs — freed {res['freed_human']}.{RESET}")
                _pause()
            elif ch == "2":
                if _ask("Confirm delete all stage cache? (y/N)", "n").lower() == "y":
                    res = clean_all_cache(CACHE_DIR, audio_only=False)
                    print(f"{GREEN}Cleared cache — freed {res['freed_human']}.{RESET}")
                    _pause()
            elif ch == "3":
                if _ask("Confirm delete downloaded models? (y/N)", "n").lower() == "y":
                    res = clean_models_and_pip(True, True)
                    print(f"{GREEN}Deleted models — freed {res['freed_human']}.{RESET}")
                    _pause()
            elif ch == "4":
                guide = PROJECT_ROOT / ("termux/TERMUX_GUIDE.md" if self.mobile else "GUIDE.md")
                if not guide.exists():
                    guide = PROJECT_ROOT / "GUIDE.md"
                if guide.exists():
                    print("\n" + guide.read_text(encoding="utf-8")[:5000])
                _pause()
            elif ch == "5":
                self.screen_connections()

    # ── SCREEN 6: RESUME JOB ─────────────────────────────────────────────────
    def screen_resume_job(self) -> None:
        self._header("Resume Cached Job")
        jobs = list_cached_jobs(CACHE_DIR)
        if not jobs:
            print(f"  {YELLOW}No cached jobs found in {CACHE_DIR}.{RESET}")
            _pause()
            return
        for i, j in enumerate(jobs, 1):
            print(clip(f"{i:2d}. {j['duration_s']}s {j['name']}  [{j['job_id']}]  ({j['size_human']})"))
        val = _ask("Pick job # to load (or 'd <num>' to delete)")
        if val.startswith("d ") and val[2:].strip().isdigit():
            idx = int(val[2:].strip()) - 1
            if 0 <= idx < len(jobs):
                res = clean_job_cache(jobs[idx]["job_id"], CACHE_DIR, audio_only=False)
                print(f"{GREEN}Deleted job cache — freed {res['freed_human']}.{RESET}")
                _pause()
            return
        if val.isdigit() and 1 <= int(val) <= len(jobs):
            job = jobs[int(val) - 1]
            cache = StageCache(CACHE_DIR, job["job_id"])
            self._new_source(job["source_path"])
            self.job_id = job["job_id"]
            self.mode = cache.read_json("tui_mode.json") if cache.exists("tui_mode.json") else "speech"
            if self.mode not in ("speech", "music", "fast"):
                self.mode = "speech"
            if self.mobile:
                self._set_backend(self.asr_backend)
            self.metadata.language = cache.read_json("cue_language.json") if cache.exists("cue_language.json") else "und"
            self.language = self.metadata.language if self.metadata.language != "und" else "auto"
            self.task = "transcribe"
            if cache.exists("edited_cues.json"):
                self.cues = cache.read_json("edited_cues.json")
            elif cache.exists("transcript_raw.json"):
                raw = cache.read_json("transcript_raw.json")
                self.cues = [
                    {"index": k + 1, "start": s["start"], "end": s["end"], "text": s["text"], "words": s.get("words", [])}
                    for k, s in enumerate(raw.get("segments", []))
                ]
            if cache.exists("qa_report.json"):
                self.qa = cache.read_json("qa_report.json")
            print(f"{GREEN}Loaded {len(self.cues)} cues from {job['name']}.{RESET}")
            _pause()


def launch_tui() -> int:
    return SubgenTUI().run()
