from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

from subgen.asr.reinforce import find_repair_windows, reinforce_audio_windows, reinforce_text_polish
from subgen.asr.remote_gpu import check_remote_gpu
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
    list_cached_jobs,
)
from subgen.utils.hardware import detect_hardware
from subgen.utils.paths import (
    CACHE_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    configure_portable_env,
    from_portable_rel,
    load_secrets,
    mask_secrets,
    save_secrets,
    storage_summary,
)

MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus"}

# ANSI colors (work natively on Termux, Linux, macOS, and Windows 10/11 Terminal)
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
BLUE = "\033[34m"


def _enable_windows_ansi() -> None:
    if os.name == "nt":
        os.system("")


def _clear() -> None:
    print("\033[2J\033[H", end="", flush=True)


def _width() -> int:
    return max(60, min(110, shutil.get_terminal_size((84, 24)).columns))


def _hr(char: str = "─") -> str:
    return DIM + (char * _width()) + RESET


def _pause(msg: str = "Press Enter to continue...") -> None:
    try:
        input(f"\n{DIM}{msg}{RESET}")
    except EOFError:
        pass


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        val = input(f"{CYAN}{prompt}{suffix}: {RESET}").strip()
    except EOFError:
        return default
    return val if val else default


class SubgenTUI:
    """Interactive 5-step Terminal UI designed for both Desktop and Termux/Android."""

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
        self.out_dir: Path = OUTPUT_DIR

    def _header(self, title: str) -> None:
        _clear()
        hw = detect_hardware()
        env_tag = "TERMUX" if hw.is_termux else hw.platform.upper()
        asr_tag = (
            "faster-whisper"
            if hw.installed_backends["faster_whisper"]
            else ("whisper.cpp" if hw.installed_backends["whisper_cpp"] else "NO ASR")
        )
        print(f"{BOLD}{CYAN}╔{'═' * (_width() - 2)}╗{RESET}")
        banner = f" SUBGEN TUI STUDIO  •  {title}  [{env_tag} | {hw.cpu_count}T | {asr_tag}]"
        print(f"{BOLD}{CYAN}║{RESET}{BOLD}{banner[:_width()-2].ljust(_width()-2)}{BOLD}{CYAN}║{RESET}")
        print(f"{BOLD}{CYAN}╚{'═' * (_width() - 2)}╝{RESET}")
        src_name = Path(self.source_path).name if self.source_path else "(none selected)"
        print(
            f"{DIM}Media:{RESET} {src_name}  "
            f"{DIM}| Mode:{RESET} {self.mode}  "
            f"{DIM}| Model:{RESET} {self.model_size}  "
            f"{DIM}| Cues:{RESET} {len(self.cues)}"
        )
        print(_hr())

    def _push_undo(self) -> None:
        self.undo_stack.append([dict(c) for c in self.cues])
        if len(self.undo_stack) > 25:
            self.undo_stack.pop(0)

    def _scan_media(self) -> list[Path]:
        roots = [PROJECT_ROOT.parent, OUTPUT_DIR, Path.cwd()]
        if os.path.exists("/sdcard/Download"):
            roots.extend([Path("/sdcard/Download"), Path("/sdcard/Movies"), Path("/sdcard/Music")])
        found: list[Path] = []
        seen: set[str] = set()
        for r in roots:
            if not r.exists():
                continue
            try:
                for p in sorted(r.iterdir()):
                    if p.is_file() and p.suffix.lower() in MEDIA_EXTS:
                        k = str(p.resolve())
                        if k not in seen:
                            seen.add(k)
                            found.append(p.resolve())
            except OSError:
                pass
        return found[:25]

    # ── MAIN MENU ────────────────────────────────────────────────────────────
    def run(self) -> int:
        while True:
            self._header("Main Workflow")
            print(f"  {BOLD}1.{RESET} Input, Options & Generate Subtitles")
            print(f"  {BOLD}2.{RESET} Find & Compare Internet Lyrics (LRCLIB)")
            print(f"  {BOLD}3.{RESET} Manual Subtitle Editor & QA")
            print(f"  {BOLD}4.{RESET} Metadata Editor & Final Release Export")
            print(f"  {BOLD}5.{RESET} Storage, Cache Cleaner & Guide")
            print(f"  {BOLD}6.{RESET} Resume from Cached Job")
            print(f"  {BOLD}0.{RESET} Exit")
            print(_hr())
            choice = _ask("Select step [0-6]", "1")
            if choice == "1":
                self.screen_generate()
            elif choice == "2":
                self.screen_lyrics()
            elif choice == "3":
                self.screen_editor()
            elif choice == "4":
                self.screen_release()
            elif choice == "5":
                self.screen_storage()
            elif choice == "6":
                self.screen_resume_job()
            elif choice == "0":
                print(f"{GREEN}Goodbye!{RESET}")
                return 0

    # ── SCREEN 1: GENERATE ───────────────────────────────────────────────────
    def screen_generate(self) -> None:
        while True:
            self._header("1. Input & Generate")
            print(f"  {BOLD}a.{RESET} Pick / enter media file      : {self.source_path or '(unset)'}")
            print(f"  {BOLD}b.{RESET} Preset (fast/speech/music)   : {self.mode}")
            print(f"  {BOLD}c.{RESET} Whisper model size           : {self.model_size}")
            print(f"  {BOLD}d.{RESET} Whisper speed profile        : {self.speed_profile} (beam={self.beam_size}, word_ts={self.word_timestamps})")
            print(f"  {BOLD}e.{RESET} Language and task            : {self.language} / {self.task}")
            print(f"  {BOLD}f.{RESET} Vocal separator & chunking   : {self.separator} (chunked={self.vocal_chunking}, VAD={self.use_vad})")
            print(f"  {BOLD}g.{RESET} ASR backend                  : {self.asr_backend} (auto/faster_whisper/whisper_cpp/gemini/groq/remote_gpu)")
            print(f"  {BOLD}h.{RESET} Whisper initial prompt       : {(self.initial_prompt[:45] + '...') if len(self.initial_prompt) > 45 else (self.initial_prompt or '(none)')}")
            print(f"  {BOLD}{GREEN}r.{RESET} RUN PIPELINE NOW (cached stages reused)")
            print(f"  {BOLD}{YELLOW}F.{RESET} FORCE RE-RUN (ignore stage cache)")
            print(f"  {BOLD}0.{RESET} Back to Main Menu")
            print(_hr())
            ch = _ask("Choose option", "0")
            if ch == "0":
                return
            elif ch == "a":
                nearby = self._scan_media()
                if nearby:
                    print(f"\n{BOLD}Detected media files:{RESET}")
                    for i, p in enumerate(nearby, 1):
                        print(f"  {i:2d}. {p.name}  {DIM}({p.parent}){RESET}")
                val = _ask("Enter number from list or full file path")
                if val.isdigit() and 1 <= int(val) <= len(nearby):
                    self.source_path = str(nearby[int(val) - 1])
                elif val:
                    self.source_path = val.strip('"')
                if self.source_path and not self.metadata.title:
                    self.metadata.title = Path(self.source_path).stem
            elif ch == "b":
                m = _ask("Preset (fast / speech / music)", self.mode).lower()
                if m in ("fast", "speech", "music"):
                    self.mode = m
                    self.use_vad = m != "music"
                    self.vocal_chunking = m == "music"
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
                        self.separator = "mdx_onnx"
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
                vc = _ask("Enable vocal-energy chunking for long songs? (y/n)", "y" if self.vocal_chunking else "n").lower()
                self.vocal_chunking = vc.startswith("y")
                self.use_vad = _ask("Speech VAD? (y/n)", "y" if self.use_vad else "n").lower().startswith("y")
            elif ch == "g":
                bk = _ask("ASR backend (auto / faster_whisper / whisper_cpp / gemini / groq / remote_gpu)", self.asr_backend).lower()
                if bk in ("auto", "faster_whisper", "whisper_cpp", "gemini", "groq", "remote_gpu"):
                    self.asr_backend = bk
            elif ch == "h":
                self.initial_prompt = _ask("Initial prompt / glossary hint (blank to clear)", self.initial_prompt)
            elif ch in ("r", "F"):
                if not self.source_path or not Path(self.source_path).exists():
                    print(f"{RED}Please pick an existing media file first.{RESET}")
                    _pause()
                    continue
                self._execute_pipeline(force=(ch == "F"))

    def _execute_pipeline(self, force: bool = False) -> None:
        cfg = SubgenConfig.from_preset(
            self.mode,
            overrides={
                "model_size": self.model_size,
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
            bar_n = int(pct / 5)
            bar = "█" * bar_n + "░" * (20 - bar_n)
            print(f"  [{bar}] {pct:3d}% ({stage}) {msg}")

        try:
            res = run_pipeline(
                input_path=Path(self.source_path),
                cfg=cfg,
                out_dir=self.out_dir,
                metadata=self.metadata,
                force=force,
                progress_cb=_cb,
            )
            self.job_id = res["job_id"]
            self.cues = res["cues"]
            self.qa = res["qa"]
            if res.get("language"):
                self.metadata.language = res["language"]
            print(f"\n{GREEN}Success! {len(self.cues)} cues generated (job {self.job_id}).{RESET}")
            print(f"{DIM}Outputs:{RESET}")
            for p in res["outputs"]:
                print(f"  ✓ {p}")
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
                p = Path(_ask("Path to .txt or .lrc file").strip('"'))
                if p.exists():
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
        per_page = 12
        while True:
            self._header("3. Manual Subtitle Editor")
            total = len(self.cues)
            max_page = max(0, (total - 1) // per_page)
            page = max(0, min(page, max_page))
            start_i = page * per_page
            slice_cues = self.cues[start_i : start_i + per_page]

            if not slice_cues:
                print(f"  {YELLOW}No cues loaded yet. Generate subtitles (Step 1), adopt LRC (Step 2), or add a cue.{RESET}")
            else:
                print(f"  {DIM}Showing cues {start_i + 1}–{start_i + len(slice_cues)} of {total} (page {page + 1}/{max_page + 1}){RESET}")
                for idx, c in enumerate(slice_cues, start=start_i + 1):
                    c["index"] = idx
                    dur = max(0.01, float(c["end"]) - float(c["start"]))
                    flat = str(c["text"]).replace("\n", " / ")
                    cps = len(flat) / dur
                    flag = f"{YELLOW}!CPS{RESET}" if cps > 20 else f"{GREEN}OK  {RESET}"
                    print(f"  {BOLD}{idx:3d}{RESET} [{c['start']:7.2f} -> {c['end']:7.2f}] {flag} {flat[:_width() - 34]}")

            print(_hr())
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

            if op == "n" and page < max_page:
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
                    s_val = float(_ask("Start seconds", str(self.cues[i]["start"])))
                    e_val = float(_ask("End seconds", str(self.cues[i]["end"])))
                    self.cues[i]["start"] = round(max(0.0, s_val), 3)
                    self.cues[i]["end"] = round(max(s_val + 0.1, e_val), 3)
            elif op == "sp" and len(parts) == 2 and parts[1].isdigit():
                i = int(parts[1]) - 1
                if 0 <= i < len(self.cues):
                    self._push_undo()
                    c = self.cues[i]
                    mid = round((float(c["start"]) + float(c["end"])) / 2.0, 3)
                    words = str(c["text"]).split()
                    half = max(1, len(words) // 2)
                    left = " ".join(words[:half])
                    right = " ".join(words[half:]) or left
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
                    self.cues[i]["text"] = f"{self.cues[i]['text']}\n{nxt['text']}".strip()
                    self.cues[i]["words"] = []
            elif op == "d" and len(parts) == 2 and parts[1].isdigit():
                i = int(parts[1]) - 1
                if 0 <= i < len(self.cues):
                    self._push_undo()
                    self.cues.pop(i)
            elif op == "a":
                self._push_undo()
                s_val = float(_ask("Start seconds", str(self.cues[-1]["end"] + 0.2 if self.cues else 0.0)))
                e_val = float(_ask("End seconds", str(round(s_val + 2.5, 3))))
                txt = _ask("Subtitle text", "New line")
                self.cues.append({"index": len(self.cues) + 1, "start": round(s_val, 3), "end": round(e_val, 3), "text": txt, "words": []})
                self.cues.sort(key=lambda x: float(x["start"]))
            elif op == "sh" and len(parts) == 2:
                try:
                    delta = float(parts[1])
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
                prov = _ask("Provider (gemini / openrouter / openai / opencode)", "gemini").lower()
                to_lang = _ask("Target language (en, id, ja, ru, es, zh, ...)", "en")
                style = _ask("Style (song_lyrics / natural_subtitles / literal)", "song_lyrics")
                rom = _ask("Also generate Romaji/Pinyin/Cyrillic reading? (y/N)", "n").lower().startswith("y")
                model_ov = _ask("Optional model override (blank=default)", "")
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
            print(f"  {BOLD}1.{RESET} Title / Artist / Album : {m.title or '-'} / {m.artist or '-'} / {m.album or '-'}")
            print(f"  {BOLD}2.{RESET} Language / Year        : {m.language} / {m.year or '-'}")
            print(f"  {BOLD}3.{RESET} Author / Translator    : {m.author or '-'} / {m.translator or '-'}")
            print(f"  {BOLD}4.{RESET} Version / License      : {m.version} / {m.license or '-'}")
            print(f"  {BOLD}5.{RESET} Release Notes          : {m.comment or '-'}")
            print(f"  {BOLD}6.{RESET} Export Formats         : {', '.join(formats)} (track={m.export_track})")
            print(f"  {BOLD}7.{RESET} Output Dir & Stem      : {self.out_dir} / {stem}")
            print(f"  {BOLD}8.{RESET} Lossless Video Mux     : {mux_container} (none / mkv / mp4)")
            print(f"  {BOLD}{GREEN}x.{RESET} EXPORT RELEASE PACKAGE")
            print(f"  {BOLD}0.{RESET} Back")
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
                self.out_dir = Path(_ask("Output directory", str(self.out_dir)).strip('"'))
                stem = _ask("Filename stem", stem)
            elif ch == "8":
                mux_container = _ask("Softsub mux (none / mkv / mp4)", mux_container).lower()
            elif ch == "x":
                if not self.cues:
                    print(f"{RED}No cues to export.{RESET}")
                    _pause()
                    continue
                try:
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
            print(f"  {BOLD}Single-Folder Disposable Runtime:{RESET} {st['runtime_dir']} ({BOLD}{st['total_runtime_human']}{RESET})")
            for key in ("venv", "models", "cache", "tools", "pip_cache", "output"):
                print(f"    • {key:10s}: {st['sizes_human'][key]:>9s}  {DIM}{st['paths'][key]}{RESET}")
            if st["models"]:
                print(f"\n  {BOLD}Downloaded Models:{RESET}")
                for m in st["models"]:
                    print(f"    - {m['name']} ({m['engine']}) — {m['size_human']}")
            print(_hr())
            print(f"  {BOLD}1.{RESET} Clean heavy audio WAVs only (KEEP transcripts)")
            print(f"  {BOLD}2.{RESET} Clean ALL stage cache")
            print(f"  {BOLD}3.{RESET} Delete downloaded AI models & pip cache")
            print(f"  {BOLD}4.{RESET} Read GUIDE.md / Termux Notes")
            print(f"  {BOLD}5.{RESET} Configure Portable Cloud Keys & Remote GPU (_runtime/secrets.json)")
            print(f"  {BOLD}0.{RESET} Back")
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
                guide = PROJECT_ROOT / ("termux/TERMUX_GUIDE.md" if detect_hardware().is_termux else "GUIDE.md")
                if not guide.exists():
                    guide = PROJECT_ROOT / "GUIDE.md"
                if guide.exists():
                    print("\n" + guide.read_text(encoding="utf-8")[:3500])
                _pause()
            elif ch == "5":
                sec = mask_secrets(load_secrets())
                print(f"\n{BOLD}Portable Secrets ({sec['secrets_path']}):{RESET}")
                print(f"  Gemini : {sec['gemini_masked'] or '(not set)'} ({sec['gemini_model']})")
                print(f"  Groq   : {sec['groq_masked'] or '(not set)'} ({sec['groq_model']})")
                print(f"  OpenAI : {sec['openai_masked'] or '(not set)'} ({sec['openai_base_url']} / {sec['openai_model']})")
                print(f"  GPU    : {sec['remote_gpu_url'] or '(not set)'} (token: {sec['remote_gpu_token_masked'] or 'none'})")
                act = _ask("Action (edit / test-gpu / back)", "back").lower()
                if act == "edit":
                    g_key = _ask("Gemini API Key (blank to keep)", "")
                    q_key = _ask("Groq API Key (blank to keep)", "")
                    r_url = _ask("Remote GPU Worker URL", sec["remote_gpu_url"])
                    r_tok = _ask("Remote GPU Auth Token (blank to keep)", "")
                    save_secrets(
                        {
                            "gemini_api_key": g_key or "__KEEP__",
                            "groq_api_key": q_key or "__KEEP__",
                            "remote_gpu_url": r_url,
                            "remote_gpu_token": r_tok or "__KEEP__",
                        }
                    )
                    print(f"{GREEN}Saved to _runtime/secrets.json.{RESET}")
                elif act == "test-gpu":
                    try:
                        info = check_remote_gpu()
                        print(f"{GREEN}Connected! {info}{RESET}")
                    except Exception as exc:
                        print(f"{RED}Failed: {exc}{RESET}")
                _pause()

    # ── SCREEN 6: RESUME JOB ─────────────────────────────────────────────────
    def screen_resume_job(self) -> None:
        self._header("Resume Cached Job")
        jobs = list_cached_jobs(CACHE_DIR)
        if not jobs:
            print(f"  {YELLOW}No cached jobs found in {CACHE_DIR}.{RESET}")
            _pause()
            return
        for i, j in enumerate(jobs, 1):
            print(f"  {i:2d}. {j['name']}  [{j['job_id']}]  {j['duration_s']}s  ({j['size_human']})")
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
            self.job_id = job["job_id"]
            self.metadata.language = cache.read_json("cue_language.json") if cache.exists("cue_language.json") else "und"
            if job["source_path"]:
                self.source_path = job["source_path"]
                self.metadata.title = Path(self.source_path).stem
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
