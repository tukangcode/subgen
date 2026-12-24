# Subgen Studio — Portable Video & Music Subtitle Workbench (GUI + TUI + Termux)

Single-folder, disposable, CPU-friendly subtitle studio for **spoken videos** and **music/vocals**, running on **Windows, Linux, and Android (Termux)**.

## Quick Start

### Windows
1. **First-time portable install**: Double-click **`setup_portable.bat`** — creates `_runtime\venv` and installs `faster-whisper` strictly inside `_runtime\`.
2. **Launch Web GUI**: Double-click **`launch_gui.bat`** → opens `http://127.0.0.1:8765/`.
3. **Launch Terminal UI (TUI)**: Double-click **`launch_tui.bat`** (or `python -m subgen tui`).
4. **Clean cache / dispose runtime**: Double-click **`clean_cache.bat`**.
5. **Build release packages**: Double-click **`build.bat`** (outputs wheel, sdist, Windows ZIP, and Termux tarball in `dist\`).

### Android / Termux (ARM64)
```bash
termux-setup-storage
chmod +x termux/*.sh
./termux/setup_termux.sh   # builds portable venv + native ARM64 whisper.cpp inside _runtime/
./termux/launch_tui.sh     # interactive terminal workbench
./termux/launch_gui.sh     # local web studio at http://127.0.0.1:8765/
./termux/clean_cache.sh    # clean cache or dispose _runtime/
```
See [termux/TERMUX_GUIDE.md](termux/TERMUX_GUIDE.md) for Android tips and [GUIDE.md](GUIDE.md) for the complete manual & storage map.

## Highlights
- **GUI + TUI + CLI**: Local web studio (with HTML5 video preview & synced overlay), zero-dependency ANSI TUI (Windows + Termux), and scriptable CLI (`subgen run`, `subgen gui`, `subgen tui`, `subgen clean`, `subgen lyrics-search`).
- **100% Disposable Single-Folder Runtime (`_runtime\`)**: All venv packages, downloaded Whisper/Demucs/`whisper.cpp` models, portable tools, and stage caches stay inside `_runtime\`. Delete `_runtime\` anytime to clean everything.
- **Online Lyrics Compare (LRCLIB)**: Search synced `.lrc` & plain lyrics with no API key, view side-by-side diff, adopt synced timings, map clean lyrics onto vocal cues, or feed as Whisper prompt.
- **Manual Editor + Final Metadata + Lossless Mux**: Edit text/timings, global shift, split/merge, QA badges, embed Title/Artist/Album/Language/Author/Translator/ASS styling, and optionally mux losslessly into `.mkv` / `.mp4`.
