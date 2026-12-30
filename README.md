# Subgen Studio v0.5.5 — Portable Offline-First + Online-Reinforced Subtitle Workbench

Single-folder, 100% portable & disposable video/music subtitle studio for **Windows, Linux, and Android (Termux)** — combining **100% offline CPU/ARM64 processing** with optional **Local-First Online Reinforcement** and **Remote GPU Workers (Colab / Kaggle / RunPod)**.

## Quick Start

### Windows
1. **First-time portable setup**: Double-click **`setup_portable.bat`** — downloads a **self-contained relocatable Python 3.12** directly into `_runtime\python\` and installs `faster-whisper` (no system Python required; survives USB/SSD drive-letter changes like `E:\` ↔ `F:\` ↔ `G:\` and works across PCs!).
2. **Launch Web GUI Studio**: Double-click **`launch_gui.bat`** → opens `http://127.0.0.1:8765/` (if `_runtime\python\` is not installed yet or an older `_runtime\venv` is broken, it offers to run `setup_portable.bat` automatically).
3. **Launch Terminal UI (TUI)**: Double-click **`launch_tui.bat`** (or `_runtime\python\python.exe -m subgen tui`).
4. **Clean cache / dispose `_runtime\`**: Double-click **`clean_cache.bat`**.
5. **Build release bundles**: Double-click **`build.bat`** (builds wheel, sdist, Windows ZIP, and Termux tarball in `dist\`).

### Android / Termux (ARM64)
```bash
termux-setup-storage
chmod +x termux/*.sh
./termux/setup_termux.sh   # portable venv + native ARM64 whisper.cpp in _runtime/
./termux/launch_tui.sh     # terminal workbench
./termux/launch_gui.sh     # web studio at http://127.0.0.1:8765/
```

## Key Capabilities
- **100% Portable Single-Folder `_runtime\`**: Self-contained Windows Python (`_runtime\python\`), all packages, downloaded Whisper / MDX-Net ONNX / Demucs / `whisper.cpp` models, stage caches, portable FFmpeg drop-in, and API secrets (`_runtime/secrets.json`) live strictly inside `_runtime\`. Zero `C:\Users\...\AppData` writes, zero system Python dependency, and relative paths survive external SSD/USB drive-letter switches (`E:\` ↔ `F:\` ↔ `G:\`) and moving to another PC. Delete `_runtime\` anytime to dispose of everything cleanly.
- **Upgraded 100% Offline Music Engine**: Lightweight **MDX-Net ONNX** vocal isolation (`audio-separator`), **vocal-energy RMS chunking** (prevents Whisper from skipping 60s verses), and fast `int8` greedy/accurate profiles (`ultra_fast` / `fast` / `accurate`).
- **Local-First + Online Reinforcement**: Run locally offline first, then click **Detect Gaps & Weak Clips** in the Manual Editor to repair *only* skipped verses & low-confidence lines via **Gemini Audio**, **Groq `large-v3-turbo`**, or your **Remote GPU Worker** — or run a fast **Text Polish** pass that fixes mishearings while keeping timestamps intact.
- **Ready-to-Run Remote GPU Worker**: Upload [worker/Subgen_GPU_Worker.ipynb](worker/Subgen_GPU_Worker.ipynb) to **Google Colab / Kaggle** (free T4 GPU + Cloudflare Quick Tunnel) or run [worker/start_runpod.sh](worker/start_runpod.sh) on **RunPod** for 15–30s BS-RoFormer vocal separation + Whisper `large-v3-turbo` (`fp16`).
- **Full Editing, LRCLIB Lyrics Diff & Release Export**: Live HTML5 video preview, LRCLIB online lyrics search & side-by-side diff, manual timing editor with Undo, release metadata editor, `.srt/.vtt/.ass/.lrc/.json`, and lossless `.mkv`/`.mp4` softsub muxing.

See [GUIDE.md](GUIDE.md), [worker/WORKER_GUIDE.md](worker/WORKER_GUIDE.md), and [termux/TERMUX_GUIDE.md](termux/TERMUX_GUIDE.md).
