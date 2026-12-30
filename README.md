# Subgen Studio v0.5.5 — Portable Offline-First + Online-Reinforced Subtitle Workbench

Single-folder, 100% portable & disposable video/music subtitle studio for **Windows, Linux, and Android (Termux)** — combining **100% offline CPU/ARM64 processing** with optional **Local-First Online Reinforcement** and **Remote GPU Workers (Colab / Kaggle / RunPod)**.

## Japanese speech, songs and translation

Use **Japanese (ja)** and **Transcribe** to keep Japanese subtitles. For songs choose **Music / Vocals**, leave VAD off and enable vocal chunks. On a remote GPU select **large-v3-turbo** or **large-v3** explicitly. The worker uses the model shown in the editor.

- For **Japanese + romaji + Indonesian**, open Tab 3, select Indonesian, enable the reading and translate. In Tab 4 export **Trilingual**. Review names, numbers and kanji readings before release.
- For **English only**, use Whisper → EN with **medium** or **large-v3**. Turbo and English-only models are rejected for this task. [Whisper translation guidance](https://github.com/openai/whisper#command-line-usage)
- To check the text provider, save its settings and use **Test Translator** in Tab 5. This sends one fixed Japanese sentence. Translation sends subtitle text to the selected provider. Cancellation discards the result and stops future batches after the current request returns.

See the [worker guide](worker/WORKER_GUIDE.md) for setup, the CLI and troubleshooting.

## Quick Start

### Windows
1. **First-time portable setup**: Double-click **`setup_portable.bat`** — creates `_runtime\venv` strictly inside this folder.
2. **Launch Web GUI Studio**: Double-click **`launch_gui.bat`** → opens `http://127.0.0.1:8765/`.
3. **Launch Terminal UI (TUI)**: Double-click **`launch_tui.bat`** (or `python -m subgen tui`).
4. **Clean cache / dispose `_runtime\`**: Double-click **`clean_cache.bat`**.
5. **Build release bundles**: Double-click **`build.bat`** (builds wheel, sdist, Windows ZIP, and Termux tarball in `dist\`).

### Android / Termux (ARM64)

Grant storage access once with `termux-setup-storage`. Extract the Android release in your Termux home directory.

```bash
cd ~
tar -xzf ~/storage/downloads/subgen-0.5.5-termux-portable.tar.gz
cd ~/subgen-0.5.5-termux
bash subgen.sh
```

Choose **1** for the Python + FFmpeg remote client or **2** to build whisper.cpp locally. In a source checkout run `bash subgen.sh` from the project root. For a GPU worker, use **7 → 1** for URL and token, then **7 → 2** for a health check. Use **1** for transcription, **7 → 3** to configure a translation provider and **8** for Japanese → Indonesian with romaji. See the [Termux guide](termux/TERMUX_GUIDE.md) for offline models, output folders and editor controls.

## Key Capabilities
- **100% Portable Single-Folder `_runtime\`**: All venv packages, downloaded Whisper / MDX-Net ONNX / Demucs / `whisper.cpp` models, stage caches, portable FFmpeg drop-in, and API secrets (`_runtime/secrets.json`) live strictly inside `_runtime\`. Relative cache paths survive external SSD drive-letter changes (`E:\` ↔ `F:\`). Delete `_runtime\` anytime to dispose of everything cleanly.
- **Upgraded 100% Offline Music Engine**: Lightweight **MDX-Net ONNX** vocal isolation (`audio-separator`), **vocal-energy RMS chunking** (prevents Whisper from skipping 60s verses), and fast `int8` greedy/accurate profiles (`ultra_fast` / `fast` / `accurate`).
- **Local-First + Online Reinforcement**: Run locally offline first, then click **Detect Gaps & Weak Clips** in the Manual Editor to repair *only* skipped verses & low-confidence lines via **Gemini Audio**, **Groq `large-v3-turbo`**, or your **Remote GPU Worker** — or run a fast **Text Polish** pass that fixes mishearings while keeping timestamps intact.
- Use the bundled Colab/Kaggle notebook or [worker/start_runpod.sh](worker/start_runpod.sh) to offload separation and Whisper. The client uploads compressed audio. Runtime and GPU availability vary.
- **Full Editing, LRCLIB Lyrics Diff & Release Export**: Live HTML5 video preview, LRCLIB online lyrics search & side-by-side diff, manual timing editor with Undo, release metadata editor, `.srt/.vtt/.ass/.lrc/.json`, and lossless `.mkv`/`.mp4` softsub muxing.

See [GUIDE.md](GUIDE.md), [worker/WORKER_GUIDE.md](worker/WORKER_GUIDE.md), and [termux/TERMUX_GUIDE.md](termux/TERMUX_GUIDE.md).
