# Subgen on Termux / Android — Quick Guide

Subgen runs natively on Android inside **Termux** (from F-Droid / GitHub) with **zero root required** and a **100% disposable `_runtime/` folder**.

## 1. Install & Setup (One-Time)
```bash
# 1. Grant access to Android Downloads / Movies / Music (optional but recommended)
termux-setup-storage

# 2. Clone or extract subgen
git clone https://github.com/tukangcode/subgen.git
cd subgen
chmod +x termux/*.sh

# 3. Build portable venv + native ARM64 whisper.cpp inside _runtime/
./termux/setup_termux.sh
```

> **Why `whisper.cpp` on Termux?**
> Standard `faster-whisper` (`ctranslate2`) often lacks prebuilt ARM64 wheels for Termux's Bionic libc. `setup_termux.sh` compiles native **`whisper-cli`** directly into `_runtime/tools/whisper-cli` with ARM64 NEON acceleration, and downloads GGUF/GGML models automatically into `_runtime/models/whisper_cpp/`.

## 2. Launching Subgen on Android
- **Terminal UI (TUI — best directly inside Termux)**:
  ```bash
  ./termux/launch_tui.sh
  ```
- **Web GUI Studio (open in Chrome/Firefox on your phone)**:
  ```bash
  ./termux/launch_gui.sh
  # Open http://127.0.0.1:8765/ in your Android browser
  ```
- **Keep Android from sleeping during long videos**:
  ```bash
  termux-wake-lock
  ./termux/launch_tui.sh
  # When finished: termux-wake-unlock
  ```

## 3. Recommended Phone Settings
- **Speech videos**: `mode=speech`, `model=tiny` (~75 MB) or `base` (~145 MB), `separator=none`.
- **Songs / Music**: `mode=music`, `model=small` (~465 MB), `separator=ffmpeg_bandpass` (fast on phone CPU). Then use **Step 2 (LRCLIB)** to search & compare official lyrics!
- **Media locations**: The TUI automatically scans `/sdcard/Download`, `/sdcard/Movies`, and `/sdcard/Music`.

## 4. Cleaning Cache or Disposing Everything
```bash
./termux/clean_cache.sh
```
Delete `subgen/_runtime/` (or the entire `subgen/` folder) anytime to reclaim 100% of storage.
