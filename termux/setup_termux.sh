#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNTIME="$ROOT_DIR/_runtime"
VENV="$RUNTIME/venv"
TOOLS="$RUNTIME/tools"
MODELS="$RUNTIME/models"

export HF_HOME="$MODELS/huggingface"
export HUGGINGFACE_HUB_CACHE="$MODELS/huggingface/hub"
export TORCH_HOME="$MODELS/torch"
export XDG_CACHE_HOME="$MODELS/xdg"
export PIP_CACHE_DIR="$RUNTIME/pip_cache"

echo "============================================================"
echo " Subgen Termux / Android Portable Setup"
echo "============================================================"
echo " Runtime folder (100% disposable): $RUNTIME"
echo "============================================================"

mkdir -p "$RUNTIME" "$MODELS/whisper_cpp" "$MODELS/huggingface/hub" "$TOOLS" "$RUNTIME/cache" "$ROOT_DIR/output"

if command -v pkg >/dev/null 2>&1; then
  echo "[1/4] Installing Termux system packages (python, ffmpeg, git, clang, cmake, make)..."
  pkg update -y
  pkg install -y python ffmpeg git clang cmake make
else
  echo "[1/4] Non-Termux POSIX shell detected; ensure python3, ffmpeg, git, cmake, and clang/gcc are installed."
fi

if [ ! -x "$VENV/bin/python" ]; then
  echo "[2/4] Creating isolated portable venv in $VENV..."
  python3 -m venv "$VENV"
fi

echo "[3/4] Installing subgen core package into portable venv..."
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -e "$ROOT_DIR"

echo "[4/4] Building native whisper.cpp (fast ARM64/NEON ASR engine for Termux)..."
if [ ! -x "$TOOLS/whisper-cli" ] || ! "$TOOLS/whisper-cli" --help >/dev/null 2>&1; then
  BUILD_TMP="$RUNTIME/whisper_cpp_src"
  rm -rf "$BUILD_TMP"
  git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git "$BUILD_TMP"
  cmake -S "$BUILD_TMP" -B "$BUILD_TMP/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_TESTS=OFF
  cmake --build "$BUILD_TMP/build" --target whisper-cli -j "$(nproc 2>/dev/null || echo 2)"
  cp "$BUILD_TMP/build/bin/whisper-cli" "$TOOLS/whisper-cli"
  chmod +x "$TOOLS/whisper-cli"
  rm -rf "$BUILD_TMP"
  "$TOOLS/whisper-cli" --help >/dev/null 2>&1
  echo "Installed native whisper-cli into $TOOLS/whisper-cli"
else
  echo "whisper-cli already present in $TOOLS/whisper-cli"
fi

echo ""
echo "============================================================"
echo " Termux Setup Complete!"
echo "   Run TUI : ./termux/launch_tui.sh"
echo "   Run GUI : ./termux/launch_gui.sh  (open http://127.0.0.1:8765)"
echo "   Clean   : ./termux/clean_cache.sh"
echo " Tip: Run 'termux-setup-storage' once to access /sdcard/Download"
echo "============================================================"
