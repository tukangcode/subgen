#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
RUNTIME="$ROOT/_runtime"
TOOLS="$RUNTIME/tools"
WHISPER_REV=c331e9ca30b539cb5104150cabd654b6d6cd011c
usage() {
  echo "bash subgen.sh [--remote | --local]"
  echo "  --remote  Python + FFmpeg, gunakan worker di Colab atau server sendiri"
  echo "  --local   Tambahkan whisper.cpp untuk transkripsi di CPU HP"
}
if (( $# > 1 )); then usage; exit 2; fi
choice="${1:-}"
if [[ -z "$choice" ]]; then
  echo "Subgen • Setup Termux"
  echo "1. Remote GPU (ringan, audio dikirim ke worker)"
  echo "2. Lokal CPU (build whisper.cpp sekali)"
  read -rp "Pilih 1/2 [1], 0 batal > " choice
  choice="${choice:-1}"
fi
case "$choice" in
  1|--remote) backend=remote_gpu ;;
  2|--local) backend=whisper_cpp ;;
  --help|-h) usage; exit 0 ;;
  *) usage; exit 2 ;;
esac
case "$ROOT/" in
  /sdcard/*|/storage/*|/mnt/media_rw/*) echo 'Ekstrak paket di HOME Termux.' >&2; exit 1 ;;
esac

umask 077
mkdir -p "$TOOLS" "$RUNTIME/cache" "$ROOT/output"
export PATH="$TOOLS:$PATH"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PIP_CACHE_DIR="$RUNTIME/pip_cache"
is_android=false
if [[ -n "${TERMUX_VERSION:-}" || "${PREFIX:-}" == *com.termux* ]]; then
  is_android=true
  pkg update -y
  pkg install -y python ffmpeg
fi
for tool in python3 ffmpeg ffprobe; do
  command -v "$tool" >/dev/null || { echo "$tool belum terpasang." >&2; exit 1; }
done
PY=python3
# A source checkout uses YAML. The Android release ships the same presets as JSON.
if [[ -f "$ROOT/configs/speech.yaml" ]] && ! python3 -c 'import yaml' 2>/dev/null; then
  if "$is_android"; then pkg install -y python-pip; fi
  python3 -m venv "$RUNTIME/venv"
  PY="$RUNTIME/venv/bin/python"
  "$PY" -m pip install 'PyYAML>=6'
fi
"$PY" -c 'from subgen.config import SubgenConfig; from subgen.tui.app import SubgenTUI; assert SubgenConfig.from_preset("music").mode == "music"'

if [[ "$backend" == whisper_cpp ]] && ! whisper-cli --help >/dev/null 2>&1; then
  if "$is_android"; then pkg install -y git clang cmake make; fi
  echo "Membangun whisper.cpp. Jika RAM terbatas, gunakan SUBGEN_BUILD_JOBS=1."
  build="$(mktemp -d "$RUNTIME/whisper-build.XXXXXXXX")"
  trap 'rm -rf -- "$build"' EXIT
  git init -q "$build"
  git -C "$build" fetch --depth 1 https://github.com/ggml-org/whisper.cpp.git "$WHISPER_REV"
  git -C "$build" checkout -q --detach "$WHISPER_REV"
  cmake -S "$build" -B "$build/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_TESTS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
  cmake --build "$build/build" --target whisper-cli -j "${SUBGEN_BUILD_JOBS:-2}"
  "$build/build/bin/whisper-cli" --help >/dev/null 2>&1
  cp "$build/build/bin/whisper-cli" "$TOOLS/whisper-cli"
  chmod 700 "$TOOLS/whisper-cli"
  "$TOOLS/whisper-cli" --help >/dev/null 2>&1
fi
printf '%s\n' "$backend" > "$RUNTIME/termux_backend"
echo "Subgen siap ($backend). Untuk membuka lagi, jalankan bash subgen.sh"
