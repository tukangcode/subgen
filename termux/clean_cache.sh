#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNTIME="$ROOT_DIR/_runtime"
export PYTHONPATH="$ROOT_DIR/src:${PYTHONPATH:-}"

if [ -x "$RUNTIME/venv/bin/python" ]; then
  PY="$RUNTIME/venv/bin/python"
else
  PY="python3"
fi

echo "============================================================"
echo " Subgen Termux / POSIX Cache & Runtime Cleaner"
echo "============================================================"
echo " 1. Clean heavy audio WAV/stem files (KEEP transcripts)"
echo " 2. Clean ALL stage cache (_runtime/cache)"
echo " 3. Delete downloaded AI models + pip cache (_runtime/models)"
echo " 4. DISPOSE ENTIRE _runtime/ folder (venv + whisper-cli + models + cache)"
echo " 5. Cancel"
echo "============================================================"
read -rp "Choose [1-5]: " CHOICE

case "$CHOICE" in
  1) "$PY" -m subgen clean --audio-only ;;
  2) "$PY" -m subgen clean --all ;;
  3) "$PY" -m subgen clean --models ;;
  4)
    read -rp "Type YES to permanently delete $RUNTIME: " CONFIRM
    if [ "$CONFIRM" = "YES" ]; then
      rm -rf "$RUNTIME"
      echo "Disposed $RUNTIME cleanly."
    else
      echo "Cancelled."
    fi
    ;;
  *) echo "Cancelled." ;;
esac
