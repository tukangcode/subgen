#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNTIME="$ROOT_DIR/_runtime"

export HF_HOME="$RUNTIME/models/huggingface"
export HUGGINGFACE_HUB_CACHE="$RUNTIME/models/huggingface/hub"
export TORCH_HOME="$RUNTIME/models/torch"
export XDG_CACHE_HOME="$RUNTIME/models/xdg"
export PIP_CACHE_DIR="$RUNTIME/pip_cache"
export PATH="$RUNTIME/tools:$PATH"
export PYTHONPATH="$ROOT_DIR/src:${PYTHONPATH:-}"

if [ -x "$RUNTIME/venv/bin/python" ]; then
  PY="$RUNTIME/venv/bin/python"
else
  PY="python3"
fi

PORT="${SUBGEN_PORT:-8765}"
echo "Starting Subgen Web Studio on http://127.0.0.1:${PORT}/"
if command -v termux-open-url >/dev/null 2>&1; then
  (sleep 1 && termux-open-url "http://127.0.0.1:${PORT}/") &
fi

exec "$PY" -m subgen gui --host 127.0.0.1 --port "$PORT" --no-browser
