#!/usr/bin/env bash
set -euo pipefail

PORT="${SUBGEN_WORKER_PORT:-8899}"
TOKEN="${SUBGEN_WORKER_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')}"
export SUBGEN_WORKER_TOKEN="$TOKEN"
export SUBGEN_GPU_MODEL="${SUBGEN_GPU_MODEL:-large-v3-turbo}"

echo "============================================================"
echo " Subgen RunPod GPU Worker Setup"
echo "============================================================"
apt-get -qq update && apt-get -qq install -y ffmpeg
pip -q install faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12 fastapi uvicorn python-multipart "audio-separator[gpu]"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ""
echo "============================================================"
echo " SUBGEN RUNPOD WORKER READY!"
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo " RunPod HTTPS URL : https://${RUNPOD_POD_ID}-${PORT}.proxy.runpod.net"
else
  echo " Worker Local URL : http://0.0.0.0:${PORT}"
fi
echo " Auth Token       : ${TOKEN}"
echo "============================================================"
echo "Expose HTTP port ${PORT} in RunPod Pod settings, then paste URL & Token into Subgen Tab 5."

exec uvicorn subgen_gpu_worker:app --app-dir "$SCRIPT_DIR" --host 0.0.0.0 --port "$PORT"
