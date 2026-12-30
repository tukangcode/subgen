#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT"
case "$ROOT/" in
  /sdcard/*|/storage/*|/mnt/media_rw/*)
    echo 'Ekstrak paket di HOME Termux, lalu jalankan dari sana agar token tetap privat.' >&2
    exit 1 ;;
esac
if [[ $# -gt 0 || ! -s _runtime/termux_backend ]]; then
  bash termux/setup_termux.sh "$@"
  if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then exit 0; fi
fi
exec bash termux/launch_tui.sh
