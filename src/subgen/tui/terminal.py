"""Small-screen input and output helpers shared by the desktop and Android TUI."""
from __future__ import annotations

import math
import os
import shutil
import unicodedata
from pathlib import Path

from subgen.utils.paths import OUTPUT_DIR

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"


def width() -> int:
    return max(12, min(110, shutil.get_terminal_size((84, 24)).columns))


def clip(text: str, columns: int | None = None) -> str:
    """Fit a single terminal line, including wide Japanese characters."""
    limit = width() if columns is None else columns
    cells = 0
    out = []
    for ch in str(text):
        if not ch.isprintable():
            ch = " "
        if not unicodedata.combining(ch):
            cells += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if cells > limit:
            break
        out.append(ch)
    return "".join(out)


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    return input(f"{CYAN}{prompt}{suffix}: {RESET}").strip() or default


def seconds(prompt: str, default: float) -> float:
    while True:
        try:
            value = float(ask(prompt, str(default)).replace(",", "."))
            if math.isfinite(value):
                return max(0.0, value)
        except ValueError:
            pass
        print("Masukkan angka, misalnya 2.5")


def pause(msg: str = "Press Enter to continue...") -> None:
    input(f"\n{DIM}{msg}{RESET}")


def mobile_output() -> Path:
    for parent in (Path.home() / "storage/downloads", Path("/sdcard/Download")):
        try:
            if parent.is_dir():
                dest = parent / "Subgen"
                dest.mkdir(exist_ok=True)
                if os.access(dest, os.W_OK):
                    return dest
        except OSError:
            continue
    return OUTPUT_DIR


def split_line(text: str) -> tuple[str, str] | None:
    text = text.strip()
    if len(text) < 2:
        return None
    breaks = [i for i, ch in enumerate(text[1:], 1) if ch.isspace() or text[i - 1] in "、。！？"]
    if not breaks:
        if not any(unicodedata.east_asian_width(ch) in ("W", "F") for ch in text):
            return None
        breaks = [i for i in range(1, len(text)) if not unicodedata.combining(text[i])]
    if not breaks:
        return None
    cut = min(breaks, key=lambda i: abs(i - len(text) / 2))
    return text[:cut].rstrip(), text[cut:].lstrip()
