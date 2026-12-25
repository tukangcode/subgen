from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = PROJECT_ROOT / "_runtime"
VENV_DIR = RUNTIME_DIR / "venv"
MODELS_DIR = RUNTIME_DIR / "models"
HF_DIR = MODELS_DIR / "huggingface"
TORCH_DIR = MODELS_DIR / "torch"
WHISPER_CPP_DIR = MODELS_DIR / "whisper_cpp"
TOOLS_DIR = RUNTIME_DIR / "tools"
CACHE_DIR = RUNTIME_DIR / "cache"
PIP_CACHE_DIR = RUNTIME_DIR / "pip_cache"
OUTPUT_DIR = PROJECT_ROOT / "output"


def is_termux() -> bool:
    return bool(os.environ.get("TERMUX_VERSION")) or "com.termux" in os.environ.get("PREFIX", "")


def ensure_runtime_dirs() -> None:
    for d in (
        RUNTIME_DIR,
        MODELS_DIR,
        HF_DIR,
        TORCH_DIR,
        WHISPER_CPP_DIR,
        TOOLS_DIR,
        CACHE_DIR,
        OUTPUT_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def configure_portable_env() -> dict[str, str]:
    """Pin all model, hub, torch, and tool caches strictly inside <project>/_runtime/."""
    ensure_runtime_dirs()
    env_map = {
        "HF_HOME": str(HF_DIR),
        "HUGGINGFACE_HUB_CACHE": str(HF_DIR / "hub"),
        "TORCH_HOME": str(TORCH_DIR),
        "XDG_CACHE_HOME": str(MODELS_DIR / "xdg"),
        "PIP_CACHE_DIR": str(PIP_CACHE_DIR),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    for k, v in env_map.items():
        os.environ[k] = v

    tools_str = str(TOOLS_DIR)
    cur_path = os.environ.get("PATH", "")
    if tools_str not in cur_path.split(os.pathsep):
        os.environ["PATH"] = f"{tools_str}{os.pathsep}{cur_path}" if cur_path else tools_str

    return env_map


def resolve_tool(name: str) -> str | None:
    """Prefer portable tool in _runtime/tools/, falling back to system PATH."""
    candidates = (
        TOOLS_DIR / f"{name}.exe",
        TOOLS_DIR / name,
        TOOLS_DIR / "bin" / f"{name}.exe",
        TOOLS_DIR / "bin" / name,
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return shutil.which(name)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def format_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def list_saved_models() -> list[dict[str, Any]]:
    """List cached model files/directories inside _runtime/models/."""
    items: list[dict[str, Any]] = []
    hub_dir = HF_DIR / "hub"
    if hub_dir.exists():
        for p in sorted(hub_dir.iterdir()):
            if p.is_dir() and not p.name.startswith("."):
                size = dir_size_bytes(p)
                items.append(
                    {
                        "name": p.name.replace("models--", "").replace("--", "/"),
                        "engine": "faster-whisper / HuggingFace",
                        "path": str(p),
                        "size_bytes": size,
                        "size_human": format_bytes(size),
                    }
                )
    if WHISPER_CPP_DIR.exists():
        for p in sorted(WHISPER_CPP_DIR.glob("*.bin")):
            size = p.stat().st_size if p.is_file() else 0
            items.append(
                {
                    "name": p.name,
                    "engine": "whisper.cpp (Termux / ARM64 / CPU)",
                    "path": str(p),
                    "size_bytes": size,
                    "size_human": format_bytes(size),
                }
            )
    torch_ckpts = TORCH_DIR / "hub" / "checkpoints"
    if torch_ckpts.exists():
        for p in sorted(torch_ckpts.iterdir()):
            size = dir_size_bytes(p) if p.is_dir() else (p.stat().st_size if p.is_file() else 0)
            items.append(
                {
                    "name": p.name,
                    "engine": "Demucs / PyTorch",
                    "path": str(p),
                    "size_bytes": size,
                    "size_human": format_bytes(size),
                }
            )
    return items


def storage_summary() -> dict[str, Any]:
    buckets = {
        "venv": VENV_DIR,
        "models": MODELS_DIR,
        "tools": TOOLS_DIR,
        "cache": CACHE_DIR,
        "pip_cache": PIP_CACHE_DIR,
        "output": OUTPUT_DIR,
    }
    sizes = {k: dir_size_bytes(p) for k, p in buckets.items()}
    total_runtime = sum(v for k, v in sizes.items() if k != "output")
    return {
        "project_root": str(PROJECT_ROOT),
        "runtime_dir": str(RUNTIME_DIR),
        "paths": {k: str(p) for k, p in buckets.items()},
        "sizes_bytes": sizes,
        "sizes_human": {k: format_bytes(v) for k, v in sizes.items()},
        "total_runtime_bytes": total_runtime,
        "total_runtime_human": format_bytes(total_runtime),
        "models": list_saved_models(),
    }
