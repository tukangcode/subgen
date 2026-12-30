from __future__ import annotations

import json
import os
import shutil
import sys
import sysconfig
from pathlib import Path, PureWindowsPath
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = PROJECT_ROOT / "_runtime"
PYTHON_DIR = RUNTIME_DIR / "python"
VENV_DIR = RUNTIME_DIR / "venv"
MODELS_DIR = RUNTIME_DIR / "models"
HF_DIR = MODELS_DIR / "huggingface"
TORCH_DIR = MODELS_DIR / "torch"
WHISPER_CPP_DIR = MODELS_DIR / "whisper_cpp"
MDX_MODELS_DIR = MODELS_DIR / "audio_separator"
TOOLS_DIR = RUNTIME_DIR / "tools"
CACHE_DIR = RUNTIME_DIR / "cache"
PIP_CACHE_DIR = RUNTIME_DIR / "pip_cache"
SECRETS_FILE = RUNTIME_DIR / "secrets.json"
OUTPUT_DIR = PROJECT_ROOT / "output"

_SECRET_ENV_FALLBACKS = {
    "gemini_api_key": "GEMINI_API_KEY",
    "gemini_model": "SUBGEN_GEMINI_MODEL",
    "openrouter_api_key": "OPENROUTER_API_KEY",
    "openrouter_model": "SUBGEN_OPENROUTER_MODEL",
    "groq_api_key": "GROQ_API_KEY",
    "groq_model": "SUBGEN_GROQ_MODEL",
    "openai_api_key": "OPENAI_API_KEY",
    "openai_base_url": "OPENAI_BASE_URL",
    "openai_model": "SUBGEN_OPENAI_MODEL",
    "opencode_model": "SUBGEN_OPENCODE_MODEL",
    "default_translate_provider": "SUBGEN_TRANSLATE_PROVIDER",
    "remote_gpu_url": "SUBGEN_REMOTE_URL",
    "remote_gpu_token": "SUBGEN_REMOTE_TOKEN",
}

_SECRET_DEFAULTS = {
    "gemini_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    "openrouter_api_key": "",
    "openrouter_model": "google/gemini-2.0-flash-001",
    "groq_api_key": "",
    "groq_model": "whisper-large-v3-turbo",
    "openai_api_key": "",
    "openai_base_url": "https://api.openai.com/v1",
    "openai_model": "gpt-4o-mini",
    "opencode_model": "",
    "default_translate_provider": "gemini",
    "remote_gpu_url": "",
    "remote_gpu_token": "",
}


def is_termux() -> bool:
    return bool(os.environ.get("TERMUX_VERSION")) or "com.termux" in os.environ.get("PREFIX", "")


def ensure_runtime_dirs() -> None:
    for d in (
        RUNTIME_DIR,
        MODELS_DIR,
        HF_DIR,
        TORCH_DIR,
        WHISPER_CPP_DIR,
        MDX_MODELS_DIR,
        TOOLS_DIR,
        CACHE_DIR,
        OUTPUT_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def configure_portable_env() -> dict[str, str]:
    """Pin all model, hub, ONNX, torch, and tool caches strictly inside <project>/_runtime/."""
    ensure_runtime_dirs()
    env_map = {
        "HF_HOME": str(HF_DIR),
        "HUGGINGFACE_HUB_CACHE": str(HF_DIR / "hub"),
        "TORCH_HOME": str(TORCH_DIR),
        "XDG_CACHE_HOME": str(MODELS_DIR / "xdg"),
        "AUDIO_SEPARATOR_MODEL_DIR": str(MDX_MODELS_DIR),
        "PIP_CACHE_DIR": str(PIP_CACHE_DIR),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "PYTHONNOUSERSITE": "1",
    }
    for k, v in env_map.items():
        os.environ[k] = v

    tools_str = str(TOOLS_DIR)
    cur_path = os.environ.get("PATH", "")
    if tools_str not in cur_path.split(os.pathsep):
        os.environ["PATH"] = f"{tools_str}{os.pathsep}{cur_path}" if cur_path else tools_str

    return env_map


def load_secrets() -> dict[str, str]:
    """Load portable API keys & remote worker settings from _runtime/secrets.json (+ env fallbacks)."""
    data = dict(_SECRET_DEFAULTS)
    if SECRETS_FILE.exists():
        try:
            raw = json.loads(SECRETS_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k in data:
                    if isinstance(raw.get(k), str):
                        data[k] = raw[k].strip()
        except Exception:
            pass
    for k, env_name in _SECRET_ENV_FALLBACKS.items():
        if not data.get(k) and os.environ.get(env_name):
            data[k] = os.environ[env_name].strip()
    return data


def save_secrets(updates: dict[str, Any]) -> dict[str, str]:
    """Persist API keys strictly inside _runtime/secrets.json (disposable & gitignored)."""
    ensure_runtime_dirs()
    current = load_secrets()
    for k in _SECRET_DEFAULTS:
        if k in updates and updates[k] is not None:
            val = str(updates[k]).strip()
            # Keep existing secret if UI sent masked sentinel
            if val == "__KEEP__":
                continue
            current[k] = val
    SECRETS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def mask_secrets(secrets: dict[str, str]) -> dict[str, Any]:
    """Return safe UI summary without leaking full API keys."""
    def _mask(v: str) -> str:
        if not v:
            return ""
        if len(v) <= 8:
            return "*" * len(v)
        return f"{v[:4]}...{v[-4:]}"

    return {
        "gemini_configured": bool(secrets.get("gemini_api_key")),
        "gemini_masked": _mask(secrets.get("gemini_api_key", "")),
        "gemini_model": secrets.get("gemini_model") or "gemini-2.5-flash",
        "openrouter_configured": bool(secrets.get("openrouter_api_key")),
        "openrouter_masked": _mask(secrets.get("openrouter_api_key", "")),
        "openrouter_model": secrets.get("openrouter_model") or "google/gemini-2.0-flash-001",
        "groq_configured": bool(secrets.get("groq_api_key")),
        "groq_masked": _mask(secrets.get("groq_api_key", "")),
        "groq_model": secrets.get("groq_model") or "whisper-large-v3-turbo",
        "openai_configured": bool(secrets.get("openai_api_key")),
        "openai_masked": _mask(secrets.get("openai_api_key", "")),
        "openai_base_url": secrets.get("openai_base_url") or "https://api.openai.com/v1",
        "openai_model": secrets.get("openai_model") or "gpt-4o-mini",
        "opencode_model": secrets.get("opencode_model") or "",
        "default_translate_provider": secrets.get("default_translate_provider") or "gemini",
        "remote_gpu_configured": bool(secrets.get("remote_gpu_url")),
        "remote_gpu_url": secrets.get("remote_gpu_url") or "",
        "remote_gpu_token_masked": _mask(secrets.get("remote_gpu_token", "")),
        "secrets_path": str(SECRETS_FILE),
    }


def resolve_tool(name: str) -> str | None:
    """Prefer portable tool in _runtime/tools/, falling back to system PATH."""
    candidates = (
        TOOLS_DIR / f"{name}.exe",
        TOOLS_DIR / f"{name}.cmd",
        TOOLS_DIR / f"{name}.ps1",
        TOOLS_DIR / name,
        TOOLS_DIR / "bin" / f"{name}.exe",
        TOOLS_DIR / "bin" / name,
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return shutil.which(name) or shutil.which(f"{name}.cmd") or shutil.which(f"{name}.ps1")


def to_portable_rel(path: Path, base: Path) -> str:
    """Convert path under base to portable POSIX relative path (survives E:\\ <-> F:\\ USB switches)."""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path)


def from_portable_rel(stored: str, base: Path) -> Path:
    """Resolve stored relative or legacy absolute path cleanly even if USB drive letter changed."""
    is_win_abs = len(stored) >= 3 and stored[1] == ":" and stored[2] in ("\\", "/")
    p = Path(stored)
    if not p.is_absolute() and not is_win_abs:
        return (base / p).resolve()
    if p.exists():
        return p
    # Fallback: recover relative suffix after '_runtime/cache/<job_id>/' if drive letter changed
    parts = PureWindowsPath(stored).parts if is_win_abs else p.parts
    if base.name in parts:
        idx = parts.index(base.name)
        cand = base.joinpath(*parts[idx + 1 :])
        if cand.exists():
            return cand
    return p


def resolve_portable_media_path(stored: str) -> Path:
    """Resolve a media path even if an external SSD switched drive letters (e.g. E:\\ -> F:\\)."""
    p = Path(stored)
    if p.exists():
        return p
    if p.drive and PROJECT_ROOT.drive and p.drive.upper() != PROJECT_ROOT.drive.upper():
        swapped = Path(PROJECT_ROOT.drive + str(p)[len(p.drive) :])
        if swapped.exists():
            return swapped
    for search_dir in (PROJECT_ROOT.parent, OUTPUT_DIR, PROJECT_ROOT):
        cand = search_dir / p.name
        if cand.exists():
            return cand
    return p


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
    if MDX_MODELS_DIR.exists():
        for p in sorted(MDX_MODELS_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in (".onnx", ".ckpt", ".pth", ".safetensors"):
                size = p.stat().st_size
                items.append(
                    {
                        "name": p.name,
                        "engine": "MDX-Net / ONNX Vocal Separator",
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


def is_portable_python(exe: Path | str | None = None, project_root: Path | None = None) -> bool:
    """Return True if the active Python interpreter is self-contained inside <project>."""
    root = (project_root or PROJECT_ROOT).resolve()
    raw_exe = Path(os.path.abspath(str(exe or sys.executable)))
    try:
        raw_exe.relative_to(root)
    except ValueError:
        # Also test resolved path in case of macOS/Windows drive-alias symlinks
        try:
            raw_exe.resolve().relative_to(root)
        except ValueError:
            return False

    if raw_exe.is_symlink():
        try:
            raw_exe.resolve().relative_to(root)
        except ValueError:
            return False

    for cfg_dir in (raw_exe.parent, raw_exe.parent.parent):
        cfg = cfg_dir / "pyvenv.cfg"
        if cfg.exists():
            home_val = ""
            try:
                for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        if k.strip().lower() == "home":
                            home_val = v.strip()
                            break
            except OSError:
                return False
            if not home_val:
                return False
            try:
                Path(home_val).resolve().relative_to(root)
            except ValueError:
                return False
    return True


def sync_portable_pth(
    site_packages: Path | None = None,
    project_root: Path | None = None,
    python_root: Path | None = None,
) -> dict[str, Any]:
    """Ensure portable Python inside <project>/_runtime uses relative paths (no hardcoded drive letters)."""
    root = (project_root or PROJECT_ROOT).resolve()
    src_dir = root / "src"
    if site_packages is None:
        purelib = sysconfig.get_path("purelib")
        site_packages = Path(purelib) if purelib else Path(sys.prefix) / "Lib" / "site-packages"
    sp = Path(os.path.abspath(str(site_packages)))
    py_root = Path(os.path.abspath(str(python_root or sys.prefix)))

    try:
        sp.resolve().relative_to(root)
    except ValueError:
        return {"portable": False, "site_packages": str(sp), "removed_editable": [], "patched_embed_pth": []}

    sp.mkdir(parents=True, exist_ok=True)
    rel_src = os.path.relpath(src_dir, sp.resolve())
    pth_file = sp / "_subgen_portable.pth"
    pth_file.write_text(f"{rel_src}\n", encoding="utf-8")

    removed: list[str] = []
    for pattern in (
        "__editable__.subgen-*.pth",
        "__editable___subgen_*_finder.py",
        "subgen.egg-link",
    ):
        for stale in sp.glob(pattern):
            try:
                stale.unlink()
                removed.append(stale.name)
            except OSError:
                pass

    patched_embed_pth: list[str] = []
    for embed_pth in py_root.glob("python*._pth"):
        raw_lines = embed_pth.read_text(encoding="utf-8", errors="ignore").splitlines()
        lines = [ln.strip() for ln in raw_lines if ln.strip()]
        rel_from_py = os.path.relpath(src_dir, py_root.resolve())
        out_lines: list[str] = []
        has_site = False
        for ln in lines:
            if ln.replace(" ", "") == "#importsite":
                if not has_site:
                    out_lines.append("import site")
                    has_site = True
            else:
                if ln == "import site":
                    has_site = True
                if ln not in out_lines:
                    out_lines.append(ln)
        site_rel = r"Lib\site-packages" if os.name == "nt" else "Lib/site-packages"
        for needed in (".", site_rel, rel_from_py):
            if needed not in out_lines:
                if "import site" in out_lines:
                    out_lines.insert(out_lines.index("import site"), needed)
                else:
                    out_lines.append(needed)
        if not has_site:
            out_lines.append("import site")
        embed_pth.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        patched_embed_pth.append(embed_pth.name)

    return {
        "portable": True,
        "site_packages": str(sp),
        "pth_file": str(pth_file),
        "rel_src": rel_src,
        "removed_editable": removed,
        "patched_embed_pth": patched_embed_pth,
    }


def storage_summary() -> dict[str, Any]:
    buckets = {
        "python": PYTHON_DIR,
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


if __name__ == "__main__":
    if "--sync-portable-pth" in sys.argv[1:]:
        print(json.dumps(sync_portable_pth(), indent=2))

