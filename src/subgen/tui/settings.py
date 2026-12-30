"""Manage TUI credentials and explicitly requested connection checks."""
from __future__ import annotations

import getpass
from urllib.parse import urlsplit

from subgen.asr.remote_gpu import check_remote_gpu
from subgen.translate.translator import translate_cues
from subgen.tui.terminal import ask, clip
from subgen.utils.paths import load_secrets, save_secrets


def _address(prompt: str, previous: str) -> str:
    url = ask(prompt, previous).rstrip("/")
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or any(c.isspace() for c in url)):
        raise ValueError("Gunakan URL dasar worker/API tanpa token, query, atau fragmen.")
    if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        print("HTTP tanpa enkripsi. Token dan data dapat terbaca di jaringan.")
        if ask("Tetap gunakan alamat ini? 1 ya / 0 batal", "0") != "1":
            raise ValueError("Dibatalkan.")
    return url


def _secret(label: str, changed: bool = False) -> str:
    hint = "alamat baru, isi ulang" if changed else "Enter tetap"
    value = getpass.getpass(f"{label} ({hint}, - hapus) > ").strip()
    if value == "-":
        return ""
    if changed and not value:
        raise ValueError("Masukkan token/key baru atau ketik - untuk tanpa token.")
    return value or "__KEEP__"


def configure_worker() -> None:
    previous = load_secrets()["remote_gpu_url"].rstrip("/")
    url = _address("Worker URL", previous)
    token = _secret("Token", url != previous and bool(load_secrets()["remote_gpu_token"]))
    save_secrets({"remote_gpu_url": url, "remote_gpu_token": token})


def configure_provider(groq: bool = False) -> None:
    cfg = load_secrets()
    changes = {}
    if groq:
        provider = "groq"
    else:
        print("1 Gemini       2 OpenRouter\n3 OpenAI API   4 OpenCode CLI")
        provider = {"1": "gemini", "2": "openrouter", "3": "openai", "4": "opencode"}.get(ask("Provider"))
        if not provider:
            return
        changes["default_translate_provider"] = provider
    changed = False
    if provider == "openai":
        previous = cfg["openai_base_url"].rstrip("/")
        changes["openai_base_url"] = _address("Base URL", previous)
        changed = previous != changes["openai_base_url"]
    if provider != "opencode":
        changes[f"{provider}_api_key"] = _secret("API key", changed)
    model = f"{provider}_model"
    changes[model] = ask("Model", cfg[model])
    save_secrets(changes)


def test_worker() -> None:
    info = check_remote_gpu()
    if info.get("status") != "ok":
        raise ValueError("Worker tidak siap.")
    gpu = info.get("gpu") or {}
    print(clip(f"Subgen {info.get('version', '?')} • {gpu.get('name', '?')}"))
    print(f"CUDA {'ON' if gpu.get('cuda') else 'OFF (CPU)'}")
    if gpu.get("vram_gb"):
        print(f"VRAM {gpu['vram_gb']} GB")
    for engine, enabled in (info.get("engines") or {}).items():
        print(clip(f"{engine} {'OK' if enabled else '-'}"))
    print("VAD retry", "OK" if info.get("sparse_vad_retry") else "-")


def test_provider() -> None:
    sample = "今日は晴れです。"
    print(sample)
    cue = translate_cues(
        [{"index": 1, "text": sample}], source_lang="ja", target_lang="id",
        style="natural_subtitles", provider=load_secrets()["default_translate_provider"],
        include_romanization=True,
    )["cues"][0]
    print(cue["romanization"])
    print(cue["translation"])
