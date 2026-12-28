from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from subgen.asr.cloud import _extract_json_block, _http_error_detail, call_llm_json
from subgen.utils.paths import load_secrets, resolve_tool

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

SUPPORTED_TARGET_LANGUAGES = {
    "en": "English",
    "id": "Indonesian",
    "ja": "Japanese",
    "ru": "Russian",
    "es": "Spanish",
    "zh": "Chinese (Simplified)",
    "zh-TW": "Chinese (Traditional)",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
}

STYLE_PROMPTS = {
    "song_lyrics": (
        "Translate as natural, singable/poetic song lyrics preserving emotional tone, imagery, "
        "and consistent chorus phrasing across the whole song."
    ),
    "natural_subtitles": (
        "Translate as concise, natural video subtitles that read smoothly at speaking/singing speed."
    ),
    "literal": (
        "Translate faithfully and accurately, preserving the literal meaning of each line."
    ),
}


def _call_openrouter_json(prompt: str, model_override: str = "") -> Any:
    secrets = load_secrets()
    key = secrets.get("openrouter_api_key", "").strip()
    if not key:
        raise RuntimeError(
            "OpenRouter API key not configured. Add it in GUI Tab 5 (_runtime/secrets.json) or set OPENROUTER_API_KEY."
        )
    model = (model_override or secrets.get("openrouter_model") or "google/gemini-2.0-flash-001").strip()
    payload = {
        "model": model,
        "temperature": 0.15,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You are an expert multilingual lyric & subtitle translator. Return ONLY valid JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/tukangcode/subgen",
            "X-Title": "Subgen Studio",
            "User-Agent": "subgen/0.5",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenRouter API error — {_http_error_detail(exc)}") from exc
    content = raw["choices"][0]["message"]["content"]
    return _extract_json_block(content)


def _resolve_opencode_cmd(model: str = "") -> list[str]:
    """Build cross-platform safe command for `opencode run --archived` (Windows npm shims + POSIX)."""
    cmd_bin = shutil.which("opencode.cmd") or resolve_tool("opencode")
    if not cmd_bin:
        raise RuntimeError(
            "OpenCode CLI was not found on PATH. Install OpenCode or switch provider to Gemini / OpenRouter / OpenAI."
        )

    lower = cmd_bin.lower()
    if os.name == "nt" and lower.endswith(".ps1"):
        base = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", cmd_bin]
    elif os.name == "nt" and lower.endswith((".cmd", ".bat")):
        base = ["cmd", "/c", cmd_bin]
    else:
        base = [cmd_bin]

    args = base + ["run", "--archived", "--format", "default"]
    if model.strip():
        args += ["--model", model.strip()]
    return args


def _call_opencode_json(prompt: str, model_override: str = "") -> Any:
    """Invoke local OpenCode CLI in an isolated empty temp directory as a pure JSON translator."""
    secrets = load_secrets()
    model = (model_override or secrets.get("opencode_model") or "").strip()
    base_cmd = _resolve_opencode_cmd(model=model)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        input_file = tmp_dir / "cues_to_translate.txt"
        input_file.write_text(prompt, encoding="utf-8")

        msg = (
            "Read the attached file cues_to_translate.txt and follow its instructions strictly. "
            "Do NOT create, modify, or run any files or commands. "
            "Respond with ONLY the raw JSON object requested, with no markdown prose before or after."
        )
        cmd = base_cmd + ["--file", str(input_file), msg]
        proc = subprocess.run(
            cmd,
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        if proc.returncode != 0:
            err = _ANSI_RE.sub("", proc.stderr or proc.stdout or "").strip()[:400]
            raise RuntimeError(f"OpenCode CLI exited with code {proc.returncode}: {err}")

        cleaned = _ANSI_RE.sub("", proc.stdout or "").strip()
        if not cleaned:
            raise RuntimeError("OpenCode CLI returned empty output.")
        return _extract_json_block(cleaned)


def call_translation_provider(prompt: str, provider: str = "gemini", model_override: str = "") -> Any:
    prov = (provider or "gemini").lower().strip()
    if prov == "gemini":
        return call_llm_json(prompt, provider="gemini")
    if prov == "openai":
        return call_llm_json(prompt, provider="openai")
    if prov == "openrouter":
        return _call_openrouter_json(prompt, model_override=model_override)
    if prov == "opencode":
        return _call_opencode_json(prompt, model_override=model_override)
    raise ValueError(f"Unsupported translation provider: {provider}")


def translate_cues(
    cues: list[dict[str, Any]],
    target_lang: str = "en",
    provider: str = "gemini",
    source_lang: str = "auto",
    style: str = "song_lyrics",
    include_romanization: bool = False,
    title: str = "",
    artist: str = "",
    model_override: str = "",
    batch_size: int = 35,
) -> dict[str, Any]:
    """Translate subtitle cues in song-aware batches while strictly preserving timestamps."""
    if not cues:
        return {"cues": [], "translated_count": 0, "provider": provider, "message": "No cues to translate."}

    target_name = SUPPORTED_TARGET_LANGUAGES.get(target_lang, target_lang)
    style_desc = STYLE_PROMPTS.get(style, STYLE_PROMPTS["song_lyrics"])
    batch_size = max(10, min(60, int(batch_size)))

    meta_bits = []
    if title:
        meta_bits.append(f"Title: {title}")
    if artist:
        meta_bits.append(f"Artist: {artist}")
    if source_lang and source_lang not in ("auto", "und"):
        meta_bits.append(f"Source language: {source_lang}")
    meta_line = (" | ".join(meta_bits) + "\n") if meta_bits else ""

    rom_rule = (
        "Also include a concise `romanization` field for each line (Romaji for Japanese, "
        "Pinyin for Chinese, Latin transliteration for Russian/Cyrillic/Korean; leave empty string if already Latin script)."
        if include_romanization
        else "Set `romanization` to empty string \"\"."
    )

    translated_map: dict[int, tuple[str, str]] = {}
    total = len(cues)

    for start_idx in range(0, total, batch_size):
        chunk = cues[start_idx : start_idx + batch_size]
        # Provide up to 3 previous lines as read-only context for chorus/pronoun consistency
        ctx_prev = cues[max(0, start_idx - 3) : start_idx]
        ctx_block = ""
        if ctx_prev:
            ctx_lines = [f"- {str(c.get('text', '')).replace(chr(10), ' ')}" for c in ctx_prev]
            ctx_block = "Previous lines for context only (DO NOT include in output):\n" + "\n".join(ctx_lines) + "\n\n"

        items_in = [{"index": start_idx + k + 1, "text": str(c.get("text", ""))} for k, c in enumerate(chunk)]
        prompt = (
            f"Translate the following subtitle/lyric lines into {target_name} ({target_lang}).\n"
            f"{meta_line}"
            f"Style: {style_desc}\n"
            f"{rom_rule}\n\n"
            f"{ctx_block}"
            "STRICT RULES:\n"
            "1. Keep the EXACT SAME number of items and the EXACT SAME `index` integers.\n"
            "2. Never merge, split, skip, or reorder lines.\n"
            "3. Keep each translation concise and readable as subtitles (max 2 short lines).\n"
            'Return ONLY valid JSON: {"items": [{"index": 1, "translation": "...", "romanization": "..."}]}\n\n'
            f"Lines to translate:\n{json.dumps(items_in, ensure_ascii=False)}"
        )

        parsed = call_translation_provider(prompt, provider=provider, model_override=model_override)
        out_items = parsed.get("items", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        for it in out_items:
            if not isinstance(it, dict) or "index" not in it:
                continue
            try:
                idx_num = int(it["index"])
            except (TypeError, ValueError):
                continue
            tr_txt = str(it.get("translation") or it.get("text") or "").strip()
            rom_txt = str(it.get("romanization") or "").strip() if include_romanization else ""
            translated_map[idx_num] = (tr_txt, rom_txt)

    updated: list[dict[str, Any]] = []
    count_done = 0
    for i, c in enumerate(cues, start=1):
        tr_txt, rom_txt = translated_map.get(i, (str(c.get("translation", "")), str(c.get("romanization", ""))))
        if tr_txt:
            count_done += 1
        updated.append(
            {
                **c,
                "index": i,
                "translation": tr_txt,
                "romanization": rom_txt if include_romanization else str(c.get("romanization", "")),
            }
        )

    return {
        "provider": provider,
        "target_lang": target_lang,
        "style": style,
        "include_romanization": include_romanization,
        "translated_count": count_done,
        "total_cues": len(updated),
        "cues": updated,
        "message": f"Translated {count_done}/{len(updated)} cues into {target_name} via {provider}.",
    }
