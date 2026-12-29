from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from subgen.config import SubgenConfig
from subgen.translate import translator
from subgen.tui import app, settings, terminal
from subgen.utils import paths

ROOT = Path(__file__).resolve().parents[2]


def answer(monkeypatch, *values):
    replies = iter(values)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))


@pytest.fixture()
def phone(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TERMUX_VERSION", "test")
    monkeypatch.setenv("COLUMNS", "36")
    (tmp_path / "storage/downloads").mkdir(parents=True)
    (tmp_path / "termux_backend").write_text("remote_gpu")
    monkeypatch.setattr(app, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(app, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(paths, "SECRETS_FILE", tmp_path / "secrets.json")
    for var in paths._SECRET_ENV_FALLBACKS.values():
        monkeypatch.delenv(var, raising=False)
    return app.SubgenTUI()


def test_narrow_japanese_and_eof(phone, monkeypatch):
    assert terminal.width() == 36
    assert terminal.clip("A日本語", 5) == "A日本"
    assert terminal.clip("e\u0301あ", 1) == "e\u0301"
    assert terminal.clip("a\x1bb", 3) == "a b"

    def closed(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)
    assert phone.run() == 0


def test_storage_and_change_file_reset(phone, tmp_path, monkeypatch):
    media = tmp_path / "storage/downloads/日本 語.3gp"
    media.touch()
    assert phone.out_dir == media.parent / "Subgen"
    assert phone._scan_media()[0] == media
    phone.job_id = "old"
    phone.cues = [{"text": "prior"}]
    phone._push_undo()
    phone.reference_lyrics = phone.initial_prompt = "old"
    answer(monkeypatch, '"~/storage/downloads/日本 語.3gp"')
    assert phone._pick_media()
    assert phone.source_path == str(media)
    assert phone.metadata.title == "日本 語"
    assert not any((phone.undo_stack, phone.cues, phone.job_id, phone.reference_lyrics, phone.initial_prompt))


def test_no_storage_permission_uses_private_output(phone, monkeypatch):
    monkeypatch.setattr(terminal.os, "access", lambda *_: False)
    assert terminal.mobile_output() == paths.OUTPUT_DIR


@pytest.mark.parametrize("backend,preset,model", [
    ("remote_gpu", "1", "large-v3"), ("remote_gpu", "2", "large-v3"),
    ("whisper_cpp", "1", "tiny"), ("whisper_cpp", "2", "tiny"),
])
def test_quick_generate(phone, tmp_path, monkeypatch, capsys, backend, preset, model):
    paths.save_secrets({"remote_gpu_url": "https://example.invalid"})
    phone._set_backend(backend)
    (tmp_path / "storage/downloads/test.mp4").touch()
    got = []

    def pipeline(**kwargs):
        got.append(kwargs["cfg"])
        return {"job_id": "generated", "language": "ja", "qa": {}, "cues": [], "outputs": ["output/test.srt"]}

    monkeypatch.setattr(app, "run_pipeline", pipeline)
    answer(monkeypatch, preset, "1", "5" if backend == "remote_gpu" else "1", "1", "")
    phone.quick_generate()
    output = capsys.readouterr().out
    assert "test.srt" in output and "failed" not in output
    cfg, = got
    assert (cfg.language, cfg.task, cfg.model_size) == ("ja", "transcribe", model)
    assert cfg.asr_backend == backend and cfg.cpu_threads == 2
    assert cfg.separate_vocals == (preset == "2")
    assert cfg.use_vad == (preset == "1" and backend == "remote_gpu")
    assert cfg.vocal_chunking == (preset == "2" and backend == "remote_gpu")
    assert phone.metadata.language == "ja"


def test_upload_requires_opt_in(phone, monkeypatch):
    paths.save_secrets({"remote_gpu_url": "https://example.invalid"})
    monkeypatch.setattr(app, "run_pipeline", lambda **kwargs: pytest.fail("Unexpected upload"))
    answer(monkeypatch, "")
    phone._execute_pipeline()


def test_japanese_export_resume_and_no_overwrite(phone, tmp_path, monkeypatch):
    phone._new_source("日本.mp4")
    phone.job_id = "test"
    phone.cues = [{"index": 1, "text": "今日は晴れです。", "start": 0.5, "end": 2.1}]
    original = phone.out_dir / "日本.srt"
    original.write_text("original")
    cache = app.StageCache(app.CACHE_DIR, phone.job_id)
    cache.write_json("media_info.json", {"path": phone.source_path})
    cache.write_json("cue_language.json", "ja")
    cache.write_json("tui_mode.json", "music")
    paths.save_secrets({"default_translate_provider": "openrouter"})

    def provider(prompt, provider, model_override):
        assert provider == "openrouter"
        assert "Indonesian" in prompt and "Japanese" in prompt
        return {"items": [{"index": 1, "translation": "Hari ini cerah.", "romanization": "Kyou wa hare desu."}]}

    monkeypatch.setattr(translator, "call_translation_provider", provider)
    answer(monkeypatch, "1", "", "1", "")
    phone.translate_japanese()
    assert original.read_text() == "original"
    indo = original.with_suffix(".id.srt").read_text()
    full = original.with_suffix(".ja-id.srt").read_text()
    assert "00:00:00,500 --> 00:00:02,100" in indo
    assert "晴れ" not in indo and "Hari ini cerah." in indo
    assert "今日は晴れです。\nKyou wa hare desu.\nHari ini cerah." in full
    phone._new_source("other.mp4")
    phone.screen_resume_job()
    assert phone.mode == "music" and phone.metadata.language == "ja"
    assert phone.cues[0]["translation"] == "Hari ini cerah."
    assert phone.cues[0]["start"] == 0.5


def test_editor_japanese_split_and_time_validation(phone, monkeypatch):
    original = "今日も元気です"
    phone.cues = [{"index": 1, "text": original, "start": 0.0, "end": 4.0}]
    answer(monkeypatch, "sp 1", "t 2", "nan", "2,5", "2", "0")
    phone.screen_editor()
    assert len(phone.cues) == 2
    assert "".join(c["text"] for c in phone.cues) == original
    assert phone.cues[1]["start"] == 2.5 and phone.cues[1]["end"] == 2.6
    assert terminal.split_line("あ") is None
    assert terminal.split_line("今日は。明日も。") == ("今日は。", "明日も。")


def test_credentials_are_private_and_never_reused_for_new_worker(phone, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    paths.save_secrets({"remote_gpu_url": "https://old.invalid", "remote_gpu_token": "secret"})
    assert "from-env" not in paths.SECRETS_FILE.read_text()
    if os.name == "posix":
        assert paths.SECRETS_FILE.stat().st_mode & 0o077 == 0
    answer(monkeypatch, "https://new.invalid")
    monkeypatch.setattr(settings.getpass, "getpass", lambda _: "")
    with pytest.raises(ValueError):
        settings.configure_worker()
    assert paths.load_secrets()["remote_gpu_url"] == "https://old.invalid"
    paths.save_secrets({"remote_gpu_url": "https://new.invalid", "remote_gpu_token": "__KEEP__"})
    assert not paths.load_secrets()["remote_gpu_token"]
    assert paths.load_secrets()["gemini_api_key"] == "from-env"


@pytest.mark.skipif(os.name != "posix" or not shutil.which("bash"), reason="POSIX launcher")
def test_android_archive_no_pip_or_compiler(tmp_path):
    spec = importlib.util.spec_from_file_location("release", ROOT / "scripts/build_release.py")
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    release.DIST = tmp_path
    with tarfile.open(release.build_termux_portable_tarball()) as bundle:
        assert not any("/_runtime/" in name or ".egg-info/" in name for name in bundle.getnames())
        bundle.extractall(tmp_path, filter="data")
    project = tmp_path / f"subgen-{release.VERSION}-termux"
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, command in {
        "python3": f'exec "{sys.executable}" -S "$@"',
        "pkg": 'echo "$@" >> "$HOME/pkg.log"',
        "ffmpeg": "exit 0",
        "ffprobe": "exit 0",
    }.items():
        tool = tools / name
        tool.write_text("#!/bin/sh\n" + command + "\n")
        tool.chmod(0o755)
    env = dict(os.environ, TERMUX_VERSION="test", HOME=str(tmp_path), COLUMNS="36",
               PATH=f"{tools}:/usr/bin:/bin", PYTHONPATH=str(project / "src"))
    for mode in ("speech", "music", "fast"):
        obj = json.loads((project / "configs" / f"{mode}.json").read_text())
        assert obj["mode"] == SubgenConfig.from_preset(mode).mode
    proc = subprocess.run(["bash", "subgen.sh"], input="1\n0\n", capture_output=True,
                          cwd=project, env=env, text=True, check=True, timeout=15)
    assert "SUBGEN TERMUX" in proc.stdout
    assert "remote_gpu / small" in proc.stdout
    assert (tmp_path / "pkg.log").read_text().splitlines() == ["update -y", "install -y python ffmpeg"]
    assert not (project / "_runtime/venv").exists()
