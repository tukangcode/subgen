import json
import subprocess
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from subgen.gui import server
from subgen.translate import translator


def cue(index=1):
    return {"index": index, "start": 1.22, "end": 3.88, "text": "今日は晴れです。", "translation": "Old"}


def answer(idx=1):
    return {"index": idx, "translation": "Hari ini cerah.", "romanization": "Kyō wa hare desu."}


def test_japanese_batches_preserve_source_timing_ids_and_context(monkeypatch):
    prompts, progress = [], []
    def provider(prompt, **kwargs):
        prompts.append(prompt)
        lines = json.loads(prompt.split("Lines to translate:\n")[-1])
        return {"items": [answer(line["index"]) for line in reversed(lines)]}

    monkeypatch.setattr(translator, "call_translation_provider", provider)
    source = [cue(8), cue(11), cue(13)]
    result = translator.translate_cues(
        source, target_lang="id", include_romanization=True, batch_size=2,
        progress_cb=lambda i, n: progress.append((i, n)),
    )
    assert progress == [(1, 2), (2, 2)]
    assert "Japanese (ja)" in prompts[0] and "Indonesian (id)" in prompts[0]
    assert "Hepburn" in prompts[0] and "original Japanese" in prompts[0]
    assert "Hari ini cerah." in prompts[1]
    assert result["translated_count"] == 3
    for before, after in zip(source, result["cues"]):
        assert after == {**before, "translation": "Hari ini cerah.", "romanization": "Kyō wa hare desu."}
        assert before["translation"] == "Old"


@pytest.mark.parametrize("items", [
    [], None, [answer(2)], [answer(), answer()], [answer(1.5)], [answer(True)],
    [{"index": 1, "text": "今日は晴れです。"}], [{**answer(), "translation": "  "}],
    [{**answer(), "translation": "今日は晴れです。"}], [{**answer(), "romanization": "日本語"}],
])
def test_bad_batch_does_not_overwrite_existing_translation(items, monkeypatch):
    monkeypatch.setattr(translator, "call_translation_provider", lambda *a, **k: {"items": items})
    source = [cue()]
    with pytest.raises(ValueError, match="batch 1/1"):
        translator.translate_cues(source, target_lang="id", source_lang="ja", include_romanization=True)
    assert source == [cue()]


def test_provider_cannot_write_to_previous_batch(monkeypatch):
    monkeypatch.setattr(translator, "call_translation_provider", lambda *a, **k: {"items": [answer()]})
    with pytest.raises(ValueError, match="batch 2/2"):
        translator.translate_cues([cue(), cue(2)], target_lang="id", batch_size=1)


def test_translation_to_japanese_uses_target_for_romaji(monkeypatch):
    def provider(prompt, **kwargs):
        assert "Japanese translation" in prompt
        return [{"index": 1, "translation": "今日は晴れです。", "romanization": "Kyō wa hare desu."}]
    monkeypatch.setattr(translator, "call_translation_provider", provider)
    result = translator.translate_cues(
        [{**cue(), "text": "Hari ini cerah."}], source_lang="id", target_lang="ja", include_romanization=True
    )
    assert result["cues"][0]["translation"] == "今日は晴れです。"


@pytest.mark.parametrize("supports_archived", [True, False])
def test_opencode_noisy_stdout_and_command(monkeypatch, supports_archived):
    monkeypatch.setattr(translator.shutil, "which", lambda name: None)
    monkeypatch.setattr(translator, "resolve_tool", lambda name: "/bin/opencode")
    monkeypatch.setattr(translator, "load_secrets", lambda: {})
    def fake_run(cmd, **kwargs):
        if cmd[-1] == "--help":
            return subprocess.CompletedProcess(cmd, 0, stdout="--archived" if supports_archived else "")
        assert ("--archived" in cmd) == supports_archived
        assert cmd[-2] == "--file"
        assert "provider/model" in cmd
        noisy = (
            '\x1b[?25l\x1b[32m[agent] tool log {"event": "read"}\x1b[0m\n'
            '<think>\n[{"index": 1, "translation": "draft"}]\n</think>\n'
            'Answer\n```json\n' + json.dumps({"items": [answer()]}, ensure_ascii=False, indent=2) +
            '\n```\n[time: 4s] {"cost": 0} <thinking>{"items":[{"index": 2}]}</thinking>'
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=noisy)
    monkeypatch.setattr(translator.subprocess, "run", fake_run)
    assert translator._call_opencode_json("prompt", "provider/model") == {"items": [answer()]}


def test_noisy_stdout_without_cues():
    with pytest.raises(ValueError, match="no complete"):
        translator._parse_opencode_output('tool: {}\n<think>[{"index": 1}]</think>\n[done]')


def test_translation_job_cancel_discards_inflight_result_and_stops_next_batch(monkeypatch):
    calls, entered, release = [], threading.Event(), threading.Event()
    def provider(prompt, **kw):
        calls.append(prompt)
        entered.set()
        assert release.wait(5)
        return {"items": [answer()]}

    monkeypatch.setattr(translator, "call_translation_provider", provider)
    tasks = server._TaskManager()
    options = dict(cues=[cue(), cue(2)], batch_size=1)
    task_id = tasks.start_translation(options)
    assert entered.wait(3)
    assert tasks.start_translation(options) is None
    assert tasks.translation_snapshot("wrong", cancel=True) is None
    assert tasks.translation_snapshot(task_id)["batch"] == 1
    assert tasks.translation_snapshot(task_id, cancel=True)["status"] == "cancelling"
    release.set()
    for _ in range(100):
        status = tasks.translation_snapshot(task_id)
        if status["status"] == "cancelled":
            break
        time.sleep(.01)
    assert status["status"] == "cancelled" and "result" not in status and len(calls) == 1


def test_translate_http_and_provider_check(tmp_path, monkeypatch):
    monkeypatch.setattr(translator, "call_translation_provider", lambda *a, **k: {"items": [answer()]})
    monkeypatch.setattr(server, "TASKS", server._TaskManager())
    monkeypatch.setattr(server, "CACHE_DIR", tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), server.SubgenHandler) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        def request(route, data=None):
            body = json.dumps(data).encode() if data is not None else None
            with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/api/{route}", body, timeout=5) as r:
                return json.load(r)
        try:
            test = request("translate/test", {"provider": "opencode"})
            assert test["sample"]["translation"] == "Hari ini cerah."
            submitted = request("translate", {"cues": [cue()], "target_lang": "id", "job_id": "test"})
            for _ in range(100):
                state = request("translate/status?id=" + submitted["id"])
                if state["status"] == "done":
                    break
                time.sleep(.01)
            assert state["result"]["translated_count"] == 1
            assert not (tmp_path / "test" / "edited_cues.json").exists()
            data = request("translate", {"async": False, "cues": [cue()], "target_lang": "id", "job_id": "test"})
            assert json.loads((tmp_path / "test" / "edited_cues.json").read_text("utf8")) == data["cues"]
        finally:
            srv.shutdown()


def test_cli_reexport_preserves_translation_and_romaji(tmp_path):
    from subgen.cli import main
    from subgen.utils.cache import StageCache

    cache = StageCache(tmp_path, "abc")
    saved = [{**cue(), **answer()}]
    cache.write_json("edited_cues.json", saved)
    cache.write_json("transcript_raw.json", {"segments": [cue()]})
    args = ["reexport", "abc", "--cache-dir", str(tmp_path), "--out", str(tmp_path), "--formats", "srt"]
    assert main(args) == 0
    assert cache.read_json("edited_cues.json") == saved
    assert main(args + ["--track", "trilingual"]) == 0
    srt = (tmp_path / "abc.srt").read_text(encoding="utf-8")
    assert "今日は晴れです。\nKyō wa hare desu.\nHari ini cerah." in srt


def test_japanese_segment_keeps_missing_tokens_and_translation_joins_wrapping(monkeypatch):
    from subgen.config import SubgenConfig
    from subgen.post.segment import build_cues

    cfg = SubgenConfig(language="jp")
    assert cfg.language == "ja"
    original = {**cue(), "words": [{"word": "今日", "start": 1.22, "end": 2.33}]}
    rendered = build_cues([original], cfg)[0]
    assert rendered.text == original["text"] and rendered.end == original["end"]
    def provider(prompt, **kwargs):
        assert "今日は晴れです。" in prompt
        return [answer()]

    monkeypatch.setattr(translator, "call_translation_provider", provider)
    text = "今\n日は晴れです。"
    result = translator.translate_cues([{**cue(), "text": text}], target_lang="id")
    assert result["cues"][0]["text"] == text


def test_japanese_word_timing_kept_when_provider_adds_spaces():
    from subgen.config import SubgenConfig
    from subgen.post.segment import build_cues

    words = [{"word": "日 ", "start": 1, "end": 1.4}, {"word": "本 ", "start": 1.4, "end": 2}]
    rendered = build_cues([{"text": "日本", "start": 1, "end": 2, "words": words}], SubgenConfig())[0]
    assert rendered.text == "日本" and rendered.words[1]["start"] == 1.4
    assert words[1]["word"] == "本 "


def test_only_rejoin_stranded_kanji_when_vad_and_audio_support_it(tmp_path):
    import wave
    from array import array

    from subgen.config import SubgenConfig
    from subgen.post.qa import build_qa_report
    from subgen.post.segment import build_cues

    cfg = SubgenConfig(asr_backend="remote_gpu", language="ja", use_vad=True)
    audio = tmp_path / "sample.wav"
    origin = {"word": "興", "start": 1.0, "end": 1.5}
    segments = [
        {"start": 0, "end": 1.0, "text": "どうぞ。"},
        {"start": 1.0, "end": 5.0, "text": "興味がある", "words": [
            origin, {"word": "味", "start": 4.0, "end": 4.2},
            {"word": "がある", "start": 4.2, "end": 5.0},
        ]},
    ]

    def write_clip(onset):
        with wave.open(str(audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(array("h", [0] * int(16000 * onset) + [5000, -5000] * 12000).tobytes())

    write_clip(3.8)
    cues = build_cues(segments, cfg, audio_wav=audio)
    assert len(cues) == 2 and cues[1].text == "興味がある"
    assert cues[1].start == 3.8 and cues[1].end == 5.0
    assert origin == {"word": "興", "start": 1.0, "end": 1.5}
    report = build_qa_report(cues, [], cfg)
    assert any(w["type"] == "estimated_start" and w["cue"] == 2 for w in report["warnings"])

    assert len(build_cues(segments, cfg)) == 3
    cfg.mode = "music"
    assert len(build_cues(segments, cfg, audio_wav=audio)) == 3
    cfg.mode = "speech"
    cfg.use_vad = False
    assert len(build_cues(segments, cfg, audio_wav=audio)) == 3
    cfg.use_vad = True
    write_clip(3.0)  # Sustained sound across the candidate gap is not a restart.
    assert len(build_cues(segments, cfg, audio_wav=audio)) == 3
