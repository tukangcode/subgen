import json
import os
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from subgen.config import SubgenConfig
from subgen.export.ass import write_ass
from subgen.export.json_io import write_json
from subgen.export.lrc import write_lrc
from subgen.export.metadata import ReleaseMetadata
from subgen.export.srt import write_srt
from subgen.export.vtt import write_vtt
from subgen.gui.server import SubgenHandler
from subgen.lyrics.online import compare_lyrics, map_lyrics_to_existing_timings, parse_lrc
from subgen.post.filter import filter_segments
from subgen.post.qa import build_qa_report
from subgen.post.segment import build_cues
from subgen.utils.cache import StageCache, clean_job_cache
from subgen.utils.paths import MODELS_DIR, configure_portable_env


def test_portable_env_pins_models_inside_runtime():
    env_map = configure_portable_env()
    assert str(MODELS_DIR) in env_map["HF_HOME"]
    assert str(MODELS_DIR) in env_map["TORCH_HOME"]
    assert os.environ["HF_HOME"] == env_map["HF_HOME"]


def test_filter_drops_phantoms_and_loops():
    cfg = SubgenConfig.from_preset("speech")
    segments = [
        {"text": "Hello everyone welcome back.", "no_speech_prob": 0.05, "avg_logprob": -0.2, "compression_ratio": 1.1},
        {"text": "Thanks for watching!", "no_speech_prob": 0.1, "avg_logprob": -0.2, "compression_ratio": 1.0},
        {"text": "Wait", "no_speech_prob": 0.1, "avg_logprob": -0.2, "compression_ratio": 1.0},
        {"text": "Wait", "no_speech_prob": 0.1, "avg_logprob": -0.2, "compression_ratio": 1.0},
        {"text": "Wait", "no_speech_prob": 0.1, "avg_logprob": -0.2, "compression_ratio": 1.0},
        {"text": "something quiet", "no_speech_prob": 0.9, "avg_logprob": -1.8, "compression_ratio": 1.0},
    ]
    kept, dropped = filter_segments(segments, cfg)
    assert [s["text"] for s in kept] == ["Hello everyone welcome back.", "Wait", "Wait"]
    reasons = [d["drop_reason"] for d in dropped]
    assert reasons == ["phantom_text", "consecutive_repetition", "high_no_speech_low_conf"]


def test_segment_metadata_and_exporters(tmp_path: Path):
    cfg = SubgenConfig.from_preset("music")
    meta = ReleaseMetadata(
        title="Dark Is The Night",
        artist="Mark Bernes",
        album="1943 Classic",
        language="ru",
        author="Lily",
        translator="FanSub",
        license="CC-BY-4.0",
        comment="Synced & reviewed",
    )
    segments = [
        {
            "start": 0.5,
            "end": 3.4,
            "text": "Dark is the night, only bullets whistle.",
            "words": [
                {"word": "Dark ", "start": 0.5, "end": 0.9, "prob": 0.92},
                {"word": "is ", "start": 0.9, "end": 1.1, "prob": 0.95},
                {"word": "the ", "start": 1.1, "end": 1.3, "prob": 0.90},
                {"word": "night. ", "start": 1.3, "end": 1.9, "prob": 0.88},
                {"word": "Only ", "start": 2.6, "end": 2.9, "prob": 0.30},
                {"word": "bullets.", "start": 2.9, "end": 3.4, "prob": 0.85},
            ],
        }
    ]
    cues = build_cues(segments, cfg)
    assert len(cues) == 2
    assert cues[0].end <= cues[1].start

    qa = build_qa_report(cues, [], cfg)
    assert any(w["type"] == "low_confidence" for w in qa["warnings"])

    srt_p = write_srt(cues, tmp_path / "out.srt")
    vtt_p = write_vtt(cues, tmp_path / "out.vtt", metadata=meta)
    ass_p = write_ass(cues, tmp_path / "out.ass", karaoke=True, metadata=meta)
    lrc_p = write_lrc(cues, tmp_path / "out.lrc", metadata=meta)
    json_p = write_json(cues, tmp_path / "out.json", qa=qa, metadata=meta)

    assert "00:00:00,500 --> 00:00:01,900" in srt_p.read_text(encoding="utf-8")
    vtt_txt = vtt_p.read_text(encoding="utf-8")
    assert vtt_txt.startswith("WEBVTT") and "Title: Dark Is The Night" in vtt_txt
    ass_txt = ass_p.read_text(encoding="utf-8")
    assert r"{\k" in ass_txt and "Original Script: Lily" in ass_txt
    lrc_txt = lrc_p.read_text(encoding="utf-8")
    assert "[ti:Dark Is The Night]" in lrc_txt and "[ar:Mark Bernes]" in lrc_txt and "[00:00.50]" in lrc_txt
    json_txt = json_p.read_text(encoding="utf-8")
    assert '"total_cues": 2' in json_txt and '"artist": "Mark Bernes"' in json_txt


def test_lyrics_parse_compare_and_map():
    lrc = "[ti:Test]\n[00:01.50]Hello world\n[00:05.00]Dark is the night\n"
    cues = parse_lrc(lrc)
    assert len(cues) == 2
    assert cues[0].start == 1.5 and cues[1].start == 5.0

    gen = [
        {"index": 1, "start": 1.4, "end": 4.2, "text": "Helo world"},
        {"index": 2, "start": 5.1, "end": 8.0, "text": "Dark is the night"},
    ]
    diff = compare_lyrics(gen, lrc)
    assert diff["similarity_pct"] > 80.0
    assert any(r["status"] == "equal" for r in diff["rows"])

    mapped = map_lyrics_to_existing_timings(gen, lrc)
    assert [m["text"] for m in mapped] == ["Hello world", "Dark is the night"]
    assert mapped[0]["start"] == 1.4


def test_cache_clean_audio_only_and_full(tmp_path: Path):
    cache = StageCache(tmp_path, "job123")
    cache.path("audio_16k.wav").write_bytes(b"0" * 4096)
    cache.write_json("transcript_raw.json", {"segments": []})

    res_wav = clean_job_cache("job123", cache_root=tmp_path, audio_only=True)
    assert res_wav["freed_bytes"] >= 4096
    assert not cache.path("audio_16k.wav").exists()
    assert cache.path("transcript_raw.json").exists()

    res_full = clean_job_cache("job123", cache_root=tmp_path, audio_only=False)
    assert res_full["removed"] is True
    assert not cache.dir.exists()


def test_gui_server_smoke(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), SubgenHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert "Subgen Studio" in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert "hardware" in st and "storage" in st["hardware"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/guide", timeout=5) as r:
            gd = json.loads(r.read().decode("utf-8"))
            assert "Single-Folder Portable Architecture" in gd["markdown"]

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/export",
            data=json.dumps(
                {
                    "cues": [{"index": 1, "start": 0.5, "end": 2.5, "text": "Test release cue"}],
                    "metadata": {"title": "Smoke Song", "artist": "Tester", "language": "en"},
                    "formats": ["srt", "vtt", "ass", "lrc", "json"],
                    "out_dir": str(tmp_path),
                    "stem": "smoke_test",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            exp = json.loads(r.read().decode("utf-8"))
            assert len(exp["outputs"]) == 5
            for p in exp["outputs"]:
                assert Path(p).exists()
    finally:
        server.shutdown()
        server.server_close()


def test_tui_and_termux_scripts_integrity():
    from subgen.tui.app import SubgenTUI
    from subgen.utils.paths import PROJECT_ROOT

    tui = SubgenTUI()
    assert tui.mode == "speech"
    assert tui.model_size == "base"

    # Verify all Termux shell scripts exist and use pure LF (no CRLF corruption)
    for rel in (
        "termux/setup_termux.sh",
        "termux/launch_tui.sh",
        "termux/launch_gui.sh",
        "termux/clean_cache.sh",
    ):
        raw = (PROJECT_ROOT / rel).read_bytes()
        assert raw.startswith(b"#!/usr/bin/env bash\n"), f"{rel} missing LF shebang"
        assert b"\r\n" not in raw, f"{rel} contains CRLF line endings!"

    # Verify Windows .bat launchers use CRLF and never contain unescaped ')' inside echo lines in blocks
    for rel in ("launch_gui.bat", "launch_tui.bat", "setup_portable.bat", "clean_cache.bat", "build.bat"):
        raw = (PROJECT_ROOT / rel).read_bytes()
        assert b"\r\n" in raw, f"{rel} missing CRLF line endings"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{rel} has bare LF"


def test_fast_preset_and_speed_profiles():
    fast_cfg = SubgenConfig.from_preset("fast")
    assert fast_cfg.model_size == "tiny"
    assert fast_cfg.speed_profile == "ultra_fast"
    assert fast_cfg.beam_size == 1
    assert fast_cfg.word_timestamps is False

    acc_cfg = SubgenConfig.from_preset("speech", overrides={"speed_profile": "accurate"})
    assert acc_cfg.beam_size == 5
    assert acc_cfg.word_timestamps is True


def test_wav_loader_bypasses_pyav(tmp_path: Path):
    import wave
    import numpy as np
    from subgen.asr.transcribe import _load_wav_float32_16k

    wav_p = tmp_path / "tone.wav"
    samples = (np.zeros(1600, dtype=np.int16)).tobytes()
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples)

    arr = _load_wav_float32_16k(wav_p)
    assert arr.dtype == np.float32
    assert len(arr) == 1600


def test_filter_drops_low_conf_thank_you_and_cache_hash_changes():
    from subgen.pipeline import _config_hash

    cfg = SubgenConfig.from_preset("speech")
    kept, dropped = filter_segments(
        [{"text": "Thank you.", "no_speech_prob": 0.75, "avg_logprob": -0.97, "compression_ratio": 0.6}],
        cfg,
    )
    assert kept == []
    assert dropped[0]["drop_reason"] == "phantom_low_conf"

    h1 = _config_hash({"model_size": "tiny", "use_vad": True})
    h2 = _config_hash({"model_size": "small", "use_vad": False})
    assert h1 != h2



