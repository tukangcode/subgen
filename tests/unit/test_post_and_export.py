import json
import os
import threading
import urllib.parse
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

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/guide?doc=cloud", timeout=5) as r:
            gd_cloud = json.loads(r.read().decode("utf-8"))
            assert "Gemini Audio API" in gd_cloud["markdown"]

        # Verify Range + HEAD media streaming with explicit video/mp4 MIME type
        fake_mp4 = tmp_path / "clip.mp4"
        fake_mp4.write_bytes(b"0123456789ABCDEF" * 16)
        req_range = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/media?path={urllib.parse.quote(str(fake_mp4))}",
            headers={"Range": "bytes=0-15"},
        )
        with urllib.request.urlopen(req_range, timeout=5) as r:
            assert r.status == 206
            assert r.headers.get("Content-Type") == "video/mp4"
            assert len(r.read()) == 16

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

    # Verify Windows .bat and .ps1 launchers use CRLF, are pure ASCII, and stay safe for cmd.exe / PowerShell 5.1
    for rel in (
        "launch_gui.bat",
        "launch_tui.bat",
        "setup_portable.bat",
        "clean_cache.bat",
        "build.bat",
        "scripts/resolve_python.bat",
        "scripts/bootstrap_python.ps1",
    ):
        raw = (PROJECT_ROOT / rel).read_bytes()
        assert b"\r\n" in raw, f"{rel} missing CRLF line endings"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{rel} has bare LF"
        raw.decode("ascii")  # Pure ASCII avoids Windows ANSI/BOM encoding issues in cmd.exe & PowerShell 5.1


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


def test_portable_rel_paths_and_secrets(tmp_path: Path):
    from subgen.utils.paths import from_portable_rel, mask_secrets, to_portable_rel

    job_dir = tmp_path / "job_abc"
    vocal = job_dir / "separated" / "vocals_bandpass.wav"
    vocal.parent.mkdir(parents=True, exist_ok=True)
    vocal.write_bytes(b"RIFF")

    rel = to_portable_rel(vocal, job_dir)
    assert rel == "separated/vocals_bandpass.wav"
    assert from_portable_rel(rel, job_dir) == vocal.resolve()

    # Legacy absolute path from a different drive letter (e.g. E:\ -> F:\) still recovers!
    fake_old_drive = rf"Z:\old_mount\cache\job_abc\separated\vocals_bandpass.wav"
    recovered = from_portable_rel(fake_old_drive, job_dir)
    assert recovered == vocal

    masked = mask_secrets({"gemini_api_key": "AIzaSy1234567890ABCD", "remote_gpu_url": "https://demo.trycloudflare.com"})
    assert masked["gemini_configured"] is True
    assert masked["gemini_masked"] == "AIza...ABCD"
    assert masked["remote_gpu_configured"] is True


def test_vocal_chunking_and_active_gap_detection(tmp_path: Path):
    import math
    import struct
    import wave

    from subgen.asr.reinforce import find_repair_windows
    from subgen.media.chunking import detect_active_audio_gaps, detect_vocal_chunks

    # Synthesize a 60s 16kHz WAV with strong audio energy except a quiet valley around 35s
    sr = 16000
    total_s = 60
    wav_p = tmp_path / "song.wav"
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        for sec in range(total_s):
            amp = 200 if sec == 35 else 14000
            chunk = bytearray()
            for n in range(sr):
                val = int(amp * math.sin(2.0 * math.pi * 440.0 * n / sr))
                chunk += struct.pack("<h", val)
            wf.writeframes(bytes(chunk))

    chunks = detect_vocal_chunks(wav_p, target_chunk_s=35.0, max_chunk_s=48.0)
    assert len(chunks) == 2
    assert 33.0 <= chunks[0][1] <= 37.5

    # Local ASR produced cues only at 0-5s and 50-58s -> 5-50s is a huge skipped active gap!
    cues = [
        {"index": 1, "start": 0.5, "end": 5.0, "text": "Intro verse", "words": []},
        {"index": 2, "start": 50.0, "end": 58.0, "text": "Outro verse", "words": []},
    ]
    gaps = detect_active_audio_gaps(wav_p, cues, min_gap_s=8.0)
    assert len(gaps) == 1
    assert gaps[0]["start"] == 5.0 and gaps[0]["end"] == 50.0

    wins = find_repair_windows(wav_p, cues)
    assert len(wins) == 1
    assert "skipped_gap" in wins[0]["reason"]


def test_worker_files_valid():
    from subgen.utils.paths import PROJECT_ROOT

    nb = json.loads((PROJECT_ROOT / "worker" / "Subgen_GPU_Worker.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 2
    sh_raw = (PROJECT_ROOT / "worker" / "start_runpod.sh").read_bytes()
    assert sh_raw.startswith(b"#!/usr/bin/env bash\n")
    assert b"\r\n" not in sh_raw


def test_waveform_peaks_generation(tmp_path: Path):
    import math
    import struct
    import wave

    from subgen.media.waveform import compute_waveform_peaks

    wav_p = tmp_path / "wave_test.wav"
    sr = 16000
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for n in range(sr * 2):
            amp = 20000 if n >= sr else 2000
            frames += struct.pack("<h", int(amp * math.sin(2.0 * math.pi * 440.0 * n / sr)))
        wf.writeframes(bytes(frames))

    res = compute_waveform_peaks(wav_p, bins=120)
    assert res["duration_s"] == 2.0
    assert res["bins"] == 120
    assert max(res["peaks"][:50]) < max(res["peaks"][70:])


def test_cjk_wrapping_bilingual_export_and_translation(tmp_path: Path, monkeypatch):
    from subgen.post.segment import Cue, _wrap_lines
    from subgen.translate import translator

    # Japanese without spaces wraps cleanly at CJK boundary
    jp = "一欠片の死者の夢を抱いて静かな夜を歩いてゆく遠い記憶の彼方へ"
    wrapped = _wrap_lines(jp, max_cpl=42, max_lines=2)
    assert "\n" in wrapped

    # Bilingual & Trilingual exports preserve original + romanization + translation
    cues = [
        Cue(
            index=1,
            start=1.0,
            end=4.5,
            text="Тёмная ночь, только пули свистят по степи",
            romanization="Tyomnaya noch, tolko puli svistyat po stepi",
            translation="Dark is the night, only bullets whistle across the steppe",
        )
    ]
    meta_bi = ReleaseMetadata(title="Dark Is The Night", language="ru", export_track="bilingual")
    meta_tri = ReleaseMetadata(title="Dark Is The Night", language="ru", export_track="trilingual")

    srt_bi = write_srt(cues, tmp_path / "bi.srt", metadata=meta_bi).read_text(encoding="utf-8")
    assert "Тёмная ночь" in srt_bi and "Dark is the night" in srt_bi

    ass_tri = write_ass(cues, tmp_path / "tri.ass", metadata=meta_tri).read_text(encoding="utf-8")
    assert r"{\rRomanization}Tyomnaya noch" in ass_tri
    assert r"{\rTranslation}Dark is the night" in ass_tri

    lrc_bi = write_lrc(cues, tmp_path / "bi.lrc", metadata=meta_bi).read_text(encoding="utf-8")
    assert " / Dark is the night" in lrc_bi

    # Mock AI translation provider & verify 1-to-1 timestamp preservation
    monkeypatch.setattr(
        translator,
        "call_translation_provider",
        lambda prompt, provider="gemini", model_override="": {
            "items": [
                {"index": 1, "translation": "A fragment of a dream", "romanization": "Hitokakera no yume"},
                {"index": 2, "translation": "Dark is the night", "romanization": "Tyomnaya noch"},
            ]
        },
    )
    tr_res = translator.translate_cues(
        [
            {"index": 1, "start": 2.0, "end": 5.0, "text": "一欠片の夢"},
            {"index": 2, "start": 6.0, "end": 9.5, "text": "Тёмная ночь"},
        ],
        target_lang="en",
        provider="opencode",
        include_romanization=True,
    )
    assert tr_res["translated_count"] == 2
    assert tr_res["cues"][0]["start"] == 2.0
    assert tr_res["cues"][0]["translation"] == "A fragment of a dream"
    assert tr_res["cues"][0]["romanization"] == "Hitokakera no yume"
    assert tr_res["cues"][1]["translation"] == "Dark is the night"


def test_remote_gpu_async_jobs_polling(tmp_path: Path):
    import wave
    from http.server import BaseHTTPRequestHandler

    from subgen.asr.remote_gpu import transcribe_remote_gpu

    poll_count = {"n": 0}

    class MockGpuHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            assert self.headers.get("Authorization") == "Bearer tok123"
            assert self.path == "/jobs"
            body = json.dumps({"job_id": "gpu999", "status": "queued"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            assert self.path == "/jobs/gpu999"
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                payload = {"job_id": "gpu999", "status": "running", "progress": 50, "message": "Separating vocals..."}
            else:
                payload = {
                    "job_id": "gpu999",
                    "status": "done",
                    "progress": 100,
                    "message": "Done",
                    "result": {
                        "language": "ja",
                        "duration": 4.0,
                        "segments": [{"id": 1, "start": 0.5, "end": 3.5, "text": "一欠片の夢", "words": []}],
                    },
                }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    wav_p = tmp_path / "sample.wav"
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockGpuHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        cfg = SubgenConfig.from_preset("music")
        logs = []
        res = transcribe_remote_gpu(
            wav_p,
            cfg,
            url=f"http://127.0.0.1:{port}",
            token="tok123",
            progress_cb=lambda p, m: logs.append((p, m)),
            poll_interval_s=0.05,
        )
        assert res["language"] == "ja"
        assert res["segments"][0]["text"] == "一欠片の夢"
        assert poll_count["n"] == 2
        assert any("Separating vocals" in m for _, m in logs)
    finally:
        srv.shutdown()
        srv.server_close()


def test_portable_python_detection_and_relocatable_pth(tmp_path: Path):
    import shutil
    import zipfile

    from subgen.utils.paths import is_portable_python, storage_summary, sync_portable_pth

    # 1. Storage summary exposes the portable python bucket alongside legacy venv
    st = storage_summary()
    assert "python" in st["paths"]
    assert "python" in st["sizes_bytes"]
    assert "python" in st["sizes_human"]

    # 2. Simulate a portable Windows subgen folder on drive G:\ with standalone _runtime/python
    proj_g = tmp_path / "drive_g" / "subgen"
    src_pkg = proj_g / "src" / "subgen"
    src_pkg.mkdir(parents=True)
    (src_pkg / "__init__.py").write_text('__version__ = "test"\n', encoding="utf-8")

    py_dir = proj_g / "_runtime" / "python"
    sp = py_dir / "Lib" / "site-packages"
    sp.mkdir(parents=True)
    fake_py = py_dir / "python.exe"
    fake_py.write_bytes(b"MZ")

    # Standalone python inside _runtime/python IS portable
    assert is_portable_python(fake_py, project_root=proj_g) is True

    # Legacy venv pointing to external host C:\Users\...\Python312 is NOT portable
    legacy_venv = proj_g / "_runtime" / "venv"
    (legacy_venv / "Scripts").mkdir(parents=True)
    legacy_py = legacy_venv / "Scripts" / "python.exe"
    legacy_py.write_bytes(b"MZ")
    (legacy_venv / "pyvenv.cfg").write_text("home = C:\\Users\\OldPC\\AppData\\Local\\Programs\\Python\\Python312\n", encoding="utf-8")
    assert is_portable_python(legacy_py, project_root=proj_g) is False

    # External host Python outside project_root is NOT portable
    host_py = tmp_path / "host_python" / "python.exe"
    host_py.parent.mkdir(parents=True)
    host_py.write_bytes(b"MZ")
    assert is_portable_python(host_py, project_root=proj_g) is False

    # 3. Plant stale hardcoded editable shims + embeddable ._pth and verify sync_portable_pth cleans & makes them relative
    (sp / "__editable__.subgen-0.5.5.pth").write_text("G:\\subgen\\src\n", encoding="utf-8")
    (sp / "__editable___subgen_0_5_5_finder.py").write_text("MAPPING = {'subgen': 'G:\\\\subgen\\\\src\\\\subgen'}\n", encoding="utf-8")
    embed_pth = py_dir / "python312._pth"
    embed_pth.write_text("python312.zip\n.\n#import site\n", encoding="utf-8")

    res = sync_portable_pth(site_packages=sp, project_root=proj_g, python_root=py_dir)
    assert res["portable"] is True
    assert not Path(res["rel_src"]).is_absolute()
    assert "__editable__.subgen-0.5.5.pth" in res["removed_editable"]
    assert "__editable___subgen_0_5_5_finder.py" in res["removed_editable"]
    assert not (sp / "__editable__.subgen-0.5.5.pth").exists()
    assert not (sp / "__editable___subgen_0_5_5_finder.py").exists()
    assert "python312._pth" in res["patched_embed_pth"]
    patched_lines = embed_pth.read_text(encoding="utf-8").splitlines()
    assert "import site" in patched_lines
    assert "#import site" not in patched_lines

    # 4. Simulate moving USB/SSD to a completely different path/drive (drive_g -> drive_e/moved/subgen)
    proj_e = tmp_path / "drive_e" / "moved" / "subgen"
    proj_e.parent.mkdir(parents=True)
    shutil.move(str(proj_g), str(proj_e))

    moved_sp = proj_e / "_runtime" / "python" / "Lib" / "site-packages"
    rel_line = (moved_sp / "_subgen_portable.pth").read_text(encoding="utf-8").strip()
    resolved_src = (moved_sp / rel_line).resolve()
    assert resolved_src == (proj_e / "src").resolve()
    assert (resolved_src / "subgen" / "__init__.py").exists()

    # 5. Verify bootstrap_python.ps1 has pinned SHA256 + embeddable fallback, and build_release includes Windows scripts
    from subgen.utils.paths import PROJECT_ROOT

    ps1_text = (PROJECT_ROOT / "scripts" / "bootstrap_python.ps1").read_text(encoding="ascii")
    assert "python-build-standalone" in ps1_text
    assert "Get-FileHash" in ps1_text
    assert '$embedVer = "3.12.10"' in ps1_text
    assert "python-$embedVer-embed" in ps1_text

    # Confirm build_release packages the portable bootstrap helpers inside Windows ZIP
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_release", PROJECT_ROOT / "scripts" / "build_release.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.VERSION == "0.5.5"
    old_dist = mod.DIST
    mod.DIST = tmp_path / "dist"
    mod.DIST.mkdir(parents=True, exist_ok=True)
    try:
        win_zip = mod.build_windows_portable_zip()
        with zipfile.ZipFile(win_zip, "r") as zf:
            names = set(zf.namelist())
        prefix = f"subgen-{mod.VERSION}-windows"
        assert f"{prefix}/setup_portable.bat" in names
        assert f"{prefix}/launch_gui.bat" in names
        assert f"{prefix}/scripts/bootstrap_python.ps1" in names
        assert f"{prefix}/scripts/resolve_python.bat" in names
    finally:
        mod.DIST = old_dist








