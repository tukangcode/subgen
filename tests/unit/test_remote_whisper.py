"""Worker protocol, decode policy and recovery without model downloads or CUDA."""
import io
import json
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import subgen_gpu_worker as worker
from subgen import pipeline
from subgen.asr import reinforce, remote_gpu, transcribe
from subgen.config import SubgenConfig


def segment(start=0.2, end=7.0):
    word = SimpleNamespace(word="こんにちは", start=start, end=end, probability=0.94)
    return SimpleNamespace(
        id=1, text=word.word, start=start, end=end, avg_logprob=-0.2, no_speech_prob=0.05,
        compression_ratio=1.2, words=[word],
    )


class Decoder:
    def __init__(self, vad_segments=None, unfiltered=None):
        self.vad_segments = vad_segments or []
        self.unfiltered = [segment()] if unfiltered is None else unfiltered
        self.calls = []

    def transcribe(self, audio, **kw):
        self.calls.append((len(audio), kw))
        info = SimpleNamespace(duration=len(audio) / 16000, language="ja", language_probability=0.98)
        return iter(self.vad_segments if kw["vad_filter"] else self.unfiltered), info


def decode(model, audio, *, vad=True, chunk=False):
    messages = []
    segments, _ = worker._decode_with_model(
        model, audio, "ja", "transcribe", 5, True, True, "東京都",
        lambda stage, _, msg: messages.append((stage, msg)), use_vad=vad, vocal_chunking=chunk,
    )
    return segments, messages


@pytest.mark.parametrize("sparse", [[], [segment(0, 1)], [segment(i, i + .9) for i in range(4)]])
def test_worker_retries_sparse_vad_even_if_retry_has_fewer_segments(sparse):
    model = Decoder(sparse)
    segments, messages = decode(model, np.ones(16 * 16000, np.float32))
    assert [options["vad_filter"] for _, options in model.calls] == [True, False]
    assert all(options["language"] == "ja" and options["initial_prompt"] == "東京都" for _, options in model.calls)
    assert segments[0]["end"] == 7 and len(segments) == 1
    assert any(stage == "retry_vad" for stage, _ in messages)


@pytest.mark.parametrize("seconds,amp,spoken,vad", [(16, 0, 0, True), (15, 1, 1, True), (16, 1, 4, True), (20, 1, 0, False)])
def test_no_unnecessary_retry(seconds, amp, spoken, vad):
    model = Decoder([segment(0, spoken)] if spoken else [])
    decode(model, np.full(seconds * 16000, amp, np.float32), vad=vad)
    assert [options["vad_filter"] for _, options in model.calls] == [vad]


def test_chunk_boundaries_and_absolute_word_timestamps():
    audio = np.ones(65 * 16000, np.float32)
    audio[21 * 16000:22 * 16000] = 0
    model = Decoder()
    segments, _ = decode(model, audio, vad=False, chunk=True)
    sizes = [n for n, _ in model.calls]
    assert 21 * 16000 < sizes[0] < 22 * 16000
    assert sum(sizes) == len(audio) and max(sizes) <= 28.5 * 16000
    assert len(segments) == len(sizes) > 1
    for i, item in enumerate(segments):
        assert item["id"] == i + 1
        assert item["words"][0]["start"] == item["start"] == round(sum(sizes[:i]) / 16000 + 0.2, 3)
        assert item["words"][0]["end"] == item["end"] <= sum(sizes[:i+1]) / 16000


@pytest.mark.parametrize("endpoint", ["/jobs", "/transcribe"])
def test_worker_multipart_routes(monkeypatch, endpoint):
    opts = {}
    def pipeline_stub(**kw):
        opts.update(kw)
        return {"segments": []}

    monkeypatch.setattr(worker, "WORKER_TOKEN", "test")
    monkeypatch.setattr(worker, "_run_gpu_pipeline", pipeline_stub)
    monkeypatch.setattr(worker, "_JOBS", {})
    with TestClient(worker.app) as client:
        files = {"file": ("test.mp3", b"sample", "audio/mpeg")}
        assert client.post(endpoint, files=files).status_code == 401
        client.headers["Authorization"] = "Bearer test"
        response = client.post(endpoint, files=files, data={
            "mode": "speech", "use_vad": "false", "vocal_chunking": "true", "model_size": "tiny",
            "language": "ja", "initial_prompt": "日本語", "vad_threshold": "0.23", "word_timestamps": "false",
        })
        assert response.status_code == 200
        if endpoint == "/jobs":
            for _ in range(100):
                job = client.get(f"/jobs/{response.json()['job_id']}").json()
                if job["status"] == "done":
                    break
                time.sleep(.01)
            assert job["status"] == "done"
        assert opts["use_vad"] is False and opts["vocal_chunking"] is True
        assert opts["model_size"] == "tiny" and opts["word_timestamps"] is False
        assert opts["language"] == "ja" and opts["initial_prompt"] == "日本語"
        assert opts["vad_parameters"]["threshold"] == 0.23


def test_client_sends_selected_model_and_flags_to_both_routes(tmp_path, monkeypatch):
    audio = tmp_path / "input"
    audio.write_bytes(b"sample")
    cfg = SubgenConfig.from_preset("music", {"model_size": "base", "language": "ja"})
    monkeypatch.setattr(remote_gpu, "compress_audio_for_upload", lambda source, *args, **kw: source)
    requests = []
    def send(req, timeout):
        requests.append(req)
        if req.full_url.endswith("/jobs"):
            raise remote_gpu.urllib.error.HTTPError(req.full_url, 404, "", {}, io.BytesIO())
        return io.BytesIO(b'{"segments": []}')

    monkeypatch.setattr(remote_gpu.urllib.request, "urlopen", send)
    remote_gpu.transcribe_remote_gpu(audio, cfg, url="http://localhost", token="test")
    assert [r.selector for r in requests] == ["/jobs", "/transcribe"]
    assert requests[0].data == requests[1].data
    for key, value in {"model_size": "base", "use_vad": "false", "vocal_chunking": "true",
                       "vad_threshold": "0.25", "language": "ja"}.items():
        assert f'name="{key}"\r\n\r\n{value}\r\n'.encode() in requests[0].data


@pytest.mark.parametrize("fail_at", ["load", "decode"])
def test_cuda_fallback_preserves_flags_and_reports_cpu(monkeypatch, fail_at):
    calls = []
    cpu = Decoder()
    def load(model_size, device):
        calls.append((model_size, device))
        if device == "cpu":
            return cpu
        def fail(*args, **kwargs):
            raise RuntimeError("libcublas.so.12 not found")
        return fail() if fail_at == "load" else SimpleNamespace(transcribe=fail)

    monkeypatch.setattr(worker, "_get_whisper", load)
    monkeypatch.setattr(worker, "_detect_gpu", lambda: {"cuda": True})
    monkeypatch.setattr(worker, "_to_wav_16k", lambda src, dst: dst)
    monkeypatch.setattr(worker, "_load_pcm16", lambda wav: np.ones(40 * 16000, np.float32))
    result = worker._run_gpu_pipeline(b"sample", "song.mp3", "speech", "small", "ja", "transcribe",
                                      False, 5, True, "", use_vad=False, vocal_chunking=True)
    assert calls == [("small", "cuda"), ("small", "cpu")]
    assert result["device"] == "cpu" and result["duration"] == 40 and len(result["segments"]) == 2
    assert all(not kw["vad_filter"] for _, kw in cpu.calls)


@pytest.mark.parametrize("model,task", [("base.en", "transcribe"), ("distil-medium.en", "translate"),
                                         ("large-v3-turbo", "translate"), ("turbo", "translate")])
def test_incompatible_japanese_settings_rejected_before_asr(tmp_path, model, task):
    cfg = SubgenConfig(language="ja", model_size=model, task=task)
    with pytest.raises(ValueError):
        transcribe.transcribe_audio(tmp_path / "missing.wav", cfg)
    with pytest.raises(ValueError):
        worker._run_gpu_pipeline(b"", "song.mp3", "speech", model, "ja", task, False, 1, True, "")


def test_whisper_cpp_no_model_substitution_or_partial_download(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "WHISPER_CPP_DIR", tmp_path)
    with pytest.raises(ValueError, match="Unsupported"):
        transcribe._ensure_ggml_model("distil-small.en")

    def interrupted(url, dest):
        assert url.endswith("/ggml-large-v3.bin")
        dest.write_bytes(b"x" * 1100000)
        raise OSError("disconnected")
    monkeypatch.setattr(transcribe.urllib.request, "urlretrieve", interrupted)
    with pytest.raises(OSError):
        transcribe._ensure_ggml_model("large-v3")
    assert not list(tmp_path.iterdir())


def test_remote_cache_settings_and_no_overwrite_on_empty(tmp_path, monkeypatch):
    source = tmp_path / "clip.wav"
    with wave.open(str(source), "wb") as wf:
        wf.setparams((1, 2, 16000, 0, "NONE", ""))
        wf.writeframes(b"\x00\x00" * 16000)
    calls = []
    def fake_asr(wav, cfg, progress_cb):
        calls.append(cfg.separate_vocals)
        return {"language": "ja", "segments": [{"start": 0, "end": 1, "text": "こんにちは"}] if len(calls) < 4 else []}
    monkeypatch.setattr(pipeline, "transcribe_audio", fake_asr)
    monkeypatch.setattr(pipeline, "detect_speech_windows", lambda *_a, **_kw: pytest.fail("local VAD"))
    cfg = SubgenConfig(cache_dir=str(tmp_path / "cache"), asr_backend="remote_gpu", language="ja")
    for sep in (False, False, True):
        cfg.separate_vocals = sep
        pipeline.run_pipeline(source, cfg)
    assert calls == [False, True]
    cfg.task = "translate"
    result = pipeline.run_pipeline(source, cfg)
    assert result["language"] == "en"
    cache = tmp_path / "cache" / result["job_id"]
    saved = cache / "edited_cues.json"
    saved.write_text(json.dumps([{"translation": "Selamat pagi"}]))
    with pytest.raises(RuntimeError, match="No segments"):
        pipeline.run_pipeline(source, cfg, force=True)
    assert "Selamat pagi" in saved.read_text()


def test_empty_repair_does_not_erase_translations(tmp_path, monkeypatch):
    monkeypatch.setattr(reinforce, "slice_audio_segment", lambda *args: tmp_path)
    monkeypatch.setattr(reinforce, "transcribe_remote_gpu", lambda *args: {"segments": []})
    cues = [{"start": 1, "end": 2, "text": "朝", "translation": "Pagi", "romanization": "asa"}]
    result = reinforce.reinforce_audio_windows(tmp_path, cues, provider="remote_gpu", windows=[{"start": 0, "end": 3}])
    assert result["repaired_windows"] == 0 and result["cues"] == cues


def test_music_cli_overrides_are_explicit():
    from subgen.cli import build_parser

    cfg = SubgenConfig.from_preset("music", {"separator": "none"})
    assert not cfg.separate_vocals and cfg.vocal_chunking and not cfg.use_vad
    args = build_parser().parse_args(["run", "a.wav", "--mode", "music", "--no-chunked", "--vad"])
    assert args.vad and args.chunked is False
    args = build_parser().parse_args(["run", "a.wav"])
    assert args.vad is None and args.chunked is None


def test_worker_queue_does_not_evict_active_jobs(monkeypatch):
    jobs = {str(i): {"status": "running"} for i in range(20)}
    monkeypatch.setattr(worker, "_JOBS", jobs)
    monkeypatch.setattr(worker, "WORKER_TOKEN", "")
    with TestClient(worker.app) as client:
        response = client.post("/jobs", files={"file": ("a.mp3", b"abc", "audio/mpeg")})
        assert response.status_code == 429
        assert len(jobs) == 20 and all(j["status"] == "running" for j in jobs.values())


def test_bundled_notebook_uses_exact_worker():
    import ast
    import runpy
    from subgen.utils.paths import PROJECT_ROOT

    build = runpy.run_path(str(PROJECT_ROOT / "scripts" / "build_release.py"))
    notebook = json.loads(build["worker_notebook_bytes"]())
    setup = "".join(notebook["cells"][1]["source"])
    assert "raw.githubusercontent.com" not in setup
    worker_source = next(
        ast.literal_eval(node.value) for node in ast.parse(setup).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "worker_source"
    )
    assert worker_source == (PROJECT_ROOT / "worker" / "subgen_gpu_worker.py").read_text(encoding="utf8")
    compile("".join(notebook["cells"][2]["source"]), "notebook launch", "exec")
