from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass

from subgen.utils.paths import is_portable_python, is_termux, resolve_tool, storage_summary


@dataclass
class HardwareReport:
    platform: str
    machine: str
    is_termux: bool
    python_executable: str
    python_is_portable: bool
    cpu_count: int
    ffmpeg_path: str | None
    ffprobe_path: str | None
    whisper_cli_path: str | None
    opencode_path: str | None
    has_cuda: bool
    recommended_device: str
    recommended_compute_type: str
    installed_backends: dict[str, bool]
    storage: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _detect_cuda() -> bool:
    if shutil.which("nvidia-smi") is not None:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                return True
        except Exception:
            pass
    return False


def detect_hardware() -> HardwareReport:
    has_cuda = _detect_cuda()
    whisper_cli = resolve_tool("whisper-cli") or resolve_tool("whisper-cpp")
    opencode_bin = resolve_tool("opencode")
    return HardwareReport(
        platform=platform.system(),
        machine=platform.machine(),
        is_termux=is_termux(),
        python_executable=sys.executable,
        python_is_portable=is_portable_python(sys.executable),
        cpu_count=os.cpu_count() or 2,
        ffmpeg_path=resolve_tool("ffmpeg"),
        ffprobe_path=resolve_tool("ffprobe"),
        whisper_cli_path=whisper_cli,
        opencode_path=opencode_bin,
        has_cuda=has_cuda,
        recommended_device="cuda" if has_cuda else "cpu",
        recommended_compute_type="float16" if has_cuda else "int8",
        installed_backends={
            "faster_whisper": _has_module("faster_whisper"),
            "whisper_cpp": whisper_cli is not None,
            "opencode": opencode_bin is not None,
            "mdx_onnx": _has_module("audio_separator"),
            "silero_vad": _has_module("silero_vad"),
            "demucs": _has_module("demucs"),
            "stable_ts": _has_module("stable_whisper"),
            "torch": _has_module("torch"),
        },
        storage=storage_summary(),
    )
