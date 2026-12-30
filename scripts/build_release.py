from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = ROOT / "src" / "subgen"
DIST = ROOT / "dist"
VERSION = "0.5.5"

COMMON_FILES = [
    "pyproject.toml",
    "README.md",
    "GUIDE.md",
    "SETUP_CLOUD_AND_COLAB.md",
    ".gitignore",
    ".gitattributes",
]
WINDOWS_FILES = [
    "setup_portable.bat",
    "launch_gui.bat",
    "launch_tui.bat",
    "clean_cache.bat",
    "build.bat",
]
TERMUX_FILES = [
    "subgen.sh",
    "termux/setup_termux.sh",
    "termux/launch_tui.sh",
    "termux/launch_gui.sh",
    "termux/clean_cache.sh",
    "termux/TERMUX_GUIDE.md",
]


def worker_notebook_bytes() -> bytes:
    """Ship the exact worker from this checkout, including in pre-release builds."""
    worker = ROOT / "worker"
    notebook = json.loads((worker / "Subgen_GPU_Worker.ipynb").read_text(encoding="utf-8"))
    code = (worker / "subgen_gpu_worker.py").read_text(encoding="utf-8")
    cell = notebook["cells"][1]
    source = "".join(cell["source"])
    marker = "# BEGIN WORKER SOURCE\n"
    start = source.index(marker) + len(marker)
    end = source.index("# END WORKER SOURCE", start)
    # Preserve line breaks so the worker remains readable and inspectable in Colab.
    if "'''" in code:
        raise ValueError("Worker source contains a triple-quote conflict")
    source = source[:start] + "worker_source = r'''" + code + "'''\n" + source[end:]
    compile(source, "<worker setup>", "exec")
    cell["source"] = source.splitlines(keepends=True)
    return (json.dumps(notebook, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _bundle_bytes(path: Path) -> bytes:
    if path.name == "Subgen_GPU_Worker.ipynb":
        return worker_notebook_bytes()
    return path.read_bytes()


def _iter_tree(base: Path) -> list[Path]:
    out: list[Path] = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo"):
            out.append(p)
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _wheel_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def build_wheel() -> Path:
    """Build a standards-compliant PEP 427 pure-Python wheel (zero external build deps)."""
    whl_path = DIST / f"subgen-{VERSION}-py3-none-any.whl"
    dist_info = f"subgen-{VERSION}.dist-info"
    records: list[tuple[str, str, int]] = []

    metadata = "\n".join(
        [
            "Metadata-Version: 2.1",
            "Name: subgen",
            f"Version: {VERSION}",
            "Summary: Portable stage-cached video & music subtitle workbench (GUI + TUI + Termux)",
            "Requires-Python: >=3.10",
            "Requires-Dist: pyyaml>=6.0",
            "Provides-Extra: asr",
            'Requires-Dist: faster-whisper>=1.1.1; extra == "asr"',
            "Provides-Extra: music",
            'Requires-Dist: demucs>=4.0.1; extra == "music"',
            "Provides-Extra: align",
            'Requires-Dist: stable-ts>=2.17; extra == "align"',
            "Provides-Extra: dev",
            'Requires-Dist: pytest>=8.0; extra == "dev"',
            'Requires-Dist: numpy>=1.24; extra == "dev"',
            'Requires-Dist: fastapi>=0.110; extra == "dev"',
            'Requires-Dist: python-multipart>=0.0.9; extra == "dev"',
            'Requires-Dist: httpx>=0.27; extra == "dev"',
            "",
        ]
    ).encode("utf-8")

    wheel_meta = "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: subgen-build",
            "Root-Is-Purelib: true",
            "Tag: py3-none-any",
            "",
        ]
    ).encode("utf-8")

    entry_points = "[console_scripts]\nsubgen = subgen.cli:main\n".encode("utf-8")

    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in _iter_tree(SRC_PKG):
            arc = file_path.relative_to(ROOT / "src").as_posix()
            raw = file_path.read_bytes()
            zf.writestr(arc, raw)
            records.append((arc, _wheel_hash(raw), len(raw)))

        for preset in sorted((ROOT / "configs").glob("*")):
            if preset.suffix not in (".yaml", ".json"):
                continue
            arc = f"subgen/configs/{preset.name}"
            raw = preset.read_bytes()
            zf.writestr(arc, raw)
            records.append((arc, _wheel_hash(raw), len(raw)))

        for rel, raw in (
            (f"{dist_info}/METADATA", metadata),
            (f"{dist_info}/WHEEL", wheel_meta),
            (f"{dist_info}/entry_points.txt", entry_points),
        ):
            zf.writestr(rel, raw)
            records.append((rel, _wheel_hash(raw), len(raw)))

        rec_lines = [f"{a},{h},{s}" for a, h, s in records]
        rec_lines.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", ("\n".join(rec_lines) + "\n").encode("utf-8"))

    return whl_path


def build_sdist() -> Path:
    sdist_path = DIST / f"subgen-{VERSION}.tar.gz"
    prefix = f"subgen-{VERSION}"
    with tarfile.open(sdist_path, "w:gz") as tf:
        files: list[Path] = []
        for rel in COMMON_FILES + WINDOWS_FILES + TERMUX_FILES:
            p = ROOT / rel
            if p.exists():
                files.append(p)
        for folder in ("src", "configs", "scripts", "worker", "tests"):
            d = ROOT / folder
            if d.exists():
                files.extend(_iter_tree(d))

        for p in files:
            rel_posix = p.relative_to(ROOT).as_posix()
            raw = _bundle_bytes(p)
            if p.suffix == ".sh":
                raw = raw.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name=f"{prefix}/{rel_posix}")
            info.size = len(raw)
            info.mode = 0o755 if p.suffix == ".sh" else 0o644
            tf.addfile(info, io.BytesIO(raw))
    return sdist_path


def build_windows_portable_zip() -> Path:
    zip_path = DIST / f"subgen-{VERSION}-windows-portable.zip"
    prefix = f"subgen-{VERSION}-windows"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        files: list[Path] = []
        for rel in COMMON_FILES + WINDOWS_FILES:
            p = ROOT / rel
            if p.exists():
                files.append(p)
        for folder in ("src", "configs", "scripts", "worker"):
            d = ROOT / folder
            if d.exists():
                files.extend(_iter_tree(d))
        for p in files:
            rel_posix = p.relative_to(ROOT).as_posix()
            zf.writestr(f"{prefix}/{rel_posix}", _bundle_bytes(p))
    return zip_path


def build_termux_portable_tarball() -> Path:
    tar_path = DIST / f"subgen-{VERSION}-termux-portable.tar.gz"
    prefix = f"subgen-{VERSION}-termux"
    with tarfile.open(tar_path, "w:gz") as tf:
        files: list[Path] = []
        for rel in COMMON_FILES + TERMUX_FILES:
            p = ROOT / rel
            if p.exists():
                files.append(p)
        for folder in ("src", "configs", "scripts", "worker"):
            d = ROOT / folder
            if d.exists():
                files.extend(p for p in _iter_tree(d) if not any(x.endswith(".egg-info") for x in p.parts))

        for p in files:
            rel_posix = p.relative_to(ROOT).as_posix()
            raw = _bundle_bytes(p)
            # Convert source presets once, so Termux needs no pip or compiler for remote jobs.
            if p.parent == ROOT / "configs" and p.suffix == ".yaml":
                import yaml

                rel_posix = p.with_suffix(".json").relative_to(ROOT).as_posix()
                raw = (json.dumps(yaml.safe_load(raw), indent=2, ensure_ascii=False) + "\n").encode()
            if p.suffix == ".sh":
                raw = raw.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name=f"{prefix}/{rel_posix}")
            info.size = len(raw)
            info.mode = 0o755 if p.suffix == ".sh" else 0o644
            tf.addfile(info, io.BytesIO(raw))
    return tar_path


def main() -> int:
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True, exist_ok=True)

    notebook = DIST / "Subgen_GPU_Worker.ipynb"
    notebook.write_bytes(worker_notebook_bytes())
    artifacts = [
        notebook,
        build_wheel(),
        build_sdist(),
        build_windows_portable_zip(),
        build_termux_portable_tarball(),
    ]

    sums_lines = []
    print(f"Built Subgen v{VERSION} release artifacts in {DIST}:")
    for art in artifacts:
        digest = _sha256_file(art)
        size_kb = art.stat().st_size / 1024.0
        sums_lines.append(f"{digest}  {art.name}")
        print(f"  ✓ {art.name:<40s} ({size_kb:6.1f} KB)  sha256:{digest[:12]}...")

    sums_path = DIST / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    print(f"  ✓ {sums_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
