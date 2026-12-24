from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from subgen.utils.paths import CACHE_DIR, MODELS_DIR, PIP_CACHE_DIR, dir_size_bytes, format_bytes


def file_fingerprint(path: Path) -> str:
    """Fast deterministic fingerprint based on name, size, mtime, and edge bytes."""
    st = path.stat()
    h = hashlib.sha256()
    h.update(path.name.encode("utf-8", errors="ignore"))
    h.update(f":{st.st_size}:{int(st.st_mtime)}".encode("ascii"))
    with path.open("rb") as f:
        h.update(f.read(65536))
        if st.st_size > 65536:
            f.seek(max(0, st.st_size - 65536))
            h.update(f.read(65536))
    return h.hexdigest()[:12]


class StageCache:
    """Persists intermediate pipeline artifacts so expensive stages only run once."""

    def __init__(self, root: Path, job_id: str) -> None:
        self.root = root
        self.job_id = job_id
        self.dir = root / job_id
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / name

    def exists(self, name: str) -> bool:
        p = self.path(name)
        return p.exists() and p.stat().st_size > 0

    def read_json(self, name: str) -> Any:
        with self.path(name).open("r", encoding="utf-8") as f:
            return json.load(f)

    def write_json(self, name: str, data: Any) -> Path:
        p = self.path(name)
        with p.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return p


def list_cached_jobs(cache_root: Path = CACHE_DIR) -> list[dict[str, Any]]:
    if not cache_root.exists():
        return []
    jobs: list[dict[str, Any]] = []
    for d in sorted(cache_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        info_p = d / "media_info.json"
        source_path = ""
        duration_s = 0.0
        if info_p.exists():
            try:
                info = json.loads(info_p.read_text(encoding="utf-8"))
                source_path = str(info.get("path", ""))
                duration_s = float(info.get("duration_s", 0.0))
            except Exception:
                pass
        size = dir_size_bytes(d)
        stages = {
            "audio_wav": (d / "audio_16k.wav").exists(),
            "vocals": (d / "vocals_path.txt").exists(),
            "transcript": (d / "transcript_raw.json").exists(),
            "aligned": (d / "transcript_aligned.json").exists(),
            "edited": (d / "edited_cues.json").exists(),
            "qa": (d / "qa_report.json").exists(),
        }
        jobs.append(
            {
                "job_id": d.name,
                "name": Path(source_path).name if source_path else d.name,
                "source_path": source_path,
                "duration_s": round(duration_s, 2),
                "size_bytes": size,
                "size_human": format_bytes(size),
                "stages": stages,
                "path": str(d),
            }
        )
    return jobs


def clean_job_cache(job_id: str, cache_root: Path = CACHE_DIR, audio_only: bool = False) -> dict[str, Any]:
    job_dir = (cache_root / job_id).resolve()
    if not job_dir.exists() or cache_root.resolve() not in job_dir.parents:
        return {"removed": False, "freed_bytes": 0, "freed_human": "0 B"}

    before = dir_size_bytes(job_dir)
    if audio_only:
        for rel in ("audio_16k.wav", "vocals_path.txt"):
            p = job_dir / rel
            if p.exists():
                p.unlink(missing_ok=True)
        sep = job_dir / "separated"
        if sep.exists():
            shutil.rmtree(sep, ignore_errors=True)
        after = dir_size_bytes(job_dir)
        freed = max(0, before - after)
    else:
        shutil.rmtree(job_dir, ignore_errors=True)
        freed = before

    return {"removed": True, "freed_bytes": freed, "freed_human": format_bytes(freed)}


def clean_all_cache(cache_root: Path = CACHE_DIR, audio_only: bool = False) -> dict[str, Any]:
    if not cache_root.exists():
        return {"freed_bytes": 0, "freed_human": "0 B", "jobs_cleaned": 0}
    total_freed = 0
    count = 0
    for d in list(cache_root.iterdir()):
        if d.is_dir():
            res = clean_job_cache(d.name, cache_root=cache_root, audio_only=audio_only)
            total_freed += int(res["freed_bytes"])
            count += 1
    return {
        "jobs_cleaned": count,
        "audio_only": audio_only,
        "freed_bytes": total_freed,
        "freed_human": format_bytes(total_freed),
    }


def clean_models_and_pip(include_models: bool = True, include_pip_cache: bool = True) -> dict[str, Any]:
    freed = 0
    if include_models and MODELS_DIR.exists():
        freed += dir_size_bytes(MODELS_DIR)
        shutil.rmtree(MODELS_DIR, ignore_errors=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if include_pip_cache and PIP_CACHE_DIR.exists():
        freed += dir_size_bytes(PIP_CACHE_DIR)
        shutil.rmtree(PIP_CACHE_DIR, ignore_errors=True)
    return {"freed_bytes": freed, "freed_human": format_bytes(freed)}
