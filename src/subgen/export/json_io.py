from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from subgen.export.metadata import ReleaseMetadata
from subgen.post.segment import Cue


def write_json(
    cues: list[Cue],
    out_path: Path,
    qa: dict[str, Any] | None = None,
    metadata: ReleaseMetadata | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "metadata": metadata.to_dict() if metadata else ReleaseMetadata().to_dict(),
        "cues": [asdict(c) for c in cues],
    }
    if qa is not None:
        payload["qa"] = qa
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
