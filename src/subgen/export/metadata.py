from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class ReleaseMetadata:
    title: str = ""
    artist: str = ""
    album: str = ""
    language: str = "und"
    year: str = ""
    author: str = ""
    translator: str = ""
    version: str = "1.0"
    license: str = ""
    comment: str = ""

    # ASS styling options
    font_name: str = "Arial"
    font_size: int = 58
    primary_color: str = "#FFFFFF"
    secondary_color: str = "#FFFF00"
    outline_color: str = "#000000"
    alignment: int = 2
    margin_v: int = 55
    karaoke: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ReleaseMetadata":
        if not data:
            return cls()
        valid = {f.name for f in fields(cls)}
        cleaned = {k: v for k, v in data.items() if k in valid and v is not None}
        return cls(**cleaned)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hex_to_ass_color(hex_color: str, alpha: int = 0) -> str:
    """Convert #RRGGBB to ASS &HAABBGGRR format."""
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        return "&H00FFFFFF"
    r, g, b = c[0:2], c[2:4], c[4:6]
    return f"&H{alpha:02X}{b.upper()}{g.upper()}{r.upper()}"
