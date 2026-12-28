from __future__ import annotations

from pathlib import Path

from subgen.export.metadata import ReleaseMetadata, hex_to_ass_color
from subgen.post.segment import Cue


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _karaoke_text(cue: Cue) -> str:
    if not cue.words:
        return cue.text.replace("\n", r"\N")
    parts: list[str] = []
    for w in cue.words:
        dur_cs = max(1, int(round((float(w["end"]) - float(w["start"])) * 100)))
        parts.append(f"{{\\k{dur_cs}}}{w['word']}")
    return "".join(parts).strip()


def write_ass(
    cues: list[Cue],
    out_path: Path,
    karaoke: bool | None = None,
    metadata: ReleaseMetadata | None = None,
) -> Path:
    meta = metadata or ReleaseMetadata()
    use_karaoke = meta.karaoke if karaoke is None else karaoke
    track = (meta.export_track or "original").lower().strip()

    info_lines = [
        "[Script Info]",
        f"Title: {meta.title or 'subgen output'}",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "PlayResX: 1920",
        "PlayResY: 1080",
    ]
    if meta.author:
        info_lines.append(f"Original Script: {meta.author}")
    if meta.translator:
        info_lines.append(f"Original Translation: {meta.translator}")
    if meta.artist:
        info_lines.append(f"; Artist: {meta.artist}")
    if meta.album:
        info_lines.append(f"; Album: {meta.album}")
    if meta.year:
        info_lines.append(f"; Year: {meta.year}")
    if meta.language:
        info_lines.append(f"; Language: {meta.language}")
    if meta.version:
        info_lines.append(f"; Version: {meta.version}")
    if meta.license:
        info_lines.append(f"; License: {meta.license}")
    if meta.comment:
        info_lines.append(f"; Notes: {meta.comment}")

    pri = hex_to_ass_color(meta.primary_color, 0)
    sec = hex_to_ass_color(meta.secondary_color, 0)
    trc = hex_to_ass_color(meta.translation_color, 0)
    outc = hex_to_ass_color(meta.outline_color, 0)
    rom_size = max(28, meta.translation_font_size - 8)

    style_block = [
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{meta.font_name},{meta.font_size},{pri},{sec},{outc},&H80000000,-1,0,0,0,100,100,0,0,1,3,1,{meta.alignment},60,60,{meta.margin_v},1",
        f"Style: Translation,{meta.font_name},{meta.translation_font_size},{trc},{sec},{outc},&H80000000,0,0,0,0,100,100,0,0,1,2.5,1,{meta.alignment},60,60,{meta.margin_v},1",
        f"Style: Romanization,{meta.font_name},{rom_size},&H00FFE6B3,{sec},{outc},&H80000000,0,-1,0,0,100,100,0,0,1,2,1,{meta.alignment},60,60,{meta.margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    lines = info_lines + style_block
    for cue in cues:
        orig_ass = _karaoke_text(cue) if use_karaoke else cue.text.replace("\n", r"\N")
        trans_ass = cue.translation.replace("\n", r"\N") if cue.translation else ""
        rom_ass = cue.romanization.replace("\n", r"\N") if cue.romanization else ""

        if track == "translation":
            final_text = trans_ass or orig_ass
            style = "Translation" if trans_ass else "Default"
        elif track == "bilingual":
            style = "Default"
            final_text = f"{orig_ass}\\N{{\\rTranslation}}{trans_ass}" if trans_ass else orig_ass
        elif track == "trilingual":
            style = "Default"
            parts = [orig_ass]
            if rom_ass:
                parts.append(f"{{\\rRomanization}}{rom_ass}")
            if trans_ass:
                parts.append(f"{{\\rTranslation}}{trans_ass}")
            final_text = r"\N".join(parts)
        else:
            style = "Default"
            final_text = orig_ass

        lines.append(
            f"Dialogue: 0,{_fmt_ass_time(cue.start)},{_fmt_ass_time(cue.end)},{style},,0,0,0,,{final_text}"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
