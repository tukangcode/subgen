from __future__ import annotations

import difflib
import json
import re
import urllib.parse
import urllib.request
from typing import Any

from subgen.post.segment import Cue

_LRC_LINE_RE = re.compile(r"^((?:\[\d{1,3}:\d{2}(?:\.\d{1,3})?\])+)\s*(.*)$")
_LRC_TS_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?\]")


def search_lrclib(
    query: str = "",
    track_name: str = "",
    artist_name: str = "",
    timeout_s: float = 10.0,
) -> list[dict[str, Any]]:
    """Search LRCLIB (free, no-API-key database) for plain & synced song lyrics."""
    params: dict[str, str] = {}
    if track_name.strip():
        params["track_name"] = track_name.strip()
        if artist_name.strip():
            params["artist_name"] = artist_name.strip()
    elif query.strip():
        params["q"] = query.strip()
    else:
        return []

    url = f"https://lrclib.net/api/search?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "subgen/0.2 (https://local.subgen)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results: list[dict[str, Any]] = []
    if not isinstance(data, list):
        return results

    for item in data[:15]:
        results.append(
            {
                "id": item.get("id"),
                "track_name": item.get("trackName") or "",
                "artist_name": item.get("artistName") or "",
                "album_name": item.get("albumName") or "",
                "duration": item.get("duration") or 0,
                "instrumental": bool(item.get("instrumental", False)),
                "has_synced": bool(item.get("syncedLyrics")),
                "plain_lyrics": item.get("plainLyrics") or "",
                "synced_lyrics": item.get("syncedLyrics") or "",
            }
        )
    return results


def parse_lrc(lrc_text: str, total_duration_s: float | None = None) -> list[Cue]:
    """Parse LRC text into Cue objects with clean non-overlapping timestamps."""
    entries: list[tuple[float, str]] = []
    for raw_line in lrc_text.splitlines():
        line = raw_line.strip()
        m = _LRC_LINE_RE.match(line)
        if not m:
            continue
        ts_block, text = m.group(1), m.group(2).strip()
        for tm in _LRC_TS_RE.finditer(ts_block):
            mins = int(tm.group(1))
            secs = int(tm.group(2))
            frac = tm.group(3) or "0"
            if len(frac) == 1:
                ms = int(frac) * 100
            elif len(frac) == 2:
                ms = int(frac) * 10
            else:
                ms = int(frac[:3])
            t = mins * 60.0 + secs + ms / 1000.0
            if text:
                entries.append((t, text))

    entries.sort(key=lambda x: x[0])
    cues: list[Cue] = []
    for i, (start, text) in enumerate(entries):
        if i + 1 < len(entries):
            end = max(start + 0.4, entries[i + 1][0] - 0.05)
        elif total_duration_s and total_duration_s > start + 0.5:
            end = min(total_duration_s, start + 4.5)
        else:
            end = start + 3.5
        cues.append(Cue(index=i + 1, start=round(start, 3), end=round(end, 3), text=text))
    return cues


def _clean_lyrics_lines(reference_text: str) -> list[str]:
    """Extract clean non-empty lines from plain text or LRC."""
    lines: list[str] = []
    for raw in reference_text.splitlines():
        line = _LRC_TS_RE.sub("", raw).strip()
        # Skip LRC metadata headers like [ti:...] [ar:...] [by:...]
        if re.match(r"^\[[a-z]{2,8}:.*\]$", line, re.I):
            continue
        if line:
            lines.append(line)
    return lines


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def compare_lyrics(generated_cues: list[dict[str, Any]], reference_text: str) -> dict[str, Any]:
    """Compare generated subtitle lines against online/pasted reference lyrics."""
    gen_lines = [str(c.get("text", "")).replace("\n", " ").strip() for c in generated_cues if str(c.get("text", "")).strip()]
    ref_lines = _clean_lyrics_lines(reference_text)

    gen_norm = [_norm(x) for x in gen_lines]
    ref_norm = [_norm(x) for x in ref_lines]

    sm = difflib.SequenceMatcher(None, gen_norm, ref_norm)
    rows: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        max_len = max(i2 - i1, j2 - j1)
        for k in range(max_len):
            g_idx = i1 + k if i1 + k < i2 else None
            r_idx = j1 + k if j1 + k < j2 else None
            rows.append(
                {
                    "status": tag,
                    "gen_index": (g_idx + 1) if g_idx is not None else None,
                    "gen_text": gen_lines[g_idx] if g_idx is not None else "",
                    "ref_index": (r_idx + 1) if r_idx is not None else None,
                    "ref_text": ref_lines[r_idx] if r_idx is not None else "",
                }
            )

    full_gen = " ".join(gen_norm)
    full_ref = " ".join(ref_norm)
    char_similarity = round(difflib.SequenceMatcher(None, full_gen, full_ref).ratio() * 100.0, 1) if (full_gen or full_ref) else 0.0

    return {
        "similarity_pct": char_similarity,
        "generated_line_count": len(gen_lines),
        "reference_line_count": len(ref_lines),
        "rows": rows,
    }


def map_lyrics_to_existing_timings(
    generated_cues: list[dict[str, Any]],
    reference_text: str,
) -> list[dict[str, Any]]:
    """Map clean official lyric lines onto existing cue timing windows proportionally."""
    ref_lines = _clean_lyrics_lines(reference_text)
    if not ref_lines or not generated_cues:
        return list(generated_cues)

    n_gen = len(generated_cues)
    n_ref = len(ref_lines)

    if n_ref == n_gen:
        return [
            {**c, "index": i + 1, "text": ref_lines[i], "words": []}
            for i, c in enumerate(generated_cues)
        ]

    # Span across detected vocal range using proportional slots
    t_start = float(generated_cues[0]["start"])
    t_end = float(generated_cues[-1]["end"])
    total = max(1.0, t_end - t_start)
    weights = [max(4, len(line)) for line in ref_lines]
    w_sum = sum(weights)

    mapped: list[dict[str, Any]] = []
    cur = t_start
    for i, (line, w) in enumerate(zip(ref_lines, weights)):
        dur = total * (w / w_sum)
        nxt = min(t_end, cur + dur)
        mapped.append(
            {
                "index": i + 1,
                "start": round(cur, 3),
                "end": round(max(cur + 0.35, nxt - 0.04), 3),
                "text": line,
                "words": [],
            }
        )
        cur = nxt
    return mapped
