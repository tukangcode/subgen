# Subgen Studio — User Guide, Storage Map & Editing Manual

## 1. Single-Folder Portable Architecture (100% Disposable)

Everything `subgen` downloads or installs is strictly isolated inside **one folder**:

```text
G:\subgen\
├── launch_gui.bat          <- Double-click to open Subgen Studio in your browser
├── setup_portable.bat      <- One-time portable install (self-contained Python 3.12 + faster-whisper)
├── clean_cache.bat         <- Quick interactive cleaner / full runtime disposer
├── GUIDE.md                <- This manual (also readable inside GUI Tab 5)
├── output\                 <- Default final release exports (.srt, .vtt, .ass, .lrc, .mkv)
└── _runtime\               <- ALL disposable Python, packages, models, tools, secrets, and caches!
    ├── python\             <- Self-contained relocatable Windows Python 3.12 + site-packages (no host Python needed!)
    ├── secrets.json        <- Portable API keys & Remote GPU URL/Token (git-ignored!)
    ├── models\
    │   ├── huggingface\hub\     <- Downloaded Whisper CTranslate2 models
    │   ├── audio_separator\     <- Downloaded MDX-Net ONNX vocal separator models
    │   ├── whisper_cpp\         <- Downloaded GGML models (Termux / ARM64)
    │   └── torch\hub\           <- Downloaded Demucs / Silero VAD checkpoints
    ├── tools\              <- Optional drop-in folder for portable ffmpeg.exe & whisper-cli
    ├── cache\              <- Per-file cached WAVs, vocals, transcripts (relative paths: survives E:\ <-> F:\ <-> G:\!)
    └── pip_cache\          <- Temporary wheel download cache
```

### Where Are AI Models Saved?
- **Whisper models** (`tiny`, `base`, `small`, `medium`, `large-v3-turbo`):
  `<subgen>\_runtime\models\huggingface\hub\`
- **Demucs & Silero VAD models** (when music separation / Torch VAD is used):
  `<subgen>\_runtime\models\torch\hub\checkpoints\`
- Subgen overrides `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, `XDG_CACHE_HOME`, `PIP_CACHE_DIR`, and `PYTHONNOUSERSITE=1` automatically on every CLI and GUI run so **nothing leaks onto `C:\`**.

### How to Dispose Everything Cleanly
- **Free space while keeping your work**: Run `clean_cache.bat` → Option 1 (deletes heavy `.wav` / stem files, keeps transcripts) or Option 2 (clears all stage cache).
- **Remove all dependencies, Python, models, and tools**: Delete `<subgen>\_runtime\` (or run `clean_cache.bat` → Option 4).
- **Remove the entire app**: Delete the `subgen\` folder. Zero registry keys, zero system pollution.

---

## 2. How to Run

### Option A — GUI Studio (Recommended)
1. First time only: double-click **`setup_portable.bat`** to download a self-contained portable Python into `_runtime\python\` and install `faster-whisper`.
   *(No system Python required! If you are upgrading from an older broken `_runtime\venv`, `setup_portable.bat` cleans it up automatically while keeping all your models, cache, and secrets.)*
2. Double-click **`launch_gui.bat`**.
3. Your browser opens **`http://127.0.0.1:8765/`** automatically.

### Option B — Command Line (CLI)
```powershell
# Inspect hardware, FFmpeg, portable Python status, and installed backends
_runtime\python\python.exe -m subgen doctor

# Generate subtitles (Speech video)
_runtime\python\python.exe -m subgen run "G:\The Poor Man's Soup.mp4" --mode speech --formats srt,vtt,json

# Generate subtitles (Music / Song)
_runtime\python\python.exe -m subgen run "G:\Темная ночь - Temnaya noch - Dark is the night, 1943.mp4" --mode music --lang ru --formats srt,ass,lrc,json

# Search internet lyrics from CLI
_runtime\python\python.exe -m subgen lyrics-search "Temnaya noch"

# Clean heavy audio cache while keeping transcripts
_runtime\python\python.exe -m subgen clean --audio-only
```

---

## 3. Clear 5-Step Workflow

### Step 1 — Input & Generate
1. Click **Browse...** or pick a detected video/song chip.
2. Choose a preset:
   - **Speech / Video**: Dialogue, cooking videos, podcasts, tutorials (`base`, no vocal separation, tight VAD).
   - **Music / Vocals**: Songs, MVs, orchestral vocals (`small`, vocal isolation, softer VAD, karaoke timing).
3. Model guidance for **CPU-only / 2-core machines**:
   - `tiny` (~75 MB): Fastest draft for quick timing tests.
   - `base` (~145 MB): Best daily driver for spoken English.
   - `small` (~465 MB): Recommended minimum for **songs, Russian, Japanese, mixed languages**.
   - `medium` / `large-v3-turbo` (~1.5–1.6 GB): Highest accuracy, noticeably slower on 2-core CPU (use overnight or on short songs).
4. Vocal Isolation options:
   - `none`: Clean speech videos.
   - `ffmpeg_bandpass`: Instant CPU filter that reduces bass/highs to emphasize voice.
   - `demucs`: Neural vocal separation — best for loud orchestral/rock songs (install via Tab 5; falls back to `ffmpeg_bandpass` automatically if not installed).
5. Click **Generate Subtitles**. All stages are cached under `_runtime\cache\<job_id>\` so re-opening or re-exporting is instant.

### Step 2 — Find & Compare with Internet Lyrics
Before manually fixing typos in a song, check if official or synced lyrics already exist:
1. Open **Tab 2: Lyrics Compare** (the search box auto-fills from your filename).
2. Click **Search Online** (queries free **LRCLIB** — no API key needed) or paste lyrics manually.
3. Click **Compare vs Generated** to view a color-coded side-by-side diff + **Similarity %**.
4. Choose your action:
   - **Adopt Synced LRC Timings**: If LRCLIB has a `SYNCED LRC` match, loads exact line timings directly into the Editor! (Then use Global Time Shift in Tab 3 if the video has an intro offset.)
   - **Map Clean Text to Current Timings**: Keeps your detected vocal timing range and swaps in clean official lyrics.
   - **Send as Whisper Hint**: Copies lyric vocabulary into Step 1's *Whisper Initial Prompt* so re-running Whisper spells names/choruses accurately.

### Step 3 — Manual Editor & Live Preview
1. Play the video/audio right inside **Tab 3** with live subtitle overlay.
2. Click **▶** on any row to jump playback to that cue.
3. Precision timing tools:
   - **`[In`** / **`Out]`**: Snaps a cue's start or end to the exact current video playhead!
   - **Global Time Shift (`-500ms`, `-100ms`, `+100ms`, `+500ms`)**: Essential when an adopted `.lrc` is uniformly early/late because of a video intro.
   - **Split / Merge ↓**: Break long lines in half or join broken phrases.
   - **Find & Replace**: Fix recurring name misspellings across the entire file in one click.
   - **QA Warnings (yellow rows)**: Automatically flags `high_cps` (too fast to read), `short_cue`, `overlap`, and `low_confidence` words so you only inspect problem lines.
4. Click **Save Edits** to persist your changes into the job cache.

### Step 4 — Metadata & Final Release Export
1. Open **Tab 4: Metadata & Release**.
2. Fill in release metadata: **Title, Artist, Album, Language, Year, Subber/Author, Translator, Version, License, Notes**.
3. Customize `.ass` styling (font, size, colors, karaoke `\k` highlight).
4. Pick your export formats:
   - `.srt` (universal player-safe subtitles)
   - `.vtt` (web HTML5 + `NOTE` metadata header)
   - `.ass` (styled + karaoke word highlight + `[Script Info]` metadata)
   - `.lrc` (music player lyrics + `[ti:] [ar:] [al:] [by:]` tags)
   - `.json` (full archive with metadata, word timings, and QA report)
5. Optional **Lossless Video Mux**: Package finalized softsubs + container metadata directly into a release `.mkv` or `.mp4` with FFmpeg `-c copy` (instant, zero quality loss!).

### Step 5 — Storage, Cloud Reinforcement & Remote GPU
- Check exact disk usage for `python`, `models`, `cache`, `tools`, and `pip_cache`.
- Clean heavy WAVs while keeping transcripts, wipe all cache, or delete downloaded models anytime.
- **100% Offline Music Upgrade**: Click **Install Offline MDX-Net ONNX (`audio-separator`)** to strip 90–95% of drums/instruments on CPU, and enable **Vocal-Energy Chunks: ON** in Step 1 so long songs never skip verses.
- **Local-First + Online Reinforcement**:
  1. Generate a free local draft in Step 1.
  2. Configure Gemini, Groq, OpenAI-compatible, or a Remote GPU Worker (Colab/Kaggle/RunPod) in Tab 5 (`_runtime\secrets.json`).
  3. In Step 3 (Manual Editor), click **Detect Gaps & Weak Clips** → **Repair Gaps/Weak Audio** (sends *only* broken clips!) or **Polish Draft Text** (fixes mishearings while keeping timestamps).
  4. See `worker/WORKER_GUIDE.md` to boot a free T4 GPU worker on Colab/Kaggle in 2 clicks.
