# Step-by-Step Setup Guide: Gemini API & Google Colab / Kaggle Free GPU

This guide shows the **fastest way** to get studio-grade music & video subtitles on a 2-core laptop or Termux, while keeping everything 100% portable inside `_runtime/secrets.json`.

---

## Option A — Gemini Audio API (Easiest — 2 Minutes, Free Tier, No GPU Boot!)

Best for **music/singing**, **multilingual tracks (English / Russian / Japanese / Indonesian)**, and **Local-First Online Reinforcement** (repairing skipped verses or polishing misheard lyrics).

### Step 1: Get a Free Gemini API Key
1. Open **Google AI Studio**: https://aistudio.google.com/apikey
2. Sign in with your Google account.
3. Click **Create API key** → copy the key (starts with `AIza...`).

### Step 2: Save It in Subgen (Portable & Disposable)
1. Open **Subgen Studio GUI** (`launch_gui.bat`) → go to **Tab 5: Storage, Cache & Guide**.
2. Scroll to **☁ Portable Cloud APIs & Remote GPU Worker**.
3. Paste your key into **Gemini API Key**.
4. Keep **Gemini Model** set to `gemini-2.5-flash` (fast & generous free tier; use `gemini-2.5-pro` for hardest songs).
5. Click **💾 Save to _runtime/secrets.json**.
   - Your key stays ONLY inside `_runtime/secrets.json` (git-ignored, deleted if you wipe `_runtime/`).

### Step 3: Use It Two Ways
- **Way 1 — Full Song/Video Transcription (Step 1)**:
  - Pick your file → set **Preset = Music / Vocals** → set **ASR Backend = ☁ Gemini Audio API** → click **▶ Generate Subtitles**. Done in ~10–15 seconds!
- **Way 2 — Local-First + Online Reinforcement (Step 3 Manual Editor)**:
  - Run locally offline first → open **Tab 3 (Manual Editor)** → click **🔍 Detect Gaps & Weak Clips** → click **🎙️ Repair Gaps/Weak Audio** (sends *only* missed verses & low-confidence lines to Gemini!) or **✍️ Polish Draft Text** (fixes mishearings while keeping timestamps).

---

## Option B — Google Colab

1. Upload the bundled **Subgen_GPU_Worker.ipynb** to [Google Colab](https://colab.research.google.com/). For a development checkout, run `python scripts/build_release.py` and use the notebook in `dist/` to embed your current worker.
2. Select a GPU runtime if available. Run Cell 1, then Cell 2. The second cell checks the worker locally and opens a temporary public tunnel. Keep the private token out of screenshots and shared notebook outputs.
3. Paste the URL and token into Subgen Tab 5. Save and test. Verify the version is 0.5.5, a GPU is detected and faster-whisper is present. Keep Cell 2 running. Stop it when finished.
4. In Tab 1 choose Music / Vocals, Remote GPU, Japanese (ja), Transcribe, large-v3-turbo and Accurate. Confirm VAD is off and vocal chunks are on. For an existing file, select Ignore cache on the first retest. Save any previous edits separately before generating again.
5. For Indonesian and romaji, select AI Translation in Tab 3 and export Trilingual in Tab 4. The worker handles audio. Text translation uses the separately configured provider.

## Option C — Kaggle

Import the same notebook. Enable internet and a GPU accelerator if available. Follow steps 2–5 above. If a hosted environment disallows tunnels, use an accessible server running the same worker and keep the token private.

---

## Option D — Groq Free Cloud Whisper `large-v3-turbo` (~5 Seconds per Video!)
1. Go to https://console.groq.com/keys → create a free API key (`gsk_...`).
2. Paste into **Subgen Tab 5 → Groq API Key** → Save.
3. In Tab 1, set **ASR Backend = ☁ Groq Whisper large-v3-turbo** (great for long spoken videos and fast English/multilingual audio).
