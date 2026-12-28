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

## Option B — Google Colab Free T4 GPU Worker (3 Minutes, $0, True BS-RoFormer Vocal Separation + Whisper `large-v3-turbo`)

Best when you want **studio-grade neural vocal separation (`BS-RoFormer` / `MDX-Net`)** + **Whisper `large-v3-turbo` (`float16`, `beam=5`, exact word-level karaoke `\k` timing)** with **zero API token limits**.

### Step 1: Open the Notebook in Google Colab
1. Go to **Google Colab**: https://colab.research.google.com/
2. Click **Upload** (or **File → Upload notebook**) and upload:
   `worker\Subgen_GPU_Worker.ipynb` from your `subgen` folder.
   *(Or click **GitHub** tab in Colab → enter `tukangcode/subgen` → open `worker/Subgen_GPU_Worker.ipynb`!)*

### Step 2: Turn On the Free T4 GPU
1. In Colab's top menu, click **Runtime → Change runtime type**.
2. Under **Hardware accelerator**, select **T4 GPU** → click **Save**.

### Step 3: Run Cell 1 & Cell 2
1. Click the Play ▶ button on **Cell 1** (takes ~60–90 seconds once per session to install `faster-whisper`, `audio-separator[gpu]`, and `cloudflared`).
2. Click the Play ▶ button on **Cell 2**. After ~10 seconds it prints:
   ```text
   ================================================================
    SUBGEN REMOTE GPU WORKER READY!
    Worker URL : https://something-random.trycloudflare.com
    Auth Token : xxxxxxxxxxxxxxxxxxxxxxxx
   ================================================================
   ```
3. **Keep that Colab browser tab open** while you transcribe.

### Step 4: Connect Subgen to Your Colab GPU
1. In **Subgen Studio GUI → Tab 5**, paste the **`Worker URL`** and **`Auth Token`**.
2. Click **💾 Save to _runtime/secrets.json**.
3. Click **🚀 Test Remote GPU Connection** — you should see:
   `✓ Connected! GPU: Tesla T4 (15.0 GB VRAM) • Engines: faster_whisper, audio_separator`
4. Go to **Tab 1**, select **Preset = Music / Vocals**, set **ASR Backend = 🚀 Remote GPU Worker**, and click **▶ Generate Subtitles**!
   - Your laptop uploads a tiny compressed audio file (~2 MB), Colab's T4 GPU separates vocals + runs `large-v3-turbo` in ~20 seconds, and the finished cues appear directly in your local Manual Editor!

---

## Option C — Kaggle Free GPU (Alternative to Colab — 30 hrs/week Free!)
1. Go to https://www.kaggle.com/code → **New Notebook** → **File → Import Notebook** → select `worker\Subgen_GPU_Worker.ipynb`.
2. In the right sidebar:
   - Turn **Accelerator** to **GPU T4 x2** (or **P100**).
   - Turn **Internet** to **ON**.
3. Run Cell 1 & Cell 2 → copy the printed `trycloudflare.com` URL & Token into Subgen Tab 5.

---

## Option D — Groq Free Cloud Whisper `large-v3-turbo` (~5 Seconds per Video!)
1. Go to https://console.groq.com/keys → create a free API key (`gsk_...`).
2. Paste into **Subgen Tab 5 → Groq API Key** → Save.
3. In Tab 1, set **ASR Backend = ☁ Groq Whisper large-v3-turbo** (great for long spoken videos and fast English/multilingual audio).
