# Subgen Remote GPU Worker Guide (Colab / Kaggle / RunPod)

Offload heavy neural vocal separation (`BS-RoFormer` / `UVR-MDX-NET`) + `faster-whisper large-v3-turbo` (`float16`, `beam=5`) to a remote CUDA GPU while keeping all editing, lyrics diffing, caching, and final release export locally on your portable `subgen` drive (or Termux!).

## Option 1: Google Colab / Kaggle (Free T4 GPU)
1. Upload `worker/Subgen_GPU_Worker.ipynb` to Google Colab or Kaggle.
2. Enable **GPU (T4)** in Runtime / Accelerator settings.
3. Run **Cell 1** (installs deps + free `cloudflared` tunnel) and **Cell 2** (launches worker).
4. Copy the printed **`Worker URL`** (`https://xxxx.trycloudflare.com`) and **`Auth Token`**.
5. Paste them into **Subgen GUI → Tab 5 (Cloud & Remote GPU)** → click **Save & Test GPU**.

## Option 2: RunPod (RTX 3090 / 4090 / L4 — ~$0.20–$0.40/hr)
1. Start any PyTorch CUDA pod and expose HTTP port **`8899`**.
2. Run:
   ```bash
   git clone https://github.com/tukangcode/subgen.git
   cd subgen && chmod +x worker/start_runpod.sh
   ./worker/start_runpod.sh
   ```
3. Paste the printed `https://<POD_ID>-8899.proxy.runpod.net` URL and `Auth Token` into Subgen Tab 5.

## How to Use with Local-First + Online Reinforcement
- **Full GPU run**: In Step 1, set `ASR Backend = remote_gpu` and click **Generate Subtitles**.
- **Hybrid Reinforcement**: Run locally offline first, then in **Step 3 (Manual Editor)** click **Repair Gaps & Low-Conf Clips** with provider = `remote_gpu` to send *only* the skipped/low-confidence windows!
