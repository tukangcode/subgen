# Remote Whisper worker 0.5.5

## Connect

1. In the application bundle, use `worker/Subgen_GPU_Worker.ipynb`. For a development checkout, run `python scripts/build_release.py` from the repository root and upload `dist/Subgen_GPU_Worker.ipynb`. This embeds the matching Python worker and avoids downloading a different version from GitHub.
2. On Colab or Kaggle, enable GPU and internet. Run Cell 1 and then Cell 2. Keep the second cell running. On a RunPod GPU instance, upload this checkout, expose HTTP port 8899 and run `bash worker/start_runpod.sh`.
3. Enter the URL and token in Tab 5. Save and test. Check the version, CUDA device and faster-whisper. The URL is public while the tunnel runs. Keep the token private, clear notebook outputs before sharing and stop the worker when finished.
4. Remote jobs send compressed audio and the optional initial prompt. The app edits and exports subtitles locally. When CUDA cannot load or decode, check the completion log for CPU int8 fallback. The first run may also download model weights.

## Japanese workflow

Select **Music / Vocals** for songs, **Speech** for dialogue. Set the language to **Japanese (ja)**. Use **Transcribe** to keep Japanese. On a GPU, try **large-v3-turbo** for transcription or **large-v3** for an accuracy comparison. The client now honors tiny and base too. Whisper translation produces English only. Select **medium** or **large-v3** for that task.

For Japanese → Indonesian, keep the Japanese track and use **AI Translation** in Tab 3. Select **Indonesian** and enable **Romaji**. Tab 5 has a test button for a single sample sentence. This uses saved provider settings and may incur provider charges. Export **Trilingual** in Tab 4. Check personal names and ambiguous readings manually.

The equivalent CLI workflow uses the job ID printed by the first command.

```bash
python -m subgen run song.mp4 --mode music --backend remote_gpu --model large-v3-turbo --lang ja --task transcribe --speed accurate --no-vad --chunked
python -m subgen translate JOB_ID --source-lang ja --to id --provider gemini --romanize
python -m subgen reexport JOB_ID --track trilingual --formats srt,ass --out output
```

## Troubleshooting

- If a song produces few lines, check Music mode and vocal isolation. VAD is off for music by default. When enabled, a non-silent window with no speech or less than four seconds of speech in over 15 seconds retries once without VAD. The worker keeps the longer speech coverage. Vocal chunks use quiet boundaries and absolute timestamps.
- If connection testing reports an older worker, restart both cells from the bundled notebook and update the URL and token. New sessions use new credentials.
- Changing the separation switch, VAD options, model or preset invalidates the transcript cache. Select **Ignore cache** to compare a worker you updated in place. Back up edited tracks before regenerating the same file.
- In Remote GPU mode, enabling vocal isolation uses the separator configured on the worker. To change the separator model, set `SUBGEN_SEP_MODEL` before starting the worker. The default is `UVR-MDX-NET-Inst_HQ_3.onnx`.
- The translation API returns HTTP 202 and a task ID. Poll `GET /api/translate/status?id=ID`. To cancel, send `POST /api/translate/cancel` with `{"id":"ID"}`. The current request can finish, but no further batch starts and its result is discarded. The editor saves results only if the cues are unchanged. For the synchronous response, include `"async": false` in the original request.
