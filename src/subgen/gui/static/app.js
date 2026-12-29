const DEFAULT_EDITOR_SETTINGS = {
  seekNormal: 1.0,
  seekFine: 0.25,
  seekJump: 5.0,
  nudgeStep: 0.1,
  defaultDur: 2.8,
  stampGap: 0.05,
  overlaySize: 18,
  defaultZoom: 45,
  showWaveform: true,
  autoFollow: true,
  autoClosePrev: true,
  pauseOnQuickType: false,
};

function loadEditorSettings() {
  try {
    const raw = localStorage.getItem("subgen_editor_settings");
    if (raw) return { ...DEFAULT_EDITOR_SETTINGS, ...JSON.parse(raw) };
  } catch (_) {}
  return { ...DEFAULT_EDITOR_SETTINGS };
}

const state = {
  jobId: "",
  translationId: "",
  sourcePath: "",
  mode: "speech",
  cues: [],
  selectedCueIdx: -1,
  undoStack: [],
  qa: null,
  selectedLyric: null,
  pollTimer: null,
  installTimer: null,
  cachedJobs: [],
  waveform: { duration_s: 0, peaks: [] },
  timelineZoom: 45,
  loopCue: false,
  tapQueue: [],
  tapIdx: 0,
  drag: null,
  settings: loadEditorSettings(),
};
state.timelineZoom = state.settings.defaultZoom || 45;

const $ = (id) => document.getElementById(id);

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2600);
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function isEditorActive() {
  const p = $("tab-editor");
  return p && p.classList.contains("active");
}

function switchTab(name) {
  document.querySelectorAll(".step").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "storage") refreshStorage();
  if (name === "editor") {
    if (!state.cues.length && state.cachedJobs.length) {
      loadCachedJob(state.cachedJobs[0].job_id, false);
    } else {
      renderCueTable();
      loadWaveform();
      drawTimeline();
      scrollTimelineToCue(state.selectedCueIdx >= 0 ? state.selectedCueIdx : 0);
    }
  }
}

document.querySelectorAll(".step").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

function pushUndo() {
  state.undoStack.push(JSON.stringify(state.cues));
  if (state.undoStack.length > 40) state.undoStack.shift();
}

function setSourceMedia(filePath) {
  state.sourcePath = filePath;
  $("inputPath").value = filePath;
  updateAsrHint();
  if (!filePath) return;
  const base = filePath.split(/[\\/]/).pop() || "";
  const stem = base.replace(/\.[^.]+$/, "");
  if (!$("exportStem").value) $("exportStem").value = stem;
  if (!$("metaTitle").value) $("metaTitle").value = stem;
  if (!$("lyricsQuery").value) {
    $("lyricsQuery").value = stem.replace(/[\[\]【】()]/g, " ").replace(/\s+/g, " ").trim();
  }
  const player = $("mediaPlayer");
  player.dataset.triedFallback = "0";
  const jobParam = state.jobId ? `&job_id=${encodeURIComponent(state.jobId)}` : "";
  player.src = `/api/media?path=${encodeURIComponent(filePath)}${jobParam}`;
  player.load();
  state.waveform = { duration_s: 0, peaks: [] };
  if (isEditorActive()) loadWaveform();
}

// Preset auto-fill
function applySpeedUi(profile) {
  $("speedProfile").value = profile;
  if (profile === "ultra_fast") {
    $("beamSize").value = "1";
    $("wordTimestamps").value = "false";
  } else if (profile === "fast") {
    $("beamSize").value = "1";
    $("wordTimestamps").value = "true";
  } else {
    $("beamSize").value = "5";
    $("wordTimestamps").value = "true";
  }
}

$("speedProfile").addEventListener("change", (e) => applySpeedUi(e.target.value));

document.querySelectorAll('input[name="mode"]').forEach((r) => {
  r.addEventListener("change", () => {
    state.mode = r.value;
    const previousModel = $("modelSize").value;
    if (r.value === "fast") {
      $("modelSize").value = "tiny";
      $("separator").value = "none";
      $("useVad").value = "true";
      $("vocalChunking").value = "false";
      $("maxCpl").value = "42";
      $("maxCps").value = "19";
      applySpeedUi("ultra_fast");
    } else if (r.value === "music") {
      $("modelSize").value = "small";
      $("separator").value = "mdx_onnx";
      $("useVad").value = "false";
      $("vocalChunking").value = "true";
      $("maxCpl").value = "48";
      $("maxCps").value = "20";
      applySpeedUi("fast");
    } else {
      $("modelSize").value = "base";
      $("separator").value = "none";
      $("useVad").value = "true";
      $("vocalChunking").value = "false";
      $("maxCpl").value = "42";
      $("maxCps").value = "18";
      applySpeedUi("fast");
    }
    if ($("asrBackend").value === "remote_gpu") $("modelSize").value = previousModel;
    updateAsrHint();
  });
});

function updateAsrHint() {
  const backend = $("asrBackend").value;
  const model = $("modelSize").value;
  const lang = $("language").value;
  const translate = $("whisperTask").value === "translate";
  const cloud = ["groq", "gemini"].includes(backend);
  const hints = [];
  let error = "";
  if (cloud) {
    hints.push("The API model is configured in Tab 5.");
    if (translate) error = "Select Transcribe for this API and use AI Translation in Tab 3.";
  } else if (model.endsWith(".en") && (translate || !["en", "auto"].includes(lang))) {
    error = "This model is English-only. Choose a multilingual model such as small or large-v3.";
  } else if (translate && model.endsWith("turbo")) {
    error = "Turbo cannot translate to English. Choose medium or large-v3.";
  } else if (backend === "whisper_cpp" && model.startsWith("distil-")) {
    error = "This distilled model is unavailable in whisper.cpp. Select small or medium.";
  }
  if (lang === "ja") hints.push("For Japanese + Romaji + Indonesian, choose Transcribe here and AI Translation in Tab 3.");
  if (backend === "remote_gpu") {
    hints.push("The worker uses the selected model and chooses GPU fp16 or CPU int8. Enable vocal isolation to use its configured separator.");
  } else if (backend === "whisper_cpp") {
    hints.push("VAD and vocal chunk settings apply to faster-whisper and the Remote GPU Worker.");
  }
  if (state.mode !== "music" && /\.(mp3|flac|m4a|ogg|opus)$|(?:^|[ _.-])(mv|lyrics?|official music video)(?:[ _.-]|$)|『/i.test($("inputPath").value)) {
    hints.push("Song or music video? Music / Vocals turns off speech VAD and enables vocal chunks.");
  }
  $("modelSize").disabled = cloud;
  $("computeType").disabled = cloud || ["remote_gpu", "whisper_cpp"].includes(backend);
  $("asrHint").textContent = [error, ...hints].filter(Boolean).join(" ");
  $("asrHint").classList.toggle("invalid", !!error);
  $("btnRun").disabled = !!error;
}
["modelSize", "language", "whisperTask", "asrBackend", "separator"].forEach(id =>
  $(id).addEventListener("change", updateAsrHint));
$("inputPath").addEventListener("input", updateAsrHint);
updateAsrHint();

async function refreshStatus() {
  try {
    const data = await api("/api/status");
    const hw = data.hardware;
    const gpuTxt = hw.has_cuda ? "CUDA GPU" : `CPU (${hw.cpu_count} threads, int8)`;
    const asrOk = hw.installed_backends.faster_whisper || hw.installed_backends.whisper_cpp
      ? "Local ASR ready" : "No local ASR";
    $("hwBadge").textContent = `${gpuTxt} • FFmpeg ${hw.ffmpeg_path ? "OK" : "Missing"} • ${asrOk}`;
    if (!$("exportDir").value) $("exportDir").value = data.default_output_dir;

    state.cachedJobs = data.cached_jobs || [];

    const nm = $("nearbyMedia");
    nm.innerHTML = "";
    data.nearby_media.forEach((m) => {
      const btn = document.createElement("button");
      btn.className = "chip";
      btn.textContent = `${m.name} (${m.size_mb} MB)`;
      btn.onclick = () => {
        setSourceMedia(m.path);
        const matchJob = state.cachedJobs.find((j) => j.name === m.name);
        if (matchJob && !state.cues.length) {
          loadCachedJob(matchJob.job_id, false);
          toast(`Selected ${m.name} & loaded cached Whisper cues!`);
        } else {
          toast(`Selected ${m.name}`);
        }
      };
      nm.appendChild(btn);
    });

    renderCachedJobs(state.cachedJobs);
    populateEditorJobSelect(state.cachedJobs);
    renderStorageData(hw.storage, state.cachedJobs, hw.installed_backends);
    if (data.secrets) {
      renderSecretsUi(data.secrets);
      annotateBackendDropdown(hw.installed_backends, data.secrets);
    }

    // Hydrate active or latest finished job automatically so Editor is never unexpectedly empty!
    await hydrateFromServerJob();
  } catch (e) {
    console.error("refreshStatus failed:", e);
    $("hwBadge").textContent = "Server error";
  }
}

function populateEditorJobSelect(jobs) {
  const sel = $("editorJobSelect");
  if (!sel) return;
  const prev = state.jobId || sel.value;
  sel.innerHTML = '<option value="">Load cached job...</option>';
  (jobs || []).forEach((j) => {
    const opt = document.createElement("option");
    opt.value = j.job_id;
    opt.textContent = `${j.name} [${j.job_id}]`;
    sel.appendChild(opt);
  });
  if (prev) sel.value = prev;
}

async function hydrateFromServerJob() {
  try {
    const st = await api("/api/job-status");
    if (st.running) {
      $("jobStage").textContent = st.stage;
      $("jobBar").style.width = `${st.progress}%`;
      $("jobMessage").textContent = st.message;
      $("jobLogs").textContent = (st.logs || []).join("\n");
      startPollingJob();
      return;
    }
    if (st.result && Array.isArray(st.result.cues) && st.result.cues.length > 0 && !state.cues.length) {
      // Edited/translated cues can be newer than the last pipeline result.
      if (state.cachedJobs.some(j => j.job_id === st.result.job_id && j.stages.edited)) {
        await loadCachedJob(st.result.job_id, false);
      } else {
        applyPipelineResult(st.result, false);
      }
      $("jobStage").textContent = st.stage || "done";
      $("jobBar").style.width = "100%";
      $("jobMessage").textContent = st.message || `Loaded ${st.result.cues.length} generated cues.`;
      $("jobLogs").textContent = (st.logs || []).join("\n");
      return;
    }
  } catch (e) {
    console.error("job-status hydrate error:", e);
  }
  // If server restarted fresh, preload latest cached job quietly so Tab 3 always has its Whisper cues
  if (!state.cues.length && state.cachedJobs.length > 0) {
    await loadCachedJob(state.cachedJobs[0].job_id, false);
  }
}

function applyPipelineResult(res, autoOpenEditor = true) {
  state.jobId = res.job_id || state.jobId;
  state.undoStack = [];
  state.cues = Array.isArray(res.cues) ? res.cues : [];
  state.selectedCueIdx = state.cues.length ? 0 : -1;
  state.qa = res.qa || null;
  $("metaLanguage").value = res.language || "und";
  if (res.source_path) {
    setSourceMedia(res.source_path);
  } else {
    state.waveform = { duration_s: 0, peaks: [] };
  }
  const openBtn = $("btnOpenGeneratedEditor");
  if (openBtn) {
    openBtn.style.display = state.cues.length ? "inline-flex" : "none";
    openBtn.textContent = `Open ${state.cues.length} Cues in Editor →`;
  }
  if ($("editorJobSelect") && state.jobId) $("editorJobSelect").value = state.jobId;
  renderCueTable();
  loadWaveform();
  if (autoOpenEditor && state.cues.length > 0) {
    switchTab("editor");
    scrollTimelineToCue(0);
  }
}

function annotateBackendDropdown(backends, sec) {
  const sel = $("asrBackend");
  if (sel) {
    const labels = {
      auto: `Auto Local (${backends.faster_whisper ? "faster-whisper ✓" : backends.whisper_cpp ? "whisper.cpp ✓" : "install in Tab 5"})`,
      faster_whisper: `Local faster-whisper (int8 CPU — ${backends.faster_whisper ? "✓ Ready" : "○ Not installed"})`,
      whisper_cpp: `Local whisper.cpp (Termux/C++ — ${backends.whisper_cpp ? "✓ Ready" : "○ Not installed"})`,
      gemini: `☁ Gemini Audio API (${sec.gemini_configured ? "✓ Key saved" : "○ Add key in Tab 5"})`,
      groq: `☁ Groq Whisper large-v3-turbo (${sec.groq_configured ? "✓ Key saved" : "○ Add key in Tab 5"})`,
      remote_gpu: `🚀 Remote GPU Worker (${sec.remote_gpu_configured ? "✓ URL set" : "○ Set Colab/RunPod in Tab 5"})`,
    };
    Array.from(sel.options).forEach((opt) => {
      if (labels[opt.value]) opt.textContent = labels[opt.value];
    });
  }

  const trSel = $("translateProvider");
  if (trSel) {
    const trLabels = {
      gemini: `Gemini API (${sec.gemini_configured ? "✓ Ready" : "○ Add key in Tab 5"})`,
      openrouter: `OpenRouter 100+ models (${sec.openrouter_configured ? "✓ Ready" : "○ Add key in Tab 5"})`,
      openai: `OpenAI-Compatible / Ollama (${sec.openai_configured ? "✓ Ready" : "○ Add key in Tab 5"})`,
      opencode: `OpenCode CLI (${backends.opencode ? "✓ Installed" : "○ Not found on PATH"})`,
    };
    Array.from(trSel.options).forEach((opt) => {
      if (trLabels[opt.value]) opt.textContent = trLabels[opt.value];
    });
    if (sec.default_translate_provider && trLabels[sec.default_translate_provider]) {
      trSel.value = sec.default_translate_provider;
    }
  }
  if ($("opencodeStatus")) {
    $("opencodeStatus").textContent = backends.opencode ? "(✓ opencode detected)" : "(○ not on PATH)";
  }
}

function renderCachedJobs(jobs) {
  const renderInto = (el, withDelete) => {
    el.innerHTML = "";
    if (!jobs || !jobs.length) {
      el.innerHTML = '<div class="muted">No cached jobs yet.</div>';
      return;
    }
    jobs.forEach((j) => {
      const div = document.createElement("div");
      div.className = "job-item";
      const stages = Object.entries(j.stages).filter(([, v]) => v).map(([k]) => k).join(", ");
      div.innerHTML = `
        <div>
          <strong>${escapeHtml(j.name)}</strong>
          <div class="meta">ID: ${j.job_id} • ${j.duration_s}s • ${j.size_human} • Stages: ${stages || "none"}</div>
        </div>
        <div class="btn-group">
          <button class="btn small primary" data-load="${j.job_id}">Load in Editor</button>
          ${withDelete ? `<button class="btn small secondary" data-clean-wav="${j.job_id}">Clean WAV</button>` : ""}
          ${withDelete ? `<button class="btn small danger" data-clean-job="${j.job_id}">Delete</button>` : ""}
        </div>`;
      el.appendChild(div);
    });
    el.querySelectorAll("[data-load]").forEach((b) =>
      b.addEventListener("click", () => loadCachedJob(b.dataset.load))
    );
    el.querySelectorAll("[data-clean-wav]").forEach((b) =>
      b.addEventListener("click", () => cleanCacheAction("job", b.dataset.cleanWav, true))
    );
    el.querySelectorAll("[data-clean-job]").forEach((b) =>
      b.addEventListener("click", () => cleanCacheAction("job", b.dataset.cleanJob, false))
    );
  };
  renderInto($("cachedJobsQuick"), false);
  renderInto($("storageJobs"), true);
}

async function loadCachedJob(jobId, openEditorTab = true) {
  if (!jobId) return;
  try {
    const data = await api(`/api/job/load?job_id=${encodeURIComponent(jobId)}`);
    state.jobId = jobId;
    state.undoStack = [];
    $("metaLanguage").value = data.language || "und";
    state.cues = Array.isArray(data.cues) ? data.cues : [];
    state.selectedCueIdx = state.cues.length ? 0 : -1;
    state.qa = data.qa || null;
    if (data.media_info && data.media_info.path) {
      setSourceMedia(data.media_info.path);
    } else {
      state.waveform = { duration_s: 0, peaks: [] };
    }
    if ($("editorJobSelect")) $("editorJobSelect").value = jobId;
    const openBtn = $("btnOpenGeneratedEditor");
    if (openBtn && state.cues.length) {
      openBtn.style.display = "inline-flex";
      openBtn.textContent = `Open ${state.cues.length} Cues in Editor →`;
    }
    renderCueTable();
    loadWaveform();
    if (openEditorTab) {
      switchTab("editor");
      scrollTimelineToCue(0);
      toast(`Loaded ${state.cues.length} cues from job ${jobId}`);
    }
  } catch (e) {
    console.error("loadCachedJob failed:", e);
    if (openEditorTab) toast(`Load failed: ${e.message}`);
  }
}

// File pickers
$("btnBrowseMedia").onclick = async () => {
  const res = await api("/api/browse", { method: "POST", body: JSON.stringify({ kind: "media" }) });
  if (res.path) setSourceMedia(res.path);
};
$("btnBrowseOut").onclick = async () => {
  const res = await api("/api/browse", { method: "POST", body: JSON.stringify({ kind: "dir" }) });
  if (res.path) $("exportDir").value = res.path;
};
$("btnRefreshJobs").onclick = refreshStatus;

// Run Pipeline
$("btnRun").onclick = async () => {
  const inputPath = $("inputPath").value.trim();
  if (!inputPath) return toast("Select a media file first.");
  setSourceMedia(inputPath);
  const mode = document.querySelector('input[name="mode"]:checked').value;
  state.mode = mode;

  try {
    await api("/api/run", {
      method: "POST",
      body: JSON.stringify({
        input_path: inputPath,
        mode,
        model_size: $("modelSize").value,
        speed_profile: $("speedProfile").value,
        asr_backend: $("asrBackend").value,
        compute_type: $("computeType").value,
        beam_size: Number($("beamSize").value),
        word_timestamps: $("wordTimestamps").value === "true",
        language: $("language").value,
        task: $("whisperTask").value,
        separator: $("separator").value,
        use_vad: $("useVad").value === "true",
        vocal_chunking: $("vocalChunking").value === "true",
        max_cpl: Number($("maxCpl").value),
        max_cps: Number($("maxCps").value),
        initial_prompt: $("initialPrompt").value,
        force: $("forceRerun").checked,
        out_dir: $("exportDir").value || undefined,
      }),
    });
    startPollingJob();
  } catch (e) {
    toast(e.message);
  }
};

function startPollingJob() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    try {
      const st = await api("/api/job-status");
      $("jobStage").textContent = st.stage;
      $("jobBar").style.width = `${st.progress}%`;
      $("jobMessage").textContent = st.message;
      $("jobLogs").textContent = (st.logs || []).join("\n");

      if (!st.running) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        if (st.error) {
          toast(`Pipeline failed: ${st.error}`);
        } else if (st.result) {
          applyPipelineResult(st.result, true);
          refreshStatus();
          toast(`Done! ${state.cues.length} cues loaded into Editor & Timeline.`);
        }
      }
    } catch (err) {
      console.error("poll error:", err);
    }
  }, 800);
}

$("btnOpenGeneratedEditor").onclick = () => {
  switchTab("editor");
  scrollTimelineToCue(state.selectedCueIdx >= 0 ? state.selectedCueIdx : 0);
};
$("editorJobSelect").onchange = (e) => {
  if (e.target.value) loadCachedJob(e.target.value, true);
};
$("btnJumpFirstCue").onclick = () => {
  if (!state.cues.length) return toast("No cues loaded yet.");
  selectCue(0, true);
  scrollTimelineToCue(0);
};

// TAB 2: LYRICS SEARCH & COMPARE
$("btnSearchLyrics").onclick = async () => {
  const q = $("lyricsQuery").value.trim();
  const track = $("lyricsTrack").value.trim();
  const artist = $("lyricsArtist").value.trim();
  if (!q && !track) return toast("Enter a song title or artist to search.");
  $("lyricsResults").innerHTML = '<div class="muted">Searching LRCLIB...</div>';
  try {
    const data = await api("/api/lyrics/search", {
      method: "POST",
      body: JSON.stringify({ query: q, track_name: track, artist_name: artist }),
    });
    const list = $("lyricsResults");
    list.innerHTML = "";
    if (!data.results.length) {
      list.innerHTML = '<div class="muted">No online matches found. You can paste lyrics directly on the right.</div>';
      return;
    }
    data.results.forEach((item) => {
      const div = document.createElement("div");
      div.className = "job-item";
      const badge = item.has_synced ? '<span class="badge-ok">SYNCED LRC</span>' : '<span class="badge-warn">PLAIN</span>';
      div.innerHTML = `
        <div>
          <strong>${escapeHtml(item.track_name)}</strong> ${badge}
          <div class="meta">${escapeHtml(item.artist_name)} ${item.album_name ? "• " + escapeHtml(item.album_name) : ""} • ${Math.round(item.duration)}s</div>
        </div>
        <button class="btn small secondary">Use</button>`;
      div.querySelector("button").onclick = () => {
        state.selectedLyric = item;
        $("referenceLyrics").value = item.synced_lyrics || item.plain_lyrics || "";
        $("lyricsSourceBadge").textContent = item.has_synced ? "LRCLIB Synced" : "LRCLIB Plain";
        if (item.track_name) $("metaTitle").value = item.track_name;
        if (item.artist_name) $("metaArtist").value = item.artist_name;
        if (item.album_name) $("metaAlbum").value = item.album_name;
        toast(`Loaded lyrics: ${item.track_name}`);
      };
      list.appendChild(div);
    });
  } catch (e) {
    $("lyricsResults").innerHTML = `<div class="muted">Search failed: ${escapeHtml(e.message)}</div>`;
  }
};

$("btnCompareLyrics").onclick = async () => {
  const ref = $("referenceLyrics").value.trim();
  if (!ref) return toast("Paste or select reference lyrics first.");
  try {
    const diff = await api("/api/lyrics/compare", {
      method: "POST",
      body: JSON.stringify({ cues: state.cues, reference_text: ref }),
    });
    $("diffSummary").textContent = `Similarity: ${diff.similarity_pct}% (${diff.generated_line_count} gen vs ${diff.reference_line_count} ref lines)`;
    const tbody = $("diffBody");
    tbody.innerHTML = "";
    diff.rows.forEach((r) => {
      const tr = document.createElement("tr");
      tr.className = `diff-${r.status}`;
      tr.innerHTML = `
        <td>${r.status}</td>
        <td>${r.gen_index ?? ""}</td>
        <td>${escapeHtml(r.gen_text)}</td>
        <td>${r.ref_index ?? ""}</td>
        <td>${escapeHtml(r.ref_text)}</td>`;
      tbody.appendChild(tr);
    });
  } catch (e) {
    toast(e.message);
  }
};

$("btnAdoptLrc").onclick = async () => {
  const ref = $("referenceLyrics").value.trim();
  if (!ref) return toast("No LRC text in reference box.");
  try {
    const data = await api("/api/lyrics/parse-lrc", {
      method: "POST",
      body: JSON.stringify({ lrc_text: ref, duration_s: $("mediaPlayer").duration || null }),
    });
    if (!data.cues.length) return toast("No [mm:ss.xx] timestamps found in reference lyrics.");
    pushUndo();
    state.cues = data.cues;
    renderCueTable();
    switchTab("editor");
    toast(`Adopted ${data.cues.length} synced LRC cues!`);
  } catch (e) {
    toast(e.message);
  }
};

$("btnMapLyrics").onclick = async () => {
  const ref = $("referenceLyrics").value.trim();
  if (!ref || !state.cues.length) return toast("Need both generated cues and reference lyrics.");
  try {
    const data = await api("/api/lyrics/map-timings", {
      method: "POST",
      body: JSON.stringify({ cues: state.cues, reference_text: ref }),
    });
    pushUndo();
    state.cues = data.cues;
    renderCueTable();
    switchTab("editor");
    toast(`Mapped clean reference lyrics onto ${data.cues.length} cue timings.`);
  } catch (e) {
    toast(e.message);
  }
};

$("btnSendToPrompt").onclick = () => {
  const ref = $("referenceLyrics").value.replace(/\[\d+:\d+(?:\.\d+)?\]/g, "").replace(/\s+/g, " ").trim();
  if (!ref) return toast("No lyrics text to send.");
  $("initialPrompt").value = ref.slice(0, 600);
  switchTab("generate");
  toast("Sent lyrics excerpt to Whisper Initial Prompt!");
};

$("btnSendToTapSync").onclick = () => {
  const ref = $("referenceLyrics").value.trim();
  if (!ref) return toast("Paste or select lyrics first.");
  $("tapLyricsInput").value = ref;
  loadTapQueueFromText(ref);
  $("tapSyncDrawer").open = true;
  switchTab("editor");
  toast(`Loaded ${state.tapQueue.length} lines into Tap-to-Sync! Press Space to play & tap T.`);
};

// ============================================================================
// TAB 3: STUDIO EDITOR, WAVEFORM TIMELINE, SHORTCUTS, TAP-TO-SYNC & SETTINGS
// ============================================================================
const player = $("mediaPlayer");
const tlCanvas = $("timelineCanvas");
const tlViewport = $("timelineViewport");
const tlCtx = tlCanvas.getContext("2d");

$("playbackRate").onchange = () => { player.playbackRate = Number($("playbackRate").value); };

player.addEventListener("error", () => {
  if (player.dataset.triedFallback === "1") return;
  if (state.jobId) {
    player.dataset.triedFallback = "1";
    player.src = `/api/media?job_id=${encodeURIComponent(state.jobId)}&audio_fallback=1`;
    player.load();
    toast("Video format/path unavailable — switched preview to cached audio WAV for subtitle sync.");
  }
});

function togglePlayPause() {
  if (player.paused) {
    player.play().catch(() => {});
  } else {
    player.pause();
  }
}

function seekBy(deltaSec) {
  const dur = getTrackDuration();
  const next = Math.max(0, Math.min(dur || 99999, (player.currentTime || 0) + deltaSec));
  player.currentTime = next;
  updatePlaybackUi(next);
  drawTimeline();
}

function getTrackDuration() {
  if (Number.isFinite(player.duration) && player.duration > 0) return player.duration;
  if (state.waveform.duration_s > 0) return state.waveform.duration_s;
  if (state.cues.length) return Math.max(30, state.cues[state.cues.length - 1].end + 5);
  return 60;
}

$("btnPlayPause").onclick = togglePlayPause;
player.addEventListener("play", () => { $("btnPlayPause").textContent = "⏸ Pause"; });
player.addEventListener("pause", () => { $("btnPlayPause").textContent = "▶ Play"; });
player.addEventListener("loadedmetadata", () => { drawTimeline(); });

document.querySelectorAll("[data-seek]").forEach((b) => {
  b.onclick = () => seekBy(Number(b.dataset.seek));
});

$("btnLoopCue").onclick = () => {
  state.loopCue = !state.loopCue;
  $("btnLoopCue").classList.toggle("active-loop", state.loopCue);
  toast(state.loopCue ? "Loop Selected Cue: ON (press L to toggle)" : "Loop Selected Cue: OFF");
  if (state.loopCue && state.selectedCueIdx >= 0 && state.cues[state.selectedCueIdx]) {
    player.currentTime = state.cues[state.selectedCueIdx].start;
    player.play().catch(() => {});
  }
};

function formatReadout(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const ms = Math.floor((sec - Math.floor(sec)) * 1000);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

function updatePlaybackUi(t) {
  $("playheadReadout").textContent = formatReadout(t);
  let activeIdx = -1;
  for (let i = 0; i < state.cues.length; i++) {
    if (t >= state.cues[i].start && t <= state.cues[i].end) {
      activeIdx = i;
      break;
    }
  }
  const ov = $("subtitleOverlay");
  if (activeIdx >= 0) {
    const activeCue = state.cues[activeIdx];
    const transHtml = activeCue.translation
      ? `<span class="trans-line">${escapeHtml(activeCue.translation)}</span>`
      : "";
    ov.innerHTML = `${escapeHtml(activeCue.text)}${transHtml}`;
  } else {
    ov.innerHTML = "";
  }
  document.querySelectorAll("#cueBody tr").forEach((tr, idx) => {
    tr.classList.toggle("active-cue", idx === activeIdx);
  });

  // Loop selected cue cleanly if enabled
  if (state.loopCue && !player.paused && state.selectedCueIdx >= 0 && state.cues[state.selectedCueIdx]) {
    const sel = state.cues[state.selectedCueIdx];
    if (t >= sel.end || t < sel.start - 0.15) {
      player.currentTime = sel.start;
    }
  }
}

player.addEventListener("timeupdate", () => updatePlaybackUi(player.currentTime || 0));

// Smooth 60 FPS timeline needle animation while playing
function animationLoop() {
  if (isEditorActive() && !player.paused) {
    const t = player.currentTime || 0;
    updatePlaybackUi(t);
    drawTimeline();
    if ($("chkAutoFollow").checked) {
      const px = t * state.timelineZoom;
      const vw = tlViewport.clientWidth;
      if (px < tlViewport.scrollLeft + 40 || px > tlViewport.scrollLeft + vw - 80) {
        tlViewport.scrollLeft = Math.max(0, px - vw * 0.3);
      }
    }
  }
  requestAnimationFrame(animationLoop);
}
requestAnimationFrame(animationLoop);

// --- WAVEFORM LOADER & CANVAS TIMELINE ---
async function loadWaveform() {
  if (!state.jobId && !state.sourcePath) return;
  if (state.waveform.peaks && state.waveform.peaks.length > 0) {
    drawTimeline();
    return;
  }
  try {
    const params = new URLSearchParams();
    if (state.jobId) params.set("job_id", state.jobId);
    if (state.sourcePath) params.set("path", state.sourcePath);
    params.set("bins", "1400");
    const data = await api(`/api/waveform?${params.toString()}`);
    state.waveform = data;
    drawTimeline();
  } catch (_) {
    drawTimeline();
  }
}

function drawTimeline() {
  if (!tlCanvas || !tlViewport) return;
  const dur = getTrackDuration();
  const pxPerSec = state.timelineZoom;
  const minWidth = Math.max(tlViewport.clientWidth - 2, 600);
  const width = Math.max(minWidth, Math.ceil(dur * pxPerSec) + 80);
  const height = 164;
  if (tlCanvas.width !== width) tlCanvas.width = width;
  if (tlCanvas.height !== height) tlCanvas.height = height;

  const ctx = tlCtx;
  ctx.clearRect(0, 0, width, height);

  // Background
  ctx.fillStyle = "#0b0e14";
  ctx.fillRect(0, 0, width, height);

  // Ruler background
  ctx.fillStyle = "#141824";
  ctx.fillRect(0, 0, width, 26);
  ctx.strokeStyle = "#293145";
  ctx.beginPath();
  ctx.moveTo(0, 26);
  ctx.lineTo(width, 26);
  ctx.stroke();

  // Smart ruler ticks
  const majorStep = pxPerSec >= 90 ? 1 : pxPerSec >= 45 ? 2 : pxPerSec >= 20 ? 5 : pxPerSec >= 10 ? 10 : 30;
  ctx.font = "11px Consolas, monospace";
  ctx.fillStyle = "#8a97b2";
  ctx.strokeStyle = "#22293b";
  for (let s = 0; s <= dur + majorStep; s += majorStep) {
    const x = Math.round(s * pxPerSec) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, 18);
    ctx.lineTo(x, height);
    ctx.stroke();
    const mm = Math.floor(s / 60);
    const ss = Math.floor(s % 60);
    ctx.fillText(`${mm}:${String(ss).padStart(2, "0")}`, x + 3, 15);
  }

  // Waveform bars behind cues
  const peaks = state.waveform.peaks || [];
  if (state.settings.showWaveform && peaks.length > 0 && state.waveform.duration_s > 0) {
    const waveMidY = 92;
    const waveMaxH = 54;
    const totalWavePx = state.waveform.duration_s * pxPerSec;
    const binW = totalWavePx / peaks.length;
    ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
    for (let i = 0; i < peaks.length; i++) {
      const h = Math.max(2, peaks[i] * waveMaxH * 2);
      const x = i * binW;
      ctx.fillRect(x, waveMidY - h / 2, Math.max(1, binW - 0.3), h);
    }
  }

  // QA warning set
  const warnSet = new Set();
  if (state.qa && state.qa.warnings) {
    state.qa.warnings.forEach((w) => warnSet.add(w.cue));
  }

  // Cue blocks
  const tNow = player.currentTime || 0;
  const blockY = 54;
  const blockH = 78;
  if (state.cues.length > 0 && state.cues[0].start > 4.0) {
    const introW = state.cues[0].start * pxPerSec;
    ctx.fillStyle = "rgba(148, 163, 184, 0.08)";
    ctx.fillRect(0, blockY, introW, blockH);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "italic 12px Segoe UI, sans-serif";
    ctx.fillText(
      `♪ Instrumental / Intro — Cue #1 starts at ${formatReadout(state.cues[0].start)} (click ⏭ Cue #1)`,
      10,
      blockY + 42
    );
  }
  state.cues.forEach((c, idx) => {
    const x1 = c.start * pxPerSec;
    const x2 = Math.max(x1 + 8, c.end * pxPerSec);
    const w = x2 - x1;
    const isSel = idx === state.selectedCueIdx;
    const isActive = tNow >= c.start && tNow <= c.end;
    const hasWarn = warnSet.has(idx + 1);

    ctx.fillStyle = isSel
      ? "rgba(91, 140, 255, 0.45)"
      : isActive
      ? "rgba(52, 211, 153, 0.35)"
      : hasWarn
      ? "rgba(251, 191, 36, 0.25)"
      : "rgba(91, 140, 255, 0.22)";
    ctx.fillRect(x1, blockY, w, blockH);

    ctx.strokeStyle = isSel ? "#ffffff" : isActive ? "#34d399" : hasWarn ? "#fbbf24" : "#5b8cff";
    ctx.lineWidth = isSel ? 2 : 1;
    ctx.strokeRect(x1 + 0.5, blockY + 0.5, w - 1, blockH - 1);

    // Resize edge grips
    ctx.fillStyle = isSel ? "#ffffff" : "rgba(147, 197, 253, 0.65)";
    ctx.fillRect(x1, blockY, 4, blockH);
    ctx.fillRect(x2 - 4, blockY, 4, blockH);

    // Clip text inside cue block
    if (w > 22) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x1 + 6, blockY + 4, w - 12, blockH - 8);
      ctx.clip();
      ctx.fillStyle = "#93c5fd";
      ctx.font = "bold 11px Segoe UI, sans-serif";
      ctx.fillText(`#${idx + 1}`, x1 + 7, blockY + 17);
      ctx.fillStyle = "#f1f5f9";
      ctx.font = "12px Segoe UI, sans-serif";
      const lines = String(c.text || "").split("\n");
      ctx.fillText(lines[0] || "", x1 + 7, blockY + 36);
      if (c.translation) {
        ctx.fillStyle = "#fde68a";
        ctx.font = "11px Segoe UI, sans-serif";
        ctx.fillText(String(c.translation).replace(/\n/g, " "), x1 + 7, blockY + 55);
      } else if (lines[1]) {
        ctx.fillText(lines[1], x1 + 7, blockY + 54);
      }
      ctx.restore();
    }
  });

  // Playhead needle
  const pxNow = tNow * pxPerSec;
  ctx.strokeStyle = "#f87171";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(pxNow, 0);
  ctx.lineTo(pxNow, height);
  ctx.stroke();
  ctx.fillStyle = "#f87171";
  ctx.beginPath();
  ctx.moveTo(pxNow - 6, 0);
  ctx.lineTo(pxNow + 6, 0);
  ctx.lineTo(pxNow, 10);
  ctx.closePath();
  ctx.fill();

  $("zoomReadout").textContent = `${Math.round(pxPerSec)} px/s`;
}

function hitTestTimeline(x, y) {
  if (y < 52 || y > 134) return null;
  const pxPerSec = state.timelineZoom;
  for (let i = state.cues.length - 1; i >= 0; i--) {
    const c = state.cues[i];
    const x1 = c.start * pxPerSec;
    const x2 = Math.max(x1 + 8, c.end * pxPerSec);
    if (x >= x1 - 4 && x <= x2 + 4) {
      if (Math.abs(x - x1) <= 7) return { idx: i, mode: "resize-start" };
      if (Math.abs(x - x2) <= 7) return { idx: i, mode: "resize-end" };
      return { idx: i, mode: "move" };
    }
  }
  return null;
}

tlCanvas.addEventListener("mousedown", (e) => {
  const rect = tlCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const hit = hitTestTimeline(x, y);
  if (hit) {
    const c = state.cues[hit.idx];
    selectCue(hit.idx, false);
    pushUndo();
    state.drag = {
      idx: hit.idx,
      mode: hit.mode,
      startX: x,
      origStart: c.start,
      origEnd: c.end,
      moved: false,
    };
  } else {
    const t = Math.max(0, x / state.timelineZoom);
    player.currentTime = t;
    updatePlaybackUi(t);
    drawTimeline();
    state.drag = { mode: "scrub" };
  }
});

window.addEventListener("mousemove", (e) => {
  if (!state.drag) {
    if (isEditorActive()) {
      const rect = tlCanvas.getBoundingClientRect();
      if (e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom) {
        const hit = hitTestTimeline(e.clientX - rect.left, e.clientY - rect.top);
        tlCanvas.style.cursor = !hit ? "pointer" : hit.mode === "move" ? "grab" : "ew-resize";
      }
    }
    return;
  }
  const rect = tlCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  if (state.drag.mode === "scrub") {
    const t = Math.max(0, x / state.timelineZoom);
    player.currentTime = t;
    updatePlaybackUi(t);
    drawTimeline();
    return;
  }
  const dt = (x - state.drag.startX) / state.timelineZoom;
  if (Math.abs(dt) > 0.01) state.drag.moved = true;
  const c = state.cues[state.drag.idx];
  if (!c) return;
  if (state.drag.mode === "move") {
    const dur = state.drag.origEnd - state.drag.origStart;
    c.start = Number(Math.max(0, state.drag.origStart + dt).toFixed(3));
    c.end = Number((c.start + dur).toFixed(3));
  } else if (state.drag.mode === "resize-start") {
    c.start = Number(Math.max(0, Math.min(c.end - 0.15, state.drag.origStart + dt)).toFixed(3));
  } else if (state.drag.mode === "resize-end") {
    c.end = Number(Math.max(c.start + 0.15, state.drag.origEnd + dt).toFixed(3));
  }
  syncInspectorFromSelection();
  drawTimeline();
});

window.addEventListener("mouseup", () => {
  if (!state.drag) return;
  const d = state.drag;
  state.drag = null;
  if (d.mode !== "scrub") {
    if (!d.moved) {
      state.undoStack.pop(); // no actual drag change
      const c = state.cues[d.idx];
      if (c) {
        player.currentTime = c.start;
        updatePlaybackUi(c.start);
      }
    } else {
      state.cues.sort((a, b) => a.start - b.start);
    }
    renderCueTable();
    drawTimeline();
  }
});

// Zoom controls & Ctrl+Wheel zoom
function setTimelineZoom(newZoom) {
  state.timelineZoom = Math.max(8, Math.min(240, newZoom));
  drawTimeline();
}
$("btnZoomIn").onclick = () => setTimelineZoom(state.timelineZoom * 1.35);
$("btnZoomOut").onclick = () => setTimelineZoom(state.timelineZoom / 1.35);
$("btnZoomFit").onclick = () => {
  const dur = Math.max(10, getTrackDuration());
  setTimelineZoom(Math.max(8, (tlViewport.clientWidth - 40) / dur));
};
tlViewport.addEventListener("wheel", (e) => {
  if (e.ctrlKey) {
    e.preventDefault();
    setTimelineZoom(e.deltaY < 0 ? state.timelineZoom * 1.2 : state.timelineZoom / 1.2);
  }
}, { passive: false });

// --- SELECTED CUE INSPECTOR ---
function selectCue(idx, seekPlayer = false) {
  if (idx < 0 || idx >= state.cues.length) {
    state.selectedCueIdx = -1;
  } else {
    state.selectedCueIdx = idx;
    if (seekPlayer) {
      player.currentTime = state.cues[idx].start;
      updatePlaybackUi(state.cues[idx].start);
    }
  }
  syncInspectorFromSelection();
  document.querySelectorAll("#cueBody tr").forEach((tr, i) => {
    tr.classList.toggle("selected-cue", i === state.selectedCueIdx);
  });
  drawTimeline();
}

function syncInspectorFromSelection() {
  const c = state.cues[state.selectedCueIdx];
  if (!c) {
    $("selectedCueBadge").textContent = "No cue selected";
    $("selCueText").value = "";
    $("selCueTrans").value = "";
    $("selCueRom").value = "";
    $("selCueStart").value = "0.000";
    $("selCueEnd").value = "0.000";
    return;
  }
  $("selectedCueBadge").textContent = `Cue #${state.selectedCueIdx + 1} (${(c.end - c.start).toFixed(2)}s)`;
  $("selCueText").value = c.text || "";
  $("selCueTrans").value = c.translation || "";
  $("selCueRom").value = c.romanization || "";
  $("selCueStart").value = Number(c.start).toFixed(3);
  $("selCueEnd").value = Number(c.end).toFixed(3);
}

$("selCueText").addEventListener("change", () => {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return;
  pushUndo();
  c.text = $("selCueText").value;
  c.words = [];
  renderCueTable();
  drawTimeline();
});

$("selCueTrans").addEventListener("change", () => {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return;
  pushUndo();
  c.translation = $("selCueTrans").value;
  renderCueTable();
  drawTimeline();
});

$("selCueRom").addEventListener("change", () => {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return;
  pushUndo();
  c.romanization = $("selCueRom").value;
});

$("selCueStart").addEventListener("change", () => {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return;
  pushUndo();
  c.start = Number(Math.max(0, Number($("selCueStart").value)).toFixed(3));
  if (c.end <= c.start) c.end = Number((c.start + 0.5).toFixed(3));
  renderCueTable();
  drawTimeline();
});

$("selCueEnd").addEventListener("change", () => {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return;
  pushUndo();
  c.end = Number(Math.max(c.start + 0.15, Number($("selCueEnd").value)).toFixed(3));
  renderCueTable();
  drawTimeline();
});

function nudgeSelected(field, dir) {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return toast("Select a cue first.");
  pushUndo();
  const step = state.settings.nudgeStep || 0.1;
  if (field === "start") {
    c.start = Number(Math.max(0, Math.min(c.end - 0.15, c.start + dir * step)).toFixed(3));
  } else {
    c.end = Number(Math.max(c.start + 0.15, c.end + dir * step).toFixed(3));
  }
  syncInspectorFromSelection();
  renderCueTable();
  drawTimeline();
}

$("btnInMinus").onclick = () => nudgeSelected("start", -1);
$("btnInPlus").onclick = () => nudgeSelected("start", 1);
$("btnOutMinus").onclick = () => nudgeSelected("end", -1);
$("btnOutPlus").onclick = () => nudgeSelected("end", 1);

function setSelectedInNow() {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return toast("Select a cue first.");
  pushUndo();
  c.start = Number((player.currentTime || 0).toFixed(3));
  if (c.end <= c.start + 0.15) c.end = Number((c.start + state.settings.defaultDur).toFixed(3));
  syncInspectorFromSelection();
  renderCueTable();
  drawTimeline();
}

function setSelectedOutNow() {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return toast("Select a cue first.");
  pushUndo();
  c.end = Number(Math.max(c.start + 0.15, player.currentTime || 0).toFixed(3));
  syncInspectorFromSelection();
  renderCueTable();
  drawTimeline();
}

$("btnSetInPlayhead").onclick = setSelectedInNow;
$("btnSetOutPlayhead").onclick = setSelectedOutNow;
$("btnSelPlay").onclick = () => {
  const c = state.cues[state.selectedCueIdx];
  if (!c) return;
  player.currentTime = c.start;
  player.play().catch(() => {});
};
$("btnSelSplit").onclick = () => {
  const idx = state.selectedCueIdx;
  const c = state.cues[idx];
  if (!c) return;
  pushUndo();
  const tNow = player.currentTime || 0;
  const splitAt = tNow > c.start + 0.2 && tNow < c.end - 0.2 ? Number(tNow.toFixed(3)) : Number(((c.start + c.end) / 2).toFixed(3));
  const words = c.text.split(/\s+/);
  const half = Math.max(1, Math.floor(words.length / 2));
  const left = words.slice(0, half).join(" ");
  const right = words.slice(half).join(" ") || left;
  const oldEnd = c.end;
  c.text = left;
  c.end = splitAt;
  c.words = [];
  state.cues.splice(idx + 1, 0, { index: idx + 2, start: splitAt, end: oldEnd, text: right, words: [] });
  renderCueTable();
  selectCue(idx + 1, false);
};
$("btnSelMerge").onclick = () => {
  const idx = state.selectedCueIdx;
  if (idx < 0 || idx + 1 >= state.cues.length) return;
  pushUndo();
  const c = state.cues[idx];
  const next = state.cues[idx + 1];
  c.end = next.end;
  c.text = `${c.text}\n${next.text}`.trim();
  c.words = [];
  state.cues.splice(idx + 1, 1);
  renderCueTable();
  selectCue(idx, false);
};
$("btnSelDelete").onclick = () => {
  const idx = state.selectedCueIdx;
  if (idx < 0) return;
  pushUndo();
  state.cues.splice(idx, 1);
  state.selectedCueIdx = Math.min(idx, state.cues.length - 1);
  renderCueTable();
  syncInspectorFromSelection();
  drawTimeline();
};

// --- QUICK LYRIC ADD & TAP-TO-SYNC STAMPING ---
function stampLyricAtPlayhead(text) {
  const clean = (text || "").trim() || "New lyric line";
  pushUndo();
  const t = Number((player.currentTime || 0).toFixed(3));
  const gap = state.settings.stampGap ?? 0.05;
  const dur = state.settings.defaultDur || 2.8;

  // Optionally auto-close any earlier cue still open at playhead
  if (state.settings.autoClosePrev) {
    for (let i = state.cues.length - 1; i >= 0; i--) {
      if (state.cues[i].start < t && state.cues[i].end > t - gap) {
        state.cues[i].end = Number(Math.max(state.cues[i].start + 0.2, t - gap).toFixed(3));
        break;
      }
    }
  }

  const newCue = { index: 0, start: t, end: Number((t + dur).toFixed(3)), text: clean, words: [] };
  state.cues.push(newCue);
  state.cues.sort((a, b) => a.start - b.start);
  const newIdx = state.cues.indexOf(newCue);
  renderCueTable();
  selectCue(newIdx, false);
  return newIdx;
}

$("quickLyricInput").addEventListener("input", () => {
  if (state.settings.pauseOnQuickType && !player.paused) player.pause();
});
$("quickLyricInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    const val = $("quickLyricInput").value.trim();
    if (!val) return;
    stampLyricAtPlayhead(val);
    $("quickLyricInput").value = "";
    toast(`Stamped lyric at ${formatReadout(player.currentTime || 0)}`);
  }
});
$("btnQuickStamp").onclick = () => {
  const val = $("quickLyricInput").value.trim();
  stampLyricAtPlayhead(val || "New lyric line");
  $("quickLyricInput").value = "";
};

function loadTapQueueFromText(raw) {
  state.tapQueue = String(raw || "")
    .split(/\r?\n/)
    .map((l) => l.replace(/\[\d+:\d+(?:\.\d+)?\]/g, "").trim())
    .filter((l) => l && !/^\[[a-z]{2,8}:.*\]$/i.test(l));
  state.tapIdx = 0;
  updateTapQueueUi();
}

function updateTapQueueUi() {
  const rem = Math.max(0, state.tapQueue.length - state.tapIdx);
  $("tapQueueBadge").textContent = `${rem} / ${state.tapQueue.length} remaining`;
  if (!state.tapQueue.length) {
    $("tapNextPreview").textContent = "Queue empty — paste lyrics above or click Pull Tab 2";
  } else if (state.tapIdx >= state.tapQueue.length) {
    $("tapNextPreview").textContent = "✓ All queued lyrics stamped! Click Reset #1 to restart.";
  } else {
    $("tapNextPreview").textContent = `Next [#${state.tapIdx + 1}]: ${state.tapQueue[state.tapIdx]}`;
  }
}

function stampNextQueuedLyric() {
  if (!state.tapQueue.length) {
    $("tapSyncDrawer").open = true;
    return toast("Load lyrics into the Tap-to-Sync queue first!");
  }
  if (state.tapIdx >= state.tapQueue.length) {
    return toast("All queued lyrics are already stamped!");
  }
  const line = state.tapQueue[state.tapIdx];
  stampLyricAtPlayhead(line);
  state.tapIdx += 1;
  updateTapQueueUi();
  toast(`Stamped #${state.tapIdx}: ${line.slice(0, 32)}`);
}

$("btnLoadTapQueue").onclick = () => {
  loadTapQueueFromText($("tapLyricsInput").value);
  toast(`Loaded ${state.tapQueue.length} lines into Tap-to-Sync queue.`);
};
$("btnPullTab2Lyrics").onclick = () => {
  const ref = $("referenceLyrics").value.trim();
  if (!ref) return toast("No lyrics in Tab 2 yet.");
  $("tapLyricsInput").value = ref;
  loadTapQueueFromText(ref);
  toast(`Pulled ${state.tapQueue.length} lines from Tab 2.`);
};
$("btnResetTapIdx").onclick = () => {
  state.tapIdx = 0;
  updateTapQueueUi();
};
$("btnTapStamp").onclick = stampNextQueuedLyric;

// --- GLOBAL KEYBOARD SHORTCUTS (PROPER SUBTITLE EDITOR FEEL!) ---
window.addEventListener("keydown", (e) => {
  if (!isEditorActive()) return;
  if ($("settingsModal").classList.contains("open")) {
    if (e.key === "Escape") closeSettingsModal();
    return;
  }
  const tag = (document.activeElement?.tagName || "").toUpperCase();
  const isTyping = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

  // Combos that work EVEN WHILE typing inside a lyric box
  if (e.ctrlKey && e.code === "Space") {
    e.preventDefault();
    togglePlayPause();
    return;
  }
  if (e.ctrlKey && e.key.toLowerCase() === "s") {
    e.preventDefault();
    $("btnSaveEdits").click();
    return;
  }
  if (e.ctrlKey && e.key.toLowerCase() === "z" && !isTyping) {
    e.preventDefault();
    $("btnUndo").click();
    return;
  }
  if (e.altKey && e.key === "ArrowLeft") {
    e.preventDefault();
    seekBy(-(e.shiftKey ? state.settings.seekFine : state.settings.seekNormal));
    return;
  }
  if (e.altKey && e.key === "ArrowRight") {
    e.preventDefault();
    seekBy(e.shiftKey ? state.settings.seekFine : state.settings.seekNormal);
    return;
  }
  if (e.altKey && e.key === "ArrowUp") {
    e.preventDefault();
    if (state.cues.length) selectCue(Math.max(0, state.selectedCueIdx - 1), true);
    return;
  }
  if (e.altKey && e.key === "ArrowDown") {
    e.preventDefault();
    if (state.cues.length) selectCue(Math.min(state.cues.length - 1, state.selectedCueIdx + 1), true);
    return;
  }
  if (e.ctrlKey && e.key.toLowerCase() === "i") {
    e.preventDefault();
    setSelectedInNow();
    return;
  }
  if (e.ctrlKey && e.key.toLowerCase() === "o") {
    e.preventDefault();
    setSelectedOutNow();
    return;
  }
  if (e.ctrlKey && e.key.toLowerCase() === "l") {
    e.preventDefault();
    $("btnLoopCue").click();
    return;
  }

  // Single-key shortcuts when not typing text
  if (isTyping) return;

  if (e.code === "Space") {
    e.preventDefault();
    togglePlayPause();
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    const step = e.ctrlKey ? state.settings.seekJump : e.shiftKey ? state.settings.seekFine : state.settings.seekNormal;
    seekBy(-step);
  } else if (e.key === "ArrowRight") {
    e.preventDefault();
    const step = e.ctrlKey ? state.settings.seekJump : e.shiftKey ? state.settings.seekFine : state.settings.seekNormal;
    seekBy(step);
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    if (state.cues.length) selectCue(Math.max(0, (state.selectedCueIdx < 0 ? 0 : state.selectedCueIdx - 1)), true);
  } else if (e.key === "ArrowDown") {
    e.preventDefault();
    if (state.cues.length) selectCue(Math.min(state.cues.length - 1, state.selectedCueIdx + 1), true);
  } else if (e.key.toLowerCase() === "i") {
    e.preventDefault();
    setSelectedInNow();
  } else if (e.key.toLowerCase() === "o") {
    e.preventDefault();
    setSelectedOutNow();
  } else if (e.key.toLowerCase() === "l") {
    e.preventDefault();
    $("btnLoopCue").click();
  } else if (e.key.toLowerCase() === "t") {
    e.preventDefault();
    stampNextQueuedLyric();
  } else if (e.key.toLowerCase() === "n") {
    e.preventDefault();
    stampLyricAtPlayhead("New lyric line");
    $("selCueText").focus();
    $("selCueText").select();
  }
});

// --- EDITOR SETTINGS MODAL ---
function applyEditorSettingsToUi() {
  const s = state.settings;
  $("subtitleOverlay").style.fontSize = `${s.overlaySize || 18}px`;
  $("chkAutoFollow").checked = !!s.autoFollow;
  $("btnInMinus").textContent = `-${s.nudgeStep}s`;
  $("btnInPlus").textContent = `+${s.nudgeStep}s`;
  $("btnOutMinus").textContent = `-${s.nudgeStep}s`;
  $("btnOutPlus").textContent = `+${s.nudgeStep}s`;
  const seekBtns = document.querySelectorAll("[data-seek]");
  if (seekBtns.length === 6) {
    seekBtns[0].dataset.seek = String(-s.seekJump); seekBtns[0].textContent = `« ${s.seekJump}s`;
    seekBtns[1].dataset.seek = String(-s.seekNormal); seekBtns[1].textContent = `‹ ${s.seekNormal}s`;
    seekBtns[2].dataset.seek = String(-s.seekFine); seekBtns[2].textContent = `-${s.seekFine}`;
    seekBtns[3].dataset.seek = String(s.seekFine); seekBtns[3].textContent = `+${s.seekFine}`;
    seekBtns[4].dataset.seek = String(s.seekNormal); seekBtns[4].textContent = `${s.seekNormal}s ›`;
    seekBtns[5].dataset.seek = String(s.seekJump); seekBtns[5].textContent = `${s.seekJump}s »`;
  }
  drawTimeline();
}

function openSettingsModal() {
  const s = state.settings;
  $("setSeekNormal").value = s.seekNormal;
  $("setSeekFine").value = s.seekFine;
  $("setSeekJump").value = s.seekJump;
  $("setNudgeStep").value = s.nudgeStep;
  $("setDefaultDur").value = s.defaultDur;
  $("setStampGap").value = s.stampGap;
  $("setOverlaySize").value = s.overlaySize;
  $("setDefaultZoom").value = s.defaultZoom;
  $("setShowWaveform").checked = !!s.showWaveform;
  $("setAutoFollow").checked = !!s.autoFollow;
  $("setAutoClosePrev").checked = !!s.autoClosePrev;
  $("setPauseOnQuickType").checked = !!s.pauseOnQuickType;
  $("settingsModal").classList.add("open");
}

function closeSettingsModal() {
  $("settingsModal").classList.remove("open");
}

$("btnEditorSettings").onclick = openSettingsModal;
$("btnTopSettings").onclick = openSettingsModal;
$("btnCloseSettings").onclick = closeSettingsModal;
$("settingsModal").addEventListener("click", (e) => {
  if (e.target === $("settingsModal")) closeSettingsModal();
});
$("btnOpenCloudTab").onclick = () => {
  closeSettingsModal();
  switchTab("storage");
};
$("btnResetSettings").onclick = () => {
  state.settings = { ...DEFAULT_EDITOR_SETTINGS };
  localStorage.setItem("subgen_editor_settings", JSON.stringify(state.settings));
  state.timelineZoom = state.settings.defaultZoom;
  openSettingsModal();
  applyEditorSettingsToUi();
  toast("Reset editor settings to defaults.");
};
$("btnSaveSettings").onclick = () => {
  state.settings = {
    seekNormal: Math.max(0.1, Number($("setSeekNormal").value) || 1.0),
    seekFine: Math.max(0.05, Number($("setSeekFine").value) || 0.25),
    seekJump: Math.max(1.0, Number($("setSeekJump").value) || 5.0),
    nudgeStep: Math.max(0.02, Number($("setNudgeStep").value) || 0.1),
    defaultDur: Math.max(0.5, Number($("setDefaultDur").value) || 2.8),
    stampGap: Math.max(0, Number($("setStampGap").value) || 0.05),
    overlaySize: Math.max(12, Math.min(34, Number($("setOverlaySize").value) || 18)),
    defaultZoom: Math.max(10, Math.min(200, Number($("setDefaultZoom").value) || 45)),
    showWaveform: $("setShowWaveform").checked,
    autoFollow: $("setAutoFollow").checked,
    autoClosePrev: $("setAutoClosePrev").checked,
    pauseOnQuickType: $("setPauseOnQuickType").checked,
  };
  state.timelineZoom = state.settings.defaultZoom;
  localStorage.setItem("subgen_editor_settings", JSON.stringify(state.settings));
  applyEditorSettingsToUi();
  closeSettingsModal();
  toast("Editor settings saved!");
};

function scrollTimelineToCue(idx) {
  if (!tlViewport || !state.cues.length) return;
  const i = Math.max(0, Math.min(state.cues.length - 1, idx));
  const c = state.cues[i];
  if (!c) return;
  const px = c.start * state.timelineZoom;
  tlViewport.scrollLeft = Math.max(0, px - 80);
  drawTimeline();
}

function renderCueTable() {
  $("cueCount").textContent = state.cues.length;
  if ($("tabCueBadge")) $("tabCueBadge").textContent = String(state.cues.length);
  const tbody = $("cueBody");
  tbody.innerHTML = "";
  const warnByCue = {};
  if (state.qa && state.qa.warnings) {
    state.qa.warnings.forEach((w) => {
      warnByCue[w.cue] = warnByCue[w.cue] || [];
      warnByCue[w.cue].push(`${w.type}: ${w.detail}`);
    });
  }

  state.cues.forEach((c, idx) => {
    c.index = idx + 1;
    const dur = Math.max(0.01, c.end - c.start);
    const cps = c.text.replace(/\n/g, " ").length / dur;
    const warns = warnByCue[c.index] || [];
    const tr = document.createElement("tr");
    if (warns.length) tr.classList.add("warn-cue");
    if (idx === state.selectedCueIdx) tr.classList.add("selected-cue");
    tr.innerHTML = `
      <td><strong>${c.index}</strong></td>
      <td><input class="time-in" type="number" step="0.05" value="${Number(c.start).toFixed(3)}" data-f="start" /></td>
      <td><input class="time-in" type="number" step="0.05" value="${Number(c.end).toFixed(3)}" data-f="end" /></td>
      <td>
        <div class="mono">${dur.toFixed(2)}s • ${cps.toFixed(1)} cps</div>
        ${warns.map((w) => `<div class="badge-warn">${escapeHtml(w)}</div>`).join("")}
      </td>
      <td><textarea class="cue-text" rows="2">${escapeHtml(c.text)}</textarea></td>
      <td><textarea class="cue-trans" rows="2" placeholder="Translation...">${escapeHtml(c.translation || "")}</textarea></td>
      <td>
        <div class="btn-group">
          <button class="btn small secondary" data-act="seek" title="Jump player here">▶</button>
          <button class="btn small ghost" data-act="setStart" title="Set start to current playhead">[In</button>
          <button class="btn small ghost" data-act="setEnd" title="Set end to current playhead">Out]</button>
          <button class="btn small ghost" data-act="split" title="Split cue in half">Split</button>
          <button class="btn small ghost" data-act="merge" title="Merge with next cue">Merge↓</button>
          <button class="btn small danger" data-act="del" title="Delete cue">✕</button>
        </div>
      </td>`;

    tr.addEventListener("click", () => selectCue(idx, false));
    tr.querySelector('[data-f="start"]').onchange = (e) => {
      pushUndo();
      c.start = Math.max(0, Number(e.target.value));
      renderCueTable();
      syncInspectorFromSelection();
      drawTimeline();
    };
    tr.querySelector('[data-f="end"]').onchange = (e) => {
      pushUndo();
      c.end = Math.max(c.start + 0.1, Number(e.target.value));
      renderCueTable();
      syncInspectorFromSelection();
      drawTimeline();
    };
    tr.querySelector(".cue-text").onchange = (e) => {
      pushUndo();
      c.text = e.target.value;
      c.words = [];
      syncInspectorFromSelection();
      drawTimeline();
    };
    tr.querySelector(".cue-trans").onchange = (e) => {
      pushUndo();
      c.translation = e.target.value;
      syncInspectorFromSelection();
      drawTimeline();
    };
    tr.querySelector('[data-act="seek"]').onclick = (e) => {
      e.stopPropagation();
      selectCue(idx, true);
      player.play().catch(() => {});
    };
    tr.querySelector('[data-act="setStart"]').onclick = (e) => {
      e.stopPropagation();
      pushUndo();
      c.start = Number((player.currentTime || 0).toFixed(3));
      if (c.end <= c.start) c.end = Number((c.start + state.settings.defaultDur).toFixed(3));
      renderCueTable();
      selectCue(idx, false);
    };
    tr.querySelector('[data-act="setEnd"]').onclick = (e) => {
      e.stopPropagation();
      pushUndo();
      c.end = Math.max(c.start + 0.1, Number((player.currentTime || 0).toFixed(3)));
      renderCueTable();
      selectCue(idx, false);
    };
    tr.querySelector('[data-act="split"]').onclick = (e) => {
      e.stopPropagation();
      selectCue(idx, false);
      $("btnSelSplit").click();
    };
    tr.querySelector('[data-act="merge"]').onclick = (e) => {
      e.stopPropagation();
      selectCue(idx, false);
      $("btnSelMerge").click();
    };
    tr.querySelector('[data-act="del"]').onclick = (e) => {
      e.stopPropagation();
      selectCue(idx, false);
      $("btnSelDelete").click();
    };
    tbody.appendChild(tr);
  });

  if (state.qa) {
    $("qaBanner").textContent = `QA Summary: ${state.cues.length} cues • ${state.qa.warning_count} warnings • ${state.qa.dropped_segments || 0} hallucinations auto-filtered.`;
  } else {
    $("qaBanner").textContent = `${state.cues.length} cues loaded. Click "Re-check QA" to inspect CPS/overlaps.`;
  }
  syncInspectorFromSelection();
  drawTimeline();
}

$("btnAddCueHere").onclick = () => {
  stampLyricAtPlayhead("New lyric line");
  $("selCueText").focus();
  $("selCueText").select();
};

$("btnUndo").onclick = () => {
  if (!state.undoStack.length) return toast("Nothing to undo.");
  state.cues = JSON.parse(state.undoStack.pop());
  state.selectedCueIdx = Math.min(state.selectedCueIdx, state.cues.length - 1);
  renderCueTable();
  toast("Undid last edit.");
};

document.querySelectorAll("[data-shift]").forEach((btn) => {
  btn.onclick = () => {
    const delta = Number(btn.dataset.shift);
    pushUndo();
    state.cues.forEach((c) => {
      c.start = Number(Math.max(0, c.start + delta).toFixed(3));
      c.end = Number(Math.max(c.start + 0.1, c.end + delta).toFixed(3));
    });
    renderCueTable();
    toast(`Shifted all cues by ${delta > 0 ? "+" : ""}${Math.round(delta * 1000)}ms`);
  };
});

$("btnFindReplace").onclick = () => {
  const f = $("findText").value;
  if (!f) return;
  const r = $("replaceText").value;
  pushUndo();
  let count = 0;
  state.cues.forEach((c) => {
    if (c.text.includes(f)) {
      c.text = c.text.split(f).join(r);
      c.words = [];
      count++;
    }
  });
  renderCueTable();
  toast(`Replaced in ${count} cues.`);
};

$("btnRunQa").onclick = async () => {
  const res = await api("/api/cues/qa", {
    method: "POST",
    body: JSON.stringify({ cues: state.cues, mode: state.mode }),
  });
  state.qa = res.qa;
  renderCueTable();
  toast(`QA check complete: ${res.qa.warning_count} warnings`);
};

$("btnSaveEdits").onclick = async () => {
  await api("/api/cues/save", {
    method: "POST",
    body: JSON.stringify({ job_id: state.jobId, cues: state.cues }),
  });
  toast("Saved edits to job cache.");
};

$("btnGoRelease").onclick = () => switchTab("release");

applyEditorSettingsToUi();

// TAB 3: AI TRANSLATION (GEMINI / OPENROUTER / OPENAI / OPENCODE)
$("btnTranslateAll").onclick = async () => {
  if (!state.cues.length) return toast("No cues loaded to translate.");
  const original = JSON.stringify(state.cues);
  const jobId = state.jobId;
  const provider = $("translateProvider").value;
  const targetLang = $("translateTarget").value;
  const style = $("translateStyle").value;
  const includeRom = $("chkRomanize").checked;
  const modelOverride = $("translateModelOverride").value.trim();
  $("translateStatus").textContent = `Translating ${state.cues.length} cues to ${targetLang} via ${provider}...`;
  try {
    $("btnTranslateAll").disabled = true;
    const progress = $("translateProgress");
    progress.hidden = false;
    progress.removeAttribute("value");
    const task = await api("/api/translate", {
      method: "POST",
      body: JSON.stringify({
        job_id: state.jobId,
        cues: state.cues,
        provider,
        target_lang: targetLang,
        async: true,
        source_lang: ["", "auto", "und"].includes($("metaLanguage").value.trim())
          ? $("language").value : $("metaLanguage").value.trim(),
        style,
        include_romanization: includeRom,
        title: $("metaTitle").value.trim(),
        artist: $("metaArtist").value.trim(),
        model_override: modelOverride,
      }),
    });
    state.translationId = task.id;
    $("btnCancelTranslate").disabled = false;
    let status;
    do {
      status = await api("/api/translate/status?id=" + encodeURIComponent(task.id));
      $("translateStatus").textContent = status.message;
      if (status.batches) {
        progress.max = status.batches;
        progress.value = status.status === "done" ? status.batches : status.batch - 1;
      }
      if (status.status === "cancelled") return;
      if (status.status === "error") throw new Error(status.message);
      if (status.status !== "done") await new Promise(resolve => setTimeout(resolve, 600));
    } while (status.status !== "done");
    if (jobId !== state.jobId || JSON.stringify(state.cues) !== original) {
      throw new Error("Cues changed during translation. Edits kept. Run again to translate them.");
    }
    const res = status.result;
    pushUndo();
    state.cues = res.cues;
    renderCueTable();
    if (jobId) {
      try {
        await api("/api/cues/save", {
          method: "POST",
          body: JSON.stringify({job_id: jobId, cues: res.cues}),
        });
      } catch (e) {
        $("translateStatus").textContent = "Translated in editor. Cache save failed. Use Save Edits to retry.";
        return;
      }
    }
    $("translateStatus").textContent = `✓ ${res.message}`;
    toast(res.message);
  } catch (e) {
    $("translateStatus").textContent = `✕ Translate failed: ${e.message}`;
    toast(e.message);
  } finally {
    state.translationId = "";
    $("btnTranslateAll").disabled = false;
    $("btnCancelTranslate").disabled = true;
    $("translateProgress").hidden = true;
  }
};

$("btnCancelTranslate").onclick = async () => {
  if (!state.translationId) return;
  try {
    await api("/api/translate/cancel", {
      method: "POST", body: JSON.stringify({id: state.translationId}),
    });
    $("btnCancelTranslate").disabled = true;
  } catch (e) {
    toast(e.message);
  }
};

$("btnSwapTrans").onclick = () => {
  if (!state.cues.length) return;
  pushUndo();
  state.cues.forEach((c) => {
    const orig = c.text || "";
    const tr = c.translation || "";
    if (tr) {
      c.text = tr;
      c.translation = orig;
      c.words = [];
    }
  });
  renderCueTable();
  toast("Swapped Original ↔ Translation across all cues.");
};

// TAB 3: LOCAL-FIRST ONLINE REINFORCEMENT
$("btnInspectGaps").onclick = async () => {
  if (!state.sourcePath && !state.jobId) return toast("Load a media file or cached job first.");
  $("reinforceStatus").textContent = "Scanning audio energy vs cues for skipped gaps & weak spots...";
  try {
    const res = await api("/api/reinforce/inspect", {
      method: "POST",
      body: JSON.stringify({
        job_id: state.jobId,
        source_path: state.sourcePath,
        cues: state.cues,
        qa: state.qa,
      }),
    });
    if (!res.count) {
      $("reinforceStatus").textContent = "✓ No skipped active-audio gaps or low-confidence windows detected!";
    } else {
      const list = res.windows.map((w) => `[${w.start.toFixed(1)}s–${w.end.toFixed(1)}s: ${w.reason}]`).join("  ");
      $("reinforceStatus").textContent = `Found ${res.count} repair window(s): ${list}`;
    }
  } catch (e) {
    $("reinforceStatus").textContent = `Error: ${e.message}`;
  }
};

$("btnReinforceAudio").onclick = async () => {
  const provider = $("reinforceProvider").value;
  if (!["gemini", "groq", "remote_gpu"].includes(provider)) return toast("Select Gemini, Groq, or Remote GPU for audio repair.");
  if (!state.sourcePath && !state.jobId) return toast("Load a media file or cached job first.");
  $("reinforceStatus").textContent = `Repairing skipped gaps & weak clips via ${provider}...`;
  try {
    const res = await api("/api/reinforce/audio", {
      method: "POST",
      body: JSON.stringify({
        job_id: state.jobId,
        source_path: state.sourcePath,
        cues: state.cues,
        qa: state.qa,
        provider,
        model_size: $("modelSize").value,
        mode: state.mode,
        language: $("language").value,
        reference_lyrics: $("referenceLyrics").value || "",
      }),
    });
    if (res.repaired_windows > 0) {
      pushUndo();
      state.cues = res.cues;
      renderCueTable();
    }
    $("reinforceStatus").textContent = res.message;
    toast(res.message);
  } catch (e) {
    $("reinforceStatus").textContent = `Repair failed: ${e.message}`;
    toast(e.message);
  }
};

$("btnReinforceText").onclick = async () => {
  let provider = $("reinforceProvider").value;
  if (!["gemini", "openrouter", "openai", "opencode"].includes(provider)) provider = "gemini";
  if (!state.cues.length) return toast("No cues to polish.");
  $("reinforceStatus").textContent = `Polishing subtitle text via ${provider} (preserving timestamps)...`;
  try {
    const res = await api("/api/reinforce/text", {
      method: "POST",
      body: JSON.stringify({
        cues: state.cues,
        provider,
        reference_lyrics: $("referenceLyrics").value || "",
        title: $("metaTitle").value.trim(),
        artist: $("metaArtist").value.trim(),
        language: $("metaLanguage").value.trim(),
      }),
    });
    pushUndo();
    state.cues = res.cues;
    renderCueTable();
    $("reinforceStatus").textContent = res.message;
    toast(res.message);
  } catch (e) {
    $("reinforceStatus").textContent = `Polish failed: ${e.message}`;
    toast(e.message);
  }
};

// TAB 4: EXPORT RELEASE
$("btnExportRelease").onclick = async () => {
  if (!state.cues.length) return toast("No cues to export.");
  const formats = Array.from(document.querySelectorAll(".fmt-cb:checked")).map((c) => c.value);
  if (!formats.length) return toast("Select at least one output format.");
  const metadata = {
    title: $("metaTitle").value.trim(),
    artist: $("metaArtist").value.trim(),
    album: $("metaAlbum").value.trim(),
    language: $("metaLanguage").value.trim() || "und",
    year: $("metaYear").value.trim(),
    author: $("metaAuthor").value.trim(),
    translator: $("metaTranslator").value.trim(),
    version: $("metaVersion").value.trim() || "1.0",
    license: $("metaLicense").value.trim(),
    comment: $("metaComment").value.trim(),
    export_track: $("exportTrack").value || "original",
    font_name: $("styleFont").value.trim() || "Segoe UI",
    font_size: Number($("styleSize").value) || 56,
    primary_color: $("stylePrimary").value,
    secondary_color: $("styleSecondary").value,
    translation_color: $("styleTransColor").value || "#ffd866",
    outline_color: $("styleOutline").value,
    alignment: Number($("styleAlignment").value) || 2,
    karaoke: $("styleKaraoke").checked,
  };
  try {
    $("exportResult").textContent = "Exporting...";
    const res = await api("/api/export", {
      method: "POST",
      body: JSON.stringify({
        job_id: state.jobId,
        source_path: state.sourcePath,
        mode: state.mode,
        cues: state.cues,
        metadata,
        formats,
        out_dir: $("exportDir").value.trim(),
        stem: $("exportStem").value.trim(),
        mux_container: $("muxContainer").value,
      }),
    });
    $("exportResult").textContent = "Exported files:\n" + res.outputs.map((p) => `✓ ${p}`).join("\n");
    toast(`Exported ${res.outputs.length} file(s)!`);
  } catch (e) {
    $("exportResult").textContent = `Error: ${e.message}`;
    toast(e.message);
  }
};

// TAB 5: STORAGE, INSTALLER & GUIDE
function renderStorageData(st, jobs, backends) {
  const sc = $("storageCards");
  sc.innerHTML = "";
  const items = [
    ["Portable Venv", st.sizes_human.venv, st.paths.venv],
    ["AI Models (Whisper/Demucs)", st.sizes_human.models, st.paths.models],
    ["Stage Cache", st.sizes_human.cache, st.paths.cache],
    ["Portable Tools Drop-in", st.sizes_human.tools, st.paths.tools],
    ["Pip Cache", st.sizes_human.pip_cache, st.paths.pip_cache],
    ["Total Disposable _runtime", st.total_runtime_human, st.runtime_dir],
  ];
  items.forEach(([label, size, p]) => {
    const d = document.createElement("div");
    d.className = "storage-box";
    d.innerHTML = `<strong>${label}: ${size}</strong><code>${escapeHtml(p)}</code>`;
    sc.appendChild(d);
  });

  const ml = $("modelsList");
  ml.innerHTML = "";
  if (!st.models || !st.models.length) {
    ml.innerHTML = '<div class="muted">No AI models downloaded yet. They will automatically save inside _runtime/models/ on first run.</div>';
  } else {
    st.models.forEach((m) => {
      const d = document.createElement("div");
      d.className = "job-item";
      d.innerHTML = `<div><strong>${escapeHtml(m.name)}</strong><div class="meta">${escapeHtml(m.engine)} • ${m.size_human}</div></div>`;
      ml.appendChild(d);
    });
  }

  if (backends) {
    const bb = $("backendBadges");
    bb.innerHTML = "";
    Object.entries(backends).forEach(([k, ok]) => {
      const span = document.createElement("span");
      span.className = `chip ${ok ? "ok" : "miss"}`;
      span.textContent = `${ok ? "✓" : "○"} ${k}`;
      bb.appendChild(span);
    });
  }
  if (jobs) renderCachedJobs(jobs);
}

function renderSecretsUi(sec) {
  if (!sec) return;
  $("geminiMask").textContent = sec.gemini_configured ? `(saved: ${sec.gemini_masked})` : "(not set)";
  $("secGeminiModel").value = sec.gemini_model || "gemini-2.5-flash";
  $("openrouterMask").textContent = sec.openrouter_configured ? `(saved: ${sec.openrouter_masked})` : "(not set)";
  $("secOpenrouterModel").value = sec.openrouter_model || "google/gemini-2.0-flash-001";
  $("groqMask").textContent = sec.groq_configured ? `(saved: ${sec.groq_masked})` : "(not set)";
  $("secGroqModel").value = sec.groq_model || "whisper-large-v3-turbo";
  $("openaiMask").textContent = sec.openai_configured ? `(saved: ${sec.openai_masked})` : "(not set)";
  $("secOpenaiUrl").value = sec.openai_base_url || "https://api.openai.com/v1";
  $("secOpenaiModel").value = sec.openai_model || "gpt-4o-mini";
  $("secOpencodeModel").value = sec.opencode_model || "";
  if (sec.default_translate_provider) $("secDefaultTranslate").value = sec.default_translate_provider;
  $("secRemoteUrl").value = sec.remote_gpu_url || "";
  $("remoteMask").textContent = sec.remote_gpu_token_masked ? `(saved: ${sec.remote_gpu_token_masked})` : "(none)";
}

async function refreshStorage() {
  const [st, status] = await Promise.all([api("/api/storage"), api("/api/status")]);
  renderStorageData(st.storage, st.cached_jobs, status.hardware.installed_backends);
  renderSecretsUi(st.secrets);
  annotateBackendDropdown(status.hardware.installed_backends, st.secrets);
}

$("btnSaveSecrets").onclick = async () => {
  const payload = {
    gemini_api_key: $("secGeminiKey").value.trim() || "__KEEP__",
    gemini_model: $("secGeminiModel").value.trim(),
    openrouter_api_key: $("secOpenrouterKey").value.trim() || "__KEEP__",
    openrouter_model: $("secOpenrouterModel").value.trim(),
    groq_api_key: $("secGroqKey").value.trim() || "__KEEP__",
    groq_model: $("secGroqModel").value.trim(),
    openai_api_key: $("secOpenaiKey").value.trim() || "__KEEP__",
    openai_base_url: $("secOpenaiUrl").value.trim(),
    openai_model: $("secOpenaiModel").value.trim(),
    opencode_model: $("secOpencodeModel").value.trim(),
    default_translate_provider: $("secDefaultTranslate").value,
    remote_gpu_url: $("secRemoteUrl").value.trim(),
    remote_gpu_token: $("secRemoteToken").value.trim() || "__KEEP__",
  };
  try {
    const res = await api("/api/secrets", { method: "POST", body: JSON.stringify(payload) });
    $("secGeminiKey").value = "";
    $("secOpenrouterKey").value = "";
    $("secGroqKey").value = "";
    $("secOpenaiKey").value = "";
    $("secRemoteToken").value = "";
    renderSecretsUi(res);
    refreshStatus();
    toast("Saved portable settings to _runtime/secrets.json!");
  } catch (e) {
    toast(e.message);
  }
};

$("btnTestTranslator").onclick = async () => {
  const provider = $("secDefaultTranslate").value;
  const status = $("translatorTestStatus");
  $("btnTestTranslator").disabled = true;
  status.textContent = "Checking " + provider + " with one Japanese sentence…";
  try {
    const {sample} = await api("/api/translate/test", {
      method: "POST", body: JSON.stringify({provider}),
    });
    status.textContent = [provider, sample.text, sample.romanization, sample.translation].join(" • ");
  } catch (e) {
    status.textContent = "Test failed: " + e.message;
  } finally {
    $("btnTestTranslator").disabled = false;
  }
};

$("btnTestRemoteGpu").onclick = async () => {
  $("remoteGpuStatus").textContent = "Testing Remote GPU Worker...";
  try {
    const res = await api("/api/remote-gpu/test", {
      method: "POST",
      body: JSON.stringify({
        remote_gpu_url: $("secRemoteUrl").value.trim(),
        remote_gpu_token: $("secRemoteToken").value.trim() || "__KEEP__",
      }),
    });
    const w = res.worker || {};
    const g = w.gpu || {};
    const eng = Object.entries(w.engines || {}).filter(([, v]) => v).map(([k]) => k).join(", ");
    const notes = [];
    if (!g.cuda) notes.push("CPU only. Enable a GPU runtime for CUDA.");
    if (!w.engines?.faster_whisper) notes.push("Install faster-whisper on the worker.");
    if (!w.sparse_vad_retry || !w.vocal_chunking) notes.push("Restart with the new notebook for sparse VAD retry and chunking.");
    $("remoteGpuStatus").textContent = [`Worker ${w.version || ""}`, g.name || "Unknown",
      g.vram_gb == null ? "VRAM unknown" : `${g.vram_gb} GB VRAM`, eng, ...notes].join(" • ");
    toast(notes.length ? "Worker connected with warnings" : "Remote GPU Worker connected!");
  } catch (e) {
    $("remoteGpuStatus").textContent = `✕ ${e.message}`;
    toast("Remote GPU check failed");
  }
};

async function cleanCacheAction(action, jobId = null, audioOnly = false) {
  try {
    const res = await api("/api/cache/clean", {
      method: "POST",
      body: JSON.stringify({ action, job_id: jobId, audio_only: audioOnly }),
    });
    const freed = res.cleaned.freed_human || "0 B";
    $("cleanStatus").textContent = `Cleaned (${action}) — freed ${freed}.`;
    renderStorageData(res.storage, res.cached_jobs, null);
    toast(`Freed ${freed}`);
  } catch (e) {
    toast(e.message);
  }
}

$("btnRefreshStorage").onclick = refreshStorage;
$("btnCleanAudio").onclick = () => cleanCacheAction("audio_only");
$("btnCleanAllCache").onclick = () => {
  if (confirm("Delete all cached WAVs, vocals, and transcripts?")) cleanCacheAction("all_cache");
};
$("btnCleanModels").onclick = () => {
  if (confirm("Delete all downloaded Whisper/Demucs models in _runtime/models?")) cleanCacheAction("models");
};

document.querySelectorAll("[data-install]").forEach((btn) => {
  btn.onclick = async () => {
    try {
      await api("/api/install-backend", {
        method: "POST",
        body: JSON.stringify({ extra: btn.dataset.install }),
      });
      toast(`Installing ${btn.dataset.install} into portable venv...`);
      if (state.installTimer) clearInterval(state.installTimer);
      state.installTimer = setInterval(async () => {
        const st = await api("/api/install-status");
        $("installLogs").textContent = (st.logs || []).join("\n");
        $("installLogs").scrollTop = $("installLogs").scrollHeight;
        if (!st.running) {
          clearInterval(state.installTimer);
          state.installTimer = null;
          refreshStatus();
          toast(st.returncode === 0 ? `Installed ${st.target}!` : `Install failed (code ${st.returncode})`);
        }
      }, 1000);
    } catch (e) {
      toast(e.message);
    }
  };
});

async function loadGuide(doc = "cloud") {
  try {
    const data = await api(`/api/guide?doc=${encodeURIComponent(doc)}`);
    $("guideContent").textContent = data.markdown;
  } catch (_) {}
}

$("btnDocCloud").onclick = () => loadGuide("cloud");
$("btnDocMain").onclick = () => loadGuide("guide");

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

refreshStatus();
loadGuide();
