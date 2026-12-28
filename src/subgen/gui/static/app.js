const state = {
  jobId: "",
  sourcePath: "",
  mode: "speech",
  cues: [],
  undoStack: [],
  qa: null,
  selectedLyric: null,
  pollTimer: null,
  installTimer: null,
};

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

function switchTab(name) {
  document.querySelectorAll(".step").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "storage") refreshStorage();
  if (name === "editor") renderCueTable();
}

document.querySelectorAll(".step").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

function pushUndo() {
  state.undoStack.push(JSON.stringify(state.cues));
  if (state.undoStack.length > 30) state.undoStack.shift();
}

function setSourceMedia(filePath) {
  state.sourcePath = filePath;
  $("inputPath").value = filePath;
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
  });
});

async function refreshStatus() {
  try {
    const data = await api("/api/status");
    const hw = data.hardware;
    const gpuTxt = hw.has_cuda ? "CUDA GPU" : `CPU (${hw.cpu_count} threads, int8)`;
    const asrOk = hw.installed_backends.faster_whisper ? "ASR Ready" : "ASR Not Installed";
    $("hwBadge").textContent = `${gpuTxt} • FFmpeg ${hw.ffmpeg_path ? "OK" : "Missing"} • ${asrOk}`;
    if (!$("exportDir").value) $("exportDir").value = data.default_output_dir;

    const nm = $("nearbyMedia");
    nm.innerHTML = "";
    data.nearby_media.forEach((m) => {
      const btn = document.createElement("button");
      btn.className = "chip";
      btn.textContent = `${m.name} (${m.size_mb} MB)`;
      btn.onclick = () => {
        setSourceMedia(m.path);
        toast(`Selected ${m.name}`);
      };
      nm.appendChild(btn);
    });

    renderCachedJobs(data.cached_jobs);
    renderStorageData(hw.storage, data.cached_jobs, hw.installed_backends);
    if (data.secrets) {
      renderSecretsUi(data.secrets);
      annotateBackendDropdown(hw.installed_backends, data.secrets);
    }
  } catch (e) {
    $("hwBadge").textContent = "Server error";
  }
}

function annotateBackendDropdown(backends, sec) {
  const sel = $("asrBackend");
  if (!sel) return;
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

async function loadCachedJob(jobId) {
  try {
    const data = await api(`/api/job/load?job_id=${encodeURIComponent(jobId)}`);
    state.jobId = jobId;
    state.cues = data.cues || [];
    state.qa = data.qa || null;
    if (data.media_info && data.media_info.path) {
      setSourceMedia(data.media_info.path);
    }
    renderCueTable();
    switchTab("editor");
    toast(`Loaded ${state.cues.length} cues from job ${jobId}`);
  } catch (e) {
    toast(`Load failed: ${e.message}`);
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
          state.jobId = st.result.job_id;
          state.cues = st.result.cues || [];
          state.qa = st.result.qa || null;
          if (st.result.language) $("metaLanguage").value = st.result.language;
          renderCueTable();
          refreshStatus();
          toast(`Done! ${state.cues.length} cues ready in Manual Editor.`);
        }
      }
    } catch (_) {}
  }, 800);
}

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

// TAB 3: MANUAL EDITOR & PLAYER
const player = $("mediaPlayer");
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

player.addEventListener("timeupdate", () => {
  const t = player.currentTime || 0;
  $("playheadReadout").textContent = formatReadout(t);
  let activeIdx = -1;
  for (let i = 0; i < state.cues.length; i++) {
    if (t >= state.cues[i].start && t <= state.cues[i].end) {
      activeIdx = i;
      break;
    }
  }
  $("subtitleOverlay").textContent = activeIdx >= 0 ? state.cues[activeIdx].text : "";
  document.querySelectorAll("#cueBody tr").forEach((tr, idx) => {
    tr.classList.toggle("active-cue", idx === activeIdx);
  });
});

function formatReadout(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const ms = Math.floor((sec - Math.floor(sec)) * 1000);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

function renderCueTable() {
  $("cueCount").textContent = state.cues.length;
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
    tr.innerHTML = `
      <td><strong>${c.index}</strong></td>
      <td><input class="time-in" type="number" step="0.05" value="${Number(c.start).toFixed(3)}" data-f="start" /></td>
      <td><input class="time-in" type="number" step="0.05" value="${Number(c.end).toFixed(3)}" data-f="end" /></td>
      <td>
        <div class="mono">${dur.toFixed(2)}s • ${cps.toFixed(1)} cps</div>
        ${warns.map((w) => `<div class="badge-warn">${escapeHtml(w)}</div>`).join("")}
      </td>
      <td><textarea class="cue-text" rows="2">${escapeHtml(c.text)}</textarea></td>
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

    tr.querySelector('[data-f="start"]').onchange = (e) => {
      pushUndo();
      c.start = Math.max(0, Number(e.target.value));
      renderCueTable();
    };
    tr.querySelector('[data-f="end"]').onchange = (e) => {
      pushUndo();
      c.end = Math.max(c.start + 0.1, Number(e.target.value));
      renderCueTable();
    };
    tr.querySelector(".cue-text").onchange = (e) => {
      pushUndo();
      c.text = e.target.value;
      c.words = [];
    };
    tr.querySelector('[data-act="seek"]').onclick = () => {
      player.currentTime = c.start;
      player.play().catch(() => {});
    };
    tr.querySelector('[data-act="setStart"]').onclick = () => {
      pushUndo();
      c.start = Number(player.currentTime.toFixed(3));
      if (c.end <= c.start) c.end = Number((c.start + 1.0).toFixed(3));
      renderCueTable();
    };
    tr.querySelector('[data-act="setEnd"]').onclick = () => {
      pushUndo();
      c.end = Math.max(c.start + 0.1, Number(player.currentTime.toFixed(3)));
      renderCueTable();
    };
    tr.querySelector('[data-act="split"]').onclick = () => {
      pushUndo();
      const mid = Number(((c.start + c.end) / 2).toFixed(3));
      const words = c.text.split(/\s+/);
      const half = Math.max(1, Math.floor(words.length / 2));
      const left = words.slice(0, half).join(" ");
      const right = words.slice(half).join(" ") || left;
      c.text = left;
      const oldEnd = c.end;
      c.end = mid;
      c.words = [];
      state.cues.splice(idx + 1, 0, { index: idx + 2, start: mid, end: oldEnd, text: right, words: [] });
      renderCueTable();
    };
    tr.querySelector('[data-act="merge"]').onclick = () => {
      if (idx + 1 >= state.cues.length) return;
      pushUndo();
      const next = state.cues[idx + 1];
      c.end = next.end;
      c.text = `${c.text}\n${next.text}`.trim();
      c.words = [];
      state.cues.splice(idx + 1, 1);
      renderCueTable();
    };
    tr.querySelector('[data-act="del"]').onclick = () => {
      pushUndo();
      state.cues.splice(idx, 1);
      renderCueTable();
    };
    tbody.appendChild(tr);
  });

  if (state.qa) {
    $("qaBanner").textContent = `QA Summary: ${state.cues.length} cues • ${state.qa.warning_count} warnings • ${state.qa.dropped_segments || 0} hallucinations auto-filtered.`;
  } else {
    $("qaBanner").textContent = `${state.cues.length} cues loaded. Click "Re-check QA" to inspect CPS/overlaps.`;
  }
}

$("btnAddCueHere").onclick = () => {
  pushUndo();
  const t = Number((player.currentTime || 0).toFixed(3));
  state.cues.push({ index: state.cues.length + 1, start: t, end: Number((t + 2.5).toFixed(3)), text: "New subtitle line", words: [] });
  state.cues.sort((a, b) => a.start - b.start);
  renderCueTable();
};

$("btnUndo").onclick = () => {
  if (!state.undoStack.length) return toast("Nothing to undo.");
  state.cues = JSON.parse(state.undoStack.pop());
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
  if (provider === "openai") return toast("Select Gemini, Groq, or Remote GPU for audio repair.");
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
  if (provider !== "gemini" && provider !== "openai") provider = "gemini";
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
    font_name: $("styleFont").value.trim() || "Arial",
    font_size: Number($("styleSize").value) || 58,
    primary_color: $("stylePrimary").value,
    secondary_color: $("styleSecondary").value,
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
  $("groqMask").textContent = sec.groq_configured ? `(saved: ${sec.groq_masked})` : "(not set)";
  $("secGroqModel").value = sec.groq_model || "whisper-large-v3-turbo";
  $("openaiMask").textContent = sec.openai_configured ? `(saved: ${sec.openai_masked})` : "(not set)";
  $("secOpenaiUrl").value = sec.openai_base_url || "https://api.openai.com/v1";
  $("secOpenaiModel").value = sec.openai_model || "gpt-4o-mini";
  $("secRemoteUrl").value = sec.remote_gpu_url || "";
  $("remoteMask").textContent = sec.remote_gpu_token_masked ? `(saved: ${sec.remote_gpu_token_masked})` : "(none)";
}

async function refreshStorage() {
  const [st, status] = await Promise.all([api("/api/storage"), api("/api/status")]);
  renderStorageData(st.storage, st.cached_jobs, status.hardware.installed_backends);
  renderSecretsUi(st.secrets);
}

$("btnSaveSecrets").onclick = async () => {
  const payload = {
    gemini_api_key: $("secGeminiKey").value.trim() || "__KEEP__",
    gemini_model: $("secGeminiModel").value.trim(),
    groq_api_key: $("secGroqKey").value.trim() || "__KEEP__",
    groq_model: $("secGroqModel").value.trim(),
    openai_api_key: $("secOpenaiKey").value.trim() || "__KEEP__",
    openai_base_url: $("secOpenaiUrl").value.trim(),
    openai_model: $("secOpenaiModel").value.trim(),
    remote_gpu_url: $("secRemoteUrl").value.trim(),
    remote_gpu_token: $("secRemoteToken").value.trim() || "__KEEP__",
  };
  try {
    const res = await api("/api/secrets", { method: "POST", body: JSON.stringify(payload) });
    $("secGeminiKey").value = "";
    $("secGroqKey").value = "";
    $("secOpenaiKey").value = "";
    $("secRemoteToken").value = "";
    renderSecretsUi(res);
    toast("Saved portable settings to _runtime/secrets.json!");
  } catch (e) {
    toast(e.message);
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
    $("remoteGpuStatus").textContent = `✓ Connected! GPU: ${g.name || "Unknown"} (${g.vram_gb || 0} GB VRAM) • Engines: ${eng}`;
    toast("Remote GPU Worker connected!");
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
