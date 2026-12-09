async function apiFetch(url, options = {}) {
  const isForm = options.body instanceof FormData;
  const res = await fetch(url, {
    ...options,
    headers: {
      ...(isForm ? {} : { "Content-Type": "application/json" }),
      ...(options.headers || {}),
    },
  });
  if (res.status === 401) {
    showLogin();
    throw new Error("Unauthorized");
  }
  return res;
}

function showLogin() {
  document.getElementById("loginCard").classList.remove("hidden");
  document.getElementById("dashboardContent").classList.add("hidden");
  document.getElementById("logoutBtn").classList.add("hidden");
}

function showDashboard() {
  document.getElementById("loginCard").classList.add("hidden");
  document.getElementById("dashboardContent").classList.remove("hidden");
  document.getElementById("logoutBtn").classList.remove("hidden");
}

async function login() {
  const username = document.getElementById("loginUser").value.trim();
  const password = document.getElementById("loginPass").value;
  const errEl = document.getElementById("loginError");
  errEl.textContent = "";
  const res = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    errEl.textContent = "Invalid username or password.";
    return;
  }
  showDashboard();
  await refreshAll();
}

async function logout() {
  await fetch("/api/auth/logout", { method: "POST" });
  showLogin();
}

async function loadHealth() {
  const res = await fetch("/health");
  const data = await res.json();
  const badge = document.getElementById("healthBadge");
  badge.textContent = `System: ${data.status.toUpperCase()} (${data.rss_mb} MB)`;
  badge.className = `badge ${data.status === "ok" ? "badge-ok" : "badge-warn"}`;

  const grid = document.getElementById("healthGrid");
  grid.innerHTML = `
    <div class="stat-box"><div class="stat-label">Database</div><div class="stat-val">${data.db}</div></div>
    <div class="stat-box"><div class="stat-label">FFmpeg</div><div class="stat-val">${data.ffmpeg}</div></div>
    <div class="stat-box"><div class="stat-label">Noto Sans Myanmar</div><div class="stat-val">${data.noto_sans_myanmar}</div></div>
    <div class="stat-box"><div class="stat-label">RAM (RSS / Limit)</div><div class="stat-val">${data.rss_mb} / ${data.max_ram_mb} MB</div></div>
    <div class="stat-box"><div class="stat-label">myvoice TTS</div><div class="stat-val">${data.myvoice_configured ? "Configured" : "Not Set"}</div></div>
    <div class="stat-box"><div class="stat-label">AI Failover Chain</div><div class="stat-val">${data.ai_providers.join(" → ")}</div></div>
  `;
}

async function uploadSourceVideo() {
  const fileInput = document.getElementById("uploadFile");
  const title = document.getElementById("uploadTitle").value.trim();
  const category = document.getElementById("uploadCategory").value;
  const origin_country = document.getElementById("uploadCountry").value.trim() || "JP";
  const synopsis = document.getElementById("uploadSynopsis").value.trim();
  const statusEl = document.getElementById("uploadStatus");

  if (!fileInput.files.length || !title || !synopsis) {
    statusEl.textContent = "Select a real video file and enter title + synopsis.";
    return;
  }

  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("title", title);
  fd.append("category", category);
  fd.append("origin_country", origin_country);
  fd.append("synopsis", synopsis);

  statusEl.textContent = "Uploading & validating video stream via ffprobe...";
  const res = await apiFetch("/api/media/upload", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) {
    statusEl.textContent = `Upload rejected: ${data.detail || res.status}`;
    return;
  }
  statusEl.textContent = `Verified #${data.media_id}: ${data.width}x${data.height} (${data.video_codec}, ${data.duration_sec}s, SHA256:${data.sha256_hash.slice(0, 10)}).`;
  await refreshAll();
}

async function loadMedia() {
  const res = await apiFetch("/api/media");
  const data = await res.json();
  const container = document.getElementById("mediaList");
  if (!data.items.length) {
    container.innerHTML = `<p class="muted">No media indexed yet. Upload a video or scan live feeds.</p>`;
    return;
  }
  container.innerHTML = data.items.map(item => `
    <div class="item-row">
      <div style="flex:1; min-width:220px;">
        <strong>${item.title}</strong>
        <div class="item-meta">
          ${item.category} • ${item.media_format} • ${item.origin_country} •
          ${item.width ? `${item.width}x${item.height} ${item.video_codec} • ` : ""}
          ${item.duration_sec}s • SHA256:${item.sha256_hash.slice(0, 10)}
        </div>
        ${item.source_video_path ? `<video controls preload="metadata" style="width:100%;max-width:280px;margin-top:6px;border-radius:6px;" src="/api/media/${item.id}/video"></video>` : ""}
      </div>
      <button class="btn btn-primary" onclick="runMediaJob(${item.id})">Enqueue Recap</button>
    </div>
  `).join("");
}

async function loadJobs() {
  const res = await apiFetch("/api/jobs");
  const data = await res.json();
  const container = document.getElementById("jobsList");
  if (!data.jobs.length) {
    container.innerHTML = `<p class="muted">No recap jobs yet.</p>`;
    return;
  }
  container.innerHTML = data.jobs.map(job => {
    const cls = job.status === "COMPLETED" ? "badge-ok" : (job.status === "FAILED" || job.status === "CANCELLED" ? "badge-fail" : "badge-warn");
    const speechLabel = job.is_real_burmese_speech ? "Real Burmese Speech" : (job.tts_engine_used || "pending");
    let provSummary = "";
    try {
      const prov = JSON.parse(job.clip_provenance_json || "[]");
      if (prov.length) {
        provSummary = "Clips: " + prov.map(p => `[${p.source_start_sec}s-${p.source_end_sec}s]`).join(" ");
      }
    } catch {}
    return `
      <div class="item-row">
        <div style="flex:1; min-width:260px;">
          <strong>${job.title}</strong> <span class="badge ${cls}">${job.status}</span>
          <div class="item-meta">
            ${job.id} (${job.aspect_ratio || "16:9"}) • AI: ${job.ai_provider_used || "-"} • Speech: ${speechLabel} •
            LUFS: ${job.lufs_integrated != null ? job.lufs_integrated.toFixed(1) : "-"} •
            Chunks: ${job.completed_chunks}/${job.total_chunks} • RAM: ${job.peak_ram_mb || 0} MB
          </div>
          ${job.source_search_status ? `<div class="item-meta">Source: ${job.source_search_status}</div>` : ""}
          ${provSummary ? `<div class="item-meta">${provSummary}</div>` : ""}
          ${job.error_message ? `<div class="error-text">${job.error_message}</div>` : ""}
          ${job.video_path ? `<video controls preload="metadata" style="width:100%;max-width:340px;margin-top:8px;border-radius:6px;" src="/api/jobs/${job.id}/artifact/video"></video>` : ""}
        </div>
        <div class="item-actions">
          ${job.video_path ? `<a class="btn btn-primary" href="/api/jobs/${job.id}/artifact/video" target="_blank">720p MP4</a>` : ""}
          ${job.audio_path ? `<a class="btn btn-secondary" href="/api/jobs/${job.id}/artifact/audio" target="_blank">MP3</a>` : ""}
          ${job.srt_path ? `<a class="btn btn-secondary" href="/api/jobs/${job.id}/artifact/srt" target="_blank">SRT</a>` : ""}
          ${job.status === "FAILED" || job.status === "RETRYING_SOURCE" ? `<button class="btn btn-secondary" onclick="retryJob('${job.id}')">Retry Now</button>` : ""}
          ${job.status !== "COMPLETED" && job.status !== "CANCELLED" ? `<button class="btn btn-ghost" onclick="cancelJob('${job.id}')">Cancel</button>` : ""}
        </div>
      </div>
    `;
  }).join("");
}

async function loadLogs() {
  const res = await apiFetch("/api/logs?limit=40");
  const data = await res.json();
  const box = document.getElementById("logsBox");
  box.textContent = data.logs.map(l => `[${l.timestamp}] ${l.level} ${l.logger}: ${l.message}`).join("\n") || "No logs yet.";
}

async function runRadar() {
  const res = await apiFetch("/api/radar/scan", { method: "POST" });
  const data = await res.json();
  const sum = document.getElementById("radarSummary");
  sum.classList.remove("hidden");
  if (data.status === "feed_unavailable") {
    sum.textContent = `Live metadata feeds unavailable (${Object.keys(data.feed_errors || {}).join(", ")}).`;
  } else {
    sum.textContent = `Sources [${(data.sources_used || []).join(", ")}]: Scanned ${data.scanned} → Accepted ${data.accepted_count}, Rejected ${data.rejected_count}.`;
  }
  await refreshAll();
}

async function runMediaJob(mediaId) {
  const aspect_ratio = document.getElementById("jobAspectRatio").value;
  const res = await apiFetch("/api/jobs", {
    method: "POST",
    body: JSON.stringify({ media_id: mediaId, aspect_ratio }),
  });
  if (!res.ok) {
    const err = await res.json();
    alert(err.detail || "Failed to enqueue job");
  }
  await refreshAll();
}

async function retryJob(jobId) {
  await apiFetch(`/api/jobs/${jobId}/retry`, { method: "POST" });
  await refreshAll();
}

async function cancelJob(jobId) {
  await apiFetch(`/api/jobs/${jobId}/cancel`, { method: "POST" });
  await refreshAll();
}

async function refreshAll() {
  await loadHealth();
  await loadMedia();
  await loadJobs();
  await loadLogs();
}

(async function init() {
  await loadHealth();
  try {
    await refreshAll();
    showDashboard();
  } catch {
    showLogin();
  }
})();
