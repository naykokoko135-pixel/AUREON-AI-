async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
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
    <div class="stat-box"><div class="stat-label">AI Failover Chain</div><div class="stat-val">${data.ai_providers.join(" → ")}</div></div>
  `;
}

async function loadMedia() {
  const res = await apiFetch("/api/media");
  const data = await res.json();
  const container = document.getElementById("mediaList");
  if (!data.items.length) {
    container.innerHTML = `<p class="muted">No media discovered yet. Click "Scan Free Catalog".</p>`;
    return;
  }
  container.innerHTML = data.items.map(item => `
    <div class="item-row">
      <div>
        <strong>${item.title}</strong>
        <div class="item-meta">${item.category} • ${item.media_format} • ${item.origin_country} • SHA256:${item.sha256_hash.slice(0, 10)}</div>
      </div>
      <button class="btn btn-secondary" onclick="runMediaJob(${item.id})">Render Recap</button>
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
    const cls = job.status === "completed" ? "badge-ok" : (job.status === "failed" ? "badge-fail" : "badge-warn");
    return `
      <div class="item-row">
        <div>
          <strong>${job.title}</strong> <span class="badge ${cls}">${job.status}</span>
          <div class="item-meta">
            ${job.id} • AI: ${job.ai_provider_used || "-"} • Grounding: ${job.hallucination_score || 0} •
            LUFS: ${job.lufs_integrated != null ? job.lufs_integrated.toFixed(1) : "-"} •
            Chunks: ${job.completed_chunks}/${job.total_chunks} • RAM: ${job.peak_ram_mb || 0} MB
          </div>
        </div>
        <div class="item-actions">
          ${job.video_path ? `<a class="btn btn-primary" href="/api/jobs/${job.id}/artifact/video" target="_blank">720p MP4</a>` : ""}
          ${job.audio_path ? `<a class="btn btn-secondary" href="/api/jobs/${job.id}/artifact/audio" target="_blank">MP3</a>` : ""}
          ${job.srt_path ? `<a class="btn btn-secondary" href="/api/jobs/${job.id}/artifact/srt" target="_blank">SRT</a>` : ""}
          ${job.status === "failed" ? `<button class="btn btn-secondary" onclick="retryJob('${job.id}')">Resume/Retry</button>` : ""}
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
  sum.textContent = `Scanned ${data.scanned} items → Accepted ${data.accepted_count}, Rejected ${data.rejected_count} (Indian/Duplicate/Misclassified filtered).`;
  await refreshAll();
}

async function runMediaJob(mediaId) {
  await apiFetch("/api/jobs", {
    method: "POST",
    body: JSON.stringify({ media_id: mediaId }),
  });
  await refreshAll();
}

async function createCustomJob() {
  const title = document.getElementById("jobTitle").value.trim();
  const category = document.getElementById("jobCategory").value;
  const synopsis = document.getElementById("jobSynopsis").value.trim();
  if (!title || !synopsis) return;
  await apiFetch("/api/jobs", {
    method: "POST",
    body: JSON.stringify({ title, category, synopsis }),
  });
  await refreshAll();
}

async function retryJob(jobId) {
  await apiFetch(`/api/jobs/${jobId}/retry`, { method: "POST" });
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
