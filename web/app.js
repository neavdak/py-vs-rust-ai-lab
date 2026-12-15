const ENGINE_COLORS = {
  py_scratch: "#3b82f6",
  py_torch: "#f59e0b",
  rust_scratch: "#ef4444",
  rust_candle: "#10b981",
  py_1t: "#60a5fa",
  py_mt: "#3b82f6",
  rs_1t: "#f87171",
  rs_mt: "#ef4444",
};

const state = {
  info: null,
  activeSource: null,
  gptProgress: {},
  gptResults: {},
  stressResults: {},
  codeComparisons: [],
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function engineLabel(id) {
  return state.info?.engines?.[id]?.label || id;
}

function closeActiveStream() {
  if (state.activeSource) {
    state.activeSource.close();
    state.activeSource = null;
  }
}

async function loadSystemInfo() {
  const res = await fetch("/api/info");
  const info = await res.json();
  state.info = info;

  const hw = info.hardware;
  $("hw-cpu").textContent = `${hw.cpu_model} · ${hw.cpu_cores} cores · ${hw.ram_gb} GB RAM`;
  $("hw-gpu").textContent = hw.gpu.name
    ? `GPU: ${hw.gpu.name}`
    : "GPU: None (CPU mode)";

  $("global-preset").value = info.recommended_preset || "laptop";
  applyGptPreset($("global-preset").value);

  const strip = $("engine-strip");
  strip.innerHTML = "";
  for (const [id, meta] of Object.entries(info.engines)) {
    const pill = document.createElement("div");
    pill.className = `engine-pill ${meta.available ? "" : "offline"}`;
    pill.innerHTML = `
      <span class="dot ${id}"></span>
      <div>
        <div class="pill-title">${escapeHtml(meta.label)} · ${meta.available ? meta.device.toUpperCase() : "UNAVAILABLE"}</div>
        <div class="pill-detail">${escapeHtml(meta.detail)}</div>
      </div>
    `;
    strip.appendChild(pill);
  }

  const torchReady = info.engines.py_torch?.available;
  const banner = $("setup-banner");
  if (!torchReady) {
    banner.classList.remove("hidden");
    banner.innerHTML =
      "<strong>PyTorch is not installed on this machine</strong> — Pure Python, Rust Scratch (Rayon), and Rust Candle (" +
      escapeHtml(info.engines.rust_candle?.device?.toUpperCase() || "CPU") +
      ") are ready now! On your college RTX 4000 PC, run <code>scripts/setup_rtx4000.ps1</code> (Windows) or <code>scripts/setup_rtx4000.sh</code> (Linux) to unlock PyTorch CUDA + Candle CUDA.";
  } else {
    banner.classList.add("hidden");
  }

  renderEngineCheckboxes("gpt-engine-checks", ["py_scratch", "py_torch", "rust_scratch", "rust_candle"]);
  renderEngineCheckboxes("stress-engine-checks", ["py_scratch", "py_torch", "rust_scratch", "rust_candle"]);
}

function renderEngineCheckboxes(containerId, ids) {
  const el = $(containerId);
  el.innerHTML = "";
  for (const id of ids) {
    const meta = state.info.engines[id];
    const avail = Boolean(meta?.available);
    const lbl = document.createElement("label");
    lbl.className = `chk-pill ${avail ? "" : "disabled"}`;
    lbl.innerHTML = `
      <input type="checkbox" value="${id}" ${avail ? "checked" : "disabled"} />
      <span class="dot ${id}"></span>
      <span>${escapeHtml(meta?.label || id)}</span>
    `;
    el.appendChild(lbl);
  }
}

function selectedEngines(containerId) {
  return Array.from($(containerId).querySelectorAll("input:checked")).map((i) => i.value);
}

function applyGptPreset(name) {
  const preset = state.info?.presets?.gpt?.[name];
  if (!preset) return;
  $("gpt-steps").value = preset.steps;
  $("gpt-dim").value = preset.embed_dim;
  $("gpt-block").value = preset.block_size;
  $("gpt-batch").value = preset.batch_size;
}

function renderBarGroup(title, items, unit, lowerIsBetter = false) {
  const valid = items.filter((it) => typeof it.value === "number" && Number.isFinite(it.value));
  if (!valid.length) return "";
  const maxVal = Math.max(...valid.map((it) => it.value), 1e-6);

  let html = `<div><div class="bar-group-title">${escapeHtml(title)}</div>`;
  for (const it of valid) {
    const pct = Math.max(4, Math.min(100, (it.value / maxVal) * 100));
    const color = ENGINE_COLORS[it.colorKey || it.id] || "#38bdf8";
    html += `
      <div class="bar-row">
        <div>${escapeHtml(it.label)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div></div>
        <div class="bar-val">${it.value.toFixed(it.decimals ?? 1)} ${unit}${it.suffix || ""}</div>
      </div>
    `;
  }
  html += `</div>`;
  return html;
}

function renderLossChart() {
  const wrap = $("loss-chart");
  const seriesEntries = Object.entries(state.gptProgress).filter(([, pts]) => pts.length > 0);
  if (!seriesEntries.length) {
    wrap.innerHTML = '<div class="empty-state">Loss curves will stream here live during training.</div>';
    return;
  }

  const w = 540;
  const h = 250;
  const padL = 46;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const allPts = seriesEntries.flatMap(([, pts]) => pts);
  const maxStep = Math.max(...allPts.map((p) => p.step), 2);
  const minLoss = Math.min(...allPts.map((p) => p.loss)) * 0.92;
  const maxLoss = Math.max(...allPts.map((p) => p.loss)) * 1.05;
  const spanL = Math.max(maxLoss - minLoss, 0.1);

  const sx = (step) => padL + ((step - 1) / Math.max(maxStep - 1, 1)) * (w - padL - padR);
  const sy = (loss) => padT + (1 - (loss - minLoss) / spanL) * (h - padT - padB);

  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="260">`;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (i / 4) * (h - padT - padB);
    const val = maxLoss - (i / 4) * spanL;
    svg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#26334a" stroke-dasharray="3 3"/>`;
    svg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#93a4bf" font-size="11">${val.toFixed(2)}</text>`;
  }
  svg += `<text x="${padL}" y="${h - 6}" fill="#93a4bf" font-size="11">Step 1</text>`;
  svg += `<text x="${w - padR}" y="${h - 6}" text-anchor="end" fill="#93a4bf" font-size="11">Step ${maxStep}</text>`;

  for (const [eng, pts] of seriesEntries) {
    const color = ENGINE_COLORS[eng] || "#38bdf8";
    const d = pts
      .map((p, idx) => `${idx === 0 ? "M" : "L"} ${sx(p.step).toFixed(1)} ${sy(p.loss).toFixed(1)}`)
      .join(" ");
    svg += `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.6" stroke-linecap="round"/>`;
    const last = pts[pts.length - 1];
    svg += `<circle cx="${sx(last.step).toFixed(1)}" cy="${sy(last.loss).toFixed(1)}" r="4" fill="${color}"/>`;
  }
  svg += `</svg>`;

  const legend = seriesEntries
    .map(([eng, pts]) => {
      const last = pts[pts.length - 1];
      return `<span style="display:inline-flex;align-items:center;gap:6px;margin-right:14px;font-size:12px;">
        <span class="dot ${eng}"></span>${escapeHtml(engineLabel(eng))}: <strong>${last.loss.toFixed(3)}</strong>
      </span>`;
    })
    .join("");
  wrap.innerHTML = svg + `<div style="margin-top:6px;">${legend}</div>`;
}

function renderGptSummary() {
  const entries = Object.entries(state.gptResults);
  if (!entries.length) return;

  const py = state.gptResults.py_scratch;
  const rs = state.gptResults.rust_scratch;
  if (py && rs) {
    $("hero-train-speedup").textContent = `${(py.train_ms / Math.max(rs.train_ms, 0.01)).toFixed(1)}x`;
    $("hero-infer-speedup").textContent = `${(rs.infer_tok_per_sec / Math.max(py.infer_tok_per_sec, 0.01)).toFixed(1)}x`;
    $("hero-cold-gap").textContent = `${(py.cold_start_ms / Math.max(rs.cold_start_ms, 0.01)).toFixed(1)}x`;
    $("hero-mem-gap").textContent = `${(py.peak_rss_mb / Math.max(rs.peak_rss_mb, 0.01)).toFixed(1)}x`;
  } else {
    const best = entries.reduce((a, b) => (b[1].train_tok_per_sec > a[1].train_tok_per_sec ? b : a));
    $("hero-train-speedup").textContent = `${best[1].train_tok_per_sec.toFixed(0)} tok/s`;
    $("hero-infer-speedup").textContent = `${best[1].infer_tok_per_sec.toFixed(0)} tok/s`;
    $("hero-cold-gap").textContent = `${(best[1].cold_start_ms || 0).toFixed(1)} ms`;
    $("hero-mem-gap").textContent = `${(best[1].peak_rss_mb || 0).toFixed(1)} MB`;
  }

  $("gpt-bars").innerHTML =
    renderBarGroup(
      "Training Throughput (tokens/sec)",
      entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.train_tok_per_sec, decimals: 0 })),
      "tok/s"
    ) +
    renderBarGroup(
      "Inference Decoding (tokens/sec)",
      entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.infer_tok_per_sec, decimals: 0 })),
      "tok/s"
    ) +
    renderBarGroup(
      "Cold Start Latency (ms)",
      entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.cold_start_ms || 0, decimals: 1 })),
      "ms",
      true
    ) +
    renderBarGroup(
      "Peak Resident Memory (MB)",
      entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.peak_rss_mb || 0, decimals: 1 })),
      "MB",
      true
    );

  const genWrap = $("gpt-generations");
  genWrap.innerHTML = entries
    .map(
      ([id, r]) => `
      <div class="gen-box">
        <div class="gen-box-head">
          <span><span class="dot ${id}" style="display:inline-block;margin-right:6px;"></span>${escapeHtml(engineLabel(id))}</span>
          <span style="color:var(--muted)">${r.infer_tok_per_sec.toFixed(1)} tok/s</span>
        </div>
        <div class="gen-text">${escapeHtml($("gpt-prompt").value)}${escapeHtml(r.generated_text || "")}</div>
      </div>`
    )
    .join("");
}

function startGptRace() {
  closeActiveStream();
  const engines = selectedEngines("gpt-engine-checks");
  if (!engines.length) return;

  state.gptProgress = {};
  state.gptResults = {};
  $("gpt-bars").innerHTML = "";
  $("gpt-generations").innerHTML = '<div class="empty-state">Running engines sequentially for clean uncontended timing...</div>';
  renderLossChart();

  const btn = $("btn-race-gpt");
  btn.disabled = true;
  $("gpt-status").textContent = "Starting race...";
  $("gen-prompt-badge").textContent = `Prompt: "${$("gpt-prompt").value}"`;

  const params = new URLSearchParams({
    engines: engines.join(","),
    steps: $("gpt-steps").value,
    embed_dim: $("gpt-dim").value,
    block_size: $("gpt-block").value,
    batch_size: $("gpt-batch").value,
    prompt: $("gpt-prompt").value,
    corpus_text: $("gpt-corpus").value,
  });

  const es = new EventSource(`/api/stream/train-gpt?${params.toString()}`);
  state.activeSource = es;

  es.addEventListener("message", (evt) => {
    const ev = JSON.parse(evt.data);
    if (ev.type === "start") {
      $("gpt-status").textContent = `Running ${engineLabel(ev.engine)}...`;
      state.gptProgress[ev.engine] = [];
    } else if (ev.type === "progress") {
      state.gptProgress[ev.engine] = state.gptProgress[ev.engine] || [];
      state.gptProgress[ev.engine].push({ step: ev.step, loss: ev.loss, elapsed_ms: ev.elapsed_ms });
      renderLossChart();
    } else if (ev.type === "result") {
      state.gptResults[ev.engine] = ev.data;
      renderGptSummary();
    } else if (ev.type === "error") {
      $("gpt-status").textContent = `Error (${ev.engine}): ${ev.message}`;
    }
  });

  es.addEventListener("done", () => {
    es.close();
    state.activeSource = null;
    btn.disabled = false;
    $("gpt-status").textContent = "Race complete!";
  });

  es.onerror = () => {
    es.close();
    state.activeSource = null;
    btn.disabled = false;
  };
}

function startPromptGeneration() {
  closeActiveStream();
  const prompt = $("gpt-prompt").value || "Neural ";
  $("gen-prompt-badge").textContent = `Prompt: "${prompt}"`;
  const genWrap = $("gpt-generations");
  genWrap.innerHTML = "";
  const buffers = {};
  $("gpt-status").textContent = "Streaming tokens...";

  const params = new URLSearchParams({ prompt, max_new_tokens: "64" });
  const es = new EventSource(`/api/stream/generate?${params.toString()}`);
  state.activeSource = es;

  es.addEventListener("message", (evt) => {
    const ev = JSON.parse(evt.data);
    if (ev.type === "start") {
      buffers[ev.engine] = "";
      const box = document.createElement("div");
      box.className = "gen-box";
      box.id = `gen-box-${ev.engine}`;
      box.innerHTML = `
        <div class="gen-box-head">
          <span><span class="dot ${ev.engine}" style="display:inline-block;margin-right:6px;"></span>${escapeHtml(engineLabel(ev.engine))}</span>
          <span id="gen-rate-${ev.engine}" style="color:var(--muted)">streaming...</span>
        </div>
        <div class="gen-text" id="gen-txt-${ev.engine}">${escapeHtml(prompt)}</div>
      `;
      genWrap.appendChild(box);
    } else if (ev.type === "token") {
      buffers[ev.engine] = (buffers[ev.engine] || "") + ev.token;
      const tEl = $(`gen-txt-${ev.engine}`);
      if (tEl) tEl.textContent = prompt + buffers[ev.engine];
    } else if (ev.type === "result") {
      const rEl = $(`gen-rate-${ev.engine}`);
      if (rEl) rEl.textContent = `${ev.data.infer_tok_per_sec} tok/s`;
    }
  });

  es.addEventListener("done", () => {
    es.close();
    state.activeSource = null;
    $("gpt-status").textContent = "Generation complete!";
  });
}

function renderStressResults() {
  const entries = Object.entries(state.stressResults);
  if (!entries.length) return;

  $("stress-gemm-bars").innerHTML = renderBarGroup(
    "Matrix Multiply Throughput (GFLOP/s)",
    entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.matmul_gflops, decimals: 2 })),
    "GFLOP/s"
  );

  $("stress-attn-bars").innerHTML = renderBarGroup(
    "Batched Multi-Head Attention (GFLOP/s)",
    entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.attn_gflops, decimals: 2 })),
    "GFLOP/s"
  );

  let html = `
    <table>
      <thead>
        <tr>
          <th>Engine</th>
          <th>Device</th>
          <th>Cold Start</th>
          <th>GEMM Time</th>
          <th>GEMM GFLOP/s</th>
          <th>Attn Time</th>
          <th>Attn GFLOP/s</th>
          <th>Peak RSS</th>
          <th>Checksum</th>
        </tr>
      </thead>
      <tbody>
  `;
  for (const [id, r] of entries) {
    const ext = r.extrapolated ? " (projected)" : "";
    html += `
      <tr>
        <td><span class="dot ${id}" style="display:inline-block;margin-right:6px;"></span>${escapeHtml(engineLabel(id))}</td>
        <td class="mono">${escapeHtml(r.device.toUpperCase())}</td>
        <td class="mono">${(r.cold_start_ms || 0).toFixed(1)} ms</td>
        <td class="mono">${r.matmul_ms} ms${ext}</td>
        <td class="mono">${r.matmul_gflops}</td>
        <td class="mono">${r.attn_ms} ms${ext}</td>
        <td class="mono">${r.attn_gflops}</td>
        <td class="mono">${(r.peak_rss_mb || 0).toFixed(1)} MB</td>
        <td class="mono">${r.checksum}</td>
      </tr>
    `;
  }
  html += `</tbody></table>`;
  $("stress-table").innerHTML = html;
}

function startStressTest() {
  closeActiveStream();
  const engines = selectedEngines("stress-engine-checks");
  if (!engines.length) return;
  state.stressResults = {};
  const btn = $("btn-run-stress");
  btn.disabled = true;
  $("stress-status").textContent = "Running Kernel Lab...";

  const params = new URLSearchParams({
    preset: $("stress-preset").value,
    engines: engines.join(","),
  });
  const es = new EventSource(`/api/stream/stress-gpu?${params.toString()}`);
  state.activeSource = es;

  es.addEventListener("message", (evt) => {
    const ev = JSON.parse(evt.data);
    if (ev.type === "start") {
      $("stress-status").textContent = `Benchmarking ${engineLabel(ev.engine)}...`;
    } else if (ev.type === "result") {
      state.stressResults[ev.engine] = ev.data;
      renderStressResults();
    } else if (ev.type === "error") {
      $("stress-status").textContent = `Error (${ev.engine}): ${ev.message}`;
    }
  });

  es.addEventListener("done", () => {
    es.close();
    state.activeSource = null;
    btn.disabled = false;
    $("stress-status").textContent = "Kernel benchmark complete!";
  });
}

function startBpeRag() {
  closeActiveStream();
  const btn = $("btn-run-bperag");
  btn.disabled = true;
  $("bperag-status").textContent = "Running BPE & Vector Search...";
  const results = {};

  const params = new URLSearchParams({
    merges: $("bpe-merges").value,
    num_docs: $("rag-docs").value,
    vec_dim: $("rag-dim").value,
    num_queries: $("rag-queries").value,
  });
  const es = new EventSource(`/api/stream/bpe-rag?${params.toString()}`);
  state.activeSource = es;

  es.addEventListener("message", (evt) => {
    const ev = JSON.parse(evt.data);
    if (ev.type === "start") {
      $("bperag-status").textContent = `Running ${engineLabel(ev.engine)}...`;
    } else if (ev.type === "result") {
      results[ev.engine] = ev.data;
      const py = results.py_scratch;
      const rs = results.rust_scratch;
      if (py || rs) {
        const bpeItems = [];
        if (py) bpeItems.push({ colorKey: "py_scratch", label: "Python Encode", value: py.bpe.bpe_encode_mb_s, decimals: 2 });
        if (rs) bpeItems.push({ colorKey: "rust_scratch", label: "Rust Encode", value: rs.bpe.bpe_encode_mb_s, decimals: 2 });
        const trainItems = [];
        if (py) trainItems.push({ colorKey: "py_scratch", label: "Python BPE Train", value: py.bpe.bpe_train_ms, decimals: 1 });
        if (rs) trainItems.push({ colorKey: "rust_scratch", label: "Rust BPE Train", value: rs.bpe.bpe_train_ms, decimals: 1 });
        $("bpe-bars").innerHTML =
          renderBarGroup("BPE Encoding Throughput (MB/s — higher is better)", bpeItems, "MB/s") +
          renderBarGroup("BPE Merge Training Time (ms — lower is better)", trainItems, "ms", true);

        const ragItems = [];
        if (py) {
          ragItems.push({ colorKey: "py_1t", label: "Python (1 Thread)", value: py.rag.single_qps, decimals: 1 });
          ragItems.push({ colorKey: "py_mt", label: `Python (${py.rag.threads}T GIL)`, value: py.rag.threaded_qps, decimals: 1 });
        }
        if (rs) {
          ragItems.push({ colorKey: "rs_1t", label: "Rust (1 Thread)", value: rs.rag.single_qps, decimals: 1 });
          ragItems.push({ colorKey: "rs_mt", label: `Rust (${rs.rag.threads}T Rayon)`, value: rs.rag.rayon_qps, decimals: 1 });
        }
        $("rag-bars").innerHTML = renderBarGroup("Cosine Similarity Queries/Sec (QPS)", ragItems, "QPS");

        if (py && rs) {
          const parity = JSON.stringify(py.rag.top_k_query0) === JSON.stringify(rs.rag.top_k_query0);
          $("rag-parity-badge").textContent = `Top-K Parity: ${parity ? "EXACT MATCH" : "DIFF"}`;
          $("bperag-summary").innerHTML = `
            <strong>BPE Tokenizer:</strong> Rust trained ${rs.bpe.merges_learned} merges in <strong>${rs.bpe.bpe_train_ms} ms</strong> vs Python's <strong>${py.bpe.bpe_train_ms} ms</strong> (${(py.bpe.bpe_train_ms / Math.max(rs.bpe.bpe_train_ms, 0.01)).toFixed(1)}x faster).<br/>
            <strong>GIL vs Rayon:</strong> Adding ${py.rag.threads} threads in pure Python yielded <strong>${py.rag.gil_scaling}x</strong> scaling (${py.rag.single_qps} -> ${py.rag.threaded_qps} QPS) because the GIL serializes bytecode execution.
            Rust Rayon achieved <strong>${rs.rag.rayon_scaling}x</strong> multi-core scaling (${rs.rag.single_qps} -> ${rs.rag.rayon_qps} QPS) and <strong>${(rs.rag.rayon_qps / Math.max(py.rag.threaded_qps, 0.01)).toFixed(1)}x</strong> higher QPS than multi-threaded Python!
          `;
        }
      }
    }
  });

  es.addEventListener("done", () => {
    es.close();
    state.activeSource = null;
    btn.disabled = false;
    $("bperag-status").textContent = "BPE & RAG benchmark complete!";
  });
}

async function loadCodeComparisons() {
  const res = await fetch("/api/code");
  const data = await res.json();
  state.codeComparisons = data.comparisons || [];
  const sw = $("code-switcher");
  sw.innerHTML = "";
  state.codeComparisons.forEach((cmp, idx) => {
    const btn = document.createElement("button");
    btn.className = `tab-btn ${idx === 0 ? "active" : ""}`;
    btn.textContent = cmp.title;
    btn.addEventListener("click", () => {
      Array.from(sw.children).forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      showCodeSlice(cmp);
    });
    sw.appendChild(btn);
  });
  if (state.codeComparisons.length) showCodeSlice(state.codeComparisons[0]);
}

function showCodeSlice(cmp) {
  $("code-takeaway").textContent = cmp.takeaway;
  $("code-py-file").textContent = `${cmp.python.file}:${cmp.python.start_line}`;
  $("code-py-body").textContent = cmp.python.code;
  $("code-rs-file").textContent = `${cmp.rust.file}:${cmp.rust.start_line}`;
  $("code-rs-body").textContent = cmp.rust.code;
}

function setupTabs() {
  document.querySelectorAll(".tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tabs .tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  $("global-preset").addEventListener("change", (e) => {
    applyGptPreset(e.target.value);
    $("stress-preset").value = e.target.value === "rtx4000" ? "rtx4000" : "medium";
  });
  $("btn-race-gpt").addEventListener("click", startGptRace);
  $("btn-gen-only").addEventListener("click", startPromptGeneration);
  $("btn-run-stress").addEventListener("click", startStressTest);
  $("btn-run-bperag").addEventListener("click", startBpeRag);

  await loadSystemInfo();
  await loadCodeComparisons();
  renderLossChart();
});
