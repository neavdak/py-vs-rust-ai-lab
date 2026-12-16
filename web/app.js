const ENGINE_COLORS = {
  py_scratch: "#3b82f6",
  py_torch: "#f59e0b",
  rust_scratch: "#ef4444",
  rust_candle: "#10b981",
  clv_deep: "#a855f7",
  py_1t: "#60a5fa",
  py_mt: "#3b82f6",
  rs_1t: "#f87171",
  rs_mt: "#ef4444",
  shap_pos: "#f43f5e",
  shap_neg: "#10b981",
};

const state = {
  info: null,
  activeSource: null,
  gptProgress: {},
  gptResults: {},
  stressResults: {},
  clvResults: {},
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

function activateTab(tabName) {
  document.querySelectorAll(".tabs .tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

async function loadSystemInfo() {
  const res = await fetch("/api/info");
  const info = await res.json();
  state.info = info;

  const hw = info.hardware;
  $("hw-cpu").textContent = `${hw.cpu_model} · ${hw.cpu_cores} cores · ${hw.ram_gb} GB RAM`;
  $("hw-gpu").textContent = hw.gpu.name
    ? `GPU: ${hw.gpu.name}${hw.gpu.vram_gb ? ` (${hw.gpu.vram_gb} GB)` : ""}`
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
        <div class="pill-title">${escapeHtml(meta.label)} · ${meta.available ? meta.device.toUpperCase() : "OPTIONAL"}</div>
        <div class="pill-detail">${escapeHtml(meta.detail)}</div>
      </div>
    `;
    strip.appendChild(pill);
  }

  const missingRust = !info.engines.rust_scratch?.available;
  const missingTorch = !info.engines.py_torch?.available;
  const banner = $("setup-banner");
  if (missingRust || missingTorch) {
    banner.classList.remove("hidden");
    banner.innerHTML =
      "<strong>Pure Python Studio &amp; Reference CLV Charts are ready right now!</strong> " +
      "To unlock native Rust + Rayon + Candle CUDA, PyTorch CUDA, and live Blackwell TensorFlow CLV training, run <code>.\\scripts\\setup_studio.ps1</code> on this workstation.";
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

function renderBarGroup(title, items, unit) {
  const valid = items.filter((it) => typeof it.value === "number" && Number.isFinite(it.value));
  if (!valid.length) return "";
  const maxVal = Math.max(...valid.map((it) => Math.abs(it.value)), 1e-6);

  let html = `<div><div class="bar-group-title">${escapeHtml(title)}</div>`;
  for (const it of valid) {
    const pct = Math.max(4, Math.min(100, (Math.abs(it.value) / maxVal) * 100));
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

/* ===========================
   TAB 2: CLV & CHURN PY VS RUST
   =========================== */

function renderClvMatrixSvg(r) {
  const wrap = $("clv-matrix-svg");
  const pts = r.scatter_points || [];
  if (!pts.length) {
    wrap.innerHTML = '<div class="empty-state">No scatter points available.</div>';
    return;
  }
  const w = 540, h = 270, padL = 52, padR = 16, padT = 18, padB = 34;
  const maxClv = Math.max(...pts.map((p) => p.clv), r.clv_median_cutoff * 1.3, 100);
  const sx = (p) => padL + Math.max(0, Math.min(1, p)) * (w - padL - padR);
  const sy = (c) => padT + (1 - Math.max(0, Math.min(1, c / maxClv))) * (h - padT - padB);

  const qColors = { HH: "#ef4444", HL: "#10b981", LH: "#f59e0b", LL: "#64748b" };
  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="270">`;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (i / 4) * (h - padT - padB);
    const val = maxClv * (1 - i / 4);
    svg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#26334a" stroke-dasharray="3 3"/>`;
    svg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#93a4bf" font-size="10">₹${val.toFixed(0)}</text>`;
  }
  for (const p of pts) {
    svg += `<circle cx="${sx(p.p).toFixed(1)}" cy="${sy(p.clv).toFixed(1)}" r="2.7" fill="${qColors[p.q] || "#38bdf8"}" fill-opacity="0.72"/>`;
  }
  const cx = sx(r.churn_prob_median_cutoff);
  const cy = sy(r.clv_median_cutoff);
  svg += `<line x1="${cx.toFixed(1)}" y1="${padT}" x2="${cx.toFixed(1)}" y2="${h - padB}" stroke="#eef3fb" stroke-width="1.3" stroke-dasharray="5 4"/>`;
  svg += `<line x1="${padL}" y1="${cy.toFixed(1)}" x2="${w - padR}" y2="${cy.toFixed(1)}" stroke="#eef3fb" stroke-width="1.3" stroke-dasharray="5 4"/>`;
  svg += `<text x="${w - padR - 4}" y="${padT + 14}" text-anchor="end" fill="#fca5a5" font-size="10" font-weight="700">HIGH CLV / HIGH RISK (ACT NOW)</text>`;
  svg += `<text x="${padL + 6}" y="${padT + 14}" fill="#6ee7b7" font-size="10" font-weight="600">HIGH CLV / SAFE</text>`;
  svg += `<text x="${(padL + w - padR) / 2}" y="${h - 8}" text-anchor="middle" fill="#93a4bf" font-size="11">Calibrated Next-Month Churn Probability</text>`;
  svg += `</svg>`;

  const qc = r.quadrant_counts || {};
  const legend = `
    <div style="display:flex;flex-wrap:wrap;gap:12px;font-size:11.5px;margin-top:4px;color:var(--muted);">
      <span><strong style="color:#ef4444">●</strong> High CLV/High Risk: ${qc["High CLV / High Churn Risk"] || 0}</span>
      <span><strong style="color:#10b981">●</strong> High CLV/Low Risk: ${qc["High CLV / Low Churn Risk"] || 0}</span>
      <span><strong style="color:#f59e0b">●</strong> Low CLV/High Risk: ${qc["Low CLV / High Churn Risk"] || 0}</span>
      <span><strong style="color:#64748b">●</strong> Low CLV/Low Risk: ${qc["Low CLV / Low Churn Risk"] || 0}</span>
    </div>`;
  wrap.innerHTML = svg + legend;
  $("clv-cutoff-badge").textContent = `CLV Median ₹${r.clv_median_cutoff} · Risk Median ${(r.churn_prob_median_cutoff * 100).toFixed(1)}%`;
}

function renderClvRoiSvg(r) {
  const wrap = $("clv-roi-svg");
  const curve = r.roi_curve || [];
  if (!curve.length) return;

  const w = 540, h = 270, padL = 56, padR = 18, padT = 18, padB = 34;
  const vals = curve.flatMap((c) => [c.gross_revenue_saved, c.retention_discount_cost, c.net_revenue_saved]);
  const minY = Math.min(0, ...vals) * 1.08;
  const maxY = Math.max(...vals, 100) * 1.08;
  const spanY = Math.max(maxY - minY, 1);

  const sx = (pct) => padL + ((pct - 5) / 45) * (w - padL - padR);
  const sy = (v) => padT + (1 - (v - minY) / spanY) * (h - padT - padB);

  let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="270">`;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (i / 4) * (h - padT - padB);
    const val = maxY - (i / 4) * spanY;
    svg += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#26334a" stroke-dasharray="3 3"/>`;
    svg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#93a4bf" font-size="10">₹${val.toFixed(0)}</text>`;
  }
  const zeroY = sy(0);
  svg += `<line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${w - padR}" y2="${zeroY.toFixed(1)}" stroke="#64748b" stroke-width="1"/>`;

  const drawPath = (key, color, width = 2.4) => {
    const d = curve.map((c, idx) => `${idx === 0 ? "M" : "L"} ${sx(c.target_pct).toFixed(1)} ${sy(c[key]).toFixed(1)}`).join(" ");
    svg += `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round"/>`;
    for (const c of curve) {
      svg += `<circle cx="${sx(c.target_pct).toFixed(1)}" cy="${sy(c[key]).toFixed(1)}" r="3.5" fill="${color}"/>`;
    }
  };
  drawPath("gross_revenue_saved", "#38bdf8", 2.0);
  drawPath("retention_discount_cost", "#f59e0b", 2.0);
  drawPath("net_revenue_saved", "#10b981", 3.0);

  for (const c of curve) {
    svg += `<text x="${sx(c.target_pct).toFixed(1)}" y="${h - 10}" text-anchor="middle" fill="#93a4bf" font-size="10">${c.target_pct}%</text>`;
  }
  svg += `</svg>`;

  const legend = `
    <div style="display:flex;gap:14px;font-size:12px;margin-top:4px;color:var(--muted);">
      <span><strong style="color:#10b981">━━</strong> Net Revenue Saved</span>
      <span><strong style="color:#38bdf8">━━</strong> Gross Saved</span>
      <span><strong style="color:#f59e0b">━━</strong> Discount Cost</span>
    </div>`;
  wrap.innerHTML = svg + legend;
  $("clv-opt-badge").textContent = `Peak ROI @ ${r.optimal_targeting_pct}% (₹${r.optimal_net_revenue_saved.toLocaleString()})`;
}

function renderClvBenchResults() {
  const py = state.clvResults.py_scratch;
  const rs = state.clvResults.rust_scratch;
  const primary = rs || py;
  if (!primary) return;

  $("clv-hero-auc").textContent = primary.roc_auc.toFixed(4);
  if (py && rs) {
    const aucMatch = Math.abs(py.roc_auc - rs.roc_auc) < 0.001;
    const mcMatch = Math.abs(py.monte_carlo.checksum - rs.monte_carlo.checksum) < 1.0;
    $("clv-hero-parity").textContent = `Parity Check: AUC ${aucMatch ? "EXACT" : "DIFF"} · MC Checksum ${mcMatch ? "EXACT" : "DIFF"}`;
  } else {
    $("clv-hero-parity").textContent = `${primary.accounts_total.toLocaleString()} accounts · Brier ${primary.brier_score.toFixed(4)}`;
  }

  const topV = primary.top_10pct_value_risk;
  const topC = primary.top_10pct_churn_only;
  $("clv-hero-net").textContent = `₹${topV.net_revenue_saved.toLocaleString()}`;
  $("clv-hero-vs-churn").textContent = `vs ₹${topC.net_revenue_saved.toLocaleString()} by churn-prob alone`;

  const mc = primary.monte_carlo;
  $("clv-hero-var").textContent = `₹${mc.p5_var.toFixed(0)} → ₹${mc.p95_upside.toFixed(0)}`;
  $("clv-hero-prob-pos").textContent = `${mc.scenarios} MC runs · ${mc.prob_positive_roi}% prob of positive ROI`;

  if (py && rs) {
    const spTotal = py.total_ms / Math.max(rs.total_ms, 0.01);
    const spMc = rs.monte_carlo.parallel_scen_per_sec / Math.max(py.monte_carlo.parallel_scen_per_sec, 0.01);
    $("clv-hero-speedup").textContent = `${spTotal.toFixed(1)}×`;
    $("clv-hero-mc-speed").textContent = `${spMc.toFixed(1)}× faster multi-core Monte Carlo`;
  } else {
    $("clv-hero-speedup").textContent = `${primary.total_ms.toFixed(1)} ms`;
    $("clv-hero-mc-speed").textContent = `Build Rust engine to compare Rayon speedup`;
  }

  renderClvMatrixSvg(primary);
  renderClvRoiSvg(primary);

  const stageItems = [];
  if (py) {
    stageItems.push({ colorKey: "py_scratch", label: "Python Total Pipeline", value: py.total_ms, decimals: 1 });
    stageItems.push({ colorKey: "py_1t", label: "Python Train (LR)", value: py.train_ms, decimals: 1 });
  }
  if (rs) {
    stageItems.push({ colorKey: "rust_scratch", label: "Rust Total Pipeline", value: rs.total_ms, decimals: 1 });
    stageItems.push({ colorKey: "rs_1t", label: "Rust Train (Rayon)", value: rs.train_ms, decimals: 1 });
  }
  const mcItems = [];
  if (py) {
    mcItems.push({ colorKey: "py_1t", label: "Python MC (1T)", value: py.monte_carlo.single_scen_per_sec, decimals: 0 });
    mcItems.push({ colorKey: "py_mt", label: `Python MC (${py.monte_carlo.threads}T GIL)`, value: py.monte_carlo.parallel_scen_per_sec, decimals: 0, suffix: ` (${py.monte_carlo.scaling}×)` });
  }
  if (rs) {
    mcItems.push({ colorKey: "rs_1t", label: "Rust MC (1T)", value: rs.monte_carlo.single_scen_per_sec, decimals: 0 });
    mcItems.push({ colorKey: "rs_mt", label: `Rust MC (${rs.monte_carlo.threads}T Rayon)`, value: rs.monte_carlo.parallel_scen_per_sec, decimals: 0, suffix: ` (${rs.monte_carlo.scaling}×)` });
  }
  $("clv-sys-bars").innerHTML =
    renderBarGroup("Pipeline Latency (ms — lower is faster)", stageItems, "ms") +
    renderBarGroup("Monte Carlo Portfolio Stress-Test (scenarios/sec — higher is faster)", mcItems, "s/s");

  const shapItems = (primary.global_shap || []).map((s) => ({
    colorKey: s.weight >= 0 ? "shap_pos" : "shap_neg",
    label: s.feature,
    value: s.mean_abs_shap,
    decimals: 3,
    suffix: s.weight >= 0 ? " (↑risk)" : " (↓risk)",
  }));
  $("clv-shap-bars").innerHTML = renderBarGroup("Top 8 Standardized Churn Drivers (Linear SHAP)", shapItems, "");

  const targets = primary.top_targets || [];
  let tbl = `
    <table>
      <thead>
        <tr>
          <th>Customer ID</th>
          <th>Churn Prob</th>
          <th>12m CLV</th>
          <th>Rev at Risk</th>
          <th>Top 2 SHAP Drivers</th>
          <th>Recommended CRM Action</th>
        </tr>
      </thead>
      <tbody>`;
  for (const t of targets) {
    tbl += `
      <tr>
        <td class="mono">${escapeHtml(t.customer_id)}</td>
        <td class="mono">${(t.churn_prob * 100).toFixed(1)}%</td>
        <td class="mono">₹${t.predicted_clv_12m.toFixed(2)}</td>
        <td class="mono"><strong>₹${t.revenue_at_risk.toFixed(2)}</strong></td>
        <td class="mono">${escapeHtml(t.top_drivers)}</td>
        <td>${escapeHtml(t.recommended_action)}</td>
      </tr>`;
  }
  tbl += `</tbody></table>`;
  $("clv-targets-table").innerHTML = tbl;
}

function startClvBench() {
  closeActiveStream();
  state.clvResults = {};
  const btn = $("btn-run-clv");
  btn.disabled = true;
  $("clv-status").textContent = "Running CLV & Churn benchmark...";

  const params = new URLSearchParams({
    scale: $("clv-scale").value,
    epochs: $("clv-epochs").value,
    discount_rate: (Number($("clv-discount").value) / 100).toFixed(2),
    retention_lift: (Number($("clv-lift").value) / 100).toFixed(2),
    mc_scenarios: $("clv-mc").value,
  });

  const es = new EventSource(`/api/stream/clv-bench?${params.toString()}`);
  state.activeSource = es;

  es.addEventListener("message", (evt) => {
    const ev = JSON.parse(evt.data);
    if (ev.type === "start") {
      $("clv-status").textContent = `Running ${engineLabel(ev.engine)} on Telco portfolio...`;
    } else if (ev.type === "result") {
      state.clvResults[ev.engine] = ev.data;
      renderClvBenchResults();
    } else if (ev.type === "skipped") {
      $("clv-status").textContent = `Skipped ${engineLabel(ev.engine)} (${ev.message})`;
    } else if (ev.type === "error") {
      $("clv-status").textContent = `Error (${ev.engine}): ${ev.message}`;
    }
  });

  es.addEventListener("done", () => {
    es.close();
    state.activeSource = null;
    btn.disabled = false;
    $("clv-status").textContent = "CLV & Churn benchmark complete!";
  });

  es.onerror = () => {
    es.close();
    state.activeSource = null;
    btn.disabled = false;
  };
}

/* ===========================
   TAB 3: MINI-GPT ARENA
   =========================== */

function renderLossChart() {
  const wrap = $("loss-chart");
  const seriesEntries = Object.entries(state.gptProgress).filter(([, pts]) => pts.length > 0);
  if (!seriesEntries.length) {
    wrap.innerHTML = '<div class="empty-state">Loss curves will stream here live during training.</div>';
    return;
  }

  const w = 540, h = 250, padL = 46, padR = 16, padT = 18, padB = 30;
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
    const d = pts.map((p, idx) => `${idx === 0 ? "M" : "L"} ${sx(p.step).toFixed(1)} ${sy(p.loss).toFixed(1)}`).join(" ");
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
    renderBarGroup("Training Throughput (tokens/sec)", entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.train_tok_per_sec, decimals: 0 })), "tok/s") +
    renderBarGroup("Inference Decoding (tokens/sec)", entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.infer_tok_per_sec, decimals: 0 })), "tok/s") +
    renderBarGroup("Cold Start Latency (ms)", entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.cold_start_ms || 0, decimals: 1 })), "ms") +
    renderBarGroup("Peak Resident Memory (MB)", entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.peak_rss_mb || 0, decimals: 1 })), "MB");

  $("gpt-generations").innerHTML = entries
    .map(([id, r]) => `
      <div class="gen-box">
        <div class="gen-box-head">
          <span><span class="dot ${id}" style="display:inline-block;margin-right:6px;"></span>${escapeHtml(engineLabel(id))}</span>
          <span style="color:var(--muted)">${r.infer_tok_per_sec.toFixed(1)} tok/s</span>
        </div>
        <div class="gen-text">${escapeHtml($("gpt-prompt").value)}${escapeHtml(r.generated_text || "")}</div>
      </div>`)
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

/* ===========================
   TAB 4: KERNEL LAB
   =========================== */

function renderStressResults() {
  const entries = Object.entries(state.stressResults);
  if (!entries.length) return;

  $("stress-gemm-bars").innerHTML = renderBarGroup("Matrix Multiply Throughput (GFLOP/s)", entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.matmul_gflops, decimals: 2 })), "GFLOP/s");
  $("stress-attn-bars").innerHTML = renderBarGroup("Batched Multi-Head Attention (GFLOP/s)", entries.map(([id, r]) => ({ id, label: engineLabel(id), value: r.attn_gflops, decimals: 2 })), "GFLOP/s");

  let html = `
    <table>
      <thead>
        <tr><th>Engine</th><th>Device</th><th>Cold Start</th><th>GEMM Time</th><th>GEMM GFLOP/s</th><th>Attn Time</th><th>Attn GFLOP/s</th><th>Peak RSS</th><th>Checksum</th></tr>
      </thead>
      <tbody>`;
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
      </tr>`;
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

  const params = new URLSearchParams({ preset: $("stress-preset").value, engines: engines.join(",") });
  const es = new EventSource(`/api/stream/stress-gpu?${params.toString()}`);
  state.activeSource = es;

  es.addEventListener("message", (evt) => {
    const ev = JSON.parse(evt.data);
    if (ev.type === "start") $("stress-status").textContent = `Benchmarking ${engineLabel(ev.engine)}...`;
    else if (ev.type === "result") { state.stressResults[ev.engine] = ev.data; renderStressResults(); }
    else if (ev.type === "error") $("stress-status").textContent = `Error (${ev.engine}): ${ev.message}`;
  });

  es.addEventListener("done", () => {
    es.close(); state.activeSource = null; btn.disabled = false;
    $("stress-status").textContent = "Kernel benchmark complete!";
  });
}

/* ===========================
   TAB 5: BPE & RAG CONCURRENCY
   =========================== */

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
          renderBarGroup("BPE Merge Training Time (ms — lower is better)", trainItems, "ms");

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
            <strong>GIL vs Rayon:</strong> Python ${py.rag.threads}T yielded <strong>${py.rag.gil_scaling}x</strong> scaling due to GIL contention; Rust Rayon achieved <strong>${rs.rag.rayon_scaling}x</strong> scaling and <strong>${(rs.rag.rayon_qps / Math.max(py.rag.threaded_qps, 0.01)).toFixed(1)}x</strong> higher QPS!`;
        }
      }
    }
  });

  es.addEventListener("done", () => {
    es.close(); state.activeSource = null; btn.disabled = false;
    $("bperag-status").textContent = "BPE & RAG benchmark complete!";
  });
}

/* ===========================
   TAB 6: DEEP CLV PIPELINE MONITOR
   =========================== */

async function loadDeepClvPipeline() {
  const ds = $("deep-dataset").value;
  const res = await fetch(`/api/clv/pipeline?dataset=${encodeURIComponent(ds)}`);
  const data = await res.json();
  const s = data.executive_summary || {};
  const cur = s.currency || "₹";

  $("deep-mode-badge").textContent =
    data.mode === "live"
      ? `LIVE outputs/${ds}/ detected`
      : "Showing verified Telco benchmark reference (run clv-pipeline to update live)";

  $("deep-kpi-accts").textContent = (s.total_test_accounts || 0).toLocaleString();
  const hybridRef = (data.ablation_reference || []).slice(-1)[0];
  $("deep-kpi-auc").textContent = hybridRef ? hybridRef.roc_auc.toFixed(4) : "--";
  const netSaved = s.top_10pct_highest_revenue_at_risk?.net_revenue_saved;
  $("deep-kpi-net").textContent = typeof netSaved === "number" ? `${cur}${netSaved.toLocaleString()}` : "--";
  $("deep-kpi-opt").textContent = s.optimal_targeting_pct ? `${s.optimal_targeting_pct}% (${cur}${Number(s.optimal_net_revenue_saved || 0).toLocaleString()})` : "--";

  const ablRows = data.ablation_reference || [];
  let tbl = `
    <table>
      <thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>Prec@10%</th><th>Log Loss</th><th>Brier</th></tr></thead>
      <tbody>`;
  for (const m of ablRows) {
    tbl += `
      <tr>
        <td><strong>${escapeHtml(m.model)}</strong></td>
        <td class="mono">${m.roc_auc.toFixed(4)}</td>
        <td class="mono">${m.pr_auc.toFixed(4)}</td>
        <td class="mono">${(m.precision_at_10 * 100).toFixed(1)}%</td>
        <td class="mono">${m.log_loss.toFixed(4)}</td>
        <td class="mono">${m.brier.toFixed(4)}</td>
      </tr>`;
  }
  tbl += `</tbody></table>`;
  $("deep-ablation-table").innerHTML = tbl;

  const playbooks = s.action_playbook_counts || {};
  const pbEl = $("deep-playbook-list");
  pbEl.innerHTML = Object.entries(playbooks)
    .map(([act, cnt]) => `<div class="playbook-row"><span>${escapeHtml(act)}</span><span class="playbook-count">${cnt} accounts</span></div>`)
    .join("") || '<div class="empty-state">No playbook counts yet.</div>';

  const charts = data.charts || [];
  $("deep-gallery-badge").textContent = `${charts.length} / 5 charts ready`;
  $("deep-gallery").innerHTML = charts
    .map((c) => `
      <div class="gallery-card">
        <div class="img-cap">${escapeHtml(c.title)}</div>
        <img src="${c.url}" alt="${escapeHtml(c.title)}" loading="lazy" />
      </div>`)
    .join("");
}

/* ===========================
   TAB 7: SIDE-BY-SIDE CODE
   =========================== */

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
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  document.querySelectorAll(".module-item[data-jump]").forEach((el) => {
    el.addEventListener("click", () => activateTab(el.dataset.jump));
  });
}

async function loadBlackwellTraining() {
  const res = await fetch("/api/blackwell/status");
  const data = await res.json();
  const clv = data.clv_report;
  const gpt = data.gpt_report;

  if (!clv && !gpt) {
    $("bw-status-line").innerHTML =
      "No Blackwell training reports yet. Run <code>.\\.venv\\Scripts\\python.exe run.py train-blackwell --target all</code> to train both models on your RTX PRO 4000 Blackwell.";
    return;
  }

  const devName = clv?.hardware?.device_name || gpt?.hardware?.device_name || "RTX PRO 4000 Blackwell";
  const prec = clv?.hardware?.precision || gpt?.hardware?.precision || "bfloat16";
  $("bw-status-line").innerHTML =
    `<strong>Trained on ${escapeHtml(devName)} (${escapeHtml(prec)} · TF32 Tensor Cores)</strong> — Checkpoints &amp; telemetry saved in <code>outputs/blackwell_training/</code>.`;

  if (clv) {
    const bestRow = clv.ablation[clv.ablation.length - 1];
    $("bw-clv-auc").textContent = bestRow.roc_auc.toFixed(4);
    $("bw-clv-meta").textContent = `${(clv.param_count / 1e6).toFixed(2)}M params · ${clv.samples_per_sec.toLocaleString()} samp/s · ${clv.peak_vram_mb} MB VRAM`;
    $("bw-clv-r2").textContent = `R² ${clv.clv_regression.r2.toFixed(4)}`;
    $("bw-clv-roi").textContent = `MAE ₹${clv.clv_regression.mae} · Top-10% Net Saved ₹${clv.business_roi.top_10pct_value_risk.net_saved.toLocaleString()}`;

    let tbl = `<table><thead><tr><th>Model</th><th>Device</th><th>ROC-AUC</th><th>PR-AUC</th><th>P@10%</th><th>Brier</th><th>Time</th></tr></thead><tbody>`;
    for (const r of clv.ablation) {
      tbl += `<tr><td><strong>${escapeHtml(r.model)}</strong></td><td class="mono">${escapeHtml(r.device)}</td><td class="mono">${r.roc_auc.toFixed(4)}</td><td class="mono">${r.pr_auc.toFixed(4)}</td><td class="mono">${(r.precision_at_10pct * 100).toFixed(1)}%</td><td class="mono">${r.brier_score.toFixed(4)}</td><td class="mono">${r.train_ms} ms</td></tr>`;
    }
    tbl += `</tbody></table>`;
    $("bw-ablation-table").innerHTML = tbl;
  }

  if (gpt) {
    $("bw-gpt-toks").textContent = `${(gpt.train_tok_per_sec / 1000).toFixed(1)}K tok/s`;
    $("bw-gpt-meta").textContent = `${gpt.achieved_tflops} TFLOP/s · ${gpt.train_seconds}s · infer ${gpt.infer_tok_per_sec} tok/s`;
    $("bw-gpt-vram").textContent = `${(gpt.param_count / 1e6).toFixed(1)}M · ${gpt.peak_vram_mb} MB`;
    $("bw-gpt-ppl").textContent = `Final Val Loss ${gpt.final_val_loss} · Perplexity ${gpt.final_perplexity}`;

    $("bw-gpt-gens").innerHTML = (gpt.generations || [])
      .map((g) => `<div class="gen-box"><div class="gen-box-head"><span>Prompt: "${escapeHtml(g.prompt)}"</span></div><div class="gen-text">${escapeHtml(g.prompt + g.completion)}</div></div>`)
      .join("");
  }

  const q3 = data.qwen3b_report;
  if (q3) {
    $("bw-qwen3b-badge").textContent = `DONE · Val PPL ${q3.final_val_ppl} · ${q3.peak_vram_gb} GB VRAM`;
    $("bw-qwen3b-summary").innerHTML =
      `<strong>${(q3.total_params / 1e9).toFixed(2)}B params</strong> (${(q3.trainable_params / 1e6).toFixed(1)}M LoRA r=${q3.lora_r}) · ` +
      `Rust 24-Core SFT: <strong>${q3.sft_examples.toLocaleString()} conversations</strong> · ` +
      `Val Loss: <strong>${q3.pretrained_val_loss} → ${q3.final_val_loss}</strong> (PPL <strong>${q3.final_val_ppl}</strong>) · ` +
      `Time: <strong>${(q3.train_seconds / 60).toFixed(2)} min</strong> · ` +
      `Merged <code>safetensors</code> ready for serving.`;
    $("bw-qwen3b-evals").innerHTML = (q3.evaluations || [])
      .map((ev) => `<div class="gen-box"><div class="gen-box-head"><span>Live Eval (${ev.infer_tok_per_sec} tok/s)</span></div><div class="gen-text"><strong>Q:</strong> ${escapeHtml(ev.question)}\n\n${escapeHtml(ev.answer)}</div></div>`)
      .join("");
  }

  const g500 = data.gpt500_report;
  if (g500) {
    const st = (g500.status || "done").toUpperCase();
    const stepDone = g500.step_done ?? g500.steps ?? 0;
    const stepsTot = g500.steps_total ?? g500.steps ?? 0;
    $("bw-500m-badge").textContent = `${st} · Step ${stepDone}/${stepsTot} · ${g500.peak_vram_gb} GB VRAM`;
    $("bw-500m-summary").innerHTML =
      `<strong>${(g500.param_count / 1e6).toFixed(2)}M params</strong> · ` +
      `<strong>${Number(g500.avg_tok_per_sec || 0).toLocaleString()} tok/s</strong> (${g500.achieved_tflops || 0} TFLOP/s) · ` +
      `Train Loss: <strong>${g500.initial_loss} → ${g500.final_loss}</strong> · ` +
      `Val Loss: <strong>${g500.final_val_loss || "--"}</strong> · ` +
      `Checkpoint: <code>${g500.checkpoint_mb ? g500.checkpoint_mb + " MB bf16" : "saving at interval..."}</code>`;
  }

  const charts = [];
  if (data.qwen3b_chart_url) charts.push({ title: "Rust-First Qwen2.5-3B-Instruct Blackwell bf16 LoRA Curves", url: data.qwen3b_chart_url });
  if (data.gpt500_chart_url) charts.push({ title: "500.83M Blackwell GPT Domain Training Curves", url: data.gpt500_chart_url });
  if (data.clv_chart_url) charts.push({ title: "Multi-Task CLV + Churn Blackwell Dashboard", url: data.clv_chart_url });
  if (data.gpt_chart_url) charts.push({ title: "Blackwell-Scaled 19M GPT Training Curves & Throughput", url: data.gpt_chart_url });
  $("bw-charts").innerHTML = charts
    .map((c) => `<div class="gallery-card"><div class="img-cap">${escapeHtml(c.title)}</div><img src="${c.url}" alt="${escapeHtml(c.title)}" /></div>`)
    .join("");
}

window.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  $("global-preset").addEventListener("change", (e) => {
    applyGptPreset(e.target.value);
    $("stress-preset").value = e.target.value === "rtx4000" ? "rtx4000" : "medium";
  });
  $("btn-run-clv").addEventListener("click", startClvBench);
  $("btn-race-gpt").addEventListener("click", startGptRace);
  $("btn-gen-only").addEventListener("click", startPromptGeneration);
  $("btn-run-stress").addEventListener("click", startStressTest);
  $("btn-run-bperag").addEventListener("click", startBpeRag);
  $("btn-refresh-deep").addEventListener("click", loadDeepClvPipeline);
  $("deep-dataset").addEventListener("change", loadDeepClvPipeline);
  $("btn-refresh-bw").addEventListener("click", loadBlackwellTraining);

  await loadSystemInfo();
  await loadBlackwellTraining();
  await loadDeepClvPipeline();
  await loadCodeComparisons();
  renderLossChart();
});
