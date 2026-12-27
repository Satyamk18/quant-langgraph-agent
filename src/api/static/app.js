/* ==========================================================================
   AlphaAgent Web UI Controller
   Zero-dependency, XSS-safe markdown rendering, SSE streaming, 6 workspaces.
   ========================================================================== */

(function () {
  "use strict";

  const VIEW_META = {
    copilot: {
      title: "Command Center",
      subtitle: "One-stop AI copilot for VaR, stress testing, strategy backtests, fundamentals & 10-K research",
    },
    risk: {
      title: "Portfolio Risk Lab",
      subtitle: "Deterministic 0-token VaR, ES, stress testing, correlation spike & Kupiec/Christoffersen backtest",
    },
    backtest: {
      title: "Strategy Backtest Studio",
      subtitle: "AST-linted sandbox execution with self-healing retries and adversarial CRO re-hedging",
    },
    fundamentals: {
      title: "Fundamentals & Health",
      subtitle: "Deterministic valuation, profitability, solvency ratios & Altman Z-Score audit",
    },
    filings: {
      title: "SEC 10-K Explorer",
      subtitle: "Semantic ChromaDB RAG search and filing ingestion (.md, .txt, .pdf)",
    },
    history: {
      title: "History & Telemetry",
      subtitle: "Persisted SQLite WAL threads, superstep checkpoints & OpenTelemetry trace waterfall",
    },
  };

  const state = {
    currentView: "copilot",
    activeThreadId: null,
    holdings: [
      { ticker: "AAPL", weight: 40 },
      { ticker: "GOOGL", weight: 35 },
      { ticker: "MSFT", weight: 25 },
    ],
    lastStatus: null,
    lastTraces: [],
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "").replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  function fmtUsd(val) {
    const n = Number(val || 0);
    return n < 0 ? `-$${Math.abs(Math.round(n)).toLocaleString()}` : `$${Math.round(n).toLocaleString()}`;
  }

  function showAlert(container, message, kind = "red") {
    if (!container) return;
    if (!message) {
      container.innerHTML = "";
      return;
    }
    container.innerHTML = `<div class="alert alert-${esc(kind)}">${esc(message)}</div>`;
  }

  /* Strict XSS-safe Markdown renderer (escapes HTML before formatting) */
  function renderMarkdownSafe(raw) {
    if (!raw) return "";
    const lines = esc(raw).replace(/\r\n/g, "\n").split("\n");
    let html = "";
    let inList = false;
    let inTable = false;
    let tableRows = [];

    const inlineFmt = (t) =>
      t
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>");

    const flushList = () => {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
    };
    const flushTable = () => {
      if (!inTable) return;
      if (tableRows.length) {
        html += "<table><thead><tr>";
        tableRows[0].forEach((cell) => { html += `<th>${inlineFmt(cell)}</th>`; });
        html += "</tr></thead><tbody>";
        for (let i = 1; i < tableRows.length; i++) {
          html += "<tr>";
          tableRows[i].forEach((cell) => { html += `<td>${inlineFmt(cell)}</td>`; });
          html += "</tr>";
        }
        html += "</tbody></table>";
      }
      inTable = false;
      tableRows = [];
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        flushList();
        flushTable();
        continue;
      }
      if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
        flushList();
        if (/^\|[\s:\-|]+\|$/.test(trimmed)) continue;
        inTable = true;
        tableRows.push(trimmed.slice(1, -1).split("|").map((c) => c.trim()));
        continue;
      } else {
        flushTable();
      }
      if (trimmed.startsWith("#### ")) {
        flushList();
        html += `<h4>${inlineFmt(trimmed.slice(5))}</h4>`;
      } else if (trimmed.startsWith("### ")) {
        flushList();
        html += `<h3>${inlineFmt(trimmed.slice(4))}</h3>`;
      } else if (trimmed.startsWith("## ")) {
        flushList();
        html += `<h2>${inlineFmt(trimmed.slice(3))}</h2>`;
      } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
        if (!inList) {
          html += "<ul>";
          inList = true;
        }
        html += `<li>${inlineFmt(trimmed.slice(2))}</li>`;
      } else {
        flushList();
        html += `<p>${inlineFmt(trimmed)}</p>`;
      }
    }
    flushList();
    flushTable();
    return html;
  }

  /* ==================== Navigation & Theme ==================== */
  function switchView(viewName) {
    if (!VIEW_META[viewName]) return;
    state.currentView = viewName;
    $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
    $("#pageTitle").textContent = VIEW_META[viewName].title;
    $("#pageSubtitle").textContent = VIEW_META[viewName].subtitle;
    $("#sidebar").classList.remove("open");
    if (viewName === "filings") loadFilings();
    if (viewName === "history") loadHistoryWorkspace();
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("alpha_theme", theme); } catch (_) {}
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = body.detail || body.error || `Request failed (${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return body;
  }

  async function refreshStatus() {
    try {
      const st = await apiJson("/api/v1/status");
      state.lastStatus = st;
      $("#dotLlm").className = `dot ${st.llm_configured ? "green" : "amber"}`;
      $("#statLlm").textContent = st.llm_configured ? st.llm_provider : "No Key";
      $("#dotDocker").className = `dot ${st.docker_available ? "green" : "amber"}`;
      $("#statDocker").textContent = st.docker_available ? "Docker" : "Local";
      $("#statFilings").textContent = String(st.filings_count ?? 0);
      const badge = $("#modeBadge");
      if (st.offline_default) {
        badge.textContent = "Offline Default";
        badge.className = "badge badge-amber";
      } else {
        badge.textContent = st.llm_configured ? `${st.model_name}` : "0-Token Mode";
        badge.className = `badge ${st.llm_configured ? "badge-green" : "badge-muted"}`;
      }
      const btBadge = $("#btSandboxBadge");
      if (btBadge) {
        btBadge.textContent = st.docker_available ? "Docker Sandbox Ready" : "AST + Local Subprocess";
        btBadge.className = `badge ${st.docker_available ? "badge-green" : "badge-amber"}`;
      }
    } catch (_) {
      $("#statLlm").textContent = "Offline";
    }
  }

  /* ==================== SSE Stream Helper ==================== */
  async function streamAgentRun({ query, threadId, resume = false, onEvent }) {
    const res = await fetch("/api/v1/agent/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, thread_id: threadId || null, resume }),
    });
    if (!res.ok || !res.body) {
      throw new Error(`Stream failed (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const chunk of parts) {
        const line = chunk.trim();
        if (!line.startsWith("data:")) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        try {
          onEvent(JSON.parse(jsonStr));
        } catch (_) {}
      }
    }
  }

  /* ==================== 1. COMMAND CENTER ==================== */
  function renderAgentStateCards(finalState, telemetry) {
    let html = "";

    // Portfolio Risk summary card
    if (finalState.portfolio_result) {
      const r = finalState.portfolio_result;
      const rev = finalState.portfolio_review || {};
      const status = rev.limit_status || "UNKNOWN";
      const cls = status === "WITHIN_LIMITS" ? "badge-green" : "badge-red";
      html += `<div class="card">
        <div class="card-header">
          <h3 class="card-title">Portfolio Risk Snapshot (${esc((r.meta.tickers || []).join(", "))})</h3>
          <span class="badge ${cls}">${esc(status)}</span>
        </div>
        <div class="grid grid-4">
          <div class="kpi"><div class="kpi-label">95% Param VaR</div><div class="kpi-val">${fmtUsd(r.var["0.95"].parametric)}</div></div>
          <div class="kpi"><div class="kpi-label">99% Hist VaR</div><div class="kpi-val">${fmtUsd(r.var["0.99"].historical)}</div></div>
          <div class="kpi"><div class="kpi-label">99% Hist ES</div><div class="kpi-val">${fmtUsd(r.var["0.99"].historical_es)}</div></div>
          <div class="kpi"><div class="kpi-label">Returns</div><div class="kpi-val">${Number(r.meta.n_returns || 0).toLocaleString()}</div></div>
        </div>
      </div>`;
    }

    // Backtest / Health Metrics card
    if (finalState.metrics && Object.keys(finalState.metrics).length) {
      const entries = Object.entries(finalState.metrics).filter(([, v]) => typeof v !== "object" || v === null);
      html += `<div class="card">
        <div class="card-header">
          <h3 class="card-title">Metrics Scorecard (${esc(finalState.ticker || "")})</h3>
          ${finalState.risk_review ? `<span class="badge ${finalState.risk_review.status === "APPROVED" ? "badge-green" : "badge-amber"}">${esc(finalState.risk_review.status)}</span>` : ""}
        </div>
        <div class="grid grid-4">
          ${entries.slice(0, 8).map(([k, v]) => `<div class="kpi"><div class="kpi-label">${esc(k.replace(/_/g, " "))}</div><div class="kpi-val" style="font-size:17px;">${esc(v)}</div></div>`).join("")}
        </div>
      </div>`;
    }

    // Equity Curve plot
    if (finalState.chart_url) {
      html += `<div class="card">
        <div class="card-header"><h3 class="card-title">Equity Curve</h3></div>
        <img class="plot-img" src="${esc(finalState.chart_url)}" alt="Equity curve chart" />
      </div>`;
    }

    // Portfolio Plots
    const pUrls = (finalState.portfolio_result && finalState.portfolio_result.artifact_urls) || {};
    const pKeys = Object.keys(pUrls);
    if (pKeys.length) {
      html += `<div class="card"><div class="card-header"><h3 class="card-title">Generated Risk Plots</h3></div>
        <div class="grid grid-3">${pKeys.map((k) => `<img class="plot-img" src="${esc(pUrls[k])}" alt="${esc(k)}" />`).join("")}</div>
      </div>`;
    }

    // RAG Sources
    if (Array.isArray(finalState.sources) && finalState.sources.length) {
      html += `<div class="card">
        <div class="card-header"><h3 class="card-title">SEC 10-K Citations</h3><span class="badge badge-accent">${finalState.sources.length} chunks</span></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th>Source</th><th>Ticker</th><th class="right">Score</th><th>Excerpt</th></tr></thead><tbody>
        ${finalState.sources.map((s) => `<tr>
          <td class="mono">${esc(s.source)}</td>
          <td><span class="badge badge-muted">${esc(s.ticker)}</span></td>
          <td class="right mono">${esc(s.score)}</td>
          <td style="color:var(--text-muted);">${esc((s.content || "").slice(0, 180))}...</td>
        </tr>`).join("")}
        </tbody></table></div>
      </div>`;
    }

    // Final Grounded Report
    if (finalState.final_report) {
      html += `<div class="card">
        <div class="card-header">
          <h3 class="card-title">Executive Report</h3>
          <span class="badge badge-muted mono">Tokens: ${Number((telemetry && telemetry.total_tokens) || 0).toLocaleString()}</span>
        </div>
        <div class="prose">${renderMarkdownSafe(finalState.final_report)}</div>
      </div>`;
    }

    return html;
  }

  async function runCopilot(resume = false) {
    const query = $("#copilotQuery").value.trim();
    if (!query && !resume) {
      showAlert($("#copilotAlert"), "Please enter a question for AlphaAgent.", "amber");
      return;
    }
    showAlert($("#copilotAlert"), "");
    const btn = $("#copilotRunBtn");
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> Running...`;

    $("#copilotProgressWrap").hidden = false;
    $("#copilotTimeline").innerHTML = `<div class="step-item"><div class="step-dot spin">…</div><div><div class="step-name">starting</div><div class="step-desc">Connecting to LangGraph workflow...</div></div></div>`;
    $("#copilotResults").innerHTML = "";
    $("#copilotIntentBadge").textContent = "running";
    $("#copilotDuration").textContent = "...";
    let firstNode = true;

    try {
      await streamAgentRun({
        query: query || "Resume persisted thread",
        threadId: state.activeThreadId,
        resume,
        onEvent(ev) {
          if (ev.event === "start") {
            state.activeThreadId = ev.thread_id;
            const tb = $("#copilotThreadBadge");
            tb.style.display = "inline-flex";
            tb.textContent = `thread: ${ev.thread_id}`;
          } else if (ev.event === "node_complete") {
            if (firstNode) {
              $("#copilotTimeline").innerHTML = "";
              firstNode = false;
            }
            const item = document.createElement("div");
            item.className = "step-item";
            item.innerHTML = `<div class="step-dot">✓</div><div><div class="step-name">${esc(ev.node)}</div><div class="step-desc">${esc(ev.summary)}</div></div>`;
            $("#copilotTimeline").appendChild(item);
          } else if (ev.event === "complete") {
            const fs = ev.final_state || {};
            const tel = ev.telemetry || {};
            $("#copilotIntentBadge").textContent = fs.intent || "done";
            $("#copilotDuration").textContent = `${tel.total_duration_ms || 0} ms`;
            $("#copilotMetaBody").innerHTML = `
              <div class="mono" style="font-size:12px;line-height:1.8;">
                <div>Thread: <strong>${esc(ev.thread_id)}</strong></div>
                <div>Trace ID: <strong>${esc(tel.trace_id || "-")}</strong></div>
                <div>LLM Calls: <strong>${tel.llm_calls ?? 0}</strong> | Tokens: <strong>${tel.total_tokens ?? 0}</strong></div>
                <div>Ticker: <strong>${esc(fs.ticker || "-")}</strong></div>
              </div>`;
            $("#copilotResults").innerHTML = renderAgentStateCards(fs, tel);
          } else if (ev.event === "error") {
            showAlert($("#copilotAlert"), ev.message || "Agent execution failed.", "red");
          }
        },
      });
    } catch (err) {
      showAlert($("#copilotAlert"), err.message, "red");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Analysis";
    }
  }

  /* ==================== 2. PORTFOLIO RISK LAB ==================== */
  function renderHoldingsEditor() {
    const list = $("#holdingsList");
    list.innerHTML = "";
    state.holdings.forEach((h, idx) => {
      const row = document.createElement("div");
      row.className = "holding-row";
      row.innerHTML = `
        <input type="text" value="${esc(h.ticker)}" placeholder="TICKER" data-h-ticker="${idx}" />
        <input type="number" value="${esc(h.weight)}" step="0.5" min="0" placeholder="%" data-h-weight="${idx}" />
        <button class="icon-btn" title="Remove" data-h-del="${idx}" style="width:32px;height:34px;">×</button>
      `;
      list.appendChild(row);
    });
    updateWeightSum();
  }

  function updateWeightSum() {
    const sum = state.holdings.reduce((acc, h) => acc + (parseFloat(h.weight) || 0), 0);
    const allBlank = state.holdings.every((h) => h.weight === "" || h.weight === null);
    const bar = $("#weightSumBar");
    const text = $("#weightSumText");
    if (allBlank) {
      bar.className = "weight-bar ok";
      text.textContent = "Equal weights";
      return;
    }
    const okPct = Math.abs(sum - 100) <= 0.01;
    const okFrac = Math.abs(sum - 1) <= 1e-5;
    bar.className = `weight-bar ${okPct || okFrac ? "ok" : "bad"}`;
    text.textContent = okFrac ? `${sum.toFixed(4)} (frac)` : `${sum.toFixed(2)}%${okPct ? "" : " (must = 100%)"}`;
  }

  function parseShocksInput(raw) {
    const s = raw.trim();
    if (!s) return null;
    const out = {};
    for (const part of s.split(",")) {
      if (!part.includes("=")) throw new Error(`Invalid shock '${part.trim()}'. Use TICKER=-0.15 format.`);
      const [k, v] = part.split("=", 2);
      const num = parseFloat(v.trim());
      if (Number.isNaN(num)) throw new Error(`Invalid numeric shock for ${k.trim()}.`);
      out[k.trim().toUpperCase()] = num;
    }
    return out;
  }

  function renderRiskOutput(data) {
    const r = data.result;
    const rev = data.review;
    const meta = r.meta;
    $("#riskEmpty").hidden = true;
    $("#riskOutput").hidden = false;

    const kpis = [
      { label: "95% Parametric VaR", val: fmtUsd(r.var["0.95"].parametric), sub: `${rev.metrics.var95_pct.toFixed(2)}% max method`, cls: rev.metrics.var95_pct > rev.limits.max_var95_pct ? "bad" : "ok" },
      { label: "99% Historical VaR", val: fmtUsd(r.var["0.99"].historical), sub: "Fat-tail empirical quantile", cls: "" },
      { label: "99% Historical ES", val: fmtUsd(r.var["0.99"].historical_es), sub: `${rev.metrics.es99_pct.toFixed(2)}% max method`, cls: rev.metrics.es99_pct > rev.limits.max_es99_pct ? "bad" : "ok" },
      { label: "Worst Stress Loss", val: `-${rev.metrics.worst_stress_loss_pct.toFixed(2)}%`, sub: `Limit ${rev.limits.max_stress_loss_pct.toFixed(2)}%`, cls: rev.metrics.worst_stress_loss_pct > rev.limits.max_stress_loss_pct ? "bad" : "ok" },
    ];
    $("#riskKpis").innerHTML = kpis.map((k) => `<div class="kpi ${k.cls}"><div class="kpi-label">${esc(k.label)}</div><div class="kpi-val">${esc(k.val)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`).join("");

    const vBadge = $("#riskVerdictBadge");
    vBadge.textContent = rev.limit_status;
    vBadge.className = `badge ${rev.limit_status === "WITHIN_LIMITS" ? "badge-green" : "badge-red"}`;

    const bars = [
      { label: "95% VaR (% of Value)", val: rev.metrics.var95_pct, lim: rev.limits.max_var95_pct },
      { label: "99% Expected Shortfall (% of Value)", val: rev.metrics.es99_pct, lim: rev.limits.max_es99_pct },
      { label: "Worst Stress Loss (% of Value)", val: rev.metrics.worst_stress_loss_pct, lim: rev.limits.max_stress_loss_pct },
    ];
    $("#riskLimitBars").innerHTML = bars.map((b) => {
      const pct = Math.min(100, (b.val / Math.max(0.01, b.lim)) * 100);
      const cls = b.val > b.lim ? "bad" : (pct > 80 ? "warn" : "ok");
      return `<div class="limit-item">
        <div class="limit-head"><span>${esc(b.label)}</span><span class="mono"><strong>${b.val.toFixed(2)}%</strong> / ${b.lim.toFixed(2)}%</span></div>
        <div class="limit-track"><div class="limit-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
      </div>`;
    }).join("");

    let warnHtml = "";
    if ((rev.violations || []).length) {
      warnHtml += `<div class="alert alert-red" style="margin-bottom:8px;"><strong>Violations:</strong> ${rev.violations.map(esc).join(" • ")}</div>`;
    }
    if ((rev.warnings || []).length) {
      warnHtml += `<div class="alert alert-amber" style="margin-bottom:0;"><strong>Model-Risk Warnings:</strong> ${rev.warnings.map(esc).join(" • ")}</div>`;
    }
    $("#riskWarnings").innerHTML = warnHtml;

    $("#corrSub").textContent = r.correlation_spike.skipped
      ? "Single asset"
      : `Avg ρ=${Number(r.correlation_spike.baseline_avg_corr).toFixed(2)} → ${Number(r.correlation_spike.rho).toFixed(2)}`;
    $("#btSub").textContent = r.backtest.skipped ? "Skipped" : `${r.backtest.window}d rolling window`;
    $("#riskSampleInfo").textContent = `${meta.data_start} → ${meta.data_end} | ${meta.n_returns} returns | ${meta.data_source}`;

    AlphaCharts.renderVarBarChart($("#chartVar"), r);
    AlphaCharts.renderStressChart($("#chartStress"), r);
    AlphaCharts.renderCorrelationHeatmap($("#chartCorr"), r.baseline_correlation);
    AlphaCharts.renderBreachesByYearChart($("#chartBreaches"), r.backtest);

    $("#riskTablesMd").innerHTML = renderMarkdownSafe(data.deterministic_tables_md || "");
  }

  async function runRiskLab() {
    showAlert($("#riskAlert"), "");
    const btn = $("#riskRunBtn");
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> Computing...`;
    try {
      const tickers = state.holdings.map((h) => h.ticker.trim().toUpperCase()).filter(Boolean);
      const rawWeights = state.holdings.map((h) => h.weight);
      const hasAnyWeight = rawWeights.some((w) => w !== "" && w !== null && w !== undefined);
      const weights = hasAnyWeight ? rawWeights.map((w) => parseFloat(w)) : null;
      const shocks = parseShocksInput($("#riskShocks").value);

      const data = await apiJson("/api/v1/risk/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tickers,
          weights,
          portfolio_value: parseFloat($("#riskValue").value) || 1_000_000,
          lookback_years: parseInt($("#riskLookback").value, 10) || 5,
          corr_rho: parseFloat($("#riskRho").value),
          shocks,
          offline: $("#riskOffline").checked,
          include_plots: $("#riskSavePlots").checked,
        }),
      });
      renderRiskOutput(data);
    } catch (err) {
      showAlert($("#riskAlert"), err.message, "red");
    } finally {
      btn.disabled = false;
      btn.textContent = "Compute VaR & Stress Test";
    }
  }

  /* ==================== 3. STRATEGY BACKTEST STUDIO ==================== */
  const BT_PRESETS = {
    sma: (t, p) => `Test a 20 and 50 SMA crossover strategy on ${t} for the last ${p}`,
    rsi: (t, p) => `Backtest an RSI oversold (<30) buy and overbought (>70) sell strategy on ${t} for the last ${p}`,
    macd: (t, p) => `Simulate a MACD histogram crossover strategy on ${t} using ${p} of daily data`,
    bb: (t, p) => `Test a Bollinger Bands breakout strategy on ${t} over the last ${p}`,
  };

  async function runBacktestStudio() {
    const prompt = $("#btPrompt").value.trim();
    if (!prompt) return;
    showAlert($("#btAlert"), "");
    const btn = $("#btRunBtn");
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> Executing...`;
    $("#btOutput").innerHTML = `<div class="card"><div class="timeline" id="btTimeline"></div></div>`;

    try {
      await streamAgentRun({
        query: prompt,
        onEvent(ev) {
          if (ev.event === "node_complete") {
            const tl = $("#btTimeline");
            if (tl) {
              const row = document.createElement("div");
              row.className = "step-item";
              row.innerHTML = `<div class="step-dot">✓</div><div><div class="step-name">${esc(ev.node)}</div><div class="step-desc">${esc(ev.summary)}</div></div>`;
              tl.appendChild(row);
            }
          } else if (ev.event === "complete") {
            const fs = ev.final_state || {};
            let html = renderAgentStateCards(fs, ev.telemetry);
            if (fs.code) {
              html += `<div class="card">
                <div class="card-header"><h3 class="card-title">Generated Strategy Script</h3><button class="btn btn-sm" id="copyBtCodeBtn">Copy Code</button></div>
                <pre class="code-block"><code>${esc(fs.code)}</code></pre>
              </div>`;
            }
            $("#btOutput").innerHTML = html;
            const copyBtn = $("#copyBtCodeBtn");
            if (copyBtn) {
              copyBtn.onclick = () => navigator.clipboard && navigator.clipboard.writeText(fs.code);
            }
          } else if (ev.event === "error") {
            showAlert($("#btAlert"), ev.message, "red");
          }
        },
      });
    } catch (err) {
      showAlert($("#btAlert"), err.message, "red");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Sandboxed Backtest";
    }
  }

  /* ==================== 4. FUNDAMENTALS & HEALTH ==================== */
  async function runFundamentals(tickerOverride) {
    const ticker = (tickerOverride || $("#fundTicker").value).trim().toUpperCase();
    if (!ticker) return;
    $("#fundTicker").value = ticker;
    showAlert($("#fundAlert"), "");
    const btn = $("#fundRunBtn");
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> Auditing...`;

    try {
      const d = await apiJson(`/api/v1/fundamentals/${encodeURIComponent(ticker)}`);
      $("#fundEmpty").hidden = true;
      $("#fundOutput").hidden = false;
      const val = d.valuation || {};
      const prof = d.profitability || {};
      const solv = d.solvency_and_liquidity || {};
      const z = d.altman_z_score || {};
      const fmtNum = (x) => (x === null || x === undefined ? "N/A" : Number(x).toFixed(2));
      const mcap = d.market_cap ? `$${(Number(d.market_cap) / 1e9).toFixed(2)}B` : "N/A";

      $("#fundOutput").innerHTML = `
        <div class="grid grid-4" style="margin-bottom:16px;">
          <div class="kpi"><div class="kpi-label">${esc(d.symbol)} Price</div><div class="kpi-val">$${Number(d.current_price || 0).toFixed(2)}</div><div class="kpi-sub">${esc(d.company_name)}</div></div>
          <div class="kpi"><div class="kpi-label">Market Cap</div><div class="kpi-val">${esc(mcap)}</div><div class="kpi-sub">${esc(d.sector)}</div></div>
          <div class="kpi"><div class="kpi-label">Trailing P/E</div><div class="kpi-val">${fmtNum(val.trailing_pe)}</div><div class="kpi-sub">Forward: ${fmtNum(val.forward_pe)}</div></div>
          <div class="kpi"><div class="kpi-label">Altman Z-Score</div><div class="kpi-val">${z.score != null ? esc(z.score) : "N/A"}</div><div class="kpi-sub">${esc(z.status || "")}</div></div>
        </div>
        <div class="grid grid-3">
          <div class="card">
            <div class="card-header"><h3 class="card-title">Altman Z Bankruptcy Gauge</h3></div>
            <div id="altmanGaugeBox"></div>
          </div>
          <div class="card">
            <div class="card-header"><h3 class="card-title">Valuation &amp; Profitability</h3></div>
            <table class="data-table"><tbody>
              <tr><td>Price / Book</td><td class="right mono">${fmtNum(val.price_to_book)}</td></tr>
              <tr><td>EV / EBITDA</td><td class="right mono">${fmtNum(val.ev_to_ebitda)}</td></tr>
              <tr><td>Gross Margin</td><td class="right mono">${esc(prof.gross_margin)}</td></tr>
              <tr><td>Operating Margin</td><td class="right mono">${esc(prof.operating_margin)}</td></tr>
              <tr><td>Net Margin</td><td class="right mono">${esc(prof.net_profit_margin)}</td></tr>
              <tr><td>ROE / ROA</td><td class="right mono">${esc(prof.roe)} / ${esc(prof.roa)}</td></tr>
            </tbody></table>
          </div>
          <div class="card">
            <div class="card-header"><h3 class="card-title">Solvency &amp; Liquidity</h3></div>
            <table class="data-table"><tbody>
              <tr><td>Current Ratio</td><td class="right mono">${esc(solv.current_ratio)}</td></tr>
              <tr><td>Quick Ratio</td><td class="right mono">${esc(solv.quick_ratio)}</td></tr>
              <tr><td>Debt / Equity</td><td class="right mono">${esc(solv.debt_to_equity)}</td></tr>
              <tr><td>Total Debt</td><td class="right mono">${esc(solv.total_debt)}</td></tr>
              <tr><td>Total Cash</td><td class="right mono">${esc(solv.total_cash)}</td></tr>
              <tr><td>Free Cash Flow</td><td class="right mono">${esc(solv.free_cash_flow)}</td></tr>
            </tbody></table>
          </div>
        </div>`;
      AlphaCharts.renderAltmanGauge($("#altmanGaugeBox"), z.score, z.status);
    } catch (err) {
      showAlert($("#fundAlert"), err.message, "red");
    } finally {
      btn.disabled = false;
      btn.textContent = "Audit Company";
    }
  }

  /* ==================== 5. SEC 10-K EXPLORER ==================== */
  async function loadFilings() {
    try {
      const data = await apiJson("/api/v1/filings");
      const files = data.filings || [];
      if (!files.length) {
        $("#filingsTableWrap").innerHTML = `<div class="empty-state"><strong>No filings found</strong>Upload a .md, .txt, or .pdf filing above.</div>`;
        return;
      }
      $("#filingsTableWrap").innerHTML = `<table class="data-table"><thead><tr><th>Filename</th><th>Ticker</th><th class="right">Size</th><th>Type</th></tr></thead><tbody>
        ${files.map((f) => `<tr>
          <td class="mono">${esc(f.filename)}</td>
          <td><span class="badge badge-accent">${esc(f.ticker)}</span></td>
          <td class="right mono">${(f.size_bytes / 1024).toFixed(1)} KB</td>
          <td class="mono">${esc(f.extension)}</td>
        </tr>`).join("")}
      </tbody></table>`;
    } catch (err) {
      $("#filingsTableWrap").innerHTML = `<div class="alert alert-red">${esc(err.message)}</div>`;
    }
  }

  async function runRagSearch() {
    const query = $("#ragQuery").value.trim();
    if (!query) return;
    showAlert($("#ragAlert"), "");
    const btn = $("#ragSearchBtn");
    btn.disabled = true;
    try {
      const data = await apiJson("/api/v1/filings/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          ticker: $("#ragTicker").value,
          top_k: parseInt($("#ragTopK").value, 10) || 4,
        }),
      });
      const sources = data.sources || [];
      if (!sources.length) {
        $("#ragResults").innerHTML = `<div class="card empty-state"><strong>No matching excerpts</strong>Try broadening the query or selecting All Filings.</div>`;
        return;
      }
      $("#ragResults").innerHTML = sources.map((s, i) => `
        <div class="card">
          <div class="card-header">
            <div><span class="badge badge-muted">#${i + 1}</span> <strong class="mono">${esc(s.source)}</strong> <span class="badge badge-accent">${esc(s.ticker)}</span></div>
            <span class="badge badge-green mono">Score ${esc(s.score)}</span>
          </div>
          <div class="prose" style="color:var(--text-muted);">${esc(s.content)}</div>
        </div>`).join("");
    } catch (err) {
      showAlert($("#ragAlert"), err.message, "red");
    } finally {
      btn.disabled = false;
    }
  }

  async function uploadFilingFile(file) {
    if (!file) return;
    const statusEl = $("#uploadStatus");
    showAlert(statusEl, `Uploading ${file.name}...`, "accent");
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/v1/filings/upload", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      if (data.ingested) {
        showAlert(statusEl, `Indexed ${data.filename} (${data.chunks_indexed} chunks).`, "green");
      } else {
        showAlert(statusEl, `Saved ${data.filename}, but vector indexing failed: ${data.ingest_error}`, "amber");
      }
      loadFilings();
      refreshStatus();
    } catch (err) {
      showAlert(statusEl, err.message, "red");
    }
  }

  /* ==================== 6. HISTORY & TELEMETRY ==================== */
  async function loadHistoryWorkspace() {
    await Promise.all([loadOpsCards(), loadThreads(), loadTraces()]);
  }

  async function loadOpsCards() {
    await refreshStatus();
    const st = state.lastStatus;
    if (!st) return;
    const lim = st.limits || {};
    const obs = st.observability || {};
    $("#opsCards").innerHTML = `
      <div class="card">
        <div class="kpi-label">CRO Limits</div>
        <div class="mono" style="margin-top:8px;font-size:12.5px;line-height:1.9;">
          <div>95% VaR Max: <strong>${lim.max_var95_pct}%</strong></div>
          <div>99% ES Max: <strong>${lim.max_es99_pct}%</strong></div>
          <div>Stress Loss Max: <strong>${lim.max_stress_loss_pct}%</strong></div>
        </div>
      </div>
      <div class="card">
        <div class="kpi-label">Telemetry Exporters</div>
        <div class="mono" style="margin-top:8px;font-size:12.5px;line-height:1.9;">
          <div>JSONL: <strong>${obs.local_jsonl_traces ? "Active" : "Off"}</strong></div>
          <div>OTLP: <strong>${obs.otlp_endpoint ? "Configured" : "Off"}</strong></div>
          <div>LangSmith: <strong>${obs.langsmith_enabled ? "Enabled" : "Off"}</strong></div>
        </div>
      </div>
      <div class="card">
        <div class="kpi-label">Runtime Posture</div>
        <div class="mono" style="margin-top:8px;font-size:12.5px;line-height:1.9;">
          <div>Provider: <strong>${esc(st.llm_provider)}</strong></div>
          <div>Model: <strong>${esc(st.model_name)}</strong></div>
          <div>Sandbox: <strong>${st.docker_available ? "Docker" : "AST + Local"}</strong></div>
        </div>
      </div>`;
  }

  async function loadThreads() {
    try {
      const data = await apiJson("/api/v1/threads?limit=25");
      const threads = data.threads || [];
      if (!threads.length) {
        $("#threadsTableWrap").innerHTML = `<div class="empty-state"><strong>No persisted threads yet</strong>Run a query in Command Center to create a checkpointed thread.</div>`;
        return;
      }
      $("#threadsTableWrap").innerHTML = `<table class="data-table">
        <thead><tr><th>Thread ID</th><th>Steps</th><th>Intent / Ticker</th><th>Query</th><th class="right">Actions</th></tr></thead>
        <tbody>
          ${threads.map((t) => `<tr>
            <td class="mono">${esc(t.thread_id)}</td>
            <td class="mono">${esc(t.supersteps)}</td>
            <td><span class="badge badge-accent">${esc(t.intent || "-")}</span> <span class="mono">${esc(t.ticker || "")}</span></td>
            <td style="color:var(--text-muted);">${esc((t.query || "").slice(0, 60))}</td>
            <td class="right" style="white-space:nowrap;">
              <button class="btn btn-sm" data-th-inspect="${esc(t.thread_id)}">Inspect</button>
              <button class="btn btn-sm" data-th-resume="${esc(t.thread_id)}">Open</button>
              <button class="btn btn-sm btn-danger" data-th-del="${esc(t.thread_id)}">Delete</button>
            </td>
          </tr>`).join("")}
        </tbody></table>`;
    } catch (err) {
      $("#threadsTableWrap").innerHTML = `<div class="alert alert-red">${esc(err.message)}</div>`;
    }
  }

  async function inspectThread(threadId) {
    try {
      const data = await apiJson(`/api/v1/threads/${encodeURIComponent(threadId)}/history`);
      $("#threadDetailCard").hidden = false;
      $("#threadDetailTitle").textContent = `Checkpoints: ${threadId}`;
      $("#threadDetailBody").innerHTML = `<table class="data-table"><thead><tr><th>Step</th><th>Checkpoint ID</th><th>Source → Next</th><th>Intent</th></tr></thead><tbody>
        ${(data.snapshots || []).map((s) => `<tr>
          <td class="mono">${esc(s.step)}</td>
          <td class="mono">${esc(s.checkpoint_id)}</td>
          <td class="mono">${esc(s.source)} → ${esc((s.next || []).join(", ") || "END")}</td>
          <td><span class="badge badge-muted">${esc(s.intent || "-")}</span></td>
        </tr>`).join("")}
      </tbody></table>`;
    } catch (err) {
      showAlert($("#threadDetailBody"), err.message, "red");
    }
  }

  async function loadTraces(traceId = "") {
    try {
      const url = traceId ? `/api/v1/telemetry/traces?trace_id=${encodeURIComponent(traceId)}` : "/api/v1/telemetry/traces";
      const data = await apiJson(url);
      const traces = data.traces || [];
      const spans = data.spans || [];

      if (!traceId) {
        const sel = $("#traceFilterSelect");
        sel.innerHTML = `<option value="">All recent traces (${traces.length})</option>` +
          traces.map((t) => `<option value="${esc(t.trace_id)}">${esc(t.root_name)} • ${t.duration_ms}ms (${esc(t.trace_id.slice(0, 8))})</option>`).join("");
      }

      if (!spans.length) {
        $("#traceWaterfall").innerHTML = `<div class="empty-state"><strong>No spans recorded yet</strong>Run a VaR calculation or agent query to emit traces to <code>data/traces.jsonl</code>.</div>`;
        return;
      }

      const activeTrace = traceId ? spans : spans.slice(-30);
      const minStart = Math.min(...activeTrace.map((s) => Number(s.start_time_ns || 0)));
      const maxEnd = Math.max(...activeTrace.map((s) => Number(s.end_time_ns || s.start_time_ns || 0)));
      const totalSpanNs = Math.max(1, maxEnd - minStart);

      $("#traceWaterfall").innerHTML = activeTrace.map((s) => {
        const leftPct = ((Number(s.start_time_ns || 0) - minStart) / totalSpanNs) * 100;
        const widthPct = Math.max(1.5, ((Number(s.end_time_ns || 0) - Number(s.start_time_ns || 0)) / totalSpanNs) * 100);
        const isErr = s.status === "ERROR";
        const tokens = (s.attributes || {})["gen_ai.usage.total_tokens"];
        return `<div class="wf-row" title="${esc(s.name)} • ${s.duration_ms}ms${tokens ? ` • ${tokens} tokens` : ""}">
          <div class="wf-name">${s.parent_span_id ? "↳ " : ""}${esc(s.name)}</div>
          <div class="wf-track"><div class="wf-bar ${isErr ? "err" : ""}" style="left:${leftPct.toFixed(1)}%;width:${Math.min(100 - leftPct, widthPct).toFixed(1)}%"></div></div>
          <div class="right mono">${Number(s.duration_ms || 0).toFixed(1)} ms</div>
        </div>`;
      }).join("");
    } catch (err) {
      $("#traceWaterfall").innerHTML = `<div class="alert alert-red">${esc(err.message)}</div>`;
    }
  }

  /* ==================== Event Wiring ==================== */
  function bindEvents() {
    $$(".nav-btn").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
    $("#mobileMenuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));

    $("#themeToggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      applyTheme(cur === "dark" ? "light" : "dark");
    });

    // Command Center
    $$("[data-copilot-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => { $("#copilotQuery").value = btn.dataset.copilotPrompt; });
    });
    $("#copilotRunBtn").addEventListener("click", () => runCopilot(false));
    $("#copilotClearBtn").addEventListener("click", () => {
      state.activeThreadId = null;
      $("#copilotThreadBadge").style.display = "none";
      $("#copilotProgressWrap").hidden = true;
      $("#copilotResults").innerHTML = "";
      showAlert($("#copilotAlert"), "");
    });

    // Portfolio Risk Lab
    $("#holdingsList").addEventListener("input", (e) => {
      if (e.target.dataset.hTicker !== undefined) {
        state.holdings[Number(e.target.dataset.hTicker)].ticker = e.target.value.toUpperCase();
      }
      if (e.target.dataset.hWeight !== undefined) {
        state.holdings[Number(e.target.dataset.hWeight)].weight = e.target.value;
        updateWeightSum();
      }
    });
    $("#holdingsList").addEventListener("click", (e) => {
      const idx = e.target.dataset.hDel;
      if (idx !== undefined && state.holdings.length > 1) {
        state.holdings.splice(Number(idx), 1);
        renderHoldingsEditor();
      }
    });
    $("#addHoldingBtn").addEventListener("click", () => {
      if (state.holdings.length >= 10) return;
      state.holdings.push({ ticker: "", weight: "" });
      renderHoldingsEditor();
    });
    $("#presetBig3").addEventListener("click", () => {
      state.holdings = [{ ticker: "AAPL", weight: 40 }, { ticker: "GOOGL", weight: 35 }, { ticker: "MSFT", weight: 25 }];
      renderHoldingsEditor();
    });
    $("#presetEqual2").addEventListener("click", () => {
      state.holdings = [{ ticker: "AAPL", weight: 50 }, { ticker: "MSFT", weight: 50 }];
      renderHoldingsEditor();
    });
    $("#presetSingle").addEventListener("click", () => {
      state.holdings = [{ ticker: "AAPL", weight: 100 }];
      renderHoldingsEditor();
    });
    $("#riskValue").addEventListener("input", (e) => { $("#valDisplay").textContent = fmtUsd(e.target.value); });
    $("#riskLookback").addEventListener("input", (e) => { $("#lookbackDisplay").textContent = `${e.target.value} yrs`; });
    $("#riskRho").addEventListener("input", (e) => { $("#rhoDisplay").textContent = Number(e.target.value).toFixed(2); });
    $("#riskRunBtn").addEventListener("click", runRiskLab);

    // Backtest Studio
    $$("[data-bt-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const fn = BT_PRESETS[btn.dataset.btPreset];
        const t = ($("#btTicker").value || "NVDA").trim().toUpperCase();
        const p = $("#btPeriod").value || "2 years";
        $("#btPrompt").value = fn(t, p);
      });
    });
    $("#btRunBtn").addEventListener("click", runBacktestStudio);

    // Fundamentals
    $("#fundRunBtn").addEventListener("click", () => runFundamentals());
    $("#fundTicker").addEventListener("keydown", (e) => { if (e.key === "Enter") runFundamentals(); });
    $$("[data-fund-t]").forEach((b) => b.addEventListener("click", () => runFundamentals(b.dataset.fundT)));
    $("#fundMemoBtn").addEventListener("click", () => {
      const t = ($("#fundTicker").value || "AAPL").trim().toUpperCase();
      switchView("copilot");
      $("#copilotQuery").value = `Evaluate the financial health, solvency ratios, and Altman Z-score of ${t}`;
      runCopilot(false);
    });

    // Filings
    $("#ragSearchBtn").addEventListener("click", runRagSearch);
    $("#ragAskBtn").addEventListener("click", () => {
      const q = $("#ragQuery").value.trim();
      if (!q) return;
      switchView("copilot");
      $("#copilotQuery").value = q;
      runCopilot(false);
    });
    $("#refreshFilingsBtn").addEventListener("click", loadFilings);
    const dz = $("#filingDropzone");
    const fi = $("#filingFileInput");
    dz.addEventListener("click", () => fi.click());
    fi.addEventListener("change", () => uploadFilingFile(fi.files[0]));
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("drag");
      uploadFilingFile(e.dataTransfer.files[0]);
    });

    // History & Telemetry
    $("#refreshHistoryBtn").addEventListener("click", loadHistoryWorkspace);
    $("#refreshTracesBtn").addEventListener("click", () => loadTraces($("#traceFilterSelect").value));
    $("#traceFilterSelect").addEventListener("change", (e) => loadTraces(e.target.value));
    $("#closeThreadDetailBtn").addEventListener("click", () => { $("#threadDetailCard").hidden = true; });
    $("#threadsTableWrap").addEventListener("click", async (e) => {
      const insp = e.target.dataset.thInspect;
      const resId = e.target.dataset.thResume;
      const delId = e.target.dataset.thDel;
      if (insp) inspectThread(insp);
      if (resId) {
        state.activeThreadId = resId;
        switchView("copilot");
        $("#copilotThreadBadge").style.display = "inline-flex";
        $("#copilotThreadBadge").textContent = `thread: ${resId}`;
        runCopilot(true);
      }
      if (delId) {
        await apiJson(`/api/v1/threads/${encodeURIComponent(delId)}`, { method: "DELETE" });
        loadThreads();
      }
    });

    // Ctrl+K Quick Ticker Modal
    const openModal = () => { $("#cmdModal").classList.add("open"); $("#cmdTickerInput").focus(); };
    const closeModal = () => { $("#cmdModal").classList.remove("open"); };
    $("#cmdTrigger").addEventListener("click", openModal);
    $("#cmdCloseBtn").addEventListener("click", closeModal);
    $("#cmdModal").addEventListener("click", (e) => { if (e.target.id === "cmdModal") closeModal(); });
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openModal();
      } else if (e.key === "Escape") {
        closeModal();
      }
    });
    $("#cmdToFundBtn").addEventListener("click", () => {
      const t = $("#cmdTickerInput").value.trim().toUpperCase();
      if (!t) return;
      closeModal();
      switchView("fundamentals");
      runFundamentals(t);
    });
    $("#cmdToRiskBtn").addEventListener("click", () => {
      const t = $("#cmdTickerInput").value.trim().toUpperCase();
      if (!t) return;
      closeModal();
      if (!state.holdings.some((h) => h.ticker === t) && state.holdings.length < 10) {
        state.holdings.push({ ticker: t, weight: "" });
        renderHoldingsEditor();
      }
      switchView("risk");
    });
  }

  function init() {
    try {
      const saved = localStorage.getItem("alpha_theme");
      if (saved === "light" || saved === "dark") applyTheme(saved);
    } catch (_) {}
    renderHoldingsEditor();
    bindEvents();
    refreshStatus();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
