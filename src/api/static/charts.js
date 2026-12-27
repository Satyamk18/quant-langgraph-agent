/* ==========================================================================
   AlphaAgent Lightweight Zero-Dependency SVG Charts
   High-DPI, responsive, dark/light theme aware via CSS variables.
   ========================================================================== */

(function (global) {
  "use strict";

  function fmtUsdShort(n) {
    const abs = Math.abs(n);
    const sign = n < 0 ? "-" : "";
    if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(2)}M`;
    if (abs >= 1e3) return `${sign}$${(abs / 1e3).toFixed(1)}k`;
    return `${sign}$${Math.round(abs).toLocaleString()}`;
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  function renderVarBarChart(el, result) {
    if (!el || !result || !result.var) return;
    const methods = [
      { key: "historical", label: "Hist VaR" },
      { key: "parametric", label: "Param VaR" },
      { key: "monte_carlo", label: "MC VaR" },
      { key: "parametric_es", label: "Param ES" },
      { key: "historical_es", label: "Hist ES" },
    ];
    const r95 = result.var["0.95"] || {};
    const r99 = result.var["0.99"] || {};
    const maxVal = Math.max(
      1,
      ...methods.map((m) => Math.max(Number(r95[m.key] || 0), Number(r99[m.key] || 0)))
    ) * 1.15;

    const W = 560, H = 250, padL = 58, padR = 16, padT = 26, padB = 46;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const groupW = plotW / methods.length;
    const barW = Math.min(26, groupW * 0.34);

    let gridSvg = "";
    for (let i = 0; i <= 4; i++) {
      const val = (maxVal * i) / 4;
      const y = padT + plotH - (plotH * i) / 4;
      gridSvg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="${i === 0 ? "" : "3,3"}"/>`;
      gridSvg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="var(--text-dim)" font-family="var(--font-mono)">${fmtUsdShort(val)}</text>`;
    }

    let barsSvg = "";
    methods.forEach((m, idx) => {
      const cx = padL + groupW * idx + groupW / 2;
      const v95 = Number(r95[m.key] || 0);
      const v99 = Number(r99[m.key] || 0);
      const h95 = (v95 / maxVal) * plotH;
      const h99 = (v99 / maxVal) * plotH;
      const y95 = padT + plotH - h95;
      const y99 = padT + plotH - h99;

      barsSvg += `<g>
        <rect x="${cx - barW - 2}" y="${y95}" width="${barW}" height="${h95}" rx="4" fill="var(--accent)">
          <title>${esc(m.label)} 95%: $${Math.round(v95).toLocaleString()}</title>
        </rect>
        <text x="${cx - barW / 2 - 2}" y="${y95 - 5}" text-anchor="middle" font-size="9" fill="var(--text-muted)" font-family="var(--font-mono)">${fmtUsdShort(v95)}</text>
        <rect x="${cx + 2}" y="${y99}" width="${barW}" height="${h99}" rx="4" fill="var(--accent-2)">
          <title>${esc(m.label)} 99%: $${Math.round(v99).toLocaleString()}</title>
        </rect>
        <text x="${cx + barW / 2 + 2}" y="${y99 - 5}" text-anchor="middle" font-size="9" fill="var(--text-muted)" font-family="var(--font-mono)">${fmtUsdShort(v99)}</text>
        <text x="${cx}" y="${H - 18}" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">${esc(m.label)}</text>
      </g>`;
    });

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="1-Day VaR and ES Comparison">
      <g transform="translate(${padL}, 10)">
        <rect x="0" y="-7" width="10" height="10" rx="2" fill="var(--accent)"/>
        <text x="15" y="2" font-size="10.5" fill="var(--text-muted)">95% Confidence</text>
        <rect x="115" y="-7" width="10" height="10" rx="2" fill="var(--accent-2)"/>
        <text x="130" y="2" font-size="10.5" fill="var(--text-muted)">99% Confidence</text>
      </g>
      ${gridSvg}${barsSvg}
    </svg>`;
  }

  function renderStressChart(el, result) {
    if (!el || !result) return;
    const rows = (result.scenarios || []).map((s) => ({
      label: s.name,
      pnl: Number(s.pnl || 0),
      pct: Number(s.pnl_pct || 0),
      color: Number(s.pnl || 0) < 0 ? "var(--red)" : "var(--green)",
    }));
    const corr = result.correlation_spike;
    if (corr && !corr.skipped && corr.stressed_var && corr.stressed_var["0.95"] != null) {
      const sv = -Number(corr.stressed_var["0.95"]);
      rows.push({
        label: `Corr Spike (ρ=${Number(corr.rho).toFixed(2)}) 95% VaR`,
        pnl: sv,
        pct: (sv / Number(result.meta.portfolio_value || 1)) * 100,
        color: "var(--amber)",
      });
    }
    if (!rows.length) {
      el.innerHTML = `<div class="empty-state">No stress scenarios.</div>`;
      return;
    }

    const maxAbs = Math.max(1, ...rows.map((r) => Math.abs(r.pnl)));
    const rowH = 44;
    const W = 520, H = rows.length * rowH + 20;
    const barAreaX = 200, barAreaW = 225;

    let body = "";
    rows.forEach((r, i) => {
      const y = 12 + i * rowH;
      const bw = Math.max(6, (Math.abs(r.pnl) / maxAbs) * barAreaW);
      body += `<g>
        <text x="0" y="${y + 18}" font-size="11.5" fill="var(--text-muted)">${esc(r.label.slice(0, 30))}</text>
        <rect x="${barAreaX}" y="${y + 5}" width="${barAreaW}" height="18" rx="4" fill="var(--bg-input)" stroke="var(--border)"/>
        <rect x="${barAreaX}" y="${y + 5}" width="${bw}" height="18" rx="4" fill="${r.color}">
          <title>${esc(r.label)}: $${Math.round(r.pnl).toLocaleString()} (${r.pct.toFixed(2)}%)</title>
        </rect>
        <text x="${barAreaX + barAreaW + 10}" y="${y + 18}" font-size="11" fill="var(--text)" font-family="var(--font-mono)">${fmtUsdShort(r.pnl)}</text>
      </g>`;
    });
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Stress Scenario Impact">${body}</svg>`;
  }

  function renderCorrelationHeatmap(el, corrData) {
    if (!el || !corrData || !corrData.tickers || !corrData.matrix) return;
    const tickers = corrData.tickers;
    const mat = corrData.matrix;
    const cols = tickers.length + 1;
    let html = `<div class="heatmap-grid" style="grid-template-columns: 62px repeat(${tickers.length}, minmax(0, 1fr));">`;
    html += `<div></div>`;
    tickers.forEach((t) => { html += `<div class="hm-hdr">${esc(t)}</div>`; });
    for (let i = 0; i < tickers.length; i++) {
      html += `<div class="hm-hdr" style="text-align:right;padding-right:8px;align-self:center;">${esc(tickers[i])}</div>`;
      for (let j = 0; j < tickers.length; j++) {
        const val = Number(mat[i][j]);
        const clamped = Math.max(-1, Math.min(1, val));
        let bg, fg;
        if (clamped >= 0) {
          const alpha = 0.14 + clamped * 0.66;
          bg = `rgba(56, 189, 248, ${alpha.toFixed(2)})`;
          fg = clamped > 0.55 ? "#0b0f14" : "var(--text)";
        } else {
          const alpha = 0.14 + Math.abs(clamped) * 0.62;
          bg = `rgba(239, 68, 68, ${alpha.toFixed(2)})`;
          fg = Math.abs(clamped) > 0.5 ? "#ffffff" : "var(--text)";
        }
        html += `<div class="hm-cell" style="background:${bg};color:${fg}" title="${esc(tickers[i])} / ${esc(tickers[j])}: ${val.toFixed(4)}">${val.toFixed(2)}</div>`;
      }
    }
    html += `</div>`;
    el.innerHTML = html;
  }

  function renderBreachesByYearChart(el, bt) {
    if (!el || !bt || bt.skipped || !bt.results) {
      el.innerHTML = `<div class="empty-state"><strong>Backtest Skipped</strong>${esc((bt && bt.reason) || "Insufficient history")}</div>`;
      return;
    }
    const b95 = (bt.results["0.95"] || {}).breaches_by_year || {};
    const b99 = (bt.results["0.99"] || {}).breaches_by_year || {};
    const years = Array.from(new Set([...Object.keys(b95), ...Object.keys(b99)])).sort();
    if (!years.length) {
      el.innerHTML = `<div class="empty-state">No yearly breach data.</div>`;
      return;
    }
    const maxVal = Math.max(1, ...years.map((y) => Math.max(Number(b95[y] || 0), Number(b99[y] || 0)))) + 2;
    const W = 520, H = 225, padL = 36, padR = 12, padT = 26, padB = 34;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const groupW = plotW / years.length;
    const barW = Math.min(22, groupW * 0.34);

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = Math.round((maxVal * i) / 4);
      const y = padT + plotH - (plotH * i) / 4;
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="${i === 0 ? "" : "3,3"}"/>`;
      grid += `<text x="${padL - 7}" y="${y + 4}" text-anchor="end" font-size="10" fill="var(--text-dim)" font-family="var(--font-mono)">${val}</text>`;
    }

    let bars = "";
    years.forEach((yr, idx) => {
      const cx = padL + groupW * idx + groupW / 2;
      const v95 = Number(b95[yr] || 0);
      const v99 = Number(b99[yr] || 0);
      const h95 = (v95 / maxVal) * plotH;
      const h99 = (v99 / maxVal) * plotH;
      bars += `<g>
        <rect x="${cx - barW - 1}" y="${padT + plotH - h95}" width="${barW}" height="${h95}" rx="3" fill="var(--amber)">
          <title>${yr} (95%): ${v95} breaches</title>
        </rect>
        <rect x="${cx + 1}" y="${padT + plotH - h99}" width="${barW}" height="${h99}" rx="3" fill="var(--red)">
          <title>${yr} (99%): ${v99} breaches</title>
        </rect>
        <text x="${cx}" y="${H - 12}" text-anchor="middle" font-size="10.5" fill="var(--text-muted)" font-family="var(--font-mono)">${esc(yr)}</text>
      </g>`;
    });

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="VaR Breaches by Year">
      <g transform="translate(${padL}, 10)">
        <rect x="0" y="-7" width="10" height="10" rx="2" fill="var(--amber)"/>
        <text x="15" y="2" font-size="10.5" fill="var(--text-muted)">95% Breaches</text>
        <rect x="108" y="-7" width="10" height="10" rx="2" fill="var(--red)"/>
        <text x="123" y="2" font-size="10.5" fill="var(--text-muted)">99% Breaches</text>
      </g>
      ${grid}${bars}
    </svg>`;
  }

  function renderAltmanGauge(el, score, statusText) {
    if (!el) return;
    if (score === null || score === undefined || Number.isNaN(Number(score))) {
      el.innerHTML = `<div class="empty-state"><strong>Altman Z-Score Unavailable</strong>${esc(statusText || "Insufficient balance sheet data")}</div>`;
      return;
    }
    const val = Number(score);
    // Clamp visual dial to [0, 5]
    const ratio = Math.max(0, Math.min(1, val / 5));
    const angleDeg = 180 - ratio * 180;
    const rad = (angleDeg * Math.PI) / 180;
    const cx = 140, cy = 132, r = 96;
    const nx = cx + (r - 12) * Math.cos(rad);
    const ny = cy - (r - 12) * Math.sin(rad);

    const arcPoint = (t) => {
      const a = Math.PI * (1 - t);
      return [cx + r * Math.cos(a), cy - r * Math.sin(a)];
    };
    const [dX, dY] = arcPoint(1.81 / 5);
    const [gX, gY] = arcPoint(2.99 / 5);
    const [sX, sY] = arcPoint(0);
    const [eX, eY] = arcPoint(1);
    const color = val >= 2.99 ? "var(--green)" : (val >= 1.81 ? "var(--amber)" : "var(--red)");

    el.innerHTML = `<svg viewBox="0 0 280 175" style="max-width:300px;margin:0 auto;" role="img" aria-label="Altman Z-Score Gauge">
      <path d="M ${sX} ${sY} A ${r} ${r} 0 0 1 ${dX} ${dY}" fill="none" stroke="var(--red)" stroke-width="16" stroke-linecap="round"/>
      <path d="M ${dX} ${dY} A ${r} ${r} 0 0 1 ${gX} ${gY}" fill="none" stroke="var(--amber)" stroke-width="16"/>
      <path d="M ${gX} ${gY} A ${r} ${r} 0 0 1 ${eX} ${eY}" fill="none" stroke="var(--green)" stroke-width="16" stroke-linecap="round"/>
      <line x1="${cx}" y1="${cy}" x2="${nx.toFixed(1)}" y2="${ny.toFixed(1)}" stroke="var(--text)" stroke-width="3.5" stroke-linecap="round"/>
      <circle cx="${cx}" cy="${cy}" r="6" fill="var(--text)"/>
      <text x="${cx}" y="${cy + 30}" text-anchor="middle" font-size="24" font-weight="800" fill="${color}" font-family="var(--font-mono)">${val.toFixed(2)}</text>
      <text x="34" y="150" font-size="9.5" fill="var(--text-dim)">Distress</text>
      <text x="140" y="20" text-anchor="middle" font-size="9.5" fill="var(--text-dim)">Grey (1.81–2.99)</text>
      <text x="246" y="150" text-anchor="end" font-size="9.5" fill="var(--text-dim)">Safe</text>
    </svg>
    <div style="text-align:center;font-size:12.5px;color:var(--text-muted);margin-top:2px;">${esc(statusText || "")}</div>`;
  }

  global.AlphaCharts = {
    renderVarBarChart,
    renderStressChart,
    renderCorrelationHeatmap,
    renderBreachesByYearChart,
    renderAltmanGauge,
  };
})(window);
