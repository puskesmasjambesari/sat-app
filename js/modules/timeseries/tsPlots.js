/**
 * tsPlots.js — Shared APA SVG Plot Engine for SAT Time Series Modules
 * --------------------------------------------------------------------
 * Reusable vector charts (100% pure string SVG, zero DOM/external dependencies):
 *  1. buildTimeSeriesLineSvg   — Series trajectory, mean reference line, optional structural break marker
 *  2. buildCorrelogramSvg      — Stacked ACF & PACF stem charts with ±1.96/sqrt(T) Bartlett bands
 *  3. buildBreakpointPathSvg   — Sequential Zivot-Andrews / Perron-Vogelsang t-stat curve with 5% CV
 *  4. buildPanelTStatDistSvg   — Cross-section individual t-stat horizontal lollipop plot vs 5% CV
 */

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function niceTicks(minVal, maxVal, count = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
  if (Math.abs(maxVal - minVal) < 1e-12) {
    const pad = Math.abs(minVal) > 1e-6 ? Math.abs(minVal) * 0.1 : 1;
    minVal -= pad;
    maxVal += pad;
  }
  const range = maxVal - minVal;
  const roughStep = range / Math.max(count - 1, 1);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  const step = (norm <= 1.5 ? 1 : norm <= 3 ? 2 : norm <= 7 ? 5 : 10) * mag;
  const start = Math.floor(minVal / step) * step;
  const end = Math.ceil(maxVal / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 0.5; v += step) {
    ticks.push(Number(v.toPrecision(10)));
    if (ticks.length > 12) break;
  }
  return ticks;
}

function fmtTick(v) {
  if (!Number.isFinite(v)) return "";
  if (Math.abs(v) >= 10000 || (Math.abs(v) > 0 && Math.abs(v) < 0.001)) {
    return v.toExponential(1);
  }
  return Number(v.toFixed(2)).toString();
}

/* ============================================================================
 * 1. TIME SERIES LINE PLOT (WITH MEAN LINE & OPTIONAL BREAKPOINT MARKER)
 * ========================================================================== */

export function buildTimeSeriesLineSvg(values, options = {}) {
  const {
    labels = null,
    title = "Time Series Plot",
    yLabel = "Value",
    breakIndex = null,
    breakLabel = null,
    width = 620,
    height = 290
  } = options;

  const n = values?.length ?? 0;
  if (n < 2) return "";

  const pad = { top: 34, right: 24, bottom: 44, left: 62 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  let minV = Infinity;
  let maxV = -Infinity;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
    sum += v;
  }
  const meanV = sum / n;
  const yTicks = niceTicks(minV, maxV, 5);
  const yMin = Math.min(minV, yTicks[0]);
  const yMax = Math.max(maxV, yTicks[yTicks.length - 1]);
  const ySpan = Math.max(yMax - yMin, 1e-12);

  const sx = (i) => pad.left + (i / (n - 1)) * plotW;
  const sy = (v) => pad.top + plotH - ((v - yMin) / ySpan) * plotH;

  let pathD = "";
  for (let i = 0; i < n; i++) {
    pathD += (i === 0 ? "M" : "L") + `${sx(i).toFixed(2)},${sy(values[i]).toFixed(2)}`;
  }

  let gridSvg = "";
  for (const tk of yTicks) {
    const y = sy(tk);
    gridSvg += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${width - pad.right}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    gridSvg += `<text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escapeXml(fmtTick(tk))}</text>`;
  }

  // X-axis tick labels (up to 6 evenly spaced)
  const xTickCount = Math.min(6, n);
  let xTicksSvg = "";
  for (let k = 0; k < xTickCount; k++) {
    const idx = Math.round((k * (n - 1)) / Math.max(xTickCount - 1, 1));
    const x = sx(idx);
    const lab = labels && labels[idx] !== undefined ? String(labels[idx]) : String(idx + 1);
    const shortLab = lab.length > 10 ? lab.slice(0, 10) : lab;
    xTicksSvg += `<line x1="${x.toFixed(1)}" y1="${pad.top + plotH}" x2="${x.toFixed(1)}" y2="${pad.top + plotH + 4}" stroke="#64748b" stroke-width="1"/>`;
    xTicksSvg += `<text x="${x.toFixed(1)}" y="${pad.top + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${escapeXml(shortLab)}</text>`;
  }

  const meanY = sy(meanV);
  const meanLineSvg = `<line x1="${pad.left}" y1="${meanY.toFixed(1)}" x2="${width - pad.right}" y2="${meanY.toFixed(1)}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,3"/>`;

  let breakSvg = "";
  if (Number.isInteger(breakIndex) && breakIndex >= 0 && breakIndex < n) {
    const bx = sx(breakIndex);
    const bTxt = breakLabel ? `Break: ${breakLabel}` : `Break: t=${breakIndex + 1}`;
    const anchor = bx > width - 130 ? "end" : "start";
    const dx = anchor === "end" ? -6 : 6;
    breakSvg = `
      <line x1="${bx.toFixed(1)}" y1="${pad.top}" x2="${bx.toFixed(1)}" y2="${pad.top + plotH}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3"/>
      <text x="${(bx + dx).toFixed(1)}" y="${pad.top + 13}" text-anchor="${anchor}" font-size="10" font-weight="600" fill="#dc2626">${escapeXml(bTxt)}</text>
    `;
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="19" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(title)}</text>
    ${gridSvg}
    ${meanLineSvg}
    <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="none" stroke="#94a3b8" stroke-width="1"/>
    <path d="${pathD}" fill="none" stroke="#1d4ed8" stroke-width="1.75"/>
    ${breakSvg}
    ${xTicksSvg}
    <text x="15" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#334155" transform="rotate(-90 15 ${pad.top + plotH / 2})">${escapeXml(yLabel)}</text>
    <text x="${width - pad.right}" y="${height - 8}" text-anchor="end" font-size="9.5" fill="#64748b">Dashed horizontal = sample mean (${meanV.toFixed(3)})</text>
  </svg>`;
}

/* ============================================================================
 * 2. STACKED ACF & PACF CORRELOGRAM PLOT (BARTLETT ±1.96/sqrt(T) BANDS)
 * ========================================================================== */

export function buildCorrelogramSvg(correlogram, options = {}) {
  const {
    title = "Autocorrelation (ACF) & Partial Autocorrelation (PACF)",
    width = 620,
    height = 350
  } = options;

  const rows = correlogram?.rows || [];
  if (rows.length === 0) return "";

  const K = rows.length;
  const bound = correlogram.ciBound95 || 0;
  const pad = { top: 34, right: 20, bottom: 32, left: 52 };
  const gap = 36;
  const plotW = width - pad.left - pad.right;
  const panelH = (height - pad.top - pad.bottom - gap) / 2;

  const renderPanel = (key, panelLabel, topY, color) => {
    const sy = (v) => topY + panelH / 2 - (Math.max(-1, Math.min(1, v)) * (panelH / 2 - 4));
    const zeroY = sy(0);
    const upY = sy(Math.min(1, bound));
    const loY = sy(-Math.min(1, bound));
    const barW = Math.max(3, Math.min(14, (plotW / (K + 1)) * 0.55));

    let content = `
      <text x="${pad.left}" y="${topY - 7}" font-size="11" font-weight="700" fill="#1e293b">${escapeXml(panelLabel)}</text>
      <rect x="${pad.left}" y="${topY}" width="${plotW}" height="${panelH}" fill="#fafafa" stroke="#cbd5e1" stroke-width="1"/>
      <line x1="${pad.left}" y1="${zeroY.toFixed(1)}" x2="${pad.left + plotW}" y2="${zeroY.toFixed(1)}" stroke="#475569" stroke-width="1"/>
      <line x1="${pad.left}" y1="${upY.toFixed(1)}" x2="${pad.left + plotW}" y2="${upY.toFixed(1)}" stroke="#dc2626" stroke-width="1" stroke-dasharray="4,3"/>
      <line x1="${pad.left}" y1="${loY.toFixed(1)}" x2="${pad.left + plotW}" y2="${loY.toFixed(1)}" stroke="#dc2626" stroke-width="1" stroke-dasharray="4,3"/>
    `;

    for (const vTick of [-1, -0.5, 0, 0.5, 1]) {
      const y = sy(vTick);
      content += `<text x="${pad.left - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${vTick.toFixed(1)}</text>`;
    }

    const labelStep = Math.max(1, Math.ceil(K / 12));
    for (let i = 0; i < K; i++) {
      const r = rows[i];
      const val = r[key];
      const xCenter = pad.left + ((i + 0.5) / K) * plotW;
      const yVal = sy(val);
      const yTop = Math.min(zeroY, yVal);
      const hBar = Math.max(1, Math.abs(zeroY - yVal));
      const isSig = Math.abs(val) > bound;
      const fill = isSig ? color : "#94a3b8";

      content += `<rect x="${(xCenter - barW / 2).toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${hBar.toFixed(1)}" fill="${fill}" rx="1"/>`;
      if (r.lag === 1 || r.lag % labelStep === 0 || r.lag === K) {
        content += `<text x="${xCenter.toFixed(1)}" y="${(topY + panelH + 13).toFixed(1)}" text-anchor="middle" font-size="9" fill="#475569">${r.lag}</text>`;
      }
    }
    return content;
  };

  const acfSvg = renderPanel("acf", "ACF (Autocorrelation)", pad.top, "#1d4ed8");
  const pacfSvg = renderPanel("pacf", "PACF (Partial Autocorrelation)", pad.top + panelH + gap, "#0f766e");

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="18" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(title)}</text>
    ${acfSvg}
    ${pacfSvg}
    <text x="${width - pad.right}" y="${height - 5}" text-anchor="end" font-size="9" fill="#64748b">Dashed red lines = ±1.96/√T (±${bound.toFixed(3)})</text>
  </svg>`;
}

/* ============================================================================
 * 3. BREAKPOINT SEQUENTIAL T-STATISTIC PATH PLOT (ZIVOT-ANDREWS / IO & AO)
 * ========================================================================== */

export function buildBreakpointPathSvg(bpRes, options = {}) {
  const {
    title = "Breakpoint Sequential Dickey-Fuller t-Statistic",
    width = 620,
    height = 285
  } = options;

  const path = bpRes?.sequentialPath || [];
  if (path.length < 2) return "";

  const pad = { top: 34, right: 24, bottom: 44, left: 60 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  let minV = bpRes.cv5;
  let maxV = bpRes.cv5;
  for (const pt of path) {
    if (pt.tStat < minV) minV = pt.tStat;
    if (pt.tStat > maxV) maxV = pt.tStat;
  }
  const yTicks = niceTicks(minV, maxV, 5);
  const yMin = Math.min(minV, yTicks[0]);
  const yMax = Math.max(maxV, yTicks[yTicks.length - 1]);
  const ySpan = Math.max(yMax - yMin, 1e-12);

  const sx = (i) => pad.left + (i / (path.length - 1)) * plotW;
  const sy = (v) => pad.top + plotH - ((v - yMin) / ySpan) * plotH;

  let pathD = "";
  let bestPos = 0;
  for (let i = 0; i < path.length; i++) {
    pathD += (i === 0 ? "M" : "L") + `${sx(i).toFixed(2)},${sy(path[i].tStat).toFixed(2)}`;
    if (path[i].index === bpRes.breakIndex) bestPos = i;
  }

  let gridSvg = "";
  for (const tk of yTicks) {
    const y = sy(tk);
    gridSvg += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${width - pad.right}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    gridSvg += `<text x="${pad.left - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escapeXml(fmtTick(tk))}</text>`;
  }

  const xTickCount = Math.min(6, path.length);
  let xTicksSvg = "";
  for (let k = 0; k < xTickCount; k++) {
    const idx = Math.round((k * (path.length - 1)) / Math.max(xTickCount - 1, 1));
    const x = sx(idx);
    const lab = String(path[idx].label).slice(0, 10);
    xTicksSvg += `<text x="${x.toFixed(1)}" y="${pad.top + plotH + 16}" text-anchor="middle" font-size="9.5" fill="#475569">${escapeXml(lab)}</text>`;
  }

  const cv5Y = sy(bpRes.cv5);
  const bx = sx(bestPos);
  const by = sy(path[bestPos].tStat);

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="19" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(title)}</text>
    ${gridSvg}
    <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="none" stroke="#94a3b8" stroke-width="1"/>
    <line x1="${pad.left}" y1="${cv5Y.toFixed(1)}" x2="${width - pad.right}" y2="${cv5Y.toFixed(1)}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="5,3"/>
    <text x="${width - pad.right - 4}" y="${(cv5Y - 5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#dc2626">5% CV (${bpRes.cv5.toFixed(2)})</text>
    <path d="${pathD}" fill="none" stroke="#1e40af" stroke-width="1.75"/>
    <line x1="${bx.toFixed(1)}" y1="${pad.top}" x2="${bx.toFixed(1)}" y2="${pad.top + plotH}" stroke="#059669" stroke-width="1.2" stroke-dasharray="3,3"/>
    <circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="4.5" fill="#059669" stroke="#ffffff" stroke-width="1.5"/>
    ${xTicksSvg}
    <text x="15" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#334155" transform="rotate(-90 15 ${pad.top + plotH / 2})">t-Statistic</text>
    <text x="${width - pad.right}" y="${height - 8}" text-anchor="end" font-size="9.5" fill="#047857">Selected break: ${escapeXml(bpRes.breakLabel)} (t = ${bpRes.stat.toFixed(3)})</text>
  </svg>`;
}

/* ============================================================================
 * 4. PANEL INDIVIDUAL T-STATISTIC DISTRIBUTION PLOT (LOLLIPOP CHART)
 * ========================================================================== */

export function buildPanelTStatDistSvg(units, options = {}) {
  const {
    title = "Cross-Section Individual Unit Root t-Statistics",
    cv5 = -2.86,
    meanStat = null,
    width = 620
  } = options;

  const valid = (units || []).filter((u) => Number.isFinite(u.stat));
  if (valid.length === 0) return "";

  // Limit displayed rows cleanly for huge panels (sort by stat ascending)
  const sorted = valid.slice().sort((a, b) => a.stat - b.stat);
  const shown = sorted.length > 35 ? sorted.slice(0, 35) : sorted;

  const rowH = 18;
  const pad = { top: 34, right: 30, bottom: 40, left: 118 };
  const plotH = Math.max(120, shown.length * rowH);
  const height = pad.top + plotH + pad.bottom;
  const plotW = width - pad.left - pad.right;

  let minX = Math.min(cv5, ...shown.map((u) => u.stat));
  let maxX = Math.max(0, cv5, ...shown.map((u) => u.stat));
  if (Number.isFinite(meanStat)) {
    minX = Math.min(minX, meanStat);
    maxX = Math.max(maxX, meanStat);
  }
  const xTicks = niceTicks(minX, maxX, 5);
  const xMin = Math.min(minX, xTicks[0]);
  const xMax = Math.max(maxX, xTicks[xTicks.length - 1]);
  const xSpan = Math.max(xMax - xMin, 1e-12);

  const sx = (v) => pad.left + ((v - xMin) / xSpan) * plotW;
  const zeroX = sx(0);
  const cvX = sx(cv5);

  let gridSvg = "";
  for (const tk of xTicks) {
    const x = sx(tk);
    gridSvg += `<line x1="${x.toFixed(1)}" y1="${pad.top}" x2="${x.toFixed(1)}" y2="${pad.top + plotH}" stroke="#e2e8f0" stroke-width="1"/>`;
    gridSvg += `<text x="${x.toFixed(1)}" y="${pad.top + plotH + 15}" text-anchor="middle" font-size="9.5" fill="#475569">${escapeXml(fmtTick(tk))}</text>`;
  }

  let rowsSvg = "";
  for (let i = 0; i < shown.length; i++) {
    const u = shown[i];
    const cy = pad.top + (i + 0.5) * rowH;
    const xVal = sx(u.stat);
    const isSig = u.stat < cv5;
    const color = isSig ? "#059669" : "#2563eb";
    const lab = String(u.entity).length > 16 ? String(u.entity).slice(0, 15) + "…" : String(u.entity);

    rowsSvg += `<text x="${pad.left - 8}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#334155">${escapeXml(lab)}</text>`;
    rowsSvg += `<line x1="${zeroX.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${xVal.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${color}" stroke-width="2" opacity="0.75"/>`;
    rowsSvg += `<circle cx="${xVal.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.5" fill="${color}"/>`;
  }

  let meanSvg = "";
  if (Number.isFinite(meanStat)) {
    const mx = sx(meanStat);
    meanSvg = `<line x1="${mx.toFixed(1)}" y1="${pad.top}" x2="${mx.toFixed(1)}" y2="${pad.top + plotH}" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="3,2"/>`;
  }

  const footNote = sorted.length > 35
    ? `Showing 35 most negative of ${sorted.length} units | Red dashed = 5% CV (${cv5.toFixed(2)})`
    : `Red dashed = 5% CV (${cv5.toFixed(2)})${Number.isFinite(meanStat) ? ` | Purple dashed = Mean (${meanStat.toFixed(2)})` : ""}`;

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="19" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(title)}</text>
    ${gridSvg}
    <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="none" stroke="#94a3b8" stroke-width="1"/>
    <line x1="${zeroX.toFixed(1)}" y1="${pad.top}" x2="${zeroX.toFixed(1)}" y2="${pad.top + plotH}" stroke="#64748b" stroke-width="1"/>
    <line x1="${cvX.toFixed(1)}" y1="${pad.top}" x2="${cvX.toFixed(1)}" y2="${pad.top + plotH}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,3"/>
    ${meanSvg}
    ${rowsSvg}
    <text x="${width - pad.right}" y="${height - 8}" text-anchor="end" font-size="9.5" fill="#64748b">${escapeXml(footNote)}</text>
  </svg>`;
}
