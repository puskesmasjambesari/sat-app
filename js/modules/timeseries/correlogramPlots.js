/**
 * correlogramPlots.js — APA Vector SVG Charts for SAT Correlogram Module
 * ----------------------------------------------------------------------
 * Pure string SVG builders (zero DOM/external dependencies):
 *  1. buildCorrelogramDetailedSvg  — Stacked (R/Python/JASP) OR Side-by-Side Horizontal (EViews)
 *                                    with dynamic Bartlett curved CI bands & Seasonal Lag Highlight
 *  2. buildMultiTransformGridSvg   — Multi-panel Level / 1st Diff / 2nd Diff (× optional ln) grid
 *  3. buildCcfSvg                  — Lead-Lag Cross-Correlogram (k = -K..+K)
 *  4. buildPeriodogramSvg          — Bartlett Cumulative Periodogram with KS confidence band (STATA `wntestb`)
 */

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function clamp1(v) {
  return Math.max(-1, Math.min(1, Number.isFinite(v) ? v : 0));
}

/* ============================================================================
 * 1. DETAILED ACF & PACF CORRELOGRAM (STACKED OR EVIEWS SIDE-BY-SIDE)
 * ========================================================================== */

function buildStackedCorrelogramSvg(corr, options) {
  const {
    title = "Autocorrelation (ACF) & Partial Autocorrelation (PACF)",
    highlightSeasonal = false,
    width = 640,
    height = 370
  } = options;

  const rows = corr.rows || [];
  const K = rows.length;
  const pad = { top: 36, right: 24, bottom: 38, left: 54 };
  const gap = 38;
  const plotW = width - pad.left - pad.right;
  const panelH = (height - pad.top - pad.bottom - gap) / 2;

  const renderPanel = (key, boundKey, panelLabel, topY, sigColor, seasColor) => {
    const sy = (v) => topY + panelH / 2 - clamp1(v) * (panelH / 2 - 4);
    const zeroY = sy(0);
    const barW = Math.max(3, Math.min(14, (plotW / (K + 1)) * 0.56));

    let upPts = "";
    let loPts = "";
    let polyFill = "";
    const upCoords = [];
    const loCoords = [];

    for (let i = 0; i < K; i++) {
      const xc = pad.left + ((i + 0.5) / K) * plotW;
      const b = Math.min(1, rows[i][boundKey] || 0);
      const yu = sy(b);
      const yl = sy(-b);
      upCoords.push(`${xc.toFixed(1)},${yu.toFixed(1)}`);
      loCoords.push(`${xc.toFixed(1)},${yl.toFixed(1)}`);
      upPts += (i === 0 ? "M" : "L") + `${xc.toFixed(1)},${yu.toFixed(1)}`;
      loPts += (i === 0 ? "M" : "L") + `${xc.toFixed(1)},${yl.toFixed(1)}`;
    }
    if (K >= 2) {
      polyFill = `<polygon points="${upCoords.join(" ")} ${loCoords.slice().reverse().join(" ")}" fill="#fee2e2" opacity="0.32"/>`;
    }

    let content = `
      <text x="${pad.left}" y="${topY - 7}" font-size="11" font-weight="700" fill="#1e293b">${escapeXml(panelLabel)}</text>
      <rect x="${pad.left}" y="${topY}" width="${plotW}" height="${panelH}" fill="#fafafa" stroke="#cbd5e1" stroke-width="1"/>
      ${polyFill}
      <line x1="${pad.left}" y1="${zeroY.toFixed(1)}" x2="${pad.left + plotW}" y2="${zeroY.toFixed(1)}" stroke="#475569" stroke-width="1"/>
    `;

    for (const vTick of [-1, -0.5, 0, 0.5, 1]) {
      const y = sy(vTick);
      if (vTick !== 0 && Math.abs(vTick) < 1) {
        content += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${pad.left + plotW}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`;
      }
      content += `<text x="${pad.left - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${vTick.toFixed(1)}</text>`;
    }

    content += `<path d="${upPts}" fill="none" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="4,3"/>`;
    content += `<path d="${loPts}" fill="none" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="4,3"/>`;

    const labelStep = Math.max(1, Math.ceil(K / 14));
    for (let i = 0; i < K; i++) {
      const r = rows[i];
      const val = r[key];
      const xc = pad.left + ((i + 0.5) / K) * plotW;
      const yVal = sy(val);
      const yTop = Math.min(zeroY, yVal);
      const hBar = Math.max(1, Math.abs(zeroY - yVal));
      const isSig = Math.abs(val) > (r[boundKey] || 0);
      const isSeas = highlightSeasonal && r.isSeasonalLag;

      let fill = isSig ? sigColor : "#94a3b8";
      if (isSeas) fill = isSig ? seasColor : "#f59e0b";

      content += `<rect x="${(xc - barW / 2).toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${hBar.toFixed(1)}" fill="${fill}" rx="1"/>`;
      if (r.lag === 1 || r.lag % labelStep === 0 || r.lag === K || isSeas) {
        content += `<text x="${xc.toFixed(1)}" y="${(topY + panelH + 13).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="${isSeas ? "700" : "400"}" fill="${isSeas ? "#b45309" : "#475569"}">${r.lag}</text>`;
      }
    }
    return content;
  };

  const seLabel = corr.seMethod === "bartlett"
    ? "Bartlett MA(k-1) bands"
    : corr.seMethod === "independence"
      ? "Finite-sample independence bands"
      : `White-noise bands (±${(corr.ciBoundWhiteNoise || 0).toFixed(3)})`;

  const legend = `${corr.ciLevel || 95}% CI: ${seLabel}${highlightSeasonal && corr.seasonalPeriod >= 2 ? ` | Amber = Seasonal lags (s=${corr.seasonalPeriod})` : ""}`;

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="19" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(title)}</text>
    ${renderPanel("acf", "acfBound", "Autocorrelation (ACF)", pad.top, "#1d4ed8", "#d97706")}
    ${renderPanel("pacf", "pacfBound", "Partial Autocorrelation (PACF)", pad.top + panelH + gap, "#0f766e", "#d97706")}
    <text x="${width - pad.right}" y="${height - 8}" text-anchor="end" font-size="9.2" fill="#64748b">${escapeXml(legend)}</text>
  </svg>`;
}

function buildEviewsSideBySideSvg(corr, options) {
  const {
    title = "Correlogram — EViews Side-by-Side View",
    highlightSeasonal = false,
    width = 640
  } = options;

  const rows = corr.rows || [];
  const K = rows.length;
  const rowH = 16;
  const pad = { top: 44, right: 18, bottom: 32, left: 40 };
  const gap = 26;
  const colW = (width - pad.left - pad.right - gap) / 2;
  const plotH = Math.max(120, K * rowH);
  const height = pad.top + plotH + pad.bottom;

  const renderHorizontalPanel = (key, boundKey, headerLabel, leftX, sigColor) => {
    const sx = (v) => leftX + colW / 2 + clamp1(v) * (colW / 2 - 4);
    const zeroX = sx(0);

    let upPts = "";
    let loPts = "";
    for (let i = 0; i < K; i++) {
      const cy = pad.top + (i + 0.5) * rowH;
      const b = Math.min(1, rows[i][boundKey] || 0);
      upPts += (i === 0 ? "M" : "L") + `${sx(b).toFixed(1)},${cy.toFixed(1)}`;
      loPts += (i === 0 ? "M" : "L") + `${sx(-b).toFixed(1)},${cy.toFixed(1)}`;
    }

    let out = `
      <text x="${(leftX + colW / 2).toFixed(1)}" y="${pad.top - 10}" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">${escapeXml(headerLabel)}</text>
      <rect x="${leftX.toFixed(1)}" y="${pad.top}" width="${colW.toFixed(1)}" height="${plotH}" fill="#fafafa" stroke="#cbd5e1" stroke-width="1"/>
      <line x1="${zeroX.toFixed(1)}" y1="${pad.top}" x2="${zeroX.toFixed(1)}" y2="${pad.top + plotH}" stroke="#475569" stroke-width="1"/>
      <path d="${upPts}" fill="none" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="3,3"/>
      <path d="${loPts}" fill="none" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="3,3"/>
    `;

    for (const vTick of [-1, -0.5, 0, 0.5, 1]) {
      const x = sx(vTick);
      out += `<text x="${x.toFixed(1)}" y="${pad.top + plotH + 13}" text-anchor="middle" font-size="8.8" fill="#475569">${vTick.toFixed(1)}</text>`;
    }

    const barH = Math.max(5, rowH * 0.55);
    for (let i = 0; i < K; i++) {
      const r = rows[i];
      const cy = pad.top + (i + 0.5) * rowH;
      const xVal = sx(r[key]);
      const xLeft = Math.min(zeroX, xVal);
      const wBar = Math.max(1, Math.abs(xVal - zeroX));
      const isSig = Math.abs(r[key]) > (r[boundKey] || 0);
      const isSeas = highlightSeasonal && r.isSeasonalLag;
      const fill = isSeas ? (isSig ? "#d97706" : "#f59e0b") : (isSig ? sigColor : "#94a3b8");

      out += `<rect x="${xLeft.toFixed(1)}" y="${(cy - barH / 2).toFixed(1)}" width="${wBar.toFixed(1)}" height="${barH.toFixed(1)}" fill="${fill}" rx="1"/>`;
    }
    return out;
  };

  let lagLabels = `<text x="${pad.left - 8}" y="${pad.top - 10}" text-anchor="end" font-size="10" font-weight="700" fill="#475569">Lag</text>`;
  for (let i = 0; i < K; i++) {
    const r = rows[i];
    const cy = pad.top + (i + 0.5) * rowH;
    const isSeas = highlightSeasonal && r.isSeasonalLag;
    lagLabels += `<text x="${pad.left - 8}" y="${(cy + 3.2).toFixed(1)}" text-anchor="end" font-size="9.2" font-weight="${isSeas ? "700" : "400"}" fill="${isSeas ? "#b45309" : "#475569"}">${r.lag}</text>`;
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="18" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(title)}</text>
    ${lagLabels}
    ${renderHorizontalPanel("acf", "acfBound", "Autocorrelation (ACF)", pad.left, "#1d4ed8")}
    ${renderHorizontalPanel("pacf", "pacfBound", "Partial Autocorrelation (PACF)", pad.left + colW + gap, "#0f766e")}
    <text x="${width - pad.right}" y="${height - 6}" text-anchor="end" font-size="9" fill="#64748b">Red dashed = ${corr.ciLevel || 95}% confidence bounds</text>
  </svg>`;
}

export function buildCorrelogramDetailedSvg(corr, options = {}) {
  if (!corr?.ok || !corr.rows || corr.rows.length === 0) return "";
  if (options.layout === "eviews") {
    return buildEviewsSideBySideSvg(corr, options);
  }
  return buildStackedCorrelogramSvg(corr, options);
}

/* ============================================================================
 * 2. MULTI-TRANSFORM COMPARISON GRID SVG (LEVEL, 1ST DIFF, 2ND DIFF × RAW/LN)
 * ========================================================================== */

export function buildMultiTransformGridSvg(panels, options = {}) {
  const {
    title = "Correlogram Comparison Across Transformations",
    metric = "acf", // "acf" | "pacf"
    highlightSeasonal = false,
    width = 660
  } = options;

  const valid = (panels || []).filter((p) => p.ok && p.rows && p.rows.length > 0);
  if (valid.length === 0) return "";

  const cols = Math.min(3, valid.length);
  const rowsCount = Math.ceil(valid.length / cols);
  const padTop = 34;
  const padSide = 14;
  const padBot = 24;
  const cellGapX = 14;
  const cellGapY = 24;
  const cellW = (width - padSide * 2 - cellGapX * (cols - 1)) / cols;
  const cellH = 128;
  const height = padTop + rowsCount * cellH + (rowsCount - 1) * cellGapY + padBot;

  const sigColor = metric === "pacf" ? "#0f766e" : "#1d4ed8";
  const boundKey = metric === "pacf" ? "pacfBound" : "acfBound";

  let cellsSvg = "";
  for (let idx = 0; idx < valid.length; idx++) {
    const p = valid[idx];
    const rIdx = Math.floor(idx / cols);
    const cIdx = idx % cols;
    const x0 = padSide + cIdx * (cellW + cellGapX);
    const y0 = padTop + rIdx * (cellH + cellGapY);

    const innerLeft = x0 + 26;
    const innerTop = y0 + 18;
    const innerW = cellW - 32;
    const innerH = cellH - 34;

    const sy = (v) => innerTop + innerH / 2 - clamp1(v) * (innerH / 2 - 2);
    const zeroY = sy(0);
    const K = p.rows.length;
    const barW = Math.max(2, Math.min(9, (innerW / (K + 1)) * 0.58));

    let upPts = "";
    let loPts = "";
    for (let i = 0; i < K; i++) {
      const xc = innerLeft + ((i + 0.5) / K) * innerW;
      const b = Math.min(1, p.rows[i][boundKey] || 0);
      upPts += (i === 0 ? "M" : "L") + `${xc.toFixed(1)},${sy(b).toFixed(1)}`;
      loPts += (i === 0 ? "M" : "L") + `${xc.toFixed(1)},${sy(-b).toFixed(1)}`;
    }

    let bars = "";
    const step = Math.max(1, Math.ceil(K / 6));
    for (let i = 0; i < K; i++) {
      const row = p.rows[i];
      const xc = innerLeft + ((i + 0.5) / K) * innerW;
      const yv = sy(row[metric]);
      const yTop = Math.min(zeroY, yv);
      const hBar = Math.max(1, Math.abs(zeroY - yv));
      const isSig = Math.abs(row[metric]) > (row[boundKey] || 0);
      const isSeas = highlightSeasonal && row.isSeasonalLag;
      const fill = isSeas ? (isSig ? "#d97706" : "#f59e0b") : (isSig ? sigColor : "#94a3b8");
      bars += `<rect x="${(xc - barW / 2).toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${hBar.toFixed(1)}" fill="${fill}"/>`;
      if (row.lag === 1 || row.lag % step === 0 || row.lag === K) {
        bars += `<text x="${xc.toFixed(1)}" y="${(innerTop + innerH + 11).toFixed(1)}" text-anchor="middle" font-size="8" fill="#64748b">${row.lag}</text>`;
      }
    }

    cellsSvg += `
      <text x="${(x0 + cellW / 2).toFixed(1)}" y="${(y0 + 11).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="#1e293b">${escapeXml(p.title)} (T=${p.n})</text>
      <rect x="${innerLeft.toFixed(1)}" y="${innerTop.toFixed(1)}" width="${innerW.toFixed(1)}" height="${innerH.toFixed(1)}" fill="#fafafa" stroke="#cbd5e1" stroke-width="0.9"/>
      <line x1="${innerLeft.toFixed(1)}" y1="${zeroY.toFixed(1)}" x2="${(innerLeft + innerW).toFixed(1)}" y2="${zeroY.toFixed(1)}" stroke="#475569" stroke-width="0.9"/>
      <text x="${(innerLeft - 4).toFixed(1)}" y="${(sy(1) + 3).toFixed(1)}" text-anchor="end" font-size="7.8" fill="#64748b">1</text>
      <text x="${(innerLeft - 4).toFixed(1)}" y="${(zeroY + 3).toFixed(1)}" text-anchor="end" font-size="7.8" fill="#64748b">0</text>
      <text x="${(innerLeft - 4).toFixed(1)}" y="${(sy(-1) + 3).toFixed(1)}" text-anchor="end" font-size="7.8" fill="#64748b">-1</text>
      <path d="${upPts}" fill="none" stroke="#dc2626" stroke-width="0.9" stroke-dasharray="3,2"/>
      <path d="${loPts}" fill="none" stroke="#dc2626" stroke-width="0.9" stroke-dasharray="3,2"/>
      ${bars}
    `;
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="19" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(title)} (${metric.toUpperCase()})</text>
    ${cellsSvg}
    <text x="${width - padSide}" y="${height - 6}" text-anchor="end" font-size="8.8" fill="#64748b">Red dashed = confidence bounds | Blue/Teal bars exceed CI</text>
  </svg>`;
}

/* ============================================================================
 * 3. CROSS-CORRELOGRAM / CCF LEAD-LAG SVG (k = -K .. +K)
 * ========================================================================== */

export function buildCcfSvg(ccfRes, options = {}) {
  const {
    title = null,
    width = 640,
    height = 275
  } = options;

  if (!ccfRes?.ok || !ccfRes.rows || ccfRes.rows.length === 0) return "";
  const rows = ccfRes.rows;
  const M = rows.length;
  const bound = Math.min(1, ccfRes.bound || 0);

  const pad = { top: 38, right: 24, bottom: 44, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const sy = (v) => pad.top + plotH / 2 - clamp1(v) * (plotH / 2 - 4);
  const zeroY = sy(0);
  const upY = sy(bound);
  const loY = sy(-bound);
  const barW = Math.max(3, Math.min(12, (plotW / (M + 1)) * 0.58));
  const midX = pad.left + (ccfRes.maxLag + 0.5) / M * plotW;

  let ticks = "";
  for (const vt of [-1, -0.5, 0, 0.5, 1]) {
    const y = sy(vt);
    if (vt !== 0 && Math.abs(vt) < 1) {
      ticks += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${pad.left + plotW}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`;
    }
    ticks += `<text x="${pad.left - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${vt.toFixed(1)}</text>`;
  }

  let bars = "";
  const labelStep = Math.max(1, Math.ceil(ccfRes.maxLag / 5));
  for (let i = 0; i < M; i++) {
    const r = rows[i];
    const xc = pad.left + ((i + 0.5) / M) * plotW;
    const yv = sy(r.ccf);
    const yTop = Math.min(zeroY, yv);
    const hBar = Math.max(1, Math.abs(zeroY - yv));
    const fill = r.lag === 0
      ? "#7c3aed"
      : (r.significant ? (r.lag < 0 ? "#1d4ed8" : "#0f766e") : "#94a3b8");
    bars += `<rect x="${(xc - barW / 2).toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${hBar.toFixed(1)}" fill="${fill}" rx="1"/>`;
    if (r.lag === 0 || Math.abs(r.lag) === ccfRes.maxLag || Math.abs(r.lag) % labelStep === 0) {
      bars += `<text x="${xc.toFixed(1)}" y="${pad.top + plotH + 14}" text-anchor="middle" font-size="9" fill="#475569">${r.lag > 0 ? `+${r.lag}` : r.lag}</text>`;
    }
  }

  const hdr = title || `Cross-Correlogram: Corr(${ccfRes.xName}_t, ${ccfRes.yName}_{t+k})`;

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="19" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(hdr)}</text>
    <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="#fafafa" stroke="#cbd5e1" stroke-width="1"/>
    <rect x="${pad.left}" y="${upY.toFixed(1)}" width="${plotW}" height="${(loY - upY).toFixed(1)}" fill="#fee2e2" opacity="0.28"/>
    <line x1="${midX.toFixed(1)}" y1="${pad.top}" x2="${midX.toFixed(1)}" y2="${pad.top + plotH}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="2,2"/>
    <line x1="${pad.left}" y1="${zeroY.toFixed(1)}" x2="${pad.left + plotW}" y2="${zeroY.toFixed(1)}" stroke="#475569" stroke-width="1"/>
    <line x1="${pad.left}" y1="${upY.toFixed(1)}" x2="${pad.left + plotW}" y2="${upY.toFixed(1)}" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="4,3"/>
    <line x1="${pad.left}" y1="${loY.toFixed(1)}" x2="${pad.left + plotW}" y2="${loY.toFixed(1)}" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="4,3"/>
    ${ticks}
    ${bars}
    <text x="${pad.left + 6}" y="${pad.top + 12}" font-size="9" font-weight="600" fill="#1d4ed8">← ${escapeXml(ccfRes.yName)} lags ${escapeXml(ccfRes.xName)} (k &lt; 0)</text>
    <text x="${pad.left + plotW - 6}" y="${pad.top + 12}" text-anchor="end" font-size="9" font-weight="600" fill="#0f766e">${escapeXml(ccfRes.yName)} leads ${escapeXml(ccfRes.xName)} (k &gt; 0) →</text>
    <text x="${width - pad.right}" y="${height - 8}" text-anchor="end" font-size="9" fill="#64748b">${ccfRes.ciLevel}% CI = ±${bound.toFixed(3)} | T = ${ccfRes.n}</text>
  </svg>`;
}

/* ============================================================================
 * 4. BARTLETT CUMULATIVE PERIODOGRAM PLOT (STATA `wntestb` PARITY)
 * ========================================================================== */

export function buildPeriodogramSvg(wnRes, options = {}) {
  const {
    title = "Bartlett's Cumulative Periodogram White-Noise Test",
    width = 620,
    height = 275
  } = options;

  if (!wnRes?.ok || !wnRes.cumCurve || wnRes.cumCurve.length < 2) return "";
  const curve = wnRes.cumCurve;
  const bw = wnRes.bandHalfWidth || 0;

  const pad = { top: 34, right: 24, bottom: 42, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const sx = (f) => pad.left + (Math.max(0, Math.min(0.5, f)) / 0.5) * plotW;
  const sy = (u) => pad.top + plotH - Math.max(0, Math.min(1, u)) * plotH;

  let pathD = `M${sx(0).toFixed(1)},${sy(0).toFixed(1)}`;
  for (let i = 0; i < curve.length; i++) {
    pathD += `L${sx(curve[i].freq).toFixed(1)},${sy(curve[i].cumPower).toFixed(1)}`;
  }

  // Band polygon around diagonal y = 2*f
  const bandPts = [
    `${sx(0).toFixed(1)},${sy(Math.min(1, bw)).toFixed(1)}`,
    `${sx(Math.max(0, 0.5 * (1 - bw))).toFixed(1)},${sy(1).toFixed(1)}`,
    `${sx(0.5).toFixed(1)},${sy(1).toFixed(1)}`,
    `${sx(0.5).toFixed(1)},${sy(Math.max(0, 1 - bw)).toFixed(1)}`,
    `${sx(Math.min(0.5, 0.5 * bw)).toFixed(1)},${sy(0).toFixed(1)}`,
    `${sx(0).toFixed(1)},${sy(0).toFixed(1)}`
  ].join(" ");

  let grid = "";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    const y = sy(v);
    grid += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${pad.left + plotW}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.9"/>`;
    grid += `<text x="${pad.left - 7}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${v.toFixed(2)}</text>`;
  }
  for (const f of [0, 0.1, 0.2, 0.3, 0.4, 0.5]) {
    const x = sx(f);
    grid += `<text x="${x.toFixed(1)}" y="${pad.top + plotH + 15}" text-anchor="middle" font-size="9.5" fill="#475569">${f.toFixed(1)}</text>`;
  }

  const pTxt = wnRes.pValue < 0.001 ? "< .001" : wnRes.pValue.toFixed(3);

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;background:#ffffff;font-family:system-ui,-apple-system,sans-serif;">
    <text x="${width / 2}" y="19" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escapeXml(title)}</text>
    ${grid}
    <polygon points="${bandPts}" fill="#dbeafe" opacity="0.45"/>
    <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="none" stroke="#94a3b8" stroke-width="1"/>
    <line x1="${sx(0).toFixed(1)}" y1="${sy(0).toFixed(1)}" x2="${sx(0.5).toFixed(1)}" y2="${sy(1).toFixed(1)}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,3"/>
    <path d="${pathD}" fill="none" stroke="#1d4ed8" stroke-width="1.8"/>
    <text x="${pad.left + plotW / 2}" y="${height - 10}" text-anchor="middle" font-size="10" fill="#334155">Frequency (cycles/period)</text>
    <text x="15" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="10" fill="#334155" transform="rotate(-90 15 ${pad.top + plotH / 2})">Cumulative Periodogram</text>
    <text x="${width - pad.right}" y="${pad.top + 14}" text-anchor="end" font-size="9.5" font-weight="600" fill="#1e3a8a">B = ${wnRes.bStat.toFixed(3)}, p = ${pTxt} (${wnRes.ciLevel}% KS band)</text>
  </svg>`;
}
