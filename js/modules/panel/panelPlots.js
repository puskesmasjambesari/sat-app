/**
 * js/modules/panel/panelPlots.js
 * Pure SVG Vector Plot Generators for Panel Data Analysis in SAT
 *
 * Plots:
 *  1. buildSpaghettiTrajectorySvg : Entity trajectories over time + cross-sectional mean curve
 *  2. buildFeCaterpillarSvg       : Fixed Effects caterpillar plot (alpha_i / lambda_t +/- CI)
 *  3. buildCoefForestPlotSvg      : Coefficient forest plot (single model or CEM/FEM/REM comparison)
 *  4. buildResidVsFittedSvg       : Residuals vs. Fitted values with zero line, +/-2SD & binned trend
 *  5. buildQQAndHistSvg           : Dual Normal Q-Q Plot & Standardized Residual Histogram
 */

import {
  normalPDF,
  normalQuantile,
  studentTQuantile
} from "../../core/math/distributions.js";

/* ============================================================================
 * 1. SHARED SVG UTILITIES
 * ========================================================================== */

function escXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function truncateLabel(str, maxLen = 22) {
  const s = String(str ?? "");
  return s.length > maxLen ? s.slice(0, maxLen - 1) + "…" : s;
}

function fmtTick(v) {
  if (!Number.isFinite(v)) return "";
  const abs = Math.abs(v);
  if (abs === 0) return "0";
  if (abs >= 1e5 || (abs > 0 && abs < 1e-3)) return v.toExponential(1);
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  if (abs >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

function niceTicks(minVal, maxVal, targetCount = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    return { min: -1, max: 1, ticks: [-1, -0.5, 0, 0.5, 1] };
  }
  let lo = minVal;
  let hi = maxVal;
  if (lo === hi) {
    const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.2 : 1;
    lo -= pad;
    hi += pad;
  }
  const range = hi - lo;
  const rawStep = range / Math.max(2, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let niceStep = mag;
  if (norm > 5) niceStep = 10 * mag;
  else if (norm > 2) niceStep = 5 * mag;
  else if (norm > 1) niceStep = 2 * mag;

  const niceMin = Math.floor(lo / niceStep) * niceStep;
  const niceMax = Math.ceil(hi / niceStep) * niceStep;
  const ticks = [];
  for (let v = niceMin; v <= niceMax + niceStep * 0.25; v += niceStep) {
    ticks.push(Math.abs(v) < niceStep * 1e-9 ? 0 : v);
    if (ticks.length > 12) break;
  }
  return { min: niceMin, max: niceMax, ticks };
}

function standardizeVector(arr) {
  const clean = [];
  for (let i = 0; i < arr.length; i++) {
    if (Number.isFinite(arr[i])) clean.push(arr[i]);
  }
  const n = clean.length;
  if (n < 2) return { std: [], mean: 0, sd: 1 };
  let mean = 0;
  for (let i = 0; i < n; i++) mean += clean[i];
  mean /= n;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = clean[i] - mean;
    ss += d * d;
  }
  const sd = Math.sqrt(ss / Math.max(1, n - 1)) || 1;
  const std = clean.map((v) => (v - mean) / sd);
  return { std, mean, sd };
}

/* ============================================================================
 * 2. PLOT 1: ENTITY TRAJECTORY / SPAGHETTI PLOT
 * ========================================================================== */

export function buildSpaghettiTrajectorySvg(panel, options = {}) {
  const W = 600;
  const H = 310;
  const pad = { top: 34, right: 24, bottom: 48, left: 62 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const { entities, times, y, G, T } = panel;
  const maxCurves = options.maxCurves || 50;

  // Y bounds
  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 0; i < y.length; i++) {
    if (y[i] < yMin) yMin = y[i];
    if (y[i] > yMax) yMax = y[i];
  }
  const yScaleInfo = niceTicks(yMin, yMax, 5);
  const mapX = (tIdx) =>
    T > 1 ? pad.left + (tIdx / (T - 1)) * plotW : pad.left + plotW / 2;
  const mapY = (val) =>
    pad.top +
    plotH -
    ((val - yScaleInfo.min) / Math.max(1e-12, yScaleInfo.max - yScaleInfo.min)) * plotH;

  // Subsample entities evenly if G > maxCurves
  const drawIndices = [];
  if (G <= maxCurves) {
    for (let g = 0; g < G; g++) drawIndices.push(g);
  } else {
    const step = G / maxCurves;
    for (let k = 0; k < maxCurves; k++) drawIndices.push(Math.floor(k * step));
  }

  // Mean trajectory across all entities at each time t
  const meanPts = [];
  for (let t = 0; t < T; t++) {
    const rows = times[t].rowIndices;
    if (rows.length === 0) continue;
    let s = 0;
    for (let k = 0; k < rows.length; k++) s += y[rows[k]];
    meanPts.push({ t, val: s / rows.length });
  }

  const lines = [];
  lines.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`
  );
  lines.push(
    `<text x="${W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">Entity Trajectories: ${escXml(panel.depVar)} over ${escXml(panel.timeVar)}</text>`
  );

  // Grid & Y ticks
  for (const tk of yScaleInfo.ticks) {
    const py = mapY(tk);
    lines.push(
      `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${pad.left - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
  }

  // Axes
  lines.push(
    `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );
  lines.push(
    `<line x1="${pad.left}" y1="${H - pad.bottom}" x2="${W - pad.right}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );

  // X ticks (up to 8 evenly spaced labels)
  const xStep = Math.max(1, Math.ceil(T / 8));
  for (let t = 0; t < T; t += xStep) {
    const px = mapX(t);
    lines.push(
      `<line x1="${px.toFixed(1)}" y1="${H - pad.bottom}" x2="${px.toFixed(1)}" y2="${H - pad.bottom + 4}" stroke="#64748b" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(truncateLabel(times[t].label, 10))}</text>`
    );
  }
  if ((T - 1) % xStep !== 0 && T > 1) {
    const px = mapX(T - 1);
    lines.push(
      `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(truncateLabel(times[T - 1].label, 10))}</text>`
    );
  }

  // Entity lines
  const palette = ["#93c5fd", "#a5b4fc", "#cbd5e1", "#99f6e4", "#bfdbfe"];
  for (let idx = 0; idx < drawIndices.length; idx++) {
    const g = drawIndices[idx];
    const ent = entities[g];
    const pts = [];
    for (let p = 0; p < ent.rowIndices.length; p++) {
      const px = mapX(ent.timeIndices[p]);
      const py = mapY(y[ent.rowIndices[p]]);
      pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
    }
    if (pts.length >= 2) {
      lines.push(
        `<polyline fill="none" stroke="${palette[idx % palette.length]}" stroke-width="1.1" stroke-opacity="0.7" points="${pts.join(" ")}"/>`
      );
    } else if (pts.length === 1) {
      const [cx, cy] = pts[0].split(",");
      lines.push(`<circle cx="${cx}" cy="${cy}" r="2" fill="#94a3b8" fill-opacity="0.7"/>`);
    }
  }

  // Bold Mean trajectory
  if (meanPts.length >= 2) {
    const mStr = meanPts
      .map((pt) => `${mapX(pt.t).toFixed(1)},${mapY(pt.val).toFixed(1)}`)
      .join(" ");
    lines.push(
      `<polyline fill="none" stroke="#1d4ed8" stroke-width="2.6" points="${mStr}"/>`
    );
    for (const pt of meanPts) {
      lines.push(
        `<circle cx="${mapX(pt.t).toFixed(1)}" cy="${mapY(pt.val).toFixed(1)}" r="2.8" fill="#1d4ed8"/>`
      );
    }
  }

  // Axis titles & Legend
  lines.push(
    `<text x="${pad.left + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="11" font-weight="500" fill="#334155">${escXml(panel.timeVar)}</text>`
  );
  lines.push(
    `<text x="16" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="11" font-weight="500" fill="#334155" transform="rotate(-90 16 ${pad.top + plotH / 2})">${escXml(panel.depVar)}</text>`
  );

  // Legend
  const lx = W - pad.right - 175;
  const ly = pad.top + 8;
  lines.push(
    `<rect x="${lx - 6}" y="${ly - 10}" width="176" height="22" rx="4" fill="#ffffff" fill-opacity="0.88" stroke="#e2e8f0"/>`
  );
  lines.push(`<line x1="${lx}" y1="${ly + 1}" x2="${lx + 16}" y2="${ly + 1}" stroke="#93c5fd" stroke-width="1.5"/>`);
  lines.push(`<text x="${lx + 20}" y="${ly + 4}" font-size="9.5" fill="#475569">Entities${G > maxCurves ? ` (${maxCurves}/${G})` : ""}</text>`);
  lines.push(`<line x1="${lx + 96}" y1="${ly + 1}" x2="${lx + 112}" y2="${ly + 1}" stroke="#1d4ed8" stroke-width="2.5"/>`);
  lines.push(`<text x="${lx + 116}" y="${ly + 4}" font-size="9.5" font-weight="600" fill="#1e293b">Mean</text>`);

  lines.push("</svg>");
  return lines.join("");
}

/* ============================================================================
 * 3. PLOT 2: FIXED EFFECTS CATERPILLAR PLOT (alpha_i / lambda_t +/- CI)
 * ========================================================================== */

export function buildFeCaterpillarSvg(feResult, options = {}) {
  const dimension = options.dimension || (feResult.effect === "time" ? "time" : "entity");
  const list =
    dimension === "time"
      ? feResult.fixedEffects?.time
      : feResult.fixedEffects?.entity;

  if (!Array.isArray(list) || list.length === 0) return null;

  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const alpha = Math.max(1e-6, Math.min(0.5, 1 - ciLevel / 100));
  const crit = studentTQuantile(1 - alpha / 2, Math.max(1, feResult.dfResid || 30));

  // Sort ascending by effect deviation
  let sorted = list
    .map((item) => ({
      label: item.label,
      effect: item.effect,
      lo: item.effect - crit * item.se,
      hi: item.effect + crit * item.se
    }))
    .sort((a, b) => a.effect - b.effect);

  let truncatedNote = "";
  const maxShow = 40;
  if (sorted.length > maxShow) {
    // Keep lowest 20 and highest 20 for clarity
    sorted = [...sorted.slice(0, 20), ...sorted.slice(sorted.length - 20)];
    truncatedNote = ` (Bottom 20 & Top 20 of ${list.length})`;
  }

  const W = 600;
  const H = 310;
  const pad = { top: 34, right: 24, bottom: 58, left: 62 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  let yMin = 0;
  let yMax = 0;
  for (const item of sorted) {
    if (item.lo < yMin) yMin = item.lo;
    if (item.hi > yMax) yMax = item.hi;
  }
  const yScale = niceTicks(yMin, yMax, 5);
  const M = sorted.length;

  const mapX = (idx) =>
    M > 1 ? pad.left + ((idx + 0.5) / M) * plotW : pad.left + plotW / 2;
  const mapY = (val) =>
    pad.top +
    plotH -
    ((val - yScale.min) / Math.max(1e-12, yScale.max - yScale.min)) * plotH;

  const lines = [];
  lines.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`
  );
  const titleDim = dimension === "time" ? "Time Fixed Effects (λt)" : "Entity Fixed Effects (αi)";
  lines.push(
    `<text x="${W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">${escXml(titleDim)} with ${ciLevel}% CI${escXml(truncatedNote)}</text>`
  );

  // Horizontal gridlines & Y ticks
  for (const tk of yScale.ticks) {
    const py = mapY(tk);
    lines.push(
      `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${pad.left - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
  }

  // Zero reference line
  const py0 = mapY(0);
  lines.push(
    `<line x1="${pad.left}" y1="${py0.toFixed(1)}" x2="${W - pad.right}" y2="${py0.toFixed(1)}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4,3"/>`
  );

  // Axes
  lines.push(
    `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );
  lines.push(
    `<line x1="${pad.left}" y1="${H - pad.bottom}" x2="${W - pad.right}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );

  // Whiskers & points
  const showAllLabels = M <= 22;
  const labelStride = showAllLabels ? 1 : Math.ceil(M / 14);

  for (let i = 0; i < M; i++) {
    const item = sorted[i];
    const px = mapX(i);
    const py = mapY(item.effect);
    const pyLo = mapY(item.lo);
    const pyHi = mapY(item.hi);
    const excludesZero = item.lo > 0 || item.hi < 0;
    const col = excludesZero ? "#1d4ed8" : "#64748b";

    lines.push(
      `<line x1="${px.toFixed(1)}" y1="${pyLo.toFixed(1)}" x2="${px.toFixed(1)}" y2="${pyHi.toFixed(1)}" stroke="${col}" stroke-width="1.4" stroke-opacity="0.75"/>`
    );
    lines.push(
      `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${M > 25 ? 2.5 : 3.2}" fill="${col}"/>`
    );

    if (i % labelStride === 0 || i === M - 1) {
      lines.push(
        `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 12}" text-anchor="end" font-size="9" fill="#475569" transform="rotate(-35 ${px.toFixed(1)} ${H - pad.bottom + 12})">${escXml(truncateLabel(item.label, 12))}</text>`
      );
    }
  }

  lines.push(
    `<text x="16" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="11" font-weight="500" fill="#334155" transform="rotate(-90 16 ${pad.top + plotH / 2})">Effect Deviation</text>`
  );
  lines.push("</svg>");
  return lines.join("");
}

/* ============================================================================
 * 4. PLOT 3: COEFFICIENT FOREST PLOT (SINGLE MODEL OR CEM/FEM/REM SUITE)
 * ========================================================================== */

export function buildCoefForestPlotSvg(modelResult, comparisonSuite = null, options = {}) {
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;

  // Build series list: either 3-model comparison or single active model
  const series = [];
  if (comparisonSuite && comparisonSuite.cem && comparisonSuite.fem && comparisonSuite.rem) {
    if (!comparisonSuite.cem.error) {
      series.push({ name: "Pooled OLS (CEM)", color: "#64748b", model: comparisonSuite.cem });
    }
    if (!comparisonSuite.fem.error) {
      series.push({ name: "Fixed Effects (FEM)", color: "#1d4ed8", model: comparisonSuite.fem });
    }
    if (!comparisonSuite.rem.error) {
      series.push({ name: "Random Effects (REM)", color: "#059669", model: comparisonSuite.rem });
    }
  } else if (modelResult && !modelResult.error) {
    series.push({
      name: modelResult.estimatorLabel || "Model",
      color: "#1d4ed8",
      model: modelResult
    });
  }

  if (series.length === 0) return null;

  // Collect non-intercept estimable slope labels
  const labelOrder = [];
  const labelSet = new Set();
  for (const s of series) {
    for (const p of s.model.parameters || []) {
      if (p.isIntercept || p.omitted || !Number.isFinite(p.estimate)) continue;
      if (!labelSet.has(p.label)) {
        labelSet.add(p.label);
        labelOrder.push(p.label);
      }
    }
  }

  if (labelOrder.length === 0) return null;

  // Limit to first 18 predictors if model is very wide
  const labels = labelOrder.slice(0, 18);
  const nRows = labels.length;

  let xMin = 0;
  let xMax = 0;
  const lookup = series.map((s) => {
    const m = new Map();
    for (const p of s.model.parameters || []) {
      if (!p.isIntercept && !p.omitted && Number.isFinite(p.estimate)) {
        m.set(p.label, p);
        if (labels.includes(p.label)) {
          if (Number.isFinite(p.ciLower) && p.ciLower < xMin) xMin = p.ciLower;
          if (Number.isFinite(p.ciUpper) && p.ciUpper > xMax) xMax = p.ciUpper;
          if (p.estimate < xMin) xMin = p.estimate;
          if (p.estimate > xMax) xMax = p.estimate;
        }
      }
    }
    return m;
  });

  const xScale = niceTicks(xMin, xMax, 6);
  const rowH = series.length > 1 ? 34 : 26;
  const W = 600;
  const pad = {
    top: series.length > 1 ? 52 : 34,
    right: 26,
    bottom: 42,
    left: 155
  };
  const plotW = W - pad.left - pad.right;
  const plotH = Math.max(90, nRows * rowH);
  const H = pad.top + plotH + pad.bottom;

  const mapX = (val) =>
    pad.left +
    ((val - xScale.min) / Math.max(1e-12, xScale.max - xScale.min)) * plotW;

  const lines = [];
  lines.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`
  );
  lines.push(
    `<text x="${W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">Coefficient Forest Plot (${ciLevel}% CI)</text>`
  );

  // Legend for multi-model comparison
  if (series.length > 1) {
    let lx = pad.left;
    for (const s of series) {
      lines.push(`<circle cx="${lx + 5}" cy="37" r="4" fill="${s.color}"/>`);
      lines.push(
        `<text x="${lx + 13}" y="40.5" font-size="10" fill="#334155">${escXml(s.name)}</text>`
      );
      lx += 145;
    }
  }

  // Vertical grid & X ticks
  for (const tk of xScale.ticks) {
    const px = mapX(tk);
    lines.push(
      `<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${pad.top + plotH}" stroke="#e2e8f0" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${px.toFixed(1)}" y="${pad.top + plotH + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
  }

  // Zero reference line
  const px0 = mapX(0);
  lines.push(
    `<line x1="${px0.toFixed(1)}" y1="${pad.top}" x2="${px0.toFixed(1)}" y2="${pad.top + plotH}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4,3"/>`
  );

  // Axes
  lines.push(
    `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#64748b" stroke-width="1.2"/>`
  );
  lines.push(
    `<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#64748b" stroke-width="1.2"/>`
  );

  // Draw rows
  const nS = series.length;
  for (let rIdx = 0; rIdx < nRows; rIdx++) {
    const lbl = labels[rIdx];
    const cyBase = pad.top + (rIdx + 0.5) * rowH;

    // Alternating subtle band
    if (rIdx % 2 === 1) {
      lines.push(
        `<rect x="${pad.left}" y="${(pad.top + rIdx * rowH).toFixed(1)}" width="${plotW}" height="${rowH}" fill="#f8fafc"/>`
      );
    }

    lines.push(
      `<text x="${pad.left - 8}" y="${(cyBase + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#1e293b">${escXml(truncateLabel(lbl, 22))}</text>`
    );

    for (let sIdx = 0; sIdx < nS; sIdx++) {
      const p = lookup[sIdx].get(lbl);
      if (!p) continue;
      const offset = nS > 1 ? (sIdx - (nS - 1) / 2) * 8 : 0;
      const cy = cyBase + offset;
      const col = series[sIdx].color;

      const pxEst = mapX(p.estimate);
      if (Number.isFinite(p.ciLower) && Number.isFinite(p.ciUpper)) {
        const pxLo = mapX(p.ciLower);
        const pxHi = mapX(p.ciUpper);
        lines.push(
          `<line x1="${pxLo.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${pxHi.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${col}" stroke-width="1.8"/>`
        );
        lines.push(
          `<line x1="${pxLo.toFixed(1)}" y1="${(cy - 3).toFixed(1)}" x2="${pxLo.toFixed(1)}" y2="${(cy + 3).toFixed(1)}" stroke="${col}" stroke-width="1.3"/>`
        );
        lines.push(
          `<line x1="${pxHi.toFixed(1)}" y1="${(cy - 3).toFixed(1)}" x2="${pxHi.toFixed(1)}" y2="${(cy + 3).toFixed(1)}" stroke="${col}" stroke-width="1.3"/>`
        );
      }
      lines.push(
        `<circle cx="${pxEst.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.4" fill="${col}" stroke="#ffffff" stroke-width="0.8"/>`
      );
    }
  }

  lines.push(
    `<text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="500" fill="#334155">Estimated Coefficient (B)</text>`
  );
  lines.push("</svg>");
  return lines.join("");
}

/* ============================================================================
 * 5. PLOT 4: RESIDUALS VS. FITTED VALUES
 * ========================================================================== */

export function buildResidVsFittedSvg(modelResult) {
  const fitted = modelResult?.fitted;
  const resid = modelResult?.residuals;
  if (!fitted || !resid || fitted.length !== resid.length || fitted.length < 3) return null;

  const N = fitted.length;
  const pts = [];
  for (let i = 0; i < N; i++) {
    if (Number.isFinite(fitted[i]) && Number.isFinite(resid[i])) {
      pts.push({ x: fitted[i], y: resid[i] });
    }
  }
  if (pts.length < 3) return null;

  // SD of residuals for +/-2SD reference bands
  let meanR = 0;
  for (const p of pts) meanR += p.y;
  meanR /= pts.length;
  let ssR = 0;
  for (const p of pts) {
    const d = p.y - meanR;
    ssR += d * d;
  }
  const sdR = Math.sqrt(ssR / Math.max(1, pts.length - 1));

  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = -2 * sdR;
  let yMax = 2 * sdR;
  for (const p of pts) {
    if (p.x < xMin) xMin = p.x;
    if (p.x > xMax) xMax = p.x;
    if (p.y < yMin) yMin = p.y;
    if (p.y > yMax) yMax = p.y;
  }

  const xScale = niceTicks(xMin, xMax, 5);
  const yScale = niceTicks(yMin, yMax, 5);

  const W = 580;
  const H = 300;
  const pad = { top: 32, right: 24, bottom: 46, left: 62 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const mapX = (v) =>
    pad.left + ((v - xScale.min) / Math.max(1e-12, xScale.max - xScale.min)) * plotW;
  const mapY = (v) =>
    pad.top + plotH - ((v - yScale.min) / Math.max(1e-12, yScale.max - yScale.min)) * plotH;

  // Binned trend curve (8 quantile bins)
  const sortedPts = [...pts].sort((a, b) => a.x - b.x);
  const nBins = Math.min(8, Math.max(3, Math.floor(sortedPts.length / 8)));
  const trendPts = [];
  for (let b = 0; b < nBins; b++) {
    const lo = Math.floor((b * sortedPts.length) / nBins);
    const hi = Math.floor(((b + 1) * sortedPts.length) / nBins);
    if (hi <= lo) continue;
    let sx = 0;
    let sy = 0;
    for (let k = lo; k < hi; k++) {
      sx += sortedPts[k].x;
      sy += sortedPts[k].y;
    }
    trendPts.push({ x: sx / (hi - lo), y: sy / (hi - lo) });
  }

  // Downsample scatter points if > 1200 to keep SVG lightweight
  const maxDots = 1200;
  const stride = pts.length > maxDots ? Math.ceil(pts.length / maxDots) : 1;

  const lines = [];
  lines.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`
  );
  lines.push(
    `<text x="${W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">Residuals vs. Fitted Values</text>`
  );

  // Gridlines
  for (const tk of yScale.ticks) {
    const py = mapY(tk);
    lines.push(
      `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${W - pad.right}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${pad.left - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
  }
  for (const tk of xScale.ticks) {
    const px = mapX(tk);
    lines.push(
      `<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${H - pad.bottom}" stroke="#f1f5f9" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 15}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
  }

  // +/-2 SD bands & zero line
  const py0 = mapY(0);
  const pyP2 = mapY(2 * sdR);
  const pyM2 = mapY(-2 * sdR);
  lines.push(
    `<line x1="${pad.left}" y1="${pyP2.toFixed(1)}" x2="${W - pad.right}" y2="${pyP2.toFixed(1)}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>`
  );
  lines.push(
    `<line x1="${pad.left}" y1="${pyM2.toFixed(1)}" x2="${W - pad.right}" y2="${pyM2.toFixed(1)}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>`
  );
  lines.push(
    `<line x1="${pad.left}" y1="${py0.toFixed(1)}" x2="${W - pad.right}" y2="${py0.toFixed(1)}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4,3"/>`
  );

  // Axes
  lines.push(
    `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );
  lines.push(
    `<line x1="${pad.left}" y1="${H - pad.bottom}" x2="${W - pad.right}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );

  // Scatter points
  for (let i = 0; i < pts.length; i += stride) {
    const p = pts[i];
    const isExtreme = sdR > 0 && Math.abs((p.y - meanR) / sdR) > 3;
    lines.push(
      `<circle cx="${mapX(p.x).toFixed(1)}" cy="${mapY(p.y).toFixed(1)}" r="${isExtreme ? 3.2 : 2.3}" fill="${isExtreme ? "#dc2626" : "#2563eb"}" fill-opacity="${isExtreme ? 0.85 : 0.45}"/>`
    );
  }

  // Binned trend line
  if (trendPts.length >= 2) {
    const tStr = trendPts
      .map((pt) => `${mapX(pt.x).toFixed(1)},${mapY(pt.y).toFixed(1)}`)
      .join(" ");
    lines.push(
      `<polyline fill="none" stroke="#f59e0b" stroke-width="2.1" points="${tStr}"/>`
    );
  }

  lines.push(
    `<text x="${pad.left + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="11" font-weight="500" fill="#334155">Fitted Values</text>`
  );
  lines.push(
    `<text x="16" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="11" font-weight="500" fill="#334155" transform="rotate(-90 16 ${pad.top + plotH / 2})">Residuals</text>`
  );
  lines.push("</svg>");
  return lines.join("");
}

/* ============================================================================
 * 6. PLOT 5: DUAL NORMAL Q-Q PLOT & STANDARDIZED RESIDUAL HISTOGRAM
 * ========================================================================== */

export function buildQQAndHistSvg(modelResult) {
  const resid = modelResult?.residuals;
  if (!resid || resid.length < 4) return null;

  const { std } = standardizeVector(resid);
  const n = std.length;
  if (n < 4) return null;

  const sorted = [...std].sort((a, b) => a - b);

  const W = 620;
  const H = 290;
  const halfW = 310;
  const pad = { top: 34, right: 20, bottom: 44, left: 48 };
  const plotW = halfW - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const lines = [];
  lines.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`
  );

  // --- LEFT PANEL: NORMAL Q-Q PLOT ---
  const theo = new Array(n);
  for (let i = 0; i < n; i++) {
    const p = (i + 0.5) / n;
    theo[i] = normalQuantile(p);
  }

  const qqMin = Math.min(-3, theo[0], sorted[0]);
  const qqMax = Math.max(3, theo[n - 1], sorted[n - 1]);
  const qqScale = niceTicks(qqMin, qqMax, 5);
  const mapQQX = (v) =>
    pad.left + ((v - qqScale.min) / Math.max(1e-12, qqScale.max - qqScale.min)) * plotW;
  const mapQQY = (v) =>
    pad.top + plotH - ((v - qqScale.min) / Math.max(1e-12, qqScale.max - qqScale.min)) * plotH;

  lines.push(
    `<text x="${pad.left + plotW / 2}" y="20" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">Normal Q-Q Plot (Std. Residuals)</text>`
  );

  for (const tk of qqScale.ticks) {
    const px = mapQQX(tk);
    const py = mapQQY(tk);
    lines.push(
      `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${pad.left + plotW}" y2="${py.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`
    );
    lines.push(
      `<line x1="${px.toFixed(1)}" y1="${pad.top}" x2="${px.toFixed(1)}" y2="${H - pad.bottom}" stroke="#f1f5f9" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${pad.left - 6}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
    lines.push(
      `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 14}" text-anchor="middle" font-size="9.5" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
  }

  // 45-degree reference line
  lines.push(
    `<line x1="${mapQQX(qqScale.min).toFixed(1)}" y1="${mapQQY(qqScale.min).toFixed(1)}" x2="${mapQQX(qqScale.max).toFixed(1)}" y2="${mapQQY(qqScale.max).toFixed(1)}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4,3"/>`
  );

  // Q-Q dots (stride if very large)
  const stride = n > 800 ? Math.ceil(n / 800) : 1;
  for (let i = 0; i < n; i += stride) {
    lines.push(
      `<circle cx="${mapQQX(theo[i]).toFixed(1)}" cy="${mapQQY(sorted[i]).toFixed(1)}" r="2.2" fill="#2563eb" fill-opacity="0.6"/>`
    );
  }

  lines.push(
    `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );
  lines.push(
    `<line x1="${pad.left}" y1="${H - pad.bottom}" x2="${pad.left + plotW}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );
  lines.push(
    `<text x="${pad.left + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="#334155">Theoretical Quantiles</text>`
  );
  lines.push(
    `<text x="14" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#334155" transform="rotate(-90 14 ${pad.top + plotH / 2})">Sample Quantiles</text>`
  );

  // --- RIGHT PANEL: STANDARDIZED RESIDUAL HISTOGRAM + NORMAL CURVE ---
  const rLeft = halfW + pad.left;
  const rPlotW = halfW - pad.left - pad.right;

  const hMin = Math.min(-3.2, sorted[0]);
  const hMax = Math.max(3.2, sorted[n - 1]);
  const nBins = Math.max(8, Math.min(20, Math.round(Math.sqrt(n))));
  const binW = (hMax - hMin) / nBins;
  const counts = new Int32Array(nBins);

  for (let i = 0; i < n; i++) {
    let b = Math.floor((sorted[i] - hMin) / binW);
    if (b >= nBins) b = nBins - 1;
    if (b < 0) b = 0;
    counts[b]++;
  }

  // Convert counts to density for direct comparison with standard Normal PDF
  const densities = Array.from(counts, (c) => c / (n * binW));
  let maxDens = normalPDF(0) * 1.1;
  for (let b = 0; b < nBins; b++) {
    if (densities[b] > maxDens) maxDens = densities[b] * 1.08;
  }

  const xHScale = niceTicks(hMin, hMax, 5);
  const yHScale = niceTicks(0, maxDens, 4);

  const mapHX = (v) =>
    rLeft + ((v - xHScale.min) / Math.max(1e-12, xHScale.max - xHScale.min)) * rPlotW;
  const mapHY = (v) =>
    pad.top + plotH - ((v - 0) / Math.max(1e-12, yHScale.max)) * plotH;

  lines.push(
    `<text x="${rLeft + rPlotW / 2}" y="20" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">Residual Histogram &amp; Normal Curve</text>`
  );

  for (const tk of yHScale.ticks) {
    const py = mapHY(tk);
    lines.push(
      `<line x1="${rLeft}" y1="${py.toFixed(1)}" x2="${rLeft + rPlotW}" y2="${py.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`
    );
    lines.push(
      `<text x="${rLeft - 6}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
  }
  for (const tk of xHScale.ticks) {
    const px = mapHX(tk);
    lines.push(
      `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 14}" text-anchor="middle" font-size="9.5" fill="#475569">${escXml(fmtTick(tk))}</text>`
    );
  }

  // Histogram bars
  for (let b = 0; b < nBins; b++) {
    const x0 = mapHX(hMin + b * binW);
    const x1 = mapHX(hMin + (b + 1) * binW);
    const py = mapHY(densities[b]);
    const barH = H - pad.bottom - py;
    lines.push(
      `<rect x="${x0.toFixed(1)}" y="${py.toFixed(1)}" width="${Math.max(1, x1 - x0 - 1).toFixed(1)}" height="${Math.max(0, barH).toFixed(1)}" fill="#93c5fd" stroke="#1d4ed8" stroke-width="0.8" fill-opacity="0.75"/>`
    );
  }

  // Standard Normal PDF overlay
  const curvePts = [];
  const nCurve = 60;
  for (let k = 0; k <= nCurve; k++) {
    const xv = xHScale.min + (k / nCurve) * (xHScale.max - xHScale.min);
    const yv = normalPDF(xv);
    curvePts.push(`${mapHX(xv).toFixed(1)},${mapHY(yv).toFixed(1)}`);
  }
  lines.push(
    `<polyline fill="none" stroke="#dc2626" stroke-width="1.8" points="${curvePts.join(" ")}"/>`
  );

  lines.push(
    `<line x1="${rLeft}" y1="${pad.top}" x2="${rLeft}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );
  lines.push(
    `<line x1="${rLeft}" y1="${H - pad.bottom}" x2="${rLeft + rPlotW}" y2="${H - pad.bottom}" stroke="#64748b" stroke-width="1.2"/>`
  );
  lines.push(
    `<text x="${rLeft + rPlotW / 2}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="#334155">Standardized Residuals (Z)</text>`
  );
  lines.push(
    `<text x="${halfW + 14}" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#334155" transform="rotate(-90 ${halfW + 14} ${pad.top + plotH / 2})">Density</text>`
  );

  lines.push("</svg>");
  return lines.join("");
}
