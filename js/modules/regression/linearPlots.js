/**
 * linearPlots.js — Shared SVG Diagnostic, Stability (CUSUM/CUSUMSQ),
 * Coefficient Forest Plot (STATA coefplot style) & Forecast Plots.
 * Designed for Simple Linear Regression and Multiple Linear Regression.
 * Zero DOM dependencies; outputs standalone APA/EViews-style SVG markup.
 */

import { dot, matVecMul } from "../../core/math/linalg.js";
import {
  normalPDF,
  normalQuantile,
  studentTQuantile
} from "../../core/math/distributions.js";

/* ============================================================================
 * INTERNAL SVG & AXIS HELPERS
 * ========================================================================== */

const FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif";
let _svgClipSeq = 0;

function nextClipId(prefix) {
  _svgClipSeq += 1;
  return `${prefix}_${_svgClipSeq}`;
}

function escXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function truncateLabel(str, maxLen = 22) {
  const s = String(str ?? "");
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
}

function niceStep(range, targetTicks = 5) {
  if (!Number.isFinite(range) || range <= 0) return 1;
  const rough = range / Math.max(2, targetTicks);
  const mag = Math.pow(10, Math.floor(Math.log10(rough)));
  const norm = rough / mag;
  let nice;
  if (norm <= 1.2) nice = 1;
  else if (norm <= 2.5) nice = 2;
  else if (norm <= 5.5) nice = 5;
  else nice = 10;
  return nice * mag;
}

function computeAxisTicks(minVal, maxVal, targetTicks = 5, padRatio = 0.06) {
  let lo = Number.isFinite(minVal) ? minVal : 0;
  let hi = Number.isFinite(maxVal) ? maxVal : 1;
  if (lo > hi) {
    const tmp = lo;
    lo = hi;
    hi = tmp;
  }
  let span = hi - lo;
  if (span < 1e-12) {
    const pad = Math.abs(lo) > 1e-6 ? Math.abs(lo) * 0.1 : 1;
    lo -= pad;
    hi += pad;
    span = hi - lo;
  } else if (padRatio > 0) {
    lo -= span * padRatio;
    hi += span * padRatio;
    span = hi - lo;
  }

  const step = niceStep(span, targetTicks);
  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const ticks = [];
  const maxIter = 20;
  for (let i = 0; i <= maxIter; i++) {
    const v = start + i * step;
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    if (v >= end - step * 1e-6) break;
  }
  return {
    min: ticks[0],
    max: ticks[ticks.length - 1],
    step,
    ticks
  };
}

function formatTick(v) {
  if (!Number.isFinite(v)) return "";
  if (v === 0) return "0";
  const absV = Math.abs(v);
  if (absV >= 1e5 || (absV > 0 && absV < 1e-3)) {
    return v.toExponential(1);
  }
  if (Math.abs(v - Math.round(v)) < 1e-9) {
    return String(Math.round(v));
  }
  if (absV >= 100) return v.toFixed(1).replace(/\.0$/, "");
  if (absV >= 1) return v.toFixed(2).replace(/\.?0+$/, "");
  return v.toFixed(3).replace(/\.?0+$/, "");
}

function createScaler(domainMin, domainMax, rangeStart, rangeEnd) {
  const span = domainMax - domainMin;
  if (!Number.isFinite(span) || Math.abs(span) < 1e-15) {
    return () => 0.5 * (rangeStart + rangeEnd);
  }
  return (val) => rangeStart + ((val - domainMin) / span) * (rangeEnd - rangeStart);
}

function renderFrame({
  width,
  height,
  margin,
  xAxis,
  yAxis,
  xLabel,
  yLabel,
  title,
  subtitle = "",
  xLabelY = null
}) {
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const sx = createScaler(xAxis.min, xAxis.max, margin.left, margin.left + plotW);
  const sy = createScaler(yAxis.min, yAxis.max, margin.top + plotH, margin.top);

  const parts = [];
  parts.push(`<rect x="0" y="0" width="${width}" height="${height}" fill="#ffffff"/>`);
  parts.push(
    `<rect x="${margin.left}" y="${margin.top}" width="${plotW}" height="${plotH}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>`
  );

  // Horizontal gridlines & Y ticks
  for (const t of yAxis.ticks) {
    const py = sy(t);
    parts.push(
      `<line x1="${margin.left}" y1="${py.toFixed(2)}" x2="${margin.left + plotW}" y2="${py.toFixed(2)}" stroke="#e2e8f0" stroke-width="1"/>`
    );
    parts.push(
      `<line x1="${margin.left - 4}" y1="${py.toFixed(2)}" x2="${margin.left}" y2="${py.toFixed(2)}" stroke="#64748b" stroke-width="1"/>`
    );
    parts.push(
      `<text x="${margin.left - 8}" y="${(py + 3.5).toFixed(2)}" text-anchor="end" font-family="${FONT_FAMILY}" font-size="10.5" fill="#475569">${escXml(formatTick(t))}</text>`
    );
  }

  // Vertical gridlines & X ticks
  for (const t of xAxis.ticks) {
    const px = sx(t);
    parts.push(
      `<line x1="${px.toFixed(2)}" y1="${margin.top}" x2="${px.toFixed(2)}" y2="${margin.top + plotH}" stroke="#e2e8f0" stroke-width="1"/>`
    );
    parts.push(
      `<line x1="${px.toFixed(2)}" y1="${margin.top + plotH}" x2="${px.toFixed(2)}" y2="${margin.top + plotH + 4}" stroke="#64748b" stroke-width="1"/>`
    );
    parts.push(
      `<text x="${px.toFixed(2)}" y="${margin.top + plotH + 16}" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="10.5" fill="#475569">${escXml(formatTick(t))}</text>`
    );
  }

  // Axes borders
  parts.push(
    `<line x1="${margin.left}" y1="${margin.top + plotH}" x2="${margin.left + plotW}" y2="${margin.top + plotH}" stroke="#475569" stroke-width="1.2"/>`
  );
  parts.push(
    `<line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${margin.top + plotH}" stroke="#475569" stroke-width="1.2"/>`
  );

  // Title & Subtitle
  parts.push(
    `<text x="${margin.left + plotW / 2}" y="20" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="13" font-weight="600" fill="#0f172a">${escXml(title)}</text>`
  );
  if (subtitle) {
    parts.push(
      `<text x="${margin.left + plotW / 2}" y="34" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="10.5" fill="#64748b">${escXml(subtitle)}</text>`
    );
  }

  // Axis Labels
  const finalXLabelY = xLabelY ?? height - 10;
  parts.push(
    `<text x="${margin.left + plotW / 2}" y="${finalXLabelY}" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="11.5" font-weight="600" fill="#1e293b">${escXml(xLabel)}</text>`
  );
  const yLabelY = margin.top + plotH / 2;
  parts.push(
    `<text x="16" y="${yLabelY.toFixed(2)}" transform="rotate(-90 16 ${yLabelY.toFixed(2)})" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="11.5" font-weight="600" fill="#1e293b">${escXml(yLabel)}</text>`
  );

  return {
    bgSvg: parts.join(""),
    sx,
    sy,
    plotW,
    plotH
  };
}

function wrapSvg(width, height, inner) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;height:auto;display:block;margin:0 auto;">${inner}</svg>`;
}

function pointRadius(n) {
  if (n > 400) return 2.1;
  if (n > 150) return 2.8;
  return 3.6;
}

/* ============================================================================
 * 1. SCATTER PLOT WITH FITTED LINE, CI & PI BANDS (SLR) / OBS VS PRED (MLR)
 * ========================================================================== */

export function buildScatterFitSVG(model, { showPI = true } = {}) {
  const width = 580;
  const n = model.n;
  const y = model.data.y;
  const rPt = pointRadius(n);

  // Simple Linear Regression mode: X vs Y + Fitted Line + CI Band + PI Band
  if (model.xNames.length === 1) {
    const height = 368;
    const margin = { top: 46, right: 24, bottom: 72, left: 64 };
    const x = model.data.Xcols[0];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      if (x[i] < minX) minX = x[i];
      if (x[i] > maxX) maxX = x[i];
      if (y[i] < minY) minY = y[i];
      if (y[i] > maxY) maxY = y[i];
    }

    const ciLevel = model.ciLevel || 95;
    const alpha = 1 - ciLevel / 100;
    const tCrit = model.dfRes > 0 ? studentTQuantile(1 - alpha / 2, model.dfRes) : 1.96;
    const b0 = model.includeIntercept && !model.coefficients[0].aliased ? model.coefficients[0].b : 0;
    const slopeObj = model.includeIntercept ? model.coefficients[1] : model.coefficients[0];
    const b1 = slopeObj && !slopeObj.aliased ? slopeObj.b : 0;

    // Prediction Interval is exact for homoskedastic/unweighted OLS
    const drawPI = showPI && !model.isWLS && Number.isFinite(model.summary.mse) && model.summary.mse > 0;
    const mse = drawPI ? model.summary.mse : 0;

    const gridSteps = 50;
    const xSpan = maxX - minX > 1e-12 ? maxX - minX : 1;
    const gridPts = [];
    for (let s = 0; s <= gridSteps; s++) {
      const xg = minX + (s / gridSteps) * xSpan;
      const yg = b0 + b1 * xg;
      const xFull = model.includeIntercept ? [1, xg] : [xg];
      const xAct = model.activeCols.map((c) => xFull[c]);
      const varMean = xAct.length > 0 ? Math.max(0, dot(xAct, matVecMul(model.covMatrix, xAct))) : 0;
      const halfCi = tCrit * Math.sqrt(varMean);
      const halfPi = drawPI ? tCrit * Math.sqrt(mse + varMean) : halfCi;

      const ciLo = yg - halfCi;
      const ciHi = yg + halfCi;
      const piLo = yg - halfPi;
      const piHi = yg + halfPi;

      if (piLo < minY) minY = piLo;
      if (piHi > maxY) maxY = piHi;
      gridPts.push({ x: xg, y: yg, ciLo, ciHi, piLo, piHi });
    }

    const xAxis = computeAxisTicks(minX, maxX, 6, 0.05);
    const yAxis = computeAxisTicks(minY, maxY, 6, 0.05);
    const bandTxt = drawPI
      ? `${ciLevel}% CI & PI (${model.seMethod})`
      : `${ciLevel}% CI (${model.seMethod})`;

    const frame = renderFrame({
      width,
      height,
      margin,
      xAxis,
      yAxis,
      xLabel: model.xNames[0],
      yLabel: model.yName,
      title: `Regression Fit: ${model.yName} vs. ${model.xNames[0]}`,
      subtitle: `R² = ${model.summary.r2.toFixed(3)} | ${bandTxt}`,
      xLabelY: height - 34
    });

    const { sx, sy } = frame;
    const clipId = nextClipId("clip_scatter_fit");
    let body = `<defs><clipPath id="${clipId}"><rect x="${margin.left}" y="${margin.top}" width="${frame.plotW}" height="${frame.plotH}"/></clipPath></defs>`;
    body += `<g clip-path="url(#${clipId})">`;

    // Outer Prediction Interval dashed bounds
    if (drawPI) {
      const piUpD = gridPts.map((pt, i) => `${i === 0 ? "M" : "L"}${sx(pt.x).toFixed(2)},${sy(pt.piHi).toFixed(2)}`).join(" ");
      const piLoD = gridPts.map((pt, i) => `${i === 0 ? "M" : "L"}${sx(pt.x).toFixed(2)},${sy(pt.piLo).toFixed(2)}`).join(" ");
      body += `<path d="${piUpD}" fill="none" stroke="#ea580c" stroke-width="1.3" stroke-dasharray="6,4"/>`;
      body += `<path d="${piLoD}" fill="none" stroke="#ea580c" stroke-width="1.3" stroke-dasharray="6,4"/>`;
    }

    // Inner Confidence Interval shaded band
    const upperPoly = gridPts.map((pt) => `${sx(pt.x).toFixed(2)},${sy(pt.ciHi).toFixed(2)}`).join(" ");
    const lowerPoly = gridPts
      .slice()
      .reverse()
      .map((pt) => `${sx(pt.x).toFixed(2)},${sy(pt.ciLo).toFixed(2)}`)
      .join(" ");
    body += `<polygon points="${upperPoly} ${lowerPoly}" fill="#3b82f6" fill-opacity="0.18" stroke="none"/>`;

    const ciUpD = gridPts.map((pt, i) => `${i === 0 ? "M" : "L"}${sx(pt.x).toFixed(2)},${sy(pt.ciHi).toFixed(2)}`).join(" ");
    const ciLoD = gridPts.map((pt, i) => `${i === 0 ? "M" : "L"}${sx(pt.x).toFixed(2)},${sy(pt.ciLo).toFixed(2)}`).join(" ");
    body += `<path d="${ciUpD}" fill="none" stroke="#60a5fa" stroke-width="1" stroke-dasharray="3,2"/>`;
    body += `<path d="${ciLoD}" fill="none" stroke="#60a5fa" stroke-width="1" stroke-dasharray="3,2"/>`;

    // Observed scatter points
    for (let i = 0; i < n; i++) {
      body += `<circle cx="${sx(x[i]).toFixed(2)}" cy="${sy(y[i]).toFixed(2)}" r="${rPt}" fill="#1d4ed8" fill-opacity="0.68" stroke="#ffffff" stroke-width="0.6"/>`;
    }

    // Fitted line
    const fitPath = `M${sx(gridPts[0].x).toFixed(2)},${sy(gridPts[0].y).toFixed(2)} L${sx(gridPts[gridSteps].x).toFixed(2)},${sy(gridPts[gridSteps].y).toFixed(2)}`;
    body += `<path d="${fitPath}" fill="none" stroke="#dc2626" stroke-width="2.2"/>`;
    body += `</g>`;

    // Bottom horizontal legend
    const legY = height - 12;
    let curX = margin.left;
    body += `<circle cx="${curX + 6}" cy="${legY - 3}" r="3.4" fill="#1d4ed8" fill-opacity="0.75"/>`;
    body += `<text x="${curX + 15}" y="${legY}" font-family="${FONT_FAMILY}" font-size="10.2" fill="#334155">Observed</text>`;
    curX += 76;

    body += `<line x1="${curX}" y1="${legY - 3}" x2="${curX + 18}" y2="${legY - 3}" stroke="#dc2626" stroke-width="2.2"/>`;
    body += `<text x="${curX + 23}" y="${legY}" font-family="${FONT_FAMILY}" font-size="10.2" fill="#334155">Fitted Line</text>`;
    curX += 88;

    body += `<rect x="${curX}" y="${legY - 8}" width="16" height="9" fill="#3b82f6" fill-opacity="0.22" stroke="#60a5fa" stroke-width="0.9"/>`;
    body += `<text x="${curX + 21}" y="${legY}" font-family="${FONT_FAMILY}" font-size="10.2" fill="#334155">${ciLevel}% CI (Mean)</text>`;
    curX += 112;

    if (drawPI) {
      body += `<line x1="${curX}" y1="${legY - 3}" x2="${curX + 18}" y2="${legY - 3}" stroke="#ea580c" stroke-width="1.5" stroke-dasharray="5,3"/>`;
      body += `<text x="${curX + 23}" y="${legY}" font-family="${FONT_FAMILY}" font-size="10.2" fill="#334155">${ciLevel}% PI (Obs.)</text>`;
    }

    return wrapSvg(width, height, frame.bgSvg + body);
  }

  // Multiple Linear Regression mode: Observed Y vs Predicted Y
  const height = 340;
  const margin = { top: 46, right: 24, bottom: 48, left: 64 };
  const yPred = model.diagnostics.yPred;
  let minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    if (y[i] < minV) minV = y[i];
    if (y[i] > maxV) maxV = y[i];
    if (yPred[i] < minV) minV = yPred[i];
    if (yPred[i] > maxV) maxV = yPred[i];
  }
  const axis = computeAxisTicks(minV, maxV, 6, 0.05);
  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis: axis,
    yAxis: axis,
    xLabel: `Predicted ${model.yName}`,
    yLabel: `Observed ${model.yName}`,
    title: `Observed vs. Predicted Values (${model.yName})`,
    subtitle: `R² = ${model.summary.r2.toFixed(3)} | Adj. R² = ${model.summary.adjR2.toFixed(3)}`
  });

  const { sx, sy } = frame;
  let body = `<line x1="${sx(axis.min).toFixed(2)}" y1="${sy(axis.min).toFixed(2)}" x2="${sx(axis.max).toFixed(2)}" y2="${sy(axis.max).toFixed(2)}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,4"/>`;
  for (let i = 0; i < n; i++) {
    body += `<circle cx="${sx(yPred[i]).toFixed(2)}" cy="${sy(y[i]).toFixed(2)}" r="${rPt}" fill="#1d4ed8" fill-opacity="0.65" stroke="#ffffff" stroke-width="0.6"/>`;
  }
  return wrapSvg(width, height, frame.bgSvg + body);
}

/* ============================================================================
 * 2. RESIDUALS VS PREDICTED PLOT (ZPRED VS SRESID) — HOMOSCEDASTICITY CHECK
 * ========================================================================== */

export function buildZpredSresidSVG(model) {
  const width = 560;
  const height = 330;
  const margin = { top: 44, right: 24, bottom: 48, left: 60 };
  const zPred = model.diagnostics.zPred;
  const sResid = model.diagnostics.sResid;
  const n = model.n;
  const rPt = pointRadius(n);

  let minX = Infinity, maxX = -Infinity, minY = -2.2, maxY = 2.2;
  for (let i = 0; i < n; i++) {
    if (zPred[i] < minX) minX = zPred[i];
    if (zPred[i] > maxX) maxX = zPred[i];
    if (sResid[i] < minY) minY = sResid[i];
    if (sResid[i] > maxY) maxY = sResid[i];
  }

  const xAxis = computeAxisTicks(minX, maxX, 6, 0.06);
  const yAxis = computeAxisTicks(minY, maxY, 6, 0.08);
  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis,
    yAxis,
    xLabel: "Standardized Predicted Value (ZPRED)",
    yLabel: "Studentized Residual (SRESID)",
    title: "Residuals vs. Predicted Values (ZPRED vs. SRESID)",
    subtitle: `Dependent Variable: ${model.yName}`
  });

  const { sx, sy } = frame;
  let body = "";

  const y0 = sy(0);
  body += `<line x1="${margin.left}" y1="${y0.toFixed(2)}" x2="${margin.left + frame.plotW}" y2="${y0.toFixed(2)}" stroke="#334155" stroke-width="1.4" stroke-dasharray="5,4"/>`;
  for (const ref of [-2, 2]) {
    if (ref >= yAxis.min && ref <= yAxis.max) {
      const yr = sy(ref);
      body += `<line x1="${margin.left}" y1="${yr.toFixed(2)}" x2="${margin.left + frame.plotW}" y2="${yr.toFixed(2)}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,3"/>`;
    }
  }

  for (let i = 0; i < n; i++) {
    const isExt = Math.abs(sResid[i]) > 3;
    const fill = isExt ? "#dc2626" : "#0f766e";
    body += `<circle cx="${sx(zPred[i]).toFixed(2)}" cy="${sy(sResid[i]).toFixed(2)}" r="${rPt}" fill="${fill}" fill-opacity="0.7" stroke="#ffffff" stroke-width="0.6"/>`;
  }

  return wrapSvg(width, height, frame.bgSvg + body);
}

/* ============================================================================
 * 3. NORMAL Q-Q PLOT OF STANDARDIZED RESIDUALS (JASP / SPSS PARITY)
 * ========================================================================== */

export function buildQQPlotSVG(model) {
  const width = 560;
  const height = 330;
  const margin = { top: 44, right: 24, bottom: 48, left: 60 };
  const sorted = model.diagnostics.zResid.slice().sort((a, b) => a - b);
  const n = sorted.length;
  const rPt = pointRadius(n);

  const theo = new Array(n);
  let minV = -2.5;
  let maxV = 2.5;
  for (let i = 0; i < n; i++) {
    const p = (i + 1 - 0.375) / (n + 0.25);
    const q = normalQuantile(p);
    theo[i] = q;
    if (q < minV) minV = q;
    if (q > maxV) maxV = q;
    if (sorted[i] < minV) minV = sorted[i];
    if (sorted[i] > maxV) maxV = sorted[i];
  }

  const xAxis = computeAxisTicks(theo[0], theo[n - 1], 6, 0.08);
  const yAxis = computeAxisTicks(minV, maxV, 6, 0.08);
  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis,
    yAxis,
    xLabel: "Theoretical Normal Quantiles",
    yLabel: "Standardized Residuals (ZRESID)",
    title: "Normal Q-Q Plot of Standardized Residuals",
    subtitle: `Dependent Variable: ${model.yName}`
  });

  const { sx, sy } = frame;
  const clipId = nextClipId("clip_qq_plot");
  const lineMin = Math.max(xAxis.min, yAxis.min);
  const lineMax = Math.min(xAxis.max, yAxis.max);

  let body = `<defs><clipPath id="${clipId}"><rect x="${margin.left}" y="${margin.top}" width="${frame.plotW}" height="${frame.plotH}"/></clipPath></defs>`;
  body += `<g clip-path="url(#${clipId})">`;
  body += `<line x1="${sx(lineMin).toFixed(2)}" y1="${sy(lineMin).toFixed(2)}" x2="${sx(lineMax).toFixed(2)}" y2="${sy(lineMax).toFixed(2)}" stroke="#dc2626" stroke-width="1.8"/>`;

  for (let i = 0; i < n; i++) {
    body += `<circle cx="${sx(theo[i]).toFixed(2)}" cy="${sy(sorted[i]).toFixed(2)}" r="${rPt}" fill="#2563eb" fill-opacity="0.72" stroke="#ffffff" stroke-width="0.6"/>`;
  }
  body += `</g>`;

  return wrapSvg(width, height, frame.bgSvg + body);
}

/* ============================================================================
 * 4. HISTOGRAM OF STANDARDIZED RESIDUALS WITH NORMAL CURVE
 * ========================================================================== */

export function buildResidualHistogramSVG(model) {
  const width = 560;
  const height = 330;
  const margin = { top: 44, right: 24, bottom: 48, left: 60 };
  const z = model.diagnostics.zResid;
  const n = z.length;

  let minZ = -3;
  let maxZ = 3;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    if (z[i] < minZ) minZ = z[i];
    if (z[i] > maxZ) maxZ = z[i];
    sum += z[i];
  }
  const meanZ = sum / n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (z[i] - meanZ) * (z[i] - meanZ);
  const sdZ = n > 1 ? Math.sqrt(ss / (n - 1)) : 1;

  const sorted = z.slice().sort((a, b) => a - b);
  const q1 = sorted[Math.floor(0.25 * (n - 1))];
  const q3 = sorted[Math.floor(0.75 * (n - 1))];
  const iqr = q3 - q1;
  let numBins = Math.ceil(Math.log2(n) + 1);
  if (iqr > 1e-9 && n >= 15) {
    const fdWidth = (2 * iqr) / Math.cbrt(n);
    const fdBins = Math.round((maxZ - minZ) / fdWidth);
    if (Number.isFinite(fdBins) && fdBins >= 7) numBins = fdBins;
  }
  numBins = Math.max(7, Math.min(18, numBins));

  const xLo = Math.floor(minZ * 2) / 2;
  const xHi = Math.ceil(maxZ * 2) / 2;
  const binWidth = (xHi - xLo) / numBins;
  const counts = new Array(numBins).fill(0);
  for (let i = 0; i < n; i++) {
    let idx = Math.floor((z[i] - xLo) / binWidth);
    if (idx < 0) idx = 0;
    if (idx >= numBins) idx = numBins - 1;
    counts[idx]++;
  }

  const normalPeakFreq = n * binWidth * normalPDF(0);
  let maxFreq = normalPeakFreq;
  for (let b = 0; b < numBins; b++) {
    if (counts[b] > maxFreq) maxFreq = counts[b];
  }

  const xAxis = computeAxisTicks(xLo, xHi, 7, 0);
  const yAxis = computeAxisTicks(0, maxFreq * 1.12, 5, 0);
  yAxis.min = 0;

  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis,
    yAxis,
    xLabel: "Regression Standardized Residual (ZRESID)",
    yLabel: "Frequency",
    title: "Histogram of Standardized Residuals",
    subtitle: `N = ${n} | Mean = ${meanZ.toFixed(3)} | SD = ${sdZ.toFixed(3)}`
  });

  const { sx, sy } = frame;
  const baseY = sy(0);
  let body = "";

  for (let b = 0; b < numBins; b++) {
    const x0 = xLo + b * binWidth;
    const x1 = x0 + binWidth;
    const px0 = sx(x0);
    const px1 = sx(x1);
    const py = sy(counts[b]);
    const barW = Math.max(1, px1 - px0 - 1.5);
    const barH = Math.max(0, baseY - py);
    body += `<rect x="${(px0 + 0.75).toFixed(2)}" y="${py.toFixed(2)}" width="${barW.toFixed(2)}" height="${barH.toFixed(2)}" fill="#3b82f6" fill-opacity="0.65" stroke="#1d4ed8" stroke-width="0.9"/>`;
  }

  const curveSteps = 80;
  let pathD = "";
  for (let s = 0; s <= curveSteps; s++) {
    const xv = xAxis.min + (s / curveSteps) * (xAxis.max - xAxis.min);
    const yv = n * binWidth * normalPDF(xv);
    const cmd = s === 0 ? "M" : "L";
    pathD += `${cmd}${sx(xv).toFixed(2)},${sy(yv).toFixed(2)} `;
  }
  body += `<path d="${pathD.trim()}" fill="none" stroke="#dc2626" stroke-width="2.1"/>`;

  return wrapSvg(width, height, frame.bgSvg + body);
}

/* ============================================================================
 * 5. OUTLIER INDEX PLOT (ZRESID WITH ±THRESHOLD)
 * ========================================================================== */

export function buildOutlierIndexSVG(model, { usedIndices = null, threshold = 3.0 } = {}) {
  const width = 560;
  const height = 320;
  const margin = { top: 44, right: 34, bottom: 48, left: 60 };
  const zResid = model.diagnostics.zResid;
  const n = model.n;
  const cutoff = Number.isFinite(threshold) && threshold > 0 ? threshold : 3.0;

  let minY = -(cutoff + 0.5);
  let maxY = cutoff + 0.5;
  for (let i = 0; i < n; i++) {
    if (zResid[i] < minY) minY = zResid[i];
    if (zResid[i] > maxY) maxY = zResid[i];
  }

  const xAxis = computeAxisTicks(1, n, 6, 0.03);
  const yAxis = computeAxisTicks(minY, maxY, 6, 0.08);
  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis,
    yAxis,
    xLabel: "Observation Index",
    yLabel: "Standardized Residual (ZRESID)",
    title: "Outlier Detection Index Plot",
    subtitle: `Cutoff: ±${cutoff.toFixed(1)} SD`
  });

  const { sx, sy } = frame;
  const y0 = sy(0);
  const yPos = sy(cutoff);
  const yNeg = sy(-cutoff);
  const rPt = pointRadius(n);

  let body = "";
  body += `<line x1="${margin.left}" y1="${y0.toFixed(2)}" x2="${margin.left + frame.plotW}" y2="${y0.toFixed(2)}" stroke="#475569" stroke-width="1.2" stroke-dasharray="4,3"/>`;
  body += `<line x1="${margin.left}" y1="${yPos.toFixed(2)}" x2="${margin.left + frame.plotW}" y2="${yPos.toFixed(2)}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3"/>`;
  body += `<line x1="${margin.left}" y1="${yNeg.toFixed(2)}" x2="${margin.left + frame.plotW}" y2="${yNeg.toFixed(2)}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3"/>`;
  body += `<text x="${margin.left + frame.plotW + 4}" y="${(yPos + 3.5).toFixed(2)}" font-family="${FONT_FAMILY}" font-size="10" font-weight="600" fill="#dc2626">+${cutoff.toFixed(1)}</text>`;
  body += `<text x="${margin.left + frame.plotW + 4}" y="${(yNeg + 3.5).toFixed(2)}" font-family="${FONT_FAMILY}" font-size="10" font-weight="600" fill="#dc2626">-${cutoff.toFixed(1)}</text>`;

  for (let i = 0; i < n; i++) {
    const px = sx(i + 1);
    const py = sy(zResid[i]);
    const isOut = Math.abs(zResid[i]) > cutoff;
    const strokeCol = isOut ? "#fca5a5" : "#cbd5e1";
    const dotCol = isOut ? "#dc2626" : "#7c3aed";
    body += `<line x1="${px.toFixed(2)}" y1="${y0.toFixed(2)}" x2="${px.toFixed(2)}" y2="${py.toFixed(2)}" stroke="${strokeCol}" stroke-width="1"/>`;
    body += `<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="${isOut ? rPt + 1 : rPt}" fill="${dotCol}" fill-opacity="0.82"/>`;
    if (isOut) {
      const caseNum = Array.isArray(usedIndices) && usedIndices[i] !== undefined ? usedIndices[i] + 1 : i + 1;
      const ly = zResid[i] >= 0 ? py - 7 : py + 12;
      body += `<text x="${px.toFixed(2)}" y="${ly.toFixed(2)}" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="9.5" font-weight="600" fill="#b91c1c">#${caseNum}</text>`;
    }
  }

  return wrapSvg(width, height, frame.bgSvg + body);
}

/* ============================================================================
 * 6. COOK'S DISTANCE INFLUENCE PLOT
 * ========================================================================== */

export function buildCooksDistanceSVG(model, { usedIndices = null } = {}) {
  const width = 560;
  const height = 310;
  const margin = { top: 44, right: 28, bottom: 48, left: 62 };
  const cooksD = model.diagnostics.cooksD;
  const n = model.n;
  const cutoff = 4 / n;

  let maxD = cutoff * 1.3;
  for (let i = 0; i < n; i++) {
    if (cooksD[i] > maxD) maxD = cooksD[i];
  }

  const xAxis = computeAxisTicks(1, n, 6, 0.03);
  const yAxis = computeAxisTicks(0, maxD * 1.1, 5, 0);
  yAxis.min = 0;

  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis,
    yAxis,
    xLabel: "Observation Index",
    yLabel: "Cook's Distance",
    title: "Cook's Distance Influence Plot",
    subtitle: `Reference Threshold: 4/n = ${cutoff.toFixed(3)}`
  });

  const { sx, sy } = frame;
  const baseY = sy(0);
  const cutY = sy(cutoff);
  let body = "";

  body += `<line x1="${margin.left}" y1="${cutY.toFixed(2)}" x2="${margin.left + frame.plotW}" y2="${cutY.toFixed(2)}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,3"/>`;

  const flagged = [];
  for (let i = 0; i < n; i++) {
    if (cooksD[i] > cutoff) flagged.push({ i, val: cooksD[i] });
  }
  flagged.sort((a, b) => b.val - a.val);
  const labelSet = new Set(flagged.slice(0, 5).map((o) => o.i));

  for (let i = 0; i < n; i++) {
    const px = sx(i + 1);
    const py = sy(cooksD[i]);
    const isHigh = cooksD[i] > cutoff;
    const col = isHigh ? "#dc2626" : "#0284c7";
    body += `<line x1="${px.toFixed(2)}" y1="${baseY.toFixed(2)}" x2="${px.toFixed(2)}" y2="${py.toFixed(2)}" stroke="${col}" stroke-width="${isHigh ? 1.8 : 1.2}" stroke-opacity="0.8"/>`;
    body += `<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="${isHigh ? 3.5 : 2.3}" fill="${col}"/>`;
    if (labelSet.has(i)) {
      const caseNum = Array.isArray(usedIndices) && usedIndices[i] !== undefined ? usedIndices[i] + 1 : i + 1;
      body += `<text x="${px.toFixed(2)}" y="${(py - 6).toFixed(2)}" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="9.5" font-weight="600" fill="#b91c1c">#${caseNum}</text>`;
    }
  }

  return wrapSvg(width, height, frame.bgSvg + body);
}

/* ============================================================================
 * 7. COEFFICIENT FOREST PLOT (STATA COEFPLOT / R DOTWHISKER STYLE FOR MLR)
 * ========================================================================== */

/**
 * Generates a horizontal forest plot of regression coefficients with CI error bars.
 *
 * @param {Object} model - Output from fitLinearModel()
 * @param {Object} [opts]
 * @param {boolean} [opts.standardized=true] - Plot standardized Beta (true) or unstandardized B (false)
 * @param {boolean} [opts.includeIntercept=false] - Whether to include intercept term (only when standardized=false)
 */
export function buildCoefficientPlotSVG(model, {
  standardized = true,
  includeIntercept = false
} = {}) {
  const ciLevel = model.ciLevel || 95;
  const alpha = 1 - ciLevel / 100;
  const tCrit = model.dfRes > 0 ? studentTQuantile(1 - alpha / 2, model.dfRes) : 1.96;

  const entries = [];
  for (const c of model.coefficients) {
    if (c.aliased) continue;
    if (c.isIntercept && (standardized || !includeIntercept)) continue;
    const est = standardized ? c.beta : c.b;
    const se = standardized ? c.betaSE : c.se;
    if (!Number.isFinite(est) || !Number.isFinite(se)) continue;
    entries.push({
      term: c.term,
      est,
      lo: est - tCrit * se,
      hi: est + tCrit * se,
      p: c.p,
      sig: Number.isFinite(c.p) && c.p < 0.05
    });
  }

  if (entries.length === 0) return "";

  const width = 580;
  const rowHeight = 32;
  const maxLabelChars = Math.min(22, Math.max(8, ...entries.map((e) => e.term.length)));
  const leftMargin = Math.max(105, Math.min(165, 22 + maxLabelChars * 6.5));
  const margin = { top: 50, right: 92, bottom: 56, left: leftMargin };
  const plotH = Math.max(110, entries.length * rowHeight + 16);
  const height = margin.top + plotH + margin.bottom;
  const plotW = width - margin.left - margin.right;

  let minX = 0;
  let maxX = 0;
  for (const e of entries) {
    if (e.lo < minX) minX = e.lo;
    if (e.hi > maxX) maxX = e.hi;
  }
  const xAxis = computeAxisTicks(minX, maxX, 6, 0.1);
  const sx = createScaler(xAxis.min, xAxis.max, margin.left, margin.left + plotW);

  const parts = [];
  parts.push(`<rect x="0" y="0" width="${width}" height="${height}" fill="#ffffff"/>`);
  parts.push(
    `<rect x="${margin.left}" y="${margin.top}" width="${plotW}" height="${plotH}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>`
  );

  // Title & Subtitle
  const metricTitle = standardized ? "Standardized Coefficients (β)" : "Unstandardized Coefficients (B)";
  parts.push(
    `<text x="${width / 2}" y="20" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="13" font-weight="600" fill="#0f172a">Coefficient Plot: ${escXml(metricTitle)}</text>`
  );
  parts.push(
    `<text x="${width / 2}" y="35" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="10.5" fill="#64748b">Dependent Variable: ${escXml(model.yName)} | ${ciLevel}% CI (${escXml(model.seMethod)})</text>`
  );

  // Vertical gridlines & X ticks
  for (const t of xAxis.ticks) {
    const px = sx(t);
    parts.push(
      `<line x1="${px.toFixed(2)}" y1="${margin.top}" x2="${px.toFixed(2)}" y2="${margin.top + plotH}" stroke="#e2e8f0" stroke-width="1"/>`
    );
    parts.push(
      `<line x1="${px.toFixed(2)}" y1="${margin.top + plotH}" x2="${px.toFixed(2)}" y2="${margin.top + plotH + 4}" stroke="#64748b" stroke-width="1"/>`
    );
    parts.push(
      `<text x="${px.toFixed(2)}" y="${margin.top + plotH + 16}" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="10.5" fill="#475569">${escXml(formatTick(t))}</text>`
    );
  }

  // Zero reference line
  if (xAxis.min <= 0 && xAxis.max >= 0) {
    const x0 = sx(0);
    parts.push(
      `<line x1="${x0.toFixed(2)}" y1="${margin.top}" x2="${x0.toFixed(2)}" y2="${margin.top + plotH}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,3"/>`
    );
  }

  // Plot rows
  const stepY = plotH / (entries.length + 0.5);
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    const py = margin.top + stepY * (i + 0.75);
    const xLo = sx(e.lo);
    const xHi = sx(e.hi);
    const xEst = sx(e.est);
    const col = e.sig ? "#1d4ed8" : "#64748b";

    // Subtle horizontal guide
    parts.push(
      `<line x1="${margin.left}" y1="${py.toFixed(2)}" x2="${margin.left + plotW}" y2="${py.toFixed(2)}" stroke="#eef2f7" stroke-width="1"/>`
    );

    // Term label on left
    parts.push(
      `<text x="${margin.left - 10}" y="${(py + 3.8).toFixed(2)}" text-anchor="end" font-family="${FONT_FAMILY}" font-size="11" font-weight="${e.sig ? "600" : "400"}" fill="#1e293b">${escXml(truncateLabel(e.term, 22))}</text>`
    );

    // CI Whisker & caps
    parts.push(
      `<line x1="${xLo.toFixed(2)}" y1="${py.toFixed(2)}" x2="${xHi.toFixed(2)}" y2="${py.toFixed(2)}" stroke="${col}" stroke-width="2.2"/>`
    );
    parts.push(
      `<line x1="${xLo.toFixed(2)}" y1="${(py - 4.5).toFixed(2)}" x2="${xLo.toFixed(2)}" y2="${(py + 4.5).toFixed(2)}" stroke="${col}" stroke-width="1.6"/>`
    );
    parts.push(
      `<line x1="${xHi.toFixed(2)}" y1="${(py - 4.5).toFixed(2)}" x2="${xHi.toFixed(2)}" y2="${(py + 4.5).toFixed(2)}" stroke="${col}" stroke-width="1.6"/>`
    );

    // Point estimate
    parts.push(
      `<circle cx="${xEst.toFixed(2)}" cy="${py.toFixed(2)}" r="4.3" fill="${col}" stroke="#ffffff" stroke-width="1.1"/>`
    );

    // Numeric annotation on right
    const pTxt = !Number.isFinite(e.p) ? "" : (e.p < 0.001 ? " (p<.001)" : ` (p=${e.p.toFixed(3)})`);
    parts.push(
      `<text x="${margin.left + plotW + 8}" y="${(py + 3.5).toFixed(2)}" text-anchor="start" font-family="${FONT_FAMILY}" font-size="9.5" fill="${e.sig ? "#1e3a8a" : "#64748b"}">${e.est.toFixed(3)}${escXml(pTxt)}</text>`
    );
  }

  // Bottom axis border & label
  parts.push(
    `<line x1="${margin.left}" y1="${margin.top + plotH}" x2="${margin.left + plotW}" y2="${margin.top + plotH}" stroke="#475569" stroke-width="1.2"/>`
  );
  parts.push(
    `<text x="${margin.left + plotW / 2}" y="${margin.top + plotH + 34}" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="11.2" font-weight="600" fill="#1e293b">${escXml(standardized ? "Standardized Estimate (β)" : "Unstandardized Estimate (B)")}</text>`
  );

  // Legend
  const legY = height - 10;
  parts.push(`<circle cx="${margin.left + 6}" cy="${legY - 3}" r="3.6" fill="#1d4ed8"/>`);
  parts.push(`<text x="${margin.left + 15}" y="${legY}" font-family="${FONT_FAMILY}" font-size="10" fill="#334155">p &lt; .05</text>`);
  parts.push(`<circle cx="${margin.left + 74}" cy="${legY - 3}" r="3.6" fill="#64748b"/>`);
  parts.push(`<text x="${margin.left + 83}" y="${legY}" font-family="${FONT_FAMILY}" font-size="10" fill="#334155">p ≥ .05</text>`);
  parts.push(`<line x1="${margin.left + 142}" y1="${legY - 3}" x2="${margin.left + 160}" y2="${legY - 3}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="4,2"/>`);
  parts.push(`<text x="${margin.left + 165}" y="${legY}" font-family="${FONT_FAMILY}" font-size="10" fill="#334155">Null (0)</text>`);

  return wrapSvg(width, height, parts.join(""));
}

/* ============================================================================
 * 8. CUSUM STABILITY TEST PLOT (EVIEWS STYLE)
 * ========================================================================== */

export function buildCusumSVG(cusumResult) {
  const width = 560;
  const height = 330;
  const margin = { top: 48, right: 24, bottom: 52, left: 60 };
  const obs = cusumResult.obsNumbers;
  const c = cusumResult.cusum;
  const m = obs.length;

  let minY = Infinity;
  let maxY = -Infinity;
  for (let j = 0; j < m; j++) {
    const lo = Math.min(c.path[j], c.lower[j]);
    const hi = Math.max(c.path[j], c.upper[j]);
    if (lo < minY) minY = lo;
    if (hi > maxY) maxY = hi;
  }

  const xAxis = computeAxisTicks(obs[0], obs[m - 1], 6, 0.02);
  const yAxis = computeAxisTicks(minY, maxY, 6, 0.08);
  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis,
    yAxis,
    xLabel: "Observation",
    yLabel: "CUSUM",
    title: "CUSUM Test of Parameter Stability",
    subtitle: `Max |W| = ${c.maxAbsStat.toFixed(3)} | p = ${c.pValue < 0.001 ? "< .001" : c.pValue.toFixed(3)} | 5% Significance Bounds`
  });

  const { sx, sy } = frame;
  const y0 = sy(0);
  let body = "";

  body += `<line x1="${margin.left}" y1="${y0.toFixed(2)}" x2="${margin.left + frame.plotW}" y2="${y0.toFixed(2)}" stroke="#94a3b8" stroke-width="1"/>`;

  const upD = obs.map((o, j) => `${j === 0 ? "M" : "L"}${sx(o).toFixed(2)},${sy(c.upper[j]).toFixed(2)}`).join(" ");
  const loD = obs.map((o, j) => `${j === 0 ? "M" : "L"}${sx(o).toFixed(2)},${sy(c.lower[j]).toFixed(2)}`).join(" ");
  const pathD = obs.map((o, j) => `${j === 0 ? "M" : "L"}${sx(o).toFixed(2)},${sy(c.path[j]).toFixed(2)}`).join(" ");

  body += `<path d="${upD}" fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6,4"/>`;
  body += `<path d="${loD}" fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6,4"/>`;
  body += `<path d="${pathD}" fill="none" stroke="#1d4ed8" stroke-width="2.1"/>`;

  const lx = margin.left + 12;
  const ly = margin.top + 14;
  body += `<rect x="${lx - 6}" y="${ly - 10}" width="166" height="36" rx="4" fill="#ffffff" fill-opacity="0.9" stroke="#e2e8f0"/>`;
  body += `<line x1="${lx}" y1="${ly}" x2="${lx + 22}" y2="${ly}" stroke="#1d4ed8" stroke-width="2.1"/>`;
  body += `<text x="${lx + 28}" y="${ly + 3.5}" font-family="${FONT_FAMILY}" font-size="10.5" fill="#1e293b">CUSUM</text>`;
  body += `<line x1="${lx}" y1="${ly + 16}" x2="${lx + 22}" y2="${ly + 16}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,3"/>`;
  body += `<text x="${lx + 28}" y="${ly + 19.5}" font-family="${FONT_FAMILY}" font-size="10.5" fill="#1e293b">5% Significance</text>`;

  return wrapSvg(width, height, frame.bgSvg + body);
}

/* ============================================================================
 * 9. CUSUM OF SQUARES STABILITY TEST PLOT (EVIEWS STYLE)
 * ========================================================================== */

export function buildCusumSqSVG(cusumResult) {
  const width = 560;
  const height = 330;
  const margin = { top: 48, right: 24, bottom: 52, left: 60 };
  const obs = cusumResult.obsNumbers;
  const s = cusumResult.cusumSq;
  const m = obs.length;

  let minY = Math.min(0, s.lower[0]);
  let maxY = Math.max(1, s.upper[m - 1]);
  for (let j = 0; j < m; j++) {
    if (s.lower[j] < minY) minY = s.lower[j];
    if (s.upper[j] > maxY) maxY = s.upper[j];
  }

  const xAxis = computeAxisTicks(obs[0], obs[m - 1], 6, 0.02);
  const yAxis = computeAxisTicks(minY, maxY, 6, 0.06);
  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis,
    yAxis,
    xLabel: "Observation",
    yLabel: "CUSUM of Squares",
    title: "CUSUM of Squares Test of Variance Stability",
    subtitle: `Max Deviation = ${s.maxDeviation.toFixed(3)} | Crit (5%) = ±${s.critC05.toFixed(3)} | p = ${s.pValue < 0.001 ? "< .001" : s.pValue.toFixed(3)}`
  });

  const { sx, sy } = frame;
  let body = "";

  const meanD = obs.map((o, j) => `${j === 0 ? "M" : "L"}${sx(o).toFixed(2)},${sy(s.mean[j]).toFixed(2)}`).join(" ");
  const upD = obs.map((o, j) => `${j === 0 ? "M" : "L"}${sx(o).toFixed(2)},${sy(s.upper[j]).toFixed(2)}`).join(" ");
  const loD = obs.map((o, j) => `${j === 0 ? "M" : "L"}${sx(o).toFixed(2)},${sy(s.lower[j]).toFixed(2)}`).join(" ");
  const pathD = obs.map((o, j) => `${j === 0 ? "M" : "L"}${sx(o).toFixed(2)},${sy(s.path[j]).toFixed(2)}`).join(" ");

  body += `<path d="${meanD}" fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,3"/>`;
  body += `<path d="${upD}" fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6,4"/>`;
  body += `<path d="${loD}" fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6,4"/>`;
  body += `<path d="${pathD}" fill="none" stroke="#1d4ed8" stroke-width="2.1"/>`;

  const lx = margin.left + 12;
  const ly = margin.top + 14;
  body += `<rect x="${lx - 6}" y="${ly - 10}" width="176" height="36" rx="4" fill="#ffffff" fill-opacity="0.9" stroke="#e2e8f0"/>`;
  body += `<line x1="${lx}" y1="${ly}" x2="${lx + 22}" y2="${ly}" stroke="#1d4ed8" stroke-width="2.1"/>`;
  body += `<text x="${lx + 28}" y="${ly + 3.5}" font-family="${FONT_FAMILY}" font-size="10.5" fill="#1e293b">CUSUM of Squares</text>`;
  body += `<line x1="${lx}" y1="${ly + 16}" x2="${lx + 22}" y2="${ly + 16}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,3"/>`;
  body += `<text x="${lx + 28}" y="${ly + 19.5}" font-family="${FONT_FAMILY}" font-size="10.5" fill="#1e293b">5% Significance</text>`;

  return wrapSvg(width, height, frame.bgSvg + body);
}

/* ============================================================================
 * 10. FORECAST PLOT (RETAINED IN CORE FOR UPCOMING TIME SERIES MODULES)
 * ========================================================================== */

export function buildForecastSVG(model, forecastResult) {
  const width = 600;
  const height = 355;
  const margin = { top: 48, right: 24, bottom: 64, left: 64 };
  const n = model.n;
  const y = model.data.y;
  const yPred = model.diagnostics.yPred;
  const fc = forecastResult.forecasts;
  const H = fc.length;

  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    if (y[i] < minY) minY = y[i];
    if (y[i] > maxY) maxY = y[i];
    if (yPred[i] < minY) minY = yPred[i];
    if (yPred[i] > maxY) maxY = yPred[i];
  }
  for (let h = 0; h < H; h++) {
    if (fc[h].lower < minY) minY = fc[h].lower;
    if (fc[h].upper > maxY) maxY = fc[h].upper;
  }

  const totalPeriods = n + H;
  const xAxis = computeAxisTicks(1, totalPeriods, 7, 0.02);
  const yAxis = computeAxisTicks(minY, maxY, 6, 0.07);
  const modeLabel = forecastResult.mode === "dynamic" ? "Dynamic" : "Static";
  const ev = forecastResult.evaluation;

  const frame = renderFrame({
    width,
    height,
    margin,
    xAxis,
    yAxis,
    xLabel: "Period / Observation",
    yLabel: model.yName,
    title: `${modeLabel} Forecast: ${model.yName} (Horizon = ${H})`,
    subtitle: `RMSE = ${ev.rmse.toFixed(3)} | MAE = ${ev.mae.toFixed(3)} | Theil U1 = ${Number.isFinite(ev.theilU1) ? ev.theilU1.toFixed(3) : "—"} | ${forecastResult.ciLevel}% PI`,
    xLabelY: height - 34
  });

  const { sx, sy } = frame;
  const splitX = sx(n + 0.5);
  const clipId = nextClipId("clip_forecast_plot");

  let body = `<defs><clipPath id="${clipId}"><rect x="${margin.left}" y="${margin.top}" width="${frame.plotW}" height="${frame.plotH}"/></clipPath></defs>`;
  body += `<g clip-path="url(#${clipId})">`;

  body += `<rect x="${splitX.toFixed(2)}" y="${margin.top}" width="${Math.max(0, margin.left + frame.plotW - splitX).toFixed(2)}" height="${frame.plotH}" fill="#fff7ed" fill-opacity="0.7"/>`;
  body += `<line x1="${splitX.toFixed(2)}" y1="${margin.top}" x2="${splitX.toFixed(2)}" y2="${margin.top + frame.plotH}" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4,3"/>`;

  const polyUpper = [`${sx(n).toFixed(2)},${sy(yPred[n - 1]).toFixed(2)}`];
  const polyLower = [];
  for (let h = 0; h < H; h++) {
    polyUpper.push(`${sx(fc[h].period).toFixed(2)},${sy(fc[h].upper).toFixed(2)}`);
  }
  for (let h = H - 1; h >= 0; h--) {
    polyLower.push(`${sx(fc[h].period).toFixed(2)},${sy(fc[h].lower).toFixed(2)}`);
  }
  polyLower.push(`${sx(n).toFixed(2)},${sy(yPred[n - 1]).toFixed(2)}`);
  body += `<polygon points="${polyUpper.join(" ")} ${polyLower.join(" ")}" fill="#f97316" fill-opacity="0.18" stroke="none"/>`;

  const upD = fc.map((f, h) => `${h === 0 ? "M" : "L"}${sx(f.period).toFixed(2)},${sy(f.upper).toFixed(2)}`).join(" ");
  const loD = fc.map((f, h) => `${h === 0 ? "M" : "L"}${sx(f.period).toFixed(2)},${sy(f.lower).toFixed(2)}`).join(" ");
  body += `<path d="${upD}" fill="none" stroke="#ea580c" stroke-width="1.2" stroke-dasharray="4,3"/>`;
  body += `<path d="${loD}" fill="none" stroke="#ea580c" stroke-width="1.2" stroke-dasharray="4,3"/>`;

  const fitD = yPred.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i + 1).toFixed(2)},${sy(v).toFixed(2)}`).join(" ");
  body += `<path d="${fitD}" fill="none" stroke="#64748b" stroke-width="1.4" stroke-dasharray="4,3"/>`;

  const actD = y.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i + 1).toFixed(2)},${sy(v).toFixed(2)}`).join(" ");
  body += `<path d="${actD}" fill="none" stroke="#1d4ed8" stroke-width="1.9"/>`;

  let fcD = `M${sx(n).toFixed(2)},${sy(yPred[n - 1]).toFixed(2)} `;
  for (let h = 0; h < H; h++) {
    fcD += `L${sx(fc[h].period).toFixed(2)},${sy(fc[h].forecast).toFixed(2)} `;
  }
  body += `<path d="${fcD.trim()}" fill="none" stroke="#dc2626" stroke-width="2.2"/>`;
  for (let h = 0; h < H; h++) {
    body += `<circle cx="${sx(fc[h].period).toFixed(2)}" cy="${sy(fc[h].forecast).toFixed(2)}" r="3" fill="#dc2626" stroke="#ffffff" stroke-width="0.7"/>`;
  }
  body += `</g>`;

  const legY = height - 12;
  const items = [
    { label: "Actual", color: "#1d4ed8", dash: "" },
    { label: "In-Sample Fit", color: "#64748b", dash: "4,3" },
    { label: `${modeLabel} Forecast`, color: "#dc2626", dash: "" },
    { label: `${forecastResult.ciLevel}% PI`, color: "#ea580c", dash: "4,3" }
  ];
  let curX = margin.left;
  for (const it of items) {
    body += `<line x1="${curX}" y1="${legY - 3}" x2="${curX + 20}" y2="${legY - 3}" stroke="${it.color}" stroke-width="2" ${it.dash ? `stroke-dasharray="${it.dash}"` : ""}/>`;
    body += `<text x="${curX + 25}" y="${legY}" font-family="${FONT_FAMILY}" font-size="10.2" fill="#334155">${escXml(it.label)}</text>`;
    curX += 25 + it.label.length * 6.2 + 16;
  }

  return wrapSvg(width, height, frame.bgSvg + body);
}
