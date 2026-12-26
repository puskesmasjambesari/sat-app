/**
 * js/modules/descriptives/normality.js
 * SAT Module: Normality Tests, Homogeneity of Variances & Data Exploration
 * Engine: js-sync (Vanilla JS)
 */

import { normalPDF, normalCDF, normalQuantile } from "../../core/math/distributions.js";
import {
  computeDescriptives,
  shapiroWilkTest,
  lillieforsKSTest,
  jarqueBeraTest,
  andersonDarlingTest,
  leveneTest,
  quantileType7
} from "../../core/math/normalityTests.js";

/* ============================================================================
   SVG & FORMATTING HELPERS
   ============================================================================ */

function escapeXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function fmtTick(val) {
  if (!Number.isFinite(val)) return "";
  if (Math.abs(val) >= 10000 || (Math.abs(val) > 0 && Math.abs(val) < 0.001)) {
    return val.toExponential(1);
  }
  const rounded = Math.round(val * 1000) / 1000;
  return String(rounded);
}

function niceTicks(minVal, maxVal, targetCount = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
  if (minVal === maxVal) {
    const pad = Math.abs(minVal) > 0 ? Math.abs(minVal) * 0.1 : 1;
    return [minVal - pad, minVal, minVal + pad];
  }
  const range = maxVal - minVal;
  const roughStep = range / Math.max(2, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let niceStep;
  if (norm <= 1.5) niceStep = 1 * mag;
  else if (norm <= 3) niceStep = 2 * mag;
  else if (norm <= 7) niceStep = 5 * mag;
  else niceStep = 10 * mag;

  const start = Math.floor(minVal / niceStep) * niceStep;
  const end = Math.ceil(maxVal / niceStep) * niceStep;
  const ticks = [];
  for (let v = start; v <= end + niceStep * 0.5; v += niceStep) {
    ticks.push(Math.round(v * 1e10) / 1e10);
    if (ticks.length > 12) break;
  }
  return ticks;
}

function buildHistogramSvg(values, titleLabel, varName) {
  const n = values.length;
  const desc = computeDescriptives(values);
  if (!desc || n < 3) return null;

  const W = 560;
  const H = 300;
  const pad = { top: 36, right: 24, bottom: 48, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  let minX = desc.min;
  let maxX = desc.max;
  if (minX === maxX) {
    minX -= 1;
    maxX += 1;
  }
  const rangeX = maxX - minX;
  const kBins = Math.max(4, Math.min(30, Math.ceil(1 + 3.322 * Math.log10(n))));
  const binW = rangeX / kBins;

  const counts = new Array(kBins).fill(0);
  for (let i = 0; i < n; i++) {
    let b = Math.floor((values[i] - minX) / binW);
    if (b >= kBins) b = kBins - 1;
    if (b < 0) b = 0;
    counts[b]++;
  }

  // Compute max Y considering both histogram bars and theoretical normal curve
  let maxY = Math.max(...counts, 1);
  const curvePts = [];
  if (desc.sd > 0) {
    const steps = 80;
    for (let s = 0; s <= steps; s++) {
      const xv = minX + (s / steps) * rangeX;
      const yFreq = normalPDF((xv - desc.mean) / desc.sd) * (1 / desc.sd) * n * binW;
      if (yFreq > maxY) maxY = yFreq;
      curvePts.push({ x: xv, y: yFreq });
    }
  }
  maxY *= 1.08;

  const yTicks = niceTicks(0, maxY, 5);
  const yTop = yTicks[yTicks.length - 1];
  const xTicks = niceTicks(minX, maxX, 6);

  const sx = (v) => pad.left + ((v - minX) / rangeX) * plotW;
  const sy = (v) => pad.top + plotH - (v / yTop) * plotH;

  let parts = [];
  parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);
  parts.push(
    `<text x="${W / 2}" y="20" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="13" font-weight="600" fill="#0f172a">${escapeXml(titleLabel)}</text>`
  );

  // Horizontal gridlines & Y ticks
  for (const yt of yTicks) {
    const py = sy(yt);
    if (py < pad.top - 1 || py > pad.top + plotH + 1) continue;
    parts.push(`<line x1="${pad.left}" y1="${py}" x2="${W - pad.right}" y2="${py}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${py + 4}" text-anchor="end" font-family="system-ui, sans-serif" font-size="10" fill="#475569">${fmtTick(yt)}</text>`);
  }

  // Bars
  const barPxW = plotW / kBins;
  for (let i = 0; i < kBins; i++) {
    const bx = pad.left + i * barPxW;
    const by = sy(counts[i]);
    const bh = Math.max(0, pad.top + plotH - by);
    parts.push(`<rect x="${bx.toFixed(2)}" y="${by.toFixed(2)}" width="${Math.max(1, barPxW - 1).toFixed(2)}" height="${bh.toFixed(2)}" fill="#3b82f6" fill-opacity="0.72" stroke="#ffffff" stroke-width="1"/>`);
  }

  // Normal curve overlay (clipped to plot area)
  if (curvePts.length > 1) {
    const poly = curvePts
      .map((pt) => `${sx(pt.x).toFixed(2)},${Math.max(pad.top, Math.min(pad.top + plotH, sy(pt.y))).toFixed(2)}`)
      .join(" ");
    parts.push(`<polyline points="${poly}" fill="none" stroke="#dc2626" stroke-width="2"/>`);
  }

  // Axes
  parts.push(`<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#334155" stroke-width="1.2"/>`);

  // X ticks
  for (const xt of xTicks) {
    if (xt < minX - rangeX * 0.01 || xt > maxX + rangeX * 0.01) continue;
    const px = sx(xt);
    parts.push(`<line x1="${px}" y1="${pad.top + plotH}" x2="${px}" y2="${pad.top + plotH + 4}" stroke="#334155" stroke-width="1"/>`);
    parts.push(`<text x="${px}" y="${pad.top + plotH + 17}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="10" fill="#475569">${fmtTick(xt)}</text>`);
  }

  // Axis labels
  parts.push(`<text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" font-weight="600" fill="#334155">${escapeXml(varName)}</text>`);
  parts.push(`<text x="16" y="${pad.top + plotH / 2}" transform="rotate(-90 16,${pad.top + plotH / 2})" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" font-weight="600" fill="#334155">Frequency</text>`);

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}">${parts.join("")}</svg>`;
}

function buildQQPlotSvg(values, titleLabel, varName) {
  const desc = computeDescriptives(values);
  if (!desc || desc.n < 3) return null;

  const sorted = desc.sorted;
  const n = desc.n;
  const W = 560;
  const H = 300;
  const pad = { top: 36, right: 24, bottom: 48, left: 58 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const zVals = [];
  for (let i = 0; i < n; i++) {
    zVals.push(normalQuantile((i + 1 - 0.375) / (n + 0.25)));
  }

  const minZ = Math.min(zVals[0], -2);
  const maxZ = Math.max(zVals[n - 1], 2);
  const zTicks = niceTicks(minZ, maxZ, 6);
  const xMin = zTicks[0];
  const xMax = zTicks[zTicks.length - 1];

  const minYRaw = Math.min(sorted[0], desc.mean + desc.sd * zVals[0]);
  const maxYRaw = Math.max(sorted[n - 1], desc.mean + desc.sd * zVals[n - 1]);
  const yTicks = niceTicks(minYRaw, maxYRaw, 5);
  const yMin = yTicks[0];
  const yMax = yTicks[yTicks.length - 1];

  const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin || 1)) * plotW;
  const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin || 1)) * plotH;

  let parts = [];
  parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);
  parts.push(`<defs><clipPath id="qqClip"><rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}"/></clipPath></defs>`);
  parts.push(`<text x="${W / 2}" y="20" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="13" font-weight="600" fill="#0f172a">${escapeXml(titleLabel)}</text>`);

  // Gridlines & ticks
  for (const yt of yTicks) {
    const py = sy(yt);
    parts.push(`<line x1="${pad.left}" y1="${py}" x2="${W - pad.right}" y2="${py}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${py + 4}" text-anchor="end" font-family="system-ui, sans-serif" font-size="10" fill="#475569">${fmtTick(yt)}</text>`);
  }
  for (const xt of zTicks) {
    const px = sx(xt);
    parts.push(`<line x1="${px}" y1="${pad.top}" x2="${px}" y2="${pad.top + plotH}" stroke="#f1f5f9" stroke-width="1"/>`);
    parts.push(`<line x1="${px}" y1="${pad.top + plotH}" x2="${px}" y2="${pad.top + plotH + 4}" stroke="#334155" stroke-width="1"/>`);
    parts.push(`<text x="${px}" y="${pad.top + plotH + 17}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="10" fill="#475569">${fmtTick(xt)}</text>`);
  }

  // Theoretical reference line y = mean + sd * z (clipped)
  if (desc.sd > 0) {
    const lineY1 = desc.mean + desc.sd * xMin;
    const lineY2 = desc.mean + desc.sd * xMax;
    parts.push(
      `<line x1="${sx(xMin).toFixed(2)}" y1="${sy(lineY1).toFixed(2)}" x2="${sx(xMax).toFixed(2)}" y2="${sy(lineY2).toFixed(2)}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,4" clip-path="url(#qqClip)"/>`
    );
  }

  // Observed points
  const r = n > 150 ? 2.5 : 3.5;
  for (let i = 0; i < n; i++) {
    parts.push(
      `<circle cx="${sx(zVals[i]).toFixed(2)}" cy="${sy(sorted[i]).toFixed(2)}" r="${r}" fill="#1d4ed8" fill-opacity="0.72" clip-path="url(#qqClip)"/>`
    );
  }

  // Axes & labels
  parts.push(`<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" font-weight="600" fill="#334155">Theoretical Quantiles (Standard Normal)</text>`);
  parts.push(`<text x="16" y="${pad.top + plotH / 2}" transform="rotate(-90 16,${pad.top + plotH / 2})" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" font-weight="600" fill="#334155">${escapeXml(varName)}</text>`);

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}">${parts.join("")}</svg>`;
}

function buildDetrendedPPPlotSvg(values, titleLabel) {
  const desc = computeDescriptives(values);
  if (!desc || desc.n < 3 || !(desc.sd > 0)) return null;

  const sorted = desc.sorted;
  const n = desc.n;
  const W = 560;
  const H = 300;
  const pad = { top: 36, right: 24, bottom: 48, left: 58 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const obsP = [];
  const devs = [];
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const op = (i + 0.5) / n;
    const ep = normalCDF((sorted[i] - desc.mean) / desc.sd);
    const dev = op - ep;
    obsP.push(op);
    devs.push(dev);
    if (Math.abs(dev) > maxAbs) maxAbs = Math.abs(dev);
  }
  const bound = Math.max(0.05, maxAbs * 1.15);
  const yTicks = niceTicks(-bound, bound, 5);
  const yMin = yTicks[0];
  const yMax = yTicks[yTicks.length - 1];
  const xTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const sx = (v) => pad.left + v * plotW;
  const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin || 1)) * plotH;

  let parts = [];
  parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);
  parts.push(`<text x="${W / 2}" y="20" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="13" font-weight="600" fill="#0f172a">${escapeXml(titleLabel)}</text>`);

  for (const yt of yTicks) {
    const py = sy(yt);
    parts.push(`<line x1="${pad.left}" y1="${py}" x2="${W - pad.right}" y2="${py}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${py + 4}" text-anchor="end" font-family="system-ui, sans-serif" font-size="10" fill="#475569">${fmtTick(yt)}</text>`);
  }
  for (const xt of xTicks) {
    const px = sx(xt);
    parts.push(`<line x1="${px}" y1="${pad.top + plotH}" x2="${px}" y2="${pad.top + plotH + 4}" stroke="#334155" stroke-width="1"/>`);
    parts.push(`<text x="${px}" y="${pad.top + plotH + 17}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="10" fill="#475569">${xt.toFixed(1)}</text>`);
  }

  // Zero reference line
  const yZero = sy(0);
  parts.push(`<line x1="${pad.left}" y1="${yZero.toFixed(2)}" x2="${W - pad.right}" y2="${yZero.toFixed(2)}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>`);

  const r = n > 150 ? 2.5 : 3.5;
  for (let i = 0; i < n; i++) {
    parts.push(`<circle cx="${sx(obsP[i]).toFixed(2)}" cy="${sy(devs[i]).toFixed(2)}" r="${r}" fill="#7c3aed" fill-opacity="0.72"/>`);
  }

  parts.push(`<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" font-weight="600" fill="#334155">Observed Cumulative Probability</text>`);
  parts.push(`<text x="16" y="${pad.top + plotH / 2}" transform="rotate(-90 16,${pad.top + plotH / 2})" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" font-weight="600" fill="#334155">Deviation from Normal</text>`);

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}">${parts.join("")}</svg>`;
}

function buildBoxPlotSvg(groupEntries, varName, factorName) {
  const validEntries = groupEntries.filter((g) => g.values.length > 0);
  if (validEntries.length === 0) return null;

  const W = Math.max(560, validEntries.length * 90 + 100);
  const H = 300;
  const pad = { top: 36, right: 24, bottom: 52, left: 58 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  let globalMin = Infinity;
  let globalMax = -Infinity;
  for (const g of validEntries) {
    for (const v of g.values) {
      if (v < globalMin) globalMin = v;
      if (v > globalMax) globalMax = v;
    }
  }
  const yTicks = niceTicks(globalMin, globalMax, 5);
  const yMin = yTicks[0];
  const yMax = yTicks[yTicks.length - 1];
  const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin || 1)) * plotH;

  let parts = [];
  parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);
  const chartTitle = factorName ? `Box Plot: ${varName} by ${factorName}` : `Box Plot: ${varName}`;
  parts.push(`<text x="${W / 2}" y="20" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="13" font-weight="600" fill="#0f172a">${escapeXml(chartTitle)}</text>`);

  for (const yt of yTicks) {
    const py = sy(yt);
    parts.push(`<line x1="${pad.left}" y1="${py}" x2="${W - pad.right}" y2="${py}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${py + 4}" text-anchor="end" font-family="system-ui, sans-serif" font-size="10" fill="#475569">${fmtTick(yt)}</text>`);
  }

  const bandW = plotW / validEntries.length;
  const boxW = Math.min(44, Math.max(18, bandW * 0.45));

  for (let gIdx = 0; gIdx < validEntries.length; gIdx++) {
    const entry = validEntries[gIdx];
    const sorted = entry.values.slice().sort((a, b) => a - b);
    const cx = pad.left + (gIdx + 0.5) * bandW;

    const q1 = quantileType7(sorted, 0.25);
    const q2 = quantileType7(sorted, 0.5);
    const q3 = quantileType7(sorted, 0.75);
    const iqr = q3 - q1;

    const lowFence = q1 - 1.5 * iqr;
    const highFence = q3 + 1.5 * iqr;
    const lowExtreme = q1 - 3.0 * iqr;
    const highExtreme = q3 + 3.0 * iqr;

    let whiskerMin = q1;
    let whiskerMax = q3;
    const mildOutliers = [];
    const extremeOutliers = [];

    for (const v of sorted) {
      if (v < lowExtreme || v > highExtreme) {
        extremeOutliers.push(v);
      } else if (v < lowFence || v > highFence) {
        mildOutliers.push(v);
      } else {
        if (v < whiskerMin) whiskerMin = v;
        if (v > whiskerMax) whiskerMax = v;
      }
    }

    const yQ1 = sy(q1);
    const yQ2 = sy(q2);
    const yQ3 = sy(q3);
    const yWMin = sy(whiskerMin);
    const yWMax = sy(whiskerMax);
    const capHalf = boxW * 0.28;

    // Whiskers & caps
    parts.push(`<line x1="${cx.toFixed(2)}" y1="${yQ1.toFixed(2)}" x2="${cx.toFixed(2)}" y2="${yWMin.toFixed(2)}" stroke="#1e40af" stroke-width="1.6"/>`);
    parts.push(`<line x1="${cx.toFixed(2)}" y1="${yQ3.toFixed(2)}" x2="${cx.toFixed(2)}" y2="${yWMax.toFixed(2)}" stroke="#1e40af" stroke-width="1.6"/>`);
    parts.push(`<line x1="${(cx - capHalf).toFixed(2)}" y1="${yWMin.toFixed(2)}" x2="${(cx + capHalf).toFixed(2)}" y2="${yWMin.toFixed(2)}" stroke="#1e40af" stroke-width="1.6"/>`);
    parts.push(`<line x1="${(cx - capHalf).toFixed(2)}" y1="${yWMax.toFixed(2)}" x2="${(cx + capHalf).toFixed(2)}" y2="${yWMax.toFixed(2)}" stroke="#1e40af" stroke-width="1.6"/>`);

    // IQR Box & Median
    const boxH = Math.max(1, yQ1 - yQ3);
    parts.push(`<rect x="${(cx - boxW / 2).toFixed(2)}" y="${yQ3.toFixed(2)}" width="${boxW.toFixed(2)}" height="${boxH.toFixed(2)}" fill="#dbeafe" stroke="#1e40af" stroke-width="1.6"/>`);
    parts.push(`<line x1="${(cx - boxW / 2).toFixed(2)}" y1="${yQ2.toFixed(2)}" x2="${(cx + boxW / 2).toFixed(2)}" y2="${yQ2.toFixed(2)}" stroke="#dc2626" stroke-width="2.2"/>`);

    // Mild outliers (open circle)
    for (const v of mildOutliers) {
      parts.push(`<circle cx="${cx.toFixed(2)}" cy="${sy(v).toFixed(2)}" r="3.5" fill="#ffffff" stroke="#b91c1c" stroke-width="1.6"/>`);
    }
    // Extreme outliers (cross / asterisk marker)
    for (const v of extremeOutliers) {
      const py = sy(v);
      parts.push(`<line x1="${(cx - 4).toFixed(2)}" y1="${(py - 4).toFixed(2)}" x2="${(cx + 4).toFixed(2)}" y2="${(py + 4).toFixed(2)}" stroke="#991b1b" stroke-width="1.8"/>`);
      parts.push(`<line x1="${(cx + 4).toFixed(2)}" y1="${(py - 4).toFixed(2)}" x2="${(cx - 4).toFixed(2)}" y2="${(py + 4).toFixed(2)}" stroke="#991b1b" stroke-width="1.8"/>`);
    }

    // Group label
    const lbl = entry.label.length > 16 ? `${entry.label.slice(0, 15)}…` : entry.label;
    parts.push(`<text x="${cx.toFixed(2)}" y="${pad.top + plotH + 18}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="10.5" fill="#334155">${escapeXml(lbl)}</text>`);
  }

  // Axes & labels
  parts.push(`<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#334155" stroke-width="1.2"/>`);
  if (factorName) {
    parts.push(`<text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" font-weight="600" fill="#334155">${escapeXml(factorName)}</text>`);
  }
  parts.push(`<text x="16" y="${pad.top + plotH / 2}" transform="rotate(-90 16,${pad.top + plotH / 2})" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" font-weight="600" fill="#334155">${escapeXml(varName)}</text>`);

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}">${parts.join("")}</svg>`;
}

/* ============================================================================
   GROUPING HELPER (WITH SPSS-STYLE VALUE LABELS)
   ============================================================================ */

function extractSingleSlot(slotVal) {
  if (Array.isArray(slotVal)) {
    return slotVal.length > 0 && typeof slotVal[0] === "string" && slotVal[0].trim() !== ""
      ? slotVal[0].trim()
      : null;
  }
  if (typeof slotVal === "string" && slotVal.trim() !== "") {
    return slotVal.trim();
  }
  return null;
}

function extractMultiSlot(slotVal) {
  if (Array.isArray(slotVal)) {
    return slotVal.filter((v) => typeof v === "string" && v.trim() !== "");
  }
  if (typeof slotVal === "string" && slotVal.trim() !== "") {
    return [slotVal.trim()];
  }
  return [];
}

function buildGroupedData(dataContext, varName, factorVar) {
  const yCol = dataContext.getColumn(varName);
  if (!Array.isArray(yCol)) {
    throw new Error(`Dependent variable "${varName}" was not found in the active dataset.`);
  }

  const fCol = factorVar ? dataContext.getColumn(factorVar) : null;
  if (factorVar && !Array.isArray(fCol)) {
    throw new Error(`Factor variable "${factorVar}" was not found in the active dataset.`);
  }

  const totalRows = yCol.length;

  if (!factorVar) {
    const items = [];
    let missingCount = 0;
    for (let i = 0; i < totalRows; i++) {
      const v = yCol[i];
      if (typeof v === "number" && Number.isFinite(v)) {
        items.push({ value: v, caseNumber: i + 1 });
      } else {
        missingCount++;
      }
    }
    return {
      nUsed: items.length,
      nExcluded: missingCount,
      groups: [
        {
          rawKey: "__total__",
          label: "Total",
          items,
          values: items.map((d) => d.value)
        }
      ]
    };
  }

  const map = new Map();
  let nUsed = 0;
  let nExcluded = 0;

  for (let i = 0; i < totalRows; i++) {
    const yv = yCol[i];
    const fv = fCol[i];
    const yValid = typeof yv === "number" && Number.isFinite(yv);
    const fValid = fv !== null && fv !== undefined && fv !== "";

    if (!yValid || !fValid) {
      nExcluded++;
      continue;
    }

    nUsed++;
    const keyStr = String(fv);
    if (!map.has(keyStr)) {
      map.set(keyStr, {
        rawKey: fv,
        label: dataContext.formatValueLabel(factorVar, fv),
        items: []
      });
    }
    map.get(keyStr).items.push({ value: yv, caseNumber: i + 1 });
  }

  // Sort groups numerically when all raw keys are numbers, otherwise lexicographically
  const entries = Array.from(map.values());
  const allNumericKeys = entries.every((e) => typeof e.rawKey === "number" && Number.isFinite(e.rawKey));
  entries.sort((a, b) => {
    if (allNumericKeys) return a.rawKey - b.rawKey;
    return String(a.label).localeCompare(String(b.label));
  });

  return {
    nUsed,
    nExcluded,
    groups: entries.map((e) => ({
      rawKey: e.rawKey,
      label: e.label,
      items: e.items,
      values: e.items.map((d) => d.value)
    }))
  };
}

/* ============================================================================
   SAT MODULE EXPORT
   ============================================================================ */

export default {
  meta: {
    id: "normality",
    name: "Normality Tests",
    category: "descriptives",
    engine: "js-sync",
    requiresData: true,
    version: "1.0.0",
    customPanel: false
  },

  slots: [
    {
      id: "variables",
      label: "Dependent Variables",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal"]
    },
    {
      id: "factor",
      label: "Factor (Split / Grouping)",
      multiple: false,
      required: false,
      minItems: 0,
      allowedMeasures: ["nominal", "ordinal"]
    }
  ],

  options: [
    {
      group: "Normality & Homogeneity Tests",
      collapsed: false,
      items: [
        { id: "shapiroWilk", type: "checkbox", label: "Shapiro-Wilk test", default: true },
        { id: "lillieforsKS", type: "checkbox", label: "Kolmogorov-Smirnov (Lilliefors)", default: true },
        { id: "jarqueBera", type: "checkbox", label: "Jarque-Bera test", default: true },
        { id: "andersonDarling", type: "checkbox", label: "Anderson-Darling test", default: true },
        { id: "levene", type: "checkbox", label: "Homogeneity of variances (Levene's test)", default: true }
      ]
    },
    {
      group: "Exploration & Screening",
      collapsed: false,
      items: [
        { id: "descriptives", type: "checkbox", label: "Descriptives (Mean, SD, CI, Skewness, Kurtosis)", default: true },
        { id: "ciLevel", type: "number", label: "Confidence interval (%)", default: 95, min: 50, max: 99.9, step: 0.5, dependsOn: "descriptives" },
        { id: "percentiles", type: "checkbox", label: "Percentiles (5th–95th)", default: false },
        { id: "outliers", type: "checkbox", label: "Extreme values & Tukey IQR outliers", default: true },
        { id: "extremeCount", type: "number", label: "Highest / lowest cases per group", default: 5, min: 1, max: 20, step: 1, dependsOn: "outliers" }
      ]
    },
    {
      group: "Diagnostic Plots",
      collapsed: false,
      items: [
        { id: "histogram", type: "checkbox", label: "Histogram with normal curve", default: true },
        { id: "qqPlot", type: "checkbox", label: "Normal Q-Q plot", default: true },
        { id: "ppPlot", type: "checkbox", label: "Detrended normal P-P plot", default: false },
        { id: "boxPlot", type: "checkbox", label: "Box plot (Tukey IQR)", default: true }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const vars = extractMultiSlot(config.slots?.variables);
    const factorVar = extractSingleSlot(config.slots?.factor);

    if (vars.length === 0) {
      errors.push("Select at least one numeric dependent variable.");
    }

    for (const v of vars) {
      const meta = dataContext.getVariableMeta(v);
      if (!meta || meta.dataType !== "number") {
        errors.push(`Variable "${v}" must be numeric.`);
      }
      if (factorVar && v === factorVar) {
        errors.push(`Variable "${v}" cannot be used as both Dependent Variable and Factor.`);
      }
    }

    if (factorVar) {
      const fMeta = dataContext.getVariableMeta(factorVar);
      if (!fMeta) {
        errors.push(`Factor variable "${factorVar}" was not found in the active dataset.`);
      } else if (fMeta.uniqueCount > 20) {
        warnings.push(`Factor "${factorVar}" has ${fMeta.uniqueCount} unique groups; plots and tables may be large.`);
      }
    }

    const opts = config.options || {};
    const anyOutput =
      opts.shapiroWilk ||
      opts.lillieforsKS ||
      opts.jarqueBera ||
      opts.andersonDarling ||
      opts.levene ||
      opts.descriptives ||
      opts.percentiles ||
      opts.outliers ||
      opts.histogram ||
      opts.qqPlot ||
      opts.ppPlot ||
      opts.boxPlot;

    if (!anyOutput) {
      errors.push("Enable at least one test, table, or plot option.");
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config) {
    const vars = extractMultiSlot(config.slots?.variables);
    const factorVar = extractSingleSlot(config.slots?.factor);
    const opts = config.options || {};

    const ciLevel = Number.isFinite(Number(opts.ciLevel))
      ? Math.max(50, Math.min(99.9, Number(opts.ciLevel)))
      : 95;
    const extremeCount = Number.isFinite(Number(opts.extremeCount))
      ? Math.max(1, Math.min(20, Math.floor(Number(opts.extremeCount))))
      : 5;

    const hasFactor = Boolean(factorVar);
    const blocks = [];
    const notices = [];

    // Pre-group all selected variables
    const groupedByVar = new Map();
    let minUsed = Infinity;
    let maxExcluded = 0;

    for (const varName of vars) {
      const grouped = buildGroupedData(dataContext, varName, factorVar);
      groupedByVar.set(varName, grouped);
      if (grouped.nUsed < minUsed) minUsed = grouped.nUsed;
      if (grouped.nExcluded > maxExcluded) maxExcluded = grouped.nExcluded;
    }

    // ------------------------------------------------------------------
    // 1. TESTS OF NORMALITY
    // ------------------------------------------------------------------
    const anyNormTest =
      opts.shapiroWilk || opts.lillieforsKS || opts.jarqueBera || opts.andersonDarling;

    if (anyNormTest) {
      const normRows = [];
      const normFootnotes = [];
      if (opts.shapiroWilk) {
        normFootnotes.push("Note. Shapiro-Wilk test uses Royston's Algorithm AS R94 (valid for 3 ≤ n ≤ 5000).");
      }
      if (opts.lillieforsKS) {
        normFootnotes.push("Note. Kolmogorov-Smirnov test uses Lilliefors significance correction (sample SD).");
      }
      if (opts.jarqueBera) {
        normFootnotes.push("Note. Jarque-Bera test evaluates population skewness and kurtosis against χ²(df = 2).");
      }
      if (opts.andersonDarling) {
        normFootnotes.push("Note. Anderson-Darling statistic is unadjusted A²; p-value uses Stephens' small-sample modified A*².");
      }

      for (const varName of vars) {
        const { groups } = groupedByVar.get(varName);
        for (const grp of groups) {
          const tests = [];
          if (opts.shapiroWilk) {
            const res = shapiroWilkTest(grp.values);
            tests.push({ name: "Shapiro-Wilk", ...res });
          }
          if (opts.lillieforsKS) {
            const res = lillieforsKSTest(grp.values);
            tests.push({ name: "Kolmogorov-Smirnov (Lilliefors)", ...res });
          }
          if (opts.jarqueBera) {
            const res = jarqueBeraTest(grp.values);
            tests.push({ name: "Jarque-Bera", ...res });
          }
          if (opts.andersonDarling) {
            const res = andersonDarlingTest(grp.values);
            tests.push({ name: "Anderson-Darling", ...res });
          }

          tests.forEach((t, idx) => {
            if (t.note && t.statistic === null) {
              notices.push(`${varName}${hasFactor ? ` (${grp.label})` : ""} — ${t.name}: ${t.note}`);
            }
            const row = {
              variable: idx === 0 ? varName : "",
              test: t.name,
              statistic: t.statistic,
              df: t.df,
              p: t.pValue
            };
            if (hasFactor) {
              row.group = idx === 0 ? grp.label : "";
            }
            normRows.push(row);
          });
        }
      }

      const normCols = [{ key: "variable", label: "Variable", align: "left", format: "text" }];
      if (hasFactor) {
        normCols.push({ key: "group", label: factorVar, align: "left", format: "text" });
      }
      normCols.push(
        { key: "test", label: "Test", align: "left", format: "text" },
        { key: "statistic", label: "Statistic", align: "right", format: "number", decimals: 4 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      );

      blocks.push({
        id: "tbl_normality_tests",
        type: "table",
        title: hasFactor ? `Tests of Normality by ${factorVar}` : "Tests of Normality",
        columns: normCols,
        rows: normRows,
        footnotes: normFootnotes
      });
    }

    // ------------------------------------------------------------------
    // 2. TEST OF HOMOGENEITY OF VARIANCES (LEVENE'S TEST)
    // ------------------------------------------------------------------
    if (opts.levene) {
      if (!hasFactor) {
        notices.push("Levene's test of homogeneity of variances requires a Factor (grouping) variable.");
      } else {
        const levRows = [];
        for (const varName of vars) {
          const { groups } = groupedByVar.get(varName);
          const groupArrays = groups.map((g) => g.values);
          const levRes = leveneTest(groupArrays);
          if (levRes.length === 0) {
            notices.push(`Levene's test skipped for "${varName}": requires at least 2 valid groups with total N > k.`);
            continue;
          }
          levRes.forEach((r, idx) => {
            levRows.push({
              variable: idx === 0 ? varName : "",
              method: r.method,
              statistic: r.statistic,
              df1: r.df1,
              df2: r.df2,
              p: r.pValue
            });
          });
        }

        if (levRows.length > 0) {
          blocks.push({
            id: "tbl_levene_homogeneity",
            type: "table",
            title: `Test of Homogeneity of Variances (Levene's Test by ${factorVar})`,
            columns: [
              { key: "variable", label: "Variable", align: "left", format: "text" },
              { key: "method", label: "Method", align: "left", format: "text" },
              { key: "statistic", label: "Levene Statistic", align: "right", format: "number", decimals: 3 },
              { key: "df1", label: "df1", align: "right", format: "integer" },
              { key: "df2", label: "df2", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: levRows,
            footnotes: [
              "Note. Based on Median corresponds to the Brown-Forsythe test; adjusted df2 uses the Welch-Satterthwaite approximation. Trimmed Mean uses a 5% symmetric trim."
            ]
          });
        }
      }
    }

    // ------------------------------------------------------------------
    // 3. DESCRIPTIVE STATISTICS
    // ------------------------------------------------------------------
    if (opts.descriptives) {
      const descRows = [];
      for (const varName of vars) {
        const { groups } = groupedByVar.get(varName);
        groups.forEach((grp, idx) => {
          const d = computeDescriptives(grp.values, ciLevel);
          if (!d) return;
          const row = {
            variable: idx === 0 ? varName : "",
            n: d.n,
            mean: d.mean,
            seMean: d.seMean,
            ciLower: d.ciLower,
            ciUpper: d.ciUpper,
            trimmedMean5: d.trimmedMean5,
            median: d.median,
            variance: d.variance,
            sd: d.sd,
            min: d.min,
            max: d.max,
            range: d.range,
            iqr: d.iqr,
            skewness: d.skewness,
            seSkewness: d.seSkewness,
            kurtosis: d.kurtosis,
            seKurtosis: d.seKurtosis
          };
          if (hasFactor) {
            row.group = grp.label;
          }
          descRows.push(row);
        });
      }

      const descCols = [{ key: "variable", label: "Variable", align: "left", format: "text" }];
      if (hasFactor) {
        descCols.push({ key: "group", label: factorVar, align: "left", format: "text" });
      }
      descCols.push(
        { key: "n", label: "N", align: "right", format: "integer" },
        { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
        { key: "seMean", label: "SE Mean", align: "right", format: "number", decimals: 3 },
        { key: "ciLower", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
        { key: "ciUpper", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 },
        { key: "trimmedMean5", label: "5% Trimmed Mean", align: "right", format: "number", decimals: 3 },
        { key: "median", label: "Median", align: "right", format: "number", decimals: 3 },
        { key: "variance", label: "Variance", align: "right", format: "number", decimals: 3 },
        { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
        { key: "min", label: "Min", align: "right", format: "number", decimals: 3 },
        { key: "max", label: "Max", align: "right", format: "number", decimals: 3 },
        { key: "range", label: "Range", align: "right", format: "number", decimals: 3 },
        { key: "iqr", label: "IQR", align: "right", format: "number", decimals: 3 },
        { key: "skewness", label: "Skewness", align: "right", format: "number", decimals: 3 },
        { key: "seSkewness", label: "SE Skew.", align: "right", format: "number", decimals: 3 },
        { key: "kurtosis", label: "Kurtosis", align: "right", format: "number", decimals: 3 },
        { key: "seKurtosis", label: "SE Kurt.", align: "right", format: "number", decimals: 3 }
      );

      blocks.push({
        id: "tbl_explore_descriptives",
        type: "table",
        title: hasFactor ? `Descriptives by ${factorVar}` : "Descriptives",
        columns: descCols,
        rows: descRows,
        footnotes: [
          `Note. Confidence intervals are computed via Student's t distribution (${ciLevel}%). Skewness (G₁) and Excess Kurtosis (G₂) use bias-adjusted sample estimators.`
        ]
      });
    }

    // ------------------------------------------------------------------
    // 4. PERCENTILES & QUANTILES
    // ------------------------------------------------------------------
    if (opts.percentiles) {
      const pctRows = [];
      for (const varName of vars) {
        const { groups } = groupedByVar.get(varName);
        groups.forEach((grp, idx) => {
          const d = computeDescriptives(grp.values, ciLevel);
          if (!d) return;
          const row = {
            variable: idx === 0 ? varName : "",
            p5: d.percentiles.p5,
            p10: d.percentiles.p10,
            p25: d.percentiles.p25,
            p50: d.percentiles.p50,
            p75: d.percentiles.p75,
            p90: d.percentiles.p90,
            p95: d.percentiles.p95
          };
          if (hasFactor) {
            row.group = grp.label;
          }
          pctRows.push(row);
        });
      }

      const pctCols = [{ key: "variable", label: "Variable", align: "left", format: "text" }];
      if (hasFactor) {
        pctCols.push({ key: "group", label: factorVar, align: "left", format: "text" });
      }
      pctCols.push(
        { key: "p5", label: "5th", align: "right", format: "number", decimals: 3 },
        { key: "p10", label: "10th", align: "right", format: "number", decimals: 3 },
        { key: "p25", label: "25th (Q1)", align: "right", format: "number", decimals: 3 },
        { key: "p50", label: "50th (Median)", align: "right", format: "number", decimals: 3 },
        { key: "p75", label: "75th (Q3)", align: "right", format: "number", decimals: 3 },
        { key: "p90", label: "90th", align: "right", format: "number", decimals: 3 },
        { key: "p95", label: "95th", align: "right", format: "number", decimals: 3 }
      );

      blocks.push({
        id: "tbl_percentiles",
        type: "table",
        title: hasFactor ? `Percentiles by ${factorVar}` : "Percentiles",
        columns: pctCols,
        rows: pctRows,
        footnotes: ["Note. Percentiles are computed using linear interpolation (R Type 7)."]
      });
    }

    // ------------------------------------------------------------------
    // 5. EXTREME VALUES & TUKEY IQR OUTLIERS
    // ------------------------------------------------------------------
    if (opts.outliers) {
      const extRows = [];
      for (const varName of vars) {
        const { groups } = groupedByVar.get(varName);
        for (const grp of groups) {
          if (grp.items.length === 0) continue;
          const descSorted = grp.items.slice().sort((a, b) => b.value - a.value);
          const ascVals = grp.values.slice().sort((a, b) => a - b);
          const q1 = quantileType7(ascVals, 0.25);
          const q3 = quantileType7(ascVals, 0.75);
          const iqr = q3 - q1;

          const lowMild = q1 - 1.5 * iqr;
          const highMild = q3 + 1.5 * iqr;
          const lowExt = q1 - 3.0 * iqr;
          const highExt = q3 + 3.0 * iqr;

          const classify = (v) => {
            if (v > highExt) return "Extreme (> Q3 + 3.0×IQR)";
            if (v < lowExt) return "Extreme (< Q1 − 3.0×IQR)";
            if (v > highMild) return "Mild (> Q3 + 1.5×IQR)";
            if (v < lowMild) return "Mild (< Q1 − 1.5×IQR)";
            return "Within Fence";
          };

          const kShow = Math.min(extremeCount, descSorted.length);
          for (let i = 0; i < kShow; i++) {
            const item = descSorted[i];
            const row = {
              variable: i === 0 ? varName : "",
              direction: i === 0 ? "Highest" : "",
              rank: i + 1,
              caseNumber: item.caseNumber,
              value: item.value,
              fenceStatus: classify(item.value)
            };
            if (hasFactor) row.group = i === 0 ? grp.label : "";
            extRows.push(row);
          }

          const ascSorted = grp.items.slice().sort((a, b) => a.value - b.value);
          for (let i = 0; i < kShow; i++) {
            const item = ascSorted[i];
            const row = {
              variable: "",
              direction: i === 0 ? "Lowest" : "",
              rank: i + 1,
              caseNumber: item.caseNumber,
              value: item.value,
              fenceStatus: classify(item.value)
            };
            if (hasFactor) row.group = "";
            extRows.push(row);
          }
        }
      }

      const extCols = [{ key: "variable", label: "Variable", align: "left", format: "text" }];
      if (hasFactor) {
        extCols.push({ key: "group", label: factorVar, align: "left", format: "text" });
      }
      extCols.push(
        { key: "direction", label: "Tail", align: "left", format: "text" },
        { key: "rank", label: "Rank", align: "right", format: "integer" },
        { key: "caseNumber", label: "Case #", align: "right", format: "integer" },
        { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
        { key: "fenceStatus", label: "Tukey Fence", align: "left", format: "text" }
      );

      blocks.push({
        id: "tbl_extreme_values",
        type: "table",
        title: "Extreme Values & Tukey IQR Screening",
        columns: extCols,
        rows: extRows,
        footnotes: [
          "Note. Case # refers to the 1-based original row index in the dataset. Mild fences: Q1 − 1.5×IQR to Q3 + 1.5×IQR; Extreme fences: Q1 − 3.0×IQR to Q3 + 3.0×IQR (Tukey, 1977)."
        ]
      });
    }

    // ------------------------------------------------------------------
    // 6. DIAGNOSTIC PLOTS (SVG)
    // ------------------------------------------------------------------
    for (const varName of vars) {
      const { groups } = groupedByVar.get(varName);

      if (opts.histogram) {
        groups.forEach((grp, idx) => {
          const label = hasFactor ? `${varName} — ${factorVar}: ${grp.label}` : varName;
          const svg = buildHistogramSvg(grp.values, `Histogram & Normal Curve: ${label}`, varName);
          if (svg) {
            blocks.push({
              id: `plt_hist_${varName}_${idx}`,
              type: "chart",
              title: `Histogram: ${label}`,
              renderType: "svg",
              svg,
              footnotes: ["Note. Bin count follows Sturges' rule; red curve represents the theoretical normal distribution scaled to bin width."]
            });
          }
        });
      }

      if (opts.qqPlot) {
        groups.forEach((grp, idx) => {
          const label = hasFactor ? `${varName} — ${factorVar}: ${grp.label}` : varName;
          const svg = buildQQPlotSvg(grp.values, `Normal Q-Q Plot: ${label}`, varName);
          if (svg) {
            blocks.push({
              id: `plt_qq_${varName}_${idx}`,
              type: "chart",
              title: `Normal Q-Q Plot: ${label}`,
              renderType: "svg",
              svg,
              footnotes: ["Note. Plotting positions use Blom's formula (i − 3/8) / (n + 1/4); dashed reference line represents y = Mean + SD × z."]
            });
          }
        });
      }

      if (opts.ppPlot) {
        groups.forEach((grp, idx) => {
          const label = hasFactor ? `${varName} — ${factorVar}: ${grp.label}` : varName;
          const svg = buildDetrendedPPPlotSvg(grp.values, `Detrended Normal P-P Plot: ${label}`);
          if (svg) {
            blocks.push({
              id: `plt_pp_${varName}_${idx}`,
              type: "chart",
              title: `Detrended Normal P-P Plot: ${label}`,
              renderType: "svg",
              svg,
              footnotes: ["Note. Vertical axis displays (Observed Cumulative Probability − Expected Normal CDF)."]
            });
          }
        });
      }

      if (opts.boxPlot) {
        const svg = buildBoxPlotSvg(groups, varName, factorVar);
        if (svg) {
          blocks.push({
            id: `plt_box_${varName}`,
            type: "chart",
            title: hasFactor ? `Box Plot: ${varName} by ${factorVar}` : `Box Plot: ${varName}`,
            renderType: "svg",
            svg,
            footnotes: ["Note. Red line indicates median; whiskers extend to the farthest points within 1.5×IQR. Open circles denote mild outliers (> 1.5×IQR) and crosses denote extreme outliers (> 3.0×IQR)."]
          });
        }
      }
    }

    // Technical diagnostic notices (if any)
    if (notices.length > 0) {
      blocks.push({
        id: "ntc_normality_diagnostics",
        type: "notice",
        level: "warning",
        message: notices.join(" | ")
      });
    }

    return {
      title: "Normality Tests & Exploration",
      subtitle: hasFactor
        ? `Dependent: ${vars.join(", ")} | Factor: ${factorVar}`
        : `Dependent: ${vars.join(", ")}`,
      meta: {
        nUsed: Number.isFinite(minUsed) ? minUsed : 0,
        nExcluded: maxExcluded
      },
      blocks
    };
  }
};
