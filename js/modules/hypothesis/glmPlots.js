/**
 * js/modules/hypothesis/glmPlots.js
 * Clean Vector SVG Chart Generators for GLM (Profile Plot, Q-Q Plot, Residuals vs. Predicted).
 */

import { normalQuantile } from "../../core/math/distributions.js";

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function niceTicks(minVal, maxVal, targetCount = 5) {
  let lo = minVal;
  let hi = maxVal;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  if (Math.abs(hi - lo) < 1e-12) {
    lo -= 1;
    hi += 1;
  }
  const range = hi - lo;
  const roughStep = range / Math.max(2, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let step;
  if (norm <= 1.5) step = 1 * mag;
  else if (norm <= 3) step = 2 * mag;
  else if (norm <= 7) step = 5 * mag;
  else step = 10 * mag;

  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 0.5; v += step) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(10)));
  }
  return ticks;
}

export function buildProfilePlotSVG({ yLabel, factor1, factor2, seriesData, ciLabel }) {
  const W = 600;
  const H = 320;
  const hasLegend = Boolean(factor2);
  const padL = 64;
  const padR = hasLegend ? 130 : 28;
  const padT = 26;
  const padB = 56;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const palette = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#be185d"];

  let minY = Infinity, maxY = -Infinity;
  for (const s of seriesData) {
    for (const pt of s.points) {
      if (pt.mean !== null) {
        const lo = pt.ciLo !== null ? pt.ciLo : pt.mean;
        const hi = pt.ciHi !== null ? pt.ciHi : pt.mean;
        if (lo < minY) minY = lo;
        if (hi > maxY) maxY = hi;
      }
    }
  }
  const yTicks = niceTicks(minY, maxY, 5);
  const yMin = yTicks[0], yMax = yTicks[yTicks.length - 1], ySpan = yMax - yMin || 1;
  const mapY = v => padT + plotH - ((v - yMin) / ySpan) * plotH;

  const nLvl1 = factor1.levels.length;
  const mapX = idx => nLvl1 === 1 ? padL + plotW / 2 : padL + (plotW * (idx + 0.5)) / nLvl1;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">`;

  for (const t of yTicks) {
    const yy = mapY(t);
    svg += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${padL + plotW}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#475569">${t.toFixed(Math.abs(t) >= 100 ? 0 : 2)}</text>`;
  }

  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;

  for (let i = 0; i < nLvl1; i++) {
    const xx = mapX(i);
    svg += `<line x1="${xx.toFixed(1)}" y1="${padT + plotH}" x2="${xx.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${padT + plotH + 20}" text-anchor="middle" font-size="11" fill="#334155">${escapeXml(factor1.levels[i].label)}</text>`;
  }

  svg += `<text x="${padL + plotW / 2}" y="${H - 12}" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">${escapeXml(factor1.name)}</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Marginal Mean (${escapeXml(yLabel)})</text>`;

  const nSeries = seriesData.length;
  for (let sIdx = 0; sIdx < nSeries; sIdx++) {
    const s = seriesData[sIdx];
    const col = palette[sIdx % palette.length];
    const jitter = nSeries > 1 ? (sIdx - (nSeries - 1) / 2) * 5 : 0;
    const polyPts = [];

    for (let i = 0; i < s.points.length; i++) {
      const pt = s.points[i];
      if (pt.mean === null) continue;
      const cx = mapX(i) + jitter;
      const cy = mapY(pt.mean);
      polyPts.push(`${cx.toFixed(1)},${cy.toFixed(1)}`);
      if (pt.ciLo !== null && pt.ciHi !== null) {
        const yLo = mapY(pt.ciLo), yHi = mapY(pt.ciHi);
        svg += `<line x1="${cx.toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="${col}" stroke-width="1.3" opacity="0.8"/>`;
        svg += `<line x1="${(cx - 4).toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="${col}" stroke-width="1.3"/>`;
        svg += `<line x1="${(cx - 4).toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="${col}" stroke-width="1.3"/>`;
      }
    }

    if (polyPts.length > 1) {
      svg += `<polyline points="${polyPts.join(" ")}" fill="none" stroke="${col}" stroke-width="2"/>`;
    }
    for (let i = 0; i < s.points.length; i++) {
      const pt = s.points[i];
      if (pt.mean === null) continue;
      const cx = mapX(i) + jitter, cy = mapY(pt.mean);
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="${col}" stroke="#ffffff" stroke-width="1.2"/>`;
    }
  }

  if (hasLegend) {
    const legX = padL + plotW + 14;
    svg += `<text x="${legX}" y="${padT + 10}" font-size="11" font-weight="700" fill="#0f172a">${escapeXml(factor2.name)}</text>`;
    for (let sIdx = 0; sIdx < seriesData.length; sIdx++) {
      const ly = padT + 28 + sIdx * 20;
      const col = palette[sIdx % palette.length];
      svg += `<line x1="${legX}" y1="${ly - 4}" x2="${legX + 16}" y2="${ly - 4}" stroke="${col}" stroke-width="2"/>`;
      svg += `<circle cx="${legX + 8}" cy="${ly - 4}" r="3.2" fill="${col}"/>`;
      svg += `<text x="${legX + 22}" y="${ly}" font-size="11" fill="#334155">${escapeXml(seriesData[sIdx].label)}</text>`;
    }
  }

  svg += `<text x="${padL + plotW}" y="${padT - 8}" text-anchor="end" font-size="10" fill="#64748b">Error bars: ${escapeXml(ciLabel)}</text>`;
  svg += `</svg>`;
  return svg;
}

export function buildQQPlotSVG(stdResiduals, yName) {
  const n = stdResiduals.length;
  const sorted = stdResiduals.slice().sort((a, b) => a - b);
  const theo = Array.from({ length: n }, (_, i) => normalQuantile((i + 0.5) / n));

  const W = 520, H = 300;
  const padL = 56, padR = 24, padT = 22, padB = 48;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  const ticks = niceTicks(Math.min(theo[0], sorted[0], -2.5), Math.max(theo[n - 1], sorted[n - 1], 2.5), 6);
  const lo = ticks[0], hi = ticks[ticks.length - 1], span = hi - lo || 1;
  const mapX = v => padL + ((v - lo) / span) * plotW;
  const mapY = v => padT + plotH - ((v - lo) / span) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">`;
  for (const t of ticks) {
    const xx = mapX(t), yy = mapY(t);
    svg += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${padL + plotW}" y2="${yy.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<line x1="${xx.toFixed(1)}" y1="${padT}" x2="${xx.toFixed(1)}" y2="${padT + plotH}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${t.toFixed(1)}</text>`;
    svg += `<text x="${xx.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${t.toFixed(1)}</text>`;
  }

  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${mapX(lo).toFixed(1)}" y1="${mapY(lo).toFixed(1)}" x2="${mapX(hi).toFixed(1)}" y2="${mapY(hi).toFixed(1)}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>`;

  for (let i = 0; i < n; i++) {
    svg += `<circle cx="${mapX(theo[i]).toFixed(1)}" cy="${mapY(sorted[i]).toFixed(1)}" r="3.2" fill="#2563eb" opacity="0.7"/>`;
  }

  svg += `<text x="${padL + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Theoretical Quantiles</text>`;
  svg += `<text x="15" y="${padT + plotH / 2}" transform="rotate(-90 15 ${padT + plotH / 2})" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Standardized Residuals (${escapeXml(yName)})</text>`;
  svg += `</svg>`;
  return svg;
}

export function buildResidPredPlotSVG(predicted, stdResiduals, yName) {
  const n = predicted.length;
  const W = 520, H = 300;
  const padL = 56, padR = 24, padT = 22, padB = 48;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  const xTicks = niceTicks(Math.min(...predicted), Math.max(...predicted), 5);
  const yTicks = niceTicks(Math.min(-2.5, ...stdResiduals), Math.max(2.5, ...stdResiduals), 5);
  const xLo = xTicks[0], xHi = xTicks[xTicks.length - 1], xSpan = xHi - xLo || 1;
  const yLo = yTicks[0], yHi = yTicks[yTicks.length - 1], ySpan = yHi - yLo || 1;
  const mapX = v => padL + ((v - xLo) / xSpan) * plotW;
  const mapY = v => padT + plotH - ((v - yLo) / ySpan) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">`;
  for (const t of yTicks) {
    const yy = mapY(t);
    svg += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${padL + plotW}" y2="${yy.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${t.toFixed(1)}</text>`;
  }
  for (const t of xTicks) {
    const xx = mapX(t);
    svg += `<line x1="${xx.toFixed(1)}" y1="${padT}" x2="${xx.toFixed(1)}" y2="${padT + plotH}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${t.toFixed(Math.abs(t) >= 100 ? 0 : 1)}</text>`;
  }

  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${padL}" y1="${mapY(0).toFixed(1)}" x2="${padL + plotW}" y2="${mapY(0).toFixed(1)}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="5,4"/>`;

  for (let i = 0; i < n; i++) {
    svg += `<circle cx="${mapX(predicted[i]).toFixed(1)}" cy="${mapY(stdResiduals[i]).toFixed(1)}" r="3.2" fill="#059669" opacity="0.7"/>`;
  }

  svg += `<text x="${padL + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Predicted Values (${escapeXml(yName)})</text>`;
  svg += `<text x="15" y="${padT + plotH / 2}" transform="rotate(-90 15 ${padT + plotH / 2})" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Standardized Residuals</text>`;
  svg += `</svg>`;
  return svg;
}
