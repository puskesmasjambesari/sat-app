/**
 * js/modules/panel/dynamicGmmPlots.js
 * Pure Vector SVG Diagnostic & Post-Estimation Charts for Dynamic Panel GMM (SAT).
 *
 * Charts:
 * 1. buildBondPersistenceBoundSvg  - Bond (2002) Nickell-Bias Interval (FE vs. GMM CI vs. OLS)
 * 2. buildSrLrForestPlotSvg        - Short-Run vs. Long-Run Multiplier Forest Plot
 * 3. buildDynamicIrPathSvg         - Dynamic Horizon-h & Cumulative Adjustment Path Plot
 * 4. buildGmmResidVsFittedSvg      - GMM Level Residuals vs. Fitted Values
 * 5. buildGmmQQAndHistSvg          - Dual Normal Q-Q Plot & Standardized Residual Histogram
 */

import { normalPDF, normalQuantile } from "../../core/math/distributions.js";

const FONT_STACK = "system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif";

function escXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function fmtTick(v) {
  if (!Number.isFinite(v)) return "";
  const av = Math.abs(v);
  if (av === 0) return "0";
  if (av >= 1000 || av < 0.001) return v.toExponential(1);
  if (av >= 100) return v.toFixed(0);
  if (av >= 10) return v.toFixed(1);
  if (av >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

function niceTicks(minVal, maxVal, targetCount = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
  if (Math.abs(maxVal - minVal) < 1e-12) {
    const pad = Math.abs(minVal) * 0.2 || 1;
    minVal -= pad;
    maxVal += pad;
  }
  const range = maxVal - minVal;
  const rawStep = range / Math.max(1, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step;
  if (norm <= 1.5) step = 1 * mag;
  else if (norm <= 3) step = 2 * mag;
  else if (norm <= 7) step = 5 * mag;
  else step = 10 * mag;

  const start = Math.floor(minVal / step) * step;
  const end = Math.ceil(maxVal / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 0.25; v += step) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : v);
    if (ticks.length > 20) break;
  }
  return ticks;
}

// ============================================================================
// 1. BOND (2002) PERSISTENCE BOUND PLOT (WITHIN FE vs. DYNAMIC GMM vs. OLS)
// ============================================================================

export function buildBondPersistenceBoundSvg(bondResult, depVar) {
  if (!bondResult || !bondResult.available) return null;
  const { fe, gmm, ols } = bondResult.lag1Bounds || {};
  if (!fe || !gmm || !ols) return null;

  const vals = [fe.estimate, ols.estimate, gmm.estimate];
  if (Number.isFinite(gmm.ciLow)) vals.push(gmm.ciLow);
  if (Number.isFinite(gmm.ciHigh)) vals.push(gmm.ciHigh);
  if (Number.isFinite(fe.ciLow)) vals.push(fe.ciLow);
  if (Number.isFinite(ols.ciHigh)) vals.push(ols.ciHigh);

  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  const pad = Math.max(0.05, (rawMax - rawMin) * 0.18);
  const ticks = niceTicks(rawMin - pad, rawMax + pad, 6);
  const xMin = ticks[0];
  const xMax = ticks[ticks.length - 1];

  const W = 580;
  const H = 225;
  const mL = 135;
  const mR = 28;
  const mT = 36;
  const mB = 46;
  const pW = W - mL - mR;
  const pH = H - mT - mB;
  const sx = (v) => mL + ((v - xMin) / (xMax - xMin)) * pW;

  const rows = [
    { label: "Pooled OLS (Upper)", est: ols.estimate, lo: ols.ciLow, hi: ols.ciHigh, color: "#d97706" },
    { label: "Dynamic GMM", est: gmm.estimate, lo: gmm.ciLow, hi: gmm.ciHigh, color: "#1d4ed8" },
    { label: "Within FE (Lower)", est: fe.estimate, lo: fe.ciLow, hi: fe.ciHigh, color: "#0f766e" }
  ];

  const corridorLo = sx(Math.min(fe.estimate, ols.estimate));
  const corridorHi = sx(Math.max(fe.estimate, ols.estimate));

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:${FONT_STACK};background:#ffffff;">`;

  // Title
  s += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">Bond (2002) Persistence Bounds — ${escXml(bondResult.lag1Label || "L1." + depVar)}</text>`;

  // Shaded [FE, OLS] valid corridor
  s += `<rect x="${corridorLo.toFixed(1)}" y="${mT}" width="${Math.max(1, corridorHi - corridorLo).toFixed(1)}" height="${pH}" fill="#dbeafe" opacity="0.55" />`;
  s += `<line x1="${corridorLo.toFixed(1)}" y1="${mT}" x2="${corridorLo.toFixed(1)}" y2="${mT + pH}" stroke="#0f766e" stroke-dasharray="4,3" stroke-width="1.2"/>`;
  s += `<line x1="${corridorHi.toFixed(1)}" y1="${mT}" x2="${corridorHi.toFixed(1)}" y2="${mT + pH}" stroke="#d97706" stroke-dasharray="4,3" stroke-width="1.2"/>`;

  // Grid & x-axis ticks
  for (const tk of ticks) {
    const gx = sx(tk);
    s += `<line x1="${gx.toFixed(1)}" y1="${mT}" x2="${gx.toFixed(1)}" y2="${mT + pH}" stroke="#e2e8f0" stroke-width="1"/>`;
    s += `<text x="${gx.toFixed(1)}" y="${mT + pH + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`;
  }

  // Unit root reference line if inside range
  if (xMin <= 1.0 && xMax >= 1.0) {
    const x1 = sx(1.0);
    s += `<line x1="${x1.toFixed(1)}" y1="${mT}" x2="${x1.toFixed(1)}" y2="${mT + pH}" stroke="#dc2626" stroke-dasharray="2,2" stroke-width="1.1"/>`;
  }

  // Plot border
  s += `<rect x="${mL}" y="${mT}" width="${pW}" height="${pH}" fill="none" stroke="#94a3b8" stroke-width="1"/>`;

  // Rows
  rows.forEach((row, idx) => {
    const cy = mT + ((idx + 0.5) * pH) / rows.length;
    s += `<text x="${mL - 10}" y="${(cy + 4).toFixed(1)}" text-anchor="end" font-size="11" font-weight="${idx === 1 ? "700" : "500"}" fill="#1e293b">${escXml(row.label)}</text>`;

    if (Number.isFinite(row.lo) && Number.isFinite(row.hi)) {
      const xLo = sx(row.lo);
      const xHi = sx(row.hi);
      s += `<line x1="${xLo.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${xHi.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${row.color}" stroke-width="${idx === 1 ? 2.4 : 1.8}"/>`;
      s += `<line x1="${xLo.toFixed(1)}" y1="${(cy - 5).toFixed(1)}" x2="${xLo.toFixed(1)}" y2="${(cy + 5).toFixed(1)}" stroke="${row.color}" stroke-width="1.6"/>`;
      s += `<line x1="${xHi.toFixed(1)}" y1="${(cy - 5).toFixed(1)}" x2="${xHi.toFixed(1)}" y2="${(cy + 5).toFixed(1)}" stroke="${row.color}" stroke-width="1.6"/>`;
    }

    const cx = sx(row.est);
    s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${idx === 1 ? 5.2 : 4.2}" fill="${row.color}" stroke="#ffffff" stroke-width="1.2"/>`;
    s += `<text x="${(cx + 8).toFixed(1)}" y="${(cy - 7).toFixed(1)}" font-size="9.5" font-weight="600" fill="${row.color}">${row.est.toFixed(3)}</text>`;
  });

  // Axis caption
  s += `<text x="${mL + pW / 2}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="#475569">Coefficient Estimate &amp; 95% CI (Shaded Area = [FE, OLS] Interval)</text>`;
  s += `</svg>`;
  return s;
}

// ============================================================================
// 2. SHORT-RUN vs. LONG-RUN MULTIPLIER FOREST PLOT
// ============================================================================

export function buildSrLrForestPlotSvg(longRunResult) {
  if (!longRunResult || !longRunResult.multipliers || longRunResult.multipliers.length === 0) {
    return null;
  }

  const items = longRunResult.multipliers.slice(0, 12); // keep clean legibility
  const allVals = [0];
  for (const it of items) {
    if (Number.isFinite(it.shortRun.ciLow)) allVals.push(it.shortRun.ciLow);
    if (Number.isFinite(it.shortRun.ciHigh)) allVals.push(it.shortRun.ciHigh);
    if (Number.isFinite(it.shortRun.estimate)) allVals.push(it.shortRun.estimate);
    if (it.valid && Number.isFinite(it.longRun.ciLow)) allVals.push(it.longRun.ciLow);
    if (it.valid && Number.isFinite(it.longRun.ciHigh)) allVals.push(it.longRun.ciHigh);
    if (it.valid && Number.isFinite(it.longRun.estimate)) allVals.push(it.longRun.estimate);
  }

  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const pad = Math.max(0.05, (rawMax - rawMin) * 0.12);
  const ticks = niceTicks(rawMin - pad, rawMax + pad, 6);
  const xMin = ticks[0];
  const xMax = ticks[ticks.length - 1];

  const rowH = 38;
  const W = 580;
  const mL = 148;
  const mR = 26;
  const mT = 46;
  const mB = 42;
  const pH = Math.max(90, items.length * rowH);
  const H = mT + pH + mB;
  const pW = W - mL - mR;
  const sx = (v) => mL + ((v - xMin) / (xMax - xMin)) * pW;

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:${FONT_STACK};background:#ffffff;">`;
  s += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">Short-Run vs. Long-Run Multipliers (95% CI)</text>`;

  // Legend
  s += `<circle cx="${mL + 10}" cy="35" r="4" fill="#2563eb"/><text x="${mL + 19}" y="38.5" font-size="10" fill="#334155">Short-Run</text>`;
  s += `<rect x="${mL + 88}" y="31" width="8" height="8" fill="#0d9488"/><text x="${mL + 101}" y="38.5" font-size="10" fill="#334155">Long-Run (Delta Method)</text>`;

  // Vertical gridlines
  for (const tk of ticks) {
    const gx = sx(tk);
    s += `<line x1="${gx.toFixed(1)}" y1="${mT}" x2="${gx.toFixed(1)}" y2="${mT + pH}" stroke="#e2e8f0" stroke-width="1"/>`;
    s += `<text x="${gx.toFixed(1)}" y="${mT + pH + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`;
  }

  // Zero reference line
  if (xMin <= 0 && xMax >= 0) {
    const x0 = sx(0);
    s += `<line x1="${x0.toFixed(1)}" y1="${mT}" x2="${x0.toFixed(1)}" y2="${mT + pH}" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.2"/>`;
  }

  s += `<rect x="${mL}" y="${mT}" width="${pW}" height="${pH}" fill="none" stroke="#94a3b8" stroke-width="1"/>`;

  items.forEach((it, idx) => {
    const yMid = mT + (idx + 0.5) * rowH;
    const ySr = yMid - 7;
    const yLr = yMid + 7;

    if (idx > 0) {
      s += `<line x1="${mL}" y1="${(mT + idx * rowH).toFixed(1)}" x2="${mL + pW}" y2="${(mT + idx * rowH).toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
    }

    const shortLbl = it.label.length > 20 ? `${it.label.slice(0, 19)}…` : it.label;
    s += `<text x="${mL - 10}" y="${(yMid + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#1e293b">${escXml(shortLbl)}</text>`;

    // Short-Run
    const sr = it.shortRun;
    if (Number.isFinite(sr.ciLow) && Number.isFinite(sr.ciHigh)) {
      s += `<line x1="${sx(sr.ciLow).toFixed(1)}" y1="${ySr.toFixed(1)}" x2="${sx(sr.ciHigh).toFixed(1)}" y2="${ySr.toFixed(1)}" stroke="#2563eb" stroke-width="1.8"/>`;
    }
    if (Number.isFinite(sr.estimate)) {
      s += `<circle cx="${sx(sr.estimate).toFixed(1)}" cy="${ySr.toFixed(1)}" r="3.8" fill="#2563eb" stroke="#ffffff" stroke-width="1"/>`;
    }

    // Long-Run
    if (it.valid && Number.isFinite(it.longRun.estimate)) {
      const lr = it.longRun;
      if (Number.isFinite(lr.ciLow) && Number.isFinite(lr.ciHigh)) {
        s += `<line x1="${sx(lr.ciLow).toFixed(1)}" y1="${yLr.toFixed(1)}" x2="${sx(lr.ciHigh).toFixed(1)}" y2="${yLr.toFixed(1)}" stroke="#0d9488" stroke-width="1.8"/>`;
      }
      const cx = sx(lr.estimate);
      s += `<rect x="${(cx - 3.6).toFixed(1)}" y="${(yLr - 3.6).toFixed(1)}" width="7.2" height="7.2" fill="#0d9488" stroke="#ffffff" stroke-width="1"/>`;
    }
  });

  s += `<text x="${mL + pW / 2}" y="${H - 8}" text-anchor="middle" font-size="10.5" fill="#475569">Estimated Effect Size</text>`;
  s += `</svg>`;
  return s;
}

// ============================================================================
// 3. DYNAMIC ADJUSTMENT / CUMULATIVE MARGINAL EFFECT PATH (IRF)
// ============================================================================

export function buildDynamicIrPathSvg(marginalResult, depVar) {
  if (!marginalResult || !marginalResult.horizonPaths || marginalResult.horizonPaths.length === 0) {
    return null;
  }

  const paths = marginalResult.horizonPaths.slice(0, 4);
  const colors = ["#1d4ed8", "#0d9488", "#d97706", "#7c3aed"];
  const H_max = paths[0].steps.length - 1;

  const yVals = [0];
  paths.forEach((p, idx) => {
    for (const st of p.steps) {
      if (Number.isFinite(st.cumulative.estimate)) yVals.push(st.cumulative.estimate);
      if (idx === 0) {
        if (Number.isFinite(st.cumulative.ciLow)) yVals.push(st.cumulative.ciLow);
        if (Number.isFinite(st.cumulative.ciHigh)) yVals.push(st.cumulative.ciHigh);
      }
    }
    if (Number.isFinite(p.longRunAsymptote)) yVals.push(p.longRunAsymptote);
  });

  const yMinRaw = Math.min(...yVals);
  const yMaxRaw = Math.max(...yVals);
  const yPad = Math.max(0.05, (yMaxRaw - yMinRaw) * 0.12);
  const yTicks = niceTicks(yMinRaw - yPad, yMaxRaw + yPad, 5);
  const yMin = yTicks[0];
  const yMax = yTicks[yTicks.length - 1];

  const W = 580;
  const H = 290;
  const mL = 62;
  const mR = 24;
  const mT = 48;
  const mB = 46;
  const pW = W - mL - mR;
  const pH = H - mT - mB;

  const sx = (h) => mL + (H_max > 0 ? (h / H_max) * pW : 0);
  const sy = (v) => mT + pH - ((v - yMin) / (yMax - yMin)) * pH;

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:${FONT_STACK};background:#ffffff;">`;
  s += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">Dynamic Cumulative Marginal Effect Path on ${escXml(depVar)}</text>`;

  // Legend
  let legX = mL;
  paths.forEach((p, idx) => {
    const col = colors[idx % colors.length];
    s += `<line x1="${legX}" y1="35" x2="${legX + 14}" y2="35" stroke="${col}" stroke-width="2.2"/>`;
    s += `<circle cx="${legX + 7}" cy="35" r="2.8" fill="${col}"/>`;
    const lbl = p.varName.length > 14 ? `${p.varName.slice(0, 13)}…` : p.varName;
    s += `<text x="${legX + 19}" y="38.5" font-size="10" fill="#334155">${escXml(lbl)}${idx === 0 ? " (+95% CI)" : ""}</text>`;
    legX += 118;
  });

  // Grid Y
  for (const tk of yTicks) {
    const gy = sy(tk);
    s += `<line x1="${mL}" y1="${gy.toFixed(1)}" x2="${mL + pW}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    s += `<text x="${mL - 8}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`;
  }

  // Zero line
  if (yMin <= 0 && yMax >= 0) {
    const y0 = sy(0);
    s += `<line x1="${mL}" y1="${y0.toFixed(1)}" x2="${mL + pW}" y2="${y0.toFixed(1)}" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.1"/>`;
  }

  // X ticks (horizons)
  const stepX = H_max > 10 ? 2 : 1;
  for (let h = 0; h <= H_max; h += stepX) {
    const gx = sx(h);
    s += `<line x1="${gx.toFixed(1)}" y1="${mT}" x2="${gx.toFixed(1)}" y2="${mT + pH}" stroke="#f1f5f9" stroke-width="1"/>`;
    s += `<text x="${gx.toFixed(1)}" y="${mT + pH + 16}" text-anchor="middle" font-size="10" fill="#475569">h=${h}</text>`;
  }

  s += `<rect x="${mL}" y="${mT}" width="${pW}" height="${pH}" fill="none" stroke="#94a3b8" stroke-width="1"/>`;

  // Shaded 95% CI band for first predictor
  const primary = paths[0];
  const upperPts = [];
  const lowerPts = [];
  for (const st of primary.steps) {
    if (Number.isFinite(st.cumulative.ciHigh) && Number.isFinite(st.cumulative.ciLow)) {
      upperPts.push(`${sx(st.horizon).toFixed(1)},${sy(st.cumulative.ciHigh).toFixed(1)}`);
      lowerPts.unshift(`${sx(st.horizon).toFixed(1)},${sy(st.cumulative.ciLow).toFixed(1)}`);
    }
  }
  if (upperPts.length > 1) {
    s += `<polygon points="${upperPts.concat(lowerPts).join(" ")}" fill="${colors[0]}" opacity="0.14"/>`;
  }

  // Lines & LR asymptote for each predictor
  paths.forEach((p, idx) => {
    const col = colors[idx % colors.length];
    if (Number.isFinite(p.longRunAsymptote) && p.longRunAsymptote >= yMin && p.longRunAsymptote <= yMax) {
      const yLr = sy(p.longRunAsymptote);
      s += `<line x1="${mL}" y1="${yLr.toFixed(1)}" x2="${mL + pW}" y2="${yLr.toFixed(1)}" stroke="${col}" stroke-dasharray="3,4" stroke-width="1" opacity="0.7"/>`;
    }

    const pts = p.steps
      .filter((st) => Number.isFinite(st.cumulative.estimate))
      .map((st) => `${sx(st.horizon).toFixed(1)},${sy(st.cumulative.estimate).toFixed(1)}`);
    if (pts.length > 1) {
      s += `<polyline points="${pts.join(" ")}" fill="none" stroke="${col}" stroke-width="${idx === 0 ? 2.4 : 1.9}"/>`;
    }
    for (const st of p.steps) {
      if (!Number.isFinite(st.cumulative.estimate)) continue;
      s += `<circle cx="${sx(st.horizon).toFixed(1)}" cy="${sy(st.cumulative.estimate).toFixed(1)}" r="${idx === 0 ? 3.5 : 2.8}" fill="${col}" stroke="#ffffff" stroke-width="1"/>`;
    }
  });

  s += `<text x="${mL + pW / 2}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="#475569">Horizon (Periods After 1-Unit Permanent Shock; Dashed = Long-Run Asymptote)</text>`;
  s += `<text x="16" y="${mT + pH / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 16 ${mT + pH / 2})">Cumulative Response</text>`;
  s += `</svg>`;
  return s;
}

// ============================================================================
// 4. GMM LEVEL RESIDUALS vs. FITTED VALUES
// ============================================================================

export function buildGmmResidVsFittedSvg(fitResult) {
  const pts = [];
  for (const rows of fitResult.residuals.levelIdiosyncraticByEntity) {
    for (const r of rows) {
      if (Number.isFinite(r.fitted) && Number.isFinite(r.residual)) {
        pts.push({ x: r.fitted, y: r.residual });
      }
    }
  }
  if (pts.length < 3) return null;

  // Compute SD for +/-2 SD guide lines
  const meanY = pts.reduce((a, p) => a + p.y, 0) / pts.length;
  const sdY = Math.sqrt(
    pts.reduce((a, p) => a + (p.y - meanY) * (p.y - meanY), 0) / Math.max(1, pts.length - 1)
  );

  // Downsample deterministically if huge dataset
  const maxPts = 1200;
  const step = pts.length > maxPts ? Math.ceil(pts.length / maxPts) : 1;
  const plotPts = step === 1 ? pts : pts.filter((_, i) => i % step === 0);

  let xMinR = Infinity;
  let xMaxR = -Infinity;
  let yMinR = Infinity;
  let yMaxR = -Infinity;
  for (const p of plotPts) {
    if (p.x < xMinR) xMinR = p.x;
    if (p.x > xMaxR) xMaxR = p.x;
    if (p.y < yMinR) yMinR = p.y;
    if (p.y > yMaxR) yMaxR = p.y;
  }
  yMinR = Math.min(yMinR, -2 * sdY);
  yMaxR = Math.max(yMaxR, 2 * sdY);

  const xTicks = niceTicks(xMinR, xMaxR, 5);
  const yTicks = niceTicks(yMinR, yMaxR, 5);
  const xMin = xTicks[0];
  const xMax = xTicks[xTicks.length - 1];
  const yMin = yTicks[0];
  const yMax = yTicks[yTicks.length - 1];

  const W = 560;
  const H = 280;
  const mL = 62;
  const mR = 22;
  const mT = 34;
  const mB = 44;
  const pW = W - mL - mR;
  const pH = H - mT - mB;
  const sx = (v) => mL + ((v - xMin) / (xMax - xMin)) * pW;
  const sy = (v) => mT + pH - ((v - yMin) / (yMax - yMin)) * pH;

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:${FONT_STACK};background:#ffffff;">`;
  s += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">GMM Idiosyncratic Level Residuals vs. Fitted Values</text>`;

  for (const tk of yTicks) {
    const gy = sy(tk);
    s += `<line x1="${mL}" y1="${gy.toFixed(1)}" x2="${mL + pW}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    s += `<text x="${mL - 8}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`;
  }
  for (const tk of xTicks) {
    const gx = sx(tk);
    s += `<line x1="${gx.toFixed(1)}" y1="${mT}" x2="${gx.toFixed(1)}" y2="${mT + pH}" stroke="#f1f5f9" stroke-width="1"/>`;
    s += `<text x="${gx.toFixed(1)}" y="${mT + pH + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(tk))}</text>`;
  }

  // Zero and +/- 2 SD reference lines
  if (yMin <= 0 && yMax >= 0) {
    const y0 = sy(0);
    s += `<line x1="${mL}" y1="${y0.toFixed(1)}" x2="${mL + pW}" y2="${y0.toFixed(1)}" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.2"/>`;
  }
  if (sdY > 0) {
    for (const mult of [-2, 2]) {
      const val = mult * sdY;
      if (val >= yMin && val <= yMax) {
        const gy = sy(val);
        s += `<line x1="${mL}" y1="${gy.toFixed(1)}" x2="${mL + pW}" y2="${gy.toFixed(1)}" stroke="#94a3b8" stroke-dasharray="2,3" stroke-width="1"/>`;
      }
    }
  }

  s += `<rect x="${mL}" y="${mT}" width="${pW}" height="${pH}" fill="none" stroke="#94a3b8" stroke-width="1"/>`;

  for (const p of plotPts) {
    s += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="2.6" fill="#2563eb" opacity="0.55"/>`;
  }

  s += `<text x="${mL + pW / 2}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="#475569">Fitted Values (Level)</text>`;
  s += `<text x="16" y="${mT + pH / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 16 ${mT + pH / 2})">Idiosyncratic Residual</text>`;
  s += `</svg>`;
  return s;
}

// ============================================================================
// 5. DUAL NORMAL Q-Q PLOT & STANDARDIZED RESIDUAL HISTOGRAM
// ============================================================================

export function buildGmmQQAndHistSvg(fitResult) {
  const raw = [];
  for (const rows of fitResult.residuals.levelIdiosyncraticByEntity) {
    for (const r of rows) {
      if (Number.isFinite(r.residual)) raw.push(r.residual);
    }
  }
  const n = raw.length;
  if (n < 5) return null;

  const mean = raw.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(raw.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (n - 1));
  if (!Number.isFinite(sd) || sd <= 1e-14) return null;

  const std = raw.map((v) => (v - mean) / sd).sort((a, b) => a - b);

  const W = 580;
  const H = 265;
  const mT = 36;
  const mB = 42;
  const pH = H - mT - mB;

  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:${FONT_STACK};background:#ffffff;">`;

  // --- LEFT PANEL: Normal Q-Q Plot ---
  const lL = 48;
  const lW = 225;
  const qMin = Math.min(-3, std[0]);
  const qMax = Math.max(3, std[n - 1]);
  const qTicks = niceTicks(qMin, qMax, 5);
  const qLo = qTicks[0];
  const qHi = qTicks[qTicks.length - 1];
  const sxL = (v) => lL + ((v - qLo) / (qHi - qLo)) * lW;
  const syL = (v) => mT + pH - ((v - qLo) / (qHi - qLo)) * pH;

  s += `<text x="${lL + lW / 2}" y="20" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">Normal Q-Q Plot</text>`;

  for (const tk of qTicks) {
    const gx = sxL(tk);
    const gy = syL(tk);
    s += `<line x1="${lL}" y1="${gy.toFixed(1)}" x2="${lL + lW}" y2="${gy.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
    s += `<line x1="${gx.toFixed(1)}" y1="${mT}" x2="${gx.toFixed(1)}" y2="${mT + pH}" stroke="#f1f5f9" stroke-width="1"/>`;
    s += `<text x="${gx.toFixed(1)}" y="${mT + pH + 15}" text-anchor="middle" font-size="9.5" fill="#475569">${escXml(fmtTick(tk))}</text>`;
    s += `<text x="${lL - 6}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${escXml(fmtTick(tk))}</text>`;
  }

  // 45-degree reference line
  s += `<line x1="${sxL(qLo).toFixed(1)}" y1="${syL(qLo).toFixed(1)}" x2="${sxL(qHi).toFixed(1)}" y2="${syL(qHi).toFixed(1)}" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.2"/>`;
  s += `<rect x="${lL}" y="${mT}" width="${lW}" height="${pH}" fill="none" stroke="#94a3b8" stroke-width="1"/>`;

  const qqStep = n > 600 ? Math.ceil(n / 600) : 1;
  for (let i = 0; i < n; i += qqStep) {
    const p = (i + 0.5) / n;
    const theo = normalQuantile(p);
    if (Number.isFinite(theo)) {
      s += `<circle cx="${sxL(theo).toFixed(1)}" cy="${syL(std[i]).toFixed(1)}" r="2.2" fill="#1d4ed8" opacity="0.65"/>`;
    }
  }
  s += `<text x="${lL + lW / 2}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#475569">Theoretical Quantiles</text>`;
  s += `<text x="14" y="${mT + pH / 2}" text-anchor="middle" font-size="10" fill="#475569" transform="rotate(-90 14 ${mT + pH / 2})">Sample Quantiles</text>`;

  // --- RIGHT PANEL: Standardized Residual Histogram + Normal Density ---
  const rL = 330;
  const rW = 228;
  const nBins = Math.max(8, Math.min(22, Math.round(Math.sqrt(n))));
  const hLo = Math.min(-3.2, std[0]);
  const hHi = Math.max(3.2, std[n - 1]);
  const binW = (hHi - hLo) / nBins;
  const counts = new Array(nBins).fill(0);
  for (const v of std) {
    const idx = Math.min(nBins - 1, Math.max(0, Math.floor((v - hLo) / binW)));
    counts[idx]++;
  }
  const densities = counts.map((c) => c / (n * binW));
  const maxDens = Math.max(0.42, ...densities) * 1.12;

  const hTicks = niceTicks(hLo, hHi, 5);
  const dTicks = niceTicks(0, maxDens, 4);
  const sxR = (v) => rL + ((v - hLo) / (hHi - hLo)) * rW;
  const syR = (v) => mT + pH - (v / dTicks[dTicks.length - 1]) * pH;

  s += `<text x="${rL + rW / 2}" y="20" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">Standardized Residual Density</text>`;

  for (const tk of dTicks) {
    const gy = syR(tk);
    s += `<line x1="${rL}" y1="${gy.toFixed(1)}" x2="${rL + rW}" y2="${gy.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
    s += `<text x="${rL - 6}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${tk.toFixed(2)}</text>`;
  }
  for (const tk of hTicks) {
    const gx = sxR(tk);
    if (gx >= rL && gx <= rL + rW) {
      s += `<text x="${gx.toFixed(1)}" y="${mT + pH + 15}" text-anchor="middle" font-size="9.5" fill="#475569">${escXml(fmtTick(tk))}</text>`;
    }
  }

  for (let b = 0; b < nBins; b++) {
    const x0 = sxR(hLo + b * binW);
    const x1 = sxR(hLo + (b + 1) * binW);
    const yTop = syR(densities[b]);
    const barH = Math.max(0, mT + pH - yTop);
    s += `<rect x="${x0.toFixed(1)}" y="${yTop.toFixed(1)}" width="${Math.max(1, x1 - x0 - 1).toFixed(1)}" height="${barH.toFixed(1)}" fill="#93c5fd" stroke="#2563eb" stroke-width="0.7" opacity="0.8"/>`;
  }

  // Normal PDF curve overlay
  const curvePts = [];
  for (let k = 0; k <= 60; k++) {
    const xv = hLo + (k / 60) * (hHi - hLo);
    curvePts.push(`${sxR(xv).toFixed(1)},${syR(normalPDF(xv)).toFixed(1)}`);
  }
  s += `<polyline points="${curvePts.join(" ")}" fill="none" stroke="#dc2626" stroke-width="1.8"/>`;
  s += `<rect x="${rL}" y="${mT}" width="${rW}" height="${pH}" fill="none" stroke="#94a3b8" stroke-width="1"/>`;
  s += `<text x="${rL + rW / 2}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#475569">Standardized Residual (z)</text>`;

  s += `</svg>`;
  return s;
}
