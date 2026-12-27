/**
 * js/modules/regression/tsls2sls.js
 * Two-Stage Least Squares (2SLS) & Instrumental Variables Module for SAT
 *
 * Supports:
 *   - 2SLS, LIML, Fuller-k, Two-Step Efficient GMM (via ivCore.js)
 *   - Conventional, HC0-HC3, HAC Newey-West, Cluster-Robust VCE
 *   - User-selectable Inference: Small-sample (t & F; EViews/R ivreg) vs Asymptotic (z & Wald Chi2; STATA)
 *   - Optional Weighted 2SLS (W2SLS) and No-Intercept models
 *   - Complete IV Diagnostics, OLS Comparison, VCE Matrix, Residual Diagnostics, and SVG Plots
 */

import {
  fitIvModel,
  buildOrthonormalBasis
} from "./ivCore.js";
import {
  normalQuantile,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

/* ==========================================================================
 * 1. DATA EXTRACTION & VALIDATION HELPERS
 * ========================================================================== */

function isNumericVar(dataContext, varName) {
  const meta = dataContext.getVariableMeta(varName);
  return Boolean(meta && meta.dataType === "number");
}

function getSlotArray(slots, id) {
  const val = slots ? slots[id] : null;
  if (Array.isArray(val)) return val.filter((v) => typeof v === "string" && v.length > 0);
  if (typeof val === "string" && val.length > 0) return [val];
  return [];
}

function getSlotSingle(slots, id) {
  const val = slots ? slots[id] : null;
  if (typeof val === "string" && val.length > 0) return val;
  if (Array.isArray(val) && val.length > 0) return val[0];
  return null;
}

/**
 * Listwise extraction supporting numeric IV variables + optional numeric weight + optional string/numeric cluster.
 */
function extractListwiseIvData(dataContext, slots) {
  const dep = getSlotSingle(slots, "dependent");
  const endo = getSlotArray(slots, "endogenous");
  const inst = getSlotArray(slots, "instruments");
  const exo = getSlotArray(slots, "exogenous");
  const weightVar = getSlotSingle(slots, "weight");
  const clusterVar = getSlotSingle(slots, "cluster");

  const yCol = dataContext.getColumn(dep) || [];
  const nTotal = yCol.length;
  const endoCols = endo.map((v) => dataContext.getColumn(v) || []);
  const instCols = inst.map((v) => dataContext.getColumn(v) || []);
  const exoCols = exo.map((v) => dataContext.getColumn(v) || []);
  const wCol = weightVar ? (dataContext.getColumn(weightVar) || []) : null;
  const cCol = clusterVar ? (dataContext.getColumn(clusterVar) || []) : null;

  const y = [];
  const endogenous = [];
  const instruments = [];
  const exogenous = [];
  const weights = weightVar ? [] : null;
  const clusterIds = clusterVar ? [] : null;
  const usedIndices = [];

  let nonPositiveWeights = 0;

  for (let i = 0; i < nTotal; i++) {
    const yv = yCol[i];
    if (typeof yv !== "number" || !Number.isFinite(yv)) continue;

    let ok = true;
    const endoRow = new Array(endo.length);
    for (let j = 0; j < endo.length; j++) {
      const val = endoCols[j][i];
      if (typeof val !== "number" || !Number.isFinite(val)) { ok = false; break; }
      endoRow[j] = val;
    }
    if (!ok) continue;

    const instRow = new Array(inst.length);
    for (let j = 0; j < inst.length; j++) {
      const val = instCols[j][i];
      if (typeof val !== "number" || !Number.isFinite(val)) { ok = false; break; }
      instRow[j] = val;
    }
    if (!ok) continue;

    const exoRow = new Array(exo.length);
    for (let j = 0; j < exo.length; j++) {
      const val = exoCols[j][i];
      if (typeof val !== "number" || !Number.isFinite(val)) { ok = false; break; }
      exoRow[j] = val;
    }
    if (!ok) continue;

    if (wCol) {
      const wv = wCol[i];
      if (typeof wv !== "number" || !Number.isFinite(wv)) continue;
      if (wv <= 0) {
        nonPositiveWeights++;
        continue;
      }
      weights.push(wv);
    }

    if (cCol) {
      const cv = cCol[i];
      if (cv === null || cv === undefined || cv === "") {
        if (wCol) weights.pop();
        continue;
      }
      const formattedCluster = dataContext.formatValueLabel
        ? dataContext.formatValueLabel(clusterVar, cv)
        : String(cv);
      clusterIds.push(formattedCluster);
    }

    y.push(yv);
    endogenous.push(endoRow);
    instruments.push(instRow);
    exogenous.push(exoRow);
    usedIndices.push(i);
  }

  return {
    y,
    endogenous,
    instruments,
    exogenous,
    weights,
    clusterIds,
    usedIndices,
    nUsed: y.length,
    nExcluded: nTotal - y.length,
    nonPositiveWeights,
    names: {
      dependent: dep,
      endogenous: endo,
      instruments: inst,
      exogenous: exo,
      weight: weightVar,
      cluster: clusterVar
    }
  };
}

/* ==========================================================================
 * 2. RESIDUAL DIAGNOSTICS (Normality & IV Serial Correlation)
 * ========================================================================== */

function computeNormalityTests(residuals) {
  const n = residuals.length;
  if (n < 4) return null;

  let mean = 0;
  for (let i = 0; i < n; i++) mean += residuals[i];
  mean /= n;

  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = residuals[i] - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;

  const sd = Math.sqrt(m2);
  const skew = sd > 0 ? m3 / (sd * sd * sd) : 0;
  const kurt = m2 > 0 ? m4 / (m2 * m2) : 3;
  const excessKurt = kurt - 3;

  // Jarque-Bera (EViews / STATA standard)
  const jbStat = (n / 6) * (skew * skew + (excessKurt * excessKurt) / 4);
  const jbP = chiSquarePValue(jbStat, 2);

  // D'Agostino-Pearson Omnibus K2 (requires n >= 8)
  let dpStat = NaN;
  let dpP = NaN;
  if (n >= 8) {
    // D'Agostino (1970) skewness normal transform Z1
    const yS = skew * Math.sqrt(((n + 1) * (n + 3)) / (6 * (n - 2)));
    const beta2 = (3 * (n * n + 27 * n - 70) * (n + 1) * (n + 3)) /
      ((n - 2) * (n + 5) * (n + 7) * (n + 9));
    const w2 = -1 + Math.sqrt(2 * (beta2 - 1));
    const delta = 1 / Math.sqrt(Math.log(Math.sqrt(w2)));
    const alpha = Math.sqrt(2 / (w2 - 1));
    const z1 = delta * Math.log(yS / alpha + Math.sqrt((yS / alpha) * (yS / alpha) + 1));

    // Anscombe-Glynn (1983) kurtosis normal transform Z2
    const meanB2 = (3 * (n - 1)) / (n + 1);
    const varB2 = (24 * n * (n - 2) * (n - 3)) / ((n + 1) * (n + 1) * (n + 3) * (n + 5));
    const xK = (kurt - meanB2) / Math.sqrt(varB2);
    const sqrtBeta1K = (6 * (n * n - 5 * n + 2)) / ((n + 7) * (n + 9)) *
      Math.sqrt((6 * (n + 3) * (n + 5)) / (n * (n - 2) * (n - 3)));
    const A = 6 + (8 / sqrtBeta1K) * (2 / sqrtBeta1K + Math.sqrt(1 + 4 / (sqrtBeta1K * sqrtBeta1K)));
    const inner = (1 - 2 / A) / (1 + xK * Math.sqrt(2 / (A - 4)));
    const z2 = inner > 0
      ? ((1 - 2 / (9 * A)) - Math.cbrt(inner)) / Math.sqrt(2 / (9 * A))
      : NaN;

    if (Number.isFinite(z1) && Number.isFinite(z2)) {
      dpStat = z1 * z1 + z2 * z2;
      dpP = chiSquarePValue(dpStat, 2);
    }
  }

  return {
    skew,
    kurt,
    jbStat,
    jbP,
    dpStat,
    dpP
  };
}

/**
 * Durbin-Watson & Godfrey (1994) IV Serial Correlation LM Test (auxiliary regression of u on [P_Z X, lagged u]).
 */
function computeIvAutocorrelationTests(residuals, data, includeIntercept, lagOrder) {
  const n = residuals.length;
  const p = Math.max(1, Math.min(Math.floor(lagOrder || 2), Math.floor(n / 3)));

  // Durbin-Watson d
  let numDW = 0;
  let denDW = 0;
  for (let i = 0; i < n; i++) {
    denDW += residuals[i] * residuals[i];
    if (i > 0) {
      const diff = residuals[i] - residuals[i - 1];
      numDW += diff * diff;
    }
  }
  const dwStat = denDW > 0 ? numDW / denDW : NaN;

  // Build X and Z (weighted if weights present)
  const sqrtW = data.weights ? data.weights.map((w) => Math.sqrt(w)) : null;
  const Xw = new Array(n);
  const Zw = new Array(n);
  for (let i = 0; i < n; i++) {
    const sw = sqrtW ? sqrtW[i] : 1;
    const xRow = includeIntercept ? [sw] : [];
    const zRow = includeIntercept ? [sw] : [];
    for (let j = 0; j < data.endogenous[i].length; j++) xRow.push(sw * data.endogenous[i][j]);
    for (let j = 0; j < data.exogenous[i].length; j++) {
      const val = sw * data.exogenous[i][j];
      xRow.push(val);
      zRow.push(val);
    }
    for (let j = 0; j < data.instruments[i].length; j++) zRow.push(sw * data.instruments[i][j]);
    Xw[i] = xRow;
    Zw[i] = zRow;
  }

  // Project X onto Z: Xhat = QZ * (QZ' * X)
  const zBasis = buildOrthonormalBasis(Zw);
  const QZ = zBasis.Q;
  const rZ = QZ.length > 0 ? QZ[0].length : 0;
  const kX = Xw[0].length;

  const QtX = new Array(rZ);
  for (let r = 0; r < rZ; r++) {
    QtX[r] = new Array(kX).fill(0);
    for (let i = 0; i < n; i++) {
      const q = QZ[i][r];
      for (let c = 0; c < kX; c++) QtX[r][c] += q * Xw[i][c];
    }
  }

  // Auxiliary matrix: [Xhat, u_{t-1}, ..., u_{t-p}] (zero-padded initial lags per Godfrey 1994)
  const Waux = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Array(kX + p);
    for (let c = 0; c < kX; c++) {
      let s = 0;
      for (let r = 0; r < rZ; r++) s += QZ[i][r] * QtX[r][c];
      row[c] = s;
    }
    for (let l = 1; l <= p; l++) {
      row[kX + l - 1] = i >= l ? residuals[i - l] : 0;
    }
    Waux[i] = row;
  }

  // Auxiliary regression of residuals on Waux via orthonormal basis
  const auxBasis = buildOrthonormalBasis(Waux);
  const Qaux = auxBasis.Q;
  const rAux = auxBasis.rank;
  const Qtu = new Array(rAux).fill(0);
  for (let r = 0; r < rAux; r++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += Qaux[i][r] * residuals[i];
    Qtu[r] = s;
  }

  let essAux = 0;
  for (let r = 0; r < rAux; r++) essAux += Qtu[r] * Qtu[r];

  // Uncentered R2 (residuals sum to 0 when intercept included, and Godfrey LM uses u' P_W u / u' u)
  const r2Aux = denDW > 0 ? Math.min(1, Math.max(0, essAux / denDW)) : 0;
  const lmStat = n * r2Aux;
  const lmP = chiSquarePValue(lmStat, p);

  const df2 = n - rAux;
  const fStat = (df2 > 0 && r2Aux < 1) ? (r2Aux / p) / ((1 - r2Aux) / df2) : NaN;
  const fP = (Number.isFinite(fStat) && df2 > 0) ? fPValue(fStat, p, df2) : NaN;

  return {
    dwStat,
    lag: p,
    lmStat,
    lmP,
    fStat,
    fDf1: p,
    fDf2: df2,
    fP
  };
}

/* ==========================================================================
 * 3. CLEAN APA SVG PLOT BUILDERS
 * ========================================================================== */

function escapeXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function niceTicks(minVal, maxVal, count = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
  if (minVal === maxVal) {
    const pad = Math.abs(minVal) > 0 ? Math.abs(minVal) * 0.2 : 1;
    minVal -= pad;
    maxVal += pad;
  }
  const range = maxVal - minVal;
  const roughStep = range / Math.max(2, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let step;
  if (norm <= 1.5) step = 1 * mag;
  else if (norm <= 3) step = 2 * mag;
  else if (norm <= 7) step = 5 * mag;
  else step = 10 * mag;

  const start = Math.floor(minVal / step) * step;
  const end = Math.ceil(maxVal / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 0.5; v += step) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(6)));
    if (ticks.length > 15) break;
  }
  return ticks;
}

function fmtTick(v) {
  if (Math.abs(v) >= 10000 || (Math.abs(v) > 0 && Math.abs(v) < 0.001)) {
    return v.toExponential(1);
  }
  return Number(v.toFixed(2)).toString();
}

function buildScatterSvg({ x, y, xLabel, yLabel, title, diagLine = false, zeroHLine = false }) {
  const W = 560;
  const H = 310;
  const padL = 62;
  const padR = 24;
  const padT = 30;
  const padB = 48;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  let xMin = Math.min(...x);
  let xMax = Math.max(...x);
  let yMin = Math.min(...y);
  let yMax = Math.max(...y);

  if (diagLine) {
    const gMin = Math.min(xMin, yMin);
    const gMax = Math.max(xMax, yMax);
    xMin = yMin = gMin;
    xMax = yMax = gMax;
  }
  if (zeroHLine) {
    yMin = Math.min(yMin, 0);
    yMax = Math.max(yMax, 0);
  }

  const xTicks = niceTicks(xMin, xMax, 5);
  const yTicks = niceTicks(yMin, yMax, 5);
  const xLo = xTicks[0];
  const xHi = xTicks[xTicks.length - 1];
  const yLo = yTicks[0];
  const yHi = yTicks[yTicks.length - 1];

  const sx = (v) => padL + ((v - xLo) / (xHi - xLo || 1)) * plotW;
  const sy = (v) => padT + plotH - ((v - yLo) / (yHi - yLo || 1)) * plotH;

  let parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; background:#ffffff;">`);
  parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);
  parts.push(`<text x="${W / 2}" y="19" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">${escapeXml(title)}</text>`);

  // Gridlines & ticks
  for (const t of xTicks) {
    const px = sx(t);
    parts.push(`<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + plotH}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${px.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10" fill="#475569">${fmtTick(t)}</text>`);
  }
  for (const t of yTicks) {
    const py = sy(t);
    parts.push(`<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${fmtTick(t)}</text>`);
  }

  // Reference lines
  if (diagLine) {
    parts.push(`<line x1="${sx(xLo).toFixed(1)}" y1="${sy(yLo).toFixed(1)}" x2="${sx(xHi).toFixed(1)}" y2="${sy(yHi).toFixed(1)}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,4"/>`);
  }
  if (zeroHLine && yLo <= 0 && yHi >= 0) {
    const py0 = sy(0);
    parts.push(`<line x1="${padL}" y1="${py0.toFixed(1)}" x2="${padL + plotW}" y2="${py0.toFixed(1)}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="5,4"/>`);
  }

  // Axes border
  parts.push(`<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="#64748b" stroke-width="1.2"/>`);

  // Points
  for (let i = 0; i < x.length; i++) {
    const px = sx(x[i]);
    const py = sy(y[i]);
    if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
    parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.2" fill="#2563eb" fill-opacity="0.72" stroke="#1e3a8a" stroke-width="0.7"/>`);
  }

  // Axis labels
  parts.push(`<text x="${padL + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escapeXml(xLabel)}</text>`);
  parts.push(`<text x="16" y="${padT + plotH / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b" transform="rotate(-90 16,${padT + plotH / 2})">${escapeXml(yLabel)}</text>`);
  parts.push(`</svg>`);

  return parts.join("");
}

function buildNormalQQSvg(residuals) {
  const n = residuals.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += residuals[i];
  mean /= n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (residuals[i] - mean) * (residuals[i] - mean);
  const sd = Math.sqrt(ss / Math.max(1, n - 1)) || 1;

  const sorted = residuals.map((v) => (v - mean) / sd).sort((a, b) => a - b);
  const theo = new Array(n);
  for (let i = 0; i < n; i++) {
    const p = (i + 0.5) / n;
    theo[i] = normalQuantile(p);
  }

  return buildScatterSvg({
    x: theo,
    y: sorted,
    xLabel: "Theoretical Normal Quantiles",
    yLabel: "Standardized IV Residuals",
    title: "Normal Q-Q Plot of Structural Residuals",
    diagLine: true
  });
}

function buildCoefComparisonSvg(ivCoefs, olsCoefs, estLabel, ciLevel) {
  // Exclude intercept so slopes share comparable visual scale
  const ivSlopes = ivCoefs.filter((c) => c.term !== "(Intercept)");
  const olsMap = new Map(olsCoefs.map((c) => [c.term, c]));
  const items = ivSlopes.map((iv) => ({
    term: iv.term,
    iv,
    ols: olsMap.get(iv.term)
  })).filter((item) => item.ols);

  if (items.length === 0) return null;

  const rowH = 38;
  const padL = 135;
  const padR = 28;
  const padT = 46;
  const padB = 42;
  const W = 560;
  const H = Math.max(190, padT + padB + items.length * rowH);
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  let minV = 0;
  let maxV = 0;
  for (const it of items) {
    const vals = [it.iv.ciLow, it.iv.ciHigh, it.iv.b, it.ols.ciLow, it.ols.ciHigh, it.ols.b];
    for (const v of vals) {
      if (Number.isFinite(v)) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
  }
  const xTicks = niceTicks(minV, maxV, 5);
  const xLo = xTicks[0];
  const xHi = xTicks[xTicks.length - 1];
  const sx = (v) => padL + ((v - xLo) / (xHi - xLo || 1)) * plotW;

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; background:#ffffff;">`);
  parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);
  parts.push(`<text x="${W / 2}" y="18" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">OLS vs. ${escapeXml(estLabel)} Slope Estimates (${ciLevel}% CI)</text>`);

  // Legend
  parts.push(`<circle cx="${padL + 10}" cy="33" r="4" fill="#2563eb"/>`);
  parts.push(`<text x="${padL + 19}" y="36.5" font-size="10.5" fill="#1e293b">${escapeXml(estLabel)}</text>`);
  parts.push(`<circle cx="${padL + 115}" cy="33" r="4" fill="#f97316"/>`);
  parts.push(`<text x="${padL + 124}" y="36.5" font-size="10.5" fill="#1e293b">OLS Baseline</text>`);

  // Grid & ticks
  for (const t of xTicks) {
    const px = sx(t);
    parts.push(`<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + plotH}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${px.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10" fill="#475569">${fmtTick(t)}</text>`);
  }

  // Zero vertical line
  if (xLo <= 0 && xHi >= 0) {
    const px0 = sx(0);
    parts.push(`<line x1="${px0.toFixed(1)}" y1="${padT}" x2="${px0.toFixed(1)}" y2="${padT + plotH}" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4,3"/>`);
  }

  // Rows
  items.forEach((it, idx) => {
    const cy = padT + (idx + 0.5) * rowH;
    const label = it.term.length > 18 ? it.term.slice(0, 17) + "…" : it.term;
    parts.push(`<text x="${padL - 8}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" font-weight="500" fill="#1e293b">${escapeXml(label)}</text>`);

    // IV line + dot (upper offset)
    const yIv = cy - 6;
    if (Number.isFinite(it.iv.ciLow) && Number.isFinite(it.iv.ciHigh)) {
      parts.push(`<line x1="${sx(it.iv.ciLow).toFixed(1)}" y1="${yIv.toFixed(1)}" x2="${sx(it.iv.ciHigh).toFixed(1)}" y2="${yIv.toFixed(1)}" stroke="#2563eb" stroke-width="2"/>`);
    }
    if (Number.isFinite(it.iv.b)) {
      parts.push(`<circle cx="${sx(it.iv.b).toFixed(1)}" cy="${yIv.toFixed(1)}" r="4" fill="#2563eb"/>`);
    }

    // OLS line + dot (lower offset)
    const yOls = cy + 6;
    if (Number.isFinite(it.ols.ciLow) && Number.isFinite(it.ols.ciHigh)) {
      parts.push(`<line x1="${sx(it.ols.ciLow).toFixed(1)}" y1="${yOls.toFixed(1)}" x2="${sx(it.ols.ciHigh).toFixed(1)}" y2="${yOls.toFixed(1)}" stroke="#f97316" stroke-width="2"/>`);
    }
    if (Number.isFinite(it.ols.b)) {
      parts.push(`<circle cx="${sx(it.ols.b).toFixed(1)}" cy="${yOls.toFixed(1)}" r="4" fill="#f97316"/>`);
    }
  });

  parts.push(`<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="#64748b" stroke-width="1.2"/>`);
  parts.push(`<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Estimated Coefficient (B)</text>`);
  parts.push(`</svg>`);

  return parts.join("");
}

/* ==========================================================================
 * 4. LABEL FORMATTERS
 * ========================================================================== */

const ESTIMATOR_LABELS = {
  "2sls": "2SLS",
  "liml": "LIML",
  "fuller": "Fuller-k",
  "gmm": "Two-Step GMM"
};

const VCE_LABELS = {
  "conventional": "Conventional (Homoskedastic)",
  "hc0": "Robust HC0 (White)",
  "hc1": "Robust HC1 (Small-sample df)",
  "hc2": "Robust HC2 (Leverage-adjusted)",
  "hc3": "Robust HC3 (MacKinnon-White)",
  "hac": "HAC Newey-West (Bartlett)",
  "cluster": "Cluster-Robust (One-way)"
};

function formatDfPair(df1, df2) {
  if (df2 !== null && df2 !== undefined && Number.isFinite(df2)) {
    return `${df1}, ${df2}`;
  }
  return Number.isFinite(df1) ? `${df1}` : "—";
}

/* ==========================================================================
 * 5. SAT MODULE DEFINITION
 * ========================================================================== */

export default {
  meta: {
    id: "tsls-2sls",
    name: "Two-Stage Least Squares (2SLS / IV)",
    category: "regression",
    engine: "js-sync",
    requiresData: true,
    version: "1.0.0",
    customPanel: false
  },

  slots: [
    {
      id: "dependent",
      label: "Dependent Variable (Y)",
      multiple: false,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale"]
    },
    {
      id: "endogenous",
      label: "Endogenous Regressors (X)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal", "nominal"]
    },
    {
      id: "instruments",
      label: "Excluded Instruments (Z)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal", "nominal"]
    },
    {
      id: "exogenous",
      label: "Included Exogenous (Controls)",
      multiple: true,
      required: false,
      minItems: 0,
      allowedMeasures: ["scale", "ordinal", "nominal"]
    },
    {
      id: "weight",
      label: "Weight Variable (Optional)",
      multiple: false,
      required: false,
      minItems: 0,
      allowedMeasures: ["scale"]
    },
    {
      id: "cluster",
      label: "Cluster Variable (Optional)",
      multiple: false,
      required: false,
      minItems: 0,
      allowedMeasures: ["nominal", "ordinal", "scale"]
    }
  ],

  options: [
    {
      group: "Estimation",
      collapsed: false,
      items: [
        {
          id: "estimator",
          type: "select",
          label: "IV Estimator",
          default: "2sls",
          choices: [
            { value: "2sls", label: "2SLS (Two-Stage Least Squares)" },
            { value: "liml", label: "LIML (Limited Information ML)" },
            { value: "fuller", label: "Fuller-k (Modified LIML)" },
            { value: "gmm", label: "Two-Step Efficient GMM (IV-GMM)" }
          ]
        },
        {
          id: "fullerAlpha",
          type: "number",
          label: "Fuller alpha (used when Fuller-k selected)",
          default: 1,
          min: 0.1,
          max: 100,
          step: 0.5
        },
        {
          id: "includeIntercept",
          type: "checkbox",
          label: "Include intercept (constant)",
          default: true
        },
        {
          id: "vceType",
          type: "select",
          label: "Standard Errors (VCE)",
          default: "conventional",
          choices: [
            { value: "conventional", label: "Conventional (Homoskedastic)" },
            { value: "hc0", label: "Robust HC0 (White)" },
            { value: "hc1", label: "Robust HC1 (STATA / df)" },
            { value: "hc2", label: "Robust HC2 (Leverage)" },
            { value: "hc3", label: "Robust HC3 (MacKinnon-White)" },
            { value: "hac", label: "HAC Newey-West (Bartlett)" },
            { value: "cluster", label: "Cluster-Robust (One-way)" }
          ]
        },
        {
          id: "hacLag",
          type: "number",
          label: "HAC Bartlett lag (0 = Auto)",
          default: 0,
          min: 0,
          max: 50,
          step: 1
        },
        {
          id: "inferenceMode",
          type: "select",
          label: "Inference / Degrees of Freedom",
          default: "small",
          choices: [
            { value: "small", label: "Small-sample (t & F, df = n - k; EViews / R)" },
            { value: "asymptotic", label: "Asymptotic (z & Wald Chi²; STATA default)" }
          ]
        }
      ]
    },
    {
      group: "Statistics & Diagnostics",
      collapsed: false,
      items: [
        {
          id: "showCI",
          type: "checkbox",
          label: "Confidence intervals",
          default: true
        },
        {
          id: "ciLevel",
          type: "number",
          label: "Interval (%)",
          default: 95,
          min: 50,
          max: 99.9,
          step: 1,
          dependsOn: "showCI"
        },
        {
          id: "showIvDiagnostics",
          type: "checkbox",
          label: "IV diagnostics summary (Weak IV, Endogeneity, Overid)",
          default: true
        },
        {
          id: "showFirstStage",
          type: "checkbox",
          label: "Full first-stage regression tables",
          default: false
        },
        {
          id: "showExtendedFirstStage",
          type: "checkbox",
          label: "Extended weak-IV diagnostics (Shea R², Cragg-Donald, Stock-Yogo, Anderson LM)",
          default: false
        },
        {
          id: "showOlsComparison",
          type: "checkbox",
          label: "OLS vs. IV comparison table",
          default: false
        },
        {
          id: "showVceMatrix",
          type: "checkbox",
          label: "Variance-covariance matrix of estimators (e(V))",
          default: false
        }
      ]
    },
    {
      group: "Residual Diagnostics",
      collapsed: true,
      items: [
        {
          id: "showHeteroDiag",
          type: "checkbox",
          label: "IV heteroskedasticity (Pagan-Hall tests)",
          default: false
        },
        {
          id: "showNormalityDiag",
          type: "checkbox",
          label: "Residual normality (Jarque-Bera & D'Agostino-Pearson)",
          default: false
        },
        {
          id: "showAutocorrDiag",
          type: "checkbox",
          label: "Residual autocorrelation (Durbin-Watson & Godfrey IV LM)",
          default: false
        },
        {
          id: "bgLag",
          type: "number",
          label: "Autocorrelation LM lag order",
          default: 2,
          min: 1,
          max: 12,
          step: 1,
          dependsOn: "showAutocorrDiag"
        }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        {
          id: "plotActualVsFitted",
          type: "checkbox",
          label: "Actual vs. Fitted plot",
          default: false
        },
        {
          id: "plotResidVsFitted",
          type: "checkbox",
          label: "Residuals vs. Fitted plot",
          default: false
        },
        {
          id: "plotQQ",
          type: "checkbox",
          label: "Normal Q-Q plot of residuals",
          default: false
        },
        {
          id: "plotCoefCompare",
          type: "checkbox",
          label: "OLS vs. IV coefficient comparison plot",
          default: false
        }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const slots = config.slots || {};
    const opts = config.options || {};

    const dep = getSlotSingle(slots, "dependent");
    const endo = getSlotArray(slots, "endogenous");
    const inst = getSlotArray(slots, "instruments");
    const exo = getSlotArray(slots, "exogenous");
    const weightVar = getSlotSingle(slots, "weight");
    const clusterVar = getSlotSingle(slots, "cluster");

    if (!dep) errors.push("Please assign a Dependent Variable (Y).");
    if (endo.length < 1) errors.push("Please assign at least one Endogenous Regressor (X).");
    if (inst.length < 1) errors.push("Please assign at least one Excluded Instrument (Z).");

    if (errors.length > 0) return { valid: false, errors, warnings };

    // Verify all variables exist and check numeric dataType
    const numericVars = [dep, ...endo, ...inst, ...exo];
    if (weightVar) numericVars.push(weightVar);

    for (const v of numericVars) {
      const meta = dataContext.getVariableMeta(v);
      if (!meta) {
        errors.push(`Variable "${v}" was not found in the active dataset.`);
      } else if (meta.dataType !== "number") {
        errors.push(`Variable "${v}" must be numeric (currently ${meta.dataType}).`);
      }
    }
    if (clusterVar && !dataContext.getVariableMeta(clusterVar)) {
      errors.push(`Cluster variable "${clusterVar}" was not found in the active dataset.`);
    }

    // Overlap checks
    const endoSet = new Set(endo);
    const instSet = new Set(inst);
    const exoSet = new Set(exo);

    if (endoSet.has(dep) || instSet.has(dep) || exoSet.has(dep)) {
      errors.push(`Dependent variable "${dep}" cannot also appear in Endogenous, Instruments, or Exogenous slots.`);
    }
    for (const v of endo) {
      if (instSet.has(v)) errors.push(`Variable "${v}" cannot be both an Endogenous Regressor and an Excluded Instrument.`);
      if (exoSet.has(v)) errors.push(`Variable "${v}" cannot be both Endogenous and Included Exogenous.`);
    }
    for (const v of exo) {
      if (instSet.has(v)) errors.push(`Variable "${v}" is already an Included Exogenous control and should not be duplicated in Excluded Instruments.`);
    }

    // Order condition
    if (inst.length < endo.length) {
      errors.push(
        `Order condition violated: Excluded Instruments (q = ${inst.length}) must be greater than or equal to Endogenous Regressors (m = ${endo.length}).`
      );
    }

    // VCE & Cluster consistency
    if (opts.vceType === "cluster" && !clusterVar) {
      errors.push("Cluster-Robust VCE requires assigning a variable to the Cluster Variable slot.");
    }
    if (clusterVar && opts.vceType !== "cluster") {
      warnings.push("A Cluster Variable is assigned, but Standard Errors (VCE) is not set to Cluster-Robust. The cluster variable will be ignored.");
    }

    if (opts.estimator === "fuller" && !(Number(opts.fullerAlpha) > 0)) {
      errors.push("Fuller alpha must be a positive number.");
    }

    if (errors.length > 0) return { valid: false, errors, warnings };

    // Sample size & weight check
    const extracted = extractListwiseIvData(dataContext, slots);
    const includeIntercept = opts.includeIntercept !== false;
    const minNeeded = (includeIntercept ? 1 : 0) + exo.length + inst.length + 1;

    if (extracted.nUsed < minNeeded) {
      errors.push(
        `Insufficient valid complete observations (N = ${extracted.nUsed}). At least ${minNeeded} complete cases are required for the current instrument specification.`
      );
    }
    if (extracted.nonPositiveWeights > 0) {
      warnings.push(`${extracted.nonPositiveWeights} observation(s) with non-positive weights (<= 0) will be excluded.`);
    }
    if (opts.vceType === "cluster" && extracted.clusterIds) {
      const nClusters = new Set(extracted.clusterIds).size;
      if (nClusters < 2) {
        errors.push(`Cluster-Robust VCE requires at least 2 distinct clusters (found ${nClusters}).`);
      } else if (nClusters < 10) {
        warnings.push(`Only ${nClusters} clusters detected; cluster-robust asymptotic approximations may be unreliable with few clusters.`);
      }
    }
    if (opts.estimator === "gmm" && opts.vceType === "conventional") {
      warnings.push("Two-Step Efficient GMM uses heteroskedasticity-robust (White HC0) optimal moment weighting when VCE is set to Conventional.");
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config, runtime) {
    const slots = config.slots || {};
    const opts = config.options || {};

    if (runtime && runtime.reportProgress) {
      runtime.reportProgress("Preparing IV design matrices and executing estimation...");
    }

    const extracted = extractListwiseIvData(dataContext, slots);
    const smallSample = (opts.inferenceMode || "small") === "small";
    const ciLevel = Number.isFinite(Number(opts.ciLevel)) ? Number(opts.ciLevel) : 95;
    const estimator = opts.estimator || "2sls";

    const res = fitIvModel(
      {
        y: extracted.y,
        endogenous: extracted.endogenous,
        instruments: extracted.instruments,
        exogenous: extracted.exogenous,
        weights: extracted.weights,
        clusterIds: extracted.clusterIds,
        names: extracted.names
      },
      {
        estimator,
        fullerAlpha: Number(opts.fullerAlpha) || 1,
        includeIntercept: opts.includeIntercept !== false,
        vceType: opts.vceType || "conventional",
        hacLag: Number(opts.hacLag) || 0,
        smallSample,
        ciLevel
      }
    );

    const estLabel = ESTIMATOR_LABELS[res.meta.estimator] || "2SLS";
    const vceLabel = VCE_LABELS[res.meta.vceType] || res.meta.vceType;
    const statLabel = smallSample ? "t" : "z";
    const blocks = [];

    // Collinearity notices if any columns dropped
    if (res.meta.droppedRegressors.length > 0) {
      blocks.push({
        id: "notice_dropped_x",
        type: "notice",
        level: "warning",
        message: `Collinear regressor(s) omitted due to rank deficiency: ${res.meta.droppedRegressors.join(", ")}.`
      });
    }
    if (res.meta.droppedInstruments.length > 0) {
      blocks.push({
        id: "notice_dropped_z",
        type: "notice",
        level: "warning",
        message: `Collinear instrument(s) omitted due to rank deficiency: ${res.meta.droppedInstruments.join(", ")}.`
      });
    }

    // ------------------------------------------------------------------
    // 1. Model Summary & Fit Statistics
    // ------------------------------------------------------------------
    const summaryRows = [
      { metric: "Dependent Variable", value: extracted.names.dependent },
      { metric: "Estimator", value: res.meta.estimator === "fuller" ? `Fuller-k (alpha = ${res.meta.fullerAlpha})` : estLabel },
      { metric: "Standard Errors (VCE)", value: res.meta.vceType === "hac" ? `${vceLabel}, lag = ${res.meta.hacLagUsed}` : (res.meta.vceType === "cluster" ? `${vceLabel} (${res.meta.nClusters} clusters)` : vceLabel) },
      { metric: "Inference Mode", value: smallSample ? `Small-sample (t & F, df = ${res.meta.dfResid})` : "Asymptotic (z & Wald Chi²)" },
      { metric: "Observations (N)", value: String(res.meta.n) },
      { metric: "Instrument Rank (L)", value: String(res.meta.instrumentRank) },
      { metric: "Overidentifying df (L - k)", value: `${res.meta.dfOverid} (${res.meta.dfOverid === 0 ? "Exactly Identified" : "Overidentified"})` },
      { metric: "R²", value: Number.isFinite(res.fit.r2) ? res.fit.r2.toFixed(4) : "—" },
      { metric: "Adjusted R²", value: Number.isFinite(res.fit.adjR2) ? res.fit.adjR2.toFixed(4) : "—" },
      { metric: "Root MSE", value: Number.isFinite(res.fit.rootMSE) ? res.fit.rootMSE.toFixed(4) : "—" },
      {
        metric: smallSample
          ? `Model Wald F(${res.modelTest.df1}, ${res.modelTest.df2})`
          : `Model Wald Chi²(${res.modelTest.df1})`,
        value: Number.isFinite(res.modelTest.stat)
          ? `${res.modelTest.stat.toFixed(4)} (p ${res.modelTest.p < 0.001 ? "< .001" : "= " + res.modelTest.p.toFixed(3)})`
          : "—"
      }
    ];

    if (res.meta.kappaLiml !== null) {
      summaryRows.push({
        metric: res.meta.estimator === "fuller" ? "LIML kappa / Fuller kappa" : "LIML kappa (min eigenvalue)",
        value: res.meta.estimator === "fuller"
          ? `${res.meta.kappaLiml.toFixed(6)} / ${res.meta.kappaUsed.toFixed(6)}`
          : res.meta.kappaLiml.toFixed(6)
      });
    }

    const summaryFootnotes = [
      `Endogenous: ${extracted.names.endogenous.join(", ")}.`,
      `Excluded instruments: ${extracted.names.instruments.join(", ")}.`
    ];
    if (extracted.names.exogenous.length > 0) {
      summaryFootnotes.push(`Included exogenous: ${extracted.names.exogenous.join(", ")}.`);
    }
    if (extracted.names.weight) {
      summaryFootnotes.push(`Weighted estimation using variable: ${extracted.names.weight}.`);
    }
    if (Number.isFinite(res.fit.r2) && res.fit.r2 < 0) {
      summaryFootnotes.push("Note. Negative R² can occur in IV estimation because structural residuals are not orthogonal to fitted values.");
    }

    blocks.push({
      id: "tbl_iv_summary",
      type: "table",
      title: `Model Summary (${estLabel})`,
      columns: [
        { key: "metric", label: "Statistic", align: "left", format: "text" },
        { key: "value", label: "Value", align: "right", format: "text" }
      ],
      rows: summaryRows,
      footnotes: summaryFootnotes
    });

    // ------------------------------------------------------------------
    // 2. Second-Stage Structural Parameter Estimates
    // ------------------------------------------------------------------
    const coefCols = [
      { key: "term", label: "Variable", align: "left", format: "text" },
      { key: "role", label: "Role", align: "left", format: "text" },
      { key: "b", label: "B", align: "right", format: "number", decimals: 4 },
      { key: "se", label: "SE", align: "right", format: "number", decimals: 4 },
      { key: "stat", label: statLabel, align: "right", format: "number", decimals: 3 },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    ];
    if (opts.showCI !== false) {
      coefCols.push(
        { key: "ciLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 4 }
      );
    }

    blocks.push({
      id: "tbl_iv_coefficients",
      type: "table",
      title: `Second-Stage Parameter Estimates (${estLabel} — Dependent: ${extracted.names.dependent})`,
      columns: coefCols,
      rows: res.coefficients,
      footnotes: [
        `Standard errors: ${vceLabel}. Inference: ${smallSample ? `Student's t (df = ${res.meta.dfResid})` : "Standard Normal z"}.`,
        "Structural residuals u = Y - X * B_IV are used for variance-covariance estimation."
      ]
    });

    // ------------------------------------------------------------------
    // 3. IV Diagnostics Summary (Weak IV, Endogeneity, Overidentification)
    // ------------------------------------------------------------------
    if (opts.showIvDiagnostics !== false) {
      const diagRows = [];

      // Weak instruments per endogenous regressor
      for (const fs of res.firstStage.perEndogenous) {
        diagRows.push({
          category: "Weak Instruments",
          test: `First-Stage ${fs.robustF ? "Robust " : ""}F (${fs.variable})`,
          statType: "F",
          stat: fs.fStat,
          df: formatDfPair(fs.df1, fs.df2),
          p: fs.p
        });
      }

      // Endogeneity tests
      const endoTests = [res.endogeneity.scoreTest, res.endogeneity.regTest];
      for (const t of endoTests) {
        diagRows.push({
          category: "Endogeneity",
          test: t.name,
          statType: t.statType === "chi2" ? "Chi²" : "F",
          stat: t.stat,
          df: formatDfPair(t.df1, t.df2),
          p: t.p
        });
      }

      // Overidentification tests
      if (res.overid.applicable) {
        for (const t of res.overid.tests) {
          diagRows.push({
            category: "Overidentification",
            test: t.name,
            statType: t.statType === "chi2" ? "Chi²" : "F",
            stat: t.stat,
            df: formatDfPair(t.df1, t.df2),
            p: t.p
          });
        }
      } else {
        diagRows.push({
          category: "Overidentification",
          test: "Overidentifying Restrictions (Exactly Identified)",
          statType: "—",
          stat: null,
          df: "0",
          p: null
        });
      }

      blocks.push({
        id: "tbl_iv_diagnostics",
        type: "table",
        title: "Instrumental Variables Diagnostics Summary",
        columns: [
          { key: "category", label: "Diagnostic", align: "left", format: "text" },
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "statType", label: "Type", align: "center", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
          { key: "df", label: "df", align: "right", format: "text" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: diagRows,
        footnotes: [
          "Weak Instruments H0: Excluded instruments have zero joint effect in the first stage.",
          "Endogeneity H0: Suspect endogenous regressors are exogenous (OLS is consistent).",
          "Overidentification H0: Overidentifying instruments are valid (uncorrelated with structural error)."
        ]
      });
    }

    // ------------------------------------------------------------------
    // 4. Extended First-Stage Diagnostics (Shea R2, Cragg-Donald, Stock-Yogo, Anderson LM)
    // ------------------------------------------------------------------
    if (opts.showExtendedFirstStage) {
      const extFsRows = res.firstStage.perEndogenous.map((fs) => ({
        variable: fs.variable,
        r2: fs.r2,
        adjR2: fs.adjR2,
        partialR2: fs.partialR2,
        sheaR2: fs.sheaR2,
        adjSheaR2: fs.adjSheaR2,
        fStat: fs.fStat,
        df: formatDfPair(fs.df1, fs.df2),
        p: fs.p
      }));

      blocks.push({
        id: "tbl_fs_summary",
        type: "table",
        title: "First-Stage Summary Statistics (Partial & Shea's R²)",
        columns: [
          { key: "variable", label: "Endogenous Variable", align: "left", format: "text" },
          { key: "r2", label: "R²", align: "right", format: "number", decimals: 4 },
          { key: "adjR2", label: "Adj. R²", align: "right", format: "number", decimals: 4 },
          { key: "partialR2", label: "Partial R²", align: "right", format: "number", decimals: 4 },
          { key: "sheaR2", label: "Shea's Partial R²", align: "right", format: "number", decimals: 4 },
          { key: "adjSheaR2", label: "Adj. Shea R²", align: "right", format: "number", decimals: 4 },
          { key: "fStat", label: "F", align: "right", format: "number", decimals: 4 },
          { key: "df", label: "df", align: "right", format: "text" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: extFsRows,
        footnotes: [
          "Partial R² and Shea's Partial R² coincide when there is a single endogenous regressor."
        ]
      });

      const idRows = [
        {
          test: "Anderson Canonical Correlation LM (Underidentification)",
          stat: res.firstStage.andersonLM,
          df: String(res.firstStage.andersonDf),
          p: res.firstStage.andersonP
        },
        {
          test: "Cragg-Donald Wald Chi² (Underidentification)",
          stat: res.firstStage.craggDonaldUnderidChi2,
          df: String(res.firstStage.andersonDf),
          p: res.firstStage.craggDonaldUnderidP
        },
        {
          test: "Cragg-Donald Wald F (Weak Identification — Min. Eigenvalue)",
          stat: res.firstStage.craggDonaldF,
          df: `${res.firstStage.qExcludedEffective}, ${res.meta.n - res.meta.instrumentRank}`,
          p: null
        }
      ];

      blocks.push({
        id: "tbl_underid_weakid",
        type: "table",
        title: "Underidentification & Weak Identification Tests",
        columns: [
          { key: "test", label: "Test Statistic", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
          { key: "df", label: "df", align: "right", format: "text" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: idRows,
        footnotes: [
          `Minimum eigenvalue statistic (Cragg-Donald): ${Number.isFinite(res.firstStage.craggDonaldF) ? res.firstStage.craggDonaldF.toFixed(4) : "—"}.`,
          "Underidentification H0: Matrix of reduced-form coefficients has rank m - 1 (equation is underidentified)."
        ]
      });

      // Stock-Yogo (2005) Critical Values table if available for (m, q)
      const sy = res.firstStage.stockYogo;
      const syRows = [];
      if (sy.tslsBias) {
        syRows.push({
          criterion: "2SLS Relative Bias (5% / 10% / 20% / 30%)",
          c1: sy.tslsBias[0],
          c2: sy.tslsBias[1],
          c3: sy.tslsBias[2],
          c4: sy.tslsBias[3]
        });
      }
      if (sy.tslsSize) {
        syRows.push({
          criterion: "2SLS Size of Nominal 5% Wald Test (10% / 15% / 20% / 25%)",
          c1: sy.tslsSize[0],
          c2: sy.tslsSize[1],
          c3: sy.tslsSize[2],
          c4: sy.tslsSize[3]
        });
      }
      if (sy.limlSize) {
        syRows.push({
          criterion: "LIML Size of Nominal 5% Wald Test (10% / 15% / 20% / 25%)",
          c1: sy.limlSize[0],
          c2: sy.limlSize[1],
          c3: sy.limlSize[2],
          c4: sy.limlSize[3]
        });
      }

      if (syRows.length > 0) {
        blocks.push({
          id: "tbl_stock_yogo",
          type: "table",
          title: `Stock-Yogo (2005) Weak ID Critical Values (m = ${res.firstStage.mEndogenous}, q = ${res.firstStage.qExcludedEffective})`,
          columns: [
            { key: "criterion", label: "Criterion (Tolerance Levels)", align: "left", format: "text" },
            { key: "c1", label: "Level 1", align: "right", format: "number", decimals: 2 },
            { key: "c2", label: "Level 2", align: "right", format: "number", decimals: 2 },
            { key: "c3", label: "Level 3", align: "right", format: "number", decimals: 2 },
            { key: "c4", label: "Level 4", align: "right", format: "number", decimals: 2 }
          ],
          rows: syRows,
          footnotes: [
            `Compare Cragg-Donald Wald F = ${Number.isFinite(res.firstStage.craggDonaldF) ? res.firstStage.craggDonaldF.toFixed(4) : "—"} against Stock-Yogo (2005) critical values (compiled under i.i.d. errors).`
          ]
        });
      }
    }

    // ------------------------------------------------------------------
    // 5. Full First-Stage Regression Tables (Optional)
    // ------------------------------------------------------------------
    if (opts.showFirstStage) {
      res.firstStage.perEndogenous.forEach((fs, idx) => {
        const fsCols = [
          { key: "term", label: "Instrument / Control", align: "left", format: "text" },
          { key: "role", label: "Role", align: "left", format: "text" },
          { key: "b", label: "B", align: "right", format: "number", decimals: 4 },
          { key: "se", label: "SE", align: "right", format: "number", decimals: 4 },
          { key: "stat", label: "t", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ];
        blocks.push({
          id: `tbl_first_stage_${idx}`,
          type: "table",
          title: `First-Stage Regression — Dependent: ${fs.variable}`,
          columns: fsCols,
          rows: fs.coefficients,
          footnotes: [
            `R² = ${fs.r2.toFixed(4)}, Adj. R² = ${fs.adjR2.toFixed(4)}, Partial R² = ${fs.partialR2.toFixed(4)}, Excluded Instruments F(${fs.df1}, ${fs.df2}) = ${fs.fStat.toFixed(4)} (p ${fs.p < 0.001 ? "< .001" : "= " + fs.p.toFixed(3)}).`
          ]
        });
      });
    }

    // ------------------------------------------------------------------
    // 6. OLS vs. IV Comparison Table (Optional)
    // ------------------------------------------------------------------
    if (opts.showOlsComparison) {
      const olsMap = new Map(res.olsComparison.coefficients.map((c) => [c.term, c]));
      const cmpRows = res.coefficients.map((iv) => {
        const ols = olsMap.get(iv.term) || { b: NaN, se: NaN, p: NaN };
        return {
          term: iv.term,
          olsB: ols.b,
          olsSE: ols.se,
          olsP: ols.p,
          ivB: iv.b,
          ivSE: iv.se,
          ivP: iv.p,
          diffB: iv.b - ols.b
        };
      });

      blocks.push({
        id: "tbl_ols_iv_comparison",
        type: "table",
        title: `Parameter Comparison: OLS vs. ${estLabel}`,
        columns: [
          { key: "term", label: "Variable", align: "left", format: "text" },
          { key: "olsB", label: "OLS B", align: "right", format: "number", decimals: 4 },
          { key: "olsSE", label: "OLS SE", align: "right", format: "number", decimals: 4 },
          { key: "olsP", label: "OLS p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ivB", label: `${estLabel} B`, align: "right", format: "number", decimals: 4 },
          { key: "ivSE", label: `${estLabel} SE`, align: "right", format: "number", decimals: 4 },
          { key: "ivP", label: `${estLabel} p`, align: "right", format: "pvalue", decimals: 3 },
          { key: "diffB", label: "Diff (IV - OLS)", align: "right", format: "number", decimals: 4 }
        ],
        rows: cmpRows,
        footnotes: [
          `OLS R² = ${res.olsComparison.fit.r2.toFixed(4)} vs. ${estLabel} R² = ${res.fit.r2.toFixed(4)}. Both models use ${vceLabel} standard errors.`
        ]
      });
    }

    // ------------------------------------------------------------------
    // 7. Variance-Covariance Matrix of Estimators e(V) (Optional)
    // ------------------------------------------------------------------
    if (opts.showVceMatrix) {
      const vceCols = [{ key: "term", label: "e(V)", align: "left", format: "text" }];
      res.xNames.forEach((nm, j) => {
        vceCols.push({ key: `c_${j}`, label: nm, align: "right", format: "number", decimals: 6 });
      });
      const vceRows = res.xNames.map((nm, r) => {
        const rowObj = { term: nm };
        for (let c = 0; c < res.xNames.length; c++) {
          rowObj[`c_${c}`] = res.vce[r][c];
        }
        return rowObj;
      });

      blocks.push({
        id: "tbl_iv_vce",
        type: "table",
        title: `Variance-Covariance Matrix of Estimators (${estLabel})`,
        columns: vceCols,
        rows: vceRows,
        footnotes: [`VCE estimator: ${vceLabel}.`]
      });
    }

    // ------------------------------------------------------------------
    // 8. Residual Diagnostics (Optional)
    // ------------------------------------------------------------------
    if (opts.showHeteroDiag) {
      blocks.push({
        id: "tbl_iv_hetero",
        type: "table",
        title: "IV Heteroskedasticity Tests (Pagan-Hall)",
        columns: [
          { key: "name", label: "Test", align: "left", format: "text" },
          { key: "stat", label: "Chi²", align: "right", format: "number", decimals: 4 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: res.paganHall,
        footnotes: ["H0: Structural disturbances are homoskedastic (Pagan & Hall, 1983)."]
      });
    }

    if (opts.showNormalityDiag) {
      const norm = computeNormalityTests(res.residualsWeighted);
      if (norm) {
        blocks.push({
          id: "tbl_iv_normality",
          type: "table",
          title: "Normality Tests of Structural Residuals",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "stat", label: "Chi²", align: "right", format: "number", decimals: 4 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: [
            { test: "Jarque-Bera", stat: norm.jbStat, df: 2, p: norm.jbP },
            { test: "D'Agostino-Pearson Omnibus K²", stat: norm.dpStat, df: 2, p: norm.dpP }
          ],
          footnotes: [
            `Residual skewness = ${norm.skew.toFixed(4)}, kurtosis = ${norm.kurt.toFixed(4)} (excess = ${(norm.kurt - 3).toFixed(4)}). H0: Residuals are normally distributed.`
          ]
        });
      }
    }

    if (opts.showAutocorrDiag) {
      const bgLag = Number(opts.bgLag) || 2;
      const ac = computeIvAutocorrelationTests(
        res.residualsWeighted,
        extracted,
        opts.includeIntercept !== false,
        bgLag
      );
      blocks.push({
        id: "tbl_iv_autocorr",
        type: "table",
        title: `Autocorrelation Tests of Structural Residuals (Lag = ${ac.lag})`,
        columns: [
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
          { key: "df", label: "df", align: "right", format: "text" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: [
          { test: "Durbin-Watson d", stat: ac.dwStat, df: "—", p: null },
          { test: `Godfrey IV LM Chi² (lag ${ac.lag})`, stat: ac.lmStat, df: String(ac.lag), p: ac.lmP },
          { test: `Godfrey IV LM F (lag ${ac.lag})`, stat: ac.fStat, df: formatDfPair(ac.fDf1, ac.fDf2), p: ac.fP }
        ],
        footnotes: [
          "Godfrey (1994) auxiliary regression of structural residuals on projected regressors (P_Z X) and lagged residuals (zero-filled initial lags). H0: No serial correlation up to specified lag."
        ]
      });
    }

    // ------------------------------------------------------------------
    // 9. Diagnostic Plots (Optional SVG)
    // ------------------------------------------------------------------
    if (opts.plotActualVsFitted) {
      blocks.push({
        id: "plt_actual_vs_fitted",
        type: "chart",
        title: `Actual vs. Fitted Values (${estLabel})`,
        renderType: "svg",
        svg: buildScatterSvg({
          x: res.fittedRaw,
          y: extracted.y,
          xLabel: `Fitted ${extracted.names.dependent}`,
          yLabel: `Actual ${extracted.names.dependent}`,
          title: `Actual vs. Fitted (${estLabel})`,
          diagLine: true
        }),
        footnotes: ["Dashed diagonal line indicates perfect fit (Actual = Fitted)."]
      });
    }

    if (opts.plotResidVsFitted) {
      blocks.push({
        id: "plt_resid_vs_fitted",
        type: "chart",
        title: `Structural Residuals vs. Fitted Values (${estLabel})`,
        renderType: "svg",
        svg: buildScatterSvg({
          x: res.fittedRaw,
          y: res.residualsRaw,
          xLabel: `Fitted ${extracted.names.dependent}`,
          yLabel: "Structural Residuals (u)",
          title: `Residuals vs. Fitted (${estLabel})`,
          zeroHLine: true
        }),
        footnotes: ["Structural residuals computed as u = Y - X * B_IV."]
      });
    }

    if (opts.plotQQ) {
      blocks.push({
        id: "plt_qq_resid",
        type: "chart",
        title: "Normal Q-Q Plot of Structural Residuals",
        renderType: "svg",
        svg: buildNormalQQSvg(res.residualsWeighted),
        footnotes: ["Standardized structural residuals plotted against theoretical standard normal quantiles."]
      });
    }

    if (opts.plotCoefCompare) {
      const cmpSvg = buildCoefComparisonSvg(
        res.coefficients,
        res.olsComparison.coefficients,
        estLabel,
        ciLevel
      );
      if (cmpSvg) {
        blocks.push({
          id: "plt_coef_compare",
          type: "chart",
          title: `Coefficient Comparison Plot: OLS vs. ${estLabel}`,
          renderType: "svg",
          svg: cmpSvg,
          footnotes: [`Horizontal bars represent ${ciLevel}% confidence intervals (${vceLabel}). Intercept omitted for scale clarity.`]
        });
      }
    }

    return {
      title: `Two-Stage Least Squares / IV Regression (${estLabel})`,
      subtitle: `Dependent: ${extracted.names.dependent} | VCE: ${vceLabel} | N = ${res.meta.n}`,
      meta: {
        nUsed: extracted.nUsed,
        nExcluded: extracted.nExcluded
      },
      blocks
    };
  }
};
