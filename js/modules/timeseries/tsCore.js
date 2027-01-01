/**
 * tsCore.js — Shared Time Series Foundation Engine for SAT (Statistikian Analytic Tools)
 * --------------------------------------------------------------------------------------
 * Reusable core for Stationarity, Cointegration (Engle-Granger, Phillips-Ouliaris,
 * Johansen, Pedroni/Kao), ARIMA/SARIMA, ECM, ARDL, VAR, and VECM.
 *
 * Parity targets: EViews 12/13, STATA 17 MP, R (urca/tseries/lmtest), Python (statsmodels).
 * 100% Vanilla JS ES6+ (Web Worker safe, zero DOM references).
 */

import {
  dot,
  transpose,
  matMul,
  matVecMul,
  invertMatrix,
  solveLinear
} from "../../core/math/linalg.js";

import {
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

/* ============================================================================
 * 1. TIME SERIES EXTRACTION, SORTING & TRANSFORMATIONS
 * ========================================================================== */

function parseNumericStrict(val) {
  if (val === null || val === undefined || val === "") return NaN;
  if (typeof val === "number") return Number.isFinite(val) ? val : NaN;
  const n = Number(String(val).trim());
  return Number.isFinite(n) ? n : NaN;
}

function compareTimeKeys(a, b) {
  const na = parseNumericStrict(a);
  const nb = parseNumericStrict(b);
  if (Number.isFinite(na) && Number.isFinite(nb)) {
    return na - nb;
  }
  const da = Date.parse(String(a ?? ""));
  const db = Date.parse(String(b ?? ""));
  if (Number.isFinite(da) && Number.isFinite(db)) {
    return da - db;
  }
  return String(a ?? "").localeCompare(String(b ?? ""), undefined, {
    numeric: true,
    sensitivity: "base"
  });
}

/**
 * Compute ordered row indices based on optional Time / Period variable.
 */
export function buildSortedTimeOrder(dataContext, timeVar = null) {
  const nRows = dataContext?.meta?.rowCount ?? 0;
  const indices = new Array(nRows);
  for (let i = 0; i < nRows; i++) indices[i] = i;

  if (!timeVar) {
    return {
      order: indices,
      labels: indices.map((i) => String(i + 1))
    };
  }

  const timeCol = dataContext.getColumn(timeVar) || [];
  const validPairs = [];
  for (let i = 0; i < nRows; i++) {
    const raw = timeCol[i];
    if (raw === null || raw === undefined || raw === "") continue;
    validPairs.push({ idx: i, key: raw, label: dataContext.formatValueLabel(timeVar, raw) });
  }
  validPairs.sort((p1, p2) => compareTimeKeys(p1.key, p2.key));

  return {
    order: validPairs.map((p) => p.idx),
    labels: validPairs.map((p) => String(p.label))
  };
}

/**
 * Apply regular differencing of order d (0, 1, or 2) to a numeric array.
 */
export function differenceSeries(values, diffOrder = 0) {
  let out = values.slice();
  const d = Math.max(0, Math.floor(diffOrder || 0));
  for (let step = 0; step < d; step++) {
    if (out.length < 2) return [];
    const next = new Array(out.length - 1);
    for (let i = 1; i < out.length; i++) {
      next[i - 1] = out[i] - out[i - 1];
    }
    out = next;
  }
  return out;
}

/**
 * Apply seasonal differencing y_t - y_{t-s}.
 */
export function seasonalDifferenceSeries(values, period = 4) {
  const s = Math.floor(period || 0);
  if (s < 2 || values.length <= s) return values.slice();
  const out = new Array(values.length - s);
  for (let i = s; i < values.length; i++) {
    out[i - s] = values[i] - values[i - s];
  }
  return out;
}

/**
 * Extract a single cleaned time series with optional log, seasonal diff, and regular diff.
 */
export function extractTimeSeries(dataContext, varName, options = {}) {
  const {
    timeVar = null,
    logTransform = false,
    seasonalDiff = false,
    seasonalPeriod = 4,
    diffOrder = 0
  } = options;

  const { order, labels: orderedLabels } = buildSortedTimeOrder(dataContext, timeVar);
  const col = dataContext.getColumn(varName) || [];

  const rawAligned = new Array(order.length);
  for (let i = 0; i < order.length; i++) {
    rawAligned[i] = parseNumericStrict(col[order[i]]);
  }

  // Trim leading and trailing missing observations; flag internal missing values.
  let start = 0;
  while (start < rawAligned.length && !Number.isFinite(rawAligned[start])) start++;
  let end = rawAligned.length - 1;
  while (end >= start && !Number.isFinite(rawAligned[end])) end--;

  const cleanRaw = [];
  const cleanLabels = [];
  let internalMissing = 0;
  let nonPositiveForLog = 0;

  for (let i = start; i <= end; i++) {
    const v = rawAligned[i];
    if (!Number.isFinite(v)) {
      internalMissing++;
      continue;
    }
    if (logTransform && v <= 0) {
      nonPositiveForLog++;
      continue;
    }
    cleanRaw.push(logTransform ? Math.log(v) : v);
    cleanLabels.push(orderedLabels[i]);
  }

  let transformed = cleanRaw.slice();
  let transformedLabels = cleanLabels.slice();

  if (seasonalDiff && seasonalPeriod >= 2) {
    const s = Math.floor(seasonalPeriod);
    transformed = seasonalDifferenceSeries(transformed, s);
    transformedLabels = transformedLabels.slice(s);
  }

  const d = Math.max(0, Math.min(2, Math.floor(diffOrder || 0)));
  if (d > 0) {
    transformed = differenceSeries(transformed, d);
    transformedLabels = transformedLabels.slice(d);
  }

  return {
    name: varName,
    levelValues: cleanRaw,
    levelLabels: cleanLabels,
    values: transformed,
    labels: transformedLabels,
    nRaw: order.length,
    nLevel: cleanRaw.length,
    nUsed: transformed.length,
    nExcluded: order.length - cleanRaw.length,
    hasInternalGaps: internalMissing > 0,
    internalMissing,
    nonPositiveForLog,
    logTransform: Boolean(logTransform),
    seasonalDiff: Boolean(seasonalDiff),
    seasonalPeriod: seasonalDiff ? Math.floor(seasonalPeriod) : 0,
    diffOrder: d
  };
}

/**
 * Align multiple time series to a strict balanced common sample (listwise across rows).
 * Used by EViews Group Unit Root ("Use balanced sample"), Cointegration, VAR/VECM, ARDL.
 */
export function prepareCommonSampleSeries(dataContext, varNames, options = {}) {
  const {
    timeVar = null,
    logTransform = false,
    seasonalDiff = false,
    seasonalPeriod = 4,
    diffOrder = 0
  } = options;

  const { order, labels: orderedLabels } = buildSortedTimeOrder(dataContext, timeVar);
  const cols = varNames.map((v) => dataContext.getColumn(v) || []);

  const validIndices = [];
  let nonPositiveForLog = 0;

  for (let i = 0; i < order.length; i++) {
    const rowIdx = order[i];
    let ok = true;
    for (let j = 0; j < cols.length; j++) {
      const val = parseNumericStrict(cols[j][rowIdx]);
      if (!Number.isFinite(val)) {
        ok = false;
        break;
      }
      if (logTransform && val <= 0) {
        nonPositiveForLog++;
        ok = false;
        break;
      }
    }
    if (ok) validIndices.push(i);
  }

  const levelLabels = validIndices.map((i) => orderedLabels[i]);
  const s = seasonalDiff && seasonalPeriod >= 2 ? Math.floor(seasonalPeriod) : 0;
  const d = Math.max(0, Math.min(2, Math.floor(diffOrder || 0)));

  const seriesMap = {};
  for (let j = 0; j < varNames.length; j++) {
    const vName = varNames[j];
    const levelVals = validIndices.map((i) => {
      const raw = parseNumericStrict(cols[j][order[i]]);
      return logTransform ? Math.log(raw) : raw;
    });

    let vals = levelVals.slice();
    let labs = levelLabels.slice();
    if (s >= 2) {
      vals = seasonalDifferenceSeries(vals, s);
      labs = labs.slice(s);
    }
    if (d > 0) {
      vals = differenceSeries(vals, d);
      labs = labs.slice(d);
    }

    seriesMap[vName] = {
      name: vName,
      levelValues: levelVals,
      levelLabels,
      values: vals,
      labels: labs,
      nRaw: order.length,
      nLevel: levelVals.length,
      nUsed: vals.length,
      nExcluded: order.length - levelVals.length,
      hasInternalGaps: false,
      internalMissing: 0,
      nonPositiveForLog,
      logTransform: Boolean(logTransform),
      seasonalDiff: Boolean(seasonalDiff),
      seasonalPeriod: s,
      diffOrder: d
    };
  }

  return {
    varNames: varNames.slice(),
    nRaw: order.length,
    nCommonLevel: validIndices.length,
    nCommonUsed: varNames.length > 0 ? seriesMap[varNames[0]].values.length : 0,
    nonPositiveForLog,
    seriesMap
  };
}

/* ============================================================================
 * 2. DESCRIPTIVE STATISTICS & NORMALITY (EVIEWS / JASP / SPSS PARITY)
 * ========================================================================== */

export function computeSeriesDescriptives(values) {
  const n = values.length;
  if (n === 0) {
    return {
      n: 0, mean: NaN, median: NaN, sd: NaN, min: NaN, max: NaN,
      skewness: NaN, kurtosis: NaN, jbStat: NaN, jbPValue: NaN
    };
  }

  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    sum += v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const mean = sum / n;

  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(n / 2);
  const median = n % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);

  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i] - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }

  const varSample = n > 1 ? m2 / (n - 1) : 0;
  const sd = Math.sqrt(Math.max(0, varSample));
  const mu2 = m2 / n;

  let skewness = NaN;
  let kurtosis = NaN;
  let jbStat = NaN;
  let jbPValue = NaN;

  if (mu2 > 1e-24) {
    skewness = (m3 / n) / Math.pow(mu2, 1.5);
    kurtosis = (m4 / n) / (mu2 * mu2); // Raw kurtosis (Normal = 3, EViews convention)
    jbStat = (n / 6) * (skewness * skewness + 0.25 * Math.pow(kurtosis - 3, 2));
    jbPValue = chiSquarePValue(jbStat, 2);
  }

  return { n, mean, median, sd, min, max, skewness, kurtosis, jbStat, jbPValue };
}

/* ============================================================================
 * 3. NUMERICALLY STABLE TIME SERIES OLS (2-PASS MGS QR + EQUILIBRATION)
 * ========================================================================== */

/**
 * Column-equilibrated 2-pass Modified Gram-Schmidt QR decomposition.
 * Stable even with time trends (t, t^2) and high-order lagged regressors.
 */
function qrDecomposeEquilibrated(X) {
  const n = X.length;
  const k = X[0]?.length ?? 0;
  const scales = new Array(k).fill(1);
  const Q = new Array(k); // stored column-major for speed

  for (let j = 0; j < k; j++) {
    let normSq = 0;
    const col = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = X[i][j];
      col[i] = v;
      normSq += v * v;
    }
    const sc = Math.sqrt(normSq);
    scales[j] = sc > 1e-15 ? sc : 1;
    if (sc > 1e-15) {
      for (let i = 0; i < n; i++) col[i] /= sc;
    }
    Q[j] = col;
  }

  const R = Array.from({ length: k }, () => new Array(k).fill(0));

  for (let j = 0; j < k; j++) {
    const v = Q[j];
    // 2-pass re-orthogonalization
    for (let pass = 0; pass < 2; pass++) {
      for (let m = 0; m < j; m++) {
        const qm = Q[m];
        let proj = 0;
        for (let i = 0; i < n; i++) proj += qm[i] * v[i];
        R[m][j] += proj;
        for (let i = 0; i < n; i++) v[i] -= proj * qm[i];
      }
    }
    let normSq = 0;
    for (let i = 0; i < n; i++) normSq += v[i] * v[i];
    const norm = Math.sqrt(normSq);
    R[j][j] = norm;
    if (norm > 1e-13) {
      for (let i = 0; i < n; i++) v[i] /= norm;
    } else {
      for (let i = 0; i < n; i++) v[i] = 0;
    }
  }

  return { Q, R, scales, n, k };
}

/**
 * Compute EViews-exact Gaussian Log-Likelihood and Information Criteria.
 * EViews convention: AIC = -2*LogL/n + 2*k/n, SIC = -2*LogL/n + k*ln(n)/n, HQIC = -2*LogL/n + 2*k*ln(ln(n))/n.
 */
export function computeInfoCriteria(rss, n, k) {
  if (!Number.isFinite(rss) || n <= 0 || k < 0) {
    return {
      logLik: NaN, aic: NaN, sic: NaN, hqic: NaN,
      aicClassic: NaN, bicClassic: NaN
    };
  }
  const sigma2Mle = Math.max(rss / n, 1e-300);
  const logLik = -0.5 * n * (1 + Math.log(2 * Math.PI) + Math.log(sigma2Mle));
  const base = (-2 * logLik) / n;
  const lnN = Math.log(Math.max(n, 2));
  const lnLnN = Math.log(Math.max(lnN, 1.0000001));

  return {
    logLik,
    aic: base + (2 * k) / n,
    sic: base + (k * lnN) / n,
    hqic: base + (2 * k * lnLnN) / n,
    aicClassic: n * Math.log(sigma2Mle) + 2 * k,
    bicClassic: n * Math.log(sigma2Mle) + k * lnN
  };
}

/**
 * Ng & Perron (2001) Modified Information Criteria (MAIC, MSIC, MHQIC)
 * with Perron & Qu (2007) consistent penalty term tauK.
 */
export function computeModifiedInfoCriteria(rss, n, kLag, tauK) {
  if (!Number.isFinite(rss) || n <= 2) {
    return { maic: Infinity, msic: Infinity, mhqic: Infinity };
  }
  const sigma2 = Math.max(rss / n, 1e-300);
  const lnS2 = Math.log(sigma2);
  const effK = Math.max(0, tauK) + Math.max(0, kLag);
  const lnN = Math.log(Math.max(n, 2));
  const lnLnN = Math.log(Math.max(lnN, 1.0000001));

  return {
    maic: lnS2 + (2 * effK) / n,
    msic: lnS2 + (effK * lnN) / n,
    mhqic: lnS2 + (2 * effK * lnLnN) / n
  };
}

/**
 * Fit OLS regression y = X * beta + e with full EViews-compatible output statistics.
 */
export function fitTsOls(X, y, options = {}) {
  const { hasConstant = true, termNames = null } = options;
  const n = y.length;
  const k = X[0]?.length ?? 0;

  if (n === 0 || k === 0 || n <= k) {
    return { ok: false, error: "Insufficient observations for OLS estimation." };
  }

  const { Q, R, scales } = qrDecomposeEquilibrated(X);

  // Check rank deficiency on R diagonal
  let minDiag = Infinity;
  for (let j = 0; j < k; j++) {
    if (Math.abs(R[j][j]) < minDiag) minDiag = Math.abs(R[j][j]);
  }
  if (!Number.isFinite(minDiag) || minDiag < 1e-11) {
    return { ok: false, error: "Design matrix is singular or near-collinear." };
  }

  // qTy = Q' y
  const qTy = new Array(k).fill(0);
  for (let j = 0; j < k; j++) {
    const qj = Q[j];
    let s = 0;
    for (let i = 0; i < n; i++) s += qj[i] * y[i];
    qTy[j] = s;
  }

  // Back-substitute R * betaScaled = qTy
  const betaScaled = new Array(k).fill(0);
  for (let j = k - 1; j >= 0; j--) {
    let s = qTy[j];
    for (let m = j + 1; m < k; m++) s -= R[j][m] * betaScaled[m];
    betaScaled[j] = s / R[j][j];
  }

  const beta = new Array(k);
  for (let j = 0; j < k; j++) beta[j] = betaScaled[j] / scales[j];

  // Invert upper triangular R for exact (X'X)^-1 = S^-1 R^-1 (R^-1)' S^-1
  const Rinv = Array.from({ length: k }, () => new Array(k).fill(0));
  for (let j = k - 1; j >= 0; j--) {
    Rinv[j][j] = 1 / R[j][j];
    for (let i = j - 1; i >= 0; i--) {
      let s = 0;
      for (let m = i + 1; m <= j; m++) s -= R[i][m] * Rinv[m][j];
      Rinv[i][j] = s / R[i][i];
    }
  }

  const xtxInv = Array.from({ length: k }, () => new Array(k).fill(0));
  for (let i = 0; i < k; i++) {
    for (let j = i; j < k; j++) {
      let s = 0;
      for (let m = Math.max(i, j); m < k; m++) s += Rinv[i][m] * Rinv[j][m];
      const val = s / (scales[i] * scales[j]);
      xtxInv[i][j] = val;
      xtxInv[j][i] = val;
    }
  }

  // Fitted values, residuals, RSS, TSS, Durbin-Watson
  const fitted = new Array(n);
  const residuals = new Array(n);
  let rss = 0;
  let sumY = 0;
  let sumY2 = 0;
  let sumDiffE2 = 0;

  for (let i = 0; i < n; i++) {
    let yh = 0;
    const row = X[i];
    for (let j = 0; j < k; j++) yh += row[j] * beta[j];
    fitted[i] = yh;
    const e = y[i] - yh;
    residuals[i] = e;
    rss += e * e;
    sumY += y[i];
    sumY2 += y[i] * y[i];
    if (i > 0) {
      const de = e - residuals[i - 1];
      sumDiffE2 += de * de;
    }
  }

  const meanY = sumY / n;
  let tssCentered = 0;
  for (let i = 0; i < n; i++) {
    const dy = y[i] - meanY;
    tssCentered += dy * dy;
  }

  const dfResid = n - k;
  const s2 = rss / dfResid;
  const sigma = Math.sqrt(Math.max(0, s2));
  const s2Mle = rss / n;

  const se = new Array(k);
  const tStats = new Array(k);
  const pValues = new Array(k);
  const covBeta = Array.from({ length: k }, () => new Array(k).fill(0));

  for (let i = 0; i < k; i++) {
    for (let j = 0; j < k; j++) covBeta[i][j] = s2 * xtxInv[i][j];
    se[i] = Math.sqrt(Math.max(0, covBeta[i][i]));
    tStats[i] = se[i] > 1e-18 ? beta[i] / se[i] : NaN;
    pValues[i] = Number.isFinite(tStats[i]) ? studentTPValueTwoTailed(tStats[i], dfResid) : NaN;
  }

  // EViews R-squared: centered when constant present, uncentered/centered check
  const denomTss = hasConstant ? tssCentered : sumY2;
  const r2 = denomTss > 1e-24 ? 1 - rss / denomTss : NaN;
  let adjR2 = NaN;
  if (Number.isFinite(r2)) {
    if (hasConstant) {
      adjR2 = n > k ? 1 - (1 - r2) * ((n - 1) / dfResid) : NaN;
    } else {
      adjR2 = n > k ? 1 - (1 - r2) * (n / dfResid) : NaN;
    }
  }

  let fStat = NaN;
  let fPVal = NaN;
  if (hasConstant && k > 1 && dfResid > 0 && rss > 1e-30) {
    const ess = Math.max(0, tssCentered - rss);
    fStat = (ess / (k - 1)) / s2;
    fPVal = fPValue(fStat, k - 1, dfResid);
  }

  const dw = rss > 1e-30 ? sumDiffE2 / rss : NaN;
  const ic = computeInfoCriteria(rss, n, k);

  return {
    ok: true,
    n,
    k,
    dfResid,
    hasConstant,
    termNames: termNames || Array.from({ length: k }, (_, i) => `X${i + 1}`),
    beta,
    se,
    tStats,
    pValues,
    covBeta,
    xtxInv,
    fitted,
    residuals,
    rss,
    tss: tssCentered,
    s2,
    sigma,
    s2Mle,
    meanDependent: meanY,
    sdDependent: n > 1 ? Math.sqrt(Math.max(0, tssCentered / (n - 1))) : NaN,
    r2,
    adjR2,
    fStat,
    fPValue: fPVal,
    dw,
    ...ic
  };
}

/**
 * Compute linear Wald / F test for subset of indices R*beta = 0 (used by HEGY, Breakpoint F, VAR, ARDL).
 */
export function computeSubsetFTest(olsRes, indices) {
  if (!olsRes?.ok || !indices || indices.length === 0) {
    return { fStat: NaN, pValue: NaN, df1: 0, df2: 0 };
  }
  const q = indices.length;
  const bSub = indices.map((idx) => olsRes.beta[idx]);
  const VSub = Array.from({ length: q }, (_, i) =>
    Array.from({ length: q }, (_, j) => olsRes.covBeta[indices[i]][indices[j]])
  );

  let Vinv;
  try {
    Vinv = invertMatrix(VSub);
  } catch {
    return { fStat: NaN, pValue: NaN, df1: q, df2: olsRes.dfResid };
  }
  if (!Vinv) return { fStat: NaN, pValue: NaN, df1: q, df2: olsRes.dfResid };

  const VinvB = matVecMul(Vinv, bSub);
  const wald = dot(bSub, VinvB);
  const fStat = wald / q;
  const pVal = Number.isFinite(fStat) && fStat >= 0 ? fPValue(fStat, q, olsRes.dfResid) : NaN;
  return { fStat, pValue: pVal, wald, df1: q, df2: olsRes.dfResid };
}

/* ============================================================================
 * 4. SCHWERT MAX LAG RULE
 * ========================================================================== */

/**
 * Schwert (1989) automatic max lag rule (EViews default: floor(12 * (T/100)^0.25)).
 */
export function computeSchwertMaxLag(T, rule = "long") {
  if (!Number.isFinite(T) || T < 8) return 0;
  const mult = rule === "short" ? 4 : 12;
  const raw = Math.floor(mult * Math.pow(T / 100, 0.25));
  const safeCap = Math.max(0, Math.floor((T - 6) / 3));
  return Math.max(0, Math.min(raw, safeCap));
}

/* ============================================================================
 * 5. LONG-RUN VARIANCE (LRV) & HAC KERNEL ENGINE (EVIEWS / NEWEY-WEST / ANDREWS)
 * ========================================================================== */

export function evaluateKernelWeight(x, kernel = "bartlett") {
  const ax = Math.abs(x);
  if (kernel === "bartlett") {
    return ax <= 1 ? 1 - ax : 0;
  }
  if (kernel === "parzen") {
    if (ax <= 0.5) return 1 - 6 * ax * ax + 6 * ax * ax * ax;
    if (ax <= 1.0) {
      const t = 1 - ax;
      return 2 * t * t * t;
    }
    return 0;
  }
  if (kernel === "qs") {
    if (ax < 1e-12) return 1;
    const z = (6 * Math.PI * ax) / 5;
    return (3 / (z * z)) * (Math.sin(z) / z - Math.cos(z));
  }
  return ax <= 1 ? 1 - ax : 0;
}

function sampleAutocovariances(u, maxLag) {
  const T = u.length;
  const m = Math.min(maxLag, T - 1);
  const gammas = new Float64Array(m + 1);
  for (let j = 0; j <= m; j++) {
    let s = 0;
    for (let t = j; t < T; t++) s += u[t] * u[t - j];
    gammas[j] = s / T;
  }
  return gammas;
}

function estimateNeweyWestBandwidth(u, kernel = "bartlett") {
  const T = u.length;
  if (T < 5) return 0;

  let nT;
  let q;
  let cGamma;
  if (kernel === "parzen") {
    nT = Math.floor(4 * Math.pow(T / 100, 4 / 25));
    q = 2;
    cGamma = 2.6614;
  } else if (kernel === "qs") {
    nT = Math.floor(4 * Math.pow(T / 100, 2 / 25));
    q = 2;
    cGamma = 1.3221;
  } else {
    nT = Math.floor(4 * Math.pow(T / 100, 2 / 9));
    q = 1;
    cGamma = 1.1447;
  }

  nT = Math.max(0, Math.min(nT, T - 2));
  const gammas = sampleAutocovariances(u, nT);

  let s0 = gammas[0];
  let sq = 0;
  for (let j = 1; j <= nT; j++) {
    s0 += 2 * gammas[j];
    sq += 2 * Math.pow(j, q) * gammas[j];
  }

  if (Math.abs(s0) < 1e-18) return 0;
  const ratioSq = Math.pow(sq / s0, 2);
  const rawBw = cGamma * Math.pow(ratioSq * T, 1 / (2 * q + 1));

  if (!Number.isFinite(rawBw) || rawBw < 0) return 0;
  const capped = Math.min(rawBw, T - 1);
  // EViews Newey-West automatic uses floor for Bartlett/Parzen truncation kernels, continuous for QS
  return kernel === "qs" ? capped : Math.floor(capped);
}

function estimateAndrewsBandwidth(u, kernel = "bartlett") {
  const T = u.length;
  if (T < 5) return 0;

  let num = 0;
  let den = 0;
  for (let t = 1; t < T; t++) {
    num += u[t] * u[t - 1];
    den += u[t - 1] * u[t - 1];
  }
  const rho = den > 1e-24 ? Math.max(-0.97, Math.min(0.97, num / den)) : 0;
  const rho2 = rho * rho;
  const oneMinusRho = 1 - rho;

  let rawBw;
  if (kernel === "bartlett") {
    const alpha1 = (4 * rho2) / Math.pow(1 - rho2, 2);
    rawBw = 1.1447 * Math.pow(alpha1 * T, 1 / 3);
  } else if (kernel === "parzen") {
    const alpha2 = (4 * rho2) / Math.pow(oneMinusRho, 4);
    rawBw = 2.6614 * Math.pow(alpha2 * T, 1 / 5);
  } else {
    const alpha2 = (4 * rho2) / Math.pow(oneMinusRho, 4);
    rawBw = 1.3221 * Math.pow(alpha2 * T, 1 / 5);
  }

  if (!Number.isFinite(rawBw) || rawBw < 0) return 0;
  return Math.min(rawBw, T - 1);
}

/**
 * Estimate scalar Long-Run Variance (omega^2), short-run variance (gamma0),
 * and one-sided long-run covariance lambda = 0.5*(omega^2 - gamma0).
 * Supports Bartlett, Parzen, Quadratic Spectral (QS), Newey-West/Andrews/Fixed bandwidth,
 * and optional Andrews-Monahan (1992) AR(1) prewhitening.
 */
export function computeLongRunVariance(residuals, options = {}) {
  const {
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false,
    demean = false
  } = options;

  const T = residuals.length;
  if (T < 2) {
    return {
      omega2: NaN,
      gamma0: NaN,
      oneSidedLambda: NaN,
      bandwidth: 0,
      kernel,
      bandwidthMethod,
      prewhitened: false,
      prewhitenRho: 0
    };
  }

  let u = residuals.slice();
  if (demean) {
    let mean = 0;
    for (let i = 0; i < T; i++) mean += u[i];
    mean /= T;
    for (let i = 0; i < T; i++) u[i] -= mean;
  }

  // Raw short-run variance gamma0 = (1/T) sum u_t^2 (EViews / PP / KPSS convention)
  let sumU2 = 0;
  for (let i = 0; i < T; i++) sumU2 += u[i] * u[i];
  const gamma0 = sumU2 / T;

  // Optional AR(1) Prewhitening (Andrews & Monahan 1992)
  let workU = u;
  let rhoPw = 0;
  if (prewhiten && T >= 6) {
    let num = 0;
    let den = 0;
    for (let t = 1; t < T; t++) {
      num += u[t] * u[t - 1];
      den += u[t - 1] * u[t - 1];
    }
    rhoPw = den > 1e-24 ? Math.max(-0.97, Math.min(0.97, num / den)) : 0;
    workU = new Array(T - 1);
    for (let t = 1; t < T; t++) {
      workU[t - 1] = u[t] - rhoPw * u[t - 1];
    }
  }

  const Tw = workU.length;
  let bw = 0;
  if (bandwidthMethod === "fixed") {
    bw = Math.max(0, Math.min(Number(fixedBandwidth) || 0, Tw - 1));
  } else if (bandwidthMethod === "andrews") {
    bw = estimateAndrewsBandwidth(workU, kernel);
  } else {
    bw = estimateNeweyWestBandwidth(workU, kernel);
  }

  const maxJ = kernel === "qs" ? Tw - 1 : Math.min(Tw - 1, Math.floor(bw));
  const gammas = sampleAutocovariances(workU, maxJ);

  let lrvWork = gammas[0];
  if (bw > 0) {
    for (let j = 1; j <= maxJ; j++) {
      const arg = kernel === "qs" ? j / bw : j / (bw + 1);
      const w = evaluateKernelWeight(arg, kernel);
      if (w !== 0) lrvWork += 2 * w * gammas[j];
    }
  }

  // Recolor if AR(1) prewhitened
  let omega2 = lrvWork;
  if (prewhiten && T >= 6) {
    const scale = 1 - rhoPw;
    omega2 = lrvWork / (scale * scale);
  }

  // Positive-variance safeguard
  if (!Number.isFinite(omega2) || omega2 <= 1e-24) {
    omega2 = Math.max(gamma0, 1e-24);
  }

  return {
    omega2,
    gamma0,
    oneSidedLambda: 0.5 * (omega2 - gamma0),
    bandwidth: bw,
    kernel,
    bandwidthMethod,
    prewhitened: Boolean(prewhiten && T >= 6),
    prewhitenRho: rhoPw
  };
}

/**
 * AR Spectral Density at frequency zero (2*pi*f(0)) for ERS Point-Optimal & Ng-Perron.
 * Supports GLS-detrended AR spectral (EViews default) or OLS-detrended AR spectral.
 */
export function computeSpectralArLrv(detrendedY, lagP, options = {}) {
  const { dofAdjust = true } = options;
  const T = detrendedY.length;
  const p = Math.max(0, Math.floor(lagP || 0));
  const start = p + 1;
  const nEff = T - start;

  if (nEff <= p + 2) {
    return { ok: false, omega2: NaN, sigma2: NaN, sumPsi: 0, nEff: 0 };
  }

  const yDep = new Array(nEff);
  const X = new Array(nEff);
  for (let i = 0; i < nEff; i++) {
    const t = start + i;
    yDep[i] = detrendedY[t] - detrendedY[t - 1];
    const row = new Array(1 + p);
    row[0] = detrendedY[t - 1];
    for (let j = 1; j <= p; j++) {
      row[j] = detrendedY[t - j] - detrendedY[t - j - 1];
    }
    X[i] = row;
  }

  const fit = fitTsOls(X, yDep, { hasConstant: false });
  if (!fit.ok) {
    return { ok: false, omega2: NaN, sigma2: NaN, sumPsi: 0, nEff };
  }

  let sumPsi = 0;
  for (let j = 1; j <= p; j++) sumPsi += fit.beta[j];
  const denom = Math.pow(1 - sumPsi, 2);
  const sigma2 = dofAdjust ? fit.s2 : fit.s2Mle;
  const omega2 = denom > 1e-12 ? sigma2 / denom : sigma2;

  return {
    ok: true,
    omega2,
    sigma2,
    sumPsi,
    alpha: fit.beta[0],
    nEff,
    fit
  };
}

/* ============================================================================
 * 6. MACKINNON (1994, 1996, 2010) CRITICAL VALUES & ONE-SIDED P-VALUES
 *    Supports m = 1 (Unit Root) AND m = 2..6 (Engle-Granger / Phillips-Ouliaris)
 * ========================================================================== */

// MacKinnon (2010) WP 1227 response surface coefficients [beta_inf, beta_1, beta_2, beta_3]
// Evaluated as C(p, T) = beta_inf + beta_1/T + beta_2/T^2 + beta_3/T^3
// Indexed by deterministic -> m-1 (0..5) -> [1%, 5%, 10%]
const MACKINNON_CRIT_2010 = {
  none: [
    // m = 1 (MacKinnon 1996/2010 no-constant)
    [
      [-2.56574, -2.2358, -3.627, 0.0],
      [-1.94100, -0.2686, -3.365, 31.223],
      [-1.61682,  0.2656, -2.714, 25.364]
    ],
    // m = 2..6 (MacKinnon 1991/1996 no-constant cointegration fallback)
    [
      [-3.3377, -5.967, -8.98, 0.0],
      [-2.7615, -3.663, -4.06, 0.0],
      [-2.4505, -2.591, -1.96, 0.0]
    ],
    [
      [-3.8344, -9.188, -17.34, 0.0],
      [-3.2671, -5.847, -7.80, 0.0],
      [-2.9660, -4.316, -4.16, 0.0]
    ],
    [
      [-4.2448, -12.426, -25.10, 0.0],
      [-3.6860, -8.095, -11.50, 0.0],
      [-3.3895, -6.103, -6.20, 0.0]
    ],
    [
      [-4.6020, -15.720, -33.20, 0.0],
      [-4.0480, -10.420, -15.40, 0.0],
      [-3.7560, -7.950, -8.40, 0.0]
    ],
    [
      [-4.9220, -19.050, -41.50, 0.0],
      [-4.3710, -12.800, -19.50, 0.0],
      [-4.0820, -9.850, -10.80, 0.0]
    ]
  ],
  constant: [
    [
      [-3.43035, -6.5393, -16.786, -79.433],
      [-2.86154, -2.8903,  -4.234, -40.040],
      [-2.56677, -1.5384,  -2.809,   0.000]
    ],
    [
      [-3.89644, -10.9519, -33.527,  0.000],
      [-3.33613,  -6.1101,  -6.823,  0.000],
      [-3.04445,  -4.2412,  -2.720,  0.000]
    ],
    [
      [-4.29374, -14.4354, -33.195, 47.433],
      [-3.74066,  -8.5632, -10.852, 27.982],
      [-3.45218,  -6.2143,  -3.718,  0.000]
    ],
    [
      [-4.64332, -18.1031, -37.972,  0.000],
      [-4.09600, -11.2349, -11.175,  0.000],
      [-3.81020,  -8.3931,  -4.137,  0.000]
    ],
    [
      [-4.95756, -21.8883, -45.142,  0.000],
      [-4.41519, -14.0405, -12.575,  0.000],
      [-4.13157, -10.7417,  -3.784,  0.000]
    ],
    [
      [-5.24568, -25.6688, -57.737, 88.639],
      [-4.70693, -16.9178, -17.492, 60.007],
      [-4.42501, -13.1875,  -5.104, 27.877]
    ]
  ],
  trend: [
    [
      [-3.95877,  -9.0531, -28.428, -134.155],
      [-3.41049,  -4.3904,  -9.036,  -45.374],
      [-3.12705,  -2.5856,  -3.925,  -22.380]
    ],
    [
      [-4.32762, -15.4387, -35.679,    0.000],
      [-3.78057,  -9.5106, -12.074,    0.000],
      [-3.49631,  -7.0815,  -7.538,   21.892]
    ],
    [
      [-4.66305, -18.7688, -49.793,  104.244],
      [-4.11890, -11.8922, -19.031,   77.332],
      [-3.83511,  -9.0723,  -8.504,   35.403]
    ],
    [
      [-4.96940, -22.4694, -52.599,   51.314],
      [-4.42871, -14.5876, -18.228,   39.647],
      [-4.14633, -11.2500,  -9.873,   54.109]
    ],
    [
      [-5.25276, -26.2183, -59.631,   50.646],
      [-4.71537, -17.3569, -22.660,   91.359],
      [-4.43422, -13.6078, -10.238,   76.781]
    ],
    [
      [-5.51727, -29.9760, -75.222,  202.253],
      [-4.98228, -20.3050, -25.224,  132.030],
      [-4.70233, -16.1253,  -9.836,   94.272]
    ]
  ]
};

// MacKinnon (1994, JBES) asymptotic p-value surfaces for tau (t-statistics)
const MACKINNON_PTAU = {
  none: {
    max: [Infinity, 1.51, 0.86, 0.88, 1.05, 1.24],
    min: [-19.04, -19.62, -21.21, -23.25, -21.63, -25.74],
    star: [-1.04, -1.53, -2.68, -3.09, -3.07, -3.77],
    smallp: [
      [0.6344, 1.2378, 0.032496],
      [1.9129, 1.3857, 0.035322],
      [2.7648, 1.4502, 0.034186],
      [3.4336, 1.4835, 0.031900],
      [4.0999, 1.5533, 0.035900],
      [4.5388, 1.5344, 0.029807]
    ],
    largep: [
      [0.4797, 0.93557, -0.06999,  0.033066],
      [1.5578, 0.85580, -0.20830, -0.033549],
      [2.2268, 0.68093, -0.32362, -0.054448],
      [2.7654, 0.64502, -0.30811, -0.044946],
      [3.2684, 0.68051, -0.26778, -0.034972],
      [3.7268, 0.71670, -0.23648, -0.028288]
    ]
  },
  constant: {
    max: [2.74, 0.92, 0.55, 0.61, 0.79, 1.00],
    min: [-18.83, -18.86, -23.48, -28.07, -25.96, -23.27],
    star: [-1.61, -2.62, -3.13, -3.47, -3.78, -3.93],
    smallp: [
      [2.1659, 1.4412, 0.038269],
      [2.9200, 1.5012, 0.039796],
      [3.4699, 1.4856, 0.031640],
      [3.9673, 1.4777, 0.026315],
      [4.5509, 1.5338, 0.029545],
      [5.1399, 1.6036, 0.034445]
    ],
    largep: [
      [1.7339, 0.93202, -0.12745, -0.010368],
      [2.1945, 0.64695, -0.29198, -0.042377],
      [2.5893, 0.45168, -0.36529, -0.050074],
      [3.0387, 0.45452, -0.33666, -0.041921],
      [3.5049, 0.52098, -0.29158, -0.033468],
      [3.9489, 0.58933, -0.25359, -0.027210]
    ]
  },
  trend: {
    max: [0.70, 0.63, 0.71, 0.93, 1.19, 1.42],
    min: [-16.18, -21.15, -25.37, -26.63, -26.53, -26.18],
    star: [-2.89, -3.19, -3.50, -3.65, -3.80, -4.36],
    smallp: [
      [3.2512, 1.6047, 0.049588],
      [3.6646, 1.5419, 0.036448],
      [4.0983, 1.5173, 0.029898],
      [4.5844, 1.5338, 0.028796],
      [5.0722, 1.5634, 0.029472],
      [5.5300, 1.5914, 0.030392]
    ],
    largep: [
      [2.5261, 0.61654, -0.37956, -0.060285],
      [2.8500, 0.52720, -0.36622, -0.051695],
      [3.2210, 0.52550, -0.32685, -0.041501],
      [3.6520, 0.59758, -0.27483, -0.032081],
      [4.0712, 0.66428, -0.23464, -0.025460],
      [4.4735, 0.71757, -0.20681, -0.021196]
    ]
  }
};

// MacKinnon (1994, JBES) asymptotic p-value surfaces for z-statistics (PP Z(rho) & Phillips-Ouliaris z)
const MACKINNON_PZ = {
  none: {
    star: [-2.9, -8.7, -14.8, -20.9, -25.7, -30.5],
    smallp: [
      [0.0342, -0.6376, 0.00000, -0.03872],
      [1.3426, -0.7680, 0.00000, -0.04104],
      [3.8607, -2.4159, 0.51293, -0.09835],
      [6.1072, -3.7250, 0.85887, -0.13102],
      [7.7800, -4.4579, 1.00056, -0.14014],
      [4.0253, -0.8815, 0.00000, -0.04887]
    ],
    largep: [
      [0.4927, 0.69060, 0.132331, 0.0120990, 0.0],
      [1.5167, 0.46859, 0.042401, 0.0027939, 7.9601e-5],
      [2.2347, 0.39465, 0.022406, 0.0008746, 1.4239e-5],
      [2.8239, 0.36265, 0.016738, 0.0005408, 7.4490e-6],
      [3.3174, 0.33492, 0.012792, 0.0003416, 3.8940e-6],
      [3.7290, 0.30611, 0.009579, 0.0002087, 1.9430e-6]
    ]
  },
  constant: {
    star: [-8.9, -14.3, -19.5, -25.1, -29.6, -34.4],
    smallp: [
      [ 2.2142, -1.7863,  0.32828, -0.07727],
      [ 1.1662,  0.1814, -0.36707,  0.00000],
      [ 6.6584, -4.3486,  1.04705, -0.15011],
      [ 3.3249, -0.8456,  0.00000, -0.04818],
      [ 4.0356, -0.9306,  0.00000, -0.04776],
      [13.9959, -8.4314,  1.97411, -0.22234]
    ],
    largep: [
      [1.7170, 0.55243, 0.043463, 0.0016671, 0.0],
      [2.2394, 0.42377, 0.024320, 0.0009241, 4.364e-6],
      [2.7430, 0.36260, 0.015703, 0.0004612, 5.670e-6],
      [3.2280, 0.33399, 0.012319, 0.0003162, 3.482e-6],
      [3.6583, 0.30934, 0.009681, 0.0002111, 1.979e-6],
      [4.0379, 0.28735, 0.007694, 0.0001433, 1.146e-6]
    ]
  },
  trend: {
    star: [-15.0, -19.6, -25.3, -29.6, -31.8, -38.4],
    smallp: [
      [ 4.6476, -2.8932,  0.58320, -0.09990],
      [ 7.2453, -4.7021,  1.12700, -0.15665],
      [ 3.4893, -0.8914,  0.00000, -0.04755],
      [ 1.6604,  1.0375, -0.53377,  0.00000],
      [ 2.0060,  1.1197, -0.55315,  0.00000],
      [11.1626, -5.6858,  1.21479, -0.15428]
    ],
    largep: [
      [2.7117, 0.45731, 0.022868, 0.0006362, 5.000e-6],
      [3.0972, 0.40873, 0.018982, 0.0005796, 7.384e-6],
      [3.4594, 0.36326, 0.014284, 0.0003813, 4.325e-6],
      [3.8060, 0.32634, 0.010689, 0.0002402, 2.304e-6],
      [4.1402, 0.29867, 0.008323, 0.0001600, 1.315e-6],
      [4.4497, 0.27534, 0.006582, 0.0001089, 7.730e-7]
    ]
  }
};

function evalPolyAsc(coeffs, x) {
  let acc = 0;
  let xp = 1;
  for (let i = 0; i < coeffs.length; i++) {
    acc += coeffs[i] * xp;
    xp *= x;
  }
  return acc;
}

/**
 * MacKinnon (2010) finite-sample critical values (1%, 5%, 10%).
 * @param {"none"|"constant"|"trend"} deterministic
 * @param {number} nObs - Effective sample size (Infinity for asymptotic)
 * @param {number} m - Number of I(1) variables (1 for Unit Root, 2..6 for Cointegration)
 */
export function mackinnonCriticalValues(deterministic = "constant", nObs = Infinity, m = 1) {
  const detKey = MACKINNON_CRIT_2010[deterministic] ? deterministic : "constant";
  const mIdx = Math.max(0, Math.min(5, Math.floor(m || 1) - 1));
  const rows = MACKINNON_CRIT_2010[detKey][mIdx];
  const invT = Number.isFinite(nObs) && nObs > 0 ? 1 / nObs : 0;

  return {
    cv1: evalPolyAsc(rows[0], invT),
    cv5: evalPolyAsc(rows[1], invT),
    cv10: evalPolyAsc(rows[2], invT)
  };
}

/**
 * MacKinnon (1994, 1996) approximate one-sided p-value for tau (t-stat).
 * Includes finite-sample scaling adjustment toward MacKinnon (2010) critical values when nObs is finite.
 */
export function mackinnonPValue(tauStat, deterministic = "constant", nObs = Infinity, m = 1) {
  if (!Number.isFinite(tauStat)) return NaN;
  const detKey = MACKINNON_PTAU[deterministic] ? deterministic : "constant";
  const mIdx = Math.max(0, Math.min(5, Math.floor(m || 1) - 1));
  const tbl = MACKINNON_PTAU[detKey];

  // Adjust tau slightly for finite-sample shift (MacKinnon 1996 finite-sample alignment)
  let statAdj = tauStat;
  if (Number.isFinite(nObs) && nObs >= 10 && nObs < 1e6) {
    const cvFin = mackinnonCriticalValues(detKey, nObs, m);
    const cvInf = mackinnonCriticalValues(detKey, Infinity, m);
    // Linear shift matching exact 1%-5%-10% finite-sample curve
    const slope = (cvInf.cv1 - cvInf.cv10) / (cvFin.cv1 - cvFin.cv10);
    if (Number.isFinite(slope) && slope > 0.5 && slope < 1.5) {
      statAdj = cvInf.cv5 + (tauStat - cvFin.cv5) * slope;
    }
  }

  if (statAdj > tbl.max[mIdx]) return 1.0;
  if (statAdj < tbl.min[mIdx]) return 0.0;

  const coeffs = statAdj <= tbl.star[mIdx] ? tbl.smallp[mIdx] : tbl.largep[mIdx];
  const z = evalPolyAsc(coeffs, statAdj);
  const p = normalCDF(z);
  return Math.max(0, Math.min(1, p));
}

/**
 * MacKinnon (1994) approximate one-sided p-value for Z(rho) / Phillips-Ouliaris z-statistic.
 */
export function mackinnonZPValue(zStat, deterministic = "constant", m = 1) {
  if (!Number.isFinite(zStat)) return NaN;
  const detKey = MACKINNON_PZ[deterministic] ? deterministic : "constant";
  const mIdx = Math.max(0, Math.min(5, Math.floor(m || 1) - 1));
  const tbl = MACKINNON_PZ[detKey];

  if (zStat >= 8.0) return 1.0;
  if (zStat <= -1000) return 0.0;

  let probit;
  if (zStat <= tbl.star[mIdx]) {
    const u = Math.log(Math.max(-zStat, 1e-12));
    probit = evalPolyAsc(tbl.smallp[mIdx], u);
  } else {
    probit = evalPolyAsc(tbl.largep[mIdx], zStat);
  }
  const p = normalCDF(probit);
  return Math.max(0, Math.min(1, p));
}

/* ============================================================================
 * 7. CORRELOGRAM ENGINE (ACF, PACF DURBIN-LEVINSON, LJUNG-BOX Q)
 *    Matches EViews, SPSS, Minitab, JASP, R (acf/pacf/Box.test)
 * ========================================================================== */

export function computeCorrelogram(values, maxLag = null) {
  const T = values.length;
  if (T < 4) return { n: T, maxLag: 0, seWhiteNoise: NaN, rows: [] };

  const defaultLag = Math.min(Math.max(1, Math.floor(T / 3)), 36);
  const K = maxLag ? Math.max(1, Math.min(Math.floor(maxLag), T - 2)) : defaultLag;

  let mean = 0;
  for (let i = 0; i < T; i++) mean += values[i];
  mean /= T;

  const centered = new Float64Array(T);
  let c0 = 0;
  for (let i = 0; i < T; i++) {
    const d = values[i] - mean;
    centered[i] = d;
    c0 += d * d;
  }

  if (c0 <= 1e-24) return { n: T, maxLag: 0, seWhiteNoise: NaN, rows: [] };

  const acf = new Array(K + 1).fill(0);
  acf[0] = 1;
  for (let k = 1; k <= K; k++) {
    let ck = 0;
    for (let t = k; t < T; t++) ck += centered[t] * centered[t - k];
    acf[k] = ck / c0;
  }

  // Durbin-Levinson exact recursion for PACF
  const pacf = new Array(K + 1).fill(0);
  let phiPrev = [];
  let vPrev = 1;

  for (let k = 1; k <= K; k++) {
    let num = acf[k];
    for (let j = 1; j < k; j++) num -= phiPrev[j - 1] * acf[k - j];
    const phiKK = Math.abs(vPrev) > 1e-15 ? Math.max(-0.999999, Math.min(0.999999, num / vPrev)) : 0;
    pacf[k] = phiKK;

    const phiCurr = new Array(k);
    for (let j = 1; j < k; j++) {
      phiCurr[j - 1] = phiPrev[j - 1] - phiKK * phiPrev[k - 1 - j];
    }
    phiCurr[k - 1] = phiKK;
    vPrev = Math.max(1e-15, vPrev * (1 - phiKK * phiKK));
    phiPrev = phiCurr;
  }

  const seWhiteNoise = 1 / Math.sqrt(T);
  const rows = [];
  let qSum = 0;
  let bartlettSum = 0;

  for (let k = 1; k <= K; k++) {
    const r = acf[k];
    qSum += (r * r) / (T - k);
    const qStat = T * (T + 2) * qSum;
    const qPValue = chiSquarePValue(qStat, k);
    const seBartlett = Math.sqrt((1 + 2 * bartlettSum) / T);
    bartlettSum += r * r;

    rows.push({
      lag: k,
      acf: r,
      pacf: pacf[k],
      seWhiteNoise,
      seBartlett,
      qStat,
      qPValue
    });
  }

  return { n: T, maxLag: K, seWhiteNoise, ciBound95: 1.959963984540054 * seWhiteNoise, rows };
}

/* ============================================================================
 * 8. TIME SERIES RESIDUAL DIAGNOSTICS (BG-LM, ARCH-LM, JARQUE-BERA, DW)
 * ========================================================================== */

export function computeTsResidualDiagnostics(X, residuals, options = {}) {
  const { bgOrder = 2, archOrder = 1 } = options;
  const n = residuals.length;
  const k = X?.[0]?.length ?? 0;

  // 1. Jarque-Bera Normality
  const desc = computeSeriesDescriptives(residuals);
  const jb = {
    skewness: desc.skewness,
    kurtosis: desc.kurtosis,
    stat: desc.jbStat,
    pValue: desc.jbPValue
  };

  // 2. Breusch-Godfrey Serial Correlation LM Test (EViews / STATA zero-fill pre-sample)
  let bg = { order: bgOrder, lmStat: NaN, lmPValue: NaN, fStat: NaN, fPValue: NaN, df1: bgOrder, df2: NaN };
  if (X && n > k + bgOrder + 2 && bgOrder >= 1) {
    const Xbg = new Array(n);
    for (let i = 0; i < n; i++) {
      const row = new Array(k + bgOrder);
      for (let j = 0; j < k; j++) row[j] = X[i][j];
      for (let p = 1; p <= bgOrder; p++) {
        row[k + p - 1] = i - p >= 0 ? residuals[i - p] : 0;
      }
      Xbg[i] = row;
    }
    const bgFit = fitTsOls(Xbg, residuals, { hasConstant: false });
    if (bgFit.ok) {
      let sumE2 = 0;
      for (let i = 0; i < n; i++) sumE2 += residuals[i] * residuals[i];
      const r2Aux = sumE2 > 1e-24 ? Math.max(0, 1 - bgFit.rss / sumE2) : 0;
      const lmStat = n * r2Aux;
      const lmPValue = chiSquarePValue(lmStat, bgOrder);
      const lagIndices = Array.from({ length: bgOrder }, (_, idx) => k + idx);
      const fRes = computeSubsetFTest(bgFit, lagIndices);
      bg = {
        order: bgOrder,
        lmStat,
        lmPValue,
        fStat: fRes.fStat,
        fPValue: fRes.pValue,
        df1: bgOrder,
        df2: bgFit.dfResid
      };
    }
  }

  // 3. Engle's ARCH-LM Heteroskedasticity Test
  let arch = { order: archOrder, lmStat: NaN, lmPValue: NaN, fStat: NaN, fPValue: NaN, df1: archOrder, df2: NaN };
  if (n > archOrder + 4 && archOrder >= 1) {
    const nArch = n - archOrder;
    const e2 = residuals.map((e) => e * e);
    const yArch = new Array(nArch);
    const Xarch = new Array(nArch);
    for (let i = 0; i < nArch; i++) {
      const t = archOrder + i;
      yArch[i] = e2[t];
      const row = new Array(1 + archOrder);
      row[0] = 1;
      for (let q = 1; q <= archOrder; q++) row[q] = e2[t - q];
      Xarch[i] = row;
    }
    const archFit = fitTsOls(Xarch, yArch, { hasConstant: true });
    if (archFit.ok && Number.isFinite(archFit.r2)) {
      const lmStat = nArch * Math.max(0, archFit.r2);
      arch = {
        order: archOrder,
        lmStat,
        lmPValue: chiSquarePValue(lmStat, archOrder),
        fStat: archFit.fStat,
        fPValue: archFit.fPValue,
        df1: archOrder,
        df2: archFit.dfResid
      };
    }
  }

  return { jb, bg, arch };
}

/* ============================================================================
 * 9. RE-EXPORTS OF CORE LINEAR ALGEBRA / DISTRIBUTIONS FOR SUB-MODULES
 * ========================================================================== */

export {
  dot,
  transpose,
  matMul,
  matVecMul,
  invertMatrix,
  solveLinear,
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  chiSquarePValue,
  fPValue
};
