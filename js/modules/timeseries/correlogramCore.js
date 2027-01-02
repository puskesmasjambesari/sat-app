/**
 * correlogramCore.js — Univariate & Panel Correlogram Engine for SAT
 * ------------------------------------------------------------------
 * Parity targets: EViews 13, SPSS, JASP, STATA 17 MP (`corrgram`, `wntestb`,
 * `wntestq`, `xcorr`), R (`acf`/`pacf`/`ccf`/`Box.test`), Python (`statsmodels`).
 *
 * Features:
 *  1. Univariate Detailed Correlogram:
 *     - Sample ACF & exact Durbin-Levinson PACF
 *     - 3 SE band methods: White-Noise (±z/√T), Bartlett MA(k-1) [SPSS default],
 *       Finite-Sample Independence [SPSS]
 *     - Ljung-Box Q & Box-Pierce Q_BP with exact Chi-square p-values
 *  2. McLeod-Li Squared-Series Correlogram (ARCH / volatility clustering)
 *  3. Bartlett's Cumulative Periodogram White-Noise Test (STATA `wntestb` parity)
 *  4. Cross-Correlogram / CCF (leads & lags k = -K..+K, EViews `X, Y(±i)` convention)
 *  5. Multi-Transform Comparison Matrix (Level, 1st Diff, 2nd Diff × Raw & optional ln)
 *  6. Advance Gap-Aware Panel Correlogram:
 *     - Respects strict entity boundaries & chronological time gaps
 *     - 3 Demeaning options: Within-Entity, Two-Way (Entity + Time), Overall
 *     - Entity-Clustered Robust SE, z-stat & p-value for Panel ACF
 *     - Cross-Section ACF Dispersion Summary (Mean, SD, Min, Median, Max, % Sig)
 *     - Panel Squared-Series (ARCH) & Panel Cross-Correlogram (CCF)
 *
 * 100% Vanilla JS ES6+ (Web Worker safe, zero DOM references).
 */

import {
  normalCDF,
  normalQuantile,
  chiSquarePValue
} from "../../core/math/distributions.js";

import {
  differenceSeries,
  seasonalDifferenceSeries
} from "./tsCore.js";

/* ============================================================================
 * INTERNAL HELPERS
 * ========================================================================== */

function getZCritical(ciLevel = 95) {
  const cl = Number(ciLevel);
  const clamped = Number.isFinite(cl) ? Math.max(50, Math.min(99.9, cl)) : 95;
  return normalQuantile(0.5 + clamped / 200);
}

/**
 * Exact Durbin-Levinson recursion mapping ACF[1..K] -> PACF[1..K].
 */
function durbinLevinsonPacf(acf, K) {
  const pacf = new Array(K + 1).fill(0);
  let phiPrev = [];
  let vPrev = 1;

  for (let k = 1; k <= K; k++) {
    let num = acf[k];
    for (let j = 1; j < k; j++) num -= phiPrev[j - 1] * acf[k - j];
    const phiKK = Math.abs(vPrev) > 1e-15
      ? Math.max(-0.999999, Math.min(0.999999, num / vPrev))
      : 0;
    pacf[k] = phiKK;

    const phiCurr = new Array(k);
    for (let j = 1; j < k; j++) {
      phiCurr[j - 1] = phiPrev[j - 1] - phiKK * phiPrev[k - 1 - j];
    }
    phiCurr[k - 1] = phiKK;
    vPrev = Math.max(1e-15, vPrev * (1 - phiKK * phiKK));
    phiPrev = phiCurr;
  }

  return pacf;
}

function kolmogorovSurvivalP(b) {
  if (!Number.isFinite(b) || b <= 1e-8) return 1.0;
  let sum = 0;
  for (let r = 1; r <= 100; r++) {
    const term = 2 * (r % 2 === 1 ? 1 : -1) * Math.exp(-2 * r * r * b * b);
    sum += term;
    if (Math.abs(term) < 1e-12) break;
  }
  return Math.max(0, Math.min(1, sum));
}

function quantileSorted(sorted, q) {
  if (sorted.length === 0) return NaN;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

/* ============================================================================
 * 1. UNIVARIATE DETAILED CORRELOGRAM (ACF, PACF, SE MODES, LJUNG-BOX & BOX-PIERCE)
 * ========================================================================== */

export function computeDetailedCorrelogram(values, options = {}) {
  const {
    maxLag = null,
    seMethod = "white-noise", // "white-noise" (EViews/R) | "bartlett" (SPSS MA) | "independence" (SPSS finite)
    ciLevel = 95,
    seasonalPeriod = 0
  } = options;

  const T = values?.length ?? 0;
  if (T < 4) {
    return {
      ok: false,
      error: "At least 4 observations are required to compute a correlogram.",
      n: T,
      maxLag: 0,
      rows: []
    };
  }

  const defaultLag = Math.min(Math.max(1, Math.floor(T / 3)), 36);
  const K = maxLag !== null && maxLag !== undefined && maxLag !== ""
    ? Math.max(1, Math.min(Math.floor(Number(maxLag)), T - 2))
    : defaultLag;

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

  if (c0 <= 1e-24) {
    return {
      ok: false,
      error: "Series has zero variance (constant values); autocorrelations are undefined.",
      n: T,
      maxLag: 0,
      rows: []
    };
  }

  const acf = new Array(K + 1).fill(0);
  acf[0] = 1;
  for (let k = 1; k <= K; k++) {
    let ck = 0;
    for (let t = k; t < T; t++) ck += centered[t] * centered[t - k];
    acf[k] = ck / c0;
  }

  const pacf = durbinLevinsonPacf(acf, K);
  const zCrit = getZCritical(ciLevel);
  const seWhiteNoise = 1 / Math.sqrt(T);
  const pacfBound = zCrit * seWhiteNoise;
  const sPer = Number(seasonalPeriod) >= 2 ? Math.floor(Number(seasonalPeriod)) : 0;

  const rows = [];
  let lbSum = 0;
  let bpSum = 0;
  let bartlettSum = 0;

  for (let k = 1; k <= K; k++) {
    const r = acf[k];
    const p = pacf[k];

    const seBartlett = Math.sqrt((1 + 2 * bartlettSum) / T);
    const seIndependence = Math.sqrt(Math.max(1e-18, (T - k) / (T * (T + 2))));
    bartlettSum += r * r;

    const acfSe = seMethod === "bartlett"
      ? seBartlett
      : seMethod === "independence"
        ? seIndependence
        : seWhiteNoise;

    const acfBound = zCrit * acfSe;

    lbSum += (r * r) / (T - k);
    bpSum += r * r;

    const qLb = T * (T + 2) * lbSum;
    const pLb = chiSquarePValue(qLb, k);
    const qBp = T * bpSum;
    const pBp = chiSquarePValue(qBp, k);

    rows.push({
      lag: k,
      acf: r,
      pacf: p,
      acfSe,
      pacfSe: seWhiteNoise,
      acfBound,
      pacfBound,
      acfSignificant: Math.abs(r) > acfBound,
      pacfSignificant: Math.abs(p) > pacfBound,
      isSeasonalLag: sPer >= 2 && k % sPer === 0,
      qStat: qLb,
      qPValue: pLb,
      bpStat: qBp,
      bpPValue: pBp
    });
  }

  return {
    ok: true,
    n: T,
    maxLag: K,
    seMethod,
    ciLevel: Number(ciLevel) || 95,
    zCrit,
    seWhiteNoise,
    ciBoundWhiteNoise: pacfBound,
    seasonalPeriod: sPer,
    rows
  };
}

/* ============================================================================
 * 2. SQUARED-SERIES CORRELOGRAM (MCLEOD-LI Q^2 / ARCH DETECTION)
 * ========================================================================== */

export function computeSquaredCorrelogram(values, options = {}) {
  const T = values?.length ?? 0;
  if (T < 5) {
    return { ok: false, error: "At least 5 observations are required for squared-series correlogram.", n: T, rows: [] };
  }
  let mean = 0;
  for (let i = 0; i < T; i++) mean += values[i];
  mean /= T;

  const sq = new Array(T);
  for (let i = 0; i < T; i++) {
    const d = values[i] - mean;
    sq[i] = d * d;
  }

  const res = computeDetailedCorrelogram(sq, options);
  return { ...res, isSquared: true };
}

/* ============================================================================
 * 3. BARTLETT'S CUMULATIVE PERIODOGRAM WHITE-NOISE TEST (STATA `wntestb`)
 * ========================================================================== */

export function computeBartlettWhiteNoiseTest(values, ciLevel = 95) {
  const T = values?.length ?? 0;
  if (T < 8) {
    return { ok: false, error: "At least 8 observations are required for Bartlett's periodogram test." };
  }

  // Cap direct DFT length cleanly for extreme series (> 4096) to keep worker instant
  const nUse = Math.min(T, 4096);
  let mean = 0;
  for (let i = 0; i < nUse; i++) mean += values[i];
  mean /= nUse;

  const x = new Float64Array(nUse);
  let sumSq = 0;
  for (let i = 0; i < nUse; i++) {
    const d = values[i] - mean;
    x[i] = d;
    sumSq += d * d;
  }
  if (sumSq <= 1e-24) {
    return { ok: false, error: "Series has zero variance." };
  }

  const q = Math.floor((nUse - 1) / 2);
  if (q < 3) {
    return { ok: false, error: "Insufficient Fourier frequencies for Bartlett's test." };
  }

  // Compute periodogram I(w_j) for j = 1..q using exact trigonometric recurrence
  const periodogram = new Float64Array(q);
  let totalPower = 0;
  const twoPiOverN = (2 * Math.PI) / nUse;

  for (let j = 1; j <= q; j++) {
    const w = twoPiOverN * j;
    const cosW = Math.cos(w);
    const sinW = Math.sin(w);
    let c = 1;
    let s = 0;
    let re = 0;
    let im = 0;
    for (let t = 0; t < nUse; t++) {
      const xt = x[t];
      re += xt * c;
      im -= xt * s;
      const cNext = c * cosW - s * sinW;
      const sNext = s * cosW + c * sinW;
      c = cNext;
      s = sNext;
    }
    const pwr = re * re + im * im;
    periodogram[j - 1] = pwr;
    totalPower += pwr;
  }

  if (totalPower <= 1e-24) {
    return { ok: false, error: "Zero spectral power." };
  }

  // Cumulative normalized periodogram U_k and exact 1-sample KS statistic over m = q - 1 interior points
  const m = q - 1;
  const cumCurve = new Array(q);
  let acc = 0;
  let maxD = 0;
  let maxFreqIdx = 1;

  for (let k = 1; k <= q; k++) {
    acc += periodogram[k - 1];
    const u = acc / totalPower;
    const freq = k / nUse;
    cumCurve[k - 1] = { k, freq, expected: k / q, cumPower: u };

    if (k <= m) {
      const dPlus = Math.abs(k / m - u);
      const dMinus = Math.abs(u - (k - 1) / m);
      const d = Math.max(dPlus, dMinus);
      if (d > maxD) {
        maxD = d;
        maxFreqIdx = k;
      }
    }
  }

  const bStat = Math.sqrt(m) * maxD;
  const pValue = kolmogorovSurvivalP(bStat);

  // Critical Kolmogorov band offset for cumulative periodogram plot
  const alpha = 1 - (Number(ciLevel) || 95) / 100;
  const ksCrit = alpha <= 0.01 ? 1.6276 : alpha >= 0.10 ? 1.2239 : 1.3581;
  const bandHalfWidth = ksCrit / Math.sqrt(m);

  return {
    ok: true,
    n: nUse,
    nFrequencies: q,
    mInterior: m,
    dStat: maxD,
    bStat,
    pValue,
    maxFreq: maxFreqIdx / nUse,
    ciLevel: Number(ciLevel) || 95,
    bandHalfWidth,
    cumCurve
  };
}

/* ============================================================================
 * 4. UNIFIED WHITE-NOISE PORTMANTEAU SUMMARY
 * ========================================================================== */

export function computeWhiteNoiseSummary(values, options = {}) {
  const corr = computeDetailedCorrelogram(values, options);
  const sq = computeSquaredCorrelogram(values, options);
  const bart = computeBartlettWhiteNoiseTest(values, options.ciLevel || 95);

  const lastRow = corr.ok && corr.rows.length > 0 ? corr.rows[corr.rows.length - 1] : null;
  const lastSq = sq.ok && sq.rows.length > 0 ? sq.rows[sq.rows.length - 1] : null;

  return {
    ok: corr.ok,
    maxLag: corr.maxLag || 0,
    ljungBox: lastRow ? { stat: lastRow.qStat, df: lastRow.lag, pValue: lastRow.qPValue } : null,
    boxPierce: lastRow ? { stat: lastRow.bpStat, df: lastRow.lag, pValue: lastRow.bpPValue } : null,
    mcleodLi: lastSq ? { stat: lastSq.qStat, df: lastSq.lag, pValue: lastSq.qPValue } : null,
    bartlett: bart.ok ? bart : null
  };
}

/* ============================================================================
 * 5. CROSS-CORRELOGRAM / CCF (LEADS & LAGS k = -K..+K, EVIEWS PARITY)
 *    At k < 0 (lag -i): Corr(X_t, Y_{t+k}) = Corr(X_t, Y_{t-i}) [Y lags X]
 *    At k = 0:          Corr(X_t, Y_t)
 *    At k > 0 (lead +i): Corr(X_t, Y_{t+k})                     [Y leads X]
 * ========================================================================== */

export function computeCrossCorrelogram(xValues, yValues, options = {}) {
  const {
    xName = "X",
    yName = "Y",
    maxLag = null,
    ciLevel = 95
  } = options;

  const T = Math.min(xValues?.length ?? 0, yValues?.length ?? 0);
  if (T < 6) {
    return { ok: false, error: "At least 6 common observations are required for Cross-Correlogram.", n: T, rows: [] };
  }

  const defaultLag = Math.min(Math.max(1, Math.floor(T / 3)), 24);
  const K = maxLag !== null && maxLag !== undefined && maxLag !== ""
    ? Math.max(1, Math.min(Math.floor(Number(maxLag)), T - 3))
    : defaultLag;

  let mx = 0;
  let my = 0;
  for (let i = 0; i < T; i++) {
    mx += xValues[i];
    my += yValues[i];
  }
  mx /= T;
  my /= T;

  const dx = new Float64Array(T);
  const dy = new Float64Array(T);
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < T; i++) {
    dx[i] = xValues[i] - mx;
    dy[i] = yValues[i] - my;
    sxx += dx[i] * dx[i];
    syy += dy[i] * dy[i];
  }

  const denom = Math.sqrt(sxx * syy);
  if (denom <= 1e-24) {
    return { ok: false, error: "One or both series have zero variance.", n: T, rows: [] };
  }

  const zCrit = getZCritical(ciLevel);
  const se = 1 / Math.sqrt(T);
  const bound = zCrit * se;

  const rows = [];
  const eviewsPairedRows = [];
  let sumSqLag = 0;
  let sumSqLead = 0;

  for (let k = -K; k <= K; k++) {
    let num = 0;
    if (k >= 0) {
      // Corr(X_t, Y_{t+k}) for t = 0..T-1-k
      for (let t = 0; t < T - k; t++) num += dx[t] * dy[t + k];
    } else {
      // k = -i -> Corr(X_t, Y_{t-i}) for t = i..T-1
      const i = -k;
      for (let t = i; t < T; t++) num += dx[t] * dy[t - i];
    }
    const r = num / denom;
    rows.push({
      lag: k,
      ccf: r,
      se,
      bound,
      significant: Math.abs(r) > bound
    });
  }

  // Also construct EViews-style paired table: i = 0..K with Lag Corr(X_t, Y_{t-i}) & Lead Corr(X_t, Y_{t+i})
  for (let i = 0; i <= K; i++) {
    const rLag = rows[K - i].ccf;
    const rLead = rows[K + i].ccf;
    if (i > 0) {
      sumSqLag += (rLag * rLag) / (T - i);
      sumSqLead += (rLead * rLead) / (T - i);
    }
    eviewsPairedRows.push({
      i,
      rLag,
      rLead,
      sigLag: Math.abs(rLag) > bound,
      sigLead: Math.abs(rLead) > bound
    });
  }

  const qLag = T * (T + 2) * sumSqLag;
  const qLead = T * (T + 2) * sumSqLead;

  return {
    ok: true,
    xName,
    yName,
    n: T,
    maxLag: K,
    ciLevel: Number(ciLevel) || 95,
    se,
    bound,
    rows,
    eviewsPairedRows,
    qLag: { stat: qLag, df: K, pValue: chiSquarePValue(qLag, K) },
    qLead: { stat: qLead, df: K, pValue: chiSquarePValue(qLead, K) }
  };
}

/* ============================================================================
 * 6. MULTI-TRANSFORM COMPARISON MATRIX (LEVEL, 1ST DIFF, 2ND DIFF × RAW / LN)
 * ========================================================================== */

export function computeMultiTransformCorrelograms(rawLevelValues, options = {}) {
  const {
    includeLog = false,
    seasonalDiff = false,
    seasonalPeriod = 4,
    maxLag = null,
    seMethod = "white-noise",
    ciLevel = 95
  } = options;

  const scales = [{ key: "raw", label: "Original", vals: rawLevelValues }];

  if (includeLog) {
    const canLog = rawLevelValues.every((v) => Number.isFinite(v) && v > 0);
    if (canLog) {
      scales.push({ key: "ln", label: "ln(Series)", vals: rawLevelValues.map((v) => Math.log(v)) });
    } else {
      scales.push({
        key: "ln",
        label: "ln(Series)",
        vals: null,
        error: "Skipped ln(Series): contains non-positive values (<= 0)."
      });
    }
  }

  const diffLevels = [
    { order: 0, key: "d0", label: "Level" },
    { order: 1, key: "d1", label: "1st Difference" },
    { order: 2, key: "d2", label: "2nd Difference" }
  ];

  const panels = [];
  for (const sc of scales) {
    if (!sc.vals) {
      panels.push({
        scaleKey: sc.key,
        scaleLabel: sc.label,
        diffOrder: 0,
        title: `${sc.label} — Unavailable`,
        ok: false,
        error: sc.error
      });
      continue;
    }

    let base = sc.vals.slice();
    if (seasonalDiff && seasonalPeriod >= 2) {
      base = seasonalDifferenceSeries(base, seasonalPeriod);
    }

    for (const dl of diffLevels) {
      const ser = differenceSeries(base, dl.order);
      const corr = computeDetailedCorrelogram(ser, {
        maxLag,
        seMethod,
        ciLevel,
        seasonalPeriod: seasonalDiff ? seasonalPeriod : 0
      });
      panels.push({
        scaleKey: sc.key,
        scaleLabel: sc.label,
        diffOrder: dl.order,
        diffLabel: dl.label,
        title: includeLog ? `${sc.label} — ${dl.label}` : dl.label,
        ...corr
      });
    }
  }

  return panels;
}

/* ============================================================================
 * 7. ADVANCE GAP-AWARE PANEL CORRELOGRAM (WITHIN / TWO-WAY / OVERALL + ROBUST SE)
 * ========================================================================== */

function demeanPanelValues(panel, demeanMode = "within") {
  // Build global chronological integer index for gap-aware lag matching
  const timeKeyToPos = new Map();
  panel.timeKeys.forEach((tk, idx) => timeKeyToPos.set(tk, idx));

  const flat = [];
  for (let i = 0; i < panel.units.length; i++) {
    const u = panel.units[i];
    for (let k = 0; k < u.values.length; k++) {
      flat.push({
        unitIdx: i,
        pos: timeKeyToPos.get(u.times[k]),
        val: u.values[k]
      });
    }
  }

  const N = panel.units.length;
  const nObs = flat.length;
  if (nObs === 0) return { unitMaps: [], totalObs: 0 };

  const work = flat.map((r) => r.val);

  if (demeanMode === "overall") {
    let mean = 0;
    for (let idx = 0; idx < nObs; idx++) mean += work[idx];
    mean /= nObs;
    for (let idx = 0; idx < nObs; idx++) work[idx] -= mean;
  } else if (demeanMode === "within") {
    const sums = new Float64Array(N);
    const cnts = new Int32Array(N);
    for (let idx = 0; idx < nObs; idx++) {
      sums[flat[idx].unitIdx] += work[idx];
      cnts[flat[idx].unitIdx]++;
    }
    for (let idx = 0; idx < nObs; idx++) {
      const ui = flat[idx].unitIdx;
      work[idx] -= sums[ui] / cnts[ui];
    }
  } else {
    // Two-Way Demeaning (Entity + Time) via exact alternating projections (handles unbalanced panels cleanly)
    const Tlen = panel.timeKeys.length;
    for (let iter = 0; iter < 20; iter++) {
      const uSum = new Float64Array(N);
      const uCnt = new Int32Array(N);
      for (let idx = 0; idx < nObs; idx++) {
        uSum[flat[idx].unitIdx] += work[idx];
        uCnt[flat[idx].unitIdx]++;
      }
      let maxDelta = 0;
      for (let idx = 0; idx < nObs; idx++) {
        const m = uSum[flat[idx].unitIdx] / uCnt[flat[idx].unitIdx];
        work[idx] -= m;
        if (Math.abs(m) > maxDelta) maxDelta = Math.abs(m);
      }

      const tSum = new Float64Array(Tlen);
      const tCnt = new Int32Array(Tlen);
      for (let idx = 0; idx < nObs; idx++) {
        tSum[flat[idx].pos] += work[idx];
        tCnt[flat[idx].pos]++;
      }
      for (let idx = 0; idx < nObs; idx++) {
        const m = tSum[flat[idx].pos] / tCnt[flat[idx].pos];
        work[idx] -= m;
        if (Math.abs(m) > maxDelta) maxDelta = Math.abs(m);
      }
      if (maxDelta < 1e-12) break;
    }
  }

  const unitMaps = Array.from({ length: N }, (_, i) => ({
    label: panel.units[i].label,
    posMap: new Map(),
    positions: []
  }));

  for (let idx = 0; idx < nObs; idx++) {
    const r = flat[idx];
    unitMaps[r.unitIdx].posMap.set(r.pos, work[idx]);
    unitMaps[r.unitIdx].positions.push(r.pos);
  }

  return { unitMaps, totalObs: nObs };
}

export function computePanelCorrelogram(panel, options = {}) {
  const {
    maxLag = null,
    demeanMode = "within", // "within" | "twoway" | "overall"
    ciLevel = 95,
    includeDispersion = false
  } = options;

  if (!panel || panel.N < 2 || panel.maxT < 4) {
    return {
      ok: false,
      error: "Panel correlogram requires at least 2 entities and T >= 4 periods.",
      rows: []
    };
  }

  const defaultLag = Math.min(Math.max(1, Math.floor(panel.maxT / 2)), 16);
  const K = maxLag !== null && maxLag !== undefined && maxLag !== ""
    ? Math.max(1, Math.min(Math.floor(Number(maxLag)), panel.maxT - 2))
    : defaultLag;

  const { unitMaps, totalObs } = demeanPanelValues(panel, demeanMode);
  const N = unitMaps.length;

  // Entity-level S0_i = sum_t y_{it}^2
  const bUnit = new Float64Array(N);
  let totalS0 = 0;
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (const v of unitMaps[i].posMap.values()) s += v * v;
    bUnit[i] = s;
    totalS0 += s;
  }

  if (totalS0 <= 1e-24) {
    return { ok: false, error: "Demeaned panel series has zero variance.", rows: [] };
  }

  const acf = new Array(K + 1).fill(0);
  acf[0] = 1;

  const lagMeta = [];
  const zCrit = getZCritical(ciLevel);

  for (let k = 1; k <= K; k++) {
    const aUnit = new Float64Array(N);
    let totalSk = 0;
    let totalPairs = 0;
    const entityRhos = [];

    for (let i = 0; i < N; i++) {
      const pm = unitMaps[i].posMap;
      let ak = 0;
      let cnt = 0;
      for (const pos of unitMaps[i].positions) {
        if (pm.has(pos - k)) {
          ak += pm.get(pos) * pm.get(pos - k);
          cnt++;
        }
      }
      aUnit[i] = ak;
      totalSk += ak;
      totalPairs += cnt;

      if (includeDispersion && cnt >= 3 && bUnit[i] > 1e-24) {
        const rI = ak / bUnit[i];
        const seI = 1 / Math.sqrt(pm.size);
        entityRhos.push({ rho: rI, sig: Math.abs(rI) > zCrit * seI });
      }
    }

    const rK = totalPairs > 0 ? totalSk / totalS0 : 0;
    acf[k] = rK;

    // Entity-Clustered Robust Variance via Influence Function: psi_i = a_{ik} - r_k * b_i
    let sumPsi2 = 0;
    for (let i = 0; i < N; i++) {
      const psi = aUnit[i] - rK * bUnit[i];
      sumPsi2 += psi * psi;
    }
    const seCluster = N > 1
      ? Math.sqrt((N / (N - 1)) * sumPsi2) / totalS0
      : NaN;
    const zRobust = Number.isFinite(seCluster) && seCluster > 1e-18 ? rK / seCluster : NaN;
    const pRobust = Number.isFinite(zRobust) ? 2 * (1 - normalCDF(Math.abs(zRobust))) : NaN;

    let disp = null;
    if (includeDispersion && entityRhos.length > 0) {
      const vals = entityRhos.map((e) => e.rho).sort((a, b) => a - b);
      const meanR = vals.reduce((a, b) => a + b, 0) / vals.length;
      const varR = vals.length > 1
        ? vals.reduce((acc, v) => acc + (v - meanR) * (v - meanR), 0) / (vals.length - 1)
        : 0;
      const pctSig = entityRhos.filter((e) => e.sig).length / entityRhos.length;
      disp = {
        nUnits: vals.length,
        mean: meanR,
        sd: Math.sqrt(Math.max(0, varR)),
        min: vals[0],
        median: quantileSorted(vals, 0.5),
        max: vals[vals.length - 1],
        pctSig
      };
    }

    lagMeta.push({ k, rK, totalPairs, seCluster, zRobust, pRobust, disp });
  }

  const pacf = durbinLevinsonPacf(acf, K);
  const sePooled = 1 / Math.sqrt(totalObs);
  const pooledBound = zCrit * sePooled;

  const rows = [];
  const dispersionRows = [];
  let lbSum = 0;
  let bpSum = 0;

  for (let idx = 0; idx < lagMeta.length; idx++) {
    const m = lagMeta[idx];
    const r = m.rK;
    const p = pacf[m.k];
    const effPairs = Math.max(1, m.totalPairs);

    lbSum += (r * r) / effPairs;
    bpSum += r * r;

    // Panel Ljung-Box Q using exact effective lag pairs M_k
    const qLb = totalObs * (totalObs + 2) * lbSum;
    const pLb = chiSquarePValue(qLb, m.k);
    const qBp = totalObs * bpSum;
    const pBp = chiSquarePValue(qBp, m.k);

    rows.push({
      lag: m.k,
      pairs: m.totalPairs,
      acf: r,
      pacf: p,
      acfSe: sePooled,
      pacfSe: sePooled,
      acfBound: pooledBound,
      pacfBound: pooledBound,
      acfSignificant: Math.abs(r) > pooledBound,
      pacfSignificant: Math.abs(p) > pooledBound,
      seCluster: m.seCluster,
      zRobust: m.zRobust,
      pRobust: m.pRobust,
      qStat: qLb,
      qPValue: pLb,
      bpStat: qBp,
      bpPValue: pBp
    });

    if (m.disp) {
      dispersionRows.push({ lag: m.k, ...m.disp });
    }
  }

  return {
    ok: true,
    n: totalObs,
    nUnits: N,
    minT: panel.minT,
    maxT: panel.maxT,
    isBalanced: panel.isBalanced,
    demeanMode,
    maxLag: K,
    ciLevel: Number(ciLevel) || 95,
    zCrit,
    seWhiteNoise: sePooled,
    ciBoundWhiteNoise: pooledBound,
    rows,
    dispersionRows
  };
}

/* ============================================================================
 * 8. PANEL SQUARED-SERIES (ARCH) & PANEL CROSS-CORRELOGRAM (CCF)
 * ========================================================================== */

export function computePanelSquaredCorrelogram(panel, options = {}) {
  const { demeanMode = "within" } = options;
  const { unitMaps } = demeanPanelValues(panel, demeanMode);

  const sqUnits = panel.units.map((u, i) => {
    const pm = unitMaps[i].posMap;
    const newVals = new Array(u.values.length);
    const newMap = new Map();
    const posList = unitMaps[i].positions;
    for (let k = 0; k < u.values.length; k++) {
      const dm = pm.get(posList[k]);
      const sqv = dm * dm;
      newVals[k] = sqv;
      newMap.set(u.times[k], sqv);
    }
    return { ...u, values: newVals, timeValueMap: newMap };
  });

  return computePanelCorrelogram({ ...panel, units: sqUnits }, {
    ...options,
    includeDispersion: false
  });
}

export function computePanelCrossCorrelogram(panelX, panelY, options = {}) {
  const {
    maxLag = null,
    demeanMode = "within",
    ciLevel = 95
  } = options;

  if (!panelX || !panelY || panelX.N < 2 || panelY.N < 2) {
    return { ok: false, error: "Panel Cross-Correlogram requires >= 2 common entities.", rows: [] };
  }

  const dmX = demeanPanelValues(panelX, demeanMode);
  const dmY = demeanPanelValues(panelY, demeanMode);

  // Align entities by ID and times by common time keys
  const mapXById = new Map();
  panelX.units.forEach((u, idx) => {
    const tMap = new Map();
    for (let k = 0; k < u.times.length; k++) {
      tMap.set(u.times[k], dmX.unitMaps[idx].posMap.get(dmX.unitMaps[idx].positions[k]));
    }
    mapXById.set(u.id, tMap);
  });

  const mapYById = new Map();
  panelY.units.forEach((u, idx) => {
    const tMap = new Map();
    for (let k = 0; k < u.times.length; k++) {
      tMap.set(u.times[k], dmY.unitMaps[idx].posMap.get(dmY.unitMaps[idx].positions[k]));
    }
    mapYById.set(u.id, tMap);
  });

  const timeKeyToPos = new Map();
  const unionTimes = Array.from(new Set([...panelX.timeKeys, ...panelY.timeKeys]));
  unionTimes.forEach((tk, idx) => timeKeyToPos.set(tk, idx));

  const commonEntities = panelX.units
    .map((u) => u.id)
    .filter((id) => mapYById.has(id));

  if (commonEntities.length < 2) {
    return { ok: false, error: "Fewer than 2 matching entities between the two panel series.", rows: [] };
  }

  const unitPosX = [];
  const unitPosY = [];
  let sxx = 0;
  let syy = 0;
  let totalCommonObs = 0;

  for (const eid of commonEntities) {
    const mx = mapXById.get(eid);
    const my = mapYById.get(eid);
    const px = new Map();
    const py = new Map();
    for (const [tk, vx] of mx.entries()) {
      if (my.has(tk)) {
        const vy = my.get(tk);
        const pos = timeKeyToPos.get(tk);
        px.set(pos, vx);
        py.set(pos, vy);
        sxx += vx * vx;
        syy += vy * vy;
        totalCommonObs++;
      }
    }
    unitPosX.push(px);
    unitPosY.push(py);
  }

  const denom = Math.sqrt(sxx * syy);
  if (totalCommonObs < 8 || denom <= 1e-24) {
    return { ok: false, error: "Insufficient common observations or zero variance for Panel CCF.", rows: [] };
  }

  const maxT = Math.min(panelX.maxT, panelY.maxT);
  const defaultLag = Math.min(Math.max(1, Math.floor(maxT / 2)), 12);
  const K = maxLag !== null && maxLag !== undefined && maxLag !== ""
    ? Math.max(1, Math.min(Math.floor(Number(maxLag)), maxT - 2))
    : defaultLag;

  const zCrit = getZCritical(ciLevel);
  const se = 1 / Math.sqrt(totalCommonObs);
  const bound = zCrit * se;

  const rows = [];
  for (let k = -K; k <= K; k++) {
    let num = 0;
    let pairs = 0;
    for (let i = 0; i < commonEntities.length; i++) {
      const px = unitPosX[i];
      const py = unitPosY[i];
      for (const [pos, vx] of px.entries()) {
        if (py.has(pos + k)) {
          num += vx * py.get(pos + k);
          pairs++;
        }
      }
    }
    const r = pairs > 0 ? num / denom : 0;
    rows.push({
      lag: k,
      pairs,
      ccf: r,
      se,
      bound,
      significant: Math.abs(r) > bound
    });
  }

  const eviewsPairedRows = [];
  let sumSqLag = 0;
  let sumSqLead = 0;
  for (let i = 0; i <= K; i++) {
    const rLag = rows[K - i].ccf;
    const rLead = rows[K + i].ccf;
    if (i > 0) {
      sumSqLag += (rLag * rLag) / Math.max(1, rows[K - i].pairs);
      sumSqLead += (rLead * rLead) / Math.max(1, rows[K + i].pairs);
    }
    eviewsPairedRows.push({
      i,
      rLag,
      rLead,
      sigLag: Math.abs(rLag) > bound,
      sigLead: Math.abs(rLead) > bound
    });
  }

  return {
    ok: true,
    xName: panelX.name,
    yName: panelY.name,
    n: totalCommonObs,
    nUnits: commonEntities.length,
    maxLag: K,
    ciLevel: Number(ciLevel) || 95,
    se,
    bound,
    rows,
    eviewsPairedRows,
    qLag: { stat: totalCommonObs * (totalCommonObs + 2) * sumSqLag, df: K, pValue: chiSquarePValue(totalCommonObs * (totalCommonObs + 2) * sumSqLag, K) },
    qLead: { stat: totalCommonObs * (totalCommonObs + 2) * sumSqLead, df: K, pValue: chiSquarePValue(totalCommonObs * (totalCommonObs + 2) * sumSqLead, K) }
  };
}
