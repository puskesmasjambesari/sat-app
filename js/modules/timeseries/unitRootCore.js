/**
 * unitRootCore.js — Univariate Unit Root & Stationarity Engine for SAT
 * --------------------------------------------------------------------
 * Implements EViews, STATA, R (urca/tseries), Python (statsmodels/arch),
 * SPSS, Minitab, and SAS parity tests:
 *  1. Augmented Dickey-Fuller (ADF) — SIC/AIC/HQIC/MAIC/MSIC/Sequential-t/Fixed
 *  2. Phillips-Perron (PP) — Z(t) & Z(rho) with Bartlett/Parzen/QS + NW/Andrews
 *  3. KPSS — Level & Trend stationarity with interpolated p-value
 *  4. ERS DF-GLS — GLS detrending with MacKinnon / ERS finite-sample CVs
 *  5. ERS Point-Optimal (P_T) — AR spectral GLS / Kernel LRV
 *  6. Ng-Perron (2001) — MZ_alpha, MZ_t, MSB, MP_T
 *  7. Breakpoint Unit Root — Zivot-Andrews (IO) & Perron-Vogelsang (AO), Models A/B/C
 *  8. Variance Ratio — Lo-MacKinlay (1988) & Chow-Denning (1993) Joint Max |z|
 *  9. HEGY Seasonal Unit Root — Quarterly (s=4) & Monthly (s=12, Beaulieu-Miron)
 * 10. All-Levels Integration Summary Matrix (Level, 1st Diff, 2nd Diff)
 *
 * 100% Vanilla JS ES6+ (Web Worker safe, zero DOM references).
 */

import {
  normalCDF,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

import {
  fitTsOls,
  computeSubsetFTest,
  computeModifiedInfoCriteria,
  computeSchwertMaxLag,
  computeLongRunVariance,
  computeSpectralArLrv,
  mackinnonCriticalValues,
  mackinnonPValue,
  mackinnonZPValue,
  computeTsResidualDiagnostics,
  differenceSeries
} from "./tsCore.js";

/* ============================================================================
 * INTERNAL HELPERS (DETERMINISTIC BUILDERS, GLS DETRENDING, INTERPOLATION)
 * ========================================================================== */

function interpolateByInvT(tableRows, T) {
  // tableRows: [{ T: 50, cv1, cv5, cv10 }, ..., { T: Infinity, cv1, cv5, cv10 }]
  if (!Number.isFinite(T) || T >= 1e5) {
    const last = tableRows[tableRows.length - 1];
    return { cv1: last.cv1, cv5: last.cv5, cv10: last.cv10 };
  }
  const invT = 1 / Math.max(T, 10);
  // Sort ascending by invT (Infinity first -> invT = 0)
  const pts = tableRows
    .map((r) => ({ invT: Number.isFinite(r.T) ? 1 / r.T : 0, cv1: r.cv1, cv5: r.cv5, cv10: r.cv10 }))
    .sort((a, b) => a.invT - b.invT);

  if (invT <= pts[0].invT) {
    return { cv1: pts[0].cv1, cv5: pts[0].cv5, cv10: pts[0].cv10 };
  }
  const last = pts[pts.length - 1];
  if (invT >= last.invT) {
    // Mild linear extrapolation from last two knots
    const prev = pts[pts.length - 2];
    const frac = (invT - prev.invT) / (last.invT - prev.invT);
    const clamped = Math.min(frac, 2.0);
    return {
      cv1: prev.cv1 + clamped * (last.cv1 - prev.cv1),
      cv5: prev.cv5 + clamped * (last.cv5 - prev.cv5),
      cv10: prev.cv10 + clamped * (last.cv10 - prev.cv10)
    };
  }

  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    if (invT >= a.invT && invT <= b.invT) {
      const w = (invT - a.invT) / (b.invT - a.invT);
      return {
        cv1: a.cv1 + w * (b.cv1 - a.cv1),
        cv5: a.cv5 + w * (b.cv5 - a.cv5),
        cv10: a.cv10 + w * (b.cv10 - a.cv10)
      };
    }
  }
  return { cv1: last.cv1, cv5: last.cv5, cv10: last.cv10 };
}

/**
 * GLS quasi-differencing & detrending (Elliott, Rothenberg & Stock 1996).
 * cBar = -7.0 for constant, -13.5 for constant + trend.
 */
export function glsDetrendSeries(y, deterministic = "constant") {
  const T = y.length;
  const isTrend = deterministic === "trend";
  const cBar = isTrend ? -13.5 : -7.0;
  const alphaBar = 1 + cBar / T;

  const yAlpha = new Array(T);
  const zAlpha = new Array(T);

  yAlpha[0] = y[0];
  zAlpha[0] = isTrend ? [1, 1] : [1];

  for (let t = 1; t < T; t++) {
    yAlpha[t] = y[t] - alphaBar * y[t - 1];
    const z1 = 1 - alphaBar;
    if (isTrend) {
      const z2 = (t + 1) - alphaBar * t;
      zAlpha[t] = [z1, z2];
    } else {
      zAlpha[t] = [z1];
    }
  }

  const fitAlpha = fitTsOls(zAlpha, yAlpha, { hasConstant: false });
  if (!fitAlpha.ok) {
    return { ok: false, error: "GLS detrending regression failed." };
  }

  const detrended = new Array(T);
  for (let t = 0; t < T; t++) {
    let trendVal = fitAlpha.beta[0];
    if (isTrend) trendVal += fitAlpha.beta[1] * (t + 1);
    detrended[t] = y[t] - trendVal;
  }

  // Also compute S(1) for ERS Point-Optimal
  const yOne = new Array(T);
  const zOne = new Array(T);
  yOne[0] = y[0];
  zOne[0] = isTrend ? [1, 1] : [1];
  for (let t = 1; t < T; t++) {
    yOne[t] = y[t] - y[t - 1];
    zOne[t] = isTrend ? [0, 1] : [0];
  }
  const fitOne = fitTsOls(zOne, yOne, { hasConstant: false });

  return {
    ok: true,
    cBar,
    alphaBar,
    psiHat: fitAlpha.beta,
    detrended,
    sAlpha: fitAlpha.rss,
    sOne: fitOne.ok ? fitOne.rss : NaN
  };
}

/**
 * Build ADF regression matrices for a given lag p and start index.
 * delta y_t = gamma * y_{t-1} + sum_{j=1}^p delta_j * delta y_{t-j} + d_t' * phi + e_t
 */
function buildAdfRegressionData(y, p, deterministic = "constant", startIdx = null) {
  const T = y.length;
  const start = startIdx !== null ? startIdx : p + 1;
  const nEff = T - start;
  if (nEff <= p + 3) return null;

  const hasConst = deterministic === "constant" || deterministic === "trend";
  const hasTrend = deterministic === "trend";

  const termNames = ["Y(-1)"];
  for (let j = 1; j <= p; j++) termNames.push(`D(Y(-${j}))`);
  if (hasConst) termNames.push("C");
  if (hasTrend) termNames.push("@TREND");

  const yDep = new Array(nEff);
  const X = new Array(nEff);

  for (let i = 0; i < nEff; i++) {
    const t = start + i;
    yDep[i] = y[t] - y[t - 1];
    const row = [y[t - 1]];
    for (let j = 1; j <= p; j++) {
      row.push(y[t - j] - y[t - j - 1]);
    }
    if (hasConst) row.push(1);
    if (hasTrend) row.push(t); // EViews @TREND starts at 0 for obs 1 -> t for index t
    X[i] = row;
  }

  return { X, yDep, termNames, nEff, hasConst };
}

/**
 * Select optimal lag p in [0, maxLag] for ADF or DF-GLS.
 * Supports SIC (EViews default), AIC, HQIC, MAIC, MSIC, MHQIC, Sequential t-stat, and Fixed.
 */
function selectAdfLag(y, options = {}) {
  const {
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    tThreshold = 1.645,
    lagSampleMode = "eviews" // "eviews" (available sample) or "common" (fixed T - maxLag - 1)
  } = options;

  const T = y.length;
  const autoMax = computeSchwertMaxLag(T, "long");
  const pMax = maxLag === null || maxLag === undefined || maxLag === ""
    ? autoMax
    : Math.max(0, Math.min(Math.floor(Number(maxLag)), Math.max(0, Math.floor((T - 6) / 3))));

  if (lagSelection === "fixed") {
    const pFix = Math.max(0, Math.min(Math.floor(Number(fixedLag) || 0), Math.max(0, T - 6)));
    const reg = buildAdfRegressionData(y, pFix, deterministic, null);
    if (!reg) return { ok: false, error: "Insufficient observations for specified lag." };
    const fit = fitTsOls(reg.X, reg.yDep, { hasConstant: reg.hasConst, termNames: reg.termNames });
    return { ok: fit.ok, selectedLag: pFix, maxLag: pFix, fit, reg, lagTable: [] };
  }

  // Sequential general-to-specific t-statistic (Ng & Perron 1995 / EViews t-statistic)
  if (lagSelection === "tstat") {
    const lagTable = [];
    for (let p = pMax; p >= 0; p--) {
      const startIdx = lagSampleMode === "common" ? pMax + 1 : null;
      const reg = buildAdfRegressionData(y, p, deterministic, startIdx);
      if (!reg) continue;
      const fit = fitTsOls(reg.X, reg.yDep, { hasConstant: reg.hasConst, termNames: reg.termNames });
      if (!fit.ok) continue;
      const lastLagT = p > 0 ? Math.abs(fit.tStats[p]) : Infinity;
      lagTable.push({ lag: p, aic: fit.aic, sic: fit.sic, hqic: fit.hqic, lastLagAbsT: p > 0 ? lastLagT : NaN });
      if (p === 0 || (Number.isFinite(lastLagT) && lastLagT >= tThreshold)) {
        // Re-estimate on full available sample if common was only used for comparison
        const finalReg = buildAdfRegressionData(y, p, deterministic, null);
        const finalFit = fitTsOls(finalReg.X, finalReg.yDep, { hasConstant: finalReg.hasConst, termNames: finalReg.termNames });
        return { ok: finalFit.ok, selectedLag: p, maxLag: pMax, fit: finalFit, reg: finalReg, lagTable };
      }
    }
    return { ok: false, error: "Lag selection failed." };
  }

  // Information Criteria: AIC, SIC, HQIC, MAIC, MSIC, MHQIC
  const isModified = lagSelection === "maic" || lagSelection === "msic" || lagSelection === "mhqic";
  // Modified IC mathematically requires a common sample across all candidate lags (Perron & Qu 2007)
  const useCommonSample = isModified || lagSampleMode === "common";
  const commonStart = pMax + 1;

  // For MAIC/MSIC on series with deterministic terms, OLS-detrend y for consistent tau_T(k) (Perron & Qu 2007)
  let yForTau = y;
  if (isModified && deterministic !== "none") {
    const Xdet = y.map((_, t) => (deterministic === "trend" ? [1, t] : [1]));
    const detFit = fitTsOls(Xdet, y, { hasConstant: true });
    if (detFit.ok) yForTau = detFit.residuals;
  }

  let bestP = 0;
  let bestScore = Infinity;
  const lagTable = [];

  for (let p = 0; p <= pMax; p++) {
    const reg = buildAdfRegressionData(y, p, deterministic, useCommonSample ? commonStart : null);
    if (!reg) continue;
    const fit = fitTsOls(reg.X, reg.yDep, { hasConstant: reg.hasConst, termNames: reg.termNames });
    if (!fit.ok) continue;

    let score;
    let mic = { maic: NaN, msic: NaN, mhqic: NaN };

    if (isModified) {
      let sumY2 = 0;
      for (let t = commonStart; t < T; t++) sumY2 += yForTau[t - 1] * yForTau[t - 1];
      const s2k = fit.rss / reg.nEff;
      const alphaHat = fit.beta[0];
      const tauK = s2k > 1e-24 ? (alphaHat * alphaHat * sumY2) / s2k : 0;
      mic = computeModifiedInfoCriteria(fit.rss, reg.nEff, p, tauK);
      score = lagSelection === "msic" ? mic.msic : lagSelection === "mhqic" ? mic.mhqic : mic.maic;
    } else if (lagSelection === "aic") {
      score = fit.aic;
    } else if (lagSelection === "hqic") {
      score = fit.hqic;
    } else {
      score = fit.sic;
    }

    lagTable.push({ lag: p, aic: fit.aic, sic: fit.sic, hqic: fit.hqic, maic: mic.maic, msic: mic.msic });

    if (Number.isFinite(score) && score < bestScore) {
      bestScore = score;
      bestP = p;
    }
  }

  const finalReg = buildAdfRegressionData(y, bestP, deterministic, null);
  if (!finalReg) return { ok: false, error: "Final ADF regression failed." };
  const finalFit = fitTsOls(finalReg.X, finalReg.yDep, {
    hasConstant: finalReg.hasConst,
    termNames: finalReg.termNames
  });

  return {
    ok: finalFit.ok,
    selectedLag: bestP,
    maxLag: pMax,
    fit: finalFit,
    reg: finalReg,
    lagTable
  };
}

/* ============================================================================
 * 1. AUGMENTED DICKEY-FULLER (ADF) TEST
 * ========================================================================== */

export function runAdfTest(values, options = {}) {
  const {
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    tThreshold = 1.645,
    lagSampleMode = "eviews",
    includeDiagnostics = false,
    bgOrder = 2,
    archOrder = 1,
    mVars = 1 // 1 for unit root, 2..6 when reused by Engle-Granger cointegration
  } = options;

  if (!values || values.length < 8) {
    return { ok: false, test: "ADF", error: "At least 8 observations are required for ADF." };
  }

  const sel = selectAdfLag(values, {
    deterministic,
    lagSelection,
    maxLag,
    fixedLag,
    tThreshold,
    lagSampleMode
  });
  if (!sel.ok) {
    return { ok: false, test: "ADF", error: sel.error || "ADF estimation failed." };
  }

  const { fit, reg, selectedLag, maxLag: pMax, lagTable } = sel;
  const stat = fit.tStats[0];
  const cvs = mackinnonCriticalValues(deterministic, reg.nEff, mVars);
  const pValue = mackinnonPValue(stat, deterministic, reg.nEff, mVars);

  const diagnostics = includeDiagnostics
    ? computeTsResidualDiagnostics(reg.X, fit.residuals, { bgOrder, archOrder })
    : null;

  return {
    ok: true,
    test: "ADF",
    stat,
    pValue,
    cv1: cvs.cv1,
    cv5: cvs.cv5,
    cv10: cvs.cv10,
    selectedLag,
    maxLag: pMax,
    nEff: reg.nEff,
    deterministic,
    lagSelection,
    auxReg: fit,
    diagnostics,
    lagTable
  };
}

/* ============================================================================
 * 2. PHILLIPS-PERRON (PP) TEST — Z(t) & Z(rho)
 * ========================================================================== */

export function runPpTest(values, options = {}) {
  const {
    deterministic = "constant",
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false,
    includeDiagnostics = false,
    bgOrder = 2,
    archOrder = 1,
    mVars = 1 // 1 for unit root, 2..6 when reused by Phillips-Ouliaris cointegration
  } = options;

  if (!values || values.length < 8) {
    return { ok: false, test: "PP", error: "At least 8 observations are required for Phillips-Perron." };
  }

  const reg = buildAdfRegressionData(values, 0, deterministic, 1);
  if (!reg) return { ok: false, test: "PP", error: "Insufficient observations for PP regression." };

  const fit = fitTsOls(reg.X, reg.yDep, { hasConstant: reg.hasConst, termNames: reg.termNames });
  if (!fit.ok) return { ok: false, test: "PP", error: fit.error };

  const lrv = computeLongRunVariance(fit.residuals, {
    kernel,
    bandwidthMethod,
    fixedBandwidth,
    prewhiten,
    demean: false
  });

  const T = reg.nEff;
  const gammaHat = fit.beta[0];
  const seGamma = fit.se[0];
  const tGamma = fit.tStats[0];
  const sU = fit.sigma;
  const sU2 = fit.s2;

  // Exact Phillips-Perron (1988) / EViews / STATA formulas
  const zT = tGamma * Math.sqrt(lrv.gamma0 / lrv.omega2)
    - (T * seGamma * (lrv.omega2 - lrv.gamma0)) / (2 * Math.sqrt(lrv.omega2) * sU);

  const zRho = T * gammaHat
    - ((T * T * seGamma * seGamma) / sU2) * (0.5 * (lrv.omega2 - lrv.gamma0));

  const cvs = mackinnonCriticalValues(deterministic, T, mVars);
  const pValue = mackinnonPValue(zT, deterministic, T, mVars);
  const zRhoPValue = mackinnonZPValue(zRho, deterministic, mVars);

  const diagnostics = includeDiagnostics
    ? computeTsResidualDiagnostics(reg.X, fit.residuals, { bgOrder, archOrder })
    : null;

  return {
    ok: true,
    test: "PP",
    stat: zT,
    zT,
    zRho,
    pValue,
    zRhoPValue,
    cv1: cvs.cv1,
    cv5: cvs.cv5,
    cv10: cvs.cv10,
    nEff: T,
    deterministic,
    lrv,
    auxReg: fit,
    diagnostics
  };
}

/* ============================================================================
 * 3. KPSS STATIONARITY TEST (H0: STATIONARY)
 * ========================================================================== */

// KPSS (1992) & Hobijn et al. (1998) asymptotic upper-tail quantile grid for smooth p-value interpolation
const KPSS_QUANTILE_GRID = {
  constant: [
    { p: 0.99, q: 0.025 }, { p: 0.95, q: 0.036 }, { p: 0.90, q: 0.046 },
    { p: 0.75, q: 0.072 }, { p: 0.50, q: 0.119 }, { p: 0.25, q: 0.209 },
    { p: 0.10, q: 0.347 }, { p: 0.05, q: 0.463 }, { p: 0.025, q: 0.574 },
    { p: 0.01, q: 0.739 }, { p: 0.005, q: 0.869 }, { p: 0.001, q: 1.168 }
  ],
  trend: [
    { p: 0.99, q: 0.018 }, { p: 0.95, q: 0.024 }, { p: 0.90, q: 0.029 },
    { p: 0.75, q: 0.041 }, { p: 0.50, q: 0.059 }, { p: 0.25, q: 0.085 },
    { p: 0.10, q: 0.119 }, { p: 0.05, q: 0.146 }, { p: 0.025, q: 0.176 },
    { p: 0.01, q: 0.216 }, { p: 0.005, q: 0.248 }, { p: 0.001, q: 0.324 }
  ]
};

function interpolateKpssPValue(stat, typeKey) {
  if (!Number.isFinite(stat) || stat < 0) return NaN;
  const grid = KPSS_QUANTILE_GRID[typeKey] || KPSS_QUANTILE_GRID.constant;
  if (stat <= grid[0].q) return grid[0].p;
  const last = grid[grid.length - 1];
  if (stat >= last.q) return last.p;

  for (let i = 0; i < grid.length - 1; i++) {
    const a = grid[i];
    const b = grid[i + 1];
    if (stat >= a.q && stat <= b.q) {
      const w = (stat - a.q) / (b.q - a.q);
      // Log-linear interpolation on p gives smooth tail behavior
      return Math.exp(Math.log(a.p) + w * (Math.log(b.p) - Math.log(a.p)));
    }
  }
  return NaN;
}

export function runKpssTest(values, options = {}) {
  const {
    deterministic = "constant",
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false
  } = options;

  if (!values || values.length < 6) {
    return { ok: false, test: "KPSS", error: "At least 6 observations are required for KPSS." };
  }

  const T = values.length;
  const isTrend = deterministic === "trend";
  const typeKey = isTrend ? "trend" : "constant";
  const note = deterministic === "none"
    ? "KPSS requires an intercept; evaluated under Level stationarity (constant)."
    : null;

  const X = new Array(T);
  for (let t = 0; t < T; t++) {
    X[t] = isTrend ? [1, t] : [1];
  }
  const termNames = isTrend ? ["C", "@TREND"] : ["C"];

  const fit = fitTsOls(X, values, { hasConstant: true, termNames });
  if (!fit.ok) return { ok: false, test: "KPSS", error: fit.error };

  let partialSum = 0;
  let sumS2 = 0;
  for (let t = 0; t < T; t++) {
    partialSum += fit.residuals[t];
    sumS2 += partialSum * partialSum;
  }

  const lrv = computeLongRunVariance(fit.residuals, {
    kernel,
    bandwidthMethod,
    fixedBandwidth,
    prewhiten,
    demean: false
  });

  const stat = sumS2 / (T * T * lrv.omega2);
  const cvs = isTrend
    ? { cv1: 0.216, cv2_5: 0.176, cv5: 0.146, cv10: 0.119 }
    : { cv1: 0.739, cv2_5: 0.574, cv5: 0.463, cv10: 0.347 };

  const pValue = interpolateKpssPValue(stat, typeKey);

  return {
    ok: true,
    test: "KPSS",
    stat,
    pValue,
    cv1: cvs.cv1,
    cv2_5: cvs.cv2_5,
    cv5: cvs.cv5,
    cv10: cvs.cv10,
    nEff: T,
    deterministic: typeKey,
    lrv,
    auxReg: fit,
    note
  };
}

/* ============================================================================
 * 4. ERS DF-GLS TEST (ELLIOTT, ROTHENBERG & STOCK, 1996)
 * ========================================================================== */

// ERS (1996) Table 1C critical values for DF-GLS with constant + linear trend
const DFGLS_TREND_CVS = [
  { T: 50,       cv1: -3.77, cv5: -3.19, cv10: -2.89 },
  { T: 100,      cv1: -3.58, cv5: -3.03, cv10: -2.74 },
  { T: 200,      cv1: -3.46, cv5: -2.93, cv10: -2.64 },
  { T: Infinity, cv1: -3.48, cv5: -2.89, cv10: -2.57 }
];

export function runDfGlsTest(values, options = {}) {
  const {
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    tThreshold = 1.645,
    lagSampleMode = "eviews"
  } = options;

  if (!values || values.length < 10) {
    return { ok: false, test: "DF-GLS", error: "At least 10 observations are required for DF-GLS." };
  }

  const effDet = deterministic === "trend" ? "trend" : "constant";
  const note = deterministic === "none"
    ? "DF-GLS requires deterministic detrending; evaluated with Constant (c = -7)."
    : null;

  const gls = glsDetrendSeries(values, effDet);
  if (!gls.ok) return { ok: false, test: "DF-GLS", error: gls.error };

  const sel = selectAdfLag(gls.detrended, {
    deterministic: "none",
    lagSelection,
    maxLag,
    fixedLag,
    tThreshold,
    lagSampleMode
  });
  if (!sel.ok) return { ok: false, test: "DF-GLS", error: sel.error };

  const { fit, reg, selectedLag, maxLag: pMax } = sel;
  const stat = fit.tStats[0];

  let cvs;
  let pValue;
  if (effDet === "constant") {
    // Exact ERS Theorem 1: asymptotic & finite-sample distribution matches DF without constant
    cvs = mackinnonCriticalValues("none", reg.nEff, 1);
    pValue = mackinnonPValue(stat, "none", reg.nEff, 1);
  } else {
    cvs = interpolateByInvT(DFGLS_TREND_CVS, reg.nEff);
    pValue = NaN; // ERS trend p-value is evaluated via finite-sample critical values (matching EViews)
  }

  return {
    ok: true,
    test: "DF-GLS",
    stat,
    pValue,
    cv1: cvs.cv1,
    cv5: cvs.cv5,
    cv10: cvs.cv10,
    selectedLag,
    maxLag: pMax,
    nEff: reg.nEff,
    deterministic: effDet,
    cBar: gls.cBar,
    auxReg: fit,
    note
  };
}

/* ============================================================================
 * 5. ERS POINT-OPTIMAL (P_T) TEST (ELLIOTT, ROTHENBERG & STOCK, 1996)
 * ========================================================================== */

const ERS_PT_CVS = {
  constant: [
    { T: 50,       cv1: 1.87, cv5: 2.97, cv10: 3.91 },
    { T: 100,      cv1: 1.95, cv5: 3.11, cv10: 4.17 },
    { T: 200,      cv1: 1.91, cv5: 3.17, cv10: 4.33 },
    { T: Infinity, cv1: 1.99, cv5: 3.26, cv10: 4.48 }
  ],
  trend: [
    { T: 50,       cv1: 4.22, cv5: 5.72, cv10: 6.77 },
    { T: 100,      cv1: 4.26, cv5: 5.64, cv10: 6.79 },
    { T: 200,      cv1: 4.05, cv5: 5.66, cv10: 6.86 },
    { T: Infinity, cv1: 3.96, cv5: 5.62, cv10: 6.89 }
  ]
};

export function runErsPointOptimalTest(values, options = {}) {
  const {
    deterministic = "constant",
    spectralMethod = "ar-gls", // "ar-gls" (EViews default) | "kernel"
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false
  } = options;

  if (!values || values.length < 10) {
    return { ok: false, test: "ERS-PT", error: "At least 10 observations are required for ERS Point-Optimal." };
  }

  const effDet = deterministic === "trend" ? "trend" : "constant";
  const gls = glsDetrendSeries(values, effDet);
  if (!gls.ok || !Number.isFinite(gls.sOne)) {
    return { ok: false, test: "ERS-PT", error: "GLS detrending failed for ERS Point-Optimal." };
  }

  let omega2;
  let selectedLag = 0;
  let bandwidth = NaN;

  if (spectralMethod === "kernel") {
    const dy = differenceSeries(gls.detrended, 1);
    const lrv = computeLongRunVariance(dy, { kernel, bandwidthMethod, fixedBandwidth, prewhiten, demean: false });
    omega2 = lrv.omega2;
    bandwidth = lrv.bandwidth;
  } else {
    const sel = selectAdfLag(gls.detrended, {
      deterministic: "none",
      lagSelection,
      maxLag,
      fixedLag,
      lagSampleMode: "common"
    });
    selectedLag = sel.ok ? sel.selectedLag : 0;
    const sp = computeSpectralArLrv(gls.detrended, selectedLag, { dofAdjust: true });
    if (!sp.ok) return { ok: false, test: "ERS-PT", error: "AR spectral LRV estimation failed." };
    omega2 = sp.omega2;
  }

  const stat = (gls.sAlpha - gls.alphaBar * gls.sOne) / omega2;
  const cvs = interpolateByInvT(ERS_PT_CVS[effDet], values.length);

  return {
    ok: true,
    test: "ERS-PT",
    stat,
    cv1: cvs.cv1,
    cv5: cvs.cv5,
    cv10: cvs.cv10,
    nEff: values.length,
    deterministic: effDet,
    spectralMethod,
    selectedLag,
    bandwidth,
    omega2
  };
}

/* ============================================================================
 * 6. NG-PERRON (2001) MODIFIED UNIT ROOT TESTS (MZa, MZt, MSB, MPT)
 * ========================================================================== */

const NG_PERRON_CVS = {
  constant: {
    mza: { cv1: -13.8, cv5: -8.1,  cv10: -5.7  },
    mzt: { cv1: -2.58, cv5: -1.98, cv10: -1.62 },
    msb: { cv1: 0.174, cv5: 0.233, cv10: 0.275 },
    mpt: { cv1: 1.78,  cv5: 3.17,  cv10: 4.45  }
  },
  trend: {
    mza: { cv1: -23.8, cv5: -17.3, cv10: -14.2 },
    mzt: { cv1: -3.42, cv5: -2.91, cv10: -2.62 },
    msb: { cv1: 0.143, cv5: 0.168, cv10: 0.185 },
    mpt: { cv1: 4.03,  cv5: 5.48,  cv10: 6.67  }
  }
};

export function runNgPerronTest(values, options = {}) {
  const {
    deterministic = "constant",
    spectralMethod = "ar-gls", // "ar-gls" (EViews default) | "kernel"
    lagSelection = "maic",     // Ng-Perron (2001) recommends MAIC
    maxLag = null,
    fixedLag = 0,
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false
  } = options;

  if (!values || values.length < 10) {
    return { ok: false, test: "Ng-Perron", error: "At least 10 observations are required for Ng-Perron." };
  }

  const effDet = deterministic === "trend" ? "trend" : "constant";
  const gls = glsDetrendSeries(values, effDet);
  if (!gls.ok) return { ok: false, test: "Ng-Perron", error: gls.error };

  const yd = gls.detrended;
  const T = yd.length;

  let omega2;
  let selectedLag = 0;
  let bandwidth = NaN;

  if (spectralMethod === "kernel") {
    const dy = differenceSeries(yd, 1);
    const lrv = computeLongRunVariance(dy, { kernel, bandwidthMethod, fixedBandwidth, prewhiten, demean: false });
    omega2 = lrv.omega2;
    bandwidth = lrv.bandwidth;
  } else {
    const sel = selectAdfLag(yd, {
      deterministic: "none",
      lagSelection,
      maxLag,
      fixedLag,
      lagSampleMode: "common"
    });
    selectedLag = sel.ok ? sel.selectedLag : 0;
    const sp = computeSpectralArLrv(yd, selectedLag, { dofAdjust: true });
    if (!sp.ok) return { ok: false, test: "Ng-Perron", error: "AR spectral LRV estimation failed." };
    omega2 = sp.omega2;
  }

  let sumY2 = 0;
  for (let t = 1; t < T; t++) sumY2 += yd[t - 1] * yd[t - 1];
  const kappa = sumY2 / (T * T);
  const yEndTerm = (yd[T - 1] * yd[T - 1]) / T;

  const mza = (yEndTerm - omega2) / (2 * kappa);
  const msb = Math.sqrt(kappa / omega2);
  const mzt = mza * msb;

  const cBar = gls.cBar;
  const mpt = effDet === "trend"
    ? (cBar * cBar * kappa + (1 - cBar) * yEndTerm) / omega2
    : (cBar * cBar * kappa - cBar * yEndTerm) / omega2;

  return {
    ok: true,
    test: "Ng-Perron",
    mza,
    mzt,
    msb,
    mpt,
    cvs: NG_PERRON_CVS[effDet],
    nEff: T,
    deterministic: effDet,
    spectralMethod,
    selectedLag,
    bandwidth,
    omega2
  };
}

/* ============================================================================
 * 7. BREAKPOINT UNIT ROOT TEST: ZIVOT-ANDREWS (IO) & PERRON-VOGELSANG (AO)
 * ========================================================================== */

const BREAKPOINT_CVS = {
  // Zivot & Andrews (1992) Tables 2, 3, 4 (Innovational Outlier, min-t)
  io: {
    A: { cv1: -5.34, cv5: -4.80, cv10: -4.58 },
    B: { cv1: -4.93, cv5: -4.42, cv10: -4.11 },
    C: { cv1: -5.57, cv5: -5.08, cv10: -4.82 }
  },
  // Vogelsang & Perron (1998) / EViews Breakpoint AO (min-t, asymptotic)
  ao: {
    A: { cv1: -5.34, cv5: -4.85, cv10: -4.60 },
    B: { cv1: -4.93, cv5: -4.42, cv10: -4.11 },
    C: { cv1: -5.72, cv5: -5.18, cv10: -4.89 }
  }
};

function fitBreakpointCandidateIO(y, tb, p, breakModel) {
  const T = y.length;
  const start = p + 1;
  const nEff = T - start;
  if (nEff <= p + 6) return null;

  const yDep = new Array(nEff);
  const X = new Array(nEff);
  const termNames = ["Y(-1)", "C", "@TREND"];
  if (breakModel === "A" || breakModel === "C") termNames.push("DU(Tb)");
  if (breakModel === "B" || breakModel === "C") termNames.push("DT(Tb)");
  for (let j = 1; j <= p; j++) termNames.push(`D(Y(-${j}))`);

  const breakIndices = [];
  if (breakModel === "A") breakIndices.push(3);
  else if (breakModel === "B") breakIndices.push(3);
  else breakIndices.push(3, 4);

  for (let i = 0; i < nEff; i++) {
    const t = start + i;
    yDep[i] = y[t] - y[t - 1];
    const du = t > tb ? 1 : 0;
    const dt = t > tb ? (t - tb) : 0;
    const row = [y[t - 1], 1, t];
    if (breakModel === "A" || breakModel === "C") row.push(du);
    if (breakModel === "B" || breakModel === "C") row.push(dt);
    for (let j = 1; j <= p; j++) row.push(y[t - j] - y[t - j - 1]);
    X[i] = row;
  }

  const fit = fitTsOls(X, yDep, { hasConstant: true, termNames });
  if (!fit.ok) return null;

  let breakMetric;
  const fBreak = computeSubsetFTest(fit, breakIndices);
  const maxAbsBreakT = Math.max(...breakIndices.map((idx) => Math.abs(fit.tStats[idx] || 0)));
  breakMetric = { maxAbsBreakT, fBreak: fBreak.fStat };

  return { fit, nEff, alphaT: fit.tStats[0], ...breakMetric };
}

function fitBreakpointCandidateAO(y, tb, p, breakModel) {
  const T = y.length;
  // Step 1: Detrend y_t on C, @TREND, and break dummies
  const X1 = new Array(T);
  const breakIndices = [];
  if (breakModel === "A") breakIndices.push(2);
  else if (breakModel === "B") breakIndices.push(2);
  else breakIndices.push(2, 3);

  for (let t = 0; t < T; t++) {
    const du = t > tb ? 1 : 0;
    const dt = t > tb ? (t - tb) : 0;
    const row = [1, t];
    if (breakModel === "A" || breakModel === "C") row.push(du);
    if (breakModel === "B" || breakModel === "C") row.push(dt);
    X1[t] = row;
  }

  const step1 = fitTsOls(X1, y, { hasConstant: true });
  if (!step1.ok) return null;

  const yt = step1.residuals;
  const start = p + 1;
  const nEff = T - start;
  if (nEff <= 2 * p + 4) return null;

  // Step 2: ADF on detrended residual yt (plus impulse dummies D(Tb)_{t-j} for Models A & C)
  const includeImpulse = breakModel === "A" || breakModel === "C";
  const termNames = ["Y_tilde(-1)"];
  for (let j = 1; j <= p; j++) termNames.push(`D(Y_tilde(-${j}))`);
  if (includeImpulse) {
    for (let j = 0; j <= p; j++) termNames.push(`D(Tb-${j})`);
  }

  const yDep = new Array(nEff);
  const X2 = new Array(nEff);

  for (let i = 0; i < nEff; i++) {
    const t = start + i;
    yDep[i] = yt[t] - yt[t - 1];
    const row = [yt[t - 1]];
    for (let j = 1; j <= p; j++) row.push(yt[t - j] - yt[t - j - 1]);
    if (includeImpulse) {
      for (let j = 0; j <= p; j++) {
        row.push(t - j === tb + 1 ? 1 : 0);
      }
    }
    X2[i] = row;
  }

  const fit = fitTsOls(X2, yDep, { hasConstant: false, termNames });
  if (!fit.ok) return null;

  const fBreak = computeSubsetFTest(step1, breakIndices);
  const maxAbsBreakT = Math.max(...breakIndices.map((idx) => Math.abs(step1.tStats[idx] || 0)));

  return { fit, step1, nEff, alphaT: fit.tStats[0], maxAbsBreakT, fBreak: fBreak.fStat };
}

export function runBreakpointUnitRootTest(values, options = {}) {
  const {
    labels = null,
    breakType = "io",          // "io" (Zivot-Andrews) | "ao" (Perron-Vogelsang)
    breakModel = "C",          // "A" (Intercept), "B" (Trend), "C" (Both)
    breakSelection = "min-t",  // "min-t" | "max-abs-break-t" | "max-f"
    lagSelection = "sic",      // "sic" | "aic" | "tstat" | "fixed"
    maxLag = null,
    fixedLag = 0,
    trim = 0.15
  } = options;

  const T = values?.length ?? 0;
  if (T < 20) {
    return {
      ok: false,
      test: "Breakpoint",
      error: "At least 20 observations are required for Breakpoint / Zivot-Andrews unit root test."
    };
  }

  const modelKey = ["A", "B", "C"].includes(breakModel) ? breakModel : "C";
  const typeKey = breakType === "ao" ? "ao" : "io";
  const trimFrac = Math.max(0.05, Math.min(0.25, Number(trim) || 0.15));

  const autoMax = Math.min(computeSchwertMaxLag(T, "short"), Math.floor((T - 12) / 4));
  const pMax = maxLag === null || maxLag === undefined || maxLag === ""
    ? Math.max(0, autoMax)
    : Math.max(0, Math.min(Math.floor(Number(maxLag)), Math.max(0, Math.floor((T - 12) / 4))));

  const tbStart = Math.max(pMax + 4, Math.ceil(trimFrac * T));
  const tbEnd = Math.min(T - 4, Math.floor((1 - trimFrac) * T));

  if (tbEnd <= tbStart) {
    return { ok: false, test: "Breakpoint", error: "Sample too short for trimming window." };
  }

  const selectCandidateAtTb = (tb) => {
    const evalFn = typeKey === "ao" ? fitBreakpointCandidateAO : fitBreakpointCandidateIO;
    if (lagSelection === "fixed") {
      const pFix = Math.max(0, Math.min(Math.floor(Number(fixedLag) || 0), pMax));
      const res = evalFn(values, tb, pFix, modelKey);
      return res ? { ...res, lag: pFix } : null;
    }

    if (lagSelection === "tstat") {
      for (let p = pMax; p >= 0; p--) {
        const res = evalFn(values, tb, p, modelKey);
        if (!res) continue;
        if (p === 0) return { ...res, lag: 0 };
        // Locate last lagged diff coefficient index
        const lagOffset = typeKey === "io"
          ? (modelKey === "C" ? 5 : 4) + p - 1
          : p;
        const absT = Math.abs(res.fit.tStats[lagOffset] || 0);
        if (absT >= 1.645) return { ...res, lag: p };
      }
      return null;
    }

    // AIC or SIC
    let best = null;
    let bestScore = Infinity;
    for (let p = 0; p <= pMax; p++) {
      const res = evalFn(values, tb, p, modelKey);
      if (!res) continue;
      const sc = lagSelection === "aic" ? res.fit.aic : res.fit.sic;
      if (Number.isFinite(sc) && sc < bestScore) {
        bestScore = sc;
        best = { ...res, lag: p };
      }
    }
    return best;
  };

  let bestRes = null;
  let bestTb = -1;
  let bestCriterion = breakSelection === "min-t" ? Infinity : -Infinity;
  const sequentialPath = [];

  for (let tb = tbStart; tb <= tbEnd; tb++) {
    const cand = selectCandidateAtTb(tb);
    if (!cand || !Number.isFinite(cand.alphaT)) continue;

    sequentialPath.push({
      index: tb,
      obsNumber: tb + 1,
      label: labels && labels[tb] !== undefined ? String(labels[tb]) : String(tb + 1),
      tStat: cand.alphaT,
      lag: cand.lag
    });

    if (breakSelection === "max-abs-break-t") {
      if (cand.maxAbsBreakT > bestCriterion) {
        bestCriterion = cand.maxAbsBreakT;
        bestRes = cand;
        bestTb = tb;
      }
    } else if (breakSelection === "max-f") {
      if (cand.fBreak > bestCriterion) {
        bestCriterion = cand.fBreak;
        bestRes = cand;
        bestTb = tb;
      }
    } else {
      if (cand.alphaT < bestCriterion) {
        bestCriterion = cand.alphaT;
        bestRes = cand;
        bestTb = tb;
      }
    }
  }

  if (!bestRes) {
    return { ok: false, test: "Breakpoint", error: "Breakpoint grid search failed to converge." };
  }

  const cvs = BREAKPOINT_CVS[typeKey][modelKey];

  return {
    ok: true,
    test: typeKey === "io" ? "Zivot-Andrews (IO)" : "Perron-Vogelsang (AO)",
    stat: bestRes.alphaT,
    cv1: cvs.cv1,
    cv5: cvs.cv5,
    cv10: cvs.cv10,
    breakIndex: bestTb,
    breakObsNumber: bestTb + 1,
    breakLabel: labels && labels[bestTb] !== undefined ? String(labels[bestTb]) : String(bestTb + 1),
    breakFraction: bestTb / T,
    breakType: typeKey,
    breakModel: modelKey,
    breakSelection,
    selectedLag: bestRes.lag,
    maxLag: pMax,
    nEff: bestRes.nEff,
    trim: trimFrac,
    auxReg: bestRes.fit,
    sequentialPath
  };
}

/* ============================================================================
 * 8. VARIANCE RATIO TEST — LO-MACKINLAY (1988) & CHOW-DENNING (1993)
 * ========================================================================== */

export function runVarianceRatioTest(values, options = {}) {
  const {
    periods = [2, 4, 8, 16],
    unbiased = true
  } = options;

  const T = values?.length ?? 0;
  if (T < 10) {
    return { ok: false, test: "VarianceRatio", error: "At least 10 observations are required for Variance Ratio." };
  }

  // First differences r_t = y_t - y_{t-1} (n = T - 1 increments)
  const n = T - 1;
  const r = new Array(n);
  for (let i = 0; i < n; i++) r[i] = values[i + 1] - values[i];

  const mu = (values[T - 1] - values[0]) / n;
  let sumDev2 = 0;
  const dev = new Array(n);
  for (let i = 0; i < n; i++) {
    dev[i] = r[i] - mu;
    sumDev2 += dev[i] * dev[i];
  }

  if (sumDev2 <= 1e-24) {
    return { ok: false, test: "VarianceRatio", error: "Series increments have zero variance." };
  }

  const sigmaA2 = unbiased ? sumDev2 / (n - 1) : sumDev2 / n;
  const validPeriods = periods
    .map((q) => Math.floor(Number(q)))
    .filter((q) => Number.isFinite(q) && q >= 2 && q < Math.floor(n / 2));

  if (validPeriods.length === 0) {
    return { ok: false, test: "VarianceRatio", error: "No valid holding periods q < (T-1)/2." };
  }

  // Precompute heteroskedasticity-robust delta_j up to maxQ - 1
  const maxQ = Math.max(...validPeriods);
  const delta = new Array(maxQ).fill(0);
  const denomSq = sumDev2 * sumDev2;
  for (let j = 1; j < maxQ; j++) {
    let s = 0;
    for (let t = j; t < n; t++) {
      s += (dev[t] * dev[t]) * (dev[t - j] * dev[t - j]);
    }
    delta[j] = s / denomSq;
  }

  const individual = [];
  let maxAbsZ = 0;
  let maxAbsZStar = 0;
  let maxPeriodHom = validPeriods[0];
  let maxPeriodHet = validPeriods[0];

  for (const q of validPeriods) {
    let sumQ2 = 0;
    for (let t = q; t < T; t++) {
      const dq = values[t] - values[t - q] - q * mu;
      sumQ2 += dq * dq;
    }
    const m = unbiased ? q * (n - q + 1) * (1 - q / n) : q * n;
    const sigmaC2 = sumQ2 / m;
    const vr = sigmaC2 / sigmaA2;

    // Homoskedastic asymptotic variance theta(q)
    const thetaHom = (2 * (2 * q - 1) * (q - 1)) / (3 * q * n);
    const seHom = Math.sqrt(Math.max(thetaHom, 1e-24));
    const zHom = (vr - 1) / seHom;
    const pHom = 2 * (1 - normalCDF(Math.abs(zHom)));

    // Heteroskedasticity-robust asymptotic variance theta*(q)
    let thetaHet = 0;
    for (let j = 1; j < q; j++) {
      const w = (2 * (q - j)) / q;
      thetaHet += w * w * delta[j];
    }
    const seHet = Math.sqrt(Math.max(thetaHet, 1e-24));
    const zHet = (vr - 1) / seHet;
    const pHet = 2 * (1 - normalCDF(Math.abs(zHet)));

    if (Math.abs(zHom) > maxAbsZ) {
      maxAbsZ = Math.abs(zHom);
      maxPeriodHom = q;
    }
    if (Math.abs(zHet) > maxAbsZStar) {
      maxAbsZStar = Math.abs(zHet);
      maxPeriodHet = q;
    }

    individual.push({
      period: q,
      vr,
      seHom,
      zHom,
      pHom,
      seHet,
      zHet,
      pHet
    });
  }

  // Chow-Denning (1993) Joint Max |z| test (Sidak SMM upper bound p-value)
  const K = validPeriods.length;
  const cdPHom = 1 - Math.pow(Math.max(0, 1 - 2 * (1 - normalCDF(maxAbsZ))), K);
  const cdPHet = 1 - Math.pow(Math.max(0, 1 - 2 * (1 - normalCDF(maxAbsZStar))), K);

  return {
    ok: true,
    test: "VarianceRatio",
    nObs: T,
    nIncrements: n,
    kPeriods: K,
    unbiased,
    joint: {
      maxAbsZ,
      maxPeriodHom,
      pHom: Math.max(0, Math.min(1, cdPHom)),
      maxAbsZStar,
      maxPeriodHet,
      pHet: Math.max(0, Math.min(1, cdPHet))
    },
    individual
  };
}

/* ============================================================================
 * 9. HEGY SEASONAL UNIT ROOT TEST (QUARTERLY s=4 & MONTHLY s=12)
 *    Hylleberg, Engle, Granger & Yoo (1990) & Beaulieu-Miron (1993)
 * ========================================================================== */

// HEGY (1990) & Ghysels, Lee & Noh (1994) critical values for quarterly s = 4 (T ~ 100)
const HEGY_Q4_CVS = {
  none: {
    t1: { cv1: -2.60, cv5: -1.95, cv10: -1.61 },
    t2: { cv1: -2.60, cv5: -1.95, cv10: -1.61 },
    f34: { cv1: 4.89, cv5: 3.12, cv10: 2.38 },
    f234: { cv1: 4.46, cv5: 3.01, cv10: 2.38 }
  },
  constant: {
    t1: { cv1: -3.51, cv5: -2.89, cv10: -2.58 },
    t2: { cv1: -2.60, cv5: -1.95, cv10: -1.61 },
    f34: { cv1: 4.85, cv5: 3.10, cv10: 2.36 },
    f234: { cv1: 4.35, cv5: 2.98, cv10: 2.35 }
  },
  "constant+seasonal": {
    t1: { cv1: -3.52, cv5: -2.90, cv10: -2.59 },
    t2: { cv1: -3.52, cv5: -2.90, cv10: -2.59 },
    f34: { cv1: 8.79, cv5: 6.57, cv10: 5.52 },
    f234: { cv1: 7.63, cv5: 5.95, cv10: 5.10 }
  },
  "constant+trend": {
    t1: { cv1: -4.07, cv5: -3.45, cv10: -3.15 },
    t2: { cv1: -2.60, cv5: -1.95, cv10: -1.61 },
    f34: { cv1: 4.85, cv5: 3.10, cv10: 2.36 },
    f234: { cv1: 4.35, cv5: 2.98, cv10: 2.35 }
  },
  "constant+trend+seasonal": {
    t1: { cv1: -4.08, cv5: -3.46, cv10: -3.16 },
    t2: { cv1: -3.52, cv5: -2.90, cv10: -2.59 },
    f34: { cv1: 8.74, cv5: 6.55, cv10: 5.50 },
    f234: { cv1: 7.58, cv5: 5.90, cv10: 5.05 }
  }
};

export function runHegySeasonalTest(values, options = {}) {
  const {
    period = 4,                        // 4 (Quarterly) or 12 (Monthly)
    deterministic = "constant+seasonal",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0
  } = options;

  const s = period === 12 ? 12 : 4;
  const T = values?.length ?? 0;

  if (s === 4 && T < 24) {
    return { ok: false, test: "HEGY", error: "At least 24 quarterly observations are required for HEGY (s=4)." };
  }
  if (s === 12 && T < 48) {
    return { ok: false, test: "HEGY", error: "At least 48 monthly observations are required for HEGY (s=12)." };
  }

  const hasConst = deterministic !== "none";
  const hasTrend = deterministic.includes("trend");
  const hasSeas = deterministic.includes("seasonal");

  // Compute seasonal difference d_s y_t = y_t - y_{t-s}
  const dsY = new Array(T).fill(NaN);
  for (let t = s; t < T; t++) dsY[t] = values[t] - values[t - s];

  const autoMax = Math.min(s === 4 ? 4 : 6, Math.max(0, Math.floor((T - s - 12) / 4)));
  const pMax = lagSelection === "fixed"
    ? Math.max(0, Math.min(Math.floor(Number(fixedLag) || 0), autoMax))
    : (maxLag !== null && maxLag !== undefined && maxLag !== ""
      ? Math.max(0, Math.min(Math.floor(Number(maxLag)), autoMax))
      : autoMax);

  if (s === 4) {
    // Exact HEGY (1990) quarterly auxiliary series
    const y1 = new Array(T).fill(NaN);
    const y2 = new Array(T).fill(NaN);
    const y3 = new Array(T).fill(NaN);
    for (let t = 3; t < T; t++) {
      y1[t] = values[t] + values[t - 1] + values[t - 2] + values[t - 3];
      y2[t] = -(values[t] - values[t - 1] + values[t - 2] - values[t - 3]);
      y3[t] = -(values[t] - values[t - 2]);
    }

    const fitAtLag = (p) => {
      const start = Math.max(4, s + p);
      const nEff = T - start;
      if (nEff <= 8 + p) return null;

      const yDep = new Array(nEff);
      const X = new Array(nEff);
      const termNames = ["y1(-1) [Zero]", "y2(-1) [Semiannual]", "y3(-2) [Annual-Re]", "y3(-1) [Annual-Im]"];
      if (hasConst) termNames.push("C");
      if (hasTrend) termNames.push("@TREND");
      if (hasSeas) termNames.push("S1", "S2", "S3");
      for (let j = 1; j <= p; j++) termNames.push(`D4(Y(-${j}))`);

      for (let i = 0; i < nEff; i++) {
        const t = start + i;
        yDep[i] = dsY[t];
        const row = [y1[t - 1], y2[t - 1], y3[t - 2], y3[t - 1]];
        if (hasConst) row.push(1);
        if (hasTrend) row.push(t);
        if (hasSeas) {
          const qIdx = t % 4;
          row.push(qIdx === 0 ? 1 : 0, qIdx === 1 ? 1 : 0, qIdx === 2 ? 1 : 0);
        }
        for (let j = 1; j <= p; j++) row.push(dsY[t - j]);
        X[i] = row;
      }

      const fit = fitTsOls(X, yDep, { hasConstant: hasConst, termNames });
      return fit.ok ? { fit, nEff, p } : null;
    };

    let chosen = null;
    if (lagSelection === "fixed") {
      chosen = fitAtLag(pMax);
    } else {
      let bestScore = Infinity;
      for (let p = 0; p <= pMax; p++) {
        const res = fitAtLag(p);
        if (!res) continue;
        const sc = lagSelection === "aic" ? res.fit.aic : res.fit.sic;
        if (sc < bestScore) {
          bestScore = sc;
          chosen = res;
        }
      }
    }

    if (!chosen) return { ok: false, test: "HEGY", error: "HEGY (s=4) estimation failed." };

    const { fit, nEff, p } = chosen;
    const f34 = computeSubsetFTest(fit, [2, 3]);
    const f234 = computeSubsetFTest(fit, [1, 2, 3]);
    const f1234 = computeSubsetFTest(fit, [0, 1, 2, 3]);
    const cvKey = HEGY_Q4_CVS[deterministic] ? deterministic : "constant+seasonal";
    const cvs = HEGY_Q4_CVS[cvKey];

    return {
      ok: true,
      test: "HEGY",
      period: 4,
      deterministic: cvKey,
      selectedLag: p,
      nEff,
      statistics: [
        { name: "t(pi_1) — Zero Frequency (Non-Seasonal)", stat: fit.tStats[0], cv1: cvs.t1.cv1, cv5: cvs.t1.cv5, cv10: cvs.t1.cv10 },
        { name: "t(pi_2) — Semiannual Frequency (pi)", stat: fit.tStats[1], cv1: cvs.t2.cv1, cv5: cvs.t2.cv5, cv10: cvs.t2.cv10 },
        { name: "F(pi_3, pi_4) — Annual Frequency (pi/2)", stat: f34.fStat, cv1: cvs.f34.cv1, cv5: cvs.f34.cv5, cv10: cvs.f34.cv10 },
        { name: "F(pi_2..pi_4) — All Seasonal Frequencies", stat: f234.fStat, cv1: cvs.f234.cv1, cv5: cvs.f234.cv5, cv10: cvs.f234.cv10 },
        { name: "F(pi_1..pi_4) — All Unit Roots Joint", stat: f1234.fStat, cv1: NaN, cv5: NaN, cv10: NaN }
      ],
      auxReg: fit
    };
  }

  // Monthly (s = 12): Beaulieu & Miron (1993) 12 frequency transforms
  const freqs = [
    { k: 0, label: "Zero (0)" },
    { k: 6, label: "Semiannual (pi)" },
    { k: 3, label: "pi/2 (3m/12m)" },
    { k: 4, label: "2pi/3" },
    { k: 2, label: "pi/3" },
    { k: 5, label: "5pi/6" },
    { k: 1, label: "pi/6" }
  ];

  // Construct Beaulieu-Miron orthogonal seasonal filter variables y_1..y_12
  const bmCols = Array.from({ length: 12 }, () => new Array(T).fill(NaN));
  for (let t = 11; t < T; t++) {
    let s1 = 0;
    let s2 = 0;
    for (let j = 0; j < 12; j++) {
      s1 += values[t - j];
      s2 += (j % 2 === 0 ? -1 : 1) * values[t - j];
    }
    bmCols[0][t] = s1;
    bmCols[1][t] = s2;

    const harmonicPairs = [
      { omega: Math.PI / 2, idx: 2 },
      { omega: (2 * Math.PI) / 3, idx: 4 },
      { omega: Math.PI / 3, idx: 6 },
      { omega: (5 * Math.PI) / 6, idx: 8 },
      { omega: Math.PI / 6, idx: 10 }
    ];
    for (const h of harmonicPairs) {
      let cSum = 0;
      let sSum = 0;
      for (let j = 0; j < 12; j++) {
        cSum += Math.cos((j + 1) * h.omega) * values[t - j];
        sSum += Math.sin((j + 1) * h.omega) * values[t - j];
      }
      bmCols[h.idx][t] = -cSum;
      bmCols[h.idx + 1][t] = -sSum;
    }
  }

  const fitAtLag12 = (p) => {
    const start = 12 + p;
    const nEff = T - start;
    if (nEff <= 26 + p) return null;

    const yDep = new Array(nEff);
    const X = new Array(nEff);
    const termNames = Array.from({ length: 12 }, (_, idx) => `y_${idx + 1}(-1)`);
    if (hasConst) termNames.push("C");
    if (hasTrend) termNames.push("@TREND");
    if (hasSeas) {
      for (let m = 1; m <= 11; m++) termNames.push(`M${m}`);
    }
    for (let j = 1; j <= p; j++) termNames.push(`D12(Y(-${j}))`);

    for (let i = 0; i < nEff; i++) {
      const t = start + i;
      yDep[i] = dsY[t];
      const row = new Array(12);
      for (let c = 0; c < 12; c++) row[c] = bmCols[c][t - 1];
      if (hasConst) row.push(1);
      if (hasTrend) row.push(t);
      if (hasSeas) {
        const mIdx = t % 12;
        for (let m = 0; m < 11; m++) row.push(mIdx === m ? 1 : 0);
      }
      for (let j = 1; j <= p; j++) row.push(dsY[t - j]);
      X[i] = row;
    }

    const fit = fitTsOls(X, yDep, { hasConstant: hasConst, termNames });
    return fit.ok ? { fit, nEff, p } : null;
  };

  let chosen = null;
  if (lagSelection === "fixed") {
    chosen = fitAtLag12(pMax);
  } else {
    let bestScore = Infinity;
    for (let p = 0; p <= pMax; p++) {
      const res = fitAtLag12(p);
      if (!res) continue;
      const sc = lagSelection === "aic" ? res.fit.aic : res.fit.sic;
      if (sc < bestScore) {
        bestScore = sc;
        chosen = res;
      }
    }
  }

  if (!chosen) return { ok: false, test: "HEGY", error: "HEGY (s=12) estimation failed." };

  const { fit, nEff, p } = chosen;
  const f34 = computeSubsetFTest(fit, [2, 3]);
  const f56 = computeSubsetFTest(fit, [4, 5]);
  const f78 = computeSubsetFTest(fit, [6, 7]);
  const f910 = computeSubsetFTest(fit, [8, 9]);
  const f1112 = computeSubsetFTest(fit, [10, 11]);
  const fSeasAll = computeSubsetFTest(fit, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);

  // Beaulieu & Miron (1993) asymptotic 5% critical benchmarks (constant + seasonal)
  const cvT1 = hasTrend ? { cv1: -4.02, cv5: -3.41, cv10: -3.12 } : hasConst ? { cv1: -3.46, cv5: -2.86, cv10: -2.56 } : { cv1: -2.58, cv5: -1.94, cv10: -1.61 };
  const cvT2 = hasSeas ? { cv1: -3.46, cv5: -2.86, cv10: -2.56 } : { cv1: -2.58, cv5: -1.94, cv10: -1.61 };
  const cvFpair = hasSeas ? { cv1: 8.70, cv5: 6.53, cv10: 5.50 } : { cv1: 4.85, cv5: 3.10, cv10: 2.36 };

  return {
    ok: true,
    test: "HEGY",
    period: 12,
    deterministic,
    selectedLag: p,
    nEff,
    statistics: [
      { name: "t(pi_1) — Zero Frequency (0)", stat: fit.tStats[0], ...cvT1 },
      { name: "t(pi_2) — Semiannual (pi)", stat: fit.tStats[1], ...cvT2 },
      { name: `F(pi_3, pi_4) — ${freqs[2].label}`, stat: f34.fStat, ...cvFpair },
      { name: `F(pi_5, pi_6) — ${freqs[3].label}`, stat: f56.fStat, ...cvFpair },
      { name: `F(pi_7, pi_8) — ${freqs[4].label}`, stat: f78.fStat, ...cvFpair },
      { name: `F(pi_9, pi_10) — ${freqs[5].label}`, stat: f910.fStat, ...cvFpair },
      { name: `F(pi_11, pi_12) — ${freqs[6].label}`, stat: f1112.fStat, ...cvFpair },
      { name: "F(pi_2..pi_12) — All Seasonal Frequencies", stat: fSeasAll.fStat, cv1: NaN, cv5: NaN, cv10: NaN }
    ],
    auxReg: fit
  };
}

/* ============================================================================
 * 10. ALL-LEVELS INTEGRATION SUMMARY MATRIX (LEVEL, 1ST DIFF, 2ND DIFF)
 * ========================================================================== */

export function runUnivariateIntegrationMatrix(levelValues, options = {}) {
  const {
    tests = { adf: true, pp: true, kpss: true, dfgls: false },
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false
  } = options;

  const levels = [
    { order: 0, label: "Level I(0)" },
    { order: 1, label: "1st Diff I(1)" },
    { order: 2, label: "2nd Diff I(2)" }
  ];

  const out = [];
  for (const lv of levels) {
    const series = differenceSeries(levelValues, lv.order);
    const entry = { order: lv.order, label: lv.label, nObs: series.length };

    if (tests.adf) {
      entry.adf = runAdfTest(series, { deterministic, lagSelection, maxLag, fixedLag });
    }
    if (tests.pp) {
      entry.pp = runPpTest(series, { deterministic, kernel, bandwidthMethod, fixedBandwidth, prewhiten });
    }
    if (tests.kpss) {
      entry.kpss = runKpssTest(series, { deterministic, kernel, bandwidthMethod, fixedBandwidth, prewhiten });
    }
    if (tests.dfgls) {
      entry.dfgls = runDfGlsTest(series, { deterministic, lagSelection, maxLag, fixedLag });
    }
    out.push(entry);
  }

  return out;
}
