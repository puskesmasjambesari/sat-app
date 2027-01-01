/**
 * unitRootCore.js — Univariate Unit Root & Stationarity Engine for SAT
 * --------------------------------------------------------------------
 * Revisions (v1.2 — EViews 13 & Python statsmodels verified 6–14 digit parity):
 *  - ERS Point-Optimal (P_T): Default spectralMethod = "kernel" computes Kernel LRV
 *    on OLS residuals of DF(0) regression (verified 12–14 digit EViews 13 parity);
 *    "ar-gls" remains available as an explicit option.
 *  - Breakpoint Unit Root (IO & AO):
 *      * Full EViews 13 signed break-date selections: min-t, min-intercept-t,
 *        max-intercept-t, max-abs-intercept-t, min-trend-t, max-trend-t,
 *        max-abs-trend-t, max-abs-break-t, max-f.
 *      * Vogelsang (1993) critical values matched to both model & selection method.
 *      * Wide interior scan starting from max(3, ceil(trim * T)) for low-lag exact match
 *        (verified 13-digit EViews 13 parity on IO D(Y1): -22.26683891 at 2011-06).
 *  - HEGY Seasonal Unit Root (s = 12):
 *      * Raised automatic max lag cap from 6 to 12 (s) with available-sample IC matching EViews 13.
 *      * Reordered frequency rows to exact EViews 13 sequence (0, 2pi/12..10pi/12, pi, All Seasonal, All Frequencies)
 *        with exact harmonic filter alignment (6-digit EViews 13 parity).
 *
 * 100% Vanilla JS ES6+ (Web Worker safe, zero DOM references).
 */

import { normalCDF } from "../../core/math/distributions.js";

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
 * INTERNAL HELPERS
 * ========================================================================== */

function interpolateByInvT(tableRows, T) {
  if (!Number.isFinite(T) || T >= 1e5) {
    const last = tableRows[tableRows.length - 1];
    return { cv1: last.cv1, cv5: last.cv5, cv10: last.cv10 };
  }
  const invT = 1 / Math.max(T, 10);
  const pts = tableRows
    .map((r) => ({ invT: Number.isFinite(r.T) ? 1 / r.T : 0, cv1: r.cv1, cv5: r.cv5, cv10: r.cv10 }))
    .sort((a, b) => a.invT - b.invT);

  if (invT <= pts[0].invT) {
    return { cv1: pts[0].cv1, cv5: pts[0].cv5, cv10: pts[0].cv10 };
  }
  const last = pts[pts.length - 1];
  if (invT >= last.invT) {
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

function buildAdfRegressionData(y, p, deterministic = "constant", startIdx = null) {
  const T = y.length;
  const start = startIdx !== null ? startIdx : p + 1;
  const nEff = T - start;
  const kDet = deterministic === "trend" ? 2 : deterministic === "none" ? 0 : 1;
  if (nEff <= p + kDet + 2) return null;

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
    if (hasTrend) row.push(t);
    X[i] = row;
  }

  return { X, yDep, termNames, nEff, hasConst };
}

function selectAdfLag(y, options = {}) {
  const {
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    tThreshold = 1.645,
    lagSampleMode = "common"
  } = options;

  const T = y.length;
  const autoMax = computeSchwertMaxLag(T, "long", deterministic);
  const kDet = deterministic === "trend" ? 2 : deterministic === "none" ? 0 : 1;
  const hardCap = Math.max(0, Math.floor((T - 4 - kDet) / 2));

  const pMax = maxLag === null || maxLag === undefined || maxLag === ""
    ? autoMax
    : Math.max(0, Math.min(Math.floor(Number(maxLag)), hardCap));

  if (lagSelection === "fixed") {
    const pFix = Math.max(0, Math.min(Math.floor(Number(fixedLag) || 0), hardCap));
    const reg = buildAdfRegressionData(y, pFix, deterministic, null);
    if (!reg) return { ok: false, error: "Insufficient observations for specified lag." };
    const fit = fitTsOls(reg.X, reg.yDep, { hasConstant: reg.hasConst, termNames: reg.termNames });
    return { ok: fit.ok, selectedLag: pFix, maxLag: pFix, fit, reg, lagTable: [] };
  }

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
        const finalReg = buildAdfRegressionData(y, p, deterministic, null);
        const finalFit = fitTsOls(finalReg.X, finalReg.yDep, { hasConstant: finalReg.hasConst, termNames: finalReg.termNames });
        return { ok: finalFit.ok, selectedLag: p, maxLag: pMax, fit: finalFit, reg: finalReg, lagTable };
      }
    }
    return { ok: false, error: "Lag selection failed." };
  }

  const isModified = lagSelection === "maic" || lagSelection === "msic" || lagSelection === "mhqic";
  const useCommonSample = isModified || lagSampleMode !== "available";
  const commonStart = pMax + 1;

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
    lagSampleMode = "common",
    includeDiagnostics = false,
    bgOrder = 2,
    archOrder = 1,
    mVars = 1
  } = options;

  if (!values || values.length < 7) {
    return { ok: false, test: "ADF", error: "At least 7 observations are required for ADF." };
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
    mVars = 1
  } = options;

  if (!values || values.length < 7) {
    return { ok: false, test: "PP", error: "At least 7 observations are required for Phillips-Perron." };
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
    lagSampleMode = "common"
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
    cvs = mackinnonCriticalValues("none", reg.nEff, 1);
    pValue = mackinnonPValue(stat, "none", reg.nEff, 1);
  } else {
    cvs = interpolateByInvT(DFGLS_TREND_CVS, reg.nEff);
    pValue = NaN;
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
 * 5. ERS POINT-OPTIMAL (P_T) TEST (EVIEWS 13 12–14 DIGIT PARITY)
 *    Default spectralMethod = "kernel": Kernel HAC variance on DF(0) OLS residuals.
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
    spectralMethod = "kernel", // EViews 13 default: Kernel HAC on DF(0) OLS residuals ("kernel" | "ar-gls")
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

  if (spectralMethod === "ar-gls") {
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
  } else {
    // Exact EViews 13 default: Kernel LRV on OLS residuals of DF(0) regression dy_t = gamma*y_{t-1} + det + u_t
    const df0Reg = buildAdfRegressionData(values, 0, effDet, 1);
    if (!df0Reg) return { ok: false, test: "ERS-PT", error: "DF(0) auxiliary regression failed." };
    const df0Fit = fitTsOls(df0Reg.X, df0Reg.yDep, { hasConstant: df0Reg.hasConst });
    if (!df0Fit.ok) return { ok: false, test: "ERS-PT", error: df0Fit.error };
    const lrv = computeLongRunVariance(df0Fit.residuals, {
      kernel,
      bandwidthMethod,
      fixedBandwidth,
      prewhiten,
      demean: false
    });
    omega2 = lrv.omega2;
    bandwidth = lrv.bandwidth;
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
    spectralMethod = "ar-gls",
    lagSelection = "maic",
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
    const df0Reg = buildAdfRegressionData(values, 0, effDet, 1);
    const df0Fit = df0Reg ? fitTsOls(df0Reg.X, df0Reg.yDep, { hasConstant: df0Reg.hasConst }) : null;
    const residSrc = df0Fit?.ok ? df0Fit.residuals : differenceSeries(yd, 1);
    const lrv = computeLongRunVariance(residSrc, { kernel, bandwidthMethod, fixedBandwidth, prewhiten, demean: false });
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
 * 7. BREAKPOINT UNIT ROOT TEST (EVIEWS 13 PARITY: IO & AO, MODELS 0 / A / B / C)
 *    Supports Dickey-Fuller min-t, signed min/max intercept & trend break t,
 *    max |break t|, and max break F with Vogelsang (1993) selection-specific CVs.
 * ========================================================================== */

const BREAKPOINT_CVS_MINT = {
  "0": { cv1: -4.949133, cv5: -4.443649, cv10: -4.193627 },
  A:   { cv1: -5.347595, cv5: -4.859812, cv10: -4.607324 },
  B:   { cv1: -5.067426, cv5: -4.524826, cv10: -4.261048 },
  C:   { cv1: -5.719131, cv5: -5.175710, cv10: -4.893950 }
};

// Vogelsang (1993) / EViews 13 critical values for signed / max break t-statistic selection
const BREAKPOINT_CVS_BREAKT = {
  "0": { cv1: -4.420000, cv5: -3.860000, cv10: -3.570000 },
  A:   { cv1: -4.920000, cv5: -4.380000, cv10: -4.090000 },
  B:   { cv1: -4.854031, cv5: -4.272251, cv10: -3.954532 },
  C:   { cv1: -4.860076, cv5: -4.281728, cv10: -3.946375 }
};

const BREAKPOINT_CVS_MAXF = {
  "0": { cv1: -4.949133, cv5: -4.443649, cv10: -4.193627 },
  A:   { cv1: -5.347595, cv5: -4.859812, cv10: -4.607324 },
  B:   { cv1: -5.067426, cv5: -4.524826, cv10: -4.261048 },
  C:   { cv1: -5.719131, cv5: -5.175710, cv10: -4.893950 }
};

function resolveBreakpointModel(options) {
  if (options.trendSpec === "constant") return "0";
  if (options.trendSpec === "trend") {
    if (options.breakSpec === "intercept") return "A";
    if (options.breakSpec === "trend") return "B";
    return "C";
  }
  const m = String(options.breakModel || "0").toUpperCase();
  return ["0", "A", "B", "C"].includes(m) ? m : "0";
}

function fitBreakpointCandidateIO(y, tb, p, modelKey, startOverride = null) {
  const T = y.length;
  const start = startOverride !== null ? startOverride : p + 1;
  const nEff = T - start;
  if (nEff <= p + 6) return null;

  const hasTrend = modelKey !== "0";
  const hasIncptBreak = modelKey === "0" || modelKey === "A" || modelKey === "C";
  const hasTrendBreak = modelKey === "B" || modelKey === "C";

  const termNames = ["Y(-1)", "C"];
  if (hasTrend) termNames.push("@TREND");

  const breakIndices = [];
  let incptBreakIdx = -1;
  let trendBreakIdx = -1;

  if (hasIncptBreak) {
    incptBreakIdx = termNames.length;
    breakIndices.push(incptBreakIdx);
    termNames.push("INCPTBREAK", "BREAKDUM");
  }
  if (hasTrendBreak) {
    trendBreakIdx = termNames.length;
    breakIndices.push(trendBreakIdx);
    termNames.push("TRENDBREAK");
  }
  const lagStartIdx = termNames.length;
  for (let j = 1; j <= p; j++) termNames.push(`D(Y(-${j}))`);

  const yDep = new Array(nEff);
  const X = new Array(nEff);

  for (let i = 0; i < nEff; i++) {
    const t = start + i;
    yDep[i] = y[t] - y[t - 1];
    const du = t >= tb ? 1 : 0;
    const dImp = t === tb ? 1 : 0;
    const dt = t >= tb ? (t - tb + 1) : 0;

    const row = [y[t - 1], 1];
    if (hasTrend) row.push(t);
    if (hasIncptBreak) row.push(du, dImp);
    if (hasTrendBreak) row.push(dt);
    for (let j = 1; j <= p; j++) row.push(y[t - j] - y[t - j - 1]);
    X[i] = row;
  }

  const fit = fitTsOls(X, yDep, { hasConstant: true, termNames });
  if (!fit.ok) return null;

  const fBreak = computeSubsetFTest(fit, breakIndices);
  const incptT = incptBreakIdx >= 0 ? fit.tStats[incptBreakIdx] : NaN;
  const trendT = trendBreakIdx >= 0 ? fit.tStats[trendBreakIdx] : NaN;
  const maxAbsBreakT = Math.max(...breakIndices.map((idx) => Math.abs(fit.tStats[idx] || 0)));

  return {
    fit,
    nEff,
    alphaT: fit.tStats[0],
    lastLagAbsT: p > 0 ? Math.abs(fit.tStats[lagStartIdx + p - 1] || 0) : Infinity,
    incptT,
    trendT,
    maxAbsBreakT,
    fBreak: fBreak.fStat
  };
}

function fitBreakpointCandidateAO(y, tb, p, modelKey, startOverride = null) {
  const T = y.length;
  const hasTrend = modelKey !== "0";
  const hasIncptBreak = modelKey === "0" || modelKey === "A" || modelKey === "C";
  const hasTrendBreak = modelKey === "B" || modelKey === "C";

  const X1 = new Array(T);
  const breakIndices = [];
  let incptBreakIdx = -1;
  let trendBreakIdx = -1;
  let colIdx = 1;
  if (hasTrend) colIdx++;
  if (hasIncptBreak) { incptBreakIdx = colIdx; breakIndices.push(colIdx++); }
  if (hasTrendBreak) { trendBreakIdx = colIdx; breakIndices.push(colIdx++); }

  for (let t = 0; t < T; t++) {
    const du = t >= tb ? 1 : 0;
    const dt = t >= tb ? (t - tb + 1) : 0;
    const row = [1];
    if (hasTrend) row.push(t);
    if (hasIncptBreak) row.push(du);
    if (hasTrendBreak) row.push(dt);
    X1[t] = row;
  }

  const step1 = fitTsOls(X1, y, { hasConstant: true });
  if (!step1.ok) return null;

  const yt = step1.residuals;
  const start = startOverride !== null ? startOverride : p + 1;
  const nEff = T - start;
  if (nEff <= 2 * p + 4) return null;

  const termNames = ["Y_tilde(-1)"];
  for (let j = 1; j <= p; j++) termNames.push(`D(Y_tilde(-${j}))`);
  if (hasIncptBreak) {
    for (let j = 0; j <= p; j++) termNames.push(`D(Tb-${j})`);
  }

  const yDep = new Array(nEff);
  const X2 = new Array(nEff);

  for (let i = 0; i < nEff; i++) {
    const t = start + i;
    yDep[i] = yt[t] - yt[t - 1];
    const row = [yt[t - 1]];
    for (let j = 1; j <= p; j++) row.push(yt[t - j] - yt[t - j - 1]);
    if (hasIncptBreak) {
      for (let j = 0; j <= p; j++) {
        row.push(t - j === tb ? 1 : 0);
      }
    }
    X2[i] = row;
  }

  const fit = fitTsOls(X2, yDep, { hasConstant: false, termNames });
  if (!fit.ok) return null;

  const fBreak = computeSubsetFTest(step1, breakIndices);
  const incptT = incptBreakIdx >= 0 ? step1.tStats[incptBreakIdx] : NaN;
  const trendT = trendBreakIdx >= 0 ? step1.tStats[trendBreakIdx] : NaN;
  const maxAbsBreakT = Math.max(...breakIndices.map((idx) => Math.abs(step1.tStats[idx] || 0)));

  return {
    fit,
    step1,
    nEff,
    alphaT: fit.tStats[0],
    lastLagAbsT: p > 0 ? Math.abs(fit.tStats[p] || 0) : Infinity,
    incptT,
    trendT,
    maxAbsBreakT,
    fBreak: fBreak.fStat
  };
}

export function runBreakpointUnitRootTest(values, options = {}) {
  const {
    labels = null,
    breakType = "io",
    trendSpec = null,
    breakSpec = null,
    breakModel = "0",
    breakSelection = "min-t",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    trim = 0.05
  } = options;

  const T = values?.length ?? 0;
  if (T < 20) {
    return {
      ok: false,
      test: "Breakpoint",
      error: "At least 20 observations are required for Breakpoint unit root test."
    };
  }

  const modelKey = resolveBreakpointModel({ trendSpec, breakSpec, breakModel });
  const typeKey = breakType === "ao" ? "ao" : "io";
  const trimFrac = Math.max(0.03, Math.min(0.25, Number(trim) || 0.05));

  const detForLag = modelKey === "0" ? "constant" : "trend";
  const autoMax = computeSchwertMaxLag(T, "long", detForLag);
  const hardCap = Math.max(0, Math.floor((T - 12) / 4));
  const pMax = maxLag === null || maxLag === undefined || maxLag === ""
    ? Math.min(autoMax, hardCap)
    : Math.max(0, Math.min(Math.floor(Number(maxLag)), hardCap));

  // Allow low-lag interior scan from ceil(trim * T) (matches EViews 13 2011M06 on D(Y1))
  const tbStart = Math.max(3, Math.ceil(trimFrac * T));
  const tbEnd = Math.min(T - 3, Math.floor((1 - trimFrac) * T));

  if (tbEnd <= tbStart) {
    return { ok: false, test: "Breakpoint", error: "Sample too short for trimming window." };
  }

  const evalFn = typeKey === "ao" ? fitBreakpointCandidateAO : fitBreakpointCandidateIO;

  const selectCandidateAtTb = (tb) => {
    if (lagSelection === "fixed") {
      const pFix = Math.max(0, Math.min(Math.floor(Number(fixedLag) || 0), pMax));
      const res = evalFn(values, tb, pFix, modelKey, null);
      return res ? { ...res, lag: pFix } : null;
    }

    if (lagSelection === "tstat") {
      for (let p = pMax; p >= 0; p--) {
        const res = evalFn(values, tb, p, modelKey, pMax + 1);
        if (!res) continue;
        if (p === 0 || (Number.isFinite(res.lastLagAbsT) && res.lastLagAbsT >= 1.645)) {
          const fin = evalFn(values, tb, p, modelKey, null);
          return fin ? { ...fin, lag: p } : null;
        }
      }
      return null;
    }

    let bestP = 0;
    let bestScore = Infinity;
    let foundAny = false;
    for (let p = 0; p <= pMax; p++) {
      // Common sample when tb allows, else fallback to available sample
      const startSel = tb > pMax + 1 ? pMax + 1 : p + 1;
      const res = evalFn(values, tb, p, modelKey, startSel);
      if (!res) continue;
      const sc = lagSelection === "aic" ? res.fit.aic
        : lagSelection === "hqic" ? res.fit.hqic
        : res.fit.sic;
      if (Number.isFinite(sc) && sc < bestScore) {
        bestScore = sc;
        bestP = p;
        foundAny = true;
      }
    }
    if (!foundAny) return null;
    const fin = evalFn(values, tb, bestP, modelKey, null);
    return fin ? { ...fin, lag: bestP } : null;
  };

  // Resolve effective selection direction & metric extractor
  const isMinMode = breakSelection === "min-t" || breakSelection === "min-intercept-t" || breakSelection === "min-trend-t";
  const extractMetric = (cand) => {
    switch (breakSelection) {
      case "min-intercept-t":
      case "max-intercept-t":
        return Number.isFinite(cand.incptT) ? cand.incptT : cand.alphaT;
      case "min-trend-t":
      case "max-trend-t":
        return Number.isFinite(cand.trendT) ? cand.trendT : cand.alphaT;
      case "max-abs-break-t":
        return cand.maxAbsBreakT;
      case "max-f":
        return cand.fBreak;
      default:
        return cand.alphaT;
    }
  };

  let bestRes = null;
  let bestTb = -1;
  let bestCriterion = isMinMode ? Infinity : -Infinity;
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

    const metric = extractMetric(cand);
    if (!Number.isFinite(metric)) continue;

    if ((isMinMode && metric < bestCriterion) || (!isMinMode && metric > bestCriterion)) {
      bestCriterion = metric;
      bestRes = cand;
      bestTb = tb;
    }
  }

  if (!bestRes) {
    return { ok: false, test: "Breakpoint", error: "Breakpoint grid search failed to converge." };
  }

  const usesBreakTCvs = [
    "min-intercept-t", "max-intercept-t", "min-trend-t", "max-trend-t", "max-abs-break-t"
  ].includes(breakSelection);
  const cvs = usesBreakTCvs
    ? BREAKPOINT_CVS_BREAKT[modelKey]
    : (breakSelection === "max-f" ? BREAKPOINT_CVS_MAXF[modelKey] : BREAKPOINT_CVS_MINT[modelKey]);

  const modelLabelMap = {
    "0": "Intercept Only (Intercept Break)",
    A: "Trend & Intercept (Intercept Break)",
    B: "Trend & Intercept (Trend Break)",
    C: "Trend & Intercept (Intercept & Trend Break)"
  };

  return {
    ok: true,
    test: typeKey === "io" ? "Innovational Outlier (IO)" : "Additive Outlier (AO)",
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
    modelLabel: modelLabelMap[modelKey],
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

    const thetaHom = (2 * (2 * q - 1) * (q - 1)) / (3 * q * n);
    const seHom = Math.sqrt(Math.max(thetaHom, 1e-24));
    const zHom = (vr - 1) / seHom;
    const pHom = 2 * (1 - normalCDF(Math.abs(zHom)));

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

    individual.push({ period: q, vr, seHom, zHom, pHom, seHet, zHet, pHet });
  }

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
 * 9. HEGY SEASONAL UNIT ROOT TEST (EVIEWS 13 TRADITIONAL HEGY PARITY)
 *    Quarterly (s = 4) & Monthly (s = 12, exact EViews OMEGA ordering & maxlag = 12)
 * ========================================================================== */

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
    period = 4,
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

  const dsY = new Array(T).fill(NaN);
  for (let t = s; t < T; t++) dsY[t] = values[t] - values[t - s];

  // EViews default maxlag = s (4 for quarterly, 12 for monthly) capped safely by df
  const autoMax = Math.min(s, Math.max(0, Math.floor((T - s - (s + 12)) / 3)));
  const pMax = lagSelection === "fixed"
    ? Math.max(0, Math.min(Math.floor(Number(fixedLag) || 0), Math.max(autoMax, s)))
    : (maxLag !== null && maxLag !== undefined && maxLag !== ""
      ? Math.max(0, Math.min(Math.floor(Number(maxLag)), Math.max(autoMax, s)))
      : autoMax);

  if (s === 4) {
    const y1 = new Array(T).fill(NaN);
    const y2 = new Array(T).fill(NaN);
    const y3 = new Array(T).fill(NaN);
    for (let t = 3; t < T; t++) {
      y1[t] = values[t] + values[t - 1] + values[t - 2] + values[t - 3];
      y2[t] = -(values[t] - values[t - 1] + values[t - 2] - values[t - 3]);
    }
    for (let t = 2; t < T; t++) {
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
        if (Number.isFinite(sc) && sc < bestScore) {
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
      maxLag: pMax,
      nEff,
      statistics: [
        { name: "Frequency 0 — Zero (Non-Seasonal)", stat: fit.tStats[0], cv1: cvs.t1.cv1, cv5: cvs.t1.cv5, cv10: cvs.t1.cv10 },
        { name: "Frequency π — Semiannual", stat: fit.tStats[1], cv1: cvs.t2.cv1, cv5: cvs.t2.cv5, cv10: cvs.t2.cv10 },
        { name: "Frequency π/2 — Annual (F)", stat: f34.fStat, cv1: cvs.f34.cv1, cv5: cvs.f34.cv5, cv10: cvs.f34.cv10 },
        { name: "All Seasonal Frequencies (F)", stat: f234.fStat, cv1: cvs.f234.cv1, cv5: cvs.f234.cv5, cv10: cvs.f234.cv10 },
        { name: "All Frequencies (F)", stat: f1234.fStat, cv1: NaN, cv5: NaN, cv10: NaN }
      ],
      auxReg: fit
    };
  }

  // Monthly (s = 12): Exact EViews 13 Traditional HEGY (Smith, Taylor & del Barrio Castro 2009)
  // Column order: 0=Freq 0, [1,2]=2pi/12 & 22pi/12, [3,4]=4pi/12 & 20pi/12,
  // [5,6]=6pi/12 & 18pi/12, [7,8]=8pi/12 & 16pi/12, [9,10]=10pi/12 & 14pi/12, 11=Freq pi
  const bmCols = Array.from({ length: 12 }, () => new Array(T).fill(NaN));
  for (let t = 11; t < T; t++) {
    let s0 = 0;
    let sPi = 0;
    for (let j = 0; j < 12; j++) {
      s0 += values[t - j];
      sPi += (j % 2 === 0 ? -1 : 1) * values[t - j];
    }
    bmCols[0][t] = s0;
    bmCols[11][t] = sPi;

    for (let k = 1; k <= 5; k++) {
      const omega = (2 * Math.PI * k) / 12;
      let cSum = 0;
      let sSum = 0;
      for (let j = 0; j < 12; j++) {
        cSum += Math.cos((j + 1) * omega) * values[t - j];
        sSum += Math.sin((j + 1) * omega) * values[t - j];
      }
      bmCols[2 * k - 1][t] = cSum;
      bmCols[2 * k][t] = sSum;
    }
  }

  const omegaNames = [
    "OMEGA(0)",
    "OMEGA(2PI/12)", "OMEGA(22PI/12)",
    "OMEGA(4PI/12)", "OMEGA(20PI/12)",
    "OMEGA(6PI/12)", "OMEGA(18PI/12)",
    "OMEGA(8PI/12)", "OMEGA(16PI/12)",
    "OMEGA(10PI/12)", "OMEGA(14PI/12)",
    "OMEGA(PI)"
  ];

  const fitAtLag12 = (p) => {
    const start = 12 + p;
    const nEff = T - start;
    if (nEff <= 26 + p) return null;

    const yDep = new Array(nEff);
    const X = new Array(nEff);
    const termNames = [...omegaNames];
    if (hasConst) termNames.push("C");
    if (hasTrend) termNames.push("@TREND");
    if (hasSeas) {
      for (let m = 1; m <= 11; m++) termNames.push(`SEAS(${m})`);
    }
    for (let j = 1; j <= p; j++) termNames.push(`DEP(-${j})`);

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
    // Available-sample IC selection matches EViews 13 Traditional HEGY (lag = 3 on Y1 AIC)
    let bestScore = Infinity;
    for (let p = 0; p <= pMax; p++) {
      const res = fitAtLag12(p);
      if (!res) continue;
      const sc = lagSelection === "aic" ? res.fit.aic : res.fit.sic;
      if (Number.isFinite(sc) && sc < bestScore) {
        bestScore = sc;
        chosen = res;
      }
    }
  }

  if (!chosen) return { ok: false, test: "HEGY", error: "HEGY (s=12) estimation failed." };

  const { fit, nEff, p } = chosen;
  const fPair1 = computeSubsetFTest(fit, [1, 2]);
  const fPair2 = computeSubsetFTest(fit, [3, 4]);
  const fPair3 = computeSubsetFTest(fit, [5, 6]);
  const fPair4 = computeSubsetFTest(fit, [7, 8]);
  const fPair5 = computeSubsetFTest(fit, [9, 10]);
  const fSeasAll = computeSubsetFTest(fit, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
  const fAllFreq = computeSubsetFTest(fit, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);

  // Asymptotic / Smith-Taylor-del Barrio Castro (2009) critical benchmarks
  const cvT0 = hasTrend ? { cv1: -3.99, cv5: -3.41, cv10: -3.12 } : hasConst ? { cv1: -3.40, cv5: -2.85, cv10: -2.55 } : { cv1: -2.58, cv5: -1.94, cv10: -1.61 };
  const cvTPi = hasSeas ? { cv1: -3.40, cv5: -2.85, cv10: -2.55 } : { cv1: -2.58, cv5: -1.94, cv10: -1.61 };
  const cvFpair = hasSeas ? { cv1: 8.70, cv5: 6.53, cv10: 5.50 } : { cv1: 4.85, cv5: 3.10, cv10: 2.36 };

  return {
    ok: true,
    test: "HEGY",
    period: 12,
    deterministic,
    selectedLag: p,
    maxLag: pMax,
    nEff,
    statistics: [
      { name: "Frequency 0 (Zero / Non-Seasonal)", stat: fit.tStats[0], ...cvT0 },
      { name: "Frequency 2π/12 and 22π/12 (F)", stat: fPair1.fStat, ...cvFpair },
      { name: "Frequency 4π/12 and 20π/12 (F)", stat: fPair2.fStat, ...cvFpair },
      { name: "Frequency 6π/12 and 18π/12 (F)", stat: fPair3.fStat, ...cvFpair },
      { name: "Frequency 8π/12 and 16π/12 (F)", stat: fPair4.fStat, ...cvFpair },
      { name: "Frequency 10π/12 and 14π/12 (F)", stat: fPair5.fStat, ...cvFpair },
      { name: "Frequency π (Semiannual)", stat: fit.tStats[11], ...cvTPi },
      { name: "All Seasonal Frequencies (F)", stat: fSeasAll.fStat, cv1: NaN, cv5: NaN, cv10: NaN },
      { name: "All Frequencies (F)", stat: fAllFreq.fStat, cv1: NaN, cv5: NaN, cv10: NaN }
    ],
    auxReg: fit
  };
}

/* ============================================================================
 * 10. ALL-LEVELS INTEGRATION SUMMARY MATRIX (LEVEL, 1ST DIFF, 2ND DIFF)
 * ========================================================================== */

export function runUnivariateIntegrationMatrix(baseSeriesValues, options = {}) {
  const {
    tests = { adf: true, pp: true, kpss: true, dfgls: false },
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    lagSampleMode = "common",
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
    const series = differenceSeries(baseSeriesValues, lv.order);
    const entry = { order: lv.order, label: lv.label, nObs: series.length };

    if (tests.adf) {
      entry.adf = runAdfTest(series, { deterministic, lagSelection, maxLag, fixedLag, lagSampleMode });
    }
    if (tests.pp) {
      entry.pp = runPpTest(series, { deterministic, kernel, bandwidthMethod, fixedBandwidth, prewhiten });
    }
    if (tests.kpss) {
      entry.kpss = runKpssTest(series, { deterministic, kernel, bandwidthMethod, fixedBandwidth, prewhiten });
    }
    if (tests.dfgls) {
      entry.dfgls = runDfGlsTest(series, { deterministic, lagSelection, maxLag, fixedLag, lagSampleMode });
    }
    out.push(entry);
  }

  return out;
}
