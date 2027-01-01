/**
 * js/modules/panel/panelCoreEstimators.js
 * Core Static Panel Data Estimators for SAT (Statistikian Analytic Tools)
 *
 * Estimators:
 *  - fitPooledOls            : Pooled OLS (Common Effect Model / CEM)
 *  - fitFixedEffects         : Within Fixed Effects (1-Way Entity, 1-Way Time, 2-Way Exact)
 *  - fitRandomEffects        : GLS Random Effects (Swamy-Arora, Wallace-Hussain, Amemiya/WK, Nerlove, 1D Profile MLE)
 *  - fitBetweenEffects       : Between Effects (Entity or Time Means)
 *  - fitFirstDifferences     : Gap-Aware First Differences (with optional drift)
 *  - fitCreMundlak           : Correlated Random Effects (Mundlak-Allison Hybrid + Robust Mundlak Test)
 *  - fitPanelComparisonSuite : Side-by-Side CEM / FEM / REM Suite with explicit per-model options & specs
 */

import {
  demeanByEntity,
  demeanByTime,
  createTwoWayProjector,
  transformWithin,
  transformBetween,
  transformFirstDifference,
  transformQuasiDemean,
  prependIntercept,
  qrSolveRankRevealing
} from "./panelData.js";

import {
  computePanelVce,
  computeCoefficientInference,
  computeJointWaldTest
} from "./panelVce.js";

import { chiSquarePValue } from "../../core/math/distributions.js";

/* ============================================================================
 * 1. SHARED PANEL METRICS, R-SQUARED DECOMPOSITION & PARAMETER BUILDERS
 * ========================================================================== */

const EFFECT_LABEL_MAP = {
  individual: "One-Way Entity",
  time: "One-Way Time",
  twoways: "Two-Way Entity & Time"
};

const REM_METHOD_LABEL_MAP = {
  swar: "Swamy-Arora",
  walhus: "Wallace-Hussain",
  amemiya: "Amemiya (Wansbeek-Kapteyn)",
  nerlove: "Nerlove",
  mle: "Profile MLE"
};

export function formatPanelEffectLabel(effect) {
  return EFFECT_LABEL_MAP[effect] || effect || "One-Way Entity";
}

export function formatRemMethodLabel(method) {
  return REM_METHOD_LABEL_MAP[method] || method || "Swamy-Arora";
}

function squaredCorr(a, b, weights = null) {
  const n = a.length;
  if (n < 2) return NaN;
  let sumW = 0;
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    sumW += w;
    meanA += w * a[i];
    meanB += w * b[i];
  }
  if (sumW <= 0) return NaN;
  meanA /= sumW;
  meanB /= sumW;

  let covAB = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    covAB += w * da * db;
    varA += w * da * da;
    varB += w * db * db;
  }
  if (varA <= 1e-24 || varB <= 1e-24) return 0;
  const r = covAB / Math.sqrt(varA * varB);
  return Math.max(0, Math.min(1, r * r));
}

export function computePanelR2Decomposition(
  y,
  xBeta,
  panel,
  effect = "individual",
  weights = null
) {
  const w = weights || panel.normWeights;
  const r2Overall = squaredCorr(y, xBeta, w);

  let r2Within = NaN;
  let r2Between = NaN;

  if (effect === "time") {
    const yD = demeanByTime(y, panel, w);
    const xbD = demeanByTime(xBeta, panel, w);
    r2Within = squaredCorr(yD.demeaned, xbD.demeaned, w);
    r2Between = squaredCorr(yD.means, xbD.means, null);
  } else if (effect === "twoways") {
    const proj = createTwoWayProjector(panel, w);
    const yRes = proj.projectVector(y);
    const xbRes = proj.projectVector(xBeta);
    r2Within = squaredCorr(yRes.residual, xbRes.residual, w);
    const yE = demeanByEntity(y, panel, w);
    const xbE = demeanByEntity(xBeta, panel, w);
    r2Between = squaredCorr(yE.means, xbE.means, null);
  } else {
    const yD = demeanByEntity(y, panel, w);
    const xbD = demeanByEntity(xBeta, panel, w);
    r2Within = squaredCorr(yD.demeaned, xbD.demeaned, w);
    r2Between = squaredCorr(yD.means, xbD.means, null);
  }

  return { r2Within, r2Between, r2Overall };
}

export function computeGaussianInfoCriteria(rss, N, nMeanParams) {
  if (!(rss > 0) || !(N > 0)) {
    return { logLik: NaN, aic: NaN, bic: NaN, nParamsIC: nMeanParams + 1 };
  }
  const sigma2Mle = rss / N;
  const logLik = -0.5 * N * (Math.log(2 * Math.PI) + 1 + Math.log(sigma2Mle));
  const kIC = nMeanParams + 1;
  const aic = -2 * logLik + 2 * kIC;
  const bic = -2 * logLik + kIC * Math.log(N);
  return { logLik, aic, bic, nParamsIC: kIC };
}

function vectorSD(arr, weights = null) {
  const n = arr.length;
  if (n < 2) return 0;
  let sumW = 0;
  let mean = 0;
  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    sumW += w;
    mean += w * arr[i];
  }
  mean /= sumW;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    const d = arr[i] - mean;
    ss += w * d * d;
  }
  return Math.sqrt(ss / Math.max(1, sumW - 1));
}

function sliceColumns(X, keptCols) {
  const N = X.length;
  const r = keptCols.length;
  const out = new Array(N);
  for (let i = 0; i < N; i++) {
    const src = X[i];
    const row = new Float64Array(r);
    for (let j = 0; j < r; j++) row[j] = src[keptCols[j]];
    out[i] = row;
  }
  return out;
}

function computeLinearPredictorRaw(X, slopeOrigIndices, slopeBeta) {
  const N = X.length;
  const r = slopeOrigIndices.length;
  const xb = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const row = X[i];
    let s = 0;
    for (let j = 0; j < r; j++) s += row[slopeOrigIndices[j]] * slopeBeta[j];
    xb[i] = s;
  }
  return xb;
}

export function computePanelTypeIIITests(
  beta,
  cov,
  keptParamMeta,
  termSpecs,
  options = {}
) {
  const dfDenom = Math.max(1, options.dfDenom || 1);
  const useF = options.useF !== undefined ? Boolean(options.useF) : true;
  const rows = [];

  for (const term of termSpecs) {
    const paramIndices = [];
    for (let p = 0; p < keptParamMeta.length; p++) {
      if (keptParamMeta[p].termName === term.name && !keptParamMeta[p].isMundlakMean) {
        paramIndices.push(p);
      }
    }
    if (paramIndices.length === 0) {
      rows.push({
        term: term.label,
        isFactor: term.isFactor,
        isInteraction: term.isInteraction,
        df1: 0,
        df2: useF ? dfDenom : null,
        statistic: NaN,
        statType: useF ? "F" : "Chi2",
        pValue: NaN,
        omitted: true
      });
      continue;
    }
    const wTest = computeJointWaldTest(beta, cov, paramIndices, { dfDenom, useF });
    rows.push({
      term: term.label,
      isFactor: term.isFactor,
      isInteraction: term.isInteraction,
      df1: wTest.df1,
      df2: wTest.df2,
      statistic: wTest.statistic,
      chi2: wTest.chi2,
      fStat: wTest.fStat,
      statType: wTest.statType,
      pValue: wTest.pValue,
      omitted: false
    });
  }

  return rows;
}

function buildParameterList(
  allColMeta,
  keptColIndices,
  beta,
  inference,
  stdBetas,
  omittedReasonFn = null
) {
  const keptPosMap = new Map();
  keptColIndices.forEach((origIdx, pos) => keptPosMap.set(origIdx, pos));

  const rows = [];
  for (let c = 0; c < allColMeta.length; c++) {
    const meta = allColMeta[c];
    if (keptPosMap.has(c)) {
      const p = keptPosMap.get(c);
      rows.push({
        name: meta.name,
        label: meta.label,
        termName: meta.termName,
        origColIdx: meta.origColIdx,
        isIntercept: Boolean(meta.isIntercept),
        isMundlakMean: Boolean(meta.isMundlakMean),
        omitted: false,
        omittedReason: null,
        estimate: beta[p],
        se: inference.se[p],
        stat: inference.stat[p],
        statType: inference.statType,
        pValue: inference.pValue[p],
        ciLower: inference.ciLower[p],
        ciUpper: inference.ciUpper[p],
        stdBeta: stdBetas ? stdBetas[p] : NaN
      });
    } else {
      const reason = omittedReasonFn ? omittedReasonFn(meta) : "Collinear (omitted)";
      rows.push({
        name: meta.name,
        label: meta.label,
        termName: meta.termName,
        origColIdx: meta.origColIdx,
        isIntercept: Boolean(meta.isIntercept),
        isMundlakMean: Boolean(meta.isMundlakMean),
        omitted: true,
        omittedReason: reason,
        estimate: NaN,
        se: NaN,
        stat: NaN,
        statType: inference.statType,
        pValue: NaN,
        ciLower: NaN,
        ciUpper: NaN,
        stdBeta: NaN
      });
    }
  }
  return rows;
}

function traceProduct(A, B) {
  const r = A.length;
  let tr = 0;
  for (let i = 0; i < r; i++) {
    const ai = A[i];
    const bi = B[i];
    for (let j = 0; j < r; j++) tr += ai[j] * bi[j];
  }
  return tr;
}

function matMulSquare(A, B) {
  const r = A.length;
  const C = Array.from({ length: r }, () => new Float64Array(r));
  for (let i = 0; i < r; i++) {
    const ai = A[i];
    const ci = C[i];
    for (let k = 0; k < r; k++) {
      const aik = ai[k];
      if (aik === 0) continue;
      const bk = B[k];
      for (let j = 0; j < r; j++) ci[j] += aik * bk[j];
    }
  }
  return C;
}

function crossProdWeighted(X, weights = null) {
  const N = X.length;
  const r = N > 0 ? X[0].length : 0;
  const M = Array.from({ length: r }, () => new Float64Array(r));
  for (let i = 0; i < N; i++) {
    const w = weights ? weights[i] : 1;
    const row = X[i];
    for (let a = 0; a < r; a++) {
      const wxa = w * row[a];
      for (let b = a; b < r; b++) M[a][b] += wxa * row[b];
    }
  }
  for (let a = 0; a < r; a++) {
    for (let b = a + 1; b < r; b++) M[b][a] = M[a][b];
  }
  return M;
}

/* ============================================================================
 * 2. POOLED OLS (COMMON EFFECT MODEL / CEM)
 * ========================================================================== */

export function fitPooledOls(panel, options = {}) {
  const includeIntercept = options.includeIntercept !== undefined ? Boolean(options.includeIntercept) : true;
  const vceType = options.vceType || "conventional";
  const smallSample = options.smallSample !== undefined ? Boolean(options.smallSample) : true;
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const maxLag = options.maxLag !== undefined ? options.maxLag : null;
  const weights = panel.normWeights;
  const { N, G, T, y, X, colSpecs, termSpecs } = panel;

  const XDesign = includeIntercept ? prependIntercept(X) : X;
  const allMeta = [];
  if (includeIntercept) {
    allMeta.push({
      name: "(Intercept)",
      label: "(Intercept)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true
    });
  }
  for (let j = 0; j < colSpecs.length; j++) {
    allMeta.push({
      name: colSpecs[j].name,
      label: colSpecs[j].label,
      termName: colSpecs[j].termName,
      origColIdx: j,
      isIntercept: false
    });
  }

  const computeHat = vceType === "hc2" || vceType === "hc3";
  const qr = qrSolveRankRevealing(XDesign, y, weights, {
    relTol: 1e-7,
    computeHat,
    lockFirstCol: includeIntercept
  });
  const r = qr.rank;
  const dfResid = Math.max(1, N - r);

  const XKept = sliceColumns(XDesign, qr.keptCols);
  const vce = computePanelVce({
    X: XKept,
    residuals: qr.residuals,
    bread: qr.XtXInv,
    rss: qr.rss,
    dfResid,
    vceType,
    weights,
    hatDiag: qr.hatDiag,
    panel,
    smallSample,
    absorbedEffect: "none",
    hasIntercept: includeIntercept,
    maxLag
  });

  const inf = computeCoefficientInference(qr.beta, vce.cov, {
    dfInference: vce.dfInference,
    useT: vce.useT,
    ciLevel
  });

  const keptMeta = qr.keptCols.map((c) => allMeta[c]);
  const slopeParamIdx = [];
  const slopeOrigCols = [];
  const slopeBetas = [];
  for (let p = 0; p < keptMeta.length; p++) {
    if (!keptMeta[p].isIntercept) {
      slopeParamIdx.push(p);
      slopeOrigCols.push(keptMeta[p].origColIdx);
      slopeBetas.push(qr.beta[p]);
    }
  }

  const sdY = vectorSD(y, weights);
  const stdBetas = new Float64Array(r).fill(NaN);
  for (let p = 0; p < r; p++) {
    if (!keptMeta[p].isIntercept && sdY > 0) {
      const sdX = vectorSD(panel.XCols[keptMeta[p].origColIdx], weights);
      stdBetas[p] = qr.beta[p] * (sdX / sdY);
    }
  }

  let sumW = 0;
  let meanY = 0;
  for (let i = 0; i < N; i++) {
    const wi = weights ? weights[i] : 1;
    sumW += wi;
    meanY += wi * y[i];
  }
  meanY /= sumW;
  let tss = 0;
  for (let i = 0; i < N; i++) {
    const wi = weights ? weights[i] : 1;
    const d = includeIntercept ? y[i] - meanY : y[i];
    tss += wi * d * d;
  }

  const r2 = tss > 0 ? Math.max(0, 1 - qr.rss / tss) : 0;
  const kSlopes = slopeParamIdx.length;
  const dfTotal = includeIntercept ? Math.max(1, N - 1) : N;
  const adjR2 = tss > 0 ? 1 - (1 - r2) * (dfTotal / dfResid) : 0;

  const xBeta = computeLinearPredictorRaw(X, slopeOrigCols, slopeBetas);
  const r2Decomp = computePanelR2Decomposition(y, xBeta, panel, options.effect || "individual", weights);
  const ic = computeGaussianInfoCriteria(qr.rss, N, r);

  const jointTest = computeJointWaldTest(qr.beta, vce.cov, slopeParamIdx, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const typeIII = computePanelTypeIIITests(qr.beta, vce.cov, keptMeta, termSpecs, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const parameters = buildParameterList(allMeta, qr.keptCols, qr.beta, inf, stdBetas);

  return {
    estimator: "pooled",
    estimatorLabel: "Pooled OLS (Common Effect Model)",
    effect: "none",
    N,
    G,
    T,
    rank: r,
    kSlopes,
    dfAbsorbed: 0,
    dfResid,
    includeIntercept,
    beta: qr.beta,
    cov: vce.cov,
    keptParamMeta: keptMeta,
    parameters,
    droppedLabels: qr.droppedCols.map((c) => allMeta[c].label),
    vce,
    fit: {
      r2,
      adjR2,
      r2Within: r2Decomp.r2Within,
      r2Between: r2Decomp.r2Between,
      r2Overall: includeIntercept ? r2 : r2Decomp.r2Overall,
      rss: qr.rss,
      tss,
      rmse: Math.sqrt(qr.rss / dfResid),
      sigmaE: Math.sqrt(qr.rss / dfResid),
      ...ic
    },
    jointTest,
    typeIII,
    fitted: qr.fitted,
    xBeta,
    residuals: qr.residuals,
    rawResiduals: qr.residuals,
    warnings: [...vce.warnings]
  };
}

/* ============================================================================
 * 3. FIXED EFFECTS MODEL (WITHIN ESTIMATOR — 1-WAY & 2-WAY EXACT)
 * ========================================================================== */

export function fitFixedEffects(panel, options = {}) {
  const effect = options.effect || "individual";
  const vceType = options.vceType || "conventional";
  const smallSample = options.smallSample !== undefined ? Boolean(options.smallSample) : true;
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const maxLag = options.maxLag !== undefined ? options.maxLag : null;
  const weights = panel.normWeights;
  const { N, G, T, y, X, colSpecs, termSpecs, entities, times, entityOfRow, timeOfRow } = panel;

  const tr = transformWithin(y, X, panel, effect, weights);
  const { yTilde, XTilde, dfAbsorbed } = tr;

  const allSlopeMeta = colSpecs.map((cs, idx) => ({
    name: cs.name,
    label: cs.label,
    termName: cs.termName,
    origColIdx: idx,
    isIntercept: false,
    isTimeInvariant: cs.isTimeInvariant,
    isEntityInvariant: cs.isEntityInvariant
  }));

  const computeHat = vceType === "hc2" || vceType === "hc3";
  const qr = qrSolveRankRevealing(XTilde, yTilde, weights, { relTol: 1e-7, computeHat });
  const r = qr.rank;

  if (r === 0) {
    return {
      estimator: "fe",
      estimatorLabel: `Fixed Effects (${effect})`,
      effect,
      error:
        "All predictors were dropped due to collinearity with the absorbed fixed effects (e.g., all covariates are time-invariant or entity-invariant)."
    };
  }

  const dfResid = Math.max(1, N - dfAbsorbed - r);
  const XKeptTilde = sliceColumns(XTilde, qr.keptCols);
  const keptSlopeMeta = qr.keptCols.map((c) => allSlopeMeta[c]);

  const vce = computePanelVce({
    X: XKeptTilde,
    residuals: qr.residuals,
    bread: qr.XtXInv,
    rss: qr.rss,
    dfResid,
    vceType,
    weights,
    hatDiag: qr.hatDiag,
    panel,
    smallSample,
    absorbedEffect: effect,
    hasIntercept: false,
    maxLag
  });

  const xBeta = computeLinearPredictorRaw(X, qr.keptCols, qr.beta);
  const composite = new Float64Array(N);
  for (let i = 0; i < N; i++) composite[i] = y[i] - xBeta[i];

  let sumW = 0;
  let grandMeanY = 0;
  const grandMeanX = new Float64Array(r);
  for (let i = 0; i < N; i++) {
    const wi = weights ? weights[i] : 1;
    sumW += wi;
    grandMeanY += wi * y[i];
    const row = X[i];
    for (let j = 0; j < r; j++) grandMeanX[j] += wi * row[qr.keptCols[j]];
  }
  grandMeanY /= sumW;
  for (let j = 0; j < r; j++) grandMeanX[j] /= sumW;

  let grandIntercept = grandMeanY;
  for (let j = 0; j < r; j++) grandIntercept -= grandMeanX[j] * qr.beta[j];

  const sigmaE2 = qr.rss / dfResid;
  const sigmaE = Math.sqrt(sigmaE2);

  let entityEffects = null;
  let timeEffects = null;
  const absorbedByRow = new Float64Array(N);

  if (effect === "individual") {
    const dComp = demeanByEntity(composite, panel, weights);
    entityEffects = entities.map((ent, g) => {
      const level = dComp.means[g];
      const dev = level - grandIntercept;
      const seEff = Math.sqrt(sigmaE2 / Math.max(1, ent.T_i));
      return {
        idx: g,
        id: ent.key,
        label: ent.label,
        nObs: ent.T_i,
        effect: dev,
        level,
        se: seEff
      };
    });
    for (let i = 0; i < N; i++) absorbedByRow[i] = dComp.means[entityOfRow[i]] - grandIntercept;
  } else if (effect === "time") {
    const dComp = demeanByTime(composite, panel, weights);
    timeEffects = times.map((tm, t) => {
      const level = dComp.means[t];
      const dev = level - grandIntercept;
      const seEff = Math.sqrt(sigmaE2 / Math.max(1, tm.N_t));
      return {
        idx: t,
        id: tm.key,
        label: tm.label,
        nObs: tm.N_t,
        effect: dev,
        level,
        se: seEff
      };
    });
    for (let i = 0; i < N; i++) absorbedByRow[i] = dComp.means[timeOfRow[i]] - grandIntercept;
  } else {
    const proj = tr.projector || createTwoWayProjector(panel, weights);
    const pRes = proj.projectVector(composite);
    grandIntercept = pRes.grandMean;

    entityEffects = entities.map((ent, g) => {
      const dev = pRes.entityEffects[g];
      return {
        idx: g,
        id: ent.key,
        label: ent.label,
        nObs: ent.T_i,
        effect: dev,
        level: grandIntercept + dev,
        se: Math.sqrt(sigmaE2 / Math.max(1, ent.T_i))
      };
    });
    timeEffects = times.map((tm, t) => {
      const dev = pRes.timeEffects[t];
      return {
        idx: t,
        id: tm.key,
        label: tm.label,
        nObs: tm.N_t,
        effect: dev,
        level: grandIntercept + dev,
        se: Math.sqrt(sigmaE2 / Math.max(1, tm.N_t))
      };
    });
    for (let i = 0; i < N; i++) {
      absorbedByRow[i] = pRes.entityEffects[entityOfRow[i]] + pRes.timeEffects[timeOfRow[i]];
    }
  }

  let interceptVar = 0;
  for (let a = 0; a < r; a++) {
    for (let b = 0; b < r; b++) {
      interceptVar += grandMeanX[a] * vce.cov[a][b] * grandMeanX[b];
    }
  }
  if (vceType === "conventional") {
    interceptVar += (smallSample ? sigmaE2 : qr.rss / N) / N;
  } else if (vceType === "hc0" || vceType === "hc1" || vceType === "hc2" || vceType === "hc3") {
    let sumSqE = 0;
    for (let i = 0; i < N; i++) {
      const wi = weights ? weights[i] : 1;
      const we = wi * qr.residuals[i];
      sumSqE += we * we;
    }
    const hcScale = vceType === "hc1" ? N / dfResid : 1;
    interceptVar += (hcScale * sumSqE) / (sumW * sumW);
  }

  const interceptCovVec = new Float64Array(r);
  for (let a = 0; a < r; a++) {
    let s = 0;
    for (let b = 0; b < r; b++) s -= vce.cov[a][b] * grandMeanX[b];
    interceptCovVec[a] = s;
  }

  const betaWithInt = new Float64Array(r + 1);
  betaWithInt[0] = grandIntercept;
  for (let j = 0; j < r; j++) betaWithInt[j + 1] = qr.beta[j];

  const covWithInt = Array.from({ length: r + 1 }, () => new Float64Array(r + 1));
  covWithInt[0][0] = Math.max(0, interceptVar);
  for (let a = 0; a < r; a++) {
    covWithInt[0][a + 1] = interceptCovVec[a];
    covWithInt[a + 1][0] = interceptCovVec[a];
    for (let b = 0; b < r; b++) covWithInt[a + 1][b + 1] = vce.cov[a][b];
  }

  const infWithInt = computeCoefficientInference(betaWithInt, covWithInt, {
    dfInference: vce.dfInference,
    useT: vce.useT,
    ciLevel
  });

  const sdYTilde = vectorSD(yTilde, weights);
  const stdBetas = new Float64Array(r + 1).fill(NaN);
  for (let j = 0; j < r; j++) {
    if (sdYTilde > 0) {
      const xColT = new Float64Array(N);
      for (let i = 0; i < N; i++) xColT[i] = XKeptTilde[i][j];
      const sdXT = vectorSD(xColT, weights);
      stdBetas[j + 1] = qr.beta[j] * (sdXT / sdYTilde);
    }
  }

  const allMetaWithInt = [
    {
      name: "(Intercept)",
      label: "(Intercept)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true
    },
    ...allSlopeMeta
  ];
  const keptColsWithInt = [0, ...qr.keptCols.map((c) => c + 1)];
  const keptMetaWithInt = keptColsWithInt.map((c) => allMetaWithInt[c]);

  const parameters = buildParameterList(
    allMetaWithInt,
    keptColsWithInt,
    betaWithInt,
    infWithInt,
    stdBetas,
    (meta) => {
      if (meta.isTimeInvariant && (effect === "individual" || effect === "twoways")) {
        return "Time-invariant (omitted)";
      }
      if (meta.isEntityInvariant && (effect === "time" || effect === "twoways")) {
        return "Entity-invariant (omitted)";
      }
      return "Collinear with FE (omitted)";
    }
  );

  let tssWithin = 0;
  let tssOverall = 0;
  for (let i = 0; i < N; i++) {
    const wi = weights ? weights[i] : 1;
    tssWithin += wi * yTilde[i] * yTilde[i];
    const dy = y[i] - grandMeanY;
    tssOverall += wi * dy * dy;
  }
  const r2Within = tssWithin > 0 ? Math.max(0, 1 - qr.rss / tssWithin) : 0;
  const adjR2Within =
    tssWithin > 0 ? 1 - (1 - r2Within) * (Math.max(1, N - 1) / dfResid) : 0;
  const r2Lsdv = tssOverall > 0 ? Math.max(0, 1 - qr.rss / tssOverall) : 0;
  const adjR2Lsdv =
    tssOverall > 0 ? 1 - (1 - r2Lsdv) * (Math.max(1, N - 1) / dfResid) : 0;

  const r2Decomp = computePanelR2Decomposition(y, xBeta, panel, effect, weights);

  const primaryEffArr =
    effect === "time"
      ? timeEffects.map((e) => e.effect)
      : entityEffects.map((e) => e.effect);
  const sigmaU = vectorSD(primaryEffArr, null);
  const sigmaTimeEff =
    effect === "twoways" && timeEffects
      ? vectorSD(timeEffects.map((e) => e.effect), null)
      : null;
  const rho =
    sigmaU * sigmaU + sigmaE2 > 0
      ? (sigmaU * sigmaU) / (sigmaU * sigmaU + sigmaE2)
      : 0;

  let corrUXb = NaN;
  const r2UXb = squaredCorr(absorbedByRow, xBeta, weights);
  if (Number.isFinite(r2UXb)) {
    let mU = 0;
    let mX = 0;
    for (let i = 0; i < N; i++) {
      const wi = weights ? weights[i] : 1;
      mU += wi * absorbedByRow[i];
      mX += wi * xBeta[i];
    }
    mU /= sumW;
    mX /= sumW;
    let covUX = 0;
    for (let i = 0; i < N; i++) {
      const wi = weights ? weights[i] : 1;
      covUX += wi * (absorbedByRow[i] - mU) * (xBeta[i] - mX);
    }
    corrUXb = (covUX < 0 ? -1 : 1) * Math.sqrt(r2UXb);
  }

  const fittedFull = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    fittedFull[i] = grandIntercept + xBeta[i] + absorbedByRow[i];
  }

  const ic = computeGaussianInfoCriteria(qr.rss, N, r + dfAbsorbed);

  const slopeIndicesAll = Array.from({ length: r }, (_, i) => i);
  const jointTest = computeJointWaldTest(qr.beta, vce.cov, slopeIndicesAll, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const typeIII = computePanelTypeIIITests(qr.beta, vce.cov, keptSlopeMeta, termSpecs, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  return {
    estimator: "fe",
    estimatorLabel: `Fixed Effects (Within — ${formatPanelEffectLabel(effect)})`,
    effect,
    N,
    G,
    T,
    rank: r,
    kSlopes: r,
    dfAbsorbed,
    dfResid,
    includeIntercept: true,
    grandIntercept,
    betaSlopes: qr.beta,
    covSlopes: vce.cov,
    keptSlopeCols: qr.keptCols,
    keptSlopeMeta,
    beta: betaWithInt,
    cov: covWithInt,
    keptParamMeta: keptMetaWithInt,
    parameters,
    droppedLabels: qr.droppedCols.map((c) => allSlopeMeta[c].label),
    vce,
    fixedEffects: {
      entity: entityEffects,
      time: timeEffects,
      absorbedByRow
    },
    fit: {
      r2: r2Within,
      adjR2: adjR2Within,
      r2Within,
      adjR2Within,
      r2Between: r2Decomp.r2Between,
      r2Overall: r2Decomp.r2Overall,
      r2Lsdv,
      adjR2Lsdv,
      rss: qr.rss,
      tssWithin,
      tssOverall,
      rmse: sigmaE,
      sigmaE,
      sigmaU,
      sigmaTime: sigmaTimeEff,
      rho,
      corrUXb,
      ...ic
    },
    jointTest,
    typeIII,
    fitted: fittedFull,
    xBeta,
    residuals: qr.residuals,
    rawResiduals: composite,
    yTilde,
    XKeptTilde,
    warnings: [...vce.warnings]
  };
}

/* ============================================================================
 * 4. BETWEEN EFFECTS MODEL (STATA xtreg, be / R plm between)
 * ========================================================================== */

export function fitBetweenEffects(panel, options = {}) {
  const effect = options.effect === "time" ? "time" : "individual";
  const requestedVce = options.vceType || "conventional";
  const smallSample = options.smallSample !== undefined ? Boolean(options.smallSample) : true;
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const { N, G, T, y, X, colSpecs, termSpecs } = panel;

  const warnings = [];
  let vceType = requestedVce;
  if (
    vceType === "cluster_entity" ||
    vceType === "cluster_time" ||
    vceType === "cluster_twoway" ||
    vceType === "driscoll_kraay" ||
    vceType === "hac_panel"
  ) {
    warnings.push(
      `VCE "${vceType}" is not defined for aggregated Between Effects; White HC1 robust SE was used instead.`
    );
    vceType = "hc1";
  }

  const bt = transformBetween(y, X, panel, effect, panel.normWeights);
  const { yBar, XBar, M } = bt;
  const groupWeights = panel.isWeighted ? bt.groupWeights : null;

  const XDesign = prependIntercept(XBar);
  const allMeta = [
    {
      name: "(Intercept)",
      label: "(Intercept)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true
    },
    ...colSpecs.map((cs, idx) => ({
      name: cs.name,
      label: cs.label,
      termName: cs.termName,
      origColIdx: idx,
      isIntercept: false,
      isEntityInvariant: cs.isEntityInvariant,
      isTimeInvariant: cs.isTimeInvariant
    }))
  ];

  const computeHat = vceType === "hc2" || vceType === "hc3";
  const qr = qrSolveRankRevealing(XDesign, yBar, groupWeights, {
    relTol: 1e-7,
    computeHat,
    lockFirstCol: true
  });
  const r = qr.rank;

  if (M <= r) {
    return {
      estimator: "be",
      estimatorLabel: `Between Effects (${effect})`,
      effect,
      error: `Insufficient groups (M = ${M}) to estimate ${r} parameters in Between Effects regression.`
    };
  }

  const dfResid = Math.max(1, M - r);
  const XKept = sliceColumns(XDesign, qr.keptCols);
  const vce = computePanelVce({
    X: XKept,
    residuals: qr.residuals,
    bread: qr.XtXInv,
    rss: qr.rss,
    dfResid,
    vceType,
    weights: groupWeights,
    hatDiag: qr.hatDiag,
    panel: null,
    smallSample,
    absorbedEffect: "none",
    hasIntercept: true
  });

  const inf = computeCoefficientInference(qr.beta, vce.cov, {
    dfInference: vce.dfInference,
    useT: vce.useT,
    ciLevel
  });

  const keptMeta = qr.keptCols.map((c) => allMeta[c]);
  const slopeParamIdx = [];
  const slopeOrigCols = [];
  const slopeBetas = [];
  for (let p = 0; p < keptMeta.length; p++) {
    if (!keptMeta[p].isIntercept) {
      slopeParamIdx.push(p);
      slopeOrigCols.push(keptMeta[p].origColIdx);
      slopeBetas.push(qr.beta[p]);
    }
  }

  const sdYBar = vectorSD(yBar, groupWeights);
  const stdBetas = new Float64Array(r).fill(NaN);
  for (let p = 0; p < r; p++) {
    if (!keptMeta[p].isIntercept && sdYBar > 0) {
      const colB = new Float64Array(M);
      for (let g = 0; g < M; g++) colB[g] = XBar[g][keptMeta[p].origColIdx];
      stdBetas[p] = qr.beta[p] * (vectorSD(colB, groupWeights) / sdYBar);
    }
  }

  let sumW = 0;
  let meanYB = 0;
  for (let g = 0; g < M; g++) {
    const wg = groupWeights ? groupWeights[g] : 1;
    sumW += wg;
    meanYB += wg * yBar[g];
  }
  meanYB /= sumW;
  let tssB = 0;
  for (let g = 0; g < M; g++) {
    const wg = groupWeights ? groupWeights[g] : 1;
    const d = yBar[g] - meanYB;
    tssB += wg * d * d;
  }
  const r2Between = tssB > 0 ? Math.max(0, 1 - qr.rss / tssB) : 0;
  const adjR2Between = tssB > 0 ? 1 - (1 - r2Between) * (Math.max(1, M - 1) / dfResid) : 0;

  const xBeta = computeLinearPredictorRaw(X, slopeOrigCols, slopeBetas);
  const r2Decomp = computePanelR2Decomposition(y, xBeta, panel, effect, panel.normWeights);
  const ic = computeGaussianInfoCriteria(qr.rss, M, r);

  const jointTest = computeJointWaldTest(qr.beta, vce.cov, slopeParamIdx, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });
  const typeIII = computePanelTypeIIITests(qr.beta, vce.cov, keptMeta, termSpecs, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const parameters = buildParameterList(
    allMeta,
    qr.keptCols,
    qr.beta,
    inf,
    stdBetas,
    (meta) =>
      meta.isEntityInvariant && effect === "individual"
        ? "No between-entity variation (omitted)"
        : "Collinear (omitted)"
  );

  const interceptVal = keptMeta[0] && keptMeta[0].isIntercept ? qr.beta[0] : 0;
  const fullFitted = new Float64Array(N);
  const fullResid = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    fullFitted[i] = interceptVal + xBeta[i];
    fullResid[i] = y[i] - fullFitted[i];
  }

  return {
    estimator: "be",
    estimatorLabel: `Between Effects (${effect === "time" ? "Time Means" : "Entity Means"})`,
    effect,
    N,
    nGroupsUsed: M,
    G,
    T,
    rank: r,
    kSlopes: slopeParamIdx.length,
    dfAbsorbed: 0,
    dfResid,
    includeIntercept: true,
    beta: qr.beta,
    cov: vce.cov,
    keptParamMeta: keptMeta,
    parameters,
    droppedLabels: qr.droppedCols.map((c) => allMeta[c].label),
    vce,
    fit: {
      r2: r2Between,
      adjR2: adjR2Between,
      r2Within: r2Decomp.r2Within,
      r2Between,
      r2Overall: r2Decomp.r2Overall,
      rss: qr.rss,
      tss: tssB,
      rmse: Math.sqrt(qr.rss / dfResid),
      sigmaE: Math.sqrt(qr.rss / dfResid),
      ...ic
    },
    jointTest,
    typeIII,
    groupFitted: qr.fitted,
    groupResiduals: qr.residuals,
    fitted: fullFitted,
    xBeta,
    residuals: fullResid,
    rawResiduals: fullResid,
    warnings: [...warnings, ...vce.warnings]
  };
}

/* ============================================================================
 * 5. FIRST-DIFFERENCES MODEL (GAP-AWARE FD ESTIMATOR)
 * ========================================================================== */

export function fitFirstDifferences(panel, options = {}) {
  const includeIntercept = Boolean(options.fdIncludeIntercept);
  const allowGaps = Boolean(options.fdAllowGaps);
  const vceType = options.vceType || "conventional";
  const smallSample = options.smallSample !== undefined ? Boolean(options.smallSample) : true;
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const maxLag = options.maxLag !== undefined ? options.maxLag : null;
  const { N, y, X, colSpecs, termSpecs } = panel;

  const fd = transformFirstDifference(y, X, panel, { allowGaps });
  const { yDiff, XDiff, nDiff, obsIndices, entityOfDiff, timeOfDiff, nDroppedGaps } = fd;

  if (nDiff < 3) {
    return {
      estimator: "fd",
      estimatorLabel: "First Differences (FD)",
      effect: "individual",
      error: `Insufficient consecutive entity-time pairs for First Differences (nDiff = ${nDiff}).`
    };
  }

  let diffWeights = null;
  if (panel.normWeights) {
    diffWeights = new Float64Array(nDiff);
    let sw = 0;
    for (let d = 0; d < nDiff; d++) {
      const w = panel.normWeights[obsIndices[d]];
      diffWeights[d] = w;
      sw += w;
    }
    const sc = nDiff / sw;
    for (let d = 0; d < nDiff; d++) diffWeights[d] *= sc;
  }

  const XDesign = includeIntercept ? prependIntercept(XDiff) : XDiff;
  const allMeta = [];
  if (includeIntercept) {
    allMeta.push({
      name: "(Intercept / Drift)",
      label: "(Intercept / Drift)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true
    });
  }
  for (let j = 0; j < colSpecs.length; j++) {
    allMeta.push({
      name: colSpecs[j].name,
      label: colSpecs[j].label,
      termName: colSpecs[j].termName,
      origColIdx: j,
      isIntercept: false,
      isTimeInvariant: colSpecs[j].isTimeInvariant
    });
  }

  const computeHat = vceType === "hc2" || vceType === "hc3";
  const qr = qrSolveRankRevealing(XDesign, yDiff, diffWeights, {
    relTol: 1e-7,
    computeHat,
    lockFirstCol: includeIntercept
  });
  const r = qr.rank;
  if (r === 0 || nDiff <= r) {
    return {
      estimator: "fd",
      estimatorLabel: "First Differences (FD)",
      effect: "individual",
      error: "All predictors were dropped or degrees of freedom exhausted in First-Difference regression."
    };
  }

  const dfResid = Math.max(1, nDiff - r);
  const XKept = sliceColumns(XDesign, qr.keptCols);
  const vce = computePanelVce({
    X: XKept,
    residuals: qr.residuals,
    bread: qr.XtXInv,
    rss: qr.rss,
    dfResid,
    vceType,
    weights: diffWeights,
    hatDiag: qr.hatDiag,
    entityIds: entityOfDiff,
    timeIds: timeOfDiff,
    panel,
    smallSample,
    absorbedEffect: "none",
    hasIntercept: includeIntercept,
    maxLag
  });

  const inf = computeCoefficientInference(qr.beta, vce.cov, {
    dfInference: vce.dfInference,
    useT: vce.useT,
    ciLevel
  });

  const keptMeta = qr.keptCols.map((c) => allMeta[c]);
  const slopeParamIdx = [];
  const slopeOrigCols = [];
  const slopeBetas = [];
  for (let p = 0; p < keptMeta.length; p++) {
    if (!keptMeta[p].isIntercept) {
      slopeParamIdx.push(p);
      slopeOrigCols.push(keptMeta[p].origColIdx);
      slopeBetas.push(qr.beta[p]);
    }
  }

  const sdYDiff = vectorSD(yDiff, diffWeights);
  const stdBetas = new Float64Array(r).fill(NaN);
  for (let p = 0; p < r; p++) {
    if (!keptMeta[p].isIntercept && sdYDiff > 0) {
      const colD = new Float64Array(nDiff);
      for (let d = 0; d < nDiff; d++) colD[d] = XDiff[d][keptMeta[p].origColIdx];
      stdBetas[p] = qr.beta[p] * (vectorSD(colD, diffWeights) / sdYDiff);
    }
  }

  let sumW = 0;
  let meanYD = 0;
  for (let d = 0; d < nDiff; d++) {
    const wd = diffWeights ? diffWeights[d] : 1;
    sumW += wd;
    meanYD += wd * yDiff[d];
  }
  meanYD /= sumW;
  let tssDiff = 0;
  for (let d = 0; d < nDiff; d++) {
    const wd = diffWeights ? diffWeights[d] : 1;
    const dy = includeIntercept ? yDiff[d] - meanYD : yDiff[d];
    tssDiff += wd * dy * dy;
  }
  const r2Diff = tssDiff > 0 ? Math.max(0, 1 - qr.rss / tssDiff) : 0;
  const dfTotal = includeIntercept ? Math.max(1, nDiff - 1) : nDiff;
  const adjR2Diff = tssDiff > 0 ? 1 - (1 - r2Diff) * (dfTotal / dfResid) : 0;

  const xBeta = computeLinearPredictorRaw(X, slopeOrigCols, slopeBetas);
  const r2Decomp = computePanelR2Decomposition(y, xBeta, panel, "individual", panel.normWeights);
  const ic = computeGaussianInfoCriteria(qr.rss, nDiff, r);

  const jointTest = computeJointWaldTest(qr.beta, vce.cov, slopeParamIdx, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });
  const typeIII = computePanelTypeIIITests(qr.beta, vce.cov, keptMeta, termSpecs, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const parameters = buildParameterList(
    allMeta,
    qr.keptCols,
    qr.beta,
    inf,
    stdBetas,
    (meta) => (meta.isTimeInvariant ? "Time-invariant (omitted)" : "Collinear (omitted)")
  );

  const warnings = [...vce.warnings];
  if (nDroppedGaps > 0) {
    warnings.push(
      `${nDroppedGaps} observation(s) were skipped in First Differences due to non-consecutive time gaps.`
    );
  }

  return {
    estimator: "fd",
    estimatorLabel: "First Differences (FD)",
    effect: "individual",
    N: nDiff,
    NFull: N,
    G: new Set(entityOfDiff).size,
    T: new Set(timeOfDiff).size,
    rank: r,
    kSlopes: slopeParamIdx.length,
    dfAbsorbed: 0,
    dfResid,
    includeIntercept,
    nDroppedGaps,
    beta: qr.beta,
    cov: vce.cov,
    keptParamMeta: keptMeta,
    parameters,
    droppedLabels: qr.droppedCols.map((c) => allMeta[c].label),
    vce,
    fit: {
      r2: r2Diff,
      adjR2: adjR2Diff,
      r2Within: r2Decomp.r2Within,
      r2Between: r2Decomp.r2Between,
      r2Overall: r2Decomp.r2Overall,
      rss: qr.rss,
      tss: tssDiff,
      rmse: Math.sqrt(qr.rss / dfResid),
      sigmaE: Math.sqrt(qr.rss / dfResid),
      ...ic
    },
    jointTest,
    typeIII,
    obsIndices,
    entityOfDiff,
    timeOfDiff,
    fitted: qr.fitted,
    xBeta,
    residuals: qr.residuals,
    rawResiduals: qr.residuals,
    warnings
  };
}

/* ============================================================================
 * 6. RANDOM EFFECTS VARIANCE COMPONENT ESTIMATORS (5 METHODS + 1D PROFILE MLE)
 * ========================================================================== */

function estimateOneWayVarianceComponents(
  y,
  X,
  panel,
  effect,
  method,
  sigmaE2Override = null
) {
  const { N, G, T, entities, times } = panel;
  const isTime = effect === "time";
  const M = isTime ? T : G;
  const groupSizes = isTime
    ? times.map((t) => t.N_t)
    : entities.map((e) => e.T_i);

  const warnings = [];

  const wTr = transformWithin(y, X, panel, effect, null);
  const wQr = qrSolveRankRevealing(wTr.XTilde, wTr.yTilde, null, { relTol: 1e-7 });
  const kWithin = wQr.rank;
  const dfWithin = Math.max(1, N - M - kWithin);
  const sigmaE2Within =
    sigmaE2Override !== null && Number.isFinite(sigmaE2Override)
      ? sigmaE2Override
      : wQr.rss / dfWithin;

  if (method === "nerlove") {
    const sigmaE2 =
      sigmaE2Override !== null && Number.isFinite(sigmaE2Override)
        ? sigmaE2Override
        : wQr.rss / N;
    const comp = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      let xb = 0;
      for (let j = 0; j < kWithin; j++) xb += X[i][wQr.keptCols[j]] * wQr.beta[j];
      comp[i] = y[i] - xb;
    }
    const gMeans = isTime
      ? demeanByTime(comp, panel, null).means
      : demeanByEntity(comp, panel, null).means;
    const sdG = vectorSD(gMeans, null);
    const sigmaU2 = sdG * sdG;
    return {
      sigmaE2: Math.max(1e-18, sigmaE2),
      sigmaU2: Math.max(0, sigmaU2),
      methodUsed: "nerlove",
      warnings
    };
  }

  if (method === "walhus") {
    const XInt = prependIntercept(X);
    const ols = qrSolveRankRevealing(XInt, y, null, { relTol: 1e-7, lockFirstCol: true });
    const eOls = ols.residuals;
    const XKept = sliceColumns(XInt, ols.keptCols);
    const p = ols.rank;

    const eDem = isTime
      ? demeanByTime(eOls, panel, null)
      : demeanByEntity(eOls, panel, null);
    let qW = 0;
    for (let i = 0; i < N; i++) qW += eDem.demeaned[i] * eDem.demeaned[i];
    let qB = 0;
    for (let g = 0; g < M; g++) qB += groupSizes[g] * eDem.means[g] * eDem.means[g];

    const xDem = isTime
      ? demeanByTime(XKept, panel, null)
      : demeanByEntity(XKept, panel, null);
    const XtQX = crossProdWeighted(xDem.demeaned, null);
    const XtPX = Array.from({ length: p }, () => new Float64Array(p));
    const XtZZX = Array.from({ length: p }, () => new Float64Array(p));

    for (let g = 0; g < M; g++) {
      const mG = xDem.means[g];
      const Tg = groupSizes[g];
      const Tg2 = Tg * Tg;
      for (let a = 0; a < p; a++) {
        for (let b = a; b < p; b++) {
          const prod = mG[a] * mG[b];
          XtPX[a][b] += Tg * prod;
          XtZZX[a][b] += Tg2 * prod;
        }
      }
    }
    for (let a = 0; a < p; a++) {
      for (let b = a + 1; b < p; b++) {
        XtPX[b][a] = XtPX[a][b];
        XtZZX[b][a] = XtZZX[a][b];
      }
    }

    const B = ols.XtXInv;
    const trBQ = traceProduct(B, XtQX);
    const trBP = traceProduct(B, XtPX);
    const trBZZ = traceProduct(B, XtZZX);
    const B_XtQX = matMulSquare(B, XtQX);
    const B_XtPX = matMulSquare(B, XtPX);
    const B_XtZZX = matMulSquare(B, XtZZX);
    const trBQBZZ = traceProduct(B_XtQX, B_XtZZX);
    const trBPBZZ = traceProduct(B_XtPX, B_XtZZX);

    const a11 = Math.max(1e-8, N - M - trBQ);
    const a12 = Math.max(0, trBQBZZ);
    const a21 = Math.max(1e-8, M - trBP);
    const a22 = Math.max(1e-8, N - 2 * trBZZ + trBPBZZ);

    let sigmaE2 = sigmaE2Within;
    let sigmaU2 = 0;

    if (sigmaE2Override !== null && Number.isFinite(sigmaE2Override)) {
      sigmaE2 = sigmaE2Override;
      sigmaU2 = (qB - a21 * sigmaE2) / a22;
    } else {
      const det = a11 * a22 - a12 * a21;
      if (Math.abs(det) > 1e-12) {
        sigmaE2 = (a22 * qW - a12 * qB) / det;
        sigmaU2 = (-a21 * qW + a11 * qB) / det;
      }
    }

    if (!(sigmaE2 > 0)) {
      sigmaE2 = sigmaE2Within;
      warnings.push("Wallace-Hussain idiosyncratic variance was non-positive; Within MSE was substituted.");
    }
    if (sigmaU2 < 0) {
      sigmaU2 = 0;
      warnings.push("Estimated random-effect variance component was negative and truncated to 0.");
    }
    return { sigmaE2: Math.max(1e-18, sigmaE2), sigmaU2, methodUsed: "walhus", warnings };
  }

  if (method === "amemiya") {
    const comp = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      let xb = 0;
      for (let j = 0; j < kWithin; j++) xb += X[i][wQr.keptCols[j]] * wQr.beta[j];
      comp[i] = y[i] - xb;
    }
    const gDem = isTime
      ? demeanByTime(comp, panel, null)
      : demeanByEntity(comp, panel, null);
    let grandMeanC = 0;
    for (let i = 0; i < N; i++) grandMeanC += comp[i];
    grandMeanC /= N;

    let qB = 0;
    let sumT2 = 0;
    for (let g = 0; g < M; g++) {
      const Tg = groupSizes[g];
      const dev = gDem.means[g] - grandMeanC;
      qB += Tg * dev * dev;
      sumT2 += Tg * Tg;
    }

    let trTerm = 0;
    if (kWithin > 0) {
      const XKeptRaw = sliceColumns(X, wQr.keptCols);
      const xMeans = isTime
        ? demeanByTime(XKeptRaw, panel, null).means
        : demeanByEntity(XKeptRaw, panel, null).means;
      const xGrand = new Float64Array(kWithin);
      for (let g = 0; g < M; g++) {
        const Tg = groupSizes[g];
        for (let j = 0; j < kWithin; j++) xGrand[j] += Tg * xMeans[g][j];
      }
      for (let j = 0; j < kWithin; j++) xGrand[j] /= N;

      const XtP0X = Array.from({ length: kWithin }, () => new Float64Array(kWithin));
      for (let g = 0; g < M; g++) {
        const Tg = groupSizes[g];
        for (let a = 0; a < kWithin; a++) {
          const da = xMeans[g][a] - xGrand[a];
          for (let b = a; b < kWithin; b++) {
            XtP0X[a][b] += Tg * da * (xMeans[g][b] - xGrand[b]);
          }
        }
      }
      for (let a = 0; a < kWithin; a++) {
        for (let b = a + 1; b < kWithin; b++) XtP0X[b][a] = XtP0X[a][b];
      }
      trTerm = traceProduct(wQr.XtXInv, XtP0X);
    }

    const denomU = N - sumT2 / N;
    let sigmaU2 = denomU > 1e-12 ? (qB - sigmaE2Within * (M - 1 + trTerm)) / denomU : 0;
    if (sigmaU2 < 0) {
      sigmaU2 = 0;
      warnings.push("Amemiya random-effect variance component was negative and truncated to 0.");
    }
    return { sigmaE2: Math.max(1e-18, sigmaE2Within), sigmaU2, methodUsed: "amemiya", warnings };
  }

  const bt = transformBetween(y, X, panel, effect, null);
  const XBInt = prependIntercept(bt.XBar);
  const wB = Float64Array.from(groupSizes);
  const bQr = qrSolveRankRevealing(XBInt, bt.yBar, wB, { relTol: 1e-7, lockFirstCol: true });
  const dfBetween = M - bQr.rank;

  if (dfBetween <= 0) {
    warnings.push(
      `Swamy-Arora requires more groups (M = ${M}) than Between parameters (${bQr.rank}); switched to Amemiya estimator.`
    );
    const fb = estimateOneWayVarianceComponents(y, X, panel, effect, "amemiya", sigmaE2Override);
    return { ...fb, warnings: [...warnings, ...fb.warnings] };
  }

  const XBKept = sliceColumns(XBInt, bQr.keptCols);
  const wB2 = new Float64Array(M);
  for (let g = 0; g < M; g++) wB2[g] = groupSizes[g] * groupSizes[g];
  const XBW2X = crossProdWeighted(XBKept, wB2);
  const trTerm = traceProduct(bQr.XtXInv, XBW2X);

  const denom = N - trTerm;
  let sigmaU2 = denom > 1e-12 ? (bQr.rss - dfBetween * sigmaE2Within) / denom : 0;
  if (sigmaU2 < 0) {
    sigmaU2 = 0;
    warnings.push("Swamy-Arora random-effect variance component was negative and truncated to 0.");
  }

  return {
    sigmaE2: Math.max(1e-18, sigmaE2Within),
    sigmaU2,
    methodUsed: "swar",
    warnings
  };
}

function estimateOneWayRandomEffectsMLE(y, XInt, panel, effect) {
  const { N, G, T, entities, times } = panel;
  const isTime = effect === "time";
  const M = isTime ? T : G;
  const groupSizes = isTime
    ? times.map((t) => t.N_t)
    : entities.map((e) => e.T_i);

  function evalProfileLL(rho) {
    const safeRho = Math.max(0, Math.min(0.999999, rho));
    const gamma = safeRho / (1 - safeRho);
    const thetaVec = new Float64Array(M);
    let logDet = 0;
    for (let g = 0; g < M; g++) {
      const factor = 1 + groupSizes[g] * gamma;
      thetaVec[g] = 1 - 1 / Math.sqrt(factor);
      logDet += Math.log(factor);
    }

    const qd = transformQuasiDemean(y, XInt, panel, {
      effect,
      thetaEntity: isTime ? 0 : thetaVec,
      thetaTime: isTime ? thetaVec : 0,
      thetaGlobal: 0
    });

    const qr = qrSolveRankRevealing(qd.XStar, qd.yStar, null, {
      relTol: 1e-7,
      lockFirstCol: true
    });
    const sigmaE2 = Math.max(1e-24, qr.rss / N);
    const ll = -0.5 * N * (Math.log(2 * Math.PI) + 1 + Math.log(sigmaE2)) - 0.5 * logDet;
    return {
      ll,
      rho: safeRho,
      gamma,
      sigmaE2,
      sigmaU2: gamma * sigmaE2,
      thetaVec,
      qr,
      qd
    };
  }

  const boundary = evalProfileLL(0);

  const gridPoints = [
    0, 0.005, 0.02, 0.05, 0.1, 0.18, 0.28, 0.4, 0.52, 0.64,
    0.75, 0.84, 0.91, 0.95, 0.975, 0.99, 0.996
  ];
  let bestIdx = 0;
  let bestRes = boundary;

  for (let i = 1; i < gridPoints.length; i++) {
    const res = evalProfileLL(gridPoints[i]);
    if (res.ll > bestRes.ll) {
      bestRes = res;
      bestIdx = i;
    }
  }

  let lo = bestIdx > 0 ? gridPoints[bestIdx - 1] : 0;
  let hi = bestIdx < gridPoints.length - 1 ? gridPoints[bestIdx + 1] : 0.9999;
  const phi = (Math.sqrt(5) - 1) / 2;

  let c = hi - phi * (hi - lo);
  let d = lo + phi * (hi - lo);
  let fc = evalProfileLL(c);
  let fd = evalProfileLL(d);

  for (let iter = 0; iter < 55; iter++) {
    if (hi - lo < 1e-8) break;
    if (fc.ll > fd.ll) {
      hi = d;
      d = c;
      fd = fc;
      c = hi - phi * (hi - lo);
      fc = evalProfileLL(c);
    } else {
      lo = c;
      c = d;
      fc = fd;
      d = lo + phi * (hi - lo);
      fd = evalProfileLL(d);
    }
  }

  let opt = fc.ll >= fd.ll ? fc : fd;
  if (boundary.ll >= opt.ll) opt = boundary;

  const lrStat = Math.max(0, 2 * (opt.ll - boundary.ll));
  const lrPValue = lrStat > 1e-12 ? 0.5 * chiSquarePValue(lrStat, 1) : 1.0;

  return {
    sigmaE2: opt.sigmaE2,
    sigmaU2: opt.sigmaU2,
    rho: opt.rho,
    logLik: opt.ll,
    logLikNullOls: boundary.ll,
    lrTestSigmaU: {
      statistic: lrStat,
      pValue: lrPValue,
      distribution: "0.5*chi2(0) + 0.5*chi2(1)"
    }
  };
}

/* ============================================================================
 * 7. RANDOM EFFECTS MODEL (GLS / MLE — 1-WAY & 2-WAY)
 * ========================================================================== */

export function fitRandomEffects(panel, options = {}) {
  const effect = options.effect || "individual";
  const remMethod = options.remMethod || "swar";
  const vceType = options.vceType || "conventional";
  const smallSample = options.smallSample !== undefined ? Boolean(options.smallSample) : false;
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const maxLag = options.maxLag !== undefined ? options.maxLag : null;

  const { N, G, T, y, X, colSpecs, termSpecs, entities, times, structure } = panel;
  const warnings = [];

  if (panel.isWeighted) {
    warnings.push(
      "Analytical weights are ignored in Random Effects GLS variance-component estimation (unweighted GLS applied)."
    );
  }

  const XInt = prependIntercept(X);
  const allMeta = [
    {
      name: "(Intercept)",
      label: "(Intercept)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true
    },
    ...colSpecs.map((cs, idx) => ({
      name: cs.name,
      label: cs.label,
      termName: cs.termName,
      origColIdx: idx,
      isIntercept: false
    }))
  ];

  let sigmaE2 = 1;
  let sigmaU2 = 0;
  let sigmaTime2 = 0;
  let methodUsed = remMethod;
  let mleInfo = null;
  let thetaCfg = null;
  let thetaSummary = null;

  if (effect === "individual" || effect === "time") {
    const isTime = effect === "time";
    const M = isTime ? T : G;
    const groupSizes = isTime
      ? times.map((t) => t.N_t)
      : entities.map((e) => e.T_i);

    if (remMethod === "mle") {
      mleInfo = estimateOneWayRandomEffectsMLE(y, XInt, panel, effect);
      sigmaE2 = mleInfo.sigmaE2;
      sigmaU2 = isTime ? 0 : mleInfo.sigmaU2;
      sigmaTime2 = isTime ? mleInfo.sigmaU2 : 0;
      methodUsed = "mle";
    } else {
      const vc = estimateOneWayVarianceComponents(y, X, panel, effect, remMethod);
      sigmaE2 = vc.sigmaE2;
      sigmaU2 = isTime ? 0 : vc.sigmaU2;
      sigmaTime2 = isTime ? vc.sigmaU2 : 0;
      methodUsed = vc.methodUsed;
      warnings.push(...vc.warnings);
    }

    const sigComp2 = isTime ? sigmaTime2 : sigmaU2;
    const thetaVec = new Float64Array(M);
    let thMin = Infinity;
    let thMax = -Infinity;
    for (let g = 0; g < M; g++) {
      const th =
        sigComp2 > 0
          ? 1 - Math.sqrt(sigmaE2 / (sigmaE2 + groupSizes[g] * sigComp2))
          : 0;
      thetaVec[g] = th;
      if (th < thMin) thMin = th;
      if (th > thMax) thMax = th;
    }
    const sortedTh = Array.from(thetaVec).sort((a, b) => a - b);
    const thMed =
      M % 2 === 1
        ? sortedTh[(M - 1) / 2]
        : 0.5 * (sortedTh[M / 2 - 1] + sortedTh[M / 2]);

    thetaCfg = {
      effect,
      thetaEntity: isTime ? 0 : thetaVec,
      thetaTime: isTime ? thetaVec : 0,
      thetaGlobal: 0
    };
    thetaSummary = { min: thMin, median: thMed, max: thMax };
  } else {
    let effMethod = remMethod;
    if (remMethod === "mle") {
      warnings.push(
        "Exact 1D Profile MLE is defined for One-Way Random Effects; switched to Amemiya variance components for Two-Way RE."
      );
      effMethod = "amemiya";
    }
    if (!structure.isBalanced) {
      warnings.push(
        "Two-Way Random Effects uses the Fuller-Battese approximation on unbalanced panels."
      );
    }

    let sigmaE2Tw;
    if (effMethod === "walhus") {
      const olsTw = qrSolveRankRevealing(XInt, y, null, { relTol: 1e-7, lockFirstCol: true });
      const proj = createTwoWayProjector(panel, null);
      const eTw = proj.projectVector(olsTw.residuals).residual;
      let qTw = 0;
      for (let i = 0; i < N; i++) qTw += eTw[i] * eTw[i];
      sigmaE2Tw = Math.max(1e-18, qTw / Math.max(1, N - proj.dfAbsorbed));
    } else {
      const twTr = transformWithin(y, X, panel, "twoways", null);
      const twQr = qrSolveRankRevealing(twTr.XTilde, twTr.yTilde, null, { relTol: 1e-7 });
      const dfTw = Math.max(1, N - twTr.dfAbsorbed - twQr.rank);
      sigmaE2Tw = Math.max(1e-18, effMethod === "nerlove" ? twQr.rss / N : twQr.rss / dfTw);
    }

    const vcE = estimateOneWayVarianceComponents(y, X, panel, "individual", effMethod, sigmaE2Tw);
    const vcT = estimateOneWayVarianceComponents(y, X, panel, "time", effMethod, sigmaE2Tw);
    sigmaE2 = sigmaE2Tw;
    sigmaU2 = Math.max(0, vcE.sigmaU2);
    sigmaTime2 = Math.max(0, vcT.sigmaU2);
    methodUsed = effMethod;
    warnings.push(...vcE.warnings, ...vcT.warnings);

    const thetaE = new Float64Array(G);
    for (let g = 0; g < G; g++) {
      const Tg = entities[g].T_i;
      thetaE[g] = 1 - Math.sqrt(sigmaE2 / (sigmaE2 + Tg * sigmaU2));
    }
    const thetaT = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      const Nt = times[t].N_t;
      thetaT[t] = 1 - Math.sqrt(sigmaE2 / (sigmaE2 + Nt * sigmaTime2));
    }
    const thetaG = new Float64Array(N);
    let thMin = Infinity;
    let thMax = -Infinity;
    for (let i = 0; i < N; i++) {
      const Tg = entities[panel.entityOfRow[i]].T_i;
      const Nt = times[panel.timeOfRow[i]].N_t;
      const l3 = sigmaE2 + Tg * sigmaU2 + Nt * sigmaTime2;
      const a1 = thetaE[panel.entityOfRow[i]];
      const a2 = thetaT[panel.timeOfRow[i]];
      thetaG[i] = a1 + a2 - 1 + Math.sqrt(sigmaE2 / l3);
      if (a1 < thMin) thMin = a1;
      if (a1 > thMax) thMax = a1;
    }

    thetaCfg = {
      effect: "twoways",
      thetaEntity: thetaE,
      thetaTime: thetaT,
      thetaGlobal: thetaG
    };
    thetaSummary = {
      entityMin: Math.min(...thetaE),
      entityMax: Math.max(...thetaE),
      timeMin: Math.min(...thetaT),
      timeMax: Math.max(...thetaT),
      globalMin: Math.min(...thetaG),
      globalMax: Math.max(...thetaG),
      min: thMin,
      median: 0.5 * (thMin + thMax),
      max: thMax
    };
  }

  const { yStar, XStar } = transformQuasiDemean(y, XInt, panel, thetaCfg);
  const computeHat = vceType === "hc2" || vceType === "hc3";
  const qr = qrSolveRankRevealing(XStar, yStar, null, {
    relTol: 1e-7,
    computeHat,
    lockFirstCol: true
  });
  const r = qr.rank;
  const dfResid = Math.max(1, N - r);
  const XKeptStar = sliceColumns(XStar, qr.keptCols);

  const convSigma2 =
    vceType === "conventional"
      ? methodUsed === "mle"
        ? qr.rss / N
        : qr.rss / dfResid
      : null;

  const vce = computePanelVce({
    X: XKeptStar,
    residuals: qr.residuals,
    bread: qr.XtXInv,
    rss: qr.rss,
    dfResid,
    vceType,
    weights: null,
    hatDiag: qr.hatDiag,
    panel,
    smallSample: methodUsed === "mle" ? false : smallSample,
    absorbedEffect: "none",
    hasIntercept: true,
    maxLag,
    sigma2Override: convSigma2
  });

  const inf = computeCoefficientInference(qr.beta, vce.cov, {
    dfInference: vce.dfInference,
    useT: vce.useT,
    ciLevel
  });

  const keptMeta = qr.keptCols.map((c) => allMeta[c]);
  const slopeParamIdx = [];
  const slopeOrigCols = [];
  const slopeBetas = [];
  for (let p = 0; p < keptMeta.length; p++) {
    if (!keptMeta[p].isIntercept) {
      slopeParamIdx.push(p);
      slopeOrigCols.push(keptMeta[p].origColIdx);
      slopeBetas.push(qr.beta[p]);
    }
  }

  const sdY = vectorSD(y, null);
  const stdBetas = new Float64Array(r).fill(NaN);
  for (let p = 0; p < r; p++) {
    if (!keptMeta[p].isIntercept && sdY > 0) {
      stdBetas[p] = qr.beta[p] * (vectorSD(panel.XCols[keptMeta[p].origColIdx], null) / sdY);
    }
  }

  const interceptVal = keptMeta[0] && keptMeta[0].isIntercept ? qr.beta[0] : 0;
  const xBeta = computeLinearPredictorRaw(X, slopeOrigCols, slopeBetas);
  const fittedRaw = new Float64Array(N);
  const rawResiduals = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    fittedRaw[i] = interceptVal + xBeta[i];
    rawResiduals[i] = y[i] - fittedRaw[i];
  }

  let meanYS = 0;
  for (let i = 0; i < N; i++) meanYS += yStar[i];
  meanYS /= N;
  let tssStar = 0;
  for (let i = 0; i < N; i++) {
    const d = yStar[i] - meanYS;
    tssStar += d * d;
  }
  const r2Gls = tssStar > 0 ? Math.max(0, 1 - qr.rss / tssStar) : 0;
  const adjR2Gls = tssStar > 0 ? 1 - (1 - r2Gls) * (Math.max(1, N - 1) / dfResid) : 0;

  const r2Decomp = computePanelR2Decomposition(y, xBeta, panel, effect, null);

  const totalVar = sigmaE2 + sigmaU2 + sigmaTime2;
  const rhoEntity = totalVar > 0 ? sigmaU2 / totalVar : 0;
  const rhoTime = totalVar > 0 ? sigmaTime2 / totalVar : 0;
  const rhoIdios = totalVar > 0 ? sigmaE2 / totalVar : 1;

  let ic;
  if (mleInfo) {
    const kIC = r + 2;
    ic = {
      logLik: mleInfo.logLik,
      aic: -2 * mleInfo.logLik + 2 * kIC,
      bic: -2 * mleInfo.logLik + kIC * Math.log(N),
      nParamsIC: kIC
    };
  } else {
    const nVarComps = effect === "twoways" ? 3 : 2;
    ic = computeGaussianInfoCriteria(qr.rss, N, r + nVarComps - 1);
  }

  const jointTest = computeJointWaldTest(qr.beta, vce.cov, slopeParamIdx, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });
  const typeIII = computePanelTypeIIITests(qr.beta, vce.cov, keptMeta, termSpecs, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const parameters = buildParameterList(allMeta, qr.keptCols, qr.beta, inf, stdBetas);

  return {
    estimator: "re",
    estimatorLabel: `Random Effects (${formatRemMethodLabel(methodUsed)} — ${formatPanelEffectLabel(effect)})`,
    effect,
    remMethod: methodUsed,
    N,
    G,
    T,
    rank: r,
    kSlopes: slopeParamIdx.length,
    dfAbsorbed: 0,
    dfResid,
    includeIntercept: true,
    beta: qr.beta,
    cov: vce.cov,
    keptParamMeta: keptMeta,
    parameters,
    droppedLabels: qr.droppedCols.map((c) => allMeta[c].label),
    vce,
    varianceComponents: {
      sigmaE: Math.sqrt(sigmaE2),
      sigmaE2,
      sigmaU: Math.sqrt(sigmaU2),
      sigmaU2,
      sigmaTime: effect === "twoways" || effect === "time" ? Math.sqrt(sigmaTime2) : null,
      sigmaTime2: effect === "twoways" || effect === "time" ? sigmaTime2 : null,
      rho: effect === "time" ? rhoTime : rhoEntity,
      rhoEntity,
      rhoTime,
      rhoIdios,
      theta: thetaSummary,
      lrTestSigmaU: mleInfo ? mleInfo.lrTestSigmaU : null
    },
    fit: {
      r2: r2Gls,
      adjR2: adjR2Gls,
      r2Within: r2Decomp.r2Within,
      r2Between: r2Decomp.r2Between,
      r2Overall: r2Decomp.r2Overall,
      rss: qr.rss,
      tss: tssStar,
      rmse: Math.sqrt(qr.rss / dfResid),
      sigmaE: Math.sqrt(sigmaE2),
      sigmaU: Math.sqrt(sigmaU2),
      rho: effect === "time" ? rhoTime : rhoEntity,
      ...ic
    },
    jointTest,
    typeIII,
    fitted: fittedRaw,
    fittedStar: qr.fitted,
    xBeta,
    residuals: qr.residuals,
    rawResiduals,
    warnings: [...warnings, ...vce.warnings]
  };
}

/* ============================================================================
 * 8. CORRELATED RANDOM EFFECTS (CRE / MUNDLAK-ALLISON HYBRID)
 * ========================================================================== */

export function fitCreMundlak(panel, options = {}) {
  const remMethod = options.remMethod && options.remMethod !== "mle" ? options.remMethod : "swar";
  const vceType = options.vceType || "conventional";
  const smallSample = options.smallSample !== undefined ? Boolean(options.smallSample) : false;
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const maxLag = options.maxLag !== undefined ? options.maxLag : null;

  const { N, G, T, y, X, colSpecs, termSpecs, entityOfRow, entities } = panel;
  const warnings = [];

  const tvIndices = [];
  for (let j = 0; j < colSpecs.length; j++) {
    if (!colSpecs[j].isTimeInvariant && !colSpecs[j].isConstant) {
      tvIndices.push(j);
    }
  }

  if (tvIndices.length === 0) {
    return {
      estimator: "cre",
      estimatorLabel: "Correlated Random Effects (Mundlak-Allison)",
      effect: "individual",
      error: "No time-varying predictors detected; Mundlak entity-mean augmentation cannot be constructed."
    };
  }

  const { means: xEntMeans } = demeanByEntity(X, panel, null);
  const K = colSpecs.length;
  const KCre = K + tvIndices.length;

  const XCre = new Array(N);
  for (let i = 0; i < N; i++) {
    const g = entityOfRow[i];
    const row = new Float64Array(KCre);
    for (let j = 0; j < K; j++) row[j] = X[i][j];
    for (let m = 0; m < tvIndices.length; m++) {
      row[K + m] = xEntMeans[g][tvIndices[m]];
    }
    XCre[i] = row;
  }

  const allMeta = [
    {
      name: "(Intercept)",
      label: "(Intercept)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true,
      isMundlakMean: false
    },
    ...colSpecs.map((cs, idx) => ({
      name: cs.name,
      label: cs.label,
      termName: cs.termName,
      origColIdx: idx,
      isIntercept: false,
      isMundlakMean: false
    })),
    ...tvIndices.map((origIdx) => ({
      name: `Mean(${colSpecs[origIdx].name})`,
      label: `Mean(${colSpecs[origIdx].label})`,
      termName: `Mean(${colSpecs[origIdx].termName})`,
      origColIdx: origIdx,
      isIntercept: false,
      isMundlakMean: true
    }))
  ];

  const vc = estimateOneWayVarianceComponents(y, XCre, panel, "individual", remMethod);
  const sigmaE2 = vc.sigmaE2;
  const sigmaU2 = vc.sigmaU2;
  warnings.push(...vc.warnings);

  const thetaVec = new Float64Array(G);
  let thMin = Infinity;
  let thMax = -Infinity;
  for (let g = 0; g < G; g++) {
    const th =
      sigmaU2 > 0
        ? 1 - Math.sqrt(sigmaE2 / (sigmaE2 + entities[g].T_i * sigmaU2))
        : 0;
    thetaVec[g] = th;
    if (th < thMin) thMin = th;
    if (th > thMax) thMax = th;
  }

  const XCreInt = prependIntercept(XCre);
  const { yStar, XStar } = transformQuasiDemean(y, XCreInt, panel, {
    effect: "individual",
    thetaEntity: thetaVec,
    thetaTime: 0,
    thetaGlobal: 0
  });

  const computeHat = vceType === "hc2" || vceType === "hc3";
  const qr = qrSolveRankRevealing(XStar, yStar, null, {
    relTol: 1e-7,
    computeHat,
    lockFirstCol: true
  });
  const r = qr.rank;
  const dfResid = Math.max(1, N - r);
  const XKeptStar = sliceColumns(XStar, qr.keptCols);

  const vce = computePanelVce({
    X: XKeptStar,
    residuals: qr.residuals,
    bread: qr.XtXInv,
    rss: qr.rss,
    dfResid,
    vceType,
    weights: null,
    hatDiag: qr.hatDiag,
    panel,
    smallSample,
    absorbedEffect: "none",
    hasIntercept: true,
    maxLag,
    sigma2Override: vceType === "conventional" ? qr.rss / dfResid : null
  });

  const inf = computeCoefficientInference(qr.beta, vce.cov, {
    dfInference: vce.dfInference,
    useT: vce.useT,
    ciLevel
  });

  const keptMeta = qr.keptCols.map((c) => allMeta[c]);
  const slopeParamIdx = [];
  const mundlakParamIdx = [];
  for (let p = 0; p < keptMeta.length; p++) {
    if (!keptMeta[p].isIntercept) slopeParamIdx.push(p);
    if (keptMeta[p].isMundlakMean) mundlakParamIdx.push(p);
  }

  const mundlakTest = computeJointWaldTest(qr.beta, vce.cov, mundlakParamIdx, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const jointTest = computeJointWaldTest(qr.beta, vce.cov, slopeParamIdx, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const typeIII = computePanelTypeIIITests(qr.beta, vce.cov, keptMeta, termSpecs, {
    dfDenom: vce.dfInference,
    useF: vce.useT
  });

  const fittedRaw = new Float64Array(N);
  const xBeta = new Float64Array(N);
  const rawResiduals = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let xb = 0;
    let yh = 0;
    for (let p = 0; p < r; p++) {
      const val = XCreInt[i][qr.keptCols[p]] * qr.beta[p];
      yh += val;
      if (!keptMeta[p].isIntercept) xb += val;
    }
    fittedRaw[i] = yh;
    xBeta[i] = xb;
    rawResiduals[i] = y[i] - yh;
  }

  let meanYS = 0;
  for (let i = 0; i < N; i++) meanYS += yStar[i];
  meanYS /= N;
  let tssStar = 0;
  for (let i = 0; i < N; i++) {
    const d = yStar[i] - meanYS;
    tssStar += d * d;
  }
  const r2Gls = tssStar > 0 ? Math.max(0, 1 - qr.rss / tssStar) : 0;
  const adjR2Gls = tssStar > 0 ? 1 - (1 - r2Gls) * (Math.max(1, N - 1) / dfResid) : 0;
  const r2Decomp = computePanelR2Decomposition(y, xBeta, panel, "individual", null);
  const ic = computeGaussianInfoCriteria(qr.rss, N, r + 1);

  const rho = sigmaE2 + sigmaU2 > 0 ? sigmaU2 / (sigmaE2 + sigmaU2) : 0;
  const parameters = buildParameterList(allMeta, qr.keptCols, qr.beta, inf, null);

  return {
    estimator: "cre",
    estimatorLabel: "Correlated Random Effects (Mundlak-Allison Hybrid)",
    effect: "individual",
    remMethod: vc.methodUsed,
    N,
    G,
    T,
    rank: r,
    kSlopes: slopeParamIdx.length,
    dfAbsorbed: 0,
    dfResid,
    includeIntercept: true,
    beta: qr.beta,
    cov: vce.cov,
    keptParamMeta: keptMeta,
    parameters,
    droppedLabels: qr.droppedCols.map((c) => allMeta[c].label),
    vce,
    mundlakTest,
    varianceComponents: {
      sigmaE: Math.sqrt(sigmaE2),
      sigmaE2,
      sigmaU: Math.sqrt(sigmaU2),
      sigmaU2,
      sigmaTime: null,
      sigmaTime2: null,
      rho,
      rhoEntity: rho,
      rhoTime: 0,
      rhoIdios: 1 - rho,
      theta: { min: thMin, median: 0.5 * (thMin + thMax), max: thMax },
      lrTestSigmaU: null
    },
    fit: {
      r2: r2Gls,
      adjR2: adjR2Gls,
      r2Within: r2Decomp.r2Within,
      r2Between: r2Decomp.r2Between,
      r2Overall: r2Decomp.r2Overall,
      rss: qr.rss,
      tss: tssStar,
      rmse: Math.sqrt(qr.rss / dfResid),
      sigmaE: Math.sqrt(sigmaE2),
      sigmaU: Math.sqrt(sigmaU2),
      rho,
      ...ic
    },
    jointTest,
    typeIII,
    fitted: fittedRaw,
    xBeta,
    residuals: qr.residuals,
    rawResiduals,
    warnings: [...warnings, ...vce.warnings]
  };
}

/* ============================================================================
 * 9. SIDE-BY-SIDE COMPARISON SUITE (CEM vs FEM vs REM WITH EXPLICIT SPECS)
 * ========================================================================== */

/**
 * Fits Pooled OLS (CEM), Fixed Effects (FEM), and Random Effects (REM) side-by-side.
 * Supports explicit per-model options (`cemOpts`, `femOpts`, `remOpts`) and returns
 * transparent specification summaries for APA footnotes.
 */
export function fitPanelComparisonSuite(panel, options = {}) {
  const defaultEffect = options.effect || "individual";
  const defaultRemMethod = options.remMethod || "swar";
  const defaultVce = options.vceType || "conventional";
  const defaultCi = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const defaultLag = options.maxLag !== undefined ? options.maxLag : null;

  const cemIn = options.cemOpts || {};
  const femIn = options.femOpts || {};
  const remIn = options.remOpts || {};

  const femEffect = femIn.effect || defaultEffect;
  const remEffect = remIn.effect || defaultEffect;

  const cemOpts = {
    includeIntercept: cemIn.includeIntercept !== undefined ? Boolean(cemIn.includeIntercept) : true,
    vceType: cemIn.vceType || defaultVce,
    smallSample:
      cemIn.smallSample !== undefined
        ? Boolean(cemIn.smallSample)
        : options.smallSample !== undefined
        ? Boolean(options.smallSample)
        : true,
    ciLevel: cemIn.ciLevel !== undefined ? Number(cemIn.ciLevel) : defaultCi,
    maxLag: cemIn.maxLag !== undefined ? cemIn.maxLag : defaultLag,
    effect: femEffect
  };

  const femOpts = {
    effect: femEffect,
    vceType: femIn.vceType || defaultVce,
    smallSample:
      femIn.smallSample !== undefined
        ? Boolean(femIn.smallSample)
        : options.smallSample !== undefined
        ? Boolean(options.smallSample)
        : true,
    ciLevel: femIn.ciLevel !== undefined ? Number(femIn.ciLevel) : defaultCi,
    maxLag: femIn.maxLag !== undefined ? femIn.maxLag : defaultLag
  };

  const remOpts = {
    effect: remEffect,
    remMethod: remIn.remMethod || defaultRemMethod,
    vceType: remIn.vceType || defaultVce,
    smallSample:
      remIn.smallSample !== undefined
        ? Boolean(remIn.smallSample)
        : options.smallSample !== undefined
        ? Boolean(options.smallSample)
        : false,
    ciLevel: remIn.ciLevel !== undefined ? Number(remIn.ciLevel) : defaultCi,
    maxLag: remIn.maxLag !== undefined ? remIn.maxLag : defaultLag
  };

  const cem = fitPooledOls(panel, cemOpts);
  const fem = fitFixedEffects(panel, femOpts);
  const rem = fitRandomEffects(panel, remOpts);

  const paramNames = ["(Intercept)", ...panel.colSpecs.map((c) => c.label)];
  const mapByLabel = (model) => {
    const m = new Map();
    if (model && !model.error && Array.isArray(model.parameters)) {
      for (const p of model.parameters) m.set(p.label, p);
    }
    return m;
  };
  const cemMap = mapByLabel(cem);
  const femMap = mapByLabel(fem);
  const remMap = mapByLabel(rem);

  const alignedRows = paramNames.map((label) => ({
    label,
    cem: cemMap.get(label) || null,
    fem: femMap.get(label) || null,
    rem: remMap.get(label) || null
  }));

  const fmtDist = (m, fallbackSmall) => {
    const useT = m?.vce?.useT !== undefined ? m.vce.useT : fallbackSmall;
    return useT ? "t-dist" : "z-dist";
  };
  const fmtVce = (m, fallbackType) => {
    const base = m?.vce?.vceLabel || fallbackType || "Conventional";
    const lag = m?.vce?.lagUsed;
    return lag !== null && lag !== undefined && lag > 0 ? `${base}, lag=${lag}` : base;
  };

  const actualRemMethod = rem && !rem.error ? rem.remMethod : remOpts.remMethod;

  const specs = {
    cem: `Pooled OLS (${cemOpts.includeIntercept ? "with intercept" : "no intercept"}, VCE: ${fmtVce(cem, cemOpts.vceType)}, ${fmtDist(cem, cemOpts.smallSample)})`,
    fem: `Fixed Effects (${formatPanelEffectLabel(femOpts.effect)}, VCE: ${fmtVce(fem, femOpts.vceType)}, ${fmtDist(fem, femOpts.smallSample)})`,
    rem: `Random Effects (${formatPanelEffectLabel(remOpts.effect)}, ${formatRemMethodLabel(actualRemMethod)}, VCE: ${fmtVce(rem, remOpts.vceType)}, ${fmtDist(rem, remOpts.smallSample)})`,
    hasIndependentEffects: femOpts.effect !== remOpts.effect,
    cemOpts,
    femOpts,
    remOpts
  };

  return { cem, fem, rem, alignedRows, specs };
}
