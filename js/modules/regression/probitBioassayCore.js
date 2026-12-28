/**
 * js/modules/regression/probitBioassayCore.js (v1.1 — Parity Audited)
 * -----------------------------------------------------------------------------
 * SPSS-Parity Bioassay / Dose-Response Engine (Events / Trials):
 *  - Link Models: Probit & Logit
 *  - Covariate Transformations: None, Log base 10, Natural log (+ exact back-transform)
 *  - Optional Factor with Define Range (min..max) & SPSS Value Labels
 *  - Abbott Natural Response Rate (C): None, Calculate from data (multi-start profile scan +
 *    LM-damped Fisher Scoring + guaranteed C=0 LL floor), Fixed Value
 *  - Estimation Criteria: Maximum iterations, Step limit, Optimality tolerance
 *  - Statistics: Cell Frequencies & Residuals, Pearson & Deviance GoF,
 *    Heterogeneity Factor (alpha = 0.15 default), Parallelism Test (Pearson & LR),
 *    Relative Median Potency (RMP), Fieller Fiducial Confidence Limits (0.01..0.99),
 *    and Information Criteria (LL, LR Chi2 vs Null, AIC, AICc, BIC, HQIC).
 *
 * Strictly Vanilla JS ES6+ Module (100% client-side, js-worker compatible).
 */

import {
  zeros,
  cloneMatrix,
  dot,
  solveLinear,
  invertMatrix
} from "../../core/math/linalg.js";

import {
  logGamma,
  normalPDF,
  normalCDF,
  normalQuantile,
  studentTQuantile,
  chiSquarePValue
} from "../../core/math/distributions.js";

import {
  COVARIATE_TRANSFORMS,
  sortUniqueCategories,
  logNormalSF
} from "./tobitCore.js";

/** Standard 35 probabilities printed by IBM SPSS PROBIT Confidence Limits table. */
export const SPSS_PROBIT_PROBABILITIES = [
  0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
  0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60,
  0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
  0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99
];

/* ============================================================================
 * 1. LINK FUNCTIONS & LINEAR ALGEBRA HELPERS
 * ============================================================================ */

function evalLink(eta, link) {
  if (link === "logit") {
    const z = Math.max(-35, Math.min(35, eta));
    const F = z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
    const oneMinusF = Math.max(1e-16, 1 - F);
    const f = Math.max(1e-16, F * oneMinusF);
    return { F, oneMinusF, f };
  }
  const z = Math.max(-35, Math.min(35, eta));
  const F = normalCDF(z);
  const oneMinusF = Math.max(1e-16, Math.exp(logNormalSF(z)));
  const f = normalPDF(z);
  return { F, oneMinusF, f };
}

function linkQuantile(p, link) {
  const pc = Math.min(1 - 1e-12, Math.max(1e-12, p));
  if (link === "logit") return Math.log(pc / (1 - pc));
  return normalQuantile(pc);
}

function logBinomCoeff(n, r) {
  if (r <= 0 || r >= n) return 0;
  return logGamma(n + 1) - logGamma(r + 1) - logGamma(n - r + 1);
}

function solveSafe(A, b) {
  const n = A.length;
  try {
    const sol = solveLinear(cloneMatrix(A), [...b]);
    if (sol && sol.every((v) => Number.isFinite(v))) return sol;
  } catch (_) {
    // damped fallback
  }
  const M = cloneMatrix(A);
  let maxD = 1;
  for (let i = 0; i < n; i++) maxD = Math.max(maxD, Math.abs(M[i][i]));
  const eps = maxD * 1e-8;
  for (let i = 0; i < n; i++) M[i][i] += eps;
  try {
    return solveLinear(M, [...b]);
  } catch (_) {
    return new Array(n).fill(0);
  }
}

function invertSafe(A) {
  const n = A.length;
  try {
    const inv = invertMatrix(cloneMatrix(A));
    if (inv && inv.every((row) => row.every((v) => Number.isFinite(v)))) {
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const avg = 0.5 * (inv[i][j] + inv[j][i]);
          inv[i][j] = avg;
          inv[j][i] = avg;
        }
      }
      return inv;
    }
  } catch (_) {
    // damped fallback
  }
  const M = cloneMatrix(A);
  let maxD = 1;
  for (let i = 0; i < n; i++) maxD = Math.max(maxD, Math.abs(M[i][i]));
  const eps = maxD * 1e-8;
  for (let i = 0; i < n; i++) M[i][i] += eps;
  return invertMatrix(M);
}

/* ============================================================================
 * 2. DATA PREPARATION (EVENTS/TRIALS, FACTOR RANGE, LOG CONTROL ROWS)
 * ============================================================================ */

export function prepareBioassayData(dataContext, spec) {
  const {
    responseVar,
    totalVar,
    covariates = [],
    factorVar = null,
    factorMin = null,
    factorMax = null,
    covariateTransform = "none",
    naturalResponseMode = "none", // "none" | "estimate" | "fixed"
    naturalResponseValue = 0
  } = spec;

  const transformDef = COVARIATE_TRANSFORMS[covariateTransform] || COVARIATE_TRANSFORMS.none;
  const isLogTransform = covariateTransform === "log10" || covariateTransform === "ln";

  const colResp = dataContext.getColumn(responseVar);
  const colTot = dataContext.getColumn(totalVar);
  const colFac = factorVar ? dataContext.getColumn(factorVar) : null;
  const covCols = {};
  for (const cv of covariates) covCols[cv] = dataContext.getColumn(cv);

  const nTotalRows = colResp.length;
  const useFactorRange =
    !!factorVar && (Number.isFinite(factorMin) || Number.isFinite(factorMax));

  const records = [];
  let nExcludedMissing = 0;
  let nExcludedRange = 0;
  let nExcludedInvalidCounts = 0;
  let nExcludedNonPositiveCov = 0;
  let nControlRows = 0;

  for (let i = 0; i < nTotalRows; i++) {
    const rRaw = colResp[i];
    const nRaw = colTot[i];
    if (
      rRaw === null || rRaw === undefined || rRaw === "" ||
      nRaw === null || nRaw === undefined || nRaw === ""
    ) {
      nExcludedMissing++;
      continue;
    }

    const r = Number(rRaw);
    const n = Number(nRaw);
    if (!Number.isFinite(r) || !Number.isFinite(n) || n <= 0 || r < 0 || r > n) {
      nExcludedInvalidCounts++;
      continue;
    }

    let facVal = null;
    if (factorVar) {
      facVal = colFac[i];
      if (facVal === null || facVal === undefined || facVal === "") {
        nExcludedMissing++;
        continue;
      }
      if (useFactorRange) {
        const fNum = Number(facVal);
        if (!Number.isFinite(fNum)) {
          nExcludedRange++;
          continue;
        }
        if (Number.isFinite(factorMin) && fNum < factorMin) {
          nExcludedRange++;
          continue;
        }
        if (Number.isFinite(factorMax) && fNum > factorMax) {
          nExcludedRange++;
          continue;
        }
      }
    }

    const xRaw = [];
    let covMissing = false;
    for (const cv of covariates) {
      const v = covCols[cv][i];
      if (v === null || v === undefined || v === "" || !Number.isFinite(Number(v))) {
        covMissing = true;
        break;
      }
      xRaw.push(Number(v));
    }
    if (covMissing) {
      nExcludedMissing++;
      continue;
    }

    let isControl = false;
    const xTrans = [];
    let invalidCov = false;

    if (isLogTransform) {
      const allZero = xRaw.length > 0 && xRaw.every((v) => v === 0);
      if (allZero && naturalResponseMode === "estimate") {
        isControl = true;
        nControlRows++;
        for (let k = 0; k < xRaw.length; k++) xTrans.push(0);
      } else {
        for (let k = 0; k < xRaw.length; k++) {
          if (xRaw[k] <= 0) {
            invalidCov = true;
            break;
          }
          xTrans.push(transformDef.forward(xRaw[k]));
        }
      }
    } else {
      for (let k = 0; k < xRaw.length; k++) xTrans.push(xRaw[k]);
    }

    if (invalidCov) {
      nExcludedNonPositiveCov++;
      continue;
    }

    records.push({
      rowIndex: i,
      r,
      n,
      facVal,
      xRaw,
      xTrans,
      isControl
    });
  }

  let factorLevels = [];
  let factorLabels = [];
  const factorIndexMap = new Map();

  if (factorVar) {
    const rawFacVals = records.map((rec) => rec.facVal);
    factorLevels = sortUniqueCategories(rawFacVals);
    factorLabels = factorLevels.map((lv) => dataContext.formatValueLabel(factorVar, lv));
    factorLevels.forEach((lv, idx) => factorIndexMap.set(String(lv), idx));
    for (const rec of records) {
      rec.groupIdx = factorIndexMap.get(String(rec.facVal));
      rec.groupLabel = factorLabels[rec.groupIdx];
    }
  } else {
    factorLevels = [null];
    factorLabels = ["(All Cases)"];
    for (const rec of records) {
      rec.groupIdx = 0;
      rec.groupLabel = "(All Cases)";
    }
  }

  const totalSubjects = records.reduce((s, rec) => s + rec.n, 0);
  const totalResponses = records.reduce((s, rec) => s + rec.r, 0);
  const fixedC =
    naturalResponseMode === "fixed"
      ? Math.max(0, Math.min(0.999, Number(naturalResponseValue) || 0))
      : 0;

  return {
    records,
    m: records.length,
    mNonControl: records.length - nControlRows,
    nControlRows,
    nTotalRows,
    nExcluded: nTotalRows - records.length,
    nExcludedMissing,
    nExcludedRange,
    nExcludedInvalidCounts,
    nExcludedNonPositiveCov,
    totalSubjects,
    totalResponses,
    responseVar,
    totalVar,
    covariates,
    q: covariates.length,
    factorVar,
    factorMin,
    factorMax,
    factorLevels,
    factorLabels,
    G: factorLevels.length,
    covariateTransform,
    transformDef,
    naturalResponseMode,
    fixedC
  };
}

/* ============================================================================
 * 3. CORE EVENTS/TRIALS FISHER SCORING ENGINE (PARALLEL & SEPARATE SLOPES)
 * ============================================================================ */

function buildBioassayDesign(prep, modelStructure = "parallel") {
  const { records, q, G, covariates, factorVar, factorLabels, covariateTransform } = prep;
  const covLabel = (name) =>
    covariateTransform === "log10"
      ? `log10(${name})`
      : covariateTransform === "ln"
        ? `ln(${name})`
        : name;

  const colMeta = [];
  const X = [];

  if (modelStructure === "null") {
    colMeta.push({ name: "Intercept", role: "intercept", groupIdx: -1, covIdx: -1 });
    for (let i = 0; i < records.length; i++) X.push([1]);
    return { X, colMeta, slopeIndices: [], interceptIndices: [0] };
  }

  if (modelStructure === "parallel") {
    const slopeIndices = [];
    const interceptIndices = [];
    for (let k = 0; k < q; k++) {
      slopeIndices.push(colMeta.length);
      colMeta.push({
        name: covLabel(covariates[k]),
        rawName: covariates[k],
        role: "slope",
        groupIdx: -1,
        covIdx: k
      });
    }
    for (let g = 0; g < G; g++) {
      interceptIndices.push(colMeta.length);
      colMeta.push({
        name: factorVar ? `${factorVar} = ${factorLabels[g]} (Intercept)` : "Intercept",
        role: "intercept",
        groupIdx: g,
        covIdx: -1
      });
    }
    const p = q + G;
    for (const rec of records) {
      const row = new Array(p).fill(0);
      if (!rec.isControl) {
        for (let k = 0; k < q; k++) row[k] = rec.xTrans[k];
        row[q + rec.groupIdx] = 1;
      }
      X.push(row);
    }
    return { X, colMeta, slopeIndices, interceptIndices };
  }

  // Separate slopes per factor group (used for Parallelism Test)
  const slopeIndices = [];
  const interceptIndices = [];
  const blockSize = q + 1;
  for (let g = 0; g < G; g++) {
    for (let k = 0; k < q; k++) {
      slopeIndices.push(colMeta.length);
      colMeta.push({
        name: `${factorLabels[g]}: ${covLabel(covariates[k])}`,
        role: "slope",
        groupIdx: g,
        covIdx: k
      });
    }
    interceptIndices.push(colMeta.length);
    colMeta.push({
      name: `${factorLabels[g]}: Intercept`,
      role: "intercept",
      groupIdx: g,
      covIdx: -1
    });
  }

  const p = G * blockSize;
  for (const rec of records) {
    const row = new Array(p).fill(0);
    if (!rec.isControl) {
      const offset = rec.groupIdx * blockSize;
      for (let k = 0; k < q; k++) row[offset + k] = rec.xTrans[k];
      row[offset + q] = 1;
    }
    X.push(row);
  }
  return { X, colMeta, slopeIndices, interceptIndices };
}

function evalBioassayState(records, X, beta, C, estimateC, link) {
  const m = records.length;
  const p = beta.length;
  const dim = estimateC ? p + 1 : p;

  const grad = new Array(dim).fill(0);
  const fisher = zeros(dim, dim);
  const probs = new Array(m);
  const etas = new Array(m);

  let ll = 0;
  let pearsonChi2 = 0;
  let deviance = 0;

  for (let i = 0; i < m; i++) {
    const rec = records[i];
    const r = rec.r;
    const n = rec.n;
    const xi = X[i];

    let P;
    let Q;
    let dPdBetaFac = 0;
    let dPdC = 0;

    if (rec.isControl) {
      etas[i] = -Infinity;
      P = Math.min(1 - 1e-12, Math.max(1e-12, C));
      Q = 1 - P;
      dPdBetaFac = 0;
      dPdC = 1.0;
    } else {
      const eta = dot(xi, beta);
      etas[i] = eta;
      const { F, oneMinusF, f } = evalLink(eta, link);
      P = Math.min(1 - 1e-12, Math.max(1e-12, C + (1 - C) * F));
      Q = Math.min(1 - 1e-12, Math.max(1e-12, (1 - C) * oneMinusF));
      dPdBetaFac = (1 - C) * f;
      dPdC = oneMinusF;
    }

    probs[i] = P;

    ll += logBinomCoeff(n, r) + r * Math.log(P) + (n - r) * Math.log(Q);

    const expR = n * P;
    const diff = r - expR;
    const denom = Math.max(1e-15, P * Q);

    pearsonChi2 += (diff * diff) / Math.max(1e-15, n * denom);

    if (r > 0) deviance += 2 * r * Math.log(r / Math.max(1e-15, expR));
    if (r < n) deviance += 2 * (n - r) * Math.log((n - r) / Math.max(1e-15, n - expR));

    const scoreScale = diff / denom;
    const infoScale = n / denom;

    if (!rec.isControl && dPdBetaFac > 0) {
      const sb = scoreScale * dPdBetaFac;
      const ib = infoScale * dPdBetaFac * dPdBetaFac;
      for (let j = 0; j < p; j++) {
        const xij = xi[j];
        if (xij === 0) continue;
        grad[j] += sb * xij;
        for (let k = j; k < p; k++) {
          if (xi[k] !== 0) fisher[j][k] += ib * xij * xi[k];
        }
        if (estimateC) {
          fisher[j][p] += infoScale * dPdBetaFac * dPdC * xij;
        }
      }
    }

    if (estimateC) {
      grad[p] += scoreScale * dPdC;
      fisher[p][p] += infoScale * dPdC * dPdC;
    }
  }

  for (let j = 0; j < dim; j++) {
    for (let k = 0; k < j; k++) fisher[j][k] = fisher[k][j];
  }

  return { ll, grad, fisher, probs, etas, pearsonChi2, deviance };
}

/**
 * Weighted empirical Probit/Logit OLS starting values for a given fixed C.
 */
function computeBetaStartForC(records, X, link, fixedC) {
  const p = X[0].length;
  const XtWX = zeros(p, p);
  const XtWy = new Array(p).fill(0);

  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    if (rec.isControl) continue;
    const pEmp = (rec.r + 0.5) / (rec.n + 1.0);
    const pAdj = Math.min(0.99, Math.max(0.01, (pEmp - fixedC) / Math.max(0.05, 1 - fixedC)));
    const z = linkQuantile(pAdj, link);
    const w = rec.n * pAdj * (1 - pAdj);
    const xi = X[i];
    for (let j = 0; j < p; j++) {
      const wx = w * xi[j];
      XtWy[j] += wx * z;
      for (let k = j; k < p; k++) XtWX[j][k] += wx * xi[k];
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) XtWX[j][k] = XtWX[k][j];
  }

  return solveSafe(XtWX, XtWy);
}

/**
 * Fast fixed-C Fisher Scoring helper (used for C=0 floor and 1D profile-likelihood warm start).
 */
function fitFixedCFisher(records, X, fixedC, link, maxIter = 20, tol = 1e-7) {
  let beta = computeBetaStartForC(records, X, link, fixedC);
  let state = evalBioassayState(records, X, beta, fixedC, false, link);

  for (let iter = 1; iter <= maxIter; iter++) {
    const maxG = state.grad.reduce((m, g) => Math.max(m, Math.abs(g)), 0);
    if (maxG < tol) break;

    const step = solveSafe(state.fisher, state.grad);
    let alpha = 1.0;
    const maxStep = step.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    if (maxStep > 5.0) alpha = 5.0 / maxStep;

    let accepted = false;
    for (let ls = 0; ls < 20; ls++) {
      const candBeta = beta.map((b, j) => b + alpha * step[j]);
      const candState = evalBioassayState(records, X, candBeta, fixedC, false, link);
      if (Number.isFinite(candState.ll) && candState.ll >= state.ll - 1e-11) {
        beta = candBeta;
        state = candState;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  return { beta, state };
}

/**
 * Fits an Events/Trials Probit or Logit Bioassay model via Fisher Scoring
 * with multi-start 1D profile scan (when estimating Abbott C) and LM damping fallback.
 */
function fitBioassayStructure(prep, modelStructure, options = {}) {
  const {
    link = "probit",
    maxIterations = 20,
    stepLimit = 0.1,
    tolerance = 1e-6
  } = options;

  const estimateC = prep.naturalResponseMode === "estimate" && modelStructure !== "null";
  const fixedC = prep.naturalResponseMode === "fixed" ? prep.fixedC : 0;

  const { X, colMeta, slopeIndices, interceptIndices } = buildBioassayDesign(prep, modelStructure);
  const p = X[0].length;
  const effectiveStepLimit = Math.max(0.001, Math.min(1.0, Number(stepLimit) || 0.1));
  const maxIter = Math.max(5, Math.min(500, Math.round(Number(maxIterations) || 20)));
  const tol = Math.max(1e-12, Number(tolerance) || 1e-6);

  let beta;
  let C;
  let baseC0 = null;

  if (estimateC) {
    // 1. Fit guaranteed C = 0 floor first
    baseC0 = fitFixedCFisher(prep.records, X, 0.0, link, 25, 1e-8);
    let bestBeta = [...baseC0.beta];
    let bestC = 0.0;
    let bestLL = baseC0.state.ll;

    // 2. Build smart 1D profile candidate grid for C
    const cCandidates = [];
    let ctrlR = 0;
    let ctrlN = 0;
    for (const rec of prep.records) {
      if (rec.isControl) {
        ctrlR += rec.r;
        ctrlN += rec.n;
      }
    }
    if (ctrlN > 0) {
      const empCtrl = Math.min(0.85, Math.max(0.005, ctrlR / ctrlN));
      cCandidates.push(empCtrl);
    }
    cCandidates.push(0.005, 0.04, 0.12, 0.25, 0.40, 0.55);

    for (const ck of cCandidates) {
      const trial = fitFixedCFisher(prep.records, X, ck, link, 6, 1e-5);
      if (Number.isFinite(trial.state.ll) && trial.state.ll > bestLL) {
        bestLL = trial.state.ll;
        bestBeta = trial.beta;
        bestC = ck;
      }
    }

    beta = bestBeta;
    C = bestC;
  } else {
    beta = computeBetaStartForC(prep.records, X, link, fixedC);
    C = fixedC;
  }

  let cAtBoundary = false;
  let state = evalBioassayState(prep.records, X, beta, C, estimateC, link);
  let converged = false;
  let iterations = 0;

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    const maxGradBeta = state.grad.slice(0, p).reduce((m, g) => Math.max(m, Math.abs(g)), 0);
    const gradC = estimateC ? state.grad[p] : 0;
    const cOptimal = !estimateC || Math.abs(gradC) < tol || (C <= 1e-9 && gradC <= 0);

    if (maxGradBeta < tol && cOptimal) {
      converged = true;
      break;
    }

    let step;
    if (estimateC && C <= 1e-9 && gradC <= 0) {
      cAtBoundary = true;
      const subF = state.fisher.slice(0, p).map((row) => row.slice(0, p));
      const subG = state.grad.slice(0, p);
      const bStep = solveSafe(subF, subG);
      step = [...bStep, 0];
    } else {
      cAtBoundary = false;
      step = solveSafe(state.fisher, state.grad);
    }

    let alpha = 1.0;
    if (estimateC && Math.abs(step[p]) > effectiveStepLimit) {
      alpha = Math.min(alpha, effectiveStepLimit / Math.abs(step[p]));
    }
    const maxBetaStep = step.slice(0, p).reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    const betaCap = Math.max(5.0, 20.0 * effectiveStepLimit);
    if (maxBetaStep > betaCap) {
      alpha = Math.min(alpha, betaCap / maxBetaStep);
    }

    let accepted = false;
    let nextBeta = beta;
    let nextC = C;
    let nextState = state;

    for (let ls = 0; ls < 25; ls++) {
      const candBeta = beta.map((b, j) => b + alpha * step[j]);
      let candC = estimateC ? C + alpha * step[p] : fixedC;
      if (estimateC) {
        if (candC < 0) candC = 0;
        if (candC >= 0.999) candC = 0.999;
      }
      const candState = evalBioassayState(prep.records, X, candBeta, candC, estimateC, link);
      if (Number.isFinite(candState.ll) && candState.ll >= state.ll - 1e-11) {
        nextBeta = candBeta;
        nextC = candC;
        nextState = candState;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }

    // Levenberg-Marquardt damped fallback if full Fisher step fails line search
    if (!accepted) {
      const dim = state.fisher.length;
      let lam = 1e-3;
      for (let lm = 0; lm < 12; lm++) {
        const dampedF = cloneMatrix(state.fisher);
        for (let d = 0; d < dim; d++) dampedF[d][d] += lam * (1 + Math.abs(dampedF[d][d]));
        const lmStep = solveSafe(dampedF, state.grad);
        const candBeta = beta.map((b, j) => b + lmStep[j]);
        let candC = estimateC ? C + lmStep[p] : fixedC;
        if (estimateC) {
          if (candC < 0) candC = 0;
          if (candC >= 0.999) candC = 0.999;
        }
        const candState = evalBioassayState(prep.records, X, candBeta, candC, estimateC, link);
        if (Number.isFinite(candState.ll) && candState.ll >= state.ll - 1e-11) {
          nextBeta = candBeta;
          nextC = candC;
          nextState = candState;
          accepted = true;
          break;
        }
        lam *= 10;
      }
    }

    if (!accepted) break;

    const llDiff = Math.abs(nextState.ll - state.ll);
    const maxDelta = Math.max(
      estimateC ? Math.abs(nextC - C) : 0,
      ...nextBeta.map((b, j) => Math.abs(b - beta[j]) / (1 + Math.abs(beta[j])))
    );

    beta = nextBeta;
    C = nextC;
    state = nextState;

    if (llDiff <= tol * (1 + Math.abs(state.ll)) && maxDelta <= tol) {
      converged = true;
      break;
    }
  }

  // Guarantee C-estimated solution is never worse than C = 0 baseline
  if (estimateC && baseC0 && state.ll < baseC0.state.ll - 1e-9) {
    beta = [...baseC0.beta];
    C = 0.0;
    cAtBoundary = true;
    state = evalBioassayState(prep.records, X, beta, 0.0, true, link);
    converged = true;
  }

  // Final covariance matrix
  let cov;
  if (estimateC && C <= 1e-9 && state.grad[p] <= 0) {
    cAtBoundary = true;
    const subF = state.fisher.slice(0, p).map((row) => row.slice(0, p));
    const subCov = invertSafe(subF);
    cov = zeros(p + 1, p + 1);
    for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) cov[i][j] = subCov[i][j];
  } else {
    cov = invertSafe(state.fisher);
  }

  const nParams = estimateC ? p + 1 : p;
  const dfGof = prep.m - nParams;
  const pearsonP = dfGof > 0 ? chiSquarePValue(state.pearsonChi2, dfGof) : null;
  const devianceP = dfGof > 0 ? chiSquarePValue(state.deviance, dfGof) : null;

  return {
    modelStructure,
    link,
    beta,
    C,
    estimateC,
    cAtBoundary,
    colMeta,
    slopeIndices,
    interceptIndices,
    X,
    ll: state.ll,
    grad: state.grad,
    fisher: state.fisher,
    cov,
    probs: state.probs,
    etas: state.etas,
    pearsonChi2: state.pearsonChi2,
    deviance: state.deviance,
    dfGof,
    pearsonP,
    devianceP,
    nParams,
    iterations,
    converged
  };
}

/* ============================================================================
 * 4. FIELLER FIDUCIAL CONFIDENCE INTERVALS & RELATIVE MEDIAN POTENCY (RMP)
 * ============================================================================ */

function solveFiellerDose(a, b, vaa, vab, vbb, yTarget, tCrit, hFactor) {
  if (!Number.isFinite(b) || Math.abs(b) < 1e-12) {
    return { est: NaN, low: null, high: null, g: Infinity, unbounded: true };
  }
  const m = (yTarget - a) / b;
  const t2h = tCrit * tCrit * hFactor;
  const g = (t2h * vbb) / (b * b);

  if (!Number.isFinite(g) || g >= 1.0) {
    return { est: m, low: null, high: null, g, unbounded: true };
  }

  const inner = vaa + 2 * m * vab + m * m * vbb - g * (vaa - (vab * vab) / Math.max(1e-18, vbb));
  if (!Number.isFinite(inner) || inner < 0) {
    return { est: m, low: null, high: null, g, unbounded: true };
  }

  const center = m + (g * vab) / Math.max(1e-18, vbb);
  const halfWidth = (tCrit / Math.abs(b)) * Math.sqrt(hFactor * inner);
  const low = (center - halfWidth) / (1 - g);
  const high = (center + halfWidth) / (1 - g);

  return {
    est: m,
    low: Math.min(low, high),
    high: Math.max(low, high),
    g,
    unbounded: false
  };
}

function computeFiducialLimits(fit, prep, options = {}) {
  const {
    ciLevel = 95,
    heterogeneityAlpha = 0.15,
    probabilities = SPSS_PROBIT_PROBABILITIES
  } = options;

  if (prep.q !== 1) {
    return {
      available: false,
      reason: "Fiducial confidence limits for effective doses require exactly 1 covariate.",
      useHeterogeneity: false,
      hFactor: 1,
      tCrit: normalQuantile(1 - (1 - ciLevel / 100) / 2),
      fiellerG: null,
      groups: []
    };
  }

  const alpha = 1 - ciLevel / 100;
  const useHeterogeneity =
    fit.dfGof > 0 &&
    fit.pearsonP !== null &&
    fit.pearsonP < heterogeneityAlpha;

  const hFactor = useHeterogeneity ? fit.pearsonChi2 / fit.dfGof : 1.0;
  const tCrit = useHeterogeneity
    ? studentTQuantile(1 - alpha / 2, fit.dfGof)
    : normalQuantile(1 - alpha / 2);

  const bIdx = fit.slopeIndices[0];
  const b = fit.beta[bIdx];
  const vbb = fit.cov[bIdx][bIdx];
  const fiellerG = Math.abs(b) > 1e-12 ? (tCrit * tCrit * hFactor * vbb) / (b * b) : Infinity;

  const isLog = prep.covariateTransform === "log10" || prep.covariateTransform === "ln";
  const invFn = prep.transformDef.inverse;

  const groups = [];
  for (let g = 0; g < prep.G; g++) {
    const aIdx = fit.interceptIndices[g];
    const a = fit.beta[aIdx];
    const vaa = fit.cov[aIdx][aIdx];
    const vab = fit.cov[aIdx][bIdx];

    const rows = probabilities.map((prob) => {
      const yTarget = linkQuantile(prob, fit.link);
      const sol = solveFiellerDose(a, b, vaa, vab, vbb, yTarget, tCrit, hFactor);
      return {
        prob,
        transformedEst: sol.est,
        transformedLow: sol.low,
        transformedHigh: sol.high,
        doseEst: isLog && Number.isFinite(sol.est) ? invFn(sol.est) : sol.est,
        doseLow: isLog && sol.low !== null ? invFn(sol.low) : sol.low,
        doseHigh: isLog && sol.high !== null ? invFn(sol.high) : sol.high,
        unbounded: sol.unbounded
      };
    });

    const ed50Row = rows.find((r) => Math.abs(r.prob - 0.5) < 1e-9) || null;
    groups.push({
      groupIdx: g,
      groupLabel: prep.factorLabels[g],
      intercept: a,
      slope: b,
      ed50: ed50Row,
      rows
    });
  }

  return {
    available: true,
    useHeterogeneity,
    hFactor,
    tCrit,
    fiellerG,
    isLog,
    groups
  };
}

function computeRelativeMedianPotency(fit, prep, fiducialMeta) {
  if (!prep.factorVar || prep.G < 2) {
    return {
      available: false,
      reason: "Relative median potency requires a Factor variable with at least 2 levels.",
      isRatio: false,
      rows: []
    };
  }
  if (prep.q !== 1) {
    return {
      available: false,
      reason: "Relative median potency requires exactly 1 covariate.",
      isRatio: false,
      rows: []
    };
  }

  const { hFactor, tCrit, isLog } = fiducialMeta;
  const invFn = prep.transformDef.inverse;
  const bIdx = fit.slopeIndices[0];
  const b = fit.beta[bIdx];
  const vbb = fit.cov[bIdx][bIdx];
  const t2h = tCrit * tCrit * hFactor;
  const gStat = Math.abs(b) > 1e-12 ? (t2h * vbb) / (b * b) : Infinity;

  const rows = [];
  for (let i = 0; i < prep.G; i++) {
    for (let j = i + 1; j < prep.G; j++) {
      const aiIdx = fit.interceptIndices[i];
      const ajIdx = fit.interceptIndices[j];
      const d = fit.beta[aiIdx] - fit.beta[ajIdx];
      const vdd = fit.cov[aiIdx][aiIdx] + fit.cov[ajIdx][ajIdx] - 2 * fit.cov[aiIdx][ajIdx];
      const vdb = fit.cov[aiIdx][bIdx] - fit.cov[ajIdx][bIdx];

      const mHat = Math.abs(b) > 1e-12 ? d / b : NaN;
      let mLow = null;
      let mHigh = null;

      if (Number.isFinite(gStat) && gStat < 1.0) {
        const inner = vdd - 2 * mHat * vdb + mHat * mHat * vbb - gStat * (vdd - (vdb * vdb) / Math.max(1e-18, vbb));
        if (Number.isFinite(inner) && inner >= 0) {
          const center = mHat - (gStat * vdb) / Math.max(1e-18, vbb);
          const hw = (tCrit / Math.abs(b)) * Math.sqrt(hFactor * inner);
          const r1 = (center - hw) / (1 - gStat);
          const r2 = (center + hw) / (1 - gStat);
          mLow = Math.min(r1, r2);
          mHigh = Math.max(r1, r2);
        }
      }

      rows.push({
        comparison: `${prep.factorLabels[i]} / ${prep.factorLabels[j]}`,
        groupA: prep.factorLabels[i],
        groupB: prep.factorLabels[j],
        rawEstimate: mHat,
        rawLow: mLow,
        rawHigh: mHigh,
        estimate: isLog && Number.isFinite(mHat) ? invFn(mHat) : mHat,
        ciLow: isLog && mLow !== null ? invFn(mLow) : mLow,
        ciHigh: isLog && mHigh !== null ? invFn(mHigh) : mHigh,
        unbounded: mLow === null
      });
    }
  }

  return {
    available: true,
    isRatio: isLog,
    useHeterogeneity: fiducialMeta.useHeterogeneity,
    hFactor,
    rows
  };
}

/* ============================================================================
 * 5. PARALLELISM TEST (COMMON SLOPES vs SEPARATE SLOPES PER FACTOR LEVEL)
 * ============================================================================ */

function computeParallelismTest(fitParallel, prep, options) {
  if (!prep.factorVar || prep.G < 2) {
    return {
      available: false,
      reason: "Parallelism test requires a Factor variable with at least 2 levels."
    };
  }

  const df = (prep.G - 1) * prep.q;
  try {
    const fitSeparate = fitBioassayStructure(prep, "separate", {
      ...options,
      maxIterations: Math.max(30, Number(options.maxIterations) || 20)
    });
    const pearsonDiff = Math.max(0, fitParallel.pearsonChi2 - fitSeparate.pearsonChi2);
    const pearsonP = chiSquarePValue(pearsonDiff, df);
    const lrDiff = Math.max(0, 2 * (fitSeparate.ll - fitParallel.ll));
    const lrP = chiSquarePValue(lrDiff, df);

    return {
      available: true,
      df,
      pearsonChi2: pearsonDiff,
      pearsonP,
      lrChi2: lrDiff,
      lrP,
      separateConverged: fitSeparate.converged,
      separatePearson: fitSeparate.pearsonChi2,
      separateDf: fitSeparate.dfGof
    };
  } catch (err) {
    return {
      available: false,
      reason: `Separate-slopes model could not be estimated: ${err.message}`
    };
  }
}

/* ============================================================================
 * 6. PUBLIC ORCHESTRATOR: runBioassayAnalysis()
 * ============================================================================ */

export function runBioassayAnalysis(dataContext, spec) {
  const {
    link = "probit",
    maxIterations = 20,
    stepLimit = 0.1,
    tolerance = 1e-6,
    ciLevel = 95,
    heterogeneityAlpha = 0.15,
    computeParallelism = true,
    computeRmp = true,
    computeFiducial = true
  } = spec;

  const prep = prepareBioassayData(dataContext, spec);
  if (prep.mNonControl < Math.max(2, prep.q + prep.G)) {
    throw new Error(
      `Insufficient valid dose-response rows (${prep.mNonControl}) to estimate ${prep.q + prep.G} parameters.`
    );
  }

  const fitOpts = { link, maxIterations, stepLimit, tolerance };
  const fit = fitBioassayStructure(prep, "parallel", fitOpts);
  const fitNull = fitBioassayStructure(prep, "null", {
    link,
    maxIterations: 40,
    stepLimit: 0.5,
    tolerance: 1e-8
  });

  const k = fit.nParams;
  const nEff = Math.max(1, prep.totalSubjects);
  const lrChi2 = Math.max(0, 2 * (fit.ll - fitNull.ll));
  const dfModel = Math.max(1, k - fitNull.nParams);
  const lrP = chiSquarePValue(lrChi2, dfModel);
  const aic = -2 * fit.ll + 2 * k;
  const aicc = nEff > k + 1 ? aic + (2 * k * (k + 1)) / (nEff - k - 1) : null;
  const bic = -2 * fit.ll + k * Math.log(nEff);
  const hqic = -2 * fit.ll + 2 * k * Math.log(Math.max(1, Math.log(Math.max(2, nEff))));

  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  const parameterRows = [];
  for (let j = 0; j < fit.colMeta.length; j++) {
    const est = fit.beta[j];
    const se = Math.sqrt(Math.max(0, fit.cov[j][j]));
    const z = se > 0 ? est / se : NaN;
    const pval = Number.isFinite(z) ? chiSquarePValue(z * z, 1) : NaN;
    parameterRows.push({
      section: fit.colMeta[j].role === "slope" ? (link === "logit" ? "LOGIT" : "PROBIT") : "Intercept",
      parameter: fit.colMeta[j].name,
      estimate: est,
      se,
      z,
      p: pval,
      ciLow: est - zCrit * se,
      ciHigh: est + zCrit * se
    });
  }

  if (prep.naturalResponseMode === "estimate") {
    const cIdx = fit.beta.length;
    const seC = fit.cAtBoundary ? null : Math.sqrt(Math.max(0, fit.cov[cIdx][cIdx]));
    const zC = seC && seC > 0 ? fit.C / seC : null;
    const pC = zC !== null ? chiSquarePValue(zC * zC, 1) : null;
    parameterRows.push({
      section: "Natural Response",
      parameter: fit.cAtBoundary ? "Natural Response Rate (C — at 0 boundary)" : "Natural Response Rate (C)",
      estimate: fit.C,
      se: seC,
      z: zC,
      p: pC,
      ciLow: seC !== null ? Math.max(0, fit.C - zCrit * seC) : null,
      ciHigh: seC !== null ? Math.min(1, fit.C + zCrit * seC) : null
    });
  } else if (prep.naturalResponseMode === "fixed") {
    parameterRows.push({
      section: "Natural Response",
      parameter: "Natural Response Rate (Fixed C)",
      estimate: fit.C,
      se: null,
      z: null,
      p: null,
      ciLow: null,
      ciHigh: null
    });
  }

  const cellRows = prep.records.map((rec, i) => {
    const prob = fit.probs[i];
    const expected = rec.n * prob;
    const residual = rec.r - expected;
    const stdResid = residual / Math.max(1e-12, Math.sqrt(rec.n * prob * (1 - prob)));
    return {
      rowNum: rec.rowIndex + 1,
      groupLabel: rec.groupLabel,
      isControl: rec.isControl,
      xRaw: rec.xRaw,
      xTrans: rec.xTrans,
      n: rec.n,
      observed: rec.r,
      expected,
      residual,
      stdResid,
      observedProp: rec.r / rec.n,
      probability: prob
    };
  });

  const fiducial =
    computeFiducial || computeRmp
      ? computeFiducialLimits(fit, prep, { ciLevel, heterogeneityAlpha })
      : null;

  const rmp =
    computeRmp && fiducial
      ? computeRelativeMedianPotency(fit, prep, fiducial)
      : null;

  const parallelism = computeParallelism
    ? computeParallelismTest(fit, prep, fitOpts)
    : null;

  return {
    prep,
    fit,
    fitNull,
    modelFit: {
      llNull: fitNull.ll,
      llFull: fit.ll,
      lrChi2,
      dfModel,
      lrP,
      pearsonChi2: fit.pearsonChi2,
      pearsonDf: fit.dfGof,
      pearsonP: fit.pearsonP,
      deviance: fit.deviance,
      devianceDf: fit.dfGof,
      devianceP: fit.devianceP,
      aic,
      aicc,
      bic,
      hqic,
      useHeterogeneity: fiducial ? fiducial.useHeterogeneity : false,
      hFactor: fiducial ? fiducial.hFactor : 1.0,
      heterogeneityAlpha
    },
    parameterRows,
    cellRows,
    fiducial,
    rmp,
    parallelism
  };
}
