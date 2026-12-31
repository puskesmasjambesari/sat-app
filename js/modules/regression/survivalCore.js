/**
 * js/modules/regression/survivalCore.js
 * Core Non-Parametric (Kaplan-Meier, Actuarial Life Tables) & Semi-Parametric
 * (Cox Proportional Hazards) Survival Analysis Engine for SAT.
 *
 * Parity targets: IBM SPSS (KM, SURVIVAL, COXREG), JASP, STATA (sts, stcox),
 * R (survival::survfit, survdiff, coxph), Python (lifelines).
 *
 * Reusable across Survival Analysis and future Duration / Panel-Survival modules.
 */

import {
  zeros,
  identity,
  cloneMatrix,
  transpose,
  dot,
  matMul,
  matVecMul,
  solveLinear,
  invertMatrix
} from "../../core/math/linalg.js";

import {
  normalCDF,
  normalQuantile,
  chiSquarePValue
} from "../../core/math/distributions.js";

/* ============================================================================
 * 1. CONSTANTS & SPSS CONTRAST DEFINITIONS
 * ========================================================================== */

export const SURVIVAL_CONTRAST_SCHEMES = [
  { id: "indicator", label: "Indicator (Dummy)" },
  { id: "simple", label: "Simple" },
  { id: "difference", label: "Difference (Reverse Helmert)" },
  { id: "helmert", label: "Helmert" },
  { id: "repeated", label: "Repeated" },
  { id: "polynomial", label: "Polynomial" },
  { id: "deviation", label: "Deviation (Effect)" }
];

export const TIME_DEP_TRANSFORMS = [
  { id: "t", label: "Linear: T_ (t)" },
  { id: "ln_t", label: "Natural Log: ln(t)" },
  { id: "t_sq", label: "Quadratic: t²" },
  { id: "step", label: "Step: I(t ≥ cutoff)" }
];

/* ============================================================================
 * 2. GENERAL UTILITIES (SORTING, EVENT PARSING, MATRIX HELPERS)
 * ========================================================================== */

function isNumericString(val) {
  if (typeof val === "number") return Number.isFinite(val);
  if (val === null || val === undefined) return false;
  const s = String(val).trim();
  if (s === "") return false;
  return Number.isFinite(Number(s));
}

export function sortCategoryValues(values) {
  const arr = Array.from(new Set(values.map(v => String(v))));
  const allNum = arr.length > 0 && arr.every(isNumericString);
  if (allNum) {
    arr.sort((a, b) => Number(a) - Number(b));
  } else {
    arr.sort((a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" }));
  }
  return arr;
}

/**
 * Evaluate whether a raw status value indicates an Event (1) vs Censored (0).
 * Supports SPSS Define Event modes:
 * - "single": exact match to eventValue (default "1")
 * - "list": comma/semicolon-separated values (e.g. "1, 2")
 * - "range": numeric inclusive range [eventMin, eventMax]
 */
export function buildEventMatcher(eventSpec = {}) {
  const mode = eventSpec.mode || "single";
  if (mode === "range") {
    const lo = Number(eventSpec.min);
    const hi = Number(eventSpec.max);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      return { valid: false, error: "Event range requires finite minimum and maximum numbers." };
    }
    const minVal = Math.min(lo, hi);
    const maxVal = Math.max(lo, hi);
    return {
      valid: true,
      description: `${minVal} thru ${maxVal}`,
      isEvent(val) {
        const num = Number(val);
        return Number.isFinite(num) && num >= minVal && num <= maxVal;
      }
    };
  }

  if (mode === "list") {
    const rawList = Array.isArray(eventSpec.values)
      ? eventSpec.values
      : String(eventSpec.values ?? "1")
          .split(/[,;]+/)
          .map(s => s.trim())
          .filter(Boolean);
    if (rawList.length === 0) {
      return { valid: false, error: "Please specify at least one event value." };
    }
    const strSet = new Set(rawList.map(v => String(v)));
    const numSet = new Set(rawList.filter(isNumericString).map(v => Number(v)));
    return {
      valid: true,
      description: rawList.join(", "),
      isEvent(val) {
        if (strSet.has(String(val).trim())) return true;
        if (isNumericString(val) && numSet.has(Number(val))) return true;
        return false;
      }
    };
  }

  // Default: "single"
  const target = eventSpec.value !== undefined && eventSpec.value !== null && String(eventSpec.value).trim() !== ""
    ? String(eventSpec.value).trim()
    : "1";
  const targetNum = isNumericString(target) ? Number(target) : NaN;
  return {
    valid: true,
    description: target,
    isEvent(val) {
      const s = String(val).trim();
      if (s === target) return true;
      if (Number.isFinite(targetNum) && isNumericString(val) && Number(val) === targetNum) return true;
      return false;
    }
  };
}

/**
 * Evaluate g(t) for Time-Dependent Covariates in Cox PH.
 */
export function evalTimeTransform(t, transform = "t", cutoff = 0) {
  if (transform === "ln_t") {
    return Math.log(Math.max(t, 1e-12));
  }
  if (transform === "t_sq") {
    return t * t;
  }
  if (transform === "step") {
    return t >= (Number(cutoff) || 0) ? 1 : 0;
  }
  return t;
}

/**
 * Robust symmetric matrix inversion with tiny ridge fallback if near-singular.
 */
export function safeInvertSymmetric(A) {
  const p = A.length;
  if (p === 0) return { inv: [], singular: false };
  const invDirect = invertMatrix(A);
  if (invDirect) {
    let finite = true;
    for (let i = 0; i < p && finite; i++) {
      for (let j = 0; j < p; j++) {
        if (!Number.isFinite(invDirect[i][j])) {
          finite = false;
          break;
        }
      }
    }
    if (finite) return { inv: invDirect, singular: false };
  }

  // Ridge fallback
  let diagMax = 0;
  for (let i = 0; i < p; i++) diagMax = Math.max(diagMax, Math.abs(A[i][i]));
  const epsBase = Math.max(1e-10, diagMax * 1e-12);
  for (let mult of [1, 1e2, 1e4, 1e6]) {
    const reg = cloneMatrix(A);
    for (let i = 0; i < p; i++) reg[i][i] += epsBase * mult;
    const inv = invertMatrix(reg);
    if (inv) {
      let ok = true;
      for (let i = 0; i < p && ok; i++) {
        for (let j = 0; j < p; j++) {
          if (!Number.isFinite(inv[i][j])) {
            ok = false;
            break;
          }
        }
      }
      if (ok) return { inv, singular: true };
    }
  }
  return { inv: null, singular: true };
}

/**
 * Compute quadratic form v^T M^{-1} v safely using linear solve (or ridge fallback).
 */
export function quadFormInverse(v, M) {
  const p = v.length;
  if (p === 0) return { stat: 0, df: 0, singular: false };
  let x = solveLinear(M, v);
  if (x && x.every(Number.isFinite)) {
    const stat = Math.max(0, dot(v, x));
    return { stat, df: p, singular: false };
  }
  const { inv, singular } = safeInvertSymmetric(M);
  if (!inv) return { stat: NaN, df: p, singular: true };
  const mv = matVecMul(inv, v);
  return { stat: Math.max(0, dot(v, mv)), df: p, singular };
}

/**
 * Multiple testing p-value adjustment (None, Bonferroni, Holm, Benjamini-Hochberg).
 */
export function adjustSurvivalPValues(pValues, method = "none") {
  const m = pValues.length;
  if (m === 0 || method === "none") return pValues.slice();

  if (method === "bonferroni") {
    return pValues.map(p => (Number.isFinite(p) ? Math.min(1, p * m) : NaN));
  }

  const indexed = pValues.map((p, idx) => ({ p: Number.isFinite(p) ? p : Infinity, idx }));
  indexed.sort((a, b) => a.p - b.p);
  const validCount = indexed.filter(item => Number.isFinite(item.p)).length;
  const out = new Array(m).fill(NaN);

  if (method === "holm") {
    let runMax = 0;
    for (let k = 0; k < validCount; k++) {
      const adj = Math.min(1, indexed[k].p * (validCount - k));
      runMax = Math.max(runMax, adj);
      out[indexed[k].idx] = runMax;
    }
    return out;
  }

  if (method === "bh" || method === "fdr") {
    let runMin = 1;
    for (let k = validCount - 1; k >= 0; k--) {
      const adj = Math.min(1, (indexed[k].p * validCount) / (k + 1));
      runMin = Math.min(runMin, adj);
      out[indexed[k].idx] = runMin;
    }
    return out;
  }

  return pValues.slice();
}

/* ============================================================================
 * 3. SPSS 7-CONTRAST MATRIX & RANK-REVEALING DESIGN MATRIX BUILDER
 * ========================================================================== */

/**
 * Build (K x (K-1)) contrast design matrix matching IBM SPSS COXREG / GENLIN.
 * Returns { matrix, labels, refIndex, refLevel }.
 */
export function buildFactorContrastMatrix(levels, scheme = "indicator", refCategory = "last") {
  const K = levels.length;
  if (K <= 1) {
    return { matrix: zeros(K, 0), labels: [], refIndex: 0, refLevel: levels[0] ?? "" };
  }

  const refIdx = refCategory === "first" ? 0 : K - 1;
  const nonRefIndices = [];
  for (let i = 0; i < K; i++) {
    if (i !== refIdx) nonRefIndices.push(i);
  }

  const M = zeros(K, K - 1);
  const labels = [];

  if (scheme === "indicator") {
    for (let c = 0; c < K - 1; c++) {
      const levIdx = nonRefIndices[c];
      M[levIdx][c] = 1;
      labels.push(`[${levels[levIdx]}]`);
    }
    return { matrix: M, labels, refIndex: refIdx, refLevel: levels[refIdx] };
  }

  if (scheme === "deviation") {
    for (let c = 0; c < K - 1; c++) {
      const levIdx = nonRefIndices[c];
      M[levIdx][c] = 1;
      M[refIdx][c] = -1;
      labels.push(`[${levels[levIdx]} vs Mean]`);
    }
    return { matrix: M, labels, refIndex: refIdx, refLevel: levels[refIdx] };
  }

  if (scheme === "simple") {
    // SPSS Simple contrast: C_design = L^+ where L compares each non-ref level to ref
    for (let c = 0; c < K - 1; c++) {
      const levIdx = nonRefIndices[c];
      for (let r = 0; r < K; r++) {
        M[r][c] = r === levIdx ? (K - 1) / K : -1 / K;
      }
      labels.push(`[${levels[levIdx]} vs ${levels[refIdx]}]`);
    }
    return { matrix: M, labels, refIndex: refIdx, refLevel: levels[refIdx] };
  }

  if (scheme === "helmert") {
    // Compare level k with mean of subsequent levels k+1..K-1
    // Design matrix columns correspond to generalized inverse of contrast L
    const L = zeros(K - 1, K);
    for (let r = 0; r < K - 1; r++) {
      L[r][r] = 1;
      const rem = K - 1 - r;
      for (let j = r + 1; j < K; j++) L[r][j] = -1 / rem;
      labels.push(`[${levels[r]} vs Later]`);
    }
    const LLt = matMul(L, transpose(L));
    const { inv } = safeInvertSymmetric(LLt);
    const pinv = matMul(transpose(L), inv);
    return { matrix: pinv, labels, refIndex: K - 1, refLevel: levels[K - 1] };
  }

  if (scheme === "difference") {
    // Reverse Helmert: compare level k with mean of previous levels 0..k-1
    const L = zeros(K - 1, K);
    for (let r = 0; r < K - 1; r++) {
      const levIdx = r + 1;
      L[r][levIdx] = 1;
      for (let j = 0; j < levIdx; j++) L[r][j] = -1 / levIdx;
      labels.push(`[${levels[levIdx]} vs Prev]`);
    }
    const LLt = matMul(L, transpose(L));
    const { inv } = safeInvertSymmetric(LLt);
    const pinv = matMul(transpose(L), inv);
    return { matrix: pinv, labels, refIndex: 0, refLevel: levels[0] };
  }

  if (scheme === "repeated") {
    // Compare adjacent levels: level k vs level k+1
    const L = zeros(K - 1, K);
    for (let r = 0; r < K - 1; r++) {
      L[r][r] = 1;
      L[r][r + 1] = -1;
      labels.push(`[${levels[r]} vs ${levels[r + 1]}]`);
    }
    const LLt = matMul(L, transpose(L));
    const { inv } = safeInvertSymmetric(LLt);
    const pinv = matMul(transpose(L), inv);
    return { matrix: pinv, labels, refIndex: K - 1, refLevel: levels[K - 1] };
  }

  if (scheme === "polynomial") {
    // Orthogonal polynomials (Gram-Schmidt on 1, x, x^2, ... for x = 1..K)
    const x = Array.from({ length: K }, (_, i) => i + 1);
    const basis = [Array(K).fill(1 / Math.sqrt(K))];
    const polyNames = ["Linear", "Quadratic", "Cubic", "Order 4", "Order 5"];
    for (let d = 1; d <= K - 1; d++) {
      const v = x.map(val => Math.pow(val, d));
      for (const b of basis) {
        const proj = dot(v, b);
        for (let i = 0; i < K; i++) v[i] -= proj * b[i];
      }
      const norm = Math.sqrt(dot(v, v));
      for (let i = 0; i < K; i++) v[i] /= norm > 1e-12 ? norm : 1;
      basis.push(v);
      for (let r = 0; r < K; r++) M[r][d - 1] = v[r];
      labels.push(`[${polyNames[d - 1] || `Order ${d}`}]`);
    }
    return { matrix: M, labels, refIndex: refIdx, refLevel: levels[refIdx] };
  }

  // Fallback to indicator
  return buildFactorContrastMatrix(levels, "indicator", refCategory);
}

/**
 * Rank-Revealing Modified Gram-Schmidt (2-pass) to identify linearly dependent / aliased columns.
 */
export function detectAliasedColumns(X, weights = null, tol = 1e-9) {
  const n = X.length;
  if (n === 0) return { keepIndices: [], aliasedIndices: [] };
  const p = X[0].length;
  if (p === 0) return { keepIndices: [], aliasedIndices: [] };

  const sqrtW = weights ? weights.map(w => Math.sqrt(Math.max(0, w))) : null;
  const cols = Array.from({ length: p }, (_, j) => {
    const c = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      c[i] = sqrtW ? X[i][j] * sqrtW[i] : X[i][j];
    }
    return c;
  });

  const qBasis = [];
  const keepIndices = [];
  const aliasedIndices = [];

  for (let j = 0; j < p; j++) {
    const v = Float64Array.from(cols[j]);
    let origNormSq = 0;
    for (let i = 0; i < n; i++) origNormSq += v[i] * v[i];
    const origNorm = Math.sqrt(origNormSq);
    if (origNorm < tol) {
      aliasedIndices.push(j);
      continue;
    }

    // Two-pass MGS for numerical stability
    for (let pass = 0; pass < 2; pass++) {
      for (let k = 0; k < qBasis.length; k++) {
        const q = qBasis[k];
        let proj = 0;
        for (let i = 0; i < n; i++) proj += v[i] * q[i];
        for (let i = 0; i < n; i++) v[i] -= proj * q[i];
      }
    }

    let remNormSq = 0;
    for (let i = 0; i < n; i++) remNormSq += v[i] * v[i];
    const remNorm = Math.sqrt(remNormSq);

    if (remNorm / origNorm < tol) {
      aliasedIndices.push(j);
    } else {
      const q = new Float64Array(n);
      for (let i = 0; i < n; i++) q[i] = v[i] / remNorm;
      qBasis.push(q);
      keepIndices.push(j);
    }
  }

  return { keepIndices, aliasedIndices };
}

/* ============================================================================
 * 4. UNIVERSAL SURVIVAL DATASET PREPARATION
 * ========================================================================== */

/**
 * Prepare clean survival dataset with listwise deletion, event encoding,
 * optional left-truncation (startTime), factor codings, strata, weights,
 * cluster IDs, offset, model terms (main + interactions), and time-dependent covariates.
 */
export function prepareSurvivalDataset(dataContext, spec = {}) {
  const {
    timeVar,
    startTimeVar = null,
    statusVar,
    eventSpec = { mode: "single", value: "1" },
    factorVars = [],
    covariateVars = [],
    strataVar = null,
    offsetVar = null,
    weightVar = null,
    weightType = "fweight",
    clusterVar = null,
    contrastSchemes = {},
    refCategories = {},
    modelTerms = null,
    timeDepTerms = [],
    includeIntercept = false,
    requirePositiveTime = false
  } = spec;

  const matcher = buildEventMatcher(eventSpec);
  if (!matcher.valid) {
    return { valid: false, error: matcher.error };
  }

  const timeCol = dataContext.getColumn(timeVar);
  const statusCol = dataContext.getColumn(statusVar);
  const startCol = startTimeVar ? dataContext.getColumn(startTimeVar) : null;
  const strataCol = strataVar ? dataContext.getColumn(strataVar) : null;
  const offsetCol = offsetVar ? dataContext.getColumn(offsetVar) : null;
  const weightCol = weightVar ? dataContext.getColumn(weightVar) : null;
  const clusterCol = clusterVar ? dataContext.getColumn(clusterVar) : null;

  const uniqueFactors = Array.from(new Set(factorVars.filter(Boolean)));
  const uniqueCovs = Array.from(new Set(covariateVars.filter(Boolean)));
  const factorCols = Object.fromEntries(uniqueFactors.map(v => [v, dataContext.getColumn(v)]));
  const covCols = Object.fromEntries(uniqueCovs.map(v => [v, dataContext.getColumn(v)]));

  // Also ensure any variable referenced by timeDepTerms is loaded
  const tdCovVars = Array.from(new Set((timeDepTerms || []).map(td => td.varName).filter(Boolean)));
  for (const v of tdCovVars) {
    if (!covCols[v] && !factorCols[v]) {
      covCols[v] = dataContext.getColumn(v);
    }
  }

  const nTotal = timeCol.length;
  const validIndices = [];
  let nExcludedMissing = 0;
  let nExcludedInvalidTime = 0;
  let nExcludedInvalidWeight = 0;
  let hasNonIntegerFweight = false;

  const times = [];
  const startTimes = [];
  const events = [];
  const weights = [];
  const offsets = [];
  const strataRaw = [];
  const clusterRaw = [];
  const rawFactors = Object.fromEntries(uniqueFactors.map(v => [v, []]));
  const rawCovs = Object.fromEntries(Object.keys(covCols).map(v => [v, []]));

  for (let i = 0; i < nTotal; i++) {
    const tVal = timeCol[i];
    const sVal = statusCol[i];
    if (tVal === null || tVal === undefined || tVal === "" || sVal === null || sVal === undefined || sVal === "") {
      nExcludedMissing++;
      continue;
    }

    const tNum = Number(tVal);
    if (!Number.isFinite(tNum) || (requirePositiveTime ? tNum <= 0 : tNum < 0)) {
      nExcludedInvalidTime++;
      continue;
    }

    let stNum = 0;
    if (startCol) {
      const sv = startCol[i];
      if (sv === null || sv === undefined || sv === "") {
        nExcludedMissing++;
        continue;
      }
      stNum = Number(sv);
      if (!Number.isFinite(stNum) || stNum < 0 || stNum >= tNum) {
        nExcludedInvalidTime++;
        continue;
      }
    }

    let wNum = 1;
    if (weightCol) {
      const wv = weightCol[i];
      if (wv === null || wv === undefined || wv === "") {
        nExcludedMissing++;
        continue;
      }
      wNum = Number(wv);
      if (!Number.isFinite(wNum) || wNum <= 0) {
        nExcludedInvalidWeight++;
        continue;
      }
      if (weightType === "fweight" && Math.abs(wNum - Math.round(wNum)) > 1e-6) {
        hasNonIntegerFweight = true;
      }
      if (weightType === "fweight") wNum = Math.round(wNum);
    }

    let offNum = 0;
    if (offsetCol) {
      const ov = offsetCol[i];
      if (ov === null || ov === undefined || ov === "") {
        nExcludedMissing++;
        continue;
      }
      offNum = Number(ov);
      if (!Number.isFinite(offNum)) {
        nExcludedMissing++;
        continue;
      }
    }

    let strataVal = "__ALL__";
    if (strataCol) {
      const stv = strataCol[i];
      if (stv === null || stv === undefined || stv === "") {
        nExcludedMissing++;
        continue;
      }
      strataVal = String(stv);
    }

    let clusterVal = null;
    if (clusterCol) {
      const cv = clusterCol[i];
      if (cv === null || cv === undefined || cv === "") {
        nExcludedMissing++;
        continue;
      }
      clusterVal = String(cv);
    }

    // Check factors & covariates
    let missingPred = false;
    const fVals = {};
    for (const fv of uniqueFactors) {
      const v = factorCols[fv][i];
      if (v === null || v === undefined || v === "") {
        missingPred = true;
        break;
      }
      fVals[fv] = String(v);
    }
    if (missingPred) {
      nExcludedMissing++;
      continue;
    }

    const cVals = {};
    for (const cv of Object.keys(covCols)) {
      const v = covCols[cv][i];
      if (v === null || v === undefined || v === "" || !Number.isFinite(Number(v))) {
        missingPred = true;
        break;
      }
      cVals[cv] = Number(v);
    }
    if (missingPred) {
      nExcludedMissing++;
      continue;
    }

    validIndices.push(i);
    times.push(tNum);
    startTimes.push(stNum);
    events.push(matcher.isEvent(sVal) ? 1 : 0);
    weights.push(wNum);
    offsets.push(offNum);
    strataRaw.push(strataVal);
    clusterRaw.push(clusterVal);
    for (const fv of uniqueFactors) rawFactors[fv].push(fVals[fv]);
    for (const cv of Object.keys(covCols)) rawCovs[cv].push(cVals[cv]);
  }

  const n = validIndices.length;
  const nEvents = events.reduce((acc, e, i) => acc + (e === 1 ? weights[i] : 0), 0);
  const nWeighted = weights.reduce((acc, w) => acc + w, 0);
  const nEventsUnweighted = events.reduce((acc, e) => acc + e, 0);

  if (n < 2) {
    return { valid: false, error: "Insufficient valid observations (at least 2 valid cases are required)." };
  }

  // Factor coding specs
  const factorInfo = {};
  for (const fv of uniqueFactors) {
    const levels = sortCategoryValues(rawFactors[fv]);
    const displayLevels = levels.map(lv => dataContext.formatValueLabel(fv, lv));
    const scheme = contrastSchemes[fv] || "indicator";
    const refCat = refCategories[fv] || "last";
    const cm = buildFactorContrastMatrix(displayLevels, scheme, refCat);
    const levelToIdx = new Map(levels.map((lv, idx) => [lv, idx]));
    const freqByLevel = levels.map(() => 0);
    for (let i = 0; i < n; i++) {
      const idx = levelToIdx.get(rawFactors[fv][i]);
      if (idx !== undefined) freqByLevel[idx] += weights[i];
    }
    factorInfo[fv] = {
      name: fv,
      levels,
      displayLevels,
      scheme,
      refCat,
      refIndex: cm.refIndex,
      refLevel: cm.refLevel,
      contrastMatrix: cm.matrix,
      colLabels: cm.labels,
      levelToIdx,
      freqByLevel
    };
  }

  // Strata grouping
  const strataLevels = strataVar ? sortCategoryValues(strataRaw) : ["__ALL__"];
  const strataDisplay = strataVar
    ? strataLevels.map(lv => dataContext.formatValueLabel(strataVar, lv))
    : ["Overall"];
  const strataMap = new Map(strataLevels.map((lv, idx) => [lv, idx]));
  const strataIndices = strataRaw.map(v => strataMap.get(v));

  // Cluster grouping
  let clusterLevels = [];
  let clusterIndices = null;
  if (clusterVar) {
    clusterLevels = sortCategoryValues(clusterRaw);
    const cMap = new Map(clusterLevels.map((lv, idx) => [lv, idx]));
    clusterIndices = clusterRaw.map(v => cMap.get(v));
  }

  // Build design matrix if regression terms exist or intercept requested
  const termsToBuild = Array.isArray(modelTerms) && modelTerms.length > 0
    ? modelTerms
    : [...uniqueFactors.map(v => [v]), ...uniqueCovs.map(v => [v])];

  const {
    X,
    colNames,
    termMeta,
    aliasedNames,
    timeDepMeta
  } = assembleSurvivalDesignMatrix({
    n,
    weights,
    includeIntercept,
    terms: termsToBuild,
    factorInfo,
    rawFactors,
    rawCovs,
    timeDepTerms
  });

  const warnings = [];
  if (hasNonIntegerFweight) {
    warnings.push("Non-integer values detected in frequency weight variable; values were rounded to the nearest integer.");
  }
  if (aliasedNames.length > 0) {
    warnings.push(`Collinear/redundant design columns removed: ${aliasedNames.join(", ")}.`);
  }

  return {
    valid: true,
    n,
    nTotal,
    nExcluded: nTotal - n,
    nExcludedMissing,
    nExcludedInvalidTime,
    nExcludedInvalidWeight,
    nWeighted,
    nEvents,
    nEventsUnweighted,
    nCensored: nWeighted - nEvents,
    nCensoredUnweighted: n - nEventsUnweighted,
    eventDescription: matcher.description,
    validIndices,
    times,
    startTimes,
    hasLeftTruncation: Boolean(startTimeVar),
    events,
    weights,
    hasWeights: Boolean(weightVar),
    weightType: weightVar ? weightType : "none",
    offsets,
    hasOffset: Boolean(offsetVar),
    strataVar,
    strataLevels,
    strataDisplay,
    strataIndices,
    clusterVar,
    clusterLevels,
    clusterIndices,
    factorInfo,
    rawFactors,
    rawCovs,
    X,
    colNames,
    termMeta,
    aliasedNames,
    timeDepMeta,
    warnings
  };
}

/**
 * Assemble design matrix X from main effects, interactions, and optional time-dependent terms.
 * Handles full-level encoding for non-hierarchical factor*covariate interactions automatically,
 * then removes exact redundancies via rank-revealing MGS2 QR.
 */
export function assembleSurvivalDesignMatrix({
  n,
  weights,
  includeIntercept = false,
  terms = [],
  factorInfo = {},
  rawFactors = {},
  rawCovs = {},
  timeDepTerms = []
}) {
  const rawCols = [];
  const rawColNames = [];
  const rawTermIds = [];
  const rawTermLabels = [];
  const rawIsTimeDep = [];
  const rawTdSpecs = [];

  // Identify main-effect presence for hierarchy checks
  const mainSet = new Set(terms.filter(t => t.length === 1).map(t => t[0]));

  if (includeIntercept) {
    rawCols.push(new Array(n).fill(1));
    rawColNames.push("(Intercept)");
    rawTermIds.push("__INTERCEPT__");
    rawTermLabels.push("(Intercept)");
    rawIsTimeDep.push(false);
    rawTdSpecs.push(null);
  }

  for (const termVars of terms) {
    if (!Array.isArray(termVars) || termVars.length === 0) continue;
    const termLabel = termVars.join(" × ");
    const termId = termVars.join("*");

    // Build component column arrays for each variable in this term
    const compList = [];
    let validTerm = true;
    for (const v of termVars) {
      if (factorInfo[v]) {
        const fi = factorInfo[v];
        const K = fi.levels.length;
        if (K <= 1) {
          validTerm = false;
          break;
        }
        // Check if interaction is non-hierarchical (other vars in term not all in mainSet)
        const isInteraction = termVars.length > 1;
        const missingOtherMain = isInteraction && termVars.some(other => other !== v && !mainSet.has(other));
        if (missingOtherMain) {
          // Full-level indicator encoding for non-hierarchical interactions (SPSS/R parity)
          const subCols = [];
          for (let lvIdx = 0; lvIdx < K; lvIdx++) {
            const col = new Array(n);
            for (let i = 0; i < n; i++) {
              col[i] = fi.levelToIdx.get(rawFactors[v][i]) === lvIdx ? 1 : 0;
            }
            subCols.push({ label: `${v}[${fi.displayLevels[lvIdx]}]`, values: col });
          }
          compList.push(subCols);
        } else {
          const subCols = [];
          for (let c = 0; c < K - 1; c++) {
            const col = new Array(n);
            for (let i = 0; i < n; i++) {
              const lvIdx = fi.levelToIdx.get(rawFactors[v][i]);
              col[i] = fi.contrastMatrix[lvIdx][c];
            }
            subCols.push({ label: `${v}${fi.colLabels[c]}`, values: col });
          }
          compList.push(subCols);
        }
      } else if (rawCovs[v]) {
        compList.push([{ label: v, values: rawCovs[v] }]);
      } else {
        validTerm = false;
        break;
      }
    }

    if (!validTerm || compList.length === 0) continue;

    // Tensor product across components
    let combined = compList[0];
    for (let c = 1; c < compList.length; c++) {
      const next = [];
      for (const a of combined) {
        for (const b of compList[c]) {
          const vals = new Array(n);
          for (let i = 0; i < n; i++) vals[i] = a.values[i] * b.values[i];
          next.push({ label: `${a.label} × ${b.label}`, values: vals });
        }
      }
      combined = next;
    }

    for (const item of combined) {
      rawCols.push(item.values);
      rawColNames.push(item.label);
      rawTermIds.push(termId);
      rawTermLabels.push(termLabel);
      rawIsTimeDep.push(false);
      rawTdSpecs.push(null);
    }
  }

  // Time-dependent covariate columns (base X_i stored here; multiplied by g(t) at risk-set evaluation)
  for (const td of timeDepTerms || []) {
    const v = td.varName;
    if (!v || !rawCovs[v]) continue;
    const tf = td.transform || "t";
    const cut = Number(td.cutoff) || 0;
    const gLabel = tf === "ln_t" ? "ln(t)" : tf === "t_sq" ? "t²" : tf === "step" ? `I(t≥${cut})` : "T_";
    const label = `${v} × ${gLabel}`;
    rawCols.push(rawCovs[v].slice());
    rawColNames.push(label);
    rawTermIds.push(`TD:${v}:${tf}:${cut}`);
    rawTermLabels.push(label);
    rawIsTimeDep.push(true);
    rawTdSpecs.push({ varName: v, transform: tf, cutoff: cut, label });
  }

  // Build row-major matrix of static columns for aliasing check (keep TD columns separate from static rank test)
  const staticRawIdx = [];
  const tdRawIdx = [];
  for (let j = 0; j < rawCols.length; j++) {
    if (rawIsTimeDep[j]) tdRawIdx.push(j);
    else staticRawIdx.push(j);
  }

  const Xstatic = Array.from({ length: n }, (_, i) => staticRawIdx.map(j => rawCols[j][i]));
  const { keepIndices: staticKeepRel, aliasedIndices: staticAliasRel } = detectAliasedColumns(Xstatic, weights);

  const keptRawIdx = [...staticKeepRel.map(idx => staticRawIdx[idx]), ...tdRawIdx];
  const aliasedNames = staticAliasRel.map(idx => rawColNames[staticRawIdx[idx]]);

  const pFinal = keptRawIdx.length;
  const X = Array.from({ length: n }, (_, i) => {
    const row = new Array(pFinal);
    for (let j = 0; j < pFinal; j++) row[j] = rawCols[keptRawIdx[j]][i];
    return row;
  });

  const colNames = keptRawIdx.map(j => rawColNames[j]);
  const termMap = new Map();
  const timeDepMeta = [];

  for (let j = 0; j < pFinal; j++) {
    const origJ = keptRawIdx[j];
    const tId = rawTermIds[origJ];
    const tLabel = rawTermLabels[origJ];
    if (!termMap.has(tId)) {
      termMap.set(tId, {
        id: tId,
        label: tLabel,
        colIndices: [],
        isIntercept: tId === "__INTERCEPT__",
        isTimeDep: rawIsTimeDep[origJ]
      });
    }
    termMap.get(tId).colIndices.push(j);
    if (rawIsTimeDep[origJ]) {
      timeDepMeta.push({ colIndex: j, ...rawTdSpecs[origJ] });
    }
  }

  return {
    X,
    colNames,
    termMeta: Array.from(termMap.values()),
    aliasedNames,
    timeDepMeta
  };
}

/* ============================================================================
 * 5. KAPLAN-MEIER ENGINE (PRODUCT-LIMIT, RMST, NELSON-AALEN, COMPARISONS)
 * ========================================================================== */

/**
 * Compute single-group Kaplan-Meier curve, Greenwood SE, CIs, Nelson-Aalen H(t),
 * Restricted Mean Survival Time (RMST), Median & Quartiles.
 */
export function computeSingleGroupKM(times, events, weights, options = {}) {
  const {
    ciLevel = 0.95,
    ciType = "log-log",         // "log-log" | "log" | "plain"
    medianCiMethod = "spss",    // "spss" (Greenwood density) | "brookmeyer" (Brookmeyer-Crowley log-log)
    rmstTau = null              // custom horizon tau; null -> largest observed time
  } = options;

  const z = normalQuantile(1 - (1 - ciLevel) / 2);
  const nObs = times.length;
  const order = Array.from({ length: nObs }, (_, i) => i).sort((a, b) => {
    if (times[a] !== times[b]) return times[a] - times[b];
    return events[b] - events[a]; // events before censored at identical time
  });

  const totalN = weights.reduce((a, w) => a + w, 0);
  const totalEvents = events.reduce((a, e, i) => a + (e === 1 ? weights[i] : 0), 0);
  const totalCensored = totalN - totalEvents;
  const maxTime = nObs > 0 ? times[order[nObs - 1]] : 0;
  const maxTimeIsCensored = nObs > 0 && events[order[nObs - 1]] === 0;

  // Group by unique observed times
  const timePoints = [];
  let idx = 0;
  let atRisk = totalN;
  let surv = 1.0;
  let greenwoodSum = 0.0;
  let naCumHaz = 0.0;
  let naVarSum = 0.0;
  let cumEvents = 0;

  while (idx < nObs) {
    const t = times[order[idx]];
    let d = 0;
    let c = 0;
    while (idx < nObs && times[order[idx]] === t) {
      const i = order[idx];
      if (events[i] === 1) d += weights[i];
      else c += weights[i];
      idx++;
    }

    const nRiskBefore = atRisk;
    if (d > 0) {
      surv *= 1 - d / nRiskBefore;
      if (nRiskBefore > d) {
        greenwoodSum += d / (nRiskBefore * (nRiskBefore - d));
      }
      naCumHaz += d / nRiskBefore;
      naVarSum += d / (nRiskBefore * nRiskBefore);
      cumEvents += d;
    }

    const se = surv > 0 ? surv * Math.sqrt(greenwoodSum) : 0;

    // Survival CI
    let ciLow = surv;
    let ciHigh = surv;
    if (surv > 0 && surv < 1 && greenwoodSum > 0) {
      if (ciType === "plain") {
        ciLow = Math.max(0, surv - z * se);
        ciHigh = Math.min(1, surv + z * se);
      } else if (ciType === "log") {
        const sLog = Math.sqrt(greenwoodSum);
        ciLow = Math.max(0, surv * Math.exp(-z * sLog));
        ciHigh = Math.min(1, surv * Math.exp(z * sLog));
      } else {
        // Kalbfleisch-Prentice log-log (STATA & R conf.type="log-log")
        const logS = Math.log(surv);
        const sLL = Math.sqrt(greenwoodSum) / Math.abs(logS);
        ciLow = Math.pow(surv, Math.exp(z * sLL));
        ciHigh = Math.pow(surv, Math.exp(-z * sLL));
      }
    } else if (surv === 1) {
      ciLow = 1;
      ciHigh = 1;
    } else if (surv === 0) {
      ciLow = 0;
      ciHigh = 0;
    }

    // Always also keep log-log bounds for Brookmeyer-Crowley median CI
    let llLow = ciLow;
    let llHigh = ciHigh;
    if (surv > 0 && surv < 1 && greenwoodSum > 0) {
      const sLL = Math.sqrt(greenwoodSum) / Math.abs(Math.log(surv));
      llLow = Math.pow(surv, Math.exp(z * sLL));
      llHigh = Math.pow(surv, Math.exp(-z * sLL));
    }

    const logMinusLog = surv > 0 && surv < 1 ? Math.log(-Math.log(surv)) : null;

    timePoints.push({
      time: t,
      nRisk: nRiskBefore,
      nEvents: d,
      nCensored: c,
      cumEvents,
      nRemaining: Math.max(0, nRiskBefore - d - c),
      surv,
      se,
      ciLow,
      ciHigh,
      llLow,
      llHigh,
      cumHaz: naCumHaz,
      cumHazSe: Math.sqrt(naVarSum),
      logMinusLog
    });

    atRisk -= d + c;
  }

  // Event-only points for step calculations
  const eventPoints = timePoints.filter(pt => pt.nEvents > 0);

  // Restricted Mean Survival Time up to tau
  function computeRMST(tau) {
    const horizon = Number.isFinite(tau) && tau > 0 ? Math.min(tau, maxTime) : maxTime;
    const pts = eventPoints.filter(pt => pt.time <= horizon);
    let area = 0;
    let prevT = 0;
    let prevS = 1.0;

    // Areas after each event point up to horizon
    const m = pts.length;
    const areaFrom = new Array(m).fill(0);
    for (let k = 0; k < m; k++) {
      area += prevS * (pts[k].time - prevT);
      prevT = pts[k].time;
      prevS = pts[k].surv;
    }
    area += prevS * (horizon - prevT);

    // Compute A_j = integral from t_j to horizon of S(u) du backwards
    let remArea = 0;
    let nextT = horizon;
    for (let k = m - 1; k >= 0; k--) {
      remArea += pts[k].surv * (nextT - pts[k].time);
      areaFrom[k] = remArea;
      nextT = pts[k].time;
    }

    let varSum = 0;
    for (let k = 0; k < m; k++) {
      const pt = pts[k];
      if (pt.nRisk > pt.nEvents && pt.time < horizon) {
        varSum += (pt.nEvents / (pt.nRisk * (pt.nRisk - pt.nEvents))) * areaFrom[k] * areaFrom[k];
      }
    }
    const seMean = Math.sqrt(Math.max(0, varSum));
    return {
      tau: horizon,
      mean: area,
      se: seMean,
      ciLow: Math.max(0, area - z * seMean),
      ciHigh: area + z * seMean,
      restricted: maxTimeIsCensored || (Number.isFinite(tau) && tau < maxTime)
    };
  }

  const meanInfo = computeRMST(maxTime);
  const customRmstInfo = Number.isFinite(rmstTau) && rmstTau > 0 ? computeRMST(rmstTau) : null;

  // Quantiles (p = 0.25 -> S <= 0.75; p = 0.50 -> S <= 0.50; p = 0.75 -> S <= 0.25)
  function computeQuantile(pEvent) {
    const qSurv = 1 - pEvent;
    const eps = 1e-12;
    let qPt = null;
    for (const pt of eventPoints) {
      if (pt.surv <= qSurv + eps) {
        qPt = pt;
        break;
      }
    }
    if (!qPt) {
      return { estimate: null, se: null, ciLow: null, ciHigh: null };
    }

    // Brookmeyer-Crowley log-log CI
    let bcLow = null;
    let bcHigh = null;
    for (const pt of eventPoints) {
      if (bcLow === null && pt.llLow <= qSurv + eps) bcLow = pt.time;
      if (bcHigh === null && pt.llHigh <= qSurv + eps) bcHigh = pt.time;
    }

    // SPSS Greenwood density SE: f_hat = (S(u) - S(l)) / (l - u)
    let uTime = 0;
    let uSurv = 1.0;
    for (const pt of eventPoints) {
      if (pt.surv >= qSurv + 0.05 - eps) {
        uTime = pt.time;
        uSurv = pt.surv;
      }
    }
    let lTime = null;
    let lSurv = null;
    for (const pt of eventPoints) {
      if (pt.surv <= qSurv - 0.05 + eps) {
        lTime = pt.time;
        lSurv = pt.surv;
        break;
      }
    }

    let spssSe = null;
    let spssLow = null;
    let spssHigh = null;
    if (lTime !== null && lTime > uTime && uSurv > lSurv) {
      const fHat = (uSurv - lSurv) / (lTime - uTime);
      if (fHat > 1e-12) {
        spssSe = qPt.se / fHat;
        spssLow = Math.max(0, qPt.time - z * spssSe);
        spssHigh = qPt.time + z * spssSe;
      }
    }

    if (medianCiMethod === "brookmeyer") {
      return {
        estimate: qPt.time,
        se: spssSe,
        ciLow: bcLow,
        ciHigh: bcHigh
      };
    }

    return {
      estimate: qPt.time,
      se: spssSe,
      ciLow: spssLow !== null ? spssLow : bcLow,
      ciHigh: spssHigh !== null ? spssHigh : bcHigh
    };
  }

  const median = computeQuantile(0.5);
  const p25 = computeQuantile(0.25);
  const p75 = computeQuantile(0.75);

  return {
    totalN,
    totalEvents,
    totalCensored,
    censoredPct: totalN > 0 ? (totalCensored / totalN) * 100 : 0,
    maxTime,
    maxTimeIsCensored,
    mean: meanInfo,
    rmst: customRmstInfo,
    median,
    percentiles: { p25, p50: median, p75 },
    timePoints,
    eventPoints
  };
}

/**
 * Weighted Log-Rank Family Comparison Test across G groups (optionally stratified).
 * Supports: logrank, breslow, tarone_ware, peto_peto, fleming_harrington (rho, gamma).
 * Also computes Linear Trend chi-square (df=1).
 */
export function computeWeightedLogRankTest({
  times,
  events,
  weights,
  groupIndices,
  numGroups,
  strataIndices = null,
  testType = "logrank",
  fhRho = 0,
  fhGamma = 0,
  trendScores = null
}) {
  if (numGroups < 2) {
    return { valid: false, chiSq: NaN, df: 0, p: NaN };
  }

  const n = times.length;
  const strataMap = new Map();
  for (let i = 0; i < n; i++) {
    const s = strataIndices ? strataIndices[i] : 0;
    if (!strataMap.has(s)) strataMap.set(s, []);
    strataMap.get(s).push(i);
  }

  const U = new Array(numGroups).fill(0);
  const V = zeros(numGroups, numGroups);
  const obsEventsByGroup = new Array(numGroups).fill(0);
  const expEventsByGroup = new Array(numGroups).fill(0);

  for (const [, idxList] of strataMap.entries()) {
    idxList.sort((a, b) => {
      if (times[a] !== times[b]) return times[a] - times[b];
      return events[b] - events[a];
    });

    const nRisk = new Array(numGroups).fill(0);
    for (const i of idxList) nRisk[groupIndices[i]] += weights[i];
    let Ntot = nRisk.reduce((a, b) => a + b, 0);

    let pooledS = 1.0;       // S(t_{k-1}) for Fleming-Harrington
    let petoS = 1.0;         // Prentice-Marek S_tilde(t_k)

    let pos = 0;
    while (pos < idxList.length) {
      const t = times[idxList[pos]];
      const dGrp = new Array(numGroups).fill(0);
      const cGrp = new Array(numGroups).fill(0);
      while (pos < idxList.length && times[idxList[pos]] === t) {
        const i = idxList[pos];
        const g = groupIndices[i];
        if (events[i] === 1) dGrp[g] += weights[i];
        else cGrp[g] += weights[i];
        pos++;
      }

      const Dtot = dGrp.reduce((a, b) => a + b, 0);
      if (Dtot > 0 && Ntot > 0) {
        petoS *= (Ntot - Dtot + 1) / (Ntot + 1);

        let W = 1.0;
        if (testType === "breslow") {
          W = Ntot;
        } else if (testType === "tarone_ware") {
          W = Math.sqrt(Ntot);
        } else if (testType === "peto_peto") {
          W = petoS;
        } else if (testType === "fleming_harrington") {
          W = Math.pow(Math.max(0, pooledS), fhRho) * Math.pow(Math.max(0, 1 - pooledS), fhGamma);
        }

        const factorVar = Ntot > 1 ? (Dtot * (Ntot - Dtot)) / (Ntot * Ntot * (Ntot - 1)) : 0;

        for (let g = 0; g < numGroups; g++) {
          const e_g = (nRisk[g] * Dtot) / Ntot;
          obsEventsByGroup[g] += dGrp[g];
          expEventsByGroup[g] += e_g;
          U[g] += W * (dGrp[g] - e_g);

          if (factorVar > 0) {
            V[g][g] += W * W * nRisk[g] * (Ntot - nRisk[g]) * factorVar;
            for (let h = g + 1; h < numGroups; h++) {
              const cov = -W * W * nRisk[g] * nRisk[h] * factorVar;
              V[g][h] += cov;
              V[h][g] += cov;
            }
          }
        }

        pooledS *= 1 - Dtot / Ntot;
      }

      for (let g = 0; g < numGroups; g++) {
        nRisk[g] -= dGrp[g] + cGrp[g];
      }
      Ntot = nRisk.reduce((a, b) => a + b, 0);
    }
  }

  // Drop last group (sum of U is 0, rank <= G - 1)
  const kDim = numGroups - 1;
  const Ured = U.slice(0, kDim);
  const Vred = Array.from({ length: kDim }, (_, r) => V[r].slice(0, kDim));

  const { stat, df } = quadFormInverse(Ured, Vred);
  const pVal = Number.isFinite(stat) && df > 0 ? chiSquarePValue(stat, df) : NaN;

  // Linear trend test (df = 1)
  let trendChiSq = NaN;
  let trendP = NaN;
  if (numGroups >= 2) {
    const scores = Array.isArray(trendScores) && trendScores.length === numGroups
      ? trendScores
      : Array.from({ length: numGroups }, (_, g) => g + 1);
    const num = dot(scores, U);
    const denom = dot(scores, matVecMul(V, scores));
    if (denom > 1e-14) {
      trendChiSq = (num * num) / denom;
      trendP = chiSquarePValue(trendChiSq, 1);
    }
  }

  return {
    valid: true,
    testType,
    chiSq: stat,
    df,
    p: pVal,
    trendChiSq,
    trendDf: 1,
    trendP,
    U,
    obsEventsByGroup,
    expEventsByGroup
  };
}

/**
 * Full Kaplan-Meier Analysis orchestrator (Overall, Grouped, Stratified, Pairwise, RMST).
 */
export function runKaplanMeierAnalysis(dataset, options = {}) {
  const {
    factorVar = null,
    ciLevel = 0.95,
    ciType = "log-log",
    medianCiMethod = "spss",
    rmstTau = null,
    tests = ["logrank"],
    fhRho = 1,
    fhGamma = 0,
    pairwise = false,
    pairwiseAdjust = "none",
    linearTrend = false
  } = options;

  const { times, events, weights, strataVar, strataLevels, strataDisplay, strataIndices, factorInfo, rawFactors } = dataset;
  const hasFactor = Boolean(factorVar && factorInfo[factorVar]);
  const groups = [];
  const overallKM = computeSingleGroupKM(times, events, weights, { ciLevel, ciType, medianCiMethod, rmstTau });

  let factorLevels = ["Overall"];
  let factorDisplay = ["Overall"];
  let groupIndices = new Array(dataset.n).fill(0);

  if (hasFactor) {
    const fi = factorInfo[factorVar];
    factorLevels = fi.levels;
    factorDisplay = fi.displayLevels;
    groupIndices = rawFactors[factorVar].map(v => fi.levelToIdx.get(v));
  }

  // Compute KM curves per (Stratum x Factor Level)
  for (let s = 0; s < strataLevels.length; s++) {
    for (let g = 0; g < factorLevels.length; g++) {
      const tSub = [];
      const eSub = [];
      const wSub = [];
      for (let i = 0; i < dataset.n; i++) {
        if (strataIndices[i] === s && groupIndices[i] === g) {
          tSub.push(times[i]);
          eSub.push(events[i]);
          wSub.push(weights[i]);
        }
      }
      if (tSub.length === 0) continue;
      const km = computeSingleGroupKM(tSub, eSub, wSub, { ciLevel, ciType, medianCiMethod, rmstTau });
      groups.push({
        stratumIndex: s,
        stratumLabel: strataVar ? strataDisplay[s] : null,
        groupIndex: g,
        groupLabel: factorDisplay[g],
        displayLabel: strataVar && hasFactor
          ? `${strataDisplay[s]} | ${factorDisplay[g]}`
          : (hasFactor ? factorDisplay[g] : strataDisplay[s]),
        km
      });
    }
  }

  // Automatic common-tau RMST comparison if requested and factor exists
  let rmstComparison = null;
  if (hasFactor && factorLevels.length >= 2) {
    const groupMaxTimes = [];
    for (let g = 0; g < factorLevels.length; g++) {
      let mx = 0;
      for (let i = 0; i < dataset.n; i++) {
        if (groupIndices[i] === g && times[i] > mx) mx = times[i];
      }
      if (mx > 0) groupMaxTimes.push(mx);
    }
    const commonTau = Number.isFinite(rmstTau) && rmstTau > 0
      ? rmstTau
      : (groupMaxTimes.length > 0 ? Math.min(...groupMaxTimes) : overallKM.maxTime);

    const rmstRows = [];
    let refRow = null;
    const z = normalQuantile(1 - (1 - ciLevel) / 2);
    for (let g = 0; g < factorLevels.length; g++) {
      const tSub = [];
      const eSub = [];
      const wSub = [];
      for (let i = 0; i < dataset.n; i++) {
        if (groupIndices[i] === g) {
          tSub.push(times[i]);
          eSub.push(events[i]);
          wSub.push(weights[i]);
        }
      }
      const kmG = computeSingleGroupKM(tSub, eSub, wSub, { ciLevel, rmstTau: commonTau });
      const rInfo = kmG.rmst || kmG.mean;
      const row = {
        group: factorDisplay[g],
        tau: commonTau,
        rmst: rInfo.mean,
        se: rInfo.se,
        ciLow: rInfo.ciLow,
        ciHigh: rInfo.ciHigh,
        diff: null,
        diffSe: null,
        diffCiLow: null,
        diffCiHigh: null,
        z: null,
        p: null
      };
      if (g === 0) {
        refRow = row;
      } else if (refRow) {
        const diff = row.rmst - refRow.rmst;
        const diffSe = Math.sqrt(row.se * row.se + refRow.se * refRow.se);
        const zStat = diffSe > 1e-12 ? diff / diffSe : NaN;
        const pVal = Number.isFinite(zStat) ? 2 * (1 - normalCDF(Math.abs(zStat))) : NaN;
        row.diff = diff;
        row.diffSe = diffSe;
        row.diffCiLow = diff - z * diffSe;
        row.diffCiHigh = diff + z * diffSe;
        row.z = zStat;
        row.p = pVal;
      }
      rmstRows.push(row);
    }
    rmstComparison = { tau: commonTau, refGroup: factorDisplay[0], rows: rmstRows };
  }

  // Overall Comparison Tests
  const comparisons = [];
  const trendTests = [];
  const pairwiseResults = [];

  if (hasFactor && factorLevels.length >= 2) {
    const testLabels = {
      logrank: "Log Rank (Mantel-Cox)",
      breslow: "Breslow (Generalized Wilcoxon)",
      tarone_ware: "Tarone-Ware",
      peto_peto: "Peto-Peto (Prentice)",
      fleming_harrington: `Fleming-Harrington (ρ=${fhRho}, γ=${fhGamma})`
    };

    const allNumericLevels = factorLevels.every(isNumericString);
    const trendScores = allNumericLevels ? factorLevels.map(Number) : factorLevels.map((_, i) => i + 1);

    for (const tType of tests) {
      const res = computeWeightedLogRankTest({
        times,
        events,
        weights,
        groupIndices,
        numGroups: factorLevels.length,
        strataIndices: strataVar ? strataIndices : null,
        testType: tType,
        fhRho,
        fhGamma,
        trendScores
      });
      comparisons.push({
        testType: tType,
        label: testLabels[tType] || tType,
        chiSq: res.chiSq,
        df: res.df,
        p: res.p,
        obsEvents: res.obsEventsByGroup,
        expEvents: res.expEventsByGroup
      });

      if (linearTrend && factorLevels.length >= 3) {
        trendTests.push({
          testType: tType,
          label: `${testLabels[tType] || tType} (Linear Trend)`,
          chiSq: res.trendChiSq,
          df: res.trendDf,
          p: res.trendP
        });
      }

      if (pairwise && factorLevels.length >= 3) {
        const pairRows = [];
        const rawPs = [];
        for (let g1 = 0; g1 < factorLevels.length; g1++) {
          for (let g2 = g1 + 1; g2 < factorLevels.length; g2++) {
            const subT = [];
            const subE = [];
            const subW = [];
            const subG = [];
            const subS = [];
            for (let i = 0; i < dataset.n; i++) {
              if (groupIndices[i] === g1 || groupIndices[i] === g2) {
                subT.push(times[i]);
                subE.push(events[i]);
                subW.push(weights[i]);
                subG.push(groupIndices[i] === g1 ? 0 : 1);
                subS.push(strataIndices[i]);
              }
            }
            const pRes = computeWeightedLogRankTest({
              times: subT,
              events: subE,
              weights: subW,
              groupIndices: subG,
              numGroups: 2,
              strataIndices: strataVar ? subS : null,
              testType: tType,
              fhRho,
              fhGamma
            });
            rawPs.push(pRes.p);
            pairRows.push({
              group1: factorDisplay[g1],
              group2: factorDisplay[g2],
              chiSq: pRes.chiSq,
              df: pRes.df,
              p: pRes.p,
              pAdj: pRes.p
            });
          }
        }
        const adjPs = adjustSurvivalPValues(rawPs, pairwiseAdjust);
        pairRows.forEach((r, idx) => { r.pAdj = adjPs[idx]; });
        pairwiseResults.push({
          testType: tType,
          label: testLabels[tType] || tType,
          adjustMethod: pairwiseAdjust,
          rows: pairRows
        });
      }
    }
  }

  return {
    overall: overallKM,
    hasFactor,
    factorVar,
    factorDisplay,
    hasStrata: Boolean(strataVar),
    strataVar,
    groups,
    comparisons,
    trendTests,
    pairwiseResults,
    rmstComparison
  };
}

/* ============================================================================
 * 6. ACTUARIAL LIFE TABLES ENGINE (SPSS SURVIVAL + LEE-DESU WILCOXON-GEHAN)
 * ========================================================================== */

/**
 * Compute single-group Actuarial Life Table matching IBM SPSS SURVIVAL.
 */
export function computeSingleLifeTable(times, events, weights, boundaries) {
  const nIntervals = boundaries.length; // intervals [b[k], b[k+1]) with last [b[M-1], Inf)
  const dArr = new Array(nIntervals).fill(0);
  const wArr = new Array(nIntervals).fill(0);

  for (let i = 0; i < times.length; i++) {
    const t = times[i];
    const wt = weights[i];
    // Find interval k such that b[k] <= t < b[k+1]
    let k = nIntervals - 1;
    for (let j = 0; j < nIntervals - 1; j++) {
      if (t >= boundaries[j] && t < boundaries[j + 1]) {
        k = j;
        break;
      }
    }
    if (events[i] === 1) dArr[k] += wt;
    else wArr[k] += wt;
  }

  const totalN = weights.reduce((a, b) => a + b, 0);
  let entering = totalN;
  let cumSurv = 1.0;
  let gwSum = 0.0;
  const rows = [];
  let medianTime = null;
  let medianReached = false;

  for (let k = 0; k < nIntervals; k++) {
    const start = boundaries[k];
    const isLastOpen = k === nIntervals - 1;
    const width = isLastOpen ? null : boundaries[k + 1] - boundaries[k];

    if (entering <= 0 && k > 0) break;

    const withdrawing = wArr[k];
    const exposed = entering - 0.5 * withdrawing;
    const termEvents = dArr[k];
    const propTerm = exposed > 0 ? termEvents / exposed : 0;
    const propSurv = Math.max(0, 1 - propTerm);
    const prevCumSurv = cumSurv;
    const prevGwSum = gwSum;

    cumSurv = prevCumSurv * propSurv;
    if (exposed > 0 && propSurv > 0 && propTerm > 0) {
      gwSum += propTerm / (exposed * propSurv);
    }

    const seCumSurv = cumSurv > 0 ? cumSurv * Math.sqrt(gwSum) : 0;

    // Probability density & SE (undefined on open-ended last interval)
    let pdf = null;
    let sePdf = null;
    let hazard = null;
    let seHazard = null;

    if (!isLastOpen && width > 0) {
      pdf = (prevCumSurv * propTerm) / width;
      if (termEvents > 0 && exposed > 0) {
        sePdf = pdf * Math.sqrt(prevGwSum + propSurv / (exposed * propTerm));
      } else {
        sePdf = 0;
      }

      const denomH = width * (1 + propSurv);
      hazard = denomH > 0 ? (2 * propTerm) / denomH : 0;
      if (termEvents > 0 && exposed > 0) {
        const inner = Math.max(0, 1 - Math.pow((width * hazard) / 2, 2));
        seHazard = hazard * Math.sqrt(inner / (exposed * propTerm));
      } else {
        seHazard = 0;
      }
    }

    // SPSS Life Table Median interpolation
    if (!medianReached && cumSurv <= 0.5 && prevCumSurv > 0.5) {
      if (!isLastOpen && width > 0 && prevCumSurv > cumSurv) {
        medianTime = start + width * ((prevCumSurv - 0.5) / (prevCumSurv - cumSurv));
      } else {
        medianTime = start;
      }
      medianReached = true;
    }

    rows.push({
      intervalIndex: k,
      start,
      end: isLastOpen ? Infinity : boundaries[k + 1],
      width,
      entering,
      withdrawing,
      exposed,
      termEvents,
      propTerm,
      propSurv,
      cumSurv,
      seCumSurv,
      pdf,
      sePdf,
      hazard,
      seHazard
    });

    entering = Math.max(0, entering - withdrawing - termEvents);
  }

  return {
    totalN,
    totalEvents: dArr.reduce((a, b) => a + b, 0),
    totalWithdrawing: wArr.reduce((a, b) => a + b, 0),
    medianTime,
    medianReached,
    lastIntervalStart: rows.length > 0 ? rows[rows.length - 1].start : 0,
    dArr,
    wArr,
    rows
  };
}

/**
 * Exact Lee-Desu (1972) / IBM SPSS SURVIVAL Wilcoxon (Gehan) statistic across G groups.
 */
export function computeLeeDesuTest(groupTables) {
  const G = groupTables.length;
  if (G < 2) return { valid: false, stat: NaN, df: 0, p: NaN };

  const M = groupTables[0].dArr.length;
  const dPool = new Array(M).fill(0);
  const wPool = new Array(M).fill(0);
  const nGrp = groupTables.map(gt => gt.totalN);
  const N = nGrp.reduce((a, b) => a + b, 0);

  for (let g = 0; g < G; g++) {
    for (let k = 0; k < M; k++) {
      dPool[k] += groupTables[g].dArr[k];
      wPool[k] += groupTables[g].wArr[k];
    }
  }

  // Scores U_event[k] and U_cens[k]
  const uEvent = new Array(M).fill(0);
  const uCens = new Array(M).fill(0);
  let eventsBefore = 0;
  let totalAfter = N;

  for (let k = 0; k < M; k++) {
    totalAfter -= dPool[k] + wPool[k];
    uCens[k] = eventsBefore;
    uEvent[k] = eventsBefore - totalAfter;
    eventsBefore += dPool[k];
  }

  let ssU = 0;
  for (let k = 0; k < M; k++) {
    ssU += dPool[k] * uEvent[k] * uEvent[k] + wPool[k] * uCens[k] * uCens[k];
  }

  if (ssU <= 1e-14 || N <= 1) {
    return { valid: true, stat: 0, df: G - 1, p: 1.0 };
  }

  let numSum = 0;
  const groupScores = [];
  for (let g = 0; g < G; g++) {
    let Sg = 0;
    for (let k = 0; k < M; k++) {
      Sg += groupTables[g].dArr[k] * uEvent[k] + groupTables[g].wArr[k] * uCens[k];
    }
    groupScores.push(Sg);
    if (nGrp[g] > 0) numSum += (Sg * Sg) / nGrp[g];
  }

  const stat = ((N - 1) * numSum) / ssU;
  const df = G - 1;
  const p = chiSquarePValue(stat, df);

  return { valid: true, stat, df, p, groupScores };
}

/**
 * Full Actuarial Life Tables orchestrator.
 */
export function runLifeTablesAnalysis(dataset, options = {}) {
  const {
    factorVar = null,
    intervalWidth = null,
    maxTime = null,
    pairwise = false,
    pairwiseAdjust = "none"
  } = options;

  const { times, events, weights, factorInfo, rawFactors } = dataset;
  const dataMax = Math.max(...times);
  const effectiveMax = Number.isFinite(maxTime) && maxTime > 0 ? maxTime : dataMax;

  // Smart default interval width (~10 clean intervals if not specified)
  let width = Number(intervalWidth);
  if (!Number.isFinite(width) || width <= 0) {
    const rawStep = effectiveMax / 10;
    const mag = Math.pow(10, Math.floor(Math.log10(Math.max(rawStep, 1e-6))));
    const norm = rawStep / mag;
    const nice = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
    width = nice * mag;
  }

  // Construct interval start boundaries [0, width, 2*width, ..., <= effectiveMax]
  const boundaries = [];
  let cur = 0;
  let guard = 0;
  while (cur <= effectiveMax + 1e-9 && guard < 200) {
    boundaries.push(Number(cur.toFixed(10)));
    cur += width;
    guard++;
  }
  if (boundaries.length < 2) boundaries.push(effectiveMax);

  const hasFactor = Boolean(factorVar && factorInfo[factorVar]);
  const groups = [];

  if (!hasFactor) {
    const tbl = computeSingleLifeTable(times, events, weights, boundaries);
    groups.push({ groupLabel: "Overall", table: tbl });
    return {
      hasFactor: false,
      width,
      boundaries,
      groups,
      overallTest: null,
      pairwiseTests: []
    };
  }

  const fi = factorInfo[factorVar];
  for (let g = 0; g < fi.levels.length; g++) {
    const lv = fi.levels[g];
    const tSub = [];
    const eSub = [];
    const wSub = [];
    for (let i = 0; i < dataset.n; i++) {
      if (rawFactors[factorVar][i] === lv) {
        tSub.push(times[i]);
        eSub.push(events[i]);
        wSub.push(weights[i]);
      }
    }
    if (tSub.length === 0) continue;
    groups.push({
      groupLabel: fi.displayLevels[g],
      table: computeSingleLifeTable(tSub, eSub, wSub, boundaries)
    });
  }

  const overallTest = groups.length >= 2 ? computeLeeDesuTest(groups.map(g => g.table)) : null;

  const pairwiseTests = [];
  if (pairwise && groups.length >= 3) {
    const rawPs = [];
    for (let i = 0; i < groups.length; i++) {
      for (let j = i + 1; j < groups.length; j++) {
        const res = computeLeeDesuTest([groups[i].table, groups[j].table]);
        rawPs.push(res.p);
        pairwiseTests.push({
          group1: groups[i].groupLabel,
          group2: groups[j].groupLabel,
          stat: res.stat,
          df: res.df,
          p: res.p,
          pAdj: res.p
        });
      }
    }
    const adj = adjustSurvivalPValues(rawPs, pairwiseAdjust);
    pairwiseTests.forEach((r, idx) => { r.pAdj = adj[idx]; });
  }

  return {
    hasFactor: true,
    factorVar,
    width,
    boundaries,
    groups,
    overallTest,
    pairwiseTests,
    pairwiseAdjust
  };
}

/* ============================================================================
 * 7. COX PROPORTIONAL HAZARDS ENGINE (BRESLOW & EFRON, STRATA, T_COV_, VCE)
 * ========================================================================== */

/**
 * Evaluate partial log-likelihood, score vector U, observed information I,
 * and optional per-observation score residuals & baseline hazard increments.
 * Supports Breslow & Efron ties, Stratification, Left-Truncation, Offset,
 * Frequency/Probability Weights, and Time-Dependent Covariates.
 */
export function evaluateCoxPartialLikelihood(beta, data, options = {}) {
  const {
    ties = "breslow",
    computeResiduals = false,
    computeBaseline = false
  } = options;

  const {
    n,
    times,
    startTimes,
    hasLeftTruncation,
    events,
    weights,
    weightType,
    offsets,
    strataIndices,
    strataLevels,
    X,
    timeDepMeta = []
  } = data;

  const p = beta.length;
  const hasTimeDep = timeDepMeta.length > 0;
  const tdColSet = new Map(timeDepMeta.map(td => [td.colIndex, td]));

  // Group indices by stratum
  const numStrata = strataLevels.length;
  const strataBuckets = Array.from({ length: numStrata }, () => []);
  for (let i = 0; i < n; i++) strataBuckets[strataIndices[i]].push(i);

  let logLik = 0;
  const U = new Array(p).fill(0);
  const I = zeros(p, p);
  const scoreRes = computeResiduals ? Array.from({ length: n }, () => new Array(p).fill(0)) : null;
  const cumHazObs = computeResiduals ? new Array(n).fill(0) : null;
  const baselineByStratum = computeBaseline ? [] : null;

  // Helper to evaluate covariate vector x_i(t)
  function getXatT(i, t) {
    if (!hasTimeDep) return X[i];
    const row = X[i].slice();
    for (const td of timeDepMeta) {
      row[td.colIndex] = X[i][td.colIndex] * evalTimeTransform(t, td.transform, td.cutoff);
    }
    return row;
  }

  for (let s = 0; s < numStrata; s++) {
    const idxAll = strataBuckets[s];
    if (idxAll.length === 0) continue;

    // Distinct ordered event times in this stratum
    const eventTimeSet = new Set();
    for (const i of idxAll) {
      if (events[i] === 1) eventTimeSet.add(times[i]);
    }
    const eventTimes = Array.from(eventTimeSet).sort((a, b) => a - b);
    const baselineRows = computeBaseline ? [] : null;
    let cumH0 = 0;

    if (!hasTimeDep && !hasLeftTruncation) {
      // ================================================================
      // FAST O(N log N + N p^2) REVERSE CUMULATIVE SCAN (NO T_COV_, NO LT)
      // ================================================================
      const sorted = idxAll.slice().sort((a, b) => {
        if (times[b] !== times[a]) return times[b] - times[a]; // descending time
        return events[a] - events[b]; // censored (0) processed before events (1) in desc order so all at t are in risk set
      });

      // Compute shifted linear predictors to prevent exp() overflow
      const eta = new Float64Array(n);
      let maxEta = -Infinity;
      for (const i of sorted) {
        let e = offsets[i];
        const xi = X[i];
        for (let j = 0; j < p; j++) e += xi[j] * beta[j];
        eta[i] = e;
        if (e > maxEta) maxEta = e;
      }
      if (!Number.isFinite(maxEta)) maxEta = 0;

      let S0 = 0;
      const S1 = new Float64Array(p);
      const S2 = new Float64Array(p * p);

      // Store per-event-time quantities for reverse-to-forward residual pass & baseline
      const evRecords = [];

      let pos = 0;
      while (pos < sorted.length) {
        const t = times[sorted[pos]];
        const tiedEvents = [];

        // Add all observations with time === t to the running risk set
        while (pos < sorted.length && times[sorted[pos]] === t) {
          const i = sorted[pos];
          const wExp = weights[i] * Math.exp(Math.min(700, Math.max(-700, eta[i] - maxEta)));
          S0 += wExp;
          const xi = X[i];
          for (let a = 0; a < p; a++) {
            const wxa = wExp * xi[a];
            S1[a] += wxa;
            const rowOff = a * p;
            for (let b = a; b < p; b++) {
              S2[rowOff + b] += wxa * xi[b];
            }
          }
          if (events[i] === 1) tiedEvents.push(i);
          pos++;
        }

        if (tiedEvents.length === 0) continue;

        let W_D = 0;
        let D0 = 0;
        const D1 = new Float64Array(p);
        const D2 = new Float64Array(p * p);
        const sumWX = new Float64Array(p);
        let sumWEta = 0;

        for (const i of tiedEvents) {
          const wi = weights[i];
          const wExp = wi * Math.exp(Math.min(700, Math.max(-700, eta[i] - maxEta)));
          W_D += wi;
          sumWEta += wi * (eta[i] - maxEta);
          D0 += wExp;
          const xi = X[i];
          for (let a = 0; a < p; a++) {
            sumWX[a] += wi * xi[a];
            const wxa = wExp * xi[a];
            D1[a] += wxa;
            const rowOff = a * p;
            for (let b = a; b < p; b++) {
              D2[rowOff + b] += wxa * xi[b];
            }
          }
        }

        const isEfron = ties === "efron" && (tiedEvents.length > 1 || (weightType === "fweight" && W_D > 1));
        if (!isEfron) {
          // BRESLOW
          logLik += sumWEta - W_D * Math.log(Math.max(S0, 1e-300));
          const xbar = new Float64Array(p);
          for (let a = 0; a < p; a++) {
            xbar[a] = S1[a] / S0;
            U[a] += sumWX[a] - W_D * xbar[a];
          }
          for (let a = 0; a < p; a++) {
            const rowOff = a * p;
            for (let b = a; b < p; b++) {
              const val = W_D * (S2[rowOff + b] / S0 - xbar[a] * xbar[b]);
              I[a][b] += val;
              if (b !== a) I[b][a] += val;
            }
          }

          if (computeResiduals || computeBaseline) {
            const dH0 = (W_D / S0) * Math.exp(-maxEta);
            evRecords.push({
              time: t,
              tiedEvents,
              isEfron: false,
              W_D,
              nRisk: 0, // filled if baseline requested
              dH0,
              xbar: Array.from(xbar),
              subSteps: [{ weight: dH0, xbar: Array.from(xbar), frac: 0 }]
            });
          }
        } else {
          // EFRON
          const dCount = weightType === "fweight" ? Math.round(W_D) : tiedEvents.length;
          const nSteps = Math.min(dCount, 200);
          const wStep = W_D / nSteps;
          logLik += sumWEta;
          const subSteps = computeResiduals || computeBaseline ? [] : null;
          let dH0Total = 0;

          for (let l = 0; l < nSteps; l++) {
            const aFrac = dCount <= 200 ? l / dCount : (l + 0.5) / nSteps;
            const s0l = Math.max(S0 - aFrac * D0, 1e-300);
            logLik -= wStep * Math.log(s0l);

            const xbarL = new Float64Array(p);
            for (let a = 0; a < p; a++) {
              xbarL[a] = (S1[a] - aFrac * D1[a]) / s0l;
              U[a] -= wStep * xbarL[a];
            }
            for (let a = 0; a < p; a++) {
              const rowOff = a * p;
              for (let b = a; b < p; b++) {
                const s2l = S2[rowOff + b] - aFrac * D2[rowOff + b];
                const val = wStep * (s2l / s0l - xbarL[a] * xbarL[b]);
                I[a][b] += val;
                if (b !== a) I[b][a] += val;
              }
            }

            if (subSteps) {
              const dhStep = (wStep / s0l) * Math.exp(-maxEta);
              dH0Total += dhStep;
              subSteps.push({ weight: dhStep, xbar: Array.from(xbarL), frac: aFrac });
            }
          }
          for (let a = 0; a < p; a++) U[a] += sumWX[a];

          if (computeResiduals || computeBaseline) {
            evRecords.push({
              time: t,
              tiedEvents,
              isEfron: true,
              W_D,
              dH0: dH0Total,
              subSteps
            });
          }
        }
      }

      // Forward pass for exact Score Residuals, Cox-Snell H_i, & Baseline Hazard
      if (computeResiduals || computeBaseline) {
        evRecords.reverse(); // ascending time order

        if (computeBaseline) {
          for (const rec of evRecords) {
            cumH0 += rec.dH0;
            baselineRows.push({
              time: rec.time,
              events: rec.W_D,
              dH0: rec.dH0,
              cumH0,
              surv0: Math.exp(-cumH0)
            });
          }
        }

        if (computeResiduals) {
          // Accumulate cumulative quantities along ascending event times
          let runningH = 0;
          const runningHX = new Float64Array(p);
          let evPtr = 0;

          const ascIdx = idxAll.slice().sort((a, b) => times[a] - times[b]);
          for (const i of ascIdx) {
            const ti = times[i];
            const xi = X[i];
            const expEta = Math.exp(Math.min(700, Math.max(-700, eta[i])));

            // Advance event pointer strictly before ti
            while (evPtr < evRecords.length && evRecords[evPtr].time < ti) {
              const rec = evRecords[evPtr];
              for (const st of rec.subSteps) {
                runningH += st.weight;
                for (let j = 0; j < p; j++) runningHX[j] += st.weight * st.xbar[j];
              }
              evPtr++;
            }

            // Check if there is an event record at exact time ti
            const recAtT = evPtr < evRecords.length && evRecords[evPtr].time === ti ? evRecords[evPtr] : null;

            let H_i = runningH;
            const HX_i = Float64Array.from(runningHX);

            if (recAtT) {
              if (events[i] === 1 && recAtT.isEfron) {
                // Efron event subject at ti: factor (1 - a_l) in risk contribution
                const nSt = recAtT.subSteps.length;
                for (const st of recAtT.subSteps) {
                  H_i += st.weight * (1 - st.frac);
                  for (let j = 0; j < p; j++) {
                    HX_i[j] += st.weight * (1 - st.frac) * st.xbar[j];
                    scoreRes[i][j] += (xi[j] - st.xbar[j]) / nSt;
                  }
                }
              } else {
                // Breslow (event or censored at ti) or Efron censored at ti
                for (const st of recAtT.subSteps) {
                  H_i += st.weight;
                  for (let j = 0; j < p; j++) HX_i[j] += st.weight * st.xbar[j];
                }
                if (events[i] === 1) {
                  const xb = recAtT.subSteps[0].xbar;
                  for (let j = 0; j < p; j++) scoreRes[i][j] += xi[j] - xb[j];
                }
              }
            }

            // Subtract risk-set integral: exp(eta_i) * (H_i * x_i - HX_i)
            for (let j = 0; j < p; j++) {
              scoreRes[i][j] -= expEta * (H_i * xi[j] - HX_i[j]);
            }
            cumHazObs[i] = expEta * H_i;
          }
        }
      }
    } else {
      // ================================================================
      // GENERAL RISK-SET EVALUATION (LEFT-TRUNCATION AND/OR TIME-DEPENDENT X(t))
      // ================================================================
      for (const tk of eventTimes) {
        const riskSet = [];
        const tiedEvents = [];
        const etaMap = new Map();
        const xMap = new Map();
        let maxEta = -Infinity;

        for (const i of idxAll) {
          if (startTimes[i] < tk && times[i] >= tk) {
            riskSet.push(i);
            const xi = getXatT(i, tk);
            xMap.set(i, xi);
            let e = offsets[i];
            for (let j = 0; j < p; j++) e += xi[j] * beta[j];
            etaMap.set(i, e);
            if (e > maxEta) maxEta = e;
            if (events[i] === 1 && times[i] === tk) tiedEvents.push(i);
          }
        }

        if (tiedEvents.length === 0 || riskSet.length === 0) continue;
        if (!Number.isFinite(maxEta)) maxEta = 0;

        let S0 = 0;
        const S1 = new Float64Array(p);
        const S2 = new Float64Array(p * p);
        for (const i of riskSet) {
          const wExp = weights[i] * Math.exp(Math.min(700, Math.max(-700, etaMap.get(i) - maxEta)));
          const xi = xMap.get(i);
          S0 += wExp;
          for (let a = 0; a < p; a++) {
            const wxa = wExp * xi[a];
            S1[a] += wxa;
            const rowOff = a * p;
            for (let b = a; b < p; b++) S2[rowOff + b] += wxa * xi[b];
          }
        }

        let W_D = 0;
        let D0 = 0;
        const D1 = new Float64Array(p);
        const D2 = new Float64Array(p * p);
        const sumWX = new Float64Array(p);
        let sumWEta = 0;
        const tiedSet = new Set(tiedEvents);

        for (const i of tiedEvents) {
          const wi = weights[i];
          const wExp = wi * Math.exp(Math.min(700, Math.max(-700, etaMap.get(i) - maxEta)));
          const xi = xMap.get(i);
          W_D += wi;
          sumWEta += wi * (etaMap.get(i) - maxEta);
          D0 += wExp;
          for (let a = 0; a < p; a++) {
            sumWX[a] += wi * xi[a];
            const wxa = wExp * xi[a];
            D1[a] += wxa;
            const rowOff = a * p;
            for (let b = a; b < p; b++) D2[rowOff + b] += wxa * xi[b];
          }
        }

        const isEfron = ties === "efron" && (tiedEvents.length > 1 || (weightType === "fweight" && W_D > 1));
        if (!isEfron) {
          logLik += sumWEta - W_D * Math.log(Math.max(S0, 1e-300));
          const xbar = new Float64Array(p);
          for (let a = 0; a < p; a++) {
            xbar[a] = S1[a] / S0;
            U[a] += sumWX[a] - W_D * xbar[a];
          }
          for (let a = 0; a < p; a++) {
            const rowOff = a * p;
            for (let b = a; b < p; b++) {
              const val = W_D * (S2[rowOff + b] / S0 - xbar[a] * xbar[b]);
              I[a][b] += val;
              if (b !== a) I[b][a] += val;
            }
          }

          const dH0 = (W_D / S0) * Math.exp(-maxEta);
          if (computeBaseline) {
            cumH0 += dH0;
            baselineRows.push({ time: tk, events: W_D, dH0, cumH0, surv0: Math.exp(-cumH0) });
          }
          if (computeResiduals) {
            for (const i of tiedEvents) {
              const xi = xMap.get(i);
              for (let j = 0; j < p; j++) scoreRes[i][j] += xi[j] - xbar[j];
            }
            for (const i of riskSet) {
              const xi = xMap.get(i);
              const expE = Math.exp(Math.min(700, Math.max(-700, etaMap.get(i))));
              const dHi = expE * dH0;
              cumHazObs[i] += dHi;
              for (let j = 0; j < p; j++) scoreRes[i][j] -= dHi * (xi[j] - xbar[j]);
            }
          }
        } else {
          const dCount = weightType === "fweight" ? Math.round(W_D) : tiedEvents.length;
          const nSteps = Math.min(dCount, 200);
          const wStep = W_D / nSteps;
          logLik += sumWEta;
          let dH0Total = 0;

          for (let l = 0; l < nSteps; l++) {
            const aFrac = dCount <= 200 ? l / dCount : (l + 0.5) / nSteps;
            const s0l = Math.max(S0 - aFrac * D0, 1e-300);
            logLik -= wStep * Math.log(s0l);

            const xbarL = new Float64Array(p);
            for (let a = 0; a < p; a++) {
              xbarL[a] = (S1[a] - aFrac * D1[a]) / s0l;
              U[a] -= wStep * xbarL[a];
            }
            for (let a = 0; a < p; a++) {
              const rowOff = a * p;
              for (let b = a; b < p; b++) {
                const s2l = S2[rowOff + b] - aFrac * D2[rowOff + b];
                const val = wStep * (s2l / s0l - xbarL[a] * xbarL[b]);
                I[a][b] += val;
                if (b !== a) I[b][a] += val;
              }
            }

            const dhStep = (wStep / s0l) * Math.exp(-maxEta);
            dH0Total += dhStep;

            if (computeResiduals) {
              for (const i of tiedEvents) {
                const xi = xMap.get(i);
                for (let j = 0; j < p; j++) scoreRes[i][j] += (xi[j] - xbarL[j]) / nSteps;
              }
              for (const i of riskSet) {
                const xi = xMap.get(i);
                const expE = Math.exp(Math.min(700, Math.max(-700, etaMap.get(i))));
                const mult = tiedSet.has(i) ? 1 - aFrac : 1;
                const dHi = expE * dhStep * mult;
                cumHazObs[i] += dHi;
                for (let j = 0; j < p; j++) scoreRes[i][j] -= dHi * (xi[j] - xbarL[j]);
              }
            }
          }
          for (let a = 0; a < p; a++) U[a] += sumWX[a];

          if (computeBaseline) {
            cumH0 += dH0Total;
            baselineRows.push({ time: tk, events: W_D, dH0: dH0Total, cumH0, surv0: Math.exp(-cumH0) });
          }
        }
      }
    }

    if (computeBaseline) {
      baselineByStratum.push({
        stratumIndex: s,
        stratumLabel: data.strataDisplay ? data.strataDisplay[s] : `Stratum ${s + 1}`,
        rows: baselineRows
      });
    }
  }

  return {
    logLik,
    U,
    I,
    scoreRes,
    cumHazObs,
    baselineByStratum
  };
}

/**
 * Fit Cox Proportional Hazards model via stabilized Newton-Raphson with
 * internal column scaling, LM damping, and step-halving line search.
 */
export function fitCoxPhModel(dataset, options = {}) {
  const {
    ties = "breslow",
    vceType = "oim",           // "oim" | "robust" | "cluster"
    maxIter = 50,
    tol = 1e-9,
    colSubset = null,          // optional array of column indices for reduced/stepwise fits
    skipDiagnostics = false
  } = options;

  const fullP = dataset.colNames.length;
  const activeCols = colSubset ? colSubset.slice() : Array.from({ length: fullP }, (_, j) => j);
  const p = activeCols.length;

  // Slice X and timeDepMeta to activeCols
  const oldToNew = new Map(activeCols.map((oldIdx, newIdx) => [oldIdx, newIdx]));
  const Xsub = dataset.X.map(row => activeCols.map(j => row[j]));
  const tdSub = (dataset.timeDepMeta || [])
    .filter(td => oldToNew.has(td.colIndex))
    .map(td => ({ ...td, colIndex: oldToNew.get(td.colIndex) }));
  const activeNames = activeCols.map(j => dataset.colNames[j]);

  const subData = {
    ...dataset,
    X: Xsub,
    colNames: activeNames,
    timeDepMeta: tdSub
  };

  // Null model evaluation (beta = 0)
  const betaZero = new Array(p).fill(0);
  const nullEval = evaluateCoxPartialLikelihood(betaZero, subData, { ties });
  const logLikNull = nullEval.logLik;

  if (p === 0) {
    return {
      converged: true,
      iterations: 0,
      p: 0,
      colIndices: activeCols,
      colNames: [],
      beta: [],
      se: [],
      vce: [],
      vceModel: [],
      logLik: logLikNull,
      logLikNull,
      lrt: { stat: 0, df: 0, p: 1 },
      scoreTest: { stat: 0, df: 0, p: 1 },
      waldTest: { stat: 0, df: 0, p: 1 },
      monotoneWarning: false,
      warnings: []
    };
  }

  // Global Score Test at beta = 0
  const scoreRes0 = quadFormInverse(nullEval.U, nullEval.I);
  const scoreTest = {
    stat: scoreRes0.stat,
    df: p,
    p: Number.isFinite(scoreRes0.stat) ? chiSquarePValue(scoreRes0.stat, p) : NaN
  };

  // Internal standardization of static columns for numerical precision (never center TD cols!)
  const tdNewSet = new Set(tdSub.map(td => td.colIndex));
  const colMeans = new Array(p).fill(0);
  const colScales = new Array(p).fill(1);
  const wSum = dataset.nWeighted || dataset.n;

  for (let j = 0; j < p; j++) {
    let mean = 0;
    for (let i = 0; i < dataset.n; i++) mean += dataset.weights[i] * Xsub[i][j];
    mean /= wSum;
    colMeans[j] = mean;

    let vSum = 0;
    for (let i = 0; i < dataset.n; i++) {
      const d = Xsub[i][j] - mean;
      vSum += dataset.weights[i] * d * d;
    }
    const sd = Math.sqrt(vSum / wSum);
    colScales[j] = sd > 1e-12 ? sd : 1;
  }

  const Xscaled = Xsub.map(row =>
    row.map((val, j) => (tdNewSet.has(j) ? val / colScales[j] : (val - colMeans[j]) / colScales[j]))
  );
  const scaledData = { ...subData, X: Xscaled };

  // Newton-Raphson + LM Damping + Step-Halving
  let betaSc = new Array(p).fill(0);
  let curEval = evaluateCoxPartialLikelihood(betaSc, scaledData, { ties });
  let converged = false;
  let iter = 0;
  let lambda = 0;

  for (iter = 1; iter <= maxIter; iter++) {
    let step = null;
    let damp = lambda;

    for (let attempt = 0; attempt < 8; attempt++) {
      const H = cloneMatrix(curEval.I);
      if (damp > 0) {
        for (let j = 0; j < p; j++) H[j][j] += damp * Math.max(1, Math.abs(H[j][j]));
      }
      const cand = solveLinear(H, curEval.U);
      if (cand && cand.every(Number.isFinite)) {
        step = cand;
        break;
      }
      damp = damp === 0 ? 1e-6 : damp * 10;
    }

    if (!step) break;

    // Limit extreme single step to avoid wild overshoot on separation
    const maxStep = Math.max(...step.map(Math.abs));
    if (maxStep > 5) {
      const shrink = 5 / maxStep;
      for (let j = 0; j < p; j++) step[j] *= shrink;
    }

    // Backtracking line search (step-halving)
    let alpha = 1.0;
    let accepted = false;
    let nextBeta = betaSc;
    let nextEval = curEval;

    for (let hs = 0; hs < 25; hs++) {
      const candBeta = betaSc.map((b, j) => b + alpha * step[j]);
      const candEval = evaluateCoxPartialLikelihood(candBeta, scaledData, { ties });
      if (Number.isFinite(candEval.logLik) && candEval.logLik >= curEval.logLik - 1e-12) {
        nextBeta = candBeta;
        nextEval = candEval;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }

    const llDiff = Math.abs(nextEval.logLik - curEval.logLik);
    const paramDiff = Math.max(...nextBeta.map((b, j) => Math.abs(b - betaSc[j])));
    const gradNorm = Math.max(...nextEval.U.map(Math.abs));

    betaSc = nextBeta;
    curEval = nextEval;
    lambda = accepted ? Math.max(0, damp * 0.1) : Math.max(1e-6, damp * 10);

    if (llDiff < tol * (1 + Math.abs(curEval.logLik)) && paramDiff < 1e-7 && gradNorm < 1e-5) {
      converged = true;
      break;
    }
    if (!accepted && llDiff < 1e-10) {
      converged = gradNorm < 1e-3;
      break;
    }
  }

  // Transform beta back to original covariate scale
  const beta = betaSc.map((b, j) => b / colScales[j]);

  // Final evaluation on original scale (also retrieves exact residuals & baseline hazard if needed)
  const finalEval = evaluateCoxPartialLikelihood(beta, subData, {
    ties,
    computeResiduals: !skipDiagnostics || vceType === "robust" || vceType === "cluster" || dataset.weightType === "pweight",
    computeBaseline: !skipDiagnostics
  });

  const { inv: vceModelRaw, singular: singularInfo } = safeInvertSymmetric(finalEval.I);
  const vceModel = vceModelRaw || zeros(p, p);

  // Determine effective VCE
  const effectiveVceType = vceType === "cluster" && dataset.clusterIndices
    ? "cluster"
    : (vceType === "robust" || (vceType === "oim" && dataset.weightType === "pweight"))
      ? "robust"
      : "oim";

  let vce = vceModel;
  let numClusters = null;

  if ((effectiveVceType === "robust" || effectiveVceType === "cluster") && finalEval.scoreRes) {
    const meat = zeros(p, p);

    if (effectiveVceType === "cluster" && dataset.clusterIndices) {
      const M = dataset.clusterLevels.length;
      numClusters = M;
      const clusterSums = Array.from({ length: M }, () => new Array(p).fill(0));
      for (let i = 0; i < dataset.n; i++) {
        const cIdx = dataset.clusterIndices[i];
        const wi = dataset.weights[i];
        const ri = finalEval.scoreRes[i];
        for (let j = 0; j < p; j++) clusterSums[cIdx][j] += wi * ri[j];
      }
      const scaleCluster = M > 1 ? M / (M - 1) : 1;
      for (let m = 0; m < M; m++) {
        const gm = clusterSums[m];
        for (let a = 0; a < p; a++) {
          for (let b = a; b < p; b++) {
            const val = scaleCluster * gm[a] * gm[b];
            meat[a][b] += val;
            if (b !== a) meat[b][a] += val;
          }
        }
      }
    } else {
      // Lin-Wei robust sandwich
      for (let i = 0; i < dataset.n; i++) {
        const wi = dataset.weights[i];
        // fweight: w_i replicated independent obs -> weight^1; pweight: weighted score w_i*L_i -> weight^2
        const mult = dataset.weightType === "fweight" ? wi : wi * wi;
        const ri = finalEval.scoreRes[i];
        for (let a = 0; a < p; a++) {
          for (let b = a; b < p; b++) {
            const val = mult * ri[a] * ri[b];
            meat[a][b] += val;
            if (b !== a) meat[b][a] += val;
          }
        }
      }
    }

    vce = matMul(matMul(vceModel, meat), vceModel);
  }

  const se = Array.from({ length: p }, (_, j) => Math.sqrt(Math.max(0, vce[j][j])));
  const seModel = Array.from({ length: p }, (_, j) => Math.sqrt(Math.max(0, vceModel[j][j])));

  // Omnibus LRT & Wald Tests
  const lrtStat = Math.max(0, 2 * (finalEval.logLik - logLikNull));
  const lrt = { stat: lrtStat, df: p, p: chiSquarePValue(lrtStat, p) };

  const waldRes = quadFormInverse(beta, vce);
  const waldTest = {
    stat: waldRes.stat,
    df: p,
    p: Number.isFinite(waldRes.stat) ? chiSquarePValue(waldRes.stat, p) : NaN
  };

  // Detect monotone likelihood (quasi-complete separation in survival data)
  let monotoneWarning = false;
  for (let j = 0; j < p; j++) {
    if (Math.abs(betaSc[j]) > 12 || (se[j] > 100 && Math.abs(beta[j]) > 5)) {
      monotoneWarning = true;
      break;
    }
  }

  // Linear predictors & covariate means (for SPSS-style baseline survival at covariate means)
  const linearPredictors = new Array(dataset.n);
  let meanEta = 0;
  for (let j = 0; j < p; j++) {
    if (!tdNewSet.has(j)) meanEta += colMeans[j] * beta[j];
  }
  const expMeanEta = Math.exp(Math.min(700, Math.max(-700, meanEta)));

  for (let i = 0; i < dataset.n; i++) {
    let e = dataset.offsets[i];
    for (let j = 0; j < p; j++) e += Xsub[i][j] * beta[j];
    linearPredictors[i] = e;
  }

  // Enrich baseline rows with survival at covariate means (SPSS COXREG default)
  if (finalEval.baselineByStratum) {
    for (const st of finalEval.baselineByStratum) {
      for (const r of st.rows) {
        r.cumHMean = r.cumH0 * expMeanEta;
        r.survMean = Math.exp(-r.cumHMean);
      }
    }
  }

  const warnings = [];
  if (!converged) warnings.push(`Cox PH optimization reached maximum iterations (${maxIter}) without strict convergence.`);
  if (singularInfo) warnings.push("Observed information matrix was near-singular; a stabilized inverse was applied.");
  if (monotoneWarning) {
    warnings.push("Possible monotone likelihood (complete/quasi-complete separation) detected: one or more Hazard Ratios or Standard Errors are extreme.");
  }

  return {
    converged,
    iterations: iter,
    ties,
    vceType: effectiveVceType,
    numClusters,
    p,
    colIndices: activeCols,
    colNames: activeNames,
    colMeans,
    beta,
    se,
    seModel,
    vce,
    vceModel,
    infoMatrix: finalEval.I,
    scoreVector: finalEval.U,
    logLik: finalEval.logLik,
    logLikNull,
    neg2LL: -2 * finalEval.logLik,
    neg2LLNull: -2 * logLikNull,
    lrt,
    scoreTest,
    waldTest,
    linearPredictors,
    meanEta,
    scoreRes: finalEval.scoreRes,
    cumHazObs: finalEval.cumHazObs,
    baselineByStratum: finalEval.baselineByStratum,
    monotoneWarning,
    warnings
  };
}

/**
 * Build APA-ready Parameter Estimates rows (B, SE, Wald/z, df, p, Exp(B)/HR, 95% CI).
 */
export function buildCoxParameterRows(fit, ciLevel = 0.95) {
  const zCrit = normalQuantile(1 - (1 - ciLevel) / 2);
  const rows = [];
  for (let j = 0; j < fit.p; j++) {
    const b = fit.beta[j];
    const se = fit.se[j];
    const z = se > 1e-15 ? b / se : NaN;
    const wald = Number.isFinite(z) ? z * z : NaN;
    const p = Number.isFinite(wald) ? chiSquarePValue(wald, 1) : NaN;
    const hr = Math.exp(Math.min(700, Math.max(-700, b)));
    const ciLow = Number.isFinite(se) ? Math.exp(Math.min(700, Math.max(-700, b - zCrit * se))) : NaN;
    const ciHigh = Number.isFinite(se) ? Math.exp(Math.min(700, Math.max(-700, b + zCrit * se))) : NaN;

    rows.push({
      term: fit.colNames[j],
      b,
      se,
      z,
      wald,
      df: 1,
      p,
      hr,
      ciLow,
      ciHigh
    });
  }
  return rows;
}

/**
 * Compute Type III Model Effects (Omnibus Wald & Likelihood Ratio) per term.
 */
export function computeCoxTypeIIIEffects(dataset, fullFit, options = {}) {
  const { includeLR = true } = options;
  const activeSet = new Set(fullFit.colIndices);
  const oldToFitIdx = new Map(fullFit.colIndices.map((c, idx) => [c, idx]));
  const rows = [];

  for (const tm of dataset.termMeta) {
    if (tm.isIntercept) continue;
    const fitIdxList = tm.colIndices.filter(c => activeSet.has(c)).map(c => oldToFitIdx.get(c));
    if (fitIdxList.length === 0) continue;

    const df = fitIdxList.length;
    const bSub = fitIdxList.map(i => fullFit.beta[i]);
    const vSub = fitIdxList.map(r => fitIdxList.map(c => fullFit.vce[r][c]));
    const waldRes = quadFormInverse(bSub, vSub);
    const waldP = Number.isFinite(waldRes.stat) ? chiSquarePValue(waldRes.stat, df) : NaN;

    let lrStat = null;
    let lrP = null;
    if (includeLR) {
      const dropSet = new Set(tm.colIndices);
      const reducedCols = fullFit.colIndices.filter(c => !dropSet.has(c));
      const redFit = fitCoxPhModel(dataset, {
        ties: fullFit.ties,
        vceType: "oim",
        colSubset: reducedCols,
        skipDiagnostics: true
      });
      lrStat = Math.max(0, 2 * (fullFit.logLik - redFit.logLik));
      lrP = chiSquarePValue(lrStat, df);
    }

    rows.push({
      term: tm.label,
      df,
      waldChiSq: waldRes.stat,
      waldP,
      lrChiSq: lrStat,
      lrP
    });
  }

  return rows;
}

/**
 * Compute Generalized VIF (Fox & Monette 1992) from Cox Fisher Information Matrix.
 * Parity with R car::vif(coxph).
 */
export function computeCoxGvif(dataset, fit) {
  if (fit.p < 2) return [];
  const vMat = fit.vceModel;
  const p = fit.p;
  const R = zeros(p, p);
  for (let i = 0; i < p; i++) {
    for (let j = 0; j < p; j++) {
      const d = Math.sqrt(Math.max(1e-30, vMat[i][i] * vMat[j][j]));
      R[i][j] = vMat[i][j] / d;
    }
  }

  const { inv: Rinv } = safeInvertSymmetric(R);
  if (!Rinv) return [];

  const detSym = (M) => {
    const m = M.length;
    if (m === 1) return M[0][0];
    // Cholesky determinant for symmetric PD matrix
    const L = zeros(m, m);
    let prod = 1;
    for (let i = 0; i < m; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = M[i][j];
        for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
        if (i === j) {
          if (sum <= 1e-18) return 1e-18;
          L[i][i] = Math.sqrt(sum);
          prod *= L[i][i];
        } else {
          L[i][j] = sum / L[j][j];
        }
      }
    }
    return prod * prod;
  };

  const detR = detSym(R);
  const oldToFitIdx = new Map(fit.colIndices.map((c, idx) => [c, idx]));
  const rows = [];

  for (const tm of dataset.termMeta) {
    if (tm.isIntercept) continue;
    const idx = tm.colIndices.filter(c => oldToFitIdx.has(c)).map(c => oldToFitIdx.get(c));
    if (idx.length === 0) continue;

    const df = idx.length;
    let gvif;
    if (df === 1) {
      gvif = Rinv[idx[0]][idx[0]];
    } else {
      const compIdx = [];
      const idxSet = new Set(idx);
      for (let j = 0; j < p; j++) if (!idxSet.has(j)) compIdx.push(j);
      const R11 = idx.map(r => idx.map(c => R[r][c]));
      const R22 = compIdx.map(r => compIdx.map(c => R[r][c]));
      gvif = (detSym(R11) * (compIdx.length > 0 ? detSym(R22) : 1)) / detR;
    }
    gvif = Math.max(1, gvif);
    const adjGvif = Math.pow(gvif, 1 / (2 * df));
    rows.push({
      term: tm.label,
      df,
      gvif,
      adjGvif,
      tolerance: 1 / (adjGvif * adjGvif)
    });
  }
  return rows;
}

/**
 * 1-Block Stepwise Selection for Cox PH matching SPSS COXREG:
 * Methods: "enter" | "forward_lr" | "forward_wald" | "backward_lr" | "backward_wald"
 */
export function runCoxStepwiseSelection(dataset, options = {}) {
  const {
    method = "enter",
    ties = "breslow",
    vceType = "oim",
    pEntry = 0.05,
    pRemove = 0.10,
    maxSteps = 40
  } = options;

  const candidateTerms = dataset.termMeta.filter(tm => !tm.isIntercept && tm.colIndices.length > 0);
  if (method === "enter" || candidateTerms.length === 0) {
    const finalFit = fitCoxPhModel(dataset, { ties, vceType });
    return {
      method,
      steps: [],
      selectedTerms: candidateTerms.map(t => t.label),
      removedTerms: [],
      finalFit
    };
  }

  const isForward = method.startsWith("forward");
  const useLR = method.endsWith("lr");
  const activeTermIds = new Set(isForward ? [] : candidateTerms.map(t => t.id));
  const steps = [];

  const getColsForActive = (idSet) => {
    const cols = [];
    for (const tm of candidateTerms) {
      if (idSet.has(tm.id)) cols.push(...tm.colIndices);
    }
    return cols;
  };

  let curCols = getColsForActive(activeTermIds);
  let curFit = fitCoxPhModel(dataset, { ties, vceType: "oim", colSubset: curCols, skipDiagnostics: true });

  steps.push({
    step: 0,
    action: isForward ? "Null Model (Baseline)" : "Full Model (All Terms)",
    term: "—",
    stat: isForward ? 0 : curFit.lrt.stat,
    df: curCols.length,
    p: isForward ? null : curFit.lrt.p,
    neg2LL: -2 * curFit.logLik
  });

  for (let s = 1; s <= maxSteps; s++) {
    let changed = false;

    if (isForward) {
      // 1. Try entering best excluded term
      let bestAdd = null;
      for (const tm of candidateTerms) {
        if (activeTermIds.has(tm.id)) continue;
        const nextSet = new Set(activeTermIds);
        nextSet.add(tm.id);
        const nextCols = getColsForActive(nextSet);
        const candFit = fitCoxPhModel(dataset, { ties, vceType: "oim", colSubset: nextCols, skipDiagnostics: true });

        let stat;
        const df = tm.colIndices.length;
        if (useLR) {
          stat = Math.max(0, 2 * (candFit.logLik - curFit.logLik));
        } else {
          const oldToNew = new Map(candFit.colIndices.map((c, idx) => [c, idx]));
          const idxs = tm.colIndices.map(c => oldToNew.get(c));
          const bSub = idxs.map(i => candFit.beta[i]);
          const vSub = idxs.map(r => idxs.map(c => candFit.vce[r][c]));
          stat = quadFormInverse(bSub, vSub).stat;
        }
        const pVal = Number.isFinite(stat) ? chiSquarePValue(stat, df) : 1;
        if (pVal < pEntry && (!bestAdd || pVal < bestAdd.p || (pVal === bestAdd.p && stat > bestAdd.stat))) {
          bestAdd = { tm, stat, df, p: pVal, fit: candFit };
        }
      }

      if (bestAdd) {
        activeTermIds.add(bestAdd.tm.id);
        curFit = bestAdd.fit;
        changed = true;
        steps.push({
          step: steps.length,
          action: "Entered",
          term: bestAdd.tm.label,
          stat: bestAdd.stat,
          df: bestAdd.df,
          p: bestAdd.p,
          neg2LL: -2 * curFit.logLik
        });
      }

      // 2. Check backward elimination of previously entered terms
      if (changed && activeTermIds.size > 1) {
        let worstDrop = null;
        for (const tm of candidateTerms) {
          if (!activeTermIds.has(tm.id)) continue;
          const nextSet = new Set(activeTermIds);
          nextSet.delete(tm.id);
          const nextCols = getColsForActive(nextSet);
          const redFit = fitCoxPhModel(dataset, { ties, vceType: "oim", colSubset: nextCols, skipDiagnostics: true });

          const df = tm.colIndices.length;
          let stat;
          if (useLR) {
            stat = Math.max(0, 2 * (curFit.logLik - redFit.logLik));
          } else {
            const oldToNew = new Map(curFit.colIndices.map((c, idx) => [c, idx]));
            const idxs = tm.colIndices.map(c => oldToNew.get(c));
            const bSub = idxs.map(i => curFit.beta[i]);
            const vSub = idxs.map(r => idxs.map(c => curFit.vce[r][c]));
            stat = quadFormInverse(bSub, vSub).stat;
          }
          const pVal = Number.isFinite(stat) ? chiSquarePValue(stat, df) : 1;
          if (pVal > pRemove && (!worstDrop || pVal > worstDrop.p)) {
            worstDrop = { tm, stat, df, p: pVal, fit: redFit };
          }
        }
        if (worstDrop) {
          activeTermIds.delete(worstDrop.tm.id);
          curFit = worstDrop.fit;
          steps.push({
            step: steps.length,
            action: "Removed",
            term: worstDrop.tm.label,
            stat: worstDrop.stat,
            df: worstDrop.df,
            p: worstDrop.p,
            neg2LL: -2 * curFit.logLik
          });
        }
      }
    } else {
      // Backward elimination
      if (activeTermIds.size === 0) break;
      let worstDrop = null;
      for (const tm of candidateTerms) {
        if (!activeTermIds.has(tm.id)) continue;
        const nextSet = new Set(activeTermIds);
        nextSet.delete(tm.id);
        const nextCols = getColsForActive(nextSet);
        const redFit = fitCoxPhModel(dataset, { ties, vceType: "oim", colSubset: nextCols, skipDiagnostics: true });

        const df = tm.colIndices.length;
        let stat;
        if (useLR) {
          stat = Math.max(0, 2 * (curFit.logLik - redFit.logLik));
        } else {
          const oldToNew = new Map(curFit.colIndices.map((c, idx) => [c, idx]));
          const idxs = tm.colIndices.map(c => oldToNew.get(c));
          const bSub = idxs.map(i => curFit.beta[i]);
          const vSub = idxs.map(r => idxs.map(c => curFit.vce[r][c]));
          stat = quadFormInverse(bSub, vSub).stat;
        }
        const pVal = Number.isFinite(stat) ? chiSquarePValue(stat, df) : 1;
        if (pVal > pRemove && (!worstDrop || pVal > worstDrop.p)) {
          worstDrop = { tm, stat, df, p: pVal, fit: redFit };
        }
      }

      if (worstDrop) {
        activeTermIds.delete(worstDrop.tm.id);
        curFit = worstDrop.fit;
        changed = true;
        steps.push({
          step: steps.length,
          action: "Removed",
          term: worstDrop.tm.label,
          stat: worstDrop.stat,
          df: worstDrop.df,
          p: worstDrop.p,
          neg2LL: -2 * curFit.logLik
        });
      }
    }

    if (!changed) break;
  }

  // Final full fit with requested VCE and diagnostics on selected columns
  const finalCols = getColsForActive(activeTermIds);
  const finalFit = fitCoxPhModel(dataset, { ties, vceType, colSubset: finalCols, skipDiagnostics: false });

  return {
    method,
    steps,
    selectedTerms: candidateTerms.filter(t => activeTermIds.has(t.id)).map(t => t.label),
    removedTerms: candidateTerms.filter(t => !activeTermIds.has(t.id)).map(t => t.label),
    finalFit
  };
}
