/**
 * js/modules/regression/multinomialCore.js
 * Core Polytomous / Multinomial Logistic Regression Engine for SAT (Pure Vanilla JS, DOM-Free)
 *
 * Implements:
 * - Analytical Newton-Raphson with Block Expected Fisher Info (= -Observed Hessian) & LM damping
 * - Column-centered/scaled internal parameterization with exact back-transformation T
 * - 7 SPSS Contrast Schemes (Indicator, Deviation, Simple, Difference, Helmert, Repeated, Polynomial)
 * - Exact SPSS NOMREG 1-Block Stepwise Selection:
 *     Methods: forward_entry, backward_elimination, forward_stepwise, backward_stepwise
 *     Entry tests: lr, score (Rao Schur-complement)
 *     Removal tests: lr, wald
 *     Hierarchy: include_covariates (SINGLE), exclude_covariates (SFACTOR), containment, none
 * - Weighted MLE: Frequency Weight (fweight) vs Sampling Weight (pweight)
 * - Variance/SE Estimators: conventional, dispersion scaled (deviance/pearson/fixed), hc0, hc1, cluster
 *     Exact MLE finite-sample corrections: W/(W-1) for fweight robust, n/(n-1) for pweight robust, G/(G-1) for cluster
 * - Global LR / Score / Wald tests, Type III LR & Omnibus Wald tests (incl. Intercept)
 * - Multicollinearity Diagnostics (Fox & Monette GVIF, GVIF^(1/(2*df)), Tolerance)
 * - Average Marginal Effects (AME) & Marginal Effects at the Means (MEM) with exact analytical Delta-Method SE
 */

import {
  invertMatrix,
  solveLinear,
  transpose,
  matMul
} from "../../core/math/linalg.js";
import {
  chiSquarePValue,
  normalCDF,
  normalQuantile
} from "../../core/math/distributions.js";

/* =========================================================================
   1. CONSTANTS & CONTRAST SCHEMES (SPSS NOMREG / LOGISTIC PARITY)
   ========================================================================= */

export const CONTRAST_SCHEME_OPTIONS = [
  { value: "indicator_last", label: "Indicator (Last)" },
  { value: "indicator_first", label: "Indicator (First)" },
  { value: "deviation_last", label: "Deviation (Last)" },
  { value: "deviation_first", label: "Deviation (First)" },
  { value: "simple_last", label: "Simple (Last)" },
  { value: "simple_first", label: "Simple (First)" },
  { value: "difference", label: "Difference (Reverse Helmert)" },
  { value: "helmert", label: "Helmert" },
  { value: "repeated", label: "Repeated" },
  { value: "polynomial", label: "Polynomial" }
];

const POLY_SUFFIXES = [".L", ".Q", ".C"];

function isNumericStrict(val) {
  if (val === null || val === undefined) return false;
  if (typeof val === "number") return Number.isFinite(val);
  const s = String(val).trim();
  if (s === "") return false;
  const n = Number(s);
  return Number.isFinite(n);
}

function isMissingCell(val) {
  if (val === null || val === undefined) return true;
  if (typeof val === "number") return !Number.isFinite(val);
  return String(val).trim() === "";
}

function makeZeros(rows, cols) {
  return Array.from({ length: rows }, () => new Array(cols).fill(0));
}

function makeIdentity(n) {
  const out = makeZeros(n, n);
  for (let i = 0; i < n; i++) out[i][i] = 1;
  return out;
}

function cloneMat(A) {
  return A.map((row) => row.slice());
}

function symmetrizeMat(A) {
  const n = A.length;
  const out = makeZeros(n, n);
  for (let i = 0; i < n; i++) {
    out[i][i] = A[i][i];
    for (let j = i + 1; j < n; j++) {
      const avg = 0.5 * (A[i][j] + A[j][i]);
      out[i][j] = avg;
      out[j][i] = avg;
    }
  }
  return out;
}

function safeChi2P(stat, df) {
  if (!Number.isFinite(df) || df <= 0) return null;
  if (!Number.isFinite(stat)) return null;
  if (stat <= 0) return 1;
  try {
    const p = chiSquarePValue(stat, df);
    return Number.isFinite(p) ? Math.min(1, Math.max(0, p)) : null;
  } catch {
    return null;
  }
}

function safeTwoTailNormalP(z) {
  if (!Number.isFinite(z)) return null;
  try {
    const absZ = Math.abs(z);
    const p = 2 * (1 - normalCDF(absZ));
    return Number.isFinite(p) ? Math.min(1, Math.max(0, p)) : null;
  } catch {
    return null;
  }
}

function getZCrit(ciLevelPct = 95) {
  const level = Math.min(99.9, Math.max(50, Number(ciLevelPct) || 95));
  const alpha = 1 - level / 100;
  try {
    const z = normalQuantile(1 - alpha / 2);
    return Number.isFinite(z) && z > 0 ? z : 1.959963984540054;
  } catch {
    return 1.959963984540054;
  }
}

function safeInvert(A, ridgeFallback = false) {
  const n = A.length;
  if (n === 0) return [];
  try {
    const inv = invertMatrix(A);
    if (inv && inv.length === n && Number.isFinite(inv[0][0])) {
      return symmetrizeMat(inv);
    }
  } catch {
    // Fall through to optional ridge
  }
  if (!ridgeFallback) return null;
  const scales = [1e-10, 1e-8, 1e-6, 1e-4];
  for (let s = 0; s < scales.length; s++) {
    const lam = scales[s];
    const Ar = cloneMat(A);
    for (let i = 0; i < n; i++) {
      Ar[i][i] += lam * Math.max(1, Math.abs(Ar[i][i]));
    }
    try {
      const inv = invertMatrix(Ar);
      if (inv && inv.length === n && Number.isFinite(inv[0][0])) {
        return symmetrizeMat(inv);
      }
    } catch {
      // Keep escalating ridge
    }
  }
  return null;
}

function safeSolve(A, b) {
  const n = A.length;
  if (n === 0) return [];
  try {
    const sol = solveLinear(A, b);
    if (sol && sol.length === n && sol.every((v) => Number.isFinite(v))) {
      return sol;
    }
  } catch {
    // Return null so caller can apply LM damping
  }
  return null;
}

function logDeterminant(A) {
  // Gaussian elimination with partial pivoting (returns -Infinity if singular)
  const n = A.length;
  if (n === 0) return 0;
  const M = cloneMat(A);
  let logDet = 0;
  for (let k = 0; k < n; k++) {
    let pivotRow = k;
    let maxAbs = Math.abs(M[k][k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(M[i][k]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = i;
      }
    }
    if (maxAbs < 1e-15) return -Infinity;
    if (pivotRow !== k) {
      const tmp = M[k];
      M[k] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    logDet += Math.log(Math.abs(M[k][k]));
    const pivot = M[k][k];
    for (let i = k + 1; i < n; i++) {
      const factor = M[i][k] / pivot;
      for (let j = k + 1; j < n; j++) {
        M[i][j] -= factor * M[k][j];
      }
    }
  }
  return logDet;
}

function quadraticForm(vec, mat) {
  let sum = 0;
  const n = vec.length;
  for (let i = 0; i < n; i++) {
    let rowSum = 0;
    const mi = mat[i];
    for (let j = 0; j < n; j++) {
      rowSum += mi[j] * vec[j];
    }
    sum += vec[i] * rowSum;
  }
  return sum;
}

/**
 * Compute quadratic form v^T A^{-1} v with rank-safe handling of redundant blocks.
 * Uses eigenspace? No, for SPD/PSD blocks we use direct solve/invert with zero-variance drop.
 */
function waldQuadraticForm(vec, covBlock) {
  const n = vec.length;
  if (n === 0) return { stat: 0, df: 0 };

  // Drop indices with numerically zero variance
  const keep = [];
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(covBlock[i][i]) && covBlock[i][i] > 1e-15) {
      keep.push(i);
    }
  }
  if (keep.length === 0) return { stat: 0, df: 0 };

  const m = keep.length;
  const subV = keep.map((i) => vec[i]);
  const subC = keep.map((i) => keep.map((j) => covBlock[i][j]));

  const sol = safeSolve(subC, subV);
  if (sol) {
    let q = 0;
    for (let i = 0; i < m; i++) q += subV[i] * sol[i];
    if (Number.isFinite(q) && q >= -1e-9) {
      return { stat: Math.max(0, q), df: m };
    }
  }

  // Fallback: pivot-based rank pruning on normalized correlation matrix
  const invC = safeInvert(subC, true);
  if (!invC) return { stat: NaN, df: 0 };
  let q = quadraticForm(subV, invC);
  return { stat: Number.isFinite(q) ? Math.max(0, q) : NaN, df: m };
}

/**
 * Build SPSS contrast coding matrix C (L x (L-1)) for a factor with L levels.
 * Returns { matrix, colLabels, baseLevelIndex, isIndicator }.
 */
export function buildContrastMatrix(numLevels, scheme = "indicator_last", levelLabels = null) {
  const L = numLevels;
  const K = L - 1;
  const labels = levelLabels || Array.from({ length: L }, (_, i) => String(i + 1));
  const mat = makeZeros(L, K);
  const colLabels = [];
  let baseLevelIndex = L - 1;
  let isIndicator = false;

  if (L < 2) {
    return { matrix: mat, colLabels, baseLevelIndex: 0, isIndicator: false };
  }

  switch (scheme) {
    case "indicator_first": {
      isIndicator = true;
      baseLevelIndex = 0;
      for (let j = 0; j < K; j++) {
        const lvlIdx = j + 1;
        mat[lvlIdx][j] = 1;
        colLabels.push(`(${labels[lvlIdx]} vs ${labels[0]})`);
      }
      break;
    }
    case "indicator_last": {
      isIndicator = true;
      baseLevelIndex = L - 1;
      for (let j = 0; j < K; j++) {
        mat[j][j] = 1;
        colLabels.push(`(${labels[j]} vs ${labels[L - 1]})`);
      }
      break;
    }
    case "deviation_first": {
      baseLevelIndex = 0;
      for (let j = 0; j < K; j++) {
        const lvlIdx = j + 1;
        mat[0][j] = -1;
        mat[lvlIdx][j] = 1;
        colLabels.push(`(${labels[lvlIdx]} vs Mean)`);
      }
      break;
    }
    case "deviation_last": {
      baseLevelIndex = L - 1;
      for (let j = 0; j < K; j++) {
        mat[j][j] = 1;
        mat[L - 1][j] = -1;
        colLabels.push(`(${labels[j]} vs Mean)`);
      }
      break;
    }
    case "simple_first": {
      baseLevelIndex = 0;
      for (let j = 0; j < K; j++) {
        const lvlIdx = j + 1;
        for (let i = 0; i < L; i++) {
          mat[i][j] = i === lvlIdx ? 1 - 1 / L : -1 / L;
        }
        colLabels.push(`(${labels[lvlIdx]} vs ${labels[0]})`);
      }
      break;
    }
    case "simple_last": {
      baseLevelIndex = L - 1;
      for (let j = 0; j < K; j++) {
        for (let i = 0; i < L; i++) {
          mat[i][j] = i === j ? 1 - 1 / L : -1 / L;
        }
        colLabels.push(`(${labels[j]} vs ${labels[L - 1]})`);
      }
      break;
    }
    case "difference": {
      // Reverse Helmert: level k vs mean(0..k-1)
      baseLevelIndex = 0;
      for (let j = 0; j < K; j++) {
        const k = j + 1;
        for (let i = 0; i < L; i++) {
          if (i < k) mat[i][j] = -1 / (k + 1);
          else if (i === k) mat[i][j] = k / (k + 1);
          else mat[i][j] = 0;
        }
        colLabels.push(`(${labels[k]} vs prev)`);
      }
      break;
    }
    case "helmert": {
      // Level k vs mean(k+1..L-1)
      baseLevelIndex = L - 1;
      for (let j = 0; j < K; j++) {
        const m = L - 1 - j;
        for (let i = 0; i < L; i++) {
          if (i < j) mat[i][j] = 0;
          else if (i === j) mat[i][j] = m / (m + 1);
          else mat[i][j] = -1 / (m + 1);
        }
        colLabels.push(`(${labels[j]} vs later)`);
      }
      break;
    }
    case "repeated": {
      // Adjacent level k vs k+1
      baseLevelIndex = L - 1;
      for (let j = 0; j < K; j++) {
        for (let i = 0; i < L; i++) {
          mat[i][j] = i <= j ? (L - 1 - j) / L : -(j + 1) / L;
        }
        colLabels.push(`(${labels[j]} vs ${labels[j + 1]})`);
      }
      break;
    }
    case "polynomial": {
      baseLevelIndex = 0;
      const meanIdx = (L - 1) / 2;
      const cols = [];
      for (let d = 1; d <= K; d++) {
        const v = Array.from({ length: L }, (_, i) => Math.pow(i - meanIdx, d));
        // Subtract mean (orthogonal to constant)
        let vm = 0;
        for (let i = 0; i < L; i++) vm += v[i];
        vm /= L;
        for (let i = 0; i < L; i++) v[i] -= vm;
        // Orthogonalize against previous columns
        for (let p = 0; p < cols.length; p++) {
          let proj = 0;
          for (let i = 0; i < L; i++) proj += v[i] * cols[p][i];
          for (let i = 0; i < L; i++) v[i] -= proj * cols[p][i];
        }
        let norm2 = 0;
        for (let i = 0; i < L; i++) norm2 += v[i] * v[i];
        const norm = Math.sqrt(norm2) || 1;
        for (let i = 0; i < L; i++) v[i] /= norm;
        cols.push(v);
        const sfx = d <= 3 ? POLY_SUFFIXES[d - 1] : `^${d}`;
        colLabels.push(sfx);
      }
      for (let j = 0; j < K; j++) {
        for (let i = 0; i < L; i++) mat[i][j] = cols[j][i];
      }
      break;
    }
    default:
      return buildContrastMatrix(numLevels, "indicator_last", levelLabels);
  }

  return { matrix: mat, colLabels, baseLevelIndex, isIndicator };
}

/* =========================================================================
   2. TERM SPECIFICATION & HIERARCHY CONSTRAINTS (SPSS NOMREG)
   ========================================================================= */

export function canonicalTermKey(vars) {
  return vars.slice().sort((a, b) => a.localeCompare(b)).join("*");
}

export function parseTermKey(key) {
  if (!key || key === "(Intercept)") return [];
  return String(key)
    .split("*")
    .map((s) => s.trim())
    .filter(Boolean);
}

/**
 * Normalize term keys into structured term objects using factorSet/covariateSet.
 */
export function buildTermSpecs(termKeys, factorSet, covariateSet) {
  const seen = new Set();
  const specs = [];
  for (const rawKey of termKeys || []) {
    const vars = parseTermKey(rawKey);
    if (vars.length === 0) continue;
    // Allow repeated covariate (e.g., X*X) while sorting factors before covariates for clean display
    const sortedVars = vars.slice().sort((a, b) => {
      const aFac = factorSet.has(a) ? 0 : 1;
      const bFac = factorSet.has(b) ? 0 : 1;
      if (aFac !== bFac) return aFac - bFac;
      return a.localeCompare(b);
    });
    const key = sortedVars.join("*");
    if (seen.has(key)) continue;
    seen.add(key);

    const uniqueVars = Array.from(new Set(sortedVars));
    const factors = uniqueVars.filter((v) => factorSet.has(v));
    const covariates = sortedVars.filter((v) => covariateSet.has(v));
    const uniqueCovariates = Array.from(new Set(covariates));

    specs.push({
      key,
      vars: sortedVars,
      uniqueVars,
      factors,
      covariates,
      uniqueCovariates,
      order: sortedVars.length,
      isIntercept: false
    });
  }
  return specs;
}

export function buildFullFactorialTerms(factors) {
  const out = [];
  const n = factors.length;
  const limit = Math.min(n, 6); // Guard combinatorial explosion
  const total = 1 << limit;
  for (let mask = 1; mask < total; mask++) {
    const combo = [];
    for (let i = 0; i < limit; i++) {
      if (mask & (1 << i)) combo.push(factors[i]);
    }
    out.push(combo.join("*"));
  }
  return out.sort((a, b) => {
    const oa = parseTermKey(a).length;
    const ob = parseTermKey(b).length;
    return oa !== ob ? oa - ob : a.localeCompare(b);
  });
}

function multisetCounts(arr) {
  const map = new Map();
  for (const x of arr) map.set(x, (map.get(x) || 0) + 1);
  return map;
}

function isStrictSubMultiset(a, b) {
  if (a.length >= b.length) return false;
  const ca = multisetCounts(a);
  const cb = multisetCounts(b);
  for (const [k, v] of ca.entries()) {
    if ((cb.get(k) || 0) < v) return false;
  }
  return true;
}

function sameMultiset(a, b) {
  if (a.length !== b.length) return false;
  const ca = multisetCounts(a);
  const cb = multisetCounts(b);
  if (ca.size !== cb.size) return false;
  for (const [k, v] of ca.entries()) {
    if (cb.get(k) !== v) return false;
  }
  return true;
}

function isStrictSubset(a, b) {
  if (a.length >= b.length) return false;
  const setB = new Set(b);
  return a.every((x) => setB.has(x));
}

/**
 * Check whether term e1 is strictly contained inside e2 under SPSS NOMREG hierarchy rule:
 * - "include_covariates" (SINGLE): all vars (factors & covariates) obey strict subset hierarchy
 * - "exclude_covariates" (SFACTOR): factor-only terms obey hierarchy; covariate terms unconstrained
 * - "containment" (CONTAINMENT): identical covariate multisets & strict subset of factors
 * - "none": no constraints
 */
export function termContains(e1, e2, hierarchyMode = "include_covariates") {
  if (!e1 || !e2 || e1.key === e2.key) return false;
  switch (hierarchyMode) {
    case "none":
      return false;
    case "exclude_covariates":
      return (
        e1.covariates.length === 0 &&
        e2.covariates.length === 0 &&
        isStrictSubset(e1.factors, e2.factors)
      );
    case "containment":
      return (
        sameMultiset(e1.covariates, e2.covariates) &&
        isStrictSubset(e1.factors, e2.factors)
      );
    case "include_covariates":
    default:
      return isStrictSubMultiset(e1.vars, e2.vars);
  }
}

/* =========================================================================
   3. DATA PREPARATION, VALUE LABELS, WEIGHTS & CLUSTERS
   ========================================================================= */

function sortUniqueValues(rawValues, isNumeric, order = "ascending") {
  const uniqueMap = new Map();
  for (const v of rawValues) {
    const key = isNumeric ? String(Number(v)) : String(v).trim();
    if (!uniqueMap.has(key)) {
      uniqueMap.set(key, isNumeric ? Number(v) : String(v).trim());
    }
  }
  const items = Array.from(uniqueMap.entries()).map(([key, raw]) => ({ key, raw }));
  items.sort((a, b) => {
    const cmp = isNumeric
      ? a.raw - b.raw
      : String(a.raw).localeCompare(String(b.raw), undefined, { numeric: true });
    return order === "descending" ? -cmp : cmp;
  });
  return items;
}

/**
 * Prepare complete listwise dataset for Multinomial Regression.
 * Ensures Forced + Stepwise + Main/Factorial models compare on the exact same sample.
 */
export function prepareMultinomialDataset(dataContext, config = {}) {
  const warnings = [];
  const errors = [];

  const depVar = config.dependent || null;
  if (!depVar) {
    return { valid: false, errors: ["Please select a dependent variable."], warnings };
  }

  const factors = Array.from(new Set((config.factors || []).filter((v) => v && v !== depVar)));
  const covariates = Array.from(
    new Set((config.covariates || []).filter((v) => v && v !== depVar && !factors.includes(v)))
  );
  const weightVar = config.weightVar || null;
  const weightType = config.weightType === "pweight" ? "pweight" : "fweight";
  const clusterVar = config.clusterVar || null;
  const categoryOrder = config.categoryOrder === "descending" ? "descending" : "ascending";
  const refMode = config.refMode || "last";
  const refCustomValue = config.refCustomValue !== undefined ? String(config.refCustomValue) : null;

  if (factors.length === 0 && covariates.length === 0) {
    return {
      valid: false,
      errors: ["Please specify at least one factor or covariate predictor."],
      warnings
    };
  }

  const factorSet = new Set(factors);
  const covariateSet = new Set(covariates);

  // Pull raw columns
  const allNeeded = Array.from(
    new Set([depVar, ...factors, ...covariates, ...(weightVar ? [weightVar] : []), ...(clusterVar ? [clusterVar] : [])])
  );
  const colData = {};
  for (const v of allNeeded) {
    const col = dataContext.getColumn(v);
    if (!col) {
      return { valid: false, errors: [`Variable "${v}" was not found in the active dataset.`], warnings };
    }
    colData[v] = col;
  }

  const nTotalRows = colData[depVar].length;
  const usedIndices = [];
  let nExcludedMissing = 0;
  let nExcludedNonPositiveWeight = 0;
  let hasNonIntegerFWeight = false;

  const depRaw = [];
  const factorRaw = {};
  for (const f of factors) factorRaw[f] = [];
  const covarVals = {};
  for (const c of covariates) covarVals[c] = [];
  const weights = [];
  const clusterRaw = clusterVar ? [] : null;

  for (let i = 0; i < nTotalRows; i++) {
    let missing = false;
    if (isMissingCell(colData[depVar][i])) missing = true;
    if (!missing) {
      for (const f of factors) {
        if (isMissingCell(colData[f][i])) {
          missing = true;
          break;
        }
      }
    }
    if (!missing) {
      for (const c of covariates) {
        if (!isNumericStrict(colData[c][i])) {
          missing = true;
          break;
        }
      }
    }
    if (!missing && clusterVar && isMissingCell(colData[clusterVar][i])) {
      missing = true;
    }

    let w = 1;
    if (!missing && weightVar) {
      const wRaw = colData[weightVar][i];
      if (!isNumericStrict(wRaw)) {
        missing = true;
      } else {
        w = Number(wRaw);
        if (w <= 0) {
          nExcludedNonPositiveWeight++;
          continue;
        }
        if (weightType === "fweight" && Math.abs(w - Math.round(w)) > 1e-9) {
          hasNonIntegerFWeight = true;
        }
      }
    }

    if (missing) {
      nExcludedMissing++;
      continue;
    }

    usedIndices.push(i);
    depRaw.push(colData[depVar][i]);
    for (const f of factors) factorRaw[f].push(colData[f][i]);
    for (const c of covariates) covarVals[c].push(Number(colData[c][i]));
    weights.push(w);
    if (clusterVar) clusterRaw.push(String(colData[clusterVar][i]).trim());
  }

  const n = usedIndices.length;
  if (n < 3) {
    return {
      valid: false,
      errors: ["Insufficient valid cases after listwise deletion (minimum 3 required)."],
      warnings
    };
  }

  if (weightVar && weightType === "fweight" && hasNonIntegerFWeight) {
    warnings.push(
      "Non-integer frequency weights detected. Calculations proceed using exact fractional weights (SPSS WEIGHT BY behavior)."
    );
  }

  // Dependent categories
  const depIsNumeric = depRaw.every((v) => isNumericStrict(v));
  const depSorted = sortUniqueValues(depRaw, depIsNumeric, categoryOrder);
  const J = depSorted.length;

  if (J < 2) {
    return {
      valid: false,
      errors: [`Dependent variable "${depVar}" must contain at least 2 unique categories (found ${J}).`],
      warnings
    };
  }
  if (J === 2) {
    warnings.push(
      `Dependent variable "${depVar}" has only 2 categories. Results are mathematically equivalent to Binary Logistic Regression.`
    );
  }
  if (J > 15) {
    warnings.push(
      `Dependent variable "${depVar}" has ${J} categories. Estimation and diagnostics may take longer.`
    );
  }

  const depKeyToIdx = new Map();
  const categories = depSorted.map((item, idx) => {
    depKeyToIdx.set(item.key, idx);
    const label = dataContext.formatValueLabel(depVar, item.raw);
    return {
      index: idx,
      key: item.key,
      raw: item.raw,
      label: label !== undefined && label !== null && String(label) !== "" ? String(label) : item.key,
      count: 0,
      weightedCount: 0
    };
  });

  const yIdx = new Int32Array(n);
  let sumWeights = 0;
  for (let i = 0; i < n; i++) {
    const key = depIsNumeric ? String(Number(depRaw[i])) : String(depRaw[i]).trim();
    const cIdx = depKeyToIdx.get(key);
    yIdx[i] = cIdx;
    categories[cIdx].count += 1;
    categories[cIdx].weightedCount += weights[i];
    sumWeights += weights[i];
  }

  // Determine Reference Category Index
  let refIndex = J - 1;
  if (refMode === "first") {
    refIndex = 0;
  } else if (refMode === "most_frequent") {
    let maxW = -Infinity;
    for (let j = 0; j < J; j++) {
      if (categories[j].weightedCount > maxW) {
        maxW = categories[j].weightedCount;
        refIndex = j;
      }
    }
  } else if (refMode === "custom" && refCustomValue !== null) {
    const found = categories.findIndex(
      (c) => c.key === refCustomValue || c.label === refCustomValue
    );
    if (found >= 0) {
      refIndex = found;
    } else {
      warnings.push(
        `Custom reference category "${refCustomValue}" was not found among valid cases; defaulting to Last category ("${categories[J - 1].label}").`
      );
      refIndex = J - 1;
    }
  } else {
    refIndex = J - 1;
  }

  // Non-reference equations (keep sorted order)
  const nonRefIndices = [];
  for (let j = 0; j < J; j++) {
    if (j !== refIndex) nonRefIndices.push(j);
  }
  const M = nonRefIndices.length; // J - 1 equations

  // Factors encoding & contrasts
  const factorInfo = {};
  const factorIdx = {};
  const factorContrastMap =
    typeof config.factorContrasts === "string"
      ? {}
      : config.factorContrasts || {};
  const globalContrast =
    typeof config.factorContrasts === "string"
      ? config.factorContrasts
      : config.contrastScheme || "indicator_last";

  const activeFactors = [];
  for (const f of factors) {
    const isNum = factorRaw[f].every((v) => isNumericStrict(v));
    const sorted = sortUniqueValues(factorRaw[f], isNum, "ascending");
    const L = sorted.length;
    if (L < 2) {
      warnings.push(`Factor "${f}" has only 1 valid category and was dropped from modeling.`);
      factorSet.delete(f);
      continue;
    }
    const keyMap = new Map();
    const levels = sorted.map((item, idx) => {
      keyMap.set(item.key, idx);
      const label = dataContext.formatValueLabel(f, item.raw);
      return {
        index: idx,
        key: item.key,
        raw: item.raw,
        label: label !== undefined && label !== null && String(label) !== "" ? String(label) : item.key,
        count: 0,
        weightedCount: 0
      };
    });
    const idxArr = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const k = isNum ? String(Number(factorRaw[f][i])) : String(factorRaw[f][i]).trim();
      const li = keyMap.get(k);
      idxArr[i] = li;
      levels[li].count += 1;
      levels[li].weightedCount += weights[i];
    }
    const scheme = factorContrastMap[f] || globalContrast;
    const contrast = buildContrastMatrix(
      L,
      scheme,
      levels.map((lv) => lv.label)
    );
    factorInfo[f] = {
      name: f,
      isNumeric: isNum,
      levels,
      scheme,
      contrast,
      numLevels: L
    };
    factorIdx[f] = idxArr;
    activeFactors.push(f);
  }

  // Cluster encoding
  let clusterIds = null;
  let numClusters = 0;
  let clusterLabels = [];
  if (clusterVar) {
    const cMap = new Map();
    clusterIds = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const key = clusterRaw[i];
      if (!cMap.has(key)) {
        cMap.set(key, cMap.size);
        clusterLabels.push(key);
      }
      clusterIds[i] = cMap.get(key);
    }
    numClusters = cMap.size;
    if (numClusters < 2) {
      return {
        valid: false,
        errors: [`Cluster variable "${clusterVar}" must have at least 2 unique clusters (found ${numClusters}).`],
        warnings
      };
    }
    if (numClusters < 20) {
      warnings.push(
        `Only ${numClusters} clusters detected for "${clusterVar}". Cluster-robust standard errors may be downward-biased when G < 20.`
      );
    }
  }

  // Precompute weighted means and SDs for covariates
  const covarStats = {};
  for (const c of covariates) {
    const arr = covarVals[c];
    let mu = 0;
    for (let i = 0; i < n; i++) mu += weights[i] * arr[i];
    mu /= sumWeights;
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const d = arr[i] - mu;
      ss += weights[i] * d * d;
    }
    const sd = Math.sqrt(ss / sumWeights);
    if (sd < 1e-14) {
      warnings.push(`Covariate "${c}" is constant across valid cases and will be marked redundant.`);
    }
    covarStats[c] = { mean: mu, sd };
  }

  return {
    valid: true,
    errors,
    warnings,
    depVar,
    depIsNumeric,
    categories,
    J,
    M,
    refIndex,
    refCategory: categories[refIndex],
    nonRefIndices,
    nonRefCategories: nonRefIndices.map((idx) => categories[idx]),
    yIdx,
    factors: activeFactors,
    factorSet,
    factorInfo,
    factorIdx,
    covariates,
    covariateSet,
    covarVals,
    covarStats,
    weightVar,
    weightType,
    weights,
    sumWeights,
    n,
    nTotalRows,
    nExcludedMissing,
    nExcludedNonPositiveWeight,
    nEffective: weightType === "pweight" ? n : sumWeights,
    usedIndices,
    clusterVar,
    clusterIds,
    numClusters,
    clusterLabels
  };
}

/* =========================================================================
   4. DESIGN MATRIX BUILDER & WEIGHTED MGS2 QR RANK CHECK
   ========================================================================= */

/**
 * Column-pivoted-order Modified Gram-Schmidt (MGS2) rank detector on weighted columns.
 * Always checks columns in order (keeping Intercept first if provided).
 * Returns { keptIndices, droppedIndices, ranks }.
 */
export function detectCollinearColumns(X, weights, interceptIndex = -1, tol = 1e-9) {
  const n = X.length;
  const K = n > 0 ? X[0].length : 0;
  if (K === 0) return { keptIndices: [], droppedIndices: [] };

  const order = [];
  if (interceptIndex >= 0 && interceptIndex < K) order.push(interceptIndex);
  for (let j = 0; j < K; j++) {
    if (j !== interceptIndex) order.push(j);
  }

  const sqrtW = weights
    ? weights.map((w) => Math.sqrt(Math.max(0, w)))
    : new Array(n).fill(1);

  const qBasis = [];
  const keptIndices = [];
  const droppedIndices = [];

  for (const colIdx of order) {
    const v = new Array(n);
    let rawNorm2 = 0;
    for (let i = 0; i < n; i++) {
      const val = X[i][colIdx] * sqrtW[i];
      v[i] = val;
      rawNorm2 += val * val;
    }
    const rawNorm = Math.sqrt(rawNorm2);
    if (!Number.isFinite(rawNorm) || rawNorm < 1e-14) {
      droppedIndices.push(colIdx);
      continue;
    }

    // Two-pass Modified Gram-Schmidt (MGS2) for numerical orthogonality
    for (let pass = 0; pass < 2; pass++) {
      for (let b = 0; b < qBasis.length; b++) {
        const qb = qBasis[b];
        let dot = 0;
        for (let i = 0; i < n; i++) dot += v[i] * qb[i];
        for (let i = 0; i < n; i++) v[i] -= dot * qb[i];
      }
    }

    let resNorm2 = 0;
    for (let i = 0; i < n; i++) resNorm2 += v[i] * v[i];
    const resNorm = Math.sqrt(resNorm2);

    if (resNorm <= tol * rawNorm) {
      droppedIndices.push(colIdx);
    } else {
      for (let i = 0; i < n; i++) v[i] /= resNorm;
      qBasis.push(v);
      keptIndices.push(colIdx);
    }
  }

  keptIndices.sort((a, b) => a - b);
  droppedIndices.sort((a, b) => a - b);
  return { keptIndices, droppedIndices };
}

function buildFactorDescriptor(fInfo, useFullIndicator) {
  if (useFullIndicator) {
    const L = fInfo.numLevels;
    const mat = makeIdentity(L);
    const colLabels = fInfo.levels.map((lv) => `=${lv.label}`);
    return { matrix: mat, colLabels, isFullIndicator: true, fName: fInfo.name };
  }
  return {
    matrix: fInfo.contrast.matrix,
    colLabels: fInfo.contrast.colLabels,
    isFullIndicator: false,
    fName: fInfo.name
  };
}

function cartesianExpandTerm(termSpec, dataset, activeKeySet) {
  const descriptors = termSpec.factors.map((fName) => {
    const fInfo = dataset.factorInfo[fName];
    const schemeIsIndicator = fInfo.contrast.isIndicator;
    // Match SPSS NOMREG indicator expansion when lower-order term is omitted
    const needsFull =
      schemeIsIndicator &&
      termSpec.order > 1 &&
      !activeKeySet.has(fName) &&
      (termSpec.factors.length > 1 || termSpec.uniqueCovariates.some((cv) => !activeKeySet.has(cv)));
    // Wait: if factor A is omitted in A*B, check whether B is present; both omitted uses full
    const otherVarsInTerm = termSpec.uniqueVars.filter((v) => v !== fName);
    const anyLowerPresent = otherVarsInTerm.some((v) => activeKeySet.has(v));
    const useFull =
      schemeIsIndicator &&
      ((termSpec.order === 1 && false) ||
        (termSpec.order > 1 && !activeKeySet.has(fName) && (needsFull || !anyLowerPresent)));
    return buildFactorDescriptor(fInfo, useFull);
  });

  // For single covariate or interaction of covariates only
  if (descriptors.length === 0) {
    const label = termSpec.vars.join(" * ");
    return [
      {
        termKey: termSpec.key,
        paramLabel: label,
        factorParts: [],
        covarParts: termSpec.covariates.slice()
      }
    ];
  }

  // Cartesian product across factor descriptors
  let combos = [{ labelParts: [], factorParts: [] }];
  for (const desc of descriptors) {
    const next = [];
    for (const c of combos) {
      for (let colIdx = 0; colIdx < desc.colLabels.length; colIdx++) {
        next.push({
          labelParts: c.labelParts.concat([`${desc.fName}${desc.colLabels[colIdx]}`]),
          factorParts: c.factorParts.concat([
            {
              fName: desc.fName,
              matrix: desc.matrix,
              colIdx
            }
          ])
        });
      }
    }
    combos = next;
  }

  return combos.map((c) => {
    const covLabel = termSpec.covariates.length > 0 ? " * " + termSpec.covariates.join(" * ") : "";
    return {
      termKey: termSpec.key,
      paramLabel: c.labelParts.join(" * ") + covLabel,
      factorParts: c.factorParts,
      covarParts: termSpec.covariates.slice()
    };
  });
}

function evalColDescriptor(desc, rowIdx, dataset) {
  if (desc.isIntercept) return 1;
  let val = 1;
  for (let p = 0; p < desc.factorParts.length; p++) {
    const fp = desc.factorParts[p];
    const lv = dataset.factorIdx[fp.fName][rowIdx];
    val *= fp.matrix[lv][fp.colIdx];
  }
  for (let p = 0; p < desc.covarParts.length; p++) {
    val *= dataset.covarVals[desc.covarParts[p]][rowIdx];
  }
  return val;
}

/**
 * Assemble design matrix X, perform rank-revealing redundancy detection,
 * and build standardization transformation T_0 (beta_orig = T_0 * beta_std).
 */
export function buildDesignMatrixForTerms(dataset, activeTerms, options = {}) {
  const includeIntercept = options.includeIntercept !== false;
  const colTol = options.colTol || 1e-9;
  const n = dataset.n;

  const activeKeySet = new Set(activeTerms.map((t) => t.key));
  const rawColMeta = [];

  if (includeIntercept) {
    rawColMeta.push({
      termKey: "(Intercept)",
      paramLabel: "Intercept",
      isIntercept: true,
      factorParts: [],
      covarParts: []
    });
  }

  for (const term of activeTerms) {
    const cols = cartesianExpandTerm(term, dataset, activeKeySet);
    for (const c of cols) {
      rawColMeta.push({ ...c, isIntercept: false });
    }
  }

  const rawK = rawColMeta.length;
  const Xraw = makeZeros(n, rawK);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < rawK; k++) {
      Xraw[i][k] = evalColDescriptor(rawColMeta[k], i, dataset);
    }
  }

  const rawInterceptIdx = includeIntercept ? 0 : -1;
  const { keptIndices, droppedIndices } = detectCollinearColumns(
    Xraw,
    dataset.weights,
    rawInterceptIdx,
    colTol
  );

  const redundantColMeta = droppedIndices.map((idx) => ({
    ...rawColMeta[idx],
    redundant: true
  }));

  const colMeta = keptIndices.map((idx, newIdx) => ({
    ...rawColMeta[idx],
    colIndex: newIdx,
    redundant: false
  }));

  const K = colMeta.length;
  const interceptIndex = includeIntercept && keptIndices.includes(0) ? 0 : -1;

  const X = makeZeros(n, K);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < K; k++) {
      X[i][k] = Xraw[i][keptIndices[k]];
    }
  }

  // Group kept columns by termKey
  const termColRanges = {};
  for (let k = 0; k < K; k++) {
    const tk = colMeta[k].termKey;
    if (!termColRanges[tk]) termColRanges[tk] = [];
    termColRanges[tk].push(k);
  }

  // Standardization transform for solver stability:
  // If intercept exists: z = (x - mu) / s, else z = x / rms
  const mu = new Array(K).fill(0);
  const scale = new Array(K).fill(1);
  const W = dataset.sumWeights;

  for (let k = 0; k < K; k++) {
    if (k === interceptIndex) {
      mu[k] = 0;
      scale[k] = 1;
      continue;
    }
    if (interceptIndex >= 0) {
      let m = 0;
      for (let i = 0; i < n; i++) m += dataset.weights[i] * X[i][k];
      m /= W;
      let ss = 0;
      for (let i = 0; i < n; i++) {
        const d = X[i][k] - m;
        ss += dataset.weights[i] * d * d;
      }
      const sd = Math.sqrt(ss / W);
      mu[k] = m;
      scale[k] = sd > 1e-14 ? sd : 1;
    } else {
      let ss = 0;
      for (let i = 0; i < n; i++) ss += dataset.weights[i] * X[i][k] * X[i][k];
      const rms = Math.sqrt(ss / W);
      mu[k] = 0;
      scale[k] = rms > 1e-14 ? rms : 1;
    }
  }

  const Z = makeZeros(n, K);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < K; k++) {
      Z[i][k] = k === interceptIndex ? 1 : (X[i][k] - mu[k]) / scale[k];
    }
  }

  // Transformation matrix T0 (K x K) such that beta_orig = T0 * beta_std
  const T0 = makeZeros(K, K);
  for (let k = 0; k < K; k++) {
    if (k === interceptIndex) {
      T0[k][k] = 1;
    } else {
      T0[k][k] = 1 / scale[k];
      if (interceptIndex >= 0) {
        T0[interceptIndex][k] = -mu[k] / scale[k];
      }
    }
  }

  // Evaluates a single raw feature vector { factors: {fName: levelIdx}, covariates: {cName: numVal} }
  function evalSingleRow(rawRow) {
    const out = new Array(K);
    for (let k = 0; k < K; k++) {
      const desc = colMeta[k];
      if (desc.isIntercept) {
        out[k] = 1;
      } else {
        let val = 1;
        for (let p = 0; p < desc.factorParts.length; p++) {
          const fp = desc.factorParts[p];
          const lv = rawRow.factors[fp.fName];
          val *= fp.matrix[lv][fp.colIdx];
        }
        for (let p = 0; p < desc.covarParts.length; p++) {
          val *= rawRow.covariates[desc.covarParts[p]];
        }
        out[k] = val;
      }
    }
    return out;
  }

  // Evaluates a single raw feature row where some factors may be held at their weighted mean column vector
  function evalMeanRowWithOverride(overrideFactorName = null, overrideLevelIdx = null) {
    const out = new Array(K);
    for (let k = 0; k < K; k++) {
      const desc = colMeta[k];
      if (desc.isIntercept) {
        out[k] = 1;
      } else {
        // Compute factor product (overriding target factor if present)
        let factorVal = 1;
        for (let p = 0; p < desc.factorParts.length; p++) {
          const fp = desc.factorParts[p];
          if (overrideFactorName !== null && fp.fName === overrideFactorName) {
            factorVal *= fp.matrix[overrideLevelIdx][fp.colIdx];
          } else {
            // Weighted mean of this factor contrast column
            let fm = 0;
            for (let i = 0; i < n; i++) {
              fm += dataset.weights[i] * fp.matrix[dataset.factorIdx[fp.fName][i]][fp.colIdx];
            }
            factorVal *= fm / W;
          }
        }
        let covVal = 1;
        for (let p = 0; p < desc.covarParts.length; p++) {
          covVal *= dataset.covarStats[desc.covarParts[p]].mean;
        }
        out[k] = factorVal * covVal;
      }
    }
    return out;
  }

  return {
    X,
    Z,
    K,
    rawK,
    interceptIndex,
    includeIntercept,
    colMeta,
    redundantColMeta,
    termColRanges,
    activeTerms,
    mu,
    scale,
    T0,
    evalSingleRow,
    evalMeanRowWithOverride
  };
}

/* =========================================================================
   5. SOFTMAX, ANALYTICAL GRADIENT, BLOCK FISHER & NEWTON-LM SOLVER
   ========================================================================= */

function computeLikelihoodGradInfo(dataset, Z, K, betaStd, computeInfo = true) {
  const n = dataset.n;
  const J = dataset.J;
  const M = dataset.M;
  const P = M * K;
  const refIdx = dataset.refIndex;
  const nonRef = dataset.nonRefIndices;
  const yIdx = dataset.yIdx;
  const weights = dataset.weights;

  const probs = makeZeros(n, J);
  const grad = new Array(P).fill(0);
  const info = computeInfo ? makeZeros(P, P) : null;
  let ll = 0;

  const eta = new Array(M);
  const expTerms = new Array(M);
  const resid = new Array(M);

  for (let i = 0; i < n; i++) {
    const zi = Z[i];
    const wi = weights[i];
    const yi = yIdx[i];

    // Linear predictors + max shift for overflow-safe log-sum-exp
    let maxEta = 0; // Reference category eta = 0
    for (let m = 0; m < M; m++) {
      let s = 0;
      const offset = m * K;
      for (let k = 0; k < K; k++) {
        s += zi[k] * betaStd[offset + k];
      }
      eta[m] = s;
      if (s > maxEta) maxEta = s;
    }

    const expRef = Math.exp(-maxEta);
    let sumExp = expRef;
    for (let m = 0; m < M; m++) {
      const e = Math.exp(eta[m] - maxEta);
      expTerms[m] = e;
      sumExp += e;
    }

    probs[i][refIdx] = expRef / sumExp;
    let etaY = 0;
    for (let m = 0; m < M; m++) {
      const catIdx = nonRef[m];
      const pm = expTerms[m] / sumExp;
      probs[i][catIdx] = pm;
      const ym = yi === catIdx ? 1 : 0;
      if (ym === 1) etaY = eta[m];
      resid[m] = ym - pm;

      const wr = wi * resid[m];
      const offset = m * K;
      for (let k = 0; k < K; k++) {
        grad[offset + k] += wr * zi[k];
      }
    }

    ll += wi * (etaY - maxEta - Math.log(sumExp));

    if (computeInfo) {
      // Exploit symmetry: compute upper blocks (l >= m), mirror later
      for (let m = 0; m < M; m++) {
        const pm = probs[i][nonRef[m]];
        const mOff = m * K;
        for (let l = m; l < M; l++) {
          const pl = probs[i][nonRef[l]];
          const weightML = wi * (m === l ? pm * (1 - pm) : -pm * pl);
          const lOff = l * K;
          for (let k = 0; k < K; k++) {
            const wzk = weightML * zi[k];
            const row = info[mOff + k];
            const qStart = m === l ? k : 0;
            for (let q = qStart; q < K; q++) {
              row[lOff + q] += wzk * zi[q];
            }
          }
        }
      }
    }
  }

  if (computeInfo) {
    // Mirror upper triangle within diagonal blocks and across off-diagonal blocks
    for (let r = 0; r < P; r++) {
      for (let c = r + 1; c < P; c++) {
        info[c][r] = info[r][c];
      }
    }
  }

  return { ll, probs, grad, info };
}

function evalLogLikelihoodOnly(dataset, Z, K, betaStd) {
  const n = dataset.n;
  const M = dataset.M;
  const nonRef = dataset.nonRefIndices;
  const yIdx = dataset.yIdx;
  const weights = dataset.weights;
  let ll = 0;
  const eta = new Array(M);

  for (let i = 0; i < n; i++) {
    const zi = Z[i];
    const wi = weights[i];
    const yi = yIdx[i];
    let maxEta = 0;
    let etaY = 0;
    for (let m = 0; m < M; m++) {
      let s = 0;
      const offset = m * K;
      for (let k = 0; k < K; k++) s += zi[k] * betaStd[offset + k];
      eta[m] = s;
      if (s > maxEta) maxEta = s;
      if (yi === nonRef[m]) etaY = s;
    }
    let sumExp = Math.exp(-maxEta);
    for (let m = 0; m < M; m++) {
      sumExp += Math.exp(eta[m] - maxEta);
    }
    ll += wi * (etaY - maxEta - Math.log(sumExp));
  }
  return ll;
}

function transformBetaStdToOrig(betaStd, T0, M, K) {
  const out = new Array(M * K).fill(0);
  for (let m = 0; m < M; m++) {
    const off = m * K;
    for (let r = 0; r < K; r++) {
      let s = 0;
      const tr = T0[r];
      for (let c = 0; c < K; c++) s += tr[c] * betaStd[off + c];
      out[off + r] = s;
    }
  }
  return out;
}

function transformBlockCovStdToOrig(Vstd, T0, M, K) {
  const P = M * K;
  const out = makeZeros(P, P);
  const T0t = transpose(T0);
  for (let m = 0; m < M; m++) {
    for (let l = m; l < M; l++) {
      const sub = makeZeros(K, K);
      const mOff = m * K;
      const lOff = l * K;
      for (let r = 0; r < K; r++) {
        for (let c = 0; c < K; c++) {
          sub[r][c] = Vstd[mOff + r][lOff + c];
        }
      }
      const trans = matMul(matMul(T0, sub), T0t);
      for (let r = 0; r < K; r++) {
        for (let c = 0; c < K; c++) {
          out[mOff + r][lOff + c] = trans[r][c];
          if (m !== l) out[lOff + c][mOff + r] = trans[r][c];
        }
      }
    }
  }
  return symmetrizeMat(out);
}

/**
 * Closed-form Null (Intercept-Only or Zero-Parameter) Fit.
 */
export function fitNullModel(dataset, includeIntercept = true) {
  const n = dataset.n;
  const J = dataset.J;
  const W = dataset.sumWeights;
  const probs = makeZeros(n, J);
  const catProbs = new Array(J);
  let ll = 0;

  if (includeIntercept) {
    for (let j = 0; j < J; j++) {
      const p = dataset.categories[j].weightedCount / W;
      catProbs[j] = p;
      if (p > 0) ll += dataset.categories[j].weightedCount * Math.log(p);
    }
  } else {
    for (let j = 0; j < J; j++) catProbs[j] = 1 / J;
    ll = -W * Math.log(J);
  }

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < J; j++) probs[i][j] = catProbs[j];
  }

  const df = includeIntercept ? dataset.M : 0;
  const betaOrig = [];
  if (includeIntercept) {
    const pRef = Math.max(1e-15, catProbs[dataset.refIndex]);
    for (let m = 0; m < dataset.M; m++) {
      const pm = Math.max(1e-15, catProbs[dataset.nonRefIndices[m]]);
      betaOrig.push(Math.log(pm / pRef));
    }
  }

  return {
    betaOrig,
    ll,
    neg2LL: -2 * ll,
    probs,
    df,
    nParams: df,
    includeIntercept,
    converged: true
  };
}

/**
 * Fit Multinomial Logistic Regression using analytical Newton-Raphson + LM damping.
 */
export function fitMultinomialModel(dataset, design, options = {}) {
  const maxIter = Math.max(10, Number(options.maxIter) || 100);
  const tol = Number(options.tol) || 1e-10;
  const K = design.K;
  const M = dataset.M;
  const P = M * K;

  if (K === 0) {
    const nullFit = fitNullModel(dataset, false);
    return {
      ...nullFit,
      betaStd: [],
      grad: [],
      infoStd: [],
      covStdBase: [],
      iterations: 0,
      iterHistory: [{ iter: 0, neg2LL: nullFit.neg2LL, ll: nullFit.ll, maxStep: 0, maxGrad: 0, lambda: 0 }],
      separationWarning: false,
      singularityWarning: false,
      convergenceMessage: "Empty model (no parameters)."
    };
  }

  // Exact intercept initialization in standardized space
  const betaStd = new Array(P).fill(0);
  if (design.interceptIndex >= 0) {
    const pRef = Math.max(1e-12, dataset.categories[dataset.refIndex].weightedCount / dataset.sumWeights);
    for (let m = 0; m < M; m++) {
      const pm = Math.max(1e-12, dataset.categories[dataset.nonRefIndices[m]].weightedCount / dataset.sumWeights);
      betaStd[m * K + design.interceptIndex] = Math.log(pm / pRef);
    }
  }

  let lambda = 0;
  let converged = false;
  let iter = 0;
  let singularityWarning = false;
  const iterHistory = [];
  let state = computeLikelihoodGradInfo(dataset, design.Z, K, betaStd, true);
  let lastLambdaUsed = 0;

  iterHistory.push({
    iter: 0,
    neg2LL: -2 * state.ll,
    ll: state.ll,
    maxStep: null,
    maxGrad: state.grad.reduce((mx, v) => Math.max(mx, Math.abs(v)), 0),
    lambda: 0
  });

  while (iter < maxIter) {
    iter++;
    const maxGrad = state.grad.reduce((mx, v) => Math.max(mx, Math.abs(v)), 0);

    // Solve damped system (I + lambda * diag) * delta = g
    let delta = null;
    let tryLambda = lambda;
    for (let attempt = 0; attempt < 12; attempt++) {
      const A = cloneMat(state.info);
      if (tryLambda > 0) {
        for (let j = 0; j < P; j++) {
          A[j][j] += tryLambda * Math.max(1, A[j][j]);
        }
      }
      const sol = safeSolve(A, state.grad);
      if (sol) {
        // Check ascent direction: g^T delta > 0
        let dirDeriv = 0;
        for (let j = 0; j < P; j++) dirDeriv += state.grad[j] * sol[j];
        if (dirDeriv > -1e-12) {
          delta = sol;
          lastLambdaUsed = tryLambda;
          break;
        }
      }
      tryLambda = tryLambda === 0 ? 1e-6 : tryLambda * 10;
    }

    if (!delta) {
      singularityWarning = true;
      break;
    }

    // Limit extreme single step for stability
    let maxStepRaw = 0;
    for (let j = 0; j < P; j++) {
      if (Math.abs(delta[j]) > maxStepRaw) maxStepRaw = Math.abs(delta[j]);
    }
    const maxAllowedStep = 15;
    if (maxStepRaw > maxAllowedStep) {
      const s = maxAllowedStep / maxStepRaw;
      for (let j = 0; j < P; j++) delta[j] *= s;
    }

    // Backtracking line search (step-halving)
    let alpha = 1.0;
    let accepted = false;
    let candidateBeta = null;
    let candidateLL = -Infinity;
    const llFloor = state.ll - 1e-12 * Math.max(1, Math.abs(state.ll));

    for (let ls = 0; ls < 25; ls++) {
      const trial = new Array(P);
      for (let j = 0; j < P; j++) trial[j] = betaStd[j] + alpha * delta[j];
      const trialLL = evalLogLikelihoodOnly(dataset, design.Z, K, trial);
      if (Number.isFinite(trialLL) && trialLL >= llFloor) {
        candidateBeta = trial;
        candidateLL = trialLL;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }

    if (!accepted) {
      // Escalate damping once if pure Newton stalled
      if (lambda < 1e-2) {
        lambda = lambda === 0 ? 1e-5 : lambda * 10;
        iter--; // Retry iteration with damping
        continue;
      }
      // Check if gradient already sufficiently tiny (machine-precision plateau)
      if (maxGrad / Math.max(1, dataset.sumWeights) < 1e-7) {
        converged = true;
      }
      break;
    }

    const llChange = Math.abs(candidateLL - state.ll);
    const relLLChange = llChange / Math.max(1, Math.abs(state.ll));
    let maxStep = 0;
    for (let j = 0; j < P; j++) {
      const st = Math.abs(candidateBeta[j] - betaStd[j]);
      if (st > maxStep) maxStep = st;
      betaStd[j] = candidateBeta[j];
    }

    state = computeLikelihoodGradInfo(dataset, design.Z, K, betaStd, true);
    const nextMaxGrad = state.grad.reduce((mx, v) => Math.max(mx, Math.abs(v)), 0);

    iterHistory.push({
      iter,
      neg2LL: -2 * state.ll,
      ll: state.ll,
      maxStep,
      maxGrad: nextMaxGrad,
      lambda: lastLambdaUsed
    });

    // Relax damping smoothly on clean step
    lambda = alpha === 1.0 ? (tryLambda > 1e-9 ? tryLambda * 0.1 : 0) : tryLambda;

    // Convergence criterion (strict Newton-Raphson)
    if (
      (maxStep < tol && nextMaxGrad / Math.max(1, dataset.sumWeights) < 1e-7) ||
      (relLLChange < 1e-12 && maxStep < 1e-7) ||
      (nextMaxGrad / Math.max(1, dataset.sumWeights) < 1e-10 && maxStep < 1e-6)
    ) {
      converged = true;
      break;
    }
  }

  // Final covariance bread in standardized space
  let covStdBase = safeInvert(state.info, false);
  if (!covStdBase) {
    singularityWarning = true;
    covStdBase = safeInvert(state.info, true);
  }

  const betaOrig = transformBetaStdToOrig(betaStd, design.T0, M, K);

  // Detect complete / quasi-complete separation (Hauck-Donner / extreme standardized coefs & SEs)
  let maxAbsBetaStd = 0;
  let maxStdErrStd = 0;
  for (let j = 0; j < P; j++) {
    if (Math.abs(betaStd[j]) > maxAbsBetaStd) maxAbsBetaStd = Math.abs(betaStd[j]);
    if (covStdBase && covStdBase[j][j] >= 0) {
      const se = Math.sqrt(covStdBase[j][j]);
      if (se > maxStdErrStd) maxStdErrStd = se;
    }
  }

  let separationWarning = false;
  if (
    (maxAbsBetaStd > 18 && maxStdErrStd > 25) ||
    maxStdErrStd > 100 ||
    lastLambdaUsed > 1e-4
  ) {
    separationWarning = true;
  }

  // Check for near-perfect class probabilities across all rows
  if (!separationWarning) {
    let extremeCount = 0;
    for (let i = 0; i < dataset.n; i++) {
      const py = state.probs[i][dataset.yIdx[i]];
      if (py > 0.999999) extremeCount++;
    }
    if (extremeCount >= dataset.n - 1 && maxAbsBetaStd > 12) {
      separationWarning = true;
    }
  }

  let convergenceMessage = converged
    ? `Converged in ${iter} iteration(s).`
    : `Maximum iterations (${maxIter}) reached without full convergence.`;
  if (separationWarning) {
    convergenceMessage +=
      " Warning: Complete or quasi-complete separation suspected; parameter estimates and standard errors may be unstable.";
  } else if (singularityWarning) {
    convergenceMessage +=
      " Warning: Information matrix is near-singular; generalized ridge stabilization was applied.";
  }

  return {
    betaStd,
    betaOrig,
    ll: state.ll,
    neg2LL: -2 * state.ll,
    probs: state.probs,
    grad: state.grad,
    infoStd: state.info,
    covStdBase,
    df: P,
    nParams: P,
    iterations: iter,
    iterHistory,
    converged,
    separationWarning,
    singularityWarning,
    convergenceMessage
  };
}

/* =========================================================================
   6. OBSERVATION SCORES & VCE ENGINE (FWEIGHT / PWEIGHT / DISPERSION / CLUSTER)
   ========================================================================= */

/**
 * Compute observation-level score vectors u_i = (y_{i,-r} - p_{i,-r}) x x_i.
 * Returns array of length n, each an array of length P = M * K.
 * If weighted=true, multiplies each row by w_i (exact score contribution for SUEST IIA).
 */
export function computeObservationScores(dataset, design, fit, { useStandardized = false, multiplyWeight = true } = {}) {
  const n = dataset.n;
  const K = design.K;
  const M = dataset.M;
  const P = M * K;
  const Xmat = useStandardized ? design.Z : design.X;
  const nonRef = dataset.nonRefIndices;
  const yIdx = dataset.yIdx;
  const weights = dataset.weights;
  const probs = fit.probs;

  const scores = makeZeros(n, P);
  for (let i = 0; i < n; i++) {
    const xi = Xmat[i];
    const wi = multiplyWeight ? weights[i] : 1;
    const yi = yIdx[i];
    const pi = probs[i];
    const si = scores[i];
    for (let m = 0; m < M; m++) {
      const catIdx = nonRef[m];
      const wr = wi * ((yi === catIdx ? 1 : 0) - pi[catIdx]);
      const off = m * K;
      for (let k = 0; k < K; k++) {
        si[off + k] = wr * xi[k];
      }
    }
  }
  return scores;
}

function computeCovariatePatternTotals(dataset, probs) {
  // Compact Pearson & Deviance GoF helper exclusively for Dispersion Scale calculation
  const n = dataset.n;
  const J = dataset.J;
  const map = new Map();
  const yIdx = dataset.yIdx;
  const weights = dataset.weights;

  for (let i = 0; i < n; i++) {
    const parts = [];
    for (let f = 0; f < dataset.factors.length; f++) {
      parts.push(dataset.factorIdx[dataset.factors[f]][i]);
    }
    for (let c = 0; c < dataset.covariates.length; c++) {
      parts.push(dataset.covarVals[dataset.covariates[c]][i]);
    }
    const key = parts.join("|");
    let rec = map.get(key);
    if (!rec) {
      rec = { obs: new Array(J).fill(0), total: 0, probs: probs[i] };
      map.set(key, rec);
    }
    rec.obs[yIdx[i]] += weights[i];
    rec.total += weights[i];
  }

  let pearson = 0;
  let deviance = 0;
  for (const rec of map.values()) {
    for (let j = 0; j < J; j++) {
      const o = rec.obs[j];
      const e = rec.total * rec.probs[j];
      if (e > 0) {
        const diff = o - e;
        pearson += (diff * diff) / e;
      }
      if (o > 0 && e > 0) {
        deviance += 2 * o * Math.log(o / e);
      }
    }
  }
  return { nPatterns: map.size, pearson, deviance };
}

/**
 * Compute Variance-Covariance Matrix (original parameter scale) honoring:
 * - fweight vs pweight exact MLE sandwich formulas
 * - Cluster-robust SE with STATA MLE factor G / (G - 1)
 * - Dispersion scaling (none / deviance / pearson / fixed) on conventional unweighted/fweight models only
 */
export function computeMultinomialVce(dataset, design, fit, options = {}) {
  const K = design.K;
  const M = dataset.M;
  const P = M * K;
  const notes = [];

  if (P === 0 || !fit.covStdBase) {
    return {
      covOrig: makeZeros(P, P),
      covStd: makeZeros(P, P),
      effectiveVce: "conventional",
      dispersionScale: 1,
      dispersionIgnored: false,
      finiteSampleFactor: 1,
      vceLabel: "Conventional (Fisher Information)",
      notes
    };
  }

  const reqVce = options.vceType || "conventional";
  const dispMode = options.dispersionScale || "none";
  const dispFixed = Number(options.dispersionFixedValue) || 1;
  const hasCluster = Boolean(dataset.clusterIds && dataset.numClusters >= 2);
  const isPWeight = dataset.weightVar && dataset.weightType === "pweight";

  // Determine effective VCE
  let effectiveVce = reqVce;
  if (hasCluster) {
    effectiveVce = "cluster";
  } else if (reqVce === "cluster" && !hasCluster) {
    notes.push("Cluster-robust SE selected without a valid cluster variable; reverted to Conventional SE.");
    effectiveVce = isPWeight ? "hc1" : "conventional";
  } else if (isPWeight && effectiveVce === "conventional") {
    effectiveVce = "hc1";
    notes.push(
      "Sampling weights (pweight) automatically enable Robust Sandwich SE (HC1, factor n/(n-1)), matching STATA mlogit [pw=w]."
    );
  }

  let dispersionScale = 1;
  let dispersionIgnored = false;

  if (effectiveVce === "conventional") {
    if (dispMode !== "none") {
      if (dispMode === "fixed") {
        dispersionScale = dispFixed > 0 ? dispFixed : 1;
        if (dispFixed <= 0) notes.push("Fixed dispersion value must be > 0; defaulted to 1.");
      } else {
        const gof = computeCovariatePatternTotals(dataset, fit.probs);
        const dfGof = gof.nPatterns * (dataset.J - 1) - fit.nParams;
        if (dfGof <= 0) {
          dispersionScale = 1;
          notes.push(`Dispersion scale (${dispMode}) ignored because goodness-of-fit df <= 0.`);
        } else {
          const stat = dispMode === "deviance" ? gof.deviance : gof.pearson;
          dispersionScale = stat > 0 ? stat / dfGof : 1;
          notes.push(
            `Covariance matrix scaled by ${dispMode} dispersion factor (${dispersionScale.toFixed(4)}, df = ${dfGof}).`
          );
        }
      }
    }

    const covStd = makeZeros(P, P);
    for (let r = 0; r < P; r++) {
      for (let c = 0; c < P; c++) {
        covStd[r][c] = fit.covStdBase[r][c] * dispersionScale;
      }
    }
    const covOrig = transformBlockCovStdToOrig(covStd, design.T0, M, K);
    return {
      covOrig,
      covStd,
      effectiveVce: "conventional",
      dispersionScale,
      dispersionIgnored: false,
      finiteSampleFactor: dispersionScale,
      vceLabel:
        dispersionScale !== 1
          ? `Dispersion-Scaled (${dispMode}, φ = ${dispersionScale.toFixed(3)})`
          : "Conventional (Expected Fisher Information)",
      notes
    };
  }

  // Sandwich VCE (hc0, hc1, cluster)
  if (dispMode !== "none") {
    dispersionIgnored = true;
    notes.push(
      `Dispersion scale (${dispMode}) was ignored because sandwich VCE (${effectiveVce.toUpperCase()}) already accounts for overdispersion.`
    );
  }

  const bread = fit.covStdBase;
  const meat = makeZeros(P, P);
  const n = dataset.n;
  const nonRef = dataset.nonRefIndices;
  const yIdx = dataset.yIdx;
  const weights = dataset.weights;
  const probs = fit.probs;
  const Z = design.Z;
  let finiteSampleFactor = 1;
  let vceLabel = "";

  if (effectiveVce === "cluster") {
    const G = dataset.numClusters;
    const clusterIds = dataset.clusterIds;
    const clusterSums = makeZeros(G, P);

    for (let i = 0; i < n; i++) {
      const g = clusterIds[i];
      const cs = clusterSums[g];
      const wi = weights[i];
      const zi = Z[i];
      const yi = yIdx[i];
      const pi = probs[i];
      for (let m = 0; m < M; m++) {
        const catIdx = nonRef[m];
        const wr = wi * ((yi === catIdx ? 1 : 0) - pi[catIdx]);
        const off = m * K;
        for (let k = 0; k < K; k++) {
          cs[off + k] += wr * zi[k];
        }
      }
    }

    for (let g = 0; g < G; g++) {
      const cs = clusterSums[g];
      for (let r = 0; r < P; r++) {
        const sr = cs[r];
        if (sr === 0) continue;
        const mr = meat[r];
        for (let c = r; c < P; c++) {
          mr[c] += sr * cs[c];
        }
      }
    }
    finiteSampleFactor = G > 1 ? G / (G - 1) : 1;
    vceLabel = `Cluster-Robust (${dataset.clusterVar}, G = ${G}, factor = G/(G-1))`;
  } else {
    // HC0 or HC1: exact differentiation between fweight (sum w_i u_i u_i') and pweight (sum w_i^2 u_i u_i')
    const ui = new Array(P);
    for (let i = 0; i < n; i++) {
      const wi = weights[i];
      const zi = Z[i];
      const yi = yIdx[i];
      const pi = probs[i];
      const weightMult = isPWeight ? wi * wi : wi;
      for (let m = 0; m < M; m++) {
        const catIdx = nonRef[m];
        const resid = (yi === catIdx ? 1 : 0) - pi[catIdx];
        const off = m * K;
        for (let k = 0; k < K; k++) {
          ui[off + k] = resid * zi[k];
        }
      }
      for (let r = 0; r < P; r++) {
        const wr = weightMult * ui[r];
        if (wr === 0) continue;
        const mr = meat[r];
        for (let c = r; c < P; c++) {
          mr[c] += wr * ui[c];
        }
      }
    }

    if (effectiveVce === "hc1") {
      if (isPWeight) {
        finiteSampleFactor = n > 1 ? n / (n - 1) : 1;
        vceLabel = "Robust Sandwich HC1 (pweight, factor = n/(n-1))";
      } else {
        const W = dataset.sumWeights;
        finiteSampleFactor = W > 1 ? W / (W - 1) : 1;
        vceLabel = dataset.weightVar
          ? "Robust Sandwich HC1 (fweight, factor = W/(W-1))"
          : "Robust Sandwich HC1 (factor = n/(n-1))";
      }
    } else {
      finiteSampleFactor = 1;
      vceLabel = isPWeight
        ? "Robust Sandwich HC0 (Huber-White, pweight)"
        : "Robust Sandwich HC0 (Huber-White)";
    }
  }

  // Symmetrize meat & apply finite-sample correction
  for (let r = 0; r < P; r++) {
    meat[r][r] *= finiteSampleFactor;
    for (let c = r + 1; c < P; c++) {
      const val = meat[r][c] * finiteSampleFactor;
      meat[r][c] = val;
      meat[c][r] = val;
    }
  }

  const covStd = symmetrizeMat(matMul(matMul(bread, meat), bread));
  const covOrig = transformBlockCovStdToOrig(covStd, design.T0, M, K);

  return {
    covOrig,
    covStd,
    effectiveVce,
    dispersionScale: 1,
    dispersionIgnored,
    finiteSampleFactor,
    vceLabel,
    notes
  };
}

/* =========================================================================
   7. GLOBAL TESTS, PSEUDO R-SQUARE, AIC/BIC, LOG-LOSS
   ========================================================================= */

function computeRaoScoreTest(dataset, designNull, designCand, probsNull, infoNullInv = null) {
  // Exact Schur-complement Rao Score test for adding non-redundant cols of designCand to designNull
  const n = dataset.n;
  const M = dataset.M;
  const K0 = designNull.K;
  const K1 = designCand.K;
  const P0 = M * K0;
  const P1 = M * K1;
  const nonRef = dataset.nonRefIndices;
  const yIdx = dataset.yIdx;
  const weights = dataset.weights;

  if (K1 === 0) return { stat: 0, df: 0, p: null };

  // Orthogonalize candidate columns against null columns to isolate independent additions
  const combined = makeZeros(n, K0 + K1);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < K0; k++) combined[i][k] = designNull.Z[i][k];
    for (let k = 0; k < K1; k++) combined[i][K0 + k] = designCand.Z[i][k];
  }
  const { keptIndices } = detectCollinearColumns(combined, weights, designNull.interceptIndex, 1e-9);
  const indepCandIdx = keptIndices.filter((idx) => idx >= K0).map((idx) => idx - K0);
  if (indepCandIdx.length === 0) return { stat: 0, df: 0, p: null };

  const Qc = indepCandIdx.length;
  const Pc = M * Qc;
  const Uc = new Array(Pc).fill(0);
  const Icc = makeZeros(Pc, Pc);
  const Icm = makeZeros(Pc, P0);
  const Imm = infoNullInv ? null : makeZeros(P0, P0);

  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    const yi = yIdx[i];
    const pi = probsNull[i];
    const zm = designNull.Z[i];
    const zc = indepCandIdx.map((idx) => designCand.Z[i][idx]);

    for (let m = 0; m < M; m++) {
      const catIdx = nonRef[m];
      const wr = wi * ((yi === catIdx ? 1 : 0) - pi[catIdx]);
      const offC = m * Qc;
      for (let k = 0; k < Qc; k++) Uc[offC + k] += wr * zc[k];
    }

    for (let m = 0; m < M; m++) {
      const pm = pi[nonRef[m]];
      const mOffC = m * Qc;
      const mOff0 = m * K0;
      for (let l = m; l < M; l++) {
        const pl = pi[nonRef[l]];
        const wML = wi * (m === l ? pm * (1 - pm) : -pm * pl);
        const lOffC = l * Qc;
        const lOff0 = l * K0;

        for (let k = 0; k < Qc; k++) {
          const wzk = wML * zc[k];
          const rowC = Icc[mOffC + k];
          const qStart = m === l ? k : 0;
          for (let q = qStart; q < Qc; q++) rowC[lOffC + q] += wzk * zc[q];

          if (P0 > 0) {
            const rowM = Icm[mOffC + k];
            for (let q = 0; q < K0; q++) rowM[lOff0 + q] += wzk * zm[q];
            if (l !== m) {
              for (let k2 = 0; k2 < Qc; k2++) {
                const wzk2 = wML * zc[k2];
                for (let q = 0; q < K0; q++) Icm[lOffC + k2][mOff0 + q] += wzk2 * zm[q];
              }
            }
          }
        }

        if (Imm && P0 > 0) {
          for (let k = 0; k < K0; k++) {
            const wzk = wML * zm[k];
            const qStart = m === l ? k : 0;
            for (let q = qStart; q < K0; q++) Imm[mOff0 + k][lOff0 + q] += wzk * zm[q];
          }
        }
      }
    }
  }

  for (let r = 0; r < Pc; r++) {
    for (let c = r + 1; c < Pc; c++) Icc[c][r] = Icc[r][c];
  }

  let schur = Icc;
  if (P0 > 0) {
    let invImm = infoNullInv;
    if (!invImm) {
      for (let r = 0; r < P0; r++) {
        for (let c = r + 1; c < P0; c++) Imm[c][r] = Imm[r][c];
      }
      invImm = safeInvert(Imm, true);
    }
    if (invImm) {
      const IcmInv = matMul(Icm, invImm);
      const corr = matMul(IcmInv, transpose(Icm));
      schur = makeZeros(Pc, Pc);
      for (let r = 0; r < Pc; r++) {
        for (let c = 0; c < Pc; c++) schur[r][c] = Icc[r][c] - corr[r][c];
      }
      schur = symmetrizeMat(schur);
    }
  }

  const res = waldQuadraticForm(Uc, schur);
  return {
    stat: res.stat,
    df: res.df,
    p: safeChi2P(res.stat, res.df)
  };
}

export function computeMultinomialFitMetrics(fitFull, fitNull, dataset, designFull, vceFull) {
  const W = dataset.sumWeights;
  const nEff = dataset.nEffective;
  const P = fitFull.nParams;
  const P0 = fitNull.nParams;
  const dfMod = Math.max(0, P - P0);

  const llFull = fitFull.ll;
  const llNull = fitNull.ll;
  const chiLR = Math.max(0, 2 * (llFull - llNull));
  const pLR = safeChi2P(chiLR, dfMod);

  // Global Score Test (evaluated at null model)
  let scoreTest = { stat: null, df: dfMod, p: null };
  if (dfMod > 0) {
    const nullDesign = {
      Z: designFull.includeIntercept ? makeZeros(dataset.n, 1).map(() => [1]) : makeZeros(dataset.n, 0),
      K: designFull.includeIntercept ? 1 : 0,
      interceptIndex: designFull.includeIntercept ? 0 : -1
    };
    const slopeCols = [];
    for (let k = 0; k < designFull.K; k++) {
      if (k !== designFull.interceptIndex) slopeCols.push(k);
    }
    const candDesign = {
      Z: designFull.Z.map((row) => slopeCols.map((k) => row[k])),
      K: slopeCols.length
    };
    scoreTest = computeRaoScoreTest(dataset, nullDesign, candDesign, fitNull.probs, null);
  }

  // Global Wald Test on all slope parameters using active VCE
  const slopeParamIdx = [];
  for (let m = 0; m < dataset.M; m++) {
    const off = m * designFull.K;
    for (let k = 0; k < designFull.K; k++) {
      if (k !== designFull.interceptIndex) slopeParamIdx.push(off + k);
    }
  }
  const slopeBeta = slopeParamIdx.map((idx) => fitFull.betaOrig[idx]);
  const slopeCov = slopeParamIdx.map((r) => slopeParamIdx.map((c) => vceFull.covOrig[r][c]));
  const waldRes = waldQuadraticForm(slopeBeta, slopeCov);
  const waldTest = {
    stat: waldRes.stat,
    df: waldRes.df,
    p: safeChi2P(waldRes.stat, waldRes.df)
  };

  // Pseudo R-Square (scale-invariant via W)
  const coxSnell = Math.min(1, Math.max(0, 1 - Math.exp((2 * (llNull - llFull)) / W)));
  const r2Max = 1 - Math.exp((2 * llNull) / W);
  const nagelkerke = r2Max > 0 ? Math.min(1, Math.max(0, coxSnell / r2Max)) : 0;
  const mcFadden = llNull !== 0 ? 1 - llFull / llNull : 0;
  const mcFaddenAdj = llNull !== 0 ? 1 - (llFull - P) / llNull : 0;

  const aic = -2 * llFull + 2 * P;
  const aicc = nEff > P + 1 ? aic + (2 * P * (P + 1)) / (nEff - P - 1) : null;
  const bic = -2 * llFull + P * Math.log(Math.max(1, nEff));
  const logLoss = -llFull / W;

  return {
    llNull,
    llFull,
    neg2LLNull: -2 * llNull,
    neg2LLFull: -2 * llFull,
    lrTest: { stat: chiLR, df: dfMod, p: pLR },
    scoreTest,
    waldTest,
    pseudoR2: {
      coxSnell,
      nagelkerke,
      mcFadden,
      mcFaddenAdj
    },
    aic,
    aicc,
    bic,
    logLoss
  };
}

/* =========================================================================
   8. STEPWISE 1-BLOCK SELECTION (SPSS NOMREG PARITY)
   ========================================================================= */

function stateKey(terms) {
  return terms.map((t) => t.key).sort().join("||");
}

function getEligibleForEntry(currentTerms, allStepwiseTerms, hierarchyMode) {
  const currentSet = new Set(currentTerms.map((t) => t.key));
  const outsideStep = allStepwiseTerms.filter((t) => !currentSet.has(t.key));
  return outsideStep.filter((cand) => {
    // Every prerequisite in the stepwise pool must already be inside the model
    for (const other of outsideStep) {
      if (termContains(other, cand, hierarchyMode)) return false;
    }
    return true;
  });
}

function getEligibleForRemoval(currentTerms, forcedKeySet, hierarchyMode) {
  const steppedIn = currentTerms.filter((t) => !forcedKeySet.has(t.key));
  return steppedIn.filter((cand) => {
    // Cannot remove if any higher-order term currently in model depends on it
    for (const other of currentTerms) {
      if (termContains(cand, other, hierarchyMode)) return false;
    }
    return true;
  });
}

function evaluateEntryCandidate(dataset, currentDesign, currentFit, currentTerms, candTerm, entryTest, fitOptions) {
  if (entryTest === "score") {
    const activeKeys = new Set(currentTerms.concat([candTerm]).map((t) => t.key));
    const candMeta = cartesianExpandTerm(candTerm, dataset, activeKeys);
    const Zc = makeZeros(dataset.n, candMeta.length);
    for (let i = 0; i < dataset.n; i++) {
      for (let k = 0; k < candMeta.length; k++) {
        Zc[i][k] = evalColDescriptor(candMeta[k], i, dataset);
      }
    }
    const sc = computeRaoScoreTest(
      dataset,
      currentDesign,
      { Z: Zc, K: candMeta.length },
      currentFit.probs,
      currentFit.covStdBase
    );
    return { stat: sc.stat, df: sc.df, p: sc.p, testType: "Score", nextNeg2LL: null, nextDesign: null, nextFit: null };
  }

  // Likelihood Ratio (LR) exact refit
  const nextTerms = currentTerms.concat([candTerm]);
  const nextDesign = buildDesignMatrixForTerms(dataset, nextTerms, fitOptions);
  const nextFit = fitMultinomialModel(dataset, nextDesign, fitOptions);
  const dfDiff = Math.max(0, nextFit.nParams - currentFit.nParams);
  if (dfDiff === 0) {
    return { stat: 0, df: 0, p: 1, testType: "LR", nextNeg2LL: nextFit.neg2LL, nextDesign, nextFit };
  }
  const chi = Math.max(0, 2 * (nextFit.ll - currentFit.ll));
  return {
    stat: chi,
    df: dfDiff,
    p: safeChi2P(chi, dfDiff),
    testType: "LR",
    nextNeg2LL: nextFit.neg2LL,
    nextDesign,
    nextFit
  };
}

function evaluateRemovalCandidate(dataset, currentDesign, currentFit, currentTerms, candTerm, removalTest, vceOptions, fitOptions) {
  if (removalTest === "wald") {
    const cols = currentDesign.termColRanges[candTerm.key] || [];
    if (cols.length === 0) {
      return { stat: 0, df: 0, p: 1, testType: "Wald", nextDesign: null, nextFit: null };
    }
    const vce = computeMultinomialVce(dataset, currentDesign, currentFit, vceOptions);
    const paramIdx = [];
    for (let m = 0; m < dataset.M; m++) {
      const off = m * currentDesign.K;
      for (const k of cols) paramIdx.push(off + k);
    }
    const subB = paramIdx.map((idx) => currentFit.betaOrig[idx]);
    const subC = paramIdx.map((r) => paramIdx.map((c) => vce.covOrig[r][c]));
    const w = waldQuadraticForm(subB, subC);
    return {
      stat: w.stat,
      df: w.df,
      p: safeChi2P(w.stat, w.df),
      testType: "Wald",
      nextDesign: null,
      nextFit: null
    };
  }

  // Likelihood Ratio (LR) exact refit without candTerm
  const nextTerms = currentTerms.filter((t) => t.key !== candTerm.key);
  const nextDesign = buildDesignMatrixForTerms(dataset, nextTerms, fitOptions);
  const nextFit = fitMultinomialModel(dataset, nextDesign, fitOptions);
  const dfDiff = Math.max(0, currentFit.nParams - nextFit.nParams);
  if (dfDiff === 0) {
    return { stat: 0, df: 0, p: 1, testType: "LR", nextDesign, nextFit };
  }
  const chi = Math.max(0, 2 * (currentFit.ll - nextFit.ll));
  return {
    stat: chi,
    df: dfDiff,
    p: safeChi2P(chi, dfDiff),
    testType: "LR",
    nextDesign,
    nextFit
  };
}

export function runStepwiseSelection(dataset, forcedTerms, stepwiseTerms, options = {}, runtime = null) {
  const method = options.stepwiseMethod || "forward_entry";
  const entryTest = options.stepwiseEntryTest === "score" ? "score" : "lr";
  const removalTest = options.stepwiseRemovalTest === "wald" ? "wald" : "lr";
  const pin = Math.min(0.999, Math.max(1e-6, Number(options.stepwisePin) || 0.05));
  const pout = Math.min(0.9999, Math.max(1e-5, Number(options.stepwisePout) || 0.1));
  const minEffects = Math.max(0, Number(options.stepwiseMinEffects) || 0);
  const maxEffects =
    options.stepwiseMaxEffects !== null &&
    options.stepwiseMaxEffects !== undefined &&
    options.stepwiseMaxEffects !== ""
      ? Math.max(0, Number(options.stepwiseMaxEffects))
      : null;
  const hierarchyMode = options.hierarchyEnabled === false ? "none" : options.hierarchyMode || "include_covariates";

  const fitOptions = {
    includeIntercept: options.includeIntercept !== false,
    maxIter: options.maxIter || 100,
    tol: options.tol || 1e-10
  };
  const vceOptions = {
    vceType: options.vceType || "conventional",
    dispersionScale: options.dispersionScale || "none",
    dispersionFixedValue: options.dispersionFixedValue || 1
  };

  const forcedKeySet = new Set(forcedTerms.map((t) => t.key));
  const uniqueStepTerms = stepwiseTerms.filter((t) => !forcedKeySet.has(t.key));

  // Fast path: no stepwise terms
  if (uniqueStepTerms.length === 0) {
    const design = buildDesignMatrixForTerms(dataset, forcedTerms, fitOptions);
    const fit = fitMultinomialModel(dataset, design, fitOptions);
    return {
      selectedTerms: forcedTerms.slice(),
      stepHistory: [],
      finalDesign: design,
      finalFit: fit,
      stepwiseActive: false,
      notes: []
    };
  }

  const notes = [];
  if ((method === "forward_stepwise" || method === "backward_stepwise") && pin >= pout) {
    notes.push(
      `Stepwise criteria warning: Entry probability (${pin}) >= Removal probability (${pout}); cycle guard is active to prevent oscillation.`
    );
  }

  let currentTerms =
    method === "backward_elimination" || method === "backward_stepwise"
      ? forcedTerms.concat(uniqueStepTerms)
      : forcedTerms.slice();

  let currentDesign = buildDesignMatrixForTerms(dataset, currentTerms, fitOptions);
  let currentFit = fitMultinomialModel(dataset, currentDesign, fitOptions);

  const stepHistory = [
    {
      step: 0,
      action: "Initial Model",
      effect:
        method === "backward_elimination" || method === "backward_stepwise"
          ? "Forced + All Stepwise"
          : forcedTerms.length > 0
          ? "Forced Terms"
          : designInterceptLabel(fitOptions.includeIntercept),
      testType: "—",
      neg2LL: currentFit.neg2LL,
      chiSquare: null,
      df: currentFit.nParams,
      p: null
    }
  ];

  const visited = new Set([stateKey(currentTerms)]);
  const maxSteps = Math.max(40, uniqueStepTerms.length * 4);
  let stepCount = 0;

  const tryEnterBest = () => {
    const steppedCount = currentTerms.filter((t) => !forcedKeySet.has(t.key)).length;
    if (maxEffects !== null && steppedCount >= maxEffects) return false;

    const eligible = getEligibleForEntry(currentTerms, uniqueStepTerms, hierarchyMode);
    if (eligible.length === 0) return false;

    let best = null;
    for (const cand of eligible) {
      const ev = evaluateEntryCandidate(dataset, currentDesign, currentFit, currentTerms, cand, entryTest, fitOptions);
      if (ev.df <= 0 || ev.p === null) continue;
      if (ev.p < pin) {
        if (!best || ev.p < best.ev.p || (ev.p === best.ev.p && ev.stat > best.ev.stat)) {
          best = { cand, ev };
        }
      }
    }
    if (!best) return false;

    const nextTerms = currentTerms.concat([best.cand]);
    const key = stateKey(nextTerms);
    if (visited.has(key)) return false;

    let nextDesign = best.ev.nextDesign;
    let nextFit = best.ev.nextFit;
    if (!nextDesign || !nextFit) {
      nextDesign = buildDesignMatrixForTerms(dataset, nextTerms, fitOptions);
      nextFit = fitMultinomialModel(dataset, nextDesign, fitOptions);
    }

    currentTerms = nextTerms;
    currentDesign = nextDesign;
    currentFit = nextFit;
    visited.add(key);
    stepCount++;
    stepHistory.push({
      step: stepCount,
      action: "Entered",
      effect: best.cand.key,
      testType: best.ev.testType,
      neg2LL: currentFit.neg2LL,
      chiSquare: best.ev.stat,
      df: best.ev.df,
      p: best.ev.p
    });
    if (runtime?.reportProgress) {
      runtime.reportProgress(`Stepwise Step ${stepCount}: Entered ${best.cand.key}`);
    }
    return true;
  };

  const tryRemoveWorst = () => {
    const steppedCount = currentTerms.filter((t) => !forcedKeySet.has(t.key)).length;
    if (steppedCount <= minEffects) return false;

    const eligible = getEligibleForRemoval(currentTerms, forcedKeySet, hierarchyMode);
    if (eligible.length === 0) return false;

    let worst = null;
    for (const cand of eligible) {
      const ev = evaluateRemovalCandidate(
        dataset,
        currentDesign,
        currentFit,
        currentTerms,
        cand,
        removalTest,
        vceOptions,
        fitOptions
      );
      if (ev.p === null) continue;
      if (ev.p > pout) {
        if (!worst || ev.p > worst.ev.p || (ev.p === worst.ev.p && ev.stat < worst.ev.stat)) {
          worst = { cand, ev };
        }
      }
    }
    if (!worst) return false;

    const nextTerms = currentTerms.filter((t) => t.key !== worst.cand.key);
    const key = stateKey(nextTerms);
    if (visited.has(key)) return false;

    let nextDesign = worst.ev.nextDesign;
    let nextFit = worst.ev.nextFit;
    if (!nextDesign || !nextFit) {
      nextDesign = buildDesignMatrixForTerms(dataset, nextTerms, fitOptions);
      nextFit = fitMultinomialModel(dataset, nextDesign, fitOptions);
    }

    currentTerms = nextTerms;
    currentDesign = nextDesign;
    currentFit = nextFit;
    visited.add(key);
    stepCount++;
    stepHistory.push({
      step: stepCount,
      action: "Removed",
      effect: worst.cand.key,
      testType: worst.ev.testType,
      neg2LL: currentFit.neg2LL,
      chiSquare: worst.ev.stat,
      df: worst.ev.df,
      p: worst.ev.p
    });
    if (runtime?.reportProgress) {
      runtime.reportProgress(`Stepwise Step ${stepCount}: Removed ${worst.cand.key}`);
    }
    return true;
  };

  if (method === "forward_entry") {
    while (stepCount < maxSteps && tryEnterBest()) {
      // Continue entering
    }
  } else if (method === "backward_elimination") {
    while (stepCount < maxSteps && tryRemoveWorst()) {
      // Continue removing
    }
  } else if (method === "forward_stepwise") {
    while (stepCount < maxSteps) {
      const entered = tryEnterBest();
      if (!entered) break;
      while (stepCount < maxSteps && tryRemoveWorst()) {
        // Re-check backward removals after each entry
      }
    }
  } else if (method === "backward_stepwise") {
    while (stepCount < maxSteps) {
      const removed = tryRemoveWorst();
      if (!removed) break;
      while (stepCount < maxSteps && tryEnterBest()) {
        // Re-check forward entries after each removal
      }
    }
  }

  return {
    selectedTerms: currentTerms,
    stepHistory,
    finalDesign: currentDesign,
    finalFit: currentFit,
    stepwiseActive: true,
    method,
    entryTest,
    removalTest,
    pin,
    pout,
    hierarchyMode,
    notes
  };
}

function designInterceptLabel(includeIntercept) {
  return includeIntercept ? "Intercept Only" : "No Intercept";
}

/* =========================================================================
   9. TYPE III LIKELIHOOD RATIO & OMNIBUS WALD TESTS (INCL. INTERCEPT)
   ========================================================================= */

export function computeTypeIIITests(dataset, activeTerms, designFull, fitFull, vceFull, options = {}) {
  const fitOptions = {
    includeIntercept: designFull.includeIntercept,
    maxIter: options.maxIter || 100,
    tol: options.tol || 1e-10
  };
  const lrTests = [];
  const waldTests = [];

  // Intercept test (SPSS NOMREG always reports Intercept row when included)
  if (designFull.includeIntercept && designFull.interceptIndex >= 0) {
    const redDesign = buildDesignMatrixForTerms(dataset, activeTerms, {
      ...fitOptions,
      includeIntercept: false
    });
    const redFit = fitMultinomialModel(dataset, redDesign, {
      ...fitOptions,
      includeIntercept: false
    });
    const dfDiff = Math.max(0, fitFull.nParams - redFit.nParams);
    const chiLR = dfDiff === 0 ? 0 : Math.max(0, 2 * (fitFull.ll - redFit.ll));
    lrTests.push({
      effect: "Intercept",
      neg2LLReduced: dfDiff === 0 ? fitFull.neg2LL : redFit.neg2LL,
      chiSquare: chiLR,
      df: dfDiff,
      p: dfDiff === 0 ? null : safeChi2P(chiLR, dfDiff),
      equivalentModel: dfDiff === 0
    });

    const intIdx = [];
    for (let m = 0; m < dataset.M; m++) intIdx.push(m * designFull.K + designFull.interceptIndex);
    const intB = intIdx.map((idx) => fitFull.betaOrig[idx]);
    const intC = intIdx.map((r) => intIdx.map((c) => vceFull.covOrig[r][c]));
    const wInt = waldQuadraticForm(intB, intC);
    waldTests.push({
      effect: "Intercept",
      wald: wInt.stat,
      df: wInt.df,
      p: safeChi2P(wInt.stat, wInt.df)
    });
  }

  for (const term of activeTerms) {
    const redTerms = activeTerms.filter((t) => t.key !== term.key);
    const redDesign = buildDesignMatrixForTerms(dataset, redTerms, fitOptions);
    const redFit = fitMultinomialModel(dataset, redDesign, fitOptions);
    const dfDiff = Math.max(0, fitFull.nParams - redFit.nParams);
    const chiLR = dfDiff === 0 ? 0 : Math.max(0, 2 * (fitFull.ll - redFit.ll));

    lrTests.push({
      effect: term.key,
      neg2LLReduced: dfDiff === 0 ? fitFull.neg2LL : redFit.neg2LL,
      chiSquare: chiLR,
      df: dfDiff,
      p: dfDiff === 0 ? null : safeChi2P(chiLR, dfDiff),
      equivalentModel: dfDiff === 0
    });

    const cols = designFull.termColRanges[term.key] || [];
    const paramIdx = [];
    for (let m = 0; m < dataset.M; m++) {
      const off = m * designFull.K;
      for (const k of cols) paramIdx.push(off + k);
    }
    const subB = paramIdx.map((idx) => fitFull.betaOrig[idx]);
    const subC = paramIdx.map((r) => paramIdx.map((c) => vceFull.covOrig[r][c]));
    const w = waldQuadraticForm(subB, subC);
    waldTests.push({
      effect: term.key,
      wald: w.stat,
      df: w.df,
      p: safeChi2P(w.stat, w.df)
    });
  }

  return { lrTests, waldTests };
}

/* =========================================================================
   10. MULTICOLLINEARITY DIAGNOSTICS (FOX & MONETTE GVIF & TOLERANCE)
   ========================================================================= */

export function computeMultinomialVif(dataset, design) {
  const slopeIdx = [];
  for (let k = 0; k < design.K; k++) {
    if (k !== design.interceptIndex) slopeIdx.push(k);
  }
  const q = slopeIdx.length;
  if (q === 0) return [];
  if (q === 1) {
    const tk = design.colMeta[slopeIdx[0]].termKey;
    return [
      {
        term: tk,
        gvif: 1,
        df: 1,
        gvifAdj: 1,
        tolerance: 1
      }
    ];
  }

  const n = dataset.n;
  const W = dataset.sumWeights;
  const weights = dataset.weights;

  // Weighted correlation matrix of slope design columns
  const means = new Array(q).fill(0);
  for (let j = 0; j < q; j++) {
    const col = slopeIdx[j];
    let s = 0;
    for (let i = 0; i < n; i++) s += weights[i] * design.X[i][col];
    means[j] = s / W;
  }
  const sds = new Array(q).fill(0);
  for (let j = 0; j < q; j++) {
    const col = slopeIdx[j];
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const d = design.X[i][col] - means[j];
      ss += weights[i] * d * d;
    }
    sds[j] = Math.sqrt(ss / W);
  }

  const R = makeZeros(q, q);
  for (let a = 0; a < q; a++) {
    R[a][a] = 1;
    const ca = slopeIdx[a];
    for (let b = a + 1; b < q; b++) {
      const cb = slopeIdx[b];
      if (sds[a] < 1e-14 || sds[b] < 1e-14) {
        R[a][b] = 0;
        R[b][a] = 0;
        continue;
      }
      let cov = 0;
      for (let i = 0; i < n; i++) {
        cov += weights[i] * (design.X[i][ca] - means[a]) * (design.X[i][cb] - means[b]);
      }
      const r = cov / (W * sds[a] * sds[b]);
      R[a][b] = r;
      R[b][a] = r;
    }
  }

  const Rinv = safeInvert(R, false);
  const logDetR = logDeterminant(R);
  const results = [];

  // Map term -> local indices inside slopeIdx
  const termLocalMap = new Map();
  for (let j = 0; j < q; j++) {
    const tk = design.colMeta[slopeIdx[j]].termKey;
    if (!termLocalMap.has(tk)) termLocalMap.set(tk, []);
    termLocalMap.get(tk).push(j);
  }

  for (const [termKey, idxs] of termLocalMap.entries()) {
    const dfT = idxs.length;
    let gvif = NaN;
    if (Rinv) {
      // Exact identity: GVIF = det(R_tt) * det((R^{-1})_tt)
      const Rtt = idxs.map((r) => idxs.map((c) => R[r][c]));
      const Invtt = idxs.map((r) => idxs.map((c) => Rinv[r][c]));
      const ld1 = logDeterminant(Rtt);
      const ld2 = logDeterminant(Invtt);
      if (Number.isFinite(ld1) && Number.isFinite(ld2)) {
        gvif = Math.max(1, Math.exp(ld1 + ld2));
      }
    } else if (Number.isFinite(logDetR)) {
      const idxSet = new Set(idxs);
      const rest = [];
      for (let j = 0; j < q; j++) if (!idxSet.has(j)) rest.push(j);
      const Rtt = idxs.map((r) => idxs.map((c) => R[r][c]));
      const Rrr = rest.map((r) => rest.map((c) => R[r][c]));
      const ld = logDeterminant(Rtt) + logDeterminant(Rrr) - logDetR;
      if (Number.isFinite(ld)) gvif = Math.max(1, Math.exp(ld));
    }

    const gvifAdj = Number.isFinite(gvif) ? Math.pow(gvif, 1 / (2 * dfT)) : null;
    const tolVal = Number.isFinite(gvif) && gvif > 0 ? 1 / gvif : null;
    results.push({
      term: termKey,
      gvif: Number.isFinite(gvif) ? gvif : null,
      df: dfT,
      gvifAdj,
      tolerance: tolVal
    });
  }

  return results;
}

/* =========================================================================
   11. MARGINAL EFFECTS (AME & MEM) + PREDICTED PROBS AT MEANS (DELTA METHOD)
   ========================================================================= */

function softmaxProbsFromRow(xRow, betaOrig, M, K, J, refIdx, nonRef) {
  const eta = new Array(M);
  let maxEta = 0;
  for (let m = 0; m < M; m++) {
    let s = 0;
    const off = m * K;
    for (let k = 0; k < K; k++) s += xRow[k] * betaOrig[off + k];
    eta[m] = s;
    if (s > maxEta) maxEta = s;
  }
  const expRef = Math.exp(-maxEta);
  let sumExp = expRef;
  const expM = new Array(M);
  for (let m = 0; m < M; m++) {
    const e = Math.exp(eta[m] - maxEta);
    expM[m] = e;
    sumExp += e;
  }
  const probs = new Array(J);
  probs[refIdx] = expRef / sumExp;
  for (let m = 0; m < M; m++) probs[nonRef[m]] = expM[m] / sumExp;
  return probs;
}

function evalCovariateDerivativeCol(desc, covName, rowFactorVals, rowCovVals) {
  // Partial derivative of design column desc with respect to covariate covName
  const count = desc.covarParts.filter((c) => c === covName).length;
  if (count === 0) return 0;
  let val = count;
  for (let p = 0; p < desc.factorParts.length; p++) {
    const fp = desc.factorParts[p];
    val *= rowFactorVals[p];
  }
  let usedOnce = false;
  for (let p = 0; p < desc.covarParts.length; p++) {
    const cName = desc.covarParts[p];
    if (cName === covName && !usedOnce) {
      usedOnce = true;
      continue;
    }
    val *= rowCovVals[cName];
  }
  return val;
}

function buildCovariateDerivVec(design, covName, rowIdx, dataset, useMeans = false) {
  const K = design.K;
  const dVec = new Array(K).fill(0);
  const covMap = useMeans ? null : dataset.covarVals;

  for (let k = 0; k < K; k++) {
    const desc = design.colMeta[k];
    if (desc.isIntercept || desc.covarParts.length === 0) continue;
    const count = desc.covarParts.filter((c) => c === covName).length;
    if (count === 0) continue;

    let factorVal = 1;
    for (let p = 0; p < desc.factorParts.length; p++) {
      const fp = desc.factorParts[p];
      if (useMeans) {
        let fm = 0;
        for (let i = 0; i < dataset.n; i++) {
          fm += dataset.weights[i] * fp.matrix[dataset.factorIdx[fp.fName][i]][fp.colIdx];
        }
        factorVal *= fm / dataset.sumWeights;
      } else {
        factorVal *= fp.matrix[dataset.factorIdx[fp.fName][rowIdx]][fp.colIdx];
      }
    }

    let covProd = count;
    let skipped = false;
    for (let p = 0; p < desc.covarParts.length; p++) {
      const cName = desc.covarParts[p];
      if (cName === covName && !skipped) {
        skipped = true;
        continue;
      }
      covProd *= useMeans ? dataset.covarStats[cName].mean : covMap[cName][rowIdx];
    }
    dVec[k] = factorVal * covProd;
  }
  return dVec;
}

function computeSinglePointCovME(xRow, dVec, betaOrig, J, M, K, refIdx, nonRef) {
  const p = softmaxProbsFromRow(xRow, betaOrig, M, K, J, refIdx, nonRef);
  const theta = new Array(J).fill(0);
  let thetaBar = 0;

  for (let m = 0; m < M; m++) {
    let s = 0;
    const off = m * K;
    for (let k = 0; k < K; k++) s += betaOrig[off + k] * dVec[k];
    const catIdx = nonRef[m];
    theta[catIdx] = s;
    thetaBar += p[catIdx] * s;
  }

  const me = new Array(J);
  const jac = makeZeros(J, M * K); // Exact analytical derivative d(ME_j)/d(beta_{mk})

  for (let j = 0; j < J; j++) {
    const pj = p[j];
    const diffJ = theta[j] - thetaBar;
    me[j] = pj * diffJ;

    for (let m = 0; m < M; m++) {
      const catM = nonRef[m];
      const pm = p[catM];
      const qjm = pj * ((j === catM ? 1 : 0) - pm);
      const diffM = theta[catM] - thetaBar;
      const off = m * K;
      for (let k = 0; k < K; k++) {
        jac[j][off + k] = qjm * (diffJ * xRow[k] + dVec[k]) - pj * pm * diffM * xRow[k];
      }
    }
  }
  return { me, jac, p };
}

function summarizeME(meVec, jacMat, covOrig, categories, variableLabel, typeLabel, ciLevel = 95) {
  const zCrit = getZCrit(ciLevel);
  const rows = [];
  for (let j = 0; j < categories.length; j++) {
    const est = meVec[j];
    const v = quadraticForm(jacMat[j], covOrig);
    const se = Number.isFinite(v) && v >= 0 ? Math.sqrt(v) : null;
    const z = se && se > 0 ? est / se : null;
    const p = safeTwoTailNormalP(z);
    rows.push({
      variable: variableLabel,
      effectType: typeLabel,
      category: categories[j].label,
      categoryKey: categories[j].key,
      estimate: est,
      se,
      z,
      p,
      ciLower: se !== null ? est - zCrit * se : null,
      ciUpper: se !== null ? est + zCrit * se : null
    });
  }
  return rows;
}

export function computeMarginalEffects(dataset, activeTerms, design, fit, vce, options = {}) {
  const ciLevel = Number(options.ciLevel) || 95;
  const includeAme = options.includeAme !== false;
  const includeMem = Boolean(options.includeMem);

  const n = dataset.n;
  const W = dataset.sumWeights;
  const J = dataset.J;
  const M = dataset.M;
  const K = design.K;
  const P = M * K;
  const refIdx = dataset.refIndex;
  const nonRef = dataset.nonRefIndices;

  // Determine variables appearing in active model
  const activeCovars = Array.from(
    new Set(activeTerms.flatMap((t) => t.uniqueCovariates))
  );
  const activeFactors = Array.from(
    new Set(activeTerms.flatMap((t) => t.factors))
  );

  const ameRows = [];
  const memRows = [];
  const predAtMeans = [];

  if (K === 0 || (!includeAme && !includeMem)) {
    return { ame: ameRows, mem: memRows, predAtMeans };
  }

  // Build mean row once for MEM & Predicted Probabilities at Means
  const xMean = design.evalMeanRowWithOverride(null, null);
  if (includeMem) {
    const pMean = softmaxProbsFromRow(xMean, fit.betaOrig, M, K, J, refIdx, nonRef);
    const zCrit = getZCrit(ciLevel);
    for (let j = 0; j < J; j++) {
      const jacP = new Array(P).fill(0);
      for (let m = 0; m < M; m++) {
        const catM = nonRef[m];
        const qjm = pMean[j] * ((j === catM ? 1 : 0) - pMean[catM]);
        const off = m * K;
        for (let k = 0; k < K; k++) jacP[off + k] = qjm * xMean[k];
      }
      const vP = quadraticForm(jacP, vce.covOrig);
      const seP = Number.isFinite(vP) && vP >= 0 ? Math.sqrt(vP) : null;
      predAtMeans.push({
        category: dataset.categories[j].label,
        probability: pMean[j],
        se: seP,
        ciLower: seP !== null ? Math.max(0, pMean[j] - zCrit * seP) : null,
        ciUpper: seP !== null ? Math.min(1, pMean[j] + zCrit * seP) : null
      });
    }
  }

  // 1. Continuous Covariates (dy/dx)
  for (const covName of activeCovars) {
    if (includeAme) {
      const meSum = new Array(J).fill(0);
      const jacSum = makeZeros(J, P);
      for (let i = 0; i < n; i++) {
        const wi = dataset.weights[i];
        const dVec = buildCovariateDerivVec(design, covName, i, dataset, false);
        const { me, jac } = computeSinglePointCovME(
          design.X[i],
          dVec,
          fit.betaOrig,
          J,
          M,
          K,
          refIdx,
          nonRef
        );
        for (let j = 0; j < J; j++) {
          meSum[j] += wi * me[j];
          const js = jacSum[j];
          const jc = jac[j];
          for (let pIdx = 0; pIdx < P; pIdx++) js[pIdx] += wi * jc[pIdx];
        }
      }
      for (let j = 0; j < J; j++) {
        meSum[j] /= W;
        for (let pIdx = 0; pIdx < P; pIdx++) jacSum[j][pIdx] /= W;
      }
      ameRows.push(...summarizeME(meSum, jacSum, vce.covOrig, dataset.categories, covName, "dy/dx", ciLevel));
    }

    if (includeMem) {
      const dVecMean = buildCovariateDerivVec(design, covName, 0, dataset, true);
      const { me, jac } = computeSinglePointCovME(
        xMean,
        dVecMean,
        fit.betaOrig,
        J,
        M,
        K,
        refIdx,
        nonRef
      );
      memRows.push(...summarizeME(me, jac, vce.covOrig, dataset.categories, covName, "dy/dx", ciLevel));
    }
  }

  // 2. Categorical Factors (Discrete first-difference vs base level)
  for (const fName of activeFactors) {
    const fInfo = dataset.factorInfo[fName];
    const baseIdx = fInfo.contrast.baseLevelIndex;
    const baseLabel = fInfo.levels[baseIdx].label;

    for (let lvIdx = 0; lvIdx < fInfo.numLevels; lvIdx++) {
      if (lvIdx === baseIdx) continue;
      const lvLabel = fInfo.levels[lvIdx].label;
      const varLabel = `${fName} (${lvLabel} vs ${baseLabel})`;

      if (includeAme) {
        const meSum = new Array(J).fill(0);
        const jacSum = makeZeros(J, P);
        for (let i = 0; i < n; i++) {
          const wi = dataset.weights[i];
          const rawF = {};
          for (const fn of dataset.factors) rawF[fn] = dataset.factorIdx[fn][i];
          const rawC = {};
          for (const cn of dataset.covariates) rawC[cn] = dataset.covarVals[cn][i];

          rawF[fName] = lvIdx;
          const xL = design.evalSingleRow({ factors: rawF, covariates: rawC });
          rawF[fName] = baseIdx;
          const xB = design.evalSingleRow({ factors: rawF, covariates: rawC });

          const pL = softmaxProbsFromRow(xL, fit.betaOrig, M, K, J, refIdx, nonRef);
          const pB = softmaxProbsFromRow(xB, fit.betaOrig, M, K, J, refIdx, nonRef);

          for (let j = 0; j < J; j++) {
            meSum[j] += wi * (pL[j] - pB[j]);
            const js = jacSum[j];
            for (let m = 0; m < M; m++) {
              const catM = nonRef[m];
              const qL = pL[j] * ((j === catM ? 1 : 0) - pL[catM]);
              const qB = pB[j] * ((j === catM ? 1 : 0) - pB[catM]);
              const off = m * K;
              for (let k = 0; k < K; k++) {
                js[off + k] += wi * (qL * xL[k] - qB * xB[k]);
              }
            }
          }
        }
        for (let j = 0; j < J; j++) {
          meSum[j] /= W;
          for (let pIdx = 0; pIdx < P; pIdx++) jacSum[j][pIdx] /= W;
        }
        ameRows.push(...summarizeME(meSum, jacSum, vce.covOrig, dataset.categories, varLabel, "Discrete", ciLevel));
      }

      if (includeMem) {
        const xL = design.evalMeanRowWithOverride(fName, lvIdx);
        const xB = design.evalMeanRowWithOverride(fName, baseIdx);
        const pL = softmaxProbsFromRow(xL, fit.betaOrig, M, K, J, refIdx, nonRef);
        const pB = softmaxProbsFromRow(xB, fit.betaOrig, M, K, J, refIdx, nonRef);
        const me = new Array(J);
        const jac = makeZeros(J, P);
        for (let j = 0; j < J; j++) {
          me[j] = pL[j] - pB[j];
          for (let m = 0; m < M; m++) {
            const catM = nonRef[m];
            const qL = pL[j] * ((j === catM ? 1 : 0) - pL[catM]);
            const qB = pB[j] * ((j === catM ? 1 : 0) - pB[catM]);
            const off = m * K;
            for (let k = 0; k < K; k++) jac[j][off + k] = qL * xL[k] - qB * xB[k];
          }
        }
        memRows.push(...summarizeME(me, jac, vce.covOrig, dataset.categories, varLabel, "Discrete", ciLevel));
      }
    }
  }

  return { ame: ameRows, mem: memRows, predAtMeans };
}

/* =========================================================================
   12. PARAMETER TABLE BUILDER & PREDICTION HELPER
   ========================================================================= */

export function buildParameterEstimates(dataset, design, fit, vce, ciLevel = 95) {
  const zCrit = getZCrit(ciLevel);
  const K = design.K;
  const M = dataset.M;
  const rows = [];

  for (let m = 0; m < M; m++) {
    const cat = dataset.nonRefCategories[m];
    const off = m * K;
    for (let k = 0; k < K; k++) {
      const pIdx = off + k;
      const b = fit.betaOrig[pIdx];
      const v = vce.covOrig[pIdx][pIdx];
      const se = Number.isFinite(v) && v >= 0 ? Math.sqrt(v) : null;
      const z = se && se > 0 ? b / se : null;
      const wald = z !== null ? z * z : null;
      const p = safeTwoTailNormalP(z);
      const ciLowerB = se !== null ? b - zCrit * se : null;
      const ciUpperB = se !== null ? b + zCrit * se : null;

      // Guard exp overflow
      const safeExp = (x) => (Number.isFinite(x) ? (x > 700 ? Infinity : x < -700 ? 0 : Math.exp(x)) : null);

      rows.push({
        equationIndex: m,
        category: cat.label,
        categoryKey: cat.key,
        term: design.colMeta[k].termKey,
        parameter: design.colMeta[k].paramLabel,
        b,
        se,
        wald,
        z,
        df: 1,
        p,
        expB: safeExp(b),
        ciLowerB,
        ciUpperB,
        ciLowerExpB: safeExp(ciLowerB),
        ciUpperExpB: safeExp(ciUpperB),
        redundant: false
      });
    }

    // Include redundant parameters explicitly as SPSS NOMREG prints 0b
    for (const red of design.redundantColMeta) {
      rows.push({
        equationIndex: m,
        category: cat.label,
        categoryKey: cat.key,
        term: red.termKey,
        parameter: red.paramLabel,
        b: 0,
        se: null,
        wald: null,
        z: null,
        df: 0,
        p: null,
        expB: null,
        ciLowerB: null,
        ciUpperB: null,
        ciLowerExpB: null,
        ciUpperExpB: null,
        redundant: true
      });
    }
  }

  return rows;
}

export function predictMultinomialProbs(dataset, design, betaOrig, rawRows) {
  const M = dataset.M;
  const K = design.K;
  const J = dataset.J;
  const refIdx = dataset.refIndex;
  const nonRef = dataset.nonRefIndices;
  return rawRows.map((raw) => {
    const xRow = design.evalSingleRow(raw);
    return softmaxProbsFromRow(xRow, betaOrig, M, K, J, refIdx, nonRef);
  });
}

/* =========================================================================
   13. HIGH-LEVEL ORCHESTRATOR FOR STAGE 2 & STAGE 3
   ========================================================================= */

export function runMultinomialCore(dataContext, config = {}, runtime = null) {
  if (runtime?.reportProgress) runtime.reportProgress("Preparing multinomial dataset...");
  const dataset = prepareMultinomialDataset(dataContext, config);
  if (!dataset.valid) {
    return { valid: false, errors: dataset.errors, warnings: dataset.warnings };
  }

  const modelMode = config.modelMode || "main_effects";
  let forcedKeys = [];
  let stepwiseKeys = [];

  if (modelMode === "full_factorial") {
    forcedKeys = [
      ...buildFullFactorialTerms(dataset.factors),
      ...dataset.covariates
    ];
  } else if (modelMode === "custom_stepwise") {
    forcedKeys = config.forcedTerms || [];
    stepwiseKeys = config.stepwiseTerms || [];
  } else {
    // Main effects default (SPSS NOMREG)
    forcedKeys = [...dataset.factors, ...dataset.covariates];
    if (Array.isArray(config.interactions) && config.interactions.length > 0) {
      forcedKeys.push(...config.interactions);
    }
  }

  const forcedTerms = buildTermSpecs(forcedKeys, dataset.factorSet, dataset.covariateSet);
  const stepwiseTerms = buildTermSpecs(stepwiseKeys, dataset.factorSet, dataset.covariateSet);

  if (forcedTerms.length === 0 && stepwiseTerms.length === 0) {
    return {
      valid: false,
      errors: ["No valid model terms were specified for estimation."],
      warnings: dataset.warnings
    };
  }

  const includeIntercept = config.includeIntercept !== false;
  const ciLevel = Number(config.ciLevel) || 95;

  if (runtime?.reportProgress) {
    runtime.reportProgress(
      stepwiseTerms.length > 0 ? "Running stepwise model selection..." : "Fitting multinomial logistic model..."
    );
  }

  const stepwiseResult = runStepwiseSelection(
    dataset,
    forcedTerms,
    stepwiseTerms,
    {
      includeIntercept,
      maxIter: config.maxIter || 100,
      tol: config.tol || 1e-10,
      stepwiseMethod: config.stepwiseMethod || "forward_entry",
      stepwiseEntryTest: config.stepwiseEntryTest || "lr",
      stepwiseRemovalTest: config.stepwiseRemovalTest || "lr",
      stepwisePin: config.stepwisePin ?? 0.05,
      stepwisePout: config.stepwisePout ?? 0.1,
      stepwiseMinEffects: config.stepwiseMinEffects ?? 0,
      stepwiseMaxEffects: config.stepwiseMaxEffects ?? null,
      hierarchyEnabled: config.hierarchyEnabled !== false,
      hierarchyMode: config.hierarchyMode || "include_covariates",
      vceType: config.vceType || "conventional",
      dispersionScale: config.dispersionScale || "none",
      dispersionFixedValue: config.dispersionFixedValue ?? 1
    },
    runtime
  );

  const activeTerms = stepwiseResult.selectedTerms;
  const designFull = stepwiseResult.finalDesign;
  const fitFull = stepwiseResult.finalFit;
  const fitNull = fitNullModel(dataset, includeIntercept);

  if (runtime?.reportProgress) runtime.reportProgress("Computing covariance matrix & fit statistics...");
  const vceFull = computeMultinomialVce(dataset, designFull, fitFull, {
    vceType: config.vceType || "conventional",
    dispersionScale: config.dispersionScale || "none",
    dispersionFixedValue: config.dispersionFixedValue ?? 1
  });

  const fitMetrics = computeMultinomialFitMetrics(fitFull, fitNull, dataset, designFull, vceFull);
  const parameters = buildParameterEstimates(dataset, designFull, fitFull, vceFull, ciLevel);

  const warnings = [
    ...dataset.warnings,
    ...stepwiseResult.notes,
    ...vceFull.notes
  ];
  if (!fitFull.converged || fitFull.separationWarning || fitFull.singularityWarning) {
    warnings.push(fitFull.convergenceMessage);
  }
  if (designFull.redundantColMeta.length > 0) {
    warnings.push(
      `${designFull.redundantColMeta.length} collinear/redundant parameter(s) were automatically aliased to zero (df adjusted).`
    );
  }

  let typeIII = { lrTests: [], waldTests: [] };
  if (config.includeLrt !== false || config.includeOmnibusWald) {
    if (runtime?.reportProgress) runtime.reportProgress("Computing Type III Likelihood Ratio & Wald tests...");
    typeIII = computeTypeIIITests(dataset, activeTerms, designFull, fitFull, vceFull, {
      maxIter: config.maxIter || 100,
      tol: config.tol || 1e-10
    });
  }

  let vif = [];
  if (config.includeVif) {
    vif = computeMultinomialVif(dataset, designFull);
  }

  let marginalEffects = { ame: [], mem: [], predAtMeans: [] };
  if (config.includeAme || config.includeMem) {
    if (runtime?.reportProgress) runtime.reportProgress("Computing marginal effects (Delta-Method SE)...");
    marginalEffects = computeMarginalEffects(dataset, activeTerms, designFull, fitFull, vceFull, {
      ciLevel,
      includeAme: Boolean(config.includeAme),
      includeMem: Boolean(config.includeMem)
    });
  }

  return {
    valid: true,
    errors: [],
    warnings,
    dataset,
    activeTerms,
    designFull,
    fitFull,
    fitNull,
    vceFull,
    fitMetrics,
    parameters,
    typeIII,
    vif,
    marginalEffects,
    stepwise: stepwiseResult
  };
}
