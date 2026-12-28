/**
 * js/modules/regression/tobitCore.js
 * -----------------------------------------------------------------------------
 * Shared Math & Econometric Core for:
 *  1. High-Precision Normal Tail & Mills Ratio Utilities (reusable for Survival AFT & Panel)
 *  2. Unified Design Matrix Builder (7 SPSS Contrasts, Full-Level Non-Hierarchical Interactions,
 *     Covariate Transforms: none / log10 / ln, Rank-Revealing Collinearity Guard)
 *  3. Censored Normal (Tobit) MLE (Left / Right / Two-Limit, Olsen 1978 + Analytic Hessian Polish)
 *  4. Truncated Normal MLE (STATA truncreg / EViews Truncated parity)
 *  5. Binary Probit & Logit Case-Level MLE (Rank-Revealing IRLS + Separation Guard)
 *  6. Unified VCE (OIM, EIM, HC0, HC1, Cluster + fweight/pweight), Type III LR, GVIF,
 *     McDonald-Moffitt AME & MEM (Delta-Method SE), and OLS Benchmark
 *
 * Strictly Vanilla JS ES6+ Module (100% client-side, js-worker compatible).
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
  normalPDF,
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

const LOG_SQRT_2PI = 0.5 * Math.log(2 * Math.PI);
const LN10 = Math.LN10;

/* ============================================================================
 * 1. HIGH-PRECISION TAIL-SAFE NORMAL & MILLS RATIO UTILITIES
 * ============================================================================ */

/**
 * Continued fraction for reciprocal Mills ratio:
 * R(x) = (1 - Phi(x)) / phi(x) = Phi(-x) / phi(-x) for x > 0.
 * Returns { cf, invCf, zPlusLambda } where:
 *   cf = 1 / R(x) = lambda(-x) = x + 1/(x + 2/(x + ...))
 *   zPlusLambda = -x + lambda(-x) = 1/(x + 2/(x + 3/(x + ...))) (cancellation-free)
 */
function continuedFractionMills(x) {
  let tail = x;
  for (let m = 45; m >= 2; m--) {
    tail = x + m / tail;
  }
  const zPlusLambda = 1.0 / tail;
  const cf = x + zPlusLambda;
  return { cf, invCf: 1.0 / cf, zPlusLambda };
}

/**
 * Tail-safe log(Phi(z)) accurate to ~15 digits across (-1e4, +1e4).
 */
export function logNormalCDF(z) {
  if (!Number.isFinite(z)) return z < 0 ? -Infinity : 0;
  if (z >= 8.5) return 0;
  if (z >= -5.0) {
    const p = normalCDF(z);
    return p > 0 ? Math.log(p) : -0.5 * z * z - LOG_SQRT_2PI;
  }
  const x = -z;
  const { cf } = continuedFractionMills(x);
  return -LOG_SQRT_2PI - 0.5 * x * x - Math.log(cf);
}

/**
 * Tail-safe log(1 - Phi(z)) = log(Phi(-z)).
 */
export function logNormalSF(z) {
  return logNormalCDF(-z);
}

/**
 * Tail-safe Inverse Mills Ratio lambda(z) = phi(z) / Phi(z)
 * and its negative derivative delta(z) = -lambda'(z) = lambda(z) * (z + lambda(z)) in (0, 1).
 */
export function invMillsStats(z) {
  if (!Number.isFinite(z)) {
    return z > 0
      ? { lambda: 0, delta: 0, zPlusLambda: z }
      : { lambda: Infinity, delta: 1, zPlusLambda: 0 };
  }
  if (z > 37) {
    return { lambda: 0, delta: 0, zPlusLambda: z };
  }
  if (z >= -5.0) {
    const p = normalCDF(z);
    const d = normalPDF(z);
    if (p <= 0) {
      const { cf, zPlusLambda } = continuedFractionMills(-z);
      return { lambda: cf, delta: Math.min(1, Math.max(0, cf * zPlusLambda)), zPlusLambda };
    }
    const lam = d / p;
    const zpl = z + lam;
    const del = Math.min(1, Math.max(0, lam * zpl));
    return { lambda: lam, delta: del, zPlusLambda: zpl };
  }
  const { cf, zPlusLambda } = continuedFractionMills(-z);
  const del = Math.min(1, Math.max(0, cf * zPlusLambda));
  return { lambda: cf, delta: del, zPlusLambda };
}

export function invMillsRatio(z) {
  return invMillsStats(z).lambda;
}

/**
 * Upper Inverse Mills Ratio lambda_U(z) = phi(z) / (1 - Phi(z)) = lambda(-z).
 */
export function upperInvMillsStats(z) {
  const s = invMillsStats(-z);
  return {
    lambdaU: s.lambda,
    deltaU: s.delta,
    lambdaMinusZ: s.zPlusLambda
  };
}

export function upperInvMillsRatio(z) {
  return invMillsStats(-z).lambda;
}

/**
 * Tail-safe truncated standard normal moments for Z ~ N(0, 1) | zL < Z < zU.
 * Supports one-sided (zL = -Inf or zU = +Inf) and two-sided intervals without underflow.
 */
export function truncatedNormalMoments(zL, zU) {
  const hasL = Number.isFinite(zL);
  const hasU = Number.isFinite(zU);
  if (!hasL && !hasU) {
    return { p0: 1, logP0: 0, m1: 0, m2: 1, m3: 0, m4: 3, variance: 1 };
  }
  if (hasL && !hasU) {
    // Z > zL => -Z < -zL
    const { lambdaU, deltaU } = upperInvMillsStats(zL);
    const logP0 = logNormalSF(zL);
    const p0 = Math.exp(logP0);
    const m1 = lambdaU;
    const m2 = 1 + zL * lambdaU;
    const m3 = (zL * zL + 2) * lambdaU;
    const m4 = 3 + (zL * zL * zL + 3 * zL) * lambdaU;
    const variance = Math.max(1e-12, 1 - deltaU);
    return { p0, logP0, m1, m2, m3, m4, variance };
  }
  if (!hasL && hasU) {
    // Z < zU
    const { lambda, delta } = invMillsStats(zU);
    const logP0 = logNormalCDF(zU);
    const p0 = Math.exp(logP0);
    const m1 = -lambda;
    const m2 = 1 - zU * lambda;
    const m3 = -(zU * zU + 2) * lambda;
    const m4 = 3 - (zU * zU * zU + 3 * zU) * lambda;
    const variance = Math.max(1e-12, 1 - delta);
    return { p0, logP0, m1, m2, m3, m4, variance };
  }

  // Two-sided: zL < Z < zU
  if (zU <= zL + 1e-12) {
    const mid = 0.5 * (zL + zU);
    const eps = Math.max(1e-12, zU - zL);
    const logP0 = -LOG_SQRT_2PI - 0.5 * mid * mid + Math.log(eps);
    const v = (eps * eps) / 12;
    return {
      p0: Math.exp(logP0),
      logP0,
      m1: mid,
      m2: mid * mid + v,
      m3: mid * mid * mid + 3 * mid * v,
      m4: Math.pow(mid, 4) + 6 * mid * mid * v,
      variance: Math.max(1e-12, v)
    };
  }

  // Compute P0 = Phi(zU) - Phi(zL) safely in log-space if deep in tails
  let p0;
  let logP0;
  let rL;
  let rU;
  if (zL > 4.5) {
    // Both deep in right tail: P0 = SF(zL) - SF(zU)
    const lA = logNormalSF(zL);
    const lB = logNormalSF(zU);
    const diff = Math.max(1e-300, 1 - Math.exp(lB - lA));
    logP0 = lA + Math.log(diff);
    p0 = Math.exp(logP0);
    rL = Math.exp(-LOG_SQRT_2PI - 0.5 * zL * zL - logP0);
    rU = Math.exp(-LOG_SQRT_2PI - 0.5 * zU * zU - logP0);
  } else if (zU < -4.5) {
    // Both deep in left tail: P0 = CDF(zU) - CDF(zL)
    const lA = logNormalCDF(zU);
    const lB = logNormalCDF(zL);
    const diff = Math.max(1e-300, 1 - Math.exp(lB - lA));
    logP0 = lA + Math.log(diff);
    p0 = Math.exp(logP0);
    rL = Math.exp(-LOG_SQRT_2PI - 0.5 * zL * zL - logP0);
    rU = Math.exp(-LOG_SQRT_2PI - 0.5 * zU * zU - logP0);
  } else {
    p0 = Math.max(1e-300, normalCDF(zU) - normalCDF(zL));
    logP0 = Math.log(p0);
    rL = normalPDF(zL) / p0;
    rU = normalPDF(zU) / p0;
  }

  const m1 = rL - rU;
  const m2 = 1 + zL * rL - zU * rU;
  const m3 = (zL * zL + 2) * rL - (zU * zU + 2) * rU;
  const m4 = 3 + (zL * zL * zL + 3 * zL) * rL - (zU * zU * zU + 3 * zU) * rU;
  const variance = Math.max(1e-12, m2 - m1 * m1);
  return { p0, logP0, m1, m2, m3, m4, variance };
}

/* ============================================================================
 * 2. COVARIATE TRANSFORMATIONS & SPSS FACTOR CONTRASTS
 * ============================================================================ */

export const COVARIATE_TRANSFORMS = {
  none: {
    id: "none",
    label: "None",
    forward: (x) => x,
    inverse: (t) => t,
    derivative: () => 1
  },
  log10: {
    id: "log10",
    label: "Log base 10",
    forward: (x) => (x > 0 ? Math.log10(x) : NaN),
    inverse: (t) => Math.pow(10, t),
    derivative: (x) => (x > 0 ? 1 / (x * LN10) : NaN)
  },
  ln: {
    id: "ln",
    label: "Natural log",
    forward: (x) => (x > 0 ? Math.log(x) : NaN),
    inverse: (t) => Math.exp(t),
    derivative: (x) => (x > 0 ? 1 / x : NaN)
  }
};

export const SPSS_CONTRAST_SCHEMES = [
  { id: "indicator_last", label: "Indicator (Last ref — SPSS default)" },
  { id: "indicator_first", label: "Indicator (First ref)" },
  { id: "simple_last", label: "Simple (Last ref)" },
  { id: "simple_first", label: "Simple (First ref)" },
  { id: "deviation_last", label: "Deviation (Last omitted)" },
  { id: "deviation_first", label: "Deviation (First omitted)" },
  { id: "helmert", label: "Helmert" },
  { id: "difference", label: "Difference (Reverse Helmert)" },
  { id: "repeated", label: "Repeated" },
  { id: "polynomial", label: "Polynomial (Orthogonal)" }
];

export function sortUniqueCategories(values) {
  const seen = new Map();
  for (const v of values) {
    if (v === null || v === undefined || v === "") continue;
    const key = String(v);
    if (!seen.has(key)) seen.set(key, v);
  }
  const arr = Array.from(seen.values());
  const allNumeric = arr.every((v) => {
    if (typeof v === "number") return Number.isFinite(v);
    const n = Number(v);
    return String(v).trim() !== "" && Number.isFinite(n);
  });
  if (allNumeric) {
    arr.sort((a, b) => Number(a) - Number(b));
  } else {
    arr.sort((a, b) => String(a).localeCompare(String(b), undefined, { numeric: true }));
  }
  return arr;
}

/**
 * Builds K x (K-1) SPSS contrast coding matrix C (row = category index 0..K-1, col = dummy 0..K-2).
 */
export function buildSpssContrastMatrix(K, scheme = "indicator_last", levelLabels = []) {
  const df = K - 1;
  const C = zeros(K, df);
  const colNames = [];
  const lbl = (idx) => (levelLabels[idx] !== undefined ? String(levelLabels[idx]) : String(idx + 1));

  if (K <= 1) return { matrix: C, colNames: [], refIndex: 0 };

  let refIndex = K - 1;

  if (scheme === "indicator_last") {
    refIndex = K - 1;
    for (let j = 0; j < df; j++) {
      C[j][j] = 1;
      colNames.push(`[${lbl(j)} vs ${lbl(refIndex)}]`);
    }
  } else if (scheme === "indicator_first") {
    refIndex = 0;
    for (let j = 0; j < df; j++) {
      C[j + 1][j] = 1;
      colNames.push(`[${lbl(j + 1)} vs ${lbl(refIndex)}]`);
    }
  } else if (scheme === "simple_last") {
    refIndex = K - 1;
    for (let i = 0; i < K; i++) {
      for (let j = 0; j < df; j++) {
        C[i][j] = (i === j ? 1 : 0) - 1 / K;
      }
    }
    for (let j = 0; j < df; j++) colNames.push(`[${lbl(j)} vs ${lbl(refIndex)}]`);
  } else if (scheme === "simple_first") {
    refIndex = 0;
    for (let i = 0; i < K; i++) {
      for (let j = 0; j < df; j++) {
        C[i][j] = (i === j + 1 ? 1 : 0) - 1 / K;
      }
    }
    for (let j = 0; j < df; j++) colNames.push(`[${lbl(j + 1)} vs ${lbl(refIndex)}]`);
  } else if (scheme === "deviation_last") {
    refIndex = K - 1;
    for (let j = 0; j < df; j++) {
      C[j][j] = 1;
      C[K - 1][j] = -1;
      colNames.push(`[${lbl(j)} vs Mean]`);
    }
  } else if (scheme === "deviation_first") {
    refIndex = 0;
    for (let j = 0; j < df; j++) {
      C[j + 1][j] = 1;
      C[0][j] = -1;
      colNames.push(`[${lbl(j + 1)} vs Mean]`);
    }
  } else if (scheme === "helmert") {
    // SPSS Helmert: L-matrix inverted => compare level j against mean of subsequent levels
    const L = zeros(df, K);
    for (let j = 0; j < df; j++) {
      L[j][j] = 1;
      const rem = K - j - 1;
      for (let r = j + 1; r < K; r++) L[j][r] = -1 / rem;
      colNames.push(`[${lbl(j)} vs Later]`);
    }
    // Right pseudo-inverse L^T (L L^T)^{-1}
    const LLt = matMul(L, transpose(L));
    const LLtInv = invertMatrix(LLt);
    const pinv = matMul(transpose(L), LLtInv);
    for (let i = 0; i < K; i++) for (let j = 0; j < df; j++) C[i][j] = pinv[i][j];
  } else if (scheme === "difference") {
    // SPSS Difference (Reverse Helmert): compare level j+1 against mean of previous levels
    const L = zeros(df, K);
    for (let j = 0; j < df; j++) {
      const prev = j + 1;
      for (let r = 0; r < prev; r++) L[j][r] = -1 / prev;
      L[j][j + 1] = 1;
      colNames.push(`[${lbl(j + 1)} vs Prev]`);
    }
    const LLt = matMul(L, transpose(L));
    const LLtInv = invertMatrix(LLt);
    const pinv = matMul(transpose(L), LLtInv);
    for (let i = 0; i < K; i++) for (let j = 0; j < df; j++) C[i][j] = pinv[i][j];
  } else if (scheme === "repeated") {
    // SPSS Repeated: compare adjacent levels (j vs j+1)
    const L = zeros(df, K);
    for (let j = 0; j < df; j++) {
      L[j][j] = 1;
      L[j][j + 1] = -1;
      colNames.push(`[${lbl(j)} vs ${lbl(j + 1)}]`);
    }
    const LLt = matMul(L, transpose(L));
    const LLtInv = invertMatrix(LLt);
    const pinv = matMul(transpose(L), LLtInv);
    for (let i = 0; i < K; i++) for (let j = 0; j < df; j++) C[i][j] = pinv[i][j];
  } else if (scheme === "polynomial") {
    // Gram-Schmidt orthogonal polynomials on equally spaced points 0..K-1
    const polyNames = ["Linear", "Quadratic", "Cubic", "Order 4", "Order 5"];
    const basis = [];
    // Start with constant vector
    const ones = new Array(K).fill(1 / Math.sqrt(K));
    basis.push(ones);
    for (let d = 1; d <= df; d++) {
      const v = new Array(K);
      for (let i = 0; i < K; i++) v[i] = Math.pow(i - (K - 1) / 2, d);
      for (const b of basis) {
        const proj = dot(v, b);
        for (let i = 0; i < K; i++) v[i] -= proj * b[i];
      }
      const nrm = Math.sqrt(dot(v, v));
      for (let i = 0; i < K; i++) v[i] /= nrm > 0 ? nrm : 1;
      basis.push(v);
      for (let i = 0; i < K; i++) C[i][d - 1] = v[i];
      colNames.push(`[${polyNames[d - 1] || `Order ${d}`}]`);
    }
  } else {
    return buildSpssContrastMatrix(K, "indicator_last", levelLabels);
  }

  return { matrix: C, colNames, refIndex };
}

/**
 * Full-level (one-hot) K x K matrix used for non-hierarchical interaction encoding
 * (e.g., Factor * Covariate when Covariate main effect is omitted).
 */
function buildFullLevelMatrix(K, levelLabels = []) {
  const C = identity(K);
  const colNames = [];
  for (let i = 0; i < K; i++) {
    colNames.push(`[${levelLabels[i] !== undefined ? levelLabels[i] : i + 1}]`);
  }
  return { matrix: C, colNames };
}

/* ============================================================================
 * 3. UNIFIED DATASET & DESIGN MATRIX BUILDER
 * ============================================================================ */

/**
 * Prepares clean listwise-deleted observations and builds model design matrix X.
 * Supports:
 *  - Factors (with per-factor SPSS contrasts & Value Labels)
 *  - Covariates (with optional none / log10 / ln transformation)
 *  - Custom Terms (main effects & arbitrary interactions with Wilkinson-Rogers full-level encoding)
 *  - Optional Weight (fweight / pweight) & Cluster
 */
export function prepareRegressionDesign(dataContext, spec) {
  const {
    dependent,
    factors = [],
    covariates = [],
    terms = null,
    includeIntercept = true,
    contrastMap = {},
    covariateTransform = "none",
    weightVar = null,
    weightType = "fweight",
    clusterVar = null
  } = spec;

  const transformFn = COVARIATE_TRANSFORMS[covariateTransform] || COVARIATE_TRANSFORMS.none;

  const varSet = new Set([dependent, ...factors, ...covariates]);
  if (weightVar) varSet.add(weightVar);
  if (clusterVar) varSet.add(clusterVar);
  const allVars = Array.from(varSet);

  const rawCols = {};
  for (const v of allVars) {
    rawCols[v] = dataContext.getColumn(v);
  }
  const nTotal = rawCols[dependent]?.length || 0;

  const validIndices = [];
  let nMissing = 0;
  let nInvalidWeight = 0;
  let nInvalidTransform = 0;

  for (let i = 0; i < nTotal; i++) {
    let ok = true;
    for (const v of allVars) {
      const val = rawCols[v][i];
      if (val === null || val === undefined || val === "" || (typeof val === "number" && !Number.isFinite(val))) {
        ok = false;
        break;
      }
    }
    if (!ok) {
      nMissing++;
      continue;
    }

    // Check covariates numeric + transform domain
    let covOk = true;
    for (const cv of covariates) {
      const num = Number(rawCols[cv][i]);
      if (!Number.isFinite(num)) {
        covOk = false;
        break;
      }
      const tr = transformFn.forward(num);
      if (!Number.isFinite(tr)) {
        covOk = false;
        nInvalidTransform++;
        break;
      }
    }
    if (!covOk) continue;

    // Check weight > 0
    if (weightVar) {
      const wv = Number(rawCols[weightVar][i]);
      if (!Number.isFinite(wv) || wv <= 0) {
        nInvalidWeight++;
        continue;
      }
    }

    validIndices.push(i);
  }

  const n = validIndices.length;
  const yRaw = validIndices.map((idx) => rawCols[dependent][idx]);
  const weights = weightVar
    ? validIndices.map((idx) => Number(rawCols[weightVar][idx]))
    : new Array(n).fill(1);
  const clusters = clusterVar
    ? validIndices.map((idx) => String(rawCols[clusterVar][idx]))
    : null;

  // Build factor metadata
  const factorInfo = {};
  for (const f of factors) {
    const colVals = validIndices.map((idx) => rawCols[f][idx]);
    const levels = sortUniqueCategories(colVals);
    const levelKeys = levels.map((lv) => String(lv));
    const levelLabels = levels.map((lv) => dataContext.formatValueLabel(f, lv));
    const levelIndexMap = new Map();
    levelKeys.forEach((k, idx) => levelIndexMap.set(k, idx));
    const scheme = contrastMap[f] || "indicator_last";
    const contrast = buildSpssContrastMatrix(levels.length, scheme, levelLabels);
    const full = buildFullLevelMatrix(levels.length, levelLabels);
    factorInfo[f] = {
      name: f,
      levels,
      levelKeys,
      levelLabels,
      levelIndexMap,
      scheme,
      contrast,
      full,
      indices: colVals.map((v) => levelIndexMap.get(String(v)))
    };
  }

  // Transformed & raw covariates
  const covValues = {};
  const covRawValues = {};
  for (const cv of covariates) {
    covRawValues[cv] = validIndices.map((idx) => Number(rawCols[cv][idx]));
    covValues[cv] = covRawValues[cv].map((v) => transformFn.forward(v));
  }

  // Default terms: main effects for factors + covariates
  const activeTerms =
    Array.isArray(terms) && terms.length > 0
      ? terms.map((t) => (Array.isArray(t) ? t : [t]))
      : [...factors.map((f) => [f]), ...covariates.map((c) => [c])];

  // Helper to check if a subset term is already included (for Wilkinson-Rogers non-hierarchical check)
  const termKey = (arr) => [...arr].sort().join("*");
  const includedSet = new Set(activeTerms.map(termKey));

  // Build raw design matrix columns
  const rawColumns = [];
  const rawMeta = [];

  if (includeIntercept) {
    rawColumns.push(new Array(n).fill(1));
    rawMeta.push({
      colName: "(Intercept)",
      termId: "(Intercept)",
      termVars: [],
      isIntercept: true,
      isFactor: false,
      isInteraction: false
    });
  }

  const termGroups = [];

  for (const vars of activeTerms) {
    const tId = vars.join(" * ");
    const isInteraction = vars.length > 1;
    const tColsStart = rawColumns.length;

    // For each variable in this term, decide its basis vectors
    const varBases = vars.map((v) => {
      if (factorInfo[v]) {
        const fi = factorInfo[v];
        // Non-hierarchical check: if this is an interaction and the remaining subset (without v) is NOT in model,
        // use full-level encoding for v when it's a pure covariate complement (or missing main effect).
        let useFull = false;
        if (isInteraction) {
          const rest = vars.filter((x) => x !== v);
          if (!includedSet.has(termKey(rest)) && !includeIntercept) {
            useFull = true;
          } else if (!includedSet.has(termKey(rest)) && rest.every((x) => !factorInfo[x])) {
            useFull = true;
          }
        }
        const mat = useFull ? fi.full.matrix : fi.contrast.matrix;
        const names = useFull ? fi.full.colNames : fi.contrast.colNames;
        const vecs = [];
        for (let c = 0; c < names.length; c++) {
          const vec = new Array(n);
          for (let i = 0; i < n; i++) vec[i] = mat[fi.indices[i]][c];
          vecs.push({ name: `${v}${names[c]}`, vec });
        }
        return vecs;
      } else {
        const lbl =
          covariateTransform === "log10"
            ? `log10(${v})`
            : covariateTransform === "ln"
              ? `ln(${v})`
              : v;
        return [{ name: lbl, vec: covValues[v] }];
      }
    });

    // Cartesian product across varBases
    let combined = [{ nameParts: [], vec: new Array(n).fill(1) }];
    for (const basis of varBases) {
      const next = [];
      for (const acc of combined) {
        for (const b of basis) {
          const prod = new Array(n);
          for (let i = 0; i < n; i++) prod[i] = acc.vec[i] * b.vec[i];
          next.push({
            nameParts: [...acc.nameParts, b.name],
            vec: prod
          });
        }
      }
      combined = next;
    }

    for (const item of combined) {
      rawColumns.push(item.vec);
      rawMeta.push({
        colName: item.nameParts.join(" * "),
        termId: tId,
        termVars: [...vars],
        isIntercept: false,
        isFactor: vars.length === 1 && !!factorInfo[vars[0]],
        isInteraction
      });
    }

    termGroups.push({
      termId: tId,
      vars: [...vars],
      rawColIndices: Array.from({ length: rawColumns.length - tColsStart }, (_, k) => tColsStart + k)
    });
  }

  // Rank-revealing Modified Gram-Schmidt to filter perfectly collinear columns
  const { keepIndices, droppedIndices } = detectCollinearColumns(rawColumns, weights);
  const p = keepIndices.length;
  const X = Array.from({ length: n }, () => new Array(p));
  const colMeta = [];
  const rawToKept = new Map();

  keepIndices.forEach((rIdx, newIdx) => {
    rawToKept.set(rIdx, newIdx);
    const colVec = rawColumns[rIdx];
    for (let i = 0; i < n; i++) X[i][newIdx] = colVec[i];
    colMeta.push(rawMeta[rIdx]);
  });

  const droppedCollinear = droppedIndices.map((rIdx) => rawMeta[rIdx].colName);

  // Map term groups to kept column indices
  const keptTermGroups = termGroups.map((tg) => ({
    termId: tg.termId,
    vars: tg.vars,
    colIndices: tg.rawColIndices.filter((r) => rawToKept.has(r)).map((r) => rawToKept.get(r))
  }));

  // Build row evaluator function for Marginal Effects (evaluates design row from raw covariate/factor overrides)
  const evaluateRow = (obsIndex, overrides = {}) => {
    const rowVals = [];
    if (includeIntercept) rowVals.push(1);
    for (const vars of activeTerms) {
      const isInteraction = vars.length > 1;
      const varBases = vars.map((v) => {
        if (factorInfo[v]) {
          const fi = factorInfo[v];
          let useFull = false;
          if (isInteraction) {
            const rest = vars.filter((x) => x !== v);
            if (!includedSet.has(termKey(rest)) && (!includeIntercept || rest.every((x) => !factorInfo[x]))) {
              useFull = true;
            }
          }
          const mat = useFull ? fi.full.matrix : fi.contrast.matrix;
          const levelIdx =
            overrides[v] !== undefined ? overrides[v] : fi.indices[obsIndex];
          const vec = [];
          for (let c = 0; c < mat[0].length; c++) vec.push(mat[levelIdx][c]);
          return vec;
        } else {
          const val =
            overrides[v] !== undefined
              ? overrides[v]
              : covValues[v][obsIndex];
          return [val];
        }
      });

      let comb = [1];
      for (const basis of varBases) {
        const next = [];
        for (const a of comb) {
          for (const b of basis) next.push(a * b);
        }
        comb = next;
      }
      for (const c of comb) rowVals.push(c);
    }
    return keepIndices.map((rIdx) => rowVals[rIdx]);
  };

  const sumWeights = weights.reduce((a, b) => a + b, 0);
  const nEffective = weightVar && weightType === "fweight" ? sumWeights : n;

  return {
    n,
    nTotal,
    nExcluded: nTotal - n,
    nMissing,
    nInvalidWeight,
    nInvalidTransform,
    sumWeights,
    nEffective,
    validIndices,
    yRaw,
    X,
    p,
    colMeta,
    termGroups: keptTermGroups,
    droppedCollinear,
    weights,
    weightVar,
    weightType,
    clusters,
    clusterVar,
    factors,
    covariates,
    factorInfo,
    covValues,
    covRawValues,
    covariateTransform,
    includeIntercept,
    activeTerms,
    evaluateRow
  };
}

/**
 * Weighted Modified Gram-Schmidt (2-pass) column rank detector.
 */
function detectCollinearColumns(columns, weights, tol = 1e-10) {
  const m = columns.length;
  if (m === 0) return { keepIndices: [], droppedIndices: [] };
  const n = columns[0].length;
  const sqrtW = weights.map((w) => Math.sqrt(Math.max(0, w)));

  const basis = [];
  const keepIndices = [];
  const droppedIndices = [];

  for (let j = 0; j < m; j++) {
    const col = columns[j];
    const v = new Array(n);
    let origNormSq = 0;
    for (let i = 0; i < n; i++) {
      const val = col[i] * sqrtW[i];
      v[i] = val;
      origNormSq += val * val;
    }
    const origNorm = Math.sqrt(origNormSq);
    if (origNorm < tol) {
      droppedIndices.push(j);
      continue;
    }

    // Two-pass MGS for numerical stability
    for (let pass = 0; pass < 2; pass++) {
      for (const q of basis) {
        let proj = 0;
        for (let i = 0; i < n; i++) proj += v[i] * q[i];
        for (let i = 0; i < n; i++) v[i] -= proj * q[i];
      }
    }

    let remNormSq = 0;
    for (let i = 0; i < n; i++) remNormSq += v[i] * v[i];
    const remNorm = Math.sqrt(remNormSq);

    if (remNorm <= tol * origNorm) {
      droppedIndices.push(j);
    } else {
      const q = v.map((val) => val / remNorm);
      basis.push(q);
      keepIndices.push(j);
    }
  }

  return { keepIndices, droppedIndices };
}

/* ============================================================================
 * 4. LINEAR ALGEBRA & WEIGHTED OLS HELPER (STARTING VALUES & BENCHMARK)
 * ============================================================================ */

function solveSymmetricSafe(A, b) {
  const n = A.length;
  try {
    const sol = solveLinear(cloneMatrix(A), [...b]);
    if (sol && sol.every((v) => Number.isFinite(v))) return sol;
  } catch (_) {
    // fall through to ridge-damped solve
  }
  const damped = cloneMatrix(A);
  let diagScale = 0;
  for (let i = 0; i < n; i++) diagScale = Math.max(diagScale, Math.abs(damped[i][i]));
  const eps = Math.max(1e-10, diagScale * 1e-8);
  for (let i = 0; i < n; i++) damped[i][i] += eps;
  try {
    return solveLinear(damped, [...b]);
  } catch (_) {
    return new Array(n).fill(0);
  }
}

function invertSymmetricSafe(A) {
  const n = A.length;
  try {
    const inv = invertMatrix(cloneMatrix(A));
    if (inv && inv.every((row) => row.every((v) => Number.isFinite(v)))) {
      // Symmetrize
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
    // ridge fallback
  }
  const damped = cloneMatrix(A);
  let maxD = 1;
  for (let i = 0; i < n; i++) maxD = Math.max(maxD, Math.abs(damped[i][i]));
  const eps = maxD * 1e-8;
  for (let i = 0; i < n; i++) damped[i][i] += eps;
  return invertMatrix(damped);
}

/**
 * Weighted OLS fit: returns beta, sigmaMLE, sigmaOLS, SEs, residuals, R2.
 */
export function fitWeightedOLS(X, y, weights) {
  const n = X.length;
  const p = X[0].length;
  const XtWX = zeros(p, p);
  const XtWy = new Array(p).fill(0);
  let sumW = 0;

  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    sumW += wi;
    const xi = X[i];
    const yi = y[i];
    for (let j = 0; j < p; j++) {
      const wxi = wi * xi[j];
      XtWy[j] += wxi * yi;
      for (let k = j; k < p; k++) {
        XtWX[j][k] += wxi * xi[k];
      }
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) XtWX[j][k] = XtWX[k][j];
  }

  const beta = solveSymmetricSafe(XtWX, XtWy);
  const invXtWX = invertSymmetricSafe(XtWX);

  let yBar = 0;
  for (let i = 0; i < n; i++) yBar += weights[i] * y[i];
  yBar /= sumW;

  let rss = 0;
  let tss = 0;
  const fitted = new Array(n);
  const residuals = new Array(n);
  for (let i = 0; i < n; i++) {
    const yh = dot(X[i], beta);
    fitted[i] = yh;
    const r = y[i] - yh;
    residuals[i] = r;
    rss += weights[i] * r * r;
    tss += weights[i] * (y[i] - yBar) * (y[i] - yBar);
  }

  const dfResid = Math.max(1, sumW - p);
  const sigma2OLS = rss / dfResid;
  const sigma2MLE = Math.max(1e-10, rss / Math.max(1, sumW));
  const se = new Array(p);
  for (let j = 0; j < p; j++) {
    se[j] = Math.sqrt(Math.max(0, sigma2OLS * invXtWX[j][j]));
  }

  return {
    beta,
    se,
    sigmaOLS: Math.sqrt(Math.max(1e-12, sigma2OLS)),
    sigmaMLE: Math.sqrt(sigma2MLE),
    rss,
    tss,
    r2: tss > 0 ? Math.max(0, 1 - rss / tss) : 0,
    dfResid,
    fitted,
    residuals,
    covBeta: invXtWX.map((row) => row.map((v) => v * sigma2OLS))
  };
}

/* ============================================================================
 * 5. CENSORED NORMAL (TOBIT) MLE — OLSEN (1978) + ANALYTIC HESSIAN POLISH
 * ============================================================================ */

/**
 * Classifies observations into left-censored (-1), uncensored (0), right-censored (+1).
 */
export function classifyCensoring(y, lowerLimit, upperLimit) {
  const hasL = Number.isFinite(lowerLimit);
  const hasU = Number.isFinite(upperLimit);
  const n = y.length;
  const status = new Int8Array(n);
  let nLeft = 0;
  let nUncensored = 0;
  let nRight = 0;

  for (let i = 0; i < n; i++) {
    if (hasL && y[i] <= lowerLimit) {
      status[i] = -1;
      nLeft++;
    } else if (hasU && y[i] >= upperLimit) {
      status[i] = 1;
      nRight++;
    } else {
      status[i] = 0;
      nUncensored++;
    }
  }
  return { status, nLeft, nUncensored, nRight, hasL, hasU };
}

/**
 * Evaluates Tobit log-likelihood, gradient, and negative Hessian in Olsen space (gamma = beta/sigma, h = 1/sigma).
 */
function evalTobitOlsen(X, y, weights, status, L, U, gamma, h) {
  const n = X.length;
  const p = X[0].length;
  const dim = p + 1;
  const grad = new Array(dim).fill(0);
  const negH = zeros(dim, dim);
  let ll = 0;
  const logH = Math.log(h);
  const invH = 1.0 / h;
  const invH2 = invH * invH;

  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    const xi = X[i];
    const xg = dot(xi, gamma);
    const st = status[i];

    if (st === 0) {
      const e = h * y[i] - xg;
      ll += wi * (logH - LOG_SQRT_2PI - 0.5 * e * e);
      const we = wi * e;
      for (let j = 0; j < p; j++) {
        grad[j] += we * xi[j];
        const wxi = wi * xi[j];
        for (let k = j; k < p; k++) negH[j][k] += wxi * xi[k];
        negH[j][p] -= wxi * y[i];
      }
      grad[p] += wi * (invH - e * y[i]);
      negH[p][p] += wi * (invH2 + y[i] * y[i]);
    } else if (st === -1) {
      const zL = h * L - xg;
      ll += wi * logNormalCDF(zL);
      const { lambda, delta } = invMillsStats(zL);
      const wLam = wi * lambda;
      const wDel = wi * delta;
      for (let j = 0; j < p; j++) {
        grad[j] -= wLam * xi[j];
        const wdx = wDel * xi[j];
        for (let k = j; k < p; k++) negH[j][k] += wdx * xi[k];
        negH[j][p] -= wdx * L;
      }
      grad[p] += wLam * L;
      negH[p][p] += wDel * L * L;
    } else {
      const a = xg - h * U;
      ll += wi * logNormalCDF(a);
      const { lambda, delta } = invMillsStats(a);
      const wLam = wi * lambda;
      const wDel = wi * delta;
      for (let j = 0; j < p; j++) {
        grad[j] += wLam * xi[j];
        const wdx = wDel * xi[j];
        for (let k = j; k < p; k++) negH[j][k] += wdx * xi[k];
        negH[j][p] -= wdx * U;
      }
      grad[p] -= wLam * U;
      negH[p][p] += wDel * U * U;
    }
  }

  for (let j = 0; j < dim; j++) {
    for (let k = 0; k < j; k++) negH[j][k] = negH[k][j];
  }

  return { ll, grad, negH };
}

/**
 * Evaluates Tobit log-likelihood, per-observation scores, Observed negative Hessian (OIM),
 * and Expected Fisher Information (EIM) in natural (beta, tau = log(sigma)) parameterization.
 */
function evalTobitNatural(X, y, weights, status, L, U, beta, tau) {
  const n = X.length;
  const p = X[0].length;
  const dim = p + 1;
  const sigma = Math.exp(tau);
  const invS = 1.0 / sigma;
  const invS2 = invS * invS;
  const hasL = Number.isFinite(L);
  const hasU = Number.isFinite(U);

  const grad = new Array(dim).fill(0);
  const oim = zeros(dim, dim);
  const eim = zeros(dim, dim);
  const scores = Array.from({ length: n }, () => new Array(dim));
  let ll = 0;

  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    const xi = X[i];
    const mu = dot(xi, beta);
    const st = status[i];
    const si = scores[i];

    // Observation log-likelihood, score, and OIM
    if (st === 0) {
      const e = (y[i] - mu) * invS;
      ll += wi * (-tau - LOG_SQRT_2PI - 0.5 * e * e);
      const sBetaFac = e * invS;
      const sTau = e * e - 1;
      for (let j = 0; j < p; j++) {
        si[j] = sBetaFac * xi[j];
        grad[j] += wi * si[j];
        const wxi = wi * xi[j];
        for (let k = j; k < p; k++) oim[j][k] += wxi * invS2 * xi[k];
        oim[j][p] += wxi * (2 * e * invS);
      }
      si[p] = sTau;
      grad[p] += wi * sTau;
      oim[p][p] += wi * (2 * e * e);
    } else if (st === -1) {
      const zL = (L - mu) * invS;
      ll += wi * logNormalCDF(zL);
      const { lambda, delta } = invMillsStats(zL);
      const sBetaFac = -lambda * invS;
      const sTau = -lambda * zL;
      const hbt = (delta * zL - lambda) * invS;
      const htt = delta * zL * zL - lambda * zL;
      for (let j = 0; j < p; j++) {
        si[j] = sBetaFac * xi[j];
        grad[j] += wi * si[j];
        const wxi = wi * xi[j];
        for (let k = j; k < p; k++) oim[j][k] += wxi * (delta * invS2) * xi[k];
        oim[j][p] += wxi * hbt;
      }
      si[p] = sTau;
      grad[p] += wi * sTau;
      oim[p][p] += wi * htt;
    } else {
      const a = (mu - U) * invS;
      ll += wi * logNormalCDF(a);
      const { lambda, delta } = invMillsStats(a);
      const sBetaFac = lambda * invS;
      const sTau = -lambda * a;
      const hbt = (lambda - delta * a) * invS;
      const htt = delta * a * a - lambda * a;
      for (let j = 0; j < p; j++) {
        si[j] = sBetaFac * xi[j];
        grad[j] += wi * si[j];
        const wxi = wi * xi[j];
        for (let k = j; k < p; k++) oim[j][k] += wxi * (delta * invS2) * xi[k];
        oim[j][p] += wxi * hbt;
      }
      si[p] = sTau;
      grad[p] += wi * sTau;
      oim[p][p] += wi * htt;
    }

    // Expected Fisher Information (Amemiya 1973, generalized for 1- or 2-limit)
    const zL_e = hasL ? (L - mu) * invS : -Infinity;
    const zU_e = hasU ? (U - mu) * invS : Infinity;
    const phiL = hasL ? normalPDF(zL_e) : 0;
    const phiU = hasU ? normalPDF(zU_e) : 0;
    const PhiL = hasL ? normalCDF(zL_e) : 0;
    const PhiU = hasU ? normalCDF(zU_e) : 1;
    const P0 = Math.max(0, PhiU - PhiL);

    let tL1 = 0;
    let tL2 = 0;
    let tL3 = 0;
    if (hasL && phiL > 0) {
      const { lambda, zPlusLambda } = invMillsStats(zL_e);
      tL1 = phiL * zPlusLambda;
      const cL = 1 + zL_e * zPlusLambda;
      tL2 = phiL * cL;
      tL3 = zL_e * phiL * cL;
    }

    let tU1 = 0;
    let tU2 = 0;
    let tU3 = 0;
    if (hasU && phiU > 0) {
      const { lambdaU, lambdaMinusZ } = upperInvMillsStats(zU_e);
      tU1 = phiU * lambdaMinusZ;
      const cU = 1 - zU_e * lambdaMinusZ; // 1 + zU^2 - zU*lambdaU = 1 - zU*(lambdaU - zU)
      tU2 = phiU * cU;
      tU3 = zU_e * phiU * cU;
    }

    const a11 = invS2 * (P0 + tL1 + tU1);
    const a12 = invS * (tL2 - tU2);
    const a22 = Math.max(1e-12, 2 * P0 + tL3 - tU3);

    for (let j = 0; j < p; j++) {
      const wxi = wi * xi[j];
      for (let k = j; k < p; k++) eim[j][k] += wxi * a11 * xi[k];
      eim[j][p] += wxi * a12;
    }
    eim[p][p] += wi * a22;
  }

  for (let j = 0; j < dim; j++) {
    for (let k = 0; k < j; k++) {
      oim[j][k] = oim[k][j];
      eim[j][k] = eim[k][j];
    }
  }

  return { ll, grad, oim, eim, scores };
}

/**
 * Fits Censored Normal (Tobit) Regression MLE using Olsen (1978) global optimization
 * followed by exact Analytic Hessian polish in (beta, log(sigma)).
 */
export function fitTobitModel(X, y, weights, options = {}) {
  const {
    lowerLimit = 0,
    upperLimit = Infinity,
    maxIter = 100,
    tol = 1e-10
  } = options;

  const n = X.length;
  const p = X[0].length;
  const cens = classifyCensoring(y, lowerLimit, upperLimit);
  if (cens.nUncensored < Math.max(2, p)) {
    throw new Error(
      `Insufficient uncensored observations (${cens.nUncensored}) to estimate ${p} regression parameters and scale.`
    );
  }

  // Starting values from weighted OLS
  const ols = fitWeightedOLS(X, y, weights);
  let h = 1.0 / Math.max(1e-4, ols.sigmaMLE);
  let gamma = ols.beta.map((b) => b * h);

  let converged = false;
  let iterations = 0;
  let state = evalTobitOlsen(X, y, weights, cens.status, lowerLimit, upperLimit, gamma, h);

  // Stage 1: Olsen Newton-Raphson with backtracking line search
  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    const maxGrad = state.grad.reduce((m, g) => Math.max(m, Math.abs(g)), 0);
    if (maxGrad < tol) {
      converged = true;
      break;
    }

    const step = solveSymmetricSafe(state.negH, state.grad);
    let alpha = 1.0;
    // Keep h > 0
    if (h + alpha * step[p] <= 1e-8) {
      alpha = Math.min(alpha, 0.5 * (h - 1e-8) / Math.abs(step[p]));
    }

    let accepted = false;
    let nextState = null;
    let nextGamma = null;
    let nextH = h;

    for (let ls = 0; ls < 30; ls++) {
      nextH = h + alpha * step[p];
      if (nextH > 1e-10) {
        nextGamma = gamma.map((g, j) => g + alpha * step[j]);
        nextState = evalTobitOlsen(X, y, weights, cens.status, lowerLimit, upperLimit, nextGamma, nextH);
        if (Number.isFinite(nextState.ll) && nextState.ll >= state.ll - 1e-12) {
          accepted = true;
          break;
        }
      }
      alpha *= 0.5;
    }

    if (!accepted) {
      // Levenberg-Marquardt damped fallback
      let lambdaLM = 1e-4;
      for (let lm = 0; lm < 12; lm++) {
        const dampedH = cloneMatrix(state.negH);
        for (let d = 0; d < p + 1; d++) dampedH[d][d] += lambdaLM * (1 + Math.abs(dampedH[d][d]));
        const lmStep = solveSymmetricSafe(dampedH, state.grad);
        const candH = h + lmStep[p];
        if (candH > 1e-10) {
          const candG = gamma.map((g, j) => g + lmStep[j]);
          const candState = evalTobitOlsen(X, y, weights, cens.status, lowerLimit, upperLimit, candG, candH);
          if (Number.isFinite(candState.ll) && candState.ll >= state.ll - 1e-12) {
            nextGamma = candG;
            nextH = candH;
            nextState = candState;
            accepted = true;
            break;
          }
        }
        lambdaLM *= 10;
      }
    }

    if (!accepted) break;

    const llDiff = Math.abs(nextState.ll - state.ll);
    const paramDiff = Math.max(
      Math.abs(nextH - h) / (1 + Math.abs(h)),
      ...nextGamma.map((g, j) => Math.abs(g - gamma[j]) / (1 + Math.abs(gamma[j])))
    );
    gamma = nextGamma;
    h = nextH;
    state = nextState;

    if (llDiff < tol * (1 + Math.abs(state.ll)) && paramDiff < 1e-9) {
      converged = true;
      break;
    }
  }

  // Transform back to natural parameterization (beta, tau = log(sigma))
  let sigma = 1.0 / h;
  let tau = Math.log(sigma);
  let beta = gamma.map((g) => g * sigma);

  // Stage 2: Polish in (beta, tau) and extract OIM, EIM, and scores
  let nat = evalTobitNatural(X, y, weights, cens.status, lowerLimit, upperLimit, beta, tau);
  for (let pol = 0; pol < 10; pol++) {
    const maxG = nat.grad.reduce((m, g) => Math.max(m, Math.abs(g)), 0);
    if (maxG < 1e-10) {
      converged = true;
      break;
    }
    const step = solveSymmetricSafe(nat.oim, nat.grad);
    let alpha = 1.0;
    let improved = false;
    for (let ls = 0; ls < 12; ls++) {
      const cBeta = beta.map((b, j) => b + alpha * step[j]);
      const cTau = tau + alpha * step[p];
      if (Math.abs(cTau) < 30) {
        const cNat = evalTobitNatural(X, y, weights, cens.status, lowerLimit, upperLimit, cBeta, cTau);
        if (Number.isFinite(cNat.ll) && cNat.ll >= nat.ll - 1e-12) {
          beta = cBeta;
          tau = cTau;
          sigma = Math.exp(tau);
          nat = cNat;
          improved = true;
          break;
        }
      }
      alpha *= 0.5;
    }
    if (!improved) break;
  }

  const maxGrad = nat.grad.reduce((m, g) => Math.max(m, Math.abs(g)), 0);
  if (maxGrad < 1e-5) converged = true;

  return {
    modelKind: "tobit",
    beta,
    tau,
    sigma,
    sigma2: sigma * sigma,
    theta: [...beta, tau],
    ll: nat.ll,
    grad: nat.grad,
    maxGrad,
    oim: nat.oim,
    eim: nat.eim,
    scores: nat.scores,
    censoring: cens,
    lowerLimit,
    upperLimit,
    iterations,
    converged,
    olsBenchmark: ols
  };
}

/* ============================================================================
 * 6. TRUNCATED NORMAL MLE (STATA truncreg / EViews Truncated)
 * ============================================================================ */

function evalTruncatedNatural(X, y, weights, L, U, beta, tau) {
  const n = X.length;
  const p = X[0].length;
  const dim = p + 1;
  const sigma = Math.exp(tau);
  const invS = 1.0 / sigma;
  const invS2 = invS * invS;
  const hasL = Number.isFinite(L);
  const hasU = Number.isFinite(U);

  const grad = new Array(dim).fill(0);
  const oim = zeros(dim, dim);
  const eim = zeros(dim, dim);
  const scores = Array.from({ length: n }, () => new Array(dim));
  let ll = 0;

  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    const xi = X[i];
    const mu = dot(xi, beta);
    const e = (y[i] - mu) * invS;
    const zL = hasL ? (L - mu) * invS : -Infinity;
    const zU = hasU ? (U - mu) * invS : Infinity;
    const mom = truncatedNormalMoments(zL, zU);

    ll += wi * (-tau - LOG_SQRT_2PI - 0.5 * e * e - mom.logP0);

    const si = scores[i];
    const sBetaFac = (e - mom.m1) * invS;
    const sTau = e * e - mom.m2;

    const covZ_Z2 = mom.m3 - mom.m1 * mom.m2;
    const varZ2 = Math.max(1e-12, mom.m4 - mom.m2 * mom.m2);

    const oimBB = mom.variance * invS2;
    const oimBT = (2 * (e - mom.m1) + covZ_Z2) * invS;
    const oimTT = 2 * (e * e - mom.m2) + varZ2;

    const eimBT = covZ_Z2 * invS;

    for (let j = 0; j < p; j++) {
      si[j] = sBetaFac * xi[j];
      grad[j] += wi * si[j];
      const wxi = wi * xi[j];
      for (let k = j; k < p; k++) {
        oim[j][k] += wxi * oimBB * xi[k];
        eim[j][k] += wxi * oimBB * xi[k];
      }
      oim[j][p] += wxi * oimBT;
      eim[j][p] += wxi * eimBT;
    }
    si[p] = sTau;
    grad[p] += wi * sTau;
    oim[p][p] += wi * oimTT;
    eim[p][p] += wi * varZ2;
  }

  for (let j = 0; j < dim; j++) {
    for (let k = 0; k < j; k++) {
      oim[j][k] = oim[k][j];
      eim[j][k] = eim[k][j];
    }
  }

  return { ll, grad, oim, eim, scores };
}

/**
 * Fits Truncated Normal Regression MLE on observations strictly inside (lowerLimit, upperLimit).
 */
export function fitTruncatedModel(X, y, weights, options = {}) {
  const {
    lowerLimit = 0,
    upperLimit = Infinity,
    maxIter = 120,
    tol = 1e-9
  } = options;

  const n = X.length;
  const p = X[0].length;
  if (n < p + 2) {
    throw new Error(`Insufficient observations (${n}) inside truncation bounds for ${p + 1} parameters.`);
  }

  const ols = fitWeightedOLS(X, y, weights);
  let beta = [...ols.beta];
  let tau = Math.log(Math.max(1e-4, ols.sigmaMLE));
  let state = evalTruncatedNatural(X, y, weights, lowerLimit, upperLimit, beta, tau);

  let converged = false;
  let iterations = 0;

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    const maxG = state.grad.reduce((m, g) => Math.max(m, Math.abs(g)), 0);
    if (maxG < tol) {
      converged = true;
      break;
    }

    // Use EIM (guaranteed PSD) if OIM fails ascent, otherwise OIM for quadratic convergence
    let accepted = false;
    let nextBeta = beta;
    let nextTau = tau;
    let nextState = state;

    for (const infoMat of [state.oim, state.eim]) {
      const step = solveSymmetricSafe(infoMat, state.grad);
      const directional = dot(state.grad, step);
      if (!Number.isFinite(directional) || directional <= 0) continue;

      let alpha = 1.0;
      // Limit tau jump per step to prevent overflow
      if (Math.abs(step[p]) > 1.5) alpha = Math.min(alpha, 1.5 / Math.abs(step[p]));

      for (let ls = 0; ls < 25; ls++) {
        const cBeta = beta.map((b, j) => b + alpha * step[j]);
        const cTau = tau + alpha * step[p];
        if (Math.abs(cTau) < 25) {
          const cState = evalTruncatedNatural(X, y, weights, lowerLimit, upperLimit, cBeta, cTau);
          if (Number.isFinite(cState.ll) && cState.ll >= state.ll - 1e-12) {
            nextBeta = cBeta;
            nextTau = cTau;
            nextState = cState;
            accepted = true;
            break;
          }
        }
        alpha *= 0.5;
      }
      if (accepted) break;
    }

    if (!accepted) {
      // LM damped EIM fallback
      let lam = 1e-3;
      for (let lm = 0; lm < 12; lm++) {
        const dH = cloneMatrix(state.eim);
        for (let d = 0; d < p + 1; d++) dH[d][d] += lam * (1 + Math.abs(dH[d][d]));
        const step = solveSymmetricSafe(dH, state.grad);
        const cBeta = beta.map((b, j) => b + step[j]);
        const cTau = tau + step[p];
        if (Math.abs(cTau) < 25) {
          const cState = evalTruncatedNatural(X, y, weights, lowerLimit, upperLimit, cBeta, cTau);
          if (Number.isFinite(cState.ll) && cState.ll >= state.ll - 1e-12) {
            nextBeta = cBeta;
            nextTau = cTau;
            nextState = cState;
            accepted = true;
            break;
          }
        }
        lam *= 10;
      }
    }

    if (!accepted) break;

    const llDiff = Math.abs(nextState.ll - state.ll);
    const paramDiff = Math.max(
      Math.abs(nextTau - tau) / (1 + Math.abs(tau)),
      ...nextBeta.map((b, j) => Math.abs(b - beta[j]) / (1 + Math.abs(beta[j])))
    );
    beta = nextBeta;
    tau = nextTau;
    state = nextState;

    if (llDiff < tol * (1 + Math.abs(state.ll)) && paramDiff < 1e-8) {
      converged = true;
      break;
    }
  }

  const sigma = Math.exp(tau);
  const maxGrad = state.grad.reduce((m, g) => Math.max(m, Math.abs(g)), 0);
  if (maxGrad < 1e-5) converged = true;

  return {
    modelKind: "truncated",
    beta,
    tau,
    sigma,
    sigma2: sigma * sigma,
    theta: [...beta, tau],
    ll: state.ll,
    grad: state.grad,
    maxGrad,
    oim: state.oim,
    eim: state.eim,
    scores: state.scores,
    censoring: { status: new Int8Array(n), nLeft: 0, nUncensored: n, nRight: 0, hasL: Number.isFinite(lowerLimit), hasU: Number.isFinite(upperLimit) },
    lowerLimit,
    upperLimit,
    iterations,
    converged,
    olsBenchmark: ols
  };
}

/* ============================================================================
 * 7. BINARY PROBIT & LOGIT (CASE-LEVEL) MLE
 * ============================================================================ */

function evalBinaryLink(eta, link) {
  if (link === "logit") {
    const clipped = Math.max(-35, Math.min(35, eta));
    const p = clipped >= 0 ? 1 / (1 + Math.exp(-clipped)) : Math.exp(clipped) / (1 + Math.exp(clipped));
    const logP = clipped >= 0 ? -Math.log1p(Math.exp(-clipped)) : clipped - Math.log1p(Math.exp(clipped));
    const logQ = clipped >= 0 ? -clipped - Math.log1p(Math.exp(-clipped)) : -Math.log1p(Math.exp(clipped));
    const dmu = Math.max(1e-15, p * (1 - p));
    return { p, logP, logQ, dmu };
  }
  // Probit
  const p = normalCDF(eta);
  const logP = logNormalCDF(eta);
  const logQ = logNormalSF(eta);
  const dmu = normalPDF(eta);
  return { p, logP, logQ, dmu };
}

function evalBinaryState(X, y01, weights, beta, link) {
  const n = X.length;
  const p = X[0].length;
  const grad = new Array(p).fill(0);
  const oim = zeros(p, p);
  const eim = zeros(p, p);
  const scores = Array.from({ length: n }, () => new Array(p));
  const probs = new Array(n);
  const etas = new Array(n);
  let ll = 0;

  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    const xi = X[i];
    const yi = y01[i];
    const eta = dot(xi, beta);
    etas[i] = eta;

    if (link === "logit") {
      const { p: mu, logP, logQ } = evalBinaryLink(eta, "logit");
      probs[i] = mu;
      ll += wi * (yi === 1 ? logP : logQ);
      const r = yi - mu;
      const v = Math.max(1e-15, mu * (1 - mu));
      for (let j = 0; j < p; j++) {
        scores[i][j] = r * xi[j];
        grad[j] += wi * scores[i][j];
        const wvx = wi * v * xi[j];
        for (let k = j; k < p; k++) {
          oim[j][k] += wvx * xi[k];
          eim[j][k] += wvx * xi[k];
        }
      }
    } else {
      // Exact Probit using tail-safe Mills ratios (never divides by 0)
      const mu = normalCDF(eta);
      probs[i] = mu;
      ll += wi * (yi === 1 ? logNormalCDF(eta) : logNormalSF(eta));

      const s1 = invMillsStats(eta);        // phi / Phi
      const s0 = upperInvMillsStats(eta);   // phi / (1 - Phi)

      const scoreFac = yi === 1 ? s1.lambda : -s0.lambdaU;
      const oimFac = yi === 1 ? s1.delta : s0.deltaU;
      // Expected Fisher weight: phi^2 / (Phi * (1 - Phi)) = lambda(eta) * lambdaU(eta)
      const eimFac = Math.min(1e6, s1.lambda * s0.lambdaU);

      for (let j = 0; j < p; j++) {
        scores[i][j] = scoreFac * xi[j];
        grad[j] += wi * scores[i][j];
        const wxi = wi * xi[j];
        for (let k = j; k < p; k++) {
          oim[j][k] += wxi * oimFac * xi[k];
          eim[j][k] += wxi * eimFac * xi[k];
        }
      }
    }
  }

  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) {
      oim[j][k] = oim[k][j];
      eim[j][k] = eim[k][j];
    }
  }

  return { ll, grad, oim, eim, scores, probs, etas };
}

/**
 * Fits Binary Probit or Binary Logit MLE via damped Newton-Raphson with separation detection.
 */
export function fitBinaryModel(X, y01, weights, options = {}) {
  const { link = "probit", maxIter = 60, tol = 1e-10 } = options;
  const n = X.length;
  const p = X[0].length;

  let beta = new Array(p).fill(0);
  // Smart intercept initialization if col 0 is constant 1
  const isCol0Const = X.every((row) => row[0] === 1);
  if (isCol0Const) {
    let wSum = 0;
    let wySum = 0;
    for (let i = 0; i < n; i++) {
      wSum += weights[i];
      wySum += weights[i] * y01[i];
    }
    const pBar = Math.min(1 - 1e-6, Math.max(1e-6, wySum / Math.max(1e-12, wSum)));
    beta[0] = link === "logit" ? Math.log(pBar / (1 - pBar)) : normalQuantile(pBar);
  }

  let state = evalBinaryState(X, y01, weights, beta, link);
  let converged = false;
  let iterations = 0;
  let separationWarning = false;

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    const maxG = state.grad.reduce((m, g) => Math.max(m, Math.abs(g)), 0);
    if (maxG < tol) {
      converged = true;
      break;
    }

    const step = solveSymmetricSafe(state.oim, state.grad);
    let alpha = 1.0;
    const maxStep = step.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    if (maxStep > 5) alpha = 5 / maxStep;

    let accepted = false;
    let nextBeta = beta;
    let nextState = state;

    for (let ls = 0; ls < 25; ls++) {
      const cBeta = beta.map((b, j) => b + alpha * step[j]);
      const cState = evalBinaryState(X, y01, weights, cBeta, link);
      if (Number.isFinite(cState.ll) && cState.ll >= state.ll - 1e-12) {
        nextBeta = cBeta;
        nextState = cState;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }

    if (!accepted) break;

    const llDiff = Math.abs(nextState.ll - state.ll);
    const paramDiff = Math.max(...nextBeta.map((b, j) => Math.abs(b - beta[j]) / (1 + Math.abs(beta[j]))));
    beta = nextBeta;
    state = nextState;

    if (beta.some((b) => Math.abs(b) > 25)) {
      separationWarning = true;
    }

    if (llDiff < tol * (1 + Math.abs(state.ll)) && paramDiff < 1e-8) {
      converged = true;
      break;
    }
  }

  const maxGrad = state.grad.reduce((m, g) => Math.max(m, Math.abs(g)), 0);
  if (maxGrad < 1e-5) converged = true;

  return {
    modelKind: "binary",
    link,
    beta,
    theta: [...beta],
    ll: state.ll,
    grad: state.grad,
    maxGrad,
    oim: state.oim,
    eim: state.eim,
    scores: state.scores,
    probs: state.probs,
    etas: state.etas,
    iterations,
    converged,
    separationWarning
  };
}

/* ============================================================================
 * 8. UNIFIED VARIANCE-COVARIANCE ESTIMATOR (OIM, EIM, HC0, HC1, CLUSTER)
 * ============================================================================ */

/**
 * Computes VCE matrix matching SPSS / STATA / EViews conventions.
 *  - vceType: "oim" | "eim" | "hc0" | "hc1" | "cluster"
 *  - weightType: "fweight" | "pweight"
 */
export function computeUnifiedVce(fitResult, options = {}) {
  const {
    vceType = "oim",
    weights,
    weightVar = null,
    weightType = "fweight",
    clusters = null
  } = options;

  const dim = fitResult.theta.length;
  const n = fitResult.scores.length;
  const effectiveVce =
    weightVar && weightType === "pweight" && (vceType === "oim" || vceType === "eim")
      ? "hc1"
      : vceType;

  if (effectiveVce === "oim") {
    return {
      vce: invertSymmetricSafe(fitResult.oim),
      vceLabel: "Conventional (Observed Information Matrix — OIM)",
      effectiveVce: "oim",
      nClusters: null
    };
  }
  if (effectiveVce === "eim") {
    return {
      vce: invertSymmetricSafe(fitResult.eim),
      vceLabel: "Expected Fisher Information (EIM)",
      effectiveVce: "eim",
      nClusters: null
    };
  }

  const bread = invertSymmetricSafe(fitResult.oim);
  const meat = zeros(dim, dim);
  const scores = fitResult.scores;
  const isFweight = !!weightVar && weightType === "fweight";

  let nClusters = null;
  let scaleFactor = 1.0;

  if (effectiveVce === "cluster" && clusters) {
    const clusterMap = new Map();
    for (let i = 0; i < n; i++) {
      const key = clusters[i];
      let acc = clusterMap.get(key);
      if (!acc) {
        acc = new Array(dim).fill(0);
        clusterMap.set(key, acc);
      }
      const wi = weights ? weights[i] : 1;
      for (let j = 0; j < dim; j++) acc[j] += wi * scores[i][j];
    }
    nClusters = clusterMap.size;
    for (const acc of clusterMap.values()) {
      for (let j = 0; j < dim; j++) {
        for (let k = j; k < dim; k++) meat[j][k] += acc[j] * acc[k];
      }
    }
    scaleFactor = nClusters > 1 ? nClusters / (nClusters - 1) : 1.0;
  } else {
    let nEff = 0;
    for (let i = 0; i < n; i++) {
      const wi = weights ? weights[i] : 1;
      nEff += isFweight ? wi : 1;
      const mult = isFweight ? wi : wi * wi;
      const si = scores[i];
      for (let j = 0; j < dim; j++) {
        for (let k = j; k < dim; k++) meat[j][k] += mult * si[j] * si[k];
      }
    }
    if (effectiveVce === "hc1") {
      scaleFactor = nEff > 1 ? nEff / (nEff - 1) : 1.0;
    }
  }

  for (let j = 0; j < dim; j++) {
    for (let k = 0; k < j; k++) meat[j][k] = meat[k][j];
  }

  const sand = matMul(matMul(bread, meat), bread);
  const vce = sand.map((row) => row.map((v) => v * scaleFactor));
  // Symmetrize
  for (let j = 0; j < dim; j++) {
    for (let k = j + 1; k < dim; k++) {
      const avg = 0.5 * (vce[j][k] + vce[k][j]);
      vce[j][k] = avg;
      vce[k][j] = avg;
    }
  }

  const labelMap = {
    hc0: "Robust Sandwich (Huber-White HC0)",
    hc1: weightVar && weightType === "pweight"
      ? "Robust Sandwich (pweight / Huber-White HC1)"
      : "Robust Sandwich (Huber-White HC1, N/(N-1))",
    cluster: `Cluster-Robust Sandwich (${nClusters} clusters, G/(G-1))`
  };

  return {
    vce,
    vceLabel: labelMap[effectiveVce] || "Robust Sandwich",
    effectiveVce,
    nClusters
  };
}

/* ============================================================================
 * 9. FIT METRICS, TYPE III LR TESTS & COLLINEARITY (GVIF)
 * ============================================================================ */

export function computeFitMetrics(fitFull, fitNull, design, vceInfo, inferenceMode = "asymptotic") {
  const llFull = fitFull.ll;
  const llNull = fitNull.ll;
  const kFull = fitFull.theta.length;
  const kNull = fitNull.theta.length;
  const dfModel = Math.max(1, kFull - kNull);
  const N = design.nEffective;

  const lrChi2 = Math.max(0, 2 * (llFull - llNull));
  const lrP = chiSquarePValue(lrChi2, dfModel);

  // Omnibus Wald test for all non-intercept regression coefficients
  const slopeIdx = [];
  design.colMeta.forEach((cm, idx) => {
    if (!cm.isIntercept) slopeIdx.push(idx);
  });
  let waldStat = null;
  let waldDf = slopeIdx.length;
  let waldP = null;
  let fStat = null;
  let fDf2 = null;
  let fP = null;

  if (slopeIdx.length > 0 && vceInfo?.vce) {
    const bSub = slopeIdx.map((i) => fitFull.beta[i]);
    const vSub = slopeIdx.map((i) => slopeIdx.map((j) => vceInfo.vce[i][j]));
    const vInv = invertSymmetricSafe(vSub);
    const tmp = matVecMul(vInv, bSub);
    waldStat = Math.max(0, dot(bSub, tmp));
    waldP = chiSquarePValue(waldStat, waldDf);

    if (inferenceMode === "small_sample") {
      fDf2 =
        vceInfo.effectiveVce === "cluster" && vceInfo.nClusters > 1
          ? vceInfo.nClusters - 1
          : Math.max(1, N - design.p);
      fStat = waldStat / waldDf;
      fP = fPValue(fStat, waldDf, fDf2);
    }
  }

  // Information Criteria
  const aic = -2 * llFull + 2 * kFull;
  const aicc = N > kFull + 1 ? aic + (2 * kFull * (kFull + 1)) / (N - kFull - 1) : null;
  const bic = -2 * llFull + kFull * Math.log(Math.max(1, N));
  const hqic = -2 * llFull + 2 * kFull * Math.log(Math.max(1, Math.log(Math.max(2, N))));

  // Pseudo R-squares
  const mcfaddenValid = llNull < 0;
  const mcfadden = mcfaddenValid ? 1 - llFull / llNull : null;
  const mcfaddenAdj = mcfaddenValid ? 1 - (llFull - kFull) / llNull : null;
  const coxSnell = 1 - Math.exp((2 * (llNull - llFull)) / Math.max(1, N));

  let nagelkerke = null;
  let mckelveyZavoina = null;
  let observedR2 = null;
  let efronR2 = null;

  if (fitFull.modelKind === "binary") {
    const r2Max = 1 - Math.exp((2 * llNull) / Math.max(1, N));
    nagelkerke = r2Max > 1e-12 ? coxSnell / r2Max : null;

    // McKelvey & Zavoina R2: Var(eta) / (Var(eta) + var_eps), var_eps = 1 (probit) or pi^2/3 (logit)
    const varEps = fitFull.link === "logit" ? (Math.PI * Math.PI) / 3 : 1.0;
    const varEta = weightedVariance(fitFull.etas, design.weights);
    mckelveyZavoina = varEta / (varEta + varEps);

    // Efron's R2
    let wSum = 0;
    let yBar = 0;
    const y01 = design.y01;
    for (let i = 0; i < design.n; i++) {
      wSum += design.weights[i];
      yBar += design.weights[i] * y01[i];
    }
    yBar /= wSum;
    let sse = 0;
    let sst = 0;
    for (let i = 0; i < design.n; i++) {
      sse += design.weights[i] * Math.pow(y01[i] - fitFull.probs[i], 2);
      sst += design.weights[i] * Math.pow(y01[i] - yBar, 2);
    }
    efronR2 = sst > 0 ? 1 - sse / sst : null;
  } else {
    // Tobit / Truncated: McKelvey-Zavoina R2 = Var(X*beta) / (Var(X*beta) + sigma^2)
    const eta = design.X.map((xi) => dot(xi, fitFull.beta));
    const varEta = weightedVariance(eta, design.weights);
    mckelveyZavoina = varEta / (varEta + fitFull.sigma2);

    // Observed Squared Correlation R2 between y and E[Y | X]
    const expY = design.X.map((xi) =>
      predictTobitQuantities(dot(xi, fitFull.beta), fitFull.sigma, fitFull.lowerLimit, fitFull.upperLimit, fitFull.modelKind).eObserved
    );
    const r = weightedCorrelation(design.yNum, expY, design.weights);
    observedR2 = Number.isFinite(r) ? r * r : null;
  }

  return {
    llNull,
    llFull,
    neg2LLNull: -2 * llNull,
    neg2LLFull: -2 * llFull,
    lrChi2,
    dfModel,
    lrP,
    waldStat,
    waldDf,
    waldP,
    fStat,
    fDf2,
    fP,
    aic,
    aicc,
    bic,
    hqic,
    mcfadden,
    mcfaddenAdj,
    mcfaddenValid,
    coxSnell,
    nagelkerke,
    mckelveyZavoina,
    observedR2,
    efronR2,
    kFull,
    kNull,
    nEffective: N
  };
}

function weightedVariance(arr, weights) {
  let wSum = 0;
  let mean = 0;
  for (let i = 0; i < arr.length; i++) {
    wSum += weights[i];
    mean += weights[i] * arr[i];
  }
  mean /= Math.max(1e-12, wSum);
  let ss = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - mean;
    ss += weights[i] * d * d;
  }
  return ss / Math.max(1e-12, wSum);
}

function weightedCorrelation(x, y, weights) {
  let wSum = 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < x.length; i++) {
    wSum += weights[i];
    mx += weights[i] * x[i];
    my += weights[i] * y[i];
  }
  mx /= wSum;
  my /= wSum;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < x.length; i++) {
    const dx = x[i] - mx;
    const dy = y[i] - my;
    sxy += weights[i] * dx * dy;
    sxx += weights[i] * dx * dx;
    syy += weights[i] * dy * dy;
  }
  const denom = Math.sqrt(sxx * syy);
  return denom > 0 ? sxy / denom : NaN;
}

/**
 * Computes Parameter Estimates table rows (supporting Asymptotic z/Wald or Small-Sample t/F).
 */
export function buildParameterRows(fitResult, design, vceInfo, options = {}) {
  const { ciLevel = 95, inferenceMode = "asymptotic" } = options;
  const alpha = 1 - ciLevel / 100;
  const vce = vceInfo.vce;
  const useT = fitResult.modelKind !== "binary" && inferenceMode === "small_sample";
  const dfT = useT
    ? vceInfo.effectiveVce === "cluster" && vceInfo.nClusters > 1
      ? vceInfo.nClusters - 1
      : Math.max(1, design.nEffective - design.p)
    : null;
  const crit = useT ? studentTQuantile(1 - alpha / 2, dfT) : normalQuantile(1 - alpha / 2);

  const rows = [];
  for (let j = 0; j < design.p; j++) {
    const est = fitResult.beta[j];
    const se = Math.sqrt(Math.max(0, vce[j][j]));
    const stat = se > 0 ? est / se : NaN;
    const wald = Number.isFinite(stat) ? stat * stat : NaN;
    const pval = Number.isFinite(stat)
      ? useT
        ? studentTPValueTwoTailed(stat, dfT)
        : chiSquarePValue(wald, 1)
      : NaN;
    rows.push({
      parameter: design.colMeta[j].colName,
      termId: design.colMeta[j].termId,
      isScale: false,
      estimate: est,
      se,
      stat,
      wald,
      df: useT ? dfT : 1,
      p: pval,
      ciLow: est - crit * se,
      ciHigh: est + crit * se,
      expB: fitResult.modelKind === "binary" && fitResult.link === "logit" ? Math.exp(est) : null
    });
  }

  // Scale parameters for Tobit / Truncated: Sigma, Var(e.Y), and Log(Sigma)
  if (fitResult.modelKind === "tobit" || fitResult.modelKind === "truncated") {
    const pIdx = design.p;
    const tau = fitResult.tau;
    const seTau = Math.sqrt(Math.max(0, vce[pIdx][pIdx]));
    const zTau = seTau > 0 ? tau / seTau : NaN;
    const wTau = Number.isFinite(zTau) ? zTau * zTau : NaN;
    const pTau = Number.isFinite(zTau)
      ? useT
        ? studentTPValueTwoTailed(zTau, dfT)
        : chiSquarePValue(wTau, 1)
      : NaN;

    const sigma = fitResult.sigma;
    const seSigma = sigma * seTau;
    const ciSigmaLow = Math.exp(tau - crit * seTau);
    const ciSigmaHigh = Math.exp(tau + crit * seTau);

    const sigma2 = fitResult.sigma2;
    const seSigma2 = 2 * sigma2 * seTau;
    const ciSigma2Low = Math.exp(2 * (tau - crit * seTau));
    const ciSigma2High = Math.exp(2 * (tau + crit * seTau));

    rows.push({
      parameter: "Sigma (Scale)",
      termId: "(Scale)",
      isScale: true,
      estimate: sigma,
      se: seSigma,
      stat: seSigma > 0 ? sigma / seSigma : NaN,
      wald: seSigma > 0 ? (sigma / seSigma) ** 2 : NaN,
      df: useT ? dfT : 1,
      p: null, // Scale > 0 boundary test is non-standard; p shown on Log(Sigma)
      ciLow: ciSigmaLow,
      ciHigh: ciSigmaHigh
    });
    rows.push({
      parameter: `Var(e.${design.dependentName || "Y"})`,
      termId: "(Scale)",
      isScale: true,
      estimate: sigma2,
      se: seSigma2,
      stat: null,
      wald: null,
      df: null,
      p: null,
      ciLow: ciSigma2Low,
      ciHigh: ciSigma2High
    });
    rows.push({
      parameter: "Log(Sigma)",
      termId: "(Scale)",
      isScale: true,
      estimate: tau,
      se: seTau,
      stat: zTau,
      wald: wTau,
      df: useT ? dfT : 1,
      p: pTau,
      ciLow: tau - crit * seTau,
      ciHigh: tau + crit * seTau
    });
  }

  return { rows, useT, dfT, crit };
}

/**
 * Type III Likelihood Ratio & Omnibus Wald Tests for Model Effects.
 */
export function computeTypeIIIEffects(fitFull, design, vceInfo, fitFn) {
  const results = [];
  const vce = vceInfo.vce;

  for (const tg of design.termGroups) {
    const idxs = tg.colIndices;
    if (idxs.length === 0) continue;

    // Wald Chi-Square
    const bSub = idxs.map((i) => fitFull.beta[i]);
    const vSub = idxs.map((i) => idxs.map((j) => vce[i][j]));
    const vInv = invertSymmetricSafe(vSub);
    const wald = Math.max(0, dot(bSub, matVecMul(vInv, bSub)));
    const waldP = chiSquarePValue(wald, idxs.length);

    // Type III LR Chi-Square (refit without this term's columns)
    let lrChi2 = null;
    let lrP = null;
    const dropSet = new Set(idxs);
    const keepCols = [];
    for (let j = 0; j < design.p; j++) {
      if (!dropSet.has(j)) keepCols.push(j);
    }

    if (keepCols.length > 0 && typeof fitFn === "function") {
      try {
        const Xred = design.X.map((row) => keepCols.map((j) => row[j]));
        const redFit = fitFn(Xred);
        if (redFit && Number.isFinite(redFit.ll)) {
          lrChi2 = Math.max(0, 2 * (fitFull.ll - redFit.ll));
          lrP = chiSquarePValue(lrChi2, idxs.length);
        }
      } catch (_) {
        lrChi2 = null;
        lrP = null;
      }
    }

    results.push({
      term: tg.termId,
      df: idxs.length,
      wald,
      waldP,
      lrChi2,
      lrP
    });
  }
  return results;
}

/**
 * Fox & Monette (1992) Generalized VIF (GVIF) from the information-weighted covariance matrix
 * of non-intercept regression parameters.
 */
export function computeModelGvif(design, vceInfo) {
  const slopeIdx = [];
  design.colMeta.forEach((cm, idx) => {
    if (!cm.isIntercept) slopeIdx.push(idx);
  });
  if (slopeIdx.length < 2) return [];

  // Extract correlation matrix of non-intercept parameter estimates
  const m = slopeIdx.length;
  const R = zeros(m, m);
  for (let a = 0; a < m; a++) {
    const ia = slopeIdx[a];
    const sa = Math.sqrt(Math.max(1e-18, vceInfo.vce[ia][ia]));
    for (let b = 0; b < m; b++) {
      const ib = slopeIdx[b];
      const sb = Math.sqrt(Math.max(1e-18, vceInfo.vce[ib][ib]));
      R[a][b] = vceInfo.vce[ia][ib] / (sa * sb);
    }
  }

  const detR = matrixDeterminant(R);
  const idxMap = new Map();
  slopeIdx.forEach((orig, pos) => idxMap.set(orig, pos));

  const out = [];
  for (const tg of design.termGroups) {
    const subPos = tg.colIndices.filter((i) => idxMap.has(i)).map((i) => idxMap.get(i));
    if (subPos.length === 0) continue;
    const compPos = [];
    for (let k = 0; k < m; k++) if (!subPos.includes(k)) compPos.push(k);

    let gvif = 1.0;
    if (compPos.length > 0 && detR > 1e-18) {
      const R11 = subPos.map((r) => subPos.map((c) => R[r][c]));
      const R22 = compPos.map((r) => compPos.map((c) => R[r][c]));
      const det11 = matrixDeterminant(R11);
      const det22 = matrixDeterminant(R22);
      gvif = Math.max(1.0, (det11 * det22) / detR);
    }
    const df = subPos.length;
    const gvifAdj = Math.pow(gvif, 1 / (2 * df));
    out.push({
      term: tg.termId,
      df,
      gvif,
      gvifAdj,
      equivVif: gvifAdj * gvifAdj,
      tolerance: 1 / (gvifAdj * gvifAdj)
    });
  }
  return out;
}

function matrixDeterminant(A) {
  const n = A.length;
  if (n === 1) return A[0][0];
  const M = cloneMatrix(A);
  let det = 1;
  for (let i = 0; i < n; i++) {
    let pivot = i;
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(M[r][i]) > Math.abs(M[pivot][i])) pivot = r;
    }
    if (Math.abs(M[pivot][i]) < 1e-15) return 0;
    if (pivot !== i) {
      const tmp = M[i];
      M[i] = M[pivot];
      M[pivot] = tmp;
      det = -det;
    }
    det *= M[i][i];
    for (let r = i + 1; r < n; r++) {
      const factor = M[r][i] / M[i][i];
      for (let c = i + 1; c < n; c++) M[r][c] -= factor * M[i][c];
    }
  }
  return det;
}

/* ============================================================================
 * 10. PREDICTIONS & MARGINAL EFFECTS (AME & MEM + DELTA-METHOD SE)
 *     Includes McDonald & Moffitt (1980) Decomposition for Tobit
 * ============================================================================ */

/**
 * Predicts key Tobit / Truncated quantities for a given linear index mu = X*beta and sigma.
 */
export function predictTobitQuantities(mu, sigma, L, U, modelKind = "tobit") {
  const hasL = Number.isFinite(L);
  const hasU = Number.isFinite(U);
  const zL = hasL ? (L - mu) / sigma : -Infinity;
  const zU = hasU ? (U - mu) / sigma : Infinity;
  const mom = truncatedNormalMoments(zL, zU);

  const eLatent = mu;
  const pUncensored = mom.p0;
  const eConditional = mu + sigma * mom.m1;

  if (modelKind === "truncated") {
    return {
      eLatent,
      pUncensored,
      eConditional,
      eObserved: eConditional,
      mmFraction: mom.variance
    };
  }

  const PhiL = hasL ? normalCDF(zL) : 0;
  const PhiU = hasU ? normalCDF(zU) : 1;
  const phiL = hasL ? normalPDF(zL) : 0;
  const phiU = hasU ? normalPDF(zU) : 0;

  let eObserved = mom.p0 * mu + sigma * (phiL - phiU);
  if (hasL) eObserved += L * PhiL;
  if (hasU) eObserved += U * (1 - PhiU);

  return {
    eLatent,
    pUncensored,
    eConditional,
    eObserved,
    mmFraction: mom.variance
  };
}

/**
 * Evaluates Marginal Effects vector (AME or MEM) for a given parameter vector theta.
 * Automatically differentiates continuous covariates and computes discrete contrasts for factors.
 */
function evalMarginalEffectVector(theta, design, fitMeta, mode = "ame") {
  const p = design.p;
  const beta = theta.slice(0, p);
  const sigma = fitMeta.modelKind === "binary" ? 1 : Math.exp(theta[p]);
  const n = design.n;
  const weights = design.weights;
  const sumW = design.sumWeights;

  // Determine evaluation rows for MEM (means of transformed covariates & base/mean indicators)
  const memCovMeans = {};
  for (const cv of design.covariates) {
    let acc = 0;
    for (let i = 0; i < n; i++) acc += weights[i] * design.covValues[cv][i];
    memCovMeans[cv] = acc / sumW;
  }

  // Helper to evaluate model outcome(s) given a design row xRow
  const outcomeFromRow = (xRow) => {
    const mu = dot(xRow, beta);
    if (fitMeta.modelKind === "binary") {
      return [evalBinaryLink(mu, fitMeta.link).p];
    }
    const q = predictTobitQuantities(mu, sigma, fitMeta.lowerLimit, fitMeta.upperLimit, fitMeta.modelKind);
    if (fitMeta.modelKind === "truncated") {
      return [q.eLatent, q.eConditional];
    }
    return [q.eLatent, q.eObserved, q.eConditional, q.pUncensored];
  };

  const nOutcomes = fitMeta.modelKind === "binary" ? 1 : fitMeta.modelKind === "truncated" ? 2 : 4;
  const items = [];

  // 1. Covariates (continuous derivative d(Outcome)/d(transformed X) via central difference on covariate)
  for (const cv of design.covariates) {
    const eps = 1e-5;
    const accum = new Array(nOutcomes).fill(0);

    if (mode === "ame") {
      for (let i = 0; i < n; i++) {
        const v0 = design.covValues[cv][i];
        const h = eps * Math.max(1, Math.abs(v0));
        const xPlus = design.evaluateRow(i, { [cv]: v0 + h });
        const xMinus = design.evaluateRow(i, { [cv]: v0 - h });
        const oPlus = outcomeFromRow(xPlus);
        const oMinus = outcomeFromRow(xMinus);
        for (let m = 0; m < nOutcomes; m++) {
          accum[m] += weights[i] * ((oPlus[m] - oMinus[m]) / (2 * h));
        }
      }
      for (let m = 0; m < nOutcomes; m++) accum[m] /= sumW;
    } else {
      // MEM: evaluate at weighted mean of X (for factors, use weighted average of design matrix columns)
      const h = eps * Math.max(1, Math.abs(memCovMeans[cv]));
      const xPlus = new Array(p).fill(0);
      const xMinus = new Array(p).fill(0);
      for (let i = 0; i < n; i++) {
        const rp = design.evaluateRow(i, { ...memCovMeans, [cv]: memCovMeans[cv] + h });
        const rm = design.evaluateRow(i, { ...memCovMeans, [cv]: memCovMeans[cv] - h });
        for (let j = 0; j < p; j++) {
          xPlus[j] += (weights[i] / sumW) * rp[j];
          xMinus[j] += (weights[i] / sumW) * rm[j];
        }
      }
      const oPlus = outcomeFromRow(xPlus);
      const oMinus = outcomeFromRow(xMinus);
      for (let m = 0; m < nOutcomes; m++) {
        accum[m] = (oPlus[m] - oMinus[m]) / (2 * h);
      }
    }

    const varLabel =
      design.covariateTransform === "log10"
        ? `log10(${cv})`
        : design.covariateTransform === "ln"
          ? `ln(${cv})`
          : cv;

    items.push({
      variable: varLabel,
      effectType: "Continuous (dy/dx)",
      values: accum
    });
  }

  // 2. Factors (discrete change vs reference level)
  for (const f of design.factors) {
    const fi = design.factorInfo[f];
    const refIdx = fi.contrast.refIndex ?? fi.levels.length - 1;
    const refLabel = fi.levelLabels[refIdx];

    for (let lv = 0; lv < fi.levels.length; lv++) {
      if (lv === refIdx) continue;
      const accum = new Array(nOutcomes).fill(0);

      if (mode === "ame") {
        for (let i = 0; i < n; i++) {
          const xLv = design.evaluateRow(i, { [f]: lv });
          const xRef = design.evaluateRow(i, { [f]: refIdx });
          const oLv = outcomeFromRow(xLv);
          const oRef = outcomeFromRow(xRef);
          for (let m = 0; m < nOutcomes; m++) accum[m] += weights[i] * (oLv[m] - oRef[m]);
        }
        for (let m = 0; m < nOutcomes; m++) accum[m] /= sumW;
      } else {
        const xLv = new Array(p).fill(0);
        const xRef = new Array(p).fill(0);
        for (let i = 0; i < n; i++) {
          const rLv = design.evaluateRow(i, { ...memCovMeans, [f]: lv });
          const rRef = design.evaluateRow(i, { ...memCovMeans, [f]: refIdx });
          for (let j = 0; j < p; j++) {
            xLv[j] += (weights[i] / sumW) * rLv[j];
            xRef[j] += (weights[i] / sumW) * rRef[j];
          }
        }
        const oLv = outcomeFromRow(xLv);
        const oRef = outcomeFromRow(xRef);
        for (let m = 0; m < nOutcomes; m++) accum[m] = oLv[m] - oRef[m];
      }

      items.push({
        variable: `${f} [${fi.levelLabels[lv]} vs ${refLabel}]`,
        effectType: "Discrete (Δ)",
        values: accum
      });
    }
  }

  return items;
}

/**
 * Computes AME or MEM along with Delta-Method Standard Errors, z/t statistics, p-values, and CIs.
 * For Tobit, also returns average McDonald-Moffitt decomposition shares.
 */
export function computeMarginalEffects(fitResult, design, vceInfo, options = {}) {
  const { mode = "ame", ciLevel = 95 } = options;
  const theta = fitResult.theta;
  const dim = theta.length;
  const vce = vceInfo.vce;
  const fitMeta = {
    modelKind: fitResult.modelKind,
    link: fitResult.link,
    lowerLimit: fitResult.lowerLimit,
    upperLimit: fitResult.upperLimit
  };

  const baseItems = evalMarginalEffectVector(theta, design, fitMeta, mode);
  if (baseItems.length === 0) {
    return { mode, outcomeLabels: [], rows: [], mmSummary: null };
  }

  const nItems = baseItems.length;
  const nOutcomes = baseItems[0].values.length;
  const totalFlat = nItems * nOutcomes;

  // Jacobian J (totalFlat x dim) via central finite differences in theta
  const J = zeros(totalFlat, dim);
  for (let d = 0; d < dim; d++) {
    const h = 1e-6 * Math.max(1, Math.abs(theta[d]));
    const tPlus = [...theta];
    const tMinus = [...theta];
    tPlus[d] += h;
    tMinus[d] -= h;
    const iPlus = evalMarginalEffectVector(tPlus, design, fitMeta, mode);
    const iMinus = evalMarginalEffectVector(tMinus, design, fitMeta, mode);
    for (let r = 0; r < nItems; r++) {
      for (let m = 0; m < nOutcomes; m++) {
        J[r * nOutcomes + m][d] = (iPlus[r].values[m] - iMinus[r].values[m]) / (2 * h);
      }
    }
  }

  // Delta-method variances: diag(J * VCE * J^T)
  const crit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  const outcomeLabels =
    fitMeta.modelKind === "binary"
      ? ["Pr(Y = Event | X)"]
      : fitMeta.modelKind === "truncated"
        ? ["Latent E[Y* | X]", "Truncated E[Y | L < Y < U, X]"]
        : [
            "Latent E[Y* | X]",
            "Unconditional E[Y | X]",
            "Conditional E[Y | Uncensored, X]",
            "Pr(Uncensored | X)"
          ];

  const rows = [];
  for (let r = 0; r < nItems; r++) {
    for (let m = 0; m < nOutcomes; m++) {
      const fIdx = r * nOutcomes + m;
      const jRow = J[fIdx];
      const vJ = matVecMul(vce, jRow);
      const varEst = Math.max(0, dot(jRow, vJ));
      const se = Math.sqrt(varEst);
      const est = baseItems[r].values[m];
      const z = se > 0 ? est / se : NaN;
      const pval = Number.isFinite(z) ? chiSquarePValue(z * z, 1) : NaN;
      rows.push({
        variable: baseItems[r].variable,
        effectType: baseItems[r].effectType,
        target: outcomeLabels[m],
        targetIdx: m,
        estimate: est,
        se,
        z,
        p: pval,
        ciLow: est - crit * se,
        ciHigh: est + crit * se
      });
    }
  }

  // Average McDonald-Moffitt decomposition summary for Tobit
  let mmSummary = null;
  if (fitMeta.modelKind === "tobit") {
    let avgFrac = 0;
    let avgProb = 0;
    for (let i = 0; i < design.n; i++) {
      const mu = dot(design.X[i], fitResult.beta);
      const q = predictTobitQuantities(mu, fitResult.sigma, fitMeta.lowerLimit, fitMeta.upperLimit, "tobit");
      avgFrac += design.weights[i] * q.mmFraction;
      avgProb += design.weights[i] * q.pUncensored;
    }
    avgFrac /= design.sumWeights;
    avgProb /= design.sumWeights;
    mmSummary = {
      avgUncensoredProb: avgProb,
      aboveLimitShare: avgFrac,
      thresholdCrossingShare: Math.max(0, 1 - avgFrac)
    };
  }

  return { mode, outcomeLabels, rows, mmSummary };
}
