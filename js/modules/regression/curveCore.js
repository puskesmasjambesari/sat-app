/**
 * js/modules/regression/curveCore.js
 * Shared Curve Estimation, SPSS Linearity Test (Compare Means -> Means),
 * Ramsey RESET Nonlinearity Test, and Multi-Curve SVG Overlay Engine.
 *
 * Parity Targets:
 * - IBM SPSS CURVEFIT (11 standard models, with/without constant, Delta Method SE)
 * - IBM SPSS MEANS /STATISTICS LINEARITY (ANOVA Combined/Linearity/Deviation + Eta)
 * - Original-Scale Goodness-of-Fit & Jacobian-Corrected AIC/BIC
 */

import {
  fPValue,
  studentTPValueTwoTailed
} from "../../core/math/distributions.js";

/* =========================================================================
   1. MODEL DEFINITIONS (SPSS CURVEFIT 11 MODELS)
   ========================================================================= */

export const CURVE_MODEL_DEFS = [
  { id: "linear",      name: "Linear",      color: "#1e40af", dash: "",       yTransform: "identity" },
  { id: "logarithmic", name: "Logarithmic", color: "#059669", dash: "",       yTransform: "identity" },
  { id: "inverse",     name: "Inverse",     color: "#d97706", dash: "6,3",    yTransform: "identity" },
  { id: "quadratic",   name: "Quadratic",   color: "#dc2626", dash: "",       yTransform: "identity" },
  { id: "cubic",       name: "Cubic",       color: "#7c3aed", dash: "8,4",    yTransform: "identity" },
  { id: "compound",    name: "Compound",    color: "#0891b2", dash: "4,3",    yTransform: "log"      },
  { id: "power",       name: "Power",       color: "#db2777", dash: "2,3",    yTransform: "log"      },
  { id: "scurve",      name: "S",           color: "#4f46e5", dash: "10,3,2,3", yTransform: "log"    },
  { id: "growth",      name: "Growth",      color: "#16a34a", dash: "5,2",    yTransform: "log"      },
  { id: "exponential", name: "Exponential", color: "#ea580c", dash: "3,2",    yTransform: "log"      },
  { id: "logistic",    name: "Logistic",    color: "#475569", dash: "7,3,2,3", yTransform: "logistic" }
];

export const CURVE_MODEL_MAP = Object.fromEntries(
  CURVE_MODEL_DEFS.map((m) => [m.id, m])
);

/* =========================================================================
   2. NUMERIC & HOUSEHOLDER QR LINEAR SOLVER
   ========================================================================= */

function meanArray(arr) {
  const n = arr.length;
  if (n === 0) return NaN;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += arr[i];
  return sum / n;
}

function sumSqCentered(arr, meanVal) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - meanVal;
    s += d * d;
  }
  return s;
}

function sumSqRaw(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  return s;
}

/**
 * Householder QR OLS solver for full-rank n x p matrix X (columns stored as array of Float64Array/number[]).
 * Returns { beta, covUnscaled, fitted, residuals, ssRes, rankDeficient }
 */
function solveOLSQR(cols, y) {
  const n = y.length;
  const p = cols.length;
  if (p === 0 || n <= p) {
    return { rankDeficient: true };
  }

  // Copy working matrix A (column-major) and rhs b
  const A = cols.map((col) => Float64Array.from(col));
  const b = Float64Array.from(y);

  // Householder QR factorization
  for (let k = 0; k < p; k++) {
    const col = A[k];
    let normSq = 0;
    for (let i = k; i < n; i++) normSq += col[i] * col[i];
    const norm = Math.sqrt(normSq);
    if (!Number.isFinite(norm) || norm <= 1e-13) {
      return { rankDeficient: true };
    }

    const alpha = col[k] >= 0 ? -norm : norm;
    const v0 = col[k] - alpha;
    // Build reflector vector v in-place (v[k] = 1, v[i] = col[i] / v0)
    const v = new Float64Array(n - k);
    v[0] = 1;
    let vNormSq = 1;
    for (let i = k + 1; i < n; i++) {
      const vi = col[i] / v0;
      v[i - k] = vi;
      vNormSq += vi * vi;
    }
    const tau = 2 / vNormSq;

    // Update column k directly
    col[k] = alpha;
    for (let i = k + 1; i < n; i++) col[i] = 0;

    // Apply reflector to remaining columns j = k+1 .. p-1
    for (let j = k + 1; j < p; j++) {
      const cj = A[j];
      let dot = 0;
      for (let i = k; i < n; i++) dot += v[i - k] * cj[i];
      const scale = tau * dot;
      for (let i = k; i < n; i++) cj[i] -= scale * v[i - k];
    }

    // Apply reflector to b
    let dotB = 0;
    for (let i = k; i < n; i++) dotB += v[i - k] * b[i];
    const scaleB = tau * dotB;
    for (let i = k; i < n; i++) b[i] -= scaleB * v[i - k];
  }

  // Check diagonal of R for rank deficiency
  let maxDiag = 0;
  for (let k = 0; k < p; k++) {
    const d = Math.abs(A[k][k]);
    if (d > maxDiag) maxDiag = d;
  }
  if (maxDiag <= 1e-13) return { rankDeficient: true };
  for (let k = 0; k < p; k++) {
    if (Math.abs(A[k][k]) <= 1e-10 * maxDiag) {
      return { rankDeficient: true };
    }
  }

  // Back-substitution for beta: R * beta = b[0..p-1]
  const beta = new Float64Array(p);
  for (let i = p - 1; i >= 0; i--) {
    let s = b[i];
    for (let j = i + 1; j < p; j++) s -= A[j][i] * beta[j];
    beta[i] = s / A[i][i];
  }

  // Invert upper triangular R -> Rinv (row-major p x p)
  const Rinv = Array.from({ length: p }, () => new Float64Array(p));
  for (let colIdx = 0; colIdx < p; colIdx++) {
    for (let i = colIdx; i >= 0; i--) {
      let s = i === colIdx ? 1 : 0;
      for (let j = i + 1; j <= colIdx; j++) {
        s -= A[j][i] * Rinv[j][colIdx];
      }
      Rinv[i][colIdx] = s / A[i][i];
    }
  }

  // (X'X)^-1 = Rinv * Rinv'
  const covUnscaled = Array.from({ length: p }, () => new Float64Array(p));
  for (let i = 0; i < p; i++) {
    for (let j = i; j < p; j++) {
      let s = 0;
      for (let k = Math.max(i, j); k < p; k++) {
        s += Rinv[i][k] * Rinv[j][k];
      }
      covUnscaled[i][j] = s;
      covUnscaled[j][i] = s;
    }
  }

  // Fitted values and residuals on original columns
  const fitted = new Float64Array(n);
  const residuals = new Float64Array(n);
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    let yh = 0;
    for (let j = 0; j < p; j++) yh += cols[j][i] * beta[j];
    fitted[i] = yh;
    const e = y[i] - yh;
    residuals[i] = e;
    ssRes += e * e;
  }

  return {
    beta: Array.from(beta),
    covUnscaled: covUnscaled.map((r) => Array.from(r)),
    fitted: Array.from(fitted),
    residuals: Array.from(residuals),
    ssRes,
    rankDeficient: false
  };
}

/**
 * Checks whether candidate column `cand` is linearly independent of `basisCols`
 * using modified Gram-Schmidt projection.
 */
function isLinearlyIndependent(basisCols, cand, tol = 1e-10) {
  const n = cand.length;
  const v = Float64Array.from(cand);
  let origNormSq = 0;
  for (let i = 0; i < n; i++) origNormSq += v[i] * v[i];
  if (!Number.isFinite(origNormSq) || origNormSq <= 1e-24) return false;

  // Orthonormalize basis first
  const ortho = [];
  for (let b = 0; b < basisCols.length; b++) {
    const q = Float64Array.from(basisCols[b]);
    for (let j = 0; j < ortho.length; j++) {
      let dot = 0;
      for (let i = 0; i < n; i++) dot += q[i] * ortho[j][i];
      for (let i = 0; i < n; i++) q[i] -= dot * ortho[j][i];
    }
    let qNormSq = 0;
    for (let i = 0; i < n; i++) qNormSq += q[i] * q[i];
    const qNorm = Math.sqrt(qNormSq);
    if (qNorm > 1e-13) {
      for (let i = 0; i < n; i++) q[i] /= qNorm;
      ortho.push(q);
    }
  }

  // Orthogonalize v against ortho (two passes for stability)
  for (let pass = 0; pass < 2; pass++) {
    for (let j = 0; j < ortho.length; j++) {
      let dot = 0;
      for (let i = 0; i < n; i++) dot += v[i] * ortho[j][i];
      for (let i = 0; i < n; i++) v[i] -= dot * ortho[j][i];
    }
  }

  let remNormSq = 0;
  for (let i = 0; i < n; i++) remNormSq += v[i] * v[i];
  return (remNormSq / origNormSq) > tol * tol;
}

/**
 * Computes raw-scale tolerance (1 - R^2) of each predictor column against the others,
 * purely for diagnostic notification when uncentered polynomial collinearity exceeds SPSS 1e-4 limit.
 */
function computeMinRawTolerance(predictorCols, includeConstant) {
  const k = predictorCols.length;
  if (k <= 1) return 1;
  const n = predictorCols[0].length;
  let minTol = 1;
  for (let j = 0; j < k; j++) {
    const target = predictorCols[j];
    const others = [];
    if (includeConstant) others.push(new Float64Array(n).fill(1));
    for (let m = 0; m < k; m++) {
      if (m !== j) others.push(predictorCols[m]);
    }
    const fit = solveOLSQR(others, target);
    if (fit.rankDeficient) return 0;
    const ssTot = includeConstant ? sumSqCentered(target, meanArray(target)) : sumSqRaw(target);
    if (ssTot <= 0) return 0;
    const tol = Math.max(0, fit.ssRes / ssTot);
    if (tol < minTol) minTol = tol;
  }
  return minTol;
}

/**
 * Matrix multiplication A (m x k) * B (k x n)
 */
function matMulSmall(A, B) {
  const m = A.length;
  const k = B.length;
  const n = B[0].length;
  const out = Array.from({ length: m }, () => new Array(n).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let r = 0; r < k; r++) s += A[i][r] * B[r][j];
      out[i][j] = s;
    }
  }
  return out;
}

function transposeSmall(A) {
  const m = A.length;
  const n = A[0].length;
  const out = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) out[j][i] = A[i][j];
  }
  return out;
}

/* =========================================================================
   3. CURVE PREDICTION & EQUATION FORMATTING
   ========================================================================= */

/**
 * Evaluates a fitted curve model on the original Y scale at scalar xVal.
 * Returns NaN when xVal is outside model domain or evaluation overflows.
 */
export function predictCurveY(modelId, rawParams, xVal, options = {}) {
  const { includeConstant = true, upperBound = null } = options;
  if (!Number.isFinite(xVal)) return NaN;

  const a0 = includeConstant ? (rawParams.a0 ?? 0) : 0;
  const a1 = rawParams.a1 ?? 0;
  const a2 = rawParams.a2 ?? 0;
  const a3 = rawParams.a3 ?? 0;

  let val = NaN;
  switch (modelId) {
    case "linear":
      val = a0 + a1 * xVal;
      break;
    case "logarithmic":
      if (xVal <= 0) return NaN;
      val = a0 + a1 * Math.log(xVal);
      break;
    case "inverse":
      if (Math.abs(xVal) < 1e-12) return NaN;
      val = a0 + a1 / xVal;
      break;
    case "quadratic":
      val = a0 + a1 * xVal + a2 * xVal * xVal;
      break;
    case "cubic":
      val = a0 + a1 * xVal + a2 * xVal * xVal + a3 * xVal * xVal * xVal;
      break;
    case "compound":
    case "growth":
    case "exponential": {
      const lin = a0 + a1 * xVal;
      if (lin > 700 || lin < -700) return NaN;
      val = Math.exp(lin);
      break;
    }
    case "power": {
      if (xVal <= 0) return NaN;
      const lin = a0 + a1 * Math.log(xVal);
      if (lin > 700 || lin < -700) return NaN;
      val = Math.exp(lin);
      break;
    }
    case "scurve": {
      if (Math.abs(xVal) < 1e-12) return NaN;
      const lin = a0 + a1 / xVal;
      if (lin > 700 || lin < -700) return NaN;
      val = Math.exp(lin);
      break;
    }
    case "logistic": {
      const lin = a0 + a1 * xVal;
      if (lin > 700 || lin < -700) return NaN;
      const invU = (upperBound !== null && Number.isFinite(upperBound) && upperBound > 0)
        ? 1 / upperBound
        : 0;
      const denom = invU + Math.exp(lin);
      if (denom <= 0 || !Number.isFinite(denom)) return NaN;
      val = 1 / denom;
      break;
    }
    default:
      return NaN;
  }

  return Number.isFinite(val) ? val : NaN;
}

function fmtNumEq(v, decimals = 4) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "0";
  const absV = Math.abs(v);
  if (absV > 0 && (absV < 1e-4 || absV >= 1e7)) {
    return v.toExponential(3);
  }
  return v.toFixed(decimals);
}

function signedTerm(v, expr, isFirst = false) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "";
  const absStr = fmtNumEq(Math.abs(v));
  if (isFirst) {
    return (v < 0 ? "-" : "") + absStr + expr;
  }
  return (v < 0 ? " - " : " + ") + absStr + expr;
}

/**
 * Formats an exact mathematical equation string Y = f(X) using SPSS back-transformed parameters.
 */
export function formatCurveEquation(modelId, spssParams, options = {}) {
  const {
    includeConstant = true,
    upperBound = null,
    xName = "X",
    yName = "Y"
  } = options;
  const { b0, b1, b2, b3 } = spssParams;
  const x = xName;

  switch (modelId) {
    case "linear": {
      const rhs = includeConstant
        ? `${fmtNumEq(b0)}${signedTerm(b1, ` * ${x}`)}`
        : signedTerm(b1, ` * ${x}`, true);
      return `${yName} = ${rhs}`;
    }
    case "logarithmic": {
      const rhs = includeConstant
        ? `${fmtNumEq(b0)}${signedTerm(b1, ` * ln(${x})`)}`
        : signedTerm(b1, ` * ln(${x})`, true);
      return `${yName} = ${rhs}`;
    }
    case "inverse": {
      const rhs = includeConstant
        ? `${fmtNumEq(b0)}${signedTerm(b1, ` / ${x}`)}`
        : signedTerm(b1, ` / ${x}`, true);
      return `${yName} = ${rhs}`;
    }
    case "quadratic": {
      let rhs = includeConstant ? fmtNumEq(b0) : "";
      let first = !includeConstant;
      if (b1 !== null) { rhs += signedTerm(b1, ` * ${x}`, first); first = false; }
      if (b2 !== null) { rhs += signedTerm(b2, ` * ${x}^2`, first); }
      return `${yName} = ${rhs}`;
    }
    case "cubic": {
      let rhs = includeConstant ? fmtNumEq(b0) : "";
      let first = !includeConstant;
      if (b1 !== null) { rhs += signedTerm(b1, ` * ${x}`, first); first = false; }
      if (b2 !== null) { rhs += signedTerm(b2, ` * ${x}^2`, first); first = false; }
      if (b3 !== null) { rhs += signedTerm(b3, ` * ${x}^3`, first); }
      return `${yName} = ${rhs}`;
    }
    case "compound": {
      const b1Str = fmtNumEq(b1);
      return includeConstant
        ? `${yName} = ${fmtNumEq(b0)} * (${b1Str}^${x})`
        : `${yName} = ${b1Str}^${x}`;
    }
    case "power": {
      const b1Str = fmtNumEq(b1);
      return includeConstant
        ? `${yName} = ${fmtNumEq(b0)} * (${x}^${b1Str})`
        : `${yName} = ${x}^${b1Str}`;
    }
    case "scurve": {
      const rhs = includeConstant
        ? `${fmtNumEq(b0)}${signedTerm(b1, ` / ${x}`)}`
        : signedTerm(b1, ` / ${x}`, true);
      return `${yName} = exp(${rhs})`;
    }
    case "growth": {
      const rhs = includeConstant
        ? `${fmtNumEq(b0)}${signedTerm(b1, ` * ${x}`)}`
        : signedTerm(b1, ` * ${x}`, true);
      return `${yName} = exp(${rhs})`;
    }
    case "exponential": {
      const expPart = `exp(${fmtNumEq(b1)} * ${x})`;
      return includeConstant
        ? `${yName} = ${fmtNumEq(b0)} * ${expPart}`
        : `${yName} = ${expPart}`;
    }
    case "logistic": {
      const hasU = upperBound !== null && Number.isFinite(upperBound) && upperBound > 0;
      const uPart = hasU ? `(1 / ${fmtNumEq(upperBound, 3)}) + ` : "";
      const b1Str = fmtNumEq(b1);
      const prod = includeConstant
        ? `${fmtNumEq(b0)} * (${b1Str}^${x})`
        : `(${b1Str}^${x})`;
      return `${yName} = 1 / (${uPart}${prod})`;
    }
    default:
      return "";
  }
}

/* =========================================================================
   4. CORE SINGLE-MODEL ESTIMATION (EXACT SPSS CURVEFIT PARITY)
   ========================================================================= */

/**
 * Fits a single SPSS Curve Estimation model.
 *
 * @param {string} modelId - One of CURVE_MODEL_DEFS ids
 * @param {number[]} xArr - Clean numeric predictor vector
 * @param {number[]} yArr - Clean numeric dependent vector
 * @param {Object} options - { includeConstant, upperBound, xName, yName }
 */
export function fitCurveModel(modelId, xArr, yArr, options = {}) {
  const def = CURVE_MODEL_MAP[modelId];
  if (!def) {
    return { modelId, modelName: modelId, valid: false, skipReason: "Unknown model identifier." };
  }

  const {
    includeConstant = true,
    upperBound = null,
    xName = "X",
    yName = "Y"
  } = options;

  const n = xArr.length;
  const hasFiniteU = upperBound !== null && Number.isFinite(upperBound) && upperBound > 0;

  // --- Domain Checks (SPSS exact: evaluated on full listwise sample) ---
  let minX = Infinity;
  let hasZeroX = false;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    const xv = xArr[i];
    const yv = yArr[i];
    if (xv < minX) minX = xv;
    if (xv === 0) hasZeroX = true;
    if (yv < minY) minY = yv;
    if (yv > maxY) maxY = yv;
  }

  if ((modelId === "logarithmic" || modelId === "power") && minX <= 0) {
    return {
      modelId,
      modelName: def.name,
      valid: false,
      skipReason: `${def.name} model cannot be estimated because ${xName} contains non-positive values (<= 0).`
    };
  }
  if ((modelId === "inverse" || modelId === "scurve") && hasZeroX) {
    return {
      modelId,
      modelName: def.name,
      valid: false,
      skipReason: `${def.name} model cannot be estimated because ${xName} contains zero values (= 0).`
    };
  }
  if (def.yTransform !== "identity" && minY <= 0) {
    return {
      modelId,
      modelName: def.name,
      valid: false,
      skipReason: `${def.name} model cannot be estimated because ${yName} contains non-positive values (<= 0).`
    };
  }
  if (modelId === "logistic" && hasFiniteU && upperBound <= maxY) {
    return {
      modelId,
      modelName: def.name,
      valid: false,
      skipReason: `Logistic model requires Upper Bound (${upperBound}) strictly greater than max(${yName}) = ${maxY}.`
    };
  }

  // --- Build Transformed Dependent Variable y* & Jacobian sum ---
  const yWork = new Array(n);
  let jacobianSum = 0;
  if (def.yTransform === "identity") {
    for (let i = 0; i < n; i++) yWork[i] = yArr[i];
    jacobianSum = 0;
  } else if (def.yTransform === "log") {
    for (let i = 0; i < n; i++) {
      const ly = Math.log(yArr[i]);
      yWork[i] = ly;
      jacobianSum -= ly;
    }
  } else if (def.yTransform === "logistic") {
    const invU = hasFiniteU ? 1 / upperBound : 0;
    for (let i = 0; i < n; i++) {
      const yv = yArr[i];
      const arg = (1 / yv) - invU;
      if (arg <= 0 || !Number.isFinite(arg)) {
        return {
          modelId,
          modelName: def.name,
          valid: false,
          skipReason: `Logistic transformation failed for ${yName} at value ${yv}.`
        };
      }
      yWork[i] = Math.log(arg);
      // |d/dy ln(1/y - 1/u)| = 1 / (y * (1 - y/u))
      const jacFactor = hasFiniteU ? yv * (1 - yv / upperBound) : yv;
      jacobianSum -= Math.log(jacFactor);
    }
  }

  // --- Build Working Design Matrix (with exact centering/scaling for polynomials) ---
  const isPoly = modelId === "quadratic" || modelId === "cubic";
  const maxDegree = modelId === "cubic" ? 3 : (modelId === "quadratic" ? 2 : 1);

  let rawPredictors = []; // Original-scale predictor vectors (without constant)
  let rawPredLabels = [];
  let rawPredSlots = [];  // Which b-slot (1, 2, or 3) each predictor fills
  let omittedTerms = [];
  let collinearityWarning = null;

  let betaRaw = [];
  let covUnscaledRaw = [];
  let fittedWork = [];
  let residualsWork = [];
  let ssRes = 0;

  if (isPoly) {
    // Prepare raw polynomial vectors for standardized beta & tolerance check
    const rawAllCols = [];
    const rawAllLabels = [xName, `${xName} ** 2`, `${xName} ** 3`];
    for (let deg = 1; deg <= maxDegree; deg++) {
      const col = new Array(n);
      for (let i = 0; i < n; i++) col[i] = Math.pow(xArr[i], deg);
      rawAllCols.push(col);
    }

    if (includeConstant) {
      // Exact centering & scaling z = (x - meanX) / sdX
      const mx = meanArray(xArr);
      const sdX = Math.sqrt(sumSqCentered(xArr, mx) / n) || 1;
      const z = xArr.map((v) => (v - mx) / sdX);

      const basis = [new Array(n).fill(1)];
      let effDegree = 0;
      for (let deg = 1; deg <= maxDegree; deg++) {
        const cand = z.map((zv) => Math.pow(zv, deg));
        if (isLinearlyIndependent(basis, cand, 1e-10)) {
          basis.push(cand);
          effDegree = deg;
          rawPredictors.push(rawAllCols[deg - 1]);
          rawPredLabels.push(rawAllLabels[deg - 1]);
          rawPredSlots.push(deg);
        } else {
          omittedTerms.push(rawAllLabels[deg - 1]);
        }
      }

      if (effDegree === 0 || n <= basis.length) {
        return {
          modelId,
          modelName: def.name,
          valid: false,
          skipReason: `${def.name} model cannot be estimated due to insufficient distinct values of ${xName} or observations.`
        };
      }

      const qrRes = solveOLSQR(basis, yWork);
      if (qrRes.rankDeficient) {
        return {
          modelId,
          modelName: def.name,
          valid: false,
          skipReason: `${def.name} model matrix is singular.`
        };
      }

      // Exact binomial back-transform matrix T: b_orig = T * gamma_z
      // z = a + d*x, where a = -mx/sdX, d = 1/sdX
      const a = -mx / sdX;
      const d = 1 / sdX;
      const pEff = effDegree + 1;
      const T = Array.from({ length: pEff }, () => new Array(pEff).fill(0));
      // Column j of T holds coefficients of (a + d*x)^j in basis [1, x, x^2, x^3]
      const binom = [
        [1],
        [1, 1],
        [1, 2, 1],
        [1, 3, 3, 1]
      ];
      for (let j = 0; j < pEff; j++) {
        for (let r = 0; r <= j; r++) {
          T[r][j] = binom[j][r] * Math.pow(a, j - r) * Math.pow(d, r);
        }
      }

      betaRaw = new Array(pEff).fill(0);
      for (let r = 0; r < pEff; r++) {
        let s = 0;
        for (let j = 0; j < pEff; j++) s += T[r][j] * qrRes.beta[j];
        betaRaw[r] = s;
      }

      covUnscaledRaw = matMulSmall(matMulSmall(T, qrRes.covUnscaled), transposeSmall(T));
      fittedWork = qrRes.fitted;
      residualsWork = qrRes.residuals;
      ssRes = qrRes.ssRes;
    } else {
      // No constant: scale each retained power column independently by its RMS
      const basisScaled = [];
      const scales = [];
      for (let deg = 1; deg <= maxDegree; deg++) {
        const col = rawAllCols[deg - 1];
        const rms = Math.sqrt(sumSqRaw(col) / n);
        if (rms > 1e-13) {
          const scaled = col.map((v) => v / rms);
          if (isLinearlyIndependent(basisScaled, scaled, 1e-10)) {
            basisScaled.push(scaled);
            scales.push(rms);
            rawPredictors.push(col);
            rawPredLabels.push(rawAllLabels[deg - 1]);
            rawPredSlots.push(deg);
          } else {
            omittedTerms.push(rawAllLabels[deg - 1]);
          }
        } else {
          omittedTerms.push(rawAllLabels[deg - 1]);
        }
      }

      if (basisScaled.length === 0 || n <= basisScaled.length) {
        return {
          modelId,
          modelName: def.name,
          valid: false,
          skipReason: `${def.name} model cannot be estimated due to insufficient variation or observations.`
        };
      }

      const qrRes = solveOLSQR(basisScaled, yWork);
      if (qrRes.rankDeficient) {
        return {
          modelId,
          modelName: def.name,
          valid: false,
          skipReason: `${def.name} model matrix is singular.`
        };
      }

      const pEff = basisScaled.length;
      betaRaw = qrRes.beta.map((g, idx) => g / scales[idx]);
      covUnscaledRaw = Array.from({ length: pEff }, (_, i) =>
        Array.from({ length: pEff }, (__, j) => qrRes.covUnscaled[i][j] / (scales[i] * scales[j]))
      );
      fittedWork = qrRes.fitted;
      residualsWork = qrRes.residuals;
      ssRes = qrRes.ssRes;
    }

    // Check if uncentered raw tolerance < 1e-4 (informational notice for SPSS comparison)
    if (rawPredictors.length > 1) {
      const minRawTol = computeMinRawTolerance(rawPredictors, includeConstant);
      if (minRawTol < 1e-4) {
        collinearityWarning = `${def.name} model exhibits high raw-scale polynomial collinearity (min tolerance = ${minRawTol.toExponential(2)} < 1e-4); exact centered-QR estimation was used, whereas SPSS default tolerance may omit a term.`;
      }
    }
  } else {
    // Non-polynomial single-predictor models
    let xCol;
    let xLabel;
    if (modelId === "logarithmic" || modelId === "power") {
      xCol = xArr.map((v) => Math.log(v));
      xLabel = `ln(${xName})`;
    } else if (modelId === "inverse" || modelId === "scurve") {
      xCol = xArr.map((v) => 1 / v);
      xLabel = `1 / ${xName}`;
    } else {
      xCol = xArr.slice();
      xLabel = xName;
    }

    rawPredictors = [xCol];
    rawPredLabels = [xLabel];
    rawPredSlots = [1];

    const pReq = includeConstant ? 2 : 1;
    if (n <= pReq) {
      return {
        modelId,
        modelName: def.name,
        valid: false,
        skipReason: `${def.name} model requires at least ${pReq + 1} valid observations (found ${n}).`
      };
    }

    const designCols = includeConstant
      ? [new Array(n).fill(1), xCol]
      : [xCol];

    const qrRes = solveOLSQR(designCols, yWork);
    if (qrRes.rankDeficient) {
      return {
        modelId,
        modelName: def.name,
        valid: false,
        skipReason: `${def.name} model cannot be estimated because predictor ${xLabel} has zero variance.`
      };
    }

    betaRaw = qrRes.beta;
    covUnscaledRaw = qrRes.covUnscaled;
    fittedWork = qrRes.fitted;
    residualsWork = qrRes.residuals;
    ssRes = qrRes.ssRes;
  }

  // --- Working-Scale ANOVA & Model Summary (SPSS exact with/without constant) ---
  const p = betaRaw.length; // Total parameters (including constant if present)
  const df1 = includeConstant ? (p - 1) : p;
  const df2 = n - p;
  const dfTot = includeConstant ? (n - 1) : n;

  const yWorkMean = meanArray(yWork);
  const ssTot = includeConstant
    ? sumSqCentered(yWork, yWorkMean)
    : sumSqRaw(yWork);
  const ssReg = Math.max(0, ssTot - ssRes);

  const msReg = df1 > 0 ? ssReg / df1 : NaN;
  const msRes = df2 > 0 ? ssRes / df2 : NaN;
  const see = msRes >= 0 ? Math.sqrt(msRes) : NaN;

  const r2 = ssTot > 0 ? Math.min(1, Math.max(0, ssReg / ssTot)) : 0;
  const r = Math.sqrt(r2);
  const adjR2 = df2 > 0
    ? 1 - (1 - r2) * (dfTot / df2)
    : NaN;

  let fStat = NaN;
  let fSig = NaN;
  if (df1 > 0 && df2 > 0) {
    if (msRes > 0) {
      fStat = msReg / msRes;
      fSig = fPValue(fStat, df1, df2);
    } else if (msReg > 0) {
      fStat = Infinity;
      fSig = 0;
    }
  }

  // --- Raw OLS Parameters & Standard Errors ---
  const seRaw = covUnscaledRaw.map((row, idx) => Math.sqrt(Math.max(0, msRes * row[idx])));

  // Map raw OLS estimates into slot structure { a0, a1, a2, a3 }
  const rawParams = { a0: includeConstant ? betaRaw[0] : 0, a1: null, a2: null, a3: null };
  const predStartIdx = includeConstant ? 1 : 0;
  for (let i = 0; i < rawPredSlots.length; i++) {
    rawParams[`a${rawPredSlots[i]}`] = betaRaw[predStartIdx + i];
  }

  // --- SPSS Back-Transformation & Coefficients Table (Delta Method SE) ---
  const expConstModels = new Set(["compound", "power", "exponential", "logistic"]);
  const expSlopeModels = new Set(["compound", "logistic"]);
  const expConst = expConstModels.has(modelId);
  const expSlope = expSlopeModels.has(modelId);

  const spssParams = { b0: null, b1: null, b2: null, b3: null };
  const coefficients = [];

  // Predictor rows first (matching SPSS Coefficients table ordering)
  const yScaleDenom = includeConstant
    ? Math.sqrt(sumSqCentered(yWork, yWorkMean))
    : Math.sqrt(sumSqRaw(yWork));

  for (let i = 0; i < rawPredSlots.length; i++) {
    const idx = predStartIdx + i;
    const slotNum = rawPredSlots[i];
    const aVal = betaRaw[idx];
    const seA = seRaw[idx];
    const xCol = rawPredictors[i];

    const xScaleNum = includeConstant
      ? Math.sqrt(sumSqCentered(xCol, meanArray(xCol)))
      : Math.sqrt(sumSqRaw(xCol));
    const stdBeta = yScaleDenom > 0 ? aVal * (xScaleNum / yScaleDenom) : null;

    let bVal = aVal;
    let seVal = seA;
    if (expSlope) {
      bVal = Math.exp(aVal);
      seVal = bVal * seA;
    }

    const tVal = seVal > 0 ? bVal / seVal : (bVal !== 0 ? Infinity : 0);
    const pVal = Number.isFinite(tVal) && df2 > 0
      ? studentTPValueTwoTailed(Math.abs(tVal), df2)
      : (tVal === Infinity ? 0 : NaN);

    spssParams[`b${slotNum}`] = bVal;
    coefficients.push({
      term: rawPredLabels[i],
      b: bVal,
      se: seVal,
      beta: stdBeta,
      t: tVal,
      sig: pVal
    });
  }

  // Constant row (placed last, matching SPSS Coefficients table)
  if (includeConstant) {
    const a0 = betaRaw[0];
    const seA0 = seRaw[0];
    let b0 = a0;
    let se0 = seA0;
    if (expConst) {
      b0 = Math.exp(a0);
      se0 = b0 * seA0;
    }
    const t0 = se0 > 0 ? b0 / se0 : (b0 !== 0 ? Infinity : 0);
    const p0 = Number.isFinite(t0) && df2 > 0
      ? studentTPValueTwoTailed(Math.abs(t0), df2)
      : (t0 === Infinity ? 0 : NaN);

    spssParams.b0 = b0;
    coefficients.push({
      term: "(Constant)",
      b: b0,
      se: se0,
      beta: null,
      t: t0,
      sig: p0
    });
  }

  // --- Original-Scale Fit Metrics & Jacobian-Corrected AIC / BIC ---
  const yOrigMean = meanArray(yArr);
  const ssTotOrig = sumSqCentered(yArr, yOrigMean);
  let sseOrig = 0;
  let saeOrig = 0;
  let apeSum = 0;
  let mapeValid = true;
  let origPredictValid = true;

  for (let i = 0; i < n; i++) {
    const yHat = predictCurveY(modelId, rawParams, xArr[i], { includeConstant, upperBound });
    if (!Number.isFinite(yHat)) {
      origPredictValid = false;
      break;
    }
    const err = yArr[i] - yHat;
    sseOrig += err * err;
    saeOrig += Math.abs(err);
    if (yArr[i] === 0) {
      mapeValid = false;
    } else if (mapeValid) {
      apeSum += Math.abs(err / yArr[i]);
    }
  }

  const rmse = origPredictValid ? Math.sqrt(sseOrig / n) : null;
  const mae = origPredictValid ? saeOrig / n : null;
  const mape = (origPredictValid && mapeValid) ? (100 * apeSum / n) : null;
  const origR2 = (origPredictValid && ssTotOrig > 0)
    ? (1 - sseOrig / ssTotOrig)
    : null;

  // Jacobian-corrected Log-Likelihood, AIC, BIC (comparable across all 11 models)
  let logLikOrig = null;
  let aic = null;
  let bic = null;
  if (ssRes > 0) {
    const sigma2ML = ssRes / n;
    logLikOrig = -0.5 * n * (Math.log(2 * Math.PI) + 1 + Math.log(sigma2ML)) + jacobianSum;
    const kML = p + 1; // p regression parameters + sigma^2
    aic = -2 * logLikOrig + 2 * kML;
    bic = -2 * logLikOrig + kML * Math.log(n);
  }

  const equation = formatCurveEquation(modelId, spssParams, {
    includeConstant,
    upperBound,
    xName,
    yName
  });

  return {
    modelId,
    modelName: def.name,
    color: def.color,
    dash: def.dash,
    yTransform: def.yTransform,
    valid: true,
    n,
    p,
    r,
    r2,
    adjR2,
    see,
    f: fStat,
    df1,
    df2,
    dfTot,
    sig: fSig,
    ssReg,
    ssRes,
    ssTot,
    msReg,
    msRes,
    spssParams,
    rawParams,
    coefficients,
    equation,
    originalScale: {
      r2: origR2,
      rmse,
      mae,
      mape,
      logLik: logLikOrig,
      aic,
      bic
    },
    omittedTerms,
    collinearityWarning
  };
}

/**
 * Fits all requested Curve Estimation models for a single (x, y) pair.
 */
export function fitAllCurves(modelIds, xArr, yArr, options = {}) {
  const results = [];
  for (const id of modelIds) {
    results.push(fitCurveModel(id, xArr, yArr, options));
  }
  return results;
}

/* =========================================================================
   5. SPSS LINEARITY TEST (COMPARE MEANS -> MEANS /STATISTICS LINEARITY)
   ========================================================================= */

/**
 * Computes the exact SPSS Compare Means -> Means Test for Linearity
 * (ANOVA Table: Between Groups [Combined, Linearity, Deviation from Linearity],
 * Within Groups, Total; plus Measures of Association: R, R^2, Eta, Eta^2).
 *
 * @param {number[]} xArr
 * @param {number[]} yArr
 */
export function computeSpssLinearityTest(xArr, yArr) {
  const n = xArr.length;
  if (n < 2) {
    return {
      valid: false,
      reason: "At least 2 valid observations are required for the Test for Linearity."
    };
  }

  // Group by exact unique values of X
  const groupMap = new Map();
  for (let i = 0; i < n; i++) {
    const key = xArr[i];
    let g = groupMap.get(key);
    if (!g) {
      g = { x: key, count: 0, sumY: 0, values: [] };
      groupMap.set(key, g);
    }
    g.count += 1;
    g.sumY += yArr[i];
    g.values.push(yArr[i]);
  }

  const k = groupMap.size;
  if (k < 2) {
    return {
      valid: false,
      k,
      n,
      reason: "Independent variable has fewer than 2 distinct groups; Test for Linearity cannot be computed."
    };
  }

  const meanX = meanArray(xArr);
  const meanY = meanArray(yArr);
  const ssX = sumSqCentered(xArr, meanX);
  const ssTot = sumSqCentered(yArr, meanY);

  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xArr[i] - meanX) * (yArr[i] - meanY);
  }

  const r = (ssX > 0 && ssTot > 0) ? (sxy / Math.sqrt(ssX * ssTot)) : 0;
  const r2 = Math.min(1, Math.max(0, r * r));

  // Between-groups and Within-groups Sums of Squares
  let ssBetween = 0;
  let ssWithin = 0;
  for (const g of groupMap.values()) {
    const gMean = g.sumY / g.count;
    const diff = gMean - meanY;
    ssBetween += g.count * diff * diff;
    for (let i = 0; i < g.values.length; i++) {
      const e = g.values[i] - gMean;
      ssWithin += e * e;
    }
  }

  const ssLinearity = r2 * ssTot;
  const ssDevLin = Math.max(0, ssBetween - ssLinearity);

  const dfBetween = k - 1;
  const dfLinearity = 1;
  const dfDevLin = k - 2;
  const dfWithin = n - k;
  const dfTotal = n - 1;

  const etaSq = ssTot > 0 ? Math.min(1, Math.max(0, ssBetween / ssTot)) : 0;
  const eta = Math.sqrt(etaSq);

  const msBetween = dfBetween > 0 ? ssBetween / dfBetween : null;
  const msLinearity = ssLinearity; // df = 1
  const msDevLin = dfDevLin > 0 ? ssDevLin / dfDevLin : null;
  const msWithin = dfWithin > 0 ? ssWithin / dfWithin : null;

  let fBetween = null, pBetween = null;
  let fLinearity = null, pLinearity = null;
  let fDevLin = null, pDevLin = null;
  let notice = null;

  if (dfWithin <= 0) {
    notice = `F-tests for Linearity and Deviation from Linearity cannot be computed because there are no replicated values of X (n = ${n}, unique groups k = ${k}, Within-Groups df = 0). Measures of Association remain available; consider Ramsey RESET for continuous ungrouped X.`;
  } else if (msWithin === 0) {
    notice = "Within-Groups Mean Square is zero (exact zero pure error within groups); F-statistics are undefined.";
  } else {
    fBetween = msBetween / msWithin;
    pBetween = fPValue(fBetween, dfBetween, dfWithin);

    fLinearity = msLinearity / msWithin;
    pLinearity = fPValue(fLinearity, dfLinearity, dfWithin);

    if (dfDevLin > 0) {
      fDevLin = msDevLin / msWithin;
      pDevLin = fPValue(fDevLin, dfDevLin, dfWithin);
    } else {
      notice = `Deviation from Linearity requires at least 3 distinct groups of X (found k = ${k}); only Combined and Linearity rows are testable.`;
    }
  }

  return {
    valid: true,
    n,
    k,
    anova: {
      between: { ss: ssBetween, df: dfBetween, ms: msBetween, f: fBetween, sig: pBetween },
      linearity: { ss: ssLinearity, df: dfLinearity, ms: msLinearity, f: fLinearity, sig: pLinearity },
      deviation: dfDevLin > 0
        ? { ss: ssDevLin, df: dfDevLin, ms: msDevLin, f: fDevLin, sig: pDevLin }
        : null,
      within: { ss: ssWithin, df: dfWithin, ms: msWithin },
      total: { ss: ssTot, df: dfTotal }
    },
    association: {
      r,
      r2,
      eta,
      etaSq
    },
    notice
  };
}

/* =========================================================================
   6. RAMSEY RESET TEST (NONLINEARITY COMPLEMENT FOR CONTINUOUS X)
   ========================================================================= */

/**
 * Computes Ramsey RESET test (powers 2 and 3 of fitted values from linear OLS)
 * using exact nested F-test via Householder QR.
 */
export function computeSimpleRamseyReset(xArr, yArr, includeConstant = true, maxPower = 3) {
  const n = xArr.length;
  const baseCols = includeConstant
    ? [new Array(n).fill(1), xArr.slice()]
    : [xArr.slice()];

  const baseFit = solveOLSQR(baseCols, yArr);
  if (baseFit.rankDeficient) {
    return { valid: false, reason: "Base linear model is singular; Ramsey RESET cannot be computed." };
  }

  const yHat = baseFit.fitted;
  // Standardize yHat for numerical stability of higher powers (span is invariant when constant included)
  const mHat = includeConstant ? meanArray(yHat) : 0;
  const sHat = Math.sqrt((includeConstant ? sumSqCentered(yHat, mHat) : sumSqRaw(yHat)) / n) || 1;
  const zHat = yHat.map((v) => (v - mHat) / sHat);

  const augCols = baseCols.map((c) => c.slice());
  let addedPowers = 0;
  for (let pw = 2; pw <= maxPower; pw++) {
    const col = zHat.map((v) => Math.pow(v, pw));
    if (isLinearlyIndependent(augCols, col, 1e-9)) {
      augCols.push(col);
      addedPowers++;
    }
  }

  const pBase = baseCols.length;
  const pAug = augCols.length;
  const df1 = addedPowers;
  const df2 = n - pAug;

  if (df1 === 0 || df2 <= 0) {
    return {
      valid: false,
      reason: `Insufficient degrees of freedom or distinct values for Ramsey RESET test (df1 = ${df1}, df2 = ${df2}).`
    };
  }

  const augFit = solveOLSQR(augCols, yArr);
  if (augFit.rankDeficient) {
    return { valid: false, reason: "Augmented RESET model is singular." };
  }

  const ssDiff = Math.max(0, baseFit.ssRes - augFit.ssRes);
  const msNum = ssDiff / df1;
  const msDen = augFit.ssRes / df2;
  const fStat = msDen > 0 ? msNum / msDen : (msNum > 0 ? Infinity : 0);
  const pVal = Number.isFinite(fStat) ? fPValue(fStat, df1, df2) : 0;

  return {
    valid: true,
    powers: maxPower === 2 ? "Fitted^2" : "Fitted^2, Fitted^3",
    f: fStat,
    df1,
    df2,
    sig: pVal
  };
}

/* =========================================================================
   7. MULTI-CURVE OVERLAY SVG GENERATOR
   ========================================================================= */

function escapeXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function computeNiceTicks(minVal, maxVal, targetCount = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    return { min: 0, max: 1, ticks: [0, 0.5, 1] };
  }
  let lo = minVal;
  let hi = maxVal;
  if (lo === hi) {
    const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.1 : 1;
    lo -= pad;
    hi += pad;
  }
  const range = hi - lo;
  const roughStep = range / Math.max(2, targetCount);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let niceNorm;
  if (norm <= 1.5) niceNorm = 1;
  else if (norm <= 3) niceNorm = 2;
  else if (norm <= 7) niceNorm = 5;
  else niceNorm = 10;
  const step = niceNorm * mag;

  const niceMin = Math.floor(lo / step) * step;
  const niceMax = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let v = niceMin; v <= niceMax + step * 0.5; v += step) {
    const clean = Math.abs(v) < step * 1e-9 ? 0 : v;
    ticks.push(clean);
    if (ticks.length > 12) break;
  }
  return { min: niceMin, max: niceMax, ticks };
}

function formatTickVal(v) {
  const absV = Math.abs(v);
  if (absV === 0) return "0";
  if (absV >= 1e5 || absV < 1e-2) return v.toExponential(1);
  if (Number.isInteger(v)) return String(v);
  return Number(v.toFixed(2)).toString();
}

/**
 * Generates an APA-styled SVG scatter plot overlaid with all fitted curve models.
 * Automatically clips out-of-bounds predictions and splits curves at x = 0 asymptotes.
 */
export function buildCurveOverlaySVG(xArr, yArr, fittedModels, options = {}) {
  const {
    xLabel = "X",
    yLabel = "Y",
    includeConstant = true,
    upperBound = null,
    chartTitle = ""
  } = options;

  const validModels = fittedModels.filter((m) => m.valid);
  const W = 660;
  const H = 370;
  const padL = 62;
  const padR = 138; // Legend column on right
  const padT = chartTitle ? 32 : 18;
  const padB = 48;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < xArr.length; i++) {
    if (xArr[i] < minX) minX = xArr[i];
    if (xArr[i] > maxX) maxX = xArr[i];
    if (yArr[i] < minY) minY = yArr[i];
    if (yArr[i] > maxY) maxY = yArr[i];
  }

  // Slight padding on observed data range
  const xSpan = maxX - minX || 1;
  const ySpan = maxY - minY || 1;
  const xTicksObj = computeNiceTicks(minX - xSpan * 0.03, maxX + xSpan * 0.03, 5);
  const yTicksObj = computeNiceTicks(minY - ySpan * 0.06, maxY + ySpan * 0.06, 5);

  const mapX = (xv) => padL + ((xv - xTicksObj.min) / (xTicksObj.max - xTicksObj.min)) * pw;
  const mapY = (yv) => padT + ph - ((yv - yTicksObj.min) / (yTicksObj.max - yTicksObj.min)) * ph;

  const clipId = `curveClip_${Math.random().toString(36).slice(2, 9)}`;
  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">`);
  parts.push(`<defs><clipPath id="${clipId}"><rect x="${padL}" y="${padT}" width="${pw}" height="${ph}"/></clipPath></defs>`);
  parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);

  if (chartTitle) {
    parts.push(`<text x="${padL + pw / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">${escapeXml(chartTitle)}</text>`);
  }

  // Plot background & gridlines
  parts.push(`<rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="#fafbfc" stroke="#cbd5e1" stroke-width="1"/>`);

  for (const yt of yTicksObj.ticks) {
    const py = mapY(yt);
    if (py < padT - 1 || py > padT + ph + 1) continue;
    parts.push(`<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + pw}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`);
    parts.push(`<text x="${padL - 7}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${escapeXml(formatTickVal(yt))}</text>`);
  }

  for (const xt of xTicksObj.ticks) {
    const px = mapX(xt);
    if (px < padL - 1 || px > padL + pw + 1) continue;
    parts.push(`<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + ph}" stroke="#e2e8f0" stroke-width="0.8"/>`);
    parts.push(`<text x="${px.toFixed(1)}" y="${(padT + ph + 15).toFixed(1)}" text-anchor="middle" font-size="10.5" fill="#475569">${escapeXml(formatTickVal(xt))}</text>`);
  }

  // Axes
  parts.push(`<line x1="${padL}" y1="${padT + ph}" x2="${padL + pw}" y2="${padT + ph}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + ph}" stroke="#334155" stroke-width="1.2"/>`);

  // Clipped data layer
  parts.push(`<g clip-path="url(#${clipId})">`);

  // Observed scatter points
  for (let i = 0; i < xArr.length; i++) {
    const cx = mapX(xArr[i]);
    const cy = mapY(yArr[i]);
    parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.2" fill="#ffffff" stroke="#1e293b" stroke-width="1.2" opacity="0.85"/>`);
  }

  // Fitted curves (240 sample steps across observed [minX, maxX])
  const steps = 240;
  const yClipMin = yTicksObj.min - (yTicksObj.max - yTicksObj.min) * 2;
  const yClipMax = yTicksObj.max + (yTicksObj.max - yTicksObj.min) * 2;

  for (const m of validModels) {
    const hasZeroAsymptote = m.modelId === "inverse" || m.modelId === "scurve";
    let dPath = "";
    let prevValid = false;
    let prevX = null;

    for (let s = 0; s <= steps; s++) {
      const curX = minX + (s / steps) * (maxX - minX);
      // Break path across zero asymptote
      if (hasZeroAsymptote && prevX !== null && ((prevX < 0 && curX >= 0) || (prevX <= 0 && curX > 0))) {
        prevValid = false;
      }
      const predY = predictCurveY(m.modelId, m.rawParams, curX, { includeConstant, upperBound });
      if (Number.isFinite(predY) && predY >= yClipMin && predY <= yClipMax) {
        const px = mapX(curX);
        const py = mapY(predY);
        dPath += prevValid ? ` L ${px.toFixed(1)} ${py.toFixed(1)}` : ` M ${px.toFixed(1)} ${py.toFixed(1)}`;
        prevValid = true;
      } else {
        prevValid = false;
      }
      prevX = curX;
    }

    if (dPath) {
      const dashAttr = m.dash ? ` stroke-dasharray="${m.dash}"` : "";
      parts.push(`<path d="${dPath.trim()}" fill="none" stroke="${m.color}" stroke-width="1.9"${dashAttr}/>`);
    }
  }

  parts.push(`</g>`);

  // Axis Titles
  parts.push(`<text x="${padL + pw / 2}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escapeXml(xLabel)}</text>`);
  parts.push(`<text x="16" y="${padT + ph / 2}" transform="rotate(-90 16 ${padT + ph / 2})" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escapeXml(yLabel)}</text>`);

  // Legend (Right Panel)
  const legX = padL + pw + 12;
  let legY = padT + 12;
  // Observed entry
  parts.push(`<circle cx="${legX + 10}" cy="${legY - 3}" r="3.2" fill="#ffffff" stroke="#1e293b" stroke-width="1.2"/>`);
  parts.push(`<text x="${legX + 24}" y="${legY}" font-size="10.5" fill="#1e293b">Observed</text>`);
  legY += 18;

  for (const m of validModels) {
    const dashAttr = m.dash ? ` stroke-dasharray="${m.dash}"` : "";
    parts.push(`<line x1="${legX}" y1="${legY - 3}" x2="${legX + 20}" y2="${legY - 3}" stroke="${m.color}" stroke-width="2"${dashAttr}/>`);
    parts.push(`<text x="${legX + 24}" y="${legY}" font-size="10.5" fill="#1e293b">${escapeXml(m.modelName)}</text>`);
    legY += 17;
  }

  parts.push(`</svg>`);
  return parts.join("");
}
