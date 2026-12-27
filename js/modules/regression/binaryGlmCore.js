/**
 * js/modules/regression/binaryGlmCore.js
 * Shared Binary GLM Core Engine for SAT (Statistikian Analytic Tools)
 *
 * Reusable across:
 *   - Binary Logistic Regression (logit)
 *   - Probit & Tobit Regression (probit)
 *   - Generalized Linear Models (binomial family: logit / probit / cloglog)
 *
 * Implements:
 *   - Design Matrix Builder (Covariates, Categorical Factors, Indicator/Simple/Deviation coding,
 *     SPSS-style Interactions A*B / A*B*C, optional Mean-Centering for continuous interactions)
 *   - Column-Pivoted Rank-Revealing MGS2 QR IRLS (Fisher Scoring) with Step-Halving
 *   - Separation / Quasi-Complete Separation Diagnostics
 *   - VCE Estimators: Conventional MLE, Huber-White HC0, STATA HC1 (N/(N-1)), Cluster-Robust (G/(G-1))
 *   - Exact Rao's Score Test, Lawless-Singhal Conditional Test, Likelihood Ratio Test, Multivariate Wald Test
 *   - 3-Block Hierarchical Engine with all 7 SPSS Binary Logistic methods per block:
 *       enter, forward_cond, forward_lr, forward_wald, backward_cond, backward_lr, backward_wald
 *   - Type III (Drop-1) Likelihood Ratio Tests per Predictor Term
 *   - Information-Weighted VIF / GVIF (R car::vif parity)
 *   - Average Marginal Effects (AME) with exact Delta Method SE (STATA margins, dydx(*) parity)
 */

import {
  transpose,
  matMul,
  matVecMul,
  invertMatrix,
  solveLinear
} from "../../core/math/linalg.js";
import {
  normalPDF,
  normalCDF,
  normalQuantile,
  chiSquarePValue
} from "../../core/math/distributions.js";

/* ============================================================================
 * 1. LINK FUNCTIONS (Logit, Probit, Complementary Log-Log)
 * ============================================================================ */

const ETA_CLAMP = 30;
const PROB_EPS = 1e-15;

export const LINK_FUNCTIONS = {
  logit: {
    name: "logit",
    label: "Logit",
    isCanonical: true,
    eta0: 0,
    link(mu) {
      const p = Math.min(1 - PROB_EPS, Math.max(PROB_EPS, mu));
      return Math.log(p / (1 - p));
    },
    invLink(eta) {
      const e = Math.max(-ETA_CLAMP, Math.min(ETA_CLAMP, eta));
      if (e >= 0) {
        const z = Math.exp(-e);
        return 1 / (1 + z);
      }
      const z = Math.exp(e);
      return z / (1 + z);
    },
    dMuDEta(eta) {
      const p = this.invLink(eta);
      return Math.max(PROB_EPS, p * (1 - p));
    },
    d2MuDEta2(eta) {
      const p = this.invLink(eta);
      return p * (1 - p) * (1 - 2 * p);
    },
    logLikObs(y, eta) {
      // Numerically exact log-likelihood without underflow for large |eta|
      const e = Math.max(-500, Math.min(500, eta));
      let logP, log1mP;
      if (e >= 0) {
        const t = Math.log1p(Math.exp(-e));
        logP = -t;
        log1mP = -e - t;
      } else {
        const t = Math.log1p(Math.exp(e));
        logP = e - t;
        log1mP = -t;
      }
      return y === 1 ? logP : y === 0 ? log1mP : y * logP + (1 - y) * log1mP;
    }
  },

  probit: {
    name: "probit",
    label: "Probit",
    isCanonical: false,
    eta0: 0,
    link(mu) {
      const p = Math.min(1 - 1e-12, Math.max(1e-12, mu));
      return normalQuantile(p);
    },
    invLink(eta) {
      const e = Math.max(-8.2, Math.min(8.2, eta));
      return Math.min(1 - PROB_EPS, Math.max(PROB_EPS, normalCDF(e)));
    },
    dMuDEta(eta) {
      const e = Math.max(-8.2, Math.min(8.2, eta));
      return Math.max(PROB_EPS, normalPDF(e));
    },
    d2MuDEta2(eta) {
      const e = Math.max(-8.2, Math.min(8.2, eta));
      return -e * normalPDF(e);
    },
    logLikObs(y, eta) {
      const p = this.invLink(eta);
      return y * Math.log(p) + (1 - y) * Math.log(1 - p);
    }
  },

  cloglog: {
    name: "cloglog",
    label: "Complementary Log-Log",
    isCanonical: false,
    eta0: 0,
    link(mu) {
      const p = Math.min(1 - 1e-12, Math.max(1e-12, mu));
      return Math.log(-Math.log(1 - p));
    },
    invLink(eta) {
      const e = Math.max(-20, Math.min(3.5, eta));
      const p = -Math.expm1(-Math.exp(e));
      return Math.min(1 - PROB_EPS, Math.max(PROB_EPS, p));
    },
    dMuDEta(eta) {
      const e = Math.max(-20, Math.min(3.5, eta));
      const ee = Math.exp(e);
      return Math.max(PROB_EPS, Math.exp(e - ee));
    },
    d2MuDEta2(eta) {
      const e = Math.max(-20, Math.min(3.5, eta));
      const ee = Math.exp(e);
      return (1 - ee) * Math.exp(e - ee);
    },
    logLikObs(y, eta) {
      const p = this.invLink(eta);
      return y * Math.log(p) + (1 - y) * Math.log(1 - p);
    }
  }
};

export function getLinkFunction(linkName = "logit") {
  return LINK_FUNCTIONS[linkName] || LINK_FUNCTIONS.logit;
}

/* ============================================================================
 * 2. NUMERIC LINEAR ALGEBRA HELPERS (Rank-Revealing QR, Safe Inversion, Det)
 * ============================================================================ */

export function safeChi2PValue(stat, df) {
  if (!Number.isFinite(stat) || !Number.isFinite(df) || df <= 0) return NaN;
  if (stat <= 0) return 1;
  return chiSquarePValue(stat, df);
}

/**
 * Column-Pivoted Modified Gram-Schmidt (2-pass MGS2) QR for weighted least squares:
 *   min_d || A * d - b ||_2^2
 * Returns:
 *   - step: length p (aliased columns receive 0)
 *   - rank: numerical rank r
 *   - aliased: boolean[p]
 *   - covConv: p x p Fisher Information inverse (R11^-1 R11^-T unpermuted; 0 for aliased)
 *   - leverage: length n hat diagonal h_ii = ||Q_i||_2^2
 */
export function qrSolveWeightedRankRevealing(A, b) {
  const n = A.length;
  const p = n > 0 ? A[0].length : 0;

  if (p === 0) {
    return {
      step: [],
      rank: 0,
      aliased: [],
      covConv: [],
      leverage: new Array(n).fill(0)
    };
  }

  // Work in column-major layout for cache speed and zero row allocations
  const Q = new Array(p);
  const colNormSq = new Float64Array(p);
  const piv = new Int32Array(p);

  for (let j = 0; j < p; j++) {
    const col = new Float64Array(n);
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const v = A[i][j];
      col[i] = v;
      ss += v * v;
    }
    Q[j] = col;
    colNormSq[j] = ss;
    piv[j] = j;
  }

  const R = Array.from({ length: p }, () => new Float64Array(p));
  let rank = 0;
  let maxDiag = 0;

  for (let k = 0; k < p; k++) {
    // Column pivoting: select largest remaining norm
    let maxIdx = k;
    let maxVal = colNormSq[k];
    for (let j = k + 1; j < p; j++) {
      if (colNormSq[j] > maxVal) {
        maxVal = colNormSq[j];
        maxIdx = j;
      }
    }

    if (maxIdx !== k) {
      const tmpQ = Q[k]; Q[k] = Q[maxIdx]; Q[maxIdx] = tmpQ;
      const tmpN = colNormSq[k]; colNormSq[k] = colNormSq[maxIdx]; colNormSq[maxIdx] = tmpN;
      const tmpP = piv[k]; piv[k] = piv[maxIdx]; piv[maxIdx] = tmpP;
      for (let r = 0; r < k; r++) {
        const tmpR = R[r][k]; R[r][k] = R[r][maxIdx]; R[r][maxIdx] = tmpR;
      }
    }

    // Recompute true norm of pivot column to avoid cancellation drift
    const qk = Q[k];
    let normSq = 0;
    for (let i = 0; i < n; i++) normSq += qk[i] * qk[i];
    const norm = Math.sqrt(normSq);

    if (k === 0) maxDiag = norm;
    const tol = Math.max(n, p) * 1e-11 * Math.max(maxDiag, 1e-15);

    if (!Number.isFinite(norm) || norm <= tol) {
      break;
    }

    R[k][k] = norm;
    const invNorm = 1 / norm;
    for (let i = 0; i < n; i++) qk[i] *= invNorm;
    rank++;

    // 2-pass Modified Gram-Schmidt orthogonalization against remaining columns
    for (let j = k + 1; j < p; j++) {
      const qj = Q[j];
      let rkj = 0;
      for (let i = 0; i < n; i++) rkj += qk[i] * qj[i];
      for (let i = 0; i < n; i++) qj[i] -= rkj * qk[i];

      // Second re-orthogonalization pass
      let corr = 0;
      for (let i = 0; i < n; i++) corr += qk[i] * qj[i];
      for (let i = 0; i < n; i++) qj[i] -= corr * qk[i];

      R[k][j] = rkj + corr;

      let remSq = 0;
      for (let i = 0; i < n; i++) remSq += qj[i] * qj[i];
      colNormSq[j] = remSq;
    }
  }

  // Solve R11 * stepPiv = Q1^T * b
  const qb = new Float64Array(rank);
  for (let k = 0; k < rank; k++) {
    const qk = Q[k];
    let s = 0;
    for (let i = 0; i < n; i++) s += qk[i] * b[i];
    qb[k] = s;
  }

  const stepPiv = new Float64Array(rank);
  for (let k = rank - 1; k >= 0; k--) {
    let s = qb[k];
    for (let j = k + 1; j < rank; j++) s -= R[k][j] * stepPiv[j];
    stepPiv[k] = s / R[k][k];
  }

  const step = new Array(p).fill(0);
  const aliased = new Array(p).fill(true);
  for (let k = 0; k < rank; k++) {
    const origIdx = piv[k];
    step[origIdx] = stepPiv[k];
    aliased[origIdx] = false;
  }

  // Invert upper triangular R11 (rank x rank) -> Rinv
  const Rinv = Array.from({ length: rank }, () => new Float64Array(rank));
  for (let i = rank - 1; i >= 0; i--) {
    Rinv[i][i] = 1 / R[i][i];
    for (let j = i + 1; j < rank; j++) {
      let s = 0;
      for (let m = i + 1; m <= j; m++) s += R[i][m] * Rinv[m][j];
      Rinv[i][j] = -s / R[i][i];
    }
  }

  // Unpermuted Fisher Information Inverse H = (X^T W X)^-1
  const covConv = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let a = 0; a < rank; a++) {
    const ia = piv[a];
    for (let c = a; c < rank; c++) {
      const ic = piv[c];
      let s = 0;
      const start = Math.max(a, c);
      for (let m = start; m < rank; m++) {
        s += Rinv[a][m] * Rinv[c][m];
      }
      covConv[ia][ic] = s;
      covConv[ic][ia] = s;
    }
  }

  // Hat / Leverage diagonal h_ii = sum_{k=0..rank-1} Q[k][i]^2
  const leverage = new Array(n).fill(0);
  for (let k = 0; k < rank; k++) {
    const qk = Q[k];
    for (let i = 0; i < n; i++) {
      leverage[i] += qk[i] * qk[i];
    }
  }

  return { step, rank, aliased, covConv, leverage };
}

/**
 * Symmetric Positive Semi-Definite Pseudoinverse via Pivoted Cholesky / Gauss-Jordan
 * Used for safe Quadratic Forms (Wald & Rao Score Tests) even when near-singular.
 */
export function computeQuadraticForm(vec, mat, tolScale = 1e-10) {
  const d = vec.length;
  if (d === 0) return { stat: 0, df: 0, valid: false };

  if (d === 1) {
    const v = mat[0][0];
    if (!Number.isFinite(v) || v <= 1e-14) return { stat: 0, df: 0, valid: false };
    return { stat: (vec[0] * vec[0]) / v, df: 1, valid: true };
  }

  // Extract maximal linearly independent subset via pivoted Cholesky
  const M = mat.map((row) => row.slice());
  let maxDiag = 0;
  for (let i = 0; i < d; i++) {
    if (M[i][i] > maxDiag) maxDiag = M[i][i];
  }
  if (!Number.isFinite(maxDiag) || maxDiag <= 1e-15) {
    return { stat: 0, df: 0, valid: false };
  }

  const tol = maxDiag * tolScale;
  const piv = Array.from({ length: d }, (_, i) => i);
  const L = Array.from({ length: d }, () => new Array(d).fill(0));
  let rank = 0;

  for (let k = 0; k < d; k++) {
    let best = k;
    let bestVal = M[k][k];
    for (let j = k + 1; j < d; j++) {
      if (M[j][j] > bestVal) {
        bestVal = M[j][j];
        best = j;
      }
    }
    if (!Number.isFinite(bestVal) || bestVal <= tol) break;

    if (best !== k) {
      // Swap rows & cols in M
      const tmpRow = M[k]; M[k] = M[best]; M[best] = tmpRow;
      for (let i = 0; i < d; i++) {
        const tmp = M[i][k]; M[i][k] = M[i][best]; M[i][best] = tmp;
      }
      const tmpL = L[k]; L[k] = L[best]; L[best] = tmpL;
      const tmpP = piv[k]; piv[k] = piv[best]; piv[best] = tmpP;
    }

    const diag = Math.sqrt(M[k][k]);
    L[k][k] = diag;
    for (let i = k + 1; i < d; i++) {
      L[i][k] = M[i][k] / diag;
    }
    for (let i = k + 1; i < d; i++) {
      for (let j = k + 1; j < d; j++) {
        M[i][j] -= L[i][k] * L[j][k];
      }
    }
    rank++;
  }

  if (rank === 0) return { stat: 0, df: 0, valid: false };

  // Forward solve L11 * y = vec_piv[0..rank-1]; then stat = ||y||_2^2
  const y = new Array(rank).fill(0);
  let stat = 0;
  for (let i = 0; i < rank; i++) {
    let s = vec[piv[i]];
    for (let j = 0; j < i; j++) s -= L[i][j] * y[j];
    y[i] = s / L[i][i];
    stat += y[i] * y[i];
  }

  return { stat: Math.max(0, stat), df: rank, valid: true };
}

function matrixLogDetSPD(mat) {
  const d = mat.length;
  if (d === 0) return 0;
  const L = Array.from({ length: d }, () => new Array(d).fill(0));
  let logDet = 0;
  for (let i = 0; i < d; i++) {
    for (let j = 0; j <= i; j++) {
      let s = mat[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (s <= 1e-14) return -Infinity;
        L[i][j] = Math.sqrt(s);
        logDet += 2 * Math.log(L[i][j]);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  return logDet;
}

/* ============================================================================
 * 3. CATEGORY SORTING & DESIGN MATRIX SPEC (Factors, Coding, Interactions)
 * ============================================================================ */

export function sortUniqueValues(values) {
  const uniqMap = new Map();
  for (const v of values) {
    if (v === null || v === undefined || v === "") continue;
    const key = String(v);
    if (!uniqMap.has(key)) uniqMap.set(key, v);
  }
  const list = Array.from(uniqMap.values());
  const allNum = list.every((v) => typeof v === "number" && Number.isFinite(v));
  if (allNum) {
    list.sort((a, b) => a - b);
  } else {
    list.sort((a, b) => String(a).localeCompare(String(b), undefined, { numeric: true }));
  }
  return list;
}

/**
 * Builds encoding metadata for all base variables used across blocks.
 * Supports:
 *   - Covariates (numeric, optional mean-centering when used in interactions)
 *   - Categorical Factors with reference ("last" SPSS default | "first" R/JASP)
 *     and contrast coding ("indicator" | "simple" | "deviation")
 */
export function buildVariableSpecs({
  dataContext,
  baseVarNames,
  rawColumns,
  usedIndices,
  weights,
  factorMap = {},        // { varName: { isFactor: bool, reference: "last"|"first", coding: "indicator"|"simple"|"deviation" } }
  defaultReference = "last",
  defaultCoding = "indicator",
  centerInteractions = false,
  interactionVarsSet = new Set()
}) {
  const specs = {};
  const n = usedIndices.length;
  let sumW = 0;
  for (let i = 0; i < n; i++) sumW += weights[i];

  for (const varName of baseVarNames) {
    const meta = dataContext.getVariableMeta(varName);
    const cfg = factorMap[varName] || {};
    const autoFactor = meta
      ? (meta.dataType === "string" || meta.measure === "nominal" || meta.measure === "ordinal")
      : false;
    const isFactor = cfg.isFactor !== undefined ? Boolean(cfg.isFactor) : autoFactor;

    const colRaw = rawColumns[varName];
    const vals = new Array(n);
    for (let i = 0; i < n; i++) vals[i] = colRaw[usedIndices[i]];

    if (isFactor) {
      const levels = sortUniqueValues(vals);
      const K = levels.length;
      const refMode = cfg.reference || defaultReference || "last";
      const coding = cfg.coding || defaultCoding || "indicator";
      const refIdx = refMode === "first" ? 0 : Math.max(0, K - 1);
      const refVal = levels[refIdx];
      const refLabel = dataContext.formatValueLabel(varName, refVal);

      const nonRefIndices = [];
      for (let k = 0; k < K; k++) {
        if (k !== refIdx) nonRefIndices.push(k);
      }

      // Compute weighted frequencies per level
      const levelFreqs = new Array(K).fill(0);
      const levelKeyToIdx = new Map();
      levels.forEach((lv, idx) => levelKeyToIdx.set(String(lv), idx));
      for (let i = 0; i < n; i++) {
        const idx = levelKeyToIdx.get(String(vals[i]));
        if (idx !== undefined) levelFreqs[idx] += weights[i];
      }

      // Contrast matrix: K x (K-1)
      const contrastMat = Array.from({ length: K }, () => new Array(Math.max(0, K - 1)).fill(0));
      for (let m = 0; m < nonRefIndices.length; m++) {
        const targetIdx = nonRefIndices[m];
        for (let k = 0; k < K; k++) {
          if (coding === "deviation") {
            contrastMat[k][m] = k === targetIdx ? 1 : (k === refIdx ? -1 : 0);
          } else if (coding === "simple") {
            contrastMat[k][m] = k === targetIdx ? (K - 1) / K : -1 / K;
          } else {
            // indicator (dummy coding) — SPSS default
            contrastMat[k][m] = k === targetIdx ? 1 : 0;
          }
        }
      }

      const levelLabels = levels.map((lv) => dataContext.formatValueLabel(varName, lv));
      const colLabels = nonRefIndices.map((lvIdx, m) => {
        const lbl = levelLabels[lvIdx];
        if (coding === "deviation") {
          return `${varName}(${lbl})`;
        }
        return `${varName}(${lbl} vs ${refLabel})`;
      });
      const shortColLabels = nonRefIndices.map((lvIdx) => `${varName}(${levelLabels[lvIdx]})`);

      specs[varName] = {
        name: varName,
        isFactor: true,
        coding,
        reference: refMode,
        refIdx,
        refVal,
        refLabel,
        levels,
        levelLabels,
        levelFreqs,
        levelKeyToIdx,
        nonRefIndices,
        contrastMat,
        df: nonRefIndices.length,
        colLabels,
        shortColLabels
      };
    } else {
      // Numeric covariate
      let mean = 0;
      for (let i = 0; i < n; i++) mean += weights[i] * Number(vals[i]);
      mean = sumW > 0 ? mean / sumW : 0;

      const shouldCenter = Boolean(centerInteractions && interactionVarsSet.has(varName));

      specs[varName] = {
        name: varName,
        isFactor: false,
        mean,
        centered: shouldCenter,
        df: 1,
        colLabels: [shouldCenter ? `${varName} (c)` : varName],
        shortColLabels: [shouldCenter ? `${varName} (c)` : varName]
      };
    }
  }

  return specs;
}

/**
 * Evaluates a single base variable's column values for one observation value `val`.
 */
function encodeBaseValue(spec, val) {
  if (!spec.isFactor) {
    const num = Number(val);
    return [spec.centered ? num - spec.mean : num];
  }
  const idx = spec.levelKeyToIdx.get(String(val));
  if (idx === undefined) return new Array(spec.df).fill(0);
  return spec.contrastMat[idx];
}

/**
 * Parses term string ("Age", "Gender", "Age*Gender", "A*B*C") into normalized parts.
 */
export function parseTermParts(termId) {
  return String(termId)
    .split("*")
    .map((s) => s.trim())
    .filter(Boolean);
}

/**
 * Expands a single term into columns (n x d_term) and column metadata.
 * Handles main effects and arbitrary k-way interactions (Kronecker product).
 */
export function expandTermColumns(termId, varSpecs, obsMatrixObj, n) {
  const parts = parseTermParts(termId);
  // Start with single constant vector [1, ..., 1]
  let cols = [new Float64Array(n).fill(1)];
  let labels = [""];
  let shortLabels = [""];

  for (let pIdx = 0; pIdx < parts.length; pIdx++) {
    const vName = parts[pIdx];
    const spec = varSpecs[vName];
    if (!spec) {
      throw new Error(`Variable "${vName}" in term "${termId}" was not found in specifications.`);
    }
    const rawArr = obsMatrixObj[vName];
    const dPart = spec.df;
    if (dPart === 0) {
      // Constant factor with only 1 level
      return { termId, parts, isInteraction: parts.length > 1, cols: [], colMeta: [] };
    }

    // Build part columns
    const partCols = Array.from({ length: dPart }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) {
      const enc = encodeBaseValue(spec, rawArr[i]);
      for (let m = 0; m < dPart; m++) partCols[m][i] = enc[m];
    }

    const nextCols = [];
    const nextLabels = [];
    const nextShort = [];

    for (let a = 0; a < cols.length; a++) {
      for (let b = 0; b < dPart; b++) {
        const prod = new Float64Array(n);
        const ca = cols[a];
        const cb = partCols[b];
        for (let i = 0; i < n; i++) prod[i] = ca[i] * cb[i];
        nextCols.push(prod);

        const lblB = parts.length > 1 ? spec.shortColLabels[b] : spec.colLabels[b];
        nextLabels.push(labels[a] ? `${labels[a]} * ${lblB}` : lblB);
        nextShort.push(shortLabels[a] ? `${shortLabels[a]} * ${spec.shortColLabels[b]}` : spec.shortColLabels[b]);
      }
    }

    cols = nextCols;
    labels = nextLabels;
    shortLabels = nextShort;
  }

  const colMeta = cols.map((_, idx) => ({
    termId,
    label: labels[idx],
    shortLabel: shortLabels[idx],
    isIntercept: false,
    isInteraction: parts.length > 1,
    parts
  }));

  return {
    termId,
    parts,
    isInteraction: parts.length > 1,
    cols,
    colMeta
  };
}

/**
 * Evaluates design row vector for observation i with optional variable overrides (for AME).
 */
export function evaluateDesignRow(designSpec, obsMatrixObj, rowIdx, overrides = null) {
  const { includeConstant, terms, varSpecs } = designSpec;
  const row = [];
  if (includeConstant) row.push(1);

  for (const termId of terms) {
    const parts = parseTermParts(termId);
    let acc = [1];
    for (const vName of parts) {
      const spec = varSpecs[vName];
      const val = (overrides && Object.prototype.hasOwnProperty.call(overrides, vName))
        ? overrides[vName]
        : obsMatrixObj[vName][rowIdx];
      const enc = encodeBaseValue(spec, val);
      const next = [];
      for (let a = 0; a < acc.length; a++) {
        for (let b = 0; b < enc.length; b++) {
          next.push(acc[a] * enc[b]);
        }
      }
      acc = next;
    }
    for (let k = 0; k < acc.length; k++) row.push(acc[k]);
  }
  return row;
}

/**
 * Constructs full Design Matrix X (n x p) and Term-to-Column index mapping.
 */
export function assembleDesignMatrix(terms, varSpecs, obsMatrixObj, n, includeConstant = true) {
  const cols = [];
  const colMeta = [];
  const termBlocks = [];

  if (includeConstant) {
    cols.push(new Float64Array(n).fill(1));
    colMeta.push({
      termId: "(Constant)",
      label: "Constant",
      shortLabel: "Constant",
      isIntercept: true,
      isInteraction: false,
      parts: []
    });
  }

  for (const termId of terms) {
    const startCol = cols.length;
    const expanded = expandTermColumns(termId, varSpecs, obsMatrixObj, n);
    for (let k = 0; k < expanded.cols.length; k++) {
      cols.push(expanded.cols[k]);
      colMeta.push(expanded.colMeta[k]);
    }
    const endCol = cols.length;
    termBlocks.push({
      termId,
      parts: expanded.parts,
      isInteraction: expanded.isInteraction,
      startCol,
      endCol,
      colIndices: Array.from({ length: endCol - startCol }, (_, i) => startCol + i)
    });
  }

  const p = cols.length;
  const X = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Array(p);
    for (let j = 0; j < p; j++) row[j] = cols[j][i];
    X[i] = row;
  }

  return {
    X,
    p,
    colMeta,
    termBlocks,
    designSpec: { includeConstant, terms: terms.slice(), varSpecs }
  };
}

/* ============================================================================
 * 4. IRLS (FISHER SCORING) FITTER WITH STEP-HALVING & SEPARATION GUARD
 * ============================================================================ */

export function computeLogLikelihood(y, eta, weights, linkFn) {
  let ll = 0;
  for (let i = 0; i < y.length; i++) {
    ll += weights[i] * linkFn.logLikObs(y[i], eta[i]);
  }
  return ll;
}

export function fitBinaryGlm({
  X,
  y,
  weights,
  link = "logit",
  maxIter = 25,
  tol = 1e-9,
  paramTol = 1e-8,
  colMeta = [],
  termBlocks = [],
  includeConstant = true
}) {
  const linkFn = getLinkFunction(link);
  const n = y.length;
  const p = n > 0 && X[0] ? X[0].length : 0;

  // Handle empty model (no constant & no predictors)
  if (p === 0) {
    const eta = new Array(n).fill(linkFn.eta0);
    const mu = eta.map((e) => linkFn.invLink(e));
    const dMu = eta.map((e) => linkFn.dMuDEta(e));
    const ll = computeLogLikelihood(y, eta, weights, linkFn);
    const irlsW = new Array(n);
    const scoreResid = new Array(n);
    for (let i = 0; i < n; i++) {
      const v = Math.max(PROB_EPS, mu[i] * (1 - mu[i]));
      irlsW[i] = weights[i] * (dMu[i] * dMu[i]) / v;
      scoreResid[i] = weights[i] * ((y[i] - mu[i]) * dMu[i]) / v;
    }
    return {
      beta: [],
      eta,
      mu,
      dMu,
      irlsW,
      scoreResid,
      logLik: ll,
      deviance: -2 * ll,
      rank: 0,
      aliased: [],
      covConv: [],
      leverage: new Array(n).fill(0),
      iterations: 0,
      converged: true,
      separationWarning: false,
      colMeta,
      termBlocks
    };
  }

  // Initial parameter vector: intercept = g(mean(y)), slopes = 0
  const beta = new Array(p).fill(0);
  if (includeConstant && colMeta[0]?.isIntercept) {
    let sumWY = 0;
    let sumW = 0;
    for (let i = 0; i < n; i++) {
      sumWY += weights[i] * y[i];
      sumW += weights[i];
    }
    const yBar = Math.min(0.9999, Math.max(0.0001, sumWY / Math.max(sumW, 1e-12)));
    beta[0] = linkFn.link(yBar);
  }

  let eta = new Array(n);
  for (let i = 0; i < n; i++) {
    let e = 0;
    const xi = X[i];
    for (let j = 0; j < p; j++) e += xi[j] * beta[j];
    eta[i] = e;
  }

  let ll = computeLogLikelihood(y, eta, weights, linkFn);
  let converged = false;
  let iterations = 0;
  let lastQr = null;

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;

    const A = new Array(n);
    const bVec = new Float64Array(n);

    for (let i = 0; i < n; i++) {
      const muI = linkFn.invLink(eta[i]);
      const dMuI = linkFn.dMuDEta(eta[i]);
      const varI = Math.max(PROB_EPS, muI * (1 - muI));
      const wI = weights[i] * (dMuI * dMuI) / varI;
      const sqrtW = Math.sqrt(Math.max(PROB_EPS, wI));
      const xi = X[i];
      const rowA = new Array(p);
      for (let j = 0; j < p; j++) rowA[j] = sqrtW * xi[j];
      A[i] = rowA;
      // b_i = sqrt(weight_i) * (y_i - mu_i) / sqrt(mu_i * (1 - mu_i))
      bVec[i] = Math.sqrt(weights[i]) * (y[i] - muI) / Math.sqrt(varI);
    }

    const qr = qrSolveWeightedRankRevealing(A, bVec);
    lastQr = qr;

    // Step-halving line search to guarantee monotonic ascent of Log-Likelihood
    let stepScale = 1.0;
    let betaNext = null;
    let etaNext = null;
    let llNext = -Infinity;

    for (let half = 0; half < 25; half++) {
      const candBeta = new Array(p);
      for (let j = 0; j < p; j++) {
        candBeta[j] = qr.aliased[j] ? 0 : beta[j] + stepScale * qr.step[j];
      }
      const candEta = new Array(n);
      let finiteEta = true;
      for (let i = 0; i < n; i++) {
        let e = 0;
        const xi = X[i];
        for (let j = 0; j < p; j++) e += xi[j] * candBeta[j];
        if (!Number.isFinite(e)) { finiteEta = false; break; }
        candEta[i] = e;
      }
      if (finiteEta) {
        const candLL = computeLogLikelihood(y, candEta, weights, linkFn);
        if (Number.isFinite(candLL) && candLL >= ll - 1e-10) {
          betaNext = candBeta;
          etaNext = candEta;
          llNext = candLL;
          break;
        }
      }
      stepScale *= 0.5;
    }

    if (!betaNext) {
      // Cannot improve further
      converged = true;
      break;
    }

    let maxParamDiff = 0;
    for (let j = 0; j < p; j++) {
      const diff = Math.abs(betaNext[j] - beta[j]);
      if (diff > maxParamDiff) maxParamDiff = diff;
      beta[j] = betaNext[j];
    }
    const relLLDiff = Math.abs(llNext - ll) / (Math.abs(llNext) + 0.1);
    eta = etaNext;
    ll = llNext;

    if (relLLDiff < tol && maxParamDiff < paramTol) {
      converged = true;
      break;
    }
  }

  // Final evaluation of mu, dMu, IRLS weights, score residuals, and exact final Fisher Information
  const mu = new Array(n);
  const dMu = new Array(n);
  const irlsW = new Array(n);
  const scoreResid = new Array(n);
  const Afinal = new Array(n);
  const bFinal = new Float64Array(n);

  let extremeProbCount = 0;
  for (let i = 0; i < n; i++) {
    const muI = linkFn.invLink(eta[i]);
    const dMuI = linkFn.dMuDEta(eta[i]);
    const varI = Math.max(PROB_EPS, muI * (1 - muI));
    mu[i] = muI;
    dMu[i] = dMuI;
    irlsW[i] = weights[i] * (dMuI * dMuI) / varI;
    scoreResid[i] = weights[i] * ((y[i] - muI) * dMuI) / varI;

    if (muI < 1e-7 || muI > 1 - 1e-7) extremeProbCount++;

    const sqrtW = Math.sqrt(Math.max(PROB_EPS, irlsW[i]));
    const xi = X[i];
    const rowA = new Array(p);
    for (let j = 0; j < p; j++) rowA[j] = sqrtW * xi[j];
    Afinal[i] = rowA;
    bFinal[i] = Math.sqrt(weights[i]) * (y[i] - muI) / Math.sqrt(varI);
  }

  const finalQr = qrSolveWeightedRankRevealing(Afinal, bFinal);

  // Detect Complete / Quasi-Complete Separation
  let maxAbsBeta = 0;
  let maxSE = 0;
  for (let j = 0; j < p; j++) {
    if (finalQr.aliased[j]) continue;
    maxAbsBeta = Math.max(maxAbsBeta, Math.abs(beta[j]));
    maxSE = Math.max(maxSE, Math.sqrt(Math.max(0, finalQr.covConv[j][j])));
  }
  const separationWarning =
    maxAbsBeta > 15 ||
    maxSE > 50 ||
    (!converged && extremeProbCount > 0) ||
    (Math.abs(ll) < 1e-5 && n >= 10);

  return {
    beta,
    eta,
    mu,
    dMu,
    irlsW,
    scoreResid,
    logLik: ll,
    deviance: -2 * ll,
    rank: finalQr.rank,
    aliased: finalQr.aliased,
    covConv: finalQr.covConv,
    leverage: finalQr.leverage,
    iterations,
    converged,
    separationWarning,
    colMeta,
    termBlocks
  };
}

/* ============================================================================
 * 5. VARIANCE-COVARIANCE ESTIMATORS (Conventional, HC0, HC1, Cluster-Robust)
 * ============================================================================ */

export function computeGlmVce({
  fit,
  X,
  vceType = "conventional", // "conventional" | "hc0" | "hc1" | "cluster"
  clusterIds = null
}) {
  const n = X.length;
  const p = fit.beta.length;
  const H = fit.covConv;

  if (p === 0 || vceType === "conventional") {
    return {
      vceType: "conventional",
      cov: H,
      nClusters: null,
      vceLabel: "Conventional (Fisher Information)"
    };
  }

  const scoreResid = fit.scoreResid;
  const meat = Array.from({ length: p }, () => new Array(p).fill(0));
  let scaleFactor = 1.0;
  let nClusters = null;
  let vceLabel = "Huber-White Robust (HC0)";

  if (vceType === "cluster" && clusterIds && clusterIds.length === n) {
    // Group score vectors by cluster: U_g = sum_{i in g} x_i * scoreResid_i
    const clusterSums = new Map();
    for (let i = 0; i < n; i++) {
      const key = String(clusterIds[i]);
      let u = clusterSums.get(key);
      if (!u) {
        u = new Float64Array(p);
        clusterSums.set(key, u);
      }
      const rI = scoreResid[i];
      const xi = X[i];
      for (let j = 0; j < p; j++) u[j] += xi[j] * rI;
    }
    nClusters = clusterSums.size;
    // STATA ML cluster adjustment: G / (G - 1)
    scaleFactor = nClusters > 1 ? nClusters / (nClusters - 1) : 1.0;
    for (const u of clusterSums.values()) {
      for (let a = 0; a < p; a++) {
        if (fit.aliased[a]) continue;
        for (let b = a; b < p; b++) {
          if (fit.aliased[b]) continue;
          meat[a][b] += u[a] * u[b];
        }
      }
    }
    for (let a = 0; a < p; a++) {
      for (let b = a + 1; b < p; b++) meat[b][a] = meat[a][b];
    }
    vceLabel = `Cluster-Robust (${nClusters} clusters)`;
  } else {
    // HC0 or HC1 (STATA logit, vce(robust) uses N / (N - 1))
    scaleFactor = vceType === "hc1" && n > 1 ? n / (n - 1) : 1.0;
    vceLabel = vceType === "hc1" ? "Robust Sandwich (HC1 / STATA)" : "Huber-White Robust (HC0)";

    for (let i = 0; i < n; i++) {
      const r2 = scoreResid[i] * scoreResid[i];
      const xi = X[i];
      for (let a = 0; a < p; a++) {
        if (fit.aliased[a]) continue;
        const r2xa = r2 * xi[a];
        for (let b = a; b < p; b++) {
          if (fit.aliased[b]) continue;
          meat[a][b] += r2xa * xi[b];
        }
      }
    }
    for (let a = 0; a < p; a++) {
      for (let b = a + 1; b < p; b++) meat[b][a] = meat[a][b];
    }
  }

  // Sandwich: V = scaleFactor * H * meat * H
  const HM = matMul(H, meat);
  const V = matMul(HM, H);
  for (let a = 0; a < p; a++) {
    for (let b = 0; b < p; b++) {
      V[a][b] = (fit.aliased[a] || fit.aliased[b]) ? 0 : scaleFactor * 0.5 * (V[a][b] + V[b][a]);
    }
  }

  return {
    vceType,
    cov: V,
    nClusters,
    vceLabel
  };
}

/* ============================================================================
 * 6. HYPOTHESIS TESTS: SCORE, CONDITIONAL (LAWLESS-SINGHAL), WALD, LR
 * ============================================================================ */

/**
 * Rao's Score Test for adding candidate columns X2 (n x d) to a fitted model (X1, fit).
 * Exact SPSS parity for "Variables Not in the Equation" and Forward/Backward Entry.
 */
export function computeRaoScoreTest(X1, fit, X2cols) {
  const n = fit.mu.length;
  const p1 = fit.beta.length;
  const d = X2cols.length;
  if (d === 0) return { stat: 0, df: 0, p: NaN };

  const irlsW = fit.irlsW;
  const scoreResid = fit.scoreResid;

  // Score vector U2 = X2^T * scoreResid
  const U2 = new Array(d).fill(0);
  for (let a = 0; a < d; a++) {
    const colA = X2cols[a];
    let s = 0;
    for (let i = 0; i < n; i++) s += colA[i] * scoreResid[i];
    U2[a] = s;
  }

  // I22 = X2^T * W * X2
  const I22 = Array.from({ length: d }, () => new Array(d).fill(0));
  for (let a = 0; a < d; a++) {
    const colA = X2cols[a];
    for (let b = a; b < d; b++) {
      const colB = X2cols[b];
      let s = 0;
      for (let i = 0; i < n; i++) s += irlsW[i] * colA[i] * colB[i];
      I22[a][b] = s;
      I22[b][a] = s;
    }
  }

  let Ieff = I22;
  if (p1 > 0) {
    // Non-aliased indices in X1
    const active1 = [];
    for (let j = 0; j < p1; j++) {
      if (!fit.aliased[j]) active1.push(j);
    }
    const r1 = active1.length;

    if (r1 > 0) {
      // I12 (r1 x d) = X1_active^T * W * X2
      const I12 = Array.from({ length: r1 }, () => new Array(d).fill(0));
      for (let i = 0; i < n; i++) {
        const wI = irlsW[i];
        const xi = X1[i];
        for (let a = 0; a < r1; a++) {
          const wxa = wI * xi[active1[a]];
          for (let b = 0; b < d; b++) {
            I12[a][b] += wxa * X2cols[b][i];
          }
        }
      }

      // H11 (r1 x r1) from fit.covConv
      const H11 = Array.from({ length: r1 }, (_, a) =>
        Array.from({ length: r1 }, (_, b) => fit.covConv[active1[a]][active1[b]])
      );

      // Ieff = I22 - I12^T * H11 * I12
      const H11_I12 = matMul(H11, I12);
      const corr = matMul(transpose(I12), H11_I12);
      Ieff = Array.from({ length: d }, (_, a) =>
        Array.from({ length: d }, (_, b) => 0.5 * ((I22[a][b] - corr[a][b]) + (I22[b][a] - corr[b][a])))
      );
    }
  }

  const qf = computeQuadraticForm(U2, Ieff, 1e-9);
  return {
    stat: qf.valid ? qf.stat : 0,
    df: qf.df,
    p: qf.valid ? safeChi2PValue(qf.stat, qf.df) : NaN
  };
}

/**
 * Multivariate Wald Test for a subset of column indices `colIndices`.
 */
export function computeTermWaldTest(fit, covMatrix, colIndices) {
  const activeIdx = colIndices.filter((j) => !fit.aliased[j]);
  const d = activeIdx.length;
  if (d === 0) return { stat: NaN, df: 0, p: NaN };

  const bSub = activeIdx.map((j) => fit.beta[j]);
  const Vsub = activeIdx.map((a) => activeIdx.map((b) => covMatrix[a][b]));
  const qf = computeQuadraticForm(bSub, Vsub, 1e-11);
  return {
    stat: qf.valid ? qf.stat : NaN,
    df: qf.df,
    p: qf.valid ? safeChi2PValue(qf.stat, qf.df) : NaN
  };
}

/**
 * SPSS Lawless & Singhal (1978) Conditional Removal Statistic:
 * Computes one-step conditional estimate beta1_tilde = beta1 - Sigma12 * Sigma22^-1 * beta2
 * setting beta2 = 0, then evaluates -2 * (LL(beta_tilde) - LL(beta_hat)).
 */
export function computeConditionalRemovalTest(X, y, weights, link, fit, colIndices) {
  const linkFn = getLinkFunction(link);
  const p = fit.beta.length;
  const n = y.length;
  const remSet = new Set(colIndices);

  const idx2 = colIndices.filter((j) => !fit.aliased[j]);
  const d = idx2.length;
  if (d === 0) return { stat: 0, df: 0, p: 1 };

  const idx1 = [];
  for (let j = 0; j < p; j++) {
    if (!remSet.has(j) && !fit.aliased[j]) idx1.push(j);
  }

  const H = fit.covConv;
  const b2 = idx2.map((j) => fit.beta[j]);
  const S22 = idx2.map((a) => idx2.map((b) => H[a][b]));

  let v = null;
  try {
    v = solveLinear(S22, b2);
  } catch {
    v = null;
  }
  if (!v || v.some((val) => !Number.isFinite(val))) {
    return { stat: NaN, df: d, p: NaN, fallbackRequired: true };
  }

  const betaTilde = new Array(p).fill(0);
  for (let a = 0; a < idx1.length; a++) {
    const j1 = idx1[a];
    let adj = 0;
    for (let b = 0; b < d; b++) adj += H[j1][idx2[b]] * v[b];
    betaTilde[j1] = fit.beta[j1] - adj;
  }

  const etaTilde = new Array(n);
  for (let i = 0; i < n; i++) {
    let e = 0;
    const xi = X[i];
    for (let j = 0; j < p; j++) e += xi[j] * betaTilde[j];
    etaTilde[i] = e;
  }

  const llCond = computeLogLikelihood(y, etaTilde, weights, linkFn);
  const stat = Math.max(0, -2 * (llCond - fit.logLik));
  return {
    stat,
    df: d,
    p: safeChi2PValue(stat, d),
    fallbackRequired: false
  };
}

/**
 * Exact Likelihood Ratio Removal Test for dropping a term from the current term list.
 */
export function computeLrRemovalTest({
  currentTerms,
  termToDrop,
  fullFit,
  varSpecs,
  obsMatrixObj,
  y,
  weights,
  link,
  includeConstant,
  maxIter
}) {
  const reducedTerms = currentTerms.filter((t) => t !== termToDrop);
  const dmRed = assembleDesignMatrix(reducedTerms, varSpecs, obsMatrixObj, y.length, includeConstant);
  const redFit = fitBinaryGlm({
    X: dmRed.X,
    y,
    weights,
    link,
    maxIter,
    colMeta: dmRed.colMeta,
    termBlocks: dmRed.termBlocks,
    includeConstant
  });
  const df = Math.max(0, fullFit.rank - redFit.rank);
  const stat = Math.max(0, -2 * (redFit.logLik - fullFit.logLik));
  return {
    stat,
    df,
    p: df > 0 ? safeChi2PValue(stat, df) : 1,
    reducedFit: redFit,
    reducedDm: dmRed
  };
}

/* ============================================================================
 * 7. 3-BLOCK HIERARCHICAL ENGINE WITH ALL 7 SPSS METHODS PER BLOCK
 * ============================================================================ */

export const SPSS_METHODS = [
  { id: "enter", label: "Enter" },
  { id: "forward_cond", label: "Forward: Conditional" },
  { id: "forward_lr", label: "Forward: LR" },
  { id: "forward_wald", label: "Forward: Wald" },
  { id: "backward_cond", label: "Backward: Conditional" },
  { id: "backward_lr", label: "Backward: LR" },
  { id: "backward_wald", label: "Backward: Wald" }
];

export function computePseudoR2(llNull, llModel, sumWeights, y, mu, weights) {
  const nEff = Math.max(sumWeights, 1);
  const llRatio = llNull - llModel; // <= 0 when model improves
  const coxSnell = Math.max(0, 1 - Math.exp((2 / nEff) * llRatio));
  const maxCS = 1 - Math.exp((2 / nEff) * llNull);
  const nagelkerke = maxCS > 1e-12 ? Math.min(1, coxSnell / maxCS) : 0;
  const mcFadden = Math.abs(llNull) > 1e-12 ? Math.max(0, 1 - llModel / llNull) : 0;

  // Tjur's Coefficient of Discrimination: mean(p | Y=1) - mean(p | Y=0)
  let sumP1 = 0, w1 = 0, sumP0 = 0, w0 = 0;
  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) { sumP1 += weights[i] * mu[i]; w1 += weights[i]; }
    else { sumP0 += weights[i] * mu[i]; w0 += weights[i]; }
  }
  const tjur = (w1 > 0 && w0 > 0) ? (sumP1 / w1 - sumP0 / w0) : NaN;

  return { coxSnell, nagelkerke, mcFadden, tjur };
}

/**
 * Evaluates "Variables Not in the Equation" (per-term & simultaneous overall Rao's Score Test).
 */
export function evaluateExcludedTerms(dmCurrent, fitCurrent, candidateTerms, varSpecs, obsMatrixObj, n) {
  const rows = [];
  const allCols = [];

  for (const termId of candidateTerms) {
    const exp = expandTermColumns(termId, varSpecs, obsMatrixObj, n);
    if (exp.cols.length === 0) continue;
    const res = computeRaoScoreTest(dmCurrent.X, fitCurrent, exp.cols);
    rows.push({
      termId,
      score: res.stat,
      df: res.df,
      p: res.p
    });
    for (const c of exp.cols) allCols.push(c);
  }

  const overall = allCols.length > 0
    ? computeRaoScoreTest(dmCurrent.X, fitCurrent, allCols)
    : { stat: NaN, df: 0, p: NaN };

  return { rows, overall };
}

/**
 * Runs 3-Block Hierarchical Binary GLM supporting all 7 SPSS methods independently per block.
 */
export function runHierarchicalBinaryGlm({
  blocks,                  // [{ blockNumber: 1, method: "enter", terms: [...] }, ...]
  varSpecs,
  obsMatrixObj,
  y,
  weights,
  link = "logit",
  includeConstant = true,
  maxIter = 25,
  pEntry = 0.05,
  pRemoval = 0.10
}) {
  const n = y.length;
  let sumW = 0;
  for (let i = 0; i < n; i++) sumW += weights[i];

  // Block 0: Null Model
  const dmNull = assembleDesignMatrix([], varSpecs, obsMatrixObj, n, includeConstant);
  const fitNull = fitBinaryGlm({
    X: dmNull.X,
    y,
    weights,
    link,
    maxIter,
    colMeta: dmNull.colMeta,
    termBlocks: dmNull.termBlocks,
    includeConstant
  });

  // Collect all unique candidate terms across all non-empty blocks for Block 0 Score Tests
  const allSpecifiedTerms = [];
  const seenAll = new Set();
  for (const blk of blocks) {
    for (const t of (blk.terms || [])) {
      if (!seenAll.has(t)) {
        seenAll.add(t);
        allSpecifiedTerms.push(t);
      }
    }
  }
  const block0Excluded = evaluateExcludedTerms(dmNull, fitNull, allSpecifiedTerms, varSpecs, obsMatrixObj, n);

  const fitModelForTerms = (termList) => {
    const dm = assembleDesignMatrix(termList, varSpecs, obsMatrixObj, n, includeConstant);
    const fit = fitBinaryGlm({
      X: dm.X,
      y,
      weights,
      link,
      maxIter,
      colMeta: dm.colMeta,
      termBlocks: dm.termBlocks,
      includeConstant
    });
    return { dm, fit };
  };

  let lockedTerms = [];
  let prevBlockFit = fitNull;
  let prevBlockDm = dmNull;
  const blockResults = [];

  for (const blk of blocks) {
    const method = blk.method || "enter";
    // Filter out terms already locked from earlier blocks
    const lockedSet = new Set(lockedTerms);
    const blockPool = [];
    const seenBlk = new Set();
    for (const t of (blk.terms || [])) {
      if (!lockedSet.has(t) && !seenBlk.has(t)) {
        seenBlk.add(t);
        blockPool.push(t);
      }
    }
    if (blockPool.length === 0) continue;

    const steps = [];
    let currentBlockActive = [];
    let currentDm = prevBlockDm;
    let currentFit = prevBlockFit;

    const makeStepRecord = (stepNum, action, termChanged, prevFitObj, curFitObj, curTerms) => {
      const stepChi2 = -2 * (prevFitObj.logLik - curFitObj.logLik);
      const stepDf = curFitObj.rank - prevFitObj.rank;
      const stepP = stepDf !== 0 ? safeChi2PValue(Math.abs(stepChi2), Math.abs(stepDf)) : NaN;

      const blockChi2 = -2 * (prevBlockFit.logLik - curFitObj.logLik);
      const blockDf = curFitObj.rank - prevBlockFit.rank;
      const blockP = blockDf !== 0 ? safeChi2PValue(Math.abs(blockChi2), Math.abs(blockDf)) : NaN;

      const modelChi2 = Math.max(0, -2 * (fitNull.logLik - curFitObj.logLik));
      const modelDf = Math.max(0, curFitObj.rank - fitNull.rank);
      const modelP = modelDf > 0 ? safeChi2PValue(modelChi2, modelDf) : NaN;

      const r2 = computePseudoR2(fitNull.logLik, curFitObj.logLik, sumW, y, curFitObj.mu, weights);
      const aic = -2 * curFitObj.logLik + 2 * curFitObj.rank;
      const bic = -2 * curFitObj.logLik + Math.log(Math.max(sumW, 1)) * curFitObj.rank;

      return {
        blockNumber: blk.blockNumber,
        step: stepNum,
        action,
        termChanged,
        activeTerms: curTerms.slice(),
        neg2LL: curFitObj.deviance,
        logLik: curFitObj.logLik,
        rank: curFitObj.rank,
        stepChi2,
        stepDf,
        stepP,
        blockChi2,
        blockDf,
        blockP,
        modelChi2,
        modelDf,
        modelP,
        aic,
        bic,
        ...r2
      };
    };

    const evalRemovalCriterion = (mode, activeTermsList, candTerm, curDm, curFit) => {
      const tb = curDm.termBlocks.find((b) => b.termId === candTerm);
      if (!tb || tb.colIndices.length === 0) return { stat: 0, df: 0, p: 1 };

      if (mode === "wald") {
        return computeTermWaldTest(curFit, curFit.covConv, tb.colIndices);
      }
      if (mode === "cond") {
        const res = computeConditionalRemovalTest(curDm.X, y, weights, link, curFit, tb.colIndices);
        if (!res.fallbackRequired) return res;
        // Fallback to LR if conditional covariance is singular
      }
      return computeLrRemovalTest({
        currentTerms: [...lockedTerms, ...activeTermsList],
        termToDrop: candTerm,
        fullFit: curFit,
        varSpecs,
        obsMatrixObj,
        y,
        weights,
        link,
        includeConstant,
        maxIter
      });
    };

    const getCriterionMode = (m) => {
      if (m.endsWith("_wald")) return "wald";
      if (m.endsWith("_cond")) return "cond";
      return "lr";
    };

    if (method === "enter") {
      currentBlockActive = blockPool.slice();
      const fullTerms = [...lockedTerms, ...currentBlockActive];
      const res = fitModelForTerms(fullTerms);
      steps.push(makeStepRecord(1, "Enter", blockPool.join(", "), prevBlockFit, res.fit, fullTerms));
      currentDm = res.dm;
      currentFit = res.fit;
    } else if (method.startsWith("forward_")) {
      const remMode = getCriterionMode(method);
      const visited = new Set([""]);
      let stepNum = 0;
      const maxSteps = Math.max(20, blockPool.length * 4);

      while (stepNum < maxSteps) {
        // 1. Entry check via Rao's Score Test on terms in blockPool \ currentBlockActive
        const remaining = blockPool.filter((t) => !currentBlockActive.includes(t));
        let bestEnter = null;
        for (const cand of remaining) {
          const exp = expandTermColumns(cand, varSpecs, obsMatrixObj, n);
          if (exp.cols.length === 0) continue;
          const sc = computeRaoScoreTest(currentDm.X, currentFit, exp.cols);
          if (Number.isFinite(sc.p) && sc.df > 0 && sc.p <= pEntry) {
            if (!bestEnter || sc.p < bestEnter.p || (sc.p === bestEnter.p && sc.stat > bestEnter.stat)) {
              bestEnter = { term: cand, ...sc };
            }
          }
        }

        if (!bestEnter) break;

        const nextActive = [...currentBlockActive, bestEnter.term];
        const sig = nextActive.slice().sort().join("|");
        if (visited.has(sig)) break;
        visited.add(sig);

        const prevFitStep = currentFit;
        currentBlockActive = nextActive;
        const fullTerms = [...lockedTerms, ...currentBlockActive];
        const res = fitModelForTerms(fullTerms);
        stepNum++;
        steps.push(makeStepRecord(stepNum, "Entered", bestEnter.term, prevFitStep, res.fit, fullTerms));
        currentDm = res.dm;
        currentFit = res.fit;

        // 2. Removal check on currentBlockActive
        while (currentBlockActive.length > 0 && stepNum < maxSteps) {
          let worstRem = null;
          for (const cand of currentBlockActive) {
            const rm = evalRemovalCriterion(remMode, currentBlockActive, cand, currentDm, currentFit);
            const pVal = Number.isFinite(rm.p) ? rm.p : 1;
            if (pVal > pRemoval) {
              if (!worstRem || pVal > worstRem.p) {
                worstRem = { term: cand, p: pVal, stat: rm.stat };
              }
            }
          }
          if (!worstRem) break;

          const prunedActive = currentBlockActive.filter((t) => t !== worstRem.term);
          const pSig = prunedActive.slice().sort().join("|");
          if (visited.has(pSig)) break;
          visited.add(pSig);

          const prevFitRem = currentFit;
          currentBlockActive = prunedActive;
          const fullTermsRem = [...lockedTerms, ...currentBlockActive];
          const resRem = fitModelForTerms(fullTermsRem);
          stepNum++;
          steps.push(makeStepRecord(stepNum, "Removed", worstRem.term, prevFitRem, resRem.fit, fullTermsRem));
          currentDm = resRem.dm;
          currentFit = resRem.fit;
        }
      }
    } else if (method.startsWith("backward_")) {
      const remMode = getCriterionMode(method);
      currentBlockActive = blockPool.slice();
      const visited = new Set([currentBlockActive.slice().sort().join("|")]);

      // Step 1: Fit all block terms
      const fullInitTerms = [...lockedTerms, ...currentBlockActive];
      const initRes = fitModelForTerms(fullInitTerms);
      let stepNum = 1;
      steps.push(makeStepRecord(stepNum, "Enter (Initial)", blockPool.join(", "), prevBlockFit, initRes.fit, fullInitTerms));
      currentDm = initRes.dm;
      currentFit = initRes.fit;

      const maxSteps = Math.max(20, blockPool.length * 4);
      while (stepNum < maxSteps && currentBlockActive.length > 0) {
        // 1. Removal check
        let worstRem = null;
        for (const cand of currentBlockActive) {
          const rm = evalRemovalCriterion(remMode, currentBlockActive, cand, currentDm, currentFit);
          const pVal = Number.isFinite(rm.p) ? rm.p : 1;
          if (pVal > pRemoval) {
            if (!worstRem || pVal > worstRem.p) {
              worstRem = { term: cand, p: pVal, stat: rm.stat };
            }
          }
        }
        if (!worstRem) break;

        const prunedActive = currentBlockActive.filter((t) => t !== worstRem.term);
        const pSig = prunedActive.slice().sort().join("|");
        if (visited.has(pSig)) break;
        visited.add(pSig);

        const prevFitRem = currentFit;
        currentBlockActive = prunedActive;
        const fullTermsRem = [...lockedTerms, ...currentBlockActive];
        const resRem = fitModelForTerms(fullTermsRem);
        stepNum++;
        steps.push(makeStepRecord(stepNum, "Removed", worstRem.term, prevFitRem, resRem.fit, fullTermsRem));
        currentDm = resRem.dm;
        currentFit = resRem.fit;

        // 2. Re-entry check via Rao's Score Test on removed terms in this block
        while (stepNum < maxSteps) {
          const removedPool = blockPool.filter((t) => !currentBlockActive.includes(t));
          let bestReEnter = null;
          for (const cand of removedPool) {
            const exp = expandTermColumns(cand, varSpecs, obsMatrixObj, n);
            if (exp.cols.length === 0) continue;
            const sc = computeRaoScoreTest(currentDm.X, currentFit, exp.cols);
            if (Number.isFinite(sc.p) && sc.df > 0 && sc.p <= pEntry) {
              if (!bestReEnter || sc.p < bestReEnter.p) {
                bestReEnter = { term: cand, ...sc };
              }
            }
          }
          if (!bestReEnter) break;

          const reActive = [...currentBlockActive, bestReEnter.term];
          const rSig = reActive.slice().sort().join("|");
          if (visited.has(rSig)) break;
          visited.add(rSig);

          const prevFitRe = currentFit;
          currentBlockActive = reActive;
          const fullTermsRe = [...lockedTerms, ...currentBlockActive];
          const resRe = fitModelForTerms(fullTermsRe);
          stepNum++;
          steps.push(makeStepRecord(stepNum, "Re-entered", bestReEnter.term, prevFitRe, resRe.fit, fullTermsRe));
          currentDm = resRe.dm;
          currentFit = resRe.fit;
        }
      }
    }

    // Excluded terms remaining from this block (and any unselected terms in current block)
    const excludedInBlock = blockPool.filter((t) => !currentBlockActive.includes(t));
    const finalTermsBlock = [...lockedTerms, ...currentBlockActive];
    const blockExcludedStats = evaluateExcludedTerms(currentDm, currentFit, excludedInBlock, varSpecs, obsMatrixObj, n);

    // Block summary relative to previous block and null model
    const blockChi2 = -2 * (prevBlockFit.logLik - currentFit.logLik);
    const blockDf = currentFit.rank - prevBlockFit.rank;
    const blockP = blockDf !== 0 ? safeChi2PValue(Math.abs(blockChi2), Math.abs(blockDf)) : NaN;
    const modelChi2 = Math.max(0, -2 * (fitNull.logLik - currentFit.logLik));
    const modelDf = Math.max(0, currentFit.rank - fitNull.rank);
    const modelP = modelDf > 0 ? safeChi2PValue(modelChi2, modelDf) : NaN;
    const r2 = computePseudoR2(fitNull.logLik, currentFit.logLik, sumW, y, currentFit.mu, weights);
    const aic = -2 * currentFit.logLik + 2 * currentFit.rank;
    const bic = -2 * currentFit.logLik + Math.log(Math.max(sumW, 1)) * currentFit.rank;

    blockResults.push({
      blockNumber: blk.blockNumber,
      method,
      methodLabel: (SPSS_METHODS.find((m) => m.id === method) || {}).label || method,
      candidateTerms: blockPool,
      selectedTerms: currentBlockActive.slice(),
      excludedTerms: excludedInBlock,
      cumulativeTerms: finalTermsBlock.slice(),
      steps,
      dm: currentDm,
      fit: currentFit,
      excludedStats: blockExcludedStats,
      summary: {
        neg2LL: currentFit.deviance,
        logLik: currentFit.logLik,
        rank: currentFit.rank,
        blockChi2,
        blockDf,
        blockP,
        modelChi2,
        modelDf,
        modelP,
        aic,
        bic,
        ...r2
      }
    });

    lockedTerms = finalTermsBlock;
    prevBlockFit = currentFit;
    prevBlockDm = currentDm;
  }

  const finalBlock = blockResults.length > 0 ? blockResults[blockResults.length - 1] : null;
  const finalDm = finalBlock ? finalBlock.dm : dmNull;
  const finalFit = finalBlock ? finalBlock.fit : fitNull;
  const finalTerms = finalBlock ? finalBlock.cumulativeTerms : [];

  // All excluded terms across all blocks at the final model
  const finalExcludedTerms = allSpecifiedTerms.filter((t) => !finalTerms.includes(t));
  const finalExcludedStats = evaluateExcludedTerms(finalDm, finalFit, finalExcludedTerms, varSpecs, obsMatrixObj, n);

  return {
    dmNull,
    fitNull,
    block0Excluded,
    blockResults,
    finalDm,
    finalFit,
    finalTerms,
    finalExcludedStats,
    sumWeights: sumW
  };
}

/* ============================================================================
 * 8. TYPE III (DROP-1) LIKELIHOOD RATIO TESTS, VIF/GVIF & AVERAGE MARGINAL EFFECTS
 * ============================================================================ */

/**
 * Type III (Drop-1) Likelihood Ratio Test for every predictor term in the final model.
 * Immune to Hauck-Donner Effect and provides omnibus significance for multi-df factors.
 */
export function computeTypeIIILrTests({
  finalTerms,
  finalFit,
  varSpecs,
  obsMatrixObj,
  y,
  weights,
  link,
  includeConstant,
  maxIter
}) {
  const rows = [];
  for (const termId of finalTerms) {
    const res = computeLrRemovalTest({
      currentTerms: finalTerms,
      termToDrop: termId,
      fullFit: finalFit,
      varSpecs,
      obsMatrixObj,
      y,
      weights,
      link,
      includeConstant,
      maxIter
    });
    rows.push({
      termId,
      neg2LLReduced: res.reducedFit.deviance,
      lrChi2: res.stat,
      df: res.df,
      p: res.p
    });
  }
  return rows;
}

/**
 * Information-Weighted VIF & Generalized VIF (exact R car::vif() parity for GLMs).
 * Computed from the correlation matrix of non-intercept parameter estimates.
 */
export function computeGlmVif(finalDm, finalFit) {
  const nonIntIndices = [];
  for (let j = 0; j < finalFit.beta.length; j++) {
    if (!finalDm.colMeta[j]?.isIntercept && !finalFit.aliased[j]) {
      nonIntIndices.push(j);
    }
  }
  const m = nonIntIndices.length;
  if (m < 2) return [];

  // Build correlation matrix R of non-intercept parameter covariance
  const H = finalFit.covConv;
  const se = nonIntIndices.map((j) => Math.sqrt(Math.max(1e-18, H[j][j])));
  const R = Array.from({ length: m }, (_, a) =>
    Array.from({ length: m }, (_, b) => {
      if (a === b) return 1;
      const val = H[nonIntIndices[a]][nonIntIndices[b]] / (se[a] * se[b]);
      return Math.max(-0.999999, Math.min(0.999999, val));
    })
  );

  const logDetR = matrixLogDetSPD(R);
  const idxMap = new Map();
  nonIntIndices.forEach((origIdx, pos) => idxMap.set(origIdx, pos));

  const results = [];
  for (const tb of finalDm.termBlocks) {
    const subPos = tb.colIndices
      .filter((j) => idxMap.has(j))
      .map((j) => idxMap.get(j));
    const df = subPos.length;
    if (df === 0) continue;

    const compPos = [];
    const subSet = new Set(subPos);
    for (let k = 0; k < m; k++) {
      if (!subSet.has(k)) compPos.push(k);
    }
    if (compPos.length === 0) continue;

    const R11 = subPos.map((a) => subPos.map((b) => R[a][b]));
    const R22 = compPos.map((a) => compPos.map((b) => R[a][b]));
    const logDet11 = matrixLogDetSPD(R11);
    const logDet22 = matrixLogDetSPD(R22);

    let gvif = NaN;
    if (Number.isFinite(logDetR) && Number.isFinite(logDet11) && Number.isFinite(logDet22)) {
      gvif = Math.exp(Math.max(0, logDet11 + logDet22 - logDetR));
    }
    const gvifAdj = Number.isFinite(gvif) ? Math.pow(gvif, 1 / (2 * df)) : NaN;
    const eqVif = Number.isFinite(gvifAdj) ? gvifAdj * gvifAdj : NaN;
    const tolerance = Number.isFinite(eqVif) && eqVif > 0 ? 1 / eqVif : NaN;

    results.push({
      termId: tb.termId,
      df,
      gvif,
      gvifScaled: gvifAdj,
      vif: df === 1 ? gvif : eqVif,
      tolerance
    });
  }

  return results;
}

/**
 * Average Marginal Effects (AME) with exact Delta Method Standard Errors
 * Matches STATA `margins, dydx(*)` for both continuous covariates and categorical factors,
 * automatically accounting for interaction terms and active VCE (Conventional / Robust / Cluster).
 */
export function computeAverageMarginalEffects({
  finalDm,
  finalFit,
  covMatrix,
  obsMatrixObj,
  weights,
  link = "logit",
  ciLevel = 95
}) {
  const linkFn = getLinkFunction(link);
  const { designSpec } = finalDm;
  const { varSpecs, terms } = designSpec;
  const n = finalFit.mu.length;
  const p = finalFit.beta.length;
  if (p === 0 || terms.length === 0) return [];

  let sumW = 0;
  for (let i = 0; i < n; i++) sumW += weights[i];
  if (sumW <= 0) return [];

  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);

  // Unique base variables present in the final model
  const baseVars = [];
  const seen = new Set();
  for (const t of terms) {
    for (const part of parseTermParts(t)) {
      if (!seen.has(part) && varSpecs[part]) {
        seen.add(part);
        baseVars.push(part);
      }
    }
  }

  const results = [];

  for (const vName of baseVars) {
    const spec = varSpecs[vName];

    if (spec.isFactor) {
      // Discrete change: P(Y=1 | X_v = level_c) - P(Y=1 | X_v = refLevel)
      const refVal = spec.refVal;
      for (let m = 0; m < spec.nonRefIndices.length; m++) {
        const targetIdx = spec.nonRefIndices[m];
        const targetVal = spec.levels[targetIdx];

        let sumME = 0;
        const grad = new Array(p).fill(0);

        for (let i = 0; i < n; i++) {
          const wI = weights[i];
          const xRef = evaluateDesignRow(designSpec, obsMatrixObj, i, { [vName]: refVal });
          const xTgt = evaluateDesignRow(designSpec, obsMatrixObj, i, { [vName]: targetVal });

          let etaRef = 0, etaTgt = 0;
          for (let j = 0; j < p; j++) {
            etaRef += xRef[j] * finalFit.beta[j];
            etaTgt += xTgt[j] * finalFit.beta[j];
          }

          const pRef = linkFn.invLink(etaRef);
          const pTgt = linkFn.invLink(etaTgt);
          const fRef = linkFn.dMuDEta(etaRef);
          const fTgt = linkFn.dMuDEta(etaTgt);

          sumME += wI * (pTgt - pRef);
          for (let j = 0; j < p; j++) {
            grad[j] += wI * (fTgt * xTgt[j] - fRef * xRef[j]);
          }
        }

        const ame = sumME / sumW;
        for (let j = 0; j < p; j++) grad[j] /= sumW;

        const Vg = matVecMul(covMatrix, grad);
        let varAme = 0;
        for (let j = 0; j < p; j++) varAme += grad[j] * Vg[j];
        const se = Math.sqrt(Math.max(0, varAme));
        const z = se > 1e-15 ? ame / se : NaN;
        const pVal = Number.isFinite(z) ? safeChi2PValue(z * z, 1) : NaN;

        results.push({
          label: `${vName} (${spec.levelLabels[targetIdx]} vs ${spec.refLabel})`,
          type: "Discrete",
          ame,
          se,
          z,
          p: pVal,
          ciLower: ame - zCrit * se,
          ciUpper: ame + zCrit * se
        });
      }
    } else {
      // Continuous covariate: dy/dx = f(eta) * d(eta)/dx
      const h = 1e-5;
      let sumME = 0;
      const grad = new Array(p).fill(0);

      for (let i = 0; i < n; i++) {
        const wI = weights[i];
        const origVal = Number(obsMatrixObj[vName][i]);
        const xPlus = evaluateDesignRow(designSpec, obsMatrixObj, i, { [vName]: origVal + h });
        const xMinus = evaluateDesignRow(designSpec, obsMatrixObj, i, { [vName]: origVal - h });

        const dXdVar = new Array(p);
        let dEtaDVar = 0;
        for (let j = 0; j < p; j++) {
          dXdVar[j] = (xPlus[j] - xMinus[j]) / (2 * h);
          dEtaDVar += dXdVar[j] * finalFit.beta[j];
        }

        const etaI = finalFit.eta[i];
        const f1 = linkFn.dMuDEta(etaI);
        const f2 = linkFn.d2MuDEta2(etaI);
        const xi = finalDm.X[i];

        sumME += wI * (f1 * dEtaDVar);
        for (let j = 0; j < p; j++) {
          grad[j] += wI * (f2 * xi[j] * dEtaDVar + f1 * dXdVar[j]);
        }
      }

      const ame = sumME / sumW;
      for (let j = 0; j < p; j++) grad[j] /= sumW;

      const Vg = matVecMul(covMatrix, grad);
      let varAme = 0;
      for (let j = 0; j < p; j++) varAme += grad[j] * Vg[j];
      const se = Math.sqrt(Math.max(0, varAme));
      const z = se > 1e-15 ? ame / se : NaN;
      const pVal = Number.isFinite(z) ? safeChi2PValue(z * z, 1) : NaN;

      results.push({
        label: vName,
        type: "dy/dx",
        ame,
        se,
        z,
        p: pVal,
        ciLower: ame - zCrit * se,
        ciUpper: ame + zCrit * se
      });
    }
  }

  return results;
}

/* ============================================================================
 * 9. PARAMETER TABLE & COVARIANCE/CORRELATION MATRIX BUILDERS
 * ============================================================================ */

export function buildParameterTableRows({
  dm,
  fit,
  covMatrix,
  link = "logit",
  ciLevel = 95
}) {
  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  const showExpB = link === "logit" || link === "cloglog";
  const rows = [];

  // Map col index -> termBlock for inserting SPSS-style multi-df overall factor header rows
  const blockStartMap = new Map();
  for (const tb of dm.termBlocks) {
    if (tb.colIndices.length > 1) {
      blockStartMap.set(tb.startCol, tb);
    }
  }

  for (let j = 0; j < fit.beta.length; j++) {
    // Insert omnibus multivariate Wald row before multi-df categorical/interaction block
    if (blockStartMap.has(j)) {
      const tb = blockStartMap.get(j);
      const omniW = computeTermWaldTest(fit, covMatrix, tb.colIndices);
      rows.push({
        isTermHeader: true,
        colIndex: -1,
        term: tb.termId,
        b: null,
        se: null,
        wald: omniW.stat,
        z: null,
        df: omniW.df,
        p: omniW.p,
        expB: null,
        ciLower: null,
        ciUpper: null,
        expCiLower: null,
        expCiUpper: null,
        aliased: false
      });
    }

    const meta = dm.colMeta[j];
    const isAliased = Boolean(fit.aliased[j]);
    if (isAliased) {
      rows.push({
        isTermHeader: false,
        colIndex: j,
        term: `${meta.label} (redundant)`,
        b: 0,
        se: NaN,
        wald: NaN,
        z: NaN,
        df: 0,
        p: NaN,
        expB: NaN,
        ciLower: NaN,
        ciUpper: NaN,
        expCiLower: NaN,
        expCiUpper: NaN,
        aliased: true
      });
      continue;
    }

    const b = fit.beta[j];
    const se = Math.sqrt(Math.max(0, covMatrix[j][j]));
    const z = se > 1e-15 ? b / se : NaN;
    const wald = Number.isFinite(z) ? z * z : NaN;
    const pVal = Number.isFinite(wald) ? safeChi2PValue(wald, 1) : NaN;
    const ciLower = b - zCrit * se;
    const ciUpper = b + zCrit * se;
    const safeExp = (x) => (x > 700 ? Infinity : x < -700 ? 0 : Math.exp(x));

    rows.push({
      isTermHeader: false,
      colIndex: j,
      term: meta.label,
      b,
      se,
      wald,
      z,
      df: 1,
      p: pVal,
      expB: showExpB ? safeExp(b) : null,
      ciLower,
      ciUpper,
      expCiLower: showExpB ? safeExp(ciLower) : null,
      expCiUpper: showExpB ? safeExp(ciUpper) : null,
      aliased: false
    });
  }

  return rows;
}

export function buildCovCorMatrices(dm, fit, covMatrix) {
  const active = [];
  for (let j = 0; j < fit.beta.length; j++) {
    if (!fit.aliased[j]) active.push(j);
  }
  const labels = active.map((j) => dm.colMeta[j].shortLabel || dm.colMeta[j].label);
  const se = active.map((j) => Math.sqrt(Math.max(1e-18, covMatrix[j][j])));

  const covRows = active.map((a, rIdx) => {
    const row = [labels[rIdx]];
    for (let cIdx = 0; cIdx < active.length; cIdx++) {
      row.push(covMatrix[a][active[cIdx]]);
    }
    return row;
  });

  const corRows = active.map((a, rIdx) => {
    const row = [labels[rIdx]];
    for (let cIdx = 0; cIdx < active.length; cIdx++) {
      const val = rIdx === cIdx ? 1 : covMatrix[a][active[cIdx]] / (se[rIdx] * se[cIdx]);
      row.push(Math.max(-1, Math.min(1, val)));
    }
    return row;
  });

  return {
    headers: ["Parameter", ...labels],
    covRows,
    corRows
  };
}
