/**
 * js/modules/panel/dynamicGmmCore.js
 * Core Vanilla JS Dynamic Panel Data GMM Engine for SAT (Statistikian Analytic Tools)
 * Revision v1.1 — Full STATA xtabond2 / xtdpd / ivregress & R plm parity
 *
 * Supports:
 * - Difference GMM (Arellano-Bond, 1991)
 * - System GMM (Arellano-Bover, 1995; Blundell-Bond, 1998)
 * - Anderson-Hsiao IV (1981/1982: level & differenced instruments)
 * - Transformations: First Differences (FD) & Forward Orthogonal Deviations (FOD)
 * - Steps: One-Step, Two-Step, Iterated GMM (igmm)
 * - Initial Weighting Matrix H: Auto (xtabond2), h(2) (STATA xtdpd/xtdpdsys/plm), h(3), h(1)
 * - VCE: Conventional, Arellano Cluster-Robust, Windmeijer (2005), Iterated Windmeijer
 * - Instrument Controls: Per-equation dgmmiv/lgmmiv/div/liv (xtdpd parity), Collapse, Block Zero-Preserving PCA
 * - Scale-Invariant Diagonal Equilibration for high-order polynomials (X^2, X^3)
 */

import {
  zeros,
  identity,
  transpose,
  dot,
  matMul,
  matVecMul,
  addMat,
  scaleMat
} from "../../core/math/linalg.js";

import {
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

// ============================================================================
// 1. CONSTANTS & ENUMERATIONS
// ============================================================================

export const DYNAMIC_GMM_METHODS = Object.freeze({
  SYSTEM: "system",
  DIFFERENCE: "difference",
  AH_LEVEL: "ah-level",
  AH_DIFF: "ah-diff"
});

export const DYNAMIC_TRANSFORMS = Object.freeze({
  FD: "fd",
  FOD: "fod"
});

export const DYNAMIC_STEPS = Object.freeze({
  ONESTEP: "onestep",
  TWOSTEP: "twostep",
  ITERATED: "iterated"
});

export const DYNAMIC_H_MODES = Object.freeze({
  AUTO: "auto",
  H1: "h1",
  H2: "h2",
  H3: "h3"
});

export const DYNAMIC_VCE_MODES = Object.freeze({
  ROBUST: "robust",
  CONVENTIONAL: "conventional"
});

export const REGRESSOR_ROLES = Object.freeze({
  ENDOGENOUS: "endogenous",
  PREDETERMINED: "predetermined",
  EXOGENOUS: "exogenous"
});

export const INSTRUMENT_EQUATIONS = Object.freeze({
  BOTH: "both",
  DIFF: "diff",
  LEVEL: "level",
  SPLIT: "split"
});

export const CONTRAST_SCHEMES = Object.freeze([
  "indicator",
  "simple",
  "difference",
  "helmert",
  "repeated",
  "polynomial",
  "deviation"
]);

const MAX_RAW_INSTRUMENT_COLS = 500;

// ============================================================================
// 2. FAST NUMERICAL LINEAR ALGEBRA (HOUSEHOLDER-QL, EQUILIBRATED PINV, QR)
// ============================================================================

/**
 * Symmetric eigendecomposition via Householder tridiagonalization (tred2)
 * and implicit QL shift (tql2). Guaranteed machine-precision orthonormal
 * eigenvectors stored as columns: vectors[row][col], sorted descending by eigenvalue.
 */
export function symmetricEigenDecomp(A) {
  const n = A.length;
  if (n === 0) return { values: [], vectors: [] };
  if (n === 1) return { values: [A[0][0]], vectors: [[1]] };

  const V = new Array(n);
  for (let i = 0; i < n; i++) {
    V[i] = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      V[i][j] = 0.5 * (A[i][j] + A[j][i]);
    }
  }

  const d = new Float64Array(n);
  const e = new Float64Array(n);

  for (let j = 0; j < n; j++) {
    d[j] = V[n - 1][j];
  }

  for (let i = n - 1; i > 0; i--) {
    let scale = 0.0;
    let h = 0.0;
    for (let k = 0; k < i; k++) {
      scale += Math.abs(d[k]);
    }

    if (scale === 0.0) {
      e[i] = d[i - 1];
      for (let j = 0; j < i; j++) {
        d[j] = V[i - 1][j];
        V[i][j] = 0.0;
        V[j][i] = 0.0;
      }
    } else {
      for (let k = 0; k < i; k++) {
        d[k] /= scale;
        h += d[k] * d[k];
      }
      let f = d[i - 1];
      let g = Math.sqrt(h);
      if (f > 0) g = -g;
      e[i] = scale * g;
      h = h - f * g;
      d[i - 1] = f - g;

      for (let j = 0; j < i; j++) {
        e[j] = 0.0;
      }

      for (let j = 0; j < i; j++) {
        f = d[j];
        V[j][i] = f;
        g = e[j] + V[j][j] * f;
        for (let k = j + 1; k <= i - 1; k++) {
          g += V[k][j] * d[k];
          e[k] += V[k][j] * f;
        }
        e[j] = g;
      }

      f = 0.0;
      for (let j = 0; j < i; j++) {
        e[j] /= h;
        f += e[j] * d[j];
      }
      const hh = f / (h + h);
      for (let j = 0; j < i; j++) {
        e[j] -= hh * d[j];
      }
      for (let j = 0; j < i; j++) {
        f = d[j];
        g = e[j];
        for (let k = j; k <= i - 1; k++) {
          V[k][j] -= f * e[k] + g * d[k];
        }
        d[j] = V[i - 1][j];
        V[i][j] = 0.0;
      }
    }
    d[i] = h;
  }

  for (let i = 0; i < n - 1; i++) {
    V[n - 1][i] = V[i][i];
    V[i][i] = 1.0;
    const h = d[i + 1];
    if (h !== 0.0) {
      for (let k = 0; k <= i; k++) {
        d[k] = V[k][i + 1] / h;
      }
      for (let j = 0; j <= i; j++) {
        let g = 0.0;
        for (let k = 0; k <= i; k++) {
          g += V[k][i + 1] * V[k][j];
        }
        for (let k = 0; k <= i; k++) {
          V[k][j] -= g * d[k];
        }
      }
    }
    for (let k = 0; k <= i; k++) {
      V[k][i + 1] = 0.0;
    }
  }

  for (let j = 0; j < n; j++) {
    d[j] = V[n - 1][j];
    V[n - 1][j] = 0.0;
  }
  V[n - 1][n - 1] = 1.0;
  e[0] = 0.0;

  for (let i = 1; i < n; i++) {
    e[i - 1] = e[i];
  }
  e[n - 1] = 0.0;

  let f = 0.0;
  let tst1 = 0.0;
  const eps = Math.pow(2.0, -52.0);

  for (let l = 0; l < n; l++) {
    tst1 = Math.max(tst1, Math.abs(d[l]) + Math.abs(e[l]));
    let m = l;
    while (m < n) {
      if (Math.abs(e[m]) <= eps * tst1) break;
      m++;
    }

    if (m > l) {
      let iter = 0;
      do {
        iter++;
        if (iter > 100) break;

        let g = d[l];
        let p = (d[l + 1] - g) / (2.0 * e[l]);
        let r = Math.hypot(p, 1.0);
        if (p < 0) r = -r;
        d[l] = e[l] / (p + r);
        d[l + 1] = e[l] * (p + r);
        const dl1 = d[l + 1];
        let h = g - d[l];
        for (let i = l + 2; i < n; i++) {
          d[i] -= h;
        }
        f += h;

        p = d[m];
        let c = 1.0;
        let c2 = c;
        let c3 = c;
        const el1 = e[l + 1];
        let s = 0.0;
        let s2 = 0.0;

        for (let i = m - 1; i >= l; i--) {
          c3 = c2;
          c2 = c;
          s2 = s;
          g = c * e[i];
          h = c * p;
          r = Math.hypot(p, e[i]);
          e[i + 1] = s * r;
          s = e[i] / r;
          c = p / r;
          p = c * d[i] - s * g;
          d[i + 1] = h + s * (c * g + s * d[i]);

          for (let k = 0; k < n; k++) {
            h = V[k][i + 1];
            V[k][i + 1] = s * V[k][i] + c * h;
            V[k][i] = c * V[k][i] - s * h;
          }
        }

        p = (-s * s2 * c3 * el1 * e[l]) / dl1;
        e[l] = s * p;
        d[l] = c * p;
      } while (Math.abs(e[l]) > eps * tst1);
    }
    d[l] += f;
    e[l] = 0.0;
  }

  const order = Array.from({ length: n }, (_, idx) => idx);
  order.sort((a, b) => d[b] - d[a]);

  const values = new Array(n);
  const vectors = zeros(n, n);
  for (let col = 0; col < n; col++) {
    const src = order[col];
    values[col] = d[src];
    for (let row = 0; row < n; row++) {
      vectors[row][col] = V[row][src];
    }
  }

  return { values, vectors };
}

/**
 * Moore-Penrose generalized inverse for symmetric matrices (raw unscaled).
 */
export function pinvSymmetric(A, tol = 1e-11, psdOnly = true) {
  const n = A.length;
  if (n === 0) {
    return { inv: [], rank: 0, maxEig: 0, minPosEig: 0, isSingular: false };
  }

  const { values, vectors } = symmetricEigenDecomp(A);
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const av = Math.abs(values[i]);
    if (av > maxAbs) maxAbs = av;
  }

  const cutoff = maxAbs * tol;
  const inv = zeros(n, n);
  let rank = 0;
  let minPosEig = Infinity;

  for (let k = 0; k < n; k++) {
    const lam = values[k];
    const keep = psdOnly ? lam > cutoff : Math.abs(lam) > cutoff;
    if (keep) {
      rank++;
      if (lam > 0 && lam < minPosEig) minPosEig = lam;
      const invLam = 1.0 / lam;
      for (let i = 0; i < n; i++) {
        const vik = vectors[i][k] * invLam;
        for (let j = i; j < n; j++) {
          inv[i][j] += vik * vectors[j][k];
        }
      }
    }
  }

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      inv[i][j] = inv[j][i];
    }
  }

  return {
    inv,
    rank,
    maxEig: values[0] ?? 0,
    minPosEig: Number.isFinite(minPosEig) ? minPosEig : 0,
    isSingular: rank < n
  };
}

/**
 * Scale-invariant symmetric generalized inverse via diagonal equilibration:
 * S = D^-1 A D^-1 (unit positive diagonal), inv(A) = D^-1 pinv(S) D^-1.
 * Prevents false rank deficiency when predictors/instruments have vastly
 * different magnitudes (e.g., cubic terms X^3 alongside 0/1 time dummies).
 */
export function pinvSymmetricEquilibrated(A, tol = 1e-11, psdOnly = true) {
  const n = A.length;
  if (n === 0) {
    return { inv: [], rank: 0, maxEig: 0, minPosEig: 0, isSingular: false };
  }

  const d = new Float64Array(n);
  const active = new Uint8Array(n);
  let activeCount = 0;
  for (let i = 0; i < n; i++) {
    const diagAbs = Math.abs(A[i][i]);
    if (diagAbs > 1e-24 && Number.isFinite(diagAbs)) {
      d[i] = Math.sqrt(diagAbs);
      active[i] = 1;
      activeCount++;
    } else {
      d[i] = 1.0;
      active[i] = 0;
    }
  }

  if (activeCount === 0) {
    return { inv: zeros(n, n), rank: 0, maxEig: 0, minPosEig: 0, isSingular: true };
  }

  const S = zeros(n, n);
  for (let i = 0; i < n; i++) {
    if (!active[i]) continue;
    for (let j = i; j < n; j++) {
      if (!active[j]) continue;
      const val = (0.5 * (A[i][j] + A[j][i])) / (d[i] * d[j]);
      S[i][j] = val;
      S[j][i] = val;
    }
  }

  const res = pinvSymmetric(S, tol, psdOnly);
  const inv = zeros(n, n);
  for (let i = 0; i < n; i++) {
    if (!active[i]) continue;
    for (let j = i; j < n; j++) {
      if (!active[j]) continue;
      const val = res.inv[i][j] / (d[i] * d[j]);
      inv[i][j] = val;
      inv[j][i] = val;
    }
  }

  return {
    inv,
    rank: res.rank,
    maxEig: res.maxEig,
    minPosEig: res.minPosEig,
    isSingular: res.rank < n
  };
}

/**
 * Enforces positive semi-definiteness of a symmetric covariance matrix
 * by clipping tiny numerical negative eigenvalues to zero.
 */
export function enforcePsdSymmetric(V) {
  const n = V.length;
  if (n === 0) return { matrix: [], clipped: false };
  const { values, vectors } = symmetricEigenDecomp(V);
  let clipped = false;
  const out = zeros(n, n);
  for (let k = 0; k < n; k++) {
    let lam = values[k];
    if (lam < 0) {
      clipped = true;
      lam = 0;
    }
    if (lam > 0) {
      for (let i = 0; i < n; i++) {
        const vik = vectors[i][k] * lam;
        for (let j = i; j < n; j++) {
          out[i][j] += vik * vectors[j][k];
        }
      }
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      out[i][j] = out[j][i];
    }
  }
  return { matrix: out, clipped };
}

/**
 * 2-Pass Modified Gram-Schmidt rank-revealing column screener.
 * Scale-invariant so high-magnitude variables are never falsely dropped.
 */
export function qrColumnRankScreen(X, tol = 1e-9) {
  const m = X.length;
  if (m === 0) return { keepIndices: [], dropIndices: [], rank: 0 };
  const K = X[0].length;
  if (K === 0) return { keepIndices: [], dropIndices: [], rank: 0 };

  const Q = [];
  const keepIndices = [];
  const dropIndices = [];

  for (let j = 0; j < K; j++) {
    let normSq = 0;
    const u = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      const val = X[i][j];
      u[i] = val;
      normSq += val * val;
    }
    const colNorm = Math.sqrt(normSq);
    if (colNorm <= 1e-12 || !Number.isFinite(colNorm)) {
      dropIndices.push(j);
      continue;
    }

    for (let i = 0; i < m; i++) u[i] /= colNorm;

    for (let pass = 0; pass < 2; pass++) {
      for (let q = 0; q < Q.length; q++) {
        const qVec = Q[q];
        let proj = 0;
        for (let i = 0; i < m; i++) proj += qVec[i] * u[i];
        for (let i = 0; i < m; i++) u[i] -= proj * qVec[i];
      }
    }

    let remSq = 0;
    for (let i = 0; i < m; i++) remSq += u[i] * u[i];
    const remNorm = Math.sqrt(remSq);

    if (remNorm > tol && Number.isFinite(remNorm)) {
      for (let i = 0; i < m; i++) u[i] /= remNorm;
      Q.push(u);
      keepIndices.push(j);
    } else {
      dropIndices.push(j);
    }
  }

  return { keepIndices, dropIndices, rank: keepIndices.length };
}

/**
 * General Linear Contrast Wald Test: H0: R * beta = r
 * Uses equilibrated symmetric inverse to stay invariant to regressor scale.
 */
export function computeLinearContrastWald(beta, vcov, R, r = null, options = {}) {
  const { small = false, dfDenom = null } = options;
  const q = R.length;
  if (q === 0) return null;

  const rVec = r ? r : new Array(q).fill(0);
  const diff = new Array(q);
  for (let i = 0; i < q; i++) {
    let s = 0;
    for (let j = 0; j < beta.length; j++) s += R[i][j] * beta[j];
    diff[i] = s - rVec[i];
  }

  const RV = matMul(R, vcov);
  const RVRt = matMul(RV, transpose(R));
  const { inv: RVRtInv, rank } = pinvSymmetricEquilibrated(RVRt, 1e-11, true);
  if (rank === 0) return null;

  const tmp = matVecMul(RVRtInv, diff);
  const chi2 = Math.max(0, dot(diff, tmp));

  if (small && Number.isFinite(dfDenom) && dfDenom > 0) {
    const fStat = chi2 / rank;
    const pValue = fPValue(fStat, rank, dfDenom);
    return {
      type: "F",
      statistic: fStat,
      chi2,
      df1: rank,
      df2: dfDenom,
      pValue
    };
  }

  return {
    type: "chi2",
    statistic: chi2,
    chi2,
    df1: rank,
    df2: null,
    pValue: chiSquarePValue(chi2, rank)
  };
}

/**
 * Subset Joint Wald Test: H0: beta[indices] = nullValues (default 0)
 */
export function computeWaldTest(beta, vcov, indices, options = {}) {
  if (!indices || indices.length === 0) return null;
  const R = zeros(indices.length, beta.length);
  for (let i = 0; i < indices.length; i++) {
    R[i][indices[i]] = 1;
  }
  return computeLinearContrastWald(beta, vcov, R, options.nullValues || null, options);
}

/**
 * Parameter inference table (SE, z/t, p-value, CI).
 */
export function computeParamInference(beta, vcov, options = {}) {
  const { small = false, dfDenom = null, ciLevel = 95 } = options;
  const alpha = 1 - ciLevel / 100;
  const useT = small && Number.isFinite(dfDenom) && dfDenom > 0;
  const crit = useT
    ? studentTQuantile(1 - alpha / 2, dfDenom)
    : normalQuantile(1 - alpha / 2);

  return beta.map((b, k) => {
    const v = vcov[k] ? vcov[k][k] : NaN;
    const se = Number.isFinite(v) && v >= 0 ? Math.sqrt(v) : NaN;
    const stat = Number.isFinite(se) && se > 0 ? b / se : NaN;
    const pValue = Number.isFinite(stat)
      ? useT
        ? studentTPValueTwoTailed(stat, dfDenom)
        : 2 * (1 - normalCDF(Math.abs(stat)))
      : NaN;
    return {
      estimate: b,
      se,
      stat,
      statType: useT ? "t" : "z",
      df: useT ? dfDenom : null,
      pValue,
      ciLow: Number.isFinite(se) ? b - crit * se : NaN,
      ciHigh: Number.isFinite(se) ? b + crit * se : NaN
    };
  });
}

// ============================================================================
// 3. SPSS 7-SCHEME FACTOR CONTRAST CODING
// ============================================================================

export function buildSpssContrastMatrix(levels, scheme = "indicator", refCategory = "last") {
  const K = levels.length;
  if (K <= 1) return { matrix: [], colLabels: [], refIndex: 0 };

  let refIdx = K - 1;
  if (refCategory === "first") {
    refIdx = 0;
  } else if (refCategory !== "last") {
    const found = levels.findIndex((lv) => String(lv.raw) === String(refCategory));
    if (found >= 0) refIdx = found;
  }

  const M = zeros(K, K - 1);
  const colLabels = [];

  if (scheme === "indicator") {
    let col = 0;
    for (let i = 0; i < K; i++) {
      if (i === refIdx) continue;
      M[i][col] = 1;
      colLabels.push(`${levels[i].label} vs ${levels[refIdx].label}`);
      col++;
    }
  } else if (scheme === "simple") {
    let col = 0;
    for (let i = 0; i < K; i++) {
      if (i === refIdx) continue;
      for (let r = 0; r < K; r++) {
        M[r][col] = r === i ? (K - 1) / K : -1 / K;
      }
      colLabels.push(`${levels[i].label} vs ${levels[refIdx].label}`);
      col++;
    }
  } else if (scheme === "deviation") {
    let col = 0;
    for (let i = 0; i < K; i++) {
      if (i === refIdx) continue;
      M[i][col] = 1;
      M[refIdx][col] = -1;
      colLabels.push(`${levels[i].label} vs Mean`);
      col++;
    }
  } else if (scheme === "difference") {
    for (let c = 0; c < K - 1; c++) {
      const target = c + 1;
      const denom = target + 1;
      for (let r = 0; r < target; r++) M[r][c] = -1 / denom;
      M[target][c] = target / denom;
      colLabels.push(`${levels[target].label} vs Prev`);
    }
  } else if (scheme === "helmert") {
    for (let c = 0; c < K - 1; c++) {
      const rem = K - 1 - c;
      M[c][c] = rem / (rem + 1);
      for (let r = c + 1; r < K; r++) M[r][c] = -1 / (rem + 1);
      colLabels.push(`${levels[c].label} vs Later`);
    }
  } else if (scheme === "repeated") {
    for (let c = 0; c < K - 1; c++) {
      for (let r = 0; r <= c; r++) M[r][c] = (K - 1 - c) / K;
      for (let r = c + 1; r < K; r++) M[r][c] = -(c + 1) / K;
      colLabels.push(`${levels[c].label} vs ${levels[c + 1].label}`);
    }
  } else if (scheme === "polynomial") {
    const x = levels.map((_, i) => i - (K - 1) / 2);
    const basis = [new Array(K).fill(1 / Math.sqrt(K))];
    const polyNames = ["Linear", "Quadratic", "Cubic", "Order 4", "Order 5"];
    for (let deg = 1; deg < K; deg++) {
      const v = x.map((val) => Math.pow(val, deg));
      for (let b = 0; b < basis.length; b++) {
        const proj = dot(v, basis[b]);
        for (let i = 0; i < K; i++) v[i] -= proj * basis[b][i];
      }
      const norm = Math.sqrt(dot(v, v)) || 1;
      const unit = v.map((val) => val / norm);
      basis.push(unit);
      for (let i = 0; i < K; i++) M[i][deg - 1] = unit[i];
      colLabels.push(polyNames[deg - 1] || `Order ${deg}`);
    }
  }

  return { matrix: M, colLabels, refIndex: refIdx };
}

// ============================================================================
// 4. TIME-STEP DETECTION & DYNAMIC PANEL DATASET BUILDER
// ============================================================================

function computeNumericTimeStep(sortedTimes) {
  if (sortedTimes.length < 2) return 1;
  const diffs = [];
  for (let i = 1; i < sortedTimes.length; i++) {
    const d = sortedTimes[i] - sortedTimes[i - 1];
    if (d > 1e-9) diffs.push(d);
  }
  if (diffs.length === 0) return 1;

  const allInt = diffs.every((d) => Math.abs(d - Math.round(d)) < 1e-6);
  if (allInt) {
    const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
    let g = Math.round(diffs[0]);
    for (let i = 1; i < diffs.length; i++) {
      g = gcd(g, Math.round(diffs[i]));
    }
    return g > 0 ? g : 1;
  }

  return Math.min(...diffs);
}

function isMissingVal(v) {
  return v === null || v === undefined || v === "" || (typeof v === "number" && !Number.isFinite(v));
}

function toFiniteNumber(v) {
  if (typeof v === "number") return Number.isFinite(v) ? v : NaN;
  if (typeof v === "string" && v.trim() !== "") {
    const n = Number(v);
    return Number.isFinite(n) ? n : NaN;
  }
  return NaN;
}

/**
 * Builds the gap-aware dynamic panel dataset, regressor term registry,
 * factor encodings, interactions/polynomials, active-sample time dummies,
 * and complete level sample.
 */
export function buildDynamicPanelDataset(dataContext, spec) {
  const {
    entityVar,
    timeVar,
    depVar,
    depLags = 1,
    regressors = [],
    excludedInstruments = [],
    interactions = [],
    polynomials = [],
    includeTimeDummies = false,
    includeConstant = true,
    method = DYNAMIC_GMM_METHODS.SYSTEM
  } = spec;

  if (!entityVar || !timeVar || !depVar) {
    throw new Error("Entity ID, Time ID, and Dependent Variable (Y) are required.");
  }

  const entCol = dataContext.getColumn(entityVar);
  const timeCol = dataContext.getColumn(timeVar);
  const totalRows = entCol.length;

  const neededVars = new Set([depVar]);
  regressors.forEach((r) => neededVars.add(r.name));
  excludedInstruments.forEach((e) => neededVars.add(e.name));
  interactions.forEach((it) => {
    neededVars.add(it.var1);
    neededVars.add(it.var2);
  });
  polynomials.forEach((p) => neededVars.add(p.varName));

  const rawCols = {};
  for (const vName of neededVars) {
    rawCols[vName] = dataContext.getColumn(vName);
  }

  // Detect whether time variable is numeric
  let numericTime = true;
  const rawTimeSet = new Set();
  for (let i = 0; i < totalRows; i++) {
    if (isMissingVal(entCol[i]) || isMissingVal(timeCol[i])) continue;
    rawTimeSet.add(timeCol[i]);
    if (!Number.isFinite(toFiniteNumber(timeCol[i]))) {
      numericTime = false;
    }
  }

  let globalTimes;
  let timeStep = 1;
  const timeKeyToIndex = new Map();
  const timeIndexToLabel = new Map();

  if (numericTime) {
    const numTimes = Array.from(rawTimeSet).map((v) => toFiniteNumber(v));
    const uniqueNum = Array.from(new Set(numTimes)).sort((a, b) => a - b);
    timeStep = computeNumericTimeStep(uniqueNum);
    globalTimes = uniqueNum;
    const minT = uniqueNum[0];
    for (const tVal of uniqueNum) {
      const slot = Math.round((tVal - minT) / timeStep);
      timeKeyToIndex.set(tVal, slot);
      timeIndexToLabel.set(slot, dataContext.formatValueLabel(timeVar, tVal));
    }
  } else {
    globalTimes = Array.from(rawTimeSet).sort((a, b) => String(a).localeCompare(String(b)));
    globalTimes.forEach((tVal, idx) => {
      timeKeyToIndex.set(String(tVal), idx);
      timeIndexToLabel.set(idx, dataContext.formatValueLabel(timeVar, tVal));
    });
  }

  const getTimeSlot = (rawT) => {
    if (numericTime) {
      const nT = toFiniteNumber(rawT);
      return Number.isFinite(nT) ? timeKeyToIndex.get(nT) : undefined;
    }
    return timeKeyToIndex.get(String(rawT));
  };

  // Group rows by entity and detect duplicates
  const entityMap = new Map();
  let missingIdRows = 0;

  for (let rowIdx = 0; rowIdx < totalRows; rowIdx++) {
    const eRaw = entCol[rowIdx];
    const tRaw = timeCol[rowIdx];
    if (isMissingVal(eRaw) || isMissingVal(tRaw)) {
      missingIdRows++;
      continue;
    }
    const eKey = String(eRaw);
    const tSlot = getTimeSlot(tRaw);
    if (tSlot === undefined) {
      missingIdRows++;
      continue;
    }

    if (!entityMap.has(eKey)) {
      entityMap.set(eKey, {
        key: eKey,
        raw: eRaw,
        label: dataContext.formatValueLabel(entityVar, eRaw),
        slotToRow: new Map(),
        slots: []
      });
    }
    const ent = entityMap.get(eKey);
    if (ent.slotToRow.has(tSlot)) {
      throw new Error(
        `Duplicate panel observation detected for Entity "${ent.label}" at Time "${timeIndexToLabel.get(tSlot)}". Panel ID-Time pairs must be unique.`
      );
    }
    ent.slotToRow.set(tSlot, rowIdx);
    ent.slots.push(tSlot);
  }

  const entities = Array.from(entityMap.values()).sort((a, b) => {
    const na = Number(a.raw);
    const nb = Number(b.raw);
    if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb;
    return a.key.localeCompare(b.key);
  });

  let hasGaps = false;
  for (const ent of entities) {
    ent.slots.sort((a, b) => a - b);
    for (let i = 1; i < ent.slots.length; i++) {
      if (ent.slots[i] - ent.slots[i - 1] > 1) {
        hasGaps = true;
      }
    }
  }

  const allSlotsSorted = Array.from(timeIndexToLabel.keys()).sort((a, b) => a - b);

  // Build factor contrast maps for categorical regressors
  const factorInfoMap = new Map();
  for (const reg of regressors) {
    const meta = dataContext.getVariableMeta(reg.name);
    const isFactor =
      Boolean(reg.isFactor) ||
      (meta && (meta.dataType === "string" || meta.measure === "nominal"));
    if (!isFactor) continue;

    const col = rawCols[reg.name];
    const uniqueRaw = new Map();
    for (let i = 0; i < totalRows; i++) {
      if (!isMissingVal(col[i])) {
        const k = String(col[i]);
        if (!uniqueRaw.has(k)) uniqueRaw.set(k, col[i]);
      }
    }
    const levels = Array.from(uniqueRaw.values())
      .sort((a, b) => {
        const na = Number(a);
        const nb = Number(b);
        if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb;
        return String(a).localeCompare(String(b));
      })
      .map((raw) => ({
        raw,
        key: String(raw),
        label: dataContext.formatValueLabel(reg.name, raw)
      }));

    if (levels.length < 2) {
      throw new Error(`Categorical regressor "${reg.name}" has fewer than 2 unique levels.`);
    }

    const scheme = CONTRAST_SCHEMES.includes(reg.contrastScheme)
      ? reg.contrastScheme
      : "indicator";
    const built = buildSpssContrastMatrix(levels, scheme, reg.refCategory || "last");
    const levelIndex = new Map();
    levels.forEach((lv, idx) => levelIndex.set(lv.key, idx));

    factorInfoMap.set(reg.name, {
      name: reg.name,
      scheme,
      levels,
      levelIndex,
      matrix: built.matrix,
      colLabels: built.colLabels,
      refIndex: built.refIndex
    });
  }

  const getVarNumericAt = (ent, varName, slot) => {
    const rIdx = ent.slotToRow.get(slot);
    if (rIdx === undefined) return NaN;
    return toFiniteNumber(rawCols[varName][rIdx]);
  };

  const getFactorCodeAt = (ent, varName, slot, colIdx) => {
    const rIdx = ent.slotToRow.get(slot);
    if (rIdx === undefined) return NaN;
    const raw = rawCols[varName][rIdx];
    if (isMissingVal(raw)) return NaN;
    const fInfo = factorInfoMap.get(varName);
    const lvIdx = fInfo.levelIndex.get(String(raw));
    if (lvIdx === undefined) return NaN;
    return fInfo.matrix[lvIdx][colIdx];
  };

  // --- Build Structural Regressor Term Registry (Non-Time-Dummy first) ---
  const terms = [];
  const evalFns = [];

  // 1. Lagged Dependent Variables: L1.Y ... Lp.Y
  const pLags = Math.max(1, Math.min(3, Math.floor(depLags)));
  for (let j = 1; j <= pLags; j++) {
    terms.push({
      key: `L${j}.${depVar}`,
      label: `L${j}.${depVar}`,
      kind: "lag_y",
      baseVar: depVar,
      lagOrder: j,
      role: REGRESSOR_ROLES.ENDOGENOUS,
      isConstant: false,
      isTimeDummy: false
    });
    evalFns.push((ent, slot) => getVarNumericAt(ent, depVar, slot - j));
  }

  // 2. Main Regressors X
  for (const reg of regressors) {
    const role = reg.role || REGRESSOR_ROLES.EXOGENOUS;
    if (factorInfoMap.has(reg.name)) {
      const fInfo = factorInfoMap.get(reg.name);
      for (let c = 0; c < fInfo.colLabels.length; c++) {
        terms.push({
          key: `${reg.name}[${c}]`,
          label: `${reg.name} (${fInfo.colLabels[c]})`,
          kind: "factor",
          baseVar: reg.name,
          lagOrder: 0,
          role,
          factorColIdx: c,
          contrastScheme: fInfo.scheme,
          contrastLabel: fInfo.colLabels[c],
          gmmMinLag: reg.gmmMinLag,
          gmmMaxLag: reg.gmmMaxLag,
          lgmmMinLag: reg.lgmmMinLag,
          lgmmMaxLag: reg.lgmmMaxLag,
          eq: reg.eq || INSTRUMENT_EQUATIONS.BOTH,
          isConstant: false,
          isTimeDummy: false
        });
        evalFns.push((ent, slot) => getFactorCodeAt(ent, reg.name, slot, c));
      }
    } else {
      const lMin = Math.max(0, Math.floor(reg.lagMin ?? 0));
      const lMax = Math.max(lMin, Math.min(3, Math.floor(reg.lagMax ?? 0)));
      for (let l = lMin; l <= lMax; l++) {
        const label = l === 0 ? reg.name : `L${l}.${reg.name}`;
        terms.push({
          key: label,
          label,
          kind: l === 0 ? "x" : "x_lag",
          baseVar: reg.name,
          lagOrder: l,
          role,
          gmmMinLag: reg.gmmMinLag,
          gmmMaxLag: reg.gmmMaxLag,
          lgmmMinLag: reg.lgmmMinLag,
          lgmmMaxLag: reg.lgmmMaxLag,
          eq: reg.eq || INSTRUMENT_EQUATIONS.BOTH,
          isConstant: false,
          isTimeDummy: false
        });
        evalFns.push((ent, slot) => getVarNumericAt(ent, reg.name, slot - l));
      }
    }
  }

  // 3. Polynomial Terms
  for (const poly of polynomials) {
    const deg = Math.max(2, Math.min(3, Math.floor(poly.degree || 2)));
    const role = poly.role || REGRESSOR_ROLES.EXOGENOUS;
    terms.push({
      key: `${poly.varName}^${deg}`,
      label: `${poly.varName}^${deg}`,
      kind: "polynomial",
      baseVar: poly.varName,
      polyBaseVar: poly.varName,
      polyDegree: deg,
      lagOrder: 0,
      role,
      gmmMinLag: poly.gmmMinLag,
      gmmMaxLag: poly.gmmMaxLag,
      lgmmMinLag: poly.lgmmMinLag,
      lgmmMaxLag: poly.lgmmMaxLag,
      eq: poly.eq || INSTRUMENT_EQUATIONS.BOTH,
      isConstant: false,
      isTimeDummy: false
    });
    evalFns.push((ent, slot) => {
      const v = getVarNumericAt(ent, poly.varName, slot);
      return Number.isFinite(v) ? Math.pow(v, deg) : NaN;
    });
  }

  // 4. Interaction Terms
  for (const inter of interactions) {
    const v1 = inter.var1;
    const v2 = inter.var2;
    const role = inter.role || REGRESSOR_ROLES.EXOGENOUS;
    const f1 = factorInfoMap.get(v1);
    const f2 = factorInfoMap.get(v2);

    const cols1 = f1
      ? f1.colLabels.map((lbl, c) => ({
          label: `${v1}(${lbl})`,
          fn: (ent, slot) => getFactorCodeAt(ent, v1, slot, c),
          factorCol: c
        }))
      : [{ label: v1, fn: (ent, slot) => getVarNumericAt(ent, v1, slot), factorCol: null }];

    const cols2 = f2
      ? f2.colLabels.map((lbl, c) => ({
          label: `${v2}(${lbl})`,
          fn: (ent, slot) => getFactorCodeAt(ent, v2, slot, c),
          factorCol: c
        }))
      : [{ label: v2, fn: (ent, slot) => getVarNumericAt(ent, v2, slot), factorCol: null }];

    for (const c1 of cols1) {
      for (const c2 of cols2) {
        const label = `${c1.label} × ${c2.label}`;
        terms.push({
          key: `${v1}*${v2}[${c1.factorCol ?? "c"}:${c2.factorCol ?? "c"}]`,
          label,
          kind: "interaction",
          baseVar: `${v1}*${v2}`,
          interactVars: [v1, v2],
          interactFactorCols: [c1.factorCol, c2.factorCol],
          lagOrder: 0,
          role,
          gmmMinLag: inter.gmmMinLag,
          gmmMaxLag: inter.gmmMaxLag,
          lgmmMinLag: inter.lgmmMinLag,
          lgmmMaxLag: inter.lgmmMaxLag,
          eq: inter.eq || INSTRUMENT_EQUATIONS.BOTH,
          isConstant: false,
          isTimeDummy: false
        });
        evalFns.push((ent, slot) => {
          const a = c1.fn(ent, slot);
          const b = c2.fn(ent, slot);
          return Number.isFinite(a) && Number.isFinite(b) ? a * b : NaN;
        });
      }
    }
  }

  // 5. Time Dummies (Two-Ways Effect)
  // Identify slots that actually appear in the valid estimation level sample so the
  // reference period is the FIRST ACTIVE estimation period (preserving _cons in System GMM
  // and full rank in Diff-GMM, matching STATA `i.Year`).
  let timeDummyRefLabel = null;
  if (includeTimeDummies) {
    const activeSlotSet = new Set();
    const kBase = evalFns.length;
    for (const ent of entities) {
      for (const slot of ent.slots) {
        const yVal = getVarNumericAt(ent, depVar, slot);
        if (!Number.isFinite(yVal)) continue;
        let ok = true;
        for (let k = 0; k < kBase; k++) {
          if (!Number.isFinite(evalFns[k](ent, slot))) {
            ok = false;
            break;
          }
        }
        if (ok) activeSlotSet.add(slot);
      }
    }
    const activeSlots = Array.from(activeSlotSet).sort((a, b) => a - b);
    if (activeSlots.length > 1) {
      timeDummyRefLabel = timeIndexToLabel.get(activeSlots[0]);
      for (let idx = 1; idx < activeSlots.length; idx++) {
        const targetSlot = activeSlots[idx];
        const tLbl = timeIndexToLabel.get(targetSlot);
        terms.push({
          key: `Time_${targetSlot}`,
          label: `Time (${tLbl})`,
          kind: "time_dummy",
          baseVar: timeVar,
          timeSlot: targetSlot,
          lagOrder: 0,
          role: REGRESSOR_ROLES.EXOGENOUS,
          eq: INSTRUMENT_EQUATIONS.BOTH,
          isConstant: false,
          isTimeDummy: true
        });
        evalFns.push((_ent, slot) => (slot === targetSlot ? 1.0 : 0.0));
      }
    }
  }

  // 6. Constant (_cons) — applicable in System GMM level equation
  if (includeConstant && method === DYNAMIC_GMM_METHODS.SYSTEM) {
    terms.push({
      key: "_cons",
      label: "(Intercept)",
      kind: "constant",
      baseVar: "_cons",
      lagOrder: 0,
      role: REGRESSOR_ROLES.EXOGENOUS,
      eq: INSTRUMENT_EQUATIONS.LEVEL,
      isConstant: true,
      isTimeDummy: false
    });
    evalFns.push(() => 1.0);
  }

  // --- Build Level Sample per Entity ---
  const K = terms.length;
  const levelSampleByEntity = new Map();
  let totalLevelRows = 0;

  const yValsLevel = [];
  const xSums = new Float64Array(K);
  const xSumSq = new Float64Array(K);

  for (const ent of entities) {
    const validRows = [];
    const slotToLevelRow = new Map();

    for (const slot of ent.slots) {
      const yVal = getVarNumericAt(ent, depVar, slot);
      if (!Number.isFinite(yVal)) continue;

      const xVec = new Array(K);
      let ok = true;
      for (let k = 0; k < K; k++) {
        const xv = evalFns[k](ent, slot);
        if (!Number.isFinite(xv)) {
          ok = false;
          break;
        }
        xVec[k] = xv;
      }
      if (!ok) continue;

      const rec = {
        entityKey: ent.key,
        entityLabel: ent.label,
        slot,
        timeLabel: timeIndexToLabel.get(slot),
        rawRowIdx: ent.slotToRow.get(slot),
        y: yVal,
        x: xVec
      };
      slotToLevelRow.set(slot, rec);
      validRows.push(rec);

      yValsLevel.push(yVal);
      for (let k = 0; k < K; k++) {
        xSums[k] += xVec[k];
        xSumSq[k] += xVec[k] * xVec[k];
      }
      totalLevelRows++;
    }

    levelSampleByEntity.set(ent.key, {
      entity: ent,
      rows: validRows,
      slotToLevelRow
    });
  }

  const yMean =
    yValsLevel.length > 0
      ? yValsLevel.reduce((a, b) => a + b, 0) / yValsLevel.length
      : NaN;
  const yVar =
    yValsLevel.length > 1
      ? yValsLevel.reduce((a, b) => a + (b - yMean) * (b - yMean), 0) /
        (yValsLevel.length - 1)
      : NaN;

  for (let k = 0; k < K; k++) {
    const mean = totalLevelRows > 0 ? xSums[k] / totalLevelRows : NaN;
    const variance =
      totalLevelRows > 1
        ? Math.max(0, (xSumSq[k] - totalLevelRows * mean * mean) / (totalLevelRows - 1))
        : NaN;
    terms[k].mean = mean;
    terms[k].sd = Number.isFinite(variance) ? Math.sqrt(variance) : NaN;
  }

  const getTermRawAt = (ent, termOrVar, slot) => {
    if (typeof termOrVar === "string") {
      return getVarNumericAt(ent, termOrVar, slot);
    }
    if (termOrVar.kind === "factor") {
      return getFactorCodeAt(ent, termOrVar.baseVar, slot, termOrVar.factorColIdx);
    }
    if (termOrVar.kind === "polynomial") {
      const v = getVarNumericAt(ent, termOrVar.polyBaseVar, slot);
      return Number.isFinite(v) ? Math.pow(v, termOrVar.polyDegree) : NaN;
    }
    if (termOrVar.kind === "interaction") {
      const [v1, v2] = termOrVar.interactVars;
      const [fc1, fc2] = termOrVar.interactFactorCols;
      const a = fc1 !== null ? getFactorCodeAt(ent, v1, slot, fc1) : getVarNumericAt(ent, v1, slot);
      const b = fc2 !== null ? getFactorCodeAt(ent, v2, slot, fc2) : getVarNumericAt(ent, v2, slot);
      return Number.isFinite(a) && Number.isFinite(b) ? a * b : NaN;
    }
    return getVarNumericAt(ent, termOrVar.baseVar, slot);
  };

  return {
    entityVar,
    timeVar,
    depVar,
    depLags: pLags,
    numericTime,
    timeStep,
    allSlotsSorted,
    timeIndexToLabel,
    timeDummyRefLabel,
    entities,
    nGroupsTotal: entities.length,
    totalRows,
    missingIdRows,
    hasGaps,
    factorInfoMap,
    terms,
    evalFns,
    levelSampleByEntity,
    totalLevelRows,
    yStats: { mean: yMean, sd: Number.isFinite(yVar) ? Math.sqrt(yVar) : NaN },
    getVarNumericAt,
    getFactorCodeAt,
    getTermRawAt
  };
}

// ============================================================================
// 5. TRANSFORMATION (FD / FOD / ANDERSON-HSIAO) & SYSTEM STACKING
// ============================================================================

export function buildTransformedPanel(panelData, spec) {
  const {
    method = DYNAMIC_GMM_METHODS.SYSTEM,
    transform = DYNAMIC_TRANSFORMS.FD,
    depLags = 1,
    regressors = []
  } = spec;

  const isSystem = method === DYNAMIC_GMM_METHODS.SYSTEM;
  const isAH =
    method === DYNAMIC_GMM_METHODS.AH_LEVEL || method === DYNAMIC_GMM_METHODS.AH_DIFF;
  const useFod = !isAH && transform === DYNAMIC_TRANSFORMS.FOD;
  const K = panelData.terms.length;

  const ahEndogX = isAH
    ? regressors.filter(
        (r) =>
          (r.role === REGRESSOR_ROLES.ENDOGENOUS ||
            r.role === REGRESSOR_ROLES.PREDETERMINED) &&
          !panelData.factorInfoMap.has(r.name)
      )
    : [];

  const entityBlocks = [];
  const activeDiffSlotsSet = new Set();
  const activeLevelSlotsSet = new Set();
  const stackedXAll = [];

  for (const ent of panelData.entities) {
    const lvlInfo = panelData.levelSampleByEntity.get(ent.key);
    const lvlRows = lvlInfo ? lvlInfo.rows : [];
    const slotMap = lvlInfo ? lvlInfo.slotToLevelRow : new Map();

    // 1. FD rows (always built for Arellano-Bond AR(k) tests)
    const fdRows = [];
    for (const cur of lvlRows) {
      const prev = slotMap.get(cur.slot - 1);
      if (!prev) continue;

      if (isAH) {
        let ahOk = true;
        for (let j = 1; j <= depLags; j++) {
          const instVal =
            method === DYNAMIC_GMM_METHODS.AH_LEVEL
              ? panelData.getVarNumericAt(ent, panelData.depVar, cur.slot - j - 1)
              : panelData.getVarNumericAt(ent, panelData.depVar, cur.slot - j - 1) -
                panelData.getVarNumericAt(ent, panelData.depVar, cur.slot - j - 2);
          if (!Number.isFinite(instVal)) {
            ahOk = false;
            break;
          }
        }
        if (ahOk) {
          for (const ex of ahEndogX) {
            const lagReq = ex.role === REGRESSOR_ROLES.PREDETERMINED ? 1 : 2;
            const instVal =
              method === DYNAMIC_GMM_METHODS.AH_LEVEL
                ? panelData.getVarNumericAt(ent, ex.name, cur.slot - lagReq)
                : panelData.getVarNumericAt(ent, ex.name, cur.slot - lagReq) -
                  panelData.getVarNumericAt(ent, ex.name, cur.slot - lagReq - 1);
            if (!Number.isFinite(instVal)) {
              ahOk = false;
              break;
            }
          }
        }
        if (!ahOk) continue;
      }

      const dx = new Array(K);
      for (let k = 0; k < K; k++) dx[k] = cur.x[k] - prev.x[k];
      fdRows.push({
        eqType: "diff",
        slot: cur.slot,
        baseSlot: cur.slot,
        timeLabel: cur.timeLabel,
        y: cur.y - prev.y,
        x: dx
      });
    }

    // 2. FOD rows (Arellano-Bover / Roodman 2009)
    let transRows = fdRows;
    if (useFod) {
      const fodRows = [];
      const m = lvlRows.length;
      for (let r = 0; r < m - 1; r++) {
        const cur = lvlRows[r];
        const nFuture = m - 1 - r;
        const cWeight = Math.sqrt(nFuture / (nFuture + 1));

        let futureYSum = 0;
        const futureXSum = new Float64Array(K);
        for (let u = r + 1; u < m; u++) {
          futureYSum += lvlRows[u].y;
          for (let k = 0; k < K; k++) futureXSum[k] += lvlRows[u].x[k];
        }

        const yFod = cWeight * (cur.y - futureYSum / nFuture);
        const xFod = new Array(K);
        for (let k = 0; k < K; k++) {
          xFod[k] = cWeight * (cur.x[k] - futureXSum[k] / nFuture);
        }

        fodRows.push({
          eqType: "fod",
          slot: cur.slot + 1,
          baseSlot: cur.slot,
          timeLabel: cur.timeLabel,
          cWeight,
          futureSlots: lvlRows.slice(r + 1).map((fr) => fr.slot),
          y: yFod,
          x: xFod
        });
      }
      transRows = fodRows;
    }

    // 3. Level rows (System GMM only)
    const levelRowsForEst = isSystem
      ? lvlRows.map((cur) => ({
          eqType: "level",
          slot: cur.slot,
          baseSlot: cur.slot,
          timeLabel: cur.timeLabel,
          y: cur.y,
          x: cur.x.slice()
        }))
      : [];

    const stackedRows = isSystem ? transRows.concat(levelRowsForEst) : transRows;
    if (stackedRows.length === 0) continue;

    for (const r of transRows) activeDiffSlotsSet.add(r.slot);
    for (const r of levelRowsForEst) activeLevelSlotsSet.add(r.slot);
    for (const r of stackedRows) stackedXAll.push(r.x);

    entityBlocks.push({
      entity: ent,
      fdRows,
      transRows,
      levelRows: levelRowsForEst,
      allLevelRows: lvlRows,
      stackedRows
    });
  }

  if (entityBlocks.length === 0 || stackedXAll.length === 0) {
    throw new Error(
      "No valid observations remain after applying dynamic lags and panel transformation. Check time gaps, lag depth, and missing values."
    );
  }

  // Screen collinear / zero-variance columns
  const { keepIndices, dropIndices } = qrColumnRankScreen(stackedXAll, 1e-9);
  if (keepIndices.length === 0) {
    throw new Error("All regressors were dropped due to collinearity or zero variance after transformation.");
  }

  const keptTerms = keepIndices.map((idx) => panelData.terms[idx]);
  const droppedTerms = dropIndices.map((idx) => ({
    ...panelData.terms[idx],
    reason: panelData.terms[idx].isTimeDummy
      ? "Omitted due to collinearity (time dummy)"
      : "Omitted due to collinearity or time-invariance"
  }));

  const projectVec = (vec) => keepIndices.map((idx) => vec[idx]);
  let nTransRows = 0;
  let nLevelRows = 0;
  let nStackedRows = 0;
  let tMin = Infinity;
  let tMax = 0;
  let tSum = 0;

  for (const blk of entityBlocks) {
    blk.X_fd = blk.fdRows.map((r) => projectVec(r.x));
    blk.y_fd = blk.fdRows.map((r) => r.y);

    blk.X_trans = blk.transRows.map((r) => projectVec(r.x));
    blk.y_trans = blk.transRows.map((r) => r.y);

    blk.X_level = blk.levelRows.map((r) => projectVec(r.x));
    blk.y_level = blk.levelRows.map((r) => r.y);

    blk.X_allLevel = blk.allLevelRows.map((r) => projectVec(r.x));
    blk.y_allLevel = blk.allLevelRows.map((r) => r.y);

    blk.X = blk.stackedRows.map((r) => projectVec(r.x));
    blk.y = blk.stackedRows.map((r) => r.y);

    nTransRows += blk.transRows.length;
    nLevelRows += blk.levelRows.length;
    nStackedRows += blk.stackedRows.length;

    const effT = isSystem ? blk.levelRows.length : blk.transRows.length;
    if (effT > 0) {
      if (effT < tMin) tMin = effT;
      if (effT > tMax) tMax = effT;
      tSum += effT;
    }
  }

  return {
    method,
    isSystem,
    isAH,
    useFod,
    entityBlocks,
    nGroups: entityBlocks.length,
    nObs: isSystem ? nLevelRows : nTransRows,
    nTransRows,
    nLevelRows,
    nStackedRows,
    tMin: Number.isFinite(tMin) ? tMin : 0,
    tMax,
    tAvg: entityBlocks.length > 0 ? tSum / entityBlocks.length : 0,
    activeDiffSlots: Array.from(activeDiffSlotsSet).sort((a, b) => a - b),
    activeLevelSlots: Array.from(activeLevelSlotsSet).sort((a, b) => a - b),
    keepIndices,
    dropIndices,
    terms: keptTerms,
    droppedTerms
  };
}

// ============================================================================
// 6. INSTRUMENT MATRIX ENGINE (GMM-STYLE, IV-STYLE, COLLAPSE, BLOCK ZERO-PRESERVING PCA)
// ============================================================================

function computeIvFodValue(ent, rawGetter, baseSlot, futureSlots, cWeight) {
  const cur = rawGetter(ent, baseSlot);
  if (!Number.isFinite(cur)) return 0;
  let sum = 0;
  let cnt = 0;
  for (let i = 0; i < futureSlots.length; i++) {
    const fv = rawGetter(ent, futureSlots[i]);
    if (Number.isFinite(fv)) {
      sum += fv;
      cnt++;
    }
  }
  if (cnt === 0) return 0;
  return cWeight * (cur - sum / cnt);
}

/**
 * Extracts zero-preserving principal components from a single equation block
 * (Diff block or Level block) using uncentered RMS scaling so structural zeroes
 * in the complementary equation remain identically 0 (preserving moment validity).
 */
function extractBlockPca(Z_byEntity, entityBlocks, colIndices, isLevelBlock, pcaOptions, minKeep = 1) {
  const J_b = colIndices.length;
  if (J_b <= 1) {
    return {
      nKeep: J_b,
      explainedSum: J_b,
      totalEig: J_b,
      projectEntity: (Zi, blk) => {
        const m = Zi.length;
        const out = Array.from({ length: m }, () => new Array(J_b).fill(0));
        if (J_b === 0) return out;
        const rStart = isLevelBlock ? blk.transRows.length : 0;
        const rEnd = isLevelBlock ? m : blk.transRows.length;
        for (let r = rStart; r < rEnd; r++) {
          for (let j = 0; j < J_b; j++) out[r][j] = Zi[r][colIndices[j]];
        }
        return out;
      }
    };
  }

  let activeRows = 0;
  const sumSq = new Float64Array(J_b);

  for (let i = 0; i < Z_byEntity.length; i++) {
    const Zi = Z_byEntity[i];
    const blk = entityBlocks[i];
    const rStart = isLevelBlock ? blk.transRows.length : 0;
    const rEnd = isLevelBlock ? Zi.length : blk.transRows.length;
    for (let r = rStart; r < rEnd; r++) {
      activeRows++;
      const row = Zi[r];
      for (let j = 0; j < J_b; j++) {
        const v = row[colIndices[j]];
        sumSq[j] += v * v;
      }
    }
  }

  const rms = new Float64Array(J_b);
  for (let j = 0; j < J_b; j++) {
    const val = Math.sqrt(sumSq[j] / Math.max(1, activeRows));
    rms[j] = val > 1e-12 ? val : 1.0;
  }

  // Uncentered normalized cross-product matrix R (diagonals = 1, trace = J_b)
  const R = zeros(J_b, J_b);
  const denom = Math.max(1, activeRows);
  for (let i = 0; i < Z_byEntity.length; i++) {
    const Zi = Z_byEntity[i];
    const blk = entityBlocks[i];
    const rStart = isLevelBlock ? blk.transRows.length : 0;
    const rEnd = isLevelBlock ? Zi.length : blk.transRows.length;
    for (let r = rStart; r < rEnd; r++) {
      const row = Zi[r];
      const zScaled = new Float64Array(J_b);
      for (let j = 0; j < J_b; j++) zScaled[j] = row[colIndices[j]] / rms[j];
      for (let a = 0; a < J_b; a++) {
        const za = zScaled[a];
        if (za === 0) continue;
        for (let b = a; b < J_b; b++) R[a][b] += za * zScaled[b];
      }
    }
  }
  for (let a = 0; a < J_b; a++) {
    for (let b = a; b < J_b; b++) {
      R[a][b] /= denom;
      R[b][a] = R[a][b];
    }
  }

  const { values, vectors } = symmetricEigenDecomp(R);
  const totalEig = values.reduce((acc, v) => acc + Math.max(0, v), 0) || 1;
  let posEigs = 0;
  for (let k = 0; k < J_b; k++) if (values[k] > 1e-10) posEigs++;

  const mode = pcaOptions.mode || "kaiser";
  const targetVar = Math.min(0.999, Math.max(0.5, (pcaOptions.variancePct || 90) / 100));
  const requestedCount = Math.max(1, Math.floor(pcaOptions.components || 5));

  let nKeep = 0;
  if (mode === "count") {
    nKeep = Math.min(J_b, requestedCount);
  } else if (mode === "variance") {
    let cum = 0;
    for (let k = 0; k < J_b; k++) {
      if (values[k] <= 1e-10) break;
      cum += values[k];
      nKeep++;
      if (cum / totalEig >= targetVar) break;
    }
  } else {
    for (let k = 0; k < J_b; k++) {
      if (values[k] >= 1.0) nKeep++;
    }
  }

  nKeep = Math.max(nKeep, minKeep);
  nKeep = Math.min(nKeep, Math.max(1, posEigs));

  let explainedSum = 0;
  for (let k = 0; k < nKeep; k++) explainedSum += Math.max(0, values[k]);

  return {
    nKeep,
    explainedSum,
    totalEig,
    projectEntity: (Zi, blk) => {
      const m = Zi.length;
      const out = Array.from({ length: m }, () => new Array(nKeep).fill(0));
      const rStart = isLevelBlock ? blk.transRows.length : 0;
      const rEnd = isLevelBlock ? m : blk.transRows.length;
      for (let r = rStart; r < rEnd; r++) {
        const row = Zi[r];
        const zScaled = new Float64Array(J_b);
        for (let j = 0; j < J_b; j++) zScaled[j] = row[colIndices[j]] / rms[j];
        for (let c = 0; c < nKeep; c++) {
          let score = 0;
          for (let j = 0; j < J_b; j++) score += zScaled[j] * vectors[j][c];
          out[r][c] = score;
        }
      }
      return out;
    }
  };
}

/**
 * Applies zero-preserving block-separated PCA to GMM-style instrument columns
 * (Diff block and Level block reduced separately), leaving IV-style columns intact.
 */
function applyPcaToGmmColumns(
  Z_byEntity,
  entityBlocks,
  gmmDiffCols,
  gmmLevelCols,
  ivColIndices,
  pcaOptions,
  minRequiredCols
) {
  const totalGmm = gmmDiffCols.length + gmmLevelCols.length;
  if (totalGmm <= 1) {
    return {
      Z_byEntity,
      pcaApplied: false,
      pcaOriginalGmmCols: totalGmm,
      pcaRetainedCols: totalGmm,
      pcaDiffRetained: gmmDiffCols.length,
      pcaLevelRetained: gmmLevelCols.length,
      pcaVarianceExplained: 1.0
    };
  }

  // Allocate component targets proportionally if user chose fixed count across both blocks
  let diffOpts = { ...pcaOptions };
  let levelOpts = { ...pcaOptions };
  if (pcaOptions.mode === "count" && gmmDiffCols.length > 0 && gmmLevelCols.length > 0) {
    const reqTot = Math.max(2, Math.floor(pcaOptions.components || 5));
    const shareDiff = Math.max(
      1,
      Math.min(gmmDiffCols.length, Math.round((reqTot * gmmDiffCols.length) / totalGmm))
    );
    const shareLvl = Math.max(1, Math.min(gmmLevelCols.length, reqTot - shareDiff));
    diffOpts.components = shareDiff;
    levelOpts.components = shareLvl;
  }

  const minGmmTotal = Math.max(1, minRequiredCols - ivColIndices.length);
  const minDiff =
    gmmDiffCols.length > 0
      ? Math.min(gmmDiffCols.length, gmmLevelCols.length > 0 ? Math.max(1, minGmmTotal - gmmLevelCols.length) : minGmmTotal)
      : 0;
  const minLevel =
    gmmLevelCols.length > 0 ? Math.min(gmmLevelCols.length, Math.max(1, minGmmTotal - Math.max(minDiff, 1))) : 0;

  let diffBlock =
    gmmDiffCols.length > 0
      ? extractBlockPca(Z_byEntity, entityBlocks, gmmDiffCols, false, diffOpts, minDiff)
      : null;
  let levelBlock =
    gmmLevelCols.length > 0
      ? extractBlockPca(Z_byEntity, entityBlocks, gmmLevelCols, true, levelOpts, minLevel)
      : null;

  // Guarantee identification: retained GMM + IV >= K
  const curGmmKept = (diffBlock ? diffBlock.nKeep : 0) + (levelBlock ? levelBlock.nKeep : 0);
  if (curGmmKept < minGmmTotal) {
    const shortfall = minGmmTotal - curGmmKept;
    if (diffBlock && diffBlock.nKeep < gmmDiffCols.length) {
      const targetD = Math.min(gmmDiffCols.length, diffBlock.nKeep + shortfall);
      diffBlock = extractBlockPca(Z_byEntity, entityBlocks, gmmDiffCols, false, diffOpts, targetD);
    }
    const afterD = (diffBlock ? diffBlock.nKeep : 0) + (levelBlock ? levelBlock.nKeep : 0);
    if (afterD < minGmmTotal && levelBlock && levelBlock.nKeep < gmmLevelCols.length) {
      const targetL = Math.min(gmmLevelCols.length, levelBlock.nKeep + (minGmmTotal - afterD));
      levelBlock = extractBlockPca(Z_byEntity, entityBlocks, gmmLevelCols, true, levelOpts, targetL);
    }
  }

  const nDiff = diffBlock ? diffBlock.nKeep : 0;
  const nLevel = levelBlock ? levelBlock.nKeep : 0;
  const nRetained = nDiff + nLevel;
  const totalEig = (diffBlock ? diffBlock.totalEig : 0) + (levelBlock ? levelBlock.totalEig : 0);
  const explainedSum =
    (diffBlock ? diffBlock.explainedSum : 0) + (levelBlock ? levelBlock.explainedSum : 0);

  const newZ = Z_byEntity.map((Zi, eIdx) => {
    const blk = entityBlocks[eIdx];
    const pDiff = diffBlock ? diffBlock.projectEntity(Zi, blk) : null;
    const pLvl = levelBlock ? levelBlock.projectEntity(Zi, blk) : null;
    return Zi.map((row, r) => {
      const outRow = new Array(nRetained + ivColIndices.length);
      let pos = 0;
      if (pDiff) {
        for (let c = 0; c < nDiff; c++) outRow[pos++] = pDiff[r][c];
      }
      if (pLvl) {
        for (let c = 0; c < nLevel; c++) outRow[pos++] = pLvl[r][c];
      }
      for (let v = 0; v < ivColIndices.length; v++) {
        outRow[pos++] = row[ivColIndices[v]];
      }
      return outRow;
    });
  });

  return {
    Z_byEntity: newZ,
    pcaApplied: true,
    pcaOriginalGmmCols: totalGmm,
    pcaRetainedCols: nRetained,
    pcaDiffRetained: nDiff,
    pcaLevelRetained: nLevel,
    pcaVarianceExplained: totalEig > 0 ? explainedSum / totalEig : 1.0
  };
}

/**
 * Constructs per-entity instrument matrices Z_i and full group metadata.
 */
export function buildInstrumentSystem(transformedPanel, panelData, spec, subsetFilter = null) {
  const {
    method = DYNAMIC_GMM_METHODS.SYSTEM,
    depLags = 1,
    yGmmMinLag = 2,
    yGmmMaxLag = null,
    yLgmmMinLag = 1,
    yLgmmMaxLag = 1,
    yInstrumentEq = INSTRUMENT_EQUATIONS.BOTH,
    excludedInstruments = [],
    collapse = false,
    usePca = false,
    pcaOptions = {},
    ivEqDefault = INSTRUMENT_EQUATIONS.BOTH
  } = spec;

  const { entityBlocks, isSystem, isAH, useFod, activeDiffSlots, activeLevelSlots, terms } =
    transformedPanel;

  const isExcludedGroup = (groupId, category) => {
    if (!subsetFilter) return false;
    return subsetFilter.has(groupId) || subsetFilter.has(category);
  };

  const rawColumns = [];
  const groupRegistry = new Map();

  const registerColumn = (groupId, category, isGmm, label, valuesByEntity) => {
    let hasNonZero = false;
    for (let i = 0; i < valuesByEntity.length; i++) {
      const vec = valuesByEntity[i];
      for (let r = 0; r < vec.length; r++) {
        if (Math.abs(vec[r]) > 1e-14) {
          hasNonZero = true;
          break;
        }
      }
      if (hasNonZero) break;
    }
    if (!hasNonZero) return;

    const colIdx = rawColumns.length;
    rawColumns.push({ groupId, category, isGmm, label, valuesByEntity });

    if (!groupRegistry.has(groupId)) {
      groupRegistry.set(groupId, {
        id: groupId,
        category,
        isGmm,
        label,
        colIndices: []
      });
    }
    groupRegistry.get(groupId).colIndices.push(colIdx);
  };

  // CASE A: ANDERSON-HSIAO IV
  if (isAH) {
    const useLevelInst = method === DYNAMIC_GMM_METHODS.AH_LEVEL;

    for (let j = 1; j <= depLags; j++) {
      const vals = entityBlocks.map((blk) =>
        blk.transRows.map((row) => {
          const v = useLevelInst
            ? panelData.getVarNumericAt(blk.entity, panelData.depVar, row.slot - j - 1)
            : panelData.getVarNumericAt(blk.entity, panelData.depVar, row.slot - j - 1) -
              panelData.getVarNumericAt(blk.entity, panelData.depVar, row.slot - j - 2);
          return Number.isFinite(v) ? v : 0;
        })
      );
      registerColumn(
        `ah_y_lag${j}`,
        "gmm_diff",
        false,
        useLevelInst ? `L${j + 1}.${panelData.depVar}` : `D.L${j + 1}.${panelData.depVar}`,
        vals
      );
    }

    for (let k = 0; k < terms.length; k++) {
      const t = terms[k];
      if (t.kind === "lag_y") continue;

      if (t.role === REGRESSOR_ROLES.EXOGENOUS || t.isTimeDummy) {
        const vals = entityBlocks.map((blk) => blk.X.map((rowX) => rowX[k]));
        registerColumn(
          t.isTimeDummy ? "iv_time" : "iv_exog",
          t.isTimeDummy ? "iv_time" : "iv_exog",
          false,
          `D.${t.label}`,
          vals
        );
      } else {
        const lagReq = t.role === REGRESSOR_ROLES.PREDETERMINED ? 1 : 2;
        const vals = entityBlocks.map((blk) =>
          blk.transRows.map((row) => {
            const v = useLevelInst
              ? panelData.getTermRawAt(blk.entity, t, row.slot - lagReq)
              : panelData.getTermRawAt(blk.entity, t, row.slot - lagReq) -
                panelData.getTermRawAt(blk.entity, t, row.slot - lagReq - 1);
            return Number.isFinite(v) ? v : 0;
          })
        );
        registerColumn(
          `ah_x_${t.baseVar}`,
          "gmm_diff",
          false,
          useLevelInst ? `L${lagReq}.${t.label}` : `D.L${lagReq}.${t.label}`,
          vals
        );
      }
    }

    for (const ex of excludedInstruments) {
      const vals = entityBlocks.map((blk) =>
        blk.transRows.map((row) => {
          const cur = panelData.getVarNumericAt(blk.entity, ex.name, row.slot);
          const prev = panelData.getVarNumericAt(blk.entity, ex.name, row.slot - 1);
          return Number.isFinite(cur) && Number.isFinite(prev) ? cur - prev : 0;
        })
      );
      registerColumn("iv_excluded", "iv_excluded", false, `D.${ex.name}`, vals);
    }
  } else {
    // CASE B: DIFFERENCE GMM & SYSTEM GMM
    const maxGlobalSpan =
      panelData.allSlotsSorted.length > 1
        ? panelData.allSlotsSorted[panelData.allSlotsSorted.length - 1] -
          panelData.allSlotsSorted[0]
        : 1;

    const addGmmDiffBlock = (groupId, labelPrefix, rawGetter, minLag, maxLag) => {
      if (isExcludedGroup(groupId, "gmm_diff")) return;
      const lo = Math.max(1, Math.floor(minLag ?? 2));
      const hi =
        maxLag !== null && maxLag !== undefined && maxLag !== "" && Number.isFinite(Number(maxLag))
          ? Math.max(lo, Math.min(maxGlobalSpan, Math.floor(Number(maxLag))))
          : maxGlobalSpan;

      if (collapse) {
        for (let lag = lo; lag <= hi; lag++) {
          const vals = entityBlocks.map((blk) => {
            const out = new Float64Array(blk.stackedRows.length);
            for (let r = 0; r < blk.transRows.length; r++) {
              const targetSlot = blk.transRows[r].slot - lag;
              const v = rawGetter(blk.entity, targetSlot);
              out[r] = Number.isFinite(v) ? v : 0;
            }
            return out;
          });
          registerColumn(groupId, "gmm_diff", true, `${labelPrefix} [L${lag}, collapsed]`, vals);
        }
      } else {
        for (const tSlot of activeDiffSlots) {
          for (let lag = lo; lag <= hi; lag++) {
            const targetSlot = tSlot - lag;
            if (targetSlot < panelData.allSlotsSorted[0]) continue;

            const vals = entityBlocks.map((blk) => {
              const out = new Float64Array(blk.stackedRows.length);
              for (let r = 0; r < blk.transRows.length; r++) {
                if (blk.transRows[r].slot === tSlot) {
                  const v = rawGetter(blk.entity, targetSlot);
                  out[r] = Number.isFinite(v) ? v : 0;
                }
              }
              return out;
            });
            registerColumn(groupId, "gmm_diff", true, `${labelPrefix} [t=${tSlot}, L${lag}]`, vals);
          }
        }
      }
    };

    const addGmmLevelBlock = (groupId, labelPrefix, rawGetter, lMinLag, lMaxLag) => {
      if (!isSystem || isExcludedGroup(groupId, "gmm_level")) return;
      const lo = Math.max(0, Math.floor(lMinLag ?? 1));
      const hi =
        lMaxLag !== null &&
        lMaxLag !== undefined &&
        lMaxLag !== "" &&
        Number.isFinite(Number(lMaxLag))
          ? Math.max(lo, Math.min(maxGlobalSpan, Math.floor(Number(lMaxLag))))
          : lo;

      const diffAt = (ent, slot) => {
        const a = rawGetter(ent, slot);
        const b = rawGetter(ent, slot - 1);
        return Number.isFinite(a) && Number.isFinite(b) ? a - b : 0;
      };

      if (collapse) {
        for (let lag = lo; lag <= hi; lag++) {
          const vals = entityBlocks.map((blk) => {
            const out = new Float64Array(blk.stackedRows.length);
            const offset = blk.transRows.length;
            for (let r = 0; r < blk.levelRows.length; r++) {
              const targetSlot = blk.levelRows[r].slot - lag;
              out[offset + r] = diffAt(blk.entity, targetSlot);
            }
            return out;
          });
          registerColumn(groupId, "gmm_level", true, `D.${labelPrefix} [L${lag}, level, collapsed]`, vals);
        }
      } else {
        for (const tSlot of activeLevelSlots) {
          for (let lag = lo; lag <= hi; lag++) {
            const targetSlot = tSlot - lag;
            if (targetSlot - 1 < panelData.allSlotsSorted[0]) continue;

            const vals = entityBlocks.map((blk) => {
              const out = new Float64Array(blk.stackedRows.length);
              const offset = blk.transRows.length;
              for (let r = 0; r < blk.levelRows.length; r++) {
                if (blk.levelRows[r].slot === tSlot) {
                  out[offset + r] = diffAt(blk.entity, targetSlot);
                }
              }
              return out;
            });
            registerColumn(groupId, "gmm_level", true, `D.${labelPrefix} [t=${tSlot}, L${lag}, level]`, vals);
          }
        }
      }
    };

    const addIvBlock = (groupId, category, label, termColIdx, rawGetter, eqMode) => {
      if (isExcludedGroup(groupId, category)) return;
      const mode = isSystem ? eqMode || ivEqDefault : INSTRUMENT_EQUATIONS.DIFF;

      const evalTransIv = (blk, r) => {
        if (termColIdx !== null) return blk.X_trans[r][termColIdx];
        const row = blk.transRows[r];
        if (useFod) {
          return computeIvFodValue(blk.entity, rawGetter, row.baseSlot, row.futureSlots, row.cWeight);
        }
        const cur = rawGetter(blk.entity, row.slot);
        const prev = rawGetter(blk.entity, row.slot - 1);
        return Number.isFinite(cur) && Number.isFinite(prev) ? cur - prev : 0;
      };

      const evalLevelIv = (blk, r) => {
        if (termColIdx !== null) return blk.X_level[r][termColIdx];
        const v = rawGetter(blk.entity, blk.levelRows[r].slot);
        return Number.isFinite(v) ? v : 0;
      };

      if (mode === INSTRUMENT_EQUATIONS.BOTH) {
        const vals = entityBlocks.map((blk) => {
          const out = new Float64Array(blk.stackedRows.length);
          const off = blk.transRows.length;
          for (let r = 0; r < blk.transRows.length; r++) out[r] = evalTransIv(blk, r);
          for (let r = 0; r < blk.levelRows.length; r++) out[off + r] = evalLevelIv(blk, r);
          return out;
        });
        registerColumn(groupId, category, false, label, vals);
      } else if (mode === INSTRUMENT_EQUATIONS.DIFF) {
        const vals = entityBlocks.map((blk) => {
          const out = new Float64Array(blk.stackedRows.length);
          for (let r = 0; r < blk.transRows.length; r++) out[r] = evalTransIv(blk, r);
          return out;
        });
        registerColumn(groupId, category, false, `${label} (diff)`, vals);
      } else if (mode === INSTRUMENT_EQUATIONS.LEVEL) {
        if (!isSystem) return;
        const vals = entityBlocks.map((blk) => {
          const out = new Float64Array(blk.stackedRows.length);
          const off = blk.transRows.length;
          for (let r = 0; r < blk.levelRows.length; r++) out[off + r] = evalLevelIv(blk, r);
          return out;
        });
        registerColumn(groupId, category, false, `${label} (level)`, vals);
      } else if (mode === INSTRUMENT_EQUATIONS.SPLIT) {
        const valsD = entityBlocks.map((blk) => {
          const out = new Float64Array(blk.stackedRows.length);
          for (let r = 0; r < blk.transRows.length; r++) out[r] = evalTransIv(blk, r);
          return out;
        });
        registerColumn(`${groupId}_diff`, category, false, `${label} (div)`, valsD);

        if (isSystem) {
          const valsL = entityBlocks.map((blk) => {
            const out = new Float64Array(blk.stackedRows.length);
            const off = blk.transRows.length;
            for (let r = 0; r < blk.levelRows.length; r++) out[off + r] = evalLevelIv(blk, r);
            return out;
          });
          registerColumn(`${groupId}_level`, category, false, `${label} (liv)`, valsL);
        }
      }
    };

    // 1. GMM-style instruments for Y
    const yGetter = (ent, slot) => panelData.getVarNumericAt(ent, panelData.depVar, slot);
    if (yInstrumentEq !== INSTRUMENT_EQUATIONS.LEVEL) {
      addGmmDiffBlock("gmm_diff_y", panelData.depVar, yGetter, yGmmMinLag, yGmmMaxLag);
    }
    if (isSystem && yInstrumentEq !== INSTRUMENT_EQUATIONS.DIFF) {
      addGmmLevelBlock("gmm_level_y", panelData.depVar, yGetter, yLgmmMinLag, yLgmmMaxLag);
    }

    // 2. Instruments for Structural Regressors
    const gmmBaseAdded = new Set();

    for (let k = 0; k < terms.length; k++) {
      const t = terms[k];
      if (t.kind === "lag_y") continue;

      if (t.isConstant) {
        addIvBlock("iv_const", "iv_const", "(Intercept)", k, null, INSTRUMENT_EQUATIONS.LEVEL);
        continue;
      }

      if (t.isTimeDummy) {
        addIvBlock("iv_time", "iv_time", t.label, k, null, INSTRUMENT_EQUATIONS.BOTH);
        continue;
      }

      if (t.role === REGRESSOR_ROLES.EXOGENOUS) {
        addIvBlock("iv_exog", "iv_exog", t.label, k, null, t.eq || ivEqDefault);
        continue;
      }

      const dedupKey = t.kind === "x" || t.kind === "x_lag" ? `x:${t.baseVar}` : t.key;
      if (gmmBaseAdded.has(dedupKey)) continue;
      gmmBaseAdded.add(dedupKey);

      const isPred = t.role === REGRESSOR_ROLES.PREDETERMINED;
      const defaultMin = isPred ? 1 : 2;
      const defaultLMin = isPred ? 0 : 1;
      const gMin = t.gmmMinLag ?? defaultMin;
      const gMax = t.gmmMaxLag ?? null;
      const lgMin = t.lgmmMinLag ?? defaultLMin;
      const lgMax = t.lgmmMaxLag ?? lgMin;
      const eqSetting = t.eq || INSTRUMENT_EQUATIONS.BOTH;

      const getter = (ent, slot) => panelData.getTermRawAt(ent, t, slot);
      const grpSuffix = t.kind === "x" || t.kind === "x_lag" ? t.baseVar : t.key;

      if (eqSetting !== INSTRUMENT_EQUATIONS.LEVEL) {
        addGmmDiffBlock(`gmm_diff_${grpSuffix}`, t.baseVar, getter, gMin, gMax);
      }
      if (isSystem && eqSetting !== INSTRUMENT_EQUATIONS.DIFF) {
        addGmmLevelBlock(`gmm_level_${grpSuffix}`, t.baseVar, getter, lgMin, lgMax);
      }
    }

    // 3. Excluded External Instruments
    for (const ex of excludedInstruments) {
      const getter = (ent, slot) => panelData.getVarNumericAt(ent, ex.name, slot);
      if (ex.type === "gmm") {
        const gMin = ex.gmmMinLag ?? 2;
        const gMax = ex.gmmMaxLag ?? null;
        const lgMin = ex.lgmmMinLag ?? 1;
        const lgMax = ex.lgmmMaxLag ?? lgMin;
        const eqSetting = ex.eq || INSTRUMENT_EQUATIONS.BOTH;
        if (eqSetting !== INSTRUMENT_EQUATIONS.LEVEL) {
          addGmmDiffBlock(`gmm_diff_ext_${ex.name}`, ex.name, getter, gMin, gMax);
        }
        if (isSystem && eqSetting !== INSTRUMENT_EQUATIONS.DIFF) {
          addGmmLevelBlock(`gmm_level_ext_${ex.name}`, ex.name, getter, lgMin, lgMax);
        }
      } else {
        addIvBlock("iv_excluded", "iv_excluded", ex.name, null, getter, ex.eq || ivEqDefault);
      }
    }
  }

  const rawColsCount = rawColumns.length;
  if (rawColsCount === 0) {
    throw new Error("Instrument matrix is empty. Check lag limits and instrument configuration.");
  }
  if (rawColsCount > MAX_RAW_INSTRUMENT_COLS) {
    throw new Error(
      `Instrument count (${rawColsCount}) exceeds the client-side limit (${MAX_RAW_INSTRUMENT_COLS}). Enable "Collapse Instruments", restrict Max Lag, or enable PCA reduction.`
    );
  }

  let Z_byEntity = entityBlocks.map((blk, eIdx) => {
    const m = blk.stackedRows.length;
    const Zi = new Array(m);
    for (let r = 0; r < m; r++) {
      const row = new Array(rawColsCount);
      for (let j = 0; j < rawColsCount; j++) {
        row[j] = rawColumns[j].valuesByEntity[eIdx][r];
      }
      Zi[r] = row;
    }
    return Zi;
  });

  // Optional Zero-Preserving Block-Separated PCA on GMM columns
  const gmmDiffCols = [];
  const gmmLevelCols = [];
  const ivColIndices = [];
  rawColumns.forEach((col, idx) => {
    if (col.isGmm) {
      if (col.category === "gmm_level") gmmLevelCols.push(idx);
      else gmmDiffCols.push(idx);
    } else {
      ivColIndices.push(idx);
    }
  });

  const totalGmmCols = gmmDiffCols.length + gmmLevelCols.length;
  let pcaInfo = {
    pcaApplied: false,
    pcaOriginalGmmCols: totalGmmCols,
    pcaRetainedCols: totalGmmCols,
    pcaDiffRetained: gmmDiffCols.length,
    pcaLevelRetained: gmmLevelCols.length,
    pcaVarianceExplained: null
  };

  if (usePca && !isAH && totalGmmCols > 1) {
    const pcaRes = applyPcaToGmmColumns(
      Z_byEntity,
      entityBlocks,
      gmmDiffCols,
      gmmLevelCols,
      ivColIndices,
      pcaOptions,
      terms.length
    );
    Z_byEntity = pcaRes.Z_byEntity;
    pcaInfo = {
      pcaApplied: pcaRes.pcaApplied,
      pcaOriginalGmmCols: pcaRes.pcaOriginalGmmCols,
      pcaRetainedCols: pcaRes.pcaRetainedCols,
      pcaDiffRetained: pcaRes.pcaDiffRetained,
      pcaLevelRetained: pcaRes.pcaLevelRetained,
      pcaVarianceExplained: pcaRes.pcaVarianceExplained
    };
  }

  const finalJ = Z_byEntity[0] ? Z_byEntity[0][0].length : 0;

  // Compute exact scale-invariant column rank of Z via equilibrated Z'Z
  const ZtZ = zeros(finalJ, finalJ);
  for (const Zi of Z_byEntity) {
    for (let r = 0; r < Zi.length; r++) {
      const row = Zi[r];
      for (let a = 0; a < finalJ; a++) {
        const va = row[a];
        if (va === 0) continue;
        for (let b = a; b < finalJ; b++) {
          ZtZ[a][b] += va * row[b];
        }
      }
    }
  }
  for (let a = 0; a < finalJ; a++) {
    for (let b = 0; b < a; b++) ZtZ[a][b] = ZtZ[b][a];
  }
  const { rank: instrumentRank } = pinvSymmetricEquilibrated(ZtZ, 1e-11, true);

  return {
    Z_byEntity,
    nInstrumentsRaw: rawColsCount,
    nInstrumentsFinal: finalJ,
    nInstrumentsRank: instrumentRank,
    nGmmCols: totalGmmCols,
    nIvCols: ivColIndices.length,
    groups: Array.from(groupRegistry.values()),
    pcaInfo
  };
}

// ============================================================================
// 7. INITIAL WEIGHTING MATRIX H_i (h(1), h(2), h(3))
// ============================================================================

/**
 * Resolves effective H matrix type based on method, transform, and user selection.
 * Normalizes h(3) -> h(2) on Difference GMM (no level equation).
 */
export function resolveHMode(method, transform, hMode = DYNAMIC_H_MODES.AUTO) {
  if (method === DYNAMIC_GMM_METHODS.AH_LEVEL || method === DYNAMIC_GMM_METHODS.AH_DIFF) {
    return DYNAMIC_H_MODES.H1;
  }
  if (transform === DYNAMIC_TRANSFORMS.FOD) {
    return DYNAMIC_H_MODES.H1;
  }
  if (hMode === DYNAMIC_H_MODES.AUTO) {
    return method === DYNAMIC_GMM_METHODS.SYSTEM
      ? DYNAMIC_H_MODES.H3
      : DYNAMIC_H_MODES.H2;
  }
  if (method === DYNAMIC_GMM_METHODS.DIFFERENCE && hMode === DYNAMIC_H_MODES.H3) {
    return DYNAMIC_H_MODES.H2;
  }
  return hMode;
}

export function buildEntityHMatrix(blk, isSystem, useFod, hResolved) {
  const mD = blk.transRows.length;
  const mL = blk.levelRows.length;
  const m = mD + mL;

  if (hResolved === DYNAMIC_H_MODES.H1 || useFod) {
    return identity(m);
  }

  const H = zeros(m, m);

  for (let a = 0; a < mD; a++) {
    H[a][a] = 2.0;
    const ta = blk.transRows[a].slot;
    for (let b = a + 1; b < mD; b++) {
      const tb = blk.transRows[b].slot;
      if (Math.abs(ta - tb) === 1) {
        H[a][b] = -1.0;
        H[b][a] = -1.0;
      }
    }
  }

  if (isSystem && mL > 0) {
    for (let a = 0; a < mL; a++) {
      H[mD + a][mD + a] = 1.0;
    }

    if (hResolved === DYNAMIC_H_MODES.H3) {
      for (let a = 0; a < mD; a++) {
        const td = blk.transRows[a].slot;
        for (let b = 0; b < mL; b++) {
          const tl = blk.levelRows[b].slot;
          let val = 0;
          if (tl === td) val = 1.0;
          else if (tl === td - 1) val = -1.0;
          if (val !== 0) {
            H[a][mD + b] = val;
            H[mD + b][a] = val;
          }
        }
      }
    }
  }

  return H;
}

// ============================================================================
// 8. CORE GMM ESTIMATOR (1-STEP, 2-STEP, ITERATED, WINDMEIJER 2005, AH-IV)
// ============================================================================

function computeOptimalWeightDenominator(Z_byEntity, e_byEntity, J) {
  const W = zeros(J, J);
  for (let i = 0; i < Z_byEntity.length; i++) {
    const Zi = Z_byEntity[i];
    const ei = e_byEntity[i];
    const m = Zi.length;
    const ziE = new Float64Array(J);
    for (let r = 0; r < m; r++) {
      const er = ei[r];
      if (er === 0) continue;
      const row = Zi[r];
      for (let j = 0; j < J; j++) {
        ziE[j] += row[j] * er;
      }
    }
    for (let a = 0; a < J; a++) {
      const va = ziE[a];
      if (va === 0) continue;
      for (let b = a; b < J; b++) {
        W[a][b] += va * ziE[b];
      }
    }
  }
  for (let a = 0; a < J; a++) {
    for (let b = 0; b < a; b++) W[a][b] = W[b][a];
  }
  return W;
}

function computeMomentVector(Z_byEntity, e_byEntity, J) {
  const g = new Array(J).fill(0);
  for (let i = 0; i < Z_byEntity.length; i++) {
    const Zi = Z_byEntity[i];
    const ei = e_byEntity[i];
    for (let r = 0; r < Zi.length; r++) {
      const er = ei[r];
      if (er === 0) continue;
      const row = Zi[r];
      for (let j = 0; j < J; j++) g[j] += row[j] * er;
    }
  }
  return g;
}

/**
 * Solves linear GMM step with scale-invariant diagonal equilibration:
 * beta = (S_ZX' A S_ZX)^+ S_ZX' A S_Zy
 */
function solveGmmStep(S_ZX, S_Zy, A) {
  const S_ZX_t = transpose(S_ZX);
  const S_ZX_t_A = matMul(S_ZX_t, A);
  const M = matMul(S_ZX_t_A, S_ZX);
  const { inv: MInv, rank, isSingular } = pinvSymmetricEquilibrated(M, 1e-11, true);
  const rhs = matVecMul(S_ZX_t_A, S_Zy);
  const beta = matVecMul(MInv, rhs);
  return { beta, M, MInv, S_ZX_t_A, rank, isSingular };
}

function computeWindmeijerD(entityBlocks, Z_byEntity, ePrev_byEntity, gCurr, A_curr, MInv_curr, S_ZX_t_A_curr, K, J) {
  const aVec = matVecMul(A_curr, gCurr);
  const N = entityBlocks.length;
  const Ba = Array.from({ length: K }, () => new Float64Array(J));

  for (let i = 0; i < N; i++) {
    const Zi = Z_byEntity[i];
    const Xi = entityBlocks[i].X;
    const ei = ePrev_byEntity[i];
    const m = Zi.length;

    const qi = new Float64Array(m);
    let si = 0;
    for (let r = 0; r < m; r++) {
      let s = 0;
      const zRow = Zi[r];
      for (let j = 0; j < J; j++) s += zRow[j] * aVec[j];
      qi[r] = s;
      si += ei[r] * s;
    }

    for (let k = 0; k < K; k++) {
      let rik = 0;
      for (let r = 0; r < m; r++) {
        rik += Xi[r][k] * qi[r];
      }
      const baK = Ba[k];
      for (let r = 0; r < m; r++) {
        const vik = si * Xi[r][k] + rik * ei[r];
        if (vik === 0) continue;
        const zRow = Zi[r];
        for (let j = 0; j < J; j++) {
          baK[j] += zRow[j] * vik;
        }
      }
    }
  }

  const P = matMul(MInv_curr, S_ZX_t_A_curr);
  const D = zeros(K, K);
  for (let k = 0; k < K; k++) {
    const baK = Ba[k];
    for (let row = 0; row < K; row++) {
      let s = 0;
      for (let j = 0; j < J; j++) s += P[row][j] * baK[j];
      D[row][k] = s;
    }
  }
  return D;
}

function computeResidualsBundle(entityBlocks, beta) {
  const K = beta.length;
  const stackedByEntity = [];
  const diffForAbByEntity = [];
  const levelCompositeByEntity = [];
  const levelIdiosyncraticByEntity = [];

  let sumSqTrans = 0;
  let sumSqLevel = 0;
  let nTrans = 0;
  let nLevel = 0;

  const yAll = [];
  const yHatAll = [];

  for (let i = 0; i < entityBlocks.length; i++) {
    const blk = entityBlocks[i];

    const eStack = new Array(blk.X.length);
    for (let r = 0; r < blk.X.length; r++) {
      let yh = 0;
      const xr = blk.X[r];
      for (let k = 0; k < K; k++) yh += xr[k] * beta[k];
      const res = blk.y[r] - yh;
      eStack[r] = res;
      if (r < blk.transRows.length) {
        sumSqTrans += res * res;
        nTrans++;
      } else {
        sumSqLevel += res * res;
        nLevel++;
      }
    }
    stackedByEntity.push(eStack);

    const fdRes = new Array(blk.X_fd.length);
    for (let r = 0; r < blk.X_fd.length; r++) {
      let yh = 0;
      const xr = blk.X_fd[r];
      for (let k = 0; k < K; k++) yh += xr[k] * beta[k];
      fdRes[r] = blk.y_fd[r] - yh;
    }
    diffForAbByEntity.push({
      entityKey: blk.entity.key,
      slots: blk.fdRows.map((fr) => fr.slot),
      residuals: fdRes,
      X_fd: blk.X_fd
    });

    const comp = [];
    let meanE = 0;
    for (let r = 0; r < blk.X_allLevel.length; r++) {
      let yh = 0;
      const xr = blk.X_allLevel[r];
      for (let k = 0; k < K; k++) yh += xr[k] * beta[k];
      const er = blk.y_allLevel[r] - yh;
      comp.push({
        entityKey: blk.entity.key,
        entityLabel: blk.entity.label,
        slot: blk.allLevelRows[r].slot,
        timeLabel: blk.allLevelRows[r].timeLabel,
        y: blk.y_allLevel[r],
        fitted: yh,
        residual: er
      });
      meanE += er;
      yAll.push(blk.y_allLevel[r]);
      yHatAll.push(yh);
    }
    if (comp.length > 0) meanE /= comp.length;

    levelCompositeByEntity.push(comp);
    levelIdiosyncraticByEntity.push(
      comp.map((c) => ({
        ...c,
        residual: c.residual - meanE
      }))
    );
  }

  let levelPseudoR2 = NaN;
  if (yAll.length > 2) {
    const n = yAll.length;
    let mY = 0;
    let mH = 0;
    for (let i = 0; i < n; i++) {
      mY += yAll[i];
      mH += yHatAll[i];
    }
    mY /= n;
    mH /= n;
    let cov = 0;
    let vY = 0;
    let vH = 0;
    for (let i = 0; i < n; i++) {
      const dy = yAll[i] - mY;
      const dh = yHatAll[i] - mH;
      cov += dy * dh;
      vY += dy * dy;
      vH += dh * dh;
    }
    if (vY > 1e-14 && vH > 1e-14) {
      const r = cov / Math.sqrt(vY * vH);
      levelPseudoR2 = r * r;
    }
  }

  return {
    stackedByEntity,
    diffForAbByEntity,
    levelCompositeByEntity,
    levelIdiosyncraticByEntity,
    sumSqTrans,
    sumSqLevel,
    nTrans,
    nLevel,
    levelPseudoR2
  };
}

/**
 * Core Dynamic Panel GMM estimation routine.
 */
export function fitDynamicGmmCore(panelData, spec, options = {}) {
  const {
    method = DYNAMIC_GMM_METHODS.SYSTEM,
    transform = DYNAMIC_TRANSFORMS.FD,
    step = DYNAMIC_STEPS.TWOSTEP,
    hMode = DYNAMIC_H_MODES.AUTO,
    vce = DYNAMIC_VCE_MODES.ROBUST,
    small = false,
    ciLevel = 95,
    maxIter = 50,
    iterTol = 1e-8
  } = spec;

  const { prebuiltTransformed = null, subsetFilter = null } = options;
  const transformed = prebuiltTransformed || buildTransformedPanel(panelData, spec);
  const instSys = buildInstrumentSystem(transformed, panelData, spec, subsetFilter);

  const { entityBlocks, isSystem, isAH, useFod, terms, nGroups, nObs } = transformed;
  const { Z_byEntity, nInstrumentsFinal: J, nInstrumentsRank } = instSys;
  const K = terms.length;

  if (nInstrumentsRank < K) {
    throw new Error(
      `Model is underidentified: instrument rank (${nInstrumentsRank}) is less than the number of estimated parameters (${K}).`
    );
  }

  const hResolved = resolveHMode(method, transform, hMode);
  const effectiveStep = isAH ? DYNAMIC_STEPS.ONESTEP : step;

  const S_ZX = zeros(J, K);
  const S_Zy = new Array(J).fill(0);
  const ZhZ = zeros(J, J);
  const H_byEntity = new Array(entityBlocks.length);

  for (let i = 0; i < entityBlocks.length; i++) {
    const blk = entityBlocks[i];
    const Zi = Z_byEntity[i];
    const Xi = blk.X;
    const yi = blk.y;
    const m = Zi.length;

    const Hi = buildEntityHMatrix(blk, isSystem, useFod, hResolved);
    H_byEntity[i] = Hi;

    for (let r = 0; r < m; r++) {
      const zRow = Zi[r];
      const xRow = Xi[r];
      const yr = yi[r];
      for (let j = 0; j < J; j++) {
        const zj = zRow[j];
        if (zj === 0) continue;
        S_Zy[j] += zj * yr;
        for (let k = 0; k < K; k++) {
          S_ZX[j][k] += zj * xRow[k];
        }
      }
    }

    const HZi = matMul(Hi, Zi);
    for (let r = 0; r < m; r++) {
      const zRow = Zi[r];
      const hzRow = HZi[r];
      for (let a = 0; a < J; a++) {
        const za = zRow[a];
        if (za === 0) continue;
        for (let b = a; b < J; b++) {
          ZhZ[a][b] += za * hzRow[b];
        }
      }
    }
  }
  for (let a = 0; a < J; a++) {
    for (let b = 0; b < a; b++) ZhZ[a][b] = ZhZ[b][a];
  }

  // ---------------- STEP 1: ONE-STEP GMM ----------------
  const { inv: A1, rank: rankA1 } = pinvSymmetricEquilibrated(ZhZ, 1e-11, true);
  const step1Solve = solveGmmStep(S_ZX, S_Zy, A1);
  const res1 = computeResidualsBundle(entityBlocks, step1Solve.beta);
  const g1 = computeMomentVector(Z_byEntity, res1.stackedByEntity, J);

  // Separate sigma_1^2 for:
  // (a) 1-Step Conventional VCE (uses nObs - K when small)
  // (b) Sargan Overid Test (STATA xtabond2 exact formula: transformed residual variance, divisor N_trans)
  const usesFdFactor2 = !useFod && hResolved !== DYNAMIC_H_MODES.H1;
  const denomVce = small ? Math.max(1, nObs - K) : Math.max(1, nObs);
  let sigma1SqVce;
  if (isSystem) {
    sigma1SqVce = res1.sumSqLevel / denomVce;
  } else if (usesFdFactor2) {
    sigma1SqVce = res1.sumSqTrans / (2.0 * denomVce);
  } else {
    sigma1SqVce = res1.sumSqTrans / denomVce;
  }

  const denomSargan = Math.max(1, res1.nTrans);
  const sigma1SqSargan = usesFdFactor2
    ? res1.sumSqTrans / (2.0 * denomSargan)
    : res1.sumSqTrans / denomSargan;

  const vcov1Conv = scaleMat(step1Solve.MInv, sigma1SqVce);

  // One-step Arellano (1987) Cluster-Robust VCE
  const W2 = computeOptimalWeightDenominator(Z_byEntity, res1.stackedByEntity, J);
  const meat1 = matMul(matMul(step1Solve.S_ZX_t_A, W2), transpose(step1Solve.S_ZX_t_A));
  const vcov1RobRaw = matMul(matMul(step1Solve.MInv, meat1), step1Solve.MInv);
  const vcov1Rob = enforcePsdSymmetric(vcov1RobRaw).matrix;

  // Two-Step solution (always computed so Hansen J is also available in 1-step)
  const { inv: A2, rank: rankA2 } = pinvSymmetricEquilibrated(W2, 1e-11, true);
  const w2Singular = rankA2 < J;
  const step2Solve = solveGmmStep(S_ZX, S_Zy, A2);
  const res2 = computeResidualsBundle(entityBlocks, step2Solve.beta);
  const g2 = computeMomentVector(Z_byEntity, res2.stackedByEntity, J);

  // Windmeijer (2005) Finite-Sample Corrected VCE for Two-Step GMM
  const D2 = computeWindmeijerD(
    entityBlocks,
    Z_byEntity,
    res1.stackedByEntity,
    g2,
    A2,
    step2Solve.MInv,
    step2Solve.S_ZX_t_A,
    K,
    J
  );
  const DM2 = matMul(D2, step2Solve.MInv);
  const M2Dt = transpose(DM2);
  const DV1Dt = matMul(matMul(D2, vcov1Rob), transpose(D2));
  const vcov2WcRaw = addMat(addMat(step2Solve.MInv, addMat(DM2, M2Dt)), DV1Dt);
  const vcov2Wc = enforcePsdSymmetric(vcov2WcRaw).matrix;

  // ---------------- SELECT FINAL STEP (1-STEP, 2-STEP, OR ITERATED) ----------------
  let finalBeta = step2Solve.beta;
  let finalRes = res2;
  let finalA = A2;
  let finalW = W2;
  let finalMInv = step2Solve.MInv;
  let finalSZXtA = step2Solve.S_ZX_t_A;
  let finalG = g2;
  let finalVcovUncorrected = step2Solve.MInv;
  let finalVcovRobust = vcov2Wc;
  let finalWSingular = w2Singular;
  let iterations = 2;
  let converged = true;
  let iterWindmeijerFallback = false;

  if (effectiveStep === DYNAMIC_STEPS.ONESTEP) {
    finalBeta = step1Solve.beta;
    finalRes = res1;
    finalA = A1;
    finalW = ZhZ;
    finalMInv = step1Solve.MInv;
    finalSZXtA = step1Solve.S_ZX_t_A;
    finalG = g1;
    finalVcovUncorrected = vcov1Conv;
    finalVcovRobust = vcov1Rob;
    iterations = 1;
  } else if (effectiveStep === DYNAMIC_STEPS.ITERATED) {
    let prevBeta = step2Solve.beta;
    let prevRes = res2;
    let currSolve = step2Solve;
    let currA = A2;
    let currW = W2;
    let currG = g2;
    let currRes = res2;
    let currRankW = rankA2;
    converged = false;
    iterations = 2;

    for (let iter = 3; iter <= maxIter; iter++) {
      const Wk = computeOptimalWeightDenominator(Z_byEntity, prevRes.stackedByEntity, J);
      const { inv: Ak, rank: rankWk } = pinvSymmetricEquilibrated(Wk, 1e-11, true);
      const solveK = solveGmmStep(S_ZX, S_Zy, Ak);
      const resK = computeResidualsBundle(entityBlocks, solveK.beta);
      const gK = computeMomentVector(Z_byEntity, resK.stackedByEntity, J);

      let maxRelDiff = 0;
      for (let k = 0; k < K; k++) {
        const diff = Math.abs(solveK.beta[k] - prevBeta[k]) / (1 + Math.abs(prevBeta[k]));
        if (diff > maxRelDiff) maxRelDiff = diff;
      }

      iterations = iter;
      prevRes = currRes;
      currSolve = solveK;
      currA = Ak;
      currW = Wk;
      currG = gK;
      currRes = resK;
      currRankW = rankWk;
      prevBeta = solveK.beta;

      if (maxRelDiff < iterTol) {
        converged = true;
        break;
      }
    }

    finalBeta = currSolve.beta;
    finalRes = currRes;
    finalA = currA;
    finalW = currW;
    finalMInv = currSolve.MInv;
    finalSZXtA = currSolve.S_ZX_t_A;
    finalG = currG;
    finalVcovUncorrected = currSolve.MInv;
    finalWSingular = currRankW < J;

    const Dinf = computeWindmeijerD(
      entityBlocks,
      Z_byEntity,
      currRes.stackedByEntity,
      currG,
      currA,
      currSolve.MInv,
      currSolve.S_ZX_t_A,
      K,
      J
    );
    const IminusD = identity(K);
    for (let r = 0; r < K; r++) {
      for (let c = 0; c < K; c++) IminusD[r][c] -= Dinf[r][c];
    }

    const idtId = matMul(transpose(IminusD), IminusD);
    const { inv: idtIdInv, rank: rankID } = pinvSymmetricEquilibrated(idtId, 1e-10, true);
    if (rankID === K) {
      const invIminusD = matMul(idtIdInv, transpose(IminusD));
      const vIterRaw = matMul(matMul(invIminusD, currSolve.MInv), transpose(invIminusD));
      finalVcovRobust = enforcePsdSymmetric(vIterRaw).matrix;
    } else {
      iterWindmeijerFallback = true;
      const Dprev = matMul(Dinf, currSolve.MInv);
      const fallbackRaw = addMat(
        addMat(currSolve.MInv, addMat(Dprev, transpose(Dprev))),
        matMul(matMul(Dinf, currSolve.MInv), transpose(Dinf))
      );
      finalVcovRobust = enforcePsdSymmetric(fallbackRaw).matrix;
    }
  }

  // Select active VCE & apply exact STATA xtabond2 / ivregress small-sample adjustment
  const isRobust = vce === DYNAMIC_VCE_MODES.ROBUST;
  const hasConstant = terms.some((t) => t.isConstant);
  let activeVcov = isRobust ? finalVcovRobust : finalVcovUncorrected;
  let smallScaleFactor = 1.0;
  let dfDenom = null;

  if (small) {
    if (isRobust && nGroups > 1 && nObs > K) {
      // Exact STATA xtabond2 & ivregress small-sample cluster-robust scaling
      smallScaleFactor = ((nObs - 1) / (nObs - K)) * (nGroups / (nGroups - 1));
      activeVcov = scaleMat(activeVcov, smallScaleFactor);
      // STATA xtabond2 uses df = G when noconstant, G - 1 when constant present; ivregress uses G - 1
      dfDenom = hasConstant || isAH ? nGroups - 1 : nGroups;
    } else if (!isRobust && nObs > K) {
      dfDenom = nObs - K;
      if (effectiveStep !== DYNAMIC_STEPS.ONESTEP) {
        smallScaleFactor = nObs / (nObs - K);
        activeVcov = scaleMat(activeVcov, smallScaleFactor);
      }
    }
  }

  const params = computeParamInference(finalBeta, activeVcov, {
    small,
    dfDenom,
    ciLevel
  }).map((inf, idx) => ({
    ...inf,
    key: terms[idx].key,
    label: terms[idx].label,
    kind: terms[idx].kind,
    baseVar: terms[idx].baseVar,
    lagOrder: terms[idx].lagOrder,
    role: terms[idx].role,
    isConstant: terms[idx].isConstant,
    isTimeDummy: terms[idx].isTimeDummy
  }));

  const nonConstIndices = [];
  const lagYIndices = [];
  const timeDummyIndices = [];
  terms.forEach((t, idx) => {
    if (!t.isConstant) nonConstIndices.push(idx);
    if (t.kind === "lag_y") lagYIndices.push(idx);
    if (t.isTimeDummy) timeDummyIndices.push(idx);
  });

  const waldAll = computeWaldTest(finalBeta, activeVcov, nonConstIndices, { small, dfDenom });
  const waldLagY = computeWaldTest(finalBeta, activeVcov, lagYIndices, { small, dfDenom });
  const waldTimeDummies =
    timeDummyIndices.length > 0
      ? computeWaldTest(finalBeta, activeVcov, timeDummyIndices, { small, dfDenom })
      : null;

  let waldPersistenceUnit = null;
  if (lagYIndices.length > 0) {
    const Runit = zeros(1, K);
    lagYIndices.forEach((idx) => (Runit[0][idx] = 1));
    waldPersistenceUnit = computeLinearContrastWald(finalBeta, activeVcov, Runit, [1.0], {
      small,
      dfDenom
    });
  }

  // Overidentification objective values (exact STATA xtabond2 Sargan & Hansen J)
  const overidDf = Math.max(0, nInstrumentsRank - K);
  const sarganRaw =
    sigma1SqSargan > 1e-18 ? Math.max(0, dot(g1, matVecMul(A1, g1)) / sigma1SqSargan) : NaN;
  const hansenStep2Raw = Math.max(0, dot(g2, matVecMul(A2, g2)));
  const hansenFinalRaw =
    effectiveStep === DYNAMIC_STEPS.ITERATED
      ? Math.max(0, dot(finalG, matVecMul(finalA, finalG)))
      : hansenStep2Raw;

  return {
    spec: {
      method,
      transform: isAH ? DYNAMIC_TRANSFORMS.FD : transform,
      step: effectiveStep,
      hModeRequested: hMode,
      hModeUsed: hResolved,
      vce,
      small,
      ciLevel,
      collapse: Boolean(spec.collapse),
      usePca: Boolean(spec.usePca)
    },
    summary: {
      nObs,
      nTransRows: transformed.nTransRows,
      nLevelRows: transformed.nLevelRows,
      nStackedRows: transformed.nStackedRows,
      nGroups,
      nGroupsTotal: panelData.nGroupsTotal,
      tMin: transformed.tMin,
      tAvg: transformed.tAvg,
      tMax: transformed.tMax,
      nParams: K,
      nInstrumentsRaw: instSys.nInstrumentsRaw,
      nInstrumentsFinal: instSys.nInstrumentsFinal,
      nInstrumentsRank,
      instrumentGroupRatio: nGroups > 0 ? nInstrumentsRank / nGroups : NaN,
      overidDf,
      iterations,
      converged,
      iterWindmeijerFallback,
      w2Singular: finalWSingular,
      smallScaleFactor,
      dfDenom,
      timeDummyRefLabel: panelData.timeDummyRefLabel,
      levelPseudoR2: finalRes.levelPseudoR2
    },
    beta: finalBeta,
    vcov: activeVcov,
    vcovUncorrected: finalVcovUncorrected,
    vcovRobust: finalVcovRobust,
    vcovOneStepRob: vcov1Rob,
    params,
    terms,
    droppedTerms: transformed.droppedTerms,
    wald: {
      all: waldAll,
      lagY: waldLagY,
      timeDummies: waldTimeDummies,
      persistenceUnit: waldPersistenceUnit
    },
    overidRaw: {
      df: overidDf,
      sarganStat: sarganRaw,
      hansenStat: hansenFinalRaw,
      hansenStep2Stat: hansenStep2Raw,
      sigma1Sq: sigma1SqVce,
      sigma1SqVce,
      sigma1SqSargan,
      rankA1,
      rankA2,
      w2Singular: finalWSingular
    },
    residuals: finalRes,
    step1: {
      beta: step1Solve.beta,
      A1,
      M1Inv: step1Solve.MInv,
      g1,
      sigma1Sq: sigma1SqVce,
      sigma1SqSargan,
      residuals: res1
    },
    internals: {
      transformed,
      instSys,
      S_ZX,
      S_Zy,
      A: finalA,
      W: finalW,
      MInv: finalMInv,
      S_ZX_t_A: finalSZXtA,
      H_byEntity,
      Z_byEntity
    }
  };
}
