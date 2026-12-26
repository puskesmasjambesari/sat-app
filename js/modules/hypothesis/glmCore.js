/**
 * js/modules/hypothesis/glmCore.js
 * Core Linear Algebra, WLS-QR Engine, Type I/II/III SSCP,
 * Multivariate Tests, Observed Power (Noncentral F), and Robust HC0-HC4 SE.
 */

import { transpose, matMul } from "../../core/math/linalg.js";
import {
  logGamma,
  regularizedIncompleteBeta,
  fPValue,
  fQuantile
} from "../../core/math/distributions.js";

export const EPS = 1e-12;

export function mean(arr) {
  if (!arr.length) return NaN;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

export function median(arr) {
  if (!arr.length) return NaN;
  const s = arr.slice().sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

export function sampleVariance(arr) {
  const n = arr.length;
  if (n < 2) return 0;
  const m = mean(arr);
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - m;
    ss += d * d;
  }
  return ss / (n - 1);
}

export function sampleSD(arr) {
  return Math.sqrt(Math.max(0, sampleVariance(arr)));
}

export function sortUniqueValues(rawValues) {
  const map = new Map();
  for (let i = 0; i < rawValues.length; i++) {
    const v = rawValues[i];
    const key = String(v);
    if (!map.has(key)) map.set(key, v);
  }
  const entries = Array.from(map.entries());
  const allNumeric = entries.every(([, v]) => v !== "" && v !== null && !Number.isNaN(Number(v)));
  entries.sort((a, b) => {
    if (allNumeric) return Number(a[1]) - Number(b[1]);
    return a[0].localeCompare(b[0], undefined, { numeric: true, sensitivity: "base" });
  });
  return entries.map(([key, raw]) => ({ key, raw }));
}

function combinations(arr, k) {
  const out = [];
  function backtrack(start, current) {
    if (current.length === k) {
      out.push(current.slice());
      return;
    }
    for (let i = start; i < arr.length; i++) {
      current.push(arr[i]);
      backtrack(i + 1, current);
      current.pop();
    }
  }
  backtrack(0, []);
  return out;
}

/**
 * Column-pivoted double Modified Gram-Schmidt QR decomposition (rank-revealing).
 */
export function qrRankRevealing(X, tol = 1e-10) {
  const n = X.length;
  const p = X[0] ? X[0].length : 0;
  if (p === 0) {
    return { n, p: 0, rank: 0, Qcols: [], R: [], perm: new Int32Array(0) };
  }

  const cols = new Array(p);
  const colNormSq = new Float64Array(p);
  const perm = new Int32Array(p);
  for (let j = 0; j < p; j++) {
    const col = new Float64Array(n);
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const v = X[i][j];
      col[i] = v;
      sq += v * v;
    }
    cols[j] = col;
    colNormSq[j] = sq;
    perm[j] = j;
  }

  let maxNorm = 0;
  for (let j = 0; j < p; j++) {
    if (colNormSq[j] > maxNorm) maxNorm = colNormSq[j];
  }
  const thresh = Math.max(tol * tol * Math.max(1, maxNorm), 1e-24);

  const Qcols = [];
  const R = Array.from({ length: p }, () => new Float64Array(p));
  let rank = 0;

  for (let k = 0; k < p; k++) {
    let best = k;
    let bestSq = colNormSq[k];
    for (let j = k + 1; j < p; j++) {
      if (colNormSq[j] > bestSq) {
        bestSq = colNormSq[j];
        best = j;
      }
    }
    if (bestSq <= thresh) break;

    if (best !== k) {
      const tmpCol = cols[k]; cols[k] = cols[best]; cols[best] = tmpCol;
      const tmpSq = colNormSq[k]; colNormSq[k] = colNormSq[best]; colNormSq[best] = tmpSq;
      const tmpP = perm[k]; perm[k] = perm[best]; perm[best] = tmpP;
      for (let i = 0; i < rank; i++) {
        const tmpR = R[i][k]; R[i][k] = R[i][best]; R[i][best] = tmpR;
      }
    }

    const v = cols[k].slice();
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < rank; i++) {
        const qi = Qcols[i];
        let dotVal = 0;
        for (let r = 0; r < n; r++) dotVal += qi[r] * v[r];
        R[i][k] += dotVal;
        for (let r = 0; r < n; r++) v[r] -= dotVal * qi[r];
      }
    }

    let normSq = 0;
    for (let r = 0; r < n; r++) normSq += v[r] * v[r];
    if (normSq <= thresh) {
      colNormSq[k] = 0;
      continue;
    }

    const norm = Math.sqrt(normSq);
    R[rank][k] = norm;
    for (let r = 0; r < n; r++) v[r] /= norm;
    Qcols.push(v);

    for (let j = k + 1; j < p; j++) {
      const cj = cols[j];
      let dotVal = 0;
      for (let r = 0; r < n; r++) dotVal += v[r] * cj[r];
      R[rank][j] = dotVal;
      let newSq = 0;
      for (let r = 0; r < n; r++) {
        cj[r] -= dotVal * v[r];
        newSq += cj[r] * cj[r];
      }
      colNormSq[j] = newSq;
    }
    rank++;
  }

  return { n, p, rank, Qcols, R, perm };
}

export function applySqrtWeights(X, Ymat, sqrtW) {
  if (!sqrtW) return { Xw: X, Yw: Ymat };
  const n = X.length;
  const p = X[0] ? X[0].length : 0;
  const m = Ymat[0].length;
  const Xw = new Array(n);
  const Yw = new Array(n);
  for (let r = 0; r < n; r++) {
    const sw = sqrtW[r];
    const xr = new Array(p);
    for (let j = 0; j < p; j++) xr[j] = X[r][j] * sw;
    Xw[r] = xr;
    const yr = new Array(m);
    for (let c = 0; c < m; c++) yr[c] = Ymat[r][c] * sw;
    Yw[r] = yr;
  }
  return { Xw, Yw };
}

/**
 * Multi-response OLS/WLS & Residual SSCP via rank-revealing QR.
 */
export function fitMultivariateQR(X, Ymat, sqrtW = null) {
  const n = X.length;
  const p = X[0].length;
  const m = Ymat[0].length;
  const { Xw, Yw } = applySqrtWeights(X, Ymat, sqrtW);
  const qr = qrRankRevealing(Xw);
  const { rank, Qcols, R, perm } = qr;

  const QtY = Array.from({ length: rank }, () => new Float64Array(m));
  for (let i = 0; i < rank; i++) {
    const qi = Qcols[i];
    for (let c = 0; c < m; c++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += qi[r] * Yw[r][c];
      QtY[i][c] = s;
    }
  }

  const weightedResiduals = Array.from({ length: n }, () => new Float64Array(m));
  const leverages = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    let h = 0;
    for (let i = 0; i < rank; i++) {
      const qir = Qcols[i][r];
      h += qir * qir;
    }
    leverages[r] = h;
    for (let c = 0; c < m; c++) {
      let fw = 0;
      for (let i = 0; i < rank; i++) fw += Qcols[i][r] * QtY[i][c];
      weightedResiduals[r][c] = Yw[r][c] - fw;
    }
  }

  const E = Array.from({ length: m }, () => new Array(m).fill(0));
  for (let a = 0; a < m; a++) {
    for (let b = a; b < m; b++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += weightedResiduals[r][a] * weightedResiduals[r][b];
      E[a][b] = s;
      E[b][a] = s;
    }
  }

  const B = Array.from({ length: p }, () => new Array(m).fill(0));
  const isRedundant = new Array(p).fill(true);
  for (let i = 0; i < rank; i++) isRedundant[perm[i]] = false;

  for (let c = 0; c < m; c++) {
    const bp = new Float64Array(rank);
    for (let i = rank - 1; i >= 0; i--) {
      let sum = QtY[i][c];
      for (let j = i + 1; j < rank; j++) sum -= R[i][j] * bp[j];
      bp[i] = sum / R[i][i];
    }
    for (let i = 0; i < rank; i++) B[perm[i]][c] = bp[i];
  }

  const fitted = Array.from({ length: n }, () => new Float64Array(m));
  const residuals = Array.from({ length: n }, () => new Float64Array(m));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < m; c++) {
      let f = 0;
      for (let j = 0; j < p; j++) f += X[r][j] * B[j][c];
      fitted[r][c] = f;
      residuals[r][c] = Ymat[r][c] - f;
    }
  }

  const invR = Array.from({ length: rank }, () => new Float64Array(rank));
  for (let i = rank - 1; i >= 0; i--) {
    invR[i][i] = 1.0 / R[i][i];
    for (let j = i + 1; j < rank; j++) {
      let sum = 0;
      for (let k = i + 1; k <= j; k++) sum -= R[i][k] * invR[k][j];
      invR[i][j] = sum / R[i][i];
    }
  }

  const gInvXtX = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let i = 0; i < rank; i++) {
    const pi = perm[i];
    for (let j = i; j < rank; j++) {
      const pj = perm[j];
      let sum = 0;
      const startK = Math.max(i, j);
      for (let k = startK; k < rank; k++) sum += invR[i][k] * invR[j][k];
      gInvXtX[pi][pj] = sum;
      gInvXtX[pj][pi] = sum;
    }
  }

  return {
    n,
    p,
    rank,
    dfError: n - rank,
    B,
    isRedundant,
    fitted,
    residuals,
    weightedResiduals,
    leverages,
    E,
    gInvXtX,
    Xw,
    Yw
  };
}

export function computeZeroModelSSCP(Yw) {
  const n = Yw.length;
  const m = Yw[0].length;
  const E = Array.from({ length: m }, () => new Array(m).fill(0));
  for (let a = 0; a < m; a++) {
    for (let b = a; b < m; b++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += Yw[r][a] * Yw[r][b];
      E[a][b] = s;
      E[b][a] = s;
    }
  }
  return { rank: 0, E };
}

export function computeResidualSSCP(Xw, Yw) {
  const p = Xw[0] ? Xw[0].length : 0;
  if (p === 0) return computeZeroModelSSCP(Yw);
  const n = Xw.length;
  const m = Yw[0].length;
  const qr = qrRankRevealing(Xw);
  const { rank, Qcols } = qr;

  const QtY = Array.from({ length: rank }, () => new Float64Array(m));
  for (let i = 0; i < rank; i++) {
    const qi = Qcols[i];
    for (let c = 0; c < m; c++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += qi[r] * Yw[r][c];
      QtY[i][c] = s;
    }
  }

  const res = Array.from({ length: n }, () => new Float64Array(m));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < m; c++) {
      let f = 0;
      for (let i = 0; i < rank; i++) f += Qcols[i][r] * QtY[i][c];
      res[r][c] = Yw[r][c] - f;
    }
  }

  const E = Array.from({ length: m }, () => new Array(m).fill(0));
  for (let a = 0; a < m; a++) {
    for (let b = a; b < m; b++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += res[r][a] * res[r][b];
      E[a][b] = s;
      E[b][a] = s;
    }
  }
  return { rank, E };
}

export function subColumns(X, keepIndices) {
  const n = X.length;
  const k = keepIndices.length;
  const out = new Array(n);
  for (let r = 0; r < n; r++) {
    const row = new Array(k);
    for (let j = 0; j < k; j++) row[j] = X[r][keepIndices[j]];
    out[r] = row;
  }
  return out;
}

export function choleskyDecomp(A) {
  const n = A.length;
  const L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) {
        if (sum <= 1e-14) return null;
        L[i][j] = Math.sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  return L;
}

export function invertLowerTriangular(L) {
  const n = L.length;
  const inv = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    inv[i][i] = 1.0 / L[i][i];
    for (let j = 0; j < i; j++) {
      let sum = 0;
      for (let k = j; k < i; k++) sum -= L[i][k] * inv[k][j];
      inv[i][j] = sum / L[i][i];
    }
  }
  return inv;
}

export function logDetSPD(A) {
  const L = choleskyDecomp(A);
  if (!L) return null;
  let s = 0;
  for (let i = 0; i < L.length; i++) s += Math.log(L[i][i]);
  return 2 * s;
}

export function symmetricEigenvalues(Ain) {
  const n = Ain.length;
  if (n === 1) return [Math.max(0, Ain[0][0])];
  const A = Ain.map(row => row.slice());
  const maxIter = 100 * n * n;

  for (let iter = 0; iter < maxIter; iter++) {
    let p = 0, q = 1, maxOff = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const val = Math.abs(A[i][j]);
        if (val > maxOff) {
          maxOff = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-13) break;

    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;

    for (let r = 0; r < n; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p], arq = A[r][q];
        A[r][p] = c * arp - s * arq;
        A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq;
        A[q][r] = A[r][q];
      }
    }
  }

  const vals = [];
  for (let i = 0; i < n; i++) vals.push(Math.max(0, A[i][i]));
  vals.sort((a, b) => b - a);
  return vals;
}

/**
 * Exact Noncentral F CDF via Poisson-weighted Incomplete Beta series.
 * Note: SAT distributions.js signature is regularizedIncompleteBeta(x, a, b).
 */
export function noncentralFCDF(x, df1, df2, lambda) {
  if (!Number.isFinite(x) || x <= 0) return 0;
  if (!Number.isFinite(df1) || !Number.isFinite(df2) || df1 <= 0 || df2 <= 0) return NaN;
  const lam = Math.max(0, lambda);
  const y = (df1 * x) / (df1 * x + df2);
  if (lam < 1e-12) {
    return regularizedIncompleteBeta(y, df1 / 2, df2 / 2);
  }

  const halfLam = 0.5 * lam;
  const j0 = Math.floor(halfLam);
  const logP0 = -halfLam + j0 * Math.log(halfLam) - logGamma(j0 + 1);
  const p0 = Math.exp(logP0);

  let sum = p0 * regularizedIncompleteBeta(y, df1 / 2 + j0, df2 / 2);

  let pj = p0;
  for (let j = j0 + 1; j <= j0 + 500; j++) {
    pj *= halfLam / j;
    const term = pj * regularizedIncompleteBeta(y, df1 / 2 + j, df2 / 2);
    sum += term;
    if (pj < 1e-13 && term < 1e-13) break;
  }

  pj = p0;
  for (let j = j0 - 1; j >= 0; j--) {
    pj *= (j + 1) / halfLam;
    const term = pj * regularizedIncompleteBeta(y, df1 / 2 + j, df2 / 2);
    sum += term;
    if (pj < 1e-13 && term < 1e-13) break;
  }

  return Math.min(1, Math.max(0, sum));
}

/**
 * Observed Power matching IBM SPSS GLM (lambda = df1 * F).
 */
export function computeObservedPower(fStat, df1, df2, alpha = 0.05) {
  if (!Number.isFinite(fStat) || fStat < 0 || !Number.isFinite(df1) || !Number.isFinite(df2) || df1 <= 0 || df2 <= 0) {
    return null;
  }
  const fCrit = fQuantile(1 - alpha, df1, df2);
  if (!Number.isFinite(fCrit)) return null;
  const lambda = df1 * fStat;
  return Math.min(1, Math.max(0, 1 - noncentralFCDF(fCrit, df1, df2, lambda)));
}

/**
 * Exact MANOVA/MANCOVA Multivariate Test Statistics (SPSS GLM specification).
 */
export function computeMultivariateTests(H, E, dfH, dfE, alpha = 0.05) {
  const p = E.length;
  if (dfH <= 0 || dfE <= 0) return null;

  const L = choleskyDecomp(E);
  if (!L) return null;
  const Linv = invertLowerTriangular(L);
  const M = matMul(matMul(Linv, H), transpose(Linv));
  for (let i = 0; i < p; i++) {
    for (let j = i + 1; j < p; j++) {
      const avg = 0.5 * (M[i][j] + M[j][i]);
      M[i][j] = avg;
      M[j][i] = avg;
    }
  }

  const lambdas = symmetricEigenvalues(M);
  const s = Math.min(p, dfH);
  const m = (Math.abs(p - dfH) - 1) / 2;
  const nMat = (dfE - p - 1) / 2;

  let pillai = 0;
  for (let i = 0; i < p; i++) pillai += lambdas[i] / (1 + lambdas[i]);
  const df1P = s * (2 * m + s + 1);
  const df2P = s * (2 * nMat + s + 1);
  const fP = (df2P > 0 && df1P > 0 && (s - pillai) > EPS)
    ? ((2 * nMat + s + 1) / (2 * m + s + 1)) * (pillai / (s - pillai))
    : NaN;
  const pP = Number.isFinite(fP) ? fPValue(fP, df1P, df2P) : NaN;
  const etaP = pillai / s;

  let wilks = 1;
  for (let i = 0; i < p; i++) wilks *= 1 / (1 + lambdas[i]);
  wilks = Math.min(1, Math.max(1e-15, wilks));
  const pq = p * dfH;
  const tDenom = p * p + dfH * dfH - 5;
  const tVal = tDenom > 0 ? Math.sqrt((pq * pq - 4) / tDenom) : 1;
  const wVal = dfE + dfH - 0.5 * (p + dfH + 1);
  const df1W = pq;
  const df2W = wVal * tVal - 0.5 * (pq - 2);
  const wPow = Math.pow(wilks, 1 / tVal);
  const fW = (df2W > 0 && df1W > 0 && wPow > EPS)
    ? ((1 - wPow) / wPow) * (df2W / df1W)
    : NaN;
  const pW = Number.isFinite(fW) ? fPValue(fW, df1W, df2W) : NaN;
  const etaW = 1 - Math.pow(wilks, 1 / s);

  let hotelling = 0;
  for (let i = 0; i < p; i++) hotelling += lambdas[i];
  const df1H = pq;
  let df2H, fH;
  if (s === 1) {
    df2H = dfE - p + 1;
    fH = df2H > 0 ? (df2H / df1H) * hotelling : NaN;
  } else {
    df2H = 2 * (s * nMat + 1);
    fH = (df2H > 0 && df1H > 0) ? (df2H * hotelling) / (s * s * (2 * m + s + 1)) : NaN;
  }
  const pH = Number.isFinite(fH) ? fPValue(fH, df1H, df2H) : NaN;
  const etaH = (hotelling / s) / (1 + hotelling / s);

  const roy = lambdas[0];
  const rMax = Math.max(p, dfH);
  const df1R = rMax;
  const df2R = dfE - rMax + dfH;
  const fR = (df2R > 0 && df1R > 0) ? roy * (df2R / df1R) : NaN;
  const pR = Number.isFinite(fR) ? fPValue(fR, df1R, df2R) : NaN;
  const etaR = roy / (1 + roy);

  return [
    { stat: "Pillai's Trace", value: pillai, f: fP, df1: df1P, df2: df2P, p: pP, etaP, power: computeObservedPower(fP, df1P, df2P, alpha) },
    { stat: "Wilks' Lambda", value: wilks, f: fW, df1: df1W, df2: df2W, p: pW, etaP: etaW, power: computeObservedPower(fW, df1W, df2W, alpha) },
    { stat: "Hotelling's Trace", value: hotelling, f: fH, df1: df1H, df2: df2H, p: pH, etaP: etaH, power: computeObservedPower(fH, df1H, df2H, alpha) },
    { stat: "Roy's Largest Root", value: roy, f: fR, df1: df1R, df2: df2R, p: pR, etaP: etaR, power: computeObservedPower(fR, df1R, df2R, alpha) }
  ];
}

/**
 * Design Matrix Builder supporting Intercept/No-Intercept, Effects/Reference coding,
 * up to 3-way factor interactions, and optional Factor x Covariate slope interactions.
 *
 * Importantly: when includeIntercept=false, factor 0 has k main indicator columns,
 * while its interaction basis uses (k-1) columns (effects-coded for SS/EMMeans, or
 * first k-1 indicators for SPSS reference Parameter Estimates) so the interaction
 * block always has exact full rank (k1-1)*(k2-1) without arbitrary QR column dropping.
 */
export function buildDesignMatrix({
  n,
  covVars,
  covData,
  factorsMeta,
  factorColData,
  includeIntercept = true,
  includeInteractions = true,
  coding = "effects",
  includeSlopeInteractions = false
}) {
  const X = Array.from({ length: n }, () => (includeIntercept ? [1] : []));
  const colNames = includeIntercept ? ["(Intercept)"] : [];
  const terms = [];

  if (includeIntercept) {
    terms.push({
      id: "intercept",
      name: "Intercept",
      type: "intercept",
      factorIndices: [],
      cols: [0]
    });
  }

  // 1. Covariates
  const covColMap = [];
  for (let c = 0; c < covVars.length; c++) {
    const colIdx = colNames.length;
    colNames.push(covVars[c]);
    for (let r = 0; r < n; r++) X[r].push(covData[c][r]);
    terms.push({
      id: `cov_${c}`,
      name: covVars[c],
      type: "covariate",
      factorIndices: [],
      covIndex: c,
      cols: [colIdx]
    });
    covColMap.push(colIdx);
  }

  // 2. Main effects (Fixed Factors) + (k-1) interaction basis vectors per factor
  const factorIntBasis = []; // per factor: array of { name, vec: Float64Array(n) }
  for (let f = 0; f < factorsMeta.length; f++) {
    const fInfo = factorsMeta[f];
    const k = fInfo.levels.length;
    const cols = [];
    const lastKey = fInfo.levels[k - 1].key;
    const fVals = factorColData[f];
    const fullIndicator = !includeIntercept && f === 0;
    const nMainCols = fullIndicator ? k : k - 1;

    for (let j = 0; j < nMainCols; j++) {
      const lvl = fInfo.levels[j];
      const colIdx = colNames.length;
      colNames.push(`${fInfo.name} [${lvl.label}]`);
      for (let r = 0; r < n; r++) {
        const valKey = fVals[r];
        if (valKey === lvl.key) {
          X[r].push(1);
        } else if (!fullIndicator && coding === "effects" && valKey === lastKey) {
          X[r].push(-1);
        } else {
          X[r].push(0);
        }
      }
      cols.push(colIdx);
    }

    // Build exact (k-1) interaction basis for this factor
    const intBasis = [];
    for (let j = 0; j < k - 1; j++) {
      const lvl = fInfo.levels[j];
      const vec = new Float64Array(n);
      for (let r = 0; r < n; r++) {
        const valKey = fVals[r];
        if (valKey === lvl.key) vec[r] = 1;
        else if (coding === "effects" && valKey === lastKey) vec[r] = -1;
        else vec[r] = 0;
      }
      intBasis.push({ name: `${fInfo.name} [${lvl.label}]`, vec });
    }
    factorIntBasis.push(intBasis);

    terms.push({
      id: `fac_${f}`,
      name: fInfo.name,
      type: "factor",
      factorIndices: [f],
      fullIndicator,
      cols
    });
  }

  // 3. Factor-by-Factor Interactions (up to 3-way)
  let truncatedInteractions = false;
  if (includeInteractions && factorsMeta.length >= 2) {
    const maxOrder = Math.min(factorsMeta.length, 3);
    if (factorsMeta.length > 3) truncatedInteractions = true;
    const fIdxAll = factorsMeta.map((_, idx) => idx);

    for (let order = 2; order <= maxOrder; order++) {
      const combos = combinations(fIdxAll, order);
      for (const combo of combos) {
        let tuples = factorIntBasis[combo[0]].map(b => [b]);
        for (let m = 1; m < combo.length; m++) {
          const next = [];
          const rhs = factorIntBasis[combo[m]];
          for (const prev of tuples) {
            for (const item of rhs) next.push([...prev, item]);
          }
          tuples = next;
        }

        const intCols = [];
        for (const tuple of tuples) {
          const colIdx = colNames.length;
          colNames.push(tuple.map(item => item.name).join(" * "));
          for (let r = 0; r < n; r++) {
            let v = 1;
            for (let t = 0; t < tuple.length; t++) v *= tuple[t].vec[r];
            X[r].push(v);
          }
          intCols.push(colIdx);
        }

        terms.push({
          id: `int_${combo.join("_")}`,
          name: combo.map(fi => factorsMeta[fi].name).join(" * "),
          type: "interaction",
          factorIndices: combo,
          cols: intCols
        });
      }
    }
  }

  // 4. Optional Factor x Covariate slope interactions
  const slopeTerms = [];
  if (includeSlopeInteractions && covVars.length > 0 && factorsMeta.length > 0) {
    for (let f = 0; f < factorsMeta.length; f++) {
      for (let c = 0; c < covVars.length; c++) {
        const fBasis = factorIntBasis[f];
        const cCol = covColMap[c];
        const cols = [];
        for (const item of fBasis) {
          const colIdx = colNames.length;
          colNames.push(`${item.name} * ${covVars[c]}`);
          for (let r = 0; r < n; r++) X[r].push(item.vec[r] * X[r][cCol]);
          cols.push(colIdx);
        }
        const st = {
          id: `slope_${f}_${c}`,
          name: `${factorsMeta[f].name} * ${covVars[c]}`,
          type: "slope_interaction",
          factorIndices: [f],
          covIndex: c,
          cols
        };
        terms.push(st);
        slopeTerms.push(st);
      }
    }
  }

  return { X, colNames, terms, slopeTerms, truncatedInteractions, includeIntercept };
}

/**
 * Computes Hypothesis SSCP (H) and df per term (including Intercept when active)
 * under Type I, Type II, or Type III SS. Operates on weighted Xw, Yw.
 */
export function computeTermHypotheses(Xw, Yw, terms, fullFit, ssType) {
  const pCols = Xw[0].length;
  const m = Yw[0].length;
  const results = [];

  for (let tIdx = 0; tIdx < terms.length; tIdx++) {
    const term = terms[tIdx];
    let H, dfTerm;

    if (ssType === "3") {
      const dropSet = new Set(term.cols);
      const keep = [];
      for (let c = 0; c < pCols; c++) {
        if (!dropSet.has(c)) keep.push(c);
      }
      const red = computeResidualSSCP(subColumns(Xw, keep), Yw);
      dfTerm = fullFit.rank - red.rank;
      H = Array.from({ length: m }, (_, a) =>
        Array.from({ length: m }, (_, b) => red.E[a][b] - fullFit.E[a][b])
      );
    } else if (ssType === "2") {
      if (term.type === "intercept") {
        // In Type II SS, factors contain Intercept, whereas covariates do NOT.
        // Therefore Intercept is adjusted for all covariates: R(Intercept | Covariates).
        const baseCols = [];
        for (let otherIdx = 0; otherIdx < terms.length; otherIdx++) {
          if (terms[otherIdx].type === "covariate") {
            for (const c of terms[otherIdx].cols) baseCols.push(c);
          }
        }
        const withCols = baseCols.concat(term.cols);
        const baseFit = baseCols.length > 0
          ? computeResidualSSCP(subColumns(Xw, baseCols), Yw)
          : computeZeroModelSSCP(Yw);
        const withFit = computeResidualSSCP(subColumns(Xw, withCols), Yw);
        dfTerm = withFit.rank - baseFit.rank;
        H = Array.from({ length: m }, (_, a) =>
          Array.from({ length: m }, (_, b) => baseFit.E[a][b] - withFit.E[a][b])
        );
      } else {
        const excludeSet = new Set(term.cols);
        if (term.factorIndices.length > 0) {
          for (let otherIdx = 0; otherIdx < terms.length; otherIdx++) {
            const other = terms[otherIdx];
            if (other.factorIndices.length > term.factorIndices.length) {
              const containsAll = term.factorIndices.every(fi => other.factorIndices.includes(fi));
              if (containsAll) {
                for (const c of other.cols) excludeSet.add(c);
              }
            }
          }
        }
        const baseCols = [];
        for (let c = 0; c < pCols; c++) {
          if (!excludeSet.has(c)) baseCols.push(c);
        }
        const withCols = baseCols.concat(term.cols);
        const baseFit = computeResidualSSCP(subColumns(Xw, baseCols), Yw);
        const withFit = computeResidualSSCP(subColumns(Xw, withCols), Yw);
        dfTerm = withFit.rank - baseFit.rank;
        H = Array.from({ length: m }, (_, a) =>
          Array.from({ length: m }, (_, b) => baseFit.E[a][b] - withFit.E[a][b])
        );
      }
    } else {
      // Type I (Sequential)
      const prevCols = [];
      for (let j = 0; j < tIdx; j++) {
        for (const c of terms[j].cols) prevCols.push(c);
      }
      const currCols = prevCols.concat(term.cols);
      const prevFit = computeResidualSSCP(subColumns(Xw, prevCols), Yw);
      const currFit = computeResidualSSCP(subColumns(Xw, currCols), Yw);
      dfTerm = currFit.rank - prevFit.rank;
      H = Array.from({ length: m }, (_, a) =>
        Array.from({ length: m }, (_, b) => prevFit.E[a][b] - currFit.E[a][b])
      );
    }

    for (let a = 0; a < m; a++) {
      if (H[a][a] < 0 && H[a][a] > -1e-9) H[a][a] = 0;
    }

    results.push({ term, H, df: Math.max(0, dfTerm) });
  }

  return results;
}

/**
 * Contrast vector x0 for Estimated Marginal Means (supports Intercept & No-Intercept,
 * Grand Mean, Main Effects, and Higher-Order Interaction Cells).
 */
export function buildEMMVector(factorsMeta, covMeans, terms, pCols, factorLevelAssignments, includeIntercept = true) {
  const x0 = new Array(pCols).fill(0);
  if (includeIntercept) x0[0] = 1;

  for (const t of terms) {
    if (t.type === "covariate") {
      x0[t.cols[0]] = covMeans[t.covIndex];
    }
  }

  // Always compute (k-1) effects codes for interaction block consistency
  const factorEffCodes = new Map();
  for (const t of terms) {
    if (t.type === "factor") {
      const fIdx = t.factorIndices[0];
      const fInfo = factorsMeta[fIdx];
      const k = fInfo.levels.length;
      const lastKey = fInfo.levels[k - 1].key;

      const effCodes = new Array(k - 1).fill(0);
      if (factorLevelAssignments.has(fIdx)) {
        const targetKey = factorLevelAssignments.get(fIdx);
        for (let j = 0; j < k - 1; j++) {
          if (fInfo.levels[j].key === targetKey) effCodes[j] = 1;
          else if (targetKey === lastKey) effCodes[j] = -1;
        }
      }
      factorEffCodes.set(fIdx, effCodes);

      if (t.fullIndicator) {
        if (factorLevelAssignments.has(fIdx)) {
          const targetKey = factorLevelAssignments.get(fIdx);
          for (let j = 0; j < k; j++) {
            x0[t.cols[j]] = fInfo.levels[j].key === targetKey ? 1 : 0;
          }
        } else {
          for (let j = 0; j < k; j++) x0[t.cols[j]] = 1 / k;
        }
      } else {
        for (let j = 0; j < k - 1; j++) x0[t.cols[j]] = effCodes[j];
      }
    }
  }

  // Interaction terms: nonzero only when ALL factors in the interaction are assigned
  for (const t of terms) {
    if (t.type === "interaction") {
      const allAssigned = t.factorIndices.every(fi => factorLevelAssignments.has(fi));
      if (!allAssigned) continue;
      let prod = factorEffCodes.get(t.factorIndices[0]).slice();
      for (let m = 1; m < t.factorIndices.length; m++) {
        const next = [];
        const rhs = factorEffCodes.get(t.factorIndices[m]);
        for (const a of prod) {
          for (const b of rhs) next.push(a * b);
        }
        prod = next;
      }
      for (let j = 0; j < t.cols.length; j++) x0[t.cols[j]] = prod[j];
    }
  }

  return x0;
}

/**
 * Heteroskedasticity-Consistent (HC0, HC1, HC2, HC3, HC4) Robust Standard Errors.
 */
export function computeRobustSE(fit, yIdx, hcMethod = "HC3") {
  const { n, p, rank, Xw, weightedResiduals, leverages, gInvXtX, isRedundant } = fit;
  const omega = new Float64Array(n);
  let leverageClamped = false;

  for (let i = 0; i < n; i++) {
    const e = weightedResiduals[i][yIdx];
    const e2 = e * e;
    const h = leverages[i];
    const oneMinusH = 1 - h;

    if (hcMethod === "HC0") {
      omega[i] = e2;
    } else if (hcMethod === "HC1") {
      omega[i] = (n / Math.max(1, n - rank)) * e2;
    } else if (hcMethod === "HC2") {
      if (oneMinusH <= 1e-10) {
        leverageClamped = true;
        omega[i] = 0;
      } else {
        omega[i] = e2 / oneMinusH;
      }
    } else if (hcMethod === "HC4") {
      if (oneMinusH <= 1e-10) {
        leverageClamped = true;
        omega[i] = 0;
      } else {
        const delta = Math.min(4, (n * h) / Math.max(1, rank));
        omega[i] = e2 / Math.pow(oneMinusH, delta);
      }
    } else {
      if (oneMinusH <= 1e-10) {
        leverageClamped = true;
        omega[i] = 0;
      } else {
        omega[i] = e2 / (oneMinusH * oneMinusH);
      }
    }
  }

  const meat = Array.from({ length: p }, () => new Float64Array(p));
  for (let r = 0; r < n; r++) {
    const w = omega[r];
    if (w === 0) continue;
    const xr = Xw[r];
    for (let i = 0; i < p; i++) {
      if (isRedundant[i] || xr[i] === 0) continue;
      const wxi = w * xr[i];
      for (let j = i; j < p; j++) {
        if (isRedundant[j] || xr[j] === 0) continue;
        meat[i][j] += wxi * xr[j];
      }
    }
  }
  for (let i = 0; i < p; i++) {
    for (let j = 0; j < i; j++) meat[i][j] = meat[j][i];
  }

  const seArr = new Array(p).fill(null);
  for (let c = 0; c < p; c++) {
    if (isRedundant[c]) continue;
    let varC = 0;
    for (let j = 0; j < p; j++) {
      if (isRedundant[j]) continue;
      let tmpJ = 0;
      for (let i = 0; i < p; i++) {
        if (isRedundant[i]) continue;
        tmpJ += gInvXtX[c][i] * meat[i][j];
      }
      varC += tmpJ * gInvXtX[j][c];
    }
    seArr[c] = Math.sqrt(Math.max(0, varC));
  }

  return { seArr, leverageClamped };
}
