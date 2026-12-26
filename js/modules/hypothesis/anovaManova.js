/**
 * js/modules/hypothesis/anovaManova.js
 * General Linear Model: ANOVA, MANOVA, ANCOVA, MANCOVA
 * Pure Vanilla JS (js-sync) aligned with SPSS GLM & JASP ANOVA/MANOVA standards.
 */

import {
  transpose,
  matMul,
  matVecMul,
  trace
} from "../../core/math/linalg.js";

import {
  logGamma,
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

// ============================================================================
// SECTION 1: NUMERICAL & STATISTICAL HELPERS
// ============================================================================

const EPS = 1e-12;

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function mean(arr) {
  if (!arr.length) return NaN;
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

function median(arr) {
  if (!arr.length) return NaN;
  const s = arr.slice().sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function sampleVariance(arr) {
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

function sampleSD(arr) {
  return Math.sqrt(Math.max(0, sampleVariance(arr)));
}

function sortUniqueValues(rawValues) {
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
 * Column-pivoted Householder / Modified Gram-Schmidt QR decomposition
 * Handles rank-deficient design matrices (empty cells / collinearity) cleanly.
 */
function qrRankRevealing(X, tol = 1e-10) {
  const n = X.length;
  const p = X[0].length;

  // Store columns as Float64Arrays for speed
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
    // Pivot: select column with largest remaining norm^2
    let best = k;
    let bestSq = colNormSq[k];
    for (let j = k + 1; j < p; j++) {
      if (colNormSq[j] > bestSq) {
        bestSq = colNormSq[j];
        best = j;
      }
    }

    if (bestSq <= thresh) {
      break;
    }

    // Swap columns k and best
    if (best !== k) {
      const tmpCol = cols[k]; cols[k] = cols[best]; cols[best] = tmpCol;
      const tmpSq = colNormSq[k]; colNormSq[k] = colNormSq[best]; colNormSq[best] = tmpSq;
      const tmpP = perm[k]; perm[k] = perm[best]; perm[best] = tmpP;
      for (let i = 0; i < rank; i++) {
        const tmpR = R[i][k]; R[i][k] = R[i][best]; R[i][best] = tmpR;
      }
    }

    // Re-orthogonalize against previous Qcols (double MGS for high precision)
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

    // Update remaining columns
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

/**
 * Multi-response OLS & Residual SSCP via QR decomposition.
 * Ymat is n x m (m dependent variables).
 */
function fitMultivariateQR(X, Ymat) {
  const n = X.length;
  const p = X[0].length;
  const m = Ymat[0].length;
  const qr = qrRankRevealing(X);
  const { rank, Qcols, R, perm } = qr;

  // QtY: rank x m
  const QtY = Array.from({ length: rank }, () => new Float64Array(m));
  for (let i = 0; i < rank; i++) {
    const qi = Qcols[i];
    for (let c = 0; c < m; c++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += qi[r] * Ymat[r][c];
      QtY[i][c] = s;
    }
  }

  // Fitted = Q * QtY, Residuals = Y - Fitted
  const fitted = Array.from({ length: n }, () => new Float64Array(m));
  const residuals = Array.from({ length: n }, () => new Float64Array(m));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < m; c++) {
      let f = 0;
      for (let i = 0; i < rank; i++) f += Qcols[i][r] * QtY[i][c];
      fitted[r][c] = f;
      residuals[r][c] = Ymat[r][c] - f;
    }
  }

  // E = Residuals^T * Residuals (m x m)
  const E = Array.from({ length: m }, () => new Array(m).fill(0));
  for (let a = 0; a < m; a++) {
    for (let b = a; b < m; b++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += residuals[r][a] * residuals[r][b];
      E[a][b] = s;
      E[b][a] = s;
    }
  }

  // Solve R11 * B_perm = QtY (basic solution: redundant params = 0)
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
    for (let i = 0; i < rank; i++) {
      B[perm[i]][c] = bp[i];
    }
  }

  // Generalized inverse (X^T X)^+ on the independent basis: R11^-1 * R11^-T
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
    E,
    gInvXtX
  };
}

/**
 * Residual SSCP E only (fast path for Type I / II / III H-matrix extraction)
 */
function computeResidualSSCP(X, Ymat) {
  const n = X.length;
  const m = Ymat[0].length;
  const qr = qrRankRevealing(X);
  const { rank, Qcols } = qr;

  const QtY = Array.from({ length: rank }, () => new Float64Array(m));
  for (let i = 0; i < rank; i++) {
    const qi = Qcols[i];
    for (let c = 0; c < m; c++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += qi[r] * Ymat[r][c];
      QtY[i][c] = s;
    }
  }

  const res = Array.from({ length: n }, () => new Float64Array(m));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < m; c++) {
      let f = 0;
      for (let i = 0; i < rank; i++) f += Qcols[i][r] * QtY[i][c];
      res[r][c] = Ymat[r][c] - f;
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

function subColumns(X, keepIndices) {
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

/**
 * Lower-triangular Cholesky decomposition A = L * L^T (returns null if not SPD)
 */
function choleskyDecomp(A) {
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

function invertLowerTriangular(L) {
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

function logDetSPD(A) {
  const L = choleskyDecomp(A);
  if (!L) return null;
  let s = 0;
  for (let i = 0; i < L.length; i++) s += Math.log(L[i][i]);
  return 2 * s;
}

/**
 * Symmetric Jacobi eigenvalues (returns descending array of eigenvalues)
 */
function symmetricEigenvalues(Ain) {
  const n = Ain.length;
  if (n === 1) return [Ain[0][0]];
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

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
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
        const arp = A[r][p];
        const arq = A[r][q];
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
 * Exact MANOVA multivariate test statistics (Pillai, Wilks, Hotelling, Roy)
 * Matches SPSS GLM Multivariate & JASP MANOVA F-approximations.
 */
function computeMultivariateTests(H, E, dfH, dfE) {
  const p = E.length;
  if (dfH <= 0 || dfE <= 0) return null;

  const L = choleskyDecomp(E);
  if (!L) return null;
  const Linv = invertLowerTriangular(L);
  const M = matMul(matMul(Linv, H), transpose(Linv));
  // Symmetrize numerically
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

  // 1. Pillai's Trace
  let pillai = 0;
  for (let i = 0; i < p; i++) pillai += lambdas[i] / (1 + lambdas[i]);
  const df1P = s * (2 * m + s + 1);
  const df2P = s * (2 * nMat + s + 1);
  const fP = (df2P > 0 && df1P > 0 && (s - pillai) > EPS)
    ? ((2 * nMat + s + 1) / (2 * m + s + 1)) * (pillai / (s - pillai))
    : NaN;
  const pP = Number.isFinite(fP) ? fPValue(fP, df1P, df2P) : NaN;
  const etaP = pillai / s;

  // 2. Wilks' Lambda (Rao's F-approximation)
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

  // 3. Hotelling's Trace (SPSS Pillai-Samson F-approximation)
  let hotelling = 0;
  for (let i = 0; i < p; i++) hotelling += lambdas[i];
  const df1H = pq;
  let df2H, fH;
  if (s === 1) {
    df2H = dfE - p + 1;
    fH = df2H > 0 ? (df2H / df1H) * hotelling : NaN;
  } else {
    df2H = 2 * (s * nMat + 1);
    fH = (df2H > 0 && df1H > 0)
      ? (df2H * hotelling) / (s * s * (2 * m + s + 1))
      : NaN;
  }
  const pH = Number.isFinite(fH) ? fPValue(fH, df1H, df2H) : NaN;
  const etaH = (hotelling / s) / (1 + hotelling / s);

  // 4. Roy's Largest Root (Upper bound on F)
  const roy = lambdas[0];
  const rMax = Math.max(p, dfH);
  const df1R = rMax;
  const df2R = dfE - rMax + dfH;
  const fR = (df2R > 0 && df1R > 0) ? roy * (df2R / df1R) : NaN;
  const pR = Number.isFinite(fR) ? fPValue(fR, df1R, df2R) : NaN;
  const etaR = roy / (1 + roy);

  return [
    { stat: "Pillai's Trace", value: pillai, f: fP, df1: df1P, df2: df2P, p: pP, etaP },
    { stat: "Wilks' Lambda", value: wilks, f: fW, df1: df1W, df2: df2W, p: pW, etaP: etaW },
    { stat: "Hotelling's Trace", value: hotelling, f: fH, df1: df1H, df2: df2H, p: pH, etaP: etaH },
    { stat: "Roy's Largest Root", value: roy, f: fR, df1: df1R, df2: df2R, p: pR, etaP: etaR }
  ];
}

// ============================================================================
// SECTION 2: EXACT STUDENTIZED RANGE CDF (TUKEY HSD & GAMES-HOWELL)
// ============================================================================

// 24-point Gauss-Legendre nodes & weights on [-1, 1]
const GL24_X = [
  -0.9951872199970213, -0.9747285559713095, -0.9382745520027328, -0.8864155270044010,
  -0.8200019859739029, -0.7401241915785544, -0.6480936519369755, -0.5454214713888396,
  -0.4337935076260451, -0.3150426796961634, -0.1911188674736163, -0.0640568928626056,
   0.0640568928626056,  0.1911188674736163,  0.3150426796961634,  0.4337935076260451,
   0.5454214713888396,  0.6480936519369755,  0.7401241915785544,  0.8200019859739029,
   0.8864155270044010,  0.9382745520027328,  0.9747285559713095,  0.9951872199970213
];
const GL24_W = [
   0.0123412297999872,  0.0285313886289337,  0.0442774388174198,  0.0592985849154368,
   0.0733464814110803,  0.0861901615319533,  0.0976186521041139,  0.1074442701159656,
   0.1155056680537256,  0.1216704729278034,  0.1258374563468283,  0.1279381953467522,
   0.1279381953467522,  0.1258374563468283,  0.1216704729278034,  0.1155056680537256,
   0.1074442701159656,  0.0976186521041139,  0.0861901615319533,  0.0733464814110803,
   0.0592985849154368,  0.0442774388174198,  0.0285313886289337,  0.0123412297999872
];

const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);

function studentizedRangeInfCDF(q, k) {
  if (q <= 0) return 0;
  // Integrate k * phi(z) * [Phi(z) - Phi(z - q)]^(k-1) over z in [-7, 7 + q]
  // Split into 2 intervals around z = q/2 for high accuracy even when q is large
  const lo = Math.min(-7, q / 2 - 7);
  const hi = Math.max(7, q + 7);
  const mid = 0.5 * q;
  const intervals = [[lo, mid], [mid, hi]];
  let total = 0;

  for (let seg = 0; seg < intervals.length; seg++) {
    const a = intervals[seg][0];
    const b = intervals[seg][1];
    const half = 0.5 * (b - a);
    const center = 0.5 * (a + b);
    let sum = 0;
    for (let i = 0; i < 24; i++) {
      const z = center + half * GL24_X[i];
      const phi = INV_SQRT_2PI * Math.exp(-0.5 * z * z);
      const diff = Math.max(0, normalCDF(z) - normalCDF(z - q));
      if (diff > 0) {
        sum += GL24_W[i] * phi * Math.pow(diff, k - 1);
      }
    }
    total += half * sum;
  }
  return Math.min(1, Math.max(0, k * total));
}

/**
 * Exact upper-tail p-value P(Q >= q | k, df) for Tukey HSD & Games-Howell
 */
function studentizedRangePValue(q, k, df) {
  if (!Number.isFinite(q) || q <= 0) return 1;
  if (k <= 2) {
    return studentTPValueTwoTailed(q / Math.SQRT2, df);
  }
  if (!Number.isFinite(df) || df > 5000) {
    return Math.min(1, Math.max(0, 1 - studentizedRangeInfCDF(q, k)));
  }

  const halfDf = 0.5 * df;
  const logConst = Math.LN2 + halfDf * Math.log(halfDf) - logGamma(halfDf);
  const sigmaS = 1 / Math.sqrt(2 * df);
  const modeS = Math.sqrt(Math.max(1e-6, (df - 1) / df));

  let intervals;
  if (df <= 5) {
    intervals = [[1e-5, 1.2], [1.2, 3.0], [3.0, 6.5]];
  } else {
    const sLo = Math.max(1e-5, modeS - 7 * sigmaS);
    const sHi = modeS + 8 * sigmaS;
    intervals = [[sLo, modeS], [modeS, sHi]];
  }

  let cdf = 0;
  for (let seg = 0; seg < intervals.length; seg++) {
    const a = intervals[seg][0];
    const b = intervals[seg][1];
    if (b <= a) continue;
    const half = 0.5 * (b - a);
    const center = 0.5 * (a + b);
    let sum = 0;
    for (let i = 0; i < 24; i++) {
      const s = center + half * GL24_X[i];
      const logPdf = logConst + (df - 1) * Math.log(s) - halfDf * s * s;
      if (logPdf > -700) {
        const pdf = Math.exp(logPdf);
        sum += GL24_W[i] * pdf * studentizedRangeInfCDF(q * s, k);
      }
    }
    cdf += half * sum;
  }

  return Math.min(1, Math.max(0, 1 - cdf));
}

// ============================================================================
// SECTION 3: SHAPIRO-WILK TEST (ROYSTON AS R94)
// ============================================================================

function polyEval(coeffs, x) {
  let res = 0;
  for (let i = coeffs.length - 1; i >= 0; i--) {
    res = res * x + coeffs[i];
  }
  return res;
}

function shapiroWilkTest(data) {
  const n = data.length;
  if (n < 3 || n > 5000) return { W: NaN, p: NaN };
  const x = data.slice().sort((a, b) => a - b);
  const range = x[n - 1] - x[0];
  if (range < 1e-15) return { W: 1, p: 1 };

  const xMean = mean(x);
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - xMean;
    ss += d * d;
  }

  const m = new Float64Array(n);
  let mSqSum = 0;
  for (let i = 0; i < n; i++) {
    const val = normalQuantile((i + 1 - 0.375) / (n + 0.25));
    m[i] = val;
    mSqSum += val * val;
  }

  const a = new Float64Array(n);
  if (n === 3) {
    const sq = Math.SQRT1_2;
    a[0] = -sq;
    a[2] = sq;
  } else {
    const u = 1 / Math.sqrt(n);
    const c1 = [0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056];
    const c2 = [0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633];

    const an = m[n - 1] / Math.sqrt(mSqSum) + polyEval(c1, u);
    a[n - 1] = an;
    a[0] = -an;

    let phi, startIdx;
    if (n <= 5) {
      phi = (mSqSum - 2 * m[n - 1] * m[n - 1]) / (1 - 2 * an * an);
      startIdx = 1;
    } else {
      const an1 = m[n - 2] / Math.sqrt(mSqSum) + polyEval(c2, u);
      a[n - 2] = an1;
      a[1] = -an1;
      phi = (mSqSum - 2 * m[n - 1] * m[n - 1] - 2 * m[n - 2] * m[n - 2]) /
            (1 - 2 * an * an - 2 * an1 * an1);
      startIdx = 2;
    }
    const sqrtPhi = Math.sqrt(Math.max(1e-15, phi));
    for (let i = startIdx; i < n - startIdx; i++) {
      a[i] = m[i] / sqrtPhi;
    }
  }

  let num = 0;
  for (let i = 0; i < n; i++) num += a[i] * x[i];
  const W = Math.min(1, Math.max(0, (num * num) / ss));

  let p;
  if (n === 3) {
    const pVal = (6 / Math.PI) * (Math.asin(Math.sqrt(W)) - Math.asin(Math.sqrt(0.75)));
    p = Math.min(1, Math.max(0, pVal));
  } else if (n <= 11) {
    const gamma = polyEval([-2.273, 0.459], n);
    const mu = polyEval([0.5440, -0.39978, 0.025054, -0.0006714], n);
    const sigma = Math.exp(polyEval([1.3822, -0.77857, 0.062767, -0.0020322], n));
    const y = -Math.log(Math.max(1e-15, gamma - Math.log(Math.max(1e-15, 1 - W))));
    const z = (y - mu) / sigma;
    p = 1 - normalCDF(z);
  } else {
    const lnN = Math.log(n);
    const mu = polyEval([-1.5861, -0.31082, -0.083751, 0.0038915], lnN);
    const sigma = Math.exp(polyEval([-0.4803, -0.082676, 0.0030302], lnN));
    const y = Math.log(Math.max(1e-15, 1 - W));
    const z = (y - mu) / sigma;
    p = 1 - normalCDF(z);
  }
  return { W, p: Math.min(1, Math.max(0, p)) };
}

// ============================================================================
// SECTION 4: BOX'S M TEST, LEVENE'S TEST, BARTLETT'S SPHERICITY, ROBUST & KW
// ============================================================================

function computeLeveneForResiduals(values, cellKeys) {
  const n = values.length;
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const k = cellKeys[i];
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(values[i]);
  }
  const kGroups = groups.size;
  if (kGroups < 2 || n <= kGroups) return null;

  function runOneWayOnDeviations(useMedian) {
    const devGroups = [];
    let grandSum = 0;
    for (const arr of groups.values()) {
      const center = useMedian ? median(arr) : mean(arr);
      const devs = arr.map(v => Math.abs(v - center));
      for (let i = 0; i < devs.length; i++) grandSum += devs[i];
      devGroups.push(devs);
    }
    const grandMean = grandSum / n;
    let ssBetween = 0;
    let ssWithin = 0;
    for (const devs of devGroups) {
      const m = mean(devs);
      ssBetween += devs.length * Math.pow(m - grandMean, 2);
      for (let i = 0; i < devs.length; i++) ssWithin += Math.pow(devs[i] - m, 2);
    }
    const df1 = kGroups - 1;
    const df2 = n - kGroups;
    const msB = ssBetween / df1;
    const msW = ssWithin / df2;
    const F = msW > EPS ? msB / msW : 0;
    const p = fPValue(F, df1, df2);
    return { F, df1, df2, p };
  }

  return {
    basedOnMean: runOneWayOnDeviations(false),
    basedOnMedian: runOneWayOnDeviations(true)
  };
}

function computeBoxMTest(Ymat, cellKeys) {
  const n = Ymat.length;
  const p = Ymat[0].length;
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const k = cellKeys[i];
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(Ymat[i]);
  }

  const validGroups = [];
  for (const rows of groups.values()) {
    if (rows.length > p) {
      validGroups.push(rows);
    }
  }
  if (validGroups.length < 2) {
    return {
      ok: false,
      reason: "Box's Test of Equality of Covariance Matrices is not computed because fewer than two cells have sample size exceeding the number of dependent variables."
    };
  }

  const Sp = Array.from({ length: p }, () => new Array(p).fill(0));
  let nuTotal = 0;
  let sumNuLogDet = 0;
  let sumInvNu = 0;
  let sumInvNu2 = 0;
  let kValid = 0;

  for (const rows of validGroups) {
    const ng = rows.length;
    const nu = ng - 1;
    const means = new Array(p).fill(0);
    for (let r = 0; r < ng; r++) {
      for (let j = 0; j < p; j++) means[j] += rows[r][j];
    }
    for (let j = 0; j < p; j++) means[j] /= ng;

    const Sg = Array.from({ length: p }, () => new Array(p).fill(0));
    for (let r = 0; r < ng; r++) {
      for (let a = 0; a < p; a++) {
        const da = rows[r][a] - means[a];
        for (let b = a; b < p; b++) {
          const db = rows[r][b] - means[b];
          Sg[a][b] += da * db;
        }
      }
    }
    for (let a = 0; a < p; a++) {
      for (let b = a; b < p; b++) {
        Sg[a][b] /= nu;
        Sg[b][a] = Sg[a][b];
      }
    }

    const ld = logDetSPD(Sg);
    if (ld === null) continue;

    kValid++;
    nuTotal += nu;
    sumNuLogDet += nu * ld;
    sumInvNu += 1 / nu;
    sumInvNu2 += 1 / (nu * nu);
    for (let a = 0; a < p; a++) {
      for (let b = 0; b < p; b++) Sp[a][b] += nu * Sg[a][b];
    }
  }

  if (kValid < 2) {
    return {
      ok: false,
      reason: "Box's Test of Equality of Covariance Matrices is not computed because fewer than two nonsingular cell covariance matrices exist."
    };
  }

  for (let a = 0; a < p; a++) {
    for (let b = 0; b < p; b++) Sp[a][b] /= nuTotal;
  }
  const logDetSp = logDetSPD(Sp);
  if (logDetSp === null) {
    return {
      ok: false,
      reason: "Box's Test of Equality of Covariance Matrices is not computed because the pooled covariance matrix is singular."
    };
  }

  const M = Math.max(0, nuTotal * logDetSp - sumNuLogDet);
  const c1 = (sumInvNu - 1 / nuTotal) * (2 * p * p + 3 * p - 1) / (6 * (p + 1) * (kValid - 1));
  const c2 = (sumInvNu2 - 1 / (nuTotal * nuTotal)) * (p - 1) * (p + 2) / (6 * (kValid - 1));
  const df1 = (p * (p + 1) * (kValid - 1)) / 2;

  let df2, F;
  if (c2 - c1 * c1 > 0) {
    df2 = (df1 + 2) / (c2 - c1 * c1);
    const b = df1 / (1 - c1 - df1 / df2);
    F = M / b;
  } else {
    df2 = (df1 + 2) / Math.max(1e-12, c1 * c1 - c2);
    const b = df2 / (1 - c1 + 2 / df2);
    F = (df2 * M) / (df1 * Math.max(1e-12, b - M));
  }
  const pVal = Number.isFinite(F) && F >= 0 ? fPValue(F, df1, df2) : NaN;

  return { ok: true, M, F, df1, df2, p: pVal };
}

function computeBartlettSphericity(E, dfE) {
  const p = E.length;
  if (p < 2 || dfE <= 0) return null;
  const R = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let i = 0; i < p; i++) {
    for (let j = 0; j < p; j++) {
      const denom = Math.sqrt(Math.max(EPS, E[i][i] * E[j][j]));
      R[i][j] = i === j ? 1 : E[i][j] / denom;
    }
  }
  const logDetR = logDetSPD(R);
  if (logDetR === null) return { R, chi2: NaN, df: (p * (p - 1)) / 2, p: NaN };
  const df = (p * (p - 1)) / 2;
  const chi2 = Math.max(0, -(dfE - (2 * p + 5) / 6) * logDetR);
  const pVal = chiSquarePValue(chi2, df);
  return { R, chi2, df, p: pVal };
}

function computeWelchAnova(groupsArr) {
  const k = groupsArr.length;
  if (k < 2) return null;
  const stats = groupsArr.map(g => ({ n: g.length, m: mean(g), v: sampleVariance(g) }));
  if (stats.some(s => s.n < 2 || s.v <= EPS)) return null;

  let W = 0;
  let wmSum = 0;
  for (const s of stats) {
    const w = s.n / s.v;
    s.w = w;
    W += w;
    wmSum += w * s.m;
  }
  const yBarW = wmSum / W;
  let num = 0;
  let lamSum = 0;
  for (const s of stats) {
    num += s.w * Math.pow(s.m - yBarW, 2);
    lamSum += Math.pow(1 - s.w / W, 2) / (s.n - 1);
  }
  const df1 = k - 1;
  const df2 = (k * k - 1) / (3 * lamSum);
  const F = (num / df1) / (1 + (2 * (k - 2) / (k * k - 1)) * lamSum);
  const p = fPValue(F, df1, df2);
  return { F, df1, df2, p };
}

function computeBrownForsytheAnova(groupsArr) {
  const k = groupsArr.length;
  if (k < 2) return null;
  const stats = groupsArr.map(g => ({ n: g.length, m: mean(g), v: sampleVariance(g) }));
  if (stats.some(s => s.n < 2)) return null;

  const N = stats.reduce((acc, s) => acc + s.n, 0);
  const grandMean = stats.reduce((acc, s) => acc + s.n * s.m, 0) / N;

  let num = 0;
  let denom = 0;
  for (const s of stats) {
    num += s.n * Math.pow(s.m - grandMean, 2);
    s.term = (1 - s.n / N) * s.v;
    denom += s.term;
  }
  if (denom <= EPS) return null;

  let df2Denom = 0;
  for (const s of stats) {
    const c = s.term / denom;
    df2Denom += (c * c) / (s.n - 1);
  }
  const df1 = k - 1;
  const df2 = 1 / df2Denom;
  const F = num / denom;
  const p = fPValue(F, df1, df2);
  return { F, df1, df2, p };
}

function computeKruskalWallis(values, groupKeys) {
  const n = values.length;
  const indexed = values.map((v, i) => ({ v, g: groupKeys[i] }));
  indexed.sort((a, b) => a.v - b.v);

  const ranks = new Float64Array(n);
  let tieCorrectionSum = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && indexed[j + 1].v === indexed[i].v) j++;
    const avgRank = 0.5 * (i + j) + 1;
    const t = j - i + 1;
    if (t > 1) tieCorrectionSum += t * t * t - t;
    for (let idx = i; idx <= j; idx++) ranks[idx] = avgRank;
    i = j + 1;
  }

  const gMap = new Map();
  for (let idx = 0; idx < n; idx++) {
    const g = indexed[idx].g;
    if (!gMap.has(g)) gMap.set(g, { n: 0, rankSum: 0 });
    const entry = gMap.get(g);
    entry.n++;
    entry.rankSum += ranks[idx];
  }
  const k = gMap.size;
  if (k < 2) return null;

  let sumR2N = 0;
  for (const entry of gMap.values()) {
    sumR2N += (entry.rankSum * entry.rankSum) / entry.n;
  }
  const Hraw = (12 / (n * (n + 1))) * sumR2N - 3 * (n + 1);
  const tieDenom = 1 - tieCorrectionSum / (n * n * n - n);
  const H = tieDenom > EPS ? Hraw / tieDenom : Hraw;
  const df = k - 1;
  const p = chiSquarePValue(Math.max(0, H), df);
  const epsSq = Math.max(0, H / ((n * n - 1) / (n + 1)));
  return { H, df, p, epsSq };
}

// ============================================================================
// SECTION 5: DESIGN MATRIX BUILDER (EFFECTS & REFERENCE CODING)
// ============================================================================

/**
 * Builds design matrix with Effects Coding (1, 0, -1) for exact Type III / II / I SS.
 * Also supports Reference Coding (dummy, last level = 0) for SPSS-style Parameter Estimates.
 */
function buildDesignMatrix({
  n,
  covVars,
  covData,
  factorsMeta,
  factorColData,
  includeInteractions,
  coding = "effects", // "effects" | "reference"
  includeSlopeInteractions = false
}) {
  const X = Array.from({ length: n }, () => [1]);
  const colNames = ["(Intercept)"];
  const terms = []; // { id, name, type, factorIndices, cols: [indices] }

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

  // 2. Main effects (Fixed Factors)
  const factorTermCols = [];
  for (let f = 0; f < factorsMeta.length; f++) {
    const fInfo = factorsMeta[f];
    const k = fInfo.levels.length;
    const cols = [];
    const lastKey = fInfo.levels[k - 1].key;
    const fVals = factorColData[f];

    for (let j = 0; j < k - 1; j++) {
      const lvl = fInfo.levels[j];
      const colIdx = colNames.length;
      colNames.push(`${fInfo.name} [${lvl.label}]`);
      for (let r = 0; r < n; r++) {
        const valKey = fVals[r];
        if (valKey === lvl.key) {
          X[r].push(1);
        } else if (coding === "effects" && valKey === lastKey) {
          X[r].push(-1);
        } else {
          X[r].push(0);
        }
      }
      cols.push(colIdx);
    }

    factorTermCols.push(cols);
    terms.push({
      id: `fac_${f}`,
      name: fInfo.name,
      type: "factor",
      factorIndices: [f],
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
        // Cartesian product of factor column indices
        let prodCols = factorTermCols[combo[0]].map(c => [c]);
        for (let m = 1; m < combo.length; m++) {
          const next = [];
          const targetCols = factorTermCols[combo[m]];
          for (const prev of prodCols) {
            for (const tc of targetCols) next.push([...prev, tc]);
          }
          prodCols = next;
        }

        const intCols = [];
        for (const tuple of prodCols) {
          const colIdx = colNames.length;
          colNames.push(tuple.map(ci => colNames[ci]).join(" * "));
          for (let r = 0; r < n; r++) {
            let v = 1;
            for (let t = 0; t < tuple.length; t++) v *= X[r][tuple[t]];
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

  // 4. Optional Factor x Covariate slope interactions (for ANCOVA Homogeneity of Regression Slopes)
  const slopeTerms = [];
  if (includeSlopeInteractions && covVars.length > 0 && factorsMeta.length > 0) {
    for (let f = 0; f < factorsMeta.length; f++) {
      for (let c = 0; c < covVars.length; c++) {
        const fCols = factorTermCols[f];
        const cCol = covColMap[c];
        const cols = [];
        for (const fc of fCols) {
          const colIdx = colNames.length;
          colNames.push(`${colNames[fc]} * ${covVars[c]}`);
          for (let r = 0; r < n; r++) {
            X[r].push(X[r][fc] * X[r][cCol]);
          }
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

  return { X, colNames, terms, slopeTerms, truncatedInteractions };
}

/**
 * Computes H-matrix (p x p) and df for each term under Type I, Type II, or Type III SS.
 */
function computeTermHypotheses(X, Ymat, terms, fullFit, ssType) {
  const pCols = X[0].length;
  const m = Ymat[0].length;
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
      const red = computeResidualSSCP(subColumns(X, keep), Ymat);
      dfTerm = fullFit.rank - red.rank;
      H = Array.from({ length: m }, (_, a) =>
        Array.from({ length: m }, (_, b) => red.E[a][b] - fullFit.E[a][b])
      );
    } else if (ssType === "2") {
      // Type II: exclude term AND all higher-order interactions containing all factors of term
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
      const baseFit = computeResidualSSCP(subColumns(X, baseCols), Ymat);
      const withFit = computeResidualSSCP(subColumns(X, withCols), Ymat);
      dfTerm = withFit.rank - baseFit.rank;
      H = Array.from({ length: m }, (_, a) =>
        Array.from({ length: m }, (_, b) => baseFit.E[a][b] - withFit.E[a][b])
      );
    } else {
      // Type I (Sequential)
      const prevCols = [0];
      for (let j = 0; j < tIdx; j++) {
        for (const c of terms[j].cols) prevCols.push(c);
      }
      const currCols = prevCols.concat(term.cols);
      const prevFit = computeResidualSSCP(subColumns(X, prevCols), Ymat);
      const currFit = computeResidualSSCP(subColumns(X, currCols), Ymat);
      dfTerm = currFit.rank - prevFit.rank;
      H = Array.from({ length: m }, (_, a) =>
        Array.from({ length: m }, (_, b) => prevFit.E[a][b] - currFit.E[a][b])
      );
    }

    // Ensure tiny negative numerical noise on diagonals is clamped to 0
    for (let a = 0; a < m; a++) {
      if (H[a][a] < 0 && H[a][a] > -1e-9) H[a][a] = 0;
    }

    results.push({ term, H, df: Math.max(0, dfTerm) });
  }

  return results;
}

/**
 * Build contrast vector x0 for Estimated Marginal Means under Effects Coding.
 * factorLevelAssignments: Map<factorIdx, levelKey>
 */
function buildEMMVector(factorsMeta, covMeans, terms, pCols, factorLevelAssignments) {
  const x0 = new Array(pCols).fill(0);
  x0[0] = 1; // Intercept

  // Covariates evaluated at their grand means
  for (const t of terms) {
    if (t.type === "covariate") {
      x0[t.cols[0]] = covMeans[t.covIndex];
    }
  }

  // Main effects: assigned factor gets effects code; unassigned factors average to 0
  const factorCodes = new Map();
  for (const t of terms) {
    if (t.type === "factor") {
      const fIdx = t.factorIndices[0];
      const fInfo = factorsMeta[fIdx];
      const k = fInfo.levels.length;
      const codes = new Array(k - 1).fill(0);
      if (factorLevelAssignments.has(fIdx)) {
        const targetKey = factorLevelAssignments.get(fIdx);
        const lastKey = fInfo.levels[k - 1].key;
        for (let j = 0; j < k - 1; j++) {
          if (fInfo.levels[j].key === targetKey) codes[j] = 1;
          else if (targetKey === lastKey) codes[j] = -1;
        }
      }
      factorCodes.set(fIdx, codes);
      for (let j = 0; j < t.cols.length; j++) {
        x0[t.cols[j]] = codes[j];
      }
    }
  }

  // Interactions: nonzero only if ALL factors in the interaction are assigned
  for (const t of terms) {
    if (t.type === "interaction") {
      const allAssigned = t.factorIndices.every(fi => factorLevelAssignments.has(fi));
      if (!allAssigned) continue;
      let prod = factorCodes.get(t.factorIndices[0]).slice();
      for (let m = 1; m < t.factorIndices.length; m++) {
        const next = [];
        const rhs = factorCodes.get(t.factorIndices[m]);
        for (const a of prod) {
          for (const b of rhs) next.push(a * b);
        }
        prod = next;
      }
      for (let j = 0; j < t.cols.length; j++) {
        x0[t.cols[j]] = prod[j];
      }
    }
  }

  return x0;
}

// ============================================================================
// SECTION 6: SVG CHART GENERATORS
// ============================================================================

function niceTicks(minVal, maxVal, targetCount = 5) {
  let lo = minVal;
  let hi = maxVal;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  if (Math.abs(hi - lo) < 1e-12) {
    lo -= 1;
    hi += 1;
  }
  const range = hi - lo;
  const roughStep = range / Math.max(2, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let step;
  if (norm <= 1.5) step = 1 * mag;
  else if (norm <= 3) step = 2 * mag;
  else if (norm <= 7) step = 5 * mag;
  else step = 10 * mag;

  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 0.5; v += step) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(10)));
  }
  return ticks;
}

function buildProfilePlotSVG({ yLabel, factor1, factor2, seriesData, ciLabel }) {
  const W = 600;
  const H = 320;
  const hasLegend = Boolean(factor2);
  const padL = 64;
  const padR = hasLegend ? 130 : 28;
  const padT = 26;
  const padB = 56;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const palette = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#be185d"];

  let minY = Infinity;
  let maxY = -Infinity;
  for (const s of seriesData) {
    for (const pt of s.points) {
      if (pt.mean !== null) {
        const lo = pt.ciLo !== null ? pt.ciLo : pt.mean;
        const hi = pt.ciHi !== null ? pt.ciHi : pt.mean;
        if (lo < minY) minY = lo;
        if (hi > maxY) maxY = hi;
      }
    }
  }
  const yTicks = niceTicks(minY, maxY, 5);
  const yMin = yTicks[0];
  const yMax = yTicks[yTicks.length - 1];
  const ySpan = yMax - yMin || 1;
  const mapY = v => padT + plotH - ((v - yMin) / ySpan) * plotH;

  const nLvl1 = factor1.levels.length;
  const mapX = idx => nLvl1 === 1
    ? padL + plotW / 2
    : padL + (plotW * (idx + 0.5)) / nLvl1;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">`;

  // Gridlines & Y axis ticks
  for (const t of yTicks) {
    const yy = mapY(t);
    svg += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${padL + plotW}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#475569">${t.toFixed(Math.abs(t) >= 100 ? 0 : 2)}</text>`;
  }

  // Axes
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;

  // X axis labels
  for (let i = 0; i < nLvl1; i++) {
    const xx = mapX(i);
    svg += `<line x1="${xx.toFixed(1)}" y1="${padT + plotH}" x2="${xx.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${padT + plotH + 20}" text-anchor="middle" font-size="11" fill="#334155">${escapeXml(factor1.levels[i].label)}</text>`;
  }

  // Axis titles
  svg += `<text x="${padL + plotW / 2}" y="${H - 12}" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">${escapeXml(factor1.name)}</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Marginal Mean (${escapeXml(yLabel)})</text>`;

  // Series lines, CI error bars, points
  const nSeries = seriesData.length;
  for (let sIdx = 0; sIdx < nSeries; sIdx++) {
    const s = seriesData[sIdx];
    const col = palette[sIdx % palette.length];
    const jitter = nSeries > 1 ? (sIdx - (nSeries - 1) / 2) * 5 : 0;
    const polyPts = [];

    for (let i = 0; i < s.points.length; i++) {
      const pt = s.points[i];
      if (pt.mean === null) continue;
      const cx = mapX(i) + jitter;
      const cy = mapY(pt.mean);
      polyPts.push(`${cx.toFixed(1)},${cy.toFixed(1)}`);

      if (pt.ciLo !== null && pt.ciHi !== null) {
        const yLo = mapY(pt.ciLo);
        const yHi = mapY(pt.ciHi);
        svg += `<line x1="${cx.toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="${col}" stroke-width="1.3" opacity="0.8"/>`;
        svg += `<line x1="${(cx - 4).toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="${col}" stroke-width="1.3"/>`;
        svg += `<line x1="${(cx - 4).toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="${col}" stroke-width="1.3"/>`;
      }
    }

    if (polyPts.length > 1) {
      svg += `<polyline points="${polyPts.join(" ")}" fill="none" stroke="${col}" stroke-width="2"/>`;
    }
    for (let i = 0; i < s.points.length; i++) {
      const pt = s.points[i];
      if (pt.mean === null) continue;
      const cx = mapX(i) + jitter;
      const cy = mapY(pt.mean);
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="${col}" stroke="#ffffff" stroke-width="1.2"/>`;
    }
  }

  // Legend
  if (hasLegend) {
    const legX = padL + plotW + 14;
    svg += `<text x="${legX}" y="${padT + 10}" font-size="11" font-weight="700" fill="#0f172a">${escapeXml(factor2.name)}</text>`;
    for (let sIdx = 0; sIdx < seriesData.length; sIdx++) {
      const ly = padT + 28 + sIdx * 20;
      const col = palette[sIdx % palette.length];
      svg += `<line x1="${legX}" y1="${ly - 4}" x2="${legX + 16}" y2="${ly - 4}" stroke="${col}" stroke-width="2"/>`;
      svg += `<circle cx="${legX + 8}" cy="${ly - 4}" r="3.2" fill="${col}"/>`;
      svg += `<text x="${legX + 22}" y="${ly}" font-size="11" fill="#334155">${escapeXml(seriesData[sIdx].label)}</text>`;
    }
  }

  svg += `<text x="${padL + plotW}" y="${padT - 8}" text-anchor="end" font-size="10" fill="#64748b">Error bars: ${escapeXml(ciLabel)}</text>`;
  svg += `</svg>`;
  return svg;
}

function buildQQPlotSVG(stdResiduals, yName) {
  const n = stdResiduals.length;
  const sorted = stdResiduals.slice().sort((a, b) => a - b);
  const theo = new Array(n);
  for (let i = 0; i < n; i++) theo[i] = normalQuantile((i + 0.5) / n);

  const W = 520;
  const H = 300;
  const padL = 56, padR = 24, padT = 22, padB = 48;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const minVal = Math.min(theo[0], sorted[0], -2.5);
  const maxVal = Math.max(theo[n - 1], sorted[n - 1], 2.5);
  const ticks = niceTicks(minVal, maxVal, 6);
  const lo = ticks[0], hi = ticks[ticks.length - 1], span = hi - lo || 1;

  const mapX = v => padL + ((v - lo) / span) * plotW;
  const mapY = v => padT + plotH - ((v - lo) / span) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">`;
  for (const t of ticks) {
    const xx = mapX(t), yy = mapY(t);
    svg += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${padL + plotW}" y2="${yy.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<line x1="${xx.toFixed(1)}" y1="${padT}" x2="${xx.toFixed(1)}" y2="${padT + plotH}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${t.toFixed(1)}</text>`;
    svg += `<text x="${xx.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${t.toFixed(1)}</text>`;
  }

  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;

  // Reference diagonal y = x
  svg += `<line x1="${mapX(lo).toFixed(1)}" y1="${mapY(lo).toFixed(1)}" x2="${mapX(hi).toFixed(1)}" y2="${mapY(hi).toFixed(1)}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>`;

  for (let i = 0; i < n; i++) {
    svg += `<circle cx="${mapX(theo[i]).toFixed(1)}" cy="${mapY(sorted[i]).toFixed(1)}" r="3.2" fill="#2563eb" opacity="0.7"/>`;
  }

  svg += `<text x="${padL + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Theoretical Quantiles</text>`;
  svg += `<text x="15" y="${padT + plotH / 2}" transform="rotate(-90 15 ${padT + plotH / 2})" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Standardized Residuals (${escapeXml(yName)})</text>`;
  svg += `</svg>`;
  return svg;
}

function buildResidPredPlotSVG(predicted, stdResiduals, yName) {
  const n = predicted.length;
  const W = 520;
  const H = 300;
  const padL = 56, padR = 24, padT = 22, padB = 48;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xTicks = niceTicks(Math.min(...predicted), Math.max(...predicted), 5);
  const yTicks = niceTicks(Math.min(-2.5, ...stdResiduals), Math.max(2.5, ...stdResiduals), 5);
  const xLo = xTicks[0], xHi = xTicks[xTicks.length - 1], xSpan = xHi - xLo || 1;
  const yLo = yTicks[0], yHi = yTicks[yTicks.length - 1], ySpan = yHi - yLo || 1;

  const mapX = v => padL + ((v - xLo) / xSpan) * plotW;
  const mapY = v => padT + plotH - ((v - yLo) / ySpan) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">`;
  for (const t of yTicks) {
    const yy = mapY(t);
    svg += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${padL + plotW}" y2="${yy.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${t.toFixed(1)}</text>`;
  }
  for (const t of xTicks) {
    const xx = mapX(t);
    svg += `<line x1="${xx.toFixed(1)}" y1="${padT}" x2="${xx.toFixed(1)}" y2="${padT + plotH}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${t.toFixed(Math.abs(t) >= 100 ? 0 : 1)}</text>`;
  }

  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;

  // Zero reference line
  const yZero = mapY(0);
  svg += `<line x1="${padL}" y1="${yZero.toFixed(1)}" x2="${padL + plotW}" y2="${yZero.toFixed(1)}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="5,4"/>`;

  for (let i = 0; i < n; i++) {
    svg += `<circle cx="${mapX(predicted[i]).toFixed(1)}" cy="${mapY(stdResiduals[i]).toFixed(1)}" r="3.2" fill="#059669" opacity="0.7"/>`;
  }

  svg += `<text x="${padL + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Predicted Values (${escapeXml(yName)})</text>`;
  svg += `<text x="15" y="${padT + plotH / 2}" transform="rotate(-90 15 ${padT + plotH / 2})" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Standardized Residuals</text>`;
  svg += `</svg>`;
  return svg;
}

// ============================================================================
// SECTION 7: SAT MODULE DEFINITION
// ============================================================================

export default {
  meta: {
    id: "anova-manova",
    name: "ANOVA, MANOVA, ANCOVA & MANCOVA",
    category: "hypothesis",
    engine: "js-sync",
    requiresData: true,
    version: "2.0.0",
    customPanel: false
  },

  slots: [
    {
      id: "dependent",
      label: "Dependent Variable(s)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale"]
    },
    {
      id: "fixedFactors",
      label: "Fixed Factor(s)",
      multiple: true,
      required: false,
      minItems: 0,
      allowedMeasures: ["nominal", "ordinal"]
    },
    {
      id: "covariates",
      label: "Covariate(s)",
      multiple: true,
      required: false,
      minItems: 0,
      allowedMeasures: ["scale"]
    }
  ],

  options: [
    {
      group: "Model",
      collapsed: false,
      items: [
        {
          id: "ssType",
          type: "select",
          label: "Sum of squares",
          default: "3",
          options: [
            { value: "3", label: "Type III (Default)" },
            { value: "2", label: "Type II" },
            { value: "1", label: "Type I (Sequential)" }
          ]
        },
        {
          id: "includeInteractions",
          type: "checkbox",
          label: "Include interaction terms (Full factorial)",
          default: true
        }
      ]
    },
    {
      group: "Display & Effect Sizes",
      collapsed: false,
      items: [
        { id: "descriptives", type: "checkbox", label: "Descriptive statistics", default: true },
        { id: "effectSizePartialEta", type: "checkbox", label: "Partial η² (Partial Eta Squared)", default: true },
        { id: "effectSizeEta", type: "checkbox", label: "η² (Eta Squared)", default: false },
        { id: "effectSizeOmega", type: "checkbox", label: "ω² (Omega Squared)", default: false },
        { id: "emmeans", type: "checkbox", label: "Estimated Marginal Means (EMMeans)", default: false },
        { id: "parameterEstimates", type: "checkbox", label: "Parameter estimates (SPSS coding)", default: false }
      ]
    },
    {
      group: "Assumption Checks",
      collapsed: false,
      items: [
        { id: "homogeneityTests", type: "checkbox", label: "Homogeneity tests (Levene's & Box's M)", default: true },
        { id: "residualNormality", type: "checkbox", label: "Residual normality (Shapiro-Wilk)", default: false },
        { id: "homogeneitySlopes", type: "checkbox", label: "Homogeneity of regression slopes (ANCOVA)", default: false },
        { id: "bartlettSphericity", type: "checkbox", label: "Residual correlations & Bartlett's test (MANOVA)", default: false }
      ]
    },
    {
      group: "Homogeneity Corrections & Non-Parametric",
      collapsed: true,
      items: [
        { id: "welchAnova", type: "checkbox", label: "Welch's ANOVA (One-way)", default: false },
        { id: "brownForsythe", type: "checkbox", label: "Brown-Forsythe ANOVA (One-way)", default: false },
        { id: "kruskalWallis", type: "checkbox", label: "Kruskal-Wallis test (One-way)", default: false }
      ]
    },
    {
      group: "Post-Hoc Tests",
      collapsed: true,
      items: [
        { id: "runPostHoc", type: "checkbox", label: "Perform Post-Hoc comparisons", default: false },
        { id: "phTukey", type: "checkbox", label: "Tukey HSD", default: true, dependsOn: "runPostHoc" },
        { id: "phBonferroni", type: "checkbox", label: "Bonferroni", default: false, dependsOn: "runPostHoc" },
        { id: "phHolm", type: "checkbox", label: "Holm", default: false, dependsOn: "runPostHoc" },
        { id: "phGamesHowell", type: "checkbox", label: "Games-Howell (Unequal variances)", default: false, dependsOn: "runPostHoc" },
        { id: "phScheffe", type: "checkbox", label: "Scheffé", default: false, dependsOn: "runPostHoc" },
        { id: "phLsd", type: "checkbox", label: "Fisher's LSD (Unadjusted)", default: false, dependsOn: "runPostHoc" }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        { id: "plotProfile", type: "checkbox", label: "Marginal Means / Profile plot", default: false },
        { id: "plotQQ", type: "checkbox", label: "Q-Q plot of standardized residuals", default: false },
        { id: "plotResidPred", type: "checkbox", label: "Residuals vs. predicted plot", default: false }
      ]
    },
    {
      group: "Confidence Interval",
      collapsed: true,
      items: [
        { id: "ciLevel", type: "number", label: "Confidence interval (%)", default: 95, min: 50, max: 99.9 }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const yVars = config.slots?.dependent || [];
    const fixVars = config.slots?.fixedFactors || [];
    const covVars = config.slots?.covariates || [];

    if (yVars.length < 1) {
      errors.push("Please assign at least one Dependent Variable.");
    }
    if (fixVars.length < 1 && covVars.length < 1) {
      errors.push("Please assign at least one Fixed Factor or Covariate.");
    }

    // Overlap check
    const seen = new Set();
    for (const v of [...yVars, ...fixVars, ...covVars]) {
      if (seen.has(v)) {
        errors.push(`Variable "${v}" cannot be assigned to multiple roles simultaneously.`);
        break;
      }
      seen.add(v);
    }

    if (errors.length > 0) return { valid: false, errors, warnings };

    const allVars = [...yVars, ...fixVars, ...covVars];
    const mat = dataContext.getMatrix(allVars, { missing: "listwise" });
    if (mat.nUsed < 3) {
      errors.push("Insufficient valid observations after listwise deletion (minimum N = 3).");
      return { valid: false, errors, warnings };
    }

    // Validate numeric columns (Y and Covariates)
    const yEnd = yVars.length;
    const fixEnd = yEnd + fixVars.length;
    for (let c = 0; c < yVars.length; c++) {
      for (let r = 0; r < mat.nUsed; r++) {
        if (!Number.isFinite(Number(mat.rows[r][c]))) {
          errors.push(`Dependent Variable "${yVars[c]}" must contain valid numeric values.`);
          break;
        }
      }
    }
    for (let c = 0; c < covVars.length; c++) {
      const idx = fixEnd + c;
      for (let r = 0; r < mat.nUsed; r++) {
        if (!Number.isFinite(Number(mat.rows[r][idx]))) {
          errors.push(`Covariate "${covVars[c]}" must contain valid numeric values.`);
          break;
        }
      }
    }

    // Validate Fixed Factors levels
    let totalFactorParams = 0;
    for (let f = 0; f < fixVars.length; f++) {
      const colIdx = yEnd + f;
      const uniq = sortUniqueValues(mat.rows.map(row => row[colIdx]));
      if (uniq.length < 2) {
        errors.push(`Fixed Factor "${fixVars[f]}" must have at least 2 distinct levels in valid observations.`);
      } else if (uniq.length > 30) {
        errors.push(`Fixed Factor "${fixVars[f]}" has ${uniq.length} levels (maximum supported is 30).`);
      }
      totalFactorParams += Math.max(0, uniq.length - 1);
    }

    if (mat.nUsed <= 1 + covVars.length + totalFactorParams) {
      errors.push("Not enough valid observations to estimate model parameters (error df <= 0).");
    }

    if (mat.nExcluded > 0) {
      warnings.push(`${mat.nExcluded} case(s) excluded via listwise deletion due to missing values.`);
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config) {
    const yVars = config.slots?.dependent || [];
    const fixVars = config.slots?.fixedFactors || [];
    const covVars = config.slots?.covariates || [];
    const opts = config.options || {};

    const ssType = String(opts.ssType || "3");
    const ssLabel = ssType === "3" ? "Type III" : (ssType === "2" ? "Type II" : "Type I");
    const includeInteractions = opts.includeInteractions !== false;
    const ciLevel = Math.min(99.9, Math.max(50, Number(opts.ciLevel ?? 95)));
    const alpha = 1 - ciLevel / 100;
    const ciTag = `${ciLevel}% CI`;

    const isMultivariate = yVars.length > 1;
    const hasCovariates = covVars.length > 0;
    const hasFactors = fixVars.length > 0;

    let modelKind = "ANOVA";
    if (isMultivariate && hasCovariates) modelKind = "MANCOVA";
    else if (isMultivariate) modelKind = "MANOVA";
    else if (hasCovariates) modelKind = "ANCOVA";
    if (!hasFactors) modelKind = isMultivariate ? "Multivariate Linear Model" : "Univariate Linear Model";

    const allVars = [...yVars, ...fixVars, ...covVars];
    const mat = dataContext.getMatrix(allVars, { missing: "listwise" });
    const n = mat.nUsed;

    const yEnd = yVars.length;
    const fixEnd = yEnd + fixVars.length;

    // Extract Y matrix (n x p)
    const Ymat = Array.from({ length: n }, (_, r) =>
      Array.from({ length: yVars.length }, (_, c) => Number(mat.rows[r][c]))
    );
    const yCols = yVars.map((_, c) => Ymat.map(row => row[c]));

    // Extract Covariates
    const covData = covVars.map((_, c) =>
      mat.rows.map(row => Number(row[fixEnd + c]))
    );
    const covMeans = covData.map(arr => mean(arr));

    // Extract Fixed Factors metadata with SPSS-style Value Labels
    const factorsMeta = [];
    const factorColData = [];
    for (let f = 0; f < fixVars.length; f++) {
      const fName = fixVars[f];
      const rawCol = mat.rows.map(row => row[yEnd + f]);
      const uniq = sortUniqueValues(rawCol).map(item => ({
        key: item.key,
        raw: item.raw,
        label: String(dataContext.formatValueLabel(fName, item.raw))
      }));
      factorsMeta.push({ name: fName, levels: uniq });
      factorColData.push(rawCol.map(v => String(v)));
    }

    // Combined cell key per observation (across all fixed factors)
    const cellKeys = hasFactors
      ? Array.from({ length: n }, (_, r) => factorColData.map(col => col[r]).join("||"))
      : Array.from({ length: n }, () => "__ALL__");

    // Build full Effects-Coded design matrix & fit
    const design = buildDesignMatrix({
      n,
      covVars,
      covData,
      factorsMeta,
      factorColData,
      includeInteractions,
      coding: "effects"
    });
    const fullFit = fitMultivariateQR(design.X, Ymat);

    const blocks = [];

    if (fullFit.dfError < 1) {
      blocks.push({
        id: "notice_df_error",
        type: "notice",
        level: "error",
        message: `Error degrees of freedom is ${fullFit.dfError}. Reduce interaction terms or covariates, or provide more observations.`
      });
      return {
        title: `General Linear Model — ${modelKind}`,
        subtitle: `${ssLabel} Sum of Squares | N = ${n}`,
        meta: { nUsed: n, nExcluded: mat.nExcluded },
        blocks
      };
    }

    if (design.truncatedInteractions) {
      blocks.push({
        id: "notice_trunc_int",
        type: "notice",
        level: "info",
        message: "Factor interactions are included up to 3-way order for designs with more than 3 fixed factors."
      });
    }

    // Check empty cells in factorial design
    if (factorsMeta.length >= 2) {
      const expectedCells = factorsMeta.reduce((acc, f) => acc * f.levels.length, 1);
      const observedCells = new Set(cellKeys).size;
      if (observedCells < expectedCells) {
        blocks.push({
          id: "notice_empty_cells",
          type: "notice",
          level: "warning",
          message: `Design contains empty cells (${observedCells} of ${expectedCells} factor combinations observed). Rank-deficient terms have reduced degrees of freedom.`
        });
      }
    }

    // ------------------------------------------------------------------------
    // 1. BETWEEN-SUBJECTS FACTORS (Standard SPSS GLM header table)
    // ------------------------------------------------------------------------
    if (hasFactors) {
      const facRows = [];
      for (let f = 0; f < factorsMeta.length; f++) {
        const info = factorsMeta[f];
        const col = factorColData[f];
        const counts = new Map();
        for (const v of col) counts.set(v, (counts.get(v) || 0) + 1);
        for (let l = 0; l < info.levels.length; l++) {
          const lvl = info.levels[l];
          facRows.push({
            factor: l === 0 ? info.name : "",
            level: lvl.label,
            n: counts.get(lvl.key) || 0
          });
        }
      }
      blocks.push({
        id: "tbl_factors",
        type: "table",
        title: "Between-Subjects Factors",
        columns: [
          { key: "factor", label: "Factor", align: "left", format: "text" },
          { key: "level", label: "Level", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" }
        ],
        rows: facRows,
        footnotes: mat.nExcluded > 0 ? [`Note. Listwise N = ${n} (${mat.nExcluded} case(s) excluded due to missing values).`] : []
      });
    }

    // ------------------------------------------------------------------------
    // 2. DESCRIPTIVE STATISTICS
    // ------------------------------------------------------------------------
    if (opts.descriptives) {
      const descCols = [
        { key: "dv", label: "Dependent Variable", align: "left", format: "text" }
      ];
      for (let f = 0; f < factorsMeta.length; f++) {
        descCols.push({ key: `f_${f}`, label: factorsMeta[f].name, align: "left", format: "text" });
      }
      descCols.push(
        { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
        { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
        { key: "n", label: "N", align: "right", format: "integer" }
      );

      const descRows = [];
      for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
        const yv = yCols[yIdx];
        if (hasFactors) {
          // Group by observed cell combinations in sorted factor order
          const cellMap = new Map();
          for (let r = 0; r < n; r++) {
            const k = cellKeys[r];
            if (!cellMap.has(k)) {
              const labels = factorsMeta.map((fm, f) => {
                const found = fm.levels.find(lv => lv.key === factorColData[f][r]);
                return found ? found.label : factorColData[f][r];
              });
              const orderKey = factorsMeta.map((fm, f) => {
                const idx = fm.levels.findIndex(lv => lv.key === factorColData[f][r]);
                return String(idx).padStart(4, "0");
              }).join("_");
              cellMap.set(k, { labels, orderKey, vals: [] });
            }
            cellMap.get(k).vals.push(yv[r]);
          }
          const sortedCells = Array.from(cellMap.values()).sort((a, b) => a.orderKey.localeCompare(b.orderKey));
          sortedCells.forEach((cell, idx) => {
            const row = { dv: idx === 0 ? yVars[yIdx] : "" };
            cell.labels.forEach((lbl, f) => { row[`f_${f}`] = lbl; });
            row.mean = mean(cell.vals);
            row.sd = cell.vals.length > 1 ? sampleSD(cell.vals) : null;
            row.n = cell.vals.length;
            descRows.push(row);
          });
          // Total row per DV
          const totRow = { dv: "" };
          factorsMeta.forEach((_, f) => { totRow[`f_${f}`] = f === 0 ? "Total" : ""; });
          totRow.mean = mean(yv);
          totRow.sd = sampleSD(yv);
          totRow.n = n;
          descRows.push(totRow);
        } else {
          descRows.push({
            dv: yVars[yIdx],
            mean: mean(yv),
            sd: sampleSD(yv),
            n
          });
        }
      }

      blocks.push({
        id: "tbl_descriptives",
        type: "table",
        title: "Descriptive Statistics",
        columns: descCols,
        rows: descRows,
        footnotes: []
      });
    }

    // ------------------------------------------------------------------------
    // 3. ASSUMPTION CHECKS: BOX'S M, LEVENE'S, BARTLETT'S SPHERICITY, SHAPIRO-WILK
    // ------------------------------------------------------------------------
    if (opts.homogeneityTests && hasFactors) {
      // 3a. Box's M (MANOVA / MANCOVA)
      if (isMultivariate) {
        const boxRes = computeBoxMTest(Ymat, cellKeys);
        if (boxRes.ok) {
          blocks.push({
            id: "tbl_box_m",
            type: "table",
            title: "Box's Test of Equality of Covariance Matrices",
            columns: [
              { key: "m", label: "Box's M", align: "right", format: "number", decimals: 3 },
              { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
              { key: "df1", label: "df1", align: "right", format: "integer" },
              { key: "df2", label: "df2", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: [{
              m: boxRes.M,
              f: boxRes.F,
              df1: boxRes.df1,
              df2: boxRes.df2,
              p: boxRes.p
            }],
            footnotes: ["Note. Tests the null hypothesis that the observed covariance matrices of the dependent variables are equal across factor cells."]
          });
        } else {
          blocks.push({
            id: "notice_box_m",
            type: "notice",
            level: "warning",
            message: boxRes.reason
          });
        }
      }

      // 3b. Levene's Test of Equality of Error Variances (Based on Mean & Based on Median)
      const levRows = [];
      for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
        // SPSS GLM tests raw Y across cells for ANOVA/MANOVA, and model residuals across cells for ANCOVA/MANCOVA
        const targetVec = hasCovariates
          ? fullFit.residuals.map(row => row[yIdx])
          : yCols[yIdx];
        const lev = computeLeveneForResiduals(targetVec, cellKeys);
        if (lev) {
          levRows.push({
            dv: yVars[yIdx],
            basis: "Based on Mean",
            f: lev.basedOnMean.F,
            df1: lev.basedOnMean.df1,
            df2: lev.basedOnMean.df2,
            p: lev.basedOnMean.p
          });
          levRows.push({
            dv: "",
            basis: "Based on Median",
            f: lev.basedOnMedian.F,
            df1: lev.basedOnMedian.df1,
            df2: lev.basedOnMedian.df2,
            p: lev.basedOnMedian.p
          });
        }
      }

      if (levRows.length > 0) {
        blocks.push({
          id: "tbl_levene",
          type: "table",
          title: "Levene's Test of Equality of Error Variances",
          columns: [
            { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
            { key: "basis", label: "Basis", align: "left", format: "text" },
            { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
            { key: "df1", label: "df1", align: "right", format: "integer" },
            { key: "df2", label: "df2", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: levRows,
          footnotes: [
            hasCovariates
              ? "Note. Computed on model residuals across factor design cells (SPSS GLM specification)."
              : "Note. Tests the null hypothesis that the error variance of the dependent variable is equal across factor cells."
          ]
        });
      }
    }

    // 3c. Bartlett's Test of Sphericity & Residual Correlation Matrix (MANOVA / MANCOVA)
    if (opts.bartlettSphericity && isMultivariate) {
      const bart = computeBartlettSphericity(fullFit.E, fullFit.dfError);
      if (bart) {
        blocks.push({
          id: "tbl_bartlett",
          type: "table",
          title: "Bartlett's Test of Sphericity",
          columns: [
            { key: "chi2", label: "Approx. χ²", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: [{ chi2: bart.chi2, df: bart.df, p: bart.p }],
          footnotes: ["Note. Tests the null hypothesis that the residual covariance matrix is proportional to an identity matrix."]
        });

        blocks.push({
          id: "mat_resid_corr",
          type: "matrix",
          title: "Residual Correlation Matrix",
          headers: ["Dependent Variable", ...yVars],
          rows: yVars.map((yv, i) => [yv, ...bart.R[i]]),
          decimals: 3,
          footnotes: ["Note. Partial correlations among dependent variables computed from the error SSCP matrix."]
        });
      }
    }

    // 3d. Residual Normality (Shapiro-Wilk)
    if (opts.residualNormality) {
      const swRows = [];
      for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
        const residVec = fullFit.residuals.map(row => row[yIdx]);
        const sw = shapiroWilkTest(residVec);
        swRows.push({
          dv: yVars[yIdx],
          w: sw.W,
          n,
          p: sw.p
        });
      }
      blocks.push({
        id: "tbl_shapiro_resid",
        type: "table",
        title: "Test of Normality of Residuals (Shapiro-Wilk)",
        columns: [
          { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
          { key: "w", label: "W", align: "right", format: "number", decimals: 3 },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: swRows,
        footnotes: [
          n > 5000
            ? "Note. Shapiro-Wilk test is defined for 3 ≤ N ≤ 5000."
            : "Note. Royston (1995) AS R94 algorithm applied to model residuals."
        ]
      });
    }

    // 3e. Homogeneity of Regression Slopes (ANCOVA / MANCOVA)
    if (opts.homogeneitySlopes) {
      if (hasCovariates && hasFactors) {
        const slopeDesign = buildDesignMatrix({
          n,
          covVars,
          covData,
          factorsMeta,
          factorColData,
          includeInteractions,
          coding: "effects",
          includeSlopeInteractions: true
        });
        const slopeFit = fitMultivariateQR(slopeDesign.X, Ymat);
        if (slopeFit.dfError >= 1) {
          const slopeHyps = computeTermHypotheses(slopeDesign.X, Ymat, slopeDesign.terms, slopeFit, "3")
            .filter(h => h.term.type === "slope_interaction");

          const slopeRows = [];
          for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
            const msE = slopeFit.E[yIdx][yIdx] / slopeFit.dfError;
            for (const h of slopeHyps) {
              const ss = Math.max(0, h.H[yIdx][yIdx]);
              const ms = h.df > 0 ? ss / h.df : null;
              const fVal = (ms !== null && msE > EPS) ? ms / msE : null;
              const pVal = fVal !== null ? fPValue(fVal, h.df, slopeFit.dfError) : null;
              slopeRows.push({
                dv: yVars[yIdx],
                term: h.term.name,
                ss,
                df: h.df,
                ms,
                f: fVal,
                p: pVal
              });
            }
          }

          blocks.push({
            id: "tbl_homog_slopes",
            type: "table",
            title: "Homogeneity of Regression Slopes Test",
            columns: [
              { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
              { key: "term", label: "Interaction Term", align: "left", format: "text" },
              { key: "ss", label: "Type III SS", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
              { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: slopeRows,
            footnotes: [`Note. Tests Factor × Covariate interaction terms added to the model (Error df = ${slopeFit.dfError}).`]
          });
        } else {
          blocks.push({
            id: "notice_homog_slopes",
            type: "notice",
            level: "warning",
            message: "Homogeneity of regression slopes could not be evaluated due to insufficient residual degrees of freedom."
          });
        }
      } else {
        blocks.push({
          id: "notice_homog_slopes_na",
          type: "notice",
          level: "info",
          message: "Homogeneity of regression slopes applies only when both Fixed Factor(s) and Covariate(s) are specified (ANCOVA/MANCOVA)."
        });
      }
    }

    // ------------------------------------------------------------------------
    // 4. TERM HYPOTHESIS MATRICES (TYPE I / II / III)
    // ------------------------------------------------------------------------
    const termHyps = computeTermHypotheses(design.X, Ymat, design.terms, fullFit, ssType);

    // ------------------------------------------------------------------------
    // 5. MULTIVARIATE TESTS (AUTOMATIC FOR MANOVA / MANCOVA)
    // ------------------------------------------------------------------------
    if (isMultivariate) {
      const mRows = [];
      for (const h of termHyps) {
        if (h.df <= 0) continue;
        const mStats = computeMultivariateTests(h.H, fullFit.E, h.df, fullFit.dfError);
        if (!mStats) continue;
        mStats.forEach((st, idx) => {
          const row = {
            effect: idx === 0 ? h.term.name : "",
            stat: st.stat,
            value: st.value,
            f: Number.isFinite(st.f) ? st.f : null,
            df1: st.df1,
            df2: Number.isFinite(st.df2) ? st.df2 : null,
            p: Number.isFinite(st.p) ? st.p : null
          };
          if (opts.effectSizePartialEta) row.etaP = st.etaP;
          mRows.push(row);
        });
      }

      if (mRows.length > 0) {
        const mCols = [
          { key: "effect", label: "Effect", align: "left", format: "text" },
          { key: "stat", label: "Test", align: "left", format: "text" },
          { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
          { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
          { key: "df1", label: "Hypothesis df", align: "right", format: "number", decimals: 3 },
          { key: "df2", label: "Error df", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ];
        if (opts.effectSizePartialEta) {
          mCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
        }

        blocks.push({
          id: "tbl_multivariate",
          type: "table",
          title: "Multivariate Tests",
          columns: mCols,
          rows: mRows,
          footnotes: [
            `Note. Computed using ${ssLabel} SSCP hypothesis matrices. Roy's Largest Root F represents an upper bound on F.`
          ]
        });
      }
    }

    // ------------------------------------------------------------------------
    // 6. TESTS OF BETWEEN-SUBJECTS EFFECTS (PER DEPENDENT VARIABLE)
    // ------------------------------------------------------------------------
    const tCrit = studentTQuantile(1 - alpha / 2, fullFit.dfError);

    for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
      const yName = yVars[yIdx];
      const yv = yCols[yIdx];
      const yMean = mean(yv);
      let ssTotal = 0;
      for (let r = 0; r < n; r++) ssTotal += Math.pow(yv[r] - yMean, 2);

      const ssError = Math.max(0, fullFit.E[yIdx][yIdx]);
      const dfError = fullFit.dfError;
      const msError = ssError / dfError;
      const ssModel = Math.max(0, ssTotal - ssError);
      const dfModel = fullFit.rank - 1;
      const msModel = dfModel > 0 ? ssModel / dfModel : null;
      const fModel = (msModel !== null && msError > EPS) ? msModel / msError : null;
      const pModel = fModel !== null ? fPValue(fModel, dfModel, dfError) : null;
      const rSq = ssTotal > EPS ? ssModel / ssTotal : 0;
      const adjRSq = ssTotal > EPS && dfError > 0 ? 1 - (1 - rSq) * ((n - 1) / dfError) : 0;

      const anovaCols = [
        { key: "source", label: "Source", align: "left", format: "text" },
        { key: "ss", label: `${ssLabel} Sum of Squares`, align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
        { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ];
      if (opts.effectSizePartialEta) anovaCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
      if (opts.effectSizeEta) anovaCols.push({ key: "eta", label: "η²", align: "right", format: "number", decimals: 3 });
      if (opts.effectSizeOmega) anovaCols.push({ key: "omega", label: "ω²", align: "right", format: "number", decimals: 3 });

      const anovaRows = [];
      const modelRow = {
        source: "Corrected Model",
        ss: ssModel,
        df: dfModel,
        ms: msModel,
        f: fModel,
        p: pModel
      };
      if (opts.effectSizePartialEta) modelRow.etaP = (ssModel + ssError) > EPS ? ssModel / (ssModel + ssError) : 0;
      if (opts.effectSizeEta) modelRow.eta = ssTotal > EPS ? ssModel / ssTotal : 0;
      if (opts.effectSizeOmega) modelRow.omega = (ssTotal + msError) > EPS ? Math.max(0, (ssModel - dfModel * msError) / (ssTotal + msError)) : 0;
      anovaRows.push(modelRow);

      for (const h of termHyps) {
        const ss = Math.max(0, h.H[yIdx][yIdx]);
        const df = h.df;
        const ms = df > 0 ? ss / df : null;
        const fVal = (ms !== null && msError > EPS) ? ms / msError : null;
        const pVal = fVal !== null ? fPValue(fVal, df, dfError) : null;
        const row = { source: h.term.name, ss, df, ms, f: fVal, p: pVal };
        if (opts.effectSizePartialEta) row.etaP = (ss + ssError) > EPS ? ss / (ss + ssError) : 0;
        if (opts.effectSizeEta) row.eta = ssTotal > EPS ? ss / ssTotal : 0;
        if (opts.effectSizeOmega) row.omega = (ssTotal + msError) > EPS ? Math.max(0, (ss - df * msError) / (ssTotal + msError)) : 0;
        anovaRows.push(row);
      }

      anovaRows.push({ source: "Error", ss: ssError, df: dfError, ms: msError, f: null, p: null });
      anovaRows.push({ source: "Corrected Total", ss: ssTotal, df: n - 1, ms: null, f: null, p: null });

      blocks.push({
        id: `tbl_anova_${yIdx}`,
        type: "table",
        title: isMultivariate ? `Tests of Between-Subjects Effects — ${yName}` : `Tests of Between-Subjects Effects (${yName})`,
        columns: anovaCols,
        rows: anovaRows,
        footnotes: [`Note. R² = ${rSq.toFixed(3)} (Adjusted R² = ${adjRSq.toFixed(3)}).`]
      });
    }

    // ------------------------------------------------------------------------
    // 7. HOMOGENEITY CORRECTIONS & NON-PARAMETRIC (ONE-WAY DESIGNS)
    // ------------------------------------------------------------------------
    const wantsRobust = opts.welchAnova || opts.brownForsythe || opts.kruskalWallis;
    if (wantsRobust) {
      if (factorsMeta.length === 1 && !hasCovariates) {
        const fInfo = factorsMeta[0];
        const fCol = factorColData[0];

        if (opts.welchAnova || opts.brownForsythe) {
          const robRows = [];
          for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
            const yv = yCols[yIdx];
            const groupsArr = fInfo.levels.map(lv => {
              const arr = [];
              for (let r = 0; r < n; r++) if (fCol[r] === lv.key) arr.push(yv[r]);
              return arr;
            });

            if (opts.welchAnova) {
              const w = computeWelchAnova(groupsArr);
              robRows.push({
                dv: yVars[yIdx],
                test: "Welch",
                f: w ? w.F : null,
                df1: w ? w.df1 : null,
                df2: w ? w.df2 : null,
                p: w ? w.p : null
              });
            }
            if (opts.brownForsythe) {
              const bf = computeBrownForsytheAnova(groupsArr);
              robRows.push({
                dv: opts.welchAnova ? "" : yVars[yIdx],
                test: "Brown-Forsythe",
                f: bf ? bf.F : null,
                df1: bf ? bf.df1 : null,
                df2: bf ? bf.df2 : null,
                p: bf ? bf.p : null
              });
            }
          }
          blocks.push({
            id: "tbl_robust_anova",
            type: "table",
            title: `Robust Tests of Equality of Means (${fInfo.name})`,
            columns: [
              { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
              { key: "test", label: "Method", align: "left", format: "text" },
              { key: "f", label: "Statistic", align: "right", format: "number", decimals: 3 },
              { key: "df1", label: "df1", align: "right", format: "integer" },
              { key: "df2", label: "df2", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: robRows,
            footnotes: ["Note. Asymptotically F distributed. Requires at least 2 observations and non-zero variance in each group."]
          });
        }

        if (opts.kruskalWallis) {
          const kwRows = [];
          for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
            const kw = computeKruskalWallis(yCols[yIdx], fCol);
            if (kw) {
              kwRows.push({
                dv: yVars[yIdx],
                factor: fInfo.name,
                h: kw.H,
                df: kw.df,
                p: kw.p,
                epsSq: kw.epsSq
              });
            }
          }
          blocks.push({
            id: "tbl_kruskal_wallis",
            type: "table",
            title: "Kruskal-Wallis Test",
            columns: [
              { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
              { key: "factor", label: "Factor", align: "left", format: "text" },
              { key: "h", label: "H (χ²)", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
              { key: "epsSq", label: "ε²", align: "right", format: "number", decimals: 3 }
            ],
            rows: kwRows,
            footnotes: ["Note. Adjusted for ties. ε² denotes rank epsilon-squared effect size."]
          });
        }
      } else {
        blocks.push({
          id: "notice_robust_na",
          type: "notice",
          level: "info",
          message: "Welch's ANOVA, Brown-Forsythe ANOVA, and Kruskal-Wallis tests are available only for single-factor designs without covariates."
        });
      }
    }

    // ------------------------------------------------------------------------
    // 8. PARAMETER ESTIMATES (SPSS REFERENCE CODING: LAST CATEGORY = 0)
    // ------------------------------------------------------------------------
    if (opts.parameterEstimates) {
      const refDesign = buildDesignMatrix({
        n,
        covVars,
        covData,
        factorsMeta,
        factorColData,
        includeInteractions,
        coding: "reference"
      });
      const refFit = fitMultivariateQR(refDesign.X, Ymat);

      for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
        const yName = yVars[yIdx];
        const msError = refFit.E[yIdx][yIdx] / refFit.dfError;
        const pRows = [];
        let hasRefRow = false;

        // Print non-redundant & redundant parameters from reference-coded model
        for (let c = 0; c < refDesign.colNames.length; c++) {
          const isRed = refFit.isRedundant[c];
          if (isRed) {
            hasRefRow = true;
            pRows.push({
              param: refDesign.colNames[c],
              b: 0,
              se: null,
              t: null,
              p: null,
              ciLo: null,
              ciHi: null,
              etaP: null
            });
          } else {
            const b = refFit.B[c][yIdx];
            const se = Math.sqrt(Math.max(0, msError * refFit.gInvXtX[c][c]));
            const tVal = se > EPS ? b / se : null;
            const pVal = tVal !== null ? studentTPValueTwoTailed(tVal, refFit.dfError) : null;
            const etaP = tVal !== null ? (tVal * tVal) / (tVal * tVal + refFit.dfError) : null;
            pRows.push({
              param: refDesign.colNames[c],
              b,
              se,
              t: tVal,
              p: pVal,
              ciLo: b - tCrit * se,
              ciHi: b + tCrit * se,
              etaP
            });
          }
        }

        // Append reference category placeholders for main factors (matching SPSS readability)
        for (const fInfo of factorsMeta) {
          hasRefRow = true;
          const lastLbl = fInfo.levels[fInfo.levels.length - 1].label;
          pRows.push({
            param: `${fInfo.name} [${lastLbl}] (Ref.)`,
            b: 0,
            se: null,
            t: null,
            p: null,
            ciLo: null,
            ciHi: null,
            etaP: null
          });
        }

        blocks.push({
          id: `tbl_params_${yIdx}`,
          type: "table",
          title: isMultivariate ? `Parameter Estimates — ${yName}` : `Parameter Estimates (${yName})`,
          columns: [
            { key: "param", label: "Parameter", align: "left", format: "text" },
            { key: "b", label: "B", align: "right", format: "number", decimals: 3 },
            { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
            { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 },
            { key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 }
          ],
          rows: pRows,
          footnotes: hasRefRow
            ? ["Note. Reference (indicator) coding with the last factor level set to zero (redundant), matching SPSS GLM Parameter Estimates."]
            : []
        });
      }
    }

    // ------------------------------------------------------------------------
    // 9. ESTIMATED MARGINAL MEANS (EMMEANS)
    // ------------------------------------------------------------------------
    if (opts.emmeans && hasFactors) {
      const pCols = design.X[0].length;
      for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
        const yName = yVars[yIdx];
        const msError = fullFit.E[yIdx][yIdx] / fullFit.dfError;
        const bVec = fullFit.B.map(row => row[yIdx]);
        const emRows = [];

        // Grand Mean
        const xGrand = buildEMMVector(factorsMeta, covMeans, design.terms, pCols, new Map());
        let gm = 0;
        for (let j = 0; j < pCols; j++) gm += xGrand[j] * bVec[j];
        const gmVar = xGrand.reduce((acc, xi, i) => {
          let rowSum = 0;
          for (let j = 0; j < pCols; j++) rowSum += fullFit.gInvXtX[i][j] * xGrand[j];
          return acc + xi * rowSum;
        }, 0);
        const gmSe = Math.sqrt(Math.max(0, msError * gmVar));
        emRows.push({
          factor: "Grand Mean",
          level: "—",
          mean: gm,
          se: gmSe,
          ciLo: gm - tCrit * gmSe,
          ciHi: gm + tCrit * gmSe
        });

        // Main factor EMMeans
        for (let f = 0; f < factorsMeta.length; f++) {
          const info = factorsMeta[f];
          for (let l = 0; l < info.levels.length; l++) {
            const lvl = info.levels[l];
            const assign = new Map([[f, lvl.key]]);
            const x0 = buildEMMVector(factorsMeta, covMeans, design.terms, pCols, assign);
            let est = 0;
            for (let j = 0; j < pCols; j++) est += x0[j] * bVec[j];
            const vTerm = x0.reduce((acc, xi, i) => {
              let rowSum = 0;
              for (let j = 0; j < pCols; j++) rowSum += fullFit.gInvXtX[i][j] * x0[j];
              return acc + xi * rowSum;
            }, 0);
            const se = Math.sqrt(Math.max(0, msError * vTerm));
            emRows.push({
              factor: l === 0 ? info.name : "",
              level: lvl.label,
              mean: est,
              se,
              ciLo: est - tCrit * se,
              ciHi: est + tCrit * se
            });
          }
        }

        const covNote = hasCovariates
          ? `Note. Covariates evaluated at: ${covVars.map((cv, i) => `${cv} = ${covMeans[i].toFixed(3)}`).join(", ")}.`
          : "Note. Unweighted marginal means estimated from the fitted GLM.";

        blocks.push({
          id: `tbl_emmeans_${yIdx}`,
          type: "table",
          title: isMultivariate ? `Estimated Marginal Means — ${yName}` : `Estimated Marginal Means (${yName})`,
          columns: [
            { key: "factor", label: "Factor", align: "left", format: "text" },
            { key: "level", label: "Level", align: "left", format: "text" },
            { key: "mean", label: "Marginal Mean", align: "right", format: "number", decimals: 3 },
            { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
            { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
          ],
          rows: emRows,
          footnotes: [covNote]
        });
      }
    }

    // ------------------------------------------------------------------------
    // 10. POST-HOC PAIRWISE COMPARISONS
    // ------------------------------------------------------------------------
    if (opts.runPostHoc && hasFactors) {
      const useTukey = Boolean(opts.phTukey);
      const useBonf = Boolean(opts.phBonferroni);
      const useHolm = Boolean(opts.phHolm);
      const useGH = Boolean(opts.phGamesHowell);
      const useScheffe = Boolean(opts.phScheffe);
      const useLsd = Boolean(opts.phLsd);
      const anyMethod = useTukey || useBonf || useHolm || useGH || useScheffe || useLsd;

      if (anyMethod) {
        const pCols = design.X[0].length;
        const isOneWayNoCov = factorsMeta.length === 1 && !hasCovariates;

        for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
          const yName = yVars[yIdx];
          const yv = yCols[yIdx];
          const msError = fullFit.E[yIdx][yIdx] / fullFit.dfError;
          const dfError = fullFit.dfError;
          const bVec = fullFit.B.map(row => row[yIdx]);

          for (let f = 0; f < factorsMeta.length; f++) {
            const info = factorsMeta[f];
            const k = info.levels.length;
            const nPairs = (k * (k - 1)) / 2;

            // Precompute EMMeans vectors and raw group arrays
            const xVectors = info.levels.map(lv =>
              buildEMMVector(factorsMeta, covMeans, design.terms, pCols, new Map([[f, lv.key]]))
            );
            const rawGroups = info.levels.map(lv => {
              const arr = [];
              for (let r = 0; r < n; r++) if (factorColData[f][r] === lv.key) arr.push(yv[r]);
              return arr;
            });

            const pairs = [];
            for (let i = 0; i < k; i++) {
              for (let j = i + 1; j < k; j++) {
                // Contrast c = x_i - x_j
                const cVec = xVectors[i].map((v, idx) => v - xVectors[j][idx]);
                let diff = 0;
                for (let idx = 0; idx < pCols; idx++) diff += cVec[idx] * bVec[idx];

                let se;
                if (isOneWayNoCov) {
                  se = Math.sqrt(msError * (1 / rawGroups[i].length + 1 / rawGroups[j].length));
                } else {
                  const quad = cVec.reduce((acc, ci, rIdx) => {
                    let s = 0;
                    for (let cIdx = 0; cIdx < pCols; cIdx++) s += fullFit.gInvXtX[rIdx][cIdx] * cVec[cIdx];
                    return acc + ci * s;
                  }, 0);
                  se = Math.sqrt(Math.max(0, msError * quad));
                }

                const tStat = se > EPS ? diff / se : 0;
                const qStat = Math.abs(tStat) * Math.SQRT2;
                const pLsd = studentTPValueTwoTailed(Math.abs(tStat), dfError);
                const pBonf = Math.min(1, pLsd * nPairs);
                const pTukey = studentizedRangePValue(qStat, k, dfError);
                const pScheffe = fPValue((tStat * tStat) / (k - 1), k - 1, dfError);

                // Games-Howell (unequal variances on raw groups)
                let ghMeanDiff = null, ghSe = null, ghT = null, ghDf = null, pGH = null;
                if (useGH) {
                  const gA = rawGroups[i];
                  const gB = rawGroups[j];
                  if (gA.length >= 2 && gB.length >= 2) {
                    const vA = sampleVariance(gA);
                    const vB = sampleVariance(gB);
                    ghMeanDiff = mean(gA) - mean(gB);
                    const seSq = vA / gA.length + vB / gB.length;
                    ghSe = Math.sqrt(Math.max(0, seSq));
                    if (ghSe > EPS) {
                      ghT = ghMeanDiff / ghSe;
                      const dfDen = Math.pow(vA / gA.length, 2) / (gA.length - 1) +
                                    Math.pow(vB / gB.length, 2) / (gB.length - 1);
                      ghDf = dfDen > EPS ? (seSq * seSq) / dfDen : dfError;
                      pGH = studentizedRangePValue(Math.abs(ghT) * Math.SQRT2, k, ghDf);
                    }
                  }
                }

                pairs.push({
                  lvlI: info.levels[i].label,
                  lvlJ: info.levels[j].label,
                  diff,
                  se,
                  t: tStat,
                  pLsd,
                  pBonf,
                  pTukey,
                  pScheffe,
                  pHolm: pLsd,
                  ghMeanDiff,
                  ghSe,
                  ghT,
                  ghDf,
                  pGH
                });
              }
            }

            // Holm step-down adjustment
            if (useHolm) {
              const order = pairs.map((p, idx) => ({ idx, p: p.pLsd })).sort((a, b) => a.p - b.p);
              let runningMax = 0;
              for (let rankIdx = 0; rankIdx < order.length; rankIdx++) {
                const adj = Math.min(1, order[rankIdx].p * (order.length - rankIdx));
                runningMax = Math.max(runningMax, adj);
                pairs[order[rankIdx].idx].pHolm = runningMax;
              }
            }

            // Equal-variance / Model-based Post-Hoc Table
            if (useTukey || useBonf || useHolm || useScheffe || useLsd) {
              const phCols = [
                { key: "lvlI", label: "(I) Level", align: "left", format: "text" },
                { key: "lvlJ", label: "(J) Level", align: "left", format: "text" },
                { key: "diff", label: "Mean Difference", align: "right", format: "number", decimals: 3 },
                { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
                { key: "t", label: "t", align: "right", format: "number", decimals: 3 }
              ];
              if (useTukey) phCols.push({ key: "pTukey", label: "p (Tukey)", align: "right", format: "pvalue", decimals: 3 });
              if (useBonf) phCols.push({ key: "pBonf", label: "p (Bonf.)", align: "right", format: "pvalue", decimals: 3 });
              if (useHolm) phCols.push({ key: "pHolm", label: "p (Holm)", align: "right", format: "pvalue", decimals: 3 });
              if (useScheffe) phCols.push({ key: "pScheffe", label: "p (Scheffé)", align: "right", format: "pvalue", decimals: 3 });
              if (useLsd) phCols.push({ key: "pLsd", label: "p (LSD)", align: "right", format: "pvalue", decimals: 3 });

              const phRows = pairs.map(pr => {
                const row = { lvlI: pr.lvlI, lvlJ: pr.lvlJ, diff: pr.diff, se: pr.se, t: pr.t };
                if (useTukey) row.pTukey = pr.pTukey;
                if (useBonf) row.pBonf = pr.pBonf;
                if (useHolm) row.pHolm = pr.pHolm;
                if (useScheffe) row.pScheffe = pr.pScheffe;
                if (useLsd) row.pLsd = pr.pLsd;
                return row;
              });

              blocks.push({
                id: `tbl_posthoc_${yIdx}_${f}`,
                type: "table",
                title: `Post-Hoc Comparisons — ${info.name}${isMultivariate ? ` (${yName})` : ""}`,
                columns: phCols,
                rows: phRows,
                footnotes: [
                  isOneWayNoCov
                    ? `Note. Tukey p-values computed via exact Studentized Range distribution (k = ${k}, df = ${dfError}).`
                    : `Note. Comparisons are based on Estimated Marginal Means (Error df = ${dfError}).`
                ]
              });
            }

            // Separate Games-Howell Table (distinct SE & Welch-Satterthwaite df per pair)
            if (useGH) {
              const ghRows = pairs.map(pr => ({
                lvlI: pr.lvlI,
                lvlJ: pr.lvlJ,
                diff: pr.ghMeanDiff,
                se: pr.ghSe,
                t: pr.ghT,
                df: pr.ghDf,
                p: pr.pGH
              }));
              blocks.push({
                id: `tbl_gh_${yIdx}_${f}`,
                type: "table",
                title: `Games-Howell Post-Hoc Comparisons — ${info.name}${isMultivariate ? ` (${yName})` : ""}`,
                columns: [
                  { key: "lvlI", label: "(I) Level", align: "left", format: "text" },
                  { key: "lvlJ", label: "(J) Level", align: "left", format: "text" },
                  { key: "diff", label: "Mean Difference", align: "right", format: "number", decimals: 3 },
                  { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
                  { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
                  { key: "df", label: "df", align: "right", format: "number", decimals: 3 },
                  { key: "p", label: "p (Tukey)", align: "right", format: "pvalue", decimals: 3 }
                ],
                rows: ghRows,
                footnotes: [
                  hasCovariates
                    ? "Note. Games-Howell assumes unequal variances and is computed from unadjusted group means and variances (without covariate adjustment)."
                    : "Note. Games-Howell does not assume equal variances; df computed via Welch-Satterthwaite approximation."
                ]
              });
            }
          }
        }
      }
    }

    // ------------------------------------------------------------------------
    // 11. PLOTS (MARGINAL MEANS PROFILE, Q-Q RESIDUALS, RESIDUALS VS PREDICTED)
    // ------------------------------------------------------------------------
    const pCols = design.X[0].length;
    for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
      const yName = yVars[yIdx];
      const msError = fullFit.E[yIdx][yIdx] / fullFit.dfError;
      const see = Math.sqrt(Math.max(EPS, msError));
      const bVec = fullFit.B.map(row => row[yIdx]);
      const predicted = fullFit.fitted.map(row => row[yIdx]);
      const stdResiduals = fullFit.residuals.map(row => row[yIdx] / see);

      if (opts.plotProfile && hasFactors) {
        const f1 = factorsMeta[0];
        const f2 = factorsMeta.length >= 2 ? factorsMeta[1] : null;
        const seriesData = [];

        if (f2) {
          for (const l2 of f2.levels) {
            const pts = f1.levels.map(l1 => {
              const assign = new Map([[0, l1.key], [1, l2.key]]);
              const x0 = buildEMMVector(factorsMeta, covMeans, design.terms, pCols, assign);
              let est = 0;
              for (let j = 0; j < pCols; j++) est += x0[j] * bVec[j];
              const vTerm = x0.reduce((acc, xi, i) => {
                let s = 0;
                for (let j = 0; j < pCols; j++) s += fullFit.gInvXtX[i][j] * x0[j];
                return acc + xi * s;
              }, 0);
              const se = Math.sqrt(Math.max(0, msError * vTerm));
              return { mean: est, ciLo: est - tCrit * se, ciHi: est + tCrit * se };
            });
            seriesData.push({ label: l2.label, points: pts });
          }
        } else {
          const pts = f1.levels.map(l1 => {
            const assign = new Map([[0, l1.key]]);
            const x0 = buildEMMVector(factorsMeta, covMeans, design.terms, pCols, assign);
            let est = 0;
            for (let j = 0; j < pCols; j++) est += x0[j] * bVec[j];
            const vTerm = x0.reduce((acc, xi, i) => {
              let s = 0;
              for (let j = 0; j < pCols; j++) s += fullFit.gInvXtX[i][j] * x0[j];
              return acc + xi * s;
            }, 0);
            const se = Math.sqrt(Math.max(0, msError * vTerm));
            return { mean: est, ciLo: est - tCrit * se, ciHi: est + tCrit * se };
          });
          seriesData.push({ label: yName, points: pts });
        }

        const svgProfile = buildProfilePlotSVG({
          yLabel: yName,
          factor1: f1,
          factor2: f2,
          seriesData,
          ciLabel: ciTag
        });

        blocks.push({
          id: `chart_profile_${yIdx}`,
          type: "chart",
          title: `Profile Plot of Estimated Marginal Means — ${yName}`,
          renderType: "svg",
          svg: svgProfile,
          footnotes: [
            hasCovariates
              ? `Note. Marginal means evaluated at covariate grand mean(s) with ${ciTag} error bars.`
              : `Note. Error bars represent ${ciTag}.`
          ]
        });
      }

      if (opts.plotQQ) {
        blocks.push({
          id: `chart_qq_${yIdx}`,
          type: "chart",
          title: `Q-Q Plot of Standardized Residuals — ${yName}`,
          renderType: "svg",
          svg: buildQQPlotSVG(stdResiduals, yName),
          footnotes: []
        });
      }

      if (opts.plotResidPred) {
        blocks.push({
          id: `chart_resid_pred_${yIdx}`,
          type: "chart",
          title: `Residuals vs. Predicted Plot — ${yName}`,
          renderType: "svg",
          svg: buildResidPredPlotSVG(predicted, stdResiduals, yName),
          footnotes: []
        });
      }
    }

    return {
      title: `General Linear Model — ${modelKind}`,
      subtitle: `${ssLabel} Sum of Squares | N = ${n}`,
      meta: { nUsed: n, nExcluded: mat.nExcluded },
      blocks
    };
  }
};
