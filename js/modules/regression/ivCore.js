/**
 * js/modules/regression/ivCore.js
 * Shared Instrumental Variables (IV) & GMM Core Engine for SAT
 *
 * Estimators:
 *   - 2SLS (Two-Stage Least Squares)
 *   - LIML (Limited Information Maximum Likelihood)
 *   - Fuller-k (Modified LIML, alpha > 0)
 *   - Two-Step Efficient GMM (IV-GMM)
 *
 * VCE (Reusable for Panel / GLM / Dynamic GMM):
 *   - Conventional (Homoskedastic)
 *   - Heteroskedasticity-Robust: HC0 (White), HC1 (STATA/df), HC2, HC3
 *   - HAC Newey-West (Bartlett kernel, automatic or manual lag)
 *   - Cluster-Robust (One-way cluster)
 *
 * Diagnostics:
 *   - First-Stage Regressions, Partial R2, Shea's Partial R2 & Adj. Shea R2
 *   - Cragg-Donald Wald F + Stock-Yogo (2005) Critical Values
 *   - Anderson Canonical Correlation LM (Underidentification)
 *   - Endogeneity: Durbin Score Chi2, Wu-Hausman F, Wooldridge Robust Score Chi2, Robust Regression F
 *   - Overidentification: Sargan Chi2, Basmann Chi2, Wooldridge Robust Score Chi2,
 *     Anderson-Rubin Chi2 & Basmann F (LIML/Fuller), Hansen's J (2-Step GMM)
 *   - IV Heteroskedasticity: Pagan-Hall (All Instruments & Predicted Levels)
 *   - OLS Baseline Comparison (matched VCE & weights)
 */

import {
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

/* ==========================================================================
 * 1. SELF-CONTAINED LINEAR ALGEBRA & RANK-REVEALING QR HELPERS
 * ========================================================================== */

function createZeros(rows, cols) {
  const M = new Array(rows);
  for (let i = 0; i < rows; i++) M[i] = new Array(cols).fill(0);
  return M;
}

function createIdentity(n) {
  const I = createZeros(n, n);
  for (let i = 0; i < n; i++) I[i][i] = 1;
  return I;
}

function cloneMat(A) {
  return A.map((row) => row.slice());
}

function transposeMat(A) {
  const r = A.length;
  const c = r > 0 ? A[0].length : 0;
  const T = createZeros(c, r);
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) T[j][i] = A[i][j];
  }
  return T;
}

function multiplyMat(A, B) {
  const r = A.length;
  const k = r > 0 ? A[0].length : 0;
  const c = B.length > 0 ? B[0].length : 0;
  const C = createZeros(r, c);
  for (let i = 0; i < r; i++) {
    const Ai = A[i];
    const Ci = C[i];
    for (let t = 0; t < k; t++) {
      const a = Ai[t];
      if (a === 0) continue;
      const Bt = B[t];
      for (let j = 0; j < c; j++) Ci[j] += a * Bt[j];
    }
  }
  return C;
}

function multiplyMatVec(A, v) {
  const r = A.length;
  const c = r > 0 ? A[0].length : 0;
  const out = new Array(r).fill(0);
  for (let i = 0; i < r; i++) {
    let s = 0;
    const Ai = A[i];
    for (let j = 0; j < c; j++) s += Ai[j] * v[j];
    out[i] = s;
  }
  return out;
}

function crossProdMat(A, B = A) {
  const n = A.length;
  const p = n > 0 ? A[0].length : 0;
  const q = n > 0 ? B[0].length : 0;
  const C = createZeros(p, q);
  for (let i = 0; i < n; i++) {
    const Ai = A[i];
    const Bi = B[i];
    for (let r = 0; r < p; r++) {
      const a = Ai[r];
      if (a === 0) continue;
      const Cr = C[r];
      for (let c = 0; c < q; c++) Cr[c] += a * Bi[c];
    }
  }
  return C;
}

function crossProdVec(A, y) {
  const n = A.length;
  const p = n > 0 ? A[0].length : 0;
  const out = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const Ai = A[i];
    const yi = y[i];
    for (let j = 0; j < p; j++) out[j] += Ai[j] * yi;
  }
  return out;
}

function vecDot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/**
 * Gauss-Jordan matrix inversion with partial pivoting.
 * Returns null if singular.
 */
function invertSquare(A, tol = 1e-12) {
  const n = A.length;
  if (n === 0) return [];
  const M = A.map((row, i) => {
    const ext = row.slice();
    for (let j = 0; j < n; j++) ext.push(i === j ? 1 : 0);
    return ext;
  });

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(M[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (!Number.isFinite(maxVal) || maxVal < tol) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const piv = M[col][col];
    for (let j = col; j < 2 * n; j++) M[col][j] /= piv;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      if (f === 0) continue;
      for (let j = col; j < 2 * n; j++) M[r][j] -= f * M[col][j];
    }
  }

  return M.map((row) => row.slice(n));
}

/**
 * Symmetric Jacobi eigendecomposition for real symmetric n x n matrix.
 * Returns { eigenvalues (ascending), eigenvectors (columns) }.
 */
function symmetricEigen(A, maxIter = 120) {
  const n = A.length;
  if (n === 0) return { eigenvalues: [], eigenvectors: [] };
  if (n === 1) return { eigenvalues: [A[0][0]], eigenvectors: [[1]] };

  const D = createZeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) D[i][j] = 0.5 * (A[i][j] + A[j][i]);
  }
  const V = createIdentity(n);

  for (let iter = 0; iter < maxIter * n * n; iter++) {
    let p = 0;
    let q = 1;
    let maxOff = Math.abs(D[0][1]);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const val = Math.abs(D[i][j]);
        if (val > maxOff) {
          maxOff = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-13) break;

    const app = D[p][p];
    const aqq = D[q][q];
    const apq = D[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0
      ? 1 / (tau + Math.sqrt(1 + tau * tau))
      : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    D[p][p] = app - t * apq;
    D[q][q] = aqq + t * apq;
    D[p][q] = 0;
    D[q][p] = 0;

    for (let k = 0; k < n; k++) {
      if (k === p || k === q) continue;
      const dkp = D[k][p];
      const dkq = D[k][q];
      D[k][p] = D[p][k] = c * dkp - s * dkq;
      D[k][q] = D[q][k] = s * dkp + c * dkq;
    }
    for (let k = 0; k < n; k++) {
      const vkp = V[k][p];
      const vkq = V[k][q];
      V[k][p] = c * vkp - s * vkq;
      V[k][q] = s * vkp + c * vkq;
    }
  }

  const pairs = [];
  for (let i = 0; i < n; i++) pairs.push({ val: D[i][i], idx: i });
  pairs.sort((a, b) => a.val - b.val);

  const eigenvalues = pairs.map((p) => p.val);
  const eigenvectors = createZeros(n, n);
  for (let col = 0; col < n; col++) {
    const src = pairs[col].idx;
    for (let r = 0; r < n; r++) eigenvectors[r][col] = V[r][src];
  }
  return { eigenvalues, eigenvectors };
}

/**
 * Robust symmetric inverse / Moore-Penrose pseudoinverse for PSD/symmetric matrices.
 * Used when inverting VCE blocks or moment weighting matrices.
 */
function symmetricPinverse(A, tol = 1e-10) {
  const direct = invertSquare(A, 1e-12);
  if (direct) return direct;
  const n = A.length;
  const { eigenvalues, eigenvectors } = symmetricEigen(A);
  const maxEv = Math.max(...eigenvalues.map((v) => Math.abs(v)), 1e-15);
  const cutoff = tol * maxEv;
  const inv = createZeros(n, n);
  for (let k = 0; k < n; k++) {
    const ev = eigenvalues[k];
    if (Math.abs(ev) <= cutoff) continue;
    const invEv = 1 / ev;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        inv[i][j] += invEv * eigenvectors[i][k] * eigenvectors[j][k];
      }
    }
  }
  return inv;
}

/**
 * Symmetric generalized eigenvalue solver: det(A - lambda * B) = 0
 * where A is symmetric PSD and B is symmetric PD.
 * Returns sorted ascending eigenvalues of B^{-1/2} A B^{-1/2}.
 */
function generalizedSymmetricEigenvalues(A, B) {
  const n = B.length;
  if (n === 0) return [];
  const eigB = symmetricEigen(B);
  const maxEv = Math.max(...eigB.eigenvalues, 1e-15);
  const floorEv = 1e-12 * maxEv;

  // Compute B^{-1/2} = V * diag(ev^{-1/2}) * V'
  const BinvHalf = createZeros(n, n);
  for (let k = 0; k < n; k++) {
    const ev = Math.max(eigB.eigenvalues[k], floorEv);
    const scale = 1 / Math.sqrt(ev);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        BinvHalf[i][j] += scale * eigB.eigenvectors[i][k] * eigB.eigenvectors[j][k];
      }
    }
  }

  const M = multiplyMat(multiplyMat(BinvHalf, A), BinvHalf);
  const eigM = symmetricEigen(M);
  return eigM.eigenvalues;
}

/**
 * Rank-Revealing Modified Gram-Schmidt with Re-orthogonalization (MGS2)
 * and column-norm tolerance. Preserves original column order for full-rank
 * columns while dropping strictly collinear columns cleanly.
 *
 * Returns:
 *   Q: n x rank orthonormal basis
 *   R: rank x rank upper triangular (for keptCols)
 *   rank: numerical rank
 *   keptCols: indices of linearly independent columns
 *   droppedCols: indices of collinear columns dropped
 */
export function buildOrthonormalBasis(A, tol = 1e-10) {
  const n = A.length;
  const p = n > 0 ? A[0].length : 0;
  if (n === 0 || p === 0) {
    return { Q: createZeros(n, 0), R: [], rank: 0, keptCols: [], droppedCols: [] };
  }

  // Extract columns
  const cols = new Array(p);
  const colNorms = new Array(p);
  for (let j = 0; j < p; j++) {
    const col = new Array(n);
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const v = A[i][j];
      col[i] = v;
      ss += v * v;
    }
    cols[j] = col;
    colNorms[j] = Math.sqrt(ss);
  }

  const Qcols = [];
  const Rcols = [];
  const keptCols = [];
  const droppedCols = [];

  for (let j = 0; j < p; j++) {
    const origNorm = colNorms[j];
    if (origNorm < tol) {
      droppedCols.push(j);
      continue;
    }

    const v = cols[j].slice();
    const rCol = new Array(Qcols.length + 1).fill(0);

    // Two passes of Modified Gram-Schmidt for machine-precision orthogonality
    for (let pass = 0; pass < 2; pass++) {
      for (let k = 0; k < Qcols.length; k++) {
        const qk = Qcols[k];
        let dot = 0;
        for (let i = 0; i < n; i++) dot += qk[i] * v[i];
        rCol[k] += dot;
        for (let i = 0; i < n; i++) v[i] -= dot * qk[i];
      }
    }

    let remSS = 0;
    for (let i = 0; i < n; i++) remSS += v[i] * v[i];
    const remNorm = Math.sqrt(remSS);

    if (remNorm <= tol * Math.max(1, origNorm)) {
      droppedCols.push(j);
      continue;
    }

    for (let i = 0; i < n; i++) v[i] /= remNorm;
    rCol[Qcols.length] = remNorm;

    Qcols.push(v);
    Rcols.push(rCol);
    keptCols.push(j);
  }

  const rank = Qcols.length;
  const Q = createZeros(n, rank);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < rank; k++) Q[i][k] = Qcols[k][i];
  }

  const R = createZeros(rank, rank);
  for (let c = 0; c < rank; c++) {
    for (let r = 0; r <= c; r++) R[r][c] = Rcols[c][r];
  }

  return { Q, R, rank, keptCols, droppedCols };
}

/**
 * Project matrix B onto column space of orthonormal Q: P_Q * B = Q * (Q' * B)
 */
function projectMatrix(Q, B) {
  const n = B.length;
  const c = n > 0 ? B[0].length : 0;
  const r = Q.length > 0 ? Q[0].length : 0;
  if (r === 0) return createZeros(n, c);
  const QtB = crossProdMat(Q, B);
  return multiplyMat(Q, QtB);
}

/**
 * Residualize matrix B off column space of orthonormal Q: M_Q * B = B - Q * (Q' * B)
 */
function residualizeMatrix(Q, B) {
  const n = B.length;
  const c = n > 0 ? B[0].length : 0;
  const r = Q.length > 0 ? Q[0].length : 0;
  if (r === 0) return cloneMat(B);
  const P = projectMatrix(Q, B);
  const out = createZeros(n, c);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < c; j++) out[i][j] = B[i][j] - P[i][j];
  }
  return out;
}

/**
 * Residualize vector y off orthonormal Q: M_Q * y = y - Q * (Q' * y)
 */
function residualizeVector(Q, y) {
  const n = y.length;
  const r = Q.length > 0 ? Q[0].length : 0;
  if (r === 0) return y.slice();
  const Qty = crossProdVec(Q, y);
  const out = y.slice();
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = 0; k < r; k++) s += Q[i][k] * Qty[k];
    out[i] -= s;
  }
  return out;
}

/**
 * Solve upper-triangular system R * x = b
 */
function backSubstitute(R, b) {
  const p = R.length;
  const x = new Array(p).fill(0);
  for (let i = p - 1; i >= 0; i--) {
    let s = b[i];
    for (let j = i + 1; j < p; j++) s -= R[i][j] * x[j];
    x[i] = Math.abs(R[i][i]) > 1e-14 ? s / R[i][i] : 0;
  }
  return x;
}

/**
 * Solve least squares min ||A * b - y||_2 using QR basis of A.
 * Returns { beta, residuals, fitted, rss, Q, R, rank, keptCols, droppedCols, XtXinv }.
 */
function solveOLSQR(A, y) {
  const n = y.length;
  const basis = buildOrthonormalBasis(A);
  const { Q, R, rank, keptCols, droppedCols } = basis;
  const Qty = crossProdVec(Q, y);
  const betaKept = backSubstitute(R, Qty);

  const fitted = multiplyMatVec(Q, Qty);
  const residuals = new Array(n);
  let rss = 0;
  for (let i = 0; i < n; i++) {
    residuals[i] = y[i] - fitted[i];
    rss += residuals[i] * residuals[i];
  }

  // (R' R)^{-1} = R^{-1} (R^{-1})'
  const Rinv = invertSquare(R, 1e-13);
  const XtXinv = Rinv ? multiplyMat(Rinv, transposeMat(Rinv)) : symmetricPinverse(crossProdMat(A));

  return { betaKept, residuals, fitted, rss, Q, R, rank, keptCols, droppedCols, XtXinv };
}

/* ==========================================================================
 * 2. REUSABLE VCE ENGINE (Conventional, HC0-HC3, HAC Newey-West, Cluster)
 * ========================================================================== */

/**
 * Compute automatic Newey-West Bartlett lag (Newey & West 1994 / EViews / STATA plug-in).
 */
export function computeAutoHacLag(n) {
  if (n <= 4) return 0;
  return Math.max(1, Math.floor(4 * Math.pow(n / 100, 2 / 9)));
}

/**
 * Reusable Sandwich / Robust / HAC / Cluster VCE calculator.
 * Works for OLS (Xhat = X), 2SLS (Xhat = P_Z X), and Panel/GLM models.
 *
 * @param {number[][]} Xhat    - n x k bread design matrix (X for OLS, P_Z X for 2SLS)
 * @param {number[]}   u       - n x 1 structural residuals (weighted if WLS)
 * @param {number[][]} breadInv - k x k matrix (Xhat' Xhat)^{-1}
 * @param {object}     opts    - { vceType, smallSample, hacLag, clusterIds }
 * @returns {object}           - { vce, sigma2, dfResid, nClusters, hacLagUsed, scaleFactor }
 */
export function computeIvVce(Xhat, u, breadInv, opts = {}) {
  const n = u.length;
  const k = breadInv.length;
  const vceType = opts.vceType || "conventional";
  const smallSample = opts.smallSample !== false;
  const dfModel = Math.max(1, n - k);
  const rss = vecDot(u, u);
  const sigma2 = rss / (smallSample ? dfModel : n);

  if (vceType === "conventional") {
    const vce = breadInv.map((row) => row.map((v) => v * sigma2));
    return {
      vce,
      sigma2,
      dfResid: dfModel,
      nClusters: null,
      hacLagUsed: null,
      scaleFactor: smallSample ? n / dfModel : 1
    };
  }

  // Cluster-Robust VCE
  if (vceType === "cluster") {
    const clusterIds = opts.clusterIds || [];
    const clusterMap = new Map();
    for (let i = 0; i < n; i++) {
      const key = String(clusterIds[i]);
      let acc = clusterMap.get(key);
      if (!acc) {
        acc = new Array(k).fill(0);
        clusterMap.set(key, acc);
      }
      const ui = u[i];
      const xi = Xhat[i];
      for (let j = 0; j < k; j++) acc[j] += xi[j] * ui;
    }

    const G = clusterMap.size;
    const meat = createZeros(k, k);
    for (const s of clusterMap.values()) {
      for (let a = 0; a < k; a++) {
        for (let b = 0; b < k; b++) meat[a][b] += s[a] * s[b];
      }
    }

    const gFactor = G > 1 ? G / (G - 1) : 1;
    const scaleFactor = smallSample
      ? gFactor * ((n - 1) / dfModel)
      : gFactor;

    const scaledMeat = meat.map((row) => row.map((v) => v * scaleFactor));
    const vce = multiplyMat(multiplyMat(breadInv, scaledMeat), breadInv);

    return {
      vce,
      sigma2,
      dfResid: Math.max(1, G - 1),
      nClusters: G,
      hacLagUsed: null,
      scaleFactor
    };
  }

  // HAC Newey-West (Bartlett Kernel)
  if (vceType === "hac") {
    const lag = opts.hacLag && opts.hacLag > 0
      ? Math.min(Math.floor(opts.hacLag), n - 1)
      : computeAutoHacLag(n);

    // Score vectors e_t = xhat_t * u_t
    const E = new Array(n);
    for (let t = 0; t < n; t++) {
      const ut = u[t];
      const xt = Xhat[t];
      const et = new Array(k);
      for (let j = 0; j < k; j++) et[j] = xt[j] * ut;
      E[t] = et;
    }

    const meat = createZeros(k, k);
    // Lag 0
    for (let t = 0; t < n; t++) {
      const et = E[t];
      for (let a = 0; a < k; a++) {
        for (let b = 0; b < k; b++) meat[a][b] += et[a] * et[b];
      }
    }
    // Lags 1..lag
    for (let l = 1; l <= lag; l++) {
      const w = 1 - l / (lag + 1);
      for (let t = l; t < n; t++) {
        const et = E[t];
        const el = E[t - l];
        for (let a = 0; a < k; a++) {
          for (let b = 0; b < k; b++) {
            meat[a][b] += w * (et[a] * el[b] + el[a] * et[b]);
          }
        }
      }
    }

    const scaleFactor = smallSample ? n / dfModel : 1;
    const scaledMeat = meat.map((row) => row.map((v) => v * scaleFactor));
    const vce = multiplyMat(multiplyMat(breadInv, scaledMeat), breadInv);

    return {
      vce,
      sigma2,
      dfResid: dfModel,
      nClusters: null,
      hacLagUsed: lag,
      scaleFactor
    };
  }

  // Heteroskedasticity-Robust HC0 / HC1 / HC2 / HC3
  let leverages = null;
  if (vceType === "hc2" || vceType === "hc3") {
    leverages = new Array(n);
    for (let i = 0; i < n; i++) {
      const xi = Xhat[i];
      let h = 0;
      for (let a = 0; a < k; a++) {
        let s = 0;
        for (let b = 0; b < k; b++) s += breadInv[a][b] * xi[b];
        h += xi[a] * s;
      }
      leverages[i] = Math.min(Math.max(h, 0), 1 - 1e-8);
    }
  }

  const hc1Factor = vceType === "hc1" ? n / dfModel : 1;
  const meat = createZeros(k, k);
  for (let i = 0; i < n; i++) {
    let w = hc1Factor;
    if (vceType === "hc2") w = 1 / (1 - leverages[i]);
    else if (vceType === "hc3") {
      const d = 1 - leverages[i];
      w = 1 / (d * d);
    }
    const factor = w * u[i] * u[i];
    const xi = Xhat[i];
    for (let a = 0; a < k; a++) {
      const fa = factor * xi[a];
      for (let b = 0; b < k; b++) meat[a][b] += fa * xi[b];
    }
  }

  const vce = multiplyMat(multiplyMat(breadInv, meat), breadInv);
  return {
    vce,
    sigma2,
    dfResid: dfModel,
    nClusters: null,
    hacLagUsed: null,
    scaleFactor: hc1Factor
  };
}

/**
 * Compute L x L moment covariance matrix S = (1/n) * Omega for GMM
 * given n x L orthonormal instrument matrix QZ and residuals u.
 */
function computeMomentCovarianceS(QZ, u, opts = {}) {
  const n = u.length;
  const L = QZ[0].length;
  const vceType = opts.vceType || "hc0";

  if (vceType === "cluster" && opts.clusterIds) {
    const clusterMap = new Map();
    for (let i = 0; i < n; i++) {
      const key = String(opts.clusterIds[i]);
      let acc = clusterMap.get(key);
      if (!acc) {
        acc = new Array(L).fill(0);
        clusterMap.set(key, acc);
      }
      const ui = u[i];
      const qi = QZ[i];
      for (let j = 0; j < L; j++) acc[j] += qi[j] * ui;
    }
    const S = createZeros(L, L);
    for (const s of clusterMap.values()) {
      for (let a = 0; a < L; a++) {
        for (let b = 0; b < L; b++) S[a][b] += s[a] * s[b];
      }
    }
    return {
      S: S.map((row) => row.map((v) => v / n)),
      nClusters: clusterMap.size,
      hacLagUsed: null
    };
  }

  if (vceType === "hac") {
    const lag = opts.hacLag && opts.hacLag > 0
      ? Math.min(Math.floor(opts.hacLag), n - 1)
      : computeAutoHacLag(n);
    const G = new Array(n);
    for (let t = 0; t < n; t++) {
      const ut = u[t];
      const qt = QZ[t];
      const gt = new Array(L);
      for (let j = 0; j < L; j++) gt[j] = qt[j] * ut;
      G[t] = gt;
    }
    const S = createZeros(L, L);
    for (let t = 0; t < n; t++) {
      const gt = G[t];
      for (let a = 0; a < L; a++) {
        for (let b = 0; b < L; b++) S[a][b] += gt[a] * gt[b];
      }
    }
    for (let l = 1; l <= lag; l++) {
      const w = 1 - l / (lag + 1);
      for (let t = l; t < n; t++) {
        const gt = G[t];
        const gl = G[t - l];
        for (let a = 0; a < L; a++) {
          for (let b = 0; b < L; b++) {
            S[a][b] += w * (gt[a] * gl[b] + gl[a] * gt[b]);
          }
        }
      }
    }
    return {
      S: S.map((row) => row.map((v) => v / n)),
      nClusters: null,
      hacLagUsed: lag
    };
  }

  // Default for 2-step efficient GMM: Heteroskedasticity-robust (White HC0)
  const S = createZeros(L, L);
  for (let i = 0; i < n; i++) {
    const u2 = u[i] * u[i];
    const qi = QZ[i];
    for (let a = 0; a < L; a++) {
      const fa = u2 * qi[a];
      for (let b = 0; b < L; b++) S[a][b] += fa * qi[b];
    }
  }
  return {
    S: S.map((row) => row.map((v) => v / n)),
    nClusters: null,
    hacLagUsed: null
  };
}

/* ==========================================================================
 * 3. STOCK & YOGO (2005) CRITICAL VALUES TABLE
 *    Table 5.1 (2SLS Relative Bias) & Table 5.2 (2SLS / LIML Size Distortion)
 * ========================================================================== */

const SY_2SLS_BIAS = {
  // m = 1 endogenous regressor, keyed by excluded instrument count q (3..30)
  1: {
    3: [13.91, 9.08, 6.46, 5.39],
    4: [16.85, 10.27, 6.71, 5.34],
    5: [18.37, 10.83, 6.77, 5.25],
    6: [19.28, 11.12, 6.76, 5.15],
    7: [19.86, 11.29, 6.73, 5.07],
    8: [20.25, 11.39, 6.69, 4.99],
    9: [20.53, 11.46, 6.65, 4.92],
    10: [20.74, 11.49, 6.61, 4.86],
    12: [21.01, 11.52, 6.53, 4.75],
    15: [21.23, 11.51, 6.42, 4.62],
    20: [21.38, 11.45, 6.28, 4.47],
    25: [21.42, 11.38, 6.18, 4.36],
    30: [21.42, 11.32, 6.09, 4.29]
  },
  // m = 2 endogenous regressors, q >= 4
  2: {
    4: [11.04, 7.56, 5.57, 4.73],
    5: [13.97, 8.78, 5.91, 4.79],
    6: [15.72, 9.48, 6.08, 4.78],
    7: [16.88, 9.92, 6.16, 4.76],
    8: [17.70, 10.22, 6.20, 4.73],
    9: [18.30, 10.43, 6.22, 4.69],
    10: [18.76, 10.58, 6.23, 4.66],
    12: [19.40, 10.78, 6.22, 4.59],
    15: [19.95, 10.93, 6.19, 4.50],
    20: [20.41, 11.03, 6.12, 4.39],
    25: [20.61, 11.05, 6.05, 4.30],
    30: [20.71, 11.04, 5.99, 4.24]
  },
  // m = 3 endogenous regressors, q >= 5
  3: {
    5: [9.53, 6.61, 4.99, 4.30],
    6: [12.20, 7.77, 5.35, 4.40],
    7: [13.95, 8.50, 5.56, 4.44],
    8: [15.18, 9.01, 5.69, 4.46],
    9: [16.10, 9.37, 5.78, 4.46],
    10: [16.80, 9.64, 5.83, 4.45],
    12: [17.80, 10.01, 5.90, 4.42],
    15: [18.73, 10.33, 5.93, 4.37],
    20: [19.51, 10.58, 5.93, 4.29],
    25: [19.90, 10.69, 5.90, 4.22],
    30: [20.12, 10.74, 5.86, 4.17]
  }
};

const SY_2SLS_SIZE = {
  // [10%, 15%, 20%, 25%] nominal 5% Wald size distortion
  1: {
    1: [16.38, 8.96, 6.66, 5.53],
    2: [19.93, 11.59, 8.75, 7.25],
    3: [22.30, 12.83, 9.54, 7.80],
    4: [24.58, 13.96, 10.26, 8.31],
    5: [26.87, 15.09, 10.98, 8.84],
    6: [29.18, 16.23, 11.72, 9.38],
    7: [31.50, 17.38, 12.48, 9.93],
    8: [33.84, 18.54, 13.24, 10.50],
    9: [36.19, 19.71, 14.01, 11.07],
    10: [38.54, 20.88, 14.78, 11.65],
    12: [43.27, 23.24, 16.35, 12.82],
    15: [50.39, 26.80, 18.72, 14.60],
    20: [62.30, 32.77, 22.70, 17.60],
    25: [74.24, 38.77, 26.71, 20.61],
    30: [86.17, 44.78, 30.72, 23.65]
  },
  2: {
    2: [7.03, 4.58, 3.95, 3.63],
    3: [13.43, 8.18, 6.40, 5.45],
    4: [16.87, 9.93, 7.54, 6.28],
    5: [19.45, 11.22, 8.38, 6.89],
    6: [21.68, 12.33, 9.10, 7.42],
    7: [23.72, 13.34, 9.77, 7.91],
    8: [25.64, 14.31, 10.41, 8.39],
    9: [27.51, 15.24, 11.03, 8.85],
    10: [29.32, 16.16, 11.65, 9.31],
    12: [32.88, 17.95, 12.86, 10.22],
    15: [38.10, 20.61, 14.65, 11.58],
    20: [46.62, 24.96, 17.60, 13.81],
    25: [55.07, 29.29, 20.54, 16.04],
    30: [63.51, 33.65, 23.50, 18.30]
  }
};

const SY_LIML_SIZE = {
  1: {
    1: [16.38, 8.96, 6.66, 5.53],
    2: [8.68, 5.33, 4.42, 3.92],
    3: [6.46, 4.36, 3.69, 3.32],
    4: [5.44, 3.87, 3.30, 2.98],
    5: [4.84, 3.56, 3.05, 2.77],
    6: [4.45, 3.34, 2.87, 2.61],
    7: [4.18, 3.18, 2.73, 2.49],
    8: [3.97, 3.04, 2.63, 2.39],
    9: [3.81, 2.93, 2.54, 2.32],
    10: [3.68, 2.84, 2.46, 2.25],
    12: [3.50, 2.71, 2.35, 2.15],
    15: [3.31, 2.57, 2.23, 2.04],
    20: [3.14, 2.44, 2.11, 1.93],
    25: [3.04, 2.35, 2.04, 1.86],
    30: [3.00, 2.31, 1.99, 1.81]
  },
  2: {
    2: [7.03, 4.58, 3.95, 3.63],
    3: [5.44, 3.81, 3.32, 3.09],
    4: [4.72, 3.39, 2.99, 2.79],
    5: [4.06, 2.98, 2.67, 2.51],
    6: [3.65, 2.72, 2.45, 2.31],
    7: [3.43, 2.59, 2.34, 2.21],
    8: [3.26, 2.47, 2.24, 2.12],
    9: [3.14, 2.39, 2.17, 2.06],
    10: [3.04, 2.33, 2.11, 2.00],
    12: [2.89, 2.22, 2.02, 1.92],
    15: [2.75, 2.12, 1.93, 1.83],
    20: [2.62, 2.02, 1.84, 1.75],
    25: [2.54, 1.96, 1.78, 1.69],
    30: [2.50, 1.93, 1.75, 1.66]
  }
};

function lookupStockYogoRow(tableByM, m, q) {
  const byQ = tableByM[m];
  if (!byQ) return null;
  const keys = Object.keys(byQ).map(Number).sort((a, b) => a - b);
  if (q < keys[0]) return null;
  if (byQ[q]) return byQ[q];
  if (q >= keys[keys.length - 1]) return byQ[keys[keys.length - 1]];
  // Linear interpolation between nearest tabulated q values
  let lo = keys[0];
  let hi = keys[keys.length - 1];
  for (let i = 0; i < keys.length - 1; i++) {
    if (q >= keys[i] && q <= keys[i + 1]) {
      lo = keys[i];
      hi = keys[i + 1];
      break;
    }
  }
  const frac = (q - lo) / (hi - lo);
  return byQ[lo].map((v, idx) => v + frac * (byQ[hi][idx] - v));
}

export function getStockYogoCriticalValues(m, q) {
  return {
    tslsBias: lookupStockYogoRow(SY_2SLS_BIAS, m, q),
    tslsSize: lookupStockYogoRow(SY_2SLS_SIZE, m, q),
    limlSize: lookupStockYogoRow(SY_LIML_SIZE, m, q)
  };
}

/* ==========================================================================
 * 4. COEFFICIENT INFERENCE & MODEL FIT HELPERS
 * ========================================================================== */

function buildInferenceTable(names, beta, vce, opts) {
  const { smallSample, dfResid, ciLevel = 95, endogenousSet } = opts;
  const alpha = 1 - ciLevel / 100;
  const crit = smallSample
    ? studentTQuantile(1 - alpha / 2, dfResid)
    : normalQuantile(1 - alpha / 2);

  return names.map((term, i) => {
    const b = beta[i];
    const variance = vce[i][i];
    const se = variance > 0 ? Math.sqrt(variance) : NaN;
    const stat = se > 0 ? b / se : NaN;
    const p = Number.isFinite(stat)
      ? (smallSample
        ? studentTPValueTwoTailed(stat, dfResid)
        : 2 * (1 - normalCDF(Math.abs(stat))))
      : NaN;
    const ciLow = Number.isFinite(se) ? b - crit * se : NaN;
    const ciHigh = Number.isFinite(se) ? b + crit * se : NaN;
    return {
      term,
      role: term === "(Intercept)"
        ? "Intercept"
        : (endogenousSet && endogenousSet.has(term) ? "Endogenous" : "Exogenous"),
      b,
      se,
      stat,
      p,
      ciLow,
      ciHigh
    };
  });
}

function computeModelWaldTest(beta, vce, includeIntercept, smallSample, dfResid) {
  const k = beta.length;
  const slopeIndices = [];
  for (let i = 0; i < k; i++) {
    if (includeIntercept && i === 0) continue;
    slopeIndices.push(i);
  }
  const p = slopeIndices.length;
  if (p === 0) {
    return { stat: NaN, fStat: NaN, chi2Stat: NaN, df1: 0, df2: dfResid, p: NaN };
  }

  const bS = slopeIndices.map((idx) => beta[idx]);
  const Vss = slopeIndices.map((r) => slopeIndices.map((c) => vce[r][c]));
  const VssInv = symmetricPinverse(Vss);

  const tmp = multiplyMatVec(VssInv, bS);
  const waldChi2 = Math.max(0, vecDot(bS, tmp));
  const fStat = waldChi2 / p;

  if (smallSample) {
    return {
      type: "F",
      stat: fStat,
      fStat,
      chi2Stat: waldChi2,
      df1: p,
      df2: dfResid,
      p: fPValue(fStat, p, dfResid)
    };
  }
  return {
    type: "chi2",
    stat: waldChi2,
    fStat,
    chi2Stat: waldChi2,
    df1: p,
    df2: null,
    p: chiSquarePValue(waldChi2, p)
  };
}

function computeWeightedFitStats(yRaw, uWeighted, weights, includeIntercept, k, smallSample) {
  const n = yRaw.length;
  const rss = vecDot(uWeighted, uWeighted);

  let sumW = 0;
  let sumWY = 0;
  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    sumW += w;
    sumWY += w * yRaw[i];
  }
  const yMean = sumWY / sumW;

  let tss = 0;
  let tssUncentered = 0;
  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    const d = yRaw[i] - yMean;
    tss += w * d * d;
    tssUncentered += w * yRaw[i] * yRaw[i];
  }

  const denomTss = includeIntercept ? tss : tssUncentered;
  const r2 = denomTss > 0 ? 1 - rss / denomTss : NaN;
  const dfModel = Math.max(1, n - k);
  const adjFactor = includeIntercept ? (n - 1) / dfModel : n / dfModel;
  const adjR2 = Number.isFinite(r2) ? 1 - (1 - r2) * adjFactor : NaN;
  const rootMSE = Math.sqrt(rss / (smallSample ? dfModel : n));

  return { rss, tss: denomTss, r2, adjR2, rootMSE, yMean };
}

/* ==========================================================================
 * 5. FIRST-STAGE REGRESSIONS & WEAK INSTRUMENT / UNDERIDENTIFICATION TESTS
 * ========================================================================== */

function computeFirstStageDiagnostics(X1w, X2w, Z1w, QZ, zNames, endoNames, vceOpts) {
  const n = X1w.length;
  const m = endoNames.length;
  const k2 = X2w[0].length;
  const L = QZ[0].length;
  const qr = L - k2; // number of linearly independent excluded instruments

  // Full instrument matrix Z = [X2, Z1] reduced to QZ's kept columns is passed via Zfull
  // Build Zfull = [X2w, Z1w]
  const Zfull = new Array(n);
  for (let i = 0; i < n; i++) Zfull[i] = X2w[i].concat(Z1w[i]);

  const zBasis = buildOrthonormalBasis(Zfull);
  const keptZNames = zBasis.keptCols.map((idx) => zNames[idx]);
  const Zkept = new Array(n);
  for (let i = 0; i < n; i++) {
    Zkept[i] = zBasis.keptCols.map((idx) => Zfull[i][idx]);
  }

  // Indices of excluded instruments inside Zkept
  const exclIdxInKept = [];
  for (let j = 0; j < zBasis.keptCols.length; j++) {
    if (zBasis.keptCols[j] >= k2) exclIdxInKept.push(j);
  }
  const qEff = exclIdxInKept.length;

  // Orthonormal basis of X2 (for partialling out included exogenous)
  const x2Basis = k2 > 0 ? buildOrthonormalBasis(X2w) : { Q: createZeros(n, 0), rank: 0 };
  const A1 = residualizeMatrix(x2Basis.Q, X1w); // M_{X2} X1 (n x m)
  const Z1tilde = residualizeMatrix(x2Basis.Q, Z1w); // M_{X2} Z1 (n x q)
  const z1tBasis = buildOrthonormalBasis(Z1tilde);
  const A1Hat = projectMatrix(z1tBasis.Q, A1); // P_{\tilde{Z}_1} A1
  const A1Resid = residualizeMatrix(z1tBasis.Q, A1); // M_{\tilde{Z}_1} A1 = M_Z X1

  // Shea's Partial R2: diag((A1' A1)^{-1}) / diag((A1Hat' A1Hat)^{-1})
  const A1tA1Inv = symmetricPinverse(crossProdMat(A1));
  const A1HtA1HInv = symmetricPinverse(crossProdMat(A1Hat));

  const perEndogenous = [];
  const firstStageResids = createZeros(n, m);
  const firstStageFitted = createZeros(n, m);

  for (let j = 0; j < m; j++) {
    const x1j = new Array(n);
    for (let i = 0; i < n; i++) x1j[i] = X1w[i][j];

    const ols = solveOLSQR(Zkept, x1j);
    const vceInfo = computeIvVce(Zkept, ols.residuals, ols.XtXinv, {
      ...vceOpts,
      smallSample: true // First-stage F always uses finite-sample F df = (qEff, n - L) or (qEff, G - 1)
    });

    for (let i = 0; i < n; i++) {
      firstStageResids[i][j] = ols.residuals[i];
      firstStageFitted[i][j] = ols.fitted[i];
    }

    // R2 and Adj R2 of first-stage regression
    const hasIntercept = zNames.length > 0 && zNames[0] === "(Intercept)";
    const fitStats = computeWeightedFitStats(x1j, ols.residuals, null, hasIntercept, L, true);

    // Partial R2
    let ssA1 = 0;
    let ssA1Hat = 0;
    for (let i = 0; i < n; i++) {
      ssA1 += A1[i][j] * A1[i][j];
      ssA1Hat += A1Hat[i][j] * A1Hat[i][j];
    }
    const partialR2 = ssA1 > 0 ? Math.min(1, Math.max(0, ssA1Hat / ssA1)) : NaN;
    const adjPartialR2 = Number.isFinite(partialR2) && n > L
      ? 1 - (1 - partialR2) * ((n - k2) / (n - L))
      : NaN;

    // Shea's Partial R2
    const sheaDen = A1HtA1HInv[j][j];
    const sheaR2 = (m === 1)
      ? partialR2
      : (sheaDen > 0 ? Math.min(1, Math.max(0, A1tA1Inv[j][j] / sheaDen)) : NaN);
    const adjSheaR2 = Number.isFinite(sheaR2) && n > L
      ? 1 - (1 - sheaR2) * ((n - k2) / (n - L))
      : NaN;

    // Joint Wald F-test on excluded instruments (respecting chosen VCE!)
    let fStat = NaN;
    let fP = NaN;
    const df1 = qEff;
    const df2 = vceInfo.dfResid;
    if (qEff > 0 && df2 > 0) {
      if (vceOpts.vceType === "conventional") {
        // Exact conventional partial F = (partialR2 / qEff) / ((1 - partialR2) / (n - L))
        const denom = Math.max(1e-15, 1 - partialR2);
        fStat = (partialR2 / qEff) / (denom / (n - L));
      } else {
        const bExcl = exclIdxInKept.map((idx) => ols.betaKept[idx]);
        const Vexcl = exclIdxInKept.map((r) => exclIdxInKept.map((c) => vceInfo.vce[r][c]));
        const VexclInv = symmetricPinverse(Vexcl);
        const wald = Math.max(0, vecDot(bExcl, multiplyMatVec(VexclInv, bExcl)));
        fStat = wald / qEff;
      }
      fP = fPValue(fStat, df1, df2);
    }

    const coefRows = buildInferenceTable(keptZNames, ols.betaKept, vceInfo.vce, {
      smallSample: true,
      dfResid: df2,
      ciLevel: vceOpts.ciLevel || 95,
      endogenousSet: null
    }).map((row, idx) => ({
      ...row,
      role: zBasis.keptCols[idx] < k2
        ? (row.term === "(Intercept)" ? "Intercept" : "Included Exogenous")
        : "Excluded Instrument"
    }));

    perEndogenous.push({
      variable: endoNames[j],
      r2: fitStats.r2,
      adjR2: fitStats.adjR2,
      rootMSE: fitStats.rootMSE,
      partialR2,
      adjPartialR2,
      sheaR2,
      adjSheaR2,
      fStat,
      df1,
      df2,
      p: fP,
      robustF: vceOpts.vceType !== "conventional",
      coefficients: coefRows
    });
  }

  // Cragg-Donald Wald F & Anderson Canonical Correlation LM
  const Spp = crossProdMat(A1Hat);
  const Suu = crossProdMat(A1Resid);
  const genEigs = (m > 0 && qEff > 0) ? generalizedSymmetricEigenvalues(Spp, Suu) : [];
  const minEig = genEigs.length > 0 ? Math.max(0, genEigs[0]) : NaN;

  const craggDonaldF = (Number.isFinite(minEig) && qEff > 0 && n > L)
    ? ((n - L) / qEff) * minEig
    : NaN;

  // Squared minimum canonical correlation: r_min^2 = minEig / (1 + minEig)
  const rMinSq = Number.isFinite(minEig) ? minEig / (1 + minEig) : NaN;
  const underidDf = qEff - m + 1;
  const andersonLM = (Number.isFinite(rMinSq) && underidDf > 0) ? n * rMinSq : NaN;
  const andersonP = (Number.isFinite(andersonLM) && underidDf > 0)
    ? chiSquarePValue(andersonLM, underidDf)
    : NaN;

  const craggDonaldUnderidChi2 = (Number.isFinite(minEig) && underidDf > 0) ? n * minEig : NaN;
  const craggDonaldUnderidP = (Number.isFinite(craggDonaldUnderidChi2) && underidDf > 0)
    ? chiSquarePValue(craggDonaldUnderidChi2, underidDf)
    : NaN;

  const stockYogo = getStockYogoCriticalValues(m, qEff);

  return {
    perEndogenous,
    firstStageResids,
    firstStageFitted,
    craggDonaldF,
    minEigenvalue: minEig,
    andersonLM,
    andersonDf: underidDf,
    andersonP,
    craggDonaldUnderidChi2,
    craggDonaldUnderidP,
    qExcludedEffective: qEff,
    mEndogenous: m,
    stockYogo
  };
}

/* ==========================================================================
 * 6. ENDOGENEITY TESTS (Durbin, Wu-Hausman, Wooldridge Robust Score & F)
 * ========================================================================== */

function computeEndogeneityTests(yw, Xw, firstStageResids, vceOpts) {
  const n = yw.length;
  const k = Xw[0].length;
  const m = firstStageResids[0].length;
  const vceType = vceOpts.vceType || "conventional";

  // OLS of y on X (restricted under H0: exogenous)
  const olsRestricted = solveOLSQR(Xw, yw);
  const ssr0 = olsRestricted.rss;

  // Augmented regression: y on [X, V1_hat]
  const Xaug = new Array(n);
  for (let i = 0; i < n; i++) Xaug[i] = Xw[i].concat(firstStageResids[i]);
  const olsAug = solveOLSQR(Xaug, yw);
  const ssr1 = olsAug.rss;

  const dfF2 = n - olsAug.rank;
  const deltaSSR = Math.max(0, ssr0 - ssr1);

  if (vceType === "conventional") {
    // Durbin (score) chi2(m) = n * (SSR0 - SSR1) / SSR0
    const durbinChi2 = ssr0 > 0 ? n * (deltaSSR / ssr0) : NaN;
    const durbinP = Number.isFinite(durbinChi2) ? chiSquarePValue(durbinChi2, m) : NaN;

    // Wu-Hausman F(m, n - k - m)
    const whF = (ssr1 > 0 && dfF2 > 0) ? (deltaSSR / m) / (ssr1 / dfF2) : NaN;
    const whP = (Number.isFinite(whF) && dfF2 > 0) ? fPValue(whF, m, dfF2) : NaN;

    return {
      isRobust: false,
      scoreTest: {
        name: "Durbin (score)",
        statType: "chi2",
        stat: durbinChi2,
        df1: m,
        df2: null,
        p: durbinP
      },
      regTest: {
        name: "Wu-Hausman",
        statType: "F",
        stat: whF,
        df1: m,
        df2: dfF2,
        p: whP
      }
    };
  }

  // Robust / HAC / Cluster Case
  // 1. Robust Regression-Based F-test on V1_hat coefficients in augmented OLS
  const vceAug = computeIvVce(
    Xaug.map((row) => olsAug.keptCols.map((c) => row[c])),
    olsAug.residuals,
    olsAug.XtXinv,
    { ...vceOpts, smallSample: true }
  );

  // Locate coefficients belonging to firstStageResids (original column index >= k)
  const vIdxInKept = [];
  for (let j = 0; j < olsAug.keptCols.length; j++) {
    if (olsAug.keptCols[j] >= k) vIdxInKept.push(j);
  }
  let robF = NaN;
  let robFP = NaN;
  const robDf1 = vIdxInKept.length;
  const robDf2 = vceAug.dfResid;
  if (robDf1 > 0 && robDf2 > 0) {
    const bV = vIdxInKept.map((idx) => olsAug.betaKept[idx]);
    const Vvv = vIdxInKept.map((r) => vIdxInKept.map((c) => vceAug.vce[r][c]));
    const VvvInv = symmetricPinverse(Vvv);
    const wald = Math.max(0, vecDot(bV, multiplyMatVec(VvvInv, bV)));
    robF = wald / robDf1;
    robFP = fPValue(robF, robDf1, robDf2);
  }

  // 2. Wooldridge (1995) Robust Score chi2(m)
  // Residualize V1_hat on X -> Rhat = M_X * V1_hat (n x m)
  const Rhat = residualizeMatrix(olsRestricted.Q, firstStageResids);
  const eOls = olsRestricted.residuals;

  // Form score matrix P (n x m): P_ij = eOls_i * Rhat_ij
  const P = createZeros(n, m);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) P[i][j] = eOls[i] * Rhat[i][j];
  }

  const wooldridgeChi2 = computeRobustZeroMeanChi2(P, vceOpts);
  const wooldridgeP = Number.isFinite(wooldridgeChi2) ? chiSquarePValue(wooldridgeChi2, m) : NaN;

  return {
    isRobust: true,
    scoreTest: {
      name: "Wooldridge's robust score",
      statType: "chi2",
      stat: wooldridgeChi2,
      df1: m,
      df2: null,
      p: wooldridgeP
    },
    regTest: {
      name: "Robust regression-based",
      statType: "F",
      stat: robF,
      df1: robDf1,
      df2: robDf2,
      p: robFP
    }
  };
}

/**
 * Compute quadratic score chi2 = (sum p_i)' * Omega^{-1} * (sum p_i)
 * for n x q zero-mean score matrix P under HC, HAC, or Cluster covariance.
 */
function computeRobustZeroMeanChi2(P, vceOpts) {
  const n = P.length;
  const q = n > 0 ? P[0].length : 0;
  if (n === 0 || q === 0) return NaN;
  const vceType = vceOpts.vceType || "hc0";

  const sumP = new Array(q).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < q; j++) sumP[j] += P[i][j];
  }

  let Omega = createZeros(q, q);
  if (vceType === "cluster" && vceOpts.clusterIds) {
    const cMap = new Map();
    for (let i = 0; i < n; i++) {
      const key = String(vceOpts.clusterIds[i]);
      let acc = cMap.get(key);
      if (!acc) {
        acc = new Array(q).fill(0);
        cMap.set(key, acc);
      }
      for (let j = 0; j < q; j++) acc[j] += P[i][j];
    }
    for (const s of cMap.values()) {
      for (let a = 0; a < q; a++) {
        for (let b = 0; b < q; b++) Omega[a][b] += s[a] * s[b];
      }
    }
  } else if (vceType === "hac") {
    const lag = vceOpts.hacLag && vceOpts.hacLag > 0
      ? Math.min(Math.floor(vceOpts.hacLag), n - 1)
      : computeAutoHacLag(n);
    for (let t = 0; t < n; t++) {
      for (let a = 0; a < q; a++) {
        for (let b = 0; b < q; b++) Omega[a][b] += P[t][a] * P[t][b];
      }
    }
    for (let l = 1; l <= lag; l++) {
      const w = 1 - l / (lag + 1);
      for (let t = l; t < n; t++) {
        for (let a = 0; a < q; a++) {
          for (let b = 0; b < q; b++) {
            Omega[a][b] += w * (P[t][a] * P[t - l][b] + P[t - l][a] * P[t][b]);
          }
        }
      }
    }
  } else {
    // HC
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < q; a++) {
        for (let b = 0; b < q; b++) Omega[a][b] += P[i][a] * P[i][b];
      }
    }
  }

  const OmegaInv = symmetricPinverse(Omega);
  return Math.max(0, vecDot(sumP, multiplyMatVec(OmegaInv, sumP)));
}

/* ==========================================================================
 * 7. OVERIDENTIFYING RESTRICTIONS TESTS
 * ========================================================================== */

function computeOveridTests({
  estimator,
  u,
  QZ,
  Xhat,
  L,
  k,
  kappaLiml,
  hansenJ,
  vceOpts
}) {
  const n = u.length;
  const df = L - k;
  if (df <= 0) {
    return {
      applicable: false,
      df: 0,
      tests: []
    };
  }

  // Two-Step GMM -> Hansen's J
  if (estimator === "gmm") {
    const stat = Math.max(0, hansenJ);
    return {
      applicable: true,
      df,
      tests: [
        {
          name: "Hansen's J",
          statType: "chi2",
          stat,
          df1: df,
          df2: null,
          p: chiSquarePValue(stat, df)
        }
      ]
    };
  }

  // LIML / Fuller -> Anderson-Rubin chi2 & Basmann F
  if (estimator === "liml" || estimator === "fuller") {
    const kap = Math.max(1, kappaLiml);
    const arChi2 = n * Math.log(kap);
    const arP = chiSquarePValue(arChi2, df);
    const df2 = n - L;
    const basmannF = df2 > 0 ? (kap - 1) * (df2 / df) : NaN;
    const basmannP = (Number.isFinite(basmannF) && df2 > 0) ? fPValue(basmannF, df, df2) : NaN;

    return {
      applicable: true,
      df,
      tests: [
        {
          name: "Anderson-Rubin",
          statType: "chi2",
          stat: arChi2,
          df1: df,
          df2: null,
          p: arP
        },
        {
          name: "Basmann",
          statType: "F",
          stat: basmannF,
          df1: df,
          df2,
          p: basmannP
        }
      ]
    };
  }

  // 2SLS
  const vceType = vceOpts.vceType || "conventional";
  if (vceType === "conventional") {
    const Qtu = crossProdVec(QZ, u);
    const uPzu = vecDot(Qtu, Qtu);
    const utu = vecDot(u, u);
    const uMzu = Math.max(1e-15, utu - uPzu);

    const sargan = utu > 0 ? n * (uPzu / utu) : NaN;
    const sarganP = Number.isFinite(sargan) ? chiSquarePValue(sargan, df) : NaN;

    const basmann = (n > L && uMzu > 0) ? (n - L) * (uPzu / uMzu) : NaN;
    const basmannP = Number.isFinite(basmann) ? chiSquarePValue(basmann, df) : NaN;

    return {
      applicable: true,
      df,
      tests: [
        {
          name: "Sargan (score)",
          statType: "chi2",
          stat: sargan,
          df1: df,
          df2: null,
          p: sarganP
        },
        {
          name: "Basmann",
          statType: "chi2",
          stat: basmann,
          df1: df,
          df2: null,
          p: basmannP
        }
      ]
    };
  }

  // Robust / HAC / Cluster 2SLS -> Wooldridge (1995) Robust Score Overid Test
  // Find orthonormal basis Q_perp (n x df) of col(Z) orthogonal to col(Xhat)
  const xhatBasis = buildOrthonormalBasis(Xhat);
  const Zortho = residualizeMatrix(xhatBasis.Q, QZ);
  const orthoBasis = buildOrthonormalBasis(Zortho);
  const Qperp = orthoBasis.Q;
  const dfEff = orthoBasis.rank;

  if (dfEff === 0) {
    return { applicable: false, df: 0, tests: [] };
  }

  const M = createZeros(n, dfEff);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < dfEff; j++) M[i][j] = u[i] * Qperp[i][j];
  }

  const scoreChi2 = computeRobustZeroMeanChi2(M, vceOpts);
  const scoreP = Number.isFinite(scoreChi2) ? chiSquarePValue(scoreChi2, dfEff) : NaN;

  return {
    applicable: true,
    df: dfEff,
    tests: [
      {
        name: "Wooldridge's robust score",
        statType: "chi2",
        stat: scoreChi2,
        df1: dfEff,
        df2: null,
        p: scoreP
      }
    ]
  };
}

/* ==========================================================================
 * 8. PAGAN-HALL (1983) IV HETEROSKEDASTICITY TEST
 * ========================================================================== */

function computePaganHallTests(u, Zfull, fittedIV, includeIntercept) {
  const n = u.length;
  const u2 = u.map((v) => v * v);
  const meanU2 = u2.reduce((a, b) => a + b, 0) / n;
  let tssU2 = 0;
  for (let i = 0; i < n; i++) {
    const d = u2[i] - meanU2;
    tssU2 += d * d;
  }

  // Test 1: Pagan-Hall (All instruments Z + constant)
  const Ztest = includeIntercept
    ? Zfull
    : Zfull.map((row) => [1].concat(row));
  const olsZ = solveOLSQR(Ztest, u2);
  const dfZ = Math.max(1, olsZ.rank - 1);
  const r2Z = tssU2 > 0 ? Math.max(0, 1 - olsZ.rss / tssU2) : 0;
  const phZStat = n * r2Z;
  const phZP = chiSquarePValue(phZStat, dfZ);

  // Test 2: Pagan-Hall Levels (IV predicted values yHat, yHat^2)
  const YhatMat = fittedIV.map((yh) => [1, yh, yh * yh]);
  const olsY = solveOLSQR(YhatMat, u2);
  const dfY = Math.max(1, olsY.rank - 1);
  const r2Y = tssU2 > 0 ? Math.max(0, 1 - olsY.rss / tssU2) : 0;
  const phYStat = n * r2Y;
  const phYP = chiSquarePValue(phYStat, dfY);

  return [
    {
      name: "Pagan-Hall (All Instruments)",
      stat: phZStat,
      df: dfZ,
      p: phZP
    },
    {
      name: "Pagan-Hall (IV Fitted Levels & Squares)",
      stat: phYStat,
      df: dfY,
      p: phYP
    }
  ];
}

/* ==========================================================================
 * 9. MAIN MASTER ENGINE: fitIvModel()
 * ========================================================================== */

/**
 * Fit an Instrumental Variables model (2SLS, LIML, Fuller-k, or 2-Step GMM).
 *
 * @param {object} data
 *   - y: number[] (n)
 *   - endogenous: number[][] (n x m)
 *   - instruments: number[][] (n x q)
 *   - exogenous: number[][] (n x pExo, may be n x 0)
 *   - weights: number[] | null
 *   - clusterIds: (string|number)[] | null
 *   - names: { dependent, endogenous[], instruments[], exogenous[] }
 * @param {object} config
 *   - estimator: "2sls" | "liml" | "fuller" | "gmm"
 *   - fullerAlpha: number (default 1)
 *   - includeIntercept: boolean (default true)
 *   - vceType: "conventional" | "hc0" | "hc1" | "hc2" | "hc3" | "hac" | "cluster"
 *   - hacLag: number (0 = auto)
 *   - smallSample: boolean (true = t & F / df = n-k; false = z & Wald chi2)
 *   - ciLevel: number (default 95)
 */
export function fitIvModel(data, config = {}) {
  const {
    y,
    endogenous,
    instruments,
    exogenous = [],
    weights = null,
    clusterIds = null,
    names
  } = data;

  const estimator = config.estimator || "2sls";
  const fullerAlpha = Number.isFinite(config.fullerAlpha) ? config.fullerAlpha : 1;
  const includeIntercept = config.includeIntercept !== false;
  const vceType = config.vceType || "conventional";
  const hacLag = Number.isFinite(config.hacLag) ? config.hacLag : 0;
  const smallSample = config.smallSample !== false;
  const ciLevel = Number.isFinite(config.ciLevel) ? config.ciLevel : 95;

  const n = y.length;
  const m = names.endogenous.length;
  const pExo = names.exogenous.length;
  const qExcl = names.instruments.length;

  // Weight square roots (WLS / W2SLS)
  const sqrtW = weights ? weights.map((w) => Math.sqrt(w)) : null;
  const yw = new Array(n);
  for (let i = 0; i < n; i++) yw[i] = sqrtW ? sqrtW[i] * y[i] : y[i];

  // Build X2 (included exogenous + optional intercept)
  const x2Names = (includeIntercept ? ["(Intercept)"] : []).concat(names.exogenous);
  const k2 = x2Names.length;
  const X2w = new Array(n);
  const X2raw = new Array(n);
  for (let i = 0; i < n; i++) {
    const sw = sqrtW ? sqrtW[i] : 1;
    const rawRow = [];
    const wRow = [];
    if (includeIntercept) {
      rawRow.push(1);
      wRow.push(sw);
    }
    for (let j = 0; j < pExo; j++) {
      const val = exogenous[i][j];
      rawRow.push(val);
      wRow.push(sw * val);
    }
    X2raw[i] = rawRow;
    X2w[i] = wRow;
  }

  // Build X1 (endogenous)
  const X1w = new Array(n);
  const X1raw = new Array(n);
  for (let i = 0; i < n; i++) {
    const sw = sqrtW ? sqrtW[i] : 1;
    const rawRow = new Array(m);
    const wRow = new Array(m);
    for (let j = 0; j < m; j++) {
      rawRow[j] = endogenous[i][j];
      wRow[j] = sw * endogenous[i][j];
    }
    X1raw[i] = rawRow;
    X1w[i] = wRow;
  }

  // Build Z1 (excluded instruments)
  const Z1w = new Array(n);
  for (let i = 0; i < n; i++) {
    const sw = sqrtW ? sqrtW[i] : 1;
    const wRow = new Array(qExcl);
    for (let j = 0; j < qExcl; j++) wRow[j] = sw * instruments[i][j];
    Z1w[i] = wRow;
  }

  // Structural regressor order: [(Intercept)?, ...Endogenous, ...Exogenous]
  const xNamesAll = (includeIntercept ? ["(Intercept)"] : [])
    .concat(names.endogenous, names.exogenous);
  const XwAll = new Array(n);
  const XrawAll = new Array(n);
  for (let i = 0; i < n; i++) {
    const sw = sqrtW ? sqrtW[i] : 1;
    const rawRow = [];
    const wRow = [];
    if (includeIntercept) {
      rawRow.push(1);
      wRow.push(sw);
    }
    for (let j = 0; j < m; j++) {
      rawRow.push(X1raw[i][j]);
      wRow.push(X1w[i][j]);
    }
    for (let j = 0; j < pExo; j++) {
      rawRow.push(exogenous[i][j]);
      wRow.push(sw * exogenous[i][j]);
    }
    XrawAll[i] = rawRow;
    XwAll[i] = wRow;
  }

  // Full instrument matrix Z = [X2, Z1]
  const zNamesAll = x2Names.concat(names.instruments);
  const ZwAll = new Array(n);
  for (let i = 0; i < n; i++) ZwAll[i] = X2w[i].concat(Z1w[i]);

  // Rank-revealing QR on Z
  const zBasis = buildOrthonormalBasis(ZwAll);
  const QZ = zBasis.Q;
  const L = zBasis.rank;
  const droppedInstruments = zBasis.droppedCols.map((idx) => zNamesAll[idx]);

  // Rank-revealing QR on X
  const xBasis = buildOrthonormalBasis(XwAll);
  const k = xBasis.rank;
  const droppedRegressors = xBasis.droppedCols.map((idx) => xNamesAll[idx]);
  const xNames = xBasis.keptCols.map((idx) => xNamesAll[idx]);
  const Xw = XwAll.map((row) => xBasis.keptCols.map((c) => row[c]));
  const Xraw = XrawAll.map((row) => xBasis.keptCols.map((c) => row[c]));

  if (L < k) {
    throw new Error(
      `Model is underidentified after collinearity check: instrument rank (${L}) is less than regressor rank (${k}).`
    );
  }
  if (n <= L) {
    throw new Error(
      `Insufficient observations (N = ${n}) relative to instrument rank (L = ${L}).`
    );
  }

  // Project X onto Z: Xhat = QZ * A, where A = QZ' * Xw (L x k)
  const A = crossProdMat(QZ, Xw);
  const bProj = crossProdVec(QZ, yw);
  const Xhat = multiplyMat(QZ, A);

  // Check Rank Condition: rank(P_Z X) must equal k
  const aBasis = buildOrthonormalBasis(A);
  if (aBasis.rank < k) {
    throw new Error(
      `Rank condition violated: projected regressor matrix P_Z X is rank-deficient (rank ${aBasis.rank} < ${k}). Instruments may be collinear or uncorrelated with endogenous regressors.`
    );
  }

  // 2SLS Solution via QR of A: min ||A * beta - bProj||
  const Qtb = crossProdVec(aBasis.Q, bProj);
  const beta2sls = backSubstitute(aBasis.R, Qtb);
  const RinvA = invertSquare(aBasis.R, 1e-13);
  const XtPzXInv = RinvA
    ? multiplyMat(RinvA, transposeMat(RinvA))
    : symmetricPinverse(crossProdMat(A));

  // Choose Estimator
  let beta = beta2sls;
  let kappaLiml = 1;
  let kappaUsed = 1;
  let hansenJ = 0;
  let gmmVceResult = null;
  let effectiveVceType = vceType;

  if (estimator === "liml" || estimator === "fuller") {
    // Build Y_liml = [yw, X1w] (n x (1 + m))
    const Yliml = new Array(n);
    for (let i = 0; i < n; i++) Yliml[i] = [yw[i]].concat(X1w[i]);

    const x2Basis = k2 > 0 ? buildOrthonormalBasis(X2w) : { Q: createZeros(n, 0), rank: 0 };
    const YmX2 = residualizeMatrix(x2Basis.Q, Yliml);
    const YmZ = residualizeMatrix(QZ, Yliml);

    const W1 = crossProdMat(YmX2);
    const W0 = crossProdMat(YmZ);
    const eigs = generalizedSymmetricEigenvalues(W1, W0);
    kappaLiml = eigs.length > 0 ? Math.max(1, eigs[0]) : 1;

    kappaUsed = estimator === "fuller"
      ? kappaLiml - fullerAlpha / (n - L)
      : kappaLiml;

    // k-class normal equations: [X' P_Z X + (1 - kappa) X' M_Z X] beta = X' P_Z y + (1 - kappa) X' M_Z y
    const XmZ = residualizeMatrix(QZ, Xw);
    const ymZ = residualizeVector(QZ, yw);
    const XtPzX = crossProdMat(A);
    const XtMzX = crossProdMat(XmZ);
    const XtPzy = crossProdVec(A, bProj);
    const XtMzy = crossProdVec(XmZ, ymZ);

    const Hk = createZeros(k, k);
    const rhsK = new Array(k).fill(0);
    const cMz = 1 - kappaUsed;
    for (let r = 0; r < k; r++) {
      rhsK[r] = XtPzy[r] + cMz * XtMzy[r];
      for (let c = 0; c < k; c++) {
        Hk[r][c] = XtPzX[r][c] + cMz * XtMzX[r][c];
      }
    }
    const HkInv = symmetricPinverse(Hk);
    beta = multiplyMatVec(HkInv, rhsK);
  } else if (estimator === "gmm") {
    // Step 1 residuals from 2SLS
    const u1 = new Array(n);
    for (let i = 0; i < n; i++) u1[i] = yw[i] - vecDot(Xw[i], beta2sls);

    // For 2-step efficient GMM, if user left VCE at "conventional", use White HC0 moment weighting
    effectiveVceType = vceType === "conventional" ? "hc0" : vceType;

    const s1Info = computeMomentCovarianceS(QZ, u1, {
      vceType: effectiveVceType,
      hacLag,
      clusterIds
    });
    const W1 = symmetricPinverse(s1Info.S);

    // Step 2 GMM: beta = (A' W1 A)^{-1} (A' W1 bProj)
    const AtW1 = multiplyMat(transposeMat(A), W1);
    const AtW1A = multiplyMat(AtW1, A);
    const AtW1AInv = symmetricPinverse(AtW1A);
    const AtW1b = multiplyMatVec(AtW1, bProj);
    beta = multiplyMatVec(AtW1AInv, AtW1b);

    // Step 2 residuals
    const u2 = new Array(n);
    for (let i = 0; i < n; i++) u2[i] = yw[i] - vecDot(Xw[i], beta);

    // Hansen's J = n * g2' * W1 * g2 where g2 = (1/n) QZ' u2
    const Qtu2 = crossProdVec(QZ, u2);
    const g2 = Qtu2.map((v) => v / n);
    hansenJ = Math.max(0, n * vecDot(g2, multiplyMatVec(W1, g2)));

    // Step 2 VCE using updated S2
    const s2Info = computeMomentCovarianceS(QZ, u2, {
      vceType: effectiveVceType,
      hacLag,
      clusterIds
    });

    // Sandwich: n * (A' W1 A)^{-1} * (A' W1 S2 W1 A) * (A' W1 A)^{-1}
    // Note: since G = (1/n) A, (1/n)(G' W G)^{-1}(G' W S2 W G)(G' W G)^{-1} = n * (A' W A)^{-1}(A' W S2 W A)(A' W A)^{-1}
    const mid = multiplyMat(multiplyMat(AtW1, s2Info.S), transposeMat(AtW1));
    let rawVce = multiplyMat(multiplyMat(AtW1AInv, mid), AtW1AInv)
      .map((row) => row.map((v) => v * n));

    const dfModel = Math.max(1, n - k);
    let dfResid = dfModel;
    let scaleFactor = 1;
    if (effectiveVceType === "cluster" && s2Info.nClusters) {
      const G = s2Info.nClusters;
      const gFactor = G > 1 ? G / (G - 1) : 1;
      scaleFactor = smallSample ? gFactor * ((n - 1) / dfModel) : gFactor;
      dfResid = Math.max(1, G - 1);
    } else if (smallSample) {
      scaleFactor = n / dfModel;
    }

    if (scaleFactor !== 1) {
      rawVce = rawVce.map((row) => row.map((v) => v * scaleFactor));
    }

    const rss2 = vecDot(u2, u2);
    gmmVceResult = {
      vce: rawVce,
      sigma2: rss2 / (smallSample ? dfModel : n),
      dfResid,
      nClusters: s2Info.nClusters,
      hacLagUsed: s2Info.hacLagUsed,
      scaleFactor
    };
  }

  // Structural fitted values & residuals (both raw & weighted)
  const fittedRaw = new Array(n);
  const residualsRaw = new Array(n);
  const residualsWeighted = new Array(n);
  for (let i = 0; i < n; i++) {
    const yh = vecDot(Xraw[i], beta);
    fittedRaw[i] = yh;
    residualsRaw[i] = y[i] - yh;
    residualsWeighted[i] = sqrtW ? sqrtW[i] * residualsRaw[i] : residualsRaw[i];
  }

  // Compute VCE (2SLS / LIML / Fuller use computeIvVce; GMM uses gmmVceResult)
  const vceOpts = {
    vceType: effectiveVceType,
    smallSample,
    hacLag,
    clusterIds,
    ciLevel
  };

  const vceResult = gmmVceResult || computeIvVce(Xhat, residualsWeighted, XtPzXInv, vceOpts);

  const endogenousSet = new Set(names.endogenous);
  const coefficients = buildInferenceTable(xNames, beta, vceResult.vce, {
    smallSample,
    dfResid: vceResult.dfResid,
    ciLevel,
    endogenousSet
  });

  const modelTest = computeModelWaldTest(
    beta,
    vceResult.vce,
    includeIntercept && xNames[0] === "(Intercept)",
    smallSample,
    vceResult.dfResid
  );

  const fit = computeWeightedFitStats(
    y,
    residualsWeighted,
    weights,
    includeIntercept && xNames[0] === "(Intercept)",
    k,
    smallSample
  );

  // First-Stage & Weak Instrument Diagnostics
  const firstStage = computeFirstStageDiagnostics(
    X1w,
    X2w,
    Z1w,
    QZ,
    zNamesAll,
    names.endogenous,
    vceOpts
  );

  // Endogeneity Tests
  const endogeneity = computeEndogeneityTests(
    yw,
    Xw,
    firstStage.firstStageResids,
    vceOpts
  );

  // Overidentifying Restrictions Tests
  const overid = computeOveridTests({
    estimator,
    u: residualsWeighted,
    QZ,
    Xhat,
    L,
    k,
    kappaLiml,
    hansenJ,
    vceOpts
  });

  // Pagan-Hall IV Heteroskedasticity Tests
  const paganHall = computePaganHallTests(
    residualsWeighted,
    ZwAll,
    fittedRaw,
    includeIntercept
  );

  // Matched OLS Baseline for Comparison Table
  const olsSol = solveOLSQR(Xw, yw);
  const olsVce = computeIvVce(Xw, olsSol.residuals, olsSol.XtXinv, vceOpts);
  const olsCoefficients = buildInferenceTable(xNames, olsSol.betaKept, olsVce.vce, {
    smallSample,
    dfResid: olsVce.dfResid,
    ciLevel,
    endogenousSet
  });
  const olsFit = computeWeightedFitStats(
    y,
    olsSol.residuals,
    weights,
    includeIntercept && xNames[0] === "(Intercept)",
    k,
    smallSample
  );

  return {
    meta: {
      estimator,
      fullerAlpha: estimator === "fuller" ? fullerAlpha : null,
      kappaLiml: (estimator === "liml" || estimator === "fuller") ? kappaLiml : null,
      kappaUsed: (estimator === "liml" || estimator === "fuller") ? kappaUsed : null,
      vceType: effectiveVceType,
      requestedVceType: vceType,
      smallSample,
      includeIntercept,
      ciLevel,
      n,
      k,
      instrumentRank: L,
      dfOverid: L - k,
      dfResid: vceResult.dfResid,
      nClusters: vceResult.nClusters,
      hacLagUsed: vceResult.hacLagUsed,
      weighted: Boolean(weights),
      droppedRegressors,
      droppedInstruments
    },
    xNames,
    beta,
    vce: vceResult.vce,
    coefficients,
    modelTest,
    fit,
    fittedRaw,
    residualsRaw,
    residualsWeighted,
    firstStage,
    endogeneity,
    overid,
    paganHall,
    olsComparison: {
      coefficients: olsCoefficients,
      fit: olsFit
    }
  };
}
