/**
 * linalg.js — Shared Math Core (Aljabar Linear Presisi Tinggi untuk Vanilla JS).
 * Digunakan bersama oleh modul OLS, Panel, Time Series, Diskriminan, dan SEM.
 */

export function zeros(rows, cols) {
  return Array.from({ length: rows }, () => new Array(cols).fill(0));
}

export function identity(n) {
  const I = zeros(n, n);
  for (let i = 0; i < n; i++) I[i][i] = 1;
  return I;
}

export function cloneMatrix(A) {
  return A.map((row) => row.slice());
}

export function transpose(A) {
  const m = A.length;
  const n = A[0].length;
  const T = zeros(n, m);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      T[j][i] = A[i][j];
    }
  }
  return T;
}

export function dot(u, v) {
  let sum = 0;
  for (let i = 0; i < u.length; i++) sum += u[i] * v[i];
  return sum;
}

export function matMul(A, B) {
  const m = A.length;
  const k = A[0].length;
  const n = B[0].length;
  if (B.length !== k) {
    throw new Error(`Dimensi matriks tidak cocok: (${m}x${k}) * (${B.length}x${n})`);
  }
  const C = zeros(m, n);
  for (let i = 0; i < m; i++) {
    const rowA = A[i];
    const rowC = C[i];
    for (let p = 0; p < k; p++) {
      const aip = rowA[p];
      if (aip === 0) continue;
      const rowB = B[p];
      for (let j = 0; j < n; j++) {
        rowC[j] += aip * rowB[j];
      }
    }
  }
  return C;
}

export function matVecMul(A, v) {
  const m = A.length;
  const n = A[0].length;
  const out = new Array(m).fill(0);
  for (let i = 0; i < m; i++) {
    let s = 0;
    const row = A[i];
    for (let j = 0; j < n; j++) s += row[j] * v[j];
    out[i] = s;
  }
  return out;
}

export function addMat(A, B) {
  return A.map((row, i) => row.map((v, j) => v + B[i][j]));
}

export function subMat(A, B) {
  return A.map((row, i) => row.map((v, j) => v - B[i][j]));
}

export function scaleMat(A, scalar) {
  return A.map((row) => row.map((v) => v * scalar));
}

export function trace(A) {
  let s = 0;
  const n = Math.min(A.length, A[0].length);
  for (let i = 0; i < n; i++) s += A[i][i];
  return s;
}

/**
 * Pemecah sistem linear Ax = b menggunakan eliminasi Gauss dengan partial pivoting.
 */
export function solveLinear(A, b) {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(M[r][col]);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-13) {
      throw new Error("Matriks singular atau mendekati kolinear sempurna.");
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) sum -= M[i][j] * x[j];
    x[i] = sum / M[i][i];
  }
  return x;
}

/**
 * Inversi matriks persegi A menggunakan Gauss-Jordan dengan partial pivoting.
 */
export function invertMatrix(A) {
  const n = A.length;
  const aug = A.map((row, i) => {
    const idRow = new Array(n).fill(0);
    idRow[i] = 1;
    return [...row, ...idRow];
  });

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(aug[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(aug[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-13) {
      throw new Error("Matriks tidak dapat diinversi (singular).");
    }
    if (pivotRow !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }

    const pivot = aug[col][col];
    for (let c = 0; c < 2 * n; c++) aug[col][c] /= pivot;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0) continue;
      for (let c = 0; c < 2 * n; c++) {
        aug[r][c] -= factor * aug[col][c];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

/**
 * Dekomposisi Cholesky (A = L * L^T) untuk matriks simetris definit positif.
 */
export function cholesky(A) {
  const n = A.length;
  const L = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = 0;
      for (let k = 0; k < j; k++) sum += L[i][k] * L[j][k];
      if (i === j) {
        const diag = A[i][i] - sum;
        if (diag <= 1e-14) {
          throw new Error("Matriks tidak definit positif (Cholesky gagal).");
        }
        L[i][j] = Math.sqrt(diag);
      } else {
        L[i][j] = (A[i][j] - sum) / L[j][j];
      }
    }
  }
  return L;
}

/**
 * Dekomposisi QR menggunakan refleksi Householder (stabil secara numerik untuk OLS).
 * Mengembalikan { Q, R } untuk matriks A berukuran m x n (m >= n).
 */
export function qrDecomposition(A) {
  const m = A.length;
  const n = A[0].length;
  const R = cloneMatrix(A);
  const Q = identity(m);

  const steps = Math.min(m - 1, n);
  for (let k = 0; k < steps; k++) {
    let normX = 0;
    for (let i = k; i < m; i++) normX += R[i][k] * R[i][k];
    normX = Math.sqrt(normX);
    if (normX < 1e-15) continue;

    const sign = R[k][k] >= 0 ? 1 : -1;
    const u0 = R[k][k] + sign * normX;
    const v = new Array(m - k);
    v[0] = 1;
    let vNormSq = 1;
    for (let i = k + 1; i < m; i++) {
      v[i - k] = R[i][k] / u0;
      vNormSq += v[i - k] * v[i - k];
    }
    const beta = 2 / vNormSq;

    // Terapkan H = I - beta * v * v^T ke R (dari kiri)
    for (let j = k; j < n; j++) {
      let s = 0;
      for (let i = k; i < m; i++) s += v[i - k] * R[i][j];
      const f = beta * s;
      for (let i = k; i < m; i++) R[i][j] -= f * v[i - k];
    }

    // Akumulasi Q = Q * H (dari kanan)
    for (let i = 0; i < m; i++) {
      let s = 0;
      for (let j = k; j < m; j++) s += Q[i][j] * v[j - k];
      const f = beta * s;
      for (let j = k; j < m; j++) Q[i][j] -= f * v[j - k];
    }
  }

  return { Q, R };
}

/**
 * Estimasi OLS stabil (min ||Xb - y||_2) berbasis dekomposisi QR.
 */
export function olsSolveQR(X, y) {
  const m = X.length;
  const p = X[0].length;
  const { Q, R } = qrDecomposition(X);

  // qty = Q^T * y (ambil p elemen pertama)
  const qty = new Array(p).fill(0);
  for (let j = 0; j < p; j++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += Q[i][j] * y[i];
    qty[j] = s;
  }

  // Substitusi balik pada R[0..p-1][0..p-1]
  const beta = new Array(p).fill(0);
  for (let i = p - 1; i >= 0; i--) {
    if (Math.abs(R[i][i]) < 1e-12) {
      throw new Error("Kolinearitas sempurna terdeteksi pada matriks prediktor X.");
    }
    let s = qty[i];
    for (let j = i + 1; j < p; j++) s -= R[i][j] * beta[j];
    beta[i] = s / R[i][i];
  }

  return { beta, R: R.slice(0, p) };
}

/**
 * Pemecah Eigenvalue & Eigenvector metode Jacobi untuk matriks simetris real.
 * Mengembalikan eigenvalues terurut menurun beserta matriks eigenvectors (kolom = vektor eigen).
 */
export function jacobiEigen(A, maxIter = 100, tol = 1e-12) {
  const n = A.length;
  const D = cloneMatrix(A);
  const V = identity(n);

  for (let iter = 0; iter < maxIter * n * n; iter++) {
    let p = 0;
    let q = 1;
    let maxOff = 0;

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

    if (maxOff < tol) break;

    const app = D[p][p];
    const aqq = D[q][q];
    const apq = D[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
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

  const pairs = Array.from({ length: n }, (_, i) => ({
    value: D[i][i],
    vector: V.map((row) => row[i])
  })).sort((a, b) => b.value - a.value);

  const eigenvalues = pairs.map((p) => p.value);
  const eigenvectors = zeros(n, n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      eigenvectors[i][j] = pairs[j].vector[i];
    }
  }

  return { eigenvalues, eigenvectors };
}
