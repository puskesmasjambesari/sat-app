/**
 * optimizers.js — Shared Math Core (Optimasi Numerik & Resampling Bootstrap).
 * Menyediakan PRNG deterministik (Mulberry32), Nelder-Mead, kerangka IRLS, dan Bootstrap.
 */
import { solveLinear } from "./linalg.js";

/**
 * Generator bilangan acak deterministik (Mulberry32) agar hasil bootstrap dapat direproduksi.
 */
export function createSeededRNG(seed = 2026) {
  let a = seed >>> 0;
  return function nextRand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Minimisasi fungsi tak berbatas menggunakan algoritma Nelder-Mead Simplex.
 * Berguna untuk estimasi Maximum Likelihood (ARIMA, Cox, SEM, dll.).
 */
export function nelderMead(fn, x0, { maxIter = 1000, tol = 1e-8, step = 0.05 } = {}) {
  const n = x0.length;
  const simplex = [x0.slice()];
  for (let i = 0; i < n; i++) {
    const pt = x0.slice();
    pt[i] = pt[i] !== 0 ? pt[i] * (1 + step) : step;
    simplex.push(pt);
  }

  let fVals = simplex.map((pt) => fn(pt));
  const alpha = 1.0;
  const gamma = 2.0;
  const rho = 0.5;
  const sigma = 0.5;

  let iter = 0;
  for (; iter < maxIter; iter++) {
    const order = fVals.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const sortedS = order.map(([, i]) => simplex[i]);
    const sortedF = order.map(([v]) => v);
    for (let i = 0; i <= n; i++) {
      simplex[i] = sortedS[i];
      fVals[i] = sortedF[i];
    }

    if (Math.abs(fVals[n] - fVals[0]) < tol) break;

    const centroid = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) centroid[j] += simplex[i][j] / n;
    }

    const worst = simplex[n];
    const xr = centroid.map((c, j) => c + alpha * (c - worst[j]));
    const fr = fn(xr);

    if (fr < fVals[0]) {
      const xe = centroid.map((c, j) => c + gamma * (xr[j] - c));
      const fe = fn(xe);
      simplex[n] = fe < fr ? xe : xr;
      fVals[n] = fe < fr ? fe : fr;
    } else if (fr < fVals[n - 1]) {
      simplex[n] = xr;
      fVals[n] = fr;
    } else {
      const xc = centroid.map((c, j) => c + rho * (worst[j] - c));
      const fc = fn(xc);
      if (fc < fVals[n]) {
        simplex[n] = xc;
        fVals[n] = fc;
      } else {
        for (let i = 1; i <= n; i++) {
          simplex[i] = simplex[0].map((b, j) => b + sigma * (simplex[i][j] - b));
          fVals[i] = fn(simplex[i]);
        }
      }
    }
  }

  return {
    x: simplex[0],
    fx: fVals[0],
    iterations: iter,
    converged: iter < maxIter
  };
}

/**
 * Mesin Iteratively Reweighted Least Squares (IRLS) untuk Regresi Logistik & GLM.
 */
export function runIRLS(X, y, { linkDeriv, invLink, varianceFn, maxIter = 50, tol = 1e-8 }) {
  const n = X.length;
  const p = X[0].length;
  let beta = new Array(p).fill(0);
  let converged = false;
  let iter = 0;

  for (; iter < maxIter; iter++) {
    const XtWX = Array.from({ length: p }, () => new Array(p).fill(0));
    const XtWz = new Array(p).fill(0);

    for (let i = 0; i < n; i++) {
      let eta = 0;
      for (let j = 0; j < p; j++) eta += X[i][j] * beta[j];
      const mu = invLink(eta);
      const gPrime = linkDeriv(mu);
      const vMu = Math.max(varianceFn(mu), 1e-12);
      const w = 1 / (vMu * gPrime * gPrime);
      const z = eta + (y[i] - mu) * gPrime;

      for (let j = 0; j < p; j++) {
        const xijW = X[i][j] * w;
        XtWz[j] += xijW * z;
        for (let k = j; k < p; k++) {
          XtWX[j][k] += xijW * X[i][k];
        }
      }
    }

    for (let j = 0; j < p; j++) {
      for (let k = 0; k < j; k++) XtWX[j][k] = XtWX[k][j];
    }

    const nextBeta = solveLinear(XtWX, XtWz);
    let maxDiff = 0;
    for (let j = 0; j < p; j++) {
      const d = Math.abs(nextBeta[j] - beta[j]);
      if (d > maxDiff) maxDiff = d;
    }

    beta = nextBeta;
    if (maxDiff < tol) {
      converged = true;
      break;
    }
  }

  return { beta, iterations: iter + 1, converged };
}

/**
 * Utilitas Resampling Bootstrap terpusat (mendukung pelaporan progres untuk Web Worker).
 */
export function runBootstrap(nObs, replicates, computeFn, { seed = 2026, onProgress } = {}) {
  const rng = createSeededRNG(seed);
  const results = new Array(replicates);
  const idxBuf = new Int32Array(nObs);

  for (let b = 0; b < replicates; b++) {
    for (let i = 0; i < nObs; i++) {
      idxBuf[i] = Math.floor(rng() * nObs);
    }
    results[b] = computeFn(idxBuf, b);
    if (onProgress && (b + 1) % 100 === 0) {
      onProgress((b + 1) / replicates);
    }
  }
  return results;
}
