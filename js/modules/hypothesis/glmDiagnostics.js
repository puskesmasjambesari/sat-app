/**
 * js/modules/hypothesis/glmDiagnostics.js
 * Exact Studentized Range (Tail-Safe SF & Quantile), Shapiro-Wilk, Levene,
 * Box's M (OLS & WLS), Bartlett's Sphericity, Modified Breusch-Pagan & White,
 * Welch, Brown-Forsythe, Kruskal-Wallis, and Pearson Correlations.
 */

import {
  logGamma,
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

import {
  EPS,
  mean,
  median,
  sampleVariance,
  logDetSPD,
  qrRankRevealing,
  computeResidualSSCP
} from "./glmCore.js";

// ============================================================================
// 1. EXACT STUDENTIZED RANGE DISTRIBUTION (ZERO TAIL CANCELLATION)
// ============================================================================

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

/**
 * Tail-accurate complementary error function (relative error < 1e-7 down to 1e-50).
 */
function erfcc(x) {
  const z = Math.abs(x);
  const t = 1.0 / (1.0 + 0.5 * z);
  const ans = t * Math.exp(
    -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277))))))))
  );
  return x >= 0 ? ans : 2.0 - ans;
}

function normCDFTailSafe(z) {
  return 0.5 * erfcc(-z * Math.SQRT1_2);
}

/**
 * Exact upper tail P(Q_inf >= q | k) integrated directly around peak z = q/2
 * using algebraic factorization A^(k-1) - (A-B)^(k-1) = B * sum A^j (A-B)^(k-2-j).
 */
function studentizedRangeInfSF(q, k) {
  if (q <= 0) return 1.0;
  if (q > 38) return 0.0;
  const c = 0.5 * q;
  const segs = [
    [c - 8.0, c - 2.5],
    [c - 2.5, c],
    [c, c + 2.5],
    [c + 2.5, c + 8.0]
  ];
  let total = 0.0;

  for (let seg = 0; seg < 4; seg++) {
    const aSeg = segs[seg][0];
    const bSeg = segs[seg][1];
    const half = 0.5 * (bSeg - aSeg);
    const mid = 0.5 * (aSeg + bSeg);
    let sum = 0.0;

    for (let i = 0; i < 24; i++) {
      const z = mid + half * GL24_X[i];
      const z2 = 0.5 * z * z;
      if (z2 > 700) continue;
      const phi = INV_SQRT_2PI * Math.exp(-z2);
      const A = normCDFTailSafe(z);
      const B = normCDFTailSafe(z - q);
      if (B <= 0) continue;
      const C = Math.max(0.0, A - B);

      let diffPow = 0.0;
      if (k === 2) {
        diffPow = 1.0;
      } else if (k === 3) {
        diffPow = A + C;
      } else {
        let aPow = 1.0;
        const cPows = new Float64Array(k - 1);
        cPows[0] = 1.0;
        for (let j = 1; j < k - 1; j++) cPows[j] = cPows[j - 1] * C;
        for (let j = 0; j < k - 1; j++) {
          diffPow += aPow * cPows[k - 2 - j];
          aPow *= A;
        }
      }
      sum += GL24_W[i] * phi * B * diffPow;
    }
    total += half * sum;
  }

  return Math.min(1.0, Math.max(0.0, k * total));
}

/**
 * Exact upper-tail p-value P(Q >= q | k, df) for Tukey HSD & Games-Howell.
 */
export function studentizedRangePValue(q, k, df) {
  if (!Number.isFinite(q) || q <= 0) return 1.0;
  if (k <= 2) return studentTPValueTwoTailed(q / Math.SQRT2, df);
  if (!Number.isFinite(df) || df > 5000) {
    return studentizedRangeInfSF(q, k);
  }

  const halfDf = 0.5 * df;
  const logConst = Math.LN2 + halfDf * Math.log(halfDf) - logGamma(halfDf);
  const sigmaS = 1 / Math.sqrt(2 * df);
  const modeS = Math.sqrt(Math.max(1e-6, (df - 1) / df));

  let intervals;
  if (df <= 5) {
    intervals = [[1e-5, 0.5], [0.5, 1.2], [1.2, 3.0], [3.0, 6.5]];
  } else {
    const sLo = Math.max(1e-5, modeS - 8 * sigmaS);
    const sMidLo = Math.max(sLo, modeS - 2.5 * sigmaS);
    const sMidHi = modeS + 2.5 * sigmaS;
    const sHi = modeS + 8 * sigmaS;
    intervals = [[sLo, sMidLo], [sMidLo, modeS], [modeS, sMidHi], [sMidHi, sHi]];
  }

  let sf = 0.0;
  for (let seg = 0; seg < intervals.length; seg++) {
    const a = intervals[seg][0];
    const b = intervals[seg][1];
    if (b <= a) continue;
    const half = 0.5 * (b - a);
    const center = 0.5 * (a + b);
    let sum = 0.0;
    for (let i = 0; i < 24; i++) {
      const s = center + half * GL24_X[i];
      const logPdf = logConst + (df - 1) * Math.log(s) - halfDf * s * s;
      if (logPdf > -700) {
        sum += GL24_W[i] * Math.exp(logPdf) * studentizedRangeInfSF(q * s, k);
      }
    }
    sf += half * sum;
  }

  return Math.min(1.0, Math.max(0.0, sf));
}

/**
 * Exact Studentized Range Quantile Q^{-1}(prob; k, df) via bracketed bisection.
 */
export function studentizedRangeQuantile(prob, k, df) {
  const alpha = 1 - prob;
  if (k <= 2) return Math.SQRT2 * studentTQuantile(1 - alpha / 2, df);
  let lo = 0;
  let hi = Math.max(4, Math.SQRT2 * studentTQuantile(1 - alpha / (2 * k), Math.max(1, df)) * 1.5);
  let guard = 0;
  while (studentizedRangePValue(hi, k, df) > alpha && guard < 25) {
    hi *= 1.8;
    guard++;
  }
  for (let iter = 0; iter < 36; iter++) {
    const mid = 0.5 * (lo + hi);
    const pMid = studentizedRangePValue(mid, k, df);
    if (pMid > alpha) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-6) break;
  }
  return 0.5 * (lo + hi);
}

// ============================================================================
// 2. SHAPIRO-WILK TEST (ROYSTON AS R94)
// ============================================================================

function polyEval(coeffs, x) {
  let res = 0;
  for (let i = coeffs.length - 1; i >= 0; i--) res = res * x + coeffs[i];
  return res;
}

export function shapiroWilkTest(data) {
  const n = data.length;
  if (n < 3 || n > 5000) return { W: NaN, p: NaN };
  const x = data.slice().sort((a, b) => a - b);
  if (x[n - 1] - x[0] < 1e-15) return { W: 1, p: 1 };

  const xMean = mean(x);
  let ss = 0;
  for (let i = 0; i < n; i++) ss += Math.pow(x[i] - xMean, 2);

  const m = new Float64Array(n);
  let mSqSum = 0;
  for (let i = 0; i < n; i++) {
    const val = normalQuantile((i + 1 - 0.375) / (n + 0.25));
    m[i] = val;
    mSqSum += val * val;
  }

  const a = new Float64Array(n);
  if (n === 3) {
    a[0] = -Math.SQRT1_2;
    a[2] = Math.SQRT1_2;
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
    for (let i = startIdx; i < n - startIdx; i++) a[i] = m[i] / sqrtPhi;
  }

  let num = 0;
  for (let i = 0; i < n; i++) num += a[i] * x[i];
  const W = Math.min(1, Math.max(0, (num * num) / ss));

  let p;
  if (n === 3) {
    p = (6 / Math.PI) * (Math.asin(Math.sqrt(W)) - Math.asin(Math.sqrt(0.75)));
  } else if (n <= 11) {
    const gamma = polyEval([-2.273, 0.459], n);
    const mu = polyEval([0.5440, -0.39978, 0.025054, -0.0006714], n);
    const sigma = Math.exp(polyEval([1.3822, -0.77857, 0.062767, -0.0020322], n));
    const y = -Math.log(Math.max(1e-15, gamma - Math.log(Math.max(1e-15, 1 - W))));
    p = 1 - normalCDF((y - mu) / sigma);
  } else {
    const lnN = Math.log(n);
    const mu = polyEval([-1.5861, -0.31082, -0.083751, 0.0038915], lnN);
    const sigma = Math.exp(polyEval([-0.4803, -0.082676, 0.0030302], lnN));
    const y = Math.log(Math.max(1e-15, 1 - W));
    p = 1 - normalCDF((y - mu) / sigma);
  }
  return { W, p: Math.min(1, Math.max(0, p)) };
}

// ============================================================================
// 3. LEVENE, BOX'S M (OLS & WLS), BARTLETT, HETEROSKEDASTICITY, ROBUST & KW
// ============================================================================

export function computeLeveneTest(values, cellKeys, options = {}) {
  const { isResidual = false } = options;
  const n = values.length;
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const k = cellKeys[i];
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(values[i]);
  }
  const kGroups = groups.size;
  if (kGroups < 2 || n <= kGroups) return null;

  function runOneWayOnDevs(devGroups) {
    let grandSum = 0;
    for (const devs of devGroups) {
      for (let i = 0; i < devs.length; i++) grandSum += devs[i];
    }
    const grandMean = grandSum / n;
    let ssBetween = 0, ssWithin = 0;
    for (const devs of devGroups) {
      const m = mean(devs);
      ssBetween += devs.length * Math.pow(m - grandMean, 2);
      for (let i = 0; i < devs.length; i++) ssWithin += Math.pow(devs[i] - m, 2);
    }
    const df1 = kGroups - 1;
    const df2 = n - kGroups;
    const F = (ssWithin / df2) > EPS ? (ssBetween / df1) / (ssWithin / df2) : 0;
    return { F, df1, df2, p: fPValue(F, df1, df2) };
  }

  if (isResidual) {
    const absGroups = [];
    for (const arr of groups.values()) {
      absGroups.push(arr.map(v => Math.abs(v)));
    }
    return {
      basedOnMean: runOneWayOnDevs(absGroups),
      basedOnMedian: null
    };
  }

  const meanDevs = [];
  const medianDevs = [];
  for (const arr of groups.values()) {
    const m = mean(arr);
    const med = median(arr);
    meanDevs.push(arr.map(v => Math.abs(v - m)));
    medianDevs.push(arr.map(v => Math.abs(v - med)));
  }

  return {
    basedOnMean: runOneWayOnDevs(meanDevs),
    basedOnMedian: runOneWayOnDevs(medianDevs)
  };
}

/**
 * Exact Box's M Test supporting both Unweighted OLS and SPSS /REGWGT WLS.
 * Under WLS: nu_g = W_g - 1 (W_g = sum w_i) and S_g = (1 / nu_g) * sum w_i (y_i - ybar_w)(y_i - ybar_w)^T.
 */
export function computeBoxMTest(Ymat, cellKeys, weights = null) {
  const n = Ymat.length;
  const p = Ymat[0].length;
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const k = cellKeys[i];
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(i);
  }

  const validGroups = [];
  for (const idxList of groups.values()) {
    if (idxList.length <= p) continue;
    const wSum = weights ? idxList.reduce((acc, idx) => acc + weights[idx], 0) : idxList.length;
    if (wSum > p) validGroups.push({ idxList, wSum });
  }
  if (validGroups.length < 2) {
    return {
      ok: false,
      reason: "Box's Test of Equality of Covariance Matrices is not computed because fewer than two cells have sample size exceeding the number of dependent variables."
    };
  }

  const Sp = Array.from({ length: p }, () => new Array(p).fill(0));
  let nuTotal = 0, sumNuLogDet = 0, sumInvNu = 0, sumInvNu2 = 0, kValid = 0;

  for (const { idxList, wSum } of validGroups) {
    const nu = wSum - 1;
    if (nu <= EPS) continue;

    const means = new Array(p).fill(0);
    for (const r of idxList) {
      const w = weights ? weights[r] : 1;
      for (let j = 0; j < p; j++) means[j] += w * Ymat[r][j];
    }
    for (let j = 0; j < p; j++) means[j] /= wSum;

    const Sg = Array.from({ length: p }, () => new Array(p).fill(0));
    for (const r of idxList) {
      const w = weights ? weights[r] : 1;
      for (let a = 0; a < p; a++) {
        const da = Ymat[r][a] - means[a];
        const wda = w * da;
        for (let b = a; b < p; b++) {
          Sg[a][b] += wda * (Ymat[r][b] - means[b]);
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
    for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) Sp[a][b] += nu * Sg[a][b];
  }

  if (kValid < 2) {
    return {
      ok: false,
      reason: "Box's Test of Equality of Covariance Matrices is not computed because fewer than two nonsingular cell covariance matrices exist."
    };
  }

  for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) Sp[a][b] /= nuTotal;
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
    F = M / (df1 / (1 - c1 - df1 / df2));
  } else {
    df2 = (df1 + 2) / Math.max(1e-12, c1 * c1 - c2);
    const b = df2 / (1 - c1 + 2 / df2);
    F = (df2 * M) / (df1 * Math.max(1e-12, b - M));
  }
  return { ok: true, M, F, df1, df2, p: (Number.isFinite(F) && F >= 0) ? fPValue(F, df1, df2) : NaN };
}

export function computeBartlettSphericity(E, dfE) {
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
  const df = (p * (p - 1)) / 2;
  if (logDetR === null) return { R, chi2: NaN, df, p: NaN };
  const chi2 = Math.max(0, -(dfE - (2 * p + 5) / 6) * logDetR);
  return { R, chi2, df, p: chiSquarePValue(chi2, df) };
}

export function computeModifiedBreuschPagan(fitted, weightedRes) {
  const n = fitted.length;
  const u = weightedRes.map(e => e * e);
  const uMean = mean(u);
  let ssTot = 0;
  for (let i = 0; i < n; i++) ssTot += Math.pow(u[i] - uMean, 2);
  if (ssTot <= EPS) return { chi2: 0, df: 1, p: 1 };

  const Z = fitted.map(yh => [1, yh]);
  const qr = qrRankRevealing(Z);
  if (qr.rank < 2) return null;

  const resFit = computeResidualSSCP(Z, u.map(v => [v]));
  const ssRes = Math.max(0, resFit.E[0][0]);
  const r2 = Math.min(1, Math.max(0, 1 - ssRes / ssTot));
  const chi2 = n * r2;
  const df = qr.rank - 1;
  return { chi2, df, p: chiSquarePValue(chi2, df) };
}

export function computeWhiteTest(X, isRedundant, includeIntercept, fitted, weightedRes) {
  const n = X.length;
  const u = weightedRes.map(e => e * e);
  const uMean = mean(u);
  let ssTot = 0;
  for (let i = 0; i < n; i++) ssTot += Math.pow(u[i] - uMean, 2);
  if (ssTot <= EPS) return { chi2: 0, df: 1, p: 1, fallback: false };

  const predIndices = [];
  const startCol = includeIntercept ? 1 : 0;
  for (let c = startCol; c < X[0].length; c++) {
    if (!isRedundant[c]) predIndices.push(c);
  }

  let Z;
  let fallback = false;
  if (predIndices.length === 0) {
    return null;
  } else if (predIndices.length <= 25) {
    Z = new Array(n);
    for (let r = 0; r < n; r++) {
      const row = [1];
      const vals = predIndices.map(c => X[r][c]);
      for (let i = 0; i < vals.length; i++) row.push(vals[i]);
      for (let i = 0; i < vals.length; i++) {
        for (let j = i; j < vals.length; j++) {
          row.push(vals[i] * vals[j]);
        }
      }
      Z[r] = row;
    }
  } else {
    fallback = true;
    Z = fitted.map(yh => [1, yh, yh * yh]);
  }

  const qr = qrRankRevealing(Z);
  const df = qr.rank - 1;
  if (df < 1 || qr.rank >= n) return null;

  const resFit = computeResidualSSCP(Z, u.map(v => [v]));
  const ssRes = Math.max(0, resFit.E[0][0]);
  const r2 = Math.min(1, Math.max(0, 1 - ssRes / ssTot));
  const chi2 = n * r2;
  return { chi2, df, p: chiSquarePValue(chi2, df), fallback };
}

export function computeWelchAnova(groupsArr) {
  const k = groupsArr.length;
  if (k < 2) return null;
  const stats = groupsArr.map(g => ({ n: g.length, m: mean(g), v: sampleVariance(g) }));
  if (stats.some(s => s.n < 2 || s.v <= EPS)) return null;

  let W = 0, wmSum = 0;
  for (const s of stats) {
    s.w = s.n / s.v;
    W += s.w;
    wmSum += s.w * s.m;
  }
  const yBarW = wmSum / W;
  let num = 0, lamSum = 0;
  for (const s of stats) {
    num += s.w * Math.pow(s.m - yBarW, 2);
    lamSum += Math.pow(1 - s.w / W, 2) / (s.n - 1);
  }
  const df1 = k - 1;
  const df2 = (k * k - 1) / (3 * lamSum);
  const F = (num / df1) / (1 + (2 * (k - 2) / (k * k - 1)) * lamSum);
  return { F, df1, df2, p: fPValue(F, df1, df2) };
}

export function computeBrownForsytheAnova(groupsArr) {
  const k = groupsArr.length;
  if (k < 2) return null;
  const stats = groupsArr.map(g => ({ n: g.length, m: mean(g), v: sampleVariance(g) }));
  if (stats.some(s => s.n < 2)) return null;

  const N = stats.reduce((acc, s) => acc + s.n, 0);
  const grandMean = stats.reduce((acc, s) => acc + s.n * s.m, 0) / N;

  let num = 0, denom = 0;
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
  return { F, df1, df2, p: fPValue(F, df1, df2) };
}

export function computeKruskalWallis(values, groupKeys) {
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
  for (const entry of gMap.values()) sumR2N += (entry.rankSum * entry.rankSum) / entry.n;
  const Hraw = (12 / (n * (n + 1))) * sumR2N - 3 * (n + 1);
  const tieDenom = 1 - tieCorrectionSum / (n * n * n - n);
  const H = tieDenom > EPS ? Hraw / tieDenom : Hraw;
  const df = k - 1;
  return {
    H,
    df,
    p: chiSquarePValue(Math.max(0, H), df),
    epsSq: Math.max(0, H / ((n * n - 1) / (n + 1)))
  };
}

export function computePearsonCorrelation(x, y) {
  const n = x.length;
  if (n < 3) return { r: NaN, t: NaN, df: Math.max(0, n - 2), p: NaN, n };
  const mx = mean(x);
  const my = mean(y);
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - mx;
    const dy = y[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  const denom = Math.sqrt(sxx * syy);
  if (denom <= EPS) return { r: 0, t: 0, df: n - 2, p: 1, n };
  const r = Math.max(-1, Math.min(1, sxy / denom));
  const df = n - 2;
  if (Math.abs(r) >= 1 - 1e-14) {
    return { r, t: r > 0 ? Infinity : -Infinity, df, p: 0, n };
  }
  const t = r * Math.sqrt(df / (1 - r * r));
  const p = studentTPValueTwoTailed(Math.abs(t), df);
  return { r, t, df, p, n };
}
