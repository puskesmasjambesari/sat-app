/**
 * SAT — Statistikian Analytic Tools
 * Module: Independent Samples T-Test & Mann-Whitney U Test
 * Path:   js/modules/hypothesis/independentTMW.js
 * Engine: js-sync (Pure Vanilla ES6+, Shared Math Core)
 */

import {
  logGamma,
  regularizedIncompleteBeta,
  normalCDF,
  normalQuantile,
  studentTCDF,
  studentTPValueTwoTailed,
  studentTQuantile,
  fPValue
} from "../../core/math/distributions.js";

import { solveLinear, dot } from "../../core/math/linalg.js";

/* ============================================================================
 * INTERNAL MATH & STATISTICAL HELPERS
 * ========================================================================== */

function isMissing(v) {
  return v === null || v === undefined || v === "" || (typeof v === "number" && !Number.isFinite(v));
}

function escapeXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function mean(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s / arr.length;
}

function variance(arr, m = mean(arr)) {
  if (arr.length < 2) return NaN;
  let ss = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    ss += d * d;
  }
  return ss / (arr.length - 1);
}

function quantileSorted(sorted, q) {
  const n = sorted.length;
  if (n === 0) return NaN;
  if (n === 1) return sorted[0];
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

function summarizeGroup(arr, alpha) {
  const n = arr.length;
  const sorted = arr.slice().sort((a, b) => a - b);
  const m = mean(arr);
  const v = variance(arr, m);
  const sd = Math.sqrt(v);
  const se = sd / Math.sqrt(n);
  const q1 = quantileSorted(sorted, 0.25);
  const med = quantileSorted(sorted, 0.5);
  const q3 = quantileSorted(sorted, 0.75);
  const iqr = q3 - q1;
  const tCrit = n > 1 ? studentTQuantile(1 - alpha / 2, n - 1) : NaN;
  return {
    n,
    sorted,
    mean: m,
    variance: v,
    sd,
    se,
    median: med,
    q1,
    q3,
    iqr,
    min: sorted[0],
    max: sorted[n - 1],
    ciLow: m - tCrit * se,
    ciHigh: m + tCrit * se
  };
}

function tPValue(t, df, alternative) {
  if (!Number.isFinite(t)) {
    if (alternative === "two-sided") return 0;
    if (alternative === "greater") return t > 0 ? 0 : 1;
    return t < 0 ? 0 : 1;
  }
  if (t === 0) return alternative === "two-sided" ? 1 : 0.5;
  if (alternative === "two-sided") return studentTPValueTwoTailed(t, df);
  const cdf = studentTCDF(t, df);
  return alternative === "greater" ? Math.max(0, Math.min(1, 1 - cdf)) : Math.max(0, Math.min(1, cdf));
}

function zPValue(z, alternative) {
  if (!Number.isFinite(z)) {
    if (alternative === "two-sided") return 0;
    if (alternative === "greater") return z > 0 ? 0 : 1;
    return z < 0 ? 0 : 1;
  }
  if (alternative === "two-sided") return Math.max(0, Math.min(1, 2 * (1 - normalCDF(Math.abs(z)))));
  const cdf = normalCDF(z);
  return alternative === "greater" ? Math.max(0, Math.min(1, 1 - cdf)) : Math.max(0, Math.min(1, cdf));
}

/**
 * Exact Hedges' correction factor J(df) = Gamma(df/2) / (sqrt(df/2) * Gamma((df-1)/2))
 */
function hedgesJ(df) {
  if (df <= 1) return NaN;
  return Math.exp(logGamma(df / 2) - 0.5 * Math.log(df / 2) - logGamma((df - 1) / 2));
}

/**
 * Noncentral Student's t CDF F(x; df, ncp)
 * Benton & Krishnamoorthy (2003) algorithm starting from Poisson mode (no underflow).
 */
function noncentralTCDF(x, df, ncp) {
  if (!Number.isFinite(x) || !Number.isFinite(ncp) || df <= 0) return NaN;
  if (ncp === 0) return studentTCDF(x, df);
  if (x < 0) return 1 - noncentralTCDF(-x, df, -ncp);
  if (x === 0) return normalCDF(-ncp);

  const y = (x * x) / (x * x + df);
  const halfDf = df / 2;
  const lambda = 0.5 * ncp * ncp;
  const signNcp = ncp >= 0 ? 1 : -1;

  // Start at Poisson mode to prevent underflow for large |ncp|
  const j0 = Math.floor(lambda);
  const logHalfLambda = Math.log(lambda);
  const eps = 1e-12;
  const maxSteps = 500;

  let sum = 0;

  const evalTerm = (j) => {
    const logP = -lambda + j * logHalfLambda - logGamma(j + 1);
    const logQ = -lambda + (j + 0.5) * logHalfLambda - logGamma(j + 1.5);
    const pJ = Math.exp(logP);
    const qJ = Math.exp(logQ);
    const ibP = regularizedIncompleteBeta(y, j + 0.5, halfDf);
    const ibQ = regularizedIncompleteBeta(y, j + 1, halfDf);
    return pJ * ibP + signNcp * qJ * ibQ;
  };

  // Mode term
  sum += evalTerm(j0);

  // Upward from j0 + 1
  for (let step = 1; step <= maxSteps; step++) {
    const j = j0 + step;
    const term = evalTerm(j);
    sum += term;
    if (Math.abs(term) < eps && j > lambda + 10) break;
  }

  // Downward from j0 - 1
  for (let step = 1; step <= maxSteps; step++) {
    const j = j0 - step;
    if (j < 0) break;
    const term = evalTerm(j);
    sum += term;
    if (Math.abs(term) < eps && j < lambda - 10) break;
  }

  const cdf = normalCDF(-ncp) + 0.5 * sum;
  return Math.max(0, Math.min(1, cdf));
}

/**
 * Solve for noncentrality parameter delta such that noncentralTCDF(tObs, df, delta) = targetProb.
 * F(tObs; df, delta) is strictly decreasing in delta.
 */
function solveNoncentralTDelta(tObs, df, targetProb) {
  if (!Number.isFinite(tObs) || df <= 0) return NaN;
  const seApprox = Math.sqrt(1 + (tObs * tObs) / (2 * df));
  let lo = tObs - 6 * seApprox;
  let hi = tObs + 6 * seApprox;

  // Expand brackets if needed
  let fLo = noncentralTCDF(tObs, df, lo) - targetProb;
  let expand = 0;
  while (fLo < 0 && expand < 25) {
    lo -= 6 * seApprox * Math.pow(1.5, expand);
    fLo = noncentralTCDF(tObs, df, lo) - targetProb;
    expand++;
  }

  let fHi = noncentralTCDF(tObs, df, hi) - targetProb;
  expand = 0;
  while (fHi > 0 && expand < 25) {
    hi += 6 * seApprox * Math.pow(1.5, expand);
    fHi = noncentralTCDF(tObs, df, hi) - targetProb;
    expand++;
  }

  if (fLo < 0 || fHi > 0) return NaN;

  for (let iter = 0; iter < 80; iter++) {
    const mid = 0.5 * (lo + hi);
    const fMid = noncentralTCDF(tObs, df, mid) - targetProb;
    if (Math.abs(fMid) < 1e-9 || Math.abs(hi - lo) < 1e-8) return mid;
    if (fMid > 0) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/**
 * Exact noncentral-t CI for standardized mean difference d = tObs / sqrt(nEff)
 */
function noncentralEffectCI(tObs, df, nEff, alpha, scaleFactor = 1) {
  const ncpLow = solveNoncentralTDelta(tObs, df, 1 - alpha / 2);
  const ncpHigh = solveNoncentralTDelta(tObs, df, alpha / 2);
  if (!Number.isFinite(ncpLow) || !Number.isFinite(ncpHigh)) {
    const d = (tObs / Math.sqrt(nEff)) * scaleFactor;
    const se = Math.sqrt(1 / nEff + (d * d) / (2 * (df + 2)));
    const z = normalQuantile(1 - alpha / 2);
    return { low: d - z * se, high: d + z * se };
  }
  return {
    low: (ncpLow / Math.sqrt(nEff)) * scaleFactor,
    high: (ncpHigh / Math.sqrt(nEff)) * scaleFactor
  };
}

/**
 * Compute midranks (average ranks for ties) and tie correction sum T = sum(t_k^3 - t_k)
 */
function computeMidranks(values) {
  const n = values.length;
  const indexed = new Array(n);
  for (let i = 0; i < n; i++) indexed[i] = { v: values[i], idx: i };
  indexed.sort((a, b) => a.v - b.v);

  const ranks = new Float64Array(n);
  let tieSum = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && indexed[j + 1].v === indexed[i].v) j++;
    const count = j - i + 1;
    const avgRank = 0.5 * (i + j) + 1; // 1-based
    for (let k = i; k <= j; k++) ranks[indexed[k].idx] = avgRank;
    if (count > 1) tieSum += count * count * count - count;
    i = j + 1;
  }
  return { ranks, tieSum };
}

/**
 * Exact Mann-Whitney U distribution via Dynamic Programming (no ties, N <= 40).
 * Returns PMF counts array c[u] for u = 0..n1*n2 and total combinations C(n1+n2, n1).
 */
function mannWhitneyExactDist(n1, n2) {
  const maxU = n1 * n2;
  // dp[i][u]: ways with i items of G1 and current j items of G2 to achieve U = u
  let dp = new Array(n1 + 1);
  for (let i = 0; i <= n1; i++) {
    dp[i] = new Float64Array(maxU + 1);
    dp[i][0] = 1;
  }
  for (let j = 1; j <= n2; j++) {
    const next = new Array(n1 + 1);
    next[0] = new Float64Array(maxU + 1);
    next[0][0] = 1;
    for (let i = 1; i <= n1; i++) {
      const row = new Float64Array(maxU + 1);
      const limit = i * j;
      const prevSameI = dp[i];
      const currPrevI = next[i - 1];
      for (let u = 0; u <= limit; u++) {
        row[u] = prevSameI[u] + (u >= j ? currPrevI[u - j] : 0);
      }
      next[i] = row;
    }
    dp = next;
  }
  const counts = dp[n1];
  let total = 0;
  for (let u = 0; u <= maxU; u++) total += counts[u];
  return { counts, total };
}

/**
 * Hodges-Lehmann location estimate & Moses confidence interval
 */
function hodgesLehmann(g1, g2, alpha, exactDist = null) {
  const n1 = g1.length;
  const n2 = g2.length;
  const totalPairs = n1 * n2;
  // Guard against excessive memory on huge datasets (> 250,000 pairs)
  if (totalPairs > 250000) {
    return { estimate: null, ciLow: null, ciHigh: null, skippedLarge: true };
  }

  const diffs = new Float64Array(totalPairs);
  let idx = 0;
  for (let i = 0; i < n1; i++) {
    const x = g1[i];
    for (let j = 0; j < n2; j++) {
      diffs[idx++] = x - g2[j];
    }
  }
  diffs.sort();

  const mid = Math.floor(totalPairs / 2);
  const estimate = totalPairs % 2 === 1 ? diffs[mid] : 0.5 * (diffs[mid - 1] + diffs[mid]);

  let k = 1;
  if (exactDist) {
    // Exact Moses CI: largest k >= 1 such that P(U <= k - 1) <= alpha / 2
    let cum = 0;
    let bestK = 1;
    for (let u = 0; u < Math.floor(totalPairs / 2); u++) {
      cum += exactDist.counts[u] / exactDist.total;
      if (cum <= alpha / 2 + 1e-12) bestK = u + 1;
      else break;
    }
    k = bestK;
  } else {
    const z = normalQuantile(1 - alpha / 2);
    const sdU = Math.sqrt((n1 * n2 * (n1 + n2 + 1)) / 12);
    k = Math.floor(0.5 * totalPairs + 0.5 - z * sdU);
  }

  const maxK = Math.max(1, Math.floor(totalPairs / 2));
  k = Math.max(1, Math.min(maxK, k));
  const ciLow = diffs[k - 1];
  const ciHigh = diffs[totalPairs - k];

  return { estimate, ciLow, ciHigh, skippedLarge: false };
}

/**
 * Levene's (mean-centered, SPSS) & Brown-Forsythe (median-centered, JASP) test
 */
function leveneFamilyTest(g1, g2, centerType) {
  const c1 = centerType === "median" ? quantileSorted(g1.slice().sort((a, b) => a - b), 0.5) : mean(g1);
  const c2 = centerType === "median" ? quantileSorted(g2.slice().sort((a, b) => a - b), 0.5) : mean(g2);

  const z1 = g1.map((v) => Math.abs(v - c1));
  const z2 = g2.map((v) => Math.abs(v - c2));

  const n1 = z1.length;
  const n2 = z2.length;
  const N = n1 + n2;
  const zm1 = mean(z1);
  const zm2 = mean(z2);
  const zGrand = (zm1 * n1 + zm2 * n2) / N;

  const ssBetween = n1 * (zm1 - zGrand) ** 2 + n2 * (zm2 - zGrand) ** 2;
  let ssWithin = 0;
  for (let i = 0; i < n1; i++) ssWithin += (z1[i] - zm1) ** 2;
  for (let i = 0; i < n2; i++) ssWithin += (z2[i] - zm2) ** 2;

  const df1 = 1;
  const df2 = N - 2;
  if (ssWithin === 0) {
    return { f: ssBetween === 0 ? 0 : Infinity, df1, df2, p: ssBetween === 0 ? 1 : 0 };
  }
  const f = (ssBetween / df1) / (ssWithin / df2);
  const p = fPValue(f, df1, df2);
  return { f, df1, df2, p };
}

/**
 * Exact Shapiro-Wilk Test (Royston 1992 / 1995, AS R94) — 3 <= n <= 5000
 */
function shapiroWilkTest(arr) {
  const n = arr.length;
  if (n < 3 || n > 5000) return { stat: null, df: n, p: null };

  const x = arr.slice().sort((a, b) => a - b);
  const range = x[n - 1] - x[0];
  if (range === 0) return { stat: 1, df: n, p: 1 };

  const m = new Float64Array(n);
  let sumM2 = 0;
  for (let i = 0; i < n; i++) {
    const mi = normalQuantile((i + 1 - 0.375) / (n + 0.25));
    m[i] = mi;
    sumM2 += mi * mi;
  }

  const a = new Float64Array(n);
  if (n === 3) {
    a[0] = -Math.SQRT1_2;
    a[1] = 0;
    a[2] = Math.SQRT1_2;
  } else {
    const u = 1 / Math.sqrt(n);
    const u2 = u * u;
    const u3 = u2 * u;
    const u4 = u3 * u;
    const u5 = u4 * u;
    const sqrtM = Math.sqrt(sumM2);

    const cn = m[n - 1] / sqrtM;
    const an = cn + (-2.706056 * u5 + 4.434685 * u4 - 2.071190 * u3 - 0.147981 * u2 + 0.221157 * u);
    a[n - 1] = an;
    a[0] = -an;

    if (n <= 5) {
      const phi = (sumM2 - 2 * m[n - 1] * m[n - 1]) / (1 - 2 * an * an);
      const sqrtPhi = Math.sqrt(phi);
      for (let i = 1; i < n - 1; i++) a[i] = m[i] / sqrtPhi;
    } else {
      const cn1 = m[n - 2] / sqrtM;
      const an1 = cn1 + (-3.582633 * u5 + 5.682633 * u4 - 1.752461 * u3 - 0.293762 * u2 + 0.042981 * u);
      a[n - 2] = an1;
      a[1] = -an1;
      const phi =
        (sumM2 - 2 * m[n - 1] * m[n - 1] - 2 * m[n - 2] * m[n - 2]) /
        (1 - 2 * an * an - 2 * an1 * an1);
      const sqrtPhi = Math.sqrt(phi);
      for (let i = 2; i < n - 2; i++) a[i] = m[i] / sqrtPhi;
    }
  }

  const xMean = mean(x);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += a[i] * x[i];
    const d = x[i] - xMean;
    den += d * d;
  }

  const W = Math.min(1, (num * num) / den);
  if (W >= 1) return { stat: 1, df: n, p: 1 };

  let p;
  if (n === 3) {
    const sqW = Math.sqrt(Math.max(0.75, Math.min(1, W)));
    p = (6 / Math.PI) * (Math.asin(sqW) - Math.asin(Math.sqrt(0.75)));
  } else if (n <= 11) {
    const gamma = 0.459 * n - 2.273;
    const ln1mW = Math.log(1 - W);
    if (ln1mW >= gamma) {
      p = 0;
    } else {
      const y = -Math.log(gamma - ln1mW);
      const mu = -0.0006714 * n ** 3 + 0.025054 * n ** 2 - 0.39978 * n + 0.5440;
      const sigma = Math.exp(-0.0020322 * n ** 3 + 0.062767 * n ** 2 - 0.77857 * n + 1.3822);
      p = 1 - normalCDF((y - mu) / sigma);
    }
  } else {
    const lnN = Math.log(n);
    const mu = 0.0038915 * lnN ** 3 - 0.083751 * lnN ** 2 - 0.31082 * lnN - 1.5861;
    const sigma = Math.exp(0.0030302 * lnN ** 2 - 0.082676 * lnN - 0.4803);
    const z = (Math.log(1 - W) - mu) / sigma;
    p = 1 - normalCDF(z);
  }

  return { stat: W, df: n, p: Math.max(0, Math.min(1, p)) };
}

/**
 * Kolmogorov-Smirnov Test with Lilliefors Significance Correction
 * Dallal & Wilkinson (1986) / R nortest::lillie.test continuous p-value
 */
function lillieforsKSTest(arr) {
  const n = arr.length;
  if (n < 5) return { stat: null, df: n, p: null };

  const x = arr.slice().sort((a, b) => a - b);
  const m = mean(x);
  const sd = Math.sqrt(variance(x, m));
  if (sd === 0) return { stat: 0, df: n, p: 1 };

  let D = 0;
  for (let i = 0; i < n; i++) {
    const f = normalCDF((x[i] - m) / sd);
    const dPlus = (i + 1) / n - f;
    const dMinus = f - i / n;
    if (dPlus > D) D = dPlus;
    if (dMinus > D) D = dMinus;
  }

  let nd = n;
  let dAdj = D;
  if (n > 100) {
    dAdj = D * Math.pow(n / 100, 0.49);
    nd = 100;
  }

  let p = Math.exp(
    -7.01256 * dAdj * dAdj * (nd + 2.78019) +
      2.99587 * dAdj * Math.sqrt(nd + 2.78019) -
      0.122119 +
      0.974598 / Math.sqrt(nd) +
      1.67997 / nd
  );

  if (p > 0.1) {
    const K = D * (Math.sqrt(n) - 0.01 + 0.85 / Math.sqrt(n));
    if (K <= 0.302) p = 1;
    else if (K <= 0.5) p = 1 - 2.76773 * K + 19.828315 * K ** 2 - 80.709644 * K ** 3 + 138.55152 * K ** 4 - 81.218052 * K ** 5;
    else if (K <= 0.9) p = -4.901232 + 40.662806 * K - 97.490286 * K ** 2 + 94.029866 * K ** 3 - 32.355711 * K ** 4;
    else if (K <= 1.31) p = 6.198765 - 19.558097 * K + 23.186922 * K ** 2 - 12.234627 * K ** 3 + 2.423045 * K ** 4;
    else p = 0;
  }

  return { stat: D, df: n, p: Math.max(0, Math.min(1, p)) };
}

/**
 * Yuen's Trimmed T-Test (20% symmetric trim, Winsorized variance)
 */
function yuenTrimmedTTest(g1, g2, alpha, alternative, trim = 0.2) {
  const trimStats = (arr) => {
    const n = arr.length;
    const s = arr.slice().sort((a, b) => a - b);
    const g = Math.floor(trim * n);
    const h = n - 2 * g;
    if (h < 2) return null;

    let tSum = 0;
    for (let i = g; i < n - g; i++) tSum += s[i];
    const tMean = tSum / h;

    const loVal = s[g];
    const hiVal = s[n - 1 - g];
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      w[i] = i < g ? loVal : i >= n - g ? hiVal : s[i];
    }
    const wVar = variance(w);
    const d = ((n - 1) * wVar) / (h * (h - 1));
    return { tMean, h, d };
  };

  const s1 = trimStats(g1);
  const s2 = trimStats(g2);
  if (!s1 || !s2) return null;

  const diff = s1.tMean - s2.tMean;
  const se = Math.sqrt(s1.d + s2.d);
  const df =
    se === 0
      ? s1.h + s2.h - 2
      : (s1.d + s2.d) ** 2 / ((s1.d ** 2) / (s1.h - 1) + (s2.d ** 2) / (s2.h - 1));
  const t = se === 0 ? (diff === 0 ? 0 : Math.sign(diff) * Infinity) : diff / se;
  const p = tPValue(t, df, alternative);
  const tCrit = studentTQuantile(1 - alpha / 2, df);

  return {
    t,
    df,
    p,
    diff,
    se,
    ciLow: diff - tCrit * se,
    ciHigh: diff + tCrit * se
  };
}

/**
 * Brunner-Munzel Non-Parametric Behrens-Fisher Test
 * Signed consistently with Group 1 > Group 2 (positive statistic)
 */
function brunnerMunzelTest(g1, g2, alpha, alternative) {
  const n1 = g1.length;
  const n2 = g2.length;
  const N = n1 + n2;

  const combined = g1.concat(g2);
  const { ranks: rComb } = computeMidranks(combined);
  const { ranks: rInt1 } = computeMidranks(g1);
  const { ranks: rInt2 } = computeMidranks(g2);

  let sumR1 = 0;
  let sumR2 = 0;
  for (let i = 0; i < n1; i++) sumR1 += rComb[i];
  for (let j = 0; j < n2; j++) sumR2 += rComb[n1 + j];
  const rBar1 = sumR1 / n1;
  const rBar2 = sumR2 / n2;

  const pHat = (rBar1 - (n1 + 1) / 2) / n2; // P(G1 > G2) + 0.5*P(G1 == G2)

  let ss1 = 0;
  for (let i = 0; i < n1; i++) {
    const dev = rComb[i] - rInt1[i] - rBar1 + (n1 + 1) / 2;
    ss1 += dev * dev;
  }
  let ss2 = 0;
  for (let j = 0; j < n2; j++) {
    const dev = rComb[n1 + j] - rInt2[j] - rBar2 + (n2 + 1) / 2;
    ss2 += dev * dev;
  }

  const s1Sq = ss1 / (n1 - 1);
  const s2Sq = ss2 / (n2 - 1);
  const sig1Sq = s1Sq / (n2 * n2);
  const sig2Sq = s2Sq / (n1 * n1);
  const V = sig1Sq / n1 + sig2Sq / n2;

  if (V === 0) {
    const stat = pHat === 0.5 ? 0 : Math.sign(pHat - 0.5) * Infinity;
    const p = tPValue(stat, N - 2, alternative);
    return { stat, df: N - 2, p, pHat, ciLow: pHat, ciHigh: pHat };
  }

  const stat = (pHat - 0.5) / Math.sqrt(V);
  const df =
    (V * V) /
    (((sig1Sq / n1) ** 2) / (n1 - 1) + ((sig2Sq / n2) ** 2) / (n2 - 1));
  const p = tPValue(stat, df, alternative);
  const tCrit = studentTQuantile(1 - alpha / 2, df);
  const seP = Math.sqrt(V);

  return {
    stat,
    df,
    p,
    pHat,
    ciLow: Math.max(0, pHat - tCrit * seP),
    ciHigh: Math.min(1, pHat + tCrit * seP)
  };
}

/**
 * Hotelling's T-Square Multivariate Test (listwise rows for G1 & G2)
 */
function hotellingT2Test(rows1, rows2) {
  const n1 = rows1.length;
  const n2 = rows2.length;
  const N = n1 + n2;
  const p = rows1[0].length;
  const df1 = p;
  const df2 = N - p - 1;
  if (df2 < 1) return { error: `Insufficient degrees of freedom (df2 = ${df2}; requires N >= p + 2).` };

  const meanVec = (rows) => {
    const m = new Array(p).fill(0);
    for (let r = 0; r < rows.length; r++) {
      for (let c = 0; c < p; c++) m[c] += rows[r][c];
    }
    for (let c = 0; c < p; c++) m[c] /= rows.length;
    return m;
  };

  const m1 = meanVec(rows1);
  const m2 = meanVec(rows2);
  const d = m1.map((v, i) => v - m2[i]);

  const covMat = (rows, m) => {
    const S = Array.from({ length: p }, () => new Array(p).fill(0));
    const denom = rows.length - 1;
    for (let r = 0; r < rows.length; r++) {
      for (let i = 0; i < p; i++) {
        const di = rows[r][i] - m[i];
        for (let j = i; j < p; j++) {
          S[i][j] += di * (rows[r][j] - m[j]);
        }
      }
    }
    for (let i = 0; i < p; i++) {
      for (let j = i; j < p; j++) {
        S[i][j] /= denom;
        S[j][i] = S[i][j];
      }
    }
    return S;
  };

  const S1 = covMat(rows1, m1);
  const S2 = covMat(rows2, m2);
  const Sp = Array.from({ length: p }, (_, i) =>
    Array.from({ length: p }, (_, j) => ((n1 - 1) * S1[i][j] + (n2 - 1) * S2[i][j]) / (N - 2))
  );

  let u;
  try {
    u = solveLinear(Sp, d);
  } catch (_) {
    return { error: "Pooled covariance matrix is singular or collinear; Hotelling's T² cannot be computed." };
  }

  const d2 = dot(d, u);
  if (!Number.isFinite(d2) || d2 < -1e-9) {
    return { error: "Pooled covariance matrix is ill-conditioned; Hotelling's T² cannot be computed." };
  }

  const mahalanobisD2 = Math.max(0, d2);
  const t2 = ((n1 * n2) / N) * mahalanobisD2;
  const f = (df2 / ((N - 2) * p)) * t2;
  const pVal = fPValue(f, df1, df2);
  const wilksLambda = 1 / (1 + t2 / (N - 2));
  const partialEta2 = 1 - wilksLambda;

  return { t2, f, df1, df2, p: pVal, mahalanobisD2, wilksLambda, partialEta2, n1, n2 };
}

/* ============================================================================
 * SVG CHART GENERATORS (APA CLEAN VECTOR, SHARED Y-AXIS)
 * ========================================================================== */

function niceAxisRange(minVal, maxVal) {
  if (minVal === maxVal) {
    const pad = Math.abs(minVal) * 0.1 || 1;
    return { min: minVal - pad, max: maxVal + pad };
  }
  const pad = (maxVal - minVal) * 0.1;
  return { min: minVal - pad, max: maxVal + pad };
}

function buildDescriptivesPlotSVG(dvName, g1Label, g2Label, s1, s2, ciLevel) {
  const W = 540, H = 280;
  const pL = 68, pR = 32, pT = 26, pB = 46;
  const pw = W - pL - pR;
  const ph = H - pT - pB;

  const rawMin = Math.min(s1.ciLow, s2.ciLow);
  const rawMax = Math.max(s1.ciHigh, s2.ciHigh);
  const { min: yMin, max: yMax } = niceAxisRange(rawMin, rawMax);
  const yRng = yMax - yMin || 1;
  const toY = (v) => pT + ph - ((v - yMin) / yRng) * ph;

  const x1 = pL + pw * 0.30;
  const x2 = pL + pw * 0.70;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;

  // Gridlines & Y-ticks
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const val = yMin + (i / ticks) * yRng;
    const py = toY(val);
    svg += `<line x1="${pL}" y1="${py.toFixed(1)}" x2="${W - pR}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${pL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${val.toFixed(2)}</text>`;
  }

  // Axes
  svg += `<line x1="${pL}" y1="${pT}" x2="${pL}" y2="${H - pB}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="#334155" stroke-width="1.2"/>`;

  // Connecting line between group means (JASP style)
  svg += `<line x1="${x1}" y1="${toY(s1.mean).toFixed(1)}" x2="${x2}" y2="${toY(s2.mean).toFixed(1)}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4 3"/>`;

  // Error bars & points
  const drawPoint = (cx, st, color) => {
    const yM = toY(st.mean);
    const yL = toY(st.ciLow);
    const yH = toY(st.ciHigh);
    svg += `<line x1="${cx}" y1="${yL.toFixed(1)}" x2="${cx}" y2="${yH.toFixed(1)}" stroke="${color}" stroke-width="2"/>`;
    svg += `<line x1="${cx - 8}" y1="${yL.toFixed(1)}" x2="${cx + 8}" y2="${yL.toFixed(1)}" stroke="${color}" stroke-width="2"/>`;
    svg += `<line x1="${cx - 8}" y1="${yH.toFixed(1)}" x2="${cx + 8}" y2="${yH.toFixed(1)}" stroke="${color}" stroke-width="2"/>`;
    svg += `<circle cx="${cx}" cy="${yM.toFixed(1)}" r="5" fill="${color}" stroke="#ffffff" stroke-width="1.5"/>`;
  };
  drawPoint(x1, s1, "#1d4ed8");
  drawPoint(x2, s2, "#0f766e");

  // X Labels & Y Axis title
  svg += `<text x="${x1}" y="${H - pB + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">${escapeXml(g1Label)}</text>`;
  svg += `<text x="${x2}" y="${H - pB + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">${escapeXml(g2Label)}</text>`;
  svg += `<text x="16" y="${(pT + ph / 2).toFixed(1)}" transform="rotate(-90 16 ${(pT + ph / 2).toFixed(1)})" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escapeXml(dvName)}</text>`;
  svg += `<text x="${W - pR}" y="16" text-anchor="end" font-size="10" fill="#64748b">Mean ± ${ciLevel}% CI</text>`;
  svg += `</svg>`;
  return svg;
}

function buildComparativeBoxplotSVG(dvName, g1Label, g2Label, s1, s2) {
  const W = 540, H = 290;
  const pL = 68, pR = 32, pT = 26, pB = 46;
  const pw = W - pL - pR;
  const ph = H - pT - pB;

  const rawMin = Math.min(s1.min, s2.min);
  const rawMax = Math.max(s1.max, s2.max);
  const { min: yMin, max: yMax } = niceAxisRange(rawMin, rawMax);
  const yRng = yMax - yMin || 1;
  const toY = (v) => pT + ph - ((v - yMin) / yRng) * ph;

  const x1 = pL + pw * 0.30;
  const x2 = pL + pw * 0.70;
  const boxW = 64;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;

  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const val = yMin + (i / ticks) * yRng;
    const py = toY(val);
    svg += `<line x1="${pL}" y1="${py.toFixed(1)}" x2="${W - pR}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${pL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${val.toFixed(2)}</text>`;
  }

  svg += `<line x1="${pL}" y1="${pT}" x2="${pL}" y2="${H - pB}" stroke="#334155" stroke-width="1.2"/>`;
  svg += `<line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="#334155" stroke-width="1.2"/>`;

  const drawBox = (cx, st, fillCol, strokeCol) => {
    const lb = st.q1 - 1.5 * st.iqr;
    const ub = st.q3 + 1.5 * st.iqr;
    let wMin = st.q1;
    let wMax = st.q3;
    const outliers = [];
    for (let i = 0; i < st.sorted.length; i++) {
      const v = st.sorted[i];
      if (v < lb || v > ub) outliers.push(v);
      else {
        if (v < wMin) wMin = v;
        if (v > wMax) wMax = v;
      }
    }

    const yQ1 = toY(st.q1);
    const yQ3 = toY(st.q3);
    const yMed = toY(st.median);
    const yMean = toY(st.mean);
    const yWMin = toY(wMin);
    const yWMax = toY(wMax);

    // Whiskers
    svg += `<line x1="${cx}" y1="${yWMin.toFixed(1)}" x2="${cx}" y2="${yQ1.toFixed(1)}" stroke="${strokeCol}" stroke-width="1.5"/>`;
    svg += `<line x1="${cx}" y1="${yQ3.toFixed(1)}" x2="${cx}" y2="${yWMax.toFixed(1)}" stroke="${strokeCol}" stroke-width="1.5"/>`;
    svg += `<line x1="${cx - 14}" y1="${yWMin.toFixed(1)}" x2="${cx + 14}" y2="${yWMin.toFixed(1)}" stroke="${strokeCol}" stroke-width="1.5"/>`;
    svg += `<line x1="${cx - 14}" y1="${yWMax.toFixed(1)}" x2="${cx + 14}" y2="${yWMax.toFixed(1)}" stroke="${strokeCol}" stroke-width="1.5"/>`;

    // Box
    const rectH = Math.max(1.5, Math.abs(yQ1 - yQ3));
    svg += `<rect x="${cx - boxW / 2}" y="${yQ3.toFixed(1)}" width="${boxW}" height="${rectH.toFixed(1)}" fill="${fillCol}" fill-opacity="0.28" stroke="${strokeCol}" stroke-width="1.6"/>`;

    // Median line
    svg += `<line x1="${cx - boxW / 2}" y1="${yMed.toFixed(1)}" x2="${cx + boxW / 2}" y2="${yMed.toFixed(1)}" stroke="${strokeCol}" stroke-width="2.4"/>`;

    // Mean diamond
    svg += `<polygon points="${cx},${(yMean - 4.5).toFixed(1)} ${cx + 4.5},${yMean.toFixed(1)} ${cx},${(yMean + 4.5).toFixed(1)} ${cx - 4.5},${yMean.toFixed(1)}" fill="#0f172a"/>`;

    // Outliers
    for (let i = 0; i < outliers.length; i++) {
      svg += `<circle cx="${cx}" cy="${toY(outliers[i]).toFixed(1)}" r="3.5" fill="none" stroke="#dc2626" stroke-width="1.5"/>`;
    }
  };

  drawBox(x1, s1, "#2563eb", "#1e40af");
  drawBox(x2, s2, "#10b981", "#065f46");

  svg += `<text x="${x1}" y="${H - pB + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">${escapeXml(g1Label)}</text>`;
  svg += `<text x="${x2}" y="${H - pB + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">${escapeXml(g2Label)}</text>`;
  svg += `<text x="16" y="${(pT + ph / 2).toFixed(1)}" transform="rotate(-90 16 ${(pT + ph / 2).toFixed(1)})" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escapeXml(dvName)}</text>`;
  svg += `<text x="${W - pR}" y="16" text-anchor="end" font-size="9.5" fill="#64748b">Diamond = Mean | Circles = Outliers (1.5 × IQR)</text>`;
  svg += `</svg>`;
  return svg;
}

function buildQQPlotSVG(dvName, g1Label, g2Label, s1, s2) {
  const W = 600, H = 270;
  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;

  const drawPanel = (offsetX, st, label, color) => {
    const pW = 290, pH = 260;
    const pL = offsetX + 48, pR = offsetX + pW - 16, pT = 32, pB = pH - 36;
    const pw = pR - pL, ph = pB - pT;

    const n = st.n;
    const thZ = new Float64Array(n);
    const empZ = new Float64Array(n);
    const sd = st.sd || 1;
    for (let i = 0; i < n; i++) {
      thZ[i] = normalQuantile((i + 0.5) / n);
      empZ[i] = (st.sorted[i] - st.mean) / sd;
    }

    const lim = Math.max(
      2.5,
      Math.abs(thZ[0]),
      Math.abs(thZ[n - 1]),
      Math.abs(empZ[0]),
      Math.abs(empZ[n - 1])
    ) * 1.08;

    const toX = (v) => pL + ((v + lim) / (2 * lim)) * pw;
    const toY = (v) => pB - ((v + lim) / (2 * lim)) * ph;

    // Title
    svg += `<text x="${(pL + pw / 2).toFixed(1)}" y="18" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">${escapeXml(label)} (n = ${n})</text>`;

    // Grid & ticks
    for (let t = -2; t <= 2; t++) {
      if (Math.abs(t) > lim) continue;
      const gx = toX(t), gy = toY(t);
      svg += `<line x1="${pL}" y1="${gy.toFixed(1)}" x2="${pR}" y2="${gy.toFixed(1)}" stroke="#f1f5f9" stroke-width="1"/>`;
      svg += `<line x1="${gx.toFixed(1)}" y1="${pT}" x2="${gx.toFixed(1)}" y2="${pB}" stroke="#f1f5f9" stroke-width="1"/>`;
      svg += `<text x="${gx.toFixed(1)}" y="${pB + 13}" text-anchor="middle" font-size="9" fill="#64748b">${t}</text>`;
      svg += `<text x="${pL - 6}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="9" fill="#64748b">${t}</text>`;
    }

    // Frame
    svg += `<rect x="${pL}" y="${pT}" width="${pw}" height="${ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>`;

    // 45-degree reference line (y = x)
    svg += `<line x1="${toX(-lim).toFixed(1)}" y1="${toY(-lim).toFixed(1)}" x2="${toX(lim).toFixed(1)}" y2="${toY(lim).toFixed(1)}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4 3"/>`;

    // Points
    for (let i = 0; i < n; i++) {
      svg += `<circle cx="${toX(thZ[i]).toFixed(1)}" cy="${toY(empZ[i]).toFixed(1)}" r="2.8" fill="${color}" fill-opacity="0.78"/>`;
    }

    svg += `<text x="${(pL + pw / 2).toFixed(1)}" y="${pH - 6}" text-anchor="middle" font-size="10" fill="#475569">Theoretical Quantiles</text>`;
    if (offsetX === 0) {
      svg += `<text x="13" y="${(pT + ph / 2).toFixed(1)}" transform="rotate(-90 13 ${(pT + ph / 2).toFixed(1)})" text-anchor="middle" font-size="10" fill="#475569">Standardized Sample (${escapeXml(dvName)})</text>`;
    }
  };

  drawPanel(0, s1, g1Label, "#2563eb");
  drawPanel(302, s2, g2Label, "#059669");
  svg += `</svg>`;
  return svg;
}

/* ============================================================================
 * GROUP EXTRACTION (DETERMINISTIC ORDER + VALUE LABELS)
 * ========================================================================== */

function extractUniqueGroups(col) {
  const seen = new Map();
  for (let i = 0; i < col.length; i++) {
    const v = col[i];
    if (isMissing(v)) continue;
    const key = String(v);
    if (!seen.has(key)) seen.set(key, v);
  }
  const values = Array.from(seen.values());
  const allNumeric = values.every((v) => typeof v === "number" && Number.isFinite(v));
  values.sort((a, b) => (allNumeric ? a - b : String(a).localeCompare(String(b), undefined, { numeric: true })));
  return values;
}

/* ============================================================================
 * SAT MODULE DEFINITION
 * ========================================================================== */
function normalizeSlotArray(slotVal) {
  if (Array.isArray(slotVal)) {
    return slotVal.filter((v) => typeof v === "string" && v.trim() !== "");
  }
  if (typeof slotVal === "string" && slotVal.trim() !== "") {
    return [slotVal];
  }
  return [];
}

export default {
  meta: {
    id: "independent-t-mw",
    name: "Independent T-Test & Mann-Whitney",
    category: "hypothesis",
    engine: "js-sync",
    requiresData: true,
    version: "1.2.0",
    customPanel: false
  },

  slots: [
    {
      id: "dependent",
      label: "Dependent Variables",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal"]
    },
    {
      id: "grouping",
      label: "Grouping Variable (2 Levels)",
      multiple: false,
      required: true,
      minItems: 1,
      allowedMeasures: ["nominal", "ordinal", "scale"]
    }
  ],

  options: [
    {
      group: "Tests",
      collapsed: false,
      items: [
        { id: "studentT", type: "checkbox", label: "Student's t-test (Equal variances assumed)", default: true },
        { id: "welchT", type: "checkbox", label: "Welch's t-test (Equal variances not assumed)", default: true },
        { id: "mannWhitney", type: "checkbox", label: "Mann-Whitney U test", default: true },
        { id: "mwExact", type: "checkbox", label: "Exact p-value (Mann-Whitney, N ≤ 40, no ties)", default: true, dependsOn: "mannWhitney" },
        { id: "mwContinuity", type: "checkbox", label: "Continuity correction (Mann-Whitney)", default: false, dependsOn: "mannWhitney" },
        { id: "yuenT", type: "checkbox", label: "Yuen's trimmed t-test (20% trim)", default: false },
        { id: "brunnerMunzel", type: "checkbox", label: "Brunner-Munzel test (Stochastic equality)", default: false }
      ]
    },
    {
      group: "Hypothesis & Confidence Interval",
      collapsed: false,
      items: [
        {
          id: "alternative",
          type: "select",
          label: "Alternative hypothesis",
          default: "two-sided",
          options: [
            { value: "two-sided", label: "Group 1 ≠ Group 2 (Two-sided)" },
            { value: "greater", label: "Group 1 > Group 2 (One-sided)" },
            { value: "less", label: "Group 1 < Group 2 (One-sided)" }
          ]
        },
        { id: "ci", type: "checkbox", label: "Confidence intervals", default: true },
        { id: "ciLevel", type: "number", label: "Interval (%)", default: 95, min: 50, max: 99.9, dependsOn: "ci" }
      ]
    },
    {
      group: "Additional Statistics",
      collapsed: false,
      items: [
        { id: "descriptives", type: "checkbox", label: "Group descriptives", default: true },
        { id: "locationParam", type: "checkbox", label: "Location parameter (Mean diff. / Hodges-Lehmann)", default: true },
        { id: "effectSize", type: "checkbox", label: "Effect sizes (with CI)", default: true },
        { id: "mwRanks", type: "checkbox", label: "Mann-Whitney ranks table", default: true, dependsOn: "mannWhitney" }
      ]
    },
    {
      group: "Assumption Checks",
      collapsed: true,
      items: [
        { id: "equalityVariances", type: "checkbox", label: "Equality of variances (Levene's & Brown-Forsythe)", default: true },
        { id: "varianceRatioF", type: "checkbox", label: "Variance ratio F-test (Fisher)", default: false, dependsOn: "equalityVariances" },
        { id: "normalityTest", type: "checkbox", label: "Normality tests (Shapiro-Wilk & Lilliefors K-S)", default: false }
      ]
    },
    {
      group: "Multivariate & Missing Values",
      collapsed: true,
      items: [
        { id: "hotellingT2", type: "checkbox", label: "Hotelling's T² multivariate test (requires > 1 DV)", default: false },
        {
          id: "missing",
          type: "select",
          label: "Missing values",
          default: "pairwise",
          options: [
            { value: "pairwise", label: "Exclude cases analysis by analysis" },
            { value: "listwise", label: "Exclude cases listwise" }
          ]
        }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        { id: "plotDescriptives", type: "checkbox", label: "Descriptives plot (Mean & CI)", default: false },
        { id: "plotBoxplot", type: "checkbox", label: "Comparative boxplot", default: false },
        { id: "plotQQ", type: "checkbox", label: "Normal Q-Q plot (by group)", default: false }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const depVars = normalizeSlotArray(config.slots?.dependent);
    const grpVars = normalizeSlotArray(config.slots?.grouping);
    const opts = config.options || {};

    if (depVars.length < 1) errors.push("Select at least one numeric Dependent Variable.");
    if (grpVars.length !== 1) errors.push("Select exactly one Grouping Variable.");

    const anyTest =
      opts.studentT ||
      opts.welchT ||
      opts.mannWhitney ||
      opts.yuenT ||
      opts.brunnerMunzel ||
      opts.hotellingT2;
    if (!anyTest) errors.push("Select at least one statistical test to run.");

    if (errors.length > 0) return { valid: false, errors, warnings };

    const groupVar = grpVars[0];
    if (depVars.includes(groupVar)) {
      errors.push(`Variable "${groupVar}" cannot be both Dependent and Grouping Variable.`);
    }

    for (const dv of depVars) {
      const meta = dataContext.getVariableMeta(dv);
      if (meta && meta.dataType !== "number") {
        errors.push(`Dependent Variable "${dv}" must be numeric.`);
      }
    }

    const gCol = dataContext.getColumn(groupVar);
    const uniqGroups = extractUniqueGroups(gCol);
    if (uniqGroups.length !== 2) {
      const preview = uniqGroups
        .slice(0, 5)
        .map((v) => dataContext.formatValueLabel(groupVar, v))
        .join(", ");
      errors.push(
        `Grouping Variable "${groupVar}" must contain exactly 2 unique non-missing levels (found ${uniqGroups.length}${preview ? `: ${preview}` : ""}).`
      );
    }

    if (opts.hotellingT2 && depVars.length < 2) {
      if (!(opts.studentT || opts.welchT || opts.mannWhitney || opts.yuenT || opts.brunnerMunzel)) {
        errors.push("Hotelling's T² requires at least 2 Dependent Variables.");
      } else {
        warnings.push("Hotelling's T² skipped because fewer than 2 Dependent Variables were selected.");
      }
    }

    const ciLevel = Number(opts.ciLevel ?? 95);
    if (opts.ci && (!Number.isFinite(ciLevel) || ciLevel < 50 || ciLevel >= 100)) {
      errors.push("Confidence interval level must be between 50% and 99.9%.");
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config) {
    const depVars = normalizeSlotArray(config.slots?.dependent);
    const grpVars = normalizeSlotArray(config.slots?.grouping);
    const groupVar = grpVars[0];
    const opts = config.options || {};

    const alternative = opts.alternative || "two-sided";
    const showCI = opts.ci !== false;
    const ciLevel = Number(opts.ciLevel ?? 95);
    const alpha = 1 - ciLevel / 100;
    const missingMode = opts.missing || "pairwise";

    const gCol = dataContext.getColumn(groupVar);
    const totalRows = gCol.length;
    const uniqGroups = extractUniqueGroups(gCol);
    const [gCode1, gCode2] = uniqGroups;
    const gKey1 = String(gCode1);
    const gKey2 = String(gCode2);
    const gLabel1 = dataContext.formatValueLabel(groupVar, gCode1);
    const gLabel2 = dataContext.formatValueLabel(groupVar, gCode2);

    const dvCols = {};
    for (const dv of depVars) dvCols[dv] = dataContext.getColumn(dv);

    // Precompute listwise mask if needed
    const listwiseMask = new Uint8Array(totalRows);
    let listwiseUsed = 0;
    for (let r = 0; r < totalRows; r++) {
      if (isMissing(gCol[r])) continue;
      const gk = String(gCol[r]);
      if (gk !== gKey1 && gk !== gKey2) continue;
      let ok = true;
      for (const dv of depVars) {
        if (isMissing(dvCols[dv][r])) {
          ok = false;
          break;
        }
      }
      if (ok) {
        listwiseMask[r] = 1;
        listwiseUsed++;
      }
    }

    const blocks = [];
    const altLabelMap = {
      "two-sided": `${gLabel1} ≠ ${gLabel2}`,
      greater: `${gLabel1} > ${gLabel2}`,
      less: `${gLabel1} < ${gLabel2}`
    };

    const descRows = [];
    const paramTestRows = [];
    const paramEffectRows = [];
    const mwRankRows = [];
    const mwTestRows = [];
    const mwEffectRows = [];
    const bmTestRows = [];
    const varTestRows = [];
    const normTestRows = [];
    const chartBlocks = [];

    let maxUsed = 0;
    let maxExcluded = 0;
    let anyExactUsed = false;
    let anyHLSkipped = false;
    let anyTiesFound = false;

    for (const dv of depVars) {
      const col = dvCols[dv];
      const g1 = [];
      const g2 = [];

      for (let r = 0; r < totalRows; r++) {
        if (missingMode === "listwise" && !listwiseMask[r]) continue;
        if (isMissing(gCol[r]) || isMissing(col[r])) continue;
        const gk = String(gCol[r]);
        const val = Number(col[r]);
        if (!Number.isFinite(val)) continue;
        if (gk === gKey1) g1.push(val);
        else if (gk === gKey2) g2.push(val);
      }

      const n1 = g1.length;
      const n2 = g2.length;
      const N = n1 + n2;
      if (N > maxUsed) maxUsed = N;
      if (totalRows - N > maxExcluded) maxExcluded = totalRows - N;

      if (n1 < 2 || n2 < 2) {
        blocks.push({
          id: `notice_small_${dv}`,
          type: "notice",
          level: "warning",
          message: `Skipped "${dv}": requires at least 2 valid observations per group (${gLabel1}: n = ${n1}, ${gLabel2}: n = ${n2}).`
        });
        continue;
      }

      const s1 = summarizeGroup(g1, alpha);
      const s2 = summarizeGroup(g2, alpha);
      const meanDiff = s1.mean - s2.mean;

      // 1. Group Descriptives
      if (opts.descriptives) {
        descRows.push({
          variable: dv,
          group: gLabel1,
          n: s1.n,
          mean: s1.mean,
          sd: s1.sd,
          se: s1.se,
          median: s1.median,
          iqr: s1.iqr,
          ciLow: s1.ciLow,
          ciHigh: s1.ciHigh
        });
        descRows.push({
          variable: dv,
          group: gLabel2,
          n: s2.n,
          mean: s2.mean,
          sd: s2.sd,
          se: s2.se,
          median: s2.median,
          iqr: s2.iqr,
          ciLow: s2.ciLow,
          ciHigh: s2.ciHigh
        });
      }

      // 2. Parametric Tests (Student, Welch, Yuen)
      const dfS = n1 + n2 - 2;
      const spSq = ((n1 - 1) * s1.variance + (n2 - 1) * s2.variance) / dfS;
      const sp = Math.sqrt(spSq);
      const nEff = (n1 * n2) / (n1 + n2);

      if (opts.studentT) {
        const seS = Math.sqrt(spSq * (1 / n1 + 1 / n2));
        const tS = seS === 0 ? (meanDiff === 0 ? 0 : Math.sign(meanDiff) * Infinity) : meanDiff / seS;
        const pS = tPValue(tS, dfS, alternative);
        const tCritS = studentTQuantile(1 - alpha / 2, dfS);

        paramTestRows.push({
          variable: dv,
          test: "Student",
          t: tS,
          df: dfS,
          p: pS,
          diff: meanDiff,
          seDiff: seS,
          ciLow: meanDiff - tCritS * seS,
          ciHigh: meanDiff + tCritS * seS
        });

        if (opts.effectSize) {
          const dVal = sp === 0 ? null : meanDiff / sp;
          const jFactor = hedgesJ(dfS);
          const gVal = dVal === null ? null : dVal * jFactor;
          const glassVal = s2.sd === 0 ? null : meanDiff / s2.sd;

          if (dVal !== null && Number.isFinite(tS)) {
            const dCI = noncentralEffectCI(tS, dfS, nEff, alpha, 1);
            paramEffectRows.push({
              variable: dv,
              metric: "Cohen's d (Pooled SD)",
              estimate: dVal,
              ciLow: dCI.low,
              ciHigh: dCI.high
            });

            const gCI = { low: dCI.low * jFactor, high: dCI.high * jFactor };
            paramEffectRows.push({
              variable: dv,
              metric: "Hedges' g (Bias-corrected)",
              estimate: gVal,
              ciLow: gCI.low,
              ciHigh: gCI.high
            });
          } else {
            paramEffectRows.push({ variable: dv, metric: "Cohen's d (Pooled SD)", estimate: dVal, ciLow: null, ciHigh: null });
            paramEffectRows.push({ variable: dv, metric: "Hedges' g (Bias-corrected)", estimate: gVal, ciLow: null, ciHigh: null });
          }

          if (glassVal !== null) {
            const tGlass = glassVal * Math.sqrt(nEff);
            const glassCI = noncentralEffectCI(tGlass, n2 - 1, nEff, alpha, 1);
            paramEffectRows.push({
              variable: dv,
              metric: `Glass's Δ (SD: ${gLabel2})`,
              estimate: glassVal,
              ciLow: glassCI.low,
              ciHigh: glassCI.high
            });
          } else {
            paramEffectRows.push({
              variable: dv,
              metric: `Glass's Δ (SD: ${gLabel2})`,
              estimate: null,
              ciLow: null,
              ciHigh: null
            });
          }
        }
      }

      if (opts.welchT) {
        const a1 = s1.variance / n1;
        const a2 = s2.variance / n2;
        const seW = Math.sqrt(a1 + a2);
        const dfW =
          seW === 0
            ? dfS
            : (a1 + a2) ** 2 / ((a1 * a1) / (n1 - 1) + (a2 * a2) / (n2 - 1));
        const tW = seW === 0 ? (meanDiff === 0 ? 0 : Math.sign(meanDiff) * Infinity) : meanDiff / seW;
        const pW = tPValue(tW, dfW, alternative);
        const tCritW = studentTQuantile(1 - alpha / 2, dfW);

        paramTestRows.push({
          variable: dv,
          test: "Welch",
          t: tW,
          df: dfW,
          p: pW,
          diff: meanDiff,
          seDiff: seW,
          ciLow: meanDiff - tCritW * seW,
          ciHigh: meanDiff + tCritW * seW
        });

        if (opts.effectSize) {
          const sAvgSq = 0.5 * (s1.variance + s2.variance);
          const sAvg = Math.sqrt(sAvgSq);
          if (sAvg > 0) {
            const dW = meanDiff / sAvg;
            const seDW = Math.sqrt(
              (a1 + a2) / sAvgSq +
                ((dW * dW) / (8 * sAvgSq * sAvgSq)) *
                  ((s1.variance ** 2) / (n1 - 1) + (s2.variance ** 2) / (n2 - 1))
            );
            const zCrit = normalQuantile(1 - alpha / 2);
            paramEffectRows.push({
              variable: dv,
              metric: "Cohen's d (Welch / Avg. SD)",
              estimate: dW,
              ciLow: dW - zCrit * seDW,
              ciHigh: dW + zCrit * seDW
            });
          } else {
            paramEffectRows.push({
              variable: dv,
              metric: "Cohen's d (Welch / Avg. SD)",
              estimate: null,
              ciLow: null,
              ciHigh: null
            });
          }
        }
      }

      if (opts.yuenT) {
        const yRes = yuenTrimmedTTest(g1, g2, alpha, alternative, 0.2);
        if (yRes) {
          paramTestRows.push({
            variable: dv,
            test: "Yuen (20% trim)",
            t: yRes.t,
            df: yRes.df,
            p: yRes.p,
            diff: yRes.diff,
            seDiff: yRes.se,
            ciLow: yRes.ciLow,
            ciHigh: yRes.ciHigh
          });
        }
      }

      // 3. Mann-Whitney U Test (Average Ranks, Tie-Corrected Z, Optional Exact & Hodges-Lehmann)
      if (opts.mannWhitney) {
        const combined = g1.concat(g2);
        const { ranks, tieSum } = computeMidranks(combined);
        if (tieSum > 0) anyTiesFound = true;

        let r1 = 0;
        let r2 = 0;
        for (let i = 0; i < n1; i++) r1 += ranks[i];
        for (let j = 0; j < n2; j++) r2 += ranks[n1 + j];

        if (opts.mwRanks) {
          mwRankRows.push({ variable: dv, group: gLabel1, n: n1, meanRank: r1 / n1, sumRanks: r1 });
          mwRankRows.push({ variable: dv, group: gLabel2, n: n2, meanRank: r2 / n2, sumRanks: r2 });
        }

        const u1gt2 = r1 - (n1 * (n1 + 1)) / 2; // JASP W (G1 > G2)
        const u2gt1 = n1 * n2 - u1gt2;
        const uMin = Math.min(u1gt2, u2gt1); // SPSS Mann-Whitney U
        const wilcoxonW = u1gt2 <= u2gt1 ? r1 : r2; // SPSS Wilcoxon W

        const muU = (n1 * n2) / 2;
        const varU = ((n1 * n2) / 12) * (N + 1 - tieSum / (N * (N - 1)));
        const sdU = Math.sqrt(Math.max(0, varU));

        let diffU = u1gt2 - muU;
        if (opts.mwContinuity && sdU > 0) {
          if (alternative === "two-sided") {
            diffU = Math.sign(diffU) * Math.max(0, Math.abs(diffU) - 0.5);
          } else if (alternative === "greater") {
            diffU -= 0.5;
          } else {
            diffU += 0.5;
          }
        }
        const zMW = sdU === 0 ? 0 : diffU / sdU;
        const pAsymp = sdU === 0 ? 1 : zPValue(zMW, alternative);

        let exactDist = null;
        let pExact = null;
        if (opts.mwExact && N <= 40 && tieSum === 0) {
          exactDist = mannWhitneyExactDist(n1, n2);
          const uInt = Math.round(u1gt2);
          let pLe = 0;
          let pGe = 0;
          for (let u = 0; u <= uInt; u++) pLe += exactDist.counts[u];
          for (let u = uInt; u <= n1 * n2; u++) pGe += exactDist.counts[u];
          pLe /= exactDist.total;
          pGe /= exactDist.total;
          if (alternative === "two-sided") pExact = Math.min(1, 2 * Math.min(pLe, pGe));
          else if (alternative === "greater") pExact = Math.min(1, pGe);
          else pExact = Math.min(1, pLe);
          anyExactUsed = true;
        }

        const hl = opts.locationParam ? hodgesLehmann(g1, g2, alpha, exactDist) : null;
        if (hl && hl.skippedLarge) anyHLSkipped = true;

        mwTestRows.push({
          variable: dv,
          uStat: uMin,
          wJasp: u1gt2,
          wilcoxonW,
          z: zMW,
          pAsymp,
          pExact,
          hlEst: hl ? hl.estimate : null,
          hlLow: hl ? hl.ciLow : null,
          hlHigh: hl ? hl.ciHigh : null
        });

        if (opts.effectSize) {
          const rrb = (2 * u1gt2) / (n1 * n2) - 1; // Kerby (2014) Rank-Biserial == Cliff's Delta
          const seRrb = Math.sqrt((N + 1) / (3 * n1 * n2));
          const zCrit = normalQuantile(1 - alpha / 2);
          let rrbLow, rrbHigh;
          if (Math.abs(rrb) >= 0.999999) {
            rrbLow = rrb > 0 ? Math.tanh(Math.atanh(0.999999) - zCrit * seRrb) : -1;
            rrbHigh = rrb < 0 ? Math.tanh(Math.atanh(-0.999999) + zCrit * seRrb) : 1;
          } else {
            const zR = Math.atanh(rrb);
            rrbLow = Math.tanh(zR - zCrit * seRrb);
            rrbHigh = Math.tanh(zR + zCrit * seRrb);
          }

          const rosenthalR = zMW / Math.sqrt(N);
          const vda = u1gt2 / (n1 * n2);

          mwEffectRows.push({
            variable: dv,
            metric: "Rank-Biserial r (Cliff's δ)",
            estimate: rrb,
            se: seRrb,
            ciLow: rrbLow,
            ciHigh: rrbHigh
          });
          mwEffectRows.push({
            variable: dv,
            metric: "Rosenthal's r (Z / √N)",
            estimate: rosenthalR,
            se: null,
            ciLow: null,
            ciHigh: null
          });
          mwEffectRows.push({
            variable: dv,
            metric: "Vargha-Delaney A (P[G1 > G2])",
            estimate: vda,
            se: null,
            ciLow: 0.5 * (rrbLow + 1),
            ciHigh: 0.5 * (rrbHigh + 1)
          });
        }
      }

      // 4. Brunner-Munzel Test (Optional)
      if (opts.brunnerMunzel) {
        const bm = brunnerMunzelTest(g1, g2, alpha, alternative);
        bmTestRows.push({
          variable: dv,
          stat: bm.stat,
          df: bm.df,
          p: bm.p,
          pHat: bm.pHat,
          ciLow: bm.ciLow,
          ciHigh: bm.ciHigh
        });
      }

      // 5. Assumption Checks: Equality of Variances
      if (opts.equalityVariances) {
        const levMean = leveneFamilyTest(g1, g2, "mean");
        const bfMed = leveneFamilyTest(g1, g2, "median");
        varTestRows.push({
          variable: dv,
          test: "Levene's (Mean)",
          f: levMean.f,
          df1: levMean.df1,
          df2: levMean.df2,
          p: levMean.p
        });
        varTestRows.push({
          variable: dv,
          test: "Brown-Forsythe (Median)",
          f: bfMed.f,
          df1: bfMed.df1,
          df2: bfMed.df2,
          p: bfMed.p
        });

        if (opts.varianceRatioF) {
          let fRatio, pF;
          if (s2.variance === 0) {
            fRatio = s1.variance === 0 ? 1 : Infinity;
            pF = s1.variance === 0 ? 1 : 0;
          } else {
            fRatio = s1.variance / s2.variance;
            const upperP = fPValue(fRatio, n1 - 1, n2 - 1);
            pF = Math.min(1, 2 * Math.min(upperP, 1 - upperP));
          }
          varTestRows.push({
            variable: dv,
            test: "Variance Ratio (F-test)",
            f: fRatio,
            df1: n1 - 1,
            df2: n2 - 1,
            p: pF
          });
        }
      }

      // 6. Assumption Checks: Normality per Group
      if (opts.normalityTest) {
        const sw1 = shapiroWilkTest(g1);
        const sw2 = shapiroWilkTest(g2);
        const ks1 = lillieforsKSTest(g1);
        const ks2 = lillieforsKSTest(g2);

        normTestRows.push({
          variable: dv,
          group: gLabel1,
          n: n1,
          swStat: sw1.stat,
          swP: sw1.p,
          ksStat: ks1.stat,
          ksP: ks1.p
        });
        normTestRows.push({
          variable: dv,
          group: gLabel2,
          n: n2,
          swStat: sw2.stat,
          swP: sw2.p,
          ksStat: ks2.stat,
          ksP: ks2.p
        });
      }

      // 7. Plots
      if (opts.plotDescriptives) {
        chartBlocks.push({
          id: `chart_desc_${dv}`,
          type: "chart",
          title: `Descriptives Plot — ${dv} by ${groupVar}`,
          renderType: "svg",
          svg: buildDescriptivesPlotSVG(dv, gLabel1, gLabel2, s1, s2, ciLevel),
          footnotes: [`Error bars represent ${ciLevel}% confidence intervals of the group means.`]
        });
      }
      if (opts.plotBoxplot) {
        chartBlocks.push({
          id: `chart_box_${dv}`,
          type: "chart",
          title: `Comparative Boxplot — ${dv} by ${groupVar}`,
          renderType: "svg",
          svg: buildComparativeBoxplotSVG(dv, gLabel1, gLabel2, s1, s2),
          footnotes: ["Whiskers extend to the most extreme observations within 1.5 × IQR; open red circles indicate outliers."]
        });
      }
      if (opts.plotQQ) {
        chartBlocks.push({
          id: `chart_qq_${dv}`,
          type: "chart",
          title: `Normal Q-Q Plot — ${dv} by ${groupVar}`,
          renderType: "svg",
          svg: buildQQPlotSVG(dv, gLabel1, gLabel2, s1, s2),
          footnotes: ["Dashed red line denotes theoretical standard normal quantiles (y = x)."]
        });
      }
    }

    /* ========================================================================
     * ASSEMBLE STANDARDIZED APA OUTPUT BLOCKS
     * ====================================================================== */

    // Table 1: Group Descriptives
    if (descRows.length > 0) {
      const cols = [
        { key: "variable", label: "Variable", align: "left", format: "text" },
        { key: "group", label: groupVar, align: "left", format: "text" },
        { key: "n", label: "N", align: "right", format: "integer" },
        { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
        { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
        { key: "median", label: "Median", align: "right", format: "number", decimals: 3 },
        { key: "iqr", label: "IQR", align: "right", format: "number", decimals: 3 }
      ];
      if (showCI) {
        cols.push(
          { key: "ciLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
        );
      }
      blocks.push({
        id: "tbl_group_descriptives",
        type: "table",
        title: "Group Descriptives",
        columns: cols,
        rows: descRows,
        footnotes: [
          `Grouping variable: ${groupVar} (Group 1 = ${gLabel1}; Group 2 = ${gLabel2}).`,
          showCI ? `Confidence intervals for group means are computed using the exact Student's t distribution (df = n − 1).` : ""
        ].filter(Boolean)
      });
    }

    // Table 2: Independent Samples T-Test (Parametric)
    if (paramTestRows.length > 0) {
      const cols = [
        { key: "variable", label: "Variable", align: "left", format: "text" },
        { key: "test", label: "Test", align: "left", format: "text" },
        { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ];
      if (opts.locationParam) {
        cols.push(
          { key: "diff", label: "Mean Difference", align: "right", format: "number", decimals: 3 },
          { key: "seDiff", label: "SE Difference", align: "right", format: "number", decimals: 3 }
        );
      }
      if (showCI && opts.locationParam) {
        cols.push(
          { key: "ciLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
        );
      }
      const notes = [
        `Alternative hypothesis: H₁ (${altLabelMap[alternative]}). Mean Difference = (${gLabel1}) − (${gLabel2}).`
      ];
      if (showCI && opts.locationParam && alternative !== "two-sided") {
        notes.push(`Confidence intervals for the mean difference are two-sided at the ${ciLevel}% level.`);
      }
      if (opts.yuenT) {
        notes.push("Yuen's test reports the difference of 20% symmetrically trimmed means with Winsorized variance standard errors.");
      }

      blocks.push({
        id: "tbl_parametric_ttest",
        type: "table",
        title: "Independent Samples T-Test",
        columns: cols,
        rows: paramTestRows,
        footnotes: notes
      });
    }

    // Table 3: Parametric Effect Sizes
    if (paramEffectRows.length > 0) {
      const cols = [
        { key: "variable", label: "Variable", align: "left", format: "text" },
        { key: "metric", label: "Effect Size", align: "left", format: "text" },
        { key: "estimate", label: "Point Estimate", align: "right", format: "number", decimals: 3 }
      ];
      if (showCI) {
        cols.push(
          { key: "ciLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
        );
      }
      blocks.push({
        id: "tbl_parametric_effect_sizes",
        type: "table",
        title: "Independent Samples Effect Sizes (Parametric)",
        columns: cols,
        rows: paramEffectRows,
        footnotes: [
          `Positive values indicate (${gLabel1}) > (${gLabel2}).`,
          "Cohen's d (Pooled), Hedges' g (exact Gamma correction), and Glass's Δ confidence intervals use the exact noncentral t-distribution; Welch's Cohen's d uses average-variance standardization."
        ]
      });
    }

    // Table 4: Mann-Whitney Ranks
    if (mwRankRows.length > 0) {
      blocks.push({
        id: "tbl_mw_ranks",
        type: "table",
        title: "Mann-Whitney U Test — Ranks",
        columns: [
          { key: "variable", label: "Variable", align: "left", format: "text" },
          { key: "group", label: groupVar, align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "meanRank", label: "Mean Rank", align: "right", format: "number", decimals: 2 },
          { key: "sumRanks", label: "Sum of Ranks", align: "right", format: "number", decimals: 2 }
        ],
        rows: mwRankRows,
        footnotes: [
          anyTiesFound ? "Tied observations were assigned average ranks (midranks)." : "No tied ranks were detected."
        ]
      });
    }

    // Table 5: Mann-Whitney U Test Statistics
    if (mwTestRows.length > 0) {
      const cols = [
        { key: "variable", label: "Variable", align: "left", format: "text" },
        { key: "uStat", label: "Mann-Whitney U", align: "right", format: "number", decimals: 1 },
        { key: "wilcoxonW", label: "Wilcoxon W", align: "right", format: "number", decimals: 1 },
        { key: "wJasp", label: "W (G1 > G2)", align: "right", format: "number", decimals: 1 },
        { key: "z", label: "Z", align: "right", format: "number", decimals: 3 },
        { key: "pAsymp", label: "p (Asymp.)", align: "right", format: "pvalue", decimals: 3 }
      ];
      if (anyExactUsed) {
        cols.push({ key: "pExact", label: "p (Exact)", align: "right", format: "pvalue", decimals: 3 });
      }
      if (opts.locationParam) {
        cols.push({ key: "hlEst", label: "Hodges-Lehmann", align: "right", format: "number", decimals: 3 });
        if (showCI) {
          cols.push(
            { key: "hlLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
            { key: "hlHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
          );
        }
      }

      const mwNotes = [
        `Alternative hypothesis: H₁ (${altLabelMap[alternative]}). Mann-Whitney U and Wilcoxon W follow SPSS conventions; W (G1 > G2) follows JASP/R conventions.`,
        `Asymptotic Z includes tie correction${opts.mwContinuity ? " and 0.5 continuity correction" : " (without continuity correction, SPSS default)"}. Positive Z indicates (${gLabel1}) > (${gLabel2}).`
      ];
      if (anyExactUsed) {
        mwNotes.push("Exact p-value computed via exact permutation distribution (available for N ≤ 40 without ties).");
      }
      if (opts.locationParam) {
        mwNotes.push("Hodges-Lehmann estimate is the median of all pairwise differences (G1 − G2) with Moses confidence intervals.");
      }
      if (anyHLSkipped) {
        mwNotes.push("Hodges-Lehmann skipped for variable(s) exceeding 250,000 pairwise comparisons.");
      }

      blocks.push({
        id: "tbl_mann_whitney",
        type: "table",
        title: "Mann-Whitney U Test",
        columns: cols,
        rows: mwTestRows,
        footnotes: mwNotes
      });
    }

    // Table 6: Non-Parametric Effect Sizes
    if (mwEffectRows.length > 0) {
      const cols = [
        { key: "variable", label: "Variable", align: "left", format: "text" },
        { key: "metric", label: "Effect Size", align: "left", format: "text" },
        { key: "estimate", label: "Point Estimate", align: "right", format: "number", decimals: 3 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 3 }
      ];
      if (showCI) {
        cols.push(
          { key: "ciLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
        );
      }
      blocks.push({
        id: "tbl_nonparam_effect_sizes",
        type: "table",
        title: "Non-Parametric Effect Sizes",
        columns: cols,
        rows: mwEffectRows,
        footnotes: [
          `Rank-Biserial correlation r = 2·W(G1>G2)/(n₁·n₂) − 1 (algebraically equivalent to Cliff's δ); SE = √((N + 1)/(3·n₁·n₂)) with Fisher-z transformed CI.`,
          `Vargha-Delaney A estimates P(${gLabel1} > ${gLabel2}) + 0.5·P(${gLabel1} = ${gLabel2}).`
        ]
      });
    }

    // Table 7: Brunner-Munzel Test (Optional)
    if (bmTestRows.length > 0) {
      const cols = [
        { key: "variable", label: "Variable", align: "left", format: "text" },
        { key: "stat", label: "BM Statistic", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
        { key: "pHat", label: "P(G1 > G2)", align: "right", format: "number", decimals: 3 }
      ];
      if (showCI) {
        cols.push(
          { key: "ciLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
        );
      }
      blocks.push({
        id: "tbl_brunner_munzel",
        type: "table",
        title: "Brunner-Munzel Test (Stochastic Equality)",
        columns: cols,
        rows: bmTestRows,
        footnotes: [
          `Tests H₀: P(${gLabel1} > ${gLabel2}) + 0.5·P(${gLabel1} = ${gLabel2}) = 0.5 without assuming equal variances or identical distribution shapes (Brunner & Munzel, 2000).`
        ]
      });
    }

    // Table 8: Assumption Check — Equality of Variances
    if (varTestRows.length > 0) {
      blocks.push({
        id: "tbl_equality_variances",
        type: "table",
        title: "Test of Equality of Variances",
        columns: [
          { key: "variable", label: "Variable", align: "left", format: "text" },
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
          { key: "df1", label: "df1", align: "right", format: "integer" },
          { key: "df2", label: "df2", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: varTestRows,
        footnotes: [
          "Levene's test centers deviations on group means (SPSS default); Brown-Forsythe centers deviations on group medians (JASP default)."
        ]
      });
    }

    // Table 9: Assumption Check — Normality per Group
    if (normTestRows.length > 0) {
      blocks.push({
        id: "tbl_normality_checks",
        type: "table",
        title: "Tests of Normality (by Group)",
        columns: [
          { key: "variable", label: "Variable", align: "left", format: "text" },
          { key: "group", label: groupVar, align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "swStat", label: "Shapiro-Wilk W", align: "right", format: "number", decimals: 3 },
          { key: "swP", label: "SW p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ksStat", label: "Lilliefors D", align: "right", format: "number", decimals: 3 },
          { key: "ksP", label: "KS p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: normTestRows,
        footnotes: [
          "Shapiro-Wilk uses Royston's AS R94 algorithm (3 ≤ n ≤ 5000). Kolmogorov-Smirnov applies the Lilliefors significance correction (n ≥ 5)."
        ]
      });
    }

    // Table 10: Hotelling's T-Square Multivariate Test (Optional, p >= 2)
    if (opts.hotellingT2 && depVars.length >= 2) {
      const rows1 = [];
      const rows2 = [];
      for (let r = 0; r < totalRows; r++) {
        if (!listwiseMask[r]) continue;
        const vec = depVars.map((dv) => Number(dvCols[dv][r]));
        if (String(gCol[r]) === gKey1) rows1.push(vec);
        else rows2.push(vec);
      }

      if (rows1.length < 2 || rows2.length < 2) {
        blocks.push({
          id: "notice_hotelling_n",
          type: "notice",
          level: "warning",
          message: `Hotelling's T² skipped: listwise deletion left insufficient observations (${gLabel1}: n = ${rows1.length}, ${gLabel2}: n = ${rows2.length}).`
        });
      } else {
        const hot = hotellingT2Test(rows1, rows2);
        if (hot.error) {
          blocks.push({
            id: "notice_hotelling_err",
            type: "notice",
            level: "warning",
            message: hot.error
          });
        } else {
          blocks.push({
            id: "tbl_hotelling_t2",
            type: "table",
            title: "Hotelling's T² Multivariate Test",
            columns: [
              { key: "t2", label: "Hotelling's T²", align: "right", format: "number", decimals: 3 },
              { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
              { key: "df1", label: "df1", align: "right", format: "integer" },
              { key: "df2", label: "df2", align: "right", format: "integer" },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
              { key: "d2", label: "Mahalanobis D²", align: "right", format: "number", decimals: 3 },
              { key: "wilks", label: "Wilks' Λ", align: "right", format: "number", decimals: 3 },
              { key: "eta2", label: "Partial η²", align: "right", format: "number", decimals: 3 }
            ],
            rows: [
              {
                t2: hot.t2,
                f: hot.f,
                df1: hot.df1,
                df2: hot.df2,
                p: hot.p,
                d2: hot.mahalanobisD2,
                wilks: hot.wilksLambda,
                eta2: hot.partialEta2
              }
            ],
            footnotes: [
              `Simultaneous test across ${depVars.length} dependent variables using listwise deletion (${gLabel1}: n = ${hot.n1}, ${gLabel2}: n = ${hot.n2}; N = ${hot.n1 + hot.n2}).`
            ]
          });
        }
      }
    }

    // Append SVG Charts
    for (const chart of chartBlocks) blocks.push(chart);

    const subtitleParts = [
      `Grouping: ${groupVar} (${gLabel1} vs. ${gLabel2})`,
      `H₁: ${altLabelMap[alternative]}`,
      `Missing: ${missingMode === "listwise" ? "Listwise" : "Analysis by analysis"}`
    ];

    return {
      title: "Independent Samples T-Test & Mann-Whitney U Test",
      subtitle: subtitleParts.join(" | "),
      meta: {
        nUsed: missingMode === "listwise" ? listwiseUsed : maxUsed,
        nExcluded: missingMode === "listwise" ? totalRows - listwiseUsed : maxExcluded
      },
      blocks
    };
  }
};
