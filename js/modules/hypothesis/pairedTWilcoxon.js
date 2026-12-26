/**
 * SAT Module: Paired Samples T-Test & Wilcoxon Signed-Rank Test
 * Path: js/modules/hypothesis/pairedTWilcoxon.js
 * Engine: js-sync (Pure Vanilla JS, zero external dependencies)
 * Architecture: SPEC.md v1.2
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

import {
  zeros,
  transpose,
  matMul,
  invertMatrix
} from "../../core/math/linalg.js";

const EPS = 1e-12;

/* ============================================================================
 * 1. DESCRIPTIVE & HELPER UTILITIES
 * ========================================================================== */

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function mean(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return arr.length > 0 ? s / arr.length : NaN;
}

function variance(arr, m = mean(arr)) {
  const n = arr.length;
  if (n < 2) return NaN;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - m;
    ss += d * d;
  }
  return ss / (n - 1);
}

function stdDev(arr, m = mean(arr)) {
  const v = variance(arr, m);
  return Number.isFinite(v) ? Math.sqrt(Math.max(0, v)) : NaN;
}

function covariance(a, b, ma = mean(a), mb = mean(b)) {
  const n = a.length;
  if (n < 2) return NaN;
  let s = 0;
  for (let i = 0; i < n; i++) s += (a[i] - ma) * (b[i] - mb);
  return s / (n - 1);
}

function quantileSorted(sorted, q) {
  const n = sorted.length;
  if (n === 0) return NaN;
  if (n === 1) return sorted[0];
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

function pearsonCorrelation(x, y) {
  const n = x.length;
  if (n < 2) return { r: null, p: null };
  const mx = mean(x);
  const my = mean(y);
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - mx;
    const dy = y[i] - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }
  if (sxx <= EPS || syy <= EPS) return { r: null, p: null };
  const r = Math.max(-1, Math.min(1, sxy / Math.sqrt(sxx * syy)));
  if (n < 3) return { r, p: null };
  if (Math.abs(r) >= 1 - 1e-15) return { r, p: 0 };
  const t = r * Math.sqrt((n - 2) / (1 - r * r));
  const p = studentTPValueTwoTailed(t, n - 2);
  return { r, p };
}

function escapeXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function niceTickStep(range, targetTicks = 5) {
  if (!Number.isFinite(range) || range <= 0) return 1;
  const rough = range / targetTicks;
  const pow10 = Math.pow(10, Math.floor(Math.log10(rough)));
  const frac = rough / pow10;
  let nice = 1;
  if (frac <= 1.5) nice = 1;
  else if (frac <= 3) nice = 2;
  else if (frac <= 7) nice = 5;
  else nice = 10;
  return nice * pow10;
}

function formatTick(val) {
  if (Math.abs(val) < 1e-10) return "0";
  if (Math.abs(val) >= 10000 || Math.abs(val) < 0.01) return val.toExponential(1);
  return Number(val.toFixed(2)).toString();
}

/* ============================================================================
 * 2. EXACT NONCENTRAL T CDF & CONFIDENCE INTERVAL FOR COHEN'S d_z / HEDGES' g_z
 * ========================================================================== */

/**
 * Exact noncentral Student-t CDF P(T_{df, ncp} <= t) via Poisson-weighted
 * incomplete beta series (Lenth AS 243 principle) with normal fallback for
 * extreme |ncp| or very large df.
 */
function noncentralTCDF(t, df, ncp) {
  if (!Number.isFinite(t) || !Number.isFinite(df) || !Number.isFinite(ncp)) return NaN;
  if (Math.abs(ncp) < 1e-12) return studentTCDF(t, df);
  if (t < 0) return 1 - noncentralTCDF(-t, df, -ncp);
  if (t === 0) return normalCDF(-ncp);

  // Accurate normal approximation when |ncp| > 30 or df > 1000
  if (Math.abs(ncp) > 30 || df > 1000) {
    const z = (t * (1 - 1 / (4 * df)) - ncp) / Math.sqrt(1 + (t * t) / (2 * df));
    return normalCDF(z);
  }

  const x = (t * t) / (t * t + df);
  const lambda = 0.5 * ncp * ncp;
  const logLam = Math.log(lambda);
  const sgn = ncp >= 0 ? 1 : -1;
  const halfDf = df / 2;

  const evalTerm = (j) => {
    const pJ = Math.exp(-lambda + j * logLam - logGamma(j + 1));
    const qJ = sgn * Math.exp(-lambda + (j + 0.5) * logLam - logGamma(j + 1.5));
    const b1 = regularizedIncompleteBeta(x, j + 0.5, halfDf);
    const b2 = regularizedIncompleteBeta(x, j + 1, halfDf);
    return pJ * b1 + qJ * b2;
  };

  const j0 = Math.floor(lambda);
  let sum = evalTerm(j0);

  for (let j = j0 + 1; j <= j0 + 250; j++) {
    const term = evalTerm(j);
    sum += term;
    if (Math.abs(term) < 1e-14) break;
  }
  for (let j = j0 - 1; j >= 0; j--) {
    const term = evalTerm(j);
    sum += term;
    if (Math.abs(term) < 1e-14) break;
  }

  return Math.max(0, Math.min(1, normalCDF(-ncp) + 0.5 * sum));
}

/**
 * Invert noncentral t CDF for ncp given observed t, df, and target CDF prob.
 * Note: P(T_{df, ncp} <= t) is strictly decreasing in ncp.
 */
function findNoncentralTNcp(t, df, targetProb) {
  let lo = t;
  let hi = t;
  let step = Math.max(1, Math.abs(t) * 0.25 + 1);

  // Move lo downward until CDF(lo) >= targetProb
  for (let k = 0; k < 60 && noncentralTCDF(t, df, lo) < targetProb; k++) {
    hi = lo;
    lo -= step;
    step *= 2;
  }
  // Move hi upward until CDF(hi) <= targetProb
  step = Math.max(1, Math.abs(t) * 0.25 + 1);
  for (let k = 0; k < 60 && noncentralTCDF(t, df, hi) > targetProb; k++) {
    lo = hi;
    hi += step;
    step *= 2;
  }

  for (let iter = 0; iter < 55; iter++) {
    const mid = 0.5 * (lo + hi);
    const pMid = noncentralTCDF(t, df, mid);
    if (pMid > targetProb) lo = mid;
    else hi = mid;
    if (Math.abs(hi - lo) < 1e-9) break;
  }
  return 0.5 * (lo + hi);
}

/**
 * Exact Hedges' correction factor J(df) = Gamma(df/2) / (sqrt(df/2) * Gamma((df-1)/2))
 * Matches SPSS 27+ Paired-Samples Effect Sizes.
 */
function hedgesJ(df) {
  if (df <= 1) return 1;
  if (df > 200) return 1 - 3 / (4 * df - 1);
  return Math.exp(logGamma(df / 2) - 0.5 * Math.log(df / 2) - logGamma((df - 1) / 2));
}

function cohenDzCI(tStat, n, ciLevel) {
  const df = n - 1;
  const alpha = 1 - ciLevel / 100;
  if (!Number.isFinite(tStat) || df < 1) return { lower: null, upper: null };
  const ncpLow = findNoncentralTNcp(tStat, df, 1 - alpha / 2);
  const ncpHigh = findNoncentralTNcp(tStat, df, alpha / 2);
  const sqrtN = Math.sqrt(n);
  return { lower: ncpLow / sqrtN, upper: ncpHigh / sqrtN };
}

/* ============================================================================
 * 3. WILCOXON SIGNED-RANK, EXACT P-VALUE & HODGES-LEHMANN (O(n log n))
 * ========================================================================== */

/**
 * Exact p-value for Wilcoxon Signed-Rank W+ when nEff <= 50 and no ties in |d|.
 * Uses step-normalized dynamic programming (exact, overflow-free, < 1 ms).
 */
function wilcoxonExactPValue(wPlus, nEff, alternative) {
  if (nEff < 1 || nEff > 50) return null;
  const maxSum = (nEff * (nEff + 1)) / 2;
  const wInt = Math.round(wPlus);
  const dp = new Float64Array(maxSum + 1);
  dp[0] = 1.0;

  let curMax = 0;
  for (let k = 1; k <= nEff; k++) {
    curMax += k;
    for (let s = curMax; s >= 0; s--) {
      dp[s] = 0.5 * dp[s] + (s >= k ? 0.5 * dp[s - k] : 0);
    }
  }

  let pGreater = 0;
  for (let s = wInt; s <= maxSum; s++) pGreater += dp[s];
  let pLess = 0;
  for (let s = 0; s <= wInt; s++) pLess += dp[s];

  if (alternative === "greater") return Math.min(1, pGreater);
  if (alternative === "less") return Math.min(1, pLess);
  return Math.min(1, 2 * Math.min(pGreater, pLess));
}

function countWalshLE(sorted, targetSum) {
  let count = 0;
  let j = sorted.length - 1;
  for (let i = 0; i < sorted.length; i++) {
    while (j >= i && sorted[i] + sorted[j] > targetSum) j--;
    if (j < i) break;
    count += j - i + 1;
  }
  return count;
}

function selectWalshKth(sorted, k) {
  let lo = sorted[0];
  let hi = sorted[sorted.length - 1];
  for (let iter = 0; iter < 60; iter++) {
    const mid = 0.5 * (lo + hi);
    if (countWalshLE(sorted, 2 * mid) >= k) hi = mid;
    else lo = mid;
  }
  return hi;
}

function computeHodgesLehmann(nonZeroDiffs, sigmaW, ciLevel) {
  const m = nonZeroDiffs.length;
  if (m === 0) return { estimate: null, ciLow: null, ciHigh: null };
  const sorted = nonZeroDiffs.slice().sort((a, b) => a - b);
  const totalWalsh = (m * (m + 1)) / 2;

  let estimate;
  if (totalWalsh % 2 === 1) {
    estimate = selectWalshKth(sorted, (totalWalsh + 1) / 2);
  } else {
    const a = selectWalshKth(sorted, totalWalsh / 2);
    const b = selectWalshKth(sorted, totalWalsh / 2 + 1);
    estimate = 0.5 * (a + b);
  }

  let ciLow = null;
  let ciHigh = null;
  if (m >= 2 && sigmaW > 0) {
    const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
    const kLow = Math.max(1, Math.min(totalWalsh, Math.floor(totalWalsh / 2 - zCrit * sigmaW)));
    const kHigh = Math.max(1, Math.min(totalWalsh, totalWalsh - kLow + 1));
    ciLow = selectWalshKth(sorted, Math.min(kLow, kHigh));
    ciHigh = selectWalshKth(sorted, Math.max(kLow, kHigh));
  }
  return { estimate, ciLow, ciHigh };
}

function computeWilcoxon(diffs, alternative, useContinuity, wantExact, ciLevel) {
  const nTotal = diffs.length;
  const nonZero = [];
  const nonZeroVals = [];
  let tiesZero = 0;

  for (let i = 0; i < nTotal; i++) {
    const d = diffs[i];
    if (Math.abs(d) <= EPS) {
      tiesZero++;
    } else {
      nonZero.push({ absVal: Math.abs(d), sign: d > 0 ? 1 : -1 });
      nonZeroVals.push(d);
    }
  }

  const nEff = nonZero.length;
  if (nEff === 0) {
    return {
      nTotal, nEff: 0, nNeg: 0, nPos: 0, tiesZero,
      meanRankNeg: null, sumRankNeg: 0, meanRankPos: null, sumRankPos: 0,
      wPlus: 0, wMin: 0, z: 0, pAsymp: 1, pExact: wantExact ? 1 : null,
      hasRankTies: false, rB: 0, rBSe: null, rBCiLow: null, rBCiHigh: null,
      hl: { estimate: 0, ciLow: null, ciHigh: null }
    };
  }

  nonZero.sort((a, b) => a.absVal - b.absVal);

  let sumTieCubed = 0;
  let hasRankTies = false;
  let i = 0;
  while (i < nEff) {
    let j = i + 1;
    while (j < nEff && Math.abs(nonZero[j].absVal - nonZero[i].absVal) <= EPS) j++;
    const count = j - i;
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) nonZero[k].rank = avgRank;
    if (count > 1) {
      hasRankTies = true;
      sumTieCubed += count * (count * count - 1);
    }
    i = j;
  }

  let sumRankPos = 0;
  let sumRankNeg = 0;
  let nPos = 0;
  let nNeg = 0;
  for (let k = 0; k < nEff; k++) {
    if (nonZero[k].sign > 0) {
      sumRankPos += nonZero[k].rank;
      nPos++;
    } else {
      sumRankNeg += nonZero[k].rank;
      nNeg++;
    }
  }

  const meanRankPos = nPos > 0 ? sumRankPos / nPos : 0;
  const meanRankNeg = nNeg > 0 ? sumRankNeg / nNeg : 0;
  const wPlus = sumRankPos;
  const wMin = Math.min(sumRankPos, sumRankNeg);
  const totalRankSum = (nEff * (nEff + 1)) / 2;
  const meanW = totalRankSum / 2;
  const varW = (nEff * (nEff + 1) * (2 * nEff + 1)) / 24 - sumTieCubed / 48;
  const sigmaW = varW > EPS ? Math.sqrt(varW) : 0;

  let z = 0;
  let pAsymp = 1;
  if (sigmaW > 0) {
    let num = wPlus - meanW;
    if (useContinuity) {
      if (alternative === "two.sided") {
        num = Math.abs(num) <= 0.5 ? 0 : Math.sign(num) * (Math.abs(num) - 0.5);
      } else if (alternative === "greater") {
        num -= 0.5;
      } else {
        num += 0.5;
      }
    }
    z = num / sigmaW;
    if (alternative === "greater") pAsymp = 1 - normalCDF(z);
    else if (alternative === "less") pAsymp = normalCDF(z);
    else pAsymp = 2 * (1 - normalCDF(Math.abs(z)));
    pAsymp = Math.max(0, Math.min(1, pAsymp));
  }

  let pExact = null;
  if (wantExact && nEff <= 50 && !hasRankTies) {
    pExact = wilcoxonExactPValue(wPlus, nEff, alternative);
  }

  // Matched-Pairs Rank-Biserial Correlation (Kerby, 2014; JASP)
  const rB = totalRankSum > 0 ? (sumRankPos - sumRankNeg) / totalRankSum : 0;
  const rBSe = totalRankSum > 0 ? (2 * sigmaW) / totalRankSum : null;
  let rBCiLow = null;
  let rBCiHigh = null;
  if (rBSe !== null && Number.isFinite(rBSe)) {
    const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
    const clamped = Math.max(-0.999999, Math.min(0.999999, rB));
    const zr = Math.atanh(clamped);
    rBCiLow = Math.tanh(zr - zCrit * rBSe);
    rBCiHigh = Math.tanh(zr + zCrit * rBSe);
  }

  const hl = computeHodgesLehmann(nonZeroVals, sigmaW, ciLevel);

  return {
    nTotal, nEff, nNeg, nPos, tiesZero,
    meanRankNeg, sumRankNeg, meanRankPos, sumRankPos,
    wPlus, wMin, z, pAsymp, pExact, hasRankTies,
    rB, rBSe, rBCiLow, rBCiHigh, hl
  };
}

/* ============================================================================
 * 4. SIGN TEST (EXACT BINOMIAL & ASYMPTOTIC Z — SPSS 2-RELATED-SAMPLES)
 * ========================================================================== */

function binomialPMFHalf(k, n) {
  return Math.exp(logGamma(n + 1) - logGamma(k + 1) - logGamma(n - k + 1) - n * Math.LN2);
}

function computeSignTest(diffs, alternative) {
  let nPos = 0;
  let nNeg = 0;
  let nTies = 0;
  for (let i = 0; i < diffs.length; i++) {
    if (diffs[i] > EPS) nPos++;
    else if (diffs[i] < -EPS) nNeg++;
    else nTies++;
  }
  const nEff = nPos + nNeg;
  if (nEff === 0) {
    return { nPos, nNeg, nTies, nEff: 0, z: 0, pExact: 1, pAsymp: 1 };
  }

  // Exact Binomial p-value (computed safely via logGamma)
  let pExact = null;
  if (nEff <= 1000) {
    if (alternative === "greater") {
      let s = 0;
      for (let k = nPos; k <= nEff; k++) s += binomialPMFHalf(k, nEff);
      pExact = Math.min(1, s);
    } else if (alternative === "less") {
      let s = 0;
      for (let k = 0; k <= nPos; k++) s += binomialPMFHalf(k, nEff);
      pExact = Math.min(1, s);
    } else {
      const m = Math.min(nPos, nNeg);
      let s = 0;
      for (let k = 0; k <= m; k++) s += binomialPMFHalf(k, nEff);
      pExact = Math.min(1, 2 * s);
    }
  }

  // Continuity-corrected Asymptotic Z (SPSS standard)
  const diff = nPos - nEff / 2;
  const sd = Math.sqrt(nEff) / 2;
  let num = diff;
  if (alternative === "two.sided") {
    num = Math.abs(diff) <= 0.5 ? 0 : Math.sign(diff) * (Math.abs(diff) - 0.5);
  } else if (alternative === "greater") {
    num -= 0.5;
  } else {
    num += 0.5;
  }
  const z = num / sd;
  let pAsymp;
  if (alternative === "greater") pAsymp = 1 - normalCDF(z);
  else if (alternative === "less") pAsymp = normalCDF(z);
  else pAsymp = 2 * (1 - normalCDF(Math.abs(z)));
  pAsymp = Math.max(0, Math.min(1, pAsymp));

  return { nPos, nNeg, nTies, nEff, z, pExact, pAsymp };
}

/* ============================================================================
 * 5. EXACT ROYSTON (1992/1995) SHAPIRO-WILK NORMALITY TEST
 * ========================================================================== */

function polyEval(coeffs, x) {
  let res = 0;
  for (let i = 0; i < coeffs.length; i++) res = res * x + coeffs[i];
  return res;
}

function shapiroWilk(arr) {
  const n = arr.length;
  if (n < 3 || n > 5000) return { W: null, p: null };

  const x = arr.slice().sort((a, b) => a - b);
  const range = x[n - 1] - x[0];
  if (range <= EPS) return { W: null, p: null };

  // Compute expected normal order statistics m_i
  const m = new Float64Array(n);
  let mSumSq = 0;
  for (let i = 0; i < n; i++) {
    const mi = normalQuantile((i + 1 - 0.375) / (n + 0.25));
    m[i] = mi;
    mSumSq += mi * mi;
  }

  // Royston (1995) AS R94 weights a_i
  const a = new Float64Array(n);
  const c1 = [-2.706056, 4.434685, -2.071190, -0.147981, 0.221157, 0];
  const c2 = [-3.582633, 5.682633, -1.752461, -0.293762, 0.042981, 0];
  const u = 1 / Math.sqrt(n);

  if (n === 3) {
    a[0] = -Math.SQRT1_2;
    a[1] = 0;
    a[2] = Math.SQRT1_2;
  } else {
    const cNorm = m[n - 1] / Math.sqrt(mSumSq);
    c1[5] = cNorm;
    a[n - 1] = polyEval(c1, u);
    a[0] = -a[n - 1];

    let phi;
    if (n <= 5) {
      phi = (mSumSq - 2 * m[n - 1] * m[n - 1]) / (1 - 2 * a[n - 1] * a[n - 1]);
      const invSqrtPhi = 1 / Math.sqrt(phi);
      for (let i = 1; i < n - 1; i++) a[i] = m[i] * invSqrtPhi;
    } else {
      c2[5] = m[n - 2] / Math.sqrt(mSumSq);
      a[n - 2] = polyEval(c2, u);
      a[1] = -a[n - 2];
      phi =
        (mSumSq - 2 * m[n - 1] * m[n - 1] - 2 * m[n - 2] * m[n - 2]) /
        (1 - 2 * a[n - 1] * a[n - 1] - 2 * a[n - 2] * a[n - 2]);
      const invSqrtPhi = 1 / Math.sqrt(phi);
      for (let i = 2; i < n - 2; i++) a[i] = m[i] * invSqrtPhi;
    }
  }

  const mx = mean(x);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += a[i] * x[i];
    const d = x[i] - mx;
    den += d * d;
  }
  const W = Math.min(1, Math.max(0, (num * num) / den));

  let p;
  if (n === 3) {
    const pi6 = 6 / Math.PI;
    const stqr = Math.asin(Math.sqrt(0.75));
    p = pi6 * (Math.asin(Math.sqrt(W)) - stqr);
  } else if (n <= 11) {
    const gamma = 0.459 * n - 2.273;
    const wLog = Math.log(Math.max(1e-15, 1 - W));
    if (gamma - wLog <= 0) {
      p = 0;
    } else {
      const y = -Math.log(gamma - wLog);
      const mu = -0.0006714 * n * n * n + 0.025054 * n * n - 0.39978 * n + 0.5440;
      const sigma = Math.exp(-0.0020322 * n * n * n + 0.062767 * n * n - 0.77857 * n + 1.3822);
      p = 1 - normalCDF((y - mu) / sigma);
    }
  } else {
    const lnN = Math.log(n);
    const y = Math.log(Math.max(1e-15, 1 - W));
    const mu = 0.0038915 * lnN * lnN * lnN - 0.083751 * lnN * lnN - 0.31082 * lnN - 1.5861;
    const sigma = Math.exp(0.0030302 * lnN * lnN - 0.082676 * lnN - 0.4803);
    p = 1 - normalCDF((y - mu) / sigma);
  }

  return { W, p: Math.max(0, Math.min(1, p)) };
}

/* ============================================================================
 * 6. SVG CHART GENERATORS (APA STYLE, ZERO DEPENDENCIES)
 * ========================================================================== */

function buildDescriptivesPlotSVG(pairLabel, name1, name2, m1, se1, m2, se2, tCrit, ciLevel) {
  const W = 540;
  const H = 290;
  const padL = 68;
  const padR = 32;
  const padT = 36;
  const padB = 52;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const lo1 = m1 - tCrit * se1;
  const hi1 = m1 + tCrit * se1;
  const lo2 = m2 - tCrit * se2;
  const hi2 = m2 + tCrit * se2;

  let yMin = Math.min(lo1, lo2);
  let yMax = Math.max(hi1, hi2);
  const rawRange = yMax - yMin;
  const margin = rawRange > EPS ? rawRange * 0.18 : Math.max(1, Math.abs(m1) * 0.1);
  yMin -= margin;
  yMax += margin;
  const step = niceTickStep(yMax - yMin, 5);
  yMin = Math.floor(yMin / step) * step;
  yMax = Math.ceil(yMax / step) * step;
  const yRng = yMax - yMin || 1;

  const yPos = (v) => padT + ph - ((v - yMin) / yRng) * ph;
  const x1 = padL + pw * 0.30;
  const x2 = padL + pw * 0.70;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" font-family="Segoe UI, Arial, sans-serif">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">${escapeXml(pairLabel)} — Means with ${ciLevel}% CI</text>`;

  // Gridlines & Y ticks
  for (let v = yMin; v <= yMax + step * 0.001; v += step) {
    const py = yPos(v);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${formatTick(v)}</text>`;
  }

  // Axes
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" stroke-width="1.3"/>`;

  // Connecting line
  svg += `<line x1="${x1.toFixed(1)}" y1="${yPos(m1).toFixed(1)}" x2="${x2.toFixed(1)}" y2="${yPos(m2).toFixed(1)}" stroke="#1e40af" stroke-width="2"/>`;

  // Error bars & points
  const drawPoint = (cx, m, lo, hi, lbl) => {
    const ym = yPos(m);
    const yl = yPos(lo);
    const yh = yPos(hi);
    svg += `<line x1="${cx.toFixed(1)}" y1="${yh.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yl.toFixed(1)}" stroke="#0f172a" stroke-width="1.6"/>`;
    svg += `<line x1="${(cx - 7).toFixed(1)}" y1="${yh.toFixed(1)}" x2="${(cx + 7).toFixed(1)}" y2="${yh.toFixed(1)}" stroke="#0f172a" stroke-width="1.6"/>`;
    svg += `<line x1="${(cx - 7).toFixed(1)}" y1="${yl.toFixed(1)}" x2="${(cx + 7).toFixed(1)}" y2="${yl.toFixed(1)}" stroke="#0f172a" stroke-width="1.6"/>`;
    svg += `<circle cx="${cx.toFixed(1)}" cy="${ym.toFixed(1)}" r="5" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>`;
    svg += `<text x="${cx.toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escapeXml(lbl)}</text>`;
    svg += `<text x="${(cx + 10).toFixed(1)}" y="${(ym + 3.5).toFixed(1)}" text-anchor="start" font-size="10" fill="#334155">${m.toFixed(2)}</text>`;
  };

  drawPoint(x1, m1, lo1, hi1, name1);
  drawPoint(x2, m2, lo2, hi2, name2);
  svg += `</svg>`;
  return svg;
}

function buildComparativeBoxplotSVG(pairLabel, name1, name2, arr1, arr2) {
  const W = 540;
  const H = 300;
  const padL = 68;
  const padR = 32;
  const padT = 36;
  const padB = 50;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const s1 = arr1.slice().sort((a, b) => a - b);
  const s2 = arr2.slice().sort((a, b) => a - b);
  let yMin = Math.min(s1[0], s2[0]);
  let yMax = Math.max(s1[s1.length - 1], s2[s2.length - 1]);
  const rawRange = yMax - yMin;
  const margin = rawRange > EPS ? rawRange * 0.08 : 1;
  yMin -= margin;
  yMax += margin;
  const step = niceTickStep(yMax - yMin, 5);
  yMin = Math.floor(yMin / step) * step;
  yMax = Math.ceil(yMax / step) * step;
  const yRng = yMax - yMin || 1;
  const yPos = (v) => padT + ph - ((v - yMin) / yRng) * ph;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" font-family="Segoe UI, Arial, sans-serif">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">Comparative Boxplot — ${escapeXml(pairLabel)}</text>`;

  for (let v = yMin; v <= yMax + step * 0.001; v += step) {
    const py = yPos(v);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${formatTick(v)}</text>`;
  }
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" stroke-width="1.3"/>`;

  const drawBox = (sorted, cx, fill, stroke, lbl) => {
    const q1 = quantileSorted(sorted, 0.25);
    const med = quantileSorted(sorted, 0.5);
    const q3 = quantileSorted(sorted, 0.75);
    const iqr = q3 - q1;
    const loFence = q1 - 1.5 * iqr;
    const hiFence = q3 + 1.5 * iqr;

    let minW = q1;
    let maxW = q3;
    const outliers = [];
    for (let i = 0; i < sorted.length; i++) {
      const v = sorted[i];
      if (v < loFence || v > hiFence) outliers.push(v);
      else {
        if (v < minW) minW = v;
        if (v > maxW) maxW = v;
      }
    }

    const bw = 64;
    const hw = bw / 2;
    const yQ1 = yPos(q1);
    const yQ3 = yPos(q3);
    const yMed = yPos(med);
    const yMinW = yPos(minW);
    const yMaxW = yPos(maxW);

    svg += `<line x1="${cx}" y1="${yMinW.toFixed(1)}" x2="${cx}" y2="${yQ1.toFixed(1)}" stroke="${stroke}" stroke-width="1.5"/>`;
    svg += `<line x1="${cx}" y1="${yQ3.toFixed(1)}" x2="${cx}" y2="${yMaxW.toFixed(1)}" stroke="${stroke}" stroke-width="1.5"/>`;
    svg += `<line x1="${cx - 14}" y1="${yMinW.toFixed(1)}" x2="${cx + 14}" y2="${yMinW.toFixed(1)}" stroke="${stroke}" stroke-width="1.5"/>`;
    svg += `<line x1="${cx - 14}" y1="${yMaxW.toFixed(1)}" x2="${cx + 14}" y2="${yMaxW.toFixed(1)}" stroke="${stroke}" stroke-width="1.5"/>`;
    svg += `<rect x="${cx - hw}" y="${yQ3.toFixed(1)}" width="${bw}" height="${Math.max(1, yQ1 - yQ3).toFixed(1)}" fill="${fill}" fill-opacity="0.75" stroke="${stroke}" stroke-width="1.5"/>`;
    svg += `<line x1="${cx - hw}" y1="${yMed.toFixed(1)}" x2="${cx + hw}" y2="${yMed.toFixed(1)}" stroke="#0f172a" stroke-width="2.4"/>`;

    for (let i = 0; i < outliers.length; i++) {
      svg += `<circle cx="${cx}" cy="${yPos(outliers[i]).toFixed(1)}" r="3.5" fill="#dc2626" fill-opacity="0.85"/>`;
    }
    svg += `<text x="${cx}" y="${H - padB + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escapeXml(lbl)}</text>`;
  };

  drawBox(s1, padL + pw * 0.30, "#60a5fa", "#1e3a8a", name1);
  drawBox(s2, padL + pw * 0.70, "#34d399", "#065f46", name2);
  svg += `</svg>`;
  return svg;
}

function buildQQPlotSVG(pairLabel, diffs) {
  const W = 520;
  const H = 300;
  const padL = 64;
  const padR = 28;
  const padT = 36;
  const padB = 48;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const s = diffs.slice().sort((a, b) => a - b);
  const n = s.length;
  const zTh = new Array(n);
  for (let i = 0; i < n; i++) zTh[i] = normalQuantile((i + 0.5) / n);

  const zMin = zTh[0] - 0.25;
  const zMax = zTh[n - 1] + 0.25;
  const zRng = zMax - zMin || 1;

  let yMin = s[0];
  let yMax = s[n - 1];
  const rawRng = yMax - yMin;
  const margin = rawRng > EPS ? rawRng * 0.08 : 1;
  yMin -= margin;
  yMax += margin;
  const yRng = yMax - yMin || 1;

  const xPos = (z) => padL + ((z - zMin) / zRng) * pw;
  const yPos = (v) => padT + ph - ((v - yMin) / yRng) * ph;

  // Quartile-based Q-Q reference line (R / JASP qqline standard)
  const q1Data = quantileSorted(s, 0.25);
  const q3Data = quantileSorted(s, 0.75);
  const z25 = normalQuantile(0.25);
  const z75 = normalQuantile(0.75);
  const slope = (q3Data - q1Data) / (z75 - z25);
  const intercept = q1Data - slope * z25;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" font-family="Segoe UI, Arial, sans-serif">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">Normal Q-Q Plot of Differences — ${escapeXml(pairLabel)}</text>`;

  // Clip plot area for qqline
  svg += `<defs><clipPath id="qqClip_${W}"><rect x="${padL}" y="${padT}" width="${pw}" height="${ph}"/></clipPath></defs>`;

  // Y ticks
  const yStep = niceTickStep(yRng, 5);
  for (let v = Math.ceil(yMin / yStep) * yStep; v <= yMax; v += yStep) {
    const py = yPos(v);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${formatTick(v)}</text>`;
  }

  // X ticks
  const zStep = niceTickStep(zRng, 5);
  for (let z = Math.ceil(zMin / zStep) * zStep; z <= zMax; z += zStep) {
    const px = xPos(z);
    svg += `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${H - padB}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${H - padB + 15}" text-anchor="middle" font-size="10" fill="#475569">${formatTick(z)}</text>`;
  }

  // Axes
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" stroke-width="1.3"/>`;

  // Reference line
  const yLine1 = intercept + slope * zMin;
  const yLine2 = intercept + slope * zMax;
  svg += `<line x1="${xPos(zMin).toFixed(1)}" y1="${yPos(yLine1).toFixed(1)}" x2="${xPos(zMax).toFixed(1)}" y2="${yPos(yLine2).toFixed(1)}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3" clip-path="url(#qqClip_${W})"/>`;

  // Points
  for (let i = 0; i < n; i++) {
    svg += `<circle cx="${xPos(zTh[i]).toFixed(1)}" cy="${yPos(s[i]).toFixed(1)}" r="3" fill="#2563eb" fill-opacity="0.78"/>`;
  }

  svg += `<text x="${padL + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#334155">Theoretical Normal Quantiles</text>`;
  svg += `<text x="16" y="${padT + ph / 2}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90, 16, ${padT + ph / 2})">Sample Difference (Δ)</text>`;
  svg += `</svg>`;
  return svg;
}

/* ============================================================================
 * 7. SAT MODULE DEFINITION
 * ========================================================================== */

export default {
  meta: {
    id: "paired-t-wilcoxon",
    name: "Paired Samples T-Test & Wilcoxon",
    category: "hypothesis",
    engine: "js-sync",
    requiresData: true,
    version: "1.0.0",
    customPanel: false
  },

  slots: [
    {
      id: "var1",
      label: "Condition 1 Variables (Pair 1)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal"]
    },
    {
      id: "var2",
      label: "Condition 2 Variables (Pair 2)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal"]
    }
  ],

  options: [
    {
      group: "Tests",
      collapsed: false,
      items: [
        { id: "studentT", type: "checkbox", label: "Student's Paired T-Test", default: true },
        { id: "wilcoxon", type: "checkbox", label: "Wilcoxon Signed-Rank Test", default: true },
        { id: "signTest", type: "checkbox", label: "Sign Test (Exact Binomial / Asymptotic)", default: false },
        { id: "hotelling", type: "checkbox", label: "Paired Hotelling's T-Square (≥ 2 pairs)", default: false }
      ]
    },
    {
      group: "Hypothesis & Data",
      collapsed: false,
      items: [
        {
          id: "alternative",
          type: "select",
          label: "Alternative Hypothesis",
          default: "two.sided",
          options: [
            { value: "two.sided", label: "Two-sided (Δ ≠ 0)" },
            { value: "greater", label: "Right-tailed (Δ > 0)" },
            { value: "less", label: "Left-tailed (Δ < 0)" }
          ]
        },
        {
          id: "differenceOrder",
          type: "select",
          label: "Difference Direction (Δ)",
          default: "v1_minus_v2",
          options: [
            { value: "v1_minus_v2", label: "Condition 1 − Condition 2 (SPSS / JASP)" },
            { value: "v2_minus_v1", label: "Condition 2 − Condition 1 (Post − Pre)" }
          ]
        },
        {
          id: "missingHandling",
          type: "select",
          label: "Missing Values",
          default: "pairwise",
          options: [
            { value: "pairwise", label: "Exclude cases analysis by analysis" },
            { value: "listwise", label: "Exclude cases listwise" }
          ]
        }
      ]
    },
    {
      group: "Additional Statistics",
      collapsed: false,
      items: [
        { id: "descriptives", type: "checkbox", label: "Paired Samples Statistics", default: true },
        { id: "pairedCorrelations", type: "checkbox", label: "Paired Samples Correlations (Pearson r)", default: true },
        { id: "ci", type: "checkbox", label: "Confidence Interval", default: true },
        { id: "ciLevel", type: "number", label: "Confidence Level (%)", default: 95, min: 50, max: 99.9, step: 0.5, dependsOn: "ci" },
        { id: "effectSize", type: "checkbox", label: "Effect Sizes (Cohen's d, Hedges' g, Rank-Biserial)", default: true },
        { id: "effectSizeCi", type: "checkbox", label: "Effect Size Confidence Interval", default: false, dependsOn: "effectSize" },
        { id: "extraEffectSizes", type: "checkbox", label: "Additional Paired Effect Sizes (Cohen's d_av, d_rm)", default: false, dependsOn: "effectSize" },
        { id: "wilcoxonRanks", type: "checkbox", label: "Wilcoxon Ranks Table (SPSS style)", default: true, dependsOn: "wilcoxon" },
        { id: "wilcoxonExact", type: "checkbox", label: "Wilcoxon Exact p-Value (non-zero N ≤ 50, no ties)", default: false, dependsOn: "wilcoxon" },
        { id: "wilcoxonContinuity", type: "checkbox", label: "Wilcoxon Continuity Correction (JASP / R style)", default: false, dependsOn: "wilcoxon" },
        { id: "hodgesLehmann", type: "checkbox", label: "Hodges-Lehmann Location Estimate", default: false, dependsOn: "wilcoxon" }
      ]
    },
    {
      group: "Assumption Checks",
      collapsed: true,
      items: [
        { id: "normalityTest", type: "checkbox", label: "Normality Test of Differences (Shapiro-Wilk)", default: false }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        { id: "descriptivesPlot", type: "checkbox", label: "Descriptives Plot (Means & CI)", default: false },
        { id: "boxplot", type: "checkbox", label: "Comparative Boxplot", default: false },
        { id: "qqPlot", type: "checkbox", label: "Normal Q-Q Plot of Differences", default: false }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];

    const slots = config?.slots || config || {};
    const opts = config?.options || config || {};
    const var1 = Array.isArray(slots.var1) ? slots.var1 : (slots.var1 ? [slots.var1] : []);
    const var2 = Array.isArray(slots.var2) ? slots.var2 : (slots.var2 ? [slots.var2] : []);

    if (var1.length === 0) errors.push("Select at least one variable for Condition 1.");
    if (var2.length === 0) errors.push("Select at least one variable for Condition 2.");
    if (var1.length > 0 && var2.length > 0 && var1.length !== var2.length) {
      errors.push(`Condition 1 (${var1.length}) and Condition 2 (${var2.length}) must contain the same number of paired variables.`);
    }

    const anyTest = !!(opts.studentT || opts.wilcoxon || opts.signTest || opts.hotelling);
    if (!anyTest) {
      errors.push("Select at least one statistical test under Tests.");
    }

    const ciLevel = Number(opts.ciLevel ?? 95);
    if (opts.ci && (!Number.isFinite(ciLevel) || ciLevel <= 0 || ciLevel >= 100)) {
      errors.push("Confidence level must be strictly between 0 and 100.");
    }

    if (errors.length === 0) {
      let hasOrdinal = false;
      for (let k = 0; k < var1.length; k++) {
        if (var1[k] === var2[k]) {
          errors.push(`Pair ${k + 1} compares "${var1[k]}" with itself. Select two distinct variables.`);
        }
        const m1 = dataContext.getVariableMeta(var1[k]);
        const m2 = dataContext.getVariableMeta(var2[k]);
        if (m1?.dataType !== "number" || m2?.dataType !== "number") {
          errors.push(`Pair ${k + 1} ("${var1[k]}", "${var2[k]}") must contain numeric variables.`);
        }
        if (m1?.measure === "ordinal" || m2?.measure === "ordinal") hasOrdinal = true;
      }

      if (hasOrdinal && opts.studentT) {
        warnings.push("One or more selected variables have an ordinal scale; parametric paired t-test assumes interval/ratio scale.");
      }
      if (opts.hotelling && var1.length < 2) {
        warnings.push("Paired Hotelling's T-Square requires at least 2 variable pairs and will be skipped.");
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config) {
    const slots = config?.slots || config || {};
    const opts = config?.options || config || {};

    const var1List = Array.isArray(slots.var1) ? slots.var1 : [slots.var1];
    const var2List = Array.isArray(slots.var2) ? slots.var2 : [slots.var2];
    const nPairs = var1List.length;

    const alternative = opts.alternative || "two.sided";
    const diffOrder = opts.differenceOrder || "v1_minus_v2";
    const missingMode = opts.missingHandling || "pairwise";
    const ciLevel = Number(opts.ciLevel ?? 95);
    const alpha = 1 - ciLevel / 100;
    const altLabel =
      alternative === "greater" ? "Δ > 0 (one-sided)" :
      alternative === "less" ? "Δ < 0 (one-sided)" :
      "Δ ≠ 0 (two-sided)";
    const diffExpr = diffOrder === "v1_minus_v2" ? "Condition 1 − Condition 2" : "Condition 2 − Condition 1";

    const totalRows = dataContext.meta?.rowCount ?? dataContext.getColumn(var1List[0]).length;

    // Extract paired vectors according to missing handling mode
    let listwiseIndices = null;
    if (missingMode === "listwise") {
      const uniqueVars = Array.from(new Set([...var1List, ...var2List]));
      const mat = dataContext.getMatrix(uniqueVars, { missing: "listwise" });
      listwiseIndices = mat.usedIndices;
    }

    const pairData = [];
    let maxUsed = 0;
    let maxExcluded = 0;

    for (let k = 0; k < nPairs; k++) {
      const v1Name = var1List[k];
      const v2Name = var2List[k];
      const col1 = dataContext.getColumn(v1Name);
      const col2 = dataContext.getColumn(v2Name);
      const x1 = [];
      const x2 = [];
      const diffs = [];

      if (listwiseIndices !== null) {
        for (let idx = 0; idx < listwiseIndices.length; idx++) {
          const r = listwiseIndices[idx];
          const a = col1[r];
          const b = col2[r];
          if (isFiniteNum(a) && isFiniteNum(b)) {
            x1.push(a);
            x2.push(b);
            diffs.push(diffOrder === "v1_minus_v2" ? a - b : b - a);
          }
        }
      } else {
        for (let r = 0; r < col1.length; r++) {
          const a = col1[r];
          const b = col2[r];
          if (isFiniteNum(a) && isFiniteNum(b)) {
            x1.push(a);
            x2.push(b);
            diffs.push(diffOrder === "v1_minus_v2" ? a - b : b - a);
          }
        }
      }

      const nUsed = diffs.length;
      const nExcluded = totalRows - nUsed;
      if (nUsed > maxUsed) maxUsed = nUsed;
      if (nExcluded > maxExcluded) maxExcluded = nExcluded;

      const pairLabel = diffOrder === "v1_minus_v2"
        ? `${v1Name} − ${v2Name}`
        : `${v2Name} − ${v1Name}`;

      pairData.push({
        index: k + 1,
        v1Name,
        v2Name,
        pairLabel,
        x1,
        x2,
        diffs,
        n: nUsed,
        nExcluded
      });
    }

    const blocks = [];

    // Guard if any pair has fewer than 2 valid observations
    const insufficient = pairData.filter((p) => p.n < 2);
    if (insufficient.length > 0) {
      blocks.push({
        id: "notice_insufficient",
        type: "notice",
        level: "warning",
        message: `Pairs with fewer than 2 valid paired observations cannot be analyzed: ${insufficient.map((p) => p.pairLabel).join(", ")}.`
      });
    }

    /* ----------------------------------------------------------------------
     * BLOCK 1: PAIRED SAMPLES STATISTICS (DESCRIPTIVES)
     * -------------------------------------------------------------------- */
    if (opts.descriptives) {
      const rows = [];
      for (const p of pairData) {
        if (p.n === 0) continue;
        const m1 = mean(p.x1);
        const sd1 = stdDev(p.x1, m1);
        const se1 = p.n > 0 && Number.isFinite(sd1) ? sd1 / Math.sqrt(p.n) : null;
        const s1 = p.x1.slice().sort((a, b) => a - b);
        const med1 = quantileSorted(s1, 0.5);
        const iqr1 = quantileSorted(s1, 0.75) - quantileSorted(s1, 0.25);

        const m2 = mean(p.x2);
        const sd2 = stdDev(p.x2, m2);
        const se2 = p.n > 0 && Number.isFinite(sd2) ? sd2 / Math.sqrt(p.n) : null;
        const s2 = p.x2.slice().sort((a, b) => a - b);
        const med2 = quantileSorted(s2, 0.5);
        const iqr2 = quantileSorted(s2, 0.75) - quantileSorted(s2, 0.25);

        rows.push({
          pair: `Pair ${p.index}`,
          variable: p.v1Name,
          n: p.n,
          mean: m1,
          sd: Number.isFinite(sd1) ? sd1 : null,
          se: se1,
          median: med1,
          iqr: iqr1
        });
        rows.push({
          pair: "",
          variable: p.v2Name,
          n: p.n,
          mean: m2,
          sd: Number.isFinite(sd2) ? sd2 : null,
          se: se2,
          median: med2,
          iqr: iqr2
        });
      }

      blocks.push({
        id: "tbl_paired_descriptives",
        type: "table",
        title: "Paired Samples Statistics",
        columns: [
          { key: "pair", label: "Pair", align: "left", format: "text" },
          { key: "variable", label: "Variable", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
          { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
          { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
          { key: "median", label: "Median", align: "right", format: "number", decimals: 3 },
          { key: "iqr", label: "IQR", align: "right", format: "number", decimals: 3 }
        ],
        rows,
        footnotes: [
          `Note. Missing values handled ${missingMode === "listwise" ? "listwise across all selected variables" : "pairwise (analysis by analysis)"}.`
        ]
      });
    }

    /* ----------------------------------------------------------------------
     * BLOCK 2: PAIRED SAMPLES CORRELATIONS (SPSS STANDARD)
     * -------------------------------------------------------------------- */
    if (opts.pairedCorrelations) {
      const rows = [];
      for (const p of pairData) {
        const corr = pearsonCorrelation(p.x1, p.x2);
        rows.push({
          pair: `Pair ${p.index}: ${p.v1Name} & ${p.v2Name}`,
          n: p.n,
          r: corr.r,
          p: corr.p
        });
      }

      blocks.push({
        id: "tbl_paired_correlations",
        type: "table",
        title: "Paired Samples Correlations",
        columns: [
          { key: "pair", label: "Pair", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "r", label: "Pearson r", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p (2-tailed)", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows,
        footnotes: ["Note. Two-tailed significance test for Pearson product-moment correlation."]
      });
    }

    /* ----------------------------------------------------------------------
     * BLOCK 3: ASSUMPTION CHECK — SHAPIRO-WILK NORMALITY OF DIFFERENCES
     * -------------------------------------------------------------------- */
    if (opts.normalityTest) {
      const rows = [];
      for (const p of pairData) {
        const sw = shapiroWilk(p.diffs);
        rows.push({
          pair: p.pairLabel,
          n: p.n,
          w: sw.W,
          p: sw.p
        });
      }

      blocks.push({
        id: "tbl_shapiro_wilk",
        type: "table",
        title: "Test of Normality of Differences (Shapiro-Wilk)",
        columns: [
          { key: "pair", label: "Paired Difference (Δ)", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "w", label: "W", align: "right", format: "number", decimals: 4 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows,
        footnotes: [
          `Note. Shapiro-Wilk test (Royston, 1995) computed on paired differences (${diffExpr}). Valid for 3 ≤ N ≤ 5000 with non-zero variance.`
        ]
      });
    }

    /* ----------------------------------------------------------------------
     * BLOCK 4: STUDENT'S PAIRED SAMPLES T-TEST
     * -------------------------------------------------------------------- */
    const tResults = [];
    if (opts.studentT) {
      const rows = [];
      const zeroVarPairs = [];

      for (const p of pairData) {
        if (p.n < 2) continue;
        const mDel = mean(p.diffs);
        const sdDel = stdDev(p.diffs, mDel);
        const seDel = sdDel / Math.sqrt(p.n);
        const df = p.n - 1;
        const tCrit = studentTQuantile(1 - alpha / 2, df);

        let tStat = null;
        let pVal = null;
        if (sdDel <= EPS) {
          zeroVarPairs.push(p.pairLabel);
          if (Math.abs(mDel) <= EPS) {
            tStat = 0;
            pVal = 1;
          }
        } else {
          tStat = mDel / seDel;
          if (alternative === "greater") pVal = 1 - studentTCDF(tStat, df);
          else if (alternative === "less") pVal = studentTCDF(tStat, df);
          else pVal = studentTPValueTwoTailed(tStat, df);
          pVal = Math.max(0, Math.min(1, pVal));
        }

        const ciLow = mDel - tCrit * seDel;
        const ciHigh = mDel + tCrit * seDel;

        const row = {
          pair: p.pairLabel,
          meanDiff: mDel,
          sdDiff: sdDel,
          seDiff: seDel,
          t: tStat,
          df,
          p: pVal
        };
        if (opts.ci) {
          row.ciLow = ciLow;
          row.ciHigh = ciHigh;
        }
        rows.push(row);

        tResults.push({ p, mDel, sdDel, seDel, df, tStat, pVal });
      }

      const columns = [
        { key: "pair", label: "Paired Difference (Δ)", align: "left", format: "text" },
        { key: "meanDiff", label: "Mean Δ", align: "right", format: "number", decimals: 3 },
        { key: "sdDiff", label: "SD", align: "right", format: "number", decimals: 3 },
        { key: "seDiff", label: "SE", align: "right", format: "number", decimals: 3 }
      ];
      if (opts.ci) {
        columns.push(
          { key: "ciLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
        );
      }
      columns.push(
        { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      );

      const footnotes = [
        `Note. Difference defined as ${diffExpr}. Alternative hypothesis: ${altLabel}.`
      ];
      if (opts.ci) {
        footnotes.push(`Confidence intervals are two-sided ${ciLevel}% intervals computed via Student's t critical value (df = N − 1).`);
      }

      blocks.push({
        id: "tbl_paired_ttest",
        type: "table",
        title: "Paired Samples T-Test",
        columns,
        rows,
        footnotes
      });

      if (zeroVarPairs.length > 0) {
        blocks.push({
          id: "notice_zero_var_t",
          type: "notice",
          level: "warning",
          message: `Zero standard deviation of paired differences detected for: ${zeroVarPairs.join(", ")}. Exact t-statistic is undefined when mean difference is non-zero.`
        });
      }

      // Parametric Effect Sizes (SPSS 27+ & JASP)
      if (opts.effectSize && tResults.length > 0) {
        const effRows = [];
        for (const tr of tResults) {
          const { p, mDel, sdDel, df, tStat } = tr;
          const dz = sdDel > EPS ? mDel / sdDel : null;
          const jFac = hedgesJ(df);
          const gz = dz !== null ? dz * jFac : null;
          const ciDz = opts.effectSizeCi && tStat !== null ? cohenDzCI(tStat, p.n, ciLevel) : null;

          const rowD = { pair: p.pairLabel, metric: "Cohen's d_z", estimate: dz, standardizer: sdDel };
          const rowG = { pair: "", metric: "Hedges' g_z (correction)", estimate: gz, standardizer: sdDel / jFac };

          if (opts.effectSizeCi) {
            rowD.ciLow = ciDz ? ciDz.lower : null;
            rowD.ciHigh = ciDz ? ciDz.upper : null;
            rowG.ciLow = ciDz && ciDz.lower !== null ? ciDz.lower * jFac : null;
            rowG.ciHigh = ciDz && ciDz.upper !== null ? ciDz.upper * jFac : null;
          }
          effRows.push(rowD, rowG);

          if (opts.extraEffectSizes) {
            const sd1 = stdDev(p.x1);
            const sd2 = stdDev(p.x2);
            const avgSd = (sd1 + sd2) / 2;
            const dav = avgSd > EPS ? mDel / avgSd : null;
            const corr = pearsonCorrelation(p.x1, p.x2);
            const drm = dz !== null && corr.r !== null ? dz * Math.sqrt(Math.max(0, 2 * (1 - corr.r))) : null;

            const rowDav = { pair: "", metric: "Cohen's d_av", estimate: dav, standardizer: avgSd };
            const rowDrm = { pair: "", metric: "Cohen's d_rm", estimate: drm, standardizer: null };
            if (opts.effectSizeCi) {
              rowDav.ciLow = null; rowDav.ciHigh = null;
              rowDrm.ciLow = null; rowDrm.ciHigh = null;
            }
            effRows.push(rowDav, rowDrm);
          }
        }

        const effCols = [
          { key: "pair", label: "Paired Difference (Δ)", align: "left", format: "text" },
          { key: "metric", label: "Effect Size", align: "left", format: "text" },
          { key: "standardizer", label: "Standardizer", align: "right", format: "number", decimals: 3 },
          { key: "estimate", label: "Point Estimate", align: "right", format: "number", decimals: 3 }
        ];
        if (opts.effectSizeCi) {
          effCols.push(
            { key: "ciLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
          );
        }

        const effNotes = [
          "Note. Cohen's d_z = Mean(Δ) / SD(Δ). Hedges' g_z applies exact sample-size bias correction J(df = N − 1)."
        ];
        if (opts.effectSizeCi) {
          effNotes.push(`Confidence intervals for d_z and g_z are exact ${ciLevel}% two-sided intervals derived via noncentral t-distribution inversion.`);
        }
        if (opts.extraEffectSizes) {
          effNotes.push("Cohen's d_av = Mean(Δ) / ((SD₁ + SD₂) / 2); Cohen's d_rm = d_z · √(2(1 − r)) (Lakens, 2013).");
        }

        blocks.push({
          id: "tbl_paired_effect_sizes",
          type: "table",
          title: "Paired Samples Effect Sizes (Parametric)",
          columns: effCols,
          rows: effRows,
          footnotes: effNotes
        });
      }
    }

    /* ----------------------------------------------------------------------
     * BLOCK 5: WILCOXON SIGNED-RANK TEST
     * -------------------------------------------------------------------- */
    if (opts.wilcoxon) {
      const rankRows = [];
      const testRows = [];
      let anyExactSkipped = false;

      for (const p of pairData) {
        if (p.n < 2) continue;
        const w = computeWilcoxon(
          p.diffs,
          alternative,
          !!opts.wilcoxonContinuity,
          !!opts.wilcoxonExact,
          ciLevel
        );
        if (opts.wilcoxonExact && w.pExact === null && w.nEff > 0) anyExactSkipped = true;

        if (opts.wilcoxonRanks) {
          rankRows.push(
            { pair: p.pairLabel, category: "Negative Ranks (Δ < 0)", n: w.nNeg, meanRank: w.nNeg > 0 ? w.meanRankNeg : null, sumRanks: w.sumRankNeg },
            { pair: "", category: "Positive Ranks (Δ > 0)", n: w.nPos, meanRank: w.nPos > 0 ? w.meanRankPos : null, sumRanks: w.sumRankPos },
            { pair: "", category: "Ties (Δ = 0)", n: w.tiesZero, meanRank: null, sumRanks: null },
            { pair: "", category: "Total", n: w.nTotal, meanRank: null, sumRanks: null }
          );
        }

        const tRow = {
          pair: p.pairLabel,
          nEff: w.nEff,
          wPlus: w.wPlus,
          z: w.z,
          pAsymp: w.pAsymp
        };
        if (opts.wilcoxonExact) tRow.pExact = w.pExact;
        if (opts.hodgesLehmann) {
          tRow.hl = w.hl.estimate;
          if (opts.ci) {
            tRow.hlLow = w.hl.ciLow;
            tRow.hlHigh = w.hl.ciHigh;
          }
        }
        if (opts.effectSize) {
          tRow.rB = w.rB;
          if (opts.effectSizeCi) {
            tRow.rBLow = w.rBCiLow;
            tRow.rBHigh = w.rBCiHigh;
          }
        }
        testRows.push(tRow);
      }

      if (opts.wilcoxonRanks) {
        blocks.push({
          id: "tbl_wilcoxon_ranks",
          type: "table",
          title: "Wilcoxon Signed-Rank Test — Ranks",
          columns: [
            { key: "pair", label: "Paired Difference (Δ)", align: "left", format: "text" },
            { key: "category", label: "Rank Category", align: "left", format: "text" },
            { key: "n", label: "N", align: "right", format: "integer" },
            { key: "meanRank", label: "Mean Rank", align: "right", format: "number", decimals: 2 },
            { key: "sumRanks", label: "Sum of Ranks", align: "right", format: "number", decimals: 2 }
          ],
          rows: rankRows,
          footnotes: [`Note. Zero differences (ties, Δ = 0) are excluded from rank assignment. Difference defined as ${diffExpr}.`]
        });
      }

      const wCols = [
        { key: "pair", label: "Paired Difference (Δ)", align: "left", format: "text" },
        { key: "nEff", label: "N (Non-Zero)", align: "right", format: "integer" },
        { key: "wPlus", label: "W (Sum +)", align: "right", format: "number", decimals: 1 },
        { key: "z", label: "Z", align: "right", format: "number", decimals: 3 },
        { key: "pAsymp", label: "Asymp. p", align: "right", format: "pvalue", decimals: 3 }
      ];
      if (opts.wilcoxonExact) {
        wCols.push({ key: "pExact", label: "Exact p", align: "right", format: "pvalue", decimals: 3 });
      }
      if (opts.hodgesLehmann) {
        wCols.push({ key: "hl", label: "Hodges-Lehmann", align: "right", format: "number", decimals: 3 });
        if (opts.ci) {
          wCols.push(
            { key: "hlLow", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
            { key: "hlHigh", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
          );
        }
      }
      if (opts.effectSize) {
        wCols.push({ key: "rB", label: "Rank-Biserial r_B", align: "right", format: "number", decimals: 3 });
        if (opts.effectSizeCi) {
          wCols.push(
            { key: "rBLow", label: `r_B ${ciLevel}% Lower`, align: "right", format: "number", decimals: 3 },
            { key: "rBHigh", label: `r_B ${ciLevel}% Upper`, align: "right", format: "number", decimals: 3 }
          );
        }
      }

      const wNotes = [
        `Note. W denotes the sum of positive ranks (W⁺; JASP/R convention). Z incorporates tie-variance correction ${opts.wilcoxonContinuity ? "with 0.5 continuity correction (JASP/R style)" : "without continuity correction (SPSS default)"}. Alternative hypothesis: ${altLabel}.`
      ];
      if (opts.effectSize) {
        wNotes.push("Matched-pairs rank-biserial correlation r_B = (W⁺ − W⁻) / (W⁺ + W⁻) (Kerby, 2014).");
      }
      if (opts.hodgesLehmann) {
        wNotes.push("Hodges-Lehmann estimate is the median of Walsh averages (Δ_i + Δ_j) / 2 over non-zero differences.");
      }
      if (anyExactSkipped) {
        wNotes.push("Exact p-value is omitted for pairs with non-zero N > 50 or tied absolute differences.");
      }

      blocks.push({
        id: "tbl_wilcoxon_test",
        type: "table",
        title: "Wilcoxon Signed-Rank Test — Test Statistics",
        columns: wCols,
        rows: testRows,
        footnotes: wNotes
      });
    }

    /* ----------------------------------------------------------------------
     * BLOCK 6: SIGN TEST (SPSS 2-RELATED-SAMPLES)
     * -------------------------------------------------------------------- */
    if (opts.signTest) {
      const signRows = [];
      for (const p of pairData) {
        if (p.n < 2) continue;
        const st = computeSignTest(p.diffs, alternative);
        signRows.push({
          pair: p.pairLabel,
          nNeg: st.nNeg,
          nPos: st.nPos,
          nTies: st.nTies,
          nEff: st.nEff,
          z: st.z,
          pAsymp: st.pAsymp,
          pExact: st.pExact
        });
      }

      blocks.push({
        id: "tbl_sign_test",
        type: "table",
        title: "Sign Test (Paired Differences)",
        columns: [
          { key: "pair", label: "Paired Difference (Δ)", align: "left", format: "text" },
          { key: "nNeg", label: "Negative (Δ < 0)", align: "right", format: "integer" },
          { key: "nPos", label: "Positive (Δ > 0)", align: "right", format: "integer" },
          { key: "nTies", label: "Ties (Δ = 0)", align: "right", format: "integer" },
          { key: "nEff", label: "N (Non-Zero)", align: "right", format: "integer" },
          { key: "z", label: "Z", align: "right", format: "number", decimals: 3 },
          { key: "pAsymp", label: "Asymp. p", align: "right", format: "pvalue", decimals: 3 },
          { key: "pExact", label: "Exact p (Binomial)", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: signRows,
        footnotes: [
          `Note. Exact p-value computed from Binomial(N_non-zero, 0.5) for N_non-zero ≤ 1000. Asymptotic Z includes 0.5 continuity correction (SPSS standard). Alternative hypothesis: ${altLabel}.`
        ]
      });
    }

    /* ----------------------------------------------------------------------
     * BLOCK 7: PAIRED HOTELLING'S T-SQUARE (MULTIVARIATE, >= 2 PAIRS)
     * -------------------------------------------------------------------- */
    if (opts.hotelling && nPairs >= 2) {
      const uniqueVars = Array.from(new Set([...var1List, ...var2List]));
      const lwMat = dataContext.getMatrix(uniqueVars, { missing: "listwise" });
      const lwIdx = lwMat.usedIndices;
      const N = lwIdx.length;
      const pDim = nPairs;

      if (N <= pDim) {
        blocks.push({
          id: "notice_hotelling_n",
          type: "notice",
          level: "warning",
          message: `Paired Hotelling's T-Square requires listwise N > number of pairs (current N = ${N}, p = ${pDim}).`
        });
      } else {
        const deltaCols = [];
        const deltaLabels = [];
        for (let k = 0; k < pDim; k++) {
          const c1 = dataContext.getColumn(var1List[k]);
          const c2 = dataContext.getColumn(var2List[k]);
          const vec = new Array(N);
          for (let i = 0; i < N; i++) {
            const r = lwIdx[i];
            vec[i] = diffOrder === "v1_minus_v2" ? c1[r] - c2[r] : c2[r] - c1[r];
          }
          deltaCols.push(vec);
          deltaLabels.push(`Δ${k + 1} (${pairData[k].pairLabel})`);
        }

        const dBar = zeros(pDim, 1);
        for (let i = 0; i < pDim; i++) dBar[i][0] = mean(deltaCols[i]);

        const covMat = zeros(pDim, pDim);
        for (let i = 0; i < pDim; i++) {
          for (let j = i; j < pDim; j++) {
            const c = covariance(deltaCols[i], deltaCols[j], dBar[i][0], dBar[j][0]);
            covMat[i][j] = c;
            covMat[j][i] = c;
          }
        }

        let invCov = null;
        try {
          invCov = invertMatrix(covMat);
        } catch {
          invCov = null;
        }

        const isInvValid =
          invCov !== null &&
          invCov.every((row) => row.every((val) => Number.isFinite(val)));

        if (!isInvValid) {
          blocks.push({
            id: "notice_hotelling_singular",
            type: "notice",
            level: "warning",
            message: "Covariance matrix of paired differences is singular or near-singular; Paired Hotelling's T-Square cannot be computed."
          });
        } else {
          const dBarT = transpose(dBar);
          const d2Mat = matMul(matMul(dBarT, invCov), dBar);
          const mahalanobisD2 = Math.max(0, d2Mat[0][0]);
          const T2 = N * mahalanobisD2;
          const df1 = pDim;
          const df2 = N - pDim;
          const fStat = (df2 / ((N - 1) * pDim)) * T2;
          const pHot = fPValue(fStat, df1, df2);
          const partialEtaSq = T2 / (T2 + (N - 1));

          blocks.push({
            id: "tbl_hotelling_t2",
            type: "table",
            title: "Multivariate Paired Hotelling's T-Square",
            columns: [
              { key: "n", label: "N (Listwise)", align: "right", format: "integer" },
              { key: "t2", label: "Hotelling's T²", align: "right", format: "number", decimals: 3 },
              { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
              { key: "df1", label: "df₁", align: "right", format: "integer" },
              { key: "df2", label: "df₂", align: "right", format: "integer" },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
              { key: "d2", label: "Mahalanobis D²", align: "right", format: "number", decimals: 3 },
              { key: "eta2", label: "Partial η²", align: "right", format: "number", decimals: 3 }
            ],
            rows: [
              {
                n: N,
                t2: T2,
                f: fStat,
                df1,
                df2,
                p: pHot,
                d2: mahalanobisD2,
                eta2: partialEtaSq
              }
            ],
            footnotes: [
              `Note. Simultaneous test of H₀: μ_Δ = 0 across p = ${pDim} paired differences using listwise complete cases (N = ${N}). F = [(N − p) / (p(N − 1))] · T².`
            ]
          });

          // Correlation Matrix of Difference Vectors
          const corrRows = [];
          for (let i = 0; i < pDim; i++) {
            const row = [deltaLabels[i]];
            for (let j = 0; j < pDim; j++) {
              row.push(i === j ? 1 : pearsonCorrelation(deltaCols[i], deltaCols[j]).r);
            }
            corrRows.push(row);
          }

          blocks.push({
            id: "mat_delta_corr",
            type: "matrix",
            title: "Pearson Correlation Matrix of Paired Differences (Δ)",
            headers: ["Difference Vector", ...deltaLabels],
            rows: corrRows,
            decimals: 3,
            footnotes: [`Note. Computed on listwise complete cases (N = ${N}).`]
          });
        }
      }
    }

    /* ----------------------------------------------------------------------
     * BLOCK 8: DIAGNOSTIC & DESCRIPTIVE PLOTS (SVG)
     * -------------------------------------------------------------------- */
    for (const p of pairData) {
      if (p.n < 2) continue;

      if (opts.descriptivesPlot) {
        const m1 = mean(p.x1);
        const se1 = stdDev(p.x1, m1) / Math.sqrt(p.n);
        const m2 = mean(p.x2);
        const se2 = stdDev(p.x2, m2) / Math.sqrt(p.n);
        const tCrit = studentTQuantile(1 - alpha / 2, p.n - 1);

        blocks.push({
          id: `plt_desc_${p.index}`,
          type: "chart",
          title: `Descriptives Plot: ${p.v1Name} vs ${p.v2Name}`,
          renderType: "svg",
          svg: buildDescriptivesPlotSVG(`Pair ${p.index}`, p.v1Name, p.v2Name, m1, se1, m2, se2, tCrit, ciLevel),
          footnotes: [`Note. Error bars represent two-sided ${ciLevel}% confidence intervals of the mean.`]
        });
      }

      if (opts.boxplot) {
        blocks.push({
          id: `plt_box_${p.index}`,
          type: "chart",
          title: `Comparative Boxplot: ${p.v1Name} vs ${p.v2Name}`,
          renderType: "svg",
          svg: buildComparativeBoxplotSVG(`Pair ${p.index}`, p.v1Name, p.v2Name, p.x1, p.x2),
          footnotes: ["Note. Whiskers extend to the most extreme data points within 1.5 × IQR; red markers denote outliers."]
        });
      }

      if (opts.qqPlot) {
        blocks.push({
          id: `plt_qq_${p.index}`,
          type: "chart",
          title: `Normal Q-Q Plot of Differences: ${p.pairLabel}`,
          renderType: "svg",
          svg: buildQQPlotSVG(p.pairLabel, p.diffs),
          footnotes: [`Note. Reference line passes through the first and third quartiles (Q₁, Q₃) of paired differences (${diffExpr}).`]
        });
      }
    }

    return {
      title: "Paired Samples T-Test & Wilcoxon",
      subtitle: `${nPairs} pair${nPairs > 1 ? "s" : ""} | ${diffExpr} | ${altLabel}`,
      meta: { nUsed: maxUsed, nExcluded: maxExcluded },
      blocks
    };
  }
};
