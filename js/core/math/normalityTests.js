/**
 * js/core/math/normalityTests.js
 * Shared statistical test primitives for Normality, Homogeneity, and Exploration.
 * Uses js/core/math/distributions.js exclusively (no duplicated probability functions).
 */

import {
  normalCDF,
  normalQuantile,
  chiSquarePValue,
  fPValue,
  studentTQuantile
} from "./distributions.js";

/**
 * Returns a sorted ascending copy of finite numeric values.
 * @param {number[]} values
 * @returns {number[]}
 */
export function sortAscending(values) {
  return values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
}

/**
 * Linear interpolation quantile (R Type 7 / JASP / NumPy / Excel PERCENTILE.INC).
 * @param {number[]} sorted - Ascending sorted numeric array
 * @param {number} p - Probability in [0, 1]
 * @returns {number}
 */
export function quantileType7(sorted, p) {
  const n = sorted.length;
  if (n === 0) return NaN;
  if (n === 1) return sorted[0];
  const clampedP = Math.max(0, Math.min(1, p));
  const idx = (n - 1) * clampedP;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
}

/**
 * Proportional trimmed mean matching SPSS Explore 5% Trimmed Mean definition.
 * Trims proportion*n observations from each tail (with fractional weighting on boundary items).
 * @param {number[]} sorted - Ascending sorted numeric array
 * @param {number} [proportion=0.05]
 * @returns {number}
 */
export function trimmedMean(sorted, proportion = 0.05) {
  const n = sorted.length;
  if (n === 0) return NaN;
  if (n === 1 || proportion <= 0) {
    let s = 0;
    for (let i = 0; i < n; i++) s += sorted[i];
    return s / n;
  }
  const t = n * proportion;
  const k = Math.floor(t);
  const frac = t - k;
  const denom = n * (1 - 2 * proportion);

  if (denom <= 0 || k >= Math.floor(n / 2)) {
    return quantileType7(sorted, 0.5);
  }

  let sum = 0;
  for (let i = k + 1; i < n - k - 1; i++) {
    sum += sorted[i];
  }
  if (k < n - 1 - k) {
    sum += (1 - frac) * (sorted[k] + sorted[n - 1 - k]);
  } else {
    sum += (1 - 2 * frac) * sorted[k];
  }
  return sum / denom;
}

/**
 * Computes comprehensive descriptive statistics for a numeric array.
 * Skewness (G1) and Excess Kurtosis (G2) follow SPSS/JASP adjusted sample formulas.
 * @param {number[]} rawValues
 * @param {number} [ciLevel=95]
 */
export function computeDescriptives(rawValues, ciLevel = 95) {
  const sorted = sortAscending(rawValues);
  const n = sorted.length;
  if (n === 0) {
    return null;
  }

  let sum = 0;
  for (let i = 0; i < n; i++) sum += sorted[i];
  const mean = sum / n;

  let m2Sum = 0;
  let m3Sum = 0;
  let m4Sum = 0;
  for (let i = 0; i < n; i++) {
    const d = sorted[i] - mean;
    const d2 = d * d;
    m2Sum += d2;
    m3Sum += d2 * d;
    m4Sum += d2 * d2;
  }

  const variance = n > 1 ? m2Sum / (n - 1) : NaN;
  const sd = n > 1 ? Math.sqrt(variance) : NaN;
  const seMean = n > 1 ? sd / Math.sqrt(n) : NaN;

  let ciLower = NaN;
  let ciUpper = NaN;
  if (n > 1 && Number.isFinite(seMean)) {
    const alpha = 1 - ciLevel / 100;
    const tCrit = studentTQuantile(1 - alpha / 2, n - 1);
    ciLower = mean - tCrit * seMean;
    ciUpper = mean + tCrit * seMean;
  }

  const min = sorted[0];
  const max = sorted[n - 1];
  const range = max - min;
  const q1 = quantileType7(sorted, 0.25);
  const median = quantileType7(sorted, 0.5);
  const q3 = quantileType7(sorted, 0.75);
  const iqr = q3 - q1;
  const trim5 = trimmedMean(sorted, 0.05);

  // SPSS/JASP adjusted sample skewness (G1) and excess kurtosis (G2)
  let skewness = NaN;
  let seSkewness = NaN;
  if (n >= 3 && sd > 0) {
    skewness = (n / ((n - 1) * (n - 2))) * (m3Sum / Math.pow(sd, 3));
    seSkewness = Math.sqrt((6 * n * (n - 1)) / ((n - 2) * (n + 1) * (n + 3)));
  }

  let kurtosis = NaN;
  let seKurtosis = NaN;
  if (n >= 4 && sd > 0) {
    const term1 = ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * (m4Sum / Math.pow(sd, 4));
    const term2 = (3 * (n - 1) * (n - 1)) / ((n - 2) * (n - 3));
    kurtosis = term1 - term2;
    seKurtosis = 2 * seSkewness * Math.sqrt((n * n - 1) / ((n - 3) * (n + 5)));
  }

  return {
    n,
    sorted,
    mean,
    seMean,
    ciLower,
    ciUpper,
    trimmedMean5: trim5,
    median,
    variance,
    sd,
    min,
    max,
    range,
    q1,
    q3,
    iqr,
    skewness,
    seSkewness,
    kurtosis,
    seKurtosis,
    percentiles: {
      p5: quantileType7(sorted, 0.05),
      p10: quantileType7(sorted, 0.10),
      p25: q1,
      p50: median,
      p75: q3,
      p90: quantileType7(sorted, 0.90),
      p95: quantileType7(sorted, 0.95)
    }
  };
}

/**
 * Helper: evaluate polynomial c[0] + c[1]*x + c[2]*x^2 + ... via Horner's method.
 */
function evalPoly(coeffs, x) {
  let acc = coeffs[coeffs.length - 1];
  for (let i = coeffs.length - 2; i >= 0; i--) {
    acc = acc * x + coeffs[i];
  }
  return acc;
}

/**
 * Shapiro-Wilk Normality Test — Royston (1992, 1995), Algorithm AS R94.
 * Valid for 3 <= n <= 5000. Matches R stats::shapiro.test() and SPSS.
 * @param {number[]} values
 * @returns {{ statistic: number|null, df: number, pValue: number|null, note: string|null }}
 */
export function shapiroWilkTest(values) {
  const x = sortAscending(values);
  const n = x.length;

  if (n < 3) {
    return { statistic: null, df: n, pValue: null, note: "Shapiro-Wilk requires n >= 3." };
  }
  if (n > 5000) {
    return { statistic: null, df: n, pValue: null, note: "Shapiro-Wilk (AS R94) is defined for n <= 5000." };
  }

  const range = x[n - 1] - x[0];
  if (range <= 0) {
    return { statistic: null, df: n, pValue: null, note: "All observations are identical (zero variance)." };
  }

  // Center data for numerical stability
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;

  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    ss += d * d;
  }
  if (ss <= 0) {
    return { statistic: null, df: n, pValue: null, note: "Zero variance." };
  }

  // Exact solution for n = 3 (Shapiro & Wilk, 1965)
  if (n === 3) {
    const num = (x[2] - x[0]) * (x[2] - x[0]) * 0.5;
    const w = Math.min(1, Math.max(0.75, num / ss));
    const p = (6 / Math.PI) * (Math.asin(Math.sqrt(w)) - Math.asin(Math.sqrt(0.75)));
    return {
      statistic: w,
      df: n,
      pValue: Math.max(0, Math.min(1, p)),
      note: null
    };
  }

  // Expected normal order statistics approximation m_i
  const m = new Float64Array(n);
  let mSumSq = 0;
  for (let i = 0; i < n; i++) {
    const mi = normalQuantile((i + 1 - 0.375) / (n + 0.25));
    m[i] = mi;
    mSumSq += mi * mi;
  }

  const invSqrtM = 1 / Math.sqrt(mSumSq);
  const u = 1 / Math.sqrt(n);

  // Royston AS R94 polynomial coefficients
  const c1 = [0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056];
  const c2 = [0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633];

  const a = new Float64Array(n);
  const aN = evalPoly(c1, u) + m[n - 1] * invSqrtM;
  a[n - 1] = aN;
  a[0] = -aN;

  let phi;
  let startIdx;
  if (n <= 5) {
    phi = (mSumSq - 2 * m[n - 1] * m[n - 1]) / (1 - 2 * aN * aN);
    startIdx = 1;
  } else {
    const aNm1 = evalPoly(c2, u) + m[n - 2] * invSqrtM;
    a[n - 2] = aNm1;
    a[1] = -aNm1;
    phi =
      (mSumSq - 2 * m[n - 1] * m[n - 1] - 2 * m[n - 2] * m[n - 2]) /
      (1 - 2 * aN * aN - 2 * aNm1 * aNm1);
    startIdx = 2;
  }

  const invSqrtPhi = 1 / Math.sqrt(phi);
  for (let i = startIdx; i < n - startIdx; i++) {
    a[i] = m[i] * invSqrtPhi;
  }

  let aDotY = 0;
  for (let i = 0; i < n; i++) {
    aDotY += a[i] * (x[i] - mean);
  }

  const w = Math.min(1, Math.max(0, (aDotY * aDotY) / ss));
  const oneMinusW = 1 - w;

  if (oneMinusW <= 1e-15) {
    return { statistic: w, df: n, pValue: 1.0, note: null };
  }

  // Royston (1995) p-value transformation
  let z;
  if (n <= 11) {
    const gamma = -2.273 + 0.459 * n;
    const log1mW = Math.log(oneMinusW);
    if (gamma <= log1mW) {
      return { statistic: w, df: n, pValue: 0.0, note: null };
    }
    const y = -Math.log(gamma - log1mW);
    const mu = evalPoly([0.5440, -0.39978, 0.025054, -0.0006714], n);
    const sigma = Math.exp(evalPoly([1.3822, -0.77857, 0.062767, -0.0020322], n));
    z = (y - mu) / sigma;
  } else {
    const lnN = Math.log(n);
    const y = Math.log(oneMinusW);
    const mu = evalPoly([-1.5861, -0.31082, -0.083751, 0.0038915], lnN);
    const sigma = Math.exp(evalPoly([-0.4803, -0.082676, 0.0030302], lnN));
    z = (y - mu) / sigma;
  }

  const pValue = Math.max(0, Math.min(1, 1 - normalCDF(z)));
  return { statistic: w, df: n, pValue, note: null };
}

/**
 * Kolmogorov-Smirnov Normality Test with Lilliefors Significance Correction.
 * Matches R nortest::lillie.test() (Dallal & Wilkinson 1986 + Molin & Abdi / Stephens).
 * @param {number[]} values
 * @returns {{ statistic: number|null, df: number, pValue: number|null, note: string|null }}
 */
export function lillieforsKSTest(values) {
  const x = sortAscending(values);
  const n = x.length;

  if (n < 5) {
    return { statistic: null, df: n, pValue: null, note: "Lilliefors K-S test requires n >= 5." };
  }

  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;

  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    ss += d * d;
  }
  const sd = Math.sqrt(ss / (n - 1)); // Sample SD (SPSS / R standard)
  if (sd <= 0) {
    return { statistic: null, df: n, pValue: null, note: "Zero variance." };
  }

  let dPlus = 0;
  let dMinus = 0;
  for (let i = 0; i < n; i++) {
    const p = normalCDF((x[i] - mean) / sd);
    const dp = (i + 1) / n - p;
    const dm = p - i / n;
    if (dp > dPlus) dPlus = dp;
    if (dm > dMinus) dMinus = dm;
  }
  const D = Math.max(dPlus, dMinus);

  // Dallal & Wilkinson (1986) formula (accurate for p <= 0.10)
  let nd = n;
  let Dd = D;
  if (nd > 100) {
    Dd = Dd * Math.pow(nd / 100, 0.49);
    nd = 100;
  }

  const exponent =
    -7.01256 * Dd * Dd * (nd + 2.78019) +
    2.99587 * Dd * Math.sqrt(nd + 2.78019) -
    0.122119 +
    0.974598 / Math.sqrt(nd) +
    1.67997 / nd;

  let pValue = Math.exp(exponent);

  // For p > 0.10, use Stephens / Molin & Abdi piecewise polynomial (exact R nortest::lillie.test)
  if (!Number.isFinite(pValue) || pValue > 0.1) {
    const K = D * (Math.sqrt(n) - 0.01 + 0.85 / Math.sqrt(n));
    if (K <= 0.302) {
      pValue = 1.0;
    } else if (K <= 0.5) {
      pValue = evalPoly([2.76773, -19.828315, 80.709644, -138.55152, 81.218052], K);
    } else if (K <= 0.9) {
      pValue = evalPoly([-4.901232, 40.662806, -97.490286, 94.029866, -32.355711], K);
    } else if (K <= 1.31) {
      pValue = evalPoly([6.198765, -19.558097, 23.186922, -12.234627, 2.423045], K);
    } else {
      pValue = 0.0;
    }
  }

  return {
    statistic: D,
    df: n,
    pValue: Math.max(0, Math.min(1, pValue)),
    note: null
  };
}

/**
 * Jarque-Bera Normality Test (Jarque & Bera, 1987).
 * Uses population central moments (matching EViews & R tseries::jarque.bera.test)
 * and exact Chi-square(df = 2) p-value.
 * @param {number[]} values
 * @returns {{ statistic: number|null, df: number, pValue: number|null, note: string|null }}
 */
export function jarqueBeraTest(values) {
  const x = values.filter((v) => typeof v === "number" && Number.isFinite(v));
  const n = x.length;

  if (n < 5) {
    return { statistic: null, df: 2, pValue: null, note: "Jarque-Bera test requires n >= 5." };
  }

  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;

  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;

  if (m2 <= 0) {
    return { statistic: null, df: 2, pValue: null, note: "Zero variance." };
  }

  const skew = m3 / Math.pow(m2, 1.5);
  const excessKurt = m4 / (m2 * m2) - 3;
  const jb = (n / 6) * (skew * skew + (excessKurt * excessKurt) / 4);
  const pValue = Math.max(0, Math.min(1, chiSquarePValue(jb, 2)));

  return { statistic: jb, df: 2, pValue, note: null };
}

/**
 * Anderson-Darling Normality Test (D'Agostino & Stephens, 1986).
 * Uses sample SD and full 4-branch Stephens modified A*^2 p-value approximation
 * (matching R nortest::ad.test() and Minitab).
 * @param {number[]} values
 * @returns {{ statistic: number|null, adjustedStatistic: number|null, df: number, pValue: number|null, note: string|null }}
 */
export function andersonDarlingTest(values) {
  const x = sortAscending(values);
  const n = x.length;

  if (n < 5) {
    return {
      statistic: null,
      adjustedStatistic: null,
      df: n,
      pValue: null,
      note: "Anderson-Darling test requires n >= 5 (recommended n >= 8)."
    };
  }

  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;

  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    ss += d * d;
  }
  const sd = Math.sqrt(ss / (n - 1)); // Sample SD
  if (sd <= 0) {
    return { statistic: null, adjustedStatistic: null, df: n, pValue: null, note: "Zero variance." };
  }

  let sumTerm = 0;
  for (let i = 0; i < n; i++) {
    const z1 = (x[i] - mean) / sd;
    const z2 = (x[n - 1 - i] - mean) / sd;
    // Use normalCDF(-z2) instead of 1 - normalCDF(z2) for upper-tail numerical stability
    const p1 = Math.max(1e-15, normalCDF(z1));
    const p2c = Math.max(1e-15, normalCDF(-z2));
    sumTerm += (2 * i + 1) * (Math.log(p1) + Math.log(p2c));
  }

  const A2 = -n - sumTerm / n;
  const A2Star = A2 * (1 + 0.75 / n + 2.25 / (n * n));

  let pValue;
  if (A2Star < 0.2) {
    pValue = 1 - Math.exp(-13.436 + 101.14 * A2Star - 223.73 * A2Star * A2Star);
  } else if (A2Star < 0.34) {
    pValue = 1 - Math.exp(-8.318 + 42.796 * A2Star - 59.938 * A2Star * A2Star);
  } else if (A2Star < 0.6) {
    pValue = Math.exp(0.9177 - 4.279 * A2Star - 1.38 * A2Star * A2Star);
  } else if (A2Star < 10.0) {
    pValue = Math.exp(1.2937 - 5.709 * A2Star + 0.0186 * A2Star * A2Star);
  } else {
    pValue = 0.0;
  }

  return {
    statistic: A2,
    adjustedStatistic: A2Star,
    df: n,
    pValue: Math.max(0, Math.min(1, pValue)),
    note: n < 8 ? "Small sample (n < 8); p-value approximation may be less accurate." : null
  };
}

/**
 * Levene's Test for Homogeneity of Variances (4 SPSS standard methods):
 *  1. Based on Mean
 *  2. Based on Median (Brown-Forsythe)
 *  3. Based on Median and with adjusted df (Welch-Satterthwaite df2)
 *  4. Based on 5% Trimmed Mean
 * @param {number[][]} groupArrays - Array of numeric arrays (one per group)
 * @returns {Array<{ method: string, statistic: number|null, df1: number, df2: number|null, pValue: number|null }>}
 */
export function leveneTest(groupArrays) {
  const validGroups = groupArrays
    .map((arr) => sortAscending(arr))
    .filter((arr) => arr.length > 0);

  const k = validGroups.length;
  const totalN = validGroups.reduce((acc, g) => acc + g.length, 0);

  if (k < 2 || totalN <= k) {
    return [];
  }

  const runOneWayOnDeviations = (centerFn, withAdjustedDf = false) => {
    const devGroups = validGroups.map((g) => {
      const center = centerFn(g);
      return g.map((v) => Math.abs(v - center));
    });

    let grandSum = 0;
    const groupMeans = [];
    for (let i = 0; i < k; i++) {
      let s = 0;
      for (let j = 0; j < devGroups[i].length; j++) s += devGroups[i][j];
      grandSum += s;
      groupMeans.push(s / devGroups[i].length);
    }
    const grandMean = grandSum / totalN;

    let ssBetween = 0;
    let ssWithin = 0;
    const groupSS = [];

    for (let i = 0; i < k; i++) {
      const ni = devGroups[i].length;
      const mi = groupMeans[i];
      ssBetween += ni * (mi - grandMean) * (mi - grandMean);
      let ssi = 0;
      for (let j = 0; j < ni; j++) {
        const d = devGroups[i][j] - mi;
        ssi += d * d;
      }
      groupSS.push(ssi);
      ssWithin += ssi;
    }

    const df1 = k - 1;
    const df2 = totalN - k;

    if (ssWithin <= 0) {
      return {
        statistic: ssBetween === 0 ? 0 : null,
        df1,
        df2,
        pValue: ssBetween === 0 ? 1 : null,
        adjDf2: null,
        adjPValue: null
      };
    }

    const fStat = (ssBetween / df1) / (ssWithin / df2);
    const pVal = Math.max(0, Math.min(1, fPValue(fStat, df1, df2)));

    let adjDf2 = null;
    let adjPValue = null;
    if (withAdjustedDf) {
      let denom = 0;
      for (let i = 0; i < k; i++) {
        const ni = devGroups[i].length;
        if (ni > 1 && groupSS[i] > 0) {
          denom += (groupSS[i] * groupSS[i]) / (ni - 1);
        }
      }
      if (denom > 0) {
        adjDf2 = (ssWithin * ssWithin) / denom;
        adjPValue = Math.max(0, Math.min(1, fPValue(fStat, df1, adjDf2)));
      }
    }

    return { statistic: fStat, df1, df2, pValue: pVal, adjDf2, adjPValue };
  };

  const meanRes = runOneWayOnDeviations((g) => {
    let s = 0;
    for (let i = 0; i < g.length; i++) s += g[i];
    return s / g.length;
  }, false);

  const medRes = runOneWayOnDeviations((g) => quantileType7(g, 0.5), true);
  const trimRes = runOneWayOnDeviations((g) => trimmedMean(g, 0.05), false);

  return [
    {
      method: "Based on Mean",
      statistic: meanRes.statistic,
      df1: meanRes.df1,
      df2: meanRes.df2,
      pValue: meanRes.pValue
    },
    {
      method: "Based on Median",
      statistic: medRes.statistic,
      df1: medRes.df1,
      df2: medRes.df2,
      pValue: medRes.pValue
    },
    {
      method: "Based on Median and with adjusted df",
      statistic: medRes.statistic,
      df1: medRes.df1,
      df2: medRes.adjDf2,
      pValue: medRes.adjPValue
    },
    {
      method: "Based on Trimmed Mean",
      statistic: trimRes.statistic,
      df1: trimRes.df1,
      df2: trimRes.df2,
      pValue: trimRes.pValue
    }
  ];
}
