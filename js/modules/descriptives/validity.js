/**
 * SAT — Statistikian Analytic Tools
 * Module: Validity & Reliability Analysis (Internal Consistency, Construct,
 *         Criterion, Dichotomous CTT, Inter-Rater, and Expert Content Validity)
 * Engine: js-sync (100% Client-Side Vanilla JS)
 * Spec Compliance: SPEC.md v1.2
 */

import {
  invertMatrix,
  cholesky
} from "../../core/math/linalg.js";

import {
  logGamma,
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue,
  fPValue,
  fQuantile
} from "../../core/math/distributions.js";

/* ============================================================================
 * INTERNAL MATH & STATISTICAL HELPERS
 * ========================================================================== */

function sum(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s;
}

function mean(arr) {
  return arr.length ? sum(arr) / arr.length : NaN;
}

function varianceSample(arr) {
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

function stdDevSample(arr) {
  return Math.sqrt(Math.max(0, varianceSample(arr)));
}

function minVal(arr) {
  let m = arr[0];
  for (let i = 1; i < arr.length; i++) if (arr[i] < m) m = arr[i];
  return m;
}

function maxVal(arr) {
  let m = arr[0];
  for (let i = 1; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  return m;
}

function clamp(val, lo, hi) {
  if (!Number.isFinite(val)) return null;
  return Math.max(lo, Math.min(hi, val));
}

function pearsonCorr(x, y) {
  const n = x.length;
  if (n < 2) return null;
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
  if (denom <= 1e-15) return null;
  return Math.max(-1, Math.min(1, sxy / denom));
}

function corrPValue(r, n) {
  if (r === null || !Number.isFinite(r) || n <= 2) return null;
  const rAbs = Math.abs(r);
  if (rAbs >= 1 - 1e-15) return 0;
  const t = rAbs * Math.sqrt((n - 2) / Math.max(1e-15, 1 - r * r));
  return studentTPValueTwoTailed(t, n - 2);
}

function fisherZCI(r, n, ciLevel) {
  if (r === null || !Number.isFinite(r) || n <= 3 || Math.abs(r) >= 1 - 1e-12) {
    return { lower: null, upper: null };
  }
  const alpha = 1 - ciLevel / 100;
  const zCrit = normalQuantile(1 - alpha / 2);
  const zr = 0.5 * Math.log((1 + r) / (1 - r));
  const se = 1 / Math.sqrt(n - 3);
  return {
    lower: Math.tanh(zr - zCrit * se),
    upper: Math.tanh(zr + zCrit * se)
  };
}

/**
 * Average ranks (midranks) + tie sum T = sum(t^3 - t)
 */
function rankWithTies(arr) {
  const n = arr.length;
  const indexed = arr.map((v, idx) => ({ v, idx }));
  indexed.sort((a, b) => a.v - b.v);

  const ranks = new Array(n);
  let tieSum = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && indexed[j + 1].v === indexed[i].v) j++;
    const count = j - i + 1;
    const avgRank = (i + j + 2) / 2;
    for (let t = i; t <= j; t++) {
      ranks[indexed[t].idx] = avgRank;
    }
    if (count > 1) {
      tieSum += count * count * count - count;
    }
    i = j + 1;
  }
  return { ranks, tieSum };
}

function spearmanCorr(x, y) {
  if (x.length < 2) return null;
  const rx = rankWithTies(x).ranks;
  const ry = rankWithTies(y).ranks;
  return pearsonCorr(rx, ry);
}

/**
 * Compute Sample Covariance (S) and Correlation (R) matrices for k columns
 */
function computeCovCorrMatrices(cols) {
  const k = cols.length;
  const n = cols[0].length;
  const means = cols.map(mean);
  const cov = Array.from({ length: k }, () => new Array(k).fill(0));
  const corr = Array.from({ length: k }, () => new Array(k).fill(0));

  for (let i = 0; i < k; i++) {
    for (let j = i; j < k; j++) {
      let s = 0;
      const ci = cols[i];
      const cj = cols[j];
      const mi = means[i];
      const mj = means[j];
      for (let r = 0; r < n; r++) {
        s += (ci[r] - mi) * (cj[r] - mj);
      }
      const cVal = n > 1 ? s / (n - 1) : 0;
      cov[i][j] = cVal;
      cov[j][i] = cVal;
    }
  }

  const sds = cov.map((row, idx) => Math.sqrt(Math.max(0, row[idx])));
  for (let i = 0; i < k; i++) {
    for (let j = i; j < k; j++) {
      if (i === j) {
        corr[i][j] = sds[i] > 1e-15 ? 1 : 0;
      } else {
        const denom = sds[i] * sds[j];
        const rVal = denom > 1e-15 ? Math.max(-1, Math.min(1, cov[i][j] / denom)) : 0;
        corr[i][j] = rVal;
        corr[j][i] = rVal;
      }
    }
  }
  return { cov, corr, sds, means };
}

function safeInvert(mat) {
  try {
    const inv = invertMatrix(mat);
    if (!inv || !Array.isArray(inv) || inv.length !== mat.length) return null;
    for (let i = 0; i < inv.length; i++) {
      for (let j = 0; j < inv[i].length; j++) {
        if (!Number.isFinite(inv[i][j])) return null;
      }
    }
    return inv;
  } catch {
    return null;
  }
}

function safeLogDetPosDef(mat) {
  try {
    const L = cholesky(mat);
    if (!L || !Array.isArray(L)) return null;
    let logDet = 0;
    for (let i = 0; i < L.length; i++) {
      const diag = L[i][i];
      if (!Number.isFinite(diag) || diag <= 1e-15) return null;
      logDet += 2 * Math.log(diag);
    }
    return logDet;
  } catch {
    return null;
  }
}

/**
 * Dominant Eigenpair via Power Iteration (O(k^2), fast even for k = 100)
 * Applies shift if needed to ensure convergence to the largest positive eigenvalue.
 */
function dominantEigenpair(M, maxIter = 200, tol = 1e-9) {
  const k = M.length;
  // Estimate spectral shift for guaranteed positive dominance
  let shift = 0;
  for (let i = 0; i < k; i++) {
    let rowAbs = 0;
    for (let j = 0; j < k; j++) rowAbs += Math.abs(M[i][j]);
    if (rowAbs > shift) shift = rowAbs;
  }
  if (shift <= 1e-15) return { eigenvalue: 0, eigenvector: new Array(k).fill(0) };

  // Deterministic initialization based on column sums + slight asymmetry
  let v = new Array(k);
  let norm = 0;
  for (let i = 0; i < k; i++) {
    let colSum = 0;
    for (let j = 0; j < k; j++) colSum += M[i][j];
    v[i] = (Math.abs(colSum) > 1e-12 ? colSum : 1) + (i + 1) * 1e-4;
    norm += v[i] * v[i];
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < k; i++) v[i] /= norm;

  let lambdaShifted = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    const w = new Array(k).fill(0);
    for (let i = 0; i < k; i++) {
      let acc = shift * v[i];
      const row = M[i];
      for (let j = 0; j < k; j++) acc += row[j] * v[j];
      w[i] = acc;
    }
    let wNorm = 0;
    for (let i = 0; i < k; i++) wNorm += w[i] * w[i];
    wNorm = Math.sqrt(wNorm);
    if (wNorm <= 1e-15) break;

    let diff = 0;
    for (let i = 0; i < k; i++) {
      const next = w[i] / wNorm;
      diff += Math.abs(next - v[i]);
      v[i] = next;
    }
    lambdaShifted = wNorm;
    if (diff < tol) break;
  }

  // Exact Rayleigh quotient on original matrix M
  let num = 0;
  for (let i = 0; i < k; i++) {
    let mv = 0;
    for (let j = 0; j < k; j++) mv += M[i][j] * v[j];
    num += v[i] * mv;
  }
  // Orient eigenvector so sum of elements is non-negative
  if (sum(v) < 0) {
    for (let i = 0; i < k; i++) v[i] = -v[i];
  }
  return { eigenvalue: num, eigenvector: v };
}

/**
 * 1-Factor Principal Axis Factoring (PAF) on correlation matrix R
 * Returns standardized loadings, communalities, McDonald's Omega, CR, AVE
 */
function computeOneFactorModel(corr, sds, invCorr) {
  const k = corr.length;
  if (k < 2) return null;

  // First PCA eigenvalue (unreduced R) for variance explained
  const pca1 = dominantEigenpair(corr);
  const pcaEigen1 = Math.max(0, pca1.eigenvalue);
  const pcaVarExplainedPct = (pcaEigen1 / k) * 100;

  let loadingsStd = new Array(k).fill(0);
  if (k === 2) {
    const r12 = corr[0][1];
    if (r12 > 0) {
      const l = Math.sqrt(Math.min(0.9999, r12));
      loadingsStd = [l, l];
    } else {
      return {
        pcaEigen1,
        pcaVarExplainedPct,
        loadingsStd: null,
        communalities: null,
        omega: null,
        cr: null,
        ave: null
      };
    }
  } else {
    // Initialize communalities with SMC (or max |r_ij| fallback)
    let h2 = new Array(k);
    for (let i = 0; i < k; i++) {
      if (invCorr && invCorr[i][i] > 1e-12) {
        const smc = 1 - 1 / invCorr[i][i];
        h2[i] = Math.max(0.01, Math.min(0.99, smc));
      } else {
        let maxR = 0;
        for (let j = 0; j < k; j++) {
          if (i !== j && Math.abs(corr[i][j]) > maxR) maxR = Math.abs(corr[i][j]);
        }
        h2[i] = Math.max(0.01, Math.min(0.99, maxR));
      }
    }

    const reduced = corr.map(row => row.slice());
    for (let iter = 0; iter < 60; iter++) {
      for (let i = 0; i < k; i++) reduced[i][i] = h2[i];
      const eig = dominantEigenpair(reduced);
      if (eig.eigenvalue <= 1e-9) {
        loadingsStd = null;
        break;
      }
      const rootLam = Math.sqrt(eig.eigenvalue);
      let maxDelta = 0;
      for (let i = 0; i < k; i++) {
        const a = Math.max(-0.999, Math.min(0.999, eig.eigenvector[i] * rootLam));
        loadingsStd[i] = a;
        const nextH2 = Math.min(0.998, a * a);
        const delta = Math.abs(nextH2 - h2[i]);
        if (delta > maxDelta) maxDelta = delta;
        h2[i] = nextH2;
      }
      if (maxDelta < 1e-6) break;
    }
  }

  if (!loadingsStd) {
    return {
      pcaEigen1,
      pcaVarExplainedPct,
      loadingsStd: null,
      communalities: null,
      omega: null,
      cr: null,
      ave: null
    };
  }

  const communalities = loadingsStd.map(a => a * a);
  let sumUnstdLoad = 0;
  let sumUnstdErr = 0;
  let sumStdLoad = 0;
  let sumStdErr = 0;
  let sumH2 = 0;

  for (let i = 0; i < k; i++) {
    const a = loadingsStd[i];
    const h2i = communalities[i];
    const errStd = Math.max(0, 1 - h2i);
    sumStdLoad += a;
    sumStdErr += errStd;
    sumH2 += h2i;

    const lUnstd = a * sds[i];
    const errUnstd = sds[i] * sds[i] * errStd;
    sumUnstdLoad += lUnstd;
    sumUnstdErr += errUnstd;
  }

  const omegaDenom = sumUnstdLoad * sumUnstdLoad + sumUnstdErr;
  const omega = omegaDenom > 1e-15 ? (sumUnstdLoad * sumUnstdLoad) / omegaDenom : null;

  const crDenom = sumStdLoad * sumStdLoad + sumStdErr;
  const cr = crDenom > 1e-15 ? (sumStdLoad * sumStdLoad) / crDenom : null;
  const ave = sumH2 / k;

  return {
    pcaEigen1,
    pcaVarExplainedPct,
    loadingsStd,
    communalities,
    omega,
    cr,
    ave
  };
}

/**
 * Exact Feldt (1965) Confidence Interval for Cronbach's Alpha
 */
function feldtAlphaCI(alpha, n, k, ciLevel) {
  if (alpha === null || !Number.isFinite(alpha) || n < 3 || k < 2) {
    return { lower: null, upper: null };
  }
  const tail = (1 - ciLevel / 100) / 2;
  const df1 = n - 1;
  const df2 = (n - 1) * (k - 1);
  try {
    const fUpper = fQuantile(1 - tail, df1, df2);
    const fLower = 1 / fQuantile(1 - tail, df2, df1);
    const lower = 1 - (1 - alpha) * fUpper;
    const upper = 1 - (1 - alpha) * fLower;
    return {
      lower: Number.isFinite(lower) ? lower : null,
      upper: Number.isFinite(upper) ? Math.min(1, upper) : null
    };
  } catch {
    return { lower: null, upper: null };
  }
}

/**
 * Exact SPSS Spearman-Brown Coefficient (Equal & Unequal Length)
 */
function spearmanBrownCoefficients(r, k1, k2) {
  if (r === null || !Number.isFinite(r)) {
    return { equal: null, unequal: null };
  }
  const equal = Math.abs(1 + r) > 1e-12 ? (2 * r) / (1 + r) : null;

  if (k1 === k2) {
    return { equal, unequal: equal };
  }
  if (r >= 1 - 1e-12) return { equal: 1, unequal: 1 };
  if (r <= -1 + 1e-12) return { equal: null, unequal: null };
  if (Math.abs(r) < 1e-12) return { equal: 0, unequal: 0 };

  const k = k1 + k2;
  const p1p2 = (k1 * k2) / (k * k);
  const r2 = r * r;
  const disc = r2 * r2 + 4 * p1p2 * r2 * (1 - r2);
  const denom = 2 * p1p2 * (1 - r2);
  if (disc < 0 || Math.abs(denom) <= 1e-15) {
    return { equal, unequal: null };
  }
  const sign = r >= 0 ? 1 : -1;
  const unequal = (-r2 + sign * Math.sqrt(disc)) / denom;
  return { equal, unequal };
}

/**
 * Check strictly binary {0, 1} across all item columns
 */
function isStrictlyBinary01(cols) {
  let hasZero = false;
  let hasOne = false;
  for (let c = 0; c < cols.length; c++) {
    const col = cols[c];
    for (let r = 0; r < col.length; r++) {
      const v = col[r];
      if (v === 0) hasZero = true;
      else if (v === 1) hasOne = true;
      else return false;
    }
  }
  return hasZero && hasOne;
}

/**
 * KMO & Bartlett's Test of Sphericity
 */
function computeKmoBartlett(corr, invCorr, n) {
  const k = corr.length;
  let kmoOverall = null;
  let msaPerItem = null;

  if (invCorr) {
    let sumR2 = 0;
    let sumQ2 = 0;
    msaPerItem = new Array(k).fill(null);

    for (let i = 0; i < k; i++) {
      let itemR2 = 0;
      let itemQ2 = 0;
      for (let j = 0; j < k; j++) {
        if (i === j) continue;
        const r2 = corr[i][j] * corr[i][j];
        const denom = Math.sqrt(Math.max(0, invCorr[i][i] * invCorr[j][j]));
        const q = denom > 1e-15 ? -invCorr[i][j] / denom : 0;
        const q2 = q * q;
        itemR2 += r2;
        itemQ2 += q2;
      }
      sumR2 += itemR2;
      sumQ2 += itemQ2;
      msaPerItem[i] = (itemR2 + itemQ2) > 1e-15 ? itemR2 / (itemR2 + itemQ2) : null;
    }
    kmoOverall = (sumR2 + sumQ2) > 1e-15 ? sumR2 / (sumR2 + sumQ2) : null;
  }

  const logDet = safeLogDetPosDef(corr);
  let chi2 = null, df = (k * (k - 1)) / 2, p = null;
  if (logDet !== null && n > 1) {
    const factor = n - 1 - (2 * k + 5) / 6;
    if (factor > 0) {
      chi2 = Math.max(0, -factor * logDet);
      p = chiSquarePValue(chi2, df);
    }
  }

  return { kmoOverall, msaPerItem, chi2, df, p };
}

/* ============================================================================
 * INTER-RATER RELIABILITY & AGREEMENT ENGINE (ICC, KAPPA, KENDALL'S W)
 * ========================================================================== */

/**
 * Intraclass Correlation Coefficient (SPSS / McGraw & Wong 1996 Exact)
 * rows = subjects (n), cols = raters (k)
 */
function computeICC(rows, model, type, ciLevel) {
  const n = rows.length;
  const k = rows[0].length;
  if (n < 2 || k < 2) return null;

  let grandSum = 0;
  const rowMeans = new Array(n).fill(0);
  const colMeans = new Array(k).fill(0);

  for (let i = 0; i < n; i++) {
    let rs = 0;
    for (let j = 0; j < k; j++) {
      const v = rows[i][j];
      rs += v;
      colMeans[j] += v;
    }
    rowMeans[i] = rs / k;
    grandSum += rs;
  }
  const grandMean = grandSum / (n * k);
  for (let j = 0; j < k; j++) colMeans[j] /= n;

  let ssT = 0, ssR = 0, ssC = 0;
  for (let i = 0; i < n; i++) {
    const dr = rowMeans[i] - grandMean;
    ssR += k * dr * dr;
    for (let j = 0; j < k; j++) {
      const dt = rows[i][j] - grandMean;
      ssT += dt * dt;
    }
  }
  for (let j = 0; j < k; j++) {
    const dc = colMeans[j] - grandMean;
    ssC += n * dc * dc;
  }

  const ssE = Math.max(0, ssT - ssR - ssC);
  const ssW = ssC + ssE;

  const dfR = n - 1;
  const dfC = k - 1;
  const dfE = (n - 1) * (k - 1);
  const dfW = n * (k - 1);

  const msR = ssR / dfR;
  const msC = ssC / dfC;
  const msE = ssE / dfE;
  const msW = ssW / dfW;

  const tail = (1 - ciLevel / 100) / 2;

  let single = null, average = null;
  let singleCI = { lower: null, upper: null };
  let avgCI = { lower: null, upper: null };
  let fVal = null, df1 = dfR, df2 = dfE, pVal = null;

  if (model === "oneway-random") {
    df2 = dfW;
    const dSingle = msR + (k - 1) * msW;
    single = dSingle > 1e-15 ? (msR - msW) / dSingle : null;
    average = msR > 1e-15 ? (msR - msW) / msR : null;

    if (msW > 1e-15) {
      fVal = msR / msW;
      pVal = fPValue(fVal, df1, df2);
      const fCritU = fQuantile(1 - tail, df1, df2);
      const fCritL = fQuantile(1 - tail, df2, df1);
      const fl = fVal / fCritU;
      const fu = fVal * fCritL;
      singleCI = {
        lower: (fl - 1) / (fl + k - 1),
        upper: (fu - 1) / (fu + k - 1)
      };
      avgCI = {
        lower: fl > 1e-15 ? 1 - 1 / fl : null,
        upper: fu > 1e-15 ? 1 - 1 / fu : null
      };
    } else if (msR > 1e-15) {
      single = 1;
      average = 1;
      pVal = 0;
    }
  } else if (type === "consistency") {
    df2 = dfE;
    const dSingle = msR + (k - 1) * msE;
    single = dSingle > 1e-15 ? (msR - msE) / dSingle : null;
    average = msR > 1e-15 ? (msR - msE) / msR : null;

    if (msE > 1e-15) {
      fVal = msR / msE;
      pVal = fPValue(fVal, df1, df2);
      const fCritU = fQuantile(1 - tail, df1, df2);
      const fCritL = fQuantile(1 - tail, df2, df1);
      const fl = fVal / fCritU;
      const fu = fVal * fCritL;
      singleCI = {
        lower: (fl - 1) / (fl + k - 1),
        upper: (fu - 1) / (fu + k - 1)
      };
      avgCI = {
        lower: fl > 1e-15 ? 1 - 1 / fl : null,
        upper: fu > 1e-15 ? 1 - 1 / fu : null
      };
    } else if (msR > 1e-15) {
      single = 1;
      average = 1;
      pVal = 0;
    }
  } else {
    // Two-Way Mixed / Random — Absolute Agreement (McGraw & Wong, 1996)
    df2 = dfE;
    const dSingle = msR + (k - 1) * msE + (k / n) * (msC - msE);
    const dAvg = msR + (msC - msE) / n;
    single = Math.abs(dSingle) > 1e-15 ? (msR - msE) / dSingle : null;
    average = Math.abs(dAvg) > 1e-15 ? (msR - msE) / dAvg : null;

    if (msE > 1e-15) {
      fVal = msR / msE;
      pVal = fPValue(fVal, df1, df2);

      // Satterthwaite CI for Single ICC(A,1)
      if (single !== null && single < 1 - 1e-9 && single > -1 + 1e-9) {
        const a = (k * single) / (n * (1 - single));
        const b = 1 + (k * single * (n - 1)) / (n * (1 - single));
        const numV = Math.pow(a * msC + b * msE, 2);
        const denV = Math.pow(a * msC, 2) / dfC + Math.pow(b * msE, 2) / dfE;
        const v = denV > 1e-15 ? Math.max(1, numV / denV) : dfE;
        if (Number.isFinite(v)) {
          const f1 = fQuantile(1 - tail, n - 1, v);
          const f2 = fQuantile(1 - tail, v, n - 1);
          const lDen = f1 * (k * msC + (k * n - k - n) * msE) + n * msR;
          const uDen = k * msC + (k * n - k - n) * msE + n * f2 * msR;
          singleCI = {
            lower: Math.abs(lDen) > 1e-15 ? (n * (msR - f1 * msE)) / lDen : null,
            upper: Math.abs(uDen) > 1e-15 ? (n * (f2 * msR - msE)) / uDen : null
          };
        }
      }

      // Satterthwaite CI for Average ICC(A,k)
      if (average !== null && average < 1 - 1e-9 && average > -1 + 1e-9) {
        const c = average / (n * (1 - average));
        const d = 1 + (average * (n - 1)) / (n * (1 - average));
        const numVk = Math.pow(c * msC + d * msE, 2);
        const denVk = Math.pow(c * msC, 2) / dfC + Math.pow(d * msE, 2) / dfE;
        const vk = denVk > 1e-15 ? Math.max(1, numVk / denVk) : dfE;
        if (Number.isFinite(vk)) {
          const f1k = fQuantile(1 - tail, n - 1, vk);
          const f2k = fQuantile(1 - tail, vk, n - 1);
          const lDenK = f1k * (msC - msE) + n * msR;
          const uDenK = (msC - msE) + n * f2k * msR;
          avgCI = {
            lower: Math.abs(lDenK) > 1e-15 ? (n * (msR - f1k * msE)) / lDenK : null,
            upper: Math.abs(uDenK) > 1e-15 ? (n * (f2k * msR - msE)) / uDenK : null
          };
        }
      }
    } else if (msR > 1e-15 && msC <= 1e-15) {
      single = 1;
      average = 1;
      pVal = 0;
    }
  }

  return {
    single,
    average,
    singleCI,
    avgCI,
    fVal,
    df1,
    df2,
    pVal,
    anova: { ssR, dfR, msR, ssC, dfC, msC, ssE, dfE, msE, ssW, dfW, msW }
  };
}

/**
 * Cohen's Kappa (Unweighted, Linear Weighted, Quadratic Weighted) for 2 Raters
 * Exact Asymptotic SE (Fleiss, Cohen, & Everitt, 1969)
 */
function computePairwiseKappa(r1, r2, categories, weightType, ciLevel) {
  const n = r1.length;
  const q = categories.length;
  if (n < 2 || q < 2) return null;

  const idxMap = new Map();
  categories.forEach((c, idx) => idxMap.set(c, idx));

  const counts = Array.from({ length: q }, () => new Array(q).fill(0));
  for (let i = 0; i < n; i++) {
    const a = idxMap.get(r1[i]);
    const b = idxMap.get(r2[i]);
    if (a !== undefined && b !== undefined) counts[a][b]++;
  }

  const p = counts.map(row => row.map(v => v / n));
  const rowP = new Array(q).fill(0);
  const colP = new Array(q).fill(0);
  for (let i = 0; i < q; i++) {
    for (let j = 0; j < q; j++) {
      rowP[i] += p[i][j];
      colP[j] += p[i][j];
    }
  }

  const cMin = categories[0];
  const cMax = categories[q - 1];
  const span = cMax - cMin;

  const W = Array.from({ length: q }, (_, i) =>
    Array.from({ length: q }, (_, j) => {
      if (weightType === "unweighted") return i === j ? 1 : 0;
      if (span <= 1e-15) return i === j ? 1 : 0;
      const dist = Math.abs(categories[i] - categories[j]) / span;
      return weightType === "linear" ? 1 - dist : 1 - dist * dist;
    })
  );

  let po = 0, pe = 0;
  for (let i = 0; i < q; i++) {
    for (let j = 0; j < q; j++) {
      po += W[i][j] * p[i][j];
      pe += W[i][j] * rowP[i] * colP[j];
    }
  }

  const denom = 1 - pe;
  if (Math.abs(denom) <= 1e-15) {
    return { po, pe, kappa: null, se: null, se0: null, z: null, p: null, lower: null, upper: null };
  }

  const kappa = (po - pe) / denom;

  // Weighted marginals w_i. and w_.j
  const wRow = new Array(q).fill(0);
  const wCol = new Array(q).fill(0);
  for (let i = 0; i < q; i++) {
    for (let j = 0; j < q; j++) {
      wRow[i] += W[i][j] * colP[j];
      wCol[j] += W[i][j] * rowP[i];
    }
  }

  let sumUnrest = 0;
  let sumNull = 0;
  for (let i = 0; i < q; i++) {
    for (let j = 0; j < q; j++) {
      const termU = W[i][j] - (wRow[i] + wCol[j]) * (1 - kappa);
      sumUnrest += p[i][j] * termU * termU;

      const term0 = W[i][j] - (wRow[i] + wCol[j]);
      sumNull += rowP[i] * colP[j] * term0 * term0;
    }
  }

  const varNumU = Math.max(0, sumUnrest - Math.pow(kappa - pe * (1 - kappa), 2));
  const varNum0 = Math.max(0, sumNull - pe * pe);

  const se = Math.sqrt(varNumU) / (denom * Math.sqrt(n));
  const se0 = Math.sqrt(varNum0) / (denom * Math.sqrt(n));

  const z = se0 > 1e-15 ? kappa / se0 : null;
  const pVal = z !== null ? 2 * (1 - normalCDF(Math.abs(z))) : null;
  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);

  return {
    po,
    pe,
    kappa,
    se,
    se0,
    z,
    p: pVal,
    lower: Number.isFinite(se) ? kappa - zCrit * se : null,
    upper: Number.isFinite(se) ? Math.min(1, kappa + zCrit * se) : null
  };
}

/**
 * Fleiss' Multirater Kappa (SPSS Exact Variance under H0: Fleiss, Levin, & Paik, 2003)
 */
function computeFleissKappa(rows, categories, ciLevel) {
  const n = rows.length;
  const k = rows[0].length;
  const q = categories.length;
  if (n < 2 || k < 2 || q < 2) return null;

  const idxMap = new Map();
  categories.forEach((c, idx) => idxMap.set(c, idx));

  const catTotals = new Array(q).fill(0);
  let sumPi = 0;

  for (let i = 0; i < n; i++) {
    const rowCounts = new Array(q).fill(0);
    for (let j = 0; j < k; j++) {
      const idx = idxMap.get(rows[i][j]);
      if (idx !== undefined) {
        rowCounts[idx]++;
        catTotals[idx]++;
      }
    }
    let sumSq = 0;
    for (let c = 0; c < q; c++) sumSq += rowCounts[c] * rowCounts[c];
    sumPi += (sumSq - k) / (k * (k - 1));
  }

  const pBar = sumPi / n;
  const pj = catTotals.map(t => t / (n * k));
  let pe = 0;
  let sumP3 = 0;
  for (let c = 0; c < q; c++) {
    pe += pj[c] * pj[c];
    sumP3 += pj[c] * pj[c] * pj[c];
  }

  const denom = 1 - pe;
  if (Math.abs(denom) <= 1e-15) {
    return { po: pBar, pe, kappa: null, se: null, z: null, p: null, lower: null, upper: null };
  }

  const kappa = (pBar - pe) / denom;
  const varNum = pe - (2 * k - 3) * pe * pe + 2 * (k - 2) * sumP3;
  const varK = (2 / (n * k * (k - 1))) * Math.max(0, varNum) / (denom * denom);
  const se = Math.sqrt(varK);
  const z = se > 1e-15 ? kappa / se : null;
  const pVal = z !== null ? 2 * (1 - normalCDF(Math.abs(z))) : null;
  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);

  return {
    po: pBar,
    pe,
    kappa,
    se,
    z,
    p: pVal,
    lower: Number.isFinite(se) ? kappa - zCrit * se : null,
    upper: Number.isFinite(se) ? Math.min(1, kappa + zCrit * se) : null
  };
}

/**
 * Kendall's Coefficient of Concordance (W) for Inter-Rater Agreement
 * Columns = Raters (k), Rows = Subjects (n), with exact tie correction
 */
function computeKendallW(cols) {
  const k = cols.length;
  const n = cols[0].length;
  if (k < 2 || n < 2) return null;

  const rankSums = new Array(n).fill(0);
  let totalTieSum = 0;

  for (let j = 0; j < k; j++) {
    const { ranks, tieSum } = rankWithTies(cols[j]);
    totalTieSum += tieSum;
    for (let i = 0; i < n; i++) rankSums[i] += ranks[i];
  }

  const meanR = (k * (n + 1)) / 2;
  let S = 0;
  for (let i = 0; i < n; i++) {
    const d = rankSums[i] - meanR;
    S += d * d;
  }

  const denom = k * k * (n * n * n - n) - k * totalTieSum;
  if (denom <= 1e-15) return null;

  const W = Math.max(0, Math.min(1, (12 * S) / denom));
  const df = n - 1;
  const chi2 = k * df * W;
  const p = chiSquarePValue(chi2, df);

  return { W, chi2, df, p, nSubjects: n, kRaters: k };
}

/* ============================================================================
 * EXPERT CONTENT VALIDITY ENGINE (AIKEN'S V, I-CVI, S-CVI, MODIFIED KAPPA, CVR)
 * ========================================================================== */

function binomialProbHalf(k, a) {
  // P(X = a) for Binomial(k, 0.5) using logGamma for overflow safety
  const logComb = logGamma(k + 1) - logGamma(a + 1) - logGamma(k - a + 1);
  return Math.exp(logComb - k * Math.LN2);
}

function computeContentValidity(rows, scaleMin, scaleMax, cutoff) {
  const nItems = rows.length;
  const kExperts = rows[0].length;
  const span = scaleMax - scaleMin;

  const itemResults = [];
  let sumV = 0, sumICVI = 0, sumCVR = 0, uaCount = 0;

  for (let i = 0; i < nItems; i++) {
    const scores = rows[i];
    let sAiken = 0;
    let nRel = 0;
    for (let j = 0; j < kExperts; j++) {
      sAiken += scores[j] - scaleMin;
      if (scores[j] >= cutoff) nRel++;
    }
    const aikenV = span > 1e-12 ? sAiken / (kExperts * span) : null;
    const icvi = nRel / kExperts;
    const pc = binomialProbHalf(kExperts, nRel);
    const modKappa = Math.abs(1 - pc) > 1e-12 ? (icvi - pc) / (1 - pc) : null;
    const cvr = (nRel - kExperts / 2) / (kExperts / 2);

    if (aikenV !== null) sumV += aikenV;
    sumICVI += icvi;
    sumCVR += cvr;
    if (nRel === kExperts) uaCount++;

    itemResults.push({
      itemIndex: i + 1,
      meanScore: mean(scores),
      nRelevant: nRel,
      aikenV,
      icvi,
      pc,
      modKappa,
      cvr
    });
  }

  return {
    items: itemResults,
    summary: {
      nItems,
      kExperts,
      meanAikenV: span > 1e-12 ? sumV / nItems : null,
      scviAve: sumICVI / nItems,
      scviUA: uaCount / nItems,
      meanCVR: sumCVR / nItems
    }
  };
}

/* ============================================================================
 * SVG CHART GENERATORS (NATIVE ZERO-DEPENDENCY VECTOR GRAPHICS)
 * ========================================================================== */

function escapeXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function renderItemTotalSVG(items, rCrit, titleSuffix = "") {
  const count = items.length;
  const rowH = 24;
  const padTop = 38;
  const padBottom = 42;
  const padLeft = 140;
  const padRight = 58;
  const width = 620;
  const height = Math.max(190, padTop + padBottom + count * rowH);
  const plotW = width - padLeft - padRight;
  const plotH = count * rowH;

  // Determine x range: always covers [0, 1], expands to negative if needed
  let minR = 0;
  for (const it of items) {
    if (it.citc !== null && it.citc < minR) minR = it.citc;
  }
  const xMin = minR < 0 ? Math.max(-1, Math.floor(minR * 5) / 5 - 0.1) : 0;
  const xMax = 1.0;
  const xScale = v => padLeft + ((v - xMin) / (xMax - xMin)) * plotW;

  const x0 = xScale(0);
  const xRef03 = xScale(0.3);
  const xCrit = rCrit !== null && rCrit >= xMin && rCrit <= xMax ? xScale(rCrit) : null;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;font-family:'Segoe UI',Arial,sans-serif;background:#ffffff;">`;
  svg += `<text x="${width / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a">Corrected Item-Total Correlation${escapeXml(titleSuffix)}</text>`;

  // Grid lines
  const ticks = [];
  for (let t = Math.ceil(xMin * 5) / 5; t <= 1.001; t += 0.2) {
    ticks.push(Math.round(t * 10) / 10);
  }
  for (const t of ticks) {
    const tx = xScale(t);
    svg += `<line x1="${tx.toFixed(1)}" y1="${padTop}" x2="${tx.toFixed(1)}" y2="${padTop + plotH}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${tx.toFixed(1)}" y="${padTop + plotH + 16}" text-anchor="middle" font-size="10" fill="#475569">${t.toFixed(1)}</text>`;
  }

  // Zero axis
  svg += `<line x1="${x0.toFixed(1)}" y1="${padTop}" x2="${x0.toFixed(1)}" y2="${padTop + plotH}" stroke="#64748b" stroke-width="1.2"/>`;

  // Reference line r = 0.30
  svg += `<line x1="${xRef03.toFixed(1)}" y1="${padTop}" x2="${xRef03.toFixed(1)}" y2="${padTop + plotH}" stroke="#d97706" stroke-width="1.2" stroke-dasharray="4,3"/>`;
  svg += `<text x="${xRef03.toFixed(1)}" y="${padTop - 5}" text-anchor="middle" font-size="9.5" fill="#b45309">r = 0.30</text>`;

  // Critical r line
  if (xCrit !== null) {
    svg += `<line x1="${xCrit.toFixed(1)}" y1="${padTop}" x2="${xCrit.toFixed(1)}" y2="${padTop + plotH}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="2,2"/>`;
    svg += `<text x="${xCrit.toFixed(1)}" y="${padTop + plotH + 30}" text-anchor="middle" font-size="9.5" fill="#b91c1c">r_crit = ${rCrit.toFixed(3)}</text>`;
  }

  // Lollipop stems & dots
  for (let i = 0; i < count; i++) {
    const it = items[i];
    const cy = padTop + i * rowH + rowH / 2;
    const label = it.name.length > 18 ? it.name.slice(0, 17) + "…" : it.name;
    svg += `<text x="${padLeft - 8}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#1e293b">${escapeXml(label)}</text>`;

    if (it.citc !== null && Number.isFinite(it.citc)) {
      const cx = xScale(Math.max(xMin, Math.min(xMax, it.citc)));
      const col = it.citc < 0 ? "#dc2626" : "#1d4ed8";
      svg += `<line x1="${x0.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${col}" stroke-width="2.2"/>`;
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="${col}"/>`;
      const lblX = it.citc >= 0 ? cx + 8 : cx - 8;
      const anchor = it.citc >= 0 ? "start" : "end";
      svg += `<text x="${lblX.toFixed(1)}" y="${(cy + 3.5).toFixed(1)}" text-anchor="${anchor}" font-size="10" fill="#334155">${it.citc.toFixed(3)}</text>`;
    } else {
      svg += `<text x="${(x0 + 6).toFixed(1)}" y="${(cy + 3.5).toFixed(1)}" font-size="9.5" fill="#94a3b8">N/A</text>`;
    }
  }

  svg += `<text x="${padLeft + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="10.5" fill="#334155">Corrected Item-Total Correlation (r)</text>`;
  svg += `</svg>`;
  return svg;
}

/* ============================================================================
 * MODULE DEFINITION (SAT CONTRACT v1.2)
 * ========================================================================== */

export default {
  meta: {
    id: "validity",
    name: "Validity & Reliability Analysis",
    category: "descriptives",
    engine: "js-sync",
    requiresData: true,
    version: "2.0.0",
    customPanel: false
  },

  slots: [
    {
      id: "items",
      label: "Items / Raters (Numeric)",
      multiple: true,
      required: true,
      minItems: 2,
      allowedMeasures: ["scale", "ordinal", "nominal"]
    },
    {
      id: "criterion",
      label: "Criterion Variable (Optional)",
      multiple: false,
      required: false,
      allowedMeasures: ["scale", "ordinal"]
    },
    {
      id: "grouping",
      label: "Split / Grouping Variable (Optional)",
      multiple: false,
      required: false,
      allowedMeasures: ["nominal", "ordinal", "scale"]
    }
  ],

  options: [
    {
      group: "Internal Consistency & Item Validity",
      collapsed: false,
      items: [
        { id: "includeOverall", type: "checkbox", label: "Include overall sample when grouping", default: true },
        { id: "itemDescriptives", type: "checkbox", label: "Item & scale descriptive statistics", default: true },
        { id: "reliabilityStats", type: "checkbox", label: "Reliability statistics (Alpha, Omega, Guttman λ2/λ6)", default: true },
        { id: "itemTotalStats", type: "checkbox", label: "Item-total validity & reliability if deleted", default: true },
        { id: "includeSpearman", type: "checkbox", label: "Include Spearman's rho for item-total validity", default: false, dependsOn: "itemTotalStats" },
        { id: "splitHalf", type: "checkbox", label: "Split-half reliability (Spearman-Brown & Guttman)", default: false },
        {
          id: "splitMethod",
          type: "select",
          label: "Split-half method",
          default: "first-second",
          dependsOn: "splitHalf",
          options: [
            { value: "first-second", label: "First half vs. Second half (SPSS)" },
            { value: "odd-even", label: "Odd vs. Even items" }
          ]
        },
        { id: "dichotomousKR", type: "checkbox", label: "Dichotomous KR-20, KR-21 & CTT item analysis (0/1)", default: true },
        { id: "interItemMatrix", type: "checkbox", label: "Inter-item correlation matrix", default: false },
        { id: "itemPlot", type: "checkbox", label: "Corrected item-total correlation plot (SVG)", default: true }
      ]
    },
    {
      group: "Construct & Criterion Validity",
      collapsed: true,
      items: [
        { id: "constructValidity", type: "checkbox", label: "Unidimensional construct validity (KMO, Bartlett, Loadings, AVE, CR)", default: false },
        { id: "criterionValidity", type: "checkbox", label: "Criterion validity (requires Criterion Variable)", default: true }
      ]
    },
    {
      group: "Inter-Rater Reliability & Agreement",
      collapsed: true,
      items: [
        { id: "runICC", type: "checkbox", label: "Intraclass Correlation Coefficient (ICC)", default: false },
        {
          id: "iccModel",
          type: "select",
          label: "ICC Model",
          default: "twoway-mixed",
          dependsOn: "runICC",
          options: [
            { value: "twoway-mixed", label: "Two-Way Mixed (SPSS Default)" },
            { value: "twoway-random", label: "Two-Way Random" },
            { value: "oneway-random", label: "One-Way Random" }
          ]
        },
        {
          id: "iccType",
          type: "select",
          label: "ICC Type",
          default: "agreement",
          dependsOn: "runICC",
          options: [
            { value: "agreement", label: "Absolute Agreement" },
            { value: "consistency", label: "Consistency" }
          ]
        },
        { id: "runKappa", type: "checkbox", label: "Cohen's / Weighted / Fleiss' / Light's Kappa", default: false },
        { id: "runKendallW", type: "checkbox", label: "Kendall's Coefficient of Concordance (W)", default: false }
      ]
    },
    {
      group: "Expert Content Validity (Raters as Columns)",
      collapsed: true,
      items: [
        { id: "runContentValidity", type: "checkbox", label: "Aiken's V, I-CVI, S-CVI, Modified κ* & Lawshe CVR", default: false },
        { id: "aikenAutoBounds", type: "checkbox", label: "Auto-detect rating scale min & max from data", default: true, dependsOn: "runContentValidity" },
        { id: "scaleMin", type: "number", label: "Manual scale min (lo)", default: 1, min: -100, max: 100, step: 1, dependsOn: "runContentValidity" },
        { id: "scaleMax", type: "number", label: "Manual scale max (hi)", default: 5, min: -99, max: 100, step: 1, dependsOn: "runContentValidity" },
        { id: "cviCutoff", type: "number", label: "Relevant / essential threshold (≥)", default: 4, min: -100, max: 100, step: 1, dependsOn: "runContentValidity" }
      ]
    },
    {
      group: "Estimation Settings",
      collapsed: true,
      items: [
        { id: "ciLevel", type: "number", label: "Confidence interval (%)", default: 95, min: 50, max: 99.9, step: 0.5 },
        { id: "alphaLevel", type: "number", label: "Significance level (α) for critical r", default: 0.05, min: 0.001, max: 0.2, step: 0.01 }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const items = config.slots?.items || [];
    const criterion = config.slots?.criterion || null;
    const grouping = config.slots?.grouping || null;
    const opts = config.options || {};

    if (items.length < 2) {
      errors.push("Select at least 2 numeric variables in Items / Raters.");
    }
    if (items.length > 100) {
      errors.push("Maximum 100 variables are supported in Items / Raters.");
    }

    for (const varName of items) {
      const meta = dataContext.getVariableMeta(varName);
      if (!meta || meta.dataType !== "number") {
        errors.push(`Variable "${varName}" must be numeric.`);
      }
    }

    if (criterion) {
      const cMeta = dataContext.getVariableMeta(criterion);
      if (!cMeta || cMeta.dataType !== "number") {
        errors.push(`Criterion variable "${criterion}" must be numeric.`);
      }
      if (items.includes(criterion)) {
        errors.push(`Criterion variable "${criterion}" cannot also be placed in Items / Raters.`);
      }
    }

    if (grouping) {
      if (items.includes(grouping)) {
        errors.push(`Grouping variable "${grouping}" cannot also be placed in Items / Raters.`);
      }
      const gCol = dataContext.getColumn(grouping);
      const uniq = new Set(gCol.filter(v => v !== null && v !== undefined && v !== ""));
      if (uniq.size > 20) {
        errors.push(`Grouping variable "${grouping}" has ${uniq.size} unique categories (maximum allowed is 20).`);
      }
    }

    if (opts.runContentValidity && !opts.aikenAutoBounds) {
      if (Number(opts.scaleMax) <= Number(opts.scaleMin)) {
        errors.push("Manual scale max (hi) must be strictly greater than scale min (lo).");
      }
    }

    const anySelected =
      opts.itemDescriptives ||
      opts.reliabilityStats ||
      opts.itemTotalStats ||
      opts.splitHalf ||
      opts.dichotomousKR ||
      opts.interItemMatrix ||
      opts.itemPlot ||
      opts.constructValidity ||
      (opts.criterionValidity && criterion) ||
      opts.runICC ||
      opts.runKappa ||
      opts.runKendallW ||
      opts.runContentValidity;

    if (!anySelected) {
      errors.push("Select at least one statistical analysis option to run.");
    }

    if (errors.length === 0) {
      const varsToCheck = [...items];
      if (criterion && opts.criterionValidity) varsToCheck.push(criterion);
      if (grouping) varsToCheck.push(grouping);
      const mat = dataContext.getMatrix(varsToCheck, { missing: "listwise" });
      if (mat.nUsed < 3) {
        errors.push(`Insufficient complete observations (N = ${mat.nUsed}). At least 3 complete cases are required.`);
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config, runtime) {
    const items = config.slots.items;
    const criterionVar = config.slots.criterion || null;
    const groupVar = config.slots.grouping || null;
    const opts = config.options || {};

    const ciLevel = Number(opts.ciLevel) || 95;
    const alphaLevel = Number(opts.alphaLevel) || 0.05;
    const k = items.length;

    const reqVars = [...items];
    const critIdx = criterionVar && opts.criterionValidity ? reqVars.push(criterionVar) - 1 : -1;
    const grpIdx = groupVar ? reqVars.push(groupVar) - 1 : -1;

    const matrixData = dataContext.getMatrix(reqVars, { missing: "listwise" });
    const allRows = matrixData.rows;
    const nTotal = matrixData.nUsed;

    // Build analysis groups
    const groups = [];
    if (groupVar) {
      const uniqueMap = new Map();
      for (const row of allRows) {
        const rawG = row[grpIdx];
        const key = String(rawG);
        if (!uniqueMap.has(key)) {
          uniqueMap.set(key, {
            raw: rawG,
            label: dataContext.formatValueLabel(groupVar, rawG),
            rows: []
          });
        }
        uniqueMap.get(key).rows.push(row);
      }

      if (opts.includeOverall !== false) {
        groups.push({ id: "overall", label: "Overall Sample", rows: allRows });
      }
      const sortedKeys = Array.from(uniqueMap.keys()).sort((a, b) => {
        const na = Number(a), nb = Number(b);
        if (!Number.isNaN(na) && !Number.isNaN(nb)) return na - nb;
        return a.localeCompare(b);
      });
      for (const key of sortedKeys) {
        const entry = uniqueMap.get(key);
        groups.push({
          id: `grp_${key.replace(/[^a-zA-Z0-9_]/g, "_")}`,
          label: `${groupVar}: ${entry.label}`,
          rows: entry.rows
        });
      }
    } else {
      groups.push({ id: "overall", label: null, rows: allRows });
    }

    const blocks = [];
    let blockCounter = 0;
    const nextId = prefix => `${prefix}_${++blockCounter}`;

    for (const grp of groups) {
      const grpSuffix = grp.label ? ` — ${grp.label}` : "";
      const nG = grp.rows.length;

      if (nG < 3) {
        blocks.push({
          id: nextId("notice_small"),
          type: "notice",
          level: "warning",
          message: `Skipped group "${grp.label || "Overall"}": insufficient valid cases (N = ${nG}; minimum required is 3).`
        });
        continue;
      }

      // Extract item-only rows & columns
      const itemRows = grp.rows.map(r => r.slice(0, k));
      const itemCols = Array.from({ length: k }, (_, c) => itemRows.map(r => r[c]));
      const totals = itemRows.map(r => sum(r));
      const critCol = critIdx >= 0 ? grp.rows.map(r => r[critIdx]) : null;

      // Precompute core matrices & variances
      const { cov, corr, sds, means } = computeCovCorrMatrices(itemCols);
      const itemVars = cov.map((row, idx) => row[idx]);
      const sumItemVars = sum(itemVars);
      const varTotSample = varianceSample(totals);
      const varTotPop = varTotSample * ((nG - 1) / nG);
      const meanTot = mean(totals);
      const sdTot = Math.sqrt(Math.max(0, varTotSample));

      const invCorr = safeInvert(corr);
      const invCov = safeInvert(cov);

      // Cronbach's Alpha & Standardized Alpha
      const alphaRaw = varTotSample > 1e-15 ? (k / (k - 1)) * (1 - sumItemVars / varTotSample) : null;
      const alphaCI = feldtAlphaCI(alphaRaw, nG, k, ciLevel);

      let sumOffR = 0;
      let pairCount = 0;
      for (let i = 0; i < k; i++) {
        for (let j = i + 1; j < k; j++) {
          sumOffR += corr[i][j];
          pairCount++;
        }
      }
      const avgInterR = pairCount > 0 ? sumOffR / pairCount : null;
      const alphaStd =
        avgInterR !== null && Math.abs(1 + (k - 1) * avgInterR) > 1e-15
          ? (k * avgInterR) / (1 + (k - 1) * avgInterR)
          : null;

      // Critical r value (two-tailed)
      let rCrit = null;
      if (nG > 2) {
        const dfR = nG - 2;
        const tCrit = studentTQuantile(1 - alphaLevel / 2, dfR);
        rCrit = tCrit / Math.sqrt(tCrit * tCrit + dfR);
      }

      // ------------------------------------------------------------------
      // 1. ITEM & SCALE DESCRIPTIVE STATISTICS
      // ------------------------------------------------------------------
      if (opts.itemDescriptives) {
        const descRows = items.map((name, c) => ({
          item: name,
          n: nG,
          mean: means[c],
          sd: sds[c],
          min: minVal(itemCols[c]),
          max: maxVal(itemCols[c])
        }));
        descRows.push({
          item: "Scale Total",
          n: nG,
          mean: meanTot,
          sd: sdTot,
          min: minVal(totals),
          max: maxVal(totals)
        });

        blocks.push({
          id: nextId("tbl_desc"),
          type: "table",
          title: `Item and Scale Descriptive Statistics${grpSuffix}`,
          columns: [
            { key: "item", label: "Item / Scale", align: "left", format: "text" },
            { key: "n", label: "N", align: "right", format: "integer" },
            { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
            { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
            { key: "min", label: "Min", align: "right", format: "number", decimals: 3 },
            { key: "max", label: "Max", align: "right", format: "number", decimals: 3 }
          ],
          rows: descRows,
          footnotes: [`Note. Listwise N = ${nG}; Scale Variance = ${varTotSample.toFixed(3)}; Number of Items = ${k}.`]
        });
      }

      // ------------------------------------------------------------------
      // 2. RELIABILITY STATISTICS (ALPHA, STD ALPHA, OMEGA, GUTTMAN λ2/λ6)
      // ------------------------------------------------------------------
      let oneFactor = null;
      if (opts.reliabilityStats || opts.constructValidity) {
        oneFactor = computeOneFactorModel(corr, sds, invCorr);
      }

      if (opts.reliabilityStats) {
        // Guttman's Lambda-2
        let sumOffCovSq = 0;
        for (let i = 0; i < k; i++) {
          for (let j = 0; j < k; j++) {
            if (i !== j) sumOffCovSq += cov[i][j] * cov[i][j];
          }
        }
        const lambda2 =
          varTotSample > 1e-15
            ? 1 - sumItemVars / varTotSample + Math.sqrt((k / (k - 1)) * sumOffCovSq) / varTotSample
            : null;

        // Guttman's Lambda-6 (SMC-based)
        let lambda6 = null;
        if (invCov && varTotSample > 1e-15) {
          let sumErrSq = 0;
          let ok = true;
          for (let i = 0; i < k; i++) {
            if (invCov[i][i] <= 1e-12) {
              ok = false;
              break;
            }
            sumErrSq += 1 / invCov[i][i];
          }
          if (ok) lambda6 = 1 - sumErrSq / varTotSample;
        }

        const relRows = [
          {
            metric: "Cronbach's α",
            estimate: alphaRaw,
            ciLower: alphaCI.lower,
            ciUpper: alphaCI.upper,
            kItems: k
          },
          {
            metric: "Cronbach's α (Standardized Items)",
            estimate: alphaStd,
            ciLower: null,
            ciUpper: null,
            kItems: k
          },
          {
            metric: "McDonald's ω (1-Factor PAF)",
            estimate: oneFactor ? oneFactor.omega : null,
            ciLower: null,
            ciUpper: null,
            kItems: k
          },
          {
            metric: "Guttman's λ2",
            estimate: lambda2,
            ciLower: null,
            ciUpper: null,
            kItems: k
          },
          {
            metric: "Guttman's λ6 (SMC)",
            estimate: lambda6,
            ciLower: null,
            ciUpper: null,
            kItems: k
          },
          {
            metric: "Average Inter-Item Correlation (r̄)",
            estimate: avgInterR,
            ciLower: null,
            ciUpper: null,
            kItems: k
          }
        ];

        blocks.push({
          id: nextId("tbl_rel"),
          type: "table",
          title: `Internal Consistency Reliability Statistics${grpSuffix}`,
          columns: [
            { key: "metric", label: "Reliability Coefficient", align: "left", format: "text" },
            { key: "estimate", label: "Estimate", align: "right", format: "number", decimals: 3 },
            { key: "ciLower", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciUpper", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 },
            { key: "kItems", label: "N of Items", align: "right", format: "integer" }
          ],
          rows: relRows,
          footnotes: [
            `Note. Confidence interval for Cronbach's α computed via Feldt's (1965) exact F-distribution method (df1 = ${nG - 1}, df2 = ${(nG - 1) * (k - 1)}). McDonald's ω estimated via unidimensional Principal Axis Factoring.`
          ]
        });
      }

      // ------------------------------------------------------------------
      // 3. ITEM-TOTAL VALIDITY & RELIABILITY IF DELETED
      // ------------------------------------------------------------------
      const plotItems = [];
      if (opts.itemTotalStats || opts.itemPlot) {
        const itemTotalRows = [];
        for (let c = 0; c < k; c++) {
          const col = itemCols[c];
          const rPearson = pearsonCorr(col, totals);
          const pPearson = corrPValue(rPearson, nG);

          const restTotals = new Array(nG);
          for (let r = 0; r < nG; r++) restTotals[r] = totals[r] - col[r];

          const meanDel = mean(restTotals);
          const varDel = varianceSample(restTotals);
          const citc = pearsonCorr(col, restTotals);
          const pCitc = corrPValue(citc, nG);

          let smc = null;
          if (invCorr && invCorr[c][c] > 1e-12) {
            smc = clamp(1 - 1 / invCorr[c][c], 0, 1);
          }

          let alphaDel = null;
          if (k > 2 && varDel > 1e-15) {
            const sumVarDel = sumItemVars - itemVars[c];
            alphaDel = ((k - 1) / (k - 2)) * (1 - sumVarDel / varDel);
          }

          plotItems.push({ name: items[c], citc });

          if (opts.itemTotalStats) {
            const rowObj = {
              item: items[c],
              meanDel,
              varDel,
              rPearson,
              pPearson,
              citc,
              pCitc,
              smc,
              alphaDel
            };
            if (opts.includeSpearman) {
              const rho = spearmanCorr(col, totals);
              rowObj.rhoSpearman = rho;
              rowObj.pSpearman = corrPValue(rho, nG);
            }
            itemTotalRows.push(rowObj);
          }
        }

        if (opts.itemTotalStats) {
          const colsDef = [
            { key: "item", label: "Item", align: "left", format: "text" },
            { key: "meanDel", label: "Scale Mean if Deleted", align: "right", format: "number", decimals: 3 },
            { key: "varDel", label: "Scale Var. if Deleted", align: "right", format: "number", decimals: 3 },
            { key: "rPearson", label: "Item-Total r", align: "right", format: "number", decimals: 3 },
            { key: "pPearson", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ];
          if (opts.includeSpearman) {
            colsDef.push(
              { key: "rhoSpearman", label: "Item-Total ρ", align: "right", format: "number", decimals: 3 },
              { key: "pSpearman", label: "p (ρ)", align: "right", format: "pvalue", decimals: 3 }
            );
          }
          colsDef.push(
            { key: "citc", label: "Corrected Item-Total r", align: "right", format: "number", decimals: 3 },
            { key: "pCitc", label: "p (Corr.)", align: "right", format: "pvalue", decimals: 3 },
            { key: "smc", label: "SMC (R²)", align: "right", format: "number", decimals: 3 },
            { key: "alphaDel", label: "α if Item Deleted", align: "right", format: "number", decimals: 3 }
          );

          const foot = [
            `Note. Two-tailed critical r at α = ${alphaLevel} (df = ${nG - 2}) is ${rCrit !== null ? rCrit.toFixed(3) : "N/A"}.`
          ];
          if (k <= 2) {
            foot.push("Cronbach's α if Item Deleted is undefined when N of Items ≤ 2.");
          }
          if (!invCorr) {
            foot.push("Squared Multiple Correlation (SMC) unavailable due to singular or collinear correlation matrix.");
          }

          blocks.push({
            id: nextId("tbl_item_total"),
            type: "table",
            title: `Item-Total Validity and Reliability Statistics${grpSuffix}`,
            columns: colsDef,
            rows: itemTotalRows,
            footnotes: foot
          });
        }

        if (opts.itemPlot) {
          blocks.push({
            id: nextId("chart_citc"),
            type: "chart",
            title: `Item Discrimination Profile${grpSuffix}`,
            renderType: "svg",
            svg: renderItemTotalSVG(plotItems, rCrit, grpSuffix),
            footnotes: [
              `Note. Dashed amber line marks r = 0.30; dotted crimson line marks two-tailed critical r (${rCrit !== null ? rCrit.toFixed(3) : "N/A"}) at α = ${alphaLevel}.`
            ]
          });
        }
      }

      // ------------------------------------------------------------------
      // 4. SPLIT-HALF RELIABILITY (SPSS EXACT EQUAL & UNEQUAL LENGTH)
      // ------------------------------------------------------------------
      if (opts.splitHalf) {
        const splitMethod = opts.splitMethod || "first-second";
        const idxPart1 = [];
        const idxPart2 = [];

        if (splitMethod === "odd-even") {
          for (let c = 0; c < k; c++) {
            if (c % 2 === 0) idxPart1.push(c);
            else idxPart2.push(c);
          }
        } else {
          // SPSS default: Part 1 receives ceil(k/2), Part 2 receives floor(k/2)
          const splitPt = Math.ceil(k / 2);
          for (let c = 0; c < k; c++) {
            if (c < splitPt) idxPart1.push(c);
            else idxPart2.push(c);
          }
        }

        const k1 = idxPart1.length;
        const k2 = idxPart2.length;
        const h1 = new Array(nG).fill(0);
        const h2 = new Array(nG).fill(0);
        for (let r = 0; r < nG; r++) {
          for (const c of idxPart1) h1[r] += itemRows[r][c];
          for (const c of idxPart2) h2[r] += itemRows[r][c];
        }

        const rForms = pearsonCorr(h1, h2);
        const sb = spearmanBrownCoefficients(rForms, k1, k2);
        const varH1 = varianceSample(h1);
        const varH2 = varianceSample(h2);
        const guttmanSH = varTotSample > 1e-15 ? 2 * (1 - (varH1 + varH2) / varTotSample) : null;

        let alphaP1 = null;
        if (k1 >= 2 && varH1 > 1e-15) {
          const sumV1 = sum(idxPart1.map(c => itemVars[c]));
          alphaP1 = (k1 / (k1 - 1)) * (1 - sumV1 / varH1);
        }
        let alphaP2 = null;
        if (k2 >= 2 && varH2 > 1e-15) {
          const sumV2 = sum(idxPart2.map(c => itemVars[c]));
          alphaP2 = (k2 / (k2 - 1)) * (1 - sumV2 / varH2);
        }

        blocks.push({
          id: nextId("tbl_splithalf"),
          type: "table",
          title: `Split-Half Reliability Statistics${grpSuffix}`,
          columns: [
            { key: "metric", label: "Statistic", align: "left", format: "text" },
            { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
            { key: "items", label: "N of Items", align: "right", format: "integer" }
          ],
          rows: [
            { metric: "Cronbach's α — Part 1", value: alphaP1, items: k1 },
            { metric: "Cronbach's α — Part 2", value: alphaP2, items: k2 },
            { metric: "Correlation Between Forms (r)", value: rForms, items: k },
            { metric: "Spearman-Brown Coefficient (Equal Length)", value: sb.equal, items: k },
            { metric: "Spearman-Brown Coefficient (Unequal Length)", value: sb.unequal, items: k },
            { metric: "Guttman Split-Half Coefficient", value: guttmanSH, items: k }
          ],
          footnotes: [
            `Note. Split method: ${splitMethod === "odd-even" ? "Odd vs. Even items" : "First half vs. Second half (SPSS default)"}. Part 1 items: ${idxPart1.map(i => items[i]).join(", ")}. Part 2 items: ${idxPart2.map(i => items[i]).join(", ")}.`
          ]
        });
      }

      // ------------------------------------------------------------------
      // 5. DICHOTOMOUS RELIABILITY (KR-20, KR-21) & CTT ITEM ANALYSIS
      // ------------------------------------------------------------------
      if (opts.dichotomousKR) {
        if (isStrictlyBinary01(itemCols)) {
          let sumPQ = 0;
          const pIdxArr = [];
          for (let c = 0; c < k; c++) {
            const pProp = means[c]; // Since strictly 0/1, mean = proportion of 1s
            pIdxArr.push(pProp);
            sumPQ += pProp * (1 - pProp);
          }

          // Consistent population variance denominator guarantees KR-20 === Cronbach's Alpha and KR-21 <= KR-20
          const kr20 = varTotPop > 1e-15 ? (k / (k - 1)) * (1 - sumPQ / varTotPop) : null;
          const kr21 = varTotPop > 1e-15 ? (k / (k - 1)) * (1 - (meanTot * (k - meanTot)) / (k * varTotPop)) : null;

          blocks.push({
            id: nextId("tbl_kr"),
            type: "table",
            title: `Kuder-Richardson Dichotomous Reliability${grpSuffix}`,
            columns: [
              { key: "method", label: "Method", align: "left", format: "text" },
              { key: "coef", label: "Coefficient", align: "right", format: "number", decimals: 3 },
              { key: "kItems", label: "N of Items", align: "right", format: "integer" }
            ],
            rows: [
              { method: "Kuder-Richardson 20 (KR-20)", coef: kr20, kItems: k },
              { method: "Kuder-Richardson 21 (KR-21)", coef: kr21, kItems: k }
            ],
            footnotes: [
              `Note. Computed on strictly binary {0, 1} scores using consistent population variance (σ² = ${varTotPop.toFixed(3)}, Σpq = ${sumPQ.toFixed(3)}).`
            ]
          });

          // Classical Test Theory (CTT) Item Difficulty & 27% Upper-Lower Discrimination Index
          const order = totals.map((val, idx) => ({ val, idx })).sort((a, b) => b.val - a.val);
          const n27 = nG >= 4 ? Math.max(1, Math.round(0.27 * nG)) : 0;
          const upperIdx = n27 > 0 ? order.slice(0, n27).map(o => o.idx) : [];
          const lowerIdx = n27 > 0 ? order.slice(nG - n27).map(o => o.idx) : [];

          const cttRows = items.map((name, c) => {
            const pProp = pIdxArr[c];
            const pq = pProp * (1 - pProp);
            const restTotals = totals.map((t, r) => t - itemCols[c][r]);
            const rpb = pearsonCorr(itemCols[c], totals);
            const rpbCorr = pearsonCorr(itemCols[c], restTotals);
            let dIndex = null;
            if (n27 > 0) {
              const pUpper = sum(upperIdx.map(idx => itemCols[c][idx])) / n27;
              const pLower = sum(lowerIdx.map(idx => itemCols[c][idx])) / n27;
              dIndex = pUpper - pLower;
            }
            return {
              item: name,
              pIndex: pProp,
              pq,
              rpb,
              rpbCorr,
              dIndex
            };
          });

          blocks.push({
            id: nextId("tbl_ctt"),
            type: "table",
            title: `Dichotomous Classical Test Theory (CTT) Item Analysis${grpSuffix}`,
            columns: [
              { key: "item", label: "Item", align: "left", format: "text" },
              { key: "pIndex", label: "Difficulty (p)", align: "right", format: "number", decimals: 3 },
              { key: "pq", label: "Variance (pq)", align: "right", format: "number", decimals: 3 },
              { key: "rpb", label: "Point-Biserial r", align: "right", format: "number", decimals: 3 },
              { key: "rpbCorr", label: "Corrected r_pb", align: "right", format: "number", decimals: 3 },
              { key: "dIndex", label: "Discrimination (D27%)", align: "right", format: "number", decimals: 3 }
            ],
            rows: cttRows,
            footnotes: [
              `Note. Difficulty (p) = proportion of 1 responses. Discrimination (D27%) = P_upper − P_lower using Kelley's 27% extreme groups (n_group = ${n27}).`
            ]
          });
        } else {
          blocks.push({
            id: nextId("notice_kr"),
            type: "notice",
            level: "info",
            message: `KR-20 / KR-21 skipped${grpSuffix}: requires strictly binary {0, 1} item scores.`
          });
        }
      }

      // ------------------------------------------------------------------
      // 6. INTER-ITEM CORRELATION MATRIX
      // ------------------------------------------------------------------
      if (opts.interItemMatrix) {
        blocks.push({
          id: nextId("mat_interitem"),
          type: "matrix",
          title: `Inter-Item Correlation Matrix${grpSuffix}`,
          headers: ["Item", ...items],
          rows: items.map((name, i) => [name, ...corr[i]]),
          decimals: 3,
          footnotes: [`Note. Pearson product-moment correlation coefficients (N = ${nG}).`]
        });
      }

      // ------------------------------------------------------------------
      // 7. UNIDIMENSIONAL CONSTRUCT VALIDITY (KMO, BARTLETT, LOADINGS, AVE, CR)
      // ------------------------------------------------------------------
      if (opts.constructValidity) {
        const kb = computeKmoBartlett(corr, invCorr, nG);

        blocks.push({
          id: nextId("tbl_kmo"),
          type: "table",
          title: `Sampling Adequacy and Unidimensional Construct Validity${grpSuffix}`,
          columns: [
            { key: "metric", label: "Statistic", align: "left", format: "text" },
            { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: [
            { metric: "Kaiser-Meyer-Olkin (KMO) MSA", value: kb.kmoOverall, df: null, p: null },
            { metric: "Bartlett's Test of Sphericity (χ²)", value: kb.chi2, df: kb.df, p: kb.p },
            { metric: "1st Component Eigenvalue", value: oneFactor ? oneFactor.pcaEigen1 : null, df: null, p: null },
            { metric: "1st Component Variance Explained (%)", value: oneFactor ? oneFactor.pcaVarExplainedPct : null, df: null, p: null },
            { metric: "Average Variance Extracted (AVE)", value: oneFactor ? oneFactor.ave : null, df: null, p: null },
            { metric: "Composite Reliability (CR)", value: oneFactor ? oneFactor.cr : null, df: null, p: null }
          ],
          footnotes: [
            "Note. AVE and CR computed from unidimensional Principal Axis Factoring standardized loadings. KMO and Bartlett's test require a positive-definite correlation matrix."
          ]
        });

        if (oneFactor && oneFactor.loadingsStd) {
          const loadRows = items.map((name, c) => ({
            item: name,
            loading: oneFactor.loadingsStd[c],
            h2: oneFactor.communalities[c],
            uniqueness: 1 - oneFactor.communalities[c],
            msa: kb.msaPerItem ? kb.msaPerItem[c] : null
          }));
          blocks.push({
            id: nextId("tbl_loadings"),
            type: "table",
            title: `Unidimensional Factor Loadings and Individual MSA${grpSuffix}`,
            columns: [
              { key: "item", label: "Item", align: "left", format: "text" },
              { key: "loading", label: "Factor Loading (λ)", align: "right", format: "number", decimals: 3 },
              { key: "h2", label: "Communality (h²)", align: "right", format: "number", decimals: 3 },
              { key: "uniqueness", label: "Uniqueness (1 − h²)", align: "right", format: "number", decimals: 3 },
              { key: "msa", label: "Individual MSA", align: "right", format: "number", decimals: 3 }
            ],
            rows: loadRows,
            footnotes: ["Note. Extraction method: 1-Factor Principal Axis Factoring (PAF)."]
          });
        }
      }

      // ------------------------------------------------------------------
      // 8. CRITERION VALIDITY (CONCURRENT / PREDICTIVE)
      // ------------------------------------------------------------------
      if (opts.criterionValidity && critCol) {
        const critRows = [];
        const addCritRow = (label, vec) => {
          const r = pearsonCorr(vec, critCol);
          const p = corrPValue(r, nG);
          const ci = fisherZCI(r, nG, ciLevel);
          const rho = spearmanCorr(vec, critCol);
          const pRho = corrPValue(rho, nG);
          critRows.push({
            target: label,
            r,
            r2: r !== null ? r * r : null,
            p,
            ciLower: ci.lower,
            ciUpper: ci.upper,
            rho,
            pRho
          });
        };

        addCritRow("Scale Total Score", totals);
        for (let c = 0; c < k; c++) {
          addCritRow(items[c], itemCols[c]);
        }

        blocks.push({
          id: nextId("tbl_criterion"),
          type: "table",
          title: `Criterion Validity Against "${criterionVar}"${grpSuffix}`,
          columns: [
            { key: "target", label: "Scale / Item", align: "left", format: "text" },
            { key: "r", label: "Pearson r", align: "right", format: "number", decimals: 3 },
            { key: "r2", label: "R²", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p (r)", align: "right", format: "pvalue", decimals: 3 },
            { key: "ciLower", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciUpper", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 },
            { key: "rho", label: "Spearman ρ", align: "right", format: "number", decimals: 3 },
            { key: "pRho", label: "p (ρ)", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: critRows,
          footnotes: [
            `Note. Confidence intervals for Pearson r computed via Fisher's r-to-z transformation (N = ${nG}).`
          ]
        });
      }

      // ------------------------------------------------------------------
      // 9. INTER-RATER RELIABILITY: INTRACLASS CORRELATION COEFFICIENT (ICC)
      // ------------------------------------------------------------------
      if (opts.runICC) {
        const iccModel = opts.iccModel || "twoway-mixed";
        const iccType = opts.iccType || "agreement";
        const icc = computeICC(itemRows, iccModel, iccType, ciLevel);

        if (icc) {
          const modelLabel =
            iccModel === "oneway-random"
              ? "One-Way Random"
              : iccModel === "twoway-random"
              ? "Two-Way Random"
              : "Two-Way Mixed";
          const typeLabel =
            iccModel === "oneway-random"
              ? "Absolute Agreement (ICC 1)"
              : iccType === "consistency"
              ? "Consistency"
              : "Absolute Agreement";

          blocks.push({
            id: nextId("tbl_icc"),
            type: "table",
            title: `Intraclass Correlation Coefficient (ICC)${grpSuffix}`,
            columns: [
              { key: "measure", label: "Measure", align: "left", format: "text" },
              { key: "icc", label: "ICC", align: "right", format: "number", decimals: 3 },
              { key: "ciLower", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
              { key: "ciUpper", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 },
              { key: "fVal", label: "F", align: "right", format: "number", decimals: 3 },
              { key: "df1", label: "df1", align: "right", format: "integer" },
              { key: "df2", label: "df2", align: "right", format: "integer" },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: [
              {
                measure: "Single Measures",
                icc: icc.single,
                ciLower: icc.singleCI.lower,
                ciUpper: icc.singleCI.upper,
                fVal: icc.fVal,
                df1: icc.df1,
                df2: icc.df2,
                p: icc.pVal
              },
              {
                measure: "Average Measures",
                icc: icc.average,
                ciLower: icc.avgCI.lower,
                ciUpper: icc.avgCI.upper,
                fVal: icc.fVal,
                df1: icc.df1,
                df2: icc.df2,
                p: icc.pVal
              }
            ],
            footnotes: [
              `Note. Model: ${modelLabel}; Type: ${typeLabel} (${nG} subjects × ${k} raters). Confidence intervals computed per McGraw & Wong (1996); F-test evaluates H0: ICC = 0.`
            ]
          });
        }
      }

      // ------------------------------------------------------------------
      // 10. INTER-RATER AGREEMENT: COHEN'S / WEIGHTED / FLEISS' / LIGHT'S KAPPA
      // ------------------------------------------------------------------
      if (opts.runKappa) {
        const catSet = new Set();
        for (let r = 0; r < nG; r++) {
          for (let c = 0; c < k; c++) catSet.add(itemRows[r][c]);
        }
        const categories = Array.from(catSet).sort((a, b) => a - b);

        if (categories.length < 2) {
          blocks.push({
            id: nextId("notice_kappa_const"),
            type: "notice",
            level: "warning",
            message: `Kappa statistics skipped${grpSuffix}: ratings are constant (only 1 unique rating value found).`
          });
        } else if (categories.length > 50) {
          blocks.push({
            id: nextId("notice_kappa_cont"),
            type: "notice",
            level: "warning",
            message: `Kappa statistics skipped${grpSuffix}: ${categories.length} unique rating values detected (maximum 50 discrete categories). Use ICC for continuous ratings.`
          });
        } else {
          const kappaRows = [];
          const footNotes = [`Note. Evaluated across ${nG} subjects, ${k} raters, and ${categories.length} unique rating categories.`];

          if (categories.length > 20) {
            footNotes.push("High number of discrete categories detected; verify that ratings are categorical/ordinal rather than continuous.");
          }

          if (k === 2) {
            const ku = computePairwiseKappa(itemCols[0], itemCols[1], categories, "unweighted", ciLevel);
            if (ku) {
              kappaRows.push({
                method: "Cohen's Kappa (Unweighted)",
                po: ku.po,
                pe: ku.pe,
                kappa: ku.kappa,
                se: ku.se,
                z: ku.z,
                p: ku.p,
                ciLower: ku.lower,
                ciUpper: ku.upper
              });
            }
            if (categories.length >= 3) {
              const kl = computePairwiseKappa(itemCols[0], itemCols[1], categories, "linear", ciLevel);
              const kq = computePairwiseKappa(itemCols[0], itemCols[1], categories, "quadratic", ciLevel);
              if (kl) {
                kappaRows.push({
                  method: "Weighted Kappa (Linear)",
                  po: kl.po,
                  pe: kl.pe,
                  kappa: kl.kappa,
                  se: kl.se,
                  z: kl.z,
                  p: kl.p,
                  ciLower: kl.lower,
                  ciUpper: kl.upper
                });
              }
              if (kq) {
                kappaRows.push({
                  method: "Weighted Kappa (Quadratic)",
                  po: kq.po,
                  pe: kq.pe,
                  kappa: kq.kappa,
                  se: kq.se,
                  z: kq.z,
                  p: kq.p,
                  ciLower: kq.lower,
                  ciUpper: kq.upper
                });
              }
            }
            const kf = computeFleissKappa(itemRows, categories, ciLevel);
            if (kf) {
              kappaRows.push({
                method: "Fleiss' Kappa",
                po: kf.po,
                pe: kf.pe,
                kappa: kf.kappa,
                se: kf.se,
                z: kf.z,
                p: kf.p,
                ciLower: kf.lower,
                ciUpper: kf.upper
              });
            }
            footNotes.push("Cohen's & Weighted Kappa SE and CI follow Fleiss, Cohen, & Everitt (1969); z-test uses asymptotic SE under H0: κ = 0.");
          } else {
            // Multirater (k >= 3): Fleiss' Kappa + Light's Kappa (Mean Pairwise)
            const kf = computeFleissKappa(itemRows, categories, ciLevel);
            if (kf) {
              kappaRows.push({
                method: "Fleiss' Multirater Kappa",
                po: kf.po,
                pe: kf.pe,
                kappa: kf.kappa,
                se: kf.se,
                z: kf.z,
                p: kf.p,
                ciLower: kf.lower,
                ciUpper: kf.upper
              });
            }

            let sumK = 0, sumPo = 0, sumPe = 0, validPairs = 0;
            let sumKQ = 0, validPairsQ = 0;
            for (let a = 0; a < k; a++) {
              for (let b = a + 1; b < k; b++) {
                const kp = computePairwiseKappa(itemCols[a], itemCols[b], categories, "unweighted", ciLevel);
                if (kp && kp.kappa !== null) {
                  sumK += kp.kappa;
                  sumPo += kp.po;
                  sumPe += kp.pe;
                  validPairs++;
                }
                if (categories.length >= 3) {
                  const kpq = computePairwiseKappa(itemCols[a], itemCols[b], categories, "quadratic", ciLevel);
                  if (kpq && kpq.kappa !== null) {
                    sumKQ += kpq.kappa;
                    validPairsQ++;
                  }
                }
              }
            }
            if (validPairs > 0) {
              kappaRows.push({
                method: "Light's Kappa (Mean Pairwise Cohen's κ)",
                po: sumPo / validPairs,
                pe: sumPe / validPairs,
                kappa: sumK / validPairs,
                se: null,
                z: null,
                p: null,
                ciLower: null,
                ciUpper: null
              });
            }
            if (validPairsQ > 0) {
              kappaRows.push({
                method: "Mean Pairwise Weighted Kappa (Quadratic)",
                po: null,
                pe: null,
                kappa: sumKQ / validPairsQ,
                se: null,
                z: null,
                p: null,
                ciLower: null,
                ciUpper: null
              });
            }
            footNotes.push(`Fleiss' Kappa asymptotic SE follows Fleiss, Levin, & Paik (2003). Light's Kappa averaged across ${validPairs} rater pairs.`);
          }

          blocks.push({
            id: nextId("tbl_kappa"),
            type: "table",
            title: `Inter-Rater Agreement (Kappa Statistics)${grpSuffix}`,
            columns: [
              { key: "method", label: "Agreement Index", align: "left", format: "text" },
              { key: "po", label: "Observed (Po)", align: "right", format: "number", decimals: 3 },
              { key: "pe", label: "Expected (Pe)", align: "right", format: "number", decimals: 3 },
              { key: "kappa", label: "Kappa (κ)", align: "right", format: "number", decimals: 3 },
              { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
              { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
              { key: "ciLower", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
              { key: "ciUpper", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
            ],
            rows: kappaRows,
            footnotes: footNotes
          });
        }
      }

      // ------------------------------------------------------------------
      // 11. KENDALL'S COEFFICIENT OF CONCORDANCE (W)
      // ------------------------------------------------------------------
      if (opts.runKendallW) {
        const kw = computeKendallW(itemCols);
        if (kw) {
          blocks.push({
            id: nextId("tbl_kendallw"),
            type: "table",
            title: `Kendall's Coefficient of Concordance (W)${grpSuffix}`,
            columns: [
              { key: "nSubjects", label: "Subjects (n)", align: "right", format: "integer" },
              { key: "kRaters", label: "Raters (k)", align: "right", format: "integer" },
              { key: "W", label: "Kendall's W", align: "right", format: "number", decimals: 3 },
              { key: "chi2", label: "χ²", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: [kw],
            footnotes: [
              "Note. Columns represent raters ranking rows (subjects), computed with exact tie correction (Siegel & Castellan, 1988)."
            ]
          });
        }
      }

      // ------------------------------------------------------------------
      // 12. EXPERT CONTENT VALIDITY (AIKEN'S V, I-CVI, S-CVI, MODIFIED κ*, CVR)
      // ------------------------------------------------------------------
      if (opts.runContentValidity) {
        let lo = Number(opts.scaleMin);
        let hi = Number(opts.scaleMax);
        if (opts.aikenAutoBounds !== false) {
          lo = Infinity;
          hi = -Infinity;
          for (let r = 0; r < nG; r++) {
            for (let c = 0; c < k; c++) {
              const v = itemRows[r][c];
              if (v < lo) lo = v;
              if (v > hi) hi = v;
            }
          }
        }
        const cutoff = Number(opts.cviCutoff);

        if (hi <= lo) {
          blocks.push({
            id: nextId("notice_cv"),
            type: "notice",
            level: "warning",
            message: `Content validity skipped${grpSuffix}: scale maximum (${hi}) must be greater than scale minimum (${lo}).`
          });
        } else {
          const cv = computeContentValidity(itemRows, lo, hi, cutoff);

          blocks.push({
            id: nextId("tbl_cv_summary"),
            type: "table",
            title: `Expert Content Validity Summary${grpSuffix}`,
            columns: [
              { key: "metric", label: "Scale-Level Index", align: "left", format: "text" },
              { key: "value", label: "Estimate", align: "right", format: "number", decimals: 3 }
            ],
            rows: [
              { metric: "Mean Aiken's V", value: cv.summary.meanAikenV },
              { metric: "S-CVI/Ave (Average I-CVI)", value: cv.summary.scviAve },
              { metric: "S-CVI/UA (Universal Agreement)", value: cv.summary.scviUA },
              { metric: "Mean Lawshe's CVR (CVI)", value: cv.summary.meanCVR }
            ],
            footnotes: [
              `Note. Rows treated as evaluated items (N = ${cv.summary.nItems}); columns treated as expert raters (k = ${cv.summary.kExperts}). Scale bounds: [${lo}, ${hi}]; relevance/essential threshold: ≥ ${cutoff}.`
            ]
          });

          blocks.push({
            id: nextId("tbl_cv_items"),
            type: "table",
            title: `Item-Level Expert Content Validity Indices${grpSuffix}`,
            columns: [
              { key: "itemLabel", label: "Row / Item", align: "left", format: "text" },
              { key: "meanScore", label: "Mean Rating", align: "right", format: "number", decimals: 3 },
              { key: "nRelevant", label: `Experts ≥ ${cutoff}`, align: "right", format: "integer" },
              { key: "aikenV", label: "Aiken's V", align: "right", format: "number", decimals: 3 },
              { key: "icvi", label: "I-CVI", align: "right", format: "number", decimals: 3 },
              { key: "pc", label: "Chance Prob. (pc)", align: "right", format: "number", decimals: 4 },
              { key: "modKappa", label: "Modified κ*", align: "right", format: "number", decimals: 3 },
              { key: "cvr", label: "Lawshe CVR", align: "right", format: "number", decimals: 3 }
            ],
            rows: cv.items.map(it => ({
              itemLabel: `Item ${it.itemIndex}`,
              meanScore: it.meanScore,
              nRelevant: it.nRelevant,
              aikenV: it.aikenV,
              icvi: it.icvi,
              pc: it.pc,
              modKappa: it.modKappa,
              cvr: it.cvr
            })),
            footnotes: [
              "Note. Aiken's V (Aiken, 1985); I-CVI and Modified Kappa κ* (Polit, Beck, & Owen, 2007); CVR (Lawshe, 1975)."
            ]
          });
        }
      }
    }

    return {
      title: "Validity & Reliability Analysis",
      subtitle: `${k} Variables (${items.slice(0, 4).join(", ")}${k > 4 ? ", …" : ""})${groupVar ? ` | Grouped by ${groupVar}` : ""}`,
      meta: {
        nUsed: nTotal,
        nExcluded: matrixData.nExcluded
      },
      blocks
    };
  }
};
