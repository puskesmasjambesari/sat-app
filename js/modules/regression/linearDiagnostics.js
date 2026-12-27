/**
 * linearDiagnostics.js — Shared Classical Assumptions, Lack of Fit,
 * Collinearity (Belsley-Kuh-Welsch), Stability (CUSUM/CUSUMSQ) & Residual Diagnostics Engine.
 * Supports both Simple Linear Regression and Multiple Linear Regression (OLS & WLS).
 * Zero DOM dependencies; reuses SAT core math and glmDiagnostics where applicable.
 */

import {
  zeros,
  matMul,
  trace,
  invertMatrix,
  jacobiEigen
} from "../../core/math/linalg.js";

import {
  logGamma,
  regularizedIncompleteBeta,
  normalCDF,
  fPValue,
  chiSquarePValue,
  chiSquareQuantile
} from "../../core/math/distributions.js";

import { shapiroWilkTest } from "../hypothesis/glmDiagnostics.js";
import { qrSolveRankRevealing, fitLinearModel } from "./linearCore.js";

/* ============================================================================
 * INTERNAL HELPERS
 * ========================================================================== */

function arrayMean(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return arr.length > 0 ? s / arr.length : NaN;
}

function arrayStats(arr) {
  const n = arr.length;
  if (n === 0) return { min: NaN, max: NaN, mean: NaN, sd: NaN, n: 0 };
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = arr[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  const mean = sum / n;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - mean;
    ss += d * d;
  }
  const sd = n > 1 ? Math.sqrt(ss / (n - 1)) : NaN;
  return { min, max, mean, sd, n };
}

/**
 * Runs auxiliary OLS regression of `dep` on design matrix `Xmat` (including intercept)
 * and returns R^2, SSE, rank, F-statistic, LM-statistic, and exact p-values.
 */
function runAuxRegression(dep, Xmat) {
  const n = dep.length;
  const qr = qrSolveRankRevealing(Xmat, dep);
  const rank = qr.rank;
  const k = Xmat[0].length;

  const meanDep = arrayMean(dep);
  let sst = 0;
  let sse = 0;
  for (let i = 0; i < n; i++) {
    let pred = 0;
    for (let j = 0; j < k; j++) pred += Xmat[i][j] * qr.beta[j];
    const e = dep[i] - pred;
    sse += e * e;
    const d = dep[i] - meanDep;
    sst += d * d;
  }

  const r2 = sst > 1e-15 ? Math.max(0, Math.min(1, 1 - sse / sst)) : 0;
  const df1 = rank - 1;
  const df2 = n - rank;

  const lm = n * r2;
  const pLM = df1 > 0 && Number.isFinite(lm) ? chiSquarePValue(lm, df1) : NaN;
  const fStat = df1 > 0 && df2 > 0 && r2 < 1
    ? (r2 / df1) / ((1 - r2) / df2)
    : (df1 > 0 && df2 > 0 && r2 >= 1 ? Infinity : NaN);
  const pF = Number.isFinite(fStat) ? fPValue(fStat, df1, df2) : (fStat === Infinity ? 0 : NaN);

  return { rank, sse, sst, r2, df1, df2, lm, pLM, fStat, pF, beta: qr.beta };
}

/* ============================================================================
 * 1. LINEARITY TESTS — RAMSEY RESET & LACK OF FIT (PURE ERROR)
 * ========================================================================== */

/**
 * Computes Ramsey RESET specification test by augmenting the model with powers
 * of fitted values (yHat^2, ..., yHat^(1 + numPowers)).
 */
export function computeRamseyReset(model, numPowers = 2) {
  const n = model.n;
  const qReq = Math.max(1, Math.min(3, Math.round(numPowers || 2)));
  const yPred = model.diagnostics.yPred;
  const sqrtW = model.data.sqrtW;
  const XwBase = model.data.XwActive;
  const pBase = model.rank;
  const yw = model.data.y.map((yi, i) => yi * sqrtW[i]);

  if (n <= pBase + qReq + 1) {
    return { valid: false, reason: "Insufficient degrees of freedom for Ramsey RESET test." };
  }

  let zPred;
  if (model.includeIntercept) {
    const st = arrayStats(yPred);
    const sd = st.sd > 1e-12 ? st.sd : 1;
    zPred = yPred.map((v) => (v - st.mean) / sd);
  } else {
    let maxAbs = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(yPred[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs > 1e-12 ? maxAbs : 1;
    zPred = yPred.map((v) => v / scale);
  }

  const XwAug = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = XwBase[i].slice();
    const sw = sqrtW[i];
    const z = zPred[i];
    for (let pw = 2; pw <= qReq + 1; pw++) {
      row.push(Math.pow(z, pw) * sw);
    }
    XwAug[i] = row;
  }

  const qrAug = qrSolveRankRevealing(XwAug, yw);
  const pAug = qrAug.rank;
  const df1 = pAug - pBase;
  const df2 = n - pAug;

  if (df1 <= 0 || df2 <= 0) {
    return { valid: false, reason: "Fitted powers are collinear with existing predictors." };
  }

  let sseAug = 0;
  const kAug = XwAug[0].length;
  for (let i = 0; i < n; i++) {
    let pred = 0;
    for (let j = 0; j < kAug; j++) pred += XwAug[i][j] * qrAug.beta[j];
    const e = yw[i] - pred;
    sseAug += e * e;
  }

  const sseBase = model.summary.sse;
  const sseDiff = Math.max(0, sseBase - sseAug);
  const fStat = sseAug > 1e-15 ? (sseDiff / df1) / (sseAug / df2) : Infinity;
  const pF = Number.isFinite(fStat) ? fPValue(fStat, df1, df2) : 0;

  const lrStat = sseAug > 1e-15 && sseBase > 0 ? Math.max(0, n * Math.log(sseBase / sseAug)) : NaN;
  const pLR = Number.isFinite(lrStat) ? chiSquarePValue(lrStat, df1) : NaN;

  return {
    valid: true,
    powersRequested: qReq,
    powersUsed: df1,
    fStat,
    df1,
    df2,
    pF,
    lrStat,
    pLR
  };
}

/**
 * Computes Lack of Fit vs. Pure Error F-test (SPSS / Minitab / R parity).
 * Requires replicate observations with identical predictor combinations.
 */
export function computeLackOfFitTest(model) {
  const n = model.n;
  const y = model.data.y;
  const w = model.data.weights;
  const Xcols = model.data.Xcols;
  const m = Xcols.length;

  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const keyParts = new Array(m);
    for (let j = 0; j < m; j++) {
      // Round to 9 decimals to prevent spurious float key mismatches
      keyParts[j] = Number(Xcols[j][i]).toFixed(9);
    }
    const key = keyParts.join("|");
    let bucket = groups.get(key);
    if (!bucket) {
      bucket = [];
      groups.set(key, bucket);
    }
    bucket.push(i);
  }

  const distinctGroups = groups.size;
  const dfPe = n - distinctGroups;
  const dfLof = model.dfRes - dfPe;

  if (dfPe <= 0) {
    return {
      valid: false,
      reason: "No replicate observations with identical predictor values were found; Pure Error cannot be estimated."
    };
  }
  if (dfLof <= 0) {
    return {
      valid: false,
      reason: `Insufficient distinct predictor combinations (${distinctGroups}) relative to model parameters (${model.rank}) to test Lack of Fit.`
    };
  }

  let ssPe = 0;
  let replicatedGroups = 0;
  for (const indices of groups.values()) {
    if (indices.length > 1) {
      replicatedGroups++;
      let sumW = 0;
      let sumWY = 0;
      for (const idx of indices) {
        sumW += w[idx];
        sumWY += w[idx] * y[idx];
      }
      const meanG = sumWY / sumW;
      for (const idx of indices) {
        const d = y[idx] - meanG;
        ssPe += w[idx] * d * d;
      }
    }
  }

  const sse = model.summary.sse;
  const ssLof = Math.max(0, sse - ssPe);
  const msLof = ssLof / dfLof;
  const msPe = ssPe / dfPe;

  let fStat = NaN;
  let p = NaN;
  if (msPe > 1e-15) {
    fStat = msLof / msPe;
    p = fPValue(fStat, dfLof, dfPe);
  } else if (ssLof <= 1e-12) {
    fStat = 0;
    p = 1;
  } else {
    fStat = Infinity;
    p = 0;
  }

  return {
    valid: true,
    distinctGroups,
    replicatedGroups,
    ssLof,
    dfLof,
    msLof,
    ssPe,
    dfPe,
    msPe,
    sse,
    dfRes: model.dfRes,
    fStat,
    p
  };
}

/* ============================================================================
 * 2. NORMALITY OF RESIDUALS (SHAPIRO-WILK, KS-LILLIEFORS, JARQUE-BERA)
 * ========================================================================== */

function computeKSLilliefors(values) {
  const n = values.length;
  if (n < 5) return { valid: false, stat: NaN, df: n, p: NaN };

  const st = arrayStats(values);
  if (!Number.isFinite(st.sd) || st.sd <= 1e-15) {
    return { valid: false, stat: NaN, df: n, p: NaN };
  }

  const sorted = values.slice().sort((a, b) => a - b);
  let dPlus = 0;
  let dMinus = 0;
  for (let i = 0; i < n; i++) {
    const z = (sorted[i] - st.mean) / st.sd;
    const cdf = normalCDF(z);
    const dp = (i + 1) / n - cdf;
    const dm = cdf - i / n;
    if (dp > dPlus) dPlus = dp;
    if (dm > dMinus) dMinus = dm;
  }
  const D = Math.max(dPlus, dMinus);

  let Kd = D;
  let Nd = n;
  if (n > 100) {
    Kd = D * Math.pow(n / 100, 0.49);
    Nd = 100;
  }

  let pVal = Math.exp(
    -7.01256 * Kd * Kd * (Nd + 2.78019) +
    2.99587 * Kd * Math.sqrt(Nd + 2.78019) -
    0.122119 +
    0.974598 / Math.sqrt(Nd) +
    1.67997 / Nd
  );

  if (pVal > 0.1) {
    const kk = (Math.sqrt(n) - 0.01 + 0.85 / Math.sqrt(n)) * D;
    if (kk <= 0.302) {
      pVal = 1;
    } else if (kk <= 0.5) {
      pVal = 2.76773 - 19.828315 * kk + 80.709644 * kk * kk - 138.55152 * Math.pow(kk, 3) + 81.218052 * Math.pow(kk, 4);
    } else if (kk <= 0.9) {
      pVal = -4.901232 + 40.662806 * kk - 97.490286 * kk * kk + 94.029866 * Math.pow(kk, 3) - 32.355711 * Math.pow(kk, 4);
    } else if (kk <= 1.31) {
      pVal = 6.198765 - 19.558097 * kk + 23.186922 * kk * kk - 12.234627 * Math.pow(kk, 3) + 2.423045 * Math.pow(kk, 4);
    } else {
      pVal = 0;
    }
  }

  pVal = Math.max(0, Math.min(1, pVal));
  return { valid: true, stat: D, df: n, p: pVal };
}

function computeJarqueBera(values) {
  const n = values.length;
  if (n < 4) return { valid: false, stat: NaN, df: 2, p: NaN, skewness: NaN, kurtosis: NaN };

  const m = arrayMean(values);
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = values[i] - m;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;

  if (m2 <= 1e-15) {
    return { valid: false, stat: NaN, df: 2, p: NaN, skewness: NaN, kurtosis: NaN };
  }

  const skew = m3 / Math.pow(m2, 1.5);
  const kurt = m4 / (m2 * m2);
  const excessKurt = kurt - 3;
  const jb = (n / 6) * (skew * skew + 0.25 * excessKurt * excessKurt);
  const p = chiSquarePValue(jb, 2);

  return { valid: true, stat: jb, df: 2, p, skewness: skew, kurtosis: kurt, excessKurtosis: excessKurt };
}

export function computeNormalityDiagnostics(model) {
  const resid = model.isWLS ? model.diagnostics.weightedResiduals : model.diagnostics.residuals;
  const n = resid.length;

  let sw = { valid: false, stat: NaN, df: n, p: NaN };
  if (n >= 3 && n <= 5000) {
    try {
      const raw = shapiroWilkTest(resid);
      if (raw) {
        const wVal = raw.W ?? raw.w ?? raw.statistic ?? raw.stat;
        const pVal = raw.p ?? raw.pValue ?? raw.sig;
        if (Number.isFinite(wVal) && Number.isFinite(pVal)) {
          sw = { valid: true, stat: wVal, df: n, p: pVal };
        }
      }
    } catch (_) {
      sw = { valid: false, stat: NaN, df: n, p: NaN };
    }
  }

  const ks = computeKSLilliefors(resid);
  const jb = computeJarqueBera(resid);

  return { shapiroWilk: sw, ksLilliefors: ks, jarqueBera: jb };
}

/* ============================================================================
 * 3. HETEROSKEDASTICITY TESTS (BP KOENKER, MODIFIED BP, WHITE, GLEJSER + COEF)
 * ========================================================================== */

/**
 * Computes Breusch-Pagan (Koenker), Modified Breusch-Pagan (SPSS, when m > 1),
 * White Test (with optional cross-terms control), and Glejser Test (both simultaneous
 * LM/F and exact per-predictor t-test coefficients on |e| matching SPSS).
 *
 * @param {Object} model - Output from fitLinearModel()
 * @param {Object} [opts]
 * @param {"auto"|boolean} [opts.includeCrossTerms="auto"] - Control White cross-terms
 */
export function computeHeteroskedasticityTests(model, { includeCrossTerms = "auto" } = {}) {
  const n = model.n;
  const Xcols = model.data.Xcols;
  const m = Xcols.length;
  const resid = model.isWLS ? model.diagnostics.weightedResiduals : model.diagnostics.residuals;

  const u2 = resid.map((e) => e * e);
  const absU = resid.map((e) => Math.abs(e));

  const zCols = Xcols.map((col) => {
    const st = arrayStats(col);
    const sd = st.sd > 1e-12 ? st.sd : 1;
    return col.map((v) => (v - st.mean) / sd);
  });

  const XauxLinear = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Array(m + 1);
    row[0] = 1;
    for (let j = 0; j < m; j++) row[j + 1] = zCols[j][i];
    XauxLinear[i] = row;
  }

  // 1. Breusch-Pagan (Koenker studentized)
  const bp = runAuxRegression(u2, XauxLinear);

  // 2. Modified Breusch-Pagan (SPSS: u^2 on [1, yHat]) — distinct when m > 1
  let modBP = null;
  if (m > 1) {
    const yPred = model.diagnostics.yPred;
    const stP = arrayStats(yPred);
    const sdP = stP.sd > 1e-12 ? stP.sd : 1;
    const Xmod = new Array(n);
    for (let i = 0; i < n; i++) Xmod[i] = [1, (yPred[i] - stP.mean) / sdP];
    modBP = runAuxRegression(u2, Xmod);
  }

  // 3. White Test (respecting includeCrossTerms and df availability)
  const fullWhiteCols = 1 + 2 * m + (m * (m - 1)) / 2;
  let useCrossTerms = false;
  if (m > 1) {
    if (includeCrossTerms === true) {
      useCrossTerms = n > fullWhiteCols + 1;
    } else if (includeCrossTerms === "auto") {
      useCrossTerms = n > fullWhiteCols + 2;
    } else {
      useCrossTerms = false;
    }
  }

  const Xwhite = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = [1];
    for (let j = 0; j < m; j++) row.push(zCols[j][i]);
    for (let j = 0; j < m; j++) row.push(zCols[j][i] * zCols[j][i]);
    if (useCrossTerms) {
      for (let a = 0; a < m; a++) {
        for (let b = a + 1; b < m; b++) {
          row.push(zCols[a][i] * zCols[b][i]);
        }
      }
    }
    Xwhite[i] = row;
  }
  const white = runAuxRegression(u2, Xwhite);
  white.crossTermsIncluded = useCrossTerms;

  // 4. Glejser Test (Simultaneous LM/F + Exact SPSS per-predictor regression of |e| on X)
  const glejser = runAuxRegression(absU, XauxLinear);
  const glejserModel = fitLinearModel({
    y: absU,
    Xcols,
    xNames: model.xNames,
    yName: "|Residual|",
    weights: null,
    includeIntercept: true,
    seMethod: "OLS"
  });
  glejser.coefficients = glejserModel.coefficients.map((c) => ({
    term: c.term,
    isIntercept: c.isIntercept,
    aliased: c.aliased,
    b: c.b,
    se: c.se,
    beta: c.beta,
    t: c.t,
    p: c.p
  }));
  glejser.dfRes = glejserModel.dfRes;

  return {
    breuschPagan: bp,
    modifiedBreuschPagan: modBP,
    white,
    glejser
  };
}

/* ============================================================================
 * 4. COLLINEARITY DIAGNOSTICS — BELSLEY-KUH-WELSCH (EXACT SPSS PARITY)
 * ========================================================================== */

/**
 * Computes Belsley-Kuh-Welsch Collinearity Diagnostics (Eigenvalues, Condition Index,
 * and Variance Proportions) from unit-length column-scaled X'X (exact SPSS methodology).
 */
export function computeCollinearityDiagnostics(model) {
  const n = model.n;
  const p = model.rank;
  if (p < 2) {
    return {
      valid: false,
      reason: "Collinearity diagnostics require at least 2 model terms."
    };
  }

  const Xw = model.data.XwActive;
  const termNames = model.activeTermNames;

  // Scale each active column to unit Euclidean norm
  const colNorms = new Array(p);
  for (let j = 0; j < p; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += Xw[i][j] * Xw[i][j];
    colNorms[j] = Math.sqrt(s);
    if (colNorms[j] <= 1e-15) {
      return { valid: false, reason: "Zero-norm predictor column detected." };
    }
  }

  // Scaled cross-product matrix C = X_tilde' X_tilde (p x p, symmetric, diag = 1)
  const C = zeros(p, p);
  for (let a = 0; a < p; a++) {
    C[a][a] = 1;
    for (let b = a + 1; b < p; b++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += Xw[i][a] * Xw[i][b];
      const val = s / (colNorms[a] * colNorms[b]);
      C[a][b] = val;
      C[b][a] = val;
    }
  }

  const eig = jacobiEigen(C);
  const rawVals = eig?.eigenvalues ?? eig?.values;
  const rawVecs = eig?.eigenvectors ?? eig?.vectors;
  if (!Array.isArray(rawVals) || !Array.isArray(rawVecs)) {
    return { valid: false, reason: "Eigendecomposition failed for collinearity diagnostics." };
  }

  // Verify whether eigenvectors are stored column-wise V[row][k] or row-wise V[k][col]
  let colErr = 0;
  let rowErr = 0;
  const lam0 = rawVals[0];
  for (let i = 0; i < p; i++) {
    let sCol = 0;
    let sRow = 0;
    for (let j = 0; j < p; j++) {
      sCol += C[i][j] * rawVecs[j][0];
      sRow += C[i][j] * rawVecs[0][j];
    }
    colErr += Math.abs(sCol - lam0 * rawVecs[i][0]);
    rowErr += Math.abs(sRow - lam0 * rawVecs[0][i]);
  }
  const colWise = colErr <= rowErr;

  // Pair eigenvalues with eigenvectors and sort descending
  const pairs = [];
  for (let k = 0; k < p; k++) {
    const vec = new Array(p);
    for (let j = 0; j < p; j++) {
      vec[j] = colWise ? rawVecs[j][k] : rawVecs[k][j];
    }
    pairs.push({
      eigenvalue: Math.max(1e-15, rawVals[k]),
      vector: vec
    });
  }
  pairs.sort((a, b) => b.eigenvalue - a.eigenvalue);

  const maxEig = pairs[0].eigenvalue;

  // Variance decomposition proportions: phi_{j,k} = v_{j,k}^2 / lambda_k
  const phiTotal = new Array(p).fill(0);
  const phiMat = zeros(p, p); // [dim k][term j]
  for (let k = 0; k < p; k++) {
    const lam = pairs[k].eigenvalue;
    const vec = pairs[k].vector;
    for (let j = 0; j < p; j++) {
      const phi = (vec[j] * vec[j]) / lam;
      phiMat[k][j] = phi;
      phiTotal[j] += phi;
    }
  }

  const dimensions = [];
  for (let k = 0; k < p; k++) {
    const eigVal = pairs[k].eigenvalue;
    const condIndex = Math.sqrt(maxEig / eigVal);
    const proportions = {};
    for (let j = 0; j < p; j++) {
      proportions[termNames[j]] = phiTotal[j] > 0 ? phiMat[k][j] / phiTotal[j] : NaN;
    }
    dimensions.push({
      dimension: k + 1,
      eigenvalue: eigVal,
      conditionIndex: condIndex,
      proportions
    });
  }

  return {
    valid: true,
    termNames,
    maxConditionIndex: dimensions[p - 1].conditionIndex,
    dimensions
  };
}

/* ============================================================================
 * 5. AUTOCORRELATION TESTS (DURBIN-WATSON + BETA P-VALUE, BREUSCH-GODFREY LM)
 * ========================================================================== */

export function computeAutocorrelationTests(model, bgLags = 2) {
  const n = model.n;
  const p = model.rank;
  const dfRes = model.dfRes;
  const ew = model.diagnostics.weightedResiduals;
  const Xw = model.data.XwActive;
  const XtXInv = model.XtXInvActive;

  let sumE2 = 0;
  let sumDiff2 = 0;
  let sumLagProd = 0;
  for (let i = 0; i < n; i++) sumE2 += ew[i] * ew[i];
  for (let i = 1; i < n; i++) {
    const diff = ew[i] - ew[i - 1];
    sumDiff2 += diff * diff;
    sumLagProd += ew[i] * ew[i - 1];
  }

  const dw = sumE2 > 1e-15 ? sumDiff2 / sumE2 : NaN;
  const r1 = sumE2 > 1e-15 ? sumLagProd / sumE2 : NaN;

  let dwPValueTwoTailed = NaN;
  let dwPValuePos = NaN;
  let dwPValueNeg = NaN;
  let dwMean = NaN;

  if (Number.isFinite(dw) && dfRes > 2 && n >= 4) {
    const XtAX = zeros(p, p);
    for (let i = 1; i < n; i++) {
      for (let a = 0; a < p; a++) {
        const da = Xw[i][a] - Xw[i - 1][a];
        for (let b = a; b < p; b++) {
          const db = Xw[i][b] - Xw[i - 1][b];
          XtAX[a][b] += da * db;
        }
      }
    }
    for (let a = 0; a < p; a++) {
      for (let b = 0; b < a; b++) XtAX[a][b] = XtAX[b][a];
    }

    const AX = new Array(n);
    for (let i = 0; i < n; i++) {
      const row = new Array(p);
      for (let j = 0; j < p; j++) {
        if (i === 0) {
          row[j] = Xw[0][j] - Xw[1][j];
        } else if (i === n - 1) {
          row[j] = Xw[n - 1][j] - Xw[n - 2][j];
        } else {
          row[j] = 2 * Xw[i][j] - Xw[i - 1][j] - Xw[i + 1][j];
        }
      }
      AX[i] = row;
    }

    const XtA2X = zeros(p, p);
    for (let i = 0; i < n; i++) {
      const row = AX[i];
      for (let a = 0; a < p; a++) {
        for (let b = a; b < p; b++) {
          XtA2X[a][b] += row[a] * row[b];
        }
      }
    }
    for (let a = 0; a < p; a++) {
      for (let b = 0; b < a; b++) XtA2X[a][b] = XtA2X[b][a];
    }

    const B1 = matMul(XtXInv, XtAX);
    const B1Sq = matMul(B1, B1);
    const B2 = matMul(XtXInv, XtA2X);

    const P = 2 * (n - 1) - trace(B1);
    const Q = 2 * (3 * n - 4) - 2 * trace(B2) + trace(B1Sq);

    const meanD = P / dfRes;
    const varD = (2 * (dfRes * Q - P * P)) / (dfRes * dfRes * (dfRes + 2));
    dwMean = meanD;

    if (meanD > 0 && meanD < 4 && varD > 1e-15) {
      const ab = (meanD * (4 - meanD)) / varD - 1;
      const a = ab * (meanD / 4);
      const b = ab * (1 - meanD / 4);
      if (a > 0 && b > 0) {
        const xBeta = Math.max(0, Math.min(1, dw / 4));
        dwPValuePos = regularizedIncompleteBeta(xBeta, a, b);
        dwPValueNeg = 1 - dwPValuePos;
        dwPValueTwoTailed = Math.min(1, 2 * Math.min(dwPValuePos, dwPValueNeg));
      }
    }
  }

  const maxAllowedLags = Math.max(1, n - p - 2);
  const q = Math.max(1, Math.min(maxAllowedLags, Math.round(bgLags || 2)));

  let bg = { valid: false, lags: q, lm: NaN, dfLM: q, pLM: NaN, fStat: NaN, df1: q, df2: NaN, pF: NaN };

  if (n > p + q + 1 && sumE2 > 1e-15) {
    const Xbg = new Array(n);
    for (let i = 0; i < n; i++) {
      const row = Xw[i].slice();
      for (let l = 1; l <= q; l++) {
        row.push(i - l >= 0 ? ew[i - l] : 0);
      }
      Xbg[i] = row;
    }

    const qrBg = qrSolveRankRevealing(Xbg, ew);
    const kBg = Xbg[0].length;
    let sseBg = 0;
    for (let i = 0; i < n; i++) {
      let pred = 0;
      for (let j = 0; j < kBg; j++) pred += Xbg[i][j] * qrBg.beta[j];
      const err = ew[i] - pred;
      sseBg += err * err;
    }

    const r2Bg = Math.max(0, Math.min(1, 1 - sseBg / sumE2));
    const df1 = Math.max(1, qrBg.rank - p);
    const df2 = n - qrBg.rank;
    const lm = n * r2Bg;
    const pLM = chiSquarePValue(lm, df1);
    const fStat = df2 > 0 && sseBg > 1e-15
      ? (Math.max(0, sumE2 - sseBg) / df1) / (sseBg / df2)
      : (df2 > 0 ? Infinity : NaN);
    const pF = Number.isFinite(fStat) ? fPValue(fStat, df1, df2) : (fStat === Infinity ? 0 : NaN);

    bg = { valid: true, lags: q, lm, dfLM: df1, pLM, fStat, df1, df2, pF };
  }

  return {
    durbinWatson: {
      stat: dw,
      r1,
      expectedMean: dwMean,
      pTwoTailed: dwPValueTwoTailed,
      pPositive: dwPValuePos,
      pNegative: dwPValueNeg
    },
    breuschGodfrey: bg
  };
}

/* ============================================================================
 * 6. PARAMETER STABILITY — CUSUM & CUSUM OF SQUARES (BROWN-DURBIN-EVANS 1975)
 * ========================================================================== */

function pykeOneSidedTailInt(c, nInt) {
  if (c <= 0) return 1 - 1 / (nInt + 1);
  if (c >= nInt / (nInt + 1)) return 0;

  if (nInt > 800) {
    const z = Math.sqrt(nInt + 1) * c + 0.4 / Math.sqrt(nInt + 1);
    return Math.min(1, Math.exp(-2 * z * z));
  }

  const startJ = Math.floor((nInt + 1) * c) + 1;
  const logFactor = Math.log(c + 1 / (nInt + 1));
  const logNFact = logGamma(nInt + 1);
  let prob = 0;

  for (let j = startJ; j <= nInt; j++) {
    const aj = j / (nInt + 1) - c;
    const bj = 1 - aj;
    if (aj <= 0 || bj <= 0) continue;
    const logBinom = logNFact - logGamma(j + 1) - logGamma(nInt - j + 1);
    const logTerm = logFactor + logBinom + j * Math.log(aj) + (nInt - j - 1) * Math.log(bj);
    prob += Math.exp(logTerm);
  }
  return Math.max(0, Math.min(1, prob));
}

function pykeOneSidedTail(c, nPrime) {
  if (nPrime < 1) return pykeOneSidedTailInt(c, 1);
  const lo = Math.floor(nPrime);
  const hi = Math.ceil(nPrime);
  if (lo === hi) return pykeOneSidedTailInt(c, lo);
  const frac = nPrime - lo;
  return (1 - frac) * pykeOneSidedTailInt(c, lo) + frac * pykeOneSidedTailInt(c, hi);
}

function solveCusumSqCrit(nPrime, alphaTwoSided = 0.05) {
  const target = alphaTwoSided / 2;
  let lo = 0;
  let hi = 1;
  for (let iter = 0; iter < 60; iter++) {
    const mid = 0.5 * (lo + hi);
    if (pykeOneSidedTail(mid, nPrime) > target) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

function cusumPValue(a) {
  if (!Number.isFinite(a) || a <= 0) return 1;
  const pOneSide = (1 - normalCDF(3 * a)) + Math.exp(-4 * a * a) * normalCDF(a);
  return Math.max(0, Math.min(1, 2 * pOneSide));
}

export function computeCusumTests(model, usedIndices = null) {
  const n = model.n;
  const p = model.rank;
  const Xw = model.data.XwActive;
  const sqrtW = model.data.sqrtW;
  const yw = model.data.y.map((yi, i) => yi * sqrtW[i]);

  if (n < p + 4) {
    return {
      valid: false,
      reason: `At least ${p + 4} valid observations are required for recursive CUSUM / CUSUMSQ tests (found ${n}).`
    };
  }

  let r0 = -1;
  let P = null;
  let beta = null;
  const maxR0 = n - 4;

  for (let cand = p; cand <= maxR0; cand++) {
    const XtX = zeros(p, p);
    const XtY = new Array(p).fill(0);
    for (let i = 0; i < cand; i++) {
      const xi = Xw[i];
      const yi = yw[i];
      for (let a = 0; a < p; a++) {
        XtY[a] += xi[a] * yi;
        for (let b = a; b < p; b++) XtX[a][b] += xi[a] * xi[b];
      }
    }
    for (let a = 0; a < p; a++) {
      for (let b = 0; b < a; b++) XtX[a][b] = XtX[b][a];
    }

    const inv = invertMatrix(XtX);
    if (!inv) continue;

    const check = matMul(inv, XtX);
    let maxErr = 0;
    let allFinite = true;
    for (let a = 0; a < p; a++) {
      for (let b = 0; b < p; b++) {
        const val = check[a][b];
        if (!Number.isFinite(val)) {
          allFinite = false;
          break;
        }
        const err = Math.abs(val - (a === b ? 1 : 0));
        if (err > maxErr) maxErr = err;
      }
      if (!allFinite) break;
    }

    if (allFinite && maxErr < 1e-5) {
      r0 = cand;
      P = inv;
      beta = new Array(p).fill(0);
      for (let a = 0; a < p; a++) {
        for (let b = 0; b < p; b++) beta[a] += P[a][b] * XtY[b];
      }
      break;
    }
  }

  if (r0 === -1 || !P || !beta) {
    return {
      valid: false,
      reason: "Unable to form a full-rank initial subsample for recursive estimation."
    };
  }

  const m = n - r0;
  const recRes = new Array(m);
  const obsNumbers = new Array(m);
  let sumW2 = 0;

  for (let idx = 0; idx < m; idx++) {
    const t = r0 + idx;
    const xt = Xw[t];
    const yt = yw[t];

    const Px = new Array(p).fill(0);
    let xPx = 0;
    let pred = 0;
    for (let a = 0; a < p; a++) {
      pred += xt[a] * beta[a];
      let s = 0;
      for (let b = 0; b < p; b++) s += P[a][b] * xt[b];
      Px[a] = s;
      xPx += xt[a] * s;
    }

    const ft = Math.max(1e-12, 1 + xPx);
    const vt = yt - pred;
    const wt = vt / Math.sqrt(ft);
    recRes[idx] = wt;
    sumW2 += wt * wt;
    obsNumbers[idx] = Array.isArray(usedIndices) && usedIndices[t] !== undefined
      ? usedIndices[t] + 1
      : t + 1;

    for (let a = 0; a < p; a++) beta[a] += (Px[a] / ft) * vt;
    for (let a = 0; a < p; a++) {
      for (let b = a; b < p; b++) {
        const updated = P[a][b] - (Px[a] * Px[b]) / ft;
        P[a][b] = updated;
        P[b][a] = updated;
      }
    }
  }

  if (sumW2 <= 1e-15) {
    return { valid: false, reason: "Recursive residuals have zero variance (perfect fit)." };
  }

  const sHat = Math.sqrt(sumW2 / m);
  const a05 = 0.948;
  const sqrtM = Math.sqrt(m);

  const cusumPath = new Array(m);
  const cusumUpper = new Array(m);
  const cusumLower = new Array(m);
  let cumW = 0;
  let maxAbsCusum = 0;
  let maxNormA = 0;
  let cusumBreachCount = 0;

  for (let j = 0; j < m; j++) {
    cumW += recRes[j];
    const wStat = cumW / sHat;
    const step = j + 1;
    const bound = a05 * sqrtM * (1 + (2 * step) / m);
    cusumPath[j] = wStat;
    cusumUpper[j] = bound;
    cusumLower[j] = -bound;

    const absW = Math.abs(wStat);
    if (absW > maxAbsCusum) maxAbsCusum = absW;

    const impliedA = absW / (sqrtM * (1 + (2 * step) / m));
    if (impliedA > maxNormA) maxNormA = impliedA;
    if (absW > bound) cusumBreachCount++;
  }

  const cusumP = cusumPValue(maxNormA);

  const nPrime = 0.5 * m - 1;
  const c05 = solveCusumSqCrit(nPrime, 0.05);

  const cusumSqPath = new Array(m);
  const cusumSqMean = new Array(m);
  const cusumSqUpper = new Array(m);
  const cusumSqLower = new Array(m);

  let cumW2 = 0;
  let maxDevSq = 0;
  let cusumSqBreachCount = 0;

  for (let j = 0; j < m; j++) {
    cumW2 += recRes[j] * recRes[j];
    const sVal = cumW2 / sumW2;
    const expected = (j + 1) / m;
    const upper = expected + c05;
    const lower = expected - c05;

    cusumSqPath[j] = sVal;
    cusumSqMean[j] = expected;
    cusumSqUpper[j] = upper;
    cusumSqLower[j] = lower;

    const dev = Math.abs(sVal - expected);
    if (dev > maxDevSq) maxDevSq = dev;
    if (dev > c05) cusumSqBreachCount++;
  }

  const cusumSqP = Math.max(0, Math.min(1, 2 * pykeOneSidedTail(maxDevSq, nPrime)));

  return {
    valid: true,
    initialSampleSize: r0,
    numRecursive: m,
    obsNumbers,
    recursiveResiduals: recRes,
    cusum: {
      path: cusumPath,
      upper: cusumUpper,
      lower: cusumLower,
      maxAbsStat: maxAbsCusum,
      normalizedMaxA: maxNormA,
      critA05: a05,
      pValue: cusumP,
      breachCount: cusumBreachCount,
      withinBounds5Pct: cusumBreachCount === 0
    },
    cusumSq: {
      path: cusumSqPath,
      mean: cusumSqMean,
      upper: cusumSqUpper,
      lower: cusumSqLower,
      maxDeviation: maxDevSq,
      critC05: c05,
      pValue: cusumSqP,
      breachCount: cusumSqBreachCount,
      withinBounds5Pct: cusumSqBreachCount === 0
    }
  };
}

/* ============================================================================
 * 7. RESIDUALS STATISTICS SUMMARY & CASEWISE DIAGNOSTICS (EXACT SPSS PARITY)
 * ========================================================================== */

export function computeResidualsSummaryAndCasewise(model, {
  usedIndices = null,
  outlierThreshold = 3.0
} = {}) {
  const n = model.n;
  const p = model.rank;
  const numPreds = Math.max(1, model.dfReg);
  const d = model.diagnostics;
  const y = model.data.y;
  const cutoff = Number.isFinite(outlierThreshold) && outlierThreshold > 0 ? outlierThreshold : 3.0;
  const emptyWlsRow = { min: null, max: null, mean: null, sd: null, n: 0 };

  const summaryRows = [
    { metric: "Predicted Value", ...arrayStats(d.yPred) },
    { metric: "Std. Predicted Value (ZPRED)", ...(model.isWLS ? emptyWlsRow : arrayStats(d.zPred)) },
    { metric: "Standard Error of Predicted Value", ...arrayStats(d.sePred) },
    { metric: "Adjusted Predicted Value", ...arrayStats(d.adjPred) },
    { metric: "Residual", ...arrayStats(d.residuals) },
    { metric: "Std. Residual (ZRESID)", ...(model.isWLS ? emptyWlsRow : arrayStats(d.zResid)) },
    { metric: "Stud. Residual (SRESID)", ...arrayStats(d.sResid) },
    { metric: "Deleted Residual", ...arrayStats(d.deletedResid) },
    { metric: "Stud. Deleted Residual (SDRESID)", ...arrayStats(d.sdResid) },
    { metric: "Mahalanobis Distance", ...arrayStats(d.mahalanobis) },
    { metric: "Cook's Distance", ...arrayStats(d.cooksD) },
    { metric: "Centered Leverage Value", ...arrayStats(d.centeredLeverage) },
    { metric: "DFFITS", ...arrayStats(d.dffits) }
  ];

  const leverageCutoff = (2 * p) / n;
  const cooksCutoff = 4 / n;
  const mahalanobisCutoff = chiSquareQuantile(0.999, numPreds);

  const flaggedCases = [];
  let highLeverageCount = 0;
  let highCooksCount = 0;
  let highMahalanobisCount = 0;
  let maxCooksD = 0;
  let maxLeverage = 0;
  let maxMahalanobis = 0;

  for (let i = 0; i < n; i++) {
    const lev = d.centeredLeverage[i];
    const rawLev = d.leverage[i];
    const cd = d.cooksD[i];
    const md = d.mahalanobis[i];
    if (lev > maxLeverage) maxLeverage = lev;
    if (cd > maxCooksD) maxCooksD = cd;
    if (md > maxMahalanobis) maxMahalanobis = md;
    if (rawLev > leverageCutoff) highLeverageCount++;
    if (cd > cooksCutoff) highCooksCount++;
    if (Number.isFinite(mahalanobisCutoff) && md > mahalanobisCutoff) highMahalanobisCount++;

    const residFlagVal = model.isWLS ? d.sResid[i] : d.zResid[i];
    if (Math.abs(residFlagVal) > cutoff) {
      flaggedCases.push({
        caseNumber: Array.isArray(usedIndices) && usedIndices[i] !== undefined
          ? usedIndices[i] + 1
          : i + 1,
        observed: y[i],
        predicted: d.yPred[i],
        residual: d.residuals[i],
        zResid: model.isWLS ? d.sResid[i] : d.zResid[i],
        sResid: d.sResid[i],
        sdResid: d.sdResid[i],
        mahalanobis: md,
        leverage: lev,
        cooksD: cd,
        dffits: d.dffits[i]
      });
    }
  }

  return {
    summaryRows,
    casewise: {
      threshold: cutoff,
      flaggedCases,
      outlierCount: flaggedCases.length,
      leverageCutoff,
      highLeverageCount,
      maxLeverage,
      cooksCutoff,
      highCooksCount,
      maxCooksD,
      mahalanobisCutoff,
      highMahalanobisCount,
      maxMahalanobis
    }
  };
}
