/**
 * js/modules/regression/probitTobitDiagnostics.js
 * -----------------------------------------------------------------------------
 * Diagnostics & Publication-Quality SVG Plots for Probit, Bioassay & Tobit:
 *  - Tobit Conditional Moment LM Tests (Normality: Skewness/Kurtosis/Joint, Homoskedasticity)
 *  - Tobit vs. OLS Attenuation Bias Comparison & Prediction Accuracy (RMSE, MAE, Casewise)
 *  - Binary Probit/Logit Pregibon Link Specification Test (STATA linktest)
 *  - Binary Probit Heteroskedasticity & Normality LM Tests (Chesher-Irish / Bera-Jarque-Lee)
 *  - Binary Extended Classification, Calibration (Brier, Log-Loss, Count R2, Kappa),
 *    Tie-Safe Hosmer-Lemeshow GoF, Covariate Pattern GoF, DeLong ROC AUC, Casewise Outliers
 *  - 6 Vector SVG Generators (Dose-Response, Tobit Obs vs Pred, Generalized Residuals,
 *    ROC Curve, Sigmoid Probability Curve, and Coefficient Forest Plot)
 *
 * Strictly Vanilla JS ES6+ Module (no DOM access; js-worker compatible).
 */

import {
  zeros,
  cloneMatrix,
  dot,
  solveLinear
} from "../../core/math/linalg.js";

import {
  normalCDF,
  normalQuantile,
  chiSquarePValue,
  studentTPValueTwoTailed
} from "../../core/math/distributions.js";

import {
  invMillsStats,
  upperInvMillsStats,
  truncatedNormalMoments,
  predictTobitQuantities,
  fitBinaryModel,
  computeUnifiedVce
} from "./tobitCore.js";

/* ============================================================================
 * 1. SHARED OPG CONDITIONAL MOMENT LM TEST ENGINE
 * ============================================================================ */

/**
 * Computes Outer-Product-of-Gradients (OPG) Conditional Moment LM statistic:
 *   LM = (sum w_i g_i)' * (sum w_i g_i g_i')^{-1} * (sum w_i g_i)
 * where g_i = [scores_i, moments_i].
 * Uses weighted 2-pass MGS QR orthogonalization to protect against collinearity
 * and determine exact effective degrees of freedom.
 */
function computeOpgLmTest(scores, moments, weights) {
  const n = scores.length;
  if (n === 0 || moments.length === 0 || moments[0].length === 0) {
    return { stat: NaN, df: 0, p: NaN };
  }
  const pS = scores[0].length;
  const qM = moments[0].length;

  // Build weighted columns for S (first) and M (second)
  const sqrtW = weights.map((w) => Math.sqrt(Math.max(0, w)));
  const yTarget = sqrtW; // regress sqrt(w_i) on sqrt(w_i)*[S_i, M_i]

  const colsS = Array.from({ length: pS }, (_, j) => {
    const col = new Array(n);
    for (let i = 0; i < n; i++) col[i] = sqrtW[i] * scores[i][j];
    return col;
  });

  const colsM = Array.from({ length: qM }, (_, j) => {
    const col = new Array(n);
    for (let i = 0; i < n; i++) col[i] = sqrtW[i] * moments[i][j];
    return col;
  });

  // Orthonormalize S first, then M against [S, M_prev]
  const tol = 1e-10;
  const basis = [];
  let dfEffective = 0;

  const addToBasis = (vec, isMoment) => {
    const v = [...vec];
    let origSq = 0;
    for (let i = 0; i < n; i++) origSq += v[i] * v[i];
    const origNorm = Math.sqrt(origSq);
    if (origNorm < tol) return;

    for (let pass = 0; pass < 2; pass++) {
      for (const q of basis) {
        let proj = 0;
        for (let i = 0; i < n; i++) proj += v[i] * q[i];
        for (let i = 0; i < n; i++) v[i] -= proj * q[i];
      }
    }
    let remSq = 0;
    for (let i = 0; i < n; i++) remSq += v[i] * v[i];
    const remNorm = Math.sqrt(remSq);
    if (remNorm > tol * origNorm) {
      basis.push(v.map((val) => val / remNorm));
      if (isMoment) dfEffective++;
    }
  };

  for (const col of colsS) addToBasis(col, false);
  for (const col of colsM) addToBasis(col, true);

  if (dfEffective === 0) {
    return { stat: 0, df: 0, p: NaN };
  }

  // Projection norm squared of yTarget onto span(basis) = sum (q' * yTarget)^2
  let lmStat = 0;
  for (const q of basis) {
    let proj = 0;
    for (let i = 0; i < n; i++) proj += q[i] * yTarget[i];
    lmStat += proj * proj;
  }

  const stat = Math.max(0, lmStat);
  const p = chiSquarePValue(stat, dfEffective);
  return { stat, df: dfEffective, p };
}

/* ============================================================================
 * 2. TOBIT / TRUNCATED DIAGNOSTICS
 * ============================================================================ */

/**
 * Computes Generalized Residuals of orders 1..4 for Censored Tobit
 * and runs Chesher-Irish / Pagan-Vella (STATA tobcm) Conditional Moment LM tests:
 *  - Skewness (df = 1)
 *  - Kurtosis (df = 1)
 *  - Joint Normality (df = 2)
 *  - Homoskedasticity (df = # non-intercept regressors)
 */
export function computeTobitConditionalMomentTests(fitResult, design) {
  const n = design.n;
  const X = design.X;
  const y = design.yNum;
  const weights = design.weights;
  const beta = fitResult.beta;
  const sigma = fitResult.sigma;
  const L = fitResult.lowerLimit;
  const U = fitResult.upperLimit;
  const status = fitResult.censoring.status;

  const g1 = new Array(n);
  const g2 = new Array(n);
  const g3 = new Array(n);
  const g4 = new Array(n);

  for (let i = 0; i < n; i++) {
    const mu = dot(X[i], beta);
    const st = status[i];

    if (st === 0) {
      const e = (y[i] - mu) / sigma;
      const e2 = e * e;
      g1[i] = e;
      g2[i] = e2 - 1;
      g3[i] = e2 * e;
      g4[i] = e2 * e2 - 3;
    } else if (st === -1) {
      const zL = (L - mu) / sigma;
      const mom = truncatedNormalMoments(-Infinity, zL);
      g1[i] = mom.m1;
      g2[i] = mom.m2 - 1;
      g3[i] = mom.m3;
      g4[i] = mom.m4 - 3;
    } else {
      const zU = (U - mu) / sigma;
      const mom = truncatedNormalMoments(zU, Infinity);
      g1[i] = mom.m1;
      g2[i] = mom.m2 - 1;
      g3[i] = mom.m3;
      g4[i] = mom.m4 - 3;
    }
  }

  // Normality CM Tests (Skewness, Kurtosis, Joint)
  const mSkew = g3.map((v) => [v]);
  const mKurt = g4.map((v) => [v]);
  const mNorm = g3.map((v, i) => [v, g4[i]]);

  const skewTest = computeOpgLmTest(fitResult.scores, mSkew, weights);
  const kurtTest = computeOpgLmTest(fitResult.scores, mKurt, weights);
  const normTest = computeOpgLmTest(fitResult.scores, mNorm, weights);

  // Homoskedasticity CM Test: M_i = z_i * g2_i for all non-intercept regressors z_i
  const slopeIndices = [];
  design.colMeta.forEach((cm, idx) => {
    if (!cm.isIntercept) slopeIndices.push(idx);
  });

  let heteroTest = { stat: NaN, df: 0, p: NaN };
  if (slopeIndices.length > 0) {
    const mHet = Array.from({ length: n }, (_, i) =>
      slopeIndices.map((j) => X[i][j] * g2[i])
    );
    heteroTest = computeOpgLmTest(fitResult.scores, mHet, weights);
  }

  return {
    generalizedResiduals: g1,
    g2,
    tests: [
      {
        test: "Normality — Skewness (CM LM)",
        stat: skewTest.stat,
        df: skewTest.df,
        p: skewTest.p,
        h0: "E[Z³ | Y, X] = 0"
      },
      {
        test: "Normality — Kurtosis (CM LM)",
        stat: kurtTest.stat,
        df: kurtTest.df,
        p: kurtTest.p,
        h0: "E[Z⁴ - 3 | Y, X] = 0"
      },
      {
        test: "Normality — Joint (Chesher-Irish / tobcm)",
        stat: normTest.stat,
        df: normTest.df,
        p: normTest.p,
        h0: "Latent error is Normally distributed"
      },
      {
        test: "Homoskedasticity (Pagan-Vella CM LM)",
        stat: heteroTest.stat,
        df: heteroTest.df,
        p: heteroTest.p,
        h0: "Constant error variance σ² across X"
      }
    ]
  };
}

/**
 * Computes Tobit / Truncated predictions, RMSE, MAE, Bias, and Casewise Generalized Residual Outliers.
 */
export function computeTobitPredictionsAndOutliers(fitResult, design, threshold = 2.5) {
  const n = design.n;
  const X = design.X;
  const y = design.yNum;
  const weights = design.weights;
  const beta = fitResult.beta;
  const sigma = fitResult.sigma;
  const L = fitResult.lowerLimit;
  const U = fitResult.upperLimit;
  const status = fitResult.censoring.status;

  const rows = new Array(n);
  let wAll = 0;
  let sseAll = 0;
  let saeAll = 0;
  let biasAll = 0;

  let wUnc = 0;
  let sseUnc = 0;
  let saeUnc = 0;

  const outliers = [];

  for (let i = 0; i < n; i++) {
    const mu = dot(X[i], beta);
    const q = predictTobitQuantities(mu, sigma, L, U, fitResult.modelKind);
    const st = status[i];
    const wi = weights[i];

    // Generalized residual (Order 1)
    let gResid;
    if (fitResult.modelKind === "truncated") {
      const zL = Number.isFinite(L) ? (L - mu) / sigma : -Infinity;
      const zU = Number.isFinite(U) ? (U - mu) / sigma : Infinity;
      const mom = truncatedNormalMoments(zL, zU);
      gResid = ((y[i] - mu) / sigma - mom.m1) / Math.sqrt(Math.max(1e-12, mom.variance));
    } else if (st === 0) {
      gResid = (y[i] - mu) / sigma;
    } else if (st === -1) {
      gResid = -invMillsStats((L - mu) / sigma).lambda;
    } else {
      gResid = upperInvMillsStats((U - mu) / sigma).lambdaU;
    }

    const errObs = y[i] - q.eObserved;
    wAll += wi;
    sseAll += wi * errObs * errObs;
    saeAll += wi * Math.abs(errObs);
    biasAll += wi * errObs;

    if (st === 0) {
      const errCond = y[i] - q.eConditional;
      wUnc += wi;
      sseUnc += wi * errCond * errCond;
      saeUnc += wi * Math.abs(errCond);
    }

    const rec = {
      caseNum: design.validIndices[i] + 1,
      yObs: y[i],
      muLatent: q.eLatent,
      eObserved: q.eObserved,
      eConditional: q.eConditional,
      pUncensored: q.pUncensored,
      errObs,
      gResid,
      status: st,
      statusLabel: st === -1 ? "Left-censored" : st === 1 ? "Right-censored" : "Uncensored"
    };
    rows[i] = rec;

    if (Math.abs(gResid) >= threshold) {
      outliers.push(rec);
    }
  }

  outliers.sort((a, b) => Math.abs(b.gResid) - Math.abs(a.gResid));

  return {
    rows,
    summary: {
      rmseAll: Math.sqrt(sseAll / Math.max(1e-12, wAll)),
      maeAll: saeAll / Math.max(1e-12, wAll),
      meanBiasAll: biasAll / Math.max(1e-12, wAll),
      rmseUncensored: wUnc > 0 ? Math.sqrt(sseUnc / wUnc) : null,
      maeUncensored: wUnc > 0 ? saeUnc / wUnc : null,
      nOutliers: outliers.length,
      threshold
    },
    outliers: outliers.slice(0, 50)
  };
}

/**
 * Builds Tobit vs. OLS Attenuation Bias Benchmark table.
 */
export function buildOlsComparisonRows(fitResult, design, vceInfo) {
  const ols = fitResult.olsBenchmark;
  if (!ols) return [];

  const rows = [];
  for (let j = 0; j < design.p; j++) {
    const bTobit = fitResult.beta[j];
    const seTobit = Math.sqrt(Math.max(0, vceInfo.vce[j][j]));
    const bOls = ols.beta[j];
    const seOls = ols.se[j];
    const tOls = seOls > 0 ? bOls / seOls : NaN;
    const pOls = Number.isFinite(tOls) ? studentTPValueTwoTailed(tOls, ols.dfResid) : NaN;
    const ratio = Math.abs(bTobit) > 1e-10 ? bOls / bTobit : null;

    rows.push({
      parameter: design.colMeta[j].colName,
      bTobit,
      seTobit,
      bOls,
      seOls,
      pOls,
      attenuationRatio: ratio
    });
  }

  rows.push({
    parameter: "Residual Scale (Sigma)",
    bTobit: fitResult.sigma,
    seTobit: fitResult.sigma * Math.sqrt(Math.max(0, vceInfo.vce[design.p][design.p])),
    bOls: ols.sigmaOLS,
    seOls: null,
    pOls: null,
    attenuationRatio: fitResult.sigma > 1e-10 ? ols.sigmaOLS / fitResult.sigma : null
  });

  return rows;
}

/* ============================================================================
 * 3. BINARY PROBIT / LOGIT DIAGNOSTICS
 * ============================================================================ */

/**
 * Pregibon Link Specification Test (STATA linktest):
 * Regresses Y on linear predictor _hat and squared linear predictor _hatsq.
 */
export function computePregibonLinktest(fitResult, design, vceOptions = {}) {
  const n = design.n;
  const Xlink = Array.from({ length: n }, (_, i) => {
    const h = fitResult.etas[i];
    return [1, h, h * h];
  });

  try {
    const linkFit = fitBinaryModel(Xlink, design.y01, design.weights, {
      link: fitResult.link,
      maxIter: 50,
      tol: 1e-9
    });
    const vceRes = computeUnifiedVce(linkFit, {
      vceType: vceOptions.vceType || "oim",
      weights: design.weights,
      weightVar: design.weightVar,
      weightType: design.weightType,
      clusters: design.clusters
    });

    const labels = ["(Intercept)", "_hat (Linear Predictor)", "_hatsq (Squared Predictor)"];
    const rows = [1, 2, 0].map((idx) => {
      const est = linkFit.beta[idx];
      const se = Math.sqrt(Math.max(0, vceRes.vce[idx][idx]));
      const z = se > 0 ? est / se : NaN;
      const p = Number.isFinite(z) ? chiSquarePValue(z * z, 1) : NaN;
      return { term: labels[idx], estimate: est, se, z, p };
    });

    return { available: true, converged: linkFit.converged, rows };
  } catch (err) {
    return { available: false, reason: err.message, rows: [] };
  }
}

/**
 * Binary Probit Heteroskedasticity & Normality LM Tests (Chesher-Irish 1987 / Bera-Jarque-Lee 1984).
 * Uses exact generalized residual g1_i = lambda(eta_i) for y=1 and -lambda_U(eta_i) for y=0.
 */
export function computeProbitLmTests(fitResult, design) {
  const n = design.n;
  const X = design.X;
  const y01 = design.y01;
  const weights = design.weights;
  const etas = fitResult.etas;

  const g1 = new Array(n);
  for (let i = 0; i < n; i++) {
    g1[i] = y01[i] === 1
      ? invMillsStats(etas[i]).lambda
      : -upperInvMillsStats(etas[i]).lambdaU;
  }

  // Skewness: g1 * (eta^2 - 1); Kurtosis: -g1 * (eta^3 - 3*eta)
  const mSkew = Array.from({ length: n }, (_, i) => [g1[i] * (etas[i] * etas[i] - 1)]);
  const mKurt = Array.from({ length: n }, (_, i) => [-g1[i] * (Math.pow(etas[i], 3) - 3 * etas[i])]);
  const mNorm = Array.from({ length: n }, (_, i) => [
    g1[i] * (etas[i] * etas[i] - 1),
    -g1[i] * (Math.pow(etas[i], 3) - 3 * etas[i])
  ]);

  const skewTest = computeOpgLmTest(fitResult.scores, mSkew, weights);
  const kurtTest = computeOpgLmTest(fitResult.scores, mKurt, weights);
  const normTest = computeOpgLmTest(fitResult.scores, mNorm, weights);

  // Heteroskedasticity: -eta * g1 * z_i for non-intercept regressors
  const slopeIdx = [];
  design.colMeta.forEach((cm, idx) => {
    if (!cm.isIntercept) slopeIdx.push(idx);
  });

  let heteroTest = { stat: NaN, df: 0, p: NaN };
  if (slopeIdx.length > 0) {
    const mHet = Array.from({ length: n }, (_, i) =>
      slopeIdx.map((j) => -etas[i] * g1[i] * X[i][j])
    );
    heteroTest = computeOpgLmTest(fitResult.scores, mHet, weights);
  }

  return {
    tests: [
      {
        test: "Latent Normality — Skewness (BJL / CM LM)",
        stat: skewTest.stat,
        df: skewTest.df,
        p: skewTest.p,
        h0: "Zero latent skewness"
      },
      {
        test: "Latent Normality — Kurtosis (BJL / CM LM)",
        stat: kurtTest.stat,
        df: kurtTest.df,
        p: kurtTest.p,
        h0: "Normal latent kurtosis"
      },
      {
        test: "Latent Normality — Joint (Chesher-Irish LM)",
        stat: normTest.stat,
        df: normTest.df,
        p: normTest.p,
        h0: "Latent error is Standard Normal"
      },
      {
        test: "Multiplicative Heteroskedasticity (LM)",
        stat: heteroTest.stat,
        df: heteroTest.df,
        p: heteroTest.p,
        h0: "Homoskedastic latent variance"
      }
    ]
  };
}

/**
 * Extended Binary Classification & Calibration Metrics (SPSS / STATA fitstat / scikit-learn).
 */
export function computeBinaryClassification(fitResult, design, cutoff = 0.5) {
  const n = design.n;
  const y01 = design.y01;
  const probs = fitResult.probs;
  const weights = design.weights;

  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let brier = 0;
  let logLoss = 0;
  let sumW = 0;

  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    const y = y01[i];
    const p = Math.min(1 - 1e-15, Math.max(1e-15, probs[i]));
    const pred = p >= cutoff ? 1 : 0;

    sumW += wi;
    if (y === 1 && pred === 1) tp += wi;
    else if (y === 0 && pred === 0) tn += wi;
    else if (y === 0 && pred === 1) fp += wi;
    else fn += wi;

    brier += wi * (y - p) * (y - p);
    logLoss -= wi * (y === 1 ? Math.log(p) : Math.log(1 - p));
  }

  const total = Math.max(1e-12, sumW);
  const actualPos = tp + fn;
  const actualNeg = tn + fp;
  const predPos = tp + fp;
  const predNeg = tn + fn;

  const accuracy = (tp + tn) / total;
  const sensitivity = actualPos > 0 ? tp / actualPos : NaN;
  const specificity = actualNeg > 0 ? tn / actualNeg : NaN;
  const ppv = predPos > 0 ? tp / predPos : NaN;
  const npv = predNeg > 0 ? tn / predNeg : NaN;
  const f1 =
    Number.isFinite(ppv) && Number.isFinite(sensitivity) && ppv + sensitivity > 0
      ? (2 * ppv * sensitivity) / (ppv + sensitivity)
      : NaN;

  // Cohen's Kappa
  const pe = (actualPos * predPos + actualNeg * predNeg) / (total * total);
  const kappa = pe < 1 ? (accuracy - pe) / (1 - pe) : NaN;

  // Adjusted Count R2 = (correct - max_class) / (total - max_class)
  const maxClass = Math.max(actualPos, actualNeg);
  const adjCountR2 = total > maxClass ? (tp + tn - maxClass) / (total - maxClass) : 0;

  return {
    cutoff,
    tp,
    tn,
    fp,
    fn,
    total,
    accuracy,
    sensitivity,
    specificity,
    ppv,
    npv,
    f1,
    kappa,
    countR2: accuracy,
    adjCountR2,
    brierScore: brier / total,
    logLoss: logLoss / total
  };
}

/**
 * Tie-Safe Hosmer-Lemeshow Goodness-of-Fit Test (default G = 10 deciles).
 */
export function computeHosmerLemeshowTest(fitResult, design, requestedGroups = 10) {
  const n = design.n;
  const items = Array.from({ length: n }, (_, i) => ({
    p: fitResult.probs[i],
    y: design.y01[i],
    w: design.weights[i]
  }));
  items.sort((a, b) => a.p - b.p);

  const totalW = items.reduce((s, it) => s + it.w, 0);
  const gTarget = Math.max(3, Math.min(20, Math.round(requestedGroups)));
  const targetPerGroup = totalW / gTarget;

  // Build tie-safe groups (never split equal predicted probabilities across groups)
  const groups = [];
  let cur = [];
  let curW = 0;
  let i = 0;

  while (i < n) {
    let j = i + 1;
    while (j < n && Math.abs(items[j].p - items[i].p) <= 1e-12) j++;
    let blockW = 0;
    for (let k = i; k < j; k++) blockW += items[k].w;

    if (cur.length > 0 && curW + blockW > targetPerGroup * 1.05 && groups.length < gTarget - 1) {
      groups.push(cur);
      cur = [];
      curW = 0;
    }
    for (let k = i; k < j; k++) cur.push(items[k]);
    curW += blockW;
    i = j;
  }
  if (cur.length > 0) groups.push(cur);

  let chi2 = 0;
  const tableRows = [];

  groups.forEach((grp, idx) => {
    let nGrp = 0;
    let obs1 = 0;
    let exp1 = 0;
    let minP = Infinity;
    let maxP = -Infinity;

    for (const it of grp) {
      nGrp += it.w;
      obs1 += it.w * it.y;
      exp1 += it.w * it.p;
      if (it.p < minP) minP = it.p;
      if (it.p > maxP) maxP = it.p;
    }
    const obs0 = nGrp - obs1;
    const exp0 = nGrp - exp1;
    const denom = Math.max(1e-12, exp1 * (1 - exp1 / Math.max(1e-12, nGrp)));
    chi2 += ((obs1 - exp1) * (obs1 - exp1)) / denom;

    tableRows.push({
      group: idx + 1,
      n: nGrp,
      probRange: `${minP.toFixed(3)} – ${maxP.toFixed(3)}`,
      obs0,
      exp0,
      obs1,
      exp1
    });
  });

  const gActual = groups.length;
  const df = Math.max(1, gActual - 2);
  const p = gActual >= 3 ? chiSquarePValue(chi2, df) : NaN;

  return { chi2, df, p, groups: gActual, rows: tableRows };
}

/**
 * Covariate Pattern Pearson & Deviance Goodness-of-Fit (SPSS GENLIN / STATA estat gof).
 */
export function computeCovariatePatternGoF(fitResult, design) {
  const n = design.n;
  const X = design.X;
  const y01 = design.y01;
  const probs = fitResult.probs;
  const weights = design.weights;

  const patterns = new Map();
  for (let i = 0; i < n; i++) {
    const key = X[i].map((v) => v.toFixed(8)).join("|");
    let entry = patterns.get(key);
    if (!entry) {
      entry = { m: 0, ySum: 0, p: probs[i] };
      patterns.set(key, entry);
    }
    entry.m += weights[i];
    entry.ySum += weights[i] * y01[i];
  }

  let pearson = 0;
  let deviance = 0;
  for (const pat of patterns.values()) {
    const p = Math.min(1 - 1e-12, Math.max(1e-12, pat.p));
    const exp1 = pat.m * p;
    const exp0 = pat.m * (1 - p);
    pearson += Math.pow(pat.ySum - exp1, 2) / Math.max(1e-12, pat.m * p * (1 - p));
    if (pat.ySum > 0) deviance += 2 * pat.ySum * Math.log(pat.ySum / Math.max(1e-12, exp1));
    if (pat.ySum < pat.m) deviance += 2 * (pat.m - pat.ySum) * Math.log((pat.m - pat.ySum) / Math.max(1e-12, exp0));
  }

  const J = patterns.size;
  const df = J - design.p;
  return {
    nPatterns: J,
    df,
    pearsonChi2: pearson,
    pearsonP: df > 0 ? chiSquarePValue(pearson, df) : null,
    pearsonRatio: df > 0 ? pearson / df : null,
    devianceChi2: deviance,
    devianceP: df > 0 ? chiSquarePValue(deviance, df) : null,
    devianceRatio: df > 0 ? deviance / df : null
  };
}

/**
 * ROC Curve points + Exact DeLong (1988) AUC & Standard Error (tie-safe placement values).
 */
export function computeRocAndDeLongAuc(fitResult, design, ciLevel = 95) {
  const pos = [];
  const neg = [];
  for (let i = 0; i < design.n; i++) {
    if (design.y01[i] === 1) pos.push(fitResult.probs[i]);
    else neg.push(fitResult.probs[i]);
  }
  const m = pos.length;
  const k = neg.length;
  if (m === 0 || k === 0) {
    return { available: false, auc: NaN, se: NaN, ciLow: NaN, ciHigh: NaN, points: [] };
  }

  // DeLong structural components V10 (for pos) and V01 (for neg) via binary search on sorted arrays
  const posSorted = [...pos].sort((a, b) => a - b);
  const negSorted = [...neg].sort((a, b) => a - b);

  const countLessAndEqual = (sortedArr, val) => {
    let lo = 0;
    let hi = sortedArr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sortedArr[mid] < val - 1e-14) lo = mid + 1;
      else hi = mid;
    }
    const nLess = lo;
    hi = sortedArr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sortedArr[mid] <= val + 1e-14) lo = mid + 1;
      else hi = mid;
    }
    const nEqual = lo - nLess;
    return { nLess, nEqual };
  };

  const v10 = new Array(m);
  let aucSum = 0;
  for (let i = 0; i < m; i++) {
    const { nLess, nEqual } = countLessAndEqual(negSorted, pos[i]);
    const val = (nLess + 0.5 * nEqual) / k;
    v10[i] = val;
    aucSum += val;
  }
  const auc = aucSum / m;

  const v01 = new Array(k);
  for (let j = 0; j < k; j++) {
    const { nLess, nEqual } = countLessAndEqual(posSorted, neg[j]);
    const nGreater = m - nLess - nEqual;
    v01[j] = (nGreater + 0.5 * nEqual) / m;
  }

  let s10 = 0;
  if (m > 1) {
    for (let i = 0; i < m; i++) s10 += (v10[i] - auc) ** 2;
    s10 /= m - 1;
  }
  let s01 = 0;
  if (k > 1) {
    for (let j = 0; j < k; j++) s01 += (v01[j] - auc) ** 2;
    s01 /= k - 1;
  }
  const se = Math.sqrt(Math.max(0, s10 / m + s01 / k));
  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  const ciLow = Math.max(0, auc - zCrit * se);
  const ciHigh = Math.min(1, auc + zCrit * se);
  const zNull = se > 0 ? (auc - 0.5) / se : NaN;
  const pNull = Number.isFinite(zNull) ? chiSquarePValue(zNull * zNull, 1) : NaN;

  // Build ROC curve points (descending predicted probability)
  const combined = Array.from({ length: design.n }, (_, i) => ({
    p: fitResult.probs[i],
    y: design.y01[i]
  }));
  combined.sort((a, b) => b.p - a.p);

  const points = [{ fpr: 0, tpr: 0, threshold: 1 }];
  let tp = 0;
  let fp = 0;
  let idx = 0;
  while (idx < combined.length) {
    const thr = combined[idx].p;
    while (idx < combined.length && Math.abs(combined[idx].p - thr) <= 1e-14) {
      if (combined[idx].y === 1) tp++;
      else fp++;
      idx++;
    }
    points.push({ fpr: fp / k, tpr: tp / m, threshold: thr });
  }

  // Optimal Youden's J threshold
  let bestJ = -Infinity;
  let bestThreshold = 0.5;
  let bestTpr = 0;
  let bestFpr = 0;
  for (const pt of points) {
    const jVal = pt.tpr - pt.fpr;
    if (jVal > bestJ) {
      bestJ = jVal;
      bestThreshold = pt.threshold;
      bestTpr = pt.tpr;
      bestFpr = pt.fpr;
    }
  }

  return {
    available: true,
    auc,
    se,
    ciLow,
    ciHigh,
    zNull,
    pNull,
    gini: 2 * auc - 1,
    youdenJ: bestJ,
    optimalCutoff: bestThreshold,
    optimalSens: bestTpr,
    optimalSpec: 1 - bestFpr,
    points
  };
}

/**
 * Casewise Outliers for Binary Probit/Logit (Standardized Pearson Residual & Deviance Residual).
 */
export function computeBinaryCasewiseOutliers(fitResult, design, threshold = 2.0) {
  const outliers = [];
  for (let i = 0; i < design.n; i++) {
    const y = design.y01[i];
    const p = Math.min(1 - 1e-12, Math.max(1e-12, fitResult.probs[i]));
    const pearsonResid = (y - p) / Math.sqrt(p * (1 - p));
    const devMag = Math.sqrt(Math.max(0, -2 * (y === 1 ? Math.log(p) : Math.log(1 - p))));
    const devianceResid = y === 1 ? devMag : -devMag;

    if (Math.abs(pearsonResid) >= threshold || Math.abs(devianceResid) >= threshold) {
      outliers.push({
        caseNum: design.validIndices[i] + 1,
        observed: y,
        predictedProb: p,
        pearsonResid,
        devianceResid
      });
    }
  }
  outliers.sort((a, b) => Math.abs(b.pearsonResid) - Math.abs(a.pearsonResid));
  return outliers.slice(0, 50);
}

/* ============================================================================
 * 4. PUBLICATION-QUALITY VECTOR SVG PLOTS
 * ============================================================================ */

function escXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function niceTicks(minVal, maxVal, count = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
  if (Math.abs(maxVal - minVal) < 1e-12) {
    const pad = Math.abs(minVal) * 0.2 || 1;
    minVal -= pad;
    maxVal += pad;
  }
  const range = maxVal - minVal;
  const roughStep = range / Math.max(2, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let step;
  if (norm <= 1.5) step = 1 * mag;
  else if (norm <= 3) step = 2 * mag;
  else if (norm <= 7) step = 5 * mag;
  else step = 10 * mag;

  const start = Math.floor(minVal / step) * step;
  const end = Math.ceil(maxVal / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 0.5; v += step) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(6)));
    if (ticks.length > 15) break;
  }
  return ticks;
}

function fmtTick(v) {
  if (!Number.isFinite(v)) return "";
  if (Math.abs(v) >= 1e4 || (Math.abs(v) > 0 && Math.abs(v) < 1e-3)) return v.toExponential(1);
  return Number(v.toFixed(3)).toString();
}

const PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#be185d"];

/**
 * SVG 1: Bioassay Dose-Response Curve (Observed proportions, fitted Probit/Logit curve(s),
 * ED50 crosshair, and Fiducial 95% CI band on transformed covariate scale).
 */
export function buildDoseResponseSvg(bioResult) {
  const { prep, fit, fiducial } = bioResult;
  if (prep.q !== 1) return null;

  const W = 580;
  const H = 330;
  const pad = { top: 28, right: 24, bottom: 52, left: 58 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const nonCtrl = prep.records.filter((r) => !r.isControl);
  if (nonCtrl.length === 0) return null;

  let xMin = Infinity;
  let xMax = -Infinity;
  for (const r of nonCtrl) {
    if (r.xTrans[0] < xMin) xMin = r.xTrans[0];
    if (r.xTrans[0] > xMax) xMax = r.xTrans[0];
  }
  const xSpan = Math.max(1e-6, xMax - xMin);
  xMin -= xSpan * 0.12;
  xMax += xSpan * 0.12;

  const xTicks = niceTicks(xMin, xMax, 6);
  const dMin = xTicks[0];
  const dMax = xTicks[xTicks.length - 1];
  const sx = (v) => pad.left + ((v - dMin) / Math.max(1e-12, dMax - dMin)) * pw;
  const sy = (p) => pad.top + (1 - p) * ph;

  const covName =
    prep.covariateTransform === "log10"
      ? `log10(${prep.covariates[0]})`
      : prep.covariateTransform === "ln"
        ? `ln(${prep.covariates[0]})`
        : prep.covariates[0];

  const b = fit.beta[fit.slopeIndices[0]];
  const C = fit.C;
  const parts = [];

  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#fff;">`);
  parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);

  // Grid & Axes
  for (const pTick of [0, 0.25, 0.5, 0.75, 1]) {
    const yy = sy(pTick);
    parts.push(`<line x1="${pad.left}" y1="${yy.toFixed(1)}" x2="${W - pad.right}" y2="${yy.toFixed(1)}" stroke="${pTick === 0.5 ? "#94a3b8" : "#e2e8f0"}" stroke-dasharray="${pTick === 0.5 ? "4,3" : ""}" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${pTick.toFixed(2)}</text>`);
  }
  for (const xt of xTicks) {
    const xx = sx(xt);
    parts.push(`<line x1="${xx.toFixed(1)}" y1="${pad.top}" x2="${xx.toFixed(1)}" y2="${H - pad.bottom}" stroke="#f1f5f9" stroke-width="1"/>`);
    parts.push(`<text x="${xx.toFixed(1)}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`);
  }
  parts.push(`<rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>`);

  // Curves & Points per Factor level
  const steps = 80;
  for (let g = 0; g < prep.G; g++) {
    const color = PALETTE[g % PALETTE.length];
    const a = fit.beta[fit.interceptIndices[g]];
    const pts = [];
    for (let s = 0; s <= steps; s++) {
      const xv = dMin + (s / steps) * (dMax - dMin);
      const eta = a + b * xv;
      const F = fit.link === "logit" ? 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, eta)))) : normalCDF(eta);
      const prob = C + (1 - C) * F;
      pts.push(`${sx(xv).toFixed(1)},${sy(prob).toFixed(1)}`);
    }
    parts.push(`<polyline fill="none" stroke="${color}" stroke-width="2.2" points="${pts.join(" ")}"/>`);

    // ED50 marker + Fiducial CI horizontal bar at p = 0.5 + 0.5*C
    if (fiducial?.available && fiducial.groups[g]?.ed50) {
      const ed50 = fiducial.groups[g].ed50;
      const y50 = sy(C + (1 - C) * 0.5);
      if (Number.isFinite(ed50.transformedEst) && ed50.transformedEst >= dMin && ed50.transformedEst <= dMax) {
        const x50 = sx(ed50.transformedEst);
        parts.push(`<line x1="${x50.toFixed(1)}" y1="${y50.toFixed(1)}" x2="${x50.toFixed(1)}" y2="${H - pad.bottom}" stroke="${color}" stroke-dasharray="3,3" stroke-width="1.2"/>`);
        if (ed50.transformedLow !== null && ed50.transformedHigh !== null) {
          const xL = sx(Math.max(dMin, ed50.transformedLow));
          const xH = sx(Math.min(dMax, ed50.transformedHigh));
          parts.push(`<line x1="${xL.toFixed(1)}" y1="${y50.toFixed(1)}" x2="${xH.toFixed(1)}" y2="${y50.toFixed(1)}" stroke="${color}" stroke-width="4" opacity="0.35"/>`);
        }
        parts.push(`<circle cx="${x50.toFixed(1)}" cy="${y50.toFixed(1)}" r="4" fill="#fff" stroke="${color}" stroke-width="2"/>`);
      }
    }

    // Observed points
    for (const rec of nonCtrl) {
      if (rec.groupIdx !== g) continue;
      const cx = sx(rec.xTrans[0]);
      const cy = sy(rec.r / rec.n);
      parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.6" fill="${color}" fill-opacity="0.82" stroke="#fff" stroke-width="0.9"/>`);
    }
  }

  // Axis Titles
  parts.push(`<text x="${pad.left + pw / 2}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escXml(covName)}</text>`);
  parts.push(`<text x="16" y="${pad.top + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${pad.top + ph / 2})">Response Probability</text>`);
  parts.push(`<text x="${pad.left}" y="17" font-size="11.5" font-weight="700" fill="#0f172a">${escXml(fit.link === "logit" ? "Logit" : "Probit")} Dose-Response Curve${C > 0 ? ` (C = ${C.toFixed(3)})` : ""}</text>`);

  // Legend (if Factor groups > 1)
  if (prep.G > 1) {
    let lx = W - pad.right - 135;
    let ly = pad.top + 10;
    parts.push(`<rect x="${lx - 8}" y="${ly - 10}" width="136" height="${prep.G * 16 + 10}" rx="4" fill="#ffffff" fill-opacity="0.9" stroke="#cbd5e1"/>`);
    for (let g = 0; g < prep.G; g++) {
      const col = PALETTE[g % PALETTE.length];
      parts.push(`<line x1="${lx}" y1="${ly + 2}" x2="${lx + 14}" y2="${ly + 2}" stroke="${col}" stroke-width="2.5"/>`);
      parts.push(`<text x="${lx + 20}" y="${ly + 6}" font-size="10" fill="#334155">${escXml(String(prep.factorLabels[g]).slice(0, 16))}</text>`);
      ly += 16;
    }
  }

  parts.push(`</svg>`);
  return parts.join("");
}

/**
 * SVG 2: Tobit / Truncated Observed Y vs. Expected E[Y | X] with Censored/Uncensored coding.
 */
export function buildTobitObservedPredictedSvg(predRows, fitResult, depName) {
  const W = 580;
  const H = 320;
  const pad = { top: 28, right: 24, bottom: 52, left: 62 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const r of predRows) {
    if (r.eObserved < xMin) xMin = r.eObserved;
    if (r.eObserved > xMax) xMax = r.eObserved;
    if (r.yObs < yMin) yMin = r.yObs;
    if (r.yObs > yMax) yMax = r.yObs;
  }

  const xTicks = niceTicks(xMin, xMax, 6);
  const yTicks = niceTicks(yMin, yMax, 6);
  const dXMin = xTicks[0];
  const dXMax = xTicks[xTicks.length - 1];
  const dYMin = yTicks[0];
  const dYMax = yTicks[yTicks.length - 1];

  const sx = (v) => pad.left + ((v - dXMin) / Math.max(1e-12, dXMax - dXMin)) * pw;
  const sy = (v) => pad.top + (1 - (v - dYMin) / Math.max(1e-12, dYMax - dYMin)) * ph;

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#fff;">`);
  parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);

  for (const yt of yTicks) {
    const yy = sy(yt);
    parts.push(`<line x1="${pad.left}" y1="${yy.toFixed(1)}" x2="${W - pad.right}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(yt))}</text>`);
  }
  for (const xt of xTicks) {
    const xx = sx(xt);
    parts.push(`<line x1="${xx.toFixed(1)}" y1="${pad.top}" x2="${xx.toFixed(1)}" y2="${H - pad.bottom}" stroke="#f1f5f9" stroke-width="1"/>`);
    parts.push(`<text x="${xx.toFixed(1)}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`);
  }
  parts.push(`<rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>`);

  // 45-degree reference line (clipped to box)
  const diagLo = Math.max(dXMin, dYMin);
  const diagHi = Math.min(dXMax, dYMax);
  if (diagHi > diagLo) {
    parts.push(`<line x1="${sx(diagLo).toFixed(1)}" y1="${sy(diagLo).toFixed(1)}" x2="${sx(diagHi).toFixed(1)}" y2="${sy(diagHi).toFixed(1)}" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.3"/>`);
  }

  // Censoring limit lines
  if (Number.isFinite(fitResult.lowerLimit) && fitResult.lowerLimit >= dYMin && fitResult.lowerLimit <= dYMax) {
    const yl = sy(fitResult.lowerLimit);
    parts.push(`<line x1="${pad.left}" y1="${yl.toFixed(1)}" x2="${W - pad.right}" y2="${yl.toFixed(1)}" stroke="#dc2626" stroke-dasharray="5,3" stroke-width="1.2"/>`);
  }
  if (Number.isFinite(fitResult.upperLimit) && fitResult.upperLimit >= dYMin && fitResult.upperLimit <= dYMax) {
    const yu = sy(fitResult.upperLimit);
    parts.push(`<line x1="${pad.left}" y1="${yu.toFixed(1)}" x2="${W - pad.right}" y2="${yu.toFixed(1)}" stroke="#d97706" stroke-dasharray="5,3" stroke-width="1.2"/>`);
  }

  // Points (downsample visually only if extremely large > 1500)
  const stride = predRows.length > 1500 ? Math.ceil(predRows.length / 1500) : 1;
  for (let i = 0; i < predRows.length; i += stride) {
    const r = predRows[i];
    const cx = sx(r.eObserved);
    const cy = sy(r.yObs);
    if (r.status === 0) {
      parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.2" fill="#2563eb" fill-opacity="0.7" stroke="#fff" stroke-width="0.6"/>`);
    } else {
      const col = r.status === -1 ? "#dc2626" : "#d97706";
      parts.push(`<rect x="${(cx - 3.2).toFixed(1)}" y="${(cy - 3.2).toFixed(1)}" width="6.4" height="6.4" fill="${col}" fill-opacity="0.82" stroke="#fff" stroke-width="0.6"/>`);
    }
  }

  parts.push(`<text x="${pad.left + pw / 2}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">Expected Value E[${escXml(depName)} | X]</text>`);
  parts.push(`<text x="16" y="${pad.top + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${pad.top + ph / 2})">Observed ${escXml(depName)}</text>`);
  parts.push(`<text x="${pad.left}" y="17" font-size="11.5" font-weight="700" fill="#0f172a">Observed vs. Expected Value (${fitResult.modelKind === "truncated" ? "Truncated" : "Tobit"})</text>`);

  // Compact Legend
  const lx = pad.left + 8;
  const ly = pad.top + 8;
  parts.push(`<rect x="${lx}" y="${ly}" width="178" height="22" rx="4" fill="#ffffff" fill-opacity="0.9" stroke="#e2e8f0"/>`);
  parts.push(`<circle cx="${lx + 11}" cy="${ly + 11}" r="3.5" fill="#2563eb"/>`);
  parts.push(`<text x="${lx + 19}" y="${ly + 14.5}" font-size="9.5" fill="#334155">Uncensored</text>`);
  parts.push(`<rect x="${lx + 92}" y="${ly + 7.5}" width="7" height="7" fill="#dc2626"/>`);
  parts.push(`<text x="${lx + 104}" y="${ly + 14.5}" font-size="9.5" fill="#334155">Censored</text>`);

  parts.push(`</svg>`);
  return parts.join("");
}

/**
 * SVG 3: Generalized Residuals vs. Fitted Latent Index (Tobit / Truncated).
 */
export function buildGeneralizedResidualsSvg(predRows) {
  const W = 580;
  const H = 300;
  const pad = { top: 28, right: 24, bottom: 50, left: 58 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = -2.5;
  let yMax = 2.5;
  for (const r of predRows) {
    if (r.muLatent < xMin) xMin = r.muLatent;
    if (r.muLatent > xMax) xMax = r.muLatent;
    if (r.gResid < yMin) yMin = r.gResid;
    if (r.gResid > yMax) yMax = r.gResid;
  }

  const xTicks = niceTicks(xMin, xMax, 6);
  const yTicks = niceTicks(yMin, yMax, 6);
  const dXMin = xTicks[0];
  const dXMax = xTicks[xTicks.length - 1];
  const dYMin = yTicks[0];
  const dYMax = yTicks[yTicks.length - 1];

  const sx = (v) => pad.left + ((v - dXMin) / Math.max(1e-12, dXMax - dXMin)) * pw;
  const sy = (v) => pad.top + (1 - (v - dYMin) / Math.max(1e-12, dYMax - dYMin)) * ph;

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#fff;">`);
  parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);

  for (const yt of yTicks) {
    const yy = sy(yt);
    parts.push(`<line x1="${pad.left}" y1="${yy.toFixed(1)}" x2="${W - pad.right}" y2="${yy.toFixed(1)}" stroke="${yt === 0 ? "#475569" : "#e2e8f0"}" stroke-width="${yt === 0 ? "1.3" : "1"}"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(yt))}</text>`);
  }
  for (const xt of xTicks) {
    const xx = sx(xt);
    parts.push(`<line x1="${xx.toFixed(1)}" y1="${pad.top}" x2="${xx.toFixed(1)}" y2="${H - pad.bottom}" stroke="#f1f5f9" stroke-width="1"/>`);
    parts.push(`<text x="${xx.toFixed(1)}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`);
  }

  // +/- 2 reference lines
  for (const ref of [-2, 2]) {
    if (ref >= dYMin && ref <= dYMax) {
      const yy = sy(ref);
      parts.push(`<line x1="${pad.left}" y1="${yy.toFixed(1)}" x2="${W - pad.right}" y2="${yy.toFixed(1)}" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1"/>`);
    }
  }
  parts.push(`<rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>`);

  const stride = predRows.length > 1500 ? Math.ceil(predRows.length / 1500) : 1;
  for (let i = 0; i < predRows.length; i += stride) {
    const r = predRows[i];
    const cx = sx(r.muLatent);
    const cy = sy(r.gResid);
    const col = r.status === 0 ? "#2563eb" : r.status === -1 ? "#dc2626" : "#d97706";
    parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.1" fill="${col}" fill-opacity="0.72" stroke="#fff" stroke-width="0.5"/>`);
  }

  parts.push(`<text x="${pad.left + pw / 2}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">Fitted Latent Index (Xβ)</text>`);
  parts.push(`<text x="16" y="${pad.top + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${pad.top + ph / 2})">Generalized Residual</text>`);
  parts.push(`<text x="${pad.left}" y="17" font-size="11.5" font-weight="700" fill="#0f172a">Generalized Residuals vs. Fitted Latent Index</text>`);

  parts.push(`</svg>`);
  return parts.join("");
}

/**
 * SVG 4: ROC Curve with AUC & 95% DeLong CI (Binary Probit / Logit).
 */
export function buildRocCurveSvg(rocResult, linkLabel = "Probit") {
  if (!rocResult?.available) return null;
  const W = 440;
  const H = 340;
  const pad = { top: 28, right: 24, bottom: 48, left: 56 };
  const size = Math.min(W - pad.left - pad.right, H - pad.top - pad.bottom);
  const x0 = pad.left + (W - pad.left - pad.right - size) / 2;
  const y0 = pad.top;

  const sx = (v) => x0 + v * size;
  const sy = (v) => y0 + (1 - v) * size;

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#fff;">`);
  parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);

  for (const t of [0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
    const xx = sx(t);
    const yy = sy(t);
    parts.push(`<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x0 + size}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<line x1="${xx.toFixed(1)}" y1="${y0}" x2="${xx.toFixed(1)}" y2="${y0 + size}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${x0 - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${t.toFixed(1)}</text>`);
    parts.push(`<text x="${xx.toFixed(1)}" y="${y0 + size + 16}" text-anchor="middle" font-size="10" fill="#475569">${t.toFixed(1)}</text>`);
  }

  // Reference diagonal
  parts.push(`<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#94a3b8" stroke-dasharray="4,3" stroke-width="1.3"/>`);

  // ROC Polyline + Shaded area
  const pts = rocResult.points.map((pt) => `${sx(pt.fpr).toFixed(1)},${sy(pt.tpr).toFixed(1)}`);
  const areaPts = [`${sx(0).toFixed(1)},${sy(0).toFixed(1)}`, ...pts, `${sx(1).toFixed(1)},${sy(0).toFixed(1)}`];
  parts.push(`<polygon points="${areaPts.join(" ")}" fill="#2563eb" fill-opacity="0.1"/>`);
  parts.push(`<polyline fill="none" stroke="#1d4ed8" stroke-width="2.3" points="${pts.join(" ")}"/>`);
  parts.push(`<rect x="${x0}" y="${y0}" width="${size}" height="${size}" fill="none" stroke="#64748b" stroke-width="1"/>`);

  // AUC Badge
  const bx = x0 + size - 155;
  const by = y0 + size - 44;
  parts.push(`<rect x="${bx}" y="${by}" width="147" height="36" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>`);
  parts.push(`<text x="${bx + 8}" y="${by + 15}" font-size="10.5" font-weight="700" fill="#1e3a8a">AUC = ${rocResult.auc.toFixed(3)}</text>`);
  parts.push(`<text x="${bx + 8}" y="${by + 29}" font-size="9.5" fill="#475569">95% CI [${rocResult.ciLow.toFixed(3)}, ${rocResult.ciHigh.toFixed(3)}]</text>`);

  parts.push(`<text x="${x0 + size / 2}" y="${H - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">1 − Specificity (False Positive Rate)</text>`);
  parts.push(`<text x="16" y="${y0 + size / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${y0 + size / 2})">Sensitivity (True Positive Rate)</text>`);
  parts.push(`<text x="${x0}" y="17" font-size="11.5" font-weight="700" fill="#0f172a">ROC Curve — Binary ${escXml(linkLabel)}</text>`);

  parts.push(`</svg>`);
  return parts.join("");
}

/**
 * SVG 5: Predicted Probability Curve vs. Linear Predictor (Binary Probit / Logit).
 */
export function buildProbabilityCurveSvg(fitResult, design, cutoff = 0.5) {
  const W = 580;
  const H = 300;
  const pad = { top: 28, right: 24, bottom: 50, left: 58 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  let eMin = Infinity;
  let eMax = -Infinity;
  for (const e of fitResult.etas) {
    if (e < eMin) eMin = e;
    if (e > eMax) eMax = e;
  }
  const span = Math.max(2, eMax - eMin);
  eMin -= span * 0.1;
  eMax += span * 0.1;

  const xTicks = niceTicks(eMin, eMax, 6);
  const dMin = xTicks[0];
  const dMax = xTicks[xTicks.length - 1];
  const sx = (v) => pad.left + ((v - dMin) / Math.max(1e-12, dMax - dMin)) * pw;
  const sy = (p) => pad.top + (1 - p) * ph;

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#fff;">`);
  parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);

  for (const pt of [0, 0.25, 0.5, 0.75, 1]) {
    const yy = sy(pt);
    parts.push(`<line x1="${pad.left}" y1="${yy.toFixed(1)}" x2="${W - pad.right}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${pt.toFixed(2)}</text>`);
  }
  for (const xt of xTicks) {
    const xx = sx(xt);
    parts.push(`<line x1="${xx.toFixed(1)}" y1="${pad.top}" x2="${xx.toFixed(1)}" y2="${H - pad.bottom}" stroke="#f1f5f9" stroke-width="1"/>`);
    parts.push(`<text x="${xx.toFixed(1)}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`);
  }
  // Cutoff dashed line
  const yCut = sy(cutoff);
  parts.push(`<line x1="${pad.left}" y1="${yCut.toFixed(1)}" x2="${W - pad.right}" y2="${yCut.toFixed(1)}" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.2"/>`);
  parts.push(`<rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>`);

  // Smooth link curve
  const curvePts = [];
  for (let s = 0; s <= 90; s++) {
    const eta = dMin + (s / 90) * (dMax - dMin);
    const p =
      fitResult.link === "logit"
        ? 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, eta))))
        : normalCDF(eta);
    curvePts.push(`${sx(eta).toFixed(1)},${sy(p).toFixed(1)}`);
  }
  parts.push(`<polyline fill="none" stroke="#1d4ed8" stroke-width="2.3" points="${curvePts.join(" ")}"/>`);

  // Observed 0/1 observations
  const stride = design.n > 1200 ? Math.ceil(design.n / 1200) : 1;
  for (let i = 0; i < design.n; i += stride) {
    const cx = sx(fitResult.etas[i]);
    const yv = design.y01[i];
    const cy = sy(yv === 1 ? 0.985 : 0.015);
    const col = yv === 1 ? "#059669" : "#64748b";
    parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="2.8" fill="${col}" fill-opacity="0.65"/>`);
  }

  const linkTitle = fitResult.link === "logit" ? "Logit" : "Probit";
  parts.push(`<text x="${pad.left + pw / 2}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">Linear Predictor (η = Xβ)</text>`);
  parts.push(`<text x="16" y="${pad.top + ph / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${pad.top + ph / 2})">Predicted Pr(Event)</text>`);
  parts.push(`<text x="${pad.left}" y="17" font-size="11.5" font-weight="700" fill="#0f172a">Predicted Probability Curve (${linkTitle}, Cut-off = ${cutoff.toFixed(2)})</text>`);

  parts.push(`</svg>`);
  return parts.join("");
}

/**
 * SVG 6: Coefficient Forest Plot with Confidence Interval Whiskers (Shared across all 3 modes).
 */
export function buildCoefficientForestSvg(paramRows, title = "Parameter Estimates (95% CI)") {
  const plotRows = paramRows.filter(
    (r) =>
      !r.isScale &&
      r.parameter !== "(Intercept)" &&
      r.section !== "Natural Response" &&
      Number.isFinite(r.estimate) &&
      Number.isFinite(r.ciLow) &&
      Number.isFinite(r.ciHigh)
  );
  if (plotRows.length === 0) return null;

  const rowH = 26;
  const pad = { top: 30, right: 26, bottom: 44, left: 165 };
  const W = 580;
  const H = Math.max(150, pad.top + pad.bottom + plotRows.length * rowH);
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  let xMin = 0;
  let xMax = 0;
  for (const r of plotRows) {
    if (r.ciLow < xMin) xMin = r.ciLow;
    if (r.ciHigh > xMax) xMax = r.ciHigh;
  }
  const span = Math.max(0.2, xMax - xMin);
  xMin -= span * 0.08;
  xMax += span * 0.08;

  const xTicks = niceTicks(xMin, xMax, 6);
  const dMin = xTicks[0];
  const dMax = xTicks[xTicks.length - 1];
  const sx = (v) => pad.left + ((v - dMin) / Math.max(1e-12, dMax - dMin)) * pw;

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#fff;">`);
  parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`);

  for (const xt of xTicks) {
    const xx = sx(xt);
    parts.push(`<line x1="${xx.toFixed(1)}" y1="${pad.top}" x2="${xx.toFixed(1)}" y2="${H - pad.bottom}" stroke="#f1f5f9" stroke-width="1"/>`);
    parts.push(`<text x="${xx.toFixed(1)}" y="${H - pad.bottom + 16}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`);
  }

  // Zero reference line
  if (0 >= dMin && 0 <= dMax) {
    const x0 = sx(0);
    parts.push(`<line x1="${x0.toFixed(1)}" y1="${pad.top}" x2="${x0.toFixed(1)}" y2="${H - pad.bottom}" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.3"/>`);
  }

  plotRows.forEach((r, idx) => {
    const cy = pad.top + (idx + 0.5) * rowH;
    const xL = sx(r.ciLow);
    const xH = sx(r.ciHigh);
    const xE = sx(r.estimate);
    const sig = Number.isFinite(r.p) && r.p < 0.05;
    const col = sig ? "#1d4ed8" : "#64748b";
    const lbl = r.parameter.length > 24 ? `${r.parameter.slice(0, 22)}…` : r.parameter;

    if (idx % 2 === 1) {
      parts.push(`<rect x="${pad.left}" y="${(cy - rowH / 2).toFixed(1)}" width="${pw}" height="${rowH}" fill="#f8fafc"/>`);
    }
    parts.push(`<text x="${pad.left - 8}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#1e293b">${escXml(lbl)}</text>`);
    parts.push(`<line x1="${xL.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${xH.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${col}" stroke-width="2"/>`);
    parts.push(`<line x1="${xL.toFixed(1)}" y1="${(cy - 4).toFixed(1)}" x2="${xL.toFixed(1)}" y2="${(cy + 4).toFixed(1)}" stroke="${col}" stroke-width="1.6"/>`);
    parts.push(`<line x1="${xH.toFixed(1)}" y1="${(cy - 4).toFixed(1)}" x2="${xH.toFixed(1)}" y2="${(cy + 4).toFixed(1)}" stroke="${col}" stroke-width="1.6"/>`);
    parts.push(`<circle cx="${xE.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="${col}" stroke="#fff" stroke-width="1"/>`);
  });

  parts.push(`<rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>`);
  parts.push(`<text x="${pad.left + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Coefficient Estimate (B)</text>`);
  parts.push(`<text x="${pad.left}" y="18" font-size="11.5" font-weight="700" fill="#0f172a">${escXml(title)}</text>`);

  parts.push(`</svg>`);
  return parts.join("");
}
