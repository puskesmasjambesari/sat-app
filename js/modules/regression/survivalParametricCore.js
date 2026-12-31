/**
 * js/modules/regression/survivalParametricCore.js
 * Parametric Survival Regression Engine (AFT & PH) for SAT.
 *
 * Distributions:
 *   1. Weibull      (AFT + exact Delta-Method PH conversion)
 *   2. Exponential  (AFT + exact PH conversion, scale = 1 fixed)
 *   3. Log-Normal   (AFT, tail-safe Mill's ratio)
 *   4. Log-Logistic (AFT, logistic error)
 *   5. Gompertz     (PH, singularity-free at gamma = 0)
 *
 * Parity targets: STATA streg, R survival::survreg / flexsurv, SAS PROC LIFEREG,
 * Python lifelines. All log-likelihoods are computed on the T-scale so AIC/BIC
 * are directly comparable across all 5 distributions.
 */

import {
  zeros,
  cloneMatrix,
  matMul,
  matVecMul,
  solveLinear,
  dot
} from "../../core/math/linalg.js";

import {
  normalPDF,
  normalCDF,
  normalQuantile,
  chiSquarePValue
} from "../../core/math/distributions.js";

import {
  safeInvertSymmetric,
  quadFormInverse
} from "./survivalCore.js";

/* ============================================================================
 * 1. DISTRIBUTION METADATA & NUMERICALLY STABLE HELPERS
 * ========================================================================== */

export const PARAMETRIC_DISTRIBUTIONS = [
  { id: "weibull", label: "Weibull (AFT & PH)", metric: "AFT", hasPH: true, hasAncillary: true, ancillaryLabel: "Shape (p = 1/σ)" },
  { id: "exponential", label: "Exponential (AFT & PH)", metric: "AFT", hasPH: true, hasAncillary: false, ancillaryLabel: "Fixed (σ = 1)" },
  { id: "lognormal", label: "Log-Normal (AFT)", metric: "AFT", hasPH: false, hasAncillary: true, ancillaryLabel: "Scale (σ)" },
  { id: "loglogistic", label: "Log-Logistic (AFT)", metric: "AFT", hasPH: false, hasAncillary: true, ancillaryLabel: "Scale (γ = σ)" },
  { id: "gompertz", label: "Gompertz (PH)", metric: "PH", hasPH: true, hasAncillary: true, ancillaryLabel: "Shape (γ)" }
];

const LOG_SQRT_2PI = 0.5 * Math.log(2 * Math.PI);

function softplus(x) {
  if (x > 35) return x;
  if (x < -35) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

function sigmoid(x) {
  if (x >= 0) {
    const ez = Math.exp(-x);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(x);
  return ez / (1 + ez);
}

/**
 * Tail-safe evaluation of log(1 - Phi(z)), its first derivative -lambda_U(z),
 * and second derivative -lambda_U(z)*(lambda_U(z) - z) without catastrophic cancellation.
 */
function normalSurvivalLogDerivs(z) {
  if (z <= 5.5) {
    const sf = Math.max(1e-300, 1 - normalCDF(z));
    const pdf = normalPDF(z);
    const lam = pdf / sf;
    const d1 = -lam;
    const d2 = -lam * (lam - z);
    return { g: Math.log(sf), d1, d2 };
  }

  // Laplace continued fraction for upper Mills ratio R(z) = (1 - Phi(z)) / phi(z)
  // R(z) = 1 / (z + 1/(z + 2/(z + 3/(z + ...))))
  let cf = 0;
  for (let k = 40; k >= 1; k--) {
    cf = k / (z + cf);
  }
  const R = 1 / (z + cf);
  const lam = 1 / R; // = z + cf, so (lam - z) === cf with ZERO cancellation!
  const logPdf = -LOG_SQRT_2PI - 0.5 * z * z;
  const g = logPdf + Math.log(R);
  const d1 = -lam;
  const d2 = -lam * cf;
  return { g, d1, d2 };
}

/**
 * Evaluate g(z), g'(z), g''(z) for AFT error distributions:
 *   isEvent = 1 -> log f_W(z), d/dz, d^2/dz^2
 *   isEvent = 0 -> log S_W(z), d/dz, d^2/dz^2
 */
function evalAftKernel(dist, z, isEvent) {
  if (dist === "weibull" || dist === "exponential") {
    const zc = Math.min(300, Math.max(-300, z));
    const ez = Math.exp(zc);
    if (isEvent) {
      return { g: zc - ez, d1: 1 - ez, d2: -ez };
    }
    return { g: -ez, d1: -ez, d2: -ez };
  }

  if (dist === "lognormal") {
    if (isEvent) {
      return { g: -LOG_SQRT_2PI - 0.5 * z * z, d1: -z, d2: -1 };
    }
    return normalSurvivalLogDerivs(z);
  }

  if (dist === "loglogistic") {
    const q = sigmoid(z);
    const q1 = 1 - q;
    if (isEvent) {
      const g = -softplus(-z) - softplus(z);
      return { g, d1: 1 - 2 * q, d2: -2 * q * q1 };
    }
    return { g: -softplus(z), d1: -q, d2: -q * q1 };
  }

  return { g: NaN, d1: NaN, d2: NaN };
}

/**
 * Singularity-free Gompertz integral functions:
 *   K(t)   = (exp(gamma*t) - 1) / gamma = t * phi0(gamma*t)
 *   K'(t)  = dK/dgamma                  = t^2 * phi1(gamma*t)
 *   K''(t) = d^2K/dgamma^2              = t^3 * phi2(gamma*t)
 */
function gompertzK(t, gamma) {
  if (t <= 0) return { K: 0, Kp: 0, Kpp: 0 };
  const a = gamma * t;
  if (Math.abs(a) < 1e-4) {
    const a2 = a * a;
    const a3 = a2 * a;
    const a4 = a2 * a2;
    const phi0 = 1 + a / 2 + a2 / 6 + a3 / 24 + a4 / 120;
    const phi1 = 0.5 + a / 3 + a2 / 8 + a3 / 30 + a4 / 144;
    const phi2 = 1 / 3 + a / 4 + a2 / 10 + a3 / 36 + a4 / 168;
    return { K: t * phi0, Kp: t * t * phi1, Kpp: t * t * t * phi2 };
  }
  const ac = Math.min(300, Math.max(-300, a));
  const ea = Math.exp(ac);
  const em1 = Math.expm1(ac);
  const phi0 = em1 / ac;
  const phi1 = (ac * ea - em1) / (ac * ac);
  const phi2 = (ac * ac * ea - 2 * ac * ea + 2 * em1) / (ac * ac * ac);
  return { K: t * phi0, Kp: t * t * phi1, Kpp: t * t * t * phi2 };
}

/* ============================================================================
 * 2. LOG-LIKELIHOOD, ANALYTICAL GRADIENT & OBSERVED HESSIAN EVALUATOR
 * ========================================================================== */

/**
 * Evaluate T-scale log-likelihood, score vector, negative Hessian (Observed Info),
 * and per-observation score matrix (for Huber-White / Cluster VCE).
 */
function evaluateParametricLL(params, dist, data, computeObsScores = false) {
  const { n, times, startTimes, hasLeftTruncation, events, weights, offsets, X } = data;
  const p = X[0].length; // includes intercept if present
  const hasAnc = dist !== "exponential";
  const k = hasAnc ? p + 1 : p;

  const beta = params.slice(0, p);
  const anc = hasAnc ? params[p] : 0; // theta = ln(sigma) for AFT; gamma for Gompertz

  let logLik = 0;
  const grad = new Array(k).fill(0);
  const info = zeros(k, k); // Observed Information = -Hessian
  const obsScores = computeObsScores ? Array.from({ length: n }, () => new Array(k).fill(0)) : null;

  if (dist === "gompertz") {
    const gamma = anc;
    for (let i = 0; i < n; i++) {
      const wi = weights[i];
      const di = events[i];
      const ti = times[i];
      const xi = X[i];
      let eta = offsets[i];
      for (let j = 0; j < p; j++) eta += xi[j] * beta[j];
      const etaC = Math.min(300, Math.max(-300, eta));
      const expEta = Math.exp(etaC);

      const kt = gompertzK(ti, gamma);
      let dK = kt.K;
      let dKp = kt.Kp;
      let dKpp = kt.Kpp;
      if (hasLeftTruncation && startTimes[i] > 0) {
        const k0 = gompertzK(startTimes[i], gamma);
        dK -= k0.K;
        dKp -= k0.Kp;
        dKpp -= k0.Kpp;
      }

      const ll_i = di * (etaC + gamma * ti) - expEta * dK;
      const gEta = di - expEta * dK;
      const gGam = di * ti - expEta * dKp;

      const hEE = expEta * dK;   // -d^2 l / d eta^2
      const hEG = expEta * dKp;  // -d^2 l / d eta d gamma
      const hGG = expEta * dKpp; // -d^2 l / d gamma^2

      logLik += wi * ll_i;

      for (let j = 0; j < p; j++) {
        const xij = xi[j];
        grad[j] += wi * gEta * xij;
        if (obsScores) obsScores[i][j] = gEta * xij;
        for (let l = j; l < p; l++) {
          const val = wi * hEE * xij * xi[l];
          info[j][l] += val;
          if (l !== j) info[l][j] += val;
        }
        const vEG = wi * hEG * xij;
        info[j][p] += vEG;
        info[p][j] += vEG;
      }
      grad[p] += wi * gGam;
      info[p][p] += wi * hGG;
      if (obsScores) obsScores[i][p] = gGam;
    }

    return { logLik, grad, info, obsScores };
  }

  // AFT Distributions (Weibull, Exponential, Log-Normal, Log-Logistic)
  const theta = hasAnc ? Math.min(12, Math.max(-12, anc)) : 0;
  const sigma = Math.exp(theta);
  const invSigma = 1 / sigma;
  const invSigma2 = invSigma * invSigma;

  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    const di = events[i];
    const ti = times[i];
    const logTi = Math.log(ti);
    const xi = X[i];

    let eta = offsets[i];
    for (let j = 0; j < p; j++) eta += xi[j] * beta[j];

    const z = (logTi - eta) * invSigma;
    const kr = evalAftKernel(dist, z, di === 1);

    let ll_i = kr.g - di * (theta + logTi);
    let gEta = -invSigma * kr.d1;
    let gTheta = hasAnc ? -z * kr.d1 - di : 0;

    // Observed Info = -Hessian
    let hEE = -invSigma2 * kr.d2;
    let hET = hasAnc ? -invSigma * (kr.d1 + z * kr.d2) : 0;
    let hTT = hasAnc ? -(z * kr.d1 + z * z * kr.d2) : 0;

    // Left-truncation adjustment: subtract log S_W(z0)
    if (hasLeftTruncation && startTimes[i] > 0) {
      const z0 = (Math.log(startTimes[i]) - eta) * invSigma;
      const k0 = evalAftKernel(dist, z0, false);
      ll_i -= k0.g;
      gEta += invSigma * k0.d1;
      if (hasAnc) {
        gTheta += z0 * k0.d1;
        hEE += invSigma2 * k0.d2;
        hET += invSigma * (k0.d1 + z0 * k0.d2);
        hTT += z0 * k0.d1 + z0 * z0 * k0.d2;
      } else {
        hEE += invSigma2 * k0.d2;
      }
    }

    logLik += wi * ll_i;

    for (let j = 0; j < p; j++) {
      const xij = xi[j];
      grad[j] += wi * gEta * xij;
      if (obsScores) obsScores[i][j] = gEta * xij;
      for (let l = j; l < p; l++) {
        const val = wi * hEE * xij * xi[l];
        info[j][l] += val;
        if (l !== j) info[l][j] += val;
      }
      if (hasAnc) {
        const vET = wi * hET * xij;
        info[j][p] += vET;
        info[p][j] += vET;
      }
    }

    if (hasAnc) {
      grad[p] += wi * gTheta;
      info[p][p] += wi * hTT;
      if (obsScores) obsScores[i][p] = gTheta;
    }
  }

  return { logLik, grad, info, obsScores };
}

/* ============================================================================
 * 3. PARAMETRIC MLE SOLVER (STANDARDIZED NEWTON-RAPHSON + LM + STEP-HALVING)
 * ========================================================================== */

/**
 * Compute OLS warm start for AFT models or constant-rate warm start for Gompertz.
 */
function buildWarmStart(dist, data) {
  const { n, times, events, weights, offsets, X } = data;
  const p = X[0].length;
  const hasAnc = dist !== "exponential";
  const k = hasAnc ? p + 1 : p;

  if (dist === "gompertz") {
    let evSum = 0;
    let timeSum = 0;
    for (let i = 0; i < n; i++) {
      evSum += weights[i] * events[i];
      timeSum += weights[i] * times[i];
    }
    const rate = Math.max(1e-8, evSum / Math.max(timeSum, 1e-8));
    const init = new Array(k).fill(0);
    init[0] = Math.log(rate);
    init[p] = 0; // gamma = 0 (Exponential start)
    return init;
  }

  // Weighted OLS on log(T) for AFT warm start
  const XtX = zeros(p, p);
  const Xty = new Array(p).fill(0);
  let wSum = 0;
  for (let i = 0; i < n; i++) {
    const wi = weights[i];
    const yi = Math.log(times[i]) - offsets[i];
    const xi = X[i];
    wSum += wi;
    for (let a = 0; a < p; a++) {
      Xty[a] += wi * xi[a] * yi;
      for (let b = a; b < p; b++) {
        const val = wi * xi[a] * xi[b];
        XtX[a][b] += val;
        if (b !== a) XtX[b][a] += val;
      }
    }
  }
  for (let a = 0; a < p; a++) XtX[a][a] += 1e-6;
  let betaInit = solveLinear(XtX, Xty);
  if (!betaInit || !betaInit.every(Number.isFinite)) {
    betaInit = new Array(p).fill(0);
    let meanLogT = 0;
    for (let i = 0; i < n; i++) meanLogT += weights[i] * Math.log(times[i]);
    betaInit[0] = meanLogT / Math.max(wSum, 1);
  }

  if (!hasAnc) return betaInit;

  let rss = 0;
  for (let i = 0; i < n; i++) {
    const yi = Math.log(times[i]) - offsets[i];
    let pred = 0;
    for (let j = 0; j < p; j++) pred += X[i][j] * betaInit[j];
    const r = yi - pred;
    rss += weights[i] * r * r;
  }
  const sd = Math.max(0.15, Math.min(5, Math.sqrt(rss / Math.max(wSum - p, 1))));
  const thetaInit = Math.log(sd);
  return [...betaInit, thetaInit];
}

/**
 * Core Newton-Raphson + LM Damping + Step-Halving MLE optimizer for Parametric Survival.
 */
function optimizeParametricCore(dist, data, maxIter = 80, tol = 1e-9) {
  const { n, weights, X } = data;
  const p = X[0].length;
  const hasAnc = dist !== "exponential";
  const k = hasAnc ? p + 1 : p;

  // Standardize non-intercept columns internally for numerical conditioning
  const hasIntercept = p > 0 && X.every(row => row[0] === 1);
  const startCol = hasIntercept ? 1 : 0;
  const colMeans = new Array(p).fill(0);
  const colScales = new Array(p).fill(1);
  const wSum = weights.reduce((a, b) => a + b, 0);

  for (let j = startCol; j < p; j++) {
    let mean = 0;
    for (let i = 0; i < n; i++) mean += weights[i] * X[i][j];
    mean /= wSum;
    colMeans[j] = mean;

    let vSum = 0;
    for (let i = 0; i < n; i++) {
      const d = X[i][j] - mean;
      vSum += weights[i] * d * d;
    }
    const sd = Math.sqrt(vSum / wSum);
    colScales[j] = sd > 1e-12 ? sd : 1;
  }

  const Xsc = X.map(row =>
    row.map((val, j) => (j < startCol ? val : (val - colMeans[j]) / colScales[j]))
  );
  const scaledData = { ...data, X: Xsc };

  // Also scale time for Gompertz so gamma*t stays O(1) during optimization
  const timeScale = dist === "gompertz"
    ? Math.max(1e-6, data.times.reduce((a, t) => Math.max(a, t), 0) / 5)
    : 1;
  const optData = dist === "gompertz"
    ? {
        ...scaledData,
        times: data.times.map(t => t / timeScale),
        startTimes: data.startTimes.map(t => t / timeScale)
      }
    : scaledData;

  let params = buildWarmStart(dist, optData);
  let cur = evaluateParametricLL(params, dist, optData, false);
  let converged = false;
  let iter = 0;
  let damp = 1e-6;

  for (iter = 1; iter <= maxIter; iter++) {
    let step = null;
    let tryDamp = damp;

    for (let att = 0; att < 12; att++) {
      const H = cloneMatrix(cur.info);
      for (let j = 0; j < k; j++) {
        H[j][j] += tryDamp * Math.max(1, Math.abs(H[j][j]));
      }
      const cand = solveLinear(H, cur.grad);
      if (cand && cand.every(Number.isFinite) && dot(cand, cur.grad) > 0) {
        step = cand;
        break;
      }
      tryDamp = tryDamp === 0 ? 1e-5 : tryDamp * 10;
    }

    if (!step) {
      // Steepest ascent fallback
      const gNorm = Math.sqrt(dot(cur.grad, cur.grad));
      if (gNorm < 1e-8) {
        converged = true;
        break;
      }
      step = cur.grad.map(g => g / Math.max(1, gNorm));
    }

    const maxStep = Math.max(...step.map(Math.abs));
    if (maxStep > 4) {
      const s = 4 / maxStep;
      for (let j = 0; j < k; j++) step[j] *= s;
    }

    let alpha = 1.0;
    let accepted = false;
    let nextParams = params;
    let nextEval = cur;

    for (let hs = 0; hs < 28; hs++) {
      const candP = params.map((v, j) => v + alpha * step[j]);
      if (hasAnc && dist !== "gompertz") {
        candP[p] = Math.min(10, Math.max(-10, candP[p]));
      }
      const candE = evaluateParametricLL(candP, dist, optData, false);
      if (Number.isFinite(candE.logLik) && candE.logLik >= cur.logLik - 1e-12) {
        nextParams = candP;
        nextEval = candE;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }

    const llDiff = Math.abs(nextEval.logLik - cur.logLik);
    const paramDiff = Math.max(...nextParams.map((v, j) => Math.abs(v - params[j])));
    const gradNorm = Math.max(...nextEval.grad.map(Math.abs));

    params = nextParams;
    cur = nextEval;
    damp = accepted ? Math.max(0, tryDamp * 0.2) : Math.max(1e-5, tryDamp * 10);

    if (llDiff < tol * (1 + Math.abs(cur.logLik)) && paramDiff < 1e-7 && gradNorm < 1e-5) {
      converged = true;
      break;
    }
    if (!accepted && llDiff < 1e-10) {
      converged = gradNorm < 1e-3;
      break;
    }
  }

  // Unscale parameters back to original covariate & time scales
  const origParams = new Array(k).fill(0);
  let interceptShift = 0;
  for (let j = startCol; j < p; j++) {
    origParams[j] = params[j] / colScales[j];
    interceptShift += origParams[j] * colMeans[j];
  }
  if (hasIntercept) {
    origParams[0] = params[0] - interceptShift;
    if (dist === "gompertz") {
      // h(t) = exp(eta_sc + gamma_sc * (t / timeScale)) / timeScale = exp((eta_sc - ln(timeScale)) + (gamma_sc/timeScale)*t)
      origParams[0] -= Math.log(timeScale);
    }
  }
  if (hasAnc) {
    origParams[p] = dist === "gompertz" ? params[p] / timeScale : params[p];
  }

  return { params: origParams, converged, iterations: iter };
}

/* ============================================================================
 * 4. PUBLIC FITTER, VCE, TYPE III EFFECTS & 5-DISTRIBUTION COMPARATOR
 * ========================================================================== */

/**
 * Fit Parametric Survival Regression Model (AFT or PH) with exact OIM/HC0/HC1/Cluster VCE,
 * Null Model comparison, Fit Criteria, Type III Effects, and Survival/Hazard curves.
 */
export function fitParametricSurvivalModel(dataset, options = {}) {
  const {
    distribution = "weibull",
    vceType = "oim",           // "oim" | "hc0" | "hc1" | "cluster"
    ciLevel = 0.95,
    colSubset = null,
    skipNull = false,
    skipCurves = false
  } = options;

  const dist = PARAMETRIC_DISTRIBUTIONS.some(d => d.id === distribution) ? distribution : "weibull";
  const distMeta = PARAMETRIC_DISTRIBUTIONS.find(d => d.id === dist);
  const hasAnc = distMeta.hasAncillary;

  const fullP = dataset.colNames.length;
  const activeCols = colSubset ? colSubset.slice() : Array.from({ length: fullP }, (_, j) => j);
  const p = activeCols.length;
  const k = hasAnc ? p + 1 : p;

  const Xsub = dataset.X.map(row => activeCols.map(j => row[j]));
  const activeNames = activeCols.map(j => dataset.colNames[j]);
  const subData = { ...dataset, X: Xsub, colNames: activeNames };

  const opt = optimizeParametricCore(dist, subData);
  const needScores = vceType === "hc0" || vceType === "hc1" || vceType === "cluster" || dataset.weightType === "pweight";
  const finalEval = evaluateParametricLL(opt.params, dist, subData, needScores);

  const { inv: vceModelRaw, singular: singularInfo } = safeInvertSymmetric(finalEval.info);
  const vceModel = vceModelRaw || zeros(k, k);

  // Determine effective VCE
  const effectiveVceType = vceType === "cluster" && dataset.clusterIndices
    ? "cluster"
    : (vceType === "hc0" || vceType === "hc1")
      ? vceType
      : (dataset.weightType === "pweight" ? "hc1" : "oim");

  let vce = vceModel;
  let numClusters = null;

  if ((effectiveVceType === "hc0" || effectiveVceType === "hc1" || effectiveVceType === "cluster") && finalEval.obsScores) {
    const meat = zeros(k, k);

    if (effectiveVceType === "cluster" && dataset.clusterIndices) {
      const M = dataset.clusterLevels.length;
      numClusters = M;
      const cSums = Array.from({ length: M }, () => new Array(k).fill(0));
      for (let i = 0; i < dataset.n; i++) {
        const ci = dataset.clusterIndices[i];
        const wi = dataset.weights[i];
        const si = finalEval.obsScores[i];
        for (let j = 0; j < k; j++) cSums[ci][j] += wi * si[j];
      }
      const scaleC = M > 1 ? M / (M - 1) : 1;
      for (let m = 0; m < M; m++) {
        const gm = cSums[m];
        for (let a = 0; a < k; a++) {
          for (let b = a; b < k; b++) {
            const val = scaleC * gm[a] * gm[b];
            meat[a][b] += val;
            if (b !== a) meat[b][a] += val;
          }
        }
      }
    } else {
      const nEff = dataset.weightType === "fweight" ? dataset.nWeighted : dataset.n;
      const scaleH = effectiveVceType === "hc1" && nEff > 1 ? nEff / (nEff - 1) : 1;
      for (let i = 0; i < dataset.n; i++) {
        const wi = dataset.weights[i];
        const mult = (dataset.weightType === "fweight" ? wi : wi * wi) * scaleH;
        const si = finalEval.obsScores[i];
        for (let a = 0; a < k; a++) {
          for (let b = a; b < k; b++) {
            const val = mult * si[a] * si[b];
            meat[a][b] += val;
            if (b !== a) meat[b][a] += val;
          }
        }
      }
    }

    vce = matMul(matMul(vceModel, meat), vceModel);
  }

  const se = Array.from({ length: k }, (_, j) => Math.sqrt(Math.max(0, vce[j][j])));
  const beta = opt.params.slice(0, p);
  const ancRaw = hasAnc ? opt.params[p] : null; // ln(sigma) for AFT; gamma for Gompertz

  // Null model (intercept-only) for LRT & Pseudo R^2
  let logLikNull = finalEval.logLik;
  let dfModel = 0;
  const hasIntercept = activeNames[0] === "(Intercept)";
  if (!skipNull && p > (hasIntercept ? 1 : 0)) {
    const nullX = Array.from({ length: dataset.n }, () => [1]);
    const nullData = { ...dataset, X: nullX, colNames: ["(Intercept)"] };
    const nullOpt = optimizeParametricCore(dist, nullData);
    const nullEv = evaluateParametricLL(nullOpt.params, dist, nullData, false);
    logLikNull = nullEv.logLik;
    dfModel = hasIntercept ? p - 1 : p;
  }

  const lrtStat = dfModel > 0 ? Math.max(0, 2 * (finalEval.logLik - logLikNull)) : 0;
  const lrt = { stat: lrtStat, df: dfModel, p: dfModel > 0 ? chiSquarePValue(lrtStat, dfModel) : null };

  // Global Wald test on non-intercept predictors
  let waldTest = { stat: 0, df: 0, p: null };
  const predStart = hasIntercept ? 1 : 0;
  if (p > predStart) {
    const bPred = beta.slice(predStart);
    const vPred = Array.from({ length: p - predStart }, (_, r) =>
      vce[r + predStart].slice(predStart, p)
    );
    const wRes = quadFormInverse(bPred, vPred);
    waldTest = { stat: wRes.stat, df: p - predStart, p: Number.isFinite(wRes.stat) ? chiSquarePValue(wRes.stat, p - predStart) : NaN };
  }

  // Fit criteria (T-scale)
  const nEff = dataset.nWeighted || dataset.n;
  const aic = -2 * finalEval.logLik + 2 * k;
  const aicc = nEff - k - 1 > 0 ? aic + (2 * k * (k + 1)) / (nEff - k - 1) : NaN;
  const bic = -2 * finalEval.logLik + k * Math.log(Math.max(nEff, 1));
  const mcfaddenR2 = dfModel > 0 && Math.abs(logLikNull) > 1e-12 ? 1 - finalEval.logLik / logLikNull : null;
  const coxSnellR2 = dfModel > 0 ? 1 - Math.exp(-lrtStat / Math.max(nEff, 1)) : null;

  // Build Parameter Estimate Rows
  const zCrit = normalQuantile(1 - (1 - ciLevel) / 2);
  const sigma = dist === "exponential" ? 1 : (dist !== "gompertz" ? Math.exp(ancRaw) : null);
  const shapeP = dist === "weibull" ? 1 / sigma : null;

  const parameterRows = [];
  const phParameterRows = []; // Weibull / Exponential PH conversion table

  for (let j = 0; j < p; j++) {
    const b = beta[j];
    const s = se[j];
    const z = s > 1e-15 ? b / s : NaN;
    const wald = Number.isFinite(z) ? z * z : NaN;
    const pVal = Number.isFinite(wald) ? chiSquarePValue(wald, 1) : NaN;
    const isInt = j === 0 && hasIntercept;
    const expB = isInt ? null : Math.exp(Math.min(700, Math.max(-700, b)));
    const expLow = isInt || !Number.isFinite(s) ? null : Math.exp(Math.min(700, Math.max(-700, b - zCrit * s)));
    const expHigh = isInt || !Number.isFinite(s) ? null : Math.exp(Math.min(700, Math.max(-700, b + zCrit * s)));

    parameterRows.push({
      term: activeNames[j],
      isIntercept: isInt,
      b,
      se: s,
      z,
      wald,
      df: 1,
      p: pVal,
      ratio: expB,         // Time Ratio (AFT) or Hazard Ratio (Gompertz PH)
      ciLow: expLow,
      ciHigh: expHigh,
      bCiLow: b - zCrit * s,
      bCiHigh: b + zCrit * s
    });

    // PH metric conversion for Weibull & Exponential
    if (dist === "weibull" && !isInt) {
      const bPh = -b * shapeP;
      const vBB = vce[j][j];
      const vBT = vce[j][p];
      const vTT = vce[p][p];
      const varPh = Math.max(0, shapeP * shapeP * (vBB - 2 * b * vBT + b * b * vTT));
      const sePh = Math.sqrt(varPh);
      const zPh = sePh > 1e-15 ? bPh / sePh : NaN;
      const pPh = Number.isFinite(zPh) ? chiSquarePValue(zPh * zPh, 1) : NaN;
      phParameterRows.push({
        term: activeNames[j],
        b: bPh,
        se: sePh,
        z: zPh,
        wald: Number.isFinite(zPh) ? zPh * zPh : NaN,
        df: 1,
        p: pPh,
        hr: Math.exp(Math.min(700, Math.max(-700, bPh))),
        ciLow: Math.exp(Math.min(700, Math.max(-700, bPh - zCrit * sePh))),
        ciHigh: Math.exp(Math.min(700, Math.max(-700, bPh + zCrit * sePh)))
      });
    } else if (dist === "exponential" && !isInt) {
      const bPh = -b;
      const sePh = s;
      const zPh = sePh > 1e-15 ? bPh / sePh : NaN;
      const pPh = Number.isFinite(zPh) ? chiSquarePValue(zPh * zPh, 1) : NaN;
      phParameterRows.push({
        term: activeNames[j],
        b: bPh,
        se: sePh,
        z: zPh,
        wald: Number.isFinite(zPh) ? zPh * zPh : NaN,
        df: 1,
        p: pPh,
        hr: Math.exp(Math.min(700, Math.max(-700, bPh))),
        ciLow: Math.exp(Math.min(700, Math.max(-700, bPh - zCrit * sePh))),
        ciHigh: Math.exp(Math.min(700, Math.max(-700, bPh + zCrit * sePh)))
      });
    }
  }

  // Ancillary parameter summary
  const ancillaryRows = [];
  if (dist === "weibull") {
    const seTheta = se[p];
    const pEst = 1 / sigma;
    const seP = pEst * seTheta;
    const seSigma = sigma * seTheta;
    ancillaryRows.push({
      parameter: "ln(σ) [Log Scale]",
      estimate: ancRaw,
      se: seTheta,
      ciLow: ancRaw - zCrit * seTheta,
      ciHigh: ancRaw + zCrit * seTheta
    });
    ancillaryRows.push({
      parameter: "Scale (σ)",
      estimate: sigma,
      se: seSigma,
      ciLow: Math.exp(ancRaw - zCrit * seTheta),
      ciHigh: Math.exp(ancRaw + zCrit * seTheta)
    });
    ancillaryRows.push({
      parameter: "Shape (p = 1/σ)",
      estimate: pEst,
      se: seP,
      ciLow: Math.exp(-(ancRaw + zCrit * seTheta)),
      ciHigh: Math.exp(-(ancRaw - zCrit * seTheta))
    });
  } else if (dist === "lognormal" || dist === "loglogistic") {
    const seTheta = se[p];
    const labelScale = dist === "loglogistic" ? "Scale (γ = σ)" : "Scale (σ)";
    ancillaryRows.push({
      parameter: "ln(σ) [Log Scale]",
      estimate: ancRaw,
      se: seTheta,
      ciLow: ancRaw - zCrit * seTheta,
      ciHigh: ancRaw + zCrit * seTheta
    });
    ancillaryRows.push({
      parameter: labelScale,
      estimate: sigma,
      se: sigma * seTheta,
      ciLow: Math.exp(ancRaw - zCrit * seTheta),
      ciHigh: Math.exp(ancRaw + zCrit * seTheta)
    });
  } else if (dist === "gompertz") {
    const seG = se[p];
    const zG = seG > 1e-15 ? ancRaw / seG : NaN;
    ancillaryRows.push({
      parameter: "Shape (γ)",
      estimate: ancRaw,
      se: seG,
      z: zG,
      p: Number.isFinite(zG) ? chiSquarePValue(zG * zG, 1) : NaN,
      ciLow: ancRaw - zCrit * seG,
      ciHigh: ancRaw + zCrit * seG
    });
  }

  // Compute linear predictors, Cox-Snell residuals, and survival/hazard curve at covariate means
  const linearPredictors = new Array(dataset.n);
  const riskScores = new Array(dataset.n); // higher = higher hazard (for Harrell's C-index)
  const coxSnellResiduals = new Array(dataset.n);
  let meanEta = 0;

  for (let i = 0; i < dataset.n; i++) {
    let eta = dataset.offsets[i];
    for (let j = 0; j < p; j++) eta += Xsub[i][j] * beta[j];
    linearPredictors[i] = eta;
    riskScores[i] = dist === "gompertz" ? eta : -eta;
    meanEta += (dataset.weights[i] / nEff) * eta;

    // Cox-Snell residual: H(t_i | X_i) - H(t_{0i} | X_i)
    coxSnellResiduals[i] = computeParametricCumHazard(dist, dataset.times[i], eta, ancRaw)
      - (dataset.hasLeftTruncation && dataset.startTimes[i] > 0
        ? computeParametricCumHazard(dist, dataset.startTimes[i], eta, ancRaw)
        : 0);
  }

  let curvePoints = null;
  if (!skipCurves) {
    const tMax = Math.max(...dataset.times);
    const tMin = Math.max(tMax * 1e-4, Math.min(...dataset.times.filter(t => t > 0)) * 0.5);
    const nGrid = 120;
    curvePoints = [];
    for (let g = 0; g <= nGrid; g++) {
      const t = g === 0 ? tMin : (tMax * g) / nGrid;
      const H = computeParametricCumHazard(dist, t, meanEta, ancRaw);
      const S = Math.exp(-Math.max(0, H));
      const h = computeParametricHazard(dist, t, meanEta, ancRaw);
      curvePoints.push({ time: t, surv: S, cumHaz: H, hazard: h });
    }
  }

  const warnings = [];
  if (!opt.converged) {
    warnings.push(`Parametric ${distMeta.label} MLE reached maximum iterations without strict convergence.`);
  }
  if (singularInfo) {
    warnings.push("Observed information matrix was near-singular; stabilized inverse applied.");
  }

  return {
    distribution: dist,
    distMeta,
    converged: opt.converged,
    iterations: opt.iterations,
    vceType: effectiveVceType,
    numClusters,
    p,
    k,
    colIndices: activeCols,
    colNames: activeNames,
    beta,
    ancillaryRaw: ancRaw,
    sigma,
    shapeP,
    se,
    vce,
    vceModel,
    logLik: finalEval.logLik,
    logLikNull,
    neg2LL: -2 * finalEval.logLik,
    lrt,
    waldTest,
    aic,
    aicc,
    bic,
    mcfaddenR2,
    coxSnellR2,
    parameterRows,
    phParameterRows,
    ancillaryRows,
    linearPredictors,
    riskScores,
    meanEta,
    coxSnellResiduals,
    curvePoints,
    warnings
  };
}

/**
 * Evaluate cumulative hazard H(t | eta, ancRaw) for any of the 5 parametric distributions.
 */
export function computeParametricCumHazard(dist, t, eta, ancRaw) {
  if (t <= 0) return 0;
  if (dist === "gompertz") {
    const kObj = gompertzK(t, ancRaw);
    return Math.exp(Math.min(300, Math.max(-300, eta))) * kObj.K;
  }
  const sigma = dist === "exponential" ? 1 : Math.exp(ancRaw);
  const z = (Math.log(t) - eta) / sigma;
  const kr = evalAftKernel(dist, z, false);
  return Math.max(0, -kr.g);
}

/**
 * Evaluate instantaneous hazard h(t | eta, ancRaw) for any of the 5 parametric distributions.
 */
export function computeParametricHazard(dist, t, eta, ancRaw) {
  if (t <= 0) return 0;
  if (dist === "gompertz") {
    return Math.exp(Math.min(300, Math.max(-300, eta + ancRaw * t)));
  }
  const sigma = dist === "exponential" ? 1 : Math.exp(ancRaw);
  const z = (Math.log(t) - eta) / sigma;
  if (dist === "weibull" || dist === "exponential") {
    return (1 / (sigma * t)) * Math.exp(Math.min(300, Math.max(-300, z)));
  }
  if (dist === "loglogistic") {
    return sigmoid(z) / (sigma * t);
  }
  if (dist === "lognormal") {
    const sfInfo = normalSurvivalLogDerivs(z);
    const lam = -sfInfo.d1;
    return lam / (sigma * t);
  }
  return 0;
}

/**
 * Type III Model Effects (Wald & LR) for Parametric Survival Models.
 */
export function computeParametricTypeIIIEffects(dataset, fullFit, includeLR = true) {
  const activeSet = new Set(fullFit.colIndices);
  const oldToFitIdx = new Map(fullFit.colIndices.map((c, idx) => [c, idx]));
  const rows = [];

  for (const tm of dataset.termMeta) {
    if (tm.isIntercept) continue;
    const fitIdx = tm.colIndices.filter(c => activeSet.has(c)).map(c => oldToFitIdx.get(c));
    if (fitIdx.length === 0) continue;

    const df = fitIdx.length;
    const bSub = fitIdx.map(i => fullFit.beta[i]);
    const vSub = fitIdx.map(r => fitIdx.map(c => fullFit.vce[r][c]));
    const wRes = quadFormInverse(bSub, vSub);
    const waldP = Number.isFinite(wRes.stat) ? chiSquarePValue(wRes.stat, df) : NaN;

    let lrChiSq = null;
    let lrP = null;
    if (includeLR) {
      const dropSet = new Set(tm.colIndices);
      const reducedCols = fullFit.colIndices.filter(c => !dropSet.has(c));
      const redFit = fitParametricSurvivalModel(dataset, {
        distribution: fullFit.distribution,
        vceType: "oim",
        colSubset: reducedCols,
        skipNull: true,
        skipCurves: true
      });
      lrChiSq = Math.max(0, 2 * (fullFit.logLik - redFit.logLik));
      lrP = chiSquarePValue(lrChiSq, df);
    }

    rows.push({
      term: tm.label,
      df,
      waldChiSq: wRes.stat,
      waldP,
      lrChiSq,
      lrP
    });
  }

  return rows;
}

/**
 * Fit and compare all 5 parametric survival distributions (ranked by AIC with Akaike weights).
 */
export function compareAllParametricDistributions(dataset, primaryFit = null) {
  const rows = [];
  for (const dm of PARAMETRIC_DISTRIBUTIONS) {
    const fit = primaryFit && primaryFit.distribution === dm.id
      ? primaryFit
      : fitParametricSurvivalModel(dataset, {
          distribution: dm.id,
          vceType: "oim",
          skipNull: true,
          skipCurves: true
        });
    rows.push({
      distribution: dm.id,
      label: dm.label,
      metric: dm.metric,
      k: fit.k,
      logLik: fit.logLik,
      aic: fit.aic,
      aicc: fit.aicc,
      bic: fit.bic,
      converged: fit.converged
    });
  }

  const validAics = rows.filter(r => Number.isFinite(r.aic)).map(r => r.aic);
  const minAic = validAics.length > 0 ? Math.min(...validAics) : NaN;
  const validBics = rows.filter(r => Number.isFinite(r.bic)).map(r => r.bic);
  const minBic = validBics.length > 0 ? Math.min(...validBics) : NaN;

  let weightSum = 0;
  for (const r of rows) {
    r.deltaAic = Number.isFinite(r.aic) && Number.isFinite(minAic) ? r.aic - minAic : NaN;
    r.deltaBic = Number.isFinite(r.bic) && Number.isFinite(minBic) ? r.bic - minBic : NaN;
    r.rawW = Number.isFinite(r.deltaAic) ? Math.exp(-0.5 * Math.min(700, r.deltaAic)) : 0;
    weightSum += r.rawW;
  }
  for (const r of rows) {
    r.akaikeWeight = weightSum > 0 ? r.rawW / weightSum : NaN;
    delete r.rawW;
  }

  rows.sort((a, b) => (a.aic ?? Infinity) - (b.aic ?? Infinity));
  rows.forEach((r, idx) => { r.rank = idx + 1; });
  return rows;
}
