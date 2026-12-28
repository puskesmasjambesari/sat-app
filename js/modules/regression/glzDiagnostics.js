/**
 * js/modules/regression/glzDiagnostics.js
 * Diagnostics, Specification Tests, Residuals, & Vector SVG Plots for SAT GLMz
 *
 * Parity targets:
 *  - IBM SPSS GENLIN (GoF, Omnibus, LM Test for fixed scale/NB, Likelihood Residuals)
 *  - STATA (nbreg LR boundary test alpha=0, Pregibon linktest, Cook's D)
 *  - R (Dunn-Smyth Randomized Quantile Residuals, QAIC/QAICc, Deviance R^2)
 *  - Python statsmodels (Anscombe Residuals)
 */

import {
  transpose,
  matMul,
  matVecMul,
  invertMatrix
} from "../../core/math/linalg.js";
import {
  logGamma,
  regularizedGammaP,
  regularizedIncompleteBeta,
  normalCDF,
  normalQuantile,
  chiSquarePValue,
  studentTPValueTwoTailed,
  studentTQuantile,
  fPValue
} from "../../core/math/distributions.js";
import { createSeededRNG } from "../../core/math/optimizers.js";
import {
  GLZ_DISTRIBUTIONS,
  GLZ_LINKS,
  digamma,
  trigamma,
  computeLogLikelihood,
  fitGlzModel,
  computeGlzVce
} from "./glzCore.js";

/* ============================================================================
 * 1. GOODNESS OF FIT, INFORMATION CRITERIA & PSEUDO R-SQUARED
 * ========================================================================== */

/**
 * Computes SPSS GENLIN Goodness of Fit table, QAIC/QAICc (when quasi-scaled),
 * and comprehensive Pseudo R-squared measures.
 */
export function computeGoodnessOfFit(dataset, fullFit, nullFit, options = {}) {
  const { nEff } = dataset;
  const {
    deviance,
    scaledDeviance,
    pearson,
    scaledPearson,
    dfResid,
    llFull,
    llSelected,
    llType,
    kParams,
    phi,
    scaleMethod,
    distribution
  } = fullFit;

  const isQuasi = scaleMethod === "deviance" || scaleMethod === "pearson";

  // Standard Information Criteria (SPSS GENLIN formulas)
  const aic = -2 * llSelected + 2 * kParams;
  const denomAicc = Math.max(nEff - kParams - 1, 1);
  const aicc = aic + (2 * kParams * (kParams + 1)) / denomAicc;
  const bic = -2 * llSelected + kParams * Math.log(Math.max(nEff, 1));
  const caic = -2 * llSelected + kParams * (Math.log(Math.max(nEff, 1)) + 1);

  // Quasi-AIC / QAICc (Burnham & Anderson, 2002) when overdispersion scale is estimated via Deviance/df or Pearson/df
  let qaic = null;
  let qaicc = null;
  if (isQuasi && (distribution === "poisson" || distribution === "binomial" || distribution === "negbin")) {
    const llUnit = computeLogLikelihood(dataset, fullFit.mu, distribution, 1.0, fullFit.aux, "full");
    const kQ = kParams + 1; // +1 for estimated dispersion c-hat
    qaic = -2 * (llUnit / Math.max(phi, 1e-12)) + 2 * kQ;
    const dQ = Math.max(nEff - kQ - 1, 1);
    qaicc = qaic + (2 * kQ * (kQ + 1)) / dQ;
  }

  // Pseudo R-squared
  const devNull = nullFit.deviance;
  const llNull = nullFit.llFull;
  const devianceR2 = devNull > 1e-12 ? Math.max(0, 1 - deviance / devNull) : NaN;

  // McFadden & Nagelkerke are only strictly bounded when LL_null < 0 (discrete/negative log-density)
  const llDiff = Math.max(0, llFull - llNull);
  const mcfadden = llNull < -1e-12 ? 1 - llFull / llNull : NaN;
  const kPred = Math.max(fullFit.rank - nullFit.rank, 0);
  const mcfaddenAdj = llNull < -1e-12 ? 1 - (llFull - kPred) / llNull : NaN;
  const coxSnell = 1 - Math.exp((-2 * llDiff) / Math.max(nEff, 1));
  const maxCoxSnell = llNull < -1e-12 ? 1 - Math.exp((2 * llNull) / Math.max(nEff, 1)) : NaN;
  const nagelkerke = Number.isFinite(maxCoxSnell) && maxCoxSnell > 1e-12
    ? Math.min(1, coxSnell / maxCoxSnell)
    : NaN;

  // Efron / Weighted Squared Correlation R^2 = Corr(y, mu)^2
  let wSum = 0;
  let wy = 0;
  let wm = 0;
  for (let i = 0; i < dataset.n; i++) {
    const w = dataset.obsWeights[i] * dataset.trials[i];
    wSum += w;
    wy += w * dataset.y[i];
    wm += w * fullFit.mu[i];
  }
  const meanY = wSum > 0 ? wy / wSum : 0;
  const meanM = wSum > 0 ? wm / wSum : 0;
  let sYY = 0;
  let sMM = 0;
  let sYM = 0;
  for (let i = 0; i < dataset.n; i++) {
    const w = dataset.obsWeights[i] * dataset.trials[i];
    const dy = dataset.y[i] - meanY;
    const dm = fullFit.mu[i] - meanM;
    sYY += w * dy * dy;
    sMM += w * dm * dm;
    sYM += w * dy * dm;
  }
  const corrSqR2 = sYY > 1e-15 && sMM > 1e-15 ? (sYM * sYM) / (sYY * sMM) : NaN;

  return {
    criteria: [
      { criterion: "Deviance", value: deviance, df: dfResid, valuePerDf: deviance / dfResid },
      { criterion: "Scaled Deviance", value: scaledDeviance, df: dfResid, valuePerDf: scaledDeviance / dfResid },
      { criterion: "Pearson Chi-Square", value: pearson, df: dfResid, valuePerDf: pearson / dfResid },
      { criterion: "Scaled Pearson Chi-Square", value: scaledPearson, df: dfResid, valuePerDf: scaledPearson / dfResid },
      { criterion: llType === "kernel" ? "Log Likelihood (Kernel)" : "Log Likelihood (Full)", value: llSelected, df: null, valuePerDf: null },
      { criterion: "Akaike's Information Criterion (AIC)", value: aic, df: null, valuePerDf: null },
      { criterion: "Finite Sample Corrected AIC (AICc)", value: aicc, df: null, valuePerDf: null },
      { criterion: "Bayesian Information Criterion (BIC)", value: bic, df: null, valuePerDf: null },
      { criterion: "Consistent AIC (CAIC)", value: caic, df: null, valuePerDf: null },
      ...(qaic !== null ? [
        { criterion: "Quasi-AIC (QAIC)", value: qaic, df: null, valuePerDf: null },
        { criterion: "Finite Sample Corrected QAIC (QAICc)", value: qaicc, df: null, valuePerDf: null }
      ] : [])
    ],
    summary: {
      deviance,
      scaledDeviance,
      pearson,
      scaledPearson,
      dfResid,
      llFull,
      llSelected,
      aic,
      aicc,
      bic,
      caic,
      qaic,
      qaicc
    },
    pseudoR2: {
      devianceR2,
      mcfadden,
      mcfaddenAdj,
      coxSnell,
      nagelkerke,
      corrSqR2
    }
  };
}

/**
 * Computes Omnibus Likelihood Ratio Test and Omnibus Wald Test (comparing fitted model vs. null model).
 */
export function computeOmnibusTest(dataset, fullFit, nullFit, vceResult, options = {}) {
  const { smallSample = false } = options;
  const df = Math.max(fullFit.rank - nullFit.rank, 0);

  // Full MLE LRT when scale/NB is MLE, else scaled deviance difference
  let lrChi = 0;
  if (fullFit.scaleMethod === "mle" || (fullFit.distribution === "negbin" && fullFit.nbMethod === "mle")) {
    lrChi = Math.max(0, 2 * (fullFit.llFull - nullFit.llFull));
  } else {
    lrChi = Math.max(0, (nullFit.deviance - fullFit.deviance) / Math.max(fullFit.phi, 1e-12));
  }
  const lrP = df > 0 ? chiSquarePValue(lrChi, df) : NaN;

  // Omnibus Wald test on all non-intercept active parameters (or all active parameters if no intercept)
  const testPositions = [];
  fullFit.keptIndices.forEach((cIdx, pos) => {
    if (!dataset.includeIntercept || !dataset.colMeta[cIdx].isIntercept) {
      testPositions.push(pos);
    }
  });

  let waldStat = NaN;
  let waldP = NaN;
  const waldDf = testPositions.length;
  if (waldDf > 0 && vceResult.cov.length > 0) {
    const bSub = testPositions.map((pos) => fullFit.beta[pos]);
    const vSub = testPositions.map((r) => testPositions.map((c) => vceResult.cov[r][c]));
    const invV = invertMatrix(vSub);
    if (invV && invV.every((row) => row.every((v) => Number.isFinite(v)))) {
      const tmp = matVecMul(invV, bSub);
      let w = 0;
      for (let i = 0; i < waldDf; i++) w += bSub[i] * tmp[i];
      w = Math.max(0, w);
      if (smallSample) {
        waldStat = w / waldDf;
        waldP = fPValue(waldStat, waldDf, fullFit.dfResid);
      } else {
        waldStat = w;
        waldP = chiSquarePValue(w, waldDf);
      }
    }
  }

  return {
    lrChi,
    lrDf: df,
    lrP,
    waldStat,
    waldDf,
    waldDf2: smallSample ? fullFit.dfResid : null,
    waldP,
    smallSample
  };
}

/* ============================================================================
 * 2. OVERDISPERSION TESTS & SPSS LAGRANGE MULTIPLIER TESTS
 * ========================================================================== */

/**
 * Computes distribution-appropriate Dispersion & Lagrange Multiplier tests:
 *  - Poisson: Cameron-Trivedi (1990) NB2 regression test + Dean-Lawless (1989) score test
 *  - Negative Binomial: STATA nbreg LR boundary test (alpha = 0) + SPSS LM test if alpha fixed
 *  - Normal / Gamma / Inverse Gaussian (with Fixed scale): SPSS GENLIN LM test for scale = phi_0
 */
export function computeOverdispersionAndLmTests(dataset, fullFit, options = {}) {
  const { n, y, obsWeights, weightType } = dataset;
  const { distribution, link, mu, phi, dfResid, scaleMethod, nbMethod, nbAlpha } = fullFit;
  const rows = [];

  // 1. Poisson Overdispersion Tests
  if (distribution === "poisson") {
    // Cameron & Trivedi (1990) auxiliary OLS without intercept: z_i = ((y_i - mu_i)^2 - y_i) / mu_i on mu_i
    let num = 0;
    let den = 0;
    const zVec = new Array(n);
    for (let i = 0; i < n; i++) {
      const mi = Math.max(mu[i], 1e-10);
      const err = y[i] - mi;
      const zi = (err * err - y[i]) / mi;
      zVec[i] = zi;
      const wi = obsWeights[i];
      num += wi * mi * zi;
      den += wi * mi * mi;
    }
    const alphaHat = den > 1e-15 ? num / den : 0;
    let rss = 0;
    for (let i = 0; i < n; i++) {
      const resid = zVec[i] - alphaHat * mu[i];
      rss += obsWeights[i] * resid * resid;
    }
    const s2 = rss / Math.max(dataset.nEff - 1, 1);
    const seAlpha = den > 1e-15 ? Math.sqrt(Math.max(s2 / den, 0)) : NaN;
    const tStat = seAlpha > 1e-15 ? alphaHat / seAlpha : NaN;
    const pTwo = studentTPValueTwoTailed(tStat, Math.max(dataset.nEff - 1, 1));
    const pOneOver = Number.isFinite(tStat)
      ? (tStat >= 0 ? 0.5 * pTwo : 1 - 0.5 * pTwo)
      : NaN;

    rows.push({
      test: "Cameron-Trivedi Overdispersion Test (NB2: alpha = 0)",
      estimate: alphaHat,
      se: seAlpha,
      statName: "t",
      stat: tStat,
      df: Math.max(dataset.nEff - 1, 1),
      pOneSided: pOneOver,
      pTwoSided: pTwo
    });

    // Dean & Lawless (1989) Score Test P_B
    let dlNum = 0;
    let dlDen = 0;
    for (let i = 0; i < n; i++) {
      const wi = obsWeights[i];
      const mi = Math.max(mu[i], 1e-10);
      const err = y[i] - mi;
      dlNum += wi * (err * err - y[i]);
      dlDen += wi * mi * mi;
    }
    const pbStat = dlDen > 1e-15 ? dlNum / Math.sqrt(2 * dlDen) : NaN;
    const pbPOne = Number.isFinite(pbStat) ? 1 - normalCDF(pbStat) : NaN;
    const pbPTwo = Number.isFinite(pbStat) ? 2 * (1 - normalCDF(Math.abs(pbStat))) : NaN;

    rows.push({
      test: "Dean-Lawless Score Test (Overdispersion)",
      estimate: fullFit.pearson / dfResid,
      se: null,
      statName: "z",
      stat: pbStat,
      df: null,
      pOneSided: pbPOne,
      pTwoSided: pbPTwo
    });
  }

  // 2. Negative Binomial LR Boundary Test (alpha = 0) & Fixed-alpha LM Test
  if (distribution === "negbin") {
    if (link !== "nbcanonical") {
      const poisFit = fitGlzModel(dataset, {
        ...options,
        distribution: "poisson",
        link,
        scaleMethod: "fixed",
        fixedScale: 1.0
      });
      const llNbUnit = computeLogLikelihood(dataset, mu, "negbin", 1.0, fullFit.aux, "full");
      const llPoisUnit = computeLogLikelihood(dataset, poisFit.mu, "poisson", 1.0, {}, "full");
      const lrChibar = Math.max(0, 2 * (llNbUnit - llPoisUnit));
      // Exact 50:50 mixture of chi2(0) and chi2(1) per Self & Liang (1987) / STATA nbreg
      const pBoundary = lrChibar <= 1e-10 ? 1.0 : 0.5 * chiSquarePValue(lrChibar, 1);

      rows.push({
        test: "Likelihood-Ratio Test of alpha = 0 (NB2 vs. Poisson)",
        estimate: nbAlpha,
        se: fullFit.nbAlphaSe,
        statName: "chibar2(01)",
        stat: lrChibar,
        df: 1,
        pOneSided: pBoundary,
        pTwoSided: null
      });
    }

    if (nbMethod === "fixed" && nbAlpha > 1e-8) {
      // SPSS GENLIN Lagrange Multiplier Test for fixed NB alpha
      const r = 1 / nbAlpha;
      let d1r = 0;
      let d2r = 0;
      for (let i = 0; i < n; i++) {
        const w = obsWeights[i] / Math.max(phi, 1e-12);
        const yi = y[i];
        const mi = Math.max(mu[i], 1e-12);
        const yr = yi + r;
        const mr = mi + r;
        d1r += w * (digamma(yr) - digamma(r) + Math.log(r / mr) + 1 - yr / mr);
        d2r += w * (trigamma(yr) - trigamma(r) + 1 / r - 2 / mr + yr / (mr * mr));
      }
      // Score wrt alpha: U_alpha = -r^2 * d1r; Info I_alpha = -r^4 * d2r
      const uAlpha = -(r * r) * d1r;
      const infoAlpha = Math.max(-(r * r * r * r) * d2r, 1e-12);
      const lmChi = (uAlpha * uAlpha) / infoAlpha;

      rows.push({
        test: `Lagrange Multiplier Test (Fixed NB alpha = ${nbAlpha.toFixed(3)})`,
        estimate: nbAlpha,
        se: null,
        statName: "LM Chi-Square",
        stat: lmChi,
        df: 1,
        pOneSided: null,
        pTwoSided: chiSquarePValue(lmChi, 1)
      });
    }
  }

  // 3. SPSS GENLIN Lagrange Multiplier Test for Fixed Scale Parameter (Normal / Gamma / InvGauss)
  if (scaleMethod === "fixed" && (distribution === "normal" || distribution === "gamma" || distribution === "invgauss")) {
    let uPhi = 0;
    let infoPhi = 0;
    const safePhi = Math.max(phi, 1e-12);

    if (distribution === "normal" || distribution === "invgauss") {
      // ell = sum mult * (-0.5 ln(phi_eff) - d_i / (2 phi_eff))
      // d ell / d phi = -0.5 * sum(mult)/phi + D / (2 phi^2); E[-d2ell/dphi2] = sum(mult) / (2 phi^2)
      const nMult = weightType === "scale" ? n : dataset.sumWeights;
      uPhi = -nMult / (2 * safePhi) + fullFit.deviance / (2 * safePhi * safePhi);
      infoPhi = nMult / (2 * safePhi * safePhi);
    } else if (distribution === "gamma") {
      for (let i = 0; i < n; i++) {
        const wi = obsWeights[i];
        const effPhi = weightType === "scale" ? safePhi / wi : safePhi;
        const mult = weightType === "scale" ? 1 : wi;
        const nu = 1 / effPhi;
        const ys = Math.max(y[i], 1e-12);
        const mi = Math.max(mu[i], 1e-12);
        const d1Nu = Math.log(nu) + 1 - digamma(nu) + Math.log(ys / mi) - ys / mi;
        // d nu / d phi = -nu / phi
        uPhi += mult * (-nu / safePhi) * d1Nu;
        infoPhi += mult * (nu * nu / (safePhi * safePhi)) * (trigamma(nu) - 1 / nu);
      }
    }

    if (infoPhi > 1e-12) {
      const lmChi = (uPhi * uPhi) / infoPhi;
      rows.push({
        test: `Lagrange Multiplier Test (Fixed Scale phi = ${phi.toFixed(3)})`,
        estimate: phi,
        se: null,
        statName: "LM Chi-Square",
        stat: lmChi,
        df: 1,
        pOneSided: null,
        pTwoSided: chiSquarePValue(lmChi, 1)
      });
    }
  }

  return rows;
}

/* ============================================================================
 * 3. PREGIBON LINK TEST (STATA linktest)
 * ========================================================================== */

/**
 * Fits auxiliary GLM: g(E[Y]) = b0 + b1 * _hat + b2 * _hat^2 (+ offset).
 * Significant _hatsq indicates link misspecification or omitted predictors.
 */
export function computePregibonLinkTest(dataset, fullFit, vceResult, options = {}) {
  const { n, offset } = dataset;
  const { eta } = fullFit;

  const hat = new Array(n);
  const hatSq = new Array(n);
  for (let i = 0; i < n; i++) {
    const h = eta[i] - offset[i];
    hat[i] = h;
    hatSq[i] = h * h;
  }

  // Check variation of _hat
  let minH = Infinity;
  let maxH = -Infinity;
  for (let i = 0; i < n; i++) {
    if (hat[i] < minH) minH = hat[i];
    if (hat[i] > maxH) maxH = hat[i];
  }
  if (maxH - minH < 1e-9) return null;

  const Xaux = Array.from({ length: n }, (_, i) => [1, hat[i], hatSq[i]]);
  const auxDs = {
    ...dataset,
    X: Xaux,
    pFull: 3,
    includeIntercept: true,
    colMeta: [
      { index: 0, termKey: "(Intercept)", termLabel: "(Intercept)", paramLabel: "(Intercept)", isIntercept: true, vars: [] },
      { index: 1, termKey: "_hat", termLabel: "_hat", paramLabel: "_hat (Linear Predictor)", isIntercept: false, vars: ["_hat"] },
      { index: 2, termKey: "_hatsq", termLabel: "_hatsq", paramLabel: "_hatsq (Squared Predictor)", isIntercept: false, vars: ["_hatsq"] }
    ],
    termSpecs: [
      { key: "(Intercept)", label: "(Intercept)", vars: [], isIntercept: true, colIndices: [0] },
      { key: "_hat", label: "_hat", vars: ["_hat"], isIntercept: false, colIndices: [1] },
      { key: "_hatsq", label: "_hatsq", vars: ["_hatsq"], isIntercept: false, colIndices: [2] }
    ]
  };

  const auxFit = fitGlzModel(auxDs, {
    ...options,
    nbMethod: "fixed",
    nbFixedAlpha: fullFit.nbAlpha ?? (options.nbFixedAlpha ?? 1.0)
  });
  const auxVce = computeGlzVce(auxDs, auxFit, vceResult.vceType);
  const smallSample = Boolean(options.smallSample);
  const dfResid = auxFit.dfResid;
  const colToPos = new Map();
  auxFit.keptIndices.forEach((cIdx, pos) => colToPos.set(cIdx, pos));

  const rows = [];
  for (let c = 0; c < 3; c++) {
    const pos = colToPos.get(c);
    if (pos === undefined) {
      rows.push({
        term: auxDs.colMeta[c].paramLabel,
        b: 0,
        se: null,
        stat: null,
        p: null
      });
      continue;
    }
    const b = auxFit.beta[pos];
    const se = Math.sqrt(Math.max(auxVce.cov[pos][pos], 0));
    const z = se > 1e-15 ? b / se : NaN;
    const p = smallSample ? studentTPValueTwoTailed(z, dfResid) : chiSquarePValue(z * z, 1);
    rows.push({
      term: auxDs.colMeta[c].paramLabel,
      b,
      se,
      stat: z,
      p
    });
  }

  return {
    rows,
    converged: auxFit.converged,
    smallSample,
    dfResid
  };
}

/* ============================================================================
 * 4. CASEWISE PREDICTIONS, 8 RESIDUAL TYPES, LEVERAGE & COOK'S DISTANCE
 * ========================================================================== */

/**
 * Helper: 5-point Gauss-Legendre quadrature for NB2 Anscombe residual integral
 * int_{mu}^{y} (t + alpha * t^2)^(-1/3) dt
 */
function nbAnscombeIntegral(mu, y, alpha) {
  if (Math.abs(y - mu) < 1e-12) return 0;
  const nodes = [-0.906179845938664, -0.538469310105683, 0, 0.538469310105683, 0.906179845938664];
  const weights = [0.236926885056189, 0.478628670499366, 0.568888888888889, 0.478628670499366, 0.236926885056189];
  const mid = 0.5 * (y + mu);
  const half = 0.5 * (y - mu);
  let acc = 0;
  for (let k = 0; k < 5; k++) {
    const t = Math.max(mid + half * nodes[k], 1e-12);
    acc += weights[k] * Math.pow(t + alpha * t * t, -1 / 3);
  }
  return half * acc;
}

const BETA_TWO_THIRDS = Math.exp(2 * logGamma(2 / 3) - logGamma(4 / 3));

/**
 * Computes Anscombe variance-stabilizing residual for each GLM family.
 */
function computeAnscombeResidual(y, mu, mTrials, distId, aux) {
  const m = Math.max(mu, 1e-12);
  if (distId === "normal") return y - mu;
  if (distId === "poisson") {
    return (1.5 * (Math.pow(Math.max(y, 0), 2 / 3) - Math.pow(m, 2 / 3))) / Math.pow(m, 1 / 6);
  }
  if (distId === "gamma") {
    const ys = Math.max(y, 1e-12);
    return (3 * (Math.pow(ys, 1 / 3) - Math.pow(m, 1 / 3))) / Math.pow(m, 1 / 3);
  }
  if (distId === "invgauss") {
    const ys = Math.max(y, 1e-12);
    return (Math.log(ys) - Math.log(m)) / Math.sqrt(m);
  }
  if (distId === "binomial") {
    const mb = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
    const yb = Math.min(Math.max(y, 0), 1);
    const ay = BETA_TWO_THIRDS * regularizedIncompleteBeta(yb, 2 / 3, 2 / 3);
    const am = BETA_TWO_THIRDS * regularizedIncompleteBeta(mb, 2 / 3, 2 / 3);
    return Math.sqrt(mTrials) * (ay - am) / Math.pow(mb * (1 - mb), 1 / 6);
  }
  if (distId === "negbin") {
    const a = Math.max(aux.nbAlpha ?? 1.0, 0);
    if (a <= 1e-8) {
      return (1.5 * (Math.pow(Math.max(y, 0), 2 / 3) - Math.pow(m, 2 / 3))) / Math.pow(m, 1 / 6);
    }
    const integ = nbAnscombeIntegral(m, Math.max(y, 0), a);
    return integ / Math.pow(m + a * m * m, 1 / 6);
  }
  if (distId === "tweedie") {
    const p = aux.tweediePower ?? 1.5;
    const expnt = 1 - p / 3;
    return ((Math.pow(Math.max(y, 0), expnt) - Math.pow(m, expnt)) / expnt) / Math.pow(m, p / 6);
  }
  return y - mu;
}

/**
 * Computes exact Dunn & Smyth (1996) Randomized Quantile Residual using seeded RNG.
 */
function computeQuantileResidual(y, ev, tr, mu, phiEff, distId, aux, rng) {
  const clampU = (u) => Math.min(Math.max(u, 1e-12), 1 - 1e-12);

  if (distId === "normal") {
    return (y - mu) / Math.sqrt(Math.max(phiEff, 1e-12));
  }

  if (distId === "gamma") {
    const nu = 1 / Math.max(phiEff, 1e-12);
    const u = regularizedGammaP(nu, (nu * Math.max(y, 1e-12)) / Math.max(mu, 1e-12));
    return normalQuantile(clampU(u));
  }

  if (distId === "invgauss") {
    const lam = 1 / Math.max(phiEff, 1e-12);
    const ys = Math.max(y, 1e-12);
    const ms = Math.max(mu, 1e-12);
    const s = Math.sqrt(lam / ys);
    const term1 = normalCDF(s * (ys / ms - 1));
    const logExp = (2 * lam) / ms;
    const z2 = -s * (ys / ms + 1);
    let term2 = 0;
    if (logExp < 600) {
      term2 = Math.exp(logExp) * normalCDF(z2);
    } else if (z2 < -5) {
      // Mill's ratio tail approximation: exp(logExp) * Phi(z2) ~ exp(logExp - z2^2/2) / (-z2 * sqrt(2pi))
      const logT2 = logExp - 0.5 * z2 * z2 - Math.log(-z2 * Math.sqrt(2 * Math.PI));
      term2 = logT2 > -700 ? Math.exp(logT2) : 0;
    }
    return normalQuantile(clampU(term1 + term2));
  }

  if (distId === "poisson") {
    const k = Math.max(0, Math.round(y));
    const m = Math.max(mu, 1e-12);
    const fHi = 1 - regularizedGammaP(k + 1, m);
    const fLo = k > 0 ? 1 - regularizedGammaP(k, m) : 0;
    const u = fLo + rng() * Math.max(fHi - fLo, 0);
    return normalQuantile(clampU(u));
  }

  if (distId === "binomial") {
    const mTrials = Math.max(1, Math.round(tr));
    const k = Math.max(0, Math.min(mTrials, Math.round(ev)));
    const p = Math.min(Math.max(mu, 1e-12), 1 - 1e-12);
    const fHi = k >= mTrials ? 1.0 : 1 - regularizedIncompleteBeta(p, k + 1, mTrials - k);
    const fLo = k <= 0 ? 0.0 : 1 - regularizedIncompleteBeta(p, k, mTrials - k + 1);
    const u = fLo + rng() * Math.max(fHi - fLo, 0);
    return normalQuantile(clampU(u));
  }

  if (distId === "negbin") {
    const k = Math.max(0, Math.round(y));
    const m = Math.max(mu, 1e-12);
    const a = Math.max(aux.nbAlpha ?? 1.0, 1e-8);
    if (a <= 1e-7) {
      const fHi = 1 - regularizedGammaP(k + 1, m);
      const fLo = k > 0 ? 1 - regularizedGammaP(k, m) : 0;
      const u = fLo + rng() * Math.max(fHi - fLo, 0);
      return normalQuantile(clampU(u));
    }
    const r = 1 / a;
    const pNb = r / (r + m);
    const fHi = regularizedIncompleteBeta(pNb, r, k + 1);
    const fLo = k > 0 ? regularizedIncompleteBeta(pNb, r, k) : 0;
    const u = fLo + rng() * Math.max(fHi - fLo, 0);
    return normalQuantile(clampU(u));
  }

  if (distId === "tweedie") {
    const p = aux.tweediePower ?? 1.5;
    const m = Math.max(mu, 1e-12);
    const safePhi = Math.max(phiEff, 1e-12);
    const lambda = Math.pow(m, 2 - p) / (safePhi * (2 - p));
    const pZero = Math.exp(-lambda);
    if (y <= 0) {
      const u = rng() * pZero;
      return normalQuantile(clampU(u));
    }
    const alphaG = (2 - p) / (p - 1);
    const betaG = safePhi * (p - 1) * Math.pow(m, p - 1);
    const yScaled = y / Math.max(betaG, 1e-12);
    const jCenter = Math.max(1, Math.round(lambda));
    const halfSpan = Math.min(250, Math.max(30, Math.ceil(8 * Math.sqrt(lambda))));
    const jStart = Math.max(1, jCenter - halfSpan);
    const jEnd = jCenter + halfSpan;
    let cdf = pZero;
    for (let j = jStart; j <= jEnd; j++) {
      const logPois = -lambda + j * Math.log(Math.max(lambda, 1e-15)) - logGamma(j + 1);
      if (logPois < -35) continue;
      cdf += Math.exp(logPois) * regularizedGammaP(j * alphaG, yScaled);
    }
    return normalQuantile(clampU(cdf));
  }

  return 0;
}

/**
 * Computes complete Casewise Predictions, Residuals, Leverage, and Cook's Distance.
 */
export function computeCasewiseDiagnostics(dataset, fullFit, vceResult, options = {}) {
  const {
    ciLevel = 95,
    smallSample = false,
    outlierThreshold = 2.5
  } = options;

  const { n, usedIndices, X, y, events, trials, obsWeights, weightType } = dataset;
  const { distribution, link, aux, keptIndices, eta, mu, phi, rank, dfResid } = fullFit;
  const { cov, hat } = vceResult;
  const dist = GLZ_DISTRIBUTIONS[distribution];
  const linkObj = GLZ_LINKS[link];

  const alpha = 1 - ciLevel / 100;
  const crit = smallSample ? studentTQuantile(1 - alpha / 2, dfResid) : normalQuantile(1 - alpha / 2);
  const rng = createSeededRNG(20261228);

  const p = keptIndices.length;
  const cookCutoff = 4 / Math.max(n, 1);
  const levCutoff = (2 * Math.max(rank, 1)) / Math.max(n, 1);

  const cases = new Array(n);
  let nOutliers = 0;

  for (let i = 0; i < n; i++) {
    const xi = X[i];
    const xRed = keptIndices.map((cIdx) => xi[cIdx]);
    const Vx = p > 0 ? matVecMul(cov, xRed) : [];
    let varEta = 0;
    for (let j = 0; j < p; j++) varEta += xRed[j] * Vx[j];
    const seEta = Math.sqrt(Math.max(varEta, 0));

    const ei = eta[i];
    const mi = mu[i];
    const dmu = linkObj.dmu(ei, mi, aux);
    const seMu = Math.abs(dmu) * seEta;

    // Predicted Mean CI via inverse-link transformation of eta CI
    const loInv = linkObj.inv(ei - crit * seEta, aux);
    const hiInv = linkObj.inv(ei + crit * seEta, aux);
    let muLower = mi - crit * seMu;
    let muUpper = mi + crit * seMu;
    if (!loInv.invalid && !hiInv.invalid && Number.isFinite(loInv.mu) && Number.isFinite(hiInv.mu)) {
      muLower = Math.min(loInv.mu, hiInv.mu);
      muUpper = Math.max(loInv.mu, hiInv.mu);
    }

    const a = obsWeights[i] * trials[i];
    const yi = y[i];
    const rawResid = yi - mi;
    const vi = Math.max(dist.variance(mi, aux), 1e-15);
    const hii = hat[i] ?? 0;
    const oneMinusH = Math.max(1 - hii, 1e-6);

    const pearsonResid = (Math.sqrt(a) * rawResid) / Math.sqrt(vi);
    const stdPearsonResid = pearsonResid / Math.sqrt(Math.max(phi, 1e-12) * oneMinusH);

    const dUnit = Math.max(dist.unitDeviance(yi, mi, aux), 0);
    const sign = rawResid >= 0 ? 1 : -1;
    const devianceResid = sign * Math.sqrt(a * dUnit);
    const stdDevianceResid = devianceResid / Math.sqrt(Math.max(phi, 1e-12) * oneMinusH);

    // SPSS GENLIN Likelihood Residual
    const likelihoodResid = sign * Math.sqrt(
      Math.max(0, oneMinusH * stdDevianceResid * stdDevianceResid + hii * stdPearsonResid * stdPearsonResid)
    );

    const anscombeResid = computeAnscombeResidual(yi, mi, trials[i], distribution, aux);
    const phiEff = weightType === "scale" ? phi / Math.max(obsWeights[i], 1e-12) : phi;
    const quantileResid = computeQuantileResidual(yi, events[i], trials[i], mi, phiEff, distribution, aux, rng);

    const cooksD = rank > 0
      ? ((stdPearsonResid * stdPearsonResid) / rank) * (hii / oneMinusH)
      : 0;

    const isOutlier = Math.abs(stdDevianceResid) > outlierThreshold || cooksD > cookCutoff;
    if (isOutlier) nOutliers += 1;

    cases[i] = {
      caseNum: usedIndices[i] + 1,
      observed: yi,
      predicted: mi,
      sePredicted: seMu,
      muLower,
      muUpper,
      linearPredictor: ei,
      seEta,
      rawResid,
      pearsonResid,
      stdPearsonResid,
      devianceResid,
      stdDevianceResid,
      likelihoodResid,
      anscombeResid,
      quantileResid,
      leverage: hii,
      cooksD,
      isOutlier
    };
  }

  return {
    cases,
    nOutliers,
    cookCutoff,
    levCutoff,
    outlierThreshold
  };
}

/* ============================================================================
 * 5. LIGHTWEIGHT APA VECTOR SVG DIAGNOSTIC PLOTS (5 PLOTS)
 * ========================================================================== */

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function niceRange(minVal, maxVal, padRatio = 0.08) {
  let lo = Number.isFinite(minVal) ? minVal : 0;
  let hi = Number.isFinite(maxVal) ? maxVal : 1;
  if (Math.abs(hi - lo) < 1e-9) {
    lo -= 1;
    hi += 1;
  }
  const pad = (hi - lo) * padRatio;
  return { min: lo - pad, max: hi + pad };
}

function makeTicks(minVal, maxVal, count = 5) {
  const ticks = [];
  for (let i = 0; i < count; i++) {
    ticks.push(minVal + ((maxVal - minVal) * i) / (count - 1));
  }
  return ticks;
}

function fmtTick(v) {
  if (!Number.isFinite(v)) return "";
  if (Math.abs(v) >= 1000 || (Math.abs(v) > 0 && Math.abs(v) < 0.01)) {
    return v.toExponential(1);
  }
  return Number(v.toFixed(2)).toString();
}

const RESID_META = {
  deviance: { key: "stdDevianceResid", label: "Standardized Deviance Residual" },
  pearson: { key: "stdPearsonResid", label: "Standardized Pearson Residual" },
  likelihood: { key: "likelihoodResid", label: "Likelihood Residual" },
  anscombe: { key: "anscombeResid", label: "Anscombe Residual" },
  quantile: { key: "quantileResid", label: "Randomized Quantile Residual" }
};

/**
 * Plot 1: Residuals vs. Fitted Values (Linear Predictor or Predicted Mean)
 */
export function buildResidualsVsFittedSvg(casewise, residualType = "deviance", xAxis = "eta") {
  const meta = RESID_META[residualType] || RESID_META.deviance;
  const pts = casewise.cases
    .map((c) => ({
      x: xAxis === "mu" ? c.predicted : c.linearPredictor,
      y: c[meta.key],
      caseNum: c.caseNum,
      outlier: c.isOutlier
    }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));

  const W = 580;
  const H = 310;
  const ml = 62;
  const mr = 22;
  const mt = 34;
  const mb = 46;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const xr = niceRange(Math.min(...pts.map((p) => p.x)), Math.max(...pts.map((p) => p.x)));
  const yr = niceRange(Math.min(-2.2, ...pts.map((p) => p.y)), Math.max(2.2, ...pts.map((p) => p.y)));
  const sx = (v) => ml + ((v - xr.min) / (xr.max - xr.min)) * pw;
  const sy = (v) => mt + ph - ((v - yr.min) / (yr.max - yr.min)) * ph;

  const xTicks = makeTicks(xr.min, xr.max, 5);
  const yTicks = makeTicks(yr.min, yr.max, 5);

  let grid = "";
  for (const t of yTicks) {
    const yy = sy(t).toFixed(1);
    grid += `<line x1="${ml}" y1="${yy}" x2="${W - mr}" y2="${yy}" stroke="#e5e7eb" stroke-width="1"/>`;
    grid += `<text x="${ml - 8}" y="${Number(yy) + 4}" text-anchor="end" font-size="10" fill="#475569">${fmtTick(t)}</text>`;
  }
  for (const t of xTicks) {
    const xx = sx(t).toFixed(1);
    grid += `<line x1="${xx}" y1="${mt}" x2="${xx}" y2="${mt + ph}" stroke="#f1f5f9" stroke-width="1"/>`;
    grid += `<text x="${xx}" y="${mt + ph + 16}" text-anchor="middle" font-size="10" fill="#475569">${fmtTick(t)}</text>`;
  }

  // Reference lines at y = 0 and y = ±2
  let refs = "";
  if (yr.min < 0 && yr.max > 0) {
    refs += `<line x1="${ml}" y1="${sy(0).toFixed(1)}" x2="${W - mr}" y2="${sy(0).toFixed(1)}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="5,3"/>`;
  }
  for (const bound of [-2, 2]) {
    if (yr.min < bound && yr.max > bound) {
      refs += `<line x1="${ml}" y1="${sy(bound).toFixed(1)}" x2="${W - mr}" y2="${sy(bound).toFixed(1)}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,3"/>`;
    }
  }

  let dots = "";
  for (const p of pts) {
    const cx = sx(p.x).toFixed(1);
    const cy = sy(p.y).toFixed(1);
    const fill = p.outlier ? "#dc2626" : "#1d4ed8";
    dots += `<circle cx="${cx}" cy="${cy}" r="${p.outlier ? 3.8 : 3.0}" fill="${fill}" fill-opacity="0.72" stroke="#ffffff" stroke-width="0.6"><title>Case ${p.caseNum}: (${p.x.toFixed(3)}, ${p.y.toFixed(3)})</title></circle>`;
  }

  const xLabel = xAxis === "mu" ? "Predicted Mean (mu)" : "Linear Predictor (eta)";
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">
    <text x="${W / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a">${escapeXml(meta.label)} vs. ${escapeXml(xLabel)}</text>
    ${grid}${refs}
    <rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="none" stroke="#334155" stroke-width="1"/>
    ${dots}
    <text x="${ml + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#1e293b">${escapeXml(xLabel)}</text>
    <text x="16" y="${mt + ph / 2}" text-anchor="middle" font-size="11" fill="#1e293b" transform="rotate(-90,16,${mt + ph / 2})">${escapeXml(meta.label)}</text>
  </svg>`;
}

/**
 * Plot 2: Normal Q-Q Plot of Standardized Deviance or Randomized Quantile Residuals
 */
export function buildNormalQQSvg(casewise, residualType = "quantile") {
  const meta = RESID_META[residualType] || RESID_META.quantile;
  const vals = casewise.cases
    .map((c) => c[meta.key])
    .filter((v) => Number.isFinite(v))
    .sort((a, b) => a - b);

  const n = vals.length;
  const pts = vals.map((y, idx) => ({
    x: normalQuantile((idx + 0.5) / Math.max(n, 1)),
    y
  }));

  const W = 580;
  const H = 310;
  const ml = 62;
  const mr = 22;
  const mt = 34;
  const mb = 46;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const xr = niceRange(Math.min(-2.5, ...pts.map((p) => p.x)), Math.max(2.5, ...pts.map((p) => p.x)));
  const yr = niceRange(Math.min(-2.5, ...pts.map((p) => p.y)), Math.max(2.5, ...pts.map((p) => p.y)));
  const sx = (v) => ml + ((v - xr.min) / (xr.max - xr.min)) * pw;
  const sy = (v) => mt + ph - ((v - yr.min) / (yr.max - yr.min)) * ph;

  let grid = "";
  for (const t of makeTicks(yr.min, yr.max, 5)) {
    const yy = sy(t).toFixed(1);
    grid += `<line x1="${ml}" y1="${yy}" x2="${W - mr}" y2="${yy}" stroke="#e5e7eb" stroke-width="1"/>`;
    grid += `<text x="${ml - 8}" y="${Number(yy) + 4}" text-anchor="end" font-size="10" fill="#475569">${fmtTick(t)}</text>`;
  }
  for (const t of makeTicks(xr.min, xr.max, 5)) {
    const xx = sx(t).toFixed(1);
    grid += `<line x1="${xx}" y1="${mt}" x2="${xx}" y2="${mt + ph}" stroke="#f1f5f9" stroke-width="1"/>`;
    grid += `<text x="${xx}" y="${mt + ph + 16}" text-anchor="middle" font-size="10" fill="#475569">${fmtTick(t)}</text>`;
  }

  // 45-degree identity line clipped to plot bounds
  const loLine = Math.max(xr.min, yr.min);
  const hiLine = Math.min(xr.max, yr.max);
  const refLine = hiLine > loLine
    ? `<line x1="${sx(loLine).toFixed(1)}" y1="${sy(loLine).toFixed(1)}" x2="${sx(hiLine).toFixed(1)}" y2="${sy(hiLine).toFixed(1)}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,3"/>`
    : "";

  let dots = "";
  for (const p of pts) {
    dots += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.0" fill="#0f766e" fill-opacity="0.72" stroke="#ffffff" stroke-width="0.6"/>`;
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">
    <text x="${W / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a">Normal Q-Q Plot (${escapeXml(meta.label)})</text>
    ${grid}${refLine}
    <rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="none" stroke="#334155" stroke-width="1"/>
    ${dots}
    <text x="${ml + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#1e293b">Theoretical Normal Quantiles</text>
    <text x="16" y="${mt + ph / 2}" text-anchor="middle" font-size="11" fill="#1e293b" transform="rotate(-90,16,${mt + ph / 2})">Sample Quantiles</text>
  </svg>`;
}

/**
 * Plot 3: Cook's Distance Influence Plot with 4/n threshold & labeled top cases
 */
export function buildInfluenceCookSvg(casewise) {
  const cases = casewise.cases.filter((c) => Number.isFinite(c.cooksD));
  const n = cases.length;
  const maxD = Math.max(casewise.cookCutoff * 1.4, ...cases.map((c) => c.cooksD), 0.05);

  const W = 580;
  const H = 300;
  const ml = 62;
  const mr = 22;
  const mt = 34;
  const mb = 44;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const sx = (idx) => ml + ((idx + 0.5) / Math.max(n, 1)) * pw;
  const sy = (v) => mt + ph - (Math.min(v, maxD) / maxD) * ph;

  let grid = "";
  for (const t of makeTicks(0, maxD, 5)) {
    const yy = sy(t).toFixed(1);
    grid += `<line x1="${ml}" y1="${yy}" x2="${W - mr}" y2="${yy}" stroke="#e5e7eb" stroke-width="1"/>`;
    grid += `<text x="${ml - 8}" y="${Number(yy) + 4}" text-anchor="end" font-size="10" fill="#475569">${fmtTick(t)}</text>`;
  }

  // Top 4 influential cases for labeling
  const topSet = new Set(
    cases
      .slice()
      .sort((a, b) => b.cooksD - a.cooksD)
      .slice(0, 4)
      .filter((c) => c.cooksD > casewise.cookCutoff)
      .map((c) => c.caseNum)
  );

  const yBase = (mt + ph).toFixed(1);
  let stems = "";
  let labels = "";
  cases.forEach((c, idx) => {
    const x = sx(idx).toFixed(1);
    const y = sy(c.cooksD).toFixed(1);
    const high = c.cooksD > casewise.cookCutoff;
    const col = high ? "#dc2626" : "#2563eb";
    stems += `<line x1="${x}" y1="${yBase}" x2="${x}" y2="${y}" stroke="${col}" stroke-width="${high ? 1.5 : 1.0}" stroke-opacity="0.8"/>`;
    stems += `<circle cx="${x}" cy="${y}" r="${high ? 3.2 : 2.1}" fill="${col}"><title>Case ${c.caseNum}: Cook's D = ${c.cooksD.toFixed(4)}</title></circle>`;
    if (topSet.has(c.caseNum)) {
      labels += `<text x="${x}" y="${Math.max(mt + 11, Number(y) - 6)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#b91c1c">#${c.caseNum}</text>`;
    }
  });

  const yCut = sy(casewise.cookCutoff).toFixed(1);
  const cutLine = `<line x1="${ml}" y1="${yCut}" x2="${W - mr}" y2="${yCut}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="5,3"/>
    <text x="${W - mr - 4}" y="${Number(yCut) - 5}" text-anchor="end" font-size="9.5" fill="#dc2626">4/n = ${casewise.cookCutoff.toFixed(3)}</text>`;

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">
    <text x="${W / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a">Cook's Distance Influence Plot</text>
    ${grid}${cutLine}${stems}${labels}
    <rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="none" stroke="#334155" stroke-width="1"/>
    <text x="${ml + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#1e293b">Observation Index (N = ${n})</text>
    <text x="16" y="${mt + ph / 2}" text-anchor="middle" font-size="11" fill="#1e293b" transform="rotate(-90,16,${mt + ph / 2})">Cook's Distance</text>
  </svg>`;
}

/**
 * Plot 4: Parameter Estimate / Exp(B) Forest Plot with Confidence Intervals
 */
export function buildCoefficientForestSvg(paramRows, useExp = false, ciLevel = 95) {
  const items = paramRows.filter((r) =>
    !r.isAuxRow &&
    !r.aliased &&
    r.term !== "(Intercept)" &&
    Number.isFinite(useExp ? r.expB : r.b) &&
    Number.isFinite(useExp ? r.expLower : r.ciLower) &&
    Number.isFinite(useExp ? r.expUpper : r.ciUpper)
  );
  if (items.length === 0) return null;

  const refVal = useExp ? 1.0 : 0.0;
  const rowH = 26;
  const mt = 36;
  const mb = 44;
  const ml = 185;
  const mr = 28;
  const W = 580;
  const H = Math.max(190, mt + mb + items.length * rowH);
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const vals = [refVal];
  for (const r of items) {
    vals.push(useExp ? r.expLower : r.ciLower, useExp ? r.expUpper : r.ciUpper);
  }
  const xr = niceRange(Math.min(...vals), Math.max(...vals), 0.1);
  const sx = (v) => ml + ((v - xr.min) / (xr.max - xr.min)) * pw;

  let grid = "";
  for (const t of makeTicks(xr.min, xr.max, 5)) {
    const xx = sx(t).toFixed(1);
    grid += `<line x1="${xx}" y1="${mt}" x2="${xx}" y2="${mt + ph}" stroke="#f1f5f9" stroke-width="1"/>`;
    grid += `<text x="${xx}" y="${mt + ph + 16}" text-anchor="middle" font-size="10" fill="#475569">${fmtTick(t)}</text>`;
  }

  const refX = sx(refVal).toFixed(1);
  const refLine = `<line x1="${refX}" y1="${mt}" x2="${refX}" y2="${mt + ph}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4,3"/>`;

  let body = "";
  items.forEach((r, idx) => {
    const cy = mt + (idx + 0.5) * rowH;
    const est = useExp ? r.expB : r.b;
    const lo = useExp ? r.expLower : r.ciLower;
    const hi = useExp ? r.expUpper : r.ciUpper;
    const sig = Number.isFinite(r.p) && r.p < 0.05;
    const col = sig ? "#1d4ed8" : "#64748b";
    const lbl = r.parameter.length > 26 ? `${r.parameter.slice(0, 25)}…` : r.parameter;

    body += `<text x="${ml - 8}" y="${(cy + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#1e293b">${escapeXml(lbl)}</text>`;
    body += `<line x1="${sx(lo).toFixed(1)}" y1="${cy.toFixed(1)}" x2="${sx(hi).toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${col}" stroke-width="2"/>`;
    body += `<line x1="${sx(lo).toFixed(1)}" y1="${(cy - 4).toFixed(1)}" x2="${sx(lo).toFixed(1)}" y2="${(cy + 4).toFixed(1)}" stroke="${col}" stroke-width="1.5"/>`;
    body += `<line x1="${sx(hi).toFixed(1)}" y1="${(cy - 4).toFixed(1)}" x2="${sx(hi).toFixed(1)}" y2="${(cy + 4).toFixed(1)}" stroke="${col}" stroke-width="1.5"/>`;
    body += `<circle cx="${sx(est).toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="${col}" stroke="#ffffff" stroke-width="1"><title>${escapeXml(r.parameter)}: ${est.toFixed(3)} [${lo.toFixed(3)}, ${hi.toFixed(3)}]</title></circle>`;
  });

  const title = useExp
    ? `Exponentiated Estimates Exp(B) & ${ciLevel}% CI`
    : `Parameter Estimates (B) & ${ciLevel}% CI`;

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">
    <text x="${W / 2}" y="22" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a">${escapeXml(title)}</text>
    ${grid}${refLine}
    <rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="none" stroke="#334155" stroke-width="1"/>
    ${body}
    <text x="${ml + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#1e293b">${useExp ? "Exp(B)" : "Estimate (B)"}</text>
  </svg>`;
}

/**
 * Plot 5: Estimated Marginal Means Profile Plot (supports 1-factor and 2-way factor interaction)
 */
export function buildEmMeansProfileSvg(emGroupResult, ciLevel = 95) {
  if (!emGroupResult || !emGroupResult.cells || emGroupResult.cells.length === 0) return null;

  const { groupLabel, groupVars, scale, cells } = emGroupResult;
  const W = 580;
  const H = 310;
  const ml = 68;
  const mr = groupVars.length === 2 ? 115 : 28;
  const mt = 36;
  const mb = 52;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const yVals = [];
  for (const c of cells) {
    if (Number.isFinite(c.ciLower)) yVals.push(c.ciLower);
    if (Number.isFinite(c.ciUpper)) yVals.push(c.ciUpper);
    if (Number.isFinite(c.estimate)) yVals.push(c.estimate);
  }
  const yr = niceRange(Math.min(...yVals), Math.max(...yVals), 0.12);
  const sy = (v) => mt + ph - ((v - yr.min) / (yr.max - yr.min)) * ph;

  let grid = "";
  for (const t of makeTicks(yr.min, yr.max, 5)) {
    const yy = sy(t).toFixed(1);
    grid += `<line x1="${ml}" y1="${yy}" x2="${W - mr}" y2="${yy}" stroke="#e5e7eb" stroke-width="1"/>`;
    grid += `<text x="${ml - 8}" y="${Number(yy) + 4}" text-anchor="end" font-size="10" fill="#475569">${fmtTick(t)}</text>`;
  }

  const palette = ["#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"];
  let seriesSvg = "";
  let xAxisLabels = "";
  let legendSvg = "";

  if (groupVars.length === 1) {
    const k = cells.length;
    const sx = (i) => ml + ((i + 0.5) / k) * pw;
    const pathPts = [];

    cells.forEach((c, i) => {
      const cx = sx(i);
      const cy = sy(c.estimate);
      const yLo = sy(c.ciLower);
      const yHi = sy(c.ciUpper);
      pathPts.push(`${cx.toFixed(1)},${cy.toFixed(1)}`);

      seriesSvg += `<line x1="${cx.toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="#1d4ed8" stroke-width="1.8"/>`;
      seriesSvg += `<line x1="${(cx - 5).toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${(cx + 5).toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="#1d4ed8" stroke-width="1.4"/>`;
      seriesSvg += `<line x1="${(cx - 5).toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${(cx + 5).toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="#1d4ed8" stroke-width="1.4"/>`;
      seriesSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="#1d4ed8" stroke="#ffffff" stroke-width="1.2"><title>${escapeXml(c.cellLabel)}: ${c.estimate.toFixed(3)}</title></circle>`;

      const shortLbl = c.cellLabel.length > 14 ? `${c.cellLabel.slice(0, 13)}…` : c.cellLabel;
      xAxisLabels += `<text x="${cx.toFixed(1)}" y="${mt + ph + 18}" text-anchor="middle" font-size="10" fill="#334155">${escapeXml(shortLbl)}</text>`;
    });

    if (pathPts.length > 1) {
      seriesSvg = `<polyline points="${pathPts.join(" ")}" fill="none" stroke="#1d4ed8" stroke-width="1.8" stroke-opacity="0.7"/>` + seriesSvg;
    }
  } else {
    // 2-way interaction: factor 0 on X-axis, factor 1 as separate colored lines
    const fX = groupVars[0];
    const fZ = groupVars[1];
    const xKeys = [...new Set(cells.map((c) => c.combo[fX]))];
    const zKeys = [...new Set(cells.map((c) => c.combo[fZ]))];
    const kX = xKeys.length;
    const sx = (xi, zi) => {
      const base = ml + ((xi + 0.5) / kX) * pw;
      const jitter = zKeys.length > 1 ? (zi - (zKeys.length - 1) / 2) * 8 : 0;
      return base + jitter;
    };

    xKeys.forEach((xk, xi) => {
      const sampleCell = cells.find((c) => c.combo[fX] === xk);
      const xLbl = sampleCell ? sampleCell.cellLabel.split(" | ")[0] : String(xk);
      const shortLbl = xLbl.length > 14 ? `${xLbl.slice(0, 13)}…` : xLbl;
      const cx = ml + ((xi + 0.5) / kX) * pw;
      xAxisLabels += `<text x="${cx.toFixed(1)}" y="${mt + ph + 18}" text-anchor="middle" font-size="10" fill="#334155">${escapeXml(shortLbl)}</text>`;
    });

    zKeys.forEach((zk, zi) => {
      const col = palette[zi % palette.length];
      const subCells = xKeys.map((xk) => cells.find((c) => c.combo[fX] === xk && c.combo[fZ] === zk)).filter(Boolean);
      const zLbl = subCells[0] ? subCells[0].cellLabel.split(" | ")[1] : String(zk);
      const pathPts = [];

      subCells.forEach((c, xi) => {
        const cx = sx(xi, zi);
        const cy = sy(c.estimate);
        const yLo = sy(c.ciLower);
        const yHi = sy(c.ciUpper);
        pathPts.push(`${cx.toFixed(1)},${cy.toFixed(1)}`);

        seriesSvg += `<line x1="${cx.toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="${col}" stroke-width="1.5"/>`;
        seriesSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.8" fill="${col}" stroke="#ffffff" stroke-width="1"><title>${escapeXml(c.cellLabel)}: ${c.estimate.toFixed(3)}</title></circle>`;
      });

      if (pathPts.length > 1) {
        seriesSvg = `<polyline points="${pathPts.join(" ")}" fill="none" stroke="${col}" stroke-width="2"/>` + seriesSvg;
      }

      const ly = mt + 14 + zi * 18;
      const lx = W - mr + 12;
      const shortZ = zLbl.length > 12 ? `${zLbl.slice(0, 11)}…` : zLbl;
      legendSvg += `<line x1="${lx}" y1="${ly}" x2="${lx + 14}" y2="${ly}" stroke="${col}" stroke-width="2"/>`;
      legendSvg += `<circle cx="${lx + 7}" cy="${ly}" r="3" fill="${col}"/>`;
      legendSvg += `<text x="${lx + 20}" y="${ly + 3.5}" font-size="10" fill="#334155">${escapeXml(shortZ)}</text>`;
    });
  }

  const yTitle = scale === "response" ? "Estimated Marginal Mean (Response)" : "Estimated Marginal Mean (Linear Predictor)";
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:system-ui,-apple-system,sans-serif;background:#ffffff;">
    <text x="${W / 2}" y="22" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a">EM Means Profile: ${escapeXml(groupLabel)} (${ciLevel}% CI)</text>
    ${grid}
    <rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="none" stroke="#334155" stroke-width="1"/>
    ${seriesSvg}${xAxisLabels}${legendSvg}
    <text x="${ml + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="11" fill="#1e293b">${escapeXml(groupVars[0])}</text>
    <text x="16" y="${mt + ph / 2}" text-anchor="middle" font-size="11" fill="#1e293b" transform="rotate(-90,16,${mt + ph / 2})">${escapeXml(yTitle)}</text>
  </svg>`;
}
