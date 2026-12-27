/**
 * ordinalDiagnostics.js
 * Goodness-of-Fit, Parallel Lines Suite (LR General, Brant, Score),
 * Classification Metrics, and Vector SVG Plots for SAT Ordinal Regression.
 *
 * Reusable across Multinomial Regression (Covariate-Pattern GoF, Classification, Forest Plot).
 */

import {
  zeros,
  transpose,
  matMul,
  solveLinear,
  invertMatrix
} from '../../core/math/linalg.js';

import {
  chiSquarePValue
} from '../../core/math/distributions.js';

import {
  getOrdinalLink,
  fitOrdinalModel,
  fitBinaryLogitForBrant
} from './ordinalCore.js';

const EPS_PROB = 1e-15;

// ============================================================================
// 1. COVARIATE-PATTERN GOODNESS-OF-FIT (Exact IBM SPSS PLUM Parity)
// ============================================================================

/**
 * Computes Pearson and Deviance Chi-Square across unique covariate patterns
 * (subpopulations defined by all factors and covariates in the model).
 * Exact SPSS PLUM df = J * (K - 1) - qFree = (J - 1) * (K - 1) - pFree.
 */
export function computeCovariatePatternGoF(dataset, fullFit, probs) {
  const { n, yCodes, yLevels, weights, rawRecords, factors, covariates } = dataset;
  const K = yLevels.length;
  const patternVars = [...factors, ...covariates];

  const patternMap = new Map();
  for (let i = 0; i < n; i++) {
    const rec = rawRecords[i];
    let key = '__SINGLE__';
    if (patternVars.length > 0) {
      const parts = new Array(patternVars.length);
      for (let v = 0; v < patternVars.length; v++) {
        const val = rec[patternVars[v]];
        parts[v] = typeof val === 'number' ? Number(val).toPrecision(12) : String(val);
      }
      key = parts.join('\u0001');
    }

    let entry = patternMap.get(key);
    if (!entry) {
      entry = {
        m: 0,
        obs: new Float64Array(K),
        probs: probs[i]
      };
      patternMap.set(key, entry);
    }
    const wi = weights[i];
    entry.m += wi;
    entry.obs[yCodes[i]] += wi;
  }

  const J = patternMap.size;
  const totalCells = J * K;
  let zeroCells = 0;
  let pearson = 0;
  let deviance = 0;

  for (const entry of patternMap.values()) {
    const m = entry.m;
    for (let k = 0; k < K; k++) {
      const O = entry.obs[k];
      const E = m * Math.max(entry.probs[k], EPS_PROB);
      if (O === 0) zeroCells++;
      if (E > 0) {
        const diff = O - E;
        pearson += (diff * diff) / E;
      }
      if (O > 0 && E > 0) {
        deviance += 2 * O * Math.log(O / E);
      }
    }
  }

  const df = J * (K - 1) - fullFit.qFree;
  const validDf = df > 0;
  const pearsonP = validDf ? chiSquarePValue(pearson, df) : NaN;
  const devianceP = validDf ? chiSquarePValue(deviance, df) : NaN;
  const zeroPct = totalCells > 0 ? (zeroCells / totalCells) * 100 : 0;

  return {
    subpopulations: J,
    totalCells,
    zeroCells,
    zeroPct,
    pearson,
    deviance,
    df: Math.max(0, df),
    validDf,
    pearsonP,
    devianceP
  };
}

// ============================================================================
// 2. LIPSITZ GOODNESS-OF-FIT TEST (Lipsitz et al., 1996 / R generalhoslem)
// ============================================================================

/**
 * Partitions observations into g quantile groups (default g = 10) based on
 * predicted expected ordinal scores sum_k (k+1)*p_ik, fits an augmented
 * ordinal model with (g - 1) group indicators, and computes the LR Chi-Square.
 */
export function computeLipsitzGoF(dataset, fullFit, probs, requestedGroups = 10) {
  const { n, yCodes, yLevels, weights, X } = dataset;
  const K = yLevels.length;

  // Determine safe number of groups (Lipsitz recommends g <= n / (5 * K), capped at 10)
  const maxSafeG = Math.floor(n / Math.max(5 * K, 10));
  const g = Math.min(requestedGroups, Math.max(2, maxSafeG));
  if (n < 20 || maxSafeG < 2) {
    return {
      applicable: false,
      reason: 'Insufficient sample size for Lipsitz quantile partitioning.'
    };
  }

  // Expected ordinal score E[Y_i] = sum_{k=0}^{K-1} (k + 1) * p_{ik}
  const scored = new Array(n);
  for (let i = 0; i < n; i++) {
    let score = 0;
    const pi = probs[i];
    for (let k = 0; k < K; k++) score += (k + 1) * pi[k];
    scored[i] = { idx: i, score };
  }
  scored.sort((a, b) => a.score - b.score);

  // Tie-safe quantile assignment
  const groupId = new Int32Array(n);
  for (let rank = 0; rank < n; rank++) {
    let grp = Math.floor((rank * g) / n);
    if (grp >= g) grp = g - 1;
    // Keep exact ties in the same group as predecessor
    if (rank > 0 && Math.abs(scored[rank].score - scored[rank - 1].score) < 1e-12) {
      grp = groupId[scored[rank - 1].idx];
    }
    groupId[scored[rank].idx] = grp;
  }

  // Re-index non-empty groups consecutively
  const uniqueGroups = Array.from(new Set(groupId)).sort((a, b) => a - b);
  const actualG = uniqueGroups.length;
  if (actualG < 2) {
    return {
      applicable: false,
      reason: 'Predicted scores lack sufficient variation to form multiple Lipsitz groups.'
    };
  }
  const gMap = new Map(uniqueGroups.map((orig, idx) => [orig, idx]));

  // Build augmented design matrix: active X columns + (actualG - 1) group indicators
  const p = fullFit.pFree;
  const Xaug = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Array(p + actualG - 1);
    for (let j = 0; j < p; j++) row[j] = X[i][fullFit.keptIndices[j]];
    const gi = gMap.get(groupId[i]);
    for (let d = 1; d < actualG; d++) {
      row[p + d - 1] = gi === d ? 1 : 0;
    }
    Xaug[i] = row;
  }

  const augFit = fitOrdinalModel(yCodes, Xaug, weights, K, {
    linkId: fullFit.linkId,
    maxIter: 80
  });

  const df = augFit.qFree - fullFit.qFree;
  if (df <= 0 || !Number.isFinite(augFit.logLik)) {
    return {
      applicable: false,
      reason: 'Lipsitz group indicators are collinear with model predictors.'
    };
  }

  const lrStat = Math.max(0, 2 * (augFit.logLik - fullFit.logLik));
  const pValue = chiSquarePValue(lrStat, df);

  return {
    applicable: true,
    groups: actualG,
    lrStat,
    df,
    pValue,
    converged: augFit.converged
  };
}

// ============================================================================
// 3. TEST OF PARALLEL LINES SUITE (LR General, Brant Wald, Rao Score)
// ============================================================================

/**
 * Helper: Evaluates log-likelihood, gradient, and Observed Information for the
 * General Non-Proportional Cumulative Link Model:
 *   g(P(Y_i <= m | z_i)) = alpha_m - z_i^T * beta_m = zTilde_i^T * theta_m
 * where theta_m = [alpha_m, beta_{m,0}, ..., beta_{m,p-1}] (block size r = p + 1).
 */
function evalGeneralCumLink(yCodes, Z, weights, thetaGen, M, p, link, needHess = true) {
  const n = yCodes.length;
  const K = M + 1;
  const r = p + 1;
  const qGen = M * r;

  let logLik = 0;
  const grad = new Float64Array(qGen);
  const info = needHess ? zeros(qGen, qGen) : null;
  let nonMonotoneCount = 0;

  // Reusable buffer for zTilde = [1, -z_0, ..., -z_{p-1}]
  const zT = new Float64Array(r);
  zT[0] = 1;

  for (let i = 0; i < n; i++) {
    const k = yCodes[i];
    const wi = weights[i];
    const zi = Z[i];
    for (let j = 0; j < p; j++) zT[j + 1] = -zi[j];

    const hasU = k < K - 1;
    const hasL = k > 0;
    let etaU = Infinity;
    let etaL = -Infinity;

    if (hasU) {
      const offU = k * r;
      let s = 0;
      for (let a = 0; a < r; a++) s += zT[a] * thetaGen[offU + a];
      etaU = s;
    }
    if (hasL) {
      const offL = (k - 1) * r;
      let s = 0;
      for (let a = 0; a < r; a++) s += zT[a] * thetaGen[offL + a];
      etaL = s;
    }

    if (hasU && hasL && etaU <= etaL) {
      nonMonotoneCount++;
      return { valid: false, logLik: -Infinity, grad, info, nonMonotoneCount };
    }

    const prob = link.diffCdf(etaU, etaL);
    if (!Number.isFinite(prob) || prob <= EPS_PROB) {
      return { valid: false, logLik: -Infinity, grad, info, nonMonotoneCount };
    }
    logLik += wi * Math.log(prob);

    const fU = hasU ? link.pdf(etaU) : 0;
    const fL = hasL ? link.pdf(etaL) : 0;
    const gU = fU / prob;
    const gL = fL / prob;

    if (hasU) {
      const offU = k * r;
      const wgU = wi * gU;
      for (let a = 0; a < r; a++) grad[offU + a] += wgU * zT[a];
    }
    if (hasL) {
      const offL = (k - 1) * r;
      const wgL = wi * gL;
      for (let a = 0; a < r; a++) grad[offL + a] -= wgL * zT[a];
    }

    if (needHess) {
      const hU = hasU ? (link.dpdf(etaU) / prob) : 0;
      const hL = hasL ? (link.dpdf(etaL) / prob) : 0;

      if (hasU) {
        const offU = k * r;
        const wUU = wi * (gU * gU - hU);
        for (let a = 0; a < r; a++) {
          const wz = wUU * zT[a];
          for (let b = a; b < r; b++) {
            const val = wz * zT[b];
            info[offU + a][offU + b] += val;
            if (b !== a) info[offU + b][offU + a] += val;
          }
        }
      }

      if (hasL) {
        const offL = (k - 1) * r;
        const wLL = wi * (gL * gL + hL);
        for (let a = 0; a < r; a++) {
          const wz = wLL * zT[a];
          for (let b = a; b < r; b++) {
            const val = wz * zT[b];
            info[offL + a][offL + b] += val;
            if (b !== a) info[offL + b][offL + a] += val;
          }
        }
      }

      if (hasU && hasL) {
        const offU = k * r;
        const offL = (k - 1) * r;
        const wUL = -wi * gU * gL;
        for (let a = 0; a < r; a++) {
          const wz = wUL * zT[a];
          for (let b = 0; b < r; b++) {
            const val = wz * zT[b];
            info[offU + a][offL + b] += val;
            info[offL + b][offU + a] += val;
          }
        }
      }
    }
  }

  return { valid: true, logLik, grad, info, nonMonotoneCount };
}

/**
 * (A) SPSS PLUM Likelihood Ratio Test of Parallel Lines:
 * Compares Constrained Proportional Odds Model vs General Non-Proportional Cumulative Model.
 */
export function computeParallelLinesLRTest(dataset, fullFit, maxIter = 80) {
  const M = fullFit.M;
  const p = fullFit.pFree;

  if (M <= 1 || p === 0) {
    return {
      applicable: false,
      reason: M <= 1
        ? 'Dependent variable has only 2 categories; proportional odds assumption is trivially satisfied.'
        : 'No free location predictors in the model.'
    };
  }

  const link = getOrdinalLink(fullFit.linkId);
  const { yCodes, weights } = dataset;
  const Z = fullFit._Z;
  const r = p + 1;
  const qGen = M * r;

  // Initialize General Model exactly at the Constrained Proportional Odds MLE
  let theta = new Float64Array(qGen);
  for (let m = 0; m < M; m++) {
    theta[m * r] = fullFit._alphasZ[m];
    for (let j = 0; j < p; j++) {
      theta[m * r + 1 + j] = fullFit._betasZ[j];
    }
  }

  let evalRes = evalGeneralCumLink(yCodes, Z, weights, theta, M, p, link, true);
  let converged = false;
  let stepHalvingStopped = false;
  let lambda = 1e-6;

  for (let iter = 1; iter <= maxIter; iter++) {
    let maxG = 0;
    for (let a = 0; a < qGen; a++) maxG = Math.max(maxG, Math.abs(evalRes.grad[a]));
    if (maxG < 1e-8) {
      converged = true;
      break;
    }

    let step = null;
    let stepOk = false;
    let damp = lambda;

    for (let attempt = 0; attempt < 12; attempt++) {
      const Hreg = zeros(qGen, qGen);
      for (let a = 0; a < qGen; a++) {
        for (let b = 0; b < qGen; b++) Hreg[a][b] = evalRes.info[a][b];
        Hreg[a][a] += damp * Math.max(Math.abs(evalRes.info[a][a]), 1);
      }
      const cand = solveLinear(Hreg, Array.from(evalRes.grad));
      if (cand && cand.every(v => Number.isFinite(v))) {
        let dir = 0;
        for (let a = 0; a < qGen; a++) dir += cand[a] * evalRes.grad[a];
        if (dir > 0) {
          step = cand;
          stepOk = true;
          break;
        }
      }
      damp = Math.max(damp * 10, 1e-4);
    }

    if (!stepOk) {
      step = Array.from(evalRes.grad);
    }

    let maxRaw = 0;
    for (let a = 0; a < qGen; a++) maxRaw = Math.max(maxRaw, Math.abs(step[a]));
    if (maxRaw > 8) {
      const sc = 8 / maxRaw;
      for (let a = 0; a < qGen; a++) step[a] *= sc;
    }

    let alphaStep = 1.0;
    let accepted = false;
    let nextTheta = null;
    let nextEval = null;

    for (let ls = 0; ls < 35; ls++) {
      nextTheta = new Float64Array(qGen);
      for (let a = 0; a < qGen; a++) nextTheta[a] = theta[a] + alphaStep * step[a];
      nextEval = evalGeneralCumLink(yCodes, Z, weights, nextTheta, M, p, link, false);
      if (nextEval.valid && nextEval.logLik >= evalRes.logLik - 1e-11) {
        accepted = true;
        break;
      }
      alphaStep *= 0.5;
    }

    if (!accepted) {
      stepHalvingStopped = true;
      break;
    }

    let maxDelta = 0;
    for (let a = 0; a < qGen; a++) maxDelta = Math.max(maxDelta, Math.abs(nextTheta[a] - theta[a]));
    const dLL = Math.abs(nextEval.logLik - evalRes.logLik);

    theta = nextTheta;
    evalRes = evalGeneralCumLink(yCodes, Z, weights, theta, M, p, link, true);
    lambda = alphaStep === 1.0 ? Math.max(lambda * 0.25, 1e-12) : Math.min(damp * 2, 1e4);

    if (maxDelta < 1e-8 && dLL < 1e-10) {
      converged = true;
      break;
    }
  }

  const llNull = fullFit.logLik;
  const llGeneral = Math.max(llNull, evalRes.logLik);
  const chiSq = Math.max(0, 2 * (llGeneral - llNull));
  const df = (M - 1) * p;
  const pValue = chiSquarePValue(chiSq, df);

  // Check if any predicted cumulative probabilities cross in the general model
  let crossingCases = 0;
  const zT = new Float64Array(r);
  zT[0] = 1;
  for (let i = 0; i < yCodes.length; i++) {
    for (let j = 0; j < p; j++) zT[j + 1] = -Z[i][j];
    let prevEta = -Infinity;
    for (let m = 0; m < M; m++) {
      let eta = 0;
      const off = m * r;
      for (let a = 0; a < r; a++) eta += zT[a] * theta[off + a];
      if (m > 0 && eta <= prevEta) {
        crossingCases++;
        break;
      }
      prevEta = eta;
    }
  }

  return {
    applicable: true,
    minus2LLNull: -2 * llNull,
    minus2LLGeneral: -2 * llGeneral,
    chiSq,
    df,
    pValue,
    converged,
    stepHalvingStopped,
    crossingCases,
    uncertain: !converged || stepHalvingStopped || crossingCases > 0
  };
}

/**
 * (B) Brant Wald Test of Parallel Regression Assumption (Brant, 1990).
 * Exact STATA `brant` & R `brant::brant` parity (Omnibus + per-predictor Chi-Square).
 */
export function computeBrantTest(dataset, fullFit) {
  const M = fullFit.M;
  const p = fullFit.pFree;
  const { n, yCodes, weights, columnsMeta } = dataset;

  if (M <= 1 || p === 0) {
    return {
      applicable: false,
      reason: M <= 1
        ? 'Brant test requires at least 3 ordinal outcome categories.'
        : 'No free location predictors in the model.'
    };
  }

  // Use standardized Z for numerical stability (Wald test is strictly scale-invariant)
  const Z = fullFit._Z;
  const binFits = new Array(M);
  let allConverged = true;

  for (let m = 0; m < M; m++) {
    const zBin = new Uint8Array(n);
    for (let i = 0; i < n; i++) zBin[i] = yCodes[i] > m ? 1 : 0;
    const fitM = fitBinaryLogitForBrant(zBin, Z, weights);
    if (!fitM.cov || !fitM.converged) allConverged = false;
    binFits[m] = fitM;
  }

  if (binFits.some(f => !f.cov)) {
    return {
      applicable: false,
      reason: 'One or more cumulative binary logit regressions encountered complete separation or singular Hessian.'
    };
  }

  const qBin = p + 1;
  const Mp = M * p;
  const betaStack = new Float64Array(Mp);
  const Vstack = zeros(Mp, Mp);

  // Diagonal blocks V_{mm}
  for (let m = 0; m < M; m++) {
    const fm = binFits[m];
    for (let j = 0; j < p; j++) {
      betaStack[m * p + j] = fm.slopes[j];
      for (let k = 0; k < p; k++) {
        Vstack[m * p + j][m * p + k] = fm.cov[j + 1][k + 1];
      }
    }
  }

  // Off-diagonal cross-equation covariance blocks V_{ml} for m < l:
  // Cov(theta_m, theta_l) = C_m * (X_int^T * W_ml * X_int) * C_l
  // where (W_ml)_ii = w_i * pi_il * (1 - pi_im)
  const Xint = binFits[0].Xint;
  for (let m = 0; m < M; m++) {
    for (let l = m + 1; l < M; l++) {
      const piM = binFits[m].pi;
      const piL = binFits[l].pi;
      const Wml = zeros(qBin, qBin);

      for (let i = 0; i < n; i++) {
        const xi = Xint[i];
        const wCov = weights[i] * piL[i] * (1 - piM[i]);
        for (let a = 0; a < qBin; a++) {
          const wxa = wCov * xi[a];
          for (let b = a; b < qBin; b++) {
            const val = wxa * xi[b];
            Wml[a][b] += val;
            if (b !== a) Wml[b][a] += val;
          }
        }
      }

      const covFullML = matMul(matMul(binFits[m].cov, Wml), binFits[l].cov);
      for (let j = 0; j < p; j++) {
        for (let k = 0; k < p; k++) {
          const val = covFullML[j + 1][k + 1];
          Vstack[m * p + j][l * p + k] = val;
          Vstack[l * p + k][m * p + j] = val;
        }
      }
    }
  }

  // Contrast matrix D of size ((M-1)*p) x (M*p): beta^(m+1) - beta^(0) for m = 0..M-2
  const dimD = (M - 1) * p;
  const D = zeros(dimD, Mp);
  for (let m = 0; m < M - 1; m++) {
    for (let j = 0; j < p; j++) {
      const row = m * p + j;
      D[row][j] = -1;
      D[row][(m + 1) * p + j] = 1;
    }
  }

  const diffVec = new Array(dimD);
  for (let rIdx = 0; rIdx < dimD; rIdx++) {
    let s = 0;
    for (let cIdx = 0; cIdx < Mp; cIdx++) s += D[rIdx][cIdx] * betaStack[cIdx];
    diffVec[rIdx] = s;
  }

  const Vd = matMul(matMul(D, Vstack), transpose(D));
  const VdInv = invertMatrix(Vd);

  let omnibusChiSq = NaN;
  let omnibusP = NaN;
  if (VdInv) {
    let quad = 0;
    for (let a = 0; a < dimD; a++) {
      let s = 0;
      for (let b = 0; b < dimD; b++) s += VdInv[a][b] * diffVec[b];
      quad += diffVec[a] * s;
    }
    omnibusChiSq = Math.max(0, quad);
    omnibusP = chiSquarePValue(omnibusChiSq, dimD);
  }

  // Per-predictor Brant tests (df = M - 1 each)
  const predictors = [];
  const dPred = M - 1;
  for (let j = 0; j < p; j++) {
    const subDiff = new Array(dPred);
    const subV = zeros(dPred, dPred);
    for (let a = 0; a < dPred; a++) {
      subDiff[a] = diffVec[a * p + j];
      for (let b = 0; b < dPred; b++) {
        subV[a][b] = Vd[a * p + j][b * p + j];
      }
    }
    const subVinv = invertMatrix(subV);
    let chiSq = NaN;
    let pVal = NaN;
    if (subVinv) {
      let qVal = 0;
      for (let a = 0; a < dPred; a++) {
        let s = 0;
        for (let b = 0; b < dPred; b++) s += subVinv[a][b] * subDiff[b];
        qVal += subDiff[a] * s;
      }
      chiSq = Math.max(0, qVal);
      pVal = chiSquarePValue(chiSq, dPred);
    }

    const origColIdx = fullFit.keptIndices[j];
    predictors.push({
      label: columnsMeta[origColIdx].label,
      chiSq,
      df: dPred,
      pValue: pVal
    });
  }

  return {
    applicable: true,
    omnibus: {
      chiSq: omnibusChiSq,
      df: dimD,
      pValue: omnibusP
    },
    predictors,
    allConverged,
    isNonLogitLink: fullFit.linkId !== 'logit'
  };
}

/**
 * (C) Rao Score Test of Proportional Odds (SAS PROC LOGISTIC / STATA omodel Parity).
 * Uses General Model Score Vector and Exact Expected Fisher Information evaluated
 * directly at the constrained Proportional Odds MLE (always PSD, zero extra iterations).
 */
export function computeProportionalOddsScoreTest(dataset, fullFit) {
  const M = fullFit.M;
  const p = fullFit.pFree;

  if (M <= 1 || p === 0) {
    return {
      applicable: false,
      reason: M <= 1
        ? 'Score test requires at least 3 ordinal outcome categories.'
        : 'No free location predictors in the model.'
    };
  }

  const link = getOrdinalLink(fullFit.linkId);
  const { n, yCodes, weights } = dataset;
  const Z = fullFit._Z;
  const alphas = fullFit._alphasZ;
  const betas = fullFit._betasZ;
  const K = M + 1;
  const r = p + 1;
  const qGen = M * r;

  const grad = new Float64Array(qGen);
  const fisher = zeros(qGen, qGen);
  const zT = new Float64Array(r);
  zT[0] = 1;
  const etas = new Float64Array(M);
  const pdfs = new Float64Array(M);
  const probsI = new Float64Array(K);

  for (let i = 0; i < n; i++) {
    const k = yCodes[i];
    const wi = weights[i];
    const zi = Z[i];

    let lin = 0;
    for (let j = 0; j < p; j++) {
      zT[j + 1] = -zi[j];
      lin += zi[j] * betas[j];
    }

    for (let m = 0; m < M; m++) {
      etas[m] = alphas[m] - lin;
      pdfs[m] = link.pdf(etas[m]);
    }
    for (let c = 0; c < K; c++) {
      const eU = c < K - 1 ? etas[c] : Infinity;
      const eL = c > 0 ? etas[c - 1] : -Infinity;
      probsI[c] = Math.max(link.diffCdf(eU, eL), EPS_PROB);
    }

    // Score vector evaluated at constrained MLE
    const pObs = probsI[k];
    if (k < K - 1) {
      const wgU = wi * (pdfs[k] / pObs);
      const offU = k * r;
      for (let a = 0; a < r; a++) grad[offU + a] += wgU * zT[a];
    }
    if (k > 0) {
      const wgL = wi * (pdfs[k - 1] / pObs);
      const offL = (k - 1) * r;
      for (let a = 0; a < r; a++) grad[offL + a] -= wgL * zT[a];
    }

    // Expected Fisher Information block contributions (block-tridiagonal across thresholds)
    for (let m = 0; m < M; m++) {
      const fm = pdfs[m];
      const wDiag = wi * fm * fm * (1 / probsI[m] + 1 / probsI[m + 1]);
      const offM = m * r;
      for (let a = 0; a < r; a++) {
        const wz = wDiag * zT[a];
        for (let b = a; b < r; b++) {
          const val = wz * zT[b];
          fisher[offM + a][offM + b] += val;
          if (b !== a) fisher[offM + b][offM + a] += val;
        }
      }

      if (m > 0) {
        const wOff = -wi * (fm * pdfs[m - 1]) / probsI[m];
        const offPrev = (m - 1) * r;
        for (let a = 0; a < r; a++) {
          const wz = wOff * zT[a];
          for (let b = 0; b < r; b++) {
            const val = wz * zT[b];
            fisher[offM + a][offPrev + b] += val;
            fisher[offPrev + b][offM + a] += val;
          }
        }
      }
    }
  }

  const sol = solveLinear(fisher, Array.from(grad));
  if (!sol || !sol.every(v => Number.isFinite(v))) {
    return {
      applicable: false,
      reason: 'Expected Fisher Information matrix for Score Test is numerically singular.'
    };
  }

  let scoreStat = 0;
  for (let a = 0; a < qGen; a++) scoreStat += grad[a] * sol[a];
  scoreStat = Math.max(0, scoreStat);
  const df = (M - 1) * p;
  const pValue = chiSquarePValue(scoreStat, df);

  return {
    applicable: true,
    chiSq: scoreStat,
    df,
    pValue
  };
}

// ============================================================================
// 4. CLASSIFICATION TABLE & ORDINAL KAPPA METRICS (Reusable: Multinomial)
// ============================================================================

export function computeClassificationSummary(yCodes, predictedClass, weights, yLabels) {
  const K = yLabels.length;
  const n = yCodes.length;
  const matrix = zeros(K, K);
  const rowTotals = new Float64Array(K);
  const colTotals = new Float64Array(K);
  let totalW = 0;
  let correctW = 0;

  for (let i = 0; i < n; i++) {
    const obs = yCodes[i];
    const pred = predictedClass[i];
    const wi = weights[i];
    matrix[obs][pred] += wi;
    rowTotals[obs] += wi;
    colTotals[pred] += wi;
    totalW += wi;
    if (obs === pred) correctW += wi;
  }

  const overallAccuracy = totalW > 0 ? (correctW / totalW) * 100 : 0;
  const perCategoryPct = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    perCategoryPct[k] = rowTotals[k] > 0 ? (matrix[k][k] / rowTotals[k]) * 100 : 0;
  }

  // Unweighted Cohen's Kappa & Quadratic Weighted Kappa (standard for ordinal scales)
  let pObs = totalW > 0 ? correctW / totalW : 0;
  let pExp = 0;
  let numQW = 0;
  let denQW = 0;
  const denomK = K > 1 ? (K - 1) * (K - 1) : 1;

  for (let a = 0; a < K; a++) {
    pExp += (rowTotals[a] / totalW) * (colTotals[a] / totalW);
    for (let b = 0; b < K; b++) {
      const distSq = ((a - b) * (a - b)) / denomK;
      const oProp = matrix[a][b] / totalW;
      const eProp = (rowTotals[a] / totalW) * (colTotals[b] / totalW);
      numQW += distSq * oProp;
      denQW += distSq * eProp;
    }
  }

  const cohenKappa = (1 - pExp) > 1e-12 ? (pObs - pExp) / (1 - pExp) : NaN;
  const weightedKappa = denQW > 1e-12 ? (1 - numQW / denQW) : NaN;

  return {
    matrix,
    rowTotals,
    colTotals,
    totalW,
    overallAccuracy,
    perCategoryPct,
    cohenKappa,
    weightedKappa
  };
}

// ============================================================================
// 5. VECTOR SVG PLOTS (Forest Plot + Predicted Category Probabilities Plot)
// ============================================================================

function escapeXml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function truncateLabel(str, maxLen = 28) {
  const s = String(str);
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
}

function niceTicks(minVal, maxVal, count = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal) || minVal === maxVal) {
    return [minVal - 1, minVal, minVal + 1];
  }
  const range = maxVal - minVal;
  const roughStep = range / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const norm = roughStep / mag;
  let step;
  if (norm < 1.5) step = 1 * mag;
  else if (norm < 3) step = 2 * mag;
  else if (norm < 7) step = 5 * mag;
  else step = 10 * mag;

  const start = Math.floor(minVal / step) * step;
  const end = Math.ceil(maxVal / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 0.5; v += step) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(6)));
  }
  return ticks;
}

/**
 * Plot 1: Coefficient / Odds Ratio Forest Plot (95% CI).
 * items: [{ label, est, ciLow, ciHigh, p }]
 */
export function buildForestPlotSVG(items, options = {}) {
  const {
    useOR = false,
    ciLevel = 95,
    title = useOR ? `Odds Ratios (${ciLevel}% CI)` : `Location Parameter Estimates (${ciLevel}% CI)`
  } = options;

  const valid = items.filter(it => Number.isFinite(it.est) && Number.isFinite(it.ciLow) && Number.isFinite(it.ciHigh));
  if (valid.length === 0) return null;

  const W = 620;
  const margin = { top: 44, right: 105, bottom: 48, left: 190 };
  const rowH = 30;
  const plotH = Math.max(110, valid.length * rowH + 16);
  const H = margin.top + plotH + margin.bottom;
  const plotW = W - margin.left - margin.right;

  // Always plot on linear scale of log-odds (or raw estimate); display exp(x) tick labels if useOR
  let minX = 0;
  let maxX = 0;
  for (const it of valid) {
    minX = Math.min(minX, it.ciLow, it.est);
    maxX = Math.max(maxX, it.ciHigh, it.est);
  }
  const pad = Math.max((maxX - minX) * 0.12, 0.25);
  minX -= pad;
  maxX += pad;
  const ticks = niceTicks(minX, maxX, 5);
  const domMin = Math.min(minX, ticks[0]);
  const domMax = Math.max(maxX, ticks[ticks.length - 1]);

  const xScale = v => margin.left + ((v - domMin) / (domMax - domMin)) * plotW;
  const refX = xScale(0);

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<text x="${W / 2}" y="24" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1e293b">${escapeXml(title)}</text>`;

  // Grid & x-axis ticks
  for (const tk of ticks) {
    const tx = xScale(tk);
    svg += `<line x1="${tx.toFixed(1)}" y1="${margin.top}" x2="${tx.toFixed(1)}" y2="${margin.top + plotH}" stroke="#e2e8f0" stroke-width="1"/>`;
    const lbl = useOR ? Math.exp(tk).toFixed(tk < -2 ? 3 : (tk > 2 ? 1 : 2)) : tk.toFixed(2);
    svg += `<text x="${tx.toFixed(1)}" y="${margin.top + plotH + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${escapeXml(lbl)}</text>`;
  }

  // Reference line (0 for Estimate, 1 for OR)
  svg += `<line x1="${refX.toFixed(1)}" y1="${margin.top}" x2="${refX.toFixed(1)}" y2="${margin.top + plotH}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4,3"/>`;

  // Plot frame bottom & left
  svg += `<line x1="${margin.left}" y1="${margin.top + plotH}" x2="${margin.left + plotW}" y2="${margin.top + plotH}" stroke="#64748b" stroke-width="1.2"/>`;
  svg += `<line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${margin.top + plotH}" stroke="#64748b" stroke-width="1.2"/>`;

  // Rows
  valid.forEach((it, idx) => {
    const cy = margin.top + 20 + idx * rowH;
    const xL = xScale(it.ciLow);
    const xH = xScale(it.ciHigh);
    const xE = xScale(it.est);
    const isSig = Number.isFinite(it.p) && it.p < 0.05;
    const color = isSig ? '#1d4ed8' : '#64748b';

    if (idx % 2 === 1) {
      svg += `<rect x="${margin.left}" y="${(cy - rowH / 2).toFixed(1)}" width="${plotW}" height="${rowH}" fill="#f8fafc"/>`;
    }

    // Label left
    svg += `<text x="${margin.left - 10}" y="${(cy + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#1e293b">${escapeXml(truncateLabel(it.label, 27))}</text>`;

    // CI whisker + caps
    svg += `<line x1="${xL.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${xH.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${color}" stroke-width="2"/>`;
    svg += `<line x1="${xL.toFixed(1)}" y1="${(cy - 4).toFixed(1)}" x2="${xL.toFixed(1)}" y2="${(cy + 4).toFixed(1)}" stroke="${color}" stroke-width="1.6"/>`;
    svg += `<line x1="${xH.toFixed(1)}" y1="${(cy - 4).toFixed(1)}" x2="${xH.toFixed(1)}" y2="${(cy + 4).toFixed(1)}" stroke="${color}" stroke-width="1.6"/>`;

    // Point estimate
    svg += `<circle cx="${xE.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="${color}" stroke="#ffffff" stroke-width="1"/>`;

    // Numeric annotation right
    const valTxt = useOR ? Math.exp(it.est).toFixed(3) : it.est.toFixed(3);
    const sigStar = Number.isFinite(it.p) ? (it.p < 0.001 ? '***' : it.p < 0.01 ? '**' : it.p < 0.05 ? '*' : '') : '';
    svg += `<text x="${margin.left + plotW + 10}" y="${(cy + 4).toFixed(1)}" text-anchor="start" font-size="10.5" fill="#334155">${escapeXml(valTxt + sigStar)}</text>`;
  });

  // Axis label
  const xLabel = useOR ? 'Odds Ratio (Log Scale, Reference = 1.0)' : 'Location Coefficient Estimate (Reference = 0.0)';
  svg += `<text x="${margin.left + plotW / 2}" y="${H - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">${escapeXml(xLabel)}</text>`;
  svg += '</svg>';

  return svg;
}

/**
 * Plot 2: Predicted Category Probabilities Plot.
 * Varies the primary covariate smoothly (or primary factor across levels) while
 * holding other covariates at weighted means and other factors at their reference level.
 */
export function buildPredictedProbPlotSVG(dataset, fullFit) {
  const { covariates, factors, varSpecs, rawRecords, yLevels, yLabels, evaluateRow } = dataset;
  const K = yLevels.length;
  const link = getOrdinalLink(fullFit.linkId);
  const alphas = fullFit.alphas;
  const betasFull = fullFit.betasFull;

  const isCovMode = covariates.length > 0;
  const focalVar = isCovMode ? covariates[0] : (factors.length > 0 ? factors[0] : null);
  if (!focalVar) return null;

  // Baseline record: covariates at weighted mean, factors at reference level
  const baseRec = {};
  for (const c of covariates) baseRec[c] = varSpecs[c].mean;
  for (const f of factors) baseRec[f] = varSpecs[f].levels[varSpecs[f].refIndex];

  function evalProbsAt(rec) {
    const row = evaluateRow(rec);
    let lin = 0;
    for (let j = 0; j < betasFull.length; j++) lin += row[j] * betasFull[j];
    const pk = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      const eU = k < K - 1 ? (alphas[k] - lin) : Infinity;
      const eL = k > 0 ? (alphas[k - 1] - lin) : -Infinity;
      pk[k] = Math.max(0, Math.min(1, link.diffCdf(eU, eL)));
    }
    return pk;
  }

  const palette = ['#1d4ed8', '#059669', '#d97706', '#dc2626', '#7c3aed', '#0891b2', '#be185d', '#4d7c0f'];
  const W = 620;
  const H = 330;
  const margin = { top: 44, right: 150, bottom: 52, left: 62 };
  const plotW = W - margin.left - margin.right;
  const plotH = H - margin.top - margin.bottom;

  const yScale = p => margin.top + plotH - p * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<text x="${(margin.left + plotW / 2).toFixed(1)}" y="24" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1e293b">Predicted Category Probabilities by ${escapeXml(focalVar)}</text>`;

  // Horizontal grid & Y axis (0.0 to 1.0)
  for (let t = 0; t <= 5; t++) {
    const pv = t * 0.2;
    const py = yScale(pv);
    svg += `<line x1="${margin.left}" y1="${py.toFixed(1)}" x2="${margin.left + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${margin.left - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${pv.toFixed(1)}</text>`;
  }

  if (isCovMode) {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < rawRecords.length; i++) {
      const val = Number(rawRecords[i][focalVar]);
      if (val < minV) minV = val;
      if (val > maxV) maxV = val;
    }
    if (!Number.isFinite(minV) || !Number.isFinite(maxV) || minV === maxV) return null;

    const xTicks = niceTicks(minV, maxV, 5);
    const xScale = v => margin.left + ((v - minV) / (maxV - minV)) * plotW;

    for (const tk of xTicks) {
      if (tk < minV - 1e-9 || tk > maxV + 1e-9) continue;
      const tx = xScale(tk);
      svg += `<line x1="${tx.toFixed(1)}" y1="${margin.top}" x2="${tx.toFixed(1)}" y2="${margin.top + plotH}" stroke="#f1f5f9" stroke-width="1"/>`;
      svg += `<text x="${tx.toFixed(1)}" y="${margin.top + plotH + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${escapeXml(Number(tk.toPrecision(4)))}</text>`;
    }

    const nGrid = 45;
    const series = Array.from({ length: K }, () => []);
    for (let g = 0; g <= nGrid; g++) {
      const xv = minV + (g / nGrid) * (maxV - minV);
      const pk = evalProbsAt({ ...baseRec, [focalVar]: xv });
      const px = xScale(xv);
      for (let k = 0; k < K; k++) {
        series[k].push(`${px.toFixed(1)},${yScale(pk[k]).toFixed(1)}`);
      }
    }

    for (let k = 0; k < K; k++) {
      const col = palette[k % palette.length];
      svg += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${series[k].join(' ')}"/>`;
    }
  } else {
    const sp = varSpecs[focalVar];
    const L = sp.levels.length;
    const xScaleIdx = idx => margin.left + (L === 1 ? plotW / 2 : (idx / (L - 1)) * (plotW * 0.84) + plotW * 0.08);
    const series = Array.from({ length: K }, () => []);

    for (let li = 0; li < L; li++) {
      const px = xScaleIdx(li);
      const pk = evalProbsAt({ ...baseRec, [focalVar]: sp.levels[li] });
      svg += `<line x1="${px.toFixed(1)}" y1="${margin.top}" x2="${px.toFixed(1)}" y2="${margin.top + plotH}" stroke="#f1f5f9" stroke-width="1"/>`;
      svg += `<text x="${px.toFixed(1)}" y="${margin.top + plotH + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${escapeXml(truncateLabel(sp.levelLabels[li], 14))}</text>`;
      for (let k = 0; k < K; k++) {
        series[k].push({ x: px, y: yScale(pk[k]) });
      }
    }

    for (let k = 0; k < K; k++) {
      const col = palette[k % palette.length];
      const pts = series[k].map(pt => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ');
      svg += `<polyline fill="none" stroke="${col}" stroke-width="2.1" points="${pts}"/>`;
      for (const pt of series[k]) {
        svg += `<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="3.8" fill="${col}" stroke="#ffffff" stroke-width="1"/>`;
      }
    }
  }

  // Axes
  svg += `<line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${margin.top + plotH}" stroke="#64748b" stroke-width="1.2"/>`;
  svg += `<line x1="${margin.left}" y1="${margin.top + plotH}" x2="${margin.left + plotW}" y2="${margin.top + plotH}" stroke="#64748b" stroke-width="1.2"/>`;
  svg += `<text x="${(margin.left + plotW / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">${escapeXml(focalVar)}</text>`;
  svg += `<text x="18" y="${(margin.top + plotH / 2).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 18 ${(margin.top + plotH / 2).toFixed(1)})">Predicted Probability</text>`;

  // Legend on right
  const legX = margin.left + plotW + 16;
  svg += `<text x="${legX}" y="${margin.top + 10}" font-size="11" font-weight="600" fill="#1e293b">${escapeXml(truncateLabel(dataset.dependent, 18))}</text>`;
  for (let k = 0; k < K; k++) {
    const ly = margin.top + 28 + k * 20;
    if (ly > H - 18) break;
    const col = palette[k % palette.length];
    svg += `<line x1="${legX}" y1="${ly}" x2="${legX + 16}" y2="${ly}" stroke="${col}" stroke-width="2.5"/>`;
    svg += `<text x="${legX + 22}" y="${ly + 4}" font-size="10.5" fill="#334155">${escapeXml(truncateLabel(yLabels[k], 16))}</text>`;
  }

  svg += '</svg>';
  return svg;
}
