/**
 * js/modules/panel/panelAdvancedEstimators.js
 * Advanced Static Panel Data Estimators for SAT (Statistikian Analytic Tools)
 *
 * Estimators:
 *  - fitPanelFgls   : Feasible GLS (STATA `xtgls` / EViews EGLS)
 *                     Supports iid / heteroskedastic / correlated (SUR-Parks) panels,
 *                     independent / common AR(1) / panel-specific AR(1), and iterative IGLS.
 *  - fitPanelPcse   : Panel-Corrected Standard Errors (Beck & Katz, 1995; STATA `xtpcse`)
 *                     Supports OLS & Prais-Winsten AR(1)/PSAR(1), pairwise/casewise/hetonly Sigma.
 *  - fitFamaMacBeth : Fama-MacBeth (1973) Two-Step Cross-Sectional Regression
 *                     (STATA `xtfmb` / Python `linearmodels`) with Classical or Newey-West SE.
 */

import {
  prependIntercept,
  qrSolveRankRevealing
} from "./panelData.js";

import {
  computeAutoBartlettLag,
  enforcePsdMatrix,
  sandwichProduct,
  computeCoefficientInference,
  computeJointWaldTest
} from "./panelVce.js";

import {
  computePanelR2Decomposition,
  computePanelTypeIIITests
} from "./panelCoreEstimators.js";

/* ============================================================================
 * 1. INTERNAL LINEAR ALGEBRA & PRAIS-WINSTEN AR(1) HELPERS
 * ========================================================================== */

function sliceColumns(X, keptCols) {
  const N = X.length;
  const r = keptCols.length;
  const out = new Array(N);
  for (let i = 0; i < N; i++) {
    const src = X[i];
    const row = new Float64Array(r);
    for (let j = 0; j < r; j++) row[j] = src[keptCols[j]];
    out[i] = row;
  }
  return out;
}

function choleskyLower(A) {
  const n = A.length;
  const L = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (!(s > 1e-14)) return null;
        L[i][j] = Math.sqrt(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  return L;
}

function invertLowerTriangular(L) {
  const n = L.length;
  const inv = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    inv[i][i] = 1 / L[i][i];
    for (let j = 0; j < i; j++) {
      let s = 0;
      for (let k = j; k < i; k++) s += L[i][k] * inv[k][j];
      inv[i][j] = -s / L[i][i];
    }
  }
  return inv;
}

function clampRho(val) {
  if (!Number.isFinite(val)) return 0;
  return Math.max(-0.98, Math.min(0.98, val));
}

/**
 * Estimates common AR(1) or panel-specific AR(1) coefficients from residuals
 * using consecutive calendar lag pairs (gap-aware).
 */
function estimateAr1Params(residuals, panel, corrType) {
  const { N, G, lag1Idx, entityOfRow } = panel;
  const rhoByEntity = new Float64Array(G);

  if (corrType === "independent") {
    return { rhoByEntity, commonRho: 0, nPairsTotal: 0 };
  }

  let numAll = 0;
  let denAll = 0;
  let nPairsAll = 0;

  const numG = new Float64Array(G);
  const denG = new Float64Array(G);
  const cntG = new Int32Array(G);

  for (let i = 0; i < N; i++) {
    const prev = lag1Idx[i];
    if (prev === -1) continue;
    const eCur = residuals[i];
    const ePrv = residuals[prev];
    const g = entityOfRow[i];

    numAll += eCur * ePrv;
    denAll += ePrv * ePrv;
    nPairsAll++;

    numG[g] += eCur * ePrv;
    denG[g] += ePrv * ePrv;
    cntG[g]++;
  }

  const commonRho = denAll > 1e-18 ? clampRho(numAll / denAll) : 0;

  if (corrType === "ar1") {
    rhoByEntity.fill(commonRho);
  } else {
    for (let g = 0; g < G; g++) {
      rhoByEntity[g] =
        cntG[g] >= 2 && denG[g] > 1e-18 ? clampRho(numG[g] / denG[g]) : commonRho;
    }
  }

  return { rhoByEntity, commonRho, nPairsTotal: nPairsAll };
}

/**
 * Applies gap-aware Prais-Winsten transformation to y and X (N x P).
 * Preserves all N observations and returns Jacobian log-det adjustment for MLE/FGLS LL.
 */
function applyPraisWinsten(y, X, panel, rhoByEntity) {
  const { N, lag1Idx, entityOfRow } = panel;
  const P = X[0].length;
  const yStar = new Float64Array(N);
  const XStar = new Array(N);
  let logJacobian = 0;

  for (let i = 0; i < N; i++) {
    const g = entityOfRow[i];
    const rho = rhoByEntity[g];
    const prev = lag1Idx[i];
    const row = X[i];
    const out = new Float64Array(P);

    if (prev === -1) {
      const scale = Math.sqrt(Math.max(1e-6, 1 - rho * rho));
      yStar[i] = scale * y[i];
      for (let j = 0; j < P; j++) out[j] = scale * row[j];
      logJacobian += Math.log(scale);
    } else {
      yStar[i] = y[i] - rho * y[prev];
      const rowPrev = X[prev];
      for (let j = 0; j < P; j++) out[j] = row[j] - rho * rowPrev[j];
    }
    XStar[i] = out;
  }

  return { yStar, XStar, logJacobian };
}

/**
 * Computes raw-scale linear predictor X_kept * beta_slopes.
 */
function computeSlopePredictor(X, keptMeta, beta) {
  const N = X.length;
  const xb = new Float64Array(N);
  const slopeIdx = [];
  const origCols = [];
  for (let p = 0; p < keptMeta.length; p++) {
    if (!keptMeta[p].isIntercept) {
      slopeIdx.push(p);
      origCols.push(keptMeta[p].origColIdx);
    }
  }
  for (let i = 0; i < N; i++) {
    const row = X[i];
    let s = 0;
    for (let k = 0; k < slopeIdx.length; k++) {
      s += row[origCols[k]] * beta[slopeIdx[k]];
    }
    xb[i] = s;
  }
  return { xb, slopeIdx };
}

/**
 * Builds standardized parameter rows including omitted collinear variables.
 */
function buildAdvancedParameterRows(allMeta, keptCols, beta, inference, omittedReasonFn = null) {
  const posMap = new Map();
  keptCols.forEach((c, pos) => posMap.set(c, pos));
  const rows = [];

  for (let c = 0; c < allMeta.length; c++) {
    const meta = allMeta[c];
    if (posMap.has(c)) {
      const p = posMap.get(c);
      rows.push({
        name: meta.name,
        label: meta.label,
        termName: meta.termName,
        origColIdx: meta.origColIdx,
        isIntercept: Boolean(meta.isIntercept),
        omitted: false,
        omittedReason: null,
        estimate: beta[p],
        se: inference.se[p],
        stat: inference.stat[p],
        statType: inference.statType,
        pValue: inference.pValue[p],
        ciLower: inference.ciLower[p],
        ciUpper: inference.ciUpper[p],
        stdBeta: NaN
      });
    } else {
      rows.push({
        name: meta.name,
        label: meta.label,
        termName: meta.termName,
        origColIdx: meta.origColIdx,
        isIntercept: Boolean(meta.isIntercept),
        omitted: true,
        omittedReason: omittedReasonFn ? omittedReasonFn(meta) : "Collinear (omitted)",
        estimate: NaN,
        se: NaN,
        stat: NaN,
        statType: inference.statType,
        pValue: NaN,
        ciLower: NaN,
        ciUpper: NaN,
        stdBeta: NaN
      });
    }
  }
  return rows;
}

/* ============================================================================
 * 2. FEASIBLE GLS (STATA xtgls / EVIEWS EGLS PARITY)
 * ========================================================================== */

/**
 * Fits Panel Feasible Generalized Least Squares (FGLS / Iterative IGLS).
 *
 * @param {object} panel
 * @param {object} options - {
 *   includeIntercept: true,
 *   fglsPanels: "heteroskedastic" | "iid" | "correlated",
 *   fglsCorr: "independent" | "ar1" | "psar1",
 *   fglsIterative: false,
 *   maxIter: 25,
 *   smallSample: false,
 *   ciLevel: 95
 * }
 */
export function fitPanelFgls(panel, options = {}) {
  const includeIntercept =
    options.includeIntercept !== undefined ? Boolean(options.includeIntercept) : true;
  let panelError = options.fglsPanels || "heteroskedastic";
  const corrType = options.fglsCorr || "independent";
  const iterative = Boolean(options.fglsIterative);
  const maxIter = iterative ? Math.max(2, Math.min(50, Number(options.maxIter || 25))) : 1;
  const smallSample = Boolean(options.smallSample);
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;

  const { N, G, T, y, X, colSpecs, termSpecs, entities, times, entityOfRow, structure } = panel;
  const warnings = [];

  // Validate Cross-Section SUR / Parks feasibility
  if (panelError === "correlated") {
    if (!structure.isBalanced) {
      warnings.push(
        "Cross-sectionally correlated FGLS (Parks SUR) requires a balanced panel; switched to panel-level heteroskedastic FGLS."
      );
      panelError = "heteroskedastic";
    } else if (T <= G) {
      warnings.push(
        `Cross-sectionally correlated FGLS (Parks SUR) requires T > G (current T = ${T}, G = ${G}); switched to panel-level heteroskedastic FGLS.`
      );
      panelError = "heteroskedastic";
    }
  }

  const XDesignFull = includeIntercept ? prependIntercept(X) : X;
  const allMeta = [];
  if (includeIntercept) {
    allMeta.push({
      name: "(Intercept)",
      label: "(Intercept)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true
    });
  }
  for (let j = 0; j < colSpecs.length; j++) {
    allMeta.push({
      name: colSpecs[j].name,
      label: colSpecs[j].label,
      termName: colSpecs[j].termName,
      origColIdx: j,
      isIntercept: false
    });
  }

  // Step 0: Initial OLS to identify rank-revealed basis and initial residuals
  const ols0 = qrSolveRankRevealing(XDesignFull, y, null, { relTol: 1e-7 });
  const r = ols0.rank;
  if (r === 0 || N <= r) {
    return {
      estimator: "fgls",
      estimatorLabel: "Feasible GLS (FGLS)",
      effect: "none",
      error: "Insufficient degrees of freedom or full collinearity in FGLS design matrix."
    };
  }

  const keptCols = ols0.keptCols;
  const keptMeta = keptCols.map((c) => allMeta[c]);
  const XKeptRaw = sliceColumns(XDesignFull, keptCols);

  let beta = Float64Array.from(ols0.beta);
  let cov = null;
  let residualsRaw = Float64Array.from(ols0.residuals);
  let residualsStar = Float64Array.from(ols0.residuals);
  let rhoInfo = { rhoByEntity: new Float64Array(G), commonRho: 0, nPairsTotal: 0 };
  let logLik = NaN;
  let rssWeighted = ols0.rss;
  let sigmaPanel = null;
  let iterationsRun = 0;
  let converged = !iterative;

  for (let iter = 0; iter < maxIter; iter++) {
    iterationsRun = iter + 1;
    const prevBeta = Float64Array.from(beta);

    // 1) AR(1) / PSAR(1) estimation & Prais-Winsten transformation
    let yWork = y;
    let XWork = XKeptRaw;
    let logJac = 0;

    if (corrType !== "independent") {
      rhoInfo = estimateAr1Params(residualsRaw, panel, corrType);
      const pw = applyPraisWinsten(y, XKeptRaw, panel, rhoInfo.rhoByEntity);
      yWork = pw.yStar;
      XWork = pw.XStar;
      logJac = pw.logJacobian;

      // Recompute transformed residuals using current beta (or 1-step PW OLS on iter 0)
      if (iter === 0) {
        const pwOls = qrSolveRankRevealing(XWork, yWork, null, { relTol: 1e-8 });
        beta = pwOls.beta;
        residualsStar = pwOls.residuals;
      } else {
        residualsStar = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          let yh = 0;
          for (let j = 0; j < r; j++) yh += XWork[i][j] * beta[j];
          residualsStar[i] = yWork[i] - yh;
        }
      }
    } else {
      residualsStar = residualsRaw;
    }

    // 2) Cross-sectional covariance step
    if (panelError === "iid") {
      const qr = qrSolveRankRevealing(XWork, yWork, null, { relTol: 1e-8 });
      beta = qr.beta;
      residualsStar = qr.residuals;
      const sigma2 = Math.max(1e-18, qr.rss / N);
      const dfScale = smallSample ? N / Math.max(1, N - r) : 1;
      cov = qr.XtXInv.map((row) => {
        const out = new Float64Array(r);
        for (let j = 0; j < r; j++) out[j] = row[j] * sigma2 * dfScale;
        return out;
      });
      rssWeighted = qr.rss;
      logLik = -0.5 * N * (Math.log(2 * Math.PI) + 1 + Math.log(sigma2)) + logJac;
    } else if (panelError === "heteroskedastic") {
      // Estimate per-entity variance sigma_g^2 = (1 / T_g) * sum e*_gt^2
      const sig2G = new Float64Array(G);
      let globalRSS = 0;
      for (let i = 0; i < N; i++) globalRSS += residualsStar[i] * residualsStar[i];
      const floorVar = Math.max(1e-14, 1e-8 * (globalRSS / N));

      for (let g = 0; g < G; g++) {
        const rows = entities[g].rowIndices;
        let ss = 0;
        for (let p = 0; p < rows.length; p++) {
          const e = residualsStar[rows[p]];
          ss += e * e;
        }
        sig2G[g] = Math.max(floorVar, ss / Math.max(1, rows.length));
      }
      sigmaPanel = sig2G;

      const invVarW = new Float64Array(N);
      for (let i = 0; i < N; i++) invVarW[i] = 1 / sig2G[entityOfRow[i]];

      const qr = qrSolveRankRevealing(XWork, yWork, invVarW, { relTol: 1e-8 });
      beta = qr.beta;
      residualsStar = qr.residuals;
      rssWeighted = qr.rss;

      const dfScale = smallSample ? N / Math.max(1, N - r) : 1;
      cov = qr.XtXInv.map((row) => {
        const out = new Float64Array(r);
        for (let j = 0; j < r; j++) out[j] = row[j] * dfScale;
        return out;
      });

      let logDetSum = 0;
      for (let g = 0; g < G; g++) logDetSum += entities[g].T_i * Math.log(sig2G[g]);
      logLik = -0.5 * N * Math.log(2 * Math.PI) - 0.5 * logDetSum - 0.5 * qr.rss + logJac;
    } else {
      // Cross-Section SUR / Parks (balanced panel, T > G)
      // Build G x G Sigma = (1 / T) * sum_t e*_t e*_t'
      const Sigma = Array.from({ length: G }, () => new Float64Array(G));
      const eAtTime = new Float64Array(G);

      for (let t = 0; t < T; t++) {
        const tRows = times[t].rowIndices;
        for (let p = 0; p < tRows.length; p++) {
          const idx = tRows[p];
          eAtTime[entityOfRow[idx]] = residualsStar[idx];
        }
        for (let a = 0; a < G; a++) {
          const ea = eAtTime[a];
          for (let b = a; b < G; b++) Sigma[a][b] += ea * eAtTime[b];
        }
      }
      for (let a = 0; a < G; a++) {
        for (let b = a; b < G; b++) {
          Sigma[a][b] /= T;
          Sigma[b][a] = Sigma[a][b];
        }
      }

      let L = choleskyLower(Sigma);
      if (!L) {
        // Tiny ridge stabilization for near-singular cross-sectional covariance
        let tr = 0;
        for (let g = 0; g < G; g++) tr += Sigma[g][g];
        const eps = 1e-8 * Math.max(1e-12, tr / G);
        for (let g = 0; g < G; g++) Sigma[g][g] += eps;
        L = choleskyLower(Sigma);
      }

      if (!L) {
        warnings.push(
          "Cross-sectional error covariance matrix was singular; switched to panel-level heteroskedastic FGLS."
        );
        panelError = "heteroskedastic";
        iter--;
        continue;
      }

      const LInv = invertLowerTriangular(L);
      let logDetSigma = 0;
      for (let g = 0; g < G; g++) logDetSigma += 2 * Math.log(L[g][g]);

      // Whiten each time slice: yTilde_t = L^-1 y*_t, XTilde_t = L^-1 X*_t
      const yWhite = new Float64Array(N);
      const XWhite = Array.from({ length: N }, () => new Float64Array(r));
      const rowPosByEntity = new Int32Array(G);

      for (let t = 0; t < T; t++) {
        const tRows = times[t].rowIndices;
        for (let p = 0; p < tRows.length; p++) {
          const idx = tRows[p];
          rowPosByEntity[entityOfRow[idx]] = idx;
        }
        for (let a = 0; a < G; a++) {
          const outIdx = rowPosByEntity[a];
          let sy = 0;
          const outRow = XWhite[outIdx];
          for (let b = 0; b <= a; b++) {
            const linv = LInv[a][b];
            const srcIdx = rowPosByEntity[b];
            sy += linv * yWork[srcIdx];
            const srcX = XWork[srcIdx];
            for (let j = 0; j < r; j++) outRow[j] += linv * srcX[j];
          }
          yWhite[outIdx] = sy;
        }
      }

      const qr = qrSolveRankRevealing(XWhite, yWhite, null, { relTol: 1e-8 });
      beta = qr.beta;
      rssWeighted = qr.rss;
      const dfScale = smallSample ? N / Math.max(1, N - r) : 1;
      cov = qr.XtXInv.map((row) => {
        const out = new Float64Array(r);
        for (let j = 0; j < r; j++) out[j] = row[j] * dfScale;
        return out;
      });

      // Recompute transformed residuals e*_it
      residualsStar = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        let yh = 0;
        for (let j = 0; j < r; j++) yh += XWork[i][j] * beta[j];
        residualsStar[i] = yWork[i] - yh;
      }

      logLik = -0.5 * N * Math.log(2 * Math.PI) - 0.5 * T * logDetSigma - 0.5 * qr.rss + logJac;
    }

    // Update raw level residuals
    residualsRaw = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      let yh = 0;
      for (let j = 0; j < r; j++) yh += XKeptRaw[i][j] * beta[j];
      residualsRaw[i] = y[i] - yh;
    }

    if (iterative) {
      let maxDiff = 0;
      for (let j = 0; j < r; j++) {
        const d = Math.abs(beta[j] - prevBeta[j]) / Math.max(1, Math.abs(beta[j]));
        if (d > maxDiff) maxDiff = d;
      }
      if (maxDiff < 1e-6) {
        converged = true;
        break;
      }
    }
  }

  if (iterative && !converged) {
    warnings.push(`Iterative FGLS reached maximum iterations (${maxIter}) before strict 1e-6 convergence.`);
  }

  const dfResid = Math.max(1, N - r);
  const inf = computeCoefficientInference(beta, cov, {
    dfInference: dfResid,
    useT: smallSample,
    ciLevel
  });

  const { xb, slopeIdx } = computeSlopePredictor(X, keptMeta, beta);
  const fittedRaw = new Float64Array(N);
  for (let i = 0; i < N; i++) fittedRaw[i] = y[i] - residualsRaw[i];

  const r2Decomp = computePanelR2Decomposition(y, xb, panel, "individual", null);

  // Raw-level RSS & RMSE for reporting
  let rawRss = 0;
  let meanY = 0;
  for (let i = 0; i < N; i++) meanY += y[i];
  meanY /= N;
  let tss = 0;
  for (let i = 0; i < N; i++) {
    rawRss += residualsRaw[i] * residualsRaw[i];
    const dy = y[i] - meanY;
    tss += dy * dy;
  }

  // Information criteria parameter count
  const nCovParams =
    panelError === "iid"
      ? 1
      : panelError === "heteroskedastic"
      ? G
      : (G * (G + 1)) / 2;
  const nArParams = corrType === "independent" ? 0 : corrType === "ar1" ? 1 : G;
  const kIC = r + nCovParams + nArParams;
  const aic = Number.isFinite(logLik) ? -2 * logLik + 2 * kIC : NaN;
  const bic = Number.isFinite(logLik) ? -2 * logLik + kIC * Math.log(N) : NaN;

  const jointTest = computeJointWaldTest(beta, cov, slopeIdx, {
    dfDenom: dfResid,
    useF: smallSample
  });
  const typeIII = computePanelTypeIIITests(beta, cov, keptMeta, termSpecs, {
    dfDenom: dfResid,
    useF: smallSample
  });

  const parameters = buildAdvancedParameterRows(allMeta, keptCols, beta, inf);

  const panelLabels = {
    iid: "Homoskedastic",
    heteroskedastic: "Heteroskedastic",
    correlated: "Correlated (SUR/Parks)"
  };
  const corrLabels = {
    independent: "No AR(1)",
    ar1: "Common AR(1)",
    psar1: "Panel-Specific AR(1)"
  };

  return {
    estimator: "fgls",
    estimatorLabel: `${iterative ? "Iterated " : ""}Feasible GLS (${panelLabels[panelError]}, ${corrLabels[corrType]})`,
    effect: "none",
    fglsPanels: panelError,
    fglsCorr: corrType,
    fglsIterative: iterative,
    iterationsRun,
    converged,
    rhoCommon: rhoInfo.commonRho,
    rhoByEntity: Array.from(rhoInfo.rhoByEntity),
    sigmaPanel: sigmaPanel ? Array.from(sigmaPanel) : null,
    N,
    G,
    T,
    rank: r,
    kSlopes: slopeIdx.length,
    dfAbsorbed: 0,
    dfResid,
    includeIntercept,
    beta,
    cov,
    keptParamMeta: keptMeta,
    parameters,
    droppedLabels: ols0.droppedCols.map((c) => allMeta[c].label),
    vce: {
      vceType: "fgls_asymptotic",
      vceLabel: `FGLS Asymptotic (${panelLabels[panelError]} / ${corrLabels[corrType]})`,
      dfInference: dfResid,
      useT: smallSample,
      warnings: []
    },
    fit: {
      r2: r2Decomp.r2Overall,
      adjR2: tss > 0 ? 1 - (1 - r2Decomp.r2Overall) * ((N - 1) / dfResid) : NaN,
      r2Within: r2Decomp.r2Within,
      r2Between: r2Decomp.r2Between,
      r2Overall: r2Decomp.r2Overall,
      rss: rawRss,
      rssWeighted,
      tss,
      rmse: Math.sqrt(rawRss / dfResid),
      sigmaE: Math.sqrt(rawRss / dfResid),
      logLik,
      aic,
      bic,
      nParamsIC: kIC
    },
    jointTest,
    typeIII,
    fitted: fittedRaw,
    xBeta: xb,
    residuals: residualsStar,
    rawResiduals: residualsRaw,
    warnings
  };
}

/* ============================================================================
 * 3. PANEL-CORRECTED STANDARD ERRORS (BECK & KATZ, 1995 — STATA xtpcse)
 * ========================================================================== */

/**
 * Fits OLS or Prais-Winsten AR(1)/PSAR(1) with Beck & Katz (1995) PCSE.
 *
 * @param {object} panel
 * @param {object} options - {
 *   includeIntercept: true,
 *   pcseCorr: "independent" | "ar1" | "psar1",
 *   pcseSigmaMode: "pairwise" | "casewise" | "hetonly",
 *   pcseNmk: false,
 *   smallSample: false,
 *   ciLevel: 95
 * }
 */
export function fitPanelPcse(panel, options = {}) {
  const includeIntercept =
    options.includeIntercept !== undefined ? Boolean(options.includeIntercept) : true;
  const corrType = options.pcseCorr || "independent";
  let sigmaMode = options.pcseSigmaMode || "pairwise";
  const nmk = Boolean(options.pcseNmk);
  const smallSample = Boolean(options.smallSample);
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;

  const { N, G, T, y, X, colSpecs, termSpecs, times, entityOfRow, timeOfRow } = panel;
  const warnings = [];

  const XDesignFull = includeIntercept ? prependIntercept(X) : X;
  const allMeta = [];
  if (includeIntercept) {
    allMeta.push({
      name: "(Intercept)",
      label: "(Intercept)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true
    });
  }
  for (let j = 0; j < colSpecs.length; j++) {
    allMeta.push({
      name: colSpecs[j].name,
      label: colSpecs[j].label,
      termName: colSpecs[j].termName,
      origColIdx: j,
      isIntercept: false
    });
  }

  // Step 1: OLS or Prais-Winsten AR(1)/PSAR(1)
  const ols0 = qrSolveRankRevealing(XDesignFull, y, null, { relTol: 1e-7 });
  const r0 = ols0.rank;
  if (r0 === 0 || N <= r0) {
    return {
      estimator: "pcse",
      estimatorLabel: "Panel-Corrected Standard Errors (PCSE)",
      effect: "none",
      error: "Insufficient degrees of freedom or full collinearity in PCSE design matrix."
    };
  }

  let qrFinal = ols0;
  let XWork = sliceColumns(XDesignFull, ols0.keptCols);
  let yWork = y;
  let keptCols = ols0.keptCols;
  let rhoInfo = { rhoByEntity: new Float64Array(G), commonRho: 0, nPairsTotal: 0 };

  if (corrType !== "independent") {
    rhoInfo = estimateAr1Params(ols0.residuals, panel, corrType);
    const pw = applyPraisWinsten(y, XWork, panel, rhoInfo.rhoByEntity);
    yWork = pw.yStar;
    XWork = pw.XStar;
    const pwQr = qrSolveRankRevealing(XWork, yWork, null, { relTol: 1e-7 });
    if (pwQr.rank < XWork[0].length) {
      keptCols = pwQr.keptCols.map((idx) => keptCols[idx]);
      XWork = sliceColumns(XWork, pwQr.keptCols);
    }
    qrFinal = pwQr;
  }

  const r = qrFinal.rank;
  const dfResid = Math.max(1, N - r);
  const keptMeta = keptCols.map((c) => allMeta[c]);
  const eStar = qrFinal.residuals;

  // Step 2: Estimate G x G contemporaneous residual covariance Sigma
  // Map residuals into G x T matrix (NaN if missing)
  const eGrid = Array.from({ length: G }, () => new Float64Array(T).fill(NaN));
  for (let i = 0; i < N; i++) {
    eGrid[entityOfRow[i]][timeOfRow[i]] = eStar[i];
  }

  let commonTimes = [];
  if (sigmaMode === "casewise") {
    for (let t = 0; t < T; t++) {
      if (times[t].N_t === G) commonTimes.push(t);
    }
    if (commonTimes.length === 0) {
      warnings.push(
        "No common time periods contain all entities for casewise PCSE covariance; switched to pairwise covariance."
      );
      sigmaMode = "pairwise";
    }
  }

  const Sigma = Array.from({ length: G }, () => new Float64Array(G));
  const nmkScale = nmk ? N / dfResid : 1;

  if (sigmaMode === "hetonly") {
    for (let g = 0; g < G; g++) {
      let ss = 0;
      let cnt = 0;
      for (let t = 0; t < T; t++) {
        const v = eGrid[g][t];
        if (Number.isFinite(v)) {
          ss += v * v;
          cnt++;
        }
      }
      Sigma[g][g] = cnt > 0 ? (ss / cnt) * nmkScale : 0;
    }
  } else if (sigmaMode === "casewise") {
    const Tc = commonTimes.length;
    for (let a = 0; a < G; a++) {
      for (let b = a; b < G; b++) {
        let s = 0;
        for (let k = 0; k < Tc; k++) {
          const t = commonTimes[k];
          s += eGrid[a][t] * eGrid[b][t];
        }
        const val = (s / Tc) * nmkScale;
        Sigma[a][b] = val;
        Sigma[b][a] = val;
      }
    }
  } else {
    // Pairwise contemporaneous covariance (unbalanced-safe, STATA `xtpcse, pairwise`)
    for (let a = 0; a < G; a++) {
      const rowA = eGrid[a];
      for (let b = a; b < G; b++) {
        const rowB = eGrid[b];
        let s = 0;
        let cnt = 0;
        for (let t = 0; t < T; t++) {
          const ea = rowA[t];
          const eb = rowB[t];
          if (Number.isFinite(ea) && Number.isFinite(eb)) {
            s += ea * eb;
            cnt++;
          }
        }
        const val = cnt > 0 ? (s / cnt) * nmkScale : 0;
        Sigma[a][b] = val;
        Sigma[b][a] = val;
      }
    }
  }

  // Step 3: Beck-Katz Meat Matrix M = sum_t sum_{i,j in t} Sigma_{g(i), g(j)} x*_i x*_j'
  const meat = Array.from({ length: r }, () => new Float64Array(r));
  const uVec = new Float64Array(r);

  for (let t = 0; t < T; t++) {
    const tRows = times[t].rowIndices;
    const nt = tRows.length;
    for (let p = 0; p < nt; p++) {
      const idxI = tRows[p];
      const gI = entityOfRow[idxI];
      const sigRow = Sigma[gI];
      uVec.fill(0);

      for (let q = 0; q < nt; q++) {
        const idxJ = tRows[q];
        const sVal = sigRow[entityOfRow[idxJ]];
        if (sVal === 0) continue;
        const xJ = XWork[idxJ];
        for (let k = 0; k < r; k++) uVec[k] += sVal * xJ[k];
      }

      const xI = XWork[idxI];
      for (let a = 0; a < r; a++) {
        const xa = xI[a];
        for (let b = 0; b < r; b++) meat[a][b] += xa * uVec[b];
      }
    }
  }

  // Symmetrize meat & compute sandwich V_PCSE = (X*'X*)^-1 * M * (X*'X*)^-1
  for (let a = 0; a < r; a++) {
    for (let b = a + 1; b < r; b++) {
      const avg = 0.5 * (meat[a][b] + meat[b][a]);
      meat[a][b] = avg;
      meat[b][a] = avg;
    }
  }

  const rawCov = sandwichProduct(qrFinal.XtXInv, meat);
  const psd = enforcePsdMatrix(rawCov);
  const cov = psd.matrix;
  if (psd.clipped) {
    warnings.push(
      "Pairwise PCSE covariance matrix had negative eigenvalue(s); PSD eigenvalue clipping was applied."
    );
  }

  const inf = computeCoefficientInference(qrFinal.beta, cov, {
    dfInference: dfResid,
    useT: smallSample,
    ciLevel
  });

  // Raw-scale fitted, residuals, and R^2
  const { xb, slopeIdx } = computeSlopePredictor(X, keptMeta, qrFinal.beta);
  const XKeptRaw = sliceColumns(XDesignFull, keptCols);
  const fittedRaw = new Float64Array(N);
  const residualsRaw = new Float64Array(N);
  let rawRss = 0;
  for (let i = 0; i < N; i++) {
    let yh = 0;
    for (let j = 0; j < r; j++) yh += XKeptRaw[i][j] * qrFinal.beta[j];
    fittedRaw[i] = yh;
    const e = y[i] - yh;
    residualsRaw[i] = e;
    rawRss += e * e;
  }

  // R^2 on transformed equation (STATA xtpcse parity)
  let meanYW = 0;
  for (let i = 0; i < N; i++) meanYW += yWork[i];
  meanYW /= N;
  let tssWork = 0;
  for (let i = 0; i < N; i++) {
    const d = includeIntercept ? yWork[i] - meanYW : yWork[i];
    tssWork += d * d;
  }
  const r2Pcse = tssWork > 0 ? Math.max(0, 1 - qrFinal.rss / tssWork) : 0;
  const adjR2Pcse =
    tssWork > 0
      ? 1 - (1 - r2Pcse) * ((includeIntercept ? N - 1 : N) / dfResid)
      : 0;
  const r2Decomp = computePanelR2Decomposition(y, xb, panel, "individual", null);

  const jointTest = computeJointWaldTest(qrFinal.beta, cov, slopeIdx, {
    dfDenom: dfResid,
    useF: smallSample
  });
  const typeIII = computePanelTypeIIITests(qrFinal.beta, cov, keptMeta, termSpecs, {
    dfDenom: dfResid,
    useF: smallSample
  });

  const parameters = buildAdvancedParameterRows(allMeta, keptCols, qrFinal.beta, inf);

  const corrLabels = {
    independent: "OLS",
    ar1: "Prais-Winsten Common AR(1)",
    psar1: "Prais-Winsten Panel-Specific AR(1)"
  };
  const sigLabels = {
    pairwise: "Pairwise Correlated",
    casewise: "Casewise Correlated",
    hetonly: "Heteroskedastic Only"
  };

  return {
    estimator: "pcse",
    estimatorLabel: `Panel-Corrected Standard Errors (${corrLabels[corrType]}, ${sigLabels[sigmaMode]})`,
    effect: "none",
    pcseCorr: corrType,
    pcseSigmaMode: sigmaMode,
    rhoCommon: rhoInfo.commonRho,
    rhoByEntity: Array.from(rhoInfo.rhoByEntity),
    N,
    G,
    T,
    rank: r,
    kSlopes: slopeIdx.length,
    dfAbsorbed: 0,
    dfResid,
    includeIntercept,
    beta: qrFinal.beta,
    cov,
    keptParamMeta: keptMeta,
    parameters,
    droppedLabels: allMeta
      .map((m, idx) => (keptCols.includes(idx) ? null : m.label))
      .filter(Boolean),
    vce: {
      vceType: "pcse",
      vceLabel: `Beck-Katz PCSE (${sigLabels[sigmaMode]})`,
      dfInference: dfResid,
      useT: smallSample,
      psdClipped: psd.clipped,
      warnings: []
    },
    fit: {
      r2: r2Pcse,
      adjR2: adjR2Pcse,
      r2Within: r2Decomp.r2Within,
      r2Between: r2Decomp.r2Between,
      r2Overall: r2Decomp.r2Overall,
      rss: rawRss,
      rssTransformed: qrFinal.rss,
      tss: tssWork,
      rmse: Math.sqrt(qrFinal.rss / dfResid),
      sigmaE: Math.sqrt(rawRss / dfResid),
      logLik: NaN,
      aic: NaN,
      bic: NaN
    },
    jointTest,
    typeIII,
    fitted: fittedRaw,
    xBeta: xb,
    residuals: eStar,
    rawResiduals: residualsRaw,
    warnings
  };
}

/* ============================================================================
 * 4. FAMA-MACBETH (1973) TWO-STEP REGRESSION (STATA xtfmb / linearmodels)
 * ========================================================================== */

/**
 * Fits Fama-MacBeth Two-Step Cross-Sectional Regression.
 *
 * @param {object} panel
 * @param {object} options - {
 *   includeIntercept: true,
 *   fmLag: 0 | null,          // 0 = Classical FM; >0 = Newey-West lag; null/auto = automatic Bartlett lag
 *   fmUseNeweyWest: false,    // false = Classical FM; true = Newey-West HAC across time
 *   smallSample: true,
 *   ciLevel: 95
 * }
 */
export function fitFamaMacBeth(panel, options = {}) {
  const includeIntercept =
    options.includeIntercept !== undefined ? Boolean(options.includeIntercept) : true;
  const useNw = Boolean(options.fmUseNeweyWest);
  const fmLagInput = options.fmLag;
  const smallSample = options.smallSample !== undefined ? Boolean(options.smallSample) : true;
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;

  const { N, G, T, y, X, colSpecs, termSpecs, times } = panel;
  const warnings = [];

  if (T < 2) {
    return {
      estimator: "fmb",
      estimatorLabel: "Fama-MacBeth Two-Step Regression",
      effect: "none",
      error: `Fama-MacBeth requires at least 2 time periods (found T = ${T}).`
    };
  }

  // Build candidate columns, dropping entity-invariant variables (collinear with intercept in every cross-section)
  const allMeta = [];
  const activeCols = []; // indices in allMeta
  if (includeIntercept) {
    allMeta.push({
      name: "(Intercept)",
      label: "(Intercept)",
      termName: "(Intercept)",
      origColIdx: -1,
      isIntercept: true,
      isEntityInvariant: false
    });
    activeCols.push(0);
  }
  for (let j = 0; j < colSpecs.length; j++) {
    const idxMeta = allMeta.length;
    const isEntInv = colSpecs[j].isEntityInvariant || colSpecs[j].isConstant;
    allMeta.push({
      name: colSpecs[j].name,
      label: colSpecs[j].label,
      termName: colSpecs[j].termName,
      origColIdx: j,
      isIntercept: false,
      isEntityInvariant: isEntInv
    });
    if (!isEntInv || !includeIntercept) {
      activeCols.push(idxMeta);
    }
  }

  const pActive = activeCols.length;
  if (pActive === 0) {
    return {
      estimator: "fmb",
      estimatorLabel: "Fama-MacBeth Two-Step Regression",
      effect: "none",
      error: "All predictors are constant within time periods (entity-invariant) and cannot be estimated via cross-sectional Fama-MacBeth regressions."
    };
  }

  const XFull = includeIntercept ? prependIntercept(X) : X;

  // Step 1: Run cross-sectional OLS for each time period t
  const periodBetas = [];
  const validTimeIndices = [];
  const periodR2s = [];
  const periodCounts = [];
  const skippedTimes = [];

  for (let t = 0; t < T; t++) {
    const rows = times[t].rowIndices;
    const nt = rows.length;
    if (nt <= pActive) {
      skippedTimes.push(times[t].label);
      continue;
    }

    const yt = new Float64Array(nt);
    const Xt = new Array(nt);
    for (let i = 0; i < nt; i++) {
      const rIdx = rows[i];
      yt[i] = y[rIdx];
      const src = XFull[rIdx];
      const out = new Float64Array(pActive);
      for (let j = 0; j < pActive; j++) out[j] = src[activeCols[j]];
      Xt[i] = out;
    }

    const qrT = qrSolveRankRevealing(Xt, yt, null, { relTol: 1e-7 });
    if (qrT.rank < pActive) {
      skippedTimes.push(times[t].label);
      continue;
    }

    periodBetas.push(qrT.beta);
    validTimeIndices.push(t);
    periodCounts.push(nt);

    let meanYt = 0;
    for (let i = 0; i < nt; i++) meanYt += yt[i];
    meanYt /= nt;
    let tssT = 0;
    for (let i = 0; i < nt; i++) {
      const d = includeIntercept ? yt[i] - meanYt : yt[i];
      tssT += d * d;
    }
    periodR2s.push(tssT > 0 ? Math.max(0, 1 - qrT.rss / tssT) : 0);
  }

  const TValid = periodBetas.length;
  if (skippedTimes.length > 0) {
    warnings.push(
      `${skippedTimes.length} time period(s) were skipped due to insufficient cross-sectional observations or collinearity (${skippedTimes.slice(0, 5).join(", ")}${skippedTimes.length > 5 ? ", ..." : ""}).`
    );
  }

  if (TValid < 2) {
    return {
      estimator: "fmb",
      estimatorLabel: "Fama-MacBeth Two-Step Regression",
      effect: "none",
      error: `Fama-MacBeth requires at least 2 estimable cross-sectional time periods (only ${TValid} valid period(s) found with N_t > ${pActive}).`
    };
  }

  // Step 2: Average coefficients across valid periods
  const betaMean = new Float64Array(pActive);
  for (let m = 0; m < TValid; m++) {
    const bm = periodBetas[m];
    for (let j = 0; j < pActive; j++) betaMean[j] += bm[j];
  }
  for (let j = 0; j < pActive; j++) betaMean[j] /= TValid;

  // Deviations d_m = beta_t - betaMean
  const devs = periodBetas.map((bm) => {
    const d = new Float64Array(pActive);
    for (let j = 0; j < pActive; j++) d[j] = bm[j] - betaMean[j];
    return d;
  });

  // Lag 0 sample covariance of beta_t: Gamma_0 = (1 / (TValid - 1)) * sum d_m d_m'
  const omega = Array.from({ length: pActive }, () => new Float64Array(pActive));
  const denom = TValid - 1;
  for (let m = 0; m < TValid; m++) {
    const dm = devs[m];
    for (let a = 0; a < pActive; a++) {
      const da = dm[a];
      for (let b = a; b < pActive; b++) omega[a][b] += da * dm[b];
    }
  }
  for (let a = 0; a < pActive; a++) {
    for (let b = a; b < pActive; b++) {
      omega[a][b] /= denom;
      omega[b][a] = omega[a][b];
    }
  }

  // Optional Newey-West Bartlett lag correction across time
  let lagUsed = 0;
  let psdClipped = false;
  if (useNw) {
    lagUsed =
      fmLagInput !== null && fmLagInput !== undefined && Number.isFinite(Number(fmLagInput))
        ? Math.max(0, Math.min(TValid - 1, Math.floor(Number(fmLagInput))))
        : computeAutoBartlettLag(TValid);

    for (let l = 1; l <= lagUsed; l++) {
      const wLag = 1 - l / (lagUsed + 1);
      for (let m = l; m < TValid; m++) {
        const dCur = devs[m];
        const dPrv = devs[m - l];
        for (let a = 0; a < pActive; a++) {
          const curA = dCur[a];
          const prvA = dPrv[a];
          for (let b = a; b < pActive; b++) {
            omega[a][b] += (wLag * (curA * dPrv[b] + prvA * dCur[b])) / denom;
          }
        }
      }
    }
    for (let a = 0; a < pActive; a++) {
      for (let b = a + 1; b < pActive; b++) omega[b][a] = omega[a][b];
    }
  }

  // Cov(betaMean) = Omega / TValid
  let cov = Array.from({ length: pActive }, (_, a) => {
    const row = new Float64Array(pActive);
    for (let b = 0; b < pActive; b++) row[b] = omega[a][b] / TValid;
    return row;
  });

  if (lagUsed > 0) {
    const psd = enforcePsdMatrix(cov);
    cov = psd.matrix;
    psdClipped = psd.clipped;
    if (psdClipped) {
      warnings.push(
        "Fama-MacBeth Newey-West covariance matrix had negative eigenvalue(s); PSD clipping was applied."
      );
    }
  }

  const dfInference = Math.max(1, TValid - 1);
  const inf = computeCoefficientInference(betaMean, cov, {
    dfInference,
    useT: smallSample,
    ciLevel
  });

  const keptMeta = activeCols.map((c) => allMeta[c]);
  const { xb, slopeIdx } = computeSlopePredictor(X, keptMeta, betaMean);

  // Full-panel fitted & residuals using averaged Fama-MacBeth parameters
  const fitted = new Float64Array(N);
  const residuals = new Float64Array(N);
  let rss = 0;
  for (let i = 0; i < N; i++) {
    let yh = 0;
    for (let j = 0; j < pActive; j++) yh += XFull[i][activeCols[j]] * betaMean[j];
    fitted[i] = yh;
    const e = y[i] - yh;
    residuals[i] = e;
    rss += e * e;
  }

  const avgCrossR2 =
    periodR2s.reduce((acc, v) => acc + v, 0) / Math.max(1, periodR2s.length);
  const r2Decomp = computePanelR2Decomposition(y, xb, panel, "individual", null);

  const jointTest = computeJointWaldTest(betaMean, cov, slopeIdx, {
    dfDenom: dfInference,
    useF: smallSample
  });
  const typeIII = computePanelTypeIIITests(betaMean, cov, keptMeta, termSpecs, {
    dfDenom: dfInference,
    useF: smallSample
  });

  const parameters = buildAdvancedParameterRows(
    allMeta,
    activeCols,
    betaMean,
    inf,
    (meta) => (meta.isEntityInvariant ? "Entity-invariant (omitted)" : "Collinear (omitted)")
  );

  return {
    estimator: "fmb",
    estimatorLabel: useNw
      ? `Fama-MacBeth Two-Step (Newey-West Lag = ${lagUsed})`
      : "Fama-MacBeth Two-Step (Classical SE)",
    effect: "none",
    TValid,
    TSkipped: skippedTimes.length,
    lagUsed,
    avgCrossR2,
    avgEntitiesPerPeriod:
      periodCounts.reduce((a, b) => a + b, 0) / Math.max(1, periodCounts.length),
    N,
    G,
    T,
    rank: pActive,
    kSlopes: slopeIdx.length,
    dfAbsorbed: 0,
    dfResid: dfInference,
    includeIntercept,
    beta: betaMean,
    cov,
    keptParamMeta: keptMeta,
    parameters,
    droppedLabels: allMeta
      .map((m, idx) => (activeCols.includes(idx) ? null : m.label))
      .filter(Boolean),
    vce: {
      vceType: useNw ? "fm_newey_west" : "fm_classical",
      vceLabel: useNw
        ? `Fama-MacBeth Newey-West (Lag = ${lagUsed})`
        : "Fama-MacBeth Time-Series SE",
      dfInference,
      useT: smallSample,
      lagUsed: useNw ? lagUsed : 0,
      psdClipped,
      warnings: []
    },
    fit: {
      r2: avgCrossR2,
      adjR2: NaN,
      r2Within: r2Decomp.r2Within,
      r2Between: r2Decomp.r2Between,
      r2Overall: r2Decomp.r2Overall,
      rss,
      tss: NaN,
      rmse: Math.sqrt(rss / Math.max(1, N - pActive)),
      sigmaE: Math.sqrt(rss / Math.max(1, N - pActive)),
      logLik: NaN,
      aic: NaN,
      bic: NaN
    },
    jointTest,
    typeIII,
    fitted,
    xBeta: xb,
    residuals,
    rawResiduals: residuals,
    warnings
  };
}
