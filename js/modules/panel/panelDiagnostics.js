/**
 * js/modules/panel/panelDiagnostics.js
 * Shared Specification & Diagnostic Test Engine for Panel Data in SAT
 * Reusable across Static Panel Regression & Dynamic Panel GMM.
 *
 * Specification Tests:
 *  - Chow / Redundant Fixed Effects (F & LR; Entity, Time, Two-Way Decomposition)
 *  - Random Effects LM Suite (Breusch-Pagan Baltagi-Li, Honda, King-Wu, GHM)
 *  - Hausman Test (Classic: default / sigmamore / sigmaless + Robust Mundlak-Wooldridge)
 *  - Pesaran-Yamagata (2008) Slope Homogeneity Test (Delta & Delta_adj, STATA `xthst`)
 *
 * Panel Diagnostic Tests:
 *  - Multicollinearity (VIF, Tolerance, GVIF on Pooled & Within + Correlation Matrix)
 *  - Heteroskedasticity (Modified Wald `xttest3`, Breusch-Pagan/Koenker, White)
 *  - Serial Correlation (Wooldridge `xtserial`, Breusch-Godfrey Panel LM, Panel DW, Baltagi-Wu LBI)
 *  - Cross-Sectional Dependence (Pesaran CD, BP LM `xttest2`, Pesaran Scaled LM, BFK BC-Scaled LM)
 *  - Residual Normality (Shapiro-Wilk & Jarque-Bera), Ramsey RESET, Casewise Outliers
 */

import { solveLinear } from "../../core/math/linalg.js";
import {
  normalCDF,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";
import { shapiroWilkTest } from "../hypothesis/glmDiagnostics.js";

import {
  demeanByEntity,
  transformWithin,
  transformFirstDifference,
  prependIntercept,
  qrSolveRankRevealing
} from "./panelData.js";

import {
  computePanelVce,
  enforcePsdMatrix
} from "./panelVce.js";

import {
  fitPooledOls,
  fitFixedEffects,
  fitRandomEffects,
  fitCreMundlak
} from "./panelCoreEstimators.js";

/* ============================================================================
 * 1. INTERNAL HELPERS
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

function twoTailedNormalP(z) {
  if (!Number.isFinite(z)) return NaN;
  return Math.max(0, Math.min(1, 2 * (1 - normalCDF(Math.abs(z)))));
}

function upperTailNormalP(z) {
  if (!Number.isFinite(z)) return NaN;
  return Math.max(0, Math.min(1, 1 - normalCDF(z)));
}

/**
 * Computes log-determinant of a symmetric positive definite matrix via Cholesky.
 */
function logDetSPD(A) {
  const n = A.length;
  if (n === 0) return 0;
  const L = Array.from({ length: n }, () => new Float64Array(n));
  let logDet = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (!(s > 1e-16)) return NaN;
        const d = Math.sqrt(s);
        L[i][j] = d;
        logDet += 2 * Math.log(d);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  return logDet;
}

/**
 * Helper to compute F and LR Redundant Fixed Effects test between nested models.
 */
function buildRedundantFeRow(name, rssRestricted, dfRestricted, rssUnrestricted, dfUnrestricted, N) {
  const q = dfRestricted - dfUnrestricted;
  if (
    q <= 0 ||
    !(dfUnrestricted > 0) ||
    !(rssUnrestricted > 0) ||
    !(rssRestricted >= rssUnrestricted - 1e-9 * rssRestricted)
  ) {
    return {
      name,
      valid: false,
      fStat: NaN,
      df1: Math.max(0, q),
      df2: Math.max(0, dfUnrestricted),
      fPValue: NaN,
      lrStat: NaN,
      lrDf: Math.max(0, q),
      lrPValue: NaN,
      note: "Nested degrees of freedom invalid or unrestricted RSS exceeded restricted RSS."
    };
  }

  const diffRss = Math.max(0, rssRestricted - rssUnrestricted);
  const fStat = (diffRss / q) / (rssUnrestricted / dfUnrestricted);
  const fP = fPValue(fStat, q, dfUnrestricted);

  const lrStat = Math.max(0, N * Math.log(rssRestricted / rssUnrestricted));
  const lrP = chiSquarePValue(lrStat, q);

  return {
    name,
    valid: true,
    fStat,
    df1: q,
    df2: dfUnrestricted,
    fPValue: fP,
    lrStat,
    lrDf: q,
    lrPValue: lrP,
    note: null
  };
}

/* ============================================================================
 * 2. SPECIFICATION TESTS (CHOW / REDUNDANT FE, BP-LM/HONDA/GHM, HAUSMAN, PY)
 * ========================================================================== */

/**
 * Computes Redundant Fixed Effects (Chow F & LR) Tests (STATA / EViews parity).
 */
export function computeChowRedundantFeTest(panel, options = {}) {
  const effect = options.effect || "individual";
  const pooled =
    options.pooledModel && !options.pooledModel.error
      ? options.pooledModel
      : fitPooledOls(panel, { includeIntercept: true, vceType: "conventional" });

  const feMain =
    options.feModel && !options.feModel.error && options.feModel.effect === effect
      ? options.feModel
      : fitFixedEffects(panel, { effect, vceType: "conventional" });

  const rows = [];
  const warnings = [];

  if (!pooled || pooled.error || !feMain || feMain.error) {
    return {
      valid: false,
      rows: [],
      warnings: ["Chow / Redundant Fixed Effects test could not be computed (FE or Pooled model failed)."]
    };
  }

  const N = panel.N;

  if (effect === "individual") {
    rows.push(
      buildRedundantFeRow(
        "Cross-Section Fixed Effects (Chow / FE vs. Pooled)",
        pooled.fit.rss,
        pooled.dfResid,
        feMain.fit.rss,
        feMain.dfResid,
        N
      )
    );
  } else if (effect === "time") {
    rows.push(
      buildRedundantFeRow(
        "Period Fixed Effects (Chow / Time FE vs. Pooled)",
        pooled.fit.rss,
        pooled.dfResid,
        feMain.fit.rss,
        feMain.dfResid,
        N
      )
    );
  } else {
    // Two-Way decomposition (exact EViews Redundant Fixed Effects Tests parity)
    const feInd = fitFixedEffects(panel, { effect: "individual", vceType: "conventional" });
    const feTime = fitFixedEffects(panel, { effect: "time", vceType: "conventional" });

    if (feTime && !feTime.error) {
      rows.push(
        buildRedundantFeRow(
          "Cross-Section Fixed Effects (given Period FE)",
          feTime.fit.rss,
          feTime.dfResid,
          feMain.fit.rss,
          feMain.dfResid,
          N
        )
      );
    }
    if (feInd && !feInd.error) {
      rows.push(
        buildRedundantFeRow(
          "Period Fixed Effects (given Cross-Section FE)",
          feInd.fit.rss,
          feInd.dfResid,
          feMain.fit.rss,
          feMain.dfResid,
          N
        )
      );
    }
    rows.push(
      buildRedundantFeRow(
        "Joint Cross-Section & Period Fixed Effects (vs. Pooled)",
        pooled.fit.rss,
        pooled.dfResid,
        feMain.fit.rss,
        feMain.dfResid,
        N
      )
    );
  }

  if (feMain.droppedLabels && feMain.droppedLabels.length > 0) {
    warnings.push(
      `Time/entity-invariant or collinear predictors (${feMain.droppedLabels.join(", ")}) were absorbed into Fixed Effects; restriction df was adjusted accordingly.`
    );
  }

  return { valid: rows.some((r) => r.valid), rows, warnings };
}

/**
 * Computes Breusch-Pagan LM (Baltagi-Li unbalanced-safe), Honda One-Sided,
 * King-Wu, and Gourieroux-Holly-Monfort (GHM) Random Effects LM Tests.
 */
export function computeRandomEffectsLmTests(panel, options = {}) {
  const effect = options.effect || "individual";
  const pooled =
    options.pooledModel && !options.pooledModel.error
      ? options.pooledModel
      : fitPooledOls(panel, { includeIntercept: true, vceType: "conventional" });

  if (!pooled || pooled.error) {
    return {
      valid: false,
      rows: [],
      warnings: ["Random Effects LM test requires an estimable Pooled OLS baseline."]
    };
  }

  const { N, G, T, entityOfRow, timeOfRow, entities, times } = panel;
  const e = pooled.residuals;

  let S = 0;
  const sumEnt = new Float64Array(G);
  const sumTime = new Float64Array(T);
  for (let i = 0; i < N; i++) {
    const ei = e[i];
    S += ei * ei;
    sumEnt[entityOfRow[i]] += ei;
    sumTime[timeOfRow[i]] += ei;
  }

  if (!(S > 1e-24)) {
    return {
      valid: false,
      rows: [],
      warnings: ["Pooled OLS residual sum of squares is zero; LM test is undefined."]
    };
  }

  let numEnt = 0;
  let M1 = 0;
  for (let g = 0; g < G; g++) {
    numEnt += sumEnt[g] * sumEnt[g];
    M1 += entities[g].T_i * (entities[g].T_i - 1);
  }

  let numTime = 0;
  let M2 = 0;
  for (let t = 0; t < T; t++) {
    numTime += sumTime[t] * sumTime[t];
    M2 += times[t].N_t * (times[t].N_t - 1);
  }

  const rows = [];
  const warnings = [];

  const calcOneWay = (num, M, dimLabel) => {
    if (!(M > 0)) {
      warnings.push(`Cannot compute ${dimLabel} LM test (no repeated observations within groups).`);
      return null;
    }
    const ratio = num / S - 1;
    const honda = Math.sqrt((N * N) / (2 * M)) * ratio;
    const bpStat = honda * honda;
    const bpP = chiSquarePValue(bpStat, 1);
    const hondaP = upperTailNormalP(honda);
    // STATA xttest0 chibar2(01): 0 if honda <= 0 else bpStat with 0.5*p_chi2(1)
    const chibarStat = honda > 0 ? bpStat : 0;
    const chibarP = honda > 0 ? 0.5 * bpP : 1.0;

    return {
      honda,
      hondaP,
      bpStat,
      bpP,
      chibarStat,
      chibarP,
      M
    };
  };

  if (effect === "individual") {
    const res1 = calcOneWay(numEnt, M1, "Entity");
    if (res1) {
      rows.push({
        test: "Breusch-Pagan LM (Entity Effects)",
        statType: "Chi2",
        statistic: res1.bpStat,
        df: 1,
        pValue: res1.bpP,
        note: "Two-sided Chi2(1) (R plmtest / EViews); STATA xttest0 chibar2(01) p = " +
          (res1.chibarP < 0.001 ? "< .001" : res1.chibarP.toFixed(4))
      });
      rows.push({
        test: "Honda One-Sided LM (Entity Effects)",
        statType: "z",
        statistic: res1.honda,
        df: null,
        pValue: res1.hondaP,
        note: "One-sided H1: sigma_u^2 > 0"
      });
    }
  } else if (effect === "time") {
    const res2 = calcOneWay(numTime, M2, "Time");
    if (res2) {
      rows.push({
        test: "Breusch-Pagan LM (Period Effects)",
        statType: "Chi2",
        statistic: res2.bpStat,
        df: 1,
        pValue: res2.bpP,
        note: "Two-sided Chi2(1)"
      });
      rows.push({
        test: "Honda One-Sided LM (Period Effects)",
        statType: "z",
        statistic: res2.honda,
        df: null,
        pValue: res2.hondaP,
        note: "One-sided H1: sigma_lambda^2 > 0"
      });
    }
  } else {
    const res1 = calcOneWay(numEnt, M1, "Entity");
    const res2 = calcOneWay(numTime, M2, "Time");

    if (res1) {
      rows.push({
        test: "Breusch-Pagan LM (Entity Component)",
        statType: "Chi2",
        statistic: res1.bpStat,
        df: 1,
        pValue: res1.bpP,
        note: "Marginal entity random-effect test"
      });
    }
    if (res2) {
      rows.push({
        test: "Breusch-Pagan LM (Period Component)",
        statType: "Chi2",
        statistic: res2.bpStat,
        df: 1,
        pValue: res2.bpP,
        note: "Marginal period random-effect test"
      });
    }
    if (res1 && res2) {
      const bpTw = res1.bpStat + res2.bpStat;
      const hondaTw = (res1.honda + res2.honda) / Math.SQRT2;
      const kwTw =
        (Math.sqrt(res1.M) * res1.honda + Math.sqrt(res2.M) * res2.honda) /
        Math.sqrt(res1.M + res2.M);
      const h1Pos = Math.max(0, res1.honda);
      const h2Pos = Math.max(0, res2.honda);
      const ghm = h1Pos * h1Pos + h2Pos * h2Pos;
      const ghmP =
        ghm > 1e-12
          ? Math.max(0, Math.min(1, 0.5 * chiSquarePValue(ghm, 1) + 0.25 * chiSquarePValue(ghm, 2)))
          : 1.0;

      rows.push({
        test: "Breusch-Pagan Two-Way LM (Joint)",
        statType: "Chi2",
        statistic: bpTw,
        df: 2,
        pValue: chiSquarePValue(bpTw, 2),
        note: "Two-sided Chi2(2)"
      });
      rows.push({
        test: "Honda Two-Way LM (Joint)",
        statType: "z",
        statistic: hondaTw,
        df: null,
        pValue: upperTailNormalP(hondaTw),
        note: "One-sided Normal"
      });
      rows.push({
        test: "King-Wu Two-Way LM (Joint)",
        statType: "z",
        statistic: kwTw,
        df: null,
        pValue: upperTailNormalP(kwTw),
        note: "Dimension-weighted one-sided Normal"
      });
      rows.push({
        test: "Gourieroux-Holly-Monfort (GHM Two-Way)",
        statType: "ChiBar2",
        statistic: ghm,
        df: 2,
        pValue: ghmP,
        note: "Mixed 0.25*Chi2(0) + 0.50*Chi2(1) + 0.25*Chi2(2)"
      });
    }
  }

  return { valid: rows.length > 0, rows, warnings };
}

/**
 * Computes Classic Hausman Test (default / sigmamore / sigmaless) AND
 * Robust Auxiliary Hausman Test (Mundlak-Wooldridge).
 */
export function computeHausmanTests(panel, options = {}) {
  const effect = options.effect || "individual";
  const remMethod = options.remMethod || "swar";
  const sigmaScale = options.hausmanSigma || "default"; // "default" | "sigmamore" | "sigmaless"
  const robustVce =
    options.vceType && options.vceType !== "conventional"
      ? options.vceType
      : "cluster_entity";

  const warnings = [];

  // Fit conventional FE & RE for Classic Hausman (must use model-based conventional VCE)
  const feConv = fitFixedEffects(panel, {
    effect,
    vceType: "conventional",
    smallSample: true
  });
  const reConv = fitRandomEffects(panel, {
    effect,
    remMethod,
    vceType: "conventional",
    smallSample: false
  });

  let classic = {
    valid: false,
    statistic: NaN,
    df: 0,
    pValue: NaN,
    sigmaScale,
    isNonPD: false,
    comparedVars: [],
    note: null
  };

  if (feConv && !feConv.error && reConv && !reConv.error) {
    // Align common time-varying slopes by origColIdx
    const reSlopeByOrig = new Map();
    for (let p = 0; p < reConv.keptParamMeta.length; p++) {
      const m = reConv.keptParamMeta[p];
      if (!m.isIntercept && m.origColIdx >= 0) {
        reSlopeByOrig.set(m.origColIdx, p);
      }
    }

    const common = [];
    for (let pFe = 0; pFe < feConv.keptSlopeMeta.length; pFe++) {
      const m = feConv.keptSlopeMeta[pFe];
      if (reSlopeByOrig.has(m.origColIdx)) {
        common.push({
          label: m.label,
          pFe,
          pRe: reSlopeByOrig.get(m.origColIdx)
        });
      }
    }

    const q = common.length;
    if (q === 0) {
      classic.note = "No common estimable time-varying slopes between FE and RE.";
    } else {
      // Optional STATA sigmamore / sigmaless variance scaling
      // sigmamore: rescale FE cov by (rmse_RE^2 / sigma_e_FE^2)
      // sigmaless: rescale RE cov by (sigma_e_FE^2 / rmse_RE^2)
      const s2Fe = feConv.fit.sigmaE * feConv.fit.sigmaE;
      const s2Re = reConv.fit.rmse * reConv.fit.rmse;
      let scaleFe = 1;
      let scaleRe = 1;
      if (sigmaScale === "sigmamore" && s2Fe > 0 && s2Re > 0) {
        scaleFe = s2Re / s2Fe;
      } else if (sigmaScale === "sigmaless" && s2Fe > 0 && s2Re > 0) {
        scaleRe = s2Fe / s2Re;
      }

      const d = new Array(q);
      const VDiff = Array.from({ length: q }, () => new Array(q));
      const detailRows = [];

      for (let a = 0; a < q; a++) {
        const ca = common[a];
        const bFe = feConv.betaSlopes[ca.pFe];
        const bRe = reConv.beta[ca.pRe];
        const diffVal = bFe - bRe;
        d[a] = diffVal;

        const vFeA = scaleFe * feConv.covSlopes[ca.pFe][ca.pFe];
        const vReA = scaleRe * reConv.cov[ca.pRe][ca.pRe];
        const vDiffDiag = vFeA - vReA;

        detailRows.push({
          variable: ca.label,
          bFe,
          bRe,
          diff: diffVal,
          seDiff: vDiffDiag > 0 ? Math.sqrt(vDiffDiag) : NaN
        });

        for (let b = 0; b < q; b++) {
          const cb = common[b];
          const vFe = scaleFe * feConv.covSlopes[ca.pFe][cb.pFe];
          const vRe = scaleRe * reConv.cov[ca.pRe][cb.pRe];
          VDiff[a][b] = vFe - vRe;
        }
      }

      // Check positive definiteness via Jacobi eigenvalues
      const psdCheck = enforcePsdMatrix(VDiff, -1e-10);
      const isNonPD = psdCheck.minEigenvalue < -1e-10;
      if (isNonPD) {
        warnings.push(
          "Hausman covariance difference (V_FE - V_RE) is not positive definite; consider sigmamore/sigmaless scaling or the Robust Mundlak-Wooldridge test."
        );
      }

      const sol = solveLinear(VDiff, d);
      if (sol && sol.every((v) => Number.isFinite(v))) {
        let H = 0;
        for (let a = 0; a < q; a++) H += d[a] * sol[a];
        if (H >= 0 && Number.isFinite(H)) {
          classic = {
            valid: true,
            statistic: H,
            df: q,
            pValue: chiSquarePValue(H, q),
            sigmaScale,
            isNonPD,
            comparedVars: detailRows,
            note: isNonPD ? "V_FE - V_RE not positive definite" : null
          };
        } else {
          classic = {
            valid: false,
            statistic: NaN,
            df: q,
            pValue: NaN,
            sigmaScale,
            isNonPD: true,
            comparedVars: detailRows,
            note: "Quadratic form d'(V_FE - V_RE)^-1 d was negative; classic Hausman assumptions violated. Use Robust Mundlak-Wooldridge test."
          };
        }
      } else {
        classic = {
          valid: false,
          statistic: NaN,
          df: q,
          pValue: NaN,
          sigmaScale,
          isNonPD: true,
          comparedVars: detailRows,
          note: "Covariance difference matrix (V_FE - V_RE) is singular (e.g., sigma_u = 0 so RE collapses to Pooled OLS)."
        };
      }
    }
  } else {
    classic.note = "Classic Hausman test could not be computed (FE or RE estimation failed).";
  }

  // Robust Auxiliary Hausman Test (Mundlak-Wooldridge CRE with Robust/Clustered VCE)
  let robustMundlak = {
    valid: false,
    statType: "Chi2",
    statistic: NaN,
    df1: 0,
    df2: null,
    pValue: NaN,
    vceLabel: robustVce,
    note: null
  };

  if (effect === "individual" || effect === "twoways") {
    const cre = fitCreMundlak(panel, {
      remMethod: remMethod === "mle" ? "swar" : remMethod,
      vceType: robustVce,
      smallSample: false,
      maxLag: options.maxLag
    });

    if (cre && !cre.error && cre.mundlakTest && cre.mundlakTest.valid) {
      robustMundlak = {
        valid: true,
        statType: cre.mundlakTest.statType,
        statistic: cre.mundlakTest.statistic,
        chi2: cre.mundlakTest.chi2,
        fStat: cre.mundlakTest.fStat,
        df1: cre.mundlakTest.df1,
        df2: cre.mundlakTest.df2,
        pValue: cre.mundlakTest.pValue,
        vceLabel: cre.vce.vceLabel,
        note:
          effect === "twoways"
            ? "Tests entity-level correlation with regressors under robust VCE."
            : null
      };
    } else {
      robustMundlak.note =
        cre?.error || "Mundlak-Wooldridge auxiliary regression could not be estimated.";
    }
  } else {
    robustMundlak.note = "Mundlak-Wooldridge auxiliary test is defined for entity effects.";
  }

  return { classic, robustMundlak, warnings };
}

/**
 * Computes Pesaran & Yamagata (2008) Slope Homogeneity Test (STATA `xthst`).
 * Tests H0: beta_i = beta for all entities i = 1..G.
 */
export function computeSlopeHomogeneityTest(panel, feModel = null) {
  const { G, y, X, entities } = panel;
  const warnings = [];

  const fe =
    feModel && !feModel.error && feModel.effect === "individual"
      ? feModel
      : fitFixedEffects(panel, { effect: "individual", vceType: "conventional" });

  if (!fe || fe.error) {
    return {
      valid: false,
      delta: NaN,
      pDelta: NaN,
      deltaAdj: NaN,
      pDeltaAdj: NaN,
      nEntitiesUsed: 0,
      k: 0,
      note: "Fixed Effects baseline could not be estimated for slope homogeneity test."
    };
  }

  const keptCols = fe.keptSlopeCols;
  const k = keptCols.length;
  if (k === 0) {
    return {
      valid: false,
      delta: NaN,
      pDelta: NaN,
      deltaAdj: NaN,
      pDeltaAdj: NaN,
      nEntitiesUsed: 0,
      k: 0,
      note: "No time-varying slopes available."
    };
  }

  // Step 1: Collect valid entities with T_i > k + 1 and full-rank entity-specific demeaned X_i
  const validEntities = [];
  const sumMat = Array.from({ length: k }, () => new Float64Array(k));
  const sumRhs = new Float64Array(k);

  for (let g = 0; g < G; g++) {
    const rows = entities[g].rowIndices;
    const Ti = rows.length;
    if (Ti <= k + 1) continue;

    // Entity-specific demeaned y_i and X_i
    let meanY = 0;
    const meanX = new Float64Array(k);
    for (let p = 0; p < Ti; p++) {
      const idx = rows[p];
      meanY += y[idx];
      const row = X[idx];
      for (let j = 0; j < k; j++) meanX[j] += row[keptCols[j]];
    }
    meanY /= Ti;
    for (let j = 0; j < k; j++) meanX[j] /= Ti;

    const yDem = new Float64Array(Ti);
    const XDem = new Array(Ti);
    let rssFeG = 0;
    for (let p = 0; p < Ti; p++) {
      const idx = rows[p];
      yDem[p] = y[idx] - meanY;
      const eFe = fe.residuals[idx];
      rssFeG += eFe * eFe;
      const row = X[idx];
      const out = new Float64Array(k);
      for (let j = 0; j < k; j++) out[j] = row[keptCols[j]] - meanX[j];
      XDem[p] = out;
    }

    const qrG = qrSolveRankRevealing(XDem, yDem, null, { relTol: 1e-7 });
    if (qrG.rank < k) continue;

    const sigma2Tilde = Math.max(1e-18, rssFeG / Math.max(1, Ti - 1));
    const invSig = 1 / sigma2Tilde;

    // X_i' M_tau X_i and X_i' M_tau y_i
    const XtX = Array.from({ length: k }, () => new Float64Array(k));
    const Xty = new Float64Array(k);
    for (let p = 0; p < Ti; p++) {
      const rDem = XDem[p];
      const yv = yDem[p];
      for (let a = 0; a < k; a++) {
        Xty[a] += rDem[a] * yv;
        for (let b = a; b < k; b++) XtX[a][b] += rDem[a] * rDem[b];
      }
    }
    for (let a = 0; a < k; a++) {
      for (let b = a + 1; b < k; b++) XtX[b][a] = XtX[a][b];
    }

    for (let a = 0; a < k; a++) {
      sumRhs[a] += invSig * Xty[a];
      for (let b = 0; b < k; b++) sumMat[a][b] += invSig * XtX[a][b];
    }

    validEntities.push({
      Ti,
      betaG: qrG.beta,
      XtX,
      invSig
    });
  }

  const GValid = validEntities.length;
  if (GValid < 2) {
    return {
      valid: false,
      delta: NaN,
      pDelta: NaN,
      deltaAdj: NaN,
      pDeltaAdj: NaN,
      nEntitiesUsed: GValid,
      k,
      note: `Pesaran-Yamagata test requires entities with T_i > k + 1 (${k + 1}); only ${GValid} entity(ies) qualified.`
    };
  }

  if (GValid < G) {
    warnings.push(
      `Pesaran-Yamagata test used ${GValid} of ${G} entities satisfying T_i > k + 1 and full local rank.`
    );
  }

  // Step 2: Weighted FE slope beta_WFE
  const betaWfe = solveLinear(
    sumMat.map((row) => Array.from(row)),
    Array.from(sumRhs)
  );
  if (!betaWfe || betaWfe.some((v) => !Number.isFinite(v))) {
    return {
      valid: false,
      delta: NaN,
      pDelta: NaN,
      deltaAdj: NaN,
      pDeltaAdj: NaN,
      nEntitiesUsed: GValid,
      k,
      note: "Weighted Fixed Effects matrix was singular in Pesaran-Yamagata test."
    };
  }

  // Step 3: Swamy dispersion S_tilde and exact small-T variance adjustment
  let STilde = 0;
  let sumVarAdj = 0;

  for (let m = 0; m < GValid; m++) {
    const ent = validEntities[m];
    const diff = new Float64Array(k);
    for (let j = 0; j < k; j++) diff[j] = ent.betaG[j] - betaWfe[j];

    let quad = 0;
    for (let a = 0; a < k; a++) {
      let s = 0;
      for (let b = 0; b < k; b++) s += ent.XtX[a][b] * diff[b];
      quad += diff[a] * s;
    }
    STilde += ent.invSig * quad;
    sumVarAdj += (2 * k * (ent.Ti - k - 1)) / (ent.Ti + 1);
  }

  const meanS = STilde / GValid;
  const delta = Math.sqrt(GValid) * ((meanS - k) / Math.sqrt(2 * k));
  const vAdj = sumVarAdj / GValid;
  const deltaAdj =
    vAdj > 0 ? Math.sqrt(GValid) * ((meanS - k) / Math.sqrt(vAdj)) : NaN;

  return {
    valid: true,
    swamyS: STilde,
    delta,
    pDelta: twoTailedNormalP(delta),
    deltaAdj,
    pDeltaAdj: twoTailedNormalP(deltaAdj),
    nEntitiesUsed: GValid,
    k,
    warnings,
    note: null
  };
}

/* ============================================================================
 * 3. MULTICOLLINEARITY DIAGNOSTICS (VIF, TOLERANCE, GVIF, CORRELATION MATRIX)
 * ========================================================================== */

/**
 * Helper to compute VIF/Tolerance per column & GVIF per multi-df term on matrix X (N x K).
 */
function computeVifTableForMatrix(X, colSpecs, termSpecs, weights = null) {
  const N = X.length;
  const K = colSpecs.length;
  if (K < 2) {
    return {
      rows: colSpecs.map((c) => ({
        variable: c.label,
        termName: c.termName,
        df: 1,
        vif: 1.0,
        tolerance: 1.0,
        gvif: 1.0,
        gvifAdj: 1.0,
        omitted: false
      })),
      meanVif: 1.0,
      maxVif: 1.0
    };
  }

  // Standardize columns (zero mean, unit variance) and identify non-constant columns
  const stdCols = new Array(K).fill(null);
  const activeIndices = [];
  let sumW = 0;
  for (let i = 0; i < N; i++) sumW += weights ? weights[i] : 1;

  for (let j = 0; j < K; j++) {
    let mean = 0;
    for (let i = 0; i < N; i++) mean += (weights ? weights[i] : 1) * X[i][j];
    mean /= sumW;

    let ss = 0;
    const z = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const d = X[i][j] - mean;
      z[i] = d;
      ss += (weights ? weights[i] : 1) * d * d;
    }
    if (ss > 1e-18) {
      const invNorm = 1 / Math.sqrt(ss);
      for (let i = 0; i < N; i++) z[i] *= invNorm;
      stdCols[j] = z;
      activeIndices.push(j);
    }
  }

  const m = activeIndices.length;
  const vifByCol = new Float64Array(K).fill(NaN);

  if (m === 1) {
    vifByCol[activeIndices[0]] = 1.0;
  } else if (m >= 2) {
    // Regress each standardized active column on all other active columns via QR
    for (let a = 0; a < m; a++) {
      const targetCol = activeIndices[a];
      const yTarget = stdCols[targetCol];
      const others = activeIndices.filter((_, idx) => idx !== a);
      const XOther = new Array(N);
      for (let i = 0; i < N; i++) {
        const row = new Float64Array(others.length);
        for (let b = 0; b < others.length; b++) row[b] = stdCols[others[b]][i];
        XOther[i] = row;
      }
      const qr = qrSolveRankRevealing(XOther, yTarget, weights, { relTol: 1e-9 });
      // Since yTarget has unit weighted sum of squares, R^2 = 1 - rss
      const r2 = Math.max(0, Math.min(1, 1 - qr.rss));
      vifByCol[targetCol] = 1 - r2 <= 1e-12 ? Infinity : 1 / (1 - r2);
    }
  }

  // Compute Fox-Monette GVIF per multi-df term if correlation matrix R is SPD
  const gvifByTerm = new Map();
  if (m >= 2) {
    const R = Array.from({ length: m }, () => new Float64Array(m));
    for (let a = 0; a < m; a++) {
      R[a][a] = 1;
      const za = stdCols[activeIndices[a]];
      for (let b = a + 1; b < m; b++) {
        const zb = stdCols[activeIndices[b]];
        let s = 0;
        for (let i = 0; i < N; i++) s += (weights ? weights[i] : 1) * za[i] * zb[i];
        R[a][b] = s;
        R[b][a] = s;
      }
    }
    const logDetR = logDetSPD(R);
    const activePosMap = new Map();
    activeIndices.forEach((origIdx, pos) => activePosMap.set(origIdx, pos));

    for (const term of termSpecs) {
      const posA = term.colIndices
        .map((c) => activePosMap.get(c))
        .filter((p) => p !== undefined);
      if (posA.length === 0) continue;
      if (posA.length === 1) {
        const v = vifByCol[activeIndices[posA[0]]];
        gvifByTerm.set(term.name, { df: 1, gvif: v, gvifAdj: Math.sqrt(v) });
      } else if (Number.isFinite(logDetR) && posA.length < m) {
        const setA = new Set(posA);
        const posB = [];
        for (let p = 0; p < m; p++) if (!setA.has(p)) posB.push(p);

        const subMat = (idxs) =>
          idxs.map((rI) => Float64Array.from(idxs.map((cI) => R[rI][cI])));
        const ldA = logDetSPD(subMat(posA));
        const ldB = logDetSPD(subMat(posB));
        if (Number.isFinite(ldA) && Number.isFinite(ldB)) {
          const gvif = Math.exp(Math.max(0, ldA + ldB - logDetR));
          const df = posA.length;
          gvifByTerm.set(term.name, {
            df,
            gvif,
            gvifAdj: Math.pow(gvif, 1 / (2 * df))
          });
        }
      }
    }
  }

  const rows = [];
  let sumVif = 0;
  let cntVif = 0;
  let maxVif = 0;

  for (let j = 0; j < K; j++) {
    const cs = colSpecs[j];
    const v = vifByCol[j];
    const omitted = !Number.isFinite(v) && v !== Infinity;
    const tol = v === Infinity ? 0 : Number.isFinite(v) && v > 0 ? 1 / v : NaN;
    const gInfo = gvifByTerm.get(cs.termName);

    if (Number.isFinite(v)) {
      sumVif += v;
      cntVif++;
      if (v > maxVif) maxVif = v;
    } else if (v === Infinity) {
      maxVif = Infinity;
    }

    rows.push({
      variable: cs.label,
      termName: cs.termName,
      df: gInfo ? gInfo.df : 1,
      vif: v,
      tolerance: tol,
      gvif: gInfo ? gInfo.gvif : v,
      gvifAdj: gInfo ? gInfo.gvifAdj : Number.isFinite(v) ? Math.sqrt(v) : NaN,
      omitted
    });
  }

  return {
    rows,
    meanVif: cntVif > 0 ? sumVif / cntVif : NaN,
    maxVif: cntVif > 0 || maxVif === Infinity ? maxVif : NaN
  };
}

/**
 * Computes Multicollinearity (VIF/Tolerance/GVIF) on Pooled and optionally Within designs,
 * plus Pearson correlation matrix of numeric covariates.
 */
export function computePanelMulticollinearity(panel, options = {}) {
  const effect = options.effect || "individual";
  const includeWithinVif = Boolean(options.includeWithinVif);
  const includeCorrMatrix = Boolean(options.includeCorrMatrix);
  const weights = panel.normWeights;

  const pooledVif = computeVifTableForMatrix(panel.X, panel.colSpecs, panel.termSpecs, weights);

  let withinVif = null;
  if (includeWithinVif) {
    const tr = transformWithin(panel.y, panel.X, panel, effect, weights);
    withinVif = computeVifTableForMatrix(tr.XTilde, panel.colSpecs, panel.termSpecs, weights);
  }

  let corrMatrix = null;
  if (includeCorrMatrix && panel.covariates.length >= 2) {
    const vars = panel.covariates;
    const P = vars.length;
    const N = panel.N;
    const cols = vars.map((v) => panel.rawCovariateCols[v]);
    const means = new Float64Array(P);
    const sds = new Float64Array(P);
    for (let j = 0; j < P; j++) {
      let s = 0;
      for (let i = 0; i < N; i++) s += cols[j][i];
      means[j] = s / N;
      let ss = 0;
      for (let i = 0; i < N; i++) {
        const d = cols[j][i] - means[j];
        ss += d * d;
      }
      sds[j] = Math.sqrt(ss);
    }

    const mat = Array.from({ length: P }, () => new Array(P).fill(1));
    let maxAbsOffDiag = 0;
    for (let a = 0; a < P; a++) {
      for (let b = a + 1; b < P; b++) {
        let cov = 0;
        for (let i = 0; i < N; i++) {
          cov += (cols[a][i] - means[a]) * (cols[b][i] - means[b]);
        }
        const r = sds[a] > 0 && sds[b] > 0 ? cov / (sds[a] * sds[b]) : NaN;
        mat[a][b] = r;
        mat[b][a] = r;
        if (Number.isFinite(r) && Math.abs(r) > maxAbsOffDiag) {
          maxAbsOffDiag = Math.abs(r);
        }
      }
    }
    corrMatrix = {
      headers: vars,
      matrix: mat,
      maxAbsOffDiag
    };
  }

  return { pooledVif, withinVif, corrMatrix };
}

/* ============================================================================
 * 4. HETEROSKEDASTICITY DIAGNOSTICS (MODIFIED WALD xttest3, BP/KOENKER, WHITE)
 * ========================================================================== */

/**
 * Computes Groupwise Modified Wald (Greene / STATA `xttest3`), Breusch-Pagan / Koenker,
 * and Special White Quadratic Heteroskedasticity tests.
 */
export function computeHeteroskedasticityDiagnostics(panel, activeModel) {
  const rows = [];
  const warnings = [];

  if (!activeModel || activeModel.error || !activeModel.residuals) {
    return { rows, warnings: ["Heteroskedasticity diagnostics require valid model residuals."] };
  }

  const N = activeModel.residuals.length;
  const resid = activeModel.residuals;

  // 1) Modified Wald Test for Groupwise Heteroskedasticity (Greene 2000; STATA `xttest3`)
  // Defined on full-panel residuals indexed by entity (primarily FE, also valid for Pooled/RE)
  if (N === panel.N) {
    const { G, entities } = panel;
    let totalSS = 0;
    for (let i = 0; i < N; i++) totalSS += resid[i] * resid[i];
    const sigma2Hat = totalSS / N;

    let waldStat = 0;
    let validG = 0;
    let skippedG = 0;

    for (let g = 0; g < G; g++) {
      const idxList = entities[g].rowIndices;
      const Tg = idxList.length;
      if (Tg < 2) {
        skippedG++;
        continue;
      }
      let ssG = 0;
      for (let p = 0; p < Tg; p++) {
        const e = resid[idxList[p]];
        ssG += e * e;
      }
      const sig2G = ssG / Tg;

      let sumSqDev = 0;
      for (let p = 0; p < Tg; p++) {
        const e2 = resid[idxList[p]] * resid[idxList[p]];
        const d = e2 - sig2G;
        sumSqDev += d * d;
      }
      const vG = sumSqDev / (Tg * (Tg - 1));
      if (vG <= 1e-24) {
        skippedG++;
        continue;
      }
      const diff = sig2G - sigma2Hat;
      waldStat += (diff * diff) / vG;
      validG++;
    }

    if (validG >= 2) {
      if (skippedG > 0) {
        warnings.push(
          `Modified Wald test skipped ${skippedG} entity(ies) with T_i < 2 or zero within-entity variance of squared residuals.`
        );
      }
      rows.push({
        test: "Modified Wald Groupwise Test (xttest3)",
        statType: "Chi2",
        statistic: waldStat,
        df: validG,
        pValue: chiSquarePValue(waldStat, validG),
        note:
          activeModel.estimator === "fe"
            ? "H0: sigma_i^2 = sigma^2 for all entities (Greene, 2000)"
            : "Evaluated on active model residuals (asymptotic theory derived for FE)"
      });
    } else {
      rows.push({
        test: "Modified Wald Groupwise Test (xttest3)",
        statType: "Chi2",
        statistic: NaN,
        df: validG,
        pValue: NaN,
        note: "Insufficient entities with T_i >= 2 and non-zero residual variance."
      });
    }
  }

  // 2) Breusch-Pagan / Koenker (Studentized) Test: regress e^2 on [1, X_aux]
  const e2 = new Float64Array(N);
  let meanE2 = 0;
  for (let i = 0; i < N; i++) {
    e2[i] = resid[i] * resid[i];
    meanE2 += e2[i];
  }
  meanE2 /= N;
  let tssE2 = 0;
  for (let i = 0; i < N; i++) {
    const d = e2[i] - meanE2;
    tssE2 += d * d;
  }

  if (tssE2 > 1e-24 && N === panel.N) {
    const XAuxBase =
      activeModel.estimator === "fe" && activeModel.XKeptTilde
        ? activeModel.XKeptTilde
        : panel.X;
    const XAux = prependIntercept(XAuxBase);
    const qrBp = qrSolveRankRevealing(XAux, e2, null, { relTol: 1e-7 });
    const dfBp = Math.max(0, qrBp.rank - 1);
    if (dfBp >= 1) {
      const r2Bp = Math.max(0, Math.min(1, 1 - qrBp.rss / tssE2));
      const lmBp = N * r2Bp;
      rows.push({
        test: "Breusch-Pagan / Koenker Test",
        statType: "Chi2",
        statistic: lmBp,
        df: dfBp,
        pValue: chiSquarePValue(lmBp, dfBp),
        note: "Studentized LM = N * R^2 from e^2 on regressors"
      });
    }
  }

  // 3) White's Special Quadratic Test (Wooldridge): regress e^2 on [1, yHat, yHat^2]
  if (tssE2 > 1e-24 && activeModel.fitted && activeModel.fitted.length === N) {
    const yh = activeModel.fitted;
    // Standardize fitted values for numerical stability
    let mYh = 0;
    for (let i = 0; i < N; i++) mYh += yh[i];
    mYh /= N;
    let ssYh = 0;
    for (let i = 0; i < N; i++) {
      const d = yh[i] - mYh;
      ssYh += d * d;
    }
    const sdYh = Math.sqrt(ssYh / Math.max(1, N - 1));

    if (sdYh > 1e-14) {
      const XW = new Array(N);
      for (let i = 0; i < N; i++) {
        const z = (yh[i] - mYh) / sdYh;
        XW[i] = Float64Array.from([1, z, z * z]);
      }
      const qrW = qrSolveRankRevealing(XW, e2, null, { relTol: 1e-8 });
      const dfW = Math.max(0, qrW.rank - 1);
      if (dfW >= 1) {
        const r2W = Math.max(0, Math.min(1, 1 - qrW.rss / tssE2));
        const lmW = N * r2W;
        rows.push({
          test: "White's Heteroskedasticity Test (Quadratic Fitted)",
          statType: "Chi2",
          statistic: lmW,
          df: dfW,
          pValue: chiSquarePValue(lmW, dfW),
          note: "Wooldridge special White LM on [y_hat, y_hat^2]"
        });
      }
    }
  }

  return { rows, warnings };
}

/* ============================================================================
 * 5. SERIAL CORRELATION DIAGNOSTICS (WOOLDRIDGE xtserial, BG LM, DW, BALTAGI-WU)
 * ========================================================================== */

/**
 * Computes Wooldridge (2002) / Drukker (2003) Test for Panel Serial Correlation (`xtserial`).
 */
export function computeWooldridgeSerialTest(panel) {
  const { y, X, lag1Idx } = panel;
  const fd = transformFirstDifference(y, X, panel, { allowGaps: false });
  if (fd.nDiff < 4) {
    return {
      test: "Wooldridge Serial Correlation Test (xtserial)",
      valid: false,
      statType: "F",
      statistic: NaN,
      df1: 1,
      df2: null,
      pValue: NaN,
      rhoHat: NaN,
      note: "Insufficient consecutive first-difference pairs (requires T_i >= 3)."
    };
  }

  const qrFd = qrSolveRankRevealing(fd.XDiff, fd.yDiff, null, { relTol: 1e-7 });
  if (qrFd.rank === 0) {
    return {
      test: "Wooldridge Serial Correlation Test (xtserial)",
      valid: false,
      statType: "F",
      statistic: NaN,
      df1: 1,
      df2: null,
      pValue: NaN,
      rhoHat: NaN,
      note: "All predictors were dropped in First Differences."
    };
  }

  // Map original obsIdx -> index in fd arrays
  const origToFdPos = new Map();
  for (let d = 0; d < fd.nDiff; d++) {
    origToFdPos.set(fd.obsIndices[d], d);
  }

  // Collect consecutive pairs (u_it, u_{i,t-1})
  const uCur = [];
  const uLag = [];
  const pairEnt = [];

  for (let d = 0; d < fd.nDiff; d++) {
    const origIdx = fd.obsIndices[d];
    const prevOrig = lag1Idx[origIdx];
    if (prevOrig === -1) continue;
    const prevFdPos = origToFdPos.get(prevOrig);
    if (prevFdPos === undefined) continue;

    uCur.push(qrFd.residuals[d]);
    uLag.push(qrFd.residuals[prevFdPos]);
    pairEnt.push(fd.entityOfDiff[d]);
  }

  const nPairs = uCur.length;
  const entSet = new Set(pairEnt);
  const GCl = entSet.size;

  if (nPairs < 3 || GCl < 2) {
    return {
      test: "Wooldridge Serial Correlation Test (xtserial)",
      valid: false,
      statType: "F",
      statistic: NaN,
      df1: 1,
      df2: null,
      pValue: NaN,
      rhoHat: NaN,
      note: `Requires at least 2 entities with >= 3 consecutive periods (found ${GCl} entity(ies), ${nPairs} pairs).`
    };
  }

  // No-intercept regression u_it = rho * u_{i,t-1} + err with entity-clustered SE (STATA xtserial parity)
  const yAux = Float64Array.from(uCur);
  const XAux = uLag.map((v) => Float64Array.from([v]));
  const qrAux = qrSolveRankRevealing(XAux, yAux, null, { relTol: 1e-10 });
  if (qrAux.rank < 1) {
    return {
      test: "Wooldridge Serial Correlation Test (xtserial)",
      valid: false,
      statType: "F",
      statistic: NaN,
      df1: 1,
      df2: null,
      pValue: NaN,
      rhoHat: NaN,
      note: "Degenerate lagged first-difference residuals."
    };
  }

  const rhoHat = qrAux.beta[0];
  const vceAux = computePanelVce({
    X: XAux,
    residuals: qrAux.residuals,
    bread: qrAux.XtXInv,
    rss: qrAux.rss,
    dfResid: Math.max(1, nPairs - 1),
    vceType: "cluster_entity",
    entityIds: Int32Array.from(pairEnt),
    timeIds: null,
    panel: null,
    smallSample: true,
    absorbedEffect: "none",
    hasIntercept: false
  });

  const seRho = vceAux.se[0];
  if (!(seRho > 1e-18)) {
    return {
      test: "Wooldridge Serial Correlation Test (xtserial)",
      valid: false,
      statType: "F",
      statistic: NaN,
      df1: 1,
      df2: GCl - 1,
      pValue: NaN,
      rhoHat,
      note: "Clustered standard error of AR(1) residual slope was zero."
    };
  }

  const tStat = (rhoHat + 0.5) / seRho;
  const fStat = tStat * tStat;
  const df2 = GCl - 1;
  const pVal = fPValue(fStat, 1, df2);

  return {
    test: "Wooldridge Serial Correlation Test (xtserial)",
    valid: true,
    statType: "F",
    statistic: fStat,
    df1: 1,
    df2,
    pValue: pVal,
    rhoHat,
    note: `H0: no first-order autocorrelation (FD rho = -0.5; estimated rho = ${rhoHat.toFixed(4)})`
  };
}

/**
 * Computes Breusch-Godfrey Panel LM, Panel Durbin-Watson, and Baltagi-Wu LBI
 * alongside Wooldridge `xtserial`.
 */
export function computeSerialCorrelationDiagnostics(panel, activeModel, options = {}) {
  const bgOrder = Math.max(1, Math.min(4, Math.floor(Number(options.bgOrder || 1))));
  const rows = [];
  const warnings = [];

  // 1) Wooldridge xtserial
  const wRes = computeWooldridgeSerialTest(panel);
  rows.push(wRes);

  if (!activeModel || activeModel.error || !activeModel.residuals || activeModel.residuals.length !== panel.N) {
    warnings.push(
      "Model-specific Breusch-Godfrey LM, Panel DW, and Baltagi-Wu LBI require full-panel N residuals."
    );
    return { rows, warnings };
  }

  const { N, lag1Idx } = panel;
  const e = activeModel.residuals;

  // 2) Breusch-Godfrey Panel LM Test (R `pbgtest` parity with 0-fill for initial lags)
  const lagCols = Array.from({ length: bgOrder }, () => new Float64Array(N));
  for (let i = 0; i < N; i++) {
    let cur = i;
    for (let l = 0; l < bgOrder; l++) {
      const prev = cur !== -1 ? lag1Idx[cur] : -1;
      lagCols[l][i] = prev !== -1 ? e[prev] : 0;
      cur = prev;
    }
  }

  const XBase =
    activeModel.estimator === "fe" && activeModel.XKeptTilde
      ? activeModel.XKeptTilde
      : prependIntercept(panel.X);
  const kBase = XBase[0].length;
  const XBg = new Array(N);
  for (let i = 0; i < N; i++) {
    const row = new Float64Array(kBase + bgOrder);
    const src = XBase[i];
    for (let j = 0; j < kBase; j++) row[j] = src[j];
    for (let l = 0; l < bgOrder; l++) row[kBase + l] = lagCols[l][i];
    XBg[i] = row;
  }

  let meanE = 0;
  for (let i = 0; i < N; i++) meanE += e[i];
  meanE /= N;
  let tssE = 0;
  for (let i = 0; i < N; i++) {
    const d = e[i] - meanE;
    tssE += d * d;
  }

  if (tssE > 1e-24) {
    const qrBg = qrSolveRankRevealing(XBg, e, null, { relTol: 1e-8 });
    // Count how many lag columns survived rank-revealing QR
    const keptLags = qrBg.keptCols.filter((c) => c >= kBase).length;
    if (keptLags >= 1) {
      const r2Bg = Math.max(0, Math.min(1, 1 - qrBg.rss / tssE));
      const lmBg = N * r2Bg;
      rows.push({
        test: `Breusch-Godfrey Panel LM (Order ${bgOrder})`,
        valid: true,
        statType: "Chi2",
        statistic: lmBg,
        df1: keptLags,
        df2: null,
        pValue: chiSquarePValue(lmBg, keptLags),
        note: `H0: no serial correlation up to lag ${bgOrder} (pbgtest)`
      });
    } else {
      rows.push({
        test: `Breusch-Godfrey Panel LM (Order ${bgOrder})`,
        valid: false,
        statType: "Chi2",
        statistic: NaN,
        df1: bgOrder,
        df2: null,
        pValue: NaN,
        note: "Lagged residuals had zero variance or insufficient consecutive periods."
      });
    }
  }

  // 3) Bhargava-Franzini-Narendranathan Panel Durbin-Watson & Baltagi-Wu (1999) LBI
  let sumE2 = 0;
  let sumDiffSq = 0;
  let sumCross = 0;
  let nConsec = 0;

  for (let i = 0; i < N; i++) {
    sumE2 += e[i] * e[i];
    const prev = lag1Idx[i];
    if (prev !== -1) {
      const diff = e[i] - e[prev];
      sumDiffSq += diff * diff;
      sumCross += e[i] * e[prev];
      nConsec++;
    }
  }

  if (sumE2 > 1e-24 && nConsec > 0) {
    const panelDw = sumDiffSq / sumE2;
    // Exact Baltagi-Wu (1999) LBI = d1 + d2 + d3 + d4 = 2 * (1 - sum_{consec} e_it e_{i,t-1} / sum e^2)
    const baltagiWuLbi = 2 * (1 - sumCross / sumE2);

    rows.push({
      test: "Panel Durbin-Watson (Bhargava et al., 1982)",
      valid: true,
      statType: "DW",
      statistic: panelDw,
      df1: null,
      df2: null,
      pValue: NaN,
      note: "Reference ~2.0 under no AR(1) (< 2 indicates positive autocorrelation)"
    });
    rows.push({
      test: "Baltagi-Wu Locally Best Invariant (LBI)",
      valid: true,
      statType: "LBI",
      statistic: baltagiWuLbi,
      df1: null,
      df2: null,
      pValue: NaN,
      note: "Gap-safe unbalanced AR(1) diagnostic (~2.0 under H0: rho = 0)"
    });
  }

  return { rows, warnings };
}

/* ============================================================================
 * 6. CROSS-SECTIONAL DEPENDENCE (CSD) SUITE (PESARAN CD, BP LM, SCALED LM, BFK)
 * ========================================================================== */

/**
 * Computes Pesaran CD (2004/2015), Breusch-Pagan LM (1980; xttest2),
 * Pesaran Scaled LM (2004), and Baltagi-Feng-Kao (2012) Bias-Corrected Scaled LM.
 */
export function computeCsdDiagnostics(panel, activeModel) {
  const rows = [];
  const warnings = [];

  if (!activeModel || activeModel.error || !activeModel.residuals || activeModel.residuals.length !== panel.N) {
    return {
      rows,
      meanRho: NaN,
      meanAbsRho: NaN,
      nPairsValid: 0,
      nPairsTotal: 0,
      warnings: ["Cross-sectional dependence tests require full-panel N residuals."]
    };
  }

  const { N, G, T, entityOfRow, timeOfRow } = panel;
  const resid = activeModel.residuals;

  if (G < 2) {
    return {
      rows,
      meanRho: NaN,
      meanAbsRho: NaN,
      nPairsValid: 0,
      nPairsTotal: 0,
      warnings: ["Cross-sectional dependence requires at least 2 entities."]
    };
  }

  // Build G x T residual grid (NaN where unobserved)
  const eGrid = Array.from({ length: G }, () => new Float64Array(T).fill(NaN));
  for (let i = 0; i < N; i++) {
    eGrid[entityOfRow[i]][timeOfRow[i]] = resid[i];
  }

  const nPairsTotal = (G * (G - 1)) / 2;
  let nPairsValid = 0;
  let sumSqrtTRho = 0;
  let sumTRho2 = 0;
  let sumTRho2Minus1 = 0;
  let sumRho = 0;
  let sumAbsRho = 0;
  let sumTij = 0;
  let skippedShortPairs = 0;

  for (let i = 0; i < G - 1; i++) {
    const rowI = eGrid[i];
    for (let j = i + 1; j < G; j++) {
      const rowJ = eGrid[j];

      // Gather overlapping time observations
      let cnt = 0;
      let sumI = 0;
      let sumJ = 0;
      for (let t = 0; t < T; t++) {
        const ei = rowI[t];
        const ej = rowJ[t];
        if (Number.isFinite(ei) && Number.isFinite(ej)) {
          sumI += ei;
          sumJ += ej;
          cnt++;
        }
      }

      if (cnt < 3) {
        skippedShortPairs++;
        continue;
      }

      const mI = sumI / cnt;
      const mJ = sumJ / cnt;
      let cov = 0;
      let varI = 0;
      let varJ = 0;
      for (let t = 0; t < T; t++) {
        const ei = rowI[t];
        const ej = rowJ[t];
        if (Number.isFinite(ei) && Number.isFinite(ej)) {
          const di = ei - mI;
          const dj = ej - mJ;
          cov += di * dj;
          varI += di * di;
          varJ += dj * dj;
        }
      }

      if (varI <= 1e-24 || varJ <= 1e-24) {
        skippedShortPairs++;
        continue;
      }

      const rho = Math.max(-1, Math.min(1, cov / Math.sqrt(varI * varJ)));
      const rho2 = rho * rho;

      nPairsValid++;
      sumSqrtTRho += Math.sqrt(cnt) * rho;
      sumTRho2 += cnt * rho2;
      sumTRho2Minus1 += cnt * rho2 - 1;
      sumRho += rho;
      sumAbsRho += Math.abs(rho);
      sumTij += cnt;
    }
  }

  if (nPairsValid === 0) {
    return {
      rows,
      meanRho: NaN,
      meanAbsRho: NaN,
      nPairsValid: 0,
      nPairsTotal,
      warnings: [
        "No entity pairs shared at least 3 common time periods; cross-sectional dependence tests could not be computed."
      ]
    };
  }

  if (skippedShortPairs > 0) {
    warnings.push(
      `${skippedShortPairs} of ${nPairsTotal} entity pair(s) had fewer than 3 overlapping periods and were excluded from CSD statistics.`
    );
  }

  const meanRho = sumRho / nPairsValid;
  const meanAbsRho = sumAbsRho / nPairsValid;
  const avgTij = sumTij / nPairsValid;

  // 1) Pesaran CD (2004/2015)
  const pesaranCd = Math.sqrt(1 / nPairsValid) * sumSqrtTRho;
  rows.push({
    test: "Pesaran CD Test (2004 / 2015)",
    valid: true,
    statType: "z",
    statistic: pesaranCd,
    df: null,
    pValue: twoTailedNormalP(pesaranCd),
    note: `Mean |rho_ij| = ${meanAbsRho.toFixed(3)}, Mean rho_ij = ${meanRho.toFixed(3)} (valid for large G, small T)`
  });

  // 2) Breusch-Pagan LM (1980; STATA `xttest2`)
  rows.push({
    test: "Breusch-Pagan LM Test (xttest2)",
    valid: true,
    statType: "Chi2",
    statistic: sumTRho2,
    df: nPairsValid,
    pValue: chiSquarePValue(sumTRho2, nPairsValid),
    note: avgTij <= G
      ? "Asymptotic validity requires T > G (current avg T_ij <= G; prefer Pesaran CD)"
      : "Asymptotically valid for fixed G, large T"
  });

  // 3) Pesaran Scaled LM (2004)
  const scaledLm = Math.sqrt(1 / (2 * nPairsValid)) * sumTRho2Minus1;
  rows.push({
    test: "Pesaran Scaled LM Test (2004)",
    valid: true,
    statType: "z",
    statistic: scaledLm,
    df: null,
    pValue: twoTailedNormalP(scaledLm),
    note: "Standardized LM for large G and large T"
  });

  // 4) Baltagi-Feng-Kao (2012) Bias-Corrected Scaled LM
  const bcScaledLm =
    avgTij > 1 ? scaledLm - G / (2 * (avgTij - 1)) : NaN;
  rows.push({
    test: "Baltagi-Feng-Kao Bias-Corrected Scaled LM (2012)",
    valid: Number.isFinite(bcScaledLm),
    statType: "z",
    statistic: bcScaledLm,
    df: null,
    pValue: twoTailedNormalP(bcScaledLm),
    note: "Finite-T bias-corrected scaled LM (EViews FE parity)"
  });

  return {
    rows,
    meanRho,
    meanAbsRho,
    nPairsValid,
    nPairsTotal,
    warnings
  };
}

/* ============================================================================
 * 7. NORMALITY, RAMSEY RESET & CASEWISE OUTLIERS
 * ========================================================================== */

/**
 * Computes Residual Normality Diagnostics (Jarque-Bera & Shapiro-Wilk).
 */
export function computeResidualNormality(activeModel) {
  if (!activeModel || activeModel.error || !activeModel.residuals) {
    return { valid: false, rows: [], skewness: NaN, excessKurtosis: NaN, warnings: [] };
  }

  const resid = Array.from(activeModel.residuals).filter((v) => Number.isFinite(v));
  const n = resid.length;
  if (n < 4) {
    return {
      valid: false,
      rows: [],
      skewness: NaN,
      excessKurtosis: NaN,
      warnings: ["At least 4 residuals are required for normality testing."]
    };
  }

  let mean = 0;
  for (let i = 0; i < n; i++) mean += resid[i];
  mean /= n;

  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = resid[i] - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;

  const warnings = [];
  const rows = [];
  let skewness = NaN;
  let excessKurtosis = NaN;

  if (m2 > 1e-24) {
    skewness = m3 / Math.pow(m2, 1.5);
    excessKurtosis = m4 / (m2 * m2) - 3;
    const jbStat = (n / 6) * (skewness * skewness + (excessKurtosis * excessKurtosis) / 4);
    const jbP = chiSquarePValue(jbStat, 2);

    rows.push({
      test: "Jarque-Bera Test",
      statType: "Chi2",
      statistic: jbStat,
      df: 2,
      pValue: jbP,
      note: `Skewness = ${skewness.toFixed(3)}, Excess Kurtosis = ${excessKurtosis.toFixed(3)}`
    });
  }

  if (n <= 5000) {
    try {
      const sw = shapiroWilkTest(resid);
      const wStat = sw?.W ?? sw?.w ?? sw?.statistic ?? NaN;
      const wP = sw?.pValue ?? sw?.p ?? sw?.pval ?? NaN;
      if (Number.isFinite(wStat) && Number.isFinite(wP)) {
        rows.push({
          test: "Shapiro-Wilk Test",
          statType: "W",
          statistic: wStat,
          df: n,
          pValue: wP,
          note: `Evaluated on N = ${n} model residuals`
        });
      }
    } catch (_) {
      warnings.push("Shapiro-Wilk test could not be evaluated on the current residual vector.");
    }
  } else {
    warnings.push("Shapiro-Wilk test is omitted for N > 5,000; refer to Jarque-Bera test.");
  }

  return { valid: rows.length > 0, rows, skewness, excessKurtosis, warnings };
}

/**
 * Computes Ramsey RESET Functional Form Test (powers of fitted values: y_hat^2, y_hat^3).
 */
export function computePanelRamseyReset(panel, activeModel, powers = [2, 3]) {
  if (
    !activeModel ||
    activeModel.error ||
    !activeModel.fitted ||
    activeModel.fitted.length !== panel.N
  ) {
    return {
      valid: false,
      fStat: NaN,
      df1: 0,
      df2: 0,
      pValue: NaN,
      note: "Ramsey RESET requires full-panel N fitted values."
    };
  }

  const N = panel.N;
  const yh = activeModel.fitted;
  let meanYh = 0;
  for (let i = 0; i < N; i++) meanYh += yh[i];
  meanYh /= N;
  let ssYh = 0;
  for (let i = 0; i < N; i++) {
    const d = yh[i] - meanYh;
    ssYh += d * d;
  }
  const sdYh = Math.sqrt(ssYh / Math.max(1, N - 1));
  if (!(sdYh > 1e-14)) {
    return {
      valid: false,
      fStat: NaN,
      df1: 0,
      df2: 0,
      pValue: NaN,
      note: "Fitted values have zero variance."
    };
  }

  const zPowers = powers.map((p) => {
    const arr = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const z = (yh[i] - meanYh) / sdYh;
      arr[i] = Math.pow(z, p);
    }
    return arr;
  });

  // Build augmented design matrix respecting FE absorption if FE is active
  if (activeModel.estimator === "fe" && activeModel.yTilde && activeModel.XKeptTilde) {
    const effect = activeModel.effect || "individual";
    const ZMat = new Array(N);
    for (let i = 0; i < N; i++) {
      const row = new Float64Array(zPowers.length);
      for (let m = 0; m < zPowers.length; m++) row[m] = zPowers[m][i];
      ZMat[i] = row;
    }
    const zTr = transformWithin(panel.y, ZMat, panel, effect, panel.normWeights);
    const kBase = activeModel.XKeptTilde[0].length;
    const XAug = new Array(N);
    for (let i = 0; i < N; i++) {
      const row = new Float64Array(kBase + zPowers.length);
      for (let j = 0; j < kBase; j++) row[j] = activeModel.XKeptTilde[i][j];
      for (let m = 0; m < zPowers.length; m++) row[kBase + m] = zTr.XTilde[i][m];
      XAug[i] = row;
    }

    const qrAug = qrSolveRankRevealing(XAug, activeModel.yTilde, panel.normWeights, { relTol: 1e-8 });
    const df1 = qrAug.rank - activeModel.rank;
    const df2 = N - activeModel.dfAbsorbed - qrAug.rank;
    if (df1 <= 0 || df2 <= 0 || !(qrAug.rss > 0)) {
      return {
        valid: false,
        fStat: NaN,
        df1: Math.max(0, df1),
        df2: Math.max(0, df2),
        pValue: NaN,
        note: "Insufficient degrees of freedom or collinear polynomial terms."
      };
    }
    const diffRss = Math.max(0, activeModel.fit.rss - qrAug.rss);
    const fStat = (diffRss / df1) / (qrAug.rss / df2);
    return {
      valid: true,
      fStat,
      df1,
      df2,
      pValue: fPValue(fStat, df1, df2),
      note: `Powers of fitted values (${powers.map((p) => `y_hat^${p}`).join(", ")}) within FE transformation`
    };
  }

  // General Pooled / RE / FGLS / PCSE level RESET
  const XBase = prependIntercept(panel.X);
  const qrBase = qrSolveRankRevealing(XBase, panel.y, panel.normWeights, { relTol: 1e-8 });
  const kBase = XBase[0].length;
  const XAug = new Array(N);
  for (let i = 0; i < N; i++) {
    const row = new Float64Array(kBase + zPowers.length);
    for (let j = 0; j < kBase; j++) row[j] = XBase[i][j];
    for (let m = 0; m < zPowers.length; m++) row[kBase + m] = zPowers[m][i];
    XAug[i] = row;
  }

  const qrAug = qrSolveRankRevealing(XAug, panel.y, panel.normWeights, { relTol: 1e-8 });
  const df1 = qrAug.rank - qrBase.rank;
  const df2 = N - qrAug.rank;
  if (df1 <= 0 || df2 <= 0 || !(qrAug.rss > 0)) {
    return {
      valid: false,
      fStat: NaN,
      df1: Math.max(0, df1),
      df2: Math.max(0, df2),
      pValue: NaN,
      note: "Insufficient degrees of freedom or collinear polynomial terms."
    };
  }

  const diffRss = Math.max(0, qrBase.rss - qrAug.rss);
  const fStat = (diffRss / df1) / (qrAug.rss / df2);
  return {
    valid: true,
    fStat,
    df1,
    df2,
    pValue: fPValue(fStat, df1, df2),
    note: `Powers of fitted values (${powers.map((p) => `y_hat^${p}`).join(", ")})`
  };
}

/**
 * Detects Casewise Residual Outliers (|Standardized Residual| > threshold).
 */
export function computePanelCasewiseOutliers(panel, activeModel, threshold = 3.0) {
  if (!activeModel || activeModel.error || !activeModel.residuals) {
    return { count: 0, totalEvaluated: 0, threshold, rows: [] };
  }

  const resid = activeModel.residuals;
  const fitted = activeModel.fitted;
  const n = resid.length;
  if (n < 3) return { count: 0, totalEvaluated: n, threshold, rows: [] };

  let mean = 0;
  for (let i = 0; i < n; i++) mean += resid[i];
  mean /= n;

  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = resid[i] - mean;
    ss += d * d;
  }
  const sd = Math.sqrt(ss / Math.max(1, n - 1));
  if (!(sd > 1e-18)) {
    return { count: 0, totalEvaluated: n, threshold, rows: [] };
  }

  const isFd = activeModel.estimator === "fd" && Array.isArray(activeModel.obsIndices);
  const flagged = [];

  for (let i = 0; i < n; i++) {
    const z = (resid[i] - mean) / sd;
    if (Math.abs(z) > threshold) {
      const panelIdx = isFd ? activeModel.obsIndices[i] : i;
      const obsLabel =
        panelIdx < panel.rowLabels.length ? panel.rowLabels[panelIdx] : `Obs #${i + 1}`;
      const origCase =
        panelIdx < panel.origRowIndices.length ? panel.origRowIndices[panelIdx] + 1 : i + 1;
      const obsY = isFd
        ? fitted[i] + resid[i]
        : panelIdx < panel.y.length
        ? panel.y[panelIdx]
        : NaN;

      flagged.push({
        caseNumber: origCase,
        observation: obsLabel,
        observed: obsY,
        fitted: fitted ? fitted[i] : NaN,
        residual: resid[i],
        stdResidual: z
      });
    }
  }

  flagged.sort((a, b) => Math.abs(b.stdResidual) - Math.abs(a.stdResidual));

  return {
    count: flagged.length,
    totalEvaluated: n,
    threshold,
    rows: flagged.slice(0, 50),
    truncated: flagged.length > 50
  };
}
