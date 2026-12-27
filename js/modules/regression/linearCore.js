/**
 * linearCore.js — Shared Linear Regression Core Engine
 * Supports OLS / WLS, Robust SE (HC0–HC4, HAC Newey-West), Multi-Block Hierarchical
 * Regression (Enter / Stepwise / Remove / Backward / Forward), Exact SPSS Excluded
 * Variables (with Minimum Tolerance), Weighted Descriptives/Correlations, and Forecasting.
 * Zero DOM dependencies; uses SAT core math utilities exclusively.
 */

import {
  zeros,
  transpose,
  dot,
  matMul,
  matVecMul,
  invertMatrix
} from "../../core/math/linalg.js";

import {
  studentTPValueTwoTailed,
  studentTQuantile,
  fPValue
} from "../../core/math/distributions.js";

/* ============================================================================
 * 1. RANK-REVEALING HOUSEHOLDER QR (WITH COLUMN PIVOTING)
 * ========================================================================== */

export function qrSolveRankRevealing(A, b, tolFactor = 1e-11) {
  const n = A.length;
  const k = A[0].length;

  const R = new Array(n);
  for (let i = 0; i < n; i++) R[i] = A[i].slice();
  const qtB = b.slice();

  const pivot = new Array(k);
  const colNormSq = new Array(k);
  for (let j = 0; j < k; j++) {
    pivot[j] = j;
    let s = 0;
    for (let i = 0; i < n; i++) s += R[i][j] * R[i][j];
    colNormSq[j] = s;
  }

  const householderV = [];
  const householderBeta = [];
  const maxStep = Math.min(n, k);

  for (let step = 0; step < maxStep; step++) {
    let bestCol = step;
    let bestNormSq = colNormSq[step];
    for (let j = step + 1; j < k; j++) {
      if (colNormSq[j] > bestNormSq) {
        bestNormSq = colNormSq[j];
        bestCol = j;
      }
    }

    if (bestCol !== step) {
      const tmpP = pivot[step];
      pivot[step] = pivot[bestCol];
      pivot[bestCol] = tmpP;

      const tmpN = colNormSq[step];
      colNormSq[step] = colNormSq[bestCol];
      colNormSq[bestCol] = tmpN;

      for (let i = 0; i < n; i++) {
        const tmpV = R[i][step];
        R[i][step] = R[i][bestCol];
        R[i][bestCol] = tmpV;
      }
    }

    let normXSq = 0;
    for (let i = step; i < n; i++) normXSq += R[i][step] * R[i][step];
    const normX = Math.sqrt(normXSq);

    if (normX === 0) {
      householderV.push(null);
      householderBeta.push(0);
      continue;
    }

    const x0 = R[step][step];
    const sign = x0 >= 0 ? 1 : -1;
    const u0 = x0 + sign * normX;

    const v = new Float64Array(n - step);
    v[0] = 1;
    let vNormSq = 1;
    for (let i = step + 1; i < n; i++) {
      const val = R[i][step] / u0;
      v[i - step] = val;
      vNormSq += val * val;
    }
    const betaH = 2 / vNormSq;
    householderV.push(v);
    householderBeta.push(betaH);

    R[step][step] = -sign * normX;
    for (let i = step + 1; i < n; i++) R[i][step] = 0;

    for (let j = step + 1; j < k; j++) {
      let s = 0;
      for (let i = step; i < n; i++) s += v[i - step] * R[i][j];
      const factor = betaH * s;
      for (let i = step; i < n; i++) R[i][j] -= factor * v[i - step];
    }

    let sb = 0;
    for (let i = step; i < n; i++) sb += v[i - step] * qtB[i];
    const fb = betaH * sb;
    for (let i = step; i < n; i++) qtB[i] -= fb * v[i - step];

    for (let j = step + 1; j < k; j++) {
      let s = 0;
      for (let i = step + 1; i < n; i++) s += R[i][j] * R[i][j];
      colNormSq[j] = s;
    }
  }

  const maxDiag = maxStep > 0 ? Math.abs(R[0][0]) : 0;
  const tol = Math.max(n, k) * tolFactor * (maxDiag > 0 ? maxDiag : 1);
  let rank = 0;
  for (let i = 0; i < maxStep; i++) {
    if (Math.abs(R[i][i]) > tol) {
      rank++;
    } else {
      break;
    }
  }

  const betaPerm = new Array(k).fill(0);
  for (let i = rank - 1; i >= 0; i--) {
    let s = qtB[i];
    for (let j = i + 1; j < rank; j++) s -= R[i][j] * betaPerm[j];
    betaPerm[i] = s / R[i][i];
  }

  const beta = new Array(k).fill(0);
  const isAliased = new Array(k).fill(true);
  const activeCols = [];
  for (let j = 0; j < rank; j++) {
    const origIdx = pivot[j];
    beta[origIdx] = betaPerm[j];
    isAliased[origIdx] = false;
    activeCols.push(origIdx);
  }
  activeCols.sort((a, b) => a - b);

  const R11Inv = zeros(rank, rank);
  for (let i = rank - 1; i >= 0; i--) {
    R11Inv[i][i] = 1 / R[i][i];
    for (let j = i + 1; j < rank; j++) {
      let s = 0;
      for (let m = i + 1; m <= j; m++) s += R[i][m] * R11Inv[m][j];
      R11Inv[i][j] = -s / R[i][i];
    }
  }

  const XtXInvPerm = matMul(R11Inv, transpose(R11Inv));
  const activePosMap = new Map();
  for (let idx = 0; idx < activeCols.length; idx++) {
    activePosMap.set(activeCols[idx], idx);
  }

  const XtXInvActive = zeros(rank, rank);
  for (let i = 0; i < rank; i++) {
    const rowDest = activePosMap.get(pivot[i]);
    for (let j = 0; j < rank; j++) {
      const colDest = activePosMap.get(pivot[j]);
      XtXInvActive[rowDest][colDest] = XtXInvPerm[i][j];
    }
  }

  const hatDiag = new Array(n).fill(0);
  for (let col = 0; col < rank; col++) {
    const qCol = new Float64Array(n);
    qCol[col] = 1;
    for (let step = Math.min(maxStep - 1, householderV.length - 1); step >= 0; step--) {
      const v = householderV[step];
      const betaH = householderBeta[step];
      if (!v || betaH === 0) continue;
      let s = 0;
      for (let i = step; i < n; i++) s += v[i - step] * qCol[i];
      const f = betaH * s;
      for (let i = step; i < n; i++) qCol[i] -= f * v[i - step];
    }
    for (let i = 0; i < n; i++) hatDiag[i] += qCol[i] * qCol[i];
  }

  for (let i = 0; i < n; i++) {
    if (hatDiag[i] < 0) hatDiag[i] = 0;
    if (hatDiag[i] > 1) hatDiag[i] = 1;
  }

  return {
    rank,
    beta,
    isAliased,
    activeCols,
    XtXInvActive,
    hatDiag
  };
}

/* ============================================================================
 * 2. ROBUST COVARIANCE ESTIMATORS (HC0 - HC4 & HAC NEWEY-WEST)
 * ========================================================================== */

export function computeCovarianceMatrix({
  XwActive,
  ew,
  XtXInv,
  hatDiag,
  mse,
  seMethod = "OLS",
  hacLag = null
}) {
  const n = XwActive.length;
  const p = XtXInv.length;
  const dfRes = n - p;

  if (seMethod === "OLS") {
    const cov = zeros(p, p);
    for (let i = 0; i < p; i++) {
      for (let j = 0; j < p; j++) cov[i][j] = mse * XtXInv[i][j];
    }
    return { cov, seMethod: "OLS", hacLagUsed: null };
  }

  if (seMethod === "HAC") {
    const autoLag = Math.max(1, Math.floor(4 * Math.pow(n / 100, 2 / 9)));
    const maxAllowedLag = Math.max(1, Math.floor(n / 3));
    const L = Number.isFinite(hacLag) && hacLag >= 1
      ? Math.min(Math.floor(hacLag), maxAllowedLag)
      : Math.min(autoLag, maxAllowedLag);

    const g = new Array(n);
    for (let i = 0; i < n; i++) {
      const row = new Array(p);
      const ei = ew[i];
      const xi = XwActive[i];
      for (let j = 0; j < p; j++) row[j] = ei * xi[j];
      g[i] = row;
    }

    const meat = zeros(p, p);
    for (let i = 0; i < n; i++) {
      const gi = g[i];
      for (let a = 0; a < p; a++) {
        for (let b = 0; b < p; b++) meat[a][b] += gi[a] * gi[b];
      }
    }
    for (let l = 1; l <= L; l++) {
      const wBartlett = 1 - l / (L + 1);
      for (let i = l; i < n; i++) {
        const gi = g[i];
        const gil = g[i - l];
        for (let a = 0; a < p; a++) {
          for (let b = 0; b < p; b++) {
            meat[a][b] += wBartlett * (gi[a] * gil[b] + gil[a] * gi[b]);
          }
        }
      }
    }

    const dfScale = dfRes > 0 ? n / dfRes : 1;
    const cov = matMul(matMul(XtXInv, meat), XtXInv);
    for (let a = 0; a < p; a++) {
      for (let b = 0; b < p; b++) cov[a][b] *= dfScale;
    }
    return { cov, seMethod: "HAC", hacLagUsed: L };
  }

  // HC0, HC1, HC2, HC3, HC4
  const meat = zeros(p, p);
  for (let i = 0; i < n; i++) {
    const eSq = ew[i] * ew[i];
    const hi = hatDiag[i];
    const oneMinusH = Math.max(1e-12, 1 - hi);
    let omega = eSq;

    if (seMethod === "HC1") {
      omega = dfRes > 0 ? eSq * (n / dfRes) : eSq;
    } else if (seMethod === "HC2") {
      omega = eSq / oneMinusH;
    } else if (seMethod === "HC3") {
      omega = eSq / (oneMinusH * oneMinusH);
    } else if (seMethod === "HC4") {
      const delta = Math.min(4, (n * hi) / p);
      omega = eSq / Math.pow(oneMinusH, delta);
    }

    const xi = XwActive[i];
    for (let a = 0; a < p; a++) {
      const wxa = omega * xi[a];
      for (let b = 0; b < p; b++) meat[a][b] += wxa * xi[b];
    }
  }

  const cov = matMul(matMul(XtXInv, meat), XtXInv);
  return { cov, seMethod, hacLagUsed: null };
}

/* ============================================================================
 * 3. MAIN LINEAR REGRESSION FITTER (OLS & WLS — EXACT SPSS PARITY)
 * ========================================================================== */

export function fitLinearModel({
  y,
  Xcols,
  xNames,
  yName,
  weights = null,
  includeIntercept = true,
  seMethod = "OLS",
  hacLag = null,
  ciLevel = 95
}) {
  const n = y.length;
  const numPreds = Xcols.length;
  const k = includeIntercept ? numPreds + 1 : numPreds;

  const isWLS = Array.isArray(weights) && weights.length === n;
  const w = isWLS ? weights.slice() : new Array(n).fill(1);
  const sqrtW = w.map((wi) => Math.sqrt(wi));
  let sumW = 0;
  let sumLogW = 0;
  for (let i = 0; i < n; i++) {
    sumW += w[i];
    sumLogW += Math.log(w[i]);
  }

  const termNames = includeIntercept ? ["(Intercept)", ...xNames] : [...xNames];
  const X = new Array(n);
  const Xw = new Array(n);
  const yw = new Array(n);

  for (let i = 0; i < n; i++) {
    const row = new Array(k);
    const rowW = new Array(k);
    const sw = sqrtW[i];
    let colIdx = 0;
    if (includeIntercept) {
      row[0] = 1;
      rowW[0] = sw;
      colIdx = 1;
    }
    for (let j = 0; j < numPreds; j++) {
      const val = Xcols[j][i];
      row[colIdx + j] = val;
      rowW[colIdx + j] = val * sw;
    }
    X[i] = row;
    Xw[i] = rowW;
    yw[i] = y[i] * sw;
  }

  const qr = qrSolveRankRevealing(Xw, yw);
  const p = qr.rank;
  const dfRes = n - p;
  const dfReg = includeIntercept ? p - 1 : p;
  const dfTot = includeIntercept ? n - 1 : n;

  const yPred = new Array(n);
  const residuals = new Array(n);
  const ew = new Array(n);
  let sse = 0;
  let yMeanW = 0;
  for (let i = 0; i < n; i++) yMeanW += w[i] * y[i];
  yMeanW /= sumW;

  let yPredSumUnw = 0;
  for (let i = 0; i < n; i++) {
    let pred = 0;
    for (let j = 0; j < k; j++) pred += X[i][j] * qr.beta[j];
    yPred[i] = pred;
    yPredSumUnw += pred;
    const e = y[i] - pred;
    residuals[i] = e;
    const ewi = sqrtW[i] * e;
    ew[i] = ewi;
    sse += ewi * ewi;
  }
  const yPredMeanUnw = yPredSumUnw / n;

  let sst = 0;
  if (includeIntercept) {
    for (let i = 0; i < n; i++) {
      const dy = y[i] - yMeanW;
      sst += w[i] * dy * dy;
    }
  } else {
    for (let i = 0; i < n; i++) sst += w[i] * y[i] * y[i];
  }

  const ssrClean = Math.max(0, sst - sse);
  const msr = dfReg > 0 ? ssrClean / dfReg : NaN;
  const mse = dfRes > 0 ? sse / dfRes : NaN;
  const see = mse >= 0 ? Math.sqrt(mse) : NaN;
  const rmse = Math.sqrt(sse / n);

  const r2 = sst > 0 ? Math.max(0, Math.min(1, ssrClean / sst)) : 0;
  const r = Math.sqrt(r2);
  const adjR2 = dfRes > 0 ? 1 - ((1 - r2) * dfTot) / dfRes : NaN;

  const fOLS = dfReg > 0 && mse > 0 ? msr / mse : NaN;
  const pFOLS = Number.isFinite(fOLS) ? fPValue(fOLS, dfReg, dfRes) : NaN;

  const kParam = p + 1;
  const sigma2ML = sse / n;
  const logLik = sigma2ML > 0
    ? -0.5 * n * (Math.log(2 * Math.PI) + Math.log(sigma2ML) + 1) + 0.5 * sumLogW
    : NaN;
  const aic = Number.isFinite(logLik) ? -2 * logLik + 2 * kParam : NaN;
  const bic = Number.isFinite(logLik) ? -2 * logLik + Math.log(n) * kParam : NaN;
  const aicc = Number.isFinite(aic) && n > kParam + 1
    ? aic + (2 * kParam * (kParam + 1)) / (n - kParam - 1)
    : NaN;

  const XwActive = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Array(p);
    for (let a = 0; a < p; a++) row[a] = Xw[i][qr.activeCols[a]];
    XwActive[i] = row;
  }

  const olsCovObj = computeCovarianceMatrix({
    XwActive,
    ew,
    XtXInv: qr.XtXInvActive,
    hatDiag: qr.hatDiag,
    mse,
    seMethod: "OLS"
  });

  const selCovObj = seMethod === "OLS"
    ? olsCovObj
    : computeCovarianceMatrix({
        XwActive,
        ew,
        XtXInv: qr.XtXInvActive,
        hatDiag: qr.hatDiag,
        mse,
        seMethod,
        hacLag
      });

  // Robust Wald F-test for overall slopes
  let fWald = fOLS;
  let pFWald = pFOLS;
  if (seMethod !== "OLS" && dfReg > 0 && dfRes > 0) {
    const slopeActiveIndices = [];
    for (let a = 0; a < p; a++) {
      const origCol = qr.activeCols[a];
      if (!includeIntercept || origCol !== 0) slopeActiveIndices.push(a);
    }
    const q = slopeActiveIndices.length;
    if (q > 0) {
      const bSub = new Array(q);
      const VSub = zeros(q, q);
      for (let i = 0; i < q; i++) {
        const ai = slopeActiveIndices[i];
        bSub[i] = qr.beta[qr.activeCols[ai]];
        for (let j = 0; j < q; j++) {
          VSub[i][j] = selCovObj.cov[ai][slopeActiveIndices[j]];
        }
      }
      const VSubInv = invertMatrix(VSub);
      if (VSubInv) {
        const quad = dot(bSub, matVecMul(VSubInv, bSub));
        fWald = quad / q;
        pFWald = Number.isFinite(fWald) && fWald >= 0 ? fPValue(fWald, q, dfRes) : NaN;
      }
    }
  }

  const alpha = 1 - ciLevel / 100;
  const tCrit = dfRes > 0 ? studentTQuantile(1 - alpha / 2, dfRes) : NaN;

  let ssYW = 0;
  if (includeIntercept) {
    for (let i = 0; i < n; i++) {
      const dy = y[i] - yMeanW;
      ssYW += w[i] * dy * dy;
    }
  } else {
    for (let i = 0; i < n; i++) ssYW += w[i] * y[i] * y[i];
  }

  const activeColToPos = new Map();
  for (let a = 0; a < p; a++) activeColToPos.set(qr.activeCols[a], a);

  const coefficients = [];
  let sumVif = 0;
  let countVif = 0;

  for (let j = 0; j < k; j++) {
    const isInterceptTerm = includeIntercept && j === 0;
    const aliased = qr.isAliased[j];
    const bVal = aliased ? NaN : qr.beta[j];
    const activeIdx = activeColToPos.get(j);

    const seVal = !aliased && activeIdx !== undefined
      ? Math.sqrt(Math.max(0, selCovObj.cov[activeIdx][activeIdx]))
      : NaN;
    const seOLS = !aliased && activeIdx !== undefined
      ? Math.sqrt(Math.max(0, olsCovObj.cov[activeIdx][activeIdx]))
      : NaN;

    const tVal = Number.isFinite(seVal) && seVal > 0 ? bVal / seVal : NaN;
    const tOLS = Number.isFinite(seOLS) && seOLS > 0 ? bVal / seOLS : NaN;
    const pVal = Number.isFinite(tVal) && dfRes > 0 ? studentTPValueTwoTailed(tVal, dfRes) : NaN;
    const ciLower = Number.isFinite(tCrit) && Number.isFinite(seVal) ? bVal - tCrit * seVal : NaN;
    const ciUpper = Number.isFinite(tCrit) && Number.isFinite(seVal) ? bVal + tCrit * seVal : NaN;

    let stdBeta = null;
    let stdBetaSE = null;
    let zeroOrder = null;
    let partialCorr = null;
    let partCorr = null;
    let tolerance = null;
    let vif = null;

    if (!isInterceptTerm && !aliased) {
      const predIdx = includeIntercept ? j - 1 : j;
      const xCol = Xcols[predIdx];
      let xMeanW = 0;
      for (let i = 0; i < n; i++) xMeanW += w[i] * xCol[i];
      xMeanW /= sumW;

      let ssXCentered = 0;
      let sxyCentered = 0;
      let ssYCentered = 0;
      let ssXRaw = 0;
      for (let i = 0; i < n; i++) {
        const dx = xCol[i] - xMeanW;
        const dy = y[i] - yMeanW;
        ssXCentered += w[i] * dx * dx;
        ssYCentered += w[i] * dy * dy;
        sxyCentered += w[i] * dx * dy;
        ssXRaw += w[i] * xCol[i] * xCol[i];
      }

      const scaleFactor = includeIntercept
        ? (ssYW > 0 && ssXCentered > 0 ? Math.sqrt(ssXCentered / ssYW) : NaN)
        : (ssYW > 0 && ssXRaw > 0 ? Math.sqrt(ssXRaw / ssYW) : NaN);

      if (Number.isFinite(scaleFactor)) {
        stdBeta = bVal * scaleFactor;
        stdBetaSE = Number.isFinite(seVal) ? seVal * scaleFactor : NaN;
      }

      zeroOrder = ssXCentered > 0 && ssYCentered > 0
        ? sxyCentered / Math.sqrt(ssXCentered * ssYCentered)
        : NaN;

      if (Number.isFinite(tOLS) && dfRes > 0) {
        partialCorr = tOLS / Math.sqrt(tOLS * tOLS + dfRes);
        partCorr = tOLS * Math.sqrt(Math.max(0, 1 - r2) / dfRes);
      }

      if (includeIntercept && activeIdx !== undefined && ssXCentered > 0) {
        const rawVif = qr.XtXInvActive[activeIdx][activeIdx] * ssXCentered;
        vif = Math.max(1, rawVif);
        tolerance = 1 / vif;
      } else if (!includeIntercept && activeIdx !== undefined && ssXRaw > 0) {
        const rawVif = qr.XtXInvActive[activeIdx][activeIdx] * ssXRaw;
        vif = Math.max(1, rawVif);
        tolerance = 1 / vif;
      }

      if (Number.isFinite(vif)) {
        sumVif += vif;
        countVif++;
      }
    }

    coefficients.push({
      term: termNames[j],
      isIntercept: isInterceptTerm,
      aliased,
      b: bVal,
      se: seVal,
      seOLS,
      beta: stdBeta,
      betaSE: stdBetaSE,
      t: tVal,
      p: pVal,
      ciLower,
      ciUpper,
      zeroOrder,
      partialCorr,
      partCorr,
      tolerance,
      vif
    });
  }

  const meanVif = countVif > 0 ? sumVif / countVif : NaN;

  // Residual & Influence Vectors (Exact SPSS / JASP / R parity for both OLS and WLS)
  let ssPredUnw = 0;
  for (let i = 0; i < n; i++) {
    const dp = yPred[i] - yPredMeanUnw;
    ssPredUnw += dp * dp;
  }
  const sdPredUnw = n > 1 ? Math.sqrt(ssPredUnw / (n - 1)) : NaN;

  const zPred = new Array(n);
  const sePred = new Array(n);
  const adjPred = new Array(n);
  const deletedResid = new Array(n);
  const zResid = new Array(n);
  const sResid = new Array(n);
  const sdResid = new Array(n);
  const centeredLeverage = new Array(n);
  const mahalanobis = new Array(n);
  const cooksD = new Array(n);
  const dffits = new Array(n);

  for (let i = 0; i < n; i++) {
    const hi = qr.hatDiag[i];
    const oneMinusH = Math.max(1e-12, 1 - hi);

    // Unweighted ZPRED always has exact mean = 0, SD = 1 (safe for both OLS and WLS plots)
    zPred[i] = sdPredUnw > 0 ? (yPred[i] - yPredMeanUnw) / sdPredUnw : 0;

    // Exact SPSS Standard Error of Predicted Value: SE(yHat_i) = SEE * sqrt(h_i / w_i)
    sePred[i] = Number.isFinite(see) && w[i] > 0 ? see * Math.sqrt(hi / w[i]) : NaN;

    // Exact SPSS Deleted Residual & Adjusted Predicted Value
    const dRes = residuals[i] / oneMinusH;
    deletedResid[i] = dRes;
    adjPred[i] = y[i] - dRes;

    zResid[i] = see > 0 ? ew[i] / see : 0;

    const sr = see > 0 ? ew[i] / (see * Math.sqrt(oneMinusH)) : 0;
    sResid[i] = sr;

    const denomDel = dfRes - sr * sr;
    if (dfRes > 1 && denomDel > 1e-12) {
      sdResid[i] = sr * Math.sqrt((dfRes - 1) / denomDel);
    } else {
      sdResid[i] = sr;
    }

    // Exact SPSS Centered Leverage & Mahalanobis Distance for BOTH OLS and WLS:
    // With intercept: h_centered_i = h_i - w_i / sumW  (equals h_i - 1/n under OLS)
    //                 Mahalanobis_i = (n - 1) * h_centered_i
    // Without intercept: h_centered_i = h_i, Mahalanobis_i = n * h_i
    const hCent = includeIntercept
      ? Math.max(0, hi - w[i] / sumW)
      : Math.max(0, hi);
    centeredLeverage[i] = hCent;
    mahalanobis[i] = includeIntercept ? (n - 1) * hCent : n * hCent;

    cooksD[i] = p > 0 ? ((sr * sr) / p) * (hi / oneMinusH) : 0;
    dffits[i] = sdResid[i] * Math.sqrt(hi / oneMinusH);
  }

  return {
    yName,
    xNames,
    termNames,
    activeTermNames: qr.activeCols.map((idx) => termNames[idx]),
    activeCols: qr.activeCols,
    includeIntercept,
    isWLS,
    seMethod: selCovObj.seMethod,
    hacLagUsed: selCovObj.hacLagUsed,
    ciLevel,
    n,
    k,
    rank: p,
    hasAliased: p < k,
    dfReg,
    dfRes,
    dfTot,
    summary: {
      r,
      r2,
      adjR2,
      see,
      rmse,
      ssr: ssrClean,
      sse,
      sst,
      msr,
      mse,
      fOLS,
      pFOLS,
      fWald,
      pFWald,
      logLik,
      aic,
      bic,
      aicc,
      kParam,
      meanVif
    },
    coefficients,
    covMatrix: selCovObj.cov,
    olsCovMatrix: olsCovObj.cov,
    XtXInvActive: qr.XtXInvActive,
    data: {
      y,
      Xcols,
      X,
      Xw,
      XwActive,
      weights: w,
      sqrtW
    },
    diagnostics: {
      yPred,
      zPred,
      sePred,
      adjPred,
      residuals,
      deletedResid,
      weightedResiduals: ew,
      zResid,
      sResid,
      sdResid,
      leverage: qr.hatDiag,
      centeredLeverage,
      mahalanobis,
      cooksD,
      dffits
    }
  };
}

/* ============================================================================
 * 4. HIERARCHICAL MODEL COMPARISON, EXCLUDED VARIABLES & MULTI-BLOCK ENGINE
 * ========================================================================== */

export function computeModelComparison(prevModel, currModel) {
  if (!prevModel) {
    return {
      r2Change: currModel.summary.r2,
      fChange: currModel.summary.fOLS,
      df1: currModel.dfReg,
      df2: currModel.dfRes,
      pFChange: currModel.summary.pFOLS
    };
  }

  const r2Change = currModel.summary.r2 - prevModel.summary.r2;
  const rankDiff = currModel.rank - prevModel.rank;

  if (rankDiff > 0) {
    const df1 = rankDiff;
    const df2 = currModel.dfRes;
    const sseDiff = Math.max(0, prevModel.summary.sse - currModel.summary.sse);
    const fChange = df2 > 0 && currModel.summary.mse > 0
      ? (sseDiff / df1) / currModel.summary.mse
      : NaN;
    const pFChange = Number.isFinite(fChange) ? fPValue(fChange, df1, df2) : NaN;
    return { r2Change, fChange, df1, df2, pFChange };
  }

  if (rankDiff < 0) {
    const df1 = -rankDiff;
    const df2 = prevModel.dfRes;
    const sseDiff = Math.max(0, currModel.summary.sse - prevModel.summary.sse);
    const fChange = df2 > 0 && prevModel.summary.mse > 0
      ? (sseDiff / df1) / prevModel.summary.mse
      : NaN;
    const pFChange = Number.isFinite(fChange) ? fPValue(fChange, df1, df2) : NaN;
    return { r2Change, fChange, df1, df2, pFChange };
  }

  return { r2Change, fChange: NaN, df1: 0, df2: currModel.dfRes, pFChange: NaN };
}

/**
 * Computes exact SPSS Excluded Variables statistics (Beta In, t, p, Partial r,
 * Tolerance, VIF, and Minimum Tolerance across all active + candidate terms).
 */
export function computeExcludedVariables({
  y,
  allXcols,
  allXNames,
  yName,
  activeIndices,
  excludedIndices,
  weights = null,
  includeIntercept = true
}) {
  const results = [];
  for (const candIdx of excludedIndices) {
    const testIndices = [...activeIndices, candIdx];
    const testModel = fitLinearModel({
      y,
      Xcols: testIndices.map((idx) => allXcols[idx]),
      xNames: testIndices.map((idx) => allXNames[idx]),
      yName,
      weights,
      includeIntercept,
      seMethod: "OLS"
    });

    const coefIdx = includeIntercept ? testIndices.length : testIndices.length - 1;
    const c = testModel.coefficients[coefIdx];

    // Exact SPSS Minimum Tolerance = min tolerance across all predictors in active U {cand}
    let minTol = Infinity;
    for (const tc of testModel.coefficients) {
      if (tc.isIntercept) continue;
      if (tc.aliased) {
        minTol = 0;
        break;
      }
      if (Number.isFinite(tc.tolerance) && tc.tolerance < minTol) {
        minTol = tc.tolerance;
      }
    }
    if (!Number.isFinite(minTol) || minTol === Infinity) minTol = NaN;

    results.push({
      index: candIdx,
      term: allXNames[candIdx],
      aliased: c.aliased,
      betaIn: c.beta,
      t: c.t,
      p: c.p,
      partialCorr: c.partialCorr,
      tolerance: c.tolerance,
      vif: c.vif,
      minTolerance: minTol
    });
  }
  return results;
}

/**
 * Executes SPSS-parity Multi-Block Hierarchical Regression (up to N blocks),
 * where each block specifies its own list of predictor indices and its own method:
 * "enter" | "stepwise" | "remove" | "backward" | "forward".
 */
export function runHierarchicalBlocks({
  y,
  allXcols,
  allXNames,
  yName,
  blocksConfig = [],
  pEnter = 0.05,
  pRemove = 0.10,
  minTolCutoff = 1e-4,
  weights = null,
  includeIntercept = true,
  seMethod = "OLS",
  hacLag = null,
  ciLevel = 95
}) {
  const allIndices = allXNames.map((_, i) => i);
  const steps = [];
  const notices = [];
  let active = [];
  let prevModel = null;

  const fitWithIndices = (indices, useFinalSE = true) =>
    fitLinearModel({
      y,
      Xcols: indices.map((idx) => allXcols[idx]),
      xNames: indices.map((idx) => allXNames[idx]),
      yName,
      weights,
      includeIntercept,
      seMethod: useFinalSE ? seMethod : "OLS",
      hacLag: useFinalSE ? hacLag : null,
      ciLevel
    });

  const recordStep = ({ blockNumber, enteredNames = [], removedNames = [], methodLabel }) => {
    // Guard: if 0 active predictors and no intercept, cannot fit
    if (active.length === 0 && !includeIntercept) {
      notices.push(`Block ${blockNumber}: Removal skipped because a no-intercept model requires at least one predictor.`);
      return false;
    }

    const model = fitWithIndices(active, true);
    const comparison = computeModelComparison(prevModel, model);
    const activeSet = new Set(active);
    const exclIndices = allIndices.filter((idx) => !activeSet.has(idx));
    const excludedStats = exclIndices.length > 0
      ? computeExcludedVariables({
          y,
          allXcols,
          allXNames,
          yName,
          activeIndices: active,
          excludedIndices: exclIndices,
          weights,
          includeIntercept
        })
      : [];

    steps.push({
      stepNumber: steps.length + 1,
      blockNumber,
      enteredNames: enteredNames.slice(),
      removedNames: removedNames.slice(),
      methodLabel,
      activeIndices: active.slice(),
      model,
      comparison,
      excludedStats
    });
    prevModel = model;
    return true;
  };

  for (const blk of blocksConfig) {
    const blkNum = blk.blockNumber;
    const method = blk.method || "enter";
    const blkIndices = Array.isArray(blk.indices) ? blk.indices : [];
    if (blkIndices.length === 0) continue;

    if (method === "enter") {
      const activeSet = new Set(active);
      const toAdd = blkIndices.filter((idx) => !activeSet.has(idx));
      if (toAdd.length === 0) {
        notices.push(`Block ${blkNum} (Enter): All assigned variables are already in the model.`);
        continue;
      }
      active = [...active, ...toAdd];
      recordStep({
        blockNumber: blkNum,
        enteredNames: toAdd.map((idx) => allXNames[idx]),
        methodLabel: `Block ${blkNum}: Enter`
      });
    } else if (method === "remove") {
      const remSet = new Set(blkIndices);
      const toRemove = active.filter((idx) => remSet.has(idx));
      if (toRemove.length === 0) {
        notices.push(`Block ${blkNum} (Remove): None of the specified variables were active in the model.`);
        continue;
      }
      const nextActive = active.filter((idx) => !remSet.has(idx));
      if (nextActive.length === 0 && !includeIntercept) {
        notices.push(`Block ${blkNum} (Remove): Cannot remove all predictors from a no-intercept model.`);
        continue;
      }
      active = nextActive;
      recordStep({
        blockNumber: blkNum,
        removedNames: toRemove.map((idx) => allXNames[idx]),
        methodLabel: `Block ${blkNum}: Remove`
      });
    } else if (method === "forward" || method === "stepwise") {
      const blkSet = new Set(blkIndices);
      const maxIter = Math.max(10, blkIndices.length * 3 + 5);
      let blockMadeChange = false;

      for (let iter = 0; iter < maxIter; iter++) {
        const activeSet = new Set(active);
        const candidates = blkIndices.filter((idx) => !activeSet.has(idx));
        if (candidates.length === 0) break;

        const evals = computeExcludedVariables({
          y,
          allXcols,
          allXNames,
          yName,
          activeIndices: active,
          excludedIndices: candidates,
          weights,
          includeIntercept
        }).filter(
          (e) =>
            !e.aliased &&
            Number.isFinite(e.p) &&
            Number.isFinite(e.minTolerance) &&
            e.minTolerance >= minTolCutoff
        );

        if (evals.length === 0) break;
        evals.sort((a, b) => a.p - b.p || Math.abs(b.t) - Math.abs(a.t));
        const best = evals[0];

        if (best.p <= pEnter) {
          active = [...active, best.index];
          blockMadeChange = true;
          recordStep({
            blockNumber: blkNum,
            enteredNames: [best.term],
            methodLabel: method === "stepwise"
              ? `Block ${blkNum}: Stepwise (PIN ≤ ${pEnter}, POUT ≥ ${pRemove})`
              : `Block ${blkNum}: Forward (PIN ≤ ${pEnter})`
          });
        } else {
          break;
        }

        // Stepwise backward pruning (only among variables belonging to this block, matching SPSS)
        if (method === "stepwise") {
          let pruned = true;
          while (pruned) {
            pruned = false;
            const curOLS = fitWithIndices(active, false);
            let worstPos = -1;
            let worstP = -1;

            for (let pos = 0; pos < active.length; pos++) {
              const origIdx = active[pos];
              if (!blkSet.has(origIdx)) continue;
              const cIdx = includeIntercept ? pos + 1 : pos;
              const c = curOLS.coefficients[cIdx];
              const pVal = c.aliased || !Number.isFinite(c.p) ? 1.0 : c.p;
              if (pVal > worstP) {
                worstP = pVal;
                worstPos = pos;
              }
            }

            if (worstPos !== -1 && worstP >= pRemove) {
              if (active.length === 1 && !includeIntercept) break;
              const removedIdx = active[worstPos];
              active = active.filter((_, pIdx) => pIdx !== worstPos);
              recordStep({
                blockNumber: blkNum,
                removedNames: [allXNames[removedIdx]],
                methodLabel: `Block ${blkNum}: Stepwise (Removed, POUT ≥ ${pRemove})`
              });
              pruned = true;
            }
          }
        }
      }

      if (!blockMadeChange) {
        notices.push(`Block ${blkNum} (${method === "stepwise" ? "Stepwise" : "Forward"}): No candidate variable met the entry criterion (p ≤ ${pEnter}).`);
      }
    } else if (method === "backward") {
      const blkSet = new Set(blkIndices);
      const activeSet = new Set(active);
      const toAdd = blkIndices.filter((idx) => !activeSet.has(idx));

      // SPSS Backward: enter any not-yet-active variables in this block first
      if (toAdd.length > 0) {
        active = [...active, ...toAdd];
        recordStep({
          blockNumber: blkNum,
          enteredNames: toAdd.map((idx) => allXNames[idx]),
          methodLabel: `Block ${blkNum}: Enter (Backward Initial)`
        });
      }

      const maxIter = Math.max(10, blkIndices.length + 2);
      for (let iter = 0; iter < maxIter; iter++) {
        const removable = active.filter((idx) => blkSet.has(idx));
        if (removable.length === 0) break;
        if (active.length <= 1 && !includeIntercept) break;

        const curOLS = fitWithIndices(active, false);
        let worstPos = -1;
        let worstP = -1;

        for (let pos = 0; pos < active.length; pos++) {
          const origIdx = active[pos];
          if (!blkSet.has(origIdx)) continue;
          const cIdx = includeIntercept ? pos + 1 : pos;
          const c = curOLS.coefficients[cIdx];
          const pVal = c.aliased || !Number.isFinite(c.p) ? 1.0 : c.p;
          if (pVal > worstP) {
            worstP = pVal;
            worstPos = pos;
          }
        }

        if (worstPos !== -1 && worstP >= pRemove) {
          const removedIdx = active[worstPos];
          active = active.filter((_, pIdx) => pIdx !== worstPos);
          recordStep({
            blockNumber: blkNum,
            removedNames: [allXNames[removedIdx]],
            methodLabel: `Block ${blkNum}: Backward (POUT ≥ ${pRemove})`
          });
          if (active.length === 0) break;
        } else {
          break;
        }
      }
    }
  }

  // If no step succeeded at all (e.g., Block 1 Forward/Stepwise entered nothing), compute Model 0 excluded table
  let emptyExcludedStats = [];
  if (steps.length === 0) {
    emptyExcludedStats = computeExcludedVariables({
      y,
      allXcols,
      allXNames,
      yName,
      activeIndices: [],
      excludedIndices: allIndices,
      weights,
      includeIntercept
    });
  }

  return {
    steps,
    notices,
    emptySelection: steps.length === 0 || active.length === 0,
    finalActiveIndices: active,
    finalModel: steps.length > 0 ? steps[steps.length - 1].model : null,
    emptyExcludedStats
  };
}

/**
 * Legacy wrapper retained for backward compatibility.
 */
export function runVariableSelection({
  y,
  allXcols,
  allXNames,
  yName,
  lockedIndices = [],
  candidateIndices = [],
  method = "stepwise",
  pEnter = 0.05,
  pRemove = 0.10,
  weights = null,
  includeIntercept = true,
  seMethod = "OLS",
  hacLag = null,
  ciLevel = 95
}) {
  const blocksConfig = [];
  if (lockedIndices.length > 0) {
    blocksConfig.push({ blockNumber: 1, method: "enter", indices: lockedIndices });
    blocksConfig.push({ blockNumber: 2, method, indices: candidateIndices });
  } else {
    blocksConfig.push({ blockNumber: 1, method, indices: candidateIndices });
  }
  const res = runHierarchicalBlocks({
    y,
    allXcols,
    allXNames,
    yName,
    blocksConfig,
    pEnter,
    pRemove,
    weights,
    includeIntercept,
    seMethod,
    hacLag,
    ciLevel
  });
  return {
    method,
    pEnter,
    pRemove,
    steps: res.steps,
    emptySelection: res.emptySelection,
    finalActiveIndices: res.finalActiveIndices,
    finalModel: res.finalModel,
    finalExcludedStats: res.steps.length > 0
      ? res.steps[res.steps.length - 1].excludedStats
      : res.emptyExcludedStats
  };
}

/* ============================================================================
 * 5. DESCRIPTIVES & PEARSON CORRELATION MATRIX (SUPPORTS SPSS WLS WEIGHTS)
 * ========================================================================== */

/**
 * Computes descriptives (N, Mean, SD, SE, Min, Max) and Pearson correlation matrix.
 * When `weights` is provided (WLS), computes exact SPSS WLS weighted Mean,
 * weighted SD = sqrt(sum(w_i * (x_i - mean_w)^2) / (N - 1)), and weighted Pearson r.
 */
export function computeDescriptivesAndCorrelations(varNames, columns, weights = null) {
  const m = varNames.length;
  const n = columns[0].length;
  const isWLS = Array.isArray(weights) && weights.length === n;
  const w = isWLS ? weights : new Array(n).fill(1);

  let sumW = 0;
  for (let i = 0; i < n; i++) sumW += w[i];

  const stats = [];
  for (let j = 0; j < m; j++) {
    const col = columns[j];
    let wSum = 0;
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = col[i];
      wSum += w[i] * v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const mean = wSum / sumW;
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const d = col[i] - mean;
      ss += w[i] * d * d;
    }
    const sd = n > 1 ? Math.sqrt(ss / (n - 1)) : NaN;
    const se = n > 0 && Number.isFinite(sd) ? sd / Math.sqrt(n) : NaN;
    stats.push({ variable: varNames[j], n, mean, sd, se, min, max, ss });
  }

  const corrR = zeros(m, m);
  const corrP = zeros(m, m);
  for (let a = 0; a < m; a++) {
    corrR[a][a] = 1;
    corrP[a][a] = null;
    for (let b = a + 1; b < m; b++) {
      const ca = columns[a];
      const cb = columns[b];
      const ma = stats[a].mean;
      const mb = stats[b].mean;
      let sxy = 0;
      for (let i = 0; i < n; i++) sxy += w[i] * (ca[i] - ma) * (cb[i] - mb);
      const denom = Math.sqrt(stats[a].ss * stats[b].ss);
      const r = denom > 0 ? Math.max(-1, Math.min(1, sxy / denom)) : NaN;
      corrR[a][b] = r;
      corrR[b][a] = r;

      let p = NaN;
      if (Number.isFinite(r) && n > 2) {
        if (Math.abs(r) >= 1) {
          p = 0;
        } else {
          const t = (r * Math.sqrt(n - 2)) / Math.sqrt(1 - r * r);
          p = studentTPValueTwoTailed(t, n - 2);
        }
      }
      corrP[a][b] = p;
      corrP[b][a] = p;
    }
  }

  return { stats, corrR, corrP, isWLS };
}

/* ============================================================================
 * 6. FORECASTING ENGINE (RETAINED IN CORE FOR UPCOMING TIME SERIES MODULES)
 * ========================================================================== */

function extrapolateSeries(series, horizon, rule) {
  const n = series.length;
  const projected = new Array(horizon);
  const projVar = new Array(horizon).fill(0);

  if (rule === "last") {
    const lastVal = series[n - 1];
    for (let h = 0; h < horizon; h++) projected[h] = lastVal;
    return { values: projected, variances: projVar, methodLabel: "Last Value (LOCF)" };
  }

  if (rule === "mean") {
    let s = 0;
    for (let i = 0; i < n; i++) s += series[i];
    const meanVal = s / n;
    for (let h = 0; h < horizon; h++) projected[h] = meanVal;
    return { values: projected, variances: projVar, methodLabel: "Sample Mean" };
  }

  if (rule === "ar1" && n >= 4) {
    let mxPrev = 0;
    let mxCurr = 0;
    const m = n - 1;
    for (let i = 1; i < n; i++) {
      mxPrev += series[i - 1];
      mxCurr += series[i];
    }
    mxPrev /= m;
    mxCurr /= m;
    let sxx = 0;
    let sxy = 0;
    for (let i = 1; i < n; i++) {
      const dx = series[i - 1] - mxPrev;
      const dy = series[i] - mxCurr;
      sxx += dx * dx;
      sxy += dx * dy;
    }
    const phi = sxx > 1e-12 ? sxy / sxx : 0;

    if (Math.abs(phi) < 0.99) {
      const c = mxCurr - phi * mxPrev;
      let sse = 0;
      for (let i = 1; i < n; i++) {
        const err = series[i] - (c + phi * series[i - 1]);
        sse += err * err;
      }
      const sig2 = m > 2 ? sse / (m - 2) : sse / Math.max(1, m);
      let prev = series[n - 1];
      let cumPhiSq = 0;
      for (let h = 0; h < horizon; h++) {
        const nextVal = c + phi * prev;
        projected[h] = nextVal;
        cumPhiSq += Math.pow(phi, 2 * h);
        projVar[h] = sig2 * cumPhiSq;
        prev = nextVal;
      }
      return { values: projected, variances: projVar, methodLabel: "AR(1) Recursive" };
    } else {
      let drift = 0;
      for (let i = 1; i < n; i++) drift += series[i] - series[i - 1];
      drift /= m;
      let sse = 0;
      for (let i = 1; i < n; i++) {
        const err = (series[i] - series[i - 1]) - drift;
        sse += err * err;
      }
      const sig2 = m > 1 ? sse / (m - 1) : 0;
      let prev = series[n - 1];
      for (let h = 0; h < horizon; h++) {
        prev += drift;
        projected[h] = prev;
        projVar[h] = sig2 * (h + 1);
      }
      return { values: projected, variances: projVar, methodLabel: "Random Walk w/ Drift" };
    }
  }

  const tMean = (n + 1) / 2;
  let xMean = 0;
  for (let i = 0; i < n; i++) xMean += series[i];
  xMean /= n;
  let stt = 0;
  let stx = 0;
  for (let i = 0; i < n; i++) {
    const dt = (i + 1) - tMean;
    stt += dt * dt;
    stx += dt * (series[i] - xMean);
  }
  const slope = stt > 0 ? stx / stt : 0;
  const intercept = xMean - slope * tMean;
  let sse = 0;
  for (let i = 0; i < n; i++) {
    const err = series[i] - (intercept + slope * (i + 1));
    sse += err * err;
  }
  const mseT = n > 2 ? sse / (n - 2) : 0;
  for (let h = 0; h < horizon; h++) {
    const tFuture = n + h + 1;
    projected[h] = intercept + slope * tFuture;
    const dt = tFuture - tMean;
    projVar[h] = mseT * (1 + 1 / n + (stt > 0 ? (dt * dt) / stt : 0));
  }
  return { values: projected, variances: projVar, methodLabel: "Linear Time Trend" };
}

export function computeForecast(model, {
  mode = "static",
  horizon = 5,
  xRule = "auto",
  futureXRows = [],
  ciLevel = 95
} = {}) {
  const n = model.n;
  const y = model.data.y;
  const yHat = model.diagnostics.yPred;
  const e = model.diagnostics.residuals;
  const H = Math.max(1, Math.min(24, Math.round(horizon || 5)));

  let sumSqErr = 0, sumAbsErr = 0, sumApe = 0, countNzY = 0, sumSape = 0;
  let sumY = 0, sumYHat = 0, sumYSq = 0, sumYHatSq = 0;

  for (let i = 0; i < n; i++) {
    const err = yHat[i] - y[i];
    const absErr = Math.abs(err);
    sumSqErr += err * err;
    sumAbsErr += absErr;
    sumY += y[i];
    sumYHat += yHat[i];
    sumYSq += y[i] * y[i];
    sumYHatSq += yHat[i] * yHat[i];

    if (Math.abs(y[i]) > 1e-12) {
      sumApe += absErr / Math.abs(y[i]);
      countNzY++;
    }
    const denomS = Math.abs(y[i]) + Math.abs(yHat[i]);
    if (denomS > 1e-12) sumSape += (2 * absErr) / denomS;
  }

  const mseIn = sumSqErr / n;
  const rmseIn = Math.sqrt(mseIn);
  const maeIn = sumAbsErr / n;
  const mapeIn = countNzY > 0 ? (100 * sumApe) / countNzY : NaN;
  const smapeIn = (100 * sumSape) / n;

  const rmsY = Math.sqrt(sumYSq / n);
  const rmsYHat = Math.sqrt(sumYHatSq / n);
  const theilU1 = (rmsY + rmsYHat) > 0 ? rmseIn / (rmsY + rmsYHat) : NaN;

  const meanY = sumY / n;
  const meanYHat = sumYHat / n;
  let varYPop = 0, varYHatPop = 0, covYYHatPop = 0;
  for (let i = 0; i < n; i++) {
    const dy = y[i] - meanY;
    const dh = yHat[i] - meanYHat;
    varYPop += dy * dy;
    varYHatPop += dh * dh;
    covYYHatPop += dy * dh;
  }
  varYPop /= n;
  varYHatPop /= n;
  covYYHatPop /= n;
  const sdYPop = Math.sqrt(varYPop);
  const sdYHatPop = Math.sqrt(varYHatPop);
  const rYYHat = (sdYPop > 0 && sdYHatPop > 0) ? covYYHatPop / (sdYPop * sdYHatPop) : 0;

  const biasProp = mseIn > 0 ? Math.pow(meanYHat - meanY, 2) / mseIn : NaN;
  const varProp = mseIn > 0 ? Math.pow(sdYHatPop - sdYPop, 2) / mseIn : NaN;
  const covProp = mseIn > 0 ? (2 * (1 - rYYHat) * sdYHatPop * sdYPop) / mseIn : NaN;

  let u2Num = 0, u2Den = 0, u2Valid = true;
  for (let i = 1; i < n; i++) {
    if (Math.abs(y[i - 1]) < 1e-12) {
      u2Valid = false;
      break;
    }
    const fRel = (yHat[i] - y[i]) / y[i - 1];
    const nRel = (y[i] - y[i - 1]) / y[i - 1];
    u2Num += fRel * fRel;
    u2Den += nRel * nRel;
  }
  const theilU2 = u2Valid && u2Den > 0 ? Math.sqrt(u2Num / u2Den) : NaN;

  let numRho = 0, denRho = 0;
  for (let i = 0; i < n; i++) denRho += e[i] * e[i];
  for (let i = 1; i < n; i++) numRho += e[i] * e[i - 1];
  const rho1 = Math.max(-0.98, Math.min(0.98, denRho > 0 ? numRho / denRho : 0));

  const effectiveXRule = xRule === "auto"
    ? (mode === "dynamic" ? "ar1" : "trend")
    : xRule;

  const numPreds = model.xNames.length;
  const extrapPreds = new Array(numPreds);
  for (let j = 0; j < numPreds; j++) {
    extrapPreds[j] = extrapolateSeries(model.data.Xcols[j], H, effectiveXRule);
  }

  const alpha = 1 - ciLevel / 100;
  const tCrit = model.dfRes > 0 ? studentTQuantile(1 - alpha / 2, model.dfRes) : 1.96;
  const mse = model.summary.mse;
  const sigmaU2 = mse * (1 - rho1 * rho1);
  const lastResid = e[n - 1];

  const activeCols = model.activeCols;
  const p = activeCols.length;
  const covActive = model.covMatrix;

  const forecasts = [];
  let cumRhoSq = 0;

  for (let h = 0; h < H; h++) {
    const step = h + 1;
    const periodIndex = n + step;
    const hasDatasetX = xRule === "auto" && h < futureXRows.length && Array.isArray(futureXRows[h]);

    const xFull = new Array(model.k);
    const xPredVals = {};
    let xExtraVar = 0;
    let colOffset = 0;
    if (model.includeIntercept) {
      xFull[0] = 1;
      colOffset = 1;
    }

    for (let j = 0; j < numPreds; j++) {
      const val = hasDatasetX ? futureXRows[h][j] : extrapPreds[j].values[h];
      xFull[colOffset + j] = val;
      xPredVals[model.xNames[j]] = val;
      if (!hasDatasetX && mode === "dynamic") {
        const bCoef = model.coefficients[colOffset + j]?.b || 0;
        xExtraVar += bCoef * bCoef * extrapPreds[j].variances[h];
      }
    }

    const xAct = new Array(p);
    for (let a = 0; a < p; a++) xAct[a] = xFull[activeCols[a]];
    const paramVar = Math.max(0, dot(xAct, matVecMul(covActive, xAct)));

    let yBase = 0;
    for (let j = 0; j < model.k; j++) {
      const bVal = model.coefficients[j].aliased ? 0 : model.coefficients[j].b;
      yBase += xFull[j] * bVal;
    }

    let yForecast = yBase;
    let forecastVar = mse + paramVar;

    if (mode === "dynamic") {
      const rhoPow = Math.pow(rho1, step);
      yForecast = yBase + rhoPow * lastResid;
      cumRhoSq += Math.pow(rho1, 2 * h);
      forecastVar = Math.max(mse, sigmaU2 * cumRhoSq) + paramVar + xExtraVar;
    }

    const seForecast = Math.sqrt(Math.max(0, forecastVar));
    forecasts.push({
      step,
      period: periodIndex,
      forecast: yForecast,
      se: seForecast,
      lower: yForecast - tCrit * seForecast,
      upper: yForecast + tCrit * seForecast,
      xSource: hasDatasetX ? "Dataset X" : extrapPreds[0].methodLabel,
      xValues: xPredVals
    });
  }

  const inSampleSE = new Array(n);
  for (let i = 0; i < n; i++) {
    const xAct = model.data.XwActive[i];
    const pVar = Math.max(0, dot(xAct, matVecMul(covActive, xAct)));
    inSampleSE[i] = Math.sqrt(Math.max(0, mse + pVar));
  }

  return {
    mode,
    horizon: H,
    xRule,
    effectiveXRule,
    ciLevel,
    rho1,
    usedDatasetXCount: forecasts.filter((f) => f.xSource === "Dataset X").length,
    evaluation: {
      rmse: rmseIn,
      mae: maeIn,
      mape: mapeIn,
      smape: smapeIn,
      theilU1,
      biasProportion: biasProp,
      varianceProportion: varProp,
      covarianceProportion: covProp,
      theilU2
    },
    inSampleSE,
    forecasts
  };
}
