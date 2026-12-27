/**
 * js/modules/regression/binaryGlmDiagnostics.js
 * Shared Binary GLM Diagnostics, Classification, ROC/DeLong AUC & SVG Charts
 *
 * Reusable across:
 *   - Binary Logistic Regression
 *   - Probit & Tobit Regression
 *   - Generalized Linear Models (Binomial family)
 *
 * Implements:
 *   - Tie-Safe SPSS Hosmer-Lemeshow Goodness-of-Fit Test + Contingency Table
 *   - Covariate-Pattern Pearson & Deviance GoF (STATA estat gof parity)
 *   - Classification Table & Extended Metrics (Acc, Sens, Spec, PPV, NPV, F1, MCC, Brier)
 *   - Exact O(n log n) ROC Curve & DeLong (1988) Nonparametric AUC SE, CI & Tie-Corrected p-value
 *   - Casewise Diagnostics (Pearson ZResid, Std. Deviance Resid, Leverage, Cook's Distance)
 *   - 4 Publication-Quality Vector SVG Plots:
 *       1) ROC Curve
 *       2) Sigmoid Predicted Probabilities Plot (p-hat vs linear predictor eta with CI band)
 *       3) Classification Distribution Plot (Observed Groups vs Predicted Probabilities)
 *       4) Standardized Residuals & Cook's Distance Diagnostic Plot
 */

import { normalQuantile } from "../../core/math/distributions.js";
import { getLinkFunction, safeChi2PValue } from "./binaryGlmCore.js";

/* ============================================================================
 * 1. TIE-SAFE HOSMER-LEMESHOW TEST (IBM SPSS Algorithms Parity)
 * ============================================================================ */

export function computeHosmerLemeshow(y, mu, weights, targetGroups = 10) {
  const n = y.length;
  if (n === 0) {
    return { valid: false, chi2: NaN, df: 0, p: NaN, nGroups: 0, table: [] };
  }

  // Sort observations by predicted probability ascending
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => mu[a] - mu[b]);

  // Collapse exact ties in predicted probability so tied cases are never split across groups
  const clusters = [];
  const TIE_EPS = 1e-12;
  let totalW = 0;

  for (let k = 0; k < n; k++) {
    const i = idx[k];
    const p = mu[i];
    const w = weights[i];
    totalW += w;

    if (clusters.length === 0 || Math.abs(p - clusters[clusters.length - 1].p) > TIE_EPS) {
      clusters.push({
        p,
        wSum: w,
        obs1: w * y[i],
        exp1: w * p
      });
    } else {
      const c = clusters[clusters.length - 1];
      c.wSum += w;
      c.obs1 += w * y[i];
      c.exp1 += w * p;
    }
  }

  const Gtarget = Math.min(targetGroups, clusters.length);
  const groups = [];
  let cIdx = 0;
  let cumW = 0;

  for (let g = 0; g < Gtarget && cIdx < clusters.length; g++) {
    const targetCum = ((g + 1) * totalW) / Gtarget;
    const isLast = g === Gtarget - 1;

    let gW = 0;
    let gObs1 = 0;
    let gExp1 = 0;
    let pMin = clusters[cIdx].p;
    let pMax = clusters[cIdx].p;

    while (cIdx < clusters.length) {
      const cl = clusters[cIdx];
      const remClusters = clusters.length - cIdx;
      const remGroupsAfter = Gtarget - 1 - g;

      if (!isLast && gW > 0) {
        // Reserve at least 1 cluster for each remaining group
        if (remClusters <= remGroupsAfter) break;

        // SPSS rule: add next cluster only if it moves cumulative weight closer to targetCum
        const distBefore = Math.abs(cumW - targetCum);
        const distAfter = Math.abs(cumW + cl.wSum - targetCum);
        if (distAfter > distBefore) break;
      }

      gW += cl.wSum;
      gObs1 += cl.obs1;
      gExp1 += cl.exp1;
      pMax = cl.p;
      cumW += cl.wSum;
      cIdx++;
    }

    const gObs0 = gW - gObs1;
    const gExp0 = gW - gExp1;

    groups.push({
      group: groups.length + 1,
      n: gW,
      obs0: gObs0,
      exp0: gExp0,
      obs1: gObs1,
      exp1: gExp1,
      pMin,
      pMax
    });
  }

  let chi2 = 0;
  for (const grp of groups) {
    if (grp.exp1 > 1e-12) {
      chi2 += ((grp.obs1 - grp.exp1) * (grp.obs1 - grp.exp1)) / grp.exp1;
    }
    if (grp.exp0 > 1e-12) {
      chi2 += ((grp.obs0 - grp.exp0) * (grp.obs0 - grp.exp0)) / grp.exp0;
    }
  }

  const nGroups = groups.length;
  const df = nGroups - 2;
  const valid = df > 0;

  return {
    valid,
    chi2: valid ? chi2 : NaN,
    df: Math.max(0, df),
    p: valid ? safeChi2PValue(chi2, df) : NaN,
    nGroups,
    table: groups
  };
}

/* ============================================================================
 * 2. COVARIATE-PATTERN PEARSON & DEVIANCE GoF (STATA `estat gof` Parity)
 * ============================================================================ */

export function computeCovariatePatternGoF(X, y, mu, weights, rank) {
  const n = y.length;
  const pCols = n > 0 && X[0] ? X[0].length : 0;
  const patternMap = new Map();

  for (let i = 0; i < n; i++) {
    const row = X[i];
    let key = "";
    for (let j = 0; j < pCols; j++) {
      const v = row[j];
      const normV = Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(10));
      key += (j > 0 ? "|" : "") + normV;
    }

    let pat = patternMap.get(key);
    if (!pat) {
      pat = { m: 0, ySum: 0, pWeighted: 0 };
      patternMap.set(key, pat);
    }
    const w = weights[i];
    pat.m += w;
    pat.ySum += w * y[i];
    pat.pWeighted += w * mu[i];
  }

  const numPatterns = patternMap.size;
  const df = numPatterns - rank;

  let pearsonChi2 = 0;
  let devianceChi2 = 0;

  for (const pat of patternMap.values()) {
    const m = pat.m;
    if (m <= 0) continue;
    const pHat = Math.min(1 - 1e-15, Math.max(1e-15, pat.pWeighted / m));
    const yj = pat.ySum;
    const exp1 = m * pHat;
    const exp0 = m * (1 - pHat);

    const varJ = m * pHat * (1 - pHat);
    if (varJ > 1e-15) {
      pearsonChi2 += ((yj - exp1) * (yj - exp1)) / varJ;
    }

    if (yj > 1e-12) {
      devianceChi2 += 2 * yj * Math.log(yj / exp1);
    }
    const y0j = m - yj;
    if (y0j > 1e-12) {
      devianceChi2 += 2 * y0j * Math.log(y0j / exp0);
    }
  }

  const valid = df > 0;
  return {
    numPatterns,
    df,
    valid,
    pearsonChi2,
    pearsonP: valid ? safeChi2PValue(pearsonChi2, df) : NaN,
    devianceChi2: Math.max(0, devianceChi2),
    devianceP: valid ? safeChi2PValue(Math.max(0, devianceChi2), df) : NaN
  };
}

/* ============================================================================
 * 3. CLASSIFICATION MATRIX & EXTENDED DISCRIMINATION METRICS
 * ============================================================================ */

export function computeClassificationMetrics(y, mu, weights, cutoff = 0.5) {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  let brierSum = 0;
  let totalW = 0;

  for (let i = 0; i < y.length; i++) {
    const w = weights[i];
    const pred = mu[i] >= cutoff ? 1 : 0;
    if (y[i] === 1 && pred === 1) tp += w;
    else if (y[i] === 0 && pred === 0) tn += w;
    else if (y[i] === 0 && pred === 1) fp += w;
    else fn += w;

    const diff = y[i] - mu[i];
    brierSum += w * diff * diff;
    totalW += w;
  }

  const accuracy = totalW > 0 ? (100 * (tp + tn)) / totalW : NaN;
  const sensitivity = tp + fn > 0 ? (100 * tp) / (tp + fn) : NaN;
  const specificity = tn + fp > 0 ? (100 * tn) / (tn + fp) : NaN;
  const ppv = tp + fp > 0 ? (100 * tp) / (tp + fp) : NaN;
  const npv = tn + fn > 0 ? (100 * tn) / (tn + fn) : NaN;
  const f1 = 2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : NaN;
  const mccDen = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  const mcc = mccDen > 0 ? (tp * tn - fp * fn) / mccDen : NaN;
  const brier = totalW > 0 ? brierSum / totalW : NaN;

  return {
    cutoff,
    tp,
    tn,
    fp,
    fn,
    totalW,
    accuracy,
    sensitivity,
    specificity,
    ppv,
    npv,
    f1,
    mcc,
    brier
  };
}

/* ============================================================================
 * 4. EXACT O(n log n) ROC CURVE & DELONG (1988) NONPARAMETRIC AUC SE / CI / p
 * ============================================================================ */

export function computeRocAndDeLongAuc(y, mu, weights, ciLevel = 95) {
  const pos = [];
  const neg = [];
  let W1 = 0;
  let W0 = 0;

  for (let i = 0; i < y.length; i++) {
    const item = { p: mu[i], w: weights[i] };
    if (y[i] === 1) {
      pos.push(item);
      W1 += item.w;
    } else {
      neg.push(item);
      W0 += item.w;
    }
  }

  if (W1 <= 0 || W0 <= 0) {
    return {
      valid: false,
      auc: NaN,
      seDeLong: NaN,
      ciLower: NaN,
      ciUpper: NaN,
      zNull: NaN,
      pNull: NaN,
      points: [{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }]
    };
  }

  pos.sort((a, b) => a.p - b.p);
  neg.sort((a, b) => a.p - b.p);

  const posPrefW = new Float64Array(pos.length + 1);
  for (let i = 0; i < pos.length; i++) posPrefW[i + 1] = posPrefW[i] + pos[i].w;
  const negPrefW = new Float64Array(neg.length + 1);
  for (let j = 0; j < neg.length; j++) negPrefW[j + 1] = negPrefW[j] + neg[j].w;

  const EPS = 1e-12;
  const v10 = new Float64Array(pos.length);
  let jLess = 0;
  let jLeq = 0;
  let aucSum = 0;

  for (let i = 0; i < pos.length; i++) {
    const pi = pos[i].p;
    while (jLess < neg.length && neg[jLess].p < pi - EPS) jLess++;
    while (jLeq < neg.length && neg[jLeq].p <= pi + EPS) jLeq++;
    const wLess = negPrefW[jLess];
    const wEq = negPrefW[jLeq] - wLess;
    v10[i] = (wLess + 0.5 * wEq) / W0;
    aucSum += pos[i].w * v10[i];
  }

  const v01 = new Float64Array(neg.length);
  let iLess = 0;
  let iLeq = 0;
  for (let j = 0; j < neg.length; j++) {
    const pj = neg[j].p;
    while (iLess < pos.length && pos[iLess].p < pj - EPS) iLess++;
    while (iLeq < pos.length && pos[iLeq].p <= pj + EPS) iLeq++;
    const wGreater = W1 - posPrefW[iLeq];
    const wEq = posPrefW[iLeq] - posPrefW[iLess];
    v01[j] = (wGreater + 0.5 * wEq) / W1;
  }

  const auc = aucSum / W1;

  // DeLong (1988) structural variance components
  let s10 = 0;
  for (let i = 0; i < pos.length; i++) {
    const d = v10[i] - auc;
    s10 += pos[i].w * d * d;
  }
  s10 = W1 > 1 ? s10 / (W1 - 1) : 0;

  let s01 = 0;
  for (let j = 0; j < neg.length; j++) {
    const d = v01[j] - auc;
    s01 += neg[j].w * d * d;
  }
  s01 = W0 > 1 ? s01 / (W0 - 1) : 0;

  const seDeLong = Math.sqrt(Math.max(0, s10 / W1 + s01 / W0));
  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  const ciLower = Math.max(0, auc - zCrit * seDeLong);
  const ciUpper = Math.min(1, auc + zCrit * seDeLong);

  // Exact tie-corrected Mann-Whitney null variance under H0: AUC = 0.5 (SPSS parity)
  const combined = [];
  for (let i = 0; i < y.length; i++) combined.push({ p: mu[i], y: y[i], w: weights[i] });
  combined.sort((a, b) => b.p - a.p);

  const N = W1 + W0;
  let tieCorrection = 0;
  const points = [{ fpr: 0, tpr: 0 }];
  let cumTP = 0;
  let cumFP = 0;

  let idx = 0;
  while (idx < combined.length) {
    const pCur = combined[idx].p;
    let tW = 0;
    while (idx < combined.length && Math.abs(combined[idx].p - pCur) <= EPS) {
      const item = combined[idx];
      tW += item.w;
      if (item.y === 1) cumTP += item.w;
      else cumFP += item.w;
      idx++;
    }
    if (tW > 1) tieCorrection += tW * tW * tW - tW;
    points.push({ fpr: cumFP / W0, tpr: cumTP / W1 });
  }

  let seNull = NaN;
  if (N > 1) {
    const varNull = ((N + 1) - tieCorrection / (N * (N - 1))) / (12 * W1 * W0);
    seNull = Math.sqrt(Math.max(0, varNull));
  }
  const zNull = seNull > 1e-15 ? (auc - 0.5) / seNull : NaN;
  const pNull = Number.isFinite(zNull) ? safeChi2PValue(zNull * zNull, 1) : NaN;

  // Downsample ROC polyline if very large while keeping corners & endpoints
  let plotPoints = points;
  if (points.length > 400) {
    plotPoints = [points[0]];
    const stride = (points.length - 1) / 398;
    for (let k = 1; k < 399; k++) {
      plotPoints.push(points[Math.round(k * stride)]);
    }
    plotPoints.push(points[points.length - 1]);
  }

  return {
    valid: true,
    auc,
    seDeLong,
    ciLower,
    ciUpper,
    zNull,
    pNull,
    points: plotPoints
  };
}

/* ============================================================================
 * 5. CASEWISE DIAGNOSTICS (Pearson ZResid, Std. Deviance, Leverage, Cook's D)
 * ============================================================================ */

export function computeCasewiseDiagnostics({
  y,
  mu,
  leverage,
  usedIndices,
  cutoff = 0.5,
  rank = 1,
  threshold = 2.0
}) {
  const n = y.length;
  const allCases = new Array(n);
  const outliers = [];
  const pRank = Math.max(1, rank);

  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - 1e-15, Math.max(1e-15, mu[i]));
    const h = Math.min(0.999999, Math.max(0, leverage[i] || 0));
    const oneMinusH = Math.max(1e-12, 1 - h);

    // Raw Pearson residual (SPSS ZResid)
    const pearsonResid = (y[i] - p) / Math.sqrt(p * (1 - p));
    const stdPearsonResid = pearsonResid / Math.sqrt(oneMinusH);

    // Deviance residual & Standardized Deviance residual (SPSS SResid / R rstandard)
    const devSq = y[i] === 1 ? -2 * Math.log(p) : -2 * Math.log(1 - p);
    const devResid = (y[i] >= p ? 1 : -1) * Math.sqrt(Math.max(0, devSq));
    const stdDevResid = devResid / Math.sqrt(oneMinusH);

    // GLM Cook's Distance (R / JASP parity): r_P^2 * h / (rank * (1 - h)^2)
    const cooksD = (pearsonResid * pearsonResid * h) / (pRank * oneMinusH * oneMinusH);
    const predGroup = p >= cutoff ? 1 : 0;

    const rec = {
      caseNumber: usedIndices[i] + 1,
      obsY: y[i],
      predProb: p,
      predGroup,
      pearsonResid,
      stdPearsonResid,
      devResid,
      stdDevResid,
      leverage: h,
      cooksD
    };
    allCases[i] = rec;

    if (Math.abs(stdDevResid) > threshold) {
      outliers.push(rec);
    }
  }

  return {
    allCases,
    outliers,
    threshold
  };
}

/* ============================================================================
 * 6. SVG PLOT GENERATORS (Publication Quality, Self-Contained Vector SVG)
 * ============================================================================ */

function escSvg(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * 6.1 ROC Curve SVG
 */
export function buildRocCurveSVG(rocResult, eventLabel = "1", ciLevel = 95) {
  const W = 560, H = 400;
  const padL = 62, padR = 26, padT = 34, padB = 54;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const toX = (fpr) => padL + fpr * pw;
  const toY = (tpr) => padT + (1 - tpr) * ph;

  const pts = rocResult.points || [{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }];
  const linePts = pts.map((pt) => `${toX(pt.fpr).toFixed(2)},${toY(pt.tpr).toFixed(2)}`).join(" ");
  const areaPts = `${toX(0).toFixed(2)},${toY(0).toFixed(2)} ${linePts} ${toX(1).toFixed(2)},${toY(0).toFixed(2)}`;

  let grid = "";
  for (let i = 0; i <= 5; i++) {
    const val = i * 0.2;
    const gx = toX(val);
    const gy = toY(val);
    grid += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    grid += `<line x1="${gx.toFixed(1)}" y1="${padT}" x2="${gx.toFixed(1)}" y2="${H - padB}" stroke="#e2e8f0" stroke-width="1"/>`;
    grid += `<text x="${padL - 8}" y="${(gy + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#475569">${val.toFixed(1)}</text>`;
    grid += `<text x="${gx.toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" font-size="11" fill="#475569">${val.toFixed(1)}</text>`;
  }

  const aucTxt = Number.isFinite(rocResult.auc) ? rocResult.auc.toFixed(3) : "—";
  const ciTxt = (Number.isFinite(rocResult.ciLower) && Number.isFinite(rocResult.ciUpper))
    ? `${ciLevel}% CI [${rocResult.ciLower.toFixed(3)}, ${rocResult.ciUpper.toFixed(3)}]`
    : "";

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family: 'Segoe UI', Arial, sans-serif; background:#ffffff;">`,
    `<text x="${(padL + pw / 2).toFixed(1)}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">ROC Curve (Target: ${escSvg(eventLabel)})</text>`,
    grid,
    `<polygon points="${areaPts}" fill="#2563eb" fill-opacity="0.12"/>`,
    `<line x1="${toX(0)}" y1="${toY(0)}" x2="${toX(1)}" y2="${toY(1)}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,4"/>`,
    `<polyline points="${linePts}" fill="none" stroke="#1d4ed8" stroke-width="2.5" stroke-linejoin="round"/>`,
    `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" stroke-width="1.4"/>`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" stroke-width="1.4"/>`,
    `<text x="${(padL + pw / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">1 − Specificity (False Positive Rate)</text>`,
    `<text x="18" y="${(padT + ph / 2).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b" transform="rotate(-90 18 ${(padT + ph / 2).toFixed(1)})">Sensitivity (True Positive Rate)</text>`,
    `<rect x="${W - padR - 196}" y="${H - padB - 62}" width="186" height="50" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>`,
    `<text x="${W - padR - 186}" y="${H - padB - 41}" font-size="12" font-weight="700" fill="#1e3a8a">AUC = ${aucTxt}</text>`,
    `<text x="${W - padR - 186}" y="${H - padB - 23}" font-size="10.5" fill="#475569">${escSvg(ciTxt)}</text>`,
    `</svg>`
  ].join("");
}

/**
 * 6.2 Predicted Probabilities S-Curve SVG (p-hat vs Linear Predictor eta with Exact CI Band)
 */
export function buildSigmoidCurveSVG({
  X,
  y,
  fit,
  covMatrix,
  link = "logit",
  ciLevel = 95,
  cutoff = 0.5,
  eventLabel = "1",
  nonEventLabel = "0"
}) {
  const linkFn = getLinkFunction(link);
  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  const n = y.length;
  const p = fit.beta.length;

  // Compute pointwise SE(eta_i) = sqrt(x_i^T * V * x_i)
  const items = new Array(n);
  let etaMin = Infinity;
  let etaMax = -Infinity;

  for (let i = 0; i < n; i++) {
    const etaI = fit.eta[i];
    if (etaI < etaMin) etaMin = etaI;
    if (etaI > etaMax) etaMax = etaI;

    const xi = X[i];
    let varEta = 0;
    for (let a = 0; a < p; a++) {
      if (fit.aliased[a]) continue;
      let s = 0;
      for (let b = 0; b < p; b++) {
        if (!fit.aliased[b]) s += covMatrix[a][b] * xi[b];
      }
      varEta += xi[a] * s;
    }
    const seEta = Math.sqrt(Math.max(0, varEta));
    items[i] = {
      eta: etaI,
      y: y[i],
      pHat: fit.mu[i],
      pLow: linkFn.invLink(etaI - zCrit * seEta),
      pUp: linkFn.invLink(etaI + zCrit * seEta)
    };
  }

  items.sort((a, b) => a.eta - b.eta);

  if (!Number.isFinite(etaMin) || !Number.isFinite(etaMax) || etaMax - etaMin < 1e-6) {
    etaMin = -4;
    etaMax = 4;
  } else {
    const padEta = (etaMax - etaMin) * 0.08;
    etaMin -= padEta;
    etaMax += padEta;
  }

  const W = 620, H = 360;
  const padL = 58, padR = 24, padT = 34, padB = 54;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const toX = (eta) => padL + ((eta - etaMin) / (etaMax - etaMin)) * pw;
  const toY = (prob) => padT + (1 - prob) * ph;

  // Gridlines
  let grid = "";
  for (let i = 0; i <= 5; i++) {
    const pv = i * 0.2;
    const gy = toY(pv);
    grid += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    grid += `<text x="${padL - 8}" y="${(gy + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#475569">${pv.toFixed(1)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const ev = etaMin + (i / 4) * (etaMax - etaMin);
    const gx = toX(ev);
    grid += `<line x1="${gx.toFixed(1)}" y1="${padT}" x2="${gx.toFixed(1)}" y2="${H - padB}" stroke="#f1f5f9" stroke-width="1"/>`;
    grid += `<text x="${gx.toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" font-size="11" fill="#475569">${ev.toFixed(1)}</text>`;
  }

  // Pointwise CI band polygon (downsample gently if n > 250)
  const stride = Math.max(1, Math.floor(n / 200));
  const bandItems = [];
  for (let i = 0; i < n; i += stride) bandItems.push(items[i]);
  if (bandItems[bandItems.length - 1] !== items[n - 1]) bandItems.push(items[n - 1]);

  let ciPoly = "";
  for (let i = 0; i < bandItems.length; i++) {
    ciPoly += `${toX(bandItems[i].eta).toFixed(1)},${toY(bandItems[i].pUp).toFixed(1)} `;
  }
  for (let i = bandItems.length - 1; i >= 0; i--) {
    ciPoly += `${toX(bandItems[i].eta).toFixed(1)},${toY(bandItems[i].pLow).toFixed(1)} `;
  }

  // Smooth theoretical sigmoid curve over [etaMin, etaMax]
  const curvePts = [];
  const nGrid = 120;
  for (let k = 0; k <= nGrid; k++) {
    const e = etaMin + (k / nGrid) * (etaMax - etaMin);
    curvePts.push(`${toX(e).toFixed(1)},${toY(linkFn.invLink(e)).toFixed(1)}`);
  }

  // Observed points (capped at 600 points for crisp rendering)
  const ptStride = Math.max(1, Math.ceil(n / 600));
  let dots = "";
  for (let i = 0; i < n; i += ptStride) {
    const it = items[i];
    const cx = toX(it.eta).toFixed(1);
    // Slight vertical offset inside [0,1] bounds so dots stay clean on axis
    const cy = toY(it.y === 1 ? 0.985 : 0.015).toFixed(1);
    const fill = it.y === 1 ? "#059669" : "#dc2626";
    dots += `<circle cx="${cx}" cy="${cy}" r="2.7" fill="${fill}" fill-opacity="0.65"/>`;
  }

  const cutY = toY(cutoff).toFixed(1);

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family: 'Segoe UI', Arial, sans-serif; background:#ffffff;">`,
    `<text x="${(padL + pw / 2).toFixed(1)}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">Predicted Probability S-Curve (${ciLevel}% Pointwise CI)</text>`,
    grid,
    `<polygon points="${ciPoly.trim()}" fill="#94a3b8" fill-opacity="0.28"/>`,
    `<line x1="${padL}" y1="${cutY}" x2="${W - padR}" y2="${cutY}" stroke="#f59e0b" stroke-width="1.3" stroke-dasharray="5,4"/>`,
    `<text x="${W - padR - 4}" y="${(Number(cutY) - 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#b45309">Cutoff = ${cutoff.toFixed(2)}</text>`,
    `<polyline points="${curvePts.join(" ")}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>`,
    dots,
    `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" stroke-width="1.4"/>`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" stroke-width="1.4"/>`,
    `<text x="${(padL + pw / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">Linear Predictor (η = Xβ)</text>`,
    `<text x="16" y="${(padT + ph / 2).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${(padT + ph / 2).toFixed(1)})">Predicted Probability P(Y = ${escSvg(eventLabel)})</text>`,
    `<rect x="${padL + 10}" y="${padT + 8}" width="178" height="66" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>`,
    `<line x1="${padL + 18}" y1="${padT + 23}" x2="${padL + 38}" y2="${padT + 23}" stroke="#1d4ed8" stroke-width="2.4"/>`,
    `<text x="${padL + 44}" y="${padT + 27}" font-size="10.5" fill="#1e293b">Fitted Sigmoid &amp; ${ciLevel}% CI</text>`,
    `<circle cx="${padL + 28}" cy="${padT + 42}" r="3.2" fill="#059669"/>`,
    `<text x="${padL + 44}" y="${padT + 46}" font-size="10.5" fill="#1e293b">Observed: ${escSvg(eventLabel)}</text>`,
    `<circle cx="${padL + 28}" cy="${padT + 60}" r="3.2" fill="#dc2626"/>`,
    `<text x="${padL + 44}" y="${padT + 64}" font-size="10.5" fill="#1e293b">Observed: ${escSvg(nonEventLabel)}</text>`,
    `</svg>`
  ].join("");
}

/**
 * 6.3 Classification Distribution Plot SVG (SPSS Observed Groups & Predicted Probabilities)
 */
export function buildClassificationPlotSVG({
  y,
  mu,
  weights,
  cutoff = 0.5,
  eventLabel = "1",
  nonEventLabel = "0"
}) {
  const nBins = 20;
  const bin0 = new Array(nBins).fill(0);
  const bin1 = new Array(nBins).fill(0);

  for (let i = 0; i < y.length; i++) {
    const b = Math.min(nBins - 1, Math.max(0, Math.floor(mu[i] * nBins)));
    if (y[i] === 1) bin1[b] += weights[i];
    else bin0[b] += weights[i];
  }

  let maxCount = 1;
  for (let b = 0; b < nBins; b++) {
    maxCount = Math.max(maxCount, bin0[b] + bin1[b]);
  }
  const yMax = Math.ceil(maxCount * 1.15);

  const W = 620, H = 340;
  const padL = 56, padR = 24, padT = 36, padB = 54;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const barW = pw / nBins;

  const toX = (p) => padL + p * pw;
  const toY = (cnt) => padT + (1 - cnt / yMax) * ph;

  let grid = "";
  const yTicks = 5;
  for (let i = 0; i <= yTicks; i++) {
    const v = (i / yTicks) * yMax;
    const gy = toY(v);
    grid += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    grid += `<text x="${padL - 8}" y="${(gy + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${Math.round(v)}</text>`;
  }
  for (let i = 0; i <= 5; i++) {
    const pv = i * 0.2;
    const gx = toX(pv);
    grid += `<text x="${gx.toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" font-size="11" fill="#475569">${pv.toFixed(1)}</text>`;
  }

  let bars = "";
  for (let b = 0; b < nBins; b++) {
    const x = padL + b * barW + 2;
    const w = Math.max(2, barW - 4);
    const h0 = (bin0[b] / yMax) * ph;
    const h1 = (bin1[b] / yMax) * ph;
    const y0Top = padT + ph - h0;
    const y1Top = y0Top - h1;

    if (bin0[b] > 0) {
      bars += `<rect x="${x.toFixed(1)}" y="${y0Top.toFixed(1)}" width="${w.toFixed(1)}" height="${h0.toFixed(1)}" fill="#ef4444" fill-opacity="0.78" stroke="#ffffff" stroke-width="0.6"/>`;
    }
    if (bin1[b] > 0) {
      bars += `<rect x="${x.toFixed(1)}" y="${y1Top.toFixed(1)}" width="${w.toFixed(1)}" height="${h1.toFixed(1)}" fill="#10b981" fill-opacity="0.82" stroke="#ffffff" stroke-width="0.6"/>`;
    }
  }

  const cutX = toX(cutoff).toFixed(1);

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family: 'Segoe UI', Arial, sans-serif; background:#ffffff;">`,
    `<text x="${(padL + pw / 2).toFixed(1)}" y="20" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">Observed Groups &amp; Predicted Probabilities</text>`,
    grid,
    bars,
    `<line x1="${cutX}" y1="${padT}" x2="${cutX}" y2="${H - padB}" stroke="#1e3a8a" stroke-width="1.8" stroke-dasharray="5,3"/>`,
    `<text x="${(Number(cutX) + 5).toFixed(1)}" y="${padT + 14}" font-size="10.5" font-weight="600" fill="#1e3a8a">Cutoff = ${cutoff.toFixed(2)}</text>`,
    `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" stroke-width="1.4"/>`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" stroke-width="1.4"/>`,
    `<text x="${(padL + pw / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">Predicted Probability P(Y = ${escSvg(eventLabel)})</text>`,
    `<text x="16" y="${(padT + ph / 2).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${(padT + ph / 2).toFixed(1)})">Frequency</text>`,
    `<rect x="${W - padR - 165}" y="${padT + 6}" width="158" height="48" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>`,
    `<rect x="${W - padR - 155}" y="${padT + 16}" width="12" height="10" fill="#10b981" fill-opacity="0.82"/>`,
    `<text x="${W - padR - 137}" y="${padT + 25}" font-size="10.5" fill="#1e293b">Obs: ${escSvg(eventLabel)}</text>`,
    `<rect x="${W - padR - 155}" y="${padT + 34}" width="12" height="10" fill="#ef4444" fill-opacity="0.78"/>`,
    `<text x="${W - padR - 137}" y="${padT + 43}" font-size="10.5" fill="#1e293b">Obs: ${escSvg(nonEventLabel)}</text>`,
    `</svg>`
  ].join("");
}

/**
 * 6.4 Residuals & Cook's Distance Dual-Panel Diagnostic SVG
 */
export function buildInfluenceDiagnosticsSVG(allCases, threshold = 2.0) {
  const n = allCases.length;
  const W = 680, H = 300;
  const padT = 36, padB = 48, padL = 52, padR = 20, gap = 58;
  const panelW = (W - padL - padR - gap) / 2;
  const panelH = H - padT - padB;

  const stride = Math.max(1, Math.ceil(n / 400));

  // Panel 1: Standardized Deviance Residuals vs Case Index
  let maxAbsR = Math.max(threshold + 0.5, 2.5);
  for (let i = 0; i < n; i++) {
    const a = Math.abs(allCases[i].stdDevResid);
    if (Number.isFinite(a) && a > maxAbsR) maxAbsR = a;
  }
  maxAbsR = Math.ceil(maxAbsR * 1.1 * 2) / 2;

  const p1X = (idx) => padL + (n > 1 ? (idx / (n - 1)) * panelW : panelW / 2);
  const p1Y = (val) => padT + ((maxAbsR - val) / (2 * maxAbsR)) * panelH;

  let p1Svg = `<text x="${(padL + panelW / 2).toFixed(1)}" y="20" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Std. Deviance Residuals vs. Case</text>`;
  for (const tv of [-maxAbsR, -threshold, 0, threshold, maxAbsR]) {
    const gy = p1Y(tv);
    const isThresh = Math.abs(Math.abs(tv) - threshold) < 1e-6;
    const stroke = tv === 0 ? "#64748b" : isThresh ? "#dc2626" : "#e2e8f0";
    const dash = isThresh ? ' stroke-dasharray="4,3"' : "";
    p1Svg += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${(padL + panelW).toFixed(1)}" y2="${gy.toFixed(1)}" stroke="${stroke}" stroke-width="1"${dash}/>`;
    p1Svg += `<text x="${padL - 6}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${tv.toFixed(1)}</text>`;
  }

  for (let i = 0; i < n; i += stride) {
    const rec = allCases[i];
    const cx = p1X(i).toFixed(1);
    const cy = p1Y(Math.max(-maxAbsR, Math.min(maxAbsR, rec.stdDevResid))).toFixed(1);
    const isOut = Math.abs(rec.stdDevResid) > threshold;
    p1Svg += `<circle cx="${cx}" cy="${cy}" r="${isOut ? 3.2 : 2.2}" fill="${isOut ? "#dc2626" : "#2563eb"}" fill-opacity="${isOut ? 0.9 : 0.65}"/>`;
  }
  p1Svg += `<line x1="${padL}" y1="${padT + panelH}" x2="${(padL + panelW).toFixed(1)}" y2="${padT + panelH}" stroke="#334155" stroke-width="1.3"/>`;
  p1Svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + panelH}" stroke="#334155" stroke-width="1.3"/>`;
  p1Svg += `<text x="${(padL + panelW / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Observation Index</text>`;

  // Panel 2: Cook's Distance vs Case Index
  const p2Left = padL + panelW + gap;
  const cookRef = n > 0 ? 4 / n : 0.1;
  let maxCook = Math.max(cookRef * 1.5, 0.05);
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(allCases[i].cooksD) && allCases[i].cooksD > maxCook) {
      maxCook = allCases[i].cooksD;
    }
  }
  maxCook *= 1.12;

  const p2X = (idx) => p2Left + (n > 1 ? (idx / (n - 1)) * panelW : panelW / 2);
  const p2Y = (val) => padT + (1 - val / maxCook) * panelH;

  let p2Svg = `<text x="${(p2Left + panelW / 2).toFixed(1)}" y="20" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Cook's Distance (Ref: 4/n = ${cookRef.toFixed(3)})</text>`;
  for (let i = 0; i <= 4; i++) {
    const v = (i / 4) * maxCook;
    const gy = p2Y(v);
    p2Svg += `<line x1="${p2Left.toFixed(1)}" y1="${gy.toFixed(1)}" x2="${(p2Left + panelW).toFixed(1)}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    p2Svg += `<text x="${(p2Left - 6).toFixed(1)}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${v.toFixed(2)}</text>`;
  }

  const refY = p2Y(cookRef).toFixed(1);
  p2Svg += `<line x1="${p2Left.toFixed(1)}" y1="${refY}" x2="${(p2Left + panelW).toFixed(1)}" y2="${refY}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4,3"/>`;

  for (let i = 0; i < n; i += stride) {
    const rec = allCases[i];
    const x = p2X(i).toFixed(1);
    const yTop = p2Y(Math.min(maxCook, Math.max(0, rec.cooksD))).toFixed(1);
    const isInf = rec.cooksD > cookRef;
    p2Svg += `<line x1="${x}" y1="${(padT + panelH).toFixed(1)}" x2="${x}" y2="${yTop}" stroke="${isInf ? "#dc2626" : "#0284c7"}" stroke-width="${isInf ? 1.6 : 1.1}"/>`;
    if (isInf) {
      p2Svg += `<circle cx="${x}" cy="${yTop}" r="2.6" fill="#dc2626"/>`;
    }
  }
  p2Svg += `<line x1="${p2Left.toFixed(1)}" y1="${padT + panelH}" x2="${(p2Left + panelW).toFixed(1)}" y2="${padT + panelH}" stroke="#334155" stroke-width="1.3"/>`;
  p2Svg += `<line x1="${p2Left.toFixed(1)}" y1="${padT}" x2="${p2Left.toFixed(1)}" y2="${padT + panelH}" stroke="#334155" stroke-width="1.3"/>`;
  p2Svg += `<text x="${(p2Left + panelW / 2).toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Observation Index</text>`;

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family: 'Segoe UI', Arial, sans-serif; background:#ffffff;">`,
    p1Svg,
    p2Svg,
    `</svg>`
  ].join("");
}
