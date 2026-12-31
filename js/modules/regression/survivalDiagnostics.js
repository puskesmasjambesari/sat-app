/**
 * js/modules/regression/survivalDiagnostics.js
 * Survival Analysis Diagnostics & Publication-Quality SVG Plot Generators for SAT.
 *
 * Diagnostics:
 *   - Grambsch-Therneau (1994) Exact Scaled Schoenfeld PH Test (R cox.zph v3 / STATA estat phtest)
 *   - Harrell's Concordance Index (C-Index) + Infinitesimal Jackknife SE + Somers' Dxy
 *   - Cox Model Fit Criteria (AIC, AICc, BIC, Cox-Snell, Nagelkerke, O'Quigley-Xu-Stare R²)
 *   - Casewise Residuals (Cox-Snell, Martingale, Deviance, DFBETA)
 *
 * SVG Plots (8 clean vector generators):
 *   1. Kaplan-Meier (Survival, 1-Survival, CumHazard, Log-Minus-Log + Censored '+' + CI + Risk Table)
 *   2. Actuarial Life Tables (Survival, Hazard, Density)
 *   3. Cox Adjusted Survival / Cumulative Hazard
 *   4. Hazard Ratio / Time Ratio Forest Plot (Log Scale)
 *   5. Scaled Schoenfeld Residuals + LOWESS Smooth & 95% Band
 *   6. Cox-Snell Residuals Overall Goodness-of-Fit Plot (Nelson-Aalen vs 45° Line)
 *   7. Martingale / Deviance Residual Diagnostic Plot
 *   8. Parametric vs. Kaplan-Meier Overlay & Parametric Hazard Plot
 */

import {
  zeros,
  transpose,
  matMul,
  matVecMul,
  subMat,
  dot
} from "../../core/math/linalg.js";

import {
  normalQuantile,
  chiSquarePValue
} from "../../core/math/distributions.js";

import {
  safeInvertSymmetric,
  quadFormInverse,
  computeSingleGroupKM
} from "./survivalCore.js";

/* ============================================================================
 * 1. HARRELL'S CONCORDANCE INDEX (C-INDEX) + INFINITESIMAL JACKKNIFE SE
 * ========================================================================== */

/**
 * Compute Harrell's C-Index, Somers' Dxy, and Infinitesimal Jackknife SE
 * (parity with R survival::concordance). Stratified if strataIndices supplied.
 */
export function computeHarrellCIndex(times, events, weights, riskScores, strataIndices = null) {
  const n = times.length;
  const cObs = new Float64Array(n);
  const dObs = new Float64Array(n);
  const tObs = new Float64Array(n);
  const mObs = new Float64Array(n);

  let concordant = 0;
  let discordant = 0;
  let tiedRisk = 0;
  const eps = 1e-12;

  for (let i = 0; i < n; i++) {
    if (events[i] !== 1) continue;
    const ti = times[i];
    const ri = riskScores[i];
    const wi = weights[i];
    const si = strataIndices ? strataIndices[i] : 0;

    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      if (strataIndices && strataIndices[j] !== si) continue;

      const tj = times[j];
      const ej = events[j];
      // Comparable pair: i fails strictly before j, OR same time with j censored
      const isComparable = tj > ti || (tj === ti && ej === 0);
      if (!isComparable) continue;

      const wPair = wi * weights[j];
      const diff = ri - riskScores[j];

      mObs[i] += wPair;
      mObs[j] += wPair;

      if (diff > eps) {
        concordant += wPair;
        cObs[i] += wPair;
        cObs[j] += wPair;
      } else if (diff < -eps) {
        discordant += wPair;
        dObs[i] += wPair;
        dObs[j] += wPair;
      } else {
        tiedRisk += wPair;
        tObs[i] += wPair;
        tObs[j] += wPair;
      }
    }
  }

  const totalComparable = concordant + discordant + tiedRisk;
  if (totalComparable <= 0) {
    return {
      cIndex: NaN,
      se: NaN,
      somersD: NaN,
      concordant: 0,
      discordant: 0,
      tiedRisk: 0,
      totalComparable: 0
    };
  }

  const cIndex = (concordant + 0.5 * tiedRisk) / totalComparable;
  const somersD = 2 * cIndex - 1;

  // Infinitesimal jackknife variance
  let sumPsiSq = 0;
  for (let i = 0; i < n; i++) {
    if (mObs[i] <= 0) continue;
    const psi = ((cObs[i] + 0.5 * tObs[i]) - cIndex * mObs[i]) / totalComparable;
    sumPsiSq += psi * psi;
  }
  const se = Math.sqrt(Math.max(0, sumPsiSq));

  return {
    cIndex,
    se,
    somersD,
    concordant,
    discordant,
    tiedRisk,
    totalComparable
  };
}

/* ============================================================================
 * 2. COX MODEL FIT METRICS (AIC, AICc, BIC, PSEUDO R², C-INDEX)
 * ========================================================================== */

export function computeCoxFitMetrics(dataset, fit) {
  const p = fit.p;
  const nEff = dataset.nWeighted || dataset.n;
  const dEff = dataset.nEvents || dataset.nEventsUnweighted;

  const aic = -2 * fit.logLik + 2 * p;
  const aicc = dEff - p - 1 > 0 ? aic + (2 * p * (p + 1)) / (dEff - p - 1) : NaN;
  const bicEvents = -2 * fit.logLik + p * Math.log(Math.max(dEff, 1)); // Volinsky-Raftery (2000) / R & STATA default
  const bicN = -2 * fit.logLik + p * Math.log(Math.max(nEff, 1));

  const lr = Math.max(0, 2 * (fit.logLik - fit.logLikNull));
  const coxSnellR2 = nEff > 0 ? 1 - Math.exp(-lr / nEff) : NaN;
  const maxR2 = nEff > 0 ? 1 - Math.exp((2 * fit.logLikNull) / nEff) : NaN;
  const nagelkerkeR2 = maxR2 > 1e-12 ? coxSnellR2 / maxR2 : NaN;
  const oxsR2 = dEff > 0 ? 1 - Math.exp(-lr / dEff) : NaN; // O'Quigley, Xu & Stare (2005)

  const concordance = fit.linearPredictors
    ? computeHarrellCIndex(
        dataset.times,
        dataset.events,
        dataset.weights,
        fit.linearPredictors,
        dataset.strataVar ? dataset.strataIndices : null
      )
    : null;

  return {
    logLikNull: fit.logLikNull,
    logLikFull: fit.logLik,
    neg2LLNull: -2 * fit.logLikNull,
    neg2LLFull: -2 * fit.logLik,
    aic,
    aicc,
    bicEvents,
    bicN,
    coxSnellR2,
    nagelkerkeR2,
    oxsR2,
    concordance
  };
}

/* ============================================================================
 * 3. GRAMBSCH-THERNEAU SCALED SCHOENFELD PH TEST (R cox.zph v3 PARITY)
 * ========================================================================== */

/**
 * Exact Grambsch-Therneau (1994) / R survival::cox.zph (v3+) Proportional Hazards Test.
 * Uses exact per-event-time variance matrices V_k and Schur complement A = I_gg - I_gb I_bb^{-1} I_gb^T.
 * Supports time transforms: "km" (default R), "rank", "identity", "log".
 */
export function computeSchoenfeldPhTest(dataset, fit, options = {}) {
  const { transform = "km" } = options;
  const p = fit.p;
  if (p === 0) {
    return { valid: false, message: "No predictors in model." };
  }

  // Check for time-dependent covariates
  const activeCols = fit.colIndices;
  const Xsub = dataset.X.map(row => activeCols.map(j => row[j]));
  const beta = fit.beta;
  const { n, times, startTimes, hasLeftTruncation, events, weights, offsets, strataIndices, strataLevels } = dataset;

  // Compute pooled KM for transform === "km"
  let kmLookup = null;
  if (transform === "km") {
    const km = computeSingleGroupKM(times, events, weights);
    kmLookup = new Map();
    for (const pt of km.timePoints) {
      kmLookup.set(pt.time, 1 - pt.surv);
    }
  }

  // Collect event records across all strata
  const eventRecords = []; // { time, weight, sRes (vec p), V (mat p x p) }
  const numStrata = strataLevels.length;
  const strataBuckets = Array.from({ length: numStrata }, () => []);
  for (let i = 0; i < n; i++) strataBuckets[strataIndices[i]].push(i);

  for (let s = 0; s < numStrata; s++) {
    const idxAll = strataBuckets[s];
    if (idxAll.length === 0) continue;

    const eventTimeSet = new Set();
    for (const i of idxAll) if (events[i] === 1) eventTimeSet.add(times[i]);
    const evTimes = Array.from(eventTimeSet).sort((a, b) => a - b);

    for (const tk of evTimes) {
      const riskSet = [];
      const tiedEvents = [];
      let maxEta = -Infinity;
      const etaMap = new Map();

      for (const i of idxAll) {
        const inRisk = hasLeftTruncation ? (startTimes[i] < tk && times[i] >= tk) : (times[i] >= tk);
        if (inRisk) {
          riskSet.push(i);
          let e = offsets[i];
          const xi = Xsub[i];
          for (let j = 0; j < p; j++) e += xi[j] * beta[j];
          etaMap.set(i, e);
          if (e > maxEta) maxEta = e;
          if (events[i] === 1 && times[i] === tk) tiedEvents.push(i);
        }
      }
      if (tiedEvents.length === 0 || riskSet.length === 0) continue;

      let S0 = 0;
      const S1 = new Float64Array(p);
      const S2 = new Float64Array(p * p);
      for (const i of riskSet) {
        const wExp = weights[i] * Math.exp(Math.min(700, Math.max(-700, etaMap.get(i) - maxEta)));
        const xi = Xsub[i];
        S0 += wExp;
        for (let a = 0; a < p; a++) {
          const wxa = wExp * xi[a];
          S1[a] += wxa;
          const off = a * p;
          for (let b = a; b < p; b++) S2[off + b] += wxa * xi[b];
        }
      }

      let D0 = 0;
      let W_D = 0;
      const D1 = new Float64Array(p);
      const D2 = new Float64Array(p * p);
      for (const i of tiedEvents) {
        const wi = weights[i];
        const wExp = wi * Math.exp(Math.min(700, Math.max(-700, etaMap.get(i) - maxEta)));
        const xi = Xsub[i];
        W_D += wi;
        D0 += wExp;
        for (let a = 0; a < p; a++) {
          const wxa = wExp * xi[a];
          D1[a] += wxa;
          const off = a * p;
          for (let b = a; b < p; b++) D2[off + b] += wxa * xi[b];
        }
      }

      const isEfron = fit.ties === "efron" && tiedEvents.length > 1;
      const xbarAvg = new Array(p).fill(0);
      const Vavg = zeros(p, p);

      if (!isEfron) {
        for (let a = 0; a < p; a++) xbarAvg[a] = S1[a] / S0;
        for (let a = 0; a < p; a++) {
          const off = a * p;
          for (let b = a; b < p; b++) {
            const v = S2[off + b] / S0 - xbarAvg[a] * xbarAvg[b];
            Vavg[a][b] = v;
            Vavg[b][a] = v;
          }
        }
      } else {
        const m = tiedEvents.length;
        for (let l = 0; l < m; l++) {
          const frac = l / m;
          const s0l = Math.max(S0 - frac * D0, 1e-300);
          const xbl = new Array(p);
          for (let a = 0; a < p; a++) {
            xbl[a] = (S1[a] - frac * D1[a]) / s0l;
            xbarAvg[a] += xbl[a] / m;
          }
          for (let a = 0; a < p; a++) {
            const off = a * p;
            for (let b = a; b < p; b++) {
              const s2l = S2[off + b] - frac * D2[off + b];
              const v = (s2l / s0l - xbl[a] * xbl[b]) / m;
              Vavg[a][b] += v;
              if (b !== a) Vavg[b][a] += v;
            }
          }
        }
      }

      for (const i of tiedEvents) {
        const xi = Xsub[i];
        const r = new Array(p);
        for (let j = 0; j < p; j++) r[j] = xi[j] - xbarAvg[j];
        eventRecords.push({
          obsIndex: i,
          time: tk,
          weight: weights[i],
          rawRes: r,
          V: Vavg
        });
      }
    }
  }

  const mEv = eventRecords.length;
  if (mEv < 3) {
    return { valid: false, message: "At least 3 events are required for the Schoenfeld PH test." };
  }

  // Sort event records chronologically
  eventRecords.sort((a, b) => a.time - b.time);

  // Compute time transformation g(t)
  const gVals = new Array(mEv);
  if (transform === "rank") {
    // Average rank for ties
    let idx = 0;
    while (idx < mEv) {
      let end = idx;
      while (end + 1 < mEv && eventRecords[end + 1].time === eventRecords[idx].time) end++;
      const avgRank = (idx + end) / 2 + 1;
      for (let k = idx; k <= end; k++) gVals[k] = avgRank;
      idx = end + 1;
    }
  } else if (transform === "identity") {
    for (let k = 0; k < mEv; k++) gVals[k] = eventRecords[k].time;
  } else if (transform === "log") {
    for (let k = 0; k < mEv; k++) gVals[k] = Math.log(Math.max(eventRecords[k].time, 1e-12));
  } else {
    // "km" (default R cox.zph)
    for (let k = 0; k < mEv; k++) {
      const val = kmLookup.get(eventRecords[k].time);
      gVals[k] = val !== undefined ? val : 0.5;
    }
  }

  const totalEvW = eventRecords.reduce((acc, rec) => acc + rec.weight, 0);
  const gMean = eventRecords.reduce((acc, rec, idx) => acc + rec.weight * gVals[idx], 0) / totalEvW;
  const gCentered = gVals.map(g => g - gMean);

  // Accumulate U_g, I_gg, I_gb, I_bb
  const Ug = new Array(p).fill(0);
  const Igg = zeros(p, p);
  const Igb = zeros(p, p);
  const Ibb = zeros(p, p);

  for (let k = 0; k < mEv; k++) {
    const rec = eventRecords[k];
    const w = rec.weight;
    const gc = gCentered[k];
    const gc2 = gc * gc;

    for (let a = 0; a < p; a++) {
      Ug[a] += w * gc * rec.rawRes[a];
      for (let b = 0; b < p; b++) {
        const vab = w * rec.V[a][b];
        Ibb[a][b] += vab;
        Igb[a][b] += gc * vab;
        Igg[a][b] += gc2 * vab;
      }
    }
  }

  const { inv: IbbInv } = safeInvertSymmetric(Ibb);
  if (!IbbInv) {
    return { valid: false, message: "Information matrix singular; Schoenfeld test could not be computed." };
  }

  // Schur complement A = I_gg - I_gb * I_bb^{-1} * I_gb^T
  const temp = matMul(matMul(Igb, IbbInv), transpose(Igb));
  const A = subMat(Igg, temp);

  // Scaled Schoenfeld residuals: r*_k = beta + totalEvW * I_bb^{-1} * rawRes_k
  const scaledRes = eventRecords.map(rec => {
    const delta = matVecMul(IbbInv, rec.rawRes);
    return beta.map((b, j) => b + totalEvW * delta[j]);
  });

  // Correlation rho_j between g(t) and scaled Schoenfeld residual j (STATA estat phtest)
  const computeWeightedCorr = (xArr, yArr, wArr) => {
    let wS = 0, mx = 0, my = 0;
    for (let i = 0; i < xArr.length; i++) {
      wS += wArr[i];
      mx += wArr[i] * xArr[i];
      my += wArr[i] * yArr[i];
    }
    mx /= wS; my /= wS;
    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < xArr.length; i++) {
      const dx = xArr[i] - mx;
      const dy = yArr[i] - my;
      sxy += wArr[i] * dx * dy;
      sxx += wArr[i] * dx * dx;
      syy += wArr[i] * dy * dy;
    }
    return sxx > 1e-18 && syy > 1e-18 ? sxy / Math.sqrt(sxx * syy) : 0;
  };
  const evWeights = eventRecords.map(r => r.weight);

  // Per-covariate tests
  const covariateRows = [];
  for (let j = 0; j < p; j++) {
    const denom = A[j][j];
    const chiSq = denom > 1e-14 ? (Ug[j] * Ug[j]) / denom : NaN;
    const pVal = Number.isFinite(chiSq) ? chiSquarePValue(chiSq, 1) : NaN;
    const rho = computeWeightedCorr(gVals, scaledRes.map(r => r[j]), evWeights);
    covariateRows.push({
      term: fit.colNames[j],
      colIndex: j,
      rho,
      chiSq,
      df: 1,
      p: pVal
    });
  }

  // Global PH Test
  const glob = quadFormInverse(Ug, A);
  const globalRow = {
    term: "GLOBAL",
    rho: null,
    chiSq: glob.stat,
    df: p,
    p: Number.isFinite(glob.stat) ? chiSquarePValue(glob.stat, p) : NaN
  };

  return {
    valid: true,
    transform,
    covariateRows,
    globalRow,
    eventTimes: eventRecords.map(r => r.time),
    gVals,
    scaledRes,
    beta,
    colNames: fit.colNames
  };
}

/* ============================================================================
 * 4. CASEWISE RESIDUALS & DFBETA INFLUENCE DIAGNOSTICS (COX PH)
 * ========================================================================== */

export function computeCoxCasewiseDiagnostics(dataset, fit) {
  const n = dataset.n;
  const p = fit.p;
  if (!fit.cumHazObs || !fit.scoreRes) return null;

  const rows = [];
  const coxSnell = new Array(n);
  const martingale = new Array(n);
  const deviance = new Array(n);
  const maxStdDfbeta = new Array(n);

  for (let i = 0; i < n; i++) {
    const ev = dataset.events[i];
    const cs = Math.max(0, fit.cumHazObs[i]);
    const mg = ev - cs;
    let dev = 0;
    if (ev === 1) {
      const inner = Math.max(0, -2 * (mg + Math.log(Math.max(cs, 1e-300))));
      dev = (mg >= 0 ? 1 : -1) * Math.sqrt(inner);
    } else {
      dev = -Math.sqrt(Math.max(0, 2 * cs));
    }

    const dfb = p > 0 ? matVecMul(fit.vceModel, fit.scoreRes[i]) : [];
    let maxStd = 0;
    for (let j = 0; j < p; j++) {
      const s = fit.se[j] > 1e-12 ? Math.abs(dfb[j]) / fit.se[j] : 0;
      if (s > maxStd) maxStd = s;
    }

    coxSnell[i] = cs;
    martingale[i] = mg;
    deviance[i] = dev;
    maxStdDfbeta[i] = maxStd;

    rows.push({
      caseNum: dataset.validIndices[i] + 1,
      time: dataset.times[i],
      event: ev,
      linearPred: fit.linearPredictors[i],
      coxSnell: cs,
      martingale: mg,
      deviance: dev,
      maxStdDfbeta: maxStd,
      dfbeta: dfb
    });
  }

  // Flagged influential or outlier cases (|Deviance| > 2.5 or max |std DFBETA| > 2/sqrt(n))
  const dfbCutoff = Math.max(0.2, 2 / Math.sqrt(Math.max(n, 1)));
  const flagged = rows
    .filter(r => Math.abs(r.deviance) > 2.5 || r.maxStdDfbeta > dfbCutoff)
    .sort((a, b) => Math.max(Math.abs(b.deviance), b.maxStdDfbeta) - Math.max(Math.abs(a.deviance), a.maxStdDfbeta))
    .slice(0, 30);

  return {
    rows,
    flagged,
    dfbCutoff,
    coxSnell,
    martingale,
    deviance,
    maxStdDfbeta
  };
}

/* ============================================================================
 * 5. SVG PLOTTING UTILITIES (AXES, TICKS, LOWESS, COLOR PALETTE)
 * ========================================================================== */

const PLOT_PALETTE = [
  "#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed",
  "#0891b2", "#be185d", "#4f46e5", "#65a30d", "#ea580c"
];

function escXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function niceTicks(minVal, maxVal, targetCount = 6) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
  if (Math.abs(maxVal - minVal) < 1e-12) {
    return [minVal - 1, minVal, minVal + 1];
  }
  const range = maxVal - minVal;
  const rawStep = range / Math.max(2, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const niceNorm = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  const step = niceNorm * mag;
  const start = Math.floor(minVal / step) * step;
  const end = Math.ceil(maxVal / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 1e-6 && ticks.length < 25; v += step) {
    ticks.push(Number(v.toFixed(10)));
  }
  return ticks;
}

function fmtTick(v) {
  if (!Number.isFinite(v)) return "";
  if (Math.abs(v) === 0) return "0";
  if (Math.abs(v) >= 1000 || (Math.abs(v) > 0 && Math.abs(v) < 0.01)) {
    return v.toExponential(1);
  }
  return Number(v.toPrecision(4)).toString();
}

/**
 * Weighted Tricube LOWESS smoother (degree 1) with pointwise SE for Schoenfeld plot.
 */
function computeLowessWithSE(xs, ys, span = 0.65, nEval = 60) {
  const n = xs.length;
  if (n < 4) return [];
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  if (xMax <= xMin) return [];

  const q = Math.max(3, Math.floor(span * n));
  const out = [];

  for (let e = 0; e <= nEval; e++) {
    const x0 = xMin + (e / nEval) * (xMax - xMin);
    const dists = xs.map((x, idx) => ({ d: Math.abs(x - x0), x, y: ys[idx] }));
    dists.sort((a, b) => a.d - b.d);
    const h = Math.max(dists[Math.min(q - 1, n - 1)].d, 1e-9);

    let sw = 0, swx = 0, swy = 0, swxx = 0, swxy = 0;
    const weights = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const u = dists[i].d / h;
      if (u < 1) {
        const w = Math.pow(1 - u * u * u, 3);
        weights[i] = w;
        const dx = dists[i].x - x0;
        sw += w;
        swx += w * dx;
        swy += w * dists[i].y;
        swxx += w * dx * dx;
        swxy += w * dx * dists[i].y;
      }
    }
    const det = sw * swxx - swx * swx;
    let yHat;
    if (det > 1e-14) {
      yHat = (swxx * swy - swx * swxy) / det;
    } else {
      yHat = sw > 0 ? swy / sw : 0;
    }

    // Local residual variance
    let rss = 0;
    let w2Sum = 0;
    for (let i = 0; i < n; i++) {
      if (weights[i] > 0) {
        const r = dists[i].y - yHat;
        rss += weights[i] * r * r;
        w2Sum += weights[i] * weights[i];
      }
    }
    const sigma2 = sw > 1e-9 ? rss / sw : 0;
    const se = sw > 1e-9 ? Math.sqrt((sigma2 * w2Sum) / (sw * sw)) : 0;
    out.push({ x: x0, y: yHat, se });
  }
  return out;
}

/* ============================================================================
 * 6. SVG PLOT GENERATORS (8 PUBLICATION-GRADE CHARTS)
 * ========================================================================== */

/**
 * 1. Kaplan-Meier Plot SVG (Survival, 1-Survival, CumHazard, Log-Minus-Log).
 * Supports censored '+' ticks, optional translucent 95% CI step bands,
 * and optional Number-at-Risk table aligned under X-axis ticks.
 */
export function buildKmPlotSvg(kmResult, options = {}) {
  const {
    plotType = "survival", // "survival" | "one_minus_survival" | "cum_hazard" | "log_minus_log"
    timeLabel = "Time",
    showCensored = true,
    showCiBand = false,
    showRiskTable = false
  } = options;

  const series = kmResult.groups.length > 0
    ? kmResult.groups.map(g => ({ label: g.displayLabel, km: g.km }))
    : [{ label: "Overall", km: kmResult.overall }];

  const isLML = plotType === "log_minus_log";
  const isCumH = plotType === "cum_hazard";
  const isOneMinus = plotType === "one_minus_survival";

  const W = 640;
  const padL = showRiskTable ? 115 : 64;
  const padR = 24;
  const padT = 36;
  const legendRows = Math.ceil(series.length / 3);
  const legendH = series.length > 1 ? legendRows * 18 + 12 : 8;
  const riskTableH = showRiskTable && !isLML ? series.length * 18 + 28 : 0;
  const plotH = 260;
  const padB = 46 + legendH + riskTableH;
  const H = padT + plotH + padB;
  const plotW = W - padL - padR;

  // Determine X & Y bounds
  let xMin = 0;
  let xMax = Math.max(...series.map(s => s.km.maxTime), 1);
  let yMin = 0;
  let yMax = 1;

  if (isCumH) {
    let maxH = 0;
    for (const s of series) {
      for (const pt of s.km.timePoints) if (pt.cumHaz > maxH) maxH = pt.cumHaz;
    }
    yMax = maxH > 0 ? maxH * 1.08 : 1;
  } else if (isLML) {
    let loY = Infinity, hiY = -Infinity;
    for (const s of series) {
      for (const pt of s.km.timePoints) {
        if (pt.logMinusLog !== null && Number.isFinite(pt.logMinusLog)) {
          if (pt.logMinusLog < loY) loY = pt.logMinusLog;
          if (pt.logMinusLog > hiY) hiY = pt.logMinusLog;
        }
      }
    }
    yMin = Number.isFinite(loY) ? Math.floor(loY) : -4;
    yMax = Number.isFinite(hiY) ? Math.ceil(hiY) : 2;
    if (yMax <= yMin) { yMin -= 1; yMax += 1; }
  }

  const xTicks = niceTicks(xMin, xMax, 6);
  const xTickMin = xTicks[0];
  const xTickMax = Math.max(xTicks[xTicks.length - 1], xMax);
  const yTicks = isLML || isCumH ? niceTicks(yMin, yMax, 5) : [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  const yTickMin = yTicks[0];
  const yTickMax = yTicks[yTicks.length - 1];

  const sx = x => padL + ((x - xTickMin) / Math.max(1e-12, xTickMax - xTickMin)) * plotW;
  const sy = y => padT + plotH - ((y - yTickMin) / Math.max(1e-12, yTickMax - yTickMin)) * plotH;

  const titleMap = {
    survival: "Kaplan-Meier Survival Curves",
    one_minus_survival: "Cumulative Incidence (1 − Survival)",
    cum_hazard: "Nelson-Aalen Cumulative Hazard",
    log_minus_log: "Log-Minus-Log Survival Plot [ln(−ln S(t))]"
  };
  const yLabelMap = {
    survival: "Cumulative Survival Probability",
    one_minus_survival: "Cumulative Event Probability (1 − S(t))",
    cum_hazard: "Cumulative Hazard H(t)",
    log_minus_log: "ln(−ln S(t))"
  };

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${padL + plotW / 2}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${escXml(titleMap[plotType] || titleMap.survival)}</text>`;

  // Gridlines & Y ticks
  for (const yt of yTicks) {
    const py = sy(yt);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(yt))}</text>`;
  }

  // X ticks
  for (const xt of xTicks) {
    if (xt < xTickMin - 1e-9 || xt > xTickMax + 1e-9) continue;
    const px = sx(xt);
    svg += `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + plotH}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`;
  }

  // Optional 95% CI Bands (only for Survival & 1-Survival)
  if (showCiBand && (plotType === "survival" || isOneMinus)) {
    series.forEach((s, idx) => {
      const color = PLOT_PALETTE[idx % PLOT_PALETTE.length];
      const pts = s.km.timePoints;
      if (pts.length === 0) return;

      const upper = [];
      const lower = [];
      let prevLo = isOneMinus ? 0 : 1;
      let prevHi = isOneMinus ? 0 : 1;
      upper.push(`${sx(0).toFixed(1)},${sy(prevHi).toFixed(1)}`);
      lower.push(`${sx(0).toFixed(1)},${sy(prevLo).toFixed(1)}`);

      for (const pt of pts) {
        const px = sx(pt.time).toFixed(1);
        const curLo = isOneMinus ? 1 - pt.ciHigh : pt.ciLow;
        const curHi = isOneMinus ? 1 - pt.ciLow : pt.ciHigh;
        upper.push(`${px},${sy(prevHi).toFixed(1)}`, `${px},${sy(curHi).toFixed(1)}`);
        lower.push(`${px},${sy(prevLo).toFixed(1)}`, `${px},${sy(curLo).toFixed(1)}`);
        prevLo = curLo;
        prevHi = curHi;
      }
      const poly = [...upper, ...lower.reverse()].join(" ");
      svg += `<polygon points="${poly}" fill="${color}" fill-opacity="0.13" stroke="none"/>`;
    });
  }

  // Step Curves & Censored '+' Marks
  series.forEach((s, idx) => {
    const color = PLOT_PALETTE[idx % PLOT_PALETTE.length];
    const pts = s.km.timePoints;
    if (pts.length === 0) return;

    if (isLML) {
      const validPts = pts.filter(pt => pt.logMinusLog !== null && Number.isFinite(pt.logMinusLog));
      if (validPts.length > 0) {
        const dParts = [];
        for (let i = 0; i < validPts.length; i++) {
          const px = sx(validPts[i].time).toFixed(1);
          const py = sy(validPts[i].logMinusLog).toFixed(1);
          if (i === 0) dParts.push(`M ${px} ${py}`);
          else {
            const prevPy = sy(validPts[i - 1].logMinusLog).toFixed(1);
            dParts.push(`L ${px} ${prevPy} L ${px} ${py}`);
          }
        }
        svg += `<path d="${dParts.join(" ")}" fill="none" stroke="${color}" stroke-width="2"/>`;
      }
      return;
    }

    let prevY = isCumH || isOneMinus ? 0 : 1;
    const pathPts = [`M ${sx(0).toFixed(1)} ${sy(prevY).toFixed(1)}`];
    const censMarks = [];

    for (const pt of pts) {
      const px = sx(pt.time);
      const curY = isCumH ? pt.cumHaz : (isOneMinus ? 1 - pt.surv : pt.surv);
      pathPts.push(`L ${px.toFixed(1)} ${sy(prevY).toFixed(1)}`);
      pathPts.push(`L ${px.toFixed(1)} ${sy(curY).toFixed(1)}`);
      if (showCensored && pt.nCensored > 0) {
        censMarks.push({ x: px, y: sy(curY) });
      }
      prevY = curY;
    }

    svg += `<path d="${pathPts.join(" ")}" fill="none" stroke="${color}" stroke-width="2"/>`;
    for (const cm of censMarks) {
      svg += `<line x1="${(cm.x - 3).toFixed(1)}" y1="${cm.y.toFixed(1)}" x2="${(cm.x + 3).toFixed(1)}" y2="${cm.y.toFixed(1)}" stroke="${color}" stroke-width="1.3"/>`;
      svg += `<line x1="${cm.x.toFixed(1)}" y1="${(cm.y - 3).toFixed(1)}" x2="${cm.x.toFixed(1)}" y2="${(cm.y + 3).toFixed(1)}" stroke="${color}" stroke-width="1.3"/>`;
    }
  });

  // Axes
  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${padT + plotH + 34}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(timeLabel)}</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(yLabelMap[plotType] || "")}</text>`;

  // Optional Number-at-Risk Table aligned under X-axis ticks
  let curYCursor = padT + plotH + 46;
  if (showRiskTable && !isLML) {
    svg += `<text x="${padL - 8}" y="${curYCursor + 10}" text-anchor="end" font-size="10" font-weight="700" fill="#0f172a">Number at Risk</text>`;
    svg += `<line x1="10" y1="${curYCursor + 15}" x2="${W - padR}" y2="${curYCursor + 15}" stroke="#cbd5e1" stroke-width="1"/>`;
    curYCursor += 28;

    series.forEach((s, idx) => {
      const color = PLOT_PALETTE[idx % PLOT_PALETTE.length];
      const lbl = s.label.length > 16 ? s.label.slice(0, 15) + "…" : s.label;
      svg += `<text x="${padL - 8}" y="${curYCursor}" text-anchor="end" font-size="9.5" font-weight="600" fill="${color}">${escXml(lbl)}</text>`;
      const pts = s.km.timePoints;
      for (const xt of xTicks) {
        if (xt < xTickMin - 1e-9 || xt > xTickMax + 1e-9) continue;
        // Number at risk just prior to or at time xt
        let atRisk = s.km.totalN;
        for (const pt of pts) {
          if (pt.time < xt) atRisk = pt.nRemaining;
          else break;
        }
        svg += `<text x="${sx(xt).toFixed(1)}" y="${curYCursor}" text-anchor="middle" font-size="9.5" fill="#334155">${Math.round(atRisk)}</text>`;
      }
      curYCursor += 18;
    });
    curYCursor += 4;
  }

  // Legend
  if (series.length > 1) {
    const colW = (W - 40) / Math.min(3, series.length);
    series.forEach((s, idx) => {
      const color = PLOT_PALETTE[idx % PLOT_PALETTE.length];
      const row = Math.floor(idx / 3);
      const col = idx % 3;
      const lx = 24 + col * colW;
      const ly = curYCursor + row * 18 + 6;
      const lbl = s.label.length > 26 ? s.label.slice(0, 25) + "…" : s.label;
      svg += `<line x1="${lx}" y1="${ly}" x2="${lx + 18}" y2="${ly}" stroke="${color}" stroke-width="2.2"/>`;
      svg += `<text x="${lx + 24}" y="${ly + 3.5}" font-size="10" fill="#1e293b">${escXml(lbl)}</text>`;
    });
  }

  svg += "</svg>";
  return svg;
}

/**
 * 2. Actuarial Life Tables Plot SVG (Survival, Hazard, or Density).
 */
export function buildLifeTablePlotSvg(ltResult, options = {}) {
  const { plotType = "survival", timeLabel = "Time Interval" } = options;
  const groups = ltResult.groups;

  const W = 620;
  const padL = 62;
  const padR = 24;
  const padT = 36;
  const legendRows = Math.ceil(groups.length / 3);
  const legendH = groups.length > 1 ? legendRows * 18 + 12 : 4;
  const plotH = 250;
  const H = padT + plotH + 46 + legendH;
  const plotW = W - padL - padR;

  let xMax = 0;
  let yMax = plotType === "survival" ? 1 : 0;

  for (const g of groups) {
    for (const r of g.table.rows) {
      if (r.start > xMax) xMax = r.start;
      const val = plotType === "survival" ? r.cumSurv : (plotType === "hazard" ? r.hazard : r.pdf);
      if (Number.isFinite(val) && val > yMax) yMax = val;
    }
  }
  xMax = Math.max(xMax + ltResult.width, 1);
  if (plotType !== "survival") yMax = yMax > 0 ? yMax * 1.15 : 1;

  const xTicks = niceTicks(0, xMax, 6);
  const xTickMax = Math.max(xTicks[xTicks.length - 1], xMax);
  const yTicks = plotType === "survival" ? [0, 0.2, 0.4, 0.6, 0.8, 1.0] : niceTicks(0, yMax, 5);
  const yTickMax = yTicks[yTicks.length - 1];

  const sx = x => padL + (x / Math.max(1e-12, xTickMax)) * plotW;
  const sy = y => padT + plotH - (y / Math.max(1e-12, yTickMax)) * plotH;

  const titleMap = {
    survival: "Life Table Survival Function",
    hazard: "Life Table Hazard Function",
    density: "Life Table Probability Density Function"
  };

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${padL + plotW / 2}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${escXml(titleMap[plotType] || titleMap.survival)}</text>`;

  for (const yt of yTicks) {
    const py = sy(yt);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(yt))}</text>`;
  }
  for (const xt of xTicks) {
    const px = sx(xt);
    svg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`;
  }

  groups.forEach((g, idx) => {
    const color = PLOT_PALETTE[idx % PLOT_PALETTE.length];
    const pts = [];
    for (const r of g.table.rows) {
      const val = plotType === "survival" ? r.cumSurv : (plotType === "hazard" ? r.hazard : r.pdf);
      if (!Number.isFinite(val)) continue;
      const xCoord = plotType === "survival" ? r.start : (r.width ? r.start + 0.5 * r.width : r.start);
      pts.push({ x: xCoord, y: val });
    }
    if (pts.length === 0) return;

    if (plotType === "survival") {
      const parts = [`M ${sx(0).toFixed(1)} ${sy(1).toFixed(1)}`];
      let prevY = 1;
      for (const pt of pts) {
        parts.push(`L ${sx(pt.x).toFixed(1)} ${sy(prevY).toFixed(1)}`);
        parts.push(`L ${sx(pt.x).toFixed(1)} ${sy(pt.y).toFixed(1)}`);
        prevY = pt.y;
      }
      svg += `<path d="${parts.join(" ")}" fill="none" stroke="${color}" stroke-width="2"/>`;
    } else {
      const parts = pts.map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt.x).toFixed(1)} ${sy(pt.y).toFixed(1)}`);
      svg += `<path d="${parts.join(" ")}" fill="none" stroke="${color}" stroke-width="2"/>`;
      for (const pt of pts) {
        svg += `<circle cx="${sx(pt.x).toFixed(1)}" cy="${sy(pt.y).toFixed(1)}" r="2.8" fill="${color}"/>`;
      }
    }
  });

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${padT + plotH + 34}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(timeLabel)}</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(plotType === "survival" ? "Cumulative Survival" : plotType === "hazard" ? "Hazard Rate" : "Density")}</text>`;

  if (groups.length > 1) {
    const colW = (W - 40) / Math.min(3, groups.length);
    const yBase = padT + plotH + 52;
    groups.forEach((g, idx) => {
      const color = PLOT_PALETTE[idx % PLOT_PALETTE.length];
      const lx = 24 + (idx % 3) * colW;
      const ly = yBase + Math.floor(idx / 3) * 18;
      svg += `<line x1="${lx}" y1="${ly}" x2="${lx + 18}" y2="${ly}" stroke="${color}" stroke-width="2.2"/>`;
      svg += `<text x="${lx + 24}" y="${ly + 3.5}" font-size="10" fill="#1e293b">${escXml(g.groupLabel)}</text>`;
    });
  }
  svg += "</svg>";
  return svg;
}

/**
 * 3. Cox Adjusted Survival (at Mean of Covariates) or Cumulative Hazard Plot SVG.
 */
export function buildCoxAdjustedSurvivalSvg(fit, options = {}) {
  const { plotType = "survival", timeLabel = "Time" } = options;
  const strata = fit.baselineByStratum || [];
  if (strata.length === 0) return "";

  const isCumH = plotType === "cum_hazard";
  const W = 620;
  const padL = 62;
  const padR = 24;
  const padT = 36;
  const legendRows = Math.ceil(strata.length / 3);
  const legendH = strata.length > 1 ? legendRows * 18 + 12 : 4;
  const plotH = 250;
  const H = padT + plotH + 46 + legendH;
  const plotW = W - padL - padR;

  let xMax = 1;
  let yMax = isCumH ? 0 : 1;
  for (const st of strata) {
    for (const r of st.rows) {
      if (r.time > xMax) xMax = r.time;
      if (isCumH && r.cumHMean > yMax) yMax = r.cumHMean;
    }
  }
  if (isCumH) yMax = yMax > 0 ? yMax * 1.1 : 1;

  const xTicks = niceTicks(0, xMax, 6);
  const xTickMax = Math.max(xTicks[xTicks.length - 1], xMax);
  const yTicks = isCumH ? niceTicks(0, yMax, 5) : [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  const yTickMax = yTicks[yTicks.length - 1];

  const sx = x => padL + (x / Math.max(1e-12, xTickMax)) * plotW;
  const sy = y => padT + plotH - (y / Math.max(1e-12, yTickMax)) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${padL + plotW / 2}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${isCumH ? "Cox Cumulative Hazard at Mean of Covariates" : "Cox Survival Function at Mean of Covariates"}</text>`;

  for (const yt of yTicks) {
    const py = sy(yt);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(yt))}</text>`;
  }
  for (const xt of xTicks) {
    const px = sx(xt);
    svg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`;
  }

  strata.forEach((st, idx) => {
    const color = PLOT_PALETTE[idx % PLOT_PALETTE.length];
    if (st.rows.length === 0) return;
    let prevY = isCumH ? 0 : 1;
    const parts = [`M ${sx(0).toFixed(1)} ${sy(prevY).toFixed(1)}`];
    for (const r of st.rows) {
      const curY = isCumH ? r.cumHMean : r.survMean;
      parts.push(`L ${sx(r.time).toFixed(1)} ${sy(prevY).toFixed(1)}`);
      parts.push(`L ${sx(r.time).toFixed(1)} ${sy(curY).toFixed(1)}`);
      prevY = curY;
    }
    svg += `<path d="${parts.join(" ")}" fill="none" stroke="${color}" stroke-width="2.2"/>`;
  });

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${padT + plotH + 34}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(timeLabel)}</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${isCumH ? "Cumulative Hazard" : "Survival Probability"}</text>`;

  if (strata.length > 1) {
    const colW = (W - 40) / Math.min(3, strata.length);
    const yBase = padT + plotH + 52;
    strata.forEach((st, idx) => {
      const color = PLOT_PALETTE[idx % PLOT_PALETTE.length];
      const lx = 24 + (idx % 3) * colW;
      const ly = yBase + Math.floor(idx / 3) * 18;
      svg += `<line x1="${lx}" y1="${ly}" x2="${lx + 18}" y2="${ly}" stroke="${color}" stroke-width="2.2"/>`;
      svg += `<text x="${lx + 24}" y="${ly + 3.5}" font-size="10" fill="#1e293b">${escXml(st.stratumLabel)}</text>`;
    });
  }
  svg += "</svg>";
  return svg;
}

/**
 * 4. Hazard Ratio / Time Ratio Forest Plot SVG (Log Scale).
 */
export function buildForestPlotSvg(rows, options = {}) {
  const {
    title = "Hazard Ratios (95% Confidence Interval)",
    xLabel = "Hazard Ratio (Log Scale)",
    ratioKey = "hr"
  } = options;

  const valid = rows.filter(r => !r.isIntercept && Number.isFinite(r[ratioKey]) && r[ratioKey] > 0 && Number.isFinite(r.ciLow) && Number.isFinite(r.ciHigh));
  if (valid.length === 0) return "";

  const rowH = 30;
  const padL = 175;
  const padR = 135;
  const padT = 36;
  const padB = 46;
  const plotW = 330;
  const W = padL + plotW + padR;
  const plotH = Math.max(80, valid.length * rowH + 14);
  const H = padT + plotH + padB;

  const logVals = [0]; // include log(1) = 0
  for (const r of valid) {
    logVals.push(Math.log(Math.max(1e-4, Math.min(1e4, r.ciLow))));
    logVals.push(Math.log(Math.max(1e-4, Math.min(1e4, r.ciHigh))));
  }
  let loLog = Math.min(...logVals) - 0.15;
  let hiLog = Math.max(...logVals) + 0.15;
  loLog = Math.max(loLog, Math.log(0.01));
  hiLog = Math.min(hiLog, Math.log(100));
  if (hiLog <= loLog) { loLog = -1; hiLog = 1; }

  const sx = val => {
    const lv = Math.log(Math.max(Math.exp(loLog), Math.min(Math.exp(hiLog), val)));
    return padL + ((lv - loLog) / (hiLog - loLog)) * plotW;
  };

  const candTicks = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10, 20, 50];
  const xTicks = candTicks.filter(v => Math.log(v) >= loLog - 0.05 && Math.log(v) <= hiLog + 0.05);
  if (!xTicks.includes(1)) xTicks.push(1);

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${W / 2}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${escXml(title)}</text>`;

  // Reference line at 1.0
  const xRef = sx(1);
  svg += `<line x1="${xRef.toFixed(1)}" y1="${padT}" x2="${xRef.toFixed(1)}" y2="${padT + plotH}" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,3"/>`;

  for (const xt of xTicks) {
    const px = sx(xt);
    svg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${xt}</text>`;
  }

  valid.forEach((r, idx) => {
    const py = padT + 18 + idx * rowH;
    const isSig = Number.isFinite(r.p) && r.p < 0.05;
    const color = isSig ? "#1d4ed8" : "#64748b";
    const lbl = r.term.length > 24 ? r.term.slice(0, 23) + "…" : r.term;

    if (idx % 2 === 1) {
      svg += `<rect x="8" y="${py - 13}" width="${W - 16}" height="${rowH}" fill="#f8fafc"/>`;
    }

    const xLo = sx(r.ciLow);
    const xHi = sx(r.ciHigh);
    const xPt = sx(r[ratioKey]);

    svg += `<text x="${padL - 10}" y="${py + 4}" text-anchor="end" font-size="10.5" font-weight="600" fill="#1e293b">${escXml(lbl)}</text>`;
    svg += `<line x1="${xLo.toFixed(1)}" y1="${py}" x2="${xHi.toFixed(1)}" y2="${py}" stroke="${color}" stroke-width="2"/>`;
    svg += `<line x1="${xLo.toFixed(1)}" y1="${py - 4}" x2="${xLo.toFixed(1)}" y2="${py + 4}" stroke="${color}" stroke-width="1.6"/>`;
    svg += `<line x1="${xHi.toFixed(1)}" y1="${py - 4}" x2="${xHi.toFixed(1)}" y2="${py + 4}" stroke="${color}" stroke-width="1.6"/>`;
    svg += `<rect x="${(xPt - 3.5).toFixed(1)}" y="${(py - 3.5).toFixed(1)}" width="7" height="7" fill="${color}"/>`;

    const txtVal = `${r[ratioKey].toFixed(2)} [${r.ciLow.toFixed(2)}, ${r.ciHigh.toFixed(2)}]`;
    svg += `<text x="${padL + plotW + 10}" y="${py + 4}" font-size="10" fill="#334155">${escXml(txtVal)}</text>`;
  });

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${padT + plotH + 35}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(xLabel)}</text>`;
  svg += "</svg>";
  return svg;
}

/**
 * 5. Scaled Schoenfeld Residuals vs. Time Plot with LOWESS Smooth & 95% Band.
 */
export function buildSchoenfeldPlotSvg(schoenfeldResult, colIndex = 0, options = {}) {
  if (!schoenfeldResult || !schoenfeldResult.valid) return "";
  const { timeLabel = "Time" } = options;
  const xs = schoenfeldResult.eventTimes;
  const ys = schoenfeldResult.scaledRes.map(r => r[colIndex]);
  const termName = schoenfeldResult.colNames[colIndex] || `X${colIndex + 1}`;
  const betaVal = schoenfeldResult.beta[colIndex];
  const covRow = schoenfeldResult.covariateRows[colIndex];

  const W = 600;
  const padL = 62;
  const padR = 24;
  const padT = 38;
  const padB = 46;
  const plotW = W - padL - padR;
  const plotH = 230;
  const H = padT + plotH + padB;

  const smooth = computeLowessWithSE(xs, ys, 0.7, 50);
  const allY = [...ys, betaVal];
  for (const s of smooth) {
    allY.push(s.y - 1.96 * s.se, s.y + 1.96 * s.se);
  }
  const yMinRaw = Math.min(...allY);
  const yMaxRaw = Math.max(...allY);
  const yPad = Math.max(0.1, (yMaxRaw - yMinRaw) * 0.1);
  const yTicks = niceTicks(yMinRaw - yPad, yMaxRaw + yPad, 5);
  const yLo = yTicks[0];
  const yHi = yTicks[yTicks.length - 1];

  const xTicks = niceTicks(Math.min(...xs), Math.max(...xs), 6);
  const xLo = xTicks[0];
  const xHi = Math.max(xTicks[xTicks.length - 1], Math.max(...xs));

  const sx = x => padL + ((x - xLo) / Math.max(1e-12, xHi - xLo)) * plotW;
  const sy = y => padT + plotH - ((y - yLo) / Math.max(1e-12, yHi - yLo)) * plotH;

  const pTxt = covRow && Number.isFinite(covRow.p) ? (covRow.p < 0.001 ? "p < .001" : `p = ${covRow.p.toFixed(3)}`) : "";

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${padL + plotW / 2}" y="20" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${escXml(`Scaled Schoenfeld Residuals: ${termName} (${pTxt})`)}</text>`;

  for (const yt of yTicks) {
    const py = sy(yt);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(yt))}</text>`;
  }
  for (const xt of xTicks) {
    const px = sx(xt);
    svg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`;
  }

  // Horizontal beta reference line
  svg += `<line x1="${padL}" y1="${sy(betaVal).toFixed(1)}" x2="${padL + plotW}" y2="${sy(betaVal).toFixed(1)}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="5,3"/>`;

  // LOWESS 95% band & curve
  if (smooth.length > 2) {
    const up = smooth.map(s => `${sx(s.x).toFixed(1)},${sy(s.y + 1.96 * s.se).toFixed(1)}`);
    const lo = smooth.slice().reverse().map(s => `${sx(s.x).toFixed(1)},${sy(s.y - 1.96 * s.se).toFixed(1)}`);
    svg += `<polygon points="${[...up, ...lo].join(" ")}" fill="#1d4ed8" fill-opacity="0.14"/>`;
    const dLine = smooth.map((s, i) => `${i === 0 ? "M" : "L"} ${sx(s.x).toFixed(1)} ${sy(s.y).toFixed(1)}`).join(" ");
    svg += `<path d="${dLine}" fill="none" stroke="#1d4ed8" stroke-width="2"/>`;
  }

  // Scatter points
  for (let i = 0; i < xs.length; i++) {
    svg += `<circle cx="${sx(xs[i]).toFixed(1)}" cy="${sy(ys[i]).toFixed(1)}" r="2.8" fill="#334155" fill-opacity="0.65"/>`;
  }

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${padT + plotH + 34}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(timeLabel)}</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(`Beta(t) for ${termName}`)}</text>`;
  svg += "</svg>";
  return svg;
}

/**
 * 6. Cox-Snell Residuals Goodness-of-Fit Plot (Nelson-Aalen CumHaz vs 45° Line).
 * Works identically for Cox PH and Parametric AFT/PH models.
 */
export function buildCoxSnellGofSvg(coxSnellResiduals, events, weights, options = {}) {
  const { title = "Cox-Snell Residuals Goodness-of-Fit Plot" } = options;
  const km = computeSingleGroupKM(coxSnellResiduals, events, weights);
  const pts = km.eventPoints;
  if (pts.length === 0) return "";

  const W = 580;
  const padL = 60;
  const padR = 24;
  const padT = 36;
  const padB = 46;
  const plotW = W - padL - padR;
  const plotH = 240;
  const H = padT + plotH + padB;

  let maxVal = 0;
  for (const pt of pts) {
    if (pt.time > maxVal) maxVal = pt.time;
    if (pt.cumHaz > maxVal) maxVal = pt.cumHaz;
  }
  maxVal = Math.max(maxVal * 1.05, 0.5);
  const ticks = niceTicks(0, maxVal, 6);
  const hi = ticks[ticks.length - 1];

  const sx = x => padL + (x / hi) * plotW;
  const sy = y => padT + plotH - (y / hi) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${padL + plotW / 2}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${escXml(title)}</text>`;

  for (const t of ticks) {
    const py = sy(t);
    const px = sx(t);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(t))}</text>`;
    svg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(t))}</text>`;
  }

  // 45-degree Unit Exponential reference line
  svg += `<line x1="${sx(0).toFixed(1)}" y1="${sy(0).toFixed(1)}" x2="${sx(hi).toFixed(1)}" y2="${sy(hi).toFixed(1)}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3"/>`;

  // Nelson-Aalen step curve of Cox-Snell residuals
  const parts = [`M ${sx(0).toFixed(1)} ${sy(0).toFixed(1)}`];
  let prevH = 0;
  for (const pt of pts) {
    parts.push(`L ${sx(pt.time).toFixed(1)} ${sy(prevH).toFixed(1)}`);
    parts.push(`L ${sx(pt.time).toFixed(1)} ${sy(pt.cumHaz).toFixed(1)}`);
    prevH = pt.cumHaz;
  }
  svg += `<path d="${parts.join(" ")}" fill="none" stroke="#1d4ed8" stroke-width="2.2"/>`;

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${padT + plotH + 34}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Cox-Snell Residuals</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Nelson-Aalen Cumulative Hazard</text>`;
  svg += "</svg>";
  return svg;
}

/**
 * 7. Martingale / Deviance Residuals vs. Linear Predictor SVG.
 */
export function buildResidualDiagnosticSvg(casewise, options = {}) {
  const { type = "deviance" } = options; // "deviance" | "martingale"
  if (!casewise || casewise.rows.length === 0) return "";

  const isDev = type === "deviance";
  const xs = casewise.rows.map(r => r.linearPred);
  const ys = casewise.rows.map(r => (isDev ? r.deviance : r.martingale));
  const evs = casewise.rows.map(r => r.event);

  const W = 580;
  const padL = 60;
  const padR = 24;
  const padT = 36;
  const padB = 46;
  const plotW = W - padL - padR;
  const plotH = 230;
  const H = padT + plotH + padB;

  const xTicks = niceTicks(Math.min(...xs), Math.max(...xs), 6);
  const xLo = xTicks[0];
  const xHi = Math.max(xTicks[xTicks.length - 1], xLo + 1e-6);

  const yMinRaw = Math.min(...ys, isDev ? -3 : -1);
  const yMaxRaw = Math.max(...ys, isDev ? 3 : 1);
  const yTicks = niceTicks(yMinRaw, yMaxRaw, 6);
  const yLo = yTicks[0];
  const yHi = yTicks[yTicks.length - 1];

  const sx = x => padL + ((x - xLo) / (xHi - xLo)) * plotW;
  const sy = y => padT + plotH - ((y - yLo) / Math.max(1e-12, yHi - yLo)) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${padL + plotW / 2}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${isDev ? "Deviance Residuals vs. Linear Predictor" : "Martingale Residuals vs. Linear Predictor"}</text>`;

  for (const yt of yTicks) {
    const py = sy(yt);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(yt))}</text>`;
  }
  for (const xt of xTicks) {
    const px = sx(xt);
    svg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`;
  }

  // Zero reference line
  svg += `<line x1="${padL}" y1="${sy(0).toFixed(1)}" x2="${padL + plotW}" y2="${sy(0).toFixed(1)}" stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,3"/>`;
  if (isDev) {
    for (const ref of [-2.5, 2.5]) {
      if (ref > yLo && ref < yHi) {
        svg += `<line x1="${padL}" y1="${sy(ref).toFixed(1)}" x2="${padL + plotW}" y2="${sy(ref).toFixed(1)}" stroke="#ef4444" stroke-width="1" stroke-dasharray="3,3"/>`;
      }
    }
  }

  for (let i = 0; i < xs.length; i++) {
    const col = evs[i] === 1 ? "#1d4ed8" : "#94a3b8";
    svg += `<circle cx="${sx(xs[i]).toFixed(1)}" cy="${sy(ys[i]).toFixed(1)}" r="3" fill="${col}" fill-opacity="0.72"/>`;
  }

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${padT + plotH + 34}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Linear Predictor (Xβ)</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${isDev ? "Deviance Residual" : "Martingale Residual"}</text>`;
  svg += "</svg>";
  return svg;
}

/**
 * 8. Parametric Survival vs. Kaplan-Meier Overlay OR Parametric Hazard Function SVG.
 */
export function buildParametricOverlaySvg(paramFit, kmOverall = null, options = {}) {
  const { plotType = "survival", timeLabel = "Time" } = options; // "survival" | "hazard"
  const pts = paramFit.curvePoints;
  if (!pts || pts.length === 0) return "";

  const isHaz = plotType === "hazard";
  const W = 600;
  const padL = 62;
  const padR = 24;
  const padT = 36;
  const padB = isHaz ? 46 : 62;
  const plotW = W - padL - padR;
  const plotH = 240;
  const H = padT + plotH + padB;

  const xMax = Math.max(pts[pts.length - 1].time, kmOverall ? kmOverall.maxTime : 1);
  let yMax = isHaz ? Math.max(...pts.map(p => (Number.isFinite(p.hazard) ? p.hazard : 0))) * 1.12 : 1;
  if (isHaz && yMax <= 0) yMax = 1;

  const xTicks = niceTicks(0, xMax, 6);
  const xTickMax = Math.max(xTicks[xTicks.length - 1], xMax);
  const yTicks = isHaz ? niceTicks(0, yMax, 5) : [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  const yTickMax = yTicks[yTicks.length - 1];

  const sx = x => padL + (x / Math.max(1e-12, xTickMax)) * plotW;
  const sy = y => padT + plotH - (y / Math.max(1e-12, yTickMax)) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;
  svg += `<rect width="${W}" height="${H}" fill="#ffffff"/>`;
  svg += `<text x="${padL + plotW / 2}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${escXml(isHaz ? `Parametric Hazard Function: ${paramFit.distMeta.label}` : `Parametric (${paramFit.distMeta.label}) vs. Kaplan-Meier Survival`)}</text>`;

  for (const yt of yTicks) {
    const py = sy(yt);
    svg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${escXml(fmtTick(yt))}</text>`;
  }
  for (const xt of xTicks) {
    const px = sx(xt);
    svg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#334155" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${escXml(fmtTick(xt))}</text>`;
  }

  // Empirical KM step overlay on survival plot
  if (!isHaz && kmOverall && kmOverall.timePoints.length > 0) {
    let prevS = 1;
    const kmPath = [`M ${sx(0).toFixed(1)} ${sy(1).toFixed(1)}`];
    for (const pt of kmOverall.timePoints) {
      kmPath.push(`L ${sx(pt.time).toFixed(1)} ${sy(prevS).toFixed(1)}`);
      kmPath.push(`L ${sx(pt.time).toFixed(1)} ${sy(pt.surv).toFixed(1)}`);
      prevS = pt.surv;
    }
    svg += `<path d="${kmPath.join(" ")}" fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4,3"/>`;
  }

  // Parametric smooth curve
  const pPath = [];
  for (let i = 0; i < pts.length; i++) {
    const val = isHaz ? pts[i].hazard : pts[i].surv;
    if (!Number.isFinite(val)) continue;
    const clampedY = Math.min(yTickMax, Math.max(0, val));
    pPath.push(`${pPath.length === 0 ? "M" : "L"} ${sx(pts[i].time).toFixed(1)} ${sy(clampedY).toFixed(1)}`);
  }
  svg += `<path d="${pPath.join(" ")}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>`;

  svg += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1.3"/>`;
  svg += `<text x="${padL + plotW / 2}" y="${padT + plotH + 34}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(timeLabel)}</text>`;
  svg += `<text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${isHaz ? "Hazard Rate h(t)" : "Survival Probability S(t)"}</text>`;

  if (!isHaz) {
    const ly = padT + plotH + 52;
    svg += `<line x1="${padL + 20}" y1="${ly}" x2="${padL + 42}" y2="${ly}" stroke="#1d4ed8" stroke-width="2.4"/>`;
    svg += `<text x="${padL + 48}" y="${ly + 3.5}" font-size="10" fill="#1e293b">${escXml(`Fitted ${paramFit.distMeta.label} (at Mean X)`)}</text>`;
    svg += `<line x1="${padL + 275}" y1="${ly}" x2="${padL + 297}" y2="${ly}" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4,3"/>`;
    svg += `<text x="${padL + 303}" y="${ly + 3.5}" font-size="10" fill="#1e293b">Empirical Kaplan-Meier</text>`;
  }

  svg += "</svg>";
  return svg;
}
