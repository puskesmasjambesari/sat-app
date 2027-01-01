/**
 * panelUnitRootCore.js — Panel & Group Unit Root Engine (Gen-1 & Gen-2) for SAT
 * ------------------------------------------------------------------------------
 * Implements EViews 12/13 (Panel Unit Root, Group Unit Root, Cross-Sectionally
 * Dependent Panels), STATA 17 MP (xtunitroot, xtcips, pescadf), and R (plm) parity:
 *  - Cross-Sectional Dependence Pre-Test: Pesaran CD, Breusch-Pagan LM, Scaled LM, BC-Scaled LM
 *  - Gen-1 Common Unit Root: Levin, Lin & Chu (LLC, 2002), Breitung (2000) / Breitung-Das (2005), Hadri (2000) LM
 *  - Gen-1 Individual Unit Root: Im, Pesaran & Shin (IPS, 2003), ADF-Fisher & PP-Fisher (Maddala-Wu & Choi)
 *  - Gen-2 Cross-Sectionally Dependent:
 *      * Pesaran (2007) CADF, CIPS, and Truncated CIPS* (exact Tables IIa/b/c)
 *      * Bai & Ng (2004, 2010) PANIC: PCA Factor Selection (Bai-Ng PCp/ICp/Average, Ahn-Horenstein ER/GR),
 *        4 EViews pre-transformations, Common Factor ADF / MQc / MQf (+ optional MC p-value simulation),
 *        Idiosyncratic Pooled Fisher Pe & Bai-Ng (2010) Pa, Pb, PMSB
 *
 * Reusable PCA & Factor Selection engine (`selectPanelFactors`) also ready for
 * Panel Cointegration, Panel ARDL, and Multivariate Factor Analysis.
 *
 * 100% Vanilla JS ES6+ (Web Worker safe, zero DOM references).
 */

import {
  dot,
  transpose,
  matMul,
  invertMatrix,
  jacobiEigen
} from "../../core/math/linalg.js";

import {
  normalCDF,
  normalQuantile,
  chiSquarePValue,
  studentTCDF
} from "../../core/math/distributions.js";

import { createSeededRNG } from "../../core/math/optimizers.js";

import {
  fitTsOls,
  computeSchwertMaxLag,
  computeLongRunVariance,
  mackinnonCriticalValues,
  mackinnonPValue,
  differenceSeries,
  seasonalDifferenceSeries,
  extractTimeSeries,
  prepareCommonSampleSeries
} from "./tsCore.js";

import { runAdfTest, runPpTest } from "./unitRootCore.js";

/* ============================================================================
 * 1. PANEL & GROUP SERIES BUILDERS (LONG PANEL & WIDE GROUP FORMATS)
 * ========================================================================== */

function parseNum(v) {
  if (v === null || v === undefined || v === "") return NaN;
  if (typeof v === "number") return Number.isFinite(v) ? v : NaN;
  const n = Number(String(v).trim());
  return Number.isFinite(n) ? n : NaN;
}

function compareKeys(a, b) {
  const na = parseNum(a);
  const nb = parseNum(b);
  if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb;
  const da = Date.parse(String(a ?? ""));
  const db = Date.parse(String(b ?? ""));
  if (Number.isFinite(da) && Number.isFinite(db)) return da - db;
  return String(a ?? "").localeCompare(String(b ?? ""), undefined, {
    numeric: true,
    sensitivity: "base"
  });
}

function applyTransformsToSeries(rawVals, rawTimes, options = {}) {
  const {
    logTransform = false,
    seasonalDiff = false,
    seasonalPeriod = 4,
    diffOrder = 0
  } = options;

  const cleanVals = [];
  const cleanTimes = [];
  let nonPositive = 0;

  for (let i = 0; i < rawVals.length; i++) {
    const v = rawVals[i];
    if (!Number.isFinite(v)) continue;
    if (logTransform && v <= 0) {
      nonPositive++;
      continue;
    }
    cleanVals.push(logTransform ? Math.log(v) : v);
    cleanTimes.push(rawTimes[i]);
  }

  let vals = cleanVals.slice();
  let times = cleanTimes.slice();

  const s = seasonalDiff && seasonalPeriod >= 2 ? Math.floor(seasonalPeriod) : 0;
  if (s >= 2) {
    vals = seasonalDifferenceSeries(vals, s);
    times = times.slice(s);
  }

  const d = Math.max(0, Math.min(2, Math.floor(diffOrder || 0)));
  if (d > 0) {
    vals = differenceSeries(vals, d);
    times = times.slice(d);
  }

  return { levelValues: cleanVals, levelTimes: cleanTimes, values: vals, times, nonPositive };
}

/**
 * Prepare structured panel series from a long-format SAT DataContext
 * (Entity ID column + Time ID column + one scale series column).
 */
export function preparePanelSeries(dataContext, entityVar, timeVar, seriesVar, options = {}) {
  const {
    useBalancedSample = false,
    logTransform = false,
    seasonalDiff = false,
    seasonalPeriod = 4,
    diffOrder = 0
  } = options;

  const nRows = dataContext?.meta?.rowCount ?? 0;
  const eCol = dataContext.getColumn(entityVar) || [];
  const tCol = dataContext.getColumn(timeVar) || [];
  const yCol = dataContext.getColumn(seriesVar) || [];

  const entityBuckets = new Map();
  const entityLabels = new Map();
  const allTimeMap = new Map();
  let excludedRows = 0;

  for (let i = 0; i < nRows; i++) {
    const eRaw = eCol[i];
    const tRaw = tCol[i];
    const yVal = parseNum(yCol[i]);

    if (
      eRaw === null || eRaw === undefined || eRaw === "" ||
      tRaw === null || tRaw === undefined || tRaw === "" ||
      !Number.isFinite(yVal)
    ) {
      excludedRows++;
      continue;
    }

    const eKey = String(eRaw);
    const tKey = String(tRaw);

    if (!entityBuckets.has(eKey)) {
      entityBuckets.set(eKey, new Map());
      entityLabels.set(eKey, String(dataContext.formatValueLabel(entityVar, eRaw)));
    }
    if (!allTimeMap.has(tKey)) {
      allTimeMap.set(tKey, { raw: tRaw, label: String(dataContext.formatValueLabel(timeVar, tRaw)) });
    }
    entityBuckets.get(eKey).set(tKey, { tRaw, tKey, value: yVal });
  }

  // Sort unique time keys chronologically
  const sortedTimeEntries = Array.from(allTimeMap.entries())
    .sort((a, b) => compareKeys(a[1].raw, b[1].raw));
  const allTimeKeys = sortedTimeEntries.map((e) => e[0]);
  const timeKeyToIdx = new Map();
  allTimeKeys.forEach((tk, idx) => timeKeyToIdx.set(tk, idx));

  // Sort entities cleanly
  const sortedEntityKeys = Array.from(entityBuckets.keys()).sort((a, b) => compareKeys(a, b));

  // If balanced sample requested: intersect time periods present in ALL entities (dropping entities with < 4 obs first)
  let activeTimeKeys = allTimeKeys;
  const candidateEntities = sortedEntityKeys.filter((ek) => entityBuckets.get(ek).size >= 4);

  if (useBalancedSample && candidateEntities.length > 0) {
    activeTimeKeys = allTimeKeys.filter((tk) =>
      candidateEntities.every((ek) => entityBuckets.get(ek).has(tk))
    );
  }

  const units = [];
  let totalNonPositive = 0;

  for (const ek of candidateEntities) {
    const tMap = entityBuckets.get(ek);
    const rawVals = [];
    const rawTimes = [];

    for (const tk of activeTimeKeys) {
      if (tMap.has(tk)) {
        rawVals.push(tMap.get(tk).value);
        rawTimes.push(tk);
      }
    }

    const tr = applyTransformsToSeries(rawVals, rawTimes, {
      logTransform,
      seasonalDiff,
      seasonalPeriod,
      diffOrder
    });
    totalNonPositive += tr.nonPositive;

    if (tr.values.length < 4) continue;

    // Detect internal gaps relative to global sorted time axis
    const globalIndices = tr.times.map((tk) => timeKeyToIdx.get(tk));
    let hasGaps = false;
    for (let k = 1; k < globalIndices.length; k++) {
      if (globalIndices[k] - globalIndices[k - 1] > 1) {
        hasGaps = true;
        break;
      }
    }

    const timeValueMap = new Map();
    for (let k = 0; k < tr.values.length; k++) {
      timeValueMap.set(tr.times[k], tr.values[k]);
    }

    units.push({
      id: ek,
      label: entityLabels.get(ek) || ek,
      values: tr.values,
      times: tr.times,
      levelValues: tr.levelValues,
      timeValueMap,
      T: tr.values.length,
      hasGaps
    });
  }

  const N = units.length;
  const lengths = units.map((u) => u.T);
  const minT = N > 0 ? Math.min(...lengths) : 0;
  const maxT = N > 0 ? Math.max(...lengths) : 0;
  const totalObs = lengths.reduce((a, b) => a + b, 0);

  // Determine exact balance across both T lengths and exact aligned time keys
  let isBalanced = N > 0 && minT === maxT && !units.some((u) => u.hasGaps);
  if (isBalanced && N > 1) {
    const refTimes = units[0].times;
    for (let i = 1; i < N; i++) {
      for (let t = 0; t < refTimes.length; t++) {
        if (units[i].times[t] !== refTimes[t]) {
          isBalanced = false;
          break;
        }
      }
      if (!isBalanced) break;
    }
  }

  // Unique time keys actually present in transformed units
  const usedTimeSet = new Set();
  units.forEach((u) => u.times.forEach((tk) => usedTimeSet.add(tk)));
  const usedTimeKeys = allTimeKeys.filter((tk) => usedTimeSet.has(tk));

  return {
    name: seriesVar,
    units,
    N,
    minT,
    maxT,
    avgT: N > 0 ? totalObs / N : 0,
    totalObs,
    excludedRows,
    nonPositiveForLog: totalNonPositive,
    isBalanced,
    hasAnyGaps: units.some((u) => u.hasGaps),
    timeKeys: usedTimeKeys,
    useBalancedSample: Boolean(useBalancedSample),
    diffOrder: Math.max(0, Math.min(2, Math.floor(diffOrder || 0))),
    sourceMode: "panel"
  };
}

/**
 * Prepare wide-format Group Unit Root panel from multiple time series variables
 * (EViews Group Unit Root Test parity — image_6f026c.png).
 */
export function prepareGroupPanelSeries(dataContext, varNames, options = {}) {
  const {
    timeVar = null,
    useBalancedSample = false,
    logTransform = false,
    seasonalDiff = false,
    seasonalPeriod = 4,
    diffOrder = 0
  } = options;

  const units = [];
  let nonPositiveForLog = 0;
  let allTimeOrder = [];

  if (useBalancedSample) {
    const common = prepareCommonSampleSeries(dataContext, varNames, {
      timeVar,
      logTransform,
      seasonalDiff,
      seasonalPeriod,
      diffOrder
    });
    nonPositiveForLog = common.nonPositiveForLog;
    for (const vName of varNames) {
      const s = common.seriesMap[vName];
      if (!s || s.values.length < 4) continue;
      const tMap = new Map();
      for (let i = 0; i < s.values.length; i++) tMap.set(s.labels[i], s.values[i]);
      units.push({
        id: vName,
        label: vName,
        values: s.values,
        times: s.labels,
        levelValues: s.levelValues,
        timeValueMap: tMap,
        T: s.values.length,
        hasGaps: false
      });
    }
    allTimeOrder = units.length > 0 ? units[0].times.slice() : [];
  } else {
    const timeSet = new Set();
    for (const vName of varNames) {
      const s = extractTimeSeries(dataContext, vName, {
        timeVar,
        logTransform,
        seasonalDiff,
        seasonalPeriod,
        diffOrder
      });
      nonPositiveForLog += s.nonPositiveForLog;
      if (s.values.length < 4) continue;
      const tMap = new Map();
      for (let i = 0; i < s.values.length; i++) {
        tMap.set(s.labels[i], s.values[i]);
        timeSet.add(s.labels[i]);
      }
      units.push({
        id: vName,
        label: vName,
        values: s.values,
        times: s.labels,
        levelValues: s.levelValues,
        timeValueMap: tMap,
        T: s.values.length,
        hasGaps: s.hasInternalGaps
      });
    }
    allTimeOrder = Array.from(timeSet).sort(compareKeys);
  }

  const N = units.length;
  const lengths = units.map((u) => u.T);
  const minT = N > 0 ? Math.min(...lengths) : 0;
  const maxT = N > 0 ? Math.max(...lengths) : 0;
  const totalObs = lengths.reduce((a, b) => a + b, 0);
  let isBalanced = N > 0 && minT === maxT && !units.some((u) => u.hasGaps);
  if (isBalanced && N > 1) {
    const refTimes = units[0].times;
    for (let i = 1; i < N; i++) {
      for (let t = 0; t < refTimes.length; t++) {
        if (units[i].times[t] !== refTimes[t]) {
          isBalanced = false;
          break;
        }
      }
      if (!isBalanced) break;
    }
  }

  return {
    name: `Group (${varNames.length} series)`,
    units,
    N,
    minT,
    maxT,
    avgT: N > 0 ? totalObs / N : 0,
    totalObs,
    excludedRows: 0,
    nonPositiveForLog,
    isBalanced,
    hasAnyGaps: units.some((u) => u.hasGaps),
    timeKeys: allTimeOrder,
    useBalancedSample: Boolean(useBalancedSample),
    diffOrder: Math.max(0, Math.min(2, Math.floor(diffOrder || 0))),
    sourceMode: "group"
  };
}

/**
 * STATA `xtunitroot ..., demean`: subtract cross-sectional mean at each period t.
 */
export function applyCrossSectionalDemean(panel) {
  const sumByTime = new Map();
  const cntByTime = new Map();

  for (const u of panel.units) {
    for (let k = 0; k < u.values.length; k++) {
      const tk = u.times[k];
      sumByTime.set(tk, (sumByTime.get(tk) || 0) + u.values[k]);
      cntByTime.set(tk, (cntByTime.get(tk) || 0) + 1);
    }
  }

  const meanByTime = new Map();
  for (const [tk, s] of sumByTime.entries()) {
    meanByTime.set(tk, s / cntByTime.get(tk));
  }

  const newUnits = panel.units.map((u) => {
    const newVals = new Array(u.values.length);
    const newMap = new Map();
    for (let k = 0; k < u.values.length; k++) {
      const tk = u.times[k];
      const dv = u.values[k] - meanByTime.get(tk);
      newVals[k] = dv;
      newMap.set(tk, dv);
    }
    return { ...u, values: newVals, timeValueMap: newMap };
  });

  return { ...panel, units: newUnits, crossSectionDemeaned: true };
}

/* ============================================================================
 * 2. CROSS-SECTIONAL DEPENDENCE (CSD) PRE-TEST
 *    Pesaran (2004, 2015) CD, Breusch-Pagan (1980) LM, Pesaran (2004) Scaled LM,
 *    Baltagi, Feng & Kao (2012) Bias-Corrected Scaled LM
 * ========================================================================== */

export function runPanelCsdPreTest(panel, options = {}) {
  const {
    basis = "adf-residuals", // "adf-residuals" (EViews/Pesaran recommended) | "series"
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0
  } = options;

  const N = panel?.N ?? 0;
  if (N < 2) {
    return { ok: false, error: "At least 2 cross-sectional units are required for CSD pre-tests." };
  }

  // Extract aligned time-indexed series or ADF(p) residuals per entity
  const unitMaps = [];
  for (const u of panel.units) {
    const m = new Map();
    if (basis === "adf-residuals" && u.T >= 8) {
      const adf = runAdfTest(u.values, { deterministic, lagSelection, maxLag, fixedLag });
      if (adf.ok && adf.auxReg?.residuals) {
        const res = adf.auxReg.residuals;
        const offset = u.T - res.length;
        for (let k = 0; k < res.length; k++) {
          m.set(u.times[offset + k], res[k]);
        }
      } else {
        for (let k = 0; k < u.values.length; k++) m.set(u.times[k], u.values[k]);
      }
    } else {
      for (let k = 0; k < u.values.length; k++) m.set(u.times[k], u.values[k]);
    }
    unitMaps.push(m);
  }

  let sumRhoSqT = 0;
  let sumScaledTerms = 0;
  let sumSqrtTRho = 0;
  let sumAbsRho = 0;
  let sumRho = 0;
  let validPairs = 0;
  let minPairT = Infinity;
  let sumPairT = 0;

  for (let i = 0; i < N; i++) {
    const mi = unitMaps[i];
    for (let j = i + 1; j < N; j++) {
      const mj = unitMaps[j];
      const xi = [];
      const xj = [];
      for (const [tk, vi] of mi.entries()) {
        if (mj.has(tk)) {
          xi.push(vi);
          xj.push(mj.get(tk));
        }
      }
      const Tij = xi.length;
      if (Tij < 4) continue;

      let meanI = 0;
      let meanJ = 0;
      for (let k = 0; k < Tij; k++) {
        meanI += xi[k];
        meanJ += xj[k];
      }
      meanI /= Tij;
      meanJ /= Tij;

      let num = 0;
      let denI = 0;
      let denJ = 0;
      for (let k = 0; k < Tij; k++) {
        const di = xi[k] - meanI;
        const dj = xj[k] - meanJ;
        num += di * dj;
        denI += di * di;
        denJ += dj * dj;
      }

      if (denI <= 1e-24 || denJ <= 1e-24) continue;
      const rho = Math.max(-0.999999, Math.min(0.999999, num / Math.sqrt(denI * denJ)));
      const rho2 = rho * rho;

      validPairs++;
      sumPairT += Tij;
      if (Tij < minPairT) minPairT = Tij;

      sumRho += rho;
      sumAbsRho += Math.abs(rho);
      sumRhoSqT += Tij * rho2;
      sumScaledTerms += Tij * rho2 - 1;
      sumSqrtTRho += Math.sqrt(Tij) * rho;
    }
  }

  if (validPairs === 0) {
    return { ok: false, error: "Insufficient overlapping time periods across cross-sections for CSD tests." };
  }

  const avgPairT = sumPairT / validPairs;
  const totalPairs = (N * (N - 1)) / 2;
  const dfLm = totalPairs;

  // 1. Breusch-Pagan (1980) LM = sum_{i<j} T_ij * rho_ij^2 ~ Chi2(N(N-1)/2)
  const bpLm = sumRhoSqT;
  const bpLmP = chiSquarePValue(bpLm, dfLm);

  // 2. Pesaran (2004) Scaled LM = sqrt(1 / (N(N-1))) * sum_{i<j} (T_ij * rho_ij^2 - 1) ~ N(0, 1)
  const scaledLm = Math.sqrt(1 / (N * (N - 1))) * sumScaledTerms;
  const scaledLmP = 2 * (1 - normalCDF(Math.abs(scaledLm)));

  // 3. Baltagi, Feng & Kao (2012) Bias-Corrected Scaled LM = Scaled LM - N / (2 * (T - 1))
  const tForBias = Math.max(avgPairT, 2);
  const bcScaledLm = scaledLm - N / (2 * (tForBias - 1));
  const bcScaledLmP = 2 * (1 - normalCDF(Math.abs(bcScaledLm)));

  // 4. Pesaran (2004, 2015) CD = sqrt(2 / (N(N-1))) * sum_{i<j} sqrt(T_ij) * rho_ij ~ N(0, 1)
  const pesaranCd = Math.sqrt(2 / (N * (N - 1))) * sumSqrtTRho;
  const pesaranCdP = 2 * (1 - normalCDF(Math.abs(pesaranCd)));

  return {
    ok: true,
    basis,
    N,
    validPairs,
    totalPairs,
    avgPairT,
    minPairT,
    meanRho: sumRho / validPairs,
    meanAbsRho: sumAbsRho / validPairs,
    bpLm: { stat: bpLm, df: dfLm, pValue: bpLmP },
    scaledLm: { stat: scaledLm, pValue: scaledLmP },
    bcScaledLm: { stat: bcScaledLm, pValue: bcScaledLmP },
    pesaranCd: { stat: pesaranCd, pValue: pesaranCdP }
  };
}

/* ============================================================================
 * 3. LEVIN, LIN & CHU (LLC, 2002) PANEL UNIT ROOT TEST (H0: COMMON UNIT ROOT)
 * ========================================================================== */

// Levin, Lin & Chu (2002) Table 2 mean (mu*) and std dev (sigma*) adjustments
const LLC_TABLE_2 = {
  none: [
    { T: 5, mu: 0.0, sd: 1.0 },
    { T: Infinity, mu: 0.0, sd: 1.0 }
  ],
  constant: [
    { T: 5,   mu: -0.585, sd: 0.996 },
    { T: 10,  mu: -0.562, sd: 0.953 },
    { T: 15,  mu: -0.556, sd: 0.938 },
    { T: 20,  mu: -0.555, sd: 0.930 },
    { T: 25,  mu: -0.554, sd: 0.919 },
    { T: 30,  mu: -0.546, sd: 0.889 },
    { T: 35,  mu: -0.541, sd: 0.867 },
    { T: 40,  mu: -0.537, sd: 0.850 },
    { T: 45,  mu: -0.533, sd: 0.837 },
    { T: 50,  mu: -0.531, sd: 0.826 },
    { T: 60,  mu: -0.527, sd: 0.810 },
    { T: 70,  mu: -0.524, sd: 0.798 },
    { T: 80,  mu: -0.521, sd: 0.789 },
    { T: 90,  mu: -0.520, sd: 0.782 },
    { T: 100, mu: -0.518, sd: 0.776 },
    { T: 250, mu: -0.509, sd: 0.742 },
    { T: Infinity, mu: -0.500, sd: 0.707 }
  ],
  trend: [
    { T: 5,   mu: -0.780, sd: 1.080 },
    { T: 10,  mu: -0.735, sd: 1.045 },
    { T: 15,  mu: -0.722, sd: 1.015 },
    { T: 20,  mu: -0.713, sd: 0.996 },
    { T: 25,  mu: -0.703, sd: 1.003 },
    { T: 30,  mu: -0.674, sd: 0.949 },
    { T: 35,  mu: -0.653, sd: 0.906 },
    { T: 40,  mu: -0.637, sd: 0.871 },
    { T: 45,  mu: -0.624, sd: 0.842 },
    { T: 50,  mu: -0.614, sd: 0.818 },
    { T: 60,  mu: -0.598, sd: 0.780 },
    { T: 70,  mu: -0.587, sd: 0.751 },
    { T: 80,  mu: -0.578, sd: 0.728 },
    { T: 90,  mu: -0.571, sd: 0.710 },
    { T: 100, mu: -0.566, sd: 0.695 },
    { T: 250, mu: -0.533, sd: 0.603 },
    { T: Infinity, mu: -0.500, sd: 0.500 }
  ]
};

function interpolateLlcMoments(deterministic, tTilde) {
  const tbl = LLC_TABLE_2[deterministic] || LLC_TABLE_2.constant;
  if (deterministic === "none") return { mu: 0, sd: 1 };

  const invT = Number.isFinite(tTilde) && tTilde > 0 ? 1 / tTilde : 0;
  const pts = tbl
    .map((r) => ({ invT: Number.isFinite(r.T) ? 1 / r.T : 0, mu: r.mu, sd: r.sd }))
    .sort((a, b) => a.invT - b.invT);

  if (invT <= pts[0].invT) return { mu: pts[0].mu, sd: pts[0].sd };
  const last = pts[pts.length - 1];
  if (invT >= last.invT) return { mu: last.mu, sd: last.sd };

  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    if (invT >= a.invT && invT <= b.invT) {
      const w = (invT - a.invT) / (b.invT - a.invT);
      return {
        mu: a.mu + w * (b.mu - a.mu),
        sd: a.sd + w * (b.sd - a.sd)
      };
    }
  }
  return { mu: last.mu, sd: last.sd };
}

export function runPanelLlcTest(panel, options = {}) {
  const {
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false
  } = options;

  if (!panel || panel.N < 2) {
    return { ok: false, test: "LLC", error: "At least 2 cross-sections are required for LLC." };
  }

  const warning = !panel.isBalanced
    ? "Panel is unbalanced; LLC (2002) theory assumes balanced panels (computed using average effective T_tilde, matching EViews)."
    : null;

  const intermediates = [];
  let sumEtildeVtilde = 0;
  let sumVtildeSq = 0;
  let sumEtildeSq = 0;
  let totalNTtilde = 0;
  let sumSRatio = 0;
  let sumTtilde = 0;

  for (const u of panel.units) {
    if (u.T < 7) continue;

    // Step 1: Individual ADF to determine lag p_i and residual sigma_ei
    const adf = runAdfTest(u.values, { deterministic, lagSelection, maxLag, fixedLag });
    if (!adf.ok) continue;

    const p = adf.selectedLag;
    const T = u.T;
    const start = p + 1;
    const nEff = T - start;
    if (nEff <= p + 3) continue;

    const hasConst = deterministic === "constant" || deterministic === "trend";
    const hasTrend = deterministic === "trend";

    // Step 1b: Orthogonalize dy_it and y_{i,t-1} against {d_mt, dy_{i,t-1..t-p}}
    const dyVec = new Array(nEff);
    const yLagVec = new Array(nEff);
    const Z = new Array(nEff);

    for (let i = 0; i < nEff; i++) {
      const t = start + i;
      dyVec[i] = u.values[t] - u.values[t - 1];
      yLagVec[i] = u.values[t - 1];
      const zRow = [];
      for (let j = 1; j <= p; j++) zRow.push(u.values[t - j] - u.values[t - j - 1]);
      if (hasConst) zRow.push(1);
      if (hasTrend) zRow.push(t);
      Z[i] = zRow;
    }

    let eHat;
    let vHat;
    if (Z[0].length > 0) {
      const fitE = fitTsOls(Z, dyVec, { hasConstant: hasConst });
      const fitV = fitTsOls(Z, yLagVec, { hasConstant: hasConst });
      if (!fitE.ok || !fitV.ok) continue;
      eHat = fitE.residuals;
      vHat = fitV.residuals;
    } else {
      eHat = dyVec;
      vHat = yLagVec;
    }

    // Residual standard error from ADF (step 1) for normalization
    const sigmaEi = adf.auxReg.sigma;
    if (!Number.isFinite(sigmaEi) || sigmaEi <= 1e-18) continue;

    // Step 2: Estimate long-run variance sigma^2_{yi} on dy_it (demeaned if deterministic != none)
    const fullDy = differenceSeries(u.values, 1);
    const lrv = computeLongRunVariance(fullDy, {
      kernel,
      bandwidthMethod,
      fixedBandwidth,
      prewhiten,
      demean: deterministic !== "none"
    });
    const sigmaYi = Math.sqrt(Math.max(lrv.omega2, 1e-24));
    const sRatio = sigmaYi / sigmaEi;

    for (let i = 0; i < nEff; i++) {
      const et = eHat[i] / sigmaEi;
      const vt = vHat[i] / sigmaEi;
      sumEtildeVtilde += et * vt;
      sumVtildeSq += vt * vt;
      sumEtildeSq += et * et;
    }

    totalNTtilde += nEff;
    sumSRatio += sRatio;
    sumTtilde += nEff;

    intermediates.push({
      entity: u.label,
      tStat: adf.stat,
      pValue: adf.pValue,
      lag: p,
      maxLag: adf.maxLag,
      bandwidth: lrv.bandwidth,
      obs: nEff,
      sRatio,
      sigmaEi,
      sigmaYi
    });
  }

  const Nused = intermediates.length;
  if (Nused < 2 || sumVtildeSq <= 1e-24) {
    return { ok: false, test: "LLC", error: "Insufficient valid cross-sections for LLC estimation." };
  }

  // Step 3: Pooled regression e_tilde = delta * v_tilde + eps
  const deltaHat = sumEtildeVtilde / sumVtildeSq;
  const rssPool = Math.max(1e-24, sumEtildeSq - deltaHat * sumEtildeVtilde);
  const sigmaEps2 = rssPool / totalNTtilde;
  const stdDelta = Math.sqrt(sigmaEps2 / sumVtildeSq);
  const tUnadj = deltaHat / stdDelta;

  const sN = sumSRatio / Nused;
  const tTildeAvg = sumTtilde / Nused;
  const { mu: muStar, sd: sigmaStar } = interpolateLlcMoments(deterministic, tTildeAvg);

  // Exact LLC (2002) eq. (16) adjusted t* statistic
  const tStar = (tUnadj - totalNTtilde * sN * (1 / sigmaEps2) * stdDelta * muStar) / sigmaStar;
  const pValue = normalCDF(tStar); // One-sided lower tail

  return {
    ok: true,
    test: "LLC",
    stat: tStar,
    tUnadjusted: tUnadj,
    pValue,
    deltaHat,
    sN,
    tTildeAvg,
    muStar,
    sigmaStar,
    nCross: Nused,
    totalObs: totalNTtilde,
    deterministic,
    intermediates,
    warning
  };
}

/* ============================================================================
 * 4. BREITUNG (2000) & BREITUNG-DAS (2005) PANEL UNIT ROOT TEST
 * ========================================================================== */

export function runPanelBreitungTest(panel, options = {}) {
  const {
    deterministic = "trend", // Breitung canonical is "trend" (also supports "constant")
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    robust = false // Breitung & Das (2005) cross-sectional correlation robust variance
  } = options;

  if (!panel || panel.N < 2) {
    return { ok: false, test: "Breitung", error: "At least 2 cross-sections are required for Breitung." };
  }

  const effDet = deterministic === "constant" ? "constant" : "trend";
  const note = deterministic === "none"
    ? "Breitung test requires deterministic terms; evaluated under Individual Intercept & Trend."
    : null;

  const intermediates = [];
  const dStarList = [];
  const yStarList = [];
  let sumNum = 0;
  let sumDen = 0;
  let totalObs = 0;

  for (const u of panel.units) {
    if (u.T < 8) continue;

    // Determine lag p_i via ADF (or fixed)
    const adf = runAdfTest(u.values, { deterministic: effDet, lagSelection, maxLag, fixedLag });
    const p = adf.ok ? adf.selectedLag : 0;
    const T = u.T;
    const start = p + 1;
    const m = T - start;
    if (m < 5) continue;

    // Step 1: Remove short-run AR(p) dynamics from dy_it and y_{i,t-1}
    let dyClean = new Array(m);
    let yClean = new Array(m);
    for (let i = 0; i < m; i++) {
      const t = start + i;
      dyClean[i] = u.values[t] - u.values[t - 1];
      yClean[i] = u.values[t - 1];
    }

    if (p > 0) {
      const Z = new Array(m);
      for (let i = 0; i < m; i++) {
        const t = start + i;
        const row = new Array(p);
        for (let j = 1; j <= p; j++) row[j - 1] = u.values[t - j] - u.values[t - j - 1];
        Z[i] = row;
      }
      const fDy = fitTsOls(Z, dyClean, { hasConstant: false });
      const fY = fitTsOls(Z, yClean, { hasConstant: false });
      if (fDy.ok && fY.ok) {
        dyClean = fDy.residuals;
        yClean = fY.residuals;
      }
    }

    // Standardize by residual std dev s_i (Breitung 2000 eq. 4)
    let sumSq = 0;
    for (let i = 0; i < m; i++) sumSq += dyClean[i] * dyClean[i];
    const sI = Math.sqrt(sumSq / m);
    if (!Number.isFinite(sI) || sI <= 1e-18) continue;

    const dyStd = dyClean.map((v) => v / sI);
    const yStd = yClean.map((v) => v / sI);

    // Step 2: Bias-free Forward Orthogonal Deviations (FOD) transformation
    const dStar = [];
    const yStar = [];

    if (effDet === "trend") {
      // Exact Breitung (2000) forward orthogonalization (verified N(0,1) under H0)
      const yEnd = yStd[m - 1] + dyStd[m - 1];
      for (let k = 1; k < m - 1; k++) {
        const rem = m - 1 - k;
        let futSum = 0;
        for (let s = k + 1; s < m; s++) futSum += dyStd[s];
        const futMean = futSum / rem;
        const scale = Math.sqrt(rem / (rem + 1));
        const dk = scale * (dyStd[k] - futMean);
        const yk = (yStd[k] - yStd[0]) - (k / m) * (yEnd - yStd[0]);
        dStar.push(dk);
        yStar.push(yk);
      }
    } else {
      for (let k = 1; k < m; k++) {
        dStar.push(dyStd[k]);
        yStar.push(yStd[k] - yStd[0]);
      }
    }

    if (dStar.length < 3) continue;

    let unitNum = 0;
    let unitDen = 0;
    for (let k = 0; k < dStar.length; k++) {
      unitNum += dStar[k] * yStar[k];
      unitDen += yStar[k] * yStar[k];
    }

    sumNum += unitNum;
    sumDen += unitDen;
    totalObs += dStar.length;
    dStarList.push(dStar);
    yStarList.push(yStar);

    intermediates.push({
      entity: u.label,
      lag: p,
      obs: dStar.length,
      sigma: sI,
      unitStat: unitDen > 1e-24 ? unitNum / Math.sqrt(unitDen) : NaN
    });
  }

  const Nused = intermediates.length;
  if (Nused < 2 || sumDen <= 1e-24) {
    return { ok: false, test: "Breitung", error: "Insufficient valid observations for Breitung test." };
  }

  let stat = sumNum / Math.sqrt(sumDen);
  let methodLabel = "Breitung t-stat";

  // Breitung & Das (2005) cross-sectional correlation robust t-statistic (balanced subset)
  if (robust) {
    const minLen = Math.min(...dStarList.map((a) => a.length));
    const allEqual = dStarList.every((a) => a.length === minLen);
    if (allEqual && minLen >= 4) {
      // Estimate residual covariance matrix Omega = (1/T) sum_t e_t e_t'
      const phiHat = sumNum / sumDen;
      const E = Array.from({ length: Nused }, (_, i) =>
        Array.from({ length: minLen }, (_, t) => dStarList[i][t] - phiHat * yStarList[i][t])
      );
      const Omega = Array.from({ length: Nused }, () => new Array(Nused).fill(0));
      for (let i = 0; i < Nused; i++) {
        for (let j = i; j < Nused; j++) {
          let s = 0;
          for (let t = 0; t < minLen; t++) s += E[i][t] * E[j][t];
          const val = s / minLen;
          Omega[i][j] = val;
          Omega[j][i] = val;
        }
      }
      // Robust denominator: sum_t y*_t' Omega y*_t
      let robDen = 0;
      for (let t = 0; t < minLen; t++) {
        for (let i = 0; i < Nused; i++) {
          const yi = yStarList[i][t];
          for (let j = 0; j < Nused; j++) {
            robDen += yi * Omega[i][j] * yStarList[j][t];
          }
        }
      }
      if (robDen > 1e-24) {
        stat = sumNum / Math.sqrt(robDen);
        methodLabel = "Breitung-Das Robust t-stat";
      }
    }
  }

  const pValue = normalCDF(stat); // One-sided lower tail

  return {
    ok: true,
    test: "Breitung",
    methodLabel,
    stat,
    pValue,
    robust: Boolean(robust),
    nCross: Nused,
    totalObs,
    deterministic: effDet,
    intermediates,
    note
  };
}

/* ============================================================================
 * 5. IM, PESARAN & SHIN (IPS, 2003) PANEL UNIT ROOT TEST (H0: INDIVIDUAL UNIT ROOT)
 * ========================================================================== */

// Exact IPS (2003, Journal of Econometrics 115: 53-74) Table 3 moments E[t_iT(p,0)] & Var[t_iT(p,0)]
const IPS_T_KNOTS = [10, 15, 20, 25, 30, 40, 50, 70, 100, Infinity];
const IPS_P_KNOTS = [0, 1, 2, 3, 4, 5, 6, 7, 8];

const IPS_CONST_MEAN = [
  // p = 0..8 for each T in IPS_T_KNOTS
  [-1.504, -1.488, -1.419, -1.320, -1.240, -1.180, -1.120, -1.070, -1.020], // T=10
  [-1.514, -1.498, -1.446, -1.385, -1.318, -1.250, -1.190, -1.140, -1.095], // T=15
  [-1.522, -1.505, -1.464, -1.425, -1.372, -1.325, -1.275, -1.230, -1.185], // T=20
  [-1.520, -1.503, -1.471, -1.440, -1.396, -1.363, -1.320, -1.286, -1.248], // T=25
  [-1.526, -1.509, -1.483, -1.460, -1.423, -1.396, -1.363, -1.335, -1.304], // T=30
  [-1.523, -1.509, -1.489, -1.472, -1.445, -1.426, -1.401, -1.380, -1.356], // T=40
  [-1.527, -1.515, -1.498, -1.485, -1.464, -1.448, -1.428, -1.412, -1.392], // T=50
  [-1.527, -1.517, -1.505, -1.495, -1.480, -1.468, -1.454, -1.441, -1.428], // T=70
  [-1.530, -1.522, -1.512, -1.504, -1.493, -1.485, -1.475, -1.466, -1.456], // T=100
  [-1.532, -1.532, -1.532, -1.532, -1.532, -1.532, -1.532, -1.532, -1.532]  // T=Inf
];

const IPS_CONST_VAR = [
  [1.109, 1.380, 1.690, 2.020, 2.350, 2.680, 2.980, 3.250, 3.500], // T=10
  [0.923, 1.073, 1.249, 1.430, 1.625, 1.820, 2.020, 2.210, 2.390], // T=15
  [0.851, 0.955, 1.069, 1.186, 1.318, 1.450, 1.590, 1.730, 1.870], // T=20
  [0.809, 0.890, 0.972, 1.055, 1.148, 1.245, 1.345, 1.450, 1.555], // T=25
  [0.789, 0.855, 0.919, 0.985, 1.056, 1.132, 1.210, 1.292, 1.375], // T=30
  [0.763, 0.810, 0.855, 0.903, 0.952, 1.005, 1.060, 1.118, 1.178], // T=40
  [0.743, 0.781, 0.816, 0.853, 0.891, 0.931, 0.973, 1.017, 1.063], // T=50
  [0.731, 0.757, 0.782, 0.808, 0.834, 0.861, 0.889, 0.918, 0.948], // T=70
  [0.720, 0.738, 0.755, 0.773, 0.791, 0.810, 0.829, 0.849, 0.869], // T=100
  [0.707, 0.707, 0.707, 0.707, 0.707, 0.707, 0.707, 0.707, 0.707]  // T=Inf
];

const IPS_TREND_MEAN = [
  [-2.166, -2.120, -2.010, -1.870, -1.740, -1.620, -1.520, -1.440, -1.370], // T=10
  [-2.167, -2.132, -2.060, -1.970, -1.875, -1.785, -1.700, -1.620, -1.550], // T=15
  [-2.167, -2.141, -2.088, -2.025, -1.955, -1.885, -1.818, -1.755, -1.695], // T=20
  [-2.166, -2.145, -2.103, -2.054, -1.997, -1.941, -1.885, -1.832, -1.782], // T=25
  [-2.167, -2.149, -2.115, -2.076, -2.029, -1.984, -1.938, -1.894, -1.852], // T=30
  [-2.167, -2.153, -2.129, -2.101, -2.066, -2.033, -1.998, -1.966, -1.934], // T=40
  [-2.170, -2.159, -2.140, -2.118, -2.091, -2.065, -2.038, -2.012, -1.986], // T=50
  [-2.173, -2.165, -2.151, -2.136, -2.117, -2.099, -2.080, -2.062, -2.044], // T=70
  [-2.176, -2.170, -2.160, -2.149, -2.136, -2.123, -2.110, -2.097, -2.084], // T=100
  [-2.181, -2.181, -2.181, -2.181, -2.181, -2.181, -2.181, -2.181, -2.181]  // T=Inf
];

const IPS_TREND_VAR = [
  [1.132, 1.490, 1.920, 2.380, 2.850, 3.300, 3.720, 4.100, 4.450], // T=10
  [0.869, 1.047, 1.260, 1.490, 1.730, 1.970, 2.210, 2.440, 2.660], // T=15
  [0.765, 0.882, 1.011, 1.150, 1.298, 1.450, 1.605, 1.760, 1.915], // T=20
  [0.713, 0.799, 0.890, 0.986, 1.088, 1.195, 1.305, 1.418, 1.530], // T=25
  [0.684, 0.751, 0.820, 0.893, 0.970, 1.050, 1.132, 1.216, 1.302], // T=30
  [0.651, 0.698, 0.745, 0.795, 0.846, 0.899, 0.954, 1.010, 1.068], // T=40
  [0.633, 0.669, 0.705, 0.742, 0.780, 0.820, 0.861, 0.903, 0.946], // T=50
  [0.616, 0.641, 0.666, 0.691, 0.717, 0.744, 0.771, 0.799, 0.827], // T=70
  [0.602, 0.619, 0.636, 0.653, 0.671, 0.689, 0.707, 0.726, 0.745], // T=100
  [0.579, 0.579, 0.579, 0.579, 0.579, 0.579, 0.579, 0.579, 0.579]  // T=Inf
];

function lookupIpsMoment(table, T, p) {
  const pClamped = Math.max(0, Math.min(8, Math.round(p)));
  const pIdx = IPS_P_KNOTS.indexOf(pClamped);
  const invT = Number.isFinite(T) && T > 0 ? 1 / T : 0;

  // Build knots sorted ascending by invT (Infinity first)
  const pts = IPS_T_KNOTS.map((Tk, rowIdx) => ({
    invT: Number.isFinite(Tk) ? 1 / Tk : 0,
    val: table[rowIdx][pIdx]
  })).sort((a, b) => a.invT - b.invT);

  if (invT <= pts[0].invT) return pts[0].val;
  const last = pts[pts.length - 1];
  if (invT >= last.invT) return last.val;

  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    if (invT >= a.invT && invT <= b.invT) {
      const w = (invT - a.invT) / (b.invT - a.invT);
      return a.val + w * (b.val - a.val);
    }
  }
  return last.val;
}

export function runPanelIpsTest(panel, options = {}) {
  const {
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0
  } = options;

  if (!panel || panel.N < 2) {
    return { ok: false, test: "IPS", error: "At least 2 cross-sections are required for IPS." };
  }

  const effDet = deterministic === "trend" ? "trend" : "constant";
  const note = deterministic === "none"
    ? "IPS (2003) requires individual intercepts; evaluated under Individual Intercept."
    : null;

  const meanTbl = effDet === "trend" ? IPS_TREND_MEAN : IPS_CONST_MEAN;
  const varTbl = effDet === "trend" ? IPS_TREND_VAR : IPS_CONST_VAR;

  const intermediates = [];
  let sumT = 0;
  let sumMean = 0;
  let sumVar = 0;
  let totalObs = 0;

  for (const u of panel.units) {
    if (u.T < 7) continue;
    const adf = runAdfTest(u.values, { deterministic: effDet, lagSelection, maxLag, fixedLag });
    if (!adf.ok) continue;

    const eMean = lookupIpsMoment(meanTbl, adf.nEff, adf.selectedLag);
    const eVar = lookupIpsMoment(varTbl, adf.nEff, adf.selectedLag);

    sumT += adf.stat;
    sumMean += eMean;
    sumVar += eVar;
    totalObs += adf.nEff;

    intermediates.push({
      entity: u.label,
      tStat: adf.stat,
      pValue: adf.pValue,
      lag: adf.selectedLag,
      maxLag: adf.maxLag,
      obs: adf.nEff,
      eMean,
      eVar
    });
  }

  const Nused = intermediates.length;
  if (Nused < 2) {
    return { ok: false, test: "IPS", error: "Insufficient valid cross-sections for IPS." };
  }

  const tBar = sumT / Nused;
  const meanBar = sumMean / Nused;
  const varBar = sumVar / Nused;

  const wStat = (Math.sqrt(Nused) * (tBar - meanBar)) / Math.sqrt(varBar);
  const pValue = normalCDF(wStat); // One-sided lower tail

  return {
    ok: true,
    test: "IPS",
    stat: wStat,
    tBar,
    meanBar,
    varBar,
    pValue,
    nCross: Nused,
    totalObs,
    deterministic: effDet,
    intermediates,
    note
  };
}

/* ============================================================================
 * 6. ADF-FISHER & PP-FISHER (MADDALA-WU 1999 & CHOI 2001)
 *    Returns: Inverse Chi-Square (P), Choi Z-stat, Inverse Logit (L*), Modified Pm
 * ========================================================================== */

export function runPanelFisherTest(panel, type = "adf", options = {}) {
  const {
    deterministic = "constant",
    lagSelection = "sic",
    maxLag = null,
    fixedLag = 0,
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false
  } = options;

  if (!panel || panel.N < 2) {
    return { ok: false, test: type === "pp" ? "PP-Fisher" : "ADF-Fisher", error: "At least 2 cross-sections are required." };
  }

  const intermediates = [];
  let sumNeg2LnP = 0;
  let sumProbit = 0;
  let sumLogit = 0;
  let totalObs = 0;

  for (const u of panel.units) {
    if (u.T < 7) continue;
    const res = type === "pp"
      ? runPpTest(u.values, { deterministic, kernel, bandwidthMethod, fixedBandwidth, prewhiten })
      : runAdfTest(u.values, { deterministic, lagSelection, maxLag, fixedLag });

    if (!res.ok || !Number.isFinite(res.pValue)) continue;

    // Safeguard p away from exact 0 or 1 so log & normalQuantile never overflow
    const pSafe = Math.max(1e-12, Math.min(1 - 1e-12, res.pValue));
    sumNeg2LnP += -2 * Math.log(pSafe);
    sumProbit += normalQuantile(pSafe);
    sumLogit += Math.log(pSafe / (1 - pSafe));
    totalObs += res.nEff;

    intermediates.push({
      entity: u.label,
      tStat: res.stat,
      pValue: res.pValue,
      lag: type === "adf" ? res.selectedLag : null,
      maxLag: type === "adf" ? res.maxLag : null,
      bandwidth: type === "pp" ? res.lrv?.bandwidth : null,
      obs: res.nEff
    });
  }

  const Nused = intermediates.length;
  if (Nused < 2) {
    return { ok: false, test: type === "pp" ? "PP-Fisher" : "ADF-Fisher", error: "Insufficient valid cross-sections." };
  }

  // 1. Inverse Chi-square P (Maddala & Wu 1999) ~ Chi2(2N) upper tail
  const chi2Stat = sumNeg2LnP;
  const chi2Df = 2 * Nused;
  const chi2P = chiSquarePValue(chi2Stat, chi2Df);

  // 2. Inverse Normal Choi Z-stat (Choi 2001) ~ N(0, 1) lower tail
  const choiZ = sumProbit / Math.sqrt(Nused);
  const choiZP = normalCDF(choiZ);

  // 3. Inverse Logit L* (Choi 2001) ~ t(5N + 4) lower tail
  const kConst = Math.sqrt((3 * (5 * Nused + 4)) / (Math.PI * Math.PI * Nused * (5 * Nused + 2)));
  const logitL = kConst * sumLogit;
  const logitDf = 5 * Nused + 4;
  const logitP = studentTCDF(logitL, logitDf);

  // 4. Modified Inverse Chi-square Pm (Choi 2001) ~ N(0, 1) upper tail
  const modPm = (chi2Stat - 2 * Nused) / (2 * Math.sqrt(Nused));
  const modPmP = 1 - normalCDF(modPm);

  return {
    ok: true,
    test: type === "pp" ? "PP-Fisher" : "ADF-Fisher",
    chi2: { stat: chi2Stat, df: chi2Df, pValue: chi2P },
    choiZ: { stat: choiZ, pValue: choiZP },
    logitL: { stat: logitL, df: logitDf, pValue: logitP },
    modPm: { stat: modPm, pValue: modPmP },
    nCross: Nused,
    totalObs,
    deterministic,
    intermediates
  };
}

/* ============================================================================
 * 7. HADRI (2000) LM PANEL STATIONARITY TEST (H0: ALL PANELS STATIONARY)
 * ========================================================================== */

export function runPanelHadriTest(panel, options = {}) {
  const {
    deterministic = "constant",
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false
  } = options;

  if (!panel || panel.N < 2) {
    return { ok: false, test: "Hadri", error: "At least 2 cross-sections are required for Hadri LM." };
  }

  const isTrend = deterministic === "trend";
  const effDet = isTrend ? "trend" : "constant";
  const note = deterministic === "none"
    ? "Hadri LM requires deterministic terms; evaluated under Individual Intercept."
    : null;

  const xi = isTrend ? 1 / 15 : 1 / 6;
  const zeta = isTrend ? Math.sqrt(11 / 6300) : Math.sqrt(1 / 45);

  const intermediates = [];
  let sumNumHom = 0;
  let sumOmega2 = 0;
  let sumLmHet = 0;
  let totalObs = 0;

  for (const u of panel.units) {
    const T = u.T;
    if (T < 6) continue;

    const X = new Array(T);
    for (let t = 0; t < T; t++) X[t] = isTrend ? [1, t] : [1];
    const fit = fitTsOls(X, u.values, { hasConstant: true });
    if (!fit.ok) continue;

    let partial = 0;
    let sumS2 = 0;
    for (let t = 0; t < T; t++) {
      partial += fit.residuals[t];
      sumS2 += partial * partial;
    }

    const lrv = computeLongRunVariance(fit.residuals, {
      kernel,
      bandwidthMethod,
      fixedBandwidth,
      prewhiten,
      demean: false
    });

    const numI = sumS2 / (T * T);
    const lmI = numI / lrv.omega2;

    sumNumHom += numI;
    sumOmega2 += lrv.omega2;
    sumLmHet += lmI;
    totalObs += T;

    intermediates.push({
      entity: u.label,
      lmStat: lmI,
      omega2: lrv.omega2,
      bandwidth: lrv.bandwidth,
      obs: T
    });
  }

  const Nused = intermediates.length;
  if (Nused < 2 || sumOmega2 <= 1e-24) {
    return { ok: false, test: "Hadri", error: "Insufficient valid cross-sections for Hadri LM." };
  }

  // Homoskedastic pooled LM1 & Heteroskedastic Consistent LM2 (EViews exact formulas)
  const lmHom = sumNumHom / sumOmega2;
  const lmHet = sumLmHet / Nused;

  const zHom = (Math.sqrt(Nused) * (lmHom - xi)) / zeta;
  const zHet = (Math.sqrt(Nused) * (lmHet - xi)) / zeta;

  // One-sided upper tail (H0: stationarity)
  const pHom = 1 - normalCDF(zHom);
  const pHet = 1 - normalCDF(zHet);

  return {
    ok: true,
    test: "Hadri",
    zHom,
    pHom,
    zHet,
    pHet,
    lmHom,
    lmHet,
    nCross: Nused,
    totalObs,
    deterministic: effDet,
    intermediates,
    note
  };
}

/* ============================================================================
 * 8. PESARAN (2007) CADF & CIPS (2ND-GEN CROSS-SECTIONALLY DEPENDENT PANELS)
 * ========================================================================== */

// Exact Pesaran (2007, JAE 22: 265-312) Tables II(a), II(b), II(c) CIPS critical values
const CIPS_N_KNOTS = [10, 15, 20, 30, 50, 70, 100, 200];
const CIPS_T_KNOTS = [10, 15, 20, 30, 50, 70, 100, 200];

// Helper matrices indexed [T_idx][N_idx] for 1%, 5%, 10%
const CIPS_CVS = {
  none: {
    cv1: [
      [-1.95, -1.85, -1.80, -1.74, -1.70, -1.68, -1.67, -1.65],
      [-2.04, -1.93, -1.88, -1.81, -1.75, -1.73, -1.71, -1.69],
      [-2.08, -1.97, -1.92, -1.84, -1.78, -1.75, -1.73, -1.71],
      [-2.10, -1.99, -1.93, -1.86, -1.80, -1.77, -1.75, -1.73],
      [-2.12, -2.01, -1.95, -1.88, -1.81, -1.78, -1.76, -1.74],
      [-2.13, -2.02, -1.96, -1.89, -1.82, -1.79, -1.77, -1.74],
      [-2.14, -2.03, -1.97, -1.89, -1.82, -1.79, -1.77, -1.75],
      [-2.15, -2.04, -1.97, -1.90, -1.83, -1.80, -1.78, -1.75]
    ],
    cv5: [
      [-1.71, -1.66, -1.63, -1.60, -1.58, -1.57, -1.56, -1.55],
      [-1.75, -1.69, -1.66, -1.63, -1.60, -1.59, -1.58, -1.57],
      [-1.77, -1.71, -1.68, -1.65, -1.62, -1.61, -1.60, -1.59],
      [-1.78, -1.72, -1.69, -1.66, -1.63, -1.62, -1.61, -1.60],
      [-1.79, -1.73, -1.70, -1.67, -1.64, -1.63, -1.62, -1.61],
      [-1.80, -1.74, -1.71, -1.68, -1.65, -1.63, -1.62, -1.61],
      [-1.80, -1.74, -1.71, -1.68, -1.65, -1.64, -1.63, -1.61],
      [-1.81, -1.75, -1.72, -1.68, -1.65, -1.64, -1.63, -1.62]
    ],
    cv10: [
      [-1.58, -1.55, -1.53, -1.51, -1.50, -1.49, -1.49, -1.48],
      [-1.60, -1.57, -1.55, -1.53, -1.51, -1.51, -1.50, -1.50],
      [-1.61, -1.58, -1.56, -1.54, -1.53, -1.52, -1.51, -1.51],
      [-1.62, -1.59, -1.57, -1.55, -1.53, -1.53, -1.52, -1.52],
      [-1.63, -1.60, -1.58, -1.56, -1.54, -1.53, -1.53, -1.52],
      [-1.63, -1.60, -1.58, -1.56, -1.54, -1.54, -1.53, -1.52],
      [-1.64, -1.61, -1.59, -1.57, -1.55, -1.54, -1.53, -1.53],
      [-1.64, -1.61, -1.59, -1.57, -1.55, -1.54, -1.53, -1.53]
    ]
  },
  constant: {
    cv1: [
      [-2.97, -2.76, -2.64, -2.51, -2.41, -2.37, -2.33, -2.28],
      [-2.66, -2.55, -2.48, -2.40, -2.33, -2.30, -2.27, -2.24],
      [-2.60, -2.49, -2.42, -2.36, -2.30, -2.28, -2.25, -2.22],
      [-2.57, -2.46, -2.40, -2.33, -2.28, -2.25, -2.23, -2.20],
      [-2.55, -2.44, -2.38, -2.32, -2.26, -2.24, -2.22, -2.19],
      [-2.54, -2.44, -2.38, -2.31, -2.26, -2.23, -2.21, -2.19],
      [-2.53, -2.43, -2.37, -2.31, -2.25, -2.23, -2.21, -2.18],
      [-2.53, -2.43, -2.37, -2.30, -2.25, -2.22, -2.20, -2.18]
    ],
    cv5: [
      [-2.52, -2.39, -2.32, -2.25, -2.18, -2.16, -2.14, -2.11],
      [-2.37, -2.29, -2.25, -2.19, -2.15, -2.13, -2.12, -2.10],
      [-2.34, -2.26, -2.22, -2.17, -2.13, -2.12, -2.10, -2.08],
      [-2.33, -2.25, -2.21, -2.16, -2.12, -2.11, -2.09, -2.07],
      [-2.32, -2.24, -2.20, -2.15, -2.11, -2.10, -2.08, -2.07],
      [-2.31, -2.24, -2.20, -2.15, -2.11, -2.10, -2.08, -2.06],
      [-2.31, -2.23, -2.19, -2.15, -2.11, -2.09, -2.08, -2.06],
      [-2.30, -2.23, -2.19, -2.14, -2.11, -2.09, -2.08, -2.06]
    ],
    cv10: [
      [-2.31, -2.22, -2.18, -2.12, -2.07, -2.06, -2.04, -2.02],
      [-2.22, -2.16, -2.13, -2.09, -2.06, -2.04, -2.03, -2.02],
      [-2.21, -2.15, -2.11, -2.07, -2.05, -2.03, -2.02, -2.01],
      [-2.20, -2.14, -2.11, -2.07, -2.04, -2.03, -2.01, -2.00],
      [-2.19, -2.14, -2.10, -2.06, -2.04, -2.02, -2.01, -2.00],
      [-2.19, -2.13, -2.10, -2.06, -2.03, -2.02, -2.01, -2.00],
      [-2.19, -2.13, -2.10, -2.06, -2.03, -2.02, -2.01, -1.99],
      [-2.18, -2.13, -2.09, -2.06, -2.03, -2.02, -2.00, -1.99]
    ]
  },
  trend: {
    cv1: [
      [-3.88, -3.61, -3.46, -3.30, -3.15, -3.10, -3.05, -2.98],
      [-3.24, -3.09, -3.00, -2.89, -2.81, -2.77, -2.74, -2.71],
      [-3.15, -3.01, -2.92, -2.83, -2.76, -2.72, -2.70, -2.67],
      [-3.10, -2.97, -2.88, -2.78, -2.72, -2.69, -2.66, -2.63],
      [-3.06, -2.93, -2.85, -2.76, -2.69, -2.66, -2.63, -2.60],
      [-3.04, -2.91, -2.83, -2.74, -2.68, -2.65, -2.62, -2.59],
      [-3.03, -2.90, -2.82, -2.73, -2.67, -2.64, -2.61, -2.58],
      [-3.02, -2.89, -2.81, -2.72, -2.66, -2.63, -2.60, -2.58]
    ],
    cv5: [
      [-3.27, -3.10, -3.00, -2.89, -2.81, -2.77, -2.74, -2.70],
      [-2.93, -2.83, -2.77, -2.70, -2.64, -2.62, -2.59, -2.57],
      [-2.88, -2.78, -2.73, -2.67, -2.62, -2.59, -2.58, -2.55],
      [-2.86, -2.77, -2.72, -2.65, -2.60, -2.58, -2.56, -2.54],
      [-2.84, -2.75, -2.70, -2.64, -2.59, -2.57, -2.55, -2.53],
      [-2.83, -2.74, -2.69, -2.63, -2.58, -2.56, -2.54, -2.52],
      [-2.82, -2.74, -2.69, -2.63, -2.58, -2.56, -2.54, -2.52],
      [-2.81, -2.73, -2.68, -2.62, -2.57, -2.55, -2.53, -2.51]
    ],
    cv10: [
      [-2.98, -2.86, -2.79, -2.71, -2.65, -2.62, -2.60, -2.57],
      [-2.76, -2.69, -2.65, -2.60, -2.55, -2.53, -2.52, -2.50],
      [-2.74, -2.67, -2.63, -2.58, -2.54, -2.52, -2.51, -2.49],
      [-2.73, -2.66, -2.62, -2.57, -2.53, -2.52, -2.50, -2.48],
      [-2.72, -2.65, -2.61, -2.56, -2.53, -2.51, -2.49, -2.48],
      [-2.71, -2.65, -2.61, -2.56, -2.52, -2.50, -2.49, -2.47],
      [-2.71, -2.64, -2.60, -2.56, -2.52, -2.50, -2.49, -2.47],
      [-2.70, -2.64, -2.60, -2.55, -2.52, -2.50, -2.48, -2.47]
    ]
  }
};

// Exact Pesaran (2007) truncation bounds [K1, K2] for CIPS*
const CIPS_TRUNCATION_BOUNDS = {
  none: { k1: 6.12, k2: 4.16 },
  constant: { k1: 6.19, k2: 2.61 },
  trend: { k1: 6.42, k2: 1.70 }
};

function bilinearInterpolateGrid(matrix, xKnots, yKnots, xVal, yVal) {
  const findSpan = (knots, val) => {
    if (val <= knots[0]) return [0, 0, 0];
    const last = knots.length - 1;
    if (val >= knots[last]) return [last, last, 0];
    for (let i = 0; i < last; i++) {
      if (val >= knots[i] && val <= knots[i + 1]) {
        return [i, i + 1, (val - knots[i]) / (knots[i + 1] - knots[i])];
      }
    }
    return [last, last, 0];
  };

  const [r0, r1, wr] = findSpan(yKnots, yVal);
  const [c0, c1, wc] = findSpan(xKnots, xVal);
  const v00 = matrix[r0][c0];
  const v01 = matrix[r0][c1];
  const v10 = matrix[r1][c0];
  const v11 = matrix[r1][c1];
  const top = v00 + wc * (v01 - v00);
  const bot = v10 + wc * (v11 - v10);
  return top + wr * (bot - top);
}

export function runPanelCipsTest(panel, options = {}) {
  const {
    deterministic = "constant",
    lagSelection = "sic", // "sic" | "aic" | "hqic" | "fixed"
    maxLag = null,
    fixedLag = 1
  } = options;

  if (!panel || panel.N < 2) {
    return { ok: false, test: "CIPS", error: "At least 2 cross-sections are required for Pesaran CIPS." };
  }

  const detKey = CIPS_CVS[deterministic] ? deterministic : "constant";
  const hasConst = detKey === "constant" || detKey === "trend";
  const hasTrend = detKey === "trend";
  const bounds = CIPS_TRUNCATION_BOUNDS[detKey];

  // Compute global cross-sectional average yBar_t at every time key
  const timeKeys = panel.timeKeys;
  const yBarByTime = new Map();
  for (const tk of timeKeys) {
    let s = 0;
    let cnt = 0;
    for (const u of panel.units) {
      if (u.timeValueMap.has(tk)) {
        s += u.timeValueMap.get(tk);
        cnt++;
      }
    }
    if (cnt > 0) yBarByTime.set(tk, s / cnt);
  }

  const intermediates = [];
  let sumCadf = 0;
  let sumCadfTrunc = 0;
  let totalObs = 0;
  let sumTi = 0;

  for (const u of panel.units) {
    const T = u.T;
    if (T < 8) continue;

    // Align yBar along entity's own time axis
    const yBarSeq = u.times.map((tk) => yBarByTime.get(tk));
    if (yBarSeq.some((v) => !Number.isFinite(v))) continue;

    const autoMax = Math.min(computeSchwertMaxLag(T, "short"), Math.max(0, Math.floor((T - 8) / 4)));
    const pMax = lagSelection === "fixed"
      ? Math.max(0, Math.min(Math.floor(Number(fixedLag) || 0), Math.max(0, Math.floor((T - 8) / 3))))
      : (maxLag !== null && maxLag !== undefined && maxLag !== ""
        ? Math.max(0, Math.min(Math.floor(Number(maxLag)), Math.max(0, Math.floor((T - 8) / 3))))
        : autoMax);

    const fitCadfAtLag = (p) => {
      const start = p + 1;
      const nEff = T - start;
      const nCols = 1 + 2 + 2 * p + (hasConst ? 1 : 0) + (hasTrend ? 1 : 0);
      if (nEff <= nCols + 2) return null;

      const yDep = new Array(nEff);
      const X = new Array(nEff);
      for (let i = 0; i < nEff; i++) {
        const t = start + i;
        yDep[i] = u.values[t] - u.values[t - 1];
        const row = [
          u.values[t - 1],
          yBarSeq[t - 1],
          yBarSeq[t] - yBarSeq[t - 1]
        ];
        for (let j = 1; j <= p; j++) {
          row.push(u.values[t - j] - u.values[t - j - 1]);
          row.push(yBarSeq[t - j] - yBarSeq[t - j - 1]);
        }
        if (hasConst) row.push(1);
        if (hasTrend) row.push(t);
        X[i] = row;
      }

      const fit = fitTsOls(X, yDep, { hasConstant: hasConst });
      return fit.ok ? { fit, p, nEff } : null;
    };

    let chosen = null;
    if (lagSelection === "fixed") {
      chosen = fitCadfAtLag(pMax);
    } else {
      let bestScore = Infinity;
      for (let p = 0; p <= pMax; p++) {
        const cand = fitCadfAtLag(p);
        if (!cand) continue;
        const sc = lagSelection === "aic" ? cand.fit.aic
          : lagSelection === "hqic" ? cand.fit.hqic
          : cand.fit.sic;
        if (Number.isFinite(sc) && sc < bestScore) {
          bestScore = sc;
          chosen = cand;
        }
      }
    }

    if (!chosen || !Number.isFinite(chosen.fit.tStats[0])) continue;

    const cadfT = chosen.fit.tStats[0];
    const cadfTrunc = Math.max(-bounds.k1, Math.min(bounds.k2, cadfT));

    sumCadf += cadfT;
    sumCadfTrunc += cadfTrunc;
    totalObs += chosen.nEff;
    sumTi += chosen.nEff;

    intermediates.push({
      entity: u.label,
      cadfStat: cadfT,
      cadfTruncated: cadfTrunc,
      lag: chosen.p,
      obs: chosen.nEff
    });
  }

  const Nused = intermediates.length;
  if (Nused < 2) {
    return { ok: false, test: "CIPS", error: "Insufficient valid cross-sections for Pesaran CIPS." };
  }

  const cips = sumCadf / Nused;
  const cipsTruncated = sumCadfTrunc / Nused;
  const avgT = sumTi / Nused;

  const cvTbl = CIPS_CVS[detKey];
  const cv1 = bilinearInterpolateGrid(cvTbl.cv1, CIPS_N_KNOTS, CIPS_T_KNOTS, Nused, avgT);
  const cv5 = bilinearInterpolateGrid(cvTbl.cv5, CIPS_N_KNOTS, CIPS_T_KNOTS, Nused, avgT);
  const cv10 = bilinearInterpolateGrid(cvTbl.cv10, CIPS_N_KNOTS, CIPS_T_KNOTS, Nused, avgT);

  return {
    ok: true,
    test: "CIPS",
    stat: cips,
    cips,
    cipsTruncated,
    cv1,
    cv5,
    cv10,
    truncationBounds: bounds,
    nCross: Nused,
    avgT,
    totalObs,
    deterministic: detKey,
    intermediates
  };
}

/* ============================================================================
 * 9. REUSABLE PCA & PANEL FACTOR SELECTION ENGINE
 *    Bai & Ng (2002) PCp1..3 / ICp1..3 / Average & Ahn & Horenstein (2013) ER / GR
 *    + EViews 4 Pre-Transformations (Time/Cross Demean & Standardize)
 * ========================================================================== */

/**
 * Compute principal components and optimal number of factors r in [1, rMax]
 * on a balanced T x N matrix X.
 * Reusable by Bai-Ng PANIC, Panel Cointegration, and Multivariate Factor Analysis.
 */
export function selectPanelFactors(matrixTxN, options = {}) {
  const {
    method = "bai-ng",          // "bai-ng" | "ahn-horenstein" | "fixed"
    criterion = "average",      // "average" | "icp1" | "icp2" | "icp3" | "pcp1" | "pcp2" | "pcp3" | "er" | "gr"
    maxFactorsMode = "schwert", // "schwert" | "fixed"
    maxFactorsFixed = 4,
    fixedFactors = 1,
    timeDemean = false,
    crossDemean = false,
    timeStandardize = false,
    crossStandardize = false
  } = options;

  const T = matrixTxN?.length ?? 0;
  const N = matrixTxN?.[0]?.length ?? 0;
  if (T < 5 || N < 2) {
    return { ok: false, error: "At least N >= 2 cross-sections and T >= 5 periods are required for PCA." };
  }

  // Deep copy and apply EViews 4 pre-transformations in canonical order
  const X = matrixTxN.map((row) => row.slice());

  if (timeDemean || timeStandardize) {
    for (let j = 0; j < N; j++) {
      let mean = 0;
      for (let t = 0; t < T; t++) mean += X[t][j];
      mean /= T;
      let v = 0;
      for (let t = 0; t < T; t++) {
        const d = X[t][j] - mean;
        v += d * d;
      }
      const sd = Math.sqrt(Math.max(v / (T - 1), 1e-24));
      for (let t = 0; t < T; t++) {
        if (timeDemean) X[t][j] -= mean;
        if (timeStandardize) X[t][j] /= sd;
      }
    }
  }

  if (crossDemean || crossStandardize) {
    for (let t = 0; t < T; t++) {
      let mean = 0;
      for (let j = 0; j < N; j++) mean += X[t][j];
      mean /= N;
      let v = 0;
      for (let j = 0; j < N; j++) {
        const d = X[t][j] - mean;
        v += d * d;
      }
      const sd = Math.sqrt(Math.max(v / (N - 1), 1e-24));
      for (let j = 0; j < N; j++) {
        if (crossDemean) X[t][j] -= mean;
        if (crossStandardize) X[t][j] /= sd;
      }
    }
  }

  const minDim = Math.min(N, T);
  const schwertMax = Math.max(1, Math.min(minDim - 1, Math.floor(8 * Math.pow(minDim / 100, 0.25))));
  const rMax = maxFactorsMode === "fixed"
    ? Math.max(1, Math.min(minDim - 1, Math.floor(Number(maxFactorsFixed) || 1)))
    : Math.max(1, Math.min(minDim - 1, Math.max(schwertMax, Math.min(4, minDim - 1))));

  // Eigendecompose smaller dimension matrix (either X'X / (NT) or XX' / (NT)) via jacobiEigen
  const useXtX = N <= T;
  const dim = useXtX ? N : T;
  const scaleNT = N * T;

  const M = Array.from({ length: dim }, () => new Array(dim).fill(0));
  if (useXtX) {
    for (let i = 0; i < N; i++) {
      for (let j = i; j < N; j++) {
        let s = 0;
        for (let t = 0; t < T; t++) s += X[t][i] * X[t][j];
        const val = s / scaleNT;
        M[i][j] = val;
        M[j][i] = val;
      }
    }
  } else {
    for (let t1 = 0; t1 < T; t1++) {
      for (let t2 = t1; t2 < T; t2++) {
        let s = 0;
        for (let j = 0; j < N; j++) s += X[t1][j] * X[t2][j];
        const val = s / scaleNT;
        M[t1][t2] = val;
        M[t2][t1] = val;
      }
    }
  }

  const eig = jacobiEigen(M, 300, 1e-12);
  const pairs = eig.eigenvalues.map((val, idx) => ({
    val: Math.max(0, val),
    vec: eig.eigenvectors.map((row) => row[idx])
  })).sort((a, b) => b.val - a.val);

  const eigenvalues = pairs.map((p) => p.val);
  const totalTrace = eigenvalues.reduce((a, b) => a + b, 0);

  // V(k) = sum_{m=k+1}^{dim} eigenvalue_m (exact residual MSE / (NT) for k factors)
  const V = new Array(rMax + 1).fill(0);
  let cumEig = 0;
  for (let k = 0; k <= rMax; k++) {
    if (k > 0) cumEig += eigenvalues[k - 1] || 0;
    V[k] = Math.max(1e-24, totalTrace - cumEig);
  }

  const sigma2Max = V[rMax];
  const cNT2 = Math.min(N, T);
  const pen1 = ((N + T) / (N * T)) * Math.log((N * T) / (N + T));
  const pen2 = ((N + T) / (N * T)) * Math.log(cNT2);
  const pen3 = Math.log(cNT2) / cNT2;

  const criteriaTable = [];
  for (let k = 1; k <= rMax; k++) {
    const lnV = Math.log(V[k]);
    const pcp1 = V[k] + k * sigma2Max * pen1;
    const pcp2 = V[k] + k * sigma2Max * pen2;
    const pcp3 = V[k] + k * sigma2Max * pen3;
    const icp1 = lnV + k * pen1;
    const icp2 = lnV + k * pen2;
    const icp3 = lnV + k * pen3;

    // Ahn & Horenstein (2013) ER & GR
    const eigK = eigenvalues[k - 1] || 0;
    const eigNext = eigenvalues[k] || 1e-24;
    const er = eigNext > 1e-24 ? eigK / eigNext : 0;
    const grNum = Math.log(1 + eigK / Math.max(V[k], 1e-24));
    const grDen = Math.log(1 + eigNext / Math.max(V[k] - eigNext, 1e-24));
    const gr = grDen > 1e-24 ? grNum / grDen : 0;

    criteriaTable.push({
      k,
      eigenvalue: eigK,
      varianceExplained: totalTrace > 1e-24 ? eigK / totalTrace : 0,
      vk: V[k],
      pcp1, pcp2, pcp3,
      icp1, icp2, icp3,
      er, gr
    });
  }

  const argMin = (key) => {
    let bestK = 1;
    let bestV = Infinity;
    for (const row of criteriaTable) {
      if (row[key] < bestV) {
        bestV = row[key];
        bestK = row.k;
      }
    }
    return bestK;
  };
  const argMax = (key) => {
    let bestK = 1;
    let bestV = -Infinity;
    for (const row of criteriaTable) {
      if (row[key] > bestV) {
        bestV = row[key];
        bestK = row.k;
      }
    }
    return bestK;
  };

  const selectedBy = {
    pcp1: argMin("pcp1"),
    pcp2: argMin("pcp2"),
    pcp3: argMin("pcp3"),
    icp1: argMin("icp1"),
    icp2: argMin("icp2"),
    icp3: argMin("icp3"),
    er: argMax("er"),
    gr: argMax("gr")
  };

  let rSelected = 1;
  if (method === "fixed") {
    rSelected = Math.max(1, Math.min(rMax, Math.floor(Number(fixedFactors) || 1)));
  } else if (method === "ahn-horenstein") {
    rSelected = criterion === "gr" ? selectedBy.gr : selectedBy.er;
  } else {
    if (criterion === "average") {
      // EViews "Average of criteria": rounded mean of Bai & Ng ICp1, ICp2, ICp3, PCp1, PCp2, PCp3
      const avg = (selectedBy.icp1 + selectedBy.icp2 + selectedBy.icp3 +
        selectedBy.pcp1 + selectedBy.pcp2 + selectedBy.pcp3) / 6;
      rSelected = Math.max(1, Math.min(rMax, Math.round(avg)));
    } else if (selectedBy[criterion] !== undefined) {
      rSelected = selectedBy[criterion];
    } else {
      rSelected = selectedBy.icp2;
    }
  }

  // Extract Factors F (T x r) and Loadings Lambda (N x r) under Bai-Ng normalization (F'F / T = I_r or Lambda'Lambda / N = I_r)
  const F = Array.from({ length: T }, () => new Array(rSelected).fill(0));
  const Lambda = Array.from({ length: N }, () => new Array(rSelected).fill(0));

  if (useXtX) {
    // eigenvectors are loadings (N x r): Lambda = sqrt(N) * V_r, F = X * Lambda / N
    const sqrtN = Math.sqrt(N);
    for (let m = 0; m < rSelected; m++) {
      const vec = pairs[m].vec;
      for (let j = 0; j < N; j++) Lambda[j][m] = sqrtN * vec[j];
    }
    for (let t = 0; t < T; t++) {
      for (let m = 0; m < rSelected; m++) {
        let s = 0;
        for (let j = 0; j < N; j++) s += X[t][j] * Lambda[j][m];
        F[t][m] = s / N;
      }
    }
  } else {
    // eigenvectors are factors (T x r): F = sqrt(T) * U_r, Lambda = X' * F / T
    const sqrtT = Math.sqrt(T);
    for (let m = 0; m < rSelected; m++) {
      const vec = pairs[m].vec;
      for (let t = 0; t < T; t++) F[t][m] = sqrtT * vec[t];
    }
    for (let j = 0; j < N; j++) {
      for (let m = 0; m < rSelected; m++) {
        let s = 0;
        for (let t = 0; t < T; t++) s += X[t][j] * F[t][m];
        Lambda[j][m] = s / T;
      }
    }
  }

  // Compute idiosyncratic residuals E = X - F * Lambda' (T x N)
  const E = Array.from({ length: T }, (_, t) => {
    const row = new Array(N);
    for (let j = 0; j < N; j++) {
      let comm = 0;
      for (let m = 0; m < rSelected; m++) comm += F[t][m] * Lambda[j][m];
      row[j] = X[t][j] - comm;
    }
    return row;
  });

  return {
    ok: true,
    T,
    N,
    rMax,
    rSelected,
    method,
    criterion,
    selectedBy,
    criteriaTable,
    eigenvalues,
    factors: F,
    loadings: Lambda,
    idiosyncratic: E
  };
}

/* ============================================================================
 * 10. BAI & NG (2004, 2010) PANIC PANEL UNIT ROOT TEST
 *     Adapts full EViews "Unit Root Tests for Cross-Sectionally Dependent Panels"
 * ========================================================================== */

// Bai & Ng (2004, Econometrica 72: 1127-1177) Table 1 asymptotic critical values for MQc / MQf
// Indexed by deterministic -> m (1..6 common stochastic trends)
const PANIC_MQ_CVS = {
  constant: {
    1: { cv1: -20.15, cv5: -13.73, cv10: -11.00 },
    2: { cv1: -31.62, cv5: -23.54, cv10: -19.91 },
    3: { cv1: -41.94, cv5: -32.29, cv10: -28.02 },
    4: { cv1: -51.40, cv5: -41.15, cv10: -36.31 },
    5: { cv1: -61.36, cv5: -49.94, cv10: -44.62 },
    6: { cv1: -70.61, cv5: -58.65, cv10: -52.81 }
  },
  trend: {
    1: { cv1: -29.24, cv5: -21.31, cv10: -17.92 },
    2: { cv1: -40.76, cv5: -31.36, cv10: -27.21 },
    3: { cv1: -51.54, cv5: -40.82, cv10: -36.05 },
    4: { cv1: -61.78, cv5: -49.97, cv10: -44.82 },
    5: { cv1: -71.50, cv5: -59.03, cv10: -53.40 },
    6: { cv1: -81.15, cv5: -67.85, cv10: -61.82 }
  }
};

/**
 * Compute real eigenvalues of an asymmetric square matrix via Francis QR / power fallback
 * or generalized symmetric reduction for MQc / MQf.
 * Note: For MQc/MQf, Bai & Ng (2004) test the smallest real eigenvalue of
 *   nu_c = T * (Re(lambda_min(Phi_hat)) - 1) where Phi_hat = (Y_{-1}' Y_{-1})^-1 (Y_{-1}' Y)
 * In the symmetric matrix form used in Bai & Ng (2004) eq. (11)-(13):
 *   Phi_sym = 0.5 * [ (Y' Y_{-1} + Y_{-1}' Y) - ... ] -> real eigenvalues via Jacobi on
 *   symmetric pencil S_0^{-1/2} * S_sym * S_0^{-1/2}!
 */
function smallestGeneralizedEigenvalue(A_sym, B_spd) {
  const m = B_spd.length;
  const eigB = jacobiEigen(B_spd, 200, 1e-12);
  // Build B^{-1/2}
  const BinvHalf = Array.from({ length: m }, () => new Array(m).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let k = 0; k < m; k++) {
        const lam = Math.max(eigB.eigenvalues[k], 1e-12);
        s += (eigB.eigenvectors[i][k] * eigB.eigenvectors[j][k]) / Math.sqrt(lam);
      }
      BinvHalf[i][j] = s;
    }
  }
  const M = matMul(matMul(BinvHalf, A_sym), BinvHalf);
  // Symmetrize numerically
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const avg = 0.5 * (M[i][j] + M[j][i]);
      M[i][j] = avg;
      M[j][i] = avg;
    }
  }
  const eigM = jacobiEigen(M, 200, 1e-12);
  return Math.min(...eigM.eigenvalues);
}

/**
 * Bai & Ng (2004) MQc (parametric VAR) and MQf (non-parametric LRV) test
 * for testing H0: m common stochastic trends among r estimated factors F (T x r).
 */
function computePanicMqStatistic(F, m, deterministic, options = {}) {
  const {
    mqType = "mqc",          // "mqc" | "mqf"
    mqLagSelection = "aic",  // "aic" | "sic" | "hqic" | "fixed"
    mqMaxLag = 2,
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false
  } = options;

  const T = F.length;
  const r = F[0].length;
  if (m < 1 || m > r || T < 10) return { ok: false, stat: NaN };

  // Step 1: Demean or detrend F (T x r)
  const Fdet = Array.from({ length: T }, () => new Array(r).fill(0));
  const Xd = Array.from({ length: T }, (_, t) => (deterministic === "trend" ? [1, t] : [1]));
  for (let j = 0; j < r; j++) {
    const col = F.map((row) => row[j]);
    const fit = fitTsOls(Xd, col, { hasConstant: true });
    if (!fit.ok) return { ok: false, stat: NaN };
    for (let t = 0; t < T; t++) Fdet[t][j] = fit.residuals[t];
  }

  // Step 2: Project onto m largest eigenvectors of (1/T^2) Fdet' Fdet -> Y (T x m)
  const Sff = Array.from({ length: r }, () => new Array(r).fill(0));
  for (let i = 0; i < r; i++) {
    for (let j = i; j < r; j++) {
      let s = 0;
      for (let t = 0; t < T; t++) s += Fdet[t][i] * Fdet[t][j];
      Sff[i][j] = s / (T * T);
      Sff[j][i] = s / (T * T);
    }
  }
  const eigF = jacobiEigen(Sff, 200, 1e-12);
  const topBeta = eigF.eigenvalues
    .map((val, idx) => ({ val, vec: eigF.eigenvectors.map((row) => row[idx]) }))
    .sort((a, b) => b.val - a.val)
    .slice(0, m);

  const Y = Array.from({ length: T }, (_, t) =>
    Array.from({ length: m }, (_, k) => {
      let s = 0;
      for (let j = 0; j < r; j++) s += Fdet[t][j] * topBeta[k].vec[j];
      return s;
    })
  );

  // Common covariance matrices of Y
  const S0 = Array.from({ length: m }, () => new Array(m).fill(0));
  const S1 = Array.from({ length: m }, () => new Array(m).fill(0));
  for (let t = 1; t < T; t++) {
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        S0[i][j] += Y[t - 1][i] * Y[t - 1][j];
        S1[i][j] += Y[t][i] * Y[t - 1][j];
      }
    }
  }

  let stat = NaN;
  let selectedVarLag = 0;

  if (mqType === "mqf") {
    // Non-parametric MQf (Bai & Ng 2004, eq. 11)
    // Residuals of VAR(1): e_t = Y_t - A * Y_{t-1}
    const S0inv = invertMatrix(S0);
    const Ahat = matMul(S1, S0inv);
    const U = Array.from({ length: T - 1 }, (_, idx) => {
      const t = idx + 1;
      const row = new Array(m);
      for (let i = 0; i < m; i++) {
        let pred = 0;
        for (let j = 0; j < m; j++) pred += Ahat[i][j] * Y[t - 1][j];
        row[i] = Y[t][i] - pred;
      }
      return row;
    });

    // Estimate bandwidth from first component (or scalar average)
    const lrv0 = computeLongRunVariance(U.map((row) => row[0]), {
      kernel,
      bandwidthMethod,
      fixedBandwidth,
      prewhiten,
      demean: false
    });
    const bw = Math.max(0, Math.min(Math.floor(lrv0.bandwidth), T - 3));

    // One-sided long-run covariance matrix Lambda1 = sum_{j=1}^bw w(j) * Gamma(j)
    const Lam1 = Array.from({ length: m }, () => new Array(m).fill(0));
    const Tu = U.length;
    for (let lag = 1; lag <= bw; lag++) {
      const w = 1 - lag / (bw + 1);
      for (let t = lag; t < Tu; t++) {
        for (let i = 0; i < m; i++) {
          for (let j = 0; j < m; j++) {
            Lam1[i][j] += (w / Tu) * (U[t][i] * U[t - lag][j]);
          }
        }
      }
    }

    // Symmetric numerator: 0.5 * (S1 + S1' - T*(Lam1 + Lam1'))
    const A_sym = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => 0.5 * (S1[i][j] + S1[j][i] - T * (Lam1[i][j] + Lam1[j][i])))
    );
    const minEig = smallestGeneralizedEigenvalue(A_sym, S0);
    stat = T * (minEig - 1);
  } else {
    // Parametric MQc (Bai & Ng 2004, eq. 12-13): filter Y_t via VAR(p) on dY_t
    const pMax = Math.max(0, Math.min(Math.floor(Number(mqMaxLag) || 2), Math.floor((T - 6) / (m + 2))));
    const dY = Array.from({ length: T - 1 }, (_, t) =>
      Array.from({ length: m }, (_, j) => Y[t + 1][j] - Y[t][j])
    );

    const fitVarP = (p) => {
      if (p === 0) return { p: 0, piMats: [], score: 0 };
      const nVar = dY.length - p;
      if (nVar <= m * p + 2) return null;
      const Xvar = Array.from({ length: nVar }, (_, i) => {
        const row = [];
        for (let lag = 1; lag <= p; lag++) {
          for (let j = 0; j < m; j++) row.push(dY[i + p - lag][j]);
        }
        return row;
      });
      const resMat = Array.from({ length: nVar }, () => new Array(m).fill(0));
      const piMats = Array.from({ length: p }, () =>
        Array.from({ length: m }, () => new Array(m).fill(0))
      );

      for (let eq = 0; eq < m; eq++) {
        const yEq = Array.from({ length: nVar }, (_, i) => dY[i + p][eq]);
        const fit = fitTsOls(Xvar, yEq, { hasConstant: false });
        if (!fit.ok) return null;
        for (let i = 0; i < nVar; i++) resMat[i][eq] = fit.residuals[i];
        let idx = 0;
        for (let lag = 0; lag < p; lag++) {
          for (let j = 0; j < m; j++) {
            piMats[lag][eq][j] = fit.beta[idx++];
          }
        }
      }

      // Residual covariance determinant for multivariate IC
      const Sig = Array.from({ length: m }, () => new Array(m).fill(0));
      for (let i = 0; i < m; i++) {
        for (let j = i; j < m; j++) {
          let s = 0;
          for (let t = 0; t < nVar; t++) s += resMat[t][i] * resMat[t][j];
          Sig[i][j] = s / nVar;
          Sig[j][i] = s / nVar;
        }
      }
      const eigS = jacobiEigen(Sig, 100, 1e-12);
      const logDet = eigS.eigenvalues.reduce((acc, v) => acc + Math.log(Math.max(v, 1e-24)), 0);
      const nParams = m * m * p;
      const pen = mqLagSelection === "sic" ? (nParams * Math.log(nVar)) / nVar
        : mqLagSelection === "hqic" ? (2 * nParams * Math.log(Math.log(Math.max(nVar, 3)))) / nVar
        : (2 * nParams) / nVar;
      return { p, piMats, score: logDet + pen };
    };

    let chosenVar = { p: 0, piMats: [] };
    if (mqLagSelection === "fixed") {
      chosenVar = fitVarP(pMax) || { p: 0, piMats: [] };
    } else {
      let bestScore = Infinity;
      for (let p = 0; p <= pMax; p++) {
        const c = fitVarP(p);
        if (c && Number.isFinite(c.score) && c.score < bestScore) {
          bestScore = c.score;
          chosenVar = c;
        }
      }
    }
    selectedVarLag = chosenVar.p;

    // Filter y_c,t = Y_t - sum_{j=1}^p Pi_j * Y_{t-j}
    const p = chosenVar.p;
    const nC = T - p;
    const Yc = Array.from({ length: nC }, (_, i) => {
      const t = i + p;
      const vec = Y[t].slice();
      for (let lag = 1; lag <= p; lag++) {
        const Pi = chosenVar.piMats[lag - 1];
        for (let rIdx = 0; rIdx < m; rIdx++) {
          for (let cIdx = 0; cIdx < m; cIdx++) {
            vec[rIdx] -= Pi[rIdx][cIdx] * Y[t - lag][cIdx];
          }
        }
      }
      return vec;
    });

    const Sc0 = Array.from({ length: m }, () => new Array(m).fill(0));
    const Sc1 = Array.from({ length: m }, () => new Array(m).fill(0));
    for (let t = 1; t < nC; t++) {
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < m; j++) {
          Sc0[i][j] += Yc[t - 1][i] * Yc[t - 1][j];
          Sc1[i][j] += Yc[t][i] * Yc[t - 1][j];
        }
      }
    }
    const AcSym = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => 0.5 * (Sc1[i][j] + Sc1[j][i]))
    );
    const minEig = smallestGeneralizedEigenvalue(AcSym, Sc0);
    stat = nC * (minEig - 1);
  }

  return { ok: Number.isFinite(stat), stat, selectedVarLag };
}

/**
 * Optional Monte Carlo asymptotic p-value simulation for PANIC MQc/MQf
 * (matches EViews "p-value simulations" box in image_6f02e9.png).
 */
function simulatePanicMqPValue(observedStat, m, deterministic, options = {}) {
  const {
    mcReplications = 500,
    asymptoticLength = 250,
    randomSeed = 12345
  } = options;

  const reps = Math.max(50, Math.min(10000, Math.floor(Number(mcReplications) || 500)));
  const len = Math.max(50, Math.min(1000, Math.floor(Number(asymptoticLength) || 250)));
  const rng = createSeededRNG(Number.isFinite(Number(randomSeed)) && randomSeed !== "" ? Number(randomSeed) : 12345);

  // Box-Muller normal generator using Mulberry32 seeded RNG
  const randNormal = () => {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  let countLower = 0;
  const isTrend = deterministic === "trend";

  for (let rep = 0; rep < reps; rep++) {
    // Generate m-dimensional standard Brownian motion on grid length `len`
    const W = Array.from({ length: len }, () => new Array(m).fill(0));
    for (let j = 0; j < m; j++) {
      let acc = 0;
      for (let t = 0; t < len; t++) {
        acc += randNormal();
        W[t][j] = acc;
      }
      // Demean / detrend Brownian motion
      if (isTrend) {
        let sY = 0;
        let sTY = 0;
        const meanT = (len - 1) / 2;
        const sTT = (len * (len * len - 1)) / 12;
        for (let t = 0; t < len; t++) {
          sY += W[t][j];
          sTY += (t - meanT) * W[t][j];
        }
        const b1 = sTY / sTT;
        const b0 = sY / len - b1 * meanT;
        for (let t = 0; t < len; t++) W[t][j] -= (b0 + b1 * t);
      } else {
        let sY = 0;
        for (let t = 0; t < len; t++) sY += W[t][j];
        const meanY = sY / len;
        for (let t = 0; t < len; t++) W[t][j] -= meanY;
      }
    }

    const S0 = Array.from({ length: m }, () => new Array(m).fill(0));
    const S1 = Array.from({ length: m }, () => new Array(m).fill(0));
    for (let t = 1; t < len; t++) {
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < m; j++) {
          S0[i][j] += W[t - 1][i] * W[t - 1][j];
          S1[i][j] += W[t][i] * W[t - 1][j];
        }
      }
    }
    const Asym = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => 0.5 * (S1[i][j] + S1[j][i]))
    );
    const minEig = smallestGeneralizedEigenvalue(Asym, S0);
    const simStat = len * (minEig - 1);
    if (simStat <= observedStat) countLower++;
  }

  return countLower / reps;
}

export function runPanelPanicTest(panel, options = {}) {
  const {
    deterministic = "constant", // "constant" | "trend"
    adfLagSelection = "aic",    // EViews PANIC default: AIC
    adfMaxLag = 2,
    adfFixedLag = 0,
    factorMethod = "bai-ng",    // "bai-ng" | "ahn-horenstein" | "fixed"
    factorCriterion = "average",
    maxFactorsMode = "schwert",
    maxFactorsFixed = 4,
    fixedFactors = 1,
    timeDemean = false,
    crossDemean = false,
    timeStandardize = false,
    crossStandardize = false,
    mqType = "mqc",             // "mqc" | "mqf"
    mqSignificance = 0.05,
    mqLagSelection = "aic",
    mqMaxLag = 2,
    kernel = "bartlett",
    bandwidthMethod = "newey-west",
    fixedBandwidth = 2,
    prewhiten = false,
    runMcSimulation = false,
    mcReplications = 500,
    asymptoticLength = 250,
    randomSeed = 12345
  } = options;

  if (!panel || panel.N < 3) {
    return { ok: false, test: "PANIC", error: "At least 3 cross-sections are required for Bai & Ng PANIC." };
  }

  const effDet = deterministic === "trend" ? "trend" : "constant";

  // PANIC requires a balanced panel matrix (align on common time keys across units)
  const commonTimes = panel.timeKeys.filter((tk) =>
    panel.units.every((u) => u.timeValueMap.has(tk))
  );
  const Tfull = commonTimes.length;
  const N = panel.units.length;
  if (Tfull < 10) {
    return {
      ok: false,
      test: "PANIC",
      error: "PANIC requires at least 10 balanced common time periods across cross-sections."
    };
  }

  // Step 1: First-difference raw panel matrix X -> dX ((T-1) x N); demean dX if deterministic === "trend"
  const Tdiff = Tfull - 1;
  const dX = Array.from({ length: Tdiff }, () => new Array(N).fill(0));
  for (let j = 0; j < N; j++) {
    const uMap = panel.units[j].timeValueMap;
    let meanD = 0;
    for (let t = 0; t < Tdiff; t++) {
      const dv = uMap.get(commonTimes[t + 1]) - uMap.get(commonTimes[t]);
      dX[t][j] = dv;
      meanD += dv;
    }
    if (effDet === "trend") {
      meanD /= Tdiff;
      for (let t = 0; t < Tdiff; t++) dX[t][j] -= meanD;
    }
  }

  // Step 2: PCA & Factor Selection on dX
  const pca = selectPanelFactors(dX, {
    method: factorMethod,
    criterion: factorCriterion,
    maxFactorsMode,
    maxFactorsFixed,
    fixedFactors,
    timeDemean,
    crossDemean,
    timeStandardize,
    crossStandardize
  });
  if (!pca.ok) return { ok: false, test: "PANIC", error: pca.error };

  const r = pca.rSelected;

  // Step 3: Re-cumulate factors F_hat (Tdiff x r) and idiosyncratic errors E_hat (Tdiff x N)
  const Fcum = Array.from({ length: Tdiff }, () => new Array(r).fill(0));
  for (let m = 0; m < r; m++) {
    let acc = 0;
    for (let t = 0; t < Tdiff; t++) {
      acc += pca.factors[t][m];
      Fcum[t][m] = acc;
    }
  }

  const Ecum = Array.from({ length: N }, () => new Array(Tdiff).fill(0));
  for (let j = 0; j < N; j++) {
    let acc = 0;
    for (let t = 0; t < Tdiff; t++) {
      acc += pca.idiosyncratic[t][j];
      Ecum[j][t] = acc;
    }
  }

  // Step 4: Common Factor Tests
  const factorIndividualAdf = [];
  for (let m = 0; m < r; m++) {
    const fSeries = Fcum.map((row) => row[m]);
    const adfF = runAdfTest(fSeries, {
      deterministic: effDet,
      lagSelection: adfLagSelection,
      maxLag: adfMaxLag,
      fixedLag: adfFixedLag
    });
    factorIndividualAdf.push({
      factor: `Factor ${m + 1}`,
      stat: adfF.ok ? adfF.stat : NaN,
      pValue: adfF.ok ? adfF.pValue : NaN,
      cv1: adfF.ok ? adfF.cv1 : NaN,
      cv5: adfF.ok ? adfF.cv5 : NaN,
      cv10: adfF.ok ? adfF.cv10 : NaN,
      lag: adfF.ok ? adfF.selectedLag : null
    });
  }

  const mqResults = [];
  if (r >= 2) {
    const cvMap = PANIC_MQ_CVS[effDet];
    for (let m = r; m >= 1; m--) {
      const mqRes = computePanicMqStatistic(Fcum, m, effDet, {
        mqType,
        mqLagSelection,
        mqMaxLag,
        kernel,
        bandwidthMethod,
        fixedBandwidth,
        prewhiten
      });
      const cvKey = Math.min(6, m);
      const cvs = cvMap[cvKey] || { cv1: NaN, cv5: NaN, cv10: NaN };
      let mcPValue = NaN;
      if (runMcSimulation && mqRes.ok) {
        mcPValue = simulatePanicMqPValue(mqRes.stat, m, effDet, {
          mcReplications,
          asymptoticLength,
          randomSeed: Number(randomSeed || 12345) + m * 97
        });
      }
      mqResults.push({
        mTrends: m,
        stat: mqRes.stat,
        cv1: cvs.cv1,
        cv5: cvs.cv5,
        cv10: cvs.cv10,
        mcPValue,
        varLag: mqRes.selectedVarLag
      });
    }
  }

  // Step 5: Idiosyncratic Component Tests — Individual ADF (no deterministic) & Pooled Fisher Pe (Bai & Ng 2004)
  const intermediates = [];
  let sumNeg2LnP = 0;
  let validIdio = 0;

  // Also accumulate Bai & Ng (2010) Pooled Pa, Pb, PMSB quantities
  let sumEE1 = 0;
  let sumE1Sq = 0;
  let sumGamma0 = 0;
  let sumOmega2 = 0;
  let sumPhi4 = 0;

  for (let j = 0; j < N; j++) {
    const eSeq = Ecum[j];
    const adfE = runAdfTest(eSeq, {
      deterministic: "none",
      lagSelection: adfLagSelection,
      maxLag: adfMaxLag,
      fixedLag: adfFixedLag
    });

    if (adfE.ok && Number.isFinite(adfE.pValue)) {
      const pSafe = Math.max(1e-12, Math.min(1 - 1e-12, adfE.pValue));
      sumNeg2LnP += -2 * Math.log(pSafe);
      validIdio++;
    }

    // Bai & Ng (2010) AR(1) & LRV for pooled Pa, Pb, PMSB
    let num = 0;
    let den = 0;
    for (let t = 1; t < Tdiff; t++) {
      num += eSeq[t] * eSeq[t - 1];
      den += eSeq[t - 1] * eSeq[t - 1];
    }
    const rhoI = den > 1e-24 ? num / den : 1;
    const epsI = new Array(Tdiff - 1);
    for (let t = 1; t < Tdiff; t++) epsI[t - 1] = eSeq[t] - rhoI * eSeq[t - 1];

    const lrvI = computeLongRunVariance(epsI, {
      kernel,
      bandwidthMethod,
      fixedBandwidth,
      prewhiten,
      demean: false
    });

    sumEE1 += num;
    sumE1Sq += den;
    sumGamma0 += lrvI.gamma0;
    sumOmega2 += lrvI.omega2;
    sumPhi4 += lrvI.omega2 * lrvI.omega2;

    intermediates.push({
      entity: panel.units[j].label,
      tStat: adfE.ok ? adfE.stat : NaN,
      pValue: adfE.ok ? adfE.pValue : NaN,
      lag: adfE.ok ? adfE.selectedLag : null,
      obs: adfE.ok ? adfE.nEff : Tdiff
    });
  }

  // Bai & Ng (2004) Pooled Fisher Pe ~ N(0, 1) (upper tail)
  const peStat = validIdio >= 2
    ? (sumNeg2LnP - 2 * validIdio) / Math.sqrt(4 * validIdio)
    : NaN;
  const pePValue = Number.isFinite(peStat) ? 1 - normalCDF(peStat) : NaN;

  // Bai & Ng (2010) Pooled Pa, Pb, PMSB (exact Constant vs Trend Brownian Bridge centering)
  const gamma0Bar = sumGamma0 / N;
  const omega2Bar = sumOmega2 / N;
  const phi4Bar = sumPhi4 / N;
  const lamBar = 0.5 * (omega2Bar - gamma0Bar);

  let paStat = NaN;
  let pbStat = NaN;
  let pmsbStat = NaN;

  if (sumE1Sq > 1e-24 && omega2Bar > 1e-24 && phi4Bar > 1e-24) {
    const rhoPlus = (sumEE1 - N * (Tdiff - 1) * lamBar) / sumE1Sq;
    const meanE1Sq = sumE1Sq / (N * Tdiff * Tdiff);

    if (effDet === "trend") {
      // Theorem 2 (Bai & Ng 2010): Linear trend -> demeaned dX -> Brownian Bridge (exact centering +3 & 1/6)
      const shift = Tdiff * (rhoPlus - 1) + 3 * (omega2Bar / omega2Bar);
      paStat = (Math.sqrt(N) * shift) / Math.sqrt((36 / 5) * (phi4Bar / (omega2Bar * omega2Bar)));
      pbStat = (Math.sqrt(N) * shift * Math.sqrt(meanE1Sq)) / Math.sqrt((6 / 5) * (phi4Bar / omega2Bar));
      pmsbStat = (Math.sqrt(N) * (meanE1Sq - (1 / 6) * omega2Bar)) / Math.sqrt(phi4Bar / 45);
    } else {
      // Theorem 1 (Bai & Ng 2010): Constant case (no drift in cumulated idiosyncratic errors)
      paStat = (Math.sqrt(N) * Tdiff * (rhoPlus - 1)) / Math.sqrt(2 * (phi4Bar / (omega2Bar * omega2Bar)));
      pbStat = (Math.sqrt(N) * Tdiff * (rhoPlus - 1) * Math.sqrt(meanE1Sq)) / Math.sqrt(phi4Bar / omega2Bar);
      pmsbStat = (Math.sqrt(N) * (meanE1Sq - 0.5 * omega2Bar)) / Math.sqrt(phi4Bar / 3);
    }
  }

  return {
    ok: true,
    test: "PANIC",
    deterministic: effDet,
    N,
    T: Tfull,
    Tdiff,
    mqType,
    mqSignificance,
    pca: {
      rSelected: r,
      rMax: pca.rMax,
      method: factorMethod,
      criterion: factorCriterion,
      selectedBy: pca.selectedBy,
      criteriaTable: pca.criteriaTable
    },
    factorIndividualAdf,
    mqResults,
    pooledIdiosyncratic: {
      pe: { stat: peStat, pValue: pePValue },
      pa: { stat: paStat, pValue: Number.isFinite(paStat) ? normalCDF(paStat) : NaN },
      pb: { stat: pbStat, pValue: Number.isFinite(pbStat) ? normalCDF(pbStat) : NaN },
      pmsb: { stat: pmsbStat, pValue: Number.isFinite(pmsbStat) ? normalCDF(pmsbStat) : NaN }
    },
    intermediates,
    runMcSimulation: Boolean(runMcSimulation)
  };
}
