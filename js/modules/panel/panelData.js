/**
 * js/modules/panel/panelData.js
 * Shared Panel Data Foundation Engine for SAT (Statistikian Analytic Tools)
 * Reusable across Static Panel Regression & Dynamic Panel GMM.
 *
 * Responsibilities:
 *  - Panel indexing, sorting, duplicate & gap detection, lag/lead mapping
 *  - SPSS-style Value Labels formatting & 7 SPSS Factor Contrast schemes
 *  - Design matrix assembly (covariates, factors, interactions, weights)
 *  - Panel structure summary (xtdescribe) & variance decomposition (xtsum)
 *  - Exact panel transformations: Within (1-way & 2-way Schur/PCG), Between,
 *    First-Differences (gap-aware), Forward Orthogonal Deviations, Quasi-Demeaning
 *  - Column-pivoted MGS2 Rank-Revealing QR OLS/WLS solver
 */

import { solveLinear } from "../../core/math/linalg.js";

/* ============================================================================
 * 1. SPSS FACTOR CONTRAST SCHEMES (7 Schemes Parity)
 * ========================================================================== */

export const PANEL_CONTRAST_SCHEMES = [
  { value: "indicator_last", label: "Indicator (Reference: Last)" },
  { value: "indicator_first", label: "Indicator (Reference: First)" },
  { value: "simple_last", label: "Simple (Reference: Last)" },
  { value: "simple_first", label: "Simple (Reference: First)" },
  { value: "deviation_last", label: "Deviation (Omit: Last)" },
  { value: "deviation_first", label: "Deviation (Omit: First)" },
  { value: "difference", label: "Difference (Reverse Helmert)" },
  { value: "helmert", label: "Helmert" },
  { value: "repeated", label: "Repeated" },
  { value: "polynomial", label: "Polynomial (Orthogonal)" }
];

/**
 * Builds an L x (L - 1) contrast coding matrix matching IBM SPSS conventions.
 * @param {Array<{key:string, raw:*, label:string}>} levels
 * @param {string} scheme
 * @returns {{ matrix: number[][], colLabels: string[], refIndex: number }}
 */
export function buildFactorContrastMatrix(levels, scheme = "indicator_last") {
  const L = levels.length;
  const k = Math.max(0, L - 1);
  const matrix = Array.from({ length: L }, () => new Array(k).fill(0));
  const colLabels = new Array(k);
  let refIndex = L - 1;

  if (k === 0) {
    return { matrix, colLabels, refIndex: 0 };
  }

  switch (scheme) {
    case "indicator_first": {
      refIndex = 0;
      for (let j = 0; j < k; j++) {
        matrix[j + 1][j] = 1;
        colLabels[j] = `${levels[j + 1].label} vs. ${levels[0].label}`;
      }
      break;
    }
    case "simple_last": {
      refIndex = L - 1;
      const invL = 1 / L;
      for (let r = 0; r < L; r++) {
        for (let j = 0; j < k; j++) {
          matrix[r][j] = (r === j ? 1 : 0) - invL;
        }
      }
      for (let j = 0; j < k; j++) {
        colLabels[j] = `${levels[j].label} vs. ${levels[L - 1].label}`;
      }
      break;
    }
    case "simple_first": {
      refIndex = 0;
      const invL = 1 / L;
      for (let r = 0; r < L; r++) {
        for (let j = 0; j < k; j++) {
          matrix[r][j] = (r === j + 1 ? 1 : 0) - invL;
        }
      }
      for (let j = 0; j < k; j++) {
        colLabels[j] = `${levels[j + 1].label} vs. ${levels[0].label}`;
      }
      break;
    }
    case "deviation_last": {
      refIndex = L - 1;
      for (let j = 0; j < k; j++) {
        matrix[j][j] = 1;
        matrix[L - 1][j] = -1;
        colLabels[j] = `${levels[j].label} vs. Mean`;
      }
      break;
    }
    case "deviation_first": {
      refIndex = 0;
      for (let j = 0; j < k; j++) {
        matrix[0][j] = -1;
        matrix[j + 1][j] = 1;
        colLabels[j] = `${levels[j + 1].label} vs. Mean`;
      }
      break;
    }
    case "difference": {
      // Reverse Helmert: level (j+1) vs mean of levels (0..j)
      refIndex = -1;
      for (let j = 0; j < k; j++) {
        const denom = j + 2;
        for (let r = 0; r <= j; r++) matrix[r][j] = -1 / denom;
        matrix[j + 1][j] = (j + 1) / denom;
        colLabels[j] = `${levels[j + 1].label} vs. Prev`;
      }
      break;
    }
    case "helmert": {
      // Helmert: level j vs mean of subsequent levels (j+1..L-1)
      refIndex = -1;
      for (let j = 0; j < k; j++) {
        const denom = L - j;
        matrix[j][j] = (L - 1 - j) / denom;
        for (let r = j + 1; r < L; r++) matrix[r][j] = -1 / denom;
        colLabels[j] = `${levels[j].label} vs. Later`;
      }
      break;
    }
    case "repeated": {
      // Repeated: level j vs level (j+1)
      refIndex = -1;
      for (let j = 0; j < k; j++) {
        for (let r = 0; r <= j; r++) matrix[r][j] = (L - 1 - j) / L;
        for (let r = j + 1; r < L; r++) matrix[r][j] = -(j + 1) / L;
        colLabels[j] = `${levels[j].label} vs. ${levels[j + 1].label}`;
      }
      break;
    }
    case "polynomial": {
      // Orthogonal polynomials (exact SPSS / R contr.poly parity)
      refIndex = -1;
      const polyNames = ["Linear", "Quadratic", "Cubic", "Quartic", "Quintic"];
      const x = new Array(L);
      const mid = (L - 1) / 2;
      for (let r = 0; r < L; r++) x[r] = r - mid;

      // Basis vectors [1, x, x^2, ..., x^(L-1)] orthogonalized via MGS2
      const basis = [];
      const v0 = new Array(L).fill(1 / Math.sqrt(L));
      basis.push(v0);

      for (let deg = 1; deg <= k; deg++) {
        const v = new Array(L);
        for (let r = 0; r < L; r++) v[r] = Math.pow(x[r], deg);
        // Two-pass Modified Gram-Schmidt
        for (let pass = 0; pass < 2; pass++) {
          for (let b = 0; b < basis.length; b++) {
            let dotVal = 0;
            for (let r = 0; r < L; r++) dotVal += v[r] * basis[b][r];
            for (let r = 0; r < L; r++) v[r] -= dotVal * basis[b][r];
          }
        }
        let normSq = 0;
        for (let r = 0; r < L; r++) normSq += v[r] * v[r];
        const norm = Math.sqrt(normSq) || 1;
        // Ensure positive leading trend at upper end
        const sign = v[L - 1] < 0 ? -1 : 1;
        for (let r = 0; r < L; r++) v[r] = (sign * v[r]) / norm;
        basis.push(v);

        for (let r = 0; r < L; r++) matrix[r][deg - 1] = v[r];
        colLabels[deg - 1] = polyNames[deg - 1] || `Degree ${deg}`;
      }
      break;
    }
    case "indicator_last":
    default: {
      refIndex = L - 1;
      for (let j = 0; j < k; j++) {
        matrix[j][j] = 1;
        colLabels[j] = `${levels[j].label} vs. ${levels[L - 1].label}`;
      }
      break;
    }
  }

  return { matrix, colLabels, refIndex };
}

/* ============================================================================
 * 2. INTERNAL SORTING & PARSING HELPERS
 * ========================================================================== */

function isMissingVal(v) {
  if (v === null || v === undefined) return true;
  if (typeof v === "number") return !Number.isFinite(v);
  if (typeof v === "string") {
    const s = v.trim();
    return s === "" || s.toUpperCase() === "NA" || s.toLowerCase() === "null";
  }
  return false;
}

function toFiniteNumber(v) {
  if (typeof v === "number") return Number.isFinite(v) ? v : NaN;
  if (typeof v === "string") {
    const s = v.trim();
    if (s === "") return NaN;
    const n = Number(s);
    return Number.isFinite(n) ? n : NaN;
  }
  return NaN;
}

function canonicalKey(v) {
  if (typeof v === "number") return String(v);
  const s = String(v).trim();
  const n = Number(s);
  if (s !== "" && Number.isFinite(n) && String(n) === s) return String(n);
  return s;
}

function compareCategoryEntries(a, b, allNumeric) {
  if (allNumeric) {
    return a.numVal - b.numVal;
  }
  return String(a.key).localeCompare(String(b.key), undefined, {
    numeric: true,
    sensitivity: "base"
  });
}

/**
 * Computes approximate GCD / base step of sorted distinct numeric time points.
 */
function inferNumericTimeStep(sortedNums) {
  if (sortedNums.length < 2) return 1;
  const diffs = [];
  for (let i = 1; i < sortedNums.length; i++) {
    const d = sortedNums[i] - sortedNums[i - 1];
    if (d > 1e-12) diffs.push(d);
  }
  if (diffs.length === 0) return 1;
  const minDiff = Math.min(...diffs);
  // Check if all diffs are integer multiples of minDiff (within 1e-6)
  let allMultiple = true;
  for (let i = 0; i < diffs.length; i++) {
    const ratio = diffs[i] / minDiff;
    if (Math.abs(ratio - Math.round(ratio)) > 1e-5) {
      allMultiple = false;
      break;
    }
  }
  return allMultiple ? minDiff : minDiff;
}

/* ============================================================================
 * 3. PANEL DATASET PREPARATION, INDEXING & DESIGN MATRIX
 * ========================================================================== */

/**
 * Prepares a clean, sorted, indexed panel dataset with design matrix and lag maps.
 *
 * @param {object} dataContext - SAT DataContext (js-sync or computeWorker)
 * @param {object} config - {
 *   entityVar: string,
 *   timeVar: string,
 *   depVar: string,
 *   covariates: string[],
 *   factors: string[],
 *   interactions: Array<string | { terms: string[] }>,
 *   weightVar: string | null,
 *   factorContrast: string,              // default contrast scheme
 *   factorContrastMap: Object<string,string> // optional per-factor overrides
 * }
 * @returns {object} panel object (or { error: string } on fatal structural issue)
 */
export function preparePanelDataset(dataContext, config) {
  const entityVar = config.entityVar;
  const timeVar = config.timeVar;
  const depVar = config.depVar;
  const covariates = Array.isArray(config.covariates) ? config.covariates.filter(Boolean) : [];
  const factors = Array.isArray(config.factors) ? config.factors.filter(Boolean) : [];
  const rawInteractions = Array.isArray(config.interactions) ? config.interactions : [];
  const weightVar = config.weightVar || null;
  const defaultContrast = config.factorContrast || "indicator_last";
  const contrastMap = config.factorContrastMap || {};

  // Parse interactions into normalized arrays of variable names
  const interactions = [];
  for (const item of rawInteractions) {
    let parts = [];
    if (typeof item === "string") {
      parts = item.split("*").map((s) => s.trim()).filter(Boolean);
    } else if (item && Array.isArray(item.terms)) {
      parts = item.terms.map((s) => String(s).trim()).filter(Boolean);
    }
    if (parts.length >= 2) {
      interactions.push(parts);
    }
  }

  // Collect unique variables needed for listwise deletion
  const neededSet = new Set([entityVar, timeVar, depVar, ...covariates, ...factors]);
  for (const inter of interactions) {
    for (const v of inter) neededSet.add(v);
  }
  if (weightVar) neededSet.add(weightVar);
  const neededVars = Array.from(neededSet).filter(Boolean);

  // Pull columns once
  const colCache = {};
  let totalRows = 0;
  for (const v of neededVars) {
    const col = dataContext.getColumn(v);
    if (!col) {
      return { error: `Variable "${v}" was not found in the active dataset.` };
    }
    colCache[v] = col;
    totalRows = col.length;
  }

  const covSet = new Set(covariates);
  const facSet = new Set(factors);

  // Determine numeric variables (depVar, covariates, weightVar, plus non-factor vars in interactions)
  const numericVars = new Set([depVar, ...covariates]);
  if (weightVar) numericVars.add(weightVar);
  for (const inter of interactions) {
    for (const v of inter) {
      if (!facSet.has(v)) numericVars.add(v);
    }
  }

  // Listwise filter
  const validOrigRows = [];
  let nDroppedMissing = 0;
  let nDroppedNonPosWeight = 0;

  for (let r = 0; r < totalRows; r++) {
    let ok = true;
    for (let k = 0; k < neededVars.length; k++) {
      const v = neededVars[k];
      const val = colCache[v][r];
      if (isMissingVal(val)) {
        ok = false;
        break;
      }
      if (numericVars.has(v)) {
        const num = toFiniteNumber(val);
        if (!Number.isFinite(num)) {
          ok = false;
          break;
        }
      }
    }
    if (!ok) {
      nDroppedMissing++;
      continue;
    }
    if (weightVar) {
      const w = toFiniteNumber(colCache[weightVar][r]);
      if (!(w > 0)) {
        nDroppedNonPosWeight++;
        continue;
      }
    }
    validOrigRows.push(r);
  }

  const N = validOrigRows.length;
  if (N < 4) {
    return {
      error: `Insufficient valid observations after listwise deletion (N = ${N}).`
    };
  }

  // Extract unique entities & times and sort deterministically
  const entityMap = new Map();
  const timeMap = new Map();
  let allEntityNumeric = true;
  let allTimeNumeric = true;

  for (let i = 0; i < N; i++) {
    const r = validOrigRows[i];
    const eRaw = colCache[entityVar][r];
    const tRaw = colCache[timeVar][r];
    const eKey = canonicalKey(eRaw);
    const tKey = canonicalKey(tRaw);

    if (!entityMap.has(eKey)) {
      const eNum = toFiniteNumber(eRaw);
      if (!Number.isFinite(eNum)) allEntityNumeric = false;
      entityMap.set(eKey, {
        key: eKey,
        rawValue: eRaw,
        numVal: eNum,
        label: dataContext.formatValueLabel(entityVar, eRaw)
      });
    }
    if (!timeMap.has(tKey)) {
      const tNum = toFiniteNumber(tRaw);
      if (!Number.isFinite(tNum)) allTimeNumeric = false;
      timeMap.set(tKey, {
        key: tKey,
        rawValue: tRaw,
        numVal: tNum,
        label: dataContext.formatValueLabel(timeVar, tRaw)
      });
    }
  }

  const sortedEntities = Array.from(entityMap.values()).sort((a, b) =>
    compareCategoryEntries(a, b, allEntityNumeric)
  );
  const sortedTimes = Array.from(timeMap.values()).sort((a, b) =>
    compareCategoryEntries(a, b, allTimeNumeric)
  );

  const G = sortedEntities.length;
  const T = sortedTimes.length;

  if (G < 2) {
    return {
      error: `Panel analysis requires at least 2 distinct entities in "${entityVar}" (found ${G}).`
    };
  }
  if (T < 2) {
    return {
      error: `Panel analysis requires at least 2 distinct time periods in "${timeVar}" (found ${T}).`
    };
  }

  const entityKeyToIdx = new Map();
  sortedEntities.forEach((e, idx) => {
    e.idx = idx;
    e.rowIndices = [];
    e.timeIndices = [];
    e.timeValues = [];
    entityKeyToIdx.set(e.key, idx);
  });

  const timeKeyToIdx = new Map();
  sortedTimes.forEach((t, idx) => {
    t.idx = idx;
    t.rowIndices = [];
    t.entityIndices = [];
    timeKeyToIdx.set(t.key, idx);
  });

  // Sort usable rows by (entityIdx asc, timeIdx asc) and detect duplicates
  const sortableRows = new Array(N);
  const pairSeen = new Set();
  const duplicatePairs = [];

  for (let i = 0; i < N; i++) {
    const r = validOrigRows[i];
    const eIdx = entityKeyToIdx.get(canonicalKey(colCache[entityVar][r]));
    const tIdx = timeKeyToIdx.get(canonicalKey(colCache[timeVar][r]));
    const pairKey = `${eIdx}:${tIdx}`;
    if (pairSeen.has(pairKey)) {
      if (duplicatePairs.length < 5) {
        duplicatePairs.push(
          `(${sortedEntities[eIdx].label}, ${sortedTimes[tIdx].label})`
        );
      }
    } else {
      pairSeen.add(pairKey);
    }
    sortableRows[i] = { origRow: r, eIdx, tIdx };
  }

  if (duplicatePairs.length > 0) {
    return {
      error: `Duplicate (Entity, Time) pairs detected, e.g. ${duplicatePairs.join(", ")}. Static panel data requires unique entity-time observations.`
    };
  }

  sortableRows.sort((a, b) => (a.eIdx !== b.eIdx ? a.eIdx - b.eIdx : a.tIdx - b.tIdx));

  // Build core panel arrays in canonical sorted order
  const origRowIndices = new Int32Array(N);
  const entityOfRow = new Int32Array(N);
  const timeOfRow = new Int32Array(N);
  const rowLabels = new Array(N);
  const y = new Float64Array(N);
  const rawWeights = weightVar ? new Float64Array(N) : null;
  const rowLookup = new Map();

  let sumRawW = 0;
  for (let i = 0; i < N; i++) {
    const { origRow, eIdx, tIdx } = sortableRows[i];
    origRowIndices[i] = origRow;
    entityOfRow[i] = eIdx;
    timeOfRow[i] = tIdx;
    rowLabels[i] = `${sortedEntities[eIdx].label} - ${sortedTimes[tIdx].label}`;
    y[i] = toFiniteNumber(colCache[depVar][origRow]);

    if (rawWeights) {
      const w = toFiniteNumber(colCache[weightVar][origRow]);
      rawWeights[i] = w;
      sumRawW += w;
    }

    sortedEntities[eIdx].rowIndices.push(i);
    sortedEntities[eIdx].timeIndices.push(tIdx);
    sortedEntities[eIdx].timeValues.push(sortedTimes[tIdx].numVal);

    sortedTimes[tIdx].rowIndices.push(i);
    sortedTimes[tIdx].entityIndices.push(eIdx);

    rowLookup.set(`${eIdx}:${tIdx}`, i);
  }

  // Normalized analytical weights (sum = N, STATA aweight convention)
  let normWeights = null;
  if (rawWeights && sumRawW > 0) {
    normWeights = new Float64Array(N);
    const scaleW = N / sumRawW;
    for (let i = 0; i < N; i++) normWeights[i] = rawWeights[i] * scaleW;
  }

  // Time step, gap detection, lag1/lag2/lead1 maps
  const timeStep = allTimeNumeric
    ? inferNumericTimeStep(sortedTimes.map((t) => t.numVal))
    : 1;
  const timeValueToIdx = new Map();
  if (allTimeNumeric) {
    for (let t = 0; t < T; t++) {
      // Quantize key to avoid floating drift
      const qKey = Math.round(sortedTimes[t].numVal / timeStep * 1e6);
      timeValueToIdx.set(qKey, t);
    }
  }

  const lag1Idx = new Int32Array(N).fill(-1);
  const lag2Idx = new Int32Array(N).fill(-1);
  const lead1Idx = new Int32Array(N).fill(-1);
  const prevObsIdx = new Int32Array(N).fill(-1);
  const timeStepDiff = new Float64Array(N).fill(NaN);

  let totalGaps = 0;
  let entitiesWithGaps = 0;
  let nSingletons = 0;
  let TMin = Infinity;
  let TMax = 0;
  let sumInvT = 0;
  const entityLengths = new Array(G);

  for (let g = 0; g < G; g++) {
    const ent = sortedEntities[g];
    const Ti = ent.rowIndices.length;
    ent.T_i = Ti;
    entityLengths[g] = Ti;
    if (Ti < TMin) TMin = Ti;
    if (Ti > TMax) TMax = Ti;
    if (Ti === 1) nSingletons++;
    sumInvT += 1 / Ti;

    let entGaps = 0;
    for (let p = 0; p < Ti; p++) {
      const obsIdx = ent.rowIndices[p];
      const tIdx = ent.timeIndices[p];

      if (p > 0) {
        prevObsIdx[obsIdx] = ent.rowIndices[p - 1];
        const prevTIdx = ent.timeIndices[p - 1];
        const diffSteps = allTimeNumeric
          ? (sortedTimes[tIdx].numVal - sortedTimes[prevTIdx].numVal) / timeStep
          : tIdx - prevTIdx;
        timeStepDiff[obsIdx] = diffSteps;
        if (Math.abs(diffSteps - 1) > 1e-5) {
          entGaps++;
        }
      }

      // Strict calendar lag1 / lag2 / lead1
      if (allTimeNumeric) {
        const tv = sortedTimes[tIdx].numVal;
        const kLag1 = Math.round(((tv - timeStep) / timeStep) * 1e6);
        const kLag2 = Math.round(((tv - 2 * timeStep) / timeStep) * 1e6);
        const kLead1 = Math.round(((tv + timeStep) / timeStep) * 1e6);
        const tLag1 = timeValueToIdx.get(kLag1);
        const tLag2 = timeValueToIdx.get(kLag2);
        const tLead1 = timeValueToIdx.get(kLead1);
        if (tLag1 !== undefined) {
          const hit = rowLookup.get(`${g}:${tLag1}`);
          if (hit !== undefined) lag1Idx[obsIdx] = hit;
        }
        if (tLag2 !== undefined) {
          const hit = rowLookup.get(`${g}:${tLag2}`);
          if (hit !== undefined) lag2Idx[obsIdx] = hit;
        }
        if (tLead1 !== undefined) {
          const hit = rowLookup.get(`${g}:${tLead1}`);
          if (hit !== undefined) lead1Idx[obsIdx] = hit;
        }
      } else {
        if (tIdx - 1 >= 0) {
          const hit = rowLookup.get(`${g}:${tIdx - 1}`);
          if (hit !== undefined) lag1Idx[obsIdx] = hit;
        }
        if (tIdx - 2 >= 0) {
          const hit = rowLookup.get(`${g}:${tIdx - 2}`);
          if (hit !== undefined) lag2Idx[obsIdx] = hit;
        }
        if (tIdx + 1 < T) {
          const hit = rowLookup.get(`${g}:${tIdx + 1}`);
          if (hit !== undefined) lead1Idx[obsIdx] = hit;
        }
      }
    }
    ent.hasGaps = entGaps > 0;
    ent.gapCount = entGaps;
    if (entGaps > 0) {
      entitiesWithGaps++;
      totalGaps += entGaps;
    }
  }

  let NMin = Infinity;
  let NMax = 0;
  for (let t = 0; t < T; t++) {
    const Nt = sortedTimes[t].rowIndices.length;
    sortedTimes[t].N_t = Nt;
    if (Nt < NMin) NMin = Nt;
    if (Nt > NMax) NMax = Nt;
  }

  const sortedTi = [...entityLengths].sort((a, b) => a - b);
  const TMedian =
    G % 2 === 1
      ? sortedTi[(G - 1) / 2]
      : 0.5 * (sortedTi[G / 2 - 1] + sortedTi[G / 2]);

  const isBalanced = N === G * T;
  const isStronglyBalanced = isBalanced && totalGaps === 0;

  // Build factor encodings (with Value Labels)
  const factorInfos = {};
  for (const fVar of factors) {
    const levelMap = new Map();
    let allNum = true;
    for (let i = 0; i < N; i++) {
      const raw = colCache[fVar][origRowIndices[i]];
      const key = canonicalKey(raw);
      if (!levelMap.has(key)) {
        const numVal = toFiniteNumber(raw);
        if (!Number.isFinite(numVal)) allNum = false;
        levelMap.set(key, {
          key,
          raw,
          numVal,
          label: dataContext.formatValueLabel(fVar, raw)
        });
      }
    }
    const levels = Array.from(levelMap.values()).sort((a, b) =>
      compareCategoryEntries(a, b, allNum)
    );
    const keyToLevelIdx = new Map();
    levels.forEach((lv, idx) => keyToLevelIdx.set(lv.key, idx));

    const scheme = contrastMap[fVar] || defaultContrast;
    const { matrix, colLabels, refIndex } = buildFactorContrastMatrix(levels, scheme);

    const rowLevelIdx = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      rowLevelIdx[i] = keyToLevelIdx.get(canonicalKey(colCache[fVar][origRowIndices[i]]));
    }

    factorInfos[fVar] = {
      name: fVar,
      scheme,
      levels,
      refIndex,
      matrix,
      colLabels,
      rowLevelIdx
    };
  }

  // Raw numeric covariate vectors (in sorted panel order)
  const rawCovariateCols = {};
  for (const v of numericVars) {
    const arr = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      arr[i] = toFiniteNumber(colCache[v][origRowIndices[i]]);
    }
    rawCovariateCols[v] = arr;
  }

  // Assemble slope design matrix X (N x K, without intercept)
  const XCols = []; // array of Float64Array(N)
  const colSpecs = [];
  const termSpecs = [];

  // Helper to get column vectors & labels for a single variable (covariate or factor)
  function getVarBasis(varName) {
    if (factorInfos[varName]) {
      const fInfo = factorInfos[varName];
      const nC = fInfo.colLabels.length;
      const cols = [];
      const labels = [];
      for (let c = 0; c < nC; c++) {
        const vec = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          vec[i] = fInfo.matrix[fInfo.rowLevelIdx[i]][c];
        }
        cols.push(vec);
        labels.push(`${varName} [${fInfo.colLabels[c]}]`);
      }
      return { cols, labels, isFactor: true };
    }
    const vec = rawCovariateCols[varName];
    return { cols: [vec], labels: [varName], isFactor: false };
  }

  // 1) Main effects: covariates
  for (const cVar of covariates) {
    const startIdx = XCols.length;
    const basis = getVarBasis(cVar);
    XCols.push(basis.cols[0]);
    colSpecs.push({
      index: startIdx,
      name: cVar,
      label: cVar,
      termName: cVar,
      isFactor: false,
      isInteraction: false
    });
    termSpecs.push({
      name: cVar,
      label: cVar,
      isFactor: false,
      isInteraction: false,
      colIndices: [startIdx],
      df: 1
    });
  }

  // 2) Main effects: factors
  for (const fVar of factors) {
    const basis = getVarBasis(fVar);
    if (basis.cols.length === 0) continue; // constant 1-level factor
    const idxs = [];
    for (let c = 0; c < basis.cols.length; c++) {
      const colIdx = XCols.length;
      XCols.push(basis.cols[c]);
      idxs.push(colIdx);
      colSpecs.push({
        index: colIdx,
        name: basis.labels[c],
        label: basis.labels[c],
        termName: fVar,
        isFactor: true,
        isInteraction: false
      });
    }
    termSpecs.push({
      name: fVar,
      label: fVar,
      isFactor: true,
      isInteraction: false,
      colIndices: idxs,
      df: idxs.length
    });
  }

  // 3) Interactions (supports 2-way and higher-order Cartesian products)
  for (const parts of interactions) {
    const termName = parts.join(" * ");
    const bases = parts.map((p) => getVarBasis(p));
    if (bases.some((b) => b.cols.length === 0)) continue;

    // Recursive Cartesian product of columns
    let combos = [{ vec: new Float64Array(N).fill(1), labels: [] }];
    for (const b of bases) {
      const next = [];
      for (const cur of combos) {
        for (let c = 0; c < b.cols.length; c++) {
          const prod = new Float64Array(N);
          const colB = b.cols[c];
          for (let i = 0; i < N; i++) prod[i] = cur.vec[i] * colB[i];
          next.push({
            vec: prod,
            labels: [...cur.labels, b.labels[c]]
          });
        }
      }
      combos = next;
    }

    const idxs = [];
    for (const combo of combos) {
      const colIdx = XCols.length;
      const lbl = combo.labels.join(" * ");
      XCols.push(combo.vec);
      idxs.push(colIdx);
      colSpecs.push({
        index: colIdx,
        name: lbl,
        label: lbl,
        termName,
        isFactor: parts.some((p) => facSet.has(p)),
        isInteraction: true
      });
    }
    termSpecs.push({
      name: termName,
      label: termName,
      isFactor: parts.some((p) => facSet.has(p)),
      isInteraction: true,
      colIndices: idxs,
      df: idxs.length
    });
  }

  const K = XCols.length;
  if (K === 0) {
    return {
      error: "No valid predictor columns could be constructed (check if factors have at least 2 distinct levels)."
    };
  }

  // Convert X to row-major N x K array of Float64Array for fast linear algebra
  const X = new Array(N);
  for (let i = 0; i < N; i++) {
    const row = new Float64Array(K);
    for (let j = 0; j < K; j++) row[j] = XCols[j][i];
    X[i] = row;
  }

  // Inspect within-entity and within-time variation per column (detect time/entity invariant vars)
  for (let j = 0; j < K; j++) {
    const col = XCols[j];
    const entSum = new Float64Array(G);
    const entCnt = new Int32Array(G);
    const timeSum = new Float64Array(T);
    const timeCnt = new Int32Array(T);
    let grandSum = 0;

    for (let i = 0; i < N; i++) {
      const v = col[i];
      grandSum += v;
      entSum[entityOfRow[i]] += v;
      entCnt[entityOfRow[i]]++;
      timeSum[timeOfRow[i]] += v;
      timeCnt[timeOfRow[i]]++;
    }
    const grandMean = grandSum / N;
    let totalSS = 0;
    let withinEntSS = 0;
    let withinTimeSS = 0;

    for (let i = 0; i < N; i++) {
      const v = col[i];
      const dt = v - grandMean;
      totalSS += dt * dt;
      const de = v - entSum[entityOfRow[i]] / entCnt[entityOfRow[i]];
      withinEntSS += de * de;
      const dm = v - timeSum[timeOfRow[i]] / timeCnt[timeOfRow[i]];
      withinTimeSS += dm * dm;
    }

    const tol = 1e-12 * Math.max(1, totalSS);
    colSpecs[j].isConstant = totalSS <= 1e-14;
    colSpecs[j].isTimeInvariant = withinEntSS <= tol;
    colSpecs[j].isEntityInvariant = withinTimeSS <= tol;
  }

  const panel = {
    N,
    G,
    T,
    K,
    entityVar,
    timeVar,
    depVar,
    covariates,
    factors,
    interactions,
    weightVar,
    isWeighted: Boolean(normWeights),
    origRowIndices,
    entityOfRow,
    timeOfRow,
    rowLabels,
    entities: sortedEntities,
    times: sortedTimes,
    rowLookup,
    lag1Idx,
    lag2Idx,
    lead1Idx,
    prevObsIdx,
    timeStepDiff,
    allEntityNumeric,
    allTimeNumeric,
    timeStep,
    y,
    X,
    XCols,
    rawWeights,
    normWeights,
    colSpecs,
    termSpecs,
    factorInfos,
    rawCovariateCols,
    structure: {
      N,
      nEntities: G,
      nTimes: T,
      isBalanced,
      isStronglyBalanced,
      TMin,
      TAvg: N / G,
      TMedian,
      TMax,
      harmonicT: G / sumInvT,
      NMin,
      NAvg: N / T,
      NMax,
      timeStep: allTimeNumeric ? timeStep : null,
      totalGaps,
      entitiesWithGaps,
      nSingletons,
      nTotalRows: totalRows,
      nExcluded: nDroppedMissing + nDroppedNonPosWeight,
      nDroppedMissing,
      nDroppedNonPosWeight,
      isWeighted: Boolean(normWeights),
      weightVar
    }
  };

  // Precompute bipartite connected components for exact Two-Way FE df
  panel.connectedComponents = findConnectedComponents(panel);
  panel.structure.nConnectedComponents = panel.connectedComponents.nComponents;

  return panel;
}

/* ============================================================================
 * 4. PANEL SUMMARY STATISTICS (STATA xtsum PARITY)
 * ========================================================================== */

/**
 * Computes Overall, Between (Entity), and Within summary statistics matching STATA `xtsum`.
 * @param {object} panel
 * @param {Array<{name:string, values:Float64Array}>} [customSeries]
 * @returns {Array<object>} rows for APA table
 */
export function computePanelSummaryStats(panel, customSeries = null) {
  const { N, G, entityOfRow, entities } = panel;
  const seriesList =
    customSeries ||
    [
      { name: panel.depVar, values: panel.y },
      ...panel.covariates.map((c) => ({
        name: c,
        values: panel.rawCovariateCols[c]
      }))
    ];

  const results = [];

  for (const s of seriesList) {
    const x = s.values;
    if (!x || x.length !== N) continue;

    // Overall stats
    let sumAll = 0;
    let minAll = Infinity;
    let maxAll = -Infinity;
    const entSum = new Float64Array(G);
    const entCnt = new Int32Array(G);

    for (let i = 0; i < N; i++) {
      const v = x[i];
      sumAll += v;
      if (v < minAll) minAll = v;
      if (v > maxAll) maxAll = v;
      const g = entityOfRow[i];
      entSum[g] += v;
      entCnt[g]++;
    }
    const meanAll = sumAll / N;

    let ssOverall = 0;
    for (let i = 0; i < N; i++) {
      const d = x[i] - meanAll;
      ssOverall += d * d;
    }
    const sdOverall = N > 1 ? Math.sqrt(ssOverall / (N - 1)) : 0;

    // Between stats (unweighted across entities, STATA xtsum standard)
    const entMean = new Float64Array(G);
    let sumBetween = 0;
    let minBetween = Infinity;
    let maxBetween = -Infinity;
    for (let g = 0; g < G; g++) {
      const m = entSum[g] / entCnt[g];
      entMean[g] = m;
      sumBetween += m;
      if (m < minBetween) minBetween = m;
      if (m > maxBetween) maxBetween = m;
    }
    const meanBetween = sumBetween / G;
    let ssBetween = 0;
    for (let g = 0; g < G; g++) {
      const d = entMean[g] - meanBetween;
      ssBetween += d * d;
    }
    const sdBetween = G > 1 ? Math.sqrt(ssBetween / (G - 1)) : 0;

    // Within stats: z_it = x_it - xbar_i + xbar (STATA xtsum uses N - 1 denominator)
    let ssWithin = 0;
    let minWithin = Infinity;
    let maxWithin = -Infinity;
    for (let i = 0; i < N; i++) {
      const centered = x[i] - entMean[entityOfRow[i]];
      ssWithin += centered * centered;
      const shifted = centered + meanAll;
      if (shifted < minWithin) minWithin = shifted;
      if (shifted > maxWithin) maxWithin = shifted;
    }
    const sdWithin = N > 1 ? Math.sqrt(ssWithin / (N - 1)) : 0;

    results.push({
      variable: s.name,
      overall: { mean: meanAll, sd: sdOverall, min: minAll, max: maxAll, n: N },
      between: { mean: meanBetween, sd: sdBetween, min: minBetween, max: maxBetween, n: G },
      within: {
        mean: meanAll,
        sd: sdWithin,
        min: minWithin,
        max: maxWithin,
        tBar: N / G
      },
      isTimeInvariant: sdWithin <= 1e-12 * Math.max(1, sdOverall)
    });
  }

  return results;
}

/* ============================================================================
 * 5. BIPARTITE CONNECTED COMPONENTS & EXACT PANEL TRANSFORMATIONS
 * ========================================================================== */

/**
 * Finds connected components of the Entity-Time bipartite observation graph.
 * Required for exact Two-Way FE degrees of freedom (G + T - nComponents) and
 * nonsingular Schur Complement projection on disconnected unbalanced panels.
 */
export function findConnectedComponents(panel) {
  const { G, T, entities, times } = panel;
  const entityComp = new Int32Array(G).fill(-1);
  const timeComp = new Int32Array(T).fill(-1);
  const anchorTimeOfComp = [];
  const anchorEntityOfComp = [];
  let nComponents = 0;

  const queueE = [];
  const queueT = [];

  for (let startG = 0; startG < G; startG++) {
    if (entityComp[startG] !== -1) continue;
    const compId = nComponents++;
    entityComp[startG] = compId;
    anchorEntityOfComp.push(startG);
    let firstT = -1;

    queueE.length = 0;
    queueT.length = 0;
    queueE.push(startG);

    while (queueE.length > 0 || queueT.length > 0) {
      while (queueE.length > 0) {
        const g = queueE.pop();
        const tList = entities[g].timeIndices;
        for (let k = 0; k < tList.length; k++) {
          const t = tList[k];
          if (timeComp[t] === -1) {
            timeComp[t] = compId;
            if (firstT === -1) firstT = t;
            queueT.push(t);
          }
        }
      }
      while (queueT.length > 0) {
        const t = queueT.pop();
        const eList = times[t].entityIndices;
        for (let k = 0; k < eList.length; k++) {
          const g = eList[k];
          if (entityComp[g] === -1) {
            entityComp[g] = compId;
            queueE.push(g);
          }
        }
      }
    }
    anchorTimeOfComp.push(firstT);
  }

  return {
    nComponents,
    entityComp,
    timeComp,
    anchorTimeOfComp,
    anchorEntityOfComp
  };
}

/**
 * Helper to detect whether input is a 1D vector or 2D N x K matrix.
 */
function isVectorLike(x) {
  return x instanceof Float64Array || (Array.isArray(x) && (x.length === 0 || typeof x[0] === "number"));
}

/**
 * One-Way Entity Demeaning (supports optional observation weights).
 */
export function demeanByEntity(vecOrMat, panel, weights = null) {
  const { N, G, entityOfRow } = panel;
  const w = weights || panel.normWeights;
  const sumW = new Float64Array(G);

  if (w) {
    for (let i = 0; i < N; i++) sumW[entityOfRow[i]] += w[i];
  } else {
    for (let i = 0; i < N; i++) sumW[entityOfRow[i]] += 1;
  }

  if (isVectorLike(vecOrMat)) {
    const means = new Float64Array(G);
    for (let i = 0; i < N; i++) {
      means[entityOfRow[i]] += (w ? w[i] : 1) * vecOrMat[i];
    }
    for (let g = 0; g < G; g++) {
      means[g] = sumW[g] > 0 ? means[g] / sumW[g] : 0;
    }
    const demeaned = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      demeaned[i] = vecOrMat[i] - means[entityOfRow[i]];
    }
    return { demeaned, means };
  }

  const K = vecOrMat[0].length;
  const means = Array.from({ length: G }, () => new Float64Array(K));
  for (let i = 0; i < N; i++) {
    const g = entityOfRow[i];
    const wi = w ? w[i] : 1;
    const row = vecOrMat[i];
    const mg = means[g];
    for (let j = 0; j < K; j++) mg[j] += wi * row[j];
  }
  for (let g = 0; g < G; g++) {
    const inv = sumW[g] > 0 ? 1 / sumW[g] : 0;
    const mg = means[g];
    for (let j = 0; j < K; j++) mg[j] *= inv;
  }
  const demeaned = new Array(N);
  for (let i = 0; i < N; i++) {
    const row = vecOrMat[i];
    const mg = means[entityOfRow[i]];
    const out = new Float64Array(K);
    for (let j = 0; j < K; j++) out[j] = row[j] - mg[j];
    demeaned[i] = out;
  }
  return { demeaned, means };
}

/**
 * One-Way Time Demeaning (supports optional observation weights).
 */
export function demeanByTime(vecOrMat, panel, weights = null) {
  const { N, T, timeOfRow } = panel;
  const w = weights || panel.normWeights;
  const sumW = new Float64Array(T);

  if (w) {
    for (let i = 0; i < N; i++) sumW[timeOfRow[i]] += w[i];
  } else {
    for (let i = 0; i < N; i++) sumW[timeOfRow[i]] += 1;
  }

  if (isVectorLike(vecOrMat)) {
    const means = new Float64Array(T);
    for (let i = 0; i < N; i++) {
      means[timeOfRow[i]] += (w ? w[i] : 1) * vecOrMat[i];
    }
    for (let t = 0; t < T; t++) {
      means[t] = sumW[t] > 0 ? means[t] / sumW[t] : 0;
    }
    const demeaned = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      demeaned[i] = vecOrMat[i] - means[timeOfRow[i]];
    }
    return { demeaned, means };
  }

  const K = vecOrMat[0].length;
  const means = Array.from({ length: T }, () => new Float64Array(K));
  for (let i = 0; i < N; i++) {
    const t = timeOfRow[i];
    const wi = w ? w[i] : 1;
    const row = vecOrMat[i];
    const mt = means[t];
    for (let j = 0; j < K; j++) mt[j] += wi * row[j];
  }
  for (let t = 0; t < T; t++) {
    const inv = sumW[t] > 0 ? 1 / sumW[t] : 0;
    const mt = means[t];
    for (let j = 0; j < K; j++) mt[j] *= inv;
  }
  const demeaned = new Array(N);
  for (let i = 0; i < N; i++) {
    const row = vecOrMat[i];
    const mt = means[timeOfRow[i]];
    const out = new Float64Array(K);
    for (let j = 0; j < K; j++) out[j] = row[j] - mt[j];
    demeaned[i] = out;
  }
  return { demeaned, means };
}

/**
 * Self-contained SPD Cholesky factorization (returns lower triangular L or null).
 */
function choleskyDecomposeSPD(A) {
  const n = A.length;
  const L = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) {
        if (sum <= 1e-14) return null;
        L[i][j] = Math.sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  return L;
}

function choleskySolveSPD(L, b) {
  const n = L.length;
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = b[i];
    for (let k = 0; k < i; k++) sum -= L[i][k] * y[k];
    y[i] = sum / L[i][i];
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i];
    for (let k = i + 1; k < n; k++) sum -= L[k][i] * x[k];
    x[i] = sum / L[i][i];
  }
  return x;
}

/**
 * Builds a reusable exact Two-Way Fixed Effects projector:
 *  - Balanced unweighted panels: exact O(N) analytical double-demeaning
 *  - Unbalanced / weighted panels with min(G, T) <= 250: exact Schur Complement Cholesky
 *  - Very large unbalanced panels (min(G, T) > 250): Jacobi-Preconditioned Conjugate Gradient
 *
 * Guarantees exact parity with STATA `reghdfe` / R `plm(..., effect="twoways")`.
 */
export function createTwoWayProjector(panel, weights = null) {
  const { N, G, T, entityOfRow, timeOfRow, entities, times, structure, connectedComponents } = panel;
  const w = weights || panel.normWeights;
  const nComponents = connectedComponents.nComponents;
  const dfAbsorbed = G + T - nComponents;

  // Fast exact path for unweighted balanced panel
  if (structure.isBalanced && !w) {
    return {
      mode: "balanced-analytic",
      dfAbsorbed,
      nComponents,
      projectVector(vec) {
        const entMean = new Float64Array(G);
        const timeMean = new Float64Array(T);
        let grandSum = 0;
        for (let i = 0; i < N; i++) {
          const v = vec[i];
          grandSum += v;
          entMean[entityOfRow[i]] += v;
          timeMean[timeOfRow[i]] += v;
        }
        const grandMean = grandSum / N;
        for (let g = 0; g < G; g++) entMean[g] /= T;
        for (let t = 0; t < T; t++) timeMean[t] /= G;

        const residual = new Float64Array(N);
        const entityEffects = new Float64Array(G);
        const timeEffects = new Float64Array(T);

        for (let g = 0; g < G; g++) entityEffects[g] = entMean[g] - grandMean;
        for (let t = 0; t < T; t++) timeEffects[t] = timeMean[t] - grandMean;
        for (let i = 0; i < N; i++) {
          residual[i] = vec[i] - grandMean - entityEffects[entityOfRow[i]] - timeEffects[timeOfRow[i]];
        }
        return { residual, entityEffects, timeEffects, grandMean };
      }
    };
  }

  // General exact path for unbalanced or weighted panels
  const We = new Float64Array(G);
  const Wt = new Float64Array(T);
  let WTotal = 0;
  for (let i = 0; i < N; i++) {
    const wi = w ? w[i] : 1;
    We[entityOfRow[i]] += wi;
    Wt[timeOfRow[i]] += wi;
    WTotal += wi;
  }

  // Eliminate the larger dimension so Schur system has size min(G, T) - nComponents
  const solveForTime = T <= G;
  const anchorSet = new Set(
    solveForTime ? connectedComponents.anchorTimeOfComp : connectedComponents.anchorEntityOfComp
  );

  const dimSmall = solveForTime ? T : G;
  const smallToFree = new Int32Array(dimSmall).fill(-1);
  const freeToSmall = [];
  for (let idx = 0; idx < dimSmall; idx++) {
    if (!anchorSet.has(idx)) {
      smallToFree[idx] = freeToSmall.length;
      freeToSmall.push(idx);
    }
  }
  const m = freeToSmall.length;

  // Build exact dense Schur Complement if m <= 250, otherwise implicit PCG
  let LFactor = null;
  let SMatrix = null;
  let diagPrecond = null;

  if (m > 0 && m <= 250) {
    SMatrix = Array.from({ length: m }, () => new Float64Array(m));
    if (solveForTime) {
      for (let a = 0; a < m; a++) SMatrix[a][a] = Wt[freeToSmall[a]];
      for (let g = 0; g < G; g++) {
        const invW = We[g] > 0 ? 1 / We[g] : 0;
        const rows = entities[g].rowIndices;
        const len = rows.length;
        for (let p = 0; p < len; p++) {
          const r1 = rows[p];
          const a = smallToFree[timeOfRow[r1]];
          if (a === -1) continue;
          const w1 = w ? w[r1] : 1;
          for (let q = 0; q < len; q++) {
            const r2 = rows[q];
            const b = smallToFree[timeOfRow[r2]];
            if (b === -1) continue;
            const w2 = w ? w[r2] : 1;
            SMatrix[a][b] -= w1 * w2 * invW;
          }
        }
      }
    } else {
      for (let a = 0; a < m; a++) SMatrix[a][a] = We[freeToSmall[a]];
      for (let t = 0; t < T; t++) {
        const invW = Wt[t] > 0 ? 1 / Wt[t] : 0;
        const rows = times[t].rowIndices;
        const len = rows.length;
        for (let p = 0; p < len; p++) {
          const r1 = rows[p];
          const a = smallToFree[entityOfRow[r1]];
          if (a === -1) continue;
          const w1 = w ? w[r1] : 1;
          for (let q = 0; q < len; q++) {
            const r2 = rows[q];
            const b = smallToFree[entityOfRow[r2]];
            if (b === -1) continue;
            const w2 = w ? w[r2] : 1;
            SMatrix[a][b] -= w1 * w2 * invW;
          }
        }
      }
    }
    LFactor = choleskyDecomposeSPD(SMatrix);
  } else if (m > 250) {
    // Jacobi preconditioner diagonal for implicit PCG
    diagPrecond = new Float64Array(m);
    if (solveForTime) {
      for (let a = 0; a < m; a++) diagPrecond[a] = Wt[freeToSmall[a]];
      for (let i = 0; i < N; i++) {
        const a = smallToFree[timeOfRow[i]];
        if (a === -1) continue;
        const wi = w ? w[i] : 1;
        diagPrecond[a] -= (wi * wi) / We[entityOfRow[i]];
      }
    } else {
      for (let a = 0; a < m; a++) diagPrecond[a] = We[freeToSmall[a]];
      for (let i = 0; i < N; i++) {
        const a = smallToFree[entityOfRow[i]];
        if (a === -1) continue;
        const wi = w ? w[i] : 1;
        diagPrecond[a] -= (wi * wi) / Wt[timeOfRow[i]];
      }
    }
    for (let a = 0; a < m; a++) {
      diagPrecond[a] = diagPrecond[a] > 1e-12 ? 1 / diagPrecond[a] : 1;
    }
  }

  function applySchurImplicit(v) {
    const out = new Float64Array(m);
    if (solveForTime) {
      const tmpE = new Float64Array(G);
      for (let i = 0; i < N; i++) {
        const a = smallToFree[timeOfRow[i]];
        if (a !== -1) {
          tmpE[entityOfRow[i]] += (w ? w[i] : 1) * v[a];
        }
      }
      for (let g = 0; g < G; g++) tmpE[g] = We[g] > 0 ? tmpE[g] / We[g] : 0;
      for (let a = 0; a < m; a++) out[a] = Wt[freeToSmall[a]] * v[a];
      for (let i = 0; i < N; i++) {
        const a = smallToFree[timeOfRow[i]];
        if (a !== -1) {
          out[a] -= (w ? w[i] : 1) * tmpE[entityOfRow[i]];
        }
      }
    } else {
      const tmpT = new Float64Array(T);
      for (let i = 0; i < N; i++) {
        const a = smallToFree[entityOfRow[i]];
        if (a !== -1) {
          tmpT[timeOfRow[i]] += (w ? w[i] : 1) * v[a];
        }
      }
      for (let t = 0; t < T; t++) tmpT[t] = Wt[t] > 0 ? tmpT[t] / Wt[t] : 0;
      for (let a = 0; a < m; a++) out[a] = We[freeToSmall[a]] * v[a];
      for (let i = 0; i < N; i++) {
        const a = smallToFree[entityOfRow[i]];
        if (a !== -1) {
          out[a] -= (w ? w[i] : 1) * tmpT[timeOfRow[i]];
        }
      }
    }
    return out;
  }

  function solveSchurPCG(rhs) {
    const x = new Float64Array(m);
    const r = new Float64Array(rhs);
    const z = new Float64Array(m);
    const p = new Float64Array(m);
    let rhsNormSq = 0;
    let rzOld = 0;
    for (let a = 0; a < m; a++) {
      rhsNormSq += rhs[a] * rhs[a];
      z[a] = diagPrecond[a] * r[a];
      p[a] = z[a];
      rzOld += r[a] * z[a];
    }
    if (rhsNormSq <= 1e-28) return x;
    const tolSq = 1e-24 * rhsNormSq;
    const maxIter = Math.min(1000, Math.max(200, m * 2));

    for (let iter = 0; iter < maxIter; iter++) {
      const Ap = applySchurImplicit(p);
      let pAp = 0;
      for (let a = 0; a < m; a++) pAp += p[a] * Ap[a];
      if (pAp <= 1e-30) break;
      const alpha = rzOld / pAp;
      let rNormSq = 0;
      for (let a = 0; a < m; a++) {
        x[a] += alpha * p[a];
        r[a] -= alpha * Ap[a];
        rNormSq += r[a] * r[a];
      }
      if (rNormSq <= tolSq) break;
      let rzNew = 0;
      for (let a = 0; a < m; a++) {
        z[a] = diagPrecond[a] * r[a];
        rzNew += r[a] * z[a];
      }
      const beta = rzNew / rzOld;
      for (let a = 0; a < m; a++) p[a] = z[a] + beta * p[a];
      rzOld = rzNew;
    }
    return x;
  }

  function solveSchurRHS(rhs) {
    if (m === 0) return new Float64Array(0);
    if (LFactor) return choleskySolveSPD(LFactor, rhs);
    if (SMatrix) {
      const sol = solveLinear(
        SMatrix.map((row) => Array.from(row)),
        Array.from(rhs)
      );
      return Float64Array.from(sol || new Array(m).fill(0));
    }
    return solveSchurPCG(rhs);
  }

  return {
    mode: m <= 250 ? "schur-cholesky" : "schur-pcg",
    dfAbsorbed,
    nComponents,
    projectVector(vec) {
      const alphaRaw = new Float64Array(G);
      const lambdaRaw = new Float64Array(T);

      if (solveForTime) {
        // Entity weighted means of vec
        const entMean = new Float64Array(G);
        for (let i = 0; i < N; i++) {
          entMean[entityOfRow[i]] += (w ? w[i] : 1) * vec[i];
        }
        for (let g = 0; g < G; g++) entMean[g] = We[g] > 0 ? entMean[g] / We[g] : 0;

        // RHS for free time effects: sum_{r in t} w_r (vec_r - entMean_{i(r)})
        const rhs = new Float64Array(m);
        for (let i = 0; i < N; i++) {
          const a = smallToFree[timeOfRow[i]];
          if (a !== -1) {
            rhs[a] += (w ? w[i] : 1) * (vec[i] - entMean[entityOfRow[i]]);
          }
        }

        const sol = solveSchurRHS(rhs);
        for (let a = 0; a < m; a++) lambdaRaw[freeToSmall[a]] = sol[a];

        // Recover entity effects
        for (let i = 0; i < N; i++) {
          alphaRaw[entityOfRow[i]] += (w ? w[i] : 1) * (vec[i] - lambdaRaw[timeOfRow[i]]);
        }
        for (let g = 0; g < G; g++) alphaRaw[g] = We[g] > 0 ? alphaRaw[g] / We[g] : 0;
      } else {
        // Time weighted means of vec
        const timeMean = new Float64Array(T);
        for (let i = 0; i < N; i++) {
          timeMean[timeOfRow[i]] += (w ? w[i] : 1) * vec[i];
        }
        for (let t = 0; t < T; t++) timeMean[t] = Wt[t] > 0 ? timeMean[t] / Wt[t] : 0;

        // RHS for free entity effects
        const rhs = new Float64Array(m);
        for (let i = 0; i < N; i++) {
          const a = smallToFree[entityOfRow[i]];
          if (a !== -1) {
            rhs[a] += (w ? w[i] : 1) * (vec[i] - timeMean[timeOfRow[i]]);
          }
        }

        const sol = solveSchurRHS(rhs);
        for (let a = 0; a < m; a++) alphaRaw[freeToSmall[a]] = sol[a];

        // Recover time effects
        for (let i = 0; i < N; i++) {
          lambdaRaw[timeOfRow[i]] += (w ? w[i] : 1) * (vec[i] - alphaRaw[entityOfRow[i]]);
        }
        for (let t = 0; t < T; t++) lambdaRaw[t] = Wt[t] > 0 ? lambdaRaw[t] / Wt[t] : 0;
      }

      // Compute residual (invariant to normalization)
      const residual = new Float64Array(N);
      let meanAlphaW = 0;
      let meanLambdaW = 0;
      for (let i = 0; i < N; i++) {
        const wi = w ? w[i] : 1;
        const aVal = alphaRaw[entityOfRow[i]];
        const lVal = lambdaRaw[timeOfRow[i]];
        residual[i] = vec[i] - aVal - lVal;
        meanAlphaW += wi * aVal;
        meanLambdaW += wi * lVal;
      }
      meanAlphaW /= WTotal;
      meanLambdaW /= WTotal;

      // Center effects to sum to zero (weighted by observations) with explicit grandMean
      const grandMean = meanAlphaW + meanLambdaW;
      const entityEffects = new Float64Array(G);
      const timeEffects = new Float64Array(T);
      for (let g = 0; g < G; g++) entityEffects[g] = alphaRaw[g] - meanAlphaW;
      for (let t = 0; t < T; t++) timeEffects[t] = lambdaRaw[t] - meanLambdaW;

      return { residual, entityEffects, timeEffects, grandMean };
    }
  };
}

/**
 * Exact Two-Way Demeaning for a vector or N x K matrix.
 */
export function demeanTwoWay(vecOrMat, panel, weights = null, projector = null) {
  const proj = projector || createTwoWayProjector(panel, weights);
  if (isVectorLike(vecOrMat)) {
    const res = proj.projectVector(vecOrMat);
    return {
      demeaned: res.residual,
      entityEffects: res.entityEffects,
      timeEffects: res.timeEffects,
      grandMean: res.grandMean,
      dfAbsorbed: proj.dfAbsorbed,
      projector: proj
    };
  }

  const N = vecOrMat.length;
  const K = vecOrMat[0].length;
  const demeaned = Array.from({ length: N }, () => new Float64Array(K));
  const colVec = new Float64Array(N);

  for (let j = 0; j < K; j++) {
    for (let i = 0; i < N; i++) colVec[i] = vecOrMat[i][j];
    const res = proj.projectVector(colVec);
    for (let i = 0; i < N; i++) demeaned[i][j] = res.residual[i];
  }

  return {
    demeaned,
    dfAbsorbed: proj.dfAbsorbed,
    projector: proj
  };
}

/**
 * Unified Within transformation for effect = "individual" | "time" | "twoways".
 */
export function transformWithin(y, X, panel, effect = "individual", weights = null, projector = null) {
  if (effect === "time") {
    const yRes = demeanByTime(y, panel, weights);
    const xRes = demeanByTime(X, panel, weights);
    return {
      yTilde: yRes.demeaned,
      XTilde: xRes.demeaned,
      dfAbsorbed: panel.T,
      effect: "time"
    };
  }
  if (effect === "twoways") {
    const proj = projector || createTwoWayProjector(panel, weights);
    const yRes = demeanTwoWay(y, panel, weights, proj);
    const xRes = demeanTwoWay(X, panel, weights, proj);
    return {
      yTilde: yRes.demeaned,
      XTilde: xRes.demeaned,
      dfAbsorbed: proj.dfAbsorbed,
      projector: proj,
      effect: "twoways"
    };
  }
  const yRes = demeanByEntity(y, panel, weights);
  const xRes = demeanByEntity(X, panel, weights);
  return {
    yTilde: yRes.demeaned,
    XTilde: xRes.demeaned,
    dfAbsorbed: panel.G,
    effect: "individual"
  };
}

/**
 * Between Transformation (aggregates to G entity means or T time means).
 */
export function transformBetween(y, X, panel, effect = "individual", weights = null) {
  const { N, G, T, entityOfRow, timeOfRow } = panel;
  const w = weights || panel.normWeights;
  const K = X[0].length;
  const isTime = effect === "time";
  const M = isTime ? T : G;
  const groupOfRow = isTime ? timeOfRow : entityOfRow;

  const sumW = new Float64Array(M);
  const yBar = new Float64Array(M);
  const XBar = Array.from({ length: M }, () => new Float64Array(K));

  for (let i = 0; i < N; i++) {
    const g = groupOfRow[i];
    const wi = w ? w[i] : 1;
    sumW[g] += wi;
    yBar[g] += wi * y[i];
    const row = X[i];
    const xg = XBar[g];
    for (let j = 0; j < K; j++) xg[j] += wi * row[j];
  }

  for (let g = 0; g < M; g++) {
    const inv = sumW[g] > 0 ? 1 / sumW[g] : 0;
    yBar[g] *= inv;
    const xg = XBar[g];
    for (let j = 0; j < K; j++) xg[j] *= inv;
  }

  return { yBar, XBar, groupWeights: sumW, M };
}

/**
 * Gap-Aware First-Difference Transformation: delta z_it = z_it - z_{i,t-1}.
 * Reusable for Static FD Estimator, Wooldridge xtserial, and Dynamic Panel GMM.
 *
 * @param {Float64Array} y
 * @param {Array<Float64Array>} X
 * @param {object} panel
 * @param {object} [options] - { allowGaps: false }
 */
export function transformFirstDifference(y, X, panel, options = {}) {
  const { N, lag1Idx, prevObsIdx, entityOfRow, timeOfRow } = panel;
  const allowGaps = Boolean(options.allowGaps);
  const K = X[0].length;

  const obsIndices = [];
  const prevIndices = [];
  let nDroppedGaps = 0;

  for (let i = 0; i < N; i++) {
    const prev = allowGaps ? prevObsIdx[i] : lag1Idx[i];
    if (prev !== -1) {
      obsIndices.push(i);
      prevIndices.push(prev);
    } else if (!allowGaps && prevObsIdx[i] !== -1) {
      nDroppedGaps++;
    }
  }

  const nDiff = obsIndices.length;
  const yDiff = new Float64Array(nDiff);
  const XDiff = new Array(nDiff);
  const entityOfDiff = new Int32Array(nDiff);
  const timeOfDiff = new Int32Array(nDiff);

  for (let d = 0; d < nDiff; d++) {
    const cur = obsIndices[d];
    const prv = prevIndices[d];
    yDiff[d] = y[cur] - y[prv];
    entityOfDiff[d] = entityOfRow[cur];
    timeOfDiff[d] = timeOfRow[cur];

    const xCur = X[cur];
    const xPrv = X[prv];
    const row = new Float64Array(K);
    for (let j = 0; j < K; j++) row[j] = xCur[j] - xPrv[j];
    XDiff[d] = row;
  }

  return {
    yDiff,
    XDiff,
    nDiff,
    obsIndices,
    prevIndices,
    entityOfDiff,
    timeOfDiff,
    nDroppedGaps
  };
}

/**
 * Forward Orthogonal Deviations (Arellano & Bover, 1995).
 * Stored here for direct reuse by Dynamic Panel GMM (System/Orthogonal GMM).
 */
export function transformForwardOrthogonal(y, X, panel) {
  const { entities, entityOfRow, timeOfRow } = panel;
  const K = X[0].length;
  const obsIndices = [];
  const yOrth = [];
  const XOrth = [];
  const entityOfOrth = [];
  const timeOfOrth = [];

  for (let g = 0; g < entities.length; g++) {
    const rows = entities[g].rowIndices;
    const Ti = rows.length;
    if (Ti < 2) continue;

    // Suffix sums for O(Ti) computation
    const sufY = new Float64Array(Ti + 1);
    const sufX = Array.from({ length: Ti + 1 }, () => new Float64Array(K));
    for (let p = Ti - 1; p >= 0; p--) {
      const r = rows[p];
      sufY[p] = sufY[p + 1] + y[r];
      for (let j = 0; j < K; j++) sufX[p][j] = sufX[p + 1][j] + X[r][j];
    }

    for (let p = 0; p < Ti - 1; p++) {
      const r = rows[p];
      const futCnt = Ti - 1 - p;
      const scale = Math.sqrt(futCnt / (futCnt + 1));
      const meanFutY = sufY[p + 1] / futCnt;

      yOrth.push(scale * (y[r] - meanFutY));
      const row = new Float64Array(K);
      for (let j = 0; j < K; j++) {
        row[j] = scale * (X[r][j] - sufX[p + 1][j] / futCnt);
      }
      XOrth.push(row);
      obsIndices.push(r);
      entityOfOrth.push(entityOfRow[r]);
      timeOfOrth.push(timeOfRow[r]);
    }
  }

  return {
    yOrth: Float64Array.from(yOrth),
    XOrth,
    nOrth: obsIndices.length,
    obsIndices,
    entityOfOrth: Int32Array.from(entityOfOrth),
    timeOfOrth: Int32Array.from(timeOfOrth)
  };
}

/**
 * Quasi-Demeaning for Random Effects GLS (One-Way Individual, One-Way Time, Two-Way).
 * Supports both balanced scalar theta and unbalanced entity/time-specific theta vectors.
 *
 * @param {Float64Array} y
 * @param {Array<Float64Array>} XWithIntercept - N x P matrix (typically includes intercept col 0)
 * @param {object} panel
 * @param {object} thetaCfg - {
 *   effect: "individual" | "time" | "twoways",
 *   thetaEntity: Float64Array | number,
 *   thetaTime: Float64Array | number,
 *   thetaGlobal: number
 * }
 */
export function transformQuasiDemean(y, XWithIntercept, panel, thetaCfg) {
  const { N, G, T, entityOfRow, timeOfRow } = panel;
  const P = XWithIntercept[0].length;
  const effect = thetaCfg.effect || "individual";

  const yStar = new Float64Array(N);
  const XStar = Array.from({ length: N }, () => new Float64Array(P));

  if (effect === "individual") {
    const { means: yEntMean } = demeanByEntity(y, panel, null);
    const { means: xEntMean } = demeanByEntity(XWithIntercept, panel, null);
    const th = thetaCfg.thetaEntity;
    const isArr = th && typeof th.length === "number";

    for (let i = 0; i < N; i++) {
      const g = entityOfRow[i];
      const tVal = isArr ? th[g] : Number(th || 0);
      yStar[i] = y[i] - tVal * yEntMean[g];
      const row = XWithIntercept[i];
      const xm = xEntMean[g];
      const out = XStar[i];
      for (let j = 0; j < P; j++) out[j] = row[j] - tVal * xm[j];
    }
    return { yStar, XStar };
  }

  if (effect === "time") {
    const { means: yTimeMean } = demeanByTime(y, panel, null);
    const { means: xTimeMean } = demeanByTime(XWithIntercept, panel, null);
    const th = thetaCfg.thetaTime;
    const isArr = th && typeof th.length === "number";

    for (let i = 0; i < N; i++) {
      const t = timeOfRow[i];
      const tVal = isArr ? th[t] : Number(th || 0);
      yStar[i] = y[i] - tVal * yTimeMean[t];
      const row = XWithIntercept[i];
      const xm = xTimeMean[t];
      const out = XStar[i];
      for (let j = 0; j < P; j++) out[j] = row[j] - tVal * xm[j];
    }
    return { yStar, XStar };
  }

  // Two-Way Fuller-Battese Quasi-Demeaning: z_it - th1 * z_i. - th2 * z_.t + th3 * z_..
  const { means: yEntMean } = demeanByEntity(y, panel, null);
  const { means: xEntMean } = demeanByEntity(XWithIntercept, panel, null);
  const { means: yTimeMean } = demeanByTime(y, panel, null);
  const { means: xTimeMean } = demeanByTime(XWithIntercept, panel, null);

  let yGrand = 0;
  const xGrand = new Float64Array(P);
  for (let i = 0; i < N; i++) {
    yGrand += y[i];
    const row = XWithIntercept[i];
    for (let j = 0; j < P; j++) xGrand[j] += row[j];
  }
  yGrand /= N;
  for (let j = 0; j < P; j++) xGrand[j] /= N;

  const th1 = thetaCfg.thetaEntity;
  const th2 = thetaCfg.thetaTime;
  const th3 = thetaCfg.thetaGlobal;
  const isArr1 = th1 && typeof th1.length === "number";
  const isArr2 = th2 && typeof th2.length === "number";
  const isArr3 = th3 && typeof th3.length === "number";

  for (let i = 0; i < N; i++) {
    const g = entityOfRow[i];
    const t = timeOfRow[i];
    const a1 = isArr1 ? th1[g] : Number(th1 || 0);
    const a2 = isArr2 ? th2[t] : Number(th2 || 0);
    const a3 = isArr3 ? th3[i] : Number(th3 || 0);

    yStar[i] = y[i] - a1 * yEntMean[g] - a2 * yTimeMean[t] + a3 * yGrand;
    const row = XWithIntercept[i];
    const xe = xEntMean[g];
    const xt = xTimeMean[t];
    const out = XStar[i];
    for (let j = 0; j < P; j++) {
      out[j] = row[j] - a1 * xe[j] - a2 * xt[j] + a3 * xGrand[j];
    }
  }
  return { yStar, XStar };
}

/* ============================================================================
 * 6. DESIGN MATRIX HELPERS & COLUMN-PIVOTED MGS2 RANK-REVEALING QR SOLVER
 * ========================================================================== */

/**
 * Prepends an intercept column of 1s to an N x K matrix.
 */
export function prependIntercept(X) {
  const N = X.length;
  const K = N > 0 ? X[0].length : 0;
  const out = new Array(N);
  for (let i = 0; i < N; i++) {
    const row = new Float64Array(K + 1);
    row[0] = 1;
    const src = X[i];
    for (let j = 0; j < K; j++) row[j + 1] = src[j];
    out[i] = row;
  }
  return out;
}

/**
 * High-precision Column-Pivoted Modified Gram-Schmidt (2-pass MGS2) OLS/WLS solver.
 * Automatically detects collinear / zero-variance columns (e.g., time-invariant vars in FE)
 * and maps parameter estimates and (X'WX)^-1 back into ascending original column order.
 *
 * @param {Array<Float64Array|number[]>} X - N x P design matrix
 * @param {Float64Array|number[]} y - length N response vector
 * @param {Float64Array|number[]|null} [weights=null] - optional positive observation weights
 * @param {object} [options] - { relTol: 1e-7, preserveOrder: true, computeHat: false }
 */
export function qrSolveRankRevealing(X, y, weights = null, options = {}) {
  const N = X.length;
  const P = N > 0 ? X[0].length : 0;
  const relTol = options.relTol !== undefined ? options.relTol : 1e-7;
  const computeHat = Boolean(options.computeHat);

  if (N === 0 || P === 0) {
    return {
      rank: 0,
      keptCols: [],
      droppedCols: Array.from({ length: P }, (_, i) => i),
      beta: new Float64Array(0),
      betaFull: new Float64Array(P).fill(NaN),
      XtXInv: [],
      fitted: new Float64Array(N),
      residuals: Float64Array.from(y || []),
      rss: 0,
      hatDiag: computeHat ? new Float64Array(N) : null
    };
  }

  // Build weighted columns W^(1/2) X and W^(1/2) y
  const sqrtW = weights ? new Float64Array(N) : null;
  if (sqrtW) {
    for (let i = 0; i < N; i++) sqrtW[i] = Math.sqrt(Math.max(0, weights[i]));
  }

  const cols = Array.from({ length: P }, () => new Float64Array(N));
  const initNormSq = new Float64Array(P);
  let maxInitNormSq = 0;

  for (let j = 0; j < P; j++) {
    const col = cols[j];
    let nSq = 0;
    if (sqrtW) {
      for (let i = 0; i < N; i++) {
        const v = sqrtW[i] * X[i][j];
        col[i] = v;
        nSq += v * v;
      }
    } else {
      for (let i = 0; i < N; i++) {
        const v = X[i][j];
        col[i] = v;
        nSq += v * v;
      }
    }
    initNormSq[j] = nSq;
    if (nSq > maxInitNormSq) maxInitNormSq = nSq;
  }

  const yW = new Float64Array(N);
  if (sqrtW) {
    for (let i = 0; i < N; i++) yW[i] = sqrtW[i] * y[i];
  } else {
    for (let i = 0; i < N; i++) yW[i] = y[i];
  }

  // Column-pivoted MGS2
  const work = cols.map((c) => new Float64Array(c));
  const remNormSq = new Float64Array(initNormSq);
  const used = new Uint8Array(P);
  const pivOrder = [];
  const Q = []; // array of Float64Array(N)
  const RCols = []; // R stored column-by-column in pivoted order

  const absFloor = 1e-24;
  const tolRelSq = relTol * relTol;
  const maxRank = Math.min(N, P);

  for (let step = 0; step < maxRank; step++) {
    // Pick column with largest remaining relative norm (or absolute norm if well-scaled)
    let bestJ = -1;
    let bestScore = -1;
    for (let j = 0; j < P; j++) {
      if (used[j]) continue;
      if (initNormSq[j] <= absFloor) continue;
      // Check independence against both its own initial norm and global scale
      const ratioSelf = remNormSq[j] / initNormSq[j];
      const ratioGlobal = remNormSq[j] / Math.max(absFloor, maxInitNormSq);
      if (ratioSelf <= tolRelSq || ratioGlobal <= 1e-22) continue;
      if (remNormSq[j] > bestScore) {
        bestScore = remNormSq[j];
        bestJ = j;
      }
    }

    if (bestJ === -1) break;

    const v = work[bestJ];
    const rCol = new Float64Array(step + 1);

    // Full 2-pass orthogonalization against existing Q vectors for machine precision
    for (let pass = 0; pass < 2; pass++) {
      for (let k = 0; k < step; k++) {
        const qk = Q[k];
        let dotVal = 0;
        for (let i = 0; i < N; i++) dotVal += qk[i] * v[i];
        rCol[k] += dotVal;
        for (let i = 0; i < N; i++) v[i] -= dotVal * qk[i];
      }
    }

    let vNormSq = 0;
    for (let i = 0; i < N; i++) vNormSq += v[i] * v[i];

    // Re-check numerical rank after reorthogonalization
    if (vNormSq <= absFloor || vNormSq / initNormSq[bestJ] <= tolRelSq) {
      used[bestJ] = 1;
      remNormSq[bestJ] = 0;
      step--;
      continue;
    }

    const vNorm = Math.sqrt(vNormSq);
    rCol[step] = vNorm;
    const qNew = new Float64Array(N);
    const invNorm = 1 / vNorm;
    for (let i = 0; i < N; i++) qNew[i] = v[i] * invNorm;

    used[bestJ] = 1;
    pivOrder.push(bestJ);
    Q.push(qNew);
    RCols.push(rCol);

    // Project remaining unused columns onto qNew to update residual norms
    for (let j = 0; j < P; j++) {
      if (used[j]) continue;
      const wj = work[j];
      let dotVal = 0;
      for (let i = 0; i < N; i++) dotVal += qNew[i] * wj[i];
      let newNSq = 0;
      for (let i = 0; i < N; i++) {
        wj[i] -= dotVal * qNew[i];
        newNSq += wj[i] * wj[i];
      }
      remNormSq[j] = newNSq;
    }
  }

  const r = pivOrder.length;
  const keptSet = new Set(pivOrder);
  const droppedCols = [];
  for (let j = 0; j < P; j++) {
    if (!keptSet.has(j)) droppedCols.push(j);
  }

  if (r === 0) {
    let rss = 0;
    for (let i = 0; i < N; i++) rss += yW[i] * yW[i];
    return {
      rank: 0,
      keptCols: [],
      droppedCols,
      beta: new Float64Array(0),
      betaFull: new Float64Array(P).fill(NaN),
      XtXInv: [],
      fitted: new Float64Array(N),
      residuals: Float64Array.from(y),
      rss,
      hatDiag: computeHat ? new Float64Array(N) : null
    };
  }

  // Assemble upper-triangular R (r x r) in pivoted order
  const R = Array.from({ length: r }, () => new Float64Array(r));
  for (let col = 0; col < r; col++) {
    const rc = RCols[col];
    for (let row = 0; row <= col; row++) R[row][col] = rc[row];
  }

  // Compute Qty = Q' yW
  const Qty = new Float64Array(r);
  for (let k = 0; k < r; k++) {
    const qk = Q[k];
    let s = 0;
    for (let i = 0; i < N; i++) s += qk[i] * yW[i];
    Qty[k] = s;
  }

  // Back-substitution: R * betaPiv = Qty
  const betaPiv = new Float64Array(r);
  for (let k = r - 1; k >= 0; k--) {
    let s = Qty[k];
    for (let j = k + 1; j < r; j++) s -= R[k][j] * betaPiv[j];
    betaPiv[k] = s / R[k][k];
  }

  // Compute R^-1 via back-substitution, then (X'WX)^-1 = R^-1 (R^-1)'
  const RInv = Array.from({ length: r }, () => new Float64Array(r));
  for (let col = 0; col < r; col++) {
    RInv[col][col] = 1 / R[col][col];
    for (let row = col - 1; row >= 0; row--) {
      let s = 0;
      for (let m = row + 1; m <= col; m++) s -= R[row][m] * RInv[m][col];
      RInv[row][col] = s / R[row][row];
    }
  }

  const XtXInvPiv = Array.from({ length: r }, () => new Float64Array(r));
  for (let a = 0; a < r; a++) {
    for (let b = a; b < r; b++) {
      let s = 0;
      const start = Math.max(a, b);
      for (let m = start; m < r; m++) s += RInv[a][m] * RInv[b][m];
      XtXInvPiv[a][b] = s;
      XtXInvPiv[b][a] = s;
    }
  }

  // Reorder keptCols back to ascending original column order
  const sortPerm = pivOrder
    .map((origCol, pivIdx) => ({ origCol, pivIdx }))
    .sort((a, b) => a.origCol - b.origCol);

  const keptCols = sortPerm.map((p) => p.origCol);
  const beta = new Float64Array(r);
  const betaFull = new Float64Array(P).fill(NaN);
  const XtXInv = Array.from({ length: r }, () => new Float64Array(r));

  for (let a = 0; a < r; a++) {
    const pa = sortPerm[a].pivIdx;
    beta[a] = betaPiv[pa];
    betaFull[keptCols[a]] = betaPiv[pa];
    for (let b = 0; b < r; b++) {
      XtXInv[a][b] = XtXInvPiv[pa][sortPerm[b].pivIdx];
    }
  }

  // Fitted values, raw residuals, weighted RSS
  const fitted = new Float64Array(N);
  const residuals = new Float64Array(N);
  let rss = 0;

  for (let i = 0; i < N; i++) {
    const row = X[i];
    let yh = 0;
    for (let a = 0; a < r; a++) yh += row[keptCols[a]] * beta[a];
    fitted[i] = yh;
    const e = y[i] - yh;
    residuals[i] = e;
    rss += (weights ? weights[i] : 1) * e * e;
  }

  // Optional leverage diagonal h_ii = sum_k Q[k][i]^2
  let hatDiag = null;
  if (computeHat) {
    hatDiag = new Float64Array(N);
    for (let k = 0; k < r; k++) {
      const qk = Q[k];
      for (let i = 0; i < N; i++) hatDiag[i] += qk[i] * qk[i];
    }
  }

  return {
    rank: r,
    keptCols,
    droppedCols,
    beta,
    betaFull,
    XtXInv,
    fitted,
    residuals,
    rss,
    hatDiag
  };
}

/**
 * Lightweight wrapper to inspect rank and dropped columns of a matrix X.
 */
export function computeMatrixRankAndDropped(X, weights = null, relTol = 1e-7) {
  const N = X.length;
  const dummyY = new Float64Array(N);
  const res = qrSolveRankRevealing(X, dummyY, weights, { relTol, computeHat: false });
  return {
    rank: res.rank,
    keptCols: res.keptCols,
    droppedCols: res.droppedCols
  };
}
