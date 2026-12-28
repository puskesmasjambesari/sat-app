/**
 * js/modules/regression/multinomialCore.js 
 * =============================================================================
 * Shared Multinomial Logistic Regression Engine (Polytomous Logit MLE)
 * Parity Targets:
 *   - IBM SPSS NOMREG (Main/Full/Custom, 1-Block Stepwise + 3 Hierarchy Modes,
 *     7 Factor Contrasts, Dispersion Scaling, Type III LRT, Aliasing)
 *   - STATA mlogit / mlogtest / margins (fweight/pweight, HC0/HC1/Cluster VCE,
 *     Omnibus Wald, Delta-Method AME & MEM)
 *   - SAS PROC LOGISTIC (Global Score & Global Wald Tests)
 *   - R nnet::multinom / car::vif (GVIF & Tolerance)
 * =============================================================================
 */

import {
  zeros,
  transpose,
  dot,
  matMul,
  matVecMul,
  solveLinear,
  invertMatrix
} from '../../core/math/linalg.js';

import {
  normalCDF,
  normalQuantile,
  chiSquarePValue
} from '../../core/math/distributions.js';

// =============================================================================
// 1. CONSTANTS & CATEGORY / VALUE UTILITIES
// =============================================================================

export const MULTINOMIAL_CONTRASTS = [
  { id: 'indicator_last',  label: 'Indicator (Reference: Last — SPSS Default)' },
  { id: 'indicator_first', label: 'Indicator (Reference: First)' },
  { id: 'deviation_last',  label: 'Deviation (Reference: Last)' },
  { id: 'deviation_first', label: 'Deviation (Reference: First)' },
  { id: 'simple_last',     label: 'Simple (Reference: Last)' },
  { id: 'simple_first',    label: 'Simple (Reference: First)' },
  { id: 'difference',      label: 'Difference (Reverse Helmert)' },
  { id: 'helmert',         label: 'Helmert (Forward)' },
  { id: 'repeated',        label: 'Repeated (Adjacent Categories)' },
  { id: 'polynomial',      label: 'Polynomial (Orthogonal)' }
];

export function isMissingValue(v) {
  return v === null || v === undefined || v === '' || (typeof v === 'number' && !Number.isFinite(v));
}

export function isNumericCategoryList(values) {
  if (!values || values.length === 0) return false;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) return false;
    } else {
      const s = String(v).trim();
      if (s === '' || !Number.isFinite(Number(s))) return false;
    }
  }
  return true;
}

export function sortUniqueValues(rawValues, order = 'ascending') {
  const map = new Map();
  for (let i = 0; i < rawValues.length; i++) {
    const v = rawValues[i];
    if (isMissingValue(v)) continue;
    const key = String(v);
    if (!map.has(key)) map.set(key, v);
  }
  const vals = Array.from(map.values());
  const allNum = isNumericCategoryList(vals);

  vals.sort((a, b) => {
    if (allNum) return Number(a) - Number(b);
    return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' });
  });

  if (order === 'descending') vals.reverse();
  return vals;
}

export function formatCatLabel(dataContext, varName, rawVal) {
  if (dataContext && typeof dataContext.formatValueLabel === 'function') {
    const formatted = dataContext.formatValueLabel(varName, rawVal);
    if (formatted !== undefined && formatted !== null && String(formatted) !== '') {
      return String(formatted);
    }
  }
  return String(rawVal);
}

// =============================================================================
// 2. SPSS FACTOR CONTRAST MATRICES (7 COMPLETE SCHEMES)
// =============================================================================

/**
 * Builds the L x (L - 1) design coding matrix C for a categorical factor with L levels.
 * Row a (0..L-1) represents level a; Column c (0..L-2) represents contrast parameter c.
 */
export function buildFactorContrastMatrix(levels, contrastType = 'indicator_last', varName = '', dataContext = null) {
  const L = levels.length;
  const cols = L - 1;
  const C = zeros(L, cols);
  const colLabels = [];
  const levelLabels = levels.map((lv) => formatCatLabel(dataContext, varName, lv));

  let baseLevelIndex = L - 1; // Used for discrete AME comparisons

  if (contrastType === 'indicator_first') {
    baseLevelIndex = 0;
    for (let c = 0; c < cols; c++) {
      C[c + 1][c] = 1;
      colLabels.push(`[${varName}=${levelLabels[c + 1]}]`);
    }
  } else if (contrastType === 'deviation_last') {
    baseLevelIndex = L - 1;
    for (let c = 0; c < cols; c++) {
      C[c][c] = 1;
      C[L - 1][c] = -1;
      colLabels.push(`[${varName}=${levelLabels[c]} vs Mean]`);
    }
  } else if (contrastType === 'deviation_first') {
    baseLevelIndex = 0;
    for (let c = 0; c < cols; c++) {
      C[c + 1][c] = 1;
      C[0][c] = -1;
      colLabels.push(`[${varName}=${levelLabels[c + 1]} vs Mean]`);
    }
  } else if (contrastType === 'simple_last') {
    baseLevelIndex = L - 1;
    for (let c = 0; c < cols; c++) {
      for (let a = 0; a < L; a++) {
        C[a][c] = (a === c ? 1 : 0) - 1 / L;
      }
      colLabels.push(`[${varName}=${levelLabels[c]} vs ${levelLabels[L - 1]}]`);
    }
  } else if (contrastType === 'simple_first') {
    baseLevelIndex = 0;
    for (let c = 0; c < cols; c++) {
      for (let a = 0; a < L; a++) {
        C[a][c] = (a === c + 1 ? 1 : 0) - 1 / L;
      }
      colLabels.push(`[${varName}=${levelLabels[c + 1]} vs ${levelLabels[0]}]`);
    }
  } else if (contrastType === 'difference') {
    // Reverse Helmert: level c+1 vs mean of levels 0..c
    baseLevelIndex = 0;
    for (let c = 0; c < cols; c++) {
      const denom = c + 2;
      for (let a = 0; a <= c; a++) C[a][c] = -1 / denom;
      C[c + 1][c] = (c + 1) / denom;
      colLabels.push(`[${varName}=${levelLabels[c + 1]} vs Prev]`);
    }
  } else if (contrastType === 'helmert') {
    // Forward Helmert: level c vs mean of levels c+1..L-1
    baseLevelIndex = L - 1;
    for (let c = 0; c < cols; c++) {
      const denom = L - c;
      C[c][c] = (L - 1 - c) / denom;
      for (let a = c + 1; a < L; a++) C[a][c] = -1 / denom;
      colLabels.push(`[${varName}=${levelLabels[c]} vs Later]`);
    }
  } else if (contrastType === 'repeated') {
    // Adjacent: level c vs level c+1
    baseLevelIndex = L - 1;
    for (let c = 0; c < cols; c++) {
      for (let a = 0; a < L; a++) {
        C[a][c] = a <= c ? (L - 1 - c) / L : -(c + 1) / L;
      }
      colLabels.push(`[${varName}=${levelLabels[c]} vs ${levelLabels[c + 1]}]`);
    }
  } else if (contrastType === 'polynomial') {
    baseLevelIndex = 0;
    // Orthogonal polynomials via MGS2 on centered scores
    const scores = levels.map((_, a) => a - (L - 1) / 2);
    const basis = [];
    // Column 0: constant vector (unit norm)
    const c0 = new Array(L).fill(1 / Math.sqrt(L));
    basis.push(c0);

    const polyNames = ['Linear', 'Quadratic', 'Cubic', 'Quartic', 'Quintic'];
    for (let deg = 1; deg <= cols; deg++) {
      const v = scores.map((s) => Math.pow(s, deg));
      // Two-pass Modified Gram-Schmidt for numerical orthogonality
      for (let pass = 0; pass < 2; pass++) {
        for (let b = 0; b < basis.length; b++) {
          const proj = dot(v, basis[b]);
          for (let a = 0; a < L; a++) v[a] -= proj * basis[b][a];
        }
      }
      const norm = Math.sqrt(dot(v, v)) || 1;
      for (let a = 0; a < L; a++) {
        v[a] /= norm;
        C[a][deg - 1] = v[a];
      }
      basis.push(v);
      const degName = polyNames[deg - 1] || `Order ${deg}`;
      colLabels.push(`[${varName}: ${degName}]`);
    }
  } else {
    // Default: indicator_last (IBM SPSS NOMREG standard)
    baseLevelIndex = L - 1;
    for (let c = 0; c < cols; c++) {
      C[c][c] = 1;
      colLabels.push(`[${varName}=${levelLabels[c]}]`);
    }
  }

  return {
    matrix: C,
    colLabels,
    levelLabels,
    baseLevelIndex,
    contrastType
  };
}

// =============================================================================
// 3. TERM DESCRIPTORS & DATASET PREPARATION
// =============================================================================

/**
 * Normalizes a term specification (e.g. "Age", "Region*Age", or ["Region", "Age"])
 * into a canonical descriptor.
 */
export function createTermDescriptor(termInput, factorSet, covariateSet) {
  let rawVars;
  if (Array.isArray(termInput)) {
    rawVars = termInput.slice();
  } else if (typeof termInput === 'string') {
    rawVars = termInput.split('*').map((s) => s.trim()).filter(Boolean);
  } else if (termInput && Array.isArray(termInput.vars)) {
    rawVars = termInput.vars.slice();
  } else {
    return null;
  }

  // Deduplicate variables within a term while preserving canonical order
  const uniqueVars = [];
  for (let i = 0; i < rawVars.length; i++) {
    const v = rawVars[i];
    if (!uniqueVars.includes(v)) uniqueVars.push(v);
  }
  if (uniqueVars.length === 0) return null;

  const factorVars = uniqueVars.filter((v) => factorSet.has(v));
  const covVars = uniqueVars.filter((v) => covariateSet.has(v));
  if (factorVars.length + covVars.length !== uniqueVars.length) return null;

  // Canonical ID sorts variable names so A*B and B*A map to the exact same ID
  const canonicalVars = uniqueVars.slice().sort();
  const id = canonicalVars.join('*');
  const label = uniqueVars.join(' * ');

  return {
    id,
    vars: uniqueVars,
    canonicalVars,
    factorVars,
    covVars,
    order: uniqueVars.length,
    isInteraction: uniqueVars.length > 1,
    label
  };
}

/**
 * Generates all non-empty subsets of variables for Full Factorial specification.
 */
export function buildFullFactorialTerms(factors, covariates, maxOrder = 3) {
  const factorSet = new Set(factors);
  const covSet = new Set(covariates);
  const terms = [];
  const seen = new Set();

  // SPSS NOMREG Full Factorial: all factor main effects + all factor-by-factor interactions + covariate main effects
  const nF = factors.length;
  const maxK = Math.min(nF, maxOrder);

  function combine(start, k, current) {
    if (current.length === k) {
      const desc = createTermDescriptor(current, factorSet, covSet);
      if (desc && !seen.has(desc.id)) {
        seen.add(desc.id);
        terms.push(desc);
      }
      return;
    }
    for (let i = start; i < nF; i++) {
      current.push(factors[i]);
      combine(i + 1, k, current);
      current.pop();
    }
  }

  for (let k = 1; k <= maxK; k++) {
    combine(0, k, []);
  }

  for (let i = 0; i < covariates.length; i++) {
    const desc = createTermDescriptor([covariates[i]], factorSet, covSet);
    if (desc && !seen.has(desc.id)) {
      seen.add(desc.id);
      terms.push(desc);
    }
  }

  return terms;
}

/**
 * Prepares the clean, listwise-complete dataset for Multinomial Logistic Regression.
 * All nested models (Null, Forced, Stepwise, LRT) share this exact observation set.
 */
export function prepareMultinomialDataset(dataContext, spec) {
  const {
    dependent,
    factors = [],
    covariates = [],
    weightVar = null,
    weightType = 'fweight',
    clusterVar = null,
    categoryOrder = 'ascending',
    refMode = 'last',
    customRef = null,
    contrastType = 'indicator_last',
    factorContrasts = {}
  } = spec;

  const yCol = dataContext.getColumn(dependent) || [];
  const nTotal = yCol.length;

  const factorCols = {};
  for (let i = 0; i < factors.length; i++) {
    factorCols[factors[i]] = dataContext.getColumn(factors[i]) || [];
  }
  const covCols = {};
  for (let i = 0; i < covariates.length; i++) {
    covCols[covariates[i]] = dataContext.getColumn(covariates[i]) || [];
  }
  const wCol = weightVar ? (dataContext.getColumn(weightVar) || []) : null;
  const cCol = clusterVar ? (dataContext.getColumn(clusterVar) || []) : null;

  const rows = [];
  const usedIndices = [];
  let nExcludedMissing = 0;
  let nExcludedWeight = 0;

  for (let i = 0; i < nTotal; i++) {
    const yv = yCol[i];
    if (isMissingValue(yv)) {
      nExcludedMissing++;
      continue;
    }

    let ok = true;
    const fRow = {};
    for (let j = 0; j < factors.length; j++) {
      const fn = factors[j];
      const fv = factorCols[fn][i];
      if (isMissingValue(fv)) { ok = false; break; }
      fRow[fn] = fv;
    }
    if (!ok) { nExcludedMissing++; continue; }

    const xRow = {};
    for (let j = 0; j < covariates.length; j++) {
      const xn = covariates[j];
      const xv = covCols[xn][i];
      if (isMissingValue(xv) || typeof xv !== 'number') {
        const num = Number(xv);
        if (isMissingValue(xv) || !Number.isFinite(num)) { ok = false; break; }
        xRow[xn] = num;
      } else {
        xRow[xn] = xv;
      }
    }
    if (!ok) { nExcludedMissing++; continue; }

    let w = 1;
    if (wCol) {
      const wv = wCol[i];
      const wn = typeof wv === 'number' ? wv : Number(wv);
      if (isMissingValue(wv) || !Number.isFinite(wn)) {
        nExcludedMissing++;
        continue;
      }
      if (wn <= 0) {
        nExcludedWeight++;
        continue;
      }
      w = wn;
    }

    let clusterVal = null;
    if (cCol) {
      const cv = cCol[i];
      if (isMissingValue(cv)) {
        nExcludedMissing++;
        continue;
      }
      clusterVal = String(cv);
    }

    rows.push({
      origIndex: i,
      yRaw: yv,
      yKey: String(yv),
      factors: fRow,
      covariates: xRow,
      weight: w,
      cluster: clusterVal
    });
    usedIndices.push(i);
  }

  const nObs = rows.length;
  const nExcluded = nTotal - nObs;
  if (nObs === 0) {
    throw new Error('No valid cases remain after listwise deletion.');
  }

  // Sort dependent categories
  const orderedRawCats = sortUniqueValues(rows.map((r) => r.yRaw), categoryOrder);
  if (orderedRawCats.length < 2) {
    throw new Error(`Dependent variable "${dependent}" must have at least 2 valid categories (found ${orderedRawCats.length}).`);
  }

  const J = orderedRawCats.length;
  const catWeightedCounts = new Map();
  const catUnweightedCounts = new Map();
  let sumWeights = 0;

  for (let c = 0; c < J; c++) {
    const k = String(orderedRawCats[c]);
    catWeightedCounts.set(k, 0);
    catUnweightedCounts.set(k, 0);
  }
  for (let i = 0; i < nObs; i++) {
    const k = rows[i].yKey;
    catWeightedCounts.set(k, catWeightedCounts.get(k) + rows[i].weight);
    catUnweightedCounts.set(k, catUnweightedCounts.get(k) + 1);
    sumWeights += rows[i].weight;
  }

  // Determine Reference Category
  let refPos = J - 1; // Default: Last (SPSS NOMREG)
  if (refMode === 'first') {
    refPos = 0;
  } else if (refMode === 'most_frequent') {
    let bestCount = -1;
    let bestIdx = 0;
    for (let c = 0; c < J; c++) {
      const cnt = catWeightedCounts.get(String(orderedRawCats[c]));
      if (cnt > bestCount) {
        bestCount = cnt;
        bestIdx = c;
      }
    }
    refPos = bestIdx;
  } else if (refMode === 'custom' && customRef !== null && customRef !== undefined && String(customRef) !== '') {
    const targetKey = String(customRef);
    const found = orderedRawCats.findIndex((v) => String(v) === targetKey);
    if (found >= 0) refPos = found;
  }

  const refRaw = orderedRawCats[refPos];
  const refKey = String(refRaw);
  const refCategory = {
    raw: refRaw,
    key: refKey,
    label: formatCatLabel(dataContext, dependent, refRaw),
    weightedCount: catWeightedCounts.get(refKey),
    unweightedCount: catUnweightedCounts.get(refKey),
    pct: (catWeightedCounts.get(refKey) / sumWeights) * 100
  };

  // Non-reference categories (indices 0 .. M-1), reference category gets index M
  const nonRefCategories = [];
  const allCategoriesOrdered = [];
  const keyToEqIdx = new Map();

  for (let c = 0; c < J; c++) {
    const raw = orderedRawCats[c];
    const key = String(raw);
    const info = {
      raw,
      key,
      label: formatCatLabel(dataContext, dependent, raw),
      weightedCount: catWeightedCounts.get(key),
      unweightedCount: catUnweightedCounts.get(key),
      pct: (catWeightedCounts.get(key) / sumWeights) * 100,
      isReference: c === refPos
    };
    allCategoriesOrdered.push(info);
    if (c !== refPos) {
      info.eqIndex = nonRefCategories.length;
      keyToEqIdx.set(key, info.eqIndex);
      nonRefCategories.push(info);
    }
  }
  const M = nonRefCategories.length; // J - 1
  refCategory.eqIndex = M;
  keyToEqIdx.set(refKey, M);

  // Assign yIdx (0..M-1 non-ref, M = ref)
  const yIdx = new Int32Array(nObs);
  const weights = new Float64Array(nObs);
  const clusters = clusterVar ? new Array(nObs) : null;

  for (let i = 0; i < nObs; i++) {
    yIdx[i] = keyToEqIdx.get(rows[i].yKey);
    weights[i] = rows[i].weight;
    if (clusters) clusters[i] = rows[i].cluster;
  }

  // Build factor metadata and contrast coding matrices
  const factorSpecs = {};
  for (let f = 0; f < factors.length; f++) {
    const fn = factors[f];
    const levels = sortUniqueValues(rows.map((r) => r.factors[fn]), 'ascending');
    if (levels.length < 2) {
      throw new Error(`Factor "${fn}" has fewer than 2 unique levels in valid cases.`);
    }
    const cType = factorContrasts[fn] || contrastType || 'indicator_last';
    const contrast = buildFactorContrastMatrix(levels, cType, fn, dataContext);
    const levelToIdx = new Map();
    const levelWeightedCounts = new Array(levels.length).fill(0);
    const levelUnweightedCounts = new Array(levels.length).fill(0);

    for (let lv = 0; lv < levels.length; lv++) {
      levelToIdx.set(String(levels[lv]), lv);
    }

    const rowLevelIdx = new Int32Array(nObs);
    for (let i = 0; i < nObs; i++) {
      const idx = levelToIdx.get(String(rows[i].factors[fn]));
      rowLevelIdx[i] = idx;
      levelWeightedCounts[idx] += weights[i];
      levelUnweightedCounts[idx] += 1;
    }

    factorSpecs[fn] = {
      name: fn,
      levels,
      levelKeys: levels.map((lv) => String(lv)),
      levelLabels: contrast.levelLabels,
      levelToIdx,
      rowLevelIdx,
      contrastType: cType,
      contrastMatrix: contrast.matrix,
      colLabels: contrast.colLabels,
      baseLevelIndex: contrast.baseLevelIndex,
      weightedCounts: levelWeightedCounts,
      unweightedCounts: levelUnweightedCounts
    };
  }

  // Build covariate metadata (weighted means & SDs)
  const covSpecs = {};
  for (let c = 0; c < covariates.length; c++) {
    const xn = covariates[c];
    const vals = new Float64Array(nObs);
    let wMean = 0;
    for (let i = 0; i < nObs; i++) {
      vals[i] = rows[i].covariates[xn];
      wMean += weights[i] * vals[i];
    }
    wMean /= sumWeights;
    let wVar = 0;
    for (let i = 0; i < nObs; i++) {
      const d = vals[i] - wMean;
      wVar += weights[i] * d * d;
    }
    covSpecs[xn] = {
      name: xn,
      values: vals,
      weightedMean: wMean,
      weightedSD: Math.sqrt(wVar / sumWeights)
    };
  }

  // Cluster count summary
  let clusterCount = 0;
  if (clusters) {
    clusterCount = new Set(clusters).size;
  }

  return {
    dependent,
    factors,
    covariates,
    weightVar,
    weightType: weightVar ? weightType : 'none',
    hasWeights: Boolean(weightVar),
    clusterVar,
    clusterCount,
    nTotal,
    nObs,
    nExcluded,
    nExcludedMissing,
    nExcludedWeight,
    sumWeights,
    // Effective N: sum of weights for fweight, raw observation count for unweighted/pweight
    nEffective: (weightVar && weightType === 'fweight') ? sumWeights : nObs,
    J,
    M,
    allCategoriesOrdered,
    nonRefCategories,
    refCategory,
    yIdx,
    weights,
    clusters,
    usedIndices,
    rows,
    factorSpecs,
    covSpecs
  };
}

// =============================================================================
// 4. DESIGN MATRIX ASSEMBLY & RANK-REVEALING COLLINEARITY CHECK
// =============================================================================

/**
 * Generates column vectors and metadata for a single term descriptor.
 */
export function buildTermColumns(dataset, term) {
  const { nObs, factorSpecs, covSpecs } = dataset;

  // Start with single unit column
  let cols = [new Float64Array(nObs).fill(1)];
  let labels = [''];
  let varParts = [[]]; // tracks which factor/cov level indices formed each column

  for (let vIdx = 0; vIdx < term.vars.length; vIdx++) {
    const vName = term.vars[vIdx];
    const nextCols = [];
    const nextLabels = [];
    const nextParts = [];

    if (factorSpecs[vName]) {
      const fSpec = factorSpecs[vName];
      const nC = fSpec.colLabels.length;
      for (let prev = 0; prev < cols.length; prev++) {
        for (let c = 0; c < nC; c++) {
          const arr = new Float64Array(nObs);
          for (let i = 0; i < nObs; i++) {
            const lvIdx = fSpec.rowLevelIdx[i];
            arr[i] = cols[prev][i] * fSpec.contrastMatrix[lvIdx][c];
          }
          nextCols.push(arr);
          nextLabels.push(labels[prev] ? `${labels[prev]} * ${fSpec.colLabels[c]}` : fSpec.colLabels[c]);
          nextParts.push([...varParts[prev], { type: 'factor', name: vName, colIdx: c }]);
        }
      }
    } else if (covSpecs[vName]) {
      const xVals = covSpecs[vName].values;
      for (let prev = 0; prev < cols.length; prev++) {
        const arr = new Float64Array(nObs);
        for (let i = 0; i < nObs; i++) {
          arr[i] = cols[prev][i] * xVals[i];
        }
        nextCols.push(arr);
        nextLabels.push(labels[prev] ? `${labels[prev]} * ${vName}` : vName);
        nextParts.push([...varParts[prev], { type: 'covariate', name: vName }]);
      }
    }

    cols = nextCols;
    labels = nextLabels;
    varParts = nextParts;
  }

  return cols.map((values, idx) => ({
    termId: term.id,
    termLabel: term.label,
    label: labels[idx],
    isIntercept: false,
    parts: varParts[idx],
    values
  }));
}

/**
 * Evaluates a column's value at a specific synthetic point (used for AME/MEM/Plots).
 */
export function evaluateColumnAtPoint(colSpec, pointValues, factorSpecs) {
  if (colSpec.isIntercept) return 1;
  let val = 1;
  for (let i = 0; i < colSpec.parts.length; i++) {
    const p = colSpec.parts[i];
    if (p.type === 'covariate') {
      val *= pointValues[p.name];
    } else if (p.type === 'factor') {
      const fSpec = factorSpecs[p.name];
      const lvIdx = pointValues[p.name];
      if (Array.isArray(lvIdx)) {
        // Weighted mean contrast vector (for MEM atmeans)
        val *= lvIdx[p.colIdx];
      } else {
        val *= fSpec.contrastMatrix[lvIdx][p.colIdx];
      }
    }
  }
  return val;
}

/**
 * Evaluates the exact analytical partial derivative d(col)/d(covName) at a point.
 */
export function evaluateColumnDerivWrtCov(colSpec, covName, pointValues, factorSpecs) {
  if (colSpec.isIntercept) return 0;
  let found = false;
  let prod = 1;
  for (let i = 0; i < colSpec.parts.length; i++) {
    const p = colSpec.parts[i];
    if (p.type === 'covariate' && p.name === covName) {
      found = true;
    } else if (p.type === 'covariate') {
      prod *= pointValues[p.name];
    } else if (p.type === 'factor') {
      const fSpec = factorSpecs[p.name];
      const lvIdx = pointValues[p.name];
      if (Array.isArray(lvIdx)) {
        prod *= lvIdx[p.colIdx];
      } else {
        prod *= fSpec.contrastMatrix[lvIdx][p.colIdx];
      }
    }
  }
  return found ? prod : 0;
}

/**
 * Sequential weighted Modified Gram-Schmidt (2-pass) to detect linearly dependent (aliased) columns.
 */
export function detectAliasedColumns(colSpecs, weights, tol = 1e-10) {
  const n = weights.length;
  const K = colSpecs.length;
  const sqrtW = new Float64Array(n);
  for (let i = 0; i < n; i++) sqrtW[i] = Math.sqrt(weights[i]);

  const orthoBasis = [];
  const activeIndices = [];
  const aliasedIndices = [];

  for (let k = 0; k < K; k++) {
    const raw = colSpecs[k].values;
    const v = new Float64Array(n);
    let origNormSq = 0;
    for (let i = 0; i < n; i++) {
      const val = raw[i] * sqrtW[i];
      v[i] = val;
      origNormSq += val * val;
    }
    const origNorm = Math.sqrt(origNormSq);
    if (origNorm < tol) {
      aliasedIndices.push(k);
      continue;
    }

    // Two-pass MGS against accepted orthonormal basis
    for (let pass = 0; pass < 2; pass++) {
      for (let b = 0; b < orthoBasis.length; b++) {
        const qb = orthoBasis[b];
        let proj = 0;
        for (let i = 0; i < n; i++) proj += v[i] * qb[i];
        for (let i = 0; i < n; i++) v[i] -= proj * qb[i];
      }
    }

    let remNormSq = 0;
    for (let i = 0; i < n; i++) remNormSq += v[i] * v[i];
    const remNorm = Math.sqrt(remNormSq);

    if (remNorm <= tol * origNorm) {
      aliasedIndices.push(k);
    } else {
      for (let i = 0; i < n; i++) v[i] /= remNorm;
      orthoBasis.push(v);
      activeIndices.push(k);
    }
  }

  return { activeIndices, aliasedIndices, orthoBasis };
}

/**
 * Assembles the design matrix (row-major flat arrays per column and row) for a set of terms.
 */
export function assembleDesignMatrix(dataset, terms, includeIntercept = true) {
  const { nObs, weights } = dataset;
  const allColSpecs = [];

  if (includeIntercept) {
    allColSpecs.push({
      termId: '__INTERCEPT__',
      termLabel: 'Intercept',
      label: 'Intercept',
      isIntercept: true,
      parts: [],
      values: new Float64Array(nObs).fill(1)
    });
  }

  for (let t = 0; t < terms.length; t++) {
    const tCols = buildTermColumns(dataset, terms[t]);
    for (let c = 0; c < tCols.length; c++) {
      allColSpecs.push(tCols[c]);
    }
  }

  const { activeIndices, aliasedIndices } = detectAliasedColumns(allColSpecs, weights);
  const activeColSpecs = activeIndices.map((idx) => allColSpecs[idx]);
  const K = activeColSpecs.length;

  // Row-major matrix X[i][k] for fast inner loops
  const X = new Array(nObs);
  for (let i = 0; i < nObs; i++) {
    const row = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      row[k] = activeColSpecs[k].values[i];
    }
    X[i] = row;
  }

  return {
    terms: terms.slice(),
    includeIntercept,
    allColSpecs,
    activeIndices,
    aliasedIndices,
    activeColSpecs,
    K,
    X
  };
}

// =============================================================================
// 5. CORE MULTINOMIAL LOGIT MLE SOLVER (NEWTON-RAPHSON + LM DAMPING)
// =============================================================================

/**
 * Computes predicted probabilities P[i][0..M] and log-likelihood for parameter vector beta (length M*K).
 * beta is equation-major: beta[m * K + k] for non-reference category m in 0..M-1.
 */
export function evaluateMultinomialLogLik(X, yIdx, weights, beta, M, K) {
  const n = X.length;
  const J = M + 1;
  const probs = new Array(n);
  let logLik = 0;

  for (let i = 0; i < n; i++) {
    const xi = X[i];
    const eta = new Float64Array(J);
    let maxEta = 0; // reference category M has eta = 0

    for (let m = 0; m < M; m++) {
      const off = m * K;
      let s = 0;
      for (let k = 0; k < K; k++) s += xi[k] * beta[off + k];
      eta[m] = s;
      if (s > maxEta) maxEta = s;
    }
    eta[M] = 0;

    const pRow = new Float64Array(J);
    let sumExp = 0;
    for (let j = 0; j < J; j++) {
      const e = Math.exp(eta[j] - maxEta);
      pRow[j] = e;
      sumExp += e;
    }
    const invSum = 1 / sumExp;
    for (let j = 0; j < J; j++) pRow[j] *= invSum;
    probs[i] = pRow;

    const yi = yIdx[i];
    // Exact log-sum-exp log probability avoids Math.log(0)
    logLik += weights[i] * (eta[yi] - maxEta - Math.log(sumExp));
  }

  return { logLik, probs };
}

/**
 * Computes gradient g (length M*K) and symmetric Expected Fisher Info / Neg Hessian H (M*K x M*K).
 */
export function computeGradAndFisher(X, yIdx, weights, probs, M, K) {
  const n = X.length;
  const P = M * K;
  const grad = new Array(P).fill(0);
  const H = zeros(P, P);

  for (let i = 0; i < n; i++) {
    const xi = X[i];
    const wi = weights[i];
    const pi = probs[i];
    const yi = yIdx[i];

    // Gradient
    for (let m = 0; m < M; m++) {
      const diff = wi * ((yi === m ? 1 : 0) - pi[m]);
      const offM = m * K;
      for (let k = 0; k < K; k++) {
        grad[offM + k] += diff * xi[k];
      }
    }

    // Upper-triangle blocks of Expected Fisher Info (identical to -Hessian for canonical logit)
    for (let m = 0; m < M; m++) {
      const pm = pi[m];
      const offM = m * K;

      // Diagonal block (m, m): wi * pm * (1 - pm) * xi * xi^T
      const wDiag = wi * pm * (1 - pm);
      for (let r = 0; r < K; r++) {
        const xr = wDiag * xi[r];
        const rowH = H[offM + r];
        for (let c = r; c < K; c++) {
          rowH[offM + c] += xr * xi[c];
        }
      }

      // Off-diagonal blocks (m, q) with q > m: -wi * pm * pq * xi * xi^T
      for (let q = m + 1; q < M; q++) {
        const wOff = -wi * pm * pi[q];
        const offQ = q * K;
        for (let r = 0; r < K; r++) {
          const xr = wOff * xi[r];
          const rowH = H[offM + r];
          for (let c = 0; c < K; c++) {
            rowH[offQ + c] += xr * xi[c];
          }
        }
      }
    }
  }

  // Symmetrize H
  for (let r = 0; r < P; r++) {
    for (let c = 0; c < r; c++) {
      H[r][c] = H[c][r];
    }
  }

  return { grad, fisher: H };
}

/**
 * Fits a Multinomial Logistic Regression model via column-scaled Newton-Raphson with
 * Levenberg-Marquardt damping, backtracking step-halving, and quasi-complete separation detection.
 */
export function fitMultinomialModel(dataset, design, options = {}) {
  const {
    maxIter = 100,
    tolLL = 1e-10,
    tolParam = 1e-8,
    tolGrad = 1e-7,
    warmStartBeta = null,
    recordHistory = false
  } = options;

  const { yIdx, weights, sumWeights, M, J, nonRefCategories, refCategory } = dataset;
  const { X, K, activeColSpecs } = design;
  const n = X.length;
  const P = M * K;

  // Handle degenerate 0-column model (no intercept, no predictors -> uniform probabilities 1/J)
  if (K === 0) {
    const pUnif = 1 / J;
    const probs = new Array(n);
    for (let i = 0; i < n; i++) probs[i] = new Float64Array(J).fill(pUnif);
    return {
      converged: true,
      iterations: 0,
      separationDetected: false,
      singularHessian: false,
      logLik: -sumWeights * Math.log(J),
      neg2LL: 2 * sumWeights * Math.log(J),
      beta: [],
      fisher: [],
      invFisher: [],
      probs,
      P: 0,
      K: 0,
      M,
      history: []
    };
  }

  // Internal column scaling Z = X * diag(1 / scales) for numerical conditioning
  const scales = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    if (activeColSpecs[k].isIntercept) {
      scales[k] = 1;
    } else {
      let rmsSq = 0;
      for (let i = 0; i < n; i++) rmsSq += weights[i] * X[i][k] * X[i][k];
      const rms = Math.sqrt(rmsSq / sumWeights);
      scales[k] = rms > 1e-12 ? rms : 1;
    }
  }

  const Z = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Float64Array(K);
    for (let k = 0; k < K; k++) row[k] = X[i][k] / scales[k];
    Z[i] = row;
  }

  // Initialize scaled parameters gamma
  let gamma = new Array(P).fill(0);
  if (warmStartBeta && warmStartBeta.length === P) {
    for (let m = 0; m < M; m++) {
      for (let k = 0; k < K; k++) {
        gamma[m * K + k] = warmStartBeta[m * K + k] * scales[k];
      }
    }
  } else if (activeColSpecs[0] && activeColSpecs[0].isIntercept) {
    // Start at exact intercept-only null MLE
    const refW = Math.max(refCategory.weightedCount, 1e-12);
    for (let m = 0; m < M; m++) {
      const mW = Math.max(nonRefCategories[m].weightedCount, 1e-12);
      gamma[m * K] = Math.log(mW / refW);
    }
  }

  let evalCur = evaluateMultinomialLogLik(Z, yIdx, weights, gamma, M, K);
  let converged = false;
  let separationDetected = false;
  let singularHessian = false;
  let iter = 0;
  const history = [];

  if (recordHistory) {
    history.push({
      iteration: 0,
      logLik: evalCur.logLik,
      neg2LL: -2 * evalCur.logLik,
      maxStep: null,
      maxGrad: null,
      stepScale: 1
    });
  }

  const lambdas = [0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1, 10];

  for (iter = 1; iter <= maxIter; iter++) {
    const { grad, fisher } = computeGradAndFisher(Z, yIdx, weights, evalCur.probs, M, K);

    let maxGrad = 0;
    for (let p = 0; p < P; p++) {
      const ag = Math.abs(grad[p]);
      if (ag > maxGrad) maxGrad = ag;
    }

    if (maxGrad / (sumWeights + 1) < tolGrad && iter > 1) {
      converged = true;
      break;
    }

    // Solve (H + lambda * I) * delta = grad with LM damping fallback
    let delta = null;
    for (let li = 0; li < lambdas.length; li++) {
      const lam = lambdas[li];
      let A = fisher;
      if (lam > 0) {
        A = fisher.map((row, r) => {
          const copy = row.slice();
          copy[r] += lam * Math.max(1, Math.abs(row[r]));
          return copy;
        });
      }
      const sol = solveLinear(A, grad);
      if (sol && sol.every((v) => Number.isFinite(v))) {
        const directional = dot(grad, sol);
        if (directional >= -1e-12) {
          delta = sol;
          break;
        }
      }
    }

    if (!delta) {
      singularHessian = true;
      break;
    }

    // Clamp extreme Newton jump to prevent overflow during separation
    let maxRawStep = 0;
    for (let p = 0; p < P; p++) {
      const a = Math.abs(delta[p]);
      if (a > maxRawStep) maxRawStep = a;
    }
    const maxAllowedStep = 10;
    if (maxRawStep > maxAllowedStep) {
      const shrink = maxAllowedStep / maxRawStep;
      for (let p = 0; p < P; p++) delta[p] *= shrink;
    }

    // Backtracking line search (step-halving)
    let stepScale = 1;
    let accepted = false;
    let nextGamma = null;
    let nextEval = null;

    for (let half = 0; half < 25; half++) {
      const cand = new Array(P);
      for (let p = 0; p < P; p++) cand[p] = gamma[p] + stepScale * delta[p];
      const ev = evaluateMultinomialLogLik(Z, yIdx, weights, cand, M, K);
      if (Number.isFinite(ev.logLik) && ev.logLik >= evalCur.logLik - 1e-11) {
        nextGamma = cand;
        nextEval = ev;
        accepted = true;
        break;
      }
      stepScale *= 0.5;
    }

    if (!accepted) {
      // Already at numerical maximum
      converged = maxGrad / (sumWeights + 1) < 1e-4;
      break;
    }

    const llDiff = Math.abs(nextEval.logLik - evalCur.logLik);
    const relLLDiff = llDiff / (Math.abs(nextEval.logLik) + 1);
    let maxStep = 0;
    let maxAbsGamma = 0;
    for (let p = 0; p < P; p++) {
      const st = Math.abs(nextGamma[p] - gamma[p]);
      if (st > maxStep) maxStep = st;
      const ag = Math.abs(nextGamma[p]);
      if (ag > maxAbsGamma) maxAbsGamma = ag;
    }

    gamma = nextGamma;
    evalCur = nextEval;

    if (recordHistory) {
      history.push({
        iteration: iter,
        logLik: evalCur.logLik,
        neg2LL: -2 * evalCur.logLik,
        maxStep,
        maxGrad,
        stepScale
      });
    }

    // Separation guard: scaled parameter diverging past 30 while LL flattens
    if (maxAbsGamma > 30 && relLLDiff < 1e-8) {
      separationDetected = true;
      converged = false;
      break;
    }

    if ((relLLDiff < tolLL && maxStep < tolParam) || maxStep < 1e-11) {
      converged = true;
      break;
    }
  }

  // Final Fisher Information on scaled Z, then invert on well-conditioned matrix
  const finalScaled = computeGradAndFisher(Z, yIdx, weights, evalCur.probs, M, K);
  let invFisherZ = invertMatrix(finalScaled.fisher);

  if (!invFisherZ || invFisherZ.some((row) => row.some((v) => !Number.isFinite(v)))) {
    singularHessian = true;
    // Regularized pseudo-inverse fallback so diagnostics don't crash
    const regH = finalScaled.fisher.map((row, r) => {
      const copy = row.slice();
      copy[r] += 1e-9 * Math.max(1, Math.abs(row[r]));
      return copy;
    });
    invFisherZ = invertMatrix(regH) || zeros(P, P);
  }

  // Back-transform beta, Fisher Info, and Inverse Fisher Info to original X scale
  const beta = new Array(P);
  const invScaleVec = new Float64Array(P);
  const scaleVec = new Float64Array(P);
  for (let m = 0; m < M; m++) {
    for (let k = 0; k < K; k++) {
      const idx = m * K + k;
      scaleVec[idx] = scales[k];
      invScaleVec[idx] = 1 / scales[k];
      beta[idx] = gamma[idx] * invScaleVec[idx];
    }
  }

  const fisher = zeros(P, P);
  const invFisher = zeros(P, P);
  for (let r = 0; r < P; r++) {
    for (let c = 0; c < P; c++) {
      fisher[r][c] = finalScaled.fisher[r][c] * scaleVec[r] * scaleVec[c];
      invFisher[r][c] = invFisherZ[r][c] * invScaleVec[r] * invScaleVec[c];
    }
  }

  // Post-fit quasi-complete separation check via explosive scaled SEs
  if (!separationDetected) {
    for (let p = 0; p < P; p++) {
      const seZ = invFisherZ[p][p] > 0 ? Math.sqrt(invFisherZ[p][p]) : Infinity;
      if (Math.abs(gamma[p]) > 18 && seZ > 50) {
        separationDetected = true;
        break;
      }
    }
  }

  return {
    converged,
    iterations: iter > maxIter ? maxIter : iter,
    separationDetected,
    singularHessian,
    logLik: evalCur.logLik,
    neg2LL: -2 * evalCur.logLik,
    beta,
    fisher,
    invFisher,
    probs: evalCur.probs,
    P,
    K,
    M,
    history
  };
}

/**
 * Computes exact Null Model log-likelihood (Intercept-Only when includeIntercept=true;
 * Equal-Probability 1/J when includeIntercept=false, matching SPSS NOMREG).
 */
export function computeNullModel(dataset, includeIntercept = true) {
  const { J, M, sumWeights, allCategoriesOrdered } = dataset;
  if (!includeIntercept) {
    const ll0 = -sumWeights * Math.log(J);
    return {
      logLik: ll0,
      neg2LL: -2 * ll0,
      df: 0
    };
  }
  let ll0 = 0;
  for (let j = 0; j < J; j++) {
    const wc = allCategoriesOrdered[j].weightedCount;
    if (wc > 0) {
      ll0 += wc * Math.log(wc / sumWeights);
    }
  }
  return {
    logLik: ll0,
    neg2LL: -2 * ll0,
    df: M
  };
}

// =============================================================================
// 6. VARIANCE-COVARIANCE ESTIMATOR (CONVENTIONAL / DISPERSION / HC0 / HC1 / CLUSTER)
// =============================================================================

/**
 * Computes per-observation unweighted unit score vector u_i (length P = M*K)
 * and builds exact VCE under fweight vs pweight, dispersion scaling, HC0, HC1, and Cluster.
 */
export function computeMultinomialVce(dataset, design, fit, options = {}) {
  const {
    vceType = 'conventional',        // 'conventional' | 'hc0' | 'hc1' | 'cluster'
    dispersionScale = 'none',        // 'none' | 'deviance' | 'pearson' | 'fixed'
    fixedScaleValue = 1.0,
    gofDevianceRatio = null,         // D / df_gof (supplied if dispersionScale === 'deviance')
    gofPearsonRatio = null           // X2 / df_gof (supplied if dispersionScale === 'pearson')
  } = options;

  const { nObs, sumWeights, yIdx, weights, clusters, clusterCount, weightType, M } = dataset;
  const { X, K } = design;
  const P = fit.P;
  const B = fit.invFisher;

  const notices = [];
  let effectiveVce = vceType;

  // STATA parity: Sampling weights (pweight) require sandwich VCE (HC1 or Cluster)
  if (weightType === 'pweight' && effectiveVce === 'conventional') {
    effectiveVce = (clusters && clusterCount >= 2) ? 'cluster' : 'hc1';
    notices.push('Sampling weights (pweight) automatically enforce Sandwich Robust/Cluster VCE (STATA mlogit parity).');
  }

  if (effectiveVce === 'cluster') {
    if (!clusters || clusterCount < 2) {
      throw new Error('Cluster-Robust SE requires a Cluster Variable with at least 2 unique clusters.');
    }
    if (clusterCount < 20) {
      notices.push(`Only ${clusterCount} clusters detected; Cluster-Robust standard errors may be downward-biased when G < 20.`);
    }
  }

  // Dispersion scale applies ONLY to conventional VCE (no double-correction with robust/cluster/pweight)
  let phi = 1.0;
  let dispersionApplied = false;
  if (dispersionScale !== 'none') {
    if (effectiveVce !== 'conventional' || weightType === 'pweight') {
      notices.push('Dispersion scale parameter is ignored because Sandwich Robust/Cluster VCE or sampling weights are active.');
    } else if (dispersionScale === 'fixed') {
      phi = Math.max(1e-8, Number(fixedScaleValue) || 1.0);
      dispersionApplied = true;
    } else if (dispersionScale === 'deviance') {
      if (Number.isFinite(gofDevianceRatio) && gofDevianceRatio > 0) {
        phi = gofDevianceRatio;
        dispersionApplied = true;
      } else {
        notices.push('Deviance dispersion scale could not be applied (Goodness-of-Fit df = 0); reverted to scale = 1.');
      }
    } else if (dispersionScale === 'pearson') {
      if (Number.isFinite(gofPearsonRatio) && gofPearsonRatio > 0) {
        phi = gofPearsonRatio;
        dispersionApplied = true;
      } else {
        notices.push('Pearson dispersion scale could not be applied (Goodness-of-Fit df = 0); reverted to scale = 1.');
      }
    }
  }

  if (P === 0) {
    return {
      vce: [],
      effectiveVce,
      phi,
      dispersionApplied,
      isSandwich: effectiveVce !== 'conventional',
      dofFactor: 1,
      clusterCount: effectiveVce === 'cluster' ? clusterCount : 0,
      notices
    };
  }

  if (effectiveVce === 'conventional') {
    const vce = zeros(P, P);
    for (let r = 0; r < P; r++) {
      for (let c = 0; c < P; c++) {
        vce[r][c] = B[r][c] * phi;
      }
    }
    return {
      vce,
      effectiveVce,
      phi,
      dispersionApplied,
      isSandwich: false,
      dofFactor: 1,
      clusterCount: 0,
      notices
    };
  }

  // Sandwich Meat matrix M_meat (P x P)
  const meat = zeros(P, P);
  let dofFactor = 1.0;

  if (effectiveVce === 'cluster') {
    // Aggregate weighted scores S_g = sum_{i in g} w_i * u_i (exact for both fweight and pweight)
    const clusterScores = new Map();
    for (let i = 0; i < nObs; i++) {
      const ck = clusters[i];
      let sg = clusterScores.get(ck);
      if (!sg) {
        sg = new Float64Array(P);
        clusterScores.set(ck, sg);
      }
      const xi = X[i];
      const wi = weights[i];
      const pi = fit.probs[i];
      const yi = yIdx[i];
      for (let m = 0; m < M; m++) {
        const resid = wi * ((yi === m ? 1 : 0) - pi[m]);
        const off = m * K;
        for (let k = 0; k < K; k++) {
          sg[off + k] += resid * xi[k];
        }
      }
    }

    for (const sg of clusterScores.values()) {
      for (let r = 0; r < P; r++) {
        const sr = sg[r];
        if (sr === 0) continue;
        const rowM = meat[r];
        for (let c = r; c < P; c++) {
          rowM[c] += sr * sg[c];
        }
      }
    }
    // STATA MLE Cluster finite-sample adjustment: G / (G - 1)
    const G = clusterScores.size;
    dofFactor = G > 1 ? G / (G - 1) : 1;
  } else {
    // HC0 or HC1 (Huber-White Robust)
    const isPWeight = weightType === 'pweight';
    const u = new Float64Array(P);

    for (let i = 0; i < nObs; i++) {
      const xi = X[i];
      const wi = weights[i];
      const pi = fit.probs[i];
      const yi = yIdx[i];

      // fweight: sum(w_i * u_i * u_i^T); pweight: sum(w_i^2 * u_i * u_i^T)
      const mult = isPWeight ? (wi * wi) : wi;

      for (let m = 0; m < M; m++) {
        const resid = (yi === m ? 1 : 0) - pi[m];
        const off = m * K;
        for (let k = 0; k < K; k++) {
          u[off + k] = resid * xi[k];
        }
      }

      for (let r = 0; r < P; r++) {
        const ur = mult * u[r];
        if (ur === 0) continue;
        const rowM = meat[r];
        for (let c = r; c < P; c++) {
          rowM[c] += ur * u[c];
        }
      }
    }

    if (effectiveVce === 'hc1') {
      // STATA mlogit vce(robust) MLE adjustment: N / (N - 1)
      // For fweight: sumWeights / (sumWeights - 1); for unweighted or pweight: nObs / (nObs - 1)
      const denomN = isPWeight ? nObs : sumWeights;
      dofFactor = denomN > 1 ? denomN / (denomN - 1) : 1;
    } else {
      dofFactor = 1.0; // HC0 asymptotic
    }
  }

  // Symmetrize meat
  for (let r = 0; r < P; r++) {
    for (let c = 0; c < r; c++) {
      meat[r][c] = meat[c][r];
    }
  }

  // V = dofFactor * B * meat * B
  const BM = matMul(B, meat);
  const BMB = matMul(BM, B);
  const vce = zeros(P, P);
  for (let r = 0; r < P; r++) {
    for (let c = 0; c < P; c++) {
      vce[r][c] = 0.5 * dofFactor * (BMB[r][c] + BMB[c][r]);
    }
  }

  return {
    vce,
    effectiveVce,
    phi: 1.0,
    dispersionApplied: false,
    isSandwich: true,
    dofFactor,
    clusterCount: effectiveVce === 'cluster' ? clusterCount : 0,
    notices
  };
}

// =============================================================================
// 7. STEPWISE 1-BLOCK ENGINE (IBM SPSS NOMREG PARITY)
// =============================================================================

function isStrictSubset(subArr, superArr) {
  if (subArr.length >= superArr.length) return false;
  const superSet = new Set(superArr);
  for (let i = 0; i < subArr.length; i++) {
    if (!superSet.has(subArr[i])) return false;
  }
  return true;
}

function sameStringSet(a, b) {
  if (a.length !== b.length) return false;
  const sb = new Set(b);
  for (let i = 0; i < a.length; i++) {
    if (!sb.has(a[i])) return false;
  }
  return true;
}

/**
 * Evaluates whether termA is hierarchically contained in (a prerequisite of) termB
 * according to the 3 IBM SPSS NOMREG hierarchical constraint rules.
 */
export function isHierarchicallyContained(termA, termB, hierarchyMode = 'include_covariates') {
  if (!termA || !termB || termA.id === termB.id) return false;
  if (hierarchyMode === 'none') return false;

  if (hierarchyMode === 'include_covariates') {
    // SPSS SINGLE: all variables (factors + covariates) follow strict subset hierarchy
    return isStrictSubset(termA.canonicalVars, termB.canonicalVars);
  }

  if (hierarchyMode === 'exclude_covariates') {
    // SPSS SFACTOR: hierarchy applies only to pure factor terms; covariates unconstrained
    if (termA.covVars.length > 0 || termB.covVars.length > 0) return false;
    return isStrictSubset(termA.factorVars, termB.factorVars);
  }

  if (hierarchyMode === 'containment') {
    // SPSS CONTAINMENT: identical covariate sets AND factor set of A is strict subset of B
    return sameStringSet(termA.covVars, termB.covVars) &&
           isStrictSubset(termA.factorVars, termB.factorVars);
  }

  return false;
}

/**
 * Exact Rao Score Test for adding a candidate term to the current fitted model without refitting.
 * Score Chi2 = g_c^T * (I_cc - I_cm * I_mm^-1 * I_mc)^-1 * g_c
 */
function computeScoreEntryTest(dataset, currentDesign, currentFit, candidateTerm) {
  const { nObs, yIdx, weights, M } = dataset;
  const { X: Xm, K: Km, activeColSpecs: curSpecs } = currentDesign;

  const candRawCols = buildTermColumns(dataset, candidateTerm);
  if (candRawCols.length === 0) return { stat: 0, df: 0, pValue: 1 };

  // Project candidate columns orthogonal to current Xm to drop any collinear columns
  const combinedSpecs = curSpecs.concat(candRawCols);
  const { activeIndices } = detectAliasedColumns(combinedSpecs, weights);
  const newCandLocalIndices = activeIndices.filter((idx) => idx >= Km);
  const Kc = newCandLocalIndices.length;
  if (Kc === 0) return { stat: 0, df: 0, pValue: 1 };

  const Xc = new Array(nObs);
  for (let i = 0; i < nObs; i++) {
    const row = new Float64Array(Kc);
    for (let c = 0; c < Kc; c++) {
      row[c] = combinedSpecs[newCandLocalIndices[c]].values[i];
    }
    Xc[i] = row;
  }

  const Pm = M * Km;
  const Pc = M * Kc;
  const gc = new Array(Pc).fill(0);
  const Icc = zeros(Pc, Pc);
  const Imc = zeros(Pm, Pc);

  for (let i = 0; i < nObs; i++) {
    const xm = Xm[i];
    const xc = Xc[i];
    const wi = weights[i];
    const pi = currentFit.probs[i];
    const yi = yIdx[i];

    // Candidate gradient g_c
    for (let m = 0; m < M; m++) {
      const diff = wi * ((yi === m ? 1 : 0) - pi[m]);
      const offC = m * Kc;
      for (let c = 0; c < Kc; c++) gc[offC + c] += diff * xc[c];
    }

    // Blocks I_cc and I_mc
    for (let m = 0; m < M; m++) {
      const pm = pi[m];
      const offCm = m * Kc;
      const offMm = m * Km;

      for (let q = 0; q < M; q++) {
        const wmq = wi * (m === q ? pm * (1 - pm) : -pm * pi[q]);
        const offCq = q * Kc;

        // I_cc (m, q)
        if (q >= m) {
          for (let r = 0; r < Kc; r++) {
            const xr = wmq * xc[r];
            const rowIcc = Icc[offCm + r];
            for (let c = (q === m ? r : 0); c < Kc; c++) {
              rowIcc[offCq + c] += xr * xc[c];
            }
          }
        }

        // I_mc (m, q)
        for (let r = 0; r < Km; r++) {
          const xr = wmq * xm[r];
          const rowImc = Imc[offMm + r];
          for (let c = 0; c < Kc; c++) {
            rowImc[offCq + c] += xr * xc[c];
          }
        }
      }
    }
  }

  // Symmetrize Icc
  for (let r = 0; r < Pc; r++) {
    for (let c = 0; c < r; c++) Icc[r][c] = Icc[c][r];
  }

  // Schur complement S_cc = I_cc - I_cm * invFisher_m * I_mc
  let Scc = Icc;
  if (Pm > 0) {
    const Icm = transpose(Imc);
    const invIm_Imc = matMul(currentFit.invFisher, Imc);
    const corr = matMul(Icm, invIm_Imc);
    Scc = zeros(Pc, Pc);
    for (let r = 0; r < Pc; r++) {
      for (let c = 0; c < Pc; c++) {
        Scc[r][c] = Icc[r][c] - corr[r][c];
      }
    }
  }

  const sol = solveLinear(Scc, gc);
  if (!sol || sol.some((v) => !Number.isFinite(v))) {
    return { stat: 0, df: Pc, pValue: 1 };
  }
  const stat = Math.max(0, dot(gc, sol));
  const pValue = chiSquarePValue(stat, Pc);
  return { stat, df: Pc, pValue };
}

/**
 * Computes multiparameter Wald test for removing a term from the current model.
 */
function computeWaldTermTest(design, fit, vce, termId) {
  const { activeColSpecs, K } = design;
  const { M, beta } = fit;
  const colIndices = [];
  for (let k = 0; k < K; k++) {
    if (activeColSpecs[k].termId === termId) colIndices.push(k);
  }
  if (colIndices.length === 0) return { stat: 0, df: 0, pValue: 1 };

  const paramIndices = [];
  for (let m = 0; m < M; m++) {
    for (let i = 0; i < colIndices.length; i++) {
      paramIndices.push(m * K + colIndices[i]);
    }
  }
  const df = paramIndices.length;
  const bSub = paramIndices.map((idx) => beta[idx]);
  const vSub = zeros(df, df);
  for (let r = 0; r < df; r++) {
    for (let c = 0; c < df; c++) {
      vSub[r][c] = vce[paramIndices[r]][paramIndices[c]];
    }
  }

  const sol = solveLinear(vSub, bSub);
  if (!sol || sol.some((v) => !Number.isFinite(v))) {
    return { stat: 0, df, pValue: 1 };
  }
  const stat = Math.max(0, dot(bSub, sol));
  const pValue = chiSquarePValue(stat, df);
  return { stat, df, pValue };
}

/**
 * Runs 1-Block SPSS NOMREG Stepwise selection (Forced Entry + Stepwise Terms).
 */
export function runStepwiseSelection(dataset, forcedTerms, stepwiseTerms, options = {}) {
  const {
    includeIntercept = true,
    method = 'forward_entry', // 'forward_entry' | 'backward_elimination' | 'forward_stepwise' | 'backward_stepwise'
    entryTest = 'lr',         // 'lr' | 'score'
    removalTest = 'lr',       // 'lr' | 'wald'
    pin = 0.05,
    pout = 0.10,
    hierarchyMode = 'include_covariates',
    minSteppedEffects = 0,
    maxSteppedEffects = null,
    vceOptions = {}
  } = options;

  // Deduplicate stepwise terms against forced terms
  const forcedIds = new Set(forcedTerms.map((t) => t.id));
  const candidatePool = stepwiseTerms.filter((t) => !forcedIds.has(t.id));
  const allPool = forcedTerms.concat(candidatePool);

  if (candidatePool.length === 0) {
    const design = assembleDesignMatrix(dataset, forcedTerms, includeIntercept);
    const fit = fitMultinomialModel(dataset, design, { recordHistory: true });
    return {
      finalTerms: forcedTerms.slice(),
      finalDesign: design,
      finalFit: fit,
      steps: [],
      stepwiseActive: false
    };
  }

  const isBackwardStart = method === 'backward_elimination' || method === 'backward_stepwise';
  const allowEntry = method === 'forward_entry' || method === 'forward_stepwise' || method === 'backward_stepwise';
  const allowRemoval = method === 'backward_elimination' || method === 'forward_stepwise' || method === 'backward_stepwise';

  let currentStepTerms = isBackwardStart ? candidatePool.slice() : [];
  let currentTerms = forcedTerms.concat(currentStepTerms);
  let currentDesign = assembleDesignMatrix(dataset, currentTerms, includeIntercept);
  let currentFit = fitMultinomialModel(dataset, currentDesign);

  const steps = [];
  const step0Label = isBackwardStart
    ? 'Full Model (Forced + All Stepwise Terms)'
    : (forcedTerms.length > 0 ? 'Initial Model (Forced Entry Terms)' : (includeIntercept ? 'Intercept Only' : 'Empty Model'));

  steps.push({
    step: 0,
    action: 'Initial',
    effect: step0Label,
    neg2LL: currentFit.neg2LL,
    chiSq: null,
    df: null,
    pValue: null,
    testUsed: '—',
    nTerms: currentTerms.length
  });

  const visited = new Set();
  const stateSig = (terms) => terms.map((t) => t.id).sort().join('|');
  visited.add(stateSig(currentTerms));

  const maxSteps = Math.max(20, candidatePool.length * 4 + 10);
  const maxStepLimit = (maxSteppedEffects !== null && maxSteppedEffects !== undefined && maxSteppedEffects > 0)
    ? maxSteppedEffects
    : candidatePool.length;
  const minStepLimit = Math.max(0, Number(minSteppedEffects) || 0);

  let stepNum = 0;

  function canEnter(cand, inModelTerms) {
    if (currentStepTerms.length >= maxStepLimit) return false;
    const inIds = new Set(inModelTerms.map((t) => t.id));
    for (let i = 0; i < allPool.length; i++) {
      const other = allPool[i];
      if (isHierarchicallyContained(other, cand, hierarchyMode) && !inIds.has(other.id)) {
        return false;
      }
    }
    return true;
  }

  function canRemove(term, inModelTerms) {
    if (currentStepTerms.length <= minStepLimit) return false;
    for (let i = 0; i < inModelTerms.length; i++) {
      const other = inModelTerms[i];
      if (isHierarchicallyContained(term, other, hierarchyMode)) {
        return false;
      }
    }
    return true;
  }

  function attemptEntry() {
    const inIds = new Set(currentTerms.map((t) => t.id));
    const eligible = candidatePool.filter((c) => !inIds.has(c.id) && canEnter(c, currentTerms));
    if (eligible.length === 0) return false;

    let best = null;
    for (let i = 0; i < eligible.length; i++) {
      const cand = eligible[i];
      const nextTerms = currentTerms.concat([cand]);
      if (visited.has(stateSig(nextTerms))) continue;

      let stat = 0;
      let df = 0;
      let pValue = 1;
      let candDesign = null;
      let candFit = null;

      if (entryTest === 'score') {
        const sc = computeScoreEntryTest(dataset, currentDesign, currentFit, cand);
        stat = sc.stat;
        df = sc.df;
        pValue = sc.pValue;
      } else {
        candDesign = assembleDesignMatrix(dataset, nextTerms, includeIntercept);
        df = candDesign.K * dataset.M - currentFit.P;
        if (df <= 0) continue;
        candFit = fitMultinomialModel(dataset, candDesign);
        stat = Math.max(0, 2 * (candFit.logLik - currentFit.logLik));
        pValue = chiSquarePValue(stat, df);
      }

      if (df > 0 && Number.isFinite(pValue)) {
        if (!best || pValue < best.pValue - 1e-12 || (Math.abs(pValue - best.pValue) <= 1e-12 && stat > best.stat)) {
          best = { cand, nextTerms, stat, df, pValue, candDesign, candFit };
        }
      }
    }

    if (!best || best.pValue >= pin) return false;

    // Commit entry (if score test was used, fit the accepted model now)
    const finalDesign = best.candDesign || assembleDesignMatrix(dataset, best.nextTerms, includeIntercept);
    const finalFit = best.candFit || fitMultinomialModel(dataset, finalDesign);

    currentStepTerms.push(best.cand);
    currentTerms = best.nextTerms;
    currentDesign = finalDesign;
    currentFit = finalFit;
    visited.add(stateSig(currentTerms));
    stepNum++;

    steps.push({
      step: stepNum,
      action: 'Entered',
      effect: best.cand.label,
      neg2LL: currentFit.neg2LL,
      chiSq: best.stat,
      df: best.df,
      pValue: best.pValue,
      testUsed: entryTest === 'score' ? 'Score' : 'LR',
      nTerms: currentTerms.length
    });
    return true;
  }

  function attemptRemoval() {
    const eligible = currentStepTerms.filter((t) => canRemove(t, currentTerms));
    if (eligible.length === 0) return false;

    let currentVceObj = null;
    if (removalTest === 'wald') {
      currentVceObj = computeMultinomialVce(dataset, currentDesign, currentFit, vceOptions);
    }

    let worst = null;
    for (let i = 0; i < eligible.length; i++) {
      const term = eligible[i];
      const nextStepTerms = currentStepTerms.filter((t) => t.id !== term.id);
      const nextTerms = forcedTerms.concat(nextStepTerms);
      if (visited.has(stateSig(nextTerms))) continue;

      let stat = 0;
      let df = 0;
      let pValue = 0;
      let redDesign = null;
      let redFit = null;

      if (removalTest === 'wald') {
        const wt = computeWaldTermTest(currentDesign, currentFit, currentVceObj.vce, term.id);
        stat = wt.stat;
        df = wt.df;
        pValue = wt.pValue;
      } else {
        redDesign = assembleDesignMatrix(dataset, nextTerms, includeIntercept);
        df = currentFit.P - redDesign.K * dataset.M;
        redFit = fitMultinomialModel(dataset, redDesign);
        stat = Math.max(0, 2 * (currentFit.logLik - redFit.logLik));
        pValue = df > 0 ? chiSquarePValue(stat, df) : 1;
      }

      if (Number.isFinite(pValue)) {
        if (!worst || pValue > worst.pValue + 1e-12 || (Math.abs(pValue - worst.pValue) <= 1e-12 && stat < worst.stat)) {
          worst = { term, nextStepTerms, nextTerms, stat, df, pValue, redDesign, redFit };
        }
      }
    }

    if (!worst || worst.pValue <= pout) return false;

    // Commit removal
    const finalDesign = worst.redDesign || assembleDesignMatrix(dataset, worst.nextTerms, includeIntercept);
    const finalFit = worst.redFit || fitMultinomialModel(dataset, finalDesign);

    currentStepTerms = worst.nextStepTerms;
    currentTerms = worst.nextTerms;
    currentDesign = finalDesign;
    currentFit = finalFit;
    visited.add(stateSig(currentTerms));
    stepNum++;

    steps.push({
      step: stepNum,
      action: 'Removed',
      effect: worst.term.label,
      neg2LL: currentFit.neg2LL,
      chiSq: worst.stat,
      df: worst.df,
      pValue: worst.pValue,
      testUsed: removalTest === 'wald' ? 'Wald' : 'LR',
      nTerms: currentTerms.length
    });
    return true;
  }

  for (let iter = 0; iter < maxSteps; iter++) {
    let changed = false;

    if (method === 'forward_entry') {
      changed = attemptEntry();
    } else if (method === 'backward_elimination') {
      changed = attemptRemoval();
    } else if (method === 'forward_stepwise') {
      // Standard SPSS Forward Stepwise: try entering first; after entry, repeatedly remove non-significant terms
      if (attemptEntry()) {
        changed = true;
        while (stepNum < maxSteps && attemptRemoval()) { /* prune */ }
      } else if (allowRemoval && attemptRemoval()) {
        changed = true;
      }
    } else if (method === 'backward_stepwise') {
      // Standard SPSS Backward Stepwise: try removing first; after removal, try re-entering eligible terms
      if (attemptRemoval()) {
        changed = true;
        while (stepNum < maxSteps && attemptEntry()) { /* re-enter */ }
      } else if (allowEntry && attemptEntry()) {
        changed = true;
      }
    }

    if (!changed) break;
  }

  // Final refit with iteration history recorded on the selected model
  const finalFitWithHist = fitMultinomialModel(dataset, currentDesign, {
    recordHistory: true
  });

  return {
    finalTerms: currentTerms,
    finalDesign: currentDesign,
    finalFit: finalFitWithHist,
    steps,
    stepwiseActive: true
  };
}

// =============================================================================
// 8. GLOBAL TESTS (LR, SCORE, WALD), PSEUDO R2, & PARAMETER ESTIMATES
// =============================================================================

/**
 * Computes Global Score Test (SAS PROC LOGISTIC: Testing Global Null Hypothesis BETA=0)
 * and Global Wald Test (using active VCE — valid for Robust/Cluster/pweight).
 */
export function computeGlobalTests(dataset, design, fit, nullModel, vceObj) {
  const { yIdx, weights, sumWeights, M, J, nonRefCategories, refCategory } = dataset;
  const { X, K, includeIntercept, activeColSpecs } = design;
  const P = fit.P;
  const dfModel = Math.max(0, P - nullModel.df);

  // 1. Global Likelihood Ratio Test
  const lrChiSq = Math.max(0, 2 * (fit.logLik - nullModel.logLik));
  const lrPValue = dfModel > 0 ? chiSquarePValue(lrChiSq, dfModel) : null;

  // 2. Global Score Test at beta = beta_null (intercepts = log(W_m / W_ref), slopes = 0)
  let scoreChiSq = null;
  let scorePValue = null;
  if (dfModel > 0 && K > 0) {
    const betaNull = new Array(P).fill(0);
    if (includeIntercept && activeColSpecs[0] && activeColSpecs[0].isIntercept) {
      const refW = Math.max(refCategory.weightedCount, 1e-12);
      for (let m = 0; m < M; m++) {
        const mW = Math.max(nonRefCategories[m].weightedCount, 1e-12);
        betaNull[m * K] = Math.log(mW / refW);
      }
    }
    const evalNull = evaluateMultinomialLogLik(X, yIdx, weights, betaNull, M, K);
    const { grad: g0, fisher: I0 } = computeGradAndFisher(X, yIdx, weights, evalNull.probs, M, K);
    const sol = solveLinear(I0, g0);
    if (sol && sol.every((v) => Number.isFinite(v))) {
      scoreChiSq = Math.max(0, dot(g0, sol));
      scorePValue = chiSquarePValue(scoreChiSq, dfModel);
    }
  }

  // 3. Global Wald Test on all non-intercept (slope) parameters using active VCE
  let waldChiSq = null;
  let waldPValue = null;
  const slopeIndices = [];
  for (let m = 0; m < M; m++) {
    for (let k = 0; k < K; k++) {
      if (!activeColSpecs[k].isIntercept) slopeIndices.push(m * K + k);
    }
  }
  const dfWald = slopeIndices.length;
  if (dfWald > 0) {
    const bS = slopeIndices.map((idx) => fit.beta[idx]);
    const vS = zeros(dfWald, dfWald);
    for (let r = 0; r < dfWald; r++) {
      for (let c = 0; c < dfWald; c++) {
        vS[r][c] = vceObj.vce[slopeIndices[r]][slopeIndices[c]];
      }
    }
    const solW = solveLinear(vS, bS);
    if (solW && solW.every((v) => Number.isFinite(v))) {
      waldChiSq = Math.max(0, dot(bS, solW));
      waldPValue = chiSquarePValue(waldChiSq, dfWald);
    }
  }

  // 4. Pseudo R-Square & Information Criteria
  const ll0 = nullModel.logLik;
  const llFull = fit.logLik;
  const coxSnell = 1 - Math.exp((2 * (ll0 - llFull)) / sumWeights);
  const maxR2 = 1 - Math.exp((2 * ll0) / sumWeights);
  const nagelkerke = maxR2 > 0 ? coxSnell / maxR2 : 0;
  const mcFadden = ll0 !== 0 ? 1 - (llFull / ll0) : 0;
  const mcFaddenAdj = ll0 !== 0 ? 1 - ((llFull - P) / ll0) : 0;

  const nIC = dataset.nEffective;
  const aic = fit.neg2LL + 2 * P;
  const aicc = (nIC > P + 1) ? aic + (2 * P * (P + 1)) / (nIC - P - 1) : null;
  const bic = fit.neg2LL + P * Math.log(Math.max(1, nIC));

  return {
    nullNeg2LL: nullModel.neg2LL,
    finalNeg2LL: fit.neg2LL,
    nullLogLik: ll0,
    finalLogLik: llFull,
    dfModel,
    lrChiSq,
    lrPValue,
    scoreChiSq,
    scorePValue,
    waldChiSq,
    waldDf: dfWald,
    waldPValue,
    pseudoR2: {
      coxSnell,
      nagelkerke,
      mcFadden,
      mcFaddenAdj
    },
    ic: {
      aic,
      aicc,
      bic,
      nParams: P,
      nIC
    }
  };
}

/**
 * Formats full Parameter Estimates table rows (including aliased/redundant parameters set to 0 as in SPSS).
 */
export function buildParameterEstimates(dataset, design, fit, vceObj, ciLevel = 95) {
  const { nonRefCategories, M } = dataset;
  const { allColSpecs, activeIndices, K } = design;
  const alpha = 1 - ciLevel / 100;
  const zCrit = normalQuantile(1 - alpha / 2);

  // Map full column index -> active column index (-1 if aliased)
  const fullToActive = new Map();
  for (let a = 0; a < activeIndices.length; a++) {
    fullToActive.set(activeIndices[a], a);
  }

  const rows = [];
  const paramNames = [];

  for (let m = 0; m < M; m++) {
    const cat = nonRefCategories[m];
    for (let f = 0; f < allColSpecs.length; f++) {
      const col = allColSpecs[f];
      const actK = fullToActive.has(f) ? fullToActive.get(f) : -1;

      if (actK === -1) {
        rows.push({
          eqIndex: m,
          categoryKey: cat.key,
          categoryLabel: cat.label,
          termId: col.termId,
          parameter: col.label,
          isIntercept: col.isIntercept,
          isAliased: true,
          b: 0,
          se: null,
          wald: null,
          z: null,
          df: 0,
          pValue: null,
          ciLowerB: null,
          ciUpperB: null,
          expB: null,
          ciLowerExpB: null,
          ciUpperExpB: null
        });
        continue;
      }

      const idx = m * K + actK;
      const b = fit.beta[idx];
      const varB = vceObj.vce[idx][idx];
      const se = varB > 0 ? Math.sqrt(varB) : NaN;
      const z = (Number.isFinite(se) && se > 0) ? b / se : NaN;
      const wald = Number.isFinite(z) ? z * z : NaN;
      const pValue = Number.isFinite(z) ? 2 * (1 - normalCDF(Math.abs(z))) : null;

      const ciLowerB = Number.isFinite(se) ? b - zCrit * se : null;
      const ciUpperB = Number.isFinite(se) ? b + zCrit * se : null;

      const expB = col.isIntercept ? null : (Math.abs(b) < 700 ? Math.exp(b) : Infinity);
      const ciLowerExpB = (col.isIntercept || ciLowerB === null) ? null : (Math.abs(ciLowerB) < 700 ? Math.exp(ciLowerB) : (ciLowerB > 0 ? Infinity : 0));
      const ciUpperExpB = (col.isIntercept || ciUpperB === null) ? null : (Math.abs(ciUpperB) < 700 ? Math.exp(ciUpperB) : (ciUpperB > 0 ? Infinity : 0));

      paramNames.push(`${cat.label} | ${col.label}`);
      rows.push({
        eqIndex: m,
        paramIndex: idx,
        categoryKey: cat.key,
        categoryLabel: cat.label,
        termId: col.termId,
        parameter: col.label,
        isIntercept: col.isIntercept,
        isAliased: false,
        b,
        se: Number.isFinite(se) ? se : null,
        wald: Number.isFinite(wald) ? wald : null,
        z: Number.isFinite(z) ? z : null,
        df: 1,
        pValue,
        ciLowerB,
        ciUpperB,
        expB,
        ciLowerExpB,
        ciUpperExpB
      });
    }
  }

  return { rows, paramNames, zCrit, ciLevel };
}

// =============================================================================
// 9. TYPE III LIKELIHOOD RATIO TESTS & OMNIBUS WALD TESTS PER EFFECT
// =============================================================================

/**
 * Computes SPSS-parity Likelihood Ratio Tests (including Intercept row when applicable)
 * and STATA-parity Omnibus Wald Tests (using active VCE) for every model effect.
 */
export function computeEffectTests(dataset, design, fit, vceObj, options = {}) {
  const { computeLRT = true, computeOmnibusWald = false } = options;
  const { terms, includeIntercept, activeColSpecs, K } = design;
  const { M } = dataset;

  const lrtRows = [];
  const waldRows = [];

  // Check if any pure factor main effect is present (SPSS NOMREG overparameterized intercept equivalence rule)
  const hasFactorMainEffect = terms.some((t) => !t.isInteraction && t.factorVars.length === 1);

  if (includeIntercept) {
    if (computeLRT) {
      if (hasFactorMainEffect) {
        // IBM SPSS NOMREG exact rule: omitting intercept when factor main effects exist does not change column space
        lrtRows.push({
          effect: 'Intercept',
          reducedNeg2LL: fit.neg2LL,
          chiSq: 0,
          df: 0,
          pValue: null,
          isEquivalent: true
        });
      } else {
        const noIntDesign = assembleDesignMatrix(dataset, terms, false);
        const dfDiff = fit.P - noIntDesign.K * M;
        if (dfDiff <= 0) {
          lrtRows.push({
            effect: 'Intercept',
            reducedNeg2LL: fit.neg2LL,
            chiSq: 0,
            df: 0,
            pValue: null,
            isEquivalent: true
          });
        } else {
          const noIntFit = fitMultinomialModel(dataset, noIntDesign);
          const chiSq = Math.max(0, 2 * (fit.logLik - noIntFit.logLik));
          lrtRows.push({
            effect: 'Intercept',
            reducedNeg2LL: noIntFit.neg2LL,
            chiSq,
            df: dfDiff,
            pValue: chiSquarePValue(chiSq, dfDiff),
            isEquivalent: false
          });
        }
      }
    }

    if (computeOmnibusWald) {
      const wt = computeWaldTermTest(design, fit, vceObj.vce, '__INTERCEPT__');
      waldRows.push({
        effect: 'Intercept',
        chiSq: wt.stat,
        df: wt.df,
        pValue: wt.df > 0 ? wt.pValue : null
      });
    }
  }

  // Test each term in final model
  for (let i = 0; i < terms.length; i++) {
    const term = terms[i];

    if (computeLRT) {
      const reducedTerms = terms.filter((t) => t.id !== term.id);
      const redDesign = assembleDesignMatrix(dataset, reducedTerms, includeIntercept);
      const dfDiff = fit.P - redDesign.K * M;

      if (dfDiff <= 0) {
        lrtRows.push({
          effect: term.label,
          reducedNeg2LL: fit.neg2LL,
          chiSq: 0,
          df: 0,
          pValue: null,
          isEquivalent: true
        });
      } else {
        const redFit = fitMultinomialModel(dataset, redDesign);
        const chiSq = Math.max(0, 2 * (fit.logLik - redFit.logLik));
        lrtRows.push({
          effect: term.label,
          reducedNeg2LL: redFit.neg2LL,
          chiSq,
          df: dfDiff,
          pValue: chiSquarePValue(chiSq, dfDiff),
          isEquivalent: false
        });
      }
    }

    if (computeOmnibusWald) {
      const wt = computeWaldTermTest(design, fit, vceObj.vce, term.id);
      waldRows.push({
        effect: term.label,
        chiSq: wt.stat,
        df: wt.df,
        pValue: wt.df > 0 ? wt.pValue : null
      });
    }
  }

  return { lrtRows, waldRows };
}

// =============================================================================
// 10. MULTICOLLINEARITY DIAGNOSTICS (GVIF & TOLERANCE — FOX & MONETTE, 1992)
// =============================================================================

function matrixDeterminant(A) {
  const n = A.length;
  if (n === 0) return 1;
  if (n === 1) return A[0][0];
  if (n === 2) return A[0][0] * A[1][1] - A[0][1] * A[1][0];

  // Gaussian elimination with partial pivoting
  const M = A.map((r) => r.slice());
  let det = 1;
  for (let i = 0; i < n; i++) {
    let piv = i;
    let maxVal = Math.abs(M[i][i]);
    for (let r = i + 1; r < n; r++) {
      const v = Math.abs(M[r][i]);
      if (v > maxVal) { maxVal = v; piv = r; }
    }
    if (maxVal < 1e-15) return 0;
    if (piv !== i) {
      const tmp = M[i]; M[i] = M[piv]; M[piv] = tmp;
      det = -det;
    }
    det *= M[i][i];
    for (let r = i + 1; r < n; r++) {
      const factor = M[r][i] / M[i][i];
      for (let c = i + 1; c < n; c++) M[r][c] -= factor * M[i][c];
    }
  }
  return det;
}

/**
 * Computes GVIF, df, GVIF^(1/(2*df)), and Adjusted Tolerance per term on weighted predictor design matrix.
 */
export function computeMultinomialGvif(dataset, design) {
  const { nObs, weights, sumWeights } = dataset;
  const { activeColSpecs, terms } = design;

  const predCols = activeColSpecs.filter((c) => !c.isIntercept);
  const p = predCols.length;
  if (p < 2) {
    return terms.map((t) => {
      const df = predCols.filter((c) => c.termId === t.id).length;
      return {
        term: t.label,
        df,
        gvif: df > 0 ? 1.0 : null,
        gvifScaled: df > 0 ? 1.0 : null,
        tolerance: df > 0 ? 1.0 : null
      };
    });
  }

  // Weighted correlation matrix R (p x p)
  const means = new Float64Array(p);
  const sds = new Float64Array(p);
  for (let j = 0; j < p; j++) {
    const vals = predCols[j].values;
    let mu = 0;
    for (let i = 0; i < nObs; i++) mu += weights[i] * vals[i];
    mu /= sumWeights;
    means[j] = mu;

    let v = 0;
    for (let i = 0; i < nObs; i++) {
      const d = vals[i] - mu;
      v += weights[i] * d * d;
    }
    sds[j] = Math.sqrt(v / sumWeights);
  }

  const R = zeros(p, p);
  for (let a = 0; a < p; a++) {
    R[a][a] = 1;
    for (let b = a + 1; b < p; b++) {
      if (sds[a] < 1e-12 || sds[b] < 1e-12) {
        R[a][b] = 0;
        R[b][a] = 0;
      } else {
        const va = predCols[a].values;
        const vb = predCols[b].values;
        const ma = means[a];
        const mb = means[b];
        let cov = 0;
        for (let i = 0; i < nObs; i++) cov += weights[i] * (va[i] - ma) * (vb[i] - mb);
        const r = cov / (sumWeights * sds[a] * sds[b]);
        R[a][b] = r;
        R[b][a] = r;
      }
    }
  }

  const Rinv = invertMatrix(R);
  if (!Rinv) {
    return terms.map((t) => ({
      term: t.label,
      df: predCols.filter((c) => c.termId === t.id).length,
      gvif: null,
      gvifScaled: null,
      tolerance: null
    }));
  }

  // Fox & Monette (1992): GVIF_t = det(R_tt) * det((R^-1)_tt)
  return terms.map((t) => {
    const idxs = [];
    for (let j = 0; j < p; j++) {
      if (predCols[j].termId === t.id) idxs.push(j);
    }
    const df = idxs.length;
    if (df === 0) {
      return { term: t.label, df: 0, gvif: null, gvifScaled: null, tolerance: null };
    }
    const subR = zeros(df, df);
    const subRinv = zeros(df, df);
    for (let r = 0; r < df; r++) {
      for (let c = 0; c < df; c++) {
        subR[r][c] = R[idxs[r]][idxs[c]];
        subRinv[r][c] = Rinv[idxs[r]][idxs[c]];
      }
    }
    const gvif = Math.max(1.0, matrixDeterminant(subR) * matrixDeterminant(subRinv));
    const gvifScaled = Math.pow(gvif, 1 / (2 * df));
    const tolerance = 1 / (gvifScaled * gvifScaled);

    return { term: t.label, df, gvif, gvifScaled, tolerance };
  });
}

// =============================================================================
// 11. MARGINAL EFFECTS: AME & MEM WITH EXACT DELTA-METHOD SE (STATA MARGINS)
// =============================================================================

function softmaxSingleRow(xRow, beta, M, K) {
  const J = M + 1;
  const eta = new Float64Array(J);
  let maxEta = 0;
  for (let m = 0; m < M; m++) {
    let s = 0;
    const off = m * K;
    for (let k = 0; k < K; k++) s += xRow[k] * beta[off + k];
    eta[m] = s;
    if (s > maxEta) maxEta = s;
  }
  eta[M] = 0;
  const probs = new Float64Array(J);
  let sumExp = 0;
  for (let j = 0; j < J; j++) {
    probs[j] = Math.exp(eta[j] - maxEta);
    sumExp += probs[j];
  }
  for (let j = 0; j < J; j++) probs[j] /= sumExp;
  return probs;
}

function deltaMethodInference(est, grad, vce, zCrit) {
  const Vg = matVecMul(vce, grad);
  const variance = dot(grad, Vg);
  const se = variance > 0 ? Math.sqrt(variance) : 0;
  const z = se > 0 ? est / se : null;
  const pValue = z !== null ? 2 * (1 - normalCDF(Math.abs(z))) : null;
  return {
    estimate: est,
    se,
    z,
    pValue,
    ciLower: est - zCrit * se,
    ciUpper: est + zCrit * se
  };
}

/**
 * Computes Average Marginal Effects (AME) or Marginal Effects at Means (MEM) across ALL J
 * outcome categories (including Reference Category; sum across categories === 0) with exact
 * analytical Delta-Method standard errors (matching STATA margins, dydx(*) / atmeans).
 */
export function computeMarginalEffects(dataset, design, fit, vceObj, mode = 'ame', ciLevel = 95) {
  const { nObs, weights, sumWeights, M, J, allCategoriesOrdered, factorSpecs, covSpecs, rows } = dataset;
  const { activeColSpecs, K, terms } = design;
  const P = fit.P;
  const vce = vceObj.vce;
  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);

  // Determine which raw covariates and factors actually appear in the final active model
  const activeVars = new Set();
  for (let t = 0; t < terms.length; t++) {
    for (let v = 0; v < terms[t].vars.length; v++) activeVars.add(terms[t].vars[v]);
  }
  const activeCovs = dataset.covariates.filter((c) => activeVars.has(c));
  const activeFactors = dataset.factors.filter((f) => activeVars.has(f));

  // Build evaluation points: all observations for AME, or single weighted mean point for MEM
  let evalPoints;
  let evalWeights;
  let totalW;

  if (mode === 'mem') {
    const meanPt = {};
    for (let c = 0; c < dataset.covariates.length; c++) {
      const cn = dataset.covariates[c];
      meanPt[cn] = covSpecs[cn].weightedMean;
    }
    for (let f = 0; f < dataset.factors.length; f++) {
      const fn = dataset.factors[f];
      const fSpec = factorSpecs[fn];
      // Weighted mean of each contrast column for this factor
      const nC = fSpec.colLabels.length;
      const meanContrast = new Array(nC).fill(0);
      for (let lv = 0; lv < fSpec.levels.length; lv++) {
        const prop = fSpec.weightedCounts[lv] / sumWeights;
        for (let c = 0; c < nC; c++) {
          meanContrast[c] += prop * fSpec.contrastMatrix[lv][c];
        }
      }
      meanPt[fn] = meanContrast;
    }
    evalPoints = [meanPt];
    evalWeights = [1];
    totalW = 1;
  } else {
    evalPoints = new Array(nObs);
    evalWeights = weights;
    totalW = sumWeights;
    for (let i = 0; i < nObs; i++) {
      const pt = {};
      for (let c = 0; c < dataset.covariates.length; c++) {
        const cn = dataset.covariates[c];
        pt[cn] = rows[i].covariates[cn];
      }
      for (let f = 0; f < dataset.factors.length; f++) {
        const fn = dataset.factors[f];
        pt[fn] = factorSpecs[fn].rowLevelIdx[i];
      }
      evalPoints[i] = pt;
    }
  }

  // Precompute xRow and probabilities at each evaluation point
  const nEval = evalPoints.length;
  const evalX = new Array(nEval);
  const evalProbs = new Array(nEval);
  for (let i = 0; i < nEval; i++) {
    const xRow = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      xRow[k] = evaluateColumnAtPoint(activeColSpecs[k], evalPoints[i], factorSpecs);
    }
    evalX[i] = xRow;
    evalProbs[i] = softmaxSingleRow(xRow, fit.beta, M, K);
  }

  // Predicted Probabilities at Means (returned alongside MEM)
  let predictedAtMeans = null;
  if (mode === 'mem') {
    const pBar = evalProbs[0];
    const xBar = evalX[0];
    predictedAtMeans = allCategoriesOrdered.map((cat) => {
      const j = cat.eqIndex;
      const g = new Array(P).fill(0);
      for (let m = 0; m < M; m++) {
        const coeff = pBar[j] * ((j === m ? 1 : 0) - pBar[m]);
        const off = m * K;
        for (let k = 0; k < K; k++) g[off + k] = coeff * xBar[k];
      }
      const inf = deltaMethodInference(pBar[j], g, vce, zCrit);
      return {
        categoryLabel: cat.label,
        isReference: cat.isReference,
        prob: pBar[j],
        se: inf.se,
        ciLower: Math.max(0, inf.ciLower),
        ciUpper: Math.min(1, inf.ciUpper)
      };
    });
  }

  const results = [];

  // 1. Continuous Covariates: analytical dy/dx + exact Delta-Method gradient
  for (let ci = 0; ci < activeCovs.length; ci++) {
    const covName = activeCovs[ci];
    const meSum = new Float64Array(J);
    const gradSum = Array.from({ length: J }, () => new Float64Array(P));

    for (let i = 0; i < nEval; i++) {
      const wi = evalWeights[i];
      const xRow = evalX[i];
      const pi = evalProbs[i];

      // d_k = d(x_k) / d(covName)
      const dVec = new Float64Array(K);
      for (let k = 0; k < K; k++) {
        dVec[k] = evaluateColumnDerivWrtCov(activeColSpecs[k], covName, evalPoints[i], factorSpecs);
      }

      // c_q = d^T beta_q for q < M; c_M = 0
      const cEq = new Float64Array(J);
      let cBar = 0;
      for (let m = 0; m < M; m++) {
        let s = 0;
        const off = m * K;
        for (let k = 0; k < K; k++) s += dVec[k] * fit.beta[off + k];
        cEq[m] = s;
        cBar += pi[m] * s;
      }
      cEq[M] = 0;

      for (let j = 0; j < J; j++) {
        const pj = pi[j];
        const diffJ = cEq[j] - cBar;
        meSum[j] += wi * pj * diffJ;

        const gRow = gradSum[j];
        for (let m = 0; m < M; m++) {
          const pm = pi[m];
          const deltaJM = j === m ? 1 : 0;
          const xMult = wi * pj * ((deltaJM - pm) * diffJ - pm * (cEq[m] - cBar));
          const dMult = wi * pj * (deltaJM - pm);
          const off = m * K;
          for (let k = 0; k < K; k++) {
            gRow[off + k] += xMult * xRow[k] + dMult * dVec[k];
          }
        }
      }
    }

    for (let catIdx = 0; catIdx < allCategoriesOrdered.length; catIdx++) {
      const cat = allCategoriesOrdered[catIdx];
      const j = cat.eqIndex;
      const est = meSum[j] / totalW;
      const grad = new Array(P);
      for (let p = 0; p < P; p++) grad[p] = gradSum[j][p] / totalW;
      const inf = deltaMethodInference(est, grad, vce, zCrit);

      results.push({
        variable: covName,
        contrastLabel: 'dy/dx (Continuous)',
        categoryLabel: cat.label,
        isReference: cat.isReference,
        dyDx: inf.estimate,
        se: inf.se,
        z: inf.z,
        pValue: inf.pValue,
        ciLower: inf.ciLower,
        ciUpper: inf.ciUpper
      });
    }
  }

  // 2. Categorical Factors: discrete change P(Y=j | F=level) - P(Y=j | F=base)
  for (let fi = 0; fi < activeFactors.length; fi++) {
    const fName = activeFactors[fi];
    const fSpec = factorSpecs[fName];
    const baseIdx = fSpec.baseLevelIndex;
    const baseLabel = fSpec.levelLabels[baseIdx];

    for (let lv = 0; lv < fSpec.levels.length; lv++) {
      if (lv === baseIdx) continue;
      const lvLabel = fSpec.levelLabels[lv];

      const meSum = new Float64Array(J);
      const gradSum = Array.from({ length: J }, () => new Float64Array(P));

      for (let i = 0; i < nEval; i++) {
        const wi = evalWeights[i];
        const ptBase = { ...evalPoints[i], [fName]: baseIdx };
        const ptLvl = { ...evalPoints[i], [fName]: lv };

        const xBase = new Float64Array(K);
        const xLvl = new Float64Array(K);
        for (let k = 0; k < K; k++) {
          xBase[k] = evaluateColumnAtPoint(activeColSpecs[k], ptBase, factorSpecs);
          xLvl[k] = evaluateColumnAtPoint(activeColSpecs[k], ptLvl, factorSpecs);
        }
        const pBase = softmaxSingleRow(xBase, fit.beta, M, K);
        const pLvl = softmaxSingleRow(xLvl, fit.beta, M, K);

        for (let j = 0; j < J; j++) {
          meSum[j] += wi * (pLvl[j] - pBase[j]);
          const gRow = gradSum[j];
          for (let m = 0; m < M; m++) {
            const cLvl = wi * pLvl[j] * ((j === m ? 1 : 0) - pLvl[m]);
            const cBase = wi * pBase[j] * ((j === m ? 1 : 0) - pBase[m]);
            const off = m * K;
            for (let k = 0; k < K; k++) {
              gRow[off + k] += cLvl * xLvl[k] - cBase * xBase[k];
            }
          }
        }
      }

      for (let catIdx = 0; catIdx < allCategoriesOrdered.length; catIdx++) {
        const cat = allCategoriesOrdered[catIdx];
        const j = cat.eqIndex;
        const est = meSum[j] / totalW;
        const grad = new Array(P);
        for (let p = 0; p < P; p++) grad[p] = gradSum[j][p] / totalW;
        const inf = deltaMethodInference(est, grad, vce, zCrit);

        results.push({
          variable: fName,
          contrastLabel: `${lvLabel} vs ${baseLabel}`,
          categoryLabel: cat.label,
          isReference: cat.isReference,
          dyDx: inf.estimate,
          se: inf.se,
          z: inf.z,
          pValue: inf.pValue,
          ciLower: inf.ciLower,
          ciUpper: inf.ciUpper
        });
      }
    }
  }

  return {
    mode,
    rows: results,
    predictedAtMeans
  };
}
