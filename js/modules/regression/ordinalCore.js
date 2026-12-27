/**
 * ordinalCore.js
 * Shared Cumulative Link / Ordinal Regression Core Engine for SAT
 *
 * Parity Targets:
 *  - IBM SPSS PLUM (5 Link Functions, Ascending/Descending, 7 Contrasts, Observed Hessian)
 *  - STATA ologit / oprobit (vce(robust) N/(N-1), vce(cluster) G/(G-1), margins dydx AME)
 *  - R ordinal::clm / MASS::polr / car::vif
 *
 * Reusable across upcoming modules: Multinomial Regression, Probit/Tobit, and GLM.
 */

import {
  zeros,
  transpose,
  matMul,
  solveLinear,
  invertMatrix
} from '../../core/math/linalg.js';

import {
  normalPDF,
  normalCDF,
  normalQuantile,
  chiSquarePValue
} from '../../core/math/distributions.js';

const EPS_PROB = 1e-15;
const MAX_EXP_ARG = 36;

// ============================================================================
// 1. FIVE SPSS PLUM LINK FUNCTIONS (Tail-Safe CDF, PDF, dPDF, Inverse, diffCDF)
// ============================================================================

function safeSigmoid(eta) {
  if (eta >= 0) {
    const ez = Math.exp(-Math.min(eta, MAX_EXP_ARG));
    return 1 / (1 + ez);
  }
  const ez = Math.exp(Math.max(eta, -MAX_EXP_ARG));
  return ez / (1 + ez);
}

export const ORDINAL_LINKS = {
  logit: {
    id: 'logit',
    name: 'Logit',
    formula: 'ln(p / (1 - p))',
    cdf(eta) {
      return safeSigmoid(eta);
    },
    pdf(eta) {
      if (Math.abs(eta) > 36) return 0;
      const F = safeSigmoid(eta);
      return F * (1 - F);
    },
    dpdf(eta) {
      if (Math.abs(eta) > 36) return 0;
      const F = safeSigmoid(eta);
      return F * (1 - F) * (1 - 2 * F);
    },
    inv(p) {
      const pc = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
      return Math.log(pc / (1 - pc));
    },
    diffCdf(etaU, etaL) {
      if (etaU === Infinity && etaL === -Infinity) return 1;
      if (etaU === Infinity) return safeSigmoid(-etaL);
      if (etaL === -Infinity) return safeSigmoid(etaU);
      // Avoid 1 - 1 catastrophic cancellation in right tail
      if (etaL > 0 && etaU > 0) {
        return safeSigmoid(-etaL) - safeSigmoid(-etaU);
      }
      return safeSigmoid(etaU) - safeSigmoid(etaL);
    }
  },

  probit: {
    id: 'probit',
    name: 'Probit',
    formula: 'Φ⁻¹(p)',
    cdf(eta) {
      return normalCDF(eta);
    },
    pdf(eta) {
      if (Math.abs(eta) > 38) return 0;
      return normalPDF(eta);
    },
    dpdf(eta) {
      if (Math.abs(eta) > 38) return 0;
      return -eta * normalPDF(eta);
    },
    inv(p) {
      const pc = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
      return normalQuantile(pc);
    },
    diffCdf(etaU, etaL) {
      if (etaU === Infinity && etaL === -Infinity) return 1;
      if (etaU === Infinity) return normalCDF(-etaL);
      if (etaL === -Infinity) return normalCDF(etaU);
      if (etaL > 0 && etaU > 0) {
        return normalCDF(-etaL) - normalCDF(-etaU);
      }
      return normalCDF(etaU) - normalCDF(etaL);
    }
  },

  cloglog: {
    id: 'cloglog',
    name: 'Complementary log-log',
    formula: 'ln(-ln(1 - p))',
    cdf(eta) {
      if (eta > 3.65) return 1;
      if (eta < -36) return 0;
      const u = Math.exp(eta);
      return -Math.expm1(-u);
    },
    pdf(eta) {
      if (eta > 3.65 || eta < -36) return 0;
      const u = Math.exp(eta);
      return Math.exp(eta - u);
    },
    dpdf(eta) {
      if (eta > 3.65 || eta < -36) return 0;
      const u = Math.exp(eta);
      return (1 - u) * Math.exp(eta - u);
    },
    inv(p) {
      const pc = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
      return Math.log(-Math.log(1 - pc));
    },
    diffCdf(etaU, etaL) {
      if (etaU === Infinity && etaL === -Infinity) return 1;
      const sU = etaU === Infinity ? 0 : (etaU > 3.65 ? 0 : Math.exp(-Math.exp(Math.max(etaU, -36))));
      const sL = etaL === -Infinity ? 1 : (etaL > 3.65 ? 0 : Math.exp(-Math.exp(Math.max(etaL, -36))));
      return sL - sU;
    }
  },

  nloglog: {
    id: 'nloglog',
    name: 'Negative log-log',
    formula: '-ln(-ln(p))',
    cdf(eta) {
      if (eta < -3.65) return 0;
      if (eta > 36) return 1;
      const v = Math.exp(-eta);
      return Math.exp(-v);
    },
    pdf(eta) {
      if (eta < -3.65 || eta > 36) return 0;
      const v = Math.exp(-eta);
      return Math.exp(-eta - v);
    },
    dpdf(eta) {
      if (eta < -3.65 || eta > 36) return 0;
      const v = Math.exp(-eta);
      return (v - 1) * Math.exp(-eta - v);
    },
    inv(p) {
      const pc = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
      return -Math.log(-Math.log(pc));
    },
    diffCdf(etaU, etaL) {
      if (etaU === Infinity && etaL === -Infinity) return 1;
      if (etaU === Infinity) {
        if (etaL < -3.65) return 1;
        if (etaL > 36) return 0;
        return -Math.expm1(-Math.exp(-etaL));
      }
      if (etaL === -Infinity) {
        if (etaU < -3.65) return 0;
        if (etaU > 36) return 1;
        return Math.exp(-Math.exp(-etaU));
      }
      if (etaL > 0 && etaU > 0) {
        const vU = etaU > 36 ? 0 : Math.exp(-etaU);
        const vL = etaL > 36 ? 0 : Math.exp(-etaL);
        return Math.expm1(-vU) - Math.expm1(-vL);
      }
      const fU = etaU < -3.65 ? 0 : Math.exp(-Math.exp(-etaU));
      const fL = etaL < -3.65 ? 0 : Math.exp(-Math.exp(-etaL));
      return fU - fL;
    }
  },

  cauchit: {
    id: 'cauchit',
    name: 'Cauchit',
    formula: 'tan(π(p - 0.5))',
    cdf(eta) {
      return Math.atan(eta) / Math.PI + 0.5;
    },
    pdf(eta) {
      const d = 1 + eta * eta;
      return 1 / (Math.PI * d);
    },
    dpdf(eta) {
      const d = 1 + eta * eta;
      return (-2 * eta) / (Math.PI * d * d);
    },
    inv(p) {
      const pc = Math.min(Math.max(p, 1e-9), 1 - 1e-9);
      return Math.tan(Math.PI * (pc - 0.5));
    },
    diffCdf(etaU, etaL) {
      if (etaU === Infinity && etaL === -Infinity) return 1;
      if (etaU === Infinity) return 0.5 - Math.atan(etaL) / Math.PI;
      if (etaL === -Infinity) return Math.atan(etaU) / Math.PI + 0.5;
      if (etaL > 0 && etaU > 0) {
        return Math.atan((etaU - etaL) / (1 + etaU * etaL)) / Math.PI;
      }
      return (Math.atan(etaU) - Math.atan(etaL)) / Math.PI;
    }
  }
};

export function getOrdinalLink(linkId = 'logit') {
  return ORDINAL_LINKS[linkId] || ORDINAL_LINKS.logit;
}

// ============================================================================
// 2. VALUE SORTING & 7 IBM SPSS CONTRAST MATRICES (Reusable)
// ============================================================================

export function sortUniqueValues(rawValues, descending = false) {
  const map = new Map();
  for (let i = 0; i < rawValues.length; i++) {
    const v = rawValues[i];
    if (v === null || v === undefined || v === '') continue;
    const key = String(v);
    if (!map.has(key)) map.set(key, v);
  }
  const vals = Array.from(map.values());
  const allNumeric = vals.every(v => typeof v === 'number' || (typeof v === 'string' && v.trim() !== '' && !Number.isNaN(Number(v))));
  vals.sort((a, b) => {
    const cmp = allNumeric ? (Number(a) - Number(b)) : String(a).localeCompare(String(b), undefined, { numeric: true });
    return descending ? -cmp : cmp;
  });
  return vals;
}

export const SPSS_CONTRAST_TYPES = [
  { value: 'indicator_last', label: 'Indicator (Last — SPSS PLUM Default)' },
  { value: 'indicator_first', label: 'Indicator (First — STATA / R Default)' },
  { value: 'simple_last', label: 'Simple (Last)' },
  { value: 'simple_first', label: 'Simple (First)' },
  { value: 'deviation_last', label: 'Deviation (Last)' },
  { value: 'deviation_first', label: 'Deviation (First)' },
  { value: 'difference', label: 'Difference (Reverse Helmert)' },
  { value: 'helmert', label: 'Helmert' },
  { value: 'repeated', label: 'Repeated' },
  { value: 'polynomial', label: 'Polynomial' }
];

/**
 * Generates an L x (L - 1) coding matrix C and column descriptors for L factor levels.
 * Row i corresponds to level i (0..L-1); column j corresponds to contrast j (0..L-2).
 */
export function buildContrastMatrix(levels, contrastType = 'indicator_last', formatLabel = v => String(v)) {
  const L = levels.length;
  const df = L - 1;
  const C = zeros(L, df);
  const labels = [];
  const rawLabels = levels.map(v => formatLabel(v));

  if (df <= 0) return { matrix: C, labels, refIndex: 0 };

  let refIndex = L - 1;

  if (contrastType === 'indicator_last') {
    refIndex = L - 1;
    for (let j = 0; j < df; j++) {
      C[j][j] = 1;
      labels.push(`${rawLabels[j]} vs. ${rawLabels[refIndex]}`);
    }
  } else if (contrastType === 'indicator_first') {
    refIndex = 0;
    for (let j = 0; j < df; j++) {
      C[j + 1][j] = 1;
      labels.push(`${rawLabels[j + 1]} vs. ${rawLabels[refIndex]}`);
    }
  } else if (contrastType === 'simple_last') {
    refIndex = L - 1;
    for (let j = 0; j < df; j++) {
      for (let i = 0; i < L; i++) {
        C[i][j] = (i === j ? 1 : 0) - 1 / L;
      }
      labels.push(`${rawLabels[j]} vs. ${rawLabels[refIndex]}`);
    }
  } else if (contrastType === 'simple_first') {
    refIndex = 0;
    for (let j = 0; j < df; j++) {
      for (let i = 0; i < L; i++) {
        C[i][j] = (i === j + 1 ? 1 : 0) - 1 / L;
      }
      labels.push(`${rawLabels[j + 1]} vs. ${rawLabels[refIndex]}`);
    }
  } else if (contrastType === 'deviation_last') {
    refIndex = L - 1;
    for (let j = 0; j < df; j++) {
      C[j][j] = 1;
      C[L - 1][j] = -1;
      labels.push(`${rawLabels[j]} vs. Mean`);
    }
  } else if (contrastType === 'deviation_first') {
    refIndex = 0;
    for (let j = 0; j < df; j++) {
      C[j + 1][j] = 1;
      C[0][j] = -1;
      labels.push(`${rawLabels[j + 1]} vs. Mean`);
    }
  } else if (contrastType === 'difference') {
    // Compare each level (2..L) with mean of previous levels (exact SPSS inverse of contrast matrix)
    const K = zeros(L, L);
    for (let j = 0; j < L; j++) K[0][j] = 1 / L;
    for (let r = 1; r < L; r++) {
      for (let c = 0; c < r; c++) K[r][c] = -1 / r;
      K[r][r] = 1;
    }
    const Kinv = invertMatrix(K);
    for (let i = 0; i < L; i++) {
      for (let j = 0; j < df; j++) C[i][j] = Kinv[i][j + 1];
    }
    for (let j = 0; j < df; j++) labels.push(`${rawLabels[j + 1]} vs. Prev`);
  } else if (contrastType === 'helmert') {
    // Compare each level (1..L-1) with mean of subsequent levels
    const K = zeros(L, L);
    for (let j = 0; j < L; j++) K[0][j] = 1 / L;
    for (let r = 0; r < df; r++) {
      K[r + 1][r] = 1;
      const rem = L - r - 1;
      for (let c = r + 1; c < L; c++) K[r + 1][c] = -1 / rem;
    }
    const Kinv = invertMatrix(K);
    for (let i = 0; i < L; i++) {
      for (let j = 0; j < df; j++) C[i][j] = Kinv[i][j + 1];
    }
    for (let j = 0; j < df; j++) labels.push(`${rawLabels[j]} vs. Later`);
  } else if (contrastType === 'repeated') {
    // Compare each level k with k+1
    const K = zeros(L, L);
    for (let j = 0; j < L; j++) K[0][j] = 1 / L;
    for (let r = 0; r < df; r++) {
      K[r + 1][r] = 1;
      K[r + 1][r + 1] = -1;
    }
    const Kinv = invertMatrix(K);
    for (let i = 0; i < L; i++) {
      for (let j = 0; j < df; j++) C[i][j] = Kinv[i][j + 1];
    }
    for (let j = 0; j < df; j++) labels.push(`${rawLabels[j]} vs. ${rawLabels[j + 1]}`);
  } else if (contrastType === 'polynomial') {
    // Orthonormal polynomial contrasts via Gram-Schmidt on 1..L
    const polyNames = ['Linear', 'Quadratic', 'Cubic', '4th', '5th', '6th'];
    const basis = [];
    for (let deg = 0; deg <= df; deg++) {
      const v = new Array(L);
      for (let i = 0; i < L; i++) v[i] = Math.pow(i + 1, deg);
      for (let b = 0; b < basis.length; b++) {
        let proj = 0;
        for (let i = 0; i < L; i++) proj += v[i] * basis[b][i];
        for (let i = 0; i < L; i++) v[i] -= proj * basis[b][i];
      }
      let norm = 0;
      for (let i = 0; i < L; i++) norm += v[i] * v[i];
      norm = Math.sqrt(norm) || 1;
      for (let i = 0; i < L; i++) v[i] /= norm;
      basis.push(v);
    }
    for (let j = 0; j < df; j++) {
      for (let i = 0; i < L; i++) C[i][j] = basis[j + 1][i];
      labels.push(polyNames[j] || `Order ${j + 1}`);
    }
  }

  return { matrix: C, labels, refIndex };
}

// ============================================================================
// 3. RANK-REVEALING COLUMN-PIVOTED MGS2 QR (Collinearity / Redundancy Guard)
// ============================================================================

/**
 * Identifies linearly independent columns of X (including implicit intercept check).
 * Returns kept column indices and redundant column indices.
 */
export function detectCollinearColumns(X, weights = null, tol = 1e-10) {
  const n = X.length;
  const p = n > 0 ? X[0].length : 0;
  if (p === 0) return { keptIndices: [], redundantIndices: [], rank: 0 };

  const sqrtW = new Float64Array(n);
  let sumW = 0;
  for (let i = 0; i < n; i++) {
    const wi = weights ? weights[i] : 1;
    sqrtW[i] = Math.sqrt(Math.max(wi, 0));
    sumW += wi;
  }

  // Orthogonalize against intercept first (cumulative models always have thresholds/intercepts)
  const q0 = new Float64Array(n);
  const invSqrtSumW = 1 / Math.sqrt(Math.max(sumW, 1e-15));
  for (let i = 0; i < n; i++) q0[i] = sqrtW[i] * invSqrtSumW;

  const Q = [q0];
  const keptIndices = [];
  const redundantIndices = [];

  for (let j = 0; j < p; j++) {
    const v = new Float64Array(n);
    let origNormSq = 0;
    for (let i = 0; i < n; i++) {
      const val = X[i][j] * sqrtW[i];
      v[i] = val;
      origNormSq += val * val;
    }
    const origNorm = Math.sqrt(origNormSq);
    if (origNorm < tol) {
      redundantIndices.push(j);
      continue;
    }

    // Two-pass Modified Gram-Schmidt for numerical stability
    for (let pass = 0; pass < 2; pass++) {
      for (let k = 0; k < Q.length; k++) {
        const qk = Q[k];
        let dotVal = 0;
        for (let i = 0; i < n; i++) dotVal += qk[i] * v[i];
        for (let i = 0; i < n; i++) v[i] -= dotVal * qk[i];
      }
    }

    let remNormSq = 0;
    for (let i = 0; i < n; i++) remNormSq += v[i] * v[i];
    const remNorm = Math.sqrt(remNormSq);

    if (remNorm <= tol * origNorm) {
      redundantIndices.push(j);
    } else {
      for (let i = 0; i < n; i++) v[i] /= remNorm;
      Q.push(v);
      keptIndices.push(j);
    }
  }

  return { keptIndices, redundantIndices, rank: keptIndices.length };
}

// ============================================================================
// 4. DESIGN MATRIX ASSEMBLY (Factors, Covariates, Interactions, Centering)
// ============================================================================

/**
 * Extracts valid listwise rows and builds the design matrix X (without intercept),
 * term metadata, and coding evaluator function (used by AME and Probability Plots).
 */
export function prepareOrdinalDataset(dataContext, spec) {
  const {
    dependent,
    factors = [],
    covariates = [],
    interactions = [], // Array of arrays of variable names, e.g. [["X1", "X2"]]
    weightVar = null,
    clusterVar = null,
    descendingY = false,
    contrastType = 'indicator_last',
    centerCovariates = false
  } = spec;

  const allVars = [dependent, ...factors, ...covariates];
  if (weightVar) allVars.push(weightVar);
  if (clusterVar) allVars.push(clusterVar);
  const uniqueVars = Array.from(new Set(allVars.filter(Boolean)));

  const cols = {};
  for (const v of uniqueVars) cols[v] = dataContext.getColumn(v);
  const totalRows = dataContext.meta.rowCount;

  const validIndices = [];
  let nExcludedWeight = 0;

  for (let i = 0; i < totalRows; i++) {
    let ok = true;
    for (const v of uniqueVars) {
      const val = cols[v][i];
      if (val === null || val === undefined || val === '' || (typeof val === 'number' && !Number.isFinite(val))) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;

    // Covariates must be strictly numeric
    for (const c of covariates) {
      const num = Number(cols[c][i]);
      if (!Number.isFinite(num)) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;

    if (weightVar) {
      const w = Number(cols[weightVar][i]);
      if (!Number.isFinite(w) || w <= 0) {
        nExcludedWeight++;
        continue;
      }
    }

    validIndices.push(i);
  }

  const n = validIndices.length;
  const nExcluded = totalRows - n;

  // Ordered dependent levels
  const yRawValid = validIndices.map(idx => cols[dependent][idx]);
  const yLevels = sortUniqueValues(yRawValid, descendingY);
  const yLevelMap = new Map(yLevels.map((lvl, idx) => [String(lvl), idx]));
  const yLabels = yLevels.map(lvl => dataContext.formatValueLabel(dependent, lvl));
  const yCodes = new Int32Array(n);
  const weights = new Float64Array(n);
  const clusters = clusterVar ? new Array(n) : null;

  let sumW = 0;
  const yCounts = new Float64Array(yLevels.length);
  for (let i = 0; i < n; i++) {
    const rIdx = validIndices[i];
    const yc = yLevelMap.get(String(cols[dependent][rIdx]));
    yCodes[i] = yc;
    const wi = weightVar ? Number(cols[weightVar][rIdx]) : 1;
    weights[i] = wi;
    sumW += wi;
    yCounts[yc] += wi;
    if (clusterVar) clusters[i] = String(cols[clusterVar][rIdx]);
  }

  // Variable specifications for factors & covariates
  const varSpecs = {};
  for (const f of factors) {
    const rawVals = validIndices.map(idx => cols[f][idx]);
    const levels = sortUniqueValues(rawVals, false);
    const levelMap = new Map(levels.map((lvl, idx) => [String(lvl), idx]));
    const fmt = v => dataContext.formatValueLabel(f, v);
    const contrast = buildContrastMatrix(levels, contrastType, fmt);
    const levelCounts = new Float64Array(levels.length);
    for (let i = 0; i < n; i++) {
      const li = levelMap.get(String(cols[f][validIndices[i]]));
      levelCounts[li] += weights[i];
    }
    varSpecs[f] = {
      name: f,
      type: 'factor',
      levels,
      levelMap,
      levelLabels: levels.map(fmt),
      levelCounts,
      contrastMatrix: contrast.matrix,
      contrastLabels: contrast.labels,
      refIndex: contrast.refIndex,
      df: Math.max(0, levels.length - 1)
    };
  }

  const hasInteractions = interactions.length > 0;
  for (const c of covariates) {
    let mean = 0;
    for (let i = 0; i < n; i++) {
      mean += weights[i] * Number(cols[c][validIndices[i]]);
    }
    mean = sumW > 0 ? mean / sumW : 0;
    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const diff = Number(cols[c][validIndices[i]]) - mean;
      varSum += weights[i] * diff * diff;
    }
    const sd = sumW > 1 ? Math.sqrt(varSum / (sumW - 1)) : 0;
    varSpecs[c] = {
      name: c,
      type: 'covariate',
      mean,
      sd,
      centered: Boolean(centerCovariates && hasInteractions),
      df: 1
    };
  }

  // Helper to encode a single variable value for a given observation record
  function encodeVarValue(varName, rawVal) {
    const sp = varSpecs[varName];
    if (sp.type === 'covariate') {
      const v = Number(rawVal);
      return [sp.centered ? (v - sp.mean) : v];
    }
    const li = sp.levelMap.get(String(rawVal));
    if (li === undefined || sp.df === 0) return [];
    return sp.contrastMatrix[li];
  }

  function encodeVarLabels(varName) {
    const sp = varSpecs[varName];
    if (sp.type === 'covariate') {
      return [sp.centered ? `${varName} (centered)` : varName];
    }
    return sp.contrastLabels.map(lbl => `[${varName} = ${lbl}]`);
  }

  // Build ordered list of model terms: Main Effects (Covariates then Factors, matching SPSS PLUM) + Interactions
  const terms = [];
  for (const c of covariates) terms.push({ id: c, label: c, vars: [c], order: 1, type: 'covariate' });
  for (const f of factors) terms.push({ id: f, label: f, vars: [f], order: 1, type: 'factor' });
  for (const inter of interactions) {
    if (!Array.isArray(inter) || inter.length < 2) continue;
    const validVars = inter.filter(v => varSpecs[v]);
    if (validVars.length < 2) continue;
    const id = validVars.join(' * ');
    terms.push({ id, label: id, vars: validVars, order: validVars.length, type: 'interaction' });
  }

  // Expand columns per term (tensor product for interactions)
  const columnsMeta = [];
  const termColRanges = [];

  function cartesianLabels(arrays) {
    return arrays.reduce((acc, cur) => {
      const res = [];
      for (const a of acc) {
        for (const b of cur) res.push(a ? `${a} * ${b}` : b);
      }
      return res;
    }, ['']);
  }

  function cartesianValues(arrays) {
    return arrays.reduce((acc, cur) => {
      const res = [];
      for (const a of acc) {
        for (const b of cur) res.push(a * b);
      }
      return res;
    }, [1]);
  }

  for (const term of terms) {
    const startCol = columnsMeta.length;
    const lblLists = term.vars.map(v => encodeVarLabels(v));
    const expandedLabels = cartesianLabels(lblLists);
    for (let k = 0; k < expandedLabels.length; k++) {
      columnsMeta.push({
        colIndex: columnsMeta.length,
        termId: term.id,
        termVars: term.vars,
        label: expandedLabels[k],
        order: term.order
      });
    }
    termColRanges.push({
      termId: term.id,
      label: term.label,
      vars: term.vars,
      order: term.order,
      type: term.type,
      startCol,
      endCol: columnsMeta.length
    });
  }

  // Build row evaluator for arbitrary observation values (reused by AME and Predicted Probabilities)
  const rawRecords = new Array(n);
  const X = new Array(n);
  for (let i = 0; i < n; i++) {
    const rIdx = validIndices[i];
    const rec = {};
    for (const v of Object.keys(varSpecs)) rec[v] = cols[v][rIdx];
    rawRecords[i] = rec;
    X[i] = evaluateRow(rec);
  }

  function evaluateRow(rec) {
    const row = [];
    for (const term of terms) {
      const valLists = term.vars.map(v => encodeVarValue(v, rec[v]));
      const prod = cartesianValues(valLists);
      for (let k = 0; k < prod.length; k++) row.push(prod[k]);
    }
    return row;
  }

  return {
    n,
    totalRows,
    nExcluded,
    nExcludedWeight,
    sumW,
    dependent,
    yLevels,
    yLabels,
    yCodes,
    yCounts,
    weights,
    hasWeights: Boolean(weightVar),
    weightVar,
    clusters,
    clusterVar,
    factors,
    covariates,
    interactions,
    varSpecs,
    terms: termColRanges,
    columnsMeta,
    rawRecords,
    X,
    evaluateRow
  };
}

// ============================================================================
// 5. CUMULATIVE LINK MLE SOLVER (Reparameterized Newton-LM + Direct Polish)
// ============================================================================

/**
 * Evaluates Log-Likelihood, Score Vector (grad), Exact Observed Information (-Hess),
 * and optionally per-observation Score Matrix S (n x q) in theta = [alpha_0..M-1, beta_0..p-1].
 */
function evalCumLinkDerivatives(yCodes, X, weights, alphas, betas, link, needHess = true, needScores = false) {
  const n = yCodes.length;
  const M = alphas.length;
  const K = M + 1;
  const p = betas.length;
  const q = M + p;

  let logLik = 0;
  const grad = new Float64Array(q);
  const info = needHess ? zeros(q, q) : null;
  const scores = needScores ? new Array(n) : null;
  let minProb = 1;

  for (let i = 0; i < n; i++) {
    const k = yCodes[i];
    const wi = weights[i];
    const xi = p > 0 ? X[i] : null;

    let lin = 0;
    for (let j = 0; j < p; j++) lin += xi[j] * betas[j];

    const hasU = k < K - 1;
    const hasL = k > 0;
    const etaU = hasU ? (alphas[k] - lin) : Infinity;
    const etaL = hasL ? (alphas[k - 1] - lin) : -Infinity;

    let prob = link.diffCdf(etaU, etaL);
    if (!Number.isFinite(prob) || prob <= 0) {
      return { valid: false, logLik: -Infinity, grad, info, scores, minProb: 0 };
    }
    if (prob < minProb) minProb = prob;
    const safeP = Math.max(prob, EPS_PROB);
    logLik += wi * Math.log(safeP);

    const fU = hasU ? link.pdf(etaU) : 0;
    const fL = hasL ? link.pdf(etaL) : 0;
    const gU = fU / safeP;
    const gL = fL / safeP;
    const d = gU - gL;

    if (hasU) grad[k] += wi * gU;
    if (hasL) grad[k - 1] -= wi * gL;
    for (let j = 0; j < p; j++) {
      grad[M + j] -= wi * d * xi[j];
    }

    if (needScores) {
      const si = new Float64Array(q);
      if (hasU) si[k] = wi * gU;
      if (hasL) si[k - 1] = -wi * gL;
      for (let j = 0; j < p; j++) si[M + j] = -wi * d * xi[j];
      scores[i] = si;
    }

    if (needHess) {
      const hU = hasU ? (link.dpdf(etaU) / safeP) : 0;
      const hL = hasL ? (link.dpdf(etaL) / safeP) : 0;

      // Threshold - Threshold block (exact Observed Information = -Hess)
      if (hasU) info[k][k] += wi * (gU * gU - hU);
      if (hasL) info[k - 1][k - 1] += wi * (gL * gL + hL);
      if (hasU && hasL) {
        const cross = -wi * gU * gL;
        info[k][k - 1] += cross;
        info[k - 1][k] += cross;
      }

      // Threshold - Slope block
      if (p > 0) {
        if (hasU) {
          const cU = wi * (hU - gU * d);
          for (let j = 0; j < p; j++) {
            const val = cU * xi[j];
            info[k][M + j] += val;
            info[M + j][k] += val;
          }
        }
        if (hasL) {
          const cL = wi * (-hL + gL * d);
          for (let j = 0; j < p; j++) {
            const val = cL * xi[j];
            info[k - 1][M + j] += val;
            info[M + j][k - 1] += val;
          }
        }

        // Slope - Slope block
        const wBB = wi * (d * d - (hU - hL));
        for (let j = 0; j < p; j++) {
          const wXj = wBB * xi[j];
          for (let r = j; r < p; r++) {
            const val = wXj * xi[r];
            info[M + j][M + r] += val;
            if (r !== j) info[M + r][M + j] += val;
          }
        }
      }
    }
  }

  return { valid: true, logLik, grad, info, scores, minProb };
}

function psiToTheta(psi, M, p) {
  const alphas = new Float64Array(M);
  alphas[0] = psi[0];
  for (let m = 1; m < M; m++) {
    alphas[m] = alphas[m - 1] + Math.exp(Math.min(Math.max(psi[m], -25), 25));
  }
  const betas = new Float64Array(p);
  for (let j = 0; j < p; j++) betas[j] = psi[M + j];
  return { alphas, betas };
}

function thetaToPsi(alphas, betas) {
  const M = alphas.length;
  const p = betas.length;
  const psi = new Float64Array(M + p);
  psi[0] = alphas[0];
  for (let m = 1; m < M; m++) {
    psi[m] = Math.log(Math.max(alphas[m] - alphas[m - 1], 1e-8));
  }
  for (let j = 0; j < p; j++) psi[M + j] = betas[j];
  return psi;
}

/**
 * Fits a Cumulative Link Model on X (which may contain redundant columns).
 * Internally standardizes active columns for numerical stability and maps back exactly.
 */
export function fitOrdinalModel(yCodes, Xfull, weights, K, options = {}) {
  const {
    linkId = 'logit',
    maxIter = 100,
    tolGrad = 1e-9,
    tolStep = 1e-9,
    skipCollinearityCheck = false
  } = options;

  const link = getOrdinalLink(linkId);
  const n = yCodes.length;
  const M = K - 1;
  const pFull = (Xfull && Xfull.length > 0) ? Xfull[0].length : 0;

  let sumW = 0;
  const counts = new Float64Array(K);
  for (let i = 0; i < n; i++) {
    sumW += weights[i];
    counts[yCodes[i]] += weights[i];
  }

  // 1. Detect collinear columns
  let keptIndices = [];
  let redundantIndices = [];
  if (pFull > 0) {
    if (skipCollinearityCheck) {
      for (let j = 0; j < pFull; j++) keptIndices.push(j);
    } else {
      const colCheck = detectCollinearColumns(Xfull, weights);
      keptIndices = colCheck.keptIndices;
      redundantIndices = colCheck.redundantIndices;
    }
  }
  const p = keptIndices.length;
  const q = M + p;

  // 2. Standardize active X columns for rock-solid conditioning
  const colMeans = new Float64Array(p);
  const colSDs = new Float64Array(p);
  const Z = p > 0 ? new Array(n) : null;

  if (p > 0) {
    for (let j = 0; j < p; j++) {
      const origJ = keptIndices[j];
      let mu = 0;
      for (let i = 0; i < n; i++) mu += weights[i] * Xfull[i][origJ];
      mu /= sumW;
      let ss = 0;
      for (let i = 0; i < n; i++) {
        const d = Xfull[i][origJ] - mu;
        ss += weights[i] * d * d;
      }
      const sd = Math.sqrt(ss / sumW);
      colMeans[j] = mu;
      colSDs[j] = sd > 1e-12 ? sd : 1;
    }
    for (let i = 0; i < n; i++) {
      const zi = new Float64Array(p);
      for (let j = 0; j < p; j++) {
        zi[j] = (Xfull[i][keptIndices[j]] - colMeans[j]) / colSDs[j];
      }
      Z[i] = zi;
    }
  }

  // 3. Empirical initialization of thresholds (strictly increasing)
  const initAlphas = new Float64Array(M);
  let cumW = 0;
  for (let m = 0; m < M; m++) {
    cumW += counts[m];
    const prop = Math.min(Math.max(cumW / sumW, 1e-4), 1 - 1e-4);
    initAlphas[m] = link.inv(prop);
    if (m > 0 && initAlphas[m] <= initAlphas[m - 1] + 1e-4) {
      initAlphas[m] = initAlphas[m - 1] + 0.1;
    }
  }
  const initBetas = new Float64Array(p);
  let psi = thetaToPsi(initAlphas, initBetas);

  // 4. Stage A: Unconstrained reparameterized Newton with Levenberg-Marquardt damping
  let cur = psiToTheta(psi, M, p);
  let evalRes = evalCumLinkDerivatives(yCodes, Z, weights, cur.alphas, cur.betas, link, true, false);
  let converged = false;
  let iterations = 0;
  let lambda = 1e-6;

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    let maxGrad = 0;
    for (let a = 0; a < q; a++) maxGrad = Math.max(maxGrad, Math.abs(evalRes.grad[a]));
    if (maxGrad < tolGrad) {
      converged = true;
      break;
    }

    // Build Jacobian J = d(theta)/d(psi) (size q x q)
    const J = zeros(q, q);
    for (let m = 0; m < M; m++) J[m][0] = 1;
    for (let r = 1; r < M; r++) {
      const ed = Math.exp(Math.min(Math.max(psi[r], -25), 25));
      for (let m = r; m < M; m++) J[m][r] = ed;
    }
    for (let j = 0; j < p; j++) J[M + j][M + j] = 1;

    // Gradient in psi-space: gPsi = J^T * grad
    const gPsi = new Float64Array(q);
    for (let c = 0; c < q; c++) {
      let s = 0;
      for (let r = 0; r < q; r++) s += J[r][c] * evalRes.grad[r];
      gPsi[c] = s;
    }

    // Exact Observed Info in psi-space: H_psi = J^T * info * J - diag(0, e^delta_r * sum_{m>=r} grad_m, 0...)
    const JT = transpose(J);
    const HpsiBase = matMul(matMul(JT, evalRes.info), J);
    for (let r = 1; r < M; r++) {
      let tailGrad = 0;
      for (let m = r; m < M; m++) tailGrad += evalRes.grad[m];
      const ed = Math.exp(Math.min(Math.max(psi[r], -25), 25));
      HpsiBase[r][r] -= ed * tailGrad;
    }

    // Solve damped system until ascent direction found
    let step = null;
    let stepOk = false;
    let damp = lambda;

    for (let attempt = 0; attempt < 12; attempt++) {
      const Hreg = zeros(q, q);
      for (let a = 0; a < q; a++) {
        for (let b = 0; b < q; b++) Hreg[a][b] = HpsiBase[a][b];
        const diagScale = Math.max(Math.abs(HpsiBase[a][a]), 1);
        Hreg[a][a] += damp * diagScale;
      }
      const cand = solveLinear(Hreg, Array.from(gPsi));
      if (cand && cand.every(v => Number.isFinite(v))) {
        let dirDeriv = 0;
        for (let a = 0; a < q; a++) dirDeriv += cand[a] * gPsi[a];
        if (dirDeriv > 0) {
          step = cand;
          stepOk = true;
          break;
        }
      }
      damp = Math.max(damp * 10, 1e-4);
    }

    if (!stepOk) {
      // Fallback: steepest ascent direction
      step = Array.from(gPsi);
    }

    // Cap extreme step lengths in delta/beta space
    let maxRawStep = 0;
    for (let a = 0; a < q; a++) maxRawStep = Math.max(maxRawStep, Math.abs(step[a]));
    if (maxRawStep > 10) {
      const sc = 10 / maxRawStep;
      for (let a = 0; a < q; a++) step[a] *= sc;
    }

    // Backtracking line search
    let alphaStep = 1.0;
    let accepted = false;
    let nextPsi = null;
    let nextCur = null;
    let nextEval = null;

    for (let ls = 0; ls < 30; ls++) {
      nextPsi = new Float64Array(q);
      for (let a = 0; a < q; a++) nextPsi[a] = psi[a] + alphaStep * step[a];
      nextCur = psiToTheta(nextPsi, M, p);
      nextEval = evalCumLinkDerivatives(yCodes, Z, weights, nextCur.alphas, nextCur.betas, link, false, false);
      if (nextEval.valid && nextEval.logLik >= evalRes.logLik - 1e-12) {
        accepted = true;
        break;
      }
      alphaStep *= 0.5;
    }

    if (!accepted) {
      // Check if already at stationary point
      if (maxGrad < 1e-5) converged = true;
      break;
    }

    let maxDeltaTheta = 0;
    for (let m = 0; m < M; m++) maxDeltaTheta = Math.max(maxDeltaTheta, Math.abs(nextCur.alphas[m] - cur.alphas[m]));
    for (let j = 0; j < p; j++) maxDeltaTheta = Math.max(maxDeltaTheta, Math.abs(nextCur.betas[j] - cur.betas[j]));
    const dLL = Math.abs(nextEval.logLik - evalRes.logLik);

    psi = nextPsi;
    cur = nextCur;
    evalRes = evalCumLinkDerivatives(yCodes, Z, weights, cur.alphas, cur.betas, link, true, false);
    lambda = alphaStep === 1.0 ? Math.max(lambda * 0.2, 1e-12) : Math.min(damp * 2, 1e4);

    if (maxDeltaTheta < tolStep && dLL < 1e-11) {
      converged = true;
      break;
    }
  }

  // 5. Stage B: Direct theta-space Newton polish (up to 12 steps) for exact 1e-11 precision
  for (let pol = 0; pol < 12; pol++) {
    let maxG = 0;
    for (let a = 0; a < q; a++) maxG = Math.max(maxG, Math.abs(evalRes.grad[a]));
    if (maxG < 1e-11) {
      converged = true;
      break;
    }
    const dTheta = solveLinear(evalRes.info, Array.from(evalRes.grad));
    if (!dTheta || !dTheta.every(v => Number.isFinite(v))) break;

    let alphaStep = 1.0;
    let accepted = false;
    for (let ls = 0; ls < 12; ls++) {
      const tryA = new Float64Array(M);
      const tryB = new Float64Array(p);
      for (let m = 0; m < M; m++) tryA[m] = cur.alphas[m] + alphaStep * dTheta[m];
      for (let j = 0; j < p; j++) tryB[j] = cur.betas[j] + alphaStep * dTheta[M + j];

      let mono = true;
      for (let m = 1; m < M; m++) {
        if (tryA[m] <= tryA[m - 1] + 1e-10) {
          mono = false;
          break;
        }
      }
      if (mono) {
        const tryEval = evalCumLinkDerivatives(yCodes, Z, weights, tryA, tryB, link, false, false);
        if (tryEval.valid && tryEval.logLik >= evalRes.logLik - 1e-13) {
          cur = { alphas: tryA, betas: tryB };
          evalRes = evalCumLinkDerivatives(yCodes, Z, weights, cur.alphas, cur.betas, link, true, false);
          iterations++;
          accepted = true;
          break;
        }
      }
      alphaStep *= 0.5;
    }
    if (!accepted) break;
  }

  // 6. Final exact Hessian & Score matrix on standardized Z
  const finalZ = evalCumLinkDerivatives(yCodes, Z, weights, cur.alphas, cur.betas, link, true, true);

  // Invert standardized Observed Information
  let covZ = invertMatrix(finalZ.info);
  let singularHessian = false;
  if (!covZ) {
    singularHessian = true;
    // Slight ridge fallback only if Hessian is numerically singular (quasi-separation)
    const Hreg = zeros(q, q);
    for (let a = 0; a < q; a++) {
      for (let b = 0; b < q; b++) Hreg[a][b] = finalZ.info[a][b];
      Hreg[a][a] += 1e-8;
    }
    covZ = invertMatrix(Hreg) || zeros(q, q);
  }

  // 7. Exact back-transformation to original X scale via linear map theta_orig = T * theta_Z
  //    alpha_orig_k = alpha_Z_k + sum_j (mu_j / sd_j) * beta_Z_j
  //    beta_orig_j  = (1 / sd_j) * beta_Z_j
  const T = zeros(q, q);
  for (let m = 0; m < M; m++) {
    T[m][m] = 1;
    for (let j = 0; j < p; j++) T[m][M + j] = colMeans[j] / colSDs[j];
  }
  for (let j = 0; j < p; j++) T[M + j][M + j] = 1 / colSDs[j];

  const alphasOrig = new Float64Array(M);
  const betasOrig = new Float64Array(p);
  let shift = 0;
  for (let j = 0; j < p; j++) {
    betasOrig[j] = cur.betas[j] / colSDs[j];
    shift += colMeans[j] * betasOrig[j];
  }
  for (let m = 0; m < M; m++) alphasOrig[m] = cur.alphas[m] + shift;

  const TT = transpose(T);
  const covConventional = symmetrizeMatrix(matMul(matMul(T, covZ), TT));

  // Map full betas (inserting 0 for redundant columns)
  const betasFull = new Float64Array(pFull);
  const isRedundant = new Array(pFull).fill(false);
  for (const rIdx of redundantIndices) isRedundant[rIdx] = true;
  for (let j = 0; j < p; j++) betasFull[keptIndices[j]] = betasOrig[j];

  // Separation / quasi-separation heuristic check
  let maxAbsBetaZ = 0;
  for (let j = 0; j < p; j++) maxAbsBetaZ = Math.max(maxAbsBetaZ, Math.abs(cur.betas[j]));
  let maxGradFinal = 0;
  for (let a = 0; a < q; a++) maxGradFinal = Math.max(maxGradFinal, Math.abs(finalZ.grad[a]));
  const quasiSeparation = maxAbsBetaZ > 15 || singularHessian || finalZ.minProb < 1e-10;

  return {
    linkId: link.id,
    linkName: link.name,
    K,
    M,
    pFull,
    pFree: p,
    qFree: q,
    keptIndices,
    redundantIndices,
    isRedundant,
    alphas: alphasOrig,
    betas: betasOrig,
    betasFull,
    logLik: finalZ.logLik,
    devianceMinus2LL: -2 * finalZ.logLik,
    converged,
    iterations,
    maxGrad: maxGradFinal,
    quasiSeparation,
    singularHessian,
    covConventional,
    // Kept for exact Score-Based Sandwich VCE (HC0 / HC1 / Cluster)
    _covZ: covZ,
    _scoresZ: finalZ.scores,
    _transformT: T,
    _Z: Z,
    _alphasZ: cur.alphas,
    _betasZ: cur.betas
  };
}

export function symmetrizeMatrix(A) {
  const m = A.length;
  const S = zeros(m, m);
  for (let i = 0; i < m; i++) {
    for (let j = i; j < m; j++) {
      const avg = 0.5 * (A[i][j] + A[j][i]);
      S[i][j] = avg;
      S[j][i] = avg;
    }
  }
  return S;
}

// ============================================================================
// 6. GENERIC SCORE-BASED SANDWICH VCE (Reusable: Ordinal, Multinomial, GLM)
// ============================================================================

/**
 * Computes strictly symmetric VCE matrix from bread = I_obs^-1 and per-obs scores S.
 * Supports:
 *  - 'conventional': Observed Hessian inverse (SPSS PLUM / STATA default)
 *  - 'hc0': Huber-White unadjusted sandwich
 *  - 'hc1': STATA ML vce(robust) with N / (N - 1) finite-sample scaling
 *  - 'cluster': STATA ML vce(cluster) with G / (G - 1) cluster scaling
 */
export function computeScoreSandwichVce(fit, vceType = 'conventional', clusters = null) {
  if (vceType === 'conventional') {
    return {
      vceType: 'conventional',
      vceLabel: 'Conventional (Observed Hessian)',
      cov: fit.covConventional,
      numClusters: null
    };
  }

  const bread = fit._covZ;
  const scores = fit._scoresZ;
  const T = fit._transformT;
  const n = scores.length;
  const q = bread.length;
  const meat = zeros(q, q);
  let numClusters = null;
  let scale = 1;
  let vceLabel = 'Robust (HC0)';

  if (vceType === 'cluster' && clusters && clusters.length === n) {
    const clusterMap = new Map();
    for (let i = 0; i < n; i++) {
      const cid = clusters[i];
      let acc = clusterMap.get(cid);
      if (!acc) {
        acc = new Float64Array(q);
        clusterMap.set(cid, acc);
      }
      const si = scores[i];
      for (let a = 0; a < q; a++) acc[a] += si[a];
    }
    numClusters = clusterMap.size;
    scale = numClusters > 1 ? numClusters / (numClusters - 1) : 1;
    vceLabel = `Cluster-Robust (STATA, G = ${numClusters})`;

    for (const u of clusterMap.values()) {
      for (let a = 0; a < q; a++) {
        const ua = u[a];
        for (let b = a; b < q; b++) {
          const val = ua * u[b];
          meat[a][b] += val;
          if (b !== a) meat[b][a] += val;
        }
      }
    }
  } else {
    if (vceType === 'hc1') {
      scale = n > 1 ? n / (n - 1) : 1;
      vceLabel = 'Robust HC1 (STATA vce(robust))';
    }
    for (let i = 0; i < n; i++) {
      const si = scores[i];
      for (let a = 0; a < q; a++) {
        const sa = si[a];
        for (let b = a; b < q; b++) {
          const val = sa * si[b];
          meat[a][b] += val;
          if (b !== a) meat[b][a] += val;
        }
      }
    }
  }

  for (let a = 0; a < q; a++) {
    for (let b = 0; b < q; b++) meat[a][b] *= scale;
  }

  const covZ = matMul(matMul(bread, meat), bread);
  const covOrig = symmetrizeMatrix(matMul(matMul(T, covZ), transpose(T)));

  return {
    vceType,
    vceLabel,
    cov: covOrig,
    numClusters
  };
}

// ============================================================================
// 7. PREDICTIONS, PSEUDO R², INFORMATION CRITERIA, TYPE III LR, VIF & AME
// ============================================================================

export function predictOrdinalProbabilities(X, alphas, betasFull, linkId = 'logit') {
  const link = getOrdinalLink(linkId);
  const n = X.length;
  const M = alphas.length;
  const K = M + 1;
  const pFull = betasFull.length;

  const probs = new Array(n);
  const predictedClass = new Int32Array(n);
  const linearPred = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const xi = X[i];
    let lin = 0;
    for (let j = 0; j < pFull; j++) lin += xi[j] * betasFull[j];
    linearPred[i] = lin;

    const pi = new Float64Array(K);
    let bestK = 0;
    let bestP = -1;
    let sumP = 0;
    for (let k = 0; k < K; k++) {
      const etaU = k < K - 1 ? (alphas[k] - lin) : Infinity;
      const etaL = k > 0 ? (alphas[k - 1] - lin) : -Infinity;
      const pk = Math.max(0, link.diffCdf(etaU, etaL));
      pi[k] = pk;
      sumP += pk;
      if (pk > bestP) {
        bestP = pk;
        bestK = k;
      }
    }
    if (sumP > 0 && Math.abs(sumP - 1) > 1e-12) {
      for (let k = 0; k < K; k++) pi[k] /= sumP;
    }
    probs[i] = pi;
    predictedClass[i] = bestK;
  }

  return { probs, predictedClass, linearPred };
}

export function computeCategoricalFitMetrics(llNull, llFull, sumW, pFree, qFree) {
  const lrChiSq = Math.max(0, 2 * (llFull - llNull));
  const lrDf = pFree;
  const lrP = lrDf > 0 ? chiSquarePValue(lrChiSq, lrDf) : 1;

  const coxSnell = 1 - Math.exp((2 * (llNull - llFull)) / sumW);
  const maxCoxSnell = 1 - Math.exp((2 * llNull) / sumW);
  const nagelkerke = maxCoxSnell > 1e-15 ? coxSnell / maxCoxSnell : 0;
  const mcFadden = llNull !== 0 ? (1 - llFull / llNull) : 0;
  const mcFaddenAdj = llNull !== 0 ? (1 - (llFull - pFree) / llNull) : 0;

  const aic = -2 * llFull + 2 * qFree;
  const aicc = (sumW > qFree + 1) ? (aic + (2 * qFree * (qFree + 1)) / (sumW - qFree - 1)) : NaN;
  const bic = -2 * llFull + qFree * Math.log(sumW);

  return {
    llNull,
    llFull,
    minus2LLNull: -2 * llNull,
    minus2LLFull: -2 * llFull,
    lrChiSq,
    lrDf,
    lrP,
    coxSnell,
    nagelkerke,
    mcFadden,
    mcFaddenAdj,
    aic,
    aicc,
    bic
  };
}

/**
 * Type III Likelihood Ratio Tests (drop each term's columns and refit).
 * Matches SPSS GENLIN / R ordinal::drop1 / car::Anova Type III LR.
 */
export function computeOrdinalTypeIIILrTests(dataset, fullFit) {
  const results = [];
  const { yCodes, X, weights, yLevels, terms } = dataset;
  const K = yLevels.length;

  for (const term of terms) {
    const dropSet = new Set();
    for (let c = term.startCol; c < term.endCol; c++) dropSet.add(c);

    // Count active columns belonging to this term
    const activeDropped = fullFit.keptIndices.filter(idx => dropSet.has(idx));
    if (activeDropped.length === 0) {
      results.push({
        term: term.label,
        minus2LLReduced: fullFit.devianceMinus2LL,
        chiSq: 0,
        df: 0,
        p: NaN,
        redundant: true
      });
      continue;
    }

    const keepCols = [];
    for (let c = 0; c < fullFit.pFull; c++) {
      if (!dropSet.has(c)) keepCols.push(c);
    }

    const Xred = X.map(row => keepCols.map(c => row[c]));
    const redFit = fitOrdinalModel(yCodes, Xred, weights, K, { linkId: fullFit.linkId });
    const chiSq = Math.max(0, 2 * (fullFit.logLik - redFit.logLik));
    const df = Math.max(1, fullFit.qFree - redFit.qFree);
    const p = chiSquarePValue(chiSq, df);

    results.push({
      term: term.label,
      minus2LLReduced: redFit.devianceMinus2LL,
      chiSq,
      df,
      p,
      redundant: false
    });
  }

  return results;
}

/**
 * Computes Generalized VIF (GVIF, GVIF^(1/(2*df)), Tolerance) from the slope covariance matrix.
 * Matches R car::vif() for GLM / clm / polr models.
 */
export function computeOrdinalVif(dataset, fullFit, covMatrix) {
  const M = fullFit.M;
  const p = fullFit.pFree;
  if (p <= 1) return [];

  // Extract slope covariance submatrix V_beta (p x p) and convert to correlation matrix R
  const V = zeros(p, p);
  const sd = new Float64Array(p);
  for (let i = 0; i < p; i++) {
    sd[i] = Math.sqrt(Math.max(covMatrix[M + i][M + i], 1e-30));
    for (let j = 0; j < p; j++) V[i][j] = covMatrix[M + i][M + j];
  }
  const R = zeros(p, p);
  for (let i = 0; i < p; i++) {
    for (let j = 0; j < p; j++) R[i][j] = V[i][j] / (sd[i] * sd[j]);
  }

  const Rinv = invertMatrix(R);
  const detR = matrixDeterminant(R);

  // Map original column index -> active slope index
  const origToActive = new Map();
  for (let i = 0; i < p; i++) origToActive.set(fullFit.keptIndices[i], i);

  const rows = [];
  for (const term of dataset.terms) {
    const activeIdx = [];
    for (let c = term.startCol; c < term.endCol; c++) {
      if (origToActive.has(c)) activeIdx.push(origToActive.get(c));
    }
    const df = activeIdx.length;
    if (df === 0) continue;

    let gvif = NaN;
    if (df === 1 && Rinv) {
      gvif = Rinv[activeIdx[0]][activeIdx[0]];
    } else if (detR > 1e-30) {
      const compIdx = [];
      const activeSet = new Set(activeIdx);
      for (let i = 0; i < p; i++) {
        if (!activeSet.has(i)) compIdx.push(i);
      }
      const detSub = matrixDeterminant(extractSubmatrix(R, activeIdx));
      const detComp = compIdx.length > 0 ? matrixDeterminant(extractSubmatrix(R, compIdx)) : 1;
      gvif = (detSub * detComp) / detR;
    }

    const gvifAdj = Number.isFinite(gvif) && gvif > 0 ? Math.pow(gvif, 1 / (2 * df)) : NaN;
    const equivVif = Number.isFinite(gvifAdj) ? gvifAdj * gvifAdj : NaN;
    const tolerance = Number.isFinite(equivVif) && equivVif > 0 ? (1 / equivVif) : NaN;

    rows.push({
      term: term.label,
      df,
      gvif,
      gvifAdj,
      tolerance
    });
  }

  return rows;
}

function extractSubmatrix(A, indices) {
  const m = indices.length;
  const B = zeros(m, m);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) B[i][j] = A[indices[i]][indices[j]];
  }
  return B;
}

function matrixDeterminant(A) {
  const n = A.length;
  if (n === 0) return 1;
  if (n === 1) return A[0][0];
  // Gaussian elimination with partial pivoting
  const M = A.map(row => row.slice());
  let det = 1;
  for (let i = 0; i < n; i++) {
    let pivot = i;
    let maxVal = Math.abs(M[i][i]);
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(M[r][i]) > maxVal) {
        maxVal = Math.abs(M[r][i]);
        pivot = r;
      }
    }
    if (maxVal < 1e-18) return 0;
    if (pivot !== i) {
      const tmp = M[i];
      M[i] = M[pivot];
      M[pivot] = tmp;
      det = -det;
    }
    det *= M[i][i];
    for (let r = i + 1; r < n; r++) {
      const f = M[r][i] / M[i][i];
      for (let c = i + 1; c < n; c++) M[r][c] -= f * M[i][c];
    }
  }
  return det;
}

/**
 * Computes Average Marginal Effects (AME) per outcome category k = 0..K-1 with Delta-Method SE.
 * Matches STATA `margins, dydx(*) predict(outcome(#k))`:
 *  - Covariates: weighted average of analytical derivative dP(Y=k)/dX_j (incorporating interactions)
 *  - Factors: weighted average discrete difference P(Y=k | F=level) - P(Y=k | F=refLevel)
 */
export function computeOrdinalAME(dataset, fullFit, covMatrix, ciLevel = 95) {
  const { n, sumW, weights, yLevels, yLabels, rawRecords, varSpecs, covariates, factors, evaluateRow } = dataset;
  const K = yLevels.length;
  const M = fullFit.M;
  const p = fullFit.pFree;
  const q = fullFit.qFree;
  const link = getOrdinalLink(fullFit.linkId);
  const zCrit = normalQuantile(0.5 + (ciLevel / 100) / 2);

  // Build active parameter vector theta = [alphas (M), betas (p)]
  const theta0 = new Float64Array(q);
  for (let m = 0; m < M; m++) theta0[m] = fullFit.alphas[m];
  for (let j = 0; j < p; j++) theta0[M + j] = fullFit.betas[j];

  function unpackTheta(th) {
    const a = th.subarray(0, M);
    const b = th.subarray(M, q);
    return { a, b };
  }

  function dotActive(rowFull, betasActive) {
    let s = 0;
    for (let j = 0; j < p; j++) s += rowFull[fullFit.keptIndices[j]] * betasActive[j];
    return s;
  }

  const results = [];

  // Helper: Delta-Method gradient via central difference on theta (step = 1e-6)
  function deltaSE(evalVectorFn) {
    const base = evalVectorFn(theta0); // Float64Array(K)
    const grads = Array.from({ length: K }, () => new Float64Array(q));
    const h = 1e-6;
    const thPlus = new Float64Array(theta0);
    const thMinus = new Float64Array(theta0);

    for (let a = 0; a < q; a++) {
      const step = h * Math.max(1, Math.abs(theta0[a]));
      thPlus[a] = theta0[a] + step;
      thMinus[a] = theta0[a] - step;
      const vP = evalVectorFn(thPlus);
      const vM = evalVectorFn(thMinus);
      for (let k = 0; k < K; k++) {
        grads[k][a] = (vP[k] - vM[k]) / (2 * step);
      }
      thPlus[a] = theta0[a];
      thMinus[a] = theta0[a];
    }

    const ses = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      const gk = grads[k];
      let v = 0;
      for (let a = 0; a < q; a++) {
        let rowSum = 0;
        for (let b = 0; b < q; b++) rowSum += covMatrix[a][b] * gk[b];
        v += gk[a] * rowSum;
      }
      ses[k] = Math.sqrt(Math.max(v, 0));
    }
    return { est: base, se: ses };
  }

  // 1. Covariates: exact derivative dL/dx_j per row (computed via central diff on x_j for interaction generality)
  for (const covName of covariates) {
    const sp = varSpecs[covName];
    const hX = Math.max(1e-5, sp.sd * 1e-5);
    const dRowDx = new Array(n);
    for (let i = 0; i < n; i++) {
      const rec = rawRecords[i];
      const origX = Number(rec[covName]);
      const recP = { ...rec, [covName]: origX + hX };
      const recM = { ...rec, [covName]: origX - hX };
      const rowP = evaluateRow(recP);
      const rowM = evaluateRow(recM);
      const deriv = new Float64Array(p);
      for (let j = 0; j < p; j++) {
        const idx = fullFit.keptIndices[j];
        deriv[j] = (rowP[idx] - rowM[idx]) / (2 * hX);
      }
      dRowDx[i] = deriv;
    }

    const evalCovAME = (th) => {
      const { a, b } = unpackTheta(th);
      const out = new Float64Array(K);
      for (let i = 0; i < n; i++) {
        const wi = weights[i];
        const lin = dotActive(dataset.X[i], b);
        let dLin = 0;
        const dr = dRowDx[i];
        for (let j = 0; j < p; j++) dLin += dr[j] * b[j];
        for (let k = 0; k < K; k++) {
          const fU = k < K - 1 ? link.pdf(a[k] - lin) : 0;
          const fL = k > 0 ? link.pdf(a[k - 1] - lin) : 0;
          // d/dx [F(alpha_k - L) - F(alpha_{k-1} - L)] = (fL - fU) * dL/dx
          out[k] += wi * (fL - fU) * dLin;
        }
      }
      for (let k = 0; k < K; k++) out[k] /= sumW;
      return out;
    };

    const { est, se } = deltaSE(evalCovAME);
    for (let k = 0; k < K; k++) {
      const z = se[k] > 0 ? est[k] / se[k] : NaN;
      const pVal = Number.isFinite(z) ? 2 * (1 - normalCDF(Math.abs(z))) : NaN;
      results.push({
        predictor: covName,
        outcome: yLabels[k],
        outcomeIndex: k,
        dyDx: est[k],
        se: se[k],
        z,
        p: pVal,
        ciLow: est[k] - zCrit * se[k],
        ciHigh: est[k] + zCrit * se[k]
      });
    }
  }

  // 2. Factors: discrete first difference vs reference level
  for (const facName of factors) {
    const sp = varSpecs[facName];
    if (sp.levels.length < 2) continue;
    const refLevel = sp.levels[sp.refIndex];
    const refLabel = sp.levelLabels[sp.refIndex];

    const Xref = new Array(n);
    for (let i = 0; i < n; i++) {
      Xref[i] = evaluateRow({ ...rawRecords[i], [facName]: refLevel });
    }

    for (let li = 0; li < sp.levels.length; li++) {
      if (li === sp.refIndex) continue;
      const lvl = sp.levels[li];
      const lvlLabel = sp.levelLabels[li];
      const Xlvl = new Array(n);
      for (let i = 0; i < n; i++) {
        Xlvl[i] = evaluateRow({ ...rawRecords[i], [facName]: lvl });
      }

      const evalFacAME = (th) => {
        const { a, b } = unpackTheta(th);
        const out = new Float64Array(K);
        for (let i = 0; i < n; i++) {
          const wi = weights[i];
          const lin1 = dotActive(Xlvl[i], b);
          const lin0 = dotActive(Xref[i], b);
          for (let k = 0; k < K; k++) {
            const p1 = link.diffCdf(k < K - 1 ? a[k] - lin1 : Infinity, k > 0 ? a[k - 1] - lin1 : -Infinity);
            const p0 = link.diffCdf(k < K - 1 ? a[k] - lin0 : Infinity, k > 0 ? a[k - 1] - lin0 : -Infinity);
            out[k] += wi * (p1 - p0);
          }
        }
        for (let k = 0; k < K; k++) out[k] /= sumW;
        return out;
      };

      const { est, se } = deltaSE(evalFacAME);
      for (let k = 0; k < K; k++) {
        const z = se[k] > 0 ? est[k] / se[k] : NaN;
        const pVal = Number.isFinite(z) ? 2 * (1 - normalCDF(Math.abs(z))) : NaN;
        results.push({
          predictor: `${facName}: ${lvlLabel} vs. ${refLabel}`,
          outcome: yLabels[k],
          outcomeIndex: k,
          dyDx: est[k],
          se: se[k],
          z,
          p: pVal,
          ciLow: est[k] - zCrit * se[k],
          ciHigh: est[k] + zCrit * se[k]
        });
      }
    }
  }

  return results;
}

// ============================================================================
// 8. LIGHTWEIGHT BINARY LOGIT HELPER (Used by Brant Test in ordinalDiagnostics)
// ============================================================================

/**
 * Fits binary logistic regression P(Z = 1 | X) = sigmoid(b0 + X * b) via IRLS + step halving.
 * Returns intercept, slopes, predicted probabilities pi, and full covariance (X_int^T W X_int)^-1.
 */
export function fitBinaryLogitForBrant(zBin, Xactive, weights, maxIter = 50) {
  const n = zBin.length;
  const p = Xactive[0].length;
  const q = p + 1;

  // Design matrix with intercept in column 0
  const Xint = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Float64Array(q);
    row[0] = 1;
    for (let j = 0; j < p; j++) row[j + 1] = Xactive[i][j];
    Xint[i] = row;
  }

  let sumW = 0;
  let sumWZ = 0;
  for (let i = 0; i < n; i++) {
    sumW += weights[i];
    sumWZ += weights[i] * zBin[i];
  }
  const pBar = Math.min(Math.max(sumWZ / sumW, 1e-4), 1 - 1e-4);
  const beta = new Float64Array(q);
  beta[0] = Math.log(pBar / (1 - pBar));

  function evalLL(bVec) {
    let ll = 0;
    for (let i = 0; i < n; i++) {
      let eta = 0;
      const xi = Xint[i];
      for (let j = 0; j < q; j++) eta += xi[j] * bVec[j];
      const pi = safeSigmoid(eta);
      const pc = Math.min(Math.max(pi, 1e-15), 1 - 1e-15);
      ll += weights[i] * (zBin[i] * Math.log(pc) + (1 - zBin[i]) * Math.log(1 - pc));
    }
    return ll;
  }

  let curLL = evalLL(beta);
  let converged = false;

  for (let iter = 0; iter < maxIter; iter++) {
    const H = zeros(q, q);
    const g = new Float64Array(q);
    for (let i = 0; i < n; i++) {
      const xi = Xint[i];
      let eta = 0;
      for (let j = 0; j < q; j++) eta += xi[j] * beta[j];
      const pi = safeSigmoid(eta);
      const wi = weights[i];
      const r = wi * (zBin[i] - pi);
      const v = wi * Math.max(pi * (1 - pi), 1e-12);
      for (let j = 0; j < q; j++) {
        g[j] += r * xi[j];
        const vxj = v * xi[j];
        for (let rIdx = j; rIdx < q; rIdx++) {
          const val = vxj * xi[rIdx];
          H[j][rIdx] += val;
          if (rIdx !== j) H[rIdx][j] += val;
        }
      }
    }

    let maxG = 0;
    for (let j = 0; j < q; j++) maxG = Math.max(maxG, Math.abs(g[j]));
    if (maxG < 1e-9) {
      converged = true;
      break;
    }

    let step = solveLinear(H, Array.from(g));
    if (!step || !step.every(v => Number.isFinite(v))) {
      for (let j = 0; j < q; j++) H[j][j] += 1e-6;
      step = solveLinear(H, Array.from(g));
      if (!step) break;
    }

    let t = 1.0;
    let accepted = false;
    for (let ls = 0; ls < 20; ls++) {
      const cand = new Float64Array(q);
      for (let j = 0; j < q; j++) cand[j] = beta[j] + t * step[j];
      const nextLL = evalLL(cand);
      if (Number.isFinite(nextLL) && nextLL >= curLL - 1e-11) {
        let maxD = 0;
        for (let j = 0; j < q; j++) {
          maxD = Math.max(maxD, Math.abs(cand[j] - beta[j]));
          beta[j] = cand[j];
        }
        curLL = nextLL;
        accepted = true;
        if (maxD < 1e-9) converged = true;
        break;
      }
      t *= 0.5;
    }
    if (!accepted || converged) break;
  }

  // Final probabilities and Fisher Information
  const pi = new Float64Array(n);
  const Hfinal = zeros(q, q);
  for (let i = 0; i < n; i++) {
    const xi = Xint[i];
    let eta = 0;
    for (let j = 0; j < q; j++) eta += xi[j] * beta[j];
    pi[i] = safeSigmoid(eta);
    const v = weights[i] * Math.max(pi[i] * (1 - pi[i]), 1e-12);
    for (let j = 0; j < q; j++) {
      const vxj = v * xi[j];
      for (let rIdx = j; rIdx < q; rIdx++) {
        const val = vxj * xi[rIdx];
        Hfinal[j][rIdx] += val;
        if (rIdx !== j) Hfinal[rIdx][j] += val;
      }
    }
  }

  const cov = invertMatrix(Hfinal);
  return {
    beta,
    slopes: beta.subarray(1, q),
    pi,
    Xint,
    cov,
    logLik: curLL,
    converged
  };
}
