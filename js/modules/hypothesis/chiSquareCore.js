/**
 * chiSquareCore.js
 * Pure statistical computation engine and native SVG chart builder
 * for Chi-Square Tests & Nominal Crosstabulation (SAT v1.3).
 */

import {
  logGamma,
  chiSquarePValue,
  normalCDF,
  normalQuantile
} from "../../core/math/distributions.js";
import { createSeededRNG } from "../../core/math/optimizers.js";

/* ==========================================================================
   1. UTILITY & CONTINGENCY TABLE CONSTRUCTION
   ========================================================================== */

export function sortCategories(values, isNumeric) {
  const uniq = [];
  const seen = new Set();
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    const key = isNumeric ? String(Number(v)) : String(v);
    if (!seen.has(key)) {
      seen.add(key);
      uniq.push(isNumeric ? Number(v) : String(v));
    }
  }
  if (isNumeric) {
    uniq.sort((a, b) => a - b);
  } else {
    uniq.sort((a, b) => String(a).localeCompare(String(b), undefined, { numeric: true }));
  }
  return uniq;
}

export function isCategoryValueNumeric(meta, rawValues) {
  if (meta && meta.dataType === "number") return true;
  if (!rawValues || rawValues.length === 0) return false;
  for (let i = 0; i < rawValues.length; i++) {
    if (typeof rawValues[i] !== "number" || !Number.isFinite(rawValues[i])) {
      return false;
    }
  }
  return true;
}

/**
 * Builds an R x C contingency table with counts, marginals, expected counts,
 * percentages, residuals, and Cochran assumption diagnostics.
 */
export function buildContingencyTable({
  rowValues,
  colValues,
  rowVar,
  colVar,
  rowMeta,
  colMeta,
  formatValueLabel,
  fixedRowCats = null,
  fixedColCats = null
}) {
  const N = rowValues.length;
  const rowNumeric = isCategoryValueNumeric(rowMeta, rowValues);
  const colNumeric = isCategoryValueNumeric(colMeta, colValues);

  const rowCats = fixedRowCats
    ? fixedRowCats.slice()
    : sortCategories(rowValues, rowNumeric);
  const colCats = fixedColCats
    ? fixedColCats.slice()
    : sortCategories(colValues, colNumeric);

  const R = rowCats.length;
  const C = colCats.length;

  const rowIndexMap = new Map();
  for (let i = 0; i < R; i++) {
    rowIndexMap.set(rowNumeric ? String(Number(rowCats[i])) : String(rowCats[i]), i);
  }
  const colIndexMap = new Map();
  for (let j = 0; j < C; j++) {
    colIndexMap.set(colNumeric ? String(Number(colCats[j])) : String(colCats[j]), j);
  }

  const obs = Array.from({ length: R }, () => new Array(C).fill(0));
  const rowTotals = new Array(R).fill(0);
  const colTotals = new Array(C).fill(0);

  for (let idx = 0; idx < N; idx++) {
    const rKey = rowNumeric ? String(Number(rowValues[idx])) : String(rowValues[idx]);
    const cKey = colNumeric ? String(Number(colValues[idx])) : String(colValues[idx]);
    const r = rowIndexMap.get(rKey);
    const c = colIndexMap.get(cKey);
    if (r !== undefined && c !== undefined) {
      obs[r][c] += 1;
      rowTotals[r] += 1;
      colTotals[c] += 1;
    }
  }

  // Filter out completely empty rows/cols ONLY if not fixed (strata tables can have 0 margins)
  const expected = Array.from({ length: R }, () => new Array(C).fill(0));
  const rowPct = Array.from({ length: R }, () => new Array(C).fill(0));
  const colPct = Array.from({ length: R }, () => new Array(C).fill(0));
  const totalPct = Array.from({ length: R }, () => new Array(C).fill(0));
  const unstdResid = Array.from({ length: R }, () => new Array(C).fill(0));
  const stdResid = Array.from({ length: R }, () => new Array(C).fill(null));
  const adjResid = Array.from({ length: R }, () => new Array(C).fill(null));

  let lt5Count = 0;
  let minExpected = Infinity;

  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const e = N > 0 ? (rowTotals[i] * colTotals[j]) / N : 0;
      expected[i][j] = e;
      if (e < 5) lt5Count++;
      if (e < minExpected) minExpected = e;

      const o = obs[i][j];
      rowPct[i][j] = rowTotals[i] > 0 ? (o / rowTotals[i]) * 100 : 0;
      colPct[i][j] = colTotals[j] > 0 ? (o / colTotals[j]) * 100 : 0;
      totalPct[i][j] = N > 0 ? (o / N) * 100 : 0;

      const diff = o - e;
      unstdResid[i][j] = diff;
      stdResid[i][j] = e > 0 ? diff / Math.sqrt(e) : null;

      if (e > 0 && N > 0) {
        const denom = Math.sqrt(e * (1 - rowTotals[i] / N) * (1 - colTotals[j] / N));
        adjResid[i][j] = denom > 0 ? diff / denom : null;
      }
    }
  }

  if (!Number.isFinite(minExpected)) minExpected = 0;

  const rowLabels = rowCats.map((v) => formatValueLabel(rowVar, v));
  const colLabels = colCats.map((v) => formatValueLabel(colVar, v));

  // Count non-zero margin rows & cols (for active dimension checks)
  const activeR = rowTotals.filter((t) => t > 0).length;
  const activeC = colTotals.filter((t) => t > 0).length;

  return {
    rowVar,
    colVar,
    rowNumeric,
    colNumeric,
    isBothNumeric: rowNumeric && colNumeric,
    rowCats,
    colCats,
    rowLabels,
    colLabels,
    R,
    C,
    activeR,
    activeC,
    N,
    obs,
    rowTotals,
    colTotals,
    expected,
    rowPct,
    colPct,
    totalPct,
    unstdResid,
    stdResid,
    adjResid,
    cochran: {
      lt5Count,
      totalCells: R * C,
      lt5Pct: R * C > 0 ? (lt5Count / (R * C)) * 100 : 0,
      minExpected
    }
  };
}

/**
 * Strips zero-total rows/columns for stratum-level association tests
 * (SPSS computes stratum tests on the non-empty subtable).
 */
export function compactContingencyTable(ct) {
  const keepRows = [];
  const keepCols = [];
  for (let i = 0; i < ct.R; i++) {
    if (ct.rowTotals[i] > 0) keepRows.push(i);
  }
  for (let j = 0; j < ct.C; j++) {
    if (ct.colTotals[j] > 0) keepCols.push(j);
  }
  if (keepRows.length === ct.R && keepCols.length === ct.C) return ct;

  const R = keepRows.length;
  const C = keepCols.length;
  const N = ct.N;
  const obs = Array.from({ length: R }, (_, ri) =>
    keepCols.map((cj) => ct.obs[keepRows[ri]][cj])
  );
  const rowTotals = keepRows.map((ri) => ct.rowTotals[ri]);
  const colTotals = keepCols.map((cj) => ct.colTotals[cj]);
  const expected = Array.from({ length: R }, () => new Array(C).fill(0));
  let lt5Count = 0;
  let minExpected = Infinity;

  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const e = N > 0 ? (rowTotals[i] * colTotals[j]) / N : 0;
      expected[i][j] = e;
      if (e < 5) lt5Count++;
      if (e < minExpected) minExpected = e;
    }
  }
  if (!Number.isFinite(minExpected)) minExpected = 0;

  return {
    ...ct,
    R,
    C,
    activeR: R,
    activeC: C,
    rowCats: keepRows.map((ri) => ct.rowCats[ri]),
    colCats: keepCols.map((cj) => ct.colCats[cj]),
    rowLabels: keepRows.map((ri) => ct.rowLabels[ri]),
    colLabels: keepCols.map((cj) => ct.colLabels[cj]),
    obs,
    rowTotals,
    colTotals,
    expected,
    cochran: {
      lt5Count,
      totalCells: R * C,
      lt5Pct: R * C > 0 ? (lt5Count / (R * C)) * 100 : 0,
      minExpected
    }
  };
}

/* ==========================================================================
   2. CHI-SQUARE TESTS & FISHER'S EXACT TEST (2x2)
   ========================================================================== */

function hypergeomProb(k, r1, c1, N) {
  const r2 = N - r1;
  const c2 = N - c1;
  const logP =
    logGamma(r1 + 1) +
    logGamma(r2 + 1) +
    logGamma(c1 + 1) +
    logGamma(c2 + 1) -
    logGamma(N + 1) -
    logGamma(k + 1) -
    logGamma(r1 - k + 1) -
    logGamma(c1 - k + 1) -
    logGamma(r2 - c1 + k + 1);
  return Math.exp(logP);
}

export function computeFisherExact2x2(a, b, c, d) {
  const r1 = a + b;
  const c1 = a + c;
  const N = a + b + c + d;
  if (N <= 0 || r1 <= 0 || c1 <= 0 || r1 === N || c1 === N) {
    return { pTwoSided: 1.0, pOneSided: 1.0 };
  }

  const minK = Math.max(0, r1 + c1 - N);
  const maxK = Math.min(r1, c1);
  const pObs = hypergeomProb(a, r1, c1, N);
  const threshold = pObs * (1 + 1e-7); // Relative tolerance (R/SPSS standard)
  const expectedA = (r1 * c1) / N;

  let pTwoSided = 0;
  let pOneSided = 0;

  for (let k = minK; k <= maxK; k++) {
    const pk = hypergeomProb(k, r1, c1, N);
    if (pk <= threshold) {
      pTwoSided += pk;
    }
    if (a <= expectedA) {
      if (k <= a) pOneSided += pk;
    } else {
      if (k >= a) pOneSided += pk;
    }
  }

  return {
    pTwoSided: Math.min(1.0, pTwoSided),
    pOneSided: Math.min(1.0, pOneSided)
  };
}

export function computeChiSquareTests(rawCt) {
  const ct = compactContingencyTable(rawCt);
  const { R, C, N, obs, expected, rowTotals, colTotals, rowCats, colCats, isBothNumeric } = ct;

  if (R < 2 || C < 2 || N < 1) {
    return { computable: false, reason: "At least 2 non-empty rows and 2 non-empty columns are required." };
  }

  const df = (R - 1) * (C - 1);
  let pearson = 0;
  let lr = 0;

  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const o = obs[i][j];
      const e = expected[i][j];
      if (e > 0) {
        const diff = o - e;
        pearson += (diff * diff) / e;
        if (o > 0) {
          lr += 2 * o * Math.log(o / e);
        }
      }
    }
  }

  const pPearson = chiSquarePValue(pearson, df);
  const pLR = chiSquarePValue(lr, df);

  // Continuity Correction (Yates) & Fisher's Exact (2x2 only)
  let yates = null;
  let pYates = null;
  let fisher = null;

  if (R === 2 && C === 2) {
    const a = obs[0][0];
    const b = obs[0][1];
    const c = obs[1][0];
    const d = obs[1][1];
    const denom = rowTotals[0] * rowTotals[1] * colTotals[0] * colTotals[1];
    if (denom > 0) {
      const num = Math.max(0, Math.abs(a * d - b * c) - N / 2);
      yates = (N * num * num) / denom;
      pYates = chiSquarePValue(yates, 1);
    }
    fisher = computeFisherExact2x2(a, b, c, d);
  }

  // Linear-by-Linear Association (Mantel-Haenszel Chi-Square, numeric variables only — SPSS standard)
  let linearByLinear = null;
  let pLinear = null;
  if (isBothNumeric && N > 1) {
    let meanU = 0;
    let meanV = 0;
    for (let i = 0; i < R; i++) meanU += rowTotals[i] * rowCats[i];
    for (let j = 0; j < C; j++) meanV += colTotals[j] * colCats[j];
    meanU /= N;
    meanV /= N;

    let sUU = 0;
    let sVV = 0;
    let sUV = 0;
    for (let i = 0; i < R; i++) {
      const du = rowCats[i] - meanU;
      sUU += rowTotals[i] * du * du;
    }
    for (let j = 0; j < C; j++) {
      const dv = colCats[j] - meanV;
      sVV += colTotals[j] * dv * dv;
    }
    for (let i = 0; i < R; i++) {
      const du = rowCats[i] - meanU;
      for (let j = 0; j < C; j++) {
        sUV += obs[i][j] * du * (colCats[j] - meanV);
      }
    }
    if (sUU > 0 && sVV > 0) {
      const r = sUV / Math.sqrt(sUU * sVV);
      linearByLinear = (N - 1) * r * r;
      pLinear = chiSquarePValue(linearByLinear, 1);
    }
  }

  return {
    computable: true,
    is2x2: R === 2 && C === 2,
    R,
    C,
    N,
    df,
    pearson,
    pPearson,
    yates,
    pYates,
    likelihoodRatio: lr,
    pLR,
    fisher,
    linearByLinear,
    pLinear,
    cochran: ct.cochran
  };
}

/* ==========================================================================
   3. MONTE CARLO EXACT TEST FOR R x C (Pearson, LR, Fisher-Freeman-Halton)
   ========================================================================== */

export function computeMonteCarloExact(rawCt, chiTests, samples = 2000, seed = 20261227) {
  const ct = compactContingencyTable(rawCt);
  const { R, C, N, obs, expected, rowTotals, colTotals } = ct;

  if (!chiTests.computable || R < 2 || C < 2) {
    return { computable: false, reason: "Table must be at least 2x2." };
  }
  if (N > 10000) {
    return {
      computable: false,
      reason: `Sample size (N = ${N}) exceeds 10,000 limit for synchronous Monte Carlo simulation.`
    };
  }

  const B = Math.max(500, Math.min(10000, Math.floor(samples)));
  const rng = createSeededRNG(seed);

  // Precompute log-factorials up to N
  const logFact = new Float64Array(N + 1);
  logFact[0] = 0;
  for (let i = 1; i <= N; i++) {
    logFact[i] = logFact[i - 1] + Math.log(i);
  }

  // Observed Fisher-Freeman-Halton log-factorial sum:
  // P(table) = const * exp(-sum(log(n_ij!))), so P_sim <= P_obs <=> sumLogFact_sim >= sumLogFact_obs
  let obsLogFactSum = 0;
  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      obsLogFactSum += logFact[obs[i][j]];
    }
  }

  // Flat expected & inverse expected for fast inner loop
  const totalCells = R * C;
  const flatExp = new Float64Array(totalCells);
  const invExp = new Float64Array(totalCells);
  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const idx = i * C + j;
      flatExp[idx] = expected[i][j];
      invExp[idx] = expected[i][j] > 0 ? 1 / expected[i][j] : 0;
    }
  }

  // Construct fixed row assignment and mutable column assignment
  const rowAssign = new Int32Array(N);
  const colAssign = new Int32Array(N);
  let pos = 0;
  for (let i = 0; i < R; i++) {
    for (let k = 0; k < rowTotals[i]; k++) rowAssign[pos++] = i * C;
  }
  pos = 0;
  for (let j = 0; j < C; j++) {
    for (let k = 0; k < colTotals[j]; k++) colAssign[pos++] = j;
  }

  const simObs = new Int32Array(totalCells);
  const eps = 1e-11;
  const obsChi = chiTests.pearson;
  const obsLR = chiTests.likelihoodRatio;

  let cntChi = 0;
  let cntLR = 0;
  let cntFFH = 0;

  for (let b = 0; b < B; b++) {
    // Fisher-Yates shuffle on colAssign
    for (let k = N - 1; k > 0; k--) {
      const swapIdx = Math.floor(rng() * (k + 1));
      const tmp = colAssign[k];
      colAssign[k] = colAssign[swapIdx];
      colAssign[swapIdx] = tmp;
    }

    simObs.fill(0);
    for (let k = 0; k < N; k++) {
      simObs[rowAssign[k] + colAssign[k]] += 1;
    }

    let simChi = 0;
    let simLR = 0;
    let simLogFactSum = 0;

    for (let idx = 0; idx < totalCells; idx++) {
      const o = simObs[idx];
      const e = flatExp[idx];
      const diff = o - e;
      simChi += diff * diff * invExp[idx];
      if (o > 0) {
        simLR += 2 * o * Math.log(o * invExp[idx]);
        simLogFactSum += logFact[o];
      }
    }

    if (simChi >= obsChi - eps) cntChi++;
    if (simLR >= obsLR - eps) cntLR++;
    if (simLogFactSum >= obsLogFactSum - eps) cntFFH++;
  }

  const z99 = normalQuantile(0.995);
  const summarize = (count) => {
    const p = (count + 1) / (B + 1);
    const se = Math.sqrt((p * (1 - p)) / B);
    return {
      p,
      ciLow: Math.max(0, p - z99 * se),
      ciHigh: Math.min(1, p + z99 * se)
    };
  };

  return {
    computable: true,
    samples: B,
    seed,
    pearson: summarize(cntChi),
    likelihoodRatio: summarize(cntLR),
    fisherFreemanHalton: summarize(cntFFH)
  };
}

/* ==========================================================================
   4. SYMMETRIC MEASURES (Phi, Cramer's V, Contingency Coefficient)
   ========================================================================== */

export function computeSymmetricMeasures(rawCt, chiTests) {
  const ct = compactContingencyTable(rawCt);
  if (!chiTests.computable) return { computable: false };

  const { R, C, N, obs, rowTotals, colTotals } = ct;
  const chiSq = chiTests.pearson;
  const p = chiTests.pPearson;

  // SPSS convention: signed Phi for 2x2 tables, non-negative sqrt(chiSq/N) for larger tables
  let phi;
  if (R === 2 && C === 2) {
    const denom = Math.sqrt(rowTotals[0] * rowTotals[1] * colTotals[0] * colTotals[1]);
    phi = denom > 0 ? (obs[0][0] * obs[1][1] - obs[0][1] * obs[1][0]) / denom : 0;
  } else {
    phi = Math.sqrt(chiSq / N);
  }

  const minDim = Math.min(R - 1, C - 1);
  const cramerV = minDim > 0 ? Math.sqrt(chiSq / (N * minDim)) : 0;
  const contingencyCoeff = Math.sqrt(chiSq / (chiSq + N));

  return {
    computable: true,
    phi,
    cramerV,
    contingencyCoeff,
    approxSig: p
  };
}

/* ==========================================================================
   5. DIRECTIONAL MEASURES (SPSS Exact: Lambda, Goodman & Kruskal's Tau, Uncertainty Coeff.)
   ========================================================================== */

export function computeDirectionalMeasures(rawCt, chiTests) {
  const ct = compactContingencyTable(rawCt);
  if (!chiTests.computable) return { computable: false };

  const { R, C, N, obs, rowTotals, colTotals } = ct;
  const df = (R - 1) * (C - 1);

  // --- A. Goodman & Kruskal's Lambda ---
  // Marginal modes (k = modal row, l = modal col)
  let rModalIdx = 0;
  for (let i = 1; i < R; i++) {
    if (rowTotals[i] > rowTotals[rModalIdx]) rModalIdx = i;
  }
  const rModal = rowTotals[rModalIdx];

  let cModalIdx = 0;
  for (let j = 1; j < C; j++) {
    if (colTotals[j] > colTotals[cModalIdx]) cModalIdx = j;
  }
  const cModal = colTotals[cModalIdx];

  // Row maxima l_i (SPSS tie-breaker: prefer cModalIdx when tied for max)
  const rowMaxVal = new Array(R).fill(0);
  const rowMaxCol = new Array(R).fill(0);
  let sumRowMax = 0;
  for (let i = 0; i < R; i++) {
    let bestVal = -1;
    let bestJ = 0;
    for (let j = 0; j < C; j++) {
      if (obs[i][j] > bestVal) {
        bestVal = obs[i][j];
        bestJ = j;
      }
    }
    if (obs[i][cModalIdx] === bestVal) bestJ = cModalIdx;
    rowMaxVal[i] = bestVal;
    rowMaxCol[i] = bestJ;
    sumRowMax += bestVal;
  }

  // Column maxima k_j (SPSS tie-breaker: prefer rModalIdx when tied for max)
  const colMaxVal = new Array(C).fill(0);
  const colMaxRow = new Array(C).fill(0);
  let sumColMax = 0;
  for (let j = 0; j < C; j++) {
    let bestVal = -1;
    let bestI = 0;
    for (let i = 0; i < R; i++) {
      if (obs[i][j] > bestVal) {
        bestVal = obs[i][j];
        bestI = i;
      }
    }
    if (obs[rModalIdx][j] === bestVal) bestI = rModalIdx;
    colMaxVal[j] = bestVal;
    colMaxRow[j] = bestI;
    sumColMax += bestVal;
  }

  // Lambda Column Dependent (predict Col from Row)
  const computeLambdaDep = (sumMax, modal, otherCount, maxValArr, maxIdxArr, modalIdx, isColDep) => {
    const denom = N - modal;
    if (denom <= 0) {
      return { value: null, ase1: null, approxT: null, approxSig: null };
    }
    const val = (sumMax - modal) / denom;

    let sumSameModal = 0;
    let sumDiffPlus = 0;
    let sumDiffMinus = 0;
    for (let idx = 0; idx < otherCount; idx++) {
      if (maxIdxArr[idx] === modalIdx) {
        sumSameModal += maxValArr[idx];
      } else {
        const nModalCell = isColDep ? obs[idx][modalIdx] : obs[modalIdx][idx];
        sumDiffPlus += maxValArr[idx] + nModalCell;
        sumDiffMinus += maxValArr[idx] - nModalCell;
      }
    }

    const var1Num = (N - sumMax) * (sumMax + modal - 2 * sumSameModal);
    const ase1 = var1Num > 0 ? Math.sqrt(var1Num) / Math.pow(denom, 1.5) : 0;

    const var0Num = sumDiffPlus - (sumDiffMinus * sumDiffMinus) / N;
    const ase0 = var0Num > 0 ? Math.sqrt(var0Num) / denom : 0;

    let approxT = null;
    let approxSig = null;
    if (ase0 > 0) {
      approxT = val / ase0;
      approxSig = 2 * (1 - normalCDF(Math.abs(approxT)));
    }
    return { value: val, ase1, approxT, approxSig };
  };

  const lambdaColDep = computeLambdaDep(sumRowMax, cModal, R, rowMaxVal, rowMaxCol, cModalIdx, true);
  const lambdaRowDep = computeLambdaDep(sumColMax, rModal, C, colMaxVal, colMaxRow, rModalIdx, false);

  // Symmetric Lambda (multinomial delta method — exact SPSS algorithm)
  const wSym = 2 * N - rModal - cModal;
  let lambdaSym = { value: null, ase1: null, approxT: null, approxSig: null };
  if (wSym > 0) {
    const xSym = sumRowMax + sumColMax - rModal - cModal;
    const val = xSym / wSym;
    let sumA = 0;
    let sumA2 = 0;
    let sumD = 0;
    let sumD2 = 0;

    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const n = obs[i][j];
        if (n === 0) continue;
        const u = (j === rowMaxCol[i] ? 1 : 0) + (i === colMaxRow[j] ? 1 : 0);
        const v = (i === rModalIdx ? 1 : 0) + (j === cModalIdx ? 1 : 0);
        const a = wSym * u + (xSym - wSym) * v;
        const d = u - v;
        sumA += n * a;
        sumA2 += n * a * a;
        sumD += n * d;
        sumD2 += n * d * d;
      }
    }

    const var1Num = sumA2 - (sumA * sumA) / N;
    const ase1 = var1Num > 0 ? Math.sqrt(var1Num) / (wSym * wSym) : 0;

    const var0Num = sumD2 - (sumD * sumD) / N;
    const ase0 = var0Num > 0 ? Math.sqrt(var0Num) / wSym : 0;

    let approxT = null;
    let approxSig = null;
    if (ase0 > 0) {
      approxT = val / ase0;
      approxSig = 2 * (1 - normalCDF(Math.abs(approxT)));
    }
    lambdaSym = { value: val, ase1, approxT, approxSig };
  }

  // --- B. Goodman & Kruskal's Tau ---
  const computeTau = (isColDep) => {
    // If isColDep: predict Col given Row; else predict Row given Col
    const nPred = isColDep ? R : C;
    const nDep = isColDep ? C : R;
    const predTotals = isColDep ? rowTotals : colTotals;
    const depTotals = isColDep ? colTotals : rowTotals;

    let sumDepSq = 0;
    for (let j = 0; j < nDep; j++) sumDepSq += depTotals[j] * depTotals[j];
    const delta = N - sumDepSq / N;
    if (delta <= 0) return { value: null, ase1: null, approxSig: null };

    const rowSumSqOverR = new Array(nPred).fill(0);
    let sumCond = 0;
    for (let i = 0; i < nPred; i++) {
      let s = 0;
      for (let j = 0; j < nDep; j++) {
        const n = isColDep ? obs[i][j] : obs[j][i];
        s += n * n;
      }
      rowSumSqOverR[i] = predTotals[i] > 0 ? s / (predTotals[i] * predTotals[i]) : 0;
      sumCond += predTotals[i] > 0 ? s / predTotals[i] : 0;
    }

    const nu = sumCond - sumDepSq / N;
    const tau = Math.max(0, nu / delta);

    // Exact multinomial delta-method ASE1 (SPSS CROSSTABS algorithm)
    const invN2SumDepSq = sumDepSq / (N * N);
    let sumGrad2 = 0;
    let sumGrad = 0;
    for (let i = 0; i < nPred; i++) {
      for (let j = 0; j < nDep; j++) {
        const n = isColDep ? obs[i][j] : obs[j][i];
        if (n === 0) continue;
        const dNu = (2 * n) / predTotals[i] - rowSumSqOverR[i] - (2 * depTotals[j]) / N + invN2SumDepSq;
        const dDelta = 1 - (2 * depTotals[j]) / N + invN2SumDepSq;
        const grad = (delta * dNu - nu * dDelta) / (delta * delta);
        sumGrad += n * grad;
        sumGrad2 += n * grad * grad;
      }
    }
    const varTau = Math.max(0, sumGrad2 - (sumGrad * sumGrad) / N);
    const ase1 = Math.sqrt(varTau);

    // SPSS Chi-Square approximation for Tau significance
    const stat = (N - 1) * (nDep - 1) * tau;
    const approxSig = chiSquarePValue(stat, df);

    return { value: tau, ase1, approxSig };
  };

  const tauColDep = computeTau(true);
  const tauRowDep = computeTau(false);

  // --- C. Uncertainty Coefficient (Theil's U) ---
  let hR = 0;
  for (let i = 0; i < R; i++) {
    const p = rowTotals[i] / N;
    if (p > 0) hR -= p * Math.log(p);
  }
  let hC = 0;
  for (let j = 0; j < C; j++) {
    const p = colTotals[j] / N;
    if (p > 0) hC -= p * Math.log(p);
  }
  let hRC = 0;
  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const p = obs[i][j] / N;
      if (p > 0) hRC -= p * Math.log(p);
    }
  }
  const mutualInfo = Math.max(0, hR + hC - hRC);

  // Common ASE0(I) & Approx. T (identical across Symmetric, Row Dep, Col Dep in SPSS)
  let sumLog2 = 0;
  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const n = obs[i][j];
      if (n > 0) {
        const term = Math.log((n * N) / (rowTotals[i] * colTotals[j]));
        sumLog2 += n * term * term;
      }
    }
  }
  const varI0 = Math.max(0, sumLog2 - N * mutualInfo * mutualInfo);
  const ase0I = Math.sqrt(varI0) / N;
  const uncApproxT = ase0I > 0 ? mutualInfo / ase0I : null;
  const uncApproxSig = chiTests.pLR; // SPSS uses Likelihood Ratio p-value

  // Symmetric U
  let uncSym = { value: null, ase1: null, approxT: uncApproxT, approxSig: uncApproxSig };
  if (hR + hC > 0) {
    const val = (2 * mutualInfo) / (hR + hC);
    let sumSq = 0;
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const n = obs[i][j];
        if (n > 0) {
          const term =
            hRC * Math.log((rowTotals[i] * colTotals[j]) / (N * N)) -
            (hR + hC) * Math.log(n / N);
          sumSq += n * term * term;
        }
      }
    }
    const ase1 = (2 * Math.sqrt(sumSq)) / (N * (hR + hC) * (hR + hC));
    uncSym = { value: val, ase1, approxT: uncApproxT, approxSig: uncApproxSig };
  }

  // Row Dependent U (U_{R|C})
  let uncRowDep = { value: null, ase1: null, approxT: uncApproxT, approxSig: uncApproxSig };
  if (hR > 0) {
    const val = mutualInfo / hR;
    let sumSq = 0;
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const n = obs[i][j];
        if (n > 0) {
          const term =
            hR * Math.log(n / colTotals[j]) +
            (hC - hRC) * Math.log(rowTotals[i] / N);
          sumSq += n * term * term;
        }
      }
    }
    const ase1 = Math.sqrt(sumSq) / (N * hR * hR);
    uncRowDep = { value: val, ase1, approxT: uncApproxT, approxSig: uncApproxSig };
  }

  // Column Dependent U (U_{C|R})
  let uncColDep = { value: null, ase1: null, approxT: uncApproxT, approxSig: uncApproxSig };
  if (hC > 0) {
    const val = mutualInfo / hC;
    let sumSq = 0;
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const n = obs[i][j];
        if (n > 0) {
          const term =
            hC * Math.log(n / rowTotals[i]) +
            (hR - hRC) * Math.log(colTotals[j] / N);
          sumSq += n * term * term;
        }
      }
    }
    const ase1 = Math.sqrt(sumSq) / (N * hC * hC);
    uncColDep = { value: val, ase1, approxT: uncApproxT, approxSig: uncApproxSig };
  }

  return {
    computable: true,
    lambda: { symmetric: lambdaSym, rowDep: lambdaRowDep, colDep: lambdaColDep },
    tau: { rowDep: tauRowDep, colDep: tauColDep },
    uncertainty: { symmetric: uncSym, rowDep: uncRowDep, colDep: uncColDep }
  };
}

/* ==========================================================================
   6. RISK ESTIMATE (Odds Ratio, Log Odds Ratio, Cohort Relative Risk — 2x2)
   ========================================================================== */

export function computeRiskEstimate(rawCt, ciLevel = 95, haldaneCorrection = false) {
  const ct = compactContingencyTable(rawCt);
  if (ct.R !== 2 || ct.C !== 2) {
    return {
      computable: false,
      reason: `Risk Estimate is only computed for 2×2 tables (current non-empty table is ${ct.R}×${ct.C}).`
    };
  }

  const z = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  let a = ct.obs[0][0];
  let b = ct.obs[0][1];
  let c = ct.obs[1][0];
  let d = ct.obs[1][1];
  const hasZeroCell = a === 0 || b === 0 || c === 0 || d === 0;
  const appliedHaldane = haldaneCorrection && hasZeroCell;

  if (appliedHaldane) {
    a += 0.5;
    b += 0.5;
    c += 0.5;
    d += 0.5;
  }

  // Odds Ratio
  let or = null, orLow = null, orHigh = null;
  let logOr = null, logOrSE = null, logOrLow = null, logOrHigh = null;
  if (a > 0 && b > 0 && c > 0 && d > 0) {
    or = (a * d) / (b * c);
    logOr = Math.log(or);
    logOrSE = Math.sqrt(1 / a + 1 / b + 1 / c + 1 / d);
    logOrLow = logOr - z * logOrSE;
    logOrHigh = logOr + z * logOrSE;
    orLow = Math.exp(logOrLow);
    orHigh = Math.exp(logOrHigh);
  } else if (b * c > 0) {
    or = (a * d) / (b * c);
  }

  // Cohort Relative Risk for Col = Cat 0
  let rr1 = null, rr1Low = null, rr1High = null;
  const r1 = a + b;
  const r2 = c + d;
  if (r1 > 0 && r2 > 0 && c > 0) {
    rr1 = (a / r1) / (c / r2);
    if (a > 0) {
      const se = Math.sqrt(1 / a - 1 / r1 + 1 / c - 1 / r2);
      rr1Low = Math.exp(Math.log(rr1) - z * se);
      rr1High = Math.exp(Math.log(rr1) + z * se);
    }
  }

  // Cohort Relative Risk for Col = Cat 1
  let rr2 = null, rr2Low = null, rr2High = null;
  if (r1 > 0 && r2 > 0 && d > 0) {
    rr2 = (b / r1) / (d / r2);
    if (b > 0) {
      const se = Math.sqrt(1 / b - 1 / r1 + 1 / d - 1 / r2);
      rr2Low = Math.exp(Math.log(rr2) - z * se);
      rr2High = Math.exp(Math.log(rr2) + z * se);
    }
  }

  return {
    computable: true,
    ciLevel,
    appliedHaldane,
    hasZeroCell,
    rowLabels: ct.rowLabels,
    colLabels: ct.colLabels,
    N: ct.N,
    oddsRatio: { value: or, ciLow: orLow, ciHigh: orHigh },
    logOddsRatio: { value: logOr, se: logOrSE, ciLow: logOrLow, ciHigh: logOrHigh },
    rrCol1: { value: rr1, ciLow: rr1Low, ciHigh: rr1High },
    rrCol2: { value: rr2, ciLow: rr2Low, ciHigh: rr2High }
  };
}

/* ==========================================================================
   7. SYMMETRIC SQUARE TABLE TESTS: McNemar / McNemar-Bowker & Cohen's Kappa
   ========================================================================== */

function hasIdenticalCategories(ct) {
  if (ct.R !== ct.C || ct.R < 2) return false;
  for (let i = 0; i < ct.R; i++) {
    const rKey = ct.rowNumeric ? String(Number(ct.rowCats[i])) : String(ct.rowCats[i]);
    const cKey = ct.colNumeric ? String(Number(ct.colCats[i])) : String(ct.colCats[i]);
    if (rKey !== cKey) return false;
  }
  return true;
}

export function computeMcNemarBowker(rawCt) {
  const ct = compactContingencyTable(rawCt);
  if (!hasIdenticalCategories(ct)) {
    return {
      computable: false,
      reason: "McNemar / McNemar-Bowker test requires a square table with identical row and column categories."
    };
  }

  const { R, obs, N } = ct;
  if (R === 2) {
    const b = obs[0][1];
    const c = obs[1][0];
    const m = b + c;
    let pExact = 1.0;
    let chiSqCC = null;
    let pAsymp = null;

    if (m > 0) {
      const k = Math.min(b, c);
      let sumP = 0;
      const logHalf = -Math.LN2;
      for (let x = 0; x <= k; x++) {
        const logP = logGamma(m + 1) - logGamma(x + 1) - logGamma(m - x + 1) + m * logHalf;
        sumP += Math.exp(logP);
      }
      pExact = Math.min(1.0, 2 * sumP);

      const diff = Math.max(0, Math.abs(b - c) - 1);
      chiSqCC = (diff * diff) / m;
      pAsymp = chiSquarePValue(chiSqCC, 1);
    }

    return {
      computable: true,
      is2x2: true,
      N,
      discordant: m,
      chiSqCC,
      df: 1,
      pAsymp,
      pExact
    };
  }

  // K x K McNemar-Bowker Test of Symmetry
  let q = 0;
  let df = 0;
  for (let i = 0; i < R; i++) {
    for (let j = i + 1; j < R; j++) {
      const sum = obs[i][j] + obs[j][i];
      if (sum > 0) {
        const diff = obs[i][j] - obs[j][i];
        q += (diff * diff) / sum;
        df += 1;
      }
    }
  }
  return {
    computable: true,
    is2x2: false,
    N,
    stat: q,
    df,
    pAsymp: df > 0 ? chiSquarePValue(q, df) : null
  };
}

export function computeCohensKappa(rawCt) {
  const ct = compactContingencyTable(rawCt);
  if (!hasIdenticalCategories(ct)) {
    return {
      computable: false,
      reason: "Cohen's Kappa requires a square table with identical row and column categories."
    };
  }

  const { R, N, obs, rowTotals, colTotals } = ct;
  if (N <= 0) return { computable: false, reason: "No valid observations." };

  let diagSum = 0;
  let expDiagSum = 0;
  for (let i = 0; i < R; i++) {
    diagSum += obs[i][i];
    expDiagSum += rowTotals[i] * colTotals[i];
  }

  const po = diagSum / N;
  const pe = expDiagSum / (N * N);
  if (1 - pe <= 1e-12) {
    return { computable: false, reason: "Expected agreement equals 1; Kappa is undefined." };
  }

  const kappa = (po - pe) / (1 - pe);

  // ASE0 (under H0: kappa = 0) — Fleiss, Cohen & Everitt (1969) / SPSS Algorithms
  let sumRC = 0;
  for (let i = 0; i < R; i++) {
    sumRC += rowTotals[i] * colTotals[i] * (rowTotals[i] + colTotals[i]);
  }
  const var0Inner = pe + pe * pe - sumRC / (N * N * N);
  const ase0 = var0Inner > 0 ? Math.sqrt(var0Inner) / ((1 - pe) * Math.sqrt(N)) : 0;

  // ASE1 (asymptotic SE under general alternative) — Fleiss, Cohen & Everitt (1969) / SPSS Algorithms
  let A = 0;
  let B = 0;
  for (let i = 0; i < R; i++) {
    const pRowI = rowTotals[i] / N;
    const pColI = colTotals[i] / N;
    const tA = 1 - (pRowI + pColI) * (1 - kappa);
    A += (obs[i][i] / N) * tA * tA;

    for (let j = 0; j < R; j++) {
      if (i === j || obs[i][j] === 0) continue;
      const tB = pColI + rowTotals[j] / N;
      B += (obs[i][j] / N) * tB * tB;
    }
  }
  B *= (1 - kappa) * (1 - kappa);
  const Cterm = Math.pow(kappa - pe * (1 - kappa), 2);
  const var1Inner = Math.max(0, A + B - Cterm);
  const ase1 = Math.sqrt(var1Inner) / ((1 - pe) * Math.sqrt(N));

  let approxT = null;
  let approxSig = null;
  if (ase0 > 0) {
    approxT = kappa / ase0;
    approxSig = 2 * (1 - normalCDF(Math.abs(approxT)));
  }

  return {
    computable: true,
    N,
    kappa,
    ase1,
    approxT,
    approxSig
  };
}

/* ==========================================================================
   8. COCHRAN'S & MANTEL-HAENSZEL STATISTICS (2 x 2 x K Stratified Tables)
   ========================================================================== */

function solveBreslowDayAStar(r1, r2, c1, c2, psi) {
  const n = r1 + r2;
  const L = Math.max(0, r1 + c1 - n);
  const U = Math.min(r1, c1);
  if (L >= U) return L;
  if (Math.abs(psi - 1) < 1e-12) return (r1 * c1) / n;

  const s = n - r1 - c1; // = d - a
  const A = psi - 1;
  const B = -(psi * (r1 + c1) + s);
  const D = psi * r1 * c1;
  const disc = Math.max(0, B * B - 4 * A * D);
  const sqrtDisc = Math.sqrt(disc);

  const root1 = (-B - sqrtDisc) / (2 * A);
  const root2 = (-B + sqrtDisc) / (2 * A);

  const inBounds = (x) => x >= L - 1e-9 && x <= U + 1e-9;
  if (inBounds(root1) && !inBounds(root2)) return Math.min(U, Math.max(L, root1));
  if (inBounds(root2) && !inBounds(root1)) return Math.min(U, Math.max(L, root2));

  // Fallback: pick root closer to interval midpoint
  const mid = (L + U) / 2;
  const best = Math.abs(root1 - mid) <= Math.abs(root2 - mid) ? root1 : root2;
  return Math.min(U, Math.max(L, best));
}

export function computeMantelHaenszel(strataTables, ciLevel = 95) {
  const valid2x2 = strataTables.filter((t) => t.R === 2 && t.C === 2 && t.N > 0);
  if (valid2x2.length < 1) {
    return {
      computable: false,
      reason: "Cochran's and Mantel-Haenszel statistics require 2×2 tables across layer strata."
    };
  }

  let sumA = 0;
  let sumE = 0;
  let sumVMH = 0;
  let sumVC = 0;
  let Rsum = 0;
  let Ssum = 0;
  let sumPR = 0;
  let sumPSQR = 0;
  let sumQS = 0;

  for (let k = 0; k < valid2x2.length; k++) {
    const t = valid2x2[k];
    const a = t.obs[0][0];
    const b = t.obs[0][1];
    const c = t.obs[1][0];
    const d = t.obs[1][1];
    const r1 = a + b;
    const r2 = c + d;
    const c1 = a + c;
    const c2 = b + d;
    const n = t.N;

    sumA += a;
    sumE += (r1 * c1) / n;

    if (n > 1) {
      sumVMH += (r1 * r2 * c1 * c2) / (n * n * (n - 1));
    }
    sumVC += (r1 * r2 * c1 * c2) / (n * n * n);

    const Rk = (a * d) / n;
    const Sk = (b * c) / n;
    const Pk = (a + d) / n;
    const Qk = (b + c) / n;

    Rsum += Rk;
    Ssum += Sk;
    sumPR += Pk * Rk;
    sumPSQR += Pk * Sk + Qk * Rk;
    sumQS += Qk * Sk;
  }

  const diff = sumA - sumE;
  const cochranStat = sumVC > 0 ? (diff * diff) / sumVC : null;
  const cochranP = cochranStat !== null ? chiSquarePValue(cochranStat, 1) : null;

  const mhNum = Math.max(0, Math.abs(diff) - 0.5);
  const mhStat = sumVMH > 0 ? (mhNum * mhNum) / sumVMH : null;
  const mhP = mhStat !== null ? chiSquarePValue(mhStat, 1) : null;

  // Common Odds Ratio & Robins-Breslow-Greenland SE
  let commonOR = null;
  let lnOR = null;
  let seLnOR = null;
  let pCommonOR = null;
  let ciLowOR = null;
  let ciHighOR = null;
  let ciLowLn = null;
  let ciHighLn = null;

  const z = normalQuantile(1 - (1 - ciLevel / 100) / 2);

  if (Rsum > 0 && Ssum > 0) {
    commonOR = Rsum / Ssum;
    lnOR = Math.log(commonOR);
    const varLnOR =
      sumPR / (2 * Rsum * Rsum) +
      sumPSQR / (2 * Rsum * Ssum) +
      sumQS / (2 * Ssum * Ssum);
    seLnOR = Math.sqrt(Math.max(0, varLnOR));
    if (seLnOR > 0) {
      pCommonOR = 2 * (1 - normalCDF(Math.abs(lnOR / seLnOR)));
      ciLowLn = lnOR - z * seLnOR;
      ciHighLn = lnOR + z * seLnOR;
      ciLowOR = Math.exp(ciLowLn);
      ciHighOR = Math.exp(ciHighLn);
    }
  }

  // Breslow-Day & Tarone's Test of Homogeneity of Odds Ratios
  let bdStat = null;
  let taroneStat = null;
  let bdDF = 0;
  let bdP = null;
  let taroneP = null;

  if (commonOR !== null && commonOR > 0) {
    let sumBD = 0;
    let sumDiffStar = 0;
    let sumVStar = 0;
    let nonDegenerate = 0;

    for (let k = 0; k < valid2x2.length; k++) {
      const t = valid2x2[k];
      const a = t.obs[0][0];
      const b = t.obs[0][1];
      const c = t.obs[1][0];
      const d = t.obs[1][1];
      const r1 = a + b;
      const r2 = c + d;
      const c1 = a + c;
      const c2 = b + d;
      if (r1 <= 0 || r2 <= 0 || c1 <= 0 || c2 <= 0) continue;

      const aStar = solveBreslowDayAStar(r1, r2, c1, c2, commonOR);
      const bStar = r1 - aStar;
      const cStar = c1 - aStar;
      const dStar = r2 - cStar;
      if (aStar <= 0 || bStar <= 0 || cStar <= 0 || dStar <= 0) continue;

      const vStar = 1 / (1 / aStar + 1 / bStar + 1 / cStar + 1 / dStar);
      const dA = a - aStar;
      sumBD += (dA * dA) / vStar;
      sumDiffStar += dA;
      sumVStar += vStar;
      nonDegenerate += 1;
    }

    if (nonDegenerate >= 2) {
      bdDF = nonDegenerate - 1;
      bdStat = sumBD;
      taroneStat = Math.max(0, sumBD - (sumDiffStar * sumDiffStar) / sumVStar);
      bdP = chiSquarePValue(bdStat, bdDF);
      taroneP = chiSquarePValue(taroneStat, bdDF);
    }
  }

  return {
    computable: true,
    ciLevel,
    strataCount: valid2x2.length,
    cochran: { stat: cochranStat, df: 1, p: cochranP },
    mantelHaenszel: { stat: mhStat, df: 1, p: mhP },
    homogeneity: {
      df: bdDF,
      breslowDay: { stat: bdStat, p: bdP },
      tarone: { stat: taroneStat, p: taroneP }
    },
    commonOR: {
      estimate: commonOR,
      lnEstimate: lnOR,
      seLn: seLnOR,
      p: pCommonOR,
      ciLow: ciLowOR,
      ciHigh: ciHighOR,
      ciLowLn,
      ciHighLn
    }
  };
}

/* ==========================================================================
   9. POST-HOC COMPARE COLUMN PROPORTIONS (SPSS Z-Test with Bonferroni)
   ========================================================================== */

export function computeColumnProportionsZTest(rawCt) {
  const ct = compactContingencyTable(rawCt);
  const { R, C, obs, colTotals, rowLabels, colLabels } = ct;
  if (R < 2 || C < 2) return [];

  const numPairs = (C * (C - 1)) / 2;
  const comparisons = [];

  for (let i = 0; i < R; i++) {
    for (let j1 = 0; j1 < C; j1++) {
      for (let j2 = j1 + 1; j2 < C; j2++) {
        const n1 = colTotals[j1];
        const n2 = colTotals[j2];
        const x1 = obs[i][j1];
        const x2 = obs[i][j2];
        const p1 = n1 > 0 ? x1 / n1 : 0;
        const p2 = n2 > 0 ? x2 / n2 : 0;
        const diff = p1 - p2;
        const pPool = (n1 + n2) > 0 ? (x1 + x2) / (n1 + n2) : 0;

        let z = null;
        let pRaw = null;
        let pBonf = null;
        if (pPool > 0 && pPool < 1 && n1 > 0 && n2 > 0) {
          const se = Math.sqrt(pPool * (1 - pPool) * (1 / n1 + 1 / n2));
          if (se > 0) {
            z = diff / se;
            pRaw = 2 * (1 - normalCDF(Math.abs(z)));
            pBonf = Math.min(1.0, pRaw * numPairs);
          }
        }

        comparisons.push({
          rowLabel: rowLabels[i],
          pair: `${colLabels[j1]} vs. ${colLabels[j2]}`,
          prop1: p1 * 100,
          prop2: p2 * 100,
          diff: diff * 100,
          z,
          pRaw,
          pBonf
        });
      }
    }
  }

  return comparisons;
}

/* ==========================================================================
   10. NATIVE SVG CLUSTERED BAR CHART
   ========================================================================== */

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function truncateLabel(str, maxLen = 16) {
  const s = String(str ?? "");
  return s.length > maxLen ? s.slice(0, maxLen - 1) + "…" : s;
}

function computeNiceMax(rawMax) {
  if (rawMax <= 0) return 5;
  const exp = Math.floor(Math.log10(rawMax));
  const mag = Math.pow(10, exp);
  const norm = rawMax / mag;
  let nice;
  if (norm <= 1) nice = 1;
  else if (norm <= 2) nice = 2;
  else if (norm <= 5) nice = 5;
  else nice = 10;
  return nice * mag;
}

export function buildClusteredBarSVG(ct, scale = "count", layerText = "") {
  const { R, C, obs, rowPct, rowLabels, colLabels, rowVar, colVar } = ct;
  const palette = [
    "#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed",
    "#0284c7", "#16a34a", "#db2777", "#4f46e5", "#ea580c"
  ];

  const isPct = scale === "rowPct";
  let rawMax = 0;
  for (let i = 0; i < R; i++) {
    for (let j = 0; j < C; j++) {
      const v = isPct ? rowPct[i][j] : obs[i][j];
      if (v > rawMax) rawMax = v;
    }
  }
  const yMax = isPct ? 100 : computeNiceMax(rawMax);
  const numTicks = 5;

  const rotateX = R > 5 || rowLabels.some((l) => String(l).length > 10);
  const width = Math.max(560, Math.min(780, 180 + R * Math.max(46, C * 16)));
  const padL = 56;
  const padR = 148;
  const padT = layerText ? 46 : 34;
  const padB = rotateX ? 74 : 52;
  const height = 300 + (rotateX ? 18 : 0);

  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const groupW = plotW / Math.max(1, R);
  const innerW = groupW * 0.76;
  const barW = Math.max(4, innerW / Math.max(1, C));
  const showBarVals = R * C <= 18 && barW >= 18;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;height:auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;">`;

  // Title
  svg += `<text x="${padL + plotW / 2}" y="18" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">${escapeXml(rowVar)} × ${escapeXml(colVar)}</text>`;
  if (layerText) {
    svg += `<text x="${padL + plotW / 2}" y="33" text-anchor="middle" font-size="11" fill="#475569">${escapeXml(layerText)}</text>`;
  }

  // Horizontal gridlines & Y ticks
  for (let t = 0; t <= numTicks; t++) {
    const val = (yMax / numTicks) * t;
    const y = padT + plotH - (val / yMax) * plotH;
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="${t === 0 ? "#334155" : "#e2e8f0"}" stroke-width="${t === 0 ? 1.2 : 1}"/>`;
    const tickLabel = isPct ? `${Math.round(val)}%` : (Number.isInteger(val) ? String(val) : val.toFixed(1));
    svg += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#475569">${tickLabel}</text>`;
  }

  // Y-axis line
  svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" stroke-width="1.2"/>`;

  // Bars & X labels
  for (let i = 0; i < R; i++) {
    const groupX = padL + i * groupW + (groupW - innerW) / 2;
    for (let j = 0; j < C; j++) {
      const val = isPct ? rowPct[i][j] : obs[i][j];
      const barH = yMax > 0 ? (val / yMax) * plotH : 0;
      const x = groupX + j * barW;
      const y = padT + plotH - barH;
      const color = palette[j % palette.length];
      svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, barW - 1.5).toFixed(1)}" height="${Math.max(0, barH).toFixed(1)}" fill="${color}" rx="1.5"/>`;

      if (showBarVals && val > 0) {
        const valText = isPct ? `${val.toFixed(0)}%` : String(val);
        svg += `<text x="${(x + (barW - 1.5) / 2).toFixed(1)}" y="${(y - 3).toFixed(1)}" text-anchor="middle" font-size="9.5" fill="#334155">${valText}</text>`;
      }
    }

    const labelX = padL + i * groupW + groupW / 2;
    const labelY = padT + plotH + 15;
    const lbl = escapeXml(truncateLabel(rowLabels[i], 14));
    if (rotateX) {
      svg += `<text x="${labelX.toFixed(1)}" y="${labelY}" text-anchor="end" font-size="10.5" fill="#1e293b" transform="rotate(-30 ${labelX.toFixed(1)},${labelY})">${lbl}</text>`;
    } else {
      svg += `<text x="${labelX.toFixed(1)}" y="${labelY}" text-anchor="middle" font-size="10.5" fill="#1e293b">${lbl}</text>`;
    }
  }

  // Axis Titles
  svg += `<text x="${padL + plotW / 2}" y="${height - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">${escapeXml(rowVar)}</text>`;
  svg += `<text x="15" y="${padT + plotH / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b" transform="rotate(-90 15,${padT + plotH / 2})">${isPct ? "% within " + escapeXml(truncateLabel(rowVar, 16)) : "Count"}</text>`;

  // Legend
  const legX = padL + plotW + 14;
  let legY = padT + 10;
  svg += `<text x="${legX}" y="${legY}" font-size="11" font-weight="600" fill="#0f172a">${escapeXml(truncateLabel(colVar, 16))}</text>`;
  const maxLegItems = Math.min(C, 12);
  for (let j = 0; j < maxLegItems; j++) {
    const cy = legY + 14 + j * 18;
    const color = palette[j % palette.length];
    svg += `<rect x="${legX}" y="${cy - 8}" width="10" height="10" rx="2" fill="${color}"/>`;
    svg += `<text x="${legX + 15}" y="${cy + 0.5}" font-size="10.5" fill="#334155">${escapeXml(truncateLabel(colLabels[j], 15))}</text>`;
  }
  if (C > maxLegItems) {
    svg += `<text x="${legX}" y="${legY + 14 + maxLegItems * 18}" font-size="10" fill="#64748b">+${C - maxLegItems} more</text>`;
  }

  svg += `</svg>`;
  return svg;
}
