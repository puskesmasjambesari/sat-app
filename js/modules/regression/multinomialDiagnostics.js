/**
 * js/modules/regression/multinomialDiagnostics.js
 * =============================================================================
 * Diagnostics, Assumption Tests, Predictive Metrics & SVG Charts for
 * Multinomial Logistic Regression (SAT Module Support)
 *
 * Parity Targets:
 *   - IBM SPSS NOMREG (Covariate-Pattern GoF, CELLPROB, Classification)
 *   - STATA mlogitgof / mlogtest (Fagerland-Hosmer, Hausman-McFadden IIA,
 *     SUEST Robust IIA, Wald Combine Categories, Fitstat Brier/Count R2)
 *   - R / Python / SAS (Multi-class OvR ROC AUC, Hand-Till M, Macro-F1, Kappa)
 * =============================================================================
 */

import {
  zeros,
  dot,
  matMul,
  matVecMul,
  solveLinear,
  invertMatrix
} from '../../core/math/linalg.js';

import {
  chiSquarePValue
} from '../../core/math/distributions.js';

import {
  detectAliasedColumns,
  fitMultinomialModel,
  evaluateColumnAtPoint
} from './multinomialCore.js';

// =============================================================================
// 1. COVARIATE-PATTERN GOODNESS-OF-FIT & SUBPOPULATION PROBABILITIES (SPSS)
// =============================================================================

/**
 * Computes SPSS NOMREG Covariate-Pattern Pearson & Deviance Chi-Square GoF,
 * Dispersion Ratios (Deviance/df, Pearson/df), zero-cell counts, and
 * Subpopulation Observed/Predicted Frequencies (CELLPROB).
 */
export function computeCovariatePatternGoF(dataset, design, fit, options = {}) {
  const { includeSubpopTable = false, maxSubpopPatterns = 150 } = options;
  const { nObs, yIdx, weights, J, M, allCategoriesOrdered, factorSpecs, covSpecs, rows } = dataset;
  const { terms } = design;

  // Identify variables actively participating in the final model
  const activeVarSet = new Set();
  for (let t = 0; t < terms.length; t++) {
    for (let v = 0; v < terms[t].vars.length; v++) {
      activeVarSet.add(terms[t].vars[v]);
    }
  }
  const activeFactors = dataset.factors.filter((f) => activeVarSet.has(f));
  const activeCovs = dataset.covariates.filter((c) => activeVarSet.has(c));

  const patternMap = new Map();

  for (let i = 0; i < nObs; i++) {
    const keyParts = [];
    for (let f = 0; f < activeFactors.length; f++) {
      const fn = activeFactors[f];
      keyParts.push(`F:${factorSpecs[fn].rowLevelIdx[i]}`);
    }
    for (let c = 0; c < activeCovs.length; c++) {
      const cn = activeCovs[c];
      // Canonical numeric rounding avoids floating-point key drift
      keyParts.push(`C:${Number(covSpecs[cn].values[i]).toPrecision(12)}`);
    }
    const key = keyParts.length > 0 ? keyParts.join('|') : '__INTERCEPT_ONLY__';

    let entry = patternMap.get(key);
    if (!entry) {
      entry = {
        key,
        firstRowIdx: i,
        totalW: 0,
        obsCounts: new Float64Array(J),
        probs: fit.probs[i] // Identical predicted probabilities for all rows in same pattern
      };
      patternMap.set(key, entry);
    }
    entry.totalW += weights[i];
    entry.obsCounts[yIdx[i]] += weights[i];
  }

  const S = patternMap.size;
  const totalCells = S * J;
  let zeroCells = 0;
  let pearsonChiSq = 0;
  let devianceChiSq = 0;

  const subpopRows = [];
  let patternCounter = 0;
  const truncatedSubpop = S > maxSubpopPatterns;

  for (const entry of patternMap.values()) {
    patternCounter++;
    const mS = entry.totalW;
    const pS = entry.probs;

    let patternLabel = '';
    if (includeSubpopTable && patternCounter <= maxSubpopPatterns) {
      const descParts = [];
      for (let f = 0; f < activeFactors.length; f++) {
        const fn = activeFactors[f];
        const lvIdx = factorSpecs[fn].rowLevelIdx[entry.firstRowIdx];
        descParts.push(`${fn}=${factorSpecs[fn].levelLabels[lvIdx]}`);
      }
      for (let c = 0; c < activeCovs.length; c++) {
        const cn = activeCovs[c];
        const val = rows[entry.firstRowIdx].covariates[cn];
        descParts.push(`${cn}=${Number.isInteger(val) ? val : Number(val.toFixed(3))}`);
      }
      patternLabel = descParts.length > 0 ? descParts.join(', ') : '(All Cases)';
    }

    for (let catPos = 0; catPos < allCategoriesOrdered.length; catPos++) {
      const cat = allCategoriesOrdered[catPos];
      const eqIdx = cat.eqIndex;
      const obs = entry.obsCounts[eqIdx];
      const p = pS[eqIdx];
      const exp = mS * p;

      if (obs === 0) zeroCells++;
      if (exp > 1e-15) {
        const diff = obs - exp;
        pearsonChiSq += (diff * diff) / exp;
        if (obs > 0) {
          devianceChiSq += 2 * obs * Math.log(obs / exp);
        }
      }

      if (includeSubpopTable && patternCounter <= maxSubpopPatterns) {
        const denom = Math.sqrt(Math.max(1e-15, exp * Math.max(1e-15, 1 - p)));
        const pearsonResid = (obs - exp) / denom;
        subpopRows.push({
          subpopId: patternCounter,
          pattern: patternLabel,
          category: cat.label,
          observed: obs,
          expected: exp,
          observedPct: mS > 0 ? (obs / mS) * 100 : 0,
          predictedPct: p * 100,
          pearsonResidual: pearsonResid
        });
      }
    }
  }

  // SPSS NOMREG df = S * (J - 1) - P_active = (S - K) * M
  const df = Math.max(0, S * M - fit.P);
  const pearsonPValue = df > 0 ? chiSquarePValue(pearsonChiSq, df) : null;
  const deviancePValue = df > 0 ? chiSquarePValue(devianceChiSq, df) : null;

  return {
    subpopCount: S,
    totalCells,
    zeroCells,
    zeroCellsPct: totalCells > 0 ? (zeroCells / totalCells) * 100 : 0,
    df,
    pearsonChiSq,
    pearsonPValue,
    devianceChiSq,
    deviancePValue,
    pearsonRatio: df > 0 ? pearsonChiSq / df : null,
    devianceRatio: df > 0 ? devianceChiSq / df : null,
    subpopRows,
    truncatedSubpop,
    shownPatterns: Math.min(S, maxSubpopPatterns)
  };
}

// =============================================================================
// 2. FAGERLAND-HOSMER MULTINOMIAL GOODNESS-OF-FIT TEST (STATA MLOGITGOF)
// =============================================================================

/**
 * Computes the Fagerland, Hosmer & Bofin (2008) Multinomial Goodness-of-Fit test (C_g).
 * Sorts observations by (1 - P(Y = reference)) and partitions into g equal-weight quantiles.
 * Reference: Fagerland, M. W., Hosmer, D. W., & Bofin, A. M. (2008). Statistics in Medicine, 27(21), 4238-4253.
 */
export function computeFagerlandHosmerGoF(dataset, fit, targetGroups = 10) {
  const { nObs, yIdx, weights, sumWeights, M, J } = dataset;
  const gReq = Math.max(3, Math.min(20, Math.floor(Number(targetGroups) || 10)));

  // Score s_i = 1 - p_{i, ref} (where ref has index M)
  const items = new Array(nObs);
  for (let i = 0; i < nObs; i++) {
    items[i] = {
      idx: i,
      score: 1 - fit.probs[i][M],
      w: weights[i]
    };
  }
  items.sort((a, b) => a.score - b.score || a.idx - b.idx);

  // Build quantile bins while keeping exact tied scores together when feasible
  const groups = [];
  const targetBinW = sumWeights / gReq;
  let curGroup = [];
  let curW = 0;
  let cumW = 0;
  let nextCut = targetBinW;

  for (let i = 0; i < nObs; i++) {
    const it = items[i];
    curGroup.push(it.idx);
    curW += it.w;
    cumW += it.w;

    const isLast = i === nObs - 1;
    const nextDifferent = isLast || Math.abs(items[i + 1].score - it.score) > 1e-12;

    if (!isLast && nextDifferent && groups.length < gReq - 1 && cumW >= nextCut - 1e-9) {
      groups.push({ indices: curGroup, totalW: curW });
      curGroup = [];
      curW = 0;
      nextCut = (groups.length + 1) * targetBinW;
    }
  }
  if (curGroup.length > 0) {
    groups.push({ indices: curGroup, totalW: curW });
  }

  // Fallback if heavy ties collapsed too many groups (< 3)
  let effectiveGroups = groups;
  if (effectiveGroups.length < 3 && nObs >= 6) {
    const fallbackG = Math.min(gReq, Math.floor(nObs / 2));
    effectiveGroups = [];
    for (let g = 0; g < fallbackG; g++) {
      const start = Math.floor((g * nObs) / fallbackG);
      const end = Math.floor(((g + 1) * nObs) / fallbackG);
      if (end > start) {
        const idxs = [];
        let tw = 0;
        for (let k = start; k < end; k++) {
          idxs.push(items[k].idx);
          tw += items[k].w;
        }
        effectiveGroups.push({ indices: idxs, totalW: tw });
      }
    }
  }

  const gUsed = effectiveGroups.length;
  const df = (gUsed - 2) * M;
  if (gUsed < 3 || df <= 0) {
    return {
      applicable: false,
      reason: 'Insufficient distinct predicted probability groups for Fagerland-Hosmer test (requires at least 3 groups).',
      chiSq: null,
      df: 0,
      pValue: null,
      groupsRequested: gReq,
      groupsUsed: gUsed
    };
  }

  let chiSq = 0;
  let lowExpectedCells = 0;
  const totalCells = gUsed * J;

  for (let g = 0; g < gUsed; g++) {
    const idxs = effectiveGroups[g].indices;
    const obs = new Float64Array(J);
    const exp = new Float64Array(J);

    for (let k = 0; k < idxs.length; k++) {
      const rowI = idxs[k];
      const wi = weights[rowI];
      obs[yIdx[rowI]] += wi;
      const pi = fit.probs[rowI];
      for (let j = 0; j < J; j++) exp[j] += wi * pi[j];
    }

    for (let j = 0; j < J; j++) {
      if (exp[j] < 5) lowExpectedCells++;
      if (exp[j] > 1e-12) {
        const d = obs[j] - exp[j];
        chiSq += (d * d) / exp[j];
      }
    }
  }

  return {
    applicable: true,
    chiSq,
    df,
    pValue: chiSquarePValue(chiSq, df),
    groupsRequested: gReq,
    groupsUsed: gUsed,
    lowExpectedCells,
    totalCells
  };
}

// =============================================================================
// 3. IIA TESTS: HAUSMAN-MCFADDEN & SUEST-BASED ROBUST IIA (STATA MLOGTEST)
// =============================================================================

/**
 * Computes both Hausman-McFadden (1984) IIA test and Weesie (1999) SUEST-Based
 * Robust IIA test across every omitted outcome category (requires J >= 3).
 */
export function computeIiaTests(dataset, design, fit, vceObj) {
  const { nObs, yIdx, weights, sumWeights, clusters, clusterCount, weightType, J, M, allCategoriesOrdered } = dataset;
  const { X, K, activeColSpecs } = design;

  if (J < 3) {
    return {
      applicable: false,
      reason: 'IIA tests require at least 3 dependent outcome categories.',
      hausmanRows: [],
      suestRows: []
    };
  }

  if (K === 0) {
    return {
      applicable: false,
      reason: 'IIA tests require at least one active model parameter.',
      hausmanRows: [],
      suestRows: []
    };
  }

  const Pu = fit.P;
  const Bu = fit.invFisher;
  const isCluster = vceObj && vceObj.effectiveVce === 'cluster' && clusters && clusterCount >= 2;
  const isPWeight = weightType === 'pweight';

  // Precompute per-observation unrestricted influence vector psiU[i] = Bu * scoreU_i
  // For cluster or pweight: score includes w_i; for unweighted/fweight: unit score u_i (weighted later in meat)
  const psiU = new Array(nObs);
  const scoreBuf = new Array(Pu);

  for (let i = 0; i < nObs; i++) {
    const xi = X[i];
    const pi = fit.probs[i];
    const yi = yIdx[i];
    const mult = (isCluster || isPWeight) ? weights[i] : 1;

    for (let m = 0; m < M; m++) {
      const resid = mult * ((yi === m ? 1 : 0) - pi[m]);
      const off = m * K;
      for (let k = 0; k < K; k++) {
        scoreBuf[off + k] = resid * xi[k];
      }
    }
    psiU[i] = matVecMul(Bu, scoreBuf);
  }

  const hausmanRows = [];
  const suestRows = [];

  // Test omitting each category c in allCategoriesOrdered
  for (let catPos = 0; catPos < allCategoriesOrdered.length; catPos++) {
    const omittedCat = allCategoriesOrdered[catPos];
    const omitEq = omittedCat.eqIndex; // 0..M-1 for non-ref, M for ref

    // Filter observations where yIdx[i] !== omitEq
    const keepIdx = [];
    let subSumW = 0;
    for (let i = 0; i < nObs; i++) {
      if (yIdx[i] !== omitEq) {
        keepIdx.push(i);
        subSumW += weights[i];
      }
    }
    const nSub = keepIdx.length;
    const Mr = M - 1;
    const Jr = J - 1;

    if (nSub < K + 2) {
      hausmanRows.push({
        omitted: omittedCat.label,
        chiSq: null,
        df: 0,
        pValue: null,
        note: 'Insufficient cases remaining'
      });
      suestRows.push({
        omitted: omittedCat.label,
        chiSq: null,
        df: 0,
        pValue: null,
        note: 'Insufficient cases remaining'
      });
      continue;
    }

    // Build equation mapping for restricted model:
    // If omitting non-ref category c: ref stays M, remaining eqs are [0..M-1] \ {c}
    // If omitting ref category M: new ref is eq 0, remaining eqs are [1..M-1]
    const omittingRef = omitEq === M;
    const newRefOrigEq = omittingRef ? 0 : M;
    const keptOrigEqs = [];
    for (let m = 0; m < M; m++) {
      if (m !== omitEq && m !== newRefOrigEq) keptOrigEqs.push(m);
    }

    const origToSubEq = new Map();
    for (let r = 0; r < keptOrigEqs.length; r++) origToSubEq.set(keptOrigEqs[r], r);
    origToSubEq.set(newRefOrigEq, Mr);

    const subYIdx = new Int32Array(nSub);
    const subWeights = new Float64Array(nSub);
    const subNonRefCounts = new Float64Array(Mr);
    let subRefCount = 0;

    for (let s = 0; s < nSub; s++) {
      const origI = keepIdx[s];
      const newEq = origToSubEq.get(yIdx[origI]);
      subYIdx[s] = newEq;
      subWeights[s] = weights[origI];
      if (newEq === Mr) subRefCount += weights[origI];
      else subNonRefCounts[newEq] += weights[origI];
    }

    // Check collinearity on the restricted subset X_sub while keeping identical contrast basis
    const subColSpecsAll = activeColSpecs.map((col, k) => {
      const vals = new Float64Array(nSub);
      for (let s = 0; s < nSub; s++) vals[s] = X[keepIdx[s]][k];
      return { ...col, origColIdx: k, values: vals };
    });

    const { activeIndices: subActiveCols } = detectAliasedColumns(subColSpecsAll, subWeights);
    const Kr = subActiveCols.length;
    const subActiveSpecs = subActiveCols.map((idx) => subColSpecsAll[idx]);

    if (Kr === 0) {
      hausmanRows.push({ omitted: omittedCat.label, chiSq: null, df: 0, pValue: null, note: 'Degenerate design' });
      suestRows.push({ omitted: omittedCat.label, chiSq: null, df: 0, pValue: null, note: 'Degenerate design' });
      continue;
    }

    const Xsub = new Array(nSub);
    for (let s = 0; s < nSub; s++) {
      const row = new Float64Array(Kr);
      for (let k = 0; k < Kr; k++) row[k] = subActiveSpecs[k].values[s];
      Xsub[s] = row;
    }

    const subDataset = {
      yIdx: subYIdx,
      weights: subWeights,
      sumWeights: subSumW,
      M: Mr,
      J: Jr,
      nonRefCategories: Array.from(subNonRefCounts).map((wc) => ({ weightedCount: wc })),
      refCategory: { weightedCount: subRefCount }
    };
    const subDesign = {
      X: Xsub,
      K: Kr,
      activeColSpecs: subActiveSpecs
    };

    // Fit restricted multinomial model
    const subFit = fitMultinomialModel(subDataset, subDesign, { maxIter: 80 });
    const q = Mr * Kr;

    if (subFit.singularHessian || !subFit.beta || subFit.beta.length !== q) {
      hausmanRows.push({ omitted: omittedCat.label, chiSq: null, df: q, pValue: null, note: 'Restricted model singular' });
      suestRows.push({ omitted: omittedCat.label, chiSq: null, df: q, pValue: null, note: 'Restricted model singular' });
      continue;
    }

    // Build transformation matrix L (q x Pu) mapping unrestricted beta -> restricted parameterization
    const L = zeros(q, Pu);
    for (let r = 0; r < Mr; r++) {
      const origEq = keptOrigEqs[r];
      for (let k = 0; k < Kr; k++) {
        const rowIdx = r * Kr + k;
        const origK = subActiveSpecs[k].origColIdx;
        L[rowIdx][origEq * K + origK] = 1;
        if (omittingRef) {
          L[rowIdx][newRefOrigEq * K + origK] = -1;
        }
      }
    }

    const betaU_mapped = matVecMul(L, fit.beta);
    const diffBeta = new Array(q);
    for (let p = 0; p < q; p++) diffBeta[p] = subFit.beta[p] - betaU_mapped[p];

    // --- A. Classic Hausman-McFadden IIA Test ---
    // V_diff = V_R - L * V_U * L^T (using conventional inverse Fisher matrices)
    const LBu = matMul(L, Bu);
    const Vu_mapped = zeros(q, q);
    for (let r = 0; r < q; r++) {
      for (let c = r; c < q; c++) {
        let s = 0;
        for (let t = 0; t < Pu; t++) s += LBu[r][t] * L[c][t];
        Vu_mapped[r][c] = s;
        Vu_mapped[c][r] = s;
      }
    }

    const Vdiff = zeros(q, q);
    for (let r = 0; r < q; r++) {
      for (let c = 0; c < q; c++) {
        Vdiff[r][c] = subFit.invFisher[r][c] - Vu_mapped[r][c];
      }
    }

    const solH = solveLinear(Vdiff, diffBeta);
    if (!solH || solH.some((v) => !Number.isFinite(v))) {
      hausmanRows.push({
        omitted: omittedCat.label,
        chiSq: null,
        df: q,
        pValue: null,
        note: 'V_R - V_U singular'
      });
    } else {
      const hStat = dot(diffBeta, solH);
      if (hStat < 0) {
        // Hausman & McFadden (1984): negative chi2 is evidence that IIA has not been violated
        hausmanRows.push({
          omitted: omittedCat.label,
          chiSq: hStat,
          df: q,
          pValue: null,
          note: 'Negative Chi2 (supports IIA; see SUEST)'
        });
      } else {
        hausmanRows.push({
          omitted: omittedCat.label,
          chiSq: hStat,
          df: q,
          pValue: chiSquarePValue(hStat, q),
          note: subFit.converged ? '' : 'Check convergence'
        });
      }
    }

    // --- B. SUEST-Based Robust IIA Test (Weesie 1999; positive semi-definite guaranteed) ---
    const origToSubRow = new Int32Array(nObs).fill(-1);
    for (let s = 0; s < nSub; s++) origToSubRow[keepIdx[s]] = s;

    const Br = subFit.invFisher;
    const meatSuest = zeros(q, q);
    const scoreSubBuf = new Array(q);

    if (isCluster) {
      const clusterDiffs = new Map();
      for (let i = 0; i < nObs; i++) {
        const ck = clusters[i];
        let dg = clusterDiffs.get(ck);
        if (!dg) {
          dg = new Float64Array(q);
          clusterDiffs.set(ck, dg);
        }

        // Unrestricted contribution (mapped via L)
        const pU = psiU[i];
        for (let r = 0; r < Mr; r++) {
          const origEq = keptOrigEqs[r];
          for (let k = 0; k < Kr; k++) {
            const idx = r * Kr + k;
            const origK = subActiveSpecs[k].origColIdx;
            const valU = omittingRef
              ? (pU[origEq * K + origK] - pU[newRefOrigEq * K + origK])
              : pU[origEq * K + origK];
            dg[idx] -= valU;
          }
        }

        // Restricted contribution (0 if obs was omitted)
        const sIdx = origToSubRow[i];
        if (sIdx >= 0) {
          const xi = Xsub[sIdx];
          const wi = weights[i];
          const pi = subFit.probs[sIdx];
          const yi = subYIdx[sIdx];
          for (let r = 0; r < Mr; r++) {
            const resid = wi * ((yi === r ? 1 : 0) - pi[r]);
            const off = r * Kr;
            for (let k = 0; k < Kr; k++) scoreSubBuf[off + k] = resid * xi[k];
          }
          const psiR = matVecMul(Br, scoreSubBuf);
          for (let idx = 0; idx < q; idx++) dg[idx] += psiR[idx];
        }
      }

      for (const dg of clusterDiffs.values()) {
        for (let r = 0; r < q; r++) {
          const dr = dg[r];
          if (dr === 0) continue;
          const rowM = meatSuest[r];
          for (let c = r; c < q; c++) rowM[c] += dr * dg[c];
        }
      }
      const G = clusterDiffs.size;
      const dof = G > 1 ? G / (G - 1) : 1;
      for (let r = 0; r < q; r++) {
        for (let c = r; c < q; c++) {
          meatSuest[r][c] *= dof;
          meatSuest[c][r] = meatSuest[r][c];
        }
      }
    } else {
      const dVec = new Float64Array(q);
      for (let i = 0; i < nObs; i++) {
        const pU = psiU[i];
        for (let r = 0; r < Mr; r++) {
          const origEq = keptOrigEqs[r];
          for (let k = 0; k < Kr; k++) {
            const idx = r * Kr + k;
            const origK = subActiveSpecs[k].origColIdx;
            const valU = omittingRef
              ? (pU[origEq * K + origK] - pU[newRefOrigEq * K + origK])
              : pU[origEq * K + origK];
            dVec[idx] = -valU;
          }
        }

        const sIdx = origToSubRow[i];
        if (sIdx >= 0) {
          const xi = Xsub[sIdx];
          const mult = isPWeight ? weights[i] : 1;
          const pi = subFit.probs[sIdx];
          const yi = subYIdx[sIdx];
          for (let r = 0; r < Mr; r++) {
            const resid = mult * ((yi === r ? 1 : 0) - pi[r]);
            const off = r * Kr;
            for (let k = 0; k < Kr; k++) scoreSubBuf[off + k] = resid * xi[k];
          }
          const psiR = matVecMul(Br, scoreSubBuf);
          for (let idx = 0; idx < q; idx++) dVec[idx] += psiR[idx];
        }

        const wMult = isPWeight ? 1 : weights[i];
        for (let r = 0; r < q; r++) {
          const dr = wMult * dVec[r];
          if (dr === 0) continue;
          const rowM = meatSuest[r];
          for (let c = r; c < q; c++) rowM[c] += dr * dVec[c];
        }
      }

      const denomN = isPWeight ? nObs : sumWeights;
      const dof = denomN > 1 ? denomN / (denomN - 1) : 1;
      for (let r = 0; r < q; r++) {
        for (let c = r; c < q; c++) {
          meatSuest[r][c] *= dof;
          meatSuest[c][r] = meatSuest[r][c];
        }
      }
    }

    const solS = solveLinear(meatSuest, diffBeta);
    if (!solS || solS.some((v) => !Number.isFinite(v))) {
      suestRows.push({
        omitted: omittedCat.label,
        chiSq: null,
        df: q,
        pValue: null,
        note: 'SUEST covariance singular'
      });
    } else {
      const sStat = Math.max(0, dot(diffBeta, solS));
      suestRows.push({
        omitted: omittedCat.label,
        chiSq: sStat,
        df: q,
        pValue: chiSquarePValue(sStat, q),
        note: subFit.converged ? '' : 'Check convergence'
      });
    }
  }

  return {
    applicable: true,
    hausmanRows,
    suestRows
  };
}

// =============================================================================
// 4. WALD TEST FOR COMBINING OUTCOME CATEGORIES (STATA MLOGTEST, COMBINE)
// =============================================================================

/**
 * Tests H0: beta_{a, slopes} = beta_{b, slopes} for every pair of outcome categories (a, b),
 * using the active VCE (Conventional / Dispersion / HC0 / HC1 / Cluster).
 */
export function computeCombineCategoriesTest(dataset, design, fit, vceObj) {
  const { allCategoriesOrdered, M } = dataset;
  const { activeColSpecs, K } = design;
  const vce = vceObj.vce;

  // Slope column indices (excluding Intercept, matching STATA mlogtest, combine)
  const slopeCols = [];
  for (let k = 0; k < K; k++) {
    if (!activeColSpecs[k].isIntercept) slopeCols.push(k);
  }
  const df = slopeCols.length;
  if (df === 0) {
    return {
      applicable: false,
      reason: 'No slope parameters in model to compare across categories.',
      rows: []
    };
  }

  const rows = [];
  const J = allCategoriesOrdered.length;

  for (let i = 0; i < J; i++) {
    for (let j = i + 1; j < J; j++) {
      const catA = allCategoriesOrdered[i];
      const catB = allCategoriesOrdered[j];
      const eqA = catA.eqIndex;
      const eqB = catB.eqIndex;

      const delta = new Array(df);
      const vDelta = zeros(df, df);

      for (let r = 0; r < df; r++) {
        const kr = slopeCols[r];
        const bA = eqA < M ? fit.beta[eqA * K + kr] : 0;
        const bB = eqB < M ? fit.beta[eqB * K + kr] : 0;
        delta[r] = bA - bB;

        for (let c = r; c < df; c++) {
          const kc = slopeCols[c];
          const vAA = eqA < M ? vce[eqA * K + kr][eqA * K + kc] : 0;
          const vBB = eqB < M ? vce[eqB * K + kr][eqB * K + kc] : 0;
          const vAB = (eqA < M && eqB < M) ? vce[eqA * K + kr][eqB * K + kc] : 0;
          const vBA = (eqA < M && eqB < M) ? vce[eqB * K + kr][eqA * K + kc] : 0;
          const val = vAA + vBB - vAB - vBA;
          vDelta[r][c] = val;
          vDelta[c][r] = val;
        }
      }

      const sol = solveLinear(vDelta, delta);
      let chiSq = null;
      let pValue = null;
      if (sol && sol.every((v) => Number.isFinite(v))) {
        chiSq = Math.max(0, dot(delta, sol));
        pValue = chiSquarePValue(chiSq, df);
      }

      rows.push({
        categoryA: catA.label,
        categoryB: catB.label,
        pair: `${catA.label} vs ${catB.label}`,
        chiSq,
        df,
        pValue
      });
    }
  }

  return {
    applicable: true,
    rows
  };
}

// =============================================================================
// 5. CLASSIFICATION MATRIX, UNWEIGHTED KAPPA, BRIER, LOG-LOSS & MULTI-CLASS ROC
// =============================================================================

/**
 * Exact weighted binary ROC AUC and curve points (handles ties via trapezoidal rule).
 */
function computeBinaryWeightedRoc(scores, isPos, weights, maxPoints = 120) {
  const n = scores.length;
  const order = new Array(n);
  let totalPos = 0;
  let totalNeg = 0;

  for (let i = 0; i < n; i++) {
    order[i] = i;
    if (isPos[i]) totalPos += weights[i];
    else totalNeg += weights[i];
  }

  if (totalPos <= 0 || totalNeg <= 0) {
    return { auc: null, points: [{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }] };
  }

  // Sort descending by predicted score
  order.sort((a, b) => scores[b] - scores[a]);

  const rawPts = [{ fpr: 0, tpr: 0 }];
  let cumPos = 0;
  let cumNeg = 0;
  let auc = 0;
  let prevFpr = 0;
  let prevTpr = 0;

  let i = 0;
  while (i < n) {
    const curScore = scores[order[i]];
    let blockPos = 0;
    let blockNeg = 0;

    while (i < n && Math.abs(scores[order[i]] - curScore) <= 1e-15) {
      const idx = order[i];
      if (isPos[idx]) blockPos += weights[idx];
      else blockNeg += weights[idx];
      i++;
    }

    cumPos += blockPos;
    cumNeg += blockNeg;
    const fpr = cumNeg / totalNeg;
    const tpr = cumPos / totalPos;
    auc += (fpr - prevFpr) * (tpr + prevTpr) * 0.5;
    rawPts.push({ fpr, tpr });
    prevFpr = fpr;
    prevTpr = tpr;
  }

  // Downsample curve points evenly if very large (for lightweight SVG)
  let pts = rawPts;
  if (rawPts.length > maxPoints) {
    pts = [];
    const step = (rawPts.length - 1) / (maxPoints - 1);
    for (let k = 0; k < maxPoints; k++) {
      pts.push(rawPts[Math.min(rawPts.length - 1, Math.round(k * step))]);
    }
    pts[0] = { fpr: 0, tpr: 0 };
    pts[pts.length - 1] = { fpr: 1, tpr: 1 };
  }

  return { auc, points: pts };
}

/**
 * Computes Confusion Matrix (weighted), Per-Class Precision/Recall/F1, Unweighted Cohen's Kappa,
 * Adjusted Count R2, Multi-class Brier Score, Log-Loss, and OvR + Hand-Till M ROC AUC.
 */
export function computeClassificationAndCalibration(dataset, fit, options = {}) {
  const { computeRoc = false } = options;
  const { nObs, yIdx, weights, sumWeights, J, allCategoriesOrdered } = dataset;

  // Map internal eqIndex -> display position (0..J-1 in allCategoriesOrdered)
  const eqToDisplay = new Int32Array(J);
  for (let d = 0; d < J; d++) eqToDisplay[allCategoriesOrdered[d].eqIndex] = d;

  const matrix = zeros(J, J); // matrix[obsDisplay][predDisplay]
  const rowTotals = new Float64Array(J);
  const colTotals = new Float64Array(J);
  let totalCorrect = 0;
  let brierSum = 0;

  for (let i = 0; i < nObs; i++) {
    const wi = weights[i];
    const pi = fit.probs[i];
    const obsEq = yIdx[i];
    const obsDisp = eqToDisplay[obsEq];

    // Argmax predicted category (ties broken by ordered display position)
    let bestDisp = 0;
    let bestP = -1;
    for (let d = 0; d < J; d++) {
      const p = pi[allCategoriesOrdered[d].eqIndex];
      if (p > bestP + 1e-15) {
        bestP = p;
        bestDisp = d;
      }
    }

    matrix[obsDisp][bestDisp] += wi;
    rowTotals[obsDisp] += wi;
    colTotals[bestDisp] += wi;
    if (obsDisp === bestDisp) totalCorrect += wi;

    // Multi-class Brier score: sum_j (y_ij - p_ij)^2
    let rowBrier = 0;
    for (let eq = 0; eq < J; eq++) {
      const diff = (obsEq === eq ? 1 : 0) - pi[eq];
      rowBrier += diff * diff;
    }
    brierSum += wi * rowBrier;
  }

  const overallAccuracy = sumWeights > 0 ? totalCorrect / sumWeights : 0;
  const brierScore = sumWeights > 0 ? brierSum / sumWeights : null;
  const logLoss = sumWeights > 0 ? -fit.logLik / sumWeights : null;

  // Adjusted Count R2 (Long & Freese / STATA fitstat)
  let maxRowCount = 0;
  for (let d = 0; d < J; d++) {
    if (rowTotals[d] > maxRowCount) maxRowCount = rowTotals[d];
  }
  const adjCountR2 = (sumWeights - maxRowCount) > 1e-12
    ? (totalCorrect - maxRowCount) / (sumWeights - maxRowCount)
    : 0;

  // Unweighted Cohen's Kappa + Fleiss-Cohen-Everitt asymptotic SE (nominal outcomes)
  let po = overallAccuracy;
  let pe = 0;
  for (let d = 0; d < J; d++) {
    pe += (rowTotals[d] / sumWeights) * (colTotals[d] / sumWeights);
  }
  const kappa = (1 - pe) > 1e-12 ? (po - pe) / (1 - pe) : 0;

  // Asymptotic SE under H0 (kappa = 0) and general SE (Fleiss et al., 1969)
  let sumDiagTerms = 0;
  let sumOffTerms = 0;
  for (let a = 0; a < J; a++) {
    const pRowA = rowTotals[a] / sumWeights;
    const pColA = colTotals[a] / sumWeights;
    const pAA = matrix[a][a] / sumWeights;
    const termA = (1 - pe) - (pRowA + pColA) * (1 - po);
    sumDiagTerms += pAA * termA * termA;

    for (let b = 0; b < J; b++) {
      if (a === b) continue;
      const pAB = matrix[a][b] / sumWeights;
      const pColA_b = colTotals[a] / sumWeights;
      const pRowB = rowTotals[b] / sumWeights;
      const t = pColA_b + pRowB;
      sumOffTerms += pAB * t * t;
    }
  }
  const denomK = Math.pow(1 - pe, 4);
  let kappaSE = null;
  if (denomK > 1e-15 && sumWeights > 0) {
    const num = sumDiagTerms + Math.pow(1 - po, 2) * sumOffTerms - Math.pow(po * pe - 2 * pe + po, 2);
    kappaSE = Math.sqrt(Math.max(0, num / (denomK * sumWeights)));
  }

  // Per-class Precision, Recall, F1
  const classMetrics = [];
  let sumPrec = 0;
  let sumRec = 0;
  let sumF1 = 0;

  for (let d = 0; d < J; d++) {
    const tp = matrix[d][d];
    const obsN = rowTotals[d];
    const predN = colTotals[d];
    const recall = obsN > 0 ? tp / obsN : 0;
    const precision = predN > 0 ? tp / predN : 0;
    const f1 = (precision + recall) > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    sumPrec += precision;
    sumRec += recall;
    sumF1 += f1;

    classMetrics.push({
      category: allCategoriesOrdered[d].label,
      observedN: obsN,
      predictedN: predN,
      correctN: tp,
      percentCorrect: recall * 100,
      precision,
      recall,
      f1
    });
  }

  // Optional Multi-Class ROC AUC (One-vs-Rest + Hand-Till M)
  let rocResult = null;
  if (computeRoc) {
    const ovrList = [];
    let macroAucSum = 0;
    let weightedAucSum = 0;
    let validOvrCount = 0;

    for (let d = 0; d < J; d++) {
      const eq = allCategoriesOrdered[d].eqIndex;
      const scores = new Float64Array(nObs);
      const isPos = new Uint8Array(nObs);
      for (let i = 0; i < nObs; i++) {
        scores[i] = fit.probs[i][eq];
        isPos[i] = yIdx[i] === eq ? 1 : 0;
      }
      const bin = computeBinaryWeightedRoc(scores, isPos, weights);
      ovrList.push({
        category: allCategoriesOrdered[d].label,
        eqIndex: eq,
        auc: bin.auc,
        points: bin.points,
        prevalence: rowTotals[d] / sumWeights
      });
      if (bin.auc !== null) {
        macroAucSum += bin.auc;
        weightedAucSum += bin.auc * (rowTotals[d] / sumWeights);
        validOvrCount++;
      }
    }

    // Hand-Till (2001) Multi-Class M-Statistic
    let pairSum = 0;
    let pairCount = 0;
    for (let a = 0; a < J; a++) {
      for (let b = a + 1; b < J; b++) {
        const eqA = allCategoriesOrdered[a].eqIndex;
        const eqB = allCategoriesOrdered[b].eqIndex;
        const subIdx = [];
        for (let i = 0; i < nObs; i++) {
          if (yIdx[i] === eqA || yIdx[i] === eqB) subIdx.push(i);
        }
        if (subIdx.length < 2) continue;

        const mLen = subIdx.length;
        const sA = new Float64Array(mLen);
        const sB = new Float64Array(mLen);
        const posA = new Uint8Array(mLen);
        const posB = new Uint8Array(mLen);
        const subW = new Float64Array(mLen);

        for (let k = 0; k < mLen; k++) {
          const origI = subIdx[k];
          sA[k] = fit.probs[origI][eqA];
          sB[k] = fit.probs[origI][eqB];
          posA[k] = yIdx[origI] === eqA ? 1 : 0;
          posB[k] = yIdx[origI] === eqB ? 1 : 0;
          subW[k] = weights[origI];
        }

        const aucAB = computeBinaryWeightedRoc(sA, posA, subW, 10).auc;
        const aucBA = computeBinaryWeightedRoc(sB, posB, subW, 10).auc;
        if (aucAB !== null && aucBA !== null) {
          pairSum += 0.5 * (aucAB + aucBA);
          pairCount++;
        }
      }
    }

    rocResult = {
      ovr: ovrList,
      macroAuc: validOvrCount > 0 ? macroAucSum / validOvrCount : null,
      weightedAuc: validOvrCount > 0 ? weightedAucSum : null,
      handTillM: pairCount > 0 ? pairSum / pairCount : null
    };
  }

  return {
    matrix,
    categories: allCategoriesOrdered.map((c) => c.label),
    rowTotals: Array.from(rowTotals),
    colTotals: Array.from(colTotals),
    overallPctCorrect: overallAccuracy * 100,
    countR2: overallAccuracy,
    adjCountR2,
    kappa,
    kappaSE,
    brierScore,
    logLoss,
    macroPrecision: J > 0 ? sumPrec / J : 0,
    macroRecall: J > 0 ? sumRec / J : 0,
    macroF1: J > 0 ? sumF1 / J : 0,
    classMetrics,
    roc: rocResult
  };
}

// =============================================================================
// 6. APA-STYLE VECTOR SVG PLOT GENERATORS
// =============================================================================

const PALETTE = [
  '#1d4ed8', '#dc2626', '#059669', '#d97706', '#7c3aed',
  '#0891b2', '#be185d', '#4d7c0f', '#9333ea', '#b45309'
];

function escXml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function truncText(str, maxLen = 28) {
  const s = String(str ?? '');
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
}

/**
 * SVG 1: Exp(B) / Relative Risk Ratio Forest Plot (Log Scale with 95% CI).
 */
export function buildOddsRatioForestPlotSVG(paramResult, dataset) {
  const plotRows = paramResult.rows.filter(
    (r) => !r.isIntercept && !r.isAliased &&
           Number.isFinite(r.expB) && r.expB > 0 &&
           Number.isFinite(r.ciLowerExpB) && Number.isFinite(r.ciUpperExpB)
  );

  if (plotRows.length === 0) return null;

  const maxRows = 45;
  const shown = plotRows.slice(0, maxRows);
  const rowH = 24;
  const padTop = 52;
  const padBottom = 46;
  const padLeft = 215;
  const padRight = 108;
  const width = 660;
  const plotW = width - padLeft - padRight;
  const height = Math.max(210, padTop + shown.length * rowH + padBottom);

  // Determine log-axis bounds safely (clamped to avoid extreme separation bars ruining scale)
  let minLog = Math.log(0.5);
  let maxLog = Math.log(2.0);
  for (let i = 0; i < shown.length; i++) {
    const r = shown[i];
    const lo = Math.max(-5, Math.log(Math.max(1e-4, r.ciLowerExpB)));
    const hi = Math.min(5, Math.log(Math.min(1e4, r.ciUpperExpB)));
    const pt = Math.max(-5, Math.min(5, Math.log(r.expB)));
    if (lo < minLog) minLog = lo;
    if (hi > maxLog) maxLog = hi;
    if (pt < minLog) minLog = pt;
    if (pt > maxLog) maxLog = pt;
  }
  const span = Math.max(0.5, maxLog - minLog);
  minLog -= span * 0.08;
  maxLog += span * 0.08;

  const xScale = (logVal) => padLeft + ((logVal - minLog) / (maxLog - minLog)) * plotW;
  const xZero = xScale(0); // Exp(B) = 1

  // Generate clean log-scale ticks
  const candidateTicks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100];
  const ticks = candidateTicks.filter((t) => {
    const lt = Math.log(t);
    return lt >= minLog - 0.05 && lt <= maxLog + 0.05;
  });
  if (!ticks.includes(1)) ticks.push(1);
  ticks.sort((a, b) => a - b);

  // Assign consistent color per non-reference category
  const catColor = new Map();
  dataset.nonRefCategories.forEach((c, idx) => {
    catColor.set(c.label, PALETTE[idx % PALETTE.length]);
  });

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" style="font-family: 'Segoe UI', Arial, sans-serif; background:#ffffff;">`);
  parts.push(`<text x="${width / 2}" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Relative Risk Ratio — Exp(B) Forest Plot (${paramResult.ciLevel}% CI)</text>`);
  parts.push(`<text x="${width / 2}" y="38" text-anchor="middle" font-size="10.5" fill="#475569">Reference Category: ${escXml(dataset.refCategory.label)}${plotRows.length > maxRows ? ` (showing first ${maxRows} of ${plotRows.length} terms)` : ''}</text>`);

  // Gridlines & ticks
  const yStart = padTop - 4;
  const yEnd = padTop + shown.length * rowH;

  for (let i = 0; i < ticks.length; i++) {
    const tv = ticks[i];
    const tx = xScale(Math.log(tv));
    const isRef = tv === 1;
    parts.push(`<line x1="${tx.toFixed(1)}" y1="${yStart}" x2="${tx.toFixed(1)}" y2="${yEnd}" stroke="${isRef ? '#64748b' : '#e2e8f0'}" stroke-width="${isRef ? 1.4 : 1}" ${isRef ? 'stroke-dasharray="4,3"' : ''}/>`);
    parts.push(`<text x="${tx.toFixed(1)}" y="${yEnd + 15}" text-anchor="middle" font-size="10" fill="${isRef ? '#0f172a' : '#475569'}" font-weight="${isRef ? '700' : '400'}">${tv}</text>`);
  }

  // Axis frame
  parts.push(`<line x1="${padLeft}" y1="${yEnd}" x2="${width - padRight}" y2="${yEnd}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<text x="${padLeft + plotW / 2}" y="${height - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">Exp(B) / Odds Ratio (Log Scale)</text>`);
  parts.push(`<text x="${width - padRight + 8}" y="${yStart - 6}" font-size="10" font-weight="700" fill="#334155">Exp(B) [CI]</text>`);

  // Rows
  for (let i = 0; i < shown.length; i++) {
    const r = shown[i];
    const y = padTop + i * rowH + rowH * 0.5;
    const color = catColor.get(r.categoryLabel) || '#1d4ed8';

    if (i % 2 === 1) {
      parts.push(`<rect x="8" y="${(y - rowH / 2).toFixed(1)}" width="${width - 16}" height="${rowH}" fill="#f8fafc"/>`);
    }

    const rowLabel = `${truncText(r.categoryLabel, 11)}: ${truncText(r.parameter, 19)}`;
    parts.push(`<text x="${padLeft - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#1e293b">${escXml(rowLabel)}</text>`);

    const rawLo = Math.log(Math.max(1e-6, r.ciLowerExpB));
    const rawHi = Math.log(Math.min(1e6, r.ciUpperExpB));
    const rawPt = Math.log(Math.max(1e-6, r.expB));

    const xLo = xScale(Math.max(minLog, rawLo));
    const xHi = xScale(Math.min(maxLog, rawHi));
    const xPt = xScale(Math.max(minLog, Math.min(maxLog, rawPt)));

    parts.push(`<line x1="${xLo.toFixed(1)}" y1="${y.toFixed(1)}" x2="${xHi.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${color}" stroke-width="1.8"/>`);
    parts.push(`<line x1="${xLo.toFixed(1)}" y1="${(y - 4).toFixed(1)}" x2="${xLo.toFixed(1)}" y2="${(y + 4).toFixed(1)}" stroke="${color}" stroke-width="1.4"/>`);
    parts.push(`<line x1="${xHi.toFixed(1)}" y1="${(y - 4).toFixed(1)}" x2="${xHi.toFixed(1)}" y2="${(y + 4).toFixed(1)}" stroke="${color}" stroke-width="1.4"/>`);
    parts.push(`<circle cx="${xPt.toFixed(1)}" cy="${y.toFixed(1)}" r="3.6" fill="${color}" stroke="#ffffff" stroke-width="1"/>`);

    const fmtVal = (v) => (v > 999 ? '>999' : v.toFixed(2));
    const txt = `${fmtVal(r.expB)} [${fmtVal(r.ciLowerExpB)}, ${fmtVal(r.ciUpperExpB)}]`;
    parts.push(`<text x="${width - padRight + 8}" y="${(y + 3.5).toFixed(1)}" font-size="9.5" fill="#334155">${escXml(txt)}</text>`);
  }

  parts.push(`</svg>`);
  return parts.join('');
}

/**
 * SVG 2: Predicted Probability Profile Plot across primary active covariate or factor.
 * Holds other covariates at weighted means and other factors at weighted mean contrast vectors.
 */
export function buildPredictedProbPlotSVG(dataset, design, fit, targetPredictor = null) {
  const { sumWeights, M, J, allCategoriesOrdered, factorSpecs, covSpecs } = dataset;
  const { activeColSpecs, K, terms } = design;

  if (terms.length === 0 || K === 0) return null;

  const activeVars = new Set();
  for (let t = 0; t < terms.length; t++) {
    for (let v = 0; v < terms[t].vars.length; v++) activeVars.add(terms[t].vars[v]);
  }
  const activeCovs = dataset.covariates.filter((c) => activeVars.has(c));
  const activeFactors = dataset.factors.filter((f) => activeVars.has(f));

  let chosenVar = targetPredictor && activeVars.has(targetPredictor) ? targetPredictor : null;
  let isCov = false;
  if (chosenVar) {
    isCov = Boolean(covSpecs[chosenVar]);
  } else if (activeCovs.length > 0) {
    chosenVar = activeCovs[0];
    isCov = true;
  } else if (activeFactors.length > 0) {
    chosenVar = activeFactors[0];
    isCov = false;
  } else {
    return null;
  }

  // Baseline point (weighted means for covariates & weighted mean contrast vectors for factors)
  const basePoint = {};
  for (let c = 0; c < dataset.covariates.length; c++) {
    const cn = dataset.covariates[c];
    basePoint[cn] = covSpecs[cn].weightedMean;
  }
  for (let f = 0; f < dataset.factors.length; f++) {
    const fn = dataset.factors[f];
    const fSpec = factorSpecs[fn];
    const nC = fSpec.colLabels.length;
    const meanC = new Array(nC).fill(0);
    for (let lv = 0; lv < fSpec.levels.length; lv++) {
      const prop = fSpec.weightedCounts[lv] / sumWeights;
      for (let c = 0; c < nC; c++) meanC[c] += prop * fSpec.contrastMatrix[lv][c];
    }
    basePoint[fn] = meanC;
  }

  const evalProbsAt = (pt) => {
    const xRow = new Float64Array(K);
    for (let k = 0; k < K; k++) xRow[k] = evaluateColumnAtPoint(activeColSpecs[k], pt, factorSpecs);
    const eta = new Float64Array(J);
    let maxEta = 0;
    for (let m = 0; m < M; m++) {
      let s = 0;
      const off = m * K;
      for (let k = 0; k < K; k++) s += xRow[k] * fit.beta[off + k];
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
  };

  const width = 620;
  const height = 340;
  const padLeft = 58;
  const padRight = 148;
  const padTop = 48;
  const padBottom = 52;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const yScale = (p) => padTop + (1 - p) * plotH;

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" style="font-family: 'Segoe UI', Arial, sans-serif; background:#ffffff;">`);
  parts.push(`<text x="${padLeft + plotW / 2}" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Predicted Probability Profile by ${escXml(chosenVar)}</text>`);
  parts.push(`<text x="${padLeft + plotW / 2}" y="37" text-anchor="middle" font-size="10" fill="#475569">Other predictors held at weighted sample means</text>`);

  // Horizontal gridlines (0.0 to 1.0)
  for (let g = 0; g <= 5; g++) {
    const pv = g * 0.2;
    const y = yScale(pv);
    parts.push(`<line x1="${padLeft}" y1="${y.toFixed(1)}" x2="${padLeft + plotW}" y2="${y.toFixed(1)}" stroke="${g === 0 ? '#334155' : '#e2e8f0'}" stroke-width="${g === 0 ? 1.2 : 1}"/>`);
    parts.push(`<text x="${padLeft - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${pv.toFixed(1)}</text>`);
  }
  parts.push(`<line x1="${padLeft}" y1="${padTop}" x2="${padLeft}" y2="${padTop + plotH}" stroke="#334155" stroke-width="1.2"/>`);
  parts.push(`<text x="16" y="${padTop + plotH / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${padTop + plotH / 2})">Predicted Probability</text>`);

  if (isCov) {
    const vals = covSpecs[chosenVar].values;
    let xMin = Infinity;
    let xMax = -Infinity;
    for (let i = 0; i < vals.length; i++) {
      if (vals[i] < xMin) xMin = vals[i];
      if (vals[i] > xMax) xMax = vals[i];
    }
    if (Math.abs(xMax - xMin) < 1e-12) { xMin -= 1; xMax += 1; }

    const nGrid = 41;
    const gridX = [];
    const series = Array.from({ length: J }, () => []);
    for (let g = 0; g < nGrid; g++) {
      const xv = xMin + (g / (nGrid - 1)) * (xMax - xMin);
      gridX.push(xv);
      const pr = evalProbsAt({ ...basePoint, [chosenVar]: xv });
      for (let d = 0; d < J; d++) series[d].push(pr[allCategoriesOrdered[d].eqIndex]);
    }

    const xScale = (xv) => padLeft + ((xv - xMin) / (xMax - xMin)) * plotW;

    // X ticks
    for (let t = 0; t <= 4; t++) {
      const xv = xMin + (t / 4) * (xMax - xMin);
      const tx = xScale(xv);
      parts.push(`<line x1="${tx.toFixed(1)}" y1="${padTop + plotH}" x2="${tx.toFixed(1)}" y2="${padTop + plotH + 5}" stroke="#334155" stroke-width="1"/>`);
      parts.push(`<text x="${tx.toFixed(1)}" y="${padTop + plotH + 18}" text-anchor="middle" font-size="10" fill="#475569">${Number.isInteger(xv) ? xv : xv.toFixed(2)}</text>`);
    }

    // Curves
    for (let d = 0; d < J; d++) {
      const color = PALETTE[d % PALETTE.length];
      const pts = gridX.map((xv, i) => `${xScale(xv).toFixed(1)},${yScale(series[d][i]).toFixed(1)}`).join(' ');
      parts.push(`<polyline fill="none" stroke="${color}" stroke-width="2.2" points="${pts}"/>`);
    }
  } else {
    // Factor level profile
    const fSpec = factorSpecs[chosenVar];
    const L = fSpec.levels.length;
    const xPos = (lv) => (L === 1 ? padLeft + plotW / 2 : padLeft + ((lv + 0.5) / L) * plotW);

    const series = Array.from({ length: J }, () => []);
    for (let lv = 0; lv < L; lv++) {
      const pr = evalProbsAt({ ...basePoint, [chosenVar]: lv });
      for (let d = 0; d < J; d++) series[d].push(pr[allCategoriesOrdered[d].eqIndex]);

      const tx = xPos(lv);
      parts.push(`<line x1="${tx.toFixed(1)}" y1="${padTop + plotH}" x2="${tx.toFixed(1)}" y2="${padTop + plotH + 5}" stroke="#334155" stroke-width="1"/>`);
      parts.push(`<text x="${tx.toFixed(1)}" y="${padTop + plotH + 18}" text-anchor="middle" font-size="10" fill="#334155">${escXml(truncText(fSpec.levelLabels[lv], 14))}</text>`);
    }

    for (let d = 0; d < J; d++) {
      const color = PALETTE[d % PALETTE.length];
      const pts = series[d].map((pv, lv) => `${xPos(lv).toFixed(1)},${yScale(pv).toFixed(1)}`).join(' ');
      parts.push(`<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/>`);
      for (let lv = 0; lv < L; lv++) {
        parts.push(`<circle cx="${xPos(lv).toFixed(1)}" cy="${yScale(series[d][lv]).toFixed(1)}" r="4" fill="${color}" stroke="#ffffff" stroke-width="1"/>`);
      }
    }
  }

  parts.push(`<text x="${padLeft + plotW / 2}" y="${height - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">${escXml(chosenVar)}</text>`);

  // Legend
  const legX = padLeft + plotW + 14;
  parts.push(`<text x="${legX}" y="${padTop + 6}" font-size="10.5" font-weight="700" fill="#0f172a">${escXml(truncText(dataset.dependent, 18))}</text>`);
  for (let d = 0; d < J; d++) {
    const cat = allCategoriesOrdered[d];
    const color = PALETTE[d % PALETTE.length];
    const ly = padTop + 24 + d * 20;
    parts.push(`<line x1="${legX}" y1="${ly}" x2="${legX + 16}" y2="${ly}" stroke="${color}" stroke-width="2.5"/>`);
    const tag = cat.isReference ? `${truncText(cat.label, 12)} (Ref)` : truncText(cat.label, 16);
    parts.push(`<text x="${legX + 22}" y="${ly + 3.5}" font-size="10" fill="#334155">${escXml(tag)}</text>`);
  }

  parts.push(`</svg>`);
  return parts.join('');
}

/**
 * SVG 3: Multi-Class One-vs-Rest (OvR) ROC Curves with AUC & Hand-Till M Legend.
 */
export function buildMultiClassRocSVG(rocResult, dataset) {
  if (!rocResult || !rocResult.ovr || rocResult.ovr.length === 0) return null;

  const width = 580;
  const height = 380;
  const padLeft = 56;
  const padRight = 185;
  const padTop = 44;
  const padBottom = 50;
  const plotSize = Math.min(width - padLeft - padRight, height - padTop - padBottom);
  const plotW = plotSize;
  const plotH = plotSize;

  const xScale = (v) => padLeft + v * plotW;
  const yScale = (v) => padTop + (1 - v) * plotH;

  const parts = [];
  parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" style="font-family: 'Segoe UI', Arial, sans-serif; background:#ffffff;">`);
  parts.push(`<text x="${width / 2}" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Multi-Class ROC Curves (One-vs-Rest)</text>`);

  // Gridlines
  for (let g = 0; g <= 5; g++) {
    const v = g * 0.2;
    const x = xScale(v);
    const y = yScale(v);
    parts.push(`<line x1="${padLeft}" y1="${y.toFixed(1)}" x2="${padLeft + plotW}" y2="${y.toFixed(1)}" stroke="${g === 0 ? '#334155' : '#e2e8f0'}" stroke-width="${g === 0 ? 1.2 : 1}"/>`);
    parts.push(`<line x1="${x.toFixed(1)}" y1="${padTop}" x2="${x.toFixed(1)}" y2="${padTop + plotH}" stroke="${g === 0 ? '#334155' : '#e2e8f0'}" stroke-width="${g === 0 ? 1.2 : 1}"/>`);
    parts.push(`<text x="${padLeft - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${v.toFixed(1)}</text>`);
    parts.push(`<text x="${x.toFixed(1)}" y="${padTop + plotH + 16}" text-anchor="middle" font-size="10" fill="#475569">${v.toFixed(1)}</text>`);
  }

  // Diagonal reference line
  parts.push(`<line x1="${xScale(0)}" y1="${yScale(0)}" x2="${xScale(1)}" y2="${yScale(1)}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5,4"/>`);

  // ROC Curves
  for (let d = 0; d < rocResult.ovr.length; d++) {
    const item = rocResult.ovr[d];
    const color = PALETTE[d % PALETTE.length];
    const pts = item.points.map((pt) => `${xScale(pt.fpr).toFixed(1)},${yScale(pt.tpr).toFixed(1)}`).join(' ');
    parts.push(`<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/>`);
  }

  // Axes titles
  parts.push(`<text x="${padLeft + plotW / 2}" y="${padTop + plotH + 38}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">1 − Specificity (False Positive Rate)</text>`);
  parts.push(`<text x="16" y="${padTop + plotH / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b" transform="rotate(-90 16 ${padTop + plotH / 2})">Sensitivity (True Positive Rate)</text>`);

  // Legend
  const legX = padLeft + plotW + 18;
  parts.push(`<text x="${legX}" y="${padTop + 8}" font-size="10.5" font-weight="700" fill="#0f172a">Category (OvR AUC)</text>`);
  for (let d = 0; d < rocResult.ovr.length; d++) {
    const item = rocResult.ovr[d];
    const color = PALETTE[d % PALETTE.length];
    const ly = padTop + 26 + d * 20;
    const aucStr = item.auc !== null ? item.auc.toFixed(3) : 'N/A';
    parts.push(`<line x1="${legX}" y1="${ly}" x2="${legX + 14}" y2="${ly}" stroke="${color}" stroke-width="2.4"/>`);
    parts.push(`<text x="${legX + 20}" y="${ly + 3.5}" font-size="10" fill="#334155">${escXml(truncText(item.category, 14))} (${aucStr})</text>`);
  }

  const sumY = padTop + 34 + rocResult.ovr.length * 20;
  parts.push(`<line x1="${legX}" y1="${sumY - 10}" x2="${width - 14}" y2="${sumY - 10}" stroke="#cbd5e1" stroke-width="1"/>`);
  parts.push(`<text x="${legX}" y="${sumY + 4}" font-size="10" font-weight="600" fill="#0f172a">Macro AUC: ${rocResult.macroAuc !== null ? rocResult.macroAuc.toFixed(3) : 'N/A'}</text>`);
  parts.push(`<text x="${legX}" y="${sumY + 20}" font-size="10" font-weight="600" fill="#0f172a">Hand-Till M: ${rocResult.handTillM !== null ? rocResult.handTillM.toFixed(3) : 'N/A'}</text>`);
  parts.push(`<text x="${legX}" y="${sumY + 36}" font-size="9.5" fill="#64748b">Dependent: ${escXml(truncText(dataset.dependent, 16))}</text>`);

  parts.push(`</svg>`);
  return parts.join('');
}
