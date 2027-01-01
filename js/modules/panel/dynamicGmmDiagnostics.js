/**
 * js/modules/panel/dynamicGmmDiagnostics.js
 * Diagnostic Tests, Post-Estimation Multipliers, Marginal Effects & Model Suites
 * for SAT Dynamic Panel Data GMM Module.
 *
 * Parity Targets:
 * - STATA xtabond2 / xtdpd / xtdpdgmm (AR(k), Sargan, Hansen J, Diff-in-Hansen, MMSC)
 * - R plm::pgmm / pdynmc (Long-run Delta Method, MMSC-AIC/BIC/HQIC)
 * - Bond (2002) Nickell-Bias Bounding Check (Pooled OLS vs. Dynamic GMM vs. Within FE)
 * - Dynamic Horizon-h & Conditional Marginal Effects (Interactions, Polynomials, Elasticities)
 */

import {
  zeros,
  transpose,
  dot,
  matMul,
  matVecMul,
  scaleMat
} from "../../core/math/linalg.js";

import {
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue
} from "../../core/math/distributions.js";

import {
  DYNAMIC_GMM_METHODS,
  DYNAMIC_TRANSFORMS,
  DYNAMIC_STEPS,
  DYNAMIC_VCE_MODES,
  pinvSymmetric,
  enforcePsdSymmetric,
  qrColumnRankScreen,
  computeParamInference,
  fitDynamicGmmCore
} from "./dynamicGmmCore.js";

// ============================================================================
// 1. ARELLANO-BOND SERIAL CORRELATION TESTS: AR(1) .. AR(maxOrder)
// ============================================================================

/**
 * Computes Arellano-Bond (1991) / Roodman (2009, eq. 33) serial correlation
 * z-statistics m_k on first-differenced residuals Delta e_it for k = 1..maxOrder.
 * Always operates on FD residuals even under FOD or System GMM estimation.
 *
 * @param {object} fitResult - Output of fitDynamicGmmCore()
 * @param {number} [maxOrder=2] - Maximum lag order (2, 3, or 4)
 * @returns {Array<object>}
 */
export function computeArellanoBondTests(fitResult, maxOrder = 2) {
  const { spec, summary, vcov, residuals, internals } = fitResult;
  const { diffForAbByEntity, stackedByEntity } = residuals;
  const { transformed, Z_byEntity, MInv, S_ZX_t_A } = internals;
  const { entityBlocks } = transformed;

  const K = summary.nParams;
  const J = summary.nInstrumentsFinal;
  const isRobustOrMulti =
    spec.vce === DYNAMIC_VCE_MODES.ROBUST || spec.step !== DYNAMIC_STEPS.ONESTEP;

  // Use asymptotic (un-small-scaled) VCE as in STATA xtabond2
  const scaleBack =
    spec.small && Number.isFinite(summary.smallScaleFactor) && summary.smallScaleFactor > 0
      ? 1.0 / summary.smallScaleFactor
      : 1.0;
  const V_asym = scaleBack === 1.0 ? vcov : scaleMat(vcov, scaleBack);
  const P_mat = matMul(MInv, S_ZX_t_A); // K x J
  const sigma1Sq = fitResult.overidRaw.sigma1Sq;

  // Helper for homoskedastic Cov(u_{i,r}, Delta eps_{i,t}) / sigma^2
  const covStackFd = (rowMeta, tFd) => {
    if (rowMeta.eqType === "diff") {
      if (rowMeta.slot === tFd) return 2.0;
      if (Math.abs(rowMeta.slot - tFd) === 1) return -1.0;
      return 0.0;
    }
    if (rowMeta.eqType === "level") {
      if (rowMeta.slot === tFd) return 1.0;
      if (rowMeta.slot === tFd - 1) return -1.0;
      return 0.0;
    }
    if (rowMeta.eqType === "fod") {
      const covSingle = (s) => (s === tFd ? 1.0 : s === tFd - 1 ? -1.0 : 0.0);
      const curCov = covSingle(rowMeta.baseSlot);
      const fSlots = rowMeta.futureSlots || [];
      let futMean = 0;
      for (let i = 0; i < fSlots.length; i++) futMean += covSingle(fSlots[i]);
      if (fSlots.length > 0) futMean /= fSlots.length;
      return rowMeta.cWeight * (curCov - futMean);
    }
    return 0.0;
  };

  const results = [];
  const capOrder = Math.max(2, Math.min(4, Math.floor(maxOrder)));

  for (let order = 1; order <= capOrder; order++) {
    let num = 0;
    let d0 = 0;
    let nPairs = 0;
    let nGroupsUsed = 0;
    const dX = new Array(K).fill(0);
    const cVec = new Array(J).fill(0);

    for (let i = 0; i < diffForAbByEntity.length; i++) {
      const fd = diffForAbByEntity[i];
      const mFd = fd.slots.length;
      if (mFd <= order) continue;

      const slotToIdx = new Map();
      for (let r = 0; r < mFd; r++) slotToIdx.set(fd.slots[r], r);

      const matchedT = [];
      const wVec = [];
      const eVec = [];
      const xRows = [];

      for (let r = 0; r < mFd; r++) {
        const t = fd.slots[r];
        const lagIdx = slotToIdx.get(t - order);
        if (lagIdx !== undefined) {
          matchedT.push(t);
          wVec.push(fd.residuals[lagIdx]);
          eVec.push(fd.residuals[r]);
          xRows.push(fd.X_fd[r]);
        }
      }

      const mPair = matchedT.length;
      if (mPair === 0) continue;

      nPairs += mPair;
      nGroupsUsed++;

      let wiEi = 0;
      for (let r = 0; r < mPair; r++) {
        const w = wVec[r];
        wiEi += w * eVec[r];
        const xr = xRows[r];
        for (let k = 0; k < K; k++) dX[k] += w * xr[k];
      }
      num += wiEi;

      const Zi = Z_byEntity[i];
      const ui = stackedByEntity[i];

      if (isRobustOrMulti) {
        d0 += wiEi * wiEi;
        // c += (Z_i' u_i) * (w_i' e_i)
        for (let r = 0; r < Zi.length; r++) {
          const mult = ui[r] * wiEi;
          if (mult === 0) continue;
          const zRow = Zi[r];
          for (let j = 0; j < J; j++) cVec[j] += zRow[j] * mult;
        }
      } else {
        // Homoskedastic 1-step exact formula:
        // d0_i = sigma^2 * w_i' G_i^{(k)} w_i
        let wGw = 0;
        for (let a = 0; a < mPair; a++) {
          wGw += 2.0 * wVec[a] * wVec[a];
          for (let b = a + 1; b < mPair; b++) {
            if (Math.abs(matchedT[a] - matchedT[b]) === 1) {
              wGw -= 2.0 * wVec[a] * wVec[b];
            }
          }
        }
        d0 += sigma1Sq * wGw;

        // c_i = sigma^2 * Z_i' H_{i,stack-fd} w_i
        const stackedMeta = entityBlocks[i].stackedRows;
        for (let r = 0; r < Zi.length; r++) {
          let hw = 0;
          for (let c = 0; c < mPair; c++) {
            const cov = covStackFd(stackedMeta[r], matchedT[c]);
            if (cov !== 0) hw += cov * wVec[c];
          }
          if (hw === 0) continue;
          const mult = sigma1Sq * hw;
          const zRow = Zi[r];
          for (let j = 0; j < J; j++) cVec[j] += zRow[j] * mult;
        }
      }
    }

    if (nPairs < 2 || nGroupsUsed < 2) {
      results.push({
        order,
        label: `Arellano-Bond AR(${order})`,
        available: false,
        z: NaN,
        pValue: NaN,
        nPairs,
        nGroupsUsed,
        note: "Insufficient consecutive time periods for this lag order."
      });
      continue;
    }

    // d1 = dX * (M^+ S_ZX' A) * cVec ; d2 = dX * V_asym * dX'
    const Pc = matVecMul(P_mat, cVec); // K x 1
    const d1 = dot(dX, Pc);
    const VdX = matVecMul(V_asym, dX);
    const d2 = dot(dX, VdX);
    const denomSq = d0 - 2.0 * d1 + d2;

    if (!Number.isFinite(denomSq) || denomSq <= 1e-16) {
      results.push({
        order,
        label: `Arellano-Bond AR(${order})`,
        available: false,
        z: NaN,
        pValue: NaN,
        nPairs,
        nGroupsUsed,
        note: "Non-positive variance estimate (check instrument proliferation or collinearity)."
      });
      continue;
    }

    const z = num / Math.sqrt(denomSq);
    const pValue = 2.0 * (1.0 - normalCDF(Math.abs(z)));
    results.push({
      order,
      label: `Arellano-Bond AR(${order})`,
      available: true,
      z,
      pValue,
      nPairs,
      nGroupsUsed,
      note: null
    });
  }

  return results;
}

// ============================================================================
// 2. OVERIDENTIFICATION (SARGAN & HANSEN J) & MMSC (ANDREWS & LU, 2001)
// ============================================================================

/**
 * Computes separate Sargan and Hansen J overidentification tests, plus
 * Andrews & Lu (2001) Moment and Model Selection Criteria (MMSC-AIC, BIC, HQIC).
 */
export function computeOveridAndMmsc(fitResult) {
  const { overidRaw, summary } = fitResult;
  const df = overidRaw.df;
  const nGroups = summary.nGroups;

  const sarganStat = df > 0 ? overidRaw.sarganStat : NaN;
  const sarganP = df > 0 && Number.isFinite(sarganStat) ? chiSquarePValue(sarganStat, df) : NaN;

  const hansenStat = df > 0 ? overidRaw.hansenStat : NaN;
  const hansenP = df > 0 && Number.isFinite(hansenStat) ? chiSquarePValue(hansenStat, df) : NaN;

  // Andrews & Lu (2001) MMSC using Hansen J, overid df, and N = nGroups (STATA xtdpdgmm / R pdynmc)
  let mmscAic = NaN;
  let mmscBic = NaN;
  let mmscHqic = NaN;
  if (df > 0 && Number.isFinite(hansenStat) && nGroups >= 2) {
    mmscAic = hansenStat - 2.0 * df;
    mmscBic = hansenStat - df * Math.log(nGroups);
    if (nGroups >= 3) {
      const logLogN = Math.log(Math.log(nGroups));
      if (Number.isFinite(logLogN)) {
        mmscHqic = hansenStat - 2.1 * df * logLogN;
      }
    }
  }

  const warnings = [];
  if (df === 0) {
    warnings.push("Model is exactly identified (df = 0); overidentification tests are not applicable.");
  }
  if (summary.nInstrumentsRank > summary.nGroups) {
    warnings.push(
      `Instrument count (${summary.nInstrumentsRank}) exceeds the number of groups (${summary.nGroups}); Hansen J-test may be weakened by instrument proliferation.`
    );
  }
  if (Number.isFinite(hansenP) && hansenP >= 0.995 && df > 0) {
    warnings.push(
      "Hansen J p-value is near 1.000, a typical finite-sample symptom of instrument proliferation."
    );
  }

  return {
    df,
    sargan: {
      statistic: sarganStat,
      df,
      pValue: sarganP,
      applicable: df > 0 && Number.isFinite(sarganStat)
    },
    hansen: {
      statistic: hansenStat,
      df,
      pValue: hansenP,
      applicable: df > 0 && Number.isFinite(hansenStat)
    },
    mmsc: {
      aic: mmscAic,
      bic: mmscBic,
      hqic: mmscHqic,
      nBasis: nGroups,
      qHqic: 2.1,
      applicable: df > 0 && Number.isFinite(hansenStat) && nGroups >= 2
    },
    warnings
  };
}

// ============================================================================
// 3. DIFFERENCE-IN-HANSEN (C-STATISTIC) EXOGENEITY TESTS
// ============================================================================

/**
 * Helper to slice rows/cols from a symmetric matrix or vector/rectangular matrix.
 */
function sliceSubSymmetric(M, indices) {
  const m = indices.length;
  const out = zeros(m, m);
  for (let i = 0; i < m; i++) {
    const ri = indices[i];
    for (let j = i; j < m; j++) {
      const val = M[ri][indices[j]];
      out[i][j] = val;
      out[j][i] = val;
    }
  }
  return out;
}

function sliceSubRows(M, indices) {
  return indices.map((r) => M[r].slice());
}

/**
 * Computes Difference-in-Hansen (C-statistic) tests following Roodman (2009) `xtabond2`:
 * Evaluates J_excl on the submatrix W_sub of the full-model optimal weighting matrix,
 * guaranteeing C = J_full - J_excl >= 0 by Schur complement.
 */
export function computeDiffInHansenTests(fitResult) {
  const { spec, summary, overidRaw, internals, step1 } = fitResult;
  const { instSys, S_ZX, S_Zy, Z_byEntity } = internals;
  const K = summary.nParams;
  const J = summary.nInstrumentsFinal;
  const dfFull = overidRaw.df;
  const hansenFull = overidRaw.hansenStat;

  if (dfFull <= 0 || !Number.isFinite(hansenFull)) {
    return {
      available: false,
      reason: "Model is exactly identified (df = 0); Difference-in-Hansen tests require overidentification.",
      tests: []
    };
  }

  if (spec.usePca) {
    return {
      available: false,
      reason: "Difference-in-Hansen subset decomposition is unavailable when PCA instrument reduction is active.",
      tests: []
    };
  }

  // Build reference optimal weighting denominator W_ref matching hansenFull
  let W_ref = internals.W;
  if (spec.step === DYNAMIC_STEPS.ONESTEP) {
    W_ref = zeros(J, J);
    const e1All = step1.residuals.stackedByEntity;
    for (let i = 0; i < Z_byEntity.length; i++) {
      const Zi = Z_byEntity[i];
      const ei = e1All[i];
      const ziE = new Float64Array(J);
      for (let r = 0; r < Zi.length; r++) {
        const er = ei[r];
        if (er === 0) continue;
        const row = Zi[r];
        for (let j = 0; j < J; j++) ziE[j] += row[j] * er;
      }
      for (let a = 0; a < J; a++) {
        const va = ziE[a];
        if (va === 0) continue;
        for (let b = a; b < J; b++) W_ref[a][b] += va * ziE[b];
      }
    }
    for (let a = 0; a < J; a++) {
      for (let b = 0; b < a; b++) W_ref[a][b] = W_ref[b][a];
    }
  }

  // Precompute Z'Z once for exact instrument subset rank
  const ZtZ = zeros(J, J);
  for (const Zi of Z_byEntity) {
    for (let r = 0; r < Zi.length; r++) {
      const row = Zi[r];
      for (let a = 0; a < J; a++) {
        const va = row[a];
        if (va === 0) continue;
        for (let b = a; b < J; b++) ZtZ[a][b] += va * row[b];
      }
    }
  }
  for (let a = 0; a < J; a++) {
    for (let b = 0; b < a; b++) ZtZ[a][b] = ZtZ[b][a];
  }

  // Assemble candidate instrument groups to test
  const groupDefs = [];
  const collectByCat = (cat) => {
    const cols = [];
    for (const g of instSys.groups) {
      if (g.category === cat) cols.push(...g.colIndices);
    }
    return cols;
  };

  const gmmLevelCols = collectByCat("gmm_level");
  if (gmmLevelCols.length > 0) {
    groupDefs.push({
      id: "cat_gmm_level",
      label: "GMM Instruments for Levels (System Eq.)",
      colIndices: gmmLevelCols
    });
  }

  const gmmDiffCols = collectByCat("gmm_diff");
  if (gmmDiffCols.length > 0) {
    groupDefs.push({
      id: "cat_gmm_diff",
      label: "GMM Instruments for Transformed Eq.",
      colIndices: gmmDiffCols
    });
  }

  const ivExogCols = collectByCat("iv_exog");
  if (ivExogCols.length > 0) {
    groupDefs.push({
      id: "cat_iv_exog",
      label: "IV-Style Exogenous Regressors",
      colIndices: ivExogCols
    });
  }

  const ivTimeCols = collectByCat("iv_time");
  if (ivTimeCols.length > 0) {
    groupDefs.push({
      id: "cat_iv_time",
      label: "IV-Style Time Dummies",
      colIndices: ivTimeCols
    });
  }

  const ivExclCols = collectByCat("iv_excluded");
  if (ivExclCols.length > 0) {
    groupDefs.push({
      id: "cat_iv_excluded",
      label: "Excluded External IV Instruments",
      colIndices: ivExclCols
    });
  }

  // Also test individual GMM sub-groups when multiple GMM variable groups exist
  const gmmSubGroups = instSys.groups.filter((g) => g.isGmm);
  if (gmmSubGroups.length > 1) {
    for (const g of gmmSubGroups) {
      // Avoid duplicating if single group equals entire category
      if (
        (g.category === "gmm_level" && g.colIndices.length === gmmLevelCols.length) ||
        (g.category === "gmm_diff" && g.colIndices.length === gmmDiffCols.length)
      ) {
        continue;
      }
      const cleanName = g.id
        .replace(/^gmm_diff_ext_/, "GMM Diff (External): ")
        .replace(/^gmm_level_ext_/, "GMM Level (External): ")
        .replace(/^gmm_diff_/, "GMM Diff: ")
        .replace(/^gmm_level_/, "GMM Level: ");
      groupDefs.push({
        id: g.id,
        label: cleanName,
        colIndices: g.colIndices
      });
    }
  }

  const tests = [];
  for (const grp of groupDefs) {
    const exclSet = new Set(grp.colIndices);
    const keepCols = [];
    for (let j = 0; j < J; j++) {
      if (!exclSet.has(j)) keepCols.push(j);
    }

    if (keepCols.length < K) {
      tests.push({
        id: grp.id,
        label: grp.label,
        nColsTested: grp.colIndices.length,
        available: false,
        note: "Excluding this group leaves the model underidentified."
      });
      continue;
    }

    const ZtZ_sub = sliceSubSymmetric(ZtZ, keepCols);
    const { rank: rankSub } = pinvSymmetric(ZtZ_sub, 1e-11, true);
    const dfExcl = rankSub - K;
    const dfDiff = dfFull - dfExcl;

    if (rankSub < K || dfExcl < 0 || dfDiff <= 0) {
      tests.push({
        id: grp.id,
        label: grp.label,
        nColsTested: grp.colIndices.length,
        available: false,
        note: "Insufficient degrees of freedom after excluding this subset."
      });
      continue;
    }

    const S_ZX_sub = sliceSubRows(S_ZX, keepCols);
    const S_Zy_sub = keepCols.map((idx) => S_Zy[idx]);
    const W_sub = sliceSubSymmetric(W_ref, keepCols);
    const { inv: A_sub } = pinvSymmetric(W_sub, 1e-11, true);

    const S_ZX_sub_t = transpose(S_ZX_sub);
    const S_ZX_sub_t_A = matMul(S_ZX_sub_t, A_sub);
    const M_sub = matMul(S_ZX_sub_t_A, S_ZX_sub);
    const { inv: M_sub_inv, rank: rankMSub } = pinvSymmetric(M_sub, 1e-11, true);

    if (rankMSub < K) {
      tests.push({
        id: grp.id,
        label: grp.label,
        nColsTested: grp.colIndices.length,
        available: false,
        note: "Regressor matrix loses full rank without this instrument subset."
      });
      continue;
    }

    const beta_sub = matVecMul(M_sub_inv, matVecMul(S_ZX_sub_t_A, S_Zy_sub));
    const S_ZX_beta = matVecMul(S_ZX_sub, beta_sub);
    const g_sub = S_Zy_sub.map((v, idx) => v - S_ZX_beta[idx]);
    const jExcl = Math.max(0, dot(g_sub, matVecMul(A_sub, g_sub)));

    const cStat = Math.max(0, hansenFull - jExcl);
    const exclP = dfExcl > 0 ? chiSquarePValue(jExcl, dfExcl) : NaN;
    const cP = chiSquarePValue(cStat, dfDiff);

    tests.push({
      id: grp.id,
      label: grp.label,
      nColsTested: grp.colIndices.length,
      available: true,
      jExcl,
      dfExcl,
      exclP,
      cStat,
      dfDiff,
      cP,
      note: null
    });
  }

  return {
    available: tests.length > 0,
    reason: tests.length === 0 ? "No testable instrument subsets available." : null,
    tests
  };
}

// ============================================================================
// 4. DYNAMIC STABILITY CHECK (COMPANION MATRIX EIGENVALUES FOR AR(1..3))
// ============================================================================

/**
 * Computes all real/complex characteristic roots of the AR(p) polynomial:
 * lambda^p - alpha_1 * lambda^(p-1) - ... - alpha_p = 0
 * using exact closed forms for p = 1, 2 and Durand-Kerner complex iteration for p = 3.
 */
export function computeDynamicStability(fitResult) {
  const { terms, beta } = fitResult;
  const alphas = [];
  terms.forEach((t, idx) => {
    if (t.kind === "lag_y") {
      alphas.push({ order: t.lagOrder, value: beta[idx] });
    }
  });
  alphas.sort((a, b) => a.order - b.order);

  const p = alphas.length;
  const a = alphas.map((o) => o.value);
  const sumAlpha = a.reduce((acc, v) => acc + v, 0);
  const roots = [];

  if (p === 1) {
    roots.push({ re: a[0], im: 0, modulus: Math.abs(a[0]) });
  } else if (p === 2) {
    const disc = a[0] * a[0] + 4.0 * a[1];
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      const r1 = 0.5 * (a[0] + sq);
      const r2 = 0.5 * (a[0] - sq);
      roots.push({ re: r1, im: 0, modulus: Math.abs(r1) });
      roots.push({ re: r2, im: 0, modulus: Math.abs(r2) });
    } else {
      const re = 0.5 * a[0];
      const im = 0.5 * Math.sqrt(-disc);
      const mod = Math.hypot(re, im);
      roots.push({ re, im, modulus: mod });
      roots.push({ re, im: -im, modulus: mod });
    }
  } else if (p >= 3) {
    // Monic polynomial coefficients: z^p + c[1] z^(p-1) + ... + c[p] = 0
    const poly = [1.0, ...a.map((v) => -v)];
    const evalPoly = (re, im) => {
      let pr = poly[0];
      let pi = 0;
      for (let i = 1; i <= p; i++) {
        const nr = pr * re - pi * im + poly[i];
        const ni = pr * im + pi * re;
        pr = nr;
        pi = ni;
      }
      return [pr, pi];
    };

    // Initial complex estimates on a skewed circle
    const cur = [];
    for (let k = 0; k < p; k++) {
      const angle = (2 * Math.PI * k) / p + 0.37;
      cur.push([0.9 * Math.cos(angle), 0.9 * Math.sin(angle)]);
    }

    for (let iter = 0; iter < 80; iter++) {
      let maxStep = 0;
      for (let i = 0; i < p; i++) {
        const [pr, pi] = evalPoly(cur[i][0], cur[i][1]);
        let dr = 1;
        let di = 0;
        for (let j = 0; j < p; j++) {
          if (i === j) continue;
          const xr = cur[i][0] - cur[j][0];
          const xi = cur[i][1] - cur[j][1];
          const nr = dr * xr - di * xi;
          const ni = dr * xi + di * xr;
          dr = nr;
          di = ni;
        }
        const denom = dr * dr + di * di;
        if (denom > 1e-24) {
          const qr = (pr * dr + pi * di) / denom;
          const qi = (pi * dr - pr * di) / denom;
          cur[i][0] -= qr;
          cur[i][1] -= qi;
          maxStep = Math.max(maxStep, Math.hypot(qr, qi));
        }
      }
      if (maxStep < 1e-13) break;
    }

    for (const [re, im] of cur) {
      const cleanIm = Math.abs(im) < 1e-9 ? 0 : im;
      roots.push({ re, im: cleanIm, modulus: Math.hypot(re, cleanIm) });
    }
  }

  roots.sort((x, y) => y.modulus - x.modulus);
  const maxModulus = roots.length > 0 ? roots[0].modulus : NaN;

  return {
    arOrder: p,
    alphas: a,
    sumAlpha,
    roots,
    maxModulus,
    isStable: Number.isFinite(maxModulus) && maxModulus < 1.0
  };
}

// ============================================================================
// 5. LONG-RUN MULTIPLIERS, SPEED OF ADJUSTMENT & HALF-LIFE (DELTA METHOD)
// ============================================================================

/**
 * Helper to compute inference for a linear/nonlinear scalar function given estimate and gradient.
 */
function inferScalarDelta(estimate, grad, vcov, options = {}) {
  const { small = false, dfDenom = null, ciLevel = 95 } = options;
  const v = dot(grad, matVecMul(vcov, grad));
  const se = Number.isFinite(v) && v >= 0 ? Math.sqrt(v) : NaN;
  const useT = small && Number.isFinite(dfDenom) && dfDenom > 0;
  const alpha = 1 - ciLevel / 100;
  const crit = useT
    ? studentTQuantile(1 - alpha / 2, dfDenom)
    : normalQuantile(1 - alpha / 2);
  const stat = Number.isFinite(se) && se > 0 ? estimate / se : NaN;
  const pValue = Number.isFinite(stat)
    ? useT
      ? studentTPValueTwoTailed(stat, dfDenom)
      : 2.0 * (1.0 - normalCDF(Math.abs(stat)))
    : NaN;

  return {
    estimate,
    se,
    stat,
    statType: useT ? "t" : "z",
    pValue,
    ciLow: Number.isFinite(se) ? estimate - crit * se : NaN,
    ciHigh: Number.isFinite(se) ? estimate + crit * se : NaN
  };
}

/**
 * Computes Speed of Adjustment (1 - sum(alpha)), Half-Life, and
 * Long-Run Multipliers (Delta Method), automatically combining distributed lags
 * of the same continuous regressor X (e.g., X + L1.X).
 */
export function computeLongRunMultipliers(fitResult) {
  const { terms, beta, vcov, spec, summary } = fitResult;
  const K = terms.length;
  const inferOpts = {
    small: spec.small,
    dfDenom: summary.dfDenom,
    ciLevel: spec.ciLevel
  };

  const lagYIdx = [];
  terms.forEach((t, idx) => {
    if (t.kind === "lag_y") lagYIdx.push(idx);
  });

  const sumAlpha = lagYIdx.reduce((acc, idx) => acc + beta[idx], 0);
  const speedOfAdj = 1.0 - sumAlpha;

  // Delta Method for Persistence (sum_alpha) and Speed of Adjustment (1 - sum_alpha)
  const gSum = new Array(K).fill(0);
  const gSoa = new Array(K).fill(0);
  lagYIdx.forEach((idx) => {
    gSum[idx] = 1.0;
    gSoa[idx] = -1.0;
  });

  const persistenceInf = inferScalarDelta(sumAlpha, gSum, vcov, inferOpts);
  const soaInf = inferScalarDelta(speedOfAdj, gSoa, vcov, inferOpts);

  // Half-life = ln(0.5) / ln(sumAlpha) valid only when 0 < sumAlpha < 1
  let halfLife = null;
  if (sumAlpha > 1e-6 && sumAlpha < 1.0 - 1e-6) {
    const lnA = Math.log(sumAlpha);
    const hlVal = Math.log(0.5) / lnA;
    const deriv = -Math.log(0.5) / (sumAlpha * lnA * lnA);
    const gHl = new Array(K).fill(0);
    lagYIdx.forEach((idx) => (gHl[idx] = deriv));
    halfLife = {
      applicable: true,
      ...inferScalarDelta(hlVal, gHl, vcov, inferOpts)
    };
  } else {
    halfLife = {
      applicable: false,
      estimate: NaN,
      se: NaN,
      note:
        sumAlpha <= 0
          ? "Half-life requires positive persistence (0 < sum(alpha) < 1)."
          : "Half-life undefined for non-stationary persistence (sum(alpha) >= 1)."
    };
  }

  const isNonStationary = speedOfAdj <= 1e-8;

  // Group non-lag-Y, non-time-dummy, non-constant terms
  const groups = [];
  const xBaseGroupMap = new Map();

  terms.forEach((t, idx) => {
    if (t.kind === "lag_y" || t.isTimeDummy || t.isConstant) return;

    if (t.kind === "x" || t.kind === "x_lag") {
      if (!xBaseGroupMap.has(t.baseVar)) {
        const entry = {
          key: t.baseVar,
          label: t.baseVar,
          kind: "x_group",
          indices: [],
          lagLabels: []
        };
        xBaseGroupMap.set(t.baseVar, entry);
        groups.push(entry);
      }
      const entry = xBaseGroupMap.get(t.baseVar);
      entry.indices.push(idx);
      entry.lagLabels.push(t.label);
    } else {
      groups.push({
        key: t.key,
        label: t.label,
        kind: t.kind,
        indices: [idx],
        lagLabels: [t.label]
      });
    }
  });

  const multipliers = groups.map((grp) => {
    const shortRunSum = grp.indices.reduce((acc, idx) => acc + beta[idx], 0);
    const gSr = new Array(K).fill(0);
    grp.indices.forEach((idx) => (gSr[idx] = 1.0));
    const srInf = inferScalarDelta(shortRunSum, gSr, vcov, inferOpts);

    if (isNonStationary) {
      return {
        key: grp.key,
        label:
          grp.lagLabels.length > 1
            ? `${grp.label} (${grp.lagLabels.join(" + ")})`
            : grp.label,
        shortRun: srInf,
        longRun: {
          estimate: NaN,
          se: NaN,
          stat: NaN,
          statType: srInf.statType,
          pValue: NaN,
          ciLow: NaN,
          ciHigh: NaN
        },
        valid: false
      };
    }

    const lrVal = shortRunSum / speedOfAdj;
    const gLr = new Array(K).fill(0);
    grp.indices.forEach((idx) => (gLr[idx] = 1.0 / speedOfAdj));
    lagYIdx.forEach((idx) => (gLr[idx] = shortRunSum / (speedOfAdj * speedOfAdj)));

    const lrInf = inferScalarDelta(lrVal, gLr, vcov, inferOpts);

    return {
      key: grp.key,
      label:
        grp.lagLabels.length > 1
          ? `${grp.label} (${grp.lagLabels.join(" + ")})`
          : grp.label,
      shortRun: srInf,
      longRun: lrInf,
      valid: true
    };
  });

  return {
    sumAlpha,
    speedOfAdj,
    isNonStationary,
    persistence: persistenceInf,
    adjustment: soaInf,
    halfLife,
    multipliers
  };
}

// ============================================================================
// 6. DYNAMIC MARGINAL EFFECTS, CONDITIONAL EFFECTS, TURNING POINTS & ELASTICITIES
// ============================================================================

/**
 * Computes:
 * 1) Dynamic Horizon-h & Cumulative Marginal Effects (h = 0..maxHorizon) via exact recursive Delta Method
 * 2) Conditional Marginal Effects (SR & LR AME/MEM & moderator levels) for interactions & polynomials
 * 3) Turning Points / Inflection Points for quadratic models
 * 4) Short-Run & Long-Run Elasticities (ey/ex) and Semi-Elasticities (ey/dx) at sample means
 */
export function computeDynamicMarginalEffects(fitResult, panelData, options = {}) {
  const { maxHorizon = 8 } = options;
  const { terms, beta, vcov, spec, summary } = fitResult;
  const K = terms.length;
  const inferOpts = {
    small: spec.small,
    dfDenom: summary.dfDenom,
    ciLevel: spec.ciLevel
  };

  // Identify AR(p) lag_y indices sorted by lagOrder
  const lagYTerms = [];
  terms.forEach((t, idx) => {
    if (t.kind === "lag_y") lagYTerms.push({ order: t.lagOrder, idx });
  });
  lagYTerms.sort((a, b) => a.order - b.order);

  const p = lagYTerms.length;
  const sumAlpha = lagYTerms.reduce((acc, o) => acc + beta[o.idx], 0);
  const speedOfAdj = 1.0 - sumAlpha;
  const isStationarySoa = speedOfAdj > 1e-8;

  // --- A. Dynamic Horizon-h & Cumulative Marginal Effects ---
  // Group pure continuous regressors (including distributed lags)
  const xVarsMap = new Map();
  terms.forEach((t, idx) => {
    if (t.kind === "x" || t.kind === "x_lag") {
      if (!xVarsMap.has(t.baseVar)) xVarsMap.set(t.baseVar, []);
      xVarsMap.get(t.baseVar).push({ lagOrder: t.lagOrder, idx });
    }
  });

  const horizonPaths = [];
  const H = Math.max(1, Math.min(16, Math.floor(maxHorizon)));

  for (const [varName, lagEntries] of xVarsMap.entries()) {
    const betaByLag = new Map();
    lagEntries.forEach((e) => betaByLag.set(e.lagOrder, e.idx));

    const psi = new Array(H + 1).fill(0);
    const gradPsi = Array.from({ length: H + 1 }, () => new Array(K).fill(0));
    const cum = new Array(H + 1).fill(0);
    const gradCum = Array.from({ length: H + 1 }, () => new Array(K).fill(0));

    for (let h = 0; h <= H; h++) {
      let val = 0;
      const g = new Array(K).fill(0);

      if (betaByLag.has(h)) {
        const bIdx = betaByLag.get(h);
        val += beta[bIdx];
        g[bIdx] += 1.0;
      }

      for (let r = 0; r < p; r++) {
        const lagOrd = lagYTerms[r].order;
        const aIdx = lagYTerms[r].idx;
        if (h >= lagOrd) {
          const prevVal = psi[h - lagOrd];
          val += beta[aIdx] * prevVal;
          g[aIdx] += prevVal;
          const prevG = gradPsi[h - lagOrd];
          for (let k = 0; k < K; k++) {
            g[k] += beta[aIdx] * prevG[k];
          }
        }
      }

      psi[h] = val;
      gradPsi[h] = g;

      cum[h] = (h > 0 ? cum[h - 1] : 0) + val;
      for (let k = 0; k < K; k++) {
        gradCum[h][k] = (h > 0 ? gradCum[h - 1][k] : 0) + g[k];
      }
    }

    const steps = [];
    for (let h = 0; h <= H; h++) {
      steps.push({
        horizon: h,
        impulse: inferScalarDelta(psi[h], gradPsi[h], vcov, inferOpts),
        cumulative: inferScalarDelta(cum[h], gradCum[h], vcov, inferOpts)
      });
    }

    const srSum = lagEntries.reduce((acc, e) => acc + beta[e.idx], 0);
    const lrAsymptote = isStationarySoa ? srSum / speedOfAdj : NaN;

    horizonPaths.push({
      varName,
      steps,
      longRunAsymptote: lrAsymptote
    });
  }

  // --- B. Conditional Marginal Effects (Interactions & Polynomials) & Turning Points ---
  const conditionalEffects = [];
  const turningPoints = [];

  // Collect all level rows in estimation sample for AME/MEM and min/max checks
  const sampleRows = [];
  for (const blk of fitResult.internals.transformed.entityBlocks) {
    for (const lr of blk.allLevelRows) {
      sampleRows.push({ entity: blk.entity, slot: lr.slot });
    }
  }

  const getSampleStats = (varName) => {
    const vals = [];
    for (const sr of sampleRows) {
      const v = panelData.getVarNumericAt(sr.entity, varName, sr.slot);
      if (Number.isFinite(v)) vals.push(v);
    }
    if (vals.length === 0) return { mean: NaN, sd: NaN, min: NaN, max: NaN, n: 0 };
    const n = vals.length;
    const mean = vals.reduce((a, b) => a + b, 0) / n;
    const variance =
      n > 1 ? vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (n - 1) : 0;
    let min = Infinity;
    let max = -Infinity;
    for (const v of vals) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
    return { mean, sd: Math.sqrt(Math.max(0, variance)), min, max, n };
  };

  // Identify continuous variables involved in polynomials or interactions
  const polyTerms = terms
    .map((t, idx) => ({ t, idx }))
    .filter((o) => o.t.kind === "polynomial");
  const interTerms = terms
    .map((t, idx) => ({ t, idx }))
    .filter((o) => o.t.kind === "interaction");

  const focalVars = new Set();
  polyTerms.forEach((o) => focalVars.add(o.t.polyBaseVar));
  interTerms.forEach((o) => {
    const [v1, v2] = o.t.interactVars;
    if (!panelData.factorInfoMap.has(v1)) focalVars.add(v1);
    if (!panelData.factorInfoMap.has(v2)) focalVars.add(v2);
  });

  // Helper: evaluate SR and LR marginal effect given weight vector wSr on beta
  const evalConditionalPair = (focalVar, conditionLabel, wSr) => {
    const srVal = dot(wSr, beta);
    const srInf = inferScalarDelta(srVal, wSr, vcov, inferOpts);

    let lrInf = {
      estimate: NaN,
      se: NaN,
      stat: NaN,
      statType: srInf.statType,
      pValue: NaN,
      ciLow: NaN,
      ciHigh: NaN
    };
    if (isStationarySoa) {
      const lrVal = srVal / speedOfAdj;
      const gLr = wSr.map((v) => v / speedOfAdj);
      lagYTerms.forEach((o) => {
        gLr[o.idx] += srVal / (speedOfAdj * speedOfAdj);
      });
      lrInf = inferScalarDelta(lrVal, gLr, vcov, inferOpts);
    }

    conditionalEffects.push({
      focalVar,
      condition: conditionLabel,
      shortRun: srInf,
      longRun: lrInf
    });
  };

  for (const focal of focalVars) {
    const baseEntries = xVarsMap.get(focal) || [];
    const focalPolys = polyTerms.filter((o) => o.t.polyBaseVar === focal);
    const focalInters = interTerms.filter(
      (o) => o.t.interactVars[0] === focal || o.t.interactVars[1] === focal
    );

    // 1. AME across sample rows: d(y)/d(focal) averaged over estimation sample
    if (sampleRows.length > 0) {
      const wAme = new Array(K).fill(0);
      baseEntries.forEach((e) => (wAme[e.idx] += 1.0));

      for (const po of focalPolys) {
        const deg = po.t.polyDegree;
        let sumDeriv = 0;
        let cnt = 0;
        for (const sr of sampleRows) {
          const v = panelData.getVarNumericAt(sr.entity, focal, sr.slot);
          if (Number.isFinite(v)) {
            sumDeriv += deg * Math.pow(v, deg - 1);
            cnt++;
          }
        }
        if (cnt > 0) wAme[po.idx] += sumDeriv / cnt;
      }

      for (const io of focalInters) {
        const isFirst = io.t.interactVars[0] === focal;
        const otherVar = isFirst ? io.t.interactVars[1] : io.t.interactVars[0];
        const otherFactorCol = isFirst
          ? io.t.interactFactorCols[1]
          : io.t.interactFactorCols[0];

        let sumOther = 0;
        let cnt = 0;
        for (const sr of sampleRows) {
          const ov =
            otherFactorCol !== null
              ? panelData.getFactorCodeAt(sr.entity, otherVar, sr.slot, otherFactorCol)
              : panelData.getVarNumericAt(sr.entity, otherVar, sr.slot);
          if (Number.isFinite(ov)) {
            sumOther += ov;
            cnt++;
          }
        }
        if (cnt > 0) wAme[io.idx] += sumOther / cnt;
      }

      evalConditionalPair(focal, "AME (Sample Average)", wAme);
    }

    // 2. Polynomial evaluation at Mean - 1SD, Mean, Mean + 1SD + Turning Point
    if (focalPolys.length > 0) {
      const st = getSampleStats(focal);
      if (Number.isFinite(st.mean) && Number.isFinite(st.sd)) {
        const probes = [
          { lbl: `${focal} = Mean - 1 SD (${(st.mean - st.sd).toFixed(3)})`, val: st.mean - st.sd },
          { lbl: `${focal} = Mean (${st.mean.toFixed(3)})`, val: st.mean },
          { lbl: `${focal} = Mean + 1 SD (${(st.mean + st.sd).toFixed(3)})`, val: st.mean + st.sd }
        ];
        for (const pr of probes) {
          const wP = new Array(K).fill(0);
          baseEntries.forEach((e) => (wP[e.idx] += 1.0));
          for (const po of focalPolys) {
            const deg = po.t.polyDegree;
            wP[po.idx] += deg * Math.pow(pr.val, deg - 1);
          }
          // Hold any moderators at their sample means
          for (const io of focalInters) {
            const isFirst = io.t.interactVars[0] === focal;
            const otherVar = isFirst ? io.t.interactVars[1] : io.t.interactVars[0];
            const otherFactorCol = isFirst
              ? io.t.interactFactorCols[1]
              : io.t.interactFactorCols[0];
            if (otherFactorCol === null) {
              const ost = getSampleStats(otherVar);
              if (Number.isFinite(ost.mean)) wP[io.idx] += ost.mean;
            }
          }
          evalConditionalPair(focal, pr.lbl, wP);
        }
      }

      // Turning Point for quadratic (degree 2 without cubic)
      const quadTerm = focalPolys.find((o) => o.t.polyDegree === 2);
      const hasCubic = focalPolys.some((o) => o.t.polyDegree === 3);
      if (quadTerm && !hasCubic && baseEntries.length > 0 && focalInters.length === 0) {
        const b1 = baseEntries.reduce((acc, e) => acc + beta[e.idx], 0);
        const b2 = beta[quadTerm.idx];
        if (Math.abs(b2) > 1e-12) {
          const xStar = -b1 / (2.0 * b2);
          const gTp = new Array(K).fill(0);
          baseEntries.forEach((e) => (gTp[e.idx] = -1.0 / (2.0 * b2)));
          gTp[quadTerm.idx] = b1 / (2.0 * b2 * b2);
          const tpInf = inferScalarDelta(xStar, gTp, vcov, inferOpts);
          const inSample =
            Number.isFinite(st.min) && Number.isFinite(st.max)
              ? xStar >= st.min && xStar <= st.max
              : false;
          turningPoints.push({
            varName: focal,
            shape: b2 > 0 ? "U-Shaped (Minimum)" : "Inverted-U (Maximum)",
            ...tpInf,
            sampleMin: st.min,
            sampleMax: st.max,
            inSampleRange: inSample
          });
        }
      }
    }

    // 3. Moderator probing for interactions
    const probedMods = new Set();
    for (const io of focalInters) {
      const isFirst = io.t.interactVars[0] === focal;
      const modVar = isFirst ? io.t.interactVars[1] : io.t.interactVars[0];
      if (probedMods.has(modVar)) continue;
      probedMods.add(modVar);

      const modFactor = panelData.factorInfoMap.get(modVar);
      const relatedInters = focalInters.filter(
        (x) =>
          (x.t.interactVars[0] === focal && x.t.interactVars[1] === modVar) ||
          (x.t.interactVars[1] === focal && x.t.interactVars[0] === modVar)
      );

      if (modFactor) {
        // Evaluate at each category level of the factor moderator
        modFactor.levels.forEach((lv, lvIdx) => {
          const wM = new Array(K).fill(0);
          baseEntries.forEach((e) => (wM[e.idx] += 1.0));
          for (const ri of relatedInters) {
            const cIdx =
              ri.t.interactVars[0] === focal
                ? ri.t.interactFactorCols[1]
                : ri.t.interactFactorCols[0];
            if (cIdx !== null) wM[ri.idx] += modFactor.matrix[lvIdx][cIdx];
          }
          evalConditionalPair(focal, `${modVar} = ${lv.label}`, wM);
        });
      } else {
        // Continuous moderator: Mean - 1 SD, Mean, Mean + 1 SD
        const mst = getSampleStats(modVar);
        if (Number.isFinite(mst.mean) && Number.isFinite(mst.sd)) {
          const probes = [
            { lbl: `${modVar} = Mean - 1 SD (${(mst.mean - mst.sd).toFixed(3)})`, val: mst.mean - mst.sd },
            { lbl: `${modVar} = Mean (${mst.mean.toFixed(3)})`, val: mst.mean },
            { lbl: `${modVar} = Mean + 1 SD (${(mst.mean + mst.sd).toFixed(3)})`, val: mst.mean + mst.sd }
          ];
          for (const pr of probes) {
            const wM = new Array(K).fill(0);
            baseEntries.forEach((e) => (wM[e.idx] += 1.0));
            for (const ri of relatedInters) wM[ri.idx] += pr.val;
            evalConditionalPair(focal, pr.lbl, wM);
          }
        }
      }
    }
  }

  // --- C. Short-Run & Long-Run Elasticities (ey/ex) & Semi-Elasticities (ey/dx) ---
  const yMean = panelData.yStats.mean;
  const elasticities = [];
  const canElast = Number.isFinite(yMean) && Math.abs(yMean) > 1e-10;

  for (const [varName, lagEntries] of xVarsMap.entries()) {
    const xst = getSampleStats(varName);
    const srSum = lagEntries.reduce((acc, e) => acc + beta[e.idx], 0);
    const gSr = new Array(K).fill(0);
    lagEntries.forEach((e) => (gSr[e.idx] = 1.0));

    if (!canElast || !Number.isFinite(xst.mean)) {
      elasticities.push({
        varName,
        xMean: xst.mean,
        yMean,
        available: false
      });
      continue;
    }

    const ratio = xst.mean / yMean;
    const srElast = inferScalarDelta(
      srSum * ratio,
      gSr.map((v) => v * ratio),
      vcov,
      inferOpts
    );
    const srSemi = inferScalarDelta(
      srSum / yMean,
      gSr.map((v) => v / yMean),
      vcov,
      inferOpts
    );

    let lrElast = { estimate: NaN, se: NaN, stat: NaN, pValue: NaN, ciLow: NaN, ciHigh: NaN };
    let lrSemi = { estimate: NaN, se: NaN, stat: NaN, pValue: NaN, ciLow: NaN, ciHigh: NaN };

    if (isStationarySoa) {
      const lrVal = srSum / speedOfAdj;
      const gLr = new Array(K).fill(0);
      lagEntries.forEach((e) => (gLr[e.idx] = 1.0 / speedOfAdj));
      lagYTerms.forEach((o) => (gLr[o.idx] = srSum / (speedOfAdj * speedOfAdj)));

      lrElast = inferScalarDelta(
        lrVal * ratio,
        gLr.map((v) => v * ratio),
        vcov,
        inferOpts
      );
      lrSemi = inferScalarDelta(
        lrVal / yMean,
        gLr.map((v) => v / yMean),
        vcov,
        inferOpts
      );
    }

    elasticities.push({
      varName,
      xMean: xst.mean,
      yMean,
      available: true,
      srElasticity: srElast,
      lrElasticity: lrElast,
      srSemiElasticity: srSemi,
      lrSemiElasticity: lrSemi
    });
  }

  return {
    horizonPaths,
    conditionalEffects,
    turningPoints,
    elasticities,
    yMean,
    canElasticity: canElast
  };
}

// ============================================================================
// 7. BOND (2002) NICKELL-BIAS BENCHMARK (POOLED OLS vs. GMM vs. WITHIN FE)
// ============================================================================

/**
 * Estimates Pooled OLS (with intercept & cluster-robust SE) and Within Fixed Effects
 * (entity-demeaned with cluster-robust SE) on the 100% IDENTICAL level sample and
 * regressor set used by the Dynamic GMM model.
 */
export function computeBondBenchmark(fitResult) {
  const { terms, beta, params, spec, summary, internals } = fitResult;
  const { entityBlocks } = internals.transformed;
  const K = terms.length;
  const hasConst = terms.some((t) => t.isConstant);
  const ciLevel = spec.ciLevel || 95;

  // --- 1. Pooled OLS on identical allLevelRows (add intercept if absent) ---
  const olsTermLabels = hasConst
    ? terms.map((t) => t.label)
    : ["(Intercept)", ...terms.map((t) => t.label)];
  const olsTermKeys = hasConst
    ? terms.map((t) => t.key)
    : ["_cons", ...terms.map((t) => t.key)];
  const offsetOls = hasConst ? 0 : 1;

  const X_ols_all = [];
  const y_ols_all = [];
  const entRanges = [];

  for (const blk of entityBlocks) {
    const start = X_ols_all.length;
    for (let r = 0; r < blk.X_allLevel.length; r++) {
      const row = hasConst ? blk.X_allLevel[r].slice() : [1.0, ...blk.X_allLevel[r]];
      X_ols_all.push(row);
      y_ols_all.push(blk.y_allLevel[r]);
    }
    const end = X_ols_all.length;
    if (end > start) entRanges.push({ start, end });
  }

  const N_ols = X_ols_all.length;
  const G_ols = entRanges.length;

  let olsModel = null;
  if (N_ols > olsTermLabels.length + 1) {
    const { keepIndices } = qrColumnRankScreen(X_ols_all, 1e-9);
    const kOls = keepIndices.length;
    const Xk = X_ols_all.map((row) => keepIndices.map((idx) => row[idx]));

    const XtX = zeros(kOls, kOls);
    const Xty = new Array(kOls).fill(0);
    for (let i = 0; i < N_ols; i++) {
      const xr = Xk[i];
      const yi = y_ols_all[i];
      for (let a = 0; a < kOls; a++) {
        Xty[a] += xr[a] * yi;
        for (let b = a; b < kOls; b++) XtX[a][b] += xr[a] * xr[b];
      }
    }
    for (let a = 0; a < kOls; a++) {
      for (let b = 0; b < a; b++) XtX[a][b] = XtX[b][a];
    }

    const { inv: XtXInv } = pinvSymmetric(XtX, 1e-11, true);
    const bOls = matVecMul(XtXInv, Xty);

    // Residuals & Entity-Clustered CR1 VCE
    const resid = new Array(N_ols);
    let rss = 0;
    for (let i = 0; i < N_ols; i++) {
      let yh = 0;
      for (let a = 0; a < kOls; a++) yh += Xk[i][a] * bOls[a];
      const e = y_ols_all[i] - yh;
      resid[i] = e;
      rss += e * e;
    }

    const meat = zeros(kOls, kOls);
    for (const rng of entRanges) {
      const score = new Float64Array(kOls);
      for (let i = rng.start; i < rng.end; i++) {
        const ei = resid[i];
        const xr = Xk[i];
        for (let a = 0; a < kOls; a++) score[a] += xr[a] * ei;
      }
      for (let a = 0; a < kOls; a++) {
        for (let b = a; b < kOls; b++) meat[a][b] += score[a] * score[b];
      }
    }
    for (let a = 0; a < kOls; a++) {
      for (let b = 0; b < a; b++) meat[a][b] = meat[b][a];
    }

    const cr1Scale =
      G_ols > 1 && N_ols > kOls
        ? (G_ols / (G_ols - 1)) * ((N_ols - 1) / (N_ols - kOls))
        : 1.0;
    const vOlsRaw = scaleMat(matMul(matMul(XtXInv, meat), XtXInv), cr1Scale);
    const vOls = enforcePsdSymmetric(vOlsRaw).matrix;

    const infOls = computeParamInference(bOls, vOls, {
      small: true,
      dfDenom: Math.max(1, G_ols - 1),
      ciLevel
    });

    const mapByKey = new Map();
    keepIndices.forEach((origIdx, pos) => {
      mapByKey.set(olsTermKeys[origIdx], {
        key: olsTermKeys[origIdx],
        label: olsTermLabels[origIdx],
        ...infOls[pos]
      });
    });

    olsModel = {
      nObs: N_ols,
      nGroups: G_ols,
      params: Array.from(mapByKey.values()),
      byKey: mapByKey,
      rss
    };
  }

  // --- 2. Within Fixed Effects (Entity-Demeaned) on identical allLevelRows ---
  const nonConstCols = [];
  terms.forEach((t, idx) => {
    if (!t.isConstant) nonConstCols.push(idx);
  });

  const X_fe_all = [];
  const y_fe_all = [];
  const feEntRanges = [];

  for (const blk of entityBlocks) {
    const m = blk.X_allLevel.length;
    if (m === 0) continue;

    let yBar = 0;
    const xBar = new Float64Array(nonConstCols.length);
    for (let r = 0; r < m; r++) {
      yBar += blk.y_allLevel[r];
      for (let c = 0; c < nonConstCols.length; c++) {
        xBar[c] += blk.X_allLevel[r][nonConstCols[c]];
      }
    }
    yBar /= m;
    for (let c = 0; c < nonConstCols.length; c++) xBar[c] /= m;

    const start = X_fe_all.length;
    for (let r = 0; r < m; r++) {
      const row = new Array(nonConstCols.length);
      for (let c = 0; c < nonConstCols.length; c++) {
        row[c] = blk.X_allLevel[r][nonConstCols[c]] - xBar[c];
      }
      X_fe_all.push(row);
      y_fe_all.push(blk.y_allLevel[r] - yBar);
    }
    feEntRanges.push({ start, end: X_fe_all.length });
  }

  const N_fe = X_fe_all.length;
  const G_fe = feEntRanges.length;

  let feModel = null;
  if (N_fe > G_fe + 1 && nonConstCols.length > 0) {
    const { keepIndices } = qrColumnRankScreen(X_fe_all, 1e-9);
    const kFe = keepIndices.length;

    if (kFe > 0 && N_fe > G_fe + kFe) {
      const Xk = X_fe_all.map((row) => keepIndices.map((idx) => row[idx]));
      const XtX = zeros(kFe, kFe);
      const Xty = new Array(kFe).fill(0);
      for (let i = 0; i < N_fe; i++) {
        const xr = Xk[i];
        const yi = y_fe_all[i];
        for (let a = 0; a < kFe; a++) {
          Xty[a] += xr[a] * yi;
          for (let b = a; b < kFe; b++) XtX[a][b] += xr[a] * xr[b];
        }
      }
      for (let a = 0; a < kFe; a++) {
        for (let b = 0; b < a; b++) XtX[a][b] = XtX[b][a];
      }

      const { inv: XtXInv } = pinvSymmetric(XtX, 1e-11, true);
      const bFe = matVecMul(XtXInv, Xty);

      const resid = new Array(N_fe);
      let rss = 0;
      for (let i = 0; i < N_fe; i++) {
        let yh = 0;
        for (let a = 0; a < kFe; a++) yh += Xk[i][a] * bFe[a];
        const e = y_fe_all[i] - yh;
        resid[i] = e;
        rss += e * e;
      }

      const meat = zeros(kFe, kFe);
      for (const rng of feEntRanges) {
        const score = new Float64Array(kFe);
        for (let i = rng.start; i < rng.end; i++) {
          const ei = resid[i];
          const xr = Xk[i];
          for (let a = 0; a < kFe; a++) score[a] += xr[a] * ei;
        }
        for (let a = 0; a < kFe; a++) {
          for (let b = a; b < kFe; b++) meat[a][b] += score[a] * score[b];
        }
      }
      for (let a = 0; a < kFe; a++) {
        for (let b = 0; b < a; b++) meat[a][b] = meat[b][a];
      }

      // STATA xtreg, fe vce(cluster id) small-sample factor (absorbed FE nested in cluster)
      const cr1FeScale =
        G_fe > 1 && N_fe > kFe
          ? (G_fe / (G_fe - 1)) * ((N_fe - 1) / (N_fe - kFe))
          : 1.0;
      const vFeRaw = scaleMat(matMul(matMul(XtXInv, meat), XtXInv), cr1FeScale);
      const vFe = enforcePsdSymmetric(vFeRaw).matrix;

      const infFe = computeParamInference(bFe, vFe, {
        small: true,
        dfDenom: Math.max(1, G_fe - 1),
        ciLevel
      });

      const mapByKey = new Map();
      keepIndices.forEach((subIdx, pos) => {
        const origTerm = terms[nonConstCols[subIdx]];
        mapByKey.set(origTerm.key, {
          key: origTerm.key,
          label: origTerm.label,
          ...infFe[pos]
        });
      });

      feModel = {
        nObs: N_fe,
        nGroups: G_fe,
        params: Array.from(mapByKey.values()),
        byKey: mapByKey,
        rss
      };
    }
  }

  // --- 3. Compare L1.Y and Total Persistence sum(alpha_p) ---
  const lagYTerms = terms.filter((t) => t.kind === "lag_y").sort((a, b) => a.lagOrder - b.lagOrder);
  const l1Term = lagYTerms[0];
  const gmmByKey = new Map();
  params.forEach((p) => gmmByKey.set(p.key, p));

  const l1Gmm = l1Term ? gmmByKey.get(l1Term.key) : null;
  const l1Ols = l1Term && olsModel ? olsModel.byKey.get(l1Term.key) : null;
  const l1Fe = l1Term && feModel ? feModel.byKey.get(l1Term.key) : null;

  const feVal = l1Fe ? l1Fe.estimate : NaN;
  const gmmVal = l1Gmm ? l1Gmm.estimate : NaN;
  const olsVal = l1Ols ? l1Ols.estimate : NaN;

  let boundPosition = "Unavailable";
  if (Number.isFinite(feVal) && Number.isFinite(gmmVal) && Number.isFinite(olsVal)) {
    const lo = Math.min(feVal, olsVal);
    const hi = Math.max(feVal, olsVal);
    if (gmmVal >= lo && gmmVal <= hi) boundPosition = "Within [FE, OLS] Interval";
    else if (gmmVal < lo) boundPosition = "Below Within FE Bound";
    else boundPosition = "Above Pooled OLS Bound";
  }

  // Total persistence comparison if AR(p > 1)
  let persistenceBounds = null;
  if (lagYTerms.length > 1) {
    const sumGmm = lagYTerms.reduce((acc, t) => acc + (gmmByKey.get(t.key)?.estimate ?? NaN), 0);
    const sumOls = olsModel
      ? lagYTerms.reduce((acc, t) => acc + (olsModel.byKey.get(t.key)?.estimate ?? NaN), 0)
      : NaN;
    const sumFe = feModel
      ? lagYTerms.reduce((acc, t) => acc + (feModel.byKey.get(t.key)?.estimate ?? NaN), 0)
      : NaN;
    persistenceBounds = { sumFe, sumGmm, sumOls };
  }

  return {
    available: Boolean(olsModel || feModel),
    lag1Key: l1Term ? l1Term.key : null,
    lag1Label: l1Term ? l1Term.label : "L1.Y",
    lag1Bounds: {
      fe: l1Fe,
      gmm: l1Gmm,
      ols: l1Ols,
      boundPosition
    },
    persistenceBounds,
    olsModel,
    feModel,
    offsetOls,
    nObsLevel: N_ols,
    nGroupsLevel: G_ols
  };
}

// ============================================================================
// 8. PESARAN CD & RESIDUAL NORMALITY ON GMM LEVEL RESIDUALS + PANEL XTSUM
// ============================================================================

/**
 * Pesaran (2004, 2015) Cross-Sectional Dependence (CD) Test computed directly
 * on GMM idiosyncratic level residuals (entity-demeaned level residuals).
 */
export function computeGmmPesaranCd(fitResult) {
  const idioByEntity = fitResult.residuals.levelIdiosyncraticByEntity;
  const N = idioByEntity.length;
  if (N < 2) {
    return { available: false, reason: "Requires at least 2 cross-sectional entities." };
  }

  // Convert each entity into a slot -> residual map
  const entityMaps = idioByEntity.map((rows) => {
    const m = new Map();
    for (const r of rows) m.set(r.slot, r.residual);
    return m;
  });

  let sumSqrtTRho = 0;
  let sumAbsRho = 0;
  let pairCount = 0;

  for (let i = 0; i < N; i++) {
    const mi = entityMaps[i];
    if (mi.size < 3) continue;
    for (let j = i + 1; j < N; j++) {
      const mj = entityMaps[j];
      if (mj.size < 3) continue;

      const xi = [];
      const xj = [];
      for (const [slot, valI] of mi.entries()) {
        if (mj.has(slot)) {
          xi.push(valI);
          xj.push(mj.get(slot));
        }
      }

      const Tij = xi.length;
      if (Tij < 3) continue;

      let meanI = 0;
      let meanJ = 0;
      for (let t = 0; t < Tij; t++) {
        meanI += xi[t];
        meanJ += xj[t];
      }
      meanI /= Tij;
      meanJ /= Tij;

      let num = 0;
      let dI = 0;
      let dJ = 0;
      for (let t = 0; t < Tij; t++) {
        const ai = xi[t] - meanI;
        const bj = xj[t] - meanJ;
        num += ai * bj;
        dI += ai * ai;
        dJ += bj * bj;
      }

      if (dI > 1e-14 && dJ > 1e-14) {
        const rho = Math.max(-1, Math.min(1, num / Math.sqrt(dI * dJ)));
        sumSqrtTRho += Math.sqrt(Tij) * rho;
        sumAbsRho += Math.abs(rho);
        pairCount++;
      }
    }
  }

  if (pairCount === 0) {
    return {
      available: false,
      reason: "Insufficient overlapping time periods (need >= 3 common periods per entity pair)."
    };
  }

  const cdStat = Math.sqrt(1.0 / pairCount) * sumSqrtTRho;
  const pValue = 2.0 * (1.0 - normalCDF(Math.abs(cdStat)));
  const avgAbsCorr = sumAbsRho / pairCount;

  return {
    available: true,
    statistic: cdStat,
    pValue,
    avgAbsCorr,
    pairCount,
    nEntities: N
  };
}

/**
 * Computes Jarque-Bera normality test, skewness, excess kurtosis, and SD
 * on GMM composite and idiosyncratic level residuals.
 */
export function computeGmmResidualNormality(fitResult) {
  const analyzeSeries = (arr, label) => {
    const n = arr.length;
    if (n < 4) {
      return { label, n, available: false };
    }
    const mean = arr.reduce((a, b) => a + b, 0) / n;
    let m2 = 0;
    let m3 = 0;
    let m4 = 0;
    for (let i = 0; i < n; i++) {
      const d = arr[i] - mean;
      const d2 = d * d;
      m2 += d2;
      m3 += d2 * d;
      m4 += d2 * d2;
    }
    m2 /= n;
    m3 /= n;
    m4 /= n;
    if (m2 <= 1e-18) {
      return { label, n, available: false };
    }
    const sd = Math.sqrt((m2 * n) / (n - 1));
    const skew = m3 / Math.pow(m2, 1.5);
    const excessKurt = m4 / (m2 * m2) - 3.0;
    const jb = (n / 6.0) * (skew * skew + 0.25 * excessKurt * excessKurt);
    const pValue = chiSquarePValue(jb, 2);

    return {
      label,
      n,
      available: true,
      mean,
      sd,
      skewness: skew,
      excessKurtosis: excessKurt,
      jbStat: jb,
      jbDf: 2,
      jbP: pValue
    };
  };

  const compVals = [];
  const idioVals = [];
  for (const rows of fitResult.residuals.levelCompositeByEntity) {
    for (const r of rows) compVals.push(r.residual);
  }
  for (const rows of fitResult.residuals.levelIdiosyncraticByEntity) {
    for (const r of rows) idioVals.push(r.residual);
  }

  return {
    composite: analyzeSeries(compVals, "Level Composite Residuals (u_i + e_it)"),
    idiosyncratic: analyzeSeries(idioVals, "Idiosyncratic Residuals (e_it, Demeaned)")
  };
}

/**
 * Panel Variation Decomposition (STATA `xtsum` parity: Overall, Between, Within)
 * for Y and all continuous regressors in the specification.
 */
export function computeDynamicPanelXtsum(panelData, spec) {
  const varList = [panelData.depVar];
  const seen = new Set([panelData.depVar]);
  for (const r of spec.regressors || []) {
    if (!seen.has(r.name) && !panelData.factorInfoMap.has(r.name)) {
      seen.add(r.name);
      varList.push(r.name);
    }
  }

  const rows = [];
  for (const varName of varList) {
    const overallVals = [];
    const entityMeans = [];
    const entityCounts = [];
    const withinVals = [];

    for (const ent of panelData.entities) {
      const ev = [];
      for (const slot of ent.slots) {
        const v = panelData.getVarNumericAt(ent, varName, slot);
        if (Number.isFinite(v)) ev.push(v);
      }
      if (ev.length === 0) continue;
      const eMean = ev.reduce((a, b) => a + b, 0) / ev.length;
      entityMeans.push(eMean);
      entityCounts.push(ev.length);
      for (const v of ev) {
        overallVals.push(v);
        withinVals.push(v - eMean);
      }
    }

    const N = overallVals.length;
    const nG = entityMeans.length;
    if (N === 0) continue;

    const grandMean = overallVals.reduce((a, b) => a + b, 0) / N;
    const calcStats = (arr, shift = 0) => {
      const m = arr.length;
      if (m === 0) return { mean: NaN, sd: NaN, min: NaN, max: NaN };
      const mu = arr.reduce((a, b) => a + b, 0) / m;
      const s2 =
        m > 1 ? arr.reduce((a, b) => a + (b - mu) * (b - mu), 0) / (m - 1) : 0;
      let mn = Infinity;
      let mx = -Infinity;
      for (const v of arr) {
        const sv = v + shift;
        if (sv < mn) mn = sv;
        if (sv > mx) mx = sv;
      }
      return { mean: mu + shift, sd: Math.sqrt(Math.max(0, s2)), min: mn, max: mx };
    };

    const ov = calcStats(overallVals, 0);
    const bt = calcStats(entityMeans, 0);
    const wt = calcStats(withinVals, grandMean);

    rows.push({
      variable: varName,
      nObs: N,
      nGroups: nG,
      tBar: nG > 0 ? N / nG : 0,
      overall: ov,
      between: bt,
      within: wt
    });
  }

  return rows;
}

// ============================================================================
// 9. MULTI-MODEL GMM COMPARISON SUITE (DIFF/SYS x 1-STEP/2-STEP OR FD vs. FOD)
// ============================================================================

/**
 * Fits a side-by-side comparison suite of Dynamic GMM specifications on the same panelData.
 * Modes:
 * - "steps": Diff-GMM (1-Step), Diff-GMM (2-Step), Sys-GMM (1-Step), Sys-GMM (2-Step)
 * - "transforms": Diff-GMM (FD), Diff-GMM (FOD), Sys-GMM (FD), Sys-GMM (FOD)
 */
export function computeGmmComparisonSuite(panelData, baseSpec, suiteMode = "steps") {
  const configs =
    suiteMode === "transforms"
      ? [
          {
            id: "diff_fd",
            label: "Diff-GMM (FD)",
            overrides: { method: DYNAMIC_GMM_METHODS.DIFFERENCE, transform: DYNAMIC_TRANSFORMS.FD }
          },
          {
            id: "diff_fod",
            label: "Diff-GMM (FOD)",
            overrides: { method: DYNAMIC_GMM_METHODS.DIFFERENCE, transform: DYNAMIC_TRANSFORMS.FOD }
          },
          {
            id: "sys_fd",
            label: "Sys-GMM (FD)",
            overrides: { method: DYNAMIC_GMM_METHODS.SYSTEM, transform: DYNAMIC_TRANSFORMS.FD }
          },
          {
            id: "sys_fod",
            label: "Sys-GMM (FOD)",
            overrides: { method: DYNAMIC_GMM_METHODS.SYSTEM, transform: DYNAMIC_TRANSFORMS.FOD }
          }
        ]
      : [
          {
            id: "diff_1s",
            label: "Diff-GMM (1-Step)",
            overrides: { method: DYNAMIC_GMM_METHODS.DIFFERENCE, step: DYNAMIC_STEPS.ONESTEP }
          },
          {
            id: "diff_2s",
            label: "Diff-GMM (2-Step)",
            overrides: { method: DYNAMIC_GMM_METHODS.DIFFERENCE, step: DYNAMIC_STEPS.TWOSTEP }
          },
          {
            id: "sys_1s",
            label: "Sys-GMM (1-Step)",
            overrides: { method: DYNAMIC_GMM_METHODS.SYSTEM, step: DYNAMIC_STEPS.ONESTEP }
          },
          {
            id: "sys_2s",
            label: "Sys-GMM (2-Step)",
            overrides: { method: DYNAMIC_GMM_METHODS.SYSTEM, step: DYNAMIC_STEPS.TWOSTEP }
          }
        ];

  const models = [];
  const allTermOrder = [];
  const termLabelMap = new Map();

  for (const cfg of configs) {
    const subSpec = { ...baseSpec, ...cfg.overrides };
    try {
      const fit = fitDynamicGmmCore(panelData, subSpec);
      const ab = computeArellanoBondTests(fit, 2);
      const overid = computeOveridAndMmsc(fit);

      const paramMap = new Map();
      for (const p of fit.params) {
        paramMap.set(p.key, p);
        if (!termLabelMap.has(p.key)) {
          termLabelMap.set(p.key, p.label);
          allTermOrder.push(p.key);
        }
      }

      models.push({
        id: cfg.id,
        label: cfg.label,
        ok: true,
        error: null,
        paramMap,
        summary: fit.summary,
        ar1: ab[0] || null,
        ar2: ab[1] || null,
        sargan: overid.sargan,
        hansen: overid.hansen,
        mmsc: overid.mmsc,
        waldAll: fit.wald.all
      });
    } catch (err) {
      models.push({
        id: cfg.id,
        label: cfg.label,
        ok: false,
        error: err.message || "Estimation failed",
        paramMap: new Map()
      });
    }
  }

  return {
    suiteMode,
    models,
    termKeys: allTermOrder,
    termLabels: allTermOrder.map((k) => termLabelMap.get(k))
  };
}
