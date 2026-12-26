/**
 * js/modules/hypothesis/rmCore.js
 * Repeated Measures GLM Math Engine:
 * - Orthonormal Polynomial Contrasts & SPSS Raw Contrasts (Difference, Helmert, Repeated, Simple)
 * - Kronecker Products (1 or 2 Within Factors) & Doubly Multivariate Transformation
 * - Averaged Multivariate SSCP for Within-Subjects Effects (RM-MANOVA / RM-MANCOVA)
 * - Exact Mauchly's Test of Sphericity, Greenhouse-Geisser, Huynh-Feldt (SPSS), Lower-Bound
 * - Friedman Non-Parametric Test (with ties), Kendall's W, and Conover Pairwise Comparisons
 */

import { transpose, matMul, trace } from "../../core/math/linalg.js";
import {
  chiSquarePValue,
  studentTPValueTwoTailed
} from "../../core/math/distributions.js";
import { EPS, logDetSPD } from "./glmCore.js";

/**
 * Polynomial contrast degree names matching SPSS GLM Repeated Measures.
 */
export function polyDegreeLabel(deg) {
  if (deg === 1) return "Linear";
  if (deg === 2) return "Quadratic";
  if (deg === 3) return "Cubic";
  return `Order ${deg}`;
}

/**
 * Builds K x (K - 1) orthonormal polynomial contrast matrix M (M^T M = I, M^T 1 = 0).
 * Always used as the orthonormal basis for Mauchly's Test, Univariate Within SS,
 * and Multivariate Within Tests (invariant across any orthonormal basis).
 */
export function buildOrthoPolyMatrix(k) {
  const meanT = (k + 1) / 2;
  const t = Array.from({ length: k }, (_, i) => (i + 1) - meanT);
  const q0 = new Array(k).fill(1 / Math.sqrt(k));
  const basis = [q0];
  const cols = [];

  for (let deg = 1; deg < k; deg++) {
    const v = t.map(x => Math.pow(x, deg));
    for (let pass = 0; pass < 2; pass++) {
      for (const q of basis) {
        let dot = 0;
        for (let i = 0; i < k; i++) dot += q[i] * v[i];
        for (let i = 0; i < k; i++) v[i] -= dot * q[i];
      }
    }
    let normSq = 0;
    for (let i = 0; i < k; i++) normSq += v[i] * v[i];
    const norm = Math.sqrt(Math.max(EPS, normSq));
    for (let i = 0; i < k; i++) v[i] /= norm;
    if (v[k - 1] < 0) {
      for (let i = 0; i < k; i++) v[i] = -v[i];
    }
    basis.push(v);
    cols.push(v);
  }

  return Array.from({ length: k }, (_, r) =>
    Array.from({ length: k - 1 }, (_, c) => cols[c][r])
  );
}

/**
 * Builds K x (K - 1) SPSS-exact contrast matrix & labels for Tests of Within-Subjects Contrasts.
 * Supported types: "polynomial" | "difference" | "helmert" | "repeated" | "simple_last" | "simple_first"
 */
export function buildSPSSContrastMatrix(k, contrastType = "polynomial") {
  if (contrastType === "polynomial") {
    return {
      M: buildOrthoPolyMatrix(k),
      labels: Array.from({ length: k - 1 }, (_, j) => polyDegreeLabel(j + 1))
    };
  }

  const cols = [];
  const labels = [];

  if (contrastType === "difference") {
    // Reverse Helmert: Level j vs mean of previous levels (SPSS Difference contrast)
    for (let j = 1; j < k; j++) {
      const v = new Array(k).fill(0);
      for (let i = 0; i < j; i++) v[i] = -1 / j;
      v[j] = 1;
      cols.push(v);
      labels.push(j === 1 ? "Level 2 vs. Level 1" : `Level ${j + 1} vs. Previous`);
    }
  } else if (contrastType === "helmert") {
    // SPSS Helmert: Level j vs mean of later levels
    for (let j = 0; j < k - 1; j++) {
      const v = new Array(k).fill(0);
      v[j] = 1;
      const rem = k - 1 - j;
      for (let i = j + 1; i < k; i++) v[i] = -1 / rem;
      cols.push(v);
      labels.push(j === k - 2 ? `Level ${j + 1} vs. Level ${k}` : `Level ${j + 1} vs. Later`);
    }
  } else if (contrastType === "repeated") {
    // SPSS Repeated: adjacent levels (Level 1 vs. Level 2, Level 2 vs. Level 3, ...)
    for (let j = 0; j < k - 1; j++) {
      const v = new Array(k).fill(0);
      v[j] = 1;
      v[j + 1] = -1;
      cols.push(v);
      labels.push(`Level ${j + 1} vs. Level ${j + 2}`);
    }
  } else if (contrastType === "simple_first") {
    // SPSS Simple (First): Level j vs Level 1
    for (let j = 1; j < k; j++) {
      const v = new Array(k).fill(0);
      v[0] = -1;
      v[j] = 1;
      cols.push(v);
      labels.push(`Level ${j + 1} vs. Level 1`);
    }
  } else {
    // SPSS Simple (Last): Level j vs Level k
    for (let j = 0; j < k - 1; j++) {
      const v = new Array(k).fill(0);
      v[j] = 1;
      v[k - 1] = -1;
      cols.push(v);
      labels.push(`Level ${j + 1} vs. Level ${k}`);
    }
  }

  const M = Array.from({ length: k }, (_, r) =>
    Array.from({ length: k - 1 }, (_, c) => cols[c][r])
  );
  return { M, labels };
}

/**
 * Kronecker product A (rA x cA) kron B (rB x cB) -> (rA*rB) x (cA*cB).
 */
export function kronecker(A, B) {
  const rA = A.length;
  const cA = A[0].length;
  const rB = B.length;
  const cB = B[0].length;
  const out = Array.from({ length: rA * rB }, () => new Array(cA * cB).fill(0));

  for (let i = 0; i < rA; i++) {
    for (let j = 0; j < cA; j++) {
      const aij = A[i][j];
      if (aij === 0) continue;
      for (let p = 0; p < rB; p++) {
        for (let q = 0; q < cB; q++) {
          out[i * rB + p][j * cB + q] = aij * B[p][q];
        }
      }
    }
  }
  return out;
}

/**
 * Congruence transform M^T * A * M (forces exact symmetry).
 */
export function congruenceTransform(M, A) {
  const Mt = transpose(M);
  const res = matMul(matMul(Mt, A), M);
  const d = res.length;
  for (let i = 0; i < d; i++) {
    for (let j = i + 1; j < d; j++) {
      const avg = 0.5 * (res[i][j] + res[j][i]);
      res[i][j] = avg;
      res[j][i] = avg;
    }
  }
  return res;
}

/**
 * Quadratic form v^T * A * v for vector v and symmetric matrix A.
 */
export function quadForm(v, A) {
  const n = v.length;
  let total = 0;
  for (let i = 0; i < n; i++) {
    if (v[i] === 0) continue;
    let rowSum = 0;
    for (let j = 0; j < n; j++) rowSum += A[i][j] * v[j];
    total += v[i] * rowSum;
  }
  return total;
}

/**
 * Extracts K x K block (mA, mB) from an (M*K) x (M*K) SSCP matrix.
 */
export function extractMeasureCrossBlock(mat, mA, mB, K) {
  const offA = mA * K;
  const offB = mB * K;
  return Array.from({ length: K }, (_, r) =>
    Array.from({ length: K }, (_, c) => mat[offA + r][offB + c])
  );
}

/**
 * Extracts K x K diagonal block for Measure mIdx.
 */
export function extractMeasureBlock(mat, mIdx, K) {
  return extractMeasureCrossBlock(mat, mIdx, mIdx, K);
}

/**
 * Computes the M x M Averaged Multivariate SSCP matrix for Within-Subjects Effects
 * matching IBM SPSS "Tests of Within-Subjects Effects -> Multivariate":
 * Entry (a, b) = trace(M_w^T * Mat_{a,b} * M_w), where M_w is K x d orthonormal.
 */
export function computeAveragedMultivariateSSCP(mat, M_w, nMeasures, K) {
  const Mt = transpose(M_w);
  const out = Array.from({ length: nMeasures }, () => new Array(nMeasures).fill(0));
  for (let a = 0; a < nMeasures; a++) {
    for (let b = a; b < nMeasures; b++) {
      const blk = extractMeasureCrossBlock(mat, a, b, K);
      const prod = matMul(matMul(Mt, blk), M_w);
      const val = trace(prod);
      out[a][b] = val;
      out[b][a] = val;
    }
  }
  return out;
}

/**
 * Builds Doubly Multivariate contrast matrix I_M kron M_w (size (M*K) x (M*d)).
 */
export function buildDoublyMultivariateM(M_w, nMeasures) {
  if (nMeasures === 1) return M_w;
  const I_M = Array.from({ length: nMeasures }, (_, i) =>
    Array.from({ length: nMeasures }, (_, j) => (i === j ? 1 : 0))
  );
  return kronecker(I_M, M_w);
}

/**
 * Builds full Within-Subjects structure for 1 or 2 Within Factors:
 * - `M`: orthonormal contrast matrix (for Mauchly, Univariate, & Multivariate tests)
 * - `M_contrast` & `contrastLabels`: SPSS contrast matrix for Tests of Within-Subjects Contrasts
 * - `betweenM`: orthonormal 1/sqrt(K) averaging column
 */
export function buildWithinStructure(wsFactors, contrastType = "polynomial") {
  if (wsFactors.length === 1) {
    const f1 = wsFactors[0];
    const k1 = f1.levels.length;
    const m0 = Array.from({ length: k1 }, () => [1 / Math.sqrt(k1)]);
    const M1 = buildOrthoPolyMatrix(k1);
    const c1 = buildSPSSContrastMatrix(k1, contrastType);

    return {
      K: k1,
      betweenM: m0,
      effects: [
        {
          id: "ws_0",
          name: f1.name,
          factorIndices: [0],
          df: k1 - 1,
          M: M1,
          M_contrast: c1.M,
          contrastLabels: c1.labels
        }
      ]
    };
  }

  // 2 Within-Subjects Factors: cell ordering (f1_idx * k2 + f2_idx)
  const f1 = wsFactors[0];
  const f2 = wsFactors[1];
  const k1 = f1.levels.length;
  const k2 = f2.levels.length;

  const m01 = Array.from({ length: k1 }, () => [1 / Math.sqrt(k1)]);
  const m02 = Array.from({ length: k2 }, () => [1 / Math.sqrt(k2)]);
  const avg1 = Array.from({ length: k1 }, () => [1 / k1]);
  const avg2 = Array.from({ length: k2 }, () => [1 / k2]);

  const M1 = buildOrthoPolyMatrix(k1);
  const M2 = buildOrthoPolyMatrix(k2);
  const c1 = buildSPSSContrastMatrix(k1, contrastType);
  const c2 = buildSPSSContrastMatrix(k2, contrastType);

  const avgScale1 = contrastType === "polynomial" ? m01 : avg1;
  const avgScale2 = contrastType === "polynomial" ? m02 : avg2;

  const c12Labels = [];
  for (let i = 0; i < c1.labels.length; i++) {
    for (let j = 0; j < c2.labels.length; j++) {
      c12Labels.push(`${c1.labels[i]} * ${c2.labels[j]}`);
    }
  }

  return {
    K: k1 * k2,
    betweenM: kronecker(m01, m02),
    effects: [
      {
        id: "ws_0",
        name: f1.name,
        factorIndices: [0],
        df: k1 - 1,
        M: kronecker(M1, m02),
        M_contrast: kronecker(c1.M, avgScale2),
        contrastLabels: c1.labels
      },
      {
        id: "ws_1",
        name: f2.name,
        factorIndices: [1],
        df: k2 - 1,
        M: kronecker(m01, M2),
        M_contrast: kronecker(avgScale1, c2.M),
        contrastLabels: c2.labels
      },
      {
        id: "ws_0_1",
        name: `${f1.name} * ${f2.name}`,
        factorIndices: [0, 1],
        df: (k1 - 1) * (k2 - 1),
        M: kronecker(M1, M2),
        M_contrast: kronecker(c1.M, c2.M),
        contrastLabels: c12Labels
      }
    ]
  };
}

/**
 * Exact Mauchly's Test of Sphericity & Epsilon Corrections (IBM SPSS GLM specification).
 */
export function computeMauchlyAndEpsilons(S_E, dfE, nEff) {
  const d = S_E.length;
  if (d <= 1) {
    return {
      W: 1.0,
      chi2: 0.0,
      df: 0,
      p: null,
      epsGG: 1.0,
      epsHF: 1.0,
      epsLB: 1.0
    };
  }

  const trS = trace(S_E);
  let trS2 = 0;
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < d; j++) trS2 += S_E[i][j] * S_E[j][i];
  }

  const epsLB = 1.0 / d;
  const epsGG = trS2 > EPS
    ? Math.min(1.0, Math.max(epsLB, (trS * trS) / (d * trS2)))
    : 1.0;

  const hfDenom = d * (dfE - d * epsGG);
  let epsHF = 1.0;
  if (hfDenom > EPS) {
    epsHF = (nEff * d * epsGG - 2) / hfDenom;
  }
  epsHF = Math.min(1.0, Math.max(epsGG, epsHF));

  const logDetS = logDetSPD(S_E);
  const mDf = (d * (d + 1)) / 2 - 1;
  if (logDetS === null || trS <= EPS) {
    return { W: 0.0, chi2: null, df: mDf, p: null, epsGG, epsHF, epsLB };
  }

  const logW = Math.min(0, logDetS - d * Math.log(trS / d));
  const W = Math.exp(logW);
  const rho = 1 - (2 * d * d + d + 2) / (6 * d * Math.max(1, dfE));
  const chi2 = Math.max(0, -dfE * rho * logW);
  const p = chiSquarePValue(chi2, mDf);

  return { W, chi2, df: mDf, p, epsGG, epsHF, epsLB };
}

/**
 * Non-Parametric Friedman Test (with tie adjustment), Kendall's W,
 * and Conover's Post-Hoc Pairwise Comparisons (matching JASP).
 */
export function computeFriedmanTest(Ysub, levelLabels) {
  const n = Ysub.length;
  const k = Ysub[0] ? Ysub[0].length : 0;
  if (n < 2 || k < 2) return null;

  const rankSums = new Float64Array(k);
  let sumRankSq = 0;
  let tieCorrectionSum = 0;

  for (let r = 0; r < n; r++) {
    const row = Ysub[r].map((v, idx) => ({ v, idx })).sort((a, b) => a.v - b.v);
    let i = 0;
    while (i < k) {
      let j = i;
      while (j + 1 < k && row[j + 1].v === row[i].v) j++;
      const avgRank = 0.5 * (i + j) + 1;
      const t = j - i + 1;
      if (t > 1) tieCorrectionSum += t * t * t - t;
      for (let m = i; m <= j; m++) {
        rankSums[row[m].idx] += avgRank;
        sumRankSq += avgRank * avgRank;
      }
      i = j + 1;
    }
  }

  const meanRanks = Array.from(rankSums, rs => rs / n);
  const expMeanRank = (k + 1) / 2;
  let ssTreat = 0;
  for (let j = 0; j < k; j++) ssTreat += Math.pow(rankSums[j] - n * expMeanRank, 2);

  const denomBase = n * k * (k + 1) / 12 - tieCorrectionSum / (12 * (k - 1));
  const chi2 = denomBase > EPS ? ssTreat / denomBase : 0;
  const df = k - 1;
  const p = chiSquarePValue(Math.max(0, chi2), df);
  const kendallW = Math.min(1, Math.max(0, chi2 / (n * (k - 1))));

  const A2 = sumRankSq;
  const B2 = rankSums.reduce((acc, rs) => acc + rs * rs, 0) / n;
  const dfConover = (n - 1) * (k - 1);
  const seSq = (2 * n * (A2 - B2)) / Math.max(1, dfConover);
  const seConover = Math.sqrt(Math.max(0, seSq));

  const pairs = [];
  const nPairs = (k * (k - 1)) / 2;
  for (let i = 0; i < k; i++) {
    for (let j = i + 1; j < k; j++) {
      const diffRankSum = rankSums[i] - rankSums[j];
      const tStat = seConover > EPS ? Math.abs(diffRankSum) / seConover : 0;
      const pRaw = studentTPValueTwoTailed(tStat, dfConover);
      pairs.push({
        lvlI: levelLabels[i],
        lvlJ: levelLabels[j],
        rankSumI: rankSums[i],
        rankSumJ: rankSums[j],
        t: tStat,
        df: dfConover,
        pRaw,
        pBonf: Math.min(1, pRaw * nPairs),
        pHolm: pRaw
      });
    }
  }

  const order = pairs.map((pr, idx) => ({ idx, p: pr.pRaw })).sort((a, b) => a.p - b.p);
  let runningMax = 0;
  for (let rIdx = 0; rIdx < order.length; rIdx++) {
    const adj = Math.min(1, order[rIdx].p * (order.length - rIdx));
    runningMax = Math.max(runningMax, adj);
    pairs[order[rIdx].idx].pHolm = runningMax;
  }

  return { chi2, df, p, kendallW, meanRanks, rankSums: Array.from(rankSums), pairs };
}
