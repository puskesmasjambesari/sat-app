/**
 * js/modules/hypothesis/rmCore.js
 * Repeated Measures GLM Math Engine:
 * - Orthonormal Polynomial Contrasts & Kronecker Products (1 or 2 Within Factors)
 * - Doubly Multivariate Transformation (I_M kron M_w)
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
 * Column j (0-indexed) corresponds to polynomial degree j + 1 (Linear, Quadratic, ...).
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

  // Return K x (k - 1) row-major matrix
  return Array.from({ length: k }, (_, r) =>
    Array.from({ length: k - 1 }, (_, c) => cols[c][r])
  );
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
 * Extracts K x K submatrix corresponding to Measure mIdx from a (M*K) x (M*K) SSCP matrix.
 */
export function extractMeasureBlock(mat, mIdx, K) {
  const offset = mIdx * K;
  return Array.from({ length: K }, (_, r) =>
    Array.from({ length: K }, (_, c) => mat[offset + r][offset + c])
  );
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
 * Builds full Within-Subjects orthonormal contrast structure for 1 or 2 Within Factors.
 * wsFactors: [{ name, levels: [lbl1, lbl2, ...] }]
 */
export function buildWithinStructure(wsFactors) {
  if (wsFactors.length === 1) {
    const f1 = wsFactors[0];
    const k1 = f1.levels.length;
    const m0 = Array.from({ length: k1 }, () => [1 / Math.sqrt(k1)]);
    const M1 = buildOrthoPolyMatrix(k1);
    const polyNames1 = Array.from({ length: k1 - 1 }, (_, j) => polyDegreeLabel(j + 1));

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
          contrastLabels: polyNames1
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
  const M1 = buildOrthoPolyMatrix(k1);
  const M2 = buildOrthoPolyMatrix(k2);

  const poly1 = Array.from({ length: k1 - 1 }, (_, j) => polyDegreeLabel(j + 1));
  const poly2 = Array.from({ length: k2 - 1 }, (_, j) => polyDegreeLabel(j + 1));
  const poly12 = [];
  for (let i = 0; i < poly1.length; i++) {
    for (let j = 0; j < poly2.length; j++) {
      poly12.push(`${poly1[i]} * ${poly2[j]}`);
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
        contrastLabels: poly1
      },
      {
        id: "ws_1",
        name: f2.name,
        factorIndices: [1],
        df: k2 - 1,
        M: kronecker(m01, M2),
        contrastLabels: poly2
      },
      {
        id: "ws_0_1",
        name: `${f1.name} * ${f2.name}`,
        factorIndices: [0, 1],
        df: (k1 - 1) * (k2 - 1),
        M: kronecker(M1, M2),
        contrastLabels: poly12
      }
    ]
  };
}

/**
 * Exact Mauchly's Test of Sphericity & Epsilon Corrections (IBM SPSS GLM specification).
 * S_E = M_w^T * E * M_w (d x d), dfE = N - rank(X), nEff = sum of weights (or N).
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

  // IBM SPSS GLM Repeated Measures Huynh-Feldt (1976) formula
  const hfDenom = d * (dfE - d * epsGG);
  let epsHF = 1.0;
  if (hfDenom > EPS) {
    epsHF = (nEff * d * epsGG - 2) / hfDenom;
  }
  epsHF = Math.min(1.0, Math.max(epsGG, epsHF));

  const logDetS = logDetSPD(S_E);
  const mDf = (d * (d + 1)) / 2 - 1;
  if (logDetS === null || trS <= EPS) {
    return {
      W: 0.0,
      chi2: null,
      df: mDf,
      p: null,
      epsGG,
      epsHF,
      epsLB
    };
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
 * Ysub: N x K matrix for a single measure.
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

  // Conover's Post-Hoc (JASP standard)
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

  // Holm step-down
  const order = pairs.map((pr, idx) => ({ idx, p: pr.pRaw })).sort((a, b) => a.p - b.p);
  let runningMax = 0;
  for (let rIdx = 0; rIdx < order.length; rIdx++) {
    const adj = Math.min(1, order[rIdx].p * (order.length - rIdx));
    runningMax = Math.max(runningMax, adj);
    pairs[order[rIdx].idx].pHolm = runningMax;
  }

  return { chi2, df, p, kendallW, meanRanks, rankSums: Array.from(rankSums), pairs };
}
