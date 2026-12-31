/**
 * js/modules/panel/panelVce.js
 * Shared Panel Variance-Covariance (VCE) & Inference Engine for SAT
 * Reusable across Static Panel Regression, Dynamic Panel GMM & Time Series.
 *
 * Supported VCE estimators:
 *  - conventional   : Model-based s^2 (X'WX)^-1
 *  - hc0, hc1       : White heteroskedasticity-consistent (HC0 / HC1)
 *  - hc2, hc3       : Leverage-adjusted White HC2 / HC3
 *  - cluster_entity : One-way Entity-Clustered (Arellano / Rogers, nested-FE aware)
 *  - cluster_time   : One-way Time-Clustered (nested-FE aware)
 *  - cluster_twoway : Two-Way Clustered (Cameron-Gelbach-Miller / STATA reghdfe parity + PSD clipping)
 *  - driscoll_kraay : Driscoll-Kraay (1998) SCC (Bartlett kernel, gap-aware)
 *  - hac_panel      : Within-Entity Panel Newey-West HAC (Bartlett kernel)
 */

import { solveLinear } from "../../core/math/linalg.js";
import {
  normalCDF,
  normalQuantile,
  studentTPValueTwoTailed,
  studentTQuantile,
  chiSquarePValue,
  fPValue
} from "../../core/math/distributions.js";

/* ============================================================================
 * 1. VCE METADATA & BANDWIDTH HELPERS
 * ========================================================================== */

export const PANEL_VCE_TYPES = [
  { value: "conventional", label: "Conventional (Model-Based)" },
  { value: "hc0", label: "White Robust (HC0)" },
  { value: "hc1", label: "White Robust (HC1)" },
  { value: "hc2", label: "White Robust (HC2)" },
  { value: "hc3", label: "White Robust (HC3)" },
  { value: "cluster_entity", label: "Entity-Clustered (Arellano / Rogers)" },
  { value: "cluster_time", label: "Time-Clustered" },
  { value: "cluster_twoway", label: "Two-Way Clustered (Cameron-Gelbach-Miller)" },
  { value: "driscoll_kraay", label: "Driscoll-Kraay (SCC)" },
  { value: "hac_panel", label: "Panel Newey-West (HAC)" }
];

const VCE_LABEL_MAP = Object.fromEntries(
  PANEL_VCE_TYPES.map((item) => [item.value, item.label])
);

export function computeAutoBartlettLag(T) {
  if (!Number.isFinite(T) || T <= 1) return 0;
  const raw = Math.floor(4 * Math.pow(T / 100, 2 / 9));
  return Math.max(0, Math.min(Math.floor(T) - 1, Math.max(1, raw)));
}

/* ============================================================================
 * 2. SYMMETRIC LINEAR ALGEBRA & PSD EIGENVALUE CLIPPING
 * ========================================================================== */

export function sandwichProduct(bread, meat) {
  const r = bread.length;
  const BM = Array.from({ length: r }, () => new Float64Array(r));
  for (let i = 0; i < r; i++) {
    const bi = bread[i];
    const bmi = BM[i];
    for (let k = 0; k < r; k++) {
      const bik = bi[k];
      if (bik === 0) continue;
      const mk = meat[k];
      for (let j = 0; j < r; j++) bmi[j] += bik * mk[j];
    }
  }

  const V = Array.from({ length: r }, () => new Float64Array(r));
  for (let i = 0; i < r; i++) {
    const bmi = BM[i];
    for (let j = i; j < r; j++) {
      const bj = bread[j];
      let s = 0;
      for (let k = 0; k < r; k++) s += bmi[k] * bj[k];
      V[i][j] = s;
      V[j][i] = s;
    }
  }
  return V;
}

function scaleSquareMatrix(M, c) {
  const r = M.length;
  const out = Array.from({ length: r }, () => new Float64Array(r));
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < r; j++) out[i][j] = M[i][j] * c;
  }
  return out;
}

export function enforcePsdMatrix(M, negTol = -1e-12) {
  const r = M.length;
  if (r === 0) return { matrix: [], clipped: false, minEigenvalue: 0 };
  if (r === 1) {
    const val = M[0][0];
    if (val < 0) {
      return {
        matrix: [Float64Array.from([0])],
        clipped: val < negTol,
        minEigenvalue: val
      };
    }
    return { matrix: [Float64Array.from([val])], clipped: false, minEigenvalue: val };
  }

  const A = Array.from({ length: r }, (_, i) => {
    const row = new Float64Array(r);
    for (let j = 0; j < r; j++) row[j] = 0.5 * (M[i][j] + M[j][i]);
    return row;
  });

  const V = Array.from({ length: r }, (_, i) => {
    const row = new Float64Array(r);
    row[i] = 1;
    return row;
  });

  const maxSweeps = 60;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < r - 1; p++) {
      for (let q = p + 1; q < r; q++) {
        const apq = Math.abs(A[p][q]);
        if (apq > maxOff) maxOff = apq;
      }
    }
    if (maxOff <= 1e-15) break;

    for (let p = 0; p < r - 1; p++) {
      for (let q = p + 1; q < r; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) <= 1e-16) continue;

        const app = A[p][p];
        const aqq = A[q][q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0;
        A[q][p] = 0;

        for (let k = 0; k < r; k++) {
          if (k === p || k === q) continue;
          const akp = A[k][p];
          const akq = A[k][q];
          const nkp = c * akp - s * akq;
          const nkq = s * akp + c * akq;
          A[k][p] = nkp;
          A[p][k] = nkp;
          A[k][q] = nkq;
          A[q][k] = nkq;
        }

        for (let k = 0; k < r; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }

  let minEig = Infinity;
  const eigs = new Float64Array(r);
  for (let i = 0; i < r; i++) {
    eigs[i] = A[i][i];
    if (eigs[i] < minEig) minEig = eigs[i];
  }

  if (minEig >= 0) {
    const clean = Array.from({ length: r }, (_, i) => {
      const row = new Float64Array(r);
      for (let j = 0; j < r; j++) row[j] = 0.5 * (M[i][j] + M[j][i]);
      return row;
    });
    return { matrix: clean, clipped: false, minEigenvalue: minEig };
  }

  const clipped = minEig < negTol;
  const out = Array.from({ length: r }, () => new Float64Array(r));
  for (let k = 0; k < r; k++) {
    const lam = eigs[k] > 0 ? eigs[k] : 0;
    if (lam === 0) continue;
    for (let i = 0; i < r; i++) {
      const lvi = lam * V[i][k];
      for (let j = i; j < r; j++) {
        out[i][j] += lvi * V[j][k];
      }
    }
  }
  for (let i = 0; i < r; i++) {
    for (let j = i + 1; j < r; j++) out[j][i] = out[i][j];
  }

  return { matrix: out, clipped, minEigenvalue: minEig };
}

/* ============================================================================
 * 3. MEAT MATRIX BUILDERS (HC, CLUSTER, DRISCOLL-KRAAY, PANEL HAC)
 * ========================================================================== */

function buildObservationScores(X, residuals, weights) {
  const N = X.length;
  const r = N > 0 ? X[0].length : 0;
  const scores = new Array(N);
  for (let i = 0; i < N; i++) {
    const wi = weights ? weights[i] : 1;
    const we = wi * residuals[i];
    const row = X[i];
    const s = new Float64Array(r);
    for (let j = 0; j < r; j++) s[j] = we * row[j];
    scores[i] = s;
  }
  return scores;
}

function computeLeverageDiag(X, bread, weights) {
  const N = X.length;
  const r = bread.length;
  const h = new Float64Array(N);
  const tmp = new Float64Array(r);

  for (let i = 0; i < N; i++) {
    const row = X[i];
    const wi = weights ? weights[i] : 1;
    for (let a = 0; a < r; a++) {
      const ba = bread[a];
      let s = 0;
      for (let b = 0; b < r; b++) s += ba[b] * row[b];
      tmp[a] = s;
    }
    let quad = 0;
    for (let a = 0; a < r; a++) quad += row[a] * tmp[a];
    h[i] = wi * quad;
  }
  return h;
}

function computeHcMeat(scores, X, bread, weights, hcType, precomputedHat = null) {
  const N = scores.length;
  const r = bread.length;
  const meat = Array.from({ length: r }, () => new Float64Array(r));

  let hat = null;
  if (hcType === "hc2" || hcType === "hc3") {
    hat = precomputedHat || computeLeverageDiag(X, bread, weights);
  }

  for (let i = 0; i < N; i++) {
    let mult = 1;
    if (hat) {
      const oneMinusH = Math.max(1e-8, 1 - Math.min(1 - 1e-8, hat[i]));
      mult = hcType === "hc2" ? 1 / oneMinusH : 1 / (oneMinusH * oneMinusH);
    }
    const s = scores[i];
    for (let a = 0; a < r; a++) {
      const sa = mult * s[a];
      for (let b = a; b < r; b++) {
        meat[a][b] += sa * s[b];
      }
    }
  }

  for (let a = 0; a < r; a++) {
    for (let b = a + 1; b < r; b++) meat[b][a] = meat[a][b];
  }
  return meat;
}

function computeClusterMeat(scores, clusterIds) {
  const N = scores.length;
  const r = N > 0 ? scores[0].length : 0;
  const groupSums = new Map();

  for (let i = 0; i < N; i++) {
    const cid = clusterIds[i];
    let sumVec = groupSums.get(cid);
    if (!sumVec) {
      sumVec = new Float64Array(r);
      groupSums.set(cid, sumVec);
    }
    const s = scores[i];
    for (let j = 0; j < r; j++) sumVec[j] += s[j];
  }

  const meat = Array.from({ length: r }, () => new Float64Array(r));
  for (const u of groupSums.values()) {
    for (let a = 0; a < r; a++) {
      const ua = u[a];
      for (let b = a; b < r; b++) meat[a][b] += ua * u[b];
    }
  }
  for (let a = 0; a < r; a++) {
    for (let b = a + 1; b < r; b++) meat[b][a] = meat[a][b];
  }

  return { meat, nClusters: groupSums.size };
}

function computeDriscollKraayMeat(scores, timeIds, panel, maxLagInput) {
  const N = scores.length;
  const r = N > 0 ? scores[0].length : 0;

  const timeSumMap = new Map();
  for (let i = 0; i < N; i++) {
    const tId = timeIds[i];
    let h = timeSumMap.get(tId);
    if (!h) {
      h = new Float64Array(r);
      timeSumMap.set(tId, h);
    }
    const s = scores[i];
    for (let j = 0; j < r; j++) h[j] += s[j];
  }

  const activeTimeIds = Array.from(timeSumMap.keys()).sort((a, b) => a - b);
  const M = activeTimeIds.length;
  const H = activeTimeIds.map((tId) => timeSumMap.get(tId));

  let L =
    maxLagInput !== null && maxLagInput !== undefined && Number.isFinite(Number(maxLagInput))
      ? Math.max(0, Math.min(M - 1, Math.floor(Number(maxLagInput))))
      : computeAutoBartlettLag(M);
  if (M <= 1) L = 0;

  const meat = Array.from({ length: r }, () => new Float64Array(r));
  for (let m = 0; m < M; m++) {
    const hm = H[m];
    for (let a = 0; a < r; a++) {
      const ha = hm[a];
      for (let b = a; b < r; b++) meat[a][b] += ha * hm[b];
    }
  }

  const useCalendarStep =
    Boolean(panel && panel.allTimeNumeric && panel.timeStep > 0 && panel.times);
  let stepKeyToPos = null;
  let posStepKeys = null;
  if (useCalendarStep && L > 0) {
    stepKeyToPos = new Map();
    posStepKeys = new Array(M);
    const step = panel.timeStep;
    for (let m = 0; m < M; m++) {
      const tVal = panel.times[activeTimeIds[m]].numVal;
      const q = Math.round(tVal / step);
      posStepKeys[m] = q;
      stepKeyToPos.set(q, m);
    }
  }

  for (let l = 1; l <= L; l++) {
    const wLag = 1 - l / (L + 1);
    for (let m = 0; m < M; m++) {
      let prevPos = -1;
      if (useCalendarStep) {
        const hit = stepKeyToPos.get(posStepKeys[m] - l);
        if (hit !== undefined) prevPos = hit;
      } else if (m >= l) {
        prevPos = m - l;
      }
      if (prevPos === -1) continue;

      const hCur = H[m];
      const hPrv = H[prevPos];
      for (let a = 0; a < r; a++) {
        const curA = hCur[a];
        const prvA = hPrv[a];
        for (let b = a; b < r; b++) {
          meat[a][b] += wLag * (curA * hPrv[b] + prvA * hCur[b]);
        }
      }
    }
  }

  for (let a = 0; a < r; a++) {
    for (let b = a + 1; b < r; b++) meat[b][a] = meat[a][b];
  }

  return { meat, nPeriods: M, lagUsed: L };
}

function computePanelHacMeat(scores, entityIds, timeIds, panel, maxLagInput) {
  const N = scores.length;
  const r = N > 0 ? scores[0].length : 0;

  const byEntity = new Map();
  for (let i = 0; i < N; i++) {
    const eid = entityIds[i];
    let list = byEntity.get(eid);
    if (!list) {
      list = [];
      byEntity.set(eid, list);
    }
    list.push({ idx: i, tId: timeIds[i] });
  }

  let maxTi = 0;
  let sumTi = 0;
  for (const list of byEntity.values()) {
    list.sort((a, b) => a.tId - b.tId);
    if (list.length > maxTi) maxTi = list.length;
    sumTi += list.length;
  }
  const avgTi = byEntity.size > 0 ? sumTi / byEntity.size : 1;

  let L =
    maxLagInput !== null && maxLagInput !== undefined && Number.isFinite(Number(maxLagInput))
      ? Math.max(0, Math.min(maxTi - 1, Math.floor(Number(maxLagInput))))
      : computeAutoBartlettLag(avgTi);
  if (maxTi <= 1) L = 0;

  const useCalendarStep =
    Boolean(panel && panel.allTimeNumeric && panel.timeStep > 0 && panel.times);
  const step = useCalendarStep ? panel.timeStep : 1;

  const meat = Array.from({ length: r }, () => new Float64Array(r));

  for (const list of byEntity.values()) {
    const Ti = list.length;
    for (let p = 0; p < Ti; p++) {
      const s = scores[list[p].idx];
      for (let a = 0; a < r; a++) {
        const sa = s[a];
        for (let b = a; b < r; b++) meat[a][b] += sa * s[b];
      }
    }

    if (L === 0 || Ti <= 1) continue;

    let stepToPos = null;
    let posKeys = null;
    if (useCalendarStep) {
      stepToPos = new Map();
      posKeys = new Array(Ti);
      for (let p = 0; p < Ti; p++) {
        const q = Math.round(panel.times[list[p].tId].numVal / step);
        posKeys[p] = q;
        stepToPos.set(q, p);
      }
    }

    const effL = Math.min(L, Ti - 1);
    for (let l = 1; l <= effL; l++) {
      const wLag = 1 - l / (L + 1);
      for (let p = 0; p < Ti; p++) {
        let prevP = -1;
        if (useCalendarStep) {
          const hit = stepToPos.get(posKeys[p] - l);
          if (hit !== undefined) prevP = hit;
        } else if (p >= l) {
          prevP = p - l;
        }
        if (prevP === -1) continue;

        const sCur = scores[list[p].idx];
        const sPrv = scores[list[prevP].idx];
        for (let a = 0; a < r; a++) {
          const curA = sCur[a];
          const prvA = sPrv[a];
          for (let b = a; b < r; b++) {
            meat[a][b] += wLag * (curA * sPrv[b] + prvA * sCur[b]);
          }
        }
      }
    }
  }

  for (let a = 0; a < r; a++) {
    for (let b = a + 1; b < r; b++) meat[b][a] = meat[a][b];
  }

  return { meat, nEntities: byEntity.size, lagUsed: L };
}

/* ============================================================================
 * 4. UNIFIED PANEL VCE COMPUTATION
 * ========================================================================== */

export function computePanelVce(params) {
  const {
    X,
    residuals,
    bread,
    rss,
    dfResid,
    vceType = "conventional",
    weights = null,
    hatDiag = null,
    panel = null,
    smallSample = true,
    absorbedEffect = "none",
    hasIntercept = true,
    maxLag = null,
    sigma2Override = null
  } = params;

  const N = X.length;
  const r = bread.length;
  const entityIds = params.entityIds || (panel ? panel.entityOfRow : null);
  const timeIds = params.timeIds || (panel ? panel.timeOfRow : null);
  const safeDfResid = Math.max(1, Number.isFinite(dfResid) ? dfResid : N - r);

  if (r === 0) {
    return {
      cov: [],
      se: new Float64Array(0),
      vceType,
      vceLabel: VCE_LABEL_MAP[vceType] || vceType,
      dfInference: safeDfResid,
      useT: Boolean(smallSample),
      smallSampleScale: 1,
      nClusters: null,
      lagUsed: null,
      psdClipped: false,
      warnings: []
    };
  }

  const warnings = [];
  let cov = null;
  let dfInference = safeDfResid;
  let useT = Boolean(smallSample);
  let smallSampleScale = 1;
  let nClusters = null;
  let lagUsed = null;
  let psdClipped = false;

  function getNonNestedParams(clusterDim, nEntActive, nTimeActive) {
    const baseK = hasIntercept ? r : r + 1;
    if (absorbedEffect === "none") return r;
    if (absorbedEffect === "individual") {
      if (clusterDim === "entity" || clusterDim === "twoway") return baseK;
      return baseK + Math.max(0, nEntActive - 1);
    }
    if (absorbedEffect === "time") {
      if (clusterDim === "time" || clusterDim === "twoway") return baseK;
      return baseK + Math.max(0, nTimeActive - 1);
    }
    if (clusterDim === "entity") return baseK + Math.max(0, nTimeActive - 1);
    if (clusterDim === "time") return baseK + Math.max(0, nEntActive - 1);
    if (clusterDim === "twoway") return baseK;
    return baseK + Math.max(0, nEntActive - 1) + Math.max(0, nTimeActive - 1);
  }

  if (vceType === "conventional") {
    const sigma2 =
      sigma2Override !== null && Number.isFinite(sigma2Override)
        ? sigma2Override
        : smallSample
        ? rss / safeDfResid
        : rss / Math.max(1, N);
    cov = scaleSquareMatrix(bread, Math.max(0, sigma2));
    smallSampleScale = smallSample ? N / safeDfResid : 1;
    dfInference = safeDfResid;
  } else if (vceType === "hc0" || vceType === "hc1" || vceType === "hc2" || vceType === "hc3") {
    const scores = buildObservationScores(X, residuals, weights);
    const meat = computeHcMeat(scores, X, bread, weights, vceType, hatDiag);
    const rawV = sandwichProduct(bread, meat);
    smallSampleScale = vceType === "hc1" ? N / safeDfResid : 1;
    cov = smallSampleScale !== 1 ? scaleSquareMatrix(rawV, smallSampleScale) : rawV;
    dfInference = safeDfResid;
  } else if (vceType === "cluster_entity") {
    if (!entityIds) {
      throw new Error("Entity IDs are required for entity-clustered standard errors.");
    }
    const scores = buildObservationScores(X, residuals, weights);
    const { meat, nClusters: Gc } = computeClusterMeat(scores, entityIds);
    nClusters = Gc;
    if (Gc < 2) {
      warnings.push("Entity clustering requires at least 2 clusters; falling back to HC1.");
      const hcMeat = computeHcMeat(scores, X, bread, weights, "hc1", hatDiag);
      cov = scaleSquareMatrix(sandwichProduct(bread, hcMeat), N / safeDfResid);
      dfInference = safeDfResid;
    } else {
      const nTimeAct = timeIds ? new Set(timeIds).size : 1;
      const dfNonNested = getNonNestedParams("entity", Gc, nTimeAct);
      smallSampleScale = smallSample
        ? (Gc / (Gc - 1)) * ((N - 1) / Math.max(1, N - dfNonNested))
        : Gc / (Gc - 1);
      cov = scaleSquareMatrix(sandwichProduct(bread, meat), smallSampleScale);
      dfInference = Math.max(1, Gc - 1);
    }
  } else if (vceType === "cluster_time") {
    if (!timeIds) {
      throw new Error("Time IDs are required for time-clustered standard errors.");
    }
    const scores = buildObservationScores(X, residuals, weights);
    const { meat, nClusters: Tc } = computeClusterMeat(scores, timeIds);
    nClusters = Tc;
    if (Tc < 2) {
      warnings.push("Time clustering requires at least 2 time periods; falling back to HC1.");
      const hcMeat = computeHcMeat(scores, X, bread, weights, "hc1", hatDiag);
      cov = scaleSquareMatrix(sandwichProduct(bread, hcMeat), N / safeDfResid);
      dfInference = safeDfResid;
    } else {
      const nEntAct = entityIds ? new Set(entityIds).size : 1;
      const dfNonNested = getNonNestedParams("time", nEntAct, Tc);
      smallSampleScale = smallSample
        ? (Tc / (Tc - 1)) * ((N - 1) / Math.max(1, N - dfNonNested))
        : Tc / (Tc - 1);
      cov = scaleSquareMatrix(sandwichProduct(bread, meat), smallSampleScale);
      dfInference = Math.max(1, Tc - 1);
    }
  } else if (vceType === "cluster_twoway") {
    if (!entityIds || !timeIds) {
      throw new Error("Both Entity IDs and Time IDs are required for two-way clustered standard errors.");
    }
    const scores = buildObservationScores(X, residuals, weights);
    const entRes = computeClusterMeat(scores, entityIds);
    const timeRes = computeClusterMeat(scores, timeIds);
    const hc0Meat = computeHcMeat(scores, X, bread, weights, "hc0", null);

    const Gc = entRes.nClusters;
    const Tc = timeRes.nClusters;
    nClusters = { entity: Gc, time: Tc };

    if (Gc < 2 || Tc < 2) {
      warnings.push("Two-way clustering requires at least 2 entities and 2 time periods; falling back to HC1.");
      cov = scaleSquareMatrix(sandwichProduct(bread, hc0Meat), N / safeDfResid);
      dfInference = safeDfResid;
    } else {
      // Uniform CGM / STATA reghdfe finite-sample scaling:
      // (min(G, T) / (min(G, T) - 1)) * ((N - 1) / (N - dfNonNested)) * (M_e + M_t - M_i)
      const minC = Math.min(Gc, Tc);
      const dfNonNested = getNonNestedParams("twoway", Gc, Tc);
      const kAdj = smallSample ? (N - 1) / Math.max(1, N - dfNonNested) : 1;
      smallSampleScale = (minC / (minC - 1)) * kAdj;

      const combMeat = Array.from({ length: r }, () => new Float64Array(r));
      for (let a = 0; a < r; a++) {
        for (let b = 0; b < r; b++) {
          combMeat[a][b] = entRes.meat[a][b] + timeRes.meat[a][b] - hc0Meat[a][b];
        }
      }

      const rawV = scaleSquareMatrix(sandwichProduct(bread, combMeat), smallSampleScale);
      const psd = enforcePsdMatrix(rawV);
      cov = psd.matrix;
      psdClipped = psd.clipped;
      if (psdClipped) {
        warnings.push(
          "Two-way clustered covariance matrix had negative eigenvalue(s); Cameron-Gelbach-Miller PSD eigenvalue clipping was applied."
        );
      }
      dfInference = Math.max(1, minC - 1);
    }
  } else if (vceType === "driscoll_kraay") {
    if (!timeIds) {
      throw new Error("Time IDs are required for Driscoll-Kraay standard errors.");
    }
    const scores = buildObservationScores(X, residuals, weights);
    const dk = computeDriscollKraayMeat(scores, timeIds, panel, maxLag);
    lagUsed = dk.lagUsed;
    nClusters = dk.nPeriods;

    let meat = dk.meat;
    if (lagUsed > 0) {
      const psd = enforcePsdMatrix(meat);
      meat = psd.matrix;
      psdClipped = psd.clipped;
      if (psdClipped) {
        warnings.push(
          "Driscoll-Kraay kernel matrix had negative eigenvalue(s); PSD eigenvalue clipping was applied."
        );
      }
    }

    smallSampleScale = smallSample ? N / safeDfResid : 1;
    cov = scaleSquareMatrix(sandwichProduct(bread, meat), smallSampleScale);
    dfInference = Math.max(1, dk.nPeriods - 1);
    if (dk.nPeriods < 5) {
      warnings.push(
        `Driscoll-Kraay asymptotics rely on large T; active T = ${dk.nPeriods} may yield imprecise standard errors.`
      );
    }
  } else if (vceType === "hac_panel") {
    if (!entityIds || !timeIds) {
      throw new Error("Entity and Time IDs are required for Panel Newey-West HAC standard errors.");
    }
    const scores = buildObservationScores(X, residuals, weights);
    const hac = computePanelHacMeat(scores, entityIds, timeIds, panel, maxLag);
    lagUsed = hac.lagUsed;
    nClusters = hac.nEntities;

    let meat = hac.meat;
    if (lagUsed > 0) {
      const psd = enforcePsdMatrix(meat);
      meat = psd.matrix;
      psdClipped = psd.clipped;
      if (psdClipped) {
        warnings.push(
          "Panel HAC kernel matrix had negative eigenvalue(s); PSD eigenvalue clipping was applied."
        );
      }
    }

    smallSampleScale = smallSample ? N / safeDfResid : 1;
    cov = scaleSquareMatrix(sandwichProduct(bread, meat), smallSampleScale);
    dfInference = safeDfResid;
  } else {
    throw new Error(`Unsupported VCE type: "${vceType}".`);
  }

  const se = new Float64Array(r);
  for (let j = 0; j < r; j++) {
    const vDiag = cov[j][j];
    se[j] = vDiag > 0 ? Math.sqrt(vDiag) : 0;
  }

  return {
    cov,
    se,
    vceType,
    vceLabel: VCE_LABEL_MAP[vceType] || vceType,
    dfInference,
    useT,
    smallSampleScale,
    nClusters,
    lagUsed,
    psdClipped,
    warnings
  };
}

/* ============================================================================
 * 5. PARAMETER INFERENCE & JOINT WALD / LINEAR CONTRAST TESTS
 * ========================================================================== */

export function computeCoefficientInference(beta, cov, options = {}) {
  const r = beta.length;
  const dfInference = Math.max(1, options.dfInference || 1);
  const useT = options.useT !== undefined ? Boolean(options.useT) : true;
  const ciLevel = options.ciLevel !== undefined ? Number(options.ciLevel) : 95;
  const alpha = Math.max(1e-6, Math.min(0.5, 1 - ciLevel / 100));
  const critVal = useT
    ? studentTQuantile(1 - alpha / 2, dfInference)
    : normalQuantile(1 - alpha / 2);

  const se = new Float64Array(r);
  const stat = new Float64Array(r);
  const pValue = new Float64Array(r);
  const ciLower = new Float64Array(r);
  const ciUpper = new Float64Array(r);

  for (let j = 0; j < r; j++) {
    const vDiag = cov[j] ? cov[j][j] : NaN;
    const s = Number.isFinite(vDiag) && vDiag > 0 ? Math.sqrt(vDiag) : NaN;
    se[j] = s;
    if (!Number.isFinite(s) || s <= 1e-18 || !Number.isFinite(beta[j])) {
      stat[j] = NaN;
      pValue[j] = NaN;
      ciLower[j] = NaN;
      ciUpper[j] = NaN;
    } else {
      const tVal = beta[j] / s;
      stat[j] = tVal;
      pValue[j] = useT
        ? studentTPValueTwoTailed(tVal, dfInference)
        : Math.max(0, Math.min(1, 2 * (1 - normalCDF(Math.abs(tVal)))));
      ciLower[j] = beta[j] - critVal * s;
      ciUpper[j] = beta[j] + critVal * s;
    }
  }

  return {
    se,
    stat,
    pValue,
    ciLower,
    ciUpper,
    critVal,
    statType: useT ? "t" : "z",
    dfInference,
    ciLevel
  };
}

export function computeJointWaldTest(beta, cov, indices, options = {}) {
  const validIdx = (indices || []).filter(
    (idx) => idx >= 0 && idx < beta.length && Number.isFinite(beta[idx])
  );
  const q = validIdx.length;
  const dfDenom = Math.max(1, options.dfDenom || 1);
  const useF = options.useF !== undefined ? Boolean(options.useF) : true;

  if (q === 0) {
    return {
      valid: false,
      statType: useF ? "F" : "Chi2",
      statistic: NaN,
      chi2: NaN,
      fStat: NaN,
      df1: 0,
      df2: useF ? dfDenom : null,
      pValue: NaN
    };
  }

  const bSub = new Array(q);
  const VSub = Array.from({ length: q }, () => new Array(q));
  for (let a = 0; a < q; a++) {
    bSub[a] = beta[validIdx[a]];
    for (let b = 0; b < q; b++) {
      VSub[a][b] = cov[validIdx[a]][validIdx[b]];
    }
  }

  let sol = solveLinear(VSub, bSub);
  if (!sol || sol.some((v) => !Number.isFinite(v))) {
    let maxDiag = 0;
    for (let a = 0; a < q; a++) maxDiag = Math.max(maxDiag, Math.abs(VSub[a][a]));
    const eps = 1e-12 * Math.max(1, maxDiag);
    const VReg = VSub.map((row, i) => row.map((v, j) => (i === j ? v + eps : v)));
    sol = solveLinear(VReg, bSub);
  }

  if (!sol || sol.some((v) => !Number.isFinite(v))) {
    return {
      valid: false,
      statType: useF ? "F" : "Chi2",
      statistic: NaN,
      chi2: NaN,
      fStat: NaN,
      df1: q,
      df2: useF ? dfDenom : null,
      pValue: NaN
    };
  }

  let chi2 = 0;
  for (let a = 0; a < q; a++) chi2 += bSub[a] * sol[a];
  if (chi2 < 0 && chi2 > -1e-9) chi2 = 0;
  if (!(chi2 >= 0) || !Number.isFinite(chi2)) {
    return {
      valid: false,
      statType: useF ? "F" : "Chi2",
      statistic: NaN,
      chi2: NaN,
      fStat: NaN,
      df1: q,
      df2: useF ? dfDenom : null,
      pValue: NaN
    };
  }

  const fStat = chi2 / q;
  const pValue = useF ? fPValue(fStat, q, dfDenom) : chiSquarePValue(chi2, q);

  return {
    valid: true,
    statType: useF ? "F" : "Chi2",
    statistic: useF ? fStat : chi2,
    chi2,
    fStat,
    df1: q,
    df2: useF ? dfDenom : null,
    pValue
  };
}

export function computeLinearContrastWald(beta, cov, R, rVec = null, options = {}) {
  const q = R.length;
  const p = beta.length;
  const dfDenom = Math.max(1, options.dfDenom || 1);
  const useF = options.useF !== undefined ? Boolean(options.useF) : true;

  if (q === 0) {
    return {
      valid: false,
      statType: useF ? "F" : "Chi2",
      statistic: NaN,
      chi2: NaN,
      fStat: NaN,
      df1: 0,
      df2: useF ? dfDenom : null,
      pValue: NaN
    };
  }

  const diff = new Array(q);
  for (let a = 0; a < q; a++) {
    let rb = 0;
    for (let j = 0; j < p; j++) rb += R[a][j] * beta[j];
    diff[a] = rb - (rVec ? rVec[a] : 0);
  }

  const RV = Array.from({ length: q }, () => new Float64Array(p));
  for (let a = 0; a < q; a++) {
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let k = 0; k < p; k++) s += R[a][k] * cov[k][j];
      RV[a][j] = s;
    }
  }
  const RVR = Array.from({ length: q }, () => new Array(q));
  for (let a = 0; a < q; a++) {
    for (let b = 0; b < q; b++) {
      let s = 0;
      for (let j = 0; j < p; j++) s += RV[a][j] * R[b][j];
      RVR[a][b] = s;
    }
  }

  const sol = solveLinear(RVR, diff);
  if (!sol || sol.some((v) => !Number.isFinite(v))) {
    return {
      valid: false,
      statType: useF ? "F" : "Chi2",
      statistic: NaN,
      chi2: NaN,
      fStat: NaN,
      df1: q,
      df2: useF ? dfDenom : null,
      pValue: NaN
    };
  }

  let chi2 = 0;
  for (let a = 0; a < q; a++) chi2 += diff[a] * sol[a];
  if (chi2 < 0 && chi2 > -1e-9) chi2 = 0;
  if (!(chi2 >= 0) || !Number.isFinite(chi2)) {
    return {
      valid: false,
      statType: useF ? "F" : "Chi2",
      statistic: NaN,
      chi2: NaN,
      fStat: NaN,
      df1: q,
      df2: useF ? dfDenom : null,
      pValue: NaN
    };
  }

  const fStat = chi2 / q;
  const pValue = useF ? fPValue(fStat, q, dfDenom) : chiSquarePValue(chi2, q);

  return {
    valid: true,
    statType: useF ? "F" : "Chi2",
    statistic: useF ? fStat : chi2,
    chi2,
    fStat,
    df1: q,
    df2: useF ? dfDenom : null,
    pValue
  };
}
