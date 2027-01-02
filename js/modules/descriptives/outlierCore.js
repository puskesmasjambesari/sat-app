/**
 * js/modules/descriptives/outlierCore.js
 * Zero-DOM Univariate & Multivariate Outlier Diagnostics Engine for SAT (js-sync & js-worker safe)
 * Reusable across Descriptives (outlier-missing), Regression, Multivariate, SEM, and Utilities (data-transform).
 *
 * Parity targets:
 *   - SPSS Explore: Tukey/SPSS IQR (Type 6), 5% Trimmed Mean, Top-5 Extreme Values
 *   - NIST / Iglewicz-Hoaglin: Modified Z-Score (MAD + MeanAD fallback)
 *   - Minitab / R outliers / EnvStats: Grubbs' Test, Rosner's Generalized ESD, Dixon's Q Test
 *   - SPSS / R robustbase::covMcd / STATA bacon: Classical Mahalanobis D² & Robust Fast-MCD Distance
 *   - Reusable Cleaners: computeTrimmedSeries, computeWinsorizedSeries, computeOutlierSensitivity
 */

import {
    zeros,
    invertMatrix,
    cholesky
} from '../../core/math/linalg.js';

import {
    chiSquareCDF,
    chiSquarePValue,
    chiSquareQuantile,
    studentTQuantile,
    studentTPValueTwoTailed
} from '../../core/math/distributions.js';

import { createSeededRNG } from '../../core/math/optimizers.js';

import {
    filterFinite,
    computeQuantile,
    computeSummaryStats,
    computeBoxplotStats
} from '../../core/charts/vizMathCore.js';

// Rorabacher (1991) two-sided Dixon Q10 critical values for n = 3..30: [alpha=0.05, alpha=0.01]
const DIXON_Q_CRIT = {
    3: [0.970, 0.994], 4: [0.829, 0.926], 5: [0.710, 0.821], 6: [0.625, 0.740],
    7: [0.568, 0.680], 8: [0.526, 0.634], 9: [0.493, 0.598], 10: [0.466, 0.568],
    11: [0.444, 0.542], 12: [0.426, 0.522], 13: [0.410, 0.503], 14: [0.396, 0.488],
    15: [0.384, 0.475], 16: [0.374, 0.463], 17: [0.365, 0.452], 18: [0.356, 0.442],
    19: [0.349, 0.433], 20: [0.342, 0.425], 21: [0.337, 0.418], 22: [0.331, 0.411],
    23: [0.326, 0.404], 24: [0.321, 0.399], 25: [0.317, 0.393], 26: [0.312, 0.388],
    27: [0.308, 0.384], 28: [0.305, 0.380], 29: [0.301, 0.376], 30: [0.298, 0.372]
};

function getRng(seed = 202701) {
    try {
        const fn = createSeededRNG(seed);
        if (typeof fn === 'function') return fn;
    } catch (_) {
        // Fallback below
    }
    let a = seed >>> 0;
    return () => {
        a |= 0;
        a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/**
 * Computes log-determinant of a symmetric positive-definite matrix via Cholesky.
 */
function safeLogDetSPD(M) {
    const p = M.length;
    try {
        const L = cholesky(M);
        if (L && Array.isArray(L) && L.length === p) {
            let logDet = 0;
            for (let i = 0; i < p; i++) {
                const d = L[i][i];
                if (!Number.isFinite(d) || d <= 1e-12) return -Infinity;
                logDet += 2 * Math.log(d);
            }
            return logDet;
        }
    } catch (_) {
        // Fall through to inline Cholesky
    }

    const L = zeros(p, p);
    for (let i = 0; i < p; i++) {
        for (let j = 0; j <= i; j++) {
            let sum = M[i][j];
            for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
            if (i === j) {
                if (sum <= 1e-14) return -Infinity;
                L[i][i] = Math.sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    }
    let logDet = 0;
    for (let i = 0; i < p; i++) logDet += 2 * Math.log(L[i][i]);
    return logDet;
}

/**
 * 1. Exact Trimmed Mean (R mean(x, trim = prop) & SPSS Explore 5% Trimmed Mean).
 * Note: R drops floor(prop * n) from each tail; when prop * n is non-integer,
 * 'spss' mode applies fractional edge weighting matching SPSS Explore exactly.
 */
export function computeTrimmedMean(rawValues, trimProp = 0.05, mode = 'spss') {
    const sorted = filterFinite(rawValues).sort((a, b) => a - b);
    const n = sorted.length;
    if (n === 0) return NaN;
    const p = Math.max(0, Math.min(0.49, trimProp));
    if (p === 0) return sorted.reduce((a, b) => a + b, 0) / n;

    if (mode === 'r') {
        const k = Math.floor(n * p);
        if (2 * k >= n) return computeQuantile(sorted, 0.5, 'r7');
        let sum = 0;
        for (let i = k; i < n - k; i++) sum += sorted[i];
        return sum / (n - 2 * k);
    }

    // SPSS Explore weighted trimmed mean (matches R identically whenever n * p is integer)
    const g = n * p;
    const k = Math.floor(g);
    const frac = g - k;
    if (2 * k >= n - 1) return computeQuantile(sorted, 0.5, 'r6');

    let sum = 0;
    for (let i = k + 1; i < n - k - 1; i++) sum += sorted[i];
    sum += (1 - frac) * (sorted[k] + sorted[n - 1 - k]);
    return sum / (n * (1 - 2 * p));
}

/**
 * 2. Reusable Trimming Transformation (directly importable by Utilities -> Data Transform & Compute).
 * Sets observations outside [Q(trimProp), Q(1 - trimProp)] to null (non-destructive copy).
 */
export function computeTrimmedSeries(rawValues, options = {}) {
    const {
        trimProp = 0.05,
        quantileMethod = 'r7'
    } = options;

    const p = Math.max(0.001, Math.min(0.45, trimProp));
    const sorted = filterFinite(rawValues).sort((a, b) => a - b);
    if (sorted.length < 3) {
        return {
            values: rawValues.map((v) => (Number.isFinite(v) ? v : null)),
            lowerBound: NaN,
            upperBound: NaN,
            trimmedLowCount: 0,
            trimmedHighCount: 0,
            affectedCount: 0,
            affectedIndices: []
        };
    }

    const lowerBound = computeQuantile(sorted, p, quantileMethod);
    const upperBound = computeQuantile(sorted, 1 - p, quantileMethod);

    let trimmedLowCount = 0;
    let trimmedHighCount = 0;
    const affectedIndices = [];

    const values = rawValues.map((v, idx) => {
        if (!Number.isFinite(v)) return null;
        if (v < lowerBound) {
            trimmedLowCount++;
            affectedIndices.push(idx);
            return null;
        }
        if (v > upperBound) {
            trimmedHighCount++;
            affectedIndices.push(idx);
            return null;
        }
        return v;
    });

    return {
        values,
        lowerBound,
        upperBound,
        trimmedLowCount,
        trimmedHighCount,
        affectedCount: trimmedLowCount + trimmedHighCount,
        affectedIndices
    };
}

/**
 * 3. Reusable Winsorizing Transformation (directly importable by Utilities -> Data Transform & Compute).
 * Caps observations below Q(winProp) to lowerBound and above Q(1 - winProp) to upperBound.
 */
export function computeWinsorizedSeries(rawValues, options = {}) {
    const {
        winProp = 0.05,
        quantileMethod = 'r7'
    } = options;

    const p = Math.max(0.001, Math.min(0.45, winProp));
    const sorted = filterFinite(rawValues).sort((a, b) => a - b);
    if (sorted.length < 3) {
        return {
            values: rawValues.map((v) => (Number.isFinite(v) ? v : null)),
            lowerBound: NaN,
            upperBound: NaN,
            cappedLowCount: 0,
            cappedHighCount: 0,
            affectedCount: 0,
            affectedIndices: []
        };
    }

    const lowerBound = computeQuantile(sorted, p, quantileMethod);
    const upperBound = computeQuantile(sorted, 1 - p, quantileMethod);

    let cappedLowCount = 0;
    let cappedHighCount = 0;
    const affectedIndices = [];

    const values = rawValues.map((v, idx) => {
        if (!Number.isFinite(v)) return null;
        if (v < lowerBound) {
            cappedLowCount++;
            affectedIndices.push(idx);
            return lowerBound;
        }
        if (v > upperBound) {
            cappedHighCount++;
            affectedIndices.push(idx);
            return upperBound;
        }
        return v;
    });

    return {
        values,
        lowerBound,
        upperBound,
        cappedLowCount,
        cappedHighCount,
        affectedCount: cappedLowCount + cappedHighCount,
        affectedIndices
    };
}

/**
 * 4. Read-Only Outlier Sensitivity Preview (Original vs Trimmed vs Winsorized).
 */
export function computeOutlierSensitivity(numericColumns, options = {}) {
    const prop = Math.max(0.005, Math.min(0.25, options.trimWinProp ?? 0.05));
    const qMethod = options.quantileMethod || 'r7';

    return numericColumns.map((col) => {
        const origStats = computeSummaryStats(col.values, 'r6');
        const trimmed = computeTrimmedSeries(col.values, { trimProp: prop, quantileMethod: qMethod });
        const winsor = computeWinsorizedSeries(col.values, { winProp: prop, quantileMethod: qMethod });

        const trimStats = computeSummaryStats(trimmed.values, 'r6');
        const winStats = computeSummaryStats(winsor.values, 'r6');

        return {
            variable: col.name,
            propPct: prop * 100,
            lowerBound: trimmed.lowerBound,
            upperBound: trimmed.upperBound,
            affectedCount: trimmed.affectedCount,
            orig: origStats,
            trimmed: trimStats,
            winsorized: winStats
        };
    });
}

/**
 * 5. Univariate Outlier Suite per Variable:
 *    - Tukey/SPSS IQR (1.5x Mild & 3.0x Extreme)
 *    - Standard Z-Score (|Z| > zThreshold)
 *    - Iglewicz-Hoaglin Modified Z-Score (|M_i| > madThreshold, with NIST MeanAD fallback)
 *    - 5% Trimmed Mean & Top-5 Highest / Lowest Extreme Values
 */
export function detectUnivariateOutliers(rawValues, options = {}) {
    const {
        varName = 'Variable',
        rowLabels = null,
        quantileMethod = 'r6',
        zThreshold = 3.0,
        madThreshold = 3.5
    } = options;

    const indexed = [];
    for (let i = 0; i < rawValues.length; i++) {
        const v = rawValues[i];
        if (typeof v === 'number' && Number.isFinite(v)) {
            indexed.push({
                rowIdx: i,
                rowNumber: i + 1,
                caseLabel: rowLabels ? String(rowLabels[i]) : String(i + 1),
                value: v
            });
        }
    }

    const n = indexed.length;
    const stats = computeSummaryStats(rawValues, quantileMethod);
    const boxplot = computeBoxplotStats(rawValues, { quantileMethod, rowLabels });
    const trimmedMean5 = computeTrimmedMean(rawValues, 0.05, 'spss');

    // Z-Score Outliers
    const zOutliers = [];
    if (n >= 3 && Number.isFinite(stats.sd) && stats.sd > 1e-12) {
        for (const item of indexed) {
            const z = (item.value - stats.mean) / stats.sd;
            if (Math.abs(z) > zThreshold) {
                zOutliers.push({ ...item, zScore: z });
            }
        }
    }

    // Modified Z-Score (Iglewicz & Hoaglin 1993) with NIST MeanAD fallback when MAD == 0
    const madOutliers = [];
    let madValue = NaN;
    let madScaleUsed = 'MAD';
    if (n >= 3 && Number.isFinite(stats.median)) {
        const absDevs = indexed.map((it) => Math.abs(it.value - stats.median)).sort((a, b) => a - b);
        madValue = computeQuantile(absDevs, 0.5, 'r7');

        let denom = NaN;
        if (madValue > 1e-12) {
            denom = madValue / 0.67448975; // 1.4826022 * MAD
            madScaleUsed = 'MAD';
        } else {
            const meanAd = absDevs.reduce((s, d) => s + d, 0) / n;
            if (meanAd > 1e-12) {
                denom = meanAd * 1.253314137; // sqrt(pi / 2) * MeanAD
                madScaleUsed = 'MeanAD (MAD=0 fallback)';
            }
        }

        if (Number.isFinite(denom) && denom > 1e-12) {
            for (const item of indexed) {
                const mz = (item.value - stats.median) / denom;
                if (Math.abs(mz) > madThreshold) {
                    madOutliers.push({ ...item, modZ: mz });
                }
            }
        }
    }

    // Top-5 Highest & Lowest Extreme Values (SPSS Explore parity)
    const sortedAsc = indexed.slice().sort((a, b) => a.value - b.value || a.rowIdx - b.rowIdx);
    const lowest5 = sortedAsc.slice(0, Math.min(5, n));
    const highest5 = sortedAsc.slice(Math.max(0, n - 5)).reverse();

    return {
        varName,
        n,
        missing: rawValues.length - n,
        stats,
        trimmedMean5,
        boxplot,
        iqrMild: boxplot ? boxplot.mildOutliers : [],
        iqrExtreme: boxplot ? boxplot.extremeOutliers : [],
        zThreshold,
        zOutliers,
        madThreshold,
        madValue,
        madScaleUsed,
        madOutliers,
        lowest5,
        highest5
    };
}

/**
 * 6. Grubbs' Test for a Single Outlier (Two-Sided)
 * Exact parity with Minitab and R `outliers::grubbs.test(x, type = 10, two.sided = TRUE)`.
 */
export function runGrubbsTest(rawValues, options = {}) {
    const { alpha = 0.05, rowLabels = null } = options;
    const indexed = [];
    for (let i = 0; i < rawValues.length; i++) {
        const v = rawValues[i];
        if (typeof v === 'number' && Number.isFinite(v)) {
            indexed.push({ rowIdx: i, caseLabel: rowLabels ? String(rowLabels[i]) : String(i + 1), value: v });
        }
    }
    const n = indexed.length;
    if (n < 3) {
        return { ok: false, reason: 'Grubbs\' test requires n ≥ 3.' };
    }

    const st = computeSummaryStats(indexed.map((d) => d.value), 'r7');
    if (!Number.isFinite(st.sd) || st.sd <= 1e-12) {
        return { ok: false, reason: 'Zero variance; Grubbs\' test is undefined.' };
    }

    let maxDev = -1;
    let suspect = indexed[0];
    for (const item of indexed) {
        const dev = Math.abs(item.value - st.mean);
        if (dev > maxDev) {
            maxDev = dev;
            suspect = item;
        }
    }

    const G = maxDev / st.sd;
    const tCrit = studentTQuantile(1 - alpha / (2 * n), n - 2);
    const tCrit2 = tCrit * tCrit;
    const gCrit = ((n - 1) / Math.sqrt(n)) * Math.sqrt(tCrit2 / (n - 2 + tCrit2));

    // Exact two-sided Bonferroni p-value from inverse of Grubbs formula
    const num = n * (n - 2) * G * G;
    const den = (n - 1) * (n - 1) - n * G * G;
    let pValue = 0;
    if (den > 1e-15) {
        const tObs = Math.sqrt(Math.max(0, num / den));
        const pOneTail = 0.5 * studentTPValueTwoTailed(tObs, n - 2);
        pValue = Math.min(1.0, 2 * n * pOneTail);
    }

    return {
        ok: true,
        n,
        alpha,
        gStat: G,
        gCrit,
        pValue,
        isOutlier: G > gCrit,
        suspectRowIdx: suspect.rowIdx,
        suspectLabel: suspect.caseLabel,
        suspectValue: suspect.value,
        direction: suspect.value >= st.mean ? 'High' : 'Low'
    };
}

/**
 * 7. Rosner's Generalized Extreme Studentized Deviate (ESD) Test (Rosner, 1983)
 * Exact parity with R `EnvStats::rosnerTest(x, k = kMax, alpha = alpha)`.
 */
export function runRosnerEsdTest(rawValues, options = {}) {
    const { kMax = 5, alpha = 0.05, rowLabels = null } = options;
    const active = [];
    for (let i = 0; i < rawValues.length; i++) {
        const v = rawValues[i];
        if (typeof v === 'number' && Number.isFinite(v)) {
            active.push({ rowIdx: i, caseLabel: rowLabels ? String(rowLabels[i]) : String(i + 1), value: v });
        }
    }

    const nTotal = active.length;
    const maxAllowedK = Math.min(kMax, Math.floor((nTotal - 3) / 2), nTotal - 3);
    if (nTotal < 6 || maxAllowedK < 1) {
        return { ok: false, reason: 'Rosner\'s ESD test requires n ≥ 6 and at least 3 remaining observations.' };
    }

    const pool = active.slice();
    const steps = [];

    for (let step = 1; step <= maxAllowedK; step++) {
        const m = pool.length;
        const vals = pool.map((d) => d.value);
        const st = computeSummaryStats(vals, 'r7');
        if (!Number.isFinite(st.sd) || st.sd <= 1e-12) break;

        let bestIdx = 0;
        let maxDev = -1;
        for (let i = 0; i < m; i++) {
            const dev = Math.abs(pool[i].value - st.mean);
            if (dev > maxDev) {
                maxDev = dev;
                bestIdx = i;
            }
        }

        const removed = pool.splice(bestIdx, 1)[0];
        const R_i = maxDev / st.sd;
        const pProb = 1 - alpha / (2 * (nTotal - step + 1));
        const tVal = studentTQuantile(pProb, nTotal - step - 1);
        const t2 = tVal * tVal;
        const lambda_i = ((nTotal - step) * tVal) / Math.sqrt((nTotal - step - 1 + t2) * (nTotal - step + 1));

        steps.push({
            step,
            rowIdx: removed.rowIdx,
            caseLabel: removed.caseLabel,
            value: removed.value,
            meanAtStep: st.mean,
            sdAtStep: st.sd,
            rStat: R_i,
            lambdaCrit: lambda_i,
            exceeds: R_i > lambda_i
        });
    }

    // Rosner rule: find the LARGEST step k such that R_k > lambda_k; all 1..k are flagged
    let detectedCount = 0;
    for (let i = steps.length - 1; i >= 0; i--) {
        if (steps[i].exceeds) {
            detectedCount = steps[i].step;
            break;
        }
    }
    steps.forEach((s) => { s.flagged = s.step <= detectedCount; });

    return {
        ok: true,
        n: nTotal,
        kEvaluated: steps.length,
        alpha,
        detectedCount,
        steps
    };
}

/**
 * 8. Dixon's Q Test (Q10 = gap / range) for Small Samples (3 <= n <= 30)
 * Evaluates both lowest and highest extremes against Rorabacher (1991) critical values.
 */
export function runDixonQTest(rawValues, options = {}) {
    const { rowLabels = null } = options;
    const indexed = [];
    for (let i = 0; i < rawValues.length; i++) {
        const v = rawValues[i];
        if (typeof v === 'number' && Number.isFinite(v)) {
            indexed.push({ rowIdx: i, caseLabel: rowLabels ? String(rowLabels[i]) : String(i + 1), value: v });
        }
    }
    const n = indexed.length;
    if (n < 3 || n > 30) {
        return { ok: false, notApplicable: true, reason: `Dixon's Q test applies to 3 ≤ n ≤ 30 (current n = ${n}).` };
    }

    indexed.sort((a, b) => a.value - b.value);
    const range = indexed[n - 1].value - indexed[0].value;
    if (range <= 1e-12) {
        return { ok: false, notApplicable: false, reason: 'Zero range; Dixon\'s Q test is undefined.' };
    }

    const qLow = (indexed[1].value - indexed[0].value) / range;
    const qHigh = (indexed[n - 1].value - indexed[n - 2].value) / range;
    const isHigh = qHigh >= qLow;
    const qStat = isHigh ? qHigh : qLow;
    const suspect = isHigh ? indexed[n - 1] : indexed[0];
    const [qCrit05, qCrit01] = DIXON_Q_CRIT[n];

    return {
        ok: true,
        n,
        qStat,
        qCrit05,
        qCrit01,
        sig05: qStat > qCrit05,
        sig01: qStat > qCrit01,
        direction: isHigh ? 'High' : 'Low',
        suspectRowIdx: suspect.rowIdx,
        suspectLabel: suspect.caseLabel,
        suspectValue: suspect.value
    };
}

/**
 * Helper: Computes sample mean vector and covariance matrix on a subset of row indices.
 */
function computeMeanCovOnSubset(matrix, subsetIdx, divisorOffset = 1) {
    const m = subsetIdx.length;
    const p = matrix[0].length;
    const mu = new Array(p).fill(0);
    for (let k = 0; k < m; k++) {
        const row = matrix[subsetIdx[k]];
        for (let j = 0; j < p; j++) mu[j] += row[j];
    }
    for (let j = 0; j < p; j++) mu[j] /= m;

    const cov = zeros(p, p);
    const denom = Math.max(1, m - divisorOffset);
    for (let k = 0; k < m; k++) {
        const row = matrix[subsetIdx[k]];
        for (let a = 0; a < p; a++) {
            const da = row[a] - mu[a];
            for (let b = a; b < p; b++) {
                cov[a][b] += da * (row[b] - mu[b]);
            }
        }
    }
    for (let a = 0; a < p; a++) {
        for (let b = a; b < p; b++) {
            cov[a][b] /= denom;
            cov[b][a] = cov[a][b];
        }
    }
    return { mu, cov };
}

/**
 * Helper: Computes squared Mahalanobis distances D² for all rows given (mu, covInv).
 */
function computeSquaredDistances(matrix, mu, covInv) {
    const n = matrix.length;
    const p = mu.length;
    const d2 = new Float64Array(n);
    const diff = new Float64Array(p);

    for (let i = 0; i < n; i++) {
        const row = matrix[i];
        for (let j = 0; j < p; j++) diff[j] = row[j] - mu[j];
        let quad = 0;
        for (let a = 0; a < p; a++) {
            let tmp = 0;
            for (let b = 0; b < p; b++) tmp += covInv[a][b] * diff[b];
            quad += diff[a] * tmp;
        }
        d2[i] = Math.max(0, quad);
    }
    return d2;
}

/**
 * 9. Classical Multivariate Mahalanobis Distance (D²) on Listwise Complete Cases.
 * Exact parity with SPSS Regression/Explore Mahalanobis and R `stats::mahalanobis`.
 */
export function computeMahalanobisClassical(numericColumns, options = {}) {
    const { alpha = 0.001, rowLabels = null } = options;
    const p = numericColumns.length;
    const totalN = p > 0 ? numericColumns[0].values.length : 0;

    if (p < 2) {
        return { ok: false, reason: 'Mahalanobis Distance requires at least 2 numeric variables.' };
    }

    const completeRows = [];
    const matrix = [];
    for (let i = 0; i < totalN; i++) {
        let valid = true;
        const row = new Array(p);
        for (let j = 0; j < p; j++) {
            const v = numericColumns[j].values[i];
            if (!Number.isFinite(v)) { valid = false; break; }
            row[j] = v;
        }
        if (valid) {
            completeRows.push(i);
            matrix.push(row);
        }
    }

    const n = matrix.length;
    if (n <= p + 1) {
        return { ok: false, reason: `Insufficient listwise complete observations (n=${n}) for p=${p} variables.` };
    }

    const allIdx = Array.from({ length: n }, (_, i) => i);
    const { mu, cov } = computeMeanCovOnSubset(matrix, allIdx, 1);
    const covInv = invertMatrix(cov);
    if (!covInv || !covInv.every((r) => r.every(Number.isFinite))) {
        return { ok: false, reason: 'Sample covariance matrix is singular (collinear or constant variables).' };
    }

    const d2Arr = computeSquaredDistances(matrix, mu, covInv);
    const cutoffD2 = chiSquareQuantile(1 - alpha, p);
    const cutoffDist = Math.sqrt(cutoffD2);

    const cases = [];
    const flagged = [];
    for (let k = 0; k < n; k++) {
        const d2 = d2Arr[k];
        const dist = Math.sqrt(d2);
        const pVal = chiSquarePValue(d2, p);
        const isOutlier = d2 > cutoffD2;
        const origIdx = completeRows[k];
        const entry = {
            completePos: k,
            rowIdx: origIdx,
            rowNumber: origIdx + 1,
            caseLabel: rowLabels ? String(rowLabels[origIdx]) : String(origIdx + 1),
            d2,
            dist,
            pValue: pVal,
            isOutlier
        };
        cases.push(entry);
        if (isOutlier) flagged.push(entry);
    }

    return {
        ok: true,
        n,
        nExcluded: totalN - n,
        p,
        alpha,
        cutoffD2,
        cutoffDist,
        mu,
        cov,
        matrix,
        completeRows,
        cases,
        flaggedCount: flagged.length,
        flagged: flagged.sort((a, b) => b.d2 - a.d2)
    };
}

/**
 * 10. Robust Mahalanobis Distance via Fast-MCD (Rousseeuw & Van Driessen 1999)
 * Seeded C-steps with asymptotic chi-square consistency factor & 1-step reweighting.
 * Resistant to multivariate masking and swamping (parity with R `robustbase::covMcd`).
 */
export function computeRobustMcd(classicalResult, options = {}) {
    const {
        alphaSubset = 0.75, // subset proportion h/n in [0.5, 1.0] (R covMcd default 0.5 or 0.75)
        alphaCutoff = 0.001,
        nTrials = 60,
        seed = 202701,
        rowLabels = null
    } = options;

    if (!classicalResult || !classicalResult.ok) {
        return { ok: false, reason: classicalResult?.reason || 'Classical Mahalanobis prerequisite failed.' };
    }

    const { matrix, completeRows, n, p } = classicalResult;
    const minH = Math.floor((n + p + 1) / 2);
    const h = Math.max(minH, Math.min(n - 1, Math.floor(alphaSubset * n)));
    if (h <= p + 1 || n < p + 4) {
        return { ok: false, reason: `Sample size (n=${n}) too small for Robust Fast-MCD with p=${p}.` };
    }

    const rng = getRng(seed + n * 13 + p * 7);
    const idxPool = Array.from({ length: n }, (_, i) => i);

    const runCStep = (subsetIdx) => {
        const { mu, cov } = computeMeanCovOnSubset(matrix, subsetIdx, 1);
        const logDet = safeLogDetSPD(cov);
        if (!Number.isFinite(logDet)) return null;
        const covInv = invertMatrix(cov);
        if (!covInv) return null;
        const d2 = computeSquaredDistances(matrix, mu, covInv);
        const order = idxPool.slice().sort((a, b) => d2[a] - d2[b]);
        return { subset: order.slice(0, h), mu, cov, logDet };
    };

    const drawInitialSubset = () => {
        // Draw p + 1 distinct indices; expand if singular
        const chosen = [];
        const used = new Set();
        const target = Math.min(n, p + 1);
        let guard = 0;
        while (chosen.length < target && guard < n * 5) {
            const pick = Math.floor(rng() * n);
            if (!used.has(pick)) {
                used.add(pick);
                chosen.push(pick);
            }
            guard++;
        }
        // If singular, add random points until SPD
        let attempts = 0;
        while (chosen.length < h && attempts < 20) {
            const { cov } = computeMeanCovOnSubset(matrix, chosen, 1);
            if (Number.isFinite(safeLogDetSPD(cov))) break;
            const pick = Math.floor(rng() * n);
            if (!used.has(pick)) {
                used.add(pick);
                chosen.push(pick);
            }
            attempts++;
        }
        return chosen;
    };

    // Phase 1: nTrials random starts with 2 quick C-steps
    const candidates = [];
    for (let t = 0; t < nTrials; t++) {
        let curSub = drawInitialSubset();
        let state = runCStep(curSub);
        if (!state) continue;
        const step2 = runCStep(state.subset);
        if (step2) state = step2;
        candidates.push(state);
    }

    if (candidates.length === 0) {
        return { ok: false, reason: 'Fast-MCD could not locate a non-singular subset (severe collinearity or ties).' };
    }

    // Phase 2: Refine top 10 lowest-determinant candidates to convergence
    candidates.sort((a, b) => a.logDet - b.logDet);
    let best = candidates[0];
    const topK = Math.min(10, candidates.length);

    for (let c = 0; c < topK; c++) {
        let cur = candidates[c];
        for (let iter = 0; iter < 30; iter++) {
            const next = runCStep(cur.subset);
            if (!next) break;
            const improved = cur.logDet - next.logDet;
            cur = next;
            if (Math.abs(improved) < 1e-10) break;
        }
        if (cur.logDet < best.logDet) best = cur;
    }

    // Raw MCD consistency factor: c0 = (h/n) / F_{chi2(p+2)}(chi2_inv(h/n, p))
    const rawFrac = h / n;
    const qRaw = chiSquareQuantile(rawFrac, p);
    const cRaw = rawFrac / Math.max(1e-9, chiSquareCDF(qRaw, p + 2));
    const rawCovScaled = best.cov.map((row) => row.map((v) => v * cRaw));
    const rawInv = invertMatrix(rawCovScaled);
    if (!rawInv) {
        return { ok: false, reason: 'Robust MCD covariance matrix became singular after scaling.' };
    }
    const rawD2 = computeSquaredDistances(matrix, best.mu, rawInv);

    // 1-Step Reweighting (Rousseeuw & Van Driessen 1999, delta = 0.975)
    const reweightCut = chiSquareQuantile(0.975, p);
    const rwSubset = [];
    for (let i = 0; i < n; i++) {
        if (rawD2[i] <= reweightCut) rwSubset.push(i);
    }

    let finalMu = best.mu;
    let finalCov = rawCovScaled;
    if (rwSubset.length > p + 1) {
        const rw = computeMeanCovOnSubset(matrix, rwSubset, 1);
        const rwFrac = 0.975;
        const cRw = rwFrac / Math.max(1e-9, chiSquareCDF(reweightCut, p + 2));
        const rwCovScaled = rw.cov.map((row) => row.map((v) => v * cRw));
        if (Number.isFinite(safeLogDetSPD(rwCovScaled))) {
            finalMu = rw.mu;
            finalCov = rwCovScaled;
        }
    }

    const finalInv = invertMatrix(finalCov);
    if (!finalInv) {
        return { ok: false, reason: 'Final reweighted MCD covariance inversion failed.' };
    }

    const rd2Arr = computeSquaredDistances(matrix, finalMu, finalInv);
    const cutoffD2 = chiSquareQuantile(1 - alphaCutoff, p);
    const cutoffDist = Math.sqrt(cutoffD2);

    const cases = [];
    const flagged = [];
    for (let k = 0; k < n; k++) {
        const rd2 = rd2Arr[k];
        const rDist = Math.sqrt(rd2);
        const pVal = chiSquarePValue(rd2, p);
        const isOutlier = rd2 > cutoffD2;
        const origIdx = completeRows[k];
        const entry = {
            completePos: k,
            rowIdx: origIdx,
            rowNumber: origIdx + 1,
            caseLabel: rowLabels ? String(rowLabels[origIdx]) : String(origIdx + 1),
            rd2,
            rDist,
            pValue: pVal,
            isOutlier
        };
        cases.push(entry);
        if (isOutlier) flagged.push(entry);
    }

    return {
        ok: true,
        n,
        p,
        h,
        alphaSubset,
        alphaCutoff,
        reweightedCount: rwSubset.length,
        cutoffD2,
        cutoffDist,
        mu: finalMu,
        cov: finalCov,
        cases,
        flaggedCount: flagged.length,
        flagged: flagged.sort((a, b) => b.rd2 - a.rd2)
    };
}

/**
 * 11. Case-Level Consensus Outlier Roster
 * Aggregates flagged cases across univariate (IQR, Z, MAD) and multivariate (Mahalanobis, MCD) rules.
 */
export function buildConsensusOutlierRoster(univariateResults, classicalMahal, robustMcd, options = {}) {
    const {
        includeIqr = true,
        includeZ = true,
        includeMad = false,
        maxRows = 50,
        rowLabels = null
    } = options;

    const map = new Map();
    const getEntry = (rowIdx, caseLabel) => {
        if (!map.has(rowIdx)) {
            map.set(rowIdx, {
                rowIdx,
                rowNumber: rowIdx + 1,
                caseLabel: caseLabel || (rowLabels ? String(rowLabels[rowIdx]) : String(rowIdx + 1)),
                flags: [],
                variables: new Set(),
                maxSeverity: 0,
                primaryDetail: ''
            });
        }
        return map.get(rowIdx);
    };

    for (const u of univariateResults) {
        if (includeIqr) {
            for (const o of u.iqrExtreme) {
                const e = getEntry(o.rowIndex - 1, o.label);
                e.flags.push(`IQR-Ext(${u.varName})`);
                e.variables.add(u.varName);
                const sev = u.stats.iqr > 0 ? Math.abs(o.value - u.stats.median) / u.stats.iqr : 4;
                if (sev > e.maxSeverity) {
                    e.maxSeverity = sev;
                    e.primaryDetail = `${u.varName}=${o.value.toFixed(3)} (Extreme IQR)`;
                }
            }
            for (const o of u.iqrMild) {
                const e = getEntry(o.rowIndex - 1, o.label);
                e.flags.push(`IQR-Mild(${u.varName})`);
                e.variables.add(u.varName);
                const sev = u.stats.iqr > 0 ? Math.abs(o.value - u.stats.median) / u.stats.iqr : 2;
                if (sev > e.maxSeverity) {
                    e.maxSeverity = sev;
                    e.primaryDetail = `${u.varName}=${o.value.toFixed(3)} (Mild IQR)`;
                }
            }
        }
        if (includeZ) {
            for (const o of u.zOutliers) {
                const e = getEntry(o.rowIdx, o.caseLabel);
                e.flags.push(`Z(${u.varName})`);
                e.variables.add(u.varName);
                const sev = Math.abs(o.zScore);
                if (sev > e.maxSeverity) {
                    e.maxSeverity = sev;
                    e.primaryDetail = `${u.varName}=${o.value.toFixed(3)} (Z=${o.zScore.toFixed(2)})`;
                }
            }
        }
        if (includeMad) {
            for (const o of u.madOutliers) {
                const e = getEntry(o.rowIdx, o.caseLabel);
                e.flags.push(`MAD(${u.varName})`);
                e.variables.add(u.varName);
                const sev = Math.abs(o.modZ);
                if (sev > e.maxSeverity) {
                    e.maxSeverity = sev;
                    e.primaryDetail = `${u.varName}=${o.value.toFixed(3)} (M=${o.modZ.toFixed(2)})`;
                }
            }
        }
    }

    if (classicalMahal && classicalMahal.ok) {
        for (const c of classicalMahal.flagged) {
            const e = getEntry(c.rowIdx, c.caseLabel);
            e.flags.push('Mahalanobis D²');
            e.variables.add('[Multivariate]');
            const sev = c.dist;
            if (sev > e.maxSeverity) {
                e.maxSeverity = sev;
                e.primaryDetail = `D²=${c.d2.toFixed(2)} (p=${c.pValue < 0.001 ? '<.001' : c.pValue.toFixed(4)})`;
            }
        }
    }

    if (robustMcd && robustMcd.ok) {
        for (const c of robustMcd.flagged) {
            const e = getEntry(c.rowIdx, c.caseLabel);
            e.flags.push('Robust MCD');
            e.variables.add('[Multivariate]');
            const sev = c.rDist;
            if (sev > e.maxSeverity) {
                e.maxSeverity = sev;
                e.primaryDetail = `RD²=${c.rd2.toFixed(2)} (p=${c.pValue < 0.001 ? '<.001' : c.pValue.toFixed(4)})`;
            }
        }
    }

    const allFlagged = Array.from(map.values())
        .sort((a, b) => b.flags.length - a.flags.length || b.maxSeverity - a.maxSeverity || a.rowIdx - b.rowIdx);

    return {
        totalFlaggedCases: allFlagged.length,
        truncated: allFlagged.length > maxRows,
        rows: allFlagged.slice(0, maxRows).map((e) => ({
            rowNumber: e.rowNumber,
            caseLabel: e.caseLabel,
            flagCount: e.flags.length,
            variables: Array.from(e.variables).join(', '),
            methods: e.flags.join('; '),
            primaryDetail: e.primaryDetail
        }))
    };
}
