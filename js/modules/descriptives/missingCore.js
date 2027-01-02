/**
 * js/modules/descriptives/missingCore.js
 * Zero-DOM Missing Data Diagnostics & Imputation Engine for SAT (js-sync & js-worker safe)
 * Reusable across Descriptives (outlier-missing), Regression, Multivariate, SEM, and Utilities (data-transform).
 *
 * Parity targets:
 *   - SPSS Missing Value Analysis (MVA): Variable/Case Summary, Patterns, EM Algorithm,
 *     Little's MCAR Test (d², df, p), Separate Variance Welch's t-Tests
 *   - STATA misstable / mcartest & R naniar::mcar_test
 *   - Python missingno: Missingness Indicator Correlation Matrix
 */

import {
    zeros,
    transpose,
    matMul,
    invertMatrix
} from '../../core/math/linalg.js';

import {
    chiSquarePValue,
    studentTPValueTwoTailed
} from '../../core/math/distributions.js';

import {
    computeSummaryStats,
    computeCorrelationMatrix
} from '../../core/charts/vizMathCore.js';

/**
 * Checks whether a cell value is missing across both Numeric and String variables.
 */
export function isMissingCell(val, isNumeric = true) {
    if (val === null || val === undefined) return true;
    if (typeof val === 'string') {
        const t = val.trim();
        if (t === '' || t.toLowerCase() === 'na' || t.toLowerCase() === 'nan') return true;
        if (isNumeric) return !Number.isFinite(Number(t));
        return false;
    }
    if (typeof val === 'number') return !Number.isFinite(val);
    return false;
}

export function toFiniteNum(val) {
    if (val === null || val === undefined || val === '') return NaN;
    if (typeof val === 'number') return Number.isFinite(val) ? val : NaN;
    const n = Number(val);
    return Number.isFinite(n) ? n : NaN;
}

/**
 * Safe matrix inversion with tiny progressive diagonal ridge fallback for ill-conditioned sub-blocks.
 */
function safeInvertSPD(M) {
    const p = M.length;
    if (p === 0) return [];
    if (p === 1) {
        const d = M[0][0];
        return Math.abs(d) > 1e-12 ? [[1 / d]] : null;
    }
    const direct = invertMatrix(M);
    if (direct && direct.every((row) => row.every(Number.isFinite))) {
        return direct;
    }
    const traceAvg = M.reduce((s, row, i) => s + Math.abs(row[i]), 0) / p || 1;
    for (const eps of [1e-10, 1e-8, 1e-6, 1e-4]) {
        const reg = M.map((row, i) => row.map((v, j) => (i === j ? v + eps * traceAvg : v)));
        const inv = invertMatrix(reg);
        if (inv && inv.every((row) => row.every(Number.isFinite))) {
            return inv;
        }
    }
    return null;
}

/**
 * 1. Variable-Level & Case-Level Completeness Summary (accepts Numeric & String columns).
 * columnsSpec: [{ name, type, measure, rawValues, isNumeric }]
 */
export function computeMissingOverview(columnsSpec) {
    const k = columnsSpec.length;
    const nRows = k > 0 ? columnsSpec[0].rawValues.length : 0;

    // Build binary missing matrix: missMat[i][j] = true if row i, col j is missing
    const missMat = Array.from({ length: nRows }, () => new Array(k).fill(false));
    const varMissingCounts = new Array(k).fill(0);
    const caseMissingCounts = new Array(nRows).fill(0);
    let totalMissingCells = 0;

    for (let j = 0; j < k; j++) {
        const col = columnsSpec[j];
        const raw = col.rawValues;
        for (let i = 0; i < nRows; i++) {
            const miss = isMissingCell(raw[i], col.isNumeric);
            missMat[i][j] = miss;
            if (miss) {
                varMissingCounts[j]++;
                caseMissingCounts[i]++;
                totalMissingCells++;
            }
        }
    }

    const totalCells = nRows * k;
    let completeCases = 0;
    let partialCases = 0;
    let allMissingCases = 0;
    for (let i = 0; i < nRows; i++) {
        if (caseMissingCounts[i] === 0) completeCases++;
        else if (caseMissingCounts[i] === k) allMissingCases++;
        else partialCases++;
    }

    const variableSummaries = columnsSpec.map((col, j) => {
        const missN = varMissingCounts[j];
        const validN = nRows - missN;
        const missPct = nRows > 0 ? (missN / nRows) * 100 : 0;
        let stats = null;
        if (col.isNumeric) {
            const nums = col.rawValues.map(toFiniteNum);
            stats = computeSummaryStats(nums, 'r6');
        }
        return {
            name: col.name,
            type: col.type || (col.isNumeric ? 'Numeric' : 'String'),
            measure: col.measure || (col.isNumeric ? 'scale' : 'nominal'),
            isNumeric: col.isNumeric,
            totalN: nRows,
            validN,
            missingN: missN,
            missingPct: missPct,
            mean: stats ? stats.mean : NaN,
            sd: stats ? stats.sd : NaN,
            median: stats ? stats.median : NaN
        };
    });

    // Strict Monotone Check: sort variables by ascending missing count.
    // Pattern is monotone iff in every row, once a column is missing, all columns to its right are also missing.
    const sortedVarIdx = Array.from({ length: k }, (_, j) => j)
        .sort((a, b) => varMissingCounts[a] - varMissingCounts[b]);
    let isMonotone = true;
    let nonMonotoneCells = 0;
    for (let i = 0; i < nRows; i++) {
        let seenMissing = false;
        for (let pos = 0; pos < k; pos++) {
            const miss = missMat[i][sortedVarIdx[pos]];
            if (miss) {
                seenMissing = true;
            } else if (seenMissing) {
                isMonotone = false;
                nonMonotoneCells++;
            }
        }
    }

    const varsWithMissing = variableSummaries.filter((v) => v.missingN > 0).length;

    return {
        nRows,
        nVars: k,
        totalCells,
        totalMissingCells,
        totalMissingPct: totalCells > 0 ? (totalMissingCells / totalCells) * 100 : 0,
        completeCases,
        completeCasesPct: nRows > 0 ? (completeCases / nRows) * 100 : 0,
        partialCases,
        allMissingCases,
        varsWithMissing,
        isMonotone: totalMissingCells === 0 ? true : isMonotone,
        monotoneStatus: totalMissingCells === 0 ? 'Complete (No Missing)' : (isMonotone ? 'Monotone' : 'Non-Monotone (Arbitrary)'),
        nonMonotoneCells,
        variableSummaries,
        caseMissingCounts,
        missMat
    };
}

/**
 * 2. Missing Data Patterns Extraction (sorted by frequency descending, matching SPSS MVA & mice::md.pattern).
 */
export function computeMissingPatterns(overview, columnsSpec) {
    const { missMat, nRows, nVars } = overview;
    const map = new Map();

    for (let i = 0; i < nRows; i++) {
        const flags = missMat[i]; // true = missing
        const key = flags.map((m) => (m ? '0' : '1')).join(''); // 1 = observed, 0 = missing
        if (!map.has(key)) {
            map.set(key, {
                key,
                observedMask: flags.map((m) => !m),
                missingCount: flags.reduce((s, m) => s + (m ? 1 : 0), 0),
                observedCount: flags.reduce((s, m) => s + (m ? 0 : 1), 0),
                rowIndices: []
            });
        }
        map.get(key).rowIndices.push(i);
    }

    const patterns = Array.from(map.values())
        .sort((a, b) => b.rowIndices.length - a.rowIndices.length || a.missingCount - b.missingCount)
        .map((p, idx) => ({
            patternId: idx + 1,
            key: p.key,
            observedMask: p.observedMask,
            missingVars: p.missingCount,
            observedVars: p.observedCount,
            count: p.rowIndices.length,
            pct: nRows > 0 ? (p.rowIndices.length / nRows) * 100 : 0,
            rowIndices: p.rowIndices
        }));

    return {
        varNames: columnsSpec.map((c) => c.name),
        nVars,
        nRows,
        nPatterns: patterns.length,
        patterns
    };
}

/**
 * 3. Multivariate Normal EM Algorithm (Dempster, Laird & Rubin 1977)
 * Grouped by unique missing pattern for fast O(J * p^3 + N * p^2) execution.
 * Returns ML mean vector, ML covariance (divisor N), unbiased covariance (divisor N-1),
 * and full EM-imputed matrix (preserving observed values, filling missing with conditional expectation).
 */
export function runEmAlgorithm(numericMatrix, options = {}) {
    const {
        maxIter = 200,
        tol = 1e-6
    } = options;

    const totalN = numericMatrix.length;
    const p = totalN > 0 ? numericMatrix[0].length : 0;
    if (totalN === 0 || p === 0) {
        return { ok: false, error: 'Empty numeric matrix for EM estimation.' };
    }

    // Group active rows (at least 1 observed value) by missing pattern
    const patternMap = new Map();
    const activeRowIndices = [];

    for (let i = 0; i < totalN; i++) {
        const row = numericMatrix[i];
        const obsIdx = [];
        const misIdx = [];
        for (let j = 0; j < p; j++) {
            if (Number.isFinite(row[j])) obsIdx.push(j);
            else misIdx.push(j);
        }
        if (obsIdx.length === 0) continue; // Completely empty row excluded from EM (matches SPSS & naniar)
        activeRowIndices.push(i);
        const key = obsIdx.join(',');
        if (!patternMap.has(key)) {
            patternMap.set(key, { key, obsIdx, misIdx, rows: [] });
        }
        patternMap.get(key).rows.push(i);
    }

    const N = activeRowIndices.length;
    if (N <= p) {
        return { ok: false, error: `Insufficient active observations (N=${N}) relative to variables (p=${p}) for EM estimation.` };
    }

    // Initialize mu^(0) and diagonal Sigma^(0) from observed values per column
    const mu = new Array(p).fill(0);
    const sigma = zeros(p, p);

    for (let j = 0; j < p; j++) {
        let sum = 0, cnt = 0;
        for (const i of activeRowIndices) {
            const v = numericMatrix[i][j];
            if (Number.isFinite(v)) { sum += v; cnt++; }
        }
        if (cnt === 0) {
            return { ok: false, error: `Variable at index ${j + 1} has zero valid observations.` };
        }
        mu[j] = sum / cnt;
        let ss = 0;
        for (const i of activeRowIndices) {
            const v = numericMatrix[i][j];
            if (Number.isFinite(v)) {
                const d = v - mu[j];
                ss += d * d;
            }
        }
        sigma[j][j] = cnt > 1 ? Math.max(1e-8, ss / cnt) : 1.0;
    }

    const patterns = Array.from(patternMap.values());
    let converged = false;
    let iterations = 0;
    let maxDiff = Infinity;

    // EM Iteration Loop
    for (let iter = 1; iter <= maxIter; iter++) {
        iterations = iter;
        const sumX = new Array(p).fill(0);
        const sumXX = zeros(p, p);

        for (const pat of patterns) {
            const { obsIdx, misIdx, rows } = pat;
            const pO = obsIdx.length;
            const pM = misIdx.length;

            if (pM === 0) {
                for (const i of rows) {
                    const row = numericMatrix[i];
                    for (let a = 0; a < p; a++) {
                        sumX[a] += row[a];
                        for (let b = a; b < p; b++) {
                            sumXX[a][b] += row[a] * row[b];
                        }
                    }
                }
                continue;
            }

            // Build Sigma_oo, Sigma_mo, Sigma_mm
            const S_oo = Array.from({ length: pO }, (_, r) =>
                Array.from({ length: pO }, (_, c) => sigma[obsIdx[r]][obsIdx[c]])
            );
            const S_ooInv = safeInvertSPD(S_oo);
            if (!S_ooInv) {
                return { ok: false, error: 'Singular observed covariance submatrix during EM iteration.' };
            }

            const S_mo = Array.from({ length: pM }, (_, r) =>
                Array.from({ length: pO }, (_, c) => sigma[misIdx[r]][obsIdx[c]])
            );
            const B = matMul(S_mo, S_ooInv); // pM x pO
            const S_om = transpose(S_mo);    // pO x pM
            const B_Som = matMul(B, S_om);   // pM x pM

            // Conditional covariance C_mm = S_mm - B * S_om
            const C_mm = Array.from({ length: pM }, (_, r) =>
                Array.from({ length: pM }, (_, c) => sigma[misIdx[r]][misIdx[c]] - B_Som[r][c])
            );

            const mRows = rows.length;
            for (const i of rows) {
                const row = numericMatrix[i];
                const xHat = new Array(p);
                const diffO = new Array(pO);
                for (let r = 0; r < pO; r++) {
                    const colIdx = obsIdx[r];
                    xHat[colIdx] = row[colIdx];
                    diffO[r] = row[colIdx] - mu[colIdx];
                }
                for (let r = 0; r < pM; r++) {
                    let pred = mu[misIdx[r]];
                    for (let c = 0; c < pO; c++) pred += B[r][c] * diffO[c];
                    xHat[misIdx[r]] = pred;
                }
                for (let a = 0; a < p; a++) {
                    sumX[a] += xHat[a];
                    for (let b = a; b < p; b++) {
                        sumXX[a][b] += xHat[a] * xHat[b];
                    }
                }
            }

            // Add mRows * C_mm to the (M, M) block of sumXX
            for (let r = 0; r < pM; r++) {
                const a = misIdx[r];
                for (let c = 0; c < pM; c++) {
                    const b = misIdx[c];
                    if (b >= a) {
                        sumXX[a][b] += mRows * C_mm[r][c];
                    }
                }
            }
        }

        // M-step: new mu and new ML Sigma
        const nextMu = sumX.map((s) => s / N);
        const nextSigma = zeros(p, p);
        maxDiff = 0;

        for (let a = 0; a < p; a++) {
            const dMu = Math.abs(nextMu[a] - mu[a]);
            if (dMu > maxDiff) maxDiff = dMu;

            for (let b = a; b < p; b++) {
                let val = (sumXX[a][b] / N) - nextMu[a] * nextMu[b];
                if (a === b) val = Math.max(1e-10, val);
                nextSigma[a][b] = val;
                nextSigma[b][a] = val;
                const dS = Math.abs(val - sigma[a][b]);
                if (dS > maxDiff) maxDiff = dS;
            }
        }

        for (let a = 0; a < p; a++) {
            mu[a] = nextMu[a];
            for (let b = 0; b < p; b++) sigma[a][b] = nextSigma[a][b];
        }

        if (maxDiff < tol) {
            converged = true;
            break;
        }
    }

    // Build final EM-imputed matrix using converged mu & sigma
    const imputedMatrix = numericMatrix.map((row) => row.slice());
    for (const pat of patterns) {
        const { obsIdx, misIdx, rows } = pat;
        if (misIdx.length === 0) continue;
        const pO = obsIdx.length;
        const pM = misIdx.length;
        const S_oo = Array.from({ length: pO }, (_, r) =>
            Array.from({ length: pO }, (_, c) => sigma[obsIdx[r]][obsIdx[c]])
        );
        const S_ooInv = safeInvertSPD(S_oo);
        if (!S_ooInv) continue;
        const S_mo = Array.from({ length: pM }, (_, r) =>
            Array.from({ length: pO }, (_, c) => sigma[misIdx[r]][obsIdx[c]])
        );
        const B = matMul(S_mo, S_ooInv);

        for (const i of rows) {
            const row = numericMatrix[i];
            const diffO = obsIdx.map((c) => row[c] - mu[c]);
            for (let r = 0; r < pM; r++) {
                let pred = mu[misIdx[r]];
                for (let c = 0; c < pO; c++) pred += B[r][c] * diffO[c];
                imputedMatrix[i][misIdx[r]] = pred;
            }
        }
    }

    // Fill completely empty rows with EM mean vector
    for (let i = 0; i < totalN; i++) {
        if (numericMatrix[i].every((v) => !Number.isFinite(v))) {
            imputedMatrix[i] = mu.slice();
        }
    }

    // Unbiased covariance estimate (N / (N - 1)) * Sigma_ML (Little 1988 / SPSS MVA / naniar)
    const scaleUnbiased = N / (N - 1);
    const sigmaUnbiased = sigma.map((row) => row.map((v) => v * scaleUnbiased));

    return {
        ok: true,
        nActive: N,
        nTotal: totalN,
        nEmptyExcluded: totalN - N,
        p,
        mu,
        sigmaML: sigma,
        sigmaUnbiased,
        patterns,
        iterations,
        converged,
        maxDiff,
        imputedMatrix
    };
}

/**
 * 4. Little's MCAR Test (Little, 1988, JASA 83(404):1198–1202)
 * Exact parity with SPSS MVA, STATA `mcartest`, and R `naniar::mcar_test`.
 */
export function computeLittlesMcarTest(numericMatrix, options = {}) {
    const totalN = numericMatrix.length;
    const p = totalN > 0 ? numericMatrix[0].length : 0;

    if (p < 2) {
        return {
            ok: false,
            notApplicable: true,
            reason: "Little's MCAR test requires at least 2 numeric variables."
        };
    }

    // Check if there are any missing values among active rows
    let hasMissing = false;
    for (let i = 0; i < totalN; i++) {
        let obs = 0, mis = 0;
        for (let j = 0; j < p; j++) {
            if (Number.isFinite(numericMatrix[i][j])) obs++;
            else mis++;
        }
        if (obs > 0 && mis > 0) { hasMissing = true; break; }
    }

    if (!hasMissing) {
        return {
            ok: false,
            notApplicable: true,
            reason: "No partial missing values among selected numeric variables; Little's MCAR test is not required."
        };
    }

    const em = runEmAlgorithm(numericMatrix, options);
    if (!em.ok) {
        return { ok: false, notApplicable: false, reason: em.error };
    }

    const { mu, sigmaUnbiased, patterns } = em;
    let d2 = 0;
    let sumPj = 0;

    for (const pat of patterns) {
        const { obsIdx, rows } = pat;
        const mj = rows.length;
        const pj = obsIdx.length;
        if (pj === 0 || mj === 0) continue;
        sumPj += pj;

        // Pattern observed mean vector
        const yBar = new Array(pj).fill(0);
        for (const i of rows) {
            for (let r = 0; r < pj; r++) {
                yBar[r] += numericMatrix[i][obsIdx[r]];
            }
        }
        for (let r = 0; r < pj; r++) yBar[r] /= mj;

        const diff = obsIdx.map((colIdx, r) => yBar[r] - mu[colIdx]);
        const S_oo = Array.from({ length: pj }, (_, r) =>
            Array.from({ length: pj }, (_, c) => sigmaUnbiased[obsIdx[r]][obsIdx[c]])
        );
        const S_ooInv = safeInvertSPD(S_oo);
        if (!S_ooInv) {
            return { ok: false, notApplicable: false, reason: 'Singular covariance block encountered in Little\'s MCAR calculation.' };
        }

        let quad = 0;
        for (let r = 0; r < pj; r++) {
            let tmp = 0;
            for (let c = 0; c < pj; c++) tmp += S_ooInv[r][c] * diff[c];
            quad += diff[r] * tmp;
        }
        d2 += mj * Math.max(0, quad);
    }

    const df = sumPj - p;
    if (df <= 0) {
        return {
            ok: false,
            notApplicable: true,
            reason: `Degrees of freedom df = ${df} (insufficient distinct missingness patterns for Little's MCAR test).`
        };
    }

    const pValue = chiSquarePValue(d2, df);

    return {
        ok: true,
        notApplicable: false,
        chiSquare: d2,
        df,
        pValue,
        nPatterns: patterns.length,
        nActive: em.nActive,
        nEmptyExcluded: em.nEmptyExcluded,
        iterations: em.iterations,
        converged: em.converged,
        em
    };
}

/**
 * 5. Separate Variance Welch's t-Tests (SPSS MVA MAR Check).
 * For each variable with missing % >= minMissingPct, compares every other numeric variable
 * between Present vs. Missing groups using Welch's unequal-variance t-test.
 */
export function computeSeparateVarianceTTests(numericColumns, options = {}) {
    const { minMissingPct = 5.0 } = options;
    const k = numericColumns.length;
    const nRows = k > 0 ? numericColumns[0].values.length : 0;
    const results = [];

    for (let j = 0; j < k; j++) {
        const indCol = numericColumns[j];
        let missN = 0;
        for (let i = 0; i < nRows; i++) {
            if (!Number.isFinite(indCol.values[i])) missN++;
        }
        const missPct = nRows > 0 ? (missN / nRows) * 100 : 0;
        if (missPct < minMissingPct || missN < 2 || (nRows - missN) < 2) continue;

        for (let m = 0; m < k; m++) {
            if (m === j) continue;
            const target = numericColumns[m];
            const presVals = [];
            const missVals = [];
            for (let i = 0; i < nRows; i++) {
                const tv = target.values[i];
                if (!Number.isFinite(tv)) continue;
                if (Number.isFinite(indCol.values[i])) presVals.push(tv);
                else missVals.push(tv);
            }

            const n1 = presVals.length;
            const n2 = missVals.length;
            if (n1 < 2 || n2 < 2) continue;

            const st1 = computeSummaryStats(presVals, 'r6');
            const st2 = computeSummaryStats(missVals, 'r6');
            const v1 = st1.variance / n1;
            const v2 = st2.variance / n2;
            const se = Math.sqrt(v1 + v2);

            let tStat = NaN;
            let df = NaN;
            let pVal = NaN;
            if (se > 1e-12) {
                tStat = (st1.mean - st2.mean) / se;
                const num = (v1 + v2) * (v1 + v2);
                const den = (v1 * v1) / (n1 - 1) + (v2 * v2) / (n2 - 1);
                df = den > 1e-15 ? num / den : (n1 + n2 - 2);
                pVal = studentTPValueTwoTailed(tStat, df);
            }

            results.push({
                missingVar: indCol.name,
                missingPct: missPct,
                targetVar: target.name,
                nPresent: n1,
                meanPresent: st1.mean,
                sdPresent: st1.sd,
                nMissing: n2,
                meanMissing: st2.mean,
                sdMissing: st2.sd,
                tStat,
                df,
                pValue: pVal
            });
        }
    }

    return results;
}

/**
 * 6. Missingness Indicator Correlation Matrix (Binary 1=Missing, 0=Observed).
 * Only includes variables with 0 < missingN < nRows (non-zero variance).
 */
export function computeMissingnessCorrelation(overview, columnsSpec) {
    const { missMat, nRows, variableSummaries } = overview;
    const activeIndices = [];
    for (let j = 0; j < variableSummaries.length; j++) {
        const vs = variableSummaries[j];
        if (vs.missingN > 0 && vs.missingN < nRows) activeIndices.push(j);
    }
    if (activeIndices.length < 2) {
        return { ok: false, reason: 'At least 2 variables with partial missingness are required for Missingness Correlation.' };
    }

    const seriesList = activeIndices.map((j) => ({
        label: columnsSpec[j].name,
        values: Array.from({ length: nRows }, (_, i) => (missMat[i][j] ? 1 : 0))
    }));
    const corr = computeCorrelationMatrix(seriesList, 'pearson');
    return { ok: true, corrMatrix: corr };
}

/**
 * 7. Reusable Imputation Engine (directly importable by Utilities -> Data Transform & Compute).
 * Supports: 'mean' | 'median' | 'em'
 * Returns { columns: { [varName]: number[] }, imputedCounts: { [varName]: number }, emInfo }
 */
export function computeImputedSeries(numericColumns, method = 'mean', options = {}) {
    const k = numericColumns.length;
    const nRows = k > 0 ? numericColumns[0].values.length : 0;
    const outColumns = {};
    const imputedCounts = {};

    if (method === 'em' && k >= 2) {
        const mat = Array.from({ length: nRows }, (_, i) =>
            numericColumns.map((col) => col.values[i])
        );
        const em = options.precomputedEm || runEmAlgorithm(mat, options);
        if (em && em.ok) {
            for (let j = 0; j < k; j++) {
                const name = numericColumns[j].name;
                let cnt = 0;
                outColumns[name] = Array.from({ length: nRows }, (_, i) => {
                    const orig = numericColumns[j].values[i];
                    if (Number.isFinite(orig)) return orig;
                    cnt++;
                    return em.imputedMatrix[i][j];
                });
                imputedCounts[name] = cnt;
            }
            return { ok: true, method: 'em', columns: outColumns, imputedCounts, emInfo: em };
        }
    }

    // Univariate Mean or Median imputation (or fallback if EM fails)
    const effectiveMethod = method === 'median' ? 'median' : 'mean';
    for (let j = 0; j < k; j++) {
        const col = numericColumns[j];
        const st = computeSummaryStats(col.values, 'r6');
        const fillVal = effectiveMethod === 'median' ? st.median : st.mean;
        let cnt = 0;
        outColumns[col.name] = col.values.map((v) => {
            if (Number.isFinite(v)) return v;
            cnt++;
            return fillVal;
        });
        imputedCounts[col.name] = cnt;
    }

    return { ok: true, method: effectiveMethod, columns: outColumns, imputedCounts, emInfo: null };
}

/**
 * 8. Imputation Sensitivity Comparison (Read-Only Diagnostic Preview):
 * Compares Mean & SD across Listwise, Pairwise (Available), Mean, Median, and EM Imputation.
 */
export function computeImputationSensitivity(numericColumns, precomputedEm = null) {
    const k = numericColumns.length;
    const nRows = k > 0 ? numericColumns[0].values.length : 0;
    if (k === 0 || nRows === 0) return [];

    // Complete cases mask (listwise across selected numeric variables)
    const listwiseIdx = [];
    for (let i = 0; i < nRows; i++) {
        if (numericColumns.every((col) => Number.isFinite(col.values[i]))) {
            listwiseIdx.push(i);
        }
    }

    const impMean = computeImputedSeries(numericColumns, 'mean');
    const impMedian = computeImputedSeries(numericColumns, 'median');
    const impEm = k >= 2
        ? computeImputedSeries(numericColumns, 'em', { precomputedEm })
        : { ok: false, columns: {} };

    return numericColumns.map((col) => {
        const stPair = computeSummaryStats(col.values, 'r6');
        const stList = computeSummaryStats(listwiseIdx.map((i) => col.values[i]), 'r6');
        const stMean = computeSummaryStats(impMean.columns[col.name], 'r6');
        const stMed = computeSummaryStats(impMedian.columns[col.name], 'r6');
        const hasEm = impEm.ok && impEm.method === 'em' && Array.isArray(impEm.columns[col.name]);
        const stEm = hasEm ? computeSummaryStats(impEm.columns[col.name], 'r6') : null;

        return {
            variable: col.name,
            missingN: stPair.missing,
            listwiseN: stList.n,
            listwiseMean: stList.mean,
            listwiseSd: stList.sd,
            pairwiseN: stPair.n,
            pairwiseMean: stPair.mean,
            pairwiseSd: stPair.sd,
            meanImpMean: stMean.mean,
            meanImpSd: stMean.sd,
            medianImpMean: stMed.mean,
            medianImpSd: stMed.sd,
            emImpMean: stEm ? stEm.mean : NaN,
            emImpSd: stEm ? stEm.sd : NaN
        };
    });
}
