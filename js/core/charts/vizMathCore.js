/**
 * js/core/charts/vizMathCore.js
 * Shared Statistical Graphics Math Engine for SAT (Zero-DOM, js-sync & js-worker safe)
 * Reuses js/core/math/linalg.js and js/core/math/distributions.js.
 * Provides: Univariate & Panel-Aware Transforms, Descriptives, Histogram Binning,
 * KDE, Tukey/SPSS Boxplot, ECDF + DKW Band, Q-Q & P-P + Envelopes,
 * Parametric Curve Fits (CI/PI + domain drop tracking), Moving Averages,
 * LOESS/LOWESS, Exact O(T) Hodrick-Prescott Filter, Bivariate Confidence Ellipse,
 * Correlation Matrix, Group Intervals, Seasonal Subseries.
 */

import {
    transpose,
    matMul,
    matVecMul,
    solveLinear,
    invertMatrix,
    olsSolveQR
} from '../math/linalg.js';

import {
    normalPDF,
    normalCDF,
    normalQuantile,
    studentTQuantile,
    studentTPValueTwoTailed,
    chiSquareQuantile,
    fPValue
} from '../math/distributions.js';

/**
 * Safely extracts beta vector from olsSolveQR or falls back to normal equations via solveLinear.
 */
function safeOlsBeta(X, y) {
    try {
        const res = olsSolveQR(X, y);
        if (Array.isArray(res) && res.length === X[0].length && res.every(Number.isFinite)) {
            return res;
        }
        const cand = res?.beta || res?.coefficients || res?.coef || res?.x;
        if (Array.isArray(cand) && cand.length === X[0].length && cand.every(Number.isFinite)) {
            return cand;
        }
    } catch (_) {
        // Fallback below
    }
    const Xt = transpose(X);
    const XtX = matMul(Xt, X);
    const Xty = matVecMul(Xt, y);
    return solveLinear(XtX, Xty);
}

/**
 * Filters finite numeric values.
 */
export function filterFinite(arr) {
    const out = [];
    for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        if (typeof v === 'number' && Number.isFinite(v)) out.push(v);
    }
    return out;
}

/**
 * Quantile calculation supporting:
 *  - 'r6' / 'spss' (Weibull / SPSS HAVERAGE / Minitab): h = (n + 1) * p
 *  - 'r7' (R default / Excel INC / NumPy): h = 1 + (n - 1) * p
 *  - 'tukey' (Tukey hinges for exact EViews/Tukey boxplot)
 */
export function computeQuantile(sorted, p, method = 'r6') {
    const n = sorted.length;
    if (n === 0) return NaN;
    if (n === 1) return sorted[0];
    const clampedP = Math.max(0, Math.min(1, p));

    if (method === 'tukey' && (Math.abs(clampedP - 0.25) < 1e-9 || Math.abs(clampedP - 0.75) < 1e-9)) {
        const mid = Math.floor((n + 1) / 2);
        const half = clampedP < 0.5 ? sorted.slice(0, mid) : sorted.slice(n - mid);
        return computeQuantile(half, 0.5, 'r7');
    }

    let pos;
    if (method === 'r7') {
        pos = clampedP * (n - 1);
    } else {
        // SPSS / Minitab / R Type 6
        pos = clampedP * (n + 1) - 1;
    }

    if (pos <= 0) return sorted[0];
    if (pos >= n - 1) return sorted[n - 1];
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    const frac = pos - lo;
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

/**
 * Comprehensive descriptive summary aligned with SPSS/EViews/JASP/R.
 * Returns NaN for sample variance/SD/SE when n <= 1.
 */
export function computeSummaryStats(rawValues, quantileMethod = 'r6') {
    const totalN = rawValues.length;
    const valid = filterFinite(rawValues);
    const n = valid.length;
    const missing = totalN - n;

    if (n === 0) {
        return {
            totalN, n: 0, missing,
            mean: NaN, sd: NaN, variance: NaN, se: NaN,
            min: NaN, q1: NaN, median: NaN, q3: NaN, max: NaN, iqr: NaN,
            skewness: NaN, kurtosis: NaN, ci95Low: NaN, ci95High: NaN
        };
    }

    const sorted = valid.slice().sort((a, b) => a - b);
    let sum = 0;
    for (let i = 0; i < n; i++) sum += valid[i];
    const mean = sum / n;

    let m2 = 0, m3 = 0, m4 = 0;
    for (let i = 0; i < n; i++) {
        const d = valid[i] - mean;
        const d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }

    const variance = n > 1 ? m2 / (n - 1) : NaN;
    const sd = n > 1 ? Math.sqrt(variance) : NaN;
    const se = n > 1 ? sd / Math.sqrt(n) : NaN;

    // SPSS / Excel unbiased G1 skewness & G2 excess kurtosis
    let skewness = NaN;
    if (n >= 3 && Number.isFinite(sd) && sd > 0) {
        skewness = (n / ((n - 1) * (n - 2))) * (m3 / Math.pow(sd, 3));
    }
    let kurtosis = NaN;
    if (n >= 4 && Number.isFinite(sd) && sd > 0) {
        const term1 = (n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3)) * (m4 / Math.pow(sd, 4));
        const term2 = (3 * (n - 1) * (n - 1)) / ((n - 2) * (n - 3));
        kurtosis = term1 - term2;
    }

    const q1 = computeQuantile(sorted, 0.25, quantileMethod);
    const median = computeQuantile(sorted, 0.50, quantileMethod);
    const q3 = computeQuantile(sorted, 0.75, quantileMethod);
    const iqr = q3 - q1;

    let ci95Low = NaN;
    let ci95High = NaN;
    if (n >= 2 && Number.isFinite(se)) {
        const tCrit = studentTQuantile(0.975, n - 1);
        ci95Low = mean - tCrit * se;
        ci95High = mean + tCrit * se;
    }

    return {
        totalN, n, missing,
        mean, sd, variance, se,
        min: sorted[0], q1, median, q3, max: sorted[n - 1], iqr,
        skewness, kurtosis, ci95Low, ci95High
    };
}

/**
 * Non-destructive EViews-style series transformation (Univariate).
 * Preserves array length using null for undefined/lost lead positions.
 */
export function applySeriesTransform(values, transformType = 'level', options = {}) {
    const { seasonalPeriod = 4 } = options;
    const n = values.length;
    const out = new Array(n).fill(null);
    let droppedNonPositive = 0;

    if (transformType === 'level' || !transformType) {
        for (let i = 0; i < n; i++) {
            out[i] = Number.isFinite(values[i]) ? values[i] : null;
        }
        return { values: out, labelSuffix: '', droppedNonPositive };
    }

    if (transformType === 'ln') {
        for (let i = 0; i < n; i++) {
            if (Number.isFinite(values[i])) {
                if (values[i] > 0) out[i] = Math.log(values[i]);
                else droppedNonPositive++;
            }
        }
        return { values: out, labelSuffix: ' (ln)', droppedNonPositive };
    }

    if (transformType === 'd1') {
        for (let i = 1; i < n; i++) {
            if (Number.isFinite(values[i]) && Number.isFinite(values[i - 1])) {
                out[i] = values[i] - values[i - 1];
            }
        }
        return { values: out, labelSuffix: ' (Δ)', droppedNonPositive };
    }

    if (transformType === 'd2') {
        for (let i = 2; i < n; i++) {
            if (Number.isFinite(values[i]) && Number.isFinite(values[i - 1]) && Number.isFinite(values[i - 2])) {
                out[i] = (values[i] - values[i - 1]) - (values[i - 1] - values[i - 2]);
            }
        }
        return { values: out, labelSuffix: ' (Δ²)', droppedNonPositive };
    }

    if (transformType === 'ds') {
        const s = Math.max(1, Math.round(seasonalPeriod));
        for (let i = s; i < n; i++) {
            if (Number.isFinite(values[i]) && Number.isFinite(values[i - s])) {
                out[i] = values[i] - values[i - s];
            }
        }
        return { values: out, labelSuffix: ` (Δ${s})`, droppedNonPositive };
    }

    if (transformType === 'pct') {
        for (let i = 1; i < n; i++) {
            if (Number.isFinite(values[i]) && Number.isFinite(values[i - 1]) && Math.abs(values[i - 1]) > 1e-12) {
                out[i] = 100 * (values[i] - values[i - 1]) / Math.abs(values[i - 1]);
            }
        }
        return { values: out, labelSuffix: ' (% Δ)', droppedNonPositive };
    }

    if (transformType === 'yoy') {
        const s = Math.max(1, Math.round(seasonalPeriod));
        for (let i = s; i < n; i++) {
            if (Number.isFinite(values[i]) && Number.isFinite(values[i - s]) && Math.abs(values[i - s]) > 1e-12) {
                out[i] = 100 * (values[i] - values[i - s]) / Math.abs(values[i - s]);
            }
        }
        return { values: out, labelSuffix: ` (YoY s=${s} %)`, droppedNonPositive };
    }

    if (transformType === 'index100') {
        let baseVal = null;
        for (let i = 0; i < n; i++) {
            if (Number.isFinite(values[i]) && Math.abs(values[i]) > 1e-12) {
                baseVal = values[i];
                break;
            }
        }
        if (baseVal !== null) {
            for (let i = 0; i < n; i++) {
                if (Number.isFinite(values[i])) out[i] = 100 * (values[i] / baseVal);
            }
        }
        return { values: out, labelSuffix: ' (Idx=100)', droppedNonPositive };
    }

    if (transformType === 'zscore') {
        const stats = computeSummaryStats(values);
        if (Number.isFinite(stats.sd) && stats.sd > 0) {
            for (let i = 0; i < n; i++) {
                if (Number.isFinite(values[i])) out[i] = (values[i] - stats.mean) / stats.sd;
            }
        }
        return { values: out, labelSuffix: ' (Z)', droppedNonPositive };
    }

    return { values: values.slice(), labelSuffix: '', droppedNonPositive };
}

/**
 * Panel-Aware Series Transformation.
 * For lag/base-dependent transforms (d1, d2, ds, pct, yoy, index100), executes strictly
 * within each entity group in chronological order (timeOrder) to prevent cross-entity leakage.
 * Pointwise/global transforms (level, ln, zscore) delegate directly to applySeriesTransform.
 */
export function applyPanelSeriesTransform(values, entityIds, transformType = 'level', options = {}) {
    const n = values.length;
    const isLagOrBase = ['d1', 'd2', 'ds', 'pct', 'yoy', 'index100'].includes(transformType);

    if (!isLagOrBase || !Array.isArray(entityIds) || entityIds.length !== n) {
        return {
            ...applySeriesTransform(values, transformType, options),
            panelAware: false,
            entityCount: 0
        };
    }

    const timeOrder = (Array.isArray(options.timeOrder) && options.timeOrder.length === n)
        ? options.timeOrder
        : Array.from({ length: n }, (_, i) => i);

    const buckets = new Map();
    for (let p = 0; p < n; p++) {
        const idx = timeOrder[p];
        const key = String(entityIds[idx] ?? '(Missing)');
        if (!buckets.has(key)) buckets.set(key, []);
        buckets.get(key).push(idx);
    }

    const out = new Array(n).fill(null);
    let labelSuffix = '';
    let droppedNonPositive = 0;

    for (const idxList of buckets.values()) {
        const subVals = idxList.map((i) => values[i]);
        const tr = applySeriesTransform(subVals, transformType, options);
        labelSuffix = tr.labelSuffix;
        droppedNonPositive += tr.droppedNonPositive;
        for (let k = 0; k < idxList.length; k++) {
            out[idxList[k]] = tr.values[k];
        }
    }

    return {
        values: out,
        labelSuffix,
        droppedNonPositive,
        panelAware: true,
        entityCount: buckets.size
    };
}

/**
 * Histogram Binning (Sturges, Scott, Freedman-Diaconis, Sqrt, or Fixed Bins).
 */
export function computeHistogramBins(rawValues, options = {}) {
    const {
        rule = 'fd',        // 'fd' | 'scott' | 'sturges' | 'sqrt' | 'fixed'
        customBins = 12,
        yMode = 'frequency' // 'frequency' | 'density' | 'percent'
    } = options;

    const vals = filterFinite(rawValues);
    const n = vals.length;
    if (n === 0) return { bins: [], binWidth: 0, min: 0, max: 0, n: 0, ruleUsed: rule };

    const stats = computeSummaryStats(vals, 'r7');
    const minV = stats.min;
    const maxV = stats.max;
    const range = maxV - minV;

    if (range <= 1e-12) {
        const bw = Math.abs(minV) > 0 ? Math.abs(minV) * 0.1 : 1;
        return {
            bins: [{
                x0: minV - bw / 2,
                x1: minV + bw / 2,
                mid: minV,
                count: n,
                density: 1 / bw,
                percent: 100,
                value: yMode === 'density' ? 1 / bw : (yMode === 'percent' ? 100 : n)
            }],
            binWidth: bw,
            min: minV - bw / 2,
            max: minV + bw / 2,
            n,
            ruleUsed: 'constant'
        };
    }

    let k;
    let ruleUsed = rule;
    if (rule === 'fixed') {
        k = Math.max(2, Math.min(100, Math.round(customBins || 12)));
    } else if (rule === 'sturges') {
        k = Math.ceil(Math.log2(n) + 1);
    } else if (rule === 'sqrt') {
        k = Math.ceil(Math.sqrt(n));
    } else if (rule === 'scott') {
        const h = Number.isFinite(stats.sd) && stats.sd > 0 ? 3.49 * stats.sd * Math.pow(n, -1 / 3) : 0;
        k = h > 0 ? Math.ceil(range / h) : Math.ceil(Math.log2(n) + 1);
    } else {
        // Freedman-Diaconis with Scott/Sturges fallback when IQR === 0
        if (stats.iqr > 0) {
            const h = 2 * stats.iqr * Math.pow(n, -1 / 3);
            k = Math.ceil(range / h);
        } else if (Number.isFinite(stats.sd) && stats.sd > 0) {
            const h = 3.49 * stats.sd * Math.pow(n, -1 / 3);
            k = Math.ceil(range / h);
            ruleUsed = 'scott (IQR=0 fallback)';
        } else {
            k = Math.ceil(Math.log2(n) + 1);
            ruleUsed = 'sturges';
        }
    }

    k = Math.max(3, Math.min(60, k));
    const binWidth = range / k;
    const counts = new Array(k).fill(0);

    for (let i = 0; i < n; i++) {
        let idx = Math.floor((vals[i] - minV) / binWidth);
        if (idx >= k) idx = k - 1;
        if (idx < 0) idx = 0;
        counts[idx]++;
    }

    const bins = counts.map((count, i) => {
        const x0 = minV + i * binWidth;
        const x1 = x0 + binWidth;
        const density = count / (n * binWidth);
        const percent = (count / n) * 100;
        const value = yMode === 'density' ? density : (yMode === 'percent' ? percent : count);
        return { x0, x1, mid: (x0 + x1) / 2, count, density, percent, value };
    });

    return { bins, binWidth, min: minV, max: maxV, n, ruleUsed };
}

/**
 * Kernel Density Estimation (Gaussian / Epanechnikov) with Silverman's Rule of Thumb (R bw.nrd0).
 */
export function computeKDE(rawValues, options = {}) {
    const {
        kernel = 'gaussian', // 'gaussian' | 'epanechnikov'
        bandwidthMultiplier = 1.0,
        customBandwidth = null,
        gridPoints = 160
    } = options;

    const vals = filterFinite(rawValues);
    const n = vals.length;
    if (n < 2) return { points: [], bandwidth: NaN, kernel, n };

    const stats = computeSummaryStats(vals, 'r7');
    const iqrScale = stats.iqr > 0 ? stats.iqr / 1.34 : stats.sd;
    const sigma = Math.min(stats.sd, iqrScale) || stats.sd;
    if (!Number.isFinite(sigma) || !(sigma > 0)) return { points: [], bandwidth: NaN, kernel, n };

    // R bw.nrd0 / Silverman's rule
    const silverman = 0.9 * sigma * Math.pow(n, -0.2);
    const h = (Number.isFinite(customBandwidth) && customBandwidth > 0)
        ? customBandwidth
        : Math.max(1e-9, silverman * (bandwidthMultiplier || 1.0));

    const pad = kernel === 'epanechnikov' ? h * 1.2 : h * 3.0;
    const xMin = stats.min - pad;
    const xMax = stats.max + pad;
    const step = (xMax - xMin) / (gridPoints - 1);
    const points = [];

    for (let g = 0; g < gridPoints; g++) {
        const x = xMin + g * step;
        let sum = 0;
        if (kernel === 'epanechnikov') {
            for (let i = 0; i < n; i++) {
                const u = (x - vals[i]) / h;
                if (Math.abs(u) <= 1) sum += 0.75 * (1 - u * u);
            }
        } else {
            for (let i = 0; i < n; i++) {
                sum += normalPDF((x - vals[i]) / h);
            }
        }
        points.push({ x, y: sum / (n * h) });
    }

    return { points, bandwidth: h, kernel, n, min: xMin, max: xMax };
}

/**
 * Boxplot & Outlier Statistics (Tukey/SPSS fences 1.5*IQR & 3.0*IQR, Notched CI).
 */
export function computeBoxplotStats(rawValues, options = {}) {
    const {
        quantileMethod = 'r6', // 'r6' (SPSS/Minitab) | 'r7' (R) | 'tukey' (EViews)
        rowLabels = null
    } = options;

    const indexed = [];
    for (let i = 0; i < rawValues.length; i++) {
        const v = rawValues[i];
        if (typeof v === 'number' && Number.isFinite(v)) {
            indexed.push({ value: v, rowIndex: i + 1, label: rowLabels ? rowLabels[i] : String(i + 1) });
        }
    }
    const n = indexed.length;
    if (n === 0) return null;

    indexed.sort((a, b) => a.value - b.value);
    const sorted = indexed.map((d) => d.value);
    const stats = computeSummaryStats(sorted, quantileMethod);
    const { q1, median, q3, iqr, mean, sd } = stats;

    const lowerFence15 = q1 - 1.5 * iqr;
    const upperFence15 = q3 + 1.5 * iqr;
    const lowerFence30 = q1 - 3.0 * iqr;
    const upperFence30 = q3 + 3.0 * iqr;

    let whiskerLow = sorted[0];
    for (let i = 0; i < n; i++) {
        if (sorted[i] >= lowerFence15) {
            whiskerLow = sorted[i];
            break;
        }
    }
    let whiskerHigh = sorted[n - 1];
    for (let i = n - 1; i >= 0; i--) {
        if (sorted[i] <= upperFence15) {
            whiskerHigh = sorted[i];
            break;
        }
    }

    const mildOutliers = [];
    const extremeOutliers = [];
    for (const item of indexed) {
        if (item.value < lowerFence30 || item.value > upperFence30) {
            extremeOutliers.push(item);
        } else if (item.value < lowerFence15 || item.value > upperFence15) {
            mildOutliers.push(item);
        }
    }

    // McGill, Tukey & Larsen (1978) Notch 95% CI
    const notchDelta = 1.58 * iqr / Math.sqrt(n);

    return {
        n,
        min: sorted[0],
        max: sorted[n - 1],
        q1,
        median,
        q3,
        iqr,
        mean,
        sd,
        whiskerLow,
        whiskerHigh,
        notchLow: median - notchDelta,
        notchHigh: median + notchDelta,
        mildOutliers,
        extremeOutliers,
        allOutliers: [...mildOutliers, ...extremeOutliers],
        values: sorted
    };
}

/**
 * Empirical CDF with 95% Dvoretzky-Kiefer-Wolfowitz (DKW) confidence band.
 */
export function computeECDF(rawValues, alpha = 0.05) {
    const vals = filterFinite(rawValues).sort((a, b) => a - b);
    const n = vals.length;
    if (n === 0) return { points: [], epsilon: 0, n: 0 };

    const eps = Math.sqrt(Math.log(2 / alpha) / (2 * n));
    const points = [];
    for (let i = 0; i < n; i++) {
        if (i < n - 1 && vals[i] === vals[i + 1]) continue;
        const f = (i + 1) / n;
        points.push({
            x: vals[i],
            y: f,
            ciLow: Math.max(0, f - eps),
            ciHigh: Math.min(1, f + eps)
        });
    }
    return { points, epsilon: eps, n };
}

/**
 * Normal Q-Q and P-P coordinates with Blom/Rankit/Hazen plotting positions,
 * R/JASP Q1-Q3 reference line, and 95% pointwise confidence envelope.
 */
export function computeQQPPPoints(rawValues, options = {}) {
    const {
        positionMethod = 'blom', // 'blom' (SPSS/R default) | 'rankit' | 'hazen'
        alpha = 0.05
    } = options;

    const vals = filterFinite(rawValues).sort((a, b) => a - b);
    const n = vals.length;
    if (n < 3) return null;

    const stats = computeSummaryStats(vals, 'r7');
    const zAlpha = normalQuantile(1 - alpha / 2);

    const z25 = normalQuantile(0.25);
    const z75 = normalQuantile(0.75);
    const slope = (stats.q3 - stats.q1) / (z75 - z25);
    const intercept = stats.q1 - slope * z25;

    const qqPoints = [];
    const ppPoints = [];

    for (let i = 0; i < n; i++) {
        const rank = i + 1;
        let p;
        if (positionMethod === 'hazen') p = (rank - 0.5) / n;
        else if (positionMethod === 'rankit') p = rank / (n + 1);
        else p = (rank - 0.375) / (n + 0.25);

        const zTheo = normalQuantile(p);
        const yExpected = intercept + slope * zTheo;
        const pdf = Math.max(1e-8, normalPDF(zTheo));
        const se = (slope / pdf) * Math.sqrt((p * (1 - p)) / n);

        qqPoints.push({
            theo: zTheo,
            obs: vals[i],
            lineY: yExpected,
            ciLow: yExpected - zAlpha * se,
            ciHigh: yExpected + zAlpha * se
        });

        const zStd = Number.isFinite(stats.sd) && stats.sd > 0 ? (vals[i] - stats.mean) / stats.sd : 0;
        ppPoints.push({
            empProb: p,
            theoProb: normalCDF(zStd)
        });
    }

    return {
        n,
        mean: stats.mean,
        sd: stats.sd,
        slope,
        intercept,
        qqPoints,
        ppPoints
    };
}

/**
 * Parametric Trend & Curve Fit (Linear, Quadratic, Cubic, Logarithmic, Exponential, Power)
 * with exact OLS QR/Linear Algebra, R², Adj. R², RMSE, F-test, pointwise 95% CI & PI bands,
 * and explicit domain drop tracking (droppedDomainCount).
 */
export function fitParametricTrend(xRaw, yRaw, modelType = 'linear', options = {}) {
    const {
        confLevel = 0.95,
        gridPoints = 120
    } = options;

    let finitePairs = 0;
    const pairs = [];
    const len = Math.min(xRaw.length, yRaw.length);
    for (let i = 0; i < len; i++) {
        const xv = xRaw[i];
        const yv = yRaw[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
        finitePairs++;
        if ((modelType === 'logarithmic' || modelType === 'power') && xv <= 0) continue;
        if ((modelType === 'exponential' || modelType === 'power') && yv <= 0) continue;
        pairs.push({ x: xv, y: yv });
    }

    const n = pairs.length;
    const droppedDomainCount = finitePairs - n;
    const pCount = modelType === 'cubic' ? 4 : (modelType === 'quadratic' ? 3 : 2);
    if (n <= pCount) {
        return {
            ok: false,
            modelType,
            n,
            finitePairs,
            droppedDomainCount,
            error: `Insufficient valid observations (n=${n}${droppedDomainCount > 0 ? `, ${droppedDomainCount} dropped for ≤ 0 domain` : ''}) for ${modelType} fit.`
        };
    }

    const buildRow = (x) => {
        switch (modelType) {
            case 'quadratic': return [1, x, x * x];
            case 'cubic': return [1, x, x * x, x * x * x];
            case 'logarithmic': return [1, Math.log(x)];
            case 'exponential': return [1, x];
            case 'power': return [1, Math.log(x)];
            case 'linear':
            default: return [1, x];
        }
    };

    const isLogY = modelType === 'exponential' || modelType === 'power';
    const X = pairs.map((pt) => buildRow(pt.x));
    const yEst = pairs.map((pt) => (isLogY ? Math.log(pt.y) : pt.y));

    const beta = safeOlsBeta(X, yEst);
    if (!beta || !beta.every(Number.isFinite)) {
        return { ok: false, modelType, n, finitePairs, droppedDomainCount, error: `Singular design matrix for ${modelType} trend fit.` };
    }

    const XtX = matMul(transpose(X), X);
    const XtXInv = invertMatrix(XtX);
    if (!XtXInv) {
        return { ok: false, modelType, n, finitePairs, droppedDomainCount, error: `Unable to invert X'X for ${modelType} covariance matrix.` };
    }

    const dfReg = pCount - 1;
    const dfRes = n - pCount;

    let yMean = 0;
    for (let i = 0; i < n; i++) yMean += yEst[i];
    yMean /= n;

    let sse = 0, sst = 0, sseOrig = 0;
    for (let i = 0; i < n; i++) {
        let yhat = 0;
        for (let j = 0; j < pCount; j++) yhat += X[i][j] * beta[j];
        const res = yEst[i] - yhat;
        sse += res * res;
        sst += (yEst[i] - yMean) * (yEst[i] - yMean);

        const yOrigHat = isLogY ? Math.exp(yhat) : yhat;
        const eOrig = pairs[i].y - yOrigHat;
        sseOrig += eOrig * eOrig;
    }

    const mse = sse / dfRes;
    const rmseEst = Math.sqrt(mse);
    const rmseOrig = Math.sqrt(sseOrig / dfRes);
    const r2 = sst > 1e-15 ? Math.max(0, 1 - sse / sst) : 0;
    const adjR2 = 1 - ((1 - r2) * (n - 1)) / dfRes;
    const msr = Math.max(0, (sst - sse) / dfReg);
    const fStat = mse > 1e-15 ? msr / mse : NaN;
    const fPVal = Number.isFinite(fStat) ? fPValue(fStat, dfReg, dfRes) : NaN;
    const tCrit = studentTQuantile(1 - (1 - confLevel) / 2, dfRes);

    const paramNames = {
        linear: ['Intercept (b0)', 'Slope (b1)'],
        quadratic: ['Intercept (b0)', 'Linear (b1)', 'Quadratic (b2)'],
        cubic: ['Intercept (b0)', 'Linear (b1)', 'Quadratic (b2)', 'Cubic (b3)'],
        logarithmic: ['Intercept (b0)', 'ln(X) (b1)'],
        exponential: ['ln(b0)', 'Growth Rate (b1)'],
        power: ['ln(b0)', 'Elasticity (b1)']
    }[modelType] || ['b0', 'b1'];

    const coefficients = beta.map((b, j) => {
        const se = Math.sqrt(Math.max(0, mse * XtXInv[j][j]));
        const t = se > 1e-15 ? b / se : NaN;
        const p = Number.isFinite(t) ? studentTPValueTwoTailed(t, dfRes) : NaN;
        return { name: paramNames[j] || `b${j}`, estimate: b, se, t, p };
    });

    let xMin = Infinity, xMax = -Infinity;
    for (const pt of pairs) {
        if (pt.x < xMin) xMin = pt.x;
        if (pt.x > xMax) xMax = pt.x;
    }
    const curvePoints = [];
    const span = xMax - xMin;
    for (let g = 0; g < gridPoints; g++) {
        const xg = span > 0 ? xMin + (g / (gridPoints - 1)) * span : xMin;
        if ((modelType === 'logarithmic' || modelType === 'power') && xg <= 0) continue;
        const row = buildRow(xg);
        let yHatEst = 0;
        for (let j = 0; j < pCount; j++) yHatEst += row[j] * beta[j];

        let h0 = 0;
        for (let r = 0; r < pCount; r++) {
            let tmp = 0;
            for (let c = 0; c < pCount; c++) tmp += XtXInv[r][c] * row[c];
            h0 += row[r] * tmp;
        }
        h0 = Math.max(0, h0);
        const seCi = rmseEst * Math.sqrt(h0);
        const sePi = rmseEst * Math.sqrt(1 + h0);

        const yVal = isLogY ? Math.exp(yHatEst) : yHatEst;
        const ciLow = isLogY ? Math.exp(yHatEst - tCrit * seCi) : yHatEst - tCrit * seCi;
        const ciHigh = isLogY ? Math.exp(yHatEst + tCrit * seCi) : yHatEst + tCrit * seCi;
        const piLow = isLogY ? Math.exp(yHatEst - tCrit * sePi) : yHatEst - tCrit * sePi;
        const piHigh = isLogY ? Math.exp(yHatEst + tCrit * sePi) : yHatEst + tCrit * sePi;

        curvePoints.push({ x: xg, y: yVal, ciLow, ciHigh, piLow, piHigh });
    }

    const f3 = (v) => (Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : v.toFixed(3));
    const signStr = (v) => (v >= 0 ? ` + ${f3(v)}` : ` - ${f3(Math.abs(v))}`);
    let equation = '';
    if (modelType === 'linear') {
        equation = `ŷ = ${f3(beta[0])}${signStr(beta[1])}·x`;
    } else if (modelType === 'quadratic') {
        equation = `ŷ = ${f3(beta[0])}${signStr(beta[1])}·x${signStr(beta[2])}·x²`;
    } else if (modelType === 'cubic') {
        equation = `ŷ = ${f3(beta[0])}${signStr(beta[1])}·x${signStr(beta[2])}·x²${signStr(beta[3])}·x³`;
    } else if (modelType === 'logarithmic') {
        equation = `ŷ = ${f3(beta[0])}${signStr(beta[1])}·ln(x)`;
    } else if (modelType === 'exponential') {
        equation = `ŷ = ${f3(Math.exp(beta[0]))}·exp(${f3(beta[1])}·x)`;
    } else if (modelType === 'power') {
        equation = `ŷ = ${f3(Math.exp(beta[0]))}·x^(${f3(beta[1])})`;
    }

    return {
        ok: true,
        modelType,
        n,
        finitePairs,
        droppedDomainCount,
        df1: dfReg,
        df2: dfRes,
        beta,
        coefficients,
        r2,
        adjR2,
        rmse: rmseOrig,
        rmseEst,
        fStat,
        fPVal,
        equation,
        curvePoints
    };
}

/**
 * Moving Averages: Centered SMA (exact 2xk weighting for even k), Trailing SMA, and EMA.
 */
export function computeMovingAverage(values, options = {}) {
    const {
        method = 'sma-centered', // 'sma-centered' | 'sma-trailing' | 'ema'
        window = 5,
        alpha = null
    } = options;

    const n = values.length;
    const k = Math.max(2, Math.min(n, Math.round(window || 5)));
    const out = new Array(n).fill(null);

    if (method === 'ema') {
        const a = (Number.isFinite(alpha) && alpha > 0 && alpha <= 1) ? alpha : (2 / (k + 1));
        let prev = null;
        for (let i = 0; i < n; i++) {
            if (!Number.isFinite(values[i])) {
                out[i] = null;
                continue;
            }
            prev = prev === null ? values[i] : (a * values[i] + (1 - a) * prev);
            out[i] = prev;
        }
        return out;
    }

    if (method === 'sma-trailing') {
        for (let i = k - 1; i < n; i++) {
            let sum = 0, validCount = 0;
            for (let j = i - k + 1; j <= i; j++) {
                if (Number.isFinite(values[j])) {
                    sum += values[j];
                    validCount++;
                }
            }
            if (validCount === k) out[i] = sum / k;
        }
        return out;
    }

    if (k % 2 === 1) {
        const half = (k - 1) / 2;
        for (let i = half; i < n - half; i++) {
            let sum = 0, ok = true;
            for (let j = i - half; j <= i + half; j++) {
                if (!Number.isFinite(values[j])) { ok = false; break; }
                sum += values[j];
            }
            if (ok) out[i] = sum / k;
        }
    } else {
        const half = k / 2;
        for (let i = half; i < n - half; i++) {
            let sum = 0, ok = true;
            for (let j = i - half; j <= i + half; j++) {
                if (!Number.isFinite(values[j])) { ok = false; break; }
                const w = (j === i - half || j === i + half) ? 0.5 : 1.0;
                sum += w * values[j];
            }
            if (ok) out[i] = sum / k;
        }
    }

    return out;
}

/**
 * Cleveland (1979) LOESS / LOWESS Local Polynomial Regression Smoother.
 */
export function computeLoessSmooth(xRaw, yRaw, options = {}) {
    const {
        span = 0.5,
        degree = 1,
        robustIters = 2,
        evalPoints = 140
    } = options;

    const pairs = [];
    const len = Math.min(xRaw.length, yRaw.length);
    for (let i = 0; i < len; i++) {
        if (Number.isFinite(xRaw[i]) && Number.isFinite(yRaw[i])) {
            pairs.push({ x: xRaw[i], y: yRaw[i] });
        }
    }
    const n = pairs.length;
    if (n < 4) return [];

    pairs.sort((a, b) => a.x - b.x);
    const clampedSpan = Math.max(0.15, Math.min(1.0, span));
    const q = Math.max(degree + 2, Math.min(n, Math.ceil(clampedSpan * n)));

    const fitAt = (x0, robWeights) => {
        const dists = new Array(n);
        for (let i = 0; i < n; i++) dists[i] = Math.abs(pairs[i].x - x0);
        const sortedD = dists.slice().sort((a, b) => a - b);
        const h = sortedD[q - 1];
        if (!(h > 1e-12)) {
            let sw = 0, swy = 0;
            for (let i = 0; i < n; i++) {
                if (dists[i] <= 1e-12) {
                    const w = robWeights[i];
                    sw += w;
                    swy += w * pairs[i].y;
                }
            }
            return sw > 0 ? swy / sw : NaN;
        }

        const p = degree === 2 ? 3 : 2;
        const A = Array.from({ length: p }, () => new Array(p).fill(0));
        const b = new Array(p).fill(0);
        let totalW = 0, wY = 0;

        for (let i = 0; i < n; i++) {
            const u = dists[i] / h;
            if (u >= 1) continue;
            const t = 1 - u * u * u;
            const w = (t * t * t) * robWeights[i];
            if (w <= 0) continue;

            const dx = pairs[i].x - x0;
            const basis = degree === 2 ? [1, dx, dx * dx] : [1, dx];
            totalW += w;
            wY += w * pairs[i].y;
            for (let r = 0; r < p; r++) {
                b[r] += w * basis[r] * pairs[i].y;
                for (let c = r; c < p; c++) {
                    A[r][c] += w * basis[r] * basis[c];
                }
            }
        }
        for (let r = 0; r < p; r++) {
            for (let c = 0; c < r; c++) A[r][c] = A[c][r];
        }

        const sol = solveLinear(A, b);
        if (sol && Number.isFinite(sol[0])) return sol[0];
        return totalW > 0 ? wY / totalW : NaN;
    };

    const robWeights = new Array(n).fill(1);
    const maxRobN = 350;
    const doRob = n <= maxRobN ? robustIters : Math.min(1, robustIters);

    for (let iter = 0; iter < doRob; iter++) {
        const res = new Array(n);
        if (n <= maxRobN) {
            for (let i = 0; i < n; i++) {
                const yhat = fitAt(pairs[i].x, robWeights);
                res[i] = Math.abs(pairs[i].y - yhat);
            }
        } else {
            const m = 100;
            const anchors = [];
            for (let k = 0; k < m; k++) {
                const idx = Math.min(n - 1, Math.round((k / (m - 1)) * (n - 1)));
                anchors.push({ x: pairs[idx].x, y: fitAt(pairs[idx].x, robWeights) });
            }
            let aIdx = 0;
            for (let i = 0; i < n; i++) {
                while (aIdx < m - 2 && anchors[aIdx + 1].x < pairs[i].x) aIdx++;
                const a0 = anchors[aIdx];
                const a1 = anchors[aIdx + 1];
                const frac = Math.abs(a1.x - a0.x) > 1e-12 ? (pairs[i].x - a0.x) / (a1.x - a0.x) : 0;
                const yhat = a0.y + frac * (a1.y - a0.y);
                res[i] = Math.abs(pairs[i].y - yhat);
            }
        }
        const sortedRes = res.filter(Number.isFinite).sort((a, b) => a - b);
        const s = 6 * computeQuantile(sortedRes, 0.5, 'r7');
        if (!(s > 1e-12)) break;
        for (let i = 0; i < n; i++) {
            const u = res[i] / s;
            robWeights[i] = u < 1 ? Math.pow(1 - u * u, 2) : 0;
        }
    }

    const xMin = pairs[0].x;
    const xMax = pairs[n - 1].x;
    const m = Math.min(evalPoints, Math.max(40, n));
    const result = [];
    for (let g = 0; g < m; g++) {
        const xg = xMax > xMin ? xMin + (g / (m - 1)) * (xMax - xMin) : xMin;
        const yg = fitAt(xg, robWeights);
        if (Number.isFinite(yg)) result.push({ x: xg, y: yg });
    }
    return result;
}

/**
 * Exact O(T) Hodrick-Prescott (HP) Filter via Symmetric Positive-Definite Pentadiagonal Cholesky.
 */
export function computeHpFilter(values, lambda = 1600) {
    const n = values.length;
    const trend = new Array(n).fill(null);
    const cycle = new Array(n).fill(null);

    const validIdx = [];
    const y = [];
    for (let i = 0; i < n; i++) {
        if (Number.isFinite(values[i])) {
            validIdx.push(i);
            y.push(values[i]);
        }
    }

    const T = y.length;
    if (T < 4 || !(lambda > 0)) {
        for (let k = 0; k < T; k++) {
            trend[validIdx[k]] = y[k];
            cycle[validIdx[k]] = 0;
        }
        return { trend, cycle, lambda, nUsed: T };
    }

    const d0 = new Float64Array(T);
    const d1 = new Float64Array(T);
    const d2 = new Float64Array(T);
    for (let i = 0; i < T; i++) d0[i] = 1.0;

    for (let t = 0; t <= T - 3; t++) {
        d0[t] += lambda;
        d0[t + 1] += 4 * lambda;
        d0[t + 2] += lambda;
        d1[t] += -2 * lambda;
        d1[t + 1] += -2 * lambda;
        d2[t] += lambda;
    }

    const l0 = new Float64Array(T);
    const l1 = new Float64Array(T);
    const l2 = new Float64Array(T);

    for (let i = 0; i < T; i++) {
        let diag = d0[i];
        if (i >= 1) diag -= l1[i - 1] * l1[i - 1];
        if (i >= 2) diag -= l2[i - 2] * l2[i - 2];
        l0[i] = Math.sqrt(Math.max(1e-15, diag));

        if (i + 1 < T) {
            let v1 = d1[i];
            if (i >= 1) v1 -= l2[i - 1] * l1[i - 1];
            l1[i] = v1 / l0[i];
        }
        if (i + 2 < T) {
            l2[i] = d2[i] / l0[i];
        }
    }

    const z = new Float64Array(T);
    for (let i = 0; i < T; i++) {
        let rhs = y[i];
        if (i >= 1) rhs -= l1[i - 1] * z[i - 1];
        if (i >= 2) rhs -= l2[i - 2] * z[i - 2];
        z[i] = rhs / l0[i];
    }

    const tau = new Float64Array(T);
    for (let i = T - 1; i >= 0; i--) {
        let rhs = z[i];
        if (i + 1 < T) rhs -= l1[i] * tau[i + 1];
        if (i + 2 < T) rhs -= l2[i] * tau[i + 2];
        tau[i] = rhs / l0[i];
    }

    for (let k = 0; k < T; k++) {
        const origIdx = validIdx[k];
        trend[origIdx] = tau[k];
        cycle[origIdx] = y[k] - tau[k];
    }

    return { trend, cycle, lambda, nUsed: T };
}

/**
 * Bivariate Normal Confidence Ellipse (90% / 95% / 99%).
 */
export function computeConfidenceEllipse(xRaw, yRaw, level = 0.95, nPoints = 96) {
    const xs = [], ys = [];
    const len = Math.min(xRaw.length, yRaw.length);
    for (let i = 0; i < len; i++) {
        if (Number.isFinite(xRaw[i]) && Number.isFinite(yRaw[i])) {
            xs.push(xRaw[i]);
            ys.push(yRaw[i]);
        }
    }
    const n = xs.length;
    if (n < 3) return null;

    let mx = 0, my = 0;
    for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
    mx /= n;
    my /= n;

    let sxx = 0, syy = 0, sxy = 0;
    for (let i = 0; i < n; i++) {
        const dx = xs[i] - mx;
        const dy = ys[i] - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    sxx /= (n - 1);
    syy /= (n - 1);
    sxy /= (n - 1);

    const tr = sxx + syy;
    const diff = sxx - syy;
    const disc = Math.sqrt(Math.max(0, diff * diff + 4 * sxy * sxy));
    const eig1 = Math.max(0, (tr + disc) / 2);
    const eig2 = Math.max(0, (tr - disc) / 2);
    const angle = 0.5 * Math.atan2(2 * sxy, diff);

    const chi2Crit = chiSquareQuantile(level, 2);
    const scale = Math.sqrt(Math.max(0, chi2Crit));
    const rx = scale * Math.sqrt(eig1);
    const ry = scale * Math.sqrt(eig2);

    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const points = [];
    for (let i = 0; i <= nPoints; i++) {
        const theta = (2 * Math.PI * i) / nPoints;
        const ex = rx * Math.cos(theta);
        const ey = ry * Math.sin(theta);
        points.push({
            x: mx + ex * cosA - ey * sinA,
            y: my + ex * sinA + ey * cosA
        });
    }

    return { center: { x: mx, y: my }, rx, ry, angleRad: angle, level, n, points };
}

function computeAverageRanks(arr) {
    const n = arr.length;
    const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const ranks = new Array(n);
    let i = 0;
    while (i < n) {
        let j = i;
        while (j + 1 < n && indexed[j + 1].v === indexed[i].v) j++;
        const avgRank = (i + j) / 2 + 1;
        for (let k = i; k <= j; k++) ranks[indexed[k].i] = avgRank;
        i = j + 1;
    }
    return ranks;
}

/**
 * Pairwise Pearson or Spearman correlation matrix.
 */
export function computeCorrelationMatrix(seriesList, method = 'pearson') {
    const k = seriesList.length;
    const rMat = Array.from({ length: k }, () => new Array(k).fill(NaN));
    const pMat = Array.from({ length: k }, () => new Array(k).fill(NaN));
    const nMat = Array.from({ length: k }, () => new Array(k).fill(0));

    for (let i = 0; i < k; i++) {
        const validI = filterFinite(seriesList[i].values).length;
        rMat[i][i] = 1;
        pMat[i][i] = 0;
        nMat[i][i] = validI;

        for (let j = i + 1; j < k; j++) {
            const xi = [], xj = [];
            const a = seriesList[i].values;
            const b = seriesList[j].values;
            const len = Math.min(a.length, b.length);
            for (let t = 0; t < len; t++) {
                if (Number.isFinite(a[t]) && Number.isFinite(b[t])) {
                    xi.push(a[t]);
                    xj.push(b[t]);
                }
            }
            const n = xi.length;
            nMat[i][j] = nMat[j][i] = n;
            if (n < 3) continue;

            const u = method === 'spearman' ? computeAverageRanks(xi) : xi;
            const v = method === 'spearman' ? computeAverageRanks(xj) : xj;
            let mu = 0, mv = 0;
            for (let t = 0; t < n; t++) { mu += u[t]; mv += v[t]; }
            mu /= n; mv /= n;

            let num = 0, du = 0, dv = 0;
            for (let t = 0; t < n; t++) {
                const a0 = u[t] - mu;
                const b0 = v[t] - mv;
                num += a0 * b0;
                du += a0 * a0;
                dv += b0 * b0;
            }
            const denom = Math.sqrt(du * dv);
            if (!(denom > 1e-15)) continue;

            const r = Math.max(-1, Math.min(1, num / denom));
            const tStat = Math.abs(r) >= 1 - 1e-12 ? Infinity : r * Math.sqrt((n - 2) / (1 - r * r));
            const pVal = Number.isFinite(tStat) ? studentTPValueTwoTailed(tStat, n - 2) : 0;

            rMat[i][j] = rMat[j][i] = r;
            pMat[i][j] = pMat[j][i] = pVal;
        }
    }

    return {
        labels: seriesList.map((s) => s.label),
        method,
        r: rMat,
        p: pMat,
        n: nMat
    };
}

/**
 * Computes Mean & Error Bar Intervals (95% CI, 99% CI, ±1 SE, ±2 SE, ±1 SD, ±2 SD).
 */
export function computeGroupIntervals(groups, errorType = 'ci95') {
    return groups.map((g) => {
        const stats = computeSummaryStats(g.values, 'r6');
        let halfWidth = 0;
        if (stats.n >= 2 && Number.isFinite(stats.se)) {
            if (errorType === 'ci99') halfWidth = studentTQuantile(0.995, stats.n - 1) * stats.se;
            else if (errorType === 'se1') halfWidth = stats.se;
            else if (errorType === 'se2') halfWidth = 2 * stats.se;
            else if (errorType === 'sd1') halfWidth = stats.sd;
            else if (errorType === 'sd2') halfWidth = 2 * stats.sd;
            else halfWidth = studentTQuantile(0.975, stats.n - 1) * stats.se;
        }
        return {
            label: g.label,
            ...stats,
            halfWidth,
            low: Number.isFinite(stats.mean) ? stats.mean - halfWidth : NaN,
            high: Number.isFinite(stats.mean) ? stats.mean + halfWidth : NaN
        };
    });
}

/**
 * Seasonal Subseries / Cycle aggregation.
 */
export function computeSeasonalSubseries(values, period = 4, xLabels = null) {
    const s = Math.max(2, Math.min(24, Math.round(period || 4)));
    const defaultNames = s === 4
        ? ['Q1', 'Q2', 'Q3', 'Q4']
        : s === 12
            ? ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            : s === 7
                ? ['Day 1', 'Day 2', 'Day 3', 'Day 4', 'Day 5', 'Day 6', 'Day 7']
                : Array.from({ length: s }, (_, i) => `S${i + 1}`);

    const buckets = Array.from({ length: s }, (_, i) => ({
        seasonIndex: i,
        label: defaultNames[i],
        points: [],
        mean: NaN
    }));

    for (let t = 0; t < values.length; t++) {
        const slot = t % s;
        const cycle = Math.floor(t / s) + 1;
        buckets[slot].points.push({
            t,
            cycle,
            xLabel: xLabels ? xLabels[t] : String(t + 1),
            value: Number.isFinite(values[t]) ? values[t] : null
        });
    }

    for (const b of buckets) {
        const valid = b.points.map((p) => p.value).filter(Number.isFinite);
        b.mean = valid.length > 0 ? valid.reduce((acc, v) => acc + v, 0) / valid.length : NaN;
    }

    return { period: s, buckets };
}
