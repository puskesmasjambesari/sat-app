/**
 * js/modules/descriptives/vizTrendPlots.js
 * Trend & Data Visualization Module for Statistikian Analytic Tools (SAT)
 * Category: Descriptives | Engine: js-sync | customPanel: true
 * Reuses:
 *   - js/core/charts/chartCore.js
 *   - js/core/charts/vizMathCore.js
 *   - js/core/charts/vizRenderers.js
 *   - js/modules/timeseries/tsCore.js (buildSortedTimeOrder)
 */

import {
    getDefaultCustomConfig,
    renderCustomPanel,
    onVariableRenamed,
    onDataMutated
} from './vizTrendPanel.js';

import { fmtNum } from '../../core/charts/chartCore.js';

import {
    filterFinite,
    computeSummaryStats,
    applySeriesTransform,
    computeBoxplotStats,
    fitParametricTrend,
    computeHpFilter,
    computeCorrelationMatrix,
    computeGroupIntervals,
    computeSeasonalSubseries
} from '../../core/charts/vizMathCore.js';

import {
    renderTimeTrendSvg,
    renderDistributionSvg,
    renderScatterJointSvg,
    renderMatrixSplomSvg,
    renderCategoricalSvg,
    renderHeatmapSvg,
    renderParallelProfileSvg
} from '../../core/charts/vizRenderers.js';

import { buildSortedTimeOrder } from '../timeseries/tsCore.js';

function toNum(v) {
    if (v === null || v === undefined || v === '') return NaN;
    if (typeof v === 'number') return Number.isFinite(v) ? v : NaN;
    const n = Number(v);
    return Number.isFinite(n) ? n : NaN;
}

function parseOptionalNumber(v) {
    if (v === null || v === undefined || String(v).trim() === '') return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
}

function formatLabel(dataContext, varName, rawVal) {
    if (rawVal === null || rawVal === undefined || rawVal === '') return '(Missing)';
    if (dataContext && typeof dataContext.formatValueLabel === 'function') {
        const formatted = dataContext.formatValueLabel(varName, rawVal);
        if (formatted !== null && formatted !== undefined && formatted !== '') return String(formatted);
    }
    return String(rawVal);
}

/**
 * Safely delegates chronological sorting to tsCore.buildSortedTimeOrder with fallback.
 */
function resolveSortedIndices(rawCol, rowIndices) {
    const subCol = rowIndices.map((i) => rawCol[i]);
    try {
        const res = buildSortedTimeOrder(subCol);
        const ord = Array.isArray(res) ? res : (res?.order || res?.indices);
        if (Array.isArray(ord) && ord.length === rowIndices.length && ord.every((idx) => Number.isInteger(idx) && idx >= 0 && idx < rowIndices.length)) {
            return ord.map((localIdx) => rowIndices[localIdx]);
        }
    } catch (_) {
        // Fallback comparator below
    }

    const mapped = rowIndices.map((rowIdx, pos) => {
        const v = rawCol[rowIdx];
        const num = toNum(v);
        const ts = !Number.isFinite(num) && v ? Date.parse(String(v)) : NaN;
        return { rowIdx, pos, num, ts, str: String(v ?? '') };
    });

    const allNum = mapped.every((m) => Number.isFinite(m.num));
    const allDate = !allNum && mapped.every((m) => Number.isFinite(m.ts));

    mapped.sort((a, b) => {
        if (allNum) return a.num - b.num || a.pos - b.pos;
        if (allDate) return a.ts - b.ts || a.pos - b.pos;
        return a.str.localeCompare(b.str, undefined, { numeric: true }) || a.pos - b.pos;
    });
    return mapped.map((m) => m.rowIdx);
}

/**
 * Resolves EViews-style shaded event band indices from label text or 1-based row number.
 */
function resolveShadedBands(config, xLabels) {
    const sRaw = String(config.shadeStart || '').trim();
    const eRaw = String(config.shadeEnd || '').trim();
    if (!sRaw || !eRaw || xLabels.length === 0) return [];

    const findIdx = (token, fromEnd = false) => {
        const low = token.toLowerCase();
        // Exact match first
        for (let i = 0; i < xLabels.length; i++) {
            const idx = fromEnd ? xLabels.length - 1 - i : i;
            if (String(xLabels[idx]).toLowerCase() === low) return idx;
        }
        // Prefix / substring match
        for (let i = 0; i < xLabels.length; i++) {
            const idx = fromEnd ? xLabels.length - 1 - i : i;
            if (String(xLabels[idx]).toLowerCase().includes(low)) return idx;
        }
        // 1-based observation index fallback
        const num = parseInt(token, 10);
        if (Number.isInteger(num) && num >= 1 && num <= xLabels.length) return num - 1;
        return -1;
    };

    const i1 = findIdx(sRaw, false);
    const i2 = findIdx(eRaw, true);
    if (i1 < 0 || i2 < 0) return [];
    return [{
        startIdx: Math.min(i1, i2),
        endIdx: Math.max(i1, i2),
        label: String(config.shadeLabel || '').trim()
    }];
}

function buildRenderOpts(config) {
    return {
        ...config,
        yMin: parseOptionalNumber(config.yMin),
        yMax: parseOptionalNumber(config.yMax),
        refCustomY: parseOptionalNumber(config.refCustomY),
        seasonalPeriod: Math.max(2, parseInt(config.seasonalPeriod, 10) || 4),
        maWindow: Math.max(2, parseInt(config.maWindow, 10) || 5),
        loessSpan: Math.max(0.15, Math.min(1.0, parseFloat(config.loessSpan) || 0.5)),
        loessDegree: parseInt(config.loessDegree, 10) === 2 ? 2 : 1,
        hpLambda: Math.max(1, parseFloat(config.hpLambda) || 1600),
        customBins: Math.max(2, parseInt(config.customBins, 10) || 12),
        kdeBwMult: Math.max(0.2, parseFloat(config.kdeBwMult) || 1.0),
        ellipseLevel: parseFloat(config.ellipseLevel) || 0.95
    };
}

function formatPValue(p) {
    if (!Number.isFinite(p)) return '—';
    if (p < 0.001) return '< .001';
    return p.toFixed(4);
}

function aggregateValues(vals, method = 'mean') {
    const clean = filterFinite(vals);
    if (clean.length === 0) return NaN;
    if (method === 'count') return clean.length;
    if (method === 'sum') return clean.reduce((a, b) => a + b, 0);
    if (method === 'median') return computeSummaryStats(clean, 'r6').median;
    return clean.reduce((a, b) => a + b, 0) / clean.length;
}

/**
 * Splits active row indices into facet slices (up to 12 facets for readability).
 */
function buildFacetSlices(dataContext, config, totalN) {
    const allIdx = Array.from({ length: totalN }, (_, i) => i);
    if (!config.facetVar) {
        return { slices: [{ facetLabel: '', indices: allIdx }], truncated: 0 };
    }
    const fCol = dataContext.getColumn(config.facetVar) || [];
    const map = new Map();
    for (let i = 0; i < totalN; i++) {
        const lbl = formatLabel(dataContext, config.facetVar, fCol[i]);
        if (!map.has(lbl)) map.set(lbl, []);
        map.get(lbl).push(i);
    }
    const entries = Array.from(map.entries());
    const maxFacets = 12;
    const truncated = Math.max(0, entries.length - maxFacets);
    const slices = entries.slice(0, maxFacets).map(([lbl, indices]) => ({
        facetLabel: `${config.facetVar} = ${lbl}`,
        indices
    }));
    return { slices, truncated };
}

/**
 * ============================================================================
 * MODULE ORCHESTRATOR EXPORT (SAT Module Interface Contract)
 * ============================================================================
 */
const vizTrendPlotsModule = {
    meta: {
        id: 'viz-trend-plots',
        name: 'Trend & Data Visualization',
        category: 'descriptives',
        engine: 'js-sync',
        customPanel: true,
        requiresData: true,
        description: 'EViews-style Trend, Distribution, XY/SPLOM, and Multi-Series Visualization Engine.'
    },

    slots: [],
    options: [],

    getDefaultCustomConfig,
    renderCustomPanel,
    onVariableRenamed,
    onDataMutated,

    validate(dataContext, config) {
        const errors = [];
        if (!dataContext || !Array.isArray(dataContext.variables) || dataContext.variables.length === 0) {
            errors.push('No dataset loaded. Please load or enter data first.');
            return { valid: false, ok: false, errors, message: errors.join(' ') };
        }

        const yVars = Array.isArray(config?.yVars) ? config.yVars : [];
        const fam = config?.graphFamily || 'time-trend';
        const sub = config?.subType || 'line-symbol';

        if (yVars.length === 0) {
            errors.push('Select at least one numeric variable in Series / Y Variables.');
        }

        if (fam === 'time-trend' && sub === 'area-band' && yVars.length < 2) {
            errors.push('Area Band (Min–Max Envelope) requires at least 2 numeric series.');
        }
        if (fam === 'time-trend' && sub === 'panel-spaghetti') {
            if (!config.groupVar) errors.push('Panel Spaghetti requires an Entity / Panel ID variable in Group / Color.');
            if (!config.xVar) errors.push('Panel Spaghetti requires a Time variable in Time / X Axis.');
        }
        if (fam === 'xy-rel') {
            if (sub === 'splom') {
                const vars = new Set(yVars);
                if (config.xVar) vars.add(config.xVar);
                if (vars.size < 2) errors.push('Scatterplot Matrix (SPLOM) requires at least 2 numeric variables.');
            } else {
                if (!config.xVar && yVars.length < 2) {
                    errors.push('Select an X-Axis variable, or select at least 2 Y variables (first acts as X, second as Y).');
                }
                if (sub === 'bubble' && !config.sizeVar) {
                    errors.push('Bubble Chart requires a positive numeric Bubble Size variable.');
                }
            }
        }
        if (fam === 'multi-structure') {
            if ((sub === 'corr-heatmap' || sub === 'parallel-profile') && yVars.length < 2) {
                errors.push(`${sub === 'corr-heatmap' ? 'Correlation Heatmap' : 'Parallel Coordinates'} requires at least 2 numeric variables.`);
            }
        }

        return {
            valid: errors.length === 0,
            ok: errors.length === 0,
            errors,
            message: errors.join(' ')
        };
    },

    async run(dataContext, config) {
        const check = this.validate(dataContext, config);
        if (!check.valid) {
            return {
                title: 'Trend & Data Visualization',
                blocks: [{ type: 'notice', level: 'error', title: 'Configuration Error', message: check.message }]
            };
        }

        const opts = buildRenderOpts(config);
        const fam = opts.graphFamily;
        const sub = opts.subType;
        const yVars = opts.yVars;
        const firstCol = dataContext.getColumn(yVars[0]) || [];
        const totalN = firstCol.length;

        const blocks = [];
        const notes = [];
        const { slices, truncated } = buildFacetSlices(dataContext, opts, totalN);

        if (truncated > 0) {
            blocks.push({
                type: 'notice',
                level: 'warning',
                title: 'Facet Limit Applied',
                message: `Facet variable "${opts.facetVar}" contains ${slices.length + truncated} unique levels; displaying the first ${slices.length} levels.`
            });
        }

        let totalDroppedNonPos = 0;
        const summaryRows = [];
        const fitRows = [];

        // =====================================================================
        // FAMILY 1: TIME & TREND
        // =====================================================================
        if (fam === 'time-trend') {
            const xRawCol = opts.xVar ? (dataContext.getColumn(opts.xVar) || []) : null;
            const grpCol = opts.groupVar ? (dataContext.getColumn(opts.groupVar) || []) : null;

            for (const slice of slices) {
                const subTag = slice.facetLabel ? `Facet: ${slice.facetLabel} (N = ${slice.indices.length})` : '';

                // 1A. Panel Spaghetti + Cross-Sectional Mean
                if (sub === 'panel-spaghetti') {
                    const yCol = dataContext.getColumn(yVars[0]) || [];
                    const timeSet = new Map();
                    for (const rIdx of slice.indices) {
                        const rawT = xRawCol[rIdx];
                        const lblT = formatLabel(dataContext, opts.xVar, rawT);
                        if (!timeSet.has(lblT)) timeSet.set(lblT, { raw: rawT, label: lblT });
                    }
                    const uniqueTimes = Array.from(timeSet.values());
                    const tOrder = resolveSortedIndices(uniqueTimes.map((t) => t.raw), uniqueTimes.map((_, i) => i));
                    const orderedTimes = tOrder.map((i) => uniqueTimes[i]);
                    const timeIdxMap = new Map(orderedTimes.map((t, idx) => [t.label, idx]));

                    const entMap = new Map();
                    for (const rIdx of slice.indices) {
                        const eLbl = formatLabel(dataContext, opts.groupVar, grpCol[rIdx]);
                        const tLbl = formatLabel(dataContext, opts.xVar, xRawCol[rIdx]);
                        const tPos = timeIdxMap.get(tLbl);
                        if (!entMap.has(eLbl)) entMap.set(eLbl, new Array(orderedTimes.length).fill(NaN));
                        entMap.get(eLbl)[tPos] = toNum(yCol[rIdx]);
                    }

                    const panelEntities = [];
                    let transformSuffix = '';
                    for (const [eLbl, rawArr] of entMap.entries()) {
                        // Panel-aware transformation: applied strictly within each entity
                        const tr = applySeriesTransform(rawArr, opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                        totalDroppedNonPos += tr.droppedNonPositive;
                        transformSuffix = tr.labelSuffix;
                        panelEntities.push({ label: eLbl, values: tr.values });
                    }

                    const xNumeric = orderedTimes.map((t) => toNum(t.raw));
                    const isNumericX = xNumeric.every(Number.isFinite) && orderedTimes.length > 1;
                    const svg = renderTimeTrendSvg({
                        panelEntities,
                        xLabels: orderedTimes.map((t) => t.label),
                        xNumeric: isNumericX ? xNumeric : null,
                        isNumericX,
                        xAxisLabel: opts.xVar,
                        yLeftLabel: `${yVars[0]}${transformSuffix}`,
                        title: `Panel Spaghetti Plot — ${yVars[0]}${transformSuffix}`,
                        subtitle: subTag || `Entities = ${panelEntities.length}, Time Periods = ${orderedTimes.length}`
                    }, opts);

                    blocks.push({ type: 'chart', title: `Panel Spaghetti — ${yVars[0]}${slice.facetLabel ? ` (${slice.facetLabel})` : ''}`, renderType: 'svg', svg });

                    const allPanelVals = panelEntities.flatMap((e) => e.values);
                    const st = computeSummaryStats(allPanelVals, 'r6');
                    summaryRows.push({
                        series: slice.facetLabel ? `${yVars[0]} (${slice.facetLabel})` : `${yVars[0]} (${panelEntities.length} entities)`,
                        n: st.n, missing: st.missing, mean: fmtNum(st.mean, 4), sd: fmtNum(st.sd, 4),
                        min: fmtNum(st.min, 4), median: fmtNum(st.median, 4), max: fmtNum(st.max, 4), pctChange: '—'
                    });
                    continue;
                }

                // 1B. Standard Single / Multi-Series Time & Trend
                const orderedIdx = (xRawCol && opts.sortByX)
                    ? resolveSortedIndices(xRawCol, slice.indices)
                    : slice.indices;

                const xLabels = orderedIdx.map((rIdx, i) => (xRawCol ? formatLabel(dataContext, opts.xVar, xRawCol[rIdx]) : String(i + 1)));
                const xNumArr = xRawCol ? orderedIdx.map((rIdx) => toNum(xRawCol[rIdx])) : null;
                const isNumericX = Boolean(xNumArr && xNumArr.length > 1 && xNumArr.every(Number.isFinite));
                const xCoord = orderedIdx.map((_, i) => (isNumericX ? xNumArr[i] : i + 1));

                const seriesList = yVars.map((vName) => {
                    const col = dataContext.getColumn(vName) || [];
                    const rawVals = orderedIdx.map((rIdx) => toNum(col[rIdx]));
                    const tr = applySeriesTransform(rawVals, opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                    totalDroppedNonPos += tr.droppedNonPositive;
                    const label = `${vName}${tr.labelSuffix}`;
                    const axis = opts.rightAxisVars.includes(vName) ? 'right' : 'left';

                    let precomputedFit = null;
                    if (opts.trendFit && opts.trendFit !== 'none') {
                        precomputedFit = fitParametricTrend(xCoord, tr.values, opts.trendFit, { confLevel: 0.95 });
                        if (precomputedFit.ok) {
                            fitRows.push({
                                series: slice.facetLabel ? `${label} [${slice.facetLabel}]` : label,
                                model: opts.trendFit.toUpperCase(),
                                equation: precomputedFit.equation,
                                n: precomputedFit.n,
                                r2: fmtNum(precomputedFit.r2, 4),
                                adjR2: fmtNum(precomputedFit.adjR2, 4),
                                rmse: fmtNum(precomputedFit.rmse, 4),
                                fStat: fmtNum(precomputedFit.fStat, 3),
                                pVal: formatPValue(precomputedFit.fPVal)
                            });
                        }
                    }

                    const st = computeSummaryStats(tr.values, 'r6');
                    const finiteSeq = filterFinite(tr.values);
                    let pctChg = '—';
                    if (finiteSeq.length >= 2 && Math.abs(finiteSeq[0]) > 1e-12) {
                        pctChg = `${fmtNum(((finiteSeq[finiteSeq.length - 1] - finiteSeq[0]) / Math.abs(finiteSeq[0])) * 100, 2)}%`;
                    }
                    summaryRows.push({
                        series: slice.facetLabel ? `${label} [${slice.facetLabel}]` : label,
                        n: st.n, missing: st.missing,
                        mean: fmtNum(st.mean, 4), sd: fmtNum(st.sd, 4),
                        min: fmtNum(st.min, 4), median: fmtNum(st.median, 4), max: fmtNum(st.max, 4),
                        pctChange: pctChg
                    });

                    return { label, rawName: vName, values: tr.values, axis, precomputedFit };
                });

                const shadedBands = resolveShadedBands(opts, xLabels);
                const svg = renderTimeTrendSvg({
                    seriesList,
                    xLabels,
                    xNumeric: isNumericX ? xNumArr : null,
                    isNumericX,
                    xAxisLabel: opts.xVar || 'Observation Index',
                    shadedBands,
                    title: seriesList.length === 1 ? `${seriesList[0].label}` : `Trend Plot (${seriesList.length} Series)`,
                    subtitle: subTag
                }, opts);

                blocks.push({
                    type: 'chart',
                    title: slice.facetLabel ? `Time & Trend — ${slice.facetLabel}` : 'Time & Trend Chart',
                    renderType: 'svg',
                    svg
                });

                // Optional Seasonal Subseries Table
                if (sub === 'seasonal-subseries' && opts.showSummaryTable) {
                    const seasonal = computeSeasonalSubseries(seriesList[0].values, opts.seasonalPeriod, xLabels);
                    blocks.push({
                        type: 'table',
                        title: `Seasonal Subseries Means — ${seriesList[0].label}`,
                        subtitle: `Periodicity s = ${seasonal.period}`,
                        columns: [
                            { key: 'season', label: 'Season', align: 'left' },
                            { key: 'n', label: 'N', align: 'right' },
                            { key: 'mean', label: 'Mean', align: 'right' },
                            { key: 'sd', label: 'SD', align: 'right' },
                            { key: 'min', label: 'Min', align: 'right' },
                            { key: 'max', label: 'Max', align: 'right' }
                        ],
                        rows: seasonal.buckets.map((b) => {
                            const st = computeSummaryStats(b.points.map((p) => p.value), 'r6');
                            return {
                                season: b.label, n: st.n,
                                mean: fmtNum(st.mean, 4), sd: fmtNum(st.sd, 4),
                                min: fmtNum(st.min, 4), max: fmtNum(st.max, 4)
                            };
                        })
                    });
                }

                // Optional HP Filter Variance Summary
                if (opts.smoother === 'hp' && opts.showSummaryTable) {
                    const hp = computeHpFilter(seriesList[0].values, opts.hpLambda);
                    const stRaw = computeSummaryStats(seriesList[0].values, 'r6');
                    const stTr = computeSummaryStats(hp.trend, 'r6');
                    const stCy = computeSummaryStats(hp.cycle, 'r6');
                    notes.push(`Hodrick-Prescott Filter (λ = ${opts.hpLambda}): Actual SD = ${fmtNum(stRaw.sd, 4)}, Trend SD = ${fmtNum(stTr.sd, 4)}, Cycle SD = ${fmtNum(stCy.sd, 4)}.`);
                }
            }

            if (opts.showSummaryTable && summaryRows.length > 0) {
                blocks.push({
                    type: 'table',
                    title: 'Series & Trend Descriptive Summary',
                    columns: [
                        { key: 'series', label: 'Series', align: 'left' },
                        { key: 'n', label: 'Valid N', align: 'right' },
                        { key: 'missing', label: 'Missing', align: 'right' },
                        { key: 'mean', label: 'Mean', align: 'right' },
                        { key: 'sd', label: 'SD', align: 'right' },
                        { key: 'min', label: 'Min', align: 'right' },
                        { key: 'median', label: 'Median', align: 'right' },
                        { key: 'max', label: 'Max', align: 'right' },
                        { key: 'pctChange', label: 'Start→End %Δ', align: 'right' }
                    ],
                    rows: summaryRows
                });
            }

            if (opts.showSummaryTable && fitRows.length > 0) {
                blocks.push({
                    type: 'table',
                    title: 'Parametric Trend Fit Summary',
                    columns: [
                        { key: 'series', label: 'Series', align: 'left' },
                        { key: 'model', label: 'Model', align: 'left' },
                        { key: 'equation', label: 'Fitted Equation', align: 'left' },
                        { key: 'n', label: 'N', align: 'right' },
                        { key: 'r2', label: 'R²', align: 'right' },
                        { key: 'adjR2', label: 'Adj. R²', align: 'right' },
                        { key: 'rmse', label: 'RMSE', align: 'right' },
                        { key: 'fStat', label: 'F', align: 'right' },
                        { key: 'pVal', label: 'p', align: 'right' }
                    ],
                    rows: fitRows
                });
            }
        }

        // =====================================================================
        // FAMILY 2: DISTRIBUTION & UNCERTAINTY
        // =====================================================================
        else if (fam === 'distribution') {
            const grpCol = opts.groupVar ? (dataContext.getColumn(opts.groupVar) || []) : null;
            const lblCol = opts.xVar ? (dataContext.getColumn(opts.xVar) || []) : null;

            for (const slice of slices) {
                const subTag = slice.facetLabel ? `Facet: ${slice.facetLabel}` : '';
                let groups = [];
                let primaryLabel = yVars[0];

                if (grpCol) {
                    const col = dataContext.getColumn(yVars[0]) || [];
                    const trFull = applySeriesTransform(slice.indices.map((i) => toNum(col[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                    totalDroppedNonPos += trFull.droppedNonPositive;
                    primaryLabel = `${yVars[0]}${trFull.labelSuffix}`;

                    const gMap = new Map();
                    slice.indices.forEach((rIdx, localI) => {
                        const gLbl = formatLabel(dataContext, opts.groupVar, grpCol[rIdx]);
                        if (!gMap.has(gLbl)) gMap.set(gLbl, { values: [], rowLabels: [] });
                        gMap.get(gLbl).values.push(trFull.values[localI]);
                        gMap.get(gLbl).rowLabels.push(lblCol ? formatLabel(dataContext, opts.xVar, lblCol[rIdx]) : String(rIdx + 1));
                    });
                    groups = Array.from(gMap.entries()).map(([label, obj]) => ({ label, values: obj.values, rowLabels: obj.rowLabels }));
                } else {
                    groups = yVars.map((vName) => {
                        const col = dataContext.getColumn(vName) || [];
                        const tr = applySeriesTransform(slice.indices.map((i) => toNum(col[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                        totalDroppedNonPos += tr.droppedNonPositive;
                        return {
                            label: `${vName}${tr.labelSuffix}`,
                            values: tr.values,
                            rowLabels: slice.indices.map((rIdx) => (lblCol ? formatLabel(dataContext, opts.xVar, lblCol[rIdx]) : String(rIdx + 1)))
                        };
                    });
                    primaryLabel = groups.length === 1 ? groups[0].label : 'Selected Variables';
                }

                // Q-Q & P-P renders per group if multiple groups exist (up to 4)
                if (sub === 'qq-pp' && groups.length > 1) {
                    groups.slice(0, 4).forEach((g) => {
                        const svg = renderDistributionSvg({
                            groups: [g],
                            varLabel: primaryLabel,
                            subtitle: subTag ? `${subTag} | ${g.label}` : g.label
                        }, opts);
                        blocks.push({ type: 'chart', title: `Q-Q & P-P Plot — ${g.label}`, renderType: 'svg', svg });
                    });
                } else {
                    const svg = renderDistributionSvg({
                        groups,
                        varLabel: primaryLabel,
                        groupAxisLabel: opts.groupVar || '',
                        subtitle: subTag
                    }, opts);
                    blocks.push({
                        type: 'chart',
                        title: slice.facetLabel ? `Distribution Plot — ${slice.facetLabel}` : `Distribution Plot (${sub.toUpperCase()})`,
                        renderType: 'svg',
                        svg
                    });
                }

                // Populate Distribution Summary Table (SPSS Explore / Minitab parity)
                for (const g of groups) {
                    const st = computeSummaryStats(g.values, opts.quantileMethod || 'r6');
                    const bp = computeBoxplotStats(g.values, { quantileMethod: opts.quantileMethod || 'r6' });
                    summaryRows.push({
                        group: slice.facetLabel ? `${g.label} [${slice.facetLabel}]` : g.label,
                        n: st.n, missing: st.missing,
                        mean: fmtNum(st.mean, 4), sd: fmtNum(st.sd, 4),
                        skew: fmtNum(st.skewness, 3), kurt: fmtNum(st.kurtosis, 3),
                        q1: fmtNum(st.q1, 4), median: fmtNum(st.median, 4), q3: fmtNum(st.q3, 4),
                        iqr: fmtNum(st.iqr, 4),
                        outliers: bp ? `${bp.mildOutliers.length} / ${bp.extremeOutliers.length}` : '0 / 0'
                    });
                }

                if (sub === 'interval-error' && opts.showSummaryTable) {
                    const ivs = computeGroupIntervals(groups, opts.errorBarType);
                    blocks.push({
                        type: 'table',
                        title: `Interval Summary (${opts.errorBarType.toUpperCase()})`,
                        columns: [
                            { key: 'group', label: 'Group / Variable', align: 'left' },
                            { key: 'n', label: 'N', align: 'right' },
                            { key: 'mean', label: 'Mean', align: 'right' },
                            { key: 'se', label: 'SE', align: 'right' },
                            { key: 'low', label: 'Lower Bound', align: 'right' },
                            { key: 'high', label: 'Upper Bound', align: 'right' }
                        ],
                        rows: ivs.map((iv) => ({
                            group: iv.label, n: iv.n,
                            mean: fmtNum(iv.mean, 4), se: fmtNum(iv.se, 4),
                            low: fmtNum(iv.low, 4), high: fmtNum(iv.high, 4)
                        }))
                    });
                }
            }

            if (opts.showSummaryTable && summaryRows.length > 0) {
                blocks.push({
                    type: 'table',
                    title: 'Distribution & Outlier Summary',
                    columns: [
                        { key: 'group', label: 'Variable / Group', align: 'left' },
                        { key: 'n', label: 'Valid N', align: 'right' },
                        { key: 'missing', label: 'Missing', align: 'right' },
                        { key: 'mean', label: 'Mean', align: 'right' },
                        { key: 'sd', label: 'SD', align: 'right' },
                        { key: 'skew', label: 'Skewness', align: 'right' },
                        { key: 'kurt', label: 'Kurtosis', align: 'right' },
                        { key: 'q1', label: 'Q1', align: 'right' },
                        { key: 'median', label: 'Median', align: 'right' },
                        { key: 'q3', label: 'Q3', align: 'right' },
                        { key: 'iqr', label: 'IQR', align: 'right' },
                        { key: 'outliers', label: 'Outliers (Mild/Ext)', align: 'right' }
                    ],
                    rows: summaryRows
                });
            }
        }

        // =====================================================================
        // FAMILY 3: XY & RELATIONSHIPS
        // =====================================================================
        else if (fam === 'xy-rel') {
            const grpCol = opts.groupVar ? (dataContext.getColumn(opts.groupVar) || []) : null;

            for (const slice of slices) {
                const subTag = slice.facetLabel ? `Facet: ${slice.facetLabel}` : '';

                // 3A. Scatterplot Matrix (SPLOM)
                if (sub === 'splom') {
                    const splomNames = [...yVars];
                    if (opts.xVar && !splomNames.includes(opts.xVar)) {
                        const meta = dataContext.getVariableMeta ? dataContext.getVariableMeta(opts.xVar) : null;
                        if (!meta || String(meta.type || '').toLowerCase() === 'numeric') {
                            splomNames.unshift(opts.xVar);
                        }
                    }
                    const cappedNames = splomNames.slice(0, 8);
                    if (splomNames.length > 8) {
                        notes.push(`SPLOM capped at 8 variables (first 8 of ${splomNames.length} displayed).`);
                    }

                    const seriesList = cappedNames.map((vName) => {
                        const col = dataContext.getColumn(vName) || [];
                        const tr = applySeriesTransform(slice.indices.map((i) => toNum(col[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                        totalDroppedNonPos += tr.droppedNonPositive;
                        return { label: `${vName}${tr.labelSuffix}`, values: tr.values };
                    });

                    let groupIndex = null;
                    let groupLabels = [];
                    if (grpCol) {
                        const gMap = new Map();
                        groupIndex = slice.indices.map((rIdx) => {
                            const lbl = formatLabel(dataContext, opts.groupVar, grpCol[rIdx]);
                            if (!gMap.has(lbl)) gMap.set(lbl, gMap.size);
                            return gMap.get(lbl);
                        });
                        groupLabels = Array.from(gMap.keys());
                    }

                    const corrMatrix = computeCorrelationMatrix(seriesList, opts.corrMethod || 'pearson');
                    const svg = renderMatrixSplomSvg({
                        seriesList,
                        corrMatrix,
                        groupIndex,
                        groupLabels,
                        subtitle: subTag || `${corrMatrix.method === 'spearman' ? 'Spearman' : 'Pearson'} r in upper triangle`
                    }, opts);

                    blocks.push({ type: 'chart', title: `Scatterplot Matrix (SPLOM)${slice.facetLabel ? ` — ${slice.facetLabel}` : ''}`, renderType: 'svg', svg });

                    if (opts.showSummaryTable) {
                        blocks.push(buildCorrelationTableBlock(corrMatrix, slice.facetLabel));
                    }
                    continue;
                }

                // 3B. XY Scatter, Connected Path, Bubble, Joint/Marginal
                const useFirstYAsX = !opts.xVar && yVars.length >= 2;
                const xName = useFirstYAsX ? yVars[0] : opts.xVar;
                const activeYNames = useFirstYAsX ? yVars.slice(1) : yVars;

                const xColRaw = dataContext.getColumn(xName) || [];
                const trX = applySeriesTransform(slice.indices.map((i) => toNum(xColRaw[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                totalDroppedNonPos += trX.droppedNonPositive;
                const xDispLabel = `${xName}${trX.labelSuffix}`;

                const sizeColRaw = (sub === 'bubble' && opts.sizeVar) ? (dataContext.getColumn(opts.sizeVar) || []) : null;
                const sizeVals = sizeColRaw ? slice.indices.map((i) => toNum(sizeColRaw[i])) : null;

                let groups = [];
                let yDispLabel = activeYNames[0];

                if (grpCol) {
                    const yColRaw = dataContext.getColumn(activeYNames[0]) || [];
                    const trY = applySeriesTransform(slice.indices.map((i) => toNum(yColRaw[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                    totalDroppedNonPos += trY.droppedNonPositive;
                    yDispLabel = `${activeYNames[0]}${trY.labelSuffix}`;

                    const gMap = new Map();
                    slice.indices.forEach((rIdx, loc) => {
                        const gLbl = formatLabel(dataContext, opts.groupVar, grpCol[rIdx]);
                        if (!gMap.has(gLbl)) gMap.set(gLbl, { x: [], y: [], size: [], rowLabels: [] });
                        const bucket = gMap.get(gLbl);
                        bucket.x.push(trX.values[loc]);
                        bucket.y.push(trY.values[loc]);
                        if (sizeVals) bucket.size.push(sizeVals[loc]);
                        bucket.rowLabels.push(String(rIdx + 1));
                    });
                    groups = Array.from(gMap.entries()).map(([label, obj]) => ({ label, ...obj }));
                } else {
                    groups = activeYNames.map((yName) => {
                        const yColRaw = dataContext.getColumn(yName) || [];
                        const trY = applySeriesTransform(slice.indices.map((i) => toNum(yColRaw[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                        totalDroppedNonPos += trY.droppedNonPositive;
                        return {
                            label: `${yName}${trY.labelSuffix}`,
                            x: trX.values,
                            y: trY.values,
                            size: sizeVals,
                            rowLabels: slice.indices.map((rIdx) => String(rIdx + 1))
                        };
                    });
                    yDispLabel = groups.length === 1 ? groups[0].label : 'Y Series';
                }

                const svg = renderScatterJointSvg({
                    xLabel: xDispLabel,
                    yLabel: yDispLabel,
                    sizeLabel: opts.sizeVar || '',
                    groups,
                    subtitle: subTag
                }, opts);

                blocks.push({
                    type: 'chart',
                    title: slice.facetLabel ? `${yDispLabel} vs. ${xDispLabel} (${slice.facetLabel})` : `${yDispLabel} vs. ${xDispLabel}`,
                    renderType: 'svg',
                    svg
                });

                // Bivariate correlation & fit table
                const allX = groups.flatMap((g) => g.x);
                const allY = groups.flatMap((g) => g.y);
                const corr = computeCorrelationMatrix([
                    { label: xDispLabel, values: allX },
                    { label: yDispLabel, values: allY }
                ], 'pearson');
                const modelToFit = opts.trendFit && opts.trendFit !== 'none' ? opts.trendFit : 'linear';
                const fit = fitParametricTrend(allX, allY, modelToFit, { confLevel: 0.95 });

                fitRows.push({
                    pair: slice.facetLabel ? `${yDispLabel} ~ ${xDispLabel} [${slice.facetLabel}]` : `${yDispLabel} ~ ${xDispLabel}`,
                    n: corr.n[0][1],
                    r: fmtNum(corr.r[0][1], 4),
                    pCorr: formatPValue(corr.p[0][1]),
                    model: modelToFit.toUpperCase(),
                    equation: fit.ok ? fit.equation : '—',
                    r2: fit.ok ? fmtNum(fit.r2, 4) : '—',
                    rmse: fit.ok ? fmtNum(fit.rmse, 4) : '—'
                });
            }

            if (opts.showSummaryTable && fitRows.length > 0) {
                blocks.push({
                    type: 'table',
                    title: 'Bivariate Relationship & Trend Fit Summary',
                    columns: [
                        { key: 'pair', label: 'Relationship (Y ~ X)', align: 'left' },
                        { key: 'n', label: 'Valid N', align: 'right' },
                        { key: 'r', label: 'Pearson r', align: 'right' },
                        { key: 'pCorr', label: 'p (r)', align: 'right' },
                        { key: 'model', label: 'Fit Model', align: 'left' },
                        { key: 'equation', label: 'Equation', align: 'left' },
                        { key: 'r2', label: 'R²', align: 'right' },
                        { key: 'rmse', label: 'RMSE', align: 'right' }
                    ],
                    rows: fitRows
                });
            }
        }

        // =====================================================================
        // FAMILY 4: MULTI-SERIES & STRUCTURE
        // =====================================================================
        else if (fam === 'multi-structure') {
            const xRawCol = opts.xVar ? (dataContext.getColumn(opts.xVar) || []) : null;
            const grpCol = opts.groupVar ? (dataContext.getColumn(opts.groupVar) || []) : null;

            for (const slice of slices) {
                const subTag = slice.facetLabel ? `Facet: ${slice.facetLabel}` : '';

                // 4A. Correlation Heatmap
                if (sub === 'corr-heatmap') {
                    const seriesList = yVars.map((vName) => {
                        const col = dataContext.getColumn(vName) || [];
                        const tr = applySeriesTransform(slice.indices.map((i) => toNum(col[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                        totalDroppedNonPos += tr.droppedNonPositive;
                        return { label: `${vName}${tr.labelSuffix}`, values: tr.values };
                    });
                    const corrMatrix = computeCorrelationMatrix(seriesList, opts.corrMethod || 'pearson');
                    const svg = renderHeatmapSvg({ corrMatrix, subtitle: subTag }, opts);
                    blocks.push({ type: 'chart', title: `Correlation Heatmap${slice.facetLabel ? ` — ${slice.facetLabel}` : ''}`, renderType: 'svg', svg });
                    if (opts.showSummaryTable) {
                        blocks.push(buildCorrelationTableBlock(corrMatrix, slice.facetLabel));
                    }
                    continue;
                }

                // 4B. Parallel Coordinates / Profile Plot
                if (sub === 'parallel-profile') {
                    const seriesList = yVars.map((vName) => {
                        const col = dataContext.getColumn(vName) || [];
                        const tr = applySeriesTransform(slice.indices.map((i) => toNum(col[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                        totalDroppedNonPos += tr.droppedNonPositive;
                        return { label: `${vName}${tr.labelSuffix}`, values: tr.values };
                    });
                    let groupIndex = null;
                    let groupLabels = [];
                    if (grpCol) {
                        const gMap = new Map();
                        groupIndex = slice.indices.map((rIdx) => {
                            const lbl = formatLabel(dataContext, opts.groupVar, grpCol[rIdx]);
                            if (!gMap.has(lbl)) gMap.set(lbl, gMap.size);
                            return gMap.get(lbl);
                        });
                        groupLabels = Array.from(gMap.keys());
                    }

                    const svg = renderParallelProfileSvg({
                        seriesList,
                        groupIndex,
                        groupLabels,
                        subtitle: subTag
                    }, opts);
                    blocks.push({ type: 'chart', title: `Parallel Coordinates / Profile Plot${slice.facetLabel ? ` — ${slice.facetLabel}` : ''}`, renderType: 'svg', svg });

                    if (opts.showSummaryTable) {
                        const pRows = seriesList.map((s) => {
                            const st = computeSummaryStats(s.values, 'r6');
                            return {
                                variable: s.label, n: st.n,
                                mean: fmtNum(st.mean, 4), sd: fmtNum(st.sd, 4),
                                min: fmtNum(st.min, 4), max: fmtNum(st.max, 4)
                            };
                        });
                        blocks.push({
                            type: 'table',
                            title: `Profile Variable Scaling Summary${slice.facetLabel ? ` (${slice.facetLabel})` : ''}`,
                            columns: [
                                { key: 'variable', label: 'Variable', align: 'left' },
                                { key: 'n', label: 'Valid N', align: 'right' },
                                { key: 'mean', label: 'Mean', align: 'right' },
                                { key: 'sd', label: 'SD', align: 'right' },
                                { key: 'min', label: 'Min', align: 'right' },
                                { key: 'max', label: 'Max', align: 'right' }
                            ],
                            rows: pRows
                        });
                    }
                    continue;
                }

                // 4C. Clustered Bar, Stacked Bar, 100% Stacked Bar, Stacked Area
                const catSourceCol = xRawCol || grpCol;
                const catVarName = xRawCol ? opts.xVar : (grpCol ? opts.groupVar : '');
                const pivotByGroup = Boolean(xRawCol && grpCol && yVars.length === 1);

                let categories = [];
                let seriesList = [];

                if (catSourceCol) {
                    const catBuckets = new Map();
                    for (const rIdx of slice.indices) {
                        const cLbl = formatLabel(dataContext, catVarName, catSourceCol[rIdx]);
                        if (!catBuckets.has(cLbl)) catBuckets.set(cLbl, []);
                        catBuckets.get(cLbl).push(rIdx);
                    }
                    categories = Array.from(catBuckets.keys());

                    if (pivotByGroup) {
                        const yCol = dataContext.getColumn(yVars[0]) || [];
                        const gNames = [];
                        const gSeen = new Set();
                        for (const rIdx of slice.indices) {
                            const gl = formatLabel(dataContext, opts.groupVar, grpCol[rIdx]);
                            if (!gSeen.has(gl)) { gSeen.add(gl); gNames.push(gl); }
                        }
                        seriesList = gNames.map((gLbl) => ({
                            label: gLbl,
                            values: categories.map((cLbl) => {
                                const rowsInCat = catBuckets.get(cLbl).filter((rIdx) => formatLabel(dataContext, opts.groupVar, grpCol[rIdx]) === gLbl);
                                return aggregateValues(rowsInCat.map((rIdx) => toNum(yCol[rIdx])), opts.aggMethod);
                            })
                        }));
                    } else {
                        seriesList = yVars.map((vName) => {
                            const col = dataContext.getColumn(vName) || [];
                            return {
                                label: vName,
                                values: categories.map((cLbl) => {
                                    const rowsInCat = catBuckets.get(cLbl);
                                    return aggregateValues(rowsInCat.map((rIdx) => toNum(col[rIdx])), opts.aggMethod);
                                })
                            };
                        });
                    }
                } else {
                    // No Category/Group assigned: compare across observation rows (capped at 60)
                    const useIdx = slice.indices.slice(0, 60);
                    if (slice.indices.length > 60) {
                        notes.push(`Unaggregated bar/area chart displays first 60 of ${slice.indices.length} rows. Assign a Category/Time variable to aggregate.`);
                    }
                    categories = useIdx.map((rIdx) => String(rIdx + 1));
                    seriesList = yVars.map((vName) => {
                        const col = dataContext.getColumn(vName) || [];
                        const tr = applySeriesTransform(useIdx.map((i) => toNum(col[i])), opts.transform, { seasonalPeriod: opts.seasonalPeriod });
                        totalDroppedNonPos += tr.droppedNonPositive;
                        return { label: `${vName}${tr.labelSuffix}`, values: tr.values };
                    });
                }

                const aggLabel = catSourceCol ? `${opts.aggMethod.toUpperCase()} of ${yVars.join(', ')}` : 'Value';
                const svg = renderCategoricalSvg({
                    categories,
                    seriesList,
                    xLabel: catVarName || 'Observation',
                    yLabel: aggLabel,
                    subtitle: subTag
                }, opts);

                blocks.push({
                    type: 'chart',
                    title: slice.facetLabel ? `Multi-Series Chart — ${slice.facetLabel}` : 'Multi-Series Chart',
                    renderType: 'svg',
                    svg
                });

                if (opts.showSummaryTable) {
                    const cols = [
                        { key: 'category', label: catVarName || 'Observation', align: 'left' },
                        ...seriesList.map((s, idx) => ({ key: `s_${idx}`, label: s.label, align: 'right' }))
                    ];
                    const tRows = categories.slice(0, 50).map((cat, cIdx) => {
                        const row = { category: cat };
                        seriesList.forEach((s, sIdx) => {
                            row[`s_${sIdx}`] = fmtNum(s.values[cIdx], 4);
                        });
                        return row;
                    });
                    blocks.push({
                        type: 'table',
                        title: `Category Values (${catSourceCol ? opts.aggMethod.toUpperCase() : 'RAW'})${slice.facetLabel ? ` — ${slice.facetLabel}` : ''}`,
                        columns: cols,
                        rows: tRows
                    });
                }
            }
        }

        // Technical Notices (no narrative conclusions, pure computation metadata)
        if (totalDroppedNonPos > 0) {
            blocks.push({
                type: 'notice',
                level: 'warning',
                title: 'Natural Log Domain Notice',
                message: `${totalDroppedNonPos} non-positive observation(s) (≤ 0) were set to missing during ln(Y) transformation.`
            });
        }
        if (opts.transform !== 'level') {
            notes.unshift(`Applied non-destructive transformation: ${opts.transform.toUpperCase()}.`);
        }
        if (notes.length > 0) {
            blocks.push({
                type: 'notice',
                level: 'info',
                title: 'Technical Notes',
                message: notes.join(' ')
            });
        }

        return {
            title: 'Trend & Data Visualization',
            subtitle: `${fam.toUpperCase()} · ${sub.toUpperCase()}`,
            blocks
        };
    }
};

function buildCorrelationTableBlock(corrMatrix, facetLabel = '') {
    const labels = corrMatrix.labels;
    const columns = [
        { key: 'var', label: 'Variable', align: 'left' },
        ...labels.map((lbl, idx) => ({ key: `c_${idx}`, label: lbl, align: 'right' }))
    ];
    const rows = labels.map((lbl, r) => {
        const row = { var: lbl };
        labels.forEach((_, c) => {
            const rv = corrMatrix.r[r][c];
            const pv = corrMatrix.p[r][c];
            if (r === c) row[`c_${c}`] = '1.000';
            else if (!Number.isFinite(rv)) row[`c_${c}`] = '—';
            else row[`c_${c}`] = `${rv.toFixed(3)} (${pv < 0.001 ? '<.001' : pv.toFixed(3)})`;
        });
        return row;
    });
    return {
        type: 'table',
        title: `${corrMatrix.method === 'spearman' ? 'Spearman' : 'Pearson'} Correlation Matrix${facetLabel ? ` — ${facetLabel}` : ''}`,
        subtitle: 'Cell format: r (two-tailed p-value)',
        columns,
        rows
    };
}

export default vizTrendPlotsModule;
