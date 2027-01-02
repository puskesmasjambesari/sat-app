/**
 * js/core/charts/vizRenderers.js
 * Shared High-Level SVG Chart Renderers for Statistikian Analytic Tools (SAT)
 * Covers 4 visual families:
 *   1. Time & Trend (renderTimeTrendSvg)
 *   2. Distribution & Uncertainty (renderDistributionSvg)
 *   3. XY & Relationships (renderScatterJointSvg, renderMatrixSplomSvg)
 *   4. Multi-Series & Structure (renderCategoricalSvg, renderHeatmapSvg, renderParallelProfileSvg)
 * Pure inline SVG output for lossless export via js/ui/exportEngine.js.
 */

import {
    getPalette,
    getSeriesColor,
    getSeriesDash,
    getSeriesMarker,
    escapeXml,
    truncateLabel,
    fmtNum,
    fmtAxisTick,
    computeNiceTicks,
    createScale,
    createBandScale,
    selectVisibleCategoryTicks,
    computeMultiPanelGrid,
    buildSvgWrapper,
    renderAxesFrame,
    renderMarker,
    renderPolylinePath,
    renderAreaPath,
    renderBandPath,
    renderReferenceLines,
    renderShadedRegions,
    renderAnnotationBox,
    renderLegend
} from './chartCore.js';

import {
    filterFinite,
    computeSummaryStats,
    computeHistogramBins,
    computeKDE,
    computeBoxplotStats,
    computeECDF,
    computeQQPPPoints,
    fitParametricTrend,
    computeMovingAverage,
    computeLoessSmooth,
    computeHpFilter,
    computeConfidenceEllipse,
    computeGroupIntervals,
    computeSeasonalSubseries
} from './vizMathCore.js';

import { normalPDF, normalCDF } from '../math/distributions.js';

/**
 * Deterministic jitter in [-1, 1] so SVG output is 100% reproducible across runs.
 */
function deterministicJitter(index, seed = 17) {
    let x = Math.imul((index + 1) ^ seed, 2654435761) >>> 0;
    x ^= x >>> 13;
    x = Math.imul(x, 1274126177) >>> 0;
    x ^= x >>> 16;
    return (x / 4294967295) * 2 - 1;
}

/**
 * Computes chart pixel dimensions from aspect preset.
 */
function resolveDimensions(opts = {}, defaultW = 840, defaultH = 440) {
    const preset = opts.aspectPreset || 'standard';
    if (preset === 'wide') return { width: 920, height: 390 };
    if (preset === 'tall') return { width: 820, height: 520 };
    if (preset === 'square') return { width: 680, height: 640 };
    return {
        width: opts.width || defaultW,
        height: opts.height || defaultH
    };
}

/**
 * Builds standard reference lines array from options + numeric values.
 */
function buildAutoRefLines(values, opts = {}, orientation = 'horizontal') {
    const lines = [];
    const stats = computeSummaryStats(values, 'r6');

    if (opts.refZero) {
        lines.push({ orientation, value: 0, label: '0', color: '#475569', dash: '4,3', strokeWidth: 1.1 });
    }
    if (opts.refMean && Number.isFinite(stats.mean)) {
        lines.push({ orientation, value: stats.mean, label: `Mean (${fmtNum(stats.mean, 2)})`, color: '#b91c1c', dash: '6,3', strokeWidth: 1.2 });
    }
    if (opts.refMedian && Number.isFinite(stats.median)) {
        lines.push({ orientation, value: stats.median, label: `Med (${fmtNum(stats.median, 2)})`, color: '#047857', dash: '2,3', strokeWidth: 1.2 });
    }
    if (opts.refSd1 && Number.isFinite(stats.mean) && Number.isFinite(stats.sd) && stats.sd > 0) {
        lines.push({ orientation, value: stats.mean + stats.sd, label: '+1 SD', color: '#64748b', dash: '3,3', strokeWidth: 1 });
        lines.push({ orientation, value: stats.mean - stats.sd, label: '-1 SD', color: '#64748b', dash: '3,3', strokeWidth: 1 });
    }
    if (opts.refSd2 && Number.isFinite(stats.mean) && Number.isFinite(stats.sd) && stats.sd > 0) {
        lines.push({ orientation, value: stats.mean + 2 * stats.sd, label: '+2 SD', color: '#94a3b8', dash: '2,3', strokeWidth: 1 });
        lines.push({ orientation, value: stats.mean - 2 * stats.sd, label: '-2 SD', color: '#94a3b8', dash: '2,3', strokeWidth: 1 });
    }
    if (Number.isFinite(opts.refCustomY)) {
        lines.push({ orientation, value: opts.refCustomY, label: `Ref (${fmtNum(opts.refCustomY, 2)})`, color: '#7c3aed', dash: '5,3', strokeWidth: 1.2 });
    }
    return lines;
}

/**
 * Generates significance star suffix for correlation displays.
 */
function pStars(p) {
    if (!Number.isFinite(p)) return '';
    if (p < 0.001) return '***';
    if (p < 0.01) return '**';
    if (p < 0.05) return '*';
    return '';
}

/**
 * Interpolates a diverging heatmap color for r in [-1, 1].
 */
function corrColor(r, isMono = false) {
    if (!Number.isFinite(r)) return '#f1f5f9';
    const clamped = Math.max(-1, Math.min(1, r));
    const mag = Math.abs(clamped);

    if (isMono) {
        const g = Math.round(255 - mag * 175);
        return `rgb(${g},${g},${g})`;
    }

    // Blue (-1) -> White (0) -> Red (+1)
    if (clamped >= 0) {
        const R = Math.round(255 - mag * (255 - 192));
        const G = Math.round(255 - mag * (255 - 57));
        const B = Math.round(255 - mag * (255 - 43));
        return `rgb(${R},${G},${B})`;
    }
    const R = Math.round(255 - mag * (255 - 31));
    const G = Math.round(255 - mag * (255 - 78));
    const B = Math.round(255 - mag * (255 - 121));
    return `rgb(${R},${G},${B})`;
}

/**
 * Computes nice X ticks for either numeric X or discrete/label X indices.
 */
function prepareTimeXAxis(xNumeric, xLabels, isNumericX, plotRect) {
    const n = xLabels.length;
    if (isNumericX && xNumeric && xNumeric.length === n) {
        const finiteX = filterFinite(xNumeric);
        const minX = finiteX.length > 0 ? Math.min(...finiteX) : 0;
        const maxX = finiteX.length > 0 ? Math.max(...finiteX) : Math.max(1, n - 1);
        const xTicksObj = computeNiceTicks(minX, maxX, { targetTicks: 7, padRatio: 0.02 });
        const xScale = createScale(xTicksObj.min, xTicksObj.max, plotRect.x, plotRect.x + plotRect.width, false);
        return {
            xType: 'numeric',
            xScale,
            xTicks: xTicksObj.ticks,
            xRotate: false,
            posAt: (i) => xScale(xNumeric[i]),
            xValAt: (i) => xNumeric[i]
        };
    }

    const xScale = createScale(0, Math.max(1, n - 1), plotRect.x + 8, plotRect.x + plotRect.width - 8, false);
    const vis = selectVisibleCategoryTicks(xLabels, plotRect.width, 58);
    const xTicks = vis.indices.map((idx) => ({
        pos: n === 1 ? plotRect.x + plotRect.width / 2 : xScale(idx),
        label: xLabels[idx]
    }));
    return {
        xType: 'category',
        xScale,
        xTicks,
        xRotate: vis.rotate,
        posAt: (i) => (n === 1 ? plotRect.x + plotRect.width / 2 : xScale(i)),
        xValAt: (i) => i + 1
    };
}

/**
 * ============================================================================
 * 1. TIME & TREND RENDERER
 * ============================================================================
 */
export function renderTimeTrendSvg(payload, opts = {}) {
    const {
        seriesList = [],       // [{ label, values, axis: 'left'|'right' }]
        xLabels = [],
        xNumeric = null,
        isNumericX = false,
        xAxisLabel = '',
        yLeftLabel = '',
        yRightLabel = '',
        shadedBands = [],      // [{ startIdx, endIdx, label }]
        panelEntities = null,  // [{ label, xIdx, values }] for panel-spaghetti
        title = '',
        subtitle = '',
        footnote = ''
    } = payload;

    const subType = opts.subType || 'line-symbol';
    const paletteKey = opts.palette || 'eviews';
    const pal = getPalette(paletteKey);

    // Special case A: Seasonal Subseries / Cycle Plot
    if (subType === 'seasonal-subseries') {
        return renderSeasonalSubseriesSvg(payload, opts);
    }

    // Special case B: Panel Spaghetti + Cross-Sectional Mean
    if (subType === 'panel-spaghetti' && panelEntities && panelEntities.length > 0) {
        return renderPanelSpaghettiSvg(payload, opts);
    }

    // Special case C: EViews 2-Panel HP Filter (Trend & Cycle)
    if (opts.smoother === 'hp' && opts.hpLayout === 'two-panel' && seriesList.length >= 1) {
        return renderHpTwoPanelSvg(payload, opts);
    }

    // Special case D: Multiple Series as Small Multiples
    if (opts.multiSeriesMode === 'small-multiples' && seriesList.length > 1) {
        return renderTimeSmallMultiplesSvg(payload, opts);
    }

    // Standard Single Graph (supports Single Series, Multi-Series, Dual Y-Axis, Overlays)
    const { width, height } = resolveDimensions(opts, 860, 450);
    const leftSeries = seriesList.filter((s) => s.axis !== 'right');
    const rightSeries = seriesList.filter((s) => s.axis === 'right');
    const activeLeft = leftSeries.length > 0 ? leftSeries : seriesList;
    const activeRight = leftSeries.length > 0 ? rightSeries : [];
    const hasDualY = activeRight.length > 0;

    const legendPos = opts.legendPos || (seriesList.length > 1 || opts.trendFit !== 'none' || opts.smoother !== 'none' ? 'bottom' : 'none');
    const padTop = title ? (subtitle ? 58 : 44) : 22;
    const padLeft = 68;
    const padRight = hasDualY ? 68 : (legendPos === 'right' ? 190 : 24);
    const padBottom = (legendPos === 'bottom' ? 84 : 56) + (footnote ? 14 : 0);

    const plotRect = {
        x: padLeft,
        y: padTop + (legendPos === 'top' ? 24 : 0),
        width: width - padLeft - padRight,
        height: height - padTop - padBottom - (legendPos === 'top' ? 24 : 0)
    };

    const xAxis = prepareTimeXAxis(xNumeric, xLabels, isNumericX, plotRect);
    const n = xLabels.length;

    // Gather Y extents for Left & Right axes
    const collectValues = (list) => {
        const vals = [];
        for (const s of list) {
            for (const v of s.values) {
                if (Number.isFinite(v)) vals.push(v);
            }
        }
        return vals;
    };

    const leftVals = collectValues(activeLeft);
    const rightVals = collectValues(activeRight);

    const yLeftMinRaw = leftVals.length > 0 ? Math.min(...leftVals) : 0;
    const yLeftMaxRaw = leftVals.length > 0 ? Math.max(...leftVals) : 1;
    const yLeftTicks = computeNiceTicks(yLeftMinRaw, yLeftMaxRaw, {
        includeZero: Boolean(opts.yIncludeZero || subType === 'bar' || subType === 'spike' || subType === 'area'),
        logScale: Boolean(opts.yLogScale),
        customMin: opts.yMin,
        customMax: opts.yMax,
        targetTicks: 6
    });
    const yLeftScale = createScale(yLeftTicks.min, yLeftTicks.max, plotRect.y + plotRect.height, plotRect.y, yLeftTicks.isLog);

    let yRightTicks = null;
    let yRightScale = null;
    if (hasDualY && rightVals.length > 0) {
        yRightTicks = computeNiceTicks(Math.min(...rightVals), Math.max(...rightVals), {
            includeZero: Boolean(opts.yIncludeZero),
            logScale: Boolean(opts.yRightLogScale),
            targetTicks: 6
        });
        yRightScale = createScale(yRightTicks.min, yRightTicks.max, plotRect.y + plotRect.height, plotRect.y, yRightTicks.isLog);
    }

    const clipId = `clip-ts-${Math.abs(Math.round(width * 31 + n * 7))}`;
    const defs = `<clipPath id="${clipId}"><rect x="${plotRect.x}" y="${plotRect.y}" width="${plotRect.width}" height="${plotRect.height}"/></clipPath>`;

    const body = [];

    // 1. Shaded event / recession bands (behind gridlines/series)
    if (shadedBands && shadedBands.length > 0) {
        const mapped = shadedBands.map((b) => ({
            x1: xAxis.posAt(Math.max(0, Math.min(n - 1, b.startIdx))),
            x2: xAxis.posAt(Math.max(0, Math.min(n - 1, b.endIdx))),
            label: b.label,
            fill: '#94a3b8',
            opacity: 0.18
        }));
        body.push(renderShadedRegions(mapped, plotRect));
    }

    // 2. Axes Frame & Gridlines
    const defaultLeftLbl = yLeftLabel || (activeLeft.length === 1 ? activeLeft[0].label : 'Value');
    const defaultRightLbl = yRightLabel || (activeRight.length === 1 ? activeRight[0].label : 'Right Axis');
    body.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: xAxis.xType,
        xScale: xAxis.xScale,
        xTicks: xAxis.xTicks,
        xLabel: xAxisLabel,
        xRotate: xAxis.xRotate,
        yLeftScale,
        yLeftTicks,
        yLeftLabel: defaultLeftLbl,
        yLeftColor: hasDualY ? getSeriesColor(0, paletteKey) : null,
        yRightScale,
        yRightTicks,
        yRightLabel: hasDualY ? defaultRightLbl : '',
        yRightColor: hasDualY ? getSeriesColor(activeLeft.length, paletteKey) : null
    }));

    // 3. Reference lines (using Left Y scale)
    const refLines = buildAutoRefLines(leftVals, opts, 'horizontal');
    body.push(renderReferenceLines(refLines, xAxis.xScale, yLeftScale, plotRect));

    // 4. Data Series rendering inside clipPath
    const seriesSvg = [];
    const legendItems = [];
    const annotationLines = [];

    const baselineYLeft = yLeftScale.isLog
        ? plotRect.y + plotRect.height
        : Math.max(plotRect.y, Math.min(plotRect.y + plotRect.height, yLeftScale(0)));

    // Special Area Band (Min-Max / Envelope across 2+ series)
    if (subType === 'area-band' && activeLeft.length >= 2) {
        const upperPts = [];
        const lowerPts = [];
        const meanPts = [];
        for (let i = 0; i < n; i++) {
            const valsAtI = activeLeft.map((s) => s.values[i]).filter(Number.isFinite);
            if (valsAtI.length >= 2) {
                const px = xAxis.posAt(i);
                upperPts.push({ x: px, y: yLeftScale(Math.max(...valsAtI)) });
                lowerPts.push({ x: px, y: yLeftScale(Math.min(...valsAtI)) });
                const avg = valsAtI.reduce((a, b) => a + b, 0) / valsAtI.length;
                meanPts.push({ x: px, y: yLeftScale(avg) });
            } else {
                upperPts.push(null);
                lowerPts.push(null);
                meanPts.push(null);
            }
        }
        const bandCol = getSeriesColor(0, paletteKey);
        seriesSvg.push(renderBandPath(upperPts, lowerPts, { fill: bandCol, opacity: 0.22, stroke: bandCol, strokeDash: '3,3' }));
        seriesSvg.push(renderPolylinePath(meanPts, { stroke: bandCol, strokeWidth: 2 }));
        legendItems.push({ label: 'Range Band (Min–Max)', color: bandCol, glyph: 'box', opacity: 0.35 });
        legendItems.push({ label: 'Cross-Series Mean', color: bandCol, glyph: 'line' });
    } else {
        const barSeriesList = seriesList.filter((_, idx) => subType === 'bar' || (subType === 'mixed' && idx === 0));
        const barCount = Math.max(1, barSeriesList.length);
        const stepPx = n > 1 ? plotRect.width / n : plotRect.width * 0.4;
        const clusterW = Math.max(3, Math.min(34, stepPx * 0.72));
        const singleBarW = Math.max(1.5, clusterW / barCount);

        let barIdxCursor = 0;
        seriesList.forEach((s, sIdx) => {
            const isRight = hasDualY && s.axis === 'right';
            const ySc = isRight ? yRightScale : yLeftScale;
            const col = getSeriesColor(sIdx, paletteKey);
            const dash = getSeriesDash(sIdx, paletteKey);
            const marker = getSeriesMarker(sIdx);
            const suffix = isRight ? ' [R]' : (hasDualY ? ' [L]' : '');

            const pts = s.values.map((v, i) => (
                Number.isFinite(v) ? { x: xAxis.posAt(i), y: ySc(v), rawVal: v, idx: i } : null
            ));

            const isBarSeries = subType === 'bar' || (subType === 'mixed' && sIdx === 0);

            if (isBarSeries) {
                const baseY = ySc.isLog
                    ? plotRect.y + plotRect.height
                    : Math.max(plotRect.y, Math.min(plotRect.y + plotRect.height, ySc(0)));
                const bOffset = -clusterW / 2 + barIdxCursor * singleBarW;
                barIdxCursor++;

                for (let i = 0; i < pts.length; i++) {
                    const pt = pts[i];
                    if (!pt || !Number.isFinite(pt.y)) continue;
                    const top = Math.min(pt.y, baseY);
                    const h = Math.max(0.8, Math.abs(baseY - pt.y));
                    const tip = `${s.label} (${xLabels[i]}): ${fmtNum(pt.rawVal, 4)}`;
                    seriesSvg.push(`<rect x="${(pt.x + bOffset).toFixed(1)}" y="${top.toFixed(1)}" width="${Math.max(1.2, singleBarW - 0.6).toFixed(1)}" height="${h.toFixed(1)}" fill="${col}" fill-opacity="0.78" stroke="${col}" stroke-width="0.6"><title>${escapeXml(tip)}</title></rect>`);
                }
                legendItems.push({ label: s.label + suffix, color: col, glyph: 'bar' });
            } else if (subType === 'spike') {
                const baseY = ySc.isLog
                    ? plotRect.y + plotRect.height
                    : Math.max(plotRect.y, Math.min(plotRect.y + plotRect.height, ySc(0)));
                for (let i = 0; i < pts.length; i++) {
                    const pt = pts[i];
                    if (!pt || !Number.isFinite(pt.y)) continue;
                    const tip = `${s.label} (${xLabels[i]}): ${fmtNum(pt.rawVal, 4)}`;
                    seriesSvg.push(`<line x1="${pt.x.toFixed(1)}" y1="${baseY.toFixed(1)}" x2="${pt.x.toFixed(1)}" y2="${pt.y.toFixed(1)}" stroke="${col}" stroke-width="1.6"><title>${escapeXml(tip)}</title></line>`);
                    if (n <= 80) {
                        seriesSvg.push(renderMarker('circle', pt.x, pt.y, 2.5, col, '#ffffff', 0.6, tip));
                    }
                }
                legendItems.push({ label: s.label + suffix, color: col, glyph: 'line', marker: n <= 80 ? 'circle' : null });
            } else {
                if (subType === 'area') {
                    const baseY = isRight
                        ? (ySc.isLog ? plotRect.y + plotRect.height : Math.max(plotRect.y, Math.min(plotRect.y + plotRect.height, ySc(0))))
                        : baselineYLeft;
                    seriesSvg.push(renderAreaPath(pts, baseY, { fill: col, opacity: 0.20 }));
                }
                seriesSvg.push(renderPolylinePath(pts, { stroke: col, strokeWidth: 1.9, dash }));

                const showSymbols = subType === 'line-symbol' && n <= 120;
                if (showSymbols) {
                    const symStep = n > 60 ? 2 : 1;
                    for (let i = 0; i < pts.length; i += symStep) {
                        const pt = pts[i];
                        if (!pt || !Number.isFinite(pt.y)) continue;
                        const tip = `${s.label} (${xLabels[i]}): ${fmtNum(pt.rawVal, 4)}`;
                        seriesSvg.push(renderMarker(marker, pt.x, pt.y, n > 40 ? 2.4 : 3.2, col, '#ffffff', 0.7, tip));
                    }
                }
                legendItems.push({ label: s.label + suffix, color: col, dash, glyph: 'line', marker: showSymbols ? marker : null });
            }

            // Outlier tagging for primary series if enabled
            if (opts.labelOutliers && sIdx === 0) {
                const bp = computeBoxplotStats(s.values, { quantileMethod: 'r6', rowLabels: xLabels });
                if (bp && bp.allOutliers.length > 0) {
                    const outSet = new Set(bp.allOutliers.map((o) => o.rowIndex - 1));
                    let tagged = 0;
                    for (const idx of outSet) {
                        if (tagged >= 12) break;
                        const pt = pts[idx];
                        if (!pt || !Number.isFinite(pt.y)) continue;
                        seriesSvg.push(renderMarker('circle', pt.x, pt.y, 4.2, 'none', '#dc2626', 1.4));
                        seriesSvg.push(`<text x="${(pt.x + 5).toFixed(1)}" y="${(pt.y - 4).toFixed(1)}" font-size="9" font-weight="600" fill="#b91c1c">${escapeXml(truncateLabel(xLabels[idx], 10))}</text>`);
                        tagged++;
                    }
                }
            }
        });
    }

    // 5. Trend & Smoothing Overlays (applied on primary series or each left series if <= 2)
    const overlayTargets = activeLeft.slice(0, activeLeft.length <= 2 ? activeLeft.length : 1);
    const xCoordVals = Array.from({ length: n }, (_, i) => xAxis.xValAt(i));

    overlayTargets.forEach((s, tIdx) => {
        const ovColor = tIdx === 0 ? '#dc2626' : '#0f766e';

        // 5a. Parametric Trend Fit + CI/PI Bands
        if (opts.trendFit && opts.trendFit !== 'none') {
            const fit = s.precomputedFit || fitParametricTrend(xCoordVals, s.values, opts.trendFit, { confLevel: 0.95 });
            if (fit && fit.ok && fit.curvePoints.length >= 2) {
                const mapX = (xv) => (xAxis.xType === 'numeric' ? xAxis.xScale(xv) : xAxis.xScale(xv - 1));
                const mainPts = fit.curvePoints.map((p) => ({ x: mapX(p.x), y: yLeftScale(p.y) }));

                if (opts.showPiBand) {
                    const piU = fit.curvePoints.map((p) => ({ x: mapX(p.x), y: yLeftScale(p.piHigh) }));
                    const piL = fit.curvePoints.map((p) => ({ x: mapX(p.x), y: yLeftScale(p.piLow) }));
                    seriesSvg.push(renderBandPath(piU, piL, { fill: ovColor, opacity: 0.08, stroke: ovColor, strokeDash: '2,3' }));
                }
                if (opts.showCiBand) {
                    const ciU = fit.curvePoints.map((p) => ({ x: mapX(p.x), y: yLeftScale(p.ciHigh) }));
                    const ciL = fit.curvePoints.map((p) => ({ x: mapX(p.x), y: yLeftScale(p.ciLow) }));
                    seriesSvg.push(renderBandPath(ciU, ciL, { fill: ovColor, opacity: 0.16 }));
                }

                seriesSvg.push(renderPolylinePath(mainPts, { stroke: ovColor, strokeWidth: 2.1, dash: '6,3' }));
                legendItems.push({ label: `${opts.trendFit.toUpperCase()} Fit (${truncateLabel(s.label, 14)})`, color: ovColor, dash: '6,3', glyph: 'line' });

                if (opts.showEquation && tIdx === 0) {
                    annotationLines.push(fit.equation);
                    annotationLines.push(`R² = ${fmtNum(fit.r2, 4)}, Adj. R² = ${fmtNum(fit.adjR2, 4)}, RMSE = ${fmtNum(fit.rmse, 3)}`);
                }
            }
        }

        // 5b. Non-Parametric Smoothers & Filters (MA / LOESS / HP Filter)
        if (opts.smoother === 'sma-centered' || opts.smoother === 'sma-trailing' || opts.smoother === 'ema') {
            const win = opts.maWindow || 5;
            const smoothed = computeMovingAverage(s.values, { method: opts.smoother, window: win });
            const smPts = smoothed.map((v, i) => (Number.isFinite(v) ? { x: xAxis.posAt(i), y: yLeftScale(v) } : null));
            const smCol = '#d97706';
            seriesSvg.push(renderPolylinePath(smPts, { stroke: smCol, strokeWidth: 2.1 }));
            const tag = opts.smoother === 'ema' ? `EMA(${win})` : (opts.smoother === 'sma-trailing' ? `Trailing MA(${win})` : `Centered MA(${win})`);
            legendItems.push({ label: `${tag} (${truncateLabel(s.label, 12)})`, color: smCol, glyph: 'line' });
        } else if (opts.smoother === 'loess') {
            const span = opts.loessSpan || 0.5;
            const deg = opts.loessDegree || 1;
            const loPtsRaw = computeLoessSmooth(xCoordVals, s.values, { span, degree: deg });
            const mapX = (xv) => (xAxis.xType === 'numeric' ? xAxis.xScale(xv) : xAxis.xScale(xv - 1));
            const loPts = loPtsRaw.map((p) => ({ x: mapX(p.x), y: yLeftScale(p.y) }));
            const loCol = '#7c3aed';
            seriesSvg.push(renderPolylinePath(loPts, { stroke: loCol, strokeWidth: 2.2 }));
            legendItems.push({ label: `LOESS (α=${span}, d=${deg})`, color: loCol, glyph: 'line' });
        } else if (opts.smoother === 'hp') {
            const lam = opts.hpLambda || 1600;
            const hp = computeHpFilter(s.values, lam);
            const hpPts = hp.trend.map((v, i) => (Number.isFinite(v) ? { x: xAxis.posAt(i), y: yLeftScale(v) } : null));
            const hpCol = '#dc2626';
            seriesSvg.push(renderPolylinePath(hpPts, { stroke: hpCol, strokeWidth: 2.2 }));
            legendItems.push({ label: `HP Trend (λ=${lam})`, color: hpCol, glyph: 'line' });
        }
    });

    body.push(`<g clip-path="url(#${clipId})">${seriesSvg.join('')}</g>`);

    // 6. Annotation Box (Equation & R²)
    if (annotationLines.length > 0) {
        body.push(renderAnnotationBox(annotationLines, plotRect.x + 10, plotRect.y + 10, { paletteKey }));
    }

    // 7. Legend
    if (legendPos !== 'none' && legendItems.length > 0) {
        const legLayout = {
            width,
            plotRect,
            x: plotRect.x + plotRect.width + 14,
            y: legendPos === 'top' ? (padTop + 4) : (legendPos === 'right' ? plotRect.y : height - (footnote ? 38 : 24))
        };
        body.push(renderLegend(legendItems, legendPos, legLayout, paletteKey));
    }

    return buildSvgWrapper(width, height, body.join(''), {
        paletteKey,
        defs,
        title: title || (seriesList.length === 1 ? seriesList[0].label : 'Time & Trend Plot'),
        subtitle,
        footnote
    });
}

/**
 * Helper: EViews-style 2-Panel Hodrick-Prescott Filter (Top: Actual + Trend; Bottom: Cycle).
 */
function renderHpTwoPanelSvg(payload, opts) {
    const { seriesList, xLabels, xNumeric, isNumericX, xAxisLabel = '', shadedBands = [], title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const s = seriesList[0];
    const lam = opts.hpLambda || 1600;
    const hp = computeHpFilter(s.values, lam);

    const width = 860;
    const height = 560;
    const padLeft = 68;
    const padRight = 24;
    const topRect = { x: padLeft, y: 58, width: width - padLeft - padRight, height: 215 };
    const botRect = { x: padLeft, y: 316, width: width - padLeft - padRight, height: 175 };

    const xAxisTop = prepareTimeXAxis(xNumeric, xLabels, isNumericX, topRect);
    const xAxisBot = prepareTimeXAxis(xNumeric, xLabels, isNumericX, botRect);

    const topVals = [...filterFinite(s.values), ...filterFinite(hp.trend)];
    const yTopTicks = computeNiceTicks(Math.min(...topVals), Math.max(...topVals), { targetTicks: 5 });
    const yTopScale = createScale(yTopTicks.min, yTopTicks.max, topRect.y + topRect.height, topRect.y, false);

    const cycVals = filterFinite(hp.cycle);
    const cycMaxAbs = cycVals.length > 0 ? Math.max(...cycVals.map(Math.abs)) : 1;
    const yBotTicks = computeNiceTicks(-cycMaxAbs, cycMaxAbs, { includeZero: true, targetTicks: 5 });
    const yBotScale = createScale(yBotTicks.min, yBotTicks.max, botRect.y + botRect.height, botRect.y, false);

    const colActual = getSeriesColor(0, paletteKey);
    const colTrend = '#dc2626';
    const colCycle = getSeriesColor(2, paletteKey);

    const parts = [];
    const n = xLabels.length;

    if (shadedBands && shadedBands.length > 0) {
        const mapBands = (xAx) => shadedBands.map((b) => ({
            x1: xAx.posAt(Math.max(0, Math.min(n - 1, b.startIdx))),
            x2: xAx.posAt(Math.max(0, Math.min(n - 1, b.endIdx))),
            label: b.label,
            opacity: 0.16
        }));
        parts.push(renderShadedRegions(mapBands(xAxisTop), topRect));
        parts.push(renderShadedRegions(mapBands(xAxisBot), botRect));
    }

    parts.push(renderAxesFrame({
        plotRect: topRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: xAxisTop.xType,
        xScale: xAxisTop.xScale,
        xTicks: xAxisTop.xTicks,
        xRotate: false,
        yLeftScale: yTopScale,
        yLeftTicks: yTopTicks,
        yLeftLabel: s.label,
        panelTitle: `Actual Series & Hodrick-Prescott Trend (λ = ${lam})`
    }));

    const actualPts = s.values.map((v, i) => (Number.isFinite(v) ? { x: xAxisTop.posAt(i), y: yTopScale(v) } : null));
    const trendPts = hp.trend.map((v, i) => (Number.isFinite(v) ? { x: xAxisTop.posAt(i), y: yTopScale(v) } : null));
    parts.push(renderPolylinePath(actualPts, { stroke: colActual, strokeWidth: 1.6, opacity: 0.85 }));
    parts.push(renderPolylinePath(trendPts, { stroke: colTrend, strokeWidth: 2.2 }));

    parts.push(renderAxesFrame({
        plotRect: botRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: xAxisBot.xType,
        xScale: xAxisBot.xScale,
        xTicks: xAxisBot.xTicks,
        xLabel: xAxisLabel,
        xRotate: xAxisBot.xRotate,
        yLeftScale: yBotScale,
        yLeftTicks: yBotTicks,
        yLeftLabel: 'Cycle',
        panelTitle: 'Cyclical Component (Actual − HP Trend)'
    }));

    parts.push(renderReferenceLines([{ orientation: 'horizontal', value: 0, label: '0', color: '#475569', dash: '4,3' }], null, yBotScale, botRect));
    const cycPts = hp.cycle.map((v, i) => (Number.isFinite(v) ? { x: xAxisBot.posAt(i), y: yBotScale(v) } : null));
    parts.push(renderAreaPath(cycPts, yBotScale(0), { fill: colCycle, opacity: 0.18 }));
    parts.push(renderPolylinePath(cycPts, { stroke: colCycle, strokeWidth: 1.6 }));

    parts.push(renderLegend([
        { label: `Actual (${s.label})`, color: colActual, glyph: 'line' },
        { label: `HP Trend (λ=${lam})`, color: colTrend, glyph: 'line' },
        { label: 'HP Cycle', color: colCycle, glyph: 'line' }
    ], 'bottom', { width, y: height - (footnote ? 28 : 16), plotRect: botRect }, paletteKey));

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Hodrick-Prescott Filter — ${s.label}`,
        subtitle,
        footnote
    });
}

/**
 * Helper: Multiple Series rendered as Small Multiples (EViews Multiple Graphs / Facets).
 */
function renderTimeSmallMultiplesSvg(payload, opts) {
    const { seriesList, xLabels, xNumeric, isNumericX, xAxisLabel = '', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const subType = opts.subType || 'line-symbol';
    const sharedY = Boolean(opts.sharedYScale);

    const grid = computeMultiPanelGrid(seriesList.length, 880, {
        maxCols: seriesList.length <= 2 ? 2 : (seriesList.length <= 4 ? 2 : 3),
        cellAspect: 0.64,
        topPad: title ? (subtitle ? 56 : 42) : 26,
        bottomPad: footnote ? 34 : 20
    });

    let globalYTicks = null;
    if (sharedY) {
        const allVals = seriesList.flatMap((s) => filterFinite(s.values));
        globalYTicks = computeNiceTicks(Math.min(...allVals), Math.max(...allVals), {
            includeZero: Boolean(opts.yIncludeZero || subType === 'bar' || subType === 'spike'),
            logScale: Boolean(opts.yLogScale),
            targetTicks: 4
        });
    }

    const parts = [];
    const n = xLabels.length;
    const xCoordVals = Array.from({ length: n }, (_, i) => (isNumericX && xNumeric ? xNumeric[i] : i + 1));

    seriesList.forEach((s, idx) => {
        const cell = grid.cells[idx];
        const plotRect = {
            x: cell.x + 52,
            y: cell.y + 22,
            width: cell.width - 62,
            height: cell.height - 54
        };
        const xAx = prepareTimeXAxis(xNumeric, xLabels, isNumericX, plotRect);
        const vals = filterFinite(s.values);
        const yTicks = globalYTicks || computeNiceTicks(
            vals.length ? Math.min(...vals) : 0,
            vals.length ? Math.max(...vals) : 1,
            { includeZero: Boolean(opts.yIncludeZero || subType === 'bar' || subType === 'spike'), logScale: Boolean(opts.yLogScale), targetTicks: 4 }
        );
        const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, yTicks.isLog);
        const col = getSeriesColor(idx, paletteKey);

        parts.push(renderAxesFrame({
            plotRect,
            paletteKey,
            showGrid: opts.showGrid !== false,
            xType: xAx.xType,
            xScale: xAx.xScale,
            xTicks: xAx.xTicks,
            xLabel: cell.row === grid.rows - 1 ? xAxisLabel : '',
            xRotate: xAx.xRotate,
            yLeftScale: yScale,
            yLeftTicks: yTicks,
            panelTitle: s.label
        }));

        const refLines = buildAutoRefLines(vals, opts, 'horizontal');
        parts.push(renderReferenceLines(refLines, xAx.xScale, yScale, plotRect));

        const pts = s.values.map((v, i) => (Number.isFinite(v) ? { x: xAx.posAt(i), y: yScale(v) } : null));
        if (subType === 'bar') {
            const baseY = yScale.isLog ? plotRect.y + plotRect.height : Math.max(plotRect.y, Math.min(plotRect.y + plotRect.height, yScale(0)));
            const bw = Math.max(1.5, Math.min(18, (plotRect.width / Math.max(1, n)) * 0.7));
            for (const pt of pts) {
                if (!pt || !Number.isFinite(pt.y)) continue;
                parts.push(`<rect x="${(pt.x - bw / 2).toFixed(1)}" y="${Math.min(pt.y, baseY).toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(0.8, Math.abs(baseY - pt.y)).toFixed(1)}" fill="${col}" fill-opacity="0.78"/>`);
            }
        } else {
            if (subType === 'area') {
                const baseY = yScale.isLog ? plotRect.y + plotRect.height : Math.max(plotRect.y, Math.min(plotRect.y + plotRect.height, yScale(0)));
                parts.push(renderAreaPath(pts, baseY, { fill: col, opacity: 0.2 }));
            }
            parts.push(renderPolylinePath(pts, { stroke: col, strokeWidth: 1.7 }));
            if (subType === 'line-symbol' && n <= 60) {
                for (const pt of pts) {
                    if (pt && Number.isFinite(pt.y)) parts.push(renderMarker(getSeriesMarker(idx), pt.x, pt.y, 2.3, col, '#ffffff', 0.6));
                }
            }
        }

        // Optional Trend Fit per panel
        if (opts.trendFit && opts.trendFit !== 'none') {
            const fit = fitParametricTrend(xCoordVals, s.values, opts.trendFit);
            if (fit.ok) {
                const mapX = (xv) => (xAx.xType === 'numeric' ? xAx.xScale(xv) : xAx.xScale(xv - 1));
                const fitPts = fit.curvePoints.map((p) => ({ x: mapX(p.x), y: yScale(p.y) }));
                parts.push(renderPolylinePath(fitPts, { stroke: '#dc2626', strokeWidth: 1.5, dash: '4,2' }));
            }
        } else if (opts.smoother === 'hp') {
            const hp = computeHpFilter(s.values, opts.hpLambda || 1600);
            const hpPts = hp.trend.map((v, i) => (Number.isFinite(v) ? { x: xAx.posAt(i), y: yScale(v) } : null));
            parts.push(renderPolylinePath(hpPts, { stroke: '#dc2626', strokeWidth: 1.6 }));
        }
    });

    return buildSvgWrapper(grid.totalWidth, grid.totalHeight, parts.join(''), {
        paletteKey,
        title: title || 'Multiple Series — Small Multiples',
        subtitle,
        footnote
    });
}

/**
 * Helper: Seasonal Subseries / Cycle Plot (R ggsubseriesplot / EViews Seasonal).
 */
function renderSeasonalSubseriesSvg(payload, opts) {
    const { seriesList, xLabels, title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const pal = getPalette(paletteKey);
    const s = seriesList[0];
    const period = opts.seasonalPeriod || 4;
    const sub = computeSeasonalSubseries(s.values, period, xLabels);

    const { width, height } = resolveDimensions(opts, 860, 440);
    const plotRect = { x: 68, y: 56, width: width - 92, height: height - 118 };

    const vals = filterFinite(s.values);
    const yTicks = computeNiceTicks(Math.min(...vals), Math.max(...vals), { includeZero: Boolean(opts.yIncludeZero), targetTicks: 6 });
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);
    const band = createBandScale(sub.buckets.length, plotRect.x, plotRect.x + plotRect.width, 0.16, 0.12);

    const xTicks = sub.buckets.map((b, i) => ({ pos: band.center(i), label: b.label }));
    const parts = [];

    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'category',
        xTicks,
        xLabel: `Seasonal Cycle (Period s = ${period})`,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: s.label
    }));

    const lineCol = getSeriesColor(0, paletteKey);
    const meanCol = '#dc2626';

    sub.buckets.forEach((b, bIdx) => {
        const xLeft = band(bIdx);
        const bw = band.bandwidth;

        // Vertical divider between seasons
        if (bIdx > 0) {
            const sepX = xLeft - (band.step - bw) / 2;
            parts.push(`<line x1="${sepX.toFixed(1)}" y1="${plotRect.y}" x2="${sepX.toFixed(1)}" y2="${plotRect.y + plotRect.height}" stroke="${pal.gridColor}" stroke-width="1"/>`);
        }

        // Chronological trajectory inside season slot
        const m = b.points.length;
        const pts = b.points.map((p, k) => {
            if (!Number.isFinite(p.value)) return null;
            const px = m > 1 ? xLeft + (k / (m - 1)) * bw : xLeft + bw / 2;
            return { x: px, y: yScale(p.value), raw: p };
        });
        parts.push(renderPolylinePath(pts, { stroke: lineCol, strokeWidth: 1.5 }));
        for (const pt of pts) {
            if (pt) {
                parts.push(renderMarker('circle', pt.x, pt.y, 2.3, lineCol, '#ffffff', 0.5, `${b.label} (${pt.raw.xLabel}): ${fmtNum(pt.raw.value, 3)}`));
            }
        }

        // Seasonal Mean horizontal bar
        if (Number.isFinite(b.mean)) {
            const my = yScale(b.mean);
            parts.push(`<line x1="${xLeft.toFixed(1)}" y1="${my.toFixed(1)}" x2="${(xLeft + bw).toFixed(1)}" y2="${my.toFixed(1)}" stroke="${meanCol}" stroke-width="2.4"><title>${b.label} Mean: ${fmtNum(b.mean, 4)}</title></line>`);
        }
    });

    parts.push(renderLegend([
        { label: `Cycle Trajectory (${s.label})`, color: lineCol, glyph: 'line', marker: 'circle' },
        { label: 'Seasonal Mean', color: meanCol, glyph: 'line' }
    ], 'bottom', { width, y: height - (footnote ? 26 : 16), plotRect }, paletteKey));

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Seasonal Subseries Plot — ${s.label}`,
        subtitle,
        footnote
    });
}

/**
 * Helper: Panel Spaghetti Plot (Individual Entity Trajectories + Cross-Sectional Mean ± SD).
 */
function renderPanelSpaghettiSvg(payload, opts) {
    const { panelEntities, xLabels, xNumeric, isNumericX, xAxisLabel = 'Time', yLeftLabel = 'Value', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const { width, height } = resolveDimensions(opts, 860, 450);
    const plotRect = { x: 68, y: 58, width: width - 94, height: height - 122 };
    const xAx = prepareTimeXAxis(xNumeric, xLabels, isNumericX, plotRect);
    const n = xLabels.length;

    const allVals = [];
    for (const ent of panelEntities) {
        for (const v of ent.values) if (Number.isFinite(v)) allVals.push(v);
    }
    const yTicks = computeNiceTicks(Math.min(...allVals), Math.max(...allVals), { includeZero: Boolean(opts.yIncludeZero), targetTicks: 6 });
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: xAx.xType,
        xScale: xAx.xScale,
        xTicks: xAx.xTicks,
        xLabel: xAxisLabel,
        xRotate: xAx.xRotate,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel
    }));

    const showDistinctColors = panelEntities.length <= 10;
    const baseOpacity = panelEntities.length > 30 ? 0.28 : (panelEntities.length > 10 ? 0.45 : 0.72);

    // Entity trajectories
    panelEntities.forEach((ent, eIdx) => {
        const col = showDistinctColors ? getSeriesColor(eIdx, paletteKey) : '#64748b';
        const pts = ent.values.map((v, t) => (Number.isFinite(v) ? { x: xAx.posAt(t), y: yScale(v) } : null));
        parts.push(renderPolylinePath(pts, { stroke: col, strokeWidth: showDistinctColors ? 1.4 : 1.0, opacity: baseOpacity }));
    });

    // Cross-sectional Mean & ±1 SD ribbon
    const meanPts = [];
    const upperPts = [];
    const lowerPts = [];
    for (let t = 0; t < n; t++) {
        const cross = [];
        for (const ent of panelEntities) {
            if (Number.isFinite(ent.values[t])) cross.push(ent.values[t]);
        }
        if (cross.length > 0) {
            const st = computeSummaryStats(cross, 'r7');
            const px = xAx.posAt(t);
            meanPts.push({ x: px, y: yScale(st.mean) });
            if (cross.length >= 2) {
                upperPts.push({ x: px, y: yScale(st.mean + st.sd) });
                lowerPts.push({ x: px, y: yScale(st.mean - st.sd) });
            } else {
                upperPts.push(null);
                lowerPts.push(null);
            }
        } else {
            meanPts.push(null);
            upperPts.push(null);
            lowerPts.push(null);
        }
    }

    const meanCol = '#0f172a';
    if (opts.showCiBand !== false) {
        parts.push(renderBandPath(upperPts, lowerPts, { fill: '#1f4e79', opacity: 0.14 }));
    }
    parts.push(renderPolylinePath(meanPts, { stroke: meanCol, strokeWidth: 2.6 }));

    const legItems = showDistinctColors
        ? [...panelEntities.map((e, i) => ({ label: e.label, color: getSeriesColor(i, paletteKey), glyph: 'line' })), { label: 'Cross-Sectional Mean', color: meanCol, glyph: 'line' }]
        : [
            { label: `Entity Trajectories (N = ${panelEntities.length})`, color: '#64748b', glyph: 'line' },
            { label: 'Cross-Sectional Mean', color: meanCol, glyph: 'line' },
            ...(opts.showCiBand !== false ? [{ label: '±1 Cross-Sectional SD', color: '#1f4e79', glyph: 'box', opacity: 0.25 }] : [])
        ];

    parts.push(renderLegend(legItems, 'bottom', { width, y: height - (footnote ? 32 : 20), plotRect }, paletteKey));

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Panel Spaghetti Plot — ${yLeftLabel}`,
        subtitle,
        footnote
    });
}

/**
 * ============================================================================
 * 2. DISTRIBUTION & UNCERTAINTY RENDERER
 * ============================================================================
 */
export function renderDistributionSvg(payload, opts = {}) {
    const subType = opts.subType || 'histogram';
    switch (subType) {
        case 'kde': return renderKdeSvg(payload, opts);
        case 'boxplot': return renderBoxplotSvg(payload, opts);
        case 'violin': return renderViolinSvg(payload, opts);
        case 'raincloud': return renderRaincloudSvg(payload, opts);
        case 'strip': return renderStripSvg(payload, opts);
        case 'ecdf': return renderEcdfSvg(payload, opts);
        case 'qq-pp': return renderQqPpSvg(payload, opts);
        case 'interval-error': return renderIntervalErrorSvg(payload, opts);
        case 'histogram':
        default: return renderHistogramSvg(payload, opts);
    }
}

function renderHistogramSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const yMode = opts.histYMode || 'frequency';
    const showNormal = opts.overlayNormal !== false;
    const showKde = Boolean(opts.overlayKde);
    const showPolygon = Boolean(opts.overlayPolygon);
    const showRug = Boolean(opts.showRug);

    const drawSingleHist = (g, gIdx, plotRect, panelTitle = '') => {
        const vals = filterFinite(g.values);
        const hist = computeHistogramBins(vals, {
            rule: opts.binRule || 'fd',
            customBins: opts.customBins || 12,
            yMode
        });
        const stats = computeSummaryStats(vals, 'r6');
        const col = getSeriesColor(gIdx, paletteKey);

        const kde = showKde ? computeKDE(vals, { kernel: opts.kdeKernel || 'gaussian', bandwidthMultiplier: opts.kdeBwMult || 1.0 }) : null;
        const scaleFactor = yMode === 'density' ? 1 : (yMode === 'percent' ? hist.binWidth * 100 : hist.n * hist.binWidth);

        let yMax = Math.max(...hist.bins.map((b) => b.value), 1e-6);
        if (showNormal && Number.isFinite(stats.sd) && stats.sd > 0) {
            const normPeak = normalPDF(0) / stats.sd * scaleFactor;
            if (normPeak > yMax) yMax = normPeak;
        }
        if (kde && kde.points.length > 0) {
            const kdePeak = Math.max(...kde.points.map((p) => p.y)) * scaleFactor;
            if (kdePeak > yMax) yMax = kdePeak;
        }

        const xTicks = computeNiceTicks(hist.min, hist.max, { targetTicks: 6, padRatio: 0.03 });
        const yTicks = computeNiceTicks(0, yMax, { includeZero: true, targetTicks: 5, padRatio: 0.06 });
        const xScale = createScale(xTicks.min, xTicks.max, plotRect.x, plotRect.x + plotRect.width, false);
        const yScale = createScale(0, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);

        const yAxisText = yMode === 'density' ? 'Density' : (yMode === 'percent' ? 'Percent (%)' : 'Frequency');
        const out = [];
        out.push(renderAxesFrame({
            plotRect,
            paletteKey,
            showGrid: opts.showGrid !== false,
            xType: 'numeric',
            xScale,
            xTicks: xTicks.ticks,
            xLabel: panelTitle ? '' : g.label,
            yLeftScale: yScale,
            yLeftTicks: yTicks,
            yLeftLabel: yAxisText,
            panelTitle
        }));

        // Bars
        const baseY = plotRect.y + plotRect.height;
        for (const b of hist.bins) {
            const bx0 = xScale(b.x0);
            const bx1 = xScale(b.x1);
            const by = yScale(b.value);
            const bw = Math.max(1, bx1 - bx0 - 0.8);
            const tip = `[${fmtNum(b.x0, 2)}, ${fmtNum(b.x1, 2)}]: n=${b.count} (${fmtNum(b.percent, 1)}%)`;
            out.push(`<rect x="${bx0.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(0, baseY - by).toFixed(1)}" fill="${col}" fill-opacity="0.70" stroke="#ffffff" stroke-width="0.9"><title>${escapeXml(tip)}</title></rect>`);
        }

        // Frequency polygon
        if (showPolygon && hist.bins.length >= 2) {
            const polyPts = hist.bins.map((b) => ({ x: xScale(b.mid), y: yScale(b.value) }));
            out.push(renderPolylinePath(polyPts, { stroke: '#0f172a', strokeWidth: 1.8 }));
        }

        // Normal overlay curve
        if (showNormal && Number.isFinite(stats.sd) && stats.sd > 0) {
            const normPts = [];
            const steps = 120;
            for (let i = 0; i <= steps; i++) {
                const xv = xTicks.min + (i / steps) * (xTicks.max - xTicks.min);
                const dens = normalPDF((xv - stats.mean) / stats.sd) / stats.sd;
                normPts.push({ x: xScale(xv), y: yScale(dens * scaleFactor) });
            }
            out.push(renderPolylinePath(normPts, { stroke: '#dc2626', strokeWidth: 2.0, dash: '5,3' }));
        }

        // KDE overlay curve
        if (kde && kde.points.length >= 2) {
            const kdePts = kde.points
                .filter((p) => p.x >= xTicks.min && p.x <= xTicks.max)
                .map((p) => ({ x: xScale(p.x), y: yScale(p.y * scaleFactor) }));
            out.push(renderPolylinePath(kdePts, { stroke: '#0f766e', strokeWidth: 2.1 }));
        }

        // Rug plot
        if (showRug) {
            const rugY1 = baseY;
            const rugY2 = baseY - 7;
            for (let i = 0; i < vals.length; i++) {
                const rx = xScale(vals[i]);
                if (rx >= plotRect.x && rx <= plotRect.x + plotRect.width) {
                    out.push(`<line x1="${rx.toFixed(1)}" y1="${rugY1.toFixed(1)}" x2="${rx.toFixed(1)}" y2="${rugY2.toFixed(1)}" stroke="#0f172a" stroke-opacity="0.45" stroke-width="0.9"/>`);
                }
            }
        }

        // Vertical Mean / Median reference lines
        const vRefs = buildAutoRefLines(vals, { refMean: opts.refMean, refMedian: opts.refMedian }, 'vertical');
        out.push(renderReferenceLines(vRefs, xScale, null, plotRect));

        return out.join('');
    };

    if (groups.length > 1) {
        const grid = computeMultiPanelGrid(groups.length, 880, {
            maxCols: groups.length <= 2 ? 2 : 3,
            cellAspect: 0.72,
            topPad: 56,
            bottomPad: footnote ? 34 : 20
        });
        const parts = groups.map((g, idx) => {
            const c = grid.cells[idx];
            const rect = { x: c.x + 54, y: c.y + 22, width: c.width - 66, height: c.height - 52 };
            return drawSingleHist(g, idx, rect, g.label);
        });
        return buildSvgWrapper(grid.totalWidth, grid.totalHeight, parts.join(''), {
            paletteKey,
            title: title || `Histogram — ${varLabel}`,
            subtitle,
            footnote
        });
    }

    const { width, height } = resolveDimensions(opts, 840, 440);
    const plotRect = { x: 68, y: 56, width: width - 94, height: height - 122 };
    const body = [drawSingleHist(groups[0], 0, plotRect, '')];

    const legItems = [{ label: `Histogram (${groups[0].label})`, color: getSeriesColor(0, paletteKey), glyph: 'bar' }];
    if (showNormal) legItems.push({ label: 'Normal Curve', color: '#dc2626', dash: '5,3', glyph: 'line' });
    if (showKde) legItems.push({ label: `KDE (${opts.kdeKernel || 'Gaussian'})`, color: '#0f766e', glyph: 'line' });
    if (showPolygon) legItems.push({ label: 'Frequency Polygon', color: '#0f172a', glyph: 'line' });
    body.push(renderLegend(legItems, 'bottom', { width, y: height - (footnote ? 28 : 16), plotRect }, paletteKey));

    return buildSvgWrapper(width, height, body.join(''), {
        paletteKey,
        title: title || `Histogram — ${groups[0].label}`,
        subtitle,
        footnote
    });
}

function renderKdeSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const { width, height } = resolveDimensions(opts, 840, 440);
    const plotRect = { x: 68, y: 56, width: width - 94, height: height - 122 };

    const kdes = groups.map((g) => ({
        label: g.label,
        values: filterFinite(g.values),
        kde: computeKDE(g.values, { kernel: opts.kdeKernel || 'gaussian', bandwidthMultiplier: opts.kdeBwMult || 1.0 })
    })).filter((k) => k.kde.points.length >= 2);

    const allX = kdes.flatMap((k) => k.kde.points.map((p) => p.x));
    const allY = kdes.flatMap((k) => k.kde.points.map((p) => p.y));
    const xTicks = computeNiceTicks(Math.min(...allX), Math.max(...allX), { targetTicks: 6, padRatio: 0.02 });
    const yTicks = computeNiceTicks(0, Math.max(...allY, 1e-6), { includeZero: true, targetTicks: 5, padRatio: 0.08 });
    const xScale = createScale(xTicks.min, xTicks.max, plotRect.x, plotRect.x + plotRect.width, false);
    const yScale = createScale(0, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'numeric',
        xScale,
        xTicks: xTicks.ticks,
        xLabel: varLabel,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: 'Kernel Density'
    }));

    const baseY = plotRect.y + plotRect.height;
    const legItems = [];
    kdes.forEach((k, idx) => {
        const col = getSeriesColor(idx, paletteKey);
        const dash = getSeriesDash(idx, paletteKey);
        const pts = k.kde.points.map((p) => ({ x: xScale(p.x), y: yScale(p.y) }));
        parts.push(renderAreaPath(pts, baseY, { fill: col, opacity: 0.16 }));
        parts.push(renderPolylinePath(pts, { stroke: col, strokeWidth: 2.1, dash }));
        legItems.push({ label: `${k.label} (h=${fmtNum(k.kde.bandwidth, 3)})`, color: col, dash, glyph: 'line' });

        if (opts.showRug) {
            for (const v of k.values) {
                const rx = xScale(v);
                parts.push(`<line x1="${rx.toFixed(1)}" y1="${baseY}" x2="${rx.toFixed(1)}" y2="${baseY - 6}" stroke="${col}" stroke-opacity="0.45" stroke-width="0.9"/>`);
            }
        }
    });

    if (opts.overlayNormal && kdes.length === 1) {
        const st = computeSummaryStats(kdes[0].values, 'r7');
        if (st.sd > 0) {
            const normPts = [];
            for (let i = 0; i <= 120; i++) {
                const xv = xTicks.min + (i / 120) * (xTicks.max - xTicks.min);
                normPts.push({ x: xScale(xv), y: yScale(normalPDF((xv - st.mean) / st.sd) / st.sd) });
            }
            parts.push(renderPolylinePath(normPts, { stroke: '#dc2626', strokeWidth: 1.8, dash: '5,3' }));
            legItems.push({ label: 'Normal Reference', color: '#dc2626', dash: '5,3', glyph: 'line' });
        }
    }

    parts.push(renderLegend(legItems, 'bottom', { width, y: height - (footnote ? 28 : 16), plotRect }, paletteKey));

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Kernel Density Estimate — ${varLabel}`,
        subtitle,
        footnote
    });
}

function renderBoxplotSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', groupAxisLabel = '', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const { width, height } = resolveDimensions(opts, 840, 450);
    const plotRect = { x: 68, y: 54, width: width - 94, height: height - 116 };

    const boxes = groups.map((g) => ({
        label: g.label,
        stats: computeBoxplotStats(g.values, { quantileMethod: opts.quantileMethod || 'r6', rowLabels: g.rowLabels })
    })).filter((b) => b.stats !== null);

    const allVals = boxes.flatMap((b) => b.stats.values);
    const yTicks = computeNiceTicks(Math.min(...allVals), Math.max(...allVals), {
        includeZero: Boolean(opts.yIncludeZero),
        logScale: Boolean(opts.yLogScale),
        targetTicks: 6
    });
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, yTicks.isLog);
    const band = createBandScale(boxes.length, plotRect.x, plotRect.x + plotRect.width, 0.36, 0.25);

    const xLabels = boxes.map((b) => b.label);
    const vis = selectVisibleCategoryTicks(xLabels, plotRect.width, 64);
    const xTicks = boxes.map((b, i) => ({ pos: band.center(i), label: b.label }));

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'category',
        xTicks,
        xLabel: groupAxisLabel,
        xRotate: vis.rotate,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: varLabel
    }));

    parts.push(renderReferenceLines(buildAutoRefLines(allVals, opts, 'horizontal'), null, yScale, plotRect));

    const notched = Boolean(opts.notchedBox);
    const showMean = opts.showMeanMarker !== false;
    const showJitter = Boolean(opts.showJitter);
    const labelOutliers = Boolean(opts.labelOutliers);

    boxes.forEach((b, idx) => {
        const st = b.stats;
        const cx = band.center(idx);
        const bw = Math.min(68, band.bandwidth);
        const halfW = bw / 2;
        const col = getSeriesColor(idx, paletteKey);

        const yQ1 = yScale(st.q1);
        const yMed = yScale(st.median);
        const yQ3 = yScale(st.q3);
        const yWL = yScale(st.whiskerLow);
        const yWH = yScale(st.whiskerHigh);

        // Whiskers
        parts.push(`<line x1="${cx.toFixed(1)}" y1="${yWH.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yQ3.toFixed(1)}" stroke="${col}" stroke-width="1.4"/>`);
        parts.push(`<line x1="${cx.toFixed(1)}" y1="${yQ1.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yWL.toFixed(1)}" stroke="${col}" stroke-width="1.4"/>`);
        const capW = halfW * 0.48;
        parts.push(`<line x1="${(cx - capW).toFixed(1)}" y1="${yWH.toFixed(1)}" x2="${(cx + capW).toFixed(1)}" y2="${yWH.toFixed(1)}" stroke="${col}" stroke-width="1.4"/>`);
        parts.push(`<line x1="${(cx - capW).toFixed(1)}" y1="${yWL.toFixed(1)}" x2="${(cx + capW).toFixed(1)}" y2="${yWL.toFixed(1)}" stroke="${col}" stroke-width="1.4"/>`);

        // Box (standard or notched)
        const boxTip = `${b.label} (n=${st.n}) | Q1=${fmtNum(st.q1, 3)}, Med=${fmtNum(st.median, 3)}, Q3=${fmtNum(st.q3, 3)}, Mean=${fmtNum(st.mean, 3)}`;
        if (notched) {
            const yNH = Math.max(yQ3, Math.min(yQ1, yScale(st.notchHigh)));
            const yNL = Math.max(yQ3, Math.min(yQ1, yScale(st.notchLow)));
            const indent = halfW * 0.34;
            const poly = [
                `${(cx - halfW).toFixed(1)},${yQ3.toFixed(1)}`,
                `${(cx + halfW).toFixed(1)},${yQ3.toFixed(1)}`,
                `${(cx + halfW).toFixed(1)},${yNH.toFixed(1)}`,
                `${(cx + halfW - indent).toFixed(1)},${yMed.toFixed(1)}`,
                `${(cx + halfW).toFixed(1)},${yNL.toFixed(1)}`,
                `${(cx + halfW).toFixed(1)},${yQ1.toFixed(1)}`,
                `${(cx - halfW).toFixed(1)},${yQ1.toFixed(1)}`,
                `${(cx - halfW).toFixed(1)},${yNL.toFixed(1)}`,
                `${(cx - halfW + indent).toFixed(1)},${yMed.toFixed(1)}`,
                `${(cx - halfW).toFixed(1)},${yNH.toFixed(1)}`
            ].join(' ');
            parts.push(`<polygon points="${poly}" fill="${col}" fill-opacity="0.28" stroke="${col}" stroke-width="1.5"><title>${escapeXml(boxTip)}</title></polygon>`);
            parts.push(`<line x1="${(cx - halfW + indent).toFixed(1)}" y1="${yMed.toFixed(1)}" x2="${(cx + halfW - indent).toFixed(1)}" y2="${yMed.toFixed(1)}" stroke="${col}" stroke-width="2.4"/>`);
        } else {
            parts.push(`<rect x="${(cx - halfW).toFixed(1)}" y="${yQ3.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1, yQ1 - yQ3).toFixed(1)}" fill="${col}" fill-opacity="0.28" stroke="${col}" stroke-width="1.5"><title>${escapeXml(boxTip)}</title></rect>`);
            parts.push(`<line x1="${(cx - halfW).toFixed(1)}" y1="${yMed.toFixed(1)}" x2="${(cx + halfW).toFixed(1)}" y2="${yMed.toFixed(1)}" stroke="${col}" stroke-width="2.4"/>`);
        }

        // Optional jittered raw points
        if (showJitter) {
            const stride = st.values.length > 250 ? Math.ceil(st.values.length / 250) : 1;
            for (let i = 0; i < st.values.length; i += stride) {
                const py = yScale(st.values[i]);
                const px = cx + deterministicJitter(i + idx * 97) * halfW * 0.68;
                parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.1" fill="${col}" fill-opacity="0.38"/>`);
            }
        }

        // Mean diamond
        if (showMean && Number.isFinite(st.mean)) {
            parts.push(renderMarker('diamond', cx, yScale(st.mean), 4.2, '#ffffff', '#0f172a', 1.4, `Mean: ${fmtNum(st.mean, 4)}`));
        }

        // Outliers (Mild = open circle, Extreme = filled red cross/star)
        const drawnLabels = [];
        st.mildOutliers.forEach((o, oIdx) => {
            const py = yScale(o.value);
            parts.push(renderMarker('circle', cx, py, 3.2, '#ffffff', col, 1.3, `Mild Outlier #${o.label}: ${fmtNum(o.value, 3)}`));
            if (labelOutliers && oIdx < 6) drawnLabels.push({ py, text: o.label, extreme: false });
        });
        st.extremeOutliers.forEach((o, oIdx) => {
            const py = yScale(o.value);
            parts.push(renderMarker('cross', cx, py, 3.8, '#dc2626', '#dc2626', 1.6, `Extreme Outlier #${o.label}: ${fmtNum(o.value, 3)}`));
            if (labelOutliers && oIdx < 6) drawnLabels.push({ py, text: o.label, extreme: true });
        });
        drawnLabels.forEach((dl) => {
            parts.push(`<text x="${(cx + 6).toFixed(1)}" y="${(dl.py + 3).toFixed(1)}" font-size="8.8" fill="${dl.extreme ? '#b91c1c' : '#475569'}">${escapeXml(truncateLabel(dl.text, 8))}</text>`);
        });
    });

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Boxplot — ${varLabel}`,
        subtitle,
        footnote
    });
}

function renderViolinSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', groupAxisLabel = '', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const { width, height } = resolveDimensions(opts, 840, 450);
    const plotRect = { x: 68, y: 54, width: width - 94, height: height - 116 };

    const items = groups.map((g) => ({
        label: g.label,
        box: computeBoxplotStats(g.values, { quantileMethod: opts.quantileMethod || 'r6' }),
        kde: computeKDE(g.values, { kernel: opts.kdeKernel || 'gaussian', bandwidthMultiplier: opts.kdeBwMult || 1.0, gridPoints: 100 })
    })).filter((it) => it.box && it.kde.points.length >= 2);

    const allVals = items.flatMap((it) => [it.kde.min, it.kde.max, ...it.box.values]);
    const yTicks = computeNiceTicks(Math.min(...allVals), Math.max(...allVals), { includeZero: Boolean(opts.yIncludeZero), targetTicks: 6 });
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);
    const band = createBandScale(items.length, plotRect.x, plotRect.x + plotRect.width, 0.28, 0.2);

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'category',
        xTicks: items.map((it, i) => ({ pos: band.center(i), label: it.label })),
        xLabel: groupAxisLabel,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: varLabel
    }));

    items.forEach((it, idx) => {
        const cx = band.center(idx);
        const maxHalf = Math.min(54, band.bandwidth * 0.48);
        const peak = Math.max(...it.kde.points.map((p) => p.y), 1e-9);
        const col = getSeriesColor(idx, paletteKey);

        const rightEdge = it.kde.points.map((p) => `${(cx + (p.y / peak) * maxHalf).toFixed(1)},${yScale(p.x).toFixed(1)}`);
        const leftEdge = it.kde.points.slice().reverse().map((p) => `${(cx - (p.y / peak) * maxHalf).toFixed(1)},${yScale(p.x).toFixed(1)}`);
        parts.push(`<polygon points="${rightEdge.join(' ')} ${leftEdge.join(' ')}" fill="${col}" fill-opacity="0.28" stroke="${col}" stroke-width="1.4"/>`);

        // Inner whisker + IQR bar + median dot
        const b = it.box;
        parts.push(`<line x1="${cx.toFixed(1)}" y1="${yScale(b.whiskerHigh).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yScale(b.whiskerLow).toFixed(1)}" stroke="#1e293b" stroke-width="1.3"/>`);
        parts.push(`<rect x="${(cx - 4.5).toFixed(1)}" y="${yScale(b.q3).toFixed(1)}" width="9" height="${Math.max(1, yScale(b.q1) - yScale(b.q3)).toFixed(1)}" rx="2" fill="#1e293b" fill-opacity="0.85"/>`);
        parts.push(renderMarker('circle', cx, yScale(b.median), 3.0, '#ffffff', '#0f172a', 1.1, `Median: ${fmtNum(b.median, 3)}`));

        if (opts.showMeanMarker !== false) {
            parts.push(renderMarker('diamond', cx, yScale(b.mean), 3.6, '#facc15', '#0f172a', 1.0, `Mean: ${fmtNum(b.mean, 3)}`));
        }
    });

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Violin Plot — ${varLabel}`,
        subtitle,
        footnote
    });
}

/**
 * JASP-Signature Horizontal Raincloud Plot (Half-Violin Cloud + Slim Boxplot + Jitter Rain).
 */
function renderRaincloudSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const pal = getPalette(paletteKey);

    const items = groups.map((g) => ({
        label: g.label,
        box: computeBoxplotStats(g.values, { quantileMethod: opts.quantileMethod || 'r6' }),
        kde: computeKDE(g.values, { kernel: opts.kdeKernel || 'gaussian', bandwidthMultiplier: opts.kdeBwMult || 1.0, gridPoints: 100 })
    })).filter((it) => it.box && it.kde.points.length >= 2);

    const width = 860;
    const rowH = Math.max(96, Math.min(132, Math.round(400 / Math.max(1, items.length))));
    const height = Math.max(320, 108 + items.length * rowH + (footnote ? 16 : 0));
    const plotRect = { x: 118, y: 52, width: width - 144, height: items.length * rowH };

    const allVals = items.flatMap((it) => [it.kde.min, it.kde.max, ...it.box.values]);
    const xTicks = computeNiceTicks(Math.min(...allVals), Math.max(...allVals), { targetTicks: 7, padRatio: 0.03 });
    const xScale = createScale(xTicks.min, xTicks.max, plotRect.x, plotRect.x + plotRect.width, false);

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'numeric',
        xScale,
        xTicks: xTicks.ticks,
        xLabel: varLabel
    }));

    items.forEach((it, idx) => {
        const yTop = plotRect.y + idx * rowH;
        const yMid = yTop + rowH * 0.56;
        const cloudH = rowH * 0.42;
        const col = getSeriesColor(idx, paletteKey);

        // Group label on left
        parts.push(`<text x="${(plotRect.x - 10).toFixed(1)}" y="${(yMid + 4).toFixed(1)}" text-anchor="end" font-size="11" font-weight="600" fill="${pal.textColor}">${escapeXml(truncateLabel(it.label, 16))}</text>`);
        if (idx > 0) {
            parts.push(`<line x1="${plotRect.x}" y1="${yTop.toFixed(1)}" x2="${plotRect.x + plotRect.width}" y2="${yTop.toFixed(1)}" stroke="${pal.gridColor}" stroke-width="1"/>`);
        }

        // 1. Half-Violin Cloud (above yMid)
        const peak = Math.max(...it.kde.points.map((p) => p.y), 1e-9);
        const cloudPts = it.kde.points
            .filter((p) => p.x >= xTicks.min && p.x <= xTicks.max)
            .map((p) => `${xScale(p.x).toFixed(1)},${(yMid - 4 - (p.y / peak) * cloudH).toFixed(1)}`);
        if (cloudPts.length >= 2) {
            const xStart = xScale(Math.max(xTicks.min, it.kde.points[0].x)).toFixed(1);
            const xEnd = xScale(Math.min(xTicks.max, it.kde.points[it.kde.points.length - 1].x)).toFixed(1);
            const base = (yMid - 4).toFixed(1);
            parts.push(`<polygon points="${xStart},${base} ${cloudPts.join(' ')} ${xEnd},${base}" fill="${col}" fill-opacity="0.32" stroke="${col}" stroke-width="1.3"/>`);
        }

        // 2. Slim Horizontal Boxplot (at yMid + 8)
        const b = it.box;
        const boxY = yMid + 8;
        parts.push(`<line x1="${xScale(b.whiskerLow).toFixed(1)}" y1="${boxY.toFixed(1)}" x2="${xScale(b.whiskerHigh).toFixed(1)}" y2="${boxY.toFixed(1)}" stroke="#1e293b" stroke-width="1.3"/>`);
        parts.push(`<rect x="${xScale(b.q1).toFixed(1)}" y="${(boxY - 6).toFixed(1)}" width="${Math.max(1, xScale(b.q3) - xScale(b.q1)).toFixed(1)}" height="12" fill="#ffffff" stroke="${col}" stroke-width="1.5"/>`);
        parts.push(`<line x1="${xScale(b.median).toFixed(1)}" y1="${(boxY - 6).toFixed(1)}" x2="${xScale(b.median).toFixed(1)}" y2="${(boxY + 6).toFixed(1)}" stroke="${col}" stroke-width="2.4"/>`);
        if (opts.showMeanMarker !== false) {
            parts.push(renderMarker('diamond', xScale(b.mean), boxY, 3.4, '#0f172a', '#ffffff', 0.8));
        }

        // 3. Rain (jittered raw observations below boxplot)
        const rainCenterY = yMid + rowH * 0.27;
        const rainSpread = rowH * 0.10;
        const stride = b.values.length > 300 ? Math.ceil(b.values.length / 300) : 1;
        for (let i = 0; i < b.values.length; i += stride) {
            const px = xScale(b.values[i]);
            const py = rainCenterY + deterministicJitter(i + idx * 131) * rainSpread;
            parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.2" fill="${col}" fill-opacity="0.52"/>`);
        }
    });

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Raincloud Plot — ${varLabel}`,
        subtitle,
        footnote
    });
}

function renderStripSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', groupAxisLabel = '', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const { width, height } = resolveDimensions(opts, 840, 440);
    const plotRect = { x: 68, y: 54, width: width - 94, height: height - 114 };

    const validGroups = groups.map((g) => ({ label: g.label, values: filterFinite(g.values) })).filter((g) => g.values.length > 0);
    const allVals = validGroups.flatMap((g) => g.values);
    const yTicks = computeNiceTicks(Math.min(...allVals), Math.max(...allVals), { includeZero: Boolean(opts.yIncludeZero), targetTicks: 6 });
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);
    const band = createBandScale(validGroups.length, plotRect.x, plotRect.x + plotRect.width, 0.34, 0.22);

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'category',
        xTicks: validGroups.map((g, i) => ({ pos: band.center(i), label: g.label })),
        xLabel: groupAxisLabel,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: varLabel
    }));

    validGroups.forEach((g, idx) => {
        const cx = band.center(idx);
        const halfW = Math.min(36, band.bandwidth * 0.42);
        const col = getSeriesColor(idx, paletteKey);
        const st = computeSummaryStats(g.values, 'r6');

        g.values.forEach((v, i) => {
            const px = cx + deterministicJitter(i + idx * 71) * halfW;
            const py = yScale(v);
            parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.8" fill="${col}" fill-opacity="0.62" stroke="#ffffff" stroke-width="0.5"><title>${g.label}: ${fmtNum(v, 3)}</title></circle>`);
        });

        // Mean bar
        const my = yScale(st.mean);
        parts.push(`<line x1="${(cx - halfW * 0.85).toFixed(1)}" y1="${my.toFixed(1)}" x2="${(cx + halfW * 0.85).toFixed(1)}" y2="${my.toFixed(1)}" stroke="#0f172a" stroke-width="2.4"/>`);
    });

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Dot / Strip Plot — ${varLabel}`,
        subtitle,
        footnote
    });
}

function renderEcdfSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const { width, height } = resolveDimensions(opts, 840, 440);
    const plotRect = { x: 68, y: 56, width: width - 94, height: height - 122 };

    const ecdfs = groups.map((g) => ({ label: g.label, values: filterFinite(g.values), ecdf: computeECDF(g.values, 0.05) })).filter((e) => e.ecdf.points.length > 0);
    const allX = ecdfs.flatMap((e) => e.ecdf.points.map((p) => p.x));
    const xTicks = computeNiceTicks(Math.min(...allX), Math.max(...allX), { targetTicks: 6, padRatio: 0.04 });
    const yTicks = { min: 0, max: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1.0], isLog: false };
    const xScale = createScale(xTicks.min, xTicks.max, plotRect.x, plotRect.x + plotRect.width, false);
    const yScale = createScale(0, 1, plotRect.y + plotRect.height, plotRect.y, false);

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'numeric',
        xScale,
        xTicks: xTicks.ticks,
        xLabel: varLabel,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: 'Cumulative Probability F(x)'
    }));

    const legItems = [];
    ecdfs.forEach((e, idx) => {
        const col = getSeriesColor(idx, paletteKey);
        const pts = e.ecdf.points;

        // DKW 95% band (when single group or CI enabled)
        if (opts.showCiBand !== false && ecdfs.length <= 2) {
            const up = pts.map((p) => ({ x: xScale(p.x), y: yScale(p.ciHigh) }));
            const lo = pts.map((p) => ({ x: xScale(p.x), y: yScale(p.ciLow) }));
            parts.push(renderBandPath(up, lo, { fill: col, opacity: 0.14 }));
        }

        // Step path
        let d = `M${xScale(pts[0].x).toFixed(1)},${yScale(0).toFixed(1)} `;
        for (let i = 0; i < pts.length; i++) {
            const px = xScale(pts[i].x);
            const py = yScale(pts[i].y);
            if (i > 0) d += `L${px.toFixed(1)},${yScale(pts[i - 1].y).toFixed(1)} `;
            d += `L${px.toFixed(1)},${py.toFixed(1)} `;
        }
        parts.push(`<path d="${d.trim()}" fill="none" stroke="${col}" stroke-width="2"/>`);
        legItems.push({ label: `${e.label} (n=${e.ecdf.n})`, color: col, glyph: 'line' });
    });

    // Optional theoretical Normal CDF overlay
    if (opts.overlayNormal !== false && ecdfs.length === 1) {
        const st = computeSummaryStats(ecdfs[0].values, 'r7');
        if (st.sd > 0) {
            const nPts = [];
            for (let i = 0; i <= 120; i++) {
                const xv = xTicks.min + (i / 120) * (xTicks.max - xTicks.min);
                nPts.push({ x: xScale(xv), y: yScale(normalCDF((xv - st.mean) / st.sd)) });
            }
            parts.push(renderPolylinePath(nPts, { stroke: '#dc2626', strokeWidth: 1.7, dash: '5,3' }));
            legItems.push({ label: 'Normal CDF', color: '#dc2626', dash: '5,3', glyph: 'line' });
        }
    }

    parts.push(renderLegend(legItems, 'bottom', { width, y: height - (footnote ? 28 : 16), plotRect }, paletteKey));

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Empirical CDF (ECDF) — ${varLabel}`,
        subtitle,
        footnote
    });
}

function renderQqPpSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const g = groups[0];
    const qqpp = computeQQPPPoints(g.values, { positionMethod: 'blom', alpha: 0.05 });

    const width = 880;
    const height = 430;
    const leftRect = { x: 68, y: 58, width: 356, height: 300 };
    const rightRect = { x: 500, y: 58, width: 356, height: 300 };
    const col = getSeriesColor(0, paletteKey);

    const parts = [];
    if (qqpp) {
        // Left Panel: Normal Q-Q Plot
        const zVals = qqpp.qqPoints.map((p) => p.theo);
        const yVals = qqpp.qqPoints.flatMap((p) => [p.obs, p.lineY]);
        const xT = computeNiceTicks(Math.min(...zVals), Math.max(...zVals), { targetTicks: 5 });
        const yT = computeNiceTicks(Math.min(...yVals), Math.max(...yVals), { targetTicks: 5 });
        const xSc = createScale(xT.min, xT.max, leftRect.x, leftRect.x + leftRect.width, false);
        const ySc = createScale(yT.min, yT.max, leftRect.y + leftRect.height, leftRect.y, false);

        parts.push(renderAxesFrame({
            plotRect: leftRect,
            paletteKey,
            showGrid: opts.showGrid !== false,
            xType: 'numeric',
            xScale: xSc,
            xTicks: xT.ticks,
            xLabel: 'Theoretical Normal Quantiles (Z)',
            yLeftScale: ySc,
            yLeftTicks: yT,
            yLeftLabel: `Observed (${g.label})`,
            panelTitle: 'Normal Q-Q Plot (95% Envelope)'
        }));

        const clipL = 'clip-qq-left';
        const defs = `<clipPath id="${clipL}"><rect x="${leftRect.x}" y="${leftRect.y}" width="${leftRect.width}" height="${leftRect.height}"/></clipPath>`;
        const qqInner = [];

        if (opts.showCiBand !== false) {
            const ciU = qqpp.qqPoints.map((p) => ({ x: xSc(p.theo), y: ySc(p.ciHigh) }));
            const ciL = qqpp.qqPoints.map((p) => ({ x: xSc(p.theo), y: ySc(p.ciLow) }));
            qqInner.push(renderBandPath(ciU, ciL, { fill: '#dc2626', opacity: 0.12, stroke: '#dc2626', strokeDash: '3,3' }));
        }
        const linePts = [
            { x: xSc(xT.min), y: ySc(qqpp.intercept + qqpp.slope * xT.min) },
            { x: xSc(xT.max), y: ySc(qqpp.intercept + qqpp.slope * xT.max) }
        ];
        qqInner.push(renderPolylinePath(linePts, { stroke: '#dc2626', strokeWidth: 1.8 }));

        for (const pt of qqpp.qqPoints) {
            qqInner.push(renderMarker('circle', xSc(pt.theo), ySc(pt.obs), 2.8, col, '#ffffff', 0.6));
        }
        parts.push(`<g clip-path="url(#${clipL})">${qqInner.join('')}</g>`);

        // Right Panel: Normal P-P Plot
        const pTicks = { min: 0, max: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1.0], isLog: false };
        const pxSc = createScale(0, 1, rightRect.x, rightRect.x + rightRect.width, false);
        const pySc = createScale(0, 1, rightRect.y + rightRect.height, rightRect.y, false);

        parts.push(renderAxesFrame({
            plotRect: rightRect,
            paletteKey,
            showGrid: opts.showGrid !== false,
            xType: 'numeric',
            xScale: pxSc,
            xTicks: pTicks.ticks,
            xLabel: 'Observed Cumulative Probability',
            yLeftScale: pySc,
            yLeftTicks: pTicks,
            yLeftLabel: 'Expected Normal Probability',
            panelTitle: 'Normal P-P Plot'
        }));

        parts.push(renderPolylinePath([
            { x: pxSc(0), y: pySc(0) },
            { x: pxSc(1), y: pySc(1) }
        ], { stroke: '#dc2626', strokeWidth: 1.8 }));
        for (const pt of qqpp.ppPoints) {
            parts.push(renderMarker('circle', pxSc(pt.empProb), pySc(pt.theoProb), 2.8, col, '#ffffff', 0.6));
        }

        return buildSvgWrapper(width, height, parts.join(''), {
            paletteKey,
            defs,
            title: title || `Normal Q-Q & P-P Diagnostic Plots — ${g.label || varLabel}`,
            subtitle,
            footnote
        });
    }

    return buildSvgWrapper(width, height, '', { paletteKey, title: 'Insufficient data for Q-Q / P-P Plot' });
}

function renderIntervalErrorSvg(payload, opts) {
    const { groups = [], varLabel = 'Value', groupAxisLabel = '', title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const errorType = opts.errorBarType || 'ci95';
    const errorLabels = {
        ci95: '95% CI for Mean',
        ci99: '99% CI for Mean',
        se1: 'Mean ± 1 SE',
        se2: 'Mean ± 2 SE',
        sd1: 'Mean ± 1 SD',
        sd2: 'Mean ± 2 SD'
    };

    const intervals = computeGroupIntervals(groups, errorType).filter((it) => Number.isFinite(it.mean));
    const { width, height } = resolveDimensions(opts, 840, 440);
    const plotRect = { x: 68, y: 56, width: width - 94, height: height - 118 };

    const yExt = intervals.flatMap((it) => [it.low, it.high, it.mean]).filter(Number.isFinite);
    const yTicks = computeNiceTicks(Math.min(...yExt), Math.max(...yExt), { includeZero: Boolean(opts.yIncludeZero), targetTicks: 6 });
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);
    const band = createBandScale(intervals.length, plotRect.x, plotRect.x + plotRect.width, 0.36, 0.25);

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'category',
        xTicks: intervals.map((it, i) => ({ pos: band.center(i), label: it.label })),
        xLabel: groupAxisLabel,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: `${varLabel} (${errorLabels[errorType] || '95% CI'})`
    }));

    const meanPts = [];
    intervals.forEach((it, idx) => {
        const cx = band.center(idx);
        const col = getSeriesColor(idx, paletteKey);
        const yMean = yScale(it.mean);
        const yLo = yScale(it.low);
        const yHi = yScale(it.high);
        const cap = Math.min(14, band.bandwidth * 0.22);

        parts.push(`<line x1="${cx.toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="${col}" stroke-width="2"/>`);
        parts.push(`<line x1="${(cx - cap).toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${(cx + cap).toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="${col}" stroke-width="2"/>`);
        parts.push(`<line x1="${(cx - cap).toFixed(1)}" y1="${yLo.toFixed(1)}" x2="${(cx + cap).toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="${col}" stroke-width="2"/>`);
        const tip = `${it.label} (n=${it.n}) | Mean=${fmtNum(it.mean, 3)}, [${fmtNum(it.low, 3)}, ${fmtNum(it.high, 3)}]`;
        parts.push(renderMarker('circle', cx, yMean, 4.5, col, '#ffffff', 1.2, tip));
        meanPts.push({ x: cx, y: yMean });
    });

    if (opts.connectMeans && meanPts.length >= 2) {
        parts.push(renderPolylinePath(meanPts, { stroke: '#475569', strokeWidth: 1.4, dash: '4,3' }));
    }

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `Interval / Error Bar Plot — ${varLabel}`,
        subtitle: subtitle || errorLabels[errorType],
        footnote
    });
}

/**
 * ============================================================================
 * 3. XY & RELATIONSHIPS RENDERERS (SCATTER, BUBBLE, JOINT MARGINAL, SPLOM)
 * ============================================================================
 */
export function renderScatterJointSvg(payload, opts = {}) {
    const {
        xLabel = 'X',
        yLabel = 'Y',
        sizeLabel = '',
        groups = [],           // [{ label, x, y, size, rowLabels }]
        title = '',
        subtitle = '',
        footnote = ''
    } = payload;

    const subType = opts.subType || 'xy-scatter';
    const isJoint = subType === 'joint-marginal';
    const isBubble = subType === 'bubble';
    const isConnected = subType === 'xy-connected';
    const paletteKey = opts.palette || 'eviews';

    const { width, height } = resolveDimensions(opts, isJoint ? 840 : 840, isJoint ? 560 : 480);
    const marginalTopH = isJoint ? 76 : 0;
    const marginalRightW = isJoint ? 82 : 0;
    const legendPos = opts.legendPos || (groups.length > 1 || opts.trendFit !== 'none' || opts.smoother === 'loess' || opts.showEllipse ? 'bottom' : 'none');

    const padTop = (title ? (subtitle ? 56 : 42) : 22) + marginalTopH;
    const padLeft = 68;
    const padRight = (legendPos === 'right' ? 186 : 24) + marginalRightW;
    const padBottom = (legendPos === 'bottom' ? 84 : 56) + (footnote ? 14 : 0);

    const plotRect = {
        x: padLeft,
        y: padTop,
        width: width - padLeft - padRight,
        height: height - padTop - padBottom
    };

    const allX = groups.flatMap((g) => g.x).filter(Number.isFinite);
    const allY = groups.flatMap((g) => g.y).filter(Number.isFinite);
    const allSizes = isBubble ? groups.flatMap((g) => g.size || []).filter((v) => Number.isFinite(v) && v > 0) : [];
    const minSize = allSizes.length ? Math.min(...allSizes) : 1;
    const maxSize = allSizes.length ? Math.max(...allSizes) : 1;

    const xTicks = computeNiceTicks(Math.min(...allX), Math.max(...allX), {
        logScale: Boolean(opts.xLogScale),
        includeZero: Boolean(opts.xIncludeZero),
        targetTicks: 6
    });
    const yTicks = computeNiceTicks(Math.min(...allY), Math.max(...allY), {
        logScale: Boolean(opts.yLogScale),
        includeZero: Boolean(opts.yIncludeZero),
        customMin: opts.yMin,
        customMax: opts.yMax,
        targetTicks: 6
    });

    const xScale = createScale(xTicks.min, xTicks.max, plotRect.x, plotRect.x + plotRect.width, xTicks.isLog);
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, yTicks.isLog);

    const clipId = `clip-xy-${Math.abs(Math.round(width * 17 + allX.length))}`;
    const defs = `<clipPath id="${clipId}"><rect x="${plotRect.x}" y="${plotRect.y}" width="${plotRect.width}" height="${plotRect.height}"/></clipPath>`;

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'numeric',
        xScale,
        xTicks: xTicks.ticks,
        xLabel,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: yLabel
    }));

    // Reference lines on Y
    parts.push(renderReferenceLines(buildAutoRefLines(allY, opts, 'horizontal'), xScale, yScale, plotRect));

    const inner = [];
    const legendItems = [];
    const annotationLines = [];

    // 1. Data Points (per group)
    groups.forEach((g, gIdx) => {
        const col = getSeriesColor(gIdx, paletteKey);
        const shape = getSeriesMarker(gIdx);
        const pts = [];

        for (let i = 0; i < g.x.length; i++) {
            const xv = g.x[i], yv = g.y[i];
            if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
            const px = xScale(xv), py = yScale(yv);
            if (!Number.isFinite(px) || !Number.isFinite(py)) continue;

            let r = allX.length > 300 ? 2.6 : 3.6;
            if (isBubble && g.size && Number.isFinite(g.size[i]) && g.size[i] > 0) {
                const frac = maxSize > minSize ? (g.size[i] - minSize) / (maxSize - minSize) : 0.5;
                r = 4 + Math.sqrt(frac) * 14;
            }
            const lbl = g.rowLabels ? g.rowLabels[i] : String(i + 1);
            const szTxt = isBubble && g.size && Number.isFinite(g.size[i]) ? `, ${sizeLabel}=${fmtNum(g.size[i], 2)}` : '';
            const tip = `${g.label} (#${lbl}): X=${fmtNum(xv, 3)}, Y=${fmtNum(yv, 3)}${szTxt}`;
            pts.push({ x: px, y: py, xv, yv, r, tip, lbl });
        }

        if (isConnected && pts.length >= 2) {
            inner.push(renderPolylinePath(pts, { stroke: col, strokeWidth: 1.4, opacity: 0.72 }));
        }

        for (const p of pts) {
            if (isBubble) {
                inner.push(`<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${p.r.toFixed(1)}" fill="${col}" fill-opacity="0.45" stroke="${col}" stroke-width="1.2"><title>${escapeXml(p.tip)}</title></circle>`);
            } else {
                inner.push(renderMarker(shape, p.x, p.y, p.r, col, '#ffffff', 0.65, p.tip));
            }
        }

        if (groups.length > 1 || isBubble) {
            legendItems.push({ label: g.label, color: col, glyph: 'dot', marker: isBubble ? 'circle' : shape });
        }

        // Confidence Ellipse per group if grouped
        if (opts.showEllipse && groups.length > 1) {
            const ell = computeConfidenceEllipse(g.x, g.y, opts.ellipseLevel || 0.95);
            if (ell) {
                const ePts = ell.points.map((p) => ({ x: xScale(p.x), y: yScale(p.y) }));
                inner.push(renderPolylinePath(ePts, { stroke: col, strokeWidth: 1.6, dash: '5,3' }));
            }
        }
    });

    // Overall Confidence Ellipse (when ungrouped)
    if (opts.showEllipse && groups.length === 1) {
        const lvl = opts.ellipseLevel || 0.95;
        const ell = computeConfidenceEllipse(allX, allY, lvl);
        if (ell) {
            const ePts = ell.points.map((p) => ({ x: xScale(p.x), y: yScale(p.y) }));
            inner.push(renderPolylinePath(ePts, { stroke: '#0f766e', strokeWidth: 1.8, dash: '5,3' }));
            legendItems.push({ label: `${Math.round(lvl * 100)}% Conf. Ellipse`, color: '#0f766e', dash: '5,3', glyph: 'line' });
        }
    }

    // 2. Parametric Trend Fit + CI/PI Bands
    if (opts.trendFit && opts.trendFit !== 'none') {
        const fitTargets = (opts.fitByGroup && groups.length > 1) ? groups : [{ label: 'Overall', x: allX, y: allY }];
        fitTargets.forEach((ft, fIdx) => {
            const fit = fitParametricTrend(ft.x, ft.y, opts.trendFit, { confLevel: 0.95 });
            if (!fit.ok) return;
            const fitCol = (opts.fitByGroup && groups.length > 1) ? getSeriesColor(fIdx, paletteKey) : '#dc2626';
            const linePts = fit.curvePoints.map((p) => ({ x: xScale(p.x), y: yScale(p.y) }));

            if (opts.showPiBand && fitTargets.length === 1) {
                const piU = fit.curvePoints.map((p) => ({ x: xScale(p.x), y: yScale(p.piHigh) }));
                const piL = fit.curvePoints.map((p) => ({ x: xScale(p.x), y: yScale(p.piLow) }));
                inner.push(renderBandPath(piU, piL, { fill: fitCol, opacity: 0.08, stroke: fitCol, strokeDash: '2,3' }));
            }
            if (opts.showCiBand) {
                const ciU = fit.curvePoints.map((p) => ({ x: xScale(p.x), y: yScale(p.ciHigh) }));
                const ciL = fit.curvePoints.map((p) => ({ x: xScale(p.x), y: yScale(p.ciLow) }));
                inner.push(renderBandPath(ciU, ciL, { fill: fitCol, opacity: 0.16 }));
            }
            inner.push(renderPolylinePath(linePts, { stroke: fitCol, strokeWidth: 2.1 }));
            if (fitTargets.length === 1) {
                legendItems.push({ label: `${opts.trendFit.toUpperCase()} Fit`, color: fitCol, glyph: 'line' });
                if (opts.showEquation) {
                    annotationLines.push(fit.equation);
                    annotationLines.push(`R² = ${fmtNum(fit.r2, 4)}, Adj. R² = ${fmtNum(fit.adjR2, 4)}, n = ${fit.n}`);
                }
            }
        });
    }

    // 3. LOESS Smoother
    if (opts.smoother === 'loess') {
        const span = opts.loessSpan || 0.5;
        const deg = opts.loessDegree || 1;
        const loPts = computeLoessSmooth(allX, allY, { span, degree: deg }).map((p) => ({ x: xScale(p.x), y: yScale(p.y) }));
        inner.push(renderPolylinePath(loPts, { stroke: '#7c3aed', strokeWidth: 2.2 }));
        legendItems.push({ label: `LOESS (α=${span})`, color: '#7c3aed', glyph: 'line' });
    }

    // 4. Rug Plot on X and Y
    if (opts.showRug) {
        const xBase = plotRect.y + plotRect.height;
        const yBase = plotRect.x;
        for (let i = 0; i < allX.length; i++) {
            const rx = xScale(allX[i]);
            const ry = yScale(allY[i]);
            if (Number.isFinite(rx)) inner.push(`<line x1="${rx.toFixed(1)}" y1="${xBase}" x2="${rx.toFixed(1)}" y2="${xBase - 6}" stroke="#334155" stroke-opacity="0.4" stroke-width="0.8"/>`);
            if (Number.isFinite(ry)) inner.push(`<line x1="${yBase}" y1="${ry.toFixed(1)}" x2="${yBase + 6}" y2="${ry.toFixed(1)}" stroke="#334155" stroke-opacity="0.4" stroke-width="0.8"/>`);
        }
    }

    // 5. Outlier labeling (standardized residual or bivariate distance > 2.8 SD)
    if (opts.labelOutliers && allX.length >= 6) {
        const sx = computeSummaryStats(allX, 'r7');
        const sy = computeSummaryStats(allY, 'r7');
        if (sx.sd > 0 && sy.sd > 0) {
            const tagged = [];
            groups.forEach((g) => {
                for (let i = 0; i < g.x.length; i++) {
                    if (!Number.isFinite(g.x[i]) || !Number.isFinite(g.y[i])) continue;
                    const dist = Math.hypot((g.x[i] - sx.mean) / sx.sd, (g.y[i] - sy.mean) / sy.sd);
                    if (dist > 3.0) {
                        tagged.push({ dist, px: xScale(g.x[i]), py: yScale(g.y[i]), lbl: g.rowLabels ? g.rowLabels[i] : String(i + 1) });
                    }
                }
            });
            tagged.sort((a, b) => b.dist - a.dist);
            tagged.slice(0, 10).forEach((t) => {
                inner.push(`<circle cx="${t.px.toFixed(1)}" cy="${t.py.toFixed(1)}" r="5.2" fill="none" stroke="#dc2626" stroke-width="1.3"/>`);
                inner.push(`<text x="${(t.px + 6).toFixed(1)}" y="${(t.py - 4).toFixed(1)}" font-size="9" font-weight="600" fill="#b91c1c">${escapeXml(truncateLabel(t.lbl, 8))}</text>`);
            });
        }
    }

    parts.push(`<g clip-path="url(#${clipId})">${inner.join('')}</g>`);

    // 6. Marginal Histograms + KDE (for Joint / Marginal Plot)
    if (isJoint) {
        const mCol = getSeriesColor(0, paletteKey);
        const topArea = { x: plotRect.x, y: plotRect.y - marginalTopH + 6, width: plotRect.width, height: marginalTopH - 12 };
        const rightArea = { x: plotRect.x + plotRect.width + 6, y: plotRect.y, width: marginalRightW - 12, height: plotRect.height };

        // Top X marginal histogram
        const hX = computeHistogramBins(allX, { rule: 'fd', yMode: 'density' });
        const maxHX = Math.max(...hX.bins.map((b) => b.value), 1e-9);
        for (const b of hX.bins) {
            const x0 = Math.max(topArea.x, xScale(b.x0));
            const x1 = Math.min(topArea.x + topArea.width, xScale(b.x1));
            const h = (b.value / maxHX) * topArea.height;
            if (x1 > x0) {
                parts.push(`<rect x="${x0.toFixed(1)}" y="${(topArea.y + topArea.height - h).toFixed(1)}" width="${Math.max(1, x1 - x0 - 0.6).toFixed(1)}" height="${h.toFixed(1)}" fill="${mCol}" fill-opacity="0.45" stroke="#ffffff" stroke-width="0.6"/>`);
            }
        }
        const kdeX = computeKDE(allX, { gridPoints: 90 });
        if (kdeX.points.length >= 2) {
            const maxKX = Math.max(maxHX, ...kdeX.points.map((p) => p.y));
            const kPts = kdeX.points
                .filter((p) => p.x >= xTicks.min && p.x <= xTicks.max)
                .map((p) => ({ x: xScale(p.x), y: topArea.y + topArea.height - (p.y / maxKX) * topArea.height }));
            parts.push(renderPolylinePath(kPts, { stroke: mCol, strokeWidth: 1.5 }));
        }

        // Right Y marginal histogram (horizontal bars)
        const hY = computeHistogramBins(allY, { rule: 'fd', yMode: 'density' });
        const maxHY = Math.max(...hY.bins.map((b) => b.value), 1e-9);
        for (const b of hY.bins) {
            const yTop = Math.max(rightArea.y, yScale(b.x1));
            const yBot = Math.min(rightArea.y + rightArea.height, yScale(b.x0));
            const w = (b.value / maxHY) * rightArea.width;
            if (yBot > yTop) {
                parts.push(`<rect x="${rightArea.x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(1, yBot - yTop - 0.6).toFixed(1)}" fill="${mCol}" fill-opacity="0.45" stroke="#ffffff" stroke-width="0.6"/>`);
            }
        }
        const kdeY = computeKDE(allY, { gridPoints: 90 });
        if (kdeY.points.length >= 2) {
            const maxKY = Math.max(maxHY, ...kdeY.points.map((p) => p.y));
            const kPts = kdeY.points
                .filter((p) => p.x >= yTicks.min && p.x <= yTicks.max)
                .map((p) => ({ x: rightArea.x + (p.y / maxKY) * rightArea.width, y: yScale(p.x) }));
            parts.push(renderPolylinePath(kPts, { stroke: mCol, strokeWidth: 1.5 }));
        }
    }

    if (annotationLines.length > 0) {
        parts.push(renderAnnotationBox(annotationLines, plotRect.x + 10, plotRect.y + 10, { paletteKey }));
    }

    if (legendPos !== 'none' && legendItems.length > 0) {
        parts.push(renderLegend(legendItems, legendPos, {
            width,
            plotRect,
            x: plotRect.x + plotRect.width + marginalRightW + 12,
            y: legendPos === 'right' ? plotRect.y : height - (footnote ? 36 : 22)
        }, paletteKey));
    }

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        defs,
        title: title || `${yLabel} vs. ${xLabel}`,
        subtitle,
        footnote
    });
}

/**
 * Scatterplot Matrix (SPLOM): Diagonal Hist+KDE, Lower Scatter+Fit, Upper Pearson/Spearman r.
 */
export function renderMatrixSplomSvg(payload, opts = {}) {
    const { seriesList = [], corrMatrix = null, groupIndex = null, groupLabels = [], title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const pal = getPalette(paletteKey);
    const k = Math.min(seriesList.length, 8);
    const size = Math.max(540, Math.min(860, 110 + k * 118));
    const padTop = title ? (subtitle ? 56 : 42) : 26;
    const padLeft = 42;
    const padRight = 24;
    const padBottom = (groupLabels.length > 1 ? 54 : 34) + (footnote ? 14 : 0);
    const gap = 8;
    const cellW = (size - padLeft - padRight - (k - 1) * gap) / k;
    const cellH = (size - padTop - padBottom - (k - 1) * gap) / k;

    const ranges = seriesList.slice(0, k).map((s) => {
        const v = filterFinite(s.values);
        const min = v.length ? Math.min(...v) : 0;
        const max = v.length ? Math.max(...v) : 1;
        const pad = (max - min) * 0.06 || 1;
        return { min: min - pad, max: max + pad };
    });

    const parts = [];
    const isMono = paletteKey === 'apa';

    for (let r = 0; r < k; r++) {
        for (let c = 0; c < k; c++) {
            const cx = padLeft + c * (cellW + gap);
            const cy = padTop + r * (cellH + gap);

            if (r === c) {
                // Diagonal: Histogram + KDE + Variable Name
                parts.push(`<rect x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" width="${cellW.toFixed(1)}" height="${cellH.toFixed(1)}" fill="${pal.plotBg}" stroke="${pal.frameBorder}" stroke-width="1"/>`);
                const vals = filterFinite(seriesList[r].values);
                const hist = computeHistogramBins(vals, { rule: 'sturges', yMode: 'density' });
                const maxH = Math.max(...hist.bins.map((b) => b.value), 1e-9);
                const xSc = createScale(ranges[r].min, ranges[r].max, cx + 4, cx + cellW - 4, false);
                const col = getSeriesColor(0, paletteKey);

                for (const b of hist.bins) {
                    const bx0 = xSc(b.x0), bx1 = xSc(b.x1);
                    const bh = (b.value / maxH) * (cellH - 28);
                    parts.push(`<rect x="${bx0.toFixed(1)}" y="${(cy + cellH - 4 - bh).toFixed(1)}" width="${Math.max(1, bx1 - bx0 - 0.5).toFixed(1)}" height="${bh.toFixed(1)}" fill="${col}" fill-opacity="0.45"/>`);
                }
                const kde = computeKDE(vals, { gridPoints: 60 });
                if (kde.points.length >= 2) {
                    const maxK = Math.max(maxH, ...kde.points.map((p) => p.y));
                    const kPts = kde.points
                        .filter((p) => p.x >= ranges[r].min && p.x <= ranges[r].max)
                        .map((p) => ({ x: xSc(p.x), y: cy + cellH - 4 - (p.y / maxK) * (cellH - 28) }));
                    parts.push(renderPolylinePath(kPts, { stroke: col, strokeWidth: 1.5 }));
                }
                parts.push(`<text x="${(cx + cellW / 2).toFixed(1)}" y="${(cy + 15).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${pal.textColor}">${escapeXml(truncateLabel(seriesList[r].label, 14))}</text>`);
            } else if (r > c) {
                // Lower triangle: Scatter + Linear Fit
                parts.push(`<rect x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" width="${cellW.toFixed(1)}" height="${cellH.toFixed(1)}" fill="${pal.plotBg}" stroke="${pal.gridColor}" stroke-width="1"/>`);
                const xSc = createScale(ranges[c].min, ranges[c].max, cx + 4, cx + cellW - 4, false);
                const ySc = createScale(ranges[r].min, ranges[r].max, cy + cellH - 4, cy + 4, false);
                const xv = seriesList[c].values;
                const yv = seriesList[r].values;
                const len = Math.min(xv.length, yv.length);
                const stride = len > 350 ? Math.ceil(len / 350) : 1;

                for (let i = 0; i < len; i += stride) {
                    if (!Number.isFinite(xv[i]) || !Number.isFinite(yv[i])) continue;
                    const gCol = groupIndex ? getSeriesColor(groupIndex[i] || 0, paletteKey) : getSeriesColor(0, paletteKey);
                    parts.push(`<circle cx="${xSc(xv[i]).toFixed(1)}" cy="${ySc(yv[i]).toFixed(1)}" r="2.0" fill="${gCol}" fill-opacity="0.62"/>`);
                }

                if (opts.trendFit !== 'none') {
                    const fit = fitParametricTrend(xv, yv, opts.trendFit || 'linear', { gridPoints: 30 });
                    if (fit.ok) {
                        const fPts = fit.curvePoints
                            .filter((p) => p.y >= ranges[r].min && p.y <= ranges[r].max)
                            .map((p) => ({ x: xSc(p.x), y: ySc(p.y) }));
                        parts.push(renderPolylinePath(fPts, { stroke: '#dc2626', strokeWidth: 1.4 }));
                    }
                }
            } else {
                // Upper triangle: Correlation r + p-value stars + subtle tint
                const rVal = corrMatrix ? corrMatrix.r[r][c] : NaN;
                const pVal = corrMatrix ? corrMatrix.p[r][c] : NaN;
                const bgFill = Number.isFinite(rVal) ? corrColor(rVal * 0.45, isMono) : '#f8fafc';
                parts.push(`<rect x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" width="${cellW.toFixed(1)}" height="${cellH.toFixed(1)}" fill="${bgFill}" stroke="${pal.gridColor}" stroke-width="1"/>`);
                const rTxt = Number.isFinite(rVal) ? `${rVal.toFixed(3)}${pStars(pVal)}` : '—';
                const pTxt = Number.isFinite(pVal) ? (pVal < 0.001 ? 'p < .001' : `p = ${pVal.toFixed(3)}`) : '';
                parts.push(`<text x="${(cx + cellW / 2).toFixed(1)}" y="${(cy + cellH / 2 - 2).toFixed(1)}" text-anchor="middle" font-size="${k > 5 ? 10.5 : 12.5}" font-weight="700" fill="${pal.textColor}">${escapeXml(rTxt)}</text>`);
                if (pTxt) {
                    parts.push(`<text x="${(cx + cellW / 2).toFixed(1)}" y="${(cy + cellH / 2 + 13).toFixed(1)}" text-anchor="middle" font-size="9" fill="${pal.mutedText}">${escapeXml(pTxt)}</text>`);
                }
            }
        }
    }

    if (groupLabels.length > 1) {
        const legItems = groupLabels.map((lbl, idx) => ({ label: lbl, color: getSeriesColor(idx, paletteKey), glyph: 'dot' }));
        parts.push(renderLegend(legItems, 'bottom', { width: size, y: size - (footnote ? 28 : 16), plotRect: { x: padLeft, y: padTop, width: size - padLeft - padRight, height: size - padTop - padBottom } }, paletteKey));
    }

    return buildSvgWrapper(size, size, parts.join(''), {
        paletteKey,
        title: title || 'Scatterplot Matrix (SPLOM)',
        subtitle,
        footnote: footnote || '* p < .05, ** p < .01, *** p < .001'
    });
}

/**
 * ============================================================================
 * 4. MULTI-SERIES & STRUCTURE RENDERERS (BAR/AREA, HEATMAP, PARALLEL COORDS)
 * ============================================================================
 */
export function renderCategoricalSvg(payload, opts = {}) {
    const {
        categories = [],
        seriesList = [],  // [{ label, values }] (length = categories.length)
        xLabel = '',
        yLabel = 'Value',
        title = '',
        subtitle = '',
        footnote = ''
    } = payload;

    const subType = opts.subType || 'clustered-bar';
    const paletteKey = opts.palette || 'eviews';
    const { width, height } = resolveDimensions(opts, 860, 450);
    const plotRect = { x: 68, y: 56, width: width - 94, height: height - 126 };
    const nCat = categories.length;
    const nSer = seriesList.length;

    const is100 = subType === 'stacked-bar-100';
    const isStackedBar = subType === 'stacked-bar' || is100;
    const isStackedArea = subType === 'stacked-area';

    // Compute normalized / stacked values
    const catTotals = new Array(nCat).fill(0);
    for (let c = 0; c < nCat; c++) {
        for (let s = 0; s < nSer; s++) {
            const v = seriesList[s].values[c];
            if (Number.isFinite(v)) catTotals[c] += Math.abs(v);
        }
    }

    let yMin = 0, yMax = 1;
    if (is100) {
        yMin = 0; yMax = 100;
    } else if (isStackedBar || isStackedArea) {
        let maxPos = 0, minNeg = 0;
        for (let c = 0; c < nCat; c++) {
            let pos = 0, neg = 0;
            for (let s = 0; s < nSer; s++) {
                const v = seriesList[s].values[c];
                if (!Number.isFinite(v)) continue;
                if (v >= 0) pos += v; else neg += v;
            }
            if (pos > maxPos) maxPos = pos;
            if (neg < minNeg) minNeg = neg;
        }
        yMin = minNeg;
        yMax = Math.max(maxPos, 1e-6);
    } else {
        const allV = seriesList.flatMap((s) => filterFinite(s.values));
        yMin = allV.length ? Math.min(0, ...allV) : 0;
        yMax = allV.length ? Math.max(0, ...allV) : 1;
    }

    const yTicks = computeNiceTicks(yMin, yMax, { includeZero: true, targetTicks: 6 });
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);
    const band = createBandScale(nCat, plotRect.x, plotRect.x + plotRect.width, 0.24, 0.16);
    const vis = selectVisibleCategoryTicks(categories, plotRect.width, 58);
    const xTicks = vis.indices.map((idx) => ({ pos: band.center(idx), label: categories[idx] }));

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'category',
        xTicks,
        xLabel,
        xRotate: vis.rotate,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: is100 ? 'Percentage (%)' : yLabel
    }));

    const legendItems = seriesList.map((s, idx) => ({ label: s.label, color: getSeriesColor(idx, paletteKey), glyph: 'bar' }));

    if (isStackedArea) {
        const xScale = createScale(0, Math.max(1, nCat - 1), plotRect.x + 8, plotRect.x + plotRect.width - 8, false);
        const cumulativePrev = new Array(nCat).fill(0);

        seriesList.forEach((s, sIdx) => {
            const col = getSeriesColor(sIdx, paletteKey);
            const upperPts = [];
            const lowerPts = [];
            for (let c = 0; c < nCat; c++) {
                const v = Math.max(0, Number.isFinite(s.values[c]) ? s.values[c] : 0);
                const lo = cumulativePrev[c];
                const hi = lo + v;
                cumulativePrev[c] = hi;
                const px = nCat === 1 ? plotRect.x + plotRect.width / 2 : xScale(c);
                upperPts.push({ x: px, y: yScale(hi) });
                lowerPts.push({ x: px, y: yScale(lo) });
            }
            parts.push(renderBandPath(upperPts, lowerPts, { fill: col, opacity: 0.65, stroke: col }));
        });
    } else if (isStackedBar) {
        for (let c = 0; c < nCat; c++) {
            const xLeft = band(c);
            const bw = band.bandwidth;
            let posAcc = 0, negAcc = 0;
            for (let s = 0; s < nSer; s++) {
                const raw = seriesList[s].values[c];
                if (!Number.isFinite(raw)) continue;
                const val = is100 ? (catTotals[c] > 0 ? (Math.abs(raw) / catTotals[c]) * 100 : 0) : raw;
                const col = getSeriesColor(s, paletteKey);
                let y0, y1;
                if (val >= 0) {
                    y0 = posAcc; y1 = posAcc + val; posAcc = y1;
                } else {
                    y0 = negAcc; y1 = negAcc + val; negAcc = y1;
                }
                const pyTop = yScale(Math.max(y0, y1));
                const pyBot = yScale(Math.min(y0, y1));
                const tip = `${categories[c]} — ${seriesList[s].label}: ${fmtNum(val, is100 ? 1 : 3)}${is100 ? '%' : ''}`;
                parts.push(`<rect x="${xLeft.toFixed(1)}" y="${pyTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(0.6, pyBot - pyTop).toFixed(1)}" fill="${col}" fill-opacity="0.86" stroke="#ffffff" stroke-width="0.6"><title>${escapeXml(tip)}</title></rect>`);
            }
        }
    } else {
        // Clustered Bar
        const subW = band.bandwidth / Math.max(1, nSer);
        const zeroY = yScale(0);
        for (let c = 0; c < nCat; c++) {
            const xStart = band(c);
            for (let s = 0; s < nSer; s++) {
                const val = seriesList[s].values[c];
                if (!Number.isFinite(val)) continue;
                const col = getSeriesColor(s, paletteKey);
                const py = yScale(val);
                const top = Math.min(py, zeroY);
                const h = Math.max(0.8, Math.abs(zeroY - py));
                const tip = `${categories[c]} — ${seriesList[s].label}: ${fmtNum(val, 3)}`;
                parts.push(`<rect x="${(xStart + s * subW).toFixed(1)}" y="${top.toFixed(1)}" width="${Math.max(1.2, subW - 1.2).toFixed(1)}" height="${h.toFixed(1)}" fill="${col}" fill-opacity="0.85" stroke="${col}" stroke-width="0.5"><title>${escapeXml(tip)}</title></rect>`);
            }
        }
    }

    parts.push(renderLegend(legendItems, 'bottom', { width, y: height - (footnote ? 30 : 18), plotRect }, paletteKey));

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || (is100 ? '100% Stacked Bar Chart' : (isStackedBar ? 'Stacked Bar Chart' : (isStackedArea ? 'Stacked Area Chart' : 'Clustered Bar Chart'))),
        subtitle,
        footnote
    });
}

export function renderHeatmapSvg(payload, opts = {}) {
    const { corrMatrix, title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const pal = getPalette(paletteKey);
    const isMono = paletteKey === 'apa';
    const labels = corrMatrix.labels;
    const k = labels.length;

    const cellSize = Math.max(42, Math.min(72, Math.floor(540 / Math.max(1, k))));
    const padLeft = 128;
    const padTop = title ? (subtitle ? 64 : 50) : 34;
    const padRight = 92;
    const padBottom = 112;
    const gridW = k * cellSize;
    const gridH = k * cellSize;
    const width = padLeft + gridW + padRight;
    const height = padTop + gridH + padBottom;

    const parts = [];
    for (let r = 0; r < k; r++) {
        // Row label
        parts.push(`<text x="${(padLeft - 8).toFixed(1)}" y="${(padTop + r * cellSize + cellSize / 2 + 4).toFixed(1)}" text-anchor="end" font-size="10.5" font-weight="600" fill="${pal.textColor}">${escapeXml(truncateLabel(labels[r], 16))}</text>`);
        // Column label (rotated below)
        const colX = padLeft + r * cellSize + cellSize / 2;
        const colY = padTop + gridH + 12;
        parts.push(`<text x="${colX.toFixed(1)}" y="${colY.toFixed(1)}" text-anchor="end" font-size="10.5" font-weight="600" fill="${pal.textColor}" transform="rotate(-38 ${colX.toFixed(1)} ${colY.toFixed(1)})">${escapeXml(truncateLabel(labels[r], 16))}</text>`);

        for (let c = 0; c < k; c++) {
            const val = corrMatrix.r[r][c];
            const pVal = corrMatrix.p[r][c];
            const x = padLeft + c * cellSize;
            const y = padTop + r * cellSize;
            const fill = corrColor(val, isMono);
            const textColor = Math.abs(val) > 0.52 ? '#ffffff' : '#0f172a';
            const tip = `${labels[r]} × ${labels[c]}: r = ${fmtNum(val, 4)}, p = ${fmtNum(pVal, 4)}, n = ${corrMatrix.n[r][c]}`;

            parts.push(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${cellSize}" height="${cellSize}" fill="${fill}" stroke="#ffffff" stroke-width="1.2"><title>${escapeXml(tip)}</title></rect>`);
            if (Number.isFinite(val)) {
                const stars = r === c ? '' : pStars(pVal);
                parts.push(`<text x="${(x + cellSize / 2).toFixed(1)}" y="${(y + cellSize / 2 + 3.5).toFixed(1)}" text-anchor="middle" font-size="${cellSize < 50 ? 9.5 : 11}" font-weight="600" fill="${textColor}">${val.toFixed(2)}${stars}</text>`);
            }
        }
    }

    // Colorbar legend on right
    const cbX = padLeft + gridW + 24;
    const cbY = padTop;
    const cbW = 16;
    const cbH = gridH;
    const steps = 40;
    for (let i = 0; i < steps; i++) {
        const frac = 1 - (i / (steps - 1)) * 2; // +1 at top -> -1 at bottom
        const sy = cbY + (i / steps) * cbH;
        parts.push(`<rect x="${cbX}" y="${sy.toFixed(1)}" width="${cbW}" height="${(cbH / steps + 0.8).toFixed(1)}" fill="${corrColor(frac, isMono)}" stroke="none"/>`);
    }
    parts.push(`<rect x="${cbX}" y="${cbY}" width="${cbW}" height="${cbH}" fill="none" stroke="${pal.frameBorder}" stroke-width="1"/>`);
    [1, 0.5, 0, -0.5, -1].forEach((v) => {
        const ty = cbY + ((1 - v) / 2) * cbH;
        parts.push(`<text x="${cbX + cbW + 6}" y="${(ty + 3.5).toFixed(1)}" font-size="9.5" fill="${pal.textColor}">${v > 0 ? '+' + v.toFixed(1) : v.toFixed(1)}</text>`);
    });

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || `${corrMatrix.method === 'spearman' ? 'Spearman' : 'Pearson'} Correlation Heatmap`,
        subtitle,
        footnote: footnote || '* p < .05, ** p < .01, *** p < .001'
    });
}

export function renderParallelProfileSvg(payload, opts = {}) {
    const { seriesList = [], groupIndex = null, groupLabels = [], title = '', subtitle = '', footnote = '' } = payload;
    const paletteKey = opts.palette || 'eviews';
    const pal = getPalette(paletteKey);
    const scaleMode = opts.parallelScale || 'minmax'; // 'minmax' | 'zscore' | 'raw'

    const { width, height } = resolveDimensions(opts, 860, 450);
    const plotRect = { x: 64, y: 58, width: width - 96, height: height - 126 };
    const k = seriesList.length;
    const nObs = Math.max(...seriesList.map((s) => s.values.length), 0);

    // Transform each variable into common vertical display range
    const transformed = seriesList.map((s) => {
        const st = computeSummaryStats(s.values, 'r7');
        return s.values.map((v) => {
            if (!Number.isFinite(v)) return NaN;
            if (scaleMode === 'zscore') return st.sd > 0 ? (v - st.mean) / st.sd : 0;
            if (scaleMode === 'minmax') return st.max > st.min ? (v - st.min) / (st.max - st.min) : 0.5;
            return v;
        });
    });

    const allT = transformed.flat().filter(Number.isFinite);
    const yTicks = scaleMode === 'minmax'
        ? { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], isLog: false }
        : computeNiceTicks(Math.min(...allT), Math.max(...allT), { targetTicks: 5 });
    const yScale = createScale(yTicks.min, yTicks.max, plotRect.y + plotRect.height, plotRect.y, false);
    const xPos = (j) => (k === 1 ? plotRect.x + plotRect.width / 2 : plotRect.x + (j / (k - 1)) * plotRect.width);

    const parts = [];
    parts.push(renderAxesFrame({
        plotRect,
        paletteKey,
        showGrid: opts.showGrid !== false,
        xType: 'category',
        xTicks: seriesList.map((s, j) => ({ pos: xPos(j), label: s.label })),
        xRotate: k > 6,
        yLeftScale: yScale,
        yLeftTicks: yTicks,
        yLeftLabel: scaleMode === 'minmax' ? 'Normalized [0–1]' : (scaleMode === 'zscore' ? 'Z-Score' : 'Raw Value')
    }));

    // Vertical axis bars at each variable
    for (let j = 0; j < k; j++) {
        parts.push(`<line x1="${xPos(j).toFixed(1)}" y1="${plotRect.y}" x2="${xPos(j).toFixed(1)}" y2="${plotRect.y + plotRect.height}" stroke="${pal.axisColor}" stroke-width="1" stroke-opacity="0.5"/>`);
    }

    // Individual observation polylines (capped at 350 for clean visual legibility)
    const stride = nObs > 350 ? Math.ceil(nObs / 350) : 1;
    const obsOp = nObs > 120 ? 0.16 : 0.28;
    for (let i = 0; i < nObs; i += stride) {
        const gIdx = groupIndex ? (groupIndex[i] || 0) : 0;
        const col = getSeriesColor(gIdx, paletteKey);
        const pts = [];
        for (let j = 0; j < k; j++) {
            const v = transformed[j][i];
            pts.push(Number.isFinite(v) ? { x: xPos(j), y: yScale(v) } : null);
        }
        parts.push(renderPolylinePath(pts, { stroke: col, strokeWidth: 1.0, opacity: obsOp }));
    }

    // Bold group mean profiles
    const nGroups = Math.max(1, groupLabels.length);
    const legItems = [];
    for (let g = 0; g < nGroups; g++) {
        const col = getSeriesColor(g, paletteKey);
        const meanPts = [];
        for (let j = 0; j < k; j++) {
            const vals = [];
            for (let i = 0; i < nObs; i++) {
                const idx = groupIndex ? (groupIndex[i] || 0) : 0;
                if (idx === g && Number.isFinite(transformed[j][i])) vals.push(transformed[j][i]);
            }
            if (vals.length > 0) {
                const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
                meanPts.push({ x: xPos(j), y: yScale(avg) });
            } else {
                meanPts.push(null);
            }
        }
        parts.push(renderPolylinePath(meanPts, { stroke: col, strokeWidth: 2.8 }));
        for (const pt of meanPts) {
            if (pt) parts.push(renderMarker('circle', pt.x, pt.y, 3.5, col, '#ffffff', 0.9));
        }
        legItems.push({ label: groupLabels[g] ? `${groupLabels[g]} (Mean)` : 'Overall Mean', color: col, glyph: 'line', marker: 'circle' });
    }

    parts.push(renderLegend(legItems, 'bottom', { width, y: height - (footnote ? 30 : 18), plotRect }, paletteKey));

    return buildSvgWrapper(width, height, parts.join(''), {
        paletteKey,
        title: title || 'Parallel Coordinates / Profile Plot',
        subtitle,
        footnote
    });
}
