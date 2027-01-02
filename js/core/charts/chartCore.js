/**
 * js/core/charts/chartCore.js
 * Shared SVG Chart Core for Statistikian Analytic Tools (SAT)
 * Reusable primitives: Palettes, Nice Axis Ticks (Linear/Log10), Dual Y-Axis,
 * Multi-Panel Grid, Reference Lines, Shaded Event Bands, Legends & Annotations.
 * Pure inline SVG styling for lossless SVG/PNG/Word export via exportEngine.js.
 */

export const FONT_FAMILY = "'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif";

export const DASH_PATTERNS = [
    '',
    '6,3',
    '2,2',
    '8,3,2,3',
    '10,4',
    '4,2,1,2'
];

export const MARKER_SHAPES = [
    'circle',
    'square',
    'triangle',
    'diamond',
    'cross',
    'inv-triangle'
];

export const CHART_PALETTES = {
    eviews: {
        name: 'EViews Classic',
        colors: [
            '#1f4e79', '#c0392b', '#2e7d32', '#d35400', '#6a1b9a',
            '#00838f', '#b7950b', '#5d6d7e', '#ad1457', '#283593'
        ],
        bg: '#ffffff',
        plotBg: '#ffffff',
        frameBorder: '#334155',
        axisColor: '#334155',
        gridColor: '#e2e8f0',
        textColor: '#0f172a',
        mutedText: '#475569',
        boxFrame: true,
        useDashByDefault: false
    },
    apa: {
        name: 'APA / JASP Monochrome',
        colors: [
            '#111827', '#4b5563', '#6b7280', '#1f2937', '#374151',
            '#9ca3af', '#030712', '#52525b'
        ],
        bg: '#ffffff',
        plotBg: '#ffffff',
        frameBorder: '#111827',
        axisColor: '#111827',
        gridColor: '#e5e7eb',
        textColor: '#111827',
        mutedText: '#4b5563',
        boxFrame: false,
        useDashByDefault: true
    },
    'okabe-ito': {
        name: 'Okabe-Ito (Colorblind-Safe)',
        colors: [
            '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00',
            '#56B4E9', '#882255', '#000000'
        ],
        bg: '#ffffff',
        plotBg: '#ffffff',
        frameBorder: '#334155',
        axisColor: '#334155',
        gridColor: '#e2e8f0',
        textColor: '#0f172a',
        mutedText: '#475569',
        boxFrame: true,
        useDashByDefault: false
    },
    seaborn: {
        name: 'Seaborn Modern',
        colors: [
            '#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3',
            '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD'
        ],
        bg: '#ffffff',
        plotBg: '#f8fafc',
        frameBorder: '#cbd5e1',
        axisColor: '#475569',
        gridColor: '#e2e8f0',
        textColor: '#1e293b',
        mutedText: '#64748b',
        boxFrame: true,
        useDashByDefault: false
    },
    minitab: {
        name: 'Minitab Blue',
        colors: [
            '#0054A6', '#D9531E', '#008542', '#8E24AA', '#E69F00',
            '#00838F', '#C62828', '#455A64'
        ],
        bg: '#ffffff',
        plotBg: '#ffffff',
        frameBorder: '#64748b',
        axisColor: '#334155',
        gridColor: '#e2e8f0',
        textColor: '#0f172a',
        mutedText: '#475569',
        boxFrame: true,
        useDashByDefault: false
    }
};

export function getPalette(key = 'eviews') {
    return CHART_PALETTES[key] || CHART_PALETTES.eviews;
}

export function getSeriesColor(index, paletteKey = 'eviews') {
    const pal = getPalette(paletteKey);
    return pal.colors[index % pal.colors.length];
}

export function getSeriesDash(index, paletteKey = 'eviews', forceDash = false) {
    const pal = getPalette(paletteKey);
    if (forceDash || pal.useDashByDefault) {
        return DASH_PATTERNS[index % DASH_PATTERNS.length];
    }
    return '';
}

export function getSeriesMarker(index) {
    return MARKER_SHAPES[index % MARKER_SHAPES.length];
}

export function escapeXml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&apos;');
}

export function truncateLabel(str, maxLen = 18) {
    const s = String(str ?? '');
    if (s.length <= maxLen) return s;
    return s.slice(0, Math.max(1, maxLen - 1)) + '…';
}

export function fmtNum(val, digits = 3) {
    if (!Number.isFinite(val)) return '—';
    if (Object.is(val, -0)) val = 0;
    const abs = Math.abs(val);
    if (abs > 0 && (abs >= 1e7 || abs < 1e-4)) {
        return val.toExponential(Math.min(digits, 3));
    }
    return val.toFixed(digits);
}

export function fmtAxisTick(val, isLog = false) {
    if (!Number.isFinite(val)) return '';
    if (Math.abs(val) < 1e-12) return '0';
    const abs = Math.abs(val);

    if (isLog) {
        const exp = Math.log10(abs);
        if (Math.abs(exp - Math.round(exp)) < 1e-6) {
            const p = Math.round(exp);
            if (p >= -3 && p <= 5) return String(Number(val.toPrecision(4)));
            return `1e${p}`;
        }
    }

    if (abs >= 1e6 || abs < 1e-3) {
        return val.toExponential(1).replace(/\.0e/, 'e');
    }
    if (Number.isInteger(val)) return val.toLocaleString('en-US');
    const rounded = Number(val.toPrecision(5));
    if (Math.abs(rounded) >= 1000) return rounded.toLocaleString('en-US', { maximumFractionDigits: 2 });
    return String(rounded);
}

/**
 * Generates clean human-readable axis ticks (Linear or Log10).
 */
export function computeNiceTicks(rawMin, rawMax, options = {}) {
    const {
        includeZero = false,
        logScale = false,
        customMin = null,
        customMax = null,
        targetTicks = 5,
        padRatio = 0.05
    } = options;

    let minV = Number.isFinite(customMin) ? customMin : rawMin;
    let maxV = Number.isFinite(customMax) ? customMax : rawMax;

    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
        return { min: 0, max: 1, step: 0.25, ticks: [0, 0.25, 0.5, 0.75, 1], isLog: false };
    }
    if (minV > maxV) [minV, maxV] = [maxV, minV];

    if (logScale) {
        const safeMin = minV > 0 ? minV : 1e-4;
        const safeMax = maxV > safeMin ? maxV : safeMin * 10;
        const pMin = Math.floor(Math.log10(safeMin));
        const pMax = Math.ceil(Math.log10(safeMax));
        const span = Math.max(1, pMax - pMin);
        const ticks = [];
        for (let p = pMin; p <= pMax; p++) {
            const base = Math.pow(10, p);
            ticks.push(base);
            if (span <= 2 && p < pMax) {
                ticks.push(2 * base, 5 * base);
            }
        }
        return {
            min: Math.pow(10, pMin),
            max: Math.pow(10, pMax),
            step: null,
            ticks,
            isLog: true
        };
    }

    if (includeZero) {
        if (minV > 0 && !Number.isFinite(customMin)) minV = 0;
        if (maxV < 0 && !Number.isFinite(customMax)) maxV = 0;
    }

    if (Math.abs(maxV - minV) < 1e-12) {
        const delta = Math.abs(minV) > 1e-9 ? Math.abs(minV) * 0.1 : 1;
        if (!Number.isFinite(customMin)) minV -= delta;
        if (!Number.isFinite(customMax)) maxV += delta;
    } else if (padRatio > 0) {
        const pad = (maxV - minV) * padRatio;
        if (!Number.isFinite(customMin) && !(includeZero && minV === 0)) minV -= pad;
        if (!Number.isFinite(customMax) && !(includeZero && maxV === 0)) maxV += pad;
    }

    const range = maxV - minV;
    const roughStep = range / Math.max(2, targetTicks);
    const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
    const norm = roughStep / mag;
    let niceNorm;
    if (norm <= 1.2) niceNorm = 1;
    else if (norm <= 2.2) niceNorm = 2;
    else if (norm <= 2.8) niceNorm = 2.5;
    else if (norm <= 5.5) niceNorm = 5;
    else niceNorm = 10;

    const step = niceNorm * mag;
    const niceMin = Number.isFinite(customMin) ? customMin : Math.floor(minV / step) * step;
    const niceMax = Number.isFinite(customMax) ? customMax : Math.ceil(maxV / step) * step;

    const ticks = [];
    const startTick = Math.ceil((niceMin - step * 1e-9) / step) * step;
    const maxLoops = 24;
    for (let i = 0; i < maxLoops; i++) {
        const v = startTick + i * step;
        if (v > niceMax + step * 1e-7) break;
        const cleanV = Math.abs(v) < step * 1e-10 ? 0 : Number(v.toPrecision(12));
        ticks.push(cleanV);
    }

    if (ticks.length < 2) {
        return { min: niceMin, max: niceMax, step: niceMax - niceMin, ticks: [niceMin, niceMax], isLog: false };
    }

    return {
        min: niceMin,
        max: niceMax,
        step,
        ticks,
        isLog: false
    };
}

/**
 * Creates a linear or log10 scale function with .invert(), .domain, .range, .isLog.
 */
export function createScale(domainMin, domainMax, rangeMin, rangeMax, isLog = false) {
    if (isLog) {
        const d0 = Math.log10(Math.max(1e-12, domainMin));
        const d1 = Math.log10(Math.max(1e-12, domainMax));
        const span = Math.abs(d1 - d0) < 1e-12 ? 1 : (d1 - d0);
        const fn = (val) => {
            if (!Number.isFinite(val) || val <= 0) return NaN;
            return rangeMin + ((Math.log10(val) - d0) / span) * (rangeMax - rangeMin);
        };
        fn.invert = (px) => Math.pow(10, d0 + ((px - rangeMin) / (rangeMax - rangeMin)) * span);
        fn.domain = [domainMin, domainMax];
        fn.range = [rangeMin, rangeMax];
        fn.isLog = true;
        return fn;
    }

    const span = Math.abs(domainMax - domainMin) < 1e-12 ? 1 : (domainMax - domainMin);
    const fn = (val) => {
        if (!Number.isFinite(val)) return NaN;
        return rangeMin + ((val - domainMin) / span) * (rangeMax - rangeMin);
    };
    fn.invert = (px) => domainMin + ((px - rangeMin) / (rangeMax - rangeMin)) * span;
    fn.domain = [domainMin, domainMax];
    fn.range = [rangeMin, rangeMax];
    fn.isLog = false;
    return fn;
}

/**
 * Creates a categorical band scale for bars, boxplots, violins, and discrete X axes.
 */
export function createBandScale(count, rangeMin, rangeMax, paddingInner = 0.22, paddingOuter = 0.18) {
    const n = Math.max(1, count);
    const totalW = rangeMax - rangeMin;
    const denom = n + (n - 1) * paddingInner + 2 * paddingOuter;
    const bandwidth = totalW / denom;
    const step = bandwidth * (1 + paddingInner);
    const offset = rangeMin + bandwidth * paddingOuter;

    const fn = (idx) => offset + idx * step;
    fn.center = (idx) => offset + idx * step + bandwidth / 2;
    fn.bandwidth = bandwidth;
    fn.step = step;
    fn.count = n;
    fn.range = [rangeMin, rangeMax];
    return fn;
}

/**
 * Selects non-overlapping tick indices for dense categorical / time-axis labels.
 */
export function selectVisibleCategoryTicks(labels, plotWidth, minPxPerLabel = 56) {
    const n = labels.length;
    if (n === 0) return { indices: [], rotate: false };
    const maxLabels = Math.max(2, Math.floor(plotWidth / minPxPerLabel));
    const stride = n <= maxLabels ? 1 : Math.ceil(n / maxLabels);

    const indices = [];
    for (let i = 0; i < n; i += stride) indices.push(i);
    if (indices[indices.length - 1] !== n - 1 && (n - 1 - indices[indices.length - 1]) >= stride * 0.6) {
        indices.push(n - 1);
    }

    const avgLen = indices.reduce((acc, idx) => acc + String(labels[idx] ?? '').length, 0) / Math.max(1, indices.length);
    const pxAvail = plotWidth / Math.max(1, indices.length);
    const rotate = (avgLen * 6.4) > pxAvail * 0.92;

    return { indices, rotate };
}

/**
 * Computes responsive grid geometry for Small Multiples / SPLOM / Dual-Panel charts.
 */
export function computeMultiPanelGrid(panelCount, totalWidth = 860, options = {}) {
    const {
        maxCols = 3,
        cellAspect = 0.68,
        minCellW = 240,
        gapX = 24,
        gapY = 26,
        topPad = 48,
        bottomPad = 36,
        sidePad = 18,
        forcedCols = null
    } = options;

    const cols = forcedCols
        ? Math.max(1, forcedCols)
        : Math.max(1, Math.min(panelCount, maxCols, Math.floor((totalWidth - 2 * sidePad + gapX) / (minCellW + gapX))));
    const rows = Math.ceil(panelCount / cols);
    const cellW = (totalWidth - 2 * sidePad - (cols - 1) * gapX) / cols;
    const cellH = Math.max(175, Math.round(cellW * cellAspect));
    const totalHeight = Math.round(topPad + rows * cellH + Math.max(0, rows - 1) * gapY + bottomPad);

    const cells = [];
    for (let i = 0; i < panelCount; i++) {
        const r = Math.floor(i / cols);
        const c = i % cols;
        cells.push({
            index: i,
            row: r,
            col: c,
            x: sidePad + c * (cellW + gapX),
            y: topPad + r * (cellH + gapY),
            width: cellW,
            height: cellH
        });
    }

    return { cols, rows, cellW, cellH, totalWidth, totalHeight, cells };
}

/**
 * Wraps inner SVG fragments in a standalone, export-ready SVG root.
 */
export function buildSvgWrapper(width, height, innerContent, options = {}) {
    const {
        paletteKey = 'eviews',
        defs = '',
        title = '',
        subtitle = '',
        footnote = ''
    } = options;
    const pal = getPalette(paletteKey);

    let headerSvg = '';
    if (title) {
        headerSvg += `<text x="${(width / 2).toFixed(1)}" y="22" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="14" font-weight="700" fill="${pal.textColor}">${escapeXml(title)}</text>`;
    }
    if (subtitle) {
        headerSvg += `<text x="${(width / 2).toFixed(1)}" y="38" text-anchor="middle" font-family="${FONT_FAMILY}" font-size="11" fill="${pal.mutedText}">${escapeXml(subtitle)}</text>`;
    }
    let footSvg = '';
    if (footnote) {
        footSvg += `<text x="14" y="${(height - 8).toFixed(1)}" text-anchor="start" font-family="${FONT_FAMILY}" font-size="9.5" fill="${pal.mutedText}">${escapeXml(footnote)}</text>`;
    }

    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" style="max-width:100%;height:auto;display:block;background:${pal.bg};font-family:${FONT_FAMILY};">` +
        (defs ? `<defs>${defs}</defs>` : '') +
        `<rect x="0" y="0" width="${width}" height="${height}" fill="${pal.bg}"/>` +
        headerSvg +
        innerContent +
        footSvg +
        `</svg>`;
}

/**
 * Renders an EViews/APA axes frame with optional gridlines, categorical or numeric X-axis,
 * Left Y-axis, and optional Right Y-axis (Dual Y-Axis).
 */
export function renderAxesFrame(cfg) {
    const {
        plotRect,          // { x, y, width, height }
        paletteKey = 'eviews',
        showGrid = true,
        xType = 'numeric', // 'numeric' | 'category'
        xScale = null,
        xTicks = [],       // numeric ticks OR array of { pos, label }
        xLabel = '',
        xRotate = false,
        yLeftScale = null,
        yLeftTicks = null, // { ticks, isLog }
        yLeftLabel = '',
        yLeftColor = null,
        yRightScale = null,
        yRightTicks = null,
        yRightLabel = '',
        yRightColor = null,
        panelTitle = ''
    } = cfg;

    const pal = getPalette(paletteKey);
    const { x, y, width, height } = plotRect;
    const x2 = x + width;
    const y2 = y + height;
    const parts = [];

    // Plot area background
    parts.push(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${width.toFixed(1)}" height="${height.toFixed(1)}" fill="${pal.plotBg}"/>`);

    // Optional panel mini-header (for Small Multiples)
    if (panelTitle) {
        parts.push(`<text x="${(x + width / 2).toFixed(1)}" y="${(y - 7).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="600" fill="${pal.textColor}">${escapeXml(truncateLabel(panelTitle, 38))}</text>`);
    }

    // Horizontal gridlines (Left Y)
    if (showGrid && yLeftScale && yLeftTicks && yLeftTicks.ticks) {
        for (const tv of yLeftTicks.ticks) {
            const py = yLeftScale(tv);
            if (!Number.isFinite(py) || py < y - 0.5 || py > y2 + 0.5) continue;
            parts.push(`<line x1="${x.toFixed(1)}" y1="${py.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${py.toFixed(1)}" stroke="${pal.gridColor}" stroke-width="1"/>`);
        }
    }

    // Vertical gridlines
    if (showGrid && xTicks && xTicks.length > 0) {
        for (const item of xTicks) {
            const px = xType === 'numeric' ? (xScale ? xScale(item) : NaN) : item.pos;
            if (!Number.isFinite(px) || px < x - 0.5 || px > x2 + 0.5) continue;
            parts.push(`<line x1="${px.toFixed(1)}" y1="${y.toFixed(1)}" x2="${px.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${pal.gridColor}" stroke-width="1" stroke-dasharray="2,3"/>`);
        }
    }

    // Box Frame (EViews/Minitab/Seaborn) or L-Frame (APA)
    if (pal.boxFrame) {
        parts.push(`<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${width.toFixed(1)}" height="${height.toFixed(1)}" fill="none" stroke="${pal.frameBorder}" stroke-width="1.1"/>`);
    } else {
        parts.push(`<line x1="${x.toFixed(1)}" y1="${y.toFixed(1)}" x2="${x.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${pal.axisColor}" stroke-width="1.2"/>`);
        parts.push(`<line x1="${x.toFixed(1)}" y1="${y2.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${pal.axisColor}" stroke-width="1.2"/>`);
        if (yRightScale) {
            parts.push(`<line x1="${x2.toFixed(1)}" y1="${y.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${yRightColor || pal.axisColor}" stroke-width="1.2"/>`);
        }
    }

    // Left Y-Axis ticks & labels
    if (yLeftScale && yLeftTicks && yLeftTicks.ticks) {
        const lCol = yLeftColor || pal.textColor;
        for (const tv of yLeftTicks.ticks) {
            const py = yLeftScale(tv);
            if (!Number.isFinite(py) || py < y - 0.5 || py > y2 + 0.5) continue;
            parts.push(`<line x1="${(x - 4).toFixed(1)}" y1="${py.toFixed(1)}" x2="${x.toFixed(1)}" y2="${py.toFixed(1)}" stroke="${pal.axisColor}" stroke-width="1"/>`);
            parts.push(`<text x="${(x - 7).toFixed(1)}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="${lCol}">${escapeXml(fmtAxisTick(tv, yLeftTicks.isLog))}</text>`);
        }
        if (yLeftLabel) {
            const lx = Math.max(13, x - 48);
            const ly = y + height / 2;
            parts.push(`<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" font-size="11" font-weight="600" fill="${lCol}" transform="rotate(-90 ${lx.toFixed(1)} ${ly.toFixed(1)})">${escapeXml(truncateLabel(yLeftLabel, 32))}</text>`);
        }
    }

    // Right Y-Axis ticks & labels (Dual Y-Axis)
    if (yRightScale && yRightTicks && yRightTicks.ticks) {
        const rCol = yRightColor || pal.textColor;
        for (const tv of yRightTicks.ticks) {
            const py = yRightScale(tv);
            if (!Number.isFinite(py) || py < y - 0.5 || py > y2 + 0.5) continue;
            parts.push(`<line x1="${x2.toFixed(1)}" y1="${py.toFixed(1)}" x2="${(x2 + 4).toFixed(1)}" y2="${py.toFixed(1)}" stroke="${rCol}" stroke-width="1"/>`);
            parts.push(`<text x="${(x2 + 7).toFixed(1)}" y="${(py + 3.5).toFixed(1)}" text-anchor="start" font-size="10" fill="${rCol}">${escapeXml(fmtAxisTick(tv, yRightTicks.isLog))}</text>`);
        }
        if (yRightLabel) {
            const rx = x2 + 48;
            const ry = y + height / 2;
            parts.push(`<text x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" text-anchor="middle" font-size="11" font-weight="600" fill="${rCol}" transform="rotate(90 ${rx.toFixed(1)} ${ry.toFixed(1)})">${escapeXml(truncateLabel(yRightLabel, 32))}</text>`);
        }
    }

    // X-Axis ticks & labels
    if (xTicks && xTicks.length > 0) {
        for (const item of xTicks) {
            const px = xType === 'numeric' ? (xScale ? xScale(item) : NaN) : item.pos;
            const lbl = xType === 'numeric' ? fmtAxisTick(item, xScale?.isLog) : truncateLabel(item.label, 16);
            if (!Number.isFinite(px) || px < x - 1 || px > x2 + 1) continue;
            parts.push(`<line x1="${px.toFixed(1)}" y1="${y2.toFixed(1)}" x2="${px.toFixed(1)}" y2="${(y2 + 4).toFixed(1)}" stroke="${pal.axisColor}" stroke-width="1"/>`);
            if (xRotate) {
                parts.push(`<text x="${(px + 2).toFixed(1)}" y="${(y2 + 12).toFixed(1)}" text-anchor="end" font-size="9.5" fill="${pal.textColor}" transform="rotate(-35 ${(px + 2).toFixed(1)} ${(y2 + 12).toFixed(1)})">${escapeXml(lbl)}</text>`);
            } else {
                parts.push(`<text x="${px.toFixed(1)}" y="${(y2 + 15).toFixed(1)}" text-anchor="middle" font-size="10" fill="${pal.textColor}">${escapeXml(lbl)}</text>`);
            }
        }
    }

    if (xLabel) {
        const xly = xRotate ? y2 + 44 : y2 + 32;
        parts.push(`<text x="${(x + width / 2).toFixed(1)}" y="${xly.toFixed(1)}" text-anchor="middle" font-size="11" font-weight="600" fill="${pal.textColor}">${escapeXml(truncateLabel(xLabel, 44))}</text>`);
    }

    return parts.join('');
}

/**
 * Renders distinct vector markers (circle, square, triangle, diamond, cross, inv-triangle).
 */
export function renderMarker(shape, cx, cy, r = 3.2, fill = '#1f4e79', stroke = '#ffffff', strokeWidth = 0.8, tooltip = '') {
    if (!Number.isFinite(cx) || !Number.isFinite(cy)) return '';
    const tip = tooltip ? `<title>${escapeXml(tooltip)}</title>` : '';
    const x = cx.toFixed(1);
    const y = cy.toFixed(1);

    switch (shape) {
        case 'square': {
            const s = (r * 1.8).toFixed(1);
            return `<rect x="${(cx - r * 0.9).toFixed(1)}" y="${(cy - r * 0.9).toFixed(1)}" width="${s}" height="${s}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeWidth}">${tip}</rect>`;
        }
        case 'triangle': {
            const p = `${x},${(cy - r * 1.15).toFixed(1)} ${(cx - r * 1.05).toFixed(1)},${(cy + r * 0.9).toFixed(1)} ${(cx + r * 1.05).toFixed(1)},${(cy + r * 0.9).toFixed(1)}`;
            return `<polygon points="${p}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeWidth}">${tip}</polygon>`;
        }
        case 'inv-triangle': {
            const p = `${x},${(cy + r * 1.15).toFixed(1)} ${(cx - r * 1.05).toFixed(1)},${(cy - r * 0.9).toFixed(1)} ${(cx + r * 1.05).toFixed(1)},${(cy - r * 0.9).toFixed(1)}`;
            return `<polygon points="${p}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeWidth}">${tip}</polygon>`;
        }
        case 'diamond': {
            const p = `${x},${(cy - r * 1.15).toFixed(1)} ${(cx + r * 1.15).toFixed(1)},${y} ${x},${(cy + r * 1.15).toFixed(1)} ${(cx - r * 1.15).toFixed(1)},${y}`;
            return `<polygon points="${p}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeWidth}">${tip}</polygon>`;
        }
        case 'cross': {
            const d = r * 0.95;
            return `<g stroke="${fill}" stroke-width="${Math.max(1.4, strokeWidth + 0.6)}"><line x1="${(cx - d).toFixed(1)}" y1="${(cy - d).toFixed(1)}" x2="${(cx + d).toFixed(1)}" y2="${(cy + d).toFixed(1)}"/><line x1="${(cx + d).toFixed(1)}" y1="${(cy - d).toFixed(1)}" x2="${(cx - d).toFixed(1)}" y2="${(cy + d).toFixed(1)}"/>${tip}</g>`;
        }
        case 'circle':
        default:
            return `<circle cx="${x}" cy="${y}" r="${r.toFixed(1)}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeWidth}">${tip}</circle>`;
    }
}

/**
 * Renders gap-aware SVG polyline path (breaks cleanly at null/NaN points).
 */
export function renderPolylinePath(points, options = {}) {
    const {
        stroke = '#1f4e79',
        strokeWidth = 1.8,
        dash = '',
        opacity = 1
    } = options;

    let d = '';
    let drawing = false;
    for (let i = 0; i < points.length; i++) {
        const pt = points[i];
        if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) {
            drawing = false;
            continue;
        }
        d += `${drawing ? 'L' : 'M'}${pt.x.toFixed(1)},${pt.y.toFixed(1)} `;
        drawing = true;
    }
    if (!d) return '';
    const dashAttr = dash ? ` stroke-dasharray="${dash}"` : '';
    const opAttr = opacity < 1 ? ` stroke-opacity="${opacity}"` : '';
    return `<path d="${d.trim()}" fill="none" stroke="${stroke}" stroke-width="${strokeWidth}" stroke-linejoin="round" stroke-linecap="round"${dashAttr}${opAttr}/>`;
}

/**
 * Renders gap-aware area polygon under a curve down to baselineY.
 */
export function renderAreaPath(points, baselineY, options = {}) {
    const { fill = '#1f4e79', opacity = 0.22 } = options;
    const segments = [];
    let current = [];
    for (const pt of points) {
        if (pt && Number.isFinite(pt.x) && Number.isFinite(pt.y)) {
            current.push(pt);
        } else if (current.length >= 2) {
            segments.push(current);
            current = [];
        } else {
            current = [];
        }
    }
    if (current.length >= 2) segments.push(current);

    return segments.map((seg) => {
        const top = seg.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
        const close = `L${seg[seg.length - 1].x.toFixed(1)},${baselineY.toFixed(1)} L${seg[0].x.toFixed(1)},${baselineY.toFixed(1)} Z`;
        return `<path d="${top} ${close}" fill="${fill}" fill-opacity="${opacity}" stroke="none"/>`;
    }).join('');
}

/**
 * Renders shaded envelope band between upper and lower point arrays (CI/PI bands, Area Band).
 */
export function renderBandPath(upperPts, lowerPts, options = {}) {
    const { fill = '#1f4e79', opacity = 0.16, stroke = 'none', strokeDash = '' } = options;
    const valid = [];
    const len = Math.min(upperPts.length, lowerPts.length);
    for (let i = 0; i < len; i++) {
        const u = upperPts[i];
        const l = lowerPts[i];
        if (u && l && Number.isFinite(u.x) && Number.isFinite(u.y) && Number.isFinite(l.x) && Number.isFinite(l.y)) {
            valid.push({ u, l });
        }
    }
    if (valid.length < 2) return '';

    const forward = valid.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.u.x.toFixed(1)},${p.u.y.toFixed(1)}`).join(' ');
    const backward = valid.slice().reverse().map((p) => `L${p.l.x.toFixed(1)},${p.l.y.toFixed(1)}`).join(' ');
    let svg = `<path d="${forward} ${backward} Z" fill="${fill}" fill-opacity="${opacity}" stroke="none"/>`;
    if (stroke && stroke !== 'none') {
        svg += renderPolylinePath(valid.map((v) => v.u), { stroke, strokeWidth: 1, dash: strokeDash, opacity: 0.75 });
        svg += renderPolylinePath(valid.map((v) => v.l), { stroke, strokeWidth: 1, dash: strokeDash, opacity: 0.75 });
    }
    return svg;
}

/**
 * Renders horizontal or vertical reference lines (Zero, Mean, Median, ±SD, Custom).
 */
export function renderReferenceLines(refLines, xScale, yScale, plotRect) {
    if (!refLines || refLines.length === 0) return '';
    const { x, y, width, height } = plotRect;
    const x2 = x + width;
    const y2 = y + height;
    const out = [];

    for (const ref of refLines) {
        const color = ref.color || '#64748b';
        const dash = ref.dash !== undefined ? ref.dash : '4,3';
        const dashAttr = dash ? ` stroke-dasharray="${dash}"` : '';

        if (ref.orientation === 'vertical' && xScale) {
            const px = xScale(ref.value);
            if (!Number.isFinite(px) || px < x || px > x2) continue;
            out.push(`<line x1="${px.toFixed(1)}" y1="${y.toFixed(1)}" x2="${px.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${color}" stroke-width="${ref.strokeWidth || 1.1}"${dashAttr}/>`);
            if (ref.label) {
                out.push(`<text x="${(px + 4).toFixed(1)}" y="${(y + 12).toFixed(1)}" font-size="9.5" font-weight="600" fill="${color}">${escapeXml(ref.label)}</text>`);
            }
        } else if (yScale) {
            const py = yScale(ref.value);
            if (!Number.isFinite(py) || py < y || py > y2) continue;
            out.push(`<line x1="${x.toFixed(1)}" y1="${py.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${py.toFixed(1)}" stroke="${color}" stroke-width="${ref.strokeWidth || 1.1}"${dashAttr}/>`);
            if (ref.label) {
                out.push(`<text x="${(x2 - 4).toFixed(1)}" y="${(py - 3).toFixed(1)}" text-anchor="end" font-size="9.5" font-weight="600" fill="${color}">${escapeXml(ref.label)}</text>`);
            }
        }
    }
    return out.join('');
}

/**
 * Renders EViews-style vertical shaded regions (recessions / events / policy periods).
 */
export function renderShadedRegions(regions, plotRect) {
    if (!regions || regions.length === 0) return '';
    const { x, y, width, height } = plotRect;
    const x2 = x + width;
    const out = [];

    for (const reg of regions) {
        const sx = Math.max(x, Math.min(x2, reg.x1));
        const ex = Math.max(x, Math.min(x2, reg.x2));
        const w = Math.abs(ex - sx);
        if (w < 1) continue;
        const left = Math.min(sx, ex);
        const fill = reg.fill || '#94a3b8';
        const op = reg.opacity !== undefined ? reg.opacity : 0.18;
        out.push(`<rect x="${left.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${height.toFixed(1)}" fill="${fill}" fill-opacity="${op}"/>`);
        if (reg.label) {
            out.push(`<text x="${(left + w / 2).toFixed(1)}" y="${(y + 13).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#475569">${escapeXml(truncateLabel(reg.label, 20))}</text>`);
        }
    }
    return out.join('');
}

/**
 * Renders a compact translucent annotation box (Equation, R², N, stats).
 */
export function renderAnnotationBox(lines, x, y, options = {}) {
    if (!lines || lines.length === 0) return '';
    const { anchor = 'start', paletteKey = 'eviews' } = options;
    const pal = getPalette(paletteKey);
    const maxChars = Math.max(...lines.map((l) => String(l).length));
    const boxW = Math.max(96, Math.min(280, maxChars * 6.2 + 16));
    const lineH = 14;
    const boxH = lines.length * lineH + 10;
    const bx = anchor === 'end' ? x - boxW : x;

    const textSvg = lines.map((line, i) =>
        `<text x="${(bx + 8).toFixed(1)}" y="${(y + 15 + i * lineH).toFixed(1)}" font-size="10" fill="${pal.textColor}">${escapeXml(line)}</text>`
    ).join('');

    return `<g>` +
        `<rect x="${bx.toFixed(1)}" y="${y.toFixed(1)}" width="${boxW.toFixed(1)}" height="${boxH.toFixed(1)}" rx="3" fill="#ffffff" fill-opacity="0.9" stroke="${pal.gridColor}" stroke-width="1"/>` +
        textSvg +
        `</g>`;
}

/**
 * Renders flexible multi-item legends ('top', 'bottom', 'right', 'inside-tr', 'inside-tl', 'none').
 */
export function renderLegend(items, position, layout, paletteKey = 'eviews') {
    if (!items || items.length === 0 || position === 'none') return '';
    const pal = getPalette(paletteKey);

    const drawGlyph = (item, gx, gy) => {
        if (item.glyph === 'box' || item.glyph === 'bar') {
            return `<rect x="${gx.toFixed(1)}" y="${(gy - 5).toFixed(1)}" width="12" height="10" rx="1.5" fill="${item.color}" fill-opacity="${item.opacity ?? 0.8}" stroke="${item.stroke || item.color}" stroke-width="1"/>`;
        }
        if (item.glyph === 'dot') {
            return renderMarker(item.marker || 'circle', gx + 6, gy, 3.6, item.color, '#ffffff', 0.6);
        }
        const dashAttr = item.dash ? ` stroke-dasharray="${item.dash}"` : '';
        let g = `<line x1="${gx.toFixed(1)}" y1="${gy.toFixed(1)}" x2="${(gx + 16).toFixed(1)}" y2="${gy.toFixed(1)}" stroke="${item.color}" stroke-width="2"${dashAttr}/>`;
        if (item.marker) {
            g += renderMarker(item.marker, gx + 8, gy, 2.8, item.color, '#ffffff', 0.6);
        }
        return g;
    };

    if (position === 'right' || position === 'inside-tr' || position === 'inside-tl') {
        const maxChars = Math.max(...items.map((it) => String(it.label).length));
        const boxW = Math.min(180, Math.max(88, maxChars * 6.0 + 34));
        const rowH = 16;
        const boxH = items.length * rowH + 10;
        let bx = layout.x;
        let by = layout.y;
        if (position === 'inside-tr') {
            bx = layout.plotRect.x + layout.plotRect.width - boxW - 8;
            by = layout.plotRect.y + 8;
        } else if (position === 'inside-tl') {
            bx = layout.plotRect.x + 8;
            by = layout.plotRect.y + 8;
        }

        const rows = items.map((it, idx) => {
            const ry = by + 13 + idx * rowH;
            return drawGlyph(it, bx + 8, ry) +
                `<text x="${(bx + 29).toFixed(1)}" y="${(ry + 3.5).toFixed(1)}" font-size="10" fill="${pal.textColor}">${escapeXml(truncateLabel(it.label, 22))}</text>`;
        }).join('');

        return `<g><rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${boxW.toFixed(1)}" height="${boxH.toFixed(1)}" rx="3" fill="#ffffff" fill-opacity="0.92" stroke="${pal.gridColor}" stroke-width="1"/>${rows}</g>`;
    }

    // Horizontal wrap legend ('top' or 'bottom')
    const availW = layout.width - 28;
    let curX = 14;
    let curY = layout.y;
    const rowsData = [[]];

    for (const item of items) {
        const label = truncateLabel(item.label, 24);
        const itemW = label.length * 6.0 + 34;
        if (curX + itemW > availW && rowsData[rowsData.length - 1].length > 0) {
            rowsData.push([]);
            curX = 14;
        }
        rowsData[rowsData.length - 1].push({ item, label, width: itemW });
        curX += itemW;
    }

    const parts = [];
    rowsData.forEach((row, rIdx) => {
        const rowW = row.reduce((s, r) => s + r.width, 0);
        let xCursor = Math.max(14, (layout.width - rowW) / 2);
        const ry = curY + rIdx * 16;
        for (const entry of row) {
            parts.push(drawGlyph(entry.item, xCursor, ry));
            parts.push(`<text x="${(xCursor + 20).toFixed(1)}" y="${(ry + 3.5).toFixed(1)}" font-size="10" fill="${pal.textColor}">${escapeXml(entry.label)}</text>`);
            xCursor += entry.width;
        }
    });

    return `<g>${parts.join('')}</g>`;
}
