/**
 * js/modules/descriptives/vizTrendPanel.js
 * EViews-Style Hierarchical 2-Level Custom Panel for Trend & Data Visualization (v1.1)
 * Fully aligned with ConfigPanelUI (configPanel.js):
 *   - Reads/mutates config.custom ({ slots, options, custom })
 *   - Dual-Box Variable Selection: Available Numeric Variables + Selected Series to Analyze
 *     with order controls (↑/↓), quick remove (×), inline Dual Y-Axis [L|R] toggle,
 *     and live Active Analysis Mapping summary card
 *   - Explicit transformScope ('y-only' default | 'xy')
 *   - High-specificity CSS guards against global .config-panel select/button rules
 */

import { CHART_PALETTES } from '../../core/charts/chartCore.js';

export const GRAPH_FAMILIES = [
    {
        id: 'time-trend',
        label: 'Time & Trend (EViews)',
        subTypes: [
            { id: 'line-symbol', label: 'Line & Symbol' },
            { id: 'line', label: 'Line Only' },
            { id: 'area', label: 'Area' },
            { id: 'area-band', label: 'Area Band (Min–Max Envelope)' },
            { id: 'bar', label: 'Bar / Column' },
            { id: 'spike', label: 'Spike' },
            { id: 'mixed', label: 'Mixed (Bar + Line)' },
            { id: 'seasonal-subseries', label: 'Seasonal Subseries / Cycle' },
            { id: 'panel-spaghetti', label: 'Panel Spaghetti + Mean' }
        ]
    },
    {
        id: 'distribution',
        label: 'Distribution & Uncertainty',
        subTypes: [
            { id: 'histogram', label: 'Histogram & Polygon' },
            { id: 'kde', label: 'Kernel Density (KDE)' },
            { id: 'boxplot', label: 'Boxplot (Tukey / Notched)' },
            { id: 'violin', label: 'Violin Plot' },
            { id: 'raincloud', label: 'Raincloud Plot (JASP)' },
            { id: 'strip', label: 'Dot / Strip Plot' },
            { id: 'ecdf', label: 'Empirical CDF (ECDF)' },
            { id: 'qq-pp', label: 'Normal Q-Q & P-P Plot' },
            { id: 'interval-error', label: 'Interval / Error Bar Plot' }
        ]
    },
    {
        id: 'xy-rel',
        label: 'XY & Relationships',
        subTypes: [
            { id: 'xy-scatter', label: 'XY Scatter' },
            { id: 'xy-connected', label: 'XY Connected Path' },
            { id: 'bubble', label: 'Bubble Chart' },
            { id: 'joint-marginal', label: 'Joint / Marginal Plot' },
            { id: 'splom', label: 'Scatterplot Matrix (SPLOM)' }
        ]
    },
    {
        id: 'multi-structure',
        label: 'Multi-Series & Structure',
        subTypes: [
            { id: 'clustered-bar', label: 'Clustered Bar' },
            { id: 'stacked-bar', label: 'Stacked Bar' },
            { id: 'stacked-bar-100', label: '100% Stacked Bar' },
            { id: 'stacked-area', label: 'Stacked Area' },
            { id: 'corr-heatmap', label: 'Correlation Heatmap' },
            { id: 'parallel-profile', label: 'Parallel Coordinates / Profile' }
        ]
    }
];

const STYLE_ID = 'sat-viz-trend-panel-style-v4';

function injectPanelStyles() {
    if (typeof document === 'undefined' || document.getElementById(STYLE_ID)) return;
    [
        'sat-viz-trend-panel-style',
        'sat-viz-trend-panel-style-v2',
        'sat-viz-trend-panel-style-v3'
    ].forEach((id) => {
        const old = document.getElementById(id);
        if (old) old.remove();
    });

    const style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = `
        .vtp-root { display:flex; flex-direction:column; gap:10px; font-size:12px; color:#0f172a; }
        .vtp-card { border:1px solid #cbd5e1; border-radius:6px; background:#ffffff; overflow:hidden; }
        .vtp-card > summary {
            list-style:none; cursor:pointer; padding:7px 10px; font-weight:600; font-size:11.5px;
            background:#f8fafc; border-bottom:1px solid #e2e8f0; color:#1e293b;
            display:flex; align-items:center; justify-content:space-between; user-select:none;
        }
        .vtp-card > summary::-webkit-details-marker { display:none; }
        .vtp-card > summary::after { content:'▾'; font-size:11px; color:#64748b; }
        .vtp-card:not([open]) > summary { border-bottom:none; }
        .vtp-card:not([open]) > summary::after { content:'▸'; }
        .vtp-body { padding:9px 10px; display:flex; flex-direction:column; gap:8px; }
        .vtp-field { display:flex; flex-direction:column; gap:3px; min-width:0; }
        .vtp-label { font-size:11px; font-weight:600; color:#334155; display:flex; justify-content:space-between; align-items:center; gap:6px; }
        .vtp-row { display:grid; grid-template-columns:1fr 1fr; gap:7px; align-items:end; }
        .vtp-row-3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:6px; align-items:end; }

        /* High-specificity guards against global .config-panel select/input height overrides */
        #config-panel .vtp-root select.vtp-select,
        .vtp-root select.vtp-select {
            display:block !important;
            width:100% !important;
            max-width:100% !important;
            height:30px !important;
            min-height:30px !important;
            max-height:30px !important;
            padding:4px 8px !important;
            margin:0 !important;
            line-height:1.3 !important;
            box-sizing:border-box !important;
            border:1px solid #cbd5e1 !important;
            border-radius:4px !important;
            font-size:11.5px !important;
            background-color:#ffffff !important;
            color:#0f172a !important;
            overflow:hidden !important;
            text-overflow:ellipsis !important;
            white-space:nowrap !important;
        }
        #config-panel .vtp-root input.vtp-input,
        .vtp-root input.vtp-input {
            display:block !important;
            width:100% !important;
            max-width:100% !important;
            height:28px !important;
            min-height:28px !important;
            padding:4px 8px !important;
            margin:0 !important;
            box-sizing:border-box !important;
            border:1px solid #cbd5e1 !important;
            border-radius:4px !important;
            font-size:11.5px !important;
            background-color:#ffffff !important;
            color:#0f172a !important;
        }
        #config-panel .vtp-root select.vtp-select:focus,
        #config-panel .vtp-root input.vtp-input:focus {
            outline:none !important;
            border-color:#2563eb !important;
            box-shadow:0 0 0 2px rgba(37,99,235,0.12) !important;
        }

        /* Available Variable Pool */
        .vtp-varbox {
            max-height:132px; overflow-y:auto; border:1px solid #cbd5e1; border-radius:4px;
            background:#ffffff; padding:3px; display:flex; flex-direction:column; gap:2px;
        }
        .vtp-varitem {
            display:flex; align-items:center; gap:6px; padding:3px 5px; border-radius:3px;
            cursor:pointer; user-select:none; min-width:0;
        }
        .vtp-varitem:hover { background:#f1f5f9; }
        .vtp-varitem.is-checked { background:#eff6ff; }
        .vtp-varitem input[type="checkbox"] { margin:0; flex-shrink:0; width:auto !important; height:auto !important; }
        .vtp-varname { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:11.5px; }

        /* Selected Series to Analyze Box */
        .vtp-selected-box {
            min-height:42px; max-height:132px; overflow-y:auto;
            border:1px solid #93c5fd; border-radius:4px; background:#f8fbff;
            padding:4px; display:flex; flex-direction:column; gap:3px;
        }
        .vtp-selected-empty {
            font-size:11px; color:#64748b; text-align:center; padding:8px 6px; font-style:italic;
        }
        .vtp-sel-row {
            display:flex; align-items:center; gap:5px; padding:3px 5px;
            background:#ffffff; border:1px solid #dbeafe; border-radius:4px; min-width:0;
        }
        .vtp-sel-idx {
            font-size:10px; font-weight:700; color:#1d4ed8; background:#dbeafe;
            border-radius:3px; padding:1px 4px; flex-shrink:0; min-width:18px; text-align:center;
        }
        .vtp-sel-name {
            flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
            font-size:11.5px; font-weight:600; color:#0f172a;
        }
        .vtp-sel-actions { display:flex; align-items:center; gap:2px; flex-shrink:0; }
        .vtp-icon-btn {
            width:20px !important; height:20px !important; min-width:20px !important; padding:0 !important;
            display:inline-flex; align-items:center; justify-content:center;
            border:1px solid #cbd5e1; border-radius:3px; background:#f8fafc; color:#334155;
            font-size:10px; font-weight:700; cursor:pointer; line-height:1;
        }
        .vtp-icon-btn:hover:not(:disabled) { background:#e2e8f0; color:#0f172a; }
        .vtp-icon-btn:disabled { opacity:0.35; cursor:not-allowed; }
        .vtp-icon-btn.danger:hover { background:#fee2e2; border-color:#fca5a5; color:#b91c1c; }
        .vtp-axis-btn {
            height:20px !important; padding:0 5px !important; width:auto !important;
            display:inline-flex; align-items:center; justify-content:center;
            border:1px solid #93c5fd; border-radius:3px; background:#eff6ff; color:#1d4ed8;
            font-size:9.5px; font-weight:700; cursor:pointer; line-height:1;
        }
        .vtp-axis-btn.right {
            border-color:#fca5a5; background:#fef2f2; color:#b91c1c;
        }

        /* Active Analysis Mapping Summary Box */
        .vtp-summary-box {
            border:1px solid #cbd5e1; border-left:3px solid #1d4ed8; border-radius:4px;
            background:#f8fafc; padding:6px 8px; display:flex; flex-direction:column; gap:3px;
        }
        .vtp-summary-title {
            font-size:10.5px; font-weight:700; color:#1e3a8a; text-transform:uppercase; letter-spacing:0.3px;
        }
        .vtp-summary-grid {
            display:grid; grid-template-columns:auto 1fr; gap:2px 8px; font-size:11px; line-height:1.35;
        }
        .vtp-summary-k { color:#64748b; font-weight:600; white-space:nowrap; }
        .vtp-summary-v { color:#0f172a; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }

        .vtp-badge {
            font-size:9.5px; font-weight:700; padding:1px 5px; border-radius:3px;
            border:1px solid transparent; flex-shrink:0; line-height:1.25;
        }
        .vtp-badge-scale { background:#dbeafe; color:#1d4ed8; border-color:#93c5fd; }
        .vtp-badge-ord { background:#ede9fe; color:#6d28d9; border-color:#c4b5fd; }
        .vtp-badge-nom { background:#dcfce7; color:#15803d; border-color:#86efac; }
        .vtp-badge-mult { background:#fef3c7; color:#b45309; border-color:#fcd34d; }
        .vtp-btn-mini {
            background:#f1f5f9; border:1px solid #cbd5e1; border-radius:3px; color:#334155;
            font-size:10px; font-weight:600; padding:2px 6px; cursor:pointer; width:auto !important;
        }
        .vtp-btn-mini:hover { background:#e2e8f0; }
        .vtp-check { display:flex; align-items:center; gap:6px; font-size:11.5px; color:#1e293b; cursor:pointer; }
        .vtp-check input { margin:0; width:auto !important; height:auto !important; }
        .vtp-check-grid { display:grid; grid-template-columns:1fr 1fr; gap:5px 8px; }
        .vtp-pill-row { display:flex; flex-wrap:wrap; gap:4px; }
        .vtp-pill {
            padding:3px 7px; border-radius:4px; border:1px solid #cbd5e1; background:#f8fafc;
            font-size:10.5px; font-weight:600; color:#334155; cursor:pointer; width:auto !important;
        }
        .vtp-pill.active { background:#1d4ed8; border-color:#1d4ed8; color:#ffffff; }
        .vtp-hint { font-size:10.5px; color:#64748b; line-height:1.35; }
        .vtp-subbox {
            background:#f8fafc; border:1px solid #e2e8f0; border-radius:4px;
            padding:7px 8px; display:flex; flex-direction:column; gap:6px;
        }
    `;
    document.head.appendChild(style);
}

export function getDefaultCustomConfig() {
    return {
        // Variable roles
        yVars: [],
        xVar: '',
        groupVar: '',
        facetVar: '',
        sizeVar: '',
        rightAxisVars: [],

        // EViews 2-Level Graph Selector
        graphFamily: 'time-trend',
        subType: 'line-symbol',
        multiSeriesMode: 'single',
        sharedYScale: false,

        // Series Transformation (Non-destructive)
        transform: 'level',
        transformScope: 'y-only',  // 'y-only' (default) | 'xy'
        seasonalPeriod: 4,
        sortByX: true,
        aggMethod: 'mean',

        // Trend & Parametric Fit
        trendFit: 'none',
        showCiBand: false,
        showPiBand: false,
        showEquation: true,
        fitByGroup: false,

        // Non-Parametric Smoothers & Filters
        smoother: 'none',
        maWindow: 5,
        loessSpan: 0.5,
        loessDegree: 1,
        hpLambda: 1600,
        hpLayout: 'overlay',

        // Distribution, XY & Structure Overlays
        histYMode: 'frequency',
        binRule: 'fd',
        customBins: 12,
        overlayNormal: true,
        overlayKde: false,
        overlayPolygon: false,
        kdeKernel: 'gaussian',
        kdeBwMult: 1.0,
        quantileMethod: 'r6',
        notchedBox: false,
        showMeanMarker: true,
        showJitter: false,
        errorBarType: 'ci95',
        connectMeans: false,
        showEllipse: false,
        ellipseLevel: 0.95,
        showRug: false,
        labelOutliers: false,
        corrMethod: 'pearson',
        parallelScale: 'minmax',

        // Axes, Reference Lines & Shaded Event Band
        yIncludeZero: false,
        yLogScale: false,
        yRightLogScale: false,
        xLogScale: false,
        yMin: '',
        yMax: '',
        refZero: false,
        refMean: false,
        refMedian: false,
        refSd1: false,
        refSd2: false,
        refCustomY: '',
        shadeStart: '',
        shadeEnd: '',
        shadeLabel: '',

        // Appearance & Output
        palette: 'eviews',
        legendPos: 'bottom',
        showGrid: true,
        aspectPreset: 'standard',
        showSummaryTable: true,

        // Internal UI state
        _searchVar: ''
    };
}

function resolveCustomState(rootConfig) {
    if (!rootConfig || typeof rootConfig !== 'object') {
        return getDefaultCustomConfig();
    }
    if ('slots' in rootConfig || 'options' in rootConfig || 'custom' in rootConfig) {
        if (!rootConfig.custom || typeof rootConfig.custom !== 'object') {
            rootConfig.custom = getDefaultCustomConfig();
        }
        ensureConfigDefaults(rootConfig.custom);
        return rootConfig.custom;
    }
    ensureConfigDefaults(rootConfig);
    return rootConfig;
}

function ensureConfigDefaults(cfg) {
    const defs = getDefaultCustomConfig();
    for (const [k, v] of Object.entries(defs)) {
        if (cfg[k] === undefined) {
            cfg[k] = Array.isArray(v) ? [...v] : v;
        }
    }
    if (!Array.isArray(cfg.yVars)) cfg.yVars = [];
    if (!Array.isArray(cfg.rightAxisVars)) cfg.rightAxisVars = [];
}

function getVarBadgeInfo(v) {
    const type = String(v?.type || '').toLowerCase();
    const measure = String(v?.measure || '').toLowerCase();
    if (measure === 'ordinal' || measure === 'ord') return { text: 'Ord', cls: 'vtp-badge-ord' };
    if (measure === 'nominal' || measure === 'nom' || type === 'string' || type === 'text') return { text: 'Nom', cls: 'vtp-badge-nom' };
    if (measure === 'multiple' || measure === 'mult') return { text: 'Mult', cls: 'vtp-badge-mult' };
    return { text: 'Scale', cls: 'vtp-badge-scale' };
}

function isNumericVar(v) {
    const t = String(v?.type || '').toLowerCase();
    if (t === 'string' || t === 'text' || t === 'char' || t === 'boolean') return false;
    if (t === 'numeric' || t === 'number' || t === 'float' || t === 'integer') return true;
    const m = String(v?.measure || '').toLowerCase();
    return m !== 'nominal';
}

function createEl(tag, attrs = {}, children = []) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k === 'className') el.className = v;
        else if (k === 'textContent') el.textContent = v;
        else if (k === 'checked') el.checked = Boolean(v);
        else if (k === 'disabled') el.disabled = Boolean(v);
        else if (k === 'value') el.value = v;
        else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
        else el.setAttribute(k, String(v));
    }
    for (const ch of children) {
        if (ch === null || ch === undefined) continue;
        if (typeof ch === 'string') el.appendChild(document.createTextNode(ch));
        else el.appendChild(ch);
    }
    return el;
}

function buildSelect(options, currentVal, onChangeFn) {
    const sel = createEl('select', { className: 'vtp-select' });
    for (const opt of options) {
        const o = createEl('option', { value: opt.value, textContent: opt.label });
        if (String(opt.value) === String(currentVal)) o.selected = true;
        sel.appendChild(o);
    }
    sel.addEventListener('change', (e) => onChangeFn(e.target.value));
    return sel;
}

function buildCheckbox(label, checked, onChangeFn) {
    const cb = createEl('input', { type: 'checkbox', checked });
    cb.addEventListener('change', (e) => onChangeFn(e.target.checked));
    return createEl('label', { className: 'vtp-check' }, [cb, createEl('span', { textContent: label })]);
}

function buildCard(title, openByDefault, bodyNodes) {
    const det = createEl('details', { className: 'vtp-card' });
    if (openByDefault) det.open = true;
    det.appendChild(createEl('summary', { textContent: title }));
    det.appendChild(createEl('div', { className: 'vtp-body' }, bodyNodes));
    return det;
}

/**
 * Main SAT Custom Panel Renderer matching ConfigPanelUI:
 *   mod.renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast })
 */
export function renderCustomPanel(container, ctx = {}) {
    injectPanelStyles();

    const variables = Array.isArray(ctx.variables)
        ? ctx.variables
        : (Array.isArray(ctx.dataContext?.variables) ? ctx.dataContext.variables : []);
    const varMetaMap = new Map(variables.map((v) => [v.name, v]));
    const cfg = resolveCustomState(ctx.config);
    const clearErrors = typeof ctx.clearErrors === 'function' ? ctx.clearErrors : (() => {});

    const draw = () => {
        const scrollParent = container.closest('.cfg-scroll') || container.parentElement;
        const prevScrollTop = scrollParent ? scrollParent.scrollTop : 0;

        const numericVars = variables.filter(isNumericVar);
        const allVarOptions = [
            { value: '', label: '— None (Auto) —' },
            ...variables.map((v) => ({ value: v.name, label: `${v.name} [${getVarBadgeInfo(v).text}]` }))
        ];
        const numVarOptions = [
            { value: '', label: '— None —' },
            ...numericVars.map((v) => ({ value: v.name, label: v.name }))
        ];

        const notify = (needsRedraw = false) => {
            clearErrors();
            if (needsRedraw) draw();
        };

        const activeFamilyObj = GRAPH_FAMILIES.find((f) => f.id === cfg.graphFamily) || GRAPH_FAMILIES[0];
        if (!activeFamilyObj.subTypes.some((st) => st.id === cfg.subType)) {
            cfg.subType = activeFamilyObj.subTypes[0].id;
        }
        const activeSubObj = activeFamilyObj.subTypes.find((st) => st.id === cfg.subType) || activeFamilyObj.subTypes[0];

        const fam = cfg.graphFamily;
        const sub = cfg.subType;
        const canDualY = fam === 'time-trend'
            && cfg.multiSeriesMode === 'single'
            && cfg.yVars.length > 1
            && !['area-band', 'seasonal-subseries', 'panel-spaghetti'].includes(sub);

        const root = createEl('div', { className: 'vtp-root' });

        // =====================================================================
        // SECTION 1: VARIABLE ROLES & SELECTED VARIABLES BOX
        // =====================================================================
        const searchInput = createEl('input', {
            type: 'text',
            className: 'vtp-input',
            placeholder: 'Filter available numeric variables...',
            value: cfg._searchVar || ''
        });

        const varListBox = createEl('div', { className: 'vtp-varbox' });

        const renderVarCheckboxes = () => {
            varListBox.innerHTML = '';
            const q = (cfg._searchVar || '').trim().toLowerCase();
            const filtered = numericVars.filter((v) => !q || v.name.toLowerCase().includes(q));
            if (filtered.length === 0) {
                varListBox.appendChild(createEl('div', {
                    className: 'vtp-hint',
                    textContent: variables.length === 0 ? 'No variables loaded in dataset.' : 'No matching numeric variables.'
                }));
                return;
            }
            for (const v of filtered) {
                const checked = cfg.yVars.includes(v.name);
                const badge = getVarBadgeInfo(v);
                const cb = createEl('input', { type: 'checkbox', checked });
                cb.addEventListener('change', (e) => {
                    if (e.target.checked) {
                        if (!cfg.yVars.includes(v.name)) cfg.yVars.push(v.name);
                    } else {
                        cfg.yVars = cfg.yVars.filter((n) => n !== v.name);
                        cfg.rightAxisVars = cfg.rightAxisVars.filter((n) => n !== v.name);
                    }
                    notify(true);
                });
                varListBox.appendChild(createEl('label', {
                    className: `vtp-varitem ${checked ? 'is-checked' : ''}`,
                    title: v.name
                }, [
                    cb,
                    createEl('span', { className: 'vtp-varname', textContent: v.name }),
                    createEl('span', { className: `vtp-badge ${badge.cls}`, textContent: badge.text })
                ]));
            }
        };
        renderVarCheckboxes();
        searchInput.addEventListener('input', (e) => {
            cfg._searchVar = e.target.value;
            renderVarCheckboxes();
        });

        // Dedicated Selected Variables to Analyze Box
        const selectedBox = createEl('div', { className: 'vtp-selected-box' });
        if (cfg.yVars.length === 0) {
            selectedBox.appendChild(createEl('div', {
                className: 'vtp-selected-empty',
                textContent: 'No variables selected yet. Check variables above to add them here.'
            }));
        } else {
            cfg.yVars.forEach((vName, idx) => {
                const meta = varMetaMap.get(vName);
                const badge = getVarBadgeInfo(meta);
                const isRight = cfg.rightAxisVars.includes(vName);

                const actions = [];
                if (canDualY) {
                    actions.push(createEl('button', {
                        type: 'button',
                        className: `vtp-axis-btn ${isRight ? 'right' : ''}`,
                        title: isRight ? 'Assigned to Right Y-Axis (click to move Left)' : 'Assigned to Left Y-Axis (click to move Right)',
                        textContent: isRight ? 'R-Y' : 'L-Y',
                        onClick: () => {
                            if (isRight) {
                                cfg.rightAxisVars = cfg.rightAxisVars.filter((n) => n !== vName);
                            } else {
                                cfg.rightAxisVars.push(vName);
                            }
                            notify(true);
                        }
                    }));
                }

                actions.push(createEl('button', {
                    type: 'button',
                    className: 'vtp-icon-btn',
                    title: 'Move up',
                    disabled: idx === 0,
                    textContent: '↑',
                    onClick: () => {
                        if (idx > 0) {
                            const tmp = cfg.yVars[idx - 1];
                            cfg.yVars[idx - 1] = cfg.yVars[idx];
                            cfg.yVars[idx] = tmp;
                            notify(true);
                        }
                    }
                }));

                actions.push(createEl('button', {
                    type: 'button',
                    className: 'vtp-icon-btn',
                    title: 'Move down',
                    disabled: idx === cfg.yVars.length - 1,
                    textContent: '↓',
                    onClick: () => {
                        if (idx < cfg.yVars.length - 1) {
                            const tmp = cfg.yVars[idx + 1];
                            cfg.yVars[idx + 1] = cfg.yVars[idx];
                            cfg.yVars[idx] = tmp;
                            notify(true);
                        }
                    }
                }));

                actions.push(createEl('button', {
                    type: 'button',
                    className: 'vtp-icon-btn danger',
                    title: `Remove ${vName}`,
                    textContent: '×',
                    onClick: () => {
                        cfg.yVars = cfg.yVars.filter((n) => n !== vName);
                        cfg.rightAxisVars = cfg.rightAxisVars.filter((n) => n !== vName);
                        notify(true);
                    }
                }));

                selectedBox.appendChild(createEl('div', { className: 'vtp-sel-row', title: vName }, [
                    createEl('span', { className: 'vtp-sel-idx', textContent: `#${idx + 1}` }),
                    createEl('span', { className: 'vtp-sel-name', textContent: vName }),
                    createEl('span', { className: `vtp-badge ${badge.cls}`, textContent: badge.text }),
                    createEl('div', { className: 'vtp-sel-actions' }, actions)
                ]));
            });
        }

        const clearBtn = createEl('button', {
            type: 'button',
            className: 'vtp-btn-mini',
            textContent: 'Clear All',
            onClick: () => {
                cfg.yVars = [];
                cfg.rightAxisVars = [];
                notify(true);
            }
        });

        const varSectionNodes = [
            createEl('div', { className: 'vtp-field' }, [
                createEl('div', { className: 'vtp-label' }, [
                    createEl('span', { textContent: 'Available Numeric Variables' }),
                    createEl('span', { className: 'vtp-hint', textContent: `${numericVars.length} available` })
                ]),
                searchInput,
                varListBox
            ]),
            createEl('div', { className: 'vtp-field' }, [
                createEl('div', { className: 'vtp-label' }, [
                    createEl('span', { textContent: `Selected Series to Analyze (${cfg.yVars.length})` }),
                    clearBtn
                ]),
                selectedBox,
                canDualY
                    ? createEl('span', { className: 'vtp-hint', textContent: 'Tip: Click [L-Y / R-Y] to assign Dual Y-Axis, or ↑/↓ to reorder.' })
                    : null
            ])
        ];

        const xAxisLabelMap = {
            'time-trend': sub === 'panel-spaghetti' ? 'Time Axis Variable (Required for Panel)' : 'Time / X Index Variable (Optional)',
            'distribution': 'Observation Label Variable (Optional)',
            'xy-rel': sub === 'splom' ? 'Additional Variable (Optional)' : 'X-Axis Variable (Numeric)',
            'multi-structure': sub === 'corr-heatmap' || sub === 'parallel-profile' ? 'Not Used' : 'Category / Time Axis Variable'
        };
        if (fam !== 'multi-structure' || (sub !== 'corr-heatmap' && sub !== 'parallel-profile')) {
            const xOpts = (fam === 'xy-rel' && sub !== 'splom') ? numVarOptions : allVarOptions;
            varSectionNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: xAxisLabelMap[fam] }),
                buildSelect(xOpts, cfg.xVar, (val) => { cfg.xVar = val; notify(true); })
            ]));
        }

        const grpTitle = (fam === 'time-trend' && sub === 'panel-spaghetti')
            ? 'Entity / Panel ID (Required)'
            : 'Group / Panel ID / Hue';

        varSectionNodes.push(createEl('div', { className: 'vtp-row' }, [
            createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: grpTitle }),
                buildSelect(allVarOptions, cfg.groupVar, (val) => { cfg.groupVar = val; notify(true); })
            ]),
            createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Facet / Small Multiples' }),
                buildSelect(allVarOptions, cfg.facetVar, (val) => { cfg.facetVar = val; notify(true); })
            ])
        ]));

        if (fam === 'xy-rel' && sub === 'bubble') {
            varSectionNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Bubble Size Variable (Positive Numeric)' }),
                buildSelect(numVarOptions, cfg.sizeVar, (val) => { cfg.sizeVar = val; notify(true); })
            ]));
        }

        // Live Active Analysis Mapping Summary Box
        const ySummaryTxt = cfg.yVars.length > 0
            ? cfg.yVars.map((v) => (canDualY && cfg.rightAxisVars.includes(v) ? `${v} [R]` : v)).join(', ')
            : '— (Select at least 1 numeric variable)';
        const trSummaryTxt = cfg.transform === 'level'
            ? 'Level (Raw)'
            : `${cfg.transform.toUpperCase()} (${cfg.transformScope === 'xy' ? 'X & Y' : 'Y Only'}${cfg.groupVar ? ', Panel-Aware' : ''})`;

        const summaryRows = [
            ['Graph', `${activeFamilyObj.label} → ${activeSubObj.label}`],
            ['Y Series', ySummaryTxt],
            ['X / Time', cfg.xVar || (fam === 'xy-rel' && !cfg.xVar && cfg.yVars.length >= 2 ? `${cfg.yVars[0]} (auto from Y#1)` : 'Auto Index (1…N)')],
            ['Group / ID', cfg.groupVar || '—'],
            ['Facet By', cfg.facetVar || '—'],
            ...(fam === 'xy-rel' && sub === 'bubble' ? [['Size', cfg.sizeVar || '— (Required)']] : []),
            ['Transform', trSummaryTxt]
        ];
        const summaryGrid = createEl('div', { className: 'vtp-summary-grid' });
        for (const [k, v] of summaryRows) {
            summaryGrid.appendChild(createEl('span', { className: 'vtp-summary-k', textContent: `${k}:` }));
            summaryGrid.appendChild(createEl('span', { className: 'vtp-summary-v', textContent: v, title: v }));
        }
        varSectionNodes.push(createEl('div', { className: 'vtp-summary-box' }, [
            createEl('div', { className: 'vtp-summary-title', textContent: 'Active Analysis Mapping' }),
            summaryGrid
        ]));

        root.appendChild(buildCard('1. Variable Roles & Data Structure', true, varSectionNodes));

        // =====================================================================
        // SECTION 2: EVIEWS 2-LEVEL GRAPH SELECTOR
        // =====================================================================
        const graphNodes = [
            createEl('div', { className: 'vtp-row' }, [
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Graph Family (Level 1)' }),
                    buildSelect(
                        GRAPH_FAMILIES.map((f) => ({ value: f.id, label: f.label })),
                        cfg.graphFamily,
                        (val) => {
                            cfg.graphFamily = val;
                            const nextFam = GRAPH_FAMILIES.find((f) => f.id === val);
                            cfg.subType = nextFam ? nextFam.subTypes[0].id : 'line-symbol';
                            notify(true);
                        }
                    )
                ]),
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Graph Type (Level 2)' }),
                    buildSelect(
                        activeFamilyObj.subTypes.map((st) => ({ value: st.id, label: st.label })),
                        cfg.subType,
                        (val) => { cfg.subType = val; notify(true); }
                    )
                ])
            ])
        ];

        if (fam === 'time-trend' && cfg.yVars.length > 1 && !['area-band', 'seasonal-subseries', 'panel-spaghetti'].includes(sub)) {
            graphNodes.push(createEl('div', { className: 'vtp-subbox' }, [
                createEl('div', { className: 'vtp-row' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Multiple Series Layout' }),
                        buildSelect([
                            { value: 'single', label: 'Single Graph (Overlay / Dual Y)' },
                            { value: 'small-multiples', label: 'Multiple Graphs (Small Multiples)' }
                        ], cfg.multiSeriesMode, (val) => { cfg.multiSeriesMode = val; notify(true); })
                    ]),
                    cfg.multiSeriesMode === 'small-multiples'
                        ? buildCheckbox('Shared Y-Axis Scale', cfg.sharedYScale, (v) => { cfg.sharedYScale = v; notify(false); })
                        : createEl('span', { className: 'vtp-hint', textContent: 'Use [L-Y / R-Y] in Section 1 for Dual Y-Axis.' })
                ])
            ]));
        }

        if (fam === 'multi-structure' && ['clustered-bar', 'stacked-bar', 'stacked-bar-100', 'stacked-area'].includes(sub)) {
            graphNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Category Aggregation Function' }),
                buildSelect([
                    { value: 'mean', label: 'Mean (Average)' },
                    { value: 'sum', label: 'Sum (Total)' },
                    { value: 'median', label: 'Median' },
                    { value: 'count', label: 'Valid Count (N)' }
                ], cfg.aggMethod, (val) => { cfg.aggMethod = val; notify(false); })
            ]));
        }

        if ((fam === 'multi-structure' && sub === 'corr-heatmap') || (fam === 'xy-rel' && sub === 'splom')) {
            graphNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Correlation Coefficient' }),
                buildSelect([
                    { value: 'pearson', label: 'Pearson r' },
                    { value: 'spearman', label: 'Spearman ρ (Rank)' }
                ], cfg.corrMethod, (val) => { cfg.corrMethod = val; notify(false); })
            ]));
        }

        if (fam === 'multi-structure' && sub === 'parallel-profile') {
            graphNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Profile Axis Scaling' }),
                buildSelect([
                    { value: 'minmax', label: 'Min–Max Normalized [0, 1]' },
                    { value: 'zscore', label: 'Z-Score Standardized' },
                    { value: 'raw', label: 'Raw Original Scale' }
                ], cfg.parallelScale, (val) => { cfg.parallelScale = val; notify(false); })
            ]));
        }

        root.appendChild(buildCard('2. Graph Type & Layout (EViews Mode)', true, graphNodes));

        // =====================================================================
        // SECTION 3: SERIES TRANSFORMATION (NON-DESTRUCTIVE, PANEL-AWARE)
        // =====================================================================
        const needsSeason = cfg.transform === 'ds' || cfg.transform === 'yoy' || (fam === 'time-trend' && sub === 'seasonal-subseries');
        const transformNodes = [
            createEl('div', { className: 'vtp-row' }, [
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Series Transform' }),
                    buildSelect([
                        { value: 'level', label: 'Level (Raw)' },
                        { value: 'ln', label: 'Natural Log — ln(Y)' },
                        { value: 'd1', label: 'First Difference (Δ)' },
                        { value: 'd2', label: 'Second Difference (Δ²)' },
                        { value: 'ds', label: 'Seasonal Difference (Δs)' },
                        { value: 'pct', label: 'Growth Rate (% Δ)' },
                        { value: 'yoy', label: 'YoY % Change (s)' },
                        { value: 'index100', label: 'Base Index (t0 = 100)' },
                        { value: 'zscore', label: 'Z-Score Standardized' }
                    ], cfg.transform, (val) => { cfg.transform = val; notify(true); })
                ]),
                needsSeason
                    ? createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Seasonal Period (s)' }),
                        createEl('input', {
                            type: 'number', min: 2, max: 24, step: 1,
                            className: 'vtp-input',
                            value: cfg.seasonalPeriod,
                            onInput: (e) => { cfg.seasonalPeriod = Math.max(2, parseInt(e.target.value, 10) || 4); notify(false); }
                        })
                    ])
                    : (fam === 'time-trend'
                        ? buildCheckbox('Sort by Time / X Axis', cfg.sortByX, (v) => { cfg.sortByX = v; notify(false); })
                        : createEl('span', { className: 'vtp-hint', textContent: 'Non-destructive; DataStore unchanged.' }))
            ])
        ];

        if (cfg.transform !== 'level' && fam === 'xy-rel') {
            transformNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Apply Transform To' }),
                buildSelect([
                    { value: 'y-only', label: 'Y Series Only (Keep X Raw — Default)' },
                    { value: 'xy', label: 'Both X and Y Variables' }
                ], cfg.transformScope, (val) => { cfg.transformScope = val; notify(true); })
            ]));
        }

        if (cfg.transform !== 'level' && cfg.groupVar && ['d1', 'd2', 'ds', 'pct', 'yoy', 'index100'].includes(cfg.transform)) {
            transformNodes.push(createEl('span', {
                className: 'vtp-hint',
                textContent: `Panel-aware mode active: ${cfg.transform.toUpperCase()} is computed strictly within each "${cfg.groupVar}" entity.`
            }));
        }

        root.appendChild(buildCard('3. Series Transformation', false, transformNodes));

        // =====================================================================
        // SECTION 4: TREND, SMOOTHING & STATISTICAL OVERLAYS (CASCADING)
        // =====================================================================
        const overlayNodes = [];

        if (fam === 'time-trend' || fam === 'xy-rel') {
            overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Parametric Trend / Curve Fit' }),
                buildSelect([
                    { value: 'none', label: 'None (Default)' },
                    { value: 'linear', label: 'Linear (OLS)' },
                    { value: 'quadratic', label: 'Quadratic (Degree 2)' },
                    { value: 'cubic', label: 'Cubic (Degree 3)' },
                    { value: 'logarithmic', label: 'Logarithmic — a + b·ln(x)' },
                    { value: 'exponential', label: 'Exponential — a·exp(b·x)' },
                    { value: 'power', label: 'Power — a·x^b' }
                ], cfg.trendFit, (val) => { cfg.trendFit = val; notify(true); })
            ]));

            if (cfg.trendFit !== 'none' && sub !== 'splom') {
                overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('95% Confidence Band (CI)', cfg.showCiBand, (v) => { cfg.showCiBand = v; notify(false); }),
                    buildCheckbox('95% Prediction Band (PI)', cfg.showPiBand, (v) => { cfg.showPiBand = v; notify(false); }),
                    buildCheckbox('Equation & R² Box', cfg.showEquation, (v) => { cfg.showEquation = v; notify(false); }),
                    ...(fam === 'xy-rel' && cfg.groupVar ? [buildCheckbox('Fit Separately by Group', cfg.fitByGroup, (v) => { cfg.fitByGroup = v; notify(false); })] : [])
                ]));
            }
        }

        if ((fam === 'time-trend' && sub !== 'seasonal-subseries' && sub !== 'panel-spaghetti') || (fam === 'xy-rel' && sub !== 'splom')) {
            const smOpts = fam === 'xy-rel'
                ? [
                    { value: 'none', label: 'None' },
                    { value: 'loess', label: 'LOESS / LOWESS Local Regression' }
                ]
                : [
                    { value: 'none', label: 'None' },
                    { value: 'sma-centered', label: 'Centered Moving Average (SMA)' },
                    { value: 'sma-trailing', label: 'Trailing Moving Average (SMA)' },
                    { value: 'ema', label: 'Exponential Moving Average (EMA)' },
                    { value: 'loess', label: 'LOESS / LOWESS Smoother' },
                    { value: 'hp', label: 'Hodrick-Prescott (HP) Filter' }
                ];

            if (!smOpts.some((o) => o.value === cfg.smoother)) cfg.smoother = 'none';

            overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Non-Parametric Smoother / Filter' }),
                buildSelect(smOpts, cfg.smoother, (val) => { cfg.smoother = val; notify(true); })
            ]));

            if (['sma-centered', 'sma-trailing', 'ema'].includes(cfg.smoother)) {
                overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Moving Average Window (k)' }),
                    createEl('input', {
                        type: 'number', min: 2, max: 100, step: 1, className: 'vtp-input',
                        value: cfg.maWindow,
                        onInput: (e) => { cfg.maWindow = Math.max(2, parseInt(e.target.value, 10) || 5); notify(false); }
                    })
                ]));
            } else if (cfg.smoother === 'loess') {
                overlayNodes.push(createEl('div', { className: 'vtp-row' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'LOESS Span (α: 0.15–1.0)' }),
                        createEl('input', {
                            type: 'number', min: 0.15, max: 1.0, step: 0.05, className: 'vtp-input',
                            value: cfg.loessSpan,
                            onInput: (e) => { cfg.loessSpan = Math.max(0.15, Math.min(1.0, parseFloat(e.target.value) || 0.5)); notify(false); }
                        })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Local Degree' }),
                        buildSelect([
                            { value: '1', label: '1 — Local Linear' },
                            { value: '2', label: '2 — Local Quadratic' }
                        ], cfg.loessDegree, (val) => { cfg.loessDegree = parseInt(val, 10) || 1; notify(false); })
                    ])
                ]));
            } else if (cfg.smoother === 'hp') {
                const presets = [
                    { label: 'Annual (100)', val: 100 },
                    { label: 'Quarterly (1600)', val: 1600 },
                    { label: 'Monthly (14400)', val: 14400 }
                ];
                const pillRow = createEl('div', { className: 'vtp-pill-row' }, presets.map((pr) =>
                    createEl('button', {
                        type: 'button',
                        className: `vtp-pill ${Number(cfg.hpLambda) === pr.val ? 'active' : ''}`,
                        textContent: pr.label,
                        onClick: () => { cfg.hpLambda = pr.val; notify(true); }
                    })
                ));
                overlayNodes.push(createEl('div', { className: 'vtp-subbox' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Hodrick-Prescott λ Presets (EViews)' }),
                    pillRow,
                    createEl('div', { className: 'vtp-row' }, [
                        createEl('div', { className: 'vtp-field' }, [
                            createEl('span', { className: 'vtp-label', textContent: 'Custom λ' }),
                            createEl('input', {
                                type: 'number', min: 1, step: 10, className: 'vtp-input',
                                value: cfg.hpLambda,
                                onInput: (e) => { cfg.hpLambda = Math.max(1, parseFloat(e.target.value) || 1600); notify(false); }
                            })
                        ]),
                        createEl('div', { className: 'vtp-field' }, [
                            createEl('span', { className: 'vtp-label', textContent: 'HP Display Layout' }),
                            buildSelect([
                                { value: 'overlay', label: 'Overlay on Series' },
                                { value: 'two-panel', label: '2-Panel (Trend & Cycle)' }
                            ], cfg.hpLayout, (val) => { cfg.hpLayout = val; notify(false); })
                        ])
                    ])
                ]));
            }
        }

        if (fam === 'xy-rel' && sub !== 'splom') {
            overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                buildCheckbox('Confidence Ellipse', cfg.showEllipse, (v) => { cfg.showEllipse = v; notify(true); }),
                buildCheckbox('Rug Plot (X & Y)', cfg.showRug, (v) => { cfg.showRug = v; notify(false); }),
                buildCheckbox('Label Outliers (|Z|>3)', cfg.labelOutliers, (v) => { cfg.labelOutliers = v; notify(false); })
            ]));
            if (cfg.showEllipse) {
                overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Ellipse Confidence Level' }),
                    buildSelect([
                        { value: '0.90', label: '90%' },
                        { value: '0.95', label: '95% (Default)' },
                        { value: '0.99', label: '99%' }
                    ], cfg.ellipseLevel, (val) => { cfg.ellipseLevel = parseFloat(val) || 0.95; notify(false); })
                ]));
            }
        }

        if (fam === 'distribution') {
            if (sub === 'histogram') {
                overlayNodes.push(createEl('div', { className: 'vtp-row' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Y-Axis Scale' }),
                        buildSelect([
                            { value: 'frequency', label: 'Frequency (Count)' },
                            { value: 'density', label: 'Density' },
                            { value: 'percent', label: 'Percent (%)' }
                        ], cfg.histYMode, (val) => { cfg.histYMode = val; notify(false); })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Binning Rule' }),
                        buildSelect([
                            { value: 'fd', label: 'Freedman-Diaconis' },
                            { value: 'scott', label: 'Scott' },
                            { value: 'sturges', label: 'Sturges' },
                            { value: 'sqrt', label: 'Square Root' },
                            { value: 'fixed', label: 'Custom Bin Count' }
                        ], cfg.binRule, (val) => { cfg.binRule = val; notify(true); })
                    ])
                ]));
                if (cfg.binRule === 'fixed') {
                    overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Number of Bins' }),
                        createEl('input', {
                            type: 'number', min: 2, max: 60, className: 'vtp-input',
                            value: cfg.customBins,
                            onInput: (e) => { cfg.customBins = Math.max(2, parseInt(e.target.value, 10) || 12); notify(false); }
                        })
                    ]));
                }
                overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('Normal Curve Overlay', cfg.overlayNormal, (v) => { cfg.overlayNormal = v; notify(false); }),
                    buildCheckbox('KDE Curve Overlay', cfg.overlayKde, (v) => { cfg.overlayKde = v; notify(false); }),
                    buildCheckbox('Frequency Polygon', cfg.overlayPolygon, (v) => { cfg.overlayPolygon = v; notify(false); }),
                    buildCheckbox('Rug Plot', cfg.showRug, (v) => { cfg.showRug = v; notify(false); })
                ]));
            }

            if (sub === 'kde' || sub === 'violin' || sub === 'raincloud' || (sub === 'histogram' && cfg.overlayKde)) {
                overlayNodes.push(createEl('div', { className: 'vtp-row' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'KDE Kernel' }),
                        buildSelect([
                            { value: 'gaussian', label: 'Gaussian (Silverman)' },
                            { value: 'epanechnikov', label: 'Epanechnikov' }
                        ], cfg.kdeKernel, (val) => { cfg.kdeKernel = val; notify(false); })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Bandwidth Adjust (×h)' }),
                        createEl('input', {
                            type: 'number', min: 0.25, max: 3.0, step: 0.1, className: 'vtp-input',
                            value: cfg.kdeBwMult,
                            onInput: (e) => { cfg.kdeBwMult = Math.max(0.2, parseFloat(e.target.value) || 1.0); notify(false); }
                        })
                    ])
                ]));
            }

            if (sub === 'kde' || sub === 'ecdf') {
                overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('Normal Reference Curve', cfg.overlayNormal, (v) => { cfg.overlayNormal = v; notify(false); }),
                    sub === 'kde'
                        ? buildCheckbox('Rug Plot', cfg.showRug, (v) => { cfg.showRug = v; notify(false); })
                        : buildCheckbox('95% DKW Confidence Band', cfg.showCiBand !== false, (v) => { cfg.showCiBand = v; notify(false); })
                ]));
            }

            if (sub === 'boxplot' || sub === 'violin' || sub === 'raincloud') {
                overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Quartile Algorithm' }),
                    buildSelect([
                        { value: 'r6', label: 'SPSS / Minitab (R Type 6)' },
                        { value: 'tukey', label: 'EViews / Tukey Hinges' },
                        { value: 'r7', label: 'R / Excel Default (Type 7)' }
                    ], cfg.quantileMethod, (val) => { cfg.quantileMethod = val; notify(false); })
                ]));
                overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('Mean Marker (Diamond)', cfg.showMeanMarker, (v) => { cfg.showMeanMarker = v; notify(false); }),
                    ...(sub === 'boxplot' ? [
                        buildCheckbox('Notched Median CI', cfg.notchedBox, (v) => { cfg.notchedBox = v; notify(false); }),
                        buildCheckbox('Overlay Jittered Points', cfg.showJitter, (v) => { cfg.showJitter = v; notify(false); }),
                        buildCheckbox('Label Outliers (1.5×/3× IQR)', cfg.labelOutliers, (v) => { cfg.labelOutliers = v; notify(false); })
                    ] : [])
                ]));
            }

            if (sub === 'interval-error') {
                overlayNodes.push(createEl('div', { className: 'vtp-row' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Error Bar Definition' }),
                        buildSelect([
                            { value: 'ci95', label: '95% CI for Mean' },
                            { value: 'ci99', label: '99% CI for Mean' },
                            { value: 'se1', label: 'Mean ± 1 SE' },
                            { value: 'se2', label: 'Mean ± 2 SE' },
                            { value: 'sd1', label: 'Mean ± 1 SD' },
                            { value: 'sd2', label: 'Mean ± 2 SD' }
                        ], cfg.errorBarType, (val) => { cfg.errorBarType = val; notify(false); })
                    ]),
                    buildCheckbox('Connect Group Means', cfg.connectMeans, (v) => { cfg.connectMeans = v; notify(false); })
                ]));
            }

            if (sub === 'qq-pp') {
                overlayNodes.push(buildCheckbox('95% Pointwise Q-Q Envelope', cfg.showCiBand !== false, (v) => { cfg.showCiBand = v; notify(false); }));
            }
        }

        if (fam === 'time-trend' && sub !== 'seasonal-subseries' && sub !== 'panel-spaghetti') {
            overlayNodes.push(buildCheckbox('Tag IQR Outliers on Primary Series', cfg.labelOutliers, (v) => { cfg.labelOutliers = v; notify(false); }));
        }

        if (overlayNodes.length > 0) {
            root.appendChild(buildCard('4. Trend, Smoothing & Diagnostic Overlays', true, overlayNodes));
        }

        // =====================================================================
        // SECTION 5: AXES, REFERENCE LINES, SHADED BANDS & STYLING
        // =====================================================================
        const axisStyleNodes = [
            createEl('div', { className: 'vtp-check-grid' }, [
                buildCheckbox('Include Zero on Y', cfg.yIncludeZero, (v) => { cfg.yIncludeZero = v; notify(false); }),
                buildCheckbox('Log10 Y-Axis', cfg.yLogScale, (v) => { cfg.yLogScale = v; notify(false); }),
                ...(fam === 'xy-rel' ? [buildCheckbox('Log10 X-Axis', cfg.xLogScale, (v) => { cfg.xLogScale = v; notify(false); })] : []),
                buildCheckbox('Show Gridlines', cfg.showGrid, (v) => { cfg.showGrid = v; notify(false); }),
                buildCheckbox('Summary / Fit APA Table', cfg.showSummaryTable, (v) => { cfg.showSummaryTable = v; notify(false); })
            ]),
            createEl('div', { className: 'vtp-row' }, [
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Y-Axis Min (Auto)' }),
                    createEl('input', {
                        type: 'number', step: 'any', className: 'vtp-input', placeholder: 'Auto',
                        value: cfg.yMin,
                        onInput: (e) => { cfg.yMin = e.target.value; notify(false); }
                    })
                ]),
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Y-Axis Max (Auto)' }),
                    createEl('input', {
                        type: 'number', step: 'any', className: 'vtp-input', placeholder: 'Auto',
                        value: cfg.yMax,
                        onInput: (e) => { cfg.yMax = e.target.value; notify(false); }
                    })
                ])
            ]),
            createEl('div', { className: 'vtp-subbox' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Reference Lines' }),
                createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('Zero Line (0)', cfg.refZero, (v) => { cfg.refZero = v; notify(false); }),
                    buildCheckbox('Mean Line', cfg.refMean, (v) => { cfg.refMean = v; notify(false); }),
                    buildCheckbox('Median Line', cfg.refMedian, (v) => { cfg.refMedian = v; notify(false); }),
                    buildCheckbox('±1 SD Lines', cfg.refSd1, (v) => { cfg.refSd1 = v; notify(false); }),
                    buildCheckbox('±2 SD Lines', cfg.refSd2, (v) => { cfg.refSd2 = v; notify(false); })
                ]),
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Custom Reference Y Value' }),
                    createEl('input', {
                        type: 'number', step: 'any', className: 'vtp-input', placeholder: 'Optional numeric threshold',
                        value: cfg.refCustomY,
                        onInput: (e) => { cfg.refCustomY = e.target.value; notify(false); }
                    })
                ])
            ])
        ];

        if (fam === 'time-trend' && sub !== 'seasonal-subseries' && sub !== 'panel-spaghetti') {
            axisStyleNodes.push(createEl('div', { className: 'vtp-subbox' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Shaded Event / Recession Band (EViews)' }),
                createEl('div', { className: 'vtp-row-3' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-hint', textContent: 'Start (X or Row#)' }),
                        createEl('input', {
                            type: 'text', className: 'vtp-input', placeholder: 'e.g. 2020',
                            value: cfg.shadeStart,
                            onInput: (e) => { cfg.shadeStart = e.target.value; notify(false); }
                        })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-hint', textContent: 'End (X or Row#)' }),
                        createEl('input', {
                            type: 'text', className: 'vtp-input', placeholder: 'e.g. 2021',
                            value: cfg.shadeEnd,
                            onInput: (e) => { cfg.shadeEnd = e.target.value; notify(false); }
                        })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-hint', textContent: 'Band Label' }),
                        createEl('input', {
                            type: 'text', className: 'vtp-input', placeholder: 'Shock',
                            value: cfg.shadeLabel,
                            onInput: (e) => { cfg.shadeLabel = e.target.value; notify(false); }
                        })
                    ])
                ])
            ]));
        }

        axisStyleNodes.push(createEl('div', { className: 'vtp-row-3' }, [
            createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Color Palette' }),
                buildSelect(
                    Object.entries(CHART_PALETTES).map(([k, p]) => ({ value: k, label: p.name })),
                    cfg.palette,
                    (val) => { cfg.palette = val; notify(false); }
                )
            ]),
            createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Legend' }),
                buildSelect([
                    { value: 'bottom', label: 'Bottom' },
                    { value: 'top', label: 'Top' },
                    { value: 'right', label: 'Right' },
                    { value: 'inside-tr', label: 'Inside TR' },
                    { value: 'inside-tl', label: 'Inside TL' },
                    { value: 'none', label: 'Hidden' }
                ], cfg.legendPos, (val) => { cfg.legendPos = val; notify(false); })
            ]),
            createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Aspect Ratio' }),
                buildSelect([
                    { value: 'standard', label: 'Standard' },
                    { value: 'wide', label: 'Wide (16:7)' },
                    { value: 'tall', label: 'Tall' },
                    { value: 'square', label: 'Square' }
                ], cfg.aspectPreset, (val) => { cfg.aspectPreset = val; notify(false); })
            ])
        ]));

        root.appendChild(buildCard('5. Axes, Reference Lines & Styling', false, axisStyleNodes));

        container.innerHTML = '';
        container.appendChild(root);

        if (scrollParent) {
            scrollParent.scrollTop = prevScrollTop;
        }
    };

    draw();
}

export function onVariableRenamed(rootConfig, oldName, newName) {
    const cfg = resolveCustomState(rootConfig);
    if (Array.isArray(cfg.yVars)) {
        cfg.yVars = cfg.yVars.map((v) => (v === oldName ? newName : v));
    }
    if (Array.isArray(cfg.rightAxisVars)) {
        cfg.rightAxisVars = cfg.rightAxisVars.map((v) => (v === oldName ? newName : v));
    }
    for (const field of ['xVar', 'groupVar', 'facetVar', 'sizeVar']) {
        if (cfg[field] === oldName) cfg[field] = newName;
    }
    return rootConfig;
}

export function onDataMutated(rootConfig, variables) {
    const cfg = resolveCustomState(rootConfig);
    const varList = Array.isArray(variables)
        ? variables
        : (Array.isArray(variables?.variables) ? variables.variables : null);
    if (!varList) return rootConfig;

    const existing = new Set(varList.map((v) => (typeof v === 'string' ? v : String(v.name ?? ''))));
    if (Array.isArray(cfg.yVars)) cfg.yVars = cfg.yVars.filter((v) => existing.has(v));
    if (Array.isArray(cfg.rightAxisVars)) cfg.rightAxisVars = cfg.rightAxisVars.filter((v) => existing.has(v));
    for (const field of ['xVar', 'groupVar', 'facetVar', 'sizeVar']) {
        if (cfg[field] && !existing.has(cfg[field])) cfg[field] = '';
    }
    return rootConfig;
}
