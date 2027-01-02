/**
 * js/modules/descriptives/vizTrendPanel.js
 * EViews-Style Hierarchical 2-Level Custom Panel for Trend & Data Visualization
 * Complies with SAT Module Interface Contract (customPanel: true):
 *   - 100% English UI
 *   - Checkbox-First Available Variables with Color-Coded Scale Badges
 *   - Defensive signature resolver compatible with all configPanel.js customPanel hooks
 *   - High-specificity CSS guards against global .config-panel select height rules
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

const STYLE_ID = 'sat-viz-trend-panel-style-v2';

function injectPanelStyles() {
    if (typeof document === 'undefined' || document.getElementById(STYLE_ID)) return;
    const old = document.getElementById('sat-viz-trend-panel-style');
    if (old) old.remove();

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

        /* High-specificity guards to prevent global .config-panel select height overrides */
        .vtp-root select.vtp-select,
        .config-panel .vtp-root select.vtp-select {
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
        .vtp-root input.vtp-input,
        .config-panel .vtp-root input.vtp-input {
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
        .vtp-root select.vtp-select:focus,
        .vtp-root input.vtp-input:focus {
            outline:none !important;
            border-color:#2563eb !important;
            box-shadow:0 0 0 2px rgba(37,99,235,0.12) !important;
        }

        .vtp-varbox {
            max-height:150px; overflow-y:auto; border:1px solid #cbd5e1; border-radius:4px;
            background:#ffffff; padding:3px; display:flex; flex-direction:column; gap:2px;
        }
        .vtp-varitem {
            display:flex; align-items:center; gap:6px; padding:3px 5px; border-radius:3px;
            cursor:pointer; user-select:none; min-width:0;
        }
        .vtp-varitem:hover { background:#f1f5f9; }
        .vtp-varitem input[type="checkbox"] { margin:0; flex-shrink:0; width:auto !important; height:auto !important; }
        .vtp-varname { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:11.5px; }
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
            font-size:10px; font-weight:600; padding:2px 6px; cursor:pointer;
        }
        .vtp-btn-mini:hover { background:#e2e8f0; }
        .vtp-check { display:flex; align-items:center; gap:6px; font-size:11.5px; color:#1e293b; cursor:pointer; }
        .vtp-check input { margin:0; width:auto !important; height:auto !important; }
        .vtp-check-grid { display:grid; grid-template-columns:1fr 1fr; gap:5px 8px; }
        .vtp-pill-row { display:flex; flex-wrap:wrap; gap:4px; }
        .vtp-pill {
            padding:3px 7px; border-radius:4px; border:1px solid #cbd5e1; background:#f8fafc;
            font-size:10.5px; font-weight:600; color:#334155; cursor:pointer;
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

/**
 * Extracts normalized variable array from any SAT DataStore / DataContext / Array shape.
 */
function extractVariablesFromSource(src) {
    if (!src) return null;
    if (Array.isArray(src)) return src;
    if (typeof src !== 'object') return null;

    if (Array.isArray(src.variables)) return src.variables;
    if (typeof src.getVariables === 'function') {
        const res = src.getVariables();
        if (Array.isArray(res)) return res;
    }
    if (typeof src.getContext === 'function') {
        const ctx = src.getContext();
        if (ctx && Array.isArray(ctx.variables)) return ctx.variables;
    }
    if (src.state && Array.isArray(src.state.variables)) return src.state.variables;
    if (src.data && Array.isArray(src.data.variables)) return src.data.variables;
    if (src.dataContext) return extractVariablesFromSource(src.dataContext);
    if (src.dataStore) return extractVariablesFromSource(src.dataStore);
    if (src.store) return extractVariablesFromSource(src.store);
    return null;
}

function isDataSourceObject(obj) {
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return false;
    return (
        Array.isArray(obj.variables) ||
        typeof obj.getColumn === 'function' ||
        typeof obj.getVariables === 'function' ||
        typeof obj.getMatrix === 'function' ||
        typeof obj.getContext === 'function' ||
        (obj.state && Array.isArray(obj.state.variables))
    );
}

/**
 * Resolves all possible SAT configPanel.js customPanel call signatures:
 *   - (container, { dataContext, dataStore, variables, config, onChange, ... })
 *   - (container, dataContext, config, onChange)
 *   - (container, config, dataContext, onChange)
 *   - (container, variables, config, onChange)
 *   - (container, config, variables, onChange)
 */
function resolveCustomPanelArgs(rawArgs) {
    let variables = null;
    let config = null;
    let onChange = null;

    // 1. Check bundled options object signature: (container, { config, variables/dataContext/dataStore, onChange })
    if (rawArgs.length === 1 && rawArgs[0] && typeof rawArgs[0] === 'object' && !Array.isArray(rawArgs[0])) {
        const bag = rawArgs[0];
        variables = extractVariablesFromSource(bag.variables)
            || extractVariablesFromSource(bag.dataContext)
            || extractVariablesFromSource(bag.dataStore)
            || extractVariablesFromSource(bag.store)
            || extractVariablesFromSource(bag);
        config = bag.config || bag.customConfig || (typeof bag.getConfig === 'function' ? bag.getConfig() : null) || (!isDataSourceObject(bag.state) ? bag.state : null);
        onChange = bag.onChange || bag.onConfigChange || bag.updateConfig || bag.onUpdate || bag.setConfig || null;
    } else {
        // 2. Positional arguments: classify each arg by shape
        for (const arg of rawArgs) {
            if (!arg) continue;
            if (typeof arg === 'function') {
                if (!onChange) onChange = arg;
                continue;
            }
            if (Array.isArray(arg)) {
                if (!variables) variables = arg;
                continue;
            }
            if (typeof arg === 'object') {
                if (isDataSourceObject(arg)) {
                    if (!variables) variables = extractVariablesFromSource(arg);
                    continue;
                }
                if (!config) config = arg;
            }
        }
    }

    const normalizedVars = (Array.isArray(variables) ? variables : []).map((v) => {
        if (typeof v === 'string') return { name: v, type: 'Numeric', measure: 'Scale' };
        return {
            ...v,
            name: String(v.name ?? v.id ?? v.key ?? ''),
            type: v.type ?? v.dataType ?? v.varType ?? '',
            measure: v.measure ?? v.scale ?? v.level ?? ''
        };
    }).filter((v) => v.name.length > 0);

    return {
        variables: normalizedVars,
        config: config || getDefaultCustomConfig(),
        onChange: typeof onChange === 'function' ? onChange : (() => {})
    };
}

function getVarBadgeInfo(v) {
    const type = String(v.type || '').toLowerCase();
    const measure = String(v.measure || '').toLowerCase();
    if (measure === 'ordinal' || measure === 'ord') return { text: 'Ord', cls: 'vtp-badge-ord' };
    if (measure === 'nominal' || measure === 'nom' || type === 'string' || type === 'text') return { text: 'Nom', cls: 'vtp-badge-nom' };
    if (measure === 'multiple' || measure === 'mult') return { text: 'Mult', cls: 'vtp-badge-mult' };
    return { text: 'Scale', cls: 'vtp-badge-scale' };
}

function isNumericVar(v) {
    const t = String(v.type || '').toLowerCase();
    if (t) {
        if (t === 'string' || t === 'text' || t === 'char' || t === 'date' || t === 'datetime' || t === 'boolean') {
            return false;
        }
        return true;
    }
    const m = String(v.measure || '').toLowerCase();
    if (m === 'nominal') return false;
    return true;
}

function ensureConfigDefaults(config) {
    const defs = getDefaultCustomConfig();
    for (const [k, v] of Object.entries(defs)) {
        if (config[k] === undefined) {
            config[k] = Array.isArray(v) ? [...v] : v;
        }
    }
    if (!Array.isArray(config.yVars)) config.yVars = [];
    if (!Array.isArray(config.rightAxisVars)) config.rightAxisVars = [];
}

function createEl(tag, attrs = {}, children = []) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k === 'className') el.className = v;
        else if (k === 'textContent') el.textContent = v;
        else if (k === 'checked') el.checked = Boolean(v);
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
 * Main SAT Custom Panel Renderer.
 */
export function renderCustomPanel(container, ...rawArgs) {
    injectPanelStyles();
    const { variables, config, onChange } = resolveCustomPanelArgs(rawArgs);
    ensureConfigDefaults(config);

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

        const notify = (rerender = false) => {
            onChange(config);
            if (rerender) draw();
        };

        const activeFamilyObj = GRAPH_FAMILIES.find((f) => f.id === config.graphFamily) || GRAPH_FAMILIES[0];
        if (!activeFamilyObj.subTypes.some((st) => st.id === config.subType)) {
            config.subType = activeFamilyObj.subTypes[0].id;
        }

        const fam = config.graphFamily;
        const sub = config.subType;
        const root = createEl('div', { className: 'vtp-root' });

        // =====================================================================
        // SECTION 1: VARIABLE ROLES & DATA STRUCTURE (CHECKBOX-FIRST)
        // =====================================================================
        const searchInput = createEl('input', {
            type: 'text',
            className: 'vtp-input',
            placeholder: 'Filter numeric series...',
            value: config._searchVar || ''
        });

        const varListBox = createEl('div', { className: 'vtp-varbox' });
        const countLabel = createEl('span', { textContent: `${config.yVars.length} selected`, className: 'vtp-hint' });

        const renderVarCheckboxes = () => {
            varListBox.innerHTML = '';
            const q = (config._searchVar || '').trim().toLowerCase();
            const filtered = numericVars.filter((v) => !q || v.name.toLowerCase().includes(q));
            if (filtered.length === 0) {
                varListBox.appendChild(createEl('div', {
                    className: 'vtp-hint',
                    textContent: variables.length === 0 ? 'No variables loaded in dataset.' : 'No matching numeric variables.'
                }));
                return;
            }
            for (const v of filtered) {
                const checked = config.yVars.includes(v.name);
                const badge = getVarBadgeInfo(v);
                const cb = createEl('input', { type: 'checkbox', checked });
                cb.addEventListener('change', (e) => {
                    if (e.target.checked) {
                        if (!config.yVars.includes(v.name)) config.yVars.push(v.name);
                    } else {
                        config.yVars = config.yVars.filter((n) => n !== v.name);
                        config.rightAxisVars = config.rightAxisVars.filter((n) => n !== v.name);
                    }
                    countLabel.textContent = `${config.yVars.length} selected`;
                    notify(true);
                });
                varListBox.appendChild(createEl('label', { className: 'vtp-varitem', title: v.name }, [
                    cb,
                    createEl('span', { className: 'vtp-varname', textContent: v.name }),
                    createEl('span', { className: `vtp-badge ${badge.cls}`, textContent: badge.text })
                ]));
            }
        };
        renderVarCheckboxes();
        searchInput.addEventListener('input', (e) => {
            config._searchVar = e.target.value;
            renderVarCheckboxes();
        });

        const clearBtn = createEl('button', {
            type: 'button',
            className: 'vtp-btn-mini',
            textContent: 'Clear',
            onClick: () => {
                config.yVars = [];
                config.rightAxisVars = [];
                notify(true);
            }
        });

        const varSectionNodes = [
            createEl('div', { className: 'vtp-field' }, [
                createEl('div', { className: 'vtp-label' }, [
                    createEl('span', { textContent: 'Series / Y Variables (Numeric)' }),
                    createEl('span', { style: 'display:flex;align-items:center;gap:6px;' }, [countLabel, clearBtn])
                ]),
                searchInput,
                varListBox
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
                buildSelect(xOpts, config.xVar, (val) => { config.xVar = val; notify(true); })
            ]));
        }

        const grpTitle = (fam === 'time-trend' && sub === 'panel-spaghetti')
            ? 'Entity / Panel ID (Required)'
            : 'Group / Color (Hue)';

        varSectionNodes.push(createEl('div', { className: 'vtp-row' }, [
            createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: grpTitle }),
                buildSelect(allVarOptions, config.groupVar, (val) => { config.groupVar = val; notify(true); })
            ]),
            createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Facet / Small Multiples' }),
                buildSelect(allVarOptions, config.facetVar, (val) => { config.facetVar = val; notify(false); })
            ])
        ]));

        if (fam === 'xy-rel' && sub === 'bubble') {
            varSectionNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Bubble Size Variable (Positive Numeric)' }),
                buildSelect(numVarOptions, config.sizeVar, (val) => { config.sizeVar = val; notify(false); })
            ]));
        }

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
                        config.graphFamily,
                        (val) => {
                            config.graphFamily = val;
                            const nextFam = GRAPH_FAMILIES.find((f) => f.id === val);
                            config.subType = nextFam ? nextFam.subTypes[0].id : 'line-symbol';
                            notify(true);
                        }
                    )
                ]),
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Graph Type (Level 2)' }),
                    buildSelect(
                        activeFamilyObj.subTypes.map((st) => ({ value: st.id, label: st.label })),
                        config.subType,
                        (val) => { config.subType = val; notify(true); }
                    )
                ])
            ])
        ];

        if (fam === 'time-trend' && config.yVars.length > 1 && sub !== 'area-band' && sub !== 'seasonal-subseries' && sub !== 'panel-spaghetti') {
            graphNodes.push(createEl('div', { className: 'vtp-subbox' }, [
                createEl('div', { className: 'vtp-row' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Multiple Series Layout' }),
                        buildSelect([
                            { value: 'single', label: 'Single Graph (Overlay / Dual Y)' },
                            { value: 'small-multiples', label: 'Multiple Graphs (Small Multiples)' }
                        ], config.multiSeriesMode, (val) => { config.multiSeriesMode = val; notify(true); })
                    ]),
                    config.multiSeriesMode === 'small-multiples'
                        ? buildCheckbox('Shared Y-Axis Scale', config.sharedYScale, (v) => { config.sharedYScale = v; notify(false); })
                        : createEl('span', { className: 'vtp-hint', textContent: 'Assign Right Y-Axis below if units differ.' })
                ])
            ]));

            if (config.multiSeriesMode === 'single') {
                const rightChecks = config.yVars.map((vName) => buildCheckbox(
                    `${vName} → Right Y`,
                    config.rightAxisVars.includes(vName),
                    (checked) => {
                        if (checked) {
                            if (!config.rightAxisVars.includes(vName)) config.rightAxisVars.push(vName);
                        } else {
                            config.rightAxisVars = config.rightAxisVars.filter((n) => n !== vName);
                        }
                        notify(false);
                    }
                ));
                graphNodes.push(createEl('div', { className: 'vtp-subbox' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Dual Y-Axis Assignment (EViews)' }),
                    createEl('div', { className: 'vtp-check-grid' }, rightChecks)
                ]));
            }
        }

        if (fam === 'multi-structure' && ['clustered-bar', 'stacked-bar', 'stacked-bar-100', 'stacked-area'].includes(sub)) {
            graphNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Category Aggregation Function' }),
                buildSelect([
                    { value: 'mean', label: 'Mean (Average)' },
                    { value: 'sum', label: 'Sum (Total)' },
                    { value: 'median', label: 'Median' },
                    { value: 'count', label: 'Valid Count (N)' }
                ], config.aggMethod, (val) => { config.aggMethod = val; notify(false); })
            ]));
        }

        if ((fam === 'multi-structure' && sub === 'corr-heatmap') || (fam === 'xy-rel' && sub === 'splom')) {
            graphNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Correlation Coefficient' }),
                buildSelect([
                    { value: 'pearson', label: 'Pearson r' },
                    { value: 'spearman', label: 'Spearman ρ (Rank)' }
                ], config.corrMethod, (val) => { config.corrMethod = val; notify(false); })
            ]));
        }

        if (fam === 'multi-structure' && sub === 'parallel-profile') {
            graphNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Profile Axis Scaling' }),
                buildSelect([
                    { value: 'minmax', label: 'Min–Max Normalized [0, 1]' },
                    { value: 'zscore', label: 'Z-Score Standardized' },
                    { value: 'raw', label: 'Raw Original Scale' }
                ], config.parallelScale, (val) => { config.parallelScale = val; notify(false); })
            ]));
        }

        root.appendChild(buildCard('2. Graph Type & Layout (EViews Mode)', true, graphNodes));

        // =====================================================================
        // SECTION 3: SERIES TRANSFORMATION (NON-DESTRUCTIVE, EVIEWS-STYLE)
        // =====================================================================
        const needsSeason = config.transform === 'ds' || config.transform === 'yoy' || (fam === 'time-trend' && sub === 'seasonal-subseries');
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
                    ], config.transform, (val) => { config.transform = val; notify(true); })
                ]),
                needsSeason
                    ? createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Seasonal Period (s)' }),
                        createEl('input', {
                            type: 'number', min: 2, max: 24, step: 1,
                            className: 'vtp-input',
                            value: config.seasonalPeriod,
                            onInput: (e) => { config.seasonalPeriod = Math.max(2, parseInt(e.target.value, 10) || 4); notify(false); }
                        })
                    ])
                    : (fam === 'time-trend'
                        ? buildCheckbox('Sort by Time / X Axis', config.sortByX, (v) => { config.sortByX = v; notify(false); })
                        : createEl('span', { className: 'vtp-hint', textContent: 'Non-destructive; DataStore unchanged.' }))
            ])
        ];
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
                ], config.trendFit, (val) => { config.trendFit = val; notify(true); })
            ]));

            if (config.trendFit !== 'none' && sub !== 'splom') {
                overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('95% Confidence Band (CI)', config.showCiBand, (v) => { config.showCiBand = v; notify(false); }),
                    buildCheckbox('95% Prediction Band (PI)', config.showPiBand, (v) => { config.showPiBand = v; notify(false); }),
                    buildCheckbox('Equation & R² Box', config.showEquation, (v) => { config.showEquation = v; notify(false); }),
                    ...(fam === 'xy-rel' && config.groupVar ? [buildCheckbox('Fit Separately by Group', config.fitByGroup, (v) => { config.fitByGroup = v; notify(false); })] : [])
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

            if (!smOpts.some((o) => o.value === config.smoother)) config.smoother = 'none';

            overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Non-Parametric Smoother / Filter' }),
                buildSelect(smOpts, config.smoother, (val) => { config.smoother = val; notify(true); })
            ]));

            if (['sma-centered', 'sma-trailing', 'ema'].includes(config.smoother)) {
                overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Moving Average Window (k)' }),
                    createEl('input', {
                        type: 'number', min: 2, max: 100, step: 1, className: 'vtp-input',
                        value: config.maWindow,
                        onInput: (e) => { config.maWindow = Math.max(2, parseInt(e.target.value, 10) || 5); notify(false); }
                    })
                ]));
            } else if (config.smoother === 'loess') {
                overlayNodes.push(createEl('div', { className: 'vtp-row' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'LOESS Span (α: 0.15–1.0)' }),
                        createEl('input', {
                            type: 'number', min: 0.15, max: 1.0, step: 0.05, className: 'vtp-input',
                            value: config.loessSpan,
                            onInput: (e) => { config.loessSpan = Math.max(0.15, Math.min(1.0, parseFloat(e.target.value) || 0.5)); notify(false); }
                        })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Local Degree' }),
                        buildSelect([
                            { value: '1', label: '1 — Local Linear' },
                            { value: '2', label: '2 — Local Quadratic' }
                        ], config.loessDegree, (val) => { config.loessDegree = parseInt(val, 10) || 1; notify(false); })
                    ])
                ]));
            } else if (config.smoother === 'hp') {
                const presets = [
                    { label: 'Annual (100)', val: 100 },
                    { label: 'Quarterly (1600)', val: 1600 },
                    { label: 'Monthly (14400)', val: 14400 }
                ];
                const pillRow = createEl('div', { className: 'vtp-pill-row' }, presets.map((pr) =>
                    createEl('button', {
                        type: 'button',
                        className: `vtp-pill ${Number(config.hpLambda) === pr.val ? 'active' : ''}`,
                        textContent: pr.label,
                        onClick: () => { config.hpLambda = pr.val; notify(true); }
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
                                value: config.hpLambda,
                                onInput: (e) => { config.hpLambda = Math.max(1, parseFloat(e.target.value) || 1600); notify(false); }
                            })
                        ]),
                        createEl('div', { className: 'vtp-field' }, [
                            createEl('span', { className: 'vtp-label', textContent: 'HP Display Layout' }),
                            buildSelect([
                                { value: 'overlay', label: 'Overlay on Series' },
                                { value: 'two-panel', label: '2-Panel (Trend & Cycle)' }
                            ], config.hpLayout, (val) => { config.hpLayout = val; notify(false); })
                        ])
                    ])
                ]));
            }
        }

        if (fam === 'xy-rel' && sub !== 'splom') {
            overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                buildCheckbox('Confidence Ellipse', config.showEllipse, (v) => { config.showEllipse = v; notify(true); }),
                buildCheckbox('Rug Plot (X & Y)', config.showRug, (v) => { config.showRug = v; notify(false); }),
                buildCheckbox('Label Outliers (|Z|>3)', config.labelOutliers, (v) => { config.labelOutliers = v; notify(false); })
            ]));
            if (config.showEllipse) {
                overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Ellipse Confidence Level' }),
                    buildSelect([
                        { value: '0.90', label: '90%' },
                        { value: '0.95', label: '95% (Default)' },
                        { value: '0.99', label: '99%' }
                    ], config.ellipseLevel, (val) => { config.ellipseLevel = parseFloat(val) || 0.95; notify(false); })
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
                        ], config.histYMode, (val) => { config.histYMode = val; notify(false); })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Binning Rule' }),
                        buildSelect([
                            { value: 'fd', label: 'Freedman-Diaconis' },
                            { value: 'scott', label: 'Scott' },
                            { value: 'sturges', label: 'Sturges' },
                            { value: 'sqrt', label: 'Square Root' },
                            { value: 'fixed', label: 'Custom Bin Count' }
                        ], config.binRule, (val) => { config.binRule = val; notify(true); })
                    ])
                ]));
                if (config.binRule === 'fixed') {
                    overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Number of Bins' }),
                        createEl('input', {
                            type: 'number', min: 2, max: 60, className: 'vtp-input',
                            value: config.customBins,
                            onInput: (e) => { config.customBins = Math.max(2, parseInt(e.target.value, 10) || 12); notify(false); }
                        })
                    ]));
                }
                overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('Normal Curve Overlay', config.overlayNormal, (v) => { config.overlayNormal = v; notify(false); }),
                    buildCheckbox('KDE Curve Overlay', config.overlayKde, (v) => { config.overlayKde = v; notify(false); }),
                    buildCheckbox('Frequency Polygon', config.overlayPolygon, (v) => { config.overlayPolygon = v; notify(false); }),
                    buildCheckbox('Rug Plot', config.showRug, (v) => { config.showRug = v; notify(false); })
                ]));
            }

            if (sub === 'kde' || sub === 'violin' || sub === 'raincloud' || (sub === 'histogram' && config.overlayKde)) {
                overlayNodes.push(createEl('div', { className: 'vtp-row' }, [
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'KDE Kernel' }),
                        buildSelect([
                            { value: 'gaussian', label: 'Gaussian (Silverman)' },
                            { value: 'epanechnikov', label: 'Epanechnikov' }
                        ], config.kdeKernel, (val) => { config.kdeKernel = val; notify(false); })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-label', textContent: 'Bandwidth Adjust (×h)' }),
                        createEl('input', {
                            type: 'number', min: 0.25, max: 3.0, step: 0.1, className: 'vtp-input',
                            value: config.kdeBwMult,
                            onInput: (e) => { config.kdeBwMult = Math.max(0.2, parseFloat(e.target.value) || 1.0); notify(false); }
                        })
                    ])
                ]));
            }

            if (sub === 'kde' || sub === 'ecdf') {
                overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('Normal Reference Curve', config.overlayNormal, (v) => { config.overlayNormal = v; notify(false); }),
                    sub === 'kde'
                        ? buildCheckbox('Rug Plot', config.showRug, (v) => { config.showRug = v; notify(false); })
                        : buildCheckbox('95% DKW Confidence Band', config.showCiBand !== false, (v) => { config.showCiBand = v; notify(false); })
                ]));
            }

            if (sub === 'boxplot' || sub === 'violin' || sub === 'raincloud') {
                overlayNodes.push(createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Quartile Algorithm' }),
                    buildSelect([
                        { value: 'r6', label: 'SPSS / Minitab (R Type 6)' },
                        { value: 'tukey', label: 'EViews / Tukey Hinges' },
                        { value: 'r7', label: 'R / Excel Default (Type 7)' }
                    ], config.quantileMethod, (val) => { config.quantileMethod = val; notify(false); })
                ]));
                overlayNodes.push(createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('Mean Marker (Diamond)', config.showMeanMarker, (v) => { config.showMeanMarker = v; notify(false); }),
                    ...(sub === 'boxplot' ? [
                        buildCheckbox('Notched Median CI', config.notchedBox, (v) => { config.notchedBox = v; notify(false); }),
                        buildCheckbox('Overlay Jittered Points', config.showJitter, (v) => { config.showJitter = v; notify(false); }),
                        buildCheckbox('Label Outliers (1.5×/3× IQR)', config.labelOutliers, (v) => { config.labelOutliers = v; notify(false); })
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
                        ], config.errorBarType, (val) => { config.errorBarType = val; notify(false); })
                    ]),
                    buildCheckbox('Connect Group Means', config.connectMeans, (v) => { config.connectMeans = v; notify(false); })
                ]));
            }

            if (sub === 'qq-pp') {
                overlayNodes.push(buildCheckbox('95% Pointwise Q-Q Envelope', config.showCiBand !== false, (v) => { config.showCiBand = v; notify(false); }));
            }
        }

        if (fam === 'time-trend' && sub !== 'seasonal-subseries' && sub !== 'panel-spaghetti') {
            overlayNodes.push(buildCheckbox('Tag IQR Outliers on Primary Series', config.labelOutliers, (v) => { config.labelOutliers = v; notify(false); }));
        }

        if (overlayNodes.length > 0) {
            root.appendChild(buildCard('4. Trend, Smoothing & Diagnostic Overlays', true, overlayNodes));
        }

        // =====================================================================
        // SECTION 5: AXES, REFERENCE LINES, SHADED BANDS & STYLING
        // =====================================================================
        const axisStyleNodes = [
            createEl('div', { className: 'vtp-check-grid' }, [
                buildCheckbox('Include Zero on Y', config.yIncludeZero, (v) => { config.yIncludeZero = v; notify(false); }),
                buildCheckbox('Log10 Y-Axis', config.yLogScale, (v) => { config.yLogScale = v; notify(false); }),
                ...(fam === 'xy-rel' ? [buildCheckbox('Log10 X-Axis', config.xLogScale, (v) => { config.xLogScale = v; notify(false); })] : []),
                buildCheckbox('Show Gridlines', config.showGrid, (v) => { config.showGrid = v; notify(false); }),
                buildCheckbox('Summary / Fit APA Table', config.showSummaryTable, (v) => { config.showSummaryTable = v; notify(false); })
            ]),
            createEl('div', { className: 'vtp-row' }, [
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Y-Axis Min (Auto)' }),
                    createEl('input', {
                        type: 'number', step: 'any', className: 'vtp-input', placeholder: 'Auto',
                        value: config.yMin,
                        onInput: (e) => { config.yMin = e.target.value; notify(false); }
                    })
                ]),
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Y-Axis Max (Auto)' }),
                    createEl('input', {
                        type: 'number', step: 'any', className: 'vtp-input', placeholder: 'Auto',
                        value: config.yMax,
                        onInput: (e) => { config.yMax = e.target.value; notify(false); }
                    })
                ])
            ]),
            createEl('div', { className: 'vtp-subbox' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Reference Lines' }),
                createEl('div', { className: 'vtp-check-grid' }, [
                    buildCheckbox('Zero Line (0)', config.refZero, (v) => { config.refZero = v; notify(false); }),
                    buildCheckbox('Mean Line', config.refMean, (v) => { config.refMean = v; notify(false); }),
                    buildCheckbox('Median Line', config.refMedian, (v) => { config.refMedian = v; notify(false); }),
                    buildCheckbox('±1 SD Lines', config.refSd1, (v) => { config.refSd1 = v; notify(false); }),
                    buildCheckbox('±2 SD Lines', config.refSd2, (v) => { config.refSd2 = v; notify(false); })
                ]),
                createEl('div', { className: 'vtp-field' }, [
                    createEl('span', { className: 'vtp-label', textContent: 'Custom Reference Y Value' }),
                    createEl('input', {
                        type: 'number', step: 'any', className: 'vtp-input', placeholder: 'Optional numeric threshold',
                        value: config.refCustomY,
                        onInput: (e) => { config.refCustomY = e.target.value; notify(false); }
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
                            value: config.shadeStart,
                            onInput: (e) => { config.shadeStart = e.target.value; notify(false); }
                        })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-hint', textContent: 'End (X or Row#)' }),
                        createEl('input', {
                            type: 'text', className: 'vtp-input', placeholder: 'e.g. 2021',
                            value: config.shadeEnd,
                            onInput: (e) => { config.shadeEnd = e.target.value; notify(false); }
                        })
                    ]),
                    createEl('div', { className: 'vtp-field' }, [
                        createEl('span', { className: 'vtp-hint', textContent: 'Band Label' }),
                        createEl('input', {
                            type: 'text', className: 'vtp-input', placeholder: 'Shock',
                            value: config.shadeLabel,
                            onInput: (e) => { config.shadeLabel = e.target.value; notify(false); }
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
                    config.palette,
                    (val) => { config.palette = val; notify(false); }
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
                ], config.legendPos, (val) => { config.legendPos = val; notify(false); })
            ]),
            createEl('div', { className: 'vtp-field' }, [
                createEl('span', { className: 'vtp-label', textContent: 'Aspect Ratio' }),
                buildSelect([
                    { value: 'standard', label: 'Standard' },
                    { value: 'wide', label: 'Wide (16:7)' },
                    { value: 'tall', label: 'Tall' },
                    { value: 'square', label: 'Square' }
                ], config.aspectPreset, (val) => { config.aspectPreset = val; notify(false); })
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

export function onVariableRenamed(config, oldName, newName) {
    if (!config) return config;
    if (Array.isArray(config.yVars)) {
        config.yVars = config.yVars.map((v) => (v === oldName ? newName : v));
    }
    if (Array.isArray(config.rightAxisVars)) {
        config.rightAxisVars = config.rightAxisVars.map((v) => (v === oldName ? newName : v));
    }
    for (const field of ['xVar', 'groupVar', 'facetVar', 'sizeVar']) {
        if (config[field] === oldName) config[field] = newName;
    }
    return config;
}

export function onDataMutated(config, dataContext) {
    if (!config) return config;
    const vars = extractVariablesFromSource(dataContext);
    if (!Array.isArray(vars)) return config;
    const existing = new Set(vars.map((v) => (typeof v === 'string' ? v : String(v.name ?? v.id ?? ''))));
    if (Array.isArray(config.yVars)) config.yVars = config.yVars.filter((v) => existing.has(v));
    if (Array.isArray(config.rightAxisVars)) config.rightAxisVars = config.rightAxisVars.filter((v) => existing.has(v));
    for (const field of ['xVar', 'groupVar', 'facetVar', 'sizeVar']) {
        if (config[field] && !existing.has(config[field])) config[field] = '';
    }
    return config;
}
