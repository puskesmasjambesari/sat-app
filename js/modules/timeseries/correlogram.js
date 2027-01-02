/**
 * correlogram.js — SAT Correlogram (ACF, PACF, Q-Stat, CCF & Panel) Module (v1.0.1)
 * ---------------------------------------------------------------------------------
 * Compact 2-Mode Custom Panel (EViews 13, SPSS, JASP, STATA, R & Python parity):
 *  - Mode 1: Time Series
 *      Defaults checked: Correlogram Table (ACF, PACF, Ljung-Box Q) + ACF/PACF SVG Plot
 *      Optional: Compare All Levels (Level, 1st & 2nd Diff + optional ln), Box-Pierce Q_BP,
 *                Bartlett MA(k-1) / Finite-Sample SE bands, White-Noise Portmanteau Summary
 *                & Bartlett Periodogram (STATA wntestb), Squared Series (McLeod-Li ARCH),
 *                Cross-Correlogram CCF (leads & lags), Seasonal Lag Highlight, EViews Layout,
 *                Trajectory Plot, Descriptives
 *  - Mode 2: Panel Data (Gap-Aware & Entity-Boundary-Safe)
 *      Defaults checked: Panel Correlogram Table (Within-Entity Demean) + ACF/PACF SVG Plot
 *      Optional: Two-Way / Overall Demean, Compare All Levels (+ optional ln),
 *                Entity-Clustered Robust SE & z-Stat, Cross-Section ACF Dispersion Summary,
 *                Panel Squared Series (ARCH), Panel CCF, EViews Side-by-Side Layout
 *
 * Revisions (v1.0.1):
 *  1. Automatic duplicate Time / Period Index detection notice in Time Series mode.
 *  2. Technical small-T within/two-way demeaning (-1/(T-1) Nickell effect) footnote on Panel Q tables.
 *  3. Unified transformation tags (Level/1st/2nd Diff, ln, Δs) across all table & chart titles.
 *
 * 100% Vanilla JS ES6+ (Web Worker safe; zero DOM access at top-level or inside run()).
 */

import {
  extractTimeSeries,
  prepareCommonSampleSeries,
  computeSeriesDescriptives
} from "./tsCore.js";

import { preparePanelSeries } from "./panelUnitRootCore.js";

import {
  computeDetailedCorrelogram,
  computeSquaredCorrelogram,
  computeWhiteNoiseSummary,
  computeCrossCorrelogram,
  computeMultiTransformCorrelograms,
  computePanelCorrelogram,
  computePanelSquaredCorrelogram,
  computePanelCrossCorrelogram
} from "./correlogramCore.js";

import {
  buildCorrelogramDetailedSvg,
  buildMultiTransformGridSvg,
  buildCcfSvg,
  buildPeriodogramSvg
} from "./correlogramPlots.js";

import { buildTimeSeriesLineSvg } from "./tsPlots.js";

/* ============================================================================
 * MODULE-LEVEL UI STATE (PRESERVED ACROSS rerender())
 * ========================================================================== */

const uiState = {
  selectedVars: new Set(),
  availScrollTop: 0,
  openSections: {
    spec: true,
    outputs: true,
    advanced: false
  }
};

/* ============================================================================
 * BADGE & FORMATTING HELPERS (SAT v3.0 STANDARD)
 * ========================================================================== */

function getMeasureBadgeSpec(v) {
  if (v.measure === "scale") {
    return { text: "Scale", bg: "#dbeafe", color: "#1d4ed8", border: "#93c5fd" };
  }
  if (v.measure === "ordinal") {
    return { text: "Ord", bg: "#ede9fe", color: "#6d28d9", border: "#c4b5fd" };
  }
  if ((v.uniqueCount ?? 0) <= 2) {
    return { text: "Nom", bg: "#dcfce7", color: "#15803d", border: "#86efac" };
  }
  return { text: "Mult", bg: "#fef3c7", color: "#b45309", border: "#fcd34d" };
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function numOrNull(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function safeId(str) {
  return String(str ?? "x").replace(/[^a-zA-Z0-9_]/g, "_");
}

function diffOrderFromOption(testIn) {
  if (testIn === "diff1") return 1;
  if (testIn === "diff2") return 2;
  return 0;
}

function diffLabelFromOption(testIn) {
  if (testIn === "diff1") return "1st Difference";
  if (testIn === "diff2") return "2nd Difference";
  return "Level";
}

function formatTransformSummary(c, isPanel = false) {
  const parts = [diffLabelFromOption(c.testIn)];
  if (c.logTransform) parts.push("ln");
  if (!isPanel && c.seasonalDiff && Number(c.seasonalPeriod) >= 2) {
    parts.push(`Δ${Math.floor(Number(c.seasonalPeriod))}`);
  }
  return parts.join(", ");
}

function seMethodLabel(m) {
  if (m === "bartlett") return "Bartlett MA(k-1) [SPSS]";
  if (m === "independence") return "Finite-Sample Independence [SPSS]";
  return "White Noise (±z/√T) [EViews/R]";
}

function demeanModeLabel(m) {
  if (m === "twoway") return "Two-Way Demean (Entity + Time)";
  if (m === "overall") return "Overall Mean";
  return "Within-Entity Demean";
}

function fmtAcfCell(val, sig) {
  if (!Number.isFinite(val)) return "—";
  return `${val.toFixed(3)}${sig ? "*" : ""}`;
}

/* ============================================================================
 * DEFAULT CONFIGURATION (STRICT EVIEWS / SPSS / JASP DEFAULTS)
 * ========================================================================== */

function getDefaultCorrelogramConfig() {
  return {
    mode: "timeseries",          // "timeseries" | "panel"

    // Variable Slots
    tsVars: [],
    tsTimeVar: null,
    panelEntityVar: null,
    panelTimeVar: null,
    panelVars: [],

    // Transformation & Lag Specification
    testIn: "level",             // "level" | "diff1" | "diff2"
    logTransform: false,
    seasonalDiff: false,
    seasonalPeriod: 4,
    useBalancedSample: false,
    customMaxLag: false,
    maxLagValue: 16,

    // Band & Display Settings
    seMethod: "white-noise",     // "white-noise" | "bartlett" | "independence"
    ciLevel: "95",               // "90" | "95" | "99"
    plotLayout: "stacked",       // "stacked" (R/Python/JASP) | "eviews" (Side-by-Side Horizontal)
    panelDemeanMode: "within",   // "within" | "twoway" | "overall"

    // Primary Outputs (Defaults checked: Table + ACF/PACF Plot)
    showCorrTable: true,
    showCorrPlot: true,

    // Value-Added Features (All unchecked by default)
    compareAllLevels: false,
    compareIncludeLog: false,
    showMultiGridPlot: false,
    includeBoxPierce: false,
    showWhiteNoiseSummary: false,
    showPeriodogramPlot: false,
    showSquaredCorr: false,
    showSquaredPlot: false,
    showCcf: false,
    showCcfPlot: false,
    highlightSeasonal: false,
    seasonalHighlightPeriod: 12,
    showTrajectoryPlot: false,
    showDescriptives: false,

    // Panel-Specific Value-Added Options (Unchecked by default)
    showPanelRobustSe: false,
    showPanelDispersion: false
  };
}

/* ============================================================================
 * UI MICRO-COMPONENTS
 * ========================================================================== */

function renderSection(secKey, title, bodyHtml) {
  const isOpen = uiState.openSections[secKey] !== false;
  return `
    <div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;margin-bottom:8px;overflow:hidden;">
      <button type="button" data-toggle-sec="${secKey}"
        style="width:100%;display:flex;align-items:center;justify-content:space-between;padding:7px 9px;background:#f8fafc;border:none;border-bottom:${isOpen ? "1px solid #e2e8f0" : "none"};cursor:pointer;text-align:left;">
        <span style="font-size:11.5px;font-weight:700;color:#1e293b;">${esc(title)}</span>
        <span style="font-size:11px;color:#64748b;font-weight:700;">${isOpen ? "▾" : "▸"}</span>
      </button>
      ${isOpen ? `<div style="padding:8px 9px;display:flex;flex-direction:column;gap:7px;">${bodyHtml}</div>` : ""}
    </div>`;
}

function renderCheckbox(key, label, checked, rerenderOnChange = false, indent = false) {
  return `
    <label style="display:flex;align-items:center;gap:6px;font-size:11.5px;color:#1e293b;cursor:pointer;${indent ? "padding-left:16px;" : ""}">
      <input type="checkbox" data-opt-chk="${key}" data-rerender="${rerenderOnChange ? "1" : "0"}" ${checked ? "checked" : ""}
        style="margin:0;cursor:pointer;accent-color:#1d4ed8;flex-shrink:0;">
      <span style="line-height:1.3;">${esc(label)}</span>
    </label>`;
}

function renderSelect(key, label, value, choices, rerenderOnChange = false, indent = false) {
  const optsHtml = choices.map((ch) =>
    `<option value="${esc(ch.value)}" ${String(ch.value) === String(value) ? "selected" : ""}>${esc(ch.label)}</option>`
  ).join("");
  return `
    <div style="display:flex;flex-direction:column;gap:3px;${indent ? "padding-left:16px;" : ""}">
      <label style="font-size:11px;font-weight:600;color:#475569;">${esc(label)}</label>
      <select data-opt-sel="${key}" data-rerender="${rerenderOnChange ? "1" : "0"}"
        style="width:100%;max-width:100%;min-width:0;box-sizing:border-box;padding:4px 6px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;background:#ffffff;color:#0f172a;overflow:hidden;text-overflow:ellipsis;">
        ${optsHtml}
      </select>
    </div>`;
}

function renderNumber(key, label, value, { min = "", max = "", step = "1", indent = false } = {}) {
  return `
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;${indent ? "padding-left:16px;" : ""}">
      <label style="font-size:11px;font-weight:600;color:#475569;">${esc(label)}</label>
      <input type="number" data-opt-num="${key}" value="${esc(value)}"
        ${min !== "" ? `min="${min}"` : ""} ${max !== "" ? `max="${max}"` : ""} step="${step}"
        style="width:80px;padding:3px 6px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;text-align:right;color:#0f172a;background:#ffffff;">
    </div>`;
}

/* ============================================================================
 * APA TABLE BUILDERS
 * ========================================================================== */

function buildUnivariateCorrTable(id, title, corr, includeBoxPierce) {
  const cols = [
    { key: "lag", label: "Lag", align: "right", format: "integer" },
    { key: "acf", label: "ACF", align: "right", format: "number", decimals: 4 },
    { key: "acfSe", label: "SE (ACF)", align: "right", format: "number", decimals: 4 },
    { key: "pacf", label: "PACF", align: "right", format: "number", decimals: 4 },
    { key: "qStat", label: "Ljung-Box Q", align: "right", format: "number", decimals: 3 },
    { key: "qP", label: "p", align: "right", format: "pvalue", decimals: 3 }
  ];
  if (includeBoxPierce) {
    cols.push(
      { key: "bpStat", label: "Box-Pierce Q", align: "right", format: "number", decimals: 3 },
      { key: "bpP", label: "p (BP)", align: "right", format: "pvalue", decimals: 3 }
    );
  }

  return {
    id,
    type: "table",
    title,
    columns: cols,
    rows: corr.rows.map((r) => {
      const obj = {
        lag: r.lag,
        acf: numOrNull(r.acf),
        acfSe: numOrNull(r.acfSe),
        pacf: numOrNull(r.pacf),
        qStat: numOrNull(r.qStat),
        qP: numOrNull(r.qPValue)
      };
      if (includeBoxPierce) {
        obj.bpStat = numOrNull(r.bpStat);
        obj.bpP = numOrNull(r.bpPValue);
      }
      return obj;
    }),
    footnotes: [
      `Note. T = ${corr.n}; Max lag = ${corr.maxLag}; SE method: ${seMethodLabel(corr.seMethod)}; ` +
      `${corr.ciLevel}% white-noise bound = ±${corr.ciBoundWhiteNoise.toFixed(4)} (PACF SE = ${corr.seWhiteNoise.toFixed(4)}).`
    ]
  };
}

function buildPanelCorrTable(id, title, pCorr, includeRobust, includeBoxPierce) {
  const cols = [
    { key: "lag", label: "Lag", align: "right", format: "integer" },
    { key: "pairs", label: "Pairs", align: "right", format: "integer" },
    { key: "acf", label: "Panel ACF", align: "right", format: "number", decimals: 4 },
    { key: "pacf", label: "Panel PACF", align: "right", format: "number", decimals: 4 }
  ];
  if (includeRobust) {
    cols.push(
      { key: "seCl", label: "Robust SE", align: "right", format: "number", decimals: 4 },
      { key: "zRob", label: "z (Cluster)", align: "right", format: "number", decimals: 3 },
      { key: "pRob", label: "p (Cluster)", align: "right", format: "pvalue", decimals: 3 }
    );
  }
  cols.push(
    { key: "qStat", label: "Panel Q (LB)", align: "right", format: "number", decimals: 3 },
    { key: "qP", label: "p", align: "right", format: "pvalue", decimals: 3 }
  );
  if (includeBoxPierce) {
    cols.push(
      { key: "bpStat", label: "Box-Pierce Q", align: "right", format: "number", decimals: 3 },
      { key: "bpP", label: "p (BP)", align: "right", format: "pvalue", decimals: 3 }
    );
  }

  const footnotes = [
    `Note. Gap-aware entity-boundary-safe Panel Correlogram. N = ${pCorr.nUnits} units; T range = ${pCorr.minT}–${pCorr.maxT} ` +
    `(${pCorr.isBalanced ? "Balanced" : "Unbalanced"}); Total obs = ${pCorr.n}; Demeaning: ${demeanModeLabel(pCorr.demeanMode)}; ` +
    `${pCorr.ciLevel}% pooled bound = ±${pCorr.ciBoundWhiteNoise.toFixed(4)}.` +
    (includeRobust ? " Cluster-robust SE computed via entity-level influence functions." : "")
  ];

  // Technical note on finite-T within/two-way demeaning (-1/(T-1) mechanical correlation)
  if ((pCorr.demeanMode === "within" || pCorr.demeanMode === "twoway") && pCorr.maxT <= 25) {
    const nickellApprox = (-1 / Math.max(2, pCorr.maxT - 1)).toFixed(3);
    footnotes.push(
      `Technical note (small-T demeaning): Within-entity / two-way demeaning introduces a finite-T mechanical correlation of ` +
      `approximately -1/(T-1) (≈ ${nickellApprox} at T = ${pCorr.maxT}), which can inflate pooled Ljung-Box / Box-Pierce Q statistics on short panels.`
    );
  }

  return {
    id,
    type: "table",
    title,
    columns: cols,
    rows: pCorr.rows.map((r) => {
      const obj = {
        lag: r.lag,
        pairs: r.pairs,
        acf: numOrNull(r.acf),
        pacf: numOrNull(r.pacf),
        qStat: numOrNull(r.qStat),
        qP: numOrNull(r.qPValue)
      };
      if (includeRobust) {
        obj.seCl = numOrNull(r.seCluster);
        obj.zRob = numOrNull(r.zRobust);
        obj.pRob = numOrNull(r.pRobust);
      }
      if (includeBoxPierce) {
        obj.bpStat = numOrNull(r.bpStat);
        obj.bpP = numOrNull(r.bpPValue);
      }
      return obj;
    }),
    footnotes
  };
}

function buildMultiTransformTable(id, title, panels, ciLevel, extraNote = "") {
  const valid = panels.filter((p) => p.ok && p.rows && p.rows.length > 0);
  if (valid.length === 0) return null;

  const maxLagsShown = Math.min(12, Math.max(...valid.map((p) => p.rows.length)));
  const cols = [{ key: "lag", label: "Lag", align: "right", format: "integer" }];
  valid.forEach((p, idx) => {
    cols.push(
      { key: `a_${idx}`, label: `${p.title} ACF`, align: "right", format: "text" },
      { key: `p_${idx}`, label: `${p.title} PACF`, align: "right", format: "text" }
    );
  });

  const rows = [];
  for (let k = 1; k <= maxLagsShown; k++) {
    const row = { lag: k };
    valid.forEach((p, idx) => {
      const r = p.rows[k - 1];
      row[`a_${idx}`] = r ? fmtAcfCell(r.acf, r.acfSignificant) : "—";
      row[`p_${idx}`] = r ? fmtAcfCell(r.pacf, r.pacfSignificant) : "—";
    });
    rows.push(row);
  }

  const footnotes = [
    `Note. Showing first ${maxLagsShown} lags side-by-side across transformations. Asterisk (*) denotes correlation exceeding the ${ciLevel}% confidence bound.`
  ];
  if (extraNote) footnotes.push(extraNote);

  return {
    id,
    type: "table",
    title,
    columns: cols,
    rows,
    footnotes
  };
}

function buildCcfTable(id, title, ccfRes) {
  return {
    id,
    type: "table",
    title,
    columns: [
      { key: "i", label: "Lag / Lead (i)", align: "right", format: "integer" },
      { key: "rLag", label: `Lag: Corr(${ccfRes.xName}_t, ${ccfRes.yName}_{t-i})`, align: "right", format: "number", decimals: 4 },
      { key: "rLead", label: `Lead: Corr(${ccfRes.xName}_t, ${ccfRes.yName}_{t+i})`, align: "right", format: "number", decimals: 4 }
    ],
    rows: ccfRes.eviewsPairedRows.map((r) => ({
      i: r.i,
      rLag: numOrNull(r.rLag),
      rLead: numOrNull(r.rLead)
    })),
    footnotes: [
      `Note. EViews paired cross-correlation layout. Common obs = ${ccfRes.n}${ccfRes.nUnits ? ` (${ccfRes.nUnits} units)` : ""}; ` +
      `${ccfRes.ciLevel}% white-noise bound = ±${ccfRes.bound.toFixed(4)}. ` +
      `Portmanteau Q (Lags 1..${ccfRes.maxLag}) = ${ccfRes.qLag.stat.toFixed(3)} (p = ${ccfRes.qLag.pValue < 0.001 ? "< .001" : ccfRes.qLag.pValue.toFixed(3)}); ` +
      `Q (Leads 1..${ccfRes.maxLag}) = ${ccfRes.qLead.stat.toFixed(3)} (p = ${ccfRes.qLead.pValue < 0.001 ? "< .001" : ccfRes.qLead.pValue.toFixed(3)}).`
    ]
  };
}

/* ============================================================================
 * SAT MODULE EXPORT
 * ========================================================================== */

export default {
  meta: {
    id: "correlogram",
    name: "Correlogram (ACF & PACF)",
    category: "timeseries",
    engine: "js-worker",
    requiresData: true,
    version: "1.0.1",
    customPanel: true
  },

  slots: [],
  options: [],

  getDefaultCustomConfig: getDefaultCorrelogramConfig,

  onVariableRenamed(config, oldName, newName) {
    const c = config.custom;
    if (!c) return;
    c.tsVars = (c.tsVars || []).map((v) => (v === oldName ? newName : v));
    if (c.tsTimeVar === oldName) c.tsTimeVar = newName;
    if (c.panelEntityVar === oldName) c.panelEntityVar = newName;
    if (c.panelTimeVar === oldName) c.panelTimeVar = newName;
    c.panelVars = (c.panelVars || []).map((v) => (v === oldName ? newName : v));
    if (uiState.selectedVars.has(oldName)) {
      uiState.selectedVars.delete(oldName);
      uiState.selectedVars.add(newName);
    }
  },

  onDataMutated(config, variables) {
    const c = config.custom;
    if (!c) return;
    const varMap = new Map((variables || []).map((v) => [v.name, v]));
    const isScale = (name) => varMap.has(name) && varMap.get(name).measure === "scale";

    c.tsVars = (c.tsVars || []).filter(isScale);
    if (c.tsTimeVar && !varMap.has(c.tsTimeVar)) c.tsTimeVar = null;
    if (c.panelEntityVar && !varMap.has(c.panelEntityVar)) c.panelEntityVar = null;
    if (c.panelTimeVar && !varMap.has(c.panelTimeVar)) c.panelTimeVar = null;
    c.panelVars = (c.panelVars || []).filter(isScale);

    for (const s of Array.from(uiState.selectedVars)) {
      if (!varMap.has(s)) uiState.selectedVars.delete(s);
    }
  },

  renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast }) {
    if (!config.custom) config.custom = getDefaultCorrelogramConfig();
    const defaults = getDefaultCorrelogramConfig();
    for (const k of Object.keys(defaults)) {
      if (config.custom[k] === undefined) config.custom[k] = defaults[k];
    }
    const c = config.custom;
    const varMap = new Map((variables || []).map((v) => [v.name, v]));
    const isPanel = c.mode === "panel";

    const assigned = new Set();
    if (isPanel) {
      if (c.panelEntityVar) assigned.add(c.panelEntityVar);
      if (c.panelTimeVar) assigned.add(c.panelTimeVar);
      (c.panelVars || []).forEach((v) => assigned.add(v));
    } else {
      if (c.tsTimeVar) assigned.add(c.tsTimeVar);
      (c.tsVars || []).forEach((v) => assigned.add(v));
    }

    const availableVars = (variables || []).filter((v) => !assigned.has(v.name));
    for (const s of Array.from(uiState.selectedVars)) {
      if (assigned.has(s) || !varMap.has(s)) uiState.selectedVars.delete(s);
    }

    const selList = Array.from(uiState.selectedVars);
    const selCount = selList.length;
    const selScale = selList.filter((name) => varMap.get(name)?.measure === "scale");
    const activeSeriesCount = isPanel ? (c.panelVars || []).length : (c.tsVars || []).length;

    const renderBadge = (v) => {
      const b = getMeasureBadgeSpec(v);
      return `<span style="display:inline-block;font-size:10px;font-weight:700;padding:1px 5px;border-radius:4px;background:${b.bg};color:${b.color};border:1px solid ${b.border};flex-shrink:0;">${b.text}</span>`;
    };

    const renderChip = (varName, slotKey) => {
      const v = varMap.get(varName) || { name: varName, measure: "scale", uniqueCount: 0 };
      return `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;padding:4px 7px;background:#ffffff;border:1px solid #cbd5e1;border-radius:5px;font-size:12px;">
          <span style="display:flex;align-items:center;gap:6px;min-width:0;overflow:hidden;">
            ${renderBadge(v)}
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#0f172a;font-weight:500;">${esc(varName)}</span>
          </span>
          <button type="button" data-remove-slot="${slotKey}" data-remove-var="${esc(varName)}"
            style="border:none;background:transparent;color:#94a3b8;cursor:pointer;font-size:14px;line-height:1;padding:0 2px;" title="Remove">&times;</button>
        </div>`;
    };

    const renderSlotBox = (slotKey, title, hint, items, canAdd, isMultiple) => {
      const content = items.length > 0
        ? `<div style="display:flex;flex-direction:column;gap:4px;">${items.map((n) => renderChip(n, slotKey)).join("")}</div>`
        : `<div style="font-size:11px;color:#94a3b8;font-style:italic;padding:5px 2px;">${esc(hint)}</div>`;
      return `
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;padding:7px 8px;margin-bottom:7px;">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;">
            <span style="font-size:11.5px;font-weight:700;color:#1e293b;">${esc(title)}</span>
            <button type="button" data-add-slot="${slotKey}" ${canAdd ? "" : "disabled"}
              style="font-size:11px;font-weight:600;padding:2px 8px;border-radius:4px;border:1px solid ${canAdd ? "#2563eb" : "#cbd5e1"};background:${canAdd ? "#eff6ff" : "#f1f5f9"};color:${canAdd ? "#1d4ed8" : "#94a3b8"};cursor:${canAdd ? "pointer" : "not-allowed"};">
              + Add${isMultiple && selScale.length > 1 ? ` (${selScale.length})` : ""}
            </button>
          </div>
          ${content}
        </div>`;
    };

    const modeBtn = (active) =>
      `flex:1;padding:6px 8px;font-size:11.5px;font-weight:700;border-radius:5px;cursor:pointer;border:1px solid ${active ? "#1d4ed8" : "#cbd5e1"};background:${active ? "#1d4ed8" : "#ffffff"};color:${active ? "#ffffff" : "#334155"};`;

    const availRowsHtml = availableVars.length > 0
      ? availableVars.map((v) => {
          const checked = uiState.selectedVars.has(v.name);
          return `
            <label style="display:flex;align-items:center;gap:6px;padding:4px 6px;border-bottom:1px solid #f1f5f9;cursor:pointer;background:${checked ? "#eff6ff" : "transparent"};font-size:12px;">
              <input type="checkbox" data-avail-chk="${esc(v.name)}" ${checked ? "checked" : ""} style="margin:0;cursor:pointer;accent-color:#1d4ed8;flex-shrink:0;">
              ${renderBadge(v)}
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#0f172a;">${esc(v.name)}</span>
            </label>`;
        }).join("")
      : `<div style="padding:9px;font-size:11.5px;color:#94a3b8;text-align:center;">All variables assigned</div>`;

    const slotsHtml = isPanel
      ? [
          renderSlotBox("panelEntityVar", "Entity / Cross-Section ID (Required)", "Check 1 variable and click + Add", c.panelEntityVar ? [c.panelEntityVar] : [], selCount === 1 && !c.panelEntityVar, false),
          renderSlotBox("panelTimeVar", "Time / Period ID (Required)", "Check 1 time index variable and click + Add", c.panelTimeVar ? [c.panelTimeVar] : [], selCount === 1 && !c.panelTimeVar, false),
          renderSlotBox("panelVars", "Panel Series (Scale, Required)", "Check 1 or more Scale variables and click + Add", c.panelVars || [], selScale.length > 0, true)
        ].join("")
      : [
          renderSlotBox("tsVars", "Series to Analyze (Scale, Required)", "Check 1 or more Scale variables and click + Add", c.tsVars || [], selScale.length > 0, true),
          renderSlotBox("tsTimeVar", "Time / Period Index (Optional)", "Leave empty to preserve row order, or add 1 time column", c.tsTimeVar ? [c.tsTimeVar] : [], selCount === 1 && !c.tsTimeVar, false)
        ].join("");

    const specSection = renderSection("spec", "1. Correlogram of & Lag Specification", [
      renderSelect("testIn", "Correlogram of (EViews)", c.testIn, [
        { value: "level", label: "Level" },
        { value: "diff1", label: "1st difference" },
        { value: "diff2", label: "2nd difference" }
      ]),
      renderCheckbox("logTransform", "Natural log transformation (ln)", c.logTransform),
      !isPanel ? renderCheckbox("seasonalDiff", "Seasonal difference (Δs)", c.seasonalDiff, true) : "",
      !isPanel && c.seasonalDiff ? renderNumber("seasonalPeriod", "Seasonal period (s)", c.seasonalPeriod, { min: 2, max: 24, indent: true }) : "",
      isPanel ? renderSelect("panelDemeanMode", "Panel demeaning method", c.panelDemeanMode, [
        { value: "within", label: "Within-Entity Demean (Default)" },
        { value: "twoway", label: "Two-Way Demean (Entity + Time)" },
        { value: "overall", label: "Overall Mean (Pooled)" }
      ]) : "",
      renderCheckbox("useBalancedSample", "Use balanced common sample", c.useBalancedSample),
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("customMaxLag", "Specify lags to include (default: Auto)", c.customMaxLag, true),
      c.customMaxLag ? renderNumber("maxLagValue", "Lags to include", c.maxLagValue, { min: 1, max: 60, indent: true }) : "",
      renderSelect("ciLevel", "Confidence band level", c.ciLevel, [
        { value: "95", label: "95% (Default)" },
        { value: "90", label: "90%" },
        { value: "99", label: "99%" }
      ]),
      !isPanel ? renderSelect("seMethod", "ACF standard error method", c.seMethod, [
        { value: "white-noise", label: "White Noise ±z/√T (EViews / R / Python)" },
        { value: "bartlett", label: "Bartlett MA(k-1) Approximation (SPSS)" },
        { value: "independence", label: "Finite-Sample Independence (SPSS)" }
      ]) : ""
    ].join(""));

    const outputSection = renderSection("outputs", "2. Tables, Plots & Multi-Level Comparison", [
      renderCheckbox("showCorrTable", "Correlogram table (ACF, PACF, Ljung-Box Q)", c.showCorrTable),
      renderCheckbox("showCorrPlot", "ACF & PACF correlogram plot (SVG)", c.showCorrPlot, true),
      c.showCorrPlot ? renderSelect("plotLayout", "Plot layout style", c.plotLayout, [
        { value: "stacked", label: "Stacked Vertical (R / Python / JASP)" },
        { value: "eviews", label: "Side-by-Side Horizontal (EViews)" }
      ], false, true) : "",
      !isPanel && c.showCorrPlot ? renderCheckbox("highlightSeasonal", "Highlight seasonal lags (SARIMA)", c.highlightSeasonal, true, true) : "",
      !isPanel && c.showCorrPlot && c.highlightSeasonal
        ? renderNumber("seasonalHighlightPeriod", "Seasonal cycle (s)", c.seasonalHighlightPeriod, { min: 2, max: 24, indent: true })
        : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("compareAllLevels", "Compare all levels (Level, 1st & 2nd Diff)", c.compareAllLevels, true),
      c.compareAllLevels ? renderCheckbox("compareIncludeLog", "Include ln(Series) variants (6-way matrix)", c.compareIncludeLog, false, true) : "",
      c.compareAllLevels ? renderCheckbox("showMultiGridPlot", "Multi-panel comparison grid plots (SVG)", c.showMultiGridPlot, false, true) : ""
    ].join(""));

    const advSection = renderSection("advanced", "3. Advanced Diagnostics (STATA / SPSS / EViews)", [
      renderCheckbox("includeBoxPierce", "Add Box-Pierce Q statistic column", c.includeBoxPierce),
      !isPanel ? renderCheckbox("showWhiteNoiseSummary", "White-Noise Summary (LB, BP, McLeod-Li, Bartlett B)", c.showWhiteNoiseSummary, true) : "",
      !isPanel && c.showWhiteNoiseSummary ? renderCheckbox("showPeriodogramPlot", "Bartlett cumulative periodogram plot (SVG)", c.showPeriodogramPlot, false, true) : "",
      renderCheckbox("showSquaredCorr", "Correlogram of squared series (ARCH / McLeod-Li)", c.showSquaredCorr, true),
      c.showSquaredCorr ? renderCheckbox("showSquaredPlot", "Squared-series ACF/PACF plot (SVG)", c.showSquaredPlot, false, true) : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      activeSeriesCount >= 2
        ? renderCheckbox("showCcf", "Cross-Correlogram / CCF (Leads & Lags)", c.showCcf, true)
        : `<div style="font-size:10.5px;color:#94a3b8;font-style:italic;">Add ≥ 2 series to unlock Cross-Correlogram (CCF).</div>`,
      activeSeriesCount >= 2 && c.showCcf
        ? renderCheckbox("showCcfPlot", "Cross-Correlogram lead-lag plot (SVG)", c.showCcfPlot, false, true)
        : "",
      isPanel ? `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>` : "",
      isPanel ? renderCheckbox("showPanelRobustSe", "Entity-clustered robust SE & z-test for Panel ACF", c.showPanelRobustSe) : "",
      isPanel ? renderCheckbox("showPanelDispersion", "Cross-section ACF dispersion summary (Mean/SD/Min/Max)", c.showPanelDispersion) : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      !isPanel ? renderCheckbox("showTrajectoryPlot", "Time series trajectory plot (SVG)", c.showTrajectoryPlot) : "",
      renderCheckbox("showDescriptives", "Descriptive statistics of analyzed series", c.showDescriptives)
    ].join(""));

    mountEl.innerHTML = `
      <div style="margin-bottom:8px;">
        <div style="font-size:10.5px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:4px;">Data Structure Mode</div>
        <div style="display:flex;gap:6px;">
          <button type="button" data-mode-switch="timeseries" style="${modeBtn(!isPanel)}">Time Series</button>
          <button type="button" data-mode-switch="panel" style="${modeBtn(isPanel)}">Panel Data</button>
        </div>
      </div>

      <div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;margin-bottom:8px;overflow:hidden;">
        <div style="display:flex;align-items:center;justify-content:space-between;padding:6px 8px;background:#f8fafc;border-bottom:1px solid #e2e8f0;">
          <span style="font-size:11.5px;font-weight:700;color:#1e293b;">Available Variables</span>
          <span style="display:flex;align-items:center;gap:6px;">
            <span style="font-size:11px;color:#2563eb;font-weight:600;">${selCount} selected</span>
            <button type="button" data-clear-sel="1" ${selCount === 0 ? "disabled" : ""}
              style="font-size:10.5px;padding:1px 6px;border-radius:4px;border:1px solid #cbd5e1;background:#ffffff;color:${selCount === 0 ? "#94a3b8" : "#475569"};cursor:${selCount === 0 ? "default" : "pointer"};">Clear</button>
          </span>
        </div>
        <div data-avail-list="1" style="max-height:150px;overflow-y:auto;">${availRowsHtml}</div>
      </div>

      ${slotsHtml}
      ${specSection}
      ${outputSection}
      ${advSection}
    `;

    const availListEl = mountEl.querySelector("[data-avail-list]");
    if (availListEl) {
      availListEl.scrollTop = uiState.availScrollTop;
      availListEl.addEventListener("scroll", () => {
        uiState.availScrollTop = availListEl.scrollTop;
      });
    }

    mountEl.querySelectorAll("[data-mode-switch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = btn.getAttribute("data-mode-switch");
        if (c.mode !== next) {
          c.mode = next;
          uiState.selectedVars.clear();
          clearErrors?.();
          rerender();
        }
      });
    });

    mountEl.querySelectorAll("[data-toggle-sec]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.getAttribute("data-toggle-sec");
        uiState.openSections[k] = uiState.openSections[k] === false;
        rerender();
      });
    });

    mountEl.querySelectorAll("[data-avail-chk]").forEach((chk) => {
      chk.addEventListener("change", () => {
        const vName = chk.getAttribute("data-avail-chk");
        if (chk.checked) uiState.selectedVars.add(vName);
        else uiState.selectedVars.delete(vName);
        rerender();
      });
    });

    const clrBtn = mountEl.querySelector("[data-clear-sel]");
    if (clrBtn) {
      clrBtn.addEventListener("click", () => {
        uiState.selectedVars.clear();
        rerender();
      });
    }

    mountEl.querySelectorAll("[data-add-slot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const slotKey = btn.getAttribute("data-add-slot");
        const checked = Array.from(uiState.selectedVars);
        if (checked.length === 0) return;

        if (slotKey === "tsVars" || slotKey === "panelVars") {
          const onlyScale = checked.filter((n) => varMap.get(n)?.measure === "scale");
          if (onlyScale.length === 0) {
            toast?.("Only Scale (numeric) variables can be added to Series.", "warning");
            return;
          }
          const target = slotKey === "tsVars" ? (c.tsVars = c.tsVars || []) : (c.panelVars = c.panelVars || []);
          onlyScale.forEach((n) => {
            if (!target.includes(n)) target.push(n);
            uiState.selectedVars.delete(n);
          });
        } else {
          const chosen = checked[0];
          c[slotKey] = chosen;
          uiState.selectedVars.delete(chosen);
        }
        clearErrors?.();
        rerender();
      });
    });

    mountEl.querySelectorAll("[data-remove-slot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const slotKey = btn.getAttribute("data-remove-slot");
        const vName = btn.getAttribute("data-remove-var");
        if (slotKey === "tsVars" || slotKey === "panelVars") {
          c[slotKey] = (c[slotKey] || []).filter((n) => n !== vName);
        } else if (c[slotKey] === vName) {
          c[slotKey] = null;
        }
        clearErrors?.();
        rerender();
      });
    });

    mountEl.querySelectorAll("[data-opt-chk]").forEach((el) => {
      el.addEventListener("change", () => {
        const k = el.getAttribute("data-opt-chk");
        c[k] = el.checked;
        clearErrors?.();
        if (el.getAttribute("data-rerender") === "1") rerender();
      });
    });

    mountEl.querySelectorAll("[data-opt-sel]").forEach((el) => {
      el.addEventListener("change", () => {
        const k = el.getAttribute("data-opt-sel");
        c[k] = el.value;
        clearErrors?.();
        if (el.getAttribute("data-rerender") === "1") rerender();
      });
    });

    mountEl.querySelectorAll("[data-opt-num]").forEach((el) => {
      el.addEventListener("change", () => {
        const k = el.getAttribute("data-opt-num");
        const val = Number(el.value);
        if (Number.isFinite(val)) c[k] = val;
        clearErrors?.();
      });
    });
  },

  /* ==========================================================================
   * VALIDATION
   * ======================================================================== */

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const c = { ...getDefaultCorrelogramConfig(), ...(config.custom || {}) };
    const isPanel = c.mode === "panel";

    if (isPanel) {
      if (!c.panelEntityVar) errors.push("Assign an 'Entity / Cross-Section ID' variable.");
      if (!c.panelTimeVar) errors.push("Assign a 'Time / Period ID' variable.");
      if (c.panelEntityVar && c.panelTimeVar && c.panelEntityVar === c.panelTimeVar) {
        errors.push("Entity ID and Time ID must be distinct variables.");
      }
      if ((c.panelVars || []).length === 0) {
        errors.push("Select at least one Scale variable in 'Panel Series'.");
      }
      if (c.showCcf && (c.panelVars || []).length < 2) {
        warnings.push("Cross-Correlogram (CCF) requires at least 2 panel series; it will be skipped.");
      }
    } else {
      if ((c.tsVars || []).length === 0) {
        errors.push("Select at least one Scale variable in 'Series to Analyze'.");
      }
      if (c.showCcf && (c.tsVars || []).length < 2) {
        warnings.push("Cross-Correlogram (CCF) requires at least 2 series; it will be skipped.");
      }
    }

    const anyOut = c.showCorrTable || c.showCorrPlot || c.compareAllLevels ||
      c.showWhiteNoiseSummary || c.showSquaredCorr || c.showCcf ||
      c.showTrajectoryPlot || c.showDescriptives || c.showPanelDispersion;
    if (!anyOut) {
      errors.push("Enable at least one table or plot output option.");
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  /* ==========================================================================
   * EXECUTION (100% WORKER-SAFE VANILLA JS)
   * ======================================================================== */

  async run(dataContext, config, runtime) {
    const c = { ...getDefaultCorrelogramConfig(), ...(config.custom || {}) };
    const isPanel = c.mode === "panel";
    const diffOrder = diffOrderFromOption(c.testIn);
    const maxLag = c.customMaxLag ? Number(c.maxLagValue) : null;
    const ciLevel = Number(c.ciLevel) || 95;
    const seMethod = c.seMethod || "white-noise";
    const plotLayout = c.plotLayout === "eviews" ? "eviews" : "stacked";
    const seasHighlight = Boolean(c.highlightSeasonal);
    const seasCycle = seasHighlight ? Number(c.seasonalHighlightPeriod) || 12 : (c.seasonalDiff ? Number(c.seasonalPeriod) || 4 : 0);
    const transformTag = formatTransformSummary(c, isPanel);

    const blocks = [];
    let totalUsed = 0;
    let totalExcluded = 0;

    /* ------------------------------------------------------------------------
     * MODE 1: TIME SERIES CORRELOGRAM
     * ---------------------------------------------------------------------- */
    if (!isPanel) {
      const varNames = c.tsVars || [];
      runtime?.reportProgress?.("Extracting time series...");

      // UX safeguard: detect duplicate Time / Period Index values (e.g., stacked panel data in TS mode)
      if (c.tsTimeVar) {
        const tCol = dataContext.getColumn(c.tsTimeVar) || [];
        const seen = new Set();
        let dupCount = 0;
        for (let i = 0; i < tCol.length; i++) {
          const raw = tCol[i];
          if (raw === null || raw === undefined || raw === "") continue;
          const key = String(raw).trim();
          if (seen.has(key)) dupCount++;
          else seen.add(key);
        }
        if (dupCount > 0) {
          blocks.push({
            id: "ntc_dup_time_id",
            type: "notice",
            level: "warning",
            message: `Time / Period Index '${c.tsTimeVar}' contains ${dupCount} duplicate period value(s) (${seen.size} unique periods across ${seen.size + dupCount} rows). Sorting by duplicated timestamps interleaves cross-sections; switch to Panel Data mode for panel datasets.`
          });
        }
      }

      const commonPack = (c.useBalancedSample || (c.showCcf && varNames.length >= 2))
        ? prepareCommonSampleSeries(dataContext, varNames, {
            timeVar: c.tsTimeVar || null,
            logTransform: Boolean(c.logTransform),
            seasonalDiff: Boolean(c.seasonalDiff),
            seasonalPeriod: Number(c.seasonalPeriod) || 4,
            diffOrder
          })
        : null;

      const seriesList = varNames.map((vName) =>
        c.useBalancedSample && commonPack
          ? commonPack.seriesMap[vName]
          : extractTimeSeries(dataContext, vName, {
              timeVar: c.tsTimeVar || null,
              logTransform: Boolean(c.logTransform),
              seasonalDiff: Boolean(c.seasonalDiff),
              seasonalPeriod: Number(c.seasonalPeriod) || 4,
              diffOrder
            })
      );

      totalUsed = seriesList.length > 0 ? Math.max(...seriesList.map((s) => s.nUsed)) : 0;
      totalExcluded = seriesList.length > 0 ? Math.max(...seriesList.map((s) => s.nExcluded)) : 0;

      for (const s of seriesList) {
        if (s.hasInternalGaps) {
          blocks.push({ id: `ntc_gap_${safeId(s.name)}`, type: "notice", level: "warning", message: `${s.name}: ${s.internalMissing} internal missing observation(s) removed prior to lag calculation.` });
        }
        if (c.logTransform && s.nonPositiveForLog > 0) {
          blocks.push({ id: `ntc_log_${safeId(s.name)}`, type: "notice", level: "warning", message: `${s.name}: ${s.nonPositiveForLog} non-positive value(s) excluded under natural log transformation.` });
        }
      }

      // Optional Descriptives
      if (c.showDescriptives) {
        blocks.push({
          id: "tbl_corr_ts_desc",
          type: "table",
          title: `Descriptive Statistics (${transformTag})`,
          columns: [
            { key: "series", label: "Series", align: "left", format: "text" },
            { key: "n", label: "T", align: "right", format: "integer" },
            { key: "mean", label: "Mean", align: "right", format: "number", decimals: 4 },
            { key: "sd", label: "SD", align: "right", format: "number", decimals: 4 },
            { key: "min", label: "Min", align: "right", format: "number", decimals: 4 },
            { key: "max", label: "Max", align: "right", format: "number", decimals: 4 },
            { key: "skew", label: "Skewness", align: "right", format: "number", decimals: 3 },
            { key: "kurt", label: "Kurtosis", align: "right", format: "number", decimals: 3 },
            { key: "jb", label: "Jarque-Bera", align: "right", format: "number", decimals: 3 },
            { key: "jbP", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: seriesList.map((s) => {
            const d = computeSeriesDescriptives(s.values);
            return { series: s.name, n: d.n, mean: numOrNull(d.mean), sd: numOrNull(d.sd), min: numOrNull(d.min), max: numOrNull(d.max), skew: numOrNull(d.skewness), kurt: numOrNull(d.kurtosis), jb: numOrNull(d.jbStat), jbP: numOrNull(d.jbPValue) };
          }),
          footnotes: ["Note. Raw kurtosis reported (Normal = 3.000)."]
        });
      }

      const wnRows = [];
      const wnPlots = [];

      for (let idx = 0; idx < seriesList.length; idx++) {
        const s = seriesList[idx];
        const sid = safeId(s.name);
        const tag = `${s.name} (${transformTag})`;
        runtime?.reportProgress?.(`Computing correlogram for ${s.name} (${idx + 1}/${seriesList.length})...`);

        if (c.showCorrTable || c.showCorrPlot) {
          const corr = computeDetailedCorrelogram(s.values, {
            maxLag,
            seMethod,
            ciLevel,
            seasonalPeriod: seasCycle
          });
          if (corr.ok) {
            if (c.showCorrTable) {
              blocks.push(buildUnivariateCorrTable(`tbl_corr_${sid}`, `Correlogram — ${tag}`, corr, Boolean(c.includeBoxPierce)));
            }
            if (c.showCorrPlot) {
              const svg = buildCorrelogramDetailedSvg(corr, {
                title: `Correlogram (ACF & PACF) — ${tag}`,
                layout: plotLayout,
                highlightSeasonal: seasHighlight
              });
              if (svg) {
                blocks.push({
                  id: `plt_corr_${sid}`,
                  type: "chart",
                  title: `Correlogram Plot — ${tag}`,
                  renderType: "svg",
                  svg,
                  footnotes: [`Note. ${seMethodLabel(seMethod)}; ${ciLevel}% confidence bounds.`]
                });
              }
            }
          } else {
            blocks.push({ id: `err_corr_${sid}`, type: "notice", level: "warning", message: `${s.name}: ${corr.error}` });
          }
        }

        if (c.showTrajectoryPlot && s.values.length >= 2) {
          const svg = buildTimeSeriesLineSvg(s.values, {
            labels: s.labels,
            title: `Time Series Trajectory — ${tag}`,
            yLabel: c.logTransform ? `ln(${s.name})` : s.name
          });
          if (svg) {
            blocks.push({
              id: `plt_traj_${sid}`,
              type: "chart",
              title: `Time Series Trajectory — ${tag}`,
              renderType: "svg",
              svg,
              footnotes: [`Note. T = ${s.nUsed} observations (${transformTag}).`]
            });
          }
        }

        if (c.compareAllLevels) {
          const rawPack = extractTimeSeries(dataContext, s.name, {
            timeVar: c.tsTimeVar || null,
            logTransform: false,
            seasonalDiff: false,
            diffOrder: 0
          });
          const multiPanels = computeMultiTransformCorrelograms(rawPack.levelValues, {
            includeLog: Boolean(c.compareIncludeLog),
            seasonalDiff: Boolean(c.seasonalDiff),
            seasonalPeriod: Number(c.seasonalPeriod) || 4,
            maxLag,
            seMethod,
            ciLevel
          });

          const warnPanels = multiPanels.filter((p) => !p.ok && p.error);
          warnPanels.forEach((wp, wIdx) => {
            blocks.push({ id: `ntc_mt_${sid}_${wIdx}`, type: "notice", level: "warning", message: `${s.name}: ${wp.error}` });
          });

          const mtTitleSuffix = c.seasonalDiff && Number(c.seasonalPeriod) >= 2
            ? ` (Seasonal Diff Δ${Math.floor(Number(c.seasonalPeriod))})`
            : "";
          const mtExtraNote = c.seasonalDiff && Number(c.seasonalPeriod) >= 2
            ? `Seasonal differencing (Δ${Math.floor(Number(c.seasonalPeriod))}) applied prior to Level, 1st, and 2nd regular differences.`
            : "";

          const mtTbl = buildMultiTransformTable(
            `tbl_mt_${sid}`,
            `Multi-Level Correlogram Comparison — ${s.name}${mtTitleSuffix}`,
            multiPanels,
            ciLevel,
            mtExtraNote
          );
          if (mtTbl) blocks.push(mtTbl);

          if (c.showMultiGridPlot) {
            const svgAcf = buildMultiTransformGridSvg(multiPanels, {
              title: `Transformation Comparison — ${s.name}${mtTitleSuffix}`,
              metric: "acf",
              highlightSeasonal: seasHighlight
            });
            if (svgAcf) {
              blocks.push({
                id: `plt_mt_acf_${sid}`,
                type: "chart",
                title: `Multi-Level ACF Comparison — ${s.name}${mtTitleSuffix}`,
                renderType: "svg",
                svg: svgAcf,
                footnotes: [`Note. ACF across Level, 1st Difference, and 2nd Difference${c.compareIncludeLog ? " (Original & ln)" : ""}${mtTitleSuffix}.`]
              });
            }
            const svgPacf = buildMultiTransformGridSvg(multiPanels, {
              title: `Transformation Comparison — ${s.name}${mtTitleSuffix}`,
              metric: "pacf",
              highlightSeasonal: seasHighlight
            });
            if (svgPacf) {
              blocks.push({
                id: `plt_mt_pacf_${sid}`,
                type: "chart",
                title: `Multi-Level PACF Comparison — ${s.name}${mtTitleSuffix}`,
                renderType: "svg",
                svg: svgPacf,
                footnotes: [`Note. PACF across Level, 1st Difference, and 2nd Difference${c.compareIncludeLog ? " (Original & ln)" : ""}${mtTitleSuffix}.`]
              });
            }
          }
        }

        if (c.showWhiteNoiseSummary) {
          const wn = computeWhiteNoiseSummary(s.values, { maxLag, seMethod, ciLevel });
          if (wn.ok) {
            wnRows.push({
              series: s.name,
              maxLag: wn.maxLag,
              lbQ: numOrNull(wn.ljungBox?.stat),
              lbP: numOrNull(wn.ljungBox?.pValue),
              bpQ: numOrNull(wn.boxPierce?.stat),
              bpP: numOrNull(wn.boxPierce?.pValue),
              mlQ: numOrNull(wn.mcleodLi?.stat),
              mlP: numOrNull(wn.mcleodLi?.pValue),
              bartB: numOrNull(wn.bartlett?.bStat),
              bartP: numOrNull(wn.bartlett?.pValue)
            });
            if (c.showPeriodogramPlot && wn.bartlett?.ok) {
              const svg = buildPeriodogramSvg(wn.bartlett, { title: `Bartlett's Cumulative Periodogram — ${tag}` });
              if (svg) {
                wnPlots.push({
                  id: `plt_per_${sid}`,
                  type: "chart",
                  title: `Bartlett's Cumulative Periodogram — ${tag}`,
                  renderType: "svg",
                  svg,
                  footnotes: [`Note. STATA wntestb parity: B = ${wn.bartlett.bStat.toFixed(3)} (p = ${wn.bartlett.pValue < 0.001 ? "< .001" : wn.bartlett.pValue.toFixed(3)}), Fourier frequencies q = ${wn.bartlett.nFrequencies}.`]
                });
              }
            }
          }
        }

        if (c.showSquaredCorr) {
          const sq = computeSquaredCorrelogram(s.values, { maxLag, seMethod, ciLevel, seasonalPeriod: seasCycle });
          if (sq.ok) {
            blocks.push(buildUnivariateCorrTable(`tbl_sq_${sid}`, `Correlogram of Squared Series (McLeod-Li / ARCH) — ${tag}`, sq, Boolean(c.includeBoxPierce)));
            if (c.showSquaredPlot) {
              const svg = buildCorrelogramDetailedSvg(sq, {
                title: `Squared Series Correlogram (ARCH) — ${tag}`,
                layout: plotLayout,
                highlightSeasonal: seasHighlight
              });
              if (svg) {
                blocks.push({
                  id: `plt_sq_${sid}`,
                  type: "chart",
                  title: `Squared Series Correlogram Plot — ${tag}`,
                  renderType: "svg",
                  svg,
                  footnotes: ["Note. Autocorrelations of centered squared observations (y_t - mean)^2 for volatility clustering / ARCH diagnostics."]
                });
              }
            }
          }
        }
      }

      if (wnRows.length > 0) {
        blocks.push({
          id: "tbl_wn_summary",
          type: "table",
          title: `White-Noise Portmanteau & Spectral Summary (${transformTag})`,
          columns: [
            { key: "series", label: "Series", align: "left", format: "text" },
            { key: "maxLag", label: "Lags", align: "right", format: "integer" },
            { key: "lbQ", label: "Ljung-Box Q", align: "right", format: "number", decimals: 3 },
            { key: "lbP", label: "p (LB)", align: "right", format: "pvalue", decimals: 3 },
            { key: "bpQ", label: "Box-Pierce Q", align: "right", format: "number", decimals: 3 },
            { key: "bpP", label: "p (BP)", align: "right", format: "pvalue", decimals: 3 },
            { key: "mlQ", label: "McLeod-Li Q²", align: "right", format: "number", decimals: 3 },
            { key: "mlP", label: "p (ARCH)", align: "right", format: "pvalue", decimals: 3 },
            { key: "bartB", label: "Bartlett B", align: "right", format: "number", decimals: 3 },
            { key: "bartP", label: "p (B)", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: wnRows,
          footnotes: [
            `Note. Specification: ${transformTag}. H0: Series is white noise (no serial correlation for LB/BP/Bartlett B; no ARCH effects for McLeod-Li Q²). Bartlett's B follows Kolmogorov-Smirnov cumulative periodogram distribution (STATA wntestb).`
          ]
        });
        blocks.push(...wnPlots);
      }

      if (c.showCcf && varNames.length >= 2 && commonPack) {
        let pairCount = 0;
        const maxPairs = 6;
        for (let i = 0; i < varNames.length && pairCount < maxPairs; i++) {
          for (let j = i + 1; j < varNames.length && pairCount < maxPairs; j++) {
            const sx = commonPack.seriesMap[varNames[i]];
            const sy = commonPack.seriesMap[varNames[j]];
            const ccf = computeCrossCorrelogram(sx.values, sy.values, {
              xName: sx.name,
              yName: sy.name,
              maxLag,
              ciLevel
            });
            pairCount++;
            if (ccf.ok) {
              const pid = `${safeId(sx.name)}_${safeId(sy.name)}`;
              blocks.push(buildCcfTable(`tbl_ccf_${pid}`, `Cross-Correlogram (CCF): ${sx.name} vs ${sy.name} (${transformTag})`, ccf));
              if (c.showCcfPlot) {
                const svg = buildCcfSvg(ccf, { title: `Cross-Correlogram: Corr(${sx.name}_t, ${sy.name}_{t+k}) — ${transformTag}` });
                if (svg) {
                  blocks.push({
                    id: `plt_ccf_${pid}`,
                    type: "chart",
                    title: `Cross-Correlogram Plot: ${sx.name} vs ${sy.name} (${transformTag})`,
                    renderType: "svg",
                    svg,
                    footnotes: [`Note. Common balanced sample T = ${ccf.n}; ${ciLevel}% white-noise confidence band = ±${ccf.bound.toFixed(4)}.`]
                  });
                }
              }
            }
          }
        }
        const totalPossible = (varNames.length * (varNames.length - 1)) / 2;
        if (totalPossible > maxPairs) {
          blocks.push({
            id: "ntc_ccf_cap",
            type: "notice",
            level: "info",
            message: `Displayed the first ${maxPairs} of ${totalPossible} variable pairs for Cross-Correlogram (CCF).`
          });
        }
      }

      return {
        title: "Correlogram Analysis (Time Series)",
        subtitle: `${transformTag} | ${varNames.length} series`,
        meta: { nUsed: totalUsed, nExcluded: totalExcluded },
        blocks
      };
    }

    /* ------------------------------------------------------------------------
     * MODE 2: ADVANCE GAP-AWARE PANEL CORRELOGRAM
     * ---------------------------------------------------------------------- */
    const panelVars = c.panelVars || [];
    const demeanMode = c.panelDemeanMode || "within";
    const builtPanels = [];

    for (let idx = 0; idx < panelVars.length; idx++) {
      const vName = panelVars[idx];
      const sid = safeId(vName);
      const tag = `${vName} (${transformTag})`;
      runtime?.reportProgress?.(`Computing gap-aware Panel Correlogram for ${vName} (${idx + 1}/${panelVars.length})...`);

      const panel = preparePanelSeries(dataContext, c.panelEntityVar, c.panelTimeVar, vName, {
        useBalancedSample: Boolean(c.useBalancedSample),
        logTransform: Boolean(c.logTransform),
        diffOrder
      });
      builtPanels.push(panel);

      totalUsed = Math.max(totalUsed, panel.totalObs);
      totalExcluded = Math.max(totalExcluded, panel.excludedRows);

      if (panel.N < 2 || panel.maxT < 4) {
        blocks.push({ id: `err_pcorr_${sid}`, type: "notice", level: "error", message: `${vName}: Requires at least 2 cross-sections and T >= 4 periods.` });
        continue;
      }

      if (c.showDescriptives) {
        const allVals = panel.units.flatMap((u) => u.values);
        const d = computeSeriesDescriptives(allVals);
        blocks.push({
          id: `tbl_pcorr_desc_${sid}`,
          type: "table",
          title: `Panel Series Summary — ${tag}`,
          columns: [
            { key: "series", label: "Series", align: "left", format: "text" },
            { key: "N", label: "N (Units)", align: "right", format: "integer" },
            { key: "tRange", label: "T Range", align: "right", format: "text" },
            { key: "obs", label: "Total Obs", align: "right", format: "integer" },
            { key: "mean", label: "Mean", align: "right", format: "number", decimals: 4 },
            { key: "sd", label: "SD", align: "right", format: "number", decimals: 4 },
            { key: "min", label: "Min", align: "right", format: "number", decimals: 4 },
            { key: "max", label: "Max", align: "right", format: "number", decimals: 4 }
          ],
          rows: [{
            series: vName,
            N: panel.N,
            tRange: panel.minT === panel.maxT ? `${panel.minT} (Balanced)` : `${panel.minT}–${panel.maxT} (Unbalanced)`,
            obs: panel.totalObs,
            mean: numOrNull(d.mean),
            sd: numOrNull(d.sd),
            min: numOrNull(d.min),
            max: numOrNull(d.max)
          }],
          footnotes: [`Note. Entity ID: ${c.panelEntityVar}; Time ID: ${c.panelTimeVar}.`]
        });
      }

      const pCorr = computePanelCorrelogram(panel, {
        maxLag,
        demeanMode,
        ciLevel,
        includeDispersion: Boolean(c.showPanelDispersion)
      });

      if (pCorr.ok) {
        if (c.showCorrTable) {
          blocks.push(buildPanelCorrTable(
            `tbl_pcorr_${sid}`,
            `Panel Correlogram — ${tag}`,
            pCorr,
            Boolean(c.showPanelRobustSe),
            Boolean(c.includeBoxPierce)
          ));
        }

        if (c.showCorrPlot) {
          const svg = buildCorrelogramDetailedSvg(pCorr, {
            title: `Panel Correlogram (ACF & PACF) — ${tag}`,
            layout: plotLayout,
            highlightSeasonal: false
          });
          if (svg) {
            blocks.push({
              id: `plt_pcorr_${sid}`,
              type: "chart",
              title: `Panel Correlogram Plot — ${tag}`,
              renderType: "svg",
              svg,
              footnotes: [`Note. Gap-aware panel correlogram (${demeanModeLabel(demeanMode)}); ${ciLevel}% pooled confidence bounds.`]
            });
          }
        }

        if (c.showPanelDispersion && pCorr.dispersionRows.length > 0) {
          blocks.push({
            id: `tbl_pdisp_${sid}`,
            type: "table",
            title: `Cross-Section ACF Dispersion Summary — ${tag}`,
            columns: [
              { key: "lag", label: "Lag", align: "right", format: "integer" },
              { key: "nUnits", label: "Units", align: "right", format: "integer" },
              { key: "mean", label: "Mean r_i", align: "right", format: "number", decimals: 4 },
              { key: "sd", label: "SD(r_i)", align: "right", format: "number", decimals: 4 },
              { key: "min", label: "Min", align: "right", format: "number", decimals: 4 },
              { key: "median", label: "Median", align: "right", format: "number", decimals: 4 },
              { key: "max", label: "Max", align: "right", format: "number", decimals: 4 },
              { key: "pctSig", label: "% Sig.", align: "right", format: "percent", decimals: 1 }
            ],
            rows: pCorr.dispersionRows.map((r) => ({
              lag: r.lag,
              nUnits: r.nUnits,
              mean: numOrNull(r.mean),
              sd: numOrNull(r.sd),
              min: numOrNull(r.min),
              median: numOrNull(r.median),
              max: numOrNull(r.max),
              pctSig: numOrNull(r.pctSig)
            })),
            footnotes: [
              `Note. Distribution of entity-specific autocorrelations r_i(k) across cross-sections with >= 3 lag pairs. % Sig. denotes share of units exceeding ±z/√T_i at ${ciLevel}% confidence.`
            ]
          });
        }
      } else {
        blocks.push({ id: `err_pcorr_run_${sid}`, type: "notice", level: "warning", message: `${vName}: ${pCorr.error}` });
      }

      if (c.compareAllLevels) {
        const scales = [{ key: "raw", label: "Original", log: false }];
        if (c.compareIncludeLog) scales.push({ key: "ln", label: "ln(Series)", log: true });
        const dLevels = [
          { order: 0, label: "Level" },
          { order: 1, label: "1st Difference" },
          { order: 2, label: "2nd Difference" }
        ];
        const multiPanels = [];
        for (const sc of scales) {
          for (const dl of dLevels) {
            const pSub = preparePanelSeries(dataContext, c.panelEntityVar, c.panelTimeVar, vName, {
              useBalancedSample: Boolean(c.useBalancedSample),
              logTransform: sc.log,
              diffOrder: dl.order
            });
            const res = computePanelCorrelogram(pSub, { maxLag, demeanMode, ciLevel });
            multiPanels.push({
              title: c.compareIncludeLog ? `${sc.label} — ${dl.label}` : dl.label,
              ...res
            });
          }
        }
        const mtTbl = buildMultiTransformTable(
          `tbl_pmt_${sid}`,
          `Panel Multi-Level Correlogram Comparison — ${vName}`,
          multiPanels,
          ciLevel,
          `Demeaning method: ${demeanModeLabel(demeanMode)}.`
        );
        if (mtTbl) blocks.push(mtTbl);

        if (c.showMultiGridPlot) {
          const svgAcf = buildMultiTransformGridSvg(multiPanels, { title: `Panel Multi-Level Comparison — ${vName}`, metric: "acf" });
          if (svgAcf) blocks.push({ id: `plt_pmt_acf_${sid}`, type: "chart", title: `Panel Multi-Level ACF — ${vName}`, renderType: "svg", svg: svgAcf, footnotes: [`Note. Demeaning: ${demeanModeLabel(demeanMode)}.`] });
          const svgPacf = buildMultiTransformGridSvg(multiPanels, { title: `Panel Multi-Level Comparison — ${vName}`, metric: "pacf" });
          if (svgPacf) blocks.push({ id: `plt_pmt_pacf_${sid}`, type: "chart", title: `Panel Multi-Level PACF — ${vName}`, renderType: "svg", svg: svgPacf, footnotes: [`Note. Demeaning: ${demeanModeLabel(demeanMode)}.`] });
        }
      }

      if (c.showSquaredCorr) {
        const pSq = computePanelSquaredCorrelogram(panel, { maxLag, demeanMode, ciLevel });
        if (pSq.ok) {
          blocks.push(buildPanelCorrTable(`tbl_psq_${sid}`, `Panel Squared-Series Correlogram (ARCH) — ${tag}`, pSq, Boolean(c.showPanelRobustSe), Boolean(c.includeBoxPierce)));
          if (c.showSquaredPlot) {
            const svg = buildCorrelogramDetailedSvg(pSq, { title: `Panel Squared-Series Correlogram (ARCH) — ${tag}`, layout: plotLayout });
            if (svg) blocks.push({ id: `plt_psq_${sid}`, type: "chart", title: `Panel Squared-Series Plot — ${tag}`, renderType: "svg", svg, footnotes: ["Note. Autocorrelations of demeaned squared panel observations."] });
          }
        }
      }
    }

    if (c.showCcf && builtPanels.length >= 2) {
      let pairCount = 0;
      const maxPairs = 6;
      for (let i = 0; i < builtPanels.length && pairCount < maxPairs; i++) {
        for (let j = i + 1; j < builtPanels.length && pairCount < maxPairs; j++) {
          const pCcf = computePanelCrossCorrelogram(builtPanels[i], builtPanels[j], {
            maxLag,
            demeanMode,
            ciLevel
          });
          pairCount++;
          if (pCcf.ok) {
            const pid = `${safeId(pCcf.xName)}_${safeId(pCcf.yName)}`;
            blocks.push(buildCcfTable(`tbl_pccf_${pid}`, `Panel Cross-Correlogram (CCF): ${pCcf.xName} vs ${pCcf.yName} (${transformTag})`, pCcf));
            if (c.showCcfPlot) {
              const svg = buildCcfSvg(pCcf, { title: `Panel Cross-Correlogram: Corr(${pCcf.xName}_it, ${pCcf.yName}_{i,t+k}) — ${transformTag}` });
              if (svg) {
                blocks.push({
                  id: `plt_pccf_${pid}`,
                  type: "chart",
                  title: `Panel Cross-Correlogram Plot: ${pCcf.xName} vs ${pCcf.yName} (${transformTag})`,
                  renderType: "svg",
                  svg,
                  footnotes: [`Note. Gap-aware Panel CCF (${demeanModeLabel(demeanMode)}); N = ${pCcf.nUnits} units, obs = ${pCcf.n}.`]
                });
              }
            }
          }
        }
      }
    }

    return {
      title: "Panel Correlogram Analysis",
      subtitle: `${transformTag} | ${demeanModeLabel(demeanMode)} | Entity: ${c.panelEntityVar}, Time: ${c.panelTimeVar}`,
      meta: { nUsed: totalUsed, nExcluded: totalExcluded },
      blocks
    };
  }
};
