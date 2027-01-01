/**
 * stationarityPanel.js — EViews 13 Hierarchical Custom Panel UI for SAT Stationarity
 * ----------------------------------------------------------------------------------
 * Level 1 (Data Structure):
 *   - Time Series
 *   - Panel Data
 * Level 2 (Test Category):
 *   - Time Series -> Standard Unit Root | Breakpoint Unit Root | Seasonal Unit Root (HEGY)
 *   - Panel Data  -> Cross-Sectionally Independent (1st Gen) | Cross-Sectionally Dependent (2nd Gen)
 *
 * Strictly hides irrelevant options per sub-mode while preserving all state inside
 * `config.custom` (100% compatible with SAT Edit Analysis, Reset, and computeWorker.js).
 * Zero DOM access at top-level (Web Worker import-safe).
 */

const uiState = {
  selectedVars: new Set(),
  availScrollTop: 0,
  openSections: {
    spec: true,
    tests: true,
    lagLrv: false,
    panic: true,
    output: false
  }
};

/* ============================================================================
 * BADGE & HTML HELPERS (SAT v2.5 STANDARD)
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

/* ============================================================================
 * DEFAULT CUSTOM CONFIGURATION (STRICT EVIEWS 13 & USER-CONFIRMED DEFAULTS)
 * ========================================================================== */

export function getDefaultStationarityConfig() {
  return {
    // Level 1 & Level 2 Mode Selectors
    mode: "timeseries",          // "timeseries" | "panel"
    tsSubMode: "standard",       // "standard" | "breakpoint" | "seasonal"
    panelSubMode: "independent", // "independent" | "dependent"

    // Variable Slots
    tsVars: [],
    tsTimeVar: null,
    panelEntityVar: null,
    panelTimeVar: null,
    panelVars: [],

    // Common Transformation & Specification
    testIn: "level",             // "level" | "diff1" | "diff2"
    deterministic: "constant",   // "constant" | "trend" | "none"
    logTransform: false,
    seasonalDiff: false,
    seasonalPeriod: 4,
    useBalancedSample: false,

    // Time Series -> Standard Unit Root (Defaults: ADF + PP + KPSS)
    runAdf: true,
    runPp: true,
    runKpss: true,
    runDfGls: false,
    runErsPt: false,
    runNgPerron: false,
    runVarianceRatio: false,
    vrPeriods: "2,4,8,16",
    vrUnbiased: true,
    runAllLevels: false,
    runGroupSummary: false,

    // Time Series -> Breakpoint Unit Root (EViews 13 defaults)
    breakType: "io",             // "io" | "ao"
    trendSpec: "constant",       // "constant" (Intercept only) | "trend" (Trend & Intercept)
    breakSpec: "intercept",      // "intercept" | "trend" | "both"
    breakSelection: "min-t",     // "min-t" | "max-abs-break-t" | "max-f"
    breakTrim: 0.05,             // EViews default 0.05 (0.15 for classical Zivot-Andrews)

    // Time Series -> Seasonal Unit Root (HEGY)
    hegyPeriod: "4",             // "4" | "12"
    hegyDet: "constant+seasonal",

    // Panel -> 1st-Gen Cross-Sectionally Independent (Defaults: CSD + LLC + IPS + ADF-F + PP-F)
    runPanelCsd: true,
    csdBasis: "adf-residuals",   // "adf-residuals" | "series"
    runPanelLlc: true,
    runPanelIps: true,
    runPanelAdfFisher: true,
    runPanelPpFisher: true,
    runPanelBreitung: false,
    breitungRobust: false,
    runPanelHadri: false,
    panelDemean: false,

    // Panel -> 2nd-Gen Cross-Sectionally Dependent (Defaults: CSD + Pesaran CIPS; PANIC optional)
    runPanelCips: true,
    runPanelPanic: false,
    cipsLagSelection: "sic",     // "sic" | "aic" | "hqic" | "fixed"
    cipsCustomMaxLag: false,
    cipsMaxLagValue: 2,
    cipsFixedLagValue: 1,

    // Bai & Ng PANIC Settings (EViews 13 Dialog Parity)
    panicAdfLagSel: "aic",       // "aic" | "sic" | "hqic" | "fixed"
    panicAdfMaxLag: 2,
    panicFactorMethod: "bai-ng", // "bai-ng" | "ahn-horenstein" | "fixed"
    panicFactorCriterion: "average",
    panicMaxFactorsMode: "schwert", // "schwert" | "fixed"
    panicMaxFactorsFixed: 4,
    panicTimeDemean: false,
    panicCrossDemean: false,
    panicTimeStandardize: false,
    panicCrossStandardize: false,
    panicMqType: "mqc",          // "mqc" | "mqf"
    panicMqLagSel: "aic",
    panicMqMaxLag: 2,
    panicRunMc: false,
    panicMcReps: 500,
    panicMcLen: 250,
    panicMcSeed: 12345,

    // Shared Lag Length & Spectral LRV Settings
    lagSelection: "sic",         // "sic" | "aic" | "hqic" | "maic" | "msic" | "mhqic" | "tstat" | "fixed"
    customMaxLag: false,
    maxLagValue: 4,
    fixedLagValue: 0,
    lagSampleMode: "common",     // "common" (EViews/statsmodels default) | "available"
    kernel: "bartlett",          // "bartlett" | "parzen" | "qs"
    bandwidthMethod: "newey-west", // "newey-west" | "newey-west-fixed" | "andrews" | "fixed"
    fixedBandwidth: 2,
    prewhiten: false,
    spectralArMethod: "ar-gls",  // "ar-gls" | "kernel"

    // Diagnostics, Detail Tables & SVG Plots (all unchecked by default)
    showDescriptives: false,
    showAuxEquations: false,
    showResidualDiag: false,
    bgLagOrder: 2,
    archLagOrder: 1,
    showCorrelogram: false,
    correlogramMaxLag: 16,
    showIntermediate: false,
    plotSeries: false,
    plotCorrelogram: false,
    plotBreakpoint: false,
    plotPanelDist: false
  };
}

export function onStationarityVariableRenamed(config, oldName, newName) {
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
}

export function onStationarityDataMutated(config, variables) {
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
}

/* ============================================================================
 * MICRO-COMPONENT RENDERERS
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
        style="width:82px;padding:3px 6px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;text-align:right;color:#0f172a;background:#ffffff;">
    </div>`;
}

/* ============================================================================
 * CONTEXTUAL OPTION BUILDERS PER EVIEWS 13 SUB-MODE
 * ========================================================================== */

function buildContextualOptionsHtml(c) {
  const sections = [];
  const isPanel = c.mode === "panel";
  const tsSub = c.tsSubMode || "standard";
  const pSub = c.panelSubMode || "independent";

  // --------------------------------------------------------------------------
  // A. TIME SERIES -> STANDARD UNIT ROOT
  // --------------------------------------------------------------------------
  if (!isPanel && tsSub === "standard") {
    sections.push(renderSection("spec", "1. Series & Equation Specification", [
      renderSelect("testIn", "Test for unit root in", c.testIn, [
        { value: "level", label: "Level" },
        { value: "diff1", label: "1st difference" },
        { value: "diff2", label: "2nd difference" }
      ]),
      renderSelect("deterministic", "Include in test equation", c.deterministic, [
        { value: "constant", label: "Intercept (Constant)" },
        { value: "trend", label: "Trend and Intercept" },
        { value: "none", label: "None" }
      ]),
      renderCheckbox("logTransform", "Natural log transformation (ln)", c.logTransform),
      renderCheckbox("seasonalDiff", "Seasonal difference (Δs)", c.seasonalDiff, true),
      c.seasonalDiff ? renderNumber("seasonalPeriod", "Seasonal period (s)", c.seasonalPeriod, { min: 2, max: 24, indent: true }) : "",
      renderCheckbox("useBalancedSample", "Use balanced common sample", c.useBalancedSample)
    ].join("")));

    const hasMulti = (c.tsVars || []).length >= 2;
    sections.push(renderSection("tests", "2. Unit Root & Stationarity Tests", [
      renderCheckbox("runAdf", "Augmented Dickey-Fuller (ADF)", c.runAdf),
      renderCheckbox("runPp", "Phillips-Perron (PP)", c.runPp),
      renderCheckbox("runKpss", "KPSS (H0: Stationary)", c.runKpss),
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("runDfGls", "ERS DF-GLS (Elliott-Rothenberg-Stock)", c.runDfGls),
      renderCheckbox("runErsPt", "ERS Point-Optimal (P_T)", c.runErsPt, true),
      renderCheckbox("runNgPerron", "Ng-Perron (MZa, MZt, MSB, MPT)", c.runNgPerron, true),
      renderCheckbox("runVarianceRatio", "Variance Ratio (Lo-MacKinlay / Chow-Denning)", c.runVarianceRatio, true),
      c.runVarianceRatio ? renderSelect("vrPeriods", "Holding periods (q)", c.vrPeriods, [
        { value: "2,4,8,16", label: "2, 4, 8, 16 (EViews default)" },
        { value: "2,4,8", label: "2, 4, 8" },
        { value: "2,4,6,8,12", label: "2, 4, 6, 8, 12" },
        { value: "2,5,10,20", label: "2, 5, 10, 20" }
      ], false, true) : "",
      c.runVarianceRatio ? renderCheckbox("vrUnbiased", "Unbiased variance estimator", c.vrUnbiased, false, true) : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("runAllLevels", "All-Levels Summary Matrix (Level, 1st & 2nd Diff)", c.runAllLevels),
      hasMulti
        ? renderCheckbox("runGroupSummary", "Group Unit Root Summary (EViews Group)", c.runGroupSummary)
        : `<div style="font-size:10.5px;color:#94a3b8;font-style:italic;">Add ≥ 2 series to unlock EViews Group Unit Root Summary.</div>`
    ].join("")));

    sections.push(renderSection("lagLrv", "3. Lag Length & Spectral (LRV) Options", [
      renderSelect("lagSelection", "Lag selection criterion", c.lagSelection, [
        { value: "sic", label: "Schwarz info criterion (SIC/BIC)" },
        { value: "aic", label: "Akaike info criterion (AIC)" },
        { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
        { value: "maic", label: "Modified AIC (Ng-Perron MAIC)" },
        { value: "msic", label: "Modified SIC (Ng-Perron MSIC)" },
        { value: "mhqic", label: "Modified HQIC (Ng-Perron MHQIC)" },
        { value: "tstat", label: "Sequential t-statistic (10%)" },
        { value: "fixed", label: "User specified (Fixed lag)" }
      ], true),
      c.lagSelection === "fixed"
        ? renderNumber("fixedLagValue", "Fixed lag length", c.fixedLagValue, { min: 0, max: 36, indent: true })
        : renderCheckbox("customMaxLag", "Override automatic Schwert max lag", c.customMaxLag, true),
      c.lagSelection !== "fixed" && c.customMaxLag
        ? renderNumber("maxLagValue", "Maximum lag length", c.maxLagValue, { min: 0, max: 36, indent: true })
        : "",
      c.lagSelection !== "fixed"
        ? renderSelect("lagSampleMode", "Lag selection sample", c.lagSampleMode, [
            { value: "common", label: "Common sample (EViews / statsmodels)" },
            { value: "available", label: "Available sample" }
          ])
        : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderSelect("kernel", "Spectral kernel (PP / KPSS / Group)", c.kernel, [
        { value: "bartlett", label: "Bartlett (Newey-West)" },
        { value: "parzen", label: "Parzen" },
        { value: "qs", label: "Quadratic Spectral (QS)" }
      ]),
      renderSelect("bandwidthMethod", "Bandwidth selection", c.bandwidthMethod, [
        { value: "newey-west", label: "Newey-West automatic" },
        { value: "newey-west-fixed", label: "Newey-West fixed" },
        { value: "andrews", label: "Andrews automatic" },
        { value: "fixed", label: "User specified" }
      ], true),
      c.bandwidthMethod === "fixed"
        ? renderNumber("fixedBandwidth", "User-specified bandwidth", c.fixedBandwidth, { min: 0, max: 50, indent: true })
        : "",
      renderCheckbox("prewhiten", "AR(1) Prewhitening (Andrews-Monahan)", c.prewhiten),
      (c.runErsPt || c.runNgPerron)
        ? renderSelect("spectralArMethod", "ERS / Ng-Perron spectral LRV", c.spectralArMethod, [
            { value: "ar-gls", label: "AR GLS-detrended (EViews default)" },
            { value: "kernel", label: "Non-parametric Kernel LRV" }
          ])
        : ""
    ].join("")));

    sections.push(renderSection("output", "4. Diagnostics, Detail Tables & Plots", [
      renderCheckbox("showDescriptives", "Descriptive statistics of tested series", c.showDescriptives),
      renderCheckbox("showAuxEquations", "Auxiliary test regression equations", c.showAuxEquations),
      renderCheckbox("showResidualDiag", "ADF residual diagnostics (BG-LM, ARCH-LM, JB)", c.showResidualDiag, true),
      c.showResidualDiag ? renderNumber("bgLagOrder", "Breusch-Godfrey lag order", c.bgLagOrder, { min: 1, max: 12, indent: true }) : "",
      c.showResidualDiag ? renderNumber("archLagOrder", "ARCH-LM lag order", c.archLagOrder, { min: 1, max: 12, indent: true }) : "",
      renderCheckbox("showCorrelogram", "Correlogram table (ACF, PACF, Ljung-Box Q)", c.showCorrelogram, true),
      c.showCorrelogram ? renderNumber("correlogramMaxLag", "Correlogram max lags", c.correlogramMaxLag, { min: 4, max: 36, indent: true }) : "",
      hasMulti && c.runGroupSummary ? renderCheckbox("showIntermediate", "Intermediate Group results per series", c.showIntermediate) : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("plotSeries", "Time series trajectory plot (SVG)", c.plotSeries),
      renderCheckbox("plotCorrelogram", "ACF & PACF correlogram plot (SVG)", c.plotCorrelogram)
    ].join("")));
  }

  // --------------------------------------------------------------------------
  // B. TIME SERIES -> BREAKPOINT UNIT ROOT (EVIEWS 13 PARITY)
  // --------------------------------------------------------------------------
  else if (!isPanel && tsSub === "breakpoint") {
    const breakChoices = c.trendSpec === "trend"
      ? [
          { value: "intercept", label: "Intercept only (Model A)" },
          { value: "trend", label: "Trend only (Model B)" },
          { value: "both", label: "Trend and Intercept (Model C)" }
        ]
      : [{ value: "intercept", label: "Intercept only (Vogelsang 1993)" }];

    sections.push(renderSection("spec", "1. Breakpoint Specification (EViews 13)", [
      renderSelect("testIn", "Test for unit root in", c.testIn, [
        { value: "level", label: "Level" },
        { value: "diff1", label: "1st difference" },
        { value: "diff2", label: "2nd difference" }
      ]),
      renderSelect("breakType", "Break type", c.breakType, [
        { value: "io", label: "Innovational Outlier (IO — EViews / Zivot-Andrews)" },
        { value: "ao", label: "Additive Outlier (AO — Perron-Vogelsang)" }
      ]),
      renderSelect("trendSpec", "Trend specification", c.trendSpec, [
        { value: "constant", label: "Intercept only (No Trend)" },
        { value: "trend", label: "Trend and Intercept" }
      ], true),
      renderSelect("breakSpec", "Break specification", c.trendSpec === "constant" ? "intercept" : c.breakSpec, breakChoices),
      renderSelect("breakSelection", "Break date selection", c.breakSelection, [
        { value: "min-t", label: "Minimize Dickey-Fuller t-statistic" },
        { value: "max-abs-break-t", label: "Maximize |Break t-statistic|" },
        { value: "max-f", label: "Maximize Break F-statistic" }
      ]),
      renderNumber("breakTrim", "Trimming fraction", c.breakTrim, { min: 0.03, max: 0.25, step: "0.01" }),
      renderCheckbox("logTransform", "Natural log transformation (ln)", c.logTransform)
    ].join("")));

    sections.push(renderSection("lagLrv", "2. Lag Length Selection", [
      renderSelect("lagSelection", "Lag selection criterion", ["sic", "aic", "hqic", "tstat", "fixed"].includes(c.lagSelection) ? c.lagSelection : "sic", [
        { value: "sic", label: "Schwarz info criterion (SIC)" },
        { value: "aic", label: "Akaike info criterion (AIC)" },
        { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
        { value: "tstat", label: "Sequential t-statistic (10%)" },
        { value: "fixed", label: "User specified (Fixed lag)" }
      ], true),
      c.lagSelection === "fixed"
        ? renderNumber("fixedLagValue", "Fixed lag length", c.fixedLagValue, { min: 0, max: 24, indent: true })
        : renderCheckbox("customMaxLag", "Override automatic Schwert max lag", c.customMaxLag, true),
      c.lagSelection !== "fixed" && c.customMaxLag
        ? renderNumber("maxLagValue", "Maximum lag length", c.maxLagValue, { min: 0, max: 24, indent: true })
        : ""
    ].join("")));

    sections.push(renderSection("output", "3. Detail Tables & Plots", [
      renderCheckbox("showAuxEquations", "Breakpoint auxiliary test equation", c.showAuxEquations),
      renderCheckbox("plotSeries", "Time series plot with break marker (SVG)", c.plotSeries),
      renderCheckbox("plotBreakpoint", "Breakpoint sequential t-statistic plot (SVG)", c.plotBreakpoint)
    ].join("")));
  }

  // --------------------------------------------------------------------------
  // C. TIME SERIES -> SEASONAL UNIT ROOT (HEGY)
  // --------------------------------------------------------------------------
  else if (!isPanel && tsSub === "seasonal") {
    sections.push(renderSection("spec", "1. HEGY Seasonal Specification", [
      renderSelect("hegyPeriod", "Seasonal frequency", c.hegyPeriod, [
        { value: "4", label: "Quarterly (s = 4 — HEGY 1990)" },
        { value: "12", label: "Monthly (s = 12 — Beaulieu-Miron 1993)" }
      ]),
      renderSelect("hegyDet", "Deterministic terms", c.hegyDet, [
        { value: "constant+seasonal", label: "Constant + Seasonal dummies" },
        { value: "constant+trend+seasonal", label: "Constant + Trend + Seasonal dummies" },
        { value: "constant", label: "Constant only" },
        { value: "constant+trend", label: "Constant + Trend" },
        { value: "none", label: "None" }
      ]),
      renderCheckbox("logTransform", "Natural log transformation (ln)", c.logTransform)
    ].join("")));

    sections.push(renderSection("lagLrv", "2. Augmented Lag Selection", [
      renderSelect("lagSelection", "Lag selection criterion", ["sic", "aic", "fixed"].includes(c.lagSelection) ? c.lagSelection : "sic", [
        { value: "sic", label: "Schwarz info criterion (SIC)" },
        { value: "aic", label: "Akaike info criterion (AIC)" },
        { value: "fixed", label: "User specified (Fixed lag)" }
      ], true),
      c.lagSelection === "fixed"
        ? renderNumber("fixedLagValue", "Fixed lag length", c.fixedLagValue, { min: 0, max: 12, indent: true })
        : renderCheckbox("customMaxLag", "Override automatic max lag", c.customMaxLag, true),
      c.lagSelection !== "fixed" && c.customMaxLag
        ? renderNumber("maxLagValue", "Maximum lag length", c.maxLagValue, { min: 0, max: 12, indent: true })
        : ""
    ].join("")));

    sections.push(renderSection("output", "3. Detail Tables & Plots", [
      renderCheckbox("showAuxEquations", "HEGY auxiliary regression equation", c.showAuxEquations),
      renderCheckbox("showCorrelogram", "Correlogram table (ACF, PACF, Ljung-Box Q)", c.showCorrelogram, true),
      c.showCorrelogram ? renderNumber("correlogramMaxLag", "Correlogram max lags", c.correlogramMaxLag, { min: 4, max: 36, indent: true }) : "",
      renderCheckbox("plotSeries", "Time series trajectory plot (SVG)", c.plotSeries),
      renderCheckbox("plotCorrelogram", "ACF & PACF correlogram plot (SVG)", c.plotCorrelogram)
    ].join("")));
  }

  // --------------------------------------------------------------------------
  // D. PANEL DATA -> CROSS-SECTIONALLY INDEPENDENT (1ST GEN)
  // --------------------------------------------------------------------------
  else if (isPanel && pSub === "independent") {
    sections.push(renderSection("spec", "1. Panel Specification", [
      renderSelect("testIn", "Test for unit root in", c.testIn, [
        { value: "level", label: "Level" },
        { value: "diff1", label: "1st difference" },
        { value: "diff2", label: "2nd difference" }
      ]),
      renderSelect("deterministic", "Exogenous variables", c.deterministic, [
        { value: "constant", label: "Individual effects (Intercept)" },
        { value: "trend", label: "Individual effects & linear trends" },
        { value: "none", label: "None" }
      ]),
      renderCheckbox("logTransform", "Natural log transformation (ln)", c.logTransform),
      renderCheckbox("useBalancedSample", "Use balanced sample (common periods)", c.useBalancedSample),
      renderCheckbox("panelDemean", "Subtract cross-sectional means (STATA demean)", c.panelDemean)
    ].join("")));

    sections.push(renderSection("tests", "2. 1st-Generation Panel Tests", [
      renderCheckbox("runPanelCsd", "Cross-Sectional Dependence Pre-Test (CD, LM)", c.runPanelCsd, true),
      c.runPanelCsd ? renderSelect("csdBasis", "CSD pre-test basis", c.csdBasis, [
        { value: "adf-residuals", label: "Individual ADF(p) residuals" },
        { value: "series", label: "Tested series directly" }
      ], false, true) : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("runPanelLlc", "Levin, Lin & Chu (LLC — Common Root)", c.runPanelLlc),
      renderCheckbox("runPanelIps", "Im, Pesaran & Shin (IPS — Individual Root)", c.runPanelIps),
      renderCheckbox("runPanelAdfFisher", "ADF - Fisher (Maddala-Wu & Choi)", c.runPanelAdfFisher),
      renderCheckbox("runPanelPpFisher", "PP - Fisher (Maddala-Wu & Choi)", c.runPanelPpFisher),
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("runPanelBreitung", "Breitung (Common Root)", c.runPanelBreitung, true),
      c.runPanelBreitung ? renderCheckbox("breitungRobust", "Breitung-Das CSD-robust variance", c.breitungRobust, false, true) : "",
      renderCheckbox("runPanelHadri", "Hadri LM (H0: All panels stationary)", c.runPanelHadri)
    ].join("")));

    sections.push(renderSection("lagLrv", "3. Lag Length & Spectral (LRV) Options", [
      renderSelect("lagSelection", "Lag selection criterion", c.lagSelection, [
        { value: "sic", label: "Schwarz info criterion (SIC)" },
        { value: "aic", label: "Akaike info criterion (AIC)" },
        { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
        { value: "maic", label: "Modified AIC (MAIC)" },
        { value: "msic", label: "Modified SIC (MSIC)" },
        { value: "mhqic", label: "Modified HQIC (MHQIC)" },
        { value: "tstat", label: "Sequential t-statistic (10%)" },
        { value: "fixed", label: "User specified (Fixed lag)" }
      ], true),
      c.lagSelection === "fixed"
        ? renderNumber("fixedLagValue", "User-specified lags", c.fixedLagValue, { min: 0, max: 12, indent: true })
        : renderCheckbox("customMaxLag", "Override automatic max lag", c.customMaxLag, true),
      c.lagSelection !== "fixed" && c.customMaxLag
        ? renderNumber("maxLagValue", "Maximum lag length", c.maxLagValue, { min: 0, max: 12, indent: true })
        : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderSelect("kernel", "Spectral kernel method", c.kernel, [
        { value: "bartlett", label: "Bartlett (Newey-West)" },
        { value: "parzen", label: "Parzen" },
        { value: "qs", label: "Quadratic Spectral (QS)" }
      ]),
      renderSelect("bandwidthMethod", "Bandwidth selection", c.bandwidthMethod, [
        { value: "newey-west", label: "Newey-West automatic" },
        { value: "newey-west-fixed", label: "Newey-West fixed (EViews)" },
        { value: "andrews", label: "Andrews automatic" },
        { value: "fixed", label: "User specified" }
      ], true),
      c.bandwidthMethod === "fixed"
        ? renderNumber("fixedBandwidth", "User-specified bandwidth", c.fixedBandwidth, { min: 0, max: 30, indent: true })
        : "",
      renderCheckbox("prewhiten", "AR(1) Prewhitening", c.prewhiten)
    ].join("")));

    sections.push(renderSection("output", "4. Detail Tables & Plots", [
      renderCheckbox("showDescriptives", "Panel series summary statistics", c.showDescriptives),
      renderCheckbox("showIntermediate", "Intermediate cross-section results", c.showIntermediate),
      renderCheckbox("plotPanelDist", "Cross-section t-statistic distribution plot (SVG)", c.plotPanelDist)
    ].join("")));
  }

  // --------------------------------------------------------------------------
  // E. PANEL DATA -> CROSS-SECTIONALLY DEPENDENT (2ND GEN — EVIEWS 13 PARITY)
  // --------------------------------------------------------------------------
  else {
    sections.push(renderSection("spec", "1. Panel Specification (2nd Generation)", [
      renderSelect("testIn", "Test for unit root in", c.testIn, [
        { value: "level", label: "Level" },
        { value: "diff1", label: "1st difference" },
        { value: "diff2", label: "2nd difference" }
      ]),
      renderSelect("deterministic", "Deterministics", c.deterministic, [
        { value: "constant", label: "Constant (Intercept)" },
        { value: "trend", label: "Constant and Trend" },
        { value: "none", label: "None (CIPS only)" }
      ]),
      renderCheckbox("logTransform", "Natural log transformation (ln)", c.logTransform),
      renderCheckbox("useBalancedSample", "Use balanced sample (common periods)", c.useBalancedSample)
    ].join("")));

    sections.push(renderSection("tests", "2. Cross-Sectionally Dependent Tests", [
      renderCheckbox("runPanelCsd", "Cross-Sectional Dependence Pre-Test (CD, LM)", c.runPanelCsd, true),
      c.runPanelCsd ? renderSelect("csdBasis", "CSD pre-test basis", c.csdBasis, [
        { value: "adf-residuals", label: "Individual ADF(p) residuals" },
        { value: "series", label: "Tested series directly" }
      ], false, true) : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("runPanelCips", "Pesaran (2007) CADF / CIPS & CIPS*", c.runPanelCips, true),
      c.runPanelCips ? renderSelect("cipsLagSelection", "CIPS lag selection", c.cipsLagSelection, [
        { value: "sic", label: "Schwarz info criterion (SIC)" },
        { value: "aic", label: "Akaike info criterion (AIC)" },
        { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
        { value: "fixed", label: "Fixed lag" }
      ], true, true) : "",
      c.runPanelCips && c.cipsLagSelection === "fixed"
        ? renderNumber("cipsFixedLagValue", "CIPS fixed lag", c.cipsFixedLagValue, { min: 0, max: 8, indent: true })
        : "",
      c.runPanelCips && c.cipsLagSelection !== "fixed"
        ? renderCheckbox("cipsCustomMaxLag", "Override automatic CIPS max lag", c.cipsCustomMaxLag, true, true)
        : "",
      c.runPanelCips && c.cipsLagSelection !== "fixed" && c.cipsCustomMaxLag
        ? renderNumber("cipsMaxLagValue", "CIPS maximum lag", c.cipsMaxLagValue, { min: 0, max: 8, indent: true })
        : "",
      `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
      renderCheckbox("runPanelPanic", "Bai & Ng (2004, 2010) PANIC (Common Factor)", c.runPanelPanic, true)
    ].join("")));

    if (c.runPanelPanic) {
      // Dynamically filter Factor Criterion choices to match selected Factor Method (100% EViews parity)
      const critChoices = c.panicFactorMethod === "ahn-horenstein"
        ? [
            { value: "er", label: "Eigenvalue Ratio (ER)" },
            { value: "gr", label: "Growth Ratio (GR)" }
          ]
        : [
            { value: "average", label: "Average of criteria (EViews default)" },
            { value: "icp1", label: "ICp1" },
            { value: "icp2", label: "ICp2" },
            { value: "icp3", label: "ICp3" },
            { value: "pcp1", label: "PCp1" },
            { value: "pcp2", label: "PCp2" },
            { value: "pcp3", label: "PCp3" }
          ];
      const activeCrit = critChoices.some((x) => x.value === c.panicFactorCriterion)
        ? c.panicFactorCriterion
        : critChoices[0].value;

      sections.push(renderSection("panic", "3. Bai & Ng PANIC Settings (EViews 13)", [
        renderSelect("panicAdfLagSel", "PANIC ADF lag selection", c.panicAdfLagSel, [
          { value: "aic", label: "Akaike info criterion (AIC)" },
          { value: "sic", label: "Schwarz info criterion (SIC)" },
          { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
          { value: "fixed", label: "Fixed lag" }
        ]),
        renderNumber("panicAdfMaxLag", "PANIC ADF max / fixed lag", c.panicAdfMaxLag, { min: 0, max: 12 }),
        `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
        renderSelect("panicFactorMethod", "Factor selection method", c.panicFactorMethod, [
          { value: "bai-ng", label: "Bai and Ng (2002)" },
          { value: "ahn-horenstein", label: "Ahn and Horenstein (2013)" },
          { value: "fixed", label: "User specified" }
        ], true),
        c.panicFactorMethod !== "fixed"
          ? renderSelect("panicFactorCriterion", "Factor criterion", activeCrit, critChoices)
          : "",
        c.panicFactorMethod !== "fixed"
          ? renderSelect("panicMaxFactorsMode", "Max. factors rule", c.panicMaxFactorsMode, [
              { value: "schwert", label: "Schwert (Automatic)" },
              { value: "fixed", label: "User specified" }
            ], true)
          : "",
        (c.panicFactorMethod === "fixed" || c.panicMaxFactorsMode === "fixed")
          ? renderNumber("panicMaxFactorsFixed", c.panicFactorMethod === "fixed" ? "Number of factors (r)" : "Max. factors", c.panicMaxFactorsFixed, { min: 1, max: 12 })
          : "",
        `<div style="display:grid;grid-template-columns:1fr 1fr;gap:5px;padding-top:3px;">
          ${renderCheckbox("panicTimeDemean", "Time-demean", c.panicTimeDemean)}
          ${renderCheckbox("panicCrossDemean", "Cross-demean", c.panicCrossDemean)}
          ${renderCheckbox("panicTimeStandardize", "Time-std.", c.panicTimeStandardize)}
          ${renderCheckbox("panicCrossStandardize", "Cross-std.", c.panicCrossStandardize)}
        </div>`,
        `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
        renderSelect("panicMqType", "PANIC MQ test type", c.panicMqType, [
          { value: "mqc", label: "MQC (Parametric VAR)" },
          { value: "mqf", label: "MQF (Non-parametric LRV)" }
        ], true),
        c.panicMqType === "mqc"
          ? renderSelect("panicMqLagSel", "MQC VAR lag selection", c.panicMqLagSel, [
              { value: "aic", label: "Akaike info criterion (AIC)" },
              { value: "sic", label: "Schwarz info criterion (SIC)" },
              { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
              { value: "fixed", label: "Fixed lag" }
            ])
          : "",
        c.panicMqType === "mqc"
          ? renderNumber("panicMqMaxLag", "MQC max / fixed lag", c.panicMqMaxLag, { min: 0, max: 8 })
          : "",
        renderSelect("kernel", "LRV kernel (MQF & Pooled Pa/Pb/PMSB)", c.kernel, [
          { value: "bartlett", label: "Bartlett (Newey-West)" },
          { value: "parzen", label: "Parzen" },
          { value: "qs", label: "Quadratic Spectral (QS)" }
        ]),
        renderSelect("bandwidthMethod", "LRV bandwidth", c.bandwidthMethod, [
          { value: "newey-west", label: "Newey-West automatic" },
          { value: "newey-west-fixed", label: "Newey-West fixed" },
          { value: "andrews", label: "Andrews automatic" },
          { value: "fixed", label: "User specified" }
        ], true),
        c.bandwidthMethod === "fixed"
          ? renderNumber("fixedBandwidth", "User-specified bandwidth", c.fixedBandwidth, { min: 0, max: 30, indent: true })
          : "",
        `<div style="border-top:1px solid #e2e8f0;margin:2px 0;"></div>`,
        renderCheckbox("panicRunMc", "Simulate Monte Carlo p-values (MQ)", c.panicRunMc, true),
        c.panicRunMc ? renderNumber("panicMcReps", "Monte Carlo replications", c.panicMcReps, { min: 100, max: 10000, step: "100", indent: true }) : "",
        c.panicRunMc ? renderNumber("panicMcLen", "Asymptotic length", c.panicMcLen, { min: 50, max: 1000, step: "50", indent: true }) : "",
        c.panicRunMc ? renderNumber("panicMcSeed", "Random seed", c.panicMcSeed, { indent: true }) : ""
      ].join("")));
    }

    sections.push(renderSection("output", `${c.runPanelPanic ? "4" : "3"}. Detail Tables & Plots`, [
      renderCheckbox("showDescriptives", "Panel series summary statistics", c.showDescriptives),
      renderCheckbox("showIntermediate", "Intermediate CADF / PANIC results", c.showIntermediate),
      renderCheckbox("plotPanelDist", "Cross-section CADF t-statistic plot (SVG)", c.plotPanelDist)
    ].join("")));
  }

  return sections.join("");
}

/* ============================================================================
 * MAIN RENDERER & EVENT BINDING
 * ========================================================================== */

export function renderStationarityCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast }) {
  if (!config.custom) config.custom = getDefaultStationarityConfig();
  // Merge defaults safely in case of saved snapshot from v1.0
  const defaults = getDefaultStationarityConfig();
  for (const k of Object.keys(defaults)) {
    if (config.custom[k] === undefined) config.custom[k] = defaults[k];
  }
  const c = config.custom;
  const varMap = new Map((variables || []).map((v) => [v.name, v]));

  const assigned = new Set();
  if (c.mode === "panel") {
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

  const lvl1Btn = (active) =>
    `flex:1;padding:6px 8px;font-size:11.5px;font-weight:700;border-radius:5px;cursor:pointer;border:1px solid ${active ? "#1d4ed8" : "#cbd5e1"};background:${active ? "#1d4ed8" : "#ffffff"};color:${active ? "#ffffff" : "#334155"};`;

  const lvl2Btn = (active) =>
    `flex:1;padding:5px 6px;font-size:11px;font-weight:700;border-radius:4px;cursor:pointer;border:1px solid ${active ? "#0f766e" : "#cbd5e1"};background:${active ? "#f0fdfa" : "#ffffff"};color:${active ? "#0f766e" : "#475569"};text-align:center;line-height:1.25;`;

  const level2BarHtml = c.mode === "panel"
    ? `
      <div style="display:flex;gap:5px;">
        <button type="button" data-sub-switch="independent" style="${lvl2Btn(c.panelSubMode !== "dependent")}">Cross-Sectionally<br>Independent (1st Gen)</button>
        <button type="button" data-sub-switch="dependent" style="${lvl2Btn(c.panelSubMode === "dependent")}">Cross-Sectionally<br>Dependent (2nd Gen)</button>
      </div>`
    : `
      <div style="display:flex;gap:4px;">
        <button type="button" data-sub-switch="standard" style="${lvl2Btn(c.tsSubMode === "standard")}">Standard<br>Unit Root</button>
        <button type="button" data-sub-switch="breakpoint" style="${lvl2Btn(c.tsSubMode === "breakpoint")}">Breakpoint<br>Unit Root</button>
        <button type="button" data-sub-switch="seasonal" style="${lvl2Btn(c.tsSubMode === "seasonal")}">Seasonal<br>(HEGY)</button>
      </div>`;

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

  const slotsHtml = c.mode === "panel"
    ? [
        renderSlotBox(
          "panelEntityVar",
          "Entity / Cross-Section ID (Required)",
          "Check 1 variable and click + Add",
          c.panelEntityVar ? [c.panelEntityVar] : [],
          selCount === 1 && !c.panelEntityVar,
          false
        ),
        renderSlotBox(
          "panelTimeVar",
          "Time / Period ID (Required)",
          "Check 1 time index variable and click + Add",
          c.panelTimeVar ? [c.panelTimeVar] : [],
          selCount === 1 && !c.panelTimeVar,
          false
        ),
        renderSlotBox(
          "panelVars",
          "Panel Series to Test (Scale, Required)",
          "Check 1 or more Scale variables and click + Add",
          c.panelVars || [],
          selScale.length > 0,
          true
        )
      ].join("")
    : [
        renderSlotBox(
          "tsVars",
          "Series to Test (Scale, Required)",
          "Check 1 or more Scale variables and click + Add",
          c.tsVars || [],
          selScale.length > 0,
          true
        ),
        renderSlotBox(
          "tsTimeVar",
          "Time / Period Index (Optional)",
          "Leave empty to preserve row order, or add 1 time column",
          c.tsTimeVar ? [c.tsTimeVar] : [],
          selCount === 1 && !c.tsTimeVar,
          false
        )
      ].join("");

  mountEl.innerHTML = `
    <div style="margin-bottom:8px;">
      <div style="font-size:10.5px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:4px;">Step 1 — Data Structure</div>
      <div style="display:flex;gap:6px;margin-bottom:8px;">
        <button type="button" data-mode-switch="timeseries" style="${lvl1Btn(c.mode !== "panel")}">Time Series</button>
        <button type="button" data-mode-switch="panel" style="${lvl1Btn(c.mode === "panel")}">Panel Data</button>
      </div>
      <div style="font-size:10.5px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:4px;">Step 2 — Unit Root Test Family (EViews 13)</div>
      ${level2BarHtml}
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
    ${buildContextualOptionsHtml(c)}
  `;

  // Restore Available Variables scroll
  const availListEl = mountEl.querySelector("[data-avail-list]");
  if (availListEl) {
    availListEl.scrollTop = uiState.availScrollTop;
    availListEl.addEventListener("scroll", () => {
      uiState.availScrollTop = availListEl.scrollTop;
    });
  }

  // Level 1 switch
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

  // Level 2 switch
  mountEl.querySelectorAll("[data-sub-switch]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextSub = btn.getAttribute("data-sub-switch");
      if (c.mode === "panel") {
        if (c.panelSubMode !== nextSub) {
          c.panelSubMode = nextSub;
          clearErrors?.();
          rerender();
        }
      } else if (c.tsSubMode !== nextSub) {
        c.tsSubMode = nextSub;
        clearErrors?.();
        rerender();
      }
    });
  });

  // Collapsible section toggles
  mountEl.querySelectorAll("[data-toggle-sec]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.getAttribute("data-toggle-sec");
      uiState.openSections[k] = uiState.openSections[k] === false;
      rerender();
    });
  });

  // Variable selection checkboxes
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

  // Slot add/remove
  mountEl.querySelectorAll("[data-add-slot]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const slotKey = btn.getAttribute("data-add-slot");
      const checked = Array.from(uiState.selectedVars);
      if (checked.length === 0) return;

      if (slotKey === "tsVars" || slotKey === "panelVars") {
        const onlyScale = checked.filter((n) => varMap.get(n)?.measure === "scale");
        if (onlyScale.length === 0) {
          toast?.("Only Scale (numeric) variables can be added to Series to Test.", "warning");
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

  // Contextual option bindings (checkbox, select, number)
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
      // Synchronize dependent criteria automatically
      if (k === "trendSpec" && el.value === "constant") {
        c.breakSpec = "intercept";
      }
      if (k === "panicFactorMethod") {
        if (el.value === "ahn-horenstein" && !["er", "gr"].includes(c.panicFactorCriterion)) {
          c.panicFactorCriterion = "er";
        } else if (el.value === "bai-ng" && ["er", "gr"].includes(c.panicFactorCriterion)) {
          c.panicFactorCriterion = "average";
        }
      }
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
}
