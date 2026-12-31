/**
 * js/modules/regression/survivalAnalysis.js
 * Survival Analysis Module (4-Mode Adaptive Custom Panel) for SAT.
 *
 * Modes:
 *   1. Kaplan-Meier             (SPSS KM / JASP / R survfit & survdiff / STATA sts)
 *   2. Life Tables              (SPSS SURVIVAL / Lee-Desu Wilcoxon-Gehan / STATA ltable)
 *   3. Cox Proportional Hazards (SPSS COXREG / STATA stcox / R coxph)
 *   4. Parametric AFT & PH      (STATA streg / R survreg & flexsurv / SAS PROC LIFEREG)
 *
 * Follows SAT v2.2 Module Interface Contract (100% English UI/Output,
 * Checkbox-First Available Variables with Color-Coded Scale Badges,
 * js-worker execution, APA tables & SVG charts only).
 */

import {
  SURVIVAL_CONTRAST_SCHEMES,
  TIME_DEP_TRANSFORMS,
  prepareSurvivalDataset,
  runKaplanMeierAnalysis,
  runLifeTablesAnalysis,
  buildCoxParameterRows,
  computeCoxTypeIIIEffects,
  computeCoxGvif,
  runCoxStepwiseSelection,
  computeSingleGroupKM
} from "./survivalCore.js";

import {
  PARAMETRIC_DISTRIBUTIONS,
  fitParametricSurvivalModel,
  computeParametricTypeIIIEffects,
  compareAllParametricDistributions
} from "./survivalParametricCore.js";

import {
  computeHarrellCIndex,
  computeCoxFitMetrics,
  computeSchoenfeldPhTest,
  computeCoxCasewiseDiagnostics,
  buildKmPlotSvg,
  buildLifeTablePlotSvg,
  buildCoxAdjustedSurvivalSvg,
  buildForestPlotSvg,
  buildSchoenfeldPlotSvg,
  buildCoxSnellGofSvg,
  buildResidualDiagnosticSvg,
  buildParametricOverlaySvg
} from "./survivalDiagnostics.js";

/* ============================================================================
 * 1. UI HELPERS, BADGES & DEFAULT CONFIG NORMALIZER
 * ========================================================================== */

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getScaleBadgeMeta(v) {
  if (!v) return { text: "Var", bg: "#f1f5f9", color: "#475569", border: "#cbd5e1" };
  if (v.measure === "scale") {
    return { text: "Scale", bg: "#dbeafe", color: "#1d4ed8", border: "#93c5fd" };
  }
  if (v.measure === "ordinal") {
    return { text: "Ord", bg: "#ede9fe", color: "#6d28d9", border: "#c4b5fd" };
  }
  const uniq = Number(v.uniqueCount) || 0;
  if (uniq > 2) {
    return { text: "Mult", bg: "#fef3c7", color: "#b45309", border: "#fcd34d" };
  }
  return { text: "Nom", bg: "#dcfce7", color: "#15803d", border: "#86efac" };
}

function renderBadgeHtml(v) {
  const b = getScaleBadgeMeta(v);
  return `<span style="display:inline-block;padding:1px 5px;font-size:10px;font-weight:700;border-radius:3px;background:${b.bg};color:${b.color};border:1px solid ${b.border};line-height:1.3;flex-shrink:0;">${b.text}</span>`;
}

function numOrNull(val) {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function formatCiPct(ciLevel) {
  return Number((ciLevel * 100).toFixed(2));
}

function buildDefaultCustom() {
  return {
    mode: "kaplan_meier", // "kaplan_meier" | "life_tables" | "cox_ph" | "parametric"

    // Shared core slots
    timeVar: null,
    startTimeVar: null,
    statusVar: null,
    eventMode: "single",  // "single" | "list" | "range"
    eventValue: "1",
    eventValues: "1",
    eventMin: "1",
    eventMax: "1",

    // Grouping & Regression slots
    kmFactorVar: null,    // Single factor for KM / Life Tables
    strataVar: null,      // Stratification for KM / Cox PH
    factors: [],          // Categorical factors for Cox / Parametric
    covariates: [],       // Continuous covariates for Cox / Parametric
    offsetVar: null,
    weightVar: null,
    weightType: "fweight",// "fweight" | "pweight"
    clusterVar: null,

    // Factor contrasts, Interactions & Time-Dependent Covariates
    contrastSchemes: {},
    refCategories: {},
    interactions: [],     // Array of [varA, varB]
    timeDepTerms: [],     // Array of { varName, transform, cutoff }

    // --- Mode 1: Kaplan-Meier Options (SPSS/JASP Defaults ON) ---
    kmCaseSummary: true,
    kmMeansMedians: true,
    kmSurvivalTable: false,
    kmPercentiles: false,
    kmRmst: false,
    kmRmstTau: "",
    kmCiType: "log-log",       // "log-log" | "log" | "plain"
    kmMedianCi: "spss",        // "spss" | "brookmeyer"
    kmLogRank: true,
    kmBreslow: false,
    kmTaroneWare: false,
    kmPetoPeto: false,
    kmFlemingHarrington: false,
    kmFhRho: 1,
    kmFhGamma: 0,
    kmPairwise: false,
    kmPairwiseAdjust: "bonferroni",
    kmLinearTrend: false,
    kmPlotSurvival: true,
    kmShowCensored: true,
    kmShowCiBand: false,
    kmShowRiskTable: false,
    kmPlotOneMinus: false,
    kmPlotCumHaz: false,
    kmPlotLml: false,

    // --- Mode 2: Life Tables Options (SPSS Defaults ON) ---
    ltIntervalWidth: "",
    ltMaxTime: "",
    ltTable: true,
    ltMedians: true,
    ltWilcoxon: true,
    ltPairwise: false,
    ltPairwiseAdjust: "bonferroni",
    ltPlotSurvival: false,
    ltPlotHazard: false,
    ltPlotDensity: false,

    // --- Mode 3: Cox PH Options (SPSS/JASP Defaults ON) ---
    coxTies: "breslow",        // "breslow" (SPSS/STATA) | "efron" (R)
    coxMethod: "enter",        // "enter" | "forward_lr" | "forward_wald" | "backward_lr" | "backward_wald"
    coxPEntry: 0.05,
    coxPRemove: 0.10,
    coxVce: "oim",             // "oim" | "robust" | "cluster"
    coxCaseSummary: true,
    coxCatCodings: true,
    coxOmnibus: true,
    coxParams: true,
    coxFitMetrics: false,
    coxTypeIII: false,
    coxSchoenfeld: false,
    coxSchoenfeldTransform: "km",
    coxGvif: false,
    coxBaselineTable: false,
    coxCasewise: false,
    coxPlotSurvival: false,
    coxPlotCumHaz: false,
    coxPlotForest: false,
    coxPlotSchoenfeld: false,
    coxPlotCoxSnell: false,
    coxPlotDeviance: false,
    coxPlotMartingale: false,

    // --- Mode 4: Parametric AFT/PH Options (Standard Defaults ON) ---
    paramDist: "weibull",      // "weibull" | "exponential" | "lognormal" | "loglogistic" | "gompertz"
    paramVce: "oim",           // "oim" | "hc0" | "hc1" | "cluster"
    paramCaseSummary: true,
    paramModelFit: true,
    paramParams: true,
    paramShowPhMetric: false,
    paramCompareAll: false,
    paramTypeIII: false,
    paramCIndex: false,
    paramPlotOverlay: false,
    paramPlotHazard: false,
    paramPlotForest: false,
    paramPlotCoxSnell: false
  };
}

function normalizeCustom(raw) {
  const def = buildDefaultCustom();
  const c = Object.assign({}, def, raw || {});
  c.factors = Array.isArray(c.factors) ? c.factors.slice() : [];
  c.covariates = Array.isArray(c.covariates) ? c.covariates.slice() : [];
  c.contrastSchemes = Object.assign({}, c.contrastSchemes || {});
  c.refCategories = Object.assign({}, c.refCategories || {});
  c.interactions = Array.isArray(c.interactions) ? c.interactions.map(pair => pair.slice()) : [];
  c.timeDepTerms = Array.isArray(c.timeDepTerms) ? c.timeDepTerms.map(t => ({ ...t })) : [];
  return c;
}

function getEventSpecFromCustom(c) {
  return {
    mode: c.eventMode || "single",
    value: c.eventValue,
    values: c.eventValues,
    min: c.eventMin,
    max: c.eventMax
  };
}

function getMappedVarsForMode(c) {
  const used = new Set();
  if (c.timeVar) used.add(c.timeVar);
  if (c.statusVar) used.add(c.statusVar);
  if (c.weightVar) used.add(c.weightVar);

  if (c.mode === "kaplan_meier") {
    if (c.kmFactorVar) used.add(c.kmFactorVar);
    if (c.strataVar) used.add(c.strataVar);
  } else if (c.mode === "life_tables") {
    if (c.kmFactorVar) used.add(c.kmFactorVar);
  } else if (c.mode === "cox_ph") {
    if (c.startTimeVar) used.add(c.startTimeVar);
    if (c.strataVar) used.add(c.strataVar);
    if (c.offsetVar) used.add(c.offsetVar);
    if (c.clusterVar) used.add(c.clusterVar);
    for (const v of c.factors) used.add(v);
    for (const v of c.covariates) used.add(v);
  } else if (c.mode === "parametric") {
    if (c.startTimeVar) used.add(c.startTimeVar);
    if (c.offsetVar) used.add(c.offsetVar);
    if (c.clusterVar) used.add(c.clusterVar);
    for (const v of c.factors) used.add(v);
    for (const v of c.covariates) used.add(v);
  }
  return used;
}

/* ============================================================================
 * 2. CUSTOM PANEL RENDERER (4-MODE ADAPTIVE + CHECKBOX-FIRST UI)
 * ========================================================================== */

const uiState = {
  selectedAvail: new Set(),
  openSections: {},
  availScrollTop: 0
};

function renderSurvivalCustomPanel(mountEl, ctx) {
  const { config, variables, rerender, clearErrors } = ctx;
  config.custom = normalizeCustom(config.custom);
  const c = config.custom;
  const varMap = new Map(variables.map(v => [v.name, v]));

  const mappedSet = getMappedVarsForMode(c);
  const availVars = variables.filter(v => !mappedSet.has(v.name));
  const availNames = new Set(availVars.map(v => v.name));
  for (const s of Array.from(uiState.selectedAvail)) {
    if (!availNames.has(s)) uiState.selectedAvail.delete(s);
  }

  const selCount = uiState.selectedAvail.size;
  const selArr = Array.from(uiState.selectedAvail);

  const selectStyle = "width:100%;max-width:100%;min-width:0;box-sizing:border-box;padding:5px 6px;font-size:12px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;color:#0f172a;overflow:hidden;text-overflow:ellipsis;";
  const inputStyle = "width:100%;max-width:100%;min-width:0;box-sizing:border-box;padding:4px 6px;font-size:12px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;color:#0f172a;";
  const sectionStyle = "margin-top:10px;border:1px solid #e2e8f0;border-radius:6px;background:#ffffff;overflow:hidden;";
  const summaryStyle = "padding:7px 10px;font-size:12px;font-weight:700;color:#1e293b;background:#f8fafc;cursor:pointer;user-select:none;list-style:none;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #e2e8f0;";

  const secOpen = (secId, defaultOpen = false) => {
    const isOpen = Object.prototype.hasOwnProperty.call(uiState.openSections, secId)
      ? uiState.openSections[secId]
      : defaultOpen;
    return isOpen ? "open" : "";
  };

  const renderSlotBox = ({ slotKey, label, hint, multiple = false, required = false, values = [] }) => {
    const canAdd = multiple ? selCount >= 1 : (selCount === 1 && values.length === 0);
    const chipsHtml = values.length === 0
      ? `<div style="font-size:11px;color:#94a3b8;font-style:italic;padding:3px 2px;">${escHtml(hint || "None selected")}</div>`
      : values.map(vName => {
          const vm = varMap.get(vName);
          return `<div style="display:flex;align-items:center;justify-content:space-between;gap:5px;padding:3px 6px;margin-bottom:3px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:4px;font-size:11.5px;">
            <span style="display:flex;align-items:center;gap:5px;min-width:0;overflow:hidden;">
              ${renderBadgeHtml(vm)}
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#0f172a;font-weight:500;" title="${escHtml(vName)}">${escHtml(vName)}</span>
            </span>
            <button type="button" data-remove-slot="${slotKey}" data-remove-var="${escHtml(vName)}" style="border:none;background:transparent;color:#dc2626;font-weight:700;cursor:pointer;padding:0 3px;font-size:13px;line-height:1;" title="Remove">&times;</button>
          </div>`;
        }).join("");

    return `<div style="margin-bottom:8px;border:1px solid #cbd5e1;border-radius:5px;padding:6px 8px;background:#ffffff;">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:4px;">
        <span style="font-size:11.5px;font-weight:700;color:#1e293b;">${escHtml(label)}${required ? ' <span style="color:#dc2626;">*</span>' : ""}</span>
        <button type="button" data-add-slot="${slotKey}" ${canAdd ? "" : "disabled"} style="padding:2px 8px;font-size:11px;font-weight:600;border-radius:4px;border:1px solid ${canAdd ? "#2563eb" : "#cbd5e1"};background:${canAdd ? "#eff6ff" : "#f8fafc"};color:${canAdd ? "#1d4ed8" : "#94a3b8"};cursor:${canAdd ? "pointer" : "not-allowed"};">+ Add</button>
      </div>
      <div>${chipsHtml}</div>
    </div>`;
  };

  const renderChk = (key, label, disabled = false) => `
    <label style="display:flex;align-items:flex-start;gap:6px;font-size:12px;color:${disabled ? "#94a3b8" : "#1e293b"};margin-bottom:5px;cursor:${disabled ? "not-allowed" : "pointer"};line-height:1.35;">
      <input type="checkbox" data-opt-chk="${key}" ${c[key] && !disabled ? "checked" : ""} ${disabled ? "disabled" : ""} style="margin-top:2px;accent-color:#1d4ed8;" />
      <span>${escHtml(label)}</span>
    </label>`;

  const modes = [
    { id: "kaplan_meier", label: "Kaplan-Meier" },
    { id: "life_tables", label: "Life Tables" },
    { id: "cox_ph", label: "Cox PH" },
    { id: "parametric", label: "Parametric" }
  ];

  const availListHtml = availVars.length === 0
    ? `<div style="padding:10px;font-size:11.5px;color:#94a3b8;text-align:center;">All variables mapped</div>`
    : availVars.map(v => {
        const checked = uiState.selectedAvail.has(v.name);
        return `<label style="display:flex;align-items:center;gap:6px;padding:4px 6px;border-bottom:1px solid #f1f5f9;font-size:12px;cursor:pointer;background:${checked ? "#eff6ff" : "transparent"};">
          <input type="checkbox" data-avail-chk="${escHtml(v.name)}" ${checked ? "checked" : ""} style="accent-color:#1d4ed8;flex-shrink:0;" />
          ${renderBadgeHtml(v)}
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#0f172a;" title="${escHtml(v.name)}">${escHtml(v.name)}</span>
        </label>`;
      }).join("");

  let slotsHtml = "";
  slotsHtml += renderSlotBox({
    slotKey: "timeVar",
    label: "Time Variable",
    hint: "Select 1 numeric time variable",
    multiple: false,
    required: true,
    values: c.timeVar ? [c.timeVar] : []
  });

  if (c.mode === "cox_ph" || c.mode === "parametric") {
    slotsHtml += renderSlotBox({
      slotKey: "startTimeVar",
      label: "Start Time / Entry (Optional)",
      hint: "For left-truncation / counting process",
      multiple: false,
      required: false,
      values: c.startTimeVar ? [c.startTimeVar] : []
    });
  }

  slotsHtml += renderSlotBox({
    slotKey: "statusVar",
    label: "Status (Event) Variable",
    hint: "Select 1 event/censor indicator",
    multiple: false,
    required: true,
    values: c.statusVar ? [c.statusVar] : []
  });

  slotsHtml += `<div style="margin:-4px 0 8px 0;padding:6px 8px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:5px;">
    <div style="font-size:11px;font-weight:700;color:#334155;margin-bottom:4px;">Define Event (All other values = Censored)</div>
    <div style="display:flex;gap:6px;align-items:center;margin-bottom:5px;">
      <select data-opt-sel="eventMode" style="${selectStyle}flex:1;">
        <option value="single" ${c.eventMode === "single" ? "selected" : ""}>Single value</option>
        <option value="list" ${c.eventMode === "list" ? "selected" : ""}>List of values (comma)</option>
        <option value="range" ${c.eventMode === "range" ? "selected" : ""}>Numeric range (min–max)</option>
      </select>
    </div>
    ${c.eventMode === "single"
      ? `<input type="text" data-opt-txt="eventValue" value="${escHtml(c.eventValue)}" placeholder="e.g., 1" style="${inputStyle}" />`
      : c.eventMode === "list"
        ? `<input type="text" data-opt-txt="eventValues" value="${escHtml(c.eventValues)}" placeholder="e.g., 1, 2" style="${inputStyle}" />`
        : `<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <input type="number" step="any" data-opt-txt="eventMin" value="${escHtml(c.eventMin)}" placeholder="Min" style="${inputStyle}" />
            <input type="number" step="any" data-opt-txt="eventMax" value="${escHtml(c.eventMax)}" placeholder="Max" style="${inputStyle}" />
          </div>`
    }
  </div>`;

  if (c.mode === "kaplan_meier") {
    slotsHtml += renderSlotBox({
      slotKey: "kmFactorVar",
      label: "Factor / Group (Optional)",
      hint: "Compare curves across groups",
      multiple: false,
      values: c.kmFactorVar ? [c.kmFactorVar] : []
    });
    slotsHtml += renderSlotBox({
      slotKey: "strataVar",
      label: "Strata (Optional)",
      hint: "Stratify comparisons & curves",
      multiple: false,
      values: c.strataVar ? [c.strataVar] : []
    });
  } else if (c.mode === "life_tables") {
    slotsHtml += renderSlotBox({
      slotKey: "kmFactorVar",
      label: "Factor / Group (Optional)",
      hint: "Compare life tables via Wilcoxon (Gehan)",
      multiple: false,
      values: c.kmFactorVar ? [c.kmFactorVar] : []
    });
  } else {
    slotsHtml += renderSlotBox({
      slotKey: "factors",
      label: "Factors (Categorical Predictors)",
      hint: "Nominal/Ordinal predictors (SPSS contrasts)",
      multiple: true,
      required: false,
      values: c.factors
    });
    slotsHtml += renderSlotBox({
      slotKey: "covariates",
      label: "Covariates (Numeric Predictors)",
      hint: "Continuous predictors",
      multiple: true,
      required: false,
      values: c.covariates
    });
    if (c.mode === "cox_ph") {
      slotsHtml += renderSlotBox({
        slotKey: "strataVar",
        label: "Strata (Optional)",
        hint: "Separate baseline hazard per stratum",
        multiple: false,
        values: c.strataVar ? [c.strataVar] : []
      });
    }
    slotsHtml += renderSlotBox({
      slotKey: "offsetVar",
      label: "Offset Variable (Optional)",
      hint: "Fixed coefficient = 1 in linear predictor",
      multiple: false,
      values: c.offsetVar ? [c.offsetVar] : []
    });
    slotsHtml += renderSlotBox({
      slotKey: "clusterVar",
      label: "Cluster ID (Optional)",
      hint: "Enables Cluster-Robust VCE",
      multiple: false,
      values: c.clusterVar ? [c.clusterVar] : []
    });
  }

  slotsHtml += renderSlotBox({
    slotKey: "weightVar",
    label: "Weight Variable (Optional)",
    hint: "Frequency or probability weights",
    multiple: false,
    values: c.weightVar ? [c.weightVar] : []
  });
  if (c.weightVar) {
    slotsHtml += `<div style="margin:-4px 0 8px 0;padding:5px 8px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:5px;display:flex;align-items:center;gap:8px;">
      <span style="font-size:11px;font-weight:600;color:#475569;white-space:nowrap;">Weight Type:</span>
      <select data-opt-sel="weightType" style="${selectStyle}">
        <option value="fweight" ${c.weightType === "fweight" ? "selected" : ""}>Frequency Weight (fweight)</option>
        <option value="pweight" ${c.weightType === "pweight" ? "selected" : ""}>Probability Weight (pweight)</option>
      </select>
    </div>`;
  }

  let modeOptionsHtml = "";

  if (c.mode === "kaplan_meier") {
    const hasGrp = Boolean(c.kmFactorVar);
    modeOptionsHtml = `
      <details data-sec-id="km_stats" ${secOpen("km_stats", true)} style="${sectionStyle}">
        <summary style="${summaryStyle}"><span>Kaplan-Meier Statistics</span><span>▾</span></summary>
        <div style="padding:8px 10px;">
          ${renderChk("kmCaseSummary", "Case Processing Summary")}
          ${renderChk("kmMeansMedians", "Means and Medians for Survival Time")}
          ${renderChk("kmSurvivalTable", "Survival Table (Product-Limit & Nelson-Aalen)")}
          ${renderChk("kmPercentiles", "Percentiles (25th, 50th, 75th)")}
          ${renderChk("kmRmst", "Restricted Mean Survival Time (RMST) Comparison")}
          ${c.kmRmst ? `<div style="margin:2px 0 6px 20px;">
            <label style="font-size:11px;color:#475569;display:block;margin-bottom:2px;">Horizon τ (blank = min group max time):</label>
            <input type="number" step="any" min="0" data-opt-txt="kmRmstTau" value="${escHtml(c.kmRmstTau)}" placeholder="Auto" style="${inputStyle}" />
          </div>` : ""}
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:6px;">
            <div>
              <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Curve CI Type</label>
              <select data-opt-sel="kmCiType" style="${selectStyle}">
                <option value="log-log" ${c.kmCiType === "log-log" ? "selected" : ""}>Log-Log (STATA/R)</option>
                <option value="log" ${c.kmCiType === "log" ? "selected" : ""}>Log</option>
                <option value="plain" ${c.kmCiType === "plain" ? "selected" : ""}>Plain (Greenwood)</option>
              </select>
            </div>
            <div>
              <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Median CI Method</label>
              <select data-opt-sel="kmMedianCi" style="${selectStyle}">
                <option value="spss" ${c.kmMedianCi === "spss" ? "selected" : ""}>Greenwood (SPSS)</option>
                <option value="brookmeyer" ${c.kmMedianCi === "brookmeyer" ? "selected" : ""}>Brookmeyer-Crowley (R/STATA)</option>
              </select>
            </div>
          </div>
        </div>
      </details>

      <details data-sec-id="km_compare" ${secOpen("km_compare", true)} style="${sectionStyle}">
        <summary style="${summaryStyle}"><span>Compare Factor Levels</span><span>▾</span></summary>
        <div style="padding:8px 10px;">
          ${!hasGrp ? `<div style="font-size:11px;color:#64748b;margin-bottom:5px;font-style:italic;">Assign a Factor / Group variable to enable comparison tests.</div>` : ""}
          ${renderChk("kmLogRank", "Log Rank (Mantel-Cox)", !hasGrp)}
          ${renderChk("kmBreslow", "Breslow (Generalized Wilcoxon)", !hasGrp)}
          ${renderChk("kmTaroneWare", "Tarone-Ware", !hasGrp)}
          ${renderChk("kmPetoPeto", "Peto-Peto (Prentice)", !hasGrp)}
          ${renderChk("kmFlemingHarrington", "Fleming-Harrington G(ρ, γ)", !hasGrp)}
          ${c.kmFlemingHarrington && hasGrp ? `<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:2px 0 6px 20px;">
            <div><label style="font-size:11px;color:#475569;">ρ (early):</label><input type="number" step="0.5" min="0" data-opt-num="kmFhRho" value="${c.kmFhRho}" style="${inputStyle}" /></div>
            <div><label style="font-size:11px;color:#475569;">γ (late):</label><input type="number" step="0.5" min="0" data-opt-num="kmFhGamma" value="${c.kmFhGamma}" style="${inputStyle}" /></div>
          </div>` : ""}
          ${renderChk("kmLinearTrend", "Linear Trend for Factor Levels (3+ groups)", !hasGrp)}
          ${renderChk("kmPairwise", "Pairwise Comparisons (3+ groups)", !hasGrp)}
          ${c.kmPairwise && hasGrp ? `<div style="margin:2px 0 4px 20px;">
            <label style="font-size:11px;color:#475569;display:block;margin-bottom:2px;">P-Value Adjustment:</label>
            <select data-opt-sel="kmPairwiseAdjust" style="${selectStyle}">
              <option value="none" ${c.kmPairwiseAdjust === "none" ? "selected" : ""}>None (Unadjusted)</option>
              <option value="bonferroni" ${c.kmPairwiseAdjust === "bonferroni" ? "selected" : ""}>Bonferroni</option>
              <option value="holm" ${c.kmPairwiseAdjust === "holm" ? "selected" : ""}>Holm-Bonferroni</option>
              <option value="bh" ${c.kmPairwiseAdjust === "bh" ? "selected" : ""}>Benjamini-Hochberg (FDR)</option>
            </select>
          </div>` : ""}
        </div>
      </details>

      <details data-sec-id="km_plots" ${secOpen("km_plots", false)} style="${sectionStyle}">
        <summary style="${summaryStyle}"><span>Plots (SVG)</span><span>▾</span></summary>
        <div style="padding:8px 10px;">
          ${renderChk("kmPlotSurvival", "Survival Curve (Kaplan-Meier)")}
          ${renderChk("kmShowCensored", "Show Censored Tick Marks (+)")}
          ${renderChk("kmShowCiBand", "Show Confidence Interval Band")}
          ${renderChk("kmShowRiskTable", "Include Number-at-Risk Table Below Plot")}
          ${renderChk("kmPlotOneMinus", "One Minus Survival (Cumulative Incidence)")}
          ${renderChk("kmPlotCumHaz", "Cumulative Hazard (Nelson-Aalen)")}
          ${renderChk("kmPlotLml", "Log-Minus-Log Plot [ln(−ln S(t))]")}
        </div>
      </details>`;
  } else if (c.mode === "life_tables") {
    const hasGrp = Boolean(c.kmFactorVar);
    modeOptionsHtml = `
      <details data-sec-id="lt_main" ${secOpen("lt_main", true)} style="${sectionStyle}">
        <summary style="${summaryStyle}"><span>Actuarial Intervals & Output</span><span>▾</span></summary>
        <div style="padding:8px 10px;">
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px;">
            <div>
              <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Interval Width</label>
              <input type="number" step="any" min="0" data-opt-txt="ltIntervalWidth" value="${escHtml(c.ltIntervalWidth)}" placeholder="Auto (~10 bins)" style="${inputStyle}" />
            </div>
            <div>
              <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Display Thru Time</label>
              <input type="number" step="any" min="0" data-opt-txt="ltMaxTime" value="${escHtml(c.ltMaxTime)}" placeholder="Max observed" style="${inputStyle}" />
            </div>
          </div>
          ${renderChk("ltTable", "Actuarial Life Table")}
          ${renderChk("ltMedians", "Median Survival Time")}
          ${renderChk("ltWilcoxon", "Wilcoxon (Gehan / Lee-Desu) Test", !hasGrp)}
          ${renderChk("ltPairwise", "Pairwise Comparisons (3+ groups)", !hasGrp)}
          ${c.ltPairwise && hasGrp ? `<div style="margin:2px 0 4px 20px;">
            <select data-opt-sel="ltPairwiseAdjust" style="${selectStyle}">
              <option value="none" ${c.ltPairwiseAdjust === "none" ? "selected" : ""}>None (Unadjusted)</option>
              <option value="bonferroni" ${c.ltPairwiseAdjust === "bonferroni" ? "selected" : ""}>Bonferroni</option>
              <option value="holm" ${c.ltPairwiseAdjust === "holm" ? "selected" : ""}>Holm-Bonferroni</option>
              <option value="bh" ${c.ltPairwiseAdjust === "bh" ? "selected" : ""}>Benjamini-Hochberg (FDR)</option>
            </select>
          </div>` : ""}
        </div>
      </details>

      <details data-sec-id="lt_plots" ${secOpen("lt_plots", false)} style="${sectionStyle}">
        <summary style="${summaryStyle}"><span>Life Table Plots (SVG)</span><span>▾</span></summary>
        <div style="padding:8px 10px;">
          ${renderChk("ltPlotSurvival", "Survival Function Plot")}
          ${renderChk("ltPlotHazard", "Hazard Function Plot")}
          ${renderChk("ltPlotDensity", "Probability Density Function Plot")}
        </div>
      </details>`;
  } else {
    const allPreds = [...c.factors, ...c.covariates];
    const contrastHtml = c.factors.length === 0
      ? `<div style="font-size:11px;color:#64748b;font-style:italic;">Add Categorical Factors to configure SPSS contrasts.</div>`
      : c.factors.map(fv => {
          const curSch = c.contrastSchemes[fv] || "indicator";
          const curRef = c.refCategories[fv] || "last";
          const showRef = curSch === "indicator" || curSch === "simple" || curSch === "deviation";
          return `<div style="margin-bottom:6px;padding:5px 6px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;">
            <div style="font-size:11.5px;font-weight:700;color:#1e293b;margin-bottom:3px;">${escHtml(fv)}</div>
            <div style="display:grid;grid-template-columns:${showRef ? "1.4fr 1fr" : "1fr"};gap:5px;">
              <select data-factor-contrast="${escHtml(fv)}" style="${selectStyle}">
                ${SURVIVAL_CONTRAST_SCHEMES.map(sc => `<option value="${sc.id}" ${curSch === sc.id ? "selected" : ""}>${escHtml(sc.label)}</option>`).join("")}
              </select>
              ${showRef ? `<select data-factor-ref="${escHtml(fv)}" style="${selectStyle}">
                <option value="last" ${curRef === "last" ? "selected" : ""}>Ref: Last</option>
                <option value="first" ${curRef === "first" ? "selected" : ""}>Ref: First</option>
              </select>` : ""}
            </div>
          </div>`;
        }).join("");

    const interHtml = allPreds.length < 2
      ? `<div style="font-size:11px;color:#64748b;font-style:italic;">Add at least 2 predictors to define 2-way interactions.</div>`
      : `<div style="display:grid;grid-template-columns:1fr 1fr auto;gap:4px;margin-bottom:6px;">
          <select id="surv-int-a" style="${selectStyle}">
            ${allPreds.map(v => `<option value="${escHtml(v)}">${escHtml(v)}</option>`).join("")}
          </select>
          <select id="surv-int-b" style="${selectStyle}">
            ${allPreds.map((v, i) => `<option value="${escHtml(v)}" ${i === 1 ? "selected" : ""}>${escHtml(v)}</option>`).join("")}
          </select>
          <button type="button" id="surv-int-add" style="padding:3px 7px;font-size:11px;font-weight:600;border-radius:4px;border:1px solid #2563eb;background:#eff6ff;color:#1d4ed8;cursor:pointer;">+ Add</button>
        </div>
        ${c.interactions.map((pair, idx) => `
          <div style="display:flex;align-items:center;justify-content:space-between;padding:3px 6px;margin-bottom:3px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:4px;font-size:11.5px;">
            <span>${escHtml(pair.join(" × "))}</span>
            <button type="button" data-remove-int="${idx}" style="border:none;background:transparent;color:#dc2626;font-weight:700;cursor:pointer;">&times;</button>
          </div>`).join("")}`;

    if (c.mode === "cox_ph") {
      const tdHtml = c.covariates.length === 0
        ? `<div style="font-size:11px;color:#64748b;font-style:italic;">Add at least 1 numeric Covariate to build Time-Dependent terms (T_COV_).</div>`
        : `<div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-bottom:4px;">
            <select id="surv-td-var" style="${selectStyle}">
              ${c.covariates.map(v => `<option value="${escHtml(v)}">${escHtml(v)}</option>`).join("")}
            </select>
            <select id="surv-td-tf" style="${selectStyle}">
              ${TIME_DEP_TRANSFORMS.map(tf => `<option value="${tf.id}">${escHtml(tf.label)}</option>`).join("")}
            </select>
          </div>
          <div style="display:flex;gap:5px;align-items:center;margin-bottom:6px;">
            <input type="number" step="any" id="surv-td-cut" value="0" placeholder="Step cutoff (if step)" style="${inputStyle}flex:1;" />
            <button type="button" id="surv-td-add" style="padding:4px 8px;font-size:11px;font-weight:600;border-radius:4px;border:1px solid #2563eb;background:#eff6ff;color:#1d4ed8;cursor:pointer;white-space:nowrap;">+ Add T_COV_</button>
          </div>
          ${c.timeDepTerms.map((td, idx) => {
            const gLbl = td.transform === "ln_t" ? "ln(t)" : td.transform === "t_sq" ? "t²" : td.transform === "step" ? `I(t≥${td.cutoff})` : "T_";
            return `<div style="display:flex;align-items:center;justify-content:space-between;padding:3px 6px;margin-bottom:3px;background:#fefce8;border:1px solid #fde047;border-radius:4px;font-size:11.5px;">
              <span>${escHtml(`${td.varName} × ${gLbl}`)}</span>
              <button type="button" data-remove-td="${idx}" style="border:none;background:transparent;color:#dc2626;font-weight:700;cursor:pointer;">&times;</button>
            </div>`;
          }).join("")}`;

      const isStepwise = c.coxMethod !== "enter";

      modeOptionsHtml = `
        <details data-sec-id="cox_est" ${secOpen("cox_est", true)} style="${sectionStyle}">
          <summary style="${summaryStyle}"><span>Cox Estimation & Method</span><span>▾</span></summary>
          <div style="padding:8px 10px;">
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px;">
              <div>
                <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Ties Handling</label>
                <select data-opt-sel="coxTies" style="${selectStyle}">
                  <option value="breslow" ${c.coxTies === "breslow" ? "selected" : ""}>Breslow (SPSS/STATA)</option>
                  <option value="efron" ${c.coxTies === "efron" ? "selected" : ""}>Efron (R default)</option>
                </select>
              </div>
              <div>
                <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Covariance (VCE)</label>
                <select data-opt-sel="coxVce" style="${selectStyle}">
                  <option value="oim" ${c.coxVce === "oim" ? "selected" : ""}>Model-Based (OIM)</option>
                  <option value="robust" ${c.coxVce === "robust" ? "selected" : ""}>Robust (Lin-Wei)</option>
                  <option value="cluster" ${c.coxVce === "cluster" ? "selected" : ""} ${c.clusterVar ? "" : "disabled"}>Cluster-Robust${c.clusterVar ? "" : " (Need ID)"}</option>
                </select>
              </div>
            </div>
            <div style="margin-bottom:6px;">
              <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Selection Method (1-Block)</label>
              <select data-opt-sel="coxMethod" style="${selectStyle}">
                <option value="enter" ${c.coxMethod === "enter" ? "selected" : ""}>Enter (Forced Entry)</option>
                <option value="forward_lr" ${c.coxMethod === "forward_lr" ? "selected" : ""}>Forward: LR</option>
                <option value="forward_wald" ${c.coxMethod === "forward_wald" ? "selected" : ""}>Forward: Wald</option>
                <option value="backward_lr" ${c.coxMethod === "backward_lr" ? "selected" : ""}>Backward: LR</option>
                <option value="backward_wald" ${c.coxMethod === "backward_wald" ? "selected" : ""}>Backward: Wald</option>
              </select>
            </div>
            ${isStepwise ? `<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
              <div><label style="font-size:11px;color:#475569;">p Entry:</label><input type="number" step="0.01" min="0.001" max="0.99" data-opt-num="coxPEntry" value="${c.coxPEntry}" style="${inputStyle}" /></div>
              <div><label style="font-size:11px;color:#475569;">p Removal:</label><input type="number" step="0.01" min="0.001" max="0.99" data-opt-num="coxPRemove" value="${c.coxPRemove}" style="${inputStyle}" /></div>
            </div>` : ""}
          </div>
        </details>

        <details data-sec-id="cox_terms" ${secOpen("cox_terms", false)} style="${sectionStyle}">
          <summary style="${summaryStyle}"><span>Contrasts, Interactions &amp; T_COV_</span><span>▾</span></summary>
          <div style="padding:8px 10px;">
            <div style="font-size:11px;font-weight:700;color:#334155;margin-bottom:4px;">Factor Contrasts (SPSS)</div>
            ${contrastHtml}
            <div style="font-size:11px;font-weight:700;color:#334155;margin:8px 0 4px;">2-Way Interactions</div>
            ${interHtml}
            <div style="font-size:11px;font-weight:700;color:#334155;margin:8px 0 4px;">Time-Dependent Covariates (T_COV_)</div>
            ${tdHtml}
          </div>
        </details>

        <details data-sec-id="cox_stats" ${secOpen("cox_stats", true)} style="${sectionStyle}">
          <summary style="${summaryStyle}"><span>Cox Statistics &amp; Diagnostics</span><span>▾</span></summary>
          <div style="padding:8px 10px;">
            ${renderChk("coxCaseSummary", "Case Processing Summary")}
            ${renderChk("coxCatCodings", "Categorical Variable Codings")}
            ${renderChk("coxOmnibus", "Omnibus Tests (−2LL, LRT, Score, Wald)")}
            ${renderChk("coxParams", "Variables in the Equation [Exp(B) / HR & CI]")}
            ${renderChk("coxFitMetrics", "Concordance (C-Index), AIC/BIC & Pseudo R²")}
            ${renderChk("coxTypeIII", "Type III Model Effects (Wald & LR)")}
            ${renderChk("coxSchoenfeld", "Proportional Hazards Test (Grambsch-Therneau Schoenfeld)")}
            ${c.coxSchoenfeld ? `<div style="margin:2px 0 6px 20px;">
              <label style="font-size:11px;color:#475569;display:block;margin-bottom:2px;">Time Transform g(t):</label>
              <select data-opt-sel="coxSchoenfeldTransform" style="${selectStyle}">
                <option value="km" ${c.coxSchoenfeldTransform === "km" ? "selected" : ""}>Kaplan-Meier (R cox.zph default)</option>
                <option value="rank" ${c.coxSchoenfeldTransform === "rank" ? "selected" : ""}>Rank (STATA rank)</option>
                <option value="identity" ${c.coxSchoenfeldTransform === "identity" ? "selected" : ""}>Identity (t)</option>
                <option value="log" ${c.coxSchoenfeldTransform === "log" ? "selected" : ""}>Log [ln(t)]</option>
              </select>
            </div>` : ""}
            ${renderChk("coxGvif", "Collinearity Diagnostics (GVIF / Tolerance)")}
            ${renderChk("coxBaselineTable", "Baseline Survival & Cumulative Hazard Table")}
            ${renderChk("coxCasewise", "Influential Cases & Residuals (Deviance / DFBETA)")}
          </div>
        </details>

        <details data-sec-id="cox_plots" ${secOpen("cox_plots", false)} style="${sectionStyle}">
          <summary style="${summaryStyle}"><span>Cox Plots (SVG)</span><span>▾</span></summary>
          <div style="padding:8px 10px;">
            ${renderChk("coxPlotSurvival", "Adjusted Survival Function (at Mean X)")}
            ${renderChk("coxPlotCumHaz", "Adjusted Cumulative Hazard Function")}
            ${renderChk("coxPlotForest", "Hazard Ratio Forest Plot (Log Scale)")}
            ${renderChk("coxPlotSchoenfeld", "Scaled Schoenfeld Residuals + LOWESS")}
            ${renderChk("coxPlotCoxSnell", "Cox-Snell Residuals GoF Plot")}
            ${renderChk("coxPlotDeviance", "Deviance Residuals vs. Linear Predictor")}
            ${renderChk("coxPlotMartingale", "Martingale Residuals vs. Linear Predictor")}
          </div>
        </details>`;
    } else {
      const hasPhConversion = c.paramDist === "weibull" || c.paramDist === "exponential";
      modeOptionsHtml = `
        <details data-sec-id="par_est" ${secOpen("par_est", true)} style="${sectionStyle}">
          <summary style="${summaryStyle}"><span>Parametric Distribution &amp; VCE</span><span>▾</span></summary>
          <div style="padding:8px 10px;">
            <div style="margin-bottom:6px;">
              <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Distribution</label>
              <select data-opt-sel="paramDist" style="${selectStyle}">
                ${PARAMETRIC_DISTRIBUTIONS.map(d => `<option value="${d.id}" ${c.paramDist === d.id ? "selected" : ""}>${escHtml(d.label)}</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="font-size:11px;font-weight:600;color:#475569;display:block;margin-bottom:2px;">Covariance (VCE)</label>
              <select data-opt-sel="paramVce" style="${selectStyle}">
                <option value="oim" ${c.paramVce === "oim" ? "selected" : ""}>Observed Information (OIM)</option>
                <option value="hc0" ${c.paramVce === "hc0" ? "selected" : ""}>Robust Sandwich (HC0)</option>
                <option value="hc1" ${c.paramVce === "hc1" ? "selected" : ""}>Robust Sandwich (HC1 / STATA)</option>
                <option value="cluster" ${c.paramVce === "cluster" ? "selected" : ""} ${c.clusterVar ? "" : "disabled"}>Cluster-Robust${c.clusterVar ? "" : " (Need ID)"}</option>
              </select>
            </div>
          </div>
        </details>

        <details data-sec-id="par_terms" ${secOpen("par_terms", false)} style="${sectionStyle}">
          <summary style="${summaryStyle}"><span>Contrasts &amp; Interactions</span><span>▾</span></summary>
          <div style="padding:8px 10px;">
            <div style="font-size:11px;font-weight:700;color:#334155;margin-bottom:4px;">Factor Contrasts (SPSS)</div>
            ${contrastHtml}
            <div style="font-size:11px;font-weight:700;color:#334155;margin:8px 0 4px;">2-Way Interactions</div>
            ${interHtml}
          </div>
        </details>

        <details data-sec-id="par_stats" ${secOpen("par_stats", true)} style="${sectionStyle}">
          <summary style="${summaryStyle}"><span>Parametric Statistics</span><span>▾</span></summary>
          <div style="padding:8px 10px;">
            ${renderChk("paramCaseSummary", "Case Processing Summary")}
            ${renderChk("paramModelFit", "Model Fit Summary (LogLik, LRT, AIC/BIC)")}
            ${renderChk("paramParams", "Parameter Estimates (Time Ratio / HR & Ancillary)")}
            ${renderChk("paramShowPhMetric", "Also Report Proportional Hazards (HR) Metric", !hasPhConversion)}
            ${renderChk("paramCompareAll", "Auto-Compare All 5 Distributions (AIC/BIC Rank)")}
            ${renderChk("paramTypeIII", "Type III Model Effects (Wald & LR)")}
            ${renderChk("paramCIndex", "Harrell's Concordance Index (C-Index)")}
          </div>
        </details>

        <details data-sec-id="par_plots" ${secOpen("par_plots", false)} style="${sectionStyle}">
          <summary style="${summaryStyle}"><span>Parametric Plots (SVG)</span><span>▾</span></summary>
          <div style="padding:8px 10px;">
            ${renderChk("paramPlotOverlay", "Fitted Parametric vs. Kaplan-Meier Survival")}
            ${renderChk("paramPlotHazard", "Parametric Hazard Function h(t)")}
            ${renderChk("paramPlotForest", "Time Ratio / Hazard Ratio Forest Plot")}
            ${renderChk("paramPlotCoxSnell", "Cox-Snell Residuals GoF Plot")}
          </div>
        </details>`;
    }
  }

  mountEl.innerHTML = `
    <div style="margin-bottom:10px;">
      <div style="font-size:11px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.4px;margin-bottom:5px;">Analysis Mode</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;">
        ${modes.map(m => {
          const active = c.mode === m.id;
          return `<button type="button" data-surv-mode="${m.id}" style="padding:6px 6px;font-size:11.5px;font-weight:${active ? "700" : "600"};border-radius:5px;border:1px solid ${active ? "#1d4ed8" : "#cbd5e1"};background:${active ? "#1d4ed8" : "#f8fafc"};color:${active ? "#ffffff" : "#334155"};cursor:pointer;text-align:center;">${escHtml(m.label)}</button>`;
        }).join("")}
      </div>
    </div>

    <div style="margin-bottom:10px;border:1px solid #cbd5e1;border-radius:6px;background:#ffffff;overflow:hidden;">
      <div style="display:flex;align-items:center;justify-content:space-between;padding:6px 8px;background:#f8fafc;border-bottom:1px solid #e2e8f0;">
        <span style="font-size:11.5px;font-weight:700;color:#1e293b;">Available Variables</span>
        <span style="display:flex;align-items:center;gap:6px;">
          <span style="font-size:10.5px;color:#2563eb;font-weight:600;">${selCount} selected</span>
          ${selCount > 0 ? `<button type="button" id="surv-avail-clear" style="border:none;background:transparent;color:#dc2626;font-size:10.5px;font-weight:600;cursor:pointer;padding:0;">Clear</button>` : ""}
        </span>
      </div>
      <div id="surv-avail-list" style="max-height:145px;overflow-y:auto;">${availListHtml}</div>
    </div>

    <div>${slotsHtml}</div>
    <div>${modeOptionsHtml}</div>
  `;

  // Preserve Available Variables scroll position
  const availListEl = mountEl.querySelector("#surv-avail-list");
  if (availListEl) {
    availListEl.scrollTop = uiState.availScrollTop;
    availListEl.addEventListener("scroll", () => {
      uiState.availScrollTop = availListEl.scrollTop;
    });
  }

  // Persist open/collapsed state of <details> accordions
  mountEl.querySelectorAll("details[data-sec-id]").forEach(det => {
    det.addEventListener("toggle", () => {
      uiState.openSections[det.dataset.secId] = det.open;
    });
  });

  // ---- Event Bindings ----
  mountEl.querySelectorAll("[data-surv-mode]").forEach(btn => {
    btn.addEventListener("click", () => {
      c.mode = btn.dataset.survMode;
      uiState.selectedAvail.clear();
      clearErrors();
      rerender();
    });
  });

  const clrBtn = mountEl.querySelector("#surv-avail-clear");
  if (clrBtn) {
    clrBtn.addEventListener("click", () => {
      uiState.selectedAvail.clear();
      rerender();
    });
  }

  mountEl.querySelectorAll("[data-avail-chk]").forEach(chk => {
    chk.addEventListener("change", () => {
      const vn = chk.dataset.availChk;
      if (chk.checked) uiState.selectedAvail.add(vn);
      else uiState.selectedAvail.delete(vn);
      rerender();
    });
  });

  mountEl.querySelectorAll("[data-add-slot]").forEach(btn => {
    btn.addEventListener("click", () => {
      const slot = btn.dataset.addSlot;
      if (selArr.length === 0) return;
      if (slot === "factors" || slot === "covariates") {
        for (const v of selArr) {
          if (!c[slot].includes(v)) c[slot].push(v);
        }
      } else {
        c[slot] = selArr[0];
      }
      uiState.selectedAvail.clear();
      clearErrors();
      rerender();
    });
  });

  mountEl.querySelectorAll("[data-remove-slot]").forEach(btn => {
    btn.addEventListener("click", () => {
      const slot = btn.dataset.removeSlot;
      const vn = btn.dataset.removeVar;
      if (slot === "factors" || slot === "covariates") {
        c[slot] = c[slot].filter(x => x !== vn);
        c.interactions = c.interactions.filter(pair => !pair.includes(vn));
        c.timeDepTerms = c.timeDepTerms.filter(td => td.varName !== vn);
      } else {
        c[slot] = null;
        if (slot === "clusterVar") {
          if (c.coxVce === "cluster") c.coxVce = "oim";
          if (c.paramVce === "cluster") c.paramVce = "oim";
        }
      }
      clearErrors();
      rerender();
    });
  });

  mountEl.querySelectorAll("[data-opt-chk]").forEach(chk => {
    chk.addEventListener("change", () => {
      c[chk.dataset.optChk] = chk.checked;
      clearErrors();
      rerender();
    });
  });

  mountEl.querySelectorAll("[data-opt-sel]").forEach(sel => {
    sel.addEventListener("change", () => {
      c[sel.dataset.optSel] = sel.value;
      clearErrors();
      rerender();
    });
  });

  mountEl.querySelectorAll("[data-opt-txt]").forEach(inp => {
    inp.addEventListener("input", () => {
      c[inp.dataset.optTxt] = inp.value;
      clearErrors();
    });
  });

  mountEl.querySelectorAll("[data-opt-num]").forEach(inp => {
    inp.addEventListener("input", () => {
      const v = parseFloat(inp.value);
      if (Number.isFinite(v)) c[inp.dataset.optNum] = v;
      clearErrors();
    });
  });

  mountEl.querySelectorAll("[data-factor-contrast]").forEach(sel => {
    sel.addEventListener("change", () => {
      c.contrastSchemes[sel.dataset.factorContrast] = sel.value;
      rerender();
    });
  });

  mountEl.querySelectorAll("[data-factor-ref]").forEach(sel => {
    sel.addEventListener("change", () => {
      c.refCategories[sel.dataset.factorRef] = sel.value;
      rerender();
    });
  });

  const intAddBtn = mountEl.querySelector("#surv-int-add");
  if (intAddBtn) {
    intAddBtn.addEventListener("click", () => {
      const a = mountEl.querySelector("#surv-int-a")?.value;
      const b = mountEl.querySelector("#surv-int-b")?.value;
      if (!a || !b || a === b) return;
      const key = [a, b].sort().join("|");
      const exists = c.interactions.some(p => p.slice().sort().join("|") === key);
      if (!exists) {
        c.interactions.push([a, b]);
        clearErrors();
        rerender();
      }
    });
  }

  mountEl.querySelectorAll("[data-remove-int]").forEach(btn => {
    btn.addEventListener("click", () => {
      c.interactions.splice(Number(btn.dataset.removeInt), 1);
      rerender();
    });
  });

  const tdAddBtn = mountEl.querySelector("#surv-td-add");
  if (tdAddBtn) {
    tdAddBtn.addEventListener("click", () => {
      const varName = mountEl.querySelector("#surv-td-var")?.value;
      const transform = mountEl.querySelector("#surv-td-tf")?.value || "t";
      const cutoff = parseFloat(mountEl.querySelector("#surv-td-cut")?.value) || 0;
      if (!varName) return;
      const dup = c.timeDepTerms.some(td => td.varName === varName && td.transform === transform && td.cutoff === cutoff);
      if (!dup) {
        c.timeDepTerms.push({ varName, transform, cutoff });
        clearErrors();
        rerender();
      }
    });
  }

  mountEl.querySelectorAll("[data-remove-td]").forEach(btn => {
    btn.addEventListener("click", () => {
      c.timeDepTerms.splice(Number(btn.dataset.removeTd), 1);
      rerender();
    });
  });
}

/* ============================================================================
 * 3. VALIDATION & LIFECYCLE SYNC HOOKS
 * ========================================================================== */

function validateSurvival(dataContext, config) {
  const c = normalizeCustom(config.custom);
  const errors = [];
  const warnings = [];

  if (!c.timeVar) {
    errors.push("Please assign a Time Variable.");
  } else {
    const meta = dataContext.getVariableMeta(c.timeVar);
    if (!meta || meta.dataType !== "number") {
      errors.push(`Time variable "${c.timeVar}" must be numeric.`);
    }
  }

  if (!c.statusVar) {
    errors.push("Please assign a Status (Event) Variable.");
  }

  if (c.timeVar && c.statusVar && c.timeVar === c.statusVar) {
    errors.push("Time and Status variables must be distinct.");
  }

  if (c.eventMode === "single" && String(c.eventValue ?? "").trim() === "") {
    errors.push("Please specify an Event value.");
  } else if (c.eventMode === "list" && String(c.eventValues ?? "").trim() === "") {
    errors.push("Please specify at least one Event value in the list.");
  } else if (c.eventMode === "range") {
    if (!Number.isFinite(Number(c.eventMin)) || !Number.isFinite(Number(c.eventMax))) {
      errors.push("Event range requires valid numeric Min and Max values.");
    }
  }

  if (c.weightVar) {
    const wm = dataContext.getVariableMeta(c.weightVar);
    if (!wm || wm.dataType !== "number") {
      errors.push(`Weight variable "${c.weightVar}" must be numeric.`);
    }
  }

  if (c.mode === "kaplan_meier") {
    if (c.kmRmst && String(c.kmRmstTau).trim() !== "") {
      const tau = Number(c.kmRmstTau);
      if (!Number.isFinite(tau) || tau <= 0) {
        errors.push("RMST Horizon τ must be a positive number.");
      }
    }
    if (c.kmFactorVar) {
      const fm = dataContext.getVariableMeta(c.kmFactorVar);
      if (fm && fm.uniqueCount > 20) {
        warnings.push(`Factor "${c.kmFactorVar}" has ${fm.uniqueCount} unique values; Kaplan-Meier is intended for categorical grouping factors.`);
      }
    }
  } else if (c.mode === "life_tables") {
    if (String(c.ltIntervalWidth).trim() !== "") {
      const w = Number(c.ltIntervalWidth);
      if (!Number.isFinite(w) || w <= 0) {
        errors.push("Life Table interval width must be a positive number.");
      }
    }
    if (String(c.ltMaxTime).trim() !== "") {
      const m = Number(c.ltMaxTime);
      if (!Number.isFinite(m) || m <= 0) {
        errors.push("Life Table display max time must be a positive number.");
      }
    }
  } else if (c.mode === "cox_ph") {
    if (c.factors.length === 0 && c.covariates.length === 0 && c.timeDepTerms.length === 0) {
      errors.push("Cox Proportional Hazards requires at least 1 Factor or Covariate.");
    }
    for (const cv of c.covariates) {
      const cm = dataContext.getVariableMeta(cv);
      if (!cm || cm.dataType !== "number") {
        errors.push(`Covariate "${cv}" must be numeric.`);
      }
    }
    if (c.startTimeVar) {
      const sm = dataContext.getVariableMeta(c.startTimeVar);
      if (!sm || sm.dataType !== "number") {
        errors.push(`Start Time variable "${c.startTimeVar}" must be numeric.`);
      }
    }
    if (c.offsetVar) {
      const om = dataContext.getVariableMeta(c.offsetVar);
      if (!om || om.dataType !== "number") {
        errors.push(`Offset variable "${c.offsetVar}" must be numeric.`);
      }
    }
    if (c.coxMethod !== "enter" && !(c.coxPEntry < c.coxPRemove)) {
      errors.push("Stepwise p Entry must be strictly less than p Removal.");
    }
    if (c.coxVce === "cluster" && !c.clusterVar) {
      errors.push("Cluster-Robust VCE requires a Cluster ID variable.");
    }
    if (c.timeDepTerms.length > 0 && c.coxSchoenfeld) {
      warnings.push("Schoenfeld PH test is skipped when explicit Time-Dependent Covariates (T_COV_) are included.");
    }
  } else if (c.mode === "parametric") {
    for (const cv of c.covariates) {
      const cm = dataContext.getVariableMeta(cv);
      if (!cm || cm.dataType !== "number") {
        errors.push(`Covariate "${cv}" must be numeric.`);
      }
    }
    if (c.startTimeVar) {
      const sm = dataContext.getVariableMeta(c.startTimeVar);
      if (!sm || sm.dataType !== "number") {
        errors.push(`Start Time variable "${c.startTimeVar}" must be numeric.`);
      }
    }
    if (c.offsetVar) {
      const om = dataContext.getVariableMeta(c.offsetVar);
      if (!om || om.dataType !== "number") {
        errors.push(`Offset variable "${c.offsetVar}" must be numeric.`);
      }
    }
    if (c.paramVce === "cluster" && !c.clusterVar) {
      errors.push("Cluster-Robust VCE requires a Cluster ID variable.");
    }
  }

  return { valid: errors.length === 0, errors, warnings };
}

function renameSingle(val, oldName, newName) {
  return val === oldName ? newName : val;
}

function onSurvivalVariableRenamed(config, oldName, newName) {
  if (!config || !config.custom) return;
  const c = config.custom;
  c.timeVar = renameSingle(c.timeVar, oldName, newName);
  c.startTimeVar = renameSingle(c.startTimeVar, oldName, newName);
  c.statusVar = renameSingle(c.statusVar, oldName, newName);
  c.kmFactorVar = renameSingle(c.kmFactorVar, oldName, newName);
  c.strataVar = renameSingle(c.strataVar, oldName, newName);
  c.offsetVar = renameSingle(c.offsetVar, oldName, newName);
  c.weightVar = renameSingle(c.weightVar, oldName, newName);
  c.clusterVar = renameSingle(c.clusterVar, oldName, newName);
  if (Array.isArray(c.factors)) c.factors = c.factors.map(v => renameSingle(v, oldName, newName));
  if (Array.isArray(c.covariates)) c.covariates = c.covariates.map(v => renameSingle(v, oldName, newName));
  if (c.contrastSchemes && c.contrastSchemes[oldName]) {
    c.contrastSchemes[newName] = c.contrastSchemes[oldName];
    delete c.contrastSchemes[oldName];
  }
  if (c.refCategories && c.refCategories[oldName]) {
    c.refCategories[newName] = c.refCategories[oldName];
    delete c.refCategories[oldName];
  }
  if (Array.isArray(c.interactions)) {
    c.interactions = c.interactions.map(pair => pair.map(v => renameSingle(v, oldName, newName)));
  }
  if (Array.isArray(c.timeDepTerms)) {
    c.timeDepTerms = c.timeDepTerms.map(td => ({ ...td, varName: renameSingle(td.varName, oldName, newName) }));
  }
}

function onSurvivalDataMutated(config, variables) {
  if (!config || !config.custom) return;
  const c = config.custom;
  const names = new Set(variables.map(v => v.name));
  const keepSingle = val => (val && names.has(val) ? val : null);

  c.timeVar = keepSingle(c.timeVar);
  c.startTimeVar = keepSingle(c.startTimeVar);
  c.statusVar = keepSingle(c.statusVar);
  c.kmFactorVar = keepSingle(c.kmFactorVar);
  c.strataVar = keepSingle(c.strataVar);
  c.offsetVar = keepSingle(c.offsetVar);
  c.weightVar = keepSingle(c.weightVar);
  c.clusterVar = keepSingle(c.clusterVar);
  if (Array.isArray(c.factors)) c.factors = c.factors.filter(v => names.has(v));
  if (Array.isArray(c.covariates)) c.covariates = c.covariates.filter(v => names.has(v));
  if (Array.isArray(c.interactions)) {
    c.interactions = c.interactions.filter(pair => pair.every(v => names.has(v)));
  }
  if (Array.isArray(c.timeDepTerms)) {
    c.timeDepTerms = c.timeDepTerms.filter(td => names.has(td.varName));
  }
  if (!c.clusterVar) {
    if (c.coxVce === "cluster") c.coxVce = "oim";
    if (c.paramVce === "cluster") c.paramVce = "oim";
  }
}

/* ============================================================================
 * 4. OUTPUT BLOCK BUILDERS (APA TABLES & SVG CHARTS)
 * ========================================================================== */

function buildCaseSummaryBlock(dataset, id = "tbl_case_summary") {
  const pctEv = dataset.nWeighted > 0 ? (dataset.nEvents / dataset.nWeighted) * 100 : 0;
  const pctCens = dataset.nWeighted > 0 ? (dataset.nCensored / dataset.nWeighted) * 100 : 0;
  const pctExcl = dataset.nTotal > 0 ? (dataset.nExcluded / dataset.nTotal) * 100 : 0;

  const rows = [
    { item: "Cases Available in Analysis — Event", n: dataset.nEvents, pct: pctEv },
    { item: "Cases Available in Analysis — Censored", n: dataset.nCensored, pct: pctCens },
    { item: "Total Valid Cases", n: dataset.nWeighted, pct: 100.0 },
    { item: "Excluded Cases (Missing / Invalid Time or Weight)", n: dataset.nExcluded, pct: pctExcl }
  ];

  const notes = [`Event definition: ${dataset.eventDescription} (all other valid values treated as censored).`];
  if (dataset.hasWeights) {
    notes.push(`Weighted analysis (${dataset.weightType}); unweighted valid N = ${dataset.n}, unweighted events = ${dataset.nEventsUnweighted}.`);
  }
  if (dataset.hasLeftTruncation) {
    notes.push("Left-truncated (delayed entry) observations evaluated using counting-process risk sets.");
  }
  if (dataset.hasOffset && dataset.offsetVar) {
    notes.push(`Offset variable: ${dataset.offsetVar} (fixed coefficient = 1).`);
  }

  return {
    id,
    type: "table",
    title: "Case Processing Summary",
    columns: [
      { key: "item", label: "Category", align: "left", format: "text" },
      { key: "n", label: "N", align: "right", format: dataset.weightType === "pweight" ? "number" : "integer", decimals: 2 },
      { key: "pct", label: "Percent (%)", align: "right", format: "number", decimals: 1 }
    ],
    rows,
    footnotes: notes
  };
}

function buildFactorCodingsBlock(dataset) {
  const factorNames = Object.keys(dataset.factorInfo);
  if (factorNames.length === 0) return null;

  let maxCols = 0;
  for (const fv of factorNames) {
    maxCols = Math.max(maxCols, dataset.factorInfo[fv].colLabels.length);
  }
  if (maxCols === 0) return null;

  const columns = [
    { key: "factor", label: "Factor (Contrast)", align: "left", format: "text" },
    { key: "level", label: "Category", align: "left", format: "text" },
    { key: "freq", label: "Frequency", align: "right", format: "number", decimals: dataset.weightType === "pweight" ? 2 : 0 }
  ];
  for (let c = 0; c < maxCols; c++) {
    columns.push({ key: `c_${c}`, label: `(${c + 1})`, align: "right", format: "number", decimals: 3 });
  }

  const rows = [];
  for (const fv of factorNames) {
    const fi = dataset.factorInfo[fv];
    for (let i = 0; i < fi.levels.length; i++) {
      const row = {
        factor: i === 0 ? `${fv} [${fi.scheme}]` : "",
        level: fi.displayLevels[i],
        freq: fi.freqByLevel[i]
      };
      for (let c = 0; c < maxCols; c++) {
        row[`c_${c}`] = c < fi.colLabels.length ? fi.contrastMatrix[i][c] : null;
      }
      rows.push(row);
    }
  }

  return {
    id: "tbl_cat_codings",
    type: "table",
    title: "Categorical Variable Codings",
    columns,
    rows,
    footnotes: ["Parameter coding follows IBM SPSS contrast definitions."]
  };
}

/* ============================================================================
 * 5. EXECUTION ROUTERS BY MODE
 * ========================================================================== */

function runModeKaplanMeier(dataContext, c, ciLevel, runtime) {
  runtime.reportProgress("Preparing Kaplan-Meier survival dataset...");
  const dataset = prepareSurvivalDataset(dataContext, {
    timeVar: c.timeVar,
    statusVar: c.statusVar,
    eventSpec: getEventSpecFromCustom(c),
    factorVars: c.kmFactorVar ? [c.kmFactorVar] : [],
    strataVar: c.strataVar,
    weightVar: c.weightVar,
    weightType: c.weightType
  });

  if (!dataset.valid) {
    return {
      title: "Kaplan-Meier Survival Analysis",
      subtitle: "Invalid data configuration",
      meta: { nUsed: 0, nExcluded: 0 },
      blocks: [{ id: "err_km", type: "notice", level: "error", message: dataset.error }]
    };
  }

  const tests = [];
  if (c.kmLogRank) tests.push("logrank");
  if (c.kmBreslow) tests.push("breslow");
  if (c.kmTaroneWare) tests.push("tarone_ware");
  if (c.kmPetoPeto) tests.push("peto_peto");
  if (c.kmFlemingHarrington) tests.push("fleming_harrington");

  const rmstTau = String(c.kmRmstTau).trim() !== "" ? Number(c.kmRmstTau) : null;

  runtime.reportProgress("Computing Product-Limit estimates and comparison tests...");
  const kmRes = runKaplanMeierAnalysis(dataset, {
    factorVar: c.kmFactorVar,
    ciLevel,
    ciType: c.kmCiType,
    medianCiMethod: c.kmMedianCi,
    rmstTau,
    tests,
    fhRho: Number(c.kmFhRho) || 0,
    fhGamma: Number(c.kmFhGamma) || 0,
    pairwise: c.kmPairwise,
    pairwiseAdjust: c.kmPairwiseAdjust,
    linearTrend: c.kmLinearTrend
  });

  const blocks = [];
  const ciPct = formatCiPct(ciLevel);
  const isPweight = dataset.weightType === "pweight";
  const countFmt = isPweight ? "number" : "integer";
  const groupColLabel = c.strataVar && c.kmFactorVar
    ? `${c.strataVar} | ${c.kmFactorVar}`
    : (c.kmFactorVar || c.strataVar || "Group");

  for (const w of dataset.warnings) {
    blocks.push({ id: `warn_${blocks.length}`, type: "notice", level: "warning", message: w });
  }

  // 1. Case Processing Summary (Grouped or Overall)
  if (c.kmCaseSummary) {
    const rows = kmRes.groups.map(g => ({
      group: g.displayLabel,
      totalN: g.km.totalN,
      events: g.km.totalEvents,
      censored: g.km.totalCensored,
      censPct: g.km.censoredPct
    }));
    if (kmRes.groups.length > 1) {
      rows.push({
        group: "Overall",
        totalN: kmRes.overall.totalN,
        events: kmRes.overall.totalEvents,
        censored: kmRes.overall.totalCensored,
        censPct: kmRes.overall.censoredPct
      });
    }
    const kmCaseNotes = [`Event definition: ${dataset.eventDescription}. Valid N = ${dataset.n}; Excluded = ${dataset.nExcluded}.`];
    if (dataset.hasWeights) {
      kmCaseNotes.push(`Weighted analysis (${dataset.weightType}); unweighted events = ${dataset.nEventsUnweighted}.`);
    }
    blocks.push({
      id: "tbl_km_case_summary",
      type: "table",
      title: "Case Processing Summary",
      columns: [
        { key: "group", label: groupColLabel, align: "left", format: "text" },
        { key: "totalN", label: "Total N", align: "right", format: countFmt, decimals: 2 },
        { key: "events", label: "N of Events", align: "right", format: countFmt, decimals: 2 },
        { key: "censored", label: "Censored N", align: "right", format: countFmt, decimals: 2 },
        { key: "censPct", label: "Censored (%)", align: "right", format: "number", decimals: 1 }
      ],
      rows,
      footnotes: kmCaseNotes
    });
  }

  // 2. Means and Medians for Survival Time
  if (c.kmMeansMedians) {
    const buildRow = (label, km) => ({
      group: label,
      mean: numOrNull(km.mean.mean),
      meanSe: numOrNull(km.mean.se),
      meanLo: numOrNull(km.mean.ciLow),
      meanHi: numOrNull(km.mean.ciHigh),
      median: numOrNull(km.median.estimate),
      medSe: numOrNull(km.median.se),
      medLo: numOrNull(km.median.ciLow),
      medHi: numOrNull(km.median.ciHigh)
    });

    const rows = kmRes.groups.map(g => buildRow(g.displayLabel, g.km));
    if (kmRes.groups.length > 1) {
      rows.push(buildRow("Overall", kmRes.overall));
    }

    blocks.push({
      id: "tbl_km_means_medians",
      type: "table",
      title: `Means and Medians for Survival Time (${ciPct}% CI)`,
      columns: [
        { key: "group", label: groupColLabel, align: "left", format: "text" },
        { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
        { key: "meanSe", label: "Mean SE", align: "right", format: "number", decimals: 3 },
        { key: "meanLo", label: "Mean Lower", align: "right", format: "number", decimals: 3 },
        { key: "meanHi", label: "Mean Upper", align: "right", format: "number", decimals: 3 },
        { key: "median", label: "Median", align: "right", format: "number", decimals: 3 },
        { key: "medSe", label: "Median SE", align: "right", format: "number", decimals: 3 },
        { key: "medLo", label: "Median Lower", align: "right", format: "number", decimals: 3 },
        { key: "medHi", label: "Median Upper", align: "right", format: "number", decimals: 3 }
      ],
      rows,
      footnotes: [
        "Estimation of the mean is limited to the largest survival time if it is censored.",
        `Median CI method: ${c.kmMedianCi === "brookmeyer" ? "Brookmeyer-Crowley (log-log)" : "SPSS Greenwood density approximation"}. Blank median cells indicate survival probability did not reach 0.50.`
      ]
    });
  }

  // 3. Percentiles (25th, 50th, 75th)
  if (c.kmPercentiles) {
    const rows = kmRes.groups.map(g => ({
      group: g.displayLabel,
      p25: numOrNull(g.km.percentiles.p25.estimate),
      p25Se: numOrNull(g.km.percentiles.p25.se),
      p50: numOrNull(g.km.percentiles.p50.estimate),
      p50Se: numOrNull(g.km.percentiles.p50.se),
      p75: numOrNull(g.km.percentiles.p75.estimate),
      p75Se: numOrNull(g.km.percentiles.p75.se)
    }));
    blocks.push({
      id: "tbl_km_percentiles",
      type: "table",
      title: "Survival Time Percentiles",
      columns: [
        { key: "group", label: groupColLabel, align: "left", format: "text" },
        { key: "p25", label: "25% (S=0.75)", align: "right", format: "number", decimals: 3 },
        { key: "p25Se", label: "SE", align: "right", format: "number", decimals: 3 },
        { key: "p50", label: "50% (Median)", align: "right", format: "number", decimals: 3 },
        { key: "p50Se", label: "SE", align: "right", format: "number", decimals: 3 },
        { key: "p75", label: "75% (S=0.25)", align: "right", format: "number", decimals: 3 },
        { key: "p75Se", label: "SE", align: "right", format: "number", decimals: 3 }
      ],
      rows,
      footnotes: ["Percentiles represent event-time quantiles where S(t) first falls to or below 0.75, 0.50, and 0.25."]
    });
  }

  // 4. Overall Comparisons (Log-Rank, Breslow, Tarone-Ware, Peto-Peto, Fleming-Harrington)
  if (kmRes.comparisons.length > 0) {
    const compNotes = ["Test of equality of survival distributions across factor levels."];
    if (isPweight) {
      compNotes.push("Weighted hypergeometric log-rank variance is exact for unweighted/frequency-weighted data and approximate under probability weights (pweight); consider Cox PH with robust VCE for survey-weighted inference.");
    }
    blocks.push({
      id: "tbl_km_comparisons",
      type: "table",
      title: kmRes.hasStrata ? `Overall Comparisons (Stratified by ${c.strataVar})` : "Overall Comparisons",
      columns: [
        { key: "label", label: "Test", align: "left", format: "text" },
        { key: "chiSq", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: kmRes.comparisons.map(r => ({
        label: r.label,
        chiSq: numOrNull(r.chiSq),
        df: r.df,
        p: numOrNull(r.p)
      })),
      footnotes: compNotes
    });
  }

  // 5. Linear Trend Tests
  if (kmRes.trendTests.length > 0) {
    blocks.push({
      id: "tbl_km_trend",
      type: "table",
      title: "Linear Trend for Factor Levels",
      columns: [
        { key: "label", label: "Test", align: "left", format: "text" },
        { key: "chiSq", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: kmRes.trendTests.map(r => ({
        label: r.label,
        chiSq: numOrNull(r.chiSq),
        df: r.df,
        p: numOrNull(r.p)
      })),
      footnotes: ["Single-df trend test across ordered factor levels."]
    });
  }

  // 6. Pairwise Comparisons
  for (const pw of kmRes.pairwiseResults) {
    blocks.push({
      id: `tbl_km_pw_${pw.testType}`,
      type: "table",
      title: `Pairwise Comparisons — ${pw.label}`,
      columns: [
        { key: "pair", label: "Comparison", align: "left", format: "text" },
        { key: "chiSq", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p (Raw)", align: "right", format: "pvalue", decimals: 3 },
        { key: "pAdj", label: "p (Adjusted)", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: pw.rows.map(r => ({
        pair: `${r.group1} vs. ${r.group2}`,
        chiSq: numOrNull(r.chiSq),
        df: r.df,
        p: numOrNull(r.p),
        pAdj: numOrNull(r.pAdj)
      })),
      footnotes: [`Multiple testing adjustment: ${pw.adjustMethod}.`]
    });
  }

  // 7. RMST Comparison Table
  if (c.kmRmst && kmRes.rmstComparison) {
    const rc = kmRes.rmstComparison;
    blocks.push({
      id: "tbl_km_rmst",
      type: "table",
      title: `Restricted Mean Survival Time (RMST) at τ = ${rc.tau.toFixed(3)}`,
      columns: [
        { key: "group", label: c.kmFactorVar || "Group", align: "left", format: "text" },
        { key: "rmst", label: "RMST", align: "right", format: "number", decimals: 3 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
        { key: "ciLow", label: `${ciPct}% CI Lower`, align: "right", format: "number", decimals: 3 },
        { key: "ciHigh", label: `${ciPct}% CI Upper`, align: "right", format: "number", decimals: 3 },
        { key: "diff", label: `Diff vs. ${rc.refGroup}`, align: "right", format: "number", decimals: 3 },
        { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: rc.rows.map(r => ({
        group: r.group,
        rmst: numOrNull(r.rmst),
        se: numOrNull(r.se),
        ciLow: numOrNull(r.ciLow),
        ciHigh: numOrNull(r.ciHigh),
        diff: numOrNull(r.diff),
        z: numOrNull(r.z),
        p: numOrNull(r.p)
      })),
      footnotes: [`RMST computed as area under S(t) over [0, ${rc.tau.toFixed(3)}]. Differences tested against reference group "${rc.refGroup}".`]
    });
  }

  // 8. Detailed Survival Table (Opt-in)
  if (c.kmSurvivalTable) {
    const rows = [];
    for (const g of kmRes.groups) {
      for (const pt of g.km.timePoints) {
        if (pt.nEvents === 0 && pt.nCensored === 0) continue;
        rows.push({
          group: g.displayLabel,
          time: pt.time,
          nRisk: pt.nRisk,
          events: pt.nEvents,
          censored: pt.nCensored,
          surv: pt.surv,
          se: numOrNull(pt.se),
          ciLow: numOrNull(pt.ciLow),
          ciHigh: numOrNull(pt.ciHigh),
          cumHaz: pt.cumHaz
        });
      }
    }
    blocks.push({
      id: "tbl_km_survival_table",
      type: "table",
      title: `Survival Table (Product-Limit & Nelson-Aalen, ${ciPct}% ${c.kmCiType} CI)`,
      columns: [
        { key: "group", label: groupColLabel, align: "left", format: "text" },
        { key: "time", label: c.timeVar, align: "right", format: "number", decimals: 3 },
        { key: "nRisk", label: "At Risk", align: "right", format: countFmt, decimals: 2 },
        { key: "events", label: "Events", align: "right", format: countFmt, decimals: 2 },
        { key: "censored", label: "Censored", align: "right", format: countFmt, decimals: 2 },
        { key: "surv", label: "Survival S(t)", align: "right", format: "number", decimals: 4 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 4 },
        { key: "ciLow", label: "CI Lower", align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: "CI Upper", align: "right", format: "number", decimals: 4 },
        { key: "cumHaz", label: "Cum. Hazard", align: "right", format: "number", decimals: 4 }
      ],
      rows,
      footnotes: ["Standard errors via Greenwood's formula (undefined when S(t) = 0); Cumulative Hazard via Nelson-Aalen estimator."]
    });
  }

  // 9. SVG Plots
  if (c.kmPlotSurvival) {
    blocks.push({
      id: "chart_km_surv",
      type: "chart",
      title: "Kaplan-Meier Survival Curve",
      renderType: "svg",
      svg: buildKmPlotSvg(kmRes, {
        plotType: "survival",
        timeLabel: c.timeVar,
        showCensored: c.kmShowCensored,
        showCiBand: c.kmShowCiBand,
        showRiskTable: c.kmShowRiskTable
      }),
      footnotes: [c.kmShowCensored ? "Plus (+) symbols indicate right-censored observations." : ""]
    });
  }
  if (c.kmPlotOneMinus) {
    blocks.push({
      id: "chart_km_oneminus",
      type: "chart",
      title: "One Minus Survival Function (Cumulative Incidence)",
      renderType: "svg",
      svg: buildKmPlotSvg(kmRes, {
        plotType: "one_minus_survival",
        timeLabel: c.timeVar,
        showCensored: c.kmShowCensored,
        showCiBand: c.kmShowCiBand,
        showRiskTable: false
      }),
      footnotes: []
    });
  }
  if (c.kmPlotCumHaz) {
    blocks.push({
      id: "chart_km_cumhaz",
      type: "chart",
      title: "Nelson-Aalen Cumulative Hazard Function",
      renderType: "svg",
      svg: buildKmPlotSvg(kmRes, {
        plotType: "cum_hazard",
        timeLabel: c.timeVar,
        showCensored: c.kmShowCensored,
        showCiBand: false,
        showRiskTable: false
      }),
      footnotes: []
    });
  }
  if (c.kmPlotLml) {
    blocks.push({
      id: "chart_km_lml",
      type: "chart",
      title: "Log-Minus-Log Survival Plot",
      renderType: "svg",
      svg: buildKmPlotSvg(kmRes, {
        plotType: "log_minus_log",
        timeLabel: c.timeVar,
        showCensored: false,
        showCiBand: false,
        showRiskTable: false
      }),
      footnotes: ["Parallel curves across groups are consistent with the proportional hazards assumption."]
    });
  }

  return {
    title: "Survival Analysis — Kaplan-Meier",
    subtitle: `Time: ${c.timeVar} | Status: ${c.statusVar} (Event = ${dataset.eventDescription})${c.kmFactorVar ? ` | Factor: ${c.kmFactorVar}` : ""}${c.strataVar ? ` | Strata: ${c.strataVar}` : ""}`,
    meta: { nUsed: dataset.n, nExcluded: dataset.nExcluded },
    blocks
  };
}

function runModeLifeTables(dataContext, c, runtime) {
  runtime.reportProgress("Computing Actuarial Life Tables...");
  const dataset = prepareSurvivalDataset(dataContext, {
    timeVar: c.timeVar,
    statusVar: c.statusVar,
    eventSpec: getEventSpecFromCustom(c),
    factorVars: c.kmFactorVar ? [c.kmFactorVar] : [],
    weightVar: c.weightVar,
    weightType: c.weightType
  });

  if (!dataset.valid) {
    return {
      title: "Survival Analysis — Life Tables",
      subtitle: "Invalid data configuration",
      meta: { nUsed: 0, nExcluded: 0 },
      blocks: [{ id: "err_lt", type: "notice", level: "error", message: dataset.error }]
    };
  }

  const ltRes = runLifeTablesAnalysis(dataset, {
    factorVar: c.kmFactorVar,
    intervalWidth: String(c.ltIntervalWidth).trim() !== "" ? Number(c.ltIntervalWidth) : null,
    maxTime: String(c.ltMaxTime).trim() !== "" ? Number(c.ltMaxTime) : null,
    pairwise: c.ltPairwise,
    pairwiseAdjust: c.ltPairwiseAdjust
  });

  const blocks = [];
  const cntDec = dataset.weightType === "pweight" ? 2 : 1;
  blocks.push(buildCaseSummaryBlock(dataset, "tbl_lt_case"));

  if (c.ltTable) {
    const rows = [];
    for (const g of ltRes.groups) {
      for (const r of g.table.rows) {
        rows.push({
          group: g.groupLabel,
          start: r.start,
          entering: r.entering,
          withdrawing: r.withdrawing,
          exposed: r.exposed,
          events: r.termEvents,
          propTerm: r.propTerm,
          propSurv: r.propSurv,
          cumSurv: r.cumSurv,
          seCumSurv: r.seCumSurv,
          pdf: numOrNull(r.pdf),
          hazard: numOrNull(r.hazard)
        });
      }
    }
    blocks.push({
      id: "tbl_lt_main",
      type: "table",
      title: `Actuarial Life Table (Interval Width = ${ltRes.width})`,
      columns: [
        { key: "group", label: c.kmFactorVar || "Group", align: "left", format: "text" },
        { key: "start", label: "Interval Start", align: "right", format: "number", decimals: 2 },
        { key: "entering", label: "Entering", align: "right", format: "number", decimals: cntDec },
        { key: "withdrawing", label: "Withdrawing", align: "right", format: "number", decimals: cntDec },
        { key: "exposed", label: "Exposed to Risk", align: "right", format: "number", decimals: cntDec },
        { key: "events", label: "Terminal Events", align: "right", format: "number", decimals: cntDec },
        { key: "propTerm", label: "Prop. Term.", align: "right", format: "number", decimals: 3 },
        { key: "propSurv", label: "Prop. Surv.", align: "right", format: "number", decimals: 3 },
        { key: "cumSurv", label: "Cum. Surv.", align: "right", format: "number", decimals: 3 },
        { key: "seCumSurv", label: "SE", align: "right", format: "number", decimals: 3 },
        { key: "pdf", label: "Density", align: "right", format: "number", decimals: 4 },
        { key: "hazard", label: "Hazard", align: "right", format: "number", decimals: 4 }
      ],
      rows,
      footnotes: ["Computed via IBM SPSS SURVIVAL actuarial method: Exposed = Entering − 0.5 × Withdrawing."]
    });
  }

  if (c.ltMedians) {
    blocks.push({
      id: "tbl_lt_medians",
      type: "table",
      title: "Median Survival Time",
      columns: [
        { key: "group", label: c.kmFactorVar || "Group", align: "left", format: "text" },
        { key: "totalN", label: "Total N", align: "right", format: "number", decimals: cntDec },
        { key: "events", label: "Terminal Events", align: "right", format: "number", decimals: cntDec },
        { key: "median", label: "Median Survival Time", align: "right", format: "text" }
      ],
      rows: ltRes.groups.map(g => ({
        group: g.groupLabel,
        totalN: g.table.totalN,
        events: g.table.totalEvents,
        median: g.table.medianReached && Number.isFinite(g.table.medianTime)
          ? g.table.medianTime.toFixed(3)
          : `${g.table.lastIntervalStart.toFixed(2)}+`
      })),
      footnotes: ["A '+' suffix indicates the median survival time exceeds the start of the last interval."]
    });
  }

  if (c.ltWilcoxon && ltRes.overallTest && ltRes.overallTest.valid) {
    blocks.push({
      id: "tbl_lt_wilcoxon",
      type: "table",
      title: "Overall Comparisons — Wilcoxon (Gehan)",
      columns: [
        { key: "test", label: "Test", align: "left", format: "text" },
        { key: "stat", label: "Wilcoxon (Gehan) Statistic", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: [{
        test: "Wilcoxon (Gehan / Lee-Desu)",
        stat: numOrNull(ltRes.overallTest.stat),
        df: ltRes.overallTest.df,
        p: numOrNull(ltRes.overallTest.p)
      }],
      footnotes: ["Lee-Desu (1972) generalized Wilcoxon statistic matching IBM SPSS SURVIVAL."]
    });
  }

  if (c.ltPairwise && ltRes.pairwiseTests.length > 0) {
    blocks.push({
      id: "tbl_lt_pairwise",
      type: "table",
      title: "Pairwise Comparisons — Wilcoxon (Gehan)",
      columns: [
        { key: "pair", label: "Comparison", align: "left", format: "text" },
        { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p (Raw)", align: "right", format: "pvalue", decimals: 3 },
        { key: "pAdj", label: "p (Adjusted)", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: ltRes.pairwiseTests.map(r => ({
        pair: `${r.group1} vs. ${r.group2}`,
        stat: numOrNull(r.stat),
        df: r.df,
        p: numOrNull(r.p),
        pAdj: numOrNull(r.pAdj)
      })),
      footnotes: [`Multiple testing adjustment: ${ltRes.pairwiseAdjust}.`]
    });
  }

  if (c.ltPlotSurvival) {
    blocks.push({
      id: "chart_lt_surv",
      type: "chart",
      title: "Life Table Survival Function",
      renderType: "svg",
      svg: buildLifeTablePlotSvg(ltRes, { plotType: "survival", timeLabel: c.timeVar }),
      footnotes: []
    });
  }
  if (c.ltPlotHazard) {
    blocks.push({
      id: "chart_lt_haz",
      type: "chart",
      title: "Life Table Hazard Function",
      renderType: "svg",
      svg: buildLifeTablePlotSvg(ltRes, { plotType: "hazard", timeLabel: c.timeVar }),
      footnotes: []
    });
  }
  if (c.ltPlotDensity) {
    blocks.push({
      id: "chart_lt_pdf",
      type: "chart",
      title: "Life Table Probability Density Function",
      renderType: "svg",
      svg: buildLifeTablePlotSvg(ltRes, { plotType: "density", timeLabel: c.timeVar }),
      footnotes: []
    });
  }

  return {
    title: "Survival Analysis — Actuarial Life Tables",
    subtitle: `Time: ${c.timeVar} | Interval Width: ${ltRes.width}${c.kmFactorVar ? ` | Factor: ${c.kmFactorVar}` : ""}`,
    meta: { nUsed: dataset.n, nExcluded: dataset.nExcluded },
    blocks
  };
}

function runModeCoxPh(dataContext, c, ciLevel, runtime) {
  runtime.reportProgress("Preparing Cox PH design matrix...");
  const modelTerms = [
    ...c.factors.map(v => [v]),
    ...c.covariates.map(v => [v]),
    ...c.interactions
  ];

  const dataset = prepareSurvivalDataset(dataContext, {
    timeVar: c.timeVar,
    startTimeVar: c.startTimeVar,
    statusVar: c.statusVar,
    eventSpec: getEventSpecFromCustom(c),
    factorVars: c.factors,
    covariateVars: c.covariates,
    strataVar: c.strataVar,
    offsetVar: c.offsetVar,
    weightVar: c.weightVar,
    weightType: c.weightType,
    clusterVar: c.clusterVar,
    contrastSchemes: c.contrastSchemes,
    refCategories: c.refCategories,
    modelTerms,
    timeDepTerms: c.timeDepTerms,
    includeIntercept: false
  });

  if (!dataset.valid) {
    return {
      title: "Cox Proportional Hazards Regression",
      subtitle: "Invalid data configuration",
      meta: { nUsed: 0, nExcluded: 0 },
      blocks: [{ id: "err_cox", type: "notice", level: "error", message: dataset.error }]
    };
  }

  if (dataset.nEventsUnweighted < 1) {
    return {
      title: "Cox Proportional Hazards Regression",
      subtitle: "No events observed",
      meta: { nUsed: dataset.n, nExcluded: dataset.nExcluded },
      blocks: [{ id: "err_cox_ev", type: "notice", level: "error", message: "No events matched the Event definition; Cox partial likelihood cannot be estimated." }]
    };
  }

  runtime.reportProgress("Estimating Cox Partial Likelihood...");
  const stepRes = runCoxStepwiseSelection(dataset, {
    method: c.coxMethod,
    ties: c.coxTies,
    vceType: c.coxVce,
    pEntry: Number(c.coxPEntry) || 0.05,
    pRemove: Number(c.coxPRemove) || 0.10
  });
  const fit = stepRes.finalFit;
  const blocks = [];
  const ciPct = formatCiPct(ciLevel);
  const isPweight = dataset.weightType === "pweight";

  for (const w of [...dataset.warnings, ...fit.warnings]) {
    blocks.push({ id: `warn_cox_${blocks.length}`, type: "notice", level: "warning", message: w });
  }

  // 1. Case Processing Summary
  if (c.coxCaseSummary) {
    blocks.push(buildCaseSummaryBlock(dataset, "tbl_cox_case"));
  }

  // 2. Categorical Variable Codings
  if (c.coxCatCodings) {
    const codBlock = buildFactorCodingsBlock(dataset);
    if (codBlock) blocks.push(codBlock);
  }

  // 3. Stepwise Selection History (if stepwise method)
  if (c.coxMethod !== "enter" && stepRes.steps.length > 0) {
    blocks.push({
      id: "tbl_cox_stepwise",
      type: "table",
      title: `Stepwise Selection History (${c.coxMethod.replace("_", " ").toUpperCase()})`,
      columns: [
        { key: "step", label: "Step", align: "right", format: "integer" },
        { key: "action", label: "Action", align: "left", format: "text" },
        { key: "term", label: "Term", align: "left", format: "text" },
        { key: "stat", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 },
        { key: "neg2LL", label: "−2 Log Likelihood", align: "right", format: "number", decimals: 3 }
      ],
      rows: stepRes.steps.map(s => ({
        step: s.step,
        action: s.action,
        term: s.term,
        stat: numOrNull(s.stat),
        df: s.df,
        p: numOrNull(s.p),
        neg2LL: numOrNull(s.neg2LL)
      })),
      footnotes: [`Selection criteria: p Entry = ${c.coxPEntry}, p Removal = ${c.coxPRemove}.`]
    });
  }

  if (fit.p === 0) {
    blocks.push({
      id: "notice_cox_empty",
      type: "notice",
      level: "info",
      message: "No predictors remained in the final model after stepwise selection."
    });
    return {
      title: "Cox Proportional Hazards Regression",
      subtitle: `Ties: ${c.coxTies} | Method: ${c.coxMethod}`,
      meta: { nUsed: dataset.n, nExcluded: dataset.nExcluded },
      blocks
    };
  }

  // 4. Omnibus Tests of Model Coefficients
  if (c.coxOmnibus) {
    const omniNotes = [
      `−2 Log ${isPweight ? "Pseudo-" : ""}Likelihood: Null = ${fit.neg2LLNull.toFixed(3)}, Full = ${fit.neg2LL.toFixed(3)}. Ties method: ${fit.ties}.${c.strataVar ? ` Stratified by ${c.strataVar}.` : ""}${c.offsetVar ? ` Offset: ${c.offsetVar}.` : ""}`
    ];
    if (isPweight) {
      omniNotes.push("Under probability weights (pweight), likelihood-ratio statistics are pseudo-LR; use the robust/cluster Wald test for primary inference.");
    }
    blocks.push({
      id: "tbl_cox_omnibus",
      type: "table",
      title: "Omnibus Tests of Model Coefficients",
      columns: [
        { key: "test", label: "Global Test", align: "left", format: "text" },
        { key: "chiSq", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: [
        { test: `${isPweight ? "Pseudo-" : ""}Likelihood Ratio Test (Change from Null)`, chiSq: numOrNull(fit.lrt.stat), df: fit.lrt.df, p: numOrNull(fit.lrt.p) },
        { test: "Overall Score (Log-Rank) Test", chiSq: numOrNull(fit.scoreTest.stat), df: fit.scoreTest.df, p: numOrNull(fit.scoreTest.p) },
        { test: `Wald Test (${fit.vceType.toUpperCase()} VCE)`, chiSq: numOrNull(fit.waldTest.stat), df: fit.waldTest.df, p: numOrNull(fit.waldTest.p) }
      ],
      footnotes: omniNotes
    });
  }

  // 5. Variables in the Equation (with Exp(B)/HR & CI)
  const paramRows = buildCoxParameterRows(fit, ciLevel);
  if (c.coxParams) {
    const vceNote = fit.vceType === "cluster"
      ? `Cluster-robust SE adjusted for ${fit.numClusters} clusters in "${c.clusterVar}".`
      : fit.vceType === "robust"
        ? "Lin-Wei robust sandwich standard errors."
        : "Model-based Observed Information Matrix (OIM) standard errors.";
    const pNotes = [vceNote];
    if (c.offsetVar) pNotes.push(`Offset variable: ${c.offsetVar} (fixed coefficient = 1).`);
    pNotes.push(`Converged in ${fit.iterations} iterations.`);

    blocks.push({
      id: "tbl_cox_params",
      type: "table",
      title: `Variables in the Equation (${ciPct}% CI for Exp(B))`,
      columns: [
        { key: "term", label: "Variable", align: "left", format: "text" },
        { key: "b", label: "B", align: "right", format: "number", decimals: 4 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 4 },
        { key: "wald", label: "Wald", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 },
        { key: "hr", label: "Exp(B) / HR", align: "right", format: "number", decimals: 4 },
        { key: "ciLow", label: `${ciPct}% Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciPct}% Upper`, align: "right", format: "number", decimals: 4 }
      ],
      rows: paramRows.map(r => ({
        term: r.term,
        b: numOrNull(r.b),
        se: numOrNull(r.se),
        wald: numOrNull(r.wald),
        df: r.df,
        p: numOrNull(r.p),
        hr: numOrNull(r.hr),
        ciLow: numOrNull(r.ciLow),
        ciHigh: numOrNull(r.ciHigh)
      })),
      footnotes: pNotes
    });
  }

  // 6. Fit Metrics & Harrell's C-Index
  if (c.coxFitMetrics) {
    runtime.reportProgress("Computing Harrell's C-Index and fit criteria...");
    const fm = computeCoxFitMetrics(dataset, fit);
    const rows = [
      { metric: `Log Partial ${isPweight ? "Pseudo-" : ""}Likelihood (Null)`, value: numOrNull(fm.logLikNull) },
      { metric: `Log Partial ${isPweight ? "Pseudo-" : ""}Likelihood (Full)`, value: numOrNull(fm.logLikFull) },
      { metric: "AIC", value: numOrNull(fm.aic) },
      { metric: "AICc (Event-Adjusted)", value: numOrNull(fm.aicc) },
      { metric: "BIC (Volinsky-Raftery, d = Events)", value: numOrNull(fm.bicEvents) },
      { metric: "BIC (Total N)", value: numOrNull(fm.bicN) },
      { metric: "Cox & Snell Pseudo R²", value: numOrNull(fm.coxSnellR2) },
      { metric: "Nagelkerke Pseudo R²", value: numOrNull(fm.nagelkerkeR2) },
      { metric: "O'Quigley-Xu-Stare R² (Event-Based)", value: numOrNull(fm.oxsR2) }
    ];
    if (fm.concordance && Number.isFinite(fm.concordance.cIndex)) {
      rows.push(
        { metric: "Harrell's Concordance (C-Index)", value: numOrNull(fm.concordance.cIndex) },
        { metric: "C-Index SE (Infinitesimal Jackknife)", value: numOrNull(fm.concordance.se) },
        { metric: "Somers' Dxy", value: numOrNull(fm.concordance.somersD) }
      );
    }
    blocks.push({
      id: "tbl_cox_fit",
      type: "table",
      title: "Model Fit Criteria & Concordance",
      columns: [
        { key: "metric", label: "Metric", align: "left", format: "text" },
        { key: "value", label: "Value", align: "right", format: "number", decimals: 4 }
      ],
      rows,
      footnotes: [
        "Volinsky-Raftery BIC penalizes by ln(number of events), matching R survival; BIC (Total N) matches STATA estat ic.",
        dataset.hasLeftTruncation ? "Harrell's C-Index accounts for counting-process left-truncation (Start Time < event time)." : ""
      ].filter(Boolean)
    });
  }

  // 7. Type III Model Effects
  if (c.coxTypeIII) {
    runtime.reportProgress("Computing Type III Wald & LR tests...");
    const t3 = computeCoxTypeIIIEffects(dataset, fit, { includeLR: true });
    blocks.push({
      id: "tbl_cox_type3",
      type: "table",
      title: "Tests of Model Effects (Type III)",
      columns: [
        { key: "term", label: "Source", align: "left", format: "text" },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "waldChiSq", label: "Wald Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "waldP", label: "Wald Sig.", align: "right", format: "pvalue", decimals: 3 },
        { key: "lrChiSq", label: isPweight ? "Pseudo-LR Chi-Square" : "LR Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "lrP", label: isPweight ? "Pseudo-LR Sig." : "LR Sig.", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: t3.map(r => ({
        term: r.term,
        df: r.df,
        waldChiSq: numOrNull(r.waldChiSq),
        waldP: numOrNull(r.waldP),
        lrChiSq: numOrNull(r.lrChiSq),
        lrP: numOrNull(r.lrP)
      })),
      footnotes: ["LR tests compare the full model against the reduced model omitting each term."]
    });
  }

  // 8. Grambsch-Therneau Schoenfeld PH Test
  let zphRes = null;
  if (c.coxSchoenfeld || c.coxPlotSchoenfeld) {
    if (dataset.timeDepMeta.length > 0) {
      blocks.push({
        id: "notice_zph_td",
        type: "notice",
        level: "info",
        message: "Grambsch-Therneau Schoenfeld PH test was skipped because explicit Time-Dependent Covariates (T_COV_) are present in the model."
      });
    } else {
      runtime.reportProgress("Evaluating Grambsch-Therneau Schoenfeld PH assumption...");
      zphRes = computeSchoenfeldPhTest(dataset, fit, { transform: c.coxSchoenfeldTransform });
      if (c.coxSchoenfeld) {
        if (zphRes.valid) {
          const zRows = [
            ...zphRes.covariateRows.map(r => ({
              term: r.term,
              rho: numOrNull(r.rho),
              chiSq: numOrNull(r.chiSq),
              df: r.df,
              p: numOrNull(r.p)
            })),
            {
              term: zphRes.globalRow.term,
              rho: null,
              chiSq: numOrNull(zphRes.globalRow.chiSq),
              df: zphRes.globalRow.df,
              p: numOrNull(zphRes.globalRow.p)
            }
          ];
          blocks.push({
            id: "tbl_cox_zph",
            type: "table",
            title: `Proportional Hazards Assumption Test (Schoenfeld — ${zphRes.transform})`,
            columns: [
              { key: "term", label: "Covariate", align: "left", format: "text" },
              { key: "rho", label: "rho", align: "right", format: "number", decimals: 4 },
              { key: "chiSq", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: zRows,
            footnotes: [
              `Exact Grambsch-Therneau (1994) score test with per-event-time information matrices (R survival::cox.zph v3 parity; rho matches STATA estat phtest). Time transform: ${zphRes.transform}.`
            ]
          });
        } else {
          blocks.push({ id: "notice_zph_err", type: "notice", level: "warning", message: zphRes.message });
        }
      }
    }
  }

  // 9. Collinearity (GVIF)
  if (c.coxGvif && fit.p >= 2) {
    const gvifRows = computeCoxGvif(dataset, fit);
    if (gvifRows.length > 0) {
      blocks.push({
        id: "tbl_cox_gvif",
        type: "table",
        title: "Collinearity Diagnostics (GVIF)",
        columns: [
          { key: "term", label: "Term", align: "left", format: "text" },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "gvif", label: "GVIF", align: "right", format: "number", decimals: 3 },
          { key: "adjGvif", label: "GVIF^(1/(2·df))", align: "right", format: "number", decimals: 3 },
          { key: "tolerance", label: "Tolerance", align: "right", format: "number", decimals: 3 }
        ],
        rows: gvifRows.map(r => ({
          term: r.term,
          df: r.df,
          gvif: numOrNull(r.gvif),
          adjGvif: numOrNull(r.adjGvif),
          tolerance: numOrNull(r.tolerance)
        })),
        footnotes: ["Fox & Monette (1992) Generalized VIF derived from the Cox model covariance matrix."]
      });
    }
  }

  // 10. Baseline Survival / Hazard Table
  if (c.coxBaselineTable && fit.baselineByStratum) {
    const rows = [];
    for (const st of fit.baselineByStratum) {
      for (const r of st.rows) {
        rows.push({
          stratum: st.stratumLabel,
          time: r.time,
          events: r.events,
          cumH0: r.cumH0,
          surv0: r.surv0,
          cumHMean: r.cumHMean,
          survMean: r.survMean
        });
      }
    }
    blocks.push({
      id: "tbl_cox_baseline",
      type: "table",
      title: "Baseline Cumulative Hazard and Survival Table",
      columns: [
        { key: "stratum", label: "Stratum", align: "left", format: "text" },
        { key: "time", label: c.timeVar, align: "right", format: "number", decimals: 3 },
        { key: "events", label: "Events", align: "right", format: "number", decimals: isPweight ? 2 : 0 },
        { key: "cumH0", label: "H₀(t) [X=0]", align: "right", format: "number", decimals: 4 },
        { key: "surv0", label: "S₀(t) [X=0]", align: "right", format: "number", decimals: 4 },
        { key: "cumHMean", label: "H(t) [Mean X]", align: "right", format: "number", decimals: 4 },
        { key: "survMean", label: "S(t) [Mean X]", align: "right", format: "number", decimals: 4 }
      ],
      rows,
      footnotes: ["Breslow/Efron baseline hazard estimator evaluated at X = 0 and at the covariate means."]
    });
  }

  // 11. Casewise Residuals & Influential Cases
  let casewise = null;
  if (c.coxCasewise || c.coxPlotCoxSnell || c.coxPlotDeviance || c.coxPlotMartingale) {
    casewise = computeCoxCasewiseDiagnostics(dataset, fit);
    if (c.coxCasewise && casewise) {
      if (casewise.flagged.length > 0) {
        blocks.push({
          id: "tbl_cox_casewise",
          type: "table",
          title: "Casewise Diagnostics (Flagged Outliers / High Influence)",
          columns: [
            { key: "caseNum", label: "Case #", align: "right", format: "integer" },
            { key: "time", label: c.timeVar, align: "right", format: "number", decimals: 3 },
            { key: "event", label: "Event", align: "right", format: "integer" },
            { key: "linearPred", label: "Linear Pred (Xβ)", align: "right", format: "number", decimals: 3 },
            { key: "coxSnell", label: "Cox-Snell", align: "right", format: "number", decimals: 4 },
            { key: "martingale", label: "Martingale", align: "right", format: "number", decimals: 4 },
            { key: "deviance", label: "Deviance", align: "right", format: "number", decimals: 3 },
            { key: "maxStdDfbeta", label: "Max |Std DFBETA|", align: "right", format: "number", decimals: 3 }
          ],
          rows: casewise.flagged.map(r => ({
            caseNum: r.caseNum,
            time: r.time,
            event: r.event,
            linearPred: r.linearPred,
            coxSnell: r.coxSnell,
            martingale: r.martingale,
            deviance: r.deviance,
            maxStdDfbeta: r.maxStdDfbeta
          })),
          footnotes: [
            `Flagged cases with |Deviance Residual| > 2.5 or Max |Standardized DFBETA| > ${casewise.dfbCutoff.toFixed(3)} (top 30 shown). Standardized DFBETA is scaled by model-based SE.`
          ]
        });
      } else {
        blocks.push({
          id: "notice_cox_casewise",
          type: "notice",
          level: "info",
          message: `No cases exceeded diagnostic thresholds (|Deviance Residual| > 2.5 or Max |Std DFBETA| > ${casewise.dfbCutoff.toFixed(3)}).`
        });
      }
    }
  }

  // 12. SVG Plots
  if (c.coxPlotSurvival) {
    blocks.push({
      id: "chart_cox_surv",
      type: "chart",
      title: "Cox Survival Function at Mean of Covariates",
      renderType: "svg",
      svg: buildCoxAdjustedSurvivalSvg(fit, { plotType: "survival", timeLabel: c.timeVar }),
      footnotes: []
    });
  }
  if (c.coxPlotCumHaz) {
    blocks.push({
      id: "chart_cox_cumhaz",
      type: "chart",
      title: "Cox Cumulative Hazard Function at Mean of Covariates",
      renderType: "svg",
      svg: buildCoxAdjustedSurvivalSvg(fit, { plotType: "cum_hazard", timeLabel: c.timeVar }),
      footnotes: []
    });
  }
  if (c.coxPlotForest) {
    const svg = buildForestPlotSvg(paramRows, {
      title: `Cox Hazard Ratios (${ciPct}% CI)`,
      xLabel: "Hazard Ratio (Log Scale)",
      ratioKey: "hr"
    });
    if (svg) {
      blocks.push({ id: "chart_cox_forest", type: "chart", title: "Hazard Ratio Forest Plot", renderType: "svg", svg, footnotes: [] });
    }
  }
  if (c.coxPlotSchoenfeld && zphRes && zphRes.valid) {
    const maxPlots = Math.min(zphRes.colNames.length, 6);
    for (let j = 0; j < maxPlots; j++) {
      blocks.push({
        id: `chart_cox_zph_${j}`,
        type: "chart",
        title: `Scaled Schoenfeld Residuals — ${zphRes.colNames[j]}`,
        renderType: "svg",
        svg: buildSchoenfeldPlotSvg(zphRes, j, { timeLabel: c.timeVar }),
        footnotes: ["Dashed red line: model β estimate; solid blue curve with shaded band: LOWESS smooth ± 95% CI."]
      });
    }
  }
  if (c.coxPlotCoxSnell && casewise) {
    blocks.push({
      id: "chart_cox_cs",
      type: "chart",
      title: "Cox-Snell Residuals Goodness-of-Fit Plot",
      renderType: "svg",
      svg: buildCoxSnellGofSvg(casewise.coxSnell, dataset.events, dataset.weights),
      footnotes: ["Dashed 45° reference line represents the unit Exponential(1) cumulative hazard."]
    });
  }
  if (c.coxPlotDeviance && casewise) {
    blocks.push({
      id: "chart_cox_dev",
      type: "chart",
      title: "Deviance Residuals vs. Linear Predictor",
      renderType: "svg",
      svg: buildResidualDiagnosticSvg(casewise, { type: "deviance" }),
      footnotes: ["Blue markers: events; gray markers: censored cases."]
    });
  }
  if (c.coxPlotMartingale && casewise) {
    blocks.push({
      id: "chart_cox_mart",
      type: "chart",
      title: "Martingale Residuals vs. Linear Predictor",
      renderType: "svg",
      svg: buildResidualDiagnosticSvg(casewise, { type: "martingale" }),
      footnotes: ["Blue markers: events; gray markers: censored cases."]
    });
  }

  return {
    title: "Survival Analysis — Cox Proportional Hazards",
    subtitle: `Time: ${c.timeVar} | Ties: ${c.coxTies} | VCE: ${fit.vceType.toUpperCase()}${c.strataVar ? ` | Strata: ${c.strataVar}` : ""}${c.offsetVar ? ` | Offset: ${c.offsetVar}` : ""}`,
    meta: { nUsed: dataset.n, nExcluded: dataset.nExcluded },
    blocks
  };
}

function runModeParametric(dataContext, c, ciLevel, runtime) {
  runtime.reportProgress("Preparing Parametric Survival dataset...");
  const modelTerms = [
    ...c.factors.map(v => [v]),
    ...c.covariates.map(v => [v]),
    ...c.interactions
  ];

  const dataset = prepareSurvivalDataset(dataContext, {
    timeVar: c.timeVar,
    startTimeVar: c.startTimeVar,
    statusVar: c.statusVar,
    eventSpec: getEventSpecFromCustom(c),
    factorVars: c.factors,
    covariateVars: c.covariates,
    offsetVar: c.offsetVar,
    weightVar: c.weightVar,
    weightType: c.weightType,
    clusterVar: c.clusterVar,
    contrastSchemes: c.contrastSchemes,
    refCategories: c.refCategories,
    modelTerms,
    includeIntercept: true,
    requirePositiveTime: true
  });

  if (!dataset.valid) {
    return {
      title: "Parametric Survival Regression",
      subtitle: "Invalid data configuration",
      meta: { nUsed: 0, nExcluded: 0 },
      blocks: [{ id: "err_param", type: "notice", level: "error", message: dataset.error }]
    };
  }

  if (dataset.nEventsUnweighted < 1) {
    return {
      title: "Parametric Survival Regression",
      subtitle: "No events observed",
      meta: { nUsed: dataset.n, nExcluded: dataset.nExcluded },
      blocks: [{ id: "err_param_ev", type: "notice", level: "error", message: "No events matched the Event definition; parametric MLE cannot be estimated." }]
    };
  }

  runtime.reportProgress(`Fitting ${c.paramDist} survival MLE...`);
  const fit = fitParametricSurvivalModel(dataset, {
    distribution: c.paramDist,
    vceType: c.paramVce,
    ciLevel
  });

  const blocks = [];
  const ciPct = formatCiPct(ciLevel);
  const isPH = fit.distMeta.metric === "PH";
  const isPweight = dataset.weightType === "pweight";
  const ratioHeader = isPH ? "Hazard Ratio" : "Time Ratio";

  for (const w of [...dataset.warnings, ...fit.warnings]) {
    blocks.push({ id: `warn_par_${blocks.length}`, type: "notice", level: "warning", message: w });
  }
  if (dataset.nExcludedInvalidTime > 0) {
    blocks.push({
      id: "notice_par_pos",
      type: "notice",
      level: "info",
      message: `${dataset.nExcludedInvalidTime} observation(s) with Time ≤ 0 were excluded (parametric survival models require strictly positive survival times).`
    });
  }

  // 1. Case Processing Summary
  if (c.paramCaseSummary) {
    blocks.push(buildCaseSummaryBlock(dataset, "tbl_par_case"));
  }

  // 2. Categorical Variable Codings
  const codBlock = buildFactorCodingsBlock(dataset);
  if (codBlock && c.paramParams) blocks.push(codBlock);

  // 3. Model Fit Summary
  if (c.paramModelFit) {
    const rows = [
      { metric: "Distribution", value: fit.distMeta.label },
      { metric: "Parameterization", value: isPH ? "Proportional Hazards (PH)" : "Accelerated Failure Time (AFT)" },
      { metric: `Log ${isPweight ? "Pseudo-" : ""}Likelihood (Null Model)`, value: fit.logLikNull.toFixed(4) },
      { metric: `Log ${isPweight ? "Pseudo-" : ""}Likelihood (Full Model)`, value: fit.logLik.toFixed(4) },
      { metric: isPweight ? "Pseudo-LR Chi-Square" : "Likelihood Ratio Chi-Square", value: fit.lrt.df > 0 ? `${fit.lrt.stat.toFixed(3)} (df = ${fit.lrt.df}, p = ${fit.lrt.p < 0.001 ? "< .001" : fit.lrt.p.toFixed(3)})` : "—" },
      { metric: `Wald Chi-Square (${fit.vceType.toUpperCase()})`, value: fit.waldTest.df > 0 ? `${fit.waldTest.stat.toFixed(3)} (df = ${fit.waldTest.df}, p = ${fit.waldTest.p < 0.001 ? "< .001" : fit.waldTest.p.toFixed(3)})` : "—" },
      { metric: "AIC", value: fit.aic.toFixed(3) },
      { metric: "AICc", value: Number.isFinite(fit.aicc) ? fit.aicc.toFixed(3) : "—" },
      { metric: `BIC (N = ${fit.nForIc})`, value: fit.bic.toFixed(3) }
    ];
    if (Number.isFinite(fit.mcfaddenR2)) {
      rows.push({ metric: "McFadden Pseudo R²", value: fit.mcfaddenR2.toFixed(4) });
    }
    if (c.paramCIndex) {
      const ci = computeHarrellCIndex(dataset.times, dataset.events, dataset.weights, fit.riskScores, {
        startTimes: dataset.startTimes,
        hasLeftTruncation: dataset.hasLeftTruncation,
        weightType: dataset.weightType
      });
      if (Number.isFinite(ci.cIndex)) {
        rows.push({ metric: "Harrell's C-Index (SE)", value: `${ci.cIndex.toFixed(4)} (${ci.se.toFixed(4)})` });
      }
    }
    const fitNotes = [
      `All log-likelihoods are evaluated on the T-scale for cross-distribution comparability (R survreg/flexsurv parity). BIC & AICc use N = ${fit.nForIc}.`
    ];
    if (c.offsetVar) fitNotes.push(`Offset variable: ${c.offsetVar} (fixed coefficient = 1 in linear predictor).`);
    if (isPweight) fitNotes.push("Under probability weights (pweight), likelihood-ratio statistics are pseudo-LR; use the robust/cluster Wald test for primary inference.");
    if (c.paramCIndex && dataset.hasLeftTruncation) {
      fitNotes.push("Harrell's C-Index accounts for counting-process left-truncation (Start Time < event time).");
    }

    blocks.push({
      id: "tbl_par_fit",
      type: "table",
      title: "Model Fit Summary",
      columns: [
        { key: "metric", label: "Criterion", align: "left", format: "text" },
        { key: "value", label: "Value", align: "right", format: "text" }
      ],
      rows,
      footnotes: fitNotes
    });
  }

  // 4. Parameter Estimates (Primary Metric)
  if (c.paramParams) {
    const paramNotes = [
      `${isPH ? "Hazard Ratio = exp(B)" : "Time Ratio (Acceleration Factor) = exp(B)"}. VCE: ${fit.vceType.toUpperCase()}${fit.numClusters ? ` (${fit.numClusters} clusters)` : ""}. Converged in ${fit.iterations} iterations.`
    ];
    if (c.offsetVar) paramNotes.push(`Offset variable: ${c.offsetVar} (fixed coefficient = 1).`);

    blocks.push({
      id: "tbl_par_params",
      type: "table",
      title: `Parameter Estimates — ${fit.distMeta.label} (${ciPct}% CI)`,
      columns: [
        { key: "term", label: "Parameter", align: "left", format: "text" },
        { key: "b", label: "B", align: "right", format: "number", decimals: 4 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 4 },
        { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 },
        { key: "ratio", label: ratioHeader, align: "right", format: "number", decimals: 4 },
        { key: "ciLow", label: `${ciPct}% Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciPct}% Upper`, align: "right", format: "number", decimals: 4 }
      ],
      rows: fit.parameterRows.map(r => ({
        term: r.term,
        b: numOrNull(r.b),
        se: numOrNull(r.se),
        z: numOrNull(r.z),
        p: numOrNull(r.p),
        ratio: numOrNull(r.ratio),
        ciLow: numOrNull(r.ciLow),
        ciHigh: numOrNull(r.ciHigh)
      })),
      footnotes: paramNotes
    });

    if (fit.ancillaryRows.length > 0) {
      blocks.push({
        id: "tbl_par_ancillary",
        type: "table",
        title: `Ancillary Distribution Parameters (${ciPct}% CI)`,
        columns: [
          { key: "parameter", label: "Parameter", align: "left", format: "text" },
          { key: "estimate", label: "Estimate", align: "right", format: "number", decimals: 4 },
          { key: "se", label: "SE", align: "right", format: "number", decimals: 4 },
          { key: "ciLow", label: `${ciPct}% Lower`, align: "right", format: "number", decimals: 4 },
          { key: "ciHigh", label: `${ciPct}% Upper`, align: "right", format: "number", decimals: 4 }
        ],
        rows: fit.ancillaryRows.map(r => ({
          parameter: r.parameter,
          estimate: numOrNull(r.estimate),
          se: numOrNull(r.se),
          ciLow: numOrNull(r.ciLow),
          ciHigh: numOrNull(r.ciHigh)
        })),
        footnotes: ["Standard errors of transformed ancillary parameters computed via the Delta Method."]
      });
    }
  }

  // 5. Optional PH Metric Conversion (Weibull / Exponential)
  if (c.paramShowPhMetric && fit.phParameterRows.length > 0) {
    blocks.push({
      id: "tbl_par_ph_conv",
      type: "table",
      title: `Proportional Hazards (PH) Metric Conversion — ${fit.distMeta.label}`,
      columns: [
        { key: "term", label: "Variable", align: "left", format: "text" },
        { key: "b", label: "β_PH", align: "right", format: "number", decimals: 4 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 4 },
        { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "Sig.", align: "right", format: "pvalue", decimals: 3 },
        { key: "hr", label: "Hazard Ratio", align: "right", format: "number", decimals: 4 },
        { key: "ciLow", label: `${ciPct}% Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciPct}% Upper`, align: "right", format: "number", decimals: 4 }
      ],
      rows: fit.phParameterRows.map(r => ({
        term: r.term,
        b: numOrNull(r.b),
        se: numOrNull(r.se),
        z: numOrNull(r.z),
        p: numOrNull(r.p),
        hr: numOrNull(r.hr),
        ciLow: numOrNull(r.ciLow),
        ciHigh: numOrNull(r.ciHigh)
      })),
      footnotes: ["Converted via β_PH = −β_AFT / σ with exact Delta-Method covariance incorporating Cov(β_AFT, ln σ)."]
    });
  }

  // 6. Auto-Compare All 5 Distributions
  if (c.paramCompareAll) {
    runtime.reportProgress("Comparing all 5 parametric survival distributions...");
    const compRows = compareAllParametricDistributions(dataset, fit);
    blocks.push({
      id: "tbl_par_compare",
      type: "table",
      title: "Parametric Distribution Comparison (Ranked by AIC)",
      columns: [
        { key: "rank", label: "Rank", align: "right", format: "integer" },
        { key: "label", label: "Distribution", align: "left", format: "text" },
        { key: "k", label: "k", align: "right", format: "integer" },
        { key: "logLik", label: isPweight ? "Log Pseudo-Lik" : "Log-Lik", align: "right", format: "number", decimals: 3 },
        { key: "aic", label: "AIC", align: "right", format: "number", decimals: 3 },
        { key: "deltaAic", label: "ΔAIC", align: "right", format: "number", decimals: 3 },
        { key: "akaikeWeight", label: "Akaike Wt", align: "right", format: "number", decimals: 3 },
        { key: "bic", label: "BIC", align: "right", format: "number", decimals: 3 }
      ],
      rows: compRows.map(r => ({
        rank: r.rank,
        label: r.label,
        k: r.k,
        logLik: numOrNull(r.logLik),
        aic: numOrNull(r.aic),
        deltaAic: numOrNull(r.deltaAic),
        akaikeWeight: numOrNull(r.akaikeWeight),
        bic: numOrNull(r.bic)
      })),
      footnotes: [`Lower AIC/BIC indicates better relative fit; all distributions evaluated on identical T-scale log-likelihood (BIC N = ${fit.nForIc}).`]
    });
  }

  // 7. Type III Model Effects
  if (c.paramTypeIII && fit.p > 1) {
    runtime.reportProgress("Computing Parametric Type III effects...");
    const t3 = computeParametricTypeIIIEffects(dataset, fit, true);
    if (t3.length > 0) {
      blocks.push({
        id: "tbl_par_type3",
        type: "table",
        title: "Tests of Model Effects (Type III)",
        columns: [
          { key: "term", label: "Source", align: "left", format: "text" },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "waldChiSq", label: "Wald Chi-Square", align: "right", format: "number", decimals: 3 },
          { key: "waldP", label: "Wald Sig.", align: "right", format: "pvalue", decimals: 3 },
          { key: "lrChiSq", label: isPweight ? "Pseudo-LR Chi-Square" : "LR Chi-Square", align: "right", format: "number", decimals: 3 },
          { key: "lrP", label: isPweight ? "Pseudo-LR Sig." : "LR Sig.", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: t3.map(r => ({
          term: r.term,
          df: r.df,
          waldChiSq: numOrNull(r.waldChiSq),
          waldP: numOrNull(r.waldP),
          lrChiSq: numOrNull(r.lrChiSq),
          lrP: numOrNull(r.lrP)
        })),
        footnotes: []
      });
    }
  }

  // 8. Parametric SVG Plots
  if (c.paramPlotOverlay) {
    const kmOverall = computeSingleGroupKM(dataset.times, dataset.events, dataset.weights);
    blocks.push({
      id: "chart_par_overlay",
      type: "chart",
      title: `Fitted ${fit.distMeta.label} vs. Empirical Kaplan-Meier`,
      renderType: "svg",
      svg: buildParametricOverlaySvg(fit, kmOverall, { plotType: "survival", timeLabel: c.timeVar }),
      footnotes: ["Parametric survival evaluated at the sample mean of the linear predictor."]
    });
  }
  if (c.paramPlotHazard) {
    blocks.push({
      id: "chart_par_haz",
      type: "chart",
      title: `Parametric Hazard Function — ${fit.distMeta.label}`,
      renderType: "svg",
      svg: buildParametricOverlaySvg(fit, null, { plotType: "hazard", timeLabel: c.timeVar }),
      footnotes: []
    });
  }
  if (c.paramPlotForest) {
    const svg = buildForestPlotSvg(fit.parameterRows, {
      title: `${fit.distMeta.label} — ${ratioHeader}s (${ciPct}% CI)`,
      xLabel: `${ratioHeader} (Log Scale)`,
      ratioKey: "ratio"
    });
    if (svg) {
      blocks.push({ id: "chart_par_forest", type: "chart", title: `${ratioHeader} Forest Plot`, renderType: "svg", svg, footnotes: [] });
    }
  }
  if (c.paramPlotCoxSnell) {
    blocks.push({
      id: "chart_par_cs",
      type: "chart",
      title: "Cox-Snell Residuals Goodness-of-Fit Plot",
      renderType: "svg",
      svg: buildCoxSnellGofSvg(fit.coxSnellResiduals, dataset.events, dataset.weights),
      footnotes: ["Dashed 45° line indicates theoretical Exponential(1) reference."]
    });
  }

  return {
    title: `Survival Analysis — Parametric (${fit.distMeta.label})`,
    subtitle: `Time: ${c.timeVar} | VCE: ${fit.vceType.toUpperCase()}${c.offsetVar ? ` | Offset: ${c.offsetVar}` : ""}`,
    meta: { nUsed: dataset.n, nExcluded: dataset.nExcluded },
    blocks
  };
}

/* ============================================================================
 * 6. MODULE DEFAULT EXPORT (SAT v2.2 CONTRACT)
 * ========================================================================== */

export default {
  meta: {
    id: "survival-analysis",
    name: "Survival Analysis",
    category: "regression",
    engine: "js-worker",
    requiresData: true,
    version: "1.1.0",
    customPanel: true
  },

  slots: [],

  options: [
    {
      group: "Confidence Interval",
      collapsed: true,
      items: [
        {
          id: "ciLevel",
          type: "number",
          label: "Confidence Interval (%)",
          default: 95,
          min: 50,
          max: 99.9,
          step: 0.5
        }
      ]
    }
  ],

  getDefaultCustomConfig() {
    uiState.selectedAvail.clear();
    uiState.availScrollTop = 0;
    return buildDefaultCustom();
  },

  renderCustomPanel(mountEl, ctx) {
    renderSurvivalCustomPanel(mountEl, ctx);
  },

  onVariableRenamed(config, oldName, newName) {
    onSurvivalVariableRenamed(config, oldName, newName);
  },

  onDataMutated(config, variables) {
    onSurvivalDataMutated(config, variables);
  },

  validate(dataContext, config) {
    return validateSurvival(dataContext, config);
  },

  async run(dataContext, config, runtime) {
    const c = normalizeCustom(config.custom);
    const ciPct = Number(config.options?.ciLevel);
    const ciLevel = Number.isFinite(ciPct) && ciPct >= 50 && ciPct <= 99.9 ? ciPct / 100 : 0.95;

    if (c.mode === "life_tables") {
      return runModeLifeTables(dataContext, c, runtime);
    }
    if (c.mode === "cox_ph") {
      return runModeCoxPh(dataContext, c, ciLevel, runtime);
    }
    if (c.mode === "parametric") {
      return runModeParametric(dataContext, c, ciLevel, runtime);
    }
    return runModeKaplanMeier(dataContext, c, ciLevel, runtime);
  }
};
