/**
 * js/modules/regression/probitTobit.js (v1.1 — Parity Audited)
 * -----------------------------------------------------------------------------
 * SAT Module: Probit & Tobit Regression (3-Mode Unified Suite)
 *  Mode 1: Binary Probit / Logit (Case-Level 0/1)
 *  Mode 2: Probit / Logit Bioassay (SPSS PROBIT Events/Trials)
 *  Mode 3: Tobit (Censored Normal) & Truncated Normal Regression
 *
 * Engine: js-worker (100% Vanilla JS ES6+, zero WebR overhead)
 * Strictly complies with SPEC.md v2.0 (100% English UI, Checkbox-First + Color Badges,
 * strict SPSS/JASP defaults, APA JSON Output without automated interpretations).
 */

import { normalQuantile } from "../../core/math/distributions.js";

import {
  COVARIATE_TRANSFORMS,
  SPSS_CONTRAST_SCHEMES,
  sortUniqueCategories,
  prepareRegressionDesign,
  fitTobitModel,
  fitTruncatedModel,
  fitBinaryModel,
  fitZeroIndexNull,
  computeUnifiedVce,
  computeFitMetrics,
  buildParameterRows,
  computeTypeIIIEffects,
  computeModelGvif,
  computeMarginalEffects
} from "./tobitCore.js";

import { runBioassayAnalysis } from "./probitBioassayCore.js";

import {
  computeTobitConditionalMomentTests,
  computeTobitPredictionsAndOutliers,
  buildOlsComparisonRows,
  computePregibonLinktest,
  computeProbitLmTests,
  computeBinaryClassification,
  computeHosmerLemeshowTest,
  computeCovariatePatternGoF,
  computeRocAndDeLongAuc,
  computeBinaryCasewiseOutliers,
  buildDoseResponseSvg,
  buildTobitObservedPredictedSvg,
  buildGeneralizedResidualsSvg,
  buildRocCurveSvg,
  buildProbabilityCurveSvg,
  buildCoefficientForestSvg
} from "./probitTobitDiagnostics.js";

/* ============================================================================
 * 1. METHOD GUIDES & BADGE STYLING CONSTANTS
 * ============================================================================ */

const METHOD_GUIDES = {
  binary: {
    title: "Binary Probit / Logit (Case-Level)",
    badgeColor: "#1d4ed8",
    bg: "#eff6ff",
    border: "#bfdbfe",
    desc: "Use when each row is an individual case with a 2-category outcome (e.g., 0 = No, 1 = Yes). Models event probability P(Y = Event | X) via Standard Normal (Probit) or Logistic (Logit) CDF."
  },
  bioassay: {
    title: "Probit / Logit Bioassay (SPSS Events / Trials)",
    badgeColor: "#6d28d9",
    bg: "#f5f3ff",
    border: "#ddd6fe",
    desc: "Use for grouped dose-response tables where each row records Response Frequency (r) out of Total Observed (n) at a stimulus/dose level. Computes Fieller Fiducial ED50/LD50, Parallelism Test, Relative Median Potency, and Abbott Natural Response Rate (C)."
  },
  tobit: {
    title: "Tobit (Censored) & Truncated Regression",
    badgeColor: "#047857",
    bg: "#ecfdf5",
    border: "#a7f3d0",
    desc: "Use for a continuous dependent variable Y piled up at a boundary (Censored Tobit, e.g., Y ≥ 0 expenditure/hours) or observed strictly within bounds (Truncated Normal). Supports Left, Right, and Two-Limit bounds with McDonald-Moffitt marginal effects."
  }
};

function getScaleBadgeMeta(v) {
  if (v.measure === "scale") {
    return { text: "Scale", bg: "#dbeafe", fg: "#1d4ed8", bd: "#93c5fd" };
  }
  if (v.measure === "ordinal") {
    return { text: "Ord", bg: "#ede9fe", fg: "#6d28d9", bd: "#c4b5fd" };
  }
  if ((v.uniqueCount ?? 0) > 2) {
    return { text: "Mult", bg: "#fef3c7", fg: "#b45309", bd: "#fcd34d" };
  }
  return { text: "Nom", bg: "#dcfce7", fg: "#15803d", bd: "#86efac" };
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/* ============================================================================
 * 2. DEFAULT CONFIG FACTORY & STATE NORMALIZER
 * ============================================================================ */

function createDefaultCustomConfig() {
  return {
    analysisMode: "binary", // "binary" | "bioassay" | "tobit"

    // Shared Case-Level (Binary & Tobit) variable slots
    dependent: null,
    factors: [],
    covariates: [],
    weight: null,
    weightType: "fweight", // "fweight" | "pweight"
    cluster: null,
    contrastMap: {},       // { [factorName]: schemeId }
    customTerms: [],       // extra interaction terms: [["A", "B"], ...]
    includeMainEffects: true,

    // Binary mode specifics
    binaryLink: "probit",            // "probit" | "logit"
    binaryEventCategory: "__last__", // "__last__" | "__first__" | exact string key
    binaryTransform: "none",         // "none" | "log10" | "ln"

    // Bioassay (SPSS PROBIT) specifics
    bioResponse: null,
    bioTotal: null,
    bioFactor: null,
    bioFactorMin: "",
    bioFactorMax: "",
    bioCovariates: [],
    bioLink: "probit",               // "probit" | "logit"
    bioTransform: "none",            // "none" | "log10" | "ln"
    bioNaturalMode: "none",          // "none" | "estimate" | "fixed"
    bioNaturalValue: 0,

    // Tobit / Truncated specifics
    tobitVariant: "tobit",           // "tobit" | "truncated"
    censoringType: "left",           // "left" | "right" | "two_limit"
    lowerLimit: 0,
    upperLimit: 100,
    tobitTransform: "none",          // "none" | "log10" | "ln"

    // Estimation & Inference Options (Strict SPSS / JASP Defaults)
    opts: {
      // Shared estimation
      includeIntercept: true,
      ci: true,
      ciLevel: 95,
      vceType: "oim",                // "oim" | "eim" | "hc0" | "hc1" | "cluster"
      inferenceMode: "asymptotic",   // "asymptotic" | "small_sample" (Tobit)

      // Shared standard tables (SPSS/JASP defaults = checked)
      caseSummary: true,
      modelFit: true,
      pseudoR2: true,
      paramEstimates: true,

      // Shared advanced (unchecked by default)
      typeIIIEffects: false,
      collinearity: false,
      paramCorrMatrix: false,
      ame: false,
      mem: false,
      plotForest: false,

      // Binary-specific (Classification = checked per SPSS/JASP default)
      binClassification: true,
      binCutoff: 0.5,
      binHosmerLemeshow: false,
      binHlGroups: 10,
      binCovPatternGoF: false,
      binRocAuc: false,
      binLinktest: false,
      binProbitLm: false,
      binEffectiveDose: false,
      binCasewise: false,
      binCasewiseThreshold: 2.0,
      binPlotRoc: false,
      binPlotProb: false,

      // Bioassay-specific (Exact SPSS PROBIT defaults)
      bioFrequencies: true,
      bioRmp: true,
      bioParallelism: true,
      bioFiducial: true,
      bioHeterogeneityAlpha: 0.15,
      bioMaxIter: 20,
      bioStepLimit: 0.1,
      bioTolerance: 1e-6,
      bioModelFitCriteria: false,
      bioPlotDoseResponse: false,

      // Tobit-specific (unchecked by default)
      tobConditionalMoment: false,
      tobOlsBenchmark: false,
      tobPredAccuracy: false,
      tobCasewise: false,
      tobCasewiseThreshold: 2.5,
      tobPlotObsPred: false,
      tobPlotGenResid: false
    },

    // UI transient state
    _selectedAvail: [],
    _openAccordions: {
      estimation: true,
      statistics: true,
      marginal: false,
      diagnostics: false,
      plots: false,
      bioStats: true,
      bioCriteria: false
    }
  };
}

function ensureCustom(config) {
  const def = createDefaultCustomConfig();
  if (!config.custom || typeof config.custom !== "object") {
    config.custom = def;
    return config.custom;
  }
  const c = config.custom;
  for (const [k, v] of Object.entries(def)) {
    if (c[k] === undefined) c[k] = v;
  }
  c.opts = { ...def.opts, ...(c.opts || {}) };
  c._openAccordions = { ...def._openAccordions, ...(c._openAccordions || {}) };
  if (!Array.isArray(c.factors)) c.factors = [];
  if (!Array.isArray(c.covariates)) c.covariates = [];
  if (!Array.isArray(c.customTerms)) c.customTerms = [];
  if (!Array.isArray(c.bioCovariates)) c.bioCovariates = [];
  if (!Array.isArray(c._selectedAvail)) c._selectedAvail = [];
  if (!c.contrastMap || typeof c.contrastMap !== "object") c.contrastMap = {};
  return c;
}

/* ============================================================================
 * 3. HELPER FUNCTIONS FOR RUN ENGINE (TRUNCATION & BINARY ED50)
 * ============================================================================ */

function getUsedVarSet(c) {
  const used = new Set();
  if (c.analysisMode === "bioassay") {
    if (c.bioResponse) used.add(c.bioResponse);
    if (c.bioTotal) used.add(c.bioTotal);
    if (c.bioFactor) used.add(c.bioFactor);
    for (const v of c.bioCovariates) used.add(v);
  } else {
    if (c.dependent) used.add(c.dependent);
    for (const v of c.factors) used.add(v);
    for (const v of c.covariates) used.add(v);
    if (c.weight) used.add(c.weight);
    if (c.cluster) used.add(c.cluster);
  }
  return used;
}

function buildActiveTerms(c) {
  const terms = [];
  const seen = new Set();
  const pushTerm = (arr) => {
    const key = [...arr].sort().join("*");
    if (!seen.has(key) && arr.length > 0) {
      seen.add(key);
      terms.push(arr);
    }
  };
  if (c.includeMainEffects) {
    for (const f of c.factors) pushTerm([f]);
    for (const cv of c.covariates) pushTerm([cv]);
  }
  for (const t of c.customTerms) {
    if (Array.isArray(t) && t.length > 1) pushTerm(t);
  }
  return terms;
}

function subsetDesignForTruncation(design, lowerLimit, upperLimit) {
  const hasL = Number.isFinite(lowerLimit);
  const hasU = Number.isFinite(upperLimit);
  const keepIdx = [];
  let nLeftOut = 0;
  let nRightOut = 0;

  for (let i = 0; i < design.n; i++) {
    const yi = design.yNum[i];
    if (hasL && yi <= lowerLimit) {
      nLeftOut++;
      continue;
    }
    if (hasU && yi >= upperLimit) {
      nRightOut++;
      continue;
    }
    keepIdx.push(i);
  }

  const pick = (arr) => keepIdx.map((i) => arr[i]);
  design.validIndices = pick(design.validIndices);
  design.yRaw = pick(design.yRaw);
  design.yNum = pick(design.yNum);
  design.X = pick(design.X);
  design.weights = pick(design.weights);
  if (design.clusters) design.clusters = pick(design.clusters);
  for (const cv of design.covariates) {
    design.covValues[cv] = pick(design.covValues[cv]);
    design.covRawValues[cv] = pick(design.covRawValues[cv]);
  }
  for (const f of design.factors) {
    design.factorInfo[f].indices = pick(design.factorInfo[f].indices);
  }

  design.n = keepIdx.length;
  design.sumWeights = design.weights.reduce((a, b) => a + b, 0);
  design.nEffective = design.weightVar && design.weightType === "fweight" ? design.sumWeights : design.n;
  design.nTruncatedLeft = nLeftOut;
  design.nTruncatedRight = nRightOut;
  design.nTruncatedOut = nLeftOut + nRightOut;
  return design;
}

function computeBinaryEffectiveDoses(fitResult, design, vceInfo, ciLevel = 95) {
  if (design.covariates.length !== 1 || design.factors.length > 0 || !design.includeIntercept || design.p !== 2) {
    return null;
  }
  const a = fitResult.beta[0];
  const b = fitResult.beta[1];
  if (!Number.isFinite(b) || Math.abs(b) < 1e-12) return null;

  const vaa = vceInfo.vce[0][0];
  const vab = vceInfo.vce[0][1];
  const vbb = vceInfo.vce[1][1];
  const zCrit = normalQuantile(1 - (1 - ciLevel / 100) / 2);
  const g = (zCrit * zCrit * vbb) / (b * b);

  const transformDef = COVARIATE_TRANSFORMS[design.covariateTransform] || COVARIATE_TRANSFORMS.none;
  const isLog = design.covariateTransform === "log10" || design.covariateTransform === "ln";

  const targetProbs = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95];
  const rows = targetProbs.map((prob) => {
    const etaT = fitResult.link === "logit" ? Math.log(prob / (1 - prob)) : normalQuantile(prob);
    const m = (etaT - a) / b;
    let low = null;
    let high = null;
    if (g < 1) {
      const inner = vaa + 2 * m * vab + m * m * vbb - g * (vaa - (vab * vab) / Math.max(1e-18, vbb));
      if (inner >= 0) {
        const center = m + (g * vab) / Math.max(1e-18, vbb);
        const hw = (zCrit / Math.abs(b)) * Math.sqrt(inner);
        const r1 = (center - hw) / (1 - g);
        const r2 = (center + hw) / (1 - g);
        low = Math.min(r1, r2);
        high = Math.max(r1, r2);
      }
    }
    return {
      prob,
      transEst: m,
      transLow: low,
      transHigh: high,
      doseEst: isLog ? transformDef.inverse(m) : m,
      doseLow: isLog && low !== null ? transformDef.inverse(low) : low,
      doseHigh: isLog && high !== null ? transformDef.inverse(high) : high
    };
  });

  return { isLog, fiellerG: g, covariate: design.covariates[0], rows };
}

function buildParamCorrelationBlock(vce, paramNames) {
  const m = paramNames.length;
  const columns = [
    { key: "rowLabel", label: "Parameter", align: "left", format: "text" },
    ...paramNames.map((nm, idx) => ({
      key: `c_${idx}`,
      label: nm.length > 16 ? `${nm.slice(0, 14)}…` : nm,
      align: "right",
      format: "number",
      decimals: 3
    }))
  ];

  const rows = [];
  for (let i = 0; i < m; i++) {
    const row = { rowLabel: paramNames[i] };
    const si = Math.sqrt(Math.max(1e-18, vce[i][i]));
    for (let j = 0; j < m; j++) {
      const sj = Math.sqrt(Math.max(1e-18, vce[j][j]));
      row[`c_${j}`] = i === j ? 1.0 : vce[i][j] / (si * sj);
    }
    rows.push(row);
  }

  return {
    id: "tbl_param_corr",
    type: "table",
    title: "Correlation Matrix of Parameter Estimates",
    columns,
    rows,
    footnotes: ["Note. Computed from the active variance-covariance matrix of estimates."]
  };
}

/* ============================================================================
 * 4. CUSTOM PANEL UI RENDERER (ADAPTIVE 3-MODE + CHECKBOX-FIRST + SMART LOCKS)
 * ============================================================================ */

function renderCustomPanelUI(mountEl, ctx) {
  const { config, variables, rerender, clearErrors } = ctx;
  const c = ensureCustom(config);
  const opts = c.opts;

  const varMap = new Map();
  for (const v of variables) varMap.set(v.name, v);

  const usedSet = getUsedVarSet(c);
  const availVars = variables.filter((v) => !usedSet.has(v.name));
  const availSet = new Set(availVars.map((v) => v.name));
  c._selectedAvail = c._selectedAvail.filter((name) => availSet.has(name));
  const selectedSet = new Set(c._selectedAvail);

  const mode = c.analysisMode;
  const guide = METHOD_GUIDES[mode] || METHOD_GUIDES.binary;

  let binaryDepMeta = null;
  if (mode === "binary" && c.dependent && varMap.has(c.dependent)) {
    binaryDepMeta = varMap.get(c.dependent);
  }

  const bioHasFactor = !!c.bioFactor;
  const bioSingleCov = c.bioCovariates.length === 1;
  const binSingleScaleNoFac =
    c.covariates.length === 1 && c.factors.length === 0 && opts.includeIntercept;
  const binIsProbit = c.binaryLink === "probit";
  const tobIsCensored = c.tobitVariant === "tobit";
  const hasCluster = !!c.cluster;

  const styleBlock = `
    <style>
      .pt-wrap { display: flex; flex-direction: column; gap: 10px; font-size: 12.5px; color: #1e293b; }
      .pt-mode-tabs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; background: #f1f5f9; padding: 4px; border-radius: 7px; border: 1px solid #cbd5e1; }
      .pt-mode-btn { border: 1px solid transparent; background: transparent; padding: 6px 4px; border-radius: 5px; font-size: 11px; font-weight: 600; color: #475569; cursor: pointer; line-height: 1.25; text-align: center; transition: all 0.15s; }
      .pt-mode-btn:hover { background: #e2e8f0; color: #0f172a; }
      .pt-mode-btn.active { background: #ffffff; color: #0f172a; border-color: #94a3b8; box-shadow: 0 1px 2px rgba(0,0,0,0.08); }
      .pt-mode-sub { display: block; font-size: 9.5px; font-weight: 500; color: #64748b; margin-top: 1px; }
      .pt-guide { padding: 8px 10px; border-radius: 6px; border: 1px solid ${guide.border}; background: ${guide.bg}; font-size: 11.5px; line-height: 1.45; }
      .pt-guide-title { font-weight: 700; color: ${guide.badgeColor}; margin-bottom: 2px; font-size: 12px; }
      .pt-card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px 10px; display: flex; flex-direction: column; gap: 7px; }
      .pt-card-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-weight: 700; font-size: 11.5px; color: #334155; }
      .pt-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: nowrap; }
      .pt-row label { font-size: 11.5px; color: #334155; white-space: nowrap; }
      .pt-select, .pt-input { min-width: 0; max-width: 100%; flex: 1; padding: 4px 6px; font-size: 11.5px; border: 1px solid #cbd5e1; border-radius: 4px; background: #fff; color: #0f172a; box-sizing: border-box; overflow: hidden; text-overflow: ellipsis; }
      .pt-num { width: 72px; flex: 0 0 72px; text-align: right; }
      .pt-avail-list { max-height: 150px; overflow-y: auto; border: 1px solid #e2e8f0; border-radius: 5px; background: #f8fafc; }
      .pt-avail-item { display: flex; align-items: center; gap: 6px; padding: 4px 7px; border-bottom: 1px solid #eef2f7; cursor: pointer; font-size: 11.5px; }
      .pt-avail-item:last-child { border-bottom: none; }
      .pt-avail-item:hover { background: #eff6ff; }
      .pt-avail-item input { margin: 0; cursor: pointer; accent-color: #2563eb; }
      .pt-var-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .pt-badge { font-size: 9.5px; font-weight: 700; padding: 1px 5px; border-radius: 4px; border: 1px solid; flex-shrink: 0; line-height: 1.3; }
      .pt-slot { border: 1px solid #cbd5e1; border-radius: 6px; padding: 7px 8px; background: #f8fafc; display: flex; flex-direction: column; gap: 5px; }
      .pt-slot-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
      .pt-slot-title { font-size: 11.5px; font-weight: 700; color: #1e293b; }
      .pt-slot-req { color: #dc2626; margin-left: 2px; }
      .pt-btn-sm { padding: 2px 8px; font-size: 11px; font-weight: 600; border-radius: 4px; border: 1px solid #93c5fd; background: #eff6ff; color: #1d4ed8; cursor: pointer; white-space: nowrap; }
      .pt-btn-sm:hover:not(:disabled) { background: #dbeafe; }
      .pt-btn-sm:disabled { opacity: 0.45; cursor: not-allowed; border-color: #cbd5e1; background: #f1f5f9; color: #64748b; }
      .pt-btn-ghost { padding: 2px 7px; font-size: 10.5px; border-radius: 4px; border: 1px solid #cbd5e1; background: #fff; color: #475569; cursor: pointer; }
      .pt-btn-ghost:hover:not(:disabled) { background: #f1f5f9; }
      .pt-chips { display: flex; flex-direction: column; gap: 4px; min-height: 22px; }
      .pt-chip { display: flex; align-items: center; gap: 5px; background: #fff; border: 1px solid #cbd5e1; border-radius: 4px; padding: 3px 6px; font-size: 11.5px; }
      .pt-chip-rm { border: none; background: transparent; color: #94a3b8; font-weight: 700; cursor: pointer; padding: 0 3px; font-size: 13px; line-height: 1; }
      .pt-chip-rm:hover { color: #dc2626; }
      .pt-empty { font-size: 11px; color: #94a3b8; font-style: italic; padding: 2px 0; }
      .pt-acc { border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; overflow: hidden; }
      .pt-acc summary { padding: 7px 10px; font-size: 11.5px; font-weight: 700; color: #1e293b; background: #f8fafc; cursor: pointer; user-select: none; list-style: none; display: flex; align-items: center; justify-content: space-between; }
      .pt-acc summary::after { content: "▸"; font-size: 11px; color: #64748b; }
      .pt-acc[open] summary::after { content: "▾"; }
      .pt-acc[open] summary { border-bottom: 1px solid #e2e8f0; }
      .pt-acc-body { padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; }
      .pt-chk { display: flex; align-items: flex-start; gap: 6px; font-size: 11.5px; color: #1e293b; cursor: pointer; line-height: 1.35; }
      .pt-chk input { margin-top: 2px; accent-color: #2563eb; cursor: pointer; }
      .pt-chk.disabled { opacity: 0.5; cursor: not-allowed; }
      .pt-hint { display: block; font-size: 10px; color: #64748b; font-weight: 400; }
      .pt-subrow { padding-left: 20px; display: flex; align-items: center; gap: 6px; font-size: 11px; color: #475569; }
      .pt-radio-group { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
      .pt-radio { display: inline-flex; align-items: center; gap: 4px; font-size: 11.5px; cursor: pointer; }
      .pt-radio input { margin: 0; accent-color: #2563eb; }
    </style>
  `;

  const renderChip = (varName, slotKey, extraHtml = "") => {
    const vm = varMap.get(varName);
    const b = vm ? getScaleBadgeMeta(vm) : { text: "Var", bg: "#f1f5f9", fg: "#475569", bd: "#cbd5e1" };
    return `
      <div class="pt-chip">
        <span class="pt-badge" style="background:${b.bg};color:${b.fg};border-color:${b.bd};">${b.text}</span>
        <span class="pt-var-name" title="${escapeHtml(varName)}">${escapeHtml(varName)}</span>
        ${extraHtml}
        <button type="button" class="pt-chip-rm" data-remove-slot="${slotKey}" data-remove-var="${escapeHtml(varName)}" title="Remove">×</button>
      </div>
    `;
  };

  let modeSetupHtml = "";
  if (mode === "binary") {
    modeSetupHtml = `
      <div class="pt-card">
        <div class="pt-card-head"><span>Binary Model Specification</span></div>
        <div class="pt-row">
          <label>Link Model:</label>
          <div class="pt-radio-group">
            <label class="pt-radio"><input type="radio" name="pt_bin_link" value="probit" ${c.binaryLink === "probit" ? "checked" : ""}> Probit (Normal)</label>
            <label class="pt-radio"><input type="radio" name="pt_bin_link" value="logit" ${c.binaryLink === "logit" ? "checked" : ""}> Logit</label>
          </div>
        </div>
        <div class="pt-row">
          <label for="pt-bin-trans">Covariate Transform:</label>
          <select id="pt-bin-trans" class="pt-select">
            <option value="none" ${c.binaryTransform === "none" ? "selected" : ""}>None</option>
            <option value="log10" ${c.binaryTransform === "log10" ? "selected" : ""}>Log base 10</option>
            <option value="ln" ${c.binaryTransform === "ln" ? "selected" : ""}>Natural log</option>
          </select>
        </div>
        <div class="pt-row">
          <label for="pt-bin-event">Target (Event) Category:</label>
          <select id="pt-bin-event" class="pt-select">
            <option value="__last__" ${c.binaryEventCategory === "__last__" ? "selected" : ""}>Last / Highest value (Default)</option>
            <option value="__first__" ${c.binaryEventCategory === "__first__" ? "selected" : ""}>First / Lowest value</option>
            ${
              binaryDepMeta && binaryDepMeta.valueLabels
                ? Object.entries(binaryDepMeta.valueLabels)
                    .map(([k, lbl]) => `<option value="${escapeHtml(k)}" ${c.binaryEventCategory === k ? "selected" : ""}>${escapeHtml(k)}: ${escapeHtml(lbl)}</option>`)
                    .join("")
                : ""
            }
          </select>
        </div>
      </div>
    `;
  } else if (mode === "bioassay") {
    modeSetupHtml = `
      <div class="pt-card">
        <div class="pt-card-head"><span>Bioassay Specification (SPSS PROBIT)</span></div>
        <div class="pt-row">
          <label>Model:</label>
          <div class="pt-radio-group">
            <label class="pt-radio"><input type="radio" name="pt_bio_link" value="probit" ${c.bioLink === "probit" ? "checked" : ""}> Probit</label>
            <label class="pt-radio"><input type="radio" name="pt_bio_link" value="logit" ${c.bioLink === "logit" ? "checked" : ""}> Logit</label>
          </div>
        </div>
        <div class="pt-row">
          <label for="pt-bio-trans">Covariate Transform:</label>
          <select id="pt-bio-trans" class="pt-select">
            <option value="none" ${c.bioTransform === "none" ? "selected" : ""}>None</option>
            <option value="log10" ${c.bioTransform === "log10" ? "selected" : ""}>Log base 10</option>
            <option value="ln" ${c.bioTransform === "ln" ? "selected" : ""}>Natural log</option>
          </select>
        </div>
        <div class="pt-row" style="align-items:flex-start; flex-direction:column; gap:4px;">
          <label style="font-weight:600;">Natural Response Rate (C):</label>
          <div class="pt-radio-group">
            <label class="pt-radio"><input type="radio" name="pt_bio_nat" value="none" ${c.bioNaturalMode === "none" ? "checked" : ""}> None</label>
            <label class="pt-radio"><input type="radio" name="pt_bio_nat" value="estimate" ${c.bioNaturalMode === "estimate" ? "checked" : ""}> Calculate from data</label>
            <label class="pt-radio"><input type="radio" name="pt_bio_nat" value="fixed" ${c.bioNaturalMode === "fixed" ? "checked" : ""}> Value:</label>
            <input type="number" id="pt-bio-nat-val" class="pt-input pt-num" step="0.01" min="0" max="0.99" value="${escapeHtml(c.bioNaturalValue)}" ${c.bioNaturalMode !== "fixed" ? "disabled" : ""}>
          </div>
        </div>
      </div>
    `;
  } else {
    modeSetupHtml = `
      <div class="pt-card">
        <div class="pt-card-head"><span>Censoring / Truncation Specification</span></div>
        <div class="pt-row">
          <label for="pt-tob-variant">Model Type:</label>
          <select id="pt-tob-variant" class="pt-select">
            <option value="tobit" ${c.tobitVariant === "tobit" ? "selected" : ""}>Tobit (Censored Normal)</option>
            <option value="truncated" ${c.tobitVariant === "truncated" ? "selected" : ""}>Truncated Normal (truncreg)</option>
          </select>
        </div>
        <div class="pt-row">
          <label for="pt-tob-cens">Bound Type:</label>
          <select id="pt-tob-cens" class="pt-select">
            <option value="left" ${c.censoringType === "left" ? "selected" : ""}>Left-censored / Lower (Y ≤ L)</option>
            <option value="right" ${c.censoringType === "right" ? "selected" : ""}>Right-censored / Upper (Y ≥ U)</option>
            <option value="two_limit" ${c.censoringType === "two_limit" ? "selected" : ""}>Two-Limit (L ≤ Y ≤ U)</option>
          </select>
        </div>
        <div class="pt-row" style="gap:6px;">
          ${
            c.censoringType !== "right"
              ? `<label for="pt-tob-ll">Lower (L):</label><input type="number" id="pt-tob-ll" class="pt-input pt-num" step="any" value="${escapeHtml(c.lowerLimit)}">`
              : ""
          }
          ${
            c.censoringType !== "left"
              ? `<label for="pt-tob-ul">Upper (U):</label><input type="number" id="pt-tob-ul" class="pt-input pt-num" step="any" value="${escapeHtml(c.upperLimit)}">`
              : ""
          }
        </div>
        <div class="pt-row">
          <label for="pt-tob-trans">Covariate Transform:</label>
          <select id="pt-tob-trans" class="pt-select">
            <option value="none" ${c.tobitTransform === "none" ? "selected" : ""}>None</option>
            <option value="log10" ${c.tobitTransform === "log10" ? "selected" : ""}>Log base 10</option>
            <option value="ln" ${c.tobitTransform === "ln" ? "selected" : ""}>Natural log</option>
          </select>
        </div>
      </div>
    `;
  }

  const availListHtml = `
    <div class="pt-card">
      <div class="pt-card-head">
        <span>Available Variables</span>
        <div style="display:flex;align-items:center;gap:6px;">
          <span id="pt-sel-count" style="font-size:10.5px;color:#2563eb;font-weight:600;">${c._selectedAvail.length} selected</span>
          <button type="button" id="pt-clear-sel" class="pt-btn-ghost" ${c._selectedAvail.length === 0 ? "disabled" : ""}>Clear</button>
        </div>
      </div>
      <div id="pt-avail-list" class="pt-avail-list">
        ${
          availVars.length === 0
            ? `<div class="pt-empty" style="padding:8px;">All dataset variables are assigned.</div>`
            : availVars
                .map((v) => {
                  const b = getScaleBadgeMeta(v);
                  const chk = selectedSet.has(v.name) ? "checked" : "";
                  return `
                    <label class="pt-avail-item">
                      <input type="checkbox" class="pt-avail-chk" value="${escapeHtml(v.name)}" ${chk}>
                      <span class="pt-badge" style="background:${b.bg};color:${b.fg};border-color:${b.bd};">${b.text}</span>
                      <span class="pt-var-name" title="${escapeHtml(v.name)}">${escapeHtml(v.name)}</span>
                    </label>
                  `;
                })
                .join("")
        }
      </div>
    </div>
  `;

  const canAddSingle = c._selectedAvail.length === 1;
  const canAddMulti = c._selectedAvail.length >= 1;
  let slotsHtml = "";

  if (mode === "bioassay") {
    slotsHtml = `
      <div class="pt-slot">
        <div class="pt-slot-head">
          <span class="pt-slot-title">Response Frequency (r)<span class="pt-slot-req">*</span></span>
          <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="bioResponse" data-single="1" ${!canAddSingle ? "disabled" : ""}>+ Add</button>
        </div>
        <div class="pt-chips">${c.bioResponse ? renderChip(c.bioResponse, "bioResponse") : `<span class="pt-empty">Select 1 numeric count variable</span>`}</div>
      </div>

      <div class="pt-slot">
        <div class="pt-slot-head">
          <span class="pt-slot-title">Total Observed (n)<span class="pt-slot-req">*</span></span>
          <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="bioTotal" data-single="1" ${!canAddSingle ? "disabled" : ""}>+ Add</button>
        </div>
        <div class="pt-chips">${c.bioTotal ? renderChip(c.bioTotal, "bioTotal") : `<span class="pt-empty">Select 1 numeric trials variable (n ≥ r)</span>`}</div>
      </div>

      <div class="pt-slot">
        <div class="pt-slot-head">
          <span class="pt-slot-title">Factor (Optional — Group Comparison)</span>
          <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="bioFactor" data-single="1" ${!canAddSingle ? "disabled" : ""}>+ Add</button>
        </div>
        <div class="pt-chips">${c.bioFactor ? renderChip(c.bioFactor, "bioFactor") : `<span class="pt-empty">Optional grouping factor for Parallelism & RMP</span>`}</div>
        ${
          c.bioFactor
            ? `<div class="pt-row" style="margin-top:3px;gap:6px;">
                <label style="font-size:11px;">Define Range:</label>
                <input type="number" id="pt-bio-fmin" class="pt-input pt-num" placeholder="Min" value="${escapeHtml(c.bioFactorMin)}">
                <span style="font-size:11px;color:#64748b;">to</span>
                <input type="number" id="pt-bio-fmax" class="pt-input pt-num" placeholder="Max" value="${escapeHtml(c.bioFactorMax)}">
              </div>`
            : ""
        }
      </div>

      <div class="pt-slot">
        <div class="pt-slot-head">
          <span class="pt-slot-title">Covariate(s) (Dose / Stimulus)<span class="pt-slot-req">*</span></span>
          <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="bioCovariates" data-single="0" ${!canAddMulti ? "disabled" : ""}>+ Add</button>
        </div>
        <div class="pt-chips">
          ${
            c.bioCovariates.length > 0
              ? c.bioCovariates.map((v) => renderChip(v, "bioCovariates")).join("")
              : `<span class="pt-empty">Select 1+ numeric dose/stimulus variables</span>`
          }
        </div>
      </div>
    `;
  } else {
    const allPredictors = [...c.factors, ...c.covariates];
    const depHint =
      mode === "binary"
        ? "Select 1 binary variable (2 categories)"
        : "Select 1 continuous (scale) variable";

    slotsHtml = `
      <div class="pt-slot">
        <div class="pt-slot-head">
          <span class="pt-slot-title">Dependent Variable (Y)<span class="pt-slot-req">*</span></span>
          <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="dependent" data-single="1" ${!canAddSingle ? "disabled" : ""}>+ Add</button>
        </div>
        <div class="pt-chips">${c.dependent ? renderChip(c.dependent, "dependent") : `<span class="pt-empty">${depHint}</span>`}</div>
      </div>

      <div class="pt-slot">
        <div class="pt-slot-head">
          <span class="pt-slot-title">Factors (Categorical Predictors)</span>
          <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="factors" data-single="0" ${!canAddMulti ? "disabled" : ""}>+ Add</button>
        </div>
        <div class="pt-chips">
          ${
            c.factors.length > 0
              ? c.factors
                  .map((f) => {
                    const sch = c.contrastMap[f] || "indicator_last";
                    const selHtml = `
                      <select class="pt-select pt-contrast-sel" data-factor="${escapeHtml(f)}" style="max-width:115px;font-size:10.5px;padding:2px 4px;" title="SPSS Contrast">
                        ${SPSS_CONTRAST_SCHEMES.map((s) => `<option value="${s.id}" ${s.id === sch ? "selected" : ""}>${escapeHtml(s.label.split(" ")[0])}${s.id.includes("first") ? " (1st)" : s.id.includes("last") ? " (Last)" : ""}</option>`).join("")}
                      </select>
                    `;
                    return renderChip(f, "factors", selHtml);
                  })
                  .join("")
              : `<span class="pt-empty">Optional nominal/ordinal factors</span>`
          }
        </div>
      </div>

      <div class="pt-slot">
        <div class="pt-slot-head">
          <span class="pt-slot-title">Covariates (Numeric Predictors)</span>
          <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="covariates" data-single="0" ${!canAddMulti ? "disabled" : ""}>+ Add</button>
        </div>
        <div class="pt-chips">
          ${
            c.covariates.length > 0
              ? c.covariates.map((v) => renderChip(v, "covariates")).join("")
              : `<span class="pt-empty">Select numeric predictors</span>`
          }
        </div>
      </div>

      <div class="pt-slot">
        <div class="pt-slot-head">
          <span class="pt-slot-title">Weight & Cluster (Optional)</span>
          <div style="display:flex;gap:4px;">
            <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="weight" data-single="1" ${!canAddSingle ? "disabled" : ""}>+ Weight</button>
            <button type="button" class="pt-btn-sm pt-add-btn" data-add-slot="cluster" data-single="1" ${!canAddSingle ? "disabled" : ""}>+ Cluster</button>
          </div>
        </div>
        <div class="pt-chips">
          ${
            c.weight
              ? renderChip(
                  c.weight,
                  "weight",
                  `<select id="pt-weight-type" class="pt-select" style="max-width:85px;font-size:10.5px;padding:2px 4px;">
                    <option value="fweight" ${c.weightType === "fweight" ? "selected" : ""}>fweight</option>
                    <option value="pweight" ${c.weightType === "pweight" ? "selected" : ""}>pweight</option>
                  </select>`
                )
              : ""
          }
          ${c.cluster ? renderChip(c.cluster, "cluster", `<span class="pt-hint" style="margin-right:2px;">Cluster</span>`) : ""}
          ${!c.weight && !c.cluster ? `<span class="pt-empty">Optional WLS/frequency weight or cluster ID</span>` : ""}
        </div>
      </div>

      ${
        allPredictors.length >= 2
          ? `
            <div class="pt-slot">
              <div class="pt-slot-head">
                <span class="pt-slot-title">Interaction Terms (Optional)</span>
                <label class="pt-chk" style="font-size:10.5px;">
                  <input type="checkbox" id="pt-inc-main" ${c.includeMainEffects ? "checked" : ""}> Main effects
                </label>
              </div>
              <div class="pt-row" style="gap:4px;">
                <select id="pt-int-a" class="pt-select">${allPredictors.map((p) => `<option value="${escapeHtml(p)}">${escapeHtml(p)}</option>`).join("")}</select>
                <span style="font-weight:700;color:#64748b;">×</span>
                <select id="pt-int-b" class="pt-select">${allPredictors.map((p, idx) => `<option value="${escapeHtml(p)}" ${idx === 1 ? "selected" : ""}>${escapeHtml(p)}</option>`).join("")}</select>
                <button type="button" id="pt-add-int" class="pt-btn-sm">+ Term</button>
              </div>
              ${
                c.customTerms.length > 0
                  ? `<div class="pt-chips">
                      ${c.customTerms
                        .map(
                          (t, idx) => `
                            <div class="pt-chip">
                              <span class="pt-var-name">${escapeHtml(t.join(" * "))}</span>
                              <button type="button" class="pt-chip-rm" data-remove-term="${idx}" title="Remove term">×</button>
                            </div>`
                        )
                        .join("")}
                    </div>`
                  : ""
              }
            </div>
          `
          : ""
      }
    `;
  }

  let optionsHtml = "";

  if (mode === "bioassay") {
    optionsHtml = `
      <details class="pt-acc" data-acc="bioStats" ${c._openAccordions.bioStats ? "open" : ""}>
        <summary>Bioassay Statistics (SPSS PROBIT)</summary>
        <div class="pt-acc-body">
          <label class="pt-chk">
            <input type="checkbox" data-opt="bioFrequencies" ${opts.bioFrequencies ? "checked" : ""}>
            <span>Frequencies (Cell Counts & Residuals)</span>
          </label>
          <label class="pt-chk ${!bioHasFactor || !bioSingleCov ? "disabled" : ""}">
            <input type="checkbox" data-opt="bioRmp" ${opts.bioRmp ? "checked" : ""} ${!bioHasFactor || !bioSingleCov ? "disabled" : ""}>
            <span>Relative median potency (RMP)${!bioHasFactor || !bioSingleCov ? `<span class="pt-hint">Requires Factor + exactly 1 Covariate</span>` : ""}</span>
          </label>
          <label class="pt-chk ${!bioHasFactor ? "disabled" : ""}">
            <input type="checkbox" data-opt="bioParallelism" ${opts.bioParallelism ? "checked" : ""} ${!bioHasFactor ? "disabled" : ""}>
            <span>Parallelism test (Common vs Separate Slopes)${!bioHasFactor ? `<span class="pt-hint">Requires a Factor variable</span>` : ""}</span>
          </label>
          <label class="pt-chk ${!bioSingleCov ? "disabled" : ""}">
            <input type="checkbox" data-opt="bioFiducial" ${opts.bioFiducial ? "checked" : ""} ${!bioSingleCov ? "disabled" : ""}>
            <span>Fiducial confidence intervals (ED/LD 0.01–0.99)${!bioSingleCov ? `<span class="pt-hint">Requires exactly 1 Covariate</span>` : ""}</span>
          </label>
          <div class="pt-row">
            <label for="pt-bio-het">Heterogeneity sig. level:</label>
            <input type="number" id="pt-bio-het" class="pt-input pt-num" data-opt-num="bioHeterogeneityAlpha" step="0.01" min="0.001" max="0.99" value="${opts.bioHeterogeneityAlpha}">
          </div>
          <div class="pt-row">
            <label for="pt-bio-ci">Confidence level (%):</label>
            <input type="number" id="pt-bio-ci" class="pt-input pt-num" data-opt-num="ciLevel" step="0.5" min="50" max="99.9" value="${opts.ciLevel}">
          </div>
          <label class="pt-chk">
            <input type="checkbox" data-opt="bioModelFitCriteria" ${opts.bioModelFitCriteria ? "checked" : ""}>
            <span>Model Comparison & Info Criteria (LL, LR χ², AIC, BIC, HQIC)</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="paramCorrMatrix" ${opts.paramCorrMatrix ? "checked" : ""}>
            <span>Parameter correlation matrix</span>
          </label>
        </div>
      </details>

      <details class="pt-acc" data-acc="bioCriteria" ${c._openAccordions.bioCriteria ? "open" : ""}>
        <summary>Estimation Criteria</summary>
        <div class="pt-acc-body">
          <div class="pt-row">
            <label for="pt-bio-iter">Maximum iterations:</label>
            <input type="number" id="pt-bio-iter" class="pt-input pt-num" data-opt-num="bioMaxIter" step="1" min="5" max="500" value="${opts.bioMaxIter}">
          </div>
          <div class="pt-row">
            <label for="pt-bio-step">Step limit:</label>
            <input type="number" id="pt-bio-step" class="pt-input pt-num" data-opt-num="bioStepLimit" step="0.05" min="0.01" max="1" value="${opts.bioStepLimit}">
          </div>
          <div class="pt-row">
            <label for="pt-bio-tol">Optimality tolerance:</label>
            <select id="pt-bio-tol" class="pt-select" data-opt-sel-num="bioTolerance">
              <option value="1e-6" ${opts.bioTolerance === 1e-6 ? "selected" : ""}>Default (1e-6)</option>
              <option value="1e-8" ${opts.bioTolerance === 1e-8 ? "selected" : ""}>Strict (1e-8)</option>
              <option value="1e-10" ${opts.bioTolerance === 1e-10 ? "selected" : ""}>Ultra (1e-10)</option>
              <option value="1e-4" ${opts.bioTolerance === 1e-4 ? "selected" : ""}>Relaxed (1e-4)</option>
            </select>
          </div>
        </div>
      </details>

      <details class="pt-acc" data-acc="plots" ${c._openAccordions.plots ? "open" : ""}>
        <summary>Plots (SVG)</summary>
        <div class="pt-acc-body">
          <label class="pt-chk ${!bioSingleCov ? "disabled" : ""}">
            <input type="checkbox" data-opt="bioPlotDoseResponse" ${opts.bioPlotDoseResponse ? "checked" : ""} ${!bioSingleCov ? "disabled" : ""}>
            <span>Dose-Response Curve (with ED50 & Fiducial CI)${!bioSingleCov ? `<span class="pt-hint">Requires exactly 1 Covariate</span>` : ""}</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="plotForest" ${opts.plotForest ? "checked" : ""}>
            <span>Parameter Estimates Forest Plot</span>
          </label>
        </div>
      </details>
    `;
  } else {
    optionsHtml = `
      <details class="pt-acc" data-acc="estimation" ${c._openAccordions.estimation ? "open" : ""}>
        <summary>Estimation & Standard Errors</summary>
        <div class="pt-acc-body">
          <label class="pt-chk">
            <input type="checkbox" data-opt="includeIntercept" ${opts.includeIntercept ? "checked" : ""}>
            <span>Include intercept</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="ci" ${opts.ci ? "checked" : ""}>
            <span>Confidence intervals</span>
          </label>
          ${
            opts.ci
              ? `<div class="pt-subrow">
                  <span>Level (%):</span>
                  <input type="number" class="pt-input pt-num" data-opt-num="ciLevel" step="0.5" min="50" max="99.9" value="${opts.ciLevel}">
                </div>`
              : ""
          }
          <div class="pt-row">
            <label for="pt-vce">VCE / Std. Error:</label>
            <select id="pt-vce" class="pt-select" data-opt-sel="vceType">
              <option value="oim" ${opts.vceType === "oim" ? "selected" : ""}>Conventional (OIM)</option>
              <option value="eim" ${opts.vceType === "eim" ? "selected" : ""}>Expected Fisher (EIM)</option>
              <option value="hc0" ${opts.vceType === "hc0" ? "selected" : ""}>Robust Sandwich (HC0)</option>
              <option value="hc1" ${opts.vceType === "hc1" ? "selected" : ""}>Robust Sandwich (HC1)</option>
              <option value="cluster" ${opts.vceType === "cluster" ? "selected" : ""} ${!hasCluster ? "disabled" : ""}>Cluster-Robust${!hasCluster ? " (assign Cluster)" : ""}</option>
            </select>
          </div>
          ${
            mode === "tobit"
              ? `<div class="pt-row">
                  <label for="pt-inf">Inference Mode:</label>
                  <select id="pt-inf" class="pt-select" data-opt-sel="inferenceMode">
                    <option value="asymptotic" ${opts.inferenceMode === "asymptotic" ? "selected" : ""}>Asymptotic z / χ² (EViews/R/SPSS)</option>
                    <option value="small_sample" ${opts.inferenceMode === "small_sample" ? "selected" : ""}>Small-sample t / F (STATA)</option>
                  </select>
                </div>`
              : ""
          }
        </div>
      </details>

      <details class="pt-acc" data-acc="statistics" ${c._openAccordions.statistics ? "open" : ""}>
        <summary>Statistics & Model Fit</summary>
        <div class="pt-acc-body">
          <label class="pt-chk">
            <input type="checkbox" data-opt="caseSummary" ${opts.caseSummary ? "checked" : ""}>
            <span>${mode === "tobit" ? "Censoring / Truncation Summary" : "Case Processing & Event Summary"}</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="modelFit" ${opts.modelFit ? "checked" : ""}>
            <span>Model Fitting Information (LL, LR χ², Wald, AIC, BIC, HQIC)</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="pseudoR2" ${opts.pseudoR2 ? "checked" : ""}>
            <span>${mode === "tobit" ? "Pseudo R-Square (McFadden, Cox-Snell, McKelvey-Zavoina, Obs R²)" : "Pseudo R-Square (McFadden, Cox-Snell, Nagelkerke, McKelvey-Zavoina)"}</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="paramEstimates" ${opts.paramEstimates ? "checked" : ""}>
            <span>Parameter Estimates</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="typeIIIEffects" ${opts.typeIIIEffects ? "checked" : ""}>
            <span>Tests of Model Effects (Type III LR & Wald)</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="collinearity" ${opts.collinearity ? "checked" : ""}>
            <span>Collinearity Diagnostics (VIF / GVIF)</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="paramCorrMatrix" ${opts.paramCorrMatrix ? "checked" : ""}>
            <span>Parameter Correlation Matrix</span>
          </label>
        </div>
      </details>

      <details class="pt-acc" data-acc="marginal" ${c._openAccordions.marginal ? "open" : ""}>
        <summary>Marginal Effects${mode === "tobit" ? " (McDonald-Moffitt)" : ""}</summary>
        <div class="pt-acc-body">
          <label class="pt-chk">
            <input type="checkbox" data-opt="ame" ${opts.ame ? "checked" : ""}>
            <span>Average Marginal Effects (AME + Delta-Method SE)${mode === "tobit" ? `<span class="pt-hint">Latent E[Y*], Unconditional E[Y], Conditional E[Y|Unc], Pr(Unc)</span>` : `<span class="pt-hint">Auto dy/dx for covariates & discrete Δ for factors</span>`}</span>
          </label>
          <label class="pt-chk">
            <input type="checkbox" data-opt="mem" ${opts.mem ? "checked" : ""}>
            <span>Marginal Effects at Means (MEM + Delta-Method SE)</span>
          </label>
        </div>
      </details>

      ${
        mode === "binary"
          ? `
            <details class="pt-acc" data-acc="diagnostics" ${c._openAccordions.diagnostics ? "open" : ""}>
              <summary>Binary Diagnostics & GoF</summary>
              <div class="pt-acc-body">
                <label class="pt-chk">
                  <input type="checkbox" data-opt="binClassification" ${opts.binClassification ? "checked" : ""}>
                  <span>Classification Table & Calibration (Brier, Log-Loss, Kappa)</span>
                </label>
                ${
                  opts.binClassification
                    ? `<div class="pt-subrow">
                        <span>Cut-off:</span>
                        <input type="number" class="pt-input pt-num" data-opt-num="binCutoff" step="0.05" min="0.05" max="0.95" value="${opts.binCutoff}">
                      </div>`
                    : ""
                }
                <label class="pt-chk">
                  <input type="checkbox" data-opt="binHosmerLemeshow" ${opts.binHosmerLemeshow ? "checked" : ""}>
                  <span>Hosmer-Lemeshow Goodness-of-Fit</span>
                </label>
                ${
                  opts.binHosmerLemeshow
                    ? `<div class="pt-subrow">
                        <span>Groups:</span>
                        <input type="number" class="pt-input pt-num" data-opt-num="binHlGroups" step="1" min="3" max="20" value="${opts.binHlGroups}">
                      </div>`
                    : ""
                }
                <label class="pt-chk">
                  <input type="checkbox" data-opt="binCovPatternGoF" ${opts.binCovPatternGoF ? "checked" : ""}>
                  <span>Pearson & Deviance GoF (Covariate Patterns)</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="binRocAuc" ${opts.binRocAuc ? "checked" : ""}>
                  <span>ROC Metrics & DeLong AUC (95% CI, Youden J)</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="binLinktest" ${opts.binLinktest ? "checked" : ""}>
                  <span>Pregibon Link Specification Test (STATA linktest)</span>
                </label>
                <label class="pt-chk ${!binIsProbit ? "disabled" : ""}">
                  <input type="checkbox" data-opt="binProbitLm" ${opts.binProbitLm ? "checked" : ""} ${!binIsProbit ? "disabled" : ""}>
                  <span>Probit Normality & Heteroskedasticity LM Tests${!binIsProbit ? `<span class="pt-hint">Applies to Probit link only</span>` : ""}</span>
                </label>
                <label class="pt-chk ${!binSingleScaleNoFac ? "disabled" : ""}">
                  <input type="checkbox" data-opt="binEffectiveDose" ${opts.binEffectiveDose ? "checked" : ""} ${!binSingleScaleNoFac ? "disabled" : ""}>
                  <span>Effective Dose (ED10 / ED50 / ED90 + Fieller CI)${!binSingleScaleNoFac ? `<span class="pt-hint">Requires 1 Covariate, 0 Factors, with Intercept</span>` : ""}</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="binCasewise" ${opts.binCasewise ? "checked" : ""}>
                  <span>Casewise Residual Outliers</span>
                </label>
                ${
                  opts.binCasewise
                    ? `<div class="pt-subrow">
                        <span>|ZResid| ≥</span>
                        <input type="number" class="pt-input pt-num" data-opt-num="binCasewiseThreshold" step="0.5" min="1" max="5" value="${opts.binCasewiseThreshold}">
                      </div>`
                    : ""
                }
              </div>
            </details>

            <details class="pt-acc" data-acc="plots" ${c._openAccordions.plots ? "open" : ""}>
              <summary>Plots (SVG)</summary>
              <div class="pt-acc-body">
                <label class="pt-chk">
                  <input type="checkbox" data-opt="binPlotRoc" ${opts.binPlotRoc ? "checked" : ""}>
                  <span>ROC Curve Plot</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="binPlotProb" ${opts.binPlotProb ? "checked" : ""}>
                  <span>Predicted Probability Curve</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="plotForest" ${opts.plotForest ? "checked" : ""}>
                  <span>Parameter Estimates Forest Plot</span>
                </label>
              </div>
            </details>
          `
          : `
            <details class="pt-acc" data-acc="diagnostics" ${c._openAccordions.diagnostics ? "open" : ""}>
              <summary>Tobit / Truncated Diagnostics</summary>
              <div class="pt-acc-body">
                <label class="pt-chk ${!tobIsCensored ? "disabled" : ""}">
                  <input type="checkbox" data-opt="tobConditionalMoment" ${opts.tobConditionalMoment ? "checked" : ""} ${!tobIsCensored ? "disabled" : ""}>
                  <span>Conditional Moment LM Tests (Normality & Homoskedasticity)${!tobIsCensored ? `<span class="pt-hint">Censored Tobit mode only (STATA tobcm)</span>` : ""}</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="tobOlsBenchmark" ${opts.tobOlsBenchmark ? "checked" : ""}>
                  <span>Tobit vs. OLS Attenuation Bias Comparison</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="tobPredAccuracy" ${opts.tobPredAccuracy ? "checked" : ""}>
                  <span>Prediction Accuracy (RMSE, MAE, Mean Bias)</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="tobCasewise" ${opts.tobCasewise ? "checked" : ""}>
                  <span>Casewise Generalized Residual Outliers</span>
                </label>
                ${
                  opts.tobCasewise
                    ? `<div class="pt-subrow">
                        <span>|GResid| ≥</span>
                        <input type="number" class="pt-input pt-num" data-opt-num="tobCasewiseThreshold" step="0.5" min="1" max="5" value="${opts.tobCasewiseThreshold}">
                      </div>`
                    : ""
                }
              </div>
            </details>

            <details class="pt-acc" data-acc="plots" ${c._openAccordions.plots ? "open" : ""}>
              <summary>Plots (SVG)</summary>
              <div class="pt-acc-body">
                <label class="pt-chk">
                  <input type="checkbox" data-opt="tobPlotObsPred" ${opts.tobPlotObsPred ? "checked" : ""}>
                  <span>Observed vs. Expected Value E[Y | X]</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="tobPlotGenResid" ${opts.tobPlotGenResid ? "checked" : ""}>
                  <span>Generalized Residuals vs. Fitted Latent Index</span>
                </label>
                <label class="pt-chk">
                  <input type="checkbox" data-opt="plotForest" ${opts.plotForest ? "checked" : ""}>
                  <span>Parameter Estimates Forest Plot</span>
                </label>
              </div>
            </details>
          `
      }
    `;
  }

  mountEl.innerHTML = `
    ${styleBlock}
    <div class="pt-wrap">
      <div class="pt-mode-tabs" role="tablist">
        <button type="button" class="pt-mode-btn ${mode === "binary" ? "active" : ""}" data-mode="binary">
          Binary Probit
          <span class="pt-mode-sub">Case-Level 0/1</span>
        </button>
        <button type="button" class="pt-mode-btn ${mode === "bioassay" ? "active" : ""}" data-mode="bioassay">
          Bioassay Probit
          <span class="pt-mode-sub">SPSS Events/Trials</span>
        </button>
        <button type="button" class="pt-mode-btn ${mode === "tobit" ? "active" : ""}" data-mode="tobit">
          Tobit / Trunc
          <span class="pt-mode-sub">Censored Scale Y</span>
        </button>
      </div>

      <div class="pt-guide">
        <div class="pt-guide-title">${escapeHtml(guide.title)}</div>
        <div>${escapeHtml(guide.desc)}</div>
      </div>

      ${modeSetupHtml}
      ${availListHtml}
      ${slotsHtml}
      ${optionsHtml}
    </div>
  `;

  /* ---- Wire DOM Events ---- */

  mountEl.querySelectorAll(".pt-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextMode = btn.dataset.mode;
      if (nextMode && nextMode !== c.analysisMode) {
        c.analysisMode = nextMode;
        c._selectedAvail = [];
        clearErrors();
        rerender();
      }
    });
  });

  mountEl.querySelectorAll('input[name="pt_bin_link"]').forEach((el) => {
    el.addEventListener("change", () => {
      c.binaryLink = el.value;
      clearErrors();
      rerender();
    });
  });
  mountEl.querySelector("#pt-bin-trans")?.addEventListener("change", (e) => {
    c.binaryTransform = e.target.value;
    clearErrors();
  });
  mountEl.querySelector("#pt-bin-event")?.addEventListener("change", (e) => {
    c.binaryEventCategory = e.target.value;
    clearErrors();
  });

  mountEl.querySelectorAll('input[name="pt_bio_link"]').forEach((el) => {
    el.addEventListener("change", () => {
      c.bioLink = el.value;
      clearErrors();
    });
  });
  mountEl.querySelector("#pt-bio-trans")?.addEventListener("change", (e) => {
    c.bioTransform = e.target.value;
    clearErrors();
  });
  mountEl.querySelectorAll('input[name="pt_bio_nat"]').forEach((el) => {
    el.addEventListener("change", () => {
      c.bioNaturalMode = el.value;
      clearErrors();
      rerender();
    });
  });
  mountEl.querySelector("#pt-bio-nat-val")?.addEventListener("input", (e) => {
    c.bioNaturalValue = e.target.value;
  });

  mountEl.querySelector("#pt-tob-variant")?.addEventListener("change", (e) => {
    c.tobitVariant = e.target.value;
    clearErrors();
    rerender();
  });
  mountEl.querySelector("#pt-tob-cens")?.addEventListener("change", (e) => {
    c.censoringType = e.target.value;
    clearErrors();
    rerender();
  });
  mountEl.querySelector("#pt-tob-ll")?.addEventListener("input", (e) => {
    c.lowerLimit = e.target.value === "" ? "" : Number(e.target.value);
  });
  mountEl.querySelector("#pt-tob-ul")?.addEventListener("input", (e) => {
    c.upperLimit = e.target.value === "" ? "" : Number(e.target.value);
  });
  mountEl.querySelector("#pt-tob-trans")?.addEventListener("change", (e) => {
    c.tobitTransform = e.target.value;
    clearErrors();
  });

  const syncSelectionButtons = () => {
    const count = c._selectedAvail.length;
    const countEl = mountEl.querySelector("#pt-sel-count");
    if (countEl) countEl.textContent = `${count} selected`;
    const clearBtn = mountEl.querySelector("#pt-clear-sel");
    if (clearBtn) clearBtn.disabled = count === 0;
    mountEl.querySelectorAll(".pt-add-btn").forEach((b) => {
      const isSingle = b.dataset.single === "1";
      b.disabled = isSingle ? count !== 1 : count < 1;
    });
  };

  mountEl.querySelectorAll(".pt-avail-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      const name = chk.value;
      if (chk.checked) {
        if (!c._selectedAvail.includes(name)) c._selectedAvail.push(name);
      } else {
        c._selectedAvail = c._selectedAvail.filter((v) => v !== name);
      }
      syncSelectionButtons();
    });
  });

  mountEl.querySelector("#pt-clear-sel")?.addEventListener("click", () => {
    c._selectedAvail = [];
    mountEl.querySelectorAll(".pt-avail-chk").forEach((chk) => {
      chk.checked = false;
    });
    syncSelectionButtons();
  });

  mountEl.querySelectorAll(".pt-add-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const slot = btn.dataset.addSlot;
      const isSingle = btn.dataset.single === "1";
      if (c._selectedAvail.length === 0) return;

      if (isSingle) {
        const picked = c._selectedAvail[0];
        c[slot] = picked;
        if (slot === "dependent") c.binaryEventCategory = "__last__";
        if (slot === "cluster" && c.opts.vceType !== "cluster") {
          c.opts.vceType = "cluster";
        }
      } else {
        for (const v of c._selectedAvail) {
          if (!c[slot].includes(v)) {
            c[slot].push(v);
            if (slot === "factors" && !c.contrastMap[v]) {
              c.contrastMap[v] = "indicator_last";
            }
          }
        }
      }
      c._selectedAvail = [];
      clearErrors();
      rerender();
    });
  });

  mountEl.querySelectorAll("[data-remove-slot]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const slot = btn.dataset.removeSlot;
      const vName = btn.dataset.removeVar;
      if (Array.isArray(c[slot])) {
        c[slot] = c[slot].filter((x) => x !== vName);
        if (slot === "factors" || slot === "covariates") {
          c.customTerms = c.customTerms.filter((t) => !t.includes(vName));
        }
      } else {
        c[slot] = null;
        if (slot === "cluster" && c.opts.vceType === "cluster") {
          c.opts.vceType = "oim";
        }
        if (slot === "bioFactor") {
          c.bioFactorMin = "";
          c.bioFactorMax = "";
        }
      }
      clearErrors();
      rerender();
    });
  });

  mountEl.querySelectorAll(".pt-contrast-sel").forEach((sel) => {
    sel.addEventListener("change", () => {
      c.contrastMap[sel.dataset.factor] = sel.value;
    });
  });

  mountEl.querySelector("#pt-weight-type")?.addEventListener("change", (e) => {
    c.weightType = e.target.value;
  });

  mountEl.querySelector("#pt-bio-fmin")?.addEventListener("input", (e) => {
    c.bioFactorMin = e.target.value;
  });
  mountEl.querySelector("#pt-bio-fmax")?.addEventListener("input", (e) => {
    c.bioFactorMax = e.target.value;
  });

  mountEl.querySelector("#pt-inc-main")?.addEventListener("change", (e) => {
    c.includeMainEffects = e.target.checked;
  });

  mountEl.querySelector("#pt-add-int")?.addEventListener("click", () => {
    const a = mountEl.querySelector("#pt-int-a")?.value;
    const b = mountEl.querySelector("#pt-int-b")?.value;
    if (!a || !b || a === b) return;
    const key = [a, b].sort().join("*");
    const exists = c.customTerms.some((t) => [...t].sort().join("*") === key);
    if (!exists) {
      c.customTerms.push([a, b]);
      clearErrors();
      rerender();
    }
  });

  mountEl.querySelectorAll("[data-remove-term]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.removeTerm);
      c.customTerms.splice(idx, 1);
      rerender();
    });
  });

  mountEl.querySelectorAll(".pt-acc").forEach((det) => {
    det.addEventListener("toggle", () => {
      c._openAccordions[det.dataset.acc] = det.open;
    });
  });

  mountEl.querySelectorAll("input[data-opt]").forEach((chk) => {
    chk.addEventListener("change", () => {
      const key = chk.dataset.opt;
      opts[key] = chk.checked;
      if (
        key === "ci" ||
        key === "includeIntercept" ||
        key === "binClassification" ||
        key === "binHosmerLemeshow" ||
        key === "binCasewise" ||
        key === "tobCasewise"
      ) {
        rerender();
      }
    });
  });

  mountEl.querySelectorAll("input[data-opt-num]").forEach((inp) => {
    inp.addEventListener("input", () => {
      const val = Number(inp.value);
      if (Number.isFinite(val)) opts[inp.dataset.optNum] = val;
    });
  });

  mountEl.querySelectorAll("select[data-opt-sel]").forEach((sel) => {
    sel.addEventListener("change", () => {
      opts[sel.dataset.optSel] = sel.value;
    });
  });

  mountEl.querySelectorAll("select[data-opt-sel-num]").forEach((sel) => {
    sel.addEventListener("change", () => {
      opts[sel.dataset.optSelNum] = Number(sel.value);
    });
  });
}

/* ============================================================================
 * 5. VALIDATION ENGINE (WORKER-SAFE, NO DOM)
 * ============================================================================ */

function validateConfig(dataContext, config) {
  const c = ensureCustom(config);
  const opts = c.opts;
  const errors = [];
  const warnings = [];

  if (c.analysisMode === "bioassay") {
    if (!c.bioResponse) errors.push("Select a Response Frequency (r) variable.");
    if (!c.bioTotal) errors.push("Select a Total Observed (n) variable.");
    if (c.bioCovariates.length === 0) errors.push("Select at least one Covariate (Dose / Stimulus).");
    if (c.bioResponse && c.bioTotal && c.bioResponse === c.bioTotal) {
      errors.push("Response Frequency and Total Observed must be different variables.");
    }

    if (c.bioFactor && c.bioFactorMin !== "" && c.bioFactorMax !== "") {
      const fMin = Number(c.bioFactorMin);
      const fMax = Number(c.bioFactorMax);
      if (Number.isFinite(fMin) && Number.isFinite(fMax) && fMin > fMax) {
        errors.push("Factor Define Range Minimum cannot exceed Maximum.");
      }
    }

    if (c.bioNaturalMode === "fixed") {
      const cv = Number(c.bioNaturalValue);
      if (!Number.isFinite(cv) || cv < 0 || cv >= 1) {
        errors.push("Fixed Natural Response Rate (C) must be between 0 and 0.999.");
      }
    }

    if (errors.length === 0) {
      const rCol = dataContext.getColumn(c.bioResponse);
      const nCol = dataContext.getColumn(c.bioTotal);
      let validPairs = 0;
      let badPairs = 0;
      for (let i = 0; i < rCol.length; i++) {
        if (rCol[i] === null || nCol[i] === null || rCol[i] === "" || nCol[i] === "") continue;
        const r = Number(rCol[i]);
        const n = Number(nCol[i]);
        if (!Number.isFinite(r) || !Number.isFinite(n) || n <= 0 || r < 0 || r > n) badPairs++;
        else validPairs++;
      }
      if (validPairs < 2) {
        errors.push("Bioassay requires at least 2 valid rows with 0 ≤ Response Frequency ≤ Total Observed and Total Observed > 0.");
      } else if (badPairs > 0) {
        warnings.push(`${badPairs} row(s) have invalid counts (r < 0, r > n, or n ≤ 0) and will be excluded.`);
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  }

  if (!c.dependent) errors.push("Select a Dependent Variable (Y).");
  const activeTerms = buildActiveTerms(c);
  if (c.factors.length + c.covariates.length === 0) {
    errors.push("Select at least one Factor or Covariate predictor.");
  } else if (activeTerms.length === 0) {
    errors.push("Enable Main Effects or add at least one interaction term.");
  }

  if (opts.vceType === "cluster" && !c.cluster) {
    errors.push("Cluster-Robust VCE requires assigning a Cluster variable.");
  }

  if (c.weight) {
    const wMeta = dataContext.getVariableMeta(c.weight);
    if (wMeta && wMeta.dataType !== "number") {
      errors.push("Weight variable must be numeric.");
    }
  }

  if (errors.length > 0) return { valid: false, errors, warnings };

  const depCol = dataContext.getColumn(c.dependent);
  const depMeta = dataContext.getVariableMeta(c.dependent);

  if (c.analysisMode === "binary") {
    const uniq = sortUniqueCategories(depCol);
    if (uniq.length !== 2) {
      errors.push(
        `Binary Probit/Logit requires a Dependent Variable with exactly 2 unique categories (found ${uniq.length}).`
      );
    }
    if (c.binaryTransform !== "none") {
      for (const cv of c.covariates) {
        const col = dataContext.getColumn(cv);
        const nonPos = col.filter((v) => v !== null && v !== "" && Number(v) <= 0).length;
        if (nonPos > 0) {
          warnings.push(`${nonPos} row(s) with ${cv} ≤ 0 will be excluded under ${c.binaryTransform} transform.`);
        }
      }
    }
  } else {
    if (depMeta && depMeta.dataType !== "number") {
      errors.push("Tobit / Truncated Regression requires a numeric Dependent Variable.");
    }
    const hasL = c.censoringType === "left" || c.censoringType === "two_limit";
    const hasU = c.censoringType === "right" || c.censoringType === "two_limit";
    const L = hasL ? Number(c.lowerLimit) : -Infinity;
    const U = hasU ? Number(c.upperLimit) : Infinity;

    if (hasL && !Number.isFinite(L)) errors.push("Enter a valid numeric Lower Limit (L).");
    if (hasU && !Number.isFinite(U)) errors.push("Enter a valid numeric Upper Limit (U).");
    if (hasL && hasU && L >= U) errors.push("Lower Limit (L) must be strictly less than Upper Limit (U).");

    if (errors.length === 0) {
      const nums = depCol.filter((v) => v !== null && v !== "" && Number.isFinite(Number(v))).map(Number);
      const nUnc = nums.filter((v) => (!hasL || v > L) && (!hasU || v < U)).length;
      const nCens = nums.length - nUnc;
      if (nUnc < 3) {
        errors.push(`Too few uncensored / in-bound observations (${nUnc}) inside specified limits.`);
      } else if (c.tobitVariant === "tobit" && nCens === 0) {
        warnings.push("No observations fall on or beyond the specified censoring limit(s); Tobit MLE reduces to Normal OLS MLE.");
      }
    }
  }

  return { valid: errors.length === 0, errors, warnings };
}

/* ============================================================================
 * 6. EXECUTION ORCHESTRATORS (RUNNERS PER MODE)
 * ============================================================================ */

function runBinaryPipeline(dataContext, c, runtime) {
  const opts = c.opts;
  const linkLabel = c.binaryLink === "logit" ? "Logit" : "Probit";
  const ciPct = Number(opts.ciLevel) || 95;
  runtime?.reportProgress?.(`Preparing design matrix for Binary ${linkLabel}...`);

  const design = prepareRegressionDesign(dataContext, {
    dependent: c.dependent,
    factors: c.factors,
    covariates: c.covariates,
    terms: buildActiveTerms(c),
    includeIntercept: opts.includeIntercept,
    contrastMap: c.contrastMap,
    covariateTransform: c.binaryTransform,
    weightVar: c.weight,
    weightType: c.weightType,
    clusterVar: c.cluster
  });
  design.dependentName = c.dependent;

  if (design.n < design.p + 2) {
    throw new Error(`Insufficient valid cases (${design.n}) for ${design.p} parameters.`);
  }

  const uniqDep = sortUniqueCategories(design.yRaw);
  if (uniqDep.length !== 2) {
    throw new Error(`After listwise deletion, Dependent Variable has ${uniqDep.length} unique categories (requires exactly 2).`);
  }

  let eventVal = uniqDep[1];
  let refVal = uniqDep[0];
  if (c.binaryEventCategory === "__first__") {
    eventVal = uniqDep[0];
    refVal = uniqDep[1];
  } else if (c.binaryEventCategory !== "__last__") {
    const matched = uniqDep.find((v) => String(v) === String(c.binaryEventCategory));
    if (matched !== undefined) {
      eventVal = matched;
      refVal = uniqDep.find((v) => String(v) !== String(matched));
    }
  }

  const eventKey = String(eventVal);
  const eventLabel = dataContext.formatValueLabel(c.dependent, eventVal);
  const refLabel = dataContext.formatValueLabel(c.dependent, refVal);
  design.y01 = design.yRaw.map((v) => (String(v) === eventKey ? 1 : 0));

  runtime?.reportProgress?.(`Estimating Binary ${linkLabel} MLE...`);
  const fitFull = fitBinaryModel(design.X, design.y01, design.weights, { link: c.binaryLink });
  const fitNull = opts.includeIntercept
    ? fitBinaryModel(Array.from({ length: design.n }, () => [1]), design.y01, design.weights, { link: c.binaryLink })
    : fitZeroIndexNull("binary", design.y01, design.weights);

  const vceInfo = computeUnifiedVce(fitFull, {
    vceType: opts.vceType,
    weights: design.weights,
    weightVar: design.weightVar,
    weightType: design.weightType,
    clusters: design.clusters
  });

  const blocks = [];

  if (!fitFull.converged) {
    blocks.push({
      id: "ntc_conv",
      type: "notice",
      level: "warning",
      message: `Maximum likelihood did not fully converge within ${fitFull.iterations} iterations (max |grad| = ${fitFull.maxGrad.toExponential(2)}).`
    });
  }
  if (fitFull.separationWarning) {
    blocks.push({
      id: "ntc_sep",
      type: "notice",
      level: "warning",
      message: "Large parameter magnitude detected (|B| > 25), indicating possible complete or quasi-complete separation."
    });
  }
  if (design.droppedCollinear.length > 0) {
    blocks.push({
      id: "ntc_col",
      type: "notice",
      level: "warning",
      message: `Dropped collinear column(s): ${design.droppedCollinear.join(", ")}.`
    });
  }

  // 1. Case Processing & Event Encoding Summary
  if (opts.caseSummary) {
    let wEvent = 0;
    let wRef = 0;
    for (let i = 0; i < design.n; i++) {
      if (design.y01[i] === 1) wEvent += design.weights[i];
      else wRef += design.weights[i];
    }
    const totW = wEvent + wRef;
    blocks.push({
      id: "tbl_case_summary",
      type: "table",
      title: "Case Processing & Dependent Variable Encoding",
      columns: [
        { key: "item", label: "Category / Status", align: "left", format: "text" },
        { key: "code", label: "Internal Value", align: "center", format: "text" },
        { key: "n", label: "N (Weighted)", align: "right", format: "number", decimals: c.weight ? 2 : 0 },
        { key: "pct", label: "Percent", align: "right", format: "percent", decimals: 1 }
      ],
      rows: [
        { item: `Reference: ${refLabel}`, code: "0", n: wRef, pct: wRef / totW },
        { item: `Target Event: ${eventLabel}`, code: "1", n: wEvent, pct: wEvent / totW },
        { item: "Included in Analysis", code: "—", n: totW, pct: design.n / Math.max(1, design.nTotal) },
        { item: "Excluded (Missing / Invalid)", code: "—", n: design.nExcluded, pct: design.nExcluded / Math.max(1, design.nTotal) }
      ],
      footnotes: [
        `Note. Link: ${linkLabel}; Covariate transform: ${COVARIATE_TRANSFORMS[c.binaryTransform]?.label || "None"}; VCE: ${vceInfo.vceLabel}.${c.weight ? ` Weight: ${c.weight} (${c.weightType}).` : ""}`
      ]
    });
  }

  const fitMetrics = computeFitMetrics(fitFull, fitNull, design, vceInfo, "asymptotic");

  // 2. Model Fitting Information
  if (opts.modelFit) {
    const nullRowLabel = fitMetrics.isZeroIndexNull ? "Zero-Index Null (η = 0)" : "Intercept Only (Null)";
    const extraFitNote = [
      fitMetrics.isPweight
        ? "With pweight, log-likelihood values represent pseudo-log-likelihood; Omnibus Wald test is used for formal inference."
        : "",
      fitMetrics.isZeroIndexNull
        ? "No-intercept model compared against nested zero-index null (p = 0.5)."
        : ""
    ]
      .filter(Boolean)
      .join(" ");

    blocks.push({
      id: "tbl_model_fit",
      type: "table",
      title: "Model Fitting Information",
      columns: [
        { key: "model", label: "Model / Statistic", align: "left", format: "text" },
        { key: "ll", label: "Log Likelihood", align: "right", format: "number", decimals: 3 },
        { key: "neg2ll", label: "-2 Log Likelihood", align: "right", format: "number", decimals: 3 },
        { key: "chi2", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: [
        { model: nullRowLabel, ll: fitMetrics.llNull, neg2ll: fitMetrics.neg2LLNull, chi2: null, df: null, p: null },
        { model: "Final (Likelihood Ratio)", ll: fitMetrics.llFull, neg2ll: fitMetrics.neg2LLFull, chi2: fitMetrics.lrChi2, df: fitMetrics.dfModel, p: fitMetrics.lrP },
        { model: "Omnibus Wald Test", ll: null, neg2ll: null, chi2: fitMetrics.waldStat, df: fitMetrics.waldDf, p: fitMetrics.waldP }
      ],
      footnotes: [
        `Note. AIC = ${fitMetrics.aic.toFixed(3)}; AICc = ${fitMetrics.aicc !== null ? fitMetrics.aicc.toFixed(3) : "—"}; BIC = ${fitMetrics.bic.toFixed(3)}; HQIC = ${fitMetrics.hqic.toFixed(3)}.${extraFitNote ? ` ${extraFitNote}` : ""}`
      ]
    });
  }

  // 3. Pseudo R-Square
  if (opts.pseudoR2) {
    const r2Notes = [
      `McKelvey & Zavoina uses latent error variance ${c.binaryLink === "logit" ? "π²/3" : "1.000"}.`,
      fitMetrics.isPweight ? "Cox & Snell and Nagelkerke are scale-normalized by Σw_i for pweight invariance." : "",
      fitMetrics.isZeroIndexNull ? "Uncentered pseudo R² relative to zero-index null (η = 0)." : ""
    ]
      .filter(Boolean)
      .join(" ");

    blocks.push({
      id: "tbl_pseudo_r2",
      type: "table",
      title: "Pseudo R-Square",
      columns: [
        { key: "measure", label: "Measure", align: "left", format: "text" },
        { key: "val", label: "Value", align: "right", format: "number", decimals: 4 }
      ],
      rows: [
        { measure: "McFadden", val: fitMetrics.mcfadden },
        { measure: "Adjusted McFadden", val: fitMetrics.mcfaddenAdj },
        { measure: "Cox and Snell", val: fitMetrics.coxSnell },
        { measure: "Nagelkerke", val: fitMetrics.nagelkerke },
        { measure: "McKelvey & Zavoina", val: fitMetrics.mckelveyZavoina },
        { measure: "Efron", val: fitMetrics.efronR2 }
      ],
      footnotes: [`Note. ${r2Notes}`]
    });
  }

  const paramRes = buildParameterRows(fitFull, design, vceInfo, { ciLevel: ciPct, inferenceMode: "asymptotic" });

  // 4. Parameter Estimates
  if (opts.paramEstimates) {
    const cols = [
      { key: "parameter", label: "Parameter", align: "left", format: "text" },
      { key: "estimate", label: "B", align: "right", format: "number", decimals: 4 },
      { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
      { key: "stat", label: "z", align: "right", format: "number", decimals: 3 },
      { key: "wald", label: "Wald", align: "right", format: "number", decimals: 3 },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    ];
    if (c.binaryLink === "logit") {
      cols.push({ key: "expB", label: "Exp(B)", align: "right", format: "number", decimals: 4 });
    }
    if (opts.ci) {
      cols.push(
        { key: "ciLow", label: `${ciPct}% CI Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciPct}% CI Upper`, align: "right", format: "number", decimals: 4 }
      );
    }

    blocks.push({
      id: "tbl_params",
      type: "table",
      title: `Parameter Estimates — Binary ${linkLabel}`,
      columns: cols,
      rows: paramRes.rows,
      footnotes: [
        `Note. Modeling Pr(${c.dependent} = ${eventLabel}). Standard errors: ${vceInfo.vceLabel}. Converged in ${fitFull.iterations} iteration(s).`
      ]
    });
  }

  // 5. Type III Effects
  if (opts.typeIIIEffects) {
    runtime?.reportProgress?.("Computing Type III LR & Wald effect tests...");
    const eff = computeTypeIIIEffects(fitFull, design, vceInfo, (Xred) =>
      fitBinaryModel(Xred, design.y01, design.weights, { link: c.binaryLink })
    );
    blocks.push({
      id: "tbl_type3",
      type: "table",
      title: "Tests of Model Effects (Type III)",
      columns: [
        { key: "term", label: "Source", align: "left", format: "text" },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "lrChi2", label: "LR Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "lrP", label: "LR p", align: "right", format: "pvalue", decimals: 3 },
        { key: "wald", label: "Wald Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "waldP", label: "Wald p", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: eff,
      footnotes: [
        `Note. Type III tests evaluate dropping each model term while retaining all remaining terms.${fitMetrics.isPweight ? " Under pweight, refer to Wald Chi-Square." : ""}`
      ]
    });
  }

  // 6. Collinearity GVIF
  if (opts.collinearity) {
    const gvif = computeModelGvif(design, vceInfo);
    if (gvif.length > 0) {
      blocks.push({
        id: "tbl_gvif",
        type: "table",
        title: "Collinearity Diagnostics (GVIF)",
        columns: [
          { key: "term", label: "Term", align: "left", format: "text" },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "gvif", label: "GVIF", align: "right", format: "number", decimals: 3 },
          { key: "gvifAdj", label: "GVIF^(1/(2·df))", align: "right", format: "number", decimals: 3 },
          { key: "equivVif", label: "Equiv. VIF", align: "right", format: "number", decimals: 3 },
          { key: "tolerance", label: "Tolerance", align: "right", format: "number", decimals: 3 }
        ],
        rows: gvif,
        footnotes: ["Note. Generalized Variance Inflation Factor (Fox & Monette, 1992) computed from the parameter correlation matrix."]
      });
    }
  }

  // 7. Parameter Correlation Matrix
  if (opts.paramCorrMatrix) {
    blocks.push(buildParamCorrelationBlock(vceInfo.vce, design.colMeta.map((m) => m.colName)));
  }

  // 8. Marginal Effects (AME & MEM)
  for (const mMode of ["ame", "mem"]) {
    if (!opts[mMode]) continue;
    runtime?.reportProgress?.(`Computing ${mMode.toUpperCase()} with Delta-Method SE...`);
    const me = computeMarginalEffects(fitFull, design, vceInfo, { mode: mMode, ciLevel: ciPct });
    if (me.rows.length > 0) {
      blocks.push({
        id: `tbl_${mMode}`,
        type: "table",
        title: mMode === "ame" ? "Average Marginal Effects (AME)" : "Marginal Effects at Means (MEM)",
        columns: [
          { key: "variable", label: "Predictor", align: "left", format: "text" },
          { key: "effectType", label: "Type", align: "left", format: "text" },
          { key: "estimate", label: "dy/dx (Δ)", align: "right", format: "number", decimals: 4 },
          { key: "se", label: "Delta SE", align: "right", format: "number", decimals: 4 },
          { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ciLow", label: `${ciPct}% CI Lower`, align: "right", format: "number", decimals: 4 },
          { key: "ciHigh", label: `${ciPct}% CI Upper`, align: "right", format: "number", decimals: 4 }
        ],
        rows: me.rows,
        footnotes: [`Note. Outcome: Pr(${c.dependent} = ${eventLabel} | X). Delta-Method standard errors computed using ${vceInfo.vceLabel}.`]
      });
    }
  }

  // 9. Classification & Calibration
  const cutoff = Math.min(0.95, Math.max(0.05, Number(opts.binCutoff) || 0.5));
  if (opts.binClassification) {
    const cls = computeBinaryClassification(fitFull, design, cutoff);
    blocks.push({
      id: "tbl_classification",
      type: "table",
      title: `Classification Table (Cut-off = ${cutoff.toFixed(2)})`,
      columns: [
        { key: "obs", label: "Observed", align: "left", format: "text" },
        { key: "pred0", label: `Predicted: ${refLabel}`, align: "right", format: "number", decimals: c.weight ? 1 : 0 },
        { key: "pred1", label: `Predicted: ${eventLabel}`, align: "right", format: "number", decimals: c.weight ? 1 : 0 },
        { key: "pctCorrect", label: "Percent Correct", align: "right", format: "percent", decimals: 1 }
      ],
      rows: [
        { obs: refLabel, pred0: cls.tn, pred1: cls.fp, pctCorrect: cls.specificity },
        { obs: eventLabel, pred0: cls.fn, pred1: cls.tp, pctCorrect: cls.sensitivity },
        { obs: "Overall Percentage", pred0: null, pred1: null, pctCorrect: cls.accuracy }
      ],
      footnotes: [
        `Note. Sensitivity = ${(cls.sensitivity * 100).toFixed(1)}%; Specificity = ${(cls.specificity * 100).toFixed(1)}%; PPV = ${(cls.ppv * 100).toFixed(1)}%; NPV = ${(cls.npv * 100).toFixed(1)}%; F1 = ${cls.f1.toFixed(3)}; Cohen's κ = ${cls.kappa.toFixed(3)}; Adj. Count R² = ${cls.adjCountR2.toFixed(3)}; Brier = ${cls.brierScore.toFixed(4)}; Log-Loss = ${cls.logLoss.toFixed(4)}.`
      ]
    });
  }

  // 10. Hosmer-Lemeshow GoF
  if (opts.binHosmerLemeshow) {
    const hl = computeHosmerLemeshowTest(fitFull, design, opts.binHlGroups || 10);
    blocks.push({
      id: "tbl_hl",
      type: "table",
      title: "Hosmer and Lemeshow Goodness-of-Fit Test",
      columns: [
        { key: "groups", label: "Groups", align: "right", format: "integer" },
        { key: "chi2", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: [{ groups: hl.groups, chi2: hl.chi2, df: hl.df, p: hl.p }],
      footnotes: ["Note. Tie-safe decile grouping without splitting identical predicted probabilities."]
    });
  }

  // 11. Covariate Pattern GoF
  if (opts.binCovPatternGoF) {
    const gof = computeCovariatePatternGoF(fitFull, design);
    blocks.push({
      id: "tbl_cov_gof",
      type: "table",
      title: "Goodness-of-Fit (Covariate Patterns)",
      columns: [
        { key: "test", label: "Statistic", align: "left", format: "text" },
        { key: "val", label: "Value", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "ratio", label: "Value / df", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: [
        { test: "Pearson Chi-Square", val: gof.pearsonChi2, df: gof.df, ratio: gof.pearsonRatio, p: gof.pearsonP },
        { test: "Deviance", val: gof.devianceChi2, df: gof.df, ratio: gof.devianceRatio, p: gof.devianceP }
      ],
      footnotes: [
        `Note. Based on ${gof.nPatterns} distinct covariate pattern(s).${fitMetrics.isPweight ? " Weighted with raw pweight totals (pseudo-count scale)." : ""}`
      ]
    });
  }

  // 12. ROC & DeLong AUC
  let rocRes = null;
  if (opts.binRocAuc || opts.binPlotRoc) {
    rocRes = computeRocAndDeLongAuc(fitFull, design, ciPct);
  }
  if (opts.binRocAuc && rocRes?.available) {
    blocks.push({
      id: "tbl_roc",
      type: "table",
      title: "ROC Curve Summary (DeLong Standard Error)",
      columns: [
        { key: "auc", label: "AUC", align: "right", format: "number", decimals: 4 },
        { key: "se", label: "DeLong SE", align: "right", format: "number", decimals: 4 },
        { key: "ciLow", label: `${ciPct}% CI Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciPct}% CI Upper`, align: "right", format: "number", decimals: 4 },
        { key: "pNull", label: "p (AUC = 0.5)", align: "right", format: "pvalue", decimals: 3 },
        { key: "gini", label: "Gini", align: "right", format: "number", decimals: 4 },
        { key: "optCut", label: "Youden Cut-off", align: "right", format: "number", decimals: 3 }
      ],
      rows: [
        {
          auc: rocRes.auc,
          se: rocRes.se,
          ciLow: rocRes.ciLow,
          ciHigh: rocRes.ciHigh,
          pNull: rocRes.pNull,
          gini: rocRes.gini,
          optCut: rocRes.optimalCutoff
        }
      ],
      footnotes: [
        `Note. Optimal Youden's J = ${rocRes.youdenJ.toFixed(3)} (Sensitivity = ${(rocRes.optimalSens * 100).toFixed(1)}%, Specificity = ${(rocRes.optimalSpec * 100).toFixed(1)}%).`
      ]
    });
  }

  // 13. Pregibon Linktest
  if (opts.binLinktest) {
    const lt = computePregibonLinktest(fitFull, design, { vceType: opts.vceType });
    if (lt.available) {
      blocks.push({
        id: "tbl_linktest",
        type: "table",
        title: "Pregibon Link Specification Test (linktest)",
        columns: [
          { key: "term", label: "Term", align: "left", format: "text" },
          { key: "estimate", label: "B", align: "right", format: "number", decimals: 4 },
          { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
          { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: lt.rows,
        footnotes: ["Note. Auxiliary regression of Y on linear predictor _hat and squared linear predictor _hatsq."]
      });
    }
  }

  // 14. Probit Normality & Heteroskedasticity LM Tests (Probit link only)
  if (opts.binProbitLm && c.binaryLink === "probit") {
    const lm = computeProbitLmTests(fitFull, design);
    blocks.push({
      id: "tbl_probit_lm",
      type: "table",
      title: "Probit Specification Tests (OPG Conditional Moment LM)",
      columns: [
        { key: "test", label: "Test", align: "left", format: "text" },
        { key: "stat", label: "LM Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
        { key: "h0", label: "Null Hypothesis", align: "left", format: "text" }
      ],
      rows: lm.tests,
      footnotes: ["Note. Based on Bera-Jarque-Lee (1984) and Chesher-Irish (1987) generalized residuals."]
    });
  }

  // 15. Case-Level Effective Dose (ED/LD + Fieller CI)
  if (opts.binEffectiveDose) {
    const ed = computeBinaryEffectiveDoses(fitFull, design, vceInfo, ciPct);
    if (ed) {
      const cols = [
        { key: "prob", label: "Probability", align: "right", format: "number", decimals: 2 },
        { key: "doseEst", label: `Effective ${ed.covariate}`, align: "right", format: "number", decimals: 4 },
        { key: "doseLow", label: `${ciPct}% Fieller Lower`, align: "right", format: "number", decimals: 4 },
        { key: "doseHigh", label: `${ciPct}% Fieller Upper`, align: "right", format: "number", decimals: 4 }
      ];
      if (ed.isLog) {
        cols.push({ key: "transEst", label: `${c.binaryTransform}(${ed.covariate})`, align: "right", format: "number", decimals: 4 });
      }
      blocks.push({
        id: "tbl_bin_ed",
        type: "table",
        title: "Effective Dose Estimates (Fieller Fiducial CI)",
        columns: cols,
        rows: ed.rows,
        footnotes: [
          `Note. Fieller index g = ${ed.fiellerG.toFixed(4)}. ${ed.fiellerG >= 1 ? "Confidence limits are unbounded because g ≥ 1." : ""}`
        ]
      });
    }
  }

  // 16. Casewise Outliers
  if (opts.binCasewise) {
    const thr = Number(opts.binCasewiseThreshold) || 2.0;
    const outliers = computeBinaryCasewiseOutliers(fitFull, design, thr);
    blocks.push({
      id: "tbl_bin_casewise",
      type: "table",
      title: `Casewise Residual Diagnostics (|Residual| ≥ ${thr.toFixed(1)})`,
      columns: [
        { key: "caseNum", label: "Row #", align: "right", format: "integer" },
        { key: "observed", label: "Observed (0/1)", align: "right", format: "integer" },
        { key: "predictedProb", label: "Predicted Pr", align: "right", format: "number", decimals: 4 },
        { key: "pearsonResid", label: "Pearson Resid", align: "right", format: "number", decimals: 3 },
        { key: "devianceResid", label: "Deviance Resid", align: "right", format: "number", decimals: 3 }
      ],
      rows: outliers,
      footnotes: [
        outliers.length === 0
          ? `Note. No observations exceeded |Residual| ≥ ${thr.toFixed(1)}.`
          : `Note. Showing up to 50 largest residual cases sorted by |Pearson Resid|.`
      ]
    });
  }

  // 17. SVG Plots
  if (opts.binPlotRoc && rocRes?.available) {
    const svg = buildRocCurveSvg(rocRes, linkLabel);
    if (svg) {
      blocks.push({
        id: "plt_roc",
        type: "chart",
        title: `ROC Curve — Binary ${linkLabel}`,
        renderType: "svg",
        svg,
        footnotes: [`Note. DeLong AUC = ${rocRes.auc.toFixed(4)} (${ciPct}% CI [${rocRes.ciLow.toFixed(4)}, ${rocRes.ciHigh.toFixed(4)}]).`]
      });
    }
  }
  if (opts.binPlotProb) {
    const svg = buildProbabilityCurveSvg(fitFull, design, cutoff);
    if (svg) {
      blocks.push({
        id: "plt_prob",
        type: "chart",
        title: `Predicted Probability Curve — Binary ${linkLabel}`,
        renderType: "svg",
        svg,
        footnotes: [`Note. Dashed red line indicates classification cut-off (${cutoff.toFixed(2)}).`]
      });
    }
  }
  if (opts.plotForest) {
    const svg = buildCoefficientForestSvg(paramRes.rows, `Binary ${linkLabel} Coefficients (${ciPct}% CI)`);
    if (svg) {
      blocks.push({
        id: "plt_forest",
        type: "chart",
        title: "Parameter Estimates Forest Plot",
        renderType: "svg",
        svg,
        footnotes: ["Note. Blue markers denote p < .05; dashed red line marks zero."]
      });
    }
  }

  return {
    title: `Binary ${linkLabel} Regression`,
    subtitle: `${c.dependent} (${eventLabel} vs. ${refLabel}) | N = ${design.n} | ${vceInfo.vceLabel}`,
    meta: { nUsed: design.n, nExcluded: design.nExcluded },
    blocks
  };
}

function runBioassayPipeline(dataContext, c, runtime) {
  const opts = c.opts;
  const linkLabel = c.bioLink === "logit" ? "Logit" : "Probit";
  const ciPct = Number(opts.ciLevel) || 95;

  runtime?.reportProgress?.(`Running SPSS-parity ${linkLabel} Bioassay Fisher Scoring...`);

  const fMin = c.bioFactorMin !== "" ? Number(c.bioFactorMin) : null;
  const fMax = c.bioFactorMax !== "" ? Number(c.bioFactorMax) : null;

  const res = runBioassayAnalysis(dataContext, {
    responseVar: c.bioResponse,
    totalVar: c.bioTotal,
    covariates: c.bioCovariates,
    factorVar: c.bioFactor,
    factorMin: Number.isFinite(fMin) ? fMin : null,
    factorMax: Number.isFinite(fMax) ? fMax : null,
    covariateTransform: c.bioTransform,
    naturalResponseMode: c.bioNaturalMode,
    naturalResponseValue: Number(c.bioNaturalValue) || 0,
    link: c.bioLink,
    maxIterations: opts.bioMaxIter,
    stepLimit: opts.bioStepLimit,
    tolerance: opts.bioTolerance,
    ciLevel: ciPct,
    heterogeneityAlpha: opts.bioHeterogeneityAlpha,
    computeParallelism: opts.bioParallelism && !!c.bioFactor,
    computeRmp: opts.bioRmp && !!c.bioFactor && c.bioCovariates.length === 1,
    computeFiducial: opts.bioFiducial && c.bioCovariates.length === 1
  });

  const { prep, fit, modelFit } = res;
  const blocks = [];

  if (!fit.converged) {
    blocks.push({
      id: "ntc_bio_conv",
      type: "notice",
      level: "warning",
      message: `Estimation reached maximum iterations (${fit.iterations}) before optimality tolerance (${opts.bioTolerance}) was met.`
    });
  }
  if (modelFit.useHeterogeneity) {
    blocks.push({
      id: "ntc_bio_het",
      type: "notice",
      level: "info",
      message: `Pearson Goodness-of-Fit p = ${modelFit.pearsonP.toFixed(4)} < ${modelFit.heterogeneityAlpha}. A heterogeneity factor (h = ${modelFit.hFactor.toFixed(4)}) and Student-t critical value (df = ${modelFit.pearsonDf}) are applied to fiducial limits.`
    });
  }

  // 1. Data & Model Information
  blocks.push({
    id: "tbl_bio_info",
    type: "table",
    title: "Bioassay Data Information",
    columns: [
      { key: "metric", label: "Item", align: "left", format: "text" },
      { key: "value", label: "Value", align: "right", format: "text" }
    ],
    rows: [
      { metric: "Model Link", value: linkLabel },
      { metric: "Covariate Transform", value: COVARIATE_TRANSFORMS[c.bioTransform]?.label || "None" },
      { metric: "Valid Dose-Response Rows", value: `${prep.m} (${prep.nControlRows} control row(s))` },
      { metric: "Excluded Rows", value: String(prep.nExcluded) },
      { metric: "Total Subjects Observed (Σn)", value: String(prep.totalSubjects) },
      { metric: "Total Responses (Σr)", value: String(prep.totalResponses) },
      { metric: "Natural Response Rate (C)", value: c.bioNaturalMode === "none" ? "None (0)" : `${fit.C.toFixed(4)} (${c.bioNaturalMode})` }
    ],
    footnotes: [
      `Note. Response: ${c.bioResponse}; Total: ${c.bioTotal}${c.bioFactor ? `; Factor: ${c.bioFactor} (${prep.G} levels)` : ""}. Iterations: ${fit.iterations}.`
    ]
  });

  // 2. Parameter Estimates
  blocks.push({
    id: "tbl_bio_params",
    type: "table",
    title: "Parameter Estimates",
    columns: [
      { key: "section", label: "Component", align: "left", format: "text" },
      { key: "parameter", label: "Parameter", align: "left", format: "text" },
      { key: "estimate", label: "Estimate", align: "right", format: "number", decimals: 4 },
      { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
      { key: "z", label: "Z", align: "right", format: "number", decimals: 3 },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
      { key: "ciLow", label: `${ciPct}% CI Lower`, align: "right", format: "number", decimals: 4 },
      { key: "ciHigh", label: `${ciPct}% CI Upper`, align: "right", format: "number", decimals: 4 }
    ],
    rows: res.parameterRows,
    footnotes: [
      `Note. Model: ${linkLabel}(p) = Intercept + B·X${fit.C > 0 ? " with Abbott correction P* = C + (1 - C)·F(η)" : ""}.`
    ]
  });

  // 3. Chi-Square Goodness-of-Fit Tests
  blocks.push({
    id: "tbl_bio_gof",
    type: "table",
    title: "Chi-Square Goodness-of-Fit Tests",
    columns: [
      { key: "test", label: "Test", align: "left", format: "text" },
      { key: "chi2", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
      { key: "df", label: "df", align: "right", format: "integer" },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: [
      { test: "Pearson Goodness-of-Fit", chi2: modelFit.pearsonChi2, df: modelFit.pearsonDf, p: modelFit.pearsonP },
      { test: "Deviance (Likelihood Ratio)", chi2: modelFit.deviance, df: modelFit.devianceDf, p: modelFit.devianceP }
    ],
    footnotes: [
      modelFit.useHeterogeneity
        ? `Note. Heterogeneity factor active: h = ${modelFit.hFactor.toFixed(4)} (p < ${modelFit.heterogeneityAlpha}).`
        : `Note. No heterogeneity factor applied (threshold α = ${modelFit.heterogeneityAlpha}).`
    ]
  });

  // 4. Optional Model Comparison & Info Criteria
  if (opts.bioModelFitCriteria) {
    blocks.push({
      id: "tbl_bio_ic",
      type: "table",
      title: "Model Likelihood & Information Criteria",
      columns: [
        { key: "llNull", label: "LL (Null)", align: "right", format: "number", decimals: 3 },
        { key: "llFull", label: "LL (Full)", align: "right", format: "number", decimals: 3 },
        { key: "lrChi2", label: "LR Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "lrP", label: "p", align: "right", format: "pvalue", decimals: 3 },
        { key: "aic", label: "AIC", align: "right", format: "number", decimals: 3 },
        { key: "bic", label: "BIC", align: "right", format: "number", decimals: 3 },
        { key: "hqic", label: "HQIC", align: "right", format: "number", decimals: 3 }
      ],
      rows: [
        {
          llNull: modelFit.llNull,
          llFull: modelFit.llFull,
          lrChi2: modelFit.lrChi2,
          df: modelFit.dfModel,
          lrP: modelFit.lrP,
          aic: modelFit.aic,
          bic: modelFit.bic,
          hqic: modelFit.hqic
        }
      ],
      footnotes: [`Note. AICc = ${modelFit.aicc !== null ? modelFit.aicc.toFixed(3) : "—"}; BIC/HQIC use total observed subjects (Σn = ${prep.totalSubjects}).`]
    });
  }

  // 5. Parallelism Test
  if (opts.bioParallelism && res.parallelism?.available) {
    blocks.push({
      id: "tbl_bio_parallel",
      type: "table",
      title: "Test of Parallelism",
      columns: [
        { key: "method", label: "Method", align: "left", format: "text" },
        { key: "chi2", label: "Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: [
        { method: "Pearson Chi-Square (SPSS)", chi2: res.parallelism.pearsonChi2, df: res.parallelism.df, p: res.parallelism.pearsonP },
        { method: "Likelihood Ratio Chi-Square", chi2: res.parallelism.lrChi2, df: res.parallelism.df, p: res.parallelism.lrP }
      ],
      footnotes: ["Note. Tests the null hypothesis that dose-response slopes are equal across all Factor levels."]
    });
  }

  // 6. Relative Median Potency (RMP)
  if (opts.bioRmp && res.rmp?.available) {
    blocks.push({
      id: "tbl_bio_rmp",
      type: "table",
      title: res.rmp.isRatio ? "Relative Median Potency Estimates" : "Median Effective Dose Differences",
      columns: [
        { key: "comparison", label: "Factor Comparison", align: "left", format: "text" },
        { key: "estimate", label: res.rmp.isRatio ? "Relative Potency" : "Median Diff.", align: "right", format: "number", decimals: 4 },
        { key: "ciLow", label: `${ciPct}% Fiducial Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciPct}% Fiducial Upper`, align: "right", format: "number", decimals: 4 }
      ],
      rows: res.rmp.rows,
      footnotes: [
        res.rmp.isRatio
          ? `Note. Ratio of median effective doses (ED50_B / ED50_A) back-transformed from ${c.bioTransform} scale.`
          : "Note. Without log transformation, potency comparison represents additive shift in median dose (ED50_B − ED50_A)."
      ]
    });
  }

  // 7. Cell Counts & Residuals (Frequencies)
  if (opts.bioFrequencies) {
    const covCols = c.bioCovariates.map((cv, idx) => ({
      key: `x_${idx}`,
      label: c.bioTransform === "none" ? cv : `${c.bioTransform}(${cv})`,
      align: "right",
      format: "number",
      decimals: 3
    }));

    const cols = [
      { key: "rowNum", label: "Row", align: "right", format: "integer" },
      ...(c.bioFactor ? [{ key: "groupLabel", label: c.bioFactor, align: "left", format: "text" }] : []),
      ...covCols,
      { key: "n", label: "Number of Subjects", align: "right", format: "number", decimals: 0 },
      { key: "observed", label: "Observed Responses", align: "right", format: "number", decimals: 0 },
      { key: "expected", label: "Expected Responses", align: "right", format: "number", decimals: 3 },
      { key: "residual", label: "Residual", align: "right", format: "number", decimals: 3 },
      { key: "probability", label: "Probability", align: "right", format: "number", decimals: 4 }
    ];

    const rows = res.cellRows.map((cr) => {
      const rObj = {
        rowNum: cr.rowNum,
        groupLabel: cr.isControl ? `${cr.groupLabel} (Control)` : cr.groupLabel,
        n: cr.n,
        observed: cr.observed,
        expected: cr.expected,
        residual: cr.residual,
        probability: cr.probability
      };
      cr.xTrans.forEach((v, idx) => {
        rObj[`x_${idx}`] = cr.isControl ? null : v;
      });
      return rObj;
    });

    blocks.push({
      id: "tbl_bio_freq",
      type: "table",
      title: "Cell Counts and Residuals",
      columns: cols,
      rows,
      footnotes: ["Note. Expected Responses = Total Observed × Predicted Probability."]
    });
  }

  // 8. Fieller Fiducial Confidence Limits (0.01..0.99)
  if (opts.bioFiducial && res.fiducial?.available) {
    const fid = res.fiducial;
    const covName = c.bioCovariates[0];
    for (const grp of fid.groups) {
      const cols = [
        { key: "prob", label: "Probability", align: "right", format: "number", decimals: 2 }
      ];
      if (fid.isLog) {
        cols.push(
          { key: "transformedEst", label: `${c.bioTransform}(${covName})`, align: "right", format: "number", decimals: 4 },
          { key: "transformedLow", label: `${ciPct}% Lower (Log)`, align: "right", format: "number", decimals: 4 },
          { key: "transformedHigh", label: `${ciPct}% Upper (Log)`, align: "right", format: "number", decimals: 4 }
        );
      }
      cols.push(
        { key: "doseEst", label: `Dose (${covName})`, align: "right", format: "number", decimals: 4 },
        { key: "doseLow", label: `${ciPct}% Fiducial Lower`, align: "right", format: "number", decimals: 4 },
        { key: "doseHigh", label: `${ciPct}% Fiducial Upper`, align: "right", format: "number", decimals: 4 }
      );

      blocks.push({
        id: `tbl_bio_fid_${grp.groupIdx}`,
        type: "table",
        title: c.bioFactor
          ? `Confidence Limits for Effective Doses — ${c.bioFactor}: ${grp.groupLabel}`
          : "Confidence Limits for Effective Doses (Fiducial)",
        columns: cols,
        rows: grp.rows,
        footnotes: [
          `Note. Fieller g = ${fid.fiellerG.toFixed(4)}; critical value = ${fid.tCrit.toFixed(3)} (${fid.useHeterogeneity ? `t with df=${modelFit.pearsonDf}, h=${fid.hFactor.toFixed(3)}` : "Normal z"}).${fid.fiellerG >= 1 ? " Fiducial bounds are unbounded because g ≥ 1." : ""}`
        ]
      });
    }
  }

  // 9. Parameter Correlation Matrix
  if (opts.paramCorrMatrix) {
    const pNames = fit.colMeta.map((m) => m.name);
    if (prep.naturalResponseMode === "estimate") pNames.push("Natural Response (C)");
    blocks.push(buildParamCorrelationBlock(fit.cov, pNames));
  }

  // 10. SVG Plots
  if (opts.bioPlotDoseResponse && prep.q === 1) {
    const svg = buildDoseResponseSvg(res);
    if (svg) {
      blocks.push({
        id: "plt_bio_dr",
        type: "chart",
        title: `${linkLabel} Dose-Response Curve`,
        renderType: "svg",
        svg,
        footnotes: ["Note. Vertical dashed drop-lines mark ED50/LD50 with shaded horizontal Fieller confidence bars."]
      });
    }
  }
  if (opts.plotForest) {
    const svg = buildCoefficientForestSvg(res.parameterRows, `Bioassay ${linkLabel} Parameter Estimates (${ciPct}% CI)`);
    if (svg) {
      blocks.push({
        id: "plt_forest",
        type: "chart",
        title: "Parameter Estimates Forest Plot",
        renderType: "svg",
        svg,
        footnotes: ["Note. Blue markers denote p < .05; dashed red line marks zero."]
      });
    }
  }

  return {
    title: `${linkLabel} Bioassay Analysis (Events / Trials)`,
    subtitle: `${c.bioResponse} / ${c.bioTotal} | Rows = ${prep.m} (Σn = ${prep.totalSubjects})`,
    meta: { nUsed: prep.m, nExcluded: prep.nExcluded },
    blocks
  };
}

function runTobitPipeline(dataContext, c, runtime) {
  const opts = c.opts;
  const isTrunc = c.tobitVariant === "truncated";
  const modelTitle = isTrunc ? "Truncated Normal Regression" : "Tobit (Censored Normal) Regression";
  const ciPct = Number(opts.ciLevel) || 95;

  const hasL = c.censoringType === "left" || c.censoringType === "two_limit";
  const hasU = c.censoringType === "right" || c.censoringType === "two_limit";
  const lowerLimit = hasL ? Number(c.lowerLimit) : -Infinity;
  const upperLimit = hasU ? Number(c.upperLimit) : Infinity;

  runtime?.reportProgress?.(`Preparing design matrix for ${modelTitle}...`);

  const design = prepareRegressionDesign(dataContext, {
    dependent: c.dependent,
    factors: c.factors,
    covariates: c.covariates,
    terms: buildActiveTerms(c),
    includeIntercept: opts.includeIntercept,
    contrastMap: c.contrastMap,
    covariateTransform: c.tobitTransform,
    weightVar: c.weight,
    weightType: c.weightType,
    clusterVar: c.cluster
  });
  design.dependentName = c.dependent;
  design.yNum = design.yRaw.map((v) => Number(v));

  if (isTrunc) {
    subsetDesignForTruncation(design, lowerLimit, upperLimit);
  }

  if (design.n < design.p + 2) {
    throw new Error(`Insufficient valid observations (${design.n}) for ${design.p + 1} parameters.`);
  }

  const fitOne = (Xmat) =>
    isTrunc
      ? fitTruncatedModel(Xmat, design.yNum, design.weights, { lowerLimit, upperLimit })
      : fitTobitModel(Xmat, design.yNum, design.weights, { lowerLimit, upperLimit });

  runtime?.reportProgress?.(`Running ${modelTitle} Maximum Likelihood...`);
  const fitFull = fitOne(design.X);
  const fitNull = opts.includeIntercept
    ? fitOne(Array.from({ length: design.n }, () => [1]))
    : fitZeroIndexNull(isTrunc ? "truncated" : "tobit", design.yNum, design.weights, { lowerLimit, upperLimit });

  const vceInfo = computeUnifiedVce(fitFull, {
    vceType: opts.vceType,
    weights: design.weights,
    weightVar: design.weightVar,
    weightType: design.weightType,
    clusters: design.clusters
  });

  const blocks = [];

  if (!fitFull.converged) {
    blocks.push({
      id: "ntc_tob_conv",
      type: "notice",
      level: "warning",
      message: `Maximum likelihood did not reach strict gradient tolerance within ${fitFull.iterations} iterations (max |grad| = ${fitFull.maxGrad.toExponential(2)}).`
    });
  }
  if (design.droppedCollinear.length > 0) {
    blocks.push({
      id: "ntc_col",
      type: "notice",
      level: "warning",
      message: `Dropped collinear column(s): ${design.droppedCollinear.join(", ")}.`
    });
  }

  const limitDesc =
    c.censoringType === "left"
      ? `Lower limit L = ${lowerLimit}`
      : c.censoringType === "right"
        ? `Upper limit U = ${upperLimit}`
        : `Two-limit [L = ${lowerLimit}, U = ${upperLimit}]`;

  // 1. Censoring / Truncation Summary
  if (opts.caseSummary) {
    const cens = fitFull.censoring;
    const sumRows = isTrunc
      ? [
          { cat: "In-Bounds (Included)", count: design.n, pct: design.n / Math.max(1, design.n + design.nTruncatedOut) },
          ...(hasL ? [{ cat: `Truncated Left (Y ≤ ${lowerLimit})`, count: design.nTruncatedLeft, pct: design.nTruncatedLeft / Math.max(1, design.n + design.nTruncatedOut) }] : []),
          ...(hasU ? [{ cat: `Truncated Right (Y ≥ ${upperLimit})`, count: design.nTruncatedRight, pct: design.nTruncatedRight / Math.max(1, design.n + design.nTruncatedOut) }] : []),
          { cat: "Excluded (Missing / Invalid)", count: design.nExcluded, pct: design.nExcluded / Math.max(1, design.nTotal) }
        ]
      : [
          ...(hasL ? [{ cat: `Left-Censored (Y ≤ ${lowerLimit})`, count: cens.nLeft, pct: cens.nLeft / design.n }] : []),
          { cat: "Uncensored", count: cens.nUncensored, pct: cens.nUncensored / design.n },
          ...(hasU ? [{ cat: `Right-Censored (Y ≥ ${upperLimit})`, count: cens.nRight, pct: cens.nRight / design.n }] : []),
          { cat: "Total Included", count: design.n, pct: 1.0 }
        ];

    blocks.push({
      id: "tbl_cens_summary",
      type: "table",
      title: isTrunc ? "Truncation Summary" : "Observation & Censoring Summary",
      columns: [
        { key: "cat", label: "Observation Status", align: "left", format: "text" },
        { key: "count", label: "Count", align: "right", format: "integer" },
        { key: "pct", label: "Percent", align: "right", format: "percent", decimals: 1 }
      ],
      rows: sumRows,
      footnotes: [
        `Note. ${limitDesc}; VCE: ${vceInfo.vceLabel}; Inference: ${opts.inferenceMode === "small_sample" ? "Small-sample t / F (STATA)" : "Asymptotic z / χ² (EViews/R/SPSS)"}.${c.weight ? ` Weight: ${c.weight} (${c.weightType}).` : ""}`
      ]
    });
  }

  const fitMetrics = computeFitMetrics(fitFull, fitNull, design, vceInfo, opts.inferenceMode);

  // 2. Model Fitting Information
  if (opts.modelFit) {
    const nullRowLabel = fitMetrics.isZeroIndexNull ? "Zero-Index Null (η = 0, σ only)" : "Intercept Only (Null)";
    const modRows = [
      { model: nullRowLabel, ll: fitMetrics.llNull, neg2ll: fitMetrics.neg2LLNull, stat: null, df: null, p: null },
      { model: "Final (Likelihood Ratio χ²)", ll: fitMetrics.llFull, neg2ll: fitMetrics.neg2LLFull, stat: fitMetrics.lrChi2, df: fitMetrics.dfModel, p: fitMetrics.lrP }
    ];
    if (opts.inferenceMode === "small_sample" && fitMetrics.fStat !== null) {
      modRows.push({
        model: `Omnibus F(${fitMetrics.waldDf}, ${Math.round(fitMetrics.fDf2)})`,
        ll: null,
        neg2ll: null,
        stat: fitMetrics.fStat,
        df: fitMetrics.waldDf,
        p: fitMetrics.fP
      });
    } else {
      modRows.push({
        model: "Omnibus Wald χ²",
        ll: null,
        neg2ll: null,
        stat: fitMetrics.waldStat,
        df: fitMetrics.waldDf,
        p: fitMetrics.waldP
      });
    }

    const extraNote = [
      fitMetrics.isPweight ? "With pweight, log-likelihood values represent pseudo-log-likelihood; Omnibus Wald/F test is used for formal inference." : "",
      fitMetrics.isZeroIndexNull ? "No-intercept model compared against nested zero-index null (μ = 0, σ free)." : ""
    ]
      .filter(Boolean)
      .join(" ");

    blocks.push({
      id: "tbl_model_fit",
      type: "table",
      title: "Model Fitting Information",
      columns: [
        { key: "model", label: "Model / Test", align: "left", format: "text" },
        { key: "ll", label: "Log Likelihood", align: "right", format: "number", decimals: 3 },
        { key: "neg2ll", label: "-2 Log Likelihood", align: "right", format: "number", decimals: 3 },
        { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: modRows,
      footnotes: [
        `Note. AIC = ${fitMetrics.aic.toFixed(3)}; AICc = ${fitMetrics.aicc !== null ? fitMetrics.aicc.toFixed(3) : "—"}; BIC = ${fitMetrics.bic.toFixed(3)}; HQIC = ${fitMetrics.hqic.toFixed(3)}.${extraNote ? ` ${extraNote}` : ""}`
      ]
    });
  }

  // 3. Pseudo R-Square
  if (opts.pseudoR2) {
    const r2Notes = [
      fitMetrics.mcfaddenValid
        ? "McKelvey & Zavoina R² = Var(Xβ) / (Var(Xβ) + σ²) is always bounded in [0, 1] for continuous censored models."
        : "McFadden R² is omitted because the continuous null log-likelihood is non-negative (LL₀ ≥ 0); use McKelvey & Zavoina R² or Observed R².",
      fitMetrics.isPweight ? "Cox & Snell is scale-normalized by Σw_i for pweight invariance." : "",
      fitMetrics.isZeroIndexNull ? "Uncentered pseudo R² relative to zero-index null (μ = 0)." : ""
    ]
      .filter(Boolean)
      .join(" ");

    blocks.push({
      id: "tbl_pseudo_r2",
      type: "table",
      title: "Goodness-of-Fit & Pseudo R-Square",
      columns: [
        { key: "measure", label: "Measure", align: "left", format: "text" },
        { key: "val", label: "Value", align: "right", format: "number", decimals: 4 }
      ],
      rows: [
        { measure: "McKelvey & Zavoina R² (Latent)", val: fitMetrics.mckelveyZavoina },
        { measure: "Observed Squared Correlation R² (Corr(Y, E[Y|X])²)", val: fitMetrics.observedR2 },
        { measure: "McFadden's Pseudo R²", val: fitMetrics.mcfadden },
        { measure: "Cox & Snell Pseudo R²", val: fitMetrics.coxSnell }
      ],
      footnotes: [`Note. ${r2Notes}`]
    });
  }

  const paramRes = buildParameterRows(fitFull, design, vceInfo, {
    ciLevel: ciPct,
    inferenceMode: opts.inferenceMode
  });

  // 4. Parameter Estimates
  if (opts.paramEstimates) {
    const statLabel = paramRes.useT ? "t" : "z";
    const cols = [
      { key: "parameter", label: "Parameter", align: "left", format: "text" },
      { key: "estimate", label: "B", align: "right", format: "number", decimals: 4 },
      { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
      { key: "stat", label: statLabel, align: "right", format: "number", decimals: 3 },
      { key: "wald", label: "Wald", align: "right", format: "number", decimals: 3 },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    ];
    if (opts.ci) {
      cols.push(
        { key: "ciLow", label: `${ciPct}% CI Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciPct}% CI Upper`, align: "right", format: "number", decimals: 4 }
      );
    }

    blocks.push({
      id: "tbl_params",
      type: "table",
      title: `Parameter Estimates — ${modelTitle}`,
      columns: cols,
      rows: paramRes.rows,
      footnotes: [
        `Note. ${limitDesc}. Scale SEs via Delta Method from Log(Sigma). Converged in ${fitFull.iterations} iteration(s).${paramRes.useT ? ` Two-tailed t-tests use df = ${Math.round(paramRes.dfT)}.` : ""}`
      ]
    });
  }

  // 5. Type III Effects
  if (opts.typeIIIEffects) {
    runtime?.reportProgress?.("Computing Type III LR & Wald effect tests...");
    const eff = computeTypeIIIEffects(fitFull, design, vceInfo, (Xred) => fitOne(Xred));
    blocks.push({
      id: "tbl_type3",
      type: "table",
      title: "Tests of Model Effects (Type III)",
      columns: [
        { key: "term", label: "Source", align: "left", format: "text" },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "lrChi2", label: "LR Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "lrP", label: "LR p", align: "right", format: "pvalue", decimals: 3 },
        { key: "wald", label: "Wald Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "waldP", label: "Wald p", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: eff,
      footnotes: [
        `Note. Type III tests compare the full model against restricted models omitting each term.${fitMetrics.isPweight ? " Under pweight, refer to Wald Chi-Square." : ""}`
      ]
    });
  }

  // 6. Collinearity GVIF
  if (opts.collinearity) {
    const gvif = computeModelGvif(design, vceInfo);
    if (gvif.length > 0) {
      blocks.push({
        id: "tbl_gvif",
        type: "table",
        title: "Collinearity Diagnostics (GVIF)",
        columns: [
          { key: "term", label: "Term", align: "left", format: "text" },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "gvif", label: "GVIF", align: "right", format: "number", decimals: 3 },
          { key: "gvifAdj", label: "GVIF^(1/(2·df))", align: "right", format: "number", decimals: 3 },
          { key: "equivVif", label: "Equiv. VIF", align: "right", format: "number", decimals: 3 },
          { key: "tolerance", label: "Tolerance", align: "right", format: "number", decimals: 3 }
        ],
        rows: gvif,
        footnotes: ["Note. Generalized Variance Inflation Factor (Fox & Monette, 1992)."]
      });
    }
  }

  // 7. Parameter Correlation Matrix
  if (opts.paramCorrMatrix) {
    const names = [...design.colMeta.map((m) => m.colName), "Log(Sigma)"];
    blocks.push(buildParamCorrelationBlock(vceInfo.vce, names));
  }

  // 8. Marginal Effects (McDonald & Moffitt Decomposition — AME & MEM)
  for (const mMode of ["ame", "mem"]) {
    if (!opts[mMode]) continue;
    runtime?.reportProgress?.(`Computing McDonald-Moffitt ${mMode.toUpperCase()}...`);
    const me = computeMarginalEffects(fitFull, design, vceInfo, { mode: mMode, ciLevel: ciPct });
    if (me.rows.length > 0) {
      const mmNote = me.mmSummary
        ? ` Average McDonald-Moffitt decomposition: ${(me.mmSummary.aboveLimitShare * 100).toFixed(1)}% due to change among uncensored observations; ${(me.mmSummary.thresholdCrossingShare * 100).toFixed(1)}% due to change in Pr(Uncensored) (mean Pr = ${(me.mmSummary.avgUncensoredProb * 100).toFixed(1)}%).`
        : "";

      blocks.push({
        id: `tbl_${mMode}`,
        type: "table",
        title: mMode === "ame" ? "Average Marginal Effects (AME)" : "Marginal Effects at Means (MEM)",
        columns: [
          { key: "variable", label: "Predictor", align: "left", format: "text" },
          { key: "target", label: "Outcome Quantity", align: "left", format: "text" },
          { key: "estimate", label: "dy/dx (Δ)", align: "right", format: "number", decimals: 4 },
          { key: "se", label: "Delta SE", align: "right", format: "number", decimals: 4 },
          { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ciLow", label: `${ciPct}% CI Lower`, align: "right", format: "number", decimals: 4 },
          { key: "ciHigh", label: `${ciPct}% CI Upper`, align: "right", format: "number", decimals: 4 }
        ],
        rows: me.rows,
        footnotes: [`Note. Delta-Method standard errors computed using ${vceInfo.vceLabel}.${mmNote}`]
      });
    }
  }

  // 9. Tobit Conditional Moment LM Tests
  if (opts.tobConditionalMoment && !isTrunc) {
    runtime?.reportProgress?.("Running Conditional Moment LM tests (Normality & Homoskedasticity)...");
    const cm = computeTobitConditionalMomentTests(fitFull, design);
    blocks.push({
      id: "tbl_tob_cm",
      type: "table",
      title: "Tobit Specification Tests (Conditional Moment LM)",
      columns: [
        { key: "test", label: "Test", align: "left", format: "text" },
        { key: "stat", label: "LM Chi-Square", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
        { key: "h0", label: "Null Hypothesis", align: "left", format: "text" }
      ],
      rows: cm.tests,
      footnotes: ["Note. Outer-Product-of-Gradients (OPG) LM tests using generalized residuals of orders 1–4 (Chesher & Irish, 1987; Pagan & Vella, 1989)."]
    });
  }

  // 10. Tobit vs OLS Attenuation Bias Comparison
  if (opts.tobOlsBenchmark) {
    const olsRows = buildOlsComparisonRows(fitFull, design, vceInfo);
    blocks.push({
      id: "tbl_tob_ols",
      type: "table",
      title: `${isTrunc ? "Truncated MLE" : "Tobit MLE"} vs. OLS Benchmark Comparison`,
      columns: [
        { key: "parameter", label: "Parameter", align: "left", format: "text" },
        { key: "bTobit", label: "B (MLE)", align: "right", format: "number", decimals: 4 },
        { key: "seTobit", label: "SE (MLE)", align: "right", format: "number", decimals: 4 },
        { key: "bOls", label: "B (OLS)", align: "right", format: "number", decimals: 4 },
        { key: "seOls", label: "SE (OLS)", align: "right", format: "number", decimals: 4 },
        { key: "attenuationRatio", label: "Ratio (OLS/MLE)", align: "right", format: "number", decimals: 3 }
      ],
      rows: olsRows,
      footnotes: [`Note. OLS R² = ${fitFull.olsBenchmark.r2.toFixed(4)}. Ratios < 1 reflect attenuation bias from ignoring censoring/truncation.`]
    });
  }

  // 11. Prediction Accuracy, Casewise Outliers & SVG Plots
  let predRes = null;
  if (opts.tobPredAccuracy || opts.tobCasewise || opts.tobPlotObsPred || opts.tobPlotGenResid) {
    predRes = computeTobitPredictionsAndOutliers(fitFull, design, Number(opts.tobCasewiseThreshold) || 2.5);
  }

  if (opts.tobPredAccuracy && predRes) {
    const s = predRes.summary;
    blocks.push({
      id: "tbl_tob_acc",
      type: "table",
      title: "Prediction Accuracy Summary",
      columns: [
        { key: "metric", label: "Metric", align: "left", format: "text" },
        { key: "val", label: "Value", align: "right", format: "number", decimals: 4 }
      ],
      rows: [
        { metric: "RMSE — All Observations (vs. E[Y | X])", val: s.rmseAll },
        { metric: "MAE — All Observations (vs. E[Y | X])", val: s.maeAll },
        { metric: "Mean Prediction Bias (Y − E[Y | X])", val: s.meanBiasAll },
        { metric: "RMSE — Uncensored Only (vs. E[Y | Uncensored, X])", val: s.rmseUncensored },
        { metric: "MAE — Uncensored Only (vs. E[Y | Uncensored, X])", val: s.maeUncensored }
      ],
      footnotes: ["Note. Computed on the estimation sample using expected observed and conditional predictions."]
    });
  }

  if (opts.tobCasewise && predRes) {
    const thr = predRes.summary.threshold;
    blocks.push({
      id: "tbl_tob_casewise",
      type: "table",
      title: `Casewise Generalized Residual Outliers (|GResid| ≥ ${thr.toFixed(1)})`,
      columns: [
        { key: "caseNum", label: "Row #", align: "right", format: "integer" },
        { key: "statusLabel", label: "Status", align: "left", format: "text" },
        { key: "yObs", label: "Observed Y", align: "right", format: "number", decimals: 3 },
        { key: "eObserved", label: "E[Y | X]", align: "right", format: "number", decimals: 3 },
        { key: "gResid", label: "Gen. Residual", align: "right", format: "number", decimals: 3 }
      ],
      rows: predRes.outliers,
      footnotes: [
        predRes.outliers.length === 0
          ? `Note. No observations exceeded |Generalized Residual| ≥ ${thr.toFixed(1)}.`
          : `Note. Showing up to 50 largest cases sorted by |Generalized Residual|.`
      ]
    });
  }

  if (opts.tobPlotObsPred && predRes) {
    const svg = buildTobitObservedPredictedSvg(predRes.rows, fitFull, c.dependent);
    if (svg) {
      blocks.push({
        id: "plt_tob_obspred",
        type: "chart",
        title: "Observed vs. Expected Value E[Y | X]",
        renderType: "svg",
        svg,
        footnotes: ["Note. Diagonal dashed line represents exact equality; horizontal dashed line(s) mark censoring limit(s)."]
      });
    }
  }
  if (opts.tobPlotGenResid && predRes) {
    const svg = buildGeneralizedResidualsSvg(predRes.rows);
    if (svg) {
      blocks.push({
        id: "plt_tob_resid",
        type: "chart",
        title: "Generalized Residuals vs. Fitted Latent Index",
        renderType: "svg",
        svg,
        footnotes: ["Note. Horizontal dashed red lines mark ±2 reference bounds."]
      });
    }
  }
  if (opts.plotForest) {
    const svg = buildCoefficientForestSvg(paramRes.rows, `${modelTitle} Coefficients (${ciPct}% CI)`);
    if (svg) {
      blocks.push({
        id: "plt_forest",
        type: "chart",
        title: "Parameter Estimates Forest Plot",
        renderType: "svg",
        svg,
        footnotes: ["Note. Blue markers denote p < .05; dashed red line marks zero."]
      });
    }
  }

  return {
    title: modelTitle,
    subtitle: `${c.dependent} (${limitDesc}) | N = ${design.n} | ${vceInfo.vceLabel}`,
    meta: { nUsed: design.n, nExcluded: design.nExcluded + (design.nTruncatedOut || 0) },
    blocks
  };
}

/* ============================================================================
 * 7. MODULE CONTRACT EXPORT (SPEC.md v2.0 Section 7.2)
 * ============================================================================ */

export default {
  meta: {
    id: "probit-tobit",
    name: "Probit & Tobit Regression",
    category: "regression",
    engine: "js-worker",
    requiresData: true,
    version: "1.1.0",
    customPanel: true
  },

  slots: [],
  options: [],

  getDefaultCustomConfig() {
    return createDefaultCustomConfig();
  },

  renderCustomPanel(mountEl, ctx) {
    renderCustomPanelUI(mountEl, ctx);
  },

  onVariableRenamed(config, oldName, newName) {
    const c = ensureCustom(config);
    const swap = (v) => (v === oldName ? newName : v);
    c.dependent = swap(c.dependent);
    c.weight = swap(c.weight);
    c.cluster = swap(c.cluster);
    c.bioResponse = swap(c.bioResponse);
    c.bioTotal = swap(c.bioTotal);
    c.bioFactor = swap(c.bioFactor);
    c.factors = c.factors.map(swap);
    c.covariates = c.covariates.map(swap);
    c.bioCovariates = c.bioCovariates.map(swap);
    c.customTerms = c.customTerms.map((t) => t.map(swap));
    c._selectedAvail = c._selectedAvail.map(swap);
    if (c.contrastMap[oldName] !== undefined) {
      c.contrastMap[newName] = c.contrastMap[oldName];
      delete c.contrastMap[oldName];
    }
  },

  onDataMutated(config, variables) {
    const c = ensureCustom(config);
    const validNames = new Set(variables.map((v) => v.name));
    const keepIf = (v) => (v && validNames.has(v) ? v : null);

    c.dependent = keepIf(c.dependent);
    c.weight = keepIf(c.weight);
    c.cluster = keepIf(c.cluster);
    c.bioResponse = keepIf(c.bioResponse);
    c.bioTotal = keepIf(c.bioTotal);
    c.bioFactor = keepIf(c.bioFactor);

    c.factors = c.factors.filter((v) => validNames.has(v));
    c.covariates = c.covariates.filter((v) => validNames.has(v));
    c.bioCovariates = c.bioCovariates.filter((v) => validNames.has(v));
    c.customTerms = c.customTerms.filter((t) => t.every((v) => validNames.has(v)));
    c._selectedAvail = c._selectedAvail.filter((v) => validNames.has(v));

    for (const k of Object.keys(c.contrastMap)) {
      if (!validNames.has(k)) delete c.contrastMap[k];
    }
    if (!c.cluster && c.opts.vceType === "cluster") c.opts.vceType = "oim";
  },

  validate(dataContext, config) {
    return validateConfig(dataContext, config);
  },

  async run(dataContext, config, runtime) {
    const c = ensureCustom(config);
    if (c.analysisMode === "bioassay") {
      return runBioassayPipeline(dataContext, c, runtime);
    }
    if (c.analysisMode === "tobit") {
      return runTobitPipeline(dataContext, c, runtime);
    }
    return runBinaryPipeline(dataContext, c, runtime);
  }
};
