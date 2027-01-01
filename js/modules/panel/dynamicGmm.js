/**
 * js/modules/panel/dynamicGmm.js
 * SAT Module Controller: Dynamic Panel Data Regression (GMM)
 * Revision v1.1 — Surfaces block-PCA details, time-dummy ref note, W2 singularity
 *                 & non-positive Diff-in-Hansen warnings, moderated Turning Points.
 *
 * Engine: js-worker (100% Vanilla JS ES6+, zero WebR dependency)
 */

import {
  DYNAMIC_GMM_METHODS,
  DYNAMIC_TRANSFORMS,
  DYNAMIC_STEPS,
  DYNAMIC_H_MODES,
  DYNAMIC_VCE_MODES,
  REGRESSOR_ROLES,
  INSTRUMENT_EQUATIONS,
  CONTRAST_SCHEMES,
  buildDynamicPanelDataset,
  fitDynamicGmmCore
} from "./dynamicGmmCore.js";

import {
  computeArellanoBondTests,
  computeOveridAndMmsc,
  computeDiffInHansenTests,
  computeDynamicStability,
  computeLongRunMultipliers,
  computeDynamicMarginalEffects,
  computeBondBenchmark,
  computeGmmPesaranCd,
  computeGmmResidualNormality,
  computeDynamicPanelXtsum,
  computeGmmComparisonSuite
} from "./dynamicGmmDiagnostics.js";

import {
  buildBondPersistenceBoundSvg,
  buildSrLrForestPlotSvg,
  buildDynamicIrPathSvg,
  buildGmmResidVsFittedSvg,
  buildGmmQQAndHistSvg
} from "./dynamicGmmPlots.js";

// ============================================================================
// 1. MODULE-LEVEL TRANSIENT UI STATE (PRESERVED ACROSS rerender())
// ============================================================================

const uiState = {
  selectedVars: new Set(),
  listScrollTop: 0,
  showAdvancedXtdpd: false,
  showNonlinearBuilder: false,
  interVar1: "",
  interVar2: "",
  interRole: REGRESSOR_ROLES.EXOGENOUS,
  polyVar: "",
  polyDeg: 2,
  polyRole: REGRESSOR_ROLES.EXOGENOUS
};

// ============================================================================
// 2. UI HELPER UTILITIES (SCALE BADGES & SAFE HTML)
// ============================================================================

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getScaleBadgeMeta(v) {
  if (!v) return { text: "Scale", bg: "#dbeafe", color: "#1d4ed8", border: "#93c5fd" };
  if (v.measure === "ordinal") {
    return { text: "Ord", bg: "#ede9fe", color: "#6d28d9", border: "#c4b5fd" };
  }
  if (v.measure === "nominal" || v.dataType === "string") {
    const isMulti = Number.isFinite(v.uniqueCount) && v.uniqueCount > 2;
    return isMulti
      ? { text: "Mult", bg: "#fef3c7", color: "#b45309", border: "#fcd34d" }
      : { text: "Nom", bg: "#dcfce7", color: "#15803d", border: "#86efac" };
  }
  return { text: "Scale", bg: "#dbeafe", color: "#1d4ed8", border: "#93c5fd" };
}

function renderScaleBadge(v) {
  const b = getScaleBadgeMeta(v);
  return `<span style="display:inline-block;padding:1px 5px;border-radius:4px;font-size:10px;font-weight:600;background:${b.bg};color:${b.color};border:1px solid ${b.border};line-height:1.3;flex-shrink:0;">${b.text}</span>`;
}

function isCategoricalVar(v) {
  return Boolean(v && (v.dataType === "string" || v.measure === "nominal"));
}

function makeDefaultRegressorEntry(vMeta) {
  const isFac = isCategoricalVar(vMeta);
  return {
    name: vMeta.name,
    isFactor: isFac,
    role: REGRESSOR_ROLES.EXOGENOUS,
    lagMin: 0,
    lagMax: 0,
    gmmMinLag: 2,
    gmmMaxLag: "",
    lgmmMinLag: 1,
    lgmmMaxLag: 1,
    eq: INSTRUMENT_EQUATIONS.BOTH,
    contrastScheme: "indicator",
    refCategory: "last"
  };
}

function makeDefaultExcludedEntry(vMeta) {
  return {
    name: vMeta.name,
    type: "iv",
    gmmMinLag: 2,
    gmmMaxLag: "",
    lgmmMinLag: 1,
    lgmmMaxLag: 1,
    eq: INSTRUMENT_EQUATIONS.BOTH
  };
}

// ============================================================================
// 3. SPEC NORMALIZER & LABEL FORMATTERS
// ============================================================================

function parseOptionalInt(v, fallback = null) {
  if (v === "" || v === null || v === undefined) return fallback;
  const n = Number(v);
  return Number.isFinite(n) ? Math.floor(n) : fallback;
}

function buildEffectiveSpec(config) {
  const custom = config.custom || {};
  const opt = config.options || {};

  return {
    entityVar: custom.entityVar || null,
    timeVar: custom.timeVar || null,
    depVar: custom.depVar || null,
    depLags: parseOptionalInt(custom.depLags, 1),
    yGmmMinLag: parseOptionalInt(custom.yGmmMinLag, 2),
    yGmmMaxLag: parseOptionalInt(custom.yGmmMaxLag, null),
    yLgmmMinLag: parseOptionalInt(custom.yLgmmMinLag, 1),
    yLgmmMaxLag: parseOptionalInt(custom.yLgmmMaxLag, 1),
    yInstrumentEq: custom.yInstrumentEq || INSTRUMENT_EQUATIONS.BOTH,
    regressors: (custom.regressors || []).map((r) => ({
      ...r,
      lagMin: parseOptionalInt(r.lagMin, 0),
      lagMax: parseOptionalInt(r.lagMax, 0),
      gmmMinLag: parseOptionalInt(r.gmmMinLag, r.role === REGRESSOR_ROLES.PREDETERMINED ? 1 : 2),
      gmmMaxLag: parseOptionalInt(r.gmmMaxLag, null),
      lgmmMinLag: parseOptionalInt(r.lgmmMinLag, r.role === REGRESSOR_ROLES.PREDETERMINED ? 0 : 1),
      lgmmMaxLag: parseOptionalInt(r.lgmmMaxLag, r.role === REGRESSOR_ROLES.PREDETERMINED ? 0 : 1)
    })),
    excludedInstruments: (custom.excludedInstruments || []).map((e) => ({
      ...e,
      gmmMinLag: parseOptionalInt(e.gmmMinLag, 2),
      gmmMaxLag: parseOptionalInt(e.gmmMaxLag, null),
      lgmmMinLag: parseOptionalInt(e.lgmmMinLag, 1),
      lgmmMaxLag: parseOptionalInt(e.lgmmMaxLag, 1)
    })),
    interactions: (custom.interactions || []).map((it) => ({
      ...it,
      gmmMinLag: parseOptionalInt(it.gmmMinLag, it.role === REGRESSOR_ROLES.PREDETERMINED ? 1 : 2),
      gmmMaxLag: parseOptionalInt(it.gmmMaxLag, null),
      lgmmMinLag: parseOptionalInt(it.lgmmMinLag, it.role === REGRESSOR_ROLES.PREDETERMINED ? 0 : 1),
      lgmmMaxLag: parseOptionalInt(it.lgmmMaxLag, it.role === REGRESSOR_ROLES.PREDETERMINED ? 0 : 1)
    })),
    polynomials: (custom.polynomials || []).map((p) => ({
      ...p,
      degree: parseOptionalInt(p.degree, 2),
      gmmMinLag: parseOptionalInt(p.gmmMinLag, p.role === REGRESSOR_ROLES.PREDETERMINED ? 1 : 2),
      gmmMaxLag: parseOptionalInt(p.gmmMaxLag, null),
      lgmmMinLag: parseOptionalInt(p.lgmmMinLag, p.role === REGRESSOR_ROLES.PREDETERMINED ? 0 : 1),
      lgmmMaxLag: parseOptionalInt(p.lgmmMaxLag, p.role === REGRESSOR_ROLES.PREDETERMINED ? 0 : 1)
    })),

    method: opt.method || DYNAMIC_GMM_METHODS.SYSTEM,
    transform: opt.transform || DYNAMIC_TRANSFORMS.FD,
    step: opt.step || DYNAMIC_STEPS.TWOSTEP,
    vce: opt.vce || DYNAMIC_VCE_MODES.ROBUST,
    hMode: opt.hMode || DYNAMIC_H_MODES.AUTO,
    includeTimeDummies: Boolean(opt.includeTimeDummies),
    includeConstant: opt.includeConstant !== false,
    collapse: Boolean(opt.collapse),
    usePca: Boolean(opt.usePca),
    pcaOptions: {
      mode: opt.pcaMode || "kaiser",
      variancePct: Number(opt.pcaVariancePct) || 90,
      components: parseOptionalInt(opt.pcaComponents, 5)
    },
    small: Boolean(opt.small),
    ciLevel: Number(opt.ciLevel) || 95,
    maxIter: parseOptionalInt(opt.maxIter, 50),
    ivEqDefault: opt.ivEqDefault || INSTRUMENT_EQUATIONS.BOTH
  };
}

function formatMethodName(method) {
  switch (method) {
    case DYNAMIC_GMM_METHODS.SYSTEM:
      return "System GMM (Arellano-Bover / Blundell-Bond)";
    case DYNAMIC_GMM_METHODS.DIFFERENCE:
      return "Difference GMM (Arellano-Bond)";
    case DYNAMIC_GMM_METHODS.AH_LEVEL:
      return "Anderson-Hsiao IV (Level Instruments)";
    case DYNAMIC_GMM_METHODS.AH_DIFF:
      return "Anderson-Hsiao IV (Differenced Instruments)";
    default:
      return method;
  }
}

function formatStepName(step) {
  if (step === DYNAMIC_STEPS.ONESTEP) return "One-Step";
  if (step === DYNAMIC_STEPS.ITERATED) return "Iterated (IGMM)";
  return "Two-Step";
}

function formatVceName(step, vce, small) {
  let base;
  if (vce === DYNAMIC_VCE_MODES.CONVENTIONAL) {
    base = step === DYNAMIC_STEPS.ONESTEP ? "Conventional (Homoskedastic)" : "Uncorrected Asymptotic GMM";
  } else if (step === DYNAMIC_STEPS.ONESTEP) {
    base = "Cluster-Robust (Arellano, 1987)";
  } else if (step === DYNAMIC_STEPS.ITERATED) {
    base = "Iterated Windmeijer Robust (Hansen & Lee, 2021)";
  } else {
    base = "Windmeijer (2005) WC-Robust";
  }
  return small ? `${base}, Small-Sample Adjusted` : base;
}

function formatHName(hUsed) {
  if (hUsed === DYNAMIC_H_MODES.H3) return "H(3) — xtabond2 System FD";
  if (hUsed === DYNAMIC_H_MODES.H2) return "H(2) — Block-Diagonal (xtdpd / xtdpdsys / plm)";
  return "H(1) — Identity";
}

function fmtNumStr(v, dec = 3) {
  return Number.isFinite(v) ? v.toFixed(dec) : "—";
}

function fmtPStar(p) {
  if (!Number.isFinite(p)) return "";
  if (p < 0.001) return "***";
  if (p < 0.01) return "**";
  if (p < 0.05) return "*";
  return "";
}

function buildInstrumentSpecFootnote(fitResult, spec) {
  const { instSys } = fitResult.internals;
  const gmmDiffGroups = [];
  const gmmLevelGroups = [];
  const ivGroups = [];

  for (const g of instSys.groups) {
    const clean = g.id
      .replace(/^gmm_diff_ext_/, "ext:")
      .replace(/^gmm_level_ext_/, "ext:")
      .replace(/^gmm_diff_/, "")
      .replace(/^gmm_level_/, "");
    if (g.category === "gmm_diff") gmmDiffGroups.push(`${clean} (${g.colIndices.length})`);
    else if (g.category === "gmm_level") gmmLevelGroups.push(`${clean} (${g.colIndices.length})`);
    else ivGroups.push(`${g.id} (${g.colIndices.length})`);
  }

  const parts = [];
  parts.push(
    `Specification: ${formatMethodName(fitResult.spec.method)}, ${
      fitResult.spec.transform === DYNAMIC_TRANSFORMS.FOD
        ? "Forward Orthogonal Deviations (FOD)"
        : "First Differences (FD)"
    }, ${formatStepName(fitResult.spec.step)}, ${formatVceName(
      fitResult.spec.step,
      fitResult.spec.vce,
      fitResult.spec.small
    )}, Initial Weighting ${formatHName(fitResult.spec.hModeUsed)}.`
  );

  const instParts = [];
  if (gmmDiffGroups.length > 0) instParts.push(`GMM-diff: ${gmmDiffGroups.join(", ")}`);
  if (gmmLevelGroups.length > 0) instParts.push(`GMM-level: ${gmmLevelGroups.join(", ")}`);
  if (ivGroups.length > 0) instParts.push(`IV-style: ${ivGroups.join(", ")}`);

  const redParts = [];
  if (spec.collapse) redParts.push("Collapsed");
  if (instSys.pcaInfo && instSys.pcaInfo.pcaApplied) {
    const pInfo = instSys.pcaInfo;
    const blkDetail =
      pInfo.pcaLevelRetained > 0
        ? `diff:${pInfo.pcaDiffRetained}, level:${pInfo.pcaLevelRetained}`
        : `diff:${pInfo.pcaDiffRetained}`;
    redParts.push(
      `Block-PCA (${pInfo.pcaOriginalGmmCols} -> ${pInfo.pcaRetainedCols} [${blkDetail}], ${(
        pInfo.pcaVarianceExplained * 100
      ).toFixed(1)}% var)`
    );
  }
  const redTag = redParts.length > 0 ? ` [${redParts.join("; ")}]` : "";
  parts.push(
    `Instruments (Rank = ${fitResult.summary.nInstrumentsRank}, Columns = ${fitResult.summary.nInstrumentsFinal}${redTag}): ${instParts.join(" | ")}.`
  );
  return parts.join(" ");
}

// ============================================================================
// 4. SAT MODULE EXPORT
// ============================================================================

export default {
  meta: {
    id: "dynamic-gmm",
    name: "Dynamic Panel GMM",
    category: "panel",
    engine: "js-worker",
    requiresData: true,
    version: "1.1.0",
    customPanel: true
  },

  slots: [],

  options: [
    {
      group: "Model Specification",
      collapsed: false,
      items: [
        {
          id: "method",
          type: "select",
          label: "Estimator",
          default: DYNAMIC_GMM_METHODS.SYSTEM,
          choices: [
            { value: DYNAMIC_GMM_METHODS.SYSTEM, label: "System GMM (Blundell-Bond)" },
            { value: DYNAMIC_GMM_METHODS.DIFFERENCE, label: "Difference GMM (Arellano-Bond)" },
            { value: DYNAMIC_GMM_METHODS.AH_LEVEL, label: "Anderson-Hsiao IV (Level)" },
            { value: DYNAMIC_GMM_METHODS.AH_DIFF, label: "Anderson-Hsiao IV (Difference)" }
          ]
        },
        {
          id: "transform",
          type: "select",
          label: "Transformation",
          default: DYNAMIC_TRANSFORMS.FD,
          choices: [
            { value: DYNAMIC_TRANSFORMS.FD, label: "First Differences (FD)" },
            { value: DYNAMIC_TRANSFORMS.FOD, label: "Forward Orthogonal Deviations (FOD)" }
          ]
        },
        {
          id: "step",
          type: "select",
          label: "Estimation Step",
          default: DYNAMIC_STEPS.TWOSTEP,
          choices: [
            { value: DYNAMIC_STEPS.TWOSTEP, label: "Two-Step GMM" },
            { value: DYNAMIC_STEPS.ONESTEP, label: "One-Step GMM" },
            { value: DYNAMIC_STEPS.ITERATED, label: "Iterated GMM (IGMM)" }
          ]
        },
        {
          id: "vce",
          type: "select",
          label: "Standard Errors (VCE)",
          default: DYNAMIC_VCE_MODES.ROBUST,
          choices: [
            { value: DYNAMIC_VCE_MODES.ROBUST, label: "Robust (Windmeijer / Arellano)" },
            { value: DYNAMIC_VCE_MODES.CONVENTIONAL, label: "Conventional / Uncorrected" }
          ]
        },
        {
          id: "includeTimeDummies",
          type: "checkbox",
          label: "Include time dummies (Two-Ways)",
          default: false
        },
        {
          id: "includeConstant",
          type: "checkbox",
          label: "Include constant (_cons, System GMM)",
          default: true
        },
        {
          id: "small",
          type: "checkbox",
          label: "Small-sample adjustment (t / F, xtabond2 small)",
          default: false
        },
        {
          id: "ciLevel",
          type: "number",
          label: "Confidence Interval (%)",
          default: 95,
          min: 50,
          max: 99.9
        }
      ]
    },
    {
      group: "Instruments & Weighting (xtabond2 / xtdpd)",
      collapsed: true,
      items: [
        {
          id: "collapse",
          type: "checkbox",
          label: "Collapse GMM instrument matrix",
          default: false
        },
        {
          id: "hMode",
          type: "select",
          label: "Initial Weighting Matrix (H)",
          default: DYNAMIC_H_MODES.AUTO,
          choices: [
            { value: DYNAMIC_H_MODES.AUTO, label: "Auto (xtabond2: h(3) Sys-FD / h(2) Diff-FD / h(1) FOD)" },
            { value: DYNAMIC_H_MODES.H2, label: "H(2) Block-Diagonal (STATA xtdpd / xtdpdsys / plm)" },
            { value: DYNAMIC_H_MODES.H3, label: "H(3) System FD Cov-Aware (xtabond2)" },
            { value: DYNAMIC_H_MODES.H1, label: "H(1) Identity Matrix" }
          ]
        },
        {
          id: "ivEqDefault",
          type: "select",
          label: "Default Equation for Exogenous IV",
          default: INSTRUMENT_EQUATIONS.BOTH,
          choices: [
            { value: INSTRUMENT_EQUATIONS.BOTH, label: "Both Equations (Stacked, xtabond2)" },
            { value: INSTRUMENT_EQUATIONS.SPLIT, label: "Separate Diff & Level (xtdpd div/liv)" },
            { value: INSTRUMENT_EQUATIONS.LEVEL, label: "Level Equation Only (liv)" },
            { value: INSTRUMENT_EQUATIONS.DIFF, label: "Difference Equation Only (div)" }
          ]
        },
        {
          id: "usePca",
          type: "checkbox",
          label: "PCA reduction on GMM instruments (block zero-preserving)",
          default: false
        },
        {
          id: "pcaMode",
          type: "select",
          label: "PCA Selection Rule",
          default: "kaiser",
          dependsOn: "usePca",
          choices: [
            { value: "kaiser", label: "Kaiser Criterion (Eigenvalue >= 1)" },
            { value: "variance", label: "Target Variance Explained (%)" },
            { value: "count", label: "Fixed Number of Components" }
          ]
        },
        {
          id: "pcaVariancePct",
          type: "number",
          label: "PCA Variance Threshold (%)",
          default: 90,
          min: 50,
          max: 99.9,
          dependsOn: "usePca"
        },
        {
          id: "pcaComponents",
          type: "number",
          label: "PCA Component Count",
          default: 5,
          min: 1,
          max: 100,
          dependsOn: "usePca"
        },
        {
          id: "maxIter",
          type: "number",
          label: "Max Iterations (Iterated GMM)",
          default: 50,
          min: 5,
          max: 200
        }
      ]
    },
    {
      group: "Specification & Diagnostic Tests",
      collapsed: true,
      items: [
        {
          id: "showCoreDiagnostics",
          type: "checkbox",
          label: "Core GMM diagnostics (AR(1), AR(2), Sargan, Hansen J, MMSC)",
          default: true
        },
        {
          id: "arMaxOrder",
          type: "select",
          label: "Arellano-Bond Max AR Order",
          default: "2",
          dependsOn: "showCoreDiagnostics",
          choices: [
            { value: "2", label: "AR(1) – AR(2) (Standard)" },
            { value: "3", label: "AR(1) – AR(3)" },
            { value: "4", label: "AR(1) – AR(4)" }
          ]
        },
        {
          id: "showDiffInHansen",
          type: "checkbox",
          label: "Difference-in-Hansen (C-statistic) exogeneity tests",
          default: false
        },
        {
          id: "showStability",
          type: "checkbox",
          label: "Dynamic stability check (companion eigenvalues)",
          default: false
        },
        {
          id: "showBondBenchmark",
          type: "checkbox",
          label: "Bond (2002) benchmark (Pooled OLS vs. GMM vs. Within FE)",
          default: false
        },
        {
          id: "showPesaranCd",
          type: "checkbox",
          label: "Pesaran CD test on GMM level residuals",
          default: false
        },
        {
          id: "showNormality",
          type: "checkbox",
          label: "Residual normality (Jarque-Bera) on GMM level residuals",
          default: false
        },
        {
          id: "showXtsum",
          type: "checkbox",
          label: "Panel variation summary (xtsum: Overall / Between / Within)",
          default: false
        }
      ]
    },
    {
      group: "Post-Estimation & Multi-Model Comparison",
      collapsed: true,
      items: [
        {
          id: "showLongRun",
          type: "checkbox",
          label: "Long-run multipliers, speed of adjustment & half-life (Delta Method)",
          default: false
        },
        {
          id: "showMarginalEffects",
          type: "checkbox",
          label: "Dynamic marginal effects (Horizon-h, Conditional & Elasticities)",
          default: false
        },
        {
          id: "meHorizon",
          type: "number",
          label: "Dynamic Horizon (h periods)",
          default: 8,
          min: 2,
          max: 16,
          dependsOn: "showMarginalEffects"
        },
        {
          id: "showComparisonSuite",
          type: "checkbox",
          label: "Multi-model GMM comparison table",
          default: false
        },
        {
          id: "comparisonMode",
          type: "select",
          label: "Comparison Layout",
          default: "steps",
          dependsOn: "showComparisonSuite",
          choices: [
            { value: "steps", label: "Diff/Sys × One-Step/Two-Step (4 Models)" },
            { value: "transforms", label: "Diff/Sys × FD/FOD (4 Models)" }
          ]
        }
      ]
    },
    {
      group: "Diagnostic Plots (SVG)",
      collapsed: true,
      items: [
        {
          id: "plotBondBound",
          type: "checkbox",
          label: "Bond (2002) persistence bound plot",
          default: false
        },
        {
          id: "plotSrLrForest",
          type: "checkbox",
          label: "Short-run vs. long-run multiplier forest plot",
          default: false
        },
        {
          id: "plotDynamicIr",
          type: "checkbox",
          label: "Dynamic cumulative marginal effect path (IRF)",
          default: false
        },
        {
          id: "plotResidFitted",
          type: "checkbox",
          label: "GMM residuals vs. fitted values",
          default: false
        },
        {
          id: "plotQQHist",
          type: "checkbox",
          label: "Normal Q-Q & standardized residual histogram",
          default: false
        }
      ]
    }
  ],

  // ==========================================================================
  // CUSTOM PANEL LIFECYCLE HOOKS
  // ==========================================================================

  getDefaultCustomConfig(variables) {
    const vars = variables || [];
    const timeKws = ["year", "time", "period", "tahun", "periode", "quarter", "month", "date", "t"];
    const idKws = [
      "id",
      "firm",
      "entity",
      "country",
      "region",
      "bank",
      "company",
      "code",
      "province",
      "provinsi",
      "perusahaan",
      "emiten",
      "cross",
      "panel",
      "unit"
    ];

    let entityVar = null;
    let timeVar = null;

    for (const v of vars) {
      const low = v.name.toLowerCase();
      if (!entityVar && idKws.some((kw) => low === kw || low.includes(kw))) {
        entityVar = v.name;
      }
      if (!timeVar && v.name !== entityVar && timeKws.some((kw) => low === kw || low.includes(kw))) {
        timeVar = v.name;
      }
    }

    uiState.selectedVars.clear();
    uiState.listScrollTop = 0;

    return {
      entityVar,
      timeVar,
      depVar: null,
      depLags: 1,
      yGmmMinLag: 2,
      yGmmMaxLag: "",
      yLgmmMinLag: 1,
      yLgmmMaxLag: 1,
      yInstrumentEq: INSTRUMENT_EQUATIONS.BOTH,
      regressors: [],
      excludedInstruments: [],
      interactions: [],
      polynomials: []
    };
  },

  onVariableRenamed(config, oldName, newName) {
    const c = config.custom;
    if (!c) return;
    if (c.entityVar === oldName) c.entityVar = newName;
    if (c.timeVar === oldName) c.timeVar = newName;
    if (c.depVar === oldName) c.depVar = newName;
    for (const r of c.regressors || []) {
      if (r.name === oldName) r.name = newName;
    }
    for (const e of c.excludedInstruments || []) {
      if (e.name === oldName) e.name = newName;
    }
    for (const it of c.interactions || []) {
      if (it.var1 === oldName) it.var1 = newName;
      if (it.var2 === oldName) it.var2 = newName;
    }
    for (const p of c.polynomials || []) {
      if (p.varName === oldName) p.varName = newName;
    }
    if (uiState.selectedVars.has(oldName)) {
      uiState.selectedVars.delete(oldName);
      uiState.selectedVars.add(newName);
    }
  },

  onDataMutated(config, variables) {
    const c = config.custom;
    if (!c) return;
    const varMap = new Map((variables || []).map((v) => [v.name, v]));

    if (c.entityVar && !varMap.has(c.entityVar)) c.entityVar = null;
    if (c.timeVar && !varMap.has(c.timeVar)) c.timeVar = null;
    if (c.depVar && (!varMap.has(c.depVar) || varMap.get(c.depVar).dataType !== "number")) {
      c.depVar = null;
    }

    c.regressors = (c.regressors || [])
      .filter((r) => varMap.has(r.name))
      .map((r) => ({ ...r, isFactor: isCategoricalVar(varMap.get(r.name)) }));

    c.excludedInstruments = (c.excludedInstruments || []).filter(
      (e) => varMap.has(e.name) && varMap.get(e.name).dataType === "number"
    );

    c.interactions = (c.interactions || []).filter(
      (it) => varMap.has(it.var1) && varMap.has(it.var2)
    );
    c.polynomials = (c.polynomials || []).filter(
      (p) => varMap.has(p.varName) && varMap.get(p.varName).dataType === "number"
    );

    for (const name of Array.from(uiState.selectedVars)) {
      if (!varMap.has(name)) uiState.selectedVars.delete(name);
    }
  },

  // ==========================================================================
  // CUSTOM PANEL RENDERER
  // ==========================================================================

  renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast }) {
    if (!config.custom) {
      config.custom = this.getDefaultCustomConfig(variables);
    }
    const c = config.custom;
    const vars = variables || [];
    const varMap = new Map(vars.map((v) => [v.name, v]));

    const usedSet = new Set();
    if (c.entityVar) usedSet.add(c.entityVar);
    if (c.timeVar) usedSet.add(c.timeVar);
    if (c.depVar) usedSet.add(c.depVar);
    (c.regressors || []).forEach((r) => usedSet.add(r.name));
    (c.excludedInstruments || []).forEach((e) => usedSet.add(e.name));

    const availVars = vars.filter((v) => !usedSet.has(v.name));
    for (const sel of Array.from(uiState.selectedVars)) {
      if (usedSet.has(sel) || !varMap.has(sel)) uiState.selectedVars.delete(sel);
    }
    const selList = Array.from(uiState.selectedVars);
    const selCount = selList.length;

    const singleSlotHtml = (slotId, title, varName, reqLabel) => {
      const vObj = varName ? varMap.get(varName) : null;
      const canAdd = selCount === 1;
      return `
        <div style="border:1px solid #cbd5e1;border-radius:6px;padding:7px 8px;background:#ffffff;margin-bottom:7px;">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;">
            <span style="font-size:11.5px;font-weight:600;color:#1e293b;">${escHtml(title)}${
              reqLabel ? ` <span style="color:#dc2626;">*</span>` : ""
            }</span>
            <button type="button" class="dgmm-add-single" data-slot="${slotId}" ${
              canAdd ? "" : "disabled"
            } style="padding:2px 8px;font-size:11px;border-radius:4px;border:1px solid ${
              canAdd ? "#2563eb" : "#cbd5e1"
            };background:${canAdd ? "#eff6ff" : "#f8fafc"};color:${
              canAdd ? "#1d4ed8" : "#94a3b8"
            };cursor:${canAdd ? "pointer" : "not-allowed"};font-weight:600;">+ Add</button>
          </div>
          ${
            vObj
              ? `<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;padding:4px 7px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;">
                  <div style="display:flex;align-items:center;gap:6px;min-width:0;overflow:hidden;">
                    ${renderScaleBadge(vObj)}
                    <span style="font-size:11.5px;color:#0f172a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${escHtml(vObj.name)}">${escHtml(vObj.name)}</span>
                  </div>
                  <button type="button" class="dgmm-rm-single" data-slot="${slotId}" title="Remove" style="border:none;background:transparent;color:#dc2626;cursor:pointer;font-size:13px;font-weight:700;padding:0 3px;">×</button>
                </div>`
              : `<div style="font-size:11px;color:#94a3b8;font-style:italic;padding:2px 2px;">Select 1 variable above and click + Add</div>`
          }
        </div>`;
    };

    const yLagBoxHtml = c.depVar
      ? `
        <div style="background:#f8fafc;border:1px dashed #93c5fd;border-radius:6px;padding:7px 8px;margin-bottom:8px;">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
            <span style="font-size:11px;font-weight:700;color:#1d4ed8;">Dependent Lag &amp; Y GMM Instruments</span>
            <label style="display:flex;align-items:center;gap:4px;font-size:10.5px;color:#334155;cursor:pointer;">
              <input type="checkbox" id="dgmm-toggle-xtdpd" ${uiState.showAdvancedXtdpd ? "checked" : ""}/>
              xtdpd Per-Eq
            </label>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;">
            <div>
              <label style="display:block;font-size:10px;color:#475569;margin-bottom:2px;">Y Lags (p)</label>
              <input type="number" id="dgmm-y-plags" min="1" max="3" value="${escHtml(c.depLags ?? 1)}" style="width:100%;padding:3px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;"/>
            </div>
            <div>
              <label style="display:block;font-size:10px;color:#475569;margin-bottom:2px;">Diff Min Lag</label>
              <input type="number" id="dgmm-y-gmin" min="1" max="20" value="${escHtml(c.yGmmMinLag ?? 2)}" style="width:100%;padding:3px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;"/>
            </div>
            <div>
              <label style="display:block;font-size:10px;color:#475569;margin-bottom:2px;">Diff Max (∞=blank)</label>
              <input type="number" id="dgmm-y-gmax" min="1" max="30" placeholder="All" value="${escHtml(c.yGmmMaxLag ?? "")}" style="width:100%;padding:3px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;"/>
            </div>
          </div>
          ${
            uiState.showAdvancedXtdpd
              ? `<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;margin-top:6px;padding-top:6px;border-top:1px solid #e2e8f0;">
                  <div>
                    <label style="display:block;font-size:10px;color:#475569;margin-bottom:2px;">Y Equation</label>
                    <select id="dgmm-y-eq" style="width:100%;padding:3px 4px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                      <option value="both" ${c.yInstrumentEq === "both" ? "selected" : ""}>Both</option>
                      <option value="diff" ${c.yInstrumentEq === "diff" ? "selected" : ""}>Diff Only</option>
                      <option value="level" ${c.yInstrumentEq === "level" ? "selected" : ""}>Level Only</option>
                    </select>
                  </div>
                  <div>
                    <label style="display:block;font-size:10px;color:#475569;margin-bottom:2px;">Lvl Min Lag</label>
                    <input type="number" id="dgmm-y-lgmin" min="0" max="10" value="${escHtml(c.yLgmmMinLag ?? 1)}" style="width:100%;padding:3px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;"/>
                  </div>
                  <div>
                    <label style="display:block;font-size:10px;color:#475569;margin-bottom:2px;">Lvl Max Lag</label>
                    <input type="number" id="dgmm-y-lgmax" min="0" max="10" value="${escHtml(c.yLgmmMaxLag ?? 1)}" style="width:100%;padding:3px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;"/>
                  </div>
                </div>`
              : ""
          }
        </div>`
      : "";

    const regRowsHtml =
      (c.regressors || []).length === 0
        ? `<div style="font-size:11px;color:#94a3b8;font-style:italic;padding:3px 2px;">Select regressor(s) above and click + Add (optional for pure AR(p))</div>`
        : (c.regressors || [])
            .map((r, idx) => {
              const vObj = varMap.get(r.name);
              const isExog = r.role === REGRESSOR_ROLES.EXOGENOUS;
              const isFac = Boolean(r.isFactor);
              return `
              <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:5px;padding:6px 7px;margin-bottom:5px;">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:5px;margin-bottom:5px;">
                  <div style="display:flex;align-items:center;gap:5px;min-width:0;overflow:hidden;">
                    ${renderScaleBadge(vObj)}
                    <span style="font-size:11.5px;font-weight:600;color:#0f172a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${escHtml(r.name)}">${escHtml(r.name)}</span>
                  </div>
                  <button type="button" class="dgmm-rm-reg" data-idx="${idx}" title="Remove" style="border:none;background:transparent;color:#dc2626;cursor:pointer;font-size:13px;font-weight:700;padding:0 3px;">×</button>
                </div>
                <div style="display:grid;grid-template-columns:${isFac ? "1fr 1fr" : "1.35fr 0.75fr 0.65fr 0.65fr"};gap:4px;align-items:end;">
                  <div>
                    <label style="display:block;font-size:9.5px;color:#64748b;">Role</label>
                    <select class="dgmm-reg-role" data-idx="${idx}" style="width:100%;padding:2px 4px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                      <option value="exogenous" ${r.role === "exogenous" ? "selected" : ""}>Exogenous (IV)</option>
                      <option value="predetermined" ${r.role === "predetermined" ? "selected" : ""}>Predetermined</option>
                      <option value="endogenous" ${r.role === "endogenous" ? "selected" : ""}>Endogenous</option>
                    </select>
                  </div>
                  ${
                    isFac
                      ? `<div>
                          <label style="display:block;font-size:9.5px;color:#64748b;">SPSS Contrast</label>
                          <select class="dgmm-reg-contrast" data-idx="${idx}" style="width:100%;padding:2px 4px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                            ${CONTRAST_SCHEMES.map(
                              (sc) =>
                                `<option value="${sc}" ${r.contrastScheme === sc ? "selected" : ""}>${sc[0].toUpperCase() + sc.slice(1)}</option>`
                            ).join("")}
                          </select>
                        </div>`
                      : `<div>
                          <label style="display:block;font-size:9.5px;color:#64748b;">X Lags</label>
                          <select class="dgmm-reg-xlag" data-idx="${idx}" style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                            <option value="0" ${Number(r.lagMax || 0) === 0 ? "selected" : ""}>L0</option>
                            <option value="1" ${Number(r.lagMax || 0) === 1 ? "selected" : ""}>L0–1</option>
                            <option value="2" ${Number(r.lagMax || 0) === 2 ? "selected" : ""}>L0–2</option>
                          </select>
                        </div>
                        <div>
                          <label style="display:block;font-size:9.5px;color:#64748b;">Min L</label>
                          <input type="number" class="dgmm-reg-gmin" data-idx="${idx}" min="1" max="20" value="${escHtml(r.gmmMinLag ?? 2)}" ${isExog ? "disabled" : ""} style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;${isExog ? "opacity:0.45;" : ""}"/>
                        </div>
                        <div>
                          <label style="display:block;font-size:9.5px;color:#64748b;">Max L</label>
                          <input type="number" class="dgmm-reg-gmax" data-idx="${idx}" min="1" max="30" placeholder="All" value="${escHtml(r.gmmMaxLag ?? "")}" ${isExog ? "disabled" : ""} style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;${isExog ? "opacity:0.45;" : ""}"/>
                        </div>`
                  }
                </div>
                ${
                  uiState.showAdvancedXtdpd
                    ? `<div style="display:grid;grid-template-columns:1.2fr 0.9fr 0.9fr;gap:4px;margin-top:5px;padding-top:4px;border-top:1px dashed #cbd5e1;">
                        <div>
                          <label style="display:block;font-size:9.5px;color:#64748b;">Equation (xtdpd)</label>
                          <select class="dgmm-reg-eq" data-idx="${idx}" style="width:100%;padding:2px 3px;font-size:10px;border:1px solid #cbd5e1;border-radius:4px;">
                            <option value="both" ${r.eq === "both" ? "selected" : ""}>Both</option>
                            <option value="diff" ${r.eq === "diff" ? "selected" : ""}>Diff Only</option>
                            <option value="level" ${r.eq === "level" ? "selected" : ""}>Level Only</option>
                            ${isExog ? `<option value="split" ${r.eq === "split" ? "selected" : ""}>Split (div+liv)</option>` : ""}
                          </select>
                        </div>
                        <div>
                          <label style="display:block;font-size:9.5px;color:#64748b;">Lvl Min</label>
                          <input type="number" class="dgmm-reg-lgmin" data-idx="${idx}" min="0" max="10" value="${escHtml(r.lgmmMinLag ?? 1)}" ${isExog ? "disabled" : ""} style="width:100%;padding:2px 3px;font-size:10px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;${isExog ? "opacity:0.45;" : ""}"/>
                        </div>
                        <div>
                          <label style="display:block;font-size:9.5px;color:#64748b;">Lvl Max</label>
                          <input type="number" class="dgmm-reg-lgmax" data-idx="${idx}" min="0" max="10" value="${escHtml(r.lgmmMaxLag ?? 1)}" ${isExog ? "disabled" : ""} style="width:100%;padding:2px 3px;font-size:10px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;${isExog ? "opacity:0.45;" : ""}"/>
                        </div>
                      </div>`
                    : ""
                }
              </div>`;
            })
            .join("");

    const exclRowsHtml =
      (c.excludedInstruments || []).length === 0
        ? `<div style="font-size:11px;color:#94a3b8;font-style:italic;padding:2px;">None (optional external instruments)</div>`
        : (c.excludedInstruments || [])
            .map((ex, idx) => {
              const vObj = varMap.get(ex.name);
              const isIv = ex.type !== "gmm";
              return `
              <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:5px;padding:5px 7px;margin-bottom:4px;">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:5px;margin-bottom:4px;">
                  <div style="display:flex;align-items:center;gap:5px;min-width:0;overflow:hidden;">
                    ${renderScaleBadge(vObj)}
                    <span style="font-size:11px;font-weight:600;color:#0f172a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escHtml(ex.name)}</span>
                  </div>
                  <button type="button" class="dgmm-rm-excl" data-idx="${idx}" style="border:none;background:transparent;color:#dc2626;cursor:pointer;font-size:13px;font-weight:700;padding:0 3px;">×</button>
                </div>
                <div style="display:grid;grid-template-columns:1.2fr 0.7fr 0.7fr;gap:4px;">
                  <select class="dgmm-excl-type" data-idx="${idx}" style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                    <option value="iv" ${isIv ? "selected" : ""}>IV-Style</option>
                    <option value="gmm" ${!isIv ? "selected" : ""}>GMM-Style</option>
                  </select>
                  <input type="number" class="dgmm-excl-gmin" data-idx="${idx}" min="1" max="20" value="${escHtml(ex.gmmMinLag ?? 2)}" ${isIv ? "disabled" : ""} title="Min Lag" style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;${isIv ? "opacity:0.45;" : ""}"/>
                  <input type="number" class="dgmm-excl-gmax" data-idx="${idx}" min="1" max="30" placeholder="All" value="${escHtml(ex.gmmMaxLag ?? "")}" ${isIv ? "disabled" : ""} title="Max Lag" style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;box-sizing:border-box;${isIv ? "opacity:0.45;" : ""}"/>
                </div>
              </div>`;
            })
            .join("");

    const regNames = (c.regressors || []).map((r) => r.name);
    const contRegNames = (c.regressors || []).filter((r) => !r.isFactor).map((r) => r.name);
    const totalNonlinear = (c.interactions || []).length + (c.polynomials || []).length;

    const nonlinearHtml = `
      <div style="border:1px solid #cbd5e1;border-radius:6px;padding:7px 8px;background:#ffffff;margin-bottom:7px;">
        <div style="display:flex;align-items:center;justify-content:space-between;cursor:pointer;" id="dgmm-toggle-nl">
          <span style="font-size:11.5px;font-weight:600;color:#1e293b;">Interactions &amp; Polynomials (${totalNonlinear})</span>
          <span style="font-size:11px;color:#64748b;">${uiState.showNonlinearBuilder ? "▾" : "▸"}</span>
        </div>
        ${
          uiState.showNonlinearBuilder
            ? `<div style="margin-top:7px;padding-top:7px;border-top:1px solid #e2e8f0;">
                ${
                  regNames.length < 1
                    ? `<div style="font-size:10.5px;color:#94a3b8;font-style:italic;">Add regressors first to build interaction or quadratic terms.</div>`
                    : `
                      <div style="font-size:10.5px;font-weight:600;color:#334155;margin-bottom:4px;">Add Interaction (X1 × X2)</div>
                      <div style="display:grid;grid-template-columns:1fr 1fr auto;gap:4px;margin-bottom:8px;">
                        <select id="dgmm-nl-v1" style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                          ${regNames.map((n) => `<option value="${escHtml(n)}" ${uiState.interVar1 === n ? "selected" : ""}>${escHtml(n)}</option>`).join("")}
                        </select>
                        <select id="dgmm-nl-v2" style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                          ${regNames.map((n) => `<option value="${escHtml(n)}" ${uiState.interVar2 === n ? "selected" : ""}>${escHtml(n)}</option>`).join("")}
                        </select>
                        <button type="button" id="dgmm-add-inter" style="padding:2px 7px;font-size:10.5px;border-radius:4px;border:1px solid #2563eb;background:#eff6ff;color:#1d4ed8;cursor:pointer;font-weight:600;">+</button>
                      </div>
                      ${
                        contRegNames.length > 0
                          ? `<div style="font-size:10.5px;font-weight:600;color:#334155;margin-bottom:4px;">Add Polynomial (X² / X³)</div>
                             <div style="display:grid;grid-template-columns:1.3fr 0.7fr auto;gap:4px;margin-bottom:8px;">
                               <select id="dgmm-nl-pvar" style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                                 ${contRegNames.map((n) => `<option value="${escHtml(n)}" ${uiState.polyVar === n ? "selected" : ""}>${escHtml(n)}</option>`).join("")}
                               </select>
                               <select id="dgmm-nl-pdeg" style="width:100%;padding:2px 3px;font-size:10.5px;border:1px solid #cbd5e1;border-radius:4px;">
                                 <option value="2" ${Number(uiState.polyDeg) === 2 ? "selected" : ""}>X²</option>
                                 <option value="3" ${Number(uiState.polyDeg) === 3 ? "selected" : ""}>X³</option>
                               </select>
                               <button type="button" id="dgmm-add-poly" style="padding:2px 7px;font-size:10.5px;border-radius:4px;border:1px solid #2563eb;background:#eff6ff;color:#1d4ed8;cursor:pointer;font-weight:600;">+</button>
                             </div>`
                          : ""
                      }
                      ${(c.interactions || [])
                        .map(
                          (it, idx) => `
                        <div style="display:flex;align-items:center;justify-content:space-between;gap:4px;padding:3px 6px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;margin-bottom:3px;font-size:11px;">
                          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escHtml(it.var1)} × ${escHtml(it.var2)}</span>
                          <div style="display:flex;align-items:center;gap:4px;">
                            <select class="dgmm-inter-role" data-idx="${idx}" style="font-size:10px;padding:1px 2px;border:1px solid #cbd5e1;border-radius:3px;">
                              <option value="exogenous" ${it.role === "exogenous" ? "selected" : ""}>IV</option>
                              <option value="predetermined" ${it.role === "predetermined" ? "selected" : ""}>Pred</option>
                              <option value="endogenous" ${it.role === "endogenous" ? "selected" : ""}>Endog</option>
                            </select>
                            <button type="button" class="dgmm-rm-inter" data-idx="${idx}" style="border:none;background:transparent;color:#dc2626;cursor:pointer;font-weight:700;">×</button>
                          </div>
                        </div>`
                        )
                        .join("")}
                      ${(c.polynomials || [])
                        .map(
                          (p, idx) => `
                        <div style="display:flex;align-items:center;justify-content:space-between;gap:4px;padding:3px 6px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;margin-bottom:3px;font-size:11px;">
                          <span>${escHtml(p.varName)}^${escHtml(p.degree)}</span>
                          <div style="display:flex;align-items:center;gap:4px;">
                            <select class="dgmm-poly-role" data-idx="${idx}" style="font-size:10px;padding:1px 2px;border:1px solid #cbd5e1;border-radius:3px;">
                              <option value="exogenous" ${p.role === "exogenous" ? "selected" : ""}>IV</option>
                              <option value="predetermined" ${p.role === "predetermined" ? "selected" : ""}>Pred</option>
                              <option value="endogenous" ${p.role === "endogenous" ? "selected" : ""}>Endog</option>
                            </select>
                            <button type="button" class="dgmm-rm-poly" data-idx="${idx}" style="border:none;background:transparent;color:#dc2626;cursor:pointer;font-weight:700;">×</button>
                          </div>
                        </div>`
                        )
                        .join("")}
                    `
                }
              </div>`
            : ""
        }
      </div>`;

    mountEl.innerHTML = `
      <div style="margin-bottom:8px;">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:4px;">
          <span style="font-size:11.5px;font-weight:700;color:#1e293b;">Available Variables</span>
          <div style="display:flex;align-items:center;gap:6px;">
            <span style="font-size:10.5px;color:${selCount > 0 ? "#1d4ed8" : "#64748b"};font-weight:600;">${selCount} selected</span>
            <button type="button" id="dgmm-clear-sel" ${selCount === 0 ? "disabled" : ""} style="padding:1px 6px;font-size:10.5px;border-radius:4px;border:1px solid #cbd5e1;background:#ffffff;color:${selCount > 0 ? "#334155" : "#94a3b8"};cursor:${selCount > 0 ? "pointer" : "not-allowed"};">Clear</button>
          </div>
        </div>
        <div id="dgmm-avail-list" style="max-height:145px;overflow-y:auto;border:1px solid #cbd5e1;border-radius:6px;background:#ffffff;padding:3px;">
          ${
            availVars.length === 0
              ? `<div style="padding:10px;text-align:center;font-size:11px;color:#94a3b8;">All variables assigned</div>`
              : availVars
                  .map((v) => {
                    const checked = uiState.selectedVars.has(v.name);
                    return `
                    <label style="display:flex;align-items:center;gap:6px;padding:3px 6px;border-radius:4px;cursor:pointer;background:${checked ? "#eff6ff" : "transparent"};font-size:11.5px;color:#0f172a;">
                      <input type="checkbox" class="dgmm-var-chk" value="${escHtml(v.name)}" ${checked ? "checked" : ""} style="margin:0;flex-shrink:0;"/>
                      ${renderScaleBadge(v)}
                      <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${escHtml(v.name)}">${escHtml(v.name)}</span>
                    </label>`;
                  })
                  .join("")
          }
        </div>
      </div>

      ${singleSlotHtml("entityVar", "Entity / Cross-Section ID", c.entityVar, true)}
      ${singleSlotHtml("timeVar", "Time / Period ID", c.timeVar, true)}
      ${singleSlotHtml("depVar", "Dependent Variable (Y)", c.depVar, true)}
      ${yLagBoxHtml}

      <div style="border:1px solid #cbd5e1;border-radius:6px;padding:7px 8px;background:#ffffff;margin-bottom:7px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;">
          <span style="font-size:11.5px;font-weight:600;color:#1e293b;">Regressors (X)</span>
          <button type="button" id="dgmm-add-regs" ${selCount === 0 ? "disabled" : ""} style="padding:2px 8px;font-size:11px;border-radius:4px;border:1px solid ${selCount > 0 ? "#2563eb" : "#cbd5e1"};background:${selCount > 0 ? "#eff6ff" : "#f8fafc"};color:${selCount > 0 ? "#1d4ed8" : "#94a3b8"};cursor:${selCount > 0 ? "pointer" : "not-allowed"};font-weight:600;">+ Add</button>
        </div>
        ${regRowsHtml}
      </div>

      ${nonlinearHtml}

      <div style="border:1px solid #cbd5e1;border-radius:6px;padding:7px 8px;background:#ffffff;margin-bottom:4px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;">
          <span style="font-size:11.5px;font-weight:600;color:#1e293b;">Excluded External Instruments</span>
          <button type="button" id="dgmm-add-excl" ${selCount === 0 ? "disabled" : ""} style="padding:2px 8px;font-size:11px;border-radius:4px;border:1px solid ${selCount > 0 ? "#2563eb" : "#cbd5e1"};background:${selCount > 0 ? "#eff6ff" : "#f8fafc"};color:${selCount > 0 ? "#1d4ed8" : "#94a3b8"};cursor:${selCount > 0 ? "pointer" : "not-allowed"};font-weight:600;">+ Add</button>
        </div>
        ${exclRowsHtml}
      </div>
    `;

    const listEl = mountEl.querySelector("#dgmm-avail-list");
    if (listEl) {
      listEl.scrollTop = uiState.listScrollTop;
      listEl.addEventListener("scroll", () => {
        uiState.listScrollTop = listEl.scrollTop;
      });
    }

    mountEl.querySelectorAll(".dgmm-var-chk").forEach((chk) => {
      chk.addEventListener("change", () => {
        if (chk.checked) uiState.selectedVars.add(chk.value);
        else uiState.selectedVars.delete(chk.value);
        rerender();
      });
    });

    const clearBtn = mountEl.querySelector("#dgmm-clear-sel");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        uiState.selectedVars.clear();
        rerender();
      });
    }

    mountEl.querySelectorAll(".dgmm-add-single").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (selList.length !== 1) return;
        const slot = btn.dataset.slot;
        const chosen = selList[0];
        const meta = varMap.get(chosen);
        if (slot === "depVar" && meta && meta.dataType !== "number") {
          toast("Dependent Variable (Y) must be numeric.", "warning");
          return;
        }
        c[slot] = chosen;
        uiState.selectedVars.clear();
        clearErrors();
        rerender();
      });
    });

    mountEl.querySelectorAll(".dgmm-rm-single").forEach((btn) => {
      btn.addEventListener("click", () => {
        c[btn.dataset.slot] = null;
        clearErrors();
        rerender();
      });
    });

    const bindInput = (selector, handler, triggerRerender = false) => {
      const el = mountEl.querySelector(selector);
      if (el) {
        el.addEventListener("change", () => {
          handler(el);
          clearErrors();
          if (triggerRerender) rerender();
        });
      }
    };

    bindInput("#dgmm-toggle-xtdpd", (el) => {
      uiState.showAdvancedXtdpd = el.checked;
    }, true);
    bindInput("#dgmm-y-plags", (el) => {
      c.depLags = Math.max(1, Math.min(3, parseOptionalInt(el.value, 1)));
    });
    bindInput("#dgmm-y-gmin", (el) => {
      c.yGmmMinLag = Math.max(1, parseOptionalInt(el.value, 2));
    });
    bindInput("#dgmm-y-gmax", (el) => {
      c.yGmmMaxLag = el.value.trim() === "" ? "" : Math.max(1, parseOptionalInt(el.value, 2));
    });
    bindInput("#dgmm-y-eq", (el) => {
      c.yInstrumentEq = el.value;
    });
    bindInput("#dgmm-y-lgmin", (el) => {
      c.yLgmmMinLag = Math.max(0, parseOptionalInt(el.value, 1));
    });
    bindInput("#dgmm-y-lgmax", (el) => {
      c.yLgmmMaxLag = Math.max(0, parseOptionalInt(el.value, 1));
    });

    const addRegsBtn = mountEl.querySelector("#dgmm-add-regs");
    if (addRegsBtn) {
      addRegsBtn.addEventListener("click", () => {
        if (selList.length === 0) return;
        for (const name of selList) {
          const meta = varMap.get(name);
          if (meta) c.regressors.push(makeDefaultRegressorEntry(meta));
        }
        uiState.selectedVars.clear();
        clearErrors();
        rerender();
      });
    }

    mountEl.querySelectorAll(".dgmm-rm-reg").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.idx);
        const removed = c.regressors[idx];
        c.regressors.splice(idx, 1);
        if (removed) {
          c.interactions = (c.interactions || []).filter(
            (it) => it.var1 !== removed.name && it.var2 !== removed.name
          );
          c.polynomials = (c.polynomials || []).filter((p) => p.varName !== removed.name);
        }
        clearErrors();
        rerender();
      });
    });

    mountEl.querySelectorAll(".dgmm-reg-role").forEach((sel) => {
      sel.addEventListener("change", () => {
        const r = c.regressors[Number(sel.dataset.idx)];
        if (!r) return;
        r.role = sel.value;
        if (r.role === REGRESSOR_ROLES.PREDETERMINED) {
          r.gmmMinLag = 1;
          r.lgmmMinLag = 0;
          r.lgmmMaxLag = 0;
        } else if (r.role === REGRESSOR_ROLES.ENDOGENOUS) {
          r.gmmMinLag = 2;
          r.lgmmMinLag = 1;
          r.lgmmMaxLag = 1;
        }
        clearErrors();
        rerender();
      });
    });

    mountEl.querySelectorAll(".dgmm-reg-contrast").forEach((sel) => {
      sel.addEventListener("change", () => {
        const r = c.regressors[Number(sel.dataset.idx)];
        if (r) r.contrastScheme = sel.value;
      });
    });

    mountEl.querySelectorAll(".dgmm-reg-xlag").forEach((sel) => {
      sel.addEventListener("change", () => {
        const r = c.regressors[Number(sel.dataset.idx)];
        if (r) {
          r.lagMin = 0;
          r.lagMax = Number(sel.value) || 0;
        }
      });
    });

    mountEl.querySelectorAll(".dgmm-reg-gmin").forEach((inp) => {
      inp.addEventListener("change", () => {
        const r = c.regressors[Number(inp.dataset.idx)];
        if (r) r.gmmMinLag = Math.max(1, parseOptionalInt(inp.value, 2));
      });
    });

    mountEl.querySelectorAll(".dgmm-reg-gmax").forEach((inp) => {
      inp.addEventListener("change", () => {
        const r = c.regressors[Number(inp.dataset.idx)];
        if (r) r.gmmMaxLag = inp.value.trim() === "" ? "" : Math.max(1, parseOptionalInt(inp.value, 2));
      });
    });

    mountEl.querySelectorAll(".dgmm-reg-eq").forEach((sel) => {
      sel.addEventListener("change", () => {
        const r = c.regressors[Number(sel.dataset.idx)];
        if (r) r.eq = sel.value;
      });
    });

    mountEl.querySelectorAll(".dgmm-reg-lgmin").forEach((inp) => {
      inp.addEventListener("change", () => {
        const r = c.regressors[Number(inp.dataset.idx)];
        if (r) r.lgmmMinLag = Math.max(0, parseOptionalInt(inp.value, 1));
      });
    });

    mountEl.querySelectorAll(".dgmm-reg-lgmax").forEach((inp) => {
      inp.addEventListener("change", () => {
        const r = c.regressors[Number(inp.dataset.idx)];
        if (r) r.lgmmMaxLag = Math.max(0, parseOptionalInt(inp.value, 1));
      });
    });

    const addExclBtn = mountEl.querySelector("#dgmm-add-excl");
    if (addExclBtn) {
      addExclBtn.addEventListener("click", () => {
        if (selList.length === 0) return;
        let skipped = 0;
        for (const name of selList) {
          const meta = varMap.get(name);
          if (meta && meta.dataType === "number") {
            c.excludedInstruments.push(makeDefaultExcludedEntry(meta));
          } else {
            skipped++;
          }
        }
        if (skipped > 0) toast("Excluded instruments must be numeric variables.", "warning");
        uiState.selectedVars.clear();
        clearErrors();
        rerender();
      });
    }

    mountEl.querySelectorAll(".dgmm-rm-excl").forEach((btn) => {
      btn.addEventListener("click", () => {
        c.excludedInstruments.splice(Number(btn.dataset.idx), 1);
        clearErrors();
        rerender();
      });
    });

    mountEl.querySelectorAll(".dgmm-excl-type").forEach((sel) => {
      sel.addEventListener("change", () => {
        const ex = c.excludedInstruments[Number(sel.dataset.idx)];
        if (ex) {
          ex.type = sel.value;
          rerender();
        }
      });
    });

    mountEl.querySelectorAll(".dgmm-excl-gmin").forEach((inp) => {
      inp.addEventListener("change", () => {
        const ex = c.excludedInstruments[Number(inp.dataset.idx)];
        if (ex) ex.gmmMinLag = Math.max(1, parseOptionalInt(inp.value, 2));
      });
    });

    mountEl.querySelectorAll(".dgmm-excl-gmax").forEach((inp) => {
      inp.addEventListener("change", () => {
        const ex = c.excludedInstruments[Number(inp.dataset.idx)];
        if (ex) ex.gmmMaxLag = inp.value.trim() === "" ? "" : Math.max(1, parseOptionalInt(inp.value, 2));
      });
    });

    const nlToggle = mountEl.querySelector("#dgmm-toggle-nl");
    if (nlToggle) {
      nlToggle.addEventListener("click", () => {
        uiState.showNonlinearBuilder = !uiState.showNonlinearBuilder;
        rerender();
      });
    }

    const addInterBtn = mountEl.querySelector("#dgmm-add-inter");
    if (addInterBtn) {
      addInterBtn.addEventListener("click", () => {
        const v1 = mountEl.querySelector("#dgmm-nl-v1")?.value;
        const v2 = mountEl.querySelector("#dgmm-nl-v2")?.value;
        if (!v1 || !v2 || v1 === v2) {
          toast("Select two distinct regressors for an interaction term.", "warning");
          return;
        }
        const dup = (c.interactions || []).some(
          (it) => (it.var1 === v1 && it.var2 === v2) || (it.var1 === v2 && it.var2 === v1)
        );
        if (dup) {
          toast("This interaction term is already added.", "warning");
          return;
        }
        uiState.interVar1 = v1;
        uiState.interVar2 = v2;
        c.interactions.push({
          var1: v1,
          var2: v2,
          role: REGRESSOR_ROLES.EXOGENOUS,
          gmmMinLag: 2,
          gmmMaxLag: "",
          lgmmMinLag: 1,
          lgmmMaxLag: 1,
          eq: INSTRUMENT_EQUATIONS.BOTH
        });
        clearErrors();
        rerender();
      });
    }

    const addPolyBtn = mountEl.querySelector("#dgmm-add-poly");
    if (addPolyBtn) {
      addPolyBtn.addEventListener("click", () => {
        const pVar = mountEl.querySelector("#dgmm-nl-pvar")?.value;
        const pDeg = Number(mountEl.querySelector("#dgmm-nl-pdeg")?.value) || 2;
        if (!pVar) return;
        const dup = (c.polynomials || []).some((p) => p.varName === pVar && p.degree === pDeg);
        if (dup) {
          toast("This polynomial term is already added.", "warning");
          return;
        }
        uiState.polyVar = pVar;
        uiState.polyDeg = pDeg;
        c.polynomials.push({
          varName: pVar,
          degree: pDeg,
          role: REGRESSOR_ROLES.EXOGENOUS,
          gmmMinLag: 2,
          gmmMaxLag: "",
          lgmmMinLag: 1,
          lgmmMaxLag: 1,
          eq: INSTRUMENT_EQUATIONS.BOTH
        });
        clearErrors();
        rerender();
      });
    }

    mountEl.querySelectorAll(".dgmm-rm-inter").forEach((btn) => {
      btn.addEventListener("click", () => {
        c.interactions.splice(Number(btn.dataset.idx), 1);
        rerender();
      });
    });
    mountEl.querySelectorAll(".dgmm-inter-role").forEach((sel) => {
      sel.addEventListener("change", () => {
        const it = c.interactions[Number(sel.dataset.idx)];
        if (it) it.role = sel.value;
      });
    });
    mountEl.querySelectorAll(".dgmm-rm-poly").forEach((btn) => {
      btn.addEventListener("click", () => {
        c.polynomials.splice(Number(btn.dataset.idx), 1);
        rerender();
      });
    });
    mountEl.querySelectorAll(".dgmm-poly-role").forEach((sel) => {
      sel.addEventListener("change", () => {
        const p = c.polynomials[Number(sel.dataset.idx)];
        if (p) p.role = sel.value;
      });
    });
  },

  // ==========================================================================
  // VALIDATION
  // ==========================================================================

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const spec = buildEffectiveSpec(config);

    if (!spec.entityVar) errors.push("Entity / Cross-Section ID is required.");
    if (!spec.timeVar) errors.push("Time / Period ID is required.");
    if (!spec.depVar) errors.push("Dependent Variable (Y) is required.");

    if (spec.entityVar && spec.timeVar && spec.entityVar === spec.timeVar) {
      errors.push("Entity ID and Time ID must be distinct variables.");
    }
    if (spec.depVar && (spec.depVar === spec.entityVar || spec.depVar === spec.timeVar)) {
      errors.push("Dependent Variable (Y) cannot be the same as Entity ID or Time ID.");
    }

    if (spec.depVar) {
      const yMeta = dataContext.getVariableMeta(spec.depVar);
      if (yMeta && yMeta.dataType !== "number") {
        errors.push(`Dependent Variable "${spec.depVar}" must be numeric.`);
      }
    }

    if (spec.depLags < 1 || spec.depLags > 3) {
      errors.push("Dependent variable lag depth (p) must be between 1 and 3.");
    }

    if (spec.yGmmMaxLag !== null && spec.yGmmMaxLag < spec.yGmmMinLag) {
      errors.push("Dependent Y GMM Max Lag cannot be smaller than Min Lag.");
    }

    for (const r of spec.regressors) {
      if (r.role !== REGRESSOR_ROLES.EXOGENOUS && r.gmmMaxLag !== null && r.gmmMaxLag < r.gmmMinLag) {
        errors.push(`Regressor "${r.name}": GMM Max Lag cannot be smaller than Min Lag.`);
      }
    }

    if (
      (spec.method === DYNAMIC_GMM_METHODS.AH_LEVEL || spec.method === DYNAMIC_GMM_METHODS.AH_DIFF) &&
      spec.step !== DYNAMIC_STEPS.ONESTEP
    ) {
      warnings.push("Anderson-Hsiao IV uses single-stage IV estimation; Two-Step/Iterated setting will be ignored.");
    }

    if (spec.method === DYNAMIC_GMM_METHODS.DIFFERENCE && spec.includeConstant) {
      warnings.push("Constant (_cons) is eliminated under Difference GMM transformation.");
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  // ==========================================================================
  // EXECUTION ENGINE (RUNS INSIDE computeWorker.js)
  // ==========================================================================

  async run(dataContext, config, runtime) {
    const report = (msg) => {
      if (runtime && typeof runtime.reportProgress === "function") {
        runtime.reportProgress(msg);
      }
    };

    const opt = config.options || {};
    const spec = buildEffectiveSpec(config);
    const blocks = [];

    report("Indexing dynamic panel dataset & constructing lags...");
    const panelData = buildDynamicPanelDataset(dataContext, spec);

    report("Building instrument matrix & solving Dynamic GMM...");
    const fit = fitDynamicGmmCore(panelData, spec);
    const { summary, params, wald } = fit;
    const specFootnote = buildInstrumentSpecFootnote(fit, spec);

    if (fit.droppedTerms.length > 0) {
      blocks.push({
        id: "notice_dropped_terms",
        type: "notice",
        level: "info",
        message: `Omitted collinear/time-invariant terms: ${fit.droppedTerms
          .map((t) => t.label)
          .join(", ")}.`
      });
    }

    if (fit.spec.step === DYNAMIC_STEPS.ITERATED && !summary.converged) {
      blocks.push({
        id: "notice_iter_nonconv",
        type: "notice",
        level: "warning",
        message: `Iterated GMM reached max iterations (${spec.maxIter}) before meeting tolerance (1e-8).`
      });
    }

    if (summary.w2Singular) {
      blocks.push({
        id: "notice_w2_singular",
        type: "notice",
        level: "warning",
        message:
          "Two-step estimated covariance matrix of moments (W2) is singular; generalized inverse was used and Difference-in-Hansen statistics may be negative."
      });
    }

    if (summary.nInstrumentsRank > summary.nGroups) {
      blocks.push({
        id: "notice_proliferation",
        type: "notice",
        level: "warning",
        message: `Instrument count (${summary.nInstrumentsRank}) exceeds active panel groups (${summary.nGroups}). Consider enabling Collapse Instruments, restricting Max Lag, or enabling PCA reduction.`
      });
    }

    if (fit.spec.usePca && summary.overidDf === 0) {
      blocks.push({
        id: "notice_pca_exact",
        type: "notice",
        level: "warning",
        message:
          "PCA reduction yielded an exactly identified model (overid df = 0). Increase PCA components/variance threshold or disable PCA to preserve overidentifying restrictions."
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK 1: MODEL & INSTRUMENT SUMMARY
    // ------------------------------------------------------------------------
    const summaryRows = [
      { metric: "Estimator", value: formatMethodName(fit.spec.method) },
      {
        metric: "Transformation",
        value:
          fit.spec.transform === DYNAMIC_TRANSFORMS.FOD
            ? "Forward Orthogonal Deviations (FOD)"
            : "First Differences (FD)"
      },
      { metric: "Estimation Step", value: `${formatStepName(fit.spec.step)} (Iter = ${summary.iterations})` },
      {
        metric: "Standard Errors (VCE)",
        value: formatVceName(fit.spec.step, fit.spec.vce, fit.spec.small)
      },
      { metric: "Initial Weighting Matrix", value: formatHName(fit.spec.hModeUsed) },
      {
        metric: "Observations / Groups",
        value: `N = ${summary.nObs} | Groups = ${summary.nGroups} (of ${summary.nGroupsTotal}) | T_i: min ${summary.tMin}, avg ${summary.tAvg.toFixed(2)}, max ${summary.tMax}`
      },
      {
        metric: "Instruments / Parameters",
        value: `Instruments = ${summary.nInstrumentsRank} (Cols = ${summary.nInstrumentsFinal}) | Params (K) = ${summary.nParams} | Overid df = ${summary.overidDf} | Ratio (j/N) = ${fmtNumStr(summary.instrumentGroupRatio, 3)}`
      },
      {
        metric: "Level Pseudo-R² (Corr²)",
        value: fmtNumStr(summary.levelPseudoR2, 4)
      }
    ];

    if (wald.all) {
      const wLabel =
        wald.all.type === "F"
          ? `F(${wald.all.df1}, ${wald.all.df2}) = ${fmtNumStr(wald.all.statistic, 3)}, p = ${
              wald.all.pValue < 0.001 ? "< .001" : fmtNumStr(wald.all.pValue, 4)
            }`
          : `χ²(${wald.all.df1}) = ${fmtNumStr(wald.all.statistic, 3)}, p = ${
              wald.all.pValue < 0.001 ? "< .001" : fmtNumStr(wald.all.pValue, 4)
            }`;
      summaryRows.push({ metric: "Joint Wald Test (All Regressors)", value: wLabel });
    }

    blocks.push({
      id: "tbl_gmm_summary",
      type: "table",
      title: "Dynamic Panel GMM Model & Instrument Summary",
      columns: [
        { key: "metric", label: "Specification / Statistic", align: "left", format: "text" },
        { key: "value", label: "Value", align: "left", format: "text" }
      ],
      rows: summaryRows,
      footnotes: [`Note. ${specFootnote}`]
    });

    // ------------------------------------------------------------------------
    // BLOCK 2: PARAMETER ESTIMATES
    // ------------------------------------------------------------------------
    const statColLabel = fit.spec.small && summary.dfDenom ? `t(${summary.dfDenom})` : "z";
    const ciLbl = `${spec.ciLevel}%`;

    const paramRows = params.map((p) => ({
      term: p.label,
      role:
        p.isConstant
          ? "Constant"
          : p.isTimeDummy
            ? "Time Dummy"
            : p.kind === "lag_y"
              ? "Lagged Y (GMM)"
              : p.role === REGRESSOR_ROLES.ENDOGENOUS
                ? "Endogenous"
                : p.role === REGRESSOR_ROLES.PREDETERMINED
                  ? "Predetermined"
                  : "Exogenous (IV)",
      estimate: p.estimate,
      se: p.se,
      stat: p.stat,
      p: p.pValue,
      ciLow: p.ciLow,
      ciHigh: p.ciHigh
    }));

    const paramFootnotes = [
      `Note. Dependent variable: ${spec.depVar}. VCE: ${formatVceName(
        fit.spec.step,
        fit.spec.vce,
        fit.spec.small
      )}.`
    ];
    if (summary.timeDummyRefLabel) {
      paramFootnotes.push(
        `Time dummies reference period (omitted base): ${summary.timeDummyRefLabel}.`
      );
    }
    if (wald.lagY) {
      paramFootnotes.push(
        `Joint Wald test on lagged dependent variable(s): ${
          wald.lagY.type === "F"
            ? `F(${wald.lagY.df1}, ${wald.lagY.df2})`
            : `χ²(${wald.lagY.df1})`
        } = ${fmtNumStr(wald.lagY.statistic, 3)}, p = ${
          wald.lagY.pValue < 0.001 ? "< .001" : fmtNumStr(wald.lagY.pValue, 4)
        }.`
      );
    }
    if (wald.persistenceUnit) {
      paramFootnotes.push(
        `Unit-root persistence test (H0: Σ α_p = 1): ${
          wald.persistenceUnit.type === "F"
            ? `F(1, ${wald.persistenceUnit.df2})`
            : "χ²(1)"
        } = ${fmtNumStr(wald.persistenceUnit.statistic, 3)}, p = ${
          wald.persistenceUnit.pValue < 0.001
            ? "< .001"
            : fmtNumStr(wald.persistenceUnit.pValue, 4)
        }.`
      );
    }
    if (wald.timeDummies) {
      paramFootnotes.push(
        `Joint Wald test on time dummies: ${
          wald.timeDummies.type === "F"
            ? `F(${wald.timeDummies.df1}, ${wald.timeDummies.df2})`
            : `χ²(${wald.timeDummies.df1})`
        } = ${fmtNumStr(wald.timeDummies.statistic, 3)}, p = ${
          wald.timeDummies.pValue < 0.001
            ? "< .001"
            : fmtNumStr(wald.timeDummies.pValue, 4)
        }.`
      );
    }

    blocks.push({
      id: "tbl_gmm_params",
      type: "table",
      title: `Parameter Estimates — ${spec.depVar}`,
      columns: [
        { key: "term", label: "Term", align: "left", format: "text" },
        { key: "role", label: "Role", align: "left", format: "text" },
        { key: "estimate", label: "Coef.", align: "right", format: "number", decimals: 4 },
        { key: "se", label: "Std. Err.", align: "right", format: "number", decimals: 4 },
        { key: "stat", label: statColLabel, align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
        { key: "ciLow", label: `${ciLbl} CI Low`, align: "right", format: "number", decimals: 4 },
        { key: "ciHigh", label: `${ciLbl} CI High`, align: "right", format: "number", decimals: 4 }
      ],
      rows: paramRows,
      footnotes: paramFootnotes
    });

    // ------------------------------------------------------------------------
    // BLOCK 3: CORE GMM DIAGNOSTICS
    // ------------------------------------------------------------------------
    if (opt.showCoreDiagnostics !== false) {
      report("Running Arellano-Bond AR(k), Sargan, Hansen J & MMSC tests...");
      const arMax = parseOptionalInt(opt.arMaxOrder, 2);
      const abTests = computeArellanoBondTests(fit, arMax);
      const overid = computeOveridAndMmsc(fit);

      const diagRows = [];
      for (const ab of abTests) {
        diagRows.push({
          test: ab.label,
          statType: "z",
          statistic: ab.available ? ab.z : null,
          df: null,
          p: ab.available ? ab.pValue : null,
          details: ab.available
            ? `Pairs = ${ab.nPairs}, Groups = ${ab.nGroupsUsed}`
            : ab.note || "Unavailable"
        });
      }

      diagRows.push({
        test: "Sargan Test of Overid. Restrictions",
        statType: "χ²",
        statistic: overid.sargan.applicable ? overid.sargan.statistic : null,
        df: overid.df,
        p: overid.sargan.applicable ? overid.sargan.pValue : null,
        details: "Homoskedastic 1-step transformed weighting (xtabond2 parity)"
      });

      diagRows.push({
        test: "Hansen J-Test of Overid. Restrictions",
        statType: "χ²",
        statistic: overid.hansen.applicable ? overid.hansen.statistic : null,
        df: overid.df,
        p: overid.hansen.applicable ? overid.hansen.pValue : null,
        details: "Robust optimal weighting (weakened if instruments > groups)"
      });

      if (overid.mmsc.applicable) {
        diagRows.push({
          test: "MMSC-BIC (Andrews & Lu, 2001)",
          statType: "BIC",
          statistic: overid.mmsc.bic,
          df: overid.df,
          p: null,
          details: `MMSC-AIC = ${fmtNumStr(overid.mmsc.aic, 3)} | MMSC-HQIC = ${fmtNumStr(overid.mmsc.hqic, 3)}`
        });
      }

      blocks.push({
        id: "tbl_gmm_diagnostics",
        type: "table",
        title: "Dynamic Panel GMM Specification & Overidentification Tests",
        columns: [
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "statType", label: "Stat.", align: "center", format: "text" },
          { key: "statistic", label: "Value", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "details", label: "Technical Basis", align: "left", format: "text" }
        ],
        rows: diagRows,
        footnotes: [
          "Note. Arellano-Bond AR(k) tests evaluate k-th order serial correlation in first-differenced residuals. MMSC criteria use Hansen J, overidentification df, and effective group count N (lower values indicate preferred moment selection).",
          ...overid.warnings
        ]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK 4: DIFFERENCE-IN-HANSEN (C-STATISTIC)
    // ------------------------------------------------------------------------
    if (opt.showDiffInHansen) {
      report("Computing Difference-in-Hansen (C-statistic) subset tests...");
      const dih = computeDiffInHansenTests(fit);
      if (!dih.available) {
        blocks.push({
          id: "notice_diff_hansen",
          type: "notice",
          level: "info",
          message: dih.reason
        });
      } else {
        const dihFootnotes = [
          "Note. C-statistic equals J(full) - J(excluding subset) evaluated using the equilibrated submatrix of the full-model optimal weighting matrix (Roodman, 2009)."
        ];
        if (dih.hasNegativeC) {
          dihFootnotes.push(
            "One or more Difference-in-Hansen statistics are negative because W2 is singular (p-value omitted)."
          );
        }

        blocks.push({
          id: "tbl_diff_in_hansen",
          type: "table",
          title: "Difference-in-Hansen Tests of Exogeneity of Instrument Subsets",
          columns: [
            { key: "subset", label: "Instrument Subset Tested", align: "left", format: "text" },
            { key: "cols", label: "Cols", align: "right", format: "integer" },
            { key: "jExcl", label: "Hansen Excl. χ²", align: "right", format: "number", decimals: 3 },
            { key: "dfExcl", label: "df (Excl.)", align: "right", format: "integer" },
            { key: "pExcl", label: "p (Excl.)", align: "right", format: "pvalue", decimals: 3 },
            { key: "cStat", label: "Diff-in-Hansen C", align: "right", format: "number", decimals: 3 },
            { key: "dfDiff", label: "df (Diff)", align: "right", format: "integer" },
            { key: "pDiff", label: "p (Diff)", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: dih.tests.map((t) => ({
            subset: !t.available
              ? `${t.label} (${t.note})`
              : t.nonPositive
                ? `${t.label} (${t.note})`
                : t.label,
            cols: t.nColsTested,
            jExcl: t.available ? t.jExcl : null,
            dfExcl: t.available ? t.dfExcl : null,
            pExcl: t.available && Number.isFinite(t.exclP) ? t.exclP : null,
            cStat: t.available ? t.cStat : null,
            dfDiff: t.available ? t.dfDiff : null,
            pDiff: t.available && !t.nonPositive && Number.isFinite(t.cP) ? t.cP : null
          })),
          footnotes: dihFootnotes
        });
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK 5: DYNAMIC STABILITY
    // ------------------------------------------------------------------------
    if (opt.showStability) {
      const stab = computeDynamicStability(fit);
      blocks.push({
        id: "tbl_dynamic_stability",
        type: "table",
        title: `Dynamic Stability — Characteristic Roots of AR(${stab.arOrder}) Polynomial`,
        columns: [
          { key: "idx", label: "Root", align: "left", format: "text" },
          { key: "re", label: "Real Part", align: "right", format: "number", decimals: 4 },
          { key: "im", label: "Imaginary Part", align: "right", format: "number", decimals: 4 },
          { key: "modulus", label: "Modulus |λ|", align: "right", format: "number", decimals: 4 }
        ],
        rows: stab.roots.map((r, i) => ({
          idx: `λ_${i + 1}`,
          re: r.re,
          im: r.im,
          modulus: r.modulus
        })),
        footnotes: [
          `Note. Sum of AR coefficients Σ α_p = ${fmtNumStr(stab.sumAlpha, 4)}; Maximum eigenvalue modulus = ${fmtNumStr(stab.maxModulus, 4)} (Stationary dynamic condition: max |λ| < 1).`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK 6: LONG-RUN MULTIPLIERS & SPEED OF ADJUSTMENT
    // ------------------------------------------------------------------------
    let longRunRes = null;
    if (opt.showLongRun || opt.plotSrLrForest) {
      report("Computing long-run multipliers & speed of adjustment...");
      longRunRes = computeLongRunMultipliers(fit);
    }

    if (opt.showLongRun && longRunRes) {
      const adjRows = [
        {
          metric: "Total Persistence (Σ α_p)",
          estimate: longRunRes.persistence.estimate,
          se: longRunRes.persistence.se,
          stat: longRunRes.persistence.stat,
          p: longRunRes.persistence.pValue,
          ciLow: longRunRes.persistence.ciLow,
          ciHigh: longRunRes.persistence.ciHigh
        },
        {
          metric: "Speed of Adjustment (1 − Σ α_p)",
          estimate: longRunRes.adjustment.estimate,
          se: longRunRes.adjustment.se,
          stat: longRunRes.adjustment.stat,
          p: longRunRes.adjustment.pValue,
          ciLow: longRunRes.adjustment.ciLow,
          ciHigh: longRunRes.adjustment.ciHigh
        },
        {
          metric: "Half-Life (Periods)",
          estimate: longRunRes.halfLife.applicable ? longRunRes.halfLife.estimate : null,
          se: longRunRes.halfLife.applicable ? longRunRes.halfLife.se : null,
          stat: longRunRes.halfLife.applicable ? longRunRes.halfLife.stat : null,
          p: longRunRes.halfLife.applicable ? longRunRes.halfLife.pValue : null,
          ciLow: longRunRes.halfLife.applicable ? longRunRes.halfLife.ciLow : null,
          ciHigh: longRunRes.halfLife.applicable ? longRunRes.halfLife.ciHigh : null
        }
      ];

      blocks.push({
        id: "tbl_gmm_adjustment",
        type: "table",
        title: "Dynamic Persistence, Speed of Adjustment & Half-Life",
        columns: [
          { key: "metric", label: "Dynamic Quantity", align: "left", format: "text" },
          { key: "estimate", label: "Estimate", align: "right", format: "number", decimals: 4 },
          { key: "se", label: "Std. Err.", align: "right", format: "number", decimals: 4 },
          { key: "stat", label: statColLabel, align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ciLow", label: `${ciLbl} CI Low`, align: "right", format: "number", decimals: 4 },
          { key: "ciHigh", label: `${ciLbl} CI High`, align: "right", format: "number", decimals: 4 }
        ],
        rows: adjRows,
        footnotes: [
          "Note. Standard errors computed via Delta Method.",
          ...(longRunRes.halfLife.note ? [longRunRes.halfLife.note] : [])
        ]
      });

      if (longRunRes.multipliers.length > 0) {
        blocks.push({
          id: "tbl_gmm_longrun",
          type: "table",
          title: "Short-Run vs. Long-Run Multipliers (Delta Method)",
          columns: [
            { key: "term", label: "Predictor", align: "left", format: "text" },
            { key: "srEst", label: "Short-Run", align: "right", format: "number", decimals: 4 },
            { key: "srSe", label: "SR SE", align: "right", format: "number", decimals: 4 },
            { key: "lrEst", label: "Long-Run", align: "right", format: "number", decimals: 4 },
            { key: "lrSe", label: "LR SE", align: "right", format: "number", decimals: 4 },
            { key: "lrStat", label: statColLabel, align: "right", format: "number", decimals: 3 },
            { key: "lrP", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "lrLow", label: `${ciLbl} CI Low`, align: "right", format: "number", decimals: 4 },
            { key: "lrHigh", label: `${ciLbl} CI High`, align: "right", format: "number", decimals: 4 }
          ],
          rows: longRunRes.multipliers.map((m) => ({
            term: m.label,
            srEst: m.shortRun.estimate,
            srSe: m.shortRun.se,
            lrEst: m.valid ? m.longRun.estimate : null,
            lrSe: m.valid ? m.longRun.se : null,
            lrStat: m.valid ? m.longRun.stat : null,
            lrP: m.valid ? m.longRun.pValue : null,
            lrLow: m.valid ? m.longRun.ciLow : null,
            lrHigh: m.valid ? m.longRun.ciHigh : null
          })),
          footnotes: [
            longRunRes.isNonStationary
              ? "Note. Long-run multipliers are undefined because Σ α_p >= 1 (non-stationary adjustment)."
              : "Note. Long-run multiplier = (Σ β_k) / (1 − Σ α_p), combining contemporaneous and distributed lags of each regressor; time dummies and constant excluded."
          ]
        });
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK 7: DYNAMIC MARGINAL EFFECTS, CONDITIONAL EFFECTS & ELASTICITIES
    // ------------------------------------------------------------------------
    let marginalRes = null;
    if (opt.showMarginalEffects || opt.plotDynamicIr) {
      report("Computing dynamic marginal effects & elasticities...");
      marginalRes = computeDynamicMarginalEffects(fit, panelData, {
        maxHorizon: parseOptionalInt(opt.meHorizon, 8)
      });
    }

    if (opt.showMarginalEffects && marginalRes) {
      if (marginalRes.horizonPaths.length > 0) {
        const hRows = [];
        for (const path of marginalRes.horizonPaths) {
          for (const st of path.steps) {
            hRows.push({
              variable: path.hasNonlinear ? `${path.varName} (AME)` : path.varName,
              h: st.horizon,
              imp: st.impulse.estimate,
              impSe: st.impulse.se,
              cum: st.cumulative.estimate,
              cumSe: st.cumulative.se,
              cumP: st.cumulative.pValue,
              cumLow: st.cumulative.ciLow,
              cumHigh: st.cumulative.ciHigh
            });
          }
        }
        blocks.push({
          id: "tbl_gmm_me_horizon",
          type: "table",
          title: "Dynamic Horizon-h & Cumulative Marginal Effects (Delta Method)",
          columns: [
            { key: "variable", label: "Variable", align: "left", format: "text" },
            { key: "h", label: "Horizon (h)", align: "right", format: "integer" },
            { key: "imp", label: "Period Effect", align: "right", format: "number", decimals: 4 },
            { key: "impSe", label: "SE", align: "right", format: "number", decimals: 4 },
            { key: "cum", label: "Cumulative", align: "right", format: "number", decimals: 4 },
            { key: "cumSe", label: "Cum. SE", align: "right", format: "number", decimals: 4 },
            { key: "cumP", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "cumLow", label: `${ciLbl} CI Low`, align: "right", format: "number", decimals: 4 },
            { key: "cumHigh", label: `${ciLbl} CI High`, align: "right", format: "number", decimals: 4 }
          ],
          rows: hRows,
          footnotes: [
            marginalRes.anyNonlinearInPath
              ? "Note. Period effect equals ∂y_{i,t+h}/∂x_{i,t} for a 1-unit shock at h = 0; Cumulative effect equals Σ_{k=0}^h ∂y_{i,t+k}/∂x_{i,t}. Variables tagged (AME) include polynomial/interaction derivatives evaluated at sample averages."
              : "Note. Period effect equals ∂y_{i,t+h}/∂x_{i,t} for a 1-unit shock at h = 0; Cumulative effect equals Σ_{k=0}^h ∂y_{i,t+k}/∂x_{i,t}."
          ]
        });
      }

      if (marginalRes.conditionalEffects.length > 0) {
        blocks.push({
          id: "tbl_gmm_me_conditional",
          type: "table",
          title: "Conditional Marginal Effects (Interactions & Polynomials)",
          columns: [
            { key: "focal", label: "Focal Variable", align: "left", format: "text" },
            { key: "cond", label: "Evaluation Point", align: "left", format: "text" },
            { key: "sr", label: "SR dy/dx", align: "right", format: "number", decimals: 4 },
            { key: "srSe", label: "SR SE", align: "right", format: "number", decimals: 4 },
            { key: "srP", label: "SR p", align: "right", format: "pvalue", decimals: 3 },
            { key: "lr", label: "LR dy/dx", align: "right", format: "number", decimals: 4 },
            { key: "lrSe", label: "LR SE", align: "right", format: "number", decimals: 4 },
            { key: "lrP", label: "LR p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: marginalRes.conditionalEffects.map((ce) => ({
            focal: ce.focalVar,
            cond: ce.condition,
            sr: ce.shortRun.estimate,
            srSe: ce.shortRun.se,
            srP: ce.shortRun.pValue,
            lr: ce.longRun.estimate,
            lrSe: ce.longRun.se,
            lrP: ce.longRun.pValue
          })),
          footnotes: [
            "Note. SR = Short-Run conditional marginal effect; LR = Long-Run equilibrium marginal effect (Delta Method). Non-probed covariates/moderators are held at estimation sample means."
          ]
        });
      }

      if (marginalRes.turningPoints.length > 0) {
        blocks.push({
          id: "tbl_gmm_turning_points",
          type: "table",
          title: "Quadratic Turning / Inflection Points (Delta Method)",
          columns: [
            { key: "varName", label: "Variable", align: "left", format: "text" },
            { key: "shape", label: "Curvature", align: "left", format: "text" },
            { key: "cond", label: "Condition", align: "left", format: "text" },
            { key: "est", label: "Turning Point (X*)", align: "right", format: "number", decimals: 4 },
            { key: "se", label: "SE", align: "right", format: "number", decimals: 4 },
            { key: "ciLow", label: `${ciLbl} CI Low`, align: "right", format: "number", decimals: 4 },
            { key: "ciHigh", label: `${ciLbl} CI High`, align: "right", format: "number", decimals: 4 },
            { key: "range", label: "Sample [Min, Max]", align: "left", format: "text" }
          ],
          rows: marginalRes.turningPoints.map((tp) => ({
            varName: tp.varName,
            shape: tp.shape,
            cond: tp.atCondition,
            est: tp.estimate,
            se: tp.se,
            ciLow: tp.ciLow,
            ciHigh: tp.ciHigh,
            range: `[${fmtNumStr(tp.sampleMin, 3)}, ${fmtNumStr(tp.sampleMax, 3)}] (${
              tp.inSampleRange ? "In-Sample" : "Out-of-Sample"
            })`
          })),
          footnotes: [
            "Note. Turning point X* = −(β₁ + Σ γ_m M̄_m) / (2β₂) with Delta-Method standard error."
          ]
        });
      }

      if (marginalRes.elasticities.length > 0 && marginalRes.canElasticity) {
        blocks.push({
          id: "tbl_gmm_elasticities",
          type: "table",
          title: "Short-Run & Long-Run Elasticities at Sample Means",
          columns: [
            { key: "varName", label: "Variable", align: "left", format: "text" },
            { key: "srEl", label: "SR ey/ex", align: "right", format: "number", decimals: 4 },
            { key: "srElSe", label: "SE", align: "right", format: "number", decimals: 4 },
            { key: "srElP", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "lrEl", label: "LR ey/ex", align: "right", format: "number", decimals: 4 },
            { key: "lrElSe", label: "SE", align: "right", format: "number", decimals: 4 },
            { key: "lrElP", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "lrSemi", label: "LR ey/dx", align: "right", format: "number", decimals: 4 }
          ],
          rows: marginalRes.elasticities
            .filter((e) => e.available)
            .map((e) => ({
              varName: e.hasNonlinear ? `${e.varName} (AME)` : e.varName,
              srEl: e.srElasticity.estimate,
              srElSe: e.srElasticity.se,
              srElP: e.srElasticity.pValue,
              lrEl: e.lrElasticity.estimate,
              lrElSe: e.lrElasticity.se,
              lrElP: e.lrElasticity.pValue,
              lrSemi: e.lrSemiElasticity.estimate
            })),
          footnotes: [
            `Note. Evaluated at estimation sample means (Mean ${spec.depVar} = ${fmtNumStr(
              marginalRes.yMean,
              4
            )}). Variables tagged (AME) incorporate polynomial/interaction terms into the slope dy/dx. ey/ex = elasticity; ey/dx = semi-elasticity.`
          ]
        });
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK 8: BOND (2002) BENCHMARK
    // ------------------------------------------------------------------------
    let bondRes = null;
    if (opt.showBondBenchmark || opt.plotBondBound) {
      report("Estimating Bond (2002) Pooled OLS & Within FE benchmarks...");
      bondRes = computeBondBenchmark(fit);
    }

    if (opt.showBondBenchmark && bondRes && bondRes.available) {
      const bRows = fit.terms
        .filter((t) => !t.isTimeDummy)
        .map((t) => {
          const pGmm = fit.params.find((p) => p.key === t.key);
          const pOls = bondRes.olsModel ? bondRes.olsModel.byKey.get(t.key) : null;
          const pFe = bondRes.feModel ? bondRes.feModel.byKey.get(t.key) : null;
          const fmtCell = (p) =>
            p && Number.isFinite(p.estimate)
              ? `${p.estimate.toFixed(4)}${fmtPStar(p.pValue)} (${p.se.toFixed(4)})`
              : "—";
          return {
            term: t.label,
            ols: fmtCell(pOls),
            gmm: fmtCell(pGmm),
            fe: fmtCell(pFe)
          };
        });

      const bondFootnotes = [
        `Note. Pooled OLS and Within FE are estimated on the exact level sample (N = ${bondRes.nObsLevel}, Groups = ${bondRes.nGroupsLevel}) with identical regressors (including time dummies if enabled) and entity-clustered SEs in parentheses. * p < .05, ** p < .01, *** p < .001.`,
        `Bond (2002) L1 persistence (${bondRes.lag1Label}): Within FE = ${fmtNumStr(
          bondRes.lag1Bounds.fe?.estimate,
          4
        )} | Dynamic GMM = ${fmtNumStr(
          bondRes.lag1Bounds.gmm?.estimate,
          4
        )} | Pooled OLS = ${fmtNumStr(bondRes.lag1Bounds.ols?.estimate, 4)} [${
          bondRes.lag1Bounds.boundPosition
        }].`
      ];
      if (bondRes.persistenceBounds) {
        bondFootnotes.push(
          `Total AR persistence (Σ α_p): Within FE = ${fmtNumStr(
            bondRes.persistenceBounds.sumFe,
            4
          )} | Dynamic GMM = ${fmtNumStr(
            bondRes.persistenceBounds.sumGmm,
            4
          )} | Pooled OLS = ${fmtNumStr(bondRes.persistenceBounds.sumOls, 4)}.`
        );
      }

      blocks.push({
        id: "tbl_bond_benchmark",
        type: "table",
        title: "Bond (2002) Nickell-Bias Benchmark: Pooled OLS vs. Dynamic GMM vs. Within FE",
        columns: [
          { key: "term", label: "Term", align: "left", format: "text" },
          { key: "ols", label: "Pooled OLS (Upper)", align: "right", format: "text" },
          { key: "gmm", label: "Dynamic GMM", align: "right", format: "text" },
          { key: "fe", label: "Within FE (Lower)", align: "right", format: "text" }
        ],
        rows: bRows,
        footnotes: bondFootnotes
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK 9: MULTI-MODEL GMM COMPARISON SUITE
    // ------------------------------------------------------------------------
    if (opt.showComparisonSuite) {
      report("Estimating multi-model Dynamic GMM comparison suite...");
      const suite = computeGmmComparisonSuite(panelData, spec, opt.comparisonMode || "steps");
      const cols = [{ key: "term", label: "Term / Statistic", align: "left", format: "text" }];
      for (const m of suite.models) {
        cols.push({ key: m.id, label: m.label, align: "right", format: "text" });
      }

      const sRows = [];
      suite.termKeys.forEach((tKey, i) => {
        if (tKey.startsWith("Time_")) return;
        const row = { term: suite.termLabels[i] };
        for (const m of suite.models) {
          if (!m.ok) {
            row[m.id] = "Failed";
          } else {
            const p = m.paramMap.get(tKey);
            row[m.id] =
              p && Number.isFinite(p.estimate)
                ? `${p.estimate.toFixed(4)}${fmtPStar(p.pValue)} (${p.se.toFixed(4)})`
                : "—";
          }
        }
        sRows.push(row);
      });

      const addStatRow = (label, fn) => {
        const row = { term: label };
        for (const m of suite.models) row[m.id] = m.ok ? fn(m) : "—";
        sRows.push(row);
      };

      addStatRow("Observations (N)", (m) => String(m.summary.nObs));
      addStatRow("Groups", (m) => String(m.summary.nGroups));
      addStatRow("Instruments (Rank)", (m) => String(m.summary.nInstrumentsRank));
      addStatRow("Arellano-Bond AR(1) p", (m) =>
        m.ar1 && m.ar1.available ? (m.ar1.pValue < 0.001 ? "< .001" : m.ar1.pValue.toFixed(3)) : "—"
      );
      addStatRow("Arellano-Bond AR(2) p", (m) =>
        m.ar2 && m.ar2.available ? (m.ar2.pValue < 0.001 ? "< .001" : m.ar2.pValue.toFixed(3)) : "—"
      );
      addStatRow("Sargan Test p", (m) =>
        m.sargan.applicable ? (m.sargan.pValue < 0.001 ? "< .001" : m.sargan.pValue.toFixed(3)) : "—"
      );
      addStatRow("Hansen J-Test p", (m) =>
        m.hansen.applicable ? (m.hansen.pValue < 0.001 ? "< .001" : m.hansen.pValue.toFixed(3)) : "—"
      );
      addStatRow("MMSC-BIC", (m) => (m.mmsc.applicable ? m.mmsc.bic.toFixed(2) : "—"));

      blocks.push({
        id: "tbl_gmm_comparison_suite",
        type: "table",
        title: "Multi-Model Dynamic Panel GMM Comparison",
        columns: cols,
        rows: sRows,
        footnotes: [
          "Note. Coefficients with standard errors in parentheses. Time dummies omitted from display if included. * p < .05, ** p < .01, *** p < .001."
        ]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK 10: PESARAN CD, NORMALITY & XTSUM
    // ------------------------------------------------------------------------
    if (opt.showPesaranCd || opt.showNormality) {
      const extraRows = [];
      if (opt.showPesaranCd) {
        const cd = computeGmmPesaranCd(fit);
        extraRows.push({
          test: "Pesaran (2004/2015) CD Test",
          stat: cd.available ? cd.statistic : null,
          df: null,
          p: cd.available ? cd.pValue : null,
          detail: cd.available
            ? `Avg |ρ_ij| = ${fmtNumStr(cd.avgAbsCorr, 3)}, Pairs = ${cd.pairCount}`
            : cd.reason
        });
      }
      if (opt.showNormality) {
        const norm = computeGmmResidualNormality(fit);
        for (const s of [norm.idiosyncratic, norm.composite]) {
          extraRows.push({
            test: `Jarque-Bera — ${s.label}`,
            stat: s.available ? s.jbStat : null,
            df: s.available ? s.jbDf : null,
            p: s.available ? s.jbP : null,
            detail: s.available
              ? `N = ${s.n}, SD = ${fmtNumStr(s.sd, 4)}, Skew = ${fmtNumStr(s.skewness, 3)}, Ex. Kurt = ${fmtNumStr(s.excessKurtosis, 3)}`
              : "Insufficient observations"
          });
        }
      }

      blocks.push({
        id: "tbl_gmm_residual_diag",
        type: "table",
        title: "GMM Level Residual Diagnostics (Cross-Sectional Dependence & Normality)",
        columns: [
          { key: "test", label: "Diagnostic Test", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "detail", label: "Details", align: "left", format: "text" }
        ],
        rows: extraRows,
        footnotes: [
          "Note. Computed directly on residuals from the estimated Dynamic Panel GMM model (entity-demeaned idiosyncratic residuals for Pesaran CD)."
        ]
      });
    }

    if (opt.showXtsum) {
      const xtRows = computeDynamicPanelXtsum(panelData, spec);
      const flat = [];
      for (const item of xtRows) {
        flat.push({
          variable: item.variable,
          comp: "Overall",
          mean: item.overall.mean,
          sd: item.overall.sd,
          min: item.overall.min,
          max: item.overall.max,
          obs: `N = ${item.nObs}`
        });
        flat.push({
          variable: "",
          comp: "Between",
          mean: item.between.mean,
          sd: item.between.sd,
          min: item.between.min,
          max: item.between.max,
          obs: `n = ${item.nGroups}`
        });
        flat.push({
          variable: "",
          comp: "Within",
          mean: item.within.mean,
          sd: item.within.sd,
          min: item.within.min,
          max: item.within.max,
          obs: `T-bar = ${item.tBar.toFixed(2)}`
        });
      }
      blocks.push({
        id: "tbl_gmm_xtsum",
        type: "table",
        title: "Panel Variation Decomposition (xtsum)",
        columns: [
          { key: "variable", label: "Variable", align: "left", format: "text" },
          { key: "comp", label: "Component", align: "left", format: "text" },
          { key: "mean", label: "Mean", align: "right", format: "number", decimals: 4 },
          { key: "sd", label: "SD", align: "right", format: "number", decimals: 4 },
          { key: "min", label: "Min", align: "right", format: "number", decimals: 4 },
          { key: "max", label: "Max", align: "right", format: "number", decimals: 4 },
          { key: "obs", label: "Observations", align: "left", format: "text" }
        ],
        rows: flat,
        footnotes: ["Note. Within values are recentered around the overall variable mean (STATA xtsum convention)."]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK 11: DIAGNOSTIC SVG PLOTS
    // ------------------------------------------------------------------------
    if (opt.plotBondBound && bondRes) {
      const svg = buildBondPersistenceBoundSvg(bondRes, spec.depVar);
      if (svg) {
        blocks.push({
          id: "chart_bond_bound",
          type: "chart",
          title: "Bond (2002) Persistence Bound Plot",
          renderType: "svg",
          svg,
          footnotes: ["Note. Shaded region represents the interval between Within FE (downward Nickell bias) and Pooled OLS (upward bias)."]
        });
      }
    }

    if (opt.plotSrLrForest && longRunRes) {
      const svg = buildSrLrForestPlotSvg(longRunRes);
      if (svg) {
        blocks.push({
          id: "chart_srlr_forest",
          type: "chart",
          title: "Short-Run vs. Long-Run Multiplier Forest Plot",
          renderType: "svg",
          svg,
          footnotes: ["Note. Error bars denote confidence intervals computed via Delta Method."]
        });
      }
    }

    if (opt.plotDynamicIr && marginalRes) {
      const svg = buildDynamicIrPathSvg(marginalRes, spec.depVar);
      if (svg) {
        blocks.push({
          id: "chart_dynamic_irf",
          type: "chart",
          title: "Dynamic Cumulative Marginal Effect Path",
          renderType: "svg",
          svg,
          footnotes: ["Note. Cumulative response of Y over horizon h following a 1-unit permanent change in X."]
        });
      }
    }

    if (opt.plotResidFitted) {
      const svg = buildGmmResidVsFittedSvg(fit);
      if (svg) {
        blocks.push({
          id: "chart_gmm_resid_fitted",
          type: "chart",
          title: "GMM Idiosyncratic Level Residuals vs. Fitted Values",
          renderType: "svg",
          svg,
          footnotes: ["Note. Dashed horizontal lines denote 0 and ±2 SD."]
        });
      }
    }

    if (opt.plotQQHist) {
      const svg = buildGmmQQAndHistSvg(fit);
      if (svg) {
        blocks.push({
          id: "chart_gmm_qq_hist",
          type: "chart",
          title: "Standardized GMM Residual Normality Diagnostics",
          renderType: "svg",
          svg,
          footnotes: ["Note. Computed on entity-demeaned level residuals from the estimated GMM model."]
        });
      }
    }

    return {
      title: `Dynamic Panel GMM — ${spec.depVar}`,
      subtitle: `${formatMethodName(fit.spec.method)} | ${formatStepName(fit.spec.step)} | ${
        fit.spec.transform === DYNAMIC_TRANSFORMS.FOD ? "FOD" : "FD"
      }`,
      meta: {
        nUsed: summary.nObs,
        nExcluded: Math.max(0, panelData.totalRows - summary.nObs)
      },
      blocks
    };
  }
};
