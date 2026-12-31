/**
 * js/modules/panel/staticPanel.js
 * Static Panel Data Regression Module for SAT (Statistikian Analytic Tools)
 *
 * Engine : js-worker (100% Vanilla JS, Web Worker, Zero WebR)
 * UI     : Custom Panel (Checkbox-First Available Variables + Color-Coded Scale Badges
 *          + Context-Aware Adaptive Estimator & VCE Controls)
 * Policy : Pure APA statistical output tables, matrices, SVG charts & technical notices.
 *          Default checked options strictly follow SPSS/JASP baseline conventions.
 */

import {
  PANEL_CONTRAST_SCHEMES,
  preparePanelDataset,
  computePanelSummaryStats
} from "./panelData.js";

import { PANEL_VCE_TYPES } from "./panelVce.js";

import {
  fitPooledOls,
  fitFixedEffects,
  fitRandomEffects,
  fitBetweenEffects,
  fitFirstDifferences,
  fitCreMundlak,
  fitPanelComparisonSuite
} from "./panelCoreEstimators.js";

import {
  fitPanelFgls,
  fitPanelPcse,
  fitFamaMacBeth
} from "./panelAdvancedEstimators.js";

import {
  computeChowRedundantFeTest,
  computeRandomEffectsLmTests,
  computeHausmanTests,
  computeSlopeHomogeneityTest,
  computePanelMulticollinearity,
  computeHeteroskedasticityDiagnostics,
  computeSerialCorrelationDiagnostics,
  computeCsdDiagnostics,
  computeResidualNormality,
  computePanelRamseyReset,
  computePanelCasewiseOutliers
} from "./panelDiagnostics.js";

import {
  buildSpaghettiTrajectorySvg,
  buildFeCaterpillarSvg,
  buildCoefForestPlotSvg,
  buildResidVsFittedSvg,
  buildQQAndHistSvg
} from "./panelPlots.js";

/* ============================================================================
 * 1. MODULE-LEVEL TRANSIENT UI STATE & CONSTANTS
 * ========================================================================== */

const uiState = {
  selectedAvail: new Set(),
  availScrollTop: 0,
  interVarA: "",
  interVarB: ""
};

const ESTIMATOR_CHOICES = [
  { value: "fe", label: "Fixed Effects (Within / FEM)" },
  { value: "re", label: "Random Effects (GLS / MLE / REM)" },
  { value: "pooled", label: "Pooled OLS (Common Effect / CEM)" },
  { value: "cre", label: "Correlated Random Effects (Mundlak-Allison)" },
  { value: "be", label: "Between Effects (BE)" },
  { value: "fd", label: "First Differences (FD)" },
  { value: "fgls", label: "Feasible GLS (FGLS / xtgls)" },
  { value: "pcse", label: "Panel-Corrected SE (Beck-Katz / xtpcse)" },
  { value: "fmb", label: "Fama-MacBeth Two-Step (xtfmb)" }
];

const PANEL_EFFECT_CHOICES = [
  { value: "individual", label: "One-Way Entity (Individual)" },
  { value: "time", label: "One-Way Time (Period)" },
  { value: "twoways", label: "Two-Way (Entity & Time)" }
];

const REM_METHOD_CHOICES = [
  { value: "swar", label: "Swamy-Arora (STATA/R/EViews Default)" },
  { value: "amemiya", label: "Amemiya (Wansbeek-Kapteyn)" },
  { value: "walhus", label: "Wallace-Hussain" },
  { value: "nerlove", label: "Nerlove" },
  { value: "mle", label: "Profile MLE (xtreg, mle / Mixed ML)" }
];

const INFERENCE_CHOICES = [
  { value: "auto", label: "Estimator Standard (t/F or z/Chi2)" },
  { value: "small", label: "Finite-Sample (t / F)" },
  { value: "asymptotic", label: "Asymptotic (z / Chi2)" }
];

/* ============================================================================
 * 2. CUSTOM PANEL UI HELPERS (BADGES & SLOT RENDERERS)
 * ========================================================================== */

function getScaleBadgeMeta(v) {
  if (!v) return { text: "Scale", bg: "#dbeafe", fg: "#1d4ed8", border: "#93c5fd" };
  if (v.measure === "ordinal") {
    return { text: "Ord", bg: "#ede9fe", fg: "#6d28d9", border: "#c4b5fd" };
  }
  if (v.measure === "nominal") {
    if (Number(v.uniqueCount) > 2) {
      return { text: "Mult", bg: "#fef3c7", fg: "#b45309", border: "#fcd34d" };
    }
    return { text: "Nom", bg: "#dcfce7", fg: "#15803d", border: "#86efac" };
  }
  return { text: "Scale", bg: "#dbeafe", fg: "#1d4ed8", border: "#93c5fd" };
}

function createBadgeEl(v) {
  const b = getScaleBadgeMeta(v);
  const span = document.createElement("span");
  span.textContent = b.text;
  span.style.cssText =
    `display:inline-block;padding:1px 5px;font-size:10px;font-weight:600;border-radius:4px;` +
    `background:${b.bg};color:${b.fg};border:1px solid ${b.border};flex-shrink:0;line-height:1.3;`;
  return span;
}

function ensureCustomDefaults(custom) {
  const c = custom || {};
  return {
    entityVar: c.entityVar || null,
    timeVar: c.timeVar || null,
    depVar: c.depVar || null,
    covariates: Array.isArray(c.covariates) ? c.covariates : [],
    factors: Array.isArray(c.factors) ? c.factors : [],
    interactions: Array.isArray(c.interactions) ? c.interactions : [],
    weightVar: c.weightVar || null,

    estimator: c.estimator || "fe",
    effect: c.effect || "individual",
    remMethod: c.remMethod || "swar",
    includeIntercept: c.includeIntercept !== undefined ? Boolean(c.includeIntercept) : true,
    factorContrast: c.factorContrast || "indicator_last",

    vceType: c.vceType || "conventional",
    maxLag: c.maxLag !== undefined ? c.maxLag : "",
    inferenceMode: c.inferenceMode || "auto",

    fdIncludeIntercept: Boolean(c.fdIncludeIntercept),
    fdAllowGaps: Boolean(c.fdAllowGaps),

    fglsPanels: c.fglsPanels || "heteroskedastic",
    fglsCorr: c.fglsCorr || "independent",
    fglsIterative: Boolean(c.fglsIterative),

    pcseCorr: c.pcseCorr || "independent",
    pcseSigmaMode: c.pcseSigmaMode || "pairwise",
    pcseNmk: Boolean(c.pcseNmk),

    fmUseNeweyWest: Boolean(c.fmUseNeweyWest),
    fmLag: c.fmLag !== undefined ? c.fmLag : ""
  };
}

function makeSelectControl(labelText, choices, currentValue, onChange) {
  const wrap = document.createElement("div");
  wrap.style.cssText = "display:flex;flex-direction:column;gap:3px;min-width:0;";

  const lbl = document.createElement("label");
  lbl.textContent = labelText;
  lbl.style.cssText = "font-size:11.5px;font-weight:600;color:#334155;";

  const sel = document.createElement("select");
  sel.style.cssText =
    "width:100%;max-width:100%;min-width:0;padding:5px 7px;font-size:12px;" +
    "border:1px solid #cbd5e1;border-radius:5px;background:#fff;color:#0f172a;";
  for (const ch of choices) {
    const opt = document.createElement("option");
    opt.value = ch.value;
    opt.textContent = ch.label;
    if (ch.value === currentValue) opt.selected = true;
    sel.appendChild(opt);
  }
  sel.addEventListener("change", () => onChange(sel.value));
  wrap.appendChild(lbl);
  wrap.appendChild(sel);
  return wrap;
}

function makeCheckboxControl(labelText, checked, onChange) {
  const lbl = document.createElement("label");
  lbl.style.cssText =
    "display:flex;align-items:center;gap:6px;font-size:12px;color:#334155;cursor:pointer;user-select:none;";
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.checked = Boolean(checked);
  cb.addEventListener("change", () => onChange(cb.checked));
  const txt = document.createElement("span");
  txt.textContent = labelText;
  lbl.appendChild(cb);
  lbl.appendChild(txt);
  return lbl;
}

function makeTextNumberControl(labelText, placeholder, value, onChange) {
  const wrap = document.createElement("div");
  wrap.style.cssText = "display:flex;flex-direction:column;gap:3px;min-width:0;";
  const lbl = document.createElement("label");
  lbl.textContent = labelText;
  lbl.style.cssText = "font-size:11.5px;font-weight:600;color:#334155;";
  const inp = document.createElement("input");
  inp.type = "number";
  inp.min = "0";
  inp.max = "24";
  inp.step = "1";
  inp.placeholder = placeholder;
  inp.value = value === null || value === undefined ? "" : String(value);
  inp.style.cssText =
    "width:100%;box-sizing:border-box;padding:5px 7px;font-size:12px;" +
    "border:1px solid #cbd5e1;border-radius:5px;background:#fff;color:#0f172a;";
  inp.addEventListener("change", () => onChange(inp.value.trim()));
  wrap.appendChild(lbl);
  wrap.appendChild(inp);
  return wrap;
}

/* ============================================================================
 * 3. OUTPUT TABLE & BLOCK FORMATTERS (APA STANDARD)
 * ========================================================================== */

function formatNumPlain(val, dec = 3) {
  return Number.isFinite(val) ? val.toFixed(dec) : "—";
}

function resolveSmallSample(estimator, inferenceMode) {
  if (inferenceMode === "small") return true;
  if (inferenceMode === "asymptotic") return false;
  return ["pooled", "fe", "be", "fd", "fmb"].includes(estimator);
}

function buildStructureTableBlock(panel) {
  const s = panel.structure;
  const rows = [
    { metric: "Entity Identifier (Cross-Section)", value: panel.entityVar },
    { metric: "Time Identifier (Period)", value: panel.timeVar },
    {
      metric: "Panel Balance",
      value: s.isStronglyBalanced
        ? "Strongly Balanced"
        : s.isBalanced
        ? "Balanced (with time gaps)"
        : "Unbalanced"
    },
    {
      metric: "Observations Used (N)",
      value: `${s.N}${s.nExcluded > 0 ? ` (${s.nExcluded} excluded)` : ""}`
    },
    { metric: "Entities (n / G)", value: String(s.nEntities) },
    { metric: "Time Periods (T)", value: String(s.nTimes) },
    {
      metric: "Periods per Entity (Min / Avg / Median / Max)",
      value: `${s.TMin} / ${s.TAvg.toFixed(2)} / ${s.TMedian.toFixed(1)} / ${s.TMax}`
    },
    {
      metric: "Entities per Period (Min / Avg / Max)",
      value: `${s.NMin} / ${s.NAvg.toFixed(2)} / ${s.NMax}`
    },
    { metric: "Singleton Entities (T_i = 1)", value: String(s.nSingletons) },
    {
      metric: "Detected Time Gaps",
      value: s.totalGaps > 0 ? `${s.totalGaps} gap(s) across ${s.entitiesWithGaps} entity(ies)` : "None"
    }
  ];
  if (s.nConnectedComponents > 1) {
    rows.push({
      metric: "Entity-Time Connected Components",
      value: `${s.nConnectedComponents} (Two-Way FE df adjusted)`
    });
  }
  if (s.isWeighted) {
    rows.push({
      metric: "Analytical Weight Variable",
      value: `${s.weightVar} (normalized to sum = N)`
    });
  }

  return {
    id: "tbl_panel_structure",
    type: "table",
    title: "Panel Structure Summary",
    columns: [
      { key: "metric", label: "Property", align: "left", format: "text" },
      { key: "value", label: "Value", align: "right", format: "text" }
    ],
    rows,
    footnotes: [
      `Note. Harmonic mean T = ${s.harmonicT.toFixed(2)}.` +
        (s.timeStep !== null ? ` Inferred numeric time step = ${s.timeStep}.` : "")
    ]
  };
}

function buildXtsumTableBlock(xtsumRows) {
  const flatRows = [];
  for (const item of xtsumRows) {
    flatRows.push({
      variable: item.variable,
      decomp: "Overall",
      mean: item.overall.mean,
      sd: item.overall.sd,
      min: item.overall.min,
      max: item.overall.max,
      obs: `N = ${item.overall.n}`
    });
    flatRows.push({
      variable: "",
      decomp: "Between",
      mean: item.between.mean,
      sd: item.between.sd,
      min: item.between.min,
      max: item.between.max,
      obs: `n = ${item.between.n}`
    });
    flatRows.push({
      variable: "",
      decomp: item.isTimeInvariant ? "Within (Time-Invariant)" : "Within",
      mean: item.within.mean,
      sd: item.within.sd,
      min: item.within.min,
      max: item.within.max,
      obs: `T-bar = ${item.within.tBar.toFixed(2)}`
    });
  }

  return {
    id: "tbl_panel_xtsum",
    type: "table",
    title: "Panel Variance Decomposition (xtsum)",
    columns: [
      { key: "variable", label: "Variable", align: "left", format: "text" },
      { key: "decomp", label: "Component", align: "left", format: "text" },
      { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
      { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
      { key: "min", label: "Min", align: "right", format: "number", decimals: 3 },
      { key: "max", label: "Max", align: "right", format: "number", decimals: 3 },
      { key: "obs", label: "Observations", align: "right", format: "text" }
    ],
    rows: flatRows,
    footnotes: [
      "Note. Within values are centered around the overall mean (x_it - x_i. + x_..), matching STATA xtsum."
    ]
  };
}

function buildModelFitBlock(model, showInfoCriteria) {
  const f = model.fit || {};
  const jt = model.jointTest || {};
  const rows = [
    { metric: "Estimator", value: model.estimatorLabel },
    { metric: "Covariance Matrix (VCE)", value: model.vce?.vceLabel || "Conventional" },
    { metric: "Observations (N)", value: String(model.N) }
  ];

  if (model.estimator === "be") {
    rows.push({ metric: "Groups Used in Between Regression", value: String(model.nGroupsUsed) });
  }
  if (model.estimator === "fmb") {
    rows.push({
      metric: "Estimable Time Periods (T_valid)",
      value: `${model.TValid} (avg ${model.avgEntitiesPerPeriod.toFixed(1)} entities/period)`
    });
  }
  if (model.dfAbsorbed > 0) {
    rows.push({ metric: "Absorbed Fixed Effects df", value: String(model.dfAbsorbed) });
  }
  rows.push({ metric: "Residual Degrees of Freedom", value: String(model.dfResid) });

  // R-squared decomposition
  if (Number.isFinite(f.r2Within)) {
    rows.push({ metric: "R-Squared (Within)", value: formatNumPlain(f.r2Within, 4) });
  }
  if (model.estimator === "fe" && Number.isFinite(f.adjR2Within)) {
    rows.push({ metric: "Adjusted R-Squared (Within)", value: formatNumPlain(f.adjR2Within, 4) });
  }
  if (Number.isFinite(f.r2Between)) {
    rows.push({ metric: "R-Squared (Between)", value: formatNumPlain(f.r2Between, 4) });
  }
  if (Number.isFinite(f.r2Overall)) {
    rows.push({ metric: "R-Squared (Overall)", value: formatNumPlain(f.r2Overall, 4) });
  }
  if (model.estimator === "fe" && Number.isFinite(f.r2Lsdv)) {
    rows.push({ metric: "LSDV R-Squared (incl. Fixed Effects)", value: formatNumPlain(f.r2Lsdv, 4) });
    rows.push({ metric: "Adjusted LSDV R-Squared", value: formatNumPlain(f.adjR2Lsdv, 4) });
  } else if (model.estimator === "re" || model.estimator === "cre") {
    rows.push({ metric: "GLS R-Squared (Quasi-Demeaned)", value: formatNumPlain(f.r2, 4) });
    if (Number.isFinite(f.adjR2)) {
      rows.push({ metric: "Adjusted GLS R-Squared", value: formatNumPlain(f.adjR2, 4) });
    }
  } else if (model.estimator === "fmb") {
    rows.push({ metric: "Average Cross-Sectional R-Squared", value: formatNumPlain(f.r2, 4) });
  } else if (model.estimator === "pcse" && model.pcseCorr !== "independent") {
    rows.push({ metric: "Prais-Winsten R-Squared", value: formatNumPlain(f.r2, 4) });
    if (Number.isFinite(f.adjR2)) {
      rows.push({ metric: "Adjusted Prais-Winsten R-Squared", value: formatNumPlain(f.adjR2, 4) });
    }
  } else if (Number.isFinite(f.adjR2)) {
    rows.push({ metric: "Adjusted R-Squared", value: formatNumPlain(f.adjR2, 4) });
  }

  // Distinct, unambiguous RMSE / sigma_e labels per estimator family
  if (model.estimator === "re" || model.estimator === "cre") {
    if (Number.isFinite(f.rmse)) {
      rows.push({ metric: "GLS Root MSE", value: formatNumPlain(f.rmse, 4) });
    }
    if (Number.isFinite(f.sigmaE)) {
      rows.push({ metric: "Idiosyncratic SD (sigma_e)", value: formatNumPlain(f.sigmaE, 4) });
    }
  } else if (model.estimator === "pcse" && model.pcseCorr !== "independent") {
    if (Number.isFinite(f.rmse)) {
      rows.push({ metric: "Transformed Root MSE", value: formatNumPlain(f.rmse, 4) });
    }
    if (Number.isFinite(f.sigmaE)) {
      rows.push({ metric: "Raw-Level Root MSE (sigma_e)", value: formatNumPlain(f.sigmaE, 4) });
    }
  } else if (Number.isFinite(f.rmse)) {
    rows.push({ metric: "Root MSE (sigma_e)", value: formatNumPlain(f.rmse, 4) });
  }

  if (model.estimator === "fe") {
    if (Number.isFinite(f.sigmaU)) {
      rows.push({ metric: "SD of Fixed Effects (sigma_u)", value: formatNumPlain(f.sigmaU, 4) });
    }
    if (Number.isFinite(f.rho)) {
      rows.push({ metric: "Intraclass Variance Share (rho)", value: formatNumPlain(f.rho, 4) });
    }
    if (Number.isFinite(f.corrUXb)) {
      rows.push({ metric: "Corr(u_i, Xb)", value: formatNumPlain(f.corrUXb, 4) });
    }
  }
  if ((model.estimator === "fgls" || model.estimator === "pcse") && model.rhoCommon !== 0) {
    rows.push({
      metric:
        model.fglsCorr === "psar1" || model.pcseCorr === "psar1"
          ? "Estimated AR(1) Rho (Mean Across Entities)"
          : "Estimated Common AR(1) Rho",
      value: formatNumPlain(model.rhoCommon, 4)
    });
  }

  if (jt.valid) {
    const statLabel =
      jt.statType === "F"
        ? `Joint Model Test F(${jt.df1}, ${jt.df2})`
        : `Joint Wald Test Chi2(${jt.df1})`;
    const pTxt = jt.pValue < 0.001 ? "< .001" : jt.pValue.toFixed(4);
    rows.push({
      metric: statLabel,
      value: `${formatNumPlain(jt.statistic, 3)} (p = ${pTxt})`
    });
  }

  if (showInfoCriteria && Number.isFinite(f.logLik)) {
    rows.push({ metric: "Log-Likelihood", value: formatNumPlain(f.logLik, 3) });
    rows.push({ metric: "AIC", value: formatNumPlain(f.aic, 3) });
    rows.push({ metric: "BIC", value: formatNumPlain(f.bic, 3) });
  }

  const footnotes = [];
  if (model.vce?.lagUsed !== null && model.vce?.lagUsed !== undefined && model.vce.lagUsed > 0) {
    footnotes.push(`Note. Bartlett kernel bandwidth lag = ${model.vce.lagUsed}.`);
  }
  if (model.estimator === "fgls" && model.fglsIterative) {
    footnotes.push(
      `Note. Iterated FGLS executed ${model.iterationsRun} iteration(s) (${model.converged ? "converged" : "max iterations reached"}).`
    );
  }
  if (model.estimator === "cre" && model.mundlakTest?.valid) {
    const mt = model.mundlakTest;
    const mp = mt.pValue < 0.001 ? "< .001" : mt.pValue.toFixed(4);
    footnotes.push(
      `Note. Joint Mundlak test of entity means = 0: ${mt.statType}(${mt.df1}${mt.df2 ? `, ${mt.df2}` : ""}) = ${mt.statistic.toFixed(3)}, p = ${mp}.`
    );
  }

  return {
    id: "tbl_model_fit",
    type: "table",
    title: "Model Fit Summary",
    columns: [
      { key: "metric", label: "Statistic", align: "left", format: "text" },
      { key: "value", label: "Value", align: "right", format: "text" }
    ],
    rows,
    footnotes
  };
}

function buildParametersTableBlock(model, { showCi, ciLevel, showStdBeta }) {
  const statColLabel = model.vce?.useT ? "t" : "z";
  const columns = [
    { key: "term", label: "Predictor", align: "left", format: "text" },
    { key: "estimate", label: "B", align: "right", format: "number", decimals: 4 },
    { key: "se", label: "SE", align: "right", format: "number", decimals: 4 }
  ];

  if (showStdBeta) {
    columns.push({ key: "stdBeta", label: "Beta", align: "right", format: "number", decimals: 3 });
  }

  columns.push(
    { key: "stat", label: statColLabel, align: "right", format: "number", decimals: 3 },
    { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
  );

  if (showCi) {
    columns.push(
      { key: "ciLo", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 4 },
      { key: "ciHi", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 4 }
    );
  }

  const rows = (model.parameters || []).map((p) => {
    if (p.omitted) {
      return {
        term: `${p.label} [${p.omittedReason || "Omitted"}]`,
        estimate: null,
        se: null,
        stdBeta: null,
        stat: null,
        p: null,
        ciLo: null,
        ciHi: null
      };
    }
    return {
      term: p.label,
      estimate: p.estimate,
      se: p.se,
      stdBeta: Number.isFinite(p.stdBeta) ? p.stdBeta : null,
      stat: p.stat,
      p: p.pValue,
      ciLo: p.ciLower,
      ciHi: p.ciUpper
    };
  });

  const footnotes = [
    `Note. Standard errors computed via ${model.vce?.vceLabel || "Conventional VCE"}` +
      (model.vce?.useT ? ` (t-distribution, df = ${model.vce.dfInference}).` : " (asymptotic normal z-distribution).")
  ];
  if (model.estimator === "fe") {
    footnotes.push(
      "Note. (Intercept) reports the average fixed-effect grand intercept matching STATA xtreg, fe."
    );
  }

  return {
    id: "tbl_parameters",
    type: "table",
    title: `Parameter Estimates (${model.estimatorLabel})`,
    columns,
    rows,
    footnotes
  };
}

function buildVarianceComponentsBlock(model) {
  const vc = model.varianceComponents;
  if (!vc) return null;

  const rows = [];
  if (model.effect === "individual" || model.effect === "twoways") {
    rows.push({
      component: "Entity Random Effect (u_i)",
      sd: vc.sigmaU,
      variance: vc.sigmaU2,
      share: vc.rhoEntity * 100
    });
  }
  if (model.effect === "time" || model.effect === "twoways") {
    rows.push({
      component: "Period Random Effect (lambda_t)",
      sd: vc.sigmaTime,
      variance: vc.sigmaTime2,
      share: vc.rhoTime * 100
    });
  }
  rows.push({
    component: "Idiosyncratic Error (e_it)",
    sd: vc.sigmaE,
    variance: vc.sigmaE2,
    share: vc.rhoIdios * 100
  });

  const footnotes = [];
  if (vc.theta) {
    if (model.effect === "twoways") {
      footnotes.push(
        `Note. Quasi-demeaning theta ranges — Entity: [${vc.theta.entityMin.toFixed(4)}, ${vc.theta.entityMax.toFixed(4)}]; Period: [${vc.theta.timeMin.toFixed(4)}, ${vc.theta.timeMax.toFixed(4)}]` +
          (Number.isFinite(vc.theta.globalMin)
            ? `; Total: [${vc.theta.globalMin.toFixed(4)}, ${vc.theta.globalMax.toFixed(4)}].`
            : ".")
      );
    } else {
      footnotes.push(
        `Note. Quasi-demeaning theta (min / median / max) = ${vc.theta.min.toFixed(4)} / ${vc.theta.median.toFixed(4)} / ${vc.theta.max.toFixed(4)}.`
      );
    }
  }
  if (vc.lrTestSigmaU) {
    const pTxt = vc.lrTestSigmaU.pValue < 0.001 ? "< .001" : vc.lrTestSigmaU.pValue.toFixed(4);
    footnotes.push(
      `Note. Boundary LR test H0: sigma_u = 0: chibar2(01) = ${vc.lrTestSigmaU.statistic.toFixed(3)}, p = ${pTxt}.`
    );
  }

  return {
    id: "tbl_var_components",
    type: "table",
    title: "Random Effects Variance Components",
    columns: [
      { key: "component", label: "Component", align: "left", format: "text" },
      { key: "sd", label: "SD (sigma)", align: "right", format: "number", decimals: 4 },
      { key: "variance", label: "Variance (sigma^2)", align: "right", format: "number", decimals: 4 },
      { key: "share", label: "Share (%)", align: "right", format: "number", decimals: 2 }
    ],
    rows,
    footnotes
  };
}

function buildTypeIIIBlock(model) {
  if (!Array.isArray(model.typeIII) || model.typeIII.length === 0) return null;
  const useF = model.typeIII[0].statType === "F";
  const columns = [
    { key: "term", label: "Model Term", align: "left", format: "text" },
    { key: "df1", label: "df1", align: "right", format: "integer" }
  ];
  if (useF) {
    columns.push({ key: "df2", label: "df2", align: "right", format: "integer" });
  }
  columns.push(
    { key: "stat", label: useF ? "F" : "Wald Chi2", align: "right", format: "number", decimals: 3 },
    { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
  );

  const rows = model.typeIII.map((r) => ({
    term: r.omitted ? `${r.term} [Omitted]` : r.term,
    df1: r.omitted ? null : r.df1,
    df2: r.omitted ? null : r.df2,
    stat: r.omitted ? null : r.statistic,
    p: r.omitted ? null : r.pValue
  }));

  return {
    id: "tbl_type3_tests",
    type: "table",
    title: "Tests of Model Effects (Type III Joint Wald)",
    columns,
    rows,
    footnotes: [
      `Note. Joint Wald tests evaluated under ${model.vce?.vceLabel || "active VCE"}.`
    ]
  };
}

function buildFixedEffectsTables(feModel, panel) {
  const blocks = [];
  if (!feModel?.fixedEffects) return blocks;
  const MAX_SHOW = 100;

  const pushDimTable = (id, title, dimLabel, list) => {
    if (!Array.isArray(list) || list.length === 0) return;
    const shown = list.slice(0, MAX_SHOW);
    const rows = shown.map((item) => ({
      idLabel: item.label,
      nObs: item.nObs,
      effect: item.effect,
      level: item.level,
      se: item.se
    }));
    const footnotes = [
      "Note. Deviation sums to zero (weighted by observations); Level = Grand Intercept + Deviation."
    ];
    if (list.length > MAX_SHOW) {
      footnotes.push(`Note. Display truncated to first ${MAX_SHOW} of ${list.length} groups.`);
    }
    blocks.push({
      id,
      type: "table",
      title,
      columns: [
        { key: "idLabel", label: dimLabel, align: "left", format: "text" },
        { key: "nObs", label: "Obs", align: "right", format: "integer" },
        { key: "effect", label: "Deviation", align: "right", format: "number", decimals: 4 },
        { key: "level", label: "Level Intercept", align: "right", format: "number", decimals: 4 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 4 }
      ],
      rows,
      footnotes
    });
  };

  if (feModel.fixedEffects.entity) {
    pushDimTable(
      "tbl_fe_entity",
      `Entity Fixed Effects (${panel.entityVar})`,
      panel.entityVar,
      feModel.fixedEffects.entity
    );
  }
  if (feModel.fixedEffects.time) {
    pushDimTable(
      "tbl_fe_time",
      `Period Fixed Effects (${panel.timeVar})`,
      panel.timeVar,
      feModel.fixedEffects.time
    );
  }
  return blocks;
}

function buildComparisonTableBlock(suite) {
  const fmtCell = (p) => {
    if (!p || p.omitted || !Number.isFinite(p.estimate)) return "—";
    const stars =
      p.pValue < 0.001 ? "***" : p.pValue < 0.01 ? "**" : p.pValue < 0.05 ? "*" : "";
    return `${p.estimate.toFixed(4)}${stars} (${p.se.toFixed(4)})`;
  };

  const rows = suite.alignedRows.map((r) => ({
    term: r.label,
    cem: fmtCell(r.cem),
    fem: fmtCell(r.fem),
    rem: fmtCell(r.rem)
  }));

  const metricRow = (label, fn) => ({
    term: label,
    cem: suite.cem && !suite.cem.error ? fn(suite.cem) : "—",
    fem: suite.fem && !suite.fem.error ? fn(suite.fem) : "—",
    rem: suite.rem && !suite.rem.error ? fn(suite.rem) : "—"
  });

  rows.push(
    metricRow("R-Squared (Within)", (m) => formatNumPlain(m.fit?.r2Within, 4)),
    metricRow("R-Squared (Between)", (m) => formatNumPlain(m.fit?.r2Between, 4)),
    metricRow("R-Squared (Overall)", (m) => formatNumPlain(m.fit?.r2Overall, 4)),
    metricRow("Idiosyncratic SD (sigma_e)", (m) => formatNumPlain(m.fit?.sigmaE, 4)),
    metricRow("Observations (N)", (m) => String(m.N))
  );

  return {
    id: "tbl_cem_fem_rem_compare",
    type: "table",
    title: "Side-by-Side Comparison: Pooled OLS (CEM), Fixed Effects (FEM) & Random Effects (REM)",
    columns: [
      { key: "term", label: "Predictor / Fit Statistic", align: "left", format: "text" },
      { key: "cem", label: "Pooled OLS (CEM)", align: "right", format: "text" },
      { key: "fem", label: "Fixed Effects (FEM)", align: "right", format: "text" },
      { key: "rem", label: "Random Effects (REM)", align: "right", format: "text" }
    ],
    rows,
    footnotes: [
      "Note. Entries report B (SE). Significance markers: * p < .05, ** p < .01, *** p < .001."
    ]
  };
}

/* ============================================================================
 * 4. MODULE EXPORT CONTRACT
 * ========================================================================== */

export default {
  meta: {
    id: "static-panel",
    name: "Static Panel Data Regression",
    category: "panel",
    engine: "js-worker",
    requiresData: true,
    version: "1.0.0",
    customPanel: true
  },

  slots: [],

  options: [
    {
      group: "Output & Statistics",
      collapsed: false,
      items: [
        { id: "showStructure", type: "checkbox", label: "Panel structure summary", default: true },
        { id: "showModelFit", type: "checkbox", label: "Model fit & R-squared decomposition", default: true },
        { id: "showCi", type: "checkbox", label: "Confidence intervals", default: true },
        { id: "ciLevel", type: "number", label: "Confidence level (%)", default: 95, min: 50, max: 99.9, step: 0.5, dependsOn: "showCi" },
        { id: "showVarComp", type: "checkbox", label: "Variance components (REM / CRE)", default: true },
        { id: "showTypeIII", type: "checkbox", label: "Type III joint tests (when Factors/Interactions present)", default: true },
        { id: "compareSuite", type: "checkbox", label: "Compare CEM, FEM & REM side-by-side", default: false },
        { id: "showXtsum", type: "checkbox", label: "Panel variance decomposition (xtsum)", default: false },
        { id: "showFixedEffects", type: "checkbox", label: "Fixed effects estimates table (alpha_i / lambda_t)", default: false },
        { id: "showStdBeta", type: "checkbox", label: "Standardized coefficients (Beta)", default: false },
        { id: "showInfoCriteria", type: "checkbox", label: "Log-likelihood, AIC & BIC", default: false }
      ]
    },
    {
      group: "Model Specification Tests",
      collapsed: true,
      items: [
        { id: "testChow", type: "checkbox", label: "Redundant Fixed Effects / Chow test (F & LR)", default: false },
        { id: "testBpLm", type: "checkbox", label: "Random Effects LM tests (Breusch-Pagan, Honda, GHM)", default: false },
        { id: "testHausman", type: "checkbox", label: "Hausman test (Classic & Robust Mundlak-Wooldridge)", default: false },
        {
          id: "hausmanSigma",
          type: "select",
          label: "Classic Hausman variance scaling",
          default: "default",
          dependsOn: "testHausman",
          choices: [
            { value: "default", label: "Default (Separate Model MSE)" },
            { value: "sigmamore", label: "sigmamore (Use RE MSE — STATA)" },
            { value: "sigmaless", label: "sigmaless (Use FE MSE — STATA)" }
          ]
        },
        { id: "testSlopeHomog", type: "checkbox", label: "Slope homogeneity test (Pesaran-Yamagata Delta)", default: false }
      ]
    },
    {
      group: "Panel Diagnostic Tests",
      collapsed: true,
      items: [
        { id: "diagVif", type: "checkbox", label: "Multicollinearity (VIF, Tolerance & GVIF)", default: false },
        { id: "diagWithinVif", type: "checkbox", label: "Include Within-transformed VIF", default: false, dependsOn: "diagVif" },
        { id: "diagCorrMat", type: "checkbox", label: "Covariate correlation matrix (Pearson)", default: false },
        { id: "diagHetero", type: "checkbox", label: "Heteroskedasticity (Modified Wald xttest3, BP, White)", default: false },
        { id: "diagSerial", type: "checkbox", label: "Serial correlation (Wooldridge xtserial, BG LM, DW, LBI)", default: false },
        { id: "bgOrder", type: "number", label: "Breusch-Godfrey lag order", default: 1, min: 1, max: 4, step: 1, dependsOn: "diagSerial" },
        { id: "diagCsd", type: "checkbox", label: "Cross-sectional dependence (Pesaran CD, BP LM, Scaled LM)", default: false },
        { id: "diagNormality", type: "checkbox", label: "Residual normality (Shapiro-Wilk & Jarque-Bera)", default: false },
        { id: "diagReset", type: "checkbox", label: "Functional form (Ramsey RESET)", default: false },
        { id: "diagOutliers", type: "checkbox", label: "Casewise residual outliers", default: false },
        { id: "outlierThreshold", type: "number", label: "Outlier |Z| threshold", default: 3, min: 2, max: 5, step: 0.5, dependsOn: "diagOutliers" }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        { id: "plotSpaghetti", type: "checkbox", label: "Entity trajectory (spaghetti) plot", default: false },
        { id: "plotFeCaterpillar", type: "checkbox", label: "Fixed effects caterpillar plot (FE only)", default: false },
        { id: "plotForest", type: "checkbox", label: "Coefficient forest plot", default: false },
        { id: "plotResidFitted", type: "checkbox", label: "Residuals vs. fitted values", default: false },
        { id: "plotQQHist", type: "checkbox", label: "Normal Q-Q & residual histogram", default: false }
      ]
    }
  ],

  /* --------------------------------------------------------------------------
   * Custom Panel Lifecycle Hooks
   * ------------------------------------------------------------------------ */

  getDefaultCustomConfig() {
    return ensureCustomDefaults({});
  },

  onVariableRenamed(config, oldName, newName) {
    const c = ensureCustomDefaults(config.custom);
    if (c.entityVar === oldName) c.entityVar = newName;
    if (c.timeVar === oldName) c.timeVar = newName;
    if (c.depVar === oldName) c.depVar = newName;
    if (c.weightVar === oldName) c.weightVar = newName;
    c.covariates = c.covariates.map((v) => (v === oldName ? newName : v));
    c.factors = c.factors.map((v) => (v === oldName ? newName : v));
    c.interactions = c.interactions.map((inter) =>
      inter
        .split("*")
        .map((p) => {
          const t = p.trim();
          return t === oldName ? newName : t;
        })
        .join(" * ")
    );
    config.custom = c;
  },

  onDataMutated(config, variables) {
    const c = ensureCustomDefaults(config.custom);
    const validNames = new Set((variables || []).map((v) => v.name));
    if (c.entityVar && !validNames.has(c.entityVar)) c.entityVar = null;
    if (c.timeVar && !validNames.has(c.timeVar)) c.timeVar = null;
    if (c.depVar && !validNames.has(c.depVar)) c.depVar = null;
    if (c.weightVar && !validNames.has(c.weightVar)) c.weightVar = null;
    c.covariates = c.covariates.filter((v) => validNames.has(v));
    c.factors = c.factors.filter((v) => validNames.has(v));
    const predSet = new Set([...c.covariates, ...c.factors]);
    c.interactions = c.interactions.filter((inter) =>
      inter
        .split("*")
        .map((p) => p.trim())
        .every((v) => predSet.has(v))
    );
    for (const v of Array.from(uiState.selectedAvail)) {
      if (!validNames.has(v)) uiState.selectedAvail.delete(v);
    }
    config.custom = c;
  },

  renderCustomPanel(mountEl, { config, variables, rerender, clearErrors }) {
    const c = ensureCustomDefaults(config.custom);
    config.custom = c;

    const varMap = new Map((variables || []).map((v) => [v.name, v]));
    const assigned = new Set(
      [c.entityVar, c.timeVar, c.depVar, c.weightVar, ...c.covariates, ...c.factors].filter(Boolean)
    );
    const availVars = (variables || []).filter((v) => !assigned.has(v.name));
    const availNames = new Set(availVars.map((v) => v.name));

    for (const selName of Array.from(uiState.selectedAvail)) {
      if (!availNames.has(selName)) uiState.selectedAvail.delete(selName);
    }

    const root = document.createElement("div");
    root.style.cssText = "display:flex;flex-direction:column;gap:12px;";

    const commit = () => {
      if (typeof clearErrors === "function") clearErrors();
      rerender();
    };

    /* --- SECTION 1: AVAILABLE VARIABLES (CHECKBOX-FIRST) --- */
    const availCard = document.createElement("div");
    availCard.style.cssText =
      "border:1px solid #e2e8f0;border-radius:6px;background:#f8fafc;padding:8px;";

    const availHdr = document.createElement("div");
    availHdr.style.cssText =
      "display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;";
    const availTitle = document.createElement("span");
    availTitle.textContent = "Available Variables";
    availTitle.style.cssText = "font-size:11.5px;font-weight:700;color:#334155;";

    const hdrRight = document.createElement("div");
    hdrRight.style.cssText = "display:flex;align-items:center;gap:6px;";
    const selCountSpan = document.createElement("span");
    selCountSpan.textContent = `${uiState.selectedAvail.size} selected`;
    selCountSpan.style.cssText = "font-size:11px;color:#475569;";

    const clearSelBtn = document.createElement("button");
    clearSelBtn.type = "button";
    clearSelBtn.textContent = "Clear";
    clearSelBtn.disabled = uiState.selectedAvail.size === 0;
    clearSelBtn.style.cssText =
      "font-size:10.5px;padding:2px 6px;border:1px solid #cbd5e1;border-radius:4px;" +
      "background:#fff;color:#334155;cursor:pointer;";
    clearSelBtn.addEventListener("click", () => {
      uiState.selectedAvail.clear();
      rerender();
    });
    hdrRight.appendChild(selCountSpan);
    hdrRight.appendChild(clearSelBtn);
    availHdr.appendChild(availTitle);
    availHdr.appendChild(hdrRight);
    availCard.appendChild(availHdr);

    const availList = document.createElement("div");
    availList.style.cssText =
      "max-height:145px;overflow-y:auto;background:#fff;border:1px solid #cbd5e1;" +
      "border-radius:5px;padding:4px;display:flex;flex-direction:column;gap:2px;";

    if (availVars.length === 0) {
      const empty = document.createElement("div");
      empty.textContent = "All variables assigned.";
      empty.style.cssText = "font-size:11.5px;color:#94a3b8;padding:6px;text-align:center;";
      availList.appendChild(empty);
    } else {
      for (const v of availVars) {
        const row = document.createElement("label");
        const isChecked = uiState.selectedAvail.has(v.name);
        row.style.cssText =
          `display:flex;align-items:center;gap:6px;padding:3px 5px;border-radius:4px;` +
          `cursor:pointer;font-size:12px;color:#0f172a;background:${isChecked ? "#eff6ff" : "transparent"};`;
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = isChecked;
        cb.addEventListener("change", () => {
          uiState.availScrollTop = availList.scrollTop;
          if (cb.checked) uiState.selectedAvail.add(v.name);
          else uiState.selectedAvail.delete(v.name);
          rerender();
        });
        const nameSpan = document.createElement("span");
        nameSpan.textContent = v.name;
        nameSpan.title = v.name;
        nameSpan.style.cssText =
          "flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
        row.appendChild(cb);
        row.appendChild(nameSpan);
        row.appendChild(createBadgeEl(v));
        availList.appendChild(row);
      }
    }

    availList.addEventListener("scroll", () => {
      uiState.availScrollTop = availList.scrollTop;
    });
    availCard.appendChild(availList);
    root.appendChild(availCard);

    /* --- SECTION 2: VARIABLE ASSIGNMENT SLOTS --- */
    const slotsWrap = document.createElement("div");
    slotsWrap.style.cssText = "display:flex;flex-direction:column;gap:8px;";

    const nSel = uiState.selectedAvail.size;
    const selectedList = () => Array.from(uiState.selectedAvail);

    const buildSlotCard = ({ title, required, multiple, values, onAdd, onRemove }) => {
      const card = document.createElement("div");
      card.style.cssText =
        "border:1px solid #e2e8f0;border-radius:6px;background:#fff;padding:7px 8px;";

      const hdr = document.createElement("div");
      hdr.style.cssText =
        "display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:5px;";

      const lbl = document.createElement("span");
      lbl.innerHTML = `${title}${required ? ' <span style="color:#dc2626;">*</span>' : ""}`;
      lbl.style.cssText = "font-size:11.5px;font-weight:600;color:#1e293b;";

      const addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.textContent = "+ Add";
      const canAdd = multiple ? nSel >= 1 : nSel === 1;
      addBtn.disabled = !canAdd;
      addBtn.style.cssText =
        `font-size:11px;font-weight:600;padding:2px 8px;border-radius:4px;border:1px solid ` +
        `${canAdd ? "#2563eb" : "#cbd5e1"};background:${canAdd ? "#eff6ff" : "#f8fafc"};` +
        `color:${canAdd ? "#1d4ed8" : "#94a3b8"};cursor:${canAdd ? "pointer" : "not-allowed"};`;
      addBtn.addEventListener("click", () => {
        uiState.availScrollTop = availList.scrollTop;
        onAdd(selectedList());
        uiState.selectedAvail.clear();
        commit();
      });

      hdr.appendChild(lbl);
      hdr.appendChild(addBtn);
      card.appendChild(hdr);

      const chipBox = document.createElement("div");
      chipBox.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;min-height:22px;";

      const arr = Array.isArray(values) ? values : values ? [values] : [];
      if (arr.length === 0) {
        const ph = document.createElement("span");
        ph.textContent = multiple
          ? "Check variables above and click + Add"
          : "Check 1 variable above and click + Add";
        ph.style.cssText = "font-size:11px;color:#94a3b8;font-style:italic;";
        chipBox.appendChild(ph);
      } else {
        for (const name of arr) {
          const vMeta = varMap.get(name);
          const chip = document.createElement("span");
          chip.style.cssText =
            "display:inline-flex;align-items:center;gap:4px;padding:2px 6px;" +
            "border-radius:4px;background:#f1f5f9;border:1px solid #cbd5e1;font-size:11.5px;color:#0f172a;max-width:100%;";
          const txt = document.createElement("span");
          txt.textContent = name;
          txt.style.cssText = "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
          chip.appendChild(txt);
          if (vMeta) chip.appendChild(createBadgeEl(vMeta));

          const rm = document.createElement("button");
          rm.type = "button";
          rm.textContent = "×";
          rm.title = `Remove ${name}`;
          rm.style.cssText =
            "border:none;background:none;color:#64748b;font-weight:700;cursor:pointer;padding:0 2px;font-size:13px;line-height:1;";
          rm.addEventListener("click", () => {
            onRemove(name);
            commit();
          });
          chip.appendChild(rm);
          chipBox.appendChild(chip);
        }
      }

      card.appendChild(chipBox);
      return card;
    };

    slotsWrap.appendChild(
      buildSlotCard({
        title: "Entity ID (Cross-Section)",
        required: true,
        multiple: false,
        values: c.entityVar,
        onAdd: (sel) => { c.entityVar = sel[0]; },
        onRemove: () => { c.entityVar = null; }
      })
    );
    slotsWrap.appendChild(
      buildSlotCard({
        title: "Time ID (Period)",
        required: true,
        multiple: false,
        values: c.timeVar,
        onAdd: (sel) => { c.timeVar = sel[0]; },
        onRemove: () => { c.timeVar = null; }
      })
    );
    slotsWrap.appendChild(
      buildSlotCard({
        title: "Dependent Variable (Y)",
        required: true,
        multiple: false,
        values: c.depVar,
        onAdd: (sel) => { c.depVar = sel[0]; },
        onRemove: () => { c.depVar = null; }
      })
    );
    slotsWrap.appendChild(
      buildSlotCard({
        title: "Covariates (X — Numeric)",
        required: false,
        multiple: true,
        values: c.covariates,
        onAdd: (sel) => {
          for (const v of sel) if (!c.covariates.includes(v)) c.covariates.push(v);
        },
        onRemove: (name) => {
          c.covariates = c.covariates.filter((v) => v !== name);
          c.interactions = c.interactions.filter(
            (inter) => !inter.split("*").map((s) => s.trim()).includes(name)
          );
        }
      })
    );
    slotsWrap.appendChild(
      buildSlotCard({
        title: "Factors (Categorical)",
        required: false,
        multiple: true,
        values: c.factors,
        onAdd: (sel) => {
          for (const v of sel) if (!c.factors.includes(v)) c.factors.push(v);
        },
        onRemove: (name) => {
          c.factors = c.factors.filter((v) => v !== name);
          c.interactions = c.interactions.filter(
            (inter) => !inter.split("*").map((s) => s.trim()).includes(name)
          );
        }
      })
    );
    slotsWrap.appendChild(
      buildSlotCard({
        title: "Weight (Analytical / WLS — Optional)",
        required: false,
        multiple: false,
        values: c.weightVar,
        onAdd: (sel) => { c.weightVar = sel[0]; },
        onRemove: () => { c.weightVar = null; }
      })
    );

    const allPredictors = [...c.covariates, ...c.factors];
    if (allPredictors.length >= 2) {
      const interCard = document.createElement("div");
      interCard.style.cssText =
        "border:1px solid #e2e8f0;border-radius:6px;background:#fff;padding:7px 8px;";

      const interTitle = document.createElement("div");
      interTitle.textContent = "Interaction Terms (Optional)";
      interTitle.style.cssText = "font-size:11.5px;font-weight:600;color:#1e293b;margin-bottom:5px;";
      interCard.appendChild(interTitle);

      if (!allPredictors.includes(uiState.interVarA)) uiState.interVarA = allPredictors[0];
      if (!allPredictors.includes(uiState.interVarB) || uiState.interVarB === uiState.interVarA) {
        uiState.interVarB = allPredictors.find((p) => p !== uiState.interVarA) || allPredictors[0];
      }

      const rowCtrl = document.createElement("div");
      rowCtrl.style.cssText = "display:flex;align-items:center;gap:4px;margin-bottom:6px;";

      const mkMiniSel = (curVal, onChg) => {
        const s = document.createElement("select");
        s.style.cssText =
          "flex:1;min-width:0;max-width:100%;padding:3px 5px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;";
        for (const p of allPredictors) {
          const o = document.createElement("option");
          o.value = p;
          o.textContent = p;
          if (p === curVal) o.selected = true;
          s.appendChild(o);
        }
        s.addEventListener("change", () => onChg(s.value));
        return s;
      };

      const selA = mkMiniSel(uiState.interVarA, (v) => { uiState.interVarA = v; });
      const multTxt = document.createElement("span");
      multTxt.textContent = "×";
      multTxt.style.cssText = "font-weight:700;color:#64748b;font-size:12px;";
      const selB = mkMiniSel(uiState.interVarB, (v) => { uiState.interVarB = v; });

      const addInterBtn = document.createElement("button");
      addInterBtn.type = "button";
      addInterBtn.textContent = "+";
      addInterBtn.title = "Add interaction term";
      addInterBtn.style.cssText =
        "padding:3px 8px;font-size:12px;font-weight:700;border:1px solid #2563eb;border-radius:4px;" +
        "background:#eff6ff;color:#1d4ed8;cursor:pointer;flex-shrink:0;";
      addInterBtn.addEventListener("click", () => {
        if (uiState.interVarA && uiState.interVarB && uiState.interVarA !== uiState.interVarB) {
          const term = `${uiState.interVarA} * ${uiState.interVarB}`;
          const rev = `${uiState.interVarB} * ${uiState.interVarA}`;
          if (!c.interactions.includes(term) && !c.interactions.includes(rev)) {
            c.interactions.push(term);
            commit();
          }
        }
      });

      rowCtrl.appendChild(selA);
      rowCtrl.appendChild(multTxt);
      rowCtrl.appendChild(selB);
      rowCtrl.appendChild(addInterBtn);
      interCard.appendChild(rowCtrl);

      if (c.interactions.length > 0) {
        const chipBox = document.createElement("div");
        chipBox.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;";
        for (const inter of c.interactions) {
          const chip = document.createElement("span");
          chip.style.cssText =
            "display:inline-flex;align-items:center;gap:4px;padding:2px 6px;border-radius:4px;" +
            "background:#f8fafc;border:1px solid #cbd5e1;font-size:11px;color:#0f172a;";
          const txt = document.createElement("span");
          txt.textContent = inter;
          const rm = document.createElement("button");
          rm.type = "button";
          rm.textContent = "×";
          rm.style.cssText =
            "border:none;background:none;color:#64748b;font-weight:700;cursor:pointer;padding:0 2px;font-size:12px;";
          rm.addEventListener("click", () => {
            c.interactions = c.interactions.filter((x) => x !== inter);
            commit();
          });
          chip.appendChild(txt);
          chip.appendChild(rm);
          chipBox.appendChild(chip);
        }
        interCard.appendChild(chipBox);
      }

      slotsWrap.appendChild(interCard);
    }

    root.appendChild(slotsWrap);

    /* --- SECTION 3: ADAPTIVE MODEL & VCE SPECIFICATION --- */
    const modelCard = document.createElement("div");
    modelCard.style.cssText =
      "border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;padding:9px;display:flex;flex-direction:column;gap:8px;";

    const modelHdr = document.createElement("div");
    modelHdr.textContent = "Model & Estimator Specification";
    modelHdr.style.cssText =
      "font-size:11.5px;font-weight:700;color:#1e293b;border-bottom:1px solid #e2e8f0;padding-bottom:4px;";
    modelCard.appendChild(modelHdr);

    modelCard.appendChild(
      makeSelectControl("Panel Estimator", ESTIMATOR_CHOICES, c.estimator, (val) => {
        c.estimator = val;
        commit();
      })
    );

    if (c.estimator === "fe" || c.estimator === "re") {
      modelCard.appendChild(
        makeSelectControl("Panel Effect Dimension", PANEL_EFFECT_CHOICES, c.effect, (val) => {
          c.effect = val;
          commit();
        })
      );
    } else if (c.estimator === "be") {
      modelCard.appendChild(
        makeSelectControl(
          "Between Aggregation Dimension",
          PANEL_EFFECT_CHOICES.slice(0, 2),
          c.effect === "time" ? "time" : "individual",
          (val) => {
            c.effect = val;
            commit();
          }
        )
      );
    }

    if (c.estimator === "re" || c.estimator === "cre") {
      const remChoices =
        c.estimator === "cre"
          ? REM_METHOD_CHOICES.filter((m) => m.value !== "mle")
          : REM_METHOD_CHOICES;
      const curRem =
        c.estimator === "cre" && c.remMethod === "mle" ? "swar" : c.remMethod;
      modelCard.appendChild(
        makeSelectControl("Random Effects Variance Estimator", remChoices, curRem, (val) => {
          c.remMethod = val;
          commit();
        })
      );
    }

    if (c.estimator === "fd") {
      modelCard.appendChild(
        makeCheckboxControl("Include intercept (linear time drift)", c.fdIncludeIntercept, (chk) => {
          c.fdIncludeIntercept = chk;
          commit();
        })
      );
      modelCard.appendChild(
        makeCheckboxControl("Difference across time gaps (allow non-consecutive)", c.fdAllowGaps, (chk) => {
          c.fdAllowGaps = chk;
          commit();
        })
      );
    }

    if (c.estimator === "fgls") {
      modelCard.appendChild(
        makeSelectControl(
          "Panel Error Structure (xtgls panels)",
          [
            { value: "heteroskedastic", label: "Panel-Level Heteroskedastic" },
            { value: "iid", label: "Homoskedastic (IID)" },
            { value: "correlated", label: "Cross-Sectionally Correlated (SUR / Parks)" }
          ],
          c.fglsPanels,
          (val) => {
            c.fglsPanels = val;
            commit();
          }
        )
      );
      modelCard.appendChild(
        makeSelectControl(
          "Autocorrelation Structure (xtgls corr)",
          [
            { value: "independent", label: "Independent (No AR1)" },
            { value: "ar1", label: "Common AR(1)" },
            { value: "psar1", label: "Panel-Specific AR(1)" }
          ],
          c.fglsCorr,
          (val) => {
            c.fglsCorr = val;
            commit();
          }
        )
      );
      modelCard.appendChild(
        makeCheckboxControl("Iterated FGLS (IGLS until convergence)", c.fglsIterative, (chk) => {
          c.fglsIterative = chk;
          commit();
        })
      );
    }

    if (c.estimator === "pcse") {
      modelCard.appendChild(
        makeSelectControl(
          "Autocorrelation Adjustment (xtpcse corr)",
          [
            { value: "independent", label: "OLS (No AR1)" },
            { value: "ar1", label: "Prais-Winsten Common AR(1)" },
            { value: "psar1", label: "Prais-Winsten Panel-Specific AR(1)" }
          ],
          c.pcseCorr,
          (val) => {
            c.pcseCorr = val;
            commit();
          }
        )
      );
      modelCard.appendChild(
        makeSelectControl(
          "Cross-Sectional Covariance Mode",
          [
            { value: "pairwise", label: "Pairwise (Unbalanced-Safe)" },
            { value: "casewise", label: "Casewise (Common Periods Only)" },
            { value: "hetonly", label: "Heteroskedastic Only (No Cross-Corr)" }
          ],
          c.pcseSigmaMode,
          (val) => {
            c.pcseSigmaMode = val;
            commit();
          }
        )
      );
      modelCard.appendChild(
        makeCheckboxControl("Apply N / (N - k) finite-sample scaling (nmk)", c.pcseNmk, (chk) => {
          c.pcseNmk = chk;
          commit();
        })
      );
    }

    if (c.estimator === "fmb") {
      modelCard.appendChild(
        makeCheckboxControl("Newey-West HAC standard errors across time", c.fmUseNeweyWest, (chk) => {
          c.fmUseNeweyWest = chk;
          commit();
        })
      );
      if (c.fmUseNeweyWest) {
        modelCard.appendChild(
          makeTextNumberControl("Newey-West lag (blank = auto)", "Auto (Bartlett)", c.fmLag, (val) => {
            c.fmLag = val;
            commit();
          })
        );
      }
    }

    if (["pooled", "fgls", "pcse", "fmb"].includes(c.estimator)) {
      modelCard.appendChild(
        makeCheckboxControl("Include intercept (constant)", c.includeIntercept, (chk) => {
          c.includeIntercept = chk;
          commit();
        })
      );
    }

    if (c.factors.length > 0) {
      modelCard.appendChild(
        makeSelectControl("Factor Contrast Coding (SPSS)", PANEL_CONTRAST_SCHEMES, c.factorContrast, (val) => {
          c.factorContrast = val;
          commit();
        })
      );
    }

    if (!["fgls", "pcse", "fmb"].includes(c.estimator)) {
      const vceChoices =
        c.estimator === "be"
          ? PANEL_VCE_TYPES.filter((v) => ["conventional", "hc0", "hc1", "hc2", "hc3"].includes(v.value))
          : PANEL_VCE_TYPES;
      const curVce = vceChoices.some((v) => v.value === c.vceType)
        ? c.vceType
        : "conventional";

      modelCard.appendChild(
        makeSelectControl("Standard Errors / VCE", vceChoices, curVce, (val) => {
          c.vceType = val;
          commit();
        })
      );

      if (curVce === "driscoll_kraay" || curVce === "hac_panel") {
        modelCard.appendChild(
          makeTextNumberControl("Kernel Lag Bandwidth (blank = auto)", "Auto (Bartlett)", c.maxLag, (val) => {
            c.maxLag = val;
            commit();
          })
        );
      }
    }

    modelCard.appendChild(
      makeSelectControl("Inference Distribution", INFERENCE_CHOICES, c.inferenceMode, (val) => {
        c.inferenceMode = val;
        commit();
      })
    );

    root.appendChild(modelCard);

    mountEl.innerHTML = "";
    mountEl.appendChild(root);

    availList.scrollTop = uiState.availScrollTop;
  },

  /* --------------------------------------------------------------------------
   * Validation
   * ------------------------------------------------------------------------ */

  validate(dataContext, config) {
    const c = ensureCustomDefaults(config.custom);
    const errors = [];
    const warnings = [];

    if (!c.entityVar) errors.push("Please assign an Entity ID (Cross-Section) variable.");
    if (!c.timeVar) errors.push("Please assign a Time ID (Period) variable.");
    if (!c.depVar) errors.push("Please assign a Dependent Variable (Y).");
    if (c.covariates.length === 0 && c.factors.length === 0) {
      errors.push("Please assign at least one predictor (Covariate or Factor).");
    }

    const roleMap = new Map();
    const registerRole = (varName, roleName) => {
      if (!varName) return;
      if (roleMap.has(varName)) {
        errors.push(`Variable "${varName}" cannot be assigned to both ${roleMap.get(varName)} and ${roleName}.`);
      } else {
        roleMap.set(varName, roleName);
      }
    };
    registerRole(c.entityVar, "Entity ID");
    registerRole(c.timeVar, "Time ID");
    registerRole(c.depVar, "Dependent Variable");
    registerRole(c.weightVar, "Weight");
    for (const v of c.covariates) registerRole(v, "Covariates");
    for (const v of c.factors) registerRole(v, "Factors");

    const checkNumeric = (varName, roleName) => {
      if (!varName) return;
      const meta = dataContext.getVariableMeta(varName);
      if (meta && meta.dataType !== "number") {
        errors.push(`${roleName} "${varName}" must be a numeric variable.`);
      }
    };
    checkNumeric(c.depVar, "Dependent Variable");
    checkNumeric(c.weightVar, "Weight Variable");
    for (const v of c.covariates) checkNumeric(v, "Covariate");

    if (c.weightVar && ["re", "cre", "fgls", "pcse", "fmb"].includes(c.estimator)) {
      warnings.push(
        `Analytical weights ("${c.weightVar}") are ignored by ${c.estimator.toUpperCase()} estimation.`
      );
    }

    return {
      valid: errors.length === 0,
      errors,
      warnings
    };
  },

  /* --------------------------------------------------------------------------
   * Main Execution (runs inside computeWorker.js via js-worker)
   * ------------------------------------------------------------------------ */

  async run(dataContext, config, runtime) {
    const c = ensureCustomDefaults(config.custom);
    const opts = config.options || {};
    const report = (msg) => {
      if (runtime && typeof runtime.reportProgress === "function") {
        runtime.reportProgress(msg);
      }
    };

    report("Indexing panel structure and assembling design matrix...");
    const panel = preparePanelDataset(dataContext, {
      entityVar: c.entityVar,
      timeVar: c.timeVar,
      depVar: c.depVar,
      covariates: c.covariates,
      factors: c.factors,
      interactions: c.interactions,
      weightVar: c.weightVar,
      factorContrast: c.factorContrast
    });

    if (panel.error) {
      return {
        title: "Static Panel Data Regression",
        subtitle: "Panel preparation error",
        meta: { nUsed: 0, nExcluded: dataContext.meta?.rowCount || 0 },
        blocks: [
          {
            id: "notice_panel_error",
            type: "notice",
            level: "error",
            message: panel.error
          }
        ]
      };
    }

    const ciLevel = Number.isFinite(Number(opts.ciLevel)) ? Number(opts.ciLevel) : 95;
    const showCi = opts.showCi !== undefined ? Boolean(opts.showCi) : true;
    const smallSample = resolveSmallSample(c.estimator, c.inferenceMode);
    const parsedMaxLag = c.maxLag === "" || c.maxLag === null ? null : Number(c.maxLag);
    const parsedFmLag = c.fmLag === "" || c.fmLag === null ? null : Number(c.fmLag);

    const commonOpts = {
      effect: c.effect,
      remMethod: c.remMethod,
      includeIntercept: c.includeIntercept,
      vceType: c.vceType,
      smallSample,
      ciLevel,
      maxLag: Number.isFinite(parsedMaxLag) ? parsedMaxLag : null
    };

    /* --- 1. ESTIMATE ACTIVE MODEL --- */
    report(`Estimating ${c.estimator.toUpperCase()} panel model...`);
    let activeModel;
    switch (c.estimator) {
      case "pooled":
        activeModel = fitPooledOls(panel, commonOpts);
        break;
      case "re":
        activeModel = fitRandomEffects(panel, commonOpts);
        break;
      case "be":
        activeModel = fitBetweenEffects(panel, commonOpts);
        break;
      case "fd":
        activeModel = fitFirstDifferences(panel, {
          ...commonOpts,
          fdIncludeIntercept: c.fdIncludeIntercept,
          fdAllowGaps: c.fdAllowGaps
        });
        break;
      case "cre":
        activeModel = fitCreMundlak(panel, commonOpts);
        break;
      case "fgls":
        activeModel = fitPanelFgls(panel, {
          includeIntercept: c.includeIntercept,
          fglsPanels: c.fglsPanels,
          fglsCorr: c.fglsCorr,
          fglsIterative: c.fglsIterative,
          smallSample,
          ciLevel
        });
        break;
      case "pcse":
        activeModel = fitPanelPcse(panel, {
          includeIntercept: c.includeIntercept,
          pcseCorr: c.pcseCorr,
          pcseSigmaMode: c.pcseSigmaMode,
          pcseNmk: c.pcseNmk,
          smallSample,
          ciLevel
        });
        break;
      case "fmb":
        activeModel = fitFamaMacBeth(panel, {
          includeIntercept: c.includeIntercept,
          fmUseNeweyWest: c.fmUseNeweyWest,
          fmLag: Number.isFinite(parsedFmLag) ? parsedFmLag : null,
          smallSample,
          ciLevel
        });
        break;
      case "fe":
      default:
        activeModel = fitFixedEffects(panel, commonOpts);
        break;
    }

    const blocks = [];

    if (opts.showStructure !== false) {
      blocks.push(buildStructureTableBlock(panel));
    }

    if (opts.showXtsum) {
      const xtsumRows = computePanelSummaryStats(panel);
      if (xtsumRows.length > 0) {
        blocks.push(buildXtsumTableBlock(xtsumRows));
      }
    }

    if (!activeModel || activeModel.error) {
      blocks.push({
        id: "notice_estimation_error",
        type: "notice",
        level: "error",
        message: activeModel?.error || "Model estimation failed."
      });
      return {
        title: "Static Panel Data Regression",
        subtitle: `${c.depVar} | ${c.entityVar} × ${c.timeVar}`,
        meta: { nUsed: panel.N, nExcluded: panel.structure.nExcluded },
        blocks
      };
    }

    for (let i = 0; i < (activeModel.warnings || []).length; i++) {
      blocks.push({
        id: `notice_model_warn_${i}`,
        type: "notice",
        level: "warning",
        message: activeModel.warnings[i]
      });
    }

    if (opts.showModelFit !== false) {
      blocks.push(buildModelFitBlock(activeModel, Boolean(opts.showInfoCriteria)));
    }

    blocks.push(
      buildParametersTableBlock(activeModel, {
        showCi,
        ciLevel,
        showStdBeta: Boolean(opts.showStdBeta)
      })
    );

    if (opts.showVarComp !== false && activeModel.varianceComponents) {
      const vcBlock = buildVarianceComponentsBlock(activeModel);
      if (vcBlock) blocks.push(vcBlock);
    }

    const hasCategoricalOrInter = c.factors.length > 0 || c.interactions.length > 0;
    if (opts.showTypeIII !== false && hasCategoricalOrInter) {
      const t3Block = buildTypeIIIBlock(activeModel);
      if (t3Block) blocks.push(t3Block);
    }

    if (opts.showFixedEffects && activeModel.estimator === "fe") {
      blocks.push(...buildFixedEffectsTables(activeModel, panel));
    }

    /* --- 2. SIDE-BY-SIDE COMPARISON SUITE (OPT-IN) --- */
    let comparisonSuite = null;
    if (opts.compareSuite) {
      report("Estimating CEM, FEM & REM side-by-side comparison...");
      comparisonSuite = fitPanelComparisonSuite(panel, {
        effect: c.effect,
        remMethod: c.remMethod,
        vceType: ["fgls", "pcse", "fmb"].includes(c.estimator) ? "conventional" : c.vceType,
        smallSample: c.inferenceMode === "asymptotic" ? false : true,
        ciLevel,
        maxLag: Number.isFinite(parsedMaxLag) ? parsedMaxLag : null
      });
      blocks.push(buildComparisonTableBlock(comparisonSuite));
    }

    /* --- 3. MODEL SPECIFICATION TESTS (ALL OPT-IN) --- */
    const specEffect = c.effect || "individual";
    const pooledRef =
      activeModel.estimator === "pooled" && c.vceType === "conventional" && c.includeIntercept
        ? activeModel
        : comparisonSuite?.cem && c.vceType === "conventional"
        ? comparisonSuite.cem
        : null;
    const feRef =
      activeModel.estimator === "fe" && c.vceType === "conventional"
        ? activeModel
        : comparisonSuite?.fem && c.vceType === "conventional"
        ? comparisonSuite.fem
        : null;

    if (opts.testChow) {
      report("Running Redundant Fixed Effects / Chow tests...");
      const chow = computeChowRedundantFeTest(panel, {
        effect: specEffect,
        pooledModel: pooledRef,
        feModel: feRef
      });
      if (chow.rows.length > 0) {
        blocks.push({
          id: "tbl_spec_chow",
          type: "table",
          title: "Redundant Fixed Effects / Chow Specification Tests",
          columns: [
            { key: "name", label: "Effects Test", align: "left", format: "text" },
            { key: "fStat", label: "F", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "text" },
            { key: "fP", label: "p (F)", align: "right", format: "pvalue", decimals: 3 },
            { key: "lrStat", label: "LR Chi2", align: "right", format: "number", decimals: 3 },
            { key: "lrP", label: "p (LR)", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: chow.rows.map((r) => ({
            name: r.name,
            fStat: r.valid ? r.fStat : null,
            df: r.valid ? `(${r.df1}, ${r.df2})` : "—",
            fP: r.valid ? r.fPValue : null,
            lrStat: r.valid ? r.lrStat : null,
            lrP: r.valid ? r.lrPValue : null
          })),
          footnotes: [
            "Note. H0: Fixed effects are jointly zero (redundant).",
            ...(chow.warnings || []).map((w) => `Note. ${w}`)
          ]
        });
      } else {
        blocks.push({
          id: "notice_chow_fail",
          type: "notice",
          level: "warning",
          message: chow.warnings?.[0] || "Redundant Fixed Effects test could not be computed."
        });
      }
    }

    if (opts.testBpLm) {
      report("Running Random Effects LM specification tests...");
      const lm = computeRandomEffectsLmTests(panel, {
        effect: specEffect,
        pooledModel: pooledRef
      });
      if (lm.rows.length > 0) {
        blocks.push({
          id: "tbl_spec_bplm",
          type: "table",
          title: "Random Effects Lagrange Multiplier (LM) Tests",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "statType", label: "Type", align: "left", format: "text" },
            { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "note", label: "Technical Detail", align: "left", format: "text" }
          ],
          rows: lm.rows.map((r) => ({
            test: r.test,
            statType: r.statType,
            stat: r.statistic,
            df: r.df,
            p: r.pValue,
            note: r.note || ""
          })),
          footnotes: [
            "Note. H0: Random-effect variance component equals zero (Pooled OLS vs. Random Effects).",
            ...(lm.warnings || []).map((w) => `Note. ${w}`)
          ]
        });
      }
    }

    if (opts.testHausman) {
      report("Running Classic & Robust Mundlak-Wooldridge Hausman tests...");
      const haus = computeHausmanTests(panel, {
        effect: specEffect,
        remMethod: c.remMethod,
        hausmanSigma: opts.hausmanSigma || "default",
        vceType: c.vceType,
        maxLag: Number.isFinite(parsedMaxLag) ? parsedMaxLag : null
      });

      const hRows = [
        {
          test: `Classic Hausman Test (${haus.classic.sigmaScale})`,
          statType: "Chi2",
          stat: haus.classic.valid ? haus.classic.statistic : null,
          df: haus.classic.df > 0 ? String(haus.classic.df) : "—",
          p: haus.classic.valid ? haus.classic.pValue : null,
          note: haus.classic.note || "Model-based V_FE - V_RE"
        },
        {
          test: "Robust Auxiliary Hausman (Mundlak-Wooldridge)",
          statType: haus.robustMundlak.statType || "Chi2",
          stat: haus.robustMundlak.valid ? haus.robustMundlak.statistic : null,
          df: haus.robustMundlak.valid
            ? haus.robustMundlak.df2
              ? `(${haus.robustMundlak.df1}, ${haus.robustMundlak.df2})`
              : String(haus.robustMundlak.df1)
            : "—",
          p: haus.robustMundlak.valid ? haus.robustMundlak.pValue : null,
          note: haus.robustMundlak.valid
            ? `VCE: ${haus.robustMundlak.vceLabel}`
            : haus.robustMundlak.note || "Unavailable"
        }
      ];

      blocks.push({
        id: "tbl_spec_hausman",
        type: "table",
        title: "Hausman Specification Tests (FE vs. RE)",
        columns: [
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "statType", label: "Type", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "text" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "note", label: "Technical Detail", align: "left", format: "text" }
        ],
        rows: hRows,
        footnotes: [
          "Note. H0: Unobserved effects are uncorrelated with regressors (Random Effects consistent & efficient).",
          ...(haus.warnings || []).map((w) => `Note. ${w}`)
        ]
      });

      if (haus.classic.comparedVars && haus.classic.comparedVars.length > 0) {
        blocks.push({
          id: "tbl_spec_hausman_coefs",
          type: "table",
          title: "Hausman Coefficient Comparison (FE vs. RE)",
          columns: [
            { key: "variable", label: "Variable", align: "left", format: "text" },
            { key: "bFe", label: "b (FE)", align: "right", format: "number", decimals: 4 },
            { key: "bRe", label: "B (RE)", align: "right", format: "number", decimals: 4 },
            { key: "diff", label: "Difference (b - B)", align: "right", format: "number", decimals: 4 },
            { key: "seDiff", label: "sqrt(diag(V_b - V_B))", align: "right", format: "number", decimals: 4 }
          ],
          rows: haus.classic.comparedVars.map((v) => ({
            variable: v.variable,
            bFe: v.bFe,
            bRe: v.bRe,
            diff: v.diff,
            seDiff: Number.isFinite(v.seDiff) ? v.seDiff : null
          })),
          footnotes: []
        });
      }
    }

    if (opts.testSlopeHomog) {
      report("Running Pesaran-Yamagata slope homogeneity test...");
      const py = computeSlopeHomogeneityTest(panel, feRef);
      if (py.valid) {
        blocks.push({
          id: "tbl_spec_slope_homog",
          type: "table",
          title: "Pesaran-Yamagata (2008) Slope Homogeneity Test",
          columns: [
            { key: "test", label: "Statistic", align: "left", format: "text" },
            { key: "val", label: "Value", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: [
            { test: "Delta (Asymptotic Normal)", val: py.delta, p: py.pDelta },
            { test: "Delta Adjusted (Mean-Variance Bias-Adjusted)", val: py.deltaAdj, p: py.pDeltaAdj }
          ],
          footnotes: [
            `Note. H0: Slope coefficients are homogeneous across entities. Evaluated across ${py.nEntitiesUsed} entities and k = ${py.k} slope(s); Swamy S = ${py.swamyS.toFixed(3)}.`,
            ...(py.warnings || []).map((w) => `Note. ${w}`)
          ]
        });
      } else {
        blocks.push({
          id: "notice_slope_homog",
          type: "notice",
          level: "warning",
          message: py.note || "Pesaran-Yamagata slope homogeneity test could not be computed."
        });
      }
    }

    /* --- 4. PANEL DIAGNOSTIC TESTS (ALL OPT-IN) --- */
    if (opts.diagVif || opts.diagCorrMat) {
      report("Computing panel multicollinearity diagnostics...");
      const mc = computePanelMulticollinearity(panel, {
        effect: specEffect,
        includeWithinVif: Boolean(opts.diagWithinVif),
        includeCorrMatrix: Boolean(opts.diagCorrMat)
      });

      if (opts.diagVif && mc.pooledVif) {
        const hasGvif = mc.pooledVif.rows.some((r) => r.df > 1);
        const buildVifBlock = (id, title, vObj) => {
          const cols = [
            { key: "variable", label: "Predictor", align: "left", format: "text" },
            { key: "vif", label: "VIF", align: "right", format: "number", decimals: 3 },
            { key: "tol", label: "Tolerance (1/VIF)", align: "right", format: "number", decimals: 4 }
          ];
          if (hasGvif) {
            cols.push(
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "gvif", label: "GVIF", align: "right", format: "number", decimals: 3 },
              { key: "gvifAdj", label: "GVIF^(1/(2*df))", align: "right", format: "number", decimals: 3 }
            );
          }
          return {
            id,
            type: "table",
            title,
            columns: cols,
            rows: vObj.rows.map((r) => ({
              variable: r.omitted ? `${r.variable} [Zero Variance / Omitted]` : r.variable,
              vif: r.omitted || r.vif === Infinity ? null : r.vif,
              tol: r.omitted ? null : r.tolerance,
              df: r.df,
              gvif: r.omitted || !Number.isFinite(r.gvif) ? null : r.gvif,
              gvifAdj: r.omitted || !Number.isFinite(r.gvifAdj) ? null : r.gvifAdj
            })),
            footnotes: [
              `Note. Mean VIF = ${formatNumPlain(vObj.meanVif, 3)}; Max VIF = ${vObj.maxVif === Infinity ? "Inf (exact collinearity)" : formatNumPlain(vObj.maxVif, 3)}.`
            ]
          };
        };

        blocks.push(
          buildVifBlock("tbl_diag_vif_pooled", "Collinearity Diagnostics (Pooled Design)", mc.pooledVif)
        );
        if (opts.diagWithinVif && mc.withinVif) {
          blocks.push(
            buildVifBlock(
              "tbl_diag_vif_within",
              `Collinearity Diagnostics (Within-Transformed — ${specEffect})`,
              mc.withinVif
            )
          );
        }
      }

      if (opts.diagCorrMat && mc.corrMatrix) {
        const hdrs = mc.corrMatrix.headers;
        const cols = [
          { key: "varName", label: "Variable", align: "left", format: "text" },
          ...hdrs.map((h, idx) => ({
            key: `c_${idx}`,
            label: h,
            align: "right",
            format: "number",
            decimals: 3
          }))
        ];
        const rows = hdrs.map((h, rIdx) => {
          const obj = { varName: h };
          for (let cIdx = 0; cIdx < hdrs.length; cIdx++) {
            obj[`c_${cIdx}`] = mc.corrMatrix.matrix[rIdx][cIdx];
          }
          return obj;
        });
        blocks.push({
          id: "tbl_diag_corr",
          type: "table",
          title: "Predictor Correlation Matrix (Pearson)",
          columns: cols,
          rows,
          footnotes: [
            `Note. Maximum absolute off-diagonal correlation |r| = ${formatNumPlain(mc.corrMatrix.maxAbsOffDiag, 3)}.`
          ]
        });
      }
    }

    if (opts.diagHetero) {
      report("Running panel heteroskedasticity diagnostics...");
      const het = computeHeteroskedasticityDiagnostics(panel, activeModel);
      if (het.rows.length > 0) {
        blocks.push({
          id: "tbl_diag_hetero",
          type: "table",
          title: "Heteroskedasticity Diagnostics",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "statType", label: "Type", align: "left", format: "text" },
            { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "note", label: "Technical Detail", align: "left", format: "text" }
          ],
          rows: het.rows.map((r) => ({
            test: r.test,
            statType: r.statType,
            stat: Number.isFinite(r.statistic) ? r.statistic : null,
            df: r.df,
            p: Number.isFinite(r.pValue) ? r.pValue : null,
            note: r.note || ""
          })),
          footnotes: [
            "Note. H0: Homoskedastic error variance.",
            ...(het.warnings || []).map((w) => `Note. ${w}`)
          ]
        });
      }
    }

    if (opts.diagSerial) {
      report("Running panel serial correlation diagnostics...");
      const ser = computeSerialCorrelationDiagnostics(panel, activeModel, {
        bgOrder: opts.bgOrder || 1
      });
      if (ser.rows.length > 0) {
        blocks.push({
          id: "tbl_diag_serial",
          type: "table",
          title: "Serial Correlation Diagnostics",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "statType", label: "Type", align: "left", format: "text" },
            { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "text" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "note", label: "Technical Detail", align: "left", format: "text" }
          ],
          rows: ser.rows.map((r) => ({
            test: r.test,
            statType: r.statType,
            stat: r.valid && Number.isFinite(r.statistic) ? r.statistic : null,
            df:
              r.df1 !== null && r.df1 !== undefined
                ? r.df2 !== null && r.df2 !== undefined
                  ? `(${r.df1}, ${r.df2})`
                  : String(r.df1)
                : "—",
            p: r.valid && Number.isFinite(r.pValue) ? r.pValue : null,
            note: r.note || ""
          })),
          footnotes: [
            "Note. H0: No serial correlation in idiosyncratic errors.",
            ...(ser.warnings || []).map((w) => `Note. ${w}`)
          ]
        });
      }
    }

    if (opts.diagCsd) {
      report("Running cross-sectional dependence (CSD) tests...");
      const csd = computeCsdDiagnostics(panel, activeModel);
      if (csd.rows.length > 0) {
        blocks.push({
          id: "tbl_diag_csd",
          type: "table",
          title: "Cross-Sectional Dependence (CSD) Tests",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "statType", label: "Type", align: "left", format: "text" },
            { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "note", label: "Technical Detail", align: "left", format: "text" }
          ],
          rows: csd.rows.map((r) => ({
            test: r.test,
            statType: r.statType,
            stat: r.valid && Number.isFinite(r.statistic) ? r.statistic : null,
            df: r.df,
            p: r.valid && Number.isFinite(r.pValue) ? r.pValue : null,
            note: r.note || ""
          })),
          footnotes: [
            `Note. H0: Cross-sectional independence across entities (${csd.nPairsValid} of ${csd.nPairsTotal} entity pairs evaluated).`,
            ...(csd.warnings || []).map((w) => `Note. ${w}`)
          ]
        });
      } else if (csd.warnings?.length) {
        blocks.push({
          id: "notice_csd",
          type: "notice",
          level: "warning",
          message: csd.warnings[0]
        });
      }
    }

    if (opts.diagNormality) {
      const norm = computeResidualNormality(activeModel);
      if (norm.rows.length > 0) {
        blocks.push({
          id: "tbl_diag_normality",
          type: "table",
          title: "Residual Normality Diagnostics",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "statType", label: "Type", align: "left", format: "text" },
            { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
            { key: "df", label: "df / N", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "note", label: "Technical Detail", align: "left", format: "text" }
          ],
          rows: norm.rows.map((r) => ({
            test: r.test,
            statType: r.statType,
            stat: r.statistic,
            df: r.df,
            p: r.pValue,
            note: r.note || ""
          })),
          footnotes: [
            "Note. H0: Model residuals follow a normal distribution.",
            ...(norm.warnings || []).map((w) => `Note. ${w}`)
          ]
        });
      }
    }

    if (opts.diagReset) {
      const reset = computePanelRamseyReset(panel, activeModel);
      if (reset.valid) {
        blocks.push({
          id: "tbl_diag_reset",
          type: "table",
          title: "Ramsey RESET Functional Form Test",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "fStat", label: "F", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "text" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "note", label: "Specification", align: "left", format: "text" }
          ],
          rows: [
            {
              test: "Ramsey RESET",
              fStat: reset.fStat,
              df: `(${reset.df1}, ${reset.df2})`,
              p: reset.pValue,
              note: reset.note || ""
            }
          ],
          footnotes: ["Note. H0: Model has no omitted polynomial powers of fitted values."]
        });
      } else {
        blocks.push({
          id: "notice_reset",
          type: "notice",
          level: "warning",
          message: reset.note || "Ramsey RESET could not be computed."
        });
      }
    }

    if (opts.diagOutliers) {
      const thresh = Number.isFinite(Number(opts.outlierThreshold))
        ? Number(opts.outlierThreshold)
        : 3.0;
      const out = computePanelCasewiseOutliers(panel, activeModel, thresh);
      if (out.rows.length > 0) {
        const outNotes = [
          `Note. Detected ${out.count} observation(s) with |Z| > ${thresh.toFixed(1)} out of ${out.totalEvaluated} evaluated.` +
            (out.truncated ? " Table displays top 50 by |Z|." : "")
        ];
        if (out.residualScale === "level") {
          outNotes.push(
            "Note. Evaluated on level composite residuals (Observed - Fitted) for scale consistency."
          );
        }
        blocks.push({
          id: "tbl_diag_outliers",
          type: "table",
          title: `Casewise Residual Outliers (|Z| > ${thresh.toFixed(1)})`,
          columns: [
            { key: "caseNumber", label: "Row #", align: "right", format: "integer" },
            { key: "observation", label: "Entity - Time", align: "left", format: "text" },
            { key: "observed", label: "Observed", align: "right", format: "number", decimals: 3 },
            { key: "fitted", label: "Fitted", align: "right", format: "number", decimals: 3 },
            { key: "residual", label: "Residual", align: "right", format: "number", decimals: 3 },
            { key: "stdResidual", label: "Std. Residual (Z)", align: "right", format: "number", decimals: 3 }
          ],
          rows: out.rows,
          footnotes: outNotes
        });
      } else {
        blocks.push({
          id: "notice_no_outliers",
          type: "notice",
          level: "info",
          message: `Casewise Outlier Detection: 0 observations exceeded |Z| > ${thresh.toFixed(1)} (N = ${out.totalEvaluated}).`
        });
      }
    }

    /* --- 5. VECTOR SVG PLOTS (ALL OPT-IN) --- */
    if (opts.plotSpaghetti) {
      report("Rendering entity trajectory plot...");
      const svg = buildSpaghettiTrajectorySvg(panel);
      if (svg) {
        blocks.push({
          id: "chart_spaghetti",
          type: "chart",
          title: "Entity Trajectory (Spaghetti) Plot",
          renderType: "svg",
          svg,
          footnotes: ["Note. Thin curves represent individual entities; bold blue curve shows cross-sectional mean per period."]
        });
      }
    }

    if (opts.plotFeCaterpillar && activeModel.estimator === "fe") {
      report("Rendering fixed effects caterpillar plot...");
      if (activeModel.fixedEffects?.entity) {
        const svgE = buildFeCaterpillarSvg(activeModel, { dimension: "entity", ciLevel });
        if (svgE) {
          blocks.push({
            id: "chart_fe_cat_entity",
            type: "chart",
            title: "Entity Fixed Effects Caterpillar Plot",
            renderType: "svg",
            svg: svgE,
            footnotes: [`Note. Sorted entity fixed-effect deviations with ${ciLevel}% confidence intervals.`]
          });
        }
      }
      if (activeModel.fixedEffects?.time) {
        const svgT = buildFeCaterpillarSvg(activeModel, { dimension: "time", ciLevel });
        if (svgT) {
          blocks.push({
            id: "chart_fe_cat_time",
            type: "chart",
            title: "Period Fixed Effects Caterpillar Plot",
            renderType: "svg",
            svg: svgT,
            footnotes: [`Note. Sorted period fixed-effect deviations with ${ciLevel}% confidence intervals.`]
          });
        }
      }
    }

    if (opts.plotForest) {
      const svg = buildCoefForestPlotSvg(activeModel, comparisonSuite, { ciLevel });
      if (svg) {
        blocks.push({
          id: "chart_coef_forest",
          type: "chart",
          title: comparisonSuite
            ? "Coefficient Comparison Forest Plot (CEM / FEM / REM)"
            : "Coefficient Forest Plot",
          renderType: "svg",
          svg,
          footnotes: [`Note. Horizontal bars represent ${ciLevel}% confidence intervals; dashed red line indicates zero effect.`]
        });
      }
    }

    if (opts.plotResidFitted) {
      const svg = buildResidVsFittedSvg(activeModel);
      if (svg) {
        blocks.push({
          id: "chart_resid_fitted",
          type: "chart",
          title: "Residuals vs. Fitted Values",
          renderType: "svg",
          svg,
          footnotes: ["Note. Amber curve traces binned mean residuals; dashed lines mark 0 and ±2 SD."]
        });
      }
    }

    if (opts.plotQQHist) {
      const svg = buildQQAndHistSvg(activeModel);
      if (svg) {
        blocks.push({
          id: "chart_qq_hist",
          type: "chart",
          title: "Normal Q-Q Plot & Residual Distribution",
          renderType: "svg",
          svg,
          footnotes: ["Note. Evaluated on standardized model residuals against a standard Normal N(0, 1) reference."]
        });
      }
    }

    return {
      title: "Static Panel Data Regression",
      subtitle: `${activeModel.estimatorLabel} | ${c.depVar} (${c.entityVar} × ${c.timeVar})`,
      meta: {
        nUsed: panel.N,
        nExcluded: panel.structure.nExcluded
      },
      blocks
    };
  }
};
