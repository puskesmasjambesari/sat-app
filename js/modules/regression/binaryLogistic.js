/**
 * js/modules/regression/binaryLogistic.js
 * Binary Logistic Regression Module for SAT (Statistikian Analytic Tools)
 *
 * Features:
 *   - 3-Block Hierarchical Logistic Regression
 *   - All 7 SPSS methods independently selectable per block:
 *       Enter, Forward (Conditional / LR / Wald), Backward (Conditional / LR / Wald)
 *   - SPSS-style Interaction Term Builder (A*B, A*B*C) per block
 *   - Scrollable one-click multi-select Available Variables listbox (immune to select overflow guards)
 *   - All 7 IBM SPSS Categorical Contrasts:
 *       Indicator, Simple, Deviation, Difference, Helmert, Repeated, Polynomial
 *   - Optional Weights, Robust VCE (HC0 / HC1 STATA), Cluster-Robust SE (STATA)
 *   - Type III (Drop-1) LR Tests, Information-Weighted VIF/GVIF, Average Marginal Effects (AME)
 *   - Tie-Safe Hosmer-Lemeshow + Contingency Table, Covariate-Pattern GoF
 *   - Classification Table, Extended Metrics, Exact DeLong ROC AUC, Weighted Casewise & 4 SVG Plots
 */

import {
  SPSS_METHODS,
  SPSS_CONTRASTS,
  CONTRASTS_WITH_REF,
  sortUniqueValues,
  parseTermParts,
  buildVariableSpecs,
  runHierarchicalBinaryGlm,
  computeGlmVce,
  computeTypeIIILrTests,
  computeGlmVif,
  computeAverageMarginalEffects,
  buildParameterTableRows,
  buildCovCorMatrices
} from "./binaryGlmCore.js";

import {
  computeHosmerLemeshow,
  computeCovariatePatternGoF,
  computeClassificationMetrics,
  computeRocAndDeLongAuc,
  computeCasewiseDiagnostics,
  buildRocCurveSVG,
  buildSigmoidCurveSVG,
  buildClassificationPlotSVG,
  buildInfluenceDiagnosticsSVG
} from "./binaryGlmDiagnostics.js";

/* ============================================================================
 * INTERNAL HELPERS
 * ============================================================================ */

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function isMissingVal(v) {
  return v === null || v === undefined || v === "" || (typeof v === "number" && Number.isNaN(v));
}

function ensureCustomState(custom) {
  const c = custom && typeof custom === "object" ? custom : {};
  if (!Array.isArray(c.blocks) || c.blocks.length !== 3) {
    c.blocks = [
      { blockNumber: 1, method: "enter", terms: [] },
      { blockNumber: 2, method: "enter", terms: [] },
      { blockNumber: 3, method: "enter", terms: [] }
    ];
  }
  if (![1, 2, 3].includes(c.activeBlock)) c.activeBlock = 1;
  if (!c.factorOverrides || typeof c.factorOverrides !== "object") c.factorOverrides = {};
  if (c.dependent === undefined) c.dependent = null;
  if (!c.eventCategory) c.eventCategory = "__auto_last__";
  if (c.weightVar === undefined) c.weightVar = null;
  if (c.clusterVar === undefined) c.clusterVar = null;
  return c;
}

function getAllBaseVarsFromBlocks(blocks) {
  const list = [];
  const seen = new Set();
  for (const blk of blocks) {
    for (const term of (blk.terms || [])) {
      for (const part of parseTermParts(term)) {
        if (!seen.has(part)) {
          seen.add(part);
          list.push(part);
        }
      }
    }
  }
  return list;
}

function getInteractionBaseVarsSet(blocks) {
  const set = new Set();
  for (const blk of blocks) {
    for (const term of (blk.terms || [])) {
      const parts = parseTermParts(term);
      if (parts.length > 1) {
        for (const p of parts) set.add(p);
      }
    }
  }
  return set;
}

function extractListwiseSample(dataContext, varNames) {
  const rawCols = {};
  for (const vn of varNames) {
    rawCols[vn] = dataContext.getColumn(vn);
  }
  const nTotal = varNames.length > 0 ? rawCols[varNames[0]].length : 0;
  const usedIndices = [];

  for (let i = 0; i < nTotal; i++) {
    let ok = true;
    for (let v = 0; v < varNames.length; v++) {
      if (isMissingVal(rawCols[varNames[v]][i])) {
        ok = false;
        break;
      }
    }
    if (ok) usedIndices.push(i);
  }

  return {
    rawCols,
    usedIndices,
    nTotal,
    nUsed: usedIndices.length,
    nExcluded: nTotal - usedIndices.length
  };
}

function resolveDependentBinary(dataContext, depVar, rawDepCol, usedIndices, eventCategory) {
  const vals = usedIndices.map((idx) => rawDepCol[idx]);
  const uniq = sortUniqueValues(vals);
  if (uniq.length !== 2) {
    return { valid: false, uniq };
  }

  let eventIdx = 1;
  if (eventCategory === "__auto_first__") {
    eventIdx = 0;
  } else if (eventCategory && eventCategory !== "__auto_last__") {
    const found = uniq.findIndex((u) => String(u) === String(eventCategory));
    if (found !== -1) eventIdx = found;
  }
  const nonEventIdx = eventIdx === 1 ? 0 : 1;

  const eventVal = uniq[eventIdx];
  const nonEventVal = uniq[nonEventIdx];
  const eventLabel = dataContext.formatValueLabel(depVar, eventVal);
  const nonEventLabel = dataContext.formatValueLabel(depVar, nonEventVal);

  const y = new Array(usedIndices.length);
  for (let i = 0; i < usedIndices.length; i++) {
    y[i] = String(vals[i]) === String(eventVal) ? 1 : 0;
  }

  return {
    valid: true,
    uniq,
    eventVal,
    nonEventVal,
    eventLabel,
    nonEventLabel,
    y
  };
}

/* ============================================================================
 * MODULE DEFINITION (SAT Module Contract v1.7 - customPanel: true)
 * ============================================================================ */

export default {
  meta: {
    id: "binary-logistic",
    name: "Binary Logistic Regression",
    category: "regression",
    engine: "js-sync",
    requiresData: true,
    version: "1.1.0",
    customPanel: true
  },

  slots: [],

  options: [
    {
      group: "Model & Estimation",
      collapsed: false,
      items: [
        { id: "includeConstant", type: "checkbox", label: "Include constant in model", default: true },
        {
          id: "vceType",
          type: "select",
          label: "Standard Errors (VCE)",
          default: "conventional",
          choices: [
            { value: "conventional", label: "Conventional (MLE / SPSS)" },
            { value: "hc0", label: "Huber-White Robust (HC0)" },
            { value: "hc1", label: "Robust Sandwich (HC1 / STATA)" },
            { value: "cluster", label: "Cluster-Robust (STATA)" }
          ]
        },
        { id: "cutoff", type: "number", label: "Classification cutoff", default: 0.5, min: 0.01, max: 0.99, step: 0.05 },
        { id: "centerInteractions", type: "checkbox", label: "Mean-center covariates in interactions", default: false },
        { id: "pEntry", type: "number", label: "Stepwise entry probability (PIN)", default: 0.05, min: 0.001, max: 0.5, step: 0.01 },
        { id: "pRemoval", type: "number", label: "Stepwise removal probability (POUT)", default: 0.10, min: 0.002, max: 0.99, step: 0.01 },
        { id: "maxIter", type: "number", label: "Maximum iterations", default: 25, min: 10, max: 200, step: 5 }
      ]
    },
    {
      group: "Model Fit & Summary",
      collapsed: false,
      items: [
        { id: "showCaseSummary", type: "checkbox", label: "Case processing & dependent encoding", default: true },
        { id: "showCategoricalCodings", type: "checkbox", label: "Categorical variables codings", default: true },
        { id: "showOmnibusSummary", type: "checkbox", label: "Omnibus tests & model summary", default: true },
        { id: "showBlock0", type: "checkbox", label: "Block 0 (Null model & Rao's score test)", default: false },
        { id: "showStepHistory", type: "checkbox", label: "Step-by-step hierarchical / stepwise history", default: false },
        { id: "showHosmerLemeshow", type: "checkbox", label: "Hosmer-Lemeshow goodness-of-fit", default: false },
        { id: "showHlTable", type: "checkbox", label: "Contingency table for Hosmer-Lemeshow", default: false, dependsOn: "showHosmerLemeshow" },
        { id: "showCovPatternGof", type: "checkbox", label: "Covariate-pattern Pearson & Deviance GoF", default: false }
      ]
    },
    {
      group: "Coefficients & Inference",
      collapsed: true,
      items: [
        { id: "showCiExpB", type: "checkbox", label: "Confidence intervals for B & Exp(B)", default: false },
        { id: "ciLevel", type: "number", label: "Confidence level (%)", default: 95, min: 50, max: 99.9, step: 1, dependsOn: "showCiExpB" },
        { id: "showTypeIII", type: "checkbox", label: "Type III (Drop-1) Likelihood Ratio tests", default: false },
        { id: "showAme", type: "checkbox", label: "Average Marginal Effects (AME / STATA)", default: false },
        { id: "showVif", type: "checkbox", label: "Multicollinearity (VIF / GVIF & Tolerance)", default: false },
        { id: "showNotInEq", type: "checkbox", label: "Variables not in the equation (Score test)", default: false },
        { id: "showCovMatrix", type: "checkbox", label: "Parameter covariance matrix", default: false },
        { id: "showCorMatrix", type: "checkbox", label: "Parameter correlation matrix", default: false }
      ]
    },
    {
      group: "Classification & Diagnostics",
      collapsed: true,
      items: [
        { id: "showClassification", type: "checkbox", label: "Classification table", default: true },
        { id: "showExtendedMetrics", type: "checkbox", label: "Extended metrics & ROC AUC (DeLong CI)", default: false },
        { id: "showCasewise", type: "checkbox", label: "Casewise diagnostics (Outliers)", default: false },
        { id: "casewiseThreshold", type: "number", label: "Outlier threshold (|Std. Resid.| >)", default: 2.0, min: 1.0, max: 5.0, step: 0.5, dependsOn: "showCasewise" }
      ]
    },
    {
      group: "Plots (SVG)",
      collapsed: true,
      items: [
        { id: "plotRoc", type: "checkbox", label: "ROC curve", default: false },
        { id: "plotSigmoid", type: "checkbox", label: "Predicted probability S-curve", default: false },
        { id: "plotClassification", type: "checkbox", label: "Classification distribution plot", default: false },
        { id: "plotDiagnostics", type: "checkbox", label: "Residuals & Cook's distance plot", default: false }
      ]
    }
  ],

  /* --------------------------------------------------------------------------
   * CUSTOM PANEL LIFECYCLE HOOKS (SPEC.md §7.2)
   * -------------------------------------------------------------------------- */

  getDefaultCustomConfig(variables) {
    const binVar = (variables || []).find((v) => v.uniqueCount === 2);
    return {
      dependent: binVar ? binVar.name : null,
      eventCategory: "__auto_last__",
      weightVar: null,
      clusterVar: null,
      activeBlock: 1,
      blocks: [
        { blockNumber: 1, method: "enter", terms: [] },
        { blockNumber: 2, method: "enter", terms: [] },
        { blockNumber: 3, method: "enter", terms: [] }
      ],
      factorOverrides: {}
    };
  },

  onVariableRenamed(config, oldName, newName) {
    const c = ensureCustomState(config.custom);
    if (c.dependent === oldName) c.dependent = newName;
    if (c.weightVar === oldName) c.weightVar = newName;
    if (c.clusterVar === oldName) c.clusterVar = newName;

    for (const blk of c.blocks) {
      blk.terms = (blk.terms || []).map((t) =>
        parseTermParts(t)
          .map((p) => (p === oldName ? newName : p))
          .join("*")
      );
    }

    if (c.factorOverrides[oldName]) {
      c.factorOverrides[newName] = c.factorOverrides[oldName];
      delete c.factorOverrides[oldName];
    }
    config.custom = c;
  },

  onDataMutated(config, variables) {
    const c = ensureCustomState(config.custom);
    const validSet = new Set((variables || []).map((v) => v.name));

    if (c.dependent && !validSet.has(c.dependent)) {
      c.dependent = null;
      c.eventCategory = "__auto_last__";
    }
    if (c.weightVar && !validSet.has(c.weightVar)) c.weightVar = null;
    if (c.clusterVar && !validSet.has(c.clusterVar)) c.clusterVar = null;

    for (const blk of c.blocks) {
      blk.terms = (blk.terms || []).filter((t) =>
        parseTermParts(t).every((p) => validSet.has(p) && p !== c.dependent)
      );
    }

    for (const k of Object.keys(c.factorOverrides)) {
      if (!validSet.has(k)) delete c.factorOverrides[k];
    }
    config.custom = c;
  },

  renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast }) {
    const c = ensureCustomState(config.custom);
    config.custom = c;

    const varList = variables || [];
    const varMap = new Map(varList.map((v) => [v.name, v]));
    const activeBlk = c.blocks.find((b) => b.blockNumber === c.activeBlock) || c.blocks[0];

    const usedInOtherBlocks = new Set();
    for (const b of c.blocks) {
      if (b.blockNumber !== activeBlk.blockNumber) {
        for (const t of b.terms) usedInOtherBlocks.add(t);
      }
    }

    const availVars = varList.filter(
      (v) => v.name !== c.dependent && v.name !== c.weightVar && v.name !== c.clusterVar
    );

    const numericVars = varList.filter((v) => v.dataType === "number");
    const allBaseUsed = getAllBaseVarsFromBlocks(c.blocks);

    // Ephemeral selection order for click-to-toggle Available Variables listbox
    const selectedOrder = [];

    const selStyle = "width:100%;min-width:0;max-width:100%;overflow:hidden;text-overflow:ellipsis;padding:5px 7px;font-size:12px;border:1px solid var(--border,#cbd5e1);border-radius:4px;background:#fff;";
    const lblStyle = "display:block;font-size:11px;font-weight:600;color:var(--text-secondary,#334155);margin-bottom:3px;";
    const cardStyle = "border:1px solid var(--border,#e2e8f0);border-radius:6px;padding:9px;margin-bottom:10px;background:var(--bg-subtle,#f8fafc);";
    const btnMini = "padding:5px 8px;font-size:11px;font-weight:600;border-radius:4px;border:1px solid var(--border,#cbd5e1);background:#fff;color:#1e293b;cursor:pointer;";

    // 1. Dependent Variable & Event Encoding
    let html = `<div style="${cardStyle}">`;
    html += `<label style="${lblStyle}">Dependent Variable (Binary Y)</label>`;
    html += `<select id="bl-dep-sel" style="${selStyle}margin-bottom:6px;">`;
    html += `<option value="">-- Select Binary Variable --</option>`;
    for (const v of varList) {
      const sel = v.name === c.dependent ? " selected" : "";
      const tag = v.uniqueCount === 2 ? " [2 levels]" : ` [${v.uniqueCount} levels]`;
      html += `<option value="${escHtml(v.name)}"${sel}>${escHtml(v.name)}${tag}</option>`;
    }
    html += `</select>`;

    html += `<label style="${lblStyle}">Target / Event Category (Coded as 1)</label>`;
    html += `<select id="bl-event-sel" style="${selStyle}">`;
    html += `<option value="__auto_last__"${c.eventCategory === "__auto_last__" ? " selected" : ""}>Last / Higher value (SPSS default)</option>`;
    html += `<option value="__auto_first__"${c.eventCategory === "__auto_first__" ? " selected" : ""}>First / Lower value</option>`;
    html += `</select>`;
    html += `</div>`;

    // 2. 3-Block Hierarchical Predictor & Interaction Builder
    html += `<div style="${cardStyle}">`;
    html += `<div style="display:flex;gap:4px;margin-bottom:8px;">`;
    for (const b of c.blocks) {
      const isAct = b.blockNumber === activeBlk.blockNumber;
      const tabBg = isAct ? "var(--primary,#1d4ed8)" : "#ffffff";
      const tabFg = isAct ? "#ffffff" : "#334155";
      const tabBdr = isAct ? "var(--primary,#1d4ed8)" : "#cbd5e1";
      html += `<button type="button" class="bl-blk-tab" data-blk="${b.blockNumber}" style="flex:1;padding:5px 4px;font-size:11px;font-weight:600;border-radius:4px;border:1px solid ${tabBdr};background:${tabBg};color:${tabFg};cursor:pointer;">Block ${b.blockNumber} (${b.terms.length})</button>`;
    }
    html += `</div>`;

    html += `<label style="${lblStyle}">Block ${activeBlk.blockNumber} Selection Method</label>`;
    html += `<select id="bl-method-sel" style="${selStyle}margin-bottom:8px;">`;
    for (const m of SPSS_METHODS) {
      const sel = m.id === activeBlk.method ? " selected" : "";
      html += `<option value="${m.id}"${sel}>${escHtml(m.label)}</option>`;
    }
    html += `</select>`;

    html += `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;">`;
    html += `<label style="font-size:11px;font-weight:600;color:var(--text-secondary,#334155);margin:0;">Available Variables (Click to select; dbl-click to add)</label>`;
    html += `<span id="bl-sel-count" style="font-size:10.5px;color:#64748b;font-weight:600;">0 selected</span>`;
    html += `</div>`;

    if (availVars.length > 8) {
      html += `<input type="text" id="bl-avail-filter" placeholder="Filter variables..." style="width:100%;box-sizing:border-box;padding:4px 7px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;margin-bottom:5px;background:#fff;">`;
    }

    // Scrollable interactive listbox (div with native vertical scrollbar — never blocked by select CSS)
    html += `<div id="bl-avail-list" role="listbox" aria-multiselectable="true" style="height:155px;overflow-y:auto;overflow-x:hidden;border:1px solid var(--border,#cbd5e1);border-radius:4px;background:#fff;padding:3px;margin-bottom:6px;user-select:none;">`;
    if (availVars.length === 0) {
      html += `<div style="font-size:11px;color:#94a3b8;padding:12px 6px;text-align:center;">No available variables</div>`;
    } else {
      for (const v of availVars) {
        const isCat = v.dataType === "string" || v.measure !== "scale";
        const badgeTxt = isCat ? "Cat" : "Num";
        const badgeBg = isCat ? "#fef3c7" : "#e0f2fe";
        const badgeFg = isCat ? "#92400e" : "#075985";
        html += `<div class="bl-avail-item" data-var="${escHtml(v.name)}" style="display:flex;align-items:center;justify-content:space-between;gap:6px;padding:4px 7px;margin-bottom:2px;border-radius:4px;border:1px solid transparent;cursor:pointer;font-size:12px;color:#0f172a;background:#fff;">`;
        html += `<span style="display:flex;align-items:center;gap:6px;min-width:0;overflow:hidden;">`;
        html += `<span class="bl-avail-chk" style="display:inline-flex;align-items:center;justify-content:center;width:14px;height:14px;flex-shrink:0;border-radius:3px;border:1px solid #cbd5e1;font-size:10px;font-weight:700;color:#fff;background:#fff;"></span>`;
        html += `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escHtml(v.name)}">${escHtml(v.name)}</span>`;
        html += `</span>`;
        html += `<span style="flex-shrink:0;font-size:10px;font-weight:600;padding:1px 5px;border-radius:3px;background:${badgeBg};color:${badgeFg};">${badgeTxt}</span>`;
        html += `</div>`;
      }
    }
    html += `</div>`;

    html += `<div style="display:flex;gap:5px;margin-bottom:8px;flex-wrap:wrap;">`;
    html += `<button type="button" id="bl-btn-add" style="${btnMini}flex:1;background:var(--primary,#1d4ed8);color:#fff;border-color:var(--primary,#1d4ed8);">+ Add to Block ${activeBlk.blockNumber}</button>`;
    html += `<button type="button" id="bl-btn-interact" style="${btnMini}flex:1;background:#f59e0b;color:#fff;border-color:#d97706;">+ Interaction (A*B)</button>`;
    html += `</div>`;

    html += `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;">`;
    html += `<span style="font-size:11px;font-weight:600;color:#334155;">Terms in Block ${activeBlk.blockNumber}</span>`;
    if (activeBlk.terms.length > 0) {
      html += `<button type="button" id="bl-btn-clear-blk" style="border:none;background:none;color:#dc2626;font-size:10.5px;cursor:pointer;padding:0;">Clear block</button>`;
    }
    html += `</div>`;

    html += `<div id="bl-terms-box" style="min-height:40px;max-height:120px;overflow-y:auto;border:1px solid #cbd5e1;border-radius:4px;background:#fff;padding:4px;">`;
    if (activeBlk.terms.length === 0) {
      html += `<div style="font-size:11px;color:#94a3b8;padding:6px;text-align:center;">No predictors in Block ${activeBlk.blockNumber}</div>`;
    } else {
      for (let i = 0; i < activeBlk.terms.length; i++) {
        const term = activeBlk.terms[i];
        const isInt = term.includes("*");
        const chipBg = isInt ? "#fef3c7" : "#eff6ff";
        const chipBdr = isInt ? "#fcd34d" : "#bfdbfe";
        const dupWarn = usedInOtherBlocks.has(term) ? " (dup)" : "";
        html += `<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;padding:3px 6px;margin-bottom:3px;border-radius:4px;background:${chipBg};border:1px solid ${chipBdr};font-size:11.5px;">`;
        html += `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escHtml(term)}">${escHtml(term)}${dupWarn}</span>`;
        html += `<button type="button" class="bl-rm-term" data-idx="${i}" style="border:none;background:none;color:#dc2626;font-weight:700;cursor:pointer;font-size:13px;line-height:1;padding:0 2px;">&times;</button>`;
        html += `</div>`;
      }
    }
    html += `</div></div>`;

    // 3. Predictor Scale & All 7 SPSS Categorical Contrasts
    if (allBaseUsed.length > 0) {
      html += `<div style="${cardStyle}">`;
      html += `<div style="font-size:11px;font-weight:700;color:#1e3a8a;margin-bottom:6px;">Predictor Scale &amp; Categorical Contrast (SPSS)</div>`;
      html += `<div style="max-height:170px;overflow-y:auto;display:flex;flex-direction:column;gap:6px;padding-right:2px;">`;
      for (const vName of allBaseUsed) {
        const meta = varMap.get(vName);
        const autoFac = meta ? (meta.dataType === "string" || meta.measure === "nominal" || meta.measure === "ordinal") : false;
        const ov = c.factorOverrides[vName] || {};
        const isFac = ov.isFactor !== undefined ? Boolean(ov.isFactor) : autoFac;
        const ref = ov.reference || "last";
        const isStringCol = meta && meta.dataType === "string";
        let coding = ov.coding || "indicator";
        if (coding === "polynomial" && isStringCol) coding = "indicator";
        const showRef = CONTRASTS_WITH_REF.has(coding);

        html += `<div style="background:#fff;border:1px solid #e2e8f0;border-radius:4px;padding:6px 7px;">`;
        html += `<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:${isFac ? "5px" : "0"};">`;
        html += `<span style="font-size:11.5px;font-weight:600;color:#0f172a;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escHtml(vName)}">${escHtml(vName)}</span>`;
        html += `<select class="bl-var-type" data-var="${escHtml(vName)}" style="min-width:0;max-width:115px;padding:2px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:3px;background:#fff;">`;
        if (!isStringCol) {
          html += `<option value="cov"${!isFac ? " selected" : ""}>Covariate</option>`;
        }
        html += `<option value="fac"${isFac ? " selected" : ""}>Factor</option>`;
        html += `</select></div>`;

        if (isFac) {
          html += `<div style="display:flex;gap:5px;">`;
          html += `<select class="bl-var-coding" data-var="${escHtml(vName)}" style="flex:1;min-width:0;padding:3px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:3px;background:#fff;">`;
          for (const ct of SPSS_CONTRASTS) {
            if (ct.numericOnly && isStringCol) continue;
            html += `<option value="${ct.id}"${coding === ct.id ? " selected" : ""}>${escHtml(ct.label)}</option>`;
          }
          html += `</select>`;

          if (showRef) {
            html += `<select class="bl-var-ref" data-var="${escHtml(vName)}" style="flex:1;min-width:0;padding:3px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:3px;background:#fffbeb;">`;
            html += `<option value="last"${ref === "last" ? " selected" : ""}>Ref: Last</option>`;
            html += `<option value="first"${ref === "first" ? " selected" : ""}>Ref: First</option>`;
            html += `</select>`;
          }
          html += `</div>`;
        }
        html += `</div>`;
      }
      html += `</div></div>`;
    }

    // 4. Optional Weights & Cluster Variable (STATA Parity)
    html += `<div style="${cardStyle}margin-bottom:4px;">`;
    html += `<div style="font-size:11px;font-weight:700;color:#475569;margin-bottom:6px;">Optional Weight &amp; Cluster Variables</div>`;
    html += `<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">`;
    html += `<div><label style="${lblStyle}">Weight (WLS)</label><select id="bl-weight-sel" style="${selStyle}">`;
    html += `<option value="">(None)</option>`;
    for (const v of numericVars) {
      if (v.name === c.dependent) continue;
      html += `<option value="${escHtml(v.name)}"${v.name === c.weightVar ? " selected" : ""}>${escHtml(v.name)}</option>`;
    }
    html += `</select></div>`;

    html += `<div><label style="${lblStyle}">Cluster ID (VCE)</label><select id="bl-cluster-sel" style="${selStyle}">`;
    html += `<option value="">(None)</option>`;
    for (const v of varList) {
      if (v.name === c.dependent) continue;
      html += `<option value="${escHtml(v.name)}"${v.name === c.clusterVar ? " selected" : ""}>${escHtml(v.name)}</option>`;
    }
    html += `</select></div>`;
    html += `</div></div>`;

    mountEl.innerHTML = html;

    // Helper: sync selection styling on listbox items without re-rendering DOM
    const updateSelBadge = () => {
      const badge = mountEl.querySelector("#bl-sel-count");
      if (badge) {
        badge.textContent = `${selectedOrder.length} selected`;
        badge.style.color = selectedOrder.length > 0 ? "#1d4ed8" : "#64748b";
      }
    };

    const toggleItemSelection = (itemEl) => {
      const vn = itemEl.getAttribute("data-var");
      const pos = selectedOrder.indexOf(vn);
      const chk = itemEl.querySelector(".bl-avail-chk");
      if (pos === -1) {
        selectedOrder.push(vn);
        itemEl.style.background = "#dbeafe";
        itemEl.style.borderColor = "#93c5fd";
        itemEl.style.fontWeight = "600";
        if (chk) {
          chk.style.background = "#1d4ed8";
          chk.style.borderColor = "#1d4ed8";
          chk.textContent = "✓";
        }
      } else {
        selectedOrder.splice(pos, 1);
        itemEl.style.background = "#fff";
        itemEl.style.borderColor = "transparent";
        itemEl.style.fontWeight = "400";
        if (chk) {
          chk.style.background = "#fff";
          chk.style.borderColor = "#cbd5e1";
          chk.textContent = "";
        }
      }
      updateSelBadge();
    };

    mountEl.querySelectorAll(".bl-avail-item").forEach((itemEl) => {
      itemEl.addEventListener("click", () => toggleItemSelection(itemEl));
      itemEl.addEventListener("dblclick", () => {
        const vn = itemEl.getAttribute("data-var");
        if (vn && !activeBlk.terms.includes(vn)) {
          activeBlk.terms.push(vn);
          clearErrors();
          rerender();
        }
      });
    });

    const filterInput = mountEl.querySelector("#bl-avail-filter");
    if (filterInput) {
      filterInput.addEventListener("input", () => {
        const q = filterInput.value.trim().toLowerCase();
        mountEl.querySelectorAll(".bl-avail-item").forEach((itemEl) => {
          const vn = (itemEl.getAttribute("data-var") || "").toLowerCase();
          itemEl.style.display = !q || vn.includes(q) ? "flex" : "none";
        });
      });
    }

    const depSel = mountEl.querySelector("#bl-dep-sel");
    if (depSel) {
      depSel.addEventListener("change", () => {
        c.dependent = depSel.value || null;
        c.eventCategory = "__auto_last__";
        if (c.dependent) {
          if (c.weightVar === c.dependent) c.weightVar = null;
          if (c.clusterVar === c.dependent) c.clusterVar = null;
          for (const b of c.blocks) {
            b.terms = b.terms.filter((t) => !parseTermParts(t).includes(c.dependent));
          }
        }
        clearErrors();
        rerender();
      });
    }

    const evSel = mountEl.querySelector("#bl-event-sel");
    if (evSel) {
      evSel.addEventListener("change", () => {
        c.eventCategory = evSel.value;
        clearErrors();
      });
    }

    mountEl.querySelectorAll(".bl-blk-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        c.activeBlock = Number(btn.getAttribute("data-blk"));
        rerender();
      });
    });

    const methSel = mountEl.querySelector("#bl-method-sel");
    if (methSel) {
      methSel.addEventListener("change", () => {
        activeBlk.method = methSel.value;
        clearErrors();
      });
    }

    const addBtn = mountEl.querySelector("#bl-btn-add");
    if (addBtn) {
      addBtn.addEventListener("click", () => {
        if (selectedOrder.length === 0) {
          if (toast) toast("Click one or more variables in Available Variables first.", "info");
          return;
        }
        for (const v of selectedOrder) {
          if (!activeBlk.terms.includes(v)) activeBlk.terms.push(v);
        }
        clearErrors();
        rerender();
      });
    }

    const intBtn = mountEl.querySelector("#bl-btn-interact");
    if (intBtn) {
      intBtn.addEventListener("click", () => {
        if (selectedOrder.length < 2) {
          if (toast) toast("Click 2 or more variables in Available Variables to create an interaction.", "warning");
          return;
        }
        const intTerm = selectedOrder.join("*");
        if (!activeBlk.terms.includes(intTerm)) {
          activeBlk.terms.push(intTerm);
        }
        clearErrors();
        rerender();
      });
    }

    const clearBlkBtn = mountEl.querySelector("#bl-btn-clear-blk");
    if (clearBlkBtn) {
      clearBlkBtn.addEventListener("click", () => {
        activeBlk.terms = [];
        clearErrors();
        rerender();
      });
    }

    mountEl.querySelectorAll(".bl-rm-term").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-idx"));
        if (idx >= 0 && idx < activeBlk.terms.length) {
          activeBlk.terms.splice(idx, 1);
          clearErrors();
          rerender();
        }
      });
    });

    mountEl.querySelectorAll(".bl-var-type").forEach((sel) => {
      sel.addEventListener("change", () => {
        const vn = sel.getAttribute("data-var");
        c.factorOverrides[vn] = {
          ...(c.factorOverrides[vn] || {}),
          isFactor: sel.value === "fac"
        };
        clearErrors();
        rerender();
      });
    });

    mountEl.querySelectorAll(".bl-var-coding").forEach((sel) => {
      sel.addEventListener("change", () => {
        const vn = sel.getAttribute("data-var");
        c.factorOverrides[vn] = {
          ...(c.factorOverrides[vn] || {}),
          isFactor: true,
          coding: sel.value
        };
        clearErrors();
        rerender(); // Re-render to show/hide Ref: Last/First depending on contrast type
      });
    });

    mountEl.querySelectorAll(".bl-var-ref").forEach((sel) => {
      sel.addEventListener("change", () => {
        const vn = sel.getAttribute("data-var");
        c.factorOverrides[vn] = {
          ...(c.factorOverrides[vn] || {}),
          isFactor: true,
          reference: sel.value
        };
        clearErrors();
      });
    });

    const wSel = mountEl.querySelector("#bl-weight-sel");
    if (wSel) {
      wSel.addEventListener("change", () => {
        c.weightVar = wSel.value || null;
        clearErrors();
        rerender();
      });
    }

    const clSel = mountEl.querySelector("#bl-cluster-sel");
    if (clSel) {
      clSel.addEventListener("change", () => {
        c.clusterVar = clSel.value || null;
        clearErrors();
        rerender();
      });
    }
  },

  /* --------------------------------------------------------------------------
   * VALIDATION
   * -------------------------------------------------------------------------- */

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const c = ensureCustomState(config.custom);
    const opts = config.options || {};

    if (!c.dependent) {
      errors.push("Please select a binary Dependent Variable (Y).");
    }

    const allBaseVars = getAllBaseVarsFromBlocks(c.blocks);
    const totalTerms = c.blocks.reduce((acc, b) => acc + (b.terms ? b.terms.length : 0), 0);
    if (totalTerms === 0) {
      errors.push("Please add at least one predictor or interaction term to Block 1, Block 2, or Block 3.");
    }

    if (c.dependent && allBaseVars.includes(c.dependent)) {
      errors.push(`Dependent variable "${c.dependent}" cannot also be entered as a predictor.`);
    }

    const anyStepwise = c.blocks.some((b) => b.terms.length > 0 && b.method !== "enter");
    const pEntry = Number(opts.pEntry ?? 0.05);
    const pRemoval = Number(opts.pRemoval ?? 0.10);
    if (anyStepwise && !(pEntry < pRemoval)) {
      errors.push("Stepwise entry probability (PIN) must be strictly less than removal probability (POUT).");
    }

    if (opts.vceType === "cluster" && !c.clusterVar) {
      errors.push("Cluster-Robust VCE requires selecting a Cluster ID variable.");
    }

    if (errors.length > 0) {
      return { valid: false, errors, warnings };
    }

    const needed = [c.dependent, ...allBaseVars];
    if (c.weightVar) needed.push(c.weightVar);
    if (c.clusterVar) needed.push(c.clusterVar);

    for (const vn of needed) {
      if (!dataContext.getVariableMeta(vn)) {
        errors.push(`Variable "${vn}" was not found in the active dataset.`);
      }
    }
    if (errors.length > 0) return { valid: false, errors, warnings };

    for (const vn of allBaseVars) {
      const meta = dataContext.getVariableMeta(vn);
      const ov = c.factorOverrides[vn] || {};
      const autoFac = meta.dataType === "string" || meta.measure === "nominal" || meta.measure === "ordinal";
      const isFac = ov.isFactor !== undefined ? Boolean(ov.isFactor) : autoFac;
      if (!isFac && meta.dataType !== "number") {
        errors.push(`String variable "${vn}" must be configured as a Factor (categorical predictor).`);
      }
    }

    const sample = extractListwiseSample(dataContext, needed);
    if (sample.nUsed < 5) {
      errors.push(`Insufficient complete observations after listwise deletion (n = ${sample.nUsed}; minimum 5 required).`);
      return { valid: false, errors, warnings };
    }

    const depCheck = resolveDependentBinary(
      dataContext,
      c.dependent,
      sample.rawCols[c.dependent],
      sample.usedIndices,
      c.eventCategory
    );
    if (!depCheck.valid) {
      errors.push(`Dependent variable "${c.dependent}" must have exactly 2 unique non-missing values (found ${depCheck.uniq.length}).`);
    }

    if (c.weightVar) {
      const wCol = sample.rawCols[c.weightVar];
      for (const idx of sample.usedIndices) {
        const w = Number(wCol[idx]);
        if (!Number.isFinite(w) || w <= 0) {
          errors.push(`Weight variable "${c.weightVar}" contains non-positive or non-numeric values.`);
          break;
        }
      }
    }

    if (c.clusterVar && opts.vceType === "cluster") {
      const clVals = sortUniqueValues(sample.usedIndices.map((idx) => sample.rawCols[c.clusterVar][idx]));
      if (clVals.length < 2) {
        errors.push(`Cluster variable "${c.clusterVar}" must have at least 2 clusters (found ${clVals.length}).`);
      } else if (clVals.length < 10) {
        warnings.push(`Few clusters detected (${clVals.length}); Cluster-Robust standard errors may be downward-biased.`);
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  /* --------------------------------------------------------------------------
   * EXECUTION ENGINE
   * -------------------------------------------------------------------------- */

  async run(dataContext, config, runtime) {
    const c = ensureCustomState(config.custom);
    const opts = config.options || {};

    const includeConstant = opts.includeConstant !== false;
    const vceType = opts.vceType || "conventional";
    const cutoff = Math.min(0.99, Math.max(0.01, Number(opts.cutoff ?? 0.5)));
    const centerInteractions = Boolean(opts.centerInteractions);
    const pEntry = Number(opts.pEntry ?? 0.05);
    const pRemoval = Number(opts.pRemoval ?? 0.10);
    const maxIter = Math.max(10, Math.min(200, Math.round(Number(opts.maxIter ?? 25))));
    const ciLevel = Math.min(99.9, Math.max(50, Number(opts.ciLevel ?? 95)));
    const casewiseThreshold = Math.max(1, Number(opts.casewiseThreshold ?? 2.0));

    const allBaseVars = getAllBaseVarsFromBlocks(c.blocks);
    const interactionVarsSet = getInteractionBaseVarsSet(c.blocks);

    const needed = [c.dependent, ...allBaseVars];
    if (c.weightVar) needed.push(c.weightVar);
    if (c.clusterVar) needed.push(c.clusterVar);

    const sample = extractListwiseSample(dataContext, needed);
    const { rawCols, usedIndices, nTotal, nUsed, nExcluded } = sample;

    const dep = resolveDependentBinary(
      dataContext,
      c.dependent,
      rawCols[c.dependent],
      usedIndices,
      c.eventCategory
    );

    const weights = c.weightVar
      ? usedIndices.map((idx) => Number(rawCols[c.weightVar][idx]))
      : new Array(nUsed).fill(1);

    const clusterIds = c.clusterVar
      ? usedIndices.map((idx) => rawCols[c.clusterVar][idx])
      : null;

    const obsMatrixObj = {};
    for (const vn of allBaseVars) {
      const col = rawCols[vn];
      obsMatrixObj[vn] = usedIndices.map((idx) => col[idx]);
    }

    const varSpecs = buildVariableSpecs({
      dataContext,
      baseVarNames: allBaseVars,
      rawColumns: rawCols,
      usedIndices,
      weights,
      factorMap: c.factorOverrides,
      defaultReference: "last",
      defaultCoding: "indicator",
      centerInteractions,
      interactionVarsSet
    });

    const activeBlocksInput = c.blocks.filter((b) => b.terms && b.terms.length > 0);
    const hier = runHierarchicalBinaryGlm({
      blocks: activeBlocksInput,
      varSpecs,
      obsMatrixObj,
      y: dep.y,
      weights,
      link: "logit",
      includeConstant,
      maxIter,
      pEntry,
      pRemoval
    });

    const { finalDm, finalFit, fitNull, dmNull, blockResults, sumWeights } = hier;

    const vceRes = computeGlmVce({
      fit: finalFit,
      X: finalDm.X,
      vceType,
      clusterIds
    });

    const outputBlocks = [];

    if (!finalFit.converged) {
      outputBlocks.push({
        id: "notice_convergence",
        type: "notice",
        level: "warning",
        message: `Estimation did not fully converge within ${maxIter} Fisher scoring iterations. Consider increasing Maximum iterations or inspecting predictor collinearity/separation.`
      });
    }
    if (finalFit.separationWarning) {
      outputBlocks.push({
        id: "notice_separation",
        type: "notice",
        level: "warning",
        message: "Potential complete or quasi-complete separation detected (large parameter estimates or standard errors). Wald p-values may exhibit the Hauck-Donner effect; enable Type III (Drop-1) Likelihood Ratio tests for reliable inference."
      });
    }
    if (finalFit.aliased.some(Boolean)) {
      outputBlocks.push({
        id: "notice_aliasing",
        type: "notice",
        level: "info",
        message: "One or more predictor columns are linearly dependent (collinear) and were aliased to 0 via rank-revealing QR decomposition."
      });
    }
    if (c.weightVar) {
      const weightParity = vceType === "conventional"
        ? "Conventional VCE corresponds to R glm(weights) / STATA iweight."
        : "Sandwich/Cluster VCE corresponds to STATA pweight pseudolikelihood.";
      outputBlocks.push({
        id: "notice_weights",
        type: "notice",
        level: "info",
        message: `Weighted likelihood estimation applied using "${c.weightVar}" (Sum of weights = ${sumWeights.toFixed(3)}). ${weightParity}`
      });
    }

    // ------------------------------------------------------------------------
    // 1. CASE PROCESSING SUMMARY & DEPENDENT VARIABLE ENCODING
    // ------------------------------------------------------------------------
    if (opts.showCaseSummary !== false) {
      let w0 = 0, w1 = 0;
      for (let i = 0; i < nUsed; i++) {
        if (dep.y[i] === 1) w1 += weights[i];
        else w0 += weights[i];
      }

      outputBlocks.push({
        id: "tbl_case_summary",
        type: "table",
        title: "Case Processing Summary",
        columns: [
          { key: "status", label: "Unweighted Cases", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "pct", label: "Percent (%)", align: "right", format: "number", decimals: 1 }
        ],
        rows: [
          { status: "Included in Analysis", n: nUsed, pct: nTotal > 0 ? (100 * nUsed) / nTotal : 0 },
          { status: "Missing Cases (Listwise)", n: nExcluded, pct: nTotal > 0 ? (100 * nExcluded) / nTotal : 0 },
          { status: "Total", n: nTotal, pct: 100.0 }
        ],
        footnotes: []
      });

      outputBlocks.push({
        id: "tbl_dv_encoding",
        type: "table",
        title: `Dependent Variable Encoding (${c.dependent})`,
        columns: [
          { key: "orig", label: "Original Category", align: "left", format: "text" },
          { key: "internal", label: "Internal Value", align: "right", format: "integer" },
          { key: "freq", label: c.weightVar ? "Weighted N" : "Frequency", align: "right", format: c.weightVar ? "number" : "integer", decimals: 2 },
          { key: "pct", label: "Percent (%)", align: "right", format: "number", decimals: 1 }
        ],
        rows: [
          { orig: dep.nonEventLabel, internal: 0, freq: w0, pct: sumWeights > 0 ? (100 * w0) / sumWeights : 0 },
          { orig: dep.eventLabel, internal: 1, freq: w1, pct: sumWeights > 0 ? (100 * w1) / sumWeights : 0 }
        ],
        footnotes: [`Note. Modeled event probability is P(${c.dependent} = ${dep.eventLabel}).`]
      });
    }

    // ------------------------------------------------------------------------
    // 2. CATEGORICAL VARIABLES CODINGS (ALL 7 SPSS CONTRASTS)
    // ------------------------------------------------------------------------
    const factorSpecs = allBaseVars.map((vn) => varSpecs[vn]).filter((sp) => sp && sp.isFactor);
    if (opts.showCategoricalCodings !== false && factorSpecs.length > 0) {
      const maxDf = Math.max(...factorSpecs.map((sp) => sp.df));
      const codingCols = [
        { key: "variable", label: "Factor", align: "left", format: "text" },
        { key: "category", label: "Category", align: "left", format: "text" },
        { key: "freq", label: "Frequency", align: "right", format: c.weightVar ? "number" : "integer", decimals: 2 },
        { key: "scheme", label: "Contrast", align: "left", format: "text" }
      ];
      for (let m = 0; m < maxDf; m++) {
        codingCols.push({ key: `c_${m}`, label: `(${m + 1})`, align: "right", format: "number", decimals: 3 });
      }

      const codingRows = [];
      let anyRefShown = false;
      for (const sp of factorSpecs) {
        const schemeText = sp.hasReference
          ? `${sp.codingLabel} (${sp.reference === "first" ? "First" : "Last"})`
          : sp.codingLabel;
        if (sp.hasReference) anyRefShown = true;

        for (let k = 0; k < sp.levels.length; k++) {
          const isRef = sp.hasReference && k === sp.refIdx;
          const row = {
            variable: k === 0 ? sp.name : "",
            category: isRef ? `${sp.levelLabels[k]} [Ref]` : sp.levelLabels[k],
            freq: sp.levelFreqs[k],
            scheme: k === 0 ? schemeText : ""
          };
          for (let m = 0; m < maxDf; m++) {
            row[`c_${m}`] = m < sp.df ? sp.contrastMat[k][m] : null;
          }
          codingRows.push(row);
        }
      }

      outputBlocks.push({
        id: "tbl_cat_codings",
        type: "table",
        title: "Categorical Variables Codings",
        columns: codingCols,
        rows: codingRows,
        footnotes: anyRefShown
          ? ["Note. Parameter coding follows IBM SPSS contrast definitions. [Ref] indicates the reference category."]
          : ["Note. Parameter coding follows IBM SPSS contrast definitions."]
      });
    }

    // ------------------------------------------------------------------------
    // 3. BLOCK 0: BEGINNING BLOCK (NULL MODEL & RAO'S SCORE TEST)
    // ------------------------------------------------------------------------
    if (opts.showBlock0) {
      const nullClass = computeClassificationMetrics(dep.y, fitNull.mu, weights, cutoff);
      const nullParams = buildParameterTableRows({
        dm: dmNull,
        fit: fitNull,
        covMatrix: fitNull.covConv,
        link: "logit",
        ciLevel
      });

      if (nullParams.length > 0) {
        outputBlocks.push({
          id: "tbl_block0_eq",
          type: "table",
          title: "Block 0: Variables in the Equation (Null Model)",
          columns: [
            { key: "term", label: "Variable", align: "left", format: "text" },
            { key: "b", label: "B", align: "right", format: "number", decimals: 3 },
            { key: "se", label: "S.E.", align: "right", format: "number", decimals: 3 },
            { key: "wald", label: "Wald", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "expB", label: "Exp(B)", align: "right", format: "number", decimals: 3 }
          ],
          rows: nullParams,
          footnotes: [
            `Note. Block 0 -2 Log Likelihood = ${fitNull.deviance.toFixed(3)}; Null classification accuracy = ${nullClass.accuracy.toFixed(1)}% (cutoff = ${cutoff.toFixed(2)}).`
          ]
        });
      }

      const b0Rows = hier.block0Excluded.rows.map((r) => ({
        term: r.termId,
        score: r.score,
        df: r.df,
        p: r.p
      }));
      if (hier.block0Excluded.overall.df > 0) {
        b0Rows.push({
          term: "Overall Statistics",
          score: hier.block0Excluded.overall.stat,
          df: hier.block0Excluded.overall.df,
          p: hier.block0Excluded.overall.p
        });
      }
      outputBlocks.push({
        id: "tbl_block0_score",
        type: "table",
        title: "Block 0: Variables Not in the Equation (Rao's Score Test)",
        columns: [
          { key: "term", label: "Variable / Term", align: "left", format: "text" },
          { key: "score", label: "Score", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: b0Rows,
        footnotes: ["Note. Evaluated at Block 0 (intercept-only model)."]
      });
    }

    // ------------------------------------------------------------------------
    // 4. OMNIBUS TESTS OF MODEL COEFFICIENTS & MODEL SUMMARY (FIX BUG #2: df >= 0)
    // ------------------------------------------------------------------------
    if (opts.showOmnibusSummary !== false) {
      const omniRows = [];
      const sumRows = [];

      sumRows.push({
        block: "Block 0 (Null)",
        method: "Intercept only",
        neg2LL: fitNull.deviance,
        aic: -2 * fitNull.logLik + 2 * fitNull.rank,
        bic: -2 * fitNull.logLik + Math.log(Math.max(sumWeights, 1)) * fitNull.rank,
        coxSnell: 0,
        nagelkerke: 0,
        mcFadden: 0,
        tjur: 0
      });

      for (const br of blockResults) {
        const lastStep = br.steps.length > 0 ? br.steps[br.steps.length - 1] : null;
        if (lastStep && br.steps.length > 1) {
          omniRows.push({
            block: `Block ${br.blockNumber} (Step ${lastStep.step})`,
            component: "Step",
            chi2: lastStep.stepChi2,
            df: Math.abs(lastStep.stepDf),
            p: lastStep.stepP
          });
        }
        omniRows.push({
          block: `Block ${br.blockNumber}`,
          component: "Block",
          chi2: br.summary.blockChi2,
          df: Math.abs(br.summary.blockDf),
          p: br.summary.blockP
        });
        omniRows.push({
          block: `Block ${br.blockNumber}`,
          component: "Model",
          chi2: br.summary.modelChi2,
          df: Math.abs(br.summary.modelDf),
          p: br.summary.modelP
        });

        sumRows.push({
          block: `Block ${br.blockNumber}`,
          method: br.methodLabel,
          neg2LL: br.summary.neg2LL,
          aic: br.summary.aic,
          bic: br.summary.bic,
          coxSnell: br.summary.coxSnell,
          nagelkerke: br.summary.nagelkerke,
          mcFadden: br.summary.mcFadden,
          tjur: br.summary.tjur
        });
      }

      outputBlocks.push({
        id: "tbl_omnibus",
        type: "table",
        title: "Omnibus Tests of Model Coefficients",
        columns: [
          { key: "block", label: "Block", align: "left", format: "text" },
          { key: "component", label: "Test", align: "left", format: "text" },
          { key: "chi2", label: "Chi-square", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: omniRows,
        footnotes: [
          `Note. Likelihood Ratio Chi-square tests (negative Step Chi-square indicates term removal; SPSS convention). Block 0 -2 Log Likelihood = ${fitNull.deviance.toFixed(3)}.`
        ]
      });

      outputBlocks.push({
        id: "tbl_model_summary",
        type: "table",
        title: "Model Summary & Information Criteria",
        columns: [
          { key: "block", label: "Model", align: "left", format: "text" },
          { key: "method", label: "Method", align: "left", format: "text" },
          { key: "neg2LL", label: "-2 Log Likelihood", align: "right", format: "number", decimals: 3 },
          { key: "aic", label: "AIC", align: "right", format: "number", decimals: 3 },
          { key: "bic", label: "BIC", align: "right", format: "number", decimals: 3 },
          { key: "coxSnell", label: "Cox & Snell R²", align: "right", format: "number", decimals: 3 },
          { key: "nagelkerke", label: "Nagelkerke R²", align: "right", format: "number", decimals: 3 },
          { key: "mcFadden", label: "McFadden R²", align: "right", format: "number", decimals: 3 },
          { key: "tjur", label: "Tjur R²", align: "right", format: "number", decimals: 3 }
        ],
        rows: sumRows,
        footnotes: [
          `Note. Final estimation terminated at iteration ${finalFit.iterations} (${finalFit.converged ? "converged" : "max iterations reached"}).`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 5. STEP-BY-STEP HIERARCHICAL / STEPWISE HISTORY
    // ------------------------------------------------------------------------
    if (opts.showStepHistory) {
      const histRows = [];
      for (const br of blockResults) {
        if (br.steps.length === 0) {
          histRows.push({
            block: `Block ${br.blockNumber} (${br.methodLabel})`,
            step: 0,
            action: "No terms entered",
            term: "—",
            neg2LL: br.summary.neg2LL,
            stepChi2: 0,
            stepDf: 0,
            stepP: NaN,
            nagelkerke: br.summary.nagelkerke
          });
        } else {
          for (const st of br.steps) {
            histRows.push({
              block: `Block ${br.blockNumber} (${br.methodLabel})`,
              step: st.step,
              action: st.action,
              term: st.termChanged,
              neg2LL: st.neg2LL,
              stepChi2: st.stepChi2,
              stepDf: st.stepDf,
              stepP: st.stepP,
              nagelkerke: st.nagelkerke
            });
          }
        }
      }

      outputBlocks.push({
        id: "tbl_step_history",
        type: "table",
        title: "Hierarchical & Stepwise Selection History",
        columns: [
          { key: "block", label: "Block / Method", align: "left", format: "text" },
          { key: "step", label: "Step", align: "right", format: "integer" },
          { key: "action", label: "Action", align: "left", format: "text" },
          { key: "term", label: "Term(s)", align: "left", format: "text" },
          { key: "neg2LL", label: "-2LL", align: "right", format: "number", decimals: 3 },
          { key: "stepChi2", label: "Δ Chi-square", align: "right", format: "number", decimals: 3 },
          { key: "stepDf", label: "Δ df", align: "right", format: "integer" },
          { key: "stepP", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "nagelkerke", label: "Nagelkerke R²", align: "right", format: "number", decimals: 3 }
        ],
        rows: histRows,
        footnotes: [
          `Note. Stepwise criteria: Entry p <= ${pEntry}, Removal p > ${pRemoval}.`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 6. GOODNESS OF FIT (TIE-SAFE HOSMER-LEMESHOW & COVARIATE-PATTERN GoF)
    // ------------------------------------------------------------------------
    if (opts.showHosmerLemeshow) {
      const hl = computeHosmerLemeshow(dep.y, finalFit.mu, weights, 10);
      outputBlocks.push({
        id: "tbl_hl_test",
        type: "table",
        title: "Hosmer and Lemeshow Test",
        columns: [
          { key: "groups", label: "Groups (G)", align: "right", format: "integer" },
          { key: "chi2", label: "Chi-square", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: [{ groups: hl.nGroups, chi2: hl.chi2, df: hl.df, p: hl.p }],
        footnotes: hl.valid
          ? ["Note. Tie-safe predicted probability decile grouping (IBM SPSS algorithm); df = G − 2."]
          : ["Note. Fewer than 3 distinct predicted probability groups were formed; chi-square test is undefined."]
      });

      if (opts.showHlTable && hl.table.length > 0) {
        outputBlocks.push({
          id: "tbl_hl_contingency",
          type: "table",
          title: "Contingency Table for Hosmer and Lemeshow Test",
          columns: [
            { key: "group", label: "Group", align: "right", format: "integer" },
            { key: "obs0", label: `${dep.nonEventLabel} (Obs)`, align: "right", format: "number", decimals: c.weightVar ? 2 : 0 },
            { key: "exp0", label: `${dep.nonEventLabel} (Exp)`, align: "right", format: "number", decimals: 3 },
            { key: "obs1", label: `${dep.eventLabel} (Obs)`, align: "right", format: "number", decimals: c.weightVar ? 2 : 0 },
            { key: "exp1", label: `${dep.eventLabel} (Exp)`, align: "right", format: "number", decimals: 3 },
            { key: "n", label: "Total", align: "right", format: "number", decimals: c.weightVar ? 2 : 0 }
          ],
          rows: hl.table,
          footnotes: []
        });
      }
    }

    if (opts.showCovPatternGof) {
      const gof = computeCovariatePatternGoF(finalDm.X, dep.y, finalFit.mu, weights, finalFit.rank);
      outputBlocks.push({
        id: "tbl_cov_pattern_gof",
        type: "table",
        title: "Goodness-of-Fit Tests (Covariate Patterns)",
        columns: [
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "stat", label: "Chi-square", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: [
          { test: "Pearson Chi-Square", stat: gof.pearsonChi2, df: gof.df, p: gof.pearsonP },
          { test: "Deviance", stat: gof.devianceChi2, df: gof.df, p: gof.devianceP }
        ],
        footnotes: [
          `Note. Computed across J = ${gof.numPatterns} unique covariate patterns (df = J − rank(X) = ${gof.df}; STATA estat gof parity). Asymptotic chi-square approximation requires small J relative to N.`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 7. VARIABLES IN THE EQUATION (FIX BUG #4: EXACT CENTERED FOOTNOTE CHECK)
    // ------------------------------------------------------------------------
    const paramRows = buildParameterTableRows({
      dm: finalDm,
      fit: finalFit,
      covMatrix: vceRes.cov,
      link: "logit",
      ciLevel
    });

    const paramCols = [
      { key: "term", label: "Variable", align: "left", format: "text" },
      { key: "b", label: "B", align: "right", format: "number", decimals: 3 },
      { key: "se", label: "S.E.", align: "right", format: "number", decimals: 3 },
      { key: "wald", label: "Wald", align: "right", format: "number", decimals: 3 },
      { key: "df", label: "df", align: "right", format: "integer" },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
      { key: "expB", label: "Exp(B)", align: "right", format: "number", decimals: 3 }
    ];

    if (opts.showCiExpB) {
      paramCols.push(
        { key: "ciLower", label: `${ciLevel}% CI B (Lower)`, align: "right", format: "number", decimals: 3 },
        { key: "ciUpper", label: `${ciLevel}% CI B (Upper)`, align: "right", format: "number", decimals: 3 },
        { key: "expCiLower", label: `${ciLevel}% CI Exp(B) Lower`, align: "right", format: "number", decimals: 3 },
        { key: "expCiUpper", label: `${ciLevel}% CI Exp(B) Upper`, align: "right", format: "number", decimals: 3 }
      );
    }

    // Check whether any continuous covariate actually retained in the final model was mean-centered
    const finalCenteredVars = [];
    for (const termId of hier.finalTerms) {
      for (const pName of parseTermParts(termId)) {
        if (varSpecs[pName]?.centered && !finalCenteredVars.includes(pName)) {
          finalCenteredVars.push(pName);
        }
      }
    }

    const paramNotes = [
      `Note. Standard errors: ${vceRes.vceLabel}. Exp(B) represents Odds Ratio for P(${c.dependent} = ${dep.eventLabel}).`
    ];
    if (finalCenteredVars.length > 0) {
      paramNotes.push(`Mean-centered interaction covariate(s): ${finalCenteredVars.join(", ")} (indicated by '(c)').`);
    }

    outputBlocks.push({
      id: "tbl_variables_in_eq",
      type: "table",
      title: "Variables in the Equation (Final Model)",
      columns: paramCols,
      rows: paramRows,
      footnotes: paramNotes
    });

    // ------------------------------------------------------------------------
    // 8. TYPE III (DROP-1) LIKELIHOOD RATIO TESTS
    // ------------------------------------------------------------------------
    if (opts.showTypeIII && hier.finalTerms.length > 0) {
      const lrRows = computeTypeIIILrTests({
        finalTerms: hier.finalTerms,
        finalFit,
        varSpecs,
        obsMatrixObj,
        y: dep.y,
        weights,
        link: "logit",
        includeConstant,
        maxIter
      });

      outputBlocks.push({
        id: "tbl_type3_lr",
        type: "table",
        title: "Type III (Drop-1) Likelihood Ratio Tests",
        columns: [
          { key: "termId", label: "Effect", align: "left", format: "text" },
          { key: "neg2LLReduced", label: "-2LL of Reduced Model", align: "right", format: "number", decimals: 3 },
          { key: "lrChi2", label: "LR Chi-square", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: lrRows,
        footnotes: ["Note. Each test compares the full final model against a reduced model omitting the specified term."]
      });
    }

    // ------------------------------------------------------------------------
    // 9. AVERAGE MARGINAL EFFECTS (AME — STATA `margins, dydx(*)` PARITY)
    // ------------------------------------------------------------------------
    if (opts.showAme && hier.finalTerms.length > 0) {
      const ameRows = computeAverageMarginalEffects({
        finalDm,
        finalFit,
        covMatrix: vceRes.cov,
        obsMatrixObj,
        weights,
        link: "logit",
        ciLevel
      });

      outputBlocks.push({
        id: "tbl_ame",
        type: "table",
        title: "Average Marginal Effects (AME)",
        columns: [
          { key: "label", label: "Predictor", align: "left", format: "text" },
          { key: "type", label: "Effect Type", align: "left", format: "text" },
          { key: "ame", label: "AME (dy/dx)", align: "right", format: "number", decimals: 4 },
          { key: "se", label: "Delta S.E.", align: "right", format: "number", decimals: 4 },
          { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ciLower", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 4 },
          { key: "ciUpper", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 4 }
        ],
        rows: ameRows,
        footnotes: [
          `Note. Average change in P(${c.dependent} = ${dep.eventLabel}). Standard errors computed via Delta method using ${vceRes.vceLabel} VCE (STATA margins parity).`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 10. MULTICOLLINEARITY (VIF / GVIF & TOLERANCE — R `car::vif` PARITY)
    // ------------------------------------------------------------------------
    if (opts.showVif) {
      const vifRows = computeGlmVif(finalDm, finalFit);
      if (vifRows.length > 0) {
        outputBlocks.push({
          id: "tbl_vif",
          type: "table",
          title: "Multicollinearity Diagnostics (Information-Weighted VIF / GVIF)",
          columns: [
            { key: "termId", label: "Term", align: "left", format: "text" },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "gvif", label: "GVIF", align: "right", format: "number", decimals: 3 },
            { key: "gvifScaled", label: "GVIF^(1/(2·df))", align: "right", format: "number", decimals: 3 },
            { key: "vif", label: "VIF (Equiv.)", align: "right", format: "number", decimals: 3 },
            { key: "tolerance", label: "Tolerance", align: "right", format: "number", decimals: 3 }
          ],
          rows: vifRows,
          footnotes: ["Note. Generalized VIF computed from the Fisher information correlation matrix of non-intercept parameters (R car::vif parity). For df = 1, GVIF equals standard VIF."]
        });
      } else {
        outputBlocks.push({
          id: "notice_vif_skip",
          type: "notice",
          level: "info",
          message: "Multicollinearity diagnostics (VIF/GVIF) require at least 2 non-aliased predictor parameters in the final model."
        });
      }
    }

    // ------------------------------------------------------------------------
    // 11. VARIABLES NOT IN THE EQUATION (FINAL MODEL RAO'S SCORE TEST)
    // ------------------------------------------------------------------------
    if (opts.showNotInEq) {
      const excl = hier.finalExcludedStats;
      if (excl.rows.length > 0) {
        const rows = excl.rows.map((r) => ({
          term: r.termId,
          score: r.score,
          df: r.df,
          p: r.p
        }));
        if (excl.overall.df > 0) {
          rows.push({
            term: "Overall Statistics",
            score: excl.overall.stat,
            df: excl.overall.df,
            p: excl.overall.p
          });
        }
        outputBlocks.push({
          id: "tbl_not_in_eq",
          type: "table",
          title: "Variables Not in the Equation (Final Model — Rao's Score Test)",
          columns: [
            { key: "term", label: "Excluded Term", align: "left", format: "text" },
            { key: "score", label: "Score", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows,
          footnotes: ["Note. Evaluates candidate terms specified in Blocks 1–3 that were not retained in the final model."]
        });
      } else {
        outputBlocks.push({
          id: "notice_not_in_eq_empty",
          type: "notice",
          level: "info",
          message: "All specified predictor terms were retained in the final model; no excluded variables remain."
        });
      }
    }

    // ------------------------------------------------------------------------
    // 12. PARAMETER COVARIANCE & CORRELATION MATRICES (STRICTLY SYMMETRIC)
    // ------------------------------------------------------------------------
    if (opts.showCovMatrix || opts.showCorMatrix) {
      const mats = buildCovCorMatrices(finalDm, finalFit, vceRes.cov);
      const baseColDefs = mats.headers.map((h, i) => ({
        key: `c_${i}`,
        label: h,
        align: i === 0 ? "left" : "right",
        format: i === 0 ? "text" : "number",
        decimals: 3
      }));

      if (opts.showCovMatrix) {
        const covColDefs = baseColDefs.map((cd, i) => (i === 0 ? cd : { ...cd, decimals: 5 }));
        const covTableRows = mats.covRows.map((arr) => {
          const obj = {};
          arr.forEach((v, i) => { obj[`c_${i}`] = v; });
          return obj;
        });
        outputBlocks.push({
          id: "tbl_cov_matrix",
          type: "table",
          title: "Parameter Covariance Matrix",
          columns: covColDefs,
          rows: covTableRows,
          footnotes: [`Note. Variance-covariance matrix of parameter estimates (${vceRes.vceLabel}).`]
        });
      }

      if (opts.showCorMatrix) {
        const corColDefs = baseColDefs.map((cd, i) => (i === 0 ? cd : { ...cd, decimals: 3 }));
        const corTableRows = mats.corRows.map((arr) => {
          const obj = {};
          arr.forEach((v, i) => { obj[`c_${i}`] = v; });
          return obj;
        });
        outputBlocks.push({
          id: "tbl_cor_matrix",
          type: "table",
          title: "Parameter Correlation Matrix",
          columns: corColDefs,
          rows: corTableRows,
          footnotes: [`Note. Correlation matrix of parameter estimates (${vceRes.vceLabel}).`]
        });
      }
    }

    // ------------------------------------------------------------------------
    // 13. CLASSIFICATION TABLE & EXTENDED PERFORMANCE / ROC AUC (DELONG)
    // ------------------------------------------------------------------------
    const classRes = computeClassificationMetrics(dep.y, finalFit.mu, weights, cutoff);
    const needRoc = Boolean(opts.showExtendedMetrics || opts.plotRoc);
    const rocRes = needRoc ? computeRocAndDeLongAuc(dep.y, finalFit.mu, weights, ciLevel) : null;

    if (opts.showClassification !== false) {
      const fmtCount = c.weightVar ? "number" : "integer";
      outputBlocks.push({
        id: "tbl_classification",
        type: "table",
        title: "Classification Table",
        columns: [
          { key: "obs", label: `Observed (${c.dependent})`, align: "left", format: "text" },
          { key: "pred0", label: `Predicted: ${dep.nonEventLabel}`, align: "right", format: fmtCount, decimals: 2 },
          { key: "pred1", label: `Predicted: ${dep.eventLabel}`, align: "right", format: fmtCount, decimals: 2 },
          { key: "pct", label: "Percentage Correct (%)", align: "right", format: "number", decimals: 1 }
        ],
        rows: [
          { obs: dep.nonEventLabel, pred0: classRes.tn, pred1: classRes.fp, pct: classRes.specificity },
          { obs: dep.eventLabel, pred0: classRes.fn, pred1: classRes.tp, pct: classRes.sensitivity },
          { obs: "Overall Percentage", pred0: null, pred1: null, pct: classRes.accuracy }
        ],
        footnotes: [`Note. The cut value is ${cutoff.toFixed(2)}.`]
      });
    }

    if (opts.showExtendedMetrics) {
      outputBlocks.push({
        id: "tbl_extended_metrics",
        type: "table",
        title: "Performance & ROC AUC Metrics",
        columns: [
          { key: "metric", label: "Metric", align: "left", format: "text" },
          { key: "val", label: "Value", align: "right", format: "number", decimals: 4 },
          { key: "detail", label: "Additional Statistics", align: "left", format: "text" }
        ],
        rows: [
          {
            metric: "ROC Area Under Curve (AUC)",
            val: rocRes.auc,
            detail: rocRes.valid
              ? `DeLong SE = ${rocRes.seDeLong.toFixed(4)}; ${ciLevel}% CI [${rocRes.ciLower.toFixed(4)}, ${rocRes.ciUpper.toFixed(4)}]; p = ${rocRes.pNull < 0.001 ? "< .001" : rocRes.pNull.toFixed(4)}`
              : "Undefined"
          },
          { metric: "Sensitivity (Recall / TPR)", val: classRes.sensitivity / 100, detail: `${classRes.sensitivity.toFixed(2)}%` },
          { metric: "Specificity (TNR)", val: classRes.specificity / 100, detail: `${classRes.specificity.toFixed(2)}%` },
          { metric: "Precision (PPV)", val: classRes.ppv / 100, detail: Number.isFinite(classRes.ppv) ? `${classRes.ppv.toFixed(2)}%` : "—" },
          { metric: "Negative Predictive Value (NPV)", val: classRes.npv / 100, detail: Number.isFinite(classRes.npv) ? `${classRes.npv.toFixed(2)}%` : "—" },
          { metric: "F1-Score", val: classRes.f1, detail: "Harmonic mean of Precision & Recall" },
          { metric: "Matthews Correlation (MCC)", val: classRes.mcc, detail: "Range [-1, +1]" },
          { metric: "Brier Score", val: classRes.brier, detail: "Mean squared probability error (lower is better)" }
        ],
        footnotes: [
          `Note. AUC standard error and CI computed via exact DeLong (1988) method; p-value tests H0: AUC = 0.50 (tie-corrected Mann-Whitney). Classification metrics evaluated at cutoff = ${cutoff.toFixed(2)}.`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 14. CASEWISE DIAGNOSTICS (FIX BUG #3: WEIGHT-SCALED RESIDUALS & COOK'S D)
    // ------------------------------------------------------------------------
    const needCasewise = Boolean(opts.showCasewise || opts.plotDiagnostics);
    const cwRes = needCasewise
      ? computeCasewiseDiagnostics({
          y: dep.y,
          mu: finalFit.mu,
          weights,
          leverage: finalFit.leverage,
          usedIndices,
          cutoff,
          rank: finalFit.rank,
          threshold: casewiseThreshold
        })
      : null;

    if (opts.showCasewise) {
      if (cwRes.outliers.length > 0) {
        const cwRows = cwRes.outliers.map((rec) => ({
          caseNumber: rec.caseNumber,
          obs: rec.obsY === 1 ? dep.eventLabel : dep.nonEventLabel,
          predProb: rec.predProb,
          predGrp: rec.predGroup === 1 ? dep.eventLabel : dep.nonEventLabel,
          zResid: rec.pearsonResid,
          stdDevResid: rec.stdDevResid,
          leverage: rec.leverage,
          cooksD: rec.cooksD
        }));
        const cwNote = c.weightVar
          ? `Note. Case numbers reflect original 1-based dataset row indices. Weighted residuals scaled by sqrt(w_i) (R glm parity). Cook's D = r_P^2 * h / (rank * (1 − h)^2). ${cwRes.outliers.length} of ${nUsed} cases flagged.`
          : `Note. Case numbers reflect original 1-based dataset row indices. Cook's D = r_P^2 * h / (rank * (1 − h)^2). ${cwRes.outliers.length} of ${nUsed} cases flagged.`;

        outputBlocks.push({
          id: "tbl_casewise",
          type: "table",
          title: `Casewise Diagnostics (|Std. Deviance Residual| > ${casewiseThreshold.toFixed(1)})`,
          columns: [
            { key: "caseNumber", label: "Case (Row)", align: "right", format: "integer" },
            { key: "obs", label: "Observed", align: "left", format: "text" },
            { key: "predProb", label: "Pred. Prob.", align: "right", format: "number", decimals: 4 },
            { key: "predGrp", label: "Predicted", align: "left", format: "text" },
            { key: "zResid", label: "Pearson ZResid", align: "right", format: "number", decimals: 3 },
            { key: "stdDevResid", label: "Std. Dev. Resid.", align: "right", format: "number", decimals: 3 },
            { key: "leverage", label: "Leverage (h)", align: "right", format: "number", decimals: 4 },
            { key: "cooksD", label: "Cook's D", align: "right", format: "number", decimals: 4 }
          ],
          rows: cwRows,
          footnotes: [cwNote]
        });
      } else {
        outputBlocks.push({
          id: "notice_casewise_none",
          type: "notice",
          level: "info",
          message: `Casewise Diagnostics: No observations exceeded |Std. Deviance Residual| > ${casewiseThreshold.toFixed(1)}.`
        });
      }
    }

    // ------------------------------------------------------------------------
    // 15. PUBLICATION-QUALITY SVG PLOTS
    // ------------------------------------------------------------------------
    if (opts.plotRoc && rocRes) {
      outputBlocks.push({
        id: "chart_roc",
        type: "chart",
        title: "ROC Curve",
        renderType: "svg",
        svg: buildRocCurveSVG(rocRes, dep.eventLabel, ciLevel),
        footnotes: ["Note. Diagonal dashed line represents random classification (AUC = 0.50)."]
      });
    }

    if (opts.plotSigmoid) {
      outputBlocks.push({
        id: "chart_sigmoid",
        type: "chart",
        title: "Predicted Probability S-Curve",
        renderType: "svg",
        svg: buildSigmoidCurveSVG({
          X: finalDm.X,
          y: dep.y,
          fit: finalFit,
          covMatrix: vceRes.cov,
          link: "logit",
          ciLevel,
          cutoff,
          eventLabel: dep.eventLabel,
          nonEventLabel: dep.nonEventLabel
        }),
        footnotes: [`Note. Pointwise ${ciLevel}% confidence band computed from ${vceRes.vceLabel} covariance matrix.`]
      });
    }

    if (opts.plotClassification) {
      outputBlocks.push({
        id: "chart_classification",
        type: "chart",
        title: "Observed Groups & Predicted Probabilities Plot",
        renderType: "svg",
        svg: buildClassificationPlotSVG({
          y: dep.y,
          mu: finalFit.mu,
          weights,
          cutoff,
          eventLabel: dep.eventLabel,
          nonEventLabel: dep.nonEventLabel
        }),
        footnotes: [`Note. Stacked frequency distribution across 20 probability bins; cutoff = ${cutoff.toFixed(2)}.`]
      });
    }

    if (opts.plotDiagnostics && cwRes) {
      outputBlocks.push({
        id: "chart_diagnostics",
        type: "chart",
        title: "Residual & Influence Diagnostics Plot",
        renderType: "svg",
        svg: buildInfluenceDiagnosticsSVG(cwRes.allCases, casewiseThreshold),
        footnotes: [`Note. Left: Standardized Deviance Residuals (±${casewiseThreshold.toFixed(1)} reference). Right: Cook's Distance (4/n reference).`]
      });
    }

    const activeBlkLabels = activeBlocksInput.map(
      (b) => `B${b.blockNumber}: ${(SPSS_METHODS.find((m) => m.id === b.method) || {}).label || b.method}`
    );

    return {
      title: "Binary Logistic Regression",
      subtitle: `DV: ${c.dependent} (${dep.eventLabel} vs ${dep.nonEventLabel}) | ${activeBlkLabels.join(" → ")} | VCE: ${vceRes.vceLabel}`,
      meta: { nUsed, nExcluded },
      blocks: outputBlocks
    };
  }
};
