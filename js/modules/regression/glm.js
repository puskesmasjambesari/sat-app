/**
 * js/modules/regression/glm.js
 * Generalized Linear Models (GLMz) Module for SAT (Revised v1.1)
 *
 * Engine: js-worker | Custom Panel: true | 100% English APA Output
 * Integrates glzCore.js + glzDiagnostics.js with full IBM SPSS GENLIN parity
 * plus STATA, R, Python statsmodels, and SAS PROC GENMOD extensions.
 */

import {
  GLZ_MODEL_PRESETS,
  GLZ_DISTRIBUTIONS,
  GLZ_LINKS,
  GLZ_CONTRAST_SCHEMES,
  termKey,
  buildModelTerms,
  prepareGlzDataset,
  fitGlzModel,
  fitNullGlzModel,
  computeGlzVce,
  computeModelEffectTests,
  buildParameterEstimates,
  computeGlzGvif,
  computeGlzEmMeans,
  computeGlzMarginalEffects
} from "./glzCore.js";

import {
  computeGoodnessOfFit,
  computeOmnibusTest,
  computeOverdispersionAndLmTests,
  computePregibonLinkTest,
  computeCasewiseDiagnostics,
  buildResidualsVsFittedSvg,
  buildNormalQQSvg,
  buildInfluenceCookSvg,
  buildCoefficientForestSvg,
  buildEmMeansProfileSvg
} from "./glzDiagnostics.js";

/* ============================================================================
 * 1. UI HELPERS (COLOR-CODED SCALE BADGES & TRANSIENT CHECKBOX STATE)
 * ========================================================================== */

const selectionStateMap = new WeakMap();

function getSelectedSet(config) {
  let set = selectionStateMap.get(config);
  if (!set) {
    set = new Set();
    selectionStateMap.set(config, set);
  }
  return set;
}

function getScaleBadgeMeta(v) {
  if (!v) return { text: "Var", bg: "#f1f5f9", fg: "#475569", bd: "#cbd5e1" };
  if (v.measure === "scale") {
    return { text: "Scale", bg: "#dbeafe", fg: "#1d4ed8", bd: "#93c5fd" };
  }
  if (v.measure === "ordinal") {
    return { text: "Ord", bg: "#ede9fe", fg: "#6d28d9", bd: "#c4b5fd" };
  }
  if (v.measure === "nominal" && (v.uniqueCount ?? 0) > 2) {
    return { text: "Mult", bg: "#fef3c7", fg: "#b45309", bd: "#fcd34d" };
  }
  return { text: "Nom", bg: "#dcfce7", fg: "#15803d", bd: "#86efac" };
}

function makeBadgeSpan(v) {
  const b = getScaleBadgeMeta(v);
  return `<span style="display:inline-block;font-size:10px;font-weight:600;padding:1px 5px;border-radius:3px;background:${b.bg};color:${b.fg};border:1px solid ${b.bd};line-height:1.3;flex-shrink:0;">${b.text}</span>`;
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function syncModelTerms(custom) {
  const allPreds = new Set([...custom.factors, ...custom.covariates]);
  if (custom.termBuildMode !== "custom") {
    custom.terms = buildModelTerms(custom.factors, custom.covariates, custom.termBuildMode);
    return;
  }
  const existing = Array.isArray(custom.terms) ? custom.terms : [];
  const pruned = existing.filter((t) => Array.isArray(t.vars) && t.vars.every((v) => allPreds.has(v)));
  const keys = new Set(pruned.map((t) => t.key || termKey(t.vars)));
  for (const v of allPreds) {
    if (!keys.has(v)) {
      pruned.push({ vars: [v], key: v, label: v });
      keys.add(v);
    }
  }
  custom.terms = pruned;
}

function syncFactorContrasts(custom) {
  const next = {};
  const prev = custom.factorContrasts || {};
  for (const fn of custom.factors) {
    next[fn] = prev[fn] ? { ...prev[fn] } : { scheme: "indicator", reference: "last" };
  }
  custom.factorContrasts = next;
}

function ensureCustomDefaults(custom) {
  const base = {
    preset: "poisson_loglinear",
    distribution: "poisson",
    link: "log",
    linkPower: 1.0,
    tweediePower: 1.5,
    nbMethod: "mle",
    nbFixedAlpha: 1.0,
    binomialMode: "binary",
    binaryReference: "first",
    trialsSource: "variable",
    trialsVar: null,
    fixedTrials: 10,
    dependent: null,
    factors: [],
    covariates: [],
    offsetSource: "none",
    offsetVar: null,
    fixedOffset: 0,
    offsetMode: "offset",
    weightVar: null,
    weightType: "scale",
    clusterVar: null,
    includeIntercept: true,
    termBuildMode: "main",
    terms: [],
    categoryOrder: "ascending",
    factorContrasts: {}
  };
  return Object.assign(base, custom || {});
}

/* ============================================================================
 * 2. NUMERIC DESCRIPTIVES HELPER (FOR CONTINUOUS VARIABLE INFORMATION)
 * ========================================================================== */

function computeWeightedStats(values, weights) {
  let n = 0;
  let wSum = 0;
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    const w = weights[i];
    if (!Number.isFinite(v)) continue;
    n += 1;
    wSum += w;
    sum += w * v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const mean = wSum > 0 ? sum / wSum : NaN;
  let ssq = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    const w = weights[i];
    if (!Number.isFinite(v)) continue;
    const d = v - mean;
    ssq += w * d * d;
  }
  const sd = n > 1 ? Math.sqrt(ssq / Math.max(wSum - 1, 1)) : 0;
  return { n, wSum, min, max, mean, sd };
}

/* ============================================================================
 * 3. MODULE DEFINITION (SAT MODULE INTERFACE CONTRACT)
 * ========================================================================== */

export default {
  meta: {
    id: "glm",
    name: "Generalized Linear Models (GLMz)",
    category: "regression",
    engine: "js-worker",
    requiresData: true,
    version: "1.1.0",
    customPanel: true
  },

  slots: [],

  options: [
    {
      group: "Estimation",
      collapsed: false,
      items: [
        {
          id: "estimationMethod",
          type: "select",
          label: "Parameter estimation",
          default: "hybrid",
          choices: [
            { value: "hybrid", label: "Hybrid (Fisher -> Newton, SPSS)" },
            { value: "fisher", label: "Fisher Scoring (IRLS)" },
            { value: "newton", label: "Newton-Raphson (OIM)" }
          ]
        },
        {
          id: "scaleMethod",
          type: "select",
          label: "Scale parameter method",
          default: "auto",
          choices: [
            { value: "auto", label: "Distribution Default (MLE / Fixed 1)" },
            { value: "mle", label: "Maximum Likelihood (MLE)" },
            { value: "deviance", label: "Deviance / df (Quasi)" },
            { value: "pearson", label: "Pearson Chi-Square / df (Quasi)" },
            { value: "fixed", label: "Fixed Value" }
          ]
        },
        {
          id: "fixedScale",
          type: "number",
          label: "Fixed scale value (phi)",
          default: 1.0,
          min: 0.0001,
          max: 100000,
          step: 0.1
        },
        {
          id: "vceType",
          type: "select",
          label: "Covariance matrix (VCE)",
          default: "model_based",
          choices: [
            { value: "model_based", label: "Model-Based (Expected Fisher, SPSS)" },
            { value: "oim", label: "Observed Information (OIM, STATA)" },
            { value: "hc0", label: "Robust Huber-White (HC0, SPSS)" },
            { value: "hc1", label: "Robust Huber-White (HC1, STATA)" },
            { value: "hc2", label: "Robust Leverage-Adjusted (HC2)" },
            { value: "hc3", label: "Robust Jackknife (HC3)" },
            { value: "cluster", label: "Cluster-Robust (CR1, STATA)" }
          ]
        },
        {
          id: "smallSample",
          type: "checkbox",
          label: "Small-sample inference (t / F statistics)",
          default: false
        },
        {
          id: "ciLevel",
          type: "number",
          label: "Confidence interval (%)",
          default: 95,
          min: 50,
          max: 99.9,
          step: 0.5
        },
        {
          id: "ciType",
          type: "select",
          label: "Confidence interval type",
          default: "wald",
          choices: [
            { value: "wald", label: "Wald (SPSS Default)" },
            { value: "profile", label: "Profile Likelihood (LRCI, SAS/SPSS)" }
          ]
        },
        {
          id: "maxIter",
          type: "number",
          label: "Maximum iterations",
          default: 100,
          min: 10,
          max: 1000,
          step: 10
        },
        {
          id: "maxStepHalving",
          type: "number",
          label: "Maximum step-halving",
          default: 10,
          min: 0,
          max: 30,
          step: 1
        },
        {
          id: "llType",
          type: "select",
          label: "Log-likelihood function",
          default: "full",
          choices: [
            { value: "full", label: "Full (Exact)" },
            { value: "kernel", label: "Kernel Only" }
          ]
        }
      ]
    },
    {
      group: "Statistics",
      collapsed: false,
      items: [
        { id: "caseProcessing", type: "checkbox", label: "Case processing summary", default: true },
        { id: "variableInfo", type: "checkbox", label: "Categorical & continuous variable info", default: true },
        { id: "modelInfo", type: "checkbox", label: "Model information", default: true },
        { id: "goodnessOfFit", type: "checkbox", label: "Goodness of fit (Deviance, AIC, BIC)", default: true },
        { id: "omnibusTest", type: "checkbox", label: "Omnibus test (Likelihood Ratio & Wald)", default: true },
        { id: "modelEffects", type: "checkbox", label: "Tests of model effects", default: true },
        {
          id: "effectType",
          type: "select",
          label: "Analysis type (Model effects)",
          default: "type3",
          dependsOn: "modelEffects",
          choices: [
            { value: "type3", label: "Type III (SPSS Default)" },
            { value: "type1", label: "Type I (Sequential)" },
            { value: "both", label: "Type I and Type III" }
          ]
        },
        {
          id: "effectTest",
          type: "select",
          label: "Chi-Square statistics (Model effects)",
          default: "wald",
          dependsOn: "modelEffects",
          choices: [
            { value: "wald", label: "Wald (SPSS Default)" },
            { value: "lr", label: "Likelihood Ratio" },
            { value: "score", label: "Score (SAS PROC GENMOD)" }
          ]
        },
        { id: "parameterEstimates", type: "checkbox", label: "Parameter estimates", default: true },
        { id: "expB", type: "checkbox", label: "Include exponential parameter estimates Exp(B)", default: true },
        { id: "pseudoR2", type: "checkbox", label: "Pseudo R-squared (Deviance, McFadden, Nagelkerke)", default: false },
        { id: "overdispersionTests", type: "checkbox", label: "Dispersion & Lagrange Multiplier tests", default: false },
        { id: "linkTest", type: "checkbox", label: "Pregibon link test (STATA linktest)", default: false },
        { id: "collinearity", type: "checkbox", label: "Collinearity diagnostics (Weighted VIF / GVIF)", default: false },
        { id: "covMatrix", type: "checkbox", label: "Covariance matrix for parameter estimates", default: false },
        { id: "corrMatrix", type: "checkbox", label: "Correlation matrix for parameter estimates", default: false },
        { id: "contrastMatrix", type: "checkbox", label: "Contrast coefficient (L) matrices", default: false },
        { id: "iterationHistory", type: "checkbox", label: "Iteration history", default: false }
      ]
    },
    {
      group: "EM Means & Marginal Effects",
      collapsed: true,
      items: [
        { id: "emMeans", type: "checkbox", label: "Estimated marginal means (Factors & 2-way)", default: false },
        {
          id: "emScale",
          type: "select",
          label: "EM Means scale",
          default: "response",
          dependsOn: "emMeans",
          choices: [
            { value: "response", label: "Original Target Scale (Response)" },
            { value: "linear", label: "Linear Predictor Scale (eta)" }
          ]
        },
        {
          id: "emContrast",
          type: "select",
          label: "EM Means contrast type",
          default: "pairwise",
          dependsOn: "emMeans",
          choices: [
            { value: "none", label: "None" },
            { value: "pairwise", label: "Pairwise" },
            { value: "simple", label: "Simple (vs. Last)" },
            { value: "deviation", label: "Deviation (vs. Grand Mean)" },
            { value: "difference", label: "Difference" },
            { value: "helmert", label: "Helmert" },
            { value: "repeated", label: "Repeated" },
            { value: "polynomial", label: "Polynomial" }
          ]
        },
        {
          id: "emAdjustment",
          type: "select",
          label: "Multiple comparison adjustment",
          default: "bonferroni",
          dependsOn: "emMeans",
          choices: [
            { value: "lsd", label: "Least Significant Difference (LSD)" },
            { value: "bonferroni", label: "Bonferroni" },
            { value: "holm", label: "Sequential Bonferroni (Holm)" },
            { value: "sidak", label: "Sidak" },
            { value: "sequential_sidak", label: "Sequential Sidak" }
          ]
        },
        { id: "marginalEffects", type: "checkbox", label: "Marginal effects (Delta-Method SE)", default: false },
        {
          id: "marginalType",
          type: "select",
          label: "Marginal effects evaluation",
          default: "ame",
          dependsOn: "marginalEffects",
          choices: [
            { value: "ame", label: "Average Marginal Effects (AME)" },
            { value: "mem", label: "Marginal Effects at Means (MEM)" }
          ]
        }
      ]
    },
    {
      group: "Residuals & Diagnostic Plots",
      collapsed: true,
      items: [
        { id: "casewiseTable", type: "checkbox", label: "Casewise predictions, residuals & influence", default: false },
        {
          id: "casewiseMode",
          type: "select",
          label: "Casewise table scope",
          default: "outliers",
          dependsOn: "casewiseTable",
          choices: [
            { value: "outliers", label: "Outliers / Influential Cases Only" },
            { value: "all", label: "All Valid Cases (Exportable)" }
          ]
        },
        {
          id: "outlierThreshold",
          type: "number",
          label: "Outlier threshold (|Std. Deviance Resid| >)",
          default: 2.5,
          min: 1.0,
          max: 6.0,
          step: 0.5,
          dependsOn: "casewiseTable"
        },
        {
          id: "plotResidType",
          type: "select",
          label: "Residual type for diagnostic plots",
          default: "quantile",
          choices: [
            { value: "quantile", label: "Randomized Quantile (Dunn-Smyth)" },
            { value: "deviance", label: "Standardized Deviance" },
            { value: "pearson", label: "Standardized Pearson" },
            { value: "likelihood", label: "Likelihood (SPSS)" },
            { value: "anscombe", label: "Anscombe (statsmodels)" }
          ]
        },
        { id: "plotResidFitted", type: "checkbox", label: "Residuals vs. Linear Predictor plot", default: false },
        { id: "plotQQ", type: "checkbox", label: "Normal Q-Q plot of residuals", default: false },
        { id: "plotCook", type: "checkbox", label: "Cook's distance influence plot", default: false },
        { id: "plotForest", type: "checkbox", label: "Parameter / Exp(B) forest plot", default: false },
        { id: "plotEmMeans", type: "checkbox", label: "EM Means profile plot", default: false }
      ]
    }
  ],

  /* ==========================================================================
   * 4. CUSTOM PANEL LIFECYCLE HOOKS
   * ======================================================================== */

  getDefaultCustomConfig() {
    return ensureCustomDefaults({});
  },

  onVariableRenamed(config, oldName, newName) {
    const c = ensureCustomDefaults(config.custom);
    const rep = (v) => (v === oldName ? newName : v);
    c.dependent = rep(c.dependent);
    c.trialsVar = rep(c.trialsVar);
    c.offsetVar = rep(c.offsetVar);
    c.weightVar = rep(c.weightVar);
    c.clusterVar = rep(c.clusterVar);
    c.factors = c.factors.map(rep);
    c.covariates = c.covariates.map(rep);
    if (c.factorContrasts && c.factorContrasts[oldName]) {
      c.factorContrasts[newName] = c.factorContrasts[oldName];
      delete c.factorContrasts[oldName];
    }
    if (Array.isArray(c.terms)) {
      c.terms = c.terms.map((t) => {
        const vs = t.vars.map(rep);
        return { vars: vs, key: termKey(vs), label: vs.join(" * ") };
      });
    }
    config.custom = c;
  },

  onDataMutated(config, variables) {
    const validNames = new Set((variables || []).map((v) => v.name));
    const c = ensureCustomDefaults(config.custom);
    if (c.dependent && !validNames.has(c.dependent)) c.dependent = null;
    if (c.trialsVar && !validNames.has(c.trialsVar)) c.trialsVar = null;
    if (c.offsetVar && !validNames.has(c.offsetVar)) c.offsetVar = null;
    if (c.weightVar && !validNames.has(c.weightVar)) c.weightVar = null;
    if (c.clusterVar && !validNames.has(c.clusterVar)) c.clusterVar = null;
    c.factors = c.factors.filter((v) => validNames.has(v));
    c.covariates = c.covariates.filter((v) => validNames.has(v));
    syncFactorContrasts(c);
    syncModelTerms(c);
    config.custom = c;
  },

  renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast }) {
    const c = ensureCustomDefaults(config.custom);
    config.custom = c;
    const varMap = new Map(variables.map((v) => [v.name, v]));
    const selectedAvail = getSelectedSet(config);

    const assigned = new Set();
    if (c.dependent) assigned.add(c.dependent);
    if (c.distribution === "binomial" && c.binomialMode === "events_trials" && c.trialsSource === "variable" && c.trialsVar) {
      assigned.add(c.trialsVar);
    }
    c.factors.forEach((v) => assigned.add(v));
    c.covariates.forEach((v) => assigned.add(v));
    if (c.offsetSource === "variable" && c.offsetVar) assigned.add(c.offsetVar);
    if (c.weightVar) assigned.add(c.weightVar);
    if (c.clusterVar) assigned.add(c.clusterVar);

    const availableVars = variables.filter((v) => !assigned.has(v.name));
    const availNames = new Set(availableVars.map((v) => v.name));
    for (const s of [...selectedAvail]) {
      if (!availNames.has(s)) selectedAvail.delete(s);
    }

    const distObj = GLZ_DISTRIBUTIONS[c.distribution] || GLZ_DISTRIBUTIONS.poisson;
    const allowedLinks = distObj.allowedLinks || ["log", "identity"];
    if (!allowedLinks.includes(c.link)) {
      c.link = distObj.canonicalLink;
    }

    const presetOpts = Object.values(GLZ_MODEL_PRESETS)
      .map((p) => `<option value="${p.id}" ${c.preset === p.id ? "selected" : ""}>${escapeHtml(p.label)}</option>`)
      .join("");
    const distOpts = Object.values(GLZ_DISTRIBUTIONS)
      .map((d) => `<option value="${d.id}" ${c.distribution === d.id ? "selected" : ""}>${escapeHtml(d.label)}</option>`)
      .join("");
    const linkOpts = allowedLinks
      .map((lid) => {
        const lObj = GLZ_LINKS[lid];
        return `<option value="${lid}" ${c.link === lid ? "selected" : ""}>${escapeHtml(lObj ? lObj.label : lid)}</option>`;
      })
      .join("");

    const renderChip = (varName, slotId) => {
      const vm = varMap.get(varName);
      return `<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;padding:3px 6px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:4px;font-size:12px;">
        <div style="display:flex;align-items:center;gap:5px;min-width:0;overflow:hidden;">
          ${makeBadgeSpan(vm)}
          <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${escapeHtml(varName)}">${escapeHtml(varName)}</span>
        </div>
        <button type="button" data-remove-slot="${slotId}" data-remove-var="${escapeHtml(varName)}" style="border:none;background:transparent;color:#64748b;cursor:pointer;font-size:13px;line-height:1;padding:0 3px;" title="Remove">&times;</button>
      </div>`;
    };

    const renderSlotBox = (slotId, title, items, multiple, accent = "#2563eb", subtitle = "") => {
      const list = multiple ? items : (items ? [items] : []);
      const canAdd = multiple ? selectedAvail.size >= 1 : selectedAvail.size === 1;
      return `<div style="border:1px solid #cbd5e1;border-left:3px solid ${accent};border-radius:5px;padding:7px 8px;background:#ffffff;margin-bottom:8px;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;">
          <div style="min-width:0;">
            <div style="font-size:11.5px;font-weight:600;color:#1e293b;">${escapeHtml(title)}</div>
            ${subtitle ? `<div style="font-size:10px;color:#64748b;">${escapeHtml(subtitle)}</div>` : ""}
          </div>
          <button type="button" data-add-slot="${slotId}" ${canAdd ? "" : "disabled"} style="font-size:11px;padding:2px 8px;border-radius:4px;border:1px solid ${canAdd ? "#2563eb" : "#cbd5e1"};background:${canAdd ? "#eff6ff" : "#f8fafc"};color:${canAdd ? "#1d4ed8" : "#94a3b8"};cursor:${canAdd ? "pointer" : "not-allowed"};font-weight:600;flex-shrink:0;">+ Add</button>
        </div>
        <div style="display:flex;flex-direction:column;gap:4px;min-height:22px;">
          ${list.length > 0 ? list.map((vn) => renderChip(vn, slotId)).join("") : `<span style="font-size:11px;color:#94a3b8;font-style:italic;">None assigned</span>`}
        </div>
      </div>`;
    };

    const availHtml = availableVars.length > 0
      ? availableVars.map((v) => {
          const checked = selectedAvail.has(v.name);
          return `<label style="display:flex;align-items:center;gap:6px;padding:4px 6px;border-bottom:1px solid #f1f5f9;cursor:pointer;font-size:12px;background:${checked ? "#eff6ff" : "#ffffff"};">
            <input type="checkbox" class="glz-avail-cb" value="${escapeHtml(v.name)}" ${checked ? "checked" : ""} style="margin:0;flex-shrink:0;"/>
            ${makeBadgeSpan(v)}
            <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#0f172a;" title="${escapeHtml(v.name)}">${escapeHtml(v.name)}</span>
          </label>`;
        }).join("")
      : `<div style="padding:10px;text-align:center;font-size:11px;color:#94a3b8;font-style:italic;">All variables assigned</div>`;

    let extraDistHtml = "";
    if (c.link === "power" || c.link === "oddspower") {
      extraDistHtml += `<div style="margin-top:6px;">
        <label style="display:block;font-size:11px;font-weight:600;color:#334155;margin-bottom:2px;">Link Power (p)</label>
        <input type="number" id="glz-link-power" value="${c.linkPower}" step="0.1" style="width:100%;box-sizing:border-box;padding:4px 6px;font-size:12px;border:1px solid #cbd5e1;border-radius:4px;"/>
      </div>`;
    }
    if (c.distribution === "tweedie") {
      extraDistHtml += `<div style="margin-top:6px;">
        <label style="display:block;font-size:11px;font-weight:600;color:#334155;margin-bottom:2px;">Tweedie Variance Power (1 &lt; p &lt; 2)</label>
        <input type="number" id="glz-tweedie-power" value="${c.tweediePower}" min="1.01" max="1.99" step="0.05" style="width:100%;box-sizing:border-box;padding:4px 6px;font-size:12px;border:1px solid #cbd5e1;border-radius:4px;"/>
      </div>`;
    }
    if (c.distribution === "negbin") {
      extraDistHtml += `<div style="margin-top:6px;display:grid;grid-template-columns:1fr 1fr;gap:6px;">
        <div>
          <label style="display:block;font-size:11px;font-weight:600;color:#334155;margin-bottom:2px;">NB Dispersion (alpha)</label>
          <select id="glz-nb-method" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;">
            <option value="mle" ${c.nbMethod === "mle" ? "selected" : ""}>Estimate (MLE)</option>
            <option value="fixed" ${c.nbMethod === "fixed" ? "selected" : ""}>Fixed Value</option>
          </select>
        </div>
        ${c.nbMethod === "fixed" ? `<div>
          <label style="display:block;font-size:11px;font-weight:600;color:#334155;margin-bottom:2px;">Fixed alpha (&gt; 0)</label>
          <input type="number" id="glz-nb-alpha" value="${c.nbFixedAlpha}" min="0.001" step="0.1" style="width:100%;box-sizing:border-box;padding:4px 6px;font-size:12px;border:1px solid #cbd5e1;border-radius:4px;"/>
        </div>` : `<div></div>`}
      </div>`;
    }

    let binomialHtml = "";
    if (c.distribution === "binomial") {
      binomialHtml = `<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:5px;padding:7px 8px;margin-bottom:8px;">
        <div style="font-size:11px;font-weight:600;color:#334155;margin-bottom:4px;">Binomial Response Format</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
          <select id="glz-bin-mode" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;">
            <option value="binary" ${c.binomialMode === "binary" ? "selected" : ""}>Binary (2 Levels)</option>
            <option value="events_trials" ${c.binomialMode === "events_trials" ? "selected" : ""}>Events / Trials</option>
          </select>
          ${c.binomialMode === "binary" ? `
            <select id="glz-bin-ref" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;" title="Reference Category">
              <option value="first" ${c.binaryReference === "first" ? "selected" : ""}>Ref: First (Model Higher)</option>
              <option value="last" ${c.binaryReference === "last" ? "selected" : ""}>Ref: Last (Model First)</option>
            </select>
          ` : `
            <select id="glz-trials-src" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;">
              <option value="variable" ${c.trialsSource === "variable" ? "selected" : ""}>Trials Variable</option>
              <option value="fixed" ${c.trialsSource === "fixed" ? "selected" : ""}>Fixed Trials</option>
            </select>
          `}
        </div>
        ${c.binomialMode === "events_trials" && c.trialsSource === "fixed" ? `
          <div style="margin-top:6px;">
            <label style="display:block;font-size:10.5px;color:#475569;margin-bottom:2px;">Fixed Number of Trials</label>
            <input type="number" id="glz-fixed-trials" value="${c.fixedTrials}" min="1" step="1" style="width:100%;box-sizing:border-box;padding:4px 6px;font-size:12px;border:1px solid #cbd5e1;border-radius:4px;"/>
          </div>
        ` : ""}
      </div>`;
    }

    const offsetControlsHtml = `<div style="background:#faf5ff;border:1px solid #e9d5ff;border-radius:5px;padding:7px 8px;margin-bottom:8px;">
      <div style="font-size:11px;font-weight:600;color:#6d28d9;margin-bottom:4px;">Offset / Exposure (Optional)</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
        <select id="glz-offset-src" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;">
          <option value="none" ${c.offsetSource === "none" ? "selected" : ""}>None</option>
          <option value="variable" ${c.offsetSource === "variable" ? "selected" : ""}>Variable</option>
          <option value="fixed" ${c.offsetSource === "fixed" ? "selected" : ""}>Fixed Value</option>
        </select>
        ${c.offsetSource !== "none" ? `
          <select id="glz-offset-mode" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;">
            <option value="offset" ${c.offsetMode === "offset" ? "selected" : ""}>Direct Offset (+O)</option>
            <option value="exposure" ${c.offsetMode === "exposure" ? "selected" : ""}>Exposure (+ln E)</option>
          </select>
        ` : `<div></div>`}
      </div>
      ${c.offsetSource === "fixed" ? `
        <div style="margin-top:6px;">
          <input type="number" id="glz-fixed-offset" value="${c.fixedOffset}" step="0.1" placeholder="Fixed offset value" style="width:100%;box-sizing:border-box;padding:4px 6px;font-size:12px;border:1px solid #cbd5e1;border-radius:4px;"/>
        </div>
      ` : ""}
    </div>`;

    const allPredictors = [...c.factors, ...c.covariates];
    const termsListHtml = (c.terms || []).map((t, idx) => `
      <div style="display:flex;align-items:center;justify-content:space-between;padding:3px 6px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:3px;font-size:11.5px;">
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(t.label)}</span>
        ${c.termBuildMode === "custom" ? `<button type="button" data-remove-term="${idx}" style="border:none;background:transparent;color:#dc2626;cursor:pointer;font-size:12px;padding:0 3px;">&times;</button>` : ""}
      </div>
    `).join("");

    const customTermBuilderHtml = c.termBuildMode === "custom" && allPredictors.length >= 2 ? `
      <div style="margin-top:6px;padding-top:6px;border-top:1px dashed #cbd5e1;">
        <div style="font-size:10.5px;color:#475569;margin-bottom:4px;">Add Interaction Term (select 2+ predictors):</div>
        <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:5px;">
          ${allPredictors.map((p) => `<label style="display:inline-flex;align-items:center;gap:3px;font-size:11px;padding:2px 5px;background:#f1f5f9;border-radius:3px;cursor:pointer;">
            <input type="checkbox" class="glz-inter-cb" value="${escapeHtml(p)}" style="margin:0;"/>${escapeHtml(p)}
          </label>`).join("")}
        </div>
        <button type="button" id="glz-add-inter-btn" style="font-size:11px;padding:3px 8px;border:1px solid #2563eb;background:#eff6ff;color:#1d4ed8;border-radius:4px;cursor:pointer;font-weight:600;">+ Add Interaction</button>
      </div>
    ` : "";

    const factorContrastsHtml = c.factors.length > 0 ? `
      <div style="border:1px solid #cbd5e1;border-radius:6px;padding:8px;background:#ffffff;margin-top:8px;">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
          <span style="font-size:11.5px;font-weight:700;color:#0f172a;">Factor Contrasts &amp; Order</span>
          <select id="glz-cat-order" style="padding:2px 5px;font-size:11px;border:1px solid #cbd5e1;border-radius:4px;max-width:130px;">
            <option value="ascending" ${c.categoryOrder === "ascending" ? "selected" : ""}>Order: Ascending</option>
            <option value="descending" ${c.categoryOrder === "descending" ? "selected" : ""}>Order: Descending</option>
            <option value="data" ${c.categoryOrder === "data" ? "selected" : ""}>Order: Data</option>
          </select>
        </div>
        ${c.factors.map((fn) => {
          const fc = (c.factorContrasts && c.factorContrasts[fn]) || { scheme: "indicator", reference: "last" };
          const needsRef = fc.scheme === "indicator" || fc.scheme === "simple" || fc.scheme === "deviation";
          return `<div style="display:grid;grid-template-columns:1fr 1.1fr ${needsRef ? "0.8fr" : ""};gap:4px;align-items:center;margin-bottom:4px;">
            <span style="font-size:11px;font-weight:600;color:#334155;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(fn)}">${escapeHtml(fn)}</span>
            <select data-contrast-factor="${escapeHtml(fn)}" class="glz-contrast-scheme" style="width:100%;padding:3px;font-size:11px;border:1px solid #cbd5e1;border-radius:4px;">
              ${GLZ_CONTRAST_SCHEMES.map((s) => `<option value="${s.value}" ${fc.scheme === s.value ? "selected" : ""}>${escapeHtml(s.label)}</option>`).join("")}
            </select>
            ${needsRef ? `<select data-ref-factor="${escapeHtml(fn)}" class="glz-contrast-ref" style="width:100%;padding:3px;font-size:11px;border:1px solid #cbd5e1;border-radius:4px;">
              <option value="last" ${fc.reference === "last" ? "selected" : ""}>Ref: Last</option>
              <option value="first" ${fc.reference === "first" ? "selected" : ""}>Ref: First</option>
            </select>` : ""}
          </div>`;
        }).join("")}
      </div>
    ` : "";

    mountEl.innerHTML = `
      <div style="display:flex;flex-direction:column;gap:8px;">
        <!-- 1. TYPE OF MODEL -->
        <div style="border:1px solid #cbd5e1;border-radius:6px;padding:8px;background:#f8fafc;">
          <div style="font-size:11.5px;font-weight:700;color:#0f172a;margin-bottom:6px;">Type of Model (Distribution &amp; Link)</div>
          <div style="margin-bottom:6px;">
            <label style="display:block;font-size:11px;font-weight:600;color:#334155;margin-bottom:2px;">Model Preset</label>
            <select id="glz-preset" style="width:100%;padding:4px 6px;font-size:12px;border:1px solid #cbd5e1;border-radius:4px;">${presetOpts}</select>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <div>
              <label style="display:block;font-size:11px;font-weight:600;color:#334155;margin-bottom:2px;">Distribution</label>
              <select id="glz-dist" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;">${distOpts}</select>
            </div>
            <div>
              <label style="display:block;font-size:11px;font-weight:600;color:#334155;margin-bottom:2px;">Link Function</label>
              <select id="glz-link" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;">${linkOpts}</select>
            </div>
          </div>
          ${extraDistHtml}
        </div>

        <!-- 2. AVAILABLE VARIABLES (CHECKBOX-FIRST) -->
        <div style="border:1px solid #cbd5e1;border-radius:6px;overflow:hidden;background:#ffffff;">
          <div style="display:flex;align-items:center;justify-content:space-between;padding:5px 8px;background:#f1f5f9;border-bottom:1px solid #cbd5e1;">
            <span style="font-size:11.5px;font-weight:700;color:#1e293b;">Available Variables</span>
            <div style="display:flex;align-items:center;gap:6px;">
              <span id="glz-sel-count" style="font-size:10.5px;font-weight:600;color:#1d4ed8;">${selectedAvail.size} selected</span>
              <button type="button" id="glz-clear-sel" style="font-size:10.5px;padding:1px 6px;border:1px solid #cbd5e1;background:#ffffff;color:#475569;border-radius:3px;cursor:pointer;">Clear</button>
            </div>
          </div>
          <div id="glz-avail-list" style="max-height:145px;overflow-y:auto;">${availHtml}</div>
        </div>

        <!-- 3. VARIABLE SLOTS -->
        <div>
          ${renderSlotBox("dependent", c.distribution === "binomial" && c.binomialMode === "events_trials" ? "Events Variable (Y)" : "Dependent Variable (Y)", c.dependent, false, "#1d4ed8")}
          ${binomialHtml}
          ${c.distribution === "binomial" && c.binomialMode === "events_trials" && c.trialsSource === "variable"
            ? renderSlotBox("trialsVar", "Trials Variable (n)", c.trialsVar, false, "#0284c7", "Total trials per row")
            : ""}
          ${renderSlotBox("factors", "Factors (Categorical Predictors)", c.factors, true, "#059669")}
          ${renderSlotBox("covariates", "Covariates (Continuous Predictors)", c.covariates, true, "#d97706")}
          ${offsetControlsHtml}
          ${c.offsetSource === "variable"
            ? renderSlotBox("offsetVar", c.offsetMode === "exposure" ? "Exposure Variable (E)" : "Offset Variable (O)", c.offsetVar, false, "#7c3aed")
            : ""}
          ${renderSlotBox("weightVar", "Scale / Analytical Weight (Optional)", c.weightVar, false, "#64748b")}
          ${c.weightVar ? `<div style="margin:-4px 0 8px 0;">
            <select id="glz-weight-type" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;">
              <option value="scale" ${c.weightType === "scale" ? "selected" : ""}>Scale Weight (SPSS GENLIN Default)</option>
              <option value="fweight" ${c.weightType === "fweight" ? "selected" : ""}>Frequency Weight (fweight)</option>
              <option value="pweight" ${c.weightType === "pweight" ? "selected" : ""}>Sampling / Probability Weight (pweight -> Robust)</option>
            </select>
          </div>` : ""}
          ${renderSlotBox("clusterVar", "Cluster Variable (Optional -> CR1 VCE)", c.clusterVar, false, "#be185d")}
        </div>

        <!-- 4. MODEL TERMS -->
        <div style="border:1px solid #cbd5e1;border-radius:6px;padding:8px;background:#ffffff;">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;">
            <span style="font-size:11.5px;font-weight:700;color:#0f172a;">Model Terms</span>
            <label style="display:inline-flex;align-items:center;gap:4px;font-size:11px;color:#334155;cursor:pointer;">
              <input type="checkbox" id="glz-intercept" ${c.includeIntercept ? "checked" : ""} style="margin:0;"/>Include intercept
            </label>
          </div>
          <select id="glz-term-mode" style="width:100%;padding:4px;font-size:11.5px;border:1px solid #cbd5e1;border-radius:4px;margin-bottom:6px;">
            <option value="main" ${c.termBuildMode === "main" ? "selected" : ""}>Main Effects Only</option>
            <option value="two_way" ${c.termBuildMode === "two_way" ? "selected" : ""}>Main Effects + All 2-Way Interactions</option>
            <option value="three_way" ${c.termBuildMode === "three_way" ? "selected" : ""}>Main Effects + All 2-Way &amp; 3-Way</option>
            <option value="full_factorial" ${c.termBuildMode === "full_factorial" ? "selected" : ""}>Full Factorial (up to 3-Way)</option>
            <option value="custom" ${c.termBuildMode === "custom" ? "selected" : ""}>Custom Terms Builder</option>
          </select>
          <div style="display:flex;flex-direction:column;gap:3px;max-height:110px;overflow-y:auto;">
            ${termsListHtml || `<span style="font-size:11px;color:#94a3b8;font-style:italic;">Add factors or covariates to populate terms</span>`}
          </div>
          ${customTermBuilderHtml}
        </div>

        <!-- 5. FACTOR CONTRASTS -->
        ${factorContrastsHtml}
      </div>
    `;

    const refreshButtons = () => {
      const countEl = mountEl.querySelector("#glz-sel-count");
      if (countEl) countEl.textContent = `${selectedAvail.size} selected`;
      mountEl.querySelectorAll("[data-add-slot]").forEach((btn) => {
        const sid = btn.getAttribute("data-add-slot");
        const isMulti = sid === "factors" || sid === "covariates";
        const enabled = isMulti ? selectedAvail.size >= 1 : selectedAvail.size === 1;
        btn.disabled = !enabled;
        btn.style.borderColor = enabled ? "#2563eb" : "#cbd5e1";
        btn.style.background = enabled ? "#eff6ff" : "#f8fafc";
        btn.style.color = enabled ? "#1d4ed8" : "#94a3b8";
        btn.style.cursor = enabled ? "pointer" : "not-allowed";
      });
    };

    mountEl.querySelectorAll(".glz-avail-cb").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) selectedAvail.add(cb.value);
        else selectedAvail.delete(cb.value);
        const lbl = cb.closest("label");
        if (lbl) lbl.style.background = cb.checked ? "#eff6ff" : "#ffffff";
        refreshButtons();
      });
    });

    const clearBtn = mountEl.querySelector("#glz-clear-sel");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        selectedAvail.clear();
        mountEl.querySelectorAll(".glz-avail-cb").forEach((cb) => {
          cb.checked = false;
          const lbl = cb.closest("label");
          if (lbl) lbl.style.background = "#ffffff";
        });
        refreshButtons();
      });
    }

    mountEl.querySelectorAll("[data-add-slot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sid = btn.getAttribute("data-add-slot");
        const chosen = [...selectedAvail];
        if (chosen.length === 0) return;

        if (sid === "factors" || sid === "covariates") {
          for (const vn of chosen) {
            if (!c[sid].includes(vn)) c[sid].push(vn);
          }
          syncFactorContrasts(c);
          syncModelTerms(c);
        } else {
          c[sid] = chosen[0];
        }
        selectedAvail.clear();
        clearErrors?.();
        rerender();
      });
    });

    mountEl.querySelectorAll("[data-remove-slot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sid = btn.getAttribute("data-remove-slot");
        const vn = btn.getAttribute("data-remove-var");
        if (sid === "factors" || sid === "covariates") {
          c[sid] = c[sid].filter((x) => x !== vn);
          syncFactorContrasts(c);
          syncModelTerms(c);
        } else {
          c[sid] = null;
        }
        clearErrors?.();
        rerender();
      });
    });

    mountEl.querySelector("#glz-preset")?.addEventListener("change", (e) => {
      c.preset = e.target.value;
      const p = GLZ_MODEL_PRESETS[c.preset];
      if (p && p.distribution) {
        c.distribution = p.distribution;
        c.link = p.link;
      }
      clearErrors?.();
      rerender();
    });

    mountEl.querySelector("#glz-dist")?.addEventListener("change", (e) => {
      c.distribution = e.target.value;
      c.preset = "custom";
      const d = GLZ_DISTRIBUTIONS[c.distribution];
      if (d && !d.allowedLinks.includes(c.link)) {
        c.link = d.canonicalLink;
      }
      clearErrors?.();
      rerender();
    });

    mountEl.querySelector("#glz-link")?.addEventListener("change", (e) => {
      c.link = e.target.value;
      c.preset = "custom";
      clearErrors?.();
      rerender();
    });

    mountEl.querySelector("#glz-link-power")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (Number.isFinite(v)) c.linkPower = v;
    });

    mountEl.querySelector("#glz-tweedie-power")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (Number.isFinite(v)) c.tweediePower = v;
    });

    mountEl.querySelector("#glz-nb-method")?.addEventListener("change", (e) => {
      c.nbMethod = e.target.value;
      rerender();
    });

    mountEl.querySelector("#glz-nb-alpha")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (Number.isFinite(v) && v > 0) c.nbFixedAlpha = v;
    });

    mountEl.querySelector("#glz-bin-mode")?.addEventListener("change", (e) => {
      c.binomialMode = e.target.value;
      if (c.binomialMode === "binary") c.trialsVar = null;
      rerender();
    });

    mountEl.querySelector("#glz-bin-ref")?.addEventListener("change", (e) => {
      c.binaryReference = e.target.value;
    });

    mountEl.querySelector("#glz-trials-src")?.addEventListener("change", (e) => {
      c.trialsSource = e.target.value;
      if (c.trialsSource === "fixed") c.trialsVar = null;
      rerender();
    });

    mountEl.querySelector("#glz-fixed-trials")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (Number.isFinite(v) && v >= 1) c.fixedTrials = v;
    });

    mountEl.querySelector("#glz-offset-src")?.addEventListener("change", (e) => {
      c.offsetSource = e.target.value;
      if (c.offsetSource !== "variable") c.offsetVar = null;
      rerender();
    });

    mountEl.querySelector("#glz-offset-mode")?.addEventListener("change", (e) => {
      c.offsetMode = e.target.value;
      rerender();
    });

    mountEl.querySelector("#glz-fixed-offset")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (Number.isFinite(v)) c.fixedOffset = v;
    });

    mountEl.querySelector("#glz-weight-type")?.addEventListener("change", (e) => {
      c.weightType = e.target.value;
    });

    mountEl.querySelector("#glz-intercept")?.addEventListener("change", (e) => {
      c.includeIntercept = e.target.checked;
    });

    mountEl.querySelector("#glz-term-mode")?.addEventListener("change", (e) => {
      c.termBuildMode = e.target.value;
      syncModelTerms(c);
      rerender();
    });

    mountEl.querySelectorAll("[data-remove-term]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-remove-term"));
        c.terms.splice(idx, 1);
        rerender();
      });
    });

    mountEl.querySelector("#glz-add-inter-btn")?.addEventListener("click", () => {
      const checked = [...mountEl.querySelectorAll(".glz-inter-cb:checked")].map((x) => x.value);
      if (checked.length < 2) {
        toast?.("Select at least 2 predictors to add an interaction term.", "warning");
        return;
      }
      const key = termKey(checked);
      if (c.terms.some((t) => (t.key || termKey(t.vars)) === key)) {
        toast?.("This interaction term is already in the model.", "info");
        return;
      }
      c.terms.push({ vars: checked, key, label: checked.join(" * ") });
      rerender();
    });

    mountEl.querySelector("#glz-cat-order")?.addEventListener("change", (e) => {
      c.categoryOrder = e.target.value;
    });

    mountEl.querySelectorAll(".glz-contrast-scheme").forEach((sel) => {
      sel.addEventListener("change", () => {
        const fn = sel.getAttribute("data-contrast-factor");
        if (!c.factorContrasts[fn]) c.factorContrasts[fn] = { scheme: "indicator", reference: "last" };
        c.factorContrasts[fn].scheme = sel.value;
        rerender();
      });
    });

    mountEl.querySelectorAll(".glz-contrast-ref").forEach((sel) => {
      sel.addEventListener("change", () => {
        const fn = sel.getAttribute("data-ref-factor");
        if (!c.factorContrasts[fn]) c.factorContrasts[fn] = { scheme: "indicator", reference: "last" };
        c.factorContrasts[fn].reference = sel.value;
      });
    });
  },

  /* ==========================================================================
   * 5. VALIDATION
   * ======================================================================== */

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const c = ensureCustomDefaults(config.custom);
    const opt = config.options || {};

    if (!c.dependent) {
      errors.push("Please assign a Dependent Variable (Y).");
    }

    const totalPreds = c.factors.length + c.covariates.length;
    if (totalPreds === 0 && !c.includeIntercept) {
      errors.push("Model must include at least an intercept or one predictor (Factor/Covariate).");
    } else if (totalPreds === 0) {
      warnings.push("No predictors assigned; an intercept-only (null) GLM will be fitted.");
    }

    if (c.termBuildMode === "custom" && (!c.terms || c.terms.length === 0) && !c.includeIntercept) {
      errors.push("Custom model has no terms and no intercept.");
    }

    const checkNum = (vn, label) => {
      if (!vn) return;
      const meta = dataContext.getVariableMeta(vn);
      if (meta && meta.dataType !== "number") {
        errors.push(`${label} "${vn}" must be a numeric variable.`);
      }
    };

    c.covariates.forEach((cv) => checkNum(cv, "Covariate"));
    if (c.offsetSource === "variable") checkNum(c.offsetVar, "Offset/Exposure variable");
    if (c.weightVar) checkNum(c.weightVar, "Weight variable");

    if (c.distribution === "binomial") {
      if (c.binomialMode === "events_trials") {
        checkNum(c.dependent, "Events variable");
        if (c.trialsSource === "variable") {
          if (!c.trialsVar) errors.push("Events/Trials mode requires a Trials variable or Fixed Trials value.");
          else checkNum(c.trialsVar, "Trials variable");
        } else if (!Number.isFinite(Number(c.fixedTrials)) || Number(c.fixedTrials) < 1) {
          errors.push("Fixed Trials must be a positive number (>= 1).");
        }
      } else if (c.dependent) {
        const col = dataContext.getColumn(c.dependent).filter((v) => v !== null && v !== undefined && v !== "" && !(typeof v === "number" && Number.isNaN(v)));
        const uniq = new Set(col.map((v) => String(v)));
        if (uniq.size !== 2) {
          errors.push(`Binary Binomial dependent variable "${c.dependent}" must have exactly 2 unique values (found ${uniq.size}).`);
        }
      }
    } else if (c.dependent) {
      checkNum(c.dependent, "Dependent variable");
      const meta = dataContext.getVariableMeta(c.dependent);
      if (meta && meta.dataType === "number") {
        if ((c.distribution === "gamma" || c.distribution === "invgauss") && meta.min <= 0) {
          warnings.push(`Distribution ${c.distribution.toUpperCase()} requires Y > 0; non-positive cases will be excluded.`);
        }
        if ((c.distribution === "poisson" || c.distribution === "negbin" || c.distribution === "tweedie") && meta.min < 0) {
          warnings.push(`Distribution ${c.distribution.toUpperCase()} requires Y >= 0; negative cases will be excluded.`);
        }
      }
    }

    if (c.distribution === "tweedie") {
      const tp = Number(c.tweediePower);
      if (!Number.isFinite(tp) || tp <= 1.0 || tp >= 2.0) {
        errors.push("Tweedie variance power p must strictly satisfy 1 < p < 2 (e.g., 1.5).");
      }
    }

    if (c.distribution === "negbin" && c.nbMethod === "fixed") {
      const a = Number(c.nbFixedAlpha);
      if (!Number.isFinite(a) || a <= 0) {
        errors.push("Fixed Negative Binomial dispersion alpha must be strictly positive (> 0).");
      }
    }

    if (opt.scaleMethod === "fixed" && (!Number.isFinite(Number(opt.fixedScale)) || Number(opt.fixedScale) <= 0)) {
      errors.push("Fixed scale parameter (phi) must be strictly positive (> 0).");
    }

    if (opt.vceType === "cluster" && !c.clusterVar) {
      errors.push("Cluster-Robust VCE (CR1) requires assigning a Cluster Variable.");
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  /* ==========================================================================
   * 6. EXECUTION ENGINE (RUNS INSIDE js-worker)
   * ======================================================================== */

  async run(dataContext, config, runtime) {
    const c = ensureCustomDefaults(config.custom);
    const opt = config.options || {};
    syncFactorContrasts(c);
    syncModelTerms(c);

    runtime?.reportProgress?.("Preparing design matrix and validating data domain...");

    const distObj = GLZ_DISTRIBUTIONS[c.distribution];
    const linkObj = GLZ_LINKS[c.link];
    const resolvedScaleMethod = (!opt.scaleMethod || opt.scaleMethod === "auto")
      ? distObj.defaultScaleMethod
      : opt.scaleMethod;

    let vceRequested = opt.vceType || "model_based";
    const autoNotes = [];
    if (c.clusterVar && vceRequested !== "cluster") {
      vceRequested = "cluster";
      autoNotes.push(`Cluster variable "${c.clusterVar}" assigned; covariance estimator automatically set to Cluster-Robust (CR1).`);
    }
    if (c.weightVar && c.weightType === "pweight" && (vceRequested === "model_based" || vceRequested === "oim")) {
      vceRequested = "hc1";
      autoNotes.push("Sampling weight (pweight) requires sandwich variance; covariance estimator automatically set to Robust (HC1).");
    }

    const dataset = prepareGlzDataset(dataContext, {
      dependent: c.dependent,
      trialsVar: c.distribution === "binomial" && c.binomialMode === "events_trials" && c.trialsSource === "variable" ? c.trialsVar : null,
      fixedTrials: c.distribution === "binomial" && c.binomialMode === "events_trials" && c.trialsSource === "fixed" ? Number(c.fixedTrials) : null,
      factors: c.factors,
      covariates: c.covariates,
      offsetVar: c.offsetSource === "variable" ? c.offsetVar : null,
      fixedOffset: c.offsetSource === "fixed" ? Number(c.fixedOffset) : null,
      offsetMode: c.offsetMode,
      weightVar: c.weightVar,
      weightType: c.weightType,
      clusterVar: c.clusterVar,
      distribution: c.distribution,
      binaryReference: c.binaryReference,
      categoryOrder: c.categoryOrder,
      factorContrasts: c.factorContrasts,
      terms: c.terms,
      includeIntercept: c.includeIntercept
    });

    const fitOptions = {
      distribution: c.distribution,
      link: c.link,
      linkPower: Number(c.linkPower) || 1.0,
      tweediePower: Number(c.tweediePower) || 1.5,
      nbMethod: c.nbMethod,
      nbFixedAlpha: Number(c.nbFixedAlpha) || 1.0,
      scaleMethod: resolvedScaleMethod,
      fixedScale: Number(opt.fixedScale) || 1.0,
      method: opt.estimationMethod || "hybrid",
      maxIter: Number(opt.maxIter) || 100,
      maxStepHalving: Number(opt.maxStepHalving) ?? 10,
      llType: opt.llType || "full",
      ciLevel: Number(opt.ciLevel) || 95,
      ciType: opt.ciType || "wald",
      smallSample: Boolean(opt.smallSample)
    };

    runtime?.reportProgress?.("Estimating GLM parameters via Maximum Likelihood...");
    const fullFit = fitGlzModel(dataset, fitOptions);
    const nullFit = fitNullGlzModel(dataset, fullFit, fitOptions);
    const vceResult = computeGlzVce(dataset, fullFit, vceRequested, {
      smallSample: fitOptions.smallSample
    });

    const blocks = [];
    const isSandwichVce = vceResult.vceType !== "model_based" && vceResult.vceType !== "oim";

    for (const msg of autoNotes) {
      blocks.push({ id: `notice_auto_${blocks.length}`, type: "notice", level: "info", message: msg });
    }
    if (!dataset.includeIntercept && dataset.firstNoInterceptFactor) {
      blocks.push({
        id: "notice_no_intercept_factor",
        type: "notice",
        level: "info",
        message: `No-intercept model: first main-effect factor "${dataset.firstNoInterceptFactor}" uses full-level encoding (k indicator columns) per SPSS GENLIN / R convention.`
      });
    }
    if (fitOptions.ciType === "profile" && isSandwichVce) {
      blocks.push({
        id: "notice_profile_sandwich",
        type: "notice",
        level: "info",
        message: `Profile Likelihood confidence intervals are derived from model-based deviance (scale phi = ${fullFit.phi.toFixed(4)}) and do not reflect the ${vceResult.vceType.toUpperCase()} sandwich covariance matrix used for standard errors and Wald/t tests.`
      });
    }
    if (!fullFit.converged) {
      blocks.push({
        id: "notice_convergence",
        type: "notice",
        level: "warning",
        message: `Estimation did not meet convergence tolerance within ${fullFit.iterations} iterations (last relative change = ${fullFit.maxStepChange.toExponential(2)}). Results should be verified.`
      });
    }
    if (fullFit.quasiSeparation) {
      blocks.push({
        id: "notice_separation",
        type: "notice",
        level: "warning",
        message: "Potential complete or quasi-complete separation detected (|B| > 18). Maximum likelihood estimates and Wald standard errors may be unstable."
      });
    }
    if (fullFit.aliasedIndices.length > 0) {
      const aliasedNames = fullFit.aliasedIndices.map((idx) => dataset.colMeta[idx].paramLabel).join(", ");
      blocks.push({
        id: "notice_aliased",
        type: "notice",
        level: "info",
        message: `Redundant/collinear parameters set to zero (df = 0): ${aliasedNames}.`
      });
    }
    if (fullFit.nbAtBoundary) {
      blocks.push({
        id: "notice_nb_boundary",
        type: "notice",
        level: "info",
        message: "Estimated Negative Binomial dispersion alpha converged to the lower boundary (alpha -> 0, Poisson limit)."
      });
    }

    // 1. CASE PROCESSING SUMMARY
    if (opt.caseProcessing !== false) {
      const nExcluded = dataset.nTotal - dataset.n;
      const pctInc = dataset.nTotal > 0 ? (dataset.n / dataset.nTotal) * 100 : 0;
      const pctExc = dataset.nTotal > 0 ? (nExcluded / dataset.nTotal) * 100 : 0;
      blocks.push({
        id: "tbl_case_processing",
        type: "table",
        title: "Case Processing Summary",
        columns: [
          { key: "status", label: "Status", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "pct", label: "Percent (%)", align: "right", format: "number", decimals: 1 }
        ],
        rows: [
          { status: "Included", n: dataset.n, pct: pctInc },
          { status: "Excluded (Missing or Out-of-Domain)", n: nExcluded, pct: pctExc },
          { status: "Total", n: dataset.nTotal, pct: 100.0 }
        ],
        footnotes: [
          `Note. Missing-value exclusions: ${dataset.nExcludedMissing}; domain/weight/offset exclusions: ${dataset.nExcludedDomain}.`
          + (dataset.hasWeight && dataset.weightType === "fweight" ? ` Effective weighted N = ${dataset.nEff}.` : "")
        ]
      });
    }

    // 2. MODEL INFORMATION
    if (opt.modelInfo !== false) {
      const vceLabels = {
        model_based: "Model-Based (Expected Fisher Information)",
        oim: "Observed Information Matrix (OIM / Hessian)",
        hc0: "Robust Estimator (Huber-White HC0)",
        hc1: "Robust Estimator (Huber-White HC1)",
        hc2: "Robust Estimator (Leverage-Adjusted HC2)",
        hc3: "Robust Estimator (Jackknife HC3)",
        cluster: `Cluster-Robust CR1 (${c.clusterVar}, G = ${vceResult.nClusters ?? 0} clusters)`
      };
      const linkDesc = (c.link === "power" || c.link === "oddspower")
        ? `${linkObj.label} (p = ${fitOptions.linkPower})`
        : linkObj.label;
      const distDesc = c.distribution === "tweedie"
        ? `Tweedie (p = ${fitOptions.tweediePower})`
        : (c.distribution === "negbin"
          ? `Negative Binomial (NB2, alpha = ${fullFit.nbAlpha.toFixed(4)} [${fullFit.nbMethod.toUpperCase()}])`
          : distObj.label);

      const iterSummary = c.distribution === "negbin" && c.nbMethod === "mle"
        ? `${fitOptions.method.toUpperCase()} (${fullFit.converged ? "Converged" : "Not Converged"} in ${fullFit.nbOuterIterations} outer / ${fullFit.iterations} total iter)`
        : `${fitOptions.method.toUpperCase()} (${fullFit.converged ? "Converged" : "Not Converged"} in ${fullFit.iterations} iter)`;

      const contrastSummary = dataset.factors.map((fn) => {
        const fi = dataset.factorInfo[fn];
        if (!dataset.includeIntercept && fn === dataset.firstNoInterceptFactor) {
          return `${fn}: Full-Level (No Intercept)`;
        }
        const schemeObj = GLZ_CONTRAST_SCHEMES.find((s) => s.value === fi.scheme);
        const sLabel = schemeObj ? schemeObj.label : fi.scheme;
        const needsRef = fi.scheme === "indicator" || fi.scheme === "simple" || fi.scheme === "deviation";
        return needsRef ? `${fn}: ${sLabel} [Ref=${fi.reference}]` : `${fn}: ${sLabel}`;
      }).join("; ");

      const modRows = [
        { item: "Dependent Variable", value: dataset.isEventsTrials ? `${c.dependent} / ${c.trialsSource === "variable" ? c.trialsVar : c.fixedTrials} (Events / Trials)` : c.dependent },
        ...(c.distribution === "binomial" && !dataset.isEventsTrials ? [{
          item: "Response Coding",
          value: `Event = ${dataContext.formatValueLabel(c.dependent, dataset.binaryEventValue)} | Reference = ${dataContext.formatValueLabel(c.dependent, dataset.binaryRefValue)}`
        }] : []),
        { item: "Probability Distribution", value: distDesc },
        { item: "Link Function", value: linkDesc },
        { item: "Scale Parameter Method", value: `${fullFit.scaleMethod.toUpperCase()} (phi = ${fullFit.phi.toFixed(4)})` },
        { item: "Estimation Method", value: iterSummary },
        { item: "Covariance Matrix", value: vceLabels[vceResult.vceType] || vceResult.vceType },
        ...(dataset.factors.length > 0 ? [
          { item: "Factor Contrasts", value: contrastSummary },
          { item: "Category Order", value: dataset.categoryOrder.toUpperCase() }
        ] : []),
        ...(dataset.hasOffset ? [{
          item: dataset.offsetMode === "exposure" ? "Exposure Variable (ln E)" : "Offset",
          value: c.offsetSource === "variable" ? c.offsetVar : `Fixed (${c.fixedOffset})`
        }] : []),
        ...(dataset.hasWeight ? [{
          item: "Weight Variable",
          value: `${c.weightVar} (${c.weightType})`
        }] : [])
      ];

      blocks.push({
        id: "tbl_model_info",
        type: "table",
        title: "Model Information",
        columns: [
          { key: "item", label: "Specification", align: "left", format: "text" },
          { key: "value", label: "Value", align: "left", format: "text" }
        ],
        rows: modRows,
        footnotes: [
          `Note. Model rank = ${fullFit.rank}; effective parameters (k) = ${fullFit.kParams}; residual df = ${fullFit.dfResid}.`
        ]
      });
    }

    // 3. CATEGORICAL & CONTINUOUS VARIABLE INFORMATION
    if (opt.variableInfo !== false) {
      const catRows = [];
      if (c.distribution === "binomial" && !dataset.isEventsTrials) {
        let evCount = 0;
        let refCount = 0;
        for (let i = 0; i < dataset.n; i++) {
          const w = dataset.hasWeight && dataset.weightType === "fweight" ? dataset.obsWeights[i] : 1;
          if (dataset.y[i] === 1) evCount += w;
          else refCount += w;
        }
        const tot = evCount + refCount;
        catRows.push({
          role: "Dependent",
          variable: c.dependent,
          category: `${dataContext.formatValueLabel(c.dependent, dataset.binaryEventValue)} (Event)`,
          n: evCount,
          pct: tot > 0 ? (evCount / tot) * 100 : 0
        });
        catRows.push({
          role: "Dependent",
          variable: c.dependent,
          category: `${dataContext.formatValueLabel(c.dependent, dataset.binaryRefValue)} (Reference)`,
          n: refCount,
          pct: tot > 0 ? (refCount / tot) * 100 : 0
        });
      }
      for (const fn of dataset.factors) {
        const info = dataset.factorInfo[fn];
        const tot = info.counts.reduce((a, b) => a + b, 0);
        info.displayLabels.forEach((lbl, idx) => {
          catRows.push({
            role: "Factor",
            variable: idx === 0 ? fn : "",
            category: lbl,
            n: info.counts[idx],
            pct: tot > 0 ? (info.counts[idx] / tot) * 100 : 0
          });
        });
      }
      if (catRows.length > 0) {
        blocks.push({
          id: "tbl_cat_info",
          type: "table",
          title: "Categorical Variable Information",
          columns: [
            { key: "role", label: "Role", align: "left", format: "text" },
            { key: "variable", label: "Variable", align: "left", format: "text" },
            { key: "category", label: "Category", align: "left", format: "text" },
            { key: "n", label: "N", align: "right", format: "integer" },
            { key: "pct", label: "Percent (%)", align: "right", format: "number", decimals: 1 }
          ],
          rows: catRows,
          footnotes: ["Note. Category labels reflect active SPSS-style Value Labels when defined."]
        });
      }

      const contRows = [];
      const unitW = dataset.hasWeight && dataset.weightType === "fweight"
        ? dataset.obsWeights
        : new Array(dataset.n).fill(1);

      if (c.distribution !== "binomial" || dataset.isEventsTrials) {
        const sY = computeWeightedStats(dataset.y, unitW);
        contRows.push({
          role: "Dependent",
          variable: dataset.isEventsTrials ? `${c.dependent} / Trials` : c.dependent,
          n: dataset.nEff,
          min: sY.min,
          max: sY.max,
          mean: sY.mean,
          sd: sY.sd
        });
      }
      for (const cv of dataset.covariates) {
        const sC = computeWeightedStats(dataset.covCols[cv], unitW);
        contRows.push({
          role: "Covariate",
          variable: cv,
          n: dataset.nEff,
          min: sC.min,
          max: sC.max,
          mean: sC.mean,
          sd: sC.sd
        });
      }
      if (contRows.length > 0) {
        blocks.push({
          id: "tbl_cont_info",
          type: "table",
          title: "Continuous Variable Information",
          columns: [
            { key: "role", label: "Role", align: "left", format: "text" },
            { key: "variable", label: "Variable", align: "left", format: "text" },
            { key: "n", label: "N", align: "right", format: "integer" },
            { key: "min", label: "Minimum", align: "right", format: "number", decimals: 3 },
            { key: "max", label: "Maximum", align: "right", format: "number", decimals: 3 },
            { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
            { key: "sd", label: "Std. Deviation", align: "right", format: "number", decimals: 3 }
          ],
          rows: contRows,
          footnotes: []
        });
      }
    }

    // 4. GOODNESS OF FIT & PSEUDO R-SQUARED
    const gof = computeGoodnessOfFit(dataset, fullFit, nullFit);
    if (opt.goodnessOfFit !== false) {
      blocks.push({
        id: "tbl_gof",
        type: "table",
        title: "Goodness of Fit",
        columns: [
          { key: "criterion", label: "Criterion", align: "left", format: "text" },
          { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "valuePerDf", label: "Value/df", align: "right", format: "number", decimals: 3 }
        ],
        rows: gof.criteria,
        footnotes: [
          `Note. Information criteria are in smaller-is-better form using k = ${fullFit.kParams} effective parameters and ${fullFit.llType} log-likelihood.`
        ]
      });
    }

    if (opt.pseudoR2) {
      const pr = gof.pseudoR2;
      const prNotes = ["Note. McFadden and Nagelkerke are reported when the null log-likelihood is strictly negative."];
      if (fullFit.distribution === "negbin" && fullFit.nbMethod === "mle") {
        prNotes.push(`Deviance R-Squared evaluates the nested null deviance at the full model's dispersion alpha = ${fullFit.nbAlpha.toFixed(4)} (Cameron & Windmeijer, 1996).`);
      }
      blocks.push({
        id: "tbl_pseudo_r2",
        type: "table",
        title: "Pseudo R-Squared Measures",
        columns: [
          { key: "measure", label: "Measure", align: "left", format: "text" },
          { key: "value", label: "Value", align: "right", format: "number", decimals: 4 }
        ],
        rows: [
          { measure: "Deviance R-Squared (Kullback-Leibler)", value: pr.devianceR2 },
          { measure: "McFadden", value: pr.mcfadden },
          { measure: "McFadden Adjusted", value: pr.mcfaddenAdj },
          { measure: "Cox and Snell", value: pr.coxSnell },
          { measure: "Nagelkerke (Cragg-Uhler)", value: pr.nagelkerke },
          { measure: "Squared Correlation Corr(Y, mu)^2", value: pr.corrSqR2 }
        ],
        footnotes: prNotes
      });
    }

    // 5. OMNIBUS TEST
    if (opt.omnibusTest !== false && fullFit.rank > nullFit.rank) {
      const omni = computeOmnibusTest(dataset, fullFit, nullFit, vceResult, fitOptions);
      const omniRows = [
        {
          test: "Likelihood Ratio Chi-Square",
          stat: omni.lrChi,
          df: omni.lrDf,
          p: omni.lrP
        },
        {
          test: omni.smallSample ? `Omnibus Wald F (df2 = ${omni.waldDf2})` : "Omnibus Wald Chi-Square",
          stat: omni.waldStat,
          df: omni.waldDf,
          p: omni.waldP
        }
      ];
      blocks.push({
        id: "tbl_omnibus",
        type: "table",
        title: "Omnibus Test",
        columns: [
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: omniRows,
        footnotes: [
          dataset.includeIntercept
            ? "Note. Compares the fitted model against the intercept-only model."
            : "Note. Compares the fitted model against the zero-index (null) model."
        ]
      });
    }

    // 6. TESTS OF MODEL EFFECTS (TYPE I / TYPE III)
    let effectsRes = null;
    if (opt.modelEffects !== false || opt.contrastMatrix) {
      runtime?.reportProgress?.("Computing Tests of Model Effects...");
      effectsRes = computeModelEffectTests(dataset, fullFit, vceResult, {
        ...fitOptions,
        effectType: opt.effectType || "type3",
        effectTest: opt.effectTest || "wald"
      });
    }

    if (opt.modelEffects !== false && effectsRes) {
      const testLabelMap = {
        wald: fitOptions.smallSample ? "Wald F" : "Wald Chi-Square",
        lr: fitOptions.smallSample ? "LR F" : "Likelihood Ratio Chi-Square",
        score: fitOptions.smallSample ? "Score F" : "Score Chi-Square"
      };
      const statColLabel = testLabelMap[opt.effectTest || "wald"] || "Chi-Square";

      if (effectsRes.type1Rows.length > 0) {
        blocks.push({
          id: "tbl_effects_type1",
          type: "table",
          title: "Tests of Model Effects (Type I Sequential)",
          columns: [
            { key: "source", label: "Source", align: "left", format: "text" },
            { key: "stat", label: statColLabel, align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            ...(fitOptions.smallSample ? [{ key: "df2", label: "df2", align: "right", format: "integer" }] : []),
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: effectsRes.type1Rows,
          footnotes: [`Note. Type I sequential tests using ${(opt.effectTest || "wald").toUpperCase()} statistics.`]
        });
      }

      if (effectsRes.type3Rows.length > 0) {
        blocks.push({
          id: "tbl_effects_type3",
          type: "table",
          title: "Tests of Model Effects (Type III)",
          columns: [
            { key: "source", label: "Source", align: "left", format: "text" },
            { key: "stat", label: statColLabel, align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            ...(fitOptions.smallSample ? [{ key: "df2", label: "df2", align: "right", format: "integer" }] : []),
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: effectsRes.type3Rows,
          footnotes: [`Note. Type III tests using ${(opt.effectTest || "wald").toUpperCase()} statistics.`]
        });
      }
    }

    // 7. PARAMETER ESTIMATES (WITH Exp(B) DEFAULT TRUE)
    runtime?.reportProgress?.("Building Parameter Estimates...");
    const paramRows = buildParameterEstimates(dataset, fullFit, vceResult, fitOptions);
    const includeExpB = opt.expB !== false;
    const ciLbl = `${fitOptions.ciLevel}%`;
    const ciKind = fitOptions.ciType === "profile" ? "Profile LR" : "Wald";

    if (opt.parameterEstimates !== false) {
      const cols = [
        { key: "parameter", label: "Parameter", align: "left", format: "text" },
        { key: "b", label: "B", align: "right", format: "number", decimals: 4 },
        { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
        { key: "ciLower", label: `${ciLbl} CI Lower`, align: "right", format: "number", decimals: 4 },
        { key: "ciUpper", label: `${ciLbl} CI Upper`, align: "right", format: "number", decimals: 4 },
        { key: "stat", label: fitOptions.smallSample ? "t" : "Wald Chi-Sq", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ];
      if (includeExpB) {
        cols.push(
          { key: "expB", label: "Exp(B)", align: "right", format: "number", decimals: 4 },
          { key: "expLower", label: `${ciLbl} Exp Lower`, align: "right", format: "number", decimals: 4 },
          { key: "expUpper", label: `${ciLbl} Exp Upper`, align: "right", format: "number", decimals: 4 }
        );
      }

      const paramNotes = [
        `Note. Dependent Variable: ${c.dependent}. Distribution: ${distObj.label}; Link: ${linkObj.label}.`
        + (fitOptions.smallSample ? ` t-tests evaluated at df = ${fullFit.dfResid}.` : "")
        + (fullFit.aliasedIndices.length > 0 ? " Redundant parameters are set to 0." : "")
      ];
      if (fitOptions.ciType === "profile" && isSandwichVce) {
        paramNotes.push(`Profile LR CIs are model-based (unadjusted for ${vceResult.vceType.toUpperCase()} sandwich VCE).`);
      }

      blocks.push({
        id: "tbl_param_estimates",
        type: "table",
        title: `Parameter Estimates (${ciLbl} ${ciKind} CI)`,
        columns: cols,
        rows: paramRows,
        footnotes: paramNotes
      });
    }

    // 8. DISPERSION & LAGRANGE MULTIPLIER TESTS
    if (opt.overdispersionTests) {
      runtime?.reportProgress?.("Running dispersion and Lagrange Multiplier tests...");
      const dispRows = computeOverdispersionAndLmTests(dataset, fullFit, fitOptions);
      if (dispRows.length > 0) {
        blocks.push({
          id: "tbl_dispersion_tests",
          type: "table",
          title: "Dispersion & Lagrange Multiplier Tests",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "estimate", label: "Estimate / Ratio", align: "right", format: "number", decimals: 4 },
            { key: "statName", label: "Stat Type", align: "left", format: "text" },
            { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "pOneSided", label: "p (1-sided)", align: "right", format: "pvalue", decimals: 3 },
            { key: "pTwoSided", label: "p (2-sided)", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: dispRows,
          footnotes: ["Note. NB2 vs. Poisson LR test uses the 50:50 chibar2(01) boundary mixture distribution (Self & Liang, 1987)."]
        });
      } else {
        blocks.push({
          id: "notice_disp_na",
          type: "notice",
          level: "info",
          message: "Dispersion/LM tests apply to Poisson, Negative Binomial, or fixed-scale Normal/Gamma/Inverse Gaussian models."
        });
      }
    }

    // 9. PREGIBON LINK TEST (STATA linktest)
    if (opt.linkTest) {
      runtime?.reportProgress?.("Running Pregibon Link Test...");
      const lt = computePregibonLinkTest(dataset, fullFit, vceResult, fitOptions);
      if (lt && lt.rows.length > 0) {
        blocks.push({
          id: "tbl_linktest",
          type: "table",
          title: "Pregibon Link Specification Test (linktest)",
          columns: [
            { key: "term", label: "Term", align: "left", format: "text" },
            { key: "b", label: "B", align: "right", format: "number", decimals: 4 },
            { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
            { key: "stat", label: lt.smallSample ? "t" : "z", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: lt.rows,
          footnotes: ["Note. Auxiliary GLM regresses Y on the linear predictor (_hat) and its square (_hatsq)."]
        });
      }
    }

    // 10. COLLINEARITY DIAGNOSTICS (WEIGHTED GVIF)
    if (opt.collinearity) {
      const gvifRows = computeGlzGvif(dataset, fullFit);
      if (gvifRows.length > 0) {
        blocks.push({
          id: "tbl_gvif",
          type: "table",
          title: "Collinearity Diagnostics (Weighted VIF / GVIF)",
          columns: [
            { key: "term", label: "Model Term", align: "left", format: "text" },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "gvif", label: "GVIF", align: "right", format: "number", decimals: 3 },
            { key: "gvifAdj", label: "GVIF^(1/(2*df))", align: "right", format: "number", decimals: 3 },
            { key: "vifEquiv", label: "VIF Equivalent", align: "right", format: "number", decimals: 3 },
            { key: "tolerance", label: "Tolerance", align: "right", format: "number", decimals: 4 }
          ],
          rows: gvifRows,
          footnotes: ["Note. Generalized VIF computed from the weighted Fisher information matrix (Fox & Monette, 1992)."]
        });
      }
    }

    // 11. ESTIMATED MARGINAL MEANS & PAIRWISE / CONTRAST COMPARISONS
    let emResults = [];
    if (opt.emMeans || opt.plotEmMeans) {
      runtime?.reportProgress?.("Computing Estimated Marginal Means...");
      emResults = computeGlzEmMeans(dataset, fullFit, vceResult, {
        scale: opt.emScale || "response",
        contrastType: opt.emContrast || "pairwise",
        adjustment: opt.emAdjustment || "bonferroni",
        ciLevel: fitOptions.ciLevel,
        smallSample: fitOptions.smallSample
      });
    }

    if (opt.emMeans && emResults.length > 0) {
      const scaleTag = (opt.emScale || "response") === "response" ? "Response Scale" : "Linear Predictor Scale";
      const adjTag = (opt.emAdjustment || "bonferroni").replace("_", " ").toUpperCase();

      for (let gIdx = 0; gIdx < emResults.length; gIdx++) {
        const grp = emResults[gIdx];
        blocks.push({
          id: `tbl_em_means_${gIdx}`,
          type: "table",
          title: `Estimated Marginal Means: ${grp.groupLabel} (${scaleTag})`,
          columns: [
            { key: "cellLabel", label: grp.groupLabel, align: "left", format: "text" },
            { key: "estimate", label: "Mean", align: "right", format: "number", decimals: 4 },
            { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
            { key: "ciLower", label: `${ciLbl} CI Lower`, align: "right", format: "number", decimals: 4 },
            { key: "ciUpper", label: `${ciLbl} CI Upper`, align: "right", format: "number", decimals: 4 }
          ],
          rows: grp.cells,
          footnotes: [
            grp.scale === "response"
              ? "Note. Evaluated at sample means of covariates and balanced equal weights across non-displayed factors. Confidence intervals back-transformed from linear predictor scale and bounded to distribution domain."
              : "Note. Evaluated on the linear predictor scale (eta) at sample means of covariates and balanced equal weights across non-displayed factors."
          ]
        });

        if (grp.comparisons.length > 0) {
          const scaleSeNote = grp.scale === "response"
            ? "Delta-method standard errors used on response scale."
            : "Standard errors evaluated on the linear predictor scale (eta).";
          blocks.push({
            id: `tbl_em_comp_${gIdx}`,
            type: "table",
            title: `EM Means Comparisons: ${grp.groupLabel} (${grp.contrastType.toUpperCase()}, ${adjTag})`,
            columns: [
              { key: "labelI", label: "(I) Level", align: "left", format: "text" },
              { key: "labelJ", label: "(J) Reference", align: "left", format: "text" },
              { key: "diff", label: "Mean Diff (I-J)", align: "right", format: "number", decimals: 4 },
              { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
              { key: "ciLower", label: `${ciLbl} CI Lower`, align: "right", format: "number", decimals: 4 },
              { key: "ciUpper", label: `${ciLbl} CI Upper`, align: "right", format: "number", decimals: 4 },
              { key: "p", label: "Adj. p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: grp.comparisons,
            footnotes: [`Note. Multiple comparison adjustment: ${adjTag}. ${scaleSeNote}`]
          });
        }
      }
    }

    // 12. MARGINAL EFFECTS (AME / MEM)
    if (opt.marginalEffects) {
      runtime?.reportProgress?.("Computing Marginal Effects (Delta-Method SE)...");
      const meType = opt.marginalType || "ame";
      const meRows = computeGlzMarginalEffects(dataset, fullFit, vceResult, {
        type: meType,
        ciLevel: fitOptions.ciLevel,
        smallSample: fitOptions.smallSample
      });
      if (meRows.length > 0) {
        const meNotes = [
          "Note. Evaluated on the expected response scale E[Y|X]. Discrete change reported for factors; central-difference derivative for covariates."
        ];
        if (meType === "mem" && dataset.hasOffset) {
          meNotes.push(
            dataset.offsetMode === "exposure"
              ? "Exposure evaluated at the weighted mean of ln(E) on the linear predictor scale (SPSS EMMEANS convention)."
              : "Offset evaluated at the weighted sample mean."
          );
        }
        blocks.push({
          id: "tbl_marginal_effects",
          type: "table",
          title: meType === "mem"
            ? `Marginal Effects at Means (MEM, ${ciLbl} CI)`
            : `Average Marginal Effects (AME, ${ciLbl} CI)`,
          columns: [
            { key: "variable", label: "Predictor", align: "left", format: "text" },
            { key: "contrast", label: "Contrast / Derivative", align: "left", format: "text" },
            { key: "estimate", label: "dy/dx", align: "right", format: "number", decimals: 4 },
            { key: "se", label: "Delta-Method SE", align: "right", format: "number", decimals: 4 },
            { key: "stat", label: fitOptions.smallSample ? "t" : "z", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "ciLower", label: `${ciLbl} CI Lower`, align: "right", format: "number", decimals: 4 },
            { key: "ciUpper", label: `${ciLbl} CI Upper`, align: "right", format: "number", decimals: 4 }
          ],
          rows: meRows,
          footnotes: meNotes
        });
      }
    }

    // 13. COVARIANCE & CORRELATION MATRICES (EXPLICIT ROW LABELS AS APA TABLE)
    const activeParamNames = fullFit.keptIndices.map((idx) => dataset.colMeta[idx].paramLabel);
    if (opt.covMatrix && activeParamNames.length > 0) {
      const covCols = [
        { key: "rowLabel", label: "Parameter", align: "left", format: "text" },
        ...activeParamNames.map((nm, j) => ({ key: `c_${j}`, label: nm, align: "right", format: "number", decimals: 4 }))
      ];
      const covRows = activeParamNames.map((nm, i) => {
        const obj = { rowLabel: nm };
        for (let j = 0; j < activeParamNames.length; j++) obj[`c_${j}`] = vceResult.cov[i][j];
        return obj;
      });
      blocks.push({
        id: "tbl_cov_matrix",
        type: "table",
        title: "Covariance Matrix for Parameter Estimates",
        columns: covCols,
        rows: covRows,
        footnotes: [`Note. Covariance estimator: ${vceResult.vceType.toUpperCase()}.`]
      });
    }

    if (opt.corrMatrix && activeParamNames.length > 0) {
      const sds = activeParamNames.map((_, i) => Math.sqrt(Math.max(vceResult.cov[i][i], 1e-15)));
      const corrCols = [
        { key: "rowLabel", label: "Parameter", align: "left", format: "text" },
        ...activeParamNames.map((nm, j) => ({ key: `c_${j}`, label: nm, align: "right", format: "number", decimals: 3 }))
      ];
      const corrRows = activeParamNames.map((nm, i) => {
        const obj = { rowLabel: nm };
        for (let j = 0; j < activeParamNames.length; j++) {
          obj[`c_${j}`] = vceResult.cov[i][j] / (sds[i] * sds[j]);
        }
        return obj;
      });
      blocks.push({
        id: "tbl_corr_matrix",
        type: "table",
        title: "Correlation Matrix for Parameter Estimates",
        columns: corrCols,
        rows: corrRows,
        footnotes: []
      });
    }

    // 14. CONTRAST COEFFICIENT (L) MATRICES
    if (opt.contrastMatrix && effectsRes && effectsRes.lMatrices.length > 0) {
      const lCols = [
        { key: "source", label: "Effect", align: "left", format: "text" },
        { key: "rowIdx", label: "L Row", align: "right", format: "integer" },
        ...activeParamNames.map((nm, j) => ({ key: `c_${j}`, label: nm, align: "right", format: "number", decimals: 2 }))
      ];
      const lRows = [];
      for (const lm of effectsRes.lMatrices) {
        lm.L.forEach((rowVec, rIdx) => {
          const obj = { source: rIdx === 0 ? lm.source : "", rowIdx: rIdx + 1 };
          for (let j = 0; j < activeParamNames.length; j++) obj[`c_${j}`] = rowVec[j];
          lRows.push(obj);
        });
      }
      blocks.push({
        id: "tbl_contrast_l",
        type: "table",
        title: "Contrast Coefficient (L) Matrices",
        columns: lCols,
        rows: lRows,
        footnotes: ["Note. Each row defines a linear hypothesis L * beta = 0 tested in Tests of Model Effects."]
      });
    }

    // 15. ITERATION HISTORY
    if (opt.iterationHistory && fullFit.history.length > 0) {
      blocks.push({
        id: "tbl_iter_history",
        type: "table",
        title: "Iteration History",
        columns: [
          { key: "iter", label: "Iteration", align: "right", format: "integer" },
          { key: "method", label: "Step Method", align: "left", format: "text" },
          { key: "deviance", label: "Deviance", align: "right", format: "number", decimals: 5 },
          { key: "maxChange", label: "Max Rel. Step", align: "right", format: "number", decimals: 6 },
          { key: "halvings", label: "Step Halvings", align: "right", format: "integer" }
        ],
        rows: fullFit.history,
        footnotes: []
      });
    }

    // 16. CASEWISE PREDICTIONS, RESIDUALS & DIAGNOSTIC PLOTS
    const needCasewise = Boolean(
      opt.casewiseTable || opt.plotResidFitted || opt.plotQQ || opt.plotCook
    );
    let casewise = null;
    if (needCasewise) {
      runtime?.reportProgress?.("Computing casewise residuals, leverage, and Cook's distance...");
      casewise = computeCasewiseDiagnostics(dataset, fullFit, vceResult, {
        ciLevel: fitOptions.ciLevel,
        smallSample: fitOptions.smallSample,
        outlierThreshold: Number(opt.outlierThreshold) || 2.5
      });
    }

    if (opt.casewiseTable && casewise) {
      const mode = opt.casewiseMode || "outliers";
      const rowsToShow = mode === "all"
        ? casewise.cases
        : casewise.cases.filter((r) => r.isOutlier);

      if (rowsToShow.length > 0) {
        blocks.push({
          id: "tbl_casewise",
          type: "table",
          title: mode === "all"
            ? "Casewise Predictions, Residuals & Influence Diagnostics (All Valid Cases)"
            : `Casewise Outlier & Influence Diagnostics (|Std. Deviance| > ${casewise.outlierThreshold} or Cook's D > ${casewise.cookCutoff.toFixed(3)})`,
          columns: [
            { key: "caseNum", label: "Case", align: "right", format: "integer" },
            { key: "observed", label: "Observed", align: "right", format: "number", decimals: 3 },
            { key: "predicted", label: "Pred. Mean", align: "right", format: "number", decimals: 3 },
            { key: "linearPredictor", label: "Linear Pred.", align: "right", format: "number", decimals: 3 },
            { key: "stdPearsonResid", label: "Std. Pearson", align: "right", format: "number", decimals: 3 },
            { key: "stdDevianceResid", label: "Std. Deviance", align: "right", format: "number", decimals: 3 },
            { key: "likelihoodResid", label: "Likelihood Res.", align: "right", format: "number", decimals: 3 },
            { key: "anscombeResid", label: "Anscombe Res.", align: "right", format: "number", decimals: 3 },
            { key: "quantileResid", label: "Quantile Res.", align: "right", format: "number", decimals: 3 },
            { key: "leverage", label: "Leverage", align: "right", format: "number", decimals: 4 },
            { key: "cooksD", label: "Cook's D", align: "right", format: "number", decimals: 4 }
          ],
          rows: rowsToShow,
          footnotes: [
            `Note. Showing ${rowsToShow.length} of ${dataset.n} valid cases. Cook's D reference cutoff 4/n = ${casewise.cookCutoff.toFixed(4)}; leverage cutoff 2p/n = ${casewise.levCutoff.toFixed(4)}.`
          ]
        });
      } else {
        blocks.push({
          id: "notice_no_outliers",
          type: "notice",
          level: "info",
          message: `No cases exceeded the outlier threshold (|Std. Deviance Residual| > ${casewise.outlierThreshold}) or Cook's distance cutoff (4/n = ${casewise.cookCutoff.toFixed(4)}).`
        });
      }
    }

    // 17. VECTOR SVG DIAGNOSTIC PLOTS
    const residPlotType = opt.plotResidType || "quantile";
    if (opt.plotResidFitted && casewise) {
      blocks.push({
        id: "chart_resid_fitted",
        type: "chart",
        title: "Residuals vs. Linear Predictor Plot",
        renderType: "svg",
        svg: buildResidualsVsFittedSvg(casewise, residPlotType, "eta"),
        footnotes: ["Note. Dashed red line marks zero residual; dotted gray lines mark +/-2."]
      });
    }

    if (opt.plotQQ && casewise) {
      blocks.push({
        id: "chart_qq",
        type: "chart",
        title: "Normal Q-Q Plot of Residuals",
        renderType: "svg",
        svg: buildNormalQQSvg(casewise, residPlotType),
        footnotes: ["Note. Randomized quantile residuals (Dunn & Smyth, 1996) are seeded for reproducibility."]
      });
    }

    if (opt.plotCook && casewise) {
      blocks.push({
        id: "chart_cook",
        type: "chart",
        title: "Cook's Distance Influence Plot",
        renderType: "svg",
        svg: buildInfluenceCookSvg(casewise),
        footnotes: [`Note. Dashed threshold at 4/n = ${casewise.cookCutoff.toFixed(4)}.`]
      });
    }

    if (opt.plotForest) {
      const useExpPlot = includeExpB && (c.link === "log" || c.link === "logit");
      const forestSvg = buildCoefficientForestSvg(paramRows, useExpPlot, fitOptions.ciLevel);
      if (forestSvg) {
        blocks.push({
          id: "chart_forest",
          type: "chart",
          title: useExpPlot ? "Exponentiated Parameter Estimates Forest Plot" : "Parameter Estimates Forest Plot",
          renderType: "svg",
          svg: forestSvg,
          footnotes: [`Note. Excludes intercept and redundant parameters. Reference line at ${useExpPlot ? "1.0" : "0.0"}.`]
        });
      }
    }

    if (opt.plotEmMeans && emResults.length > 0) {
      emResults.forEach((grp, idx) => {
        const emSvg = buildEmMeansProfileSvg(grp, fitOptions.ciLevel);
        if (emSvg) {
          blocks.push({
            id: `chart_em_${idx}`,
            type: "chart",
            title: `EM Means Profile Plot: ${grp.groupLabel}`,
            renderType: "svg",
            svg: emSvg,
            footnotes: [`Note. Error bars represent ${fitOptions.ciLevel}% confidence intervals.`]
          });
        }
      });
    }

    return {
      title: "Generalized Linear Models (GLMz)",
      subtitle: `${distObj.label} (${linkObj.label} Link) — Dependent: ${c.dependent}`,
      meta: {
        nUsed: dataset.n,
        nExcluded: dataset.nTotal - dataset.n
      },
      blocks
    };
  }
};
