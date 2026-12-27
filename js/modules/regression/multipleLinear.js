/**
 * multipleLinear.js — Multiple Linear Regression with 3-Block Hierarchical Entry 
 * (Enter / Stepwise / Remove / Backward / Forward per block), Multicollinearity
 * Diagnostics (VIF, Tolerance, Mean VIF, Belsley-Kuh-Welsch per model), Excluded
 * Variables (with Minimum Tolerance per model), Coefficient Correlations & Covariances,
 * Classical Assumptions, Parameter Stability (CUSUM / CUSUMSQ), and Influence Diagnostics.
 * Compliant with SAT SPEC.md v1.4 (100% English UI, APA Tables, Zero Narrative).
 */

import {
  runHierarchicalBlocks,
  computeDescriptivesAndCorrelations
} from "./linearCore.js";

import {
  computeRamseyReset,
  computeLackOfFitTest,
  computeNormalityDiagnostics,
  computeHeteroskedasticityTests,
  computeCollinearityDiagnostics,
  computeAutocorrelationTests,
  computeCusumTests,
  computeResidualsSummaryAndCasewise
} from "./linearDiagnostics.js";

import {
  buildScatterFitSVG,
  buildCoefficientPlotSVG,
  buildZpredSresidSVG,
  buildQQPlotSVG,
  buildResidualHistogramSVG,
  buildOutlierIndexSVG,
  buildCooksDistanceSVG,
  buildCusumSVG,
  buildCusumSqSVG
} from "./linearPlots.js";

/* ============================================================================
 * INTERNAL HELPERS
 * ========================================================================== */

const BLOCK_METHOD_CHOICES = [
  { value: "enter", label: "Enter" },
  { value: "stepwise", label: "Stepwise" },
  { value: "remove", label: "Remove" },
  { value: "backward", label: "Backward" },
  { value: "forward", label: "Forward" }
];

function getSingleSlotVar(slots, slotId) {
  if (!slots) return null;
  const val = slots[slotId];
  if (Array.isArray(val)) return val.length > 0 ? val[0] : null;
  return typeof val === "string" && val.trim() !== "" ? val : null;
}

function getMultiSlotVars(slots, slotId) {
  if (!slots) return [];
  const val = slots[slotId];
  if (Array.isArray(val)) return val.filter((v) => typeof v === "string" && v.trim() !== "");
  if (typeof val === "string" && val.trim() !== "") return [val];
  return [];
}

function isValidNumber(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function formatPInline(p) {
  if (!Number.isFinite(p)) return "—";
  return p < 0.001 ? "< .001" : p.toFixed(3);
}

function methodDisplayName(method) {
  if (method === "forward") return "Forward";
  if (method === "backward") return "Backward";
  if (method === "stepwise") return "Stepwise";
  if (method === "remove") return "Remove";
  return "Enter";
}

function deduplicateOrdered(arrays) {
  const seen = new Set();
  const out = [];
  for (const arr of arrays) {
    for (const v of arr) {
      if (!seen.has(v)) {
        seen.add(v);
        out.push(v);
      }
    }
  }
  return out;
}

/* ============================================================================
 * MODULE DEFINITION (SAT SPEC v1.4)
 * ========================================================================== */

export default {
  meta: {
    id: "multiple-linear-regression",
    name: "Multiple Linear Regression",
    category: "regression",
    engine: "js-sync",
    requiresData: true,
    version: "1.1.0",
    customPanel: false
  },

  slots: [
    {
      id: "dependent",
      label: "Dependent Variable (Y)",
      multiple: false,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale"]
    },
    {
      id: "block1",
      label: "Block 1: Independent Variables",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal"]
    },
    {
      id: "block2",
      label: "Block 2: Independent Variables (Optional)",
      multiple: true,
      required: false,
      minItems: 0,
      allowedMeasures: ["scale", "ordinal"]
    },
    {
      id: "block3",
      label: "Block 3: Independent Variables (Optional)",
      multiple: true,
      required: false,
      minItems: 0,
      allowedMeasures: ["scale", "ordinal"]
    },
    {
      id: "weights",
      label: "WLS Weight (Optional)",
      multiple: false,
      required: false,
      minItems: 0,
      allowedMeasures: ["scale"]
    }
  ],

  options: [
    {
      group: "Model & Hierarchical Blocks",
      collapsed: false,
      items: [
        {
          id: "block1Method",
          type: "select",
          label: "Block 1 Method",
          default: "enter",
          choices: BLOCK_METHOD_CHOICES
        },
        {
          id: "block2Method",
          type: "select",
          label: "Block 2 Method",
          default: "enter",
          choices: BLOCK_METHOD_CHOICES
        },
        {
          id: "block3Method",
          type: "select",
          label: "Block 3 Method",
          default: "enter",
          choices: BLOCK_METHOD_CHOICES
        },
        {
          id: "pEnter",
          type: "number",
          label: "Selection entry criterion (PIN ≤)",
          default: 0.05,
          min: 0.001,
          max: 0.50,
          step: 0.01
        },
        {
          id: "pRemove",
          type: "number",
          label: "Selection removal criterion (POUT ≥)",
          default: 0.10,
          min: 0.002,
          max: 0.90,
          step: 0.01
        },
        {
          id: "includeIntercept",
          type: "checkbox",
          label: "Include intercept",
          default: true
        },
        {
          id: "seMethod",
          type: "select",
          label: "Standard Error Estimator",
          default: "OLS",
          choices: [
            { value: "OLS", label: "OLS (Standard)" },
            { value: "HC0", label: "HC0 (White)" },
            { value: "HC1", label: "HC1 (MacKinnon-White)" },
            { value: "HC2", label: "HC2 (Leverage-Adjusted)" },
            { value: "HC3", label: "HC3 (Davidson-MacKinnon)" },
            { value: "HC4", label: "HC4 (Cribari-Neto)" },
            { value: "HAC", label: "HAC (Newey-West)" }
          ]
        },
        {
          id: "hacLag",
          type: "number",
          label: "HAC lag bandwidth (0 = Auto)",
          default: 0,
          min: 0,
          max: 50,
          step: 1
        }
      ]
    },
    {
      group: "Statistics",
      collapsed: false,
      items: [
        {
          id: "ci",
          type: "checkbox",
          label: "Confidence intervals",
          default: false
        },
        {
          id: "ciLevel",
          type: "number",
          label: "Confidence level (%)",
          default: 95,
          min: 50,
          max: 99.9,
          step: 0.5,
          dependsOn: "ci"
        },
        {
          id: "partPartial",
          type: "checkbox",
          label: "Part & partial correlations",
          default: false
        },
        {
          id: "collinearityStats",
          type: "checkbox",
          label: "Collinearity statistics (Tolerance, VIF, Mean VIF)",
          default: false
        },
        {
          id: "collinearityDiag",
          type: "checkbox",
          label: "Collinearity diagnostics (Eigenvalues & Condition Index)",
          default: false
        },
        {
          id: "infoCriteria",
          type: "checkbox",
          label: "Information criteria (AIC, AICc, BIC, Log-Lik)",
          default: false
        },
        {
          id: "descriptives",
          type: "checkbox",
          label: "Descriptives & Pearson correlation matrix",
          default: false
        },
        {
          id: "covMatrix",
          type: "checkbox",
          label: "Coefficient correlations & covariance matrix",
          default: false
        }
      ]
    },
    {
      group: "Assumption Checks",
      collapsed: true,
      items: [
        {
          id: "ramseyReset",
          type: "checkbox",
          label: "Linearity (Ramsey RESET)",
          default: false
        },
        {
          id: "resetPowers",
          type: "select",
          label: "RESET fitted powers",
          default: "2",
          choices: [
            { value: "1", label: "Power 2 (ŷ²)" },
            { value: "2", label: "Powers 2–3 (ŷ², ŷ³)" },
            { value: "3", label: "Powers 2–4 (ŷ², ŷ³, ŷ⁴)" }
          ],
          dependsOn: "ramseyReset"
        },
        {
          id: "lackOfFit",
          type: "checkbox",
          label: "Lack of Fit test (Pure Error)",
          default: false
        },
        {
          id: "normality",
          type: "checkbox",
          label: "Normality of residuals (SW, KS-Lilliefors, JB)",
          default: false
        },
        {
          id: "heteroskedasticity",
          type: "checkbox",
          label: "Heteroskedasticity (BP, Mod. BP, White, Glejser)",
          default: false
        },
        {
          id: "whiteCrossTerms",
          type: "select",
          label: "White test cross-terms",
          default: "auto",
          choices: [
            { value: "auto", label: "Auto (Include if df permits)" },
            { value: "include", label: "Include cross-terms" },
            { value: "exclude", label: "No cross-terms (Squared only)" }
          ],
          dependsOn: "heteroskedasticity"
        },
        {
          id: "autocorrelation",
          type: "checkbox",
          label: "Autocorrelation (Durbin-Watson, BG LM)",
          default: false
        },
        {
          id: "bgLags",
          type: "number",
          label: "Breusch-Godfrey lag order",
          default: 2,
          min: 1,
          max: 12,
          step: 1,
          dependsOn: "autocorrelation"
        }
      ]
    },
    {
      group: "Stability Tests (Recursive)",
      collapsed: true,
      items: [
        {
          id: "cusum",
          type: "checkbox",
          label: "CUSUM test & plot (5% bounds)",
          default: false
        },
        {
          id: "cusumSq",
          type: "checkbox",
          label: "CUSUM of Squares test & plot (5% bounds)",
          default: false
        }
      ]
    },
    {
      group: "Residuals & Diagnostics",
      collapsed: true,
      items: [
        {
          id: "residualsStats",
          type: "checkbox",
          label: "Residuals statistics summary",
          default: false
        },
        {
          id: "casewise",
          type: "checkbox",
          label: "Casewise diagnostics (Outliers & Influence)",
          default: false
        },
        {
          id: "outlierThreshold",
          type: "number",
          label: "Outlier cutoff (|Std. Residual| >)",
          default: 3.0,
          min: 1.5,
          max: 6.0,
          step: 0.5,
          dependsOn: "casewise"
        }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        {
          id: "plotObsPred",
          type: "checkbox",
          label: "Observed vs. predicted plot",
          default: false
        },
        {
          id: "plotCoefBeta",
          type: "checkbox",
          label: "Coefficient plot (Standardized β with CI)",
          default: false
        },
        {
          id: "plotCoefB",
          type: "checkbox",
          label: "Coefficient plot (Unstandardized B with CI)",
          default: false
        },
        {
          id: "plotZpredSresid",
          type: "checkbox",
          label: "Residuals vs. predicted (ZPRED vs. SRESID)",
          default: false
        },
        {
          id: "plotQQ",
          type: "checkbox",
          label: "Normal Q-Q plot of standardized residuals",
          default: false
        },
        {
          id: "plotHistogram",
          type: "checkbox",
          label: "Histogram of standardized residuals",
          default: false
        },
        {
          id: "plotOutlier",
          type: "checkbox",
          label: "Outlier index plot (ZRESID)",
          default: false
        },
        {
          id: "plotCooks",
          type: "checkbox",
          label: "Cook's distance influence plot",
          default: false
        }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const slots = config?.slots || {};
    const opts = config?.options || {};

    const yName = getSingleSlotVar(slots, "dependent");
    const b1Vars = getMultiSlotVars(slots, "block1");
    const b2Vars = getMultiSlotVars(slots, "block2");
    const b3Vars = getMultiSlotVars(slots, "block3");
    const wName = getSingleSlotVar(slots, "weights");

    const m1 = opts.block1Method || "enter";
    const m2 = opts.block2Method || "enter";
    const m3 = opts.block3Method || "enter";

    if (!yName) errors.push("Please assign a Dependent Variable (Y).");
    if (b1Vars.length === 0) {
      errors.push("Please assign at least one predictor to Block 1.");
    }
    if (b1Vars.length > 0 && m1 === "remove") {
      errors.push("Block 1 cannot use 'Remove' because no variables have entered the model yet.");
    }

    const allPredNames = deduplicateOrdered([b1Vars, b2Vars, b3Vars]);
    const allPredSet = new Set(allPredNames);

    if (yName && allPredSet.has(yName)) {
      errors.push("Dependent Variable (Y) cannot also be assigned to any predictor block.");
    }
    if (wName && (wName === yName || allPredSet.has(wName))) {
      errors.push("WLS Weight variable must be different from Y and predictor variables.");
    }

    // Validate Remove blocks reference at least one variable from earlier blocks
    if (b2Vars.length > 0 && m2 === "remove") {
      const prevSet = new Set(b1Vars);
      if (!b2Vars.some((v) => prevSet.has(v))) {
        warnings.push("Block 2 is set to 'Remove', but none of its variables appear in Block 1.");
      }
    }
    if (b3Vars.length > 0 && m3 === "remove") {
      const prevSet = new Set([...b1Vars, ...b2Vars]);
      if (!b3Vars.some((v) => prevSet.has(v))) {
        warnings.push("Block 3 is set to 'Remove', but none of its variables appear in Block 1 or Block 2.");
      }
    }

    // Validate PIN / POUT if any active block uses Forward, Backward, or Stepwise
    const activeMethods = [m1];
    if (b2Vars.length > 0) activeMethods.push(m2);
    if (b3Vars.length > 0) activeMethods.push(m3);

    const usesEnterCrit = activeMethods.some((m) => m === "forward" || m === "stepwise");
    const usesRemoveCrit = activeMethods.some((m) => m === "backward" || m === "stepwise");
    const usesStepwise = activeMethods.includes("stepwise");
    const pEnter = Number(opts.pEnter);
    const pRemove = Number(opts.pRemove);

    if (usesEnterCrit && (!Number.isFinite(pEnter) || pEnter <= 0 || pEnter >= 1)) {
      errors.push("Selection entry criterion (PIN ≤) must be between 0.001 and 0.99.");
    }
    if (usesRemoveCrit && (!Number.isFinite(pRemove) || pRemove <= 0 || pRemove >= 1)) {
      errors.push("Selection removal criterion (POUT ≥) must be between 0.002 and 0.99.");
    }
    if (usesStepwise && Number.isFinite(pEnter) && Number.isFinite(pRemove) && pRemove <= pEnter) {
      errors.push("In Stepwise selection, removal criterion (POUT ≥) must be strictly greater than entry criterion (PIN ≤).");
    }

    if (opts.ci) {
      const cl = Number(opts.ciLevel);
      if (!Number.isFinite(cl) || cl < 50 || cl >= 100) {
        errors.push("Confidence level must be between 50% and 99.9%.");
      }
    }

    if (errors.length > 0) {
      return { valid: false, errors, warnings };
    }

    const reqVars = wName ? [yName, ...allPredNames, wName] : [yName, ...allPredNames];
    const mat = dataContext.getMatrix(reqVars, { missing: "listwise" });
    const includeIntercept = opts.includeIntercept !== false;
    const totalParams = allPredNames.length + (includeIntercept ? 1 : 0);
    const minObs = totalParams + 1;

    if (mat.nUsed < minObs) {
      errors.push(
        `At least ${minObs} complete observations are required for ${allPredNames.length} unique predictor(s) (found ${mat.nUsed}).`
      );
      return { valid: false, errors, warnings };
    }

    for (let c = 0; c < reqVars.length; c++) {
      let minV = Infinity;
      let maxV = -Infinity;
      let maxAbs = 0;
      for (let i = 0; i < mat.nUsed; i++) {
        const val = Number(mat.rows[i][c]);
        if (!isValidNumber(val)) {
          errors.push(`Variable (${reqVars[c]}) contains non-numeric values.`);
          return { valid: false, errors, warnings };
        }
        if (val < minV) minV = val;
        if (val > maxV) maxV = val;
        if (Math.abs(val) > maxAbs) maxAbs = Math.abs(val);
      }

      if (c === 0) {
        if (maxV - minV < 1e-12) {
          warnings.push(`Dependent Variable (${yName}) has zero variance; fit statistics may be undefined.`);
        }
      } else if (wName && c === reqVars.length - 1) {
        if (minV <= 0) {
          errors.push(`WLS Weight variable (${wName}) must contain strictly positive values (> 0).`);
        }
      } else {
        if (includeIntercept && maxV - minV < 1e-12) {
          errors.push(`Predictor (${reqVars[c]}) has zero variance.`);
        } else if (!includeIntercept && maxAbs < 1e-12) {
          errors.push(`Predictor (${reqVars[c]}) is identically zero.`);
        }
      }
    }

    if (allPredNames.length === 1) {
      warnings.push("Only 1 predictor assigned; collinearity metrics (VIF/Tolerance) are trivial (VIF = 1.000).");
    }
    if (mat.nExcluded > 0) {
      warnings.push(`${mat.nExcluded} case(s) with missing values were excluded listwise.`);
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config) {
    const slots = config?.slots || {};
    const opts = config?.options || {};

    const yName = getSingleSlotVar(slots, "dependent");
    const b1Vars = getMultiSlotVars(slots, "block1");
    const b2Vars = getMultiSlotVars(slots, "block2");
    const b3Vars = getMultiSlotVars(slots, "block3");
    const wName = getSingleSlotVar(slots, "weights");

    const m1 = opts.block1Method || "enter";
    const m2 = opts.block2Method || "enter";
    const m3 = opts.block3Method || "enter";

    const pEnter = Number.isFinite(Number(opts.pEnter)) ? Number(opts.pEnter) : 0.05;
    const pRemove = Number.isFinite(Number(opts.pRemove)) ? Number(opts.pRemove) : 0.10;
    const includeIntercept = opts.includeIntercept !== false;
    const seMethod = opts.seMethod || "OLS";
    const hacLagRaw = Number(opts.hacLag);
    const hacLag = seMethod === "HAC" && Number.isFinite(hacLagRaw) && hacLagRaw >= 1
      ? Math.round(hacLagRaw)
      : null;
    const ciLevel = Number.isFinite(Number(opts.ciLevel)) ? Number(opts.ciLevel) : 95;

    const allPredNames = deduplicateOrdered([b1Vars, b2Vars, b3Vars]);
    const varToIdx = new Map();
    allPredNames.forEach((nm, idx) => varToIdx.set(nm, idx));

    const blocksConfig = [];
    if (b1Vars.length > 0) {
      blocksConfig.push({
        blockNumber: 1,
        method: m1,
        indices: deduplicateOrdered([b1Vars]).map((v) => varToIdx.get(v))
      });
    }
    if (b2Vars.length > 0) {
      blocksConfig.push({
        blockNumber: 2,
        method: m2,
        indices: deduplicateOrdered([b2Vars]).map((v) => varToIdx.get(v))
      });
    }
    if (b3Vars.length > 0) {
      blocksConfig.push({
        blockNumber: 3,
        method: m3,
        indices: deduplicateOrdered([b3Vars]).map((v) => varToIdx.get(v))
      });
    }

    const reqVars = wName ? [yName, ...allPredNames, wName] : [yName, ...allPredNames];
    const mat = dataContext.getMatrix(reqVars, { missing: "listwise" });

    const y = mat.rows.map((r) => Number(r[0]));
    const allXcols = allPredNames.map((_, j) => mat.rows.map((r) => Number(r[j + 1])));
    const weights = wName ? mat.rows.map((r) => Number(r[reqVars.length - 1])) : null;

    const blocks = [];

    // ------------------------------------------------------------------------
    // BLOCK A: DESCRIPTIVES & PEARSON CORRELATION MATRIX (WLS-WEIGHTED WHEN WLS)
    // ------------------------------------------------------------------------
    if (opts.descriptives) {
      const descVarNames = [yName, ...allPredNames];
      const descCols = [y, ...allXcols];
      const desc = computeDescriptivesAndCorrelations(descVarNames, descCols, weights);

      const descNote = desc.isWLS
        ? `Note. Weighted Least Squares (WLS) descriptive statistics weighted by ${wName} (N = ${mat.nUsed}; SPSS convention).`
        : `Note. Listwise estimation sample (N = ${mat.nUsed}).`;

      blocks.push({
        id: "tbl_descriptives",
        type: "table",
        title: "Descriptive Statistics",
        columns: [
          { key: "variable", label: "Variable", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
          { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
          { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
          { key: "min", label: "Min", align: "right", format: "number", decimals: 3 },
          { key: "max", label: "Max", align: "right", format: "number", decimals: 3 }
        ],
        rows: desc.stats,
        footnotes: [descNote]
      });

      const corrCols = [
        { key: "variable", label: "Variable", align: "left", format: "text" },
        ...descVarNames.map((nm, idx) => ({
          key: `v_${idx}`,
          label: nm,
          align: "right",
          format: "number",
          decimals: 3
        }))
      ];
      const corrRows = descVarNames.map((nm, r) => {
        const row = { variable: nm };
        for (let c = 0; c < descVarNames.length; c++) {
          row[`v_${c}`] = desc.corrR[r][c];
        }
        return row;
      });

      blocks.push({
        id: "tbl_correlations_r",
        type: "table",
        title: "Pearson Correlations (r)",
        columns: corrCols,
        rows: corrRows,
        footnotes: [
          desc.isWLS
            ? `Note. WLS-weighted Pearson correlations (Weight: ${wName}; N = ${mat.nUsed}).`
            : `Note. Listwise N = ${mat.nUsed}.`
        ]
      });

      const pCols = [
        { key: "variable", label: "Variable", align: "left", format: "text" },
        ...descVarNames.map((nm, idx) => ({
          key: `v_${idx}`,
          label: nm,
          align: "right",
          format: "pvalue",
          decimals: 3
        }))
      ];
      const pRows = descVarNames.map((nm, r) => {
        const row = { variable: nm };
        for (let c = 0; c < descVarNames.length; c++) {
          row[`v_${c}`] = r === c ? null : desc.corrP[r][c];
        }
        return row;
      });

      blocks.push({
        id: "tbl_correlations_p",
        type: "table",
        title: "Pearson Correlations (Two-Tailed p)",
        columns: pCols,
        rows: pRows,
        footnotes: [`Note. Two-tailed significance levels (df = ${mat.nUsed - 2}).`]
      });
    }

    // ------------------------------------------------------------------------
    // EXECUTE MULTI-BLOCK HIERARCHICAL ENGINE
    // ------------------------------------------------------------------------
    const hierRes = runHierarchicalBlocks({
      y,
      allXcols,
      allXNames: allPredNames,
      yName,
      blocksConfig,
      pEnter,
      pRemove,
      weights,
      includeIntercept,
      seMethod,
      hacLag,
      ciLevel
    });

    const modelSteps = hierRes.steps;
    const isMultiModel = modelSteps.length > 1 ||
      blocksConfig.length > 1 ||
      blocksConfig.some((b) => b.method !== "enter");

    const finalStep = modelSteps.length > 0 ? modelSteps[modelSteps.length - 1] : null;
    const finalModel = finalStep ? finalStep.model : null;
    const hasFinalPredictors = !!(finalStep && finalStep.activeIndices.length > 0 && finalModel);

    // Emit any block-level notices
    if (hierRes.notices.length > 0) {
      hierRes.notices.forEach((msg, idx) => {
        blocks.push({
          id: `notice_block_${idx}`,
          type: "notice",
          level: "info",
          message: msg
        });
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK B: VARIABLES ENTERED / REMOVED
    // ------------------------------------------------------------------------
    if (isMultiModel && modelSteps.length > 0) {
      const blockSummary = blocksConfig
        .map((b) => `Block ${b.blockNumber}: ${methodDisplayName(b.method)}`)
        .join(" → ");

      blocks.push({
        id: "tbl_variables_entered",
        type: "table",
        title: "Variables Entered / Removed",
        columns: [
          { key: "model", label: "Model", align: "left", format: "text" },
          { key: "entered", label: "Variables Entered", align: "left", format: "text" },
          { key: "removed", label: "Variables Removed", align: "left", format: "text" },
          { key: "method", label: "Method", align: "left", format: "text" }
        ],
        rows: modelSteps.map((s) => ({
          model: String(s.stepNumber),
          entered: s.enteredNames.length > 0 ? s.enteredNames.join(", ") : "—",
          removed: s.removedNames.length > 0 ? s.removedNames.join(", ") : "—",
          method: s.methodLabel
        })),
        footnotes: [
          `Note. Dependent variable: ${yName}. Block sequence: ${blockSummary}.`
        ]
      });
    }

    if (hierRes.emptySelection) {
      blocks.push({
        id: "notice_empty_selection",
        type: "notice",
        level: "warning",
        message: `The hierarchical/selection procedure resulted in a final model with no active predictors under the specified criteria (PIN ≤ ${pEnter}, POUT ≥ ${pRemove}).`
      });
    }

    // Precompute autocorrelation on final model (for Durbin-Watson column in Model Summary)
    const autoRes = opts.autocorrelation && hasFinalPredictors
      ? computeAutocorrelationTests(finalModel, Number(opts.bgLags) || 2)
      : null;

    // ------------------------------------------------------------------------
    // BLOCK C: MODEL SUMMARY (WITH R² CHANGE & F-CHANGE FOR MULTI-MODEL)
    // ------------------------------------------------------------------------
    if (modelSteps.length > 0) {
      const summaryCols = [
        { key: "model", label: "Model", align: "left", format: "text" },
        { key: "r", label: "R", align: "right", format: "number", decimals: 3 },
        { key: "r2", label: "R²", align: "right", format: "number", decimals: 3 },
        { key: "adjR2", label: "Adjusted R²", align: "right", format: "number", decimals: 3 },
        { key: "see", label: "Std. Error of Estimate", align: "right", format: "number", decimals: 3 }
      ];

      if (isMultiModel) {
        summaryCols.push(
          { key: "r2Change", label: "ΔR²", align: "right", format: "number", decimals: 3 },
          { key: "fChange", label: "F Change", align: "right", format: "number", decimals: 3 },
          { key: "df1", label: "df1", align: "right", format: "integer" },
          { key: "df2", label: "df2", align: "right", format: "integer" },
          { key: "pFChange", label: "p (F Change)", align: "right", format: "pvalue", decimals: 3 }
        );
      }

      if (autoRes) {
        summaryCols.push({
          key: "dw",
          label: "Durbin-Watson",
          align: "right",
          format: "number",
          decimals: 3
        });
      }

      if (opts.infoCriteria) {
        summaryCols.push(
          { key: "logLik", label: "Log-Lik", align: "right", format: "number", decimals: 3 },
          { key: "aic", label: "AIC", align: "right", format: "number", decimals: 3 },
          { key: "aicc", label: "AICc", align: "right", format: "number", decimals: 3 },
          { key: "bic", label: "BIC", align: "right", format: "number", decimals: 3 }
        );
      }

      const summaryRows = modelSteps.map((s, idx) => {
        const m = s.model;
        const isFinal = idx === modelSteps.length - 1;
        const row = {
          model: isMultiModel ? String(s.stepNumber) : (m.isWLS ? "1 (WLS)" : "1 (OLS)"),
          r: m.summary.r,
          r2: m.summary.r2,
          adjR2: m.summary.adjR2,
          see: m.summary.see
        };
        if (isMultiModel) {
          row.r2Change = s.comparison.r2Change;
          row.fChange = s.comparison.fChange;
          row.df1 = s.comparison.df1;
          row.df2 = s.comparison.df2;
          row.pFChange = s.comparison.pFChange;
        }
        if (autoRes) {
          row.dw = isFinal ? autoRes.durbinWatson.stat : null;
        }
        if (opts.infoCriteria) {
          row.logLik = m.summary.logLik;
          row.aic = m.summary.aic;
          row.aicc = m.summary.aicc;
          row.bic = m.summary.bic;
        }
        return row;
      });

      const summaryNotes = [
        `Note. Dependent variable: ${yName}${includeIntercept ? " (with intercept)" : " (no intercept; uncentered R²)"}.`
      ];
      if (wName) summaryNotes.push(`Weighted Least Squares (WLS) — Weight variable: ${wName}.`);
      if (isMultiModel) {
        for (const s of modelSteps) {
          const predsTxt = s.activeIndices.length > 0
            ? s.activeIndices.map((i) => allPredNames[i]).join(", ")
            : "(Intercept only)";
          summaryNotes.push(`Model ${s.stepNumber} predictors: ${predsTxt}.`);
        }
      }
      if (opts.infoCriteria) {
        summaryNotes.push("Information criteria use Gaussian MLE log-likelihood (k = rank + 1, including error variance).");
      }

      blocks.push({
        id: "tbl_model_summary",
        type: "table",
        title: "Model Summary",
        columns: summaryCols,
        rows: summaryRows,
        footnotes: summaryNotes
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK D: ANOVA TABLE (STACKED PER MODEL)
    // ------------------------------------------------------------------------
    if (modelSteps.length > 0) {
      const anovaCols = [];
      if (isMultiModel) {
        anovaCols.push({ key: "model", label: "Model", align: "left", format: "text" });
      }
      anovaCols.push(
        { key: "source", label: "Source", align: "left", format: "text" },
        { key: "ss", label: "Sum of Squares", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
        { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      );

      const anovaRows = [];
      for (const s of modelSteps) {
        const m = s.model;
        const mLbl = String(s.stepNumber);
        anovaRows.push(
          {
            model: mLbl,
            source: "Regression",
            ss: m.summary.ssr,
            df: m.dfReg,
            ms: m.summary.msr,
            f: m.summary.fOLS,
            p: m.summary.pFOLS
          },
          {
            model: "",
            source: "Residual",
            ss: m.summary.sse,
            df: m.dfRes,
            ms: m.summary.mse,
            f: null,
            p: null
          },
          {
            model: "",
            source: "Total",
            ss: m.summary.sst,
            df: m.dfTot,
            ms: null,
            f: null,
            p: null
          }
        );
      }

      const anovaNotes = [`Note. Dependent variable: ${yName}.`];
      if (seMethod !== "OLS" && hasFinalPredictors) {
        const lagTxt = seMethod === "HAC" ? `, bandwidth L = ${finalModel.hacLagUsed}` : "";
        anovaNotes.push(
          `Final Model Robust Wald F-test (${seMethod}${lagTxt}): F(${finalModel.dfReg}, ${finalModel.dfRes}) = ${Number.isFinite(finalModel.summary.fWald) ? finalModel.summary.fWald.toFixed(3) : "—"}, p = ${formatPInline(finalModel.summary.pFWald)}.`
        );
      }

      blocks.push({
        id: "tbl_anova",
        type: "table",
        title: "ANOVA",
        columns: anovaCols,
        rows: anovaRows,
        footnotes: anovaNotes
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK E: COEFFICIENTS TABLE (WITH CI, PART/PARTIAL, TOLERANCE & VIF)
    // ------------------------------------------------------------------------
    if (modelSteps.length > 0) {
      const coefCols = [];
      if (isMultiModel) {
        coefCols.push({ key: "model", label: "Model", align: "left", format: "text" });
      }
      coefCols.push(
        { key: "term", label: "Model Term", align: "left", format: "text" },
        { key: "b", label: "Unstandardized B", align: "right", format: "number", decimals: 3 },
        { key: "se", label: seMethod === "OLS" ? "Std. Error" : `Robust SE (${seMethod})`, align: "right", format: "number", decimals: 3 },
        { key: "beta", label: "Standardized β", align: "right", format: "number", decimals: 3 },
        { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      );

      if (opts.ci) {
        coefCols.push(
          { key: "ciLower", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciUpper", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
        );
      }
      if (opts.partPartial) {
        coefCols.push(
          { key: "zeroOrder", label: "Zero-order r", align: "right", format: "number", decimals: 3 },
          { key: "partialCorr", label: "Partial r", align: "right", format: "number", decimals: 3 },
          { key: "partCorr", label: "Part r", align: "right", format: "number", decimals: 3 }
        );
      }
      if (opts.collinearityStats) {
        coefCols.push(
          { key: "tolerance", label: "Tolerance", align: "right", format: "number", decimals: 3 },
          { key: "vif", label: "VIF", align: "right", format: "number", decimals: 3 }
        );
      }

      const coefRows = [];
      for (const s of modelSteps) {
        const m = s.model;
        m.coefficients.forEach((c, idx) => {
          const row = {
            model: idx === 0 ? String(s.stepNumber) : "",
            term: c.aliased ? `${c.term} (Omitted)` : c.term,
            b: c.aliased ? null : c.b,
            se: c.aliased ? null : c.se,
            beta: c.isIntercept || c.aliased ? null : c.beta,
            t: c.aliased ? null : c.t,
            p: c.aliased ? null : c.p
          };
          if (opts.ci) {
            row.ciLower = c.aliased ? null : c.ciLower;
            row.ciUpper = c.aliased ? null : c.ciUpper;
          }
          if (opts.partPartial) {
            row.zeroOrder = c.isIntercept || c.aliased ? null : c.zeroOrder;
            row.partialCorr = c.isIntercept || c.aliased ? null : c.partialCorr;
            row.partCorr = c.isIntercept || c.aliased ? null : c.partCorr;
          }
          if (opts.collinearityStats) {
            row.tolerance = c.isIntercept || c.aliased ? null : c.tolerance;
            row.vif = c.isIntercept || c.aliased ? null : c.vif;
          }
          coefRows.push(row);
        });
      }

      const coefNotes = [
        `Note. Dependent variable: ${yName}${finalModel ? `; Final model residual df = ${finalModel.dfRes}` : ""}.`
      ];
      if (seMethod === "HAC" && finalModel) {
        coefNotes.push(`Newey-West HAC covariance estimator with Bartlett kernel (lag bandwidth L = ${finalModel.hacLagUsed}) and finite-sample n/(n−p) adjustment.`);
      } else if (seMethod !== "OLS") {
        coefNotes.push(`Heteroskedasticity-consistent covariance estimator: ${seMethod}.`);
      }
      if (opts.collinearityStats && hasFinalPredictors && Number.isFinite(finalModel.summary.meanVif)) {
        coefNotes.push(`Mean VIF (Final Model) = ${finalModel.summary.meanVif.toFixed(3)}.`);
      }

      blocks.push({
        id: "tbl_coefficients",
        type: "table",
        title: "Coefficients",
        columns: coefCols,
        rows: coefRows,
        footnotes: coefNotes
      });

      if (finalModel && finalModel.hasAliased) {
        const omittedTerms = finalModel.coefficients
          .filter((c) => c.aliased)
          .map((c) => c.term);
        blocks.push({
          id: "notice_aliased",
          type: "notice",
          level: "warning",
          message: `Perfect collinearity detected. Omitted term(s) from the final model: ${omittedTerms.join(", ")}.`
        });
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK F: EXCLUDED VARIABLES TABLE (PER MODEL, WITH MINIMUM TOLERANCE)
    // ------------------------------------------------------------------------
    const exclRows = [];
    for (const s of modelSteps) {
      if (s.excludedStats && s.excludedStats.length > 0) {
        s.excludedStats.forEach((st, idx) => {
          exclRows.push({
            model: idx === 0 ? String(s.stepNumber) : "",
            term: st.aliased ? `${st.term} (Collinear)` : st.term,
            betaIn: st.aliased ? null : st.betaIn,
            t: st.aliased ? null : st.t,
            p: st.aliased ? null : st.p,
            partialCorr: st.aliased ? null : st.partialCorr,
            tolerance: st.aliased ? 0 : st.tolerance,
            vif: st.aliased ? null : st.vif,
            minTolerance: st.aliased ? 0 : st.minTolerance
          });
        });
      }
    }
    if (modelSteps.length === 0 && hierRes.emptyExcludedStats.length > 0) {
      hierRes.emptyExcludedStats.forEach((st, idx) => {
        exclRows.push({
          model: idx === 0 ? "0" : "",
          term: st.aliased ? `${st.term} (Collinear)` : st.term,
          betaIn: st.aliased ? null : st.betaIn,
          t: st.aliased ? null : st.t,
          p: st.aliased ? null : st.p,
          partialCorr: st.aliased ? null : st.partialCorr,
          tolerance: st.aliased ? 0 : st.tolerance,
          vif: st.aliased ? null : st.vif,
          minTolerance: st.aliased ? 0 : st.minTolerance
        });
      });
    }

    if (exclRows.length > 0) {
      blocks.push({
        id: "tbl_excluded_variables",
        type: "table",
        title: "Excluded Variables",
        columns: [
          { key: "model", label: "Model", align: "left", format: "text" },
          { key: "term", label: "Variable", align: "left", format: "text" },
          { key: "betaIn", label: "Beta In", align: "right", format: "number", decimals: 3 },
          { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "partialCorr", label: "Partial r", align: "right", format: "number", decimals: 3 },
          { key: "tolerance", label: "Tolerance", align: "right", format: "number", decimals: 3 },
          { key: "vif", label: "VIF", align: "right", format: "number", decimals: 3 },
          { key: "minTolerance", label: "Min. Tolerance", align: "right", format: "number", decimals: 3 }
        ],
        rows: exclRows,
        footnotes: [
          "Note. Statistics computed for each excluded variable if entered individually into the corresponding model (exact SPSS convention)."
        ]
      });
    }

    if (!hasFinalPredictors) {
      return {
        title: "Multiple Linear Regression",
        subtitle: `${wName ? "WLS" : "OLS"} (${seMethod}) | ${yName}`,
        meta: { nUsed: mat.nUsed, nExcluded: mat.nExcluded },
        blocks
      };
    }

    const finalNotePrefix = isMultiModel ? `Final Model (Model ${modelSteps.length}). ` : "";

    // ------------------------------------------------------------------------
    // BLOCK G: COEFFICIENT CORRELATIONS (PER MODEL) & COVARIANCE MATRIX
    // ------------------------------------------------------------------------
    if (opts.covMatrix) {
      // 1. SPSS-style Coefficient Correlations across all models (predictors only)
      const predUnion = [];
      const predSeen = new Set();
      const stepPredInfo = [];

      for (const s of modelSteps) {
        const m = s.model;
        const activePreds = [];
        for (let pos = 0; pos < m.activeCols.length; pos++) {
          const origCol = m.activeCols[pos];
          if (m.includeIntercept && origCol === 0) continue;
          const nm = m.termNames[origCol];
          activePreds.push({ pos, name: nm });
          if (!predSeen.has(nm)) {
            predSeen.add(nm);
            predUnion.push(nm);
          }
        }
        if (activePreds.length > 0) {
          stepPredInfo.push({ step: s, activePreds });
        }
      }

      if (predUnion.length > 0) {
        const ccCols = [];
        if (isMultiModel) {
          ccCols.push({ key: "model", label: "Model", align: "left", format: "text" });
        }
        ccCols.push(
          { key: "term", label: "Predictor", align: "left", format: "text" },
          ...predUnion.map((nm, idx) => ({
            key: `p_${idx}`,
            label: nm,
            align: "right",
            format: "number",
            decimals: 3
          }))
        );

        const ccRows = [];
        for (const info of stepPredInfo) {
          const m = info.step.model;
          const posMap = new Map(info.activePreds.map((ap) => [ap.name, ap.pos]));
          info.activePreds.forEach((apRow, rIdx) => {
            const row = {
              model: rIdx === 0 ? String(info.step.stepNumber) : "",
              term: apRow.name
            };
            const seA = Math.sqrt(Math.max(0, m.covMatrix[apRow.pos][apRow.pos]));
            predUnion.forEach((colName, cIdx) => {
              const posB = posMap.get(colName);
              if (posB === undefined) {
                row[`p_${cIdx}`] = null;
              } else {
                const seB = Math.sqrt(Math.max(0, m.covMatrix[posB][posB]));
                row[`p_${cIdx}`] = seA > 0 && seB > 0
                  ? m.covMatrix[apRow.pos][posB] / (seA * seB)
                  : NaN;
              }
            });
            ccRows.push(row);
          });
        }

        blocks.push({
          id: "tbl_coef_correlations",
          type: "table",
          title: `Coefficient Correlations (${seMethod})`,
          columns: ccCols,
          rows: ccRows,
          footnotes: [
            `Note. Dependent variable: ${yName}. Correlations among predictor parameter estimates (SPSS BCOV convention).`
          ]
        });
      }

      // 2. Full Coefficient Covariance Matrix (including Intercept) for Final Model
      const activeNames = finalModel.activeTermNames;
      const covCols = [
        { key: "term", label: "Term", align: "left", format: "text" },
        ...activeNames.map((nm, idx) => ({
          key: `c_${idx}`,
          label: nm,
          align: "right",
          format: "number",
          decimals: 4
        }))
      ];
      const covRows = activeNames.map((nm, r) => {
        const row = { term: nm };
        for (let c = 0; c < activeNames.length; c++) {
          row[`c_${c}`] = finalModel.covMatrix[r][c];
        }
        return row;
      });
      blocks.push({
        id: "tbl_cov_matrix",
        type: "table",
        title: `Coefficient Covariance Matrix (${seMethod})`,
        columns: covCols,
        rows: covRows,
        footnotes: [
          `Note. ${finalNotePrefix}Diagonal entries represent squared standard errors (${seMethod}).`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK H: COLLINEARITY DIAGNOSTICS — BELSLEY-KUH-WELSCH (PER MODEL, SPSS)
    // ------------------------------------------------------------------------
    if (opts.collinearityDiag) {
      const cdResults = [];
      const unionTerms = [];
      const termSeen = new Set();

      for (const s of modelSteps) {
        const cd = computeCollinearityDiagnostics(s.model);
        if (cd.valid) {
          cdResults.push({ stepNumber: s.stepNumber, cd });
          for (const nm of cd.termNames) {
            if (!termSeen.has(nm)) {
              termSeen.add(nm);
              unionTerms.push(nm);
            }
          }
        }
      }

      if (cdResults.length > 0) {
        const cdCols = [];
        if (isMultiModel) {
          cdCols.push({ key: "model", label: "Model", align: "left", format: "text" });
        }
        cdCols.push(
          { key: "dimension", label: "Dimension", align: "right", format: "integer" },
          { key: "eigenvalue", label: "Eigenvalue", align: "right", format: "number", decimals: 3 },
          { key: "conditionIndex", label: "Condition Index", align: "right", format: "number", decimals: 3 },
          ...unionTerms.map((nm, idx) => ({
            key: `vp_${idx}`,
            label: `VP: ${nm}`,
            align: "right",
            format: "number",
            decimals: 2
          }))
        );

        const cdRows = [];
        for (const item of cdResults) {
          item.cd.dimensions.forEach((d, dIdx) => {
            const row = {
              model: dIdx === 0 ? String(item.stepNumber) : "",
              dimension: d.dimension,
              eigenvalue: d.eigenvalue,
              conditionIndex: d.conditionIndex
            };
            unionTerms.forEach((nm, idx) => {
              row[`vp_${idx}`] = Object.prototype.hasOwnProperty.call(d.proportions, nm)
                ? d.proportions[nm]
                : null;
            });
            cdRows.push(row);
          });
        }

        const lastCD = cdResults[cdResults.length - 1].cd;
        blocks.push({
          id: "tbl_collinearity_diag",
          type: "table",
          title: "Collinearity Diagnostics (Belsley-Kuh-Welsch)",
          columns: cdCols,
          rows: cdRows,
          footnotes: [
            `Note. VP = Variance Proportions computed from unit-length column-scaled X'X (exact SPSS convention). Final Model Max Condition Index = ${lastCD.maxConditionIndex.toFixed(3)}.`
          ]
        });
      } else {
        blocks.push({
          id: "notice_collinearity_diag",
          type: "notice",
          level: "info",
          message: "Collinearity Diagnostics skipped: requires at least 2 active model terms."
        });
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK I: ASSUMPTION CHECKS (RESET, LACK OF FIT, NORMALITY, HETERO, AUTO)
    // ------------------------------------------------------------------------
    if (opts.ramseyReset) {
      const resetRes = computeRamseyReset(finalModel, Number(opts.resetPowers) || 2);
      if (resetRes.valid) {
        blocks.push({
          id: "tbl_ramsey_reset",
          type: "table",
          title: "Linearity Specification Test (Ramsey RESET)",
          columns: [
            { key: "test", label: "Test Statistic", align: "left", format: "text" },
            { key: "stat", label: "Value", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "text" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: [
            {
              test: `F-statistic (ŷ²..ŷ^${resetRes.powersUsed + 1})`,
              stat: resetRes.fStat,
              df: `${resetRes.df1}, ${resetRes.df2}`,
              p: resetRes.pF
            },
            {
              test: "Likelihood Ratio (χ²)",
              stat: resetRes.lrStat,
              df: String(resetRes.df1),
              p: resetRes.pLR
            }
          ],
          footnotes: [`Note. ${finalNotePrefix}Null hypothesis: linear functional form is correctly specified.`]
        });
      } else {
        blocks.push({
          id: "notice_ramsey_reset",
          type: "notice",
          level: "warning",
          message: `Ramsey RESET Test skipped: ${resetRes.reason}`
        });
      }
    }

    if (opts.lackOfFit) {
      const lofRes = computeLackOfFitTest(finalModel);
      if (lofRes.valid) {
        blocks.push({
          id: "tbl_lack_of_fit",
          type: "table",
          title: "Lack of Fit Test (Pure Error Decomposition)",
          columns: [
            { key: "source", label: "Source", align: "left", format: "text" },
            { key: "ss", label: "Sum of Squares", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
            { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: [
            {
              source: "Lack of Fit",
              ss: lofRes.ssLof,
              df: lofRes.dfLof,
              ms: lofRes.msLof,
              f: lofRes.fStat,
              p: lofRes.p
            },
            {
              source: "Pure Error",
              ss: lofRes.ssPe,
              df: lofRes.dfPe,
              ms: lofRes.msPe,
              f: null,
              p: null
            },
            {
              source: "Total Residual",
              ss: lofRes.sse,
              df: lofRes.dfRes,
              ms: finalModel.summary.mse,
              f: null,
              p: null
            }
          ],
          footnotes: [
            `Note. ${finalNotePrefix}Based on ${lofRes.distinctGroups} distinct predictor combinations (${lofRes.replicatedGroups} replicated).`
          ]
        });
      } else {
        blocks.push({
          id: "notice_lack_of_fit",
          type: "notice",
          level: "info",
          message: `Lack of Fit Test skipped: ${lofRes.reason}`
        });
      }
    }

    if (opts.normality) {
      const normRes = computeNormalityDiagnostics(finalModel);
      const normRows = [];
      if (normRes.shapiroWilk.valid) {
        normRows.push({
          test: "Shapiro-Wilk (W)",
          stat: normRes.shapiroWilk.stat,
          df: normRes.shapiroWilk.df,
          p: normRes.shapiroWilk.p
        });
      }
      if (normRes.ksLilliefors.valid) {
        normRows.push({
          test: "Kolmogorov-Smirnov (Lilliefors D)",
          stat: normRes.ksLilliefors.stat,
          df: normRes.ksLilliefors.df,
          p: normRes.ksLilliefors.p
        });
      }
      if (normRes.jarqueBera.valid) {
        normRows.push({
          test: "Jarque-Bera (χ²)",
          stat: normRes.jarqueBera.stat,
          df: normRes.jarqueBera.df,
          p: normRes.jarqueBera.p
        });
      }

      const normNotes = [`Note. ${finalNotePrefix}Tests applied to model residuals; null hypothesis: normally distributed residuals.`];
      if (normRes.jarqueBera.valid) {
        normNotes.push(
          `Residual skewness = ${normRes.jarqueBera.skewness.toFixed(3)}, kurtosis = ${normRes.jarqueBera.kurtosis.toFixed(3)} (excess = ${normRes.jarqueBera.excessKurtosis.toFixed(3)}).`
        );
      }

      blocks.push({
        id: "tbl_normality",
        type: "table",
        title: "Normality of Residuals",
        columns: [
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: normRows,
        footnotes: normNotes
      });
    }

    if (opts.heteroskedasticity) {
      const crossOpt = opts.whiteCrossTerms === "include"
        ? true
        : (opts.whiteCrossTerms === "exclude" ? false : "auto");
      const hetRes = computeHeteroskedasticityTests(finalModel, { includeCrossTerms: crossOpt });

      const hetRows = [
        {
          test: "Breusch-Pagan (Koenker)",
          lm: hetRes.breuschPagan.lm,
          dfLM: hetRes.breuschPagan.df1,
          pLM: hetRes.breuschPagan.pLM,
          fStat: hetRes.breuschPagan.fStat,
          pF: hetRes.breuschPagan.pF
        }
      ];
      if (hetRes.modifiedBreuschPagan) {
        hetRows.push({
          test: "Modified Breusch-Pagan (SPSS, ŷ)",
          lm: hetRes.modifiedBreuschPagan.lm,
          dfLM: hetRes.modifiedBreuschPagan.df1,
          pLM: hetRes.modifiedBreuschPagan.pLM,
          fStat: hetRes.modifiedBreuschPagan.fStat,
          pF: hetRes.modifiedBreuschPagan.pF
        });
      }
      hetRows.push(
        {
          test: hetRes.white.crossTermsIncluded
            ? "White Test (with cross-terms)"
            : "White Test (no cross-terms)",
          lm: hetRes.white.lm,
          dfLM: hetRes.white.df1,
          pLM: hetRes.white.pLM,
          fStat: hetRes.white.fStat,
          pF: hetRes.white.pF
        },
        {
          test: "Glejser Test (|e|)",
          lm: hetRes.glejser.lm,
          dfLM: hetRes.glejser.df1,
          pLM: hetRes.glejser.pLM,
          fStat: hetRes.glejser.fStat,
          pF: hetRes.glejser.pF
        }
      );

      blocks.push({
        id: "tbl_heteroskedasticity",
        type: "table",
        title: "Heteroskedasticity Tests",
        columns: [
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "lm", label: "LM (n·R²)", align: "right", format: "number", decimals: 3 },
          { key: "dfLM", label: "df", align: "right", format: "integer" },
          { key: "pLM", label: "p (χ²)", align: "right", format: "pvalue", decimals: 3 },
          { key: "fStat", label: "F-statistic", align: "right", format: "number", decimals: 3 },
          { key: "pF", label: "p (F)", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: hetRows,
        footnotes: [
          `Note. ${finalNotePrefix}Null hypothesis: homoskedastic residual variance. Auxiliary regressions solved via rank-revealing QR.`
        ]
      });

      if (Array.isArray(hetRes.glejser.coefficients) && hetRes.glejser.coefficients.length > 0) {
        blocks.push({
          id: "tbl_glejser_coef",
          type: "table",
          title: "Glejser Test Coefficients (Dependent: |Residual|)",
          columns: [
            { key: "term", label: "Model Term", align: "left", format: "text" },
            { key: "b", label: "Unstandardized B", align: "right", format: "number", decimals: 3 },
            { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 3 },
            { key: "beta", label: "Standardized β", align: "right", format: "number", decimals: 3 },
            { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: hetRes.glejser.coefficients.map((c) => ({
            term: c.aliased ? `${c.term} (Omitted)` : c.term,
            b: c.aliased ? null : c.b,
            se: c.aliased ? null : c.se,
            beta: c.isIntercept || c.aliased ? null : c.beta,
            t: c.aliased ? null : c.t,
            p: c.aliased ? null : c.p
          })),
          footnotes: [
            `Note. ${finalNotePrefix}Auxiliary OLS regression of absolute residuals |e| on active predictors (df = ${hetRes.glejser.dfRes}).`
          ]
        });
      }
    }

    if (autoRes) {
      const autoRows = [
        {
          test: "Durbin-Watson (d)",
          stat: autoRes.durbinWatson.stat,
          aux: autoRes.durbinWatson.r1,
          df: "—",
          p: autoRes.durbinWatson.pTwoTailed
        }
      ];
      if (autoRes.breuschGodfrey.valid) {
        autoRows.push(
          {
            test: `Breusch-Godfrey LM (lags = ${autoRes.breuschGodfrey.lags})`,
            stat: autoRes.breuschGodfrey.lm,
            aux: null,
            df: String(autoRes.breuschGodfrey.dfLM),
            p: autoRes.breuschGodfrey.pLM
          },
          {
            test: `Breusch-Godfrey F (lags = ${autoRes.breuschGodfrey.lags})`,
            stat: autoRes.breuschGodfrey.fStat,
            aux: null,
            df: `${autoRes.breuschGodfrey.df1}, ${autoRes.breuschGodfrey.df2}`,
            p: autoRes.breuschGodfrey.pF
          }
        );
      }

      blocks.push({
        id: "tbl_autocorrelation",
        type: "table",
        title: "Autocorrelation Tests",
        columns: [
          { key: "test", label: "Test", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
          { key: "aux", label: "Lag-1 r₁", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "text" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: autoRows,
        footnotes: [
          `Note. ${finalNotePrefix}Durbin-Watson two-tailed p-value computed via Durbin-Watson (1971) exact-moment Beta approximation. Breusch-Godfrey uses zero-filled pre-sample residuals (EViews convention).`
        ]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK J: PARAMETER STABILITY TESTS — CUSUM & CUSUM OF SQUARES
    // ------------------------------------------------------------------------
    if (opts.cusum || opts.cusumSq) {
      const cusumRes = computeCusumTests(finalModel, mat.usedIndices);
      if (cusumRes.valid) {
        const stabRows = [];
        if (opts.cusum) {
          stabRows.push({
            test: "CUSUM (Max |W|)",
            stat: cusumRes.cusum.maxAbsStat,
            crit: `a = ${cusumRes.cusum.critA05.toFixed(3)} (norm max = ${cusumRes.cusum.normalizedMaxA.toFixed(3)})`,
            p: cusumRes.cusum.pValue,
            breaches: cusumRes.cusum.breachCount
          });
        }
        if (opts.cusumSq) {
          stabRows.push({
            test: "CUSUM of Squares (Max |S − E[S]|)",
            stat: cusumRes.cusumSq.maxDeviation,
            crit: `±${cusumRes.cusumSq.critC05.toFixed(3)}`,
            p: cusumRes.cusumSq.pValue,
            breaches: cusumRes.cusumSq.breachCount
          });
        }

        blocks.push({
          id: "tbl_cusum_stability",
          type: "table",
          title: "Parameter Stability Tests (Recursive Residuals)",
          columns: [
            { key: "test", label: "Test", align: "left", format: "text" },
            { key: "stat", label: "Max Statistic", align: "right", format: "number", decimals: 3 },
            { key: "crit", label: "5% Critical Bound", align: "right", format: "text" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "breaches", label: "5% Boundary Breaches", align: "right", format: "integer" }
          ],
          rows: stabRows,
          footnotes: [
            `Note. ${finalNotePrefix}Brown-Durbin-Evans (1975) recursive estimation initialized on first r₀ = ${cusumRes.initialSampleSize} observations (m = ${cusumRes.numRecursive} recursive residuals). CUSUMSQ 5% critical value and p-value computed via Pyke (1959) / Durbin (1969) exact distribution.`
          ]
        });

        if (opts.cusum) {
          blocks.push({
            id: "chart_cusum",
            type: "chart",
            title: "CUSUM Parameter Stability Plot",
            renderType: "svg",
            svg: buildCusumSVG(cusumRes),
            footnotes: ["Note. Dashed red lines represent 5% significance boundaries (a = 0.948)."]
          });
        }
        if (opts.cusumSq) {
          blocks.push({
            id: "chart_cusum_sq",
            type: "chart",
            title: "CUSUM of Squares Variance Stability Plot",
            renderType: "svg",
            svg: buildCusumSqSVG(cusumRes),
            footnotes: [`Note. Dashed red lines represent exact 5% significance boundaries (±${cusumRes.cusumSq.critC05.toFixed(3)} around E[S]).`]
          });
        }
      } else {
        blocks.push({
          id: "notice_cusum",
          type: "notice",
          level: "warning",
          message: `CUSUM / CUSUM of Squares skipped: ${cusumRes.reason}`
        });
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK K: RESIDUALS STATISTICS & CASEWISE DIAGNOSTICS (EXACT SPSS PARITY)
    // ------------------------------------------------------------------------
    const outlierCutoff = Number.isFinite(Number(opts.outlierThreshold))
      ? Number(opts.outlierThreshold)
      : 3.0;

    if (opts.residualsStats || opts.casewise) {
      const resDiag = computeResidualsSummaryAndCasewise(finalModel, {
        usedIndices: mat.usedIndices,
        outlierThreshold: outlierCutoff
      });

      if (opts.residualsStats) {
        const resStatNotes = [`Note. ${finalNotePrefix}Dependent variable: ${yName}.`];
        if (finalModel.isWLS) {
          resStatNotes.push("Under WLS, ZPRED and ZRESID are omitted (N = 0) in accordance with SPSS convention.");
        }
        blocks.push({
          id: "tbl_residuals_stats",
          type: "table",
          title: "Residuals Statistics",
          columns: [
            { key: "metric", label: "Metric", align: "left", format: "text" },
            { key: "min", label: "Minimum", align: "right", format: "number", decimals: 3 },
            { key: "max", label: "Maximum", align: "right", format: "number", decimals: 3 },
            { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
            { key: "sd", label: "Std. Deviation", align: "right", format: "number", decimals: 3 },
            { key: "n", label: "N", align: "right", format: "integer" }
          ],
          rows: resDiag.summaryRows,
          footnotes: resStatNotes
        });
      }

      if (opts.casewise) {
        const cw = resDiag.casewise;
        const mahalCutTxt = Number.isFinite(cw.mahalanobisCutoff)
          ? cw.mahalanobisCutoff.toFixed(3)
          : "—";
        const flagMetric = finalModel.isWLS ? "SRESID" : "Std. Residual";

        if (cw.flaggedCases.length > 0) {
          blocks.push({
            id: "tbl_casewise",
            type: "table",
            title: `Casewise Diagnostics (|${flagMetric}| > ${cw.threshold.toFixed(1)})`,
            columns: [
              { key: "caseNumber", label: "Case #", align: "right", format: "integer" },
              { key: "observed", label: yName, align: "right", format: "number", decimals: 3 },
              { key: "predicted", label: "Predicted", align: "right", format: "number", decimals: 3 },
              { key: "residual", label: "Residual", align: "right", format: "number", decimals: 3 },
              { key: "zResid", label: finalModel.isWLS ? "SRESID" : "ZRESID", align: "right", format: "number", decimals: 3 },
              { key: "sdResid", label: "SDRESID", align: "right", format: "number", decimals: 3 },
              { key: "mahalanobis", label: "Mahalanobis", align: "right", format: "number", decimals: 3 },
              { key: "leverage", label: "Centered Lev.", align: "right", format: "number", decimals: 3 },
              { key: "cooksD", label: "Cook's D", align: "right", format: "number", decimals: 3 },
              { key: "dffits", label: "DFFITS", align: "right", format: "number", decimals: 3 }
            ],
            rows: cw.flaggedCases,
            footnotes: [
              `Note. ${finalNotePrefix}Flagged outliers: ${cw.outlierCount}. High-leverage cases (h > 2p/n = ${cw.leverageCutoff.toFixed(3)}): ${cw.highLeverageCount}; High Mahalanobis (D² > χ²₀.₉₉₉ = ${mahalCutTxt}): ${cw.highMahalanobisCount}; Influential cases (Cook's D > 4/n = ${cw.cooksCutoff.toFixed(3)}): ${cw.highCooksCount}.`
            ]
          });
        } else {
          blocks.push({
            id: "notice_casewise",
            type: "notice",
            level: "info",
            message: `Casewise Diagnostics: No observations exceeded |${flagMetric}| > ${cw.threshold.toFixed(1)} (Max Cook's D = ${cw.maxCooksD.toFixed(3)}, D > 4/n: ${cw.highCooksCount}; Max Centered Leverage = ${cw.maxLeverage.toFixed(3)}, h > 2p/n: ${cw.highLeverageCount}; Max Mahalanobis = ${cw.maxMahalanobis.toFixed(3)}, D² > ${mahalCutTxt}: ${cw.highMahalanobisCount}).`
          });
        }
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK L: DIAGNOSTIC & COEFFICIENT SVG PLOTS (OPTIONAL)
    // ------------------------------------------------------------------------
    if (opts.plotObsPred) {
      const isSingleFinal = finalModel.xNames.length === 1;
      blocks.push({
        id: "chart_obs_pred",
        type: "chart",
        title: isSingleFinal
          ? `Regression Fit Plot (${yName} vs. ${finalModel.xNames[0]})`
          : `Observed vs. Predicted Values (${yName})`,
        renderType: "svg",
        svg: buildScatterFitSVG(finalModel, { showPI: true }),
        footnotes: [
          isSingleFinal
            ? `Note. ${finalNotePrefix}Inner band shows ${ciLevel}% CI (mean); outer dashed lines show ${ciLevel}% PI.`
            : `Note. ${finalNotePrefix}Dashed red diagonal denotes perfect prediction (Observed = Predicted).`
        ]
      });
    }

    if (opts.plotCoefBeta) {
      const svgBeta = buildCoefficientPlotSVG(finalModel, { standardized: true });
      if (svgBeta) {
        blocks.push({
          id: "chart_coef_beta",
          type: "chart",
          title: "Coefficient Plot (Standardized β)",
          renderType: "svg",
          svg: svgBeta,
          footnotes: [`Note. ${finalNotePrefix}Horizontal whiskers indicate ${ciLevel}% confidence intervals (${seMethod}).`]
        });
      }
    }

    if (opts.plotCoefB) {
      const svgB = buildCoefficientPlotSVG(finalModel, { standardized: false, includeIntercept: false });
      if (svgB) {
        blocks.push({
          id: "chart_coef_b",
          type: "chart",
          title: "Coefficient Plot (Unstandardized B)",
          renderType: "svg",
          svg: svgB,
          footnotes: [`Note. ${finalNotePrefix}Intercept omitted for visual scale; whiskers indicate ${ciLevel}% confidence intervals (${seMethod}).`]
        });
      }
    }

    if (opts.plotZpredSresid) {
      blocks.push({
        id: "chart_zpred_sresid",
        type: "chart",
        title: "Residuals vs. Predicted Plot (ZPRED vs. SRESID)",
        renderType: "svg",
        svg: buildZpredSresidSVG(finalModel),
        footnotes: [`Note. ${finalNotePrefix}Dashed reference lines shown at 0 and ±2 Studentized Residuals.`]
      });
    }

    if (opts.plotQQ) {
      blocks.push({
        id: "chart_qq_plot",
        type: "chart",
        title: "Normal Q-Q Plot of Standardized Residuals",
        renderType: "svg",
        svg: buildQQPlotSVG(finalModel),
        footnotes: [`Note. ${finalNotePrefix}Theoretical normal quantiles computed using Blom's plotting position.`]
      });
    }

    if (opts.plotHistogram) {
      blocks.push({
        id: "chart_resid_histogram",
        type: "chart",
        title: "Histogram of Standardized Residuals",
        renderType: "svg",
        svg: buildResidualHistogramSVG(finalModel),
        footnotes: [`Note. ${finalNotePrefix}Red curve overlays the standard normal density scaled to bin frequency.`]
      });
    }

    if (opts.plotOutlier) {
      blocks.push({
        id: "chart_outlier_index",
        type: "chart",
        title: "Outlier Detection Index Plot",
        renderType: "svg",
        svg: buildOutlierIndexSVG(finalModel, {
          usedIndices: mat.usedIndices,
          threshold: outlierCutoff
        }),
        footnotes: [`Note. ${finalNotePrefix}Observations exceeding ±${outlierCutoff.toFixed(1)} SD are labeled by row number.`]
      });
    }

    if (opts.plotCooks) {
      blocks.push({
        id: "chart_cooks_d",
        type: "chart",
        title: "Cook's Distance Influence Plot",
        renderType: "svg",
        svg: buildCooksDistanceSVG(finalModel, { usedIndices: mat.usedIndices }),
        footnotes: [`Note. ${finalNotePrefix}Dashed horizontal reference line denotes 4/n = ${(4 / finalModel.n).toFixed(3)}.`]
      });
    }

    const blockTag = blocksConfig.length > 1
      ? `${blocksConfig.length} Blocks`
      : methodDisplayName(blocksConfig[0]?.method || "enter");
    const predSummary = finalModel.xNames.length <= 4
      ? finalModel.xNames.join(" + ")
      : `${finalModel.xNames.slice(0, 3).join(" + ")} + … (${finalModel.xNames.length} predictors)`;

    return {
      title: "Multiple Linear Regression",
      subtitle: `${finalModel.isWLS ? "WLS" : "OLS"} (${seMethod}, ${blockTag}) | ${yName} ~ ${predSummary}${includeIntercept ? "" : " (No Intercept)"}`,
      meta: {
        nUsed: mat.nUsed,
        nExcluded: mat.nExcluded
      },
      blocks
    };
  }
};
