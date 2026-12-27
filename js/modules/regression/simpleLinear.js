/**
 * simpleLinear.js — Simple Linear Regression with Classical Assumptions,
 * Parameter Stability (CUSUM / CUSUMSQ), and Static/Dynamic Forecasting.
 * Compliant with SAT SPEC.md v1.4 (100% English UI, APA Tables, Zero Narrative).
 */

import {
  fitLinearModel,
  computeDescriptivesAndCorrelations,
  computeForecast
} from "./linearCore.js";

import {
  computeRamseyReset,
  computeNormalityDiagnostics,
  computeHeteroskedasticityTests,
  computeAutocorrelationTests,
  computeCusumTests,
  computeResidualsSummaryAndCasewise
} from "./linearDiagnostics.js";

import {
  buildScatterFitSVG,
  buildZpredSresidSVG,
  buildQQPlotSVG,
  buildResidualHistogramSVG,
  buildOutlierIndexSVG,
  buildCooksDistanceSVG,
  buildCusumSVG,
  buildCusumSqSVG,
  buildForecastSVG
} from "./linearPlots.js";

/* ============================================================================
 * INTERNAL HELPERS
 * ========================================================================== */

function getSingleSlotVar(slots, slotId) {
  if (!slots) return null;
  const val = slots[slotId];
  if (Array.isArray(val)) return val.length > 0 ? val[0] : null;
  return typeof val === "string" && val.trim() !== "" ? val : null;
}

function isValidNumber(v) {
  return typeof v === "number" && Number.isFinite(v);
}

/**
 * Extracts trailing future X rows from DataStore where Y is missing/null
 * but X is valid (EViews-style out-of-sample exogenous predictor detection).
 */
function extractTrailingFutureX(dataContext, yName, xName, usedIndices) {
  if (!usedIndices || usedIndices.length === 0) return [];
  const yCol = dataContext.getColumn(yName);
  const xCol = dataContext.getColumn(xName);
  if (!Array.isArray(yCol) || !Array.isArray(xCol)) return [];

  const lastUsed = usedIndices[usedIndices.length - 1];
  const totalRows = Math.min(yCol.length, xCol.length);
  const futureRows = [];

  for (let r = lastUsed + 1; r < totalRows; r++) {
    const yVal = yCol[r];
    const xVal = xCol[r];
    const yMissing = yVal === null || yVal === undefined || !Number.isFinite(Number(yVal));
    const xValid = xVal !== null && xVal !== undefined && Number.isFinite(Number(xVal));
    if (yMissing && xValid) {
      futureRows.push([Number(xVal)]);
    } else if (!yMissing) {
      break;
    }
  }
  return futureRows;
}

function formatPInline(p) {
  if (!Number.isFinite(p)) return "—";
  return p < 0.001 ? "< .001" : p.toFixed(3);
}

/* ============================================================================
 * MODULE DEFINITION (SAT SPEC v1.4)
 * ========================================================================== */

export default {
  meta: {
    id: "simple-linear-regression",
    name: "Simple Linear Regression",
    category: "regression",
    engine: "js-sync",
    requiresData: true,
    version: "1.0.0",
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
      id: "independent",
      label: "Independent Variable (X)",
      multiple: false,
      required: true,
      minItems: 1,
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
      group: "Model",
      collapsed: false,
      items: [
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
          id: "infoCriteria",
          type: "checkbox",
          label: "Information criteria (AIC, BIC, Log-Lik)",
          default: false
        },
        {
          id: "descriptives",
          type: "checkbox",
          label: "Descriptives & Pearson correlation",
          default: false
        },
        {
          id: "covMatrix",
          type: "checkbox",
          label: "Coefficient covariance matrix",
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
          id: "normality",
          type: "checkbox",
          label: "Normality of residuals (SW, KS-Lilliefors, JB)",
          default: false
        },
        {
          id: "heteroskedasticity",
          type: "checkbox",
          label: "Heteroskedasticity (BP, White, Glejser)",
          default: false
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
      group: "Forecasting (EViews-Style)",
      collapsed: true,
      items: [
        {
          id: "enableForecast",
          type: "checkbox",
          label: "Enable out-of-sample forecasting",
          default: false
        },
        {
          id: "forecastMode",
          type: "select",
          label: "Forecast method",
          default: "static",
          choices: [
            { value: "static", label: "Static (1-step / Structural)" },
            { value: "dynamic", label: "Dynamic (Multi-step Recursive)" }
          ],
          dependsOn: "enableForecast"
        },
        {
          id: "forecastHorizon",
          type: "number",
          label: "Forecast horizon (1–24 periods)",
          default: 5,
          min: 1,
          max: 24,
          step: 1,
          dependsOn: "enableForecast"
        },
        {
          id: "forecastXRule",
          type: "select",
          label: "Future X projection rule",
          default: "auto",
          choices: [
            { value: "auto", label: "Auto (Dataset X, else Trend/AR(1))" },
            { value: "trend", label: "Linear Time Trend" },
            { value: "ar1", label: "AR(1) Recursive" },
            { value: "last", label: "Last Observed Value (LOCF)" },
            { value: "mean", label: "Sample Mean" }
          ],
          dependsOn: "enableForecast"
        },
        {
          id: "forecastPlot",
          type: "checkbox",
          label: "Include forecast plot",
          default: true,
          dependsOn: "enableForecast"
        }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        {
          id: "plotScatter",
          type: "checkbox",
          label: "Scatter plot with fitted line & CI band",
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
    const xName = getSingleSlotVar(slots, "independent");
    const wName = getSingleSlotVar(slots, "weights");

    if (!yName) errors.push("Please assign a Dependent Variable (Y).");
    if (!xName) errors.push("Please assign an Independent Variable (X).");
    if (yName && xName && yName === xName) {
      errors.push("Dependent Variable (Y) and Independent Variable (X) must be different.");
    }
    if (wName && (wName === yName || wName === xName)) {
      errors.push("WLS Weight variable must be different from Y and X.");
    }

    if (errors.length > 0) {
      return { valid: false, errors, warnings };
    }

    const reqVars = wName ? [yName, xName, wName] : [yName, xName];
    const mat = dataContext.getMatrix(reqVars, { missing: "listwise" });
    const includeIntercept = opts.includeIntercept !== false;
    const minObs = includeIntercept ? 4 : 3;

    if (mat.nUsed < minObs) {
      errors.push(
        `At least ${minObs} complete observations are required (found ${mat.nUsed}).`
      );
      return { valid: false, errors, warnings };
    }

    // Check predictor variance & WLS positivity
    const yVals = mat.rows.map((r) => Number(r[0]));
    const xVals = mat.rows.map((r) => Number(r[1]));

    let xMin = Infinity, xMax = -Infinity, xAbsMax = 0;
    let yMin = Infinity, yMax = -Infinity;
    for (let i = 0; i < mat.nUsed; i++) {
      if (!isValidNumber(yVals[i]) || !isValidNumber(xVals[i])) {
        errors.push("Selected variables contain non-numeric values.");
        return { valid: false, errors, warnings };
      }
      if (xVals[i] < xMin) xMin = xVals[i];
      if (xVals[i] > xMax) xMax = xVals[i];
      if (Math.abs(xVals[i]) > xAbsMax) xAbsMax = Math.abs(xVals[i]);
      if (yVals[i] < yMin) yMin = yVals[i];
      if (yVals[i] > yMax) yMax = yVals[i];
    }

    if (includeIntercept && xMax - xMin < 1e-12) {
      errors.push(`Independent Variable (${xName}) has zero variance.`);
    } else if (!includeIntercept && xAbsMax < 1e-12) {
      errors.push(`Independent Variable (${xName}) is identically zero.`);
    }

    if (yMax - yMin < 1e-12) {
      warnings.push(`Dependent Variable (${yName}) has zero variance; fit statistics may be undefined.`);
    }

    if (wName) {
      for (let i = 0; i < mat.nUsed; i++) {
        const wv = Number(mat.rows[i][2]);
        if (!isValidNumber(wv) || wv <= 0) {
          errors.push(`WLS Weight variable (${wName}) must contain strictly positive values (> 0).`);
          break;
        }
      }
    }

    if (opts.enableForecast) {
      const h = Number(opts.forecastHorizon);
      if (!Number.isFinite(h) || h < 1 || h > 24) {
        errors.push("Forecast horizon must be an integer between 1 and 24.");
      }
    }

    if (opts.ci) {
      const cl = Number(opts.ciLevel);
      if (!Number.isFinite(cl) || cl < 50 || cl >= 100) {
        errors.push("Confidence level must be between 50% and 99.9%.");
      }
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
    const xName = getSingleSlotVar(slots, "independent");
    const wName = getSingleSlotVar(slots, "weights");

    const includeIntercept = opts.includeIntercept !== false;
    const seMethod = opts.seMethod || "OLS";
    const hacLagRaw = Number(opts.hacLag);
    const hacLag = seMethod === "HAC" && Number.isFinite(hacLagRaw) && hacLagRaw >= 1
      ? Math.round(hacLagRaw)
      : null;
    const ciLevel = Number.isFinite(Number(opts.ciLevel)) ? Number(opts.ciLevel) : 95;

    const reqVars = wName ? [yName, xName, wName] : [yName, xName];
    const mat = dataContext.getMatrix(reqVars, { missing: "listwise" });
    const y = mat.rows.map((r) => Number(r[0]));
    const x = mat.rows.map((r) => Number(r[1]));
    const weights = wName ? mat.rows.map((r) => Number(r[2])) : null;

    // 1. Fit Core Linear Model
    const model = fitLinearModel({
      y,
      Xcols: [x],
      xNames: [xName],
      yName,
      weights,
      includeIntercept,
      seMethod,
      hacLag,
      ciLevel
    });

    const blocks = [];

    // Precompute autocorrelation if requested (so DW can appear in Model Summary like SPSS/JASP)
    const autoRes = opts.autocorrelation
      ? computeAutocorrelationTests(model, Number(opts.bgLags) || 2)
      : null;

    // ------------------------------------------------------------------------
    // BLOCK A: DESCRIPTIVES & PEARSON CORRELATION (OPTIONAL)
    // ------------------------------------------------------------------------
    if (opts.descriptives) {
      const desc = computeDescriptivesAndCorrelations([yName, xName], [y, x]);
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
        footnotes: [
          `Note. Listwise estimation sample (N = ${model.n}).`
        ]
      });

      blocks.push({
        id: "tbl_correlations",
        type: "table",
        title: "Pearson Correlations",
        columns: [
          { key: "pair", label: "Variable Pair", align: "left", format: "text" },
          { key: "r", label: "Pearson's r", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: [
          {
            pair: `${yName} — ${xName}`,
            r: desc.corrR[0][1],
            df: model.n - 2,
            p: desc.corrP[0][1]
          }
        ],
        footnotes: ["Note. Two-tailed significance test."]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK B: MODEL SUMMARY (CORE DEFAULT)
    // ------------------------------------------------------------------------
    const summaryCols = [
      { key: "model", label: "Model", align: "left", format: "text" },
      { key: "r", label: "R", align: "right", format: "number", decimals: 3 },
      { key: "r2", label: "R²", align: "right", format: "number", decimals: 3 },
      { key: "adjR2", label: "Adjusted R²", align: "right", format: "number", decimals: 3 },
      { key: "see", label: "Std. Error of Estimate", align: "right", format: "number", decimals: 3 }
    ];
    const summaryRow = {
      model: model.isWLS ? "1 (WLS)" : "1 (OLS)",
      r: model.summary.r,
      r2: model.summary.r2,
      adjR2: model.summary.adjR2,
      see: model.summary.see
    };

    if (autoRes) {
      summaryCols.push({
        key: "dw",
        label: "Durbin-Watson",
        align: "right",
        format: "number",
        decimals: 3
      });
      summaryRow.dw = autoRes.durbinWatson.stat;
    }

    if (opts.infoCriteria) {
      summaryCols.push(
        { key: "logLik", label: "Log-Lik", align: "right", format: "number", decimals: 3 },
        { key: "aic", label: "AIC", align: "right", format: "number", decimals: 3 },
        { key: "aicc", label: "AICc", align: "right", format: "number", decimals: 3 },
        { key: "bic", label: "BIC", align: "right", format: "number", decimals: 3 }
      );
      summaryRow.logLik = model.summary.logLik;
      summaryRow.aic = model.summary.aic;
      summaryRow.aicc = model.summary.aicc;
      summaryRow.bic = model.summary.bic;
    }

    const summaryFootnotes = [
      `Note. Dependent variable: ${yName}; Predictor: ${xName}${includeIntercept ? " (with intercept)" : " (no intercept; uncentered R²)"}.`
    ];
    if (model.isWLS) {
      summaryFootnotes.push(`Weighted Least Squares (WLS) — Weight variable: ${wName}.`);
    }
    if (opts.infoCriteria) {
      summaryFootnotes.push(`Information criteria use Gaussian MLE log-likelihood with k = ${model.summary.kParam} parameters (including error variance).`);
    }

    blocks.push({
      id: "tbl_model_summary",
      type: "table",
      title: "Model Summary",
      columns: summaryCols,
      rows: [summaryRow],
      footnotes: summaryFootnotes
    });

    // ------------------------------------------------------------------------
    // BLOCK C: ANOVA TABLE (CORE DEFAULT)
    // ------------------------------------------------------------------------
    const anovaFootnotes = [
      `Note. Dependent variable: ${yName}; Predictor: ${xName}.`
    ];
    if (seMethod !== "OLS") {
      const lagTxt = seMethod === "HAC" ? `, bandwidth L = ${model.hacLagUsed}` : "";
      anovaFootnotes.push(
        `Robust Wald F-test (${seMethod}${lagTxt}): F(${model.dfReg}, ${model.dfRes}) = ${Number.isFinite(model.summary.fWald) ? model.summary.fWald.toFixed(3) : "—"}, p = ${formatPInline(model.summary.pFWald)}.`
      );
    }

    blocks.push({
      id: "tbl_anova",
      type: "table",
      title: "ANOVA",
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
          source: "Regression",
          ss: model.summary.ssr,
          df: model.dfReg,
          ms: model.summary.msr,
          f: model.summary.fOLS,
          p: model.summary.pFOLS
        },
        {
          source: "Residual",
          ss: model.summary.sse,
          df: model.dfRes,
          ms: model.summary.mse,
          f: null,
          p: null
        },
        {
          source: "Total",
          ss: model.summary.sst,
          df: model.dfTot,
          ms: null,
          f: null,
          p: null
        }
      ],
      footnotes: anovaFootnotes
    });

    // ------------------------------------------------------------------------
    // BLOCK D: COEFFICIENTS TABLE (CORE DEFAULT)
    // ------------------------------------------------------------------------
    const coefCols = [
      { key: "term", label: "Model Term", align: "left", format: "text" },
      { key: "b", label: "Unstandardized B", align: "right", format: "number", decimals: 3 },
      { key: "se", label: seMethod === "OLS" ? "Std. Error" : `Robust SE (${seMethod})`, align: "right", format: "number", decimals: 3 },
      { key: "beta", label: "Standardized β", align: "right", format: "number", decimals: 3 },
      { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    ];
    if (opts.ci) {
      coefCols.push(
        { key: "ciLower", label: `${ciLevel}% CI Lower`, align: "right", format: "number", decimals: 3 },
        { key: "ciUpper", label: `${ciLevel}% CI Upper`, align: "right", format: "number", decimals: 3 }
      );
    }

    const coefRows = model.coefficients.map((c) => {
      const row = {
        term: c.term,
        b: c.b,
        se: c.se,
        beta: c.isIntercept ? null : c.beta,
        t: c.t,
        p: c.p
      };
      if (opts.ci) {
        row.ciLower = c.ciLower;
        row.ciUpper = c.ciUpper;
      }
      return row;
    });

    const coefFootnotes = [
      `Note. Dependent variable: ${yName}; df = ${model.dfRes}.`
    ];
    if (seMethod === "HAC") {
      coefFootnotes.push(`Newey-West HAC covariance estimator with Bartlett kernel (lag bandwidth L = ${model.hacLagUsed}) and finite-sample n/(n−p) adjustment.`);
    } else if (seMethod !== "OLS") {
      coefFootnotes.push(`Heteroskedasticity-consistent covariance estimator: ${seMethod}.`);
    }

    blocks.push({
      id: "tbl_coefficients",
      type: "table",
      title: "Coefficients",
      columns: coefCols,
      rows: coefRows,
      footnotes: coefFootnotes
    });

    // ------------------------------------------------------------------------
    // BLOCK E: COEFFICIENT COVARIANCE MATRIX (OPTIONAL)
    // ------------------------------------------------------------------------
    if (opts.covMatrix) {
      const activeNames = model.activeTermNames;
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
          row[`c_${c}`] = model.covMatrix[r][c];
        }
        return row;
      });
      blocks.push({
        id: "tbl_cov_matrix",
        type: "table",
        title: `Coefficient Covariance Matrix (${seMethod})`,
        columns: covCols,
        rows: covRows,
        footnotes: [`Note. Diagonal entries represent squared standard errors (${seMethod}).`]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK F: ASSUMPTION CHECKS (LINEARITY, NORMALITY, HETERO, AUTOCORR)
    // ------------------------------------------------------------------------
    if (opts.ramseyReset) {
      const resetRes = computeRamseyReset(model, Number(opts.resetPowers) || 2);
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
          footnotes: ["Note. Null hypothesis: linear functional form is correctly specified."]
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

    if (opts.normality) {
      const normRes = computeNormalityDiagnostics(model);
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

      const normNotes = ["Note. Tests applied to model residuals; null hypothesis: normally distributed residuals."];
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
      const hetRes = computeHeteroskedasticityTests(model);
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
        rows: [
          {
            test: "Breusch-Pagan (Koenker)",
            lm: hetRes.breuschPagan.lm,
            dfLM: hetRes.breuschPagan.df1,
            pLM: hetRes.breuschPagan.pLM,
            fStat: hetRes.breuschPagan.fStat,
            pF: hetRes.breuschPagan.pF
          },
          {
            test: "White Test",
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
        ],
        footnotes: [
          "Note. Null hypothesis: homoskedastic residual variance. White auxiliary regression uses [1, X, X²] with rank-revealing QR."
        ]
      });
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
          "Note. Durbin-Watson two-tailed p-value computed via Durbin-Watson (1971) exact-moment Beta approximation. Breusch-Godfrey uses zero-filled pre-sample residuals (EViews convention)."
        ]
      });
    }

    // ------------------------------------------------------------------------
    // BLOCK G: PARAMETER STABILITY TESTS — CUSUM & CUSUM OF SQUARES
    // ------------------------------------------------------------------------
    if (opts.cusum || opts.cusumSq) {
      const cusumRes = computeCusumTests(model, mat.usedIndices);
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
            `Note. Brown-Durbin-Evans (1975) recursive estimation initialized on first r₀ = ${cusumRes.initialSampleSize} observations (m = ${cusumRes.numRecursive} recursive residuals). CUSUMSQ 5% critical value and p-value computed via Pyke (1959) / Durbin (1969) exact distribution.`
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
    // BLOCK H: RESIDUALS STATISTICS & CASEWISE DIAGNOSTICS
    // ------------------------------------------------------------------------
    const outlierCutoff = Number.isFinite(Number(opts.outlierThreshold))
      ? Number(opts.outlierThreshold)
      : 3.0;

    if (opts.residualsStats || opts.casewise) {
      const resDiag = computeResidualsSummaryAndCasewise(model, {
        usedIndices: mat.usedIndices,
        outlierThreshold: outlierCutoff
      });

      if (opts.residualsStats) {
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
          footnotes: [`Note. Dependent variable: ${yName}.`]
        });
      }

      if (opts.casewise) {
        const cw = resDiag.casewise;
        if (cw.flaggedCases.length > 0) {
          blocks.push({
            id: "tbl_casewise",
            type: "table",
            title: `Casewise Diagnostics (|Std. Residual| > ${cw.threshold.toFixed(1)})`,
            columns: [
              { key: "caseNumber", label: "Case #", align: "right", format: "integer" },
              { key: "observed", label: yName, align: "right", format: "number", decimals: 3 },
              { key: "predicted", label: "Predicted", align: "right", format: "number", decimals: 3 },
              { key: "residual", label: "Residual", align: "right", format: "number", decimals: 3 },
              { key: "zResid", label: "ZRESID", align: "right", format: "number", decimals: 3 },
              { key: "sResid", label: "SRESID", align: "right", format: "number", decimals: 3 },
              { key: "leverage", label: "Leverage (h)", align: "right", format: "number", decimals: 3 },
              { key: "cooksD", label: "Cook's D", align: "right", format: "number", decimals: 3 }
            ],
            rows: cw.flaggedCases,
            footnotes: [
              `Note. Flagged outliers: ${cw.outlierCount}. High-leverage cases (h > 2p/n = ${cw.leverageCutoff.toFixed(3)}): ${cw.highLeverageCount}; Influential cases (Cook's D > 4/n = ${cw.cooksCutoff.toFixed(3)}): ${cw.highCooksCount}.`
            ]
          });
        } else {
          blocks.push({
            id: "notice_casewise",
            type: "notice",
            level: "info",
            message: `Casewise Diagnostics: No observations exceeded |Std. Residual| > ${cw.threshold.toFixed(1)} (Max Cook's D = ${cw.maxCooksD.toFixed(3)}, cases with D > 4/n: ${cw.highCooksCount}; Max Leverage = ${cw.maxLeverage.toFixed(3)}, cases with h > 2p/n: ${cw.highLeverageCount}).`
          });
        }
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK I: FORECASTING (EVIEWS-STYLE STATIC & DYNAMIC, 1–24 PERIODS)
    // ------------------------------------------------------------------------
    if (opts.enableForecast) {
      const forecastMode = opts.forecastMode === "dynamic" ? "dynamic" : "static";
      const forecastHorizon = Math.max(1, Math.min(24, Math.round(Number(opts.forecastHorizon) || 5)));
      const forecastXRule = opts.forecastXRule || "auto";
      const futureXRows = extractTrailingFutureX(dataContext, yName, xName, mat.usedIndices);

      const fcRes = computeForecast(model, {
        mode: forecastMode,
        horizon: forecastHorizon,
        xRule: forecastXRule,
        futureXRows,
        ciLevel
      });

      const ev = fcRes.evaluation;
      blocks.push({
        id: "tbl_forecast_eval",
        type: "table",
        title: "Forecast Evaluation Metrics (In-Sample)",
        columns: [
          { key: "metric", label: "Evaluation Metric", align: "left", format: "text" },
          { key: "value", label: "Value", align: "right", format: "number", decimals: 4 }
        ],
        rows: [
          { metric: "Root Mean Squared Error (RMSE)", value: ev.rmse },
          { metric: "Mean Absolute Error (MAE)", value: ev.mae },
          { metric: "Mean Absolute Percentage Error (MAPE, %)", value: ev.mape },
          { metric: "Symmetric MAPE (SMAPE, %)", value: ev.smape },
          { metric: "Theil Inequality Coefficient (U1)", value: ev.theilU1 },
          { metric: "  Bias Proportion", value: ev.biasProportion },
          { metric: "  Variance Proportion", value: ev.varianceProportion },
          { metric: "  Covariance Proportion", value: ev.covarianceProportion },
          { metric: "Theil U2 Coefficient", value: ev.theilU2 }
        ],
        footnotes: [
          `Note. Computed across estimation sample (N = ${model.n}). Bias + Variance + Covariance proportions sum to 1.000.`
        ]
      });

      const fcRows = fcRes.forecasts.map((f) => ({
        step: `t + ${f.step}`,
        period: f.period,
        xVal: f.xValues[xName],
        xSource: f.xSource,
        forecast: f.forecast,
        se: f.se,
        lower: f.lower,
        upper: f.upper
      }));

      const fcNotes = [
        `Note. Method: ${forecastMode === "dynamic" ? `Dynamic multi-step forecast with AR(1) error persistence (ρ₁ = ${fcRes.rho1.toFixed(3)})` : "Static structural forecast"}; ${ciLevel}% prediction intervals use t-distribution (df = ${model.dfRes}).`
      ];
      if (fcRes.usedDatasetXCount > 0) {
        fcNotes.push(`${fcRes.usedDatasetXCount} forecast step(s) used trailing observed ${xName} values from the dataset where ${yName} was blank.`);
      }

      blocks.push({
        id: "tbl_forecast_values",
        type: "table",
        title: `${forecastMode === "dynamic" ? "Dynamic" : "Static"} Forecast Table (${forecastHorizon} Periods)`,
        columns: [
          { key: "step", label: "Horizon", align: "left", format: "text" },
          { key: "period", label: "Period", align: "right", format: "integer" },
          { key: "xVal", label: xName, align: "right", format: "number", decimals: 3 },
          { key: "xSource", label: "X Source", align: "left", format: "text" },
          { key: "forecast", label: `Forecast (${yName})`, align: "right", format: "number", decimals: 3 },
          { key: "se", label: "Forecast SE", align: "right", format: "number", decimals: 3 },
          { key: "lower", label: `Lower ${ciLevel}% PI`, align: "right", format: "number", decimals: 3 },
          { key: "upper", label: `Upper ${ciLevel}% PI`, align: "right", format: "number", decimals: 3 }
        ],
        rows: fcRows,
        footnotes: fcNotes
      });

      if (opts.forecastPlot !== false) {
        blocks.push({
          id: "chart_forecast",
          type: "chart",
          title: `${forecastMode === "dynamic" ? "Dynamic" : "Static"} Forecast Plot`,
          renderType: "svg",
          svg: buildForecastSVG(model, fcRes),
          footnotes: [`Note. Shaded region shows ${ciLevel}% out-of-sample prediction interval across ${forecastHorizon} period(s).`]
        });
      }
    }

    // ------------------------------------------------------------------------
    // BLOCK J: DIAGNOSTIC SVG PLOTS (OPTIONAL)
    // ------------------------------------------------------------------------
    if (opts.plotScatter) {
      blocks.push({
        id: "chart_scatter_fit",
        type: "chart",
        title: `Regression Fit Plot (${yName} vs. ${xName})`,
        renderType: "svg",
        svg: buildScatterFitSVG(model),
        footnotes: [`Note. Shaded band represents ${ciLevel}% confidence interval for the conditional mean.`]
      });
    }

    if (opts.plotZpredSresid) {
      blocks.push({
        id: "chart_zpred_sresid",
        type: "chart",
        title: "Residuals vs. Predicted Plot (ZPRED vs. SRESID)",
        renderType: "svg",
        svg: buildZpredSresidSVG(model),
        footnotes: ["Note. Dashed reference lines shown at 0 and ±2 Studentized Residuals."]
      });
    }

    if (opts.plotQQ) {
      blocks.push({
        id: "chart_qq_plot",
        type: "chart",
        title: "Normal Q-Q Plot of Standardized Residuals",
        renderType: "svg",
        svg: buildQQPlotSVG(model),
        footnotes: ["Note. Theoretical normal quantiles computed using Blom's plotting position."]
      });
    }

    if (opts.plotHistogram) {
      blocks.push({
        id: "chart_resid_histogram",
        type: "chart",
        title: "Histogram of Standardized Residuals",
        renderType: "svg",
        svg: buildResidualHistogramSVG(model),
        footnotes: ["Note. Red curve overlays the standard normal density scaled to bin frequency."]
      });
    }

    if (opts.plotOutlier) {
      blocks.push({
        id: "chart_outlier_index",
        type: "chart",
        title: "Outlier Detection Index Plot",
        renderType: "svg",
        svg: buildOutlierIndexSVG(model, {
          usedIndices: mat.usedIndices,
          threshold: outlierCutoff
        }),
        footnotes: [`Note. Observations exceeding ±${outlierCutoff.toFixed(1)} SD are labeled by row number.`]
      });
    }

    if (opts.plotCooks) {
      blocks.push({
        id: "chart_cooks_d",
        type: "chart",
        title: "Cook's Distance Influence Plot",
        renderType: "svg",
        svg: buildCooksDistanceSVG(model, { usedIndices: mat.usedIndices }),
        footnotes: [`Note. Dashed horizontal reference line denotes 4/n = ${(4 / model.n).toFixed(3)}.`]
      });
    }

    return {
      title: "Simple Linear Regression",
      subtitle: `${model.isWLS ? "WLS" : "OLS"} (${seMethod}) | ${yName} ~ ${xName}${includeIntercept ? "" : " (No Intercept)"}`,
      meta: {
        nUsed: mat.nUsed,
        nExcluded: mat.nExcluded
      },
      blocks
    };
  }
};
