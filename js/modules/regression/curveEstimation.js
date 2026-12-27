/**
 * js/modules/regression/curveEstimation.js
 * SAT Module: Curve Estimation (SPSS CURVEFIT 11-Model Parity)
 * + SPSS Test for Linearity (Compare Means -> Means ANOVA & Eta)
 * + Ramsey RESET Nonlinearity Test & Original-Scale Fit Comparison
 *
 * Engine: js-sync (100% Vanilla JS)
 */

import {
  CURVE_MODEL_DEFS,
  fitAllCurves,
  computeSpssLinearityTest,
  computeSimpleRamseyReset,
  buildCurveOverlaySVG
} from "./curveCore.js";

/* =========================================================================
   HELPER UTILITIES
   ========================================================================= */

function getSlotList(slots, id) {
  const val = slots?.[id];
  if (Array.isArray(val)) {
    return val.filter((v) => typeof v === "string" && v.trim() !== "");
  }
  if (typeof val === "string" && val.trim() !== "") {
    return [val];
  }
  return [];
}

function getSingleSlot(slots, id) {
  const list = getSlotList(slots, id);
  return list.length > 0 ? list[0] : null;
}

function getSelectedModelIds(opts) {
  const ids = [];
  for (const def of CURVE_MODEL_DEFS) {
    if (opts[def.id]) ids.push(def.id);
  }
  return ids;
}

/**
 * Extracts clean paired arrays (x, y) for one dependent variable.
 * When xVar is omitted, uses 1-based original row sequence (SPSS Time / Case Sequence).
 */
function extractXY(dataContext, xVar, yVar) {
  if (xVar) {
    const mat = dataContext.getMatrix([xVar, yVar], { missing: "listwise" });
    const xArr = [];
    const yArr = [];
    for (let i = 0; i < mat.rows.length; i++) {
      const xv = Number(mat.rows[i][0]);
      const yv = Number(mat.rows[i][1]);
      if (Number.isFinite(xv) && Number.isFinite(yv)) {
        xArr.push(xv);
        yArr.push(yv);
      }
    }
    const nTotal = dataContext.meta?.rowCount ?? (mat.nUsed + mat.nExcluded);
    return {
      xArr,
      yArr,
      xLabel: xVar,
      isTimeSequence: false,
      nUsed: xArr.length,
      nExcluded: Math.max(0, nTotal - xArr.length)
    };
  }

  // No Independent Variable -> SPSS Case Sequence (1, 2, ..., N preserving row index)
  const yCol = dataContext.getColumn(yVar) || [];
  const xArr = [];
  const yArr = [];
  for (let i = 0; i < yCol.length; i++) {
    const raw = yCol[i];
    if (raw !== null && raw !== undefined && raw !== "") {
      const yv = Number(raw);
      if (Number.isFinite(yv)) {
        xArr.push(i + 1);
        yArr.push(yv);
      }
    }
  }
  return {
    xArr,
    yArr,
    xLabel: "Case Sequence",
    isTimeSequence: true,
    nUsed: xArr.length,
    nExcluded: Math.max(0, yCol.length - xArr.length)
  };
}

function parseUpperBound(opts) {
  if (!opts.logistic) return null;
  const raw = opts.upperBound;
  if (raw === null || raw === undefined || raw === "") return null;
  const num = Number(raw);
  if (!Number.isFinite(num) || num === 0) return null;
  return num;
}

/* =========================================================================
   MODULE CONTRACT (SPEC.md v1.5)
   ========================================================================= */

export default {
  meta: {
    id: "curve-estimation",
    name: "Curve Estimation",
    category: "regression",
    engine: "js-sync",
    requiresData: true,
    version: "1.0.1",
    customPanel: false
  },

  slots: [
    {
      id: "dependent",
      label: "Dependent Variable(s)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal"]
    },
    {
      id: "independent",
      label: "Independent Variable (Blank = Time)",
      multiple: false,
      required: false,
      minItems: 0,
      allowedMeasures: ["scale", "ordinal"]
    }
  ],

  options: [
    {
      group: "Models",
      collapsed: false,
      items: [
        { id: "linear",      type: "checkbox", label: "Linear",      default: true  },
        { id: "logarithmic", type: "checkbox", label: "Logarithmic", default: false },
        { id: "inverse",     type: "checkbox", label: "Inverse",     default: false },
        { id: "quadratic",   type: "checkbox", label: "Quadratic",   default: false },
        { id: "cubic",       type: "checkbox", label: "Cubic",       default: false },
        { id: "compound",    type: "checkbox", label: "Compound",    default: false },
        { id: "power",       type: "checkbox", label: "Power",       default: false },
        { id: "scurve",      type: "checkbox", label: "S-Curve",     default: false },
        { id: "growth",      type: "checkbox", label: "Growth",      default: false },
        { id: "exponential", type: "checkbox", label: "Exponential", default: false },
        { id: "logistic",    type: "checkbox", label: "Logistic",    default: false },
        {
          id: "upperBound",
          type: "number",
          label: "Upper bound (0 = Infinity)",
          default: 0,
          min: 0,
          step: "any",
          dependsOn: "logistic"
        }
      ]
    },
    {
      group: "Equation & Output",
      collapsed: false,
      items: [
        { id: "includeConstant", type: "checkbox", label: "Include constant in equation",    default: true  },
        { id: "plotModels",      type: "checkbox", label: "Plot models",                     default: true  },
        { id: "displayAnova",    type: "checkbox", label: "Display ANOVA & detailed tables", default: false }
      ]
    },
    {
      group: "Linearity & Diagnostics",
      collapsed: false,
      items: [
        { id: "linearityTest",    type: "checkbox", label: "Test for linearity (SPSS Means ANOVA & Eta)",        default: false },
        { id: "ramseyReset",      type: "checkbox", label: "Ramsey RESET nonlinearity test",                     default: false },
        { id: "originalScaleFit", type: "checkbox", label: "Original-scale comparison (RMSE, MAE, AIC, BIC)",    default: false },
        { id: "showEquations",    type: "checkbox", label: "Display explicit mathematical equations",            default: false }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const depVars = getSlotList(config.slots, "dependent");
    const xVar = getSingleSlot(config.slots, "independent");
    const opts = config.options || {};

    if (depVars.length === 0) {
      errors.push("Select at least one Dependent Variable.");
    }

    const selectedModels = getSelectedModelIds(opts);
    if (selectedModels.length === 0) {
      errors.push("Select at least one Curve Estimation model.");
    }

    if (xVar) {
      const xMeta = dataContext.getVariableMeta(xVar);
      if (!xMeta) {
        errors.push(`Independent variable "${xVar}" was not found in the active dataset.`);
      } else if (xMeta.dataType !== "number") {
        errors.push(`Independent variable "${xVar}" must be numeric.`);
      }
      if (depVars.includes(xVar)) {
        errors.push(`Variable "${xVar}" cannot be assigned as both Dependent and Independent.`);
      }
    }

    for (const yVar of depVars) {
      const yMeta = dataContext.getVariableMeta(yVar);
      if (!yMeta) {
        errors.push(`Dependent variable "${yVar}" was not found in the active dataset.`);
      } else if (yMeta.dataType !== "number") {
        errors.push(`Dependent variable "${yVar}" must be numeric.`);
      }
    }

    if (opts.logistic) {
      const rawU = opts.upperBound;
      if (rawU !== null && rawU !== undefined && rawU !== "") {
        const uNum = Number(rawU);
        if (!Number.isFinite(uNum) || uNum < 0) {
          errors.push("Logistic Upper bound must be 0 (infinity) or a positive number.");
        }
      }
    }

    if (errors.length === 0) {
      const minObs = opts.includeConstant === false ? 2 : 3;
      for (const yVar of depVars) {
        const { nUsed } = extractXY(dataContext, xVar, yVar);
        if (nUsed < minObs) {
          errors.push(`Insufficient valid observations for "${yVar}" (found ${nUsed}, minimum ${minObs} required).`);
        }
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config, runtime) {
    const depVars = getSlotList(config.slots, "dependent");
    const xVar = getSingleSlot(config.slots, "independent");
    const opts = config.options || {};

    const selectedModels = getSelectedModelIds(opts);
    const includeConstant = opts.includeConstant !== false;
    const upperBound = parseUpperBound(opts);
    const multiDV = depVars.length > 1;

    const blocks = [];
    let firstMeta = { nUsed: 0, nExcluded: 0 };

    for (let dIdx = 0; dIdx < depVars.length; dIdx++) {
      const yVar = depVars[dIdx];
      const prefix = multiDV ? `${yVar}: ` : "";
      const idTag = `dv${dIdx}`;

      if (runtime && typeof runtime.reportProgress === "function") {
        runtime.reportProgress(`Estimating curves for ${yVar}...`);
      }

      const { xArr, yArr, xLabel, isTimeSequence, nUsed, nExcluded } = extractXY(dataContext, xVar, yVar);
      if (dIdx === 0) {
        firstMeta = { nUsed, nExcluded };
      }

      const fittedList = fitAllCurves(selectedModels, xArr, yArr, {
        includeConstant,
        upperBound,
        xName: xLabel,
        yName: yVar
      });

      const validModels = fittedList.filter((m) => m.valid);
      const skippedModels = fittedList.filter((m) => !m.valid);

      // -------------------------------------------------------------------
      // 1. PRIMARY TABLE: Model Summary and Parameter Estimates (SPSS Parity)
      // -------------------------------------------------------------------
      const summaryCols = [
        { key: "equation", label: "Equation", align: "left",  format: "text" },
        { key: "r2",       label: "R Square", align: "right", format: "number", decimals: 3 },
        { key: "f",        label: "F",        align: "right", format: "number", decimals: 3 },
        { key: "df1",      label: "df1",      align: "right", format: "integer" },
        { key: "df2",      label: "df2",      align: "right", format: "integer" },
        { key: "sig",      label: "Sig.",     align: "right", format: "pvalue", decimals: 3 }
      ];
      if (includeConstant) {
        summaryCols.push({ key: "b0", label: "Constant", align: "right", format: "number", decimals: 3 });
      }
      summaryCols.push(
        { key: "b1", label: "b1", align: "right", format: "number", decimals: 3 },
        { key: "b2", label: "b2", align: "right", format: "number", decimals: 3 },
        { key: "b3", label: "b3", align: "right", format: "number", decimals: 3 }
      );

      const summaryRows = fittedList.map((m) => {
        if (!m.valid) {
          return {
            equation: `${m.modelName} (Skipped)`,
            r2: null,
            f: null,
            df1: null,
            df2: null,
            sig: null,
            b0: null,
            b1: null,
            b2: null,
            b3: null
          };
        }
        return {
          equation: m.modelName,
          r2: m.r2,
          f: Number.isFinite(m.f) ? m.f : null,
          df1: m.df1,
          df2: m.df2,
          sig: Number.isFinite(m.sig) ? m.sig : null,
          b0: m.spssParams.b0,
          b1: m.spssParams.b1,
          b2: m.spssParams.b2,
          b3: m.spssParams.b3
        };
      });

      const summaryFootnotes = [
        `Dependent Variable: ${yVar}. Independent Variable: ${xLabel}${isTimeSequence ? " (1..N)" : ""}. Valid N = ${nUsed} (${nExcluded} excluded).`
      ];
      if (!includeConstant) {
        summaryFootnotes.push(
          "Model estimated without constant (regression through the origin); R Square and F are computed about the origin."
        );
      }
      if (opts.logistic) {
        summaryFootnotes.push(
          upperBound !== null
            ? `Logistic model upper bound specified as u = ${upperBound}.`
            : "Logistic model upper bound set to infinity (1/u = 0)."
        );
      }
      if (validModels.some((m) => m.yTransform !== "identity")) {
        summaryFootnotes.push(
          "R Square, F, and Sig. are computed on each model's linearized estimation scale (Y, ln(Y), or ln(1/Y - 1/u)), matching SPSS CURVEFIT. Parameter estimates are back-transformed to the original equation form."
        );
      }

      blocks.push({
        id: `tbl_curve_summary_${idTag}`,
        type: "table",
        title: `${prefix}Model Summary and Parameter Estimates`,
        columns: summaryCols,
        rows: summaryRows,
        footnotes: summaryFootnotes
      });

      // Technical notices for skipped models, omitted polynomial terms, or raw collinearity
      if (skippedModels.length > 0) {
        blocks.push({
          id: `ntc_curve_skipped_${idTag}`,
          type: "notice",
          level: "warning",
          message: `${prefix}Skipped model(s): ${skippedModels.map((m) => m.skipReason).join(" ")}`
        });
      }

      const techNotes = [];
      for (const m of validModels) {
        if (m.omittedTerms && m.omittedTerms.length > 0) {
          techNotes.push(`${m.modelName}: redundant term(s) omitted due to collinearity (${m.omittedTerms.join(", ")}).`);
        }
        if (m.collinearityWarning) {
          techNotes.push(m.collinearityWarning);
        }
      }
      if (techNotes.length > 0) {
        blocks.push({
          id: `ntc_curve_tech_${idTag}`,
          type: "notice",
          level: "info",
          message: `${prefix}${techNotes.join(" ")}`
        });
      }

      // -------------------------------------------------------------------
      // 2. MULTI-CURVE OVERLAY PLOT (SVG)
      // -------------------------------------------------------------------
      if (opts.plotModels && validModels.length > 0) {
        const svg = buildCurveOverlaySVG(xArr, yArr, validModels, {
          xLabel,
          yLabel: yVar,
          includeConstant,
          upperBound,
          chartTitle: `${yVar} vs. ${xLabel}`
        });
        blocks.push({
          id: `plt_curve_overlay_${idTag}`,
          type: "chart",
          title: `${prefix}Curve Fit Plot`,
          renderType: "svg",
          svg,
          footnotes: [
            `Observed values (circles) overlaid with ${validModels.length} fitted curve model(s) on the original ${yVar} scale.`
          ]
        });
      }

      // -------------------------------------------------------------------
      // 3. EXPLICIT MATHEMATICAL EQUATIONS TABLE (OPTIONAL)
      // -------------------------------------------------------------------
      if (opts.showEquations && validModels.length > 0) {
        const scaleLabel = (tr) => {
          if (tr === "log") return "ln(Y)";
          if (tr === "logistic") return upperBound !== null ? `ln(1/Y - 1/${upperBound})` : "ln(1/Y)";
          return "Y (Identity)";
        };
        blocks.push({
          id: `tbl_curve_eq_${idTag}`,
          type: "table",
          title: `${prefix}Explicit Curve Equations`,
          columns: [
            { key: "model",    label: "Model",            align: "left", format: "text" },
            { key: "scale",    label: "Estimation Scale", align: "left", format: "text" },
            { key: "equation", label: "Fitted Equation",  align: "left", format: "text" }
          ],
          rows: validModels.map((m) => ({
            model: m.modelName,
            scale: scaleLabel(m.yTransform),
            equation: m.equation
          })),
          footnotes: [
            "Equations use back-transformed SPSS parameter estimates rounded to 4 decimal places."
          ]
        });
      }

      // -------------------------------------------------------------------
      // 4. ORIGINAL-SCALE GOODNESS-OF-FIT COMPARISON (OPTIONAL)
      // -------------------------------------------------------------------
      if (opts.originalScaleFit && validModels.length > 0) {
        blocks.push({
          id: `tbl_curve_origfit_${idTag}`,
          type: "table",
          title: `${prefix}Original-Scale Fit & Information Criteria`,
          columns: [
            { key: "model",  label: "Model",          align: "left",  format: "text" },
            { key: "origR2", label: "Orig. R Square", align: "right", format: "number", decimals: 3 },
            { key: "rmse",   label: "RMSE",           align: "right", format: "number", decimals: 3 },
            { key: "mae",    label: "MAE",            align: "right", format: "number", decimals: 3 },
            { key: "mape",   label: "MAPE (%)",       align: "right", format: "number", decimals: 2 },
            { key: "logLik", label: "Log-Likelihood", align: "right", format: "number", decimals: 3 },
            { key: "aic",    label: "AIC",            align: "right", format: "number", decimals: 3 },
            { key: "bic",    label: "BIC",            align: "right", format: "number", decimals: 3 }
          ],
          rows: validModels.map((m) => ({
            model: m.modelName,
            origR2: m.originalScale.r2,
            rmse: m.originalScale.rmse,
            mae: m.originalScale.mae,
            mape: m.originalScale.mape,
            logLik: m.originalScale.logLik,
            aic: m.originalScale.aic,
            bic: m.originalScale.bic
          })),
          footnotes: [
            "RMSE, MAE, MAPE, and Orig. R Square are evaluated directly on the original Y scale. Log-Likelihood, AIC, and BIC incorporate the exact Jacobian transformation adjustment so models with identity, log, and logistic response scales are directly comparable."
          ]
        });
      }

      // -------------------------------------------------------------------
      // 5. SPSS TEST FOR LINEARITY (COMPARE MEANS -> MEANS ANOVA & ETA)
      // -------------------------------------------------------------------
      if (opts.linearityTest) {
        const linRes = computeSpssLinearityTest(xArr, yArr);
        if (!linRes.valid) {
          blocks.push({
            id: `ntc_linearity_err_${idTag}`,
            type: "notice",
            level: "warning",
            message: `${prefix}${linRes.reason}`
          });
        } else {
          const anovaRows = [
            {
              source: "Between Groups — (Combined)",
              ss: linRes.anova.between.ss,
              df: linRes.anova.between.df,
              ms: linRes.anova.between.ms,
              f: linRes.anova.between.f,
              sig: linRes.anova.between.sig
            },
            {
              source: "Between Groups — Linearity",
              ss: linRes.anova.linearity.ss,
              df: linRes.anova.linearity.df,
              ms: linRes.anova.linearity.ms,
              f: linRes.anova.linearity.f,
              sig: linRes.anova.linearity.sig
            }
          ];
          if (linRes.anova.deviation) {
            anovaRows.push({
              source: "Between Groups — Deviation from Linearity",
              ss: linRes.anova.deviation.ss,
              df: linRes.anova.deviation.df,
              ms: linRes.anova.deviation.ms,
              f: linRes.anova.deviation.f,
              sig: linRes.anova.deviation.sig
            });
          }
          anovaRows.push(
            {
              source: "Within Groups",
              ss: linRes.anova.within.ss,
              df: linRes.anova.within.df,
              ms: linRes.anova.within.ms,
              f: null,
              sig: null
            },
            {
              source: "Total",
              ss: linRes.anova.total.ss,
              df: linRes.anova.total.df,
              ms: null,
              f: null,
              sig: null
            }
          );

          blocks.push({
            id: `tbl_linearity_anova_${idTag}`,
            type: "table",
            title: `${prefix}ANOVA Table (Test for Linearity: ${yVar} * ${xLabel})`,
            columns: [
              { key: "source", label: "Source",         align: "left",  format: "text" },
              { key: "ss",     label: "Sum of Squares", align: "right", format: "number", decimals: 3 },
              { key: "df",     label: "df",             align: "right", format: "integer" },
              { key: "ms",     label: "Mean Square",    align: "right", format: "number", decimals: 3 },
              { key: "f",      label: "F",              align: "right", format: "number", decimals: 3 },
              { key: "sig",    label: "Sig.",           align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: anovaRows,
            footnotes: [
              `SPSS Compare Means -> Means Test for Linearity. Distinct groups of ${xLabel}: k = ${linRes.k}, N = ${linRes.n}.`
            ]
          });

          blocks.push({
            id: `tbl_linearity_eta_${idTag}`,
            type: "table",
            title: `${prefix}Measures of Association`,
            columns: [
              { key: "pair",  label: "Variables",   align: "left",  format: "text" },
              { key: "r",     label: "R",           align: "right", format: "number", decimals: 3 },
              { key: "r2",    label: "R Squared",   align: "right", format: "number", decimals: 3 },
              { key: "eta",   label: "Eta",         align: "right", format: "number", decimals: 3 },
              { key: "etaSq", label: "Eta Squared", align: "right", format: "number", decimals: 3 }
            ],
            rows: [
              {
                pair: `${yVar} * ${xLabel}`,
                r: linRes.association.r,
                r2: linRes.association.r2,
                eta: linRes.association.eta,
                etaSq: linRes.association.etaSq
              }
            ],
            footnotes: []
          });

          if (linRes.notice) {
            blocks.push({
              id: `ntc_linearity_info_${idTag}`,
              type: "notice",
              level: "warning",
              message: `${prefix}${linRes.notice}`
            });
          }
        }
      }

      // -------------------------------------------------------------------
      // 6. RAMSEY RESET NONLINEARITY TEST (OPTIONAL)
      // -------------------------------------------------------------------
      if (opts.ramseyReset) {
        const resetRes = computeSimpleRamseyReset(xArr, yArr, includeConstant, 3);
        if (!resetRes.valid) {
          blocks.push({
            id: `ntc_reset_err_${idTag}`,
            type: "notice",
            level: "warning",
            message: `${prefix}${resetRes.reason}`
          });
        } else {
          blocks.push({
            id: `tbl_ramsey_reset_${idTag}`,
            type: "table",
            title: `${prefix}Ramsey RESET Nonlinearity Test`,
            columns: [
              { key: "spec", label: "Added Powers", align: "left",  format: "text" },
              { key: "f",    label: "F",            align: "right", format: "number", decimals: 3 },
              { key: "df1",  label: "df1",          align: "right", format: "integer" },
              { key: "df2",  label: "df2",          align: "right", format: "integer" },
              { key: "sig",  label: "Sig.",         align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: [
              {
                spec: resetRes.powers,
                f: Number.isFinite(resetRes.f) ? resetRes.f : null,
                df1: resetRes.df1,
                df2: resetRes.df2,
                sig: Number.isFinite(resetRes.sig) ? resetRes.sig : null
              }
            ],
            footnotes: [
              `Nested F-test augmenting linear regression (${yVar} on ${xLabel}) with powers of fitted values.`
            ]
          });
        }
      }

      // -------------------------------------------------------------------
      // 7. DETAILED PER-MODEL TABLES: Model Summary, ANOVA, Coefficients
      // -------------------------------------------------------------------
      if (opts.displayAnova && validModels.length > 0) {
        for (const m of validModels) {
          const mTag = `${idTag}_${m.modelId}`;

          // 7a. Model Summary
          blocks.push({
            id: `tbl_ms_${mTag}`,
            type: "table",
            title: `${prefix}${m.modelName} — Model Summary`,
            columns: [
              { key: "r",     label: "R",                          align: "right", format: "number", decimals: 3 },
              { key: "r2",    label: "R Square",                   align: "right", format: "number", decimals: 3 },
              { key: "adjR2", label: "Adjusted R Square",          align: "right", format: "number", decimals: 3 },
              { key: "see",   label: "Std. Error of the Estimate", align: "right", format: "number", decimals: 3 }
            ],
            rows: [
              {
                r: m.r,
                r2: m.r2,
                adjR2: Number.isFinite(m.adjR2) ? m.adjR2 : null,
                see: Number.isFinite(m.see) ? m.see : null
              }
            ],
            footnotes: [
              `The independent variable is ${xLabel}.`
            ]
          });

          // 7b. ANOVA
          blocks.push({
            id: `tbl_anova_${mTag}`,
            type: "table",
            title: `${prefix}${m.modelName} — ANOVA`,
            columns: [
              { key: "source", label: "Source",         align: "left",  format: "text" },
              { key: "ss",     label: "Sum of Squares", align: "right", format: "number", decimals: 3 },
              { key: "df",     label: "df",             align: "right", format: "integer" },
              { key: "ms",     label: "Mean Square",    align: "right", format: "number", decimals: 3 },
              { key: "f",      label: "F",              align: "right", format: "number", decimals: 3 },
              { key: "sig",    label: "Sig.",           align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: [
              {
                source: "Regression",
                ss: m.ssReg,
                df: m.df1,
                ms: Number.isFinite(m.msReg) ? m.msReg : null,
                f: Number.isFinite(m.f) ? m.f : null,
                sig: Number.isFinite(m.sig) ? m.sig : null
              },
              {
                source: "Residual",
                ss: m.ssRes,
                df: m.df2,
                ms: Number.isFinite(m.msRes) ? m.msRes : null,
                f: null,
                sig: null
              },
              {
                source: "Total",
                ss: m.ssTot,
                df: m.dfTot,
                ms: null,
                f: null,
                sig: null
              }
            ],
            footnotes: []
          });

          // 7c. Coefficients
          const coefFootnotes = [];
          if (["compound", "power", "exponential", "logistic"].includes(m.modelId)) {
            coefFootnotes.push(
              "Back-transformed parameter standard errors are computed via the Delta Method (matching SPSS CURVEFIT)."
            );
          }

          blocks.push({
            id: `tbl_coef_${mTag}`,
            type: "table",
            title: `${prefix}${m.modelName} — Coefficients`,
            columns: [
              { key: "term", label: "Term",       align: "left",  format: "text" },
              { key: "b",    label: "B",          align: "right", format: "number", decimals: 3 },
              { key: "se",   label: "Std. Error", align: "right", format: "number", decimals: 3 },
              { key: "beta", label: "Beta",       align: "right", format: "number", decimals: 3 },
              { key: "t",    label: "t",          align: "right", format: "number", decimals: 3 },
              { key: "sig",  label: "Sig.",       align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: m.coefficients.map((c) => ({
              term: c.term,
              b: c.b,
              se: Number.isFinite(c.se) ? c.se : null,
              beta: c.beta !== null && Number.isFinite(c.beta) ? c.beta : null,
              t: Number.isFinite(c.t) ? c.t : null,
              sig: Number.isFinite(c.sig) ? c.sig : null
            })),
            footnotes: coefFootnotes
          });
        }
      }
    }

    const subtitleParts = [
      `${selectedModels.length} model(s)`,
      includeConstant ? "With constant" : "Through the origin",
      xVar ? `Predictor: ${xVar}` : "Predictor: Case Sequence (Time)"
    ];

    return {
      title: "Curve Estimation",
      subtitle: subtitleParts.join(" · "),
      meta: firstMeta,
      blocks
    };
  }
};
