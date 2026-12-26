/**
 * js/modules/hypothesis/rmAnovaManova.js
 * Repeated Measures General Linear Model (v1.1 — Exact IBM SPSS & JASP Parity):
 * - RM-ANOVA, RM-MANOVA, RM-ANCOVA & RM-MANCOVA (WLS, Intercept/No-Intercept, Type I/II/III SS)
 * - Doubly Multivariate & Averaged Multivariate Within-Subjects Tests
 * - Mauchly's Sphericity & GG / HF / LB Corrections (SPSS consolidated Measure layout)
 * - 6 SPSS Within-Subjects Contrasts (Polynomial, Difference, Helmert, Repeated, Simple First/Last)
 * - Exact Between-Subjects Scaling (1/sqrt(K) Univariate, 1/K Average Multi-Measure)
 * - Full EMMeans (Grand, Main, 2-Way Between, Mixed Between×Within, 2-Way Within, 3-Way B1×B2×W1)
 * - Pairwise Within-Subjects & Between-Subjects Post-Hoc, Robust SE HC0-HC4, Friedman + Conover
 */

import { trace } from "../../core/math/linalg.js";
import {
  studentTPValueTwoTailed,
  studentTQuantile,
  fPValue,
  fQuantile
} from "../../core/math/distributions.js";

import {
  EPS,
  mean,
  sampleSD,
  sampleVariance,
  sortUniqueValues,
  fitMultivariateQR,
  computeObservedPower,
  computeMultivariateTests,
  buildDesignMatrix,
  computeTermHypotheses,
  buildEMMVector,
  computeRobustSE
} from "./glmCore.js";

import {
  studentizedRangePValue,
  studentizedRangeQuantile,
  shapiroWilkTest,
  computeLeveneTest,
  computeBoxMTest,
  computePearsonCorrelation
} from "./glmDiagnostics.js";

import {
  buildProfilePlotSVG,
  buildQQPlotSVG
} from "./glmPlots.js";

import {
  buildWithinStructure,
  buildDoublyMultivariateM,
  congruenceTransform,
  extractMeasureBlock,
  computeAveragedMultivariateSSCP,
  quadForm,
  computeMauchlyAndEpsilons,
  computeFriedmanTest
} from "./rmCore.js";

import {
  getDefaultRMCustomConfig,
  buildCellDescriptors,
  renameRMVariable,
  syncRMWithVariables,
  renderRMCustomPanel
} from "./rmPanel.js";

function buildWithinMeanWeights(wsFactors, cellPredicate) {
  const weights = [];
  if (wsFactors.length === 1) {
    const k1 = wsFactors[0].levels.length;
    for (let i1 = 0; i1 < k1; i1++) {
      weights.push(cellPredicate(i1, 0) ? 1 : 0);
    }
  } else {
    const k1 = wsFactors[0].levels.length;
    const k2 = wsFactors[1].levels.length;
    for (let i1 = 0; i1 < k1; i1++) {
      for (let i2 = 0; i2 < k2; i2++) {
        weights.push(cellPredicate(i1, i2) ? 1 : 0);
      }
    }
  }
  const sum = weights.reduce((a, b) => a + b, 0);
  return sum > 0 ? weights.map(w => w / sum) : weights;
}

const CONTRAST_LABELS_MAP = {
  polynomial: "Polynomial (SPSS default)",
  difference: "Difference (Reverse Helmert)",
  helmert: "Helmert",
  repeated: "Repeated (Adjacent levels)",
  simple_last: "Simple (vs. Last level)",
  simple_first: "Simple (vs. First level)"
};

export default {
  meta: {
    id: "rm-anova-manova",
    name: "Repeated Measures ANOVA & MANOVA",
    subtitle: "Define within-subjects factor(s) & measure(s), assign cells, and run RM-ANOVA, RM-MANOVA, RM-ANCOVA, or RM-MANCOVA.",
    category: "hypothesis",
    engine: "js-sync",
    requiresData: true,
    version: "1.1.0",
    customPanel: true
  },

  slots: [],

  getDefaultCustomConfig: getDefaultRMCustomConfig,
  renderCustomPanel: renderRMCustomPanel,
  onVariableRenamed: renameRMVariable,
  onDataMutated: syncRMWithVariables,

  options: [
    {
      group: "Model",
      collapsed: false,
      items: [
        {
          id: "includeIntercept",
          type: "checkbox",
          label: "Include intercept in model",
          default: true
        },
        {
          id: "ssType",
          type: "select",
          label: "Sum of squares",
          default: "3",
          options: [
            { value: "3", label: "Type III (Default)" },
            { value: "2", label: "Type II" },
            { value: "1", label: "Type I (Sequential)" }
          ]
        },
        {
          id: "includeBetweenInteractions",
          type: "checkbox",
          label: "Include between-subjects interactions",
          default: true
        }
      ]
    },
    {
      group: "Display & Effect Sizes",
      collapsed: false,
      items: [
        { id: "descriptives", type: "checkbox", label: "Descriptive statistics", default: true },
        { id: "effectSizePartialEta", type: "checkbox", label: "Partial η² (Partial Eta Squared)", default: true },
        { id: "observedPower", type: "checkbox", label: "Observed power", default: false },
        { id: "withinContrasts", type: "checkbox", label: "Within-subjects contrasts", default: false },
        {
          id: "withinContrastType",
          type: "select",
          label: "Contrast type",
          default: "polynomial",
          dependsOn: "withinContrasts",
          options: [
            { value: "polynomial", label: "Polynomial (Default)" },
            { value: "difference", label: "Difference (Reverse Helmert)" },
            { value: "helmert", label: "Helmert" },
            { value: "repeated", label: "Repeated" },
            { value: "simple_last", label: "Simple (Last)" },
            { value: "simple_first", label: "Simple (First)" }
          ]
        },
        { id: "emmeans", type: "checkbox", label: "Estimated Marginal Means (EMMeans)", default: false },
        { id: "parameterEstimates", type: "checkbox", label: "Parameter estimates (SPSS coding)", default: false },
        { id: "robustSE", type: "checkbox", label: "Parameter estimates with robust SE", default: false },
        {
          id: "hcMethod",
          type: "select",
          label: "Robust covariance estimator",
          default: "HC3",
          dependsOn: "robustSE",
          options: [
            { value: "HC0", label: "HC0 (White)" },
            { value: "HC1", label: "HC1 (df-adjusted)" },
            { value: "HC2", label: "HC2 (Leverage-adjusted)" },
            { value: "HC3", label: "HC3 (SPSS Default)" },
            { value: "HC4", label: "HC4 (Cribari-Neto)" }
          ]
        }
      ]
    },
    {
      group: "Assumption Checks",
      collapsed: false,
      items: [
        { id: "sphericityTests", type: "checkbox", label: "Mauchly's test of sphericity", default: true },
        { id: "homogeneityTests", type: "checkbox", label: "Homogeneity tests (Box's M & Levene's)", default: true },
        { id: "residualNormality", type: "checkbox", label: "Residual normality (Shapiro-Wilk)", default: false }
      ]
    },
    {
      group: "Post-Hoc Comparisons",
      collapsed: true,
      items: [
        { id: "runWithinPostHoc", type: "checkbox", label: "Within-subjects pairwise comparisons", default: false },
        {
          id: "withinAdjust",
          type: "select",
          label: "Within p-value adjustment",
          default: "bonferroni",
          dependsOn: "runWithinPostHoc",
          options: [
            { value: "bonferroni", label: "Bonferroni (SPSS default)" },
            { value: "sidak", label: "Šidák" },
            { value: "holm", label: "Holm (JASP default)" },
            { value: "lsd", label: "LSD (Unadjusted)" }
          ]
        },
        { id: "runBetweenPostHoc", type: "checkbox", label: "Between-subjects Post-Hoc comparisons", default: false },
        {
          id: "betweenBasis",
          type: "select",
          label: "Between comparison basis",
          default: "observed",
          dependsOn: "runBetweenPostHoc",
          options: [
            { value: "observed", label: "Observed / WLS means (SPSS)" },
            { value: "emmeans", label: "Estimated Marginal Means (JASP)" }
          ]
        },
        { id: "bphTukey", type: "checkbox", label: "Tukey HSD", default: true, dependsOn: "runBetweenPostHoc" },
        { id: "bphBonferroni", type: "checkbox", label: "Bonferroni", default: false, dependsOn: "runBetweenPostHoc" },
        { id: "bphSidak", type: "checkbox", label: "Šidák", default: false, dependsOn: "runBetweenPostHoc" },
        { id: "bphHolm", type: "checkbox", label: "Holm", default: false, dependsOn: "runBetweenPostHoc" },
        { id: "bphGamesHowell", type: "checkbox", label: "Games-Howell (Unequal variances)", default: false, dependsOn: "runBetweenPostHoc" },
        { id: "bphScheffe", type: "checkbox", label: "Scheffé", default: false, dependsOn: "runBetweenPostHoc" },
        { id: "bphLsd", type: "checkbox", label: "Fisher's LSD (Unadjusted)", default: false, dependsOn: "runBetweenPostHoc" }
      ]
    },
    {
      group: "Non-Parametric Alternative",
      collapsed: true,
      items: [
        { id: "friedmanTest", type: "checkbox", label: "Friedman test & Conover Post-Hoc (1-way within)", default: false }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        { id: "plotProfile", type: "checkbox", label: "Marginal Means Profile plot", default: false },
        { id: "plotQQ", type: "checkbox", label: "Q-Q plot of standardized residuals", default: false }
      ]
    },
    {
      group: "Confidence Interval",
      collapsed: true,
      items: [
        { id: "ciLevel", type: "number", label: "Confidence interval (%)", default: 95, min: 50, max: 99.9 }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const custom = config.custom || getDefaultRMCustomConfig();
    const descriptors = buildCellDescriptors(custom);

    if (!Array.isArray(custom.wsFactors) || custom.wsFactors.length < 1) {
      errors.push("At least one Within-Subjects Factor must be defined.");
      return { valid: false, errors, warnings };
    }
    for (const f of custom.wsFactors) {
      if (!Array.isArray(f.levels) || f.levels.length < 2) {
        errors.push(`Within-Subjects Factor "${f.name}" must have at least 2 levels.`);
      }
    }

    const cellVars = [];
    const missingCells = [];
    for (const d of descriptors) {
      const vn = custom.cells?.[d.key];
      if (!vn) missingCells.push(d.shortLabel);
      else cellVars.push(vn);
    }
    if (missingCells.length > 0) {
      const preview = missingCells.slice(0, 4).join(", ") + (missingCells.length > 4 ? ` (+${missingCells.length - 4} more)` : "");
      errors.push(`Please assign scale variables to all Within-Subjects cells. Empty: ${preview}.`);
    }

    const betweenVars = custom.betweenFactors || [];
    const covVars = custom.covariates || [];
    const wlsVar = custom.wlsWeight || null;
    const includeIntercept = config.options?.includeIntercept !== false;

    if (!includeIntercept && betweenVars.length === 0 && covVars.length === 0) {
      errors.push("A model without an intercept requires at least one Between-Subjects Factor or Covariate.");
    }

    const allAssigned = [...cellVars, ...betweenVars, ...covVars, ...(wlsVar ? [wlsVar] : [])];
    const seen = new Set();
    for (const v of allAssigned) {
      if (seen.has(v)) {
        errors.push(`Variable "${v}" cannot be assigned to multiple cells or roles simultaneously.`);
        break;
      }
      seen.add(v);
    }

    if (errors.length > 0) return { valid: false, errors, warnings };

    const mat = dataContext.getMatrix(allAssigned, { missing: "listwise" });
    if (mat.nUsed < 3) {
      errors.push("Insufficient valid observations after listwise deletion (minimum N = 3).");
      return { valid: false, errors, warnings };
    }

    const cellEnd = cellVars.length;
    const betEnd = cellEnd + betweenVars.length;
    const covEnd = betEnd + covVars.length;

    let validRows = mat.rows;
    let nonPosWeights = 0;
    if (wlsVar) {
      const kept = [];
      for (let r = 0; r < mat.nUsed; r++) {
        const w = Number(mat.rows[r][covEnd]);
        if (!Number.isFinite(w)) {
          errors.push(`WLS Weight variable "${wlsVar}" must contain valid numeric values.`);
          break;
        }
        if (w > 0) kept.push(mat.rows[r]);
        else nonPosWeights++;
      }
      validRows = kept;
      if (nonPosWeights > 0) {
        warnings.push(`${nonPosWeights} case(s) with non-positive WLS weight (≤ 0) will be excluded.`);
      }
      if (validRows.length < 3) {
        errors.push("Insufficient valid observations with positive WLS weights (minimum N = 3).");
        return { valid: false, errors, warnings };
      }
    }

    for (let c = 0; c < cellEnd; c++) {
      for (let r = 0; r < validRows.length; r++) {
        if (!Number.isFinite(Number(validRows[r][c]))) {
          errors.push(`Repeated measure variable "${cellVars[c]}" must contain valid numeric values.`);
          break;
        }
      }
    }
    for (let c = 0; c < covVars.length; c++) {
      const idx = betEnd + c;
      for (let r = 0; r < validRows.length; r++) {
        if (!Number.isFinite(Number(validRows[r][idx]))) {
          errors.push(`Covariate "${covVars[c]}" must contain valid numeric values.`);
          break;
        }
      }
    }

    let totalBetweenParams = 0;
    for (let f = 0; f < betweenVars.length; f++) {
      const colIdx = cellEnd + f;
      const uniq = sortUniqueValues(validRows.map(row => row[colIdx]));
      if (uniq.length < 2) {
        errors.push(`Between-Subjects Factor "${betweenVars[f]}" must have at least 2 distinct levels in valid observations.`);
      } else if (uniq.length > 30) {
        errors.push(`Between-Subjects Factor "${betweenVars[f]}" has ${uniq.length} levels (maximum supported is 30).`);
      }
      totalBetweenParams += Math.max(0, uniq.length - 1);
    }

    const minNeeded = (includeIntercept ? 1 : 0) + covVars.length + totalBetweenParams;
    if (validRows.length <= minNeeded) {
      errors.push("Not enough valid observations to estimate model parameters (error df <= 0).");
    }

    if (mat.nExcluded > 0) {
      warnings.push(`${mat.nExcluded} case(s) excluded via listwise deletion due to missing values.`);
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config) {
    const custom = config.custom || getDefaultRMCustomConfig();
    const opts = config.options || {};
    const wsFactors = custom.wsFactors;
    const measures = custom.measures;
    const nMeasures = measures.length;
    const descriptors = buildCellDescriptors(custom);
    const cellVars = descriptors.map(d => custom.cells[d.key]);
    const betweenVars = custom.betweenFactors || [];
    const covVars = custom.covariates || [];
    const wlsVar = custom.wlsWeight || null;

    const includeIntercept = opts.includeIntercept !== false;
    const ssType = String(opts.ssType || "3");
    const ssLabel = ssType === "3" ? "Type III" : (ssType === "2" ? "Type II" : "Type I");
    const includeBetweenInteractions = opts.includeBetweenInteractions !== false;
    const contrastType = String(opts.withinContrastType || "polynomial");
    const ciLevel = Math.min(99.9, Math.max(50, Number(opts.ciLevel ?? 95)));
    const alpha = 1 - ciLevel / 100;
    const ciTag = `${ciLevel}% CI`;
    const hcMethod = String(opts.hcMethod || "HC3");

    const isMultivariate = nMeasures > 1;
    const hasCovariates = covVars.length > 0;
    const hasBetween = betweenVars.length > 0;

    let modelKind = "Repeated Measures ANOVA";
    if (isMultivariate && hasCovariates) modelKind = "Repeated Measures MANCOVA";
    else if (isMultivariate) modelKind = "Repeated Measures MANOVA";
    else if (hasCovariates) modelKind = "Repeated Measures ANCOVA";

    const allAssigned = [...cellVars, ...betweenVars, ...covVars, ...(wlsVar ? [wlsVar] : [])];
    const mat = dataContext.getMatrix(allAssigned, { missing: "listwise" });
    const cellEnd = cellVars.length;
    const betEnd = cellEnd + betweenVars.length;
    const covEnd = betEnd + covVars.length;

    let rows = mat.rows;
    let nonPosExcluded = 0;
    let weights = null;
    let sqrtW = null;

    if (wlsVar) {
      const kept = [];
      const wList = [];
      for (let r = 0; r < mat.nUsed; r++) {
        const w = Number(mat.rows[r][covEnd]);
        if (Number.isFinite(w) && w > 0) {
          kept.push(mat.rows[r]);
          wList.push(w);
        } else {
          nonPosExcluded++;
        }
      }
      rows = kept;
      weights = wList;
      sqrtW = wList.map(w => Math.sqrt(w));
    }

    const n = rows.length;
    const nExcludedTotal = mat.nExcluded + nonPosExcluded;
    const wSum = weights ? weights.reduce((a, b) => a + b, 0) : n;

    const Ymat = Array.from({ length: n }, (_, r) =>
      Array.from({ length: cellEnd }, (_, c) => Number(rows[r][c]))
    );
    const yCols = cellVars.map((_, c) => Ymat.map(row => row[c]));

    const covData = covVars.map((_, c) => rows.map(row => Number(row[betEnd + c])));
    const covMeans = covData.map(arr => {
      if (!weights) return mean(arr);
      let s = 0;
      for (let i = 0; i < n; i++) s += weights[i] * arr[i];
      return s / wSum;
    });

    const betweenMeta = [];
    const betweenColData = [];
    for (let f = 0; f < betweenVars.length; f++) {
      const fName = betweenVars[f];
      const rawCol = rows.map(row => row[cellEnd + f]);
      const uniq = sortUniqueValues(rawCol).map(item => ({
        key: item.key,
        raw: item.raw,
        label: String(dataContext.formatValueLabel(fName, item.raw))
      }));
      betweenMeta.push({ name: fName, levels: uniq });
      betweenColData.push(rawCol.map(v => String(v)));
    }

    const betweenCellKeys = hasBetween
      ? Array.from({ length: n }, (_, r) => betweenColData.map(col => col[r]).join("||"))
      : Array.from({ length: n }, () => "__ALL__");

    const design = buildDesignMatrix({
      n,
      covVars,
      covData,
      factorsMeta: betweenMeta,
      factorColData: betweenColData,
      includeIntercept,
      includeInteractions: includeBetweenInteractions,
      coding: "effects"
    });
    const fullFit = fitMultivariateQR(design.X, Ymat, sqrtW);

    const wsStruct = buildWithinStructure(wsFactors, contrastType);
    const K = wsStruct.K;

    const subtitleParts = [`${ssLabel} Sum of Squares`, includeIntercept ? "With Intercept" : "No Intercept"];
    if (wlsVar) subtitleParts.push(`WLS Weight: ${wlsVar}`);
    subtitleParts.push(`N = ${n}`);

    const blocks = [];

    if (fullFit.dfError < 1) {
      blocks.push({
        id: "notice_df_error",
        type: "notice",
        level: "error",
        message: `Error degrees of freedom is ${fullFit.dfError}. Reduce between-subjects interactions or covariates, or provide more observations.`
      });
      return {
        title: modelKind,
        subtitle: subtitleParts.join(" | "),
        meta: { nUsed: n, nExcluded: nExcludedTotal },
        blocks
      };
    }

    if (wlsVar) {
      blocks.push({
        id: "notice_wls",
        type: "notice",
        level: "info",
        message: `Weighted Least Squares (WLS) estimation weighted by "${wlsVar}" (N = ${n}${nonPosExcluded > 0 ? `, ${nonPosExcluded} case(s) with weight ≤ 0 excluded` : ""}).`
      });
    }

    // ------------------------------------------------------------------------
    // 1. WITHIN-SUBJECTS FACTORS & BETWEEN-SUBJECTS FACTORS DESIGN TABLES
    // ------------------------------------------------------------------------
    const wsTableCols = [];
    if (isMultivariate) wsTableCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
    wsFactors.forEach((f, idx) => {
      wsTableCols.push({ key: `wf_${idx}`, label: f.name, align: "left", format: "text" });
    });
    wsTableCols.push({ key: "varName", label: "Dependent Variable", align: "left", format: "text" });

    const wsTableRows = descriptors.map((d, idx) => {
      const row = { varName: cellVars[idx] };
      if (isMultivariate) row.measure = (idx % K === 0) ? d.measureName : "";
      d.levelLabels.forEach((lbl, fIdx) => { row[`wf_${fIdx}`] = lbl; });
      return row;
    });

    blocks.push({
      id: "tbl_ws_factors",
      type: "table",
      title: "Within-Subjects Factors",
      columns: wsTableCols,
      rows: wsTableRows,
      footnotes: nExcludedTotal > 0 ? [`Note. Listwise N = ${n} (${nExcludedTotal} case(s) excluded).`] : []
    });

    if (hasBetween) {
      const bfRows = [];
      for (let f = 0; f < betweenMeta.length; f++) {
        const info = betweenMeta[f];
        const col = betweenColData[f];
        const counts = new Map();
        for (const v of col) counts.set(v, (counts.get(v) || 0) + 1);
        info.levels.forEach((lvl, idx) => {
          bfRows.push({ factor: idx === 0 ? info.name : "", level: lvl.label, n: counts.get(lvl.key) || 0 });
        });
      }
      blocks.push({
        id: "tbl_bs_factors",
        type: "table",
        title: "Between-Subjects Factors",
        columns: [
          { key: "factor", label: "Factor", align: "left", format: "text" },
          { key: "level", label: "Level", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" }
        ],
        rows: bfRows,
        footnotes: []
      });
    }

    // ------------------------------------------------------------------------
    // 2. DESCRIPTIVE STATISTICS (SUPPORTS WLS WEIGHTS)
    // ------------------------------------------------------------------------
    if (opts.descriptives) {
      const calcMeanSD = (indices, yv) => {
        const cnt = indices.length;
        if (cnt === 0) return { m: null, sd: null, n: 0 };
        if (!weights) {
          const vals = indices.map(i => yv[i]);
          return { m: mean(vals), sd: cnt > 1 ? sampleSD(vals) : null, n: cnt };
        }
        let sw = 0, swy = 0;
        for (const i of indices) {
          sw += weights[i];
          swy += weights[i] * yv[i];
        }
        const wm = sw > EPS ? swy / sw : NaN;
        let wss = 0;
        for (const i of indices) {
          const d = yv[i] - wm;
          wss += weights[i] * d * d;
        }
        return { m: wm, sd: cnt > 1 ? Math.sqrt(Math.max(0, wss / (cnt - 1))) : null, n: cnt };
      };

      const descCols = [{ key: "dv", label: "Dependent Variable", align: "left", format: "text" }];
      betweenMeta.forEach((fm, idx) => {
        descCols.push({ key: `bf_${idx}`, label: fm.name, align: "left", format: "text" });
      });
      descCols.push(
        { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
        { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
        { key: "n", label: "N", align: "right", format: "integer" }
      );

      const allIdx = Array.from({ length: n }, (_, i) => i);
      const descRows = [];
      for (let cIdx = 0; cIdx < cellVars.length; cIdx++) {
        const yv = yCols[cIdx];
        const dvLabel = cellVars[cIdx];
        if (hasBetween) {
          const cellMap = new Map();
          for (let r = 0; r < n; r++) {
            const k = betweenCellKeys[r];
            if (!cellMap.has(k)) {
              const labels = betweenMeta.map((fm, f) => {
                const found = fm.levels.find(lv => lv.key === betweenColData[f][r]);
                return found ? found.label : betweenColData[f][r];
              });
              const orderKey = betweenMeta.map((fm, f) => {
                const idx = fm.levels.findIndex(lv => lv.key === betweenColData[f][r]);
                return String(idx).padStart(4, "0");
              }).join("_");
              cellMap.set(k, { labels, orderKey, indices: [] });
            }
            cellMap.get(k).indices.push(r);
          }
          const sortedCells = Array.from(cellMap.values()).sort((a, b) => a.orderKey.localeCompare(b.orderKey));
          sortedCells.forEach((cell, idx) => {
            const st = calcMeanSD(cell.indices, yv);
            const row = { dv: idx === 0 ? dvLabel : "" };
            cell.labels.forEach((lbl, f) => { row[`bf_${f}`] = lbl; });
            row.mean = st.m;
            row.sd = st.sd;
            row.n = st.n;
            descRows.push(row);
          });
          const totSt = calcMeanSD(allIdx, yv);
          const totRow = { dv: "" };
          betweenMeta.forEach((_, f) => { totRow[`bf_${f}`] = f === 0 ? "Total" : ""; });
          totRow.mean = totSt.m;
          totRow.sd = totSt.sd;
          totRow.n = totSt.n;
          descRows.push(totRow);
        } else {
          const st = calcMeanSD(allIdx, yv);
          descRows.push({ dv: dvLabel, mean: st.m, sd: st.sd, n: st.n });
        }
      }

      blocks.push({
        id: "tbl_rm_descriptives",
        type: "table",
        title: "Descriptive Statistics",
        columns: descCols,
        rows: descRows,
        footnotes: wlsVar
          ? [`Note. Weighted Least Squares descriptive statistics weighted by "${wlsVar}" (SPSS GLM specification).`]
          : []
      });
    }

    // ------------------------------------------------------------------------
    // 3. PEARSON CORRELATIONS (COVARIATES VS. REPEATED MEASURES)
    // ------------------------------------------------------------------------
    if (hasCovariates) {
      const covCorrRows = [];
      for (let c = 0; c < covVars.length; c++) {
        for (let yIdx = 0; yIdx < cellVars.length; yIdx++) {
          const res = computePearsonCorrelation(covData[c], yCols[yIdx]);
          covCorrRows.push({
            cov: yIdx === 0 ? covVars[c] : "",
            dv: cellVars[yIdx],
            r: res.r,
            t: Number.isFinite(res.t) ? res.t : null,
            df: res.df,
            p: res.p,
            n: res.n
          });
        }
      }
      blocks.push({
        id: "tbl_rm_corr_cov",
        type: "table",
        title: "Pearson Correlations (Covariates vs. Repeated Measures)",
        columns: [
          { key: "cov", label: "Covariate", align: "left", format: "text" },
          { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
          { key: "r", label: "Pearson's r", align: "right", format: "number", decimals: 3 },
          { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "n", label: "N", align: "right", format: "integer" }
        ],
        rows: covCorrRows,
        footnotes: ["Note. Two-tailed Pearson correlations on listwise valid cases."]
      });
    }

    // ------------------------------------------------------------------------
    // 4. ASSUMPTION CHECKS: BOX'S M, LEVENE'S, SHAPIRO-WILK
    // ------------------------------------------------------------------------
    if (opts.homogeneityTests && hasBetween) {
      const boxRes = computeBoxMTest(Ymat, betweenCellKeys, weights);
      if (boxRes.ok) {
        blocks.push({
          id: "tbl_rm_box_m",
          type: "table",
          title: "Box's Test of Equality of Covariance Matrices",
          columns: [
            { key: "m", label: "Box's M", align: "right", format: "number", decimals: 3 },
            { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
            { key: "df1", label: "df1", align: "right", format: "integer" },
            { key: "df2", label: "df2", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: [{ m: boxRes.M, f: boxRes.F, df1: boxRes.df1, df2: boxRes.df2, p: boxRes.p }],
          footnotes: [
            wlsVar
              ? `Note. WLS-weighted Box's M test across between-subjects cells using "${wlsVar}".`
              : "Note. Tests the null hypothesis that the observed covariance matrices of the dependent variables are equal across groups."
          ]
        });
      } else {
        blocks.push({ id: "notice_rm_box_m", type: "notice", level: "warning", message: boxRes.reason });
      }

      const isFullBetweenUnweightedNoCov =
        !hasCovariates && !wlsVar && (betweenMeta.length === 1 || includeBetweenInteractions);

      const levRows = [];
      for (let cIdx = 0; cIdx < cellVars.length; cIdx++) {
        const lev = isFullBetweenUnweightedNoCov
          ? computeLeveneTest(yCols[cIdx], betweenCellKeys, { isResidual: false })
          : computeLeveneTest(fullFit.weightedResiduals.map(row => row[cIdx]), betweenCellKeys, { isResidual: true });
        if (lev) {
          levRows.push({
            dv: cellVars[cIdx],
            basis: "Based on Mean",
            f: lev.basedOnMean.F,
            df1: lev.basedOnMean.df1,
            df2: lev.basedOnMean.df2,
            p: lev.basedOnMean.p
          });
          if (lev.basedOnMedian) {
            levRows.push({
              dv: "",
              basis: "Based on Median",
              f: lev.basedOnMedian.F,
              df1: lev.basedOnMedian.df1,
              df2: lev.basedOnMedian.df2,
              p: lev.basedOnMedian.p
            });
          }
        }
      }
      if (levRows.length > 0) {
        blocks.push({
          id: "tbl_rm_levene",
          type: "table",
          title: "Levene's Test of Equality of Error Variances",
          columns: [
            { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
            { key: "basis", label: "Basis", align: "left", format: "text" },
            { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
            { key: "df1", label: "df1", align: "right", format: "integer" },
            { key: "df2", label: "df2", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: levRows,
          footnotes: [
            isFullBetweenUnweightedNoCov
              ? "Note. Tests the null hypothesis that the error variance of each repeated variable is equal across groups."
              : "Note. Computed via one-way ANOVA on absolute model residuals across between-subjects design cells (SPSS GLM specification)."
          ]
        });
      }
    }

    if (opts.residualNormality) {
      const swRows = cellVars.map((vn, idx) => {
        const residVec = fullFit.weightedResiduals.map(row => row[idx]);
        const sw = shapiroWilkTest(residVec);
        return { dv: vn, w: sw.W, n, p: sw.p };
      });
      blocks.push({
        id: "tbl_rm_shapiro",
        type: "table",
        title: "Test of Normality of Residuals (Shapiro-Wilk)",
        columns: [
          { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
          { key: "w", label: "W", align: "right", format: "number", decimals: 3 },
          { key: "n", label: "N", align: "right", format: "integer" },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: swRows,
        footnotes: [
          n > 5000
            ? "Note. Shapiro-Wilk test is defined for 3 ≤ N ≤ 5000."
            : "Note. Royston (1995) AS R94 algorithm applied to model residuals."
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 5. BETWEEN-SUBJECTS HYPOTHESIS MATRICES (TYPE I / II / III)
    // ------------------------------------------------------------------------
    const termHyps = computeTermHypotheses(fullFit.Xw, fullFit.Yw, design.terms, fullFit, ssType);

    // ------------------------------------------------------------------------
    // 6. MULTIVARIATE TESTS (CONSOLIDATED SPSS FORMAT: BETWEEN + DOUBLY WITHIN)
    // ------------------------------------------------------------------------
    const mvarRows = [];

    // 6a. Between-Subjects Multivariate (only for RM-MANOVA / RM-MANCOVA)
    if (isMultivariate) {
      const M_bet = buildDoublyMultivariateM(wsStruct.betweenM, nMeasures);
      const E_bet = congruenceTransform(M_bet, fullFit.E);
      let firstBet = true;

      for (const h of termHyps) {
        if (h.df <= 0) continue;
        const H_bet = congruenceTransform(M_bet, h.H);
        const mStats = computeMultivariateTests(H_bet, E_bet, h.df, fullFit.dfError, alpha);
        if (!mStats) continue;
        mStats.forEach((st, idx) => {
          const row = {
            section: firstBet ? "Between Subjects" : "",
            effect: idx === 0 ? h.term.name : "",
            stat: st.stat,
            value: st.value,
            f: Number.isFinite(st.f) ? st.f : null,
            df1: st.df1,
            df2: Number.isFinite(st.df2) ? st.df2 : null,
            p: Number.isFinite(st.p) ? st.p : null
          };
          if (opts.effectSizePartialEta) row.etaP = st.etaP;
          if (opts.observedPower) row.power = st.power;
          mvarRows.push(row);
          firstBet = false;
        });
      }
    }

    // 6b. Within-Subjects Doubly Multivariate
    let firstWs = true;
    for (const wEff of wsStruct.effects) {
      const M_dm = buildDoublyMultivariateM(wEff.M, nMeasures);
      const E_w = congruenceTransform(M_dm, fullFit.E);

      for (const h of termHyps) {
        if (h.df <= 0) continue;
        const effLabel = h.term.type === "intercept" ? wEff.name : `${wEff.name} * ${h.term.name}`;
        const H_w = congruenceTransform(M_dm, h.H);
        const mStats = computeMultivariateTests(H_w, E_w, h.df, fullFit.dfError, alpha);
        if (!mStats) continue;
        mStats.forEach((st, idx) => {
          const row = {
            effect: idx === 0 ? effLabel : "",
            stat: st.stat,
            value: st.value,
            f: Number.isFinite(st.f) ? st.f : null,
            df1: st.df1,
            df2: Number.isFinite(st.df2) ? st.df2 : null,
            p: Number.isFinite(st.p) ? st.p : null
          };
          if (isMultivariate) row.section = firstWs ? "Within Subjects" : "";
          if (opts.effectSizePartialEta) row.etaP = st.etaP;
          if (opts.observedPower) row.power = st.power;
          mvarRows.push(row);
          firstWs = false;
        });
      }
    }

    if (mvarRows.length > 0) {
      const mCols = [];
      if (isMultivariate) mCols.push({ key: "section", label: "Design Part", align: "left", format: "text" });
      mCols.push(
        { key: "effect", label: "Effect", align: "left", format: "text" },
        { key: "stat", label: "Test", align: "left", format: "text" },
        { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
        { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
        { key: "df1", label: "Hypothesis df", align: "right", format: "number", decimals: 3 },
        { key: "df2", label: "Error df", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      );
      if (opts.effectSizePartialEta) mCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
      if (opts.observedPower) mCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

      const mNotes = [`Note. Computed using ${ssLabel} SSCP hypothesis matrices. Roy's Largest Root F represents an upper bound on F.`];
      if (opts.observedPower) mNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);

      blocks.push({
        id: "tbl_rm_multivariate",
        type: "table",
        title: "Multivariate Tests",
        columns: mCols,
        rows: mvarRows,
        footnotes: mNotes
      });
    }

    // ------------------------------------------------------------------------
    // 7. MAUCHLY'S TEST OF SPHERICITY (CONSOLIDATED BY EFFECT × MEASURE)
    // ------------------------------------------------------------------------
    const sphericityCache = Array.from({ length: nMeasures }, () => ({}));
    const mauchlyRows = [];

    for (const wEff of wsStruct.effects) {
      for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
        const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
        const E_m = extractMeasureBlock(fullFit.E, mIdx, K);
        const S_E = congruenceTransform(wEff.M, E_m);
        const sp = computeMauchlyAndEpsilons(S_E, fullFit.dfError, wSum);
        sphericityCache[mIdx][wEff.id] = { ...sp, S_E };

        const row = {
          effect: mIdx === 0 ? wEff.name : "",
          w: sp.W,
          chi2: sp.chi2,
          df: sp.df,
          p: sp.p,
          epsGG: sp.epsGG,
          epsHF: sp.epsHF,
          epsLB: sp.epsLB
        };
        if (isMultivariate) row.measure = mName;
        mauchlyRows.push(row);
      }
    }

    if (opts.sphericityTests) {
      const mCols = [{ key: "effect", label: "Within-Subjects Effect", align: "left", format: "text" }];
      if (isMultivariate) mCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
      mCols.push(
        { key: "w", label: "Mauchly's W", align: "right", format: "number", decimals: 3 },
        { key: "chi2", label: "Approx. χ²", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
        { key: "epsGG", label: "Greenhouse-Geisser ε", align: "right", format: "number", decimals: 3 },
        { key: "epsHF", label: "Huynh-Feldt ε", align: "right", format: "number", decimals: 3 },
        { key: "epsLB", label: "Lower-bound ε", align: "right", format: "number", decimals: 3 }
      );

      blocks.push({
        id: "tbl_rm_mauchly",
        type: "table",
        title: "Mauchly's Test of Sphericity",
        columns: mCols,
        rows: mauchlyRows,
        footnotes: [
          "Note. When a within-subjects effect has 2 levels (df = 1), sphericity is assumed by definition (W = 1.000, df = 0). Huynh-Feldt ε follows the IBM SPSS GLM formula."
        ]
      });
    }

    // ------------------------------------------------------------------------
    // 8. TESTS OF WITHIN-SUBJECTS EFFECTS — AVERAGED MULTIVARIATE (RM-MANOVA)
    // ------------------------------------------------------------------------
    if (isMultivariate) {
      const avgMRows = [];
      for (const wEff of wsStruct.effects) {
        const dW = wEff.df;
        const E_avg = computeAveragedMultivariateSSCP(fullFit.E, wEff.M, nMeasures, K);

        for (const h of termHyps) {
          if (h.df <= 0) continue;
          const effLabel = h.term.type === "intercept" ? wEff.name : `${wEff.name} * ${h.term.name}`;
          const H_avg = computeAveragedMultivariateSSCP(h.H, wEff.M, nMeasures, K);
          const mStats = computeMultivariateTests(H_avg, E_avg, h.df * dW, fullFit.dfError * dW, alpha);
          if (!mStats) continue;
          mStats.forEach((st, idx) => {
            const row = {
              effect: idx === 0 ? effLabel : "",
              stat: st.stat,
              value: st.value,
              f: Number.isFinite(st.f) ? st.f : null,
              df1: st.df1,
              df2: Number.isFinite(st.df2) ? st.df2 : null,
              p: Number.isFinite(st.p) ? st.p : null
            };
            if (opts.effectSizePartialEta) row.etaP = st.etaP;
            if (opts.observedPower) row.power = st.power;
            avgMRows.push(row);
          });
        }
      }

      if (avgMRows.length > 0) {
        const avgCols = [
          { key: "effect", label: "Within-Subjects Effect", align: "left", format: "text" },
          { key: "stat", label: "Test", align: "left", format: "text" },
          { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
          { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
          { key: "df1", label: "Hypothesis df", align: "right", format: "number", decimals: 3 },
          { key: "df2", label: "Error df", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ];
        if (opts.effectSizePartialEta) avgCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
        if (opts.observedPower) avgCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

        const avgNotes = [`Note. Averaged multivariate tests (assuming sphericity across repeated levels) using ${ssLabel} SSCP matrices (SPSS GLM specification).`];
        if (opts.observedPower) avgNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);

        blocks.push({
          id: "tbl_rm_within_mvar_avg",
          type: "table",
          title: "Tests of Within-Subjects Effects — Multivariate (Averaged)",
          columns: avgCols,
          rows: avgMRows,
          footnotes: avgNotes
        });
      }
    }

    // ------------------------------------------------------------------------
    // 9. TESTS OF WITHIN-SUBJECTS EFFECTS — UNIVARIATE (CONSOLIDATED BY SOURCE × MEASURE)
    // ------------------------------------------------------------------------
    const wsUniRows = [];
    for (const wEff of wsStruct.effects) {
      const dW = wEff.df;

      for (const h of termHyps) {
        if (h.df <= 0) continue;
        const srcName = h.term.type === "intercept" ? wEff.name : `${wEff.name} * ${h.term.name}`;
        let firstSrc = true;

        for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
          const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
          const sp = sphericityCache[mIdx][wEff.id];
          const ssErr = Math.max(0, trace(sp.S_E));
          const H_m = extractMeasureBlock(h.H, mIdx, K);
          const S_H = congruenceTransform(wEff.M, H_m);
          const ssH = Math.max(0, trace(S_H));

          const corrections = [
            { name: "Sphericity Assumed", eps: 1.0 },
            { name: "Greenhouse-Geisser", eps: sp.epsGG },
            { name: "Huynh-Feldt", eps: sp.epsHF },
            { name: "Lower-bound", eps: sp.epsLB }
          ];

          corrections.forEach((corr, cIdx) => {
            const df1 = h.df * dW * corr.eps;
            const df2 = fullFit.dfError * dW * corr.eps;
            const ms1 = df1 > EPS ? ssH / df1 : null;
            const ms2 = df2 > EPS ? ssErr / df2 : null;
            const fVal = (ms1 !== null && ms2 !== null && ms2 > EPS) ? ms1 / ms2 : null;
            const pVal = fVal !== null ? fPValue(fVal, df1, df2) : null;
            const row = {
              source: firstSrc ? srcName : "",
              corr: corr.name,
              ss: ssH,
              df: df1,
              ms: ms1,
              f: fVal,
              p: pVal
            };
            if (isMultivariate) row.measure = cIdx === 0 ? mName : "";
            if (opts.effectSizePartialEta) row.etaP = (ssH + ssErr) > EPS ? ssH / (ssH + ssErr) : 0;
            if (opts.observedPower) row.power = computeObservedPower(fVal, df1, df2, alpha);
            wsUniRows.push(row);
            firstSrc = false;
          });
        }
      }

      // Error(wEff) rows grouped by Measure
      let firstErr = true;
      for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
        const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
        const sp = sphericityCache[mIdx][wEff.id];
        const ssErr = Math.max(0, trace(sp.S_E));
        const corrections = [
          { name: "Sphericity Assumed", eps: 1.0 },
          { name: "Greenhouse-Geisser", eps: sp.epsGG },
          { name: "Huynh-Feldt", eps: sp.epsHF },
          { name: "Lower-bound", eps: sp.epsLB }
        ];
        corrections.forEach((corr, cIdx) => {
          const df2 = fullFit.dfError * dW * corr.eps;
          const ms2 = df2 > EPS ? ssErr / df2 : null;
          const row = {
            source: firstErr ? `Error (${wEff.name})` : "",
            corr: corr.name,
            ss: ssErr,
            df: df2,
            ms: ms2,
            f: null,
            p: null
          };
          if (isMultivariate) row.measure = cIdx === 0 ? mName : "";
          if (opts.effectSizePartialEta) row.etaP = null;
          if (opts.observedPower) row.power = null;
          wsUniRows.push(row);
          firstErr = false;
        });
      }
    }

    const wsCols = [{ key: "source", label: "Source", align: "left", format: "text" }];
    if (isMultivariate) wsCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
    wsCols.push(
      { key: "corr", label: "Sphericity Correction", align: "left", format: "text" },
      { key: "ss", label: `${ssLabel} Sum of Squares`, align: "right", format: "number", decimals: 3 },
      { key: "df", label: "df", align: "right", format: "number", decimals: 3 },
      { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
      { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    );
    if (opts.effectSizePartialEta) wsCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
    if (opts.observedPower) wsCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

    const wsNotes = [`Note. Univariate within-subjects tests computed using ${ssLabel} Sum of Squares.`];
    if (opts.observedPower) wsNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);

    blocks.push({
      id: "tbl_rm_within_univariate",
      type: "table",
      title: isMultivariate ? "Tests of Within-Subjects Effects — Univariate Tests" : "Tests of Within-Subjects Effects",
      columns: wsCols,
      rows: wsUniRows,
      footnotes: wsNotes
    });

    // ------------------------------------------------------------------------
    // 10. TESTS OF WITHIN-SUBJECTS CONTRASTS (6 SPSS CONTRAST TYPES)
    // ------------------------------------------------------------------------
    if (opts.withinContrasts) {
      const cRows = [];
      for (const wEff of wsStruct.effects) {
        const dW = wEff.df;
        const M_c = wEff.M_contrast;

        for (const h of termHyps) {
          if (h.df <= 0) continue;
          const srcName = h.term.type === "intercept" ? wEff.name : `${wEff.name} * ${h.term.name}`;
          let firstSrc = true;

          for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
            const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
            const H_m = extractMeasureBlock(h.H, mIdx, K);
            const E_m = extractMeasureBlock(fullFit.E, mIdx, K);

            for (let colIdx = 0; colIdx < dW; colIdx++) {
              const mVec = M_c.map(row => row[colIdx]);
              const ssH = Math.max(0, quadForm(mVec, H_m));
              const ssE = Math.max(0, quadForm(mVec, E_m));
              const msH = ssH / h.df;
              const msE = ssE / fullFit.dfError;
              const fVal = msE > EPS ? msH / msE : null;
              const pVal = fVal !== null ? fPValue(fVal, h.df, fullFit.dfError) : null;
              const row = {
                source: firstSrc ? srcName : "",
                contrast: wEff.contrastLabels[colIdx],
                ss: ssH,
                df: h.df,
                ms: msH,
                f: fVal,
                p: pVal
              };
              if (isMultivariate) row.measure = colIdx === 0 ? mName : "";
              if (opts.effectSizePartialEta) row.etaP = (ssH + ssE) > EPS ? ssH / (ssH + ssE) : 0;
              if (opts.observedPower) row.power = computeObservedPower(fVal, h.df, fullFit.dfError, alpha);
              cRows.push(row);
              firstSrc = false;
            }
          }
        }

        // Error rows per contrast
        let firstErr = true;
        for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
          const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
          const E_m = extractMeasureBlock(fullFit.E, mIdx, K);
          for (let colIdx = 0; colIdx < dW; colIdx++) {
            const mVec = M_c.map(row => row[colIdx]);
            const ssE = Math.max(0, quadForm(mVec, E_m));
            const row = {
              source: firstErr ? `Error (${wEff.name})` : "",
              contrast: wEff.contrastLabels[colIdx],
              ss: ssE,
              df: fullFit.dfError,
              ms: ssE / fullFit.dfError,
              f: null,
              p: null
            };
            if (isMultivariate) row.measure = colIdx === 0 ? mName : "";
            if (opts.effectSizePartialEta) row.etaP = null;
            if (opts.observedPower) row.power = null;
            cRows.push(row);
            firstErr = false;
          }
        }
      }

      const cCols = [{ key: "source", label: "Source", align: "left", format: "text" }];
      if (isMultivariate) cCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
      cCols.push(
        { key: "contrast", label: "Contrast", align: "left", format: "text" },
        { key: "ss", label: `${ssLabel} Sum of Squares`, align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
        { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      );
      if (opts.effectSizePartialEta) cCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
      if (opts.observedPower) cCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

      const cNotes = [`Note. Within-subjects contrast specification: ${CONTRAST_LABELS_MAP[contrastType] || contrastType}.`];
      if (opts.observedPower) cNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);

      blocks.push({
        id: "tbl_rm_contrasts",
        type: "table",
        title: "Tests of Within-Subjects Contrasts",
        columns: cCols,
        rows: cRows,
        footnotes: cNotes
      });
    }

    // ------------------------------------------------------------------------
    // 11. TESTS OF BETWEEN-SUBJECTS EFFECTS (EXACT SPSS AVERAGE SCALING)
    // ------------------------------------------------------------------------
    // IBM SPSS GLM Repeated Measures exact specification:
    // - Single Measure (RM-ANOVA/ANCOVA): m0 = 1/sqrt(K) * ones (SS_Between + SS_Within = SS_Total)
    // - Multiple Measures (RM-MANOVA/MANCOVA): a = 1/K * ones (true averaged measure per DV)
    const aAll = new Array(K).fill(1 / K);
    const betTransformVec = isMultivariate ? aAll : wsStruct.betweenM.map(row => row[0]);

    const bRows = [];
    for (const h of termHyps) {
      if (h.df <= 0) continue;
      for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
        const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
        const H_m = extractMeasureBlock(h.H, mIdx, K);
        const E_m = extractMeasureBlock(fullFit.E, mIdx, K);
        const ssH = Math.max(0, quadForm(betTransformVec, H_m));
        const ssErr = Math.max(0, quadForm(betTransformVec, E_m));
        const msH = ssH / h.df;
        const msErr = ssErr / fullFit.dfError;
        const fVal = msErr > EPS ? msH / msErr : null;
        const pVal = fVal !== null ? fPValue(fVal, h.df, fullFit.dfError) : null;
        const row = { source: mIdx === 0 ? h.term.name : "", ss: ssH, df: h.df, ms: msH, f: fVal, p: pVal };
        if (isMultivariate) row.measure = mName;
        if (opts.effectSizePartialEta) row.etaP = (ssH + ssErr) > EPS ? ssH / (ssH + ssErr) : 0;
        if (opts.observedPower) row.power = computeObservedPower(fVal, h.df, fullFit.dfError, alpha);
        bRows.push(row);
      }
    }

    for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
      const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
      const E_m = extractMeasureBlock(fullFit.E, mIdx, K);
      const ssErr = Math.max(0, quadForm(betTransformVec, E_m));
      const row = { source: mIdx === 0 ? "Error" : "", ss: ssErr, df: fullFit.dfError, ms: ssErr / fullFit.dfError, f: null, p: null };
      if (isMultivariate) row.measure = mName;
      if (opts.effectSizePartialEta) row.etaP = null;
      if (opts.observedPower) row.power = null;
      bRows.push(row);
    }

    const bCols = [{ key: "source", label: "Source", align: "left", format: "text" }];
    if (isMultivariate) bCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
    bCols.push(
      { key: "ss", label: `${ssLabel} Sum of Squares`, align: "right", format: "number", decimals: 3 },
      { key: "df", label: "df", align: "right", format: "integer" },
      { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
      { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    );
    if (opts.effectSizePartialEta) bCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
    if (opts.observedPower) bCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

    const bNotes = [
      isMultivariate
        ? "Note. Transformed Variable: Average (1/K mean across repeated levels per measure, matching IBM SPSS GLM Repeated Measures)."
        : "Note. Transformed Variable: Average (1/√K orthonormal scaling, matching IBM SPSS Univariate Repeated Measures)."
    ];
    if (opts.observedPower) bNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);

    blocks.push({
      id: "tbl_rm_between",
      type: "table",
      title: "Tests of Between-Subjects Effects",
      columns: bCols,
      rows: bRows,
      footnotes: bNotes
    });

    // ------------------------------------------------------------------------
    // 12. PARAMETER ESTIMATES (STANDARD & ROBUST HC0-HC4)
    // ------------------------------------------------------------------------
    const tCrit = studentTQuantile(1 - alpha / 2, fullFit.dfError);

    if (opts.parameterEstimates || opts.robustSE) {
      const refDesign = buildDesignMatrix({
        n,
        covVars,
        covData,
        factorsMeta: betweenMeta,
        factorColData: betweenColData,
        includeIntercept,
        includeInteractions: includeBetweenInteractions,
        coding: "reference"
      });
      const refFit = fitMultivariateQR(refDesign.X, Ymat, sqrtW);

      const refLabelsToAppend = [];
      for (let f = 0; f < betweenMeta.length; f++) {
        if (!includeIntercept && f === 0) continue;
        const fInfo = betweenMeta[f];
        refLabelsToAppend.push(`${fInfo.name} [${fInfo.levels[fInfo.levels.length - 1].label}] (Ref.)`);
      }

      if (opts.parameterEstimates) {
        const pRows = [];
        for (let cIdx = 0; cIdx < cellVars.length; cIdx++) {
          const dvName = cellVars[cIdx];
          const msErr = refFit.E[cIdx][cIdx] / refFit.dfError;
          let first = true;

          for (let c = 0; c < refDesign.colNames.length; c++) {
            const dvVal = first ? dvName : "";
            first = false;
            if (refFit.isRedundant[c]) {
              pRows.push({ dv: dvVal, param: refDesign.colNames[c], b: 0, se: null, t: null, p: null, ciLo: null, ciHi: null, etaP: null, power: null });
            } else {
              const b = refFit.B[c][cIdx];
              const se = Math.sqrt(Math.max(0, msErr * refFit.gInvXtX[c][c]));
              const tVal = se > EPS ? b / se : null;
              const pVal = tVal !== null ? studentTPValueTwoTailed(tVal, refFit.dfError) : null;
              const etaP = tVal !== null ? (tVal * tVal) / (tVal * tVal + refFit.dfError) : null;
              const row = { dv: dvVal, param: refDesign.colNames[c], b, se, t: tVal, p: pVal, ciLo: b - tCrit * se, ciHi: b + tCrit * se, etaP };
              if (opts.observedPower) row.power = tVal !== null ? computeObservedPower(tVal * tVal, 1, refFit.dfError, alpha) : null;
              pRows.push(row);
            }
          }
          for (const lbl of refLabelsToAppend) {
            pRows.push({ dv: "", param: lbl, b: 0, se: null, t: null, p: null, ciLo: null, ciHi: null, etaP: null, power: null });
          }
        }

        const pCols = [
          { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
          { key: "param", label: "Parameter", align: "left", format: "text" },
          { key: "b", label: "B", align: "right", format: "number", decimals: 3 },
          { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
          { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 },
          { key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 }
        ];
        if (opts.observedPower) pCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

        blocks.push({
          id: "tbl_rm_params",
          type: "table",
          title: "Parameter Estimates",
          columns: pCols,
          rows: pRows,
          footnotes: refLabelsToAppend.length > 0
            ? ["Note. Reference (indicator) coding with the last between-subjects factor level set to zero (redundant)."]
            : []
        });
      }

      if (opts.robustSE) {
        const rRows = [];
        let anyClamped = false;
        for (let cIdx = 0; cIdx < cellVars.length; cIdx++) {
          const dvName = cellVars[cIdx];
          const { seArr, leverageClamped } = computeRobustSE(refFit, cIdx, hcMethod);
          if (leverageClamped) anyClamped = true;
          let first = true;

          for (let c = 0; c < refDesign.colNames.length; c++) {
            const dvVal = first ? dvName : "";
            first = false;
            if (refFit.isRedundant[c] || seArr[c] === null) {
              rRows.push({ dv: dvVal, param: refDesign.colNames[c], b: 0, se: null, t: null, p: null, ciLo: null, ciHi: null, etaP: null, power: null });
            } else {
              const b = refFit.B[c][cIdx];
              const se = seArr[c];
              const tVal = se > EPS ? b / se : null;
              const pVal = tVal !== null ? studentTPValueTwoTailed(tVal, refFit.dfError) : null;
              const etaP = tVal !== null ? (tVal * tVal) / (tVal * tVal + refFit.dfError) : null;
              const row = { dv: dvVal, param: refDesign.colNames[c], b, se, t: tVal, p: pVal, ciLo: b - tCrit * se, ciHi: b + tCrit * se, etaP };
              if (opts.observedPower) row.power = tVal !== null ? computeObservedPower(tVal * tVal, 1, refFit.dfError, alpha) : null;
              rRows.push(row);
            }
          }
          for (const lbl of refLabelsToAppend) {
            rRows.push({ dv: "", param: lbl, b: 0, se: null, t: null, p: null, ciLo: null, ciHi: null, etaP: null, power: null });
          }
        }

        const rCols = [
          { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
          { key: "param", label: "Parameter", align: "left", format: "text" },
          { key: "b", label: "B", align: "right", format: "number", decimals: 3 },
          { key: "se", label: `Robust SE (${hcMethod})`, align: "right", format: "number", decimals: 3 },
          { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 },
          { key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 }
        ];
        if (opts.observedPower) rCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

        const rNotes = [`Note. Robust standard errors computed using ${hcMethod} estimator (df = ${refFit.dfError}).`];
        if (anyClamped) rNotes.push("Observations with leverage h_ii ≈ 1 were clamped for numerical stability.");

        blocks.push({
          id: "tbl_rm_params_robust",
          type: "table",
          title: `Parameter Estimates with Robust Standard Errors (${hcMethod})`,
          columns: rCols,
          rows: rRows,
          footnotes: rNotes
        });
      }
    }

    // ------------------------------------------------------------------------
    // 13. ESTIMATED MARGINAL MEANS (CONSOLIDATED SPSS FORMAT, FULL INTERACTIONS)
    // ------------------------------------------------------------------------
    const pCols = design.X[0].length;
    const xGrand = buildEMMVector(betweenMeta, covMeans, design.terms, pCols, new Map(), includeIntercept);
    const xGrandQuad = quadForm(xGrand, fullFit.gInvXtX);

    const evalRMContrast = (mIdx, xVec, aVec) => {
      const offset = mIdx * K;
      let est = 0;
      for (let k = 0; k < K; k++) {
        if (aVec[k] === 0) continue;
        let xb = 0;
        for (let j = 0; j < pCols; j++) xb += xVec[j] * fullFit.B[j][offset + k];
        est += xb * aVec[k];
      }
      const E_m = extractMeasureBlock(fullFit.E, mIdx, K);
      const qX = quadForm(xVec, fullFit.gInvXtX);
      const qA = quadForm(aVec, E_m);
      const se = Math.sqrt(Math.max(0, qX * (qA / fullFit.dfError)));
      return { mean: est, se, ciLo: est - tCrit * se, ciHi: est + tCrit * se };
    };

    if (opts.emmeans) {
      const covNote = hasCovariates
        ? `Note. Covariates evaluated at: ${covVars.map((cv, i) => `${cv} = ${covMeans[i].toFixed(3)}`).join(", ")}.`
        : "Note. Unweighted Estimated Marginal Means from the fitted Repeated Measures GLM.";

      // 13a. Grand Mean & Main Effects (Within + Between)
      const emMainRows = [];
      for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
        const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
        let firstM = true;

        const gm = evalRMContrast(mIdx, xGrand, aAll);
        const gmRow = { factor: "Grand Mean", level: "—", mean: gm.mean, se: gm.se, ciLo: gm.ciLo, ciHi: gm.ciHi };
        if (isMultivariate) gmRow.measure = firstM ? mName : "";
        emMainRows.push(gmRow);
        firstM = false;

        wsFactors.forEach((wf, wfIdx) => {
          wf.levels.forEach((lvlLabel, lIdx) => {
            const aVec = buildWithinMeanWeights(wsFactors, (i1, i2) => (wfIdx === 0 ? i1 === lIdx : i2 === lIdx));
            const res = evalRMContrast(mIdx, xGrand, aVec);
            const row = { factor: lIdx === 0 ? wf.name : "", level: lvlLabel, mean: res.mean, se: res.se, ciLo: res.ciLo, ciHi: res.ciHi };
            if (isMultivariate) row.measure = "";
            emMainRows.push(row);
          });
        });

        betweenMeta.forEach((bf, bfIdx) => {
          bf.levels.forEach((lvl, lIdx) => {
            const xVec = buildEMMVector(betweenMeta, covMeans, design.terms, pCols, new Map([[bfIdx, lvl.key]]), includeIntercept);
            const res = evalRMContrast(mIdx, xVec, aAll);
            const row = { factor: lIdx === 0 ? bf.name : "", level: lvl.label, mean: res.mean, se: res.se, ciLo: res.ciLo, ciHi: res.ciHi };
            if (isMultivariate) row.measure = "";
            emMainRows.push(row);
          });
        });
      }

      const emMainCols = [];
      if (isMultivariate) emMainCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
      emMainCols.push(
        { key: "factor", label: "Factor", align: "left", format: "text" },
        { key: "level", label: "Level", align: "left", format: "text" },
        { key: "mean", label: "Marginal Mean", align: "right", format: "number", decimals: 3 },
        { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
        { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
        { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
      );

      blocks.push({
        id: "tbl_rm_emmeans_main",
        type: "table",
        title: "Estimated Marginal Means — Grand Mean & Main Effects",
        columns: emMainCols,
        rows: emMainRows,
        footnotes: [covNote]
      });

      // 13b. 2-Way Between-Subjects Interactions (e.g., Fixed_Factor_1 * Fixed_Factor_2)
      if (includeBetweenInteractions && betweenMeta.length >= 2) {
        for (let bA = 0; bA < betweenMeta.length; bA++) {
          for (let bB = bA + 1; bB < betweenMeta.length; bB++) {
            const infoA = betweenMeta[bA], infoB = betweenMeta[bB];
            const bbRows = [];
            for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
              const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
              let firstM = true;
              for (const lA of infoA.levels) {
                infoB.levels.forEach((lB, jIdx) => {
                  const xVec = buildEMMVector(betweenMeta, covMeans, design.terms, pCols, new Map([[bA, lA.key], [bB, lB.key]]), includeIntercept);
                  const res = evalRMContrast(mIdx, xVec, aAll);
                  const row = { lA: jIdx === 0 ? lA.label : "", lB: lB.label, mean: res.mean, se: res.se, ciLo: res.ciLo, ciHi: res.ciHi };
                  if (isMultivariate) row.measure = firstM ? mName : "";
                  bbRows.push(row);
                  firstM = false;
                });
              }
            }
            const bbCols = [];
            if (isMultivariate) bbCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
            bbCols.push(
              { key: "lA", label: infoA.name, align: "left", format: "text" },
              { key: "lB", label: infoB.name, align: "left", format: "text" },
              { key: "mean", label: "Marginal Mean", align: "right", format: "number", decimals: 3 },
              { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
              { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
              { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
            );
            blocks.push({
              id: `tbl_rm_emmeans_bb_${bA}_${bB}`,
              type: "table",
              title: `Estimated Marginal Means: ${infoA.name} * ${infoB.name}`,
              columns: bbCols,
              rows: bbRows,
              footnotes: [covNote]
            });
          }
        }
      }

      // 13c. Mixed Between × Within 2-Way Interactions (for every Between × every Within)
      if (hasBetween) {
        for (let bfIdx = 0; bfIdx < betweenMeta.length; bfIdx++) {
          const bf = betweenMeta[bfIdx];
          for (let wfIdx = 0; wfIdx < wsFactors.length; wfIdx++) {
            const wf = wsFactors[wfIdx];
            const mixRows = [];
            for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
              const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
              let firstM = true;
              for (const bLvl of bf.levels) {
                const xVec = buildEMMVector(betweenMeta, covMeans, design.terms, pCols, new Map([[bfIdx, bLvl.key]]), includeIntercept);
                wf.levels.forEach((wLvl, wIdx) => {
                  const aVec = buildWithinMeanWeights(wsFactors, (i1, i2) => (wfIdx === 0 ? i1 === wIdx : i2 === wIdx));
                  const res = evalRMContrast(mIdx, xVec, aVec);
                  const row = { bLvl: wIdx === 0 ? bLvl.label : "", wLvl, mean: res.mean, se: res.se, ciLo: res.ciLo, ciHi: res.ciHi };
                  if (isMultivariate) row.measure = firstM ? mName : "";
                  mixRows.push(row);
                  firstM = false;
                });
              }
            }
            const mixCols = [];
            if (isMultivariate) mixCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
            mixCols.push(
              { key: "bLvl", label: bf.name, align: "left", format: "text" },
              { key: "wLvl", label: wf.name, align: "left", format: "text" },
              { key: "mean", label: "Marginal Mean", align: "right", format: "number", decimals: 3 },
              { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
              { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
              { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
            );
            blocks.push({
              id: `tbl_rm_emmeans_bw_${bfIdx}_${wfIdx}`,
              type: "table",
              title: `Estimated Marginal Means: ${bf.name} * ${wf.name}`,
              columns: mixCols,
              rows: mixRows,
              footnotes: [covNote]
            });
          }
        }
      }

      // 13d. Within1 × Within2 Interaction (if 2 within factors)
      if (wsFactors.length === 2) {
        const wf0 = wsFactors[0], wf1 = wsFactors[1];
        const wwRows = [];
        for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
          const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
          let firstM = true;
          wf0.levels.forEach((l1, i1) => {
            wf1.levels.forEach((l2, i2) => {
              const aVec = buildWithinMeanWeights(wsFactors, (r1, r2) => r1 === i1 && r2 === i2);
              const res = evalRMContrast(mIdx, xGrand, aVec);
              const row = { l1: i2 === 0 ? l1 : "", l2, mean: res.mean, se: res.se, ciLo: res.ciLo, ciHi: res.ciHi };
              if (isMultivariate) row.measure = firstM ? mName : "";
              wwRows.push(row);
              firstM = false;
            });
          });
        }
        const wwCols = [];
        if (isMultivariate) wwCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
        wwCols.push(
          { key: "l1", label: wf0.name, align: "left", format: "text" },
          { key: "l2", label: wf1.name, align: "left", format: "text" },
          { key: "mean", label: "Marginal Mean", align: "right", format: "number", decimals: 3 },
          { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
          { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
        );
        blocks.push({
          id: "tbl_rm_emmeans_ww",
          type: "table",
          title: `Estimated Marginal Means: ${wf0.name} * ${wf1.name}`,
          columns: wwCols,
          rows: wwRows,
          footnotes: [covNote]
        });
      }

      // 13e. 3-Way Interaction Between1 × Between2 × Within1 (matching SPSS Table 8)
      if (includeBetweenInteractions && betweenMeta.length >= 2) {
        const bf0 = betweenMeta[0], bf1 = betweenMeta[1], wf0 = wsFactors[0];
        const cellCount = bf0.levels.length * bf1.levels.length * wf0.levels.length;
        if (cellCount <= 80) {
          const triRows = [];
          for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
            const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
            let firstM = true;
            for (const l0 of bf0.levels) {
              let firstL0 = true;
              for (const l1 of bf1.levels) {
                const xVec = buildEMMVector(betweenMeta, covMeans, design.terms, pCols, new Map([[0, l0.key], [1, l1.key]]), includeIntercept);
                wf0.levels.forEach((wLvl, wIdx) => {
                  const aVec = buildWithinMeanWeights(wsFactors, (i1) => i1 === wIdx);
                  const res = evalRMContrast(mIdx, xVec, aVec);
                  const row = {
                    l0: firstL0 ? l0.label : "",
                    l1: wIdx === 0 ? l1.label : "",
                    wLvl,
                    mean: res.mean,
                    se: res.se,
                    ciLo: res.ciLo,
                    ciHi: res.ciHi
                  };
                  if (isMultivariate) row.measure = firstM ? mName : "";
                  triRows.push(row);
                  firstM = false;
                  firstL0 = false;
                });
              }
            }
          }
          const triCols = [];
          if (isMultivariate) triCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
          triCols.push(
            { key: "l0", label: bf0.name, align: "left", format: "text" },
            { key: "l1", label: bf1.name, align: "left", format: "text" },
            { key: "wLvl", label: wf0.name, align: "left", format: "text" },
            { key: "mean", label: "Marginal Mean", align: "right", format: "number", decimals: 3 },
            { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
            { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
          );
          blocks.push({
            id: "tbl_rm_emmeans_3way",
            type: "table",
            title: `Estimated Marginal Means: ${bf0.name} * ${bf1.name} * ${wf0.name}`,
            columns: triCols,
            rows: triRows,
            footnotes: [covNote]
          });
        }
      }
    }

    // ------------------------------------------------------------------------
    // 14. WITHIN-SUBJECTS PAIRWISE COMPARISONS (CONSOLIDATED BY MEASURE)
    // ------------------------------------------------------------------------
    if (opts.runWithinPostHoc) {
      const adjMode = String(opts.withinAdjust || "bonferroni");
      const adjLabel = adjMode === "bonferroni" ? "Bonferroni" : (adjMode === "sidak" ? "Šidák" : (adjMode === "holm" ? "Holm" : "LSD (Unadjusted)"));

      for (let wfIdx = 0; wfIdx < wsFactors.length; wfIdx++) {
        const wf = wsFactors[wfIdx];
        const k = wf.levels.length;
        const nPairs = (k * (k - 1)) / 2;

        const aList = wf.levels.map((_, lIdx) =>
          buildWithinMeanWeights(wsFactors, (i1, i2) => (wfIdx === 0 ? i1 === lIdx : i2 === lIdx))
        );

        let ciMult = tCrit;
        if (adjMode === "bonferroni") ciMult = studentTQuantile(1 - alpha / (2 * nPairs), fullFit.dfError);
        else if (adjMode === "sidak") {
          const aSid = 1 - Math.pow(1 - alpha, 1 / nPairs);
          ciMult = studentTQuantile(1 - aSid / 2, fullFit.dfError);
        }

        const allPairRows = [];
        for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
          const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
          const E_m = extractMeasureBlock(fullFit.E, mIdx, K);
          const offset = mIdx * K;
          const pairs = [];

          for (let i = 0; i < k; i++) {
            for (let j = i + 1; j < k; j++) {
              const cVec = aList[i].map((v, idx) => v - aList[j][idx]);
              let diff = 0;
              for (let r = 0; r < K; r++) {
                if (cVec[r] === 0) continue;
                let xb = 0;
                for (let col = 0; col < pCols; col++) xb += xGrand[col] * fullFit.B[col][offset + r];
                diff += xb * cVec[r];
              }
              const se = Math.sqrt(Math.max(0, xGrandQuad * (quadForm(cVec, E_m) / fullFit.dfError)));
              const tStat = se > EPS ? diff / se : 0;
              const pRaw = studentTPValueTwoTailed(Math.abs(tStat), fullFit.dfError);
              const pBonf = Math.min(1, pRaw * nPairs);
              const pSidak = pRaw <= 0 ? 0 : (pRaw >= 1 ? 1 : 1 - Math.exp(nPairs * Math.log1p(-pRaw)));

              pairs.push({
                lvlI: wf.levels[i],
                lvlJ: wf.levels[j],
                diff,
                se,
                t: tStat,
                df: fullFit.dfError,
                pRaw,
                pAdj: adjMode === "bonferroni" ? pBonf : (adjMode === "sidak" ? pSidak : pRaw),
                ciLo: diff - ciMult * se,
                ciHi: diff + ciMult * se
              });
            }
          }

          if (adjMode === "holm") {
            const order = pairs.map((pr, idx) => ({ idx, p: pr.pRaw })).sort((a, b) => a.p - b.p);
            let runMax = 0;
            for (let rIdx = 0; rIdx < order.length; rIdx++) {
              runMax = Math.max(runMax, Math.min(1, order[rIdx].p * (order.length - rIdx)));
              pairs[order[rIdx].idx].pAdj = runMax;
            }
          }

          pairs.forEach((pr, idx) => {
            if (isMultivariate) pr.measure = idx === 0 ? mName : "";
            allPairRows.push(pr);
          });
        }

        const wphCols = [];
        if (isMultivariate) wphCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
        wphCols.push(
          { key: "lvlI", label: "(I) Level", align: "left", format: "text" },
          { key: "lvlJ", label: "(J) Level", align: "left", format: "text" },
          { key: "diff", label: "Mean Diff. (I-J)", align: "right", format: "number", decimals: 3 },
          { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
          { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
          { key: "df", label: "df", align: "right", format: "integer" },
          { key: "pAdj", label: "p", align: "right", format: "pvalue", decimals: 3 },
          { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
        );

        blocks.push({
          id: `tbl_rm_wph_${wfIdx}`,
          type: "table",
          title: `Pairwise Comparisons (Within-Subjects) — ${wf.name}`,
          columns: wphCols,
          rows: allPairRows,
          footnotes: [
            `Note. Adjustment for multiple comparisons: ${adjLabel}. Based on Estimated Marginal Means (Error df = ${fullFit.dfError}).`
          ]
        });
      }
    }

    // ------------------------------------------------------------------------
    // 15. BETWEEN-SUBJECTS POST-HOC COMPARISONS (CONSOLIDATED BY MEASURE)
    // ------------------------------------------------------------------------
    if (opts.runBetweenPostHoc && hasBetween) {
      const selectedMethods = [];
      if (opts.bphTukey) selectedMethods.push("Tukey HSD");
      if (opts.bphBonferroni) selectedMethods.push("Bonferroni");
      if (opts.bphSidak) selectedMethods.push("Šidák");
      if (opts.bphHolm) selectedMethods.push("Holm");
      if (opts.bphScheffe) selectedMethods.push("Scheffé");
      if (opts.bphLsd) selectedMethods.push("Fisher's LSD");
      if (opts.bphGamesHowell) selectedMethods.push("Games-Howell");

      if (selectedMethods.length > 0) {
        const useObservedBasis = (opts.betweenBasis !== "emmeans") && !hasCovariates;
        const dfError = fullFit.dfError;

        for (let f = 0; f < betweenMeta.length; f++) {
          const info = betweenMeta[f];
          const k = info.levels.length;
          const nPairs = (k * (k - 1)) / 2;

          const xVectors = info.levels.map(lv =>
            buildEMMVector(betweenMeta, covMeans, design.terms, pCols, new Map([[f, lv.key]]), includeIntercept)
          );
          const qCritTukey = opts.bphTukey ? studentizedRangeQuantile(1 - alpha, k, dfError) : null;
          const tCritBonf = opts.bphBonferroni ? studentTQuantile(1 - alpha / (2 * nPairs), dfError) : null;
          const aSid = 1 - Math.pow(1 - alpha, 1 / nPairs);
          const tCritSidak = opts.bphSidak ? studentTQuantile(1 - aSid / 2, dfError) : null;
          const multScheffe = opts.bphScheffe ? Math.sqrt((k - 1) * fQuantile(1 - alpha, k - 1, dfError)) : null;

          const mcRows = [];
          for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
            const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
            const E_m = extractMeasureBlock(fullFit.E, mIdx, K);
            const msAvgError = quadForm(aAll, E_m) / dfError;
            const offset = mIdx * K;

            const yAvg = Array.from({ length: n }, (_, r) => {
              let s = 0;
              for (let kk = 0; kk < K; kk++) s += Ymat[r][offset + kk];
              return s / K;
            });
            const bAvg = Array.from({ length: pCols }, (_, j) => {
              let s = 0;
              for (let kk = 0; kk < K; kk++) s += fullFit.B[j][offset + kk];
              return s / K;
            });

            const rawGroups = info.levels.map(lv => {
              const vals = [];
              let wTot = 0, wyTot = 0;
              for (let r = 0; r < n; r++) {
                if (betweenColData[f][r] === lv.key) {
                  vals.push(yAvg[r]);
                  const w = weights ? weights[r] : 1;
                  wTot += w;
                  wyTot += w * yAvg[r];
                }
              }
              return { vals, wTot, wMean: wTot > EPS ? wyTot / wTot : NaN };
            });

            const basePairs = [];
            for (let i = 0; i < k; i++) {
              for (let j = i + 1; j < k; j++) {
                let diff, se;
                if (useObservedBasis) {
                  diff = rawGroups[i].wMean - rawGroups[j].wMean;
                  se = Math.sqrt(msAvgError * (1 / rawGroups[i].wTot + 1 / rawGroups[j].wTot));
                } else {
                  const cVec = xVectors[i].map((v, idx) => v - xVectors[j][idx]);
                  diff = 0;
                  for (let idx = 0; idx < pCols; idx++) diff += cVec[idx] * bAvg[idx];
                  se = Math.sqrt(Math.max(0, msAvgError * quadForm(cVec, fullFit.gInvXtX)));
                }

                const tStat = se > EPS ? diff / se : 0;
                const qStat = Math.abs(tStat) * Math.SQRT2;
                const fScheffe = (tStat * tStat) / (k - 1);
                const pLsd = studentTPValueTwoTailed(Math.abs(tStat), dfError);
                const pSidak = pLsd <= 0 ? 0 : (pLsd >= 1 ? 1 : 1 - Math.exp(nPairs * Math.log1p(-pLsd)));

                let gh = null;
                if (opts.bphGamesHowell && rawGroups[i].vals.length >= 2 && rawGroups[j].vals.length >= 2) {
                  const gA = rawGroups[i].vals, gB = rawGroups[j].vals;
                  const vA = sampleVariance(gA), vB = sampleVariance(gB);
                  const ghDiff = mean(gA) - mean(gB);
                  const seSq = vA / gA.length + vB / gB.length;
                  const ghSe = Math.sqrt(Math.max(0, seSq));
                  if (ghSe > EPS) {
                    const ghQ = Math.abs(ghDiff / ghSe) * Math.SQRT2;
                    const dfDen = Math.pow(vA / gA.length, 2) / (gA.length - 1) +
                                  Math.pow(vB / gB.length, 2) / (gB.length - 1);
                    const ghDf = dfDen > EPS ? (seSq * seSq) / dfDen : dfError;
                    const ghP = studentizedRangePValue(ghQ, k, ghDf);
                    const ghMargin = (studentizedRangeQuantile(1 - alpha, k, ghDf) / Math.SQRT2) * ghSe;
                    gh = { diff: ghDiff, se: ghSe, q: ghQ, df: ghDf, p: ghP, ciLo: ghDiff - ghMargin, ciHi: ghDiff + ghMargin };
                  }
                }

                basePairs.push({
                  lvlI: info.levels[i].label,
                  lvlJ: info.levels[j].label,
                  diff, se, t: tStat, q: qStat, fScheffe, pLsd,
                  pBonf: Math.min(1, pLsd * nPairs),
                  pSidak,
                  pTukey: opts.bphTukey ? studentizedRangePValue(qStat, k, dfError) : null,
                  pScheffe: opts.bphScheffe ? fPValue(fScheffe, k - 1, dfError) : null,
                  pHolm: pLsd,
                  gh
                });
              }
            }

            if (opts.bphHolm) {
              const order = basePairs.map((p, idx) => ({ idx, p: p.pLsd })).sort((a, b) => a.p - b.p);
              let runMax = 0;
              for (let rIdx = 0; rIdx < order.length; rIdx++) {
                runMax = Math.max(runMax, Math.min(1, order[rIdx].p * (order.length - rIdx)));
                basePairs[order[rIdx].idx].pHolm = runMax;
              }
            }

            let firstM = true;
            for (const method of selectedMethods) {
              basePairs.forEach((pr, idx) => {
                const mLabel = idx === 0 ? method : "";
                let row = null;
                if (method === "Tukey HSD") {
                  const m = (qCritTukey / Math.SQRT2) * pr.se;
                  row = { method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ, diff: pr.diff, se: pr.se, stat: pr.q, df: dfError, p: pr.pTukey, ciLo: pr.diff - m, ciHi: pr.diff + m };
                } else if (method === "Bonferroni") {
                  const m = tCritBonf * pr.se;
                  row = { method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ, diff: pr.diff, se: pr.se, stat: pr.t, df: dfError, p: pr.pBonf, ciLo: pr.diff - m, ciHi: pr.diff + m };
                } else if (method === "Šidák") {
                  const m = tCritSidak * pr.se;
                  row = { method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ, diff: pr.diff, se: pr.se, stat: pr.t, df: dfError, p: pr.pSidak, ciLo: pr.diff - m, ciHi: pr.diff + m };
                } else if (method === "Holm") {
                  const m = tCrit * pr.se;
                  row = { method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ, diff: pr.diff, se: pr.se, stat: pr.t, df: dfError, p: pr.pHolm, ciLo: pr.diff - m, ciHi: pr.diff + m };
                } else if (method === "Scheffé") {
                  const m = multScheffe * pr.se;
                  row = { method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ, diff: pr.diff, se: pr.se, stat: pr.fScheffe, df: dfError, p: pr.pScheffe, ciLo: pr.diff - m, ciHi: pr.diff + m };
                } else if (method === "Fisher's LSD") {
                  const m = tCrit * pr.se;
                  row = { method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ, diff: pr.diff, se: pr.se, stat: pr.t, df: dfError, p: pr.pLsd, ciLo: pr.diff - m, ciHi: pr.diff + m };
                } else if (method === "Games-Howell") {
                  row = {
                    method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ,
                    diff: pr.gh?.diff ?? null, se: pr.gh?.se ?? null,
                    stat: pr.gh?.q ?? null, df: pr.gh?.df ?? null, p: pr.gh?.p ?? null,
                    ciLo: pr.gh?.ciLo ?? null, ciHi: pr.gh?.ciHi ?? null
                  };
                }
                if (row) {
                  if (isMultivariate) row.measure = firstM ? mName : "";
                  mcRows.push(row);
                  firstM = false;
                }
              });
            }
          }

          const bphCols = [];
          if (isMultivariate) bphCols.push({ key: "measure", label: "Measure", align: "left", format: "text" });
          bphCols.push(
            { key: "method", label: "Method", align: "left", format: "text" },
            { key: "lvlI", label: "(I) Level", align: "left", format: "text" },
            { key: "lvlJ", label: "(J) Level", align: "left", format: "text" },
            { key: "diff", label: "Mean Diff. (I-J)", align: "right", format: "number", decimals: 3 },
            { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
            { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "number", decimals: 3 },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
          );

          blocks.push({
            id: `tbl_rm_bph_${f}`,
            type: "table",
            title: `Post-Hoc Comparisons (Between-Subjects) — ${info.name}`,
            columns: bphCols,
            rows: mcRows,
            footnotes: [
              useObservedBasis
                ? `Note. Computed on the average across repeated measures using ${wlsVar ? "WLS-weighted" : "observed"} group means (Error df = ${dfError}).`
                : `Note. Computed on Estimated Marginal Means averaged across repeated measures (Error df = ${dfError}).`
            ]
          });
        }
      }
    }

    // ------------------------------------------------------------------------
    // 16. NON-PARAMETRIC ALTERNATIVE: FRIEDMAN TEST + CONOVER POST-HOC
    // ------------------------------------------------------------------------
    if (opts.friedmanTest) {
      if (wsFactors.length === 1 && !hasCovariates && !wlsVar) {
        const wf = wsFactors[0];
        const friedRows = [];
        for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
          const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
          const offset = mIdx * K;
          const Ysub = Array.from({ length: n }, (_, r) => Ymat[r].slice(offset, offset + K));
          const fr = computeFriedmanTest(Ysub, wf.levels);
          if (!fr) continue;

          friedRows.push({
            measure: isMultivariate ? mName : wf.name,
            chi2: fr.chi2,
            df: fr.df,
            p: fr.p,
            kendallW: fr.kendallW
          });

          blocks.push({
            id: `tbl_rm_conover_${mIdx}`,
            type: "table",
            title: `Conover's Post-Hoc Comparisons (Friedman) — ${isMultivariate ? mName : wf.name}`,
            columns: [
              { key: "lvlI", label: "(I) Level", align: "left", format: "text" },
              { key: "lvlJ", label: "(J) Level", align: "left", format: "text" },
              { key: "rankSumI", label: "Rank Sum (I)", align: "right", format: "number", decimals: 2 },
              { key: "rankSumJ", label: "Rank Sum (J)", align: "right", format: "number", decimals: 2 },
              { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "pRaw", label: "p", align: "right", format: "pvalue", decimals: 3 },
              { key: "pBonf", label: "p (Bonf.)", align: "right", format: "pvalue", decimals: 3 },
              { key: "pHolm", label: "p (Holm)", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: fr.pairs,
            footnotes: ["Note. Conover's test based on within-subject ranks (JASP specification)."]
          });
        }

        if (friedRows.length > 0) {
          const insertPos = blocks.length - friedRows.length;
          blocks.splice(insertPos, 0, {
            id: "tbl_rm_friedman",
            type: "table",
            title: "Friedman Test (Non-Parametric Repeated Measures)",
            columns: [
              { key: "measure", label: isMultivariate ? "Measure" : "Factor", align: "left", format: "text" },
              { key: "chi2", label: "χ²", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
              { key: "kendallW", label: "Kendall's W", align: "right", format: "number", decimals: 3 }
            ],
            rows: friedRows,
            footnotes: [`Note. Adjusted for ties (N = ${n}). Kendall's W indicates concordance effect size.`]
          });
        }
      } else {
        blocks.push({
          id: "notice_friedman_na",
          type: "notice",
          level: "info",
          message: "Friedman test applies only to unweighted 1-factor within-subjects designs without covariates."
        });
      }
    }

    // ------------------------------------------------------------------------
    // 17. PLOTS (MARGINAL MEANS PROFILE PLOT & RESIDUAL Q-Q PLOT)
    // ------------------------------------------------------------------------
    for (let mIdx = 0; mIdx < nMeasures; mIdx++) {
      const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
      const yLabel = isMultivariate ? mName : wsFactors[0].name;

      if (opts.plotProfile) {
        const wf0 = wsFactors[0];
        const factor1Obj = { name: wf0.name, levels: wf0.levels.map(lbl => ({ label: lbl })) };
        let factor2Obj = null;
        let seriesData = [];

        if (hasBetween) {
          const bf0 = betweenMeta[0];
          factor2Obj = { name: bf0.name };
          seriesData = bf0.levels.map(bLvl => {
            const xVec = buildEMMVector(betweenMeta, covMeans, design.terms, pCols, new Map([[0, bLvl.key]]), includeIntercept);
            const pts = wf0.levels.map((_, wIdx) => {
              const aVec = buildWithinMeanWeights(wsFactors, (i1) => i1 === wIdx);
              return evalRMContrast(mIdx, xVec, aVec);
            });
            return { label: bLvl.label, points: pts };
          });
        } else if (wsFactors.length === 2) {
          const wf1 = wsFactors[1];
          factor2Obj = { name: wf1.name };
          seriesData = wf1.levels.map((l2, i2) => {
            const pts = wf0.levels.map((_, i1) => {
              const aVec = buildWithinMeanWeights(wsFactors, (r1, r2) => r1 === i1 && r2 === i2);
              return evalRMContrast(mIdx, xGrand, aVec);
            });
            return { label: l2, points: pts };
          });
        } else {
          const pts = wf0.levels.map((_, wIdx) => {
            const aVec = buildWithinMeanWeights(wsFactors, (i1) => i1 === wIdx);
            return evalRMContrast(mIdx, xGrand, aVec);
          });
          seriesData = [{ label: yLabel, points: pts }];
        }

        blocks.push({
          id: `chart_rm_profile_${mIdx}`,
          type: "chart",
          title: `Profile Plot of Estimated Marginal Means${isMultivariate ? ` — ${mName}` : ""}`,
          renderType: "svg",
          svg: buildProfilePlotSVG({ yLabel, factor1: factor1Obj, factor2: factor2Obj, seriesData, ciLabel: ciTag }),
          footnotes: [
            hasCovariates
              ? `Note. Marginal means evaluated at covariate grand mean(s) with ${ciTag} error bars.`
              : `Note. Error bars represent ${ciTag}.`
          ]
        });
      }

      if (opts.plotQQ) {
        const offset = mIdx * K;
        const stdResAll = [];
        for (let k = 0; k < K; k++) {
          const colIdx = offset + k;
          const see = Math.sqrt(Math.max(EPS, fullFit.E[colIdx][colIdx] / fullFit.dfError));
          for (let r = 0; r < n; r++) stdResAll.push(fullFit.weightedResiduals[r][colIdx] / see);
        }
        blocks.push({
          id: `chart_rm_qq_${mIdx}`,
          type: "chart",
          title: `Q-Q Plot of Standardized Residuals${isMultivariate ? ` — ${mName}` : ""}`,
          renderType: "svg",
          svg: buildQQPlotSVG(stdResAll, isMultivariate ? mName : "Repeated Measures"),
          footnotes: ["Note. Standardized residuals pooled across within-subjects cells."]
        });
      }
    }

    return {
      title: modelKind,
      subtitle: subtitleParts.join(" | "),
      meta: { nUsed: n, nExcluded: nExcludedTotal },
      blocks
    };
  }
};
