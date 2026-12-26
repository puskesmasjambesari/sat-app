/**
 * js/modules/hypothesis/anovaManova.js
 * General Linear Model: ANOVA, MANOVA, ANCOVA & MANCOVA
 * Supports WLS Weight, Intercept/No-Intercept, Type I/II/III SS,
 * Exact Observed Power, HC0-HC4 Robust SE, Heteroskedasticity Tests,
 * Planned Factor Contrasts (K Matrix + Omnibus Univariate/Multivariate),
 * EMMeans (Grand, Main, & 2-Way Interactions), and SPSS/JASP Post-Hoc.
 */

import { transpose, matMul } from "../../core/math/linalg.js";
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
  choleskyDecomp,
  invertLowerTriangular,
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
  computeBartlettSphericity,
  computeModifiedBreuschPagan,
  computeWhiteTest,
  computeWelchAnova,
  computeBrownForsytheAnova,
  computeKruskalWallis,
  computePearsonCorrelation
} from "./glmDiagnostics.js";

import {
  buildProfilePlotSVG,
  buildQQPlotSVG,
  buildResidPredPlotSVG
} from "./glmPlots.js";

const FACTOR_CONTRAST_TITLES = {
  polynomial: "Polynomial",
  deviation_last: "Deviation (Last ref.)",
  deviation_first: "Deviation (First ref.)",
  simple_last: "Simple (Last ref.)",
  simple_first: "Simple (First ref.)",
  difference: "Difference (Reverse Helmert)",
  helmert: "Helmert",
  repeated: "Repeated (Adjacent)"
};

/**
 * Builds (k - 1) x k SPSS GLM contrast matrix C and human-readable labels for a Fixed Factor.
 */
function buildFactorContrastMatrix(levelsMeta, contrastType) {
  const k = levelsMeta.length;
  const lbls = levelsMeta.map(lv => lv.label);
  const rows = [];
  const labels = [];

  if (contrastType === "polynomial") {
    const meanT = (k + 1) / 2;
    const t = Array.from({ length: k }, (_, i) => (i + 1) - meanT);
    const basis = [new Array(k).fill(1 / Math.sqrt(k))];
    for (let deg = 1; deg < k; deg++) {
      const v = t.map(x => Math.pow(x, deg));
      for (let pass = 0; pass < 2; pass++) {
        for (const q of basis) {
          let dot = 0;
          for (let i = 0; i < k; i++) dot += q[i] * v[i];
          for (let i = 0; i < k; i++) v[i] -= dot * q[i];
        }
      }
      let normSq = 0;
      for (let i = 0; i < k; i++) normSq += v[i] * v[i];
      const norm = Math.sqrt(Math.max(EPS, normSq));
      for (let i = 0; i < k; i++) v[i] /= norm;
      if (v[k - 1] < 0) {
        for (let i = 0; i < k; i++) v[i] = -v[i];
      }
      basis.push(v);
      rows.push(v);
      labels.push(deg === 1 ? "Linear" : (deg === 2 ? "Quadratic" : (deg === 3 ? "Cubic" : `Order ${deg}`)));
    }
  } else if (contrastType === "deviation_last") {
    for (let j = 0; j < k - 1; j++) {
      const v = new Array(k).fill(-1 / k);
      v[j] += 1;
      rows.push(v);
      labels.push(`${lbls[j]} vs. Mean`);
    }
  } else if (contrastType === "deviation_first") {
    for (let j = 1; j < k; j++) {
      const v = new Array(k).fill(-1 / k);
      v[j] += 1;
      rows.push(v);
      labels.push(`${lbls[j]} vs. Mean`);
    }
  } else if (contrastType === "simple_last") {
    for (let j = 0; j < k - 1; j++) {
      const v = new Array(k).fill(0);
      v[j] = 1;
      v[k - 1] = -1;
      rows.push(v);
      labels.push(`${lbls[j]} vs. ${lbls[k - 1]}`);
    }
  } else if (contrastType === "simple_first") {
    for (let j = 1; j < k; j++) {
      const v = new Array(k).fill(0);
      v[j] = 1;
      v[0] = -1;
      rows.push(v);
      labels.push(`${lbls[j]} vs. ${lbls[0]}`);
    }
  } else if (contrastType === "difference") {
    for (let j = 1; j < k; j++) {
      const v = new Array(k).fill(0);
      for (let i = 0; i < j; i++) v[i] = -1 / j;
      v[j] = 1;
      rows.push(v);
      labels.push(j === 1 ? `${lbls[1]} vs. ${lbls[0]}` : `${lbls[j]} vs. Previous`);
    }
  } else if (contrastType === "helmert") {
    for (let j = 0; j < k - 1; j++) {
      const v = new Array(k).fill(0);
      v[j] = 1;
      const rem = k - 1 - j;
      for (let i = j + 1; i < k; i++) v[i] = -1 / rem;
      rows.push(v);
      labels.push(j === k - 2 ? `${lbls[j]} vs. ${lbls[k - 1]}` : `${lbls[j]} vs. Later`);
    }
  } else {
    // Repeated (adjacent levels)
    for (let j = 0; j < k - 1; j++) {
      const v = new Array(k).fill(0);
      v[j] = 1;
      v[j + 1] = -1;
      rows.push(v);
      labels.push(`${lbls[j]} vs. ${lbls[j + 1]}`);
    }
  }

  return { C: rows, labels };
}

function invertSPD(A) {
  const L = choleskyDecomp(A);
  if (!L) return null;
  const Linv = invertLowerTriangular(L);
  return matMul(transpose(Linv), Linv);
}

export default {
  meta: {
    id: "anova-manova",
    name: "ANOVA, MANOVA, ANCOVA & MANCOVA",
    category: "hypothesis",
    engine: "js-sync",
    requiresData: true,
    version: "2.4.0",
    customPanel: false
  },

  slots: [
    {
      id: "dependent",
      label: "Dependent Variable(s)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale"]
    },
    {
      id: "fixedFactors",
      label: "Fixed Factor(s)",
      multiple: true,
      required: false,
      minItems: 0,
      allowedMeasures: ["nominal", "ordinal"]
    },
    {
      id: "covariates",
      label: "Covariate(s)",
      multiple: true,
      required: false,
      minItems: 0,
      allowedMeasures: ["scale"]
    },
    {
      id: "wlsWeight",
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
          id: "includeInteractions",
          type: "checkbox",
          label: "Include interaction terms (Full factorial)",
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
        { id: "effectSizeEta", type: "checkbox", label: "η² (Eta Squared)", default: false },
        { id: "effectSizeOmega", type: "checkbox", label: "ω² (Omega Squared)", default: false },
        { id: "observedPower", type: "checkbox", label: "Observed power", default: false },
        { id: "factorContrasts", type: "checkbox", label: "Factor contrasts (Planned / K Matrix)", default: false },
        {
          id: "factorContrastType",
          type: "select",
          label: "Contrast type",
          default: "polynomial",
          dependsOn: "factorContrasts",
          options: [
            { value: "polynomial", label: "Polynomial" },
            { value: "deviation_last", label: "Deviation (Last ref.)" },
            { value: "deviation_first", label: "Deviation (First ref.)" },
            { value: "simple_last", label: "Simple (Last ref.)" },
            { value: "simple_first", label: "Simple (First ref.)" },
            { value: "difference", label: "Difference (Reverse Helmert)" },
            { value: "helmert", label: "Helmert" },
            { value: "repeated", label: "Repeated (Adjacent)" }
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
      group: "Assumption & Heteroskedasticity Checks",
      collapsed: false,
      items: [
        { id: "homogeneityTests", type: "checkbox", label: "Homogeneity tests (Levene's & Box's M)", default: true },
        { id: "residualNormality", type: "checkbox", label: "Residual normality (Shapiro-Wilk)", default: false },
        { id: "hetModifiedBP", type: "checkbox", label: "Modified Breusch-Pagan test (Univariate)", default: false },
        { id: "hetWhite", type: "checkbox", label: "White test for heteroskedasticity (Univariate)", default: false },
        { id: "homogeneitySlopes", type: "checkbox", label: "Homogeneity of regression slopes (ANCOVA)", default: false },
        { id: "bartlettSphericity", type: "checkbox", label: "Residual correlations & Bartlett's test (MANOVA)", default: false }
      ]
    },
    {
      group: "Homogeneity Corrections & Non-Parametric",
      collapsed: true,
      items: [
        { id: "welchAnova", type: "checkbox", label: "Welch's ANOVA (One-way)", default: false },
        { id: "brownForsythe", type: "checkbox", label: "Brown-Forsythe ANOVA (One-way)", default: false },
        { id: "kruskalWallis", type: "checkbox", label: "Kruskal-Wallis test (One-way)", default: false }
      ]
    },
    {
      group: "Post-Hoc Tests",
      collapsed: true,
      items: [
        { id: "runPostHoc", type: "checkbox", label: "Perform Post-Hoc comparisons", default: false },
        {
          id: "postHocBasis",
          type: "select",
          label: "Comparison basis",
          default: "observed",
          dependsOn: "runPostHoc",
          options: [
            { value: "observed", label: "Observed / WLS means (SPSS)" },
            { value: "emmeans", label: "Estimated Marginal Means (JASP)" }
          ]
        },
        { id: "phTukey", type: "checkbox", label: "Tukey HSD", default: true, dependsOn: "runPostHoc" },
        { id: "phBonferroni", type: "checkbox", label: "Bonferroni", default: false, dependsOn: "runPostHoc" },
        { id: "phSidak", type: "checkbox", label: "Šidák", default: false, dependsOn: "runPostHoc" },
        { id: "phHolm", type: "checkbox", label: "Holm", default: false, dependsOn: "runPostHoc" },
        { id: "phGamesHowell", type: "checkbox", label: "Games-Howell (Unequal variances)", default: false, dependsOn: "runPostHoc" },
        { id: "phScheffe", type: "checkbox", label: "Scheffé", default: false, dependsOn: "runPostHoc" },
        { id: "phLsd", type: "checkbox", label: "Fisher's LSD (Unadjusted)", default: false, dependsOn: "runPostHoc" }
      ]
    },
    {
      group: "Plots",
      collapsed: true,
      items: [
        { id: "plotProfile", type: "checkbox", label: "Marginal Means / Profile plot", default: false },
        { id: "plotQQ", type: "checkbox", label: "Q-Q plot of standardized residuals", default: false },
        { id: "plotResidPred", type: "checkbox", label: "Residuals vs. predicted plot", default: false }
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
    const yVars = config.slots?.dependent || [];
    const fixVars = config.slots?.fixedFactors || [];
    const covVars = config.slots?.covariates || [];
    const wlsSlot = config.slots?.wlsWeight;
    const wlsVar = Array.isArray(wlsSlot) ? wlsSlot[0] : (wlsSlot || null);

    if (yVars.length < 1) {
      errors.push("Please assign at least one Dependent Variable.");
    }
    if (fixVars.length < 1 && covVars.length < 1) {
      errors.push("Please assign at least one Fixed Factor or Covariate.");
    }

    const assigned = [...yVars, ...fixVars, ...covVars, ...(wlsVar ? [wlsVar] : [])];
    const seen = new Set();
    for (const v of assigned) {
      if (seen.has(v)) {
        errors.push(`Variable "${v}" cannot be assigned to multiple roles simultaneously.`);
        break;
      }
      seen.add(v);
    }

    if (errors.length > 0) return { valid: false, errors, warnings };

    const mat = dataContext.getMatrix(assigned, { missing: "listwise" });
    if (mat.nUsed < 3) {
      errors.push("Insufficient valid observations after listwise deletion (minimum N = 3).");
      return { valid: false, errors, warnings };
    }

    const yEnd = yVars.length;
    const fixEnd = yEnd + fixVars.length;
    const covEnd = fixEnd + covVars.length;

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

    for (let c = 0; c < yVars.length; c++) {
      for (let r = 0; r < validRows.length; r++) {
        if (!Number.isFinite(Number(validRows[r][c]))) {
          errors.push(`Dependent Variable "${yVars[c]}" must contain valid numeric values.`);
          break;
        }
      }
    }
    for (let c = 0; c < covVars.length; c++) {
      const idx = fixEnd + c;
      for (let r = 0; r < validRows.length; r++) {
        if (!Number.isFinite(Number(validRows[r][idx]))) {
          errors.push(`Covariate "${covVars[c]}" must contain valid numeric values.`);
          break;
        }
      }
    }

    let totalFactorParams = 0;
    for (let f = 0; f < fixVars.length; f++) {
      const colIdx = yEnd + f;
      const uniq = sortUniqueValues(validRows.map(row => row[colIdx]));
      if (uniq.length < 2) {
        errors.push(`Fixed Factor "${fixVars[f]}" must have at least 2 distinct levels in valid observations.`);
      } else if (uniq.length > 30) {
        errors.push(`Fixed Factor "${fixVars[f]}" has ${uniq.length} levels (maximum supported is 30).`);
      }
      totalFactorParams += Math.max(0, uniq.length - 1);
    }

    const incInt = config.options?.includeIntercept !== false;
    const minNeeded = (incInt ? 1 : 0) + covVars.length + totalFactorParams;
    if (validRows.length <= minNeeded) {
      errors.push("Not enough valid observations to estimate model parameters (error df <= 0).");
    }

    if (mat.nExcluded > 0) {
      warnings.push(`${mat.nExcluded} case(s) excluded via listwise deletion due to missing values.`);
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config) {
    const yVars = config.slots?.dependent || [];
    const fixVars = config.slots?.fixedFactors || [];
    const covVars = config.slots?.covariates || [];
    const wlsSlot = config.slots?.wlsWeight;
    const wlsVar = Array.isArray(wlsSlot) ? wlsSlot[0] : (wlsSlot || null);
    const opts = config.options || {};

    const includeIntercept = opts.includeIntercept !== false;
    const ssType = String(opts.ssType || "3");
    const ssLabel = ssType === "3" ? "Type III" : (ssType === "2" ? "Type II" : "Type I");
    const includeInteractions = opts.includeInteractions !== false;
    const ciLevel = Math.min(99.9, Math.max(50, Number(opts.ciLevel ?? 95)));
    const alpha = 1 - ciLevel / 100;
    const ciTag = `${ciLevel}% CI`;
    const hcMethod = String(opts.hcMethod || "HC3");

    const isMultivariate = yVars.length > 1;
    const hasCovariates = covVars.length > 0;
    const hasFactors = fixVars.length > 0;

    let modelKind = "ANOVA";
    if (isMultivariate && hasCovariates) modelKind = "MANCOVA";
    else if (isMultivariate) modelKind = "MANOVA";
    else if (hasCovariates) modelKind = "ANCOVA";
    if (!hasFactors) modelKind = isMultivariate ? "Multivariate Linear Model" : "Univariate Linear Model";

    const assigned = [...yVars, ...fixVars, ...covVars, ...(wlsVar ? [wlsVar] : [])];
    const mat = dataContext.getMatrix(assigned, { missing: "listwise" });
    const yEnd = yVars.length;
    const fixEnd = yEnd + fixVars.length;
    const covEnd = fixEnd + covVars.length;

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
      Array.from({ length: yVars.length }, (_, c) => Number(rows[r][c]))
    );
    const yCols = yVars.map((_, c) => Ymat.map(row => row[c]));
    const covData = covVars.map((_, c) => rows.map(row => Number(row[fixEnd + c])));
    const covMeans = covData.map(arr => {
      if (!weights) return mean(arr);
      let s = 0;
      for (let i = 0; i < n; i++) s += weights[i] * arr[i];
      return s / wSum;
    });

    const factorsMeta = [];
    const factorColData = [];
    for (let f = 0; f < fixVars.length; f++) {
      const fName = fixVars[f];
      const rawCol = rows.map(row => row[yEnd + f]);
      const uniq = sortUniqueValues(rawCol).map(item => ({
        key: item.key,
        raw: item.raw,
        label: String(dataContext.formatValueLabel(fName, item.raw))
      }));
      factorsMeta.push({ name: fName, levels: uniq });
      factorColData.push(rawCol.map(v => String(v)));
    }

    const cellKeys = hasFactors
      ? Array.from({ length: n }, (_, r) => factorColData.map(col => col[r]).join("||"))
      : Array.from({ length: n }, () => "__ALL__");

    const design = buildDesignMatrix({
      n,
      covVars,
      covData,
      factorsMeta,
      factorColData,
      includeIntercept,
      includeInteractions,
      coding: "effects"
    });
    const fullFit = fitMultivariateQR(design.X, Ymat, sqrtW);

    const subtitleParts = [`${ssLabel} Sum of Squares`, includeIntercept ? "With Intercept" : "No Intercept"];
    if (wlsVar) subtitleParts.push(`WLS Weight: ${wlsVar}`);
    subtitleParts.push(`N = ${n}`);

    const blocks = [];

    if (fullFit.dfError < 1) {
      blocks.push({
        id: "notice_df_error",
        type: "notice",
        level: "error",
        message: `Error degrees of freedom is ${fullFit.dfError}. Reduce interaction terms or covariates, or provide more observations.`
      });
      return {
        title: `General Linear Model — ${modelKind}`,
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
        message: `Weighted Least Squares (WLS) regression weighted by "${wlsVar}" (N = ${n}${nonPosExcluded > 0 ? `, ${nonPosExcluded} case(s) with weight ≤ 0 excluded` : ""}).`
      });
    }

    if (design.truncatedInteractions) {
      blocks.push({
        id: "notice_trunc_int",
        type: "notice",
        level: "info",
        message: "Factor interactions are included up to 3-way order for designs with more than 3 fixed factors."
      });
    }

    if (factorsMeta.length >= 2) {
      const expectedCells = factorsMeta.reduce((acc, f) => acc * f.levels.length, 1);
      const observedCells = new Set(cellKeys).size;
      if (observedCells < expectedCells) {
        blocks.push({
          id: "notice_empty_cells",
          type: "notice",
          level: "warning",
          message: `Design contains empty cells (${observedCells} of ${expectedCells} factor combinations observed). Rank-deficient terms have reduced degrees of freedom.`
        });
      }
    }

    // ------------------------------------------------------------------------
    // 1. BETWEEN-SUBJECTS FACTORS
    // ------------------------------------------------------------------------
    if (hasFactors) {
      const facRows = [];
      for (let f = 0; f < factorsMeta.length; f++) {
        const info = factorsMeta[f];
        const col = factorColData[f];
        const counts = new Map();
        for (const v of col) counts.set(v, (counts.get(v) || 0) + 1);
        info.levels.forEach((lvl, idx) => {
          facRows.push({ factor: idx === 0 ? info.name : "", level: lvl.label, n: counts.get(lvl.key) || 0 });
        });
      }
      blocks.push({
        id: "tbl_factors",
        type: "table",
        title: "Between-Subjects Factors",
        columns: [
          { key: "factor", label: "Factor", align: "left", format: "text" },
          { key: "level", label: "Level", align: "left", format: "text" },
          { key: "n", label: "N", align: "right", format: "integer" }
        ],
        rows: facRows,
        footnotes: nExcludedTotal > 0 ? [`Note. Listwise N = ${n} (${nExcludedTotal} case(s) excluded).`] : []
      });
    }

    // ------------------------------------------------------------------------
    // 2. DESCRIPTIVE STATISTICS (Supports SPSS /REGWGT Weighted Mean & SD)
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
      for (let f = 0; f < factorsMeta.length; f++) {
        descCols.push({ key: `f_${f}`, label: factorsMeta[f].name, align: "left", format: "text" });
      }
      descCols.push(
        { key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 },
        { key: "sd", label: "SD", align: "right", format: "number", decimals: 3 },
        { key: "n", label: "N", align: "right", format: "integer" }
      );

      const allIdx = Array.from({ length: n }, (_, i) => i);
      const descRows = [];
      for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
        const yv = yCols[yIdx];
        if (hasFactors) {
          const cellMap = new Map();
          for (let r = 0; r < n; r++) {
            const k = cellKeys[r];
            if (!cellMap.has(k)) {
              const labels = factorsMeta.map((fm, f) => {
                const found = fm.levels.find(lv => lv.key === factorColData[f][r]);
                return found ? found.label : factorColData[f][r];
              });
              const orderKey = factorsMeta.map((fm, f) => {
                const idx = fm.levels.findIndex(lv => lv.key === factorColData[f][r]);
                return String(idx).padStart(4, "0");
              }).join("_");
              cellMap.set(k, { labels, orderKey, indices: [] });
            }
            cellMap.get(k).indices.push(r);
          }
          const sortedCells = Array.from(cellMap.values()).sort((a, b) => a.orderKey.localeCompare(b.orderKey));
          sortedCells.forEach((cell, idx) => {
            const st = calcMeanSD(cell.indices, yv);
            const row = { dv: idx === 0 ? yVars[yIdx] : "" };
            cell.labels.forEach((lbl, f) => { row[`f_${f}`] = lbl; });
            row.mean = st.m;
            row.sd = st.sd;
            row.n = st.n;
            descRows.push(row);
          });
          const totSt = calcMeanSD(allIdx, yv);
          const totRow = { dv: "" };
          factorsMeta.forEach((_, f) => { totRow[`f_${f}`] = f === 0 ? "Total" : ""; });
          totRow.mean = totSt.m;
          totRow.sd = totSt.sd;
          totRow.n = totSt.n;
          descRows.push(totRow);
        } else {
          const st = calcMeanSD(allIdx, yv);
          descRows.push({ dv: yVars[yIdx], mean: st.m, sd: st.sd, n: st.n });
        }
      }

      blocks.push({
        id: "tbl_descriptives",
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
    // 3. PEARSON CORRELATIONS (AUTOMATIC FOR COVARIATES & MULTIPLE DEPENDENTS)
    // ------------------------------------------------------------------------
    if (hasCovariates) {
      const covCorrRows = [];
      for (let c = 0; c < covVars.length; c++) {
        for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
          const res = computePearsonCorrelation(covData[c], yCols[yIdx]);
          covCorrRows.push({
            cov: yIdx === 0 ? covVars[c] : "",
            dv: yVars[yIdx],
            r: res.r,
            t: Number.isFinite(res.t) ? res.t : null,
            df: res.df,
            p: res.p,
            n: res.n
          });
        }
      }
      blocks.push({
        id: "tbl_corr_cov_dv",
        type: "table",
        title: "Pearson Correlations (Covariates vs. Dependent Variables)",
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
        footnotes: ["Note. Two-tailed Pearson product-moment correlations on listwise valid cases."]
      });
    }

    if (isMultivariate) {
      const dvCorrCols = [
        { key: "varName", label: "Dependent Variable", align: "left", format: "text" },
        { key: "metric", label: "Statistic", align: "left", format: "text" }
      ];
      yVars.forEach((yv, idx) => {
        dvCorrCols.push({ key: `dv_${idx}`, label: yv, align: "right", format: "text" });
      });

      const dvCorrRows = [];
      for (let i = 0; i < yVars.length; i++) {
        const rowR = { varName: yVars[i], metric: "Pearson's r" };
        const rowP = { varName: "", metric: "p (2-tailed)" };
        for (let j = 0; j < yVars.length; j++) {
          if (i === j) {
            rowR[`dv_${j}`] = "1.000";
            rowP[`dv_${j}`] = "—";
          } else {
            const res = computePearsonCorrelation(yCols[i], yCols[j]);
            rowR[`dv_${j}`] = Number.isFinite(res.r) ? res.r.toFixed(3) : "—";
            rowP[`dv_${j}`] = Number.isFinite(res.p) ? (res.p < 0.001 ? "< .001" : res.p.toFixed(3)) : "—";
          }
        }
        dvCorrRows.push(rowR, rowP);
      }

      blocks.push({
        id: "tbl_corr_dvs",
        type: "table",
        title: "Pearson Correlations Among Dependent Variables",
        columns: dvCorrCols,
        rows: dvCorrRows,
        footnotes: [`Note. Listwise N = ${n}.`]
      });
    }

    // ------------------------------------------------------------------------
    // 4. ASSUMPTION & HETEROSKEDASTICITY CHECKS
    // ------------------------------------------------------------------------
    if (opts.homogeneityTests && hasFactors) {
      if (isMultivariate) {
        const boxRes = computeBoxMTest(Ymat, cellKeys, weights);
        if (boxRes.ok) {
          blocks.push({
            id: "tbl_box_m",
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
                ? `Note. WLS-weighted Box's M test using "${wlsVar}" (SPSS GLM specification).`
                : "Note. Tests the null hypothesis that the observed covariance matrices of the dependent variables are equal across factor cells."
            ]
          });
        } else {
          blocks.push({ id: "notice_box_m", type: "notice", level: "warning", message: boxRes.reason });
        }
      }

      const isFullFactorialUnweightedNoCov =
        !hasCovariates && !wlsVar && (factorsMeta.length === 1 || includeInteractions);

      const levRows = [];
      for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
        const lev = isFullFactorialUnweightedNoCov
          ? computeLeveneTest(yCols[yIdx], cellKeys, { isResidual: false })
          : computeLeveneTest(fullFit.weightedResiduals.map(row => row[yIdx]), cellKeys, { isResidual: true });

        if (lev) {
          levRows.push({
            dv: yVars[yIdx],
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
          id: "tbl_levene",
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
            isFullFactorialUnweightedNoCov
              ? "Note. Tests the null hypothesis that the error variance of the dependent variable is equal across factor cells."
              : "Note. Computed via one-way ANOVA on absolute model residuals across factor design cells (SPSS GLM specification)."
          ]
        });
      }
    }

    // Heteroskedasticity tests (Modified Breusch-Pagan & White) — Univariate only
    if (opts.hetModifiedBP || opts.hetWhite) {
      if (!isMultivariate) {
        const fitted0 = fullFit.fitted.map(row => row[0]);
        const wRes0 = fullFit.weightedResiduals.map(row => row[0]);
        const hetRows = [];
        const hetNotes = [];

        if (opts.hetModifiedBP) {
          const bp = computeModifiedBreuschPagan(fitted0, wRes0);
          if (bp) {
            hetRows.push({ test: "Modified Breusch-Pagan Test", chi2: bp.chi2, df: bp.df, p: bp.p });
            hetNotes.push("Modified Breusch-Pagan (Koenker) tests whether error variance depends on model predicted values.");
          } else {
            hetNotes.push("Modified Breusch-Pagan test could not be computed (predicted values are constant).");
          }
        }
        if (opts.hetWhite) {
          const wt = computeWhiteTest(design.X, fullFit.isRedundant, includeIntercept, fitted0, wRes0);
          if (wt) {
            hetRows.push({ test: "White Test for Heteroskedasticity", chi2: wt.chi2, df: wt.df, p: wt.p });
            hetNotes.push(
              wt.fallback
                ? "White test evaluated using quadratic predicted values (high-dimensional design safeguard)."
                : "White test evaluates linear, quadratic, and cross-product terms of non-redundant predictors."
            );
          } else {
            hetNotes.push("White test could not be computed due to insufficient degrees of freedom.");
          }
        }

        if (hetRows.length > 0) {
          blocks.push({
            id: "tbl_heteroskedasticity",
            type: "table",
            title: `Tests for Heteroskedasticity (${yVars[0]})`,
            columns: [
              { key: "test", label: "Test", align: "left", format: "text" },
              { key: "chi2", label: "χ²", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: hetRows,
            footnotes: hetNotes.map(note => `Note. ${note}`)
          });
        }
      } else {
        blocks.push({
          id: "notice_het_univar",
          type: "notice",
          level: "info",
          message: "Modified Breusch-Pagan and White tests for heteroskedasticity apply only to univariate models (1 Dependent Variable)."
        });
      }
    }

    // Bartlett's Test of Sphericity & Residual Correlation Matrix
    if (opts.bartlettSphericity && isMultivariate) {
      const bart = computeBartlettSphericity(fullFit.E, fullFit.dfError);
      if (bart) {
        blocks.push({
          id: "tbl_bartlett",
          type: "table",
          title: "Bartlett's Test of Sphericity",
          columns: [
            { key: "chi2", label: "Approx. χ²", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
          ],
          rows: [{ chi2: bart.chi2, df: bart.df, p: bart.p }],
          footnotes: ["Note. Tests the null hypothesis that the residual covariance matrix is proportional to an identity matrix."]
        });

        const rcCols = [{ key: "varName", label: "Dependent Variable", align: "left", format: "text" }];
        yVars.forEach((yv, idx) => {
          rcCols.push({ key: `c_${idx}`, label: yv, align: "right", format: "number", decimals: 3 });
        });
        const rcRows = yVars.map((yv, i) => {
          const row = { varName: yv };
          for (let j = 0; j < yVars.length; j++) row[`c_${j}`] = bart.R[i][j];
          return row;
        });

        blocks.push({
          id: "tbl_resid_corr",
          type: "table",
          title: "Residual Correlation Matrix",
          columns: rcCols,
          rows: rcRows,
          footnotes: ["Note. Partial correlations among dependent variables computed from the error SSCP matrix."]
        });
      }
    }

    if (opts.residualNormality) {
      const swRows = yVars.map((yv, yIdx) => {
        const residVec = fullFit.weightedResiduals.map(row => row[yIdx]);
        const sw = shapiroWilkTest(residVec);
        return { dv: yv, w: sw.W, n, p: sw.p };
      });
      blocks.push({
        id: "tbl_shapiro_resid",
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
            : (wlsVar
                ? "Note. Royston (1995) AS R94 algorithm applied to WLS-standardized residuals."
                : "Note. Royston (1995) AS R94 algorithm applied to model residuals.")
        ]
      });
    }

    if (opts.homogeneitySlopes) {
      if (hasCovariates && hasFactors) {
        const slopeDesign = buildDesignMatrix({
          n,
          covVars,
          covData,
          factorsMeta,
          factorColData,
          includeIntercept,
          includeInteractions,
          coding: "effects",
          includeSlopeInteractions: true
        });
        const slopeFit = fitMultivariateQR(slopeDesign.X, Ymat, sqrtW);
        if (slopeFit.dfError >= 1) {
          const slopeHyps = computeTermHypotheses(slopeFit.Xw, slopeFit.Yw, slopeDesign.terms, slopeFit, "3")
            .filter(h => h.term.type === "slope_interaction");
          const slopeRows = [];
          for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
            const msE = slopeFit.E[yIdx][yIdx] / slopeFit.dfError;
            for (const h of slopeHyps) {
              const ss = Math.max(0, h.H[yIdx][yIdx]);
              const ms = h.df > 0 ? ss / h.df : null;
              const fVal = (ms !== null && msE > EPS) ? ms / msE : null;
              const pVal = fVal !== null ? fPValue(fVal, h.df, slopeFit.dfError) : null;
              slopeRows.push({ dv: yVars[yIdx], term: h.term.name, ss, df: h.df, ms, f: fVal, p: pVal });
            }
          }
          blocks.push({
            id: "tbl_homog_slopes",
            type: "table",
            title: "Homogeneity of Regression Slopes Test",
            columns: [
              { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
              { key: "term", label: "Interaction Term", align: "left", format: "text" },
              { key: "ss", label: "Type III SS", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
              { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: slopeRows,
            footnotes: [`Note. Tests Factor × Covariate interaction terms added to the model (Error df = ${slopeFit.dfError}).`]
          });
        } else {
          blocks.push({
            id: "notice_homog_slopes",
            type: "notice",
            level: "warning",
            message: "Homogeneity of regression slopes could not be evaluated due to insufficient residual degrees of freedom."
          });
        }
      } else {
        blocks.push({
          id: "notice_homog_slopes_na",
          type: "notice",
          level: "info",
          message: "Homogeneity of regression slopes applies only when both Fixed Factor(s) and Covariate(s) are specified (ANCOVA/MANCOVA)."
        });
      }
    }

    // ------------------------------------------------------------------------
    // 5. TERM HYPOTHESIS MATRICES (INCLUDING INTERCEPT WHEN ACTIVE)
    // ------------------------------------------------------------------------
    const termHyps = computeTermHypotheses(fullFit.Xw, fullFit.Yw, design.terms, fullFit, ssType);

    // ------------------------------------------------------------------------
    // 6. MULTIVARIATE TESTS (WITH INTERCEPT & OPTIONAL OBSERVED POWER)
    // ------------------------------------------------------------------------
    if (isMultivariate) {
      const mRows = [];
      for (const h of termHyps) {
        if (h.df <= 0) continue;
        const mStats = computeMultivariateTests(h.H, fullFit.E, h.df, fullFit.dfError, alpha);
        if (!mStats) continue;
        mStats.forEach((st, idx) => {
          const row = {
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
          mRows.push(row);
        });
      }

      if (mRows.length > 0) {
        const mCols = [
          { key: "effect", label: "Effect", align: "left", format: "text" },
          { key: "stat", label: "Test", align: "left", format: "text" },
          { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
          { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
          { key: "df1", label: "Hypothesis df", align: "right", format: "number", decimals: 3 },
          { key: "df2", label: "Error df", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ];
        if (opts.effectSizePartialEta) mCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
        if (opts.observedPower) mCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

        const mNotes = [`Note. Computed using ${ssLabel} SSCP hypothesis matrices. Roy's Largest Root F represents an upper bound on F.`];
        if (opts.observedPower) mNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);

        blocks.push({
          id: "tbl_multivariate",
          type: "table",
          title: "Multivariate Tests",
          columns: mCols,
          rows: mRows,
          footnotes: mNotes
        });
      }
    }

    // ------------------------------------------------------------------------
    // 7. TESTS OF BETWEEN-SUBJECTS EFFECTS (WITH INTERCEPT & OBSERVED POWER)
    // ------------------------------------------------------------------------
    const tCrit = studentTQuantile(1 - alpha / 2, fullFit.dfError);

    for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
      const yName = yVars[yIdx];
      const yv = yCols[yIdx];

      let ssUncorrectedTotal = 0;
      let yWeightedSum = 0;
      for (let r = 0; r < n; r++) {
        const w = weights ? weights[r] : 1;
        ssUncorrectedTotal += w * yv[r] * yv[r];
        yWeightedSum += w * yv[r];
      }
      const yWeightedMean = yWeightedSum / wSum;
      let ssCorrectedTotal = 0;
      for (let r = 0; r < n; r++) {
        const w = weights ? weights[r] : 1;
        ssCorrectedTotal += w * Math.pow(yv[r] - yWeightedMean, 2);
      }

      const ssError = Math.max(0, fullFit.E[yIdx][yIdx]);
      const dfError = fullFit.dfError;
      const msError = ssError / dfError;

      const ssDenomTotal = includeIntercept ? ssCorrectedTotal : ssUncorrectedTotal;
      const ssModel = Math.max(0, ssDenomTotal - ssError);
      const dfModel = includeIntercept ? (fullFit.rank - 1) : fullFit.rank;
      const msModel = dfModel > 0 ? ssModel / dfModel : null;
      const fModel = (msModel !== null && msError > EPS) ? msModel / msError : null;
      const pModel = fModel !== null ? fPValue(fModel, dfModel, dfError) : null;
      const rSq = ssDenomTotal > EPS ? ssModel / ssDenomTotal : 0;
      const dfTotForAdj = includeIntercept ? (n - 1) : n;
      const adjRSq = ssDenomTotal > EPS && dfError > 0 ? 1 - (1 - rSq) * (dfTotForAdj / dfError) : 0;

      const anovaCols = [
        { key: "source", label: "Source", align: "left", format: "text" },
        { key: "ss", label: `${ssLabel} Sum of Squares`, align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
        { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
      ];
      if (opts.effectSizePartialEta) anovaCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
      if (opts.effectSizeEta) anovaCols.push({ key: "eta", label: "η²", align: "right", format: "number", decimals: 3 });
      if (opts.effectSizeOmega) anovaCols.push({ key: "omega", label: "ω²", align: "right", format: "number", decimals: 3 });
      if (opts.observedPower) anovaCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

      const anovaRows = [];
      const modelRow = {
        source: includeIntercept ? "Corrected Model" : "Model",
        ss: ssModel,
        df: dfModel,
        ms: msModel,
        f: fModel,
        p: pModel
      };
      if (opts.effectSizePartialEta) modelRow.etaP = (ssModel + ssError) > EPS ? ssModel / (ssModel + ssError) : 0;
      if (opts.effectSizeEta) modelRow.eta = ssDenomTotal > EPS ? ssModel / ssDenomTotal : 0;
      if (opts.effectSizeOmega) modelRow.omega = (ssDenomTotal + msError) > EPS ? Math.max(0, (ssModel - dfModel * msError) / (ssDenomTotal + msError)) : 0;
      if (opts.observedPower) modelRow.power = computeObservedPower(fModel, dfModel, dfError, alpha);
      anovaRows.push(modelRow);

      for (const h of termHyps) {
        const ss = Math.max(0, h.H[yIdx][yIdx]);
        const df = h.df;
        const ms = df > 0 ? ss / df : null;
        const fVal = (ms !== null && msError > EPS) ? ms / msError : null;
        const pVal = fVal !== null ? fPValue(fVal, df, dfError) : null;
        const row = { source: h.term.name, ss, df, ms, f: fVal, p: pVal };
        if (opts.effectSizePartialEta) row.etaP = (ss + ssError) > EPS ? ss / (ss + ssError) : 0;
        if (opts.effectSizeEta) {
          row.eta = h.term.type === "intercept" ? null : (ssDenomTotal > EPS ? ss / ssDenomTotal : 0);
        }
        if (opts.effectSizeOmega) {
          row.omega = h.term.type === "intercept" ? null : ((ssDenomTotal + msError) > EPS ? Math.max(0, (ss - df * msError) / (ssDenomTotal + msError)) : 0);
        }
        if (opts.observedPower) row.power = computeObservedPower(fVal, df, dfError, alpha);
        anovaRows.push(row);
      }

      anovaRows.push({ source: "Error", ss: ssError, df: dfError, ms: msError, f: null, p: null });
      anovaRows.push({ source: "Total", ss: ssUncorrectedTotal, df: n, ms: null, f: null, p: null });
      if (includeIntercept) {
        anovaRows.push({ source: "Corrected Total", ss: ssCorrectedTotal, df: n - 1, ms: null, f: null, p: null });
      }

      const anovaNotes = [
        includeIntercept
          ? `Note. R² = ${rSq.toFixed(3)} (Adjusted R² = ${adjRSq.toFixed(3)}).`
          : `Note. Uncentered R² (no-intercept model) = ${rSq.toFixed(3)} (Adjusted R² = ${adjRSq.toFixed(3)}).`
      ];
      if (opts.observedPower) anovaNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);

      blocks.push({
        id: `tbl_anova_${yIdx}`,
        type: "table",
        title: isMultivariate ? `Tests of Between-Subjects Effects — ${yName}` : `Tests of Between-Subjects Effects (${yName})`,
        columns: anovaCols,
        rows: anovaRows,
        footnotes: anovaNotes
      });
    }

    // ------------------------------------------------------------------------
    // 8. HOMOGENEITY CORRECTIONS & NON-PARAMETRIC (ONE-WAY DESIGNS)
    // ------------------------------------------------------------------------
    if (opts.welchAnova || opts.brownForsythe || opts.kruskalWallis) {
      if (factorsMeta.length === 1 && !hasCovariates && !wlsVar) {
        const fInfo = factorsMeta[0];
        const fCol = factorColData[0];

        if (opts.welchAnova || opts.brownForsythe) {
          const robRows = [];
          for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
            const yv = yCols[yIdx];
            const groupsArr = fInfo.levels.map(lv => {
              const arr = [];
              for (let r = 0; r < n; r++) if (fCol[r] === lv.key) arr.push(yv[r]);
              return arr;
            });
            if (opts.welchAnova) {
              const w = computeWelchAnova(groupsArr);
              robRows.push({ dv: yVars[yIdx], test: "Welch", f: w?.F ?? null, df1: w?.df1 ?? null, df2: w?.df2 ?? null, p: w?.p ?? null });
            }
            if (opts.brownForsythe) {
              const bf = computeBrownForsytheAnova(groupsArr);
              robRows.push({ dv: opts.welchAnova ? "" : yVars[yIdx], test: "Brown-Forsythe", f: bf?.F ?? null, df1: bf?.df1 ?? null, df2: bf?.df2 ?? null, p: bf?.p ?? null });
            }
          }
          blocks.push({
            id: "tbl_robust_anova",
            type: "table",
            title: `Robust Tests of Equality of Means (${fInfo.name})`,
            columns: [
              { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
              { key: "test", label: "Method", align: "left", format: "text" },
              { key: "f", label: "Statistic", align: "right", format: "number", decimals: 3 },
              { key: "df1", label: "df1", align: "right", format: "integer" },
              { key: "df2", label: "df2", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: robRows,
            footnotes: ["Note. Asymptotically F distributed. Requires at least 2 observations and non-zero variance in each group."]
          });
        }

        if (opts.kruskalWallis) {
          const kwRows = [];
          for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
            const kw = computeKruskalWallis(yCols[yIdx], fCol);
            if (kw) kwRows.push({ dv: yVars[yIdx], factor: fInfo.name, h: kw.H, df: kw.df, p: kw.p, epsSq: kw.epsSq });
          }
          blocks.push({
            id: "tbl_kruskal_wallis",
            type: "table",
            title: "Kruskal-Wallis Test",
            columns: [
              { key: "dv", label: "Dependent Variable", align: "left", format: "text" },
              { key: "factor", label: "Factor", align: "left", format: "text" },
              { key: "h", label: "H (χ²)", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
              { key: "epsSq", label: "ε²", align: "right", format: "number", decimals: 3 }
            ],
            rows: kwRows,
            footnotes: ["Note. Adjusted for ties. ε² denotes rank epsilon-squared effect size."]
          });
        }
      } else {
        blocks.push({
          id: "notice_robust_na",
          type: "notice",
          level: "info",
          message: "Welch's ANOVA, Brown-Forsythe ANOVA, and Kruskal-Wallis tests apply only to unweighted single-factor designs without covariates."
        });
      }
    }

    // ------------------------------------------------------------------------
    // 9. PARAMETER ESTIMATES (STANDARD & ROBUST HC0-HC4)
    // ------------------------------------------------------------------------
    if (opts.parameterEstimates || opts.robustSE) {
      const refDesign = buildDesignMatrix({
        n,
        covVars,
        covData,
        factorsMeta,
        factorColData,
        includeIntercept,
        includeInteractions,
        coding: "reference"
      });
      const refFit = fitMultivariateQR(refDesign.X, Ymat, sqrtW);

      const refLabelsToAppend = [];
      for (let f = 0; f < factorsMeta.length; f++) {
        if (!includeIntercept && f === 0) continue;
        const fInfo = factorsMeta[f];
        refLabelsToAppend.push(`${fInfo.name} [${fInfo.levels[fInfo.levels.length - 1].label}] (Ref.)`);
      }

      if (opts.parameterEstimates) {
        for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
          const yName = yVars[yIdx];
          const msError = refFit.E[yIdx][yIdx] / refFit.dfError;
          const pRows = [];

          for (let c = 0; c < refDesign.colNames.length; c++) {
            if (refFit.isRedundant[c]) {
              pRows.push({ param: refDesign.colNames[c], b: 0, se: null, t: null, p: null, ciLo: null, ciHi: null, etaP: null, power: null });
            } else {
              const b = refFit.B[c][yIdx];
              const se = Math.sqrt(Math.max(0, msError * refFit.gInvXtX[c][c]));
              const tVal = se > EPS ? b / se : null;
              const pVal = tVal !== null ? studentTPValueTwoTailed(tVal, refFit.dfError) : null;
              const etaP = tVal !== null ? (tVal * tVal) / (tVal * tVal + refFit.dfError) : null;
              const row = { param: refDesign.colNames[c], b, se, t: tVal, p: pVal, ciLo: b - tCrit * se, ciHi: b + tCrit * se, etaP };
              if (opts.observedPower) row.power = tVal !== null ? computeObservedPower(tVal * tVal, 1, refFit.dfError, alpha) : null;
              pRows.push(row);
            }
          }
          for (const lbl of refLabelsToAppend) {
            pRows.push({ param: lbl, b: 0, se: null, t: null, p: null, ciLo: null, ciHi: null, etaP: null, power: null });
          }

          const pCols = [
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

          const pNotes = [];
          if (refLabelsToAppend.length > 0) {
            pNotes.push("Note. Reference (indicator) coding with the last factor level set to zero (redundant), matching SPSS GLM Parameter Estimates.");
          }
          if (opts.observedPower) pNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);

          blocks.push({
            id: `tbl_params_${yIdx}`,
            type: "table",
            title: isMultivariate ? `Parameter Estimates — ${yName}` : `Parameter Estimates (${yName})`,
            columns: pCols,
            rows: pRows,
            footnotes: pNotes
          });
        }
      }

      if (opts.robustSE) {
        for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
          const yName = yVars[yIdx];
          const { seArr, leverageClamped } = computeRobustSE(refFit, yIdx, hcMethod);
          const rRows = [];

          for (let c = 0; c < refDesign.colNames.length; c++) {
            if (refFit.isRedundant[c] || seArr[c] === null) {
              rRows.push({ param: refDesign.colNames[c], b: 0, se: null, t: null, p: null, ciLo: null, ciHi: null, etaP: null, power: null });
            } else {
              const b = refFit.B[c][yIdx];
              const se = seArr[c];
              const tVal = se > EPS ? b / se : null;
              const pVal = tVal !== null ? studentTPValueTwoTailed(tVal, refFit.dfError) : null;
              const etaP = tVal !== null ? (tVal * tVal) / (tVal * tVal + refFit.dfError) : null;
              const row = { param: refDesign.colNames[c], b, se, t: tVal, p: pVal, ciLo: b - tCrit * se, ciHi: b + tCrit * se, etaP };
              if (opts.observedPower) row.power = tVal !== null ? computeObservedPower(tVal * tVal, 1, refFit.dfError, alpha) : null;
              rRows.push(row);
            }
          }
          for (const lbl of refLabelsToAppend) {
            rRows.push({ param: lbl, b: 0, se: null, t: null, p: null, ciLo: null, ciHi: null, etaP: null, power: null });
          }

          const rCols = [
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

          const rNotes = [`Note. Robust standard errors computed using ${hcMethod} heteroskedasticity-consistent covariance matrix estimator (df = ${refFit.dfError}).`];
          if (opts.observedPower) rNotes.push(`Observed power computed using alpha = ${alpha.toFixed(3)}.`);
          if (leverageClamped) {
            rNotes.push("One or more observations have leverage h_ii ≈ 1; their variance weights were set to 0 for numerical stability.");
          }

          blocks.push({
            id: `tbl_params_robust_${yIdx}`,
            type: "table",
            title: isMultivariate
              ? `Parameter Estimates with Robust Standard Errors (${hcMethod}) — ${yName}`
              : `Parameter Estimates with Robust Standard Errors (${hcMethod} — ${yName})`,
            columns: rCols,
            rows: rRows,
            footnotes: rNotes
          });
        }
      }
    }

    // ------------------------------------------------------------------------
    // 10. PLANNED FACTOR CONTRASTS (SPSS K MATRIX + OMNIBUS TESTS)
    // ------------------------------------------------------------------------
    const pCols = design.X[0].length;
    if (opts.factorContrasts) {
      if (hasFactors) {
        const cType = String(opts.factorContrastType || "polynomial");
        const cTitle = FACTOR_CONTRAST_TITLES[cType] || cType;
        const dfError = fullFit.dfError;

        for (let f = 0; f < factorsMeta.length; f++) {
          const fInfo = factorsMeta[f];
          const k = fInfo.levels.length;
          const dfContrast = k - 1;
          const { C, labels: cLabels } = buildFactorContrastMatrix(fInfo.levels, cType);

          // X_emm: k x pCols
          const X_emm = fInfo.levels.map(lv =>
            buildEMMVector(factorsMeta, covMeans, design.terms, pCols, new Map([[f, lv.key]]), includeIntercept)
          );

          // L = C * X_emm ((k-1) x pCols), K_est = L * B ((k-1) x m), V = L * gInvXtX * L^T ((k-1) x (k-1))
          const Lmat = matMul(C, X_emm);
          const K_est = matMul(Lmat, fullFit.B);
          const Vmat = matMul(matMul(Lmat, fullFit.gInvXtX), transpose(Lmat));

          // 10a. Contrast Results (K Matrix) table
          const kRows = [];
          for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
            const msError = fullFit.E[yIdx][yIdx] / dfError;
            for (let r = 0; r < dfContrast; r++) {
              const est = K_est[r][yIdx];
              const se = Math.sqrt(Math.max(0, msError * Vmat[r][r]));
              const tVal = se > EPS ? est / se : null;
              const pVal = tVal !== null ? studentTPValueTwoTailed(Math.abs(tVal), dfError) : null;
              const row = {
                contrast: cLabels[r],
                est,
                se,
                t: tVal,
                df: dfError,
                p: pVal,
                ciLo: est - tCrit * se,
                ciHi: est + tCrit * se
              };
              if (isMultivariate) row.dv = r === 0 ? yVars[yIdx] : "";
              kRows.push(row);
            }
          }

          const kCols = [];
          if (isMultivariate) kCols.push({ key: "dv", label: "Dependent Variable", align: "left", format: "text" });
          kCols.push(
            { key: "contrast", label: "Contrast", align: "left", format: "text" },
            { key: "est", label: "Contrast Estimate", align: "right", format: "number", decimals: 3 },
            { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
            { key: "t", label: "t", align: "right", format: "number", decimals: 3 },
            { key: "df", label: "df", align: "right", format: "integer" },
            { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
            { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
          );

          blocks.push({
            id: `tbl_contrast_k_${f}`,
            type: "table",
            title: `Contrast Results (K Matrix) — ${fInfo.name} (${cTitle})`,
            columns: kCols,
            rows: kRows,
            footnotes: [
              `Note. Hypothesized value = 0. Computed on Estimated Marginal Means (SPSS GLM /CONTRAST specification, Error df = ${dfError}).`
            ]
          });

          // 10b. Omnibus Contrast Hypothesis SSCP: H_L = K_est^T * V^{-1} * K_est
          const Vinv = invertSPD(Vmat);
          if (Vinv) {
            const H_L = matMul(matMul(transpose(K_est), Vinv), K_est);
            for (let a = 0; a < yVars.length; a++) {
              if (H_L[a][a] < 0 && H_L[a][a] > -1e-9) H_L[a][a] = 0;
              for (let b = a + 1; b < yVars.length; b++) {
                const avg = 0.5 * (H_L[a][b] + H_L[b][a]);
                H_L[a][b] = avg;
                H_L[b][a] = avg;
              }
            }

            // Multivariate Omnibus Contrast Test (MANOVA / MANCOVA)
            if (isMultivariate) {
              const mStats = computeMultivariateTests(H_L, fullFit.E, dfContrast, dfError, alpha);
              if (mStats) {
                const cmRows = mStats.map(st => {
                  const row = {
                    stat: st.stat,
                    value: st.value,
                    f: Number.isFinite(st.f) ? st.f : null,
                    df1: st.df1,
                    df2: Number.isFinite(st.df2) ? st.df2 : null,
                    p: Number.isFinite(st.p) ? st.p : null
                  };
                  if (opts.effectSizePartialEta) row.etaP = st.etaP;
                  if (opts.observedPower) row.power = st.power;
                  return row;
                });

                const cmCols = [
                  { key: "stat", label: "Test", align: "left", format: "text" },
                  { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
                  { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
                  { key: "df1", label: "Hypothesis df", align: "right", format: "number", decimals: 3 },
                  { key: "df2", label: "Error df", align: "right", format: "number", decimals: 3 },
                  { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
                ];
                if (opts.effectSizePartialEta) cmCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
                if (opts.observedPower) cmCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

                blocks.push({
                  id: `tbl_contrast_mvar_${f}`,
                  type: "table",
                  title: `Contrast Multivariate Test Results — ${fInfo.name}`,
                  columns: cmCols,
                  rows: cmRows,
                  footnotes: opts.observedPower ? [`Note. Observed power computed using alpha = ${alpha.toFixed(3)}.`] : []
                });
              }
            }

            // Univariate Omnibus Contrast Test
            const cuRows = [];
            for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
              const ssC = Math.max(0, H_L[yIdx][yIdx]);
              const ssE = Math.max(0, fullFit.E[yIdx][yIdx]);
              const msC = ssC / dfContrast;
              const msE = ssE / dfError;
              const fVal = msE > EPS ? msC / msE : null;
              const pVal = fVal !== null ? fPValue(fVal, dfContrast, dfError) : null;

              const cRow = { source: "Contrast", ss: ssC, df: dfContrast, ms: msC, f: fVal, p: pVal };
              if (isMultivariate) cRow.dv = yVars[yIdx];
              if (opts.effectSizePartialEta) cRow.etaP = (ssC + ssE) > EPS ? ssC / (ssC + ssE) : 0;
              if (opts.observedPower) cRow.power = computeObservedPower(fVal, dfContrast, dfError, alpha);
              cuRows.push(cRow);

              const eRow = { source: "Error", ss: ssE, df: dfError, ms: msE, f: null, p: null };
              if (isMultivariate) eRow.dv = "";
              if (opts.effectSizePartialEta) eRow.etaP = null;
              if (opts.observedPower) eRow.power = null;
              cuRows.push(eRow);
            }

            const cuCols = [];
            if (isMultivariate) cuCols.push({ key: "dv", label: "Dependent Variable", align: "left", format: "text" });
            cuCols.push(
              { key: "source", label: "Source", align: "left", format: "text" },
              { key: "ss", label: "Sum of Squares", align: "right", format: "number", decimals: 3 },
              { key: "df", label: "df", align: "right", format: "integer" },
              { key: "ms", label: "Mean Square", align: "right", format: "number", decimals: 3 },
              { key: "f", label: "F", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
            );
            if (opts.effectSizePartialEta) cuCols.push({ key: "etaP", label: "Partial η²", align: "right", format: "number", decimals: 3 });
            if (opts.observedPower) cuCols.push({ key: "power", label: "Observed Power", align: "right", format: "number", decimals: 3 });

            blocks.push({
              id: `tbl_contrast_uni_${f}`,
              type: "table",
              title: `Contrast Univariate Test Results — ${fInfo.name}`,
              columns: cuCols,
              rows: cuRows,
              footnotes: opts.observedPower ? [`Note. Observed power computed using alpha = ${alpha.toFixed(3)}.`] : []
            });
          } else {
            blocks.push({
              id: `notice_contrast_sing_${f}`,
              type: "notice",
              level: "warning",
              message: `Omnibus contrast test for "${fInfo.name}" could not be computed because the contrast covariance matrix is singular (empty design cells).`
            });
          }
        }
      } else {
        blocks.push({
          id: "notice_contrast_na",
          type: "notice",
          level: "info",
          message: "Factor contrasts require at least one Fixed Factor."
        });
      }
    }

    // ------------------------------------------------------------------------
    // 11. ESTIMATED MARGINAL MEANS (GRAND, MAIN FACTORS, & 2-WAY INTERACTIONS)
    // ------------------------------------------------------------------------
    if (opts.emmeans) {
      const covNote = hasCovariates
        ? `Note. Covariates evaluated at: ${covVars.map((cv, i) => `${cv} = ${covMeans[i].toFixed(3)}`).join(", ")}.`
        : "Note. Unweighted marginal means estimated from the fitted GLM.";

      for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
        const yName = yVars[yIdx];
        const msError = fullFit.E[yIdx][yIdx] / fullFit.dfError;
        const bVec = fullFit.B.map(row => row[yIdx]);
        const emRows = [];

        const evalContrast = (x0) => {
          let est = 0;
          for (let j = 0; j < pCols; j++) est += x0[j] * bVec[j];
          let vTerm = 0;
          for (let i = 0; i < pCols; i++) {
            let s = 0;
            for (let j = 0; j < pCols; j++) s += fullFit.gInvXtX[i][j] * x0[j];
            vTerm += x0[i] * s;
          }
          const se = Math.sqrt(Math.max(0, msError * vTerm));
          return { est, se, ciLo: est - tCrit * se, ciHi: est + tCrit * se };
        };

        const gmRes = evalContrast(buildEMMVector(factorsMeta, covMeans, design.terms, pCols, new Map(), includeIntercept));
        emRows.push({ factor: "Grand Mean", level: "—", mean: gmRes.est, se: gmRes.se, ciLo: gmRes.ciLo, ciHi: gmRes.ciHi });

        for (let f = 0; f < factorsMeta.length; f++) {
          const info = factorsMeta[f];
          info.levels.forEach((lvl, idx) => {
            const x0 = buildEMMVector(factorsMeta, covMeans, design.terms, pCols, new Map([[f, lvl.key]]), includeIntercept);
            const res = evalContrast(x0);
            emRows.push({ factor: idx === 0 ? info.name : "", level: lvl.label, mean: res.est, se: res.se, ciLo: res.ciLo, ciHi: res.ciHi });
          });
        }

        blocks.push({
          id: `tbl_emmeans_${yIdx}`,
          type: "table",
          title: isMultivariate ? `Estimated Marginal Means — ${yName}` : `Estimated Marginal Means (${yName})`,
          columns: [
            { key: "factor", label: "Factor", align: "left", format: "text" },
            { key: "level", label: "Level", align: "left", format: "text" },
            { key: "mean", label: "Marginal Mean", align: "right", format: "number", decimals: 3 },
            { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
            { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
            { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
          ],
          rows: emRows,
          footnotes: [covNote]
        });

        if (includeInteractions && factorsMeta.length >= 2) {
          for (let fA = 0; fA < factorsMeta.length; fA++) {
            for (let fB = fA + 1; fB < factorsMeta.length; fB++) {
              const infoA = factorsMeta[fA];
              const infoB = factorsMeta[fB];
              const intRows = [];
              for (const lvlA of infoA.levels) {
                infoB.levels.forEach((lvlB, bIdx) => {
                  const x0 = buildEMMVector(
                    factorsMeta,
                    covMeans,
                    design.terms,
                    pCols,
                    new Map([[fA, lvlA.key], [fB, lvlB.key]]),
                    includeIntercept
                  );
                  const res = evalContrast(x0);
                  intRows.push({
                    lvlA: bIdx === 0 ? lvlA.label : "",
                    lvlB: lvlB.label,
                    mean: res.est,
                    se: res.se,
                    ciLo: res.ciLo,
                    ciHi: res.ciHi
                  });
                });
              }

              blocks.push({
                id: `tbl_emmeans_int_${yIdx}_${fA}_${fB}`,
                type: "table",
                title: `Estimated Marginal Means: ${infoA.name} * ${infoB.name}${isMultivariate ? ` — ${yName}` : ` (${yName})`}`,
                columns: [
                  { key: "lvlA", label: infoA.name, align: "left", format: "text" },
                  { key: "lvlB", label: infoB.name, align: "left", format: "text" },
                  { key: "mean", label: "Marginal Mean", align: "right", format: "number", decimals: 3 },
                  { key: "se", label: "SE", align: "right", format: "number", decimals: 3 },
                  { key: "ciLo", label: `${ciTag} Lower`, align: "right", format: "number", decimals: 3 },
                  { key: "ciHi", label: `${ciTag} Upper`, align: "right", format: "number", decimals: 3 }
                ],
                rows: intRows,
                footnotes: [covNote]
              });
            }
          }
        }
      }
    }

    // ------------------------------------------------------------------------
    // 12. POST-HOC MULTIPLE COMPARISONS (SPSS OBSERVED/WLS & JASP EMM MODES)
    // ------------------------------------------------------------------------
    if (opts.runPostHoc && hasFactors) {
      const selectedMethods = [];
      if (opts.phTukey) selectedMethods.push("Tukey HSD");
      if (opts.phBonferroni) selectedMethods.push("Bonferroni");
      if (opts.phSidak) selectedMethods.push("Šidák");
      if (opts.phHolm) selectedMethods.push("Holm");
      if (opts.phScheffe) selectedMethods.push("Scheffé");
      if (opts.phLsd) selectedMethods.push("Fisher's LSD");
      if (opts.phGamesHowell) selectedMethods.push("Games-Howell");

      if (selectedMethods.length > 0) {
        const useObservedBasis = (opts.postHocBasis !== "emmeans") && !hasCovariates;

        for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
          const yName = yVars[yIdx];
          const yv = yCols[yIdx];
          const msError = fullFit.E[yIdx][yIdx] / fullFit.dfError;
          const dfError = fullFit.dfError;
          const bVec = fullFit.B.map(row => row[yIdx]);

          for (let f = 0; f < factorsMeta.length; f++) {
            const info = factorsMeta[f];
            const k = info.levels.length;
            const nPairs = (k * (k - 1)) / 2;

            const xVectors = info.levels.map(lv =>
              buildEMMVector(factorsMeta, covMeans, design.terms, pCols, new Map([[f, lv.key]]), includeIntercept)
            );
            const rawGroups = info.levels.map(lv => {
              const vals = [];
              let wTotal = 0;
              let wyTotal = 0;
              for (let r = 0; r < n; r++) {
                if (factorColData[f][r] === lv.key) {
                  vals.push(yv[r]);
                  const w = weights ? weights[r] : 1;
                  wTotal += w;
                  wyTotal += w * yv[r];
                }
              }
              return { vals, wTotal, wMean: wTotal > EPS ? wyTotal / wTotal : NaN };
            });

            const qCritTukey = opts.phTukey ? studentizedRangeQuantile(1 - alpha, k, dfError) : null;
            const tCritBonf = opts.phBonferroni ? studentTQuantile(1 - alpha / (2 * nPairs), dfError) : null;
            const alphaSidak = 1 - Math.pow(1 - alpha, 1 / nPairs);
            const tCritSidak = opts.phSidak ? studentTQuantile(1 - alphaSidak / 2, dfError) : null;
            const multScheffe = opts.phScheffe ? Math.sqrt((k - 1) * fQuantile(1 - alpha, k - 1, dfError)) : null;

            const basePairs = [];
            for (let i = 0; i < k; i++) {
              for (let j = i + 1; j < k; j++) {
                let diff, se;
                if (useObservedBasis) {
                  diff = rawGroups[i].wMean - rawGroups[j].wMean;
                  se = Math.sqrt(msError * (1 / rawGroups[i].wTotal + 1 / rawGroups[j].wTotal));
                } else {
                  const cVec = xVectors[i].map((v, idx) => v - xVectors[j][idx]);
                  diff = 0;
                  for (let idx = 0; idx < pCols; idx++) diff += cVec[idx] * bVec[idx];
                  let quad = 0;
                  for (let rIdx = 0; rIdx < pCols; rIdx++) {
                    let s = 0;
                    for (let cIdx = 0; cIdx < pCols; cIdx++) s += fullFit.gInvXtX[rIdx][cIdx] * cVec[cIdx];
                    quad += cVec[rIdx] * s;
                  }
                  se = Math.sqrt(Math.max(0, msError * quad));
                }

                const tStat = se > EPS ? diff / se : 0;
                const qStat = Math.abs(tStat) * Math.SQRT2;
                const fScheffe = (tStat * tStat) / (k - 1);
                const pLsd = studentTPValueTwoTailed(Math.abs(tStat), dfError);
                const pSidak = pLsd <= 0 ? 0 : (pLsd >= 1 ? 1 : 1 - Math.exp(nPairs * Math.log1p(-pLsd)));

                let gh = null;
                if (opts.phGamesHowell && rawGroups[i].vals.length >= 2 && rawGroups[j].vals.length >= 2) {
                  const gA = rawGroups[i].vals, gB = rawGroups[j].vals;
                  const vA = sampleVariance(gA), vB = sampleVariance(gB);
                  const ghDiff = mean(gA) - mean(gB);
                  const seSq = vA / gA.length + vB / gB.length;
                  const ghSe = Math.sqrt(Math.max(0, seSq));
                  if (ghSe > EPS) {
                    const ghT = ghDiff / ghSe;
                    const ghQ = Math.abs(ghT) * Math.SQRT2;
                    const dfDen = Math.pow(vA / gA.length, 2) / (gA.length - 1) +
                                  Math.pow(vB / gB.length, 2) / (gB.length - 1);
                    const ghDf = dfDen > EPS ? (seSq * seSq) / dfDen : dfError;
                    const ghP = studentizedRangePValue(ghQ, k, ghDf);
                    const ghQCrit = studentizedRangeQuantile(1 - alpha, k, ghDf);
                    const ghMargin = (ghQCrit / Math.SQRT2) * ghSe;
                    gh = { diff: ghDiff, se: ghSe, q: ghQ, df: ghDf, p: ghP, ciLo: ghDiff - ghMargin, ciHi: ghDiff + ghMargin };
                  }
                }

                basePairs.push({
                  lvlI: info.levels[i].label,
                  lvlJ: info.levels[j].label,
                  diff,
                  se,
                  t: tStat,
                  q: qStat,
                  fScheffe,
                  pLsd,
                  pBonf: Math.min(1, pLsd * nPairs),
                  pSidak,
                  pTukey: opts.phTukey ? studentizedRangePValue(qStat, k, dfError) : null,
                  pScheffe: opts.phScheffe ? fPValue(fScheffe, k - 1, dfError) : null,
                  pHolm: pLsd,
                  gh
                });
              }
            }

            if (opts.phHolm) {
              const order = basePairs.map((p, idx) => ({ idx, p: p.pLsd })).sort((a, b) => a.p - b.p);
              let runningMax = 0;
              for (let rankIdx = 0; rankIdx < order.length; rankIdx++) {
                const adj = Math.min(1, order[rankIdx].p * (order.length - rankIdx));
                runningMax = Math.max(runningMax, adj);
                basePairs[order[rankIdx].idx].pHolm = runningMax;
              }
            }

            const mcRows = [];
            for (const method of selectedMethods) {
              basePairs.forEach((pr, idx) => {
                const mLabel = idx === 0 ? method : "";
                if (method === "Tukey HSD") {
                  const margin = (qCritTukey / Math.SQRT2) * pr.se;
                  mcRows.push({
                    method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ,
                    diff: pr.diff, se: pr.se, stat: pr.q, df: dfError, p: pr.pTukey,
                    ciLo: pr.diff - margin, ciHi: pr.diff + margin
                  });
                } else if (method === "Bonferroni") {
                  const margin = tCritBonf * pr.se;
                  mcRows.push({
                    method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ,
                    diff: pr.diff, se: pr.se, stat: pr.t, df: dfError, p: pr.pBonf,
                    ciLo: pr.diff - margin, ciHi: pr.diff + margin
                  });
                } else if (method === "Šidák") {
                  const margin = tCritSidak * pr.se;
                  mcRows.push({
                    method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ,
                    diff: pr.diff, se: pr.se, stat: pr.t, df: dfError, p: pr.pSidak,
                    ciLo: pr.diff - margin, ciHi: pr.diff + margin
                  });
                } else if (method === "Holm") {
                  const margin = tCrit * pr.se;
                  mcRows.push({
                    method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ,
                    diff: pr.diff, se: pr.se, stat: pr.t, df: dfError, p: pr.pHolm,
                    ciLo: pr.diff - margin, ciHi: pr.diff + margin
                  });
                } else if (method === "Scheffé") {
                  const margin = multScheffe * pr.se;
                  mcRows.push({
                    method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ,
                    diff: pr.diff, se: pr.se, stat: pr.fScheffe, df: dfError, p: pr.pScheffe,
                    ciLo: pr.diff - margin, ciHi: pr.diff + margin
                  });
                } else if (method === "Fisher's LSD") {
                  const margin = tCrit * pr.se;
                  mcRows.push({
                    method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ,
                    diff: pr.diff, se: pr.se, stat: pr.t, df: dfError, p: pr.pLsd,
                    ciLo: pr.diff - margin, ciHi: pr.diff + margin
                  });
                } else if (method === "Games-Howell") {
                  mcRows.push({
                    method: mLabel, lvlI: pr.lvlI, lvlJ: pr.lvlJ,
                    diff: pr.gh?.diff ?? null, se: pr.gh?.se ?? null,
                    stat: pr.gh?.q ?? null, df: pr.gh?.df ?? null, p: pr.gh?.p ?? null,
                    ciLo: pr.gh?.ciLo ?? null, ciHi: pr.gh?.ciHi ?? null
                  });
                }
              });
            }

            const mcNotes = [
              "Note. Statistic reports Studentized Range q for Tukey HSD and Games-Howell, F for Scheffé (df1 = k - 1), and t for Bonferroni, Šidák, Holm, and Fisher's LSD."
            ];
            if (useObservedBasis) {
              mcNotes.push(
                wlsVar
                  ? `Equal-variance methods computed from WLS-weighted group means using model MSE = ${msError.toFixed(3)} (SPSS GLM Post-Hoc specification).`
                  : `Equal-variance methods computed from observed group means using model MSE = ${msError.toFixed(3)} (SPSS GLM Post-Hoc specification).`
              );
            } else {
              mcNotes.push("Equal-variance methods are computed from Estimated Marginal Means (JASP / Covariate-adjusted specification).");
            }
            if (opts.phGamesHowell) {
              mcNotes.push("Games-Howell does not assume equal variances; computed from unadjusted group means with Welch-Satterthwaite df.");
            }

            blocks.push({
              id: `tbl_posthoc_${yIdx}_${f}`,
              type: "table",
              title: `Multiple Comparisons (Post-Hoc) — ${info.name}${isMultivariate ? ` (${yName})` : ""}`,
              columns: [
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
              ],
              rows: mcRows,
              footnotes: mcNotes
            });
          }
        }
      }
    }

    // ------------------------------------------------------------------------
    // 13. PLOTS
    // ------------------------------------------------------------------------
    for (let yIdx = 0; yIdx < yVars.length; yIdx++) {
      const yName = yVars[yIdx];
      const msError = fullFit.E[yIdx][yIdx] / fullFit.dfError;
      const see = Math.sqrt(Math.max(EPS, msError));
      const bVec = fullFit.B.map(row => row[yIdx]);
      const predicted = fullFit.fitted.map(row => row[yIdx]);
      const stdResiduals = fullFit.weightedResiduals.map(row => row[yIdx] / see);

      if (opts.plotProfile && hasFactors) {
        const f1 = factorsMeta[0];
        const f2 = factorsMeta.length >= 2 ? factorsMeta[1] : null;
        const evalEMM = (assign) => {
          const x0 = buildEMMVector(factorsMeta, covMeans, design.terms, pCols, assign, includeIntercept);
          let est = 0;
          for (let j = 0; j < pCols; j++) est += x0[j] * bVec[j];
          let vTerm = 0;
          for (let i = 0; i < pCols; i++) {
            let s = 0;
            for (let j = 0; j < pCols; j++) s += fullFit.gInvXtX[i][j] * x0[j];
            vTerm += x0[i] * s;
          }
          const se = Math.sqrt(Math.max(0, msError * vTerm));
          return { mean: est, ciLo: est - tCrit * se, ciHi: est + tCrit * se };
        };

        const seriesData = f2
          ? f2.levels.map(l2 => ({ label: l2.label, points: f1.levels.map(l1 => evalEMM(new Map([[0, l1.key], [1, l2.key]]))) }))
          : [{ label: yName, points: f1.levels.map(l1 => evalEMM(new Map([[0, l1.key]]))) }];

        blocks.push({
          id: `chart_profile_${yIdx}`,
          type: "chart",
          title: `Profile Plot of Estimated Marginal Means — ${yName}`,
          renderType: "svg",
          svg: buildProfilePlotSVG({ yLabel: yName, factor1: f1, factor2: f2, seriesData, ciLabel: ciTag }),
          footnotes: [
            hasCovariates
              ? `Note. Marginal means evaluated at covariate grand mean(s) with ${ciTag} error bars.`
              : `Note. Error bars represent ${ciTag}.`
          ]
        });
      }

      if (opts.plotQQ) {
        blocks.push({
          id: `chart_qq_${yIdx}`,
          type: "chart",
          title: `Q-Q Plot of Standardized Residuals — ${yName}`,
          renderType: "svg",
          svg: buildQQPlotSVG(stdResiduals, yName),
          footnotes: []
        });
      }

      if (opts.plotResidPred) {
        blocks.push({
          id: `chart_resid_pred_${yIdx}`,
          type: "chart",
          title: `Residuals vs. Predicted Plot — ${yName}`,
          renderType: "svg",
          svg: buildResidPredPlotSVG(predicted, stdResiduals, yName),
          footnotes: []
        });
      }
    }

    return {
      title: `General Linear Model — ${modelKind}`,
      subtitle: subtitleParts.join(" | "),
      meta: { nUsed: n, nExcluded: nExcludedTotal },
      blocks
    };
  }
};
