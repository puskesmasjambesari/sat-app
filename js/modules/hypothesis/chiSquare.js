/**
 * chiSquare.js
 * Chi-Square Tests & Nominal Crosstabulation module for SAT v1.3.
 * Compliant with SPSS Crosstabs & JASP Contingency Tables numerical standards.
 */

import {
  sortCategories,
  isCategoryValueNumeric,
  buildContingencyTable,
  computeChiSquareTests,
  computeMonteCarloExact,
  computeSymmetricMeasures,
  computeDirectionalMeasures,
  computeRiskEstimate,
  computeMcNemarBowker,
  computeCohensKappa,
  computeMantelHaenszel,
  computeColumnProportionsZTest,
  buildClusteredBarSVG
} from "./chiSquareCore.js";

const MAX_UNIQUE_CATEGORIES = 50;

/* ==========================================================================
   HELPER TABLE BUILDERS (APA JSON SCHEMA)
   ========================================================================== */

function fmtFixed(val, decimals = 3) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "";
  return val.toFixed(decimals);
}

function buildCrosstabBlock(id, ct, opt, layerSuffix = "") {
  const {
    rowVar, colVar, R, C, N,
    rowLabels, colLabels, obs, expected, rowTotals, colTotals,
    rowPct, colPct, totalPct, unstdResid, stdResid, adjResid
  } = ct;

  const activeMetrics = [];
  if (opt.obsCount) activeMetrics.push({ key: "count", label: "Count" });
  if (opt.expCount) activeMetrics.push({ key: "expected", label: "Expected Count" });
  if (opt.rowPct) activeMetrics.push({ key: "rowPct", label: `% within ${rowVar}` });
  if (opt.colPct) activeMetrics.push({ key: "colPct", label: `% within ${colVar}` });
  if (opt.totalPct) activeMetrics.push({ key: "totalPct", label: "% of Total" });
  if (opt.unstdResid) activeMetrics.push({ key: "unstdResid", label: "Residual" });
  if (opt.stdResid) activeMetrics.push({ key: "stdResid", label: "Std. Residual" });
  if (opt.adjResid) activeMetrics.push({ key: "adjResid", label: "Adjusted Residual" });

  // Fallback to observed count if user unchecked all cell metrics
  if (activeMetrics.length === 0) {
    activeMetrics.push({ key: "count", label: "Count" });
  }

  const singleCountOnly = activeMetrics.length === 1 && activeMetrics[0].key === "count";
  const columns = [{ key: "rowCat", label: rowVar, align: "left", format: "text" }];

  if (!singleCountOnly) {
    columns.push({ key: "metric", label: "Metric", align: "left", format: "text" });
  }

  for (let j = 0; j < C; j++) {
    columns.push({
      key: `c_${j}`,
      label: `${colLabels[j]}`,
      align: "right",
      format: singleCountOnly ? "integer" : "text"
    });
  }
  columns.push({
    key: "total",
    label: "Total",
    align: "right",
    format: singleCountOnly ? "integer" : "text"
  });

  const rows = [];

  for (let i = 0; i < R; i++) {
    for (let m = 0; m < activeMetrics.length; m++) {
      const met = activeMetrics[m];
      const rowObj = {
        rowCat: m === 0 ? rowLabels[i] : ""
      };
      if (!singleCountOnly) rowObj.metric = met.label;

      for (let j = 0; j < C; j++) {
        if (singleCountOnly) {
          rowObj[`c_${j}`] = obs[i][j];
        } else {
          switch (met.key) {
            case "count":
              rowObj[`c_${j}`] = String(obs[i][j]);
              break;
            case "expected":
              rowObj[`c_${j}`] = expected[i][j].toFixed(1);
              break;
            case "rowPct":
              rowObj[`c_${j}`] = `${rowPct[i][j].toFixed(1)}%`;
              break;
            case "colPct":
              rowObj[`c_${j}`] = `${colPct[i][j].toFixed(1)}%`;
              break;
            case "totalPct":
              rowObj[`c_${j}`] = `${totalPct[i][j].toFixed(1)}%`;
              break;
            case "unstdResid":
              rowObj[`c_${j}`] = unstdResid[i][j].toFixed(1);
              break;
            case "stdResid":
              rowObj[`c_${j}`] = fmtFixed(stdResid[i][j], 1);
              break;
            case "adjResid":
              rowObj[`c_${j}`] = fmtFixed(adjResid[i][j], 1);
              break;
          }
        }
      }

      if (singleCountOnly) {
        rowObj.total = rowTotals[i];
      } else {
        switch (met.key) {
          case "count":
            rowObj.total = String(rowTotals[i]);
            break;
          case "expected":
            rowObj.total = rowTotals[i].toFixed(1);
            break;
          case "rowPct":
            rowObj.total = rowTotals[i] > 0 ? "100.0%" : "0.0%";
            break;
          case "colPct":
          case "totalPct":
            rowObj.total = N > 0 ? `${((rowTotals[i] / N) * 100).toFixed(1)}%` : "0.0%";
            break;
          default:
            rowObj.total = "";
        }
      }
      rows.push(rowObj);
    }
  }

  // Grand Total rows (skip residual metrics on Total row)
  const totalMetrics = activeMetrics.filter(
    (m) => m.key !== "unstdResid" && m.key !== "stdResid" && m.key !== "adjResid"
  );
  for (let m = 0; m < totalMetrics.length; m++) {
    const met = totalMetrics[m];
    const rowObj = { rowCat: m === 0 ? "Total" : "" };
    if (!singleCountOnly) rowObj.metric = met.label;

    for (let j = 0; j < C; j++) {
      if (singleCountOnly) {
        rowObj[`c_${j}`] = colTotals[j];
      } else {
        switch (met.key) {
          case "count":
            rowObj[`c_${j}`] = String(colTotals[j]);
            break;
          case "expected":
            rowObj[`c_${j}`] = colTotals[j].toFixed(1);
            break;
          case "rowPct":
          case "totalPct":
            rowObj[`c_${j}`] = N > 0 ? `${((colTotals[j] / N) * 100).toFixed(1)}%` : "0.0%";
            break;
          case "colPct":
            rowObj[`c_${j}`] = colTotals[j] > 0 ? "100.0%" : "0.0%";
            break;
        }
      }
    }

    if (singleCountOnly) {
      rowObj.total = N;
    } else {
      switch (met.key) {
        case "count":
          rowObj.total = String(N);
          break;
        case "expected":
          rowObj.total = N.toFixed(1);
          break;
        default:
          rowObj.total = N > 0 ? "100.0%" : "0.0%";
      }
    }
    rows.push(rowObj);
  }

  return {
    id,
    type: "table",
    title: `Crosstabulation: ${rowVar} × ${colVar}${layerSuffix}`,
    columns,
    rows,
    footnotes: [`Columns represent categories of ${colVar}.`]
  };
}

function buildChiSquareBlock(id, ct, chiTests, mcRes, layerSuffix = "") {
  const { rowVar, colVar } = ct;
  if (!chiTests.computable) {
    return {
      id,
      type: "notice",
      level: "warning",
      message: `Chi-Square Tests (${rowVar} × ${colVar}${layerSuffix}): ${chiTests.reason}`
    };
  }

  const showFisherCols = chiTests.is2x2;
  const showMCCols = Boolean(mcRes && mcRes.computable);

  const columns = [
    { key: "test", label: "Test", align: "left", format: "text" },
    { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
    { key: "df", label: "df", align: "right", format: "integer" },
    { key: "pAsymp", label: "Asymp. Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 }
  ];

  if (showFisherCols) {
    columns.push(
      { key: "pExact2", label: "Exact Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 },
      { key: "pExact1", label: "Exact Sig. (1-sided)", align: "right", format: "pvalue", decimals: 3 }
    );
  }
  if (showMCCols) {
    columns.push(
      { key: "pMC", label: "Monte Carlo Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 },
      { key: "mcLow", label: "99% MC CI Lower", align: "right", format: "pvalue", decimals: 3 },
      { key: "mcHigh", label: "99% MC CI Upper", align: "right", format: "pvalue", decimals: 3 }
    );
  }

  const rows = [];

  // 1. Pearson Chi-Square
  const rPearson = {
    test: "Pearson Chi-Square",
    value: chiTests.pearson,
    df: chiTests.df,
    pAsymp: chiTests.pPearson
  };
  if (showMCCols) {
    rPearson.pMC = mcRes.pearson.p;
    rPearson.mcLow = mcRes.pearson.ciLow;
    rPearson.mcHigh = mcRes.pearson.ciHigh;
  }
  rows.push(rPearson);

  // 2. Continuity Correction (2x2 only)
  if (chiTests.is2x2) {
    rows.push({
      test: "Continuity Correction",
      value: chiTests.yates,
      df: 1,
      pAsymp: chiTests.pYates
    });
  }

  // 3. Likelihood Ratio
  const rLR = {
    test: "Likelihood Ratio",
    value: chiTests.likelihoodRatio,
    df: chiTests.df,
    pAsymp: chiTests.pLR
  };
  if (showMCCols) {
    rLR.pMC = mcRes.likelihoodRatio.p;
    rLR.mcLow = mcRes.likelihoodRatio.ciLow;
    rLR.mcHigh = mcRes.likelihoodRatio.ciHigh;
  }
  rows.push(rLR);

  // 4. Fisher's Exact Test (2x2) or Fisher-Freeman-Halton Monte Carlo (R x C)
  if (chiTests.is2x2 && chiTests.fisher) {
    rows.push({
      test: "Fisher's Exact Test",
      value: null,
      df: null,
      pAsymp: null,
      pExact2: chiTests.fisher.pTwoSided,
      pExact1: chiTests.fisher.pOneSided
    });
  } else if (showMCCols) {
    rows.push({
      test: "Fisher-Freeman-Halton Exact Test",
      value: null,
      df: null,
      pAsymp: null,
      pMC: mcRes.fisherFreemanHalton.p,
      mcLow: mcRes.fisherFreemanHalton.ciLow,
      mcHigh: mcRes.fisherFreemanHalton.ciHigh
    });
  }

  // 5. Linear-by-Linear Association (numeric variables only)
  if (chiTests.linearByLinear !== null) {
    rows.push({
      test: "Linear-by-Linear Association",
      value: chiTests.linearByLinear,
      df: 1,
      pAsymp: chiTests.pLinear
    });
  }

  // 6. N of Valid Cases
  rows.push({
    test: "N of Valid Cases",
    value: chiTests.N,
    df: null,
    pAsymp: null
  });

  const footnotes = [
    `a. ${chiTests.cochran.lt5Count} cells (${chiTests.cochran.lt5Pct.toFixed(1)}%) have expected count less than 5. The minimum expected count is ${chiTests.cochran.minExpected.toFixed(2)}.`
  ];
  if (chiTests.is2x2) {
    footnotes.push("b. Continuity Correction is computed only for a 2×2 table.");
  }
  if (chiTests.linearByLinear === null) {
    footnotes.push("Linear-by-Linear Association is computed only when both variables are numeric.");
  }
  if (showMCCols) {
    footnotes.push(`Monte Carlo significance is based on ${mcRes.samples} sampled tables with fixed seed ${mcRes.seed}.`);
  }

  return {
    id,
    type: "table",
    title: `Chi-Square Tests: ${rowVar} × ${colVar}${layerSuffix}`,
    columns,
    rows,
    footnotes
  };
}

function buildSymmetricBlock(id, ct, sym, layerSuffix = "") {
  return {
    id,
    type: "table",
    title: `Symmetric Measures: ${ct.rowVar} × ${ct.colVar}${layerSuffix}`,
    columns: [
      { key: "type", label: "Type", align: "left", format: "text" },
      { key: "measure", label: "Measure", align: "left", format: "text" },
      { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
      { key: "p", label: "Approximate Significance", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: [
      { type: "Nominal by Nominal", measure: "Phi", value: sym.phi, p: sym.approxSig },
      { type: "", measure: "Cramér's V", value: sym.cramerV, p: sym.approxSig },
      { type: "", measure: "Contingency Coefficient", value: sym.contingencyCoeff, p: sym.approxSig },
      { type: "N of Valid Cases", measure: "", value: ct.N, p: null }
    ],
    footnotes: ["Approximate significance is based on Pearson Chi-Square distribution."]
  };
}

function buildDirectionalBlock(id, ct, dir, layerSuffix = "") {
  const { rowVar, colVar } = ct;
  return {
    id,
    type: "table",
    title: `Directional Measures: ${rowVar} × ${colVar}${layerSuffix}`,
    columns: [
      { key: "measure", label: "Nominal by Nominal", align: "left", format: "text" },
      { key: "dep", label: "Dependency", align: "left", format: "text" },
      { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
      { key: "ase", label: "Asymp. SE", align: "right", format: "number", decimals: 3 },
      { key: "approxT", label: "Approx. T", align: "right", format: "number", decimals: 3 },
      { key: "approxSig", label: "Approx. Sig.", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: [
      {
        measure: "Lambda",
        dep: "Symmetric",
        value: dir.lambda.symmetric.value,
        ase: dir.lambda.symmetric.ase1,
        approxT: dir.lambda.symmetric.approxT,
        approxSig: dir.lambda.symmetric.approxSig
      },
      {
        measure: "",
        dep: `${rowVar} Dependent`,
        value: dir.lambda.rowDep.value,
        ase: dir.lambda.rowDep.ase1,
        approxT: dir.lambda.rowDep.approxT,
        approxSig: dir.lambda.rowDep.approxSig
      },
      {
        measure: "",
        dep: `${colVar} Dependent`,
        value: dir.lambda.colDep.value,
        ase: dir.lambda.colDep.ase1,
        approxT: dir.lambda.colDep.approxT,
        approxSig: dir.lambda.colDep.approxSig
      },
      {
        measure: "Goodman and Kruskal tau",
        dep: `${rowVar} Dependent`,
        value: dir.tau.rowDep.value,
        ase: dir.tau.rowDep.ase1,
        approxT: null,
        approxSig: dir.tau.rowDep.approxSig
      },
      {
        measure: "",
        dep: `${colVar} Dependent`,
        value: dir.tau.colDep.value,
        ase: dir.tau.colDep.ase1,
        approxT: null,
        approxSig: dir.tau.colDep.approxSig
      },
      {
        measure: "Uncertainty Coefficient",
        dep: "Symmetric",
        value: dir.uncertainty.symmetric.value,
        ase: dir.uncertainty.symmetric.ase1,
        approxT: dir.uncertainty.symmetric.approxT,
        approxSig: dir.uncertainty.symmetric.approxSig
      },
      {
        measure: "",
        dep: `${rowVar} Dependent`,
        value: dir.uncertainty.rowDep.value,
        ase: dir.uncertainty.rowDep.ase1,
        approxT: dir.uncertainty.rowDep.approxT,
        approxSig: dir.uncertainty.rowDep.approxSig
      },
      {
        measure: "",
        dep: `${colVar} Dependent`,
        value: dir.uncertainty.colDep.value,
        ase: dir.uncertainty.colDep.ase1,
        approxT: dir.uncertainty.colDep.approxT,
        approxSig: dir.uncertainty.colDep.approxSig
      }
    ],
    footnotes: [
      "Asymp. SE does not assume the null hypothesis. Approx. T uses the asymptotic standard error assuming the null hypothesis.",
      "Goodman and Kruskal tau significance is based on the chi-square approximation; Uncertainty Coefficient significance is based on the likelihood ratio chi-square."
    ]
  };
}

function buildRiskBlock(id, ct, risk, includeLogOR, layerSuffix = "") {
  const { rowVar, colVar } = ct;
  if (!risk.computable) {
    return {
      id,
      type: "notice",
      level: "info",
      message: `Risk Estimate (${rowVar} × ${colVar}${layerSuffix}): ${risk.reason}`
    };
  }

  const ciLbl = `${risk.ciLevel}% CI`;
  const rows = [
    {
      estimator: `Odds Ratio for ${rowVar} (${risk.rowLabels[0]} / ${risk.rowLabels[1]})`,
      value: risk.oddsRatio.value,
      ciLow: risk.oddsRatio.ciLow,
      ciHigh: risk.oddsRatio.ciHigh
    }
  ];

  if (includeLogOR) {
    rows.push({
      estimator: `Log Odds Ratio (SE = ${fmtFixed(risk.logOddsRatio.se, 3) || "—"})`,
      value: risk.logOddsRatio.value,
      ciLow: risk.logOddsRatio.ciLow,
      ciHigh: risk.logOddsRatio.ciHigh
    });
  }

  rows.push(
    {
      estimator: `For cohort ${colVar} = ${risk.colLabels[0]}`,
      value: risk.rrCol1.value,
      ciLow: risk.rrCol1.ciLow,
      ciHigh: risk.rrCol1.ciHigh
    },
    {
      estimator: `For cohort ${colVar} = ${risk.colLabels[1]}`,
      value: risk.rrCol2.value,
      ciLow: risk.rrCol2.ciLow,
      ciHigh: risk.rrCol2.ciHigh
    },
    {
      estimator: "N of Valid Cases",
      value: risk.N,
      ciLow: null,
      ciHigh: null
    }
  );

  const footnotes = [];
  if (risk.appliedHaldane) {
    footnotes.push("Haldane-Anscombe (+0.5) correction applied to all cells due to zero cell count.");
  } else if (risk.hasZeroCell) {
    footnotes.push("One or more cells contain zero counts; enable Haldane-Anscombe (+0.5) correction if finite ratio bounds are required.");
  }

  return {
    id,
    type: "table",
    title: `Risk Estimate: ${rowVar} × ${colVar}${layerSuffix}`,
    columns: [
      { key: "estimator", label: "Estimator", align: "left", format: "text" },
      { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
      { key: "ciLow", label: `${ciLbl} Lower`, align: "right", format: "number", decimals: 3 },
      { key: "ciHigh", label: `${ciLbl} Upper`, align: "right", format: "number", decimals: 3 }
    ],
    rows,
    footnotes
  };
}

function buildMcNemarBlock(id, ct, mcn, layerSuffix = "") {
  const { rowVar, colVar } = ct;
  if (!mcn.computable) {
    return {
      id,
      type: "notice",
      level: "info",
      message: `McNemar Test (${rowVar} × ${colVar}${layerSuffix}): ${mcn.reason}`
    };
  }

  if (mcn.is2x2) {
    return {
      id,
      type: "table",
      title: `McNemar Test: ${rowVar} × ${colVar}${layerSuffix}`,
      columns: [
        { key: "test", label: "Test", align: "left", format: "text" },
        { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "pAsymp", label: "Asymp. Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 },
        { key: "pExact", label: "Exact Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: [
        {
          test: "McNemar Test",
          value: mcn.chiSqCC,
          df: mcn.df,
          pAsymp: mcn.pAsymp,
          pExact: mcn.pExact
        },
        { test: "N of Valid Cases", value: mcn.N, df: null, pAsymp: null, pExact: null }
      ],
      footnotes: [
        "Exact Sig. (2-sided) uses the exact binomial distribution; Value uses continuity-corrected Chi-Square."
      ]
    };
  }

  return {
    id,
    type: "table",
    title: `McNemar-Bowker Test of Symmetry: ${rowVar} × ${colVar}${layerSuffix}`,
    columns: [
      { key: "test", label: "Test", align: "left", format: "text" },
      { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
      { key: "df", label: "df", align: "right", format: "integer" },
      { key: "pAsymp", label: "Asymp. Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: [
      { test: "McNemar-Bowker Test", value: mcn.stat, df: mcn.df, pAsymp: mcn.pAsymp },
      { test: "N of Valid Cases", value: mcn.N, df: null, pAsymp: null }
    ],
    footnotes: []
  };
}

function buildKappaBlock(id, ct, kap, layerSuffix = "") {
  const { rowVar, colVar } = ct;
  if (!kap.computable) {
    return {
      id,
      type: "notice",
      level: "info",
      message: `Symmetric Agreement — Kappa (${rowVar} × ${colVar}${layerSuffix}): ${kap.reason}`
    };
  }

  return {
    id,
    type: "table",
    title: `Symmetric Measures (Agreement): ${rowVar} × ${colVar}${layerSuffix}`,
    columns: [
      { key: "measure", label: "Measure of Agreement", align: "left", format: "text" },
      { key: "value", label: "Value", align: "right", format: "number", decimals: 3 },
      { key: "ase", label: "Asymp. SE", align: "right", format: "number", decimals: 3 },
      { key: "approxT", label: "Approx. T", align: "right", format: "number", decimals: 3 },
      { key: "approxSig", label: "Approx. Sig.", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: [
      {
        measure: "Cohen's Kappa",
        value: kap.kappa,
        ase: kap.ase1,
        approxT: kap.approxT,
        approxSig: kap.approxSig
      },
      { measure: "N of Valid Cases", value: kap.N, ase: null, approxT: null, approxSig: null }
    ],
    footnotes: [
      "Asymp. SE does not assume the null hypothesis; Approx. T uses the asymptotic standard error assuming the null hypothesis."
    ]
  };
}

function buildColPropBlock(id, ct, comps, layerSuffix = "") {
  return {
    id,
    type: "table",
    title: `Column Proportions Comparisons (z-Test): ${ct.rowVar} × ${ct.colVar}${layerSuffix}`,
    columns: [
      { key: "rowLabel", label: ct.rowVar, align: "left", format: "text" },
      { key: "pair", label: `${ct.colVar} Pair`, align: "left", format: "text" },
      { key: "prop1", label: "Col 1 (%)", align: "right", format: "number", decimals: 1 },
      { key: "prop2", label: "Col 2 (%)", align: "right", format: "number", decimals: 1 },
      { key: "diff", label: "Diff (%)", align: "right", format: "number", decimals: 1 },
      { key: "z", label: "z", align: "right", format: "number", decimals: 3 },
      { key: "pRaw", label: "p (unadj.)", align: "right", format: "pvalue", decimals: 3 },
      { key: "pBonf", label: "p (Bonferroni)", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: comps,
    footnotes: ["Bonferroni adjustment is applied across all column pairs within each row."]
  };
}

function buildMantelHaenszelBlocks(prefix, rowVar, colVar, layerVar, mh) {
  if (!mh.computable) {
    return [
      {
        id: `${prefix}_mh_notice`,
        type: "notice",
        level: "info",
        message: `Cochran's & Mantel-Haenszel (${rowVar} × ${colVar} | ${layerVar}): ${mh.reason}`
      }
    ];
  }

  const out = [];
  const ciLbl = `${mh.ciLevel}% CI`;

  out.push({
    id: `${prefix}_mh_indep`,
    type: "table",
    title: `Tests of Conditional Independence: ${rowVar} × ${colVar} (Stratified by ${layerVar})`,
    columns: [
      { key: "test", label: "Test", align: "left", format: "text" },
      { key: "chiSq", label: "Chi-Squared", align: "right", format: "number", decimals: 3 },
      { key: "df", label: "df", align: "right", format: "integer" },
      { key: "p", label: "Asymp. Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: [
      { test: "Cochran's", chiSq: mh.cochran.stat, df: mh.cochran.df, p: mh.cochran.p },
      { test: "Mantel-Haenszel", chiSq: mh.mantelHaenszel.stat, df: mh.mantelHaenszel.df, p: mh.mantelHaenszel.p }
    ],
    footnotes: [
      `Computed across ${mh.strataCount} strata of ${layerVar}. Mantel-Haenszel statistic includes a 0.5 continuity correction.`
    ]
  });

  if (mh.homogeneity.df > 0) {
    out.push({
      id: `${prefix}_mh_homog`,
      type: "table",
      title: `Tests of Homogeneity of the Odds Ratio: ${rowVar} × ${colVar} (Stratified by ${layerVar})`,
      columns: [
        { key: "test", label: "Test", align: "left", format: "text" },
        { key: "chiSq", label: "Chi-Squared", align: "right", format: "number", decimals: 3 },
        { key: "df", label: "df", align: "right", format: "integer" },
        { key: "p", label: "Asymp. Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 }
      ],
      rows: [
        {
          test: "Breslow-Day",
          chiSq: mh.homogeneity.breslowDay.stat,
          df: mh.homogeneity.df,
          p: mh.homogeneity.breslowDay.p
        },
        {
          test: "Tarone's",
          chiSq: mh.homogeneity.tarone.stat,
          df: mh.homogeneity.df,
          p: mh.homogeneity.tarone.p
        }
      ],
      footnotes: []
    });
  }

  out.push({
    id: `${prefix}_mh_or`,
    type: "table",
    title: `Mantel-Haenszel Common Odds Ratio Estimate: ${rowVar} × ${colVar} (Stratified by ${layerVar})`,
    columns: [
      { key: "item", label: "Parameter", align: "left", format: "text" },
      { key: "val", label: "Value", align: "right", format: "number", decimals: 3 },
      { key: "ciLow", label: `${ciLbl} Lower`, align: "right", format: "number", decimals: 3 },
      { key: "ciHigh", label: `${ciLbl} Upper`, align: "right", format: "number", decimals: 3 },
      { key: "p", label: "Asymp. Sig. (2-sided)", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: [
      {
        item: "Common Odds Ratio Estimate",
        val: mh.commonOR.estimate,
        ciLow: mh.commonOR.ciLow,
        ciHigh: mh.commonOR.ciHigh,
        p: mh.commonOR.p
      },
      {
        item: "ln(Common Odds Ratio)",
        val: mh.commonOR.lnEstimate,
        ciLow: mh.commonOR.ciLowLn,
        ciHigh: mh.commonOR.ciHighLn,
        p: null
      },
      {
        item: "Standard Error of ln(Estimate)",
        val: mh.commonOR.seLn,
        ciLow: null,
        ciHigh: null,
        p: null
      }
    ],
    footnotes: ["Asymptotic standard error uses the Robins-Breslow-Greenland variance estimator."]
  });

  return out;
}

/* ==========================================================================
   MODULE CONTRACT EXPORT (SAT v1.3)
   ========================================================================== */

export default {
  meta: {
    id: "chi-square",
    name: "Chi-Square & Crosstabs",
    category: "hypothesis",
    engine: "js-sync",
    requiresData: true,
    version: "1.0.0",
    customPanel: false
  },

  slots: [
    {
      id: "rows",
      label: "Row Variable(s)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["nominal", "ordinal", "scale"]
    },
    {
      id: "columns",
      label: "Column Variable(s)",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["nominal", "ordinal", "scale"]
    },
    {
      id: "layer",
      label: "Layer / Stratification Variable (Optional)",
      multiple: false,
      required: false,
      allowedMeasures: ["nominal", "ordinal", "scale"]
    }
  ],

  options: [
    {
      group: "Cells",
      collapsed: false,
      items: [
        { id: "obsCount", type: "checkbox", label: "Observed counts", default: true },
        { id: "expCount", type: "checkbox", label: "Expected counts", default: false },
        { id: "rowPct", type: "checkbox", label: "Row percentages", default: false },
        { id: "colPct", type: "checkbox", label: "Column percentages", default: false },
        { id: "totalPct", type: "checkbox", label: "Total percentages", default: false },
        { id: "unstdResid", type: "checkbox", label: "Unstandardized residuals", default: false },
        { id: "stdResid", type: "checkbox", label: "Standardized residuals", default: false },
        { id: "adjResid", type: "checkbox", label: "Adjusted standardized residuals", default: false }
      ]
    },
    {
      group: "Chi-Square & Nominal Association",
      collapsed: false,
      items: [
        {
          id: "chiSquare",
          type: "checkbox",
          label: "Chi-Square tests (Pearson, Continuity Corr., LR, Fisher's Exact, Linear-by-Linear)",
          default: true
        },
        {
          id: "monteCarlo",
          type: "checkbox",
          label: "Monte Carlo exact p-values (R×C, Fisher-Freeman-Halton)",
          default: false,
          dependsOn: "chiSquare"
        },
        {
          id: "mcSamples",
          type: "number",
          label: "Monte Carlo samples",
          default: 2000,
          min: 500,
          max: 10000,
          step: 500,
          dependsOn: "monteCarlo"
        },
        {
          id: "symmetricMeasures",
          type: "checkbox",
          label: "Symmetric measures (Phi, Cramér's V, Contingency Coefficient)",
          default: false
        },
        {
          id: "directionalMeasures",
          type: "checkbox",
          label: "Directional measures (Lambda, Goodman & Kruskal's Tau, Uncertainty Coeff.)",
          default: false
        },
        {
          id: "compareColProps",
          type: "checkbox",
          label: "Compare column proportions (Bonferroni z-test)",
          default: false
        }
      ]
    },
    {
      group: "Risk, Symmetry & Stratified Tests",
      collapsed: true,
      items: [
        {
          id: "riskEstimate",
          type: "checkbox",
          label: "Risk estimate — Odds Ratio & Relative Risk (2×2)",
          default: false
        },
        {
          id: "logOddsRatio",
          type: "checkbox",
          label: "Include Log Odds Ratio (JASP)",
          default: false,
          dependsOn: "riskEstimate"
        },
        {
          id: "haldaneCorrection",
          type: "checkbox",
          label: "Haldane-Anscombe (+0.5) correction for zero cells",
          default: false,
          dependsOn: "riskEstimate"
        },
        {
          id: "ciLevel",
          type: "number",
          label: "Confidence interval (%)",
          default: 95,
          min: 50,
          max: 99.9,
          step: 1
        },
        {
          id: "mcnemar",
          type: "checkbox",
          label: "McNemar / McNemar-Bowker test (square K×K)",
          default: false
        },
        {
          id: "kappa",
          type: "checkbox",
          label: "Cohen's Kappa agreement (square K×K)",
          default: false
        },
        {
          id: "mantelHaenszel",
          type: "checkbox",
          label: "Cochran's & Mantel-Haenszel statistics (2×2×K with Layer)",
          default: false
        }
      ]
    },
    {
      group: "Plots & Display",
      collapsed: true,
      items: [
        { id: "caseSummary", type: "checkbox", label: "Case processing summary", default: true },
        { id: "barChart", type: "checkbox", label: "Clustered bar chart", default: false },
        {
          id: "barScale",
          type: "select",
          label: "Bar chart Y-axis",
          default: "count",
          dependsOn: "barChart",
          choices: [
            { value: "count", label: "Count" },
            { value: "rowPct", label: "Percentage within Row (%)" }
          ]
        }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const rows = config.slots?.rows || [];
    const cols = config.slots?.columns || [];
    const layer = config.slots?.layer || null;
    const opt = config.options || {};

    if (rows.length < 1) errors.push("Please assign at least one Row Variable.");
    if (cols.length < 1) errors.push("Please assign at least one Column Variable.");

    if (layer && (rows.includes(layer) || cols.includes(layer))) {
      errors.push("Layer variable cannot be the same as a Row or Column variable.");
    }

    const checkVars = [...new Set([...rows, ...cols, ...(layer ? [layer] : [])])];
    for (const vName of checkVars) {
      const meta = dataContext.getVariableMeta(vName);
      if (!meta) {
        errors.push(`Variable "${vName}" was not found in the active dataset.`);
        continue;
      }
      if (meta.uniqueCount > MAX_UNIQUE_CATEGORIES) {
        errors.push(
          `Variable "${vName}" has ${meta.uniqueCount} unique values (maximum ${MAX_UNIQUE_CATEGORIES} supported for crosstabulation).`
        );
      }
      if (meta.validCount < 2) {
        errors.push(`Variable "${vName}" has fewer than 2 valid cases.`);
      }
    }

    for (const r of rows) {
      if (cols.includes(r)) {
        warnings.push(`Variable "${r}" is assigned to both Rows and Columns (diagonal contingency table).`);
      }
    }

    if (opt.mantelHaenszel && !layer) {
      warnings.push("Cochran's and Mantel-Haenszel statistics require a Layer / Stratification variable.");
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config, runtime) {
    const rowVars = config.slots?.rows || [];
    const colVars = config.slots?.columns || [];
    const layerVar = config.slots?.layer || null;
    const opt = config.options || {};
    const ciLevel = Number(opt.ciLevel) || 95;
    const formatValueLabel = (vName, val) => dataContext.formatValueLabel(vName, val);

    const blocks = [];
    const totalDatasetRows = dataContext.meta?.rowCount || 0;
    const caseSummaryRows = [];

    let totalUsedOverall = 0;
    let totalExcludedOverall = 0;
    let pairCounter = 0;

    // Helper to execute all enabled analyses for a single contingency table
    const emitTableSuite = (prefix, ct, layerSuffix = "", layerChartText = "") => {
      blocks.push(buildCrosstabBlock(`${prefix}_ct`, ct, opt, layerSuffix));

      let chiTests = null;
      if (opt.chiSquare || opt.symmetricMeasures || opt.directionalMeasures) {
        chiTests = computeChiSquareTests(ct);
      }

      if (opt.chiSquare) {
        let mcRes = null;
        if (opt.monteCarlo && chiTests.computable) {
          mcRes = computeMonteCarloExact(ct, chiTests, Number(opt.mcSamples) || 2000);
          if (!mcRes.computable && mcRes.reason) {
            blocks.push({
              id: `${prefix}_mc_warn`,
              type: "notice",
              level: "warning",
              message: `Monte Carlo Exact Test (${ct.rowVar} × ${ct.colVar}${layerSuffix}): ${mcRes.reason}`
            });
          }
        }
        blocks.push(buildChiSquareBlock(`${prefix}_chi`, ct, chiTests, mcRes, layerSuffix));
      }

      if (opt.riskEstimate) {
        const risk = computeRiskEstimate(ct, ciLevel, Boolean(opt.haldaneCorrection));
        blocks.push(buildRiskBlock(`${prefix}_risk`, ct, risk, Boolean(opt.logOddsRatio), layerSuffix));
      }

      if (opt.symmetricMeasures && chiTests && chiTests.computable) {
        const sym = computeSymmetricMeasures(ct, chiTests);
        if (sym.computable) {
          blocks.push(buildSymmetricBlock(`${prefix}_sym`, ct, sym, layerSuffix));
        }
      }

      if (opt.directionalMeasures && chiTests && chiTests.computable) {
        const dir = computeDirectionalMeasures(ct, chiTests);
        if (dir.computable) {
          blocks.push(buildDirectionalBlock(`${prefix}_dir`, ct, dir, layerSuffix));
        }
      }

      if (opt.mcnemar) {
        const mcn = computeMcNemarBowker(ct);
        blocks.push(buildMcNemarBlock(`${prefix}_mcn`, ct, mcn, layerSuffix));
      }

      if (opt.kappa) {
        const kap = computeCohensKappa(ct);
        blocks.push(buildKappaBlock(`${prefix}_kap`, ct, kap, layerSuffix));
      }

      if (opt.compareColProps) {
        const comps = computeColumnProportionsZTest(ct);
        if (comps.length > 0) {
          blocks.push(buildColPropBlock(`${prefix}_colprop`, ct, comps, layerSuffix));
        }
      }

      if (opt.barChart && ct.R >= 1 && ct.C >= 1 && ct.N > 0) {
        const svg = buildClusteredBarSVG(ct, opt.barScale || "count", layerChartText);
        blocks.push({
          id: `${prefix}_chart`,
          type: "chart",
          title: `Clustered Bar Chart: ${ct.rowVar} × ${ct.colVar}${layerSuffix}`,
          renderType: "svg",
          svg,
          footnotes: []
        });
      }
    };

    // Iterate over all Row x Column variable pairs
    for (let rIdx = 0; rIdx < rowVars.length; rIdx++) {
      const rowVar = rowVars[rIdx];
      const rowMeta = dataContext.getVariableMeta(rowVar);

      for (let cIdx = 0; cIdx < colVars.length; cIdx++) {
        const colVar = colVars[cIdx];
        const colMeta = dataContext.getVariableMeta(colVar);
        pairCounter++;

        if (runtime?.reportProgress) {
          runtime.reportProgress(`Computing ${rowVar} × ${colVar}...`);
        }

        const neededVars = layerVar ? [rowVar, colVar, layerVar] : [rowVar, colVar];
        const mat = dataContext.getMatrix(neededVars, { missing: "listwise" });
        const nValid = mat.nUsed;
        const nMissing = mat.nExcluded;
        const nTotal = nValid + nMissing;

        if (pairCounter === 1) {
          totalUsedOverall = nValid;
          totalExcludedOverall = nMissing;
        }

        const pairLabel = layerVar ? `${rowVar} × ${colVar} × ${layerVar}` : `${rowVar} × ${colVar}`;
        caseSummaryRows.push({
          pair: pairLabel,
          validN: nValid,
          validPct: nTotal > 0 ? `${((nValid / nTotal) * 100).toFixed(1)}%` : "0.0%",
          missingN: nMissing,
          missingPct: nTotal > 0 ? `${((nMissing / nTotal) * 100).toFixed(1)}%` : "0.0%",
          totalN: nTotal,
          totalPct: "100.0%"
        });

        if (nValid === 0) {
          blocks.push({
            id: `p${pairCounter}_empty`,
            type: "notice",
            level: "error",
            message: `No valid cases available for ${pairLabel} after listwise exclusion of missing values.`
          });
          continue;
        }

        const rowValsAll = mat.rows.map((row) => row[0]);
        const colValsAll = mat.rows.map((row) => row[1]);

        if (!layerVar) {
          const ct = buildContingencyTable({
            rowValues: rowValsAll,
            colValues: colValsAll,
            rowVar,
            colVar,
            rowMeta,
            colMeta,
            formatValueLabel
          });
          emitTableSuite(`p${pairCounter}`, ct);
        } else {
          // Stratified analysis across Layer categories
          const layerMeta = dataContext.getVariableMeta(layerVar);
          const layerValsAll = mat.rows.map((row) => row[2]);
          const layerNumeric = isCategoryValueNumeric(layerMeta, layerValsAll);
          const layerCats = sortCategories(layerValsAll, layerNumeric);

          const rowNumeric = isCategoryValueNumeric(rowMeta, rowValsAll);
          const colNumeric = isCategoryValueNumeric(colMeta, colValsAll);
          const globalRowCats = sortCategories(rowValsAll, rowNumeric);
          const globalColCats = sortCategories(colValsAll, colNumeric);

          const strataTables = [];

          for (let s = 0; s < layerCats.length; s++) {
            const lCat = layerCats[s];
            const lKey = layerNumeric ? String(Number(lCat)) : String(lCat);
            const lLabel = formatValueLabel(layerVar, lCat);

            const sRowVals = [];
            const sColVals = [];
            for (let k = 0; k < mat.rows.length; k++) {
              const curKey = layerNumeric ? String(Number(layerValsAll[k])) : String(layerValsAll[k]);
              if (curKey === lKey) {
                sRowVals.push(rowValsAll[k]);
                sColVals.push(colValsAll[k]);
              }
            }

            const ctStratum = buildContingencyTable({
              rowValues: sRowVals,
              colValues: sColVals,
              rowVar,
              colVar,
              rowMeta,
              colMeta,
              formatValueLabel,
              fixedRowCats: globalRowCats,
              fixedColCats: globalColCats
            });
            strataTables.push(ctStratum);

            const suffix = ` (${layerVar} = ${lLabel})`;
            emitTableSuite(`p${pairCounter}_s${s}`, ctStratum, suffix, `${layerVar} = ${lLabel}`);
          }

          // Combined Marginal Total table across all layers
          const ctTotal = buildContingencyTable({
            rowValues: rowValsAll,
            colValues: colValsAll,
            rowVar,
            colVar,
            rowMeta,
            colMeta,
            formatValueLabel,
            fixedRowCats: globalRowCats,
            fixedColCats: globalColCats
          });
          emitTableSuite(`p${pairCounter}_tot`, ctTotal, ` (Total across ${layerVar})`, `Total across ${layerVar}`);

          // Cochran's & Mantel-Haenszel Statistics (2 x 2 x K)
          if (opt.mantelHaenszel) {
            const mh = computeMantelHaenszel(strataTables, ciLevel);
            const mhBlocks = buildMantelHaenszelBlocks(`p${pairCounter}`, rowVar, colVar, layerVar, mh);
            blocks.push(...mhBlocks);
          }
        }
      }
    }

    // Prepend Case Processing Summary table (SPSS standard first table)
    if (opt.caseSummary && caseSummaryRows.length > 0) {
      blocks.unshift({
        id: "tbl_case_summary",
        type: "table",
        title: "Case Processing Summary",
        columns: [
          { key: "pair", label: "Crosstabulation", align: "left", format: "text" },
          { key: "validN", label: "Valid N", align: "right", format: "integer" },
          { key: "validPct", label: "Valid %", align: "right", format: "text" },
          { key: "missingN", label: "Missing N", align: "right", format: "integer" },
          { key: "missingPct", label: "Missing %", align: "right", format: "text" },
          { key: "totalN", label: "Total N", align: "right", format: "integer" },
          { key: "totalPct", label: "Total %", align: "right", format: "text" }
        ],
        rows: caseSummaryRows,
        footnotes: [`Dataset total rows: ${totalDatasetRows}. Missing cases are excluded listwise per table.`]
      });
    }

    const subtitle = layerVar
      ? `Stratified Crosstabulation by ${layerVar}`
      : "Contingency Tables & Chi-Square Tests";

    return {
      title: "Chi-Square & Crosstabs",
      subtitle,
      meta: {
        nUsed: totalUsedOverall,
        nExcluded: totalExcludedOverall
      },
      blocks
    };
  }
};
