/**
 * stationarity.js — SAT Stationarity & Unit Root Tests Module (v1.1 — EViews 13 Parity)
 * -------------------------------------------------------------------------------------
 * Hierarchical 2-Level Architecture:
 *  - Time Series -> Standard Unit Root | Breakpoint Unit Root | Seasonal Unit Root (HEGY)
 *  - Panel Data  -> Cross-Sectionally Independent (1st Gen) | Cross-Sectionally Dependent (2nd Gen)
 *
 * 100% Vanilla JS ES6+ (runs inside computeWorker.js; zero DOM access in run()).
 */

import {
  extractTimeSeries,
  prepareCommonSampleSeries,
  computeSeriesDescriptives,
  computeCorrelogram
} from "./tsCore.js";

import {
  runAdfTest,
  runPpTest,
  runKpssTest,
  runDfGlsTest,
  runErsPointOptimalTest,
  runNgPerronTest,
  runBreakpointUnitRootTest,
  runVarianceRatioTest,
  runHegySeasonalTest,
  runUnivariateIntegrationMatrix
} from "./unitRootCore.js";

import {
  preparePanelSeries,
  prepareGroupPanelSeries,
  applyCrossSectionalDemean,
  runPanelCsdPreTest,
  runPanelLlcTest,
  runPanelBreitungTest,
  runPanelIpsTest,
  runPanelFisherTest,
  runPanelHadriTest
} from "./panelUnitRootCore.js";

import {
  runPanelCipsTest,
  runPanelPanicTest
} from "./panelCsdUnitRootCore.js";

import {
  buildTimeSeriesLineSvg,
  buildCorrelogramSvg,
  buildBreakpointPathSvg,
  buildPanelTStatDistSvg
} from "./tsPlots.js";

import {
  getDefaultStationarityConfig,
  renderStationarityCustomPanel,
  onStationarityVariableRenamed,
  onStationarityDataMutated
} from "./stationarityPanel.js";

/* ============================================================================
 * FORMATTING HELPERS
 * ========================================================================== */

function numOrNull(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function safeId(str) {
  return String(str ?? "x").replace(/[^a-zA-Z0-9_]/g, "_");
}

function diffOrderFromOption(testIn) {
  if (testIn === "diff1") return 1;
  if (testIn === "diff2") return 2;
  return 0;
}

function diffLabelFromOption(testIn) {
  if (testIn === "diff1") return "1st Difference";
  if (testIn === "diff2") return "2nd Difference";
  return "Level";
}

function detLabelFromOption(det) {
  if (det === "trend") return "Trend and Intercept";
  if (det === "none") return "None";
  return "Intercept";
}

function bwMethodLabel(m, fixedBw) {
  if (m === "newey-west-fixed") return "Newey-West fixed";
  if (m === "andrews") return "Andrews automatic";
  if (m === "fixed") return `User-specified (${fixedBw})`;
  return "Newey-West automatic";
}

function formatPInline(p) {
  if (!Number.isFinite(p)) return "—";
  return p < 0.001 ? "< .001" : p.toFixed(3);
}

function formatStatWithP(stat, p) {
  if (!Number.isFinite(stat)) return "—";
  return `${stat.toFixed(3)} (${formatPInline(p)})`;
}

function parseVrPeriods(str) {
  return String(str || "2,4,8,16")
    .split(",")
    .map((s) => parseInt(s.trim(), 10))
    .filter((n) => Number.isFinite(n) && n >= 2);
}

/* ============================================================================
 * SHARED APA OUTPUT BLOCK BUILDERS (PURE COMPUTATION — ZERO NARRATIVE)
 * ========================================================================== */

function buildAuxEquationTable(id, title, fit, extraNotes = []) {
  if (!fit?.ok) return null;
  const rows = fit.termNames.map((term, i) => ({
    term,
    b: numOrNull(fit.beta[i]),
    se: numOrNull(fit.se[i]),
    t: numOrNull(fit.tStats[i]),
    p: numOrNull(fit.pValues[i])
  }));

  const statsNote =
    `Note. n = ${fit.n}; R² = ${Number.isFinite(fit.r2) ? fit.r2.toFixed(4) : "—"}; ` +
    `Adj. R² = ${Number.isFinite(fit.adjR2) ? fit.adjR2.toFixed(4) : "—"}; ` +
    `S.E. of regression = ${Number.isFinite(fit.sigma) ? fit.sigma.toFixed(4) : "—"}; ` +
    `DW = ${Number.isFinite(fit.dw) ? fit.dw.toFixed(3) : "—"}; ` +
    `AIC = ${Number.isFinite(fit.aic) ? fit.aic.toFixed(4) : "—"}; ` +
    `SIC = ${Number.isFinite(fit.sic) ? fit.sic.toFixed(4) : "—"}; ` +
    `HQIC = ${Number.isFinite(fit.hqic) ? fit.hqic.toFixed(4) : "—"}.`;

  return {
    id,
    type: "table",
    title,
    columns: [
      { key: "term", label: "Variable", align: "left", format: "text" },
      { key: "b", label: "Coefficient", align: "right", format: "number", decimals: 4 },
      { key: "se", label: "Std. Error", align: "right", format: "number", decimals: 4 },
      { key: "t", label: "t-Statistic", align: "right", format: "number", decimals: 4 },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows,
    footnotes: [statsNote, ...extraNotes]
  };
}

function buildResidualDiagTable(id, title, diag) {
  if (!diag) return null;
  return {
    id,
    type: "table",
    title,
    columns: [
      { key: "test", label: "Diagnostic Test", align: "left", format: "text" },
      { key: "stat", label: "Statistic (χ²)", align: "right", format: "number", decimals: 3 },
      { key: "df", label: "df", align: "right", format: "text" },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
      { key: "aux", label: "Supplementary", align: "left", format: "text" }
    ],
    rows: [
      {
        test: `Breusch-Godfrey Serial Correlation LM (lag ${diag.bg.order})`,
        stat: numOrNull(diag.bg.lmStat),
        df: `${diag.bg.df1}`,
        p: numOrNull(diag.bg.lmPValue),
        aux: Number.isFinite(diag.bg.fStat) ? `F(${diag.bg.df1}, ${diag.bg.df2}) = ${diag.bg.fStat.toFixed(3)} (p = ${formatPInline(diag.bg.fPValue)})` : "—"
      },
      {
        test: `ARCH-LM Heteroskedasticity (lag ${diag.arch.order})`,
        stat: numOrNull(diag.arch.lmStat),
        df: `${diag.arch.df1}`,
        p: numOrNull(diag.arch.lmPValue),
        aux: Number.isFinite(diag.arch.fStat) ? `F(${diag.arch.df1}, ${diag.arch.df2}) = ${diag.arch.fStat.toFixed(3)} (p = ${formatPInline(diag.arch.fPValue)})` : "—"
      },
      {
        test: "Jarque-Bera Normality",
        stat: numOrNull(diag.jb.stat),
        df: "2",
        p: numOrNull(diag.jb.pValue),
        aux: Number.isFinite(diag.jb.skewness)
          ? `Skew = ${diag.jb.skewness.toFixed(3)}, Kurt = ${diag.jb.kurtosis.toFixed(3)}`
          : "—"
      }
    ],
    footnotes: [
      "Note. Computed on residuals of the ADF auxiliary test equation (zero-filled pre-sample for Breusch-Godfrey LM)."
    ]
  };
}

function buildCsdBlock(panel, panelLabel, c, prefixId) {
  const csd = runPanelCsdPreTest(panel, {
    basis: c.csdBasis || "adf-residuals",
    deterministic: c.deterministic || "constant",
    lagSelection: c.lagSelection || "sic",
    maxLag: c.customMaxLag ? Number(c.maxLagValue) : null,
    fixedLag: Number(c.fixedLagValue) || 0,
    lagSampleMode: c.lagSampleMode || "common"
  });
  if (!csd.ok) {
    return { id: `${prefixId}_csd_err`, type: "notice", level: "warning", message: `CSD Pre-Test (${panelLabel}): ${csd.error}` };
  }
  return {
    id: `${prefixId}_csd`,
    type: "table",
    title: `Cross-Sectional Dependence Pre-Test — ${panelLabel}`,
    columns: [
      { key: "test", label: "Test", align: "left", format: "text" },
      { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
      { key: "df", label: "df", align: "right", format: "text" },
      { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
    ],
    rows: [
      { test: "Breusch-Pagan LM", stat: numOrNull(csd.bpLm.stat), df: String(csd.bpLm.df), p: numOrNull(csd.bpLm.pValue) },
      { test: "Pesaran Scaled LM", stat: numOrNull(csd.scaledLm.stat), df: "—", p: numOrNull(csd.scaledLm.pValue) },
      { test: "Bias-Corrected Scaled LM", stat: numOrNull(csd.bcScaledLm.stat), df: "—", p: numOrNull(csd.bcScaledLm.pValue) },
      { test: "Pesaran CD", stat: numOrNull(csd.pesaranCd.stat), df: "—", p: numOrNull(csd.pesaranCd.pValue) }
    ],
    footnotes: [
      `Note. H0: No cross-section dependence (correlation). Basis: ${csd.basis === "adf-residuals" ? "Individual ADF(p) residuals" : "Raw tested series"}. ` +
      `Cross-sections N = ${csd.N}; valid pairs = ${csd.validPairs}/${csd.totalPairs}; avg. pairwise T = ${csd.avgPairT.toFixed(1)}; ` +
      `mean ρ = ${csd.meanRho.toFixed(3)}; mean |ρ| = ${csd.meanAbsRho.toFixed(3)}.`
    ]
  };
}

function buildPanelGen1Blocks(panel, panelLabel, c, prefixId, isGroup = false) {
  const blocks = [];
  const det = c.deterministic || "constant";
  const lagSel = c.lagSelection || "sic";
  const maxLag = c.customMaxLag ? Number(c.maxLagValue) : null;
  const fixedLag = Number(c.fixedLagValue) || 0;
  const lagSampleMode = c.lagSampleMode || "common";
  const kernel = c.kernel || "bartlett";
  const bwMethod = c.bandwidthMethod || "newey-west";
  const fixedBw = Number(c.fixedBandwidth) || 2;
  const prewhiten = Boolean(c.prewhiten);

  if (!isGroup && c.runPanelCsd) {
    blocks.push(buildCsdBlock(panel, panelLabel, c, prefixId));
  }

  const workPanel = !isGroup && c.panelDemean ? applyCrossSectionalDemean(panel) : panel;

  const doLlc = isGroup ? true : Boolean(c.runPanelLlc);
  const doBreitung = isGroup ? det === "trend" : Boolean(c.runPanelBreitung);
  const doIps = isGroup ? det !== "none" : Boolean(c.runPanelIps);
  const doAdfF = isGroup ? true : Boolean(c.runPanelAdfFisher);
  const doPpF = isGroup ? true : Boolean(c.runPanelPpFisher);
  const doHadri = isGroup ? false : Boolean(c.runPanelHadri);

  const summaryRows = [];
  const footnotes = [
    `Note. Specification: ${diffLabelFromOption(c.testIn)}; Exogenous: ${detLabelFromOption(det)}; ` +
    `Lag selection: ${lagSel === "fixed" ? `Fixed (${fixedLag})` : `${lagSel.toUpperCase()}${c.customMaxLag ? ` (max = ${maxLag})` : " (Auto)"}`}; ` +
    `Spectral LRV: ${kernel} kernel (${bwMethodLabel(bwMethod, fixedBw)}${prewhiten ? ", AR(1) prewhitened" : ""}).`
  ];
  if (!isGroup && c.panelDemean) {
    footnotes.push("Cross-sectional means subtracted prior to Gen-1 unit root tests (STATA demean option).");
  }
  if (!panel.isBalanced) {
    footnotes.push(`Unbalanced panel detected (T range: ${panel.minT}–${panel.maxT}; N = ${panel.N}).`);
  }

  let llcRes = null;
  let ipsRes = null;
  let adfFisherRes = null;
  let ppFisherRes = null;

  if (doLlc) {
    llcRes = runPanelLlcTest(workPanel, {
      deterministic: det, lagSelection: lagSel, maxLag, fixedLag, lagSampleMode,
      kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten
    });
    if (llcRes.ok) {
      summaryRows.push({
        nullHyp: "Common unit root",
        method: "Levin, Lin & Chu t*",
        stat: numOrNull(llcRes.stat),
        p: numOrNull(llcRes.pValue),
        nCross: llcRes.nCross,
        nObs: llcRes.totalObs
      });
      if (llcRes.warning) footnotes.push(llcRes.warning);
    }
  }

  if (doBreitung) {
    const brRes = runPanelBreitungTest(workPanel, {
      deterministic: det, lagSelection: lagSel, maxLag, fixedLag, lagSampleMode,
      robust: Boolean(c.breitungRobust)
    });
    if (brRes.ok) {
      summaryRows.push({
        nullHyp: "Common unit root",
        method: brRes.methodLabel,
        stat: numOrNull(brRes.stat),
        p: numOrNull(brRes.pValue),
        nCross: brRes.nCross,
        nObs: brRes.totalObs
      });
      if (brRes.note) footnotes.push(brRes.note);
    }
  }

  if (doIps) {
    ipsRes = runPanelIpsTest(workPanel, {
      deterministic: det, lagSelection: lagSel, maxLag, fixedLag, lagSampleMode
    });
    if (ipsRes.ok) {
      summaryRows.push({
        nullHyp: "Individual unit root",
        method: "Im, Pesaran & Shin W-stat",
        stat: numOrNull(ipsRes.stat),
        p: numOrNull(ipsRes.pValue),
        nCross: ipsRes.nCross,
        nObs: ipsRes.totalObs
      });
      if (ipsRes.note) footnotes.push(ipsRes.note);
    }
  }

  if (doAdfF) {
    adfFisherRes = runPanelFisherTest(workPanel, "adf", {
      deterministic: det, lagSelection: lagSel, maxLag, fixedLag, lagSampleMode
    });
    if (adfFisherRes.ok) {
      summaryRows.push(
        { nullHyp: "Individual unit root", method: `ADF - Fisher Chi-square (df = ${adfFisherRes.chi2.df})`, stat: numOrNull(adfFisherRes.chi2.stat), p: numOrNull(adfFisherRes.chi2.pValue), nCross: adfFisherRes.nCross, nObs: adfFisherRes.totalObs },
        { nullHyp: "Individual unit root", method: "ADF - Choi Z-stat", stat: numOrNull(adfFisherRes.choiZ.stat), p: numOrNull(adfFisherRes.choiZ.pValue), nCross: adfFisherRes.nCross, nObs: adfFisherRes.totalObs },
        { nullHyp: "Individual unit root", method: `ADF - Inverse Logit L* (df = ${adfFisherRes.logitL.df})`, stat: numOrNull(adfFisherRes.logitL.stat), p: numOrNull(adfFisherRes.logitL.pValue), nCross: adfFisherRes.nCross, nObs: adfFisherRes.totalObs },
        { nullHyp: "Individual unit root", method: "ADF - Modified Inv. Chi-square Pm", stat: numOrNull(adfFisherRes.modPm.stat), p: numOrNull(adfFisherRes.modPm.pValue), nCross: adfFisherRes.nCross, nObs: adfFisherRes.totalObs }
      );
    }
  }

  if (doPpF) {
    ppFisherRes = runPanelFisherTest(workPanel, "pp", {
      deterministic: det, kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten
    });
    if (ppFisherRes.ok) {
      summaryRows.push(
        { nullHyp: "Individual unit root", method: `PP - Fisher Chi-square (df = ${ppFisherRes.chi2.df})`, stat: numOrNull(ppFisherRes.chi2.stat), p: numOrNull(ppFisherRes.chi2.pValue), nCross: ppFisherRes.nCross, nObs: ppFisherRes.totalObs },
        { nullHyp: "Individual unit root", method: "PP - Choi Z-stat", stat: numOrNull(ppFisherRes.choiZ.stat), p: numOrNull(ppFisherRes.choiZ.pValue), nCross: ppFisherRes.nCross, nObs: ppFisherRes.totalObs },
        { nullHyp: "Individual unit root", method: `PP - Inverse Logit L* (df = ${ppFisherRes.logitL.df})`, stat: numOrNull(ppFisherRes.logitL.stat), p: numOrNull(ppFisherRes.logitL.pValue), nCross: ppFisherRes.nCross, nObs: ppFisherRes.totalObs },
        { nullHyp: "Individual unit root", method: "PP - Modified Inv. Chi-square Pm", stat: numOrNull(ppFisherRes.modPm.stat), p: numOrNull(ppFisherRes.modPm.pValue), nCross: ppFisherRes.nCross, nObs: ppFisherRes.totalObs }
      );
    }
  }

  if (doHadri) {
    const hadriRes = runPanelHadriTest(workPanel, {
      deterministic: det, kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten
    });
    if (hadriRes.ok) {
      summaryRows.push(
        { nullHyp: "Stationarity (H0)", method: "Hadri Z-stat (Homoscedastic)", stat: numOrNull(hadriRes.zHom), p: numOrNull(hadriRes.pHom), nCross: hadriRes.nCross, nObs: hadriRes.totalObs },
        { nullHyp: "Stationarity (H0)", method: "Heteroscedastic Consistent Z-stat", stat: numOrNull(hadriRes.zHet), p: numOrNull(hadriRes.pHet), nCross: hadriRes.nCross, nObs: hadriRes.totalObs }
      );
      if (hadriRes.note) footnotes.push(hadriRes.note);
    }
  }

  if (summaryRows.length > 0) {
    blocks.push({
      id: `${prefixId}_gen1_summary`,
      type: "table",
      title: isGroup
        ? `Group Unit Root Test Summary — ${panelLabel}`
        : `Panel Unit Root Test Summary (1st Generation) — ${panelLabel}`,
      columns: [
        { key: "nullHyp", label: "Null Hypothesis", align: "left", format: "text" },
        { key: "method", label: "Method", align: "left", format: "text" },
        { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
        { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
        { key: "nCross", label: "Cross-Sections", align: "right", format: "integer" },
        { key: "nObs", label: "Obs", align: "right", format: "integer" }
      ],
      rows: summaryRows,
      footnotes
    });
  }

  if (c.showIntermediate) {
    const baseInter = adfFisherRes?.intermediates || ipsRes?.intermediates || llcRes?.intermediates || [];
    if (baseInter.length > 0) {
      const ppMap = new Map((ppFisherRes?.intermediates || []).map((r) => [r.entity, r]));
      const cols = [
        { key: "entity", label: isGroup ? "Series" : "Cross-Section", align: "left", format: "text" },
        { key: "adfT", label: "ADF t-Stat", align: "right", format: "number", decimals: 3 },
        { key: "adfP", label: "ADF p", align: "right", format: "pvalue", decimals: 3 },
        { key: "lag", label: "Lag", align: "right", format: "integer" }
      ];
      if (ppMap.size > 0) {
        cols.push(
          { key: "ppT", label: "PP t-Stat", align: "right", format: "number", decimals: 3 },
          { key: "ppP", label: "PP p", align: "right", format: "pvalue", decimals: 3 }
        );
      }
      cols.push({ key: "obs", label: "Obs", align: "right", format: "integer" });

      blocks.push({
        id: `${prefixId}_intermediate`,
        type: "table",
        title: `Intermediate Cross-Section Unit Root Results — ${panelLabel}`,
        columns: cols,
        rows: baseInter.map((r) => {
          const pp = ppMap.get(r.entity);
          const row = { entity: r.entity, adfT: numOrNull(r.tStat), adfP: numOrNull(r.pValue), lag: Number.isFinite(r.lag) ? r.lag : null, obs: r.obs };
          if (ppMap.size > 0) {
            row.ppT = numOrNull(pp?.tStat);
            row.ppP = numOrNull(pp?.pValue);
          }
          return row;
        }),
        footnotes: ["Note. Individual unit root statistics per cross-sectional unit."]
      });
    }
  }

  if (!isGroup && c.plotPanelDist) {
    const srcUnits = (adfFisherRes?.intermediates || ipsRes?.intermediates || llcRes?.intermediates || [])
      .map((r) => ({ entity: r.entity, stat: r.tStat }));
    if (srcUnits.length > 0) {
      const cv5 = det === "trend" ? -3.41 : det === "none" ? -1.94 : -2.86;
      const svg = buildPanelTStatDistSvg(srcUnits, {
        title: `Cross-Section ADF t-Statistics — ${panelLabel}`,
        cv5,
        meanStat: ipsRes?.ok ? ipsRes.tBar : null
      });
      if (svg) {
        blocks.push({
          id: `${prefixId}_plot_dist`,
          type: "chart",
          title: `Cross-Section ADF t-Statistics — ${panelLabel}`,
          renderType: "svg",
          svg,
          footnotes: ["Note. Individual cross-section ADF t-statistics sorted ascending against the 5% benchmark."]
        });
      }
    }
  }

  return blocks;
}

function buildPanelGen2Blocks(panel, panelLabel, c, prefixId) {
  const blocks = [];
  const det = c.deterministic || "constant";

  if (c.runPanelCsd) {
    blocks.push(buildCsdBlock(panel, panelLabel, c, prefixId));
  }

  let cipsRes = null;
  if (c.runPanelCips) {
    cipsRes = runPanelCipsTest(panel, {
      deterministic: det,
      lagSelection: c.cipsLagSelection || "sic",
      maxLag: c.cipsCustomMaxLag ? Number(c.cipsMaxLagValue) : null,
      fixedLag: Number(c.cipsFixedLagValue ?? 1)
    });
    if (cipsRes.ok) {
      blocks.push({
        id: `${prefixId}_cips`,
        type: "table",
        title: `Pesaran (2007) CIPS Panel Unit Root Test (2nd Generation) — ${panelLabel}`,
        columns: [
          { key: "metric", label: "Statistic Type", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
          { key: "cv1", label: "1% CV", align: "right", format: "number", decimals: 3 },
          { key: "cv5", label: "5% CV", align: "right", format: "number", decimals: 3 },
          { key: "cv10", label: "10% CV", align: "right", format: "number", decimals: 3 },
          { key: "nCross", label: "N", align: "right", format: "integer" }
        ],
        rows: [
          { metric: "CIPS (Mean CADF t-stat)", stat: numOrNull(cipsRes.cips), cv1: numOrNull(cipsRes.cv1), cv5: numOrNull(cipsRes.cv5), cv10: numOrNull(cipsRes.cv10), nCross: cipsRes.nCross },
          { metric: `Truncated CIPS* [-${cipsRes.truncationBounds.k1}, ${cipsRes.truncationBounds.k2}]`, stat: numOrNull(cipsRes.cipsTruncated), cv1: numOrNull(cipsRes.cv1), cv5: numOrNull(cipsRes.cv5), cv10: numOrNull(cipsRes.cv10), nCross: cipsRes.nCross }
        ],
        footnotes: [
          `Note. H0: Homogeneous non-stationary (unit root under cross-sectional dependence). Deterministic: ${detLabelFromOption(cipsRes.deterministic)}; ` +
          `Avg. effective T = ${cipsRes.avgT.toFixed(1)}; total obs = ${cipsRes.totalObs}. Critical values bilinearly interpolated from Pesaran (2007, Tables IIa–IIc).`
        ]
      });
    } else {
      blocks.push({ id: `${prefixId}_cips_err`, type: "notice", level: "warning", message: `Pesaran CIPS (${panelLabel}): ${cipsRes.error}` });
    }
  }

  let panicRes = null;
  if (c.runPanelPanic) {
    panicRes = runPanelPanicTest(panel, {
      deterministic: det === "trend" ? "trend" : "constant",
      adfLagSelection: c.panicAdfLagSel || "aic",
      adfMaxLag: Number(c.panicAdfMaxLag ?? 2),
      adfFixedLag: Number(c.panicAdfMaxLag ?? 2),
      factorMethod: c.panicFactorMethod || "bai-ng",
      factorCriterion: c.panicFactorCriterion || "average",
      maxFactorsMode: c.panicMaxFactorsMode || "schwert",
      maxFactorsFixed: Number(c.panicMaxFactorsFixed ?? 4),
      fixedFactors: Number(c.panicMaxFactorsFixed ?? 1),
      timeDemean: Boolean(c.panicTimeDemean),
      crossDemean: Boolean(c.panicCrossDemean),
      timeStandardize: Boolean(c.panicTimeStandardize),
      crossStandardize: Boolean(c.panicCrossStandardize),
      mqType: c.panicMqType || "mqc",
      mqLagSelection: c.panicMqLagSel || "aic",
      mqMaxLag: Number(c.panicMqMaxLag ?? 2),
      kernel: c.kernel || "bartlett",
      bandwidthMethod: c.bandwidthMethod || "newey-west",
      fixedBandwidth: Number(c.fixedBandwidth) || 2,
      prewhiten: Boolean(c.prewhiten),
      runMcSimulation: Boolean(c.panicRunMc),
      mcReplications: Number(c.panicMcReps ?? 500),
      asymptoticLength: Number(c.panicMcLen ?? 250),
      randomSeed: Number(c.panicMcSeed ?? 12345)
    });

    if (panicRes.ok) {
      if (panicRes.warning) {
        blocks.push({ id: `${prefixId}_panic_warn`, type: "notice", level: "info", message: `PANIC (${panelLabel}): ${panicRes.warning}` });
      }

      blocks.push({
        id: `${prefixId}_panic_factors`,
        type: "table",
        title: `Bai & Ng PANIC Factor Selection (PCA on First Differences) — ${panelLabel}`,
        columns: [
          { key: "k", label: "Factors (k)", align: "right", format: "integer" },
          { key: "eig", label: "Eigenvalue", align: "right", format: "number", decimals: 4 },
          { key: "varExp", label: "Var. Share", align: "right", format: "percent", decimals: 2 },
          { key: "icp1", label: "ICp1", align: "right", format: "number", decimals: 4 },
          { key: "icp2", label: "ICp2", align: "right", format: "number", decimals: 4 },
          { key: "icp3", label: "ICp3", align: "right", format: "number", decimals: 4 },
          { key: "er", label: "ER", align: "right", format: "number", decimals: 3 },
          { key: "gr", label: "GR", align: "right", format: "number", decimals: 3 }
        ],
        rows: panicRes.pca.criteriaTable.map((row) => ({
          k: row.k,
          eig: numOrNull(row.eigenvalue),
          varExp: numOrNull(row.varianceExplained),
          icp1: numOrNull(row.icp1),
          icp2: numOrNull(row.icp2),
          icp3: numOrNull(row.icp3),
          er: numOrNull(row.er),
          gr: numOrNull(row.gr)
        })),
        footnotes: [
          `Note. Selected common factors r = ${panicRes.pca.rSelected} (max r = ${panicRes.pca.rMax}; method = ${panicRes.pca.method}; criterion = ${panicRes.pca.criterion}). ` +
          `Balanced panel matrix: N = ${panicRes.N}, T = ${panicRes.T} (differenced T = ${panicRes.Tdiff}).`
        ]
      });

      const commonRows = panicRes.factorIndividualAdf.map((f) => ({
        component: `${f.factor} (Individual ADF, lag ${f.lag ?? 0})`,
        stat: numOrNull(f.stat),
        cv1: numOrNull(f.cv1),
        cv5: numOrNull(f.cv5),
        cv10: numOrNull(f.cv10),
        p: numOrNull(f.pValue)
      }));
      for (const mq of panicRes.mqResults) {
        commonRows.push({
          component: `${panicRes.mqType.toUpperCase()} Common Trends (m = ${mq.mTrends}${panicRes.mqType === "mqc" ? `, VAR lag = ${mq.varLag}` : ""})`,
          stat: numOrNull(mq.stat),
          cv1: numOrNull(mq.cv1),
          cv5: numOrNull(mq.cv5),
          cv10: numOrNull(mq.cv10),
          p: panicRes.runMcSimulation ? numOrNull(mq.mcPValue) : null
        });
      }

      blocks.push({
        id: `${prefixId}_panic_common`,
        type: "table",
        title: `Bai & Ng PANIC Common Factor Unit Root Tests — ${panelLabel}`,
        columns: [
          { key: "component", label: "Common Factor Test", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
          { key: "cv1", label: "1% CV", align: "right", format: "number", decimals: 3 },
          { key: "cv5", label: "5% CV", align: "right", format: "number", decimals: 3 },
          { key: "cv10", label: "10% CV", align: "right", format: "number", decimals: 3 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: commonRows,
        footnotes: [
          `Note. Deterministic: ${detLabelFromOption(panicRes.deterministic)}. Critical values for MQC/MQF from Bai & Ng (2004, Table 1). ` +
          (panicRes.runMcSimulation
            ? `MQ p-values simulated via Monte Carlo (${c.panicMcReps} replications, length ${c.panicMcLen}, seed ${c.panicMcSeed}).`
            : "Enable Monte Carlo simulation in PANIC Settings to compute simulated MQ p-values.")
        ]
      });

      const pi = panicRes.pooledIdiosyncratic;
      blocks.push({
        id: `${prefixId}_panic_idio`,
        type: "table",
        title: `Bai & Ng PANIC Pooled Idiosyncratic Component Tests — ${panelLabel}`,
        columns: [
          { key: "test", label: "Pooled Statistic", align: "left", format: "text" },
          { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
          { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 }
        ],
        rows: [
          { test: "Bai & Ng (2004) Pooled Fisher Pe (N(0,1) upper tail)", stat: numOrNull(pi.pe.stat), p: numOrNull(pi.pe.pValue) },
          { test: "Bai & Ng (2010) Pooled Pa (N(0,1) lower tail)", stat: numOrNull(pi.pa.stat), p: numOrNull(pi.pa.pValue) },
          { test: "Bai & Ng (2010) Pooled Pb (N(0,1) lower tail)", stat: numOrNull(pi.pb.stat), p: numOrNull(pi.pb.pValue) },
          { test: "Bai & Ng (2010) Pooled PMSB (N(0,1) lower tail)", stat: numOrNull(pi.pmsb.stat), p: numOrNull(pi.pmsb.pValue) }
        ],
        footnotes: [
          `Note. H0: Non-stationary idiosyncratic components after removing r = ${panicRes.pca.rSelected} common factor(s). Deterministic: ${detLabelFromOption(panicRes.deterministic)}; N = ${panicRes.N}; T = ${panicRes.Tdiff}.`
        ]
      });
    } else {
      blocks.push({ id: `${prefixId}_panic_err`, type: "notice", level: "warning", message: `Bai & Ng PANIC (${panelLabel}): ${panicRes.error}` });
    }
  }

  if (c.showIntermediate && (cipsRes?.ok || panicRes?.ok)) {
    const baseList = cipsRes?.ok ? cipsRes.intermediates : panicRes.intermediates;
    const panicMap = new Map((panicRes?.intermediates || []).map((r) => [r.entity, r]));
    const cols = [{ key: "entity", label: "Cross-Section", align: "left", format: "text" }];
    if (cipsRes?.ok) {
      cols.push(
        { key: "cadf", label: "CADF t-Stat", align: "right", format: "number", decimals: 3 },
        { key: "cadfLag", label: "CADF Lag", align: "right", format: "integer" }
      );
    }
    if (panicRes?.ok) {
      cols.push(
        { key: "panicT", label: "PANIC Idio t", align: "right", format: "number", decimals: 3 },
        { key: "panicP", label: "PANIC p", align: "right", format: "pvalue", decimals: 3 }
      );
    }
    cols.push({ key: "obs", label: "Obs", align: "right", format: "integer" });

    blocks.push({
      id: `${prefixId}_inter_gen2`,
      type: "table",
      title: `Intermediate 2nd-Gen Cross-Section Results — ${panelLabel}`,
      columns: cols,
      rows: baseList.map((r) => {
        const pn = panicMap.get(r.entity);
        const row = { entity: r.entity, obs: r.obs };
        if (cipsRes?.ok) {
          row.cadf = numOrNull(r.cadfStat);
          row.cadfLag = Number.isFinite(r.lag) ? r.lag : null;
        }
        if (panicRes?.ok) {
          row.panicT = numOrNull(pn?.tStat);
          row.panicP = numOrNull(pn?.pValue);
        }
        return row;
      }),
      footnotes: ["Note. Individual CADF and PANIC idiosyncratic unit root statistics per cross-section."]
    });
  }

  if (c.plotPanelDist && cipsRes?.ok && cipsRes.intermediates.length > 0) {
    const svg = buildPanelTStatDistSvg(
      cipsRes.intermediates.map((r) => ({ entity: r.entity, stat: r.cadfStat })),
      { title: `CADF Individual t-Statistics — ${panelLabel}`, cv5: cipsRes.cv5, meanStat: cipsRes.cips }
    );
    if (svg) {
      blocks.push({
        id: `${prefixId}_plot_cips`,
        type: "chart",
        title: `CADF Individual t-Statistics — ${panelLabel}`,
        renderType: "svg",
        svg,
        footnotes: ["Note. Individual cross-section CADF t-statistics sorted ascending against the 5% CIPS critical value."]
      });
    }
  }

  return blocks;
}

/* ============================================================================
 * SAT MODULE EXPORT
 * ========================================================================== */

export default {
  meta: {
    id: "stationarity",
    name: "Stationarity Tests",
    category: "timeseries",
    engine: "js-worker",
    requiresData: true,
    version: "1.1.0",
    customPanel: true
  },

  slots: [],
  options: [],

  getDefaultCustomConfig: getDefaultStationarityConfig,
  renderCustomPanel: renderStationarityCustomPanel,
  onVariableRenamed: onStationarityVariableRenamed,
  onDataMutated: onStationarityDataMutated,

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const c = { ...getDefaultStationarityConfig(), ...(config.custom || {}) };
    const mode = c.mode === "panel" ? "panel" : "timeseries";

    if (mode === "timeseries") {
      const vars = c.tsVars || [];
      if (vars.length === 0) {
        errors.push("Select at least one Scale variable in 'Series to Test'.");
      }
      if (c.tsSubMode === "standard") {
        const anyStd = c.runAdf || c.runPp || c.runKpss || c.runDfGls ||
          c.runErsPt || c.runNgPerron || c.runVarianceRatio || c.runAllLevels || c.runGroupSummary;
        if (!anyStd) errors.push("Enable at least one Standard Unit Root test.");
      }
    } else {
      if (!c.panelEntityVar) errors.push("Assign an 'Entity / Cross-Section ID' variable.");
      if (!c.panelTimeVar) errors.push("Assign a 'Time / Period ID' variable.");
      if (c.panelEntityVar && c.panelTimeVar && c.panelEntityVar === c.panelTimeVar) {
        errors.push("Entity ID and Time ID must be distinct variables.");
      }
      if ((c.panelVars || []).length === 0) {
        errors.push("Select at least one Scale variable in 'Panel Series to Test'.");
      }
      if (c.panelSubMode === "independent") {
        const anyG1 = c.runPanelCsd || c.runPanelLlc || c.runPanelIps ||
          c.runPanelAdfFisher || c.runPanelPpFisher || c.runPanelBreitung || c.runPanelHadri;
        if (!anyG1) errors.push("Enable at least one 1st-Generation Panel Unit Root or CSD test.");
      } else {
        const anyG2 = c.runPanelCsd || c.runPanelCips || c.runPanelPanic;
        if (!anyG2) errors.push("Enable at least one 2nd-Generation Panel Unit Root or CSD test.");
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  async run(dataContext, config, runtime) {
    const c = { ...getDefaultStationarityConfig(), ...(config.custom || {}) };
    const mode = c.mode === "panel" ? "panel" : "timeseries";
    const diffOrder = diffOrderFromOption(c.testIn);
    const det = c.deterministic || "constant";
    const lagSel = c.lagSelection || "sic";
    const maxLag = c.customMaxLag ? Number(c.maxLagValue) : null;
    const fixedLag = Number(c.fixedLagValue) || 0;
    const lagSampleMode = c.lagSampleMode || "common";
    const kernel = c.kernel || "bartlett";
    const bwMethod = c.bandwidthMethod || "newey-west";
    const fixedBw = Number(c.fixedBandwidth) || 2;
    const prewhiten = Boolean(c.prewhiten);
    const spectralArMethod = c.spectralArMethod || "ar-gls";

    const blocks = [];
    let totalUsed = 0;
    let totalExcluded = 0;

    /* ========================================================================
     * BRANCH 1: TIME SERIES (STANDARD | BREAKPOINT | SEASONAL HEGY)
     * ====================================================================== */
    if (mode === "timeseries") {
      const varNames = c.tsVars || [];
      const tsSub = c.tsSubMode || "standard";
      const effDiffOrder = tsSub === "seasonal" ? 0 : diffOrder;
      const effSeasDiff = tsSub === "standard" && Boolean(c.seasonalDiff);

      runtime?.reportProgress?.("Extracting and transforming time series...");
      const commonPack = tsSub === "standard" && c.useBalancedSample
        ? prepareCommonSampleSeries(dataContext, varNames, {
            timeVar: c.tsTimeVar || null,
            logTransform: Boolean(c.logTransform),
            seasonalDiff: effSeasDiff,
            seasonalPeriod: Number(c.seasonalPeriod) || 4,
            diffOrder: effDiffOrder
          })
        : null;

      const seriesList = varNames.map((vName) =>
        commonPack
          ? commonPack.seriesMap[vName]
          : extractTimeSeries(dataContext, vName, {
              timeVar: c.tsTimeVar || null,
              logTransform: Boolean(c.logTransform),
              seasonalDiff: effSeasDiff,
              seasonalPeriod: Number(c.seasonalPeriod) || 4,
              diffOrder: effDiffOrder
            })
      );

      totalUsed = seriesList.length > 0 ? Math.max(...seriesList.map((s) => s.nUsed)) : 0;
      totalExcluded = seriesList.length > 0 ? Math.max(...seriesList.map((s) => s.nExcluded)) : 0;

      for (const s of seriesList) {
        if (s.hasInternalGaps) {
          blocks.push({ id: `ntc_gap_${safeId(s.name)}`, type: "notice", level: "warning", message: `${s.name}: ${s.internalMissing} internal missing observation(s) removed prior to differencing.` });
        }
        if (c.logTransform && s.nonPositiveForLog > 0) {
          blocks.push({ id: `ntc_log_${safeId(s.name)}`, type: "notice", level: "warning", message: `${s.name}: ${s.nonPositiveForLog} non-positive value(s) excluded under natural log transformation.` });
        }
      }

      /* ----------------------------------------------------------------------
       * SUB-MODE 1A: STANDARD UNIT ROOT
       * -------------------------------------------------------------------- */
      if (tsSub === "standard") {
        if (c.showDescriptives) {
          blocks.push({
            id: "tbl_ts_descriptives",
            type: "table",
            title: `Descriptive Statistics (${diffLabelFromOption(c.testIn)})`,
            columns: [
              { key: "series", label: "Series", align: "left", format: "text" },
              { key: "n", label: "T", align: "right", format: "integer" },
              { key: "mean", label: "Mean", align: "right", format: "number", decimals: 4 },
              { key: "sd", label: "SD", align: "right", format: "number", decimals: 4 },
              { key: "min", label: "Min", align: "right", format: "number", decimals: 4 },
              { key: "max", label: "Max", align: "right", format: "number", decimals: 4 },
              { key: "skew", label: "Skewness", align: "right", format: "number", decimals: 3 },
              { key: "kurt", label: "Kurtosis", align: "right", format: "number", decimals: 3 },
              { key: "jb", label: "Jarque-Bera", align: "right", format: "number", decimals: 3 },
              { key: "jbP", label: "p", align: "right", format: "pvalue", decimals: 3 }
            ],
            rows: seriesList.map((s) => {
              const d = computeSeriesDescriptives(s.values);
              return { series: s.name, n: d.n, mean: numOrNull(d.mean), sd: numOrNull(d.sd), min: numOrNull(d.min), max: numOrNull(d.max), skew: numOrNull(d.skewness), kurt: numOrNull(d.kurtosis), jb: numOrNull(d.jbStat), jbP: numOrNull(d.jbPValue) };
            }),
            footnotes: ["Note. Raw kurtosis reported (Normal = 3.000; EViews convention)."]
          });
        }

        const summaryRows = [];
        const detailBlocks = [];
        const auxBlocks = [];
        const diagBlocks = [];
        const plotBlocks = [];

        for (let idx = 0; idx < seriesList.length; idx++) {
          const s = seriesList[idx];
          const sid = safeId(s.name);
          runtime?.reportProgress?.(`Running standard unit root tests for ${s.name} (${idx + 1}/${seriesList.length})...`);

          if (c.runAdf) {
            const adf = runAdfTest(s.values, {
              deterministic: det, lagSelection: lagSel, maxLag, fixedLag, lagSampleMode,
              includeDiagnostics: Boolean(c.showResidualDiag),
              bgOrder: Number(c.bgLagOrder) || 2,
              archOrder: Number(c.archLagOrder) || 1
            });
            if (adf.ok) {
              summaryRows.push({
                series: s.name, test: "ADF (t-stat)", nullHyp: "Unit root",
                stat: numOrNull(adf.stat), cv1: numOrNull(adf.cv1), cv5: numOrNull(adf.cv5), cv10: numOrNull(adf.cv10),
                p: numOrNull(adf.pValue), spec: `Lag ${adf.selectedLag}/${adf.maxLag} (${lagSel.toUpperCase()})`, nEff: adf.nEff
              });
              if (c.showAuxEquations) {
                const tBlk = buildAuxEquationTable(`tbl_aux_adf_${sid}`, `ADF Auxiliary Test Equation — ${s.name}`, adf.auxReg);
                if (tBlk) auxBlocks.push(tBlk);
              }
              if (c.showResidualDiag && adf.diagnostics) {
                const dBlk = buildResidualDiagTable(`tbl_diag_adf_${sid}`, `ADF Residual Diagnostics — ${s.name}`, adf.diagnostics);
                if (dBlk) diagBlocks.push(dBlk);
              }
            } else {
              blocks.push({ id: `err_adf_${sid}`, type: "notice", level: "warning", message: `ADF (${s.name}): ${adf.error}` });
            }
          }

          if (c.runPp) {
            const pp = runPpTest(s.values, { deterministic: det, kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten });
            if (pp.ok) {
              summaryRows.push(
                { series: s.name, test: "Phillips-Perron Z(t)", nullHyp: "Unit root", stat: numOrNull(pp.zT), cv1: numOrNull(pp.cv1), cv5: numOrNull(pp.cv5), cv10: numOrNull(pp.cv10), p: numOrNull(pp.pValue), spec: `BW ${pp.lrv.bandwidth.toFixed(1)} (${kernel})`, nEff: pp.nEff },
                { series: s.name, test: "Phillips-Perron Z(ρ)", nullHyp: "Unit root", stat: numOrNull(pp.zRho), cv1: null, cv5: null, cv10: null, p: numOrNull(pp.zRhoPValue), spec: `BW ${pp.lrv.bandwidth.toFixed(1)} (${kernel})`, nEff: pp.nEff }
              );
              if (c.showAuxEquations) {
                const tBlk = buildAuxEquationTable(`tbl_aux_pp_${sid}`, `Phillips-Perron Auxiliary Regression — ${s.name}`, pp.auxReg, [
                  `Residual variance (no correction) = ${pp.lrv.gamma0.toFixed(4)}; HAC corrected variance (${kernel}, BW = ${pp.lrv.bandwidth.toFixed(1)}) = ${pp.lrv.omega2.toFixed(4)}.`
                ]);
                if (tBlk) auxBlocks.push(tBlk);
              }
            } else {
              blocks.push({ id: `err_pp_${sid}`, type: "notice", level: "warning", message: `PP (${s.name}): ${pp.error}` });
            }
          }

          if (c.runKpss) {
            const kpss = runKpssTest(s.values, { deterministic: det, kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten });
            if (kpss.ok) {
              summaryRows.push({
                series: s.name, test: `KPSS LM (${kpss.deterministic === "trend" ? "Trend" : "Level"})`, nullHyp: "Stationary",
                stat: numOrNull(kpss.stat), cv1: numOrNull(kpss.cv1), cv5: numOrNull(kpss.cv5), cv10: numOrNull(kpss.cv10),
                p: numOrNull(kpss.pValue), spec: `BW ${kpss.lrv.bandwidth.toFixed(1)} (${kernel})`, nEff: kpss.nEff
              });
            } else {
              blocks.push({ id: `err_kpss_${sid}`, type: "notice", level: "warning", message: `KPSS (${s.name}): ${kpss.error}` });
            }
          }

          if (c.runDfGls) {
            const dfg = runDfGlsTest(s.values, { deterministic: det, lagSelection: lagSel, maxLag, fixedLag, lagSampleMode });
            if (dfg.ok) {
              summaryRows.push({
                series: s.name, test: "ERS DF-GLS (t-stat)", nullHyp: "Unit root",
                stat: numOrNull(dfg.stat), cv1: numOrNull(dfg.cv1), cv5: numOrNull(dfg.cv5), cv10: numOrNull(dfg.cv10),
                p: numOrNull(dfg.pValue), spec: `Lag ${dfg.selectedLag}/${dfg.maxLag} (c=${dfg.cBar})`, nEff: dfg.nEff
              });
              if (c.showAuxEquations) {
                const tBlk = buildAuxEquationTable(`tbl_aux_dfgls_${sid}`, `ERS DF-GLS Auxiliary Equation — ${s.name}`, dfg.auxReg);
                if (tBlk) auxBlocks.push(tBlk);
              }
            } else {
              blocks.push({ id: `err_dfgls_${sid}`, type: "notice", level: "warning", message: `DF-GLS (${s.name}): ${dfg.error}` });
            }
          }

          if (c.runErsPt) {
            const pt = runErsPointOptimalTest(s.values, {
              deterministic: det, spectralMethod: spectralArMethod, lagSelection: lagSel, maxLag, fixedLag,
              kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten
            });
            if (pt.ok) {
              summaryRows.push({
                series: s.name, test: "ERS Point-Optimal (P_T)", nullHyp: "Unit root",
                stat: numOrNull(pt.stat), cv1: numOrNull(pt.cv1), cv5: numOrNull(pt.cv5), cv10: numOrNull(pt.cv10),
                p: null, spec: spectralArMethod === "kernel" ? `Kernel BW ${pt.bandwidth.toFixed(1)}` : `AR-GLS lag ${pt.selectedLag}`, nEff: pt.nEff
              });
            }
          }

          if (c.runNgPerron) {
            const np = runNgPerronTest(s.values, {
              deterministic: det, spectralMethod: spectralArMethod, lagSelection: lagSel, maxLag, fixedLag,
              kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten
            });
            if (np.ok) {
              detailBlocks.push({
                id: `tbl_np_${sid}`,
                type: "table",
                title: `Ng-Perron Modified Unit Root Tests — ${s.name}`,
                columns: [
                  { key: "metric", label: "Statistic", align: "left", format: "text" },
                  { key: "val", label: "Value", align: "right", format: "number", decimals: 4 },
                  { key: "cv1", label: "1% CV", align: "right", format: "number", decimals: 3 },
                  { key: "cv5", label: "5% CV", align: "right", format: "number", decimals: 3 },
                  { key: "cv10", label: "10% CV", align: "right", format: "number", decimals: 3 }
                ],
                rows: [
                  { metric: "MZa (Modified Phillips-Perron α)", val: numOrNull(np.mza), ...np.cvs.mza },
                  { metric: "MZt (Modified Phillips-Perron t)", val: numOrNull(np.mzt), ...np.cvs.mzt },
                  { metric: "MSB (Modified Sargan-Bhargava)", val: numOrNull(np.msb), ...np.cvs.msb },
                  { metric: "MPT (Modified Point-Optimal)", val: numOrNull(np.mpt), ...np.cvs.mpt }
                ],
                footnotes: [
                  `Note. H0: Unit root. Deterministic: ${detLabelFromOption(np.deterministic)}; T = ${np.nEff}; ` +
                  `Spectral LRV: ${np.spectralMethod === "kernel" ? `${kernel} (BW = ${np.bandwidth.toFixed(1)})` : `AR GLS-detrended (lag = ${np.selectedLag})`}.`
                ]
              });
            }
          }

          if (c.runVarianceRatio) {
            const vr = runVarianceRatioTest(s.values, { periods: parseVrPeriods(c.vrPeriods), unbiased: c.vrUnbiased !== false });
            if (vr.ok) {
              detailBlocks.push({
                id: `tbl_vr_${sid}`,
                type: "table",
                title: `Variance Ratio Test (Lo-MacKinlay & Chow-Denning) — ${s.name}`,
                columns: [
                  { key: "period", label: "Holding Period", align: "left", format: "text" },
                  { key: "vr", label: "Var. Ratio", align: "right", format: "number", decimals: 4 },
                  { key: "zHom", label: "z-Stat (Hom.)", align: "right", format: "number", decimals: 3 },
                  { key: "pHom", label: "p (Hom.)", align: "right", format: "pvalue", decimals: 3 },
                  { key: "zHet", label: "z*-Stat (Het.)", align: "right", format: "number", decimals: 3 },
                  { key: "pHet", label: "p (Het.)", align: "right", format: "pvalue", decimals: 3 }
                ],
                rows: [
                  { period: `Joint Max |z| (q = ${vr.joint.maxPeriodHom} / ${vr.joint.maxPeriodHet})`, vr: null, zHom: numOrNull(vr.joint.maxAbsZ), pHom: numOrNull(vr.joint.pHom), zHet: numOrNull(vr.joint.maxAbsZStar), pHet: numOrNull(vr.joint.pHet) },
                  ...vr.individual.map((r) => ({ period: `Period ${r.period}`, vr: numOrNull(r.vr), zHom: numOrNull(r.zHom), pHom: numOrNull(r.pHom), zHet: numOrNull(r.zHet), pHet: numOrNull(r.pHet) }))
                ],
                footnotes: [`Note. H0: Random walk (martingale). Increments n = ${vr.nIncrements}; ${vr.unbiased ? "Unbiased" : "MLE"} variance estimator.`]
              });
            }
          }

          if (c.showCorrelogram || c.plotCorrelogram) {
            const corr = computeCorrelogram(s.values, Number(c.correlogramMaxLag) || 16);
            if (corr.rows.length > 0) {
              if (c.showCorrelogram) {
                detailBlocks.push({
                  id: `tbl_corr_${sid}`,
                  type: "table",
                  title: `Correlogram (ACF, PACF & Ljung-Box Q) — ${s.name}`,
                  columns: [
                    { key: "lag", label: "Lag", align: "right", format: "integer" },
                    { key: "acf", label: "ACF", align: "right", format: "number", decimals: 4 },
                    { key: "pacf", label: "PACF", align: "right", format: "number", decimals: 4 },
                    { key: "qStat", label: "Q-Stat", align: "right", format: "number", decimals: 3 },
                    { key: "qP", label: "p", align: "right", format: "pvalue", decimals: 3 }
                  ],
                  rows: corr.rows.map((r) => ({ lag: r.lag, acf: numOrNull(r.acf), pacf: numOrNull(r.pacf), qStat: numOrNull(r.qStat), qP: numOrNull(r.qPValue) })),
                  footnotes: [`Note. T = ${corr.n}; approximate 95% white-noise band = ±${corr.ciBound95.toFixed(4)}.`]
                });
              }
              if (c.plotCorrelogram) {
                const svg = buildCorrelogramSvg(corr, { title: `Correlogram — ${s.name} (${diffLabelFromOption(c.testIn)})` });
                if (svg) plotBlocks.push({ id: `plt_corr_${sid}`, type: "chart", title: `ACF & PACF Correlogram — ${s.name}`, renderType: "svg", svg, footnotes: [`Note. Bartlett 95% bands at ±${corr.ciBound95.toFixed(3)}.`] });
              }
            }
          }

          if (c.plotSeries) {
            const svg = buildTimeSeriesLineSvg(s.values, { labels: s.labels, title: `${s.name} (${diffLabelFromOption(c.testIn)})`, yLabel: c.logTransform ? `ln(${s.name})` : s.name });
            if (svg) plotBlocks.push({ id: `plt_line_${sid}`, type: "chart", title: `Time Series Plot — ${s.name}`, renderType: "svg", svg, footnotes: [`Note. T = ${s.nUsed} observations.`] });
          }
        }

        if (summaryRows.length > 0) {
          blocks.unshift({
            id: "tbl_univ_summary",
            type: "table",
            title: `Univariate Unit Root & Stationarity Tests (${diffLabelFromOption(c.testIn)})`,
            columns: [
              { key: "series", label: "Series", align: "left", format: "text" },
              { key: "test", label: "Test", align: "left", format: "text" },
              { key: "nullHyp", label: "H0", align: "left", format: "text" },
              { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
              { key: "cv1", label: "1% CV", align: "right", format: "number", decimals: 3 },
              { key: "cv5", label: "5% CV", align: "right", format: "number", decimals: 3 },
              { key: "cv10", label: "10% CV", align: "right", format: "number", decimals: 3 },
              { key: "p", label: "p", align: "right", format: "pvalue", decimals: 3 },
              { key: "spec", label: "Lag / BW", align: "left", format: "text" },
              { key: "nEff", label: "Obs", align: "right", format: "integer" }
            ],
            rows: summaryRows,
            footnotes: [
              `Note. Deterministic: ${detLabelFromOption(det)}; Lag selection sample: ${lagSampleMode}. ADF & PP critical values and one-sided p-values from MacKinnon (1996, 2010). KPSS tests H0: stationarity.`
            ]
          });
        }

        // All-Levels Matrix uses `s.baseForDiff` (consistent with ln & seasonal diff!)
        if (c.runAllLevels) {
          const matrixRows = [];
          for (const s of seriesList) {
            const mat = runUnivariateIntegrationMatrix(s.baseForDiff, {
              tests: { adf: Boolean(c.runAdf || (!c.runPp && !c.runKpss)), pp: Boolean(c.runPp), kpss: Boolean(c.runKpss), dfgls: Boolean(c.runDfGls) },
              deterministic: det, lagSelection: lagSel, maxLag, fixedLag, lagSampleMode,
              kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten
            });
            for (const lv of mat) {
              matrixRows.push({
                series: s.name,
                level: lv.label,
                adf: lv.adf?.ok ? formatStatWithP(lv.adf.stat, lv.adf.pValue) : "—",
                pp: lv.pp?.ok ? formatStatWithP(lv.pp.stat, lv.pp.pValue) : "—",
                kpss: lv.kpss?.ok ? formatStatWithP(lv.kpss.stat, lv.kpss.pValue) : "—",
                dfgls: lv.dfgls?.ok ? `${lv.dfgls.stat.toFixed(3)} [5%: ${lv.dfgls.cv5.toFixed(2)}]` : "—"
              });
            }
          }
          const cols = [
            { key: "series", label: "Series", align: "left", format: "text" },
            { key: "level", label: "Order", align: "left", format: "text" },
            { key: "adf", label: "ADF (p)", align: "right", format: "text" }
          ];
          if (c.runPp) cols.push({ key: "pp", label: "PP Z(t) (p)", align: "right", format: "text" });
          if (c.runKpss) cols.push({ key: "kpss", label: "KPSS LM (p)", align: "right", format: "text" });
          if (c.runDfGls) cols.push({ key: "dfgls", label: "DF-GLS [5% CV]", align: "right", format: "text" });

          blocks.push({
            id: "tbl_all_levels_matrix",
            type: "table",
            title: "Integration Order Matrix — Level, 1st Difference & 2nd Difference",
            columns: cols,
            rows: matrixRows,
            footnotes: [
              `Note. Evaluated on ${c.logTransform ? "log-transformed " : ""}${effSeasDiff ? `seasonally differenced (s=${c.seasonalPeriod}) ` : ""}base series. ` +
              `Deterministic: ${detLabelFromOption(det)}; Lag selection: ${lagSel.toUpperCase()}; LRV: ${kernel} (${bwMethodLabel(bwMethod, fixedBw)}).`
            ]
          });
        }

        if (c.runGroupSummary && varNames.length >= 2) {
          const grpPanel = prepareGroupPanelSeries(dataContext, varNames, {
            timeVar: c.tsTimeVar || null,
            useBalancedSample: Boolean(c.useBalancedSample),
            logTransform: Boolean(c.logTransform),
            seasonalDiff: effSeasDiff,
            seasonalPeriod: Number(c.seasonalPeriod) || 4,
            diffOrder: effDiffOrder
          });
          blocks.push(...buildPanelGen1Blocks(grpPanel, `Group (${varNames.join(", ")})`, c, "grp", true));
        }

        blocks.push(...detailBlocks, ...auxBlocks, ...diagBlocks, ...plotBlocks);

        return {
          title: "Stationarity & Unit Root Tests — Standard Time Series",
          subtitle: `${diffLabelFromOption(c.testIn)} | ${detLabelFromOption(det)} | ${varNames.length} series`,
          meta: { nUsed: totalUsed, nExcluded: totalExcluded },
          blocks
        };
      }

      /* ----------------------------------------------------------------------
       * SUB-MODE 1B: BREAKPOINT UNIT ROOT (EVIEWS 13 IO & AO)
       * -------------------------------------------------------------------- */
      if (tsSub === "breakpoint") {
        const bpSummaryRows = [];
        const auxBlocks = [];
        const plotBlocks = [];

        for (let idx = 0; idx < seriesList.length; idx++) {
          const s = seriesList[idx];
          const sid = safeId(s.name);
          runtime?.reportProgress?.(`Running Breakpoint Unit Root test for ${s.name} (${idx + 1}/${seriesList.length})...`);

          const bp = runBreakpointUnitRootTest(s.values, {
            labels: s.labels,
            breakType: c.breakType || "io",
            trendSpec: c.trendSpec || "constant",
            breakSpec: c.trendSpec === "constant" ? "intercept" : (c.breakSpec || "both"),
            breakSelection: c.breakSelection || "min-t",
            lagSelection: ["sic", "aic", "hqic", "tstat", "fixed"].includes(lagSel) ? lagSel : "sic",
            maxLag,
            fixedLag,
            trim: Number(c.breakTrim) || 0.05
          });

          if (bp.ok) {
            bpSummaryRows.push({
              series: s.name,
              model: bp.modelLabel,
              stat: numOrNull(bp.stat),
              cv1: numOrNull(bp.cv1),
              cv5: numOrNull(bp.cv5),
              cv10: numOrNull(bp.cv10),
              brk: `${bp.breakLabel} (obs ${bp.breakObsNumber})`,
              lag: bp.selectedLag,
              nEff: bp.nEff
            });

            if (c.showAuxEquations) {
              const tBlk = buildAuxEquationTable(`tbl_aux_bp_${sid}`, `Breakpoint Auxiliary Test Equation (${bp.test}) — ${s.name}`, bp.auxReg, [
                `Break date: ${bp.breakLabel} (obs ${bp.breakObsNumber}, λ = ${bp.breakFraction.toFixed(3)}); Lag = ${bp.selectedLag}/${bp.maxLag}.`
              ]);
              if (tBlk) auxBlocks.push(tBlk);
            }

            if (c.plotSeries) {
              const svg = buildTimeSeriesLineSvg(s.values, {
                labels: s.labels,
                title: `${s.name} (${diffLabelFromOption(c.testIn)}) with Structural Break`,
                yLabel: c.logTransform ? `ln(${s.name})` : s.name,
                breakIndex: bp.breakIndex,
                breakLabel: bp.breakLabel
              });
              if (svg) plotBlocks.push({ id: `plt_bp_line_${sid}`, type: "chart", title: `Time Series with Break Point — ${s.name}`, renderType: "svg", svg, footnotes: [`Note. Break date identified at ${bp.breakLabel}.`] });
            }

            if (c.plotBreakpoint) {
              const svg = buildBreakpointPathSvg(bp, { title: `Breakpoint Sequential Dickey-Fuller t-Statistic — ${s.name}` });
              if (svg) plotBlocks.push({ id: `plt_bp_path_${sid}`, type: "chart", title: `Sequential Breakpoint t-Statistic — ${s.name}`, renderType: "svg", svg, footnotes: [`Note. ${bp.test}; selection = ${bp.breakSelection}; trimming = ${(bp.trim * 100).toFixed(0)}%.`] });
            }
          } else {
            blocks.push({ id: `err_bp_${sid}`, type: "notice", level: "warning", message: `Breakpoint (${s.name}): ${bp.error}` });
          }
        }

        if (bpSummaryRows.length > 0) {
          blocks.unshift({
            id: "tbl_bp_summary",
            type: "table",
            title: `Breakpoint Unit Root Test (${c.breakType === "ao" ? "Additive Outlier" : "Innovational Outlier"} — ${diffLabelFromOption(c.testIn)})`,
            columns: [
              { key: "series", label: "Series", align: "left", format: "text" },
              { key: "model", label: "Specification", align: "left", format: "text" },
              { key: "stat", label: "t-Statistic", align: "right", format: "number", decimals: 4 },
              { key: "cv1", label: "1% CV", align: "right", format: "number", decimals: 3 },
              { key: "cv5", label: "5% CV", align: "right", format: "number", decimals: 3 },
              { key: "cv10", label: "10% CV", align: "right", format: "number", decimals: 3 },
              { key: "brk", label: "Break Date", align: "right", format: "text" },
              { key: "lag", label: "Lag", align: "right", format: "integer" },
              { key: "nEff", label: "Obs", align: "right", format: "integer" }
            ],
            rows: bpSummaryRows,
            footnotes: [
              `Note. H0: Unit root with structural break. Selection: ${c.breakSelection}; trimming = ${((Number(c.breakTrim) || 0.05) * 100).toFixed(0)}%. ` +
              "Critical values from Vogelsang (1993) / Vogelsang & Perron (1998) matching EViews 13."
            ]
          });
        }

        blocks.push(...auxBlocks, ...plotBlocks);

        return {
          title: "Breakpoint Unit Root Test",
          subtitle: `${c.breakType === "ao" ? "Additive Outlier (AO)" : "Innovational Outlier (IO)"} | ${diffLabelFromOption(c.testIn)}`,
          meta: { nUsed: totalUsed, nExcluded: totalExcluded },
          blocks
        };
      }

      /* ----------------------------------------------------------------------
       * SUB-MODE 1C: SEASONAL UNIT ROOT (HEGY)
       * -------------------------------------------------------------------- */
      const auxBlocks = [];
      const corrBlocks = [];
      const plotBlocks = [];

      for (let idx = 0; idx < seriesList.length; idx++) {
        const s = seriesList[idx];
        const sid = safeId(s.name);
        runtime?.reportProgress?.(`Running HEGY Seasonal Unit Root test for ${s.name} (${idx + 1}/${seriesList.length})...`);

        const hegy = runHegySeasonalTest(s.values, {
          period: Number(c.hegyPeriod) === 12 ? 12 : 4,
          deterministic: c.hegyDet || "constant+seasonal",
          lagSelection: ["sic", "aic", "fixed"].includes(lagSel) ? lagSel : "sic",
          maxLag,
          fixedLag
        });

        if (hegy.ok) {
          blocks.push({
            id: `tbl_hegy_${sid}`,
            type: "table",
            title: `HEGY Seasonal Unit Root Test (s = ${hegy.period}) — ${s.name}`,
            columns: [
              { key: "name", label: "Frequency Test", align: "left", format: "text" },
              { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
              { key: "cv1", label: "1% CV", align: "right", format: "number", decimals: 3 },
              { key: "cv5", label: "5% CV", align: "right", format: "number", decimals: 3 },
              { key: "cv10", label: "10% CV", align: "right", format: "number", decimals: 3 }
            ],
            rows: hegy.statistics.map((st) => ({
              name: st.name, stat: numOrNull(st.stat), cv1: numOrNull(st.cv1), cv5: numOrNull(st.cv5), cv10: numOrNull(st.cv10)
            })),
            footnotes: [`Note. H0: Unit root at specified frequency. Deterministic: ${hegy.deterministic}; augmented lag = ${hegy.selectedLag}; effective n = ${hegy.nEff}.`]
          });

          if (c.showAuxEquations) {
            const tBlk = buildAuxEquationTable(`tbl_aux_hegy_${sid}`, `HEGY Auxiliary Regression — ${s.name}`, hegy.auxReg);
            if (tBlk) auxBlocks.push(tBlk);
          }
        } else {
          blocks.push({ id: `err_hegy_${sid}`, type: "notice", level: "warning", message: `HEGY (${s.name}): ${hegy.error}` });
        }

        if (c.showCorrelogram || c.plotCorrelogram) {
          const corr = computeCorrelogram(s.values, Number(c.correlogramMaxLag) || 16);
          if (corr.rows.length > 0) {
            if (c.showCorrelogram) {
              corrBlocks.push({
                id: `tbl_corr_${sid}`,
                type: "table",
                title: `Correlogram (ACF, PACF & Ljung-Box Q) — ${s.name}`,
                columns: [
                  { key: "lag", label: "Lag", align: "right", format: "integer" },
                  { key: "acf", label: "ACF", align: "right", format: "number", decimals: 4 },
                  { key: "pacf", label: "PACF", align: "right", format: "number", decimals: 4 },
                  { key: "qStat", label: "Q-Stat", align: "right", format: "number", decimals: 3 },
                  { key: "qP", label: "p", align: "right", format: "pvalue", decimals: 3 }
                ],
                rows: corr.rows.map((r) => ({ lag: r.lag, acf: numOrNull(r.acf), pacf: numOrNull(r.pacf), qStat: numOrNull(r.qStat), qP: numOrNull(r.qPValue) })),
                footnotes: [`Note. T = ${corr.n}; approximate 95% white-noise band = ±${corr.ciBound95.toFixed(4)}.`]
              });
            }
            if (c.plotCorrelogram) {
              const svg = buildCorrelogramSvg(corr, { title: `Correlogram — ${s.name}` });
              if (svg) plotBlocks.push({ id: `plt_corr_${sid}`, type: "chart", title: `ACF & PACF Correlogram — ${s.name}`, renderType: "svg", svg, footnotes: [`Note. Bartlett 95% bands at ±${corr.ciBound95.toFixed(3)}.`] });
            }
          }
        }

        if (c.plotSeries) {
          const svg = buildTimeSeriesLineSvg(s.values, { labels: s.labels, title: `${s.name} (Level)`, yLabel: c.logTransform ? `ln(${s.name})` : s.name });
          if (svg) plotBlocks.push({ id: `plt_line_${sid}`, type: "chart", title: `Time Series Plot — ${s.name}`, renderType: "svg", svg, footnotes: [`Note. T = ${s.nUsed} observations.`] });
        }
      }

      blocks.push(...auxBlocks, ...corrBlocks, ...plotBlocks);

      return {
        title: `Seasonal Unit Root Test (HEGY, s = ${Number(c.hegyPeriod) === 12 ? 12 : 4})`,
        subtitle: `${c.hegyDet} | ${varNames.length} series`,
        meta: { nUsed: totalUsed, nExcluded: totalExcluded },
        blocks
      };
    }

    /* ========================================================================
     * BRANCH 2: PANEL DATA (INDEPENDENT 1ST-GEN | DEPENDENT 2ND-GEN)
     * ====================================================================== */
    const panelVars = c.panelVars || [];
    const pSub = c.panelSubMode === "dependent" ? "dependent" : "independent";

    for (let idx = 0; idx < panelVars.length; idx++) {
      const vName = panelVars[idx];
      const sid = safeId(vName);
      runtime?.reportProgress?.(`Running ${pSub === "dependent" ? "2nd-Gen" : "1st-Gen"} Panel Unit Root tests for ${vName} (${idx + 1}/${panelVars.length})...`);

      const panel = preparePanelSeries(dataContext, c.panelEntityVar, c.panelTimeVar, vName, {
        useBalancedSample: Boolean(c.useBalancedSample),
        logTransform: Boolean(c.logTransform),
        diffOrder
      });

      totalUsed = Math.max(totalUsed, panel.totalObs);
      totalExcluded = Math.max(totalExcluded, panel.excludedRows);

      if (panel.N < 2) {
        blocks.push({ id: `err_panel_${sid}`, type: "notice", level: "error", message: `${vName}: Fewer than 2 valid cross-sectional units with >= 4 observations available.` });
        continue;
      }

      if (c.showDescriptives) {
        const allVals = panel.units.flatMap((u) => u.values);
        const d = computeSeriesDescriptives(allVals);
        blocks.push({
          id: `tbl_pdesc_${sid}`,
          type: "table",
          title: `Panel Series Summary — ${vName} (${diffLabelFromOption(c.testIn)})`,
          columns: [
            { key: "series", label: "Series", align: "left", format: "text" },
            { key: "N", label: "N (Units)", align: "right", format: "integer" },
            { key: "tRange", label: "T Range", align: "right", format: "text" },
            { key: "obs", label: "Total Obs", align: "right", format: "integer" },
            { key: "mean", label: "Mean", align: "right", format: "number", decimals: 4 },
            { key: "sd", label: "SD", align: "right", format: "number", decimals: 4 },
            { key: "min", label: "Min", align: "right", format: "number", decimals: 4 },
            { key: "max", label: "Max", align: "right", format: "number", decimals: 4 }
          ],
          rows: [{
            series: vName,
            N: panel.N,
            tRange: panel.minT === panel.maxT ? `${panel.minT} (Balanced)` : `${panel.minT}–${panel.maxT} (Unbalanced)`,
            obs: panel.totalObs,
            mean: numOrNull(d.mean),
            sd: numOrNull(d.sd),
            min: numOrNull(d.min),
            max: numOrNull(d.max)
          }],
          footnotes: [`Note. Entity ID: ${c.panelEntityVar}; Time ID: ${c.panelTimeVar}.`]
        });
      }

      if (pSub === "dependent") {
        blocks.push(...buildPanelGen2Blocks(panel, vName, c, `pnl2_${sid}`));
      } else {
        blocks.push(...buildPanelGen1Blocks(panel, vName, c, `pnl1_${sid}`, false));
      }
    }

    return {
      title: pSub === "dependent"
        ? "Panel Unit Root Tests — Cross-Sectionally Dependent (2nd Gen)"
        : "Panel Unit Root Tests — Cross-Sectionally Independent (1st Gen)",
      subtitle: `${diffLabelFromOption(c.testIn)} | ${detLabelFromOption(det)} | Entity: ${c.panelEntityVar}, Time: ${c.panelTimeVar}`,
      meta: { nUsed: totalUsed, nExcluded: totalExcluded },
      blocks
    };
  }
};
