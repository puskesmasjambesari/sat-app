/**
 * stationarity.js — SAT Stationarity & Unit Root Tests Module
 * -----------------------------------------------------------
 * Adaptive 2-Mode Custom Panel (EViews 12/13, STATA 17 MP, R, Python, SPSS, Minitab, SAS parity):
 *  - Mode 1: Time Series (Univariate & EViews Group Unit Root)
 *      Defaults checked: ADF, Phillips-Perron (PP), KPSS
 *      Optional: ERS DF-GLS, ERS Point-Optimal, Ng-Perron, Breakpoint (Zivot-Andrews IO / AO),
 *                Variance Ratio (Lo-MacKinlay & Chow-Denning), HEGY Seasonal (s=4/12),
 *                All-Levels Integration Summary, Group Unit Root Summary
 *  - Mode 2: Panel Data (Gen-1 Independent & Gen-2 Cross-Sectionally Dependent)
 *      Defaults checked: CSD Pre-Test (Pesaran CD, BP LM, Scaled LM, BC-Scaled LM),
 *                        LLC, IPS, ADF-Fisher, PP-Fisher
 *      Optional: Breitung (+ Breitung-Das Robust), Hadri LM, Cross-Sectional Demean,
 *                Pesaran CADF/CIPS (+ Truncated CIPS*), Bai & Ng PANIC (full EViews options)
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
  runPanelHadriTest,
  runPanelCipsTest,
  runPanelPanicTest
} from "./panelUnitRootCore.js";

import {
  buildTimeSeriesLineSvg,
  buildCorrelogramSvg,
  buildBreakpointPathSvg,
  buildPanelTStatDistSvg
} from "./tsPlots.js";

/* ============================================================================
 * MODULE-LEVEL UI STATE (PRESERVED ACROSS rerender() IN CONFIG PANEL)
 * ========================================================================== */

const uiState = {
  selectedVars: new Set(),
  availScrollTop: 0
};

/* ============================================================================
 * BADGE & FORMATTING HELPERS (SAT v2.5 COLOR-CODED SCALE BADGE STANDARD)
 * ========================================================================== */

function getMeasureBadgeSpec(v) {
  if (v.measure === "scale") {
    return { text: "Scale", bg: "#dbeafe", color: "#1d4ed8", border: "#93c5fd" };
  }
  if (v.measure === "ordinal") {
    return { text: "Ord", bg: "#ede9fe", color: "#6d28d9", border: "#c4b5fd" };
  }
  if ((v.uniqueCount ?? 0) <= 2) {
    return { text: "Nom", bg: "#dcfce7", color: "#15803d", border: "#86efac" };
  }
  return { text: "Mult", bg: "#fef3c7", color: "#b45309", border: "#fcd34d" };
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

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
 * APA OUTPUT BLOCK BUILDERS (PURE COMPUTATION — ZERO NARRATIVE)
 * ========================================================================== */

function buildAuxEquationTable(id, title, fit, footnotes = []) {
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
    footnotes: [statsNote, ...footnotes]
  };
}

function buildResidualDiagTable(id, title, diag) {
  if (!diag) return null;
  const rows = [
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
  ];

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
    rows,
    footnotes: [
      "Note. Computed on residuals of the ADF auxiliary test equation (zero-filled pre-sample for Breusch-Godfrey LM)."
    ]
  };
}

function buildPanelSummaryBlocks(panel, panelLabel, cfg, prefixId, isGroup = false) {
  const blocks = [];
  const det = cfg.deterministic || "constant";
  const lagSel = cfg.lagSelection || "sic";
  const maxLag = cfg.customMaxLag ? Number(cfg.maxLagValue) : null;
  const fixedLag = Number(cfg.fixedLagValue) || 0;
  const kernel = cfg.kernel || "bartlett";
  const bwMethod = cfg.bandwidthMethod || "newey-west";
  const fixedBw = Number(cfg.fixedBandwidth) || 2;
  const prewhiten = Boolean(cfg.prewhiten);

  const workPanelGen1 = !isGroup && cfg.panelDemean ? applyCrossSectionalDemean(panel) : panel;

  // 1. Cross-Sectional Dependence Pre-Test (Mode Panel only)
  if (!isGroup && cfg.runPanelCsd) {
    const csd = runPanelCsdPreTest(panel, {
      basis: cfg.csdBasis || "adf-residuals",
      deterministic: det,
      lagSelection: lagSel,
      maxLag,
      fixedLag
    });
    if (csd.ok) {
      blocks.push({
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
      });
    } else {
      blocks.push({ id: `${prefixId}_csd_err`, type: "notice", level: "warning", message: `CSD Pre-Test (${panelLabel}): ${csd.error}` });
    }
  }

  // 2. Gen-1 Summary Table (EViews Panel / Group Unit Root Summary parity)
  const doLlc = isGroup ? true : Boolean(cfg.runPanelLlc);
  const doBreitung = isGroup ? det === "trend" : Boolean(cfg.runPanelBreitung);
  const doIps = isGroup ? det !== "none" : Boolean(cfg.runPanelIps);
  const doAdfF = isGroup ? true : Boolean(cfg.runPanelAdfFisher);
  const doPpF = isGroup ? true : Boolean(cfg.runPanelPpFisher);
  const doHadri = isGroup ? false : Boolean(cfg.runPanelHadri);

  const summaryRows = [];
  const footnotes = [
    `Note. Specification: ${diffLabelFromOption(cfg.testIn)}; Exogenous: ${detLabelFromOption(det)}; ` +
    `Lag selection: ${lagSel.toUpperCase()}${cfg.customMaxLag ? ` (max = ${maxLag})` : " (Auto Schwert)"}; ` +
    `Spectral LRV: ${kernel} kernel (${bwMethod}${bwMethod === "fixed" ? ` = ${fixedBw}` : ""}${prewhiten ? ", AR(1) prewhitened" : ""}).`
  ];
  if (!isGroup && cfg.panelDemean) {
    footnotes.push("Cross-sectional means subtracted prior to Gen-1 unit root tests (STATA demean option).");
  }
  if (!panel.isBalanced) {
    footnotes.push(`Unbalanced panel detected (T range: ${panel.minT}–${panel.maxT}; N = ${panel.N}).`);
  }

  let llcRes = null;
  let breitungRes = null;
  let ipsRes = null;
  let adfFisherRes = null;
  let ppFisherRes = null;
  let hadriRes = null;

  if (doLlc) {
    llcRes = runPanelLlcTest(workPanelGen1, {
      deterministic: det, lagSelection: lagSel, maxLag, fixedLag,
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
    breitungRes = runPanelBreitungTest(workPanelGen1, {
      deterministic: det, lagSelection: lagSel, maxLag, fixedLag,
      robust: Boolean(cfg.breitungRobust)
    });
    if (breitungRes.ok) {
      summaryRows.push({
        nullHyp: "Common unit root",
        method: breitungRes.methodLabel,
        stat: numOrNull(breitungRes.stat),
        p: numOrNull(breitungRes.pValue),
        nCross: breitungRes.nCross,
        nObs: breitungRes.totalObs
      });
      if (breitungRes.note) footnotes.push(breitungRes.note);
    }
  }

  if (doIps) {
    ipsRes = runPanelIpsTest(workPanelGen1, {
      deterministic: det, lagSelection: lagSel, maxLag, fixedLag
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
    adfFisherRes = runPanelFisherTest(workPanelGen1, "adf", {
      deterministic: det, lagSelection: lagSel, maxLag, fixedLag
    });
    if (adfFisherRes.ok) {
      summaryRows.push(
        {
          nullHyp: "Individual unit root",
          method: `ADF - Fisher Chi-square (df = ${adfFisherRes.chi2.df})`,
          stat: numOrNull(adfFisherRes.chi2.stat),
          p: numOrNull(adfFisherRes.chi2.pValue),
          nCross: adfFisherRes.nCross,
          nObs: adfFisherRes.totalObs
        },
        {
          nullHyp: "Individual unit root",
          method: "ADF - Choi Z-stat",
          stat: numOrNull(adfFisherRes.choiZ.stat),
          p: numOrNull(adfFisherRes.choiZ.pValue),
          nCross: adfFisherRes.nCross,
          nObs: adfFisherRes.totalObs
        },
        {
          nullHyp: "Individual unit root",
          method: `ADF - Inverse Logit L* (df = ${adfFisherRes.logitL.df})`,
          stat: numOrNull(adfFisherRes.logitL.stat),
          p: numOrNull(adfFisherRes.logitL.pValue),
          nCross: adfFisherRes.nCross,
          nObs: adfFisherRes.totalObs
        },
        {
          nullHyp: "Individual unit root",
          method: "ADF - Modified Inv. Chi-square Pm",
          stat: numOrNull(adfFisherRes.modPm.stat),
          p: numOrNull(adfFisherRes.modPm.pValue),
          nCross: adfFisherRes.nCross,
          nObs: adfFisherRes.totalObs
        }
      );
    }
  }

  if (doPpF) {
    ppFisherRes = runPanelFisherTest(workPanelGen1, "pp", {
      deterministic: det, kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten
    });
    if (ppFisherRes.ok) {
      summaryRows.push(
        {
          nullHyp: "Individual unit root",
          method: `PP - Fisher Chi-square (df = ${ppFisherRes.chi2.df})`,
          stat: numOrNull(ppFisherRes.chi2.stat),
          p: numOrNull(ppFisherRes.chi2.pValue),
          nCross: ppFisherRes.nCross,
          nObs: ppFisherRes.totalObs
        },
        {
          nullHyp: "Individual unit root",
          method: "PP - Choi Z-stat",
          stat: numOrNull(ppFisherRes.choiZ.stat),
          p: numOrNull(ppFisherRes.choiZ.pValue),
          nCross: ppFisherRes.nCross,
          nObs: ppFisherRes.totalObs
        },
        {
          nullHyp: "Individual unit root",
          method: `PP - Inverse Logit L* (df = ${ppFisherRes.logitL.df})`,
          stat: numOrNull(ppFisherRes.logitL.stat),
          p: numOrNull(ppFisherRes.logitL.pValue),
          nCross: ppFisherRes.nCross,
          nObs: ppFisherRes.totalObs
        },
        {
          nullHyp: "Individual unit root",
          method: "PP - Modified Inv. Chi-square Pm",
          stat: numOrNull(ppFisherRes.modPm.stat),
          p: numOrNull(ppFisherRes.modPm.pValue),
          nCross: ppFisherRes.nCross,
          nObs: ppFisherRes.totalObs
        }
      );
    }
  }

  if (doHadri) {
    hadriRes = runPanelHadriTest(workPanelGen1, {
      deterministic: det, kernel, bandwidthMethod: bwMethod, fixedBandwidth: fixedBw, prewhiten
    });
    if (hadriRes.ok) {
      summaryRows.push(
        {
          nullHyp: "Stationarity (H0)",
          method: "Hadri Z-stat (Homoscedastic)",
          stat: numOrNull(hadriRes.zHom),
          p: numOrNull(hadriRes.pHom),
          nCross: hadriRes.nCross,
          nObs: hadriRes.totalObs
        },
        {
          nullHyp: "Stationarity (H0)",
          method: "Heteroscedastic Consistent Z-stat",
          stat: numOrNull(hadriRes.zHet),
          p: numOrNull(hadriRes.pHet),
          nCross: hadriRes.nCross,
          nObs: hadriRes.totalObs
        }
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

  // 3. Gen-2: Pesaran (2007) CADF / CIPS
  let cipsRes = null;
  if (!isGroup && cfg.runPanelCips) {
    cipsRes = runPanelCipsTest(panel, {
      deterministic: det,
      lagSelection: ["sic", "aic", "hqic", "fixed"].includes(lagSel) ? lagSel : "sic",
      maxLag,
      fixedLag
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
          {
            metric: "CIPS (Mean CADF t-stat)",
            stat: numOrNull(cipsRes.cips),
            cv1: numOrNull(cipsRes.cv1),
            cv5: numOrNull(cipsRes.cv5),
            cv10: numOrNull(cipsRes.cv10),
            nCross: cipsRes.nCross
          },
          {
            metric: `Truncated CIPS* [-${cipsRes.truncationBounds.k1}, ${cipsRes.truncationBounds.k2}]`,
            stat: numOrNull(cipsRes.cipsTruncated),
            cv1: numOrNull(cipsRes.cv1),
            cv5: numOrNull(cipsRes.cv5),
            cv10: numOrNull(cipsRes.cv10),
            nCross: cipsRes.nCross
          }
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

  // 4. Gen-2: Bai & Ng (2004, 2010) PANIC
  let panicRes = null;
  if (!isGroup && cfg.runPanelPanic) {
    panicRes = runPanelPanicTest(panel, {
      deterministic: det === "trend" ? "trend" : "constant",
      adfLagSelection: cfg.panicAdfLagSel || "aic",
      adfMaxLag: Number(cfg.panicAdfMaxLag ?? 2),
      adfFixedLag: Number(cfg.panicAdfMaxLag ?? 2),
      factorMethod: cfg.panicFactorMethod || "bai-ng",
      factorCriterion: cfg.panicFactorCriterion || "average",
      maxFactorsMode: cfg.panicMaxFactorsMode || "schwert",
      maxFactorsFixed: Number(cfg.panicMaxFactorsFixed ?? 4),
      fixedFactors: Number(cfg.panicMaxFactorsFixed ?? 1),
      timeDemean: Boolean(cfg.panicTimeDemean),
      crossDemean: Boolean(cfg.panicCrossDemean),
      timeStandardize: Boolean(cfg.panicTimeStandardize),
      crossStandardize: Boolean(cfg.panicCrossStandardize),
      mqType: cfg.panicMqType || "mqc",
      mqLagSelection: cfg.panicMqLagSel || "aic",
      mqMaxLag: Number(cfg.panicMqMaxLag ?? 2),
      kernel,
      bandwidthMethod: bwMethod,
      fixedBandwidth: fixedBw,
      prewhiten,
      runMcSimulation: Boolean(cfg.panicRunMc),
      mcReplications: Number(cfg.panicMcReps ?? 500),
      asymptoticLength: Number(cfg.panicMcLen ?? 250),
      randomSeed: Number(cfg.panicMcSeed ?? 12345)
    });

    if (panicRes.ok) {
      // 4a. Factor Selection Criteria Table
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

      // 4b. Common Factor Unit Root / MQc / MQf Table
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
            ? `MQ p-values simulated via Monte Carlo (${cfg.panicMcReps} replications, length ${cfg.panicMcLen}, seed ${cfg.panicMcSeed}).`
            : "Enable Monte Carlo simulation in PANIC Settings to compute simulated MQ p-values.")
        ]
      });

      // 4c. Pooled Idiosyncratic Tests (Bai & Ng 2004 Pe & 2010 Pa, Pb, PMSB)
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
          `Note. H0: Non-stationary idiosyncratic components after removing r = ${panicRes.pca.rSelected} common factor(s). ` +
          `Deterministic: ${detLabelFromOption(panicRes.deterministic)}; N = ${panicRes.N}; T = ${panicRes.Tdiff}.`
        ]
      });
    } else {
      blocks.push({ id: `${prefixId}_panic_err`, type: "notice", level: "warning", message: `Bai & Ng PANIC (${panelLabel}): ${panicRes.error}` });
    }
  }

  // 5. Optional Intermediate Cross-Section Results Table
  if (cfg.showIntermediate) {
    const baseInter = adfFisherRes?.intermediates || ipsRes?.intermediates || llcRes?.intermediates || [];
    if (baseInter.length > 0) {
      const ppMap = new Map((ppFisherRes?.intermediates || []).map((r) => [r.entity, r]));
      const cipsMap = new Map((cipsRes?.intermediates || []).map((r) => [r.entity, r]));
      const panicMap = new Map((panicRes?.intermediates || []).map((r) => [r.entity, r]));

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
      if (cipsMap.size > 0) {
        cols.push({ key: "cadf", label: "CADF t-Stat", align: "right", format: "number", decimals: 3 });
      }
      if (panicMap.size > 0) {
        cols.push({ key: "panicT", label: "PANIC Idio t", align: "right", format: "number", decimals: 3 });
      }
      cols.push({ key: "obs", label: "Obs", align: "right", format: "integer" });

      const rows = baseInter.map((r) => {
        const pp = ppMap.get(r.entity);
        const cp = cipsMap.get(r.entity);
        const pn = panicMap.get(r.entity);
        const obj = {
          entity: r.entity,
          adfT: numOrNull(r.tStat),
          adfP: numOrNull(r.pValue),
          lag: Number.isFinite(r.lag) ? r.lag : null,
          obs: r.obs
        };
        if (ppMap.size > 0) {
          obj.ppT = numOrNull(pp?.tStat);
          obj.ppP = numOrNull(pp?.pValue);
        }
        if (cipsMap.size > 0) obj.cadf = numOrNull(cp?.cadfStat);
        if (panicMap.size > 0) obj.panicT = numOrNull(pn?.tStat);
        return obj;
      });

      blocks.push({
        id: `${prefixId}_intermediate`,
        type: "table",
        title: `Intermediate Cross-Section Unit Root Results — ${panelLabel}`,
        columns: cols,
        rows,
        footnotes: ["Note. Individual ADF, PP, CADF, and PANIC idiosyncratic unit root statistics per cross-sectional unit."]
      });
    }
  }

  // 6. Optional Panel Individual t-Stat Distribution SVG Plot
  if (cfg.plotPanelDist) {
    const plotSrc = cipsRes?.ok
      ? {
          title: `CADF Individual t-Statistics — ${panelLabel}`,
          cv5: cipsRes.cv5,
          meanStat: cipsRes.cips,
          units: cipsRes.intermediates.map((r) => ({ entity: r.entity, stat: r.cadfStat }))
        }
      : (adfFisherRes?.ok || ipsRes?.ok || llcRes?.ok)
        ? {
            title: `Cross-Section ADF t-Statistics — ${panelLabel}`,
            cv5: det === "trend" ? -3.41 : det === "none" ? -1.94 : -2.86,
            meanStat: ipsRes?.ok ? ipsRes.tBar : null,
            units: (adfFisherRes?.intermediates || ipsRes?.intermediates || llcRes?.intermediates).map((r) => ({
              entity: r.entity,
              stat: r.tStat
            }))
          }
        : null;

    if (plotSrc && plotSrc.units.length > 0) {
      const svg = buildPanelTStatDistSvg(plotSrc.units, {
        title: plotSrc.title,
        cv5: plotSrc.cv5,
        meanStat: plotSrc.meanStat
      });
      if (svg) {
        blocks.push({
          id: `${prefixId}_plot_dist`,
          type: "chart",
          title: plotSrc.title,
          renderType: "svg",
          svg,
          footnotes: ["Note. Individual cross-section t-statistics sorted ascending against the 5% critical benchmark."]
        });
      }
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
    version: "1.0.0",
    customPanel: true
  },

  slots: [],

  options: [
    {
      group: "Series Transformation & Specification",
      collapsed: false,
      items: [
        {
          id: "testIn",
          type: "select",
          label: "Test for unit root in",
          default: "level",
          choices: [
            { value: "level", label: "Level" },
            { value: "diff1", label: "1st difference" },
            { value: "diff2", label: "2nd difference" }
          ]
        },
        {
          id: "deterministic",
          type: "select",
          label: "Include in test equation",
          default: "constant",
          choices: [
            { value: "constant", label: "Intercept (Constant)" },
            { value: "trend", label: "Trend and Intercept" },
            { value: "none", label: "None" }
          ]
        },
        { id: "logTransform", type: "checkbox", label: "Natural log transformation (ln)", default: false },
        { id: "seasonalDiff", type: "checkbox", label: "Seasonal difference", default: false },
        {
          id: "seasonalPeriod",
          type: "number",
          label: "Seasonal period (s)",
          default: 4,
          min: 2,
          max: 24,
          dependsOn: "seasonalDiff"
        },
        { id: "useBalancedSample", type: "checkbox", label: "Use balanced sample (common periods)", default: false }
      ]
    },
    {
      group: "Time Series Tests (Univariate & Group)",
      collapsed: false,
      items: [
        { id: "runAdf", type: "checkbox", label: "Augmented Dickey-Fuller (ADF)", default: true },
        { id: "runPp", type: "checkbox", label: "Phillips-Perron (PP)", default: true },
        { id: "runKpss", type: "checkbox", label: "KPSS (H0: Stationary)", default: true },
        { id: "runDfGls", type: "checkbox", label: "ERS DF-GLS (Elliott-Rothenberg-Stock)", default: false },
        { id: "runErsPt", type: "checkbox", label: "ERS Point-Optimal (P_T)", default: false },
        { id: "runNgPerron", type: "checkbox", label: "Ng-Perron (MZa, MZt, MSB, MPT)", default: false },
        { id: "runBreakpoint", type: "checkbox", label: "Breakpoint Unit Root (Zivot-Andrews / AO)", default: false },
        { id: "runVarianceRatio", type: "checkbox", label: "Variance Ratio (Lo-MacKinlay / Chow-Denning)", default: false },
        { id: "runHegy", type: "checkbox", label: "HEGY Seasonal Unit Root (s = 4 / 12)", default: false },
        { id: "runAllLevels", type: "checkbox", label: "All-Levels Summary Matrix (Level, 1st & 2nd Diff)", default: false },
        { id: "runGroupSummary", type: "checkbox", label: "Group Unit Root Summary (EViews Group, >= 2 series)", default: false }
      ]
    },
    {
      group: "Panel Unit Root Tests (Gen-1 & Gen-2)",
      collapsed: false,
      items: [
        { id: "runPanelCsd", type: "checkbox", label: "Cross-Sectional Dependence Pre-Test (CD, LM)", default: true },
        {
          id: "csdBasis",
          type: "select",
          label: "CSD pre-test basis",
          default: "adf-residuals",
          dependsOn: "runPanelCsd",
          choices: [
            { value: "adf-residuals", label: "Individual ADF(p) residuals" },
            { value: "series", label: "Tested series directly" }
          ]
        },
        { id: "runPanelLlc", type: "checkbox", label: "Levin, Lin & Chu (LLC — Common Root)", default: true },
        { id: "runPanelIps", type: "checkbox", label: "Im, Pesaran & Shin (IPS — Individual Root)", default: true },
        { id: "runPanelAdfFisher", type: "checkbox", label: "ADF - Fisher (Maddala-Wu & Choi)", default: true },
        { id: "runPanelPpFisher", type: "checkbox", label: "PP - Fisher (Maddala-Wu & Choi)", default: true },
        { id: "runPanelBreitung", type: "checkbox", label: "Breitung (Common Root)", default: false },
        { id: "breitungRobust", type: "checkbox", label: "Breitung-Das CSD-robust variance", default: false, dependsOn: "runPanelBreitung" },
        { id: "runPanelHadri", type: "checkbox", label: "Hadri LM (H0: Stationary)", default: false },
        { id: "panelDemean", type: "checkbox", label: "Cross-sectional demean (Gen-1 STATA option)", default: false },
        { id: "runPanelCips", type: "checkbox", label: "Pesaran CADF / CIPS (2nd-Gen CSD)", default: false },
        { id: "runPanelPanic", type: "checkbox", label: "Bai & Ng PANIC (2nd-Gen Common Factor CSD)", default: false }
      ]
    },
    {
      group: "Lag Length & Spectral (LRV) Options",
      collapsed: true,
      items: [
        {
          id: "lagSelection",
          type: "select",
          label: "Lag selection criterion",
          default: "sic",
          choices: [
            { value: "sic", label: "Schwarz info criterion (SIC/BIC)" },
            { value: "aic", label: "Akaike info criterion (AIC)" },
            { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
            { value: "maic", label: "Modified AIC (Ng-Perron MAIC)" },
            { value: "msic", label: "Modified SIC (Ng-Perron MSIC)" },
            { value: "mhqic", label: "Modified HQIC (Ng-Perron MHQIC)" },
            { value: "tstat", label: "Sequential t-statistic (10%)" },
            { value: "fixed", label: "User specified (Fixed lag)" }
          ]
        },
        { id: "customMaxLag", type: "checkbox", label: "Override automatic Schwert max lag", default: false },
        { id: "maxLagValue", type: "number", label: "Maximum lag length", default: 4, min: 0, max: 36, dependsOn: "customMaxLag" },
        { id: "fixedLagValue", type: "number", label: "User-specified lag (if Fixed)", default: 0, min: 0, max: 36 },
        {
          id: "lagSampleMode",
          type: "select",
          label: "Lag selection sample",
          default: "eviews",
          choices: [
            { value: "eviews", label: "Available sample (EViews)" },
            { value: "common", label: "Common sample (STATA)" }
          ]
        },
        {
          id: "kernel",
          type: "select",
          label: "Spectral kernel method",
          default: "bartlett",
          choices: [
            { value: "bartlett", label: "Bartlett (Newey-West)" },
            { value: "parzen", label: "Parzen" },
            { value: "qs", label: "Quadratic Spectral (QS)" }
          ]
        },
        {
          id: "bandwidthMethod",
          type: "select",
          label: "Bandwidth selection",
          default: "newey-west",
          choices: [
            { value: "newey-west", label: "Newey-West automatic" },
            { value: "andrews", label: "Andrews automatic" },
            { value: "fixed", label: "User specified" }
          ]
        },
        { id: "fixedBandwidth", type: "number", label: "User-specified bandwidth", default: 2, min: 0, max: 50 },
        { id: "prewhiten", type: "checkbox", label: "AR(1) Prewhitening (Andrews-Monahan)", default: false },
        {
          id: "spectralArMethod",
          type: "select",
          label: "ERS / Ng-Perron spectral LRV",
          default: "ar-gls",
          choices: [
            { value: "ar-gls", label: "AR GLS-detrended (EViews default)" },
            { value: "kernel", label: "Non-parametric Kernel LRV" }
          ]
        }
      ]
    },
    {
      group: "Breakpoint, Variance Ratio & HEGY Settings",
      collapsed: true,
      items: [
        {
          id: "breakType",
          type: "select",
          label: "Breakpoint outlier type",
          default: "io",
          choices: [
            { value: "io", label: "Innovational Outlier (Zivot-Andrews IO)" },
            { value: "ao", label: "Additive Outlier (Perron-Vogelsang AO)" }
          ]
        },
        {
          id: "breakModel",
          type: "select",
          label: "Breakpoint model",
          default: "C",
          choices: [
            { value: "C", label: "Model C: Intercept and Trend break" },
            { value: "A", label: "Model A: Intercept break only" },
            { value: "B", label: "Model B: Trend break only" }
          ]
        },
        {
          id: "breakSelection",
          type: "select",
          label: "Breakpoint selection",
          default: "min-t",
          choices: [
            { value: "min-t", label: "Dickey-Fuller min-t" },
            { value: "max-abs-break-t", label: "Max |Break t-statistic|" },
            { value: "max-f", label: "Max Break F-statistic" }
          ]
        },
        { id: "breakTrim", type: "number", label: "Trimming fraction", default: 0.15, min: 0.05, max: 0.25 },
        {
          id: "vrPeriods",
          type: "select",
          label: "Variance Ratio periods (q)",
          default: "2,4,8,16",
          choices: [
            { value: "2,4,8,16", label: "2, 4, 8, 16 (EViews default)" },
            { value: "2,4,8", label: "2, 4, 8" },
            { value: "2,4,6,8,12", label: "2, 4, 6, 8, 12" },
            { value: "2,5,10,20", label: "2, 5, 10, 20" }
          ]
        },
        { id: "vrUnbiased", type: "checkbox", label: "Unbiased variance estimator (Lo-MacKinlay)", default: true },
        {
          id: "hegyPeriod",
          type: "select",
          label: "HEGY seasonal frequency",
          default: "4",
          choices: [
            { value: "4", label: "Quarterly (s = 4)" },
            { value: "12", label: "Monthly (s = 12)" }
          ]
        },
        {
          id: "hegyDet",
          type: "select",
          label: "HEGY deterministic terms",
          default: "constant+seasonal",
          choices: [
            { value: "constant+seasonal", label: "Constant + Seasonal dummies" },
            { value: "constant+trend+seasonal", label: "Constant + Trend + Seasonal dummies" },
            { value: "constant", label: "Constant only" },
            { value: "constant+trend", label: "Constant + Trend" },
            { value: "none", label: "None" }
          ]
        }
      ]
    },
    {
      group: "Bai & Ng PANIC Settings (EViews Parity)",
      collapsed: true,
      items: [
        {
          id: "panicAdfLagSel",
          type: "select",
          label: "PANIC ADF lag selection",
          default: "aic",
          choices: [
            { value: "aic", label: "Akaike info criterion (AIC)" },
            { value: "sic", label: "Schwarz info criterion (SIC)" },
            { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
            { value: "fixed", label: "Fixed lag" }
          ]
        },
        { id: "panicAdfMaxLag", type: "number", label: "PANIC ADF max / fixed lag", default: 2, min: 0, max: 12 },
        {
          id: "panicFactorMethod",
          type: "select",
          label: "Factor selection method",
          default: "bai-ng",
          choices: [
            { value: "bai-ng", label: "Bai and Ng (2002)" },
            { value: "ahn-horenstein", label: "Ahn and Horenstein (2013)" },
            { value: "fixed", label: "User specified" }
          ]
        },
        {
          id: "panicFactorCriterion",
          type: "select",
          label: "Factor criterion",
          default: "average",
          choices: [
            { value: "average", label: "Average of criteria (EViews default)" },
            { value: "icp1", label: "ICp1" },
            { value: "icp2", label: "ICp2" },
            { value: "icp3", label: "ICp3" },
            { value: "pcp1", label: "PCp1" },
            { value: "pcp2", label: "PCp2" },
            { value: "pcp3", label: "PCp3" },
            { value: "er", label: "Eigenvalue Ratio (ER)" },
            { value: "gr", label: "Growth Ratio (GR)" }
          ]
        },
        {
          id: "panicMaxFactorsMode",
          type: "select",
          label: "Max. factors rule",
          default: "schwert",
          choices: [
            { value: "schwert", label: "Schwert (Automatic)" },
            { value: "fixed", label: "User specified" }
          ]
        },
        { id: "panicMaxFactorsFixed", type: "number", label: "Max / fixed factors", default: 4, min: 1, max: 12 },
        { id: "panicTimeDemean", type: "checkbox", label: "Time-demean", default: false },
        { id: "panicCrossDemean", type: "checkbox", label: "Cross-demean", default: false },
        { id: "panicTimeStandardize", type: "checkbox", label: "Time-standardize", default: false },
        { id: "panicCrossStandardize", type: "checkbox", label: "Cross-standardize", default: false },
        {
          id: "panicMqType",
          type: "select",
          label: "PANIC MQ test type",
          default: "mqc",
          choices: [
            { value: "mqc", label: "MQC (Parametric VAR)" },
            { value: "mqf", label: "MQF (Non-parametric LRV)" }
          ]
        },
        {
          id: "panicMqLagSel",
          type: "select",
          label: "MQC VAR lag selection",
          default: "aic",
          choices: [
            { value: "aic", label: "Akaike info criterion (AIC)" },
            { value: "sic", label: "Schwarz info criterion (SIC)" },
            { value: "hqic", label: "Hannan-Quinn criterion (HQIC)" },
            { value: "fixed", label: "Fixed lag" }
          ]
        },
        { id: "panicMqMaxLag", type: "number", label: "MQC maximum lag", default: 2, min: 0, max: 8 },
        { id: "panicRunMc", type: "checkbox", label: "Simulate Monte Carlo p-values (MQ)", default: false },
        { id: "panicMcReps", type: "number", label: "Monte Carlo replications", default: 500, min: 100, max: 10000, dependsOn: "panicRunMc" },
        { id: "panicMcLen", type: "number", label: "Asymptotic length", default: 250, min: 50, max: 1000, dependsOn: "panicRunMc" },
        { id: "panicMcSeed", type: "number", label: "Random seed", default: 12345, dependsOn: "panicRunMc" }
      ]
    },
    {
      group: "Diagnostics, Detail Tables & Plots",
      collapsed: true,
      items: [
        { id: "showDescriptives", type: "checkbox", label: "Descriptive statistics of tested series", default: false },
        { id: "showAuxEquations", type: "checkbox", label: "Auxiliary test regression equations", default: false },
        { id: "showResidualDiag", type: "checkbox", label: "ADF residual diagnostics (BG-LM, ARCH-LM, JB)", default: false },
        { id: "bgLagOrder", type: "number", label: "Breusch-Godfrey lag order", default: 2, min: 1, max: 12, dependsOn: "showResidualDiag" },
        { id: "archLagOrder", type: "number", label: "ARCH-LM lag order", default: 1, min: 1, max: 12, dependsOn: "showResidualDiag" },
        { id: "showCorrelogram", type: "checkbox", label: "Correlogram table (ACF, PACF, Ljung-Box Q)", default: false },
        { id: "correlogramMaxLag", type: "number", label: "Correlogram max lags", default: 16, min: 4, max: 36, dependsOn: "showCorrelogram" },
        { id: "showIntermediate", type: "checkbox", label: "Intermediate cross-section results (Panel/Group)", default: false },
        { id: "plotSeries", type: "checkbox", label: "Time series trajectory plot (SVG)", default: false },
        { id: "plotCorrelogram", type: "checkbox", label: "ACF & PACF correlogram plot (SVG)", default: false },
        { id: "plotBreakpoint", type: "checkbox", label: "Breakpoint sequential t-stat plot (SVG)", default: false },
        { id: "plotPanelDist", type: "checkbox", label: "Panel cross-section t-stat plot (SVG)", default: false }
      ]
    }
  ],

  /* ==========================================================================
   * CUSTOM PANEL LIFECYCLE HOOKS (SAT v2.5 CHECKBOX-FIRST UI)
   * ======================================================================== */

  getDefaultCustomConfig() {
    return {
      mode: "timeseries", // "timeseries" | "panel"
      tsVars: [],
      tsTimeVar: null,
      panelEntityVar: null,
      panelTimeVar: null,
      panelVars: []
    };
  },

  onVariableRenamed(config, oldName, newName) {
    const c = config.custom;
    if (!c) return;
    c.tsVars = (c.tsVars || []).map((v) => (v === oldName ? newName : v));
    if (c.tsTimeVar === oldName) c.tsTimeVar = newName;
    if (c.panelEntityVar === oldName) c.panelEntityVar = newName;
    if (c.panelTimeVar === oldName) c.panelTimeVar = newName;
    c.panelVars = (c.panelVars || []).map((v) => (v === oldName ? newName : v));
    if (uiState.selectedVars.has(oldName)) {
      uiState.selectedVars.delete(oldName);
      uiState.selectedVars.add(newName);
    }
  },

  onDataMutated(config, variables) {
    const c = config.custom;
    if (!c) return;
    const varMap = new Map((variables || []).map((v) => [v.name, v]));
    const isScale = (name) => varMap.has(name) && varMap.get(name).measure === "scale";

    c.tsVars = (c.tsVars || []).filter(isScale);
    if (c.tsTimeVar && !varMap.has(c.tsTimeVar)) c.tsTimeVar = null;
    if (c.panelEntityVar && !varMap.has(c.panelEntityVar)) c.panelEntityVar = null;
    if (c.panelTimeVar && !varMap.has(c.panelTimeVar)) c.panelTimeVar = null;
    c.panelVars = (c.panelVars || []).filter(isScale);

    for (const s of Array.from(uiState.selectedVars)) {
      if (!varMap.has(s)) uiState.selectedVars.delete(s);
    }
  },

  renderCustomPanel(mountEl, { config, variables, rerender, clearErrors, toast }) {
    if (!config.custom) config.custom = this.getDefaultCustomConfig(variables);
    const c = config.custom;
    const varMap = new Map((variables || []).map((v) => [v.name, v]));

    // Determine assigned variables for active mode
    const assigned = new Set();
    if (c.mode === "panel") {
      if (c.panelEntityVar) assigned.add(c.panelEntityVar);
      if (c.panelTimeVar) assigned.add(c.panelTimeVar);
      (c.panelVars || []).forEach((v) => assigned.add(v));
    } else {
      if (c.tsTimeVar) assigned.add(c.tsTimeVar);
      (c.tsVars || []).forEach((v) => assigned.add(v));
    }

    const availableVars = (variables || []).filter((v) => !assigned.has(v.name));
    for (const s of Array.from(uiState.selectedVars)) {
      if (assigned.has(s) || !varMap.has(s)) uiState.selectedVars.delete(s);
    }

    const selList = Array.from(uiState.selectedVars);
    const selCount = selList.length;
    const selScale = selList.filter((name) => varMap.get(name)?.measure === "scale");

    const renderBadge = (v) => {
      const b = getMeasureBadgeSpec(v);
      return `<span style="display:inline-block;font-size:10px;font-weight:700;padding:1px 5px;border-radius:4px;background:${b.bg};color:${b.color};border:1px solid ${b.border};flex-shrink:0;">${b.text}</span>`;
    };

    const renderChip = (varName, slotKey) => {
      const v = varMap.get(varName) || { name: varName, measure: "scale", uniqueCount: 0 };
      return `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;padding:4px 7px;background:#ffffff;border:1px solid #cbd5e1;border-radius:5px;font-size:12px;">
          <span style="display:flex;align-items:center;gap:6px;min-width:0;overflow:hidden;">
            ${renderBadge(v)}
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#0f172a;font-weight:500;">${escapeHtml(varName)}</span>
          </span>
          <button type="button" data-remove-slot="${slotKey}" data-remove-var="${escapeHtml(varName)}"
            style="border:none;background:transparent;color:#94a3b8;cursor:pointer;font-size:14px;line-height:1;padding:0 2px;" title="Remove">&times;</button>
        </div>`;
    };

    const renderSlotBox = (slotKey, title, hint, items, canAdd, isMultiple) => {
      const content = items.length > 0
        ? `<div style="display:flex;flex-direction:column;gap:4px;">${items.map((n) => renderChip(n, slotKey)).join("")}</div>`
        : `<div style="font-size:11px;color:#94a3b8;font-style:italic;padding:6px 2px;">${escapeHtml(hint)}</div>`;
      return `
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;padding:8px;margin-bottom:8px;">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;">
            <span style="font-size:11.5px;font-weight:700;color:#1e293b;">${escapeHtml(title)}</span>
            <button type="button" data-add-slot="${slotKey}" ${canAdd ? "" : "disabled"}
              style="font-size:11px;font-weight:600;padding:2px 8px;border-radius:4px;border:1px solid ${canAdd ? "#2563eb" : "#cbd5e1"};background:${canAdd ? "#eff6ff" : "#f1f5f9"};color:${canAdd ? "#1d4ed8" : "#94a3b8"};cursor:${canAdd ? "pointer" : "not-allowed"};">
              + Add${isMultiple && selScale.length > 1 ? ` (${selScale.length})` : ""}
            </button>
          </div>
          ${content}
        </div>`;
    };

    const modeBtnStyle = (active) =>
      `flex:1;padding:6px 8px;font-size:11.5px;font-weight:700;border-radius:5px;cursor:pointer;border:1px solid ${active ? "#1d4ed8" : "#cbd5e1"};background:${active ? "#1d4ed8" : "#ffffff"};color:${active ? "#ffffff" : "#334155"};`;

    const availRowsHtml = availableVars.length > 0
      ? availableVars.map((v) => {
          const checked = uiState.selectedVars.has(v.name);
          return `
            <label style="display:flex;align-items:center;gap:6px;padding:4px 6px;border-bottom:1px solid #f1f5f9;cursor:pointer;background:${checked ? "#eff6ff" : "transparent"};font-size:12px;">
              <input type="checkbox" data-avail-chk="${escapeHtml(v.name)}" ${checked ? "checked" : ""} style="margin:0;cursor:pointer;accent-color:#1d4ed8;flex-shrink:0;">
              ${renderBadge(v)}
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#0f172a;">${escapeHtml(v.name)}</span>
            </label>`;
        }).join("")
      : `<div style="padding:10px;font-size:11.5px;color:#94a3b8;text-align:center;">All variables assigned</div>`;

    const slotsHtml = c.mode === "panel"
      ? [
          renderSlotBox(
            "panelEntityVar",
            "Entity / Cross-Section ID (Required)",
            "Check 1 variable (Nominal/Ordinal/Scale) and click + Add",
            c.panelEntityVar ? [c.panelEntityVar] : [],
            selCount === 1 && !c.panelEntityVar,
            false
          ),
          renderSlotBox(
            "panelTimeVar",
            "Time / Period ID (Required)",
            "Check 1 time index variable and click + Add",
            c.panelTimeVar ? [c.panelTimeVar] : [],
            selCount === 1 && !c.panelTimeVar,
            false
          ),
          renderSlotBox(
            "panelVars",
            "Panel Series to Test (Scale, Required)",
            "Check 1 or more Scale variables and click + Add",
            c.panelVars || [],
            selScale.length > 0,
            true
          )
        ].join("")
      : [
          renderSlotBox(
            "tsVars",
            "Series to Test (Scale, Required)",
            "Check 1 or more Scale variables and click + Add",
            c.tsVars || [],
            selScale.length > 0,
            true
          ),
          renderSlotBox(
            "tsTimeVar",
            "Time / Period Index (Optional)",
            "Leave empty to preserve row order, or add 1 time column",
            c.tsTimeVar ? [c.tsTimeVar] : [],
            selCount === 1 && !c.tsTimeVar,
            false
          )
        ].join("");

    mountEl.innerHTML = `
      <div style="margin-bottom:10px;">
        <div style="font-size:11px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:5px;">Data Structure Mode</div>
        <div style="display:flex;gap:6px;">
          <button type="button" data-mode-switch="timeseries" style="${modeBtnStyle(c.mode !== "panel")}">Time Series</button>
          <button type="button" data-mode-switch="panel" style="${modeBtnStyle(c.mode === "panel")}">Panel Data</button>
        </div>
      </div>

      <div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;margin-bottom:10px;overflow:hidden;">
        <div style="display:flex;align-items:center;justify-content:space-between;padding:6px 8px;background:#f8fafc;border-bottom:1px solid #e2e8f0;">
          <span style="font-size:11.5px;font-weight:700;color:#1e293b;">Available Variables</span>
          <span style="display:flex;align-items:center;gap:6px;">
            <span style="font-size:11px;color:#2563eb;font-weight:600;">${selCount} selected</span>
            <button type="button" data-clear-sel="1" ${selCount === 0 ? "disabled" : ""}
              style="font-size:10.5px;padding:1px 6px;border-radius:4px;border:1px solid #cbd5e1;background:#ffffff;color:${selCount === 0 ? "#94a3b8" : "#475569"};cursor:${selCount === 0 ? "default" : "pointer"};">Clear</button>
          </span>
        </div>
        <div data-avail-list="1" style="max-height:165px;overflow-y:auto;">${availRowsHtml}</div>
      </div>

      ${slotsHtml}
    `;

    const availListEl = mountEl.querySelector("[data-avail-list]");
    if (availListEl) {
      availListEl.scrollTop = uiState.availScrollTop;
      availListEl.addEventListener("scroll", () => {
        uiState.availScrollTop = availListEl.scrollTop;
      });
    }

    mountEl.querySelectorAll("[data-mode-switch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.getAttribute("data-mode-switch");
        if (c.mode !== nextMode) {
          c.mode = nextMode;
          uiState.selectedVars.clear();
          clearErrors?.();
          rerender();
        }
      });
    });

    mountEl.querySelectorAll("[data-avail-chk]").forEach((chk) => {
      chk.addEventListener("change", () => {
        const vName = chk.getAttribute("data-avail-chk");
        if (chk.checked) uiState.selectedVars.add(vName);
        else uiState.selectedVars.delete(vName);
        rerender();
      });
    });

    const clrBtn = mountEl.querySelector("[data-clear-sel]");
    if (clrBtn) {
      clrBtn.addEventListener("click", () => {
        uiState.selectedVars.clear();
        rerender();
      });
    }

    mountEl.querySelectorAll("[data-add-slot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const slotKey = btn.getAttribute("data-add-slot");
        const checked = Array.from(uiState.selectedVars);
        if (checked.length === 0) return;

        if (slotKey === "tsVars" || slotKey === "panelVars") {
          const onlyScale = checked.filter((n) => varMap.get(n)?.measure === "scale");
          if (onlyScale.length === 0) {
            toast?.("Only Scale (numeric) variables can be added to Series to Test.", "warning");
            return;
          }
          const target = slotKey === "tsVars" ? (c.tsVars = c.tsVars || []) : (c.panelVars = c.panelVars || []);
          onlyScale.forEach((n) => {
            if (!target.includes(n)) target.push(n);
            uiState.selectedVars.delete(n);
          });
        } else {
          const chosen = checked[0];
          c[slotKey] = chosen;
          uiState.selectedVars.delete(chosen);
        }
        clearErrors?.();
        rerender();
      });
    });

    mountEl.querySelectorAll("[data-remove-slot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const slotKey = btn.getAttribute("data-remove-slot");
        const vName = btn.getAttribute("data-remove-var");
        if (slotKey === "tsVars" || slotKey === "panelVars") {
          c[slotKey] = (c[slotKey] || []).filter((n) => n !== vName);
        } else if (c[slotKey] === vName) {
          c[slotKey] = null;
        }
        clearErrors?.();
        rerender();
      });
    });
  },

  /* ==========================================================================
   * VALIDATION
   * ======================================================================== */

  validate(dataContext, config) {
    const errors = [];
    const warnings = [];
    const c = config.custom || {};
    const opt = config.options || {};
    const mode = c.mode === "panel" ? "panel" : "timeseries";

    if (mode === "timeseries") {
      const vars = c.tsVars || [];
      if (vars.length === 0) {
        errors.push("Select at least one Scale variable in 'Series to Test'.");
      }
      const anyTsTest =
        opt.runAdf || opt.runPp || opt.runKpss || opt.runDfGls ||
        opt.runErsPt || opt.runNgPerron || opt.runBreakpoint ||
        opt.runVarianceRatio || opt.runHegy || opt.runAllLevels || opt.runGroupSummary;
      if (!anyTsTest) {
        errors.push("Enable at least one Time Series stationarity or unit root test.");
      }
      if (opt.runGroupSummary && vars.length < 2) {
        warnings.push("Group Unit Root Summary requires at least 2 series; it will be skipped for a single variable.");
      }
    } else {
      if (!c.panelEntityVar) errors.push("Assign an 'Entity / Cross-Section ID' variable for Panel mode.");
      if (!c.panelTimeVar) errors.push("Assign a 'Time / Period ID' variable for Panel mode.");
      if (c.panelEntityVar && c.panelTimeVar && c.panelEntityVar === c.panelTimeVar) {
        errors.push("Entity ID and Time ID must be distinct variables.");
      }
      const pVars = c.panelVars || [];
      if (pVars.length === 0) errors.push("Select at least one Scale variable in 'Panel Series to Test'.");

      const anyPanelTest =
        opt.runPanelCsd || opt.runPanelLlc || opt.runPanelIps ||
        opt.runPanelAdfFisher || opt.runPanelPpFisher || opt.runPanelBreitung ||
        opt.runPanelHadri || opt.runPanelCips || opt.runPanelPanic;
      if (!anyPanelTest) {
        errors.push("Enable at least one Panel Unit Root or CSD test.");
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  },

  /* ==========================================================================
   * EXECUTION (100% WORKER-SAFE VANILLA JS)
   * ======================================================================== */

  async run(dataContext, config, runtime) {
    const c = config.custom || {};
    const opt = config.options || {};
    const mode = c.mode === "panel" ? "panel" : "timeseries";
    const diffOrder = diffOrderFromOption(opt.testIn);
    const det = opt.deterministic || "constant";
    const lagSel = opt.lagSelection || "sic";
    const maxLag = opt.customMaxLag ? Number(opt.maxLagValue) : null;
    const fixedLag = Number(opt.fixedLagValue) || 0;
    const lagSampleMode = opt.lagSampleMode || "eviews";
    const kernel = opt.kernel || "bartlett";
    const bwMethod = opt.bandwidthMethod || "newey-west";
    const fixedBw = Number(opt.fixedBandwidth) || 2;
    const prewhiten = Boolean(opt.prewhiten);
    const spectralArMethod = opt.spectralArMethod || "ar-gls";

    const blocks = [];
    let totalUsed = 0;
    let totalExcluded = 0;

    /* ------------------------------------------------------------------------
     * MODE 1: TIME SERIES (UNIVARIATE & GROUP UNIT ROOT)
     * ---------------------------------------------------------------------- */
    if (mode === "timeseries") {
      const varNames = c.tsVars || [];
      runtime?.reportProgress?.("Extracting and transforming time series...");

      const commonPack = opt.useBalancedSample
        ? prepareCommonSampleSeries(dataContext, varNames, {
            timeVar: c.tsTimeVar || null,
            logTransform: Boolean(opt.logTransform),
            seasonalDiff: Boolean(opt.seasonalDiff),
            seasonalPeriod: Number(opt.seasonalPeriod) || 4,
            diffOrder
          })
        : null;

      const seriesList = varNames.map((vName) =>
        commonPack
          ? commonPack.seriesMap[vName]
          : extractTimeSeries(dataContext, vName, {
              timeVar: c.tsTimeVar || null,
              logTransform: Boolean(opt.logTransform),
              seasonalDiff: Boolean(opt.seasonalDiff),
              seasonalPeriod: Number(opt.seasonalPeriod) || 4,
              diffOrder
            })
      );

      totalUsed = seriesList.length > 0 ? Math.max(...seriesList.map((s) => s.nUsed)) : 0;
      totalExcluded = seriesList.length > 0 ? Math.max(...seriesList.map((s) => s.nExcluded)) : 0;

      // Notices for internal gaps or non-positive values under log transform
      for (const s of seriesList) {
        if (s.hasInternalGaps) {
          blocks.push({
            id: `ntc_gap_${safeId(s.name)}`,
            type: "notice",
            level: "warning",
            message: `${s.name}: ${s.internalMissing} internal missing observation(s) removed prior to differencing and lag construction.`
          });
        }
        if (opt.logTransform && s.nonPositiveForLog > 0) {
          blocks.push({
            id: `ntc_log_${safeId(s.name)}`,
            type: "notice",
            level: "warning",
            message: `${s.name}: ${s.nonPositiveForLog} non-positive value(s) excluded under natural log transformation.`
          });
        }
      }

      // Optional Descriptive Statistics Table
      if (opt.showDescriptives) {
        const descRows = seriesList.map((s) => {
          const d = computeSeriesDescriptives(s.values);
          return {
            series: s.name,
            n: d.n,
            mean: numOrNull(d.mean),
            sd: numOrNull(d.sd),
            min: numOrNull(d.min),
            max: numOrNull(d.max),
            skew: numOrNull(d.skewness),
            kurt: numOrNull(d.kurtosis),
            jb: numOrNull(d.jbStat),
            jbP: numOrNull(d.jbPValue)
          };
        });
        blocks.push({
          id: "tbl_ts_descriptives",
          type: "table",
          title: `Descriptive Statistics (${diffLabelFromOption(opt.testIn)})`,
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
          rows: descRows,
          footnotes: ["Note. Raw kurtosis reported (Normal = 3.000; EViews convention)."]
        });
      }

      // 1. Core Summary Table: ADF, PP, KPSS, DF-GLS, ERS Point-Optimal
      const summaryRows = [];
      const auxBlocks = [];
      const diagBlocks = [];
      const detailBlocks = [];
      const plotBlocks = [];

      for (let idx = 0; idx < seriesList.length; idx++) {
        const s = seriesList[idx];
        const sid = safeId(s.name);
        runtime?.reportProgress?.(`Running unit root tests for ${s.name} (${idx + 1}/${seriesList.length})...`);

        let adfRes = null;
        let ppRes = null;
        let kpssRes = null;
        let dfGlsRes = null;
        let ersPtRes = null;
        let bpRes = null;

        if (opt.runAdf) {
          adfRes = runAdfTest(s.values, {
            deterministic: det,
            lagSelection: lagSel,
            maxLag,
            fixedLag,
            lagSampleMode,
            includeDiagnostics: Boolean(opt.showResidualDiag),
            bgOrder: Number(opt.bgLagOrder) || 2,
            archOrder: Number(opt.archLagOrder) || 1
          });
          if (adfRes.ok) {
            summaryRows.push({
              series: s.name,
              test: "ADF (t-stat)",
              nullHyp: "Unit root",
              stat: numOrNull(adfRes.stat),
              cv1: numOrNull(adfRes.cv1),
              cv5: numOrNull(adfRes.cv5),
              cv10: numOrNull(adfRes.cv10),
              p: numOrNull(adfRes.pValue),
              spec: `Lag ${adfRes.selectedLag}/${adfRes.maxLag} (${lagSel.toUpperCase()})`,
              nEff: adfRes.nEff
            });
            if (opt.showAuxEquations) {
              const tBlk = buildAuxEquationTable(`tbl_aux_adf_${sid}`, `ADF Auxiliary Test Equation — ${s.name}`, adfRes.auxReg);
              if (tBlk) auxBlocks.push(tBlk);
            }
            if (opt.showResidualDiag && adfRes.diagnostics) {
              const dBlk = buildResidualDiagTable(`tbl_diag_adf_${sid}`, `ADF Residual Diagnostics — ${s.name}`, adfRes.diagnostics);
              if (dBlk) diagBlocks.push(dBlk);
            }
          } else {
            blocks.push({ id: `err_adf_${sid}`, type: "notice", level: "warning", message: `ADF (${s.name}): ${adfRes.error}` });
          }
        }

        if (opt.runPp) {
          ppRes = runPpTest(s.values, {
            deterministic: det,
            kernel,
            bandwidthMethod: bwMethod,
            fixedBandwidth: fixedBw,
            prewhiten
          });
          if (ppRes.ok) {
            summaryRows.push(
              {
                series: s.name,
                test: "Phillips-Perron Z(t)",
                nullHyp: "Unit root",
                stat: numOrNull(ppRes.zT),
                cv1: numOrNull(ppRes.cv1),
                cv5: numOrNull(ppRes.cv5),
                cv10: numOrNull(ppRes.cv10),
                p: numOrNull(ppRes.pValue),
                spec: `BW ${ppRes.lrv.bandwidth.toFixed(1)} (${kernel})`,
                nEff: ppRes.nEff
              },
              {
                series: s.name,
                test: "Phillips-Perron Z(ρ)",
                nullHyp: "Unit root",
                stat: numOrNull(ppRes.zRho),
                cv1: null,
                cv5: null,
                cv10: null,
                p: numOrNull(ppRes.zRhoPValue),
                spec: `BW ${ppRes.lrv.bandwidth.toFixed(1)} (${kernel})`,
                nEff: ppRes.nEff
              }
            );
            if (opt.showAuxEquations) {
              const tBlk = buildAuxEquationTable(`tbl_aux_pp_${sid}`, `Phillips-Perron Auxiliary Regression — ${s.name}`, ppRes.auxReg);
              if (tBlk) auxBlocks.push(tBlk);
            }
          } else {
            blocks.push({ id: `err_pp_${sid}`, type: "notice", level: "warning", message: `PP (${s.name}): ${ppRes.error}` });
          }
        }

        if (opt.runKpss) {
          kpssRes = runKpssTest(s.values, {
            deterministic: det,
            kernel,
            bandwidthMethod: bwMethod,
            fixedBandwidth: fixedBw,
            prewhiten
          });
          if (kpssRes.ok) {
            summaryRows.push({
              series: s.name,
              test: `KPSS LM (${kpssRes.deterministic === "trend" ? "Trend" : "Level"})`,
              nullHyp: "Stationary",
              stat: numOrNull(kpssRes.stat),
              cv1: numOrNull(kpssRes.cv1),
              cv5: numOrNull(kpssRes.cv5),
              cv10: numOrNull(kpssRes.cv10),
              p: numOrNull(kpssRes.pValue),
              spec: `BW ${kpssRes.lrv.bandwidth.toFixed(1)} (${kernel})`,
              nEff: kpssRes.nEff
            });
          } else {
            blocks.push({ id: `err_kpss_${sid}`, type: "notice", level: "warning", message: `KPSS (${s.name}): ${kpssRes.error}` });
          }
        }

        if (opt.runDfGls) {
          dfGlsRes = runDfGlsTest(s.values, {
            deterministic: det,
            lagSelection: lagSel,
            maxLag,
            fixedLag,
            lagSampleMode
          });
          if (dfGlsRes.ok) {
            summaryRows.push({
              series: s.name,
              test: "ERS DF-GLS (t-stat)",
              nullHyp: "Unit root",
              stat: numOrNull(dfGlsRes.stat),
              cv1: numOrNull(dfGlsRes.cv1),
              cv5: numOrNull(dfGlsRes.cv5),
              cv10: numOrNull(dfGlsRes.cv10),
              p: numOrNull(dfGlsRes.pValue),
              spec: `Lag ${dfGlsRes.selectedLag}/${dfGlsRes.maxLag} (c=${dfGlsRes.cBar})`,
              nEff: dfGlsRes.nEff
            });
            if (opt.showAuxEquations) {
              const tBlk = buildAuxEquationTable(`tbl_aux_dfgls_${sid}`, `ERS DF-GLS Auxiliary Equation — ${s.name}`, dfGlsRes.auxReg);
              if (tBlk) auxBlocks.push(tBlk);
            }
          } else {
            blocks.push({ id: `err_dfgls_${sid}`, type: "notice", level: "warning", message: `DF-GLS (${s.name}): ${dfGlsRes.error}` });
          }
        }

        if (opt.runErsPt) {
          ersPtRes = runErsPointOptimalTest(s.values, {
            deterministic: det,
            spectralMethod: spectralArMethod,
            lagSelection: lagSel,
            maxLag,
            fixedLag,
            kernel,
            bandwidthMethod: bwMethod,
            fixedBandwidth: fixedBw,
            prewhiten
          });
          if (ersPtRes.ok) {
            summaryRows.push({
              series: s.name,
              test: "ERS Point-Optimal (P_T)",
              nullHyp: "Unit root",
              stat: numOrNull(ersPtRes.stat),
              cv1: numOrNull(ersPtRes.cv1),
              cv5: numOrNull(ersPtRes.cv5),
              cv10: numOrNull(ersPtRes.cv10),
              p: null,
              spec: spectralArMethod === "kernel" ? `Kernel BW ${ersPtRes.bandwidth.toFixed(1)}` : `AR-GLS lag ${ersPtRes.selectedLag}`,
              nEff: ersPtRes.nEff
            });
          } else {
            blocks.push({ id: `err_erspt_${sid}`, type: "notice", level: "warning", message: `ERS P_T (${s.name}): ${ersPtRes.error}` });
          }
        }

        // Ng-Perron dedicated table (4 statistics simultaneously)
        if (opt.runNgPerron) {
          const npRes = runNgPerronTest(s.values, {
            deterministic: det,
            spectralMethod: spectralArMethod,
            lagSelection: lagSel,
            maxLag,
            fixedLag,
            kernel,
            bandwidthMethod: bwMethod,
            fixedBandwidth: fixedBw,
            prewhiten
          });
          if (npRes.ok) {
            detailBlocks.push({
              id: `tbl_ngperron_${sid}`,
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
                { metric: "MZa (Modified Phillips-Perron α)", val: numOrNull(npRes.mza), ...npRes.cvs.mza },
                { metric: "MZt (Modified Phillips-Perron t)", val: numOrNull(npRes.mzt), ...npRes.cvs.mzt },
                { metric: "MSB (Modified Sargan-Bhargava)", val: numOrNull(npRes.msb), ...npRes.cvs.msb },
                { metric: "MPT (Modified Point-Optimal)", val: numOrNull(npRes.mpt), ...npRes.cvs.mpt }
              ],
              footnotes: [
                `Note. H0: Series has a unit root. Deterministic: ${detLabelFromOption(npRes.deterministic)}; T = ${npRes.nEff}; ` +
                `Spectral LRV: ${npRes.spectralMethod === "kernel" ? `${kernel} (BW = ${npRes.bandwidth.toFixed(1)})` : `AR GLS-detrended (lag = ${npRes.selectedLag})`}. ` +
                "Critical values from Ng & Perron (2001, Table 1). Reject H0 when statistic is smaller (more negative for MZa/MZt, smaller positive for MSB/MPT) than CV."
              ]
            });
          } else {
            blocks.push({ id: `err_np_${sid}`, type: "notice", level: "warning", message: `Ng-Perron (${s.name}): ${npRes.error}` });
          }
        }

        // Breakpoint Unit Root Test (Zivot-Andrews IO & Perron-Vogelsang AO)
        if (opt.runBreakpoint) {
          bpRes = runBreakpointUnitRootTest(s.values, {
            labels: s.labels,
            breakType: opt.breakType || "io",
            breakModel: opt.breakModel || "C",
            breakSelection: opt.breakSelection || "min-t",
            lagSelection: ["sic", "aic", "tstat", "fixed"].includes(lagSel) ? lagSel : "sic",
            maxLag,
            fixedLag,
            trim: Number(opt.breakTrim) || 0.15
          });
          if (bpRes.ok) {
            detailBlocks.push({
              id: `tbl_bp_${sid}`,
              type: "table",
              title: `Breakpoint Unit Root Test (${bpRes.test}, Model ${bpRes.breakModel}) — ${s.name}`,
              columns: [
                { key: "series", label: "Series", align: "left", format: "text" },
                { key: "stat", label: "t-Statistic", align: "right", format: "number", decimals: 4 },
                { key: "cv1", label: "1% CV", align: "right", format: "number", decimals: 3 },
                { key: "cv5", label: "5% CV", align: "right", format: "number", decimals: 3 },
                { key: "cv10", label: "10% CV", align: "right", format: "number", decimals: 3 },
                { key: "brk", label: "Break Point", align: "right", format: "text" },
                { key: "lag", label: "Lag", align: "right", format: "integer" }
              ],
              rows: [{
                series: s.name,
                stat: numOrNull(bpRes.stat),
                cv1: numOrNull(bpRes.cv1),
                cv5: numOrNull(bpRes.cv5),
                cv10: numOrNull(bpRes.cv10),
                brk: `${bpRes.breakLabel} (obs ${bpRes.breakObsNumber})`,
                lag: bpRes.selectedLag
              }],
              footnotes: [
                `Note. H0: Unit root with structural break. Selection: ${bpRes.breakSelection}; trimming = ${(bpRes.trim * 100).toFixed(0)}%; ` +
                `break fraction λ = ${bpRes.breakFraction.toFixed(3)}; effective n = ${bpRes.nEff}.`
              ]
            });
            if (opt.showAuxEquations) {
              const tBlk = buildAuxEquationTable(`tbl_aux_bp_${sid}`, `Breakpoint Auxiliary Equation — ${s.name}`, bpRes.auxReg);
              if (tBlk) auxBlocks.push(tBlk);
            }
            if (opt.plotBreakpoint) {
              const svg = buildBreakpointPathSvg(bpRes, { title: `Breakpoint Sequential t-Statistic — ${s.name}` });
              if (svg) {
                plotBlocks.push({
                  id: `plt_bp_${sid}`,
                  type: "chart",
                  title: `Breakpoint Sequential t-Statistic — ${s.name}`,
                  renderType: "svg",
                  svg,
                  footnotes: [`Note. Endogenous structural break identified at ${bpRes.breakLabel} (t = ${bpRes.stat.toFixed(3)}).`]
                });
              }
            }
          } else {
            blocks.push({ id: `err_bp_${sid}`, type: "notice", level: "warning", message: `Breakpoint (${s.name}): ${bpRes.error}` });
          }
        }

        // Variance Ratio (Lo-MacKinlay & Chow-Denning)
        if (opt.runVarianceRatio) {
          const vrRes = runVarianceRatioTest(s.values, {
            periods: parseVrPeriods(opt.vrPeriods),
            unbiased: opt.vrUnbiased !== false
          });
          if (vrRes.ok) {
            const vrRows = [
              {
                period: `Joint Max |z| (q = ${vrRes.joint.maxPeriodHom} / ${vrRes.joint.maxPeriodHet})`,
                vr: null,
                zHom: numOrNull(vrRes.joint.maxAbsZ),
                pHom: numOrNull(vrRes.joint.pHom),
                zHet: numOrNull(vrRes.joint.maxAbsZStar),
                pHet: numOrNull(vrRes.joint.pHet)
              },
              ...vrRes.individual.map((r) => ({
                period: `Period ${r.period}`,
                vr: numOrNull(r.vr),
                zHom: numOrNull(r.zHom),
                pHom: numOrNull(r.pHom),
                zHet: numOrNull(r.zHet),
                pHet: numOrNull(r.pHet)
              }))
            ];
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
              rows: vrRows,
              footnotes: [
                `Note. H0: Series is a random walk (martingale). Increments n = ${vrRes.nIncrements}; ` +
                `${vrRes.unbiased ? "Unbiased" : "MLE"} variance estimator. Joint Max |z| p-values computed via Chow-Denning (1993) Sidak Studentized Maximum Modulus bound.`
              ]
            });
          } else {
            blocks.push({ id: `err_vr_${sid}`, type: "notice", level: "warning", message: `Variance Ratio (${s.name}): ${vrRes.error}` });
          }
        }

        // HEGY Seasonal Unit Root Test
        if (opt.runHegy) {
          const hegyRes = runHegySeasonalTest(s.values, {
            period: Number(opt.hegyPeriod) === 12 ? 12 : 4,
            deterministic: opt.hegyDet || "constant+seasonal",
            lagSelection: ["sic", "aic", "fixed"].includes(lagSel) ? lagSel : "sic",
            maxLag,
            fixedLag
          });
          if (hegyRes.ok) {
            detailBlocks.push({
              id: `tbl_hegy_${sid}`,
              type: "table",
              title: `HEGY Seasonal Unit Root Test (s = ${hegyRes.period}) — ${s.name}`,
              columns: [
                { key: "name", label: "Frequency Test", align: "left", format: "text" },
                { key: "stat", label: "Statistic", align: "right", format: "number", decimals: 4 },
                { key: "cv1", label: "1% CV", align: "right", format: "number", decimals: 3 },
                { key: "cv5", label: "5% CV", align: "right", format: "number", decimals: 3 },
                { key: "cv10", label: "10% CV", align: "right", format: "number", decimals: 3 }
              ],
              rows: hegyRes.statistics.map((st) => ({
                name: st.name,
                stat: numOrNull(st.stat),
                cv1: numOrNull(st.cv1),
                cv5: numOrNull(st.cv5),
                cv10: numOrNull(st.cv10)
              })),
              footnotes: [
                `Note. H0: Unit root at the specified frequency. Deterministic: ${hegyRes.deterministic}; augmented lag = ${hegyRes.selectedLag}; effective n = ${hegyRes.nEff}.`
              ]
            });
          } else {
            blocks.push({ id: `err_hegy_${sid}`, type: "notice", level: "warning", message: `HEGY (${s.name}): ${hegyRes.error}` });
          }
        }

        // Correlogram Table & Plot
        if (opt.showCorrelogram || opt.plotCorrelogram) {
          const corr = computeCorrelogram(s.values, Number(opt.correlogramMaxLag) || 16);
          if (corr.rows.length > 0) {
            if (opt.showCorrelogram) {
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
                rows: corr.rows.map((r) => ({
                  lag: r.lag,
                  acf: numOrNull(r.acf),
                  pacf: numOrNull(r.pacf),
                  qStat: numOrNull(r.qStat),
                  qP: numOrNull(r.qPValue)
                })),
                footnotes: [
                  `Note. T = ${corr.n}; approximate 95% white-noise confidence band = ±${corr.ciBound95.toFixed(4)} (±1.96/√T).`
                ]
              });
            }
            if (opt.plotCorrelogram) {
              const svg = buildCorrelogramSvg(corr, { title: `Correlogram — ${s.name} (${diffLabelFromOption(opt.testIn)})` });
              if (svg) {
                plotBlocks.push({
                  id: `plt_corr_${sid}`,
                  type: "chart",
                  title: `ACF & PACF Correlogram — ${s.name}`,
                  renderType: "svg",
                  svg,
                  footnotes: [`Note. Bartlett white-noise 95% bands at ±${corr.ciBound95.toFixed(3)}.`]
                });
              }
            }
          }
        }

        // Time Series Trajectory SVG Plot
        if (opt.plotSeries) {
          const svg = buildTimeSeriesLineSvg(s.values, {
            labels: s.labels,
            title: `${s.name} (${diffLabelFromOption(opt.testIn)})`,
            yLabel: opt.logTransform ? `ln(${s.name})` : s.name,
            breakIndex: bpRes?.ok ? bpRes.breakIndex : null,
            breakLabel: bpRes?.ok ? bpRes.breakLabel : null
          });
          if (svg) {
            plotBlocks.push({
              id: `plt_line_${sid}`,
              type: "chart",
              title: `Time Series Plot — ${s.name}`,
              renderType: "svg",
              svg,
              footnotes: [`Note. T = ${s.nUsed} observations (${diffLabelFromOption(opt.testIn)}).`]
            });
          }
        }
      }

      // Push primary Univariate Summary Table right at the top
      if (summaryRows.length > 0) {
        blocks.unshift({
          id: "tbl_univ_summary",
          type: "table",
          title: `Univariate Unit Root & Stationarity Tests (${diffLabelFromOption(opt.testIn)})`,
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
            `Note. Deterministic specification: ${detLabelFromOption(det)}. ADF & PP critical values and one-sided p-values from MacKinnon (1996, 2010). ` +
            "KPSS tests H0: stationarity (Kwiatkowski et al., 1992 critical values; asymptotic interpolated p-value)."
          ]
        });
      }

      // Optional All-Levels Integration Summary Matrix (Level, 1st Diff, 2nd Diff)
      if (opt.runAllLevels) {
        runtime?.reportProgress?.("Computing All-Levels Integration Matrix (Level, 1st & 2nd Diff)...");
        const matrixRows = [];
        for (const s of seriesList) {
          const mat = runUnivariateIntegrationMatrix(s.levelValues, {
            tests: {
              adf: Boolean(opt.runAdf || (!opt.runPp && !opt.runKpss)),
              pp: Boolean(opt.runPp),
              kpss: Boolean(opt.runKpss),
              dfgls: Boolean(opt.runDfGls)
            },
            deterministic: det,
            lagSelection: lagSel,
            maxLag,
            fixedLag,
            kernel,
            bandwidthMethod: bwMethod,
            fixedBandwidth: fixedBw,
            prewhiten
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
        if (opt.runPp) cols.push({ key: "pp", label: "PP Z(t) (p)", align: "right", format: "text" });
        if (opt.runKpss) cols.push({ key: "kpss", label: "KPSS LM (p)", align: "right", format: "text" });
        if (opt.runDfGls) cols.push({ key: "dfgls", label: "DF-GLS [5% CV]", align: "right", format: "text" });

        blocks.push({
          id: "tbl_all_levels_matrix",
          type: "table",
          title: "Integration Order Matrix — Level, 1st Difference & 2nd Difference",
          columns: cols,
          rows: matrixRows,
          footnotes: [
            `Note. Deterministic: ${detLabelFromOption(det)}; Lag selection: ${lagSel.toUpperCase()}; LRV kernel: ${kernel} (${bwMethod}). Values in parentheses are p-values.`
          ]
        });
      }

      // Optional EViews Group Unit Root Summary (Wide Format >= 2 variables)
      if (opt.runGroupSummary && varNames.length >= 2) {
        runtime?.reportProgress?.("Running EViews Group Unit Root Summary...");
        const grpPanel = prepareGroupPanelSeries(dataContext, varNames, {
          timeVar: c.tsTimeVar || null,
          useBalancedSample: Boolean(opt.useBalancedSample),
          logTransform: Boolean(opt.logTransform),
          seasonalDiff: Boolean(opt.seasonalDiff),
          seasonalPeriod: Number(opt.seasonalPeriod) || 4,
          diffOrder
        });
        const grpBlocks = buildPanelSummaryBlocks(grpPanel, `Group (${varNames.join(", ")})`, opt, "grp", true);
        blocks.push(...grpBlocks);
      }

      blocks.push(...detailBlocks, ...auxBlocks, ...diagBlocks, ...plotBlocks);

      return {
        title: "Stationarity & Unit Root Tests (Time Series)",
        subtitle: `${diffLabelFromOption(opt.testIn)} | ${detLabelFromOption(det)} | ${varNames.length} series`,
        meta: { nUsed: totalUsed, nExcluded: totalExcluded },
        blocks
      };
    }

    /* ------------------------------------------------------------------------
     * MODE 2: PANEL DATA (1ST-GEN & 2ND-GEN CROSS-SECTIONALLY DEPENDENT)
     * ---------------------------------------------------------------------- */
    const panelVars = c.panelVars || [];
    for (let idx = 0; idx < panelVars.length; idx++) {
      const vName = panelVars[idx];
      const sid = safeId(vName);
      runtime?.reportProgress?.(`Running Panel Unit Root tests for ${vName} (${idx + 1}/${panelVars.length})...`);

      const panel = preparePanelSeries(dataContext, c.panelEntityVar, c.panelTimeVar, vName, {
        useBalancedSample: Boolean(opt.useBalancedSample),
        logTransform: Boolean(opt.logTransform),
        seasonalDiff: Boolean(opt.seasonalDiff),
        seasonalPeriod: Number(opt.seasonalPeriod) || 4,
        diffOrder
      });

      totalUsed = Math.max(totalUsed, panel.totalObs);
      totalExcluded = Math.max(totalExcluded, panel.excludedRows);

      if (panel.N < 2) {
        blocks.push({
          id: `err_panel_${sid}`,
          type: "notice",
          level: "error",
          message: `${vName}: Fewer than 2 valid cross-sectional units with >= 4 observations available.`
        });
        continue;
      }

      if (opt.showDescriptives) {
        const allVals = panel.units.flatMap((u) => u.values);
        const d = computeSeriesDescriptives(allVals);
        blocks.push({
          id: `tbl_pdesc_${sid}`,
          type: "table",
          title: `Panel Series Summary — ${vName} (${diffLabelFromOption(opt.testIn)})`,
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

      const pBlocks = buildPanelSummaryBlocks(panel, vName, opt, `pnl_${sid}`, false);
      blocks.push(...pBlocks);
    }

    return {
      title: "Panel Unit Root & Stationarity Tests",
      subtitle: `${diffLabelFromOption(opt.testIn)} | ${detLabelFromOption(det)} | Entity: ${c.panelEntityVar}, Time: ${c.panelTimeVar}`,
      meta: { nUsed: totalUsed, nExcluded: totalExcluded },
      blocks
    };
  }
};
