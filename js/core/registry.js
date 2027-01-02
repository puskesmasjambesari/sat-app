/**
 * Module Registry — SAT v3.0 (100% English Taxonomy)
 * Maps 10 Top Ribbon categories covering 53 statistical & econometric modules
 * (22 ready, 31 planned) with lazy loading via dynamic ES module imports.
 */
export const RIBBON_CATEGORIES = [
  {
    id: "descriptives",
    label: "Descriptives",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="12" width="4" height="9"/><rect x="10" y="7" width="4" height="14"/><rect x="17" y="3" width="4" height="18"/></svg>`,
    modules: [
      { id: "descriptive-stats", name: "Descriptive Statistics", engine: "js-sync", status: "ready", path: "../modules/descriptives/descriptiveStats.js" },
      { id: "normality", name: "Normality Tests", engine: "js-sync", status: "ready", path: "../modules/descriptives/normality.js" },
      { id: "validity", name: "Reliability & Agreement", engine: "js-sync", status: "ready", path: "../modules/descriptives/validity.js" },
      { id: "viz-trend-plots", name: "Trend & Data Visualization", engine: "js-sync", status: "planned", path: "../modules/descriptives/vizTrendPlots.js" },
      { id: "outlier-missing", name: "Outlier & Missing Data Diagnostics", engine: "js-sync", status: "planned", path: "../modules/descriptives/outlierMissing.js" }
    ]
  },
  {
    id: "hypothesis",
    label: "Hypothesis",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 18c4 0 5-12 9-12s5 12 9 12"/><line x1="12" y1="6" x2="12" y2="18" stroke-dasharray="2 2"/></svg>`,
    modules: [
      { id: "one-sample-tests", name: "One-Sample & Proportion Tests", group: "Mean & Proportion", engine: "js-sync", status: "planned", path: "../modules/hypothesis/oneSampleTests.js" },
      { id: "independent-t-mw", name: "Independent T-Test & Mann-Whitney", group: "Mean & Proportion", engine: "js-sync", status: "ready", path: "../modules/hypothesis/independentTMW.js" },
      { id: "paired-t-wilcoxon", name: "Paired T-Test & Wilcoxon", group: "Mean & Proportion", engine: "js-sync", status: "ready", path: "../modules/hypothesis/pairedTWilcoxon.js" },

      { id: "anova-manova", name: "ANOVA, MANOVA, ANCOVA & MANCOVA", group: "Variance Models", engine: "js-sync", status: "ready", path: "../modules/hypothesis/anovaManova.js" },
      { id: "rm-anova-manova", name: "Repeated Measures ANOVA & MANOVA", group: "Variance Models", engine: "js-sync", status: "ready", path: "../modules/hypothesis/rmAnovaManova.js" },

      { id: "chi-square", name: "Chi-Square & Crosstabs", group: "Association & Correlation", engine: "js-sync", status: "ready", path: "../modules/hypothesis/chiSquare.js" },
      { id: "pearson-partial-corr", name: "Pearson & Partial Correlation", group: "Association & Correlation", engine: "js-sync", status: "planned", path: "../modules/hypothesis/pearsonPartialCorr.js" },
      { id: "spearman-kendall", name: "Spearman & Kendall's Tau", group: "Association & Correlation", engine: "js-sync", status: "ready", path: "../modules/hypothesis/spearmanKendall.js" }
    ]
  },
  {
    id: "regression",
    label: "Regression",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="3" y1="20" x2="21" y2="4"/><circle cx="7" cy="14" r="1.5" fill="currentColor"/><circle cx="12" cy="13" r="1.5" fill="currentColor"/><circle cx="16" cy="7" r="1.5" fill="currentColor"/></svg>`,
    modules: [
      { id: "simple-linear-regression", name: "Simple Linear Regression", group: "Linear & IV", engine: "js-sync", status: "ready", path: "../modules/regression/simpleLinear.js" },
      { id: "multiple-linear-regression", name: "Multiple Linear Regression", group: "Linear & IV", engine: "js-sync", status: "ready", path: "../modules/regression/multipleLinear.js" },
      { id: "curve-estimation", name: "Curve Estimation", group: "Linear & IV", engine: "js-sync", status: "ready", path: "../modules/regression/curveEstimation.js" },
      { id: "tsls-2sls", name: "Two-Stage Least Squares (2SLS)", group: "Linear & IV", engine: "js-sync", status: "ready", path: "../modules/regression/tsls2sls.js" },
      { id: "mediation-moderation", name: "Mediation & Moderation (PROCESS)", group: "Linear & IV", engine: "js-worker", status: "planned", path: "../modules/regression/mediationModeration.js" },
      { id: "quantile-robust-reg", name: "Quantile & Robust Regression", group: "Linear & IV", engine: "js-worker", status: "planned", path: "../modules/regression/quantileRobustReg.js" },

      { id: "binary-logistic", name: "Binary Logistic Regression", group: "Categorical & Limited", engine: "js-sync", status: "ready", path: "../modules/regression/binaryLogistic.js" },
      { id: "ordinal-regression", name: "Ordinal Regression", group: "Categorical & Limited", engine: "js-worker", status: "ready", path: "../modules/regression/ordinalRegression.js" },
      { id: "multinomial-regression", name: "Multinomial Regression", group: "Categorical & Limited", engine: "js-worker", status: "ready", path: "../modules/regression/multinomialRegression.js" },
      { id: "probit-tobit", name: "Probit & Tobit Regression", group: "Categorical & Limited", engine: "js-worker", status: "ready", path: "../modules/regression/probitTobit.js" },

      { id: "glm", name: "Generalized Linear Models (GLM)", group: "GLM & Survival", engine: "js-worker", status: "ready", path: "../modules/regression/glm.js" },
      { id: "survival-analysis", name: "Survival Analysis", group: "GLM & Survival", engine: "js-worker", status: "ready", path: "../modules/regression/survivalAnalysis.js" }
    ]
  },
  {
    id: "panel",
    label: "Panel Data",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="3" y1="10" x2="21" y2="10"/><line x1="9" y1="4" x2="9" y2="20"/></svg>`,
    modules: [
      { id: "static-panel", name: "Panel Data Regression (CEM / FEM / REM)", engine: "js-worker", status: "ready", path: "../modules/panel/staticPanel.js" },
      { id: "dynamic-gmm", name: "Dynamic Panel GMM", engine: "js-worker", status: "ready", path: "../modules/panel/dynamicGmm.js" }
    ]
  },
  {
    id: "timeseries",
    label: "Time Series",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 17 8 11 13 14 21 5"/><line x1="3" y1="20" x2="21" y2="20"/></svg>`,
    modules: [
      { id: "correlogram", name: "Correlogram (ACF & PACF)", group: "Diagnostics & Relationships", engine: "js-worker", status: "planned", path: "../modules/timeseries/correlogram.js" },
      { id: "stationarity", name: "Stationarity Tests", group: "Diagnostics & Relationships", engine: "js-worker", status: "ready", path: "../modules/timeseries/stationarity.js" },
      { id: "granger-causality", name: "Granger Causality", group: "Diagnostics & Relationships", engine: "js-worker", status: "planned", path: "../modules/timeseries/grangerCausality.js" },
      { id: "cointegration", name: "Cointegration Tests", group: "Diagnostics & Relationships", engine: "js-worker", status: "planned", path: "../modules/timeseries/cointegration.js" },

      { id: "decomposition-smoothing", name: "Decomposition & Smoothing", group: "Univariate, Smoothing & Volatility", engine: "js-sync", status: "planned", path: "../modules/timeseries/decompositionSmoothing.js" },
      { id: "arima", name: "ARIMA Modeling", group: "Univariate, Smoothing & Volatility", engine: "js-worker", status: "planned", path: "../modules/timeseries/arima.js" },
      { id: "arch-garch", name: "ARCH / GARCH Volatility", group: "Univariate, Smoothing & Volatility", engine: "js-worker", status: "planned", path: "../modules/timeseries/archGarch.js" },

      { id: "ecm", name: "Error Correction Model (ECM)", group: "Dynamic & Multivariate Systems", engine: "js-worker", status: "planned", path: "../modules/timeseries/ecm.js" },
      { id: "ardl", name: "ARDL Modeling", group: "Dynamic & Multivariate Systems", engine: "js-worker", status: "planned", path: "../modules/timeseries/ardl.js" },
      { id: "var", name: "Vector Autoregression (VAR)", group: "Dynamic & Multivariate Systems", engine: "js-worker", status: "planned", path: "../modules/timeseries/varModel.js" },
      { id: "vecm", name: "Vector Error Correction Model (VECM)", group: "Dynamic & Multivariate Systems", engine: "js-worker", status: "planned", path: "../modules/timeseries/vecm.js" }
    ]
  },
  {
    id: "multivariate",
    label: "Multivariate",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="7" cy="8" r="2.5"/><circle cx="17" cy="7" r="2.5"/><circle cx="12" cy="17" r="2.5"/><circle cx="17" cy="16" r="2"/><line x1="9" y1="9.5" x2="11" y2="14.8"/><line x1="15.2" y1="8.8" x2="13.2" y2="14.8"/></svg>`,
    modules: [
      { id: "factor-analysis", name: "Factor Analysis", engine: "js-sync", status: "planned", path: "../modules/multivariate/factorAnalysis.js" },
      { id: "discriminant-analysis", name: "Discriminant Analysis", engine: "js-sync", status: "planned", path: "../modules/multivariate/discriminantAnalysis.js" },
      { id: "kmeans-cluster", name: "K-Means Clustering", engine: "js-worker", status: "planned", path: "../modules/multivariate/kmeansCluster.js" },
      { id: "hierarchical-cluster", name: "Hierarchical Clustering", engine: "js-worker", status: "planned", path: "../modules/multivariate/hierarchicalCluster.js" }
    ]
  },
  {
    id: "sem",
    label: "SEM & Path",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="6" cy="12" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="18" cy="18" r="3"/><line x1="8.7" y1="10.7" x2="15.3" y2="7.3"/><line x1="8.7" y1="13.3" x2="15.3" y2="16.7"/></svg>`,
    modules: [
      { id: "path-analysis", name: "Path Analysis", engine: "js-sync", status: "planned", path: "../modules/sem/pathAnalysis.js" },
      { id: "pls-sem", name: "PLS-SEM", engine: "js-worker", status: "planned", path: "../modules/sem/plsSem.js" },
      { id: "cb-sem", name: "CB-SEM", engine: "js-worker", status: "planned", path: "../modules/sem/cbSem.js" }
    ]
  },
  {
    id: "causal",
    label: "Causal & Efficiency",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19V5"/><path d="M4 19h16"/><path d="M6 15l5-6 4 3 5-7"/><circle cx="11" cy="9" r="1.5" fill="currentColor"/><circle cx="20" cy="5" r="1.5" fill="currentColor"/></svg>`,
    modules: [
      { id: "dea-efficiency", name: "Data Envelopment Analysis (DEA)", engine: "js-worker", status: "planned", path: "../modules/causal/deaEfficiency.js" },
      { id: "did-event-study", name: "Difference-in-Differences (DiD)", engine: "js-worker", status: "planned", path: "../modules/causal/didEventStudy.js" },
      { id: "psm-matching", name: "Propensity Score Matching (PSM)", engine: "js-worker", status: "planned", path: "../modules/causal/psmMatching.js" }
    ]
  },
  {
    id: "quality-meta",
    label: "Quality & Meta",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="12" y1="3" x2="12" y2="21" stroke-dasharray="2 2"/><line x1="5" y1="7" x2="15" y2="7"/><rect x="8.5" y="5.5" width="3" height="3" fill="currentColor"/><line x1="8" y1="12" x2="19" y2="12"/><rect x="12" y="10.5" width="3" height="3" fill="currentColor"/><polygon points="12,16 16,18.5 12,21 8,18.5" fill="currentColor"/></svg>`,
    modules: [
      { id: "meta-analysis", name: "Meta-Analysis", engine: "js-sync", status: "planned", path: "../modules/quality/metaAnalysis.js" },
      { id: "spc-quality", name: "Quality Control (SPC)", engine: "js-sync", status: "planned", path: "../modules/quality/spcQuality.js" }
    ]
  },
  {
    id: "utilities",
    label: "Utilities",
    requiresData: false,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="3" width="16" height="18" rx="2"/><line x1="8" y1="7" x2="16" y2="7"/><line x1="8" y1="11" x2="10" y2="11"/><line x1="14" y1="11" x2="16" y2="11"/><line x1="8" y1="15" x2="10" y2="15"/><line x1="14" y1="15" x2="16" y2="15"/></svg>`,
    modules: [
      { id: "sample-size", name: "Minimum Sample Size", engine: "js-sync", requiresData: false, status: "planned", path: "../modules/utilities/sampleSize.js" },
      { id: "data-transform", name: "Data Transform & Compute", engine: "js-sync", requiresData: true, status: "planned", path: "../modules/utilities/dataTransform.js" },
      { id: "dist-calculator", name: "Distribution & Critical Tables", engine: "js-sync", requiresData: false, status: "planned", path: "../modules/utilities/distCalculator.js" }
    ]
  }
];

class ModuleRegistry {
  constructor() {
    this._categories = RIBBON_CATEGORIES;
    this._categoryIndex = new Map();
    this._moduleIndex = new Map();
    this._loadedCache = new Map();

    for (const cat of this._categories) {
      this._categoryIndex.set(cat.id, cat);
      for (const mod of cat.modules) {
        const requiresData = mod.requiresData !== undefined ? mod.requiresData : cat.requiresData !== false;
        this._moduleIndex.set(mod.id, { ...mod, categoryId: cat.id, requiresData });
      }
    }
  }

  getCategories() {
    return this._categories;
  }

  getCategory(catId) {
    return this._categoryIndex.get(catId) || null;
  }

  getModuleMeta(moduleId) {
    return this._moduleIndex.get(moduleId) || null;
  }

  async loadModule(moduleId) {
    if (this._loadedCache.has(moduleId)) {
      return this._loadedCache.get(moduleId);
    }
    const meta = this.getModuleMeta(moduleId);
    if (!meta || meta.status !== "ready" || !meta.path) {
      return null;
    }
    const moduleUrl = new URL(meta.path, import.meta.url);
    const imported = await import(moduleUrl.href);
    const definition = imported.default;
    this._loadedCache.set(moduleId, definition);
    return definition;
  }
}

export const registry = new ModuleRegistry();
