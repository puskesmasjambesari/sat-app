/**
 * Module Registry — SAT v1.2 (100% English Taxonomy)
 * Maps 8 Top Ribbon categories covering 1 built-in module + 33 ST Engine modules.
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
      { id: "validity", name: "Validity Tests", engine: "js-sync", status: "ready", path: "../modules/descriptives/validity.js" }
    ]
  },
  {
    id: "hypothesis",
    label: "Hypothesis",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 18c4 0 5-12 9-12s5 12 9 12"/><line x1="12" y1="6" x2="12" y2="18" stroke-dasharray="2 2"/></svg>`,
    modules: [
      { id: "independent-t-mw", name: "Independent T-Test & Mann-Whitney", engine: "js-sync", status: "ready", path: "../modules/hypothesis/independentTMW.js" },
      { id: "paired-t-wilcoxon", name: "Paired T-Test & Wilcoxon", engine: "js-sync", status: "ready", path: "../modules/hypothesis/pairedTWilcoxon.js" },
      { id: "anova-manova", name: "ANOVA, MANOVA, ANCOVA & MANCOVA", engine: "js-sync", status: "ready", path: "../modules/hypothesis/anovaManova.js" },
      { id: "rm-anova-manova", name: "Repeated Measures ANOVA & MANOVA", engine: "js-sync", status: "ready", path: "../modules/hypothesis/rmAnovaManova.js" },
      { id: "chi-square", name: "Chi-Square Test", engine: "js-sync", status: "planned", path: "../modules/hypothesis/chiSquare.js" },
      { id: "spearman-kendall", name: "Spearman & Kendall's Tau", engine: "js-sync", status: "planned", path: "../modules/hypothesis/spearmanKendall.js" }
    ]
  },
  {
    id: "regression",
    label: "Regression",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="3" y1="20" x2="21" y2="4"/><circle cx="7" cy="14" r="1.5" fill="currentColor"/><circle cx="12" cy="13" r="1.5" fill="currentColor"/><circle cx="16" cy="7" r="1.5" fill="currentColor"/></svg>`,
    modules: [
      { id: "simple-linear-regression", name: "Simple Linear Regression", group: "Linear & IV", engine: "js-sync", status: "planned", path: "../modules/regression/simpleLinear.js" },
      { id: "multiple-linear-regression", name: "Multiple Linear Regression", group: "Linear & IV", engine: "js-sync", status: "planned", path: "../modules/regression/multipleLinear.js" },
      { id: "curve-estimation", name: "Curve Estimation", group: "Linear & IV", engine: "js-sync", status: "planned", path: "../modules/regression/curveEstimation.js" },
      { id: "tsls-2sls", name: "Two-Stage Least Squares (2SLS)", group: "Linear & IV", engine: "js-sync", status: "planned", path: "../modules/regression/tsls2sls.js" },

      { id: "binary-logistic", name: "Binary Logistic Regression", group: "Categorical & Limited", engine: "js-sync", status: "planned", path: "../modules/regression/binaryLogistic.js" },
      { id: "ordinal-regression", name: "Ordinal Regression", group: "Categorical & Limited", engine: "js-worker", status: "planned", path: "../modules/regression/ordinalRegression.js" },
      { id: "multinomial-regression", name: "Multinomial Regression", group: "Categorical & Limited", engine: "js-worker", status: "planned", path: "../modules/regression/multinomialRegression.js" },
      { id: "probit-tobit", name: "Probit & Tobit Regression", group: "Categorical & Limited", engine: "js-worker", status: "planned", path: "../modules/regression/probitTobit.js" },

      { id: "glm", name: "Generalized Linear Models (GLM)", group: "GLM & Survival", engine: "js-worker", status: "planned", path: "../modules/regression/glm.js" },
      { id: "survival-analysis", name: "Survival Analysis", group: "GLM & Survival", engine: "js-worker", status: "planned", path: "../modules/regression/survivalAnalysis.js" }
    ]
  },
  {
    id: "panel",
    label: "Panel Data",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="3" y1="10" x2="21" y2="10"/><line x1="9" y1="4" x2="9" y2="20"/></svg>`,
    modules: [
      { id: "static-panel", name: "Panel Data Regression (CEM / FEM / REM)", engine: "js-worker", status: "planned", path: "../modules/panel/staticPanel.js" },
      { id: "dynamic-gmm", name: "Dynamic Panel GMM", engine: "js-worker", status: "planned", path: "../modules/panel/dynamicGmm.js" }
    ]
  },
  {
    id: "timeseries",
    label: "Time Series",
    requiresData: true,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 17 8 11 13 14 21 5"/><line x1="3" y1="20" x2="21" y2="20"/></svg>`,
    modules: [
      { id: "stationarity", name: "Stationarity Tests", engine: "js-worker", status: "planned", path: "../modules/timeseries/stationarity.js" },
      { id: "arima", name: "ARIMA Modeling", engine: "js-worker", status: "planned", path: "../modules/timeseries/arima.js" },
      { id: "ecm", name: "Error Correction Model (ECM)", engine: "js-worker", status: "planned", path: "../modules/timeseries/ecm.js" },
      { id: "ardl", name: "ARDL Modeling", engine: "js-worker", status: "planned", path: "../modules/timeseries/ardl.js" },
      { id: "var", name: "Vector Autoregression (VAR)", engine: "js-worker", status: "planned", path: "../modules/timeseries/varModel.js" },
      { id: "vecm", name: "Vector Error Correction Model (VECM)", engine: "js-worker", status: "planned", path: "../modules/timeseries/vecm.js" }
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
    id: "utilities",
    label: "Utilities",
    requiresData: false,
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="3" width="16" height="18" rx="2"/><line x1="8" y1="7" x2="16" y2="7"/><line x1="8" y1="11" x2="10" y2="11"/><line x1="14" y1="11" x2="16" y2="11"/><line x1="8" y1="15" x2="10" y2="15"/><line x1="14" y1="15" x2="16" y2="15"/></svg>`,
    modules: [
      { id: "sample-size", name: "Minimum Sample Size", engine: "js-sync", requiresData: false, status: "planned", path: "../modules/utilities/sampleSize.js" }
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
