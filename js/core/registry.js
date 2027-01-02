/**
 * registry.js — SAT v3.0 Module & Ribbon Taxonomy Registry
 * --------------------------------------------------------
 * Registers 10 Ribbon categories and 53 analytical modules with Lazy Loading.
 * All module paths are strictly relative to this file (safe for GitHub Pages & sub-directories).
 */

export const RIBBON_CATEGORIES = [
  {
    id: "descriptives",
    label: "Descriptives",
    requiresData: true,
    modules: [
      {
        id: "descriptive-stats",
        name: "Descriptive Statistics",
        modulePath: "../modules/descriptives/descriptiveStats.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "normality",
        name: "Normality Tests",
        modulePath: "../modules/descriptives/normality.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "validity",
        name: "Reliability & Agreement",
        modulePath: "../modules/descriptives/validity.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "viz-trend-plots",
        name: "Trend & Data Visualization",
        modulePath: "../modules/descriptives/vizTrendPlots.js",
        engine: "js-sync",
        status: "planned"
      },
      {
        id: "outlier-missing",
        name: "Outlier & Missing Data Diagnostics",
        modulePath: "../modules/descriptives/outlierMissing.js",
        engine: "js-sync",
        status: "planned"
      }
    ]
  },
  {
    id: "hypothesis",
    label: "Hypothesis",
    requiresData: true,
    modules: [
      {
        id: "one-sample-tests",
        name: "One-Sample & Proportion Tests",
        modulePath: "../modules/hypothesis/oneSampleTests.js",
        engine: "js-sync",
        status: "planned"
      },
      {
        id: "independent-t-mw",
        name: "Independent T-Test & Mann-Whitney",
        modulePath: "../modules/hypothesis/independentTMW.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "paired-t-wilcoxon",
        name: "Paired T-Test & Wilcoxon",
        modulePath: "../modules/hypothesis/pairedTWilcoxon.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "anova-manova",
        name: "ANOVA, MANOVA, ANCOVA & MANCOVA",
        modulePath: "../modules/hypothesis/anovaManova.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "rm-anova-manova",
        name: "Repeated Measures ANOVA & MANOVA",
        modulePath: "../modules/hypothesis/rmAnovaManova.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "chi-square",
        name: "Chi-Square & Crosstabs",
        modulePath: "../modules/hypothesis/chiSquare.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "pearson-partial-corr",
        name: "Pearson & Partial Correlation",
        modulePath: "../modules/hypothesis/pearsonPartialCorr.js",
        engine: "js-sync",
        status: "planned"
      },
      {
        id: "spearman-kendall",
        name: "Spearman & Kendall's Tau",
        modulePath: "../modules/hypothesis/spearmanKendall.js",
        engine: "js-sync",
        status: "ready"
      }
    ]
  },
  {
    id: "regression",
    label: "Regression",
    requiresData: true,
    modules: [
      {
        id: "simple-linear-regression",
        name: "Simple Linear Regression",
        group: "Linear & IV",
        modulePath: "../modules/regression/simpleLinear.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "multiple-linear-regression",
        name: "Multiple Linear Regression",
        group: "Linear & IV",
        modulePath: "../modules/regression/multipleLinear.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "curve-estimation",
        name: "Curve Estimation",
        group: "Linear & IV",
        modulePath: "../modules/regression/curveEstimation.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "tsls-2sls",
        name: "Two-Stage Least Squares (2SLS)",
        group: "Linear & IV",
        modulePath: "../modules/regression/tsls2sls.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "quantile-robust-reg",
        name: "Quantile & Robust Regression",
        group: "Linear & IV",
        modulePath: "../modules/regression/quantileRobustReg.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "binary-logistic",
        name: "Binary Logistic Regression",
        group: "Categorical & Limited",
        modulePath: "../modules/regression/binaryLogistic.js",
        engine: "js-sync",
        status: "ready"
      },
      {
        id: "ordinal-regression",
        name: "Ordinal Regression",
        group: "Categorical & Limited",
        modulePath: "../modules/regression/ordinalRegression.js",
        engine: "js-worker",
        status: "ready"
      },
      {
        id: "multinomial-regression",
        name: "Multinomial Regression",
        group: "Categorical & Limited",
        modulePath: "../modules/regression/multinomialRegression.js",
        engine: "js-worker",
        status: "ready"
      },
      {
        id: "probit-tobit",
        name: "Probit & Tobit Regression",
        group: "Categorical & Limited",
        modulePath: "../modules/regression/probitTobit.js",
        engine: "js-worker",
        status: "ready"
      },
      {
        id: "glm",
        name: "Generalized Linear Models (GLMz)",
        group: "GLM, Survival & Process",
        modulePath: "../modules/regression/glm.js",
        engine: "js-worker",
        status: "ready"
      },
      {
        id: "survival-analysis",
        name: "Survival Analysis",
        group: "GLM, Survival & Process",
        modulePath: "../modules/regression/survivalAnalysis.js",
        engine: "js-worker",
        status: "ready"
      },
      {
        id: "mediation-moderation",
        name: "Mediation & Moderation (PROCESS)",
        group: "GLM, Survival & Process",
        modulePath: "../modules/regression/mediationModeration.js",
        engine: "js-worker",
        status: "planned"
      }
    ]
  },
  {
    id: "panel",
    label: "Panel Data",
    requiresData: true,
    modules: [
      {
        id: "static-panel",
        name: "Panel Data Regression (CEM / FEM / REM)",
        modulePath: "../modules/panel/staticPanel.js",
        engine: "js-worker",
        status: "ready"
      },
      {
        id: "dynamic-gmm",
        name: "Dynamic Panel GMM",
        modulePath: "../modules/panel/dynamicGmm.js",
        engine: "js-worker",
        status: "ready"
      }
    ]
  },
  {
    id: "timeseries",
    label: "Time Series",
    requiresData: true,
    modules: [
      {
        id: "correlogram",
        name: "Correlogram (ACF & PACF)",
        group: "Diagnostics & Relationships",
        modulePath: "../modules/timeseries/correlogram.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "stationarity",
        name: "Stationarity Tests",
        group: "Diagnostics & Relationships",
        modulePath: "../modules/timeseries/stationarity.js",
        engine: "js-worker",
        status: "ready"
      },
      {
        id: "granger-causality",
        name: "Granger Causality",
        group: "Diagnostics & Relationships",
        modulePath: "../modules/timeseries/grangerCausality.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "cointegration",
        name: "Cointegration Tests",
        group: "Diagnostics & Relationships",
        modulePath: "../modules/timeseries/cointegration.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "decomposition-smoothing",
        name: "Decomposition & Smoothing",
        group: "Univariate, Smoothing & Volatility",
        modulePath: "../modules/timeseries/decompositionSmoothing.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "arima",
        name: "ARIMA Modeling",
        group: "Univariate, Smoothing & Volatility",
        modulePath: "../modules/timeseries/arima.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "arch-garch",
        name: "ARCH / GARCH Volatility",
        group: "Univariate, Smoothing & Volatility",
        modulePath: "../modules/timeseries/archGarch.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "ecm",
        name: "Error Correction Model (ECM)",
        group: "Dynamic & Multivariate Systems",
        modulePath: "../modules/timeseries/ecm.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "ardl",
        name: "ARDL Modeling",
        group: "Dynamic & Multivariate Systems",
        modulePath: "../modules/timeseries/ardl.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "var",
        name: "Vector Autoregression (VAR)",
        group: "Dynamic & Multivariate Systems",
        modulePath: "../modules/timeseries/varModel.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "vecm",
        name: "Vector Error Correction Model (VECM)",
        group: "Dynamic & Multivariate Systems",
        modulePath: "../modules/timeseries/vecm.js",
        engine: "js-worker",
        status: "planned"
      }
    ]
  },
  {
    id: "multivariate",
    label: "Multivariate",
    requiresData: true,
    modules: [
      {
        id: "factor-analysis",
        name: "Factor Analysis",
        modulePath: "../modules/multivariate/factorAnalysis.js",
        engine: "js-sync",
        status: "planned"
      },
      {
        id: "discriminant-analysis",
        name: "Discriminant Analysis",
        modulePath: "../modules/multivariate/discriminantAnalysis.js",
        engine: "js-sync",
        status: "planned"
      },
      {
        id: "kmeans-cluster",
        name: "K-Means Clustering",
        modulePath: "../modules/multivariate/kmeansCluster.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "hierarchical-cluster",
        name: "Hierarchical Clustering",
        modulePath: "../modules/multivariate/hierarchicalCluster.js",
        engine: "js-worker",
        status: "planned"
      }
    ]
  },
  {
    id: "sem",
    label: "SEM & Path",
    requiresData: true,
    modules: [
      {
        id: "path-analysis",
        name: "Path Analysis",
        modulePath: "../modules/sem/pathAnalysis.js",
        engine: "js-sync",
        status: "planned"
      },
      {
        id: "pls-sem",
        name: "PLS-SEM",
        modulePath: "../modules/sem/plsSem.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "cb-sem",
        name: "CB-SEM",
        modulePath: "../modules/sem/cbSem.js",
        engine: "js-worker",
        status: "planned"
      }
    ]
  },
  {
    id: "causal",
    label: "Causal & Efficiency",
    requiresData: true,
    modules: [
      {
        id: "dea-efficiency",
        name: "Data Envelopment Analysis (DEA)",
        modulePath: "../modules/causal/deaEfficiency.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "did-event-study",
        name: "Difference-in-Differences (DiD)",
        modulePath: "../modules/causal/didEventStudy.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "psm-matching",
        name: "Propensity Score Matching (PSM)",
        modulePath: "../modules/causal/psmMatching.js",
        engine: "js-worker",
        status: "planned"
      }
    ]
  },
  {
    id: "quality",
    label: "Quality & Meta",
    requiresData: true,
    modules: [
      {
        id: "meta-analysis",
        name: "Meta-Analysis",
        modulePath: "../modules/quality/metaAnalysis.js",
        engine: "js-worker",
        status: "planned"
      },
      {
        id: "spc-quality",
        name: "Quality Control (SPC)",
        modulePath: "../modules/quality/spcQuality.js",
        engine: "js-sync",
        status: "planned"
      }
    ]
  },
  {
    id: "utilities",
    label: "Utilities",
    requiresData: false,
    modules: [
      {
        id: "sample-size",
        name: "Minimum Sample Size",
        modulePath: "../modules/utilities/sampleSize.js",
        engine: "js-sync",
        requiresData: false,
        status: "planned"
      },
      {
        id: "data-transform",
        name: "Data Transform & Compute",
        modulePath: "../modules/utilities/dataTransform.js",
        engine: "js-sync",
        requiresData: true,
        status: "planned"
      },
      {
        id: "dist-calculator",
        name: "Distribution & Critical Tables",
        modulePath: "../modules/utilities/distCalculator.js",
        engine: "js-sync",
        requiresData: false,
        status: "planned"
      }
    ]
  }
];

const moduleIndex = new Map();
const loadedModules = new Map();

for (const cat of RIBBON_CATEGORIES) {
  for (const mod of cat.modules) {
    moduleIndex.set(mod.id, {
      ...mod,
      categoryId: cat.id,
      categoryLabel: cat.label,
      requiresData: mod.requiresData !== undefined ? mod.requiresData : cat.requiresData
    });
  }
}

export function getCategories() {
  return RIBBON_CATEGORIES;
}

export function getModuleMeta(moduleId) {
  return moduleIndex.get(moduleId) || null;
}

export function getAllModules() {
  return Array.from(moduleIndex.values());
}

export async function loadModule(moduleId) {
  const meta = moduleIndex.get(moduleId);
  if (!meta) {
    throw new Error(`Module "${moduleId}" is not registered.`);
  }
  if (meta.status !== "ready") {
    throw new Error(`Module "${meta.name}" is currently planned and not yet available.`);
  }
  if (loadedModules.has(moduleId)) {
    return loadedModules.get(moduleId);
  }
  const resolvedUrl = new URL(meta.modulePath, import.meta.url).href;
  const imported = await import(resolvedUrl);
  const mod = imported?.default || imported;
  loadedModules.set(moduleId, mod);
  return mod;
}