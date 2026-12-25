/**
 * Module Registry — Mengelola taksonomi menu Top Ribbon dan pemuatan modul secara Lazy Load.
 * Sesuai SPEC.md v1.0 Bagian 5 (Vanilla JS First, WebR Last Resort).
 */
export const RIBBON_CATEGORIES = [
  {
    id: "descriptives",
    label: "Descriptives",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="12" width="4" height="9"/><rect x="10" y="7" width="4" height="14"/><rect x="17" y="3" width="4" height="18"/></svg>`,
    modules: [
      { id: "descriptive-stats", name: "Descriptive Statistics", engine: "js-sync", status: "planned-t2", path: "../modules/descriptives/descriptiveStats.js" },
      { id: "frequency-tables", name: "Frequency Tables", engine: "js-sync", status: "planned", path: null },
      { id: "normality-explore", name: "Exploration & Normality", engine: "js-sync", status: "planned", path: null }
    ]
  },
  {
    id: "hypothesis",
    label: "Hypothesis",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 18c4 0 5-12 9-12s5 12 9 12"/><line x1="12" y1="6" x2="12" y2="18" stroke-dasharray="2 2"/></svg>`,
    modules: [
      { id: "t-tests", name: "T-Tests (One / Independent / Paired)", engine: "js-sync", status: "planned", path: null },
      { id: "anova", name: "ANOVA / MANOVA", engine: "js-sync", status: "planned", path: null },
      { id: "non-parametric", name: "Non-Parametric Tests", engine: "js-sync", status: "planned", path: null },
      { id: "experimental-design", name: "Experimental Design", engine: "js-sync", status: "planned", path: null }
    ]
  },
  {
    id: "regression",
    label: "Regression",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="3" y1="20" x2="21" y2="4"/><circle cx="7" cy="14" r="1.5" fill="currentColor"/><circle cx="12" cy="13" r="1.5" fill="currentColor"/><circle cx="16" cy="7" r="1.5" fill="currentColor"/></svg>`,
    modules: [
      { id: "linear-regression", name: "Linear Regression (OLS + Asumsi)", engine: "js-sync", status: "planned", path: null },
      { id: "binary-logistic", name: "Binary Logistic Regression", engine: "js-sync", status: "planned", path: null },
      { id: "glm", name: "Generalized Linear Models (GLM)", engine: "js-worker", status: "planned", path: null },
      { id: "discriminant", name: "Discriminant Analysis", engine: "js-sync", status: "planned", path: null },
      { id: "survival", name: "Survival Analysis", engine: "js-worker", status: "planned", path: null }
    ]
  },
  {
    id: "panel",
    label: "Panel Data",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="3" y1="10" x2="21" y2="10"/><line x1="9" y1="4" x2="9" y2="20"/></svg>`,
    modules: [
      { id: "static-panel", name: "Static Panel (CEM / FEM / REM)", engine: "js-worker", status: "planned", path: null },
      { id: "dynamic-gmm", name: "Dynamic Panel (Diff-GMM & Sys-GMM)", engine: "js-worker", status: "planned", path: null },
      { id: "gmm-pvar", name: "GMM Panel VAR (PVAR)", engine: "js-worker", status: "planned", path: null }
    ]
  },
  {
    id: "timeseries",
    label: "Time Series",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 17 8 11 13 14 21 5"/><line x1="3" y1="20" x2="21" y2="20"/></svg>`,
    modules: [
      { id: "stationarity-coint", name: "Stationarity & Cointegration", engine: "js-worker", status: "planned", path: null },
      { id: "arima", name: "ARIMA Modeling", engine: "js-worker", status: "planned", path: null },
      { id: "ardl", name: "ARDL (Bounds Test & ECM)", engine: "js-worker", status: "planned", path: null },
      { id: "vecm", name: "VECM / Johansen", engine: "js-worker", status: "planned", path: null }
    ]
  },
  {
    id: "sem",
    label: "SEM & Path",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="6" cy="12" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="18" cy="18" r="3"/><line x1="8.7" y1="10.7" x2="15.3" y2="7.3"/><line x1="8.7" y1="13.3" x2="15.3" y2="16.7"/></svg>`,
    modules: [
      { id: "path-analysis", name: "Path Analysis", engine: "js-sync", status: "planned", path: null },
      { id: "pls-sem", name: "PLS-SEM (Outer/Inner + Bootstrap)", engine: "js-worker", status: "planned", path: null },
      { id: "cb-sem", name: "CB-SEM / CFA", engine: "js-worker", status: "planned", path: null }
    ]
  }
];

class ModuleRegistry {
  constructor() {
    this._categories = RIBBON_CATEGORIES;
    this._moduleIndex = new Map();
    this._loadedCache = new Map();

    for (const cat of this._categories) {
      for (const mod of cat.modules) {
        this._moduleIndex.set(mod.id, { ...mod, categoryId: cat.id });
      }
    }
  }

  getCategories() {
    return this._categories;
  }

  getModuleMeta(moduleId) {
    return this._moduleIndex.get(moduleId) || null;
  }

  /**
   * Memuat berkas modul analisis secara Lazy Load (aktif di Tahap 2+).
   */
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
