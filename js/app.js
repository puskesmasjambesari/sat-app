/**
 * app.js — Bootstrapper utama SAT (Statistikian Analytic Tools).
 * Menghubungkan seluruh lapisan: RibbonUI, DataViewUI, ConfigPanelUI,
 * OutputRendererUI, ResultStore, dan ExportEngine.
 */
import { eventBus, EVENTS } from "./core/eventBus.js";
import { resultStore } from "./core/resultStore.js";
import { RibbonUI } from "./ui/ribbon.js";
import { DataViewUI } from "./ui/dataView.js";
import { ConfigPanelUI } from "./ui/configPanel.js";
import { OutputRendererUI } from "./ui/outputRenderer.js";
import { exportInstancesToWord, exportInstancesToExcel } from "./ui/exportEngine.js";

class SATApp {
  constructor() {
    this.ribbonUI = new RibbonUI();
    this.dataViewUI = new DataViewUI();
    this.configPanelUI = new ConfigPanelUI();
    this.outputRendererUI = new OutputRendererUI();

    this.elWelcome = document.getElementById("welcome-screen");
    this.elViewData = document.getElementById("view-data");
    this.elViewAnalysis = document.getElementById("view-analysis");
    this.elConfigPanel = document.getElementById("config-panel");
    this.elSplitResizer = document.getElementById("split-resizer");
  }

  async init() {
    this.dataViewUI.init();
    this.configPanelUI.init();
    this.outputRendererUI.init();
    await this.ribbonUI.init();

    this._bindWorkspaceNavigation();
    this._bindGlobalExports();
    this._initSplitResizer();
  }

  _bindWorkspaceNavigation() {
    eventBus.on(EVENTS.DATA_LOADED, () => {
      this.elWelcome.classList.add("hidden");
      eventBus.emit(EVENTS.VIEW_CHANGED, "data");
    });

    eventBus.on(EVENTS.DATA_CLOSED, () => {
      this.elViewData.classList.add("hidden");
      this.elViewAnalysis.classList.add("hidden");
      this.elWelcome.classList.remove("hidden");
    });

    eventBus.on(EVENTS.VIEW_CHANGED, (view) => {
      const showData = view === "data";
      this.elWelcome.classList.add("hidden");
      this.elViewData.classList.toggle("hidden", !showData);
      this.elViewAnalysis.classList.toggle("hidden", showData);
    });
  }

  _bindGlobalExports() {
    eventBus.on(EVENTS.EXPORT_ALL_REQUESTED, ({ format }) => {
      const all = resultStore.getAll();
      if (format === "word") {
        exportInstancesToWord(all, "SAT_All_Results.doc");
      } else if (format === "excel") {
        exportInstancesToExcel(all, "SAT_All_Results.xlsx");
      }
    });
  }

  _initSplitResizer() {
    if (!this.elSplitResizer || !this.elConfigPanel) return;

    let isDragging = false;

    this.elSplitResizer.addEventListener("mousedown", (e) => {
      e.preventDefault();
      isDragging = true;
      document.body.style.cursor = "col-resize";
      document.body.style.userSelect = "none";
    });

    window.addEventListener("mousemove", (e) => {
      if (!isDragging) return;
      const minW = 280;
      const maxW = Math.min(720, window.innerWidth * 0.58);
      const nextW = Math.max(minW, Math.min(maxW, e.clientX));
      this.elConfigPanel.style.width = `${nextW}px`;
    });

    window.addEventListener("mouseup", () => {
      if (!isDragging) return;
      isDragging = false;
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
    });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const app = new SATApp();
  app.init();
});
