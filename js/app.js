/**
 * app.js — Bootstrapper utama SAT (Statistikian Analytic Tools).
 * Menghubungkan App Shell, RibbonUI, DataViewUI, perpindahan Workspace,
 * serta resizer panel split untuk Analysis View (Tahap 2).
 */
import { eventBus, EVENTS } from "./core/eventBus.js";
import { RibbonUI } from "./ui/ribbon.js";
import { DataViewUI } from "./ui/dataView.js";

class SATApp {
  constructor() {
    this.ribbonUI = new RibbonUI();
    this.dataViewUI = new DataViewUI();

    this.elWelcome = document.getElementById("welcome-screen");
    this.elViewData = document.getElementById("view-data");
    this.elViewAnalysis = document.getElementById("view-analysis");
    this.elConfigPanel = document.getElementById("config-panel");
    this.elSplitResizer = document.getElementById("split-resizer");
  }

  async init() {
    this.dataViewUI.init();
    await this.ribbonUI.init();
    this._bindWorkspaceNavigation();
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

  /**
   * Mengaktifkan garis pemisah geser antara Config Panel (kiri) dan Results Panel (kanan).
   */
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
      const minW = 260;
      const maxW = Math.min(680, window.innerWidth * 0.55);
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
