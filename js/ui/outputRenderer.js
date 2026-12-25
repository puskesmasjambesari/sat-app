/**
 * OutputRendererUI — Mesin pencetak tunggal untuk seluruh Output JSON Schema SAT.
 * Merender tabel APA, matriks, grafik vektor SVG, dan pesan teknis (notice),
 * sekaligus menyambungkan tombol Copy / Export Word / Export Excel / SVG / PNG.
 */
import { eventBus, EVENTS } from "../core/eventBus.js";
import { resultStore } from "../core/resultStore.js";
import {
  formatCellValue,
  copyBlockToClipboard,
  exportInstancesToWord,
  exportInstancesToExcel,
  downloadChartSVG,
  downloadChartPNG
} from "./exportEngine.js";

export class OutputRendererUI {
  constructor() {
    this.elPanel = document.getElementById("results-panel");
    this._runningMessage = null;
  }

  init() {
    this._subscribeBus();
    this.render();
  }

  _subscribeBus() {
    eventBus.on(EVENTS.RESULTS_UPDATED, () => {
      this.render();
    });

    eventBus.on(EVENTS.ANALYSIS_STARTED, ({ moduleName, engine }) => {
      this._runningMessage = `Menjalankan ${moduleName} (${engine})...`;
      this.render();
    });

    eventBus.on(EVENTS.ANALYSIS_PROGRESS, ({ message }) => {
      this._runningMessage = message;
      const statusText = document.getElementById("sat-run-status-text");
      if (statusText) statusText.textContent = message;
    });

    eventBus.on(EVENTS.ANALYSIS_FINISHED, ({ instance }) => {
      this._runningMessage = null;
      this.render();
      const card = this.elPanel.querySelector(`[data-instance-id="${instance.instanceId}"]`);
      card?.scrollIntoView({ behavior: "smooth", block: "start" });
    });

    eventBus.on(EVENTS.ANALYSIS_ERROR, () => {
      this._runningMessage = null;
      this.render();
    });
  }

  render() {
    const instances = resultStore.getAll();
    const activeId = resultStore.getActiveId();

    const statusHtml = this._runningMessage
      ? `<div class="run-status-banner"><div class="spinner"></div><span id="sat-run-status-text">${this._esc(this._runningMessage)}</span></div>`
      : "";

    if (instances.length === 0 && !this._runningMessage) {
      this.elPanel.innerHTML = `
        <div class="empty-analysis-hint">
          <h3>Panel Hasil Statistik</h3>
          <p>Pilih modul analisis dari Ribbon, masukkan variabel di panel kiri, lalu tekan <strong>Run Analysis</strong>. Output tabel APA dan grafik akan menumpuk rapi di sini.</p>
        </div>
      `;
      return;
    }

    const topbarHtml =
      instances.length > 0
        ? `
          <div class="results-topbar">
            <span class="results-topbar-title">Hasil Analisis (${instances.length})</span>
            <div class="results-topbar-actions">
              <button id="btn-res-export-word-all" class="rc-btn" type="button">Export Semua Word (.doc)</button>
              <button id="btn-res-export-xlsx-all" class="rc-btn" type="button">Export Semua Excel (.xlsx)</button>
              <button id="btn-res-clear-all" class="rc-btn danger" type="button">Bersihkan Semua</button>
            </div>
          </div>
        `
        : "";

    const cardsHtml = instances
      .map((inst) => this._renderInstanceCard(inst, inst.instanceId === activeId))
      .join("");

    this.elPanel.innerHTML = `${topbarHtml}${statusHtml}${cardsHtml}`;
    this._bindEvents();
    this.elPanel.scrollTop = prevScrollTop;
  }

  _renderInstanceCard(inst, isActive) {
    const out = inst.outputJson || {};
    const metaParts = [];
    if (out.meta?.nUsed !== undefined) metaParts.push(`N = ${out.meta.nUsed}`);
    if (out.meta?.nExcluded > 0) metaParts.push(`Excluded = ${out.meta.nExcluded}`);
    if (out.meta?.computeTimeMs !== undefined) metaParts.push(`${out.meta.computeTimeMs} ms`);
    const metaLine = [out.subtitle, metaParts.join(" · ")].filter(Boolean).join(" — ");

    const blocksHtml = (out.blocks || [])
      .map((block, bIdx) => this._renderBlock(inst.instanceId, block, bIdx))
      .join("");

    return `
      <article class="result-card ${isActive ? "active-card" : ""}" data-instance-id="${inst.instanceId}">
        <header class="result-card-header">
          <div class="result-card-meta">
            <h3 class="result-card-title">${this._esc(out.title || inst.moduleName)}</h3>
            <span class="result-card-sub">${this._esc(metaLine)}</span>
          </div>
          <div class="result-card-actions">
            <button class="rc-btn" type="button" data-act-edit="${inst.instanceId}">Edit Config</button>
            <button class="rc-btn" type="button" data-act-word="${inst.instanceId}">Word</button>
            <button class="rc-btn" type="button" data-act-xlsx="${inst.instanceId}">Excel</button>
            <button class="rc-btn" type="button" data-act-toggle="${inst.instanceId}">${inst.isCollapsed ? "Buka" : "Lipat"}</button>
            <button class="rc-btn danger" type="button" data-act-delete="${inst.instanceId}">Hapus</button>
          </div>
        </header>
        <div class="result-card-body ${inst.isCollapsed ? "collapsed" : ""}">
          ${blocksHtml}
        </div>
      </article>
    `;
  }

  _renderBlock(instanceId, block, blockIdx) {
    if (block.type === "table") {
      return this._renderTableBlock(instanceId, block, blockIdx);
    }
    if (block.type === "matrix") {
      return this._renderMatrixBlock(instanceId, block, blockIdx);
    }
    if (block.type === "chart") {
      return this._renderChartBlock(instanceId, block, blockIdx);
    }
    if (block.type === "notice") {
      const level = block.level || "info";
      return `<div class="apa-notice ${level}">${this._esc(block.message)}</div>`;
    }
    return "";
  }

  _renderTableBlock(instanceId, block, blockIdx) {
    const cols = block.columns || [];
    const ths = cols
      .map((c) => {
        const align = c.align || (c.format === "text" ? "left" : "right");
        return `<th class="align-${align}">${this._esc(c.label)}</th>`;
      })
      .join("");

    const trs = (block.rows || [])
      .map((row) => {
        const tds = cols
          .map((c) => {
            const align = c.align || (c.format === "text" ? "left" : "right");
            const text = formatCellValue(row[c.key], c);
            return `<td class="align-${align}">${this._esc(text)}</td>`;
          })
          .join("");
        return `<tr>${tds}</tr>`;
      })
      .join("");

    const footnotes = (block.footnotes || [])
      .map((fn) => `<p class="apa-footnotes">${this._esc(fn)}</p>`)
      .join("");

    return `
      <section class="apa-block">
        <div class="apa-block-head">
          <h4 class="apa-table-title">${this._esc(block.title || "Table")}</h4>
          <button class="rc-btn" type="button" data-copy-inst="${instanceId}" data-copy-block="${blockIdx}">Copy APA</button>
        </div>
        <div class="apa-table-scroll">
          <table class="apa-table">
            <thead><tr>${ths}</tr></thead>
            <tbody>${trs}</tbody>
          </table>
        </div>
        ${footnotes}
      </section>
    `;
  }

  _renderMatrixBlock(instanceId, block, blockIdx) {
    const dec = Number.isInteger(block.decimals) ? block.decimals : 3;
    const headers = ["", ...(block.headers || [])];
    const ths = headers
      .map((h, i) => `<th class="align-${i === 0 ? "left" : "right"}">${this._esc(h)}</th>`)
      .join("");

    const trs = (block.rows || [])
      .map((row) => {
        const tds = row
          .map((cell, i) => {
            const align = i === 0 ? "left" : "right";
            const text =
              i === 0
                ? String(cell ?? "")
                : formatCellValue(cell, { format: "number", decimals: dec });
            return `<td class="align-${align}">${this._esc(text)}</td>`;
          })
          .join("");
        return `<tr>${tds}</tr>`;
      })
      .join("");

    const footnotes = (block.footnotes || [])
      .map((fn) => `<p class="apa-footnotes">${this._esc(fn)}</p>`)
      .join("");

    return `
      <section class="apa-block">
        <div class="apa-block-head">
          <h4 class="apa-table-title">${this._esc(block.title || "Matrix")}</h4>
          <button class="rc-btn" type="button" data-copy-inst="${instanceId}" data-copy-block="${blockIdx}">Copy APA</button>
        </div>
        <div class="apa-table-scroll">
          <table class="apa-table">
            <thead><tr>${ths}</tr></thead>
            <tbody>${trs}</tbody>
          </table>
        </div>
        ${footnotes}
      </section>
    `;
  }

  _renderChartBlock(instanceId, block, blockIdx) {
    const footnotes = (block.footnotes || [])
      .map((fn) => `<p class="apa-footnotes">${this._esc(fn)}</p>`)
      .join("");

    return `
      <section class="apa-block">
        <div class="apa-block-head">
          <h4 class="apa-table-title">${this._esc(block.title || "Plot")}</h4>
          <div style="display:flex;gap:5px;">
            <button class="rc-btn" type="button" data-svg-inst="${instanceId}" data-svg-block="${blockIdx}">SVG</button>
            <button class="rc-btn" type="button" data-png-inst="${instanceId}" data-png-block="${blockIdx}">PNG</button>
          </div>
        </div>
        <div class="apa-chart-frame">
          ${block.svg || ""}
        </div>
        ${footnotes}
      </section>
    `;
  }

  _bindEvents() {
    document.getElementById("btn-res-export-word-all")?.addEventListener("click", () => {
      exportInstancesToWord(resultStore.getAll(), "SAT_All_Results.doc");
    });

    document.getElementById("btn-res-export-xlsx-all")?.addEventListener("click", () => {
      exportInstancesToExcel(resultStore.getAll(), "SAT_All_Results.xlsx");
    });

    document.getElementById("btn-res-clear-all")?.addEventListener("click", () => {
      resultStore.clear();
    });

    this.elPanel.querySelectorAll("[data-act-edit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inst = resultStore.getById(btn.dataset.actEdit);
        if (inst) {
          resultStore.setActive(inst.instanceId);
          eventBus.emit(EVENTS.RESULT_EDIT_REQUESTED, inst);
        }
      });
    });

    this.elPanel.querySelectorAll("[data-act-word]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inst = resultStore.getById(btn.dataset.actWord);
        if (inst) {
          const safe = (inst.moduleId || "result").replace(/[^a-z0-9_-]/gi, "_");
          exportInstancesToWord([inst], `SAT_${safe}.doc`);
        }
      });
    });

    this.elPanel.querySelectorAll("[data-act-xlsx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inst = resultStore.getById(btn.dataset.actXlsx);
        if (inst) {
          const safe = (inst.moduleId || "result").replace(/[^a-z0-9_-]/gi, "_");
          exportInstancesToExcel([inst], `SAT_${safe}.xlsx`);
        }
      });
    });

    this.elPanel.querySelectorAll("[data-act-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        resultStore.toggleCollapse(btn.dataset.actToggle);
      });
    });

    this.elPanel.querySelectorAll("[data-act-delete]").forEach((btn) => {
      btn.addEventListener("click", () => {
        resultStore.remove(btn.dataset.actDelete);
      });
    });

    this.elPanel.querySelectorAll("[data-copy-inst]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inst = resultStore.getById(btn.dataset.copyInst);
        const block = inst?.outputJson?.blocks?.[Number(btn.dataset.copyBlock)];
        if (block) copyBlockToClipboard(block);
      });
    });

    this.elPanel.querySelectorAll("[data-svg-inst]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inst = resultStore.getById(btn.dataset.svgInst);
        const block = inst?.outputJson?.blocks?.[Number(btn.dataset.svgBlock)];
        if (block?.svg) {
          const safe = (block.id || "chart").replace(/[^a-z0-9_-]/gi, "_");
          downloadChartSVG(block.svg, `SAT_${safe}.svg`);
        }
      });
    });

    this.elPanel.querySelectorAll("[data-png-inst]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const inst = resultStore.getById(btn.dataset.pngInst);
        const block = inst?.outputJson?.blocks?.[Number(btn.dataset.pngBlock)];
        if (block?.svg) {
          const safe = (block.id || "chart").replace(/[^a-z0-9_-]/gi, "_");
          downloadChartPNG(block.svg, `SAT_${safe}.png`);
        }
      });
    });
  }

  _esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
}
