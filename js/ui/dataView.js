/**
 * DataViewUI — Penampil Spreadsheet Performa Tinggi & Variable Summary.
 * Fitur sesuai SPEC.md v1.0 Bagian 7.2:
 * - Virtual Scrolling (~35-45 baris di DOM) + Sticky Row Number (#)
 * - Proyeksi Indeks (Int32Array viewIndices): Data asli di DataStore 100% imutable
 * - 3-State Sorting Kolom (Asc -> Desc -> Original) tanpa merusak urutan Time Series/Panel
 * - Debounced Scoped Search (250ms) + Toggle "Hanya Missing" + Banner Visual-Only
 * - Summary Strip (precomputed O(1)) & Sub-Tab Variable Summary
 * - Pengubahan Skala Pengukuran (Scale / Ordinal / Nominal) via Header Popover atau Variable Summary
 */
import { eventBus, EVENTS } from "../core/eventBus.js";
import { dataStore } from "../core/dataStore.js";

const ROW_HEIGHT = 30; // Sinkron dengan --row-height di tokens.css
const OVERSCAN = 12;

export class DataViewUI {
  constructor() {
    this._state = null;
    this._viewIndices = new Int32Array(0);
    this._colWidths = [];
    this._activeSubTab = "grid"; // "grid" | "vars"

    // State tampilan visual (tidak memodifikasi DataStore)
    this._sortCol = null;
    this._sortDir = "none"; // "none" | "asc" | "desc"
    this._searchScope = "__ALL__";
    this._searchQuery = "";
    this._onlyMissing = false;
    this._decimalMode = "auto";
    this._searchTimer = null;

    // Popover skala aktif
    this._popoverVarName = null;

    // Elemen DOM
    this.elTabGrid = document.getElementById("tab-grid-view");
    this.elTabVar = document.getElementById("tab-var-view");
    this.elSummaryStrip = document.getElementById("data-summary-strip");
    this.elGridControls = document.getElementById("grid-controls");

    this.elFilterCol = document.getElementById("filter-col-select");
    this.elSearchInput = document.getElementById("filter-search-input");
    this.elBtnMissing = document.getElementById("btn-filter-missing");
    this.elDecimalSelect = document.getElementById("decimal-select");
    this.elBtnReset = document.getElementById("btn-reset-view");

    this.elFilterBanner = document.getElementById("filter-banner");
    this.elFilterBannerText = document.getElementById("filter-banner-text");
    this.elBtnBannerReset = document.getElementById("btn-banner-reset");

    this.elGridWrapper = document.getElementById("datagrid-wrapper");
    this.elGridViewport = document.getElementById("grid-viewport");
    this.elGridHeader = document.getElementById("grid-header");
    this.elGridSpacer = document.getElementById("grid-spacer");
    this.elGridRows = document.getElementById("grid-rows");

    this.elVarWrapper = document.getElementById("varsummary-wrapper");
    this.elVarTbody = document.getElementById("varsummary-tbody");

    this.elScalePopover = document.getElementById("scale-popover");
  }

  init() {
    this._bindEvents();
    this._subscribeBus();
  }

  _bindEvents() {
    // Sub-tab Data Grid vs Variable Summary
    this.elTabGrid.addEventListener("click", () => this._switchSubTab("grid"));
    this.elTabVar.addEventListener("click", () => this._switchSubTab("vars"));

    // Virtual scroll listener (requestAnimationFrame throttled)
    let rafPending = false;
    this.elGridViewport.addEventListener("scroll", () => {
      if (rafPending) return;
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        this._renderVisibleRows();
      });
    });

    window.addEventListener("resize", () => {
      if (this._state && this._activeSubTab === "grid") {
        this._renderVisibleRows();
      }
    });

    // Filter cakupan kolom & pencarian (debounce 250ms)
    this.elFilterCol.addEventListener("change", () => {
      this._searchScope = this.elFilterCol.value;
      this._rebuildProjection();
    });

    this.elSearchInput.addEventListener("input", () => {
      clearTimeout(this._searchTimer);
      this._searchTimer = setTimeout(() => {
        this._searchQuery = this.elSearchInput.value.trim().toLowerCase();
        this._rebuildProjection();
      }, 250);
    });

    // Toggle Hanya Missing
    this.elBtnMissing.addEventListener("click", () => {
      this._onlyMissing = !this._onlyMissing;
      this.elBtnMissing.classList.toggle("active", this._onlyMissing);
      this.elBtnMissing.setAttribute("aria-pressed", String(this._onlyMissing));
      this._rebuildProjection();
    });

    // Presisi Desimal Visual
    this.elDecimalSelect.addEventListener("change", () => {
      this._decimalMode = this.elDecimalSelect.value;
      this._renderVisibleRows();
    });

    // Reset tampilan proyeksi
    const handleReset = () => this._resetViewState();
    this.elBtnReset.addEventListener("click", handleReset);
    this.elBtnBannerReset.addEventListener("click", handleReset);

    // Popover ubah skala
    this.elScalePopover.querySelectorAll(".scale-opt").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const measure = btn.dataset.measure;
        if (this._popoverVarName && measure) {
          dataStore.setVariableMeasure(this._popoverVarName, measure);
        }
        this._closeScalePopover();
      });
    });

    document.addEventListener("click", () => this._closeScalePopover());
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") this._closeScalePopover();
    });
  }

  _subscribeBus() {
    eventBus.on(EVENTS.DATA_LOADED, (state) => {
      this._state = state;
      this._resetFiltersSilent();
      this._computeColumnWidths();
      this._populateFilterColDropdown();
      this._renderSummaryStrip();
      this._renderHeader();
      this._rebuildProjection();
      this._renderVariableSummary();
      this._switchSubTab("grid");
    });

    eventBus.on(EVENTS.DATA_CLOSED, () => {
      this._state = null;
      this._viewIndices = new Int32Array(0);
      this.elGridHeader.innerHTML = "";
      this.elGridRows.innerHTML = "";
      this.elVarTbody.innerHTML = "";
      this.elSummaryStrip.innerHTML = "";
      this._closeScalePopover();
    });

    eventBus.on(EVENTS.VARIABLE_MEASURE_CHANGED, () => {
      if (!this._state) return;
      this._renderHeader();
      this._renderVariableSummary();
    });
  }

  _switchSubTab(tab) {
    this._activeSubTab = tab;
    const isGrid = tab === "grid";

    this.elTabGrid.classList.toggle("active", isGrid);
    this.elTabGrid.setAttribute("aria-selected", String(isGrid));
    this.elTabVar.classList.toggle("active", !isGrid);
    this.elTabVar.setAttribute("aria-selected", String(!isGrid));

    this.elGridWrapper.classList.toggle("hidden", !isGrid);
    this.elGridControls.classList.toggle("hidden", !isGrid);
    this.elVarWrapper.classList.toggle("hidden", isGrid);

    if (isGrid && this._state) {
      this._updateFilterBanner();
      this._renderVisibleRows();
    } else {
      this.elFilterBanner.classList.add("hidden");
    }
  }

  _resetFiltersSilent() {
    this._sortCol = null;
    this._sortDir = "none";
    this._searchScope = "__ALL__";
    this._searchQuery = "";
    this._onlyMissing = false;

    this.elFilterCol.value = "__ALL__";
    this.elSearchInput.value = "";
    this.elBtnMissing.classList.remove("active");
    this.elBtnMissing.setAttribute("aria-pressed", "false");
    this.elGridViewport.scrollTop = 0;
    this.elGridViewport.scrollLeft = 0;
  }

  _resetViewState() {
    if (!this._state) return;
    this._resetFiltersSilent();
    this._renderHeader();
    this._rebuildProjection();
  }

  /**
   * Menghitung lebar kolom konsisten antara header dan sel agar selalu sejajar.
   */
  _computeColumnWidths() {
    const { variables, columns, meta } = this._state;
    const sampleLimit = Math.min(meta.rowCount, 50);

    this._colWidths = variables.map((v) => {
      let maxChars = v.name.length + 5; // Ruang untuk ikon skala & sort
      const col = columns[v.name];
      for (let i = 0; i < sampleLimit; i++) {
        const val = col[i];
        if (val !== null && val !== undefined) {
          const len = String(val).length;
          if (len > maxChars) maxChars = len;
        }
      }
      const px = Math.round(maxChars * 8 + 26);
      return Math.max(118, Math.min(230, px));
    });
  }

  _populateFilterColDropdown() {
    const { variables } = this._state;
    this.elFilterCol.innerHTML =
      `<option value="__ALL__">Semua Kolom</option>` +
      variables.map((v) => `<option value="${this._esc(v.name)}">${this._esc(v.name)}</option>`).join("");
  }

  _renderSummaryStrip() {
    const { rowCount, colCount, totalMissingCells, varsWithMissing } = this._state.meta;
    const totalCells = rowCount * colCount;
    const missPct = totalCells > 0 ? ((totalMissingCells / totalCells) * 100).toFixed(2) : "0.00";

    const missClass = totalMissingCells > 0 ? "summary-chip warn" : "summary-chip";
    this.elSummaryStrip.innerHTML = `
      <span class="summary-chip"><strong>${rowCount.toLocaleString("id-ID")}</strong> baris × <strong>${colCount}</strong> variabel</span>
      <span>|</span>
      <span class="${missClass}">Missing: ${totalMissingCells.toLocaleString("id-ID")} sel (${missPct}% pada ${varsWithMissing} var)</span>
    `;
  }

  _renderHeader() {
    if (!this._state) return;
    const { variables } = this._state;

    const cellsHtml = [
      `<div class="grid-hcell row-num-col" title="Nomor Kasus Asli">#</div>`
    ];

    variables.forEach((v, idx) => {
      const width = this._colWidths[idx] || 130;
      const isSorted = this._sortCol === v.name && this._sortDir !== "none";
      const sortArrow = isSorted ? (this._sortDir === "asc" ? "▲" : "▼") : "";

      cellsHtml.push(`
        <div class="grid-hcell" style="width:${width}px" data-var-name="${this._esc(v.name)}">
          <div class="hcell-main">
            <button class="scale-trigger" type="button" data-scale-var="${this._esc(v.name)}" title="Skala: ${v.measure} (klik untuk ubah)">
              <span class="measure-icon ${v.measure}"></span>
            </button>
            <span class="hcell-title" data-sort-var="${this._esc(v.name)}" title="${this._esc(v.name)} (klik untuk urutkan)">${this._esc(v.name)}</span>
          </div>
          <span class="sort-indicator">${sortArrow}</span>
        </div>
      `);
    });

    this.elGridHeader.innerHTML = cellsHtml.join("");

    // Event klik ikon skala
    this.elGridHeader.querySelectorAll(".scale-trigger").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        this._openScalePopover(btn.dataset.scaleVar, btn);
      });
    });

    // Event klik judul kolom untuk 3-state sorting
    this.elGridHeader.querySelectorAll(".hcell-title").forEach((titleEl) => {
      titleEl.addEventListener("click", () => {
        this._toggleSort(titleEl.dataset.sortVar);
      });
    });
  }

  _toggleSort(varName) {
    if (this._sortCol !== varName) {
      this._sortCol = varName;
      this._sortDir = "asc";
    } else if (this._sortDir === "asc") {
      this._sortDir = "desc";
    } else {
      this._sortCol = null;
      this._sortDir = "none";
    }
    this._renderHeader();
    this._rebuildProjection();
  }

  /**
   * Membangun ulang Int32Array viewIndices sesuai filter & sorting aktif.
   */
  _rebuildProjection() {
    if (!this._state) return;
    const { meta, variables, columns } = this._state;
    const n = meta.rowCount;
    const varNames = variables.map((v) => v.name);

    const hasSearch = this._searchQuery.length > 0;
    const searchCols =
      this._searchScope === "__ALL__" ? varNames : [this._searchScope];

    // 1. Filtering
    let matched;
    if (!this._onlyMissing && !hasSearch) {
      matched = new Int32Array(n);
      for (let i = 0; i < n; i++) matched[i] = i;
    } else {
      const temp = [];
      for (let r = 0; r < n; r++) {
        if (this._onlyMissing) {
          let rowHasNull = false;
          for (let c = 0; c < varNames.length; c++) {
            if (columns[varNames[c]][r] === null) {
              rowHasNull = true;
              break;
            }
          }
          if (!rowHasNull) continue;
        }

        if (hasSearch) {
          let found = false;
          for (let c = 0; c < searchCols.length; c++) {
            const val = columns[searchCols[c]][r];
            if (val !== null && String(val).toLowerCase().includes(this._searchQuery)) {
              found = true;
              break;
            }
          }
          if (!found) continue;
        }
        temp.push(r);
      }
      matched = Int32Array.from(temp);
    }

    // 2. Sorting pada array indeks proyeksi (missing values selalu di bawah)
    if (this._sortCol && this._sortDir !== "none" && matched.length > 1) {
      const colData = columns[this._sortCol];
      const varMeta = dataStore.getVariableByName(this._sortCol);
      const isNum = varMeta?.dataType === "number";
      const dir = this._sortDir === "asc" ? 1 : -1;

      matched.sort((idxA, idxB) => {
        const a = colData[idxA];
        const b = colData[idxB];
        if (a === null && b === null) return idxA - idxB;
        if (a === null) return 1;
        if (b === null) return -1;

        if (isNum) {
          return a === b ? idxA - idxB : (a - b) * dir;
        }
        const cmp = String(a).localeCompare(String(b), undefined, { numeric: true });
        return cmp === 0 ? idxA - idxB : cmp * dir;
      });
    }

    this._viewIndices = matched;
    this.elGridSpacer.style.height = `${matched.length * ROW_HEIGHT}px`;
    this.elGridViewport.scrollTop = 0;

    this._updateFilterBanner();
    this._renderVisibleRows();
  }

  _updateFilterBanner() {
    if (!this._state || this._activeSubTab !== "grid") return;
    const isFiltered = this._onlyMissing || this._searchQuery.length > 0;
    const isSorted = this._sortCol !== null && this._sortDir !== "none";
    const isModified = isFiltered || isSorted;

    this.elBtnReset.classList.toggle("hidden", !isModified);

    if (!isModified) {
      this.elFilterBanner.classList.add("hidden");
      return;
    }

    const parts = [];
    if (isFiltered) {
      parts.push(
        `Menampilkan ${this._viewIndices.length.toLocaleString("id-ID")} dari ${this._state.meta.rowCount.toLocaleString("id-ID")} baris`
      );
    }
    if (isSorted) {
      const dirLabel = this._sortDir === "asc" ? "naik (A-Z / kecil-besar)" : "turun (Z-A / besar-kecil)";
      parts.push(`diurutkan menurut "${this._sortCol}" (${dirLabel})`);
    }

    this.elFilterBannerText.textContent = `${parts.join(" · ")} — Perubahan tampilan bersifat visual saja dan tidak mengubah data analisis.`;
    this.elFilterBanner.classList.remove("hidden");
  }

  /**
   * Merender hanya baris yang masuk ke viewport + buffer overscan.
   */
  _renderVisibleRows() {
    if (!this._state) return;

    const totalVisible = this._viewIndices.length;
    if (totalVisible === 0) {
      this.elGridRows.style.transform = "translateY(0px)";
      this.elGridRows.innerHTML = `<div class="grid-empty-state">Tidak ada baris yang cocok dengan kriteria pencarian atau filter saat ini.</div>`;
      return;
    }

    const scrollTop = this.elGridViewport.scrollTop;
    const viewportHeight = this.elGridViewport.clientHeight || 500;

    const startIdx = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN);
    const endIdx = Math.min(
      totalVisible,
      Math.ceil((scrollTop + viewportHeight) / ROW_HEIGHT) + OVERSCAN
    );

    const { variables, columns } = this._state;
    const colCount = variables.length;
    const colNames = variables.map((v) => v.name);
    const colIsNum = variables.map((v) => v.dataType === "number");

    const rowHtmlParts = [];

    for (let i = startIdx; i < endIdx; i++) {
      const origRowIdx = this._viewIndices[i];
      const cells = [`<div class="grid-cell row-num-col">${origRowIdx + 1}</div>`];

      for (let c = 0; c < colCount; c++) {
        const width = this._colWidths[c] || 130;
        const val = columns[colNames[c]][origRowIdx];

        if (val === null || val === undefined) {
          cells.push(`<div class="grid-cell is-missing" style="width:${width}px">NA</div>`);
        } else if (colIsNum[c]) {
          const formatted = this._formatNumber(val);
          cells.push(`<div class="grid-cell num" style="width:${width}px" title="${val}">${formatted}</div>`);
        } else {
          const safe = this._esc(val);
          cells.push(`<div class="grid-cell" style="width:${width}px" title="${safe}">${safe}</div>`);
        }
      }

      rowHtmlParts.push(`<div class="grid-row">${cells.join("")}</div>`);
    }

    this.elGridRows.style.transform = `translateY(${startIdx * ROW_HEIGHT}px)`;
    this.elGridRows.innerHTML = rowHtmlParts.join("");
  }

  _formatNumber(num) {
    if (this._decimalMode === "auto") {
      return Number.isInteger(num) ? String(num) : String(Number(num.toFixed(6)));
    }
    const dec = Number(this._decimalMode);
    return num.toFixed(dec);
  }

  /**
   * Merender sub-tab Variable Summary (daftar vertikal metadata seluruh variabel).
   */
  _renderVariableSummary() {
    if (!this._state) return;
    const { variables } = this._state;

    this.elVarTbody.innerHTML = variables
      .map((v, idx) => {
        const missText = `${v.missingCount.toLocaleString("id-ID")} (${v.missingPct.toFixed(2)}%)`;
        const missClass = v.missingCount > 0 ? "num has-missing" : "num";
        const minText = v.min !== null ? this._formatNumber(v.min) : "—";
        const maxText = v.max !== null ? this._formatNumber(v.max) : "—";
        const scaleDisabled = v.dataType === "string" ? "disabled" : "";

        return `
          <tr>
            <td>${idx + 1}</td>
            <td><strong>${this._esc(v.name)}</strong></td>
            <td>
              <div style="display:flex;align-items:center;gap:6px;">
                <span class="measure-icon ${v.measure}"></span>
                <select class="varsummary-select" data-var-select="${this._esc(v.name)}">
                  <option value="scale" ${v.measure === "scale" ? "selected" : ""} ${scaleDisabled}>Scale</option>
                  <option value="ordinal" ${v.measure === "ordinal" ? "selected" : ""}>Ordinal</option>
                  <option value="nominal" ${v.measure === "nominal" ? "selected" : ""}>Nominal</option>
                </select>
              </div>
            </td>
            <td>${v.dataType === "number" ? "Numeric" : "String"}</td>
            <td class="num">${v.validCount.toLocaleString("id-ID")}</td>
            <td class="${missClass}">${missText}</td>
            <td class="num">${v.uniqueCount.toLocaleString("id-ID")}</td>
            <td class="num">${minText}</td>
            <td class="num">${maxText}</td>
          </tr>
        `;
      })
      .join("");

    this.elVarTbody.querySelectorAll(".varsummary-select").forEach((sel) => {
      sel.addEventListener("change", () => {
        dataStore.setVariableMeasure(sel.dataset.varSelect, sel.value);
      });
    });
  }

  _openScalePopover(varName, triggerEl) {
    const variable = dataStore.getVariableByName(varName);
    if (!variable) return;

    this._popoverVarName = varName;
    const rect = triggerEl.getBoundingClientRect();
    const left = Math.min(rect.left, window.innerWidth - 215);
    const top = Math.min(rect.bottom + 4, window.innerHeight - 150);

    this.elScalePopover.style.left = `${Math.max(8, left)}px`;
    this.elScalePopover.style.top = `${Math.max(8, top)}px`;

    this.elScalePopover.querySelectorAll(".scale-opt").forEach((btn) => {
      const m = btn.dataset.measure;
      btn.classList.toggle("selected", m === variable.measure);
      btn.disabled = variable.dataType === "string" && m === "scale";
    });

    this.elScalePopover.classList.remove("hidden");
  }

  _closeScalePopover() {
    this._popoverVarName = null;
    this.elScalePopover.classList.add("hidden");
  }

  _esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
}
