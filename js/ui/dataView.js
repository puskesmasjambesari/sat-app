/**
 * DataViewUI — High-Performance Editable Spreadsheet & Variable Summary (SAT v1.2).
 * Features:
 * - Virtual Scrolling (~35–45 DOM rows) + Sticky Row Number & Row Delete button
 * - On-demand single-cell inline editor (double-click; strict Numeric/String validation)
 * - Add/Delete rows, Add/Edit/Delete variables (with String->Numeric conversion checks)
 * - SPSS-style Value Labels modal editor + Data Grid toggle (Show Value Labels vs Raw Codes)
 * - Non-destructive Int32Array viewIndices projection for 3-state sorting & scoped search
 */
import { eventBus, EVENTS } from "../core/eventBus.js";
import { dataStore } from "../core/dataStore.js";

const ROW_HEIGHT = 30;
const OVERSCAN = 12;

export class DataViewUI {
  constructor() {
    this._state = null;
    this._viewIndices = new Int32Array(0);
    this._colWidths = [];
    this._activeSubTab = "grid"; // "grid" | "vars"

    // Visual projection state
    this._sortCol = null;
    this._sortDir = "none"; // "none" | "asc" | "desc"
    this._searchScope = "__ALL__";
    this._searchQuery = "";
    this._onlyMissing = false;
    this._decimalMode = "auto";
    this._showValueLabels = true;
    this._searchTimer = null;

    // Inline editor & modal states
    this._editingCell = null; // { varName, origRowIdx }
    this._popoverVarName = null;
    this._varModalMode = "add"; // "add" | "edit"
    this._varModalOldName = null;
    this._vlModalVarName = null;
    this._vlDraft = {};

    // Toolbar & subtabs
    this.elTabGrid = document.getElementById("tab-grid-view");
    this.elTabVar = document.getElementById("tab-var-view");
    this.elBtnAddRow = document.getElementById("btn-add-row");
    this.elBtnAddCol = document.getElementById("btn-add-col");
    this.elBtnToggleLabels = document.getElementById("btn-toggle-labels");
    this.elSummaryStrip = document.getElementById("data-summary-strip");
    this.elGridControls = document.getElementById("grid-controls");

    // Grid controls
    this.elFilterCol = document.getElementById("filter-col-select");
    this.elSearchInput = document.getElementById("filter-search-input");
    this.elBtnMissing = document.getElementById("btn-filter-missing");
    this.elDecimalSelect = document.getElementById("decimal-select");
    this.elBtnReset = document.getElementById("btn-reset-view");

    // Banner & Grid
    this.elFilterBanner = document.getElementById("filter-banner");
    this.elFilterBannerText = document.getElementById("filter-banner-text");
    this.elBtnBannerReset = document.getElementById("btn-banner-reset");
    this.elGridWrapper = document.getElementById("datagrid-wrapper");
    this.elGridViewport = document.getElementById("grid-viewport");
    this.elGridHeader = document.getElementById("grid-header");
    this.elGridSpacer = document.getElementById("grid-spacer");
    this.elGridRows = document.getElementById("grid-rows");

    // Variable Summary
    this.elVarWrapper = document.getElementById("varsummary-wrapper");
    this.elVarTbody = document.getElementById("varsummary-tbody");

    // Scale Popover
    this.elScalePopover = document.getElementById("scale-popover");

    // Add/Edit Variable Modal
    this.elModalVar = document.getElementById("modal-variable");
    this.elModalVarTitle = document.getElementById("modal-variable-title");
    this.elVarNameInput = document.getElementById("var-modal-name");
    this.elVarTypeSelect = document.getElementById("var-modal-type");
    this.elVarMeasureSelect = document.getElementById("var-modal-measure");
    this.elVarError = document.getElementById("var-modal-error");
    this.elBtnVarSave = document.getElementById("btn-var-modal-save");

    // Value Labels Modal
    this.elModalVL = document.getElementById("modal-value-labels");
    this.elVLTitle = document.getElementById("modal-vl-title");
    this.elVLDesc = document.getElementById("vl-modal-desc");
    this.elVLValInput = document.getElementById("vl-input-value");
    this.elVLLabelInput = document.getElementById("vl-input-label");
    this.elBtnVLAdd = document.getElementById("btn-vl-add");
    this.elVLError = document.getElementById("vl-modal-error");
    this.elVLList = document.getElementById("vl-list-container");
    this.elBtnVLClear = document.getElementById("btn-vl-clear");
    this.elBtnVLSave = document.getElementById("btn-vl-save");
  }

  init() {
    this._bindEvents();
    this._subscribeBus();
  }

  _bindEvents() {
    this.elTabGrid.addEventListener("click", () => this._switchSubTab("grid"));
    this.elTabVar.addEventListener("click", () => this._switchSubTab("vars"));

    // Add Row / Add Variable / Toggle Value Labels
    this.elBtnAddRow.addEventListener("click", () => {
      if (!this._state) return;
      try {
        dataStore.addRow();
        this._switchSubTab("grid");
        requestAnimationFrame(() => {
          this.elGridViewport.scrollTop = this.elGridViewport.scrollHeight;
        });
        eventBus.emit(EVENTS.TOAST, { type: "success", message: "New row appended." });
      } catch (err) {
        eventBus.emit(EVENTS.TOAST, { type: "error", message: err.message });
      }
    });

    this.elBtnAddCol.addEventListener("click", () => {
      if (!this._state) return;
      this._openVariableModal("add");
    });

    this.elBtnToggleLabels.addEventListener("click", () => {
      this._showValueLabels = !this._showValueLabels;
      this.elBtnToggleLabels.classList.toggle("active", this._showValueLabels);
      this.elBtnToggleLabels.setAttribute("aria-pressed", String(this._showValueLabels));
      this._renderVisibleRows();
    });

    // Virtual scroll
    let rafPending = false;
    this.elGridViewport.addEventListener("scroll", () => {
      if (rafPending) return;
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        if (!this._editingCell) this._renderVisibleRows();
      });
    });

    window.addEventListener("resize", () => {
      if (this._state && this._activeSubTab === "grid" && !this._editingCell) {
        this._renderVisibleRows();
      }
    });

    // Delegated cell double-click (inline edit) & row delete button
    this.elGridRows.addEventListener("dblclick", (e) => {
      const cell = e.target.closest(".grid-cell[data-var-name]");
      if (!cell || cell.classList.contains("editing")) return;
      const varName = cell.dataset.varName;
      const origRowIdx = Number(cell.dataset.origRow);
      this._startCellEdit(cell, varName, origRowIdx);
    });

    this.elGridRows.addEventListener("click", (e) => {
      const delBtn = e.target.closest(".row-del-btn");
      if (!delBtn) return;
      e.stopPropagation();
      const origRowIdx = Number(delBtn.dataset.delRow);
      this._handleDeleteRow(origRowIdx);
    });

    // Filter & search
    this.elFilterCol.addEventListener("change", () => {
      this._searchScope = this.elFilterCol.value;
      this._rebuildProjection(false);
    });

    this.elSearchInput.addEventListener("input", () => {
      clearTimeout(this._searchTimer);
      this._searchTimer = setTimeout(() => {
        this._searchQuery = this.elSearchInput.value.trim().toLowerCase();
        this._rebuildProjection(false);
      }, 250);
    });

    this.elBtnMissing.addEventListener("click", () => {
      this._onlyMissing = !this._onlyMissing;
      this.elBtnMissing.classList.toggle("active", this._onlyMissing);
      this.elBtnMissing.setAttribute("aria-pressed", String(this._onlyMissing));
      this._rebuildProjection(false);
    });

    this.elDecimalSelect.addEventListener("change", () => {
      this._decimalMode = this.elDecimalSelect.value;
      this._renderVisibleRows();
    });

    const handleReset = () => this._resetViewState();
    this.elBtnReset.addEventListener("click", handleReset);
    this.elBtnBannerReset.addEventListener("click", handleReset);

    // Measure popover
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

    // Add/Edit Variable Modal events
    this.elVarTypeSelect.addEventListener("change", () => this._syncVarModalMeasureRule());
    this.elBtnVarSave.addEventListener("click", () => this._handleSaveVariableModal());
    this.elVarNameInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") this._handleSaveVariableModal();
    });
    this.elModalVar.addEventListener("click", (e) => {
      if (e.target === this.elModalVar) this.elModalVar.classList.add("hidden");
    });

    // Value Labels Modal events
    this.elBtnVLAdd.addEventListener("click", () => this._handleAddValueLabelEntry());
    this.elVLLabelInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") this._handleAddValueLabelEntry();
    });
    this.elBtnVLClear.addEventListener("click", () => {
      this._vlDraft = {};
      this._renderValueLabelsDraft();
    });
    this.elBtnVLSave.addEventListener("click", () => this._handleSaveValueLabels());
    this.elModalVL.addEventListener("click", (e) => {
      if (e.target === this.elModalVL) this.elModalVL.classList.add("hidden");
    });

    document.addEventListener("click", () => this._closeScalePopover());
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") this._closeScalePopover();
    });
  }

  _subscribeBus() {
    eventBus.on(EVENTS.DATA_LOADED, (state) => {
      this._state = state;
      this._editingCell = null;
      this._resetFiltersSilent();
      this._computeColumnWidths();
      this._populateFilterColDropdown();
      this._renderSummaryStrip();
      this._renderHeader();
      this._rebuildProjection(false);
      this._renderVariableSummary();
      this._switchSubTab("grid");
    });

    eventBus.on(EVENTS.DATA_CLOSED, () => {
      this._state = null;
      this._editingCell = null;
      this._viewIndices = new Int32Array(0);
      this.elGridHeader.innerHTML = "";
      this.elGridRows.innerHTML = "";
      this.elVarTbody.innerHTML = "";
      this.elSummaryStrip.innerHTML = "";
      this._closeScalePopover();
    });

    eventBus.on(EVENTS.DATA_MUTATED, (detail) => {
      if (!this._state) return;
      this._state = dataStore.getState();

      if (detail?.type === "col-update" && this._sortCol === detail.oldName) {
        this._sortCol = detail.newName;
      } else if (detail?.type === "col-delete" && this._sortCol === detail.varName) {
        this._sortCol = null;
        this._sortDir = "none";
      }

      if (["col-add", "col-update", "col-delete", "value-labels"].includes(detail?.type)) {
        this._computeColumnWidths();
        this._populateFilterColDropdown();
        this._renderHeader();
      }

      this._renderSummaryStrip();
      this._renderVariableSummary();
      this._rebuildProjection(true);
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
    this.elBtnToggleLabels.classList.toggle("hidden", !isGrid);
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
    this._rebuildProjection(false);
  }

  _computeColumnWidths() {
    const { variables, columns, meta } = this._state;
    const sampleLimit = Math.min(meta.rowCount, 50);

    this._colWidths = variables.map((v) => {
      let maxChars = v.name.length + 5;
      const col = columns[v.name];
      for (let i = 0; i < sampleLimit; i++) {
        const val = col[i];
        if (val !== null && val !== undefined) {
          const lbl = dataStore.getValueLabel(v.name, val);
          const len = String(lbl ?? val).length;
          if (len > maxChars) maxChars = len;
        }
      }
      for (const lbl of Object.values(v.valueLabels || {})) {
        if (lbl.length > maxChars) maxChars = lbl.length;
      }
      const px = Math.round(maxChars * 8 + 26);
      return Math.max(118, Math.min(240, px));
    });
  }

  _populateFilterColDropdown() {
    const { variables } = this._state;
    const prev = this._searchScope;
    const validPrev = prev === "__ALL__" || variables.some((v) => v.name === prev);
    this._searchScope = validPrev ? prev : "__ALL__";

    this.elFilterCol.innerHTML =
      `<option value="__ALL__">All Columns</option>` +
      variables.map((v) => `<option value="${this._esc(v.name)}">${this._esc(v.name)}</option>`).join("");
    this.elFilterCol.value = this._searchScope;
  }

  _renderSummaryStrip() {
    const { rowCount, colCount, totalMissingCells, varsWithMissing } = this._state.meta;
    const totalCells = rowCount * colCount;
    const missPct = totalCells > 0 ? ((totalMissingCells / totalCells) * 100).toFixed(2) : "0.00";
    const missClass = totalMissingCells > 0 ? "summary-chip warn" : "summary-chip";

    this.elSummaryStrip.innerHTML = `
      <span class="summary-chip"><strong>${rowCount.toLocaleString("en-US")}</strong> rows × <strong>${colCount}</strong> vars</span>
      <span>|</span>
      <span class="${missClass}">Missing: ${totalMissingCells.toLocaleString("en-US")} (${missPct}% in ${varsWithMissing} var)</span>
    `;
  }

  _renderHeader() {
    if (!this._state) return;
    const { variables } = this._state;

    const cellsHtml = [
      `<div class="grid-hcell row-num-col" title="Original Case Number">#</div>`
    ];

    variables.forEach((v, idx) => {
      const width = this._colWidths[idx] || 130;
      const isSorted = this._sortCol === v.name && this._sortDir !== "none";
      const sortArrow = isSorted ? (this._sortDir === "asc" ? "▲" : "▼") : "";

      cellsHtml.push(`
        <div class="grid-hcell" style="width:${width}px" data-var-name="${this._esc(v.name)}">
          <div class="hcell-main">
            <button class="scale-trigger" type="button" data-scale-var="${this._esc(v.name)}" title="Measure: ${v.measure} (click to change)">
              <span class="measure-icon ${v.measure}"></span>
            </button>
            <span class="hcell-title" data-sort-var="${this._esc(v.name)}" title="${this._esc(v.name)} (${v.dataType === "number" ? "Numeric" : "String"} — click to sort)">${this._esc(v.name)}</span>
          </div>
          <span class="sort-indicator">${sortArrow}</span>
        </div>
      `);
    });

    this.elGridHeader.innerHTML = cellsHtml.join("");

    this.elGridHeader.querySelectorAll(".scale-trigger").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        this._openScalePopover(btn.dataset.scaleVar, btn);
      });
    });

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
    this._rebuildProjection(false);
  }

  _rebuildProjection(preserveScroll = false) {
    if (!this._state) return;
    const prevScrollTop = this.elGridViewport.scrollTop;
    const { meta, variables, columns } = this._state;
    const n = meta.rowCount;
    const varNames = variables.map((v) => v.name);

    const hasSearch = this._searchQuery.length > 0;
    const searchCols = this._searchScope === "__ALL__" ? varNames : [this._searchScope];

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
            const cName = searchCols[c];
            const val = columns[cName]?.[r];
            if (val === null || val === undefined) continue;
            if (String(val).toLowerCase().includes(this._searchQuery)) {
              found = true;
              break;
            }
            const lbl = dataStore.getValueLabel(cName, val);
            if (lbl && lbl.toLowerCase().includes(this._searchQuery)) {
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
    this.elGridViewport.scrollTop = preserveScroll ? prevScrollTop : 0;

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
        `Showing ${this._viewIndices.length.toLocaleString("en-US")} of ${this._state.meta.rowCount.toLocaleString("en-US")} rows`
      );
    }
    if (isSorted) {
      const dirLabel = this._sortDir === "asc" ? "ascending" : "descending";
      parts.push(`sorted by "${this._sortCol}" (${dirLabel})`);
    }

    this.elFilterBannerText.textContent = `${parts.join(" · ")} — Visual filter/sort only; underlying analysis dataset is unchanged.`;
    this.elFilterBanner.classList.remove("hidden");
  }

  _renderVisibleRows() {
    if (!this._state) return;

    const totalVisible = this._viewIndices.length;
    if (totalVisible === 0) {
      this.elGridRows.style.transform = "translateY(0px)";
      this.elGridRows.innerHTML = `<div class="grid-empty-state">No rows match the active search or filter criteria.</div>`;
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
    const colLabels = variables.map((v) => v.valueLabels || {});

    const rowHtmlParts = [];

    for (let i = startIdx; i < endIdx; i++) {
      const origRowIdx = this._viewIndices[i];
      const cells = [
        `<div class="grid-cell row-num-col">
          <span>${origRowIdx + 1}</span>
          <button class="row-del-btn" type="button" data-del-row="${origRowIdx}" title="Delete row ${origRowIdx + 1}">&times;</button>
        </div>`
      ];

      for (let c = 0; c < colCount; c++) {
        const varName = colNames[c];
        const safeVar = this._esc(varName);
        const width = this._colWidths[c] || 130;
        const val = columns[varName][origRowIdx];

        if (val === null || val === undefined) {
          cells.push(
            `<div class="grid-cell is-missing" style="width:${width}px" data-var-name="${safeVar}" data-orig-row="${origRowIdx}" title="Missing (double-click to edit)">NA</div>`
          );
          continue;
        }

        const key = String(val);
        const mappedLabel =
          this._showValueLabels && Object.prototype.hasOwnProperty.call(colLabels[c], key)
            ? colLabels[c][key]
            : null;

        if (mappedLabel !== null) {
          const safeLbl = this._esc(mappedLabel);
          cells.push(
            `<div class="grid-cell has-label" style="width:${width}px" data-var-name="${safeVar}" data-orig-row="${origRowIdx}" title="${safeLbl} (Raw code: ${this._esc(val)})">${safeLbl}</div>`
          );
        } else if (colIsNum[c]) {
          const formatted = this._formatNumber(val);
          cells.push(
            `<div class="grid-cell num" style="width:${width}px" data-var-name="${safeVar}" data-orig-row="${origRowIdx}" title="${val}">${formatted}</div>`
          );
        } else {
          const safeVal = this._esc(val);
          cells.push(
            `<div class="grid-cell" style="width:${width}px" data-var-name="${safeVar}" data-orig-row="${origRowIdx}" title="${safeVal}">${safeVal}</div>`
          );
        }
      }

      rowHtmlParts.push(`<div class="grid-row">${cells.join("")}</div>`);
    }

    this.elGridRows.style.transform = `translateY(${startIdx * ROW_HEIGHT}px)`;
    this.elGridRows.innerHTML = rowHtmlParts.join("");
  }

  /* ================= ON-DEMAND INLINE CELL EDITOR ================= */

  _startCellEdit(cellEl, varName, origRowIdx) {
    const variable = dataStore.getVariableByName(varName);
    if (!variable) return;

    const rawVal = this._state.columns[varName][origRowIdx];
    const initialText = rawVal === null || rawVal === undefined ? "" : String(rawVal);

    this._editingCell = { varName, origRowIdx };
    cellEl.classList.add("editing");
    cellEl.innerHTML = "";

    const input = document.createElement("input");
    input.type = "text";
    input.className = "cell-inline-input";
    input.value = initialText;
    input.placeholder = variable.dataType === "number" ? "Number or blank" : "Text or blank";
    cellEl.appendChild(input);
    input.focus();
    input.select();

    let finished = false;
    const finishEdit = (shouldCommit) => {
      if (finished) return;
      finished = true;
      this._editingCell = null;

      if (shouldCommit) {
        try {
          const changed = dataStore.updateCell(varName, origRowIdx, input.value);
          if (!changed) this._renderVisibleRows();
        } catch (err) {
          eventBus.emit(EVENTS.TOAST, { type: "error", message: err.message });
          this._renderVisibleRows();
        }
      } else {
        this._renderVisibleRows();
      }
    };

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        finishEdit(true);
      } else if (e.key === "Escape") {
        e.preventDefault();
        finishEdit(false);
      }
    });

    input.addEventListener("blur", () => finishEdit(true));
  }

  _handleDeleteRow(origRowIdx) {
    if (!this._state) return;
    const hasValues = this._state.variables.some(
      (v) => this._state.columns[v.name][origRowIdx] !== null
    );
    if (hasValues && !window.confirm(`Delete row #${origRowIdx + 1}?`)) {
      return;
    }
    try {
      dataStore.deleteRow(origRowIdx);
      eventBus.emit(EVENTS.TOAST, { type: "info", message: `Row #${origRowIdx + 1} deleted.` });
    } catch (err) {
      eventBus.emit(EVENTS.TOAST, { type: "error", message: err.message });
    }
  }

  /* ================= VARIABLE SUMMARY TAB ================= */

  _renderVariableSummary() {
    if (!this._state) return;
    const { variables } = this._state;

    this.elVarTbody.innerHTML = variables
      .map((v, idx) => {
        const missText = `${v.missingCount.toLocaleString("en-US")} (${v.missingPct.toFixed(2)}%)`;
        const missClass = v.missingCount > 0 ? "num has-missing" : "num";
        const minText = v.min !== null ? this._formatNumber(v.min) : "—";
        const maxText = v.max !== null ? this._formatNumber(v.max) : "—";
        const scaleDisabled = v.dataType === "string" ? "disabled" : "";

        const entries = Object.entries(v.valueLabels || {});
        const vlDefined = entries.length > 0;
        const vlPreview = vlDefined
          ? `${entries.length} label${entries.length > 1 ? "s" : ""} (${entries[0][0]}=${entries[0][1]}...)`
          : "None (Set...)";

        return `
          <tr>
            <td>${idx + 1}</td>
            <td><strong>${this._esc(v.name)}</strong></td>
            <td>${v.dataType === "number" ? "Numeric" : "String"}</td>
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
            <td>
              <button class="vl-trigger-btn ${vlDefined ? "defined" : ""}" type="button" data-vl-var="${this._esc(v.name)}" title="Edit SPSS-style Value Labels">
                ${this._esc(vlPreview)}
              </button>
            </td>
            <td class="num">${v.validCount.toLocaleString("en-US")}</td>
            <td class="${missClass}">${missText}</td>
            <td class="num">${v.uniqueCount.toLocaleString("en-US")}</td>
            <td class="num">${minText}</td>
            <td class="num">${maxText}</td>
            <td>
              <div class="var-actions-cell">
                <button class="rc-btn" type="button" data-edit-var="${this._esc(v.name)}">Edit</button>
                <button class="rc-btn danger" type="button" data-del-var="${this._esc(v.name)}">Delete</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    this.elVarTbody.querySelectorAll(".varsummary-select").forEach((sel) => {
      sel.addEventListener("change", () => {
        dataStore.setVariableMeasure(sel.dataset.varSelect, sel.value);
      });
    });

    this.elVarTbody.querySelectorAll("[data-vl-var]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._openValueLabelsModal(btn.dataset.vlVar);
      });
    });

    this.elVarTbody.querySelectorAll("[data-edit-var]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._openVariableModal("edit", btn.dataset.editVar);
      });
    });

    this.elVarTbody.querySelectorAll("[data-del-var]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const name = btn.dataset.delVar;
        if (!window.confirm(`Delete variable "${name}" and all of its values?`)) return;
        try {
          dataStore.deleteVariable(name);
          eventBus.emit(EVENTS.TOAST, { type: "info", message: `Variable "${name}" deleted.` });
        } catch (err) {
          eventBus.emit(EVENTS.TOAST, { type: "error", message: err.message });
        }
      });
    });
  }

  /* ================= ADD / EDIT VARIABLE MODAL ================= */

  _openVariableModal(mode, varName = null) {
    this._varModalMode = mode;
    this._varModalOldName = varName;
    this.elVarError.classList.add("hidden");

    if (mode === "edit" && varName) {
      const v = dataStore.getVariableByName(varName);
      if (!v) return;
      this.elModalVarTitle.textContent = `Edit Variable — ${v.name}`;
      this.elVarNameInput.value = v.name;
      this.elVarTypeSelect.value = v.dataType;
      this.elVarMeasureSelect.value = v.measure;
    } else {
      const nextNum = (this._state?.variables.length || 0) + 1;
      this.elModalVarTitle.textContent = "Add New Variable";
      this.elVarNameInput.value = `Var_${nextNum}`;
      this.elVarTypeSelect.value = "number";
      this.elVarMeasureSelect.value = "scale";
    }

    this._syncVarModalMeasureRule();
    this.elModalVar.classList.remove("hidden");
    this.elVarNameInput.focus();
    this.elVarNameInput.select();
  }

  _syncVarModalMeasureRule() {
    const isString = this.elVarTypeSelect.value === "string";
    const scaleOpt = this.elVarMeasureSelect.querySelector('option[value="scale"]');
    if (scaleOpt) scaleOpt.disabled = isString;
    if (isString && this.elVarMeasureSelect.value === "scale") {
      this.elVarMeasureSelect.value = "nominal";
    }
  }

  _handleSaveVariableModal() {
    const name = this.elVarNameInput.value.trim();
    const dataType = this.elVarTypeSelect.value;
    const measure = this.elVarMeasureSelect.value;

    try {
      if (this._varModalMode === "edit") {
        dataStore.updateVariable({
          oldName: this._varModalOldName,
          newName: name,
          dataType,
          measure
        });
        eventBus.emit(EVENTS.TOAST, { type: "success", message: `Variable "${name}" updated.` });
      } else {
        dataStore.addVariable({ name, dataType, measure });
        eventBus.emit(EVENTS.TOAST, { type: "success", message: `Variable "${name}" added.` });
      }
      this.elModalVar.classList.add("hidden");
    } catch (err) {
      this.elVarError.textContent = err.message;
      this.elVarError.classList.remove("hidden");
    }
  }

  /* ================= SPSS-STYLE VALUE LABELS MODAL ================= */

  _openValueLabelsModal(varName) {
    const v = dataStore.getVariableByName(varName);
    if (!v) return;

    this._vlModalVarName = varName;
    this._vlDraft = { ...(v.valueLabels || {}) };

    this.elVLTitle.textContent = `Value Labels — ${v.name}`;
    this.elVLDesc.textContent =
      v.dataType === "number"
        ? `Assign descriptive labels to numeric codes in "${v.name}" (e.g., 1 = Male, 2 = Female). Output tables will display these labels automatically.`
        : `Assign display labels to category values in string variable "${v.name}".`;

    this.elVLValInput.value = "";
    this.elVLLabelInput.value = "";
    this.elVLValInput.placeholder = v.dataType === "number" ? "Numeric code (e.g., 1)" : "Raw value";
    this.elVLError.classList.add("hidden");

    this._renderValueLabelsDraft();
    this.elModalVL.classList.remove("hidden");
    this.elVLValInput.focus();
  }

  _handleAddValueLabelEntry() {
    const v = dataStore.getVariableByName(this._vlModalVarName);
    if (!v) return;

    const rawVal = this.elVLValInput.value.trim();
    const label = this.elVLLabelInput.value.trim();
    this.elVLError.classList.add("hidden");

    if (!rawVal || !label) {
      this.elVLError.textContent = "Both Value and Label fields are required.";
      this.elVLError.classList.remove("hidden");
      return;
    }

    let key = rawVal;
    if (v.dataType === "number") {
      const num = Number(rawVal);
      if (!Number.isFinite(num)) {
        this.elVLError.textContent = `Value "${rawVal}" must be a valid number for numeric variable "${v.name}".`;
        this.elVLError.classList.remove("hidden");
        return;
      }
      key = String(num);
    }

    this._vlDraft[key] = label;
    this.elVLValInput.value = "";
    this.elVLLabelInput.value = "";
    this._renderValueLabelsDraft();
    this.elVLValInput.focus();
  }

  _renderValueLabelsDraft() {
    const entries = Object.entries(this._vlDraft).sort((a, b) =>
      a[0].localeCompare(b[0], undefined, { numeric: true })
    );

    if (entries.length === 0) {
      this.elVLList.innerHTML = `<div class="vl-empty">No value labels defined yet.</div>`;
      return;
    }

    this.elVLList.innerHTML = entries
      .map(
        ([code, lbl]) => `
          <div class="vl-row">
            <div class="vl-pair">
              <span class="vl-code">${this._esc(code)}</span>
              <span>=</span>
              <span>${this._esc(lbl)}</span>
            </div>
            <button class="rc-btn danger" type="button" data-vl-remove="${this._esc(code)}">Remove</button>
          </div>
        `
      )
      .join("");

    this.elVLList.querySelectorAll("[data-vl-remove]").forEach((btn) => {
      btn.addEventListener("click", () => {
        delete this._vlDraft[btn.dataset.vlRemove];
        this._renderValueLabelsDraft();
      });
    });
  }

  _handleSaveValueLabels() {
    try {
      dataStore.setValueLabels(this._vlModalVarName, this._vlDraft);
      this.elModalVL.classList.add("hidden");
      eventBus.emit(EVENTS.TOAST, {
        type: "success",
        message: `Value labels saved for "${this._vlModalVarName}".`
      });
    } catch (err) {
      this.elVLError.textContent = err.message;
      this.elVLError.classList.remove("hidden");
    }
  }

  /* ================= HELPERS ================= */

  _formatNumber(num) {
    if (this._decimalMode === "auto") {
      return Number.isInteger(num) ? String(num) : String(Number(num.toFixed(6)));
    }
    return num.toFixed(Number(this._decimalMode));
  }

  _openScalePopover(varName, triggerEl) {
    const variable = dataStore.getVariableByName(varName);
    if (!variable) return;

    this._popoverVarName = varName;
    const rect = triggerEl.getBoundingClientRect();
    const left = Math.min(rect.left, window.innerWidth - 220);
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
