/**
 * Ribbon & Shell Controller — SAT v1.2 (100% English UI)
 * Handles Top Bar, File Menu, New Blank Dataset modal, Analysis Ribbon,
 * Welcome Dropzone, Data Library modal, Excel Sheet Picker, and Toast notifications.
 */
import { eventBus, EVENTS } from "../core/eventBus.js";
import { dataStore } from "../core/dataStore.js";
import { registry } from "../core/registry.js";

export class RibbonUI {
  constructor() {
    this._presets = [];
    this._activeRibbonCatId = null;

    this.elFileBtn = document.getElementById("btn-file-menu");
    this.elFileDropdown = document.getElementById("file-dropdown");
    this.elActNewData = document.getElementById("act-new-data");
    this.elActOpenFile = document.getElementById("act-open-file");
    this.elActOpenPresets = document.getElementById("act-open-presets");
    this.elActExportCsv = document.getElementById("act-export-csv");
    this.elActExportAllWord = document.getElementById("act-export-all-word");
    this.elActExportAllExcel = document.getElementById("act-export-all-excel");
    this.elActCloseData = document.getElementById("act-close-data");
    this.elHiddenFileInput = document.getElementById("hidden-file-input");

    this.elDatasetBadge = document.getElementById("dataset-badge");
    this.elDatasetBadgeText = document.getElementById("dataset-badge-text");

    this.elBtnViewData = document.getElementById("btn-view-data");
    this.elBtnViewAnalysis = document.getElementById("btn-view-analysis");

    this.elRibbonTrack = document.getElementById("ribbon-categories");
    this.elRibbonDropdown = document.getElementById("ribbon-dropdown");

    this.elDropzone = document.getElementById("welcome-dropzone");
    this.elBtnWelcomeBrowse = document.getElementById("btn-welcome-browse");
    this.elBtnWelcomeNew = document.getElementById("btn-welcome-new");
    this.elWelcomePresetList = document.getElementById("welcome-preset-list");

    this.elModalPresets = document.getElementById("modal-presets");
    this.elModalPresetList = document.getElementById("modal-preset-list");

    this.elModalNewData = document.getElementById("modal-new-data");
    this.elNewDsName = document.getElementById("new-ds-name");
    this.elNewDsRows = document.getElementById("new-ds-rows");
    this.elNewDsCols = document.getElementById("new-ds-cols");
    this.elBtnConfirmNewData = document.getElementById("btn-confirm-new-data");

    this.elModalSheet = document.getElementById("modal-sheet-picker");
    this.elSheetDesc = document.getElementById("sheet-picker-desc");
    this.elSheetList = document.getElementById("sheet-picker-list");
    this.elBtnSheetClose = document.getElementById("btn-sheet-close");
    this.elBtnSheetCancel = document.getElementById("btn-sheet-cancel");
    this.elBtnSheetConfirm = document.getElementById("btn-sheet-confirm");

    this.elToastContainer = document.getElementById("toast-container");
  }

  async init() {
    this._renderRibbonCategories();
    this._bindEvents();
    this._subscribeBus();
    await this._loadPresetManifest();
  }

  _renderRibbonCategories() {
    const categories = registry.getCategories();
    const hasData = dataStore.hasData();

    this.elRibbonTrack.innerHTML = categories
      .map((cat) => {
        const disabledAttr = cat.requiresData !== false && !hasData ? "disabled" : "";
        return `
          <button class="ribbon-btn" type="button" data-cat-id="${cat.id}" ${disabledAttr}>
            ${cat.icon}
            <span>${cat.label}</span>
          </button>
        `;
      })
      .join("");
  }

  _syncRibbonAvailability() {
    const hasData = dataStore.hasData();
    this.elRibbonTrack.querySelectorAll(".ribbon-btn").forEach((btn) => {
      const cat = registry.getCategory(btn.dataset.catId);
      btn.disabled = cat?.requiresData !== false && !hasData;
    });
  }

  _updateDatasetBadge(meta) {
    if (!meta) {
      this.elDatasetBadge.classList.add("empty");
      this.elDatasetBadgeText.textContent = "No dataset loaded";
      return;
    }
    const sheetLabel = meta.sheetName ? ` [${meta.sheetName}]` : "";
    this.elDatasetBadge.classList.remove("empty");
    this.elDatasetBadgeText.textContent = `${meta.name}${sheetLabel} — ${meta.rowCount.toLocaleString("en-US")} × ${meta.colCount}`;
  }

  _bindEvents() {
    this.elFileBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this._closeRibbonDropdown();
      const willOpen = this.elFileDropdown.classList.contains("hidden");
      this.elFileDropdown.classList.toggle("hidden", !willOpen);
      this.elFileBtn.setAttribute("aria-expanded", String(willOpen));
    });

    const openNewDataModal = (e) => {
      e?.stopPropagation();
      this._closeFileDropdown();
      this.elModalNewData.classList.remove("hidden");
      this.elNewDsName.focus();
      this.elNewDsName.select();
    };

    this.elActNewData?.addEventListener("click", openNewDataModal);
    this.elBtnWelcomeNew?.addEventListener("click", openNewDataModal);

    this.elBtnConfirmNewData?.addEventListener("click", () => {
      const name = this.elNewDsName.value.trim() || "Untitled_Dataset";
      const rows = Number(this.elNewDsRows.value) || 20;
      const cols = Number(this.elNewDsCols.value) || 5;
      this.elModalNewData.classList.add("hidden");
      dataStore.createEmptyDataset({ name, rows, cols });
      this.showToast(`Blank dataset "${name}" created (${rows} × ${cols}).`, "success");
    });

    this.elModalNewData?.addEventListener("click", (e) => {
      if (e.target === this.elModalNewData) this.elModalNewData.classList.add("hidden");
    });

    this.elActOpenFile.addEventListener("click", () => {
      this._closeFileDropdown();
      this.elHiddenFileInput.value = "";
      this.elHiddenFileInput.click();
    });

    this.elActOpenPresets.addEventListener("click", () => {
      this._closeFileDropdown();
      this.elModalPresets.classList.remove("hidden");
    });

    this.elActExportCsv.addEventListener("click", () => {
      this._closeFileDropdown();
      this._downloadActiveDataAsCSV();
    });

    this.elActExportAllWord?.addEventListener("click", () => {
      this._closeFileDropdown();
      eventBus.emit(EVENTS.EXPORT_ALL_REQUESTED, { format: "word" });
    });

    this.elActExportAllExcel?.addEventListener("click", () => {
      this._closeFileDropdown();
      eventBus.emit(EVENTS.EXPORT_ALL_REQUESTED, { format: "excel" });
    });

    this.elActCloseData.addEventListener("click", () => {
      this._closeFileDropdown();
      dataStore.clear();
      this.showToast("Active dataset closed.", "info");
    });

    this.elHiddenFileInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) this._handleFileUpload(file);
    });

    this.elBtnWelcomeBrowse.addEventListener("click", (e) => {
      e.stopPropagation();
      this.elHiddenFileInput.value = "";
      this.elHiddenFileInput.click();
    });

    this.elDropzone.addEventListener("click", () => {
      this.elHiddenFileInput.value = "";
      this.elHiddenFileInput.click();
    });

    this.elDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        this.elHiddenFileInput.click();
      }
    });

    ["dragenter", "dragover"].forEach((evt) => {
      this.elDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        this.elDropzone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      this.elDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        this.elDropzone.classList.remove("drag-over");
      });
    });

    this.elDropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) this._handleFileUpload(file);
    });

    this.elBtnViewData.addEventListener("click", () => {
      eventBus.emit(EVENTS.VIEW_CHANGED, "data");
    });

    this.elBtnViewAnalysis.addEventListener("click", () => {
      eventBus.emit(EVENTS.VIEW_CHANGED, "analysis");
    });

    this.elRibbonTrack.addEventListener("click", (e) => {
      const btn = e.target.closest(".ribbon-btn");
      if (!btn || btn.disabled) return;
      e.stopPropagation();
      this._closeFileDropdown();

      const catId = btn.dataset.catId;
      if (this._activeRibbonCatId === catId) {
        this._closeRibbonDropdown();
      } else {
        this._openRibbonDropdown(catId, btn);
      }
    });

    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.closeModal;
        document.getElementById(id)?.classList.add("hidden");
      });
    });

    this.elModalPresets.addEventListener("click", (e) => {
      if (e.target === this.elModalPresets) {
        this.elModalPresets.classList.add("hidden");
      }
    });

    document.addEventListener("click", () => {
      this._closeFileDropdown();
      this._closeRibbonDropdown();
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        this._closeFileDropdown();
        this._closeRibbonDropdown();
        ["modal-presets", "modal-new-data", "modal-variable", "modal-value-labels"].forEach((id) => {
          document.getElementById(id)?.classList.add("hidden");
        });
      }
    });
  }

  _subscribeBus() {
    eventBus.on(EVENTS.DATA_LOADED, (state) => {
      this._updateDatasetBadge(state.meta);
      this.elBtnViewData.disabled = false;
      this.elBtnViewAnalysis.disabled = false;
      this.elActExportCsv.disabled = false;
      this.elActCloseData.disabled = false;
      this._syncRibbonAvailability();
    });

    eventBus.on(EVENTS.DATA_MUTATED, () => {
      this._updateDatasetBadge(dataStore.getMeta());
    });

    eventBus.on(EVENTS.DATA_CLOSED, () => {
      this._updateDatasetBadge(null);
      this.elBtnViewData.disabled = true;
      this.elBtnViewAnalysis.disabled = true;
      this.elActExportCsv.disabled = true;
      this.elActCloseData.disabled = true;
      this._closeRibbonDropdown();
      this._syncRibbonAvailability();
    });

    eventBus.on(EVENTS.VIEW_CHANGED, (view) => {
      const isData = view === "data";
      this.elBtnViewData.classList.toggle("active", isData);
      this.elBtnViewData.setAttribute("aria-selected", String(isData));
      this.elBtnViewAnalysis.classList.toggle("active", !isData);
      this.elBtnViewAnalysis.setAttribute("aria-selected", String(!isData));
    });

    eventBus.on(EVENTS.RESULTS_UPDATED, ({ instances }) => {
      const hasRes = Array.isArray(instances) && instances.length > 0;
      if (this.elActExportAllWord) this.elActExportAllWord.disabled = !hasRes;
      if (this.elActExportAllExcel) this.elActExportAllExcel.disabled = !hasRes;
    });

    eventBus.on(EVENTS.TOAST, ({ message, type = "info" }) => {
      this.showToast(message, type);
    });
  }

  async _loadPresetManifest() {
    try {
      const url = new URL("../../data/presets/manifest.json", import.meta.url);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = await res.json();
      this._presets = Array.isArray(json.presets) ? json.presets : [];
      this._renderPresetLists();
    } catch (err) {
      const errHtml = `<div class="preset-loading">Failed to load preset list. Ensure SAT is served via an HTTP server (not file://).</div>`;
      this.elWelcomePresetList.innerHTML = errHtml;
      this.elModalPresetList.innerHTML = errHtml;
      console.error("[RibbonUI] Failed to load preset manifest:", err);
    }
  }

  _renderPresetLists() {
    const html =
      this._presets.length === 0
        ? `<div class="preset-loading">No preset datasets available.</div>`
        : this._presets
            .map(
              (p) => `
                <button class="preset-card" type="button" data-preset-id="${p.id}">
                  <div class="preset-card-top">
                    <span class="preset-title">${this._esc(p.name)}</span>
                    <span class="preset-meta">${p.rows} × ${p.cols}</span>
                  </div>
                  <p class="preset-desc">${this._esc(p.description)}</p>
                  <div class="preset-tags">
                    ${(p.tags || []).map((t) => `<span class="preset-tag">${this._esc(t)}</span>`).join("")}
                  </div>
                </button>
              `
            )
            .join("");

    this.elWelcomePresetList.innerHTML = html;
    this.elModalPresetList.innerHTML = html;

    [this.elWelcomePresetList, this.elModalPresetList].forEach((container) => {
      container.querySelectorAll(".preset-card").forEach((card) => {
        card.addEventListener("click", () => {
          const preset = this._presets.find((p) => p.id === card.dataset.presetId);
          if (preset) this._handlePresetSelect(preset);
        });
      });
    });
  }

  async _handlePresetSelect(preset) {
    try {
      this.elModalPresets.classList.add("hidden");
      await dataStore.loadPreset(preset);
      this.showToast(`Preset "${preset.name}" loaded.`, "success");
    } catch (err) {
      this.showToast(err.message, "error");
    }
  }

  async _handleFileUpload(file) {
    try {
      const result = await dataStore.loadFromFile(file, {
        onSelectSheet: (sheetNames, fileName) => this._openSheetPickerModal(sheetNames, fileName)
      });
      if (result) {
        this.showToast(
          `Dataset "${result.meta.name}" loaded (${result.meta.rowCount} rows × ${result.meta.colCount} columns).`,
          "success"
        );
      }
    } catch (err) {
      console.error("[RibbonUI] Import failed:", err);
      this.showToast(err.message || "Failed to read dataset file.", "error");
    }
  }

  _openSheetPickerModal(sheetNames, fileName) {
    return new Promise((resolve) => {
      this.elSheetDesc.textContent = `"${fileName}" contains ${sheetNames.length} worksheets. Select one to load into SAT:`;
      this.elSheetList.innerHTML = sheetNames
        .map(
          (name, idx) => `
            <label class="sheet-option">
              <input type="radio" name="sat-sheet-choice" value="${this._esc(name)}" ${idx === 0 ? "checked" : ""} />
              <span>${this._esc(name)}</span>
            </label>
          `
        )
        .join("");

      this.elModalSheet.classList.remove("hidden");

      const cleanup = (val) => {
        this.elModalSheet.classList.add("hidden");
        this.elBtnSheetConfirm.onclick = null;
        this.elBtnSheetCancel.onclick = null;
        this.elBtnSheetClose.onclick = null;
        resolve(val);
      };

      this.elBtnSheetConfirm.onclick = () => {
        const checked = this.elSheetList.querySelector('input[name="sat-sheet-choice"]:checked');
        cleanup(checked ? checked.value : sheetNames[0]);
      };
      this.elBtnSheetCancel.onclick = () => cleanup(null);
      this.elBtnSheetClose.onclick = () => cleanup(null);
    });
  }

  _openRibbonDropdown(catId, triggerBtn) {
    const category = registry.getCategory(catId);
    if (!category) return;

    this._activeRibbonCatId = catId;
    this.elRibbonTrack.querySelectorAll(".ribbon-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.catId === catId);
    });

    let lastGroup = null;
    const htmlParts = [];

    for (const mod of category.modules) {
      if (mod.group && mod.group !== lastGroup) {
        htmlParts.push(`<div class="ribbon-group-label">${this._esc(mod.group)}</div>`);
        lastGroup = mod.group;
      }

      const isReady = mod.status === "ready";
      const badgeClass = isReady ? "engine-tag ready" : "engine-tag";
      const badgeLabel = isReady ? mod.engine : "Planned";

      htmlParts.push(`
        <button class="ribbon-subitem" type="button" data-mod-id="${mod.id}">
          <span>${this._esc(mod.name)}</span>
          <span class="${badgeClass}">${badgeLabel}</span>
        </button>
      `);
    }

    this.elRibbonDropdown.innerHTML = htmlParts.join("");

    const rect = triggerBtn.getBoundingClientRect();
    const maxLeft = Math.max(12, window.innerWidth - 290);
    this.elRibbonDropdown.style.left = `${Math.min(rect.left, maxLeft)}px`;
    this.elRibbonDropdown.classList.remove("hidden");

    this.elRibbonDropdown.querySelectorAll(".ribbon-subitem").forEach((item) => {
      item.addEventListener("click", (e) => {
        e.stopPropagation();
        const modId = item.dataset.modId;
        const modMeta = registry.getModuleMeta(modId);
        this._closeRibbonDropdown();

        if (!modMeta) return;

        if (modMeta.requiresData !== false && !dataStore.hasData()) {
          this.showToast("Please load or create a dataset first.", "info");
          return;
        }

        if (modMeta.status === "ready") {
          this.elBtnViewAnalysis.disabled = false;
          eventBus.emit(EVENTS.VIEW_CHANGED, "analysis");
          eventBus.emit(EVENTS.MODULE_SELECTED, modMeta);
        } else {
          if (dataStore.hasData()) {
            eventBus.emit(EVENTS.VIEW_CHANGED, "analysis");
          }
          this.showToast(
            `Module "${modMeta.name}" is registered and queued for ST Engine migration.`,
            "info"
          );
        }
      });
    });
  }

  _closeFileDropdown() {
    this.elFileDropdown.classList.add("hidden");
    this.elFileBtn.setAttribute("aria-expanded", "false");
  }

  _closeRibbonDropdown() {
    this._activeRibbonCatId = null;
    this.elRibbonDropdown.classList.add("hidden");
    this.elRibbonTrack.querySelectorAll(".ribbon-btn").forEach((b) => b.classList.remove("active"));
  }

  _downloadActiveDataAsCSV() {
    const meta = dataStore.getMeta();
    if (!meta) return;
    const csv = dataStore.exportAsCSV();
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const baseName = meta.name.replace(/\.[^/.]+$/, "");
    a.href = url;
    a.download = `${baseName}_sat.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    this.showToast("Dataset saved as CSV.", "success");
  }

  showToast(message, type = "info") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    this.elToastContainer.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4200);
  }

  _esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
}
