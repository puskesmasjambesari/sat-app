/**
 * Ribbon & Shell Controller — SAT v1.1
 * Mengelola Top Bar, File Menu, Analysis Ribbon (dengan sub-kelompok & requiresData),
 * Welcome Dropzone, Modal Data Library, Modal Pemilih Sheet Excel, dan Toast.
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
    this.elWelcomePresetList = document.getElementById("welcome-preset-list");

    this.elModalPresets = document.getElementById("modal-presets");
    this.elModalPresetList = document.getElementById("modal-preset-list");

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

  _bindEvents() {
    this.elFileBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this._closeRibbonDropdown();
      const willOpen = this.elFileDropdown.classList.contains("hidden");
      this.elFileDropdown.classList.toggle("hidden", !willOpen);
      this.elFileBtn.setAttribute("aria-expanded", String(willOpen));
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
      this.showToast("Dataset aktif ditutup.", "info");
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
        this.elModalPresets.classList.add("hidden");
      }
    });
  }

  _subscribeBus() {
    eventBus.on(EVENTS.DATA_LOADED, (state) => {
      const { name, sheetName, rowCount, colCount } = state.meta;
      const sheetLabel = sheetName ? ` [${sheetName}]` : "";
      this.elDatasetBadge.classList.remove("empty");
      this.elDatasetBadgeText.textContent = `${name}${sheetLabel} — ${rowCount.toLocaleString("id-ID")} × ${colCount}`;

      this.elBtnViewData.disabled = false;
      this.elBtnViewAnalysis.disabled = false;
      this.elActExportCsv.disabled = false;
      this.elActCloseData.disabled = false;
      this._syncRibbonAvailability();
    });

    eventBus.on(EVENTS.DATA_CLOSED, () => {
      this.elDatasetBadge.classList.add("empty");
      this.elDatasetBadgeText.textContent = "Belum ada dataset dimuat";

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
      const errHtml = `<div class="preset-loading">Gagal memuat daftar preset. Pastikan aplikasi dibuka lewat HTTP server (bukan file://).</div>`;
      this.elWelcomePresetList.innerHTML = errHtml;
      this.elModalPresetList.innerHTML = errHtml;
      console.error("[RibbonUI] Gagal memuat manifest preset:", err);
    }
  }

  _renderPresetLists() {
    const html =
      this._presets.length === 0
        ? `<div class="preset-loading">Belum ada dataset preset terdaftar.</div>`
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
      this.showToast(`Preset "${preset.name}" berhasil dimuat.`, "success");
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
          `Dataset "${result.meta.name}" dimuat (${result.meta.rowCount} baris × ${result.meta.colCount} kolom).`,
          "success"
        );
      }
    } catch (err) {
      console.error("[RibbonUI] Import gagal:", err);
      this.showToast(err.message || "Gagal membaca file dataset.", "error");
    }
  }

  _openSheetPickerModal(sheetNames, fileName) {
    return new Promise((resolve) => {
      this.elSheetDesc.textContent = `File "${fileName}" memiliki ${sheetNames.length} worksheet. Pilih sheet yang akan dimuat ke SAT:`;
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
      const badgeLabel = isReady ? mod.engine : "Migrasi ST";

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
          this.showToast("Muat dataset terlebih dahulu sebelum menjalankan analisis ini.", "info");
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
            `Modul "${modMeta.name}" sudah terdaftar di SAT dan siap diisi pada sesi migrasi ST Engine.`,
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
    this.showToast("Dataset berhasil disimpan ke CSV.", "success");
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
