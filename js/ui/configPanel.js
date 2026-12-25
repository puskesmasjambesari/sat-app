/**
 * ConfigPanelUI — Pembangun otomatis panel kiri (Variable Pool, Slots, Options Accordion,
 * dan sticky tombol Run Analysis) sesuai kontrak modul di SPEC.md v1.0 Bagian 8.
 */
import { eventBus, EVENTS } from "../core/eventBus.js";
import { dataStore } from "../core/dataStore.js";
import { registry } from "../core/registry.js";
import { runner } from "../core/runner.js";

export class ConfigPanelUI {
  constructor() {
    this.elPanel = document.getElementById("config-panel");

    this._activeModule = null;
    this._editInstanceId = null;
    this._config = { slots: {}, options: {} };
    this._selectedPoolVars = new Set();
    this._selectedSlotVar = null; // { slotId, varName }
    this._poolSearch = "";
    this._collapsedGroups = new Set();
    this._validationErrors = [];
  }

  init() {
    this._subscribeBus();
  }

  _subscribeBus() {
    eventBus.on(EVENTS.DATA_LOADED, () => {
      this._resetState();
      this._renderEmpty();
    });

    eventBus.on(EVENTS.DATA_CLOSED, () => {
      this._resetState();
      this._renderEmpty();
    });

    eventBus.on(EVENTS.MODULE_SELECTED, async (modMeta) => {
      await this.openModule(modMeta.id, null);
    });

    eventBus.on(EVENTS.RESULT_EDIT_REQUESTED, async (instance) => {
      if (!instance) return;
      await this.openModule(instance.moduleId, instance);
    });

    eventBus.on(EVENTS.VARIABLE_MEASURE_CHANGED, () => {
      if (this._activeModule) {
        this._pruneIncompatibleSlotVars();
        this._renderPanel(true);
      }
    });

    eventBus.on(EVENTS.ANALYSIS_STARTED, () => this._updateRunButtonState(true));
    eventBus.on(EVENTS.ANALYSIS_FINISHED, () => this._updateRunButtonState(false));
    eventBus.on(EVENTS.ANALYSIS_ERROR, () => this._updateRunButtonState(false));
  }

  _resetState() {
    this._activeModule = null;
    this._editInstanceId = null;
    this._config = { slots: {}, options: {} };
    this._selectedPoolVars.clear();
    this._selectedSlotVar = null;
    this._poolSearch = "";
    this._collapsedGroups.clear();
    this._validationErrors = [];
  }

  async openModule(moduleId, editInstance = null) {
    try {
      const modDef = await registry.loadModule(moduleId);
      if (!modDef) {
        eventBus.emit(EVENTS.TOAST, {
          type: "info",
          message: `Modul "${moduleId}" belum tersedia untuk dieksekusi.`
        });
        return;
      }

      this._activeModule = modDef;
      this._editInstanceId = editInstance ? editInstance.instanceId : null;
      this._selectedPoolVars.clear();
      this._selectedSlotVar = null;
      this._poolSearch = "";
      this._validationErrors = [];
      this._collapsedGroups.clear();

      // Inisialisasi akordeon default
      for (const grp of modDef.options || []) {
        if (grp.collapsed) this._collapsedGroups.add(grp.group);
      }

      if (editInstance && editInstance.configSnapshot) {
        this._config = structuredClone(editInstance.configSnapshot);
      } else {
        this._config = this._buildDefaultConfig(modDef);
      }

      // Saat membuka modul baru, mulai gulir dari posisi paling atas (false)
      this._renderPanel(false);
    } catch (err) {
      console.error("[ConfigPanelUI] Gagal memuat modul:", err);
      eventBus.emit(EVENTS.TOAST, {
        type: "error",
        message: `Gagal memuat modul "${moduleId}": ${err.message}`
      });
    }
  }

  _buildDefaultConfig(modDef) {
    const slots = {};
    for (const s of modDef.slots || []) {
      slots[s.id] = s.multiple ? [] : null;
    }

    const options = {};
    for (const grp of modDef.options || []) {
      for (const item of grp.items || []) {
        options[item.id] = item.default;
      }
    }
    return { slots, options };
  }

  _getAssignedVarSet() {
    const assigned = new Set();
    for (const val of Object.values(this._config.slots || {})) {
      if (Array.isArray(val)) {
        val.forEach((v) => assigned.add(v));
      } else if (val) {
        assigned.add(val);
      }
    }
    return assigned;
  }

  _pruneIncompatibleSlotVars() {
    if (!this._activeModule) return;
    for (const slot of this._activeModule.slots || []) {
      const allowed = slot.allowedMeasures || ["scale", "ordinal", "nominal"];
      const current = this._config.slots[slot.id];

      if (slot.multiple && Array.isArray(current)) {
        this._config.slots[slot.id] = current.filter((name) => {
          const v = dataStore.getVariableByName(name);
          return v && allowed.includes(v.measure);
        });
      } else if (!slot.multiple && current) {
        const v = dataStore.getVariableByName(current);
        if (!v || !allowed.includes(v.measure)) {
          this._config.slots[slot.id] = null;
        }
      }
    }
  }

  _renderEmpty() {
    this.elPanel.innerHTML = `
      <div class="empty-analysis-hint">
        <h3>Panel Konfigurasi Analisis</h3>
        <p>Pilih metode analisis dari menu Ribbon di atas untuk mengatur variabel dan opsi estimasi.</p>
      </div>
    `;
  }

  _renderPanel(preserveScroll = true) {
    const mod = this._activeModule;
    if (!mod) {
      this._renderEmpty();
      return;
    }

    // 1. Simpan posisi scroll sebelum elemen digambar ulang
    const prevCfgScroll = preserveScroll
      ? this.elPanel.querySelector(".cfg-scroll")?.scrollTop || 0
      : 0;
    const prevPoolScroll = preserveScroll
      ? this.elPanel.querySelector("#cfg-pool-list")?.scrollTop || 0
      : 0;

    const allVars = dataStore.getVariables();
    const assigned = this._getAssignedVarSet();
    const poolVars = allVars.filter((v) => {
      if (assigned.has(v.name)) return false;
      if (this._poolSearch && !v.name.toLowerCase().includes(this._poolSearch)) return false;
      return true;
    });

    const editBanner = this._editInstanceId
      ? `<span class="engine-tag" style="color:var(--brand-primary);border-color:var(--brand-primary);">Edit Mode</span>`
      : `<span class="engine-tag">${this._esc(mod.meta.engine || "js-sync")}</span>`;

    const poolItemsHtml =
      poolVars.length === 0
        ? `<div class="slot-placeholder">Tidak ada variabel tersisa</div>`
        : poolVars
            .map((v) => {
              const sel = this._selectedPoolVars.has(v.name) ? "selected" : "";
              return `
                <div class="var-item ${sel}" data-pool-var="${this._esc(v.name)}" title="${this._esc(v.name)} (${v.measure})">
                  <span class="measure-icon ${v.measure}"></span>
                  <span class="var-item-name">${this._esc(v.name)}</span>
                </div>
              `;
            })
            .join("");

    const slotsHtml = (mod.slots || [])
      .map((slot) => this._renderSlotGroup(slot))
      .join("");

    const optionsHtml = (mod.options || [])
      .map((grp) => this._renderOptionGroup(grp))
      .join("");

    const validationHtml =
      this._validationErrors.length > 0
        ? `<div class="cfg-validation-box"><ul>${this._validationErrors
            .map((e) => `<li>${this._esc(e)}</li>`)
            .join("")}</ul></div>`
        : "";

    const runLabel = this._editInstanceId ? "Perbarui Hasil (Re-Run)" : "Run Analysis";

    this.elPanel.innerHTML = `
      <div class="cfg-header">
        <div class="cfg-title-row">
          <h3 class="cfg-title">${this._esc(mod.meta.name)}</h3>
          ${editBanner}
        </div>
        <p class="cfg-subtitle">Klik variabel lalu tekan panah → (atau klik ganda variabel) untuk memindahkan ke slot.</p>
      </div>

      <div class="cfg-scroll">
        ${validationHtml}

        <div class="cfg-var-layout">
          <div class="var-pool-box">
            <input id="cfg-pool-search" class="var-pool-search" type="search" placeholder="Filter variabel..." value="${this._esc(this._poolSearch)}" />
            <div id="cfg-pool-list" class="var-pool-list">
              ${poolItemsHtml}
            </div>
          </div>

          <div class="slots-column">
            ${slotsHtml}
          </div>
        </div>

        ${optionsHtml}
      </div>

      <div class="cfg-footer">
        ${
          this._editInstanceId
            ? `<button id="btn-cfg-new-mode" class="ctrl-btn" type="button" title="Batal edit dan buat analisis baru">Baru</button>`
            : `<button id="btn-cfg-reset" class="ctrl-btn" type="button" title="Kosongkan pilihan variabel & reset opsi">Reset</button>`
        }
        <button id="btn-run-analysis" class="btn-run" type="button" ${runner.isBusy() ? "disabled" : ""}>
          <span>▶</span>
          <span>${runLabel}</span>
        </button>
      </div>
    `;

    this._bindPanelEvents();

    // 2. Pulihkan posisi scroll agar tidak melompat ke atas
    const nextCfgScroll = this.elPanel.querySelector(".cfg-scroll");
    if (nextCfgScroll) nextCfgScroll.scrollTop = prevCfgScroll;

    const nextPoolScroll = this.elPanel.querySelector("#cfg-pool-list");
    if (nextPoolScroll) nextPoolScroll.scrollTop = prevPoolScroll;
  }

  _renderSlotGroup(slot) {
    const val = this._config.slots[slot.id];
    const items = slot.multiple ? val || [] : val ? [val] : [];
    const allowed = slot.allowedMeasures || ["scale", "ordinal", "nominal"];

    const measureIcons = allowed
      .map((m) => `<span class="measure-icon ${m}" title="Menerima skala ${m}"></span>`)
      .join("");

    const itemsHtml =
      items.length === 0
        ? `<div class="slot-placeholder">${slot.multiple ? "Kosong (multi variabel)" : "Kosong (1 variabel)"}</div>`
        : items
            .map((varName) => {
              const vMeta = dataStore.getVariableByName(varName);
              const measure = vMeta?.measure || "scale";
              const isSel =
                this._selectedSlotVar &&
                this._selectedSlotVar.slotId === slot.id &&
                this._selectedSlotVar.varName === varName;
              return `
                <div class="var-item ${isSel ? "selected" : ""}" data-slot-id="${slot.id}" data-slot-var="${this._esc(varName)}">
                  <span class="measure-icon ${measure}"></span>
                  <span class="var-item-name">${this._esc(varName)}</span>
                </div>
              `;
            })
            .join("");

    const canMoveRight = this._selectedPoolVars.size > 0;
    const canMoveLeft = this._selectedSlotVar && this._selectedSlotVar.slotId === slot.id;

    return `
      <div class="slot-group">
        <div class="slot-arrows">
          <button class="slot-arrow-btn" type="button" data-move-in="${slot.id}" title="Masukkan ke ${this._esc(slot.label)}" ${canMoveRight ? "" : "disabled"}>→</button>
          <button class="slot-arrow-btn" type="button" data-move-out="${slot.id}" title="Keluarkan dari ${this._esc(slot.label)}" ${canMoveLeft ? "" : "disabled"}>←</button>
        </div>
        <div class="slot-box-wrap">
          <div class="slot-label">
            <span>${this._esc(slot.label)}${slot.required ? `<span class="slot-req">*</span>` : ""}</span>
            <span class="slot-measures">${measureIcons}</span>
          </div>
          <div class="slot-box ${slot.multiple ? "" : "single"}" data-slot-container="${slot.id}">
            ${itemsHtml}
          </div>
        </div>
      </div>
    `;
  }

  _renderOptionGroup(grp) {
    const isCollapsed = this._collapsedGroups.has(grp.group);
    const itemsHtml = (grp.items || [])
      .map((item) => {
        const val = this._config.options[item.id];
        const isDisabled = item.dependsOn ? !this._config.options[item.dependsOn] : false;
        const rowClass = `opt-row ${item.dependsOn ? "indented" : ""} ${isDisabled ? "disabled" : ""}`;

        if (item.type === "checkbox") {
          return `
            <div class="${rowClass}">
              <label class="opt-check-label">
                <input type="checkbox" data-opt-id="${item.id}" ${val ? "checked" : ""} ${isDisabled ? "disabled" : ""} />
                <span>${this._esc(item.label)}</span>
              </label>
            </div>
          `;
        }

        if (item.type === "number") {
          const minAttr = item.min !== undefined ? `min="${item.min}"` : "";
          const maxAttr = item.max !== undefined ? `max="${item.max}"` : "";
          const stepAttr = item.step !== undefined ? `step="${item.step}"` : `step="any"`;
          return `
            <div class="${rowClass}">
              <span>${this._esc(item.label)}</span>
              <input class="opt-input-num" type="number" data-opt-id="${item.id}" value="${val ?? ""}" ${minAttr} ${maxAttr} ${stepAttr} ${isDisabled ? "disabled" : ""} />
            </div>
          `;
        }

        if (item.type === "select") {
          const opts = (item.choices || [])
            .map(
              (c) =>
                `<option value="${this._esc(c.value)}" ${String(val) === String(c.value) ? "selected" : ""}>${this._esc(c.label)}</option>`
            )
            .join("");
          return `
            <div class="${rowClass}">
              <span>${this._esc(item.label)}</span>
              <select class="opt-select" data-opt-id="${item.id}" ${isDisabled ? "disabled" : ""}>${opts}</select>
            </div>
          `;
        }

        if (item.type === "radio") {
          const radios = (item.choices || [])
            .map(
              (c) => `
                <label class="opt-check-label">
                  <input type="radio" name="sat-opt-${item.id}" data-opt-radio="${item.id}" value="${this._esc(c.value)}" ${String(val) === String(c.value) ? "checked" : ""} ${isDisabled ? "disabled" : ""} />
                  <span>${this._esc(c.label)}</span>
                </label>
              `
            )
            .join("");
          return `
            <div class="opt-radio-group ${isDisabled ? "disabled" : ""}">
              <div class="opt-radio-title">${this._esc(item.label)}</div>
              ${radios}
            </div>
          `;
        }

        return "";
      })
      .join("");

    return `
      <div class="opt-accordion">
        <button class="opt-acc-head" type="button" data-toggle-group="${this._esc(grp.group)}">
          <span>${this._esc(grp.group)}</span>
          <span>${isCollapsed ? "▸" : "▾"}</span>
        </button>
        <div class="opt-acc-body ${isCollapsed ? "collapsed" : ""}">
          ${itemsHtml}
        </div>
      </div>
    `;
  }

  _bindPanelEvents() {
    // Filter pool variabel
    const searchInput = document.getElementById("cfg-pool-search");
    if (searchInput) {
      searchInput.addEventListener("input", () => {
        const pos = searchInput.selectionStart;
        this._poolSearch = searchInput.value.trim().toLowerCase();
        this._renderPanel(true);
        const nextInput = document.getElementById("cfg-pool-search");
        if (nextInput) {
          nextInput.focus();
          nextInput.setSelectionRange(pos, pos);
        }
      });
    }

    // Klik & double-click variabel di pool
    this.elPanel.querySelectorAll("[data-pool-var]").forEach((el) => {
      el.addEventListener("click", (e) => {
        const name = el.dataset.poolVar;
        this._selectedSlotVar = null;
        if (e.ctrlKey || e.metaKey) {
          if (this._selectedPoolVars.has(name)) this._selectedPoolVars.delete(name);
          else this._selectedPoolVars.add(name);
        } else {
          this._selectedPoolVars.clear();
          this._selectedPoolVars.add(name);
        }
        this._renderPanel(true);
      });

      el.addEventListener("dblclick", () => {
        const name = el.dataset.poolVar;
        this._autoAssignVariable(name);
      });
    });

    // Klik & double-click variabel di dalam slot
    this.elPanel.querySelectorAll("[data-slot-var]").forEach((el) => {
      el.addEventListener("click", () => {
        this._selectedPoolVars.clear();
        this._selectedSlotVar = {
          slotId: el.dataset.slotId,
          varName: el.dataset.slotVar
        };
        this._renderPanel(true);
      });

      el.addEventListener("dblclick", () => {
        this._removeFromSlot(el.dataset.slotId, el.dataset.slotVar);
      });
    });

    // Tombol panah -> dan <-
    this.elPanel.querySelectorAll("[data-move-in]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._moveSelectedPoolToSlot(btn.dataset.moveIn);
      });
    });

    this.elPanel.querySelectorAll("[data-move-out]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (this._selectedSlotVar && this._selectedSlotVar.slotId === btn.dataset.moveOut) {
          this._removeFromSlot(this._selectedSlotVar.slotId, this._selectedSlotVar.varName);
        }
      });
    });

    // Toggle akordeon
    this.elPanel.querySelectorAll("[data-toggle-group]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = btn.dataset.toggleGroup;
        if (this._collapsedGroups.has(g)) this._collapsedGroups.delete(g);
        else this._collapsedGroups.add(g);
        this._renderPanel(true);
      });
    });

    // Kontrol opsi (checkbox, number, select, radio)
    this.elPanel.querySelectorAll("[data-opt-id]").forEach((input) => {
      const id = input.dataset.optId;
      input.addEventListener("change", () => {
        if (input.type === "checkbox") {
          this._config.options[id] = input.checked;
          this._renderPanel(true); // Update dependensi dependsOn tanpa lompat scroll
        } else if (input.type === "number") {
          this._config.options[id] = Number(input.value);
        } else {
          this._config.options[id] = input.value;
        }
      });
    });

    this.elPanel.querySelectorAll("[data-opt-radio]").forEach((radio) => {
      radio.addEventListener("change", () => {
        if (radio.checked) {
          this._config.options[radio.dataset.optRadio] = radio.value;
        }
      });
    });

    // Tombol Reset / Batal Edit
    document.getElementById("btn-cfg-reset")?.addEventListener("click", () => {
      this._config = this._buildDefaultConfig(this._activeModule);
      this._validationErrors = [];
      this._selectedPoolVars.clear();
      this._selectedSlotVar = null;
      this._renderPanel(false);
    });

    document.getElementById("btn-cfg-new-mode")?.addEventListener("click", () => {
      this._editInstanceId = null;
      this._config = this._buildDefaultConfig(this._activeModule);
      this._validationErrors = [];
      this._renderPanel(false);
    });

    // Tombol Run Analysis
    document.getElementById("btn-run-analysis")?.addEventListener("click", async () => {
      await this._handleRun();
    });
  }

  _autoAssignVariable(varName) {
    const vMeta = dataStore.getVariableByName(varName);
    if (!vMeta || !this._activeModule) return;

    for (const slot of this._activeModule.slots || []) {
      const allowed = slot.allowedMeasures || ["scale", "ordinal", "nominal"];
      if (!allowed.includes(vMeta.measure)) continue;
      if (slot.multiple || !this._config.slots[slot.id]) {
        this._selectedPoolVars.clear();
        this._selectedPoolVars.add(varName);
        this._moveSelectedPoolToSlot(slot.id);
        return;
      }
    }

    eventBus.emit(EVENTS.TOAST, {
      type: "error",
      message: `Variabel "${varName}" (${vMeta.measure}) tidak cocok atau seluruh slot yang sesuai sudah terisi.`
    });
  }

  _moveSelectedPoolToSlot(slotId) {
    const slot = (this._activeModule?.slots || []).find((s) => s.id === slotId);
    if (!slot || this._selectedPoolVars.size === 0) return;

    const allowed = slot.allowedMeasures || ["scale", "ordinal", "nominal"];
    const rejected = [];

    for (const varName of this._selectedPoolVars) {
      const vMeta = dataStore.getVariableByName(varName);
      if (!vMeta || !allowed.includes(vMeta.measure)) {
        rejected.push(`${varName} (${vMeta?.measure || "?"})`);
        continue;
      }

      if (slot.multiple) {
        if (!Array.isArray(this._config.slots[slotId])) this._config.slots[slotId] = [];
        if (!this._config.slots[slotId].includes(varName)) {
          this._config.slots[slotId].push(varName);
        }
      } else {
        this._config.slots[slotId] = varName;
        break;
      }
    }

    if (rejected.length > 0) {
      eventBus.emit(EVENTS.TOAST, {
        type: "error",
        message: `Slot "${slot.label}" hanya menerima skala [${allowed.join(", ")}]. Ditolak: ${rejected.join(", ")}.`
      });
    }

    this._selectedPoolVars.clear();
    this._validationErrors = [];
    this._renderPanel(true);
  }

  _removeFromSlot(slotId, varName) {
    const slot = (this._activeModule?.slots || []).find((s) => s.id === slotId);
    if (!slot) return;

    if (slot.multiple && Array.isArray(this._config.slots[slotId])) {
      this._config.slots[slotId] = this._config.slots[slotId].filter((v) => v !== varName);
    } else if (!slot.multiple && this._config.slots[slotId] === varName) {
      this._config.slots[slotId] = null;
    }

    this._selectedSlotVar = null;
    this._renderPanel(true);
  }

  async _handleRun() {
    if (!this._activeModule) return;

    const errors = [];
    for (const slot of this._activeModule.slots || []) {
      const val = this._config.slots[slot.id];
      if (slot.required) {
        if (slot.multiple) {
          const minItems = slot.minItems || 1;
          if (!Array.isArray(val) || val.length < minItems) {
            errors.push(`Slot "${slot.label}" wajib diisi minimal ${minItems} variabel.`);
          }
        } else if (!val) {
          errors.push(`Slot "${slot.label}" wajib diisi.`);
        }
      }
    }

    if (errors.length > 0) {
      this._validationErrors = errors;
      this._renderPanel(false);
      return;
    }

    this._validationErrors = [];
    const res = await runner.execute({
      moduleDef: this._activeModule,
      config: this._config,
      editInstanceId: this._editInstanceId
    });

    if (res?.validationErrors) {
      this._validationErrors = res.validationErrors;
      this._renderPanel(false);
    } else if (res?.instance) {
      this._editInstanceId = null;
      this._renderPanel(true);
    }
  }

  _updateRunButtonState(isBusy) {
    const btn = document.getElementById("btn-run-analysis");
    if (!btn) return;
    btn.disabled = isBusy;
  }

  _esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
}
