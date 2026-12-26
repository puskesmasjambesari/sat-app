/**
 * ConfigPanelUI — Dynamic JASP-Style Left Panel (SAT v1.2, 100% English).
 * Preserves scroll position across interactions, syncs automatically when variables
 * are added/renamed/deleted in DataView, supports dataset-free utility modules,
 * and supports modular customPanel mounts (e.g., Repeated Measures / SEM).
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
    this._selectedSlotVar = null;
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

    eventBus.on(EVENTS.DATA_MUTATED, (detail) => {
      if (!this._activeModule) return;
      if (detail?.type === "col-update" && detail.oldName !== detail.newName) {
        this._renameVariableInSlots(detail.oldName, detail.newName);
      }
      if (["col-add", "col-update", "col-delete"].includes(detail?.type)) {
        this._pruneIncompatibleSlotVars();
        this._renderPanel(true);
      }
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
          message: `Module "${moduleId}" is not ready yet.`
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

      for (const grp of modDef.options || []) {
        if (grp.collapsed) this._collapsedGroups.add(grp.group);
      }

      if (editInstance && editInstance.configSnapshot) {
        this._config = structuredClone(editInstance.configSnapshot);
        this._pruneIncompatibleSlotVars();
      } else {
        this._config = this._buildDefaultConfig(modDef);
      }

      this._renderPanel(false);
    } catch (err) {
      console.error("[ConfigPanelUI] Failed to load module:", err);
      eventBus.emit(EVENTS.TOAST, {
        type: "error",
        message: `Failed to load module "${moduleId}": ${err.message}`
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

    const cfg = { slots, options };
    if (typeof modDef.getDefaultCustomConfig === "function") {
      cfg.custom = modDef.getDefaultCustomConfig(dataStore.getVariables());
    }
    return cfg;
  }

  _renameVariableInSlots(oldName, newName) {
    for (const [slotId, val] of Object.entries(this._config.slots || {})) {
      if (Array.isArray(val)) {
        this._config.slots[slotId] = val.map((v) => (v === oldName ? newName : v));
      } else if (val === oldName) {
        this._config.slots[slotId] = newName;
      }
    }
    if (typeof this._activeModule?.onVariableRenamed === "function") {
      this._activeModule.onVariableRenamed(this._config, oldName, newName);
    }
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
    if (!this._activeModule || !dataStore.hasData()) return;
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
    if (typeof this._activeModule.onDataMutated === "function") {
      this._activeModule.onDataMutated(this._config, dataStore.getVariables());
    }
  }

  _renderEmpty() {
    this.elPanel.innerHTML = `
      <div class="empty-analysis-hint">
        <h3>Analysis Configuration</h3>
        <p>Select an analysis method from the top Ribbon to configure variables and estimation options.</p>
      </div>
    `;
  }

  _renderPanel(preserveScroll = true) {
    const mod = this._activeModule;
    if (!mod) {
      this._renderEmpty();
      return;
    }

    const prevCfgScroll = preserveScroll
      ? this.elPanel.querySelector(".cfg-scroll")?.scrollTop || 0
      : 0;
    const prevPoolScroll = preserveScroll
      ? this.elPanel.querySelector("#cfg-pool-list")?.scrollTop || 0
      : 0;

    const isCustomPanel = Boolean(mod.meta?.customPanel && typeof mod.renderCustomPanel === "function");
    const hasSlots = !isCustomPanel && Array.isArray(mod.slots) && mod.slots.length > 0;
    let varLayoutHtml = "";

    if (isCustomPanel) {
      varLayoutHtml = `<div id="cfg-custom-mount"></div>`;
    } else if (hasSlots) {
      const allVars = dataStore.getVariables();
      const assigned = this._getAssignedVarSet();
      const poolVars = allVars.filter((v) => {
        if (assigned.has(v.name)) return false;
        if (this._poolSearch && !v.name.toLowerCase().includes(this._poolSearch)) return false;
        return true;
      });

      const poolItemsHtml =
        poolVars.length === 0
          ? `<div class="slot-placeholder">No remaining variables</div>`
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

      const slotsHtml = mod.slots.map((slot) => this._renderSlotGroup(slot)).join("");

      varLayoutHtml = `
        <div class="cfg-var-layout">
          <div class="var-pool-box">
            <input id="cfg-pool-search" class="var-pool-search" type="search" placeholder="Filter variables..." value="${this._esc(this._poolSearch)}" />
            <div id="cfg-pool-list" class="var-pool-list">
              ${poolItemsHtml}
            </div>
          </div>

          <div class="slots-column">
            ${slotsHtml}
          </div>
        </div>
      `;
    }

    const editBanner = this._editInstanceId
      ? `<span class="engine-tag" style="color:var(--brand-primary);border-color:var(--brand-primary);">Edit Mode</span>`
      : `<span class="engine-tag">${this._esc(mod.meta.engine || "js-sync")}</span>`;

    const subtitleText = isCustomPanel
      ? (mod.meta.subtitle || "Define within-subjects structure, assign variables, and click Run Analysis.")
      : hasSlots
        ? "Select variables and click → (or double-click) to assign them to slots."
        : "Configure parameters below and click Run Analysis.";

    const optionsHtml = (mod.options || [])
      .map((grp) => this._renderOptionGroup(grp))
      .join("");

    const validationHtml =
      this._validationErrors.length > 0
        ? `<div class="cfg-validation-box"><ul>${this._validationErrors
            .map((e) => `<li>${this._esc(e)}</li>`)
            .join("")}</ul></div>`
        : "";

    const runLabel = this._editInstanceId ? "Update Result (Re-Run)" : "Run Analysis";

    this.elPanel.innerHTML = `
      <div class="cfg-header">
        <div class="cfg-title-row">
          <h3 class="cfg-title">${this._esc(mod.meta.name)}</h3>
          ${editBanner}
        </div>
        <p class="cfg-subtitle">${this._esc(subtitleText)}</p>
      </div>

      <div class="cfg-scroll">
        ${validationHtml}
        ${varLayoutHtml}
        ${optionsHtml}
      </div>

      <div class="cfg-footer">
        ${
          this._editInstanceId
            ? `<button id="btn-cfg-new-mode" class="ctrl-btn" type="button" title="Exit edit mode and start a new analysis">New</button>`
            : `<button id="btn-cfg-reset" class="ctrl-btn" type="button" title="Clear variable slots and reset options">Reset</button>`
        }
        <button id="btn-run-analysis" class="btn-run" type="button" ${runner.isBusy() ? "disabled" : ""}>
          <span>▶</span>
          <span>${runLabel}</span>
        </button>
      </div>
    `;

    this._bindPanelEvents();

    if (isCustomPanel) {
      const mountEl = this.elPanel.querySelector("#cfg-custom-mount");
      if (mountEl) {
        mod.renderCustomPanel(mountEl, {
          config: this._config,
          variables: dataStore.getVariables(),
          rerender: () => this._renderPanel(true),
          clearErrors: () => { this._validationErrors = []; },
          toast: (type, message) => eventBus.emit(EVENTS.TOAST, { type, message })
        });
      }
    }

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
      .map((m) => `<span class="measure-icon ${m}" title="Accepts ${m}"></span>`)
      .join("");

    const itemsHtml =
      items.length === 0
        ? `<div class="slot-placeholder">${slot.multiple ? "Empty (multiple)" : "Empty (single)"}</div>`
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
          <button class="slot-arrow-btn" type="button" data-move-in="${slot.id}" title="Assign to ${this._esc(slot.label)}" ${canMoveRight ? "" : "disabled"}>→</button>
          <button class="slot-arrow-btn" type="button" data-move-out="${slot.id}" title="Remove from ${this._esc(slot.label)}" ${canMoveLeft ? "" : "disabled"}>←</button>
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
          const opts = (item.choices || item.options || [])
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
          const radios = (item.choices || item.options || [])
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
        this._autoAssignVariable(el.dataset.poolVar);
      });
    });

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

    this.elPanel.querySelectorAll("[data-toggle-group]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = btn.dataset.toggleGroup;
        if (this._collapsedGroups.has(g)) this._collapsedGroups.delete(g);
        else this._collapsedGroups.add(g);
        this._renderPanel(true);
      });
    });

    this.elPanel.querySelectorAll("[data-opt-id]").forEach((input) => {
      const id = input.dataset.optId;
      input.addEventListener("change", () => {
        if (input.type === "checkbox") {
          this._config.options[id] = input.checked;
          this._renderPanel(true);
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
      message: `Variable "${varName}" (${vMeta.measure}) does not match any open slot.`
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
        message: `Slot "${slot.label}" only accepts [${allowed.join(", ")}]. Rejected: ${rejected.join(", ")}.`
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
    if (!this._activeModule.meta?.customPanel) {
      for (const slot of this._activeModule.slots || []) {
        const val = this._config.slots[slot.id];
        if (slot.required) {
          if (slot.multiple) {
            const minItems = slot.minItems || 1;
            if (!Array.isArray(val) || val.length < minItems) {
              errors.push(`Slot "${slot.label}" requires at least ${minItems} variable(s).`);
            }
          } else if (!val) {
            errors.push(`Slot "${slot.label}" is required.`);
          }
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
