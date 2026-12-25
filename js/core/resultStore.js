/**
 * ResultStore — Menyimpan tumpukan Analysis Instances di panel kanan bergaya JASP.
 * Setiap hasil menyimpan configSnapshot agar bisa dibuka ulang di ConfigPanel (Edit Config).
 */
import { eventBus, EVENTS } from "./eventBus.js";

class ResultStore {
  constructor() {
    this._instances = [];
    this._activeInstanceId = null;

    // Bersihkan tumpukan hasil bila dataset berganti atau ditutup
    eventBus.on(EVENTS.DATA_LOADED, () => this.clear());
    eventBus.on(EVENTS.DATA_CLOSED, () => this.clear());
  }

  getAll() {
    return this._instances;
  }

  getCount() {
    return this._instances.length;
  }

  getActiveId() {
    return this._activeInstanceId;
  }

  getById(instanceId) {
    return this._instances.find((item) => item.instanceId === instanceId) || null;
  }

  /**
   * Menambahkan hasil baru atau memperbarui instance lama bila dijalankan ulang dari Edit Config.
   */
  upsertResult({ instanceId = null, moduleId, moduleName, configSnapshot, outputJson }) {
    const clonedConfig = structuredClone(configSnapshot);

    if (instanceId) {
      const existing = this.getById(instanceId);
      if (existing) {
        existing.configSnapshot = clonedConfig;
        existing.outputJson = outputJson;
        existing.updatedAt = new Date().toISOString();
        existing.isCollapsed = false;
        this._activeInstanceId = existing.instanceId;
        eventBus.emit(EVENTS.RESULTS_UPDATED, {
          instances: this._instances,
          activeId: this._activeInstanceId
        });
        return existing;
      }
    }

    const record = {
      instanceId: `res_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      moduleId,
      moduleName,
      createdAt: new Date().toISOString(),
      updatedAt: null,
      configSnapshot: clonedConfig,
      outputJson,
      isCollapsed: false
    };

    this._instances.push(record);
    this._activeInstanceId = record.instanceId;

    eventBus.emit(EVENTS.RESULTS_UPDATED, {
      instances: this._instances,
      activeId: this._activeInstanceId
    });
    return record;
  }

  setActive(instanceId) {
    this._activeInstanceId = instanceId;
    eventBus.emit(EVENTS.RESULTS_UPDATED, {
      instances: this._instances,
      activeId: this._activeInstanceId
    });
  }

  toggleCollapse(instanceId) {
    const item = this.getById(instanceId);
    if (!item) return;
    item.isCollapsed = !item.isCollapsed;
    eventBus.emit(EVENTS.RESULTS_UPDATED, {
      instances: this._instances,
      activeId: this._activeInstanceId
    });
  }

  remove(instanceId) {
    const idx = this._instances.findIndex((i) => i.instanceId === instanceId);
    if (idx === -1) return;
    this._instances.splice(idx, 1);
    if (this._activeInstanceId === instanceId) {
      const last = this._instances[this._instances.length - 1];
      this._activeInstanceId = last ? last.instanceId : null;
    }
    eventBus.emit(EVENTS.RESULTS_UPDATED, {
      instances: this._instances,
      activeId: this._activeInstanceId
    });
  }

  clear() {
    this._instances = [];
    this._activeInstanceId = null;
    eventBus.emit(EVENTS.RESULTS_UPDATED, {
      instances: this._instances,
      activeId: null
    });
  }
}

export const resultStore = new ResultStore();
