/**
 * Runner — Execution Adapter seragam untuk "js-sync", "js-worker", dan "webr".
 * Melakukan validasi pra-eksekusi, pencatatan computeTimeMs, serta penulisan ke ResultStore.
 */
import { eventBus, EVENTS } from "./eventBus.js";
import { dataStore } from "./dataStore.js";
import { registry } from "./registry.js";
import { resultStore } from "./resultStore.js";
import { webrRuntime } from "./webrRuntime.js";

class AnalysisRunner {
  constructor() {
    this._worker = null;
    this._jobCounter = 0;
    this._isBusy = false;
  }

  isBusy() {
    return this._isBusy;
  }

  /**
   * Menjalankan satu modul berdasarkan definisi & objek config dari ConfigPanel.
   */
  async execute({ moduleDef, config, editInstanceId = null }) {
    if (this._isBusy) {
      eventBus.emit(EVENTS.TOAST, {
        type: "info",
        message: "Masih ada komputasi yang sedang berjalan. Mohon tunggu hingga selesai."
      });
      return null;
    }

    const dataContext = dataStore.createDataContext();
    if (!dataContext) {
      throw new Error("Belum ada dataset aktif di DataStore.");
    }

    // 1. Validasi Pra-Eksekusi
    if (typeof moduleDef.validate === "function") {
      const check = moduleDef.validate(dataContext, config);
      if (check && check.valid === false) {
        return { validationErrors: check.errors || ["Konfigurasi analisis belum lengkap."] };
      }
    }

    this._isBusy = true;
    const engine = moduleDef.meta?.engine || "js-sync";
    const startedAt = performance.now();

    eventBus.emit(EVENTS.ANALYSIS_STARTED, {
      moduleId: moduleDef.meta.id,
      moduleName: moduleDef.meta.name,
      engine
    });

    try {
      let outputJson;

      if (engine === "js-worker") {
        outputJson = await this._runInWorker(moduleDef, config);
      } else if (engine === "webr") {
        outputJson = await this._runInWebR(moduleDef, dataContext, config);
      } else {
        // Prioritas 1: js-sync
        const runtime = {
          reportProgress: (msg) => eventBus.emit(EVENTS.ANALYSIS_PROGRESS, { message: msg })
        };
        outputJson = await moduleDef.run(dataContext, config, runtime);
      }

      const elapsed = Math.round(performance.now() - startedAt);
      outputJson.meta = {
        ...(outputJson.meta || {}),
        computeTimeMs: elapsed
      };

      const saved = resultStore.upsertResult({
        instanceId: editInstanceId,
        moduleId: moduleDef.meta.id,
        moduleName: moduleDef.meta.name,
        configSnapshot: config,
        outputJson
      });

      eventBus.emit(EVENTS.ANALYSIS_FINISHED, { instance: saved });
      return { instance: saved };
    } catch (err) {
      console.error("[Runner] Eksekusi gagal:", err);
      eventBus.emit(EVENTS.ANALYSIS_ERROR, {
        moduleId: moduleDef.meta.id,
        message: err?.message || "Komputasi gagal dijalankan."
      });
      eventBus.emit(EVENTS.TOAST, {
        type: "error",
        message: err?.message || "Komputasi gagal dijalankan."
      });
      return { error: err?.message || "Komputasi gagal dijalankan." };
    } finally {
      this._isBusy = false;
    }
  }

  _runInWorker(moduleDef, config) {
    return new Promise((resolve, reject) => {
      const regMeta = registry.getModuleMeta(moduleDef.meta.id);
      if (!regMeta || !regMeta.path) {
        reject(new Error(`Path modul "${moduleDef.meta.id}" tidak terdaftar di Registry.`));
        return;
      }

      if (!this._worker) {
        const workerUrl = new URL("../workers/computeWorker.js", import.meta.url);
        this._worker = new Worker(workerUrl, { type: "module" });
      }

      const jobId = ++this._jobCounter;
      const moduleUrl = new URL(regMeta.path, new URL("./registry.js", import.meta.url)).href;
      const state = dataStore.getState();

      const onMessage = (e) => {
        const msg = e.data;
        if (!msg || msg.jobId !== jobId) return;

        if (msg.type === "progress") {
          eventBus.emit(EVENTS.ANALYSIS_PROGRESS, { message: msg.message });
        } else if (msg.type === "result") {
          this._worker.removeEventListener("message", onMessage);
          this._worker.removeEventListener("error", onError);
          resolve(msg.output);
        } else if (msg.type === "error") {
          this._worker.removeEventListener("message", onMessage);
          this._worker.removeEventListener("error", onError);
          reject(new Error(msg.error));
        }
      };

      const onError = (err) => {
        this._worker.removeEventListener("message", onMessage);
        this._worker.removeEventListener("error", onError);
        reject(new Error(err.message || "Error internal pada Web Worker."));
      };

      this._worker.addEventListener("message", onMessage);
      this._worker.addEventListener("error", onError);

      this._worker.postMessage({
        jobId,
        moduleUrl,
        dataSnapshot: state,
        config
      });
    });
  }

  async _runInWebR(moduleDef, dataContext, config) {
    const pkgs = moduleDef.meta?.rPackages || [];
    const onProgress = (message) => eventBus.emit(EVENTS.ANALYSIS_PROGRESS, { message });

    const webr = await webrRuntime.ensureReady(pkgs, onProgress);
    try {
      onProgress(`Menjalankan estimasi ${moduleDef.meta.name}...`);
      return await moduleDef.run(dataContext, config, { webr, reportProgress: onProgress });
    } finally {
      await webrRuntime.cleanupWorkspace();
    }
  }
}

export const runner = new AnalysisRunner();
