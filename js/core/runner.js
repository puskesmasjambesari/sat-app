/**
 * Runner — Unified Execution Adapter for "js-sync", "js-worker", and "webr" (SAT v1.2, 100% English).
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

  async execute({ moduleDef, config, editInstanceId = null }) {
    if (this._isBusy) {
      eventBus.emit(EVENTS.TOAST, {
        type: "info",
        message: "Another computation is currently running. Please wait until it finishes."
      });
      return null;
    }

    const requiresData = moduleDef.meta?.requiresData !== false;
    const dataContext = dataStore.createDataContext();

    if (requiresData && !dataContext) {
      throw new Error("No active dataset loaded in DataStore.");
    }

    if (typeof moduleDef.validate === "function") {
      const check = moduleDef.validate(dataContext, config);
      if (check && check.valid === false) {
        return { validationErrors: check.errors || ["Analysis configuration is incomplete."] };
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
      console.error("[Runner] Execution failed:", err);
      eventBus.emit(EVENTS.ANALYSIS_ERROR, {
        moduleId: moduleDef.meta.id,
        message: err?.message || "Computation failed."
      });
      eventBus.emit(EVENTS.TOAST, {
        type: "error",
        message: err?.message || "Computation failed."
      });
      return { error: err?.message || "Computation failed." };
    } finally {
      this._isBusy = false;
    }
  }

  _runInWorker(moduleDef, config) {
    return new Promise((resolve, reject) => {
      const regMeta = registry.getModuleMeta(moduleDef.meta.id);
      if (!regMeta || !regMeta.path) {
        reject(new Error(`Module path for "${moduleDef.meta.id}" is not registered.`));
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
        reject(new Error(err.message || "Internal Web Worker error."));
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
      onProgress(`Running ${moduleDef.meta.name} estimation...`);
      return await moduleDef.run(dataContext, config, { webr, reportProgress: onProgress });
    } finally {
      await webrRuntime.cleanupWorkspace();
    }
  }
}

export const runner = new AnalysisRunner();
