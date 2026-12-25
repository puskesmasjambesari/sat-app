/**
 * EventBus — Sistem Pub/Sub ringan untuk komunikasi antar lapisan SAT.
 */
class EventBus {
  constructor() {
    this._listeners = new Map();
  }

  on(eventName, handler) {
    if (!this._listeners.has(eventName)) {
      this._listeners.set(eventName, new Set());
    }
    this._listeners.get(eventName).add(handler);
    return () => this.off(eventName, handler);
  }

  off(eventName, handler) {
    const handlers = this._listeners.get(eventName);
    if (handlers) {
      handlers.delete(handler);
      if (handlers.size === 0) {
        this._listeners.delete(eventName);
      }
    }
  }

  emit(eventName, payload) {
    const handlers = this._listeners.get(eventName);
    if (!handlers) return;
    for (const handler of handlers) {
      try {
        handler(payload);
      } catch (err) {
        console.error(`[EventBus] Error pada handler "${eventName}":`, err);
      }
    }
  }
}

export const eventBus = new EventBus();

export const EVENTS = Object.freeze({
  DATA_LOADED: "DATA_LOADED",
  DATA_CLOSED: "DATA_CLOSED",
  VARIABLE_MEASURE_CHANGED: "VARIABLE_MEASURE_CHANGED",
  VIEW_CHANGED: "VIEW_CHANGED",
  MODULE_SELECTED: "MODULE_SELECTED",
  ANALYSIS_STARTED: "ANALYSIS_STARTED",
  ANALYSIS_PROGRESS: "ANALYSIS_PROGRESS",
  ANALYSIS_FINISHED: "ANALYSIS_FINISHED",
  ANALYSIS_ERROR: "ANALYSIS_ERROR",
  RESULTS_UPDATED: "RESULTS_UPDATED",
  RESULT_EDIT_REQUESTED: "RESULT_EDIT_REQUESTED",
  EXPORT_ALL_REQUESTED: "EXPORT_ALL_REQUESTED",
  TOAST: "TOAST"
});
