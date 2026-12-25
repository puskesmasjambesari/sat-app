/**
 * EventBus — Sistem Pub/Sub ringan untuk komunikasi antar lapisan SAT.
 * Mencegah ketergantungan sirkular antara DataStore, UI, dan Engine analisis.
 */
class EventBus {
  constructor() {
    this._listeners = new Map();
  }

  /**
   * Mendaftarkan pendengar event.
   * @param {string} eventName
   * @param {Function} handler
   * @returns {Function} Fungsi unsubscribe
   */
  on(eventName, handler) {
    if (!this._listeners.has(eventName)) {
      this._listeners.set(eventName, new Set());
    }
    this._listeners.get(eventName).add(handler);
    return () => this.off(eventName, handler);
  }

  /**
   * Menghapus pendengar event.
   * @param {string} eventName
   * @param {Function} handler
   */
  off(eventName, handler) {
    const handlers = this._listeners.get(eventName);
    if (handlers) {
      handlers.delete(handler);
      if (handlers.size === 0) {
        this._listeners.delete(eventName);
      }
    }
  }

  /**
   * Memancarkan event ke seluruh pendengar terdaftar.
   * @param {string} eventName
   * @param {*} payload
   */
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
  TOAST: "TOAST"
});
