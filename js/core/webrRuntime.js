/**
 * webrRuntime.js — Lazy Singleton WebR (Jalan Terakhir sesuai SPEC.md Bagian 3.3).
 * - Zero cost saat aplikasi dibuka (tidak mengunduh apa pun sampai modul "webr" dijalankan).
 * - Dikunci ke ChannelType.PostMessage agar 100% stabil di GitHub Pages tanpa COOP/COEP.
 */
const DEFAULT_WEBR_URL = "https://webr.r-wasm.org/v0.4.2/webr.mjs";

class WebRRuntime {
  constructor() {
    this._instance = null;
    this._initPromise = null;
    this._installedPackages = new Set();
    this._customConfig = null;
  }

  /**
   * Opsional: panggil saat migrasi ke hosting mandiri untuk mengarahkan ke biner lokal.
   */
  configureSelfHosted({ webrMjsUrl, baseUrl, repoUrl }) {
    this._customConfig = { webrMjsUrl, baseUrl, repoUrl };
  }

  async ensureReady(requiredPackages = [], onProgress = () => {}) {
    if (!this._instance) {
      if (!this._initPromise) {
        this._initPromise = this._boot(onProgress);
      }
      this._instance = await this._initPromise;
    }

    for (const pkg of requiredPackages) {
      if (this._installedPackages.has(pkg)) continue;
      onProgress(`Memuat paket R-WASM: ${pkg}...`);
      await this._instance.installPackages([pkg]);
      this._installedPackages.add(pkg);
    }

    return this._instance;
  }

  async _boot(onProgress) {
    onProgress("Menyiapkan mesin WebR (PostMessage, hanya sekali per sesi)...");
    const mjsUrl = this._customConfig?.webrMjsUrl || DEFAULT_WEBR_URL;
    const mod = await import(mjsUrl);
    const { WebR, ChannelType } = mod;

    const opts = {
      channelType: ChannelType ? ChannelType.PostMessage : 3
    };
    if (this._customConfig?.baseUrl) opts.baseUrl = this._customConfig.baseUrl;
    if (this._customConfig?.repoUrl) opts.repoUrl = this._customConfig.repoUrl;

    const webr = new WebR(opts);
    await webr.init();
    return webr;
  }

  async cleanupWorkspace() {
    if (!this._instance) return;
    try {
      await this._instance.evalR("rm(list = ls())");
    } catch (_) {
      // Abaikan jika gagal cleanup ringan
    }
  }
}

export const webrRuntime = new WebRRuntime();
