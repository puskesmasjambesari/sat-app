/**
 * computeWorker.js — ES Module Web Worker generik untuk seluruh modul ber-engine "js-worker".
 * Membangun ulang DataContext ringan di background thread sehingga modul menulis kode
 * dengan kontrak identik seperti engine "js-sync".
 */

function rebuildDataContext(snapshot) {
  return {
    meta: snapshot.meta,
    variables: snapshot.variables,
    getVariableMeta(varName) {
      return snapshot.variables.find((v) => v.name === varName) || null;
    },
    getColumn(varName) {
      const col = snapshot.columns[varName];
      return col ? col.slice() : null;
    },
    getMatrix(varNames, { missing = "listwise" } = {}) {
      const cols = varNames.map((n) => snapshot.columns[n]);
      if (cols.some((c) => !c)) {
        throw new Error("Variabel tidak ditemukan pada snapshot data worker.");
      }
      const nTotal = snapshot.meta.rowCount;
      const rows = [];
      const usedIndices = [];

      for (let r = 0; r < nTotal; r++) {
        let hasNull = false;
        const rowVals = new Array(varNames.length);
        for (let c = 0; c < varNames.length; c++) {
          const val = cols[c][r];
          if (val === null || val === undefined) hasNull = true;
          rowVals[c] = val;
        }
        if (missing === "listwise" && hasNull) continue;
        rows.push(rowVals);
        usedIndices.push(r);
      }

      return {
        varNames: [...varNames],
        rows,
        usedIndices,
        nUsed: rows.length,
        nExcluded: nTotal - rows.length
      };
    }
  };
}

self.onmessage = async (event) => {
  const { jobId, moduleUrl, dataSnapshot, config } = event.data;

  try {
    const mod = await import(moduleUrl);
    const definition = mod.default;
    if (!definition || typeof definition.run !== "function") {
      throw new Error("Modul tidak mengekspor fungsi run() sesuai kontrak SPEC.md.");
    }

    const dataContext = rebuildDataContext(dataSnapshot);
    const runtime = {
      reportProgress(message) {
        self.postMessage({ jobId, type: "progress", message });
      }
    };

    const output = await definition.run(dataContext, config, runtime);
    self.postMessage({ jobId, type: "result", output });
  } catch (err) {
    self.postMessage({
      jobId,
      type: "error",
      error: err?.message || "Terjadi kesalahan komputasi di Web Worker."
    });
  }
};
