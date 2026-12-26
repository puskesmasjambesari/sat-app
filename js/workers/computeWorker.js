/**
 * computeWorker.js — Generic ES Module Web Worker for all "js-worker" modules (SAT v1.2).
 * Rebuilds full DataContext (including SPSS-style Value Labels helpers) inside the worker thread.
 */

function rebuildDataContext(snapshot) {
  if (!snapshot) return null;

  return {
    meta: snapshot.meta,
    variables: snapshot.variables,
    getVariableMeta(varName) {
      return snapshot.variables.find((v) => v.name === varName) || null;
    },
    getValueLabels(varName) {
      const found = snapshot.variables.find((v) => v.name === varName);
      return found ? { ...(found.valueLabels || {}) } : {};
    },
    formatValueLabel(varName, value, missingText = "(Missing)") {
      if (value === null || value === undefined) return missingText;
      const found = snapshot.variables.find((v) => v.name === varName);
      const key = String(value);
      if (found?.valueLabels && Object.prototype.hasOwnProperty.call(found.valueLabels, key)) {
        return found.valueLabels[key];
      }
      return key;
    },
    getColumn(varName) {
      const col = snapshot.columns[varName];
      return col ? col.slice() : null;
    },
    getMatrix(varNames, { missing = "listwise" } = {}) {
      const cols = varNames.map((n) => snapshot.columns[n]);
      if (cols.some((c) => !c)) {
        throw new Error("One or more variables were not found in worker data snapshot.");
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
      throw new Error("Module does not export a valid run() function per SPEC.md.");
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
      error: err?.message || "An error occurred inside the computation Web Worker."
    });
  }
};
