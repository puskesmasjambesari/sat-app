/**
 * DataStore — Single Source of Truth for SAT datasets (v1.2).
 * Features:
 * - Robust CSV/TSV parser & lazy-loaded local SheetJS (./libs/xlsx.mjs)
 * - Full interactive editing: updateCell (strict Numeric/String validation), addRow, deleteRow,
 *   addVariable, updateVariable (rename/type/measure), deleteVariable, createEmptyDataset
 * - SPSS-style Value Labels per variable (used in Data Grid & all analysis outputs via DataContext)
 */
import { eventBus, EVENTS } from "./eventBus.js";

const MISSING_TOKENS = new Set([
  "",
  "na",
  "n/a",
  "#n/a",
  "nan",
  "null",
  "none",
  "-",
  "."
]);

let cachedXLSX = null;

export async function loadSheetJS() {
  if (cachedXLSX) return cachedXLSX;
  try {
    const xlsxUrl = new URL("../../libs/xlsx.mjs", import.meta.url);
    const mod = await import(xlsxUrl.href);
    cachedXLSX = mod.default || mod;
    return cachedXLSX;
  } catch (err) {
    throw new Error(
      "Local SheetJS library (libs/xlsx.mjs) was not found or failed to load. " +
      "Download the official xlsx.mjs file from SheetJS and place it in libs/xlsx.mjs."
    );
  }
}

function detectDelimiter(text) {
  const sampleLines = text
    .split(/\r\n|\n|\r/)
    .filter((line) => line.trim().length > 0)
    .slice(0, 8);

  if (sampleLines.length === 0) return ",";

  const candidates = [",", ";", "\t"];
  let bestDelim = ",";
  let bestScore = -1;

  for (const delim of candidates) {
    const counts = sampleLines.map((line) => countDelimiterOutsideQuotes(line, delim));
    const firstCount = counts[0];
    if (firstCount === 0) continue;
    const consistentRows = counts.filter((c) => c === firstCount).length;
    const score = firstCount * 2 + consistentRows * 10;
    if (score > bestScore) {
      bestScore = score;
      bestDelim = delim;
    }
  }
  return bestDelim;
}

function countDelimiterOutsideQuotes(line, delim) {
  let inQuotes = false;
  let count = 0;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') i++;
      else inQuotes = !inQuotes;
    } else if (!inQuotes && ch === delim) {
      count++;
    }
  }
  return count;
}

function parseCSVText(rawText) {
  const text = rawText.charCodeAt(0) === 0xfeff ? rawText.slice(1) : rawText;
  const delim = detectDelimiter(text);

  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else {
      if (ch === '"') {
        inQuotes = true;
      } else if (ch === delim) {
        row.push(field);
        field = "";
      } else if (ch === "\r" || ch === "\n") {
        if (ch === "\r" && text[i + 1] === "\n") i++;
        row.push(field);
        rows.push(row);
        row = [];
        field = "";
      } else {
        field += ch;
      }
    }
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows.filter((r) => r.some((cell) => String(cell ?? "").trim() !== ""));
}

function sanitizeHeaders(rawHeaders) {
  const seen = new Map();
  return rawHeaders.map((h, idx) => {
    let base = String(h ?? "").trim();
    if (!base) base = `Var_${idx + 1}`;
    const count = seen.get(base) || 0;
    seen.set(base, count + 1);
    return count === 0 ? base : `${base}_${count + 1}`;
  });
}

function isMissingRaw(val) {
  if (val === null || val === undefined) return true;
  if (typeof val === "number") return Number.isNaN(val) || !Number.isFinite(val);
  const str = String(val).trim();
  return MISSING_TOKENS.has(str.toLowerCase());
}

function tryParseNumberImport(val) {
  if (typeof val === "number") return Number.isFinite(val) ? val : null;
  const str = String(val).trim();
  if (!str) return null;
  if (/^0\d+$/.test(str)) return null;
  const num = Number(str);
  return Number.isFinite(num) ? num : null;
}

function detectMeasure(dataType, uniqueCount, allIntegers) {
  if (dataType !== "number") return "nominal";
  if (uniqueCount <= 2) return "nominal";
  if (allIntegers && uniqueCount <= 7) return "ordinal";
  return "scale";
}

class DataStore {
  constructor() {
    this._state = null;
    this._varIdCounter = 0;
  }

  hasData() {
    return this._state !== null;
  }

  getState() {
    return this._state;
  }

  getMeta() {
    return this._state ? this._state.meta : null;
  }

  getVariables() {
    return this._state ? this._state.variables : [];
  }

  getVariableByName(name) {
    if (!this._state) return null;
    return this._state.variables.find((v) => v.name === name) || null;
  }

  /**
   * Resolves SPSS-style value label for a given variable & raw value.
   * Returns null if no custom label is defined for that value.
   */
  getValueLabel(varName, rawValue) {
    if (rawValue === null || rawValue === undefined) return null;
    const variable = this.getVariableByName(varName);
    if (!variable || !variable.valueLabels) return null;
    const key = String(rawValue);
    return Object.prototype.hasOwnProperty.call(variable.valueLabels, key)
      ? variable.valueLabels[key]
      : null;
  }

  /**
   * Recomputes summary statistics for a single variable in O(N).
   */
  _recomputeVariableStats(variable) {
    const col = this._state.columns[variable.name];
    const n = col.length;
    const isNum = variable.dataType === "number";
    const uniqueSet = new Set();

    let validCount = 0;
    let missingCount = 0;
    let minVal = Infinity;
    let maxVal = -Infinity;

    for (let i = 0; i < n; i++) {
      const val = col[i];
      if (val === null || val === undefined) {
        missingCount++;
        continue;
      }
      validCount++;
      uniqueSet.add(val);
      if (isNum) {
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
      }
    }

    variable.validCount = validCount;
    variable.missingCount = missingCount;
    variable.missingPct = n > 0 ? Number(((missingCount / n) * 100).toFixed(2)) : 0;
    variable.uniqueCount = uniqueSet.size;
    variable.min = isNum && validCount > 0 ? minVal : null;
    variable.max = isNum && validCount > 0 ? maxVal : null;
  }

  /**
   * Recomputes dataset-level row/column/missing totals from cached variable stats.
   */
  _recomputeGlobalMeta() {
    const vars = this._state.variables;
    let totalMissing = 0;
    let varsWithMissing = 0;

    for (const v of vars) {
      totalMissing += v.missingCount;
      if (v.missingCount > 0) varsWithMissing++;
    }

    const firstCol = vars.length > 0 ? this._state.columns[vars[0].name] : [];
    this._state.meta.rowCount = firstCol ? firstCol.length : 0;
    this._state.meta.colCount = vars.length;
    this._state.meta.totalMissingCells = totalMissing;
    this._state.meta.varsWithMissing = varsWithMissing;
  }

  /**
   * Creates a new blank editable dataset directly in memory.
   */
  createEmptyDataset({ name = "Untitled_Dataset", rows = 20, cols = 5 } = {}) {
    const safeRows = Math.max(1, Math.min(5000, Math.floor(Number(rows) || 20)));
    const safeCols = Math.max(1, Math.min(100, Math.floor(Number(cols) || 5)));
    const cleanName = String(name || "Untitled_Dataset").trim() || "Untitled_Dataset";

    const variables = [];
    const columns = {};
    this._varIdCounter = 0;

    for (let c = 0; c < safeCols; c++) {
      const colName = `Var_${c + 1}`;
      columns[colName] = new Array(safeRows).fill(null);
      variables.push({
        id: `v_${this._varIdCounter++}`,
        name: colName,
        label: colName,
        dataType: "number",
        measure: "scale",
        valueLabels: {},
        validCount: 0,
        missingCount: safeRows,
        missingPct: 100,
        uniqueCount: 0,
        min: null,
        max: null
      });
    }

    this._state = {
      meta: {
        id: `ds_${Date.now()}`,
        name: cleanName,
        source: "manual",
        sheetName: null,
        rowCount: safeRows,
        colCount: safeCols,
        totalMissingCells: safeRows * safeCols,
        varsWithMissing: safeCols,
        loadedAt: new Date().toISOString()
      },
      variables,
      columns
    };

    eventBus.emit(EVENTS.DATA_LOADED, this._state);
    return this._state;
  }

  loadFromMatrix(matrix, { name, source = "upload", sheetName = null }) {
    if (!Array.isArray(matrix) || matrix.length < 2) {
      throw new Error("Dataset must contain at least 1 header row and 1 data row.");
    }

    const headers = sanitizeHeaders(matrix[0]);
    const dataRows = matrix.slice(1);
    const rowCount = dataRows.length;
    const colCount = headers.length;

    const variables = [];
    const columns = {};
    let totalMissingCells = 0;
    let varsWithMissing = 0;
    this._varIdCounter = 0;

    for (let c = 0; c < colCount; c++) {
      const colName = headers[c];

      let nonMissingCount = 0;
      let numericCount = 0;
      for (let r = 0; r < rowCount; r++) {
        const raw = dataRows[r]?.[c];
        if (isMissingRaw(raw)) continue;
        nonMissingCount++;
        if (tryParseNumberImport(raw) !== null) numericCount++;
      }

      const isNumericCol = nonMissingCount > 0 && numericCount / nonMissingCount >= 0.85;
      const dataType = isNumericCol ? "number" : "string";

      const colArray = new Array(rowCount);
      const uniqueSet = new Set();
      let validCount = 0;
      let missingCount = 0;
      let minVal = Infinity;
      let maxVal = -Infinity;
      let allIntegers = true;

      for (let r = 0; r < rowCount; r++) {
        const raw = dataRows[r]?.[c];
        if (isMissingRaw(raw)) {
          colArray[r] = null;
          missingCount++;
          continue;
        }

        if (isNumericCol) {
          const num = tryParseNumberImport(raw);
          if (num === null) {
            colArray[r] = null;
            missingCount++;
          } else {
            colArray[r] = num;
            validCount++;
            uniqueSet.add(num);
            if (num < minVal) minVal = num;
            if (num > maxVal) maxVal = num;
            if (!Number.isInteger(num)) allIntegers = false;
          }
        } else {
          const str = String(raw).trim();
          colArray[r] = str;
          validCount++;
          uniqueSet.add(str);
        }
      }

      totalMissingCells += missingCount;
      if (missingCount > 0) varsWithMissing++;

      const uniqueCount = uniqueSet.size;
      const measure = detectMeasure(dataType, uniqueCount, allIntegers);

      columns[colName] = colArray;
      variables.push({
        id: `v_${this._varIdCounter++}`,
        name: colName,
        label: colName,
        dataType,
        measure,
        valueLabels: {},
        validCount,
        missingCount,
        missingPct: rowCount > 0 ? Number(((missingCount / rowCount) * 100).toFixed(2)) : 0,
        uniqueCount,
        min: isNumericCol && validCount > 0 ? minVal : null,
        max: isNumericCol && validCount > 0 ? maxVal : null
      });
    }

    this._state = {
      meta: {
        id: `ds_${Date.now()}`,
        name,
        source,
        sheetName,
        rowCount,
        colCount,
        totalMissingCells,
        varsWithMissing,
        loadedAt: new Date().toISOString()
      },
      variables,
      columns
    };

    eventBus.emit(EVENTS.DATA_LOADED, this._state);
    return this._state;
  }

  loadFromCSVText(csvText, metaOpts) {
    const matrix = parseCSVText(csvText);
    return this.loadFromMatrix(matrix, metaOpts);
  }

  async loadFromFile(file, { onSelectSheet } = {}) {
    const fileName = file.name;
    const ext = fileName.split(".").pop().toLowerCase();

    if (ext === "csv" || ext === "tsv" || ext === "txt") {
      const text = await file.text();
      return this.loadFromCSVText(text, {
        name: fileName,
        source: "upload",
        sheetName: null
      });
    }

    if (ext === "xlsx" || ext === "xls") {
      const XLSX = await loadSheetJS();
      const buffer = await file.arrayBuffer();
      const workbook = XLSX.read(buffer, { type: "array", raw: true });
      const sheetNames = workbook.SheetNames || [];

      if (sheetNames.length === 0) {
        throw new Error("This Excel file does not contain any readable worksheets.");
      }

      let chosenSheet = sheetNames[0];
      if (sheetNames.length > 1 && typeof onSelectSheet === "function") {
        chosenSheet = await onSelectSheet(sheetNames, fileName);
        if (!chosenSheet) return null;
      }

      const sheet = workbook.Sheets[chosenSheet];
      const matrix = XLSX.utils.sheet_to_json(sheet, {
        header: 1,
        defval: null,
        blankrows: false
      });

      return this.loadFromMatrix(matrix, {
        name: fileName,
        source: "upload",
        sheetName: chosenSheet
      });
    }

    throw new Error(`Unsupported file format ".${ext}". Please use CSV, TSV, XLSX, or XLS.`);
  }

  async loadPreset(presetMeta) {
    const csvUrl = new URL(`../../data/presets/${presetMeta.file}`, import.meta.url);
    const res = await fetch(csvUrl);
    if (!res.ok) {
      throw new Error(`Failed to load preset dataset "${presetMeta.file}" (HTTP ${res.status}).`);
    }
    const text = await res.text();
    const state = this.loadFromCSVText(text, {
      name: presetMeta.name,
      source: "preset",
      sheetName: null
    });

    // Apply optional preset value labels if declared in manifest.json
    if (presetMeta.defaultValueLabels && typeof presetMeta.defaultValueLabels === "object") {
      for (const [varName, map] of Object.entries(presetMeta.defaultValueLabels)) {
        const v = this.getVariableByName(varName);
        if (v) v.valueLabels = { ...map };
      }
      eventBus.emit(EVENTS.DATA_MUTATED, { type: "value-labels" });
    }
    return state;
  }

  /* ================= INTERACTIVE DATA & VARIABLE EDITING ================= */

  /**
   * Updates a single cell with strict type enforcement.
   * Numeric columns reject non-numeric strings; empty or missing tokens become null.
   */
  updateCell(varName, rowIndex, rawInput) {
    if (!this._state) throw new Error("No active dataset.");
    const variable = this.getVariableByName(varName);
    if (!variable) throw new Error(`Variable "${varName}" not found.`);

    const col = this._state.columns[varName];
    if (rowIndex < 0 || rowIndex >= col.length) {
      throw new Error("Row index out of bounds.");
    }

    const trimmed = String(rawInput ?? "").trim();
    let parsedValue;

    if (trimmed === "" || MISSING_TOKENS.has(trimmed.toLowerCase())) {
      parsedValue = null;
    } else if (variable.dataType === "number") {
      const num = Number(trimmed);
      if (!Number.isFinite(num)) {
        throw new Error(
          `Invalid input "${trimmed}" for numeric variable "${varName}". Enter a valid number or leave blank for missing.`
        );
      }
      parsedValue = num;
    } else {
      parsedValue = trimmed;
    }

    if (col[rowIndex] === parsedValue) return false;

    col[rowIndex] = parsedValue;
    this._recomputeVariableStats(variable);
    this._recomputeGlobalMeta();

    eventBus.emit(EVENTS.DATA_MUTATED, {
      type: "cell",
      varName,
      rowIndex,
      value: parsedValue
    });
    return true;
  }

  /**
   * Appends a new empty row (or inserts at a specific index).
   */
  addRow(atIndex = null) {
    if (!this._state) throw new Error("No active dataset.");
    const insertIdx =
      atIndex === null || atIndex < 0 || atIndex > this._state.meta.rowCount
        ? this._state.meta.rowCount
        : atIndex;

    for (const v of this._state.variables) {
      this._state.columns[v.name].splice(insertIdx, 0, null);
      this._recomputeVariableStats(v);
    }
    this._recomputeGlobalMeta();

    eventBus.emit(EVENTS.DATA_MUTATED, { type: "row-add", rowIndex: insertIdx });
    return insertIdx;
  }

  /**
   * Deletes a single row by its original row index.
   */
  deleteRow(rowIndex) {
    if (!this._state) throw new Error("No active dataset.");
    if (this._state.meta.rowCount <= 1) {
      throw new Error("Dataset must contain at least 1 row.");
    }
    if (rowIndex < 0 || rowIndex >= this._state.meta.rowCount) {
      throw new Error("Row index out of bounds.");
    }

    for (const v of this._state.variables) {
      this._state.columns[v.name].splice(rowIndex, 1);
      this._recomputeVariableStats(v);
    }
    this._recomputeGlobalMeta();

    eventBus.emit(EVENTS.DATA_MUTATED, { type: "row-delete", rowIndex });
  }

  /**
   * Adds a new variable column filled with null values.
   */
  addVariable({ name, dataType = "number", measure = "scale" }) {
    if (!this._state) throw new Error("No active dataset.");
    const cleanName = String(name ?? "").trim();
    if (!cleanName) throw new Error("Variable name cannot be empty.");
    if (this.getVariableByName(cleanName)) {
      throw new Error(`A variable named "${cleanName}" already exists.`);
    }

    const validType = dataType === "string" ? "string" : "number";
    let validMeasure = ["scale", "ordinal", "nominal"].includes(measure) ? measure : "scale";
    if (validType === "string" && validMeasure === "scale") {
      validMeasure = "nominal";
    }

    const rowCount = this._state.meta.rowCount;
    this._state.columns[cleanName] = new Array(rowCount).fill(null);

    const variable = {
      id: `v_${this._varIdCounter++}`,
      name: cleanName,
      label: cleanName,
      dataType: validType,
      measure: validMeasure,
      valueLabels: {},
      validCount: 0,
      missingCount: rowCount,
      missingPct: rowCount > 0 ? 100 : 0,
      uniqueCount: 0,
      min: null,
      max: null
    };

    this._state.variables.push(variable);
    this._recomputeGlobalMeta();

    eventBus.emit(EVENTS.DATA_MUTATED, { type: "col-add", varName: cleanName });
    return variable;
  }

  /**
   * Edits an existing variable's name, dataType (with strict conversion check), and measure.
   */
  updateVariable({ oldName, newName, dataType, measure }) {
    if (!this._state) throw new Error("No active dataset.");
    const variable = this.getVariableByName(oldName);
    if (!variable) throw new Error(`Variable "${oldName}" not found.`);

    const cleanName = String(newName ?? "").trim();
    if (!cleanName) throw new Error("Variable name cannot be empty.");
    if (cleanName !== oldName && this.getVariableByName(cleanName)) {
      throw new Error(`A variable named "${cleanName}" already exists.`);
    }

    const targetType = dataType === "string" ? "string" : "number";
    let targetMeasure = ["scale", "ordinal", "nominal"].includes(measure)
      ? measure
      : variable.measure;

    if (targetType === "string" && targetMeasure === "scale") {
      targetMeasure = "nominal";
    }

    const col = this._state.columns[oldName];

    // Strict conversion check if changing String -> Numeric
    if (variable.dataType === "string" && targetType === "number") {
      const converted = new Array(col.length);
      for (let i = 0; i < col.length; i++) {
        const val = col[i];
        if (val === null || val === undefined) {
          converted[i] = null;
          continue;
        }
        const num = Number(String(val).trim());
        if (!Number.isFinite(num)) {
          throw new Error(
            `Cannot convert "${oldName}" to Numeric: non-numeric value "${val}" found at row ${i + 1}.`
          );
        }
        converted[i] = num;
      }
      this._state.columns[oldName] = converted;
      // Clean non-numeric value label keys if any
      const nextLabels = {};
      for (const [k, lbl] of Object.entries(variable.valueLabels || {})) {
        const n = Number(k);
        if (Number.isFinite(n)) nextLabels[String(n)] = lbl;
      }
      variable.valueLabels = nextLabels;
    } else if (variable.dataType === "number" && targetType === "string") {
      this._state.columns[oldName] = col.map((val) =>
        val === null || val === undefined ? null : String(val)
      );
    }

    // Rename key in columns map if changed
    if (cleanName !== oldName) {
      this._state.columns[cleanName] = this._state.columns[oldName];
      delete this._state.columns[oldName];
      variable.name = cleanName;
      variable.label = cleanName;
    }

    variable.dataType = targetType;
    variable.measure = targetMeasure;

    this._recomputeVariableStats(variable);
    this._recomputeGlobalMeta();

    eventBus.emit(EVENTS.DATA_MUTATED, {
      type: "col-update",
      oldName,
      newName: cleanName
    });
    return variable;
  }

  /**
   * Deletes a variable column from the dataset.
   */
  deleteVariable(varName) {
    if (!this._state) throw new Error("No active dataset.");
    if (this._state.variables.length <= 1) {
      throw new Error("Dataset must contain at least 1 variable.");
    }
    const idx = this._state.variables.findIndex((v) => v.name === varName);
    if (idx === -1) throw new Error(`Variable "${varName}" not found.`);

    this._state.variables.splice(idx, 1);
    delete this._state.columns[varName];
    this._recomputeGlobalMeta();

    eventBus.emit(EVENTS.DATA_MUTATED, { type: "col-delete", varName });
  }

  /**
   * Updates SPSS-style Value Labels dictionary for a variable.
   */
  setValueLabels(varName, labelsMap) {
    if (!this._state) throw new Error("No active dataset.");
    const variable = this.getVariableByName(varName);
    if (!variable) throw new Error(`Variable "${varName}" not found.`);

    const sanitized = {};
    for (const [rawKey, rawLabel] of Object.entries(labelsMap || {})) {
      const lbl = String(rawLabel ?? "").trim();
      const keyStr = String(rawKey ?? "").trim();
      if (!keyStr || !lbl) continue;

      if (variable.dataType === "number") {
        const num = Number(keyStr);
        if (!Number.isFinite(num)) {
          throw new Error(`Value "${keyStr}" must be numeric for variable "${varName}".`);
        }
        sanitized[String(num)] = lbl;
      } else {
        sanitized[keyStr] = lbl;
      }
    }

    variable.valueLabels = sanitized;
    eventBus.emit(EVENTS.DATA_MUTATED, { type: "value-labels", varName });
  }

  setVariableMeasure(varName, newMeasure) {
    if (!this._state) return;
    if (!["scale", "ordinal", "nominal"].includes(newMeasure)) return;

    const variable = this.getVariableByName(varName);
    if (!variable || variable.measure === newMeasure) return;

    if (variable.dataType === "string" && newMeasure === "scale") {
      eventBus.emit(EVENTS.TOAST, {
        type: "error",
        message: `Variable "${varName}" is String type and cannot be set to Scale.`
      });
      return;
    }

    variable.measure = newMeasure;
    eventBus.emit(EVENTS.VARIABLE_MEASURE_CHANGED, {
      name: varName,
      measure: newMeasure,
      variable
    });
  }

  clear() {
    this._state = null;
    eventBus.emit(EVENTS.DATA_CLOSED);
  }

  /**
   * Builds a DataContext snapshot for analysis modules (includes Value Label helpers).
   */
  createDataContext() {
    if (!this._state) return null;
    const state = this._state;

    return {
      meta: { ...state.meta },
      variables: state.variables.map((v) => ({
        ...v,
        valueLabels: { ...(v.valueLabels || {}) }
      })),
      getVariableMeta(varName) {
        const found = state.variables.find((v) => v.name === varName);
        return found ? { ...found, valueLabels: { ...(found.valueLabels || {}) } } : null;
      },
      getValueLabels(varName) {
        const found = state.variables.find((v) => v.name === varName);
        return found ? { ...(found.valueLabels || {}) } : {};
      },
      formatValueLabel(varName, value, missingText = "(Missing)") {
        if (value === null || value === undefined) return missingText;
        const found = state.variables.find((v) => v.name === varName);
        const key = String(value);
        if (found?.valueLabels && Object.prototype.hasOwnProperty.call(found.valueLabels, key)) {
          return found.valueLabels[key];
        }
        return key;
      },
      getColumn(varName) {
        const col = state.columns[varName];
        return col ? col.slice() : null;
      },
      getMatrix(varNames, { missing = "listwise" } = {}) {
        const cols = varNames.map((n) => state.columns[n]);
        if (cols.some((c) => !c)) {
          throw new Error("One or more variables were not found in DataStore.");
        }
        const nTotal = state.meta.rowCount;
        const rows = [];
        const usedIndices = [];

        for (let r = 0; r < nTotal; r++) {
          let hasNull = false;
          const rowVals = new Array(varNames.length);
          for (let c = 0; c < varNames.length; c++) {
            const v = cols[c][r];
            if (v === null || v === undefined) hasNull = true;
            rowVals[c] = v;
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

  exportAsCSV() {
    if (!this._state) return "";
    const { variables, columns, meta } = this._state;
    const escapeCell = (val) => {
      if (val === null || val === undefined) return "";
      const str = String(val);
      if (str.includes(",") || str.includes('"') || str.includes("\n")) {
        return `"${str.replace(/"/g, '""')}"`;
      }
      return str;
    };

    const lines = [variables.map((v) => escapeCell(v.name)).join(",")];
    for (let r = 0; r < meta.rowCount; r++) {
      const rowStr = variables.map((v) => escapeCell(columns[v.name][r])).join(",");
      lines.push(rowStr);
    }
    return lines.join("\r\n");
  }
}

export const dataStore = new DataStore();
