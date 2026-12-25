/**
 * DataStore — Single Source of Truth untuk dataset SAT.
 * Fitur:
 * - Parser CSV/TSV tangguh (auto-detect delimiter, quoted strings, BOM cleanup)
 * - Lazy loader SheetJS lokal (./libs/xlsx.mjs) khusus saat buka file Excel
 * - Normalisasi missing values -> null
 * - Single-pass O(N) precomputation metadata variabel (Valid, Missing, Unique, Min, Max)
 * - Penyedia objek DataContext untuk modul analisis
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

/**
 * Memuat SheetJS lokal secara Lazy Loading menggunakan relative URL (aman di GitHub Pages).
 */
export async function loadSheetJS() {
  if (cachedXLSX) return cachedXLSX;
  try {
    const xlsxUrl = new URL("../../libs/xlsx.mjs", import.meta.url);
    const mod = await import(xlsxUrl.href);
    cachedXLSX = mod.default || mod;
    return cachedXLSX;
  } catch (err) {
    throw new Error(
      "Berkas SheetJS lokal (libs/xlsx.mjs) tidak ditemukan atau gagal dimuat. " +
      "Unduh xlsx.mjs resmi dari SheetJS lalu simpan di folder libs/xlsx.mjs."
    );
  }
}

/**
 * Deteksi otomatis pemisah kolom CSV (koma, titik koma, atau tab).
 */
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

    // Semakin konsisten jumlah pemisah di tiap baris, semakin tinggi skornya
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
      if (inQuotes && line[i + 1] === '"') {
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (!inQuotes && ch === delim) {
      count++;
    }
  }
  return count;
}

/**
 * Parser CSV standar RFC-4180 (mendukung nilai berkutip, kutip ganda, dan newline di dalam kutip).
 */
function parseCSVText(rawText) {
  // Bersihkan UTF-8 BOM jika ada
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
        if (ch === "\r" && text[i + 1] === "\n") {
          i++;
        }
        row.push(field);
        rows.push(row);
        row = [];
        field = "";
      } else {
        field += ch;
      }
    }
  }

  // Sisa karakter baris terakhir
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  // Buang baris benar-benar kosong di akhir atau tengah
  return rows.filter((r) => r.some((cell) => String(cell ?? "").trim() !== ""));
}

/**
 * Membersihkan & memastikan keunikan nama header kolom.
 */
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

/**
 * Memeriksa apakah nilai mentah tergolong missing value.
 */
function isMissingRaw(val) {
  if (val === null || val === undefined) return true;
  if (typeof val === "number") return Number.isNaN(val) || !Number.isFinite(val);
  const str = String(val).trim();
  return MISSING_TOKENS.has(str.toLowerCase());
}

/**
 * Mengubah string/nilai angka menjadi float secara aman.
 * Menolak string dengan nol di depan seperti "0012" (biasanya kode ID).
 */
function tryParseNumber(val) {
  if (typeof val === "number") {
    return Number.isFinite(val) ? val : null;
  }
  const str = String(val).trim();
  if (!str) return null;
  if (/^0\d+$/.test(str)) return null; // Lindungi kode ID berawalan 0
  const num = Number(str);
  return Number.isFinite(num) ? num : null;
}

/**
 * Heuristik deteksi skala pengukuran (scale / ordinal / nominal).
 */
function detectMeasure(dataType, uniqueCount, allIntegers) {
  if (dataType !== "number") return "nominal";
  if (uniqueCount <= 2) return "nominal";
  if (allIntegers && uniqueCount <= 7) return "ordinal";
  return "scale";
}

class DataStore {
  constructor() {
    this._state = null;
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
   * Membangun struktur columnar + single-pass metadata dari matriks 2D (baris 0 = header).
   */
  loadFromMatrix(matrix, { name, source = "upload", sheetName = null }) {
    if (!Array.isArray(matrix) || matrix.length < 2) {
      throw new Error("Dataset harus memiliki minimal 1 baris header dan 1 baris data.");
    }

    const headers = sanitizeHeaders(matrix[0]);
    const dataRows = matrix.slice(1);
    const rowCount = dataRows.length;
    const colCount = headers.length;

    const variables = [];
    const columns = {};
    let totalMissingCells = 0;
    let varsWithMissing = 0;

    for (let c = 0; c < colCount; c++) {
      const colName = headers[c];

      // Putaran cepat 1: klasifikasi tipe data kolom (number vs string)
      let nonMissingCount = 0;
      let numericCount = 0;
      for (let r = 0; r < rowCount; r++) {
        const raw = dataRows[r]?.[c];
        if (isMissingRaw(raw)) continue;
        nonMissingCount++;
        if (tryParseNumber(raw) !== null) numericCount++;
      }

      const isNumericCol = nonMissingCount > 0 && numericCount / nonMissingCount >= 0.85;
      const dataType = isNumericCol ? "number" : "string";

      // Putaran 2: normalisasi array kolom + precompute metadata O(N)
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
          const num = tryParseNumber(raw);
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
        id: `v_${c}`,
        name: colName,
        label: colName,
        dataType,
        measure,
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

  /**
   * Memuat dataset dari teks CSV/TSV.
   */
  loadFromCSVText(csvText, metaOpts) {
    const matrix = parseCSVText(csvText);
    return this.loadFromMatrix(matrix, metaOpts);
  }

  /**
   * Membaca berkas lokal (CSV/TSV/TXT atau XLSX/XLS).
   * Jika file Excel memiliki >1 sheet, memanggil callback onSelectSheet(sheetNames) -> Promise<string|null>.
   */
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
        throw new Error("File Excel tidak memiliki worksheet yang dapat dibaca.");
      }

      let chosenSheet = sheetNames[0];
      if (sheetNames.length > 1 && typeof onSelectSheet === "function") {
        chosenSheet = await onSelectSheet(sheetNames, fileName);
        if (!chosenSheet) return null; // Dibatalkan pengguna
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

    throw new Error(`Format file ".${ext}" tidak didukung. Gunakan CSV, TSV, XLSX, atau XLS.`);
  }

  /**
   * Memuat Master Preset dari folder ./data/presets/
   */
  async loadPreset(presetMeta) {
    const csvUrl = new URL(`../../data/presets/${presetMeta.file}`, import.meta.url);
    const res = await fetch(csvUrl);
    if (!res.ok) {
      throw new Error(`Gagal memuat dataset preset "${presetMeta.file}" (HTTP ${res.status}).`);
    }
    const text = await res.text();
    return this.loadFromCSVText(text, {
      name: presetMeta.name,
      source: "preset",
      sheetName: null
    });
  }

  /**
   * Mengubah skala pengukuran (scale / ordinal / nominal) tanpa memodifikasi data mentah.
   */
  setVariableMeasure(varName, newMeasure) {
    if (!this._state) return;
    if (!["scale", "ordinal", "nominal"].includes(newMeasure)) return;

    const variable = this.getVariableByName(varName);
    if (!variable || variable.measure === newMeasure) return;

    // Variabel bertipe string tidak boleh diubah menjadi scale
    if (variable.dataType === "string" && newMeasure === "scale") {
      eventBus.emit(EVENTS.TOAST, {
        type: "error",
        message: `Variabel "${varName}" bertipe teks (string) sehingga tidak dapat diubah ke skala Scale.`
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

  /**
   * Menutup dataset aktif dan membersihkan memori.
   */
  clear() {
    this._state = null;
    eventBus.emit(EVENTS.DATA_CLOSED);
  }

  /**
   * Menyediakan objek DataContext standar sesuai SPEC.md untuk modul analisis (Tahap 2+).
   */
  createDataContext() {
    if (!this._state) return null;
    const state = this._state;

    return {
      meta: { ...state.meta },
      variables: state.variables.map((v) => ({ ...v })),
      getVariableMeta(varName) {
        const found = state.variables.find((v) => v.name === varName);
        return found ? { ...found } : null;
      },
      getColumn(varName) {
        const col = state.columns[varName];
        return col ? col.slice() : null;
      },
      /**
       * Mengambil matriks observasi untuk beberapa variabel dengan dukungan listwise deletion.
       */
      getMatrix(varNames, { missing = "listwise" } = {}) {
        const cols = varNames.map((n) => state.columns[n]);
        if (cols.some((c) => !c)) {
          throw new Error("Satu atau lebih variabel tidak ditemukan di DataStore.");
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

  /**
   * Mengekspor dataset aktif saat ini ke format teks CSV.
   */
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
