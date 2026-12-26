/**
 * Descriptive Statistics — Built-in Module (SAT v1.2, 100% English + Value Labels).
 * Uses dataContext.formatValueLabel() automatically for Split By and Frequency Tables.
 */
import { studentTQuantile } from "../../core/math/distributions.js";

function quantileType7(sorted, p) {
  const n = sorted.length;
  if (n === 0) return null;
  if (n === 1) return sorted[0];
  const h = (n - 1) * p;
  const lo = Math.floor(h);
  const hi = Math.ceil(h);
  const frac = h - lo;
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

function computeMode(values) {
  const counts = new Map();
  let maxFreq = 0;
  let modeVal = null;
  for (const v of values) {
    const c = (counts.get(v) || 0) + 1;
    counts.set(v, c);
    if (c > maxFreq) {
      maxFreq = c;
      modeVal = v;
    }
  }
  return maxFreq > 1 ? modeVal : null;
}

function summarizeNumeric(values, totalN, ciLevel = 95) {
  const valid = values.filter((v) => typeof v === "number" && Number.isFinite(v));
  const n = valid.length;
  const missing = totalN - n;

  if (n === 0) {
    return { valid: 0, missing, mean: null, seMean: null, ciLower: null, ciUpper: null, median: null, mode: null, sd: null, variance: null, min: null, max: null, range: null, q1: null, q3: null, iqr: null, skewness: null, kurtosis: null };
  }

  const sorted = valid.slice().sort((a, b) => a - b);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += sorted[i];
  const mean = sum / n;

  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = sorted[i] - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }

  const variance = n > 1 ? m2 / (n - 1) : null;
  const sd = variance !== null ? Math.sqrt(variance) : null;
  const seMean = sd !== null ? sd / Math.sqrt(n) : null;

  let ciLower = null;
  let ciUpper = null;
  if (seMean !== null && n > 1) {
    const alpha = 1 - Math.min(99.9, Math.max(50, ciLevel)) / 100;
    const tCrit = studentTQuantile(1 - alpha / 2, n - 1);
    ciLower = mean - tCrit * seMean;
    ciUpper = mean + tCrit * seMean;
  }

  let skewness = null;
  if (n > 2 && sd > 0) {
    const s3 = sd * sd * sd;
    skewness = (n / ((n - 1) * (n - 2))) * (m3 / s3);
  }

  let kurtosis = null;
  if (n > 3 && sd > 0) {
    const s4 = variance * variance;
    const term1 = ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * (m4 / s4);
    const term2 = (3 * (n - 1) * (n - 1)) / ((n - 2) * (n - 3));
    kurtosis = term1 - term2;
  }

  const min = sorted[0];
  const max = sorted[n - 1];
  const q1 = quantileType7(sorted, 0.25);
  const median = quantileType7(sorted, 0.5);
  const q3 = quantileType7(sorted, 0.75);

  return {
    valid: n,
    missing,
    mean,
    seMean,
    ciLower,
    ciUpper,
    median,
    mode: computeMode(sorted),
    sd,
    variance,
    min,
    max,
    range: max - min,
    q1,
    q3,
    iqr: q3 - q1,
    skewness,
    kurtosis
  };
}

function buildHistogramSVG(varName, values) {
  const valid = values.filter((v) => typeof v === "number" && Number.isFinite(v));
  if (valid.length < 2) return null;

  const minVal = Math.min(...valid);
  const maxVal = Math.max(...valid);
  if (minVal === maxVal) return null;

  const k = Math.max(5, Math.min(20, Math.ceil(Math.log2(valid.length) + 1)));
  const binWidth = (maxVal - minVal) / k;
  const counts = new Array(k).fill(0);

  for (const v of valid) {
    let idx = Math.floor((v - minVal) / binWidth);
    if (idx >= k) idx = k - 1;
    counts[idx]++;
  }

  const maxCount = Math.max(...counts, 1);
  const W = 560;
  const H = 260;
  const pad = { top: 20, right: 20, bottom: 44, left: 52 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const barW = plotW / k;

  const esc = (s) =>
    String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const bars = counts
    .map((c, i) => {
      const h = (c / maxCount) * plotH;
      const x = pad.left + i * barW;
      const y = pad.top + plotH - h;
      return `<rect x="${(x + 1).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1, barW - 2).toFixed(1)}" height="${h.toFixed(1)}" fill="#1a659e" fill-opacity="0.82" stroke="#102a43" stroke-width="0.6" />`;
    })
    .join("");

  const yTicks = [];
  for (let i = 0; i <= 4; i++) {
    const val = Math.round((maxCount * i) / 4);
    const y = pad.top + plotH - (plotH * i) / 4;
    yTicks.push(
      `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1" />` +
      `<text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${val}</text>`
    );
  }

  const xTicks = [];
  for (let i = 0; i <= 4; i++) {
    const val = minVal + ((maxVal - minVal) * i) / 4;
    const x = pad.left + (plotW * i) / 4;
    xTicks.push(
      `<line x1="${x.toFixed(1)}" y1="${pad.top + plotH}" x2="${x.toFixed(1)}" y2="${pad.top + plotH + 4}" stroke="#334155" stroke-width="1" />` +
      `<text x="${x.toFixed(1)}" y="${pad.top + plotH + 17}" text-anchor="middle" font-size="10" fill="#475569">${Number(val.toFixed(2))}</text>`
    );
  }

  return `
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:-apple-system,Segoe UI,sans-serif;background:#ffffff;">
      ${yTicks.join("")}
      ${bars}
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#1e293b" stroke-width="1.2" />
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="#1e293b" stroke-width="1.2" />
      ${xTicks.join("")}
      <text x="${(pad.left + plotW / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#102a43">${esc(varName)}</text>
      <text x="15" y="${(pad.top + plotH / 2).toFixed(1)}" text-anchor="middle" font-size="11" fill="#475569" transform="rotate(-90 15 ${(pad.top + plotH / 2).toFixed(1)})">Count</text>
    </svg>
  `.trim();
}

export default {
  meta: {
    id: "descriptive-stats",
    name: "Descriptive Statistics",
    category: "descriptives",
    engine: "js-sync",
    version: "1.2.0",
    customPanel: false
  },

  slots: [
    {
      id: "variables",
      label: "Variables",
      multiple: true,
      required: true,
      minItems: 1,
      allowedMeasures: ["scale", "ordinal", "nominal"]
    },
    {
      id: "splitBy",
      label: "Split By (Optional)",
      multiple: false,
      required: false,
      allowedMeasures: ["nominal", "ordinal"]
    }
  ],

  options: [
    {
      group: "Central Tendency",
      collapsed: false,
      items: [
        { id: "mean", type: "checkbox", label: "Mean", default: true },
        { id: "median", type: "checkbox", label: "Median", default: true },
        { id: "mode", type: "checkbox", label: "Mode", default: false }
      ]
    },
    {
      group: "Dispersion",
      collapsed: false,
      items: [
        { id: "sd", type: "checkbox", label: "Std. Deviation", default: true },
        { id: "variance", type: "checkbox", label: "Variance", default: false },
        { id: "minMax", type: "checkbox", label: "Minimum & Maximum", default: true },
        { id: "range", type: "checkbox", label: "Range", default: false },
        { id: "iqr", type: "checkbox", label: "IQR (Q3 − Q1)", default: false },
        { id: "seMean", type: "checkbox", label: "Std. Error of Mean", default: false },
        { id: "ciMean", type: "checkbox", label: "Confidence Interval of Mean", default: false },
        { id: "ciLevel", type: "number", label: "Interval (%)", default: 95, min: 50, max: 99.9, step: 1, dependsOn: "ciMean" }
      ]
    },
    {
      group: "Distribution & Quartiles",
      collapsed: true,
      items: [
        { id: "quartiles", type: "checkbox", label: "Quartiles (25th, 50th, 75th)", default: false },
        { id: "skewness", type: "checkbox", label: "Skewness (G1)", default: false },
        { id: "kurtosis", type: "checkbox", label: "Excess Kurtosis (G2)", default: false }
      ]
    },
    {
      group: "Tables & Plots",
      collapsed: false,
      items: [
        { id: "freqNominal", type: "checkbox", label: "Frequency tables (Nominal / Ordinal)", default: true },
        { id: "histogram", type: "checkbox", label: "Distribution plots (Histogram SVG)", default: false }
      ]
    }
  ],

  validate(dataContext, config) {
    const errors = [];
    const vars = config.slots?.variables || [];
    if (vars.length === 0) {
      errors.push("Select at least 1 variable in the Variables slot.");
    }
    const ciLevel = Number(config.options?.ciLevel ?? 95);
    if (config.options?.ciMean && (!Number.isFinite(ciLevel) || ciLevel < 50 || ciLevel >= 100)) {
      errors.push("Confidence Interval (%) must be between 50 and 99.9.");
    }
    return { valid: errors.length === 0, errors, warnings: [] };
  },

  async run(dataContext, config) {
    const selectedVars = config.slots.variables || [];
    const splitVar = config.slots.splitBy || null;
    const opts = config.options || {};
    const totalRows = dataContext.meta.rowCount;
    const blocks = [];

    // Group rows by raw code (preserves natural/numeric ordering), display formatted Value Label
    const groups = [];
    if (splitVar) {
      const splitCol = dataContext.getColumn(splitVar);
      const groupMap = new Map();
      const missingIndices = [];

      for (let i = 0; i < totalRows; i++) {
        const raw = splitCol[i];
        if (raw === null || raw === undefined) {
          missingIndices.push(i);
        } else {
          const rawKey = String(raw);
          if (!groupMap.has(rawKey)) {
            groupMap.set(rawKey, {
              rawKey,
              label: dataContext.formatValueLabel(splitVar, raw),
              indices: []
            });
          }
          groupMap.get(rawKey).indices.push(i);
        }
      }

      const sortedEntries = Array.from(groupMap.values()).sort((a, b) =>
        a.rawKey.localeCompare(b.rawKey, undefined, { numeric: true })
      );
      for (const entry of sortedEntries) {
        groups.push({ label: entry.label, indices: entry.indices });
      }
      if (missingIndices.length > 0) {
        groups.push({ label: "(Missing)", indices: missingIndices });
      }
    } else {
      groups.push({
        label: null,
        indices: Array.from({ length: totalRows }, (_, i) => i)
      });
    }

    // 1. Main Descriptive Statistics Table (numeric variables)
    const numericVars = selectedVars.filter(
      (name) => dataContext.getVariableMeta(name)?.dataType === "number"
    );

    if (numericVars.length > 0) {
      const columns = [{ key: "variable", label: "Variable", align: "left", format: "text" }];
      if (splitVar) {
        columns.push({ key: "group", label: splitVar, align: "left", format: "text" });
      }
      columns.push(
        { key: "valid", label: "Valid", align: "right", format: "integer" },
        { key: "missing", label: "Missing", align: "right", format: "integer" }
      );

      if (opts.mean) columns.push({ key: "mean", label: "Mean", align: "right", format: "number", decimals: 3 });
      if (opts.seMean) columns.push({ key: "seMean", label: "SE Mean", align: "right", format: "number", decimals: 3 });
      if (opts.ciMean) {
        const lvl = Number(opts.ciLevel || 95);
        columns.push(
          { key: "ciLower", label: `${lvl}% CI Lower`, align: "right", format: "number", decimals: 3 },
          { key: "ciUpper", label: `${lvl}% CI Upper`, align: "right", format: "number", decimals: 3 }
        );
      }
      if (opts.median) columns.push({ key: "median", label: "Median", align: "right", format: "number", decimals: 3 });
      if (opts.mode) columns.push({ key: "mode", label: "Mode", align: "right", format: "number", decimals: 3 });
      if (opts.sd) columns.push({ key: "sd", label: "Std. Deviation", align: "right", format: "number", decimals: 3 });
      if (opts.variance) columns.push({ key: "variance", label: "Variance", align: "right", format: "number", decimals: 3 });
      if (opts.skewness) columns.push({ key: "skewness", label: "Skewness", align: "right", format: "number", decimals: 3 });
      if (opts.kurtosis) columns.push({ key: "kurtosis", label: "Kurtosis", align: "right", format: "number", decimals: 3 });
      if (opts.range) columns.push({ key: "range", label: "Range", align: "right", format: "number", decimals: 3 });
      if (opts.minMax) {
        columns.push(
          { key: "min", label: "Minimum", align: "right", format: "number", decimals: 3 },
          { key: "max", label: "Maximum", align: "right", format: "number", decimals: 3 }
        );
      }
      if (opts.quartiles) {
        columns.push(
          { key: "q1", label: "25th perc.", align: "right", format: "number", decimals: 3 },
          { key: "q3", label: "75th perc.", align: "right", format: "number", decimals: 3 }
        );
      }
      if (opts.iqr) columns.push({ key: "iqr", label: "IQR", align: "right", format: "number", decimals: 3 });

      const rows = [];
      for (const varName of numericVars) {
        const col = dataContext.getColumn(varName);
        for (const grp of groups) {
          const subset = grp.indices.map((i) => col[i]);
          const stats = summarizeNumeric(subset, grp.indices.length, opts.ciLevel);
          rows.push({
            variable: varName,
            group: grp.label,
            ...stats
          });
        }
      }

      blocks.push({
        id: "tbl_descriptives",
        type: "table",
        title: "Descriptive Statistics",
        columns,
        rows,
        footnotes: [
          "Note. Quantiles follow Type 7 (R/JASP default); Skewness (G₁) and Excess Kurtosis (G₂) apply sample bias correction."
        ]
      });
    }

    // 2. Frequency Tables (Nominal / Ordinal — displays SPSS-style Value Labels)
    if (opts.freqNominal) {
      const catVars = selectedVars.filter((name) => {
        const m = dataContext.getVariableMeta(name)?.measure;
        return m === "nominal" || m === "ordinal";
      });

      for (const varName of catVars) {
        const col = dataContext.getColumn(varName);
        const counts = new Map();
        let validTotal = 0;
        let missingTotal = 0;

        for (let i = 0; i < totalRows; i++) {
          const raw = col[i];
          if (raw === null || raw === undefined) {
            missingTotal++;
          } else {
            const rawKey = String(raw);
            if (!counts.has(rawKey)) {
              counts.set(rawKey, {
                rawKey,
                displayLabel: dataContext.formatValueLabel(varName, raw),
                freq: 0
              });
            }
            counts.get(rawKey).freq++;
            validTotal++;
          }
        }

        const levels = Array.from(counts.values()).sort((a, b) =>
          a.rawKey.localeCompare(b.rawKey, undefined, { numeric: true })
        );

        const freqRows = [];
        let cumPct = 0;
        for (const entry of levels) {
          const f = entry.freq;
          const pct = (f / totalRows) * 100;
          const validPct = validTotal > 0 ? (f / validTotal) * 100 : 0;
          cumPct += validPct;
          freqRows.push({
            level: entry.displayLabel,
            freq: f,
            pct,
            validPct,
            cumPct
          });
        }

        if (missingTotal > 0) {
          freqRows.push({
            level: "Missing",
            freq: missingTotal,
            pct: (missingTotal / totalRows) * 100,
            validPct: null,
            cumPct: null
          });
        }

        freqRows.push({
          level: "Total",
          freq: totalRows,
          pct: 100,
          validPct: validTotal > 0 ? 100 : null,
          cumPct: null
        });

        blocks.push({
          id: `tbl_freq_${varName}`,
          type: "table",
          title: `Frequencies for ${varName}`,
          columns: [
            { key: "level", label: varName, align: "left", format: "text" },
            { key: "freq", label: "Frequency", align: "right", format: "integer" },
            { key: "pct", label: "Percent", align: "right", format: "number", decimals: 2 },
            { key: "validPct", label: "Valid Percent", align: "right", format: "number", decimals: 2 },
            { key: "cumPct", label: "Cumulative Percent", align: "right", format: "number", decimals: 2 }
          ],
          rows: freqRows,
          footnotes: []
        });
      }
    }

    // 3. Distribution Plots (SVG Histogram)
    if (opts.histogram && numericVars.length > 0) {
      for (const varName of numericVars) {
        const col = dataContext.getColumn(varName);
        const svg = buildHistogramSVG(varName, col);
        if (svg) {
          blocks.push({
            id: `plt_hist_${varName}`,
            type: "chart",
            title: `Distribution Plot — ${varName}`,
            renderType: "svg",
            svg,
            footnotes: []
          });
        }
      }
    }

    if (blocks.length === 0) {
      blocks.push({
        id: "ntc_empty",
        type: "notice",
        level: "warning",
        message: "No tables were generated. Enable Frequency tables for string/nominal variables."
      });
    }

    return {
      title: "Descriptive Statistics",
      subtitle: splitVar ? `Split by: ${splitVar}` : `Variables: ${selectedVars.join(", ")}`,
      meta: {
        nUsed: totalRows,
        nExcluded: 0
      },
      blocks
    };
  }
};
