/**
 * ExportEngine — Mesin ekspor terpusat untuk seluruh output SAT.
 * Fitur sesuai SPEC.md v1.0 Bagian 10:
 * - Format sel terpusat (pvalue < .001, presisi desimal, teks)
 * - Copy Table (Rich HTML APA untuk MS Word + TSV untuk Excel)
 * - Export Word (.doc) dengan gaya tabel APA & konversi grafik SVG -> PNG otomatis
 * - Export Excel (.xlsx) menggunakan SheetJS lokal secara Lazy Load (angka numerik asli)
 * - Export Grafik (SVG vektor & PNG resolusi tinggi 3x)
 */
import { loadSheetJS } from "../core/dataStore.js";
import { eventBus, EVENTS } from "../core/eventBus.js";

/**
 * Pemformat nilai tunggal yang dipakai bersama oleh OutputRenderer dan ExportEngine.
 */
export function formatCellValue(value, colSpec = {}) {
  if (value === null || value === undefined || value === "") return "—";

  const format = colSpec.format || "text";
  const decimals = Number.isInteger(colSpec.decimals) ? colSpec.decimals : 3;

  if (format === "pvalue") {
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    if (num < 0.001) return "< .001";
    const str = num.toFixed(decimals);
    return str.startsWith("0.") ? str.slice(1) : str;
  }

  if (format === "integer") {
    const num = Number(value);
    return Number.isFinite(num) ? Math.round(num).toLocaleString("en-US") : "—";
  }

  if (format === "percent") {
    const num = Number(value);
    return Number.isFinite(num) ? `${num.toFixed(decimals)}%` : "—";
  }

  if (format === "number") {
    const num = Number(value);
    return Number.isFinite(num) ? num.toFixed(decimals) : "—";
  }

  return String(value);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Mengonversi blok table atau matrix menjadi HTML tabel APA mandiri (inline CSS untuk MS Word).
 */
export function buildApaTableHtml(block) {
  const titleHtml = block.title
    ? `<p style="font-family:Calibri,Arial,sans-serif;font-size:11pt;font-style:italic;font-weight:bold;margin:0 0 4pt 0;color:#000;">${escapeHtml(block.title)}</p>`
    : "";

  let theadCells = "";
  let tbodyRows = "";

  if (block.type === "table") {
    theadCells = (block.columns || [])
      .map((col) => {
        const align = col.align || (col.format === "text" ? "left" : "right");
        return `<th style="text-align:${align};padding:5pt 8pt;border-top:1.5pt solid #000;border-bottom:0.75pt solid #000;font-weight:bold;white-space:nowrap;">${escapeHtml(col.label)}</th>`;
      })
      .join("");

    tbodyRows = (block.rows || [])
      .map((row, rowIdx, arr) => {
        const isLast = rowIdx === arr.length - 1;
        const bottomBorder = isLast ? "border-bottom:1.5pt solid #000;" : "";
        const tds = (block.columns || [])
          .map((col) => {
            const align = col.align || (col.format === "text" ? "left" : "right");
            const display = formatCellValue(row[col.key], col);
            return `<td style="text-align:${align};padding:4pt 8pt;${bottomBorder}">${escapeHtml(display)}</td>`;
          })
          .join("");
        return `<tr>${tds}</tr>`;
      })
      .join("");
  } else if (block.type === "matrix") {
    const dec = Number.isInteger(block.decimals) ? block.decimals : 3;
    const headers = ["", ...(block.headers || [])];
    theadCells = headers
      .map((h, idx) => {
        const align = idx === 0 ? "left" : "right";
        return `<th style="text-align:${align};padding:5pt 8pt;border-top:1.5pt solid #000;border-bottom:0.75pt solid #000;font-weight:bold;">${escapeHtml(h)}</th>`;
      })
      .join("");

    tbodyRows = (block.rows || [])
      .map((row, rowIdx, arr) => {
        const isLast = rowIdx === arr.length - 1;
        const bottomBorder = isLast ? "border-bottom:1.5pt solid #000;" : "";
        const tds = row
          .map((cell, cIdx) => {
            const align = cIdx === 0 ? "left" : "right";
            const display =
              cIdx === 0
                ? String(cell ?? "")
                : formatCellValue(cell, { format: "number", decimals: dec });
            return `<td style="text-align:${align};padding:4pt 8pt;${bottomBorder}">${escapeHtml(display)}</td>`;
          })
          .join("");
        return `<tr>${tds}</tr>`;
      })
      .join("");
  }

  const footnotesHtml =
    Array.isArray(block.footnotes) && block.footnotes.length > 0
      ? block.footnotes
          .map(
            (fn) =>
              `<p style="font-family:Calibri,Arial,sans-serif;font-size:9.5pt;margin:4pt 0 0 0;color:#333;">${escapeHtml(fn)}</p>`
          )
          .join("")
      : "";

  return `
    <div style="margin-bottom:14pt;">
      ${titleHtml}
      <table style="border-collapse:collapse;width:100%;font-family:Calibri,Arial,sans-serif;font-size:10.5pt;color:#000;">
        <thead><tr>${theadCells}</tr></thead>
        <tbody>${tbodyRows}</tbody>
      </table>
      ${footnotesHtml}
    </div>
  `;
}

/**
 * Mengonversi blok table atau matrix menjadi TSV (Tab-Separated Values) untuk tempel langsung ke Excel.
 */
function buildBlockTSV(block) {
  const lines = [];
  if (block.type === "table") {
    const cols = block.columns || [];
    lines.push(cols.map((c) => c.label).join("\t"));
    for (const row of block.rows || []) {
      lines.push(cols.map((c) => formatCellValue(row[c.key], c)).join("\t"));
    }
  } else if (block.type === "matrix") {
    const dec = Number.isInteger(block.decimals) ? block.decimals : 3;
    lines.push(["", ...(block.headers || [])].join("\t"));
    for (const row of block.rows || []) {
      lines.push(
        row
          .map((cell, idx) =>
            idx === 0 ? String(cell ?? "") : formatCellValue(cell, { format: "number", decimals: dec })
          )
          .join("\t")
      );
    }
  }
  return lines.join("\n");
}

/**
 * Menyalin satu blok tabel/matriks dalam format ganda (Rich HTML APA + Plain TSV).
 */
export async function copyBlockToClipboard(block) {
  const html = buildApaTableHtml(block);
  const tsv = buildBlockTSV(block);

  try {
    if (navigator.clipboard && typeof ClipboardItem !== "undefined") {
      const item = new ClipboardItem({
        "text/html": new Blob([html], { type: "text/html" }),
        "text/plain": new Blob([tsv], { type: "text/plain" })
      });
      await navigator.clipboard.write([item]);
    } else if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(tsv);
    } else {
      const ta = document.createElement("textarea");
      ta.value = tsv;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    eventBus.emit(EVENTS.TOAST, {
      type: "success",
      message: `Tabel "${block.title || "Output"}" disalin (format APA untuk Word & TSV untuk Excel).`
    });
  } catch (err) {
    console.error("[ExportEngine] Copy gagal:", err);
    eventBus.emit(EVENTS.TOAST, {
      type: "error",
      message: "Gagal menyalin ke clipboard. Pastikan izin clipboard browser aktif."
    });
  }
}

/**
 * Mengonversi string SVG menjadi data URL PNG resolusi tinggi via offscreen Canvas.
 */
export function svgToPngDataUrl(svgString, scale = 2.5) {
  return new Promise((resolve, reject) => {
    const parser = new DOMParser();
    const doc = parser.parseFromString(svgString, "image/svg+xml");
    const svgEl = doc.querySelector("svg");
    if (!svgEl) {
      reject(new Error("Elemen SVG tidak valid."));
      return;
    }

    if (!svgEl.getAttribute("xmlns")) {
      svgEl.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    }

    let width = Number(svgEl.getAttribute("width")) || 0;
    let height = Number(svgEl.getAttribute("height")) || 0;
    const vb = svgEl.getAttribute("viewBox");
    if ((!width || !height) && vb) {
      const parts = vb.trim().split(/[\s,]+/).map(Number);
      if (parts.length === 4) {
        width = width || parts[2];
        height = height || parts[3];
      }
    }
    width = width || 600;
    height = height || 360;

    svgEl.setAttribute("width", String(width));
    svgEl.setAttribute("height", String(height));

    const serialized = new XMLSerializer().serializeToString(svgEl);
    const svgBlob = new Blob([serialized], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(svgBlob);

    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0, width, height);
      URL.revokeObjectURL(url);
      resolve({ dataUrl: canvas.toDataURL("image/png"), width, height });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Gagal merender SVG ke PNG."));
    };
    img.src = url;
  });
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/**
 * Mengekspor satu atau seluruh Analysis Instances ke dokumen Word (.doc) bergaya APA.
 */
export async function exportInstancesToWord(instances, filename = "SAT_Output.doc") {
  if (!instances || instances.length === 0) {
    eventBus.emit(EVENTS.TOAST, { type: "info", message: "Belum ada hasil analisis untuk diekspor." });
    return;
  }

  const sections = [];

  for (const inst of instances) {
    const out = inst.outputJson;
    const blockHtmls = [];

    for (const block of out.blocks || []) {
      if (block.type === "table" || block.type === "matrix") {
        blockHtmls.push(buildApaTableHtml(block));
      } else if (block.type === "chart" && block.svg) {
        try {
          const { dataUrl, width } = await svgToPngDataUrl(block.svg, 2);
          const displayW = Math.min(width, 540);
          const title = block.title
            ? `<p style="font-family:Calibri,Arial,sans-serif;font-size:11pt;font-style:italic;font-weight:bold;margin:0 0 4pt 0;">${escapeHtml(block.title)}</p>`
            : "";
          blockHtmls.push(
            `<div style="margin-bottom:14pt;">${title}<img src="${dataUrl}" width="${displayW}" style="display:block;border:1px solid #ddd;" /></div>`
          );
        } catch (_) {
          // Lewati jika gagal konversi grafik
        }
      } else if (block.type === "notice") {
        blockHtmls.push(
          `<p style="font-family:Calibri,Arial,sans-serif;font-size:9.5pt;color:#555;margin:4pt 0 10pt 0;"><em>${escapeHtml(block.message)}</em></p>`
        );
      }
    }

    const subtitle = out.subtitle
      ? `<p style="font-family:Calibri,Arial,sans-serif;font-size:10pt;color:#444;margin:0 0 10pt 0;">${escapeHtml(out.subtitle)}</p>`
      : "";

    sections.push(`
      <div style="margin-bottom:22pt;">
        <h2 style="font-family:Calibri,Arial,sans-serif;font-size:14pt;color:#102a43;margin:0 0 3pt 0;">${escapeHtml(out.title || inst.moduleName)}</h2>
        ${subtitle}
        ${blockHtmls.join("\n")}
      </div>
    `);
  }

  const docHtml = `
    <html xmlns:o="urn:schemas-microsoft-com:office:office"
          xmlns:w="urn:schemas-microsoft-com:office:word"
          xmlns="http://www.w3.org/TR/REC-html40">
    <head>
      <meta charset="utf-8" />
      <title>SAT Output</title>
    </head>
    <body style="font-family:Calibri,Arial,sans-serif;">
      ${sections.join("<hr style='border:none;border-top:1px solid #cbd5e1;margin:16pt 0;' />")}
    </body>
    </html>
  `;

  const blob = new Blob(["\ufeff", docHtml], { type: "application/msword;charset=utf-8" });
  triggerDownload(blob, filename);
  eventBus.emit(EVENTS.TOAST, { type: "success", message: `Dokumen Word "${filename}" berhasil diunduh.` });
}

/**
 * Membuat nama worksheet Excel yang valid (maks 31 karakter, bebas karakter terlarang, unik).
 */
function makeUniqueSheetName(rawTitle, usedNames) {
  let clean = String(rawTitle || "Output")
    .replace(/[:\\/?*[\]]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!clean) clean = "Sheet";

  let candidate = clean.slice(0, 31);
  let counter = 2;
  while (usedNames.has(candidate.toLowerCase())) {
    const suffix = `_${counter}`;
    candidate = `${clean.slice(0, 31 - suffix.length)}${suffix}`;
    counter++;
  }
  usedNames.add(candidate.toLowerCase());
  return candidate;
}

/**
 * Mengekspor satu atau seluruh Analysis Instances ke Excel (.xlsx) dengan tipe angka numerik asli.
 */
export async function exportInstancesToExcel(instances, filename = "SAT_Output.xlsx") {
  if (!instances || instances.length === 0) {
    eventBus.emit(EVENTS.TOAST, { type: "info", message: "Belum ada hasil analisis untuk diekspor." });
    return;
  }

  try {
    const XLSX = await loadSheetJS();
    const wb = XLSX.utils.book_new();
    const usedNames = new Set();
    let sheetCount = 0;

    for (const inst of instances) {
      const out = inst.outputJson;
      for (const block of out.blocks || []) {
        if (block.type !== "table" && block.type !== "matrix") continue;

        const aoa = [];
        if (block.title) aoa.push([block.title]);

        if (block.type === "table") {
          const cols = block.columns || [];
          aoa.push(cols.map((c) => c.label));
          for (const row of block.rows || []) {
            aoa.push(
              cols.map((c) => {
                const raw = row[c.key];
                if (raw === null || raw === undefined) return null;
                if (["number", "integer", "pvalue", "percent"].includes(c.format)) {
                  const num = Number(raw);
                  return Number.isFinite(num) ? num : raw;
                }
                return raw;
              })
            );
          }
        } else if (block.type === "matrix") {
          aoa.push(["", ...(block.headers || [])]);
          for (const row of block.rows || []) {
            aoa.push(
              row.map((cell, idx) => {
                if (idx === 0 || cell === null || cell === undefined) return cell;
                const num = Number(cell);
                return Number.isFinite(num) ? num : cell;
              })
            );
          }
        }

        if (Array.isArray(block.footnotes) && block.footnotes.length > 0) {
          aoa.push([]);
          for (const fn of block.footnotes) aoa.push([fn]);
        }

        const ws = XLSX.utils.aoa_to_sheet(aoa);
        const sheetName = makeUniqueSheetName(block.title || inst.moduleName, usedNames);
        XLSX.utils.book_append_sheet(wb, ws, sheetName);
        sheetCount++;
      }
    }

    if (sheetCount === 0) {
      eventBus.emit(EVENTS.TOAST, { type: "info", message: "Tidak ada blok tabel untuk diekspor ke Excel." });
      return;
    }

    const outBytes = XLSX.write(wb, { bookType: "xlsx", type: "array" });
    const blob = new Blob([outBytes], {
      type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    });
    triggerDownload(blob, filename);
    eventBus.emit(EVENTS.TOAST, { type: "success", message: `File Excel "${filename}" berhasil diunduh.` });
  } catch (err) {
    console.error("[ExportEngine] Export Excel gagal:", err);
    eventBus.emit(EVENTS.TOAST, { type: "error", message: err.message || "Gagal mengekspor ke Excel." });
  }
}

export function downloadChartSVG(svgString, filename = "SAT_Chart.svg") {
  const blob = new Blob([svgString], { type: "image/svg+xml;charset=utf-8" });
  triggerDownload(blob, filename);
}

export async function downloadChartPNG(svgString, filename = "SAT_Chart.png") {
  try {
    const { dataUrl } = await svgToPngDataUrl(svgString, 3);
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } catch (err) {
    eventBus.emit(EVENTS.TOAST, { type: "error", message: err.message || "Gagal mengunduh PNG." });
  }
}
