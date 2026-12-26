/**
 * js/modules/hypothesis/rmPanel.js
 * SPSS/JASP-Style Custom Configuration Panel for Repeated Measures GLM
 * (RM-ANOVA, RM-MANOVA, RM-ANCOVA, RM-MANCOVA).
 */

const STYLE_ID = "sat-rm-panel-css";

const PANEL_CSS = `
.rm-card {
  border: 1px solid var(--border-color, #d8dee9);
  border-radius: 6px;
  background: var(--bg-surface, #ffffff);
  margin-bottom: 10px;
  overflow: hidden;
}
.rm-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 7px 10px;
  background: var(--bg-subtle, #f8fafc);
  border-bottom: 1px solid var(--border-color, #e2e8f0);
  font-size: 12px;
  font-weight: 600;
  color: var(--text-primary, #1e293b);
  cursor: pointer;
  user-select: none;
}
.rm-card-body {
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.rm-card-body.collapsed {
  display: none;
}
.rm-subhead {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-secondary, #475569);
  text-transform: uppercase;
  letter-spacing: 0.3px;
}
.rm-def-block {
  border: 1px solid #e2e8f0;
  border-radius: 5px;
  padding: 6px 8px;
  background: #f8fafc;
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.rm-def-row {
  display: flex;
  align-items: center;
  gap: 6px;
}
.rm-input {
  flex: 1 1 80px;
  min-width: 0;
  padding: 3px 6px;
  font-size: 12px;
  border: 1px solid #cbd5e1;
  border-radius: 4px;
  background: #ffffff;
  color: var(--text-primary, #0f172a);
}
.rm-input-num {
  width: 52px;
  flex: 0 0 52px;
  padding: 3px 5px;
  font-size: 12px;
  border: 1px solid #cbd5e1;
  border-radius: 4px;
  text-align: center;
  background: #ffffff;
}
.rm-levels-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.rm-level-input {
  flex: 1 1 68px;
  min-width: 60px;
  padding: 2px 5px;
  font-size: 11px;
  border: 1px solid #cbd5e1;
  border-radius: 3px;
  background: #ffffff;
}
.rm-mini-btn {
  padding: 2px 7px;
  font-size: 11px;
  border: 1px solid #cbd5e1;
  border-radius: 4px;
  background: #ffffff;
  color: #334155;
  cursor: pointer;
  white-space: nowrap;
}
.rm-mini-btn:hover:not(:disabled) {
  background: #f1f5f9;
  border-color: #94a3b8;
}
.rm-mini-btn.danger {
  color: #dc2626;
  border-color: #fecaca;
}
.rm-mini-btn.danger:hover {
  background: #fef2f2;
}
.rm-badge {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 99px;
  font-size: 10px;
  font-weight: 600;
  background: #e0f2fe;
  color: #0369a1;
}
.rm-cells-box {
  border: 1px solid var(--border-color, #cbd5e1);
  border-radius: 5px;
  background: #ffffff;
  max-height: 210px;
  overflow-y: auto;
  padding: 3px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.rm-cell-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 4px 6px;
  border-radius: 4px;
  font-size: 11.5px;
  cursor: pointer;
  border: 1px solid transparent;
}
.rm-cell-row:hover {
  background: #f8fafc;
}
.rm-cell-row.selected {
  background: #eff6ff;
  border-color: #3b82f6;
}
.rm-cell-tag {
  font-size: 10.5px;
  color: #64748b;
  white-space: nowrap;
  flex-shrink: 0;
  max-width: 48%;
  overflow: hidden;
  text-overflow: ellipsis;
}
.rm-cell-val {
  display: flex;
  align-items: center;
  gap: 4px;
  min-width: 0;
  flex: 1;
  justify-content: flex-end;
  font-weight: 500;
  color: #0f172a;
}
.rm-cell-val.empty {
  color: #94a3b8;
  font-weight: 400;
  font-style: italic;
}
.rm-cell-val-text {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.rm-cells-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 3px;
}
`;

function ensureStylesInjected() {
  if (typeof document === "undefined") return;
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = PANEL_CSS;
  document.head.appendChild(style);
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Persistent lightweight UI state (selection, search, scroll) across re-renders
const uiState = {
  defineCollapsed: false,
  poolSearch: "",
  selectedPoolVars: new Set(),
  selectedCellKey: null,
  selectedOtherSlot: null, // { slotKey: "betweenFactors"|"covariates"|"wlsWeight", varName }
  poolScrollTop: 0,
  cellsScrollTop: 0
};

/**
 * Default SPSS/JASP-style Repeated Measures custom config.
 */
export function getDefaultRMCustomConfig() {
  return {
    wsFactors: [
      { name: "Time", levels: ["T1", "T2", "T3"] }
    ],
    measures: [
      { name: "Measure_1" }
    ],
    cells: {},
    betweenFactors: [],
    covariates: [],
    wlsWeight: null
  };
}

/**
 * Canonical cell ordering shared by BOTH rmPanel.js and rmAnovaManova.js:
 * Outer loop: Measure (0..M-1)
 * Middle loop: Within Factor 1 (0..k1-1)
 * Inner loop: Within Factor 2 (0..k2-1) [if 2 factors]
 */
export function buildCellDescriptors(custom) {
  const wsFactors = custom?.wsFactors || [{ name: "Time", levels: ["T1", "T2"] }];
  const measures = custom?.measures || [{ name: "Measure_1" }];
  const multiMeasure = measures.length > 1;
  const descriptors = [];

  if (wsFactors.length === 1) {
    const f1 = wsFactors[0];
    for (let mIdx = 0; mIdx < measures.length; mIdx++) {
      const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
      for (let i1 = 0; i1 < f1.levels.length; i1++) {
        const lvl1 = f1.levels[i1] || `Level ${i1 + 1}`;
        descriptors.push({
          key: `m${mIdx}_${i1}`,
          mIdx,
          measureName: mName,
          levelIndices: [i1],
          levelLabels: [lvl1],
          code: multiMeasure ? `(${i1 + 1}, ${mName})` : `(${i1 + 1})`,
          shortLabel: multiMeasure ? `${lvl1} · ${mName}` : lvl1
        });
      }
    }
  } else {
    const f1 = wsFactors[0];
    const f2 = wsFactors[1];
    for (let mIdx = 0; mIdx < measures.length; mIdx++) {
      const mName = measures[mIdx].name || `Measure_${mIdx + 1}`;
      for (let i1 = 0; i1 < f1.levels.length; i1++) {
        const lvl1 = f1.levels[i1] || `L${i1 + 1}`;
        for (let i2 = 0; i2 < f2.levels.length; i2++) {
          const lvl2 = f2.levels[i2] || `L${i2 + 1}`;
          descriptors.push({
            key: `m${mIdx}_${i1}_${i2}`,
            mIdx,
            measureName: mName,
            levelIndices: [i1, i2],
            levelLabels: [lvl1, lvl2],
            code: multiMeasure ? `(${i1 + 1},${i2 + 1}, ${mName})` : `(${i1 + 1},${i2 + 1})`,
            shortLabel: multiMeasure ? `${lvl1} × ${lvl2} · ${mName}` : `${lvl1} × ${lvl2}`
          });
        }
      }
    }
  }

  return descriptors;
}

/**
 * Keeps custom config consistent when a variable is renamed in DataView.
 */
export function renameRMVariable(config, oldName, newName) {
  const c = config?.custom;
  if (!c) return;
  for (const [k, v] of Object.entries(c.cells || {})) {
    if (v === oldName) c.cells[k] = newName;
  }
  if (Array.isArray(c.betweenFactors)) {
    c.betweenFactors = c.betweenFactors.map(v => (v === oldName ? newName : v));
  }
  if (Array.isArray(c.covariates)) {
    c.covariates = c.covariates.map(v => (v === oldName ? newName : v));
  }
  if (c.wlsWeight === oldName) c.wlsWeight = newName;
}

/**
 * Removes deleted or incompatible-measure variables when DataView mutates.
 */
export function syncRMWithVariables(config, variables) {
  const c = config?.custom;
  if (!c) return;
  const varMap = new Map((variables || []).map(v => [v.name, v]));

  // Prune invalid cell keys and deleted/non-scale variables
  const validKeys = new Set(buildCellDescriptors(c).map(d => d.key));
  for (const key of Object.keys(c.cells || {})) {
    const varName = c.cells[key];
    const vMeta = varMap.get(varName);
    if (!validKeys.has(key) || !vMeta || vMeta.measure !== "scale") {
      delete c.cells[key];
    }
  }

  c.betweenFactors = (c.betweenFactors || []).filter(name => {
    const v = varMap.get(name);
    return v && (v.measure === "nominal" || v.measure === "ordinal");
  });

  c.covariates = (c.covariates || []).filter(name => {
    const v = varMap.get(name);
    return v && v.measure === "scale";
  });

  if (c.wlsWeight) {
    const v = varMap.get(c.wlsWeight);
    if (!v || v.measure !== "scale") c.wlsWeight = null;
  }
}

function getAssignedSet(custom) {
  const set = new Set();
  for (const v of Object.values(custom.cells || {})) {
    if (v) set.add(v);
  }
  (custom.betweenFactors || []).forEach(v => set.add(v));
  (custom.covariates || []).forEach(v => set.add(v));
  if (custom.wlsWeight) set.add(custom.wlsWeight);
  return set;
}

function detectDesignBadge(custom) {
  const isM = (custom.measures || []).length > 1;
  const isC = (custom.covariates || []).length > 0;
  if (isM && isC) return "RM-MANCOVA";
  if (isM) return "RM-MANOVA";
  if (isC) return "RM-ANCOVA";
  return "RM-ANOVA";
}

function renderSecondarySlot({ slotKey, label, multiple, allowed, items, varMap }) {
  const measureIcons = allowed
    .map(m => `<span class="measure-icon ${m}" title="Accepts ${m}"></span>`)
    .join("");

  const itemsHtml =
    items.length === 0
      ? `<div class="slot-placeholder">${multiple ? "Empty (optional)" : "Empty (optional, single)"}</div>`
      : items
          .map(varName => {
            const vMeta = varMap.get(varName);
            const measure = vMeta?.measure || allowed[0];
            const isSel =
              uiState.selectedOtherSlot &&
              uiState.selectedOtherSlot.slotKey === slotKey &&
              uiState.selectedOtherSlot.varName === varName;
            return `
              <div class="var-item ${isSel ? "selected" : ""}" data-rm-slot="${slotKey}" data-rm-slot-var="${esc(varName)}">
                <span class="measure-icon ${measure}"></span>
                <span class="var-item-name">${esc(varName)}</span>
              </div>
            `;
          })
          .join("");

  const canMoveIn = uiState.selectedPoolVars.size > 0;
  const canMoveOut = uiState.selectedOtherSlot && uiState.selectedOtherSlot.slotKey === slotKey;

  return `
    <div class="slot-group">
      <div class="slot-arrows">
        <button class="slot-arrow-btn" type="button" data-rm-move-in="${slotKey}" title="Assign to ${esc(label)}" ${canMoveIn ? "" : "disabled"}>→</button>
        <button class="slot-arrow-btn" type="button" data-rm-move-out="${slotKey}" title="Remove from ${esc(label)}" ${canMoveOut ? "" : "disabled"}>←</button>
      </div>
      <div class="slot-box-wrap">
        <div class="slot-label">
          <span>${esc(label)}</span>
          <span class="slot-measures">${measureIcons}</span>
        </div>
        <div class="slot-box ${multiple ? "" : "single"}">
          ${itemsHtml}
        </div>
      </div>
    </div>
  `;
}

/**
 * Mounts and binds the SPSS-style Repeated Measures custom panel inside `#cfg-custom-mount`.
 */
export function renderRMCustomPanel(mountEl, ctx) {
  ensureStylesInjected();

  const { config, variables, rerender, clearErrors, toast } = ctx;
  if (!config.custom) config.custom = getDefaultRMCustomConfig();
  const custom = config.custom;
  const varMap = new Map((variables || []).map(v => [v.name, v]));

  const descriptors = buildCellDescriptors(custom);
  const assignedSet = getAssignedSet(custom);

  // Validate active cell selection
  if (uiState.selectedCellKey && !descriptors.some(d => d.key === uiState.selectedCellKey)) {
    uiState.selectedCellKey = null;
  }
  // Remove stale pool selections
  for (const name of Array.from(uiState.selectedPoolVars)) {
    if (assignedSet.has(name) || !varMap.has(name)) uiState.selectedPoolVars.delete(name);
  }

  const filledCount = descriptors.filter(d => Boolean(custom.cells[d.key])).length;
  const badgeText = detectDesignBadge(custom);

  // --- 1. DEFINE WITHIN-SUBJECTS FACTORS & MEASURES CARD ---
  const factorsHtml = custom.wsFactors
    .map((fac, fIdx) => {
      const levelsInputs = fac.levels
        .map(
          (lvl, lIdx) => `
            <input class="rm-level-input" type="text" data-rm-lvl-f="${fIdx}" data-rm-lvl-i="${lIdx}" value="${esc(lvl)}" title="Level ${lIdx + 1} label" />
          `
        )
        .join("");
      const removeBtn =
        custom.wsFactors.length > 1
          ? `<button type="button" class="rm-mini-btn danger" data-rm-del-factor="${fIdx}" title="Remove factor">×</button>`
          : "";
      return `
        <div class="rm-def-block">
          <div class="rm-def-row">
            <input class="rm-input" type="text" data-rm-fac-name="${fIdx}" value="${esc(fac.name)}" placeholder="Factor name" title="Within-Subjects Factor ${fIdx + 1} Name" />
            <span style="font-size:11px;color:#64748b;">Levels:</span>
            <input class="rm-input-num" type="number" min="2" max="10" step="1" data-rm-fac-count="${fIdx}" value="${fac.levels.length}" title="Number of levels (2-10)" />
            ${removeBtn}
          </div>
          <div class="rm-levels-wrap">${levelsInputs}</div>
        </div>
      `;
    })
    .join("");

  const measuresHtml = custom.measures
    .map((m, mIdx) => {
      const removeBtn =
        custom.measures.length > 1
          ? `<button type="button" class="rm-mini-btn danger" data-rm-del-measure="${mIdx}" title="Remove measure">×</button>`
          : "";
      return `
        <div class="rm-def-row">
          <span style="font-size:11px;color:#64748b;width:18px;">${mIdx + 1}.</span>
          <input class="rm-input" type="text" data-rm-meas-name="${mIdx}" value="${esc(m.name)}" placeholder="Measure name" />
          ${removeBtn}
        </div>
      `;
    })
    .join("");

  const defineCardHtml = `
    <div class="rm-card">
      <div class="rm-card-head" id="rm-toggle-define">
        <span>1. Define Within-Subjects Design <span class="rm-badge">${badgeText}</span></span>
        <span>${uiState.defineCollapsed ? "▸" : "▾"}</span>
      </div>
      <div class="rm-card-body ${uiState.defineCollapsed ? "collapsed" : ""}">
        <div class="rm-subhead">
          <span>Within-Subjects Factor(s)</span>
          ${
            custom.wsFactors.length < 2
              ? `<button type="button" class="rm-mini-btn" id="rm-add-factor">+ 2nd Factor</button>`
              : `<span style="font-size:10px;color:#94a3b8;font-weight:400;">Max 2 factors</span>`
          }
        </div>
        ${factorsHtml}

        <div class="rm-subhead" style="margin-top:2px;">
          <span>Measure(s) — Multiple = RM-MANOVA</span>
          ${
            custom.measures.length < 6
              ? `<button type="button" class="rm-mini-btn" id="rm-add-measure">+ Add Measure</button>`
              : `<span style="font-size:10px;color:#94a3b8;font-weight:400;">Max 6</span>`
          }
        </div>
        <div class="rm-def-block">${measuresHtml}</div>
      </div>
    </div>
  `;

  // --- 2. VARIABLE POOL & CELL ASSIGNMENT LAYOUT ---
  const poolVars = (variables || []).filter(v => {
    if (assignedSet.has(v.name)) return false;
    if (uiState.poolSearch && !v.name.toLowerCase().includes(uiState.poolSearch)) return false;
    return true;
  });

  const poolItemsHtml =
    poolVars.length === 0
      ? `<div class="slot-placeholder">No remaining variables</div>`
      : poolVars
          .map(v => {
            const sel = uiState.selectedPoolVars.has(v.name) ? "selected" : "";
            return `
              <div class="var-item ${sel}" data-rm-pool-var="${esc(v.name)}" title="${esc(v.name)} (${v.measure})">
                <span class="measure-icon ${v.measure}"></span>
                <span class="var-item-name">${esc(v.name)}</span>
              </div>
            `;
          })
          .join("");

  const cellsRowsHtml = descriptors
    .map(d => {
      const assignedVar = custom.cells[d.key] || null;
      const isSel = uiState.selectedCellKey === d.key;
      const valHtml = assignedVar
        ? `<span class="rm-cell-val"><span class="measure-icon scale"></span><span class="rm-cell-val-text">${esc(assignedVar)}</span></span>`
        : `<span class="rm-cell-val empty">_?_${esc(d.code)}</span>`;
      return `
        <div class="rm-cell-row ${isSel ? "selected" : ""}" data-rm-cell-key="${d.key}" title="${esc(d.shortLabel)}">
          <span class="rm-cell-tag">${esc(d.shortLabel)}</span>
          ${valHtml}
        </div>
      `;
    })
    .join("");

  const canAssignToCell = uiState.selectedPoolVars.size > 0;
  const canClearSelectedCell = Boolean(uiState.selectedCellKey && custom.cells[uiState.selectedCellKey]);

  const cellsSlotHtml = `
    <div class="slot-group">
      <div class="slot-arrows">
        <button class="slot-arrow-btn" type="button" id="rm-cell-move-in" title="Assign selected variable(s) to Within-Subjects cells" ${canAssignToCell ? "" : "disabled"}>→</button>
        <button class="slot-arrow-btn" type="button" id="rm-cell-move-out" title="Remove variable from selected cell" ${canClearSelectedCell ? "" : "disabled"}>←</button>
      </div>
      <div class="slot-box-wrap">
        <div class="rm-cells-toolbar">
          <span class="slot-label" style="margin:0;">
            <span>Within-Subjects Cells<span class="slot-req">*</span> (${filledCount}/${descriptors.length})</span>
            <span class="slot-measures"><span class="measure-icon scale" title="Accepts scale"></span></span>
          </span>
          <span style="display:flex;gap:3px;">
            <button type="button" class="rm-mini-btn" id="rm-autofill-cells" title="Auto-fill empty cells with remaining scale variables">Auto</button>
            <button type="button" class="rm-mini-btn" id="rm-clear-cells" title="Clear all cells">Clear</button>
          </span>
        </div>
        <div class="rm-cells-box" id="rm-cells-list">
          ${cellsRowsHtml}
        </div>
      </div>
    </div>
  `;

  const betweenSlotHtml = renderSecondarySlot({
    slotKey: "betweenFactors",
    label: "Between-Subjects Factor(s)",
    multiple: true,
    allowed: ["nominal", "ordinal"],
    items: custom.betweenFactors || [],
    varMap
  });

  const covSlotHtml = renderSecondarySlot({
    slotKey: "covariates",
    label: "Covariate(s)",
    multiple: true,
    allowed: ["scale"],
    items: custom.covariates || [],
    varMap
  });

  const wlsSlotHtml = renderSecondarySlot({
    slotKey: "wlsWeight",
    label: "WLS Weight (Optional)",
    multiple: false,
    allowed: ["scale"],
    items: custom.wlsWeight ? [custom.wlsWeight] : [],
    varMap
  });

  mountEl.innerHTML = `
    ${defineCardHtml}
    <div class="cfg-var-layout" style="margin-bottom:10px;">
      <div class="var-pool-box">
        <input id="rm-pool-search" class="var-pool-search" type="search" placeholder="Filter variables..." value="${esc(uiState.poolSearch)}" />
        <div id="rm-pool-list" class="var-pool-list">
          ${poolItemsHtml}
        </div>
      </div>
      <div class="slots-column">
        ${cellsSlotHtml}
        ${betweenSlotHtml}
        ${covSlotHtml}
        ${wlsSlotHtml}
      </div>
    </div>
  `;

  // Restore internal scroll positions
  const poolListEl = mountEl.querySelector("#rm-pool-list");
  if (poolListEl) {
    poolListEl.scrollTop = uiState.poolScrollTop;
    poolListEl.addEventListener("scroll", () => { uiState.poolScrollTop = poolListEl.scrollTop; });
  }
  const cellsListEl = mountEl.querySelector("#rm-cells-list");
  if (cellsListEl) {
    cellsListEl.scrollTop = uiState.cellsScrollTop;
    cellsListEl.addEventListener("scroll", () => { uiState.cellsScrollTop = cellsListEl.scrollTop; });
  }

  // --- EVENT BINDINGS ---
  const triggerRerender = () => {
    clearErrors();
    rerender();
  };

  // Toggle Define Design card
  mountEl.querySelector("#rm-toggle-define")?.addEventListener("click", () => {
    uiState.defineCollapsed = !uiState.defineCollapsed;
    rerender();
  });

  // Factor name, level count, level names
  mountEl.querySelectorAll("[data-rm-fac-name]").forEach(inp => {
    inp.addEventListener("change", () => {
      const fIdx = Number(inp.dataset.rmFacName);
      const val = inp.value.trim() || `Factor_${fIdx + 1}`;
      custom.wsFactors[fIdx].name = val;
      triggerRerender();
    });
  });

  mountEl.querySelectorAll("[data-rm-fac-count]").forEach(inp => {
    inp.addEventListener("change", () => {
      const fIdx = Number(inp.dataset.rmFacCount);
      const nextCount = Math.min(10, Math.max(2, Math.floor(Number(inp.value) || 2)));
      const fac = custom.wsFactors[fIdx];
      const prefix = fIdx === 0 ? "T" : "C";
      while (fac.levels.length < nextCount) fac.levels.push(`${prefix}${fac.levels.length + 1}`);
      if (fac.levels.length > nextCount) fac.levels.length = nextCount;
      syncRMWithVariables(config, variables);
      triggerRerender();
    });
  });

  mountEl.querySelectorAll("[data-rm-lvl-f]").forEach(inp => {
    inp.addEventListener("change", () => {
      const fIdx = Number(inp.dataset.rmLvlF);
      const lIdx = Number(inp.dataset.rmLvlI);
      custom.wsFactors[fIdx].levels[lIdx] = inp.value.trim() || `Level ${lIdx + 1}`;
      triggerRerender();
    });
  });

  mountEl.querySelector("#rm-add-factor")?.addEventListener("click", () => {
    if (custom.wsFactors.length >= 2) return;
    custom.wsFactors.push({ name: "Condition", levels: ["C1", "C2"] });
    custom.cells = {};
    uiState.selectedCellKey = null;
    triggerRerender();
  });

  mountEl.querySelectorAll("[data-rm-del-factor]").forEach(btn => {
    btn.addEventListener("click", () => {
      if (custom.wsFactors.length <= 1) return;
      const fIdx = Number(btn.dataset.rmDelFactor);
      custom.wsFactors.splice(fIdx, 1);
      custom.cells = {};
      uiState.selectedCellKey = null;
      triggerRerender();
    });
  });

  // Measures
  mountEl.querySelectorAll("[data-rm-meas-name]").forEach(inp => {
    inp.addEventListener("change", () => {
      const mIdx = Number(inp.dataset.rmMeasName);
      custom.measures[mIdx].name = inp.value.trim() || `Measure_${mIdx + 1}`;
      triggerRerender();
    });
  });

  mountEl.querySelector("#rm-add-measure")?.addEventListener("click", () => {
    if (custom.measures.length >= 6) return;
    custom.measures.push({ name: `Measure_${custom.measures.length + 1}` });
    triggerRerender();
  });

  mountEl.querySelectorAll("[data-rm-del-measure]").forEach(btn => {
    btn.addEventListener("click", () => {
      if (custom.measures.length <= 1) return;
      const mIdx = Number(btn.dataset.rmDelMeasure);
      custom.measures.splice(mIdx, 1);
      // Remap cells cleanly by rebuilding
      const newCells = {};
      const wsK = custom.wsFactors.length === 1
        ? custom.wsFactors[0].levels.length
        : custom.wsFactors[0].levels.length * custom.wsFactors[1].levels.length;
      if (wsK > 0) {
        const oldDescriptors = Object.entries(custom.cells || {});
        for (const [key, val] of oldDescriptors) {
          const match = /^m(\d+)_(.+)$/.exec(key);
          if (!match) continue;
          const oldM = Number(match[1]);
          if (oldM === mIdx) continue;
          const newM = oldM > mIdx ? oldM - 1 : oldM;
          newCells[`m${newM}_${match[2]}`] = val;
        }
      }
      custom.cells = newCells;
      uiState.selectedCellKey = null;
      triggerRerender();
    });
  });

  // Pool search
  const searchEl = mountEl.querySelector("#rm-pool-search");
  if (searchEl) {
    searchEl.addEventListener("input", () => {
      const pos = searchEl.selectionStart;
      uiState.poolSearch = searchEl.value.trim().toLowerCase();
      rerender();
      const next = document.getElementById("rm-pool-search");
      if (next) {
        next.focus();
        next.setSelectionRange(pos, pos);
      }
    });
  }

  // Helper: assign array of scale variables sequentially into cells
  const assignVarsToCells = (varNames) => {
    const scaleVars = [];
    const rejected = [];
    for (const vn of varNames) {
      const vm = varMap.get(vn);
      if (vm && vm.measure === "scale") scaleVars.push(vn);
      else rejected.push(`${vn} (${vm?.measure || "?"})`);
    }
    if (rejected.length > 0) {
      toast("error", `Within-Subjects cells only accept [scale] variables. Rejected: ${rejected.join(", ")}.`);
    }
    if (scaleVars.length === 0) return;

    // Build target order: start at selected cell if set, else first empty cell
    let startIdx = uiState.selectedCellKey
      ? descriptors.findIndex(d => d.key === uiState.selectedCellKey)
      : descriptors.findIndex(d => !custom.cells[d.key]);
    if (startIdx < 0) startIdx = 0;

    let assignedCount = 0;
    let cursor = startIdx;
    for (const vn of scaleVars) {
      // If starting from a selected cell and assigning 1 var, overwrite it; otherwise fill empty cells sequentially
      if (scaleVars.length === 1 && uiState.selectedCellKey && assignedCount === 0) {
        custom.cells[descriptors[cursor].key] = vn;
        assignedCount++;
        cursor++;
      } else {
        while (cursor < descriptors.length && custom.cells[descriptors[cursor].key]) cursor++;
        if (cursor >= descriptors.length) break;
        custom.cells[descriptors[cursor].key] = vn;
        assignedCount++;
        cursor++;
      }
    }

    // Advance selection to next empty cell
    const nextEmpty = descriptors.find(d => !custom.cells[d.key]);
    uiState.selectedCellKey = nextEmpty ? nextEmpty.key : null;
    uiState.selectedPoolVars.clear();
    triggerRerender();
  };

  // Pool item clicks & double-clicks
  mountEl.querySelectorAll("[data-rm-pool-var]").forEach(el => {
    const varName = el.dataset.rmPoolVar;
    el.addEventListener("click", (e) => {
      uiState.selectedOtherSlot = null;
      if (e.ctrlKey || e.metaKey) {
        if (uiState.selectedPoolVars.has(varName)) uiState.selectedPoolVars.delete(varName);
        else uiState.selectedPoolVars.add(varName);
      } else {
        uiState.selectedPoolVars.clear();
        uiState.selectedPoolVars.add(varName);
      }
      rerender();
    });

    el.addEventListener("dblclick", () => {
      const vm = varMap.get(varName);
      if (!vm) return;
      if (vm.measure === "scale") {
        const hasEmptyCell = descriptors.some(d => !custom.cells[d.key]);
        if (hasEmptyCell || uiState.selectedCellKey) {
          assignVarsToCells([varName]);
        } else {
          if (!custom.covariates.includes(varName)) custom.covariates.push(varName);
          uiState.selectedPoolVars.clear();
          triggerRerender();
        }
      } else {
        if (!custom.betweenFactors.includes(varName)) custom.betweenFactors.push(varName);
        uiState.selectedPoolVars.clear();
        triggerRerender();
      }
    });
  });

  // Cell row clicks & double-clicks
  mountEl.querySelectorAll("[data-rm-cell-key]").forEach(el => {
    const key = el.dataset.rmCellKey;
    el.addEventListener("click", () => {
      uiState.selectedOtherSlot = null;
      uiState.selectedCellKey = key;
      rerender();
    });
    el.addEventListener("dblclick", () => {
      if (custom.cells[key]) {
        delete custom.cells[key];
        uiState.selectedCellKey = key;
        triggerRerender();
      }
    });
  });

  mountEl.querySelector("#rm-cell-move-in")?.addEventListener("click", () => {
    assignVarsToCells(Array.from(uiState.selectedPoolVars));
  });

  mountEl.querySelector("#rm-cell-move-out")?.addEventListener("click", () => {
    if (uiState.selectedCellKey && custom.cells[uiState.selectedCellKey]) {
      delete custom.cells[uiState.selectedCellKey];
      triggerRerender();
    }
  });

  mountEl.querySelector("#rm-autofill-cells")?.addEventListener("click", () => {
    const remainingScale = poolVars.filter(v => v.measure === "scale").map(v => v.name);
    if (remainingScale.length === 0) {
      toast("info", "No remaining scale variables available to auto-fill.");
      return;
    }
    uiState.selectedCellKey = null;
    assignVarsToCells(remainingScale);
  });

  mountEl.querySelector("#rm-clear-cells")?.addEventListener("click", () => {
    custom.cells = {};
    uiState.selectedCellKey = null;
    triggerRerender();
  });

  // Secondary slots (Between-Subjects, Covariates, WLS Weight)
  const slotRules = {
    betweenFactors: { multiple: true, allowed: ["nominal", "ordinal"], label: "Between-Subjects Factor(s)" },
    covariates: { multiple: true, allowed: ["scale"], label: "Covariate(s)" },
    wlsWeight: { multiple: false, allowed: ["scale"], label: "WLS Weight" }
  };

  mountEl.querySelectorAll("[data-rm-slot]").forEach(el => {
    const slotKey = el.dataset.rmSlot;
    const varName = el.dataset.rmSlotVar;
    el.addEventListener("click", () => {
      uiState.selectedPoolVars.clear();
      uiState.selectedCellKey = null;
      uiState.selectedOtherSlot = { slotKey, varName };
      rerender();
    });
    el.addEventListener("dblclick", () => {
      if (slotRules[slotKey].multiple) {
        custom[slotKey] = (custom[slotKey] || []).filter(v => v !== varName);
      } else {
        custom[slotKey] = null;
      }
      uiState.selectedOtherSlot = null;
      triggerRerender();
    });
  });

  mountEl.querySelectorAll("[data-rm-move-in]").forEach(btn => {
    btn.addEventListener("click", () => {
      const slotKey = btn.dataset.rmMoveIn;
      const rule = slotRules[slotKey];
      const rejected = [];
      for (const vn of uiState.selectedPoolVars) {
        const vm = varMap.get(vn);
        if (!vm || !rule.allowed.includes(vm.measure)) {
          rejected.push(`${vn} (${vm?.measure || "?"})`);
          continue;
        }
        if (rule.multiple) {
          if (!Array.isArray(custom[slotKey])) custom[slotKey] = [];
          if (!custom[slotKey].includes(vn)) custom[slotKey].push(vn);
        } else {
          custom[slotKey] = vn;
          break;
        }
      }
      if (rejected.length > 0) {
        toast("error", `"${rule.label}" only accepts [${rule.allowed.join(", ")}]. Rejected: ${rejected.join(", ")}.`);
      }
      uiState.selectedPoolVars.clear();
      triggerRerender();
    });
  });

  mountEl.querySelectorAll("[data-rm-move-out]").forEach(btn => {
    btn.addEventListener("click", () => {
      const slotKey = btn.dataset.rmMoveOut;
      if (!uiState.selectedOtherSlot || uiState.selectedOtherSlot.slotKey !== slotKey) return;
      const vn = uiState.selectedOtherSlot.varName;
      if (slotRules[slotKey].multiple) {
        custom[slotKey] = (custom[slotKey] || []).filter(v => v !== vn);
      } else {
        custom[slotKey] = null;
      }
      uiState.selectedOtherSlot = null;
      triggerRerender();
    });
  });
}
